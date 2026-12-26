from contextlib import ExitStack
import math
import sys
from unittest.mock import patch

import torch

from . import smc
from .common import Path, require, span


def native(root):
    sys.path.insert(0, str(Path(root) / "em_llm/attention"))
    from similarity_refinement import segmentation

    sys.path.pop(0)

    return segmentation


def refine(lib, keys, points, offset, metric, minimum):
    if not points:
        return [], []
    with span("gram", side=keys.shape[-2]):
        graph = torch.einsum("blhtd,blhTd->btT", keys, keys)[0].cpu()
    scores = []
    calc = lib.calc_adjacent_similarity_with_offset

    def probe(A, first, last, sim_func):
        values = calc(A, first, last, sim_func)
        require(torch.isfinite(values[minimum:]).all().item(), "nonfinite " + metric)
        scores.append(
            dict(
                first=int(first) + minimum,
                last=int(last),
                scores=values[minimum:].tolist(),
                side=len(A),
            )
        )
        return values

    with span(metric), patch.object(lib, "calc_adjacent_similarity_with_offset", probe):
        cuts = lib.events_with_similarity_adjustment(
            torch.tensor(points), graph, metric, minimum, torch.tensor(offset)
        )
    return cuts, scores


def bidirectional(
    lib,
    graph,
    points,
    offset,
    metric,
    minimum,
    radius,
    floor,
    precision="A",
    smc_params=None,
    *,
    tie_break="nearest",
    first_minimum=None,
    right_radius=None,
):
    """Block-relative cuts, with the previous event's K prefix at graph[:offset]."""
    require(tie_break in ("nearest", "first"), "unknown tie_break")
    if right_radius is None:
        right_radius = radius
    require(type(right_radius) is int and right_radius >= 0, "invalid right radius")
    # Keep upstream raw-candidate gap filtering. Reserve room for the next
    # surviving original point so every search can include its own original.
    kept = [
        t for i, t in enumerate(points) if t >= floor and (not i or t - points[i - 1] >= minimum)
    ]
    cuts, trace = [], []

    def objective(a, communities):
        if metric == "modularity":
            return lib.modularity(a, communities)
        return lib.conductance(a, communities)[0]

    for i, t in enumerate(kept):
        prev = cuts[-1] + offset if cuts else 0
        event = t + offset
        half = (event - prev) // 2
        # Same dynamic subgraph as the native search, independent of radius.
        start = max(0, prev - half)
        end = min(len(graph), event + max(1, half))
        gap = first_minimum if first_minimum is not None and not cuts else minimum
        left = max(t - radius, floor, prev + gap - offset)
        right = min(t + right_radius, end - offset - 1)
        if i + 1 < len(kept):
            right = min(right, kept[i + 1] - minimum)
        require(left <= t <= right, "invalid bidirectional search interval")
        local = graph[start:end, start:end].contiguous()
        if precision == "B":
            local = local.float()
        if metric in ("smc", "smc_ratio"):
            cut, record = smc.choose(
                lib,
                local,
                t,
                left,
                right + 1,
                start - offset,
                smc_params or (smc.ratio_options({}) if metric == "smc_ratio" else smc.options({})),
                native=tie_break == "first",
            )
            cuts.append(cut)
            trace.append(record)
            continue
        values = lib.calc_adjacent_similarity_with_offset(
            local, left + offset - start, right + offset - start + 1, sim_func=objective
        )
        require(torch.isfinite(values).all().item(), "nonfinite " + metric)
        best = values.max() if metric == "modularity" else values.min()
        # EM-LLM uses the first argmax/argmin in ascending candidate order.
        ties = [left + j for j in torch.where(values == best)[0].tolist()]
        cut = ties[0] if tie_break == "first" else min(ties, key=lambda x: (abs(x - t), x))
        cuts.append(cut)
        trace.append(
            dict(
                initial=t,
                selected=cut,
                displacement=cut - t,
                first=left,
                last=right + 1,
                side=end - start,
                subgraph=[start - offset, end - offset],
                scores=values.tolist(),
                original_score=values[t - left].item(),
                best_score=best.item(),
                ties=ties,
            )
        )
    return cuts, trace


def accumulate_events(cuts, length, minimum, maximum):
    """EM-LLM ContextManager.update_memory accumulation, flushing at a hard Session end."""
    require(0 < minimum <= maximum, "invalid event sizes")
    retained, dropped, forced = [], [], []
    start = 0
    for end in [*cuts, length]:
        require(start <= end <= length, "invalid cut")
        while end - start >= maximum:
            start += maximum
            if start < length:
                forced.append(start)
        if end == length or end == start:
            continue
        if end - start < minimum:
            dropped.append(end)
        else:
            retained.append(end)
            start = end
    return retained, dropped, forced


def native_trace(points, offset, minimum, cuts, scores, metric):
    """Attach block coordinates to the original library's subgraph-local scores."""
    kept = [
        t
        for i, t in enumerate(points)
        if (t - points[i - 1] >= minimum if i else not offset or t + offset >= minimum)
    ]
    previous = 0
    windows = iter(scores)
    for t, cut in zip(kept, cuts, strict=True):
        if t + offset - previous > minimum and t > minimum:
            d = next(windows)
            origin = t - d["last"]
            first = d["first"] + origin
            values = d["scores"]
            best = values[cut - first]
            ties = [first + i for i, v in enumerate(values) if v == best]
            require(
                ties[0] == cut and best == (min if metric == "conductance" else max)(values),
                "native selection mismatch",
            )
            d.update(
                first=first,
                last=t,
                initial=t,
                selected=cut,
                displacement=cut - t,
                ties=ties,
                best_score=best,
                subgraph=[origin, origin + d["side"]],
            )
        previous = cut + offset
    require(next(windows, None) is None, "unmapped search")


def project(offsets, n, cuts, limit):
    require(limit > 0, "invalid max_block_size")
    reasons = {0: ["locomo_hard"], n: ["locomo_hard", "flush"]}
    last = 0
    points = []
    for t in sorted(set(cuts + [len(offsets)])):
        while last + limit < t:
            last += limit
            points.append((last, "max_block"))
        if t < len(offsets):
            points.append((t, "semantic"))
        last = t
    for t, reason in points:
        a, _ = offsets[t]
        if t and a < offsets[t - 1][1]:
            a = offsets[t - 1][1]
            reasons.setdefault(a, []).append("unicode_projection")
        require(0 <= a <= n, "token outside text")
        reasons.setdefault(a, []).append(reason)
    return sorted(reasons), [dict(char=k, reasons=v) for k, v in sorted(reasons.items())]


def _trim_cache(cache, prefix, recent):
    """Retain the union of the initial sink and recent history, without duplicate keys."""
    if cache.get_seq_length() <= prefix + recent:
        return cache
    from transformers import DynamicCache

    trimmed = DynamicCache()
    for layer, pair in enumerate(cache):
        key, value = (torch.cat((t[..., :prefix, :], t[..., -recent:, :]), dim=-2) for t in pair)
        trimmed.update(key, value, layer)
    return trimmed


@torch.inference_mode()
def forward(
    model,
    ids,
    layers,
    block,
    window,
    *,
    stops=None,
    kv_cache=False,
    sink=0,
    event_kv=None,
    state=None,
    full_history=False,
):
    # Keep the previous block's final prediction. Only materialize new logits.
    device = model.get_input_embeddings().weight.device
    em = hasattr(event_kv, "archive")
    previous = None
    base = state.get("position", 0) if state is not None else 0
    cache = None
    require(
        type(kv_cache) is bool and type(sink) is int and sink >= 0 and (kv_cache or sink == 0),
        "invalid in-memory cache settings",
    )
    if kv_cache:
        from transformers import DynamicCache

        require(
            all(
                str(d) not in ("disk", "meta") for d in getattr(model, "hf_device_map", {}).values()
            ),
            "disk offload is disabled",
        )
        cache = state["cache"] if state is not None and "cache" in state else DynamicCache()
    if stops is None:
        stops = list(range(block, len(ids), block)) + ([len(ids)] if ids else [])
    require(not ids or (stops and stops[-1] == len(ids)), "incomplete updates")
    for start, stop in zip([0] + stops, stops):
        require(0 < stop - start < window, "invalid update width")
        size = stop - start
        lo = max(0, stop - window)
        kwargs = {}
        if kv_cache:
            if em:
                event_kv.archive(cache, base + start)
                cache = _trim_cache(cache, 0, window)
            elif event_kv is not None:
                event_kv.evict(cache, base + stop - window)
            if not full_history and not em:
                cache = _trim_cache(cache, sink, window - size)
            # Causal masking indexes compact KV slots. RoPE positions stay absolute.
            lo = start - cache.get_seq_length()
            kwargs = dict(
                past_key_values=cache,
                position_ids=torch.arange(
                    0 if em else base + start, size if em else base + stop, device=device
                )[None, :],
            )
        x = torch.tensor([ids[start if kv_cache else lo : stop]], device=device)
        captures = {}
        handles = []
        stack = ExitStack()

        def capture(i, att, captures=captures, width=x.size(1), size=size):
            def hook(module, args, y):
                k = y.reshape(1, width, -1, att.head_dim)
                captures[i] = k[:, -size:].transpose(1, 2).to(device).contiguous().clone()

            return hook

        try:
            if em:
                event_kv.bind(model, base + start, base + stop, stack)
            elif event_kv is not None:
                event_kv.install(model, base + start, base + stop, handles)
            for i in layers:
                att = model.model.layers[i].self_attn
                target = getattr(att, "k_norm", att.k_proj)
                handles.append(target.register_forward_hook(capture(i, att)))
            with span(
                "forward",
                processed_tokens=x.size(1),
                unique_tokens=size,
                output_tokens=0,
                **(
                    {
                        "kv_tokens_before": start - lo,
                        "sink_tokens": min(sink, max(0, base + stop - window)),
                    }
                    if kv_cache
                    else {}
                ),
            ):
                output = model.model(input_ids=x, use_cache=kv_cache, **kwargs)
                hidden = output.last_hidden_state[:, -size:]
                if kv_cache:
                    require(
                        output.past_key_values is cache and cache.get_seq_length() == stop - lo,
                        "unexpected KV cache layout",
                    )
                del output
        finally:
            stack.close()
            for handle in handles:
                handle.remove()
        with span("lm_head_nll"):
            logits = model.lm_head(hidden.to(model.lm_head.weight.device))[0].float()
            y = torch.tensor(ids[start:stop], device=logits.device)
            loss = torch.nn.functional.cross_entropy(logits[:-1], y[1:], reduction="none").tolist()
            first = (
                None
                if previous is None
                else torch.nn.functional.cross_entropy(previous, y[:1].contiguous()).item()
            )
            previous = logits[-1:].clone()
            del logits, hidden
        yield (
            start,
            [first] + loss,
            torch.stack([captures[i] for i in layers], dim=1),
            max(0, lo),
        )
    if state is not None:
        state.update(cache=cache, position=base + len(ids))


def score(s, ids, offsets, blocks, lib, modes, cfg, *, event_kv=None):
    guard = cfg.get("first_event_min_tokens", 0)
    require(
        type(guard) is int and 0 <= guard <= cfg["max_block_size"], "invalid first event minimum"
    )
    require(cfg["min_block_size"] > 0, "invalid refinement minimum")
    tie_break = cfg.get("tie_break", "nearest")
    require(tie_break in ("nearest", "first"), "unknown tie_break")
    policy = cfg.get("search_policy", "native")
    radius = cfg.get("search_radius", 16)
    right_radius = cfg.get("search_radius_right", radius)
    require(type(right_radius) is int and right_radius >= 0, "invalid search_radius_right")
    require(
        policy == "bidirectional" or "search_radius_right" not in cfg,
        "native search has no right radius",
    )
    require(policy in ("native", "bidirectional"), "unknown search policy")
    require("IIS" not in modes or policy == "native", "I/IS requires native search")
    require(type(radius) is int and radius >= 0, "invalid radius")
    accumulate = cfg.get("event_finalization") == "em_llm"
    if accumulate:
        require(policy == "native" and not guard and tie_break == "first", "native policy required")
    precision = cfg.get("graph_precision", "A")
    require(
        precision in ("A", "B", "C")
        and (precision == "A" or policy == "bidirectional" or (accumulate and precision == "C")),
        "invalid graph precision",
    )
    joint = {}
    if "SMC" in modes:
        joint["SMC"] = smc.options(cfg)
    if "SMC_RATIO" in modes:
        joint["SMC_RATIO"] = smc.ratio_options(cfg)
    nll = []
    tokens = []
    initial = []
    cuts = {m: [] for m in modes}
    debug = {m: [] for m in modes}
    tail = None
    growing = cfg.get("update_unit") in ("message", "round")
    buffer_limit = cfg.get("buffer_max_tokens") if growing else None
    if buffer_limit is not None:
        require(type(buffer_limit) is int and buffer_limit > 0, "invalid buffer_max_tokens")
    previous_size = 0
    prev_history = 0
    peak = 0
    for start, loss, k, lo in blocks:
        size = len(loss)
        end = start + size
        require(start == len(nll) and k.shape[-2] == size, "block alignment")
        require(all(math.isfinite(v) for v in loss[(start == 0) :]), "nonfinite NLL")
        with span("threshold"):
            hist = [
                v
                for v in (
                    nll[max(0, end - cfg["n_local"]) : max(start, cfg["n_init"])] if start else loss
                )
                if v is not None
            ]
            h = torch.tensor(hist, dtype=torch.float32)
            threshold = (
                (h.mean() + cfg["surprisal_threshold_gamma"] * h.std()).item()
                if len(h) > 1
                else None
            )
            points = []
            for j, v in enumerate(loss):
                t = start + j
                triggered = v is not None and threshold is not None and v > threshold
                flag = triggered and t >= guard
                if flag:
                    points.append(j)
                tokens.append(
                    dict(
                        t=t,
                        id=ids[t],
                        offset=offsets[t],
                        nll=v,
                        valid=v is not None,
                        threshold=threshold,
                        count=len(hist),
                        candidate=flag,
                        above_threshold=triggered,
                        first_event_protected=t < guard,
                        block=start,
                        history=t - lo if j or not start else prev_history,
                    )
                )
            prev_history = end - lo
            nll.extend(loss)
            initial.extend(start + j for j in points)
        graphs = {}
        for mode in modes:
            prev = cuts[mode]
            if buffer_limit is not None:
                # Each refinement mode has its own last cut, but the Key tail is shared.
                offset = (
                    min(start - prev[-1], buffer_limit) if prev and cfg.get("buffer", True) else 0
                )
            else:
                available = tail.size(-2) if growing and tail is not None else size
                if accumulate:
                    # For variable updates, use the preceding update as the buffer.
                    available = min(available, previous_size) if start else 0
                offset = (
                    start - prev[-1]
                    if cfg.get("buffer", True) and prev and prev[-1] >= start - available
                    else 0
                )
            # The upstream search starts at offset + minimum. Rebase the
            # candidate indices only, keeping all K and graph coordinates intact.
            # After the first cut, the previous cut takes over as the left bound.
            shift = max(0, guard - start - cfg["min_block_size"]) if not prev else 0
            if policy == "bidirectional":
                shift = 0
            if mode == "S" or not points:
                new, scores = points, []
            elif policy == "bidirectional":
                if offset not in graphs:
                    keys = torch.cat([tail[:, :, :, -offset:], k], dim=3) if offset else k
                    peak = max(peak, keys.shape[-2])
                    with span("gram", side=keys.shape[-2]):
                        if precision == "C":
                            keys = keys.float()
                        graphs[offset] = torch.einsum("blhtd,blhTd->btT", keys, keys)[0].cpu()
                metric = {
                    "SM": "modularity",
                    "SC": "conductance",
                    "SMC": "smc",
                    "SMC_RATIO": "smc_ratio",
                }[mode]
                minimum = cfg["min_block_size"]
                floor = max(0, (prev[-1] + minimum if prev else guard) - start)
                # The prefix guard applies only at the start of the Session.
                first_minimum = guard - start if not prev and start < guard < minimum else None
                if start == 0 and cfg.get("first_event_min_tokens") == 0:
                    # Split 0 has an empty left community. All other first positions are legal.
                    first_minimum = 1
                if not offset:
                    floor = max(floor, first_minimum or minimum)
                with span(metric, **joint.get(mode, {})):
                    new, scores = bidirectional(
                        lib,
                        graphs[offset],
                        points,
                        offset,
                        metric,
                        minimum,
                        radius,
                        floor,
                        precision,
                        joint.get(mode),
                        tie_break=tie_break,
                        first_minimum=first_minimum,
                        right_radius=right_radius,
                    )
            elif mode in joint:
                keys = torch.cat([tail[:, :, :, -offset:], k], dim=3) if offset else k
                if precision == "C":
                    keys = keys.float()
                peak = max(peak, keys.shape[-2])
                with span("gram", side=keys.shape[-2]):
                    graph = torch.einsum("blhtd,blhTd->btT", keys, keys)[0].cpu()
                with span(mode.lower(), **joint[mode]):
                    new, scores = smc.legacy(
                        lib, graph, points, offset, cfg["min_block_size"], shift, joint[mode]
                    )
            else:
                keys = torch.cat([tail[:, :, :, -offset:], k], dim=3) if offset else k
                peak = max(peak, keys.shape[-2])
                metric = {"SM": "modularity", "SC": "conductance", "IIS": "intra_inter_sim"}[mode]
                new, scores = refine(
                    lib,
                    keys.float() if precision == "C" else keys,
                    [j - shift for j in points],
                    offset + shift,
                    metric,
                    cfg["min_block_size"],
                )
                if accumulate:
                    native_trace(
                        points,
                        offset,
                        cfg["min_block_size"],
                        new,
                        scores,
                        metric,
                    )
                new = [j + shift for j in new]
            require(all(start + j >= guard for j in new), "cut in protected prefix")
            prev.extend(start + j for j in new)
            debug[mode].append(
                dict(
                    start=start,
                    initial=points,
                    refined=new,
                    offset=offset,
                    search_shift=shift if mode != "S" else 0,
                    search=scores,
                )
            )
        if event_kv is not None:
            event_kv.observe(start, new, end)
        previous_size = size
        if growing and (buffer_limit is not None or not accumulate):
            # A short update must not discard the unfinished event's earlier keys.
            history = torch.cat([tail, k], dim=3) if tail is not None else k
            limit = buffer_limit or cfg["max_block_size"]
            tail = history[:, :, :, -limit:].contiguous()
        else:
            tail = k
    require(len(tokens) == len(ids) == len(offsets), "lost tokens")
    valid = [v for v in nll if v is not None]
    result = {}
    for m in modes:
        final = cuts[m]
        if accumulate:
            final, merged, forced = accumulate_events(
                final, len(ids), cfg["min_block_size"], cfg["max_block_size"]
            )
        bounds, reasons = project(offsets, len(s["text"]), final, cfg["max_block_size"])
        result[m] = dict(
            sid=s["sid"],
            text_hash=s["text_hash"],
            bounds=bounds,
            reasons=[
                dict(
                    item,
                    reasons=[
                        ("surprise" if m == "S" else "refined") if reason == "semantic" else reason
                        for reason in item["reasons"]
                    ],
                )
                for item in reasons
            ],
            initial=initial,
            refined=cuts[m],
            tokens=tokens,
            token_count=len(tokens),
            global_base=s.get("base", 0),
            initial_chars=project(offsets, len(s["text"]), initial, len(ids) + 1)[0],
            refined_chars=project(offsets, len(s["text"]), cuts[m], len(ids) + 1)[0],
            hard_char_bounds=[0, len(s["text"])],
            valid_nll_count=len(valid),
            nll_sum=sum(valid),
            event_lengths=[b - a for a, b in zip(bounds, bounds[1:])],
            debug=debug[m],
            peak_side=peak,
            ppl=math.exp(sum(valid) / len(valid)) if valid else None,
        )
        if accumulate:
            result[m].update(
                final_cuts=sorted(final + forced), merged_cuts=merged, forced_cuts=forced
            )
    for mode, settings in joint.items():
        result[mode][mode.lower()] = settings
    return result


def updates(s, tok, step):
    text = s["text"]
    turns = s["turns"]
    if not turns and not text:
        # An empty Session has a hard boundary but no forward pass.
        return [], [], []
    ends = [t["span"][0] for t in turns[step::step]] + [len(text)]
    ids, offsets, stops = [], [], []
    start = 0
    for end in ends:
        x = tok(text[start:end], return_offsets_mapping=True, add_special_tokens=False)
        ids.extend(x.input_ids)
        offsets.extend((a + start, b + start) for a, b in x.offset_mapping)
        stops.append(len(ids))
        start = end
    require(ids == tok(text, add_special_tokens=False).input_ids, "tokenization mismatch")
    return ids, offsets, stops


def content_only(s):
    """Map text boundaries back to the original, attaching a line prefix to its content."""
    pieces, turns, boundaries = [], [], [0]
    for i, t in enumerate(s["turns"]):
        a, b = t["content_span"]
        left = t["span"][0]
        require(b == t["span"][1] and s["text"][left:a] == t["speaker"] + ": ", "invalid role span")
        if i:
            require(s["text"][boundaries[-1] : left] == "\n", "invalid turn separator")
            pieces.append("\n")
            boundaries.append(left)
        begin = len(boundaries) - 1
        pieces.append(s["text"][a:b])
        boundaries.extend(range(a + 1, b + 1))
        turns.append({"span": [begin, len(boundaries) - 1]})
    require(boundaries[-1] == len(s["text"]), "incomplete content mapping")
    return {"text": "".join(pieces), "turns": turns}, boundaries


def segment(s, model, tok, cfg, modes, root, *, context=None):
    depth = len(model.model.layers)
    first = 20 if cfg["layer_policy"] == "native_abs20" else 20 * depth // 32
    require(first < depth, "native_abs20 requires >20 layers")
    layers = list(range(first, depth))
    window = min(model.config.max_position_embeddings, cfg["n_local"])
    unit = cfg.get("update_unit")
    stops = None
    include_role = cfg.get("include_role", True)
    require(type(include_role) is bool, "include_role must be boolean")
    source, mapping = (s, None) if include_role else content_only(s)
    with span("tokenize"):
        if unit in ("message", "round"):
            ids, offsets, stops = updates(source, tok, 1 if unit == "message" else 2)
        else:
            x = tok(source["text"], return_offsets_mapping=True, add_special_tokens=False)
            ids, offsets = x.input_ids, x.offset_mapping
            require(window > cfg["exc_block_size"], "context too short")
    if mapping is not None:
        offsets = [(mapping[a], mapping[b]) for a, b in offsets]
    cached = cfg.get("kv_cache", False)
    use_sink = cfg.get("attention_sink", cached)
    require(type(use_sink) is bool and (cached or not use_sink), "attention_sink requires kv_cache")
    sink = cfg["n_init"] if use_sink else 0
    recall = cfg.get("event_kv", {})
    require(
        isinstance(recall, dict) and type(recall.get("enabled", False)) is bool, "invalid event_kv"
    )
    enabled = recall.get("enabled", False)
    policy = recall.get("policy", "first_token")
    require(policy in ("first_token", "em_llm"), "invalid event KV policy")
    em = enabled and policy == "em_llm"
    if em:
        from .em_attention import EMEventKV

        require(
            not model.training and not getattr(model.config, "rope_scaling", None),
            "EM attention expects eval mode and unscaled RoPE",
        )
    scope = cfg.get("context_scope", "session")
    require(scope in ("session", "conversation", "full_conversation"), "invalid context_scope")
    shared = scope != "session"
    full = scope == "full_conversation"
    require(not shared or (context is not None and cached), "conversation requires in-memory state")
    require(not (enabled and full), "full history already contains all event KV")
    require(not shared or not cfg.get("kv_offload"), "conversation KV cannot be offloaded")
    if enabled:
        from .event_kv import EventKV

        require(
            cached and not cfg.get("kv_offload") and not cfg.get("persist_local_keys"),
            "event recall requires memory-only KV cache",
        )
        require(
            model.config.model_type in ("llama", "qwen2", "qwen3")
            and model.config._attn_implementation in ("eager", "sdpa"),
            "unsupported event KV backend",
        )
    rows = {}
    # Once retrieval starts each mode can generate different logits and boundaries.
    for subset in [[m] for m in modes] if enabled else [modes]:
        state = context.setdefault(subset[0] if enabled else "shared", {}) if shared else None
        base = state.get("position", 0) if shared else 0
        if shared and not em and base + len(ids) > model.config.max_position_embeddings:
            require(
                cfg.get("allow_rope_extrapolation") is True,
                "absolute positions exceed trained context; set allow_rope_extrapolation explicitly",
            )
        memory = None
        if enabled:
            if shared and "memory" in state:
                memory = state["memory"]
            else:
                memory = EMEventKV(cfg, sink, window, root, model) if em else EventKV(cfg, sink)
                if shared:
                    state["memory"] = memory
        blocks = forward(
            model,
            ids,
            layers,
            cfg.get("exc_block_size"),
            window,
            stops=stops,
            kv_cache=cached,
            sink=sink,
            event_kv=memory,
            state=state,
            full_history=full,
        )
        result = score(s, ids, offsets, blocks, native(root), subset, cfg, event_kv=memory)
        if shared:
            for row in result.values():
                row.update(
                    context_scope=scope,
                    context_start=base,
                    context_end=base + len(ids),
                    rope_extrapolated=not em
                    and base + len(ids) > model.config.max_position_embeddings,
                )
        if memory is not None:
            memory.flush(base + len(ids))
            result[subset[0]]["event_kv"] = memory.summary()
        rows.update(result)
    for r in rows.values():
        if stops is not None:
            r["update_ends"] = stops
        r.update(
            layers=layers,
            window=window,
            attention_context_mode="full_conversation_kv"
            if full
            else "em_llm_local_fixed_global"
            if em
            else "event_kv_absolute_positions"
            if enabled
            else "memory_kv_absolute_positions"
            if cached
            else "sliding_recompute_local_positions",
        )
        if not include_role:
            r.update(
                include_role=False,
                offset_space="original_text",
                model_text_length=len(source["text"]),
            )
        if cached:
            r.update(kv_cache=True, sink_tokens=sink, kv_offload=False)
    return rows
