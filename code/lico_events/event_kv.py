"""In-memory event recall for causal Hugging Face prefill. No persistent KV."""

from math import ceil

import torch

from .common import require


class _ReadThrough:
    """Return retrieved slots only to this attention call. Keep the local cache clean."""

    def __init__(self, cache, pairs):
        self.cache = cache
        self.pairs = pairs

    def update(self, *args, **kwargs):
        local = self.cache.update(*args, **kwargs)
        return tuple(
            torch.cat([p[i] for p in self.pairs] + [x], dim=-2) for i, x in enumerate(local)
        )


class EventKV:
    """One instance per context and segmentation mode. Token spans are half-open."""

    def __init__(self, cfg, sink):
        self.budget = cfg["event_kv"]["n_mem"]
        self.minimum, self.maximum = cfg["min_block_size"], cfg["max_block_size"]
        require(
            type(self.budget) is int and self.budget >= self.maximum >= self.minimum > 0,
            "event_kv.n_mem must fit a complete max_block_size event",
        )
        options = cfg["event_kv"]
        enabled = options.get("use_contiguity_buffer", False)
        require(type(enabled) is bool, "use_contiguity_buffer must be boolean")
        self.adj_budget = 0
        if enabled:
            fraction = options.get("contiguity_buffer_size", 0.3)
            require(
                type(fraction) in (float, int) and 0 < fraction < 1,
                "contiguity_buffer_size must be a fraction in (0, 1)",
            )
            self.adj_budget = ceil(self.budget * fraction)
        self.sim_budget = self.budget - self.adj_budget
        require(self.sim_budget >= self.maximum, "similarity budget must fit max_block_size")
        self.session_edges = set()
        self.neighbors = {}
        self.retained = {}
        self.sink = self.evicted = self.closed = sink
        self.ends = []
        self.spans = []
        self.pending = {}
        self.bank = {}
        self.reps = {}
        self.trace = []
        self.base = 0

    def flush(self, end):
        """Close the short tail at a hard boundary, even below the minimum."""
        if end > self.closed:
            self.ends.append(end)
            self.closed = end
        self.session_edges.add(end)
        self.base = end

    def observe(self, start, cuts, stop):
        # Consume only this update's refined positions. Never flush the open tail here.
        start += self.base
        stop += self.base
        for end in [*(start + t for t in cuts), stop]:
            if end <= self.closed:
                continue
            while end - self.closed >= self.maximum:
                self.closed += self.maximum
                self.ends.append(self.closed)
            if end < stop and end - self.closed >= self.minimum:
                self.closed = end
                self.ends.append(end)

    def evict(self, cache, end):
        """Archive only KV slots about to leave the local cache, excluding the sink."""
        if end <= self.evicted:
            return
        n = end - self.evicted
        require(cache.get_seq_length() >= self.sink + n, "missing outgoing KV")
        fresh = []
        left = self.spans[-1][1] if self.spans else self.sink
        for right in self.ends[len(self.spans) :]:
            if right > end:
                break
            fresh.append((left, right))
            left = right
        for i, pair in enumerate(cache):
            tail = tuple(x[..., self.sink : self.sink + n, :].clone() for x in pair)
            if i in self.pending:
                tail = tuple(torch.cat([a, b], dim=-2) for a, b in zip(self.pending[i], tail))
            pos = 0
            for a, b in fresh:
                block = tuple(x[..., pos : pos + b - a, :].clone() for x in tail)
                self.bank.setdefault(i, []).append(block)
                # Post-RoPE per-KV-head mean, kept on the layer device.
                self.reps.setdefault(i, []).append(block[0][0].float().mean(dim=1))
                pos += b - a
            self.pending[i] = tuple(x[..., pos:, :].clone() for x in tail) if pos else tail
        self.spans.extend(fresh)
        self.evicted = end

    def select(self, layer, att, kwargs):
        if self.spans[-1][1] - self.sink <= self.sim_budget:
            return list(range(len(self.spans)))
        # Only the first token is visible to every prediction in this update.
        hidden = kwargs["hidden_states"][:, :1]
        q = att.q_proj(hidden).view(1, 1, -1, att.head_dim)
        if hasattr(att, "q_norm"):
            q = att.q_norm(q)
        cos, sin = kwargs["position_embeddings"]
        x, y = q.chunk(2, dim=-1)
        q = q * cos[:, :1, None] + torch.cat([-y, x], dim=-1) * sin[:, :1, None]
        reps = torch.stack(self.reps[layer])
        grouped = q.float().reshape(reps.shape[1], -1, att.head_dim).sum(dim=1)
        scores = (reps * grouped).sum(dim=(-1, -2))
        order = scores.argsort(descending=True, stable=True).tolist()
        return self.route(layer, order)

    def route(self, layer, order):
        """Keep score order for expansion, temporal order for the attention call."""
        remaining = self.sim_budget
        chosen = []
        for j in order:
            a, b = self.spans[j]
            if b - a <= remaining:
                chosen.append(j)
                remaining -= b - a
                if not remaining:
                    break
        if not self.adj_budget:
            return sorted(chosen)

        remaining = self.adj_budget
        seen = set(chosen)
        adjacent = []

        def add(j):
            nonlocal remaining
            if j in seen or not 0 <= j < len(self.spans):
                return
            a, b = self.spans[j]
            if b - a <= remaining:
                remaining -= b - a
                seen.add(j)
                adjacent.append(j)

        for j in chosen:
            a, b = self.spans[j]
            if b not in self.session_edges:
                add(j + 1)
            if a not in self.session_edges:
                add(j - 1)
            if not remaining:
                break
        # Fresh neighbors first. The previous buffer is already newest-first.
        fresh = len(adjacent)
        for j in self.neighbors.get(layer, ()):
            if not remaining:
                break
            add(j)
        self.neighbors[layer] = adjacent
        self.retained[layer] = len(adjacent) - fresh
        return sorted(seen)

    def record_selection(self, record, layer, selected):
        require(selected and layer == len(record["selected"]), "unexpected layer order")
        record["selected"].append(selected)
        if self.adj_budget:
            record.setdefault("adjacent", []).append(self.neighbors.get(layer, []))
            record.setdefault("retained", []).append(self.retained.get(layer, 0))

    def install(self, model, start, stop, handles):
        if not self.spans:
            return
        record = dict(
            start=start,
            stop=stop,
            evicted_until=self.evicted,
            available=len(self.spans),
            selected=[],
        )
        self.trace.append(record)

        def recall(att, args, kwargs):
            layer = att.layer_idx
            selected = self.select(layer, att, kwargs)
            self.record_selection(record, layer, selected)
            count = sum(self.spans[j][1] - self.spans[j][0] for j in selected)
            mask = kwargs.get("attention_mask")
            if mask is None:
                require(stop - start == 1, "missing causal attention mask")
            else:
                require(
                    mask.ndim == 4 and mask.is_floating_point(), "expected additive attention mask"
                )
                kwargs["attention_mask"] = torch.nn.functional.pad(mask, (count, 0), value=0.0)
            kwargs["past_key_value"] = _ReadThrough(
                kwargs["past_key_value"], [self.bank[layer][j] for j in selected]
            )
            return args, kwargs

        for layer in model.model.layers:
            handles.append(layer.self_attn.register_forward_pre_hook(recall, with_kwargs=True))

    def summary(self):
        trace, self.trace = self.trace, []
        result = dict(
            n_mem=self.budget,
            spans=list(self.spans),
            updates=trace,
            query="first_token_per_layer",
            representation="mean_post_rope_key",
        )
        if self.adj_budget:
            result.update(
                similarity_budget=self.sim_budget,
                contiguity_budget=self.adj_budget,
                neighbor_scope="session",
                neighbor_offsets=[1, -1],
            )
        return result
