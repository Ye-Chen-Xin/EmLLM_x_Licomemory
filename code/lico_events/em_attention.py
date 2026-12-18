"""EM-LLM two-stage prefill for single-conversation HF inference."""

from functools import lru_cache, partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from .common import require
from .event_kv import EventKV


@lru_cache(maxsize=1)
def upstream(root):
    # Load only the reference attention package, not the full EM model launcher.
    path = Path(root).resolve() / "em_llm/attention/__init__.py"
    spec = spec_from_file_location("_lico_em_attention", path)
    lib = module_from_spec(spec)
    sys.modules[spec.name] = lib
    spec.loader.exec_module(lib)
    return lib


def rotary(lib, frequencies):
    # The upstream constructor allocates on CUDA:0. Use the loaded model's
    # frequencies on each layer's actual device, including CPU in tests.
    class Rotary(lib.RotaryEmbeddingESM):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.distance_scale = 1
            self.register_buffer("inv_freq", frequencies.float())
            self._seq_len_cached = -1
            self._cos_cached = self._sin_cached = None

    return Rotary()


class EMEventKV(EventKV):
    """Store raw K/V and accumulate the local probability mass received per head."""

    def __init__(self, cfg, sink, window, root, model):
        super().__init__(cfg, sink)
        self.lib = upstream(root)
        self.window = window
        self.repr_topk = cfg["event_kv"].get("repr_topk", 4)
        require(type(self.repr_topk) is int and self.repr_topk > 0, "invalid repr_topk")
        self.num_heads = model.config.num_attention_heads
        self.num_heads_kv = model.config.num_key_value_heads
        self.dim_head = model.model.layers[0].self_attn.head_dim
        self.freq = model.model.rotary_emb.inv_freq
        require(self.freq.numel() * 2 == self.dim_head, "requires full-head RoPE")
        self.rotaries = {}
        self.sinks = {}
        self.local_scores = {}
        self.outgoing = 0

    def _from_group_kv(self, k):
        return self.lib.context_manager.ContextManager._from_group_kv(self, k)

    def representative(self, raw, scores):
        keys, _ = self.lib.context_manager.ContextManager.get_block_k(self, raw, scores)
        return keys.mean(dim=-2).flatten()

    def archive(self, cache, start):
        # Complete a block only after its last token has left local attention.
        end = max(0, start - self.window)
        if end <= self.outgoing:
            return
        n = end - self.outgoing
        keep = min(n, max(0, self.sink - self.outgoing))
        fresh = []
        a = self.spans[-1][1] if self.spans else self.sink
        for b in self.ends[len(self.spans) :]:
            if b > end:
                break
            fresh.append((a, b))
            a = b
        for i, pair in enumerate(cache):
            scores = self.local_scores[i]
            require(
                scores.shape[-1] == pair[0].size(-2) == self.window + n,
                "misaligned attention history",
            )
            if keep:
                part = tuple(x[..., :keep, :].clone() for x in pair)
                if i in self.sinks:
                    part = tuple(torch.cat([x, y], -2) for x, y in zip(self.sinks[i], part))
                self.sinks[i] = part
            k, v = (x[..., keep:n, :] for x in pair)
            mass = scores[..., keep:n]
            if i in self.pending:
                old_k, old_v, old_mass = self.pending[i]
                k, v = torch.cat([old_k, k], -2), torch.cat([old_v, v], -2)
                mass = torch.cat([old_mass, mass], -1)
            pos = 0
            for left, right in fresh:
                limit = pos + right - left
                raw = k[..., pos:limit, :].clone()
                rep = self.representative(raw[0], mass[0, :, pos:limit])
                self.reps.setdefault(i, []).append(rep)
                self.bank.setdefault(i, []).append((raw, v[..., pos:limit, :].clone()))
                pos = limit
            self.pending[i] = (
                k[..., pos:, :].clone(),
                v[..., pos:, :].clone(),
                mass[..., pos:].clone(),
            )
            self.local_scores[i] = scores[..., n:].clone()
        self.outgoing = end
        self.spans.extend(fresh)

    def choose(self, i, global_q):
        if not self.spans:
            return []
        if self.spans[-1][1] - self.sink <= self.sim_budget:
            return list(range(len(self.spans)))
        query = global_q.mean(dim=2).flatten()
        similarities = torch.stack(self.reps[i]) @ query
        return self.route(i, similarities.argsort(descending=True, stable=True).tolist())

    def attend(self, att, record, hidden_states, past_key_value, **kwargs):
        i = att.layer_idx
        n = hidden_states.size(1)

        def project(proj, norm=None):
            x = proj(hidden_states).view(1, n, -1, self.dim_head)
            if norm is not None:
                x = norm(x)
            return x.transpose(1, 2).contiguous()

        q = project(att.q_proj, getattr(att, "q_norm", None))
        raw = project(att.k_proj, getattr(att, "k_norm", None))
        v = project(att.v_proj)
        k, v = past_key_value.update(raw, v, i)
        if q.device not in self.rotaries:
            self.rotaries[q.device] = rotary(self.lib, self.freq.to(q.device))
        rope = self.rotaries[q.device]
        lq, lk = rope(q, k)
        gq = rope.apply_rotary_pos_emb_one_angle(q, self.window)
        selected = self.choose(i, gq)
        if record is not None:
            self.record_selection(record, i, selected)
        parts = [self.bank[i][j] for j in selected]
        if i in self.sinks:
            parts.append(self.sinks[i])
        if i in self.pending and self.pending[i][0].size(-2):
            parts.append(self.pending[i][:2])
        # During this update some positions move from local to global. The
        # complement mask ensures each key is seen exactly once by each query.
        overlap = max(0, k.size(-2) - self.window)
        if overlap:
            parts.append((k[..., :overlap, :], v[..., :overlap, :]))
        dot = self.lib.dot_product_attention.TorchMultiStageDotProductAttention(
            q.shape, q.dtype, q.device
        )
        dot.append(lq, lk, v, sliding_window=self.window, get_score=True, end=not parts)
        if parts:
            gk, gv = (torch.cat(items, dim=-2) for items in zip(*parts))
            dot.append(
                gq,
                gk,
                gv,
                sliding_window=(gk.size(-2) + self.window - n, self.window),
                complement_sliding_window=True,
                end=True,
            )
        output, scores = dot.get_result()
        mass = scores[0].float()
        if i in self.local_scores:
            mass[..., :-n].add_(self.local_scores[i])
        self.local_scores[i] = mass
        return att.o_proj(output.transpose(1, 2).reshape(1, n, -1)), None

    def bind(self, model, start, stop, stack):
        record = None
        if self.spans:
            record = dict(
                start=start,
                stop=stop,
                evicted_until=self.outgoing,
                available=len(self.spans),
                selected=[],
            )
            self.trace.append(record)
        for layer in model.model.layers:
            att = layer.self_attn
            stack.enter_context(patch.object(att, "forward", partial(self.attend, att, record)))

    def summary(self):
        result = super().summary()
        result.update(
            query="block_mean_per_layer",
            representation="attention_topk_pre_rope",
            repr_topk=self.repr_topk,
            global_rope_index=self.window - 1,
            local_window=self.window,
        )
        return result
