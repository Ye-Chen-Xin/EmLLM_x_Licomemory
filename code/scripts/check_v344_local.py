"""Isolate the local backend and rotary arithmetic before any history is recalled."""

from unittest.mock import patch
import math
import torch
import yaml
from lico_events import models
from lico_events.common import load, require
from lico_events.segment import segment
from lico_events.em_attention import upstream
from scripts.sweep_v344 import BASE, ROOT, MODELS
from scripts.report_v344 import write


def main():
    folder = ROOT / "qwen" / "em_llm"
    config = yaml.safe_load((folder / "server.yaml").read_text())
    cfg = config["segment"]
    root = config["repos"]["em"]

    def rows(arm):
        path = ROOT / "qwen" / arm / "c0/segment" / MODELS["qwen"] / "SM"
        return load(path, "segments")["data"][:6]

    ref = rows("first_token")
    sessions = load(BASE / "c0/source", "source")["data"]["sessions"][:6]
    model, tok = models.local(models.profile(config, MODELS["qwen"]), config["runtime"])
    lib = upstream(root)

    def hf_rotate(self, x, length, right, cos, sin):
        c = cos[..., right - length : right, :].to(x.dtype)
        s = sin[..., right - length : right, :].to(x.dtype)
        return x * c + self.rotate_half(x) * s

    def sdpa(self, q, k, v, **kw):
        require(kw["get_score"] and kw["end"] and k.size(-2) < 4096, "local only")
        n = q.size(-2)
        g = q.size(1) // k.size(1)
        k, v = [x.repeat_interleave(g, dim=1).contiguous() for x in (k, v)]
        mask = None
        if k.size(-2) > n and n > 1:
            mask = torch.full(
                (n, k.size(-2)), torch.finfo(q.dtype).min, dtype=q.dtype, device=q.device
            ).triu(k.size(-2) - n + 1)
        self.ret = torch.nn.functional.scaled_dot_product_attention(
            q.contiguous(), k, v, attn_mask=mask, is_causal=mask is None and n > 1
        )
        # No eviction, so the scores cannot influence any outputs in this check.
        self.score_list = [torch.zeros_like(k[..., 0])]

    out = []

    def measure(rot, backend, data):
        require(not any(s["event_kv"]["updates"] for s in data), "unexpected recall")
        loss = sum(s["nll_sum"] for s in data)
        count = sum(s["valid_nll_count"] for s in data)
        out.append(
            dict(
                rotation=rot,
                attention=backend,
                ppl=round(math.exp(loss / count), 5),
                changes=sum(a["initial"] != b["initial"] for a, b in zip(data, ref, strict=True)),
                max_abs_nll_delta=max(
                    abs(x["nll"] - y["nll"])
                    for a, b in zip(data, ref)
                    for x, y in zip(a["tokens"], b["tokens"])
                    if x["valid"]
                ),
            )
        )

    measure("hf", "sdpa", ref)
    measure("em", "em", rows("em_llm"))
    rotary = lib.RotaryEmbeddingESM
    dot = lib.dot_product_attention.TorchMultiStageDotProductAttention
    for rot, backend in [("hf", "em"), ("em", "sdpa"), ("hf", "sdpa")]:
        context = {}
        with (
            patch.object(
                rotary,
                "apply_rotary_pos_emb",
                hf_rotate if rot == "hf" else rotary.apply_rotary_pos_emb,
            ),
            patch.object(dot, "append", sdpa if backend == "sdpa" else dot.append),
        ):
            data = [
                segment(s, model, tok, cfg, ["SM"], root, context=context)["SM"] for s in sessions
            ]
        measure(rot, backend, data)
    print(out)
    write("qwen_local_check.csv", out)


if __name__ == "__main__":
    main()
