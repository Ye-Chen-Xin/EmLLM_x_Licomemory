"""Prefix-by-prefix SM probe. One message or two consecutive messages per update."""

import os
import sys
from pathlib import Path

import torch

from lico_events import common as io
from lico_events.models import local
from lico_events.segment import forward, native, score, updates
from lico_events.source import replay


def main(unit, cid):
    step = {"message": 1, "round": 2}[unit]
    name = "q25_7b_inst"
    root = Path("artifacts/v3.1.0/b256_C") / cid
    src = io.load(root / "source", "source")
    ref = io.load(root / "segment" / name / "SM", "segments")
    meta = ref["config"].copy()
    cfg = dict(meta["segment"], exc_block_size=None, update_unit=unit, modes=["SM"])
    meta.update(
        segment=cfg,
        modes=["SM"],
        devices=os.environ["CUDA_VISIBLE_DEVICES"],
        code=io.sha([io.filehash(Path(__file__)), io.filehash(Path("lico_events/segment.py"))]),
    )
    out = Path("artifacts/v3.1.1") / (unit + "_C") / cid
    sid = io.save(out / "source", "source", src["data"], src["parents"], src["config"], True)
    io.trace = out / "trace.jsonl"
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok = local(meta["profiles"]["segment"], meta["runtime"])
    lib = native("../documents/EM-LLM-model-main")
    layers = list(range(20, len(model.model.layers)))
    rows = []
    for s, old in zip(src["data"]["sessions"], ref["data"]):
        ids, offsets, stops = updates(s, tok, step)
        assert ids == [t["id"] for t in old["tokens"]]
        blocks = forward(model, ids, layers, None, cfg["n_local"], stops=stops)
        row = score(s, ids, offsets, blocks, lib, ["SM"], cfg)["SM"]
        row.update(
            layers=layers,
            window=cfg["n_local"],
            update_ends=stops,
            attention_context_mode="sliding_recompute_local_positions",
        )
        rows.append(row)
        print(s["sid"], len(stops), len(row["refined"]), flush=True)
    path = out / "segment" / name / "SM"
    io.save(path, "segments", rows, {"source": sid}, meta, True)
    replay(src, io.load(path, "segments"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "c0")
