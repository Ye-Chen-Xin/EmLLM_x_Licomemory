"""Three single-GPU workers, one paired A/B/C comparison per session and block size."""

import os
import sys
from pathlib import Path

import torch
import yaml

from lico_events import common as io
from lico_events.models import local, profile
from lico_events.segment import forward, native, score


def main(rank, supplement=False):
    cfg = yaml.safe_load(Path("configs/sweep_v31.yaml").read_text())
    base = Path(cfg["output"])
    base.mkdir(exist_ok=True)
    logdir = base / "supplement128" if supplement else base
    logdir.mkdir(exist_ok=True)
    io.trace = logdir / f"trace{rank}.jsonl"
    em = Path(cfg["repos"]["em"])
    lib = native(em)
    params = cfg["segment"]
    name = params["profile"]
    modes = params["modes"]
    p = profile(cfg, name)
    meta = {
        "profiles": {"segment": p},
        "runtime": cfg["runtime"],
        "modes": modes,
        "devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "code": io.sha(
            {
                str(f): io.filehash(f)
                for f in [Path(__file__).relative_to(Path.cwd()), *Path("lico_events").glob("*.py")]
            }
        ),
        "upstream": io.sha(io.inventory(em, {".py", ".yaml"})),
    }
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    model, tok = local(p, cfg["runtime"])
    layers = list(range(20, len(model.model.layers)))
    window = min(params["n_local"], model.config.max_position_embeddings)
    for i in (range(rank, 10, 5) if supplement else range(10)):
        block = 128 if supplement else (2048, 512, 256)[(rank + i) % 3]
        cid = f"c{i}"
        source = io.load(Path("artifacts/v2.0.0") / cid / "source", "source")
        rows = {k: [] for k in "ABC"}
        settings = {k: dict(params, exc_block_size=block, graph_precision=k) for k in rows}
        for s in source["data"]["sessions"]:
            print(cid, block, s["sid"], flush=True)
            with io.span("session", cid=cid, block=block, sid=s["sid"]):
                x = tok(s["text"], return_offsets_mapping=True, add_special_tokens=False)
                blocks = list(forward(model, x.input_ids, layers, block, window))
                for k, results in rows.items():
                    with io.span("score", precision=k):
                        row = score(
                            s, x.input_ids, x.offset_mapping, blocks, lib, modes, settings[k]
                        )
                    for r in row.values():
                        r.update(
                            layers=layers,
                            window=window,
                            attention_context_mode="sliding_recompute_local_positions",
                        )
                    results.append(row)
        for k, data in rows.items():
            out = base / f"b{block}_{k}" / cid
            sid = io.save(
                out / "source", "source", source["data"], source["parents"], source["config"], True
            )
            assert sid == source["id"]
            for mode in modes:
                io.save(
                    out / "segment" / name / mode,
                    "segments",
                    [r[mode] for r in data],
                    {"source": sid},
                    dict(meta, mode=mode, segment=settings[k]),
                    True,
                )


if __name__ == "__main__":
    main(int(sys.argv[1]), "--128" in sys.argv)
