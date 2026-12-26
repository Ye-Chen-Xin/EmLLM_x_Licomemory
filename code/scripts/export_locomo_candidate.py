"""Export the selected LoCoMo10 segmentation for the local viewer, without tensor dumps."""

import argparse
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import yaml

from lico_events import common as io
from lico_events.source import replay
from scripts.locomo_search import DATA, OUT, PROFILE, read, task_name
from scripts.segment_quality import measure

ROOT = Path("artifacts/v3.4.6/locomo10/fixed512/em_llm-g3.5")
CANDIDATE = ["fixed", "recall", "SM", 3.5]


def compact(row):
    # Preserve every original character boundary and the viewer's search displacements.
    row["tokens"] = [{"offset": t["offset"]} for t in row["tokens"]]
    for b in row["debug"]:
        b["search"] = [{k: q[k] for k in ("initial", "selected")} for q in b["search"]]
    for update in row["event_kv"]["updates"]:
        for k in ("selected", "adjacent", "retained"):
            update.pop(k, None)
    return row


def export(i, cfg, profile, model, tok, gaps):
    from lico_events import segment
    from lico_events.__main__ import run
    from scripts.segment_viewer import detail

    cid = f"c{i}"
    root = ROOT / cid
    target = root / "segment" / PROFILE / "SM"
    start = time.monotonic()
    run(argparse.Namespace(stage="prepare", conversation=cid, resume=True), cfg, root)
    src = io.load(root / "source", "source")
    if (target / "_SUCCESS").is_file():
        detail(target, None)
        return
    print(io.now(), "start", cid, flush=True)
    context, rows, counts = {}, [], Counter()
    for s in src["data"]["sessions"]:
        io.require(shutil.disk_usage(ROOT).free > 10 * 1024**3, "low disk")
        row = segment.segment(
            s, model, tok, cfg["segment"], ["SM"], cfg["repos"]["em"], context=context
        )["SM"]
        counts.update(measure(s, row, gaps[s["sid"]], counts["tokens"]))
        rows.append(compact(row))
    ref = read(OUT / "jobs" / (task_name([i, *CANDIDATE]) + ".json"))["rows"][0]["counts"]
    io.require(dict(counts) == ref, f"{cid} differs from screening results")
    parents = {"source": src["id"]}
    for whole in (False, True):
        replay(src, {"parents": parents, "data": rows}, whole_messages=whole)
    config = {
        "mode": "SM",
        "modes": ["SM"],
        "segment": cfg["segment"],
        "profiles": {"segment": profile},
        "runtime": cfg["runtime"],
        "devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "export": "viewer_offsets_only",
        "dataset_sha256": io.filehash(DATA),
        "code": io.sha(
            [
                io.filehash(Path(p))
                for p in (
                    __file__,
                    "lico_events/segment.py",
                    "lico_events/event_kv.py",
                    "lico_events/em_attention.py",
                    "scripts/native_scores.py",
                )
            ]
        ),
    }
    io.require(len(io.encode(rows)) < 8 * 1024**2, "unexpected export size")
    io.save(target, "segments", rows, parents, config)
    sessions = detail(target, None)["sessions"]
    io.require(sum(s["counts"]["events"] for s in sessions) == counts["events"], "event count")
    elapsed = time.monotonic() - start
    io.write(root / "verified.json", {"seconds": elapsed, "counts": counts, "finished": io.now()})
    print(io.now(), "verified", cid, counts["events"], round(elapsed, 2), flush=True)


def main():
    import torch

    from lico_events import models, segment
    from scripts.native_scores import contiguous_scoring

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slot", type=int, choices=[0, 1])
    slot = parser.parse_args().slot
    io.require(torch.cuda.device_count() == 1, "select one GPU per worker")
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = yaml.safe_load((OUT / "candidate.yaml").read_text())
    cfg["output"] = str(ROOT)
    cfg["segment"]["export_token_trace"] = False
    settings = read(OUT / "settings.json")
    io.require(io.filehash(DATA) == settings["dataset"], "different LoCoMo10 input")
    io.require(read(OUT / "complete.json")["candidate"] == CANDIDATE, "different winner")
    io.require(
        cfg["segment"]["modes"] == ["SM"] and not cfg["runtime"]["allow_paid_api"],
        "unexpected config",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    io.require(shutil.disk_usage(ROOT).free > 10 * 1024**3, "low disk")
    with io.lock(ROOT):
        settings_file = ROOT / "server.yaml"
        if settings_file.is_file():
            io.require(cfg == yaml.safe_load(settings_file.read_text()), "different export config")
        else:
            settings_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    profile = settings["model"]
    io.require(
        Path(profile["path"]).resolve() == (Path(cfg["models"]) / profile["id"]).resolve(),
        "different model path",
    )
    gaps = json.loads((OUT / "distances.json").read_bytes())
    model, tok = models.local(profile, cfg["runtime"])
    with torch.inference_mode(), contiguous_scoring(segment):
        for i in range(slot, 10, 2):
            export(i, cfg, profile, model, tok, gaps[str(i)])
            torch.cuda.empty_cache()
    print(io.now(), "complete", slot)


if __name__ == "__main__":
    main()
