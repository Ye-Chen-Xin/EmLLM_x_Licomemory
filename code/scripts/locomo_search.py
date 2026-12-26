"""LoCoMo10 native-left search. Save counts per conversation, no KV, prompts or model output."""

import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import yaml

from lico_events import common as io
from lico_events.source import prepare
from scripts.segment_quality import measure, topic_distances

OUT = Path("results/locomo10-native-search")
DATA = Path("data/locomo10.json")
CONFIG = Path("configs/server.yaml")
PROFILE = "llama3_8b_inst"
MODES = ("S", "SM", "SC", "IIS")
ARMS = ("reset", "recall", "local", "full")
UNITS = ("message", "fixed")
GAMMAS = (2.5, 3.0, 3.5, 4.0)
DEV = (1, 3, 9)
TEST = tuple(i for i in range(10) if i not in DEV)
MIB = 1024**2


def read(p):
    return json.loads(p.read_bytes())


def space():
    io.require(shutil.disk_usage(OUT).free >= 10 * 1024**3, "less than 10 GiB free")
    used = 0
    for p in OUT.rglob("*"):
        try:
            used += p.stat().st_blocks * 512
        except FileNotFoundError:
            # A concurrent worker just renamed its temporary file.
            continue
    io.require(used < 32 * MIB, "32 MiB limit")


def sources():
    io.require(io.filehash(DATA) == read(DATA.with_suffix(".source.json"))["sha256"], "data hash")
    rows = read(DATA)
    io.require(len(rows) == 10, "expected LoCoMo10")
    return [prepare(row, f"c{i}")[0]["sessions"] for i, row in enumerate(rows)]


def get_cfg(unit, arm, gamma):
    cfg = yaml.safe_load(CONFIG.read_text())
    s = cfg["segment"]
    s.update(
        surprisal_threshold_gamma=gamma,
        modes=list(MODES),
        context_scope={"reset": "session", "full": "full_conversation"}.get(arm, "conversation"),
        allow_rope_extrapolation=arm in ("local", "full"),
    )
    s["mode_overrides"]["IIS"] = {
        "similarity_refinement": True,
        "similarity_metric": "intra_inter_sim",
    }
    if arm != "recall":
        s["event_kv"] = {"enabled": False, "n_mem": 4096}
    if unit == "fixed":
        s.pop("update_unit")
        s["exc_block_size"] = 512
    io.require(
        s["search_policy"] == "native"
        and not s["persist_local_keys"]
        and s["graph_precision"] == "C"
        and s["profile"] == PROFILE,
        "unexpected segment settings",
    )
    return cfg


def setup():
    import torch

    from lico_events import models

    io.require(torch.cuda.device_count() == 1, "select one device")
    OUT.mkdir(mode=0o700)
    space()
    src = sources()
    cfg = get_cfg("message", "recall", 3.0)
    profile = models.profile(cfg, PROFILE)
    bge = Path("models/BAAI/bge-m3")
    io.write(
        OUT / "settings.json",
        {
            "start": io.now(),
            "model": profile,
            "semantic_model": str(bge),
            "bge_weights": io.filehash(bge / "pytorch_model.bin"),
            "dataset": io.filehash(DATA),
            "config_hash": io.filehash(CONFIG),
            "segment": cfg["segment"],
            "dev": DEV,
            "test": TEST,
            "units": UNITS,
            "arms": ARMS,
            "modes": MODES,
            "gammas": GAMMAS,
        },
    )
    print(io.now(), "setup", profile["id"], flush=True)
    gaps = topic_distances(src, bge)
    space()
    io.write(OUT / "distances.json", gaps)
    print(
        io.now(), "topic gaps", sum(len(d) for v in gaps.values() for d in v.values()), flush=True
    )


def screen_jobs():
    # A task comprises one independent attention trajectory for one conversation.
    jobs = []
    for i in DEV:
        for unit in UNITS:
            for arm in ("reset", "local", "full"):
                jobs.append((i, unit, arm, "grid", 0))
        for g in (3.0, 3.5, 2.5, 4.0):
            for m in ("SM", "IIS", "S", "SC"):
                for unit in UNITS:
                    jobs.append((i, unit, "recall", m, g))
    return jobs


def task_name(job):
    return "c" + "-".join(map(str, job))


def run_one(job, model, tok, sessions, gaps):
    from contextlib import nullcontext
    from unittest.mock import patch

    from lico_events import segment as seg

    i, unit, arm, mode, g = job
    grid = mode == "grid"
    io.require(not grid or arm != "recall", "recall must run independently")
    cfg = get_cfg(unit, arm, 3.0 if grid else g)
    modes = MODES if grid else (mode,)
    score = seg.score

    def all_gammas(s, ids, offsets, blocks, lib, modes, params, *, event_kv):
        io.require(event_kv is None, "cannot share recalled KV")
        # Only this session's activations are retained, on the device.
        blocks = list(blocks)
        results = {}
        for gamma in GAMMAS:
            p = dict(params, surprisal_threshold_gamma=gamma)
            for m, r in score(s, ids, offsets, blocks, lib, modes, p).items():
                results[(m, gamma)] = r
        return results

    context = {}
    counts = {}
    with patch.object(seg, "score", all_gammas) if grid else nullcontext():
        for s in sessions:
            io.require(shutil.disk_usage(OUT).free >= 10 * 1024**3, "low disk")
            rows = seg.segment(
                s, model, tok, cfg["segment"], modes, cfg["repos"]["em"], context=context
            )
            for key, row in rows.items():
                m, gamma = key if grid else (key, g)
                c = counts.setdefault((m, gamma), Counter())
                c.update(measure(s, row, gaps[s["sid"]], c["tokens"]))
    return [
        {"cid": i, "unit": unit, "arm": arm, "mode": m, "gamma": gamma, "counts": c}
        for (m, gamma), c in counts.items()
    ]


def work(phase):
    import fcntl
    import gc
    import logging
    import traceback

    import torch

    from lico_events import models, segment
    from scripts.native_scores import contiguous_scoring

    logging.disable(logging.WARNING)
    io.require(torch.cuda.device_count() == 1, "select one GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    io.require(dev.startswith("GPU-") and "," not in dev, "select a single GPU by UUID")
    space()
    settings = read(OUT / "settings.json")
    io.require(
        settings["config_hash"] == io.filehash(CONFIG) and settings["dataset"] == io.filehash(DATA),
        "inputs changed",
    )
    jobs = screen_jobs() if phase == "screen" else read(OUT / "validation.json")
    results = OUT / "jobs"
    results.mkdir(exist_ok=True)
    src, gaps = sources(), read(OUT / "distances.json")
    print(io.now(), dev, phase, "loading")
    model, tok = models.local(settings["model"], get_cfg("message", "recall", 3.0)["runtime"])
    failures = 0
    with torch.inference_mode(), contiguous_scoring(segment):
        for job in jobs:
            path = results / (task_name(job) + ".json")
            if path.exists():
                continue
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                space()
                print(io.now(), "start", path.stem)
                t = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                try:
                    i = job[0]
                    rows = run_one(job, model, tok, src[i], gaps[str(i)])
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - t
                    space()
                    io.write(
                        path,
                        {
                            "job": job,
                            "submitted_by": phase,
                            "device": dev,
                            "finished": io.now(),
                            "elapsed": elapsed,
                            "peak_mib": torch.cuda.max_memory_allocated() // MIB,
                            "scoring": "contiguous",
                            "rows": rows,
                        },
                    )
                    print(io.now(), "done", path.stem, round(elapsed, 2), len(rows))
                    failures = 0
                except Exception as exc:
                    traceback.print_exc(limit=6)
                    failures += 1
                    if isinstance(exc, torch.cuda.OutOfMemoryError) or failures >= 2:
                        raise
                gc.collect()
                torch.cuda.empty_cache()
    print(io.now(), "worker finished", phase)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "setup":
        setup()
    elif sys.argv[1] in ("screen", "validate"):
        work(sys.argv[1])
    else:
        raise SystemExit("use setup, screen, or validate")
