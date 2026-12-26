"""Run the five LoCoMo10 summary groups, one persistent local model per GPU."""

import argparse
import fcntl
import json
import multiprocessing
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

from lico_events import common as io
from lico_events.__main__ import run
from lico_events.models import Generator, profile

GROUPS = ("original", "v5", "v6-greedy-w2", "v5-5way-w2", "v6.1-w2")
PROFILE = "llama3_8b_inst"
GPUS = (5, 7)


def paths(root, group, cid):
    source = root / cid / "source"
    if group == "eventlens-v6-dp":
        io.require(root.name == group, "wrong EventLens root")
        dest = root / cid
        return source, dest / "segment" / PROFILE / "V6-DP", dest / PROFILE / "licomemory"
    if group == "original":
        return source, None, root / cid / "E0"
    version = root.parents[2]
    dest = version / ("post-messages-" + group) / root.relative_to(version) / cid
    return source, dest / "segment" / PROFILE / "SM", dest / PROFILE / "licomemory"


def log(*args):
    print(io.now(), *args, flush=True)


@contextmanager
def timer(folder, name, **details):
    """Write the start immediately and measure wall time independent of clock changes."""
    path = folder / f"{name}.json"
    start = time.monotonic()
    info = dict(name=name, state="running", started=io.now(), **details)
    io.write(path, info)
    try:
        yield info
    except BaseException:
        info["state"] = "failed"
        raise
    else:
        info["state"] = "failed" if info.get("failed") else "finished"
    finally:
        info.update(finished=io.now(), elapsed_seconds=round(time.monotonic() - start, 3))
        io.write(path, info)
        log("TIMING", name, info["state"], info["elapsed_seconds"], "seconds")


def timing_status(folder, name):
    path = folder / f"{name}.json"
    if not path.exists():
        return "waiting"
    info = json.loads(path.read_bytes())
    if info["state"] == "running":
        elapsed = (
            datetime.now(timezone.utc) - datetime.fromisoformat(info["started"])
        ).total_seconds()
    else:
        elapsed = info["elapsed_seconds"]
    return f"{info['state']} {elapsed:.1f}s"


def stage(args, cfg, out, gen=None, *, extraction_generator=None):
    out.mkdir(parents=True, exist_ok=True)
    io.trace = out / "trace.jsonl"
    try:
        with io.span(args.stage, conversation_id=args.conversation):
            run(args, cfg, out, summary_generator=gen, extraction_generator=extraction_generator)
    finally:
        io.trace = None


def process_conversation(cfg, group, cid, gen):
    source, segments, target = paths(Path(cfg["output"]), group, cid)
    args = SimpleNamespace(
        stage="replay",
        source=source,
        segments=segments,
        mode=None if segments else "original",
        events=target / "events",
        resume=True,
        whole_messages=False,
        conversation=cid,
        allow_paid=False,
        profile=None,
    )
    stage(args, cfg, args.events)
    args.stage = "summarize"
    out = target / "summaries"
    stage(args, cfg, out, gen)
    rows = io.load(out, "summaries")["data"]
    stats = json.loads((out / "summary_stats.json").read_bytes())
    io.require(
        len(rows) == stats["total"] == len(io.load(args.events)["data"]["events"]),
        "incomplete summary set",
    )
    return stats


def worker(cfg, model, gpu, uuid, first, pending, timings):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    io.require(torch.cuda.device_count() == 1, "expected a single visible GPU")
    gen = Generator(model, cfg, False, "summary")
    root = Path(cfg["output"]) / "summary_queue"
    failed = []
    group = first
    while group is not None:
        with timer(timings, group, gpu=gpu, pid=os.getpid()) as info:
            log("START", f"GPU{gpu}", group, "pid", os.getpid(), "workers", gen.workers)
            for i in range(10):
                cid = f"c{i}"
                io.write(
                    root / f"gpu{gpu}.json",
                    dict(pid=os.getpid(), group=group, cid=cid, started=io.now(), state="running"),
                )
                log("RUN", f"GPU{gpu}", group, cid)
                try:
                    stats = process_conversation(cfg, group, cid, gen)
                    log(
                        "DONE",
                        f"GPU{gpu}",
                        group,
                        cid,
                        "summaries",
                        stats["total"],
                        "regex",
                        stats["regex"],
                        "retries",
                        stats["retries"],
                        "fallbacks",
                        stats["fallbacks"],
                    )
                except Exception:
                    failed.append((group, cid))
                    log("ERROR", f"GPU{gpu}", group, cid)
                    traceback.print_exc()
            info["failed"] = [c for g, c in failed if g == group]
            log("END", f"GPU{gpu}", group, "failed", info["failed"])
        group = pending.get()
    io.write(root / f"gpu{gpu}.json", dict(state="finished", failed=failed, finished=io.now()))
    log("WORKER EXIT", gpu, failed)
    if failed:
        raise SystemExit(1)


def status(root):
    latest = root / "summary_queue" / "current_run.json"
    timings = None
    if latest.exists():
        timings = latest.parent / "timings" / json.loads(latest.read_bytes())["run"]
        print("queue", timing_status(timings, "queue"), timings)
    for gpu in GPUS:
        file = root / "summary_queue" / f"gpu{gpu}.json"
        if file.exists():
            print(f"GPU{gpu}", file.read_text())
    for group in GROUPS:
        done = count = regex = fallbacks = retries = 0
        for i in range(10):
            folder = paths(root, group, f"c{i}")[2] / "summaries"
            if (folder / "_SUCCESS").exists():
                stats = json.loads((folder / "summary_stats.json").read_bytes())
                done += 1
                count += stats["total"]
                regex += stats.get("regex", 0)
                fallbacks += stats["fallbacks"]
                retries += stats["retries"]
        print(
            group,
            f"{done}/10 conversations",
            count,
            "summaries,",
            regex,
            "regex,",
            retries,
            "retries,",
            fallbacks,
            "fallbacks",
            timing_status(timings, group) if timings else "",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="results/licomemory-1835.yaml")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg["output"])
    if args.status:
        status(root)
        return
    os.umask(0o077)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
    )
    folder = root / "summary_queue"
    folder.mkdir(exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / name
        io.write(folder / "current_run.json", {"run": name})
        with timer(timings, "queue", gpus=GPUS, groups=GROUPS) as info:
            devices = {}
            for gpu in GPUS:
                uuid, free = (
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            str(gpu),
                            "--query-gpu=uuid,memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                    .strip()
                    .split(",")
                )
                io.require(int(free) > 22000, f"insufficient VRAM on GPU{gpu}")
                devices[gpu] = uuid
            log("Resolving model once for", GROUPS)
            model = profile(cfg, cfg["memory"]["summary"])
            io.require(
                model.get("backend") != "cloud" and cfg["runtime"]["device_ids"] == "auto",
                "local single-device configuration required",
            )
            ctx = multiprocessing.get_context("spawn")
            pending = ctx.Queue()
            for group in GROUPS[len(GPUS) :]:
                pending.put(group)
            for _ in GPUS:
                pending.put(None)
            workers = [
                ctx.Process(
                    target=worker, args=(cfg, model, gpu, devices[gpu], first, pending, timings)
                )
                for gpu, first in zip(GPUS, GROUPS)
            ]
            for proc in workers:
                proc.start()
            for proc in workers:
                proc.join()
            codes = [proc.exitcode for proc in workers]
            info.update(exit_codes=codes, failed=any(codes))
        status(root)
        log("QUEUE EXIT", codes)
        sys.exit(int(any(codes)))


if __name__ == "__main__":
    main()
