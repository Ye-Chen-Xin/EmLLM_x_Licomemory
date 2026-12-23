"""Five LoCoMo QA runs using three local BGE instances and official DeepSeek Flash.

Run from code/ with python -m scripts.deepseek_query. No judging or graph writes.
"""

import argparse
import asyncio
import fcntl
import json
import logging
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import yaml

from lico_events import common as io
from lico_events import deepseek, memory, qa
from lico_events.__main__ import pinned_code
from scripts import query_queue
from scripts.extraction_queue import CONVERSATIONS
from scripts.summary_queue import GROUPS, log, paths, timer, timing_status

ROOT = Path("artifacts/v3.4.6/locomo10/fixed512/em_llm-g3.5")
BASELINE = Path("artifacts/v3.4.5/locomo10/message/em_llm")
FOLDER = ROOT / "query_queue_deepseek_flash"
GPUS = (5,)
BATCH_SIZE = 32
REPLICAS = 3


def root_for(group):
    return BASELINE if group == "original" else ROOT


def plan():
    """Keep identical question prompts near one another for cross-process reuse."""
    counts = {}
    for cid in CONVERSATIONS:
        sets = [io.load(root / cid / "questions", "questions") for root in (BASELINE, ROOT)]
        io.require(sets[0]["data"] == sets[1]["data"], f"different questions in {cid}")
        counts[cid] = len(sets[0]["data"])
        for group in GROUPS:
            folder = paths(root_for(group), group, cid)[2]
            io.require((folder / "graph/_SUCCESS").exists(), f"missing graph {group}/{cid}")
    io.require(sum(counts.values()) == 1986, "unexpected LoCoMo question count")
    return [(g, c) for c in sorted(counts, key=counts.get, reverse=True) for g in GROUPS]


def metadata(cfg, conf):
    gen = cfg["profiles"][cfg["qa"]["answer"]]
    profile = {
        "id": deepseek.MODEL,
        "base_url": deepseek.URL,
        "thinking": "disabled",
        "temperature": gen["temperature"],
        "max_tokens": gen["max_tokens"],
    }
    io.require(
        profile["temperature"] == 0.1 and profile["max_tokens"] == 1000,
        "unexpected generation settings",
    )
    meta = {
        "profiles": {"query": profile, "answer": profile},
        "batch_size": BATCH_SIZE,
        "embedding": io.sha(io.inventory(Path(conf.embedding.model))),
        "ranking": cfg["memory"]["ranking"],
        "rerank_k": conf.retriever.rerank_k,
        "upstream": io.sha(io.inventory(Path(cfg["repos"]["lico"]), {".py", ".yaml"})),
        "code": io.sha(
            [
                io.filehash(p)
                for p in (
                    qa.__file__,
                    memory.__file__,
                    deepseek.__file__,
                    "lico_events/native_candidates.py",
                    "lico_events/batch_retrieval.py",
                    query_queue.__file__,
                    __file__,
                )
            ]
        ),
    }
    # Judge-only client changes leave existing QA rows valid.
    meta["code"] = pinned_code({"flash_query": meta["code"]}, "pre_flash_judge")["flash_query"]
    return meta


def original_metadata(meta):
    """Compatibility with completed rows from the pre-batch Flash queue only."""
    prior = meta.copy()
    prior.pop("batch_size")
    prior["code"] = "02cb56b5faf22a2957a55032e8faabef908e21c6022121734584adc215047e42"
    return prior


def check_graph(group, cid, meta):
    source, _, target = paths(root_for(group), group, cid)
    q = io.load(source.parent / "questions", "questions")
    graph = io.load(target / "graph", "graph")
    io.require(graph["parents"]["source"] == q["parents"]["source"], "wrong source")
    io.require(graph["config"]["embedding"] == meta["embedding"], "wrong BGE")
    return len(q["data"])


def get_bge(cfg):
    import torch
    from base.embeddings import EmbeddingManager

    class LocalBGE(EmbeddingManager):
        mutex = Lock()

        async def get_embeddings(self, *a, **kw):
            with self.mutex:
                return await super().get_embeddings(*a, **kw)

    io.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "GPU unavailable")
    conf = memory.native_config(cfg)
    embed = LocalBGE(conf.embedding)
    io.require(hasattr(embed.client, "encode") and embed.device.type == "cuda", "BGE unavailable")
    sample = io.load(ROOT / "c0/questions", "questions")["data"][0]["question"]
    vec = asyncio.run(embed.get_embeddings([sample], need_tensor=True))
    io.require(
        isinstance(vec, torch.Tensor)
        and vec.is_cuda
        and list(vec.shape) == [1, 1024]
        and torch.isfinite(vec).all().item(),
        "BGE warmup failed",
    )
    return conf, embed


def worker(slot, gpu, uuid, cfg, meta, args, run_dir, pending, stop, ready):
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    details = {"slot": slot, "gpu": gpu, "pid": os.getpid(), "uuid": uuid}
    try:
        conf, embed = get_bge(cfg)
        io.write(run_dir / f"worker{slot}.json", dict(**details, ready=io.now()))
        log("BGE READY", details)
        ready.wait(timeout=180)
        if args.check_local:
            for job in iter(pending.get, None):
                group, cid = job
                with timer(run_dir / group, cid, **details) as record:
                    record["verified"] = check_graph(group, cid, meta)
            return
        with deepseek.connect(args.key_file) as client, ThreadPoolExecutor(args.workers) as pool:
            gens = tuple(
                deepseek.Flash(FOLDER, client, meta["profiles"][r], r, stop)
                for r in ("query", "answer")
            )
            for group, cid in iter(pending.get, None):
                if stop.is_set():
                    raise deepseek.Pause("queue paused")
                if shutil.disk_usage(ROOT).free < 2 * 1024**3:
                    raise deepseek.Pause("low disk space")
                log("RUN", slot, group, cid)
                with timer(run_dir / group, cid, **details) as record:
                    result = query_queue.conversation(
                        root_for(group),
                        group,
                        cid,
                        (conf, embed, gens),
                        meta,
                        run_dir / group / cid,
                        pool,
                        None,
                        prior_meta=original_metadata(meta),
                    )
                    record.update(result)
                    log("DONE", slot, group, cid, result)
    except deepseek.Pause as exc:
        stop.set()
        log("PAUSED", slot, str(exc))
        raise SystemExit(2) from None
    except BaseException:
        stop.set()
        ready.abort()
        raise


def report(run_dir):
    print("queue", timing_status(run_dir, "queue"), run_dir)
    for group in GROUPS:
        total = done = failed = 0
        for cid in CONVERSATIONS:
            path = run_dir / group / f"{cid}.json"
            if not path.exists():
                # Conversations still queued may already have rows from a previous run.
                out = paths(root_for(group), group, cid)[2] / "answers-deepseek-flash"
                total += len({p.name for p in (out / "rows").glob("*/*.json")})
                done += (out / "_SUCCESS").is_file()
                continue
            data = json.loads(path.read_bytes())
            progress = run_dir / group / cid / "progress.json"
            if "done" not in data and progress.exists():
                data.update(json.loads(progress.read_bytes()))
            total += data.get("done", 0)
            done += data["state"] == "finished"
            failed += len(data.get("failed", []))
        print(group, f"{done}/10", f"{total}/1986 answers", f"errors={failed}")
    if (FOLDER / "usage.json").exists():
        print("usage", json.loads((FOLDER / "usage.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-local", action="store_true", help="Validate graphs and GPUs offline")
    mode.add_argument("--run", action="store_true", help="Run paid Flash requests")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        current = json.loads((FOLDER / "current_run.json").read_bytes())
        return report(FOLDER / "timings" / current["run"])
    if args.run and not args.key_file:
        parser.error("--run requires --key-file")
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    FOLDER.mkdir(exist_ok=True)
    with (FOLDER / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.run:
            try:
                with deepseek.connect(args.key_file) as client:
                    deepseek.check_balance(client)
            except deepseek.Pause as exc:
                log("PAUSED", str(exc))
                raise SystemExit(2) from None
        cfg = yaml.safe_load((ROOT / "server.yaml").read_text())
        io.require(
            Path(cfg["output"]) == ROOT and cfg["memory"]["ranking"] == "weighted",
            "unexpected QA configuration",
        )
        sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
        jobs = plan()
        devices = []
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
            io.require(int(free) >= REPLICAS * 5500, f"insufficient GPU {gpu} memory")
            devices.extend([(gpu, uuid)] * REPLICAS)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run_dir = FOLDER / ("checks" if args.check_local else "timings") / name
        with timer(run_dir, "queue", gpus=GPUS, replicas=REPLICAS, workers=args.workers) as info:
            if args.run:
                io.write(FOLDER / "current_run.json", {"run": name, "pid": os.getpid()})
            meta = metadata(cfg, memory.native_config(cfg))
            log("START", name, len(jobs), meta)
            ctx = mp.get_context("spawn")
            pending = ctx.Queue()
            for job in jobs + [None] * len(devices):
                pending.put(job)
            stop = ctx.Event()
            ready = ctx.Barrier(len(devices))
            workers = [
                ctx.Process(
                    target=worker,
                    args=(i, gpu, uuid, cfg, meta, args, run_dir, pending, stop, ready),
                )
                for i, (gpu, uuid) in enumerate(devices)
            ]
            for p in workers:
                p.start()
            for p in workers:
                p.join()
            codes = [p.exitcode for p in workers]
            records = [json.loads(p.read_bytes()) for p in run_dir.glob("*/c*.json")]
            count = sum(r.get("verified" if args.check_local else "done", 0) for r in records)
            info.update(exit_codes=codes, total=count, failed=any(codes) or count != 9930)
            log("END", codes, count)
        if args.run:
            report(run_dir)
        if info["failed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
