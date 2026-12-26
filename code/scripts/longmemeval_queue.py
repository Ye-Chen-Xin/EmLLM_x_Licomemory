"""Local LongMemEval-S session baseline. Run from code/ in the lico-core environment."""

import argparse
import asyncio
import fcntl
import json
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import yaml

from lico_events import common as io
from lico_events import longmemeval as lm
from lico_events import memory
from lico_events.models import Generator, profile
from scripts.summary_queue import log, timer, timing_status

ROOT = Path("artifacts/longmemeval-s/session-baseline")
DATA = Path("data/longmemeval_s_cleaned.json")
GPUS = (5, 7)
STAGES = ("summaries", "facts", "graph")


def read(path):
    return json.loads(path.read_bytes())


def devices():
    result = {}
    for gpu in GPUS:
        uid, free = (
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
        io.require(int(free) >= 28000, f"insufficient free memory on GPU {gpu}")
        result[gpu] = uid
    io.require(len(set(result.values())) == len(GPUS), "duplicate GPU")
    return result


def setup(cfg):
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    logging.disable(logging.CRITICAL)


def resources(stage, cfg, meta):
    if stage != "graph":
        role = "summary" if stage == "summaries" else "extraction"
        model = meta["profile"]
        return Generator(model, cfg, False, role), lm.input_budget(model)
    from base.embeddings import EmbeddingManager

    conf = memory.native_config(cfg)
    conf.data_type = "LongmemEval"
    embed = EmbeddingManager(conf.embedding)
    io.require(embed.api_type == "hf" and hasattr(embed.client, "encode"), "local BGE required")
    return conf, embed


def process(stage, job, meta, handles):
    folder = ROOT / job["cid"]
    out = folder / stage
    src_id = job["source"]
    parents = dict(source=src_id)
    if stage != "summaries":
        chunk_manifest = io.load(folder / "chunks", "chunks")
        io.require(chunk_manifest["parents"] == parents, "chunk source mismatch")
        corpus = chunk_manifest["data"]
        bare, fact_parents = memory.extraction_inputs(chunk_manifest)
        if stage == "facts":
            parents = fact_parents
        else:
            facts = io.load(folder / "facts", "facts")
            summaries = io.load(folder / "summaries", "summaries")
            io.require(
                facts["parents"] == fact_parents and summaries["parents"] == parents,
                "graph inputs belong to different histories",
            )
            parents.update(
                chunks=chunk_manifest["id"], facts=facts["id"], summaries=summaries["id"]
            )
    if (out / "_SUCCESS").exists():
        done = io.load(out, stage)
        io.require(done["config"] == meta and done["parents"] == parents, f"stale {out}")
        return dict(read(out / "stats.json"), reused=True)

    if stage == "summaries":
        source = io.load(folder / "source", "source")
        io.require(source["id"] == src_id, "source changed")
        docs = lm.documents(source["data"])
        result, stats = lm.summarize(docs, *handles)
        io.require(len(result) == job["summaries"], "summary count")
    elif stage == "facts":
        result, stats = lm.extract(bare["chunks"], *handles, scope=io.sha(parents))
        io.require(len(result) == job["chunks"], "extraction coverage")
        io.write(
            out / "failed_chunks.json",
            [
                dict(chunk=r["chunk"], session_id=r["session_id"], **r["extraction_error"])
                for r in result
                if "extraction_error" in r
            ],
        )
    else:
        result = asyncio.run(memory.build(corpus, facts["data"], summaries["data"], *handles))
        entities = [n for _, n in result["nodes"] if "entity_name" in n]
        io.require(
            all(
                len(r.get("embedding", [])) == meta["dimension"] for r in entities + result["rels"]
            ),
            "incomplete embeddings",
        )
        io.require(
            len(result["memberships"]) == job["chunks"]
            and len(result["summaries"]) == job["summaries"],
            "graph coverage",
        )
        stats = dict(
            total=1,
            entities=len(entities),
            relationships=len(result["rels"]),
            nodes=len(result["nodes"]),
            chunks=len(result["chunks"]),
            summaries=len(result["summaries"]),
        )
    io.write(out / "stats.json", stats)
    io.save(out, stage, result, parents, meta, True)
    return stats


def worker(stage, cfg, meta, gpu, uid, pending, timings):
    os.environ["CUDA_VISIBLE_DEVICES"] = uid
    setup(cfg)
    import torch

    io.require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "GPU unavailable")
    state = ROOT / "queue" / f"gpu{gpu}.json"
    details = dict(stage=stage, gpu=gpu, uuid=uid, pid=os.getpid())
    io.write(state, dict(details, state="loading", started=io.now()))
    handles = resources(stage, cfg, meta)
    failures = []
    while (job := pending.get()) is not None:
        cid = job["cid"]
        out = ROOT / cid / stage
        out.mkdir(exist_ok=True)
        io.require(shutil.disk_usage(ROOT).free >= 5 * 1024**3, "less than 5 GiB disk space left")
        io.write(state, dict(details, cid=cid, state="running", started=io.now()))
        io.trace = out / "trace.jsonl"
        log("START", f"GPU{gpu}", stage, cid)
        try:
            with timer(timings / stage, cid, **details) as info:
                with io.span(stage, conversation_id=cid):
                    stats = process(stage, job, meta, handles)
                info.update({k: v for k, v in stats.items() if k != "records"})
            log(
                "DONE",
                f"GPU{gpu}",
                stage,
                cid,
                "total",
                stats["total"],
                "fallbacks",
                stats.get("fallbacks", 0),
                "skipped",
                len(stats.get("skipped", [])),
            )
        except Exception as exc:
            failures.append(cid)
            log("FAILED", gpu, stage, cid)
            traceback.print_exc()
            if isinstance(exc, (OSError, torch.cuda.OutOfMemoryError)) or len(failures) >= 3:
                io.write(state, dict(details, cid=cid, state="failed", failed=failures))
                raise
        finally:
            io.trace = None
    io.write(
        state,
        dict(
            details, state="failed" if failures else "finished", failed=failures, finished=io.now()
        ),
    )
    if failures:
        raise SystemExit(1)


def phase(cfg, stage, jobs, meta, timings):
    uuids = devices()
    ctx = multiprocessing.get_context("spawn")
    pending = ctx.Queue()
    pending.cancel_join_thread()
    for job in jobs:
        pending.put(job)
    for _ in GPUS:
        pending.put(None)
    workers = [
        ctx.Process(target=worker, args=(stage, cfg, meta, gpu, uid, pending, timings))
        for gpu, uid in uuids.items()
    ]
    with timer(timings, stage, gpus=GPUS, conversations=len(jobs)) as info:
        for proc in workers:
            proc.start()
        for proc in workers:
            proc.join()
        info["codes"] = [p.exitcode for p in workers]
        missing = [r["cid"] for r in jobs if not (ROOT / r["cid"] / stage / "_SUCCESS").is_file()]
        info["missing"] = missing
        io.require(not any(info["codes"]) and not missing, f"incomplete stage {stage}: {missing}")
    pending.close()


def status():
    folder = ROOT / "queue"
    plan = read(ROOT / "plan.json")
    jobs = plan["conversations"]
    print("LongMemEval-S", len(jobs), "histories", plan["counts"])
    latest = folder / "current_run.json"
    if not latest.exists():
        return
    timings = folder / "timings" / read(latest)["run"]
    print("queue", timing_status(timings, "queue"), timings)
    for stage in STAGES:
        done = [
            ROOT / j["cid"] / stage
            for j in jobs
            if (ROOT / j["cid"] / stage / "_SUCCESS").is_file()
        ]
        stats = [read(d / "stats.json") for d in done]
        total = sum(s["total"] for s in stats)
        expected = plan["counts"].get("summaries" if stage == "summaries" else "chunks", 0)
        partial = 0
        for gpu in GPUS:
            state = folder / f"gpu{gpu}.json"
            if not state.exists():
                continue
            info = read(state)
            if info["stage"] != stage or info["state"] != "running":
                continue
            path = ROOT / info["cid"] / stage
            trace = path / "trace.jsonl"
            if stage != "graph" and path not in done and trace.is_file():
                op = "summary_parse" if stage == "summaries" else "extract_chunk"
                records = [
                    json.loads(line)
                    for line in trace.read_bytes().splitlines()
                    if line.endswith(b"}")
                ]
                key = "session_id" if stage == "summaries" else "chunk_id"
                if records:
                    partial += len(
                        {
                            r[key]
                            for r in records
                            if r["operation"] == op
                            and r["run_id"] == records[-1]["run_id"]
                            and r["status"] in ("ok", "skipped")
                        }
                    )
        print(
            stage,
            f"{len(done)}/{len(jobs)} conversations",
            f"{total}/{expected if stage != 'graph' else len(jobs)} saved",
            "in progress",
            partial,
            "fallbacks",
            sum(s.get("fallbacks", 0) for s in stats),
            "skipped",
            sum(len(s.get("skipped", [])) for s in stats),
            timing_status(timings, stage),
        )
    for gpu in GPUS:
        state = folder / f"gpu{gpu}.json"
        if state.exists():
            print(state.read_text())


def run(cfg, timings):
    setup(cfg)
    with timer(timings, "queue", gpus=GPUS, stages=STAGES):
        plan = read(ROOT / "plan.json")
        io.require(plan["sha256"] == lm.DATA_SHA == io.filehash(DATA), "dataset changed")
        jobs = plan["conversations"]
        io.require([j["cid"] for j in jobs] == [f"c{i}" for i in range(500)], "incomplete plan")
        conf = cfg["memory"]
        io.require(conf["summary"] == conf["extraction"] == "memory_llama", "unexpected model")
        model = profile(cfg, conf["summary"])
        io.require(
            not model.get("backend") and cfg["runtime"]["device_ids"] == "auto", "local only"
        )
        meta = dict(
            dataset=lm.DATA_SHA,
            profile=model,
            memory=conf,
            dtype=cfg["runtime"]["dtype"],
            max_attempts=lm.EXTRACTION_MAX_ATTEMPTS,
            code=io.sha(
                {
                    p: io.filehash(Path("lico_events") / f"{p}.py")
                    for p in ["common", "memory", "models", "longmemeval"]
                }
            ),
            upstream=io.sha(io.inventory(Path(cfg["repos"]["lico"]), {".py", ".yaml"})),
        )
        io.write(timings / "settings.json", meta)
        for stage in STAGES:
            args = dict(meta, stage=stage)
            if stage == "graph":
                bge = Path(cfg["models"]) / conf["embedding"]
                args.update(
                    embedding=io.sha(io.inventory(bge)),
                    dimension=read(bge / "config.json")["hidden_size"],
                )
            log("PHASE", stage, len(jobs), "GPUs", GPUS)
            phase(cfg, stage, jobs, args, timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/server.yaml", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        return status()
    os.umask(0o077)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cfg = yaml.safe_load(args.config.read_text())
    cfg["output"] = str(ROOT)
    cfg["runtime"]["allow_paid_api"] = False
    folder = ROOT / "queue"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            setup(cfg)
            with timer(folder, "prepare") as info:
                info["total"] = len(lm.prepare_all(DATA, ROOT))
            return
        name = io.now().replace(":", "-")
        timings = folder / "timings" / name
        io.write(folder / "current_run.json", dict(run=name))
        run(cfg, timings)
        status()


if __name__ == "__main__":
    main()
