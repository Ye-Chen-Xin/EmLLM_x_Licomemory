"""LoCoMo v4: reuse original session summaries, extract on final events, build per group."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

from lico_events import common as io
from lico_events import event_chunks, memory
from lico_events.models import EXTRACTION_MAX_ATTEMPTS, Generator, local, profile
from scripts.extraction_queue import CONVERSATIONS
from scripts.summary_queue import GROUPS as ALL_GROUPS
from scripts.summary_queue import log, paths, stage, timer, timing_status

GROUPS = ALL_GROUPS[1:]
V3 = Path("artifacts/v3.4.6/locomo10/fixed512/em_llm-g3.5")
ROOT = Path("artifacts/v4.4.6/locomo10/fixed512/em_llm-g3.5")
BASE = Path("artifacts/v3.4.5/locomo10/message/em_llm")
GPU = 5


def prepare_shared(cid, root, v3, base):
    dest = root / cid
    src = io.load(v3 / cid / "source", "source")
    old = paths(base, "original", cid)[2]
    summaries = io.load(old / "summaries", "summaries")
    sessions = event_chunks.baseline_sessions(
        src,
        io.load(base / cid / "source", "source"),
        io.load(old / "events", "events"),
        summaries,
    )
    # Retain the v3.4.6 source ID so questions and event replay refer to the same turns.
    for kind in ("source", "questions", "gold"):
        item = src if kind == "source" else io.load(v3 / cid / kind, kind)
        if kind != "source":
            io.require(item["data"] == io.load(base / cid / kind, kind)["data"], "different QA")
        io.save(dest / kind, kind, item["data"], item["parents"], item["config"], True)
    meta = {"layout": "session/event_chunk", "code": io.filehash(event_chunks.__file__)}
    parents = {"source": src["id"]}
    parents["events"] = io.save(dest / "sessions", "events", sessions, parents, meta, True)
    io.save(
        dest / "summaries",
        "summaries",
        summaries["data"],
        dict(parents, baseline_summaries=summaries["id"]),
        summaries["config"],
        True,
    )
    return src, parents, meta


def prepare_one(cid, root, v3, base):
    src, parents, meta = prepare_shared(cid, root, v3, base)
    counts = {}
    for group in GROUPS:
        _, seg, p = paths(v3, group, cid)
        events = io.load(p / "events", "events")
        chunks = event_chunks.event_chunks(src, io.load(seg, "segments"), events)
        target = paths(root, group, cid)[2]
        io.save(
            target / "chunks",
            "chunks",
            chunks,
            dict(parents, chunk_events=events["id"]),
            dict(meta, group=group),
            True,
        )
        counts[group] = len(chunks["chunks"])
    return counts


class EventGenerator(Generator):
    """Share identical prompts across v4 variants within one source conversation only."""

    def __call__(self, prompt, validate, *, scope):
        io.require(scope == self.fact_scope, "wrong extraction scope")
        return super().__call__(prompt, validate, scope=self.source_scope)

    def _local_batch(self, messages, budget):
        # Split only the exceptional long inputs out of the usual batch. The
        # parent batcher left-pads all prompts, so its longest input sets width.
        if self.model is None:
            self.model, self.tok = local(self.p, self.cfg["runtime"])
        window = self.model.config.max_position_embeddings
        batches = {}
        for i, msgs in enumerate(messages):
            size = len(
                self.tok.apply_chat_template(
                    msgs, add_generation_prompt=True, enable_thinking=False
                )
            )
            limit = min(budget, window - size)
            io.require(limit > 0, "event prompt exceeds context")
            if limit < budget:
                log("CONTEXT", "input", size, "output cap", limit)
            batches.setdefault(limit, []).append(i)
        results = [None] * len(messages)
        for limit, indices in batches.items():
            batch = super()._local_batch([messages[i] for i in indices], limit)
            for i, row in zip(indices, batch, strict=True):
                results[i] = row
        return results

    def bind(self, parents):
        self.fact_scope = io.sha(parents)
        self.source_scope = io.sha(["session/event_chunk", parents["source"]])


def extract_one(cfg, cid, target, gen):
    chunks = io.load(target / "chunks", "chunks")
    corpus, parents = memory.extraction_inputs(chunks)
    gen.bind(parents)
    args = SimpleNamespace(
        stage="extract",
        conversation=cid,
        chunks=target / "chunks",
        allow_paid=False,
        resume=True,
        profile=None,
    )
    stage(args, cfg, target / "facts", extraction_generator=gen)
    facts = io.load(target / "facts", "facts")
    io.require(facts["parents"] == parents, "different extraction inputs")
    rows = facts["data"]
    memory.validate_facts(corpus["chunks"], rows)
    return {
        "chunks": len(rows),
        "skipped": [r["chunk"] for r in rows if "extraction_error" in r],
        "entities": sum(len(r["entities"]) for r in rows),
        "relationships": sum(len(r["relationships"]) for r in rows),
        "empty": sum(
            not r["entities"] and not r["relationships"] and "extraction_error" not in r
            for r in rows
        ),
    }


def build_one(cfg, cid, target, dimension):
    shared = Path(cfg["output"]) / cid
    args = SimpleNamespace(
        stage="build",
        conversation=cid,
        source=shared / "source",
        events=shared / "sessions",
        chunks=target / "chunks",
        facts=target / "facts",
        summaries=shared / "summaries",
        allow_paid=False,
        resume=True,
        profile=None,
    )
    stage(args, cfg, target / "graph")
    graph = io.load(target / "graph", "graph")["data"]
    chunks = graph["chunks"]
    io.require(
        graph["memberships"] == [{"event": c["session_id"], "chunk": c["chunk_id"]} for c in chunks]
        and all(
            p["session_id"] == chunks[p["chunk_id"]]["session_id"]
            for r in graph["rels"]
            for p in r["paths"]
        ),
        "graph must reference original sessions",
    )
    io.require(
        all(len(r.get("embedding", [])) == dimension for r in graph["rels"])
        and all(
            len(n.get("embedding", [])) == dimension
            for _, n in graph["nodes"]
            if "entity_name" in n
        ),
        "incomplete embeddings",
    )
    return {
        "chunks": len(chunks),
        "summaries": len(graph["summaries"]),
        "nodes": len(graph["nodes"]),
        "relationships": len(graph["rels"]),
    }


def progress(folder):
    if (folder / "_SUCCESS").exists():
        rows = io.load(folder, "facts")["data"]
        return len(rows), sum("extraction_error" in r for r in rows)
    trace = folder / "trace.jsonl"
    if not trace.is_file():
        return 0, 0
    calls = [
        json.loads(line)
        for line in trace.read_text().splitlines()
        if line.endswith("}") and '"operation":"extract_chunk"' in line
    ]
    latest = {r["chunk_id"]: r for r in calls if r["run_id"] == calls[-1]["run_id"]}
    return (
        sum(r["status"] in ("ok", "skipped") for r in latest.values()),
        sum(r["status"] == "skipped" for r in latest.values()),
    )


def status(root):
    folder = root / "event_chunk_queue"
    info = json.loads((folder / "current_run.json").read_text())
    timings = folder / "timings" / info["run"]
    print(info, timing_status(timings, "queue"))
    for group in GROUPS:
        n = done = skip = graphs = 0
        for cid in CONVERSATIONS:
            target = paths(root, group, cid)[2]
            if (target / "chunks/_SUCCESS").exists():
                n += len(io.load(target / "chunks", "chunks")["data"]["chunks"])
                count, failed = progress(target / "facts")
                done += count
                skip += failed
                graphs += (target / "graph/_SUCCESS").is_file()
        print(
            group,
            f"processed={done}/{n}",
            f"skipped={skip}",
            f"graphs={graphs}/10",
            timing_status(timings, group),
        )


def gpu_setup(gpu=GPU):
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
    os.environ.update(
        CUDA_VISIBLE_DEVICES=uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    import torch

    io.require(
        torch.cuda.device_count() == 1 and torch.cuda.is_available(), f"expected GPU {gpu} only"
    )
    log("GPU", gpu, uuid, "free MiB", free)
    return int(free)


def execute(cfg, action, timings):
    root = Path(cfg["output"])
    free = gpu_setup()
    if action == "extract":
        p = profile(cfg, cfg["memory"]["extraction"])
        io.require(
            free > 22000 and p.get("backend") != "cloud" and cfg["runtime"]["device_ids"] == "auto",
            "local GPU extraction required",
        )
        gen = EventGenerator(p, cfg, False, "extraction")
        log(
            "EXTRACT",
            p["id"],
            p["max_tokens"],
            "workers",
            gen.workers,
            "maximum attempts",
            EXTRACTION_MAX_ATTEMPTS,
        )
    else:
        dim = json.loads(
            (Path(cfg["models"]) / cfg["memory"]["embedding"] / "config.json").read_bytes()
        )["hidden_size"]
    errors = []
    for group in GROUPS:
        with timer(timings, group, gpu=GPU) as summary:
            for cid in CONVERSATIONS:
                target = paths(root, group, cid)[2]
                io.require(shutil.disk_usage(root).free > 2 * 1024**3, "insufficient disk space")
                log("START", action, group, cid)
                try:
                    with timer(timings / group, cid, gpu=GPU) as rec:
                        counts = (
                            extract_one(cfg, cid, target, gen)
                            if action == "extract"
                            else build_one(cfg, cid, target, dim)
                        )
                        rec.update(counts)
                        log("DONE", action, group, cid, counts)
                except Exception:  # noqa: BLE001 - continue independent conversations
                    traceback.print_exc()
                    errors.append((group, cid))
            summary["failed"] = [cid for g, cid in errors if g == group]
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("chunk", "extract", "build", "status"))
    parser.add_argument("--max-tokens", type=int, choices=(1000, 4096, 6144))
    args = parser.parse_args()
    if args.action == "status":
        return status(ROOT)
    os.umask(0o077)
    cfg = yaml.safe_load((V3 / "server.yaml").read_text())
    io.require(Path(cfg["output"]) == V3, "unexpected v3 root")
    cfg["output"] = str(ROOT)
    cfg["memory"]["layout"] = "session/event_chunk"
    cfg["runtime"]["allow_paid_api"] = False
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    folder = ROOT / "event_chunk_queue"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / run
        details = {
            "run": run,
            "stage": args.action,
            "pid": os.getpid(),
            "gpu": None if args.action == "chunk" else GPU,
        }
        with timer(timings, "queue", **details) as queue:
            io.write(folder / "current_run.json", details)
            with timer(timings, "chunk") as chunk_info:
                plan = {cid: prepare_one(cid, ROOT, V3, BASE) for cid in CONVERSATIONS}
                chunk_info["counts"] = {g: sum(c[g] for c in plan.values()) for g in GROUPS}
                log("CHUNKS", chunk_info["counts"])
            if args.action == "chunk":
                return
            saved = ROOT / "server.yaml"
            if saved.exists():
                cfg = yaml.safe_load(saved.read_text())
                io.require(Path(cfg["output"]) == ROOT, "unexpected v4 root")
                io.require(
                    not args.max_tokens
                    or cfg["profiles"][cfg["memory"]["extraction"]]["max_tokens"]
                    == args.max_tokens,
                    "different extraction limit",
                )
            else:
                cfg["profiles"]["event_extraction"] = dict(
                    cfg["profiles"][cfg["memory"]["extraction"]],
                    max_tokens=args.max_tokens or 6144,
                    extraction_policy="v4-event-context-limit",
                )
                cfg["memory"]["extraction"] = "event_extraction"
                saved.write_text(yaml.safe_dump(cfg, sort_keys=False))
            queue["failed"] = execute(cfg, args.action, timings)
        if queue["failed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
