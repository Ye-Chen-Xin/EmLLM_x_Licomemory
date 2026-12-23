"""LoCoMo retrieval with local BGE and ChatECNU. No graph writes or evaluation."""

import argparse
import asyncio
import fcntl
import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import yaml

from lico_events import common as io
from lico_events import ecnu, memory, qa
from lico_events.__main__ import pinned_code
from scripts.extraction_queue import CONVERSATIONS
from scripts.summary_queue import GROUPS, log, paths, timer, timing_status


def profile(cfg):
    generation = cfg["profiles"][cfg["qa"]["answer"]]
    return {
        "id": ecnu.MODEL,
        "base_url": ecnu.URL,
        "temperature": generation["temperature"],
        "max_tokens": generation["max_tokens"],
        "thinking": "disabled",
    }


def status(folder):
    record = json.loads((folder / "current_run.json").read_bytes())
    timings = folder / "timings" / record["run"]
    print("queue", timing_status(timings, "queue"), record)
    for group in GROUPS:
        records = [json.loads(p.read_bytes()) for p in (timings / group).glob("c*.json")]
        if records:
            print(
                group,
                timing_status(timings, group),
                "answers",
                sum(r.get("done", 0) for r in records),
            )
    for name in ("progress", "credits"):
        path = folder / f"{name}.json"
        if path.exists():
            print(name, json.loads(path.read_bytes()))


def question_row(graph, question, conf, embed, generators, ranking, dest, scope):
    if dest.is_file():
        saved = json.loads(dest.read_bytes())
        row = saved["row"]
        io.require(saved["checksum"] == io.sha([scope, row]), "stale or corrupt answer")
    else:
        with io.span("question", qid=question["qid"]):
            (row,) = asyncio.run(
                qa.query(graph, [question], conf, embed, *generators, ranking=ranking)
            )
        io.require(row["response"].strip(), "empty response")
        io.write(dest, {"checksum": io.sha([scope, row]), "row": row})
    io.require(all(row[k] == v for k, v in question.items()), "wrong answer order or input")
    return row


def conversation(root, group, cid, resources, meta, folder, pool, sample, *, prior_meta=None):
    """Run one graph. Each model and ranking has an independent set of checkpoints."""
    source, _, target = paths(root, group, cid)
    questions = io.load(source.parent / "questions", "questions")
    graph = io.load(target / "graph", "graph")
    io.require(graph["parents"]["source"] == questions["parents"]["source"], "wrong questions")
    io.require(graph["config"]["embedding"] == meta["embedding"], "wrong BGE revision")
    parents = {"graph": graph["id"], "questions": questions["id"]}
    scope = io.sha([parents, meta])
    model_id = meta.get("profiles", {}).get("answer", {}).get("id", ecnu.MODEL)
    io.require(model_id in (ecnu.MODEL, "deepseek-flash"), "unknown QA model")
    out = target / (f"answers-{model_id}" + ("-paper" if meta["ranking"] == "paper" else ""))
    items = questions["data"]
    if (out / "_SUCCESS").is_file():
        old = io.load(out, "answers")
        io.require(
            (old["config"] == meta or (prior_meta is not None and old["config"] == prior_meta))
            and old["parents"] == parents,
            "stale output",
        )
        io.require([r["qid"] for r in old["data"]] == [q["qid"] for q in items], "wrong coverage")
        return {"done": len(items), "reused": True}

    # Old rows remain in their original namespace, with the original checksums.
    prior_scope = io.sha([parents, prior_meta]) if prior_meta is not None else None
    old_rows = []
    out.mkdir(exist_ok=True)
    io.trace = out / "trace.jsonl"
    rows = {}
    pending = {}
    failed = []
    try:
        jobs = []
        for i, question in enumerate(items[:sample]):
            filename = f"{i:04d}.json"
            dest = out / "rows" / scope / filename
            row_scope = scope
            if prior_scope is not None:
                prior = out / "rows" / prior_scope / filename
                if prior.is_file():
                    io.require(not dest.exists(), "two checkpoints for one question")
                    dest, row_scope = prior, prior_scope
                    old_rows.append(question["qid"])
            if dest.is_file():
                rows[i] = question_row(
                    graph["data"], question, *resources, meta["ranking"], dest, row_scope
                )
            else:
                jobs.append((i, question, dest))
        if rows:
            io.write(
                folder / "progress.json",
                {
                    "group": group,
                    "cid": cid,
                    "done": len(rows),
                    "total": len(items),
                    "failed": [],
                    "updated": io.now(),
                },
            )
        if old_rows:
            io.write(
                out / "resumed.json", {"scope": prior_scope, "config": prior_meta, "qids": old_rows}
            )
        if jobs and meta.get("batch_size"):
            from lico_events.batch_retrieval import BatchIndex

            conf, embed, generators = resources
            with io.span("prepare_vectors", batch_size=meta["batch_size"]):
                index = BatchIndex(embed, graph["data"], items, meta["batch_size"])
            resources = (conf, index, generators)
        for i, question, dest in jobs:
            future = pool.submit(
                question_row, graph["data"], question, *resources, meta["ranking"], dest, scope
            )
            pending[future] = i
        for future in as_completed(pending):
            i = pending[future]
            try:
                rows[i] = future.result()
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, ecnu.ServiceError):
                    raise
                failed.append(items[i]["qid"])
                log("ERROR", group, cid, items[i]["qid"], type(exc).__name__)
                if len(failed) >= 3 and not rows:
                    raise
            progress = {
                "group": group,
                "cid": cid,
                "done": len(rows),
                "total": len(items),
                "failed": failed,
                "updated": io.now(),
            }
            io.write(folder / "progress.json", progress)
            if len(rows) <= 3 or len(rows) % 10 == 0:
                log("PROGRESS", group, cid, f"{len(rows)}/{len(items)}", "failed", len(failed))
        if len(rows) == len(items):
            io.save(out, "answers", [rows[i] for i in range(len(items))], parents, meta)
        return {
            "done": len(rows),
            "previous_rows": len(old_rows),
            "failed": failed,
            "fallbacks": sum(bool(r["fallbacks"]) for r in rows.values()),
        }
    finally:
        for future in pending:
            future.cancel()
        if any(not f.done() for f in pending):
            pool.shutdown(wait=True, cancel_futures=True)
        io.trace = None


def run(args, cfg, root, folder, timings, details, queue):
    import torch

    io.require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "GPU unavailable")
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    from base.embeddings import EmbeddingManager

    class SharedBGE(EmbeddingManager):
        # A single SentenceTransformer instance serves all question workers.
        mutex = Lock()

        async def get_embeddings(self, *a, **kw):
            with self.mutex:
                return await super().get_embeddings(*a, **kw)

    conf = memory.native_config(cfg)
    model = profile(cfg)
    ranking = cfg["memory"]["ranking"]
    io.require(ranking in ("weighted", "paper"), "unknown ranking")
    meta = {
        "profiles": {"query": model, "answer": model},
        "embedding": io.sha(io.inventory(Path(conf.embedding.model))),
        "ranking": ranking,
        "rerank_k": conf.retriever.rerank_k,
        "upstream": io.sha(io.inventory(Path(cfg["repos"]["lico"]), {".py", ".yaml"})),
        "code": io.sha(
            [
                io.filehash(p)
                for p in (
                    qa.__file__,
                    memory.__file__,
                    ecnu.__file__,
                    "lico_events/native_candidates.py",
                    __file__,
                )
            ]
        ),
    }
    # The verdict validator is used only for judging. Keep existing answer checkpoints.
    meta["code"] = pinned_code({"query": meta["code"]}, "pre_ecnu_judge")["query"]
    embed = SharedBGE(conf.embedding)
    io.require(hasattr(embed.client, "encode") and embed.device.type == "cuda", "BGE unavailable")
    budget = ecnu.CreditBudget(folder, args.max_credits)
    failed = []
    with ecnu.connect(args.key_file) as client, ThreadPoolExecutor(args.workers) as pool:
        generators = tuple(
            ecnu.ChatECNU(root, client, model, role, budget) for role in ("query", "answer")
        )
        resources = (conf, embed, generators)
        for group in GROUPS[:1] if args.sample else GROUPS:
            with timer(timings, group, **details) as info:
                for cid in CONVERSATIONS[:1] if args.sample else CONVERSATIONS:
                    log("RUN", group, cid)
                    with timer(timings / group, cid, **details) as record:
                        result = conversation(
                            root, group, cid, resources, meta, folder, pool, args.sample
                        )
                        record.update(result)
                        if result.get("failed"):
                            failed.append((group, cid))
                        log("DONE", group, cid, result)
                info["failed"] = [c for g, c in failed if g == group]
    queue["failed"] = failed
    log("END", "failed", failed)
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="results/licomemory-1835.yaml")
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--max-credits", type=float)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--sample", type=int, help="Only first N questions in original c0")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg["output"])
    folder = root / "query_queue_ecnu"
    if args.status:
        return status(folder)
    if not args.key_file or not args.max_credits or (args.sample is not None and args.sample < 1):
        parser.error("provide --key-file and --max-credits, and a positive sample size if sampling")
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    folder.mkdir(exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
        os.environ.update(
            CUDA_VISIBLE_DEVICES=uuid,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
        )
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / name
        details = {
            "gpu": args.gpu,
            "uuid": uuid,
            "pid": os.getpid(),
            "sample": args.sample,
            "max_credits": args.max_credits,
            "workers": args.workers,
        }
        with timer(timings, "queue", **details) as queue:
            io.write(folder / "current_run.json", {"run": name, **details})
            log("START", details, profile(cfg))
            try:
                run(args, cfg, root, folder, timings, details, queue)
            except ecnu.ServiceError as exc:
                queue["paused"] = str(exc)
                log("PAUSED", str(exc))
                raise SystemExit(2) from None


if __name__ == "__main__":
    main()
