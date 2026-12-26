"""Offline graph retrieval on physical GPU 7. No API client or credential access."""

import asyncio
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from lico_events import common as io
from lico_events import memory, qa
from scripts import query_queue
from scripts.eventlens_graphs import GPU, ROOTS, RUN
from scripts.eventlens_queue import V3, config, q, target
from scripts.summary_queue import log, timer

BATCH = 9


def cached_entities(prompt, *, profile):
    key = io.sha(["query", profile, prompt])
    path = q.BASE / "responses" / key / "response.json"
    row = json.loads(path.read_bytes())
    io.require(io.sha(row["raw"]) == row["sha"], "bad entity parser cache")
    return row["raw"]


def retrieve_one(question, *, graph, conf, index, parse, ranking):
    (row,) = asyncio.run(
        qa.query(graph, [question], conf, index, parse, lambda _: None, ranking=ranking)
    )
    io.require(row.pop("response") is None and row["prompt"].strip(), "expected retrieval only")
    return row


def retrieve(root, cid, key, conf, embed, meta, pool):
    from lico_events.batch_retrieval import BatchIndex

    dest = target(root, cid)
    questions = io.load(root / cid / "questions", "questions")
    parents = {"graph": key, "questions": questions["id"]}
    out = dest / "retrieval-ecnu-max"
    io.require((dest / "graph/_SUCCESS").read_text() == key, "different graph")
    items = questions["data"]
    if (out / "_SUCCESS").exists():
        record = io.load(out, "retrieval")
        io.require(record["config"] == meta and record["parents"] == parents, "stale retrieval")
        rows = record["data"]
    else:
        graph = io.load(dest / "graph", "graph")
        io.require(
            graph["id"] == key
            and graph["config"]["embedding"] == meta["embedding"]
            and graph["parents"]["source"] == questions["parents"]["source"],
            "wrong graph",
        )
        index = BatchIndex(embed, graph["data"], items, batch_size=BATCH)
        job = partial(
            retrieve_one,
            graph=graph["data"],
            conf=conf,
            index=index,
            parse=partial(cached_entities, profile=meta["profiles"]["query"]),
            ranking=meta["ranking"],
        )
        rows = []
        for start in range(0, len(items), BATCH):
            rows.extend(pool.map(job, items[start : start + BATCH]))
        io.require(len(rows) == len(items), "missing retrievals")
        io.save(out, "retrieval", rows, parents, meta)
    io.require(
        all(all(r[k] == v for k, v in item.items()) for item, r in zip(items, rows, strict=True)),
        "mismatched question",
    )
    # References are opened only after retrieval has been saved.
    gold = io.load(root / cid / "gold", "gold")
    io.require(gold["parents"]["questions"] == questions["id"], "wrong gold")
    recalls = []
    for r, g in zip(rows, gold["data"], strict=True):
        io.require(r["qid"] == g["qid"], "wrong order")
        evidence = set(g.get("evidence", []))
        if evidence:
            recalls.append(len(evidence.intersection(r["dia_ids"])) / len(evidence))
    return len(rows), recalls, sum(bool(r["fallbacks"]) for r in rows)


def main():
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cfg = config(V3)
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    cards = json.loads((RUN / "graphs.json").read_bytes())
    io.require(q.gpu_setup(GPU) > 5500, "insufficient GPU memory")
    from base.embeddings import EmbeddingManager

    conf = memory.native_config(cfg)
    embed = EmbeddingManager(conf.embedding)
    io.require(embed.device.type == "cuda" and hasattr(embed.client, "encode"), "expected CUDA BGE")
    meta = {
        "profiles": {"query": query_queue.profile(cfg)},
        "batch_size": BATCH,
        "ranking": cfg["memory"]["ranking"],
        "rerank_k": conf.retriever.rerank_k,
        "embedding": io.sha(io.inventory(Path(conf.embedding.model))),
        "upstream": io.sha(io.inventory(Path(cfg["repos"]["lico"]), {".py", ".yaml"})),
        "code": io.sha(
            [
                io.filehash(p)
                for p in (
                    qa.__file__,
                    memory.__file__,
                    __file__,
                    "lico_events/native_candidates.py",
                    "lico_events/batch_retrieval.py",
                )
            ]
        ),
    }
    log("LOCAL ONLY", "BGE batch", BATCH, "workers", BATCH)
    report = {}
    timings = RUN / "timings" / io.run
    with timer(timings, "retrieve", gpu=GPU, batch=BATCH), ThreadPoolExecutor(BATCH) as pool:
        for name, root in ROOTS.items():
            recalls = []
            total = fallbacks = 0
            for cid in q.CONVERSATIONS:
                with timer(timings / name, cid) as info:
                    n, rr, f = retrieve(root, cid, cards[name][cid], conf, embed, meta, pool)
                    total += n
                    recalls.extend(rr)
                    fallbacks += f
                    info.update(done=n, fallbacks=f)
                    report[name] = {
                        "done": total,
                        "recall_n": len(recalls),
                        "recall": mean(recalls),
                        "fallbacks": fallbacks,
                    }
                    io.write(RUN / "retrieval.json", report)
                    log("RETRIEVED", name, cid, report[name])
            io.require(total == 1986 and len(recalls) == 1982, "wrong number of questions")


if __name__ == "__main__":
    main()
