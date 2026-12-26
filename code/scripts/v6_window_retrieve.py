"""Prepare LoCoMo window comparisons locally using the existing entity cache."""

import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from lico_events import common as io
from lico_events import memory, qa
from lico_events.__main__ import pinned_code
from scripts import event_window_queue as windows
from scripts import eventlens_retrieve as offline
from scripts import query_queue
from scripts.summary_queue import log, paths, timer

RUN = Path("results/locomo345-445-v6")
GPU = 7
BATCH = offline.BATCH
ROOTS = {"345": windows.q.BASE, "346": windows.q.V3, **windows.ROOT}
JOBS = (
    ("445", "v6-greedy-w2"),
    ("345", "v6-greedy"),
    ("445", "v6-greedy"),
    ("345", "v6.1"),
    ("445", "v6.1"),
    ("445", "v6.1-w2"),
)
CONVERSATIONS = windows.q.CONVERSATIONS


def setup():
    cfg = windows.config("445")
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    return cfg


def validate(jobs=JOBS):
    counts = {}
    for cid in CONVERSATIONS:
        original = io.load(ROOTS["345"] / cid / "questions", "questions")
        items = original["data"]
        counts[cid] = len(items)
        for version, group in jobs:
            root = ROOTS[version]
            dest = paths(root, group, cid)[2]
            qs = io.load(root / cid / "questions", "questions")
            io.require(qs["data"] == items and (dest / "graph/_SUCCESS").is_file(), "wrong inputs")
    io.require(sum(counts.values()) == 1986, "wrong question count")
    return counts


def retrieve(root, group, cid, conf, embed, meta, pool):
    from lico_events.batch_retrieval import BatchIndex

    dest = paths(root, group, cid)[2]
    qs = io.load(root / cid / "questions", "questions")
    items = qs["data"]
    out = dest / "retrieval-ecnu-max"
    parents = {"graph": (dest / "graph/_SUCCESS").read_text(), "questions": qs["id"]}
    if (out / "_SUCCESS").is_file():
        record = io.load(out, "retrieval")
        io.require(record["config"] == meta and record["parents"] == parents, "stale retrieval")
        rows = record["data"]
    else:
        graph = io.load(dest / "graph", "graph")
        io.require(
            graph["id"] == parents["graph"]
            and graph["parents"]["source"] == qs["parents"]["source"]
            and graph["config"]["embedding"] == meta["embedding"],
            "wrong graph, source or embedding",
        )
        index = BatchIndex(embed, graph["data"], items, BATCH)
        job = partial(
            offline.retrieve_one,
            graph=graph["data"],
            conf=conf,
            index=index,
            parse=partial(offline.cached_entities, profile=meta["profiles"]["query"]),
            ranking=meta["ranking"],
        )
        rows = []
        for start in range(0, len(items), BATCH):
            rows.extend(pool.map(job, items[start : start + BATCH]))
        io.require([r["qid"] for r in rows] == [q["qid"] for q in items], "bad question order")
        io.save(out, "retrieval", rows, parents, meta)

    gold = io.load(root / cid / "gold", "gold")
    io.require(gold["parents"]["questions"] == qs["id"], "wrong references")
    recalls = []
    for r, g in zip(rows, gold["data"], strict=True):
        io.require(r["qid"] == g["qid"], "wrong reference order")
        evidence = set(g.get("evidence", []))
        if evidence:
            recalls.append(len(evidence.intersection(r["dia_ids"])) / len(evidence))
    return len(rows), recalls, sum(bool(r["fallbacks"]) for r in rows)


def main(*, run=RUN, jobs=JOBS):
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cfg = setup()
    validate(jobs)
    io.require(windows.q.gpu_setup(GPU) > 5500, "insufficient GPU memory")
    from base.embeddings import EmbeddingManager

    conf = memory.native_config(cfg)
    embed = EmbeddingManager(conf.embedding)
    io.require(
        embed.device.type == "cuda" and cfg["memory"]["ranking"] == "weighted", "wrong config"
    )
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
                    offline.__file__,
                    "lico_events/native_candidates.py",
                    "lico_events/batch_retrieval.py",
                )
            ]
        ),
    }
    # Layout selection is outside retrieve(). Accept the previous identical retrieval for phase one.
    if run == RUN:
        meta["code"] = pinned_code({"retrieve": meta["code"]}, "window_retrieval")["retrieve"]
    report = {}
    log("LOCAL ONLY", "BGE batch", BATCH, "workers", BATCH)
    with ThreadPoolExecutor(BATCH) as pool:
        for version, group in jobs:
            name = f"{version}-{group}"
            recalls = []
            total = fallbacks = 0
            for cid in CONVERSATIONS:
                with timer(run / "timings" / io.run / name, cid) as info:
                    n, rr, f = retrieve(ROOTS[version], group, cid, conf, embed, meta, pool)
                    info.update(done=n, fallbacks=f)
                    total += n
                    recalls.extend(rr)
                    fallbacks += f
                    report[name] = {
                        "done": total,
                        "recall_n": len(recalls),
                        "recall": mean(recalls),
                        "fallbacks": fallbacks,
                    }
                    io.write(run / "retrieval.json", report)
                    log("RETRIEVED", name, cid, report[name])
            io.require(total == 1986 and len(recalls) == 1982, "wrong coverage")


if __name__ == "__main__":
    main()
