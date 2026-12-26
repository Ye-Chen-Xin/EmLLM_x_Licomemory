"""Build both EventLens layouts and check the inputs, embeddings and relation provenance."""

import json
import os
import shutil

from lico_events import common as io
from scripts import eventlens_queue as events
from scripts import graph_queue
from scripts.eventlens_queue import HERE, V3, V4, q, target
from scripts.summary_queue import log, timer

GPU = 7
GROUP = "eventlens-v6-dp"
ROOTS = {"347": V3, "447": V4}
RUN = HERE / "downstream"


def inputs(root, cid):
    base = root / cid
    dest = target(root, cid)
    return {
        "source": base / "source",
        "events": dest / "events" if root == V3 else base / "sessions",
        "chunks": dest / "chunks",
        "facts": base / "facts" if root == V3 else dest / "facts",
        "summaries": dest / "summaries" if root == V3 else base / "summaries",
    }


def verify(root, cid, plan):
    dest = target(root, cid)
    graph = io.load(dest / "graph", "graph")
    expected = {k: (p / "_SUCCESS").read_text().strip() for k, p in inputs(root, cid).items()}
    io.require(graph["parents"] == expected, f"wrong graph parents {root}/{cid}")
    g = graph["data"]
    chunks = g["chunks"]
    summaries = [s["session_id"] for s in g["summaries"]]
    io.require(
        (
            expected["events"] == plan["event_id"]
            if root == V3
            else expected["chunks"] == plan["chunk_id"]
        )
        and len(chunks) == plan["pairs" if root == V3 else "events"]
        and len(summaries) == plan["events" if root == V3 else "sessions"]
        and {e for c in chunks for e in c["event_ids"]} == set(summaries),
        f"wrong graph layout {root}/{cid}",
    )
    io.require(
        all(
            r["paths"]
            and len(r["embedding"]) == 1024
            and all(p["session_id"] in chunks[p["chunk_id"]]["event_ids"] for p in r["paths"])
            for r in g["rels"]
        )
        and all(len(n["embedding"]) == 1024 for _, n in g["nodes"] if "entity_name" in n),
        f"wrong paths or embeddings {root}/{cid}",
    )
    return graph["id"]


def main():
    os.umask(0o077)
    io.require(io.filehash(events.SPLITS) == events.BOUNDARY_SHA, "different EventLens splits")
    plan = json.loads((HERE / "plan.json").read_bytes())
    io.require(q.gpu_setup(GPU) > 8000, "insufficient VRAM")
    timings = RUN / "timings" / io.run
    cards = {}
    with timer(timings, "build", gpu=GPU, pid=os.getpid()):
        for name, root in ROOTS.items():
            cfg = events.config(root)
            io.require(cfg["memory"]["embedding"] == "BAAI/bge-m3", "wrong embedding model")
            cards[name] = {}
            for cid in q.CONVERSATIONS:
                io.require(shutil.disk_usage(root).free > 4 * 1024**3, "low disk")
                log("BUILD", name, cid)
                with timer(timings / name, cid, gpu=GPU) as info:
                    if root == V3:
                        counts = graph_queue.build_one(cfg, GROUP, cid, 1024)
                    else:
                        counts = q.build_one(cfg, cid, target(root, cid), 1024)
                    key = verify(root, cid, plan[cid])
                    info.update(counts, graph=key)
                    cards[name][cid] = key
                    log("BUILT", name, cid, counts)
        io.write(RUN / "graphs.json", cards)
        log("VERIFIED", len(ROOTS) * len(q.CONVERSATIONS), "graphs")


if __name__ == "__main__":
    main()
