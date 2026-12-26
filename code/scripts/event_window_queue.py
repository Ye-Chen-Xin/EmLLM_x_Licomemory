"""Fill LoCoMo v4.4.5 and v4.4.6 six-way window comparisons from saved v3 splits."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import shutil
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from lico_events import common as io
from lico_events import event_chunks, memory
from lico_events.models import profile
from lico_events.source import message_content, replay
from scripts import event_chunk_queue as q
from scripts.summary_queue import log, paths, timer, timing_status

PAIRS = ("v5", "v5-w2", "v6-greedy", "v6-greedy-w2", "v6.1", "v6.1-w2")
V3 = {"445": q.BASE, "446": q.V3}
ROOT = {"445": Path("artifacts/v4.4.5/locomo10/message/em_llm"), "446": q.ROOT}
GPUS = (0, 3)
HERE = Path("results/locomo445-446-windows")


def config(v):
    return yaml.safe_load((ROOT[v] / "server.yaml").read_text())


def setup_config():
    original = config("446")
    io.require(Path(original["output"]) == ROOT["446"], "wrong 446 root")
    legacy = yaml.safe_load(Path("results/licomemory-1835.yaml").read_text())
    io.require(Path(legacy["output"]) == q.BASE, "wrong 345 setup")
    legacy["output"] = str(ROOT["445"])
    legacy["profiles"]["event_extraction"] = original["profiles"]["event_extraction"]
    legacy["memory"].update(layout="session/event_chunk", extraction="event_extraction")
    io.require(
        legacy["runtime"] == original["runtime"] and legacy["memory"] == original["memory"],
        "mismatched v4 settings",
    )
    saved = ROOT["445"] / "server.yaml"
    if not saved.exists():
        saved.write_text(yaml.safe_dump(legacy, sort_keys=False))
    io.require(config("445") == legacy, "different 445 settings")
    for v in ROOT:
        cfg = config(v)
        p = cfg["profiles"][cfg["memory"]["extraction"]]
        io.require(
            not cfg["runtime"]["allow_paid_api"]
            and p.get("backend") != "cloud"
            and cfg["runtime"]["device_ids"] == "auto"
            and p["max_tokens"] == 6144
            and p["temperature"] == 0.1,
            "unexpected local profile",
        )


def complete_text(source, corpus):
    # v3.4.5's legacy rendered text lost a quoted suffix. Keep its event and
    # source-span coordinates, but read full messages just as the baseline did.
    messages = {
        (s["sid"], t["dia_id"]): t["raw"] for s in source["data"]["sessions"] for t in s["turns"]
    }
    restored = []
    for chunk in corpus["chunks"]:
        turns = [messages[chunk["source_session"], d] for d in chunk["dia_ids"]]
        full = "\n".join(t["speaker"] + ": " + message_content(t) for t in turns)
        if full != chunk["text"]:
            io.require(full.startswith(chunk["text"]), "unexpected event text difference")
            chunk["text"] = full
            restored.append(chunk["chunk_id"])
    return restored


def prepare_cell(v, group, cid, src, parents, meta):
    _, seg, upstream = paths(V3[v], group, cid)
    dest = paths(ROOT[v], group, cid)[2]
    segments = io.load(seg, "segments")
    post = segments["config"]["segment"]["message_postprocess"]
    method = group.removesuffix("-w2")
    raw = V3[v] / cid / "segment/llama3_8b_inst/SM/_SUCCESS"
    io.require(
        post["method"] == ("topic_choice_" if method == "v5" else "continuity_") + method
        and post["window_size"] == (2 if group.endswith("-w2") else 0)
        and segments["parents"] == {"source": src["id"], "segments": raw.read_text().strip()},
        f"incorrect upstream segmentation: {v}/{group}/{cid}",
    )
    if method == "v6.1":
        io.require(
            (post["temperature"], post["seed"], post["samples"]) == (1.0, 42, 3),
            "unexpected v6.1 parameters",
        )
    # The v3 summary run may be active. Its finished postprocessor output
    # already fully defines the message boundaries, even before its summaries.
    data = replay(src, segments)
    event_parents = {"source": src["id"], "segments": segments["id"]}
    if (upstream / "events/_SUCCESS").is_file():
        old = io.load(upstream / "events", "events")
        projected = [
            {k: w for k, w in e.items() if k != "fragments"} for e in old["data"]["events"]
        ]
        io.require(
            old["parents"] == event_parents and projected == data["events"], "upstream mismatch"
        )
    events = {"parents": event_parents, "data": data}
    corpus = event_chunks.event_chunks(src, segments, events)
    restored = complete_text(src, corpus)
    if (dest / "chunks/_SUCCESS").exists():
        ch = io.load(dest / "chunks", "chunks")
        if (dest / "events/_SUCCESS").exists():
            old = io.load(dest / "events", "events")
        else:
            old = io.load(upstream / "events", "events")
        io.require(
            ch["data"] == corpus
            and ch["parents"] == dict(parents, chunk_events=old["id"])
            and old["parents"] == event_parents
            and ch["config"]["group"] == group,
            "stale event chunks",
        )
    else:
        eid = io.save(
            dest / "events", "events", data, event_parents, {"replay": "v4-windows"}, True
        )
        io.save(
            dest / "chunks",
            "chunks",
            corpus,
            dict(parents, chunk_events=eid),
            dict(meta, group=group, raw_message_text=True),
            True,
        )
    return {
        "chunks": len(corpus["chunks"]),
        "restored": restored,
        "chunk_id": (dest / "chunks/_SUCCESS").read_text(),
    }


def check_facts(dest):
    f = io.load(dest / "facts", "facts")
    data, parents = memory.extraction_inputs(io.load(dest / "chunks", "chunks"))
    io.require(f["parents"] == parents, "wrong facts")
    memory.validate_facts(data["chunks"], f["data"])
    return f


def prepare(timings):
    setup_config()
    plan = []
    sys.path.insert(0, str(Path(config("446")["repos"]["lico"]).resolve()))
    with timer(timings, "chunk") as summary:
        for v, root in ROOT.items():
            for cid in q.CONVERSATIONS:
                src, parents, meta = q.prepare_shared(cid, root, V3[v], q.BASE)
                for group in PAIRS:
                    dest = paths(root, group, cid)[2]
                    info = prepare_cell(v, group, cid, src, parents, meta)
                    have = (dest / "facts/_SUCCESS").is_file()
                    graph = (dest / "graph/_SUCCESS").is_file()
                    if have:
                        check_facts(dest)
                    io.require(have or not graph, "graph without extraction")
                    plan.append(
                        dict(
                            version=v,
                            group=group,
                            cid=cid,
                            extract=not have,
                            build=not graph,
                            **info,
                        )
                    )
                log("CHUNKS", v, cid)
        summary["total"] = sum(x["chunks"] for x in plan)
        summary["needed"] = sum(x["chunks"] for x in plan if x["extract"])
        summary["graphs"] = sum(x["build"] for x in plan)
        log("PLAN", summary)
        io.write(HERE / "plan.json", plan)


def worklist():
    plan = json.loads((HERE / "plan.json").read_bytes())
    cells = {(x["version"], x["group"], x["cid"]) for x in plan}
    expected = {(v, g, c) for v in ROOT for g in PAIRS for c in q.CONVERSATIONS}
    io.require(len(plan) == len(cells) and cells == expected, "incomplete chunk plan")
    return sorted(plan, key=lambda x: (PAIRS.index(x["group"]), x["cid"], x["version"]))


def destination(row):
    return paths(ROOT[row["version"]], row["group"], row["cid"])[2]


def shared_sources():
    # Scope the response cache by conversation, not by version-specific
    # serialization of the same turns. The key also contains the full prompt.
    aliases = {}
    for c in q.CONVERSATIONS:
        src = [io.load(root / c / "source", "source") for root in ROOT.values()]

        def raw(s):
            return [
                (t["sid"], t["time"], [m["raw"] for m in t["turns"]]) for t in s["data"]["sessions"]
            ]

        io.require(
            raw(src[0]) == raw(src[1]) and all(s["data"]["cid"] == c for s in src),
            "different input conversations",
        )
        aliases[src[0]["id"]] = aliases[src[1]["id"]] = src[1]["id"]
    return aliases


class SharedGenerator(q.EventGenerator):
    def bind(self, parents):
        super().bind(parents)
        self.source_scope = io.sha(["session/event_chunk", self.aliases[parents["source"]]])


def worker(gpu, action, timings, jobs):
    free = q.gpu_setup(gpu)
    cfgs = {v: config(v) for v in ROOT}
    # One model per card. Only the raw request cache is shared. The actual
    # chunk/facts/graph paths and manifest parents belong to each variant.
    cfg = cfgs["446"]
    if action == "extract":
        io.require(free > 22000, "insufficient GPU memory")
        p = profile(cfg, cfg["memory"]["extraction"])
        reference = io.load(paths(q.ROOT, "v5", "c0")[2] / "facts", "facts")
        io.require(reference["config"]["profiles"]["extraction"] == p, "changed model")
        gen = SharedGenerator(p, cfg, False, "extraction")
        gen.aliases = shared_sources()
        log("EXTRACT", gpu, p["id"], p["max_tokens"], gen.workers)
    else:
        dim = json.loads(
            (Path(cfg["models"]) / cfg["memory"]["embedding"] / "config.json").read_bytes()
        )["hidden_size"]
    failures = []
    cursor = timings / f"gpu{gpu}.json"
    for row in iter(jobs.get, None):
        v, g, c = row["version"], row["group"], row["cid"]
        dest = destination(row)
        io.require(shutil.disk_usage(dest).free > 2 * 1024**3, "insufficient disk space")
        io.require((dest / "chunks/_SUCCESS").read_text() == row["chunk_id"], "changed chunk input")
        io.write(
            cursor,
            {
                "version": v,
                "group": g,
                "cid": c,
                "gpu": gpu,
                "pid": os.getpid(),
                "started": io.now(),
            },
        )
        log("START", action, gpu, v, g, c)
        try:
            with timer(timings / v / g, c, gpu=gpu) as rec:
                if action == "extract":
                    counts = q.extract_one(cfg, c, dest, gen)
                else:
                    counts = q.build_one(cfgs[v], c, dest, dim)
                io.require(counts["chunks"] == row["chunks"], "incomplete chunk coverage")
                rec.update(counts)
                log("DONE", action, gpu, v, g, c, counts)
        except Exception:  # noqa: BLE001 - still process the other conversations
            failures.append((v, g, c))
            traceback.print_exc()
    io.write(cursor, {"gpu": gpu, "state": "finished", "failed": failures})
    if failures:
        raise SystemExit(1)


def validate_graph(row):
    v, c = row["version"], row["cid"]
    d = destination(row)
    shared = ROOT[v] / c
    facts = check_facts(d)
    chunks = io.load(d / "chunks", "chunks")
    summaries = io.load(shared / "summaries", "summaries")
    graph = io.load(d / "graph", "graph")
    io.require(
        graph["parents"]
        == {
            "source": (shared / "source/_SUCCESS").read_text(),
            "events": (shared / "sessions/_SUCCESS").read_text(),
            "chunks": chunks["id"],
            "summaries": summaries["id"],
            "facts": facts["id"],
        },
        "graph inputs mismatch",
    )
    data = graph["data"]
    io.require(
        chunks["id"] == row["chunk_id"]
        and data["chunks"] == chunks["data"]["chunks"]
        and data["summaries"] == summaries["data"] == io.load(q.BASE / c / "E0/summaries")["data"],
        "wrong graph contents",
    )
    cc = data["chunks"]
    io.require(
        data["memberships"] == [{"event": x["session_id"], "chunk": x["chunk_id"]} for x in cc]
        and all(
            len(r["embedding"]) == 1024
            and r["paths"]
            and all(p["session_id"] == cc[p["chunk_id"]]["session_id"] for p in r["paths"])
            for r in data["rels"]
        )
        and all(len(n["embedding"]) == 1024 for _, n in data["nodes"] if "entity_name" in n),
        "invalid paths or embeddings",
    )
    return dict(
        row,
        graph=graph["id"],
        relations=len(data["rels"]),
        nodes=len(data["nodes"]),
        sessions=len(data["summaries"]),
        skipped=[x["chunk"] for x in facts["data"] if "extraction_error" in x],
    )


def execute(action, timings, info):
    plan = worklist()
    if action == "audit":
        records = []
        for row in plan:
            records.append(validate_graph(row))
        io.write(HERE / "audit.json", records)
        info.update(graphs=len(records), skipped=sum(len(r["skipped"]) for r in records))
        log("VERIFIED", info)
        return
    setup_config()
    ctx = mp.get_context("spawn")
    jobs = ctx.Queue()
    queued = []
    for row in plan:
        if not row[action]:
            continue
        d = destination(row)
        if action == "extract" and (d / "facts/_SUCCESS").exists():
            check_facts(d)
        elif action == "build" and (d / "graph/_SUCCESS").exists():
            validate_graph(row)
        else:
            queued.append(row)
    info["tasks"] = len(queued)
    log("QUEUE", action, len(queued), "cards", GPUS)
    if not queued:
        return
    processes = [ctx.Process(target=worker, args=(gpu, action, timings, jobs)) for gpu in GPUS]
    for p in processes:
        p.start()
    for item in [*queued, None, None]:
        jobs.put(item)
    jobs.cancel_join_thread()
    for p in processes:
        p.join()
    info["exit_codes"] = [p.exitcode for p in processes]
    io.require(not any(info["exit_codes"]), f"{action} failed: {info['exit_codes']}")


def status():
    current = json.loads((HERE / "current.json").read_bytes())
    timings = HERE / "timings" / current["run"]
    print(current, timing_status(timings, "queue"))
    for gpu in GPUS:
        path = timings / f"gpu{gpu}.json"
        if path.exists():
            print(json.loads(path.read_bytes()))
    plan = worklist()
    for v in ROOT:
        for g in PAIRS:
            counts = Counter()
            for row in plan:
                if row["version"] != v or row["group"] != g:
                    continue
                d = destination(row)
                done, failed = q.progress(d / "facts")
                counts.update(
                    total=row["chunks"],
                    processed=done,
                    skipped=failed,
                    graphs=int((d / "graph/_SUCCESS").is_file()),
                )
            print(
                v,
                g,
                f"{counts['processed']}/{counts['total']}",
                f"skipped={counts['skipped']}",
                f"graphs={counts['graphs']}/10",
            )


def locked_run(action):
    os.umask(0o077)
    HERE.mkdir(parents=True, exist_ok=True)
    for root in ROOT.values():
        (root / "event_chunk_queue").mkdir(parents=True, exist_ok=True)
    with (
        (ROOT["445"] / "event_chunk_queue/queue.lock").open("a") as a,
        (ROOT["446"] / "event_chunk_queue/queue.lock").open("a") as b,
    ):
        for f in (a, b):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = HERE / "timings" / name
        with timer(timings, "queue", stage=action, pid=os.getpid()) as info:
            io.write(HERE / "current.json", {"stage": action, "run": name, "pid": os.getpid()})
            if action == "chunk":
                prepare(timings)
            else:
                execute(action, timings, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("chunk", "extract", "build", "status", "audit"))
    action = parser.parse_args().action
    if action == "status":
        status()
    else:
        locked_run(action)


if __name__ == "__main__":
    main()
