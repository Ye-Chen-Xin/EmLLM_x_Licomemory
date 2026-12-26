"""Use the verified EventLens V6+DP ranges directly for LoCoMo v3.4.7 and v4.4.7."""

import argparse
import fcntl
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import yaml

from lico_events import common as io
from lico_events import event_chunks, memory
from lico_events.models import Generator, profile
from lico_events.source import replay
from scripts import event_chunk_queue as q
from scripts.eventlens_boundaries import DATA_SHA, HERE, MODEL_SHA, validate_partition
from scripts.summary_queue import PROFILE, log, stage, timer

SPLITS = HERE / "boundaries.json"
BOUNDARY_SHA = "3adc23b7e2e6c08954764a565ff16aec17b2d26a1122674a7f7abf9eed5a12fe"
V3 = Path("artifacts/v3.4.7/locomo10/message/eventlens-v6-dp")
V4 = Path("artifacts/v4.4.7/locomo10/message/eventlens-v6-dp")
SPEC = {
    "method": "EventLens V6+DP",
    "model_sha256": MODEL_SHA,
    "partition_sha256": BOUNDARY_SHA,
    "prior": "v3.4.5/v6-greedy-w2",
    "limit": 10,
    "cost": 0.38,
    "dialog": True,
}
TASKS = {"summary": (V3, 1, "summaries"), "extraction": (V4, 2, "facts")}


def target(root, cid):
    return root / cid / PROFILE / "licomemory"


def config(root):
    old = q.V3 if root == V3 else q.ROOT
    cfg = yaml.safe_load((old / "server.yaml").read_bytes())
    io.require(
        Path(cfg["output"]) == old
        and not cfg["runtime"]["allow_paid_api"]
        and cfg["runtime"]["device_ids"] == "auto",
        "expected local LoCoMo settings",
    )
    cfg.update(output=str(root), segment=SPEC)
    cfg.pop("postprocess", None)
    return cfg


def segment_rows(source, saved):
    """Translate immutable message indices to full-text offsets. No boundary decisions."""
    rows = []
    for s, item in zip(source["data"]["sessions"], saved, strict=True):
        turns, spans = s["turns"], item["ranges"]
        io.require(
            item["sid"] == s["sid"]
            and item["time"] == s["time"]
            and item["dia_ids"] == [t["dia_id"] for t in turns],
            "misaligned messages",
        )
        validate_partition(spans, len(turns))
        bounds = [turns[a]["span"][0] for a, _ in spans] + [len(s["text"])]
        rows.append(
            {
                "sid": s["sid"],
                "text_hash": s["text_hash"],
                "bounds": bounds,
                # Existing replay format uses this field for complete-message coordinates.
                "message_postprocess": {"event_ranges": spans},
                "initial": [],
                "token_count": 0,
                "valid_nll_count": 0,
                "nll_sum": 0,
            }
        )
    return rows


def reuse_facts(cid, chunks):
    corpus, parents = memory.extraction_inputs(chunks)
    old = io.load(q.V3 / cid / "facts", "facts")
    io.require(old["parents"] == parents, "changed pair source, order, dates, IDs or text")
    memory.validate_facts(corpus["chunks"], old["data"])
    skipped = [r["chunk"] for r in old["data"] if "extraction_error" in r]
    errors = json.loads((q.V3 / cid / "facts/failed_chunks.json").read_bytes())
    io.require(skipped == [r["chunk"] for r in errors], "incomplete shared failure list")
    dest = V3 / cid / "facts"
    io.write(dest / "failed_chunks.json", errors)
    io.write(dest / "reuse.json", {"origin": str(q.V3 / cid / "facts"), "original_id": old["id"]})
    key = io.save(dest, "facts", old["data"], parents, old["config"], True)
    io.require(key == old["id"], "shared facts changed")
    return skipped


def prepare_one(cid, saved, cfg, conversation):
    for kind in ("source", "questions", "gold"):
        old = io.load(q.V3 / cid / kind, kind)
        io.save(V3 / cid / kind, kind, old["data"], old["parents"], old["config"], True)
    src, parents, meta = q.prepare_shared(cid, V4, V3, q.BASE)
    io.require(
        src["data"]["cid"] == cid
        and all(
            [t["raw"] for t in s["turns"]] == conversation["session_" + s["sid"][1:]]
            for s in src["data"]["sessions"]
        ),
        "different original dialogue",
    )
    rows = segment_rows(src, saved["sessions"])
    seg_path = V3 / cid / "segment" / PROFILE / "V6-DP"
    io.save(
        seg_path,
        "segments",
        rows,
        {
            "source": src["id"],
            "course_source": saved["source"],
            "course_segments": saved["segments"],
        },
        {"mode": "V6-DP", "segment": SPEC, "profiles": {"segment": {"id": "EventLens/V6+DP"}}},
        True,
    )
    seg = io.load(seg_path, "segments")
    dest = target(V3, cid)
    data = replay(src, seg)
    eid = io.save(
        dest / "events",
        "events",
        data,
        {"source": src["id"], "segments": seg["id"]},
        {"partition": BOUNDARY_SHA},
        True,
    )
    events = io.load(dest / "events", "events")
    args = SimpleNamespace(
        stage="chunk",
        conversation=cid,
        source=V3 / cid / "source",
        events=dest / "events",
        allow_paid=False,
        resume=True,
        profile=None,
    )
    stage(args, cfg, dest / "chunks")
    pairs = io.load(dest / "chunks", "chunks")
    io.require(
        pairs["data"]["session_ids"] == [e["event"] for e in data["events"]],
        "event summary keys mismatch",
    )
    skipped = reuse_facts(cid, pairs)
    corpus = event_chunks.event_chunks(src, seg, events)
    io.require(
        [c["dia_ids"] for c in corpus["chunks"]]
        == [s["dia_ids"][a:b] for s in saved["sessions"] for a, b in s["ranges"]],
        "changed EventLens ranges",
    )
    chunk_id = io.save(
        target(V4, cid) / "chunks",
        "chunks",
        corpus,
        dict(parents, chunk_events=eid),
        dict(meta, partition=BOUNDARY_SHA),
        True,
    )
    return {
        "events": len(data["events"]),
        "pairs": len(pairs["data"]["chunks"]),
        "sessions": len(corpus["session_ids"]),
        "skipped": skipped,
        "event_id": eid,
        "chunk_id": chunk_id,
    }


def prepare():
    io.require(
        io.filehash(SPLITS) == BOUNDARY_SHA and io.filehash("data/locomo10.json") == DATA_SHA,
        "different dataset or partition",
    )
    saved = json.loads(SPLITS.read_bytes())["conversations"]
    data = json.loads(Path("data/locomo10.json").read_bytes())
    for root in (V3, V4):
        root.mkdir(parents=True, exist_ok=True)
        path = root / "server.yaml"
        cfg = config(root)
        if not path.exists():
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        io.require(cfg == yaml.safe_load(path.read_bytes()), "changed configuration")
    cfg = config(V3)
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    plan = {}
    for cid, conv in zip(q.CONVERSATIONS, data, strict=True):
        plan[cid] = prepare_one(cid, saved[cid], cfg, conv["conversation"])
        log("READY", cid, plan[cid])
    counts = {k: sum(v[k] for v in plan.values()) for k in ("events", "sessions", "pairs")}
    io.require(counts == {"events": 980, "sessions": 272, "pairs": 3011}, "unexpected totals")
    io.write(HERE / "plan.json", plan)
    log("VERIFIED", counts, "shared pair failures", sum(len(v["skipped"]) for v in plan.values()))


def summarize(cfg, cid, dest, gen):
    args = SimpleNamespace(
        stage="summarize",
        conversation=cid,
        source=V3 / cid / "source",
        events=dest / "events",
        allow_paid=False,
        resume=True,
        profile=None,
    )
    out = dest / "summaries"
    stage(args, cfg, out, gen)
    rows = io.load(out, "summaries")
    ids = io.load(dest / "chunks", "chunks")["data"]["session_ids"]
    stats = json.loads((out / "summary_stats.json").read_bytes())
    io.require(
        [r["session_id"] for r in rows["data"]] == ids and len(ids) == stats["total"],
        "incomplete summary set",
    )
    return {k: stats[k] for k in ("total", "retries", "fallbacks")}


def worker(role):
    root, gpu, _ = TASKS[role]
    free = q.gpu_setup(gpu)
    io.require(free > 22000, f"insufficient free VRAM on GPU{gpu}")
    cfg = config(root)
    io.require(cfg == yaml.safe_load((root / "server.yaml").read_bytes()), "wrong settings")
    plan = json.loads((HERE / "plan.json").read_bytes())
    io.require(
        set(plan) == set(q.CONVERSATIONS) and sum(p["events"] for p in plan.values()) == 980,
        "missing EventLens preparation",
    )
    p = profile(cfg, cfg["memory"][role])
    io.require(
        p.get("backend") != "cloud"
        and p["id"] == "meta-llama/Meta-Llama-3-8B-Instruct"
        and p["temperature"] == 0.1
        and p["max_tokens"] == (1000 if root == V3 else 6144),
        "wrong local model",
    )
    cls = Generator if root == V3 else q.EventGenerator
    gen = cls(p, cfg, False, role)
    log("START", role, gpu, os.getpid(), p["id"], p["max_tokens"], "workers", gen.workers)
    timings = HERE / "timings" / role / io.run
    with timer(timings, "queue", gpu=gpu, pid=os.getpid(), role=role) as info:
        info["failed"] = []
        for cid, row in plan.items():
            dest = target(root, cid)
            key = "events" if root == V3 else "chunks"
            expected = row["event_id" if root == V3 else "chunk_id"]
            io.require((dest / key / "_SUCCESS").read_text() == expected, "input changed")
            io.require(shutil.disk_usage(root).free > 2 * 1024**3, "insufficient disk space")
            log("RUN", role, cid, row["events"])
            try:
                with timer(timings, cid, gpu=gpu) as counts:
                    result = (
                        summarize(cfg, cid, dest, gen)
                        if root == V3
                        else q.extract_one(cfg, cid, dest, gen)
                    )
                    io.require(
                        result["total" if root == V3 else "chunks"] == row["events"],
                        "incomplete output",
                    )
                    counts.update(result)
                    log("DONE", role, cid, result)
            except Exception:  # noqa: BLE001 - continue independent conversations
                info["failed"].append(cid)
                traceback.print_exc()
    if info["failed"]:
        raise SystemExit(1)


def status():
    plan = json.loads((HERE / "plan.json").read_bytes())
    for role, (root, gpu, kind) in TASKS.items():
        total = finished = errors = 0
        for cid, row in plan.items():
            folder = target(root, cid) / kind
            if (folder / "_SUCCESS").exists():
                result = io.load(folder, kind)["data"]
                io.require(len(result) == row["events"], "wrong count")
                finished += 1
                total += len(result)
                if root == V3:
                    errors += json.loads((folder / "summary_stats.json").read_bytes())["fallbacks"]
                else:
                    errors += sum("extraction_error" in r for r in result)
            elif root == V4:
                n, skipped = q.progress(folder)
                total += n
                errors += skipped
            elif (folder / "trace.jsonl").exists():
                calls = [
                    json.loads(line)
                    for line in (folder / "trace.jsonl").read_text().splitlines()
                    if line.endswith("}") and '"operation":"summary_parse"' in line
                ]
                if calls:
                    seen = {
                        r["session_id"]: r
                        for r in calls
                        if r["run_id"] == calls[-1]["run_id"] and r["status"] == "ok"
                    }
                    total += len(seen)
                    errors += sum(r["method"] == "fallback" for r in seen.values())
        exit_file = HERE / f"{role}.exit"
        state = exit_file.read_text().strip() if exit_file.exists() else "not started"
        label = "fallbacks" if root == V3 else "skipped"
        print(
            f"GPU{gpu} {role} state={state} processed={total}/980 "
            f"published={finished}/10 {label}={errors}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", *TASKS))
    action = parser.parse_args().action
    if action == "status":
        return status()
    os.umask(0o077)
    HERE.mkdir(exist_ok=True, parents=True)
    with (HERE / "inputs.lock").open("a") as guard:
        lock = fcntl.LOCK_EX if action == "prepare" else fcntl.LOCK_SH
        fcntl.flock(guard, lock | fcntl.LOCK_NB)
        if action == "prepare":
            return prepare()
        with (HERE / f"{action}.lock").open("a") as task:
            fcntl.flock(task, fcntl.LOCK_EX | fcntl.LOCK_NB)
            flag = HERE / f"{action}.exit"
            flag.write_text("running\n")
            try:
                worker(action)
            except BaseException:
                flag.write_text("1\n")
                raise
            flag.write_text("0\n")


if __name__ == "__main__":
    main()
