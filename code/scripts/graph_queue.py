"""Build and verify the five LoCoMo graph sets serially on one physical GPU."""

import argparse
import fcntl
import json
import os
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

from lico_events import common as io
from scripts.extraction_queue import CONVERSATIONS
from scripts.summary_queue import GROUPS, log, paths, stage, timer, timing_status


def build_one(cfg, group, cid, dimension):
    root = Path(cfg["output"])
    source, _, target = paths(root, group, cid)
    args = SimpleNamespace(
        stage="build",
        conversation=cid,
        source=source,
        events=target / "events",
        chunks=target / "chunks",
        facts=root / cid / "facts",
        summaries=target / "summaries",
        resume=True,
        allow_paid=False,
        profile=None,
    )
    out = target / "graph"
    stage(args, cfg, out)
    data = io.load(out, "graph")["data"]
    # GraphBuilder also creates nodes for relation endpoints absent from entity lines.
    entities = [node for _, node in data["nodes"] if "entity_name" in node]
    for rows in (entities, data["rels"]):
        io.require(
            all(len(row.get("embedding", [])) == dimension for row in rows),
            f"missing or incomplete embeddings: {group}/{cid}",
        )
    return {
        "nodes": len(data["nodes"]),
        "entity_vectors": len(entities),
        "relation_vectors": len(data["rels"]),
        "chunks": len(data["chunks"]),
        "summaries": len(data["summaries"]),
        "memberships": len(data["memberships"]),
    }


def status(folder):
    latest = json.loads((folder / "current_run.json").read_bytes())
    timings = folder / "timings" / latest["run"]
    print("queue", timing_status(timings, "queue"), "GPU", latest["gpu"], timings)
    for group in GROUPS:
        done = 0
        other = []
        for cid in CONVERSATIONS:
            path = timings / group / f"{cid}.json"
            if path.is_file():
                state = json.loads(path.read_bytes())["state"]
                if state == "finished":
                    done += 1
                else:
                    other.append(f"{cid}={state}")
        print(group, f"{done}/{len(CONVERSATIONS)}", timing_status(timings, group), *other)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="results/licomemory-1835.yaml")
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    folder = Path(cfg["output"]) / "graph_queue"
    if args.status:
        return status(folder)
    os.umask(0o077)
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
        import torch

        io.require(torch.cuda.device_count() == 1 and torch.cuda.is_available(), "GPU unavailable")
        model = Path(cfg["models"]) / cfg["memory"]["embedding"]
        dimension = json.loads((model / "config.json").read_bytes())["hidden_size"]
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / name
        details = {"gpu": args.gpu, "uuid": uuid, "pid": os.getpid()}
        failed = []
        with timer(timings, "queue", **details) as queue:
            io.write(folder / "current_run.json", dict(run=name, **details))
            log("START", details, model, dimension)
            for group in GROUPS:
                with timer(timings, group, **details) as info:
                    for cid in CONVERSATIONS:
                        log("RUN", group, cid)
                        try:
                            with timer(timings / group, cid, **details) as record:
                                counts = build_one(cfg, group, cid, dimension)
                                record.update(counts)
                                log("DONE", group, cid, counts)
                        except Exception:  # noqa: BLE001 - keep independent conversations running
                            failed.append((group, cid))
                            log("ERROR", group, cid)
                            traceback.print_exc()
                    info["failed"] = [c for g, c in failed if g == group]
            queue["failed"] = failed
            log("END", "failed", failed)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
