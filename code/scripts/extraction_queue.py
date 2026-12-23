"""Run shared LoCoMo extraction with one model on physical GPU 4."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import yaml

from lico_events import common as io
from lico_events.memory import extraction_inputs, validate_facts
from lico_events.models import EXTRACTION_MAX_ATTEMPTS, Generator, profile
from scripts.summary_queue import GROUPS, log, paths, stage, timer, timing_status

GPU = 4
CONVERSATIONS = tuple(f"c{i}" for i in range(10))


def shared_inputs(root, cid):
    manifests = [paths(root, group, cid)[2] / "chunks" for group in GROUPS]
    corpus, parents = extraction_inputs(io.load(manifests[0], "chunks"))
    for other in manifests[1:]:
        io.require(
            extraction_inputs(io.load(other, "chunks")) == (corpus, parents),
            f"different chunks: {other}",
        )
    return manifests[0], corpus["chunks"], parents


def results(root, cid, chunks, parents):
    data = io.load(root / cid / "facts", "facts")
    io.require(data["parents"] == parents, f"wrong extraction source: {cid}")
    rows = data["data"]
    validate_facts(chunks, rows)
    skipped = [r["chunk"] for r in rows if "extraction_error" in r]
    return {
        "chunks": len(rows),
        "skipped": skipped,
        "entities": sum(len(row["entities"]) for row in rows),
        "relationships": sum(len(row["relationships"]) for row in rows),
        "empty": sum(not row["entities"] and not row["relationships"] for row in rows)
        - len(skipped),
    }


def status(root, timings):
    print("Queue", timing_status(timings, "queue"), timings)
    processed = total = skipped_count = 0
    for cid in CONVERSATIONS:
        _, chunks, parents = shared_inputs(root, cid)
        folder = root / cid / "facts"
        info = ""
        completed = 0
        skipped = []
        if (folder / "_SUCCESS").is_file():
            counts = results(root, cid, chunks, parents)
            completed = counts.pop("chunks")
            skipped = counts.pop("skipped")
            info = " ".join(f"{k}={v}" for k, v in counts.items())
        elif (folder / "trace.jsonl").is_file():
            records = [
                json.loads(line)
                for line in (folder / "trace.jsonl").read_text().splitlines()
                if line.endswith("}")
            ]
            calls = [r for r in records if r["operation"] == "extract_chunk"]
            if calls:
                current = [r for r in calls if r["run_id"] == calls[-1]["run_id"]]
                skipped = sorted(r["chunk_id"] for r in current if r["status"] == "skipped")
                completed = sum(r["status"] == "ok" for r in current) + len(skipped)
        processed += completed
        skipped_count += len(skipped)
        total += len(chunks)
        print(
            cid,
            f"{completed}/{len(chunks)}",
            timing_status(timings, cid),
            f"skipped={skipped}",
            info,
        )
    print(
        f"Processed {processed}/{total}, succeeded {processed - skipped_count}, skipped {skipped_count}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="results/licomemory-1835.yaml")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg["output"])
    folder = root / "extraction_queue"
    latest = folder / "current_run.json"
    if args.status:
        status(root, folder / "timings" / json.loads(latest.read_bytes())["run"])
        return
    os.umask(0o077)
    folder.mkdir(exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / name
        io.write(latest, {"run": name})
        uuid, free = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(GPU),
                    "--query-gpu=uuid,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            .strip()
            .split(",")
        )
        model = cfg["profiles"][cfg["memory"]["extraction"]]
        io.require(
            model.get("backend") != "cloud" and cfg["runtime"]["device_ids"] == "auto",
            "local extraction required",
        )
        io.require(int(free) > 22000, f"insufficient GPU {GPU} memory")
        os.environ.update(
            CUDA_VISIBLE_DEVICES=uuid,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="2",
            PYTHONDONTWRITEBYTECODE="1",
        )
        failed = []
        with timer(timings, "queue", gpu=GPU, uuid=uuid, pid=os.getpid()) as queue:
            tasks = {cid: shared_inputs(root, cid) for cid in CONVERSATIONS}
            queue["skipped"] = {}
            log(
                "GPU",
                GPU,
                uuid,
                "total chunks",
                sum(len(v[1]) for v in tasks.values()),
                "max attempts",
                EXTRACTION_MAX_ATTEMPTS,
            )
            gen = Generator(profile(cfg, cfg["memory"]["extraction"]), cfg, False, "extraction")
            for cid, (path, chunks, parents) in tasks.items():
                log("START", cid, len(chunks), "chunks")
                try:
                    with timer(timings, cid, gpu=GPU, expected=len(chunks)) as info:
                        job = SimpleNamespace(
                            stage="extract",
                            conversation=cid,
                            chunks=path,
                            allow_paid=False,
                            resume=True,
                            profile=None,
                        )
                        stage(job, cfg, root / cid / "facts", extraction_generator=gen)
                        info.update(results(root, cid, chunks, parents))
                        if info["skipped"]:
                            queue["skipped"][cid] = info["skipped"]
                    log("DONE", cid, info)
                except Exception:  # noqa: BLE001 - isolate failures by conversation, then exit nonzero
                    failed.append(cid)
                    log("ERROR", cid)
                    traceback.print_exc()
            queue["failed"] = failed
        status(root, timings)
        sys.exit(int(bool(failed)))


if __name__ == "__main__":
    main()
