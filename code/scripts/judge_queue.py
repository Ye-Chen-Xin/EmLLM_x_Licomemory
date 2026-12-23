"""Judge the five completed LoCoMo runs with ChatECNU or DeepSeek Flash. No GPU or new answers."""

import argparse
import fcntl
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from threading import Event

import yaml

from lico_events import common as io
from lico_events import deepseek, ecnu, qa
from lico_events.__main__ import pinned_code
from scripts.extraction_queue import CONVERSATIONS
from scripts.summary_queue import GROUPS, log, paths, timer, timing_status

OUTPUT = "judge-ecnu-max"


def metrics(rows):
    def score(items):
        recalls = [r["recall"] for r in items if r["recall"] is not None]
        count = sum(r["correct"] for r in items)
        return {
            "total": len(items),
            "correct": count,
            "accuracy": count / len(items),
            "f1": mean(r["f1"] for r in items),
            "recall": mean(recalls) if recalls else None,
            "recall_n": len(recalls),
        }

    return {
        "all": score(rows),
        "categories": {
            str(c): score([r for r in rows if r["category"] == c])
            for c in sorted({r["category"] for r in rows})
        },
    }


def score_one(answer, gold, gen):
    with io.span("score_question", qid=answer["qid"]):
        (row,) = qa.judge([answer], [gold], gen)
        io.require(row["status"] == "ok" and type(row["correct"]) is bool, "invalid verdict")
        return row


def conversation(root, group, cid, gen, meta, workers, folder):
    source, _, target = paths(root, group, cid)
    model_id = meta.get("profiles", {}).get("judge", {}).get("id", ecnu.MODEL)
    io.require(model_id in (ecnu.MODEL, deepseek.MODEL), "unsupported judge model")
    answers = io.load(target / f"answers-{model_id}", "answers")
    if model_id == deepseek.MODEL:
        io.require(answers["config"]["profiles"]["answer"]["id"] == model_id, "wrong QA model")
    gold = io.load(source.parent / "gold", "gold")
    io.require(answers["parents"]["questions"] == gold["parents"]["questions"], "wrong gold")
    items, refs = answers["data"], gold["data"]
    io.require([r["qid"] for r in items] == [g["qid"] for g in refs], "QA mismatch")
    parents = {"answers": answers["id"], "gold": gold["id"]}
    out = target / (OUTPUT if model_id == ecnu.MODEL else f"judge-{model_id}")
    if (out / "_SUCCESS").is_file():
        saved = io.load(out, "judges")
        io.require(saved["parents"] == parents and saved["config"] == meta, "stale verdicts")
        io.require([r["qid"] for r in saved["data"]] == [g["qid"] for g in refs], "missing rows")
        return saved["data"], []
    out.mkdir(exist_ok=True)
    io.trace = out / "trace.jsonl"
    rows, failed = {}, []
    try:
        with ThreadPoolExecutor(workers) as pool:
            # Wait for the first ten real verdicts before releasing the rest of the queue.
            check = 10 if group == GROUPS[0] and cid == CONVERSATIONS[0] else 0
            for batch in (range(min(check, len(items))), range(check, len(items))):
                jobs = {pool.submit(score_one, items[i], refs[i], gen): i for i in batch}
                try:
                    for job in as_completed(jobs):
                        i = jobs[job]
                        try:
                            row = job.result()
                        except ecnu.ServiceError:
                            raise
                        except (ValueError, RuntimeError) as exc:
                            failed.append(items[i]["qid"])
                            log("ERROR", group, cid, items[i]["qid"], type(exc).__name__)
                            if i < check or (len(failed) >= 3 and not rows):
                                raise
                        else:
                            rows[i] = row
                            fields = (
                                "qid",
                                "question",
                                "response",
                                "reference",
                                "category",
                                "raw",
                                "correct",
                                "f1",
                                "recall",
                                "status",
                            )
                            io.write(out / "scores" / f"{i:04d}.json", {k: row[k] for k in fields})
                        progress = {
                            "group": group,
                            "cid": cid,
                            "done": len(rows),
                            "total": len(items),
                            "failed": failed,
                            "updated": io.now(),
                        }
                        io.write(folder / "progress.json", progress)
                        if len(rows) in (1, 10) or len(rows) % 50 == 0:
                            log(
                                "PROGRESS",
                                group,
                                cid,
                                f"{len(rows)}/{len(items)}",
                                "failed",
                                len(failed),
                            )
                finally:
                    for job in jobs:
                        job.cancel()
        ordered = [rows[i] for i in sorted(rows)]
        if not failed:
            io.require(len(ordered) == len(items), "incomplete conversation")
            io.save(out, "judges", ordered, parents, meta)
        return ordered, failed
    finally:
        io.trace = None


def run(cfg, root, folder, timings, args, queue):
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    from evaluation import llm_evaluator

    flash = args.provider == "deepseek"
    provider = deepseek if flash else ecnu
    if flash:
        from scripts.deepseek_query import root_for

    model = {
        "id": provider.MODEL,
        "base_url": provider.URL,
        "thinking": "disabled",
        "temperature": cfg["profiles"][cfg["qa"]["judge"]]["temperature"],
        "max_tokens": cfg["qa"]["judge_max_completion_tokens"],
    }
    meta = {
        "profiles": {"judge": model},
        "adversarial_reference": qa.ADVERSARIAL_REFERENCE,
        "code": io.sha([io.filehash(p) for p in (qa.__file__, provider.__file__, __file__)]),
        "upstream": io.filehash(llm_evaluator.__file__),
    }
    if not flash:
        meta["code"] = pinned_code({"judge": meta["code"]}, "pre_ecnu_judge")["judge"]
    report = {}
    failures = []
    log("START", model, "workers", args.workers)
    with provider.connect(args.key_file) as client:
        if flash:
            deepseek.check_balance(client)
            gen = deepseek.Flash(folder, client, model, "judge", Event())
        else:
            budget = ecnu.CreditBudget(folder, args.max_credits)
            gen = ecnu.ChatECNU(root, client, model, "judge", budget)
        for group in GROUPS:
            group_root = root_for(group) if flash else root
            scores = []
            with timer(timings, group) as info:
                for cid in CONVERSATIONS:
                    with timer(timings / group, cid) as record:
                        log("RUN", group, cid)
                        rows, failed = conversation(
                            group_root, group, cid, gen, meta, args.workers, timings
                        )
                        scores.extend(
                            {k: r[k] for k in ("category", "correct", "f1", "recall")} for r in rows
                        )
                        record.update(done=len(rows), failed=failed)
                        if failed:
                            failures.append((group, cid))
                        log("DONE", group, cid, len(rows), "failed", failed)
                        report[group] = metrics(scores) if scores else {}
                        report[group]["complete"] = cid == CONVERSATIONS[-1] and not any(
                            g == group for g, _ in failures
                        )
                        io.write(timings / "metrics.json", report)
                info.update(done=len(scores), failed=[c for g, c in failures if g == group])
    queue.update(failed=failures)
    log("END", "failed", failures)
    if failures:
        raise SystemExit(1)


def status(folder):
    state = json.loads((folder / "current_run.json").read_bytes())
    timings = folder / "timings" / state["run"]
    progress = (
        json.loads((timings / "progress.json").read_bytes())
        if (timings / "progress.json").exists()
        else {}
    )
    print("queue", timing_status(timings, "queue"), state)
    for group in GROUPS:
        count = 0
        for file in (timings / group).glob("c*.json"):
            entry = json.loads(file.read_bytes())
            count += entry.get(
                "done",
                progress.get("done", 0)
                if (group, file.stem) == (progress.get("group"), progress.get("cid"))
                else 0,
            )
        print(group, timing_status(timings, group), "scored", count)
    print("progress", progress)
    if (folder / "usage.json").exists():
        print("usage", (folder / "usage.json").read_text())
    if (folder / "credits.json").exists():
        print("credits", (folder / "credits.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("ecnu", "deepseek"), default="ecnu")
    parser.add_argument("--config")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--max-credits", type=float, default=600)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    flash = args.provider == "deepseek"
    if flash:
        from scripts.deepseek_query import ROOT

    if args.workers is None:
        args.workers = 64 if flash else 2
    if not 1 <= args.workers <= (2500 if flash else 3):
        parser.error("workers outside the provider concurrency limit")
    if not args.config:
        args.config = ROOT / "server.yaml" if flash else "results/licomemory-1835.yaml"
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(cfg["output"])
    if flash and root != ROOT:
        parser.error("expected the v3.4.6 LoCoMo run")
    folder = root / ("judge_queue_deepseek_flash" if flash else "judge_queue_ecnu")
    if args.status:
        return status(folder)
    if not args.key_file:
        parser.error("provide --key-file")
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    logging.disable(logging.CRITICAL)
    folder.mkdir(exist_ok=True)
    with (folder / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        timings = folder / "timings" / name
        details = {"pid": os.getpid(), "provider": args.provider, "workers": args.workers}
        if not flash:
            details["max_credits"] = args.max_credits
        with timer(timings, "queue", **details) as queue:
            io.write(folder / "current_run.json", {"run": name, **details})
            try:
                run(cfg, root, folder, timings, args, queue)
            except (ecnu.ServiceError, deepseek.Pause) as exc:
                log("PAUSED", str(exc))
                queue["paused"] = str(exc)
                raise SystemExit(2) from None


if __name__ == "__main__":
    main()
