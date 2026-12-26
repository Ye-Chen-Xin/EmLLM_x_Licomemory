"""Resumable ECNU QA and evaluation for the two EventLens graph layouts."""

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lico_events import common as io
from lico_events import ecnu, qa
from scripts import judge_queue, query_queue
from scripts.eventlens_graphs import GROUP, ROOTS, RUN
from scripts.eventlens_queue import V3, config, q, target
from scripts.eventlens_retrieve import BATCH
from scripts.summary_queue import log, timer

LLM_LIMIT = 3
KEY_FILE = Path.home() / "key.txt"
# Apply the existing ECNU queue ceilings to the two layouts combined.
LIMITS = {"qa": 8000, "judge": 600}


def validate_inputs(action):
    graphs = json.loads((RUN / "graphs.json").read_bytes())
    counts = {}
    for name, root in ROOTS.items():
        io.require(set(graphs[name]) == set(q.CONVERSATIONS), "missing graphs")
        for cid in q.CONVERSATIONS:
            dest = target(root, cid)
            gid = graphs[name][cid]
            io.require(gid == (dest / "graph/_SUCCESS").read_text(), "changed graph")
            questions = io.load(root / cid / "questions", "questions")
            gold = io.load(root / cid / "gold", "gold")
            io.require(
                gold["parents"]["questions"] == questions["id"]
                and [r["qid"] for r in questions["data"]] == [r["qid"] for r in gold["data"]],
                "incorrect reference set",
            )
            io.require(
                questions["id"] == (V3 / cid / "questions/_SUCCESS").read_text(),
                "different question sets",
            )
            counts[cid] = len(questions["data"])
            if action == "judge":
                answers = io.load(dest / "answers-ecnu-max", "answers")
                io.require(
                    answers["parents"] == {"graph": gid, "questions": questions["id"]}
                    and answers["config"]["profiles"]["answer"]["id"] == ecnu.MODEL
                    and len(answers["data"]) == counts[cid],
                    "missing or stale answers",
                )
    io.require(sum(counts.values()) == 1986, "unexpected LoCoMo size")
    return counts


def answer_one(source, gen):
    with io.span("question", qid=source["qid"]):
        response = gen(source["prompt"])
        io.require(response.strip(), "empty answer")
        return dict(source, response=response)


def answer_conversation(root, cid, gen, folder, pool, *, dest=None):
    """Use the shared question set even when a variant stores its own graph and retrieval."""
    if dest is None:
        dest = target(root, cid)
    prepared = dest / "retrieval-ecnu-max"
    if not (prepared / "_SUCCESS").exists():
        log("WAIT for offline retrieval", root, cid)
        start = time.monotonic()
        while not (prepared / "_SUCCESS").exists():
            io.require(time.monotonic() - start < 1800, "missing offline retrieval")
            time.sleep(3)
    retrieval = io.load(prepared, "retrieval")
    items = retrieval["data"]
    questions = io.load(root / cid / "questions", "questions")
    parents = {"graph": (dest / "graph/_SUCCESS").read_text(), "questions": questions["id"]}
    io.require(
        retrieval["parents"] == parents
        and retrieval["config"]["batch_size"] == BATCH
        and retrieval["config"]["profiles"]["query"] == gen.profile
        and all(
            all(row[k] == v for k, v in question.items())
            and row["prompt"].strip()
            and "response" not in row
            for row, question in zip(items, questions["data"], strict=True)
        ),
        "inconsistent retrieval input",
    )
    meta = dict(
        retrieval["config"],
        retrieval=retrieval["id"],
        profiles={"query": gen.profile, "answer": gen.profile},
        llm_concurrency=LLM_LIMIT,
        client=io.filehash(ecnu.__file__),
    )
    out = dest / "answers-ecnu-max"
    if (out / "_SUCCESS").exists():
        old = io.load(out, "answers")
        io.require(
            old["parents"] == parents
            and old["config"] == meta
            and [r["qid"] for r in old["data"]] == [r["qid"] for r in items],
            "wrong answers",
        )
        return {"done": len(items), "reused": True}
    out.mkdir(exist_ok=True)
    io.trace = out / "trace.jsonl"
    rows, failed = {}, []
    pending = {}
    try:
        pending = {pool.submit(answer_one, row, gen): i for i, row in enumerate(items)}
        for future in as_completed(pending):
            i = pending[future]
            try:
                row = future.result()
            except ecnu.ServiceError:
                raise
            except (RuntimeError, ValueError) as exc:
                failed.append(items[i]["qid"])
                log("FAILED", cid, items[i]["qid"], type(exc).__name__)
                if len(failed) >= 3 and not rows:
                    raise
            else:
                rows[i] = row
                io.write(
                    out / "rows" / retrieval["id"] / f"{i:04d}.json",
                    {"row": row, "checksum": io.sha([retrieval["id"], row])},
                )
            io.write(
                folder / "progress.json",
                {"done": len(rows), "total": len(items), "failed": failed, "updated": io.now()},
            )
            if len(rows) in (1, 2, 3) or len(rows) % 25 == 0:
                log("PROGRESS", root.parts[1], cid, len(rows), len(items), "errors", len(failed))
        if not failed:
            io.save(out, "answers", [rows[i] for i in range(len(items))], parents, meta)
        return {"done": len(rows), "failed": failed}
    finally:
        for job in pending:
            job.cancel()
        io.trace = None


def judge_metadata(cfg):
    from evaluation import llm_evaluator

    model = {
        "id": ecnu.MODEL,
        "base_url": ecnu.URL,
        "thinking": "disabled",
        "temperature": cfg["profiles"][cfg["qa"]["judge"]]["temperature"],
        "max_tokens": cfg["qa"]["judge_max_completion_tokens"],
    }
    return {
        "profiles": {"judge": model},
        "adversarial_reference": qa.ADVERSARIAL_REFERENCE,
        "code": io.sha(
            [io.filehash(p) for p in (qa.__file__, ecnu.__file__, judge_queue.__file__)]
        ),
        "upstream": io.filehash(llm_evaluator.__file__),
    }


def process(action, client, cfg, counts, timings):
    budget = ecnu.CreditBudget(RUN / action, LIMITS[action])
    if action == "qa":
        model = query_queue.profile(cfg)
        gen = ecnu.ChatECNU(RUN, client, model, "answer", budget)
    else:
        meta = judge_metadata(cfg)
        gen = ecnu.ChatECNU(RUN, client, meta["profiles"]["judge"], "judge", budget)
    report = {}
    failed = []
    scores = {name: [] for name in ROOTS}
    with ThreadPoolExecutor(LLM_LIMIT) as pool:
        for name, root in ROOTS.items():
            for cid, expected in counts.items():
                io.require(shutil.disk_usage(root).free > 3 * 1024**3, "low disk")
                folder = RUN / action / name / cid
                log("RUN", action, name, cid, expected)
                with timer(timings / name, cid) as rec:
                    for attempt in (1, 2):
                        if action == "qa":
                            result = answer_conversation(root, cid, gen, folder, pool)
                            errors = result.get("failed", [])
                        else:
                            rows, errors = judge_queue.conversation(
                                root, GROUP, cid, gen, meta, LLM_LIMIT, folder
                            )
                            result = {"done": len(rows), "failed": errors}
                        if not errors:
                            break
                        log("INCOMPLETE", name, cid, "pass", attempt, "failed", len(errors))
                    rec.update(result)
                    if errors or result["done"] != expected:
                        failed.append((name, cid))
                    if action == "judge":
                        scores[name].extend(
                            {k: r[k] for k in ("category", "correct", "f1", "recall")} for r in rows
                        )
                        if scores[name]:
                            report[name] = judge_queue.metrics(scores[name])
                            report[name]["complete"] = len(scores[name]) == 1986
                            io.write(RUN / "metrics.json", report)
                    log("DONE", action, name, cid, result)
    io.require(not failed, f"incomplete {action} conversations: {failed}")


def status():
    progress = RUN / "retrieval.json"
    if progress.exists():
        for name, report in json.loads(progress.read_bytes()).items():
            print("local retrieval", name, report)
    for action in ("build", "qa", "judge"):
        flag = RUN / f"{action}.exit"
        state = flag.read_text().strip() if flag.exists() else "waiting"
        print(action, state, end=" ")
        for name, root in ROOTS.items():
            n = 0
            for cid in q.CONVERSATIONS:
                d = target(root, cid)
                if action == "build":
                    n += (d / "graph/_SUCCESS").is_file()
                else:
                    kind = "answers-ecnu-max" if action == "qa" else "judge-ecnu-max"
                    if (d / kind / "_SUCCESS").is_file():
                        n += len(io.load(root / cid / "questions", "questions")["data"])
                    else:
                        p = RUN / action / name / cid / "progress.json"
                        if p.exists():
                            n += json.loads(p.read_bytes())["done"]
            print(f"{name}={n}/{'10' if action == 'build' else '1986'}", end=" ")
        print()
        credits = RUN / action / "credits.json"
        if credits.is_file():
            print(credits.read_text())
    if (RUN / "metrics.json").exists():
        for name, report in json.loads((RUN / "metrics.json").read_bytes()).items():
            print(name, "complete", report["complete"], report["all"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "qa", "judge"))
    action = parser.parse_args().action
    if action == "status":
        return status()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cfg = config(V3)
    sys.path.insert(0, str(Path(cfg["repos"]["lico"]).resolve()))
    counts = validate_inputs(action)
    timings = RUN / "timings" / io.run
    with timer(
        timings,
        action,
        pid=os.getpid(),
        model=ecnu.MODEL,
        llm_limit=LLM_LIMIT,
        credits=LIMITS[action],
    ) as info:
        log(
            "START", action, ecnu.MODEL, sum(counts.values()) * len(ROOTS), "concurrency", LLM_LIMIT
        )
        try:
            with ecnu.connect(KEY_FILE) as client:
                process(action, client, cfg, counts, timings)
        except ecnu.ServiceError as exc:
            log("PAUSED", str(exc))
            info["paused"] = str(exc)
            raise SystemExit(2) from None
        log("COMPLETE", action)


if __name__ == "__main__":
    main()
