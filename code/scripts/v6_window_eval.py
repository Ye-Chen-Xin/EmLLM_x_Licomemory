"""Run selected LoCoMo window evaluations under a shared ECNU budget."""

import argparse
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

from lico_events import common as io
from lico_events import ecnu
from scripts import eventlens_eval as evaluation
from scripts import judge_queue, query_queue
from scripts.summary_queue import log, paths, timer
from scripts.v6_window_retrieve import CONVERSATIONS, JOBS, ROOTS, RUN, setup, validate

CREDIT_CAP = 15400
WORKERS = evaluation.LLM_LIMIT
OLD_CACHES = (ROOTS["345"], evaluation.RUN)


class CachedECNU(ecnu.ChatECNU):
    """Check earlier runs read-only. Store new responses under this experiment only."""

    def __init__(self, root, client, profile, role, budget, *, extra_caches=()):
        super().__init__(root, client, profile, role, budget)
        self.old_caches = (*OLD_CACHES, *extra_caches)

    def __call__(self, prompt, validate=None):
        key = io.sha([self.role, self.profile, prompt])
        if self.role == "judge":
            io.require(callable(validate), "verdict validator required")
        for old in self.old_caches:
            saved = old / "responses" / key / "response.json"
            if saved.is_file():
                row = json.loads(saved.read_bytes())
                io.require(io.sha(row["raw"]) == row["sha"], "bad response cache")
                with io.span(self.role, cache_hit=True, model_id=ecnu.MODEL):
                    return validate(row["raw"]) if validate else row["raw"]
        return super().__call__(prompt, validate)


def process(client, cfg, counts, *, run=None, jobs=None, cap=CREDIT_CAP, extra_caches=()):
    run = RUN if run is None else run
    jobs = JOBS if jobs is None else jobs
    budget = ecnu.CreditBudget(run, cap)
    judge_meta = evaluation.judge_metadata(cfg)
    answer = CachedECNU(
        run, client, query_queue.profile(cfg), "answer", budget, extra_caches=extra_caches
    )
    judge = CachedECNU(
        run, client, judge_meta["profiles"]["judge"], "judge", budget, extra_caches=extra_caches
    )
    scores = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for version, group in jobs:
            root = ROOTS[version]
            name = f"{version}-{group}"
            metrics = []
            for stage in ("qa", "judge"):
                for cid, expected in counts.items():
                    io.require(shutil.disk_usage(root).free > 3 * 1024**3, "low disk")
                    dest = paths(root, group, cid)[2]
                    folder = run / stage / name / cid
                    log("RUN", name, stage, cid, expected)
                    with timer(run / "timings" / io.run / name / stage, cid) as rec:
                        for attempt in (1, 2):
                            if stage == "qa":
                                result = evaluation.answer_conversation(
                                    root, cid, answer, folder, pool, dest=dest
                                )
                            else:
                                rows, failed = judge_queue.conversation(
                                    root, group, cid, judge, judge_meta, WORKERS, folder
                                )
                                result = {"done": len(rows), "failed": failed}
                            if not result.get("failed"):
                                break
                            log("INCOMPLETE", name, stage, cid, attempt, len(result["failed"]))
                        rec.update(result)
                        io.require(
                            result["done"] == expected and not result.get("failed"),
                            f"incomplete {stage} {name} {cid}",
                        )
                        if stage == "judge":
                            metrics.extend(
                                {k: r[k] for k in ("category", "correct", "f1", "recall")}
                                for r in rows
                            )
                            scores[name] = judge_queue.metrics(metrics)
                            scores[name]["complete"] = len(metrics) == sum(counts.values())
                            io.write(run / "metrics.json", scores)
                        log("DONE", name, stage, cid, result["done"])
            log("SCORED", name, scores[name]["all"])


def status(*, run=RUN, jobs=JOBS, cap=CREDIT_CAP):
    def read(p):
        return json.loads(p.read_bytes()) if p.is_file() else {}

    for stage in ("retrieve", "evaluate"):
        flag = run / f"{stage}.exit"
        print(stage, flag.read_text().strip() if flag.exists() else "waiting")
    counts = validate(jobs)
    metrics = read(run / "metrics.json")
    for version, group in jobs:
        name = f"{version}-{group}"
        totals = {}
        for stage, kind in (("retrieve", "retrieval"), ("qa", "answers"), ("judge", "judge")):
            n = 0
            for cid in CONVERSATIONS:
                dest = paths(ROOTS[version], group, cid)[2]
                if (dest / (kind + "-ecnu-max") / "_SUCCESS").exists():
                    n += counts[cid]
                else:
                    n += read(run / stage / name / cid / "progress.json").get("done", 0)
            totals[stage] = n
        print(name, totals, metrics.get(name, {}).get("all", {}))
    print("budget", read(run / "credits.json"))
    print("total cap", cap, "extension", read(run / "extension.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("evaluate", "status"), default="evaluate")
    args = parser.parse_args()
    if args.action == "status":
        return status()
    evaluate(run=RUN, jobs=JOBS, cap=CREDIT_CAP, key_file=evaluation.KEY_FILE)


def evaluate(*, run, jobs, cap, key_file, extra_caches=()):
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    cfg = setup()
    counts = validate(jobs)
    io.require(
        ecnu.URL == "https://chat.ecnu.edu.cn/open/api/v1" and ecnu.MODEL == "ecnu-max",
        "unexpected ECNU service",
    )
    log(
        "START",
        jobs,
        "total",
        len(jobs) * sum(counts.values()),
        "workers",
        WORKERS,
        "budget",
        cap,
    )
    try:
        with ecnu.connect(key_file) as client:
            process(client, cfg, counts, run=run, jobs=jobs, cap=cap, extra_caches=extra_caches)
    except ecnu.ServiceError as exc:
        log("PAUSED", str(exc))
        raise SystemExit(2) from None
    log("COMPLETE", len(jobs), "groups")


if __name__ == "__main__":
    main()
