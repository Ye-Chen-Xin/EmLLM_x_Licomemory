"""LoCoMo ECNU-Max. Complete the V5 pairs in 345/445 and V6 Greedy pairs in 346/446."""

import argparse
import json
import os
from pathlib import Path

from lico_events import common as io
from scripts import event_window_queue as windows
from scripts import v6_window_retrieve as local
from scripts.summary_queue import log, paths

RUN = Path("results/locomo345-445-v5-346-446-v6")
JOBS = (
    ("345", "v5-w2"),
    ("445", "v5"),
    ("445", "v5-w2"),
    ("346", "v6-greedy"),
    ("346", "v6-greedy-w2"),
    ("446", "v6-greedy"),
    ("446", "v6-greedy-w2"),
)
CREDIT_CAP = 19000
KEY_FILE = Path.home() / "key_xzy.txt"
MODEL_DIRS = ("retrieval-ecnu-max", "answers-ecnu-max", "judge-ecnu-max")


def check_names():
    for version, group in JOBS:
        for cid in local.CONVERSATIONS:
            dest = paths(local.ROOTS[version], group, cid)[2]
            for kind in MODEL_DIRS:
                p = dest / kind
                io.require(
                    not p.is_symlink() and p.resolve().parent == dest.resolve(), "aliased output"
                )


def deepseek_inventory():
    # Include the DeepSeek baseline, as well as all completed DeepSeek variants.
    results = {}
    for group in windows.q.ALL_GROUPS:
        root = windows.q.BASE if group == "original" else windows.q.V3
        for cid in local.CONVERSATIONS:
            dest = paths(root, group, cid)[2]
            for task in ("answers", "judge"):
                folder = dest / f"{task}-deepseek-flash"
                if folder.exists():
                    entries = io.inventory(folder)
                    results[str(folder)] = {"files": len(entries), "sha256": io.sha(entries)}
    return results


def check_deepseek(*, initial=False):
    path = RUN / "deepseek-before.json"
    current = deepseek_inventory()
    io.require(current, "no DeepSeek results found")
    if initial and not path.exists():
        io.write(path, current)
    io.require(json.loads(path.read_bytes()) == current, "DeepSeek inventory changed")
    log(
        "VERIFIED DeepSeek",
        len(current),
        "folders",
        sum(x["files"] for x in current.values()),
        "files",
    )
    if not initial:
        io.write(RUN / "deepseek-after.json", current)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "retrieve", "evaluate", "audit", "status"))
    action = parser.parse_args().action
    if action == "snapshot":
        return check_deepseek(initial=True)
    if action == "audit":
        return check_deepseek()
    check_names()
    if action == "status":
        from scripts import v6_window_eval as remote

        return remote.status(run=RUN, jobs=JOBS, cap=CREDIT_CAP)
    io.require((RUN / "deepseek-before.json").is_file(), "missing DeepSeek inventory")
    if action == "retrieve":
        return local.main(run=RUN, jobs=JOBS)
    from scripts import v6_window_eval as remote

    remote.evaluate(
        run=RUN, jobs=JOBS, cap=CREDIT_CAP, key_file=KEY_FILE, extra_caches=(local.RUN,)
    )
    check_deepseek()


if __name__ == "__main__":
    main()
