"""Check paired inputs, unmodified scores and boundaries across gamma 2 and 3."""

import csv
import json
import sys
import time
from collections import Counter, defaultdict

from lico_events.common import load, require, sha
from scripts.progress_v322 import GROUPS, MODES, ROOT
from scripts.report_v322 import write

OLD = ROOT.parent / "v3.2.1"


def compare(g, cid, counts):
    paths = [base / g / cid / "segment/q25_7b_inst" for base in [OLD, ROOT]]
    for mode in MODES:
        a, b = [load(p / mode, "segments") for p in paths]
        cfg = dict(a["config"]["segment"], surprisal_threshold_gamma=3.0)
        require(
            cfg == b["config"]["segment"]
            and a["parents"] == b["parents"]
            and a["config"]["profiles"] == b["config"]["profiles"],
            "unpaired inputs",
        )
        c = counts[g, mode]
        for x, y in zip(a["data"], b["data"], strict=True):
            require(x["sid"] == y["sid"] and x["text_hash"] == y["text_hash"], "different session")
            if mode == "S":
                for u, v in zip(x["tokens"], y["tokens"], strict=True):
                    require(u["id"] == v["id"] and u["offset"] == v["offset"], "different tokens")
                    c["changed_nll"] += u["nll"] != v["nll"]
                require(
                    set(y["initial"]) <= set(x["initial"]), "new surprise above higher threshold"
                )
            first, second = [set(r["bounds"][1:-1]) for r in (x, y)]
            c["shared"] += len(first & second)
            c["removed"] += len(first - second)
            c["new"] += len(second - first)
            c["union"] += len(first | second)
    cached = list(paths[1].glob("smc_sessions/*/*/row.json"))
    require(len(cached) == len(b["data"]), "incomplete checkpoints")
    for path in cached:
        with path.open("rb") as stream:
            row = json.load(stream)
        require(sha(row["row"]) == row["checksum"], "checkpoint checksum")


def report(wait):
    counts = defaultdict(Counter)
    todo = [(g, f"c{i}") for i in range(10) for g in GROUPS]
    while todo:
        for group, cid in todo.copy():
            path = ROOT / group / cid / "segment/q25_7b_inst"
            if not (path / "SMC/_SUCCESS").exists():
                continue
            compare(group, cid, counts)
            todo.remove((group, cid))
            print(group, cid, 70 - len(todo), flush=True)
        if todo:
            require(wait and not (ROOT / "exit_status").exists(), "missing result")
            time.sleep(4)
    while wait and not (ROOT / "metrics.csv").exists():
        time.sleep(2)

    def read(root):
        with (root / "metrics.csv").open() as f:
            return {(r["group"], r["mode"]): r for r in csv.DictReader(f)}

    old, new = read(OLD), read(ROOT)
    rows = []
    for g in GROUPS:
        for mode in MODES:
            a, b, c = old[g, mode], new[g, mode], counts[g, mode]
            row = {
                "group": g,
                "mode": mode,
                "changed_nll": counts[g, "S"]["changed_nll"],
                "shared_cuts": c["shared"],
                "removed_cuts": c["removed"],
                "new_cuts": c["new"],
                "boundary_jaccard": round(c["shared"] / c["union"], 5),
            }
            for metric in [
                "events",
                "initial",
                "aligned_pct",
                "turn_pct",
                "punct_pct",
                "colon_pct",
                "apostrophe_pct",
                "inside_word_pct",
            ]:
                row[metric + "_g2"] = a[metric]
                row[metric + "_g3"] = b[metric]
                row[metric + "_delta"] = round(float(b[metric]) - float(a[metric]), 2)
            rows.append(row)
    write("gamma_comparison.csv", rows)


if __name__ == "__main__":
    report("--wait" in sys.argv)
