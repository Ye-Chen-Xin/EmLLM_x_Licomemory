"""Compare v3.3.6 (guard control) and the three experiments with guard 6."""

import csv
from pathlib import Path

from lico_events.common import require
from scripts.sweep_v337 import GROUPS, MODES, RIGHT


def read(folder, name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


def compare():
    records = []
    hashes = None
    for v in ("v3.3.6", *RIGHT):
        folder = Path("artifacts") / v
        if v in RIGHT:
            check = {
                (r["group"], r["cid"]): r["token_trace_sha"]
                for r in read(folder, "verification.csv")
            }
            require(
                len(check) == 50 and (hashes is None or check == hashes), "mismatched token traces"
            )
            hashes = check
        rows = {(r["group"], r["mode"]): r for r in read(folder, "metrics.csv")}
        for g in GROUPS:
            for m in MODES:
                r = rows[g, m]
                require(int(r["sessions"]) == 272 and int(r["tokens"]) == 186745, "missing inputs")
                out = dict(version=v, guard=6 if v in RIGHT else 0, right_radius=RIGHT.get(v, 32))
                out.update(r)
                if v in RIGHT:
                    require(
                        sum(int(r[k]) for k in ("left", "same", "right")) == int(r["searches"]),
                        "search counts",
                    )
                    require(int(r["max_right"]) <= RIGHT[v], "unexpected displacement")
                records.append(out)
    with Path("artifacts/v3.3.9/comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[-1])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    compare()
