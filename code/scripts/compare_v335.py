"""Compare guard and role ablations on the same source character coordinates."""

import csv
from pathlib import Path

from lico_events.common import require
from scripts.sweep_v333 import GROUPS, MODES


def compare():
    runs = {}
    for v in (3, 5, 6):
        with Path(f"artifacts/v3.3.{v}/metrics.csv").open() as f:
            runs[v] = {(r["group"], r["mode"]): r for r in csv.DictReader(f)}
    rows = []
    for old, new in [(3, 5), (5, 6)]:
        for group in GROUPS:
            for mode in MODES:
                a, b = [runs[v][group, mode] for v in (old, new)]
                require(a["sessions"] == b["sessions"] == "272", "incomplete")
                row = dict(baseline=f"v3.3.{old}", version=f"v3.3.{new}", group=group, mode=mode)
                for k in (
                    "events",
                    "initial",
                    "cuts",
                    "aligned_pct",
                    "turn_pct",
                    "inside_word_pct",
                    "apostrophe_pct",
                    "prefix_lt6",
                ):
                    left = float(a.get(k, 0))
                    right = float(b[k])
                    row["old_" + k] = left
                    row["new_" + k] = right
                    row["delta_" + k] = round(right - left, 2)
                rows.append(row)
    with Path("artifacts/v3.3.6/ablation.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    compare()
