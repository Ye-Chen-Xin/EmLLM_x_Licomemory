"""Matched reporting against Qwen 2.5 7B v3.2.2, including the ratio supplement."""

import csv
from scripts.sweep_v331 import OLD, ROOT, GROUPS, MODES
from scripts.report_v331 import write


def read_metrics(*files):
    rows = {}
    for path in files:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                rows[row["group"], row["mode"]] = row
    return rows


def main():
    old = read_metrics(OLD / "metrics.csv", OLD / "smc_ratio_metrics.csv")
    new = read_metrics(ROOT / "metrics.csv")
    rows = []
    for group in GROUPS:
        for mode in MODES:
            q, l = old[group, mode], new[group, mode]
            assert q["sessions"] == l["sessions"] == "272"
            row = {"group": group, "mode": mode}
            for k in ("events", "cuts", "aligned_pct", "turn_pct"):
                row["qwen_" + k] = q[k]
                row["llama_" + k] = l[k]
                row["delta_" + k] = round(float(l[k]) - float(q[k]), 2)
            rows.append(row)
    write("comparison_qwen.csv", rows)


if __name__ == "__main__":
    main()
