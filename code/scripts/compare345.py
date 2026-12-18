"""Paired comparisons at identical source positions, using v3.4.4 as control."""

import csv

from scripts.report_locomo344 import CONTIGUITY, CONTROL, ROOT, export, require


def rows(root):
    with (root / "summary.csv").open() as f:
        return {(r["unit"], r["arm"], r["mode"]): r for r in csv.DictReader(f)}


def main():
    require(CONTIGUITY, "set LOCOMO345=1")
    baseline = rows(CONTROL)
    result = []
    for key, r in rows(ROOT).items():
        old = baseline[key]
        require(
            old["sessions"] == r["sessions"] == "272" and old["tokens"] == r["tokens"], "coverage"
        )
        out = {
            k: r[k]
            for k in (
                "unit",
                "arm",
                "mode",
                "mean_sim_tokens",
                "mean_adj_tokens",
                "with_adj_pct",
                "carried",
            )
        }
        for k in (
            "events",
            "aligned_pct",
            "turn_pct",
            "inside_word_pct",
            "forced",
            "ppl",
            "late_ppl",
        ):
            out[k + "_344"] = old[k]
            out[k + "_345"] = r[k]
            out[k + "_delta"] = round(float(r[k]) - float(old[k]), 4)
        result.append(out)
    require(len(result) == 20, "missing groups")
    export("vs344.csv", result)


if __name__ == "__main__":
    main()
