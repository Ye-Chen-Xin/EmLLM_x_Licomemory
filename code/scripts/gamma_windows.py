"""Separate the effect of window eligibility from the ranking of message starts."""

from collections import Counter
from pathlib import Path

from lico_events.common import load
from scripts.analyze_gamma import OUT, table


def analyze(gamma):
    base = Path("artifacts") / ("v3.2.1" if gamma == 2 else "v3.2.2") / "message_C"
    groups = {"all": Counter(), "<32": Counter(), ">=32": Counter()}
    for i in range(10):
        for r in load(base / f"c{i}" / "segment/q25_7b_inst/SMC", "segments")["data"]:
            for b in r["debug"]:
                for d in b["search"]:
                    if d["first"] or d["invalid"]:
                        continue
                    a = d["conductance"]
                    for c in (groups["all"], groups["<32" if b["offset"] < 32 else ">=32"]):
                        c["eligible"] += 1
                        c["min_conductance"] += min(a) == a[0]
                        c["max_modularity"] += max(d["modularity"]) == d["modularity"][0]
                        c["min_conductance_and_selected"] += d["selected"] == 0 and min(a) == a[0]
                        c["selected"] += d["selected"] == 0
    return [
        {
            "gamma": gamma,
            "buffer_tokens": k,
            **c,
            "selection_pct": round(100 * c["selected"] / c["eligible"], 2),
        }
        for k, c in groups.items()
    ]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table("message_smc_windows.csv", analyze(2) + analyze(3))
