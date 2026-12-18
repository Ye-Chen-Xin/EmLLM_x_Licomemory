"""Match original-character cuts and pre-refinement candidates across the two runs."""

from collections import Counter

from scripts.locomo344 import ARMS, CONTIGUITY, CONTROL, PROFILE, ROOT, UNITS
from scripts.report_locomo344 import export, io, require


def main():
    require(CONTIGUITY and (ROOT / "SM.csv").is_file(), "requires validated v3.4.5 SM runs")
    results = []
    for unit in UNITS:
        for arm in ARMS:
            total = Counter()
            for i in range(10):
                path = f"{unit}/{arm}/c{i}/segment/{PROFILE}/SM"
                x, y = [io.load(root / path, "segments") for root in (CONTROL, ROOT)]
                require(x["parents"]["source"] == y["parents"]["source"], "source differs")
                for a, b in zip(x["data"], y["data"], strict=True):
                    require(
                        a["sid"] == b["sid"] and a["text_hash"] == b["text_hash"], "text differs"
                    )
                    old, new = [set(r["bounds"][1:-1]) for r in (a, b)]
                    total.update(
                        sessions=1,
                        identical=int(old == new),
                        common=len(old & new),
                        old_only=len(old - new),
                        new_only=len(new - old),
                    )
                    if a["context_end"] <= 4096 + 128 + 2867:
                        require(
                            a["initial"] == b["initial"] and old == new,
                            "change before retrieval differs",
                        )
                    for name, start, stop in (("before", 0, 8192), ("after", 8192, 10**8)):
                        pts = [
                            {
                                p
                                for p in row["final_cuts"]
                                if start <= row["context_start"] + p < stop
                            }
                            for row in (a, b)
                        ]
                        total[name + "_intersection"] += len(pts[0] & pts[1])
                        total[name + "_union"] += len(pts[0] | pts[1])
            results.append(
                {
                    "unit": unit,
                    "arm": arm,
                    **total,
                    "jaccard_pct": round(
                        100
                        * total["common"]
                        / (total["common"] + total["old_only"] + total["new_only"]),
                        3,
                    ),
                    **{
                        name + "_token_jaccard_pct": round(
                            100 * total[name + "_intersection"] / total[name + "_union"], 3
                        )
                        for name in ("before", "after")
                    },
                }
            )
    export("SM_vs344_positions.csv", results)
    for r in results:
        print(
            r["unit"],
            r["arm"],
            r["identical"],
            r["jaccard_pct"],
            r["before_token_jaccard_pct"],
            r["after_token_jaccard_pct"],
        )


if __name__ == "__main__":
    main()
