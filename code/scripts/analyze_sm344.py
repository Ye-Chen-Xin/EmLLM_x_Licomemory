"""Compare SM stages and exact original-character cuts, excluding hard session edges."""

import math
from collections import Counter, defaultdict
from itertools import combinations

from scripts.report_locomo344 import ARMS, PROFILE, ROOT, UNITS, export, io, require
from scripts.sm_direction import classify


def main():
    require((ROOT / "SM.csv").is_file(), "run report_locomo344 first")
    bins = []
    stages, pairs, pooled = [], [], {}
    for unit in UNITS:
        for arm in ARMS:
            stats = {
                name: Counter() for name in ("initial", "refined", "final", "forced", "unforced")
            }
            coords = set()
            profile = defaultdict(Counter)
            for i in range(10):
                base = ROOT / unit / arm / f"c{i}"
                src = io.load(base / "source", "source")
                obj = io.load(base / "segment" / PROFILE / "SM", "segments")
                pos = 0
                for s, r in zip(src["data"]["sessions"], obj["data"], strict=True):
                    for idx, t in enumerate(r["tokens"]):
                        bucket = profile[(pos + idx) // 2048]
                        bucket["tokens"] += 1
                        if t["nll"] is not None:
                            bucket["nll"] += t["nll"]
                            bucket["valid"] += 1
                    for field in ("initial", "final_cuts", "forced_cuts"):
                        for idx in r[field]:
                            profile[(pos + idx) // 2048][field] += 1
                    pos += len(r["tokens"])
                    text = s["text"]
                    starts = {t["span"][0] for t in s["turns"]}
                    forced = {x["char"] for x in r["reasons"] if "max_block" in x["reasons"]}
                    final = set(r["bounds"][1:-1])
                    require(
                        forced <= final and len(forced) == len(r["forced_cuts"]),
                        "forced projection",
                    )
                    coords.update((i, s["sid"], p) for p in final)
                    for name, points in zip(
                        stats,
                        (
                            r["initial_chars"][1:-1],
                            r["refined_chars"][1:-1],
                            final,
                            forced,
                            final - forced,
                        ),
                        strict=True,
                    ):
                        for p in points:
                            _, word, apos, _, turn, aligned = classify(text, p, starts, set())
                            stats[name].update(
                                cuts=1, word=word, apostrophe=apos, turn=turn, aligned=aligned
                            )
            for k, z in sorted(profile.items()):
                bins.append(
                    {
                        "unit": unit,
                        "arm": arm,
                        "start": 2048 * k,
                        "tokens": z["tokens"],
                        "initial": z["initial"],
                        "peaks_per_k": round(z["initial"] * 1000 / z["tokens"], 3),
                        "cuts": z["final_cuts"],
                        "forced": z["forced_cuts"],
                        "diagnostic_ppl": round(math.exp(z["nll"] / z["valid"]), 3),
                    }
                )
            pooled[unit, arm] = coords
            for name, counts in stats.items():
                n = counts["cuts"]
                row = {"unit": unit, "arm": arm, "stage": name, "cuts": n}
                for k in ("aligned", "turn", "word", "apostrophe"):
                    row[k] = counts[k]
                    row[k + "_pct"] = round(100 * counts[k] / n, 4) if n else None
                stages.append(row)
    for (u, a), (v, b) in combinations(pooled, 2):
        if u != v and a != b:
            continue
        x, y = pooled[u, a], pooled[v, b]
        pairs.append(
            {
                "unit1": u,
                "arm1": a,
                "unit2": v,
                "arm2": b,
                "common": len(x & y),
                "only1": len(x - y),
                "only2": len(y - x),
                "jaccard_pct": round(100 * len(x & y) / len(x | y), 3),
            }
        )
    export("SM_position.csv", bins)
    export("SM_stages.csv", stages)
    export("SM_overlap.csv", pairs)


if __name__ == "__main__":
    main()
