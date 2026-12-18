"""Analyze verified v3.2.1 and v3.2.2 results by original conversation, without inference."""

import csv
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

from lico_events.common import load, sha
from scripts.progress_v322 import GROUPS, MODES

OUT = Path("results/gamma_321_322")


def session(r, s, c, sizes):
    text = s["text"]
    points = set(r["bounds"][1:-1])
    lengths = []
    last = 0
    for t in r["refined"] + [r["token_count"]]:
        while t - last > 512:
            lengths.append(512)
            last += 512
            c["forced"] += 1
        lengths.append(t - last)
        last = t
    assert len(lengths) == len(points) + 1
    sizes.extend(lengths)
    c["events"] += len(lengths)
    c["cuts"] += len(points)
    c["short"] += sum(t <= 16 for t in lengths)
    c["long"] += sum(t >= 128 for t in lengths)
    c["unsplit_sessions"] += not points
    c["messages"] += len(s["turns"])
    c["turn_hits"] += sum(t["span"][0] in points for t in s["turns"])
    c["aligned"] += sum(
        text[p - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in points
    )
    for t in s["turns"]:
        start, end = t["content_span"]
        count = sum(start < p < end for p in points)
        c["broken_body"] += count > 0
        c["multi_split"] += count >= 2
        c["broken_role"] += any(t["span"][0] < p <= start for p in points)
        c["intact"] += not any(t["span"][0] < p < end for p in points)
    searches = {}
    for b in r["debug"]:
        offset = b["start"]
        c["updates"] += 1
        c["no_cut"] += not b["refined"]
        for d in b["search"]:
            i = d["initial"]
            p = d["selected"]
            c["searches"] += 1
            c["start_won"] += p == 0
            c["start_allowed"] += d["first"] == 0
            c["left_limit"] += p == 0 and i < 32 and b["offset"] > 8
            c["edge"] += p in (d["first"], d["last"] - 1)
            c["subgraph_sum"] += d["side"]
            if "modularity" in d and not d["invalid"]:
                j = p - d["first"]
                c["best_m"] += d["modularity"][j] == max(d["modularity"])
                c["best_c"] += d["conductance"][j] == min(d["conductance"])
                c["neither"] += d["modularity"][j] != max(d["modularity"]) and d["conductance"][
                    j
                ] != min(d["conductance"])
            searches[offset + i] = (offset + p, d["subgraph"], d["first"], d["last"])
    return searches


def group(g):
    stats = {(m, k): Counter() for m in MODES for k in [2, 3]}
    sizes = {k: [] for k in stats}
    details = []
    for i in range(10):
        cid = f"c{i}"
        roots = [Path("artifacts") / v / g / cid for v in ("v3.2.1", "v3.2.2")]
        source = load(roots[0] / "source")
        assert source["id"] == load(roots[1] / "source")["id"]
        conv = {(m, k): Counter() for m, k in stats}
        for s in source["data"]["sessions"]:
            rows = []
            for root in roots:
                (path,) = (root / "segment/q25_7b_inst/smc_sessions").glob(
                    "*/" + s["sid"] + "/row.json"
                )
                x = json.loads(path.read_bytes())
                assert x["checksum"] == sha(x["row"])
                rows.append(x["row"])
            for m in MODES:
                a, b = [session(r[m], s, conv[m, k], sizes[m, k]) for k, r in enumerate(rows, 2)]
                c = conv[m, 3]
                c["shared_candidates"] += len(a.keys() & b.keys())
                c["newly_searched"] += len(b.keys() - a.keys())
                for t in a.keys() & b.keys():
                    diff = a[t][0] != b[t][0]
                    c["moved"] += diff
                    c["changed_subgraph"] += diff and a[t][1] != b[t][1]
                    c["changed_range_only"] += diff and a[t][1] == b[t][1] and a[t][2:] != b[t][2:]
                    c["same_window_changed"] += diff and a[t][1:] == b[t][1:]
        for (m, k), c in conv.items():
            stats[m, k].update(c)
            details.append({"group": g, "mode": m, "gamma": k, "cid": cid, **c})
    summary = []
    for (m, k), c in stats.items():
        z = sorted(sizes[m, k])
        assert len(z) == c["events"] and sum(z) == 201378
        summary.append(
            {
                "group": g,
                "mode": m,
                "gamma": k,
                **c,
                "mean": round(sum(z) / len(z), 2),
                "median": median(z),
                "p90": z[int(0.9 * len(z))],
                "intact_pct": round(100 * c["intact"] / c["messages"], 2),
                "short_pct": round(100 * c["short"] / len(z), 2),
                "aligned_pct": round(100 * c["aligned"] / c["cuts"], 2),
            }
        )
    print(g, "verified", flush=True)
    return summary, details


def table(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), restval=0)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(group, GROUPS))
    table("summary.csv", [r for s, d in data for r in s])
    table("conversations.csv", [r for s, d in data for r in d])
