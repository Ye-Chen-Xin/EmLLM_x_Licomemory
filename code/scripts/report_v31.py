"""Validate saved manifests and compare boundaries in original character coordinates."""

import csv
import math
import re
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from lico_events.common import load, sha
from lico_events.source import replay

BASE = Path("artifacts/v3.1.0")


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def report(count=10, wait=False, supplement=False):
    status = BASE / "supplement128" if supplement else BASE
    stats = defaultdict(Counter)
    cuts = defaultdict(set)
    initial = defaultdict(set)
    for i in range(count):
        cid = f"c{i}"
        source_id = None
        for block in (2048, 512, 256, 128) if supplement else (2048, 512, 256):
            signature = None
            for plan in "ABC":
                label = f"b{block}_{plan}"
                root = BASE / label / cid
                while (
                    wait
                    and not (root / "source/_SUCCESS").exists()
                    and not (status / "exit_status").exists()
                ):
                    time.sleep(3)
                src = load(root / "source", "source")
                source_id = source_id or src["id"]
                assert source_id == src["id"]
                for mode in ("SM", "SC", "S"):
                    key = mode, label
                    path = root / "segment/q25_7b_inst" / mode
                    while (
                        wait
                        and not (path / "_SUCCESS").exists()
                        and not (status / "exit_status").exists()
                    ):
                        time.sleep(3)
                    m = load(path, "segments")
                    cfg = m["config"]["segment"]
                    assert (
                        cfg["search_radius"],
                        cfg["surprisal_threshold_gamma"],
                        cfg["exc_block_size"],
                        cfg["graph_precision"],
                    ) == (32, 2, block, plan)
                    digest = sha([(r["tokens"], r["initial"]) for r in m["data"]])
                    signature = signature or digest
                    assert signature == digest
                    c = stats[key]
                    c["events"] += len(replay(src, m)["events"])
                    for s, r in zip(src["data"]["sessions"], m["data"]):
                        text = s["text"]
                        points = set(r["bounds"][1:-1])
                        cuts[key].update((cid, s["sid"], p) for p in points)
                        initial[key].update((cid, s["sid"], p) for p in r["initial"])
                        c["sessions"] += 1
                        c["tokens"] += r["token_count"]
                        c["nll"] += r["nll_sum"]
                        c["valid"] += r["valid_nll_count"]
                        c["punct"] += sum(text[p] in ".,!?;:" for p in points)
                        c["aligned"] += sum(
                            bool(re.search(r"[.!?]\s*$", text[:p])) or text[p - 1] == "\n"
                            for p in points
                        )
                        c["role"] += sum(
                            any(t["span"][0] < p <= t["content_span"][0] for t in s["turns"])
                            for p in points
                        )
                        c["apostrophe"] += sum(
                            m.start() in points
                            for m in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", text)
                        )
                        for b in r["debug"]:
                            for d in b["search"]:
                                c["search"] += 1
                                c["ties"] += len(d["ties"]) > 1
                                c["negative"] += d["best_score"] < 0
                                c["edge"] += d["selected"] in (d["first"], d["last"] - 1)
                                c["full"] += d["last"] - d["first"] == 65
                                t = d["initial"]
                                c["left_clipped"] += d["first"] > t - 32
                                c["right_clipped"] += d["last"] <= t + 32
                                c["graph_limited"] += (
                                    d["last"] <= t + 32 and d["last"] == d["subgraph"][1]
                                )
                                c["next_limited"] += (
                                    d["last"] <= t + 32 and d["last"] < d["subgraph"][1]
                                )
                                c["wide"] += abs(d["displacement"]) > 16
                                assert abs(d["displacement"]) <= 32
        print(cid, "verified", flush=True)
    rows = []
    for key in sorted(stats):
        c = stats[key]
        n = len(cuts[key])
        assert n + c["sessions"] == c["events"]
        row = {
            "mode": key[0],
            "group": key[1],
            "sessions": c["sessions"],
            "tokens": c["tokens"],
            "ppl": round(math.exp(c["nll"] / c["valid"]), 5),
            "initial": len(initial[key]),
            "events": c["events"],
            "cuts": n,
            "searches": c["search"],
        }
        for metric in (
            "aligned",
            "punct",
            "role",
            "apostrophe",
            "ties",
            "negative",
            "edge",
            "full",
            "wide",
            "left_clipped",
            "right_clipped",
            "graph_limited",
            "next_limited",
        ):
            total = n if metric in ("aligned", "punct", "role", "apostrophe") else c["search"]
            row[metric] = c[metric]
            row[metric + "_pct"] = round(100 * c[metric] / total, 2) if total else ""
        rows.append(row)
    pairs = []
    for a, b in combinations(sorted(stats), 2):
        if a[0] == b[0]:
            pairs.append(
                {
                    "mode": a[0],
                    "group1": a[1],
                    "group2": b[1],
                    "initial_jaccard": len(initial[a] & initial[b]) / len(initial[a] | initial[b]),
                    "jaccard": len(cuts[a] & cuts[b]) / len(cuts[a] | cuts[b]),
                }
            )
    out = BASE if count == 10 else BASE / f"first_{count}"
    if supplement:
        out = out / "supplement128"
    out.mkdir(exist_ok=True)
    write_table(out / "metrics.csv", rows)
    write_table(out / "pairs.csv", pairs)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--128"]:
        report(supplement=True)
        sys.exit(0)
    if len(sys.argv) > 2:
        BASE = Path(sys.argv[2])
    report(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
