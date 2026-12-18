"""Verify paired gamma and alpha runs with the same raw texts and NLL."""

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import median

from lico_events.common import load, require, sha
from lico_events.source import replay
from scripts.analyze_gamma import session
from scripts.sweep_v323 import GAMMAS, GROUPS, MODES, OLD, ROOT


def write(name, rows):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def verify(job):
    g, cid = job
    source = load(OLD / g / cid / "source", "source")
    src = source["data"]["sessions"]
    proof = json.loads((ROOT / "input/verification.json").read_text())
    require(sha(source["data"]) == proof["source_hashes"][cid], "source mismatch")
    name = "segment/q25_7b_inst"
    stats = {}
    points = {}
    checks = []
    ref = {}
    for tag, base in (("old", OLD), ("g20", ROOT / "g20"), ("g25", ROOT / "g25")):
        path = base / g / cid / name
        require(load(path.parent.parent / "source")["id"] == source["id"], "wrong source")
        if tag != "old":
            trace = Counter()
            for line in (path / "trace.jsonl").open():
                x = json.loads(line)
                require(x["status"] == "ok" and not x.get("cache_hit"), "failed or cached")
                trace[x["operation"]] += 1
                if x["operation"] == "forward":
                    trace["tokens"] += x["unique_tokens"]
            require(trace["session"] == len(src), "sessions")
            checks.append(
                {
                    "tag": tag,
                    "group": g,
                    "cid": cid,
                    "sessions": trace["session"],
                    "forward_calls": trace["forward"],
                    "tokens": trace["tokens"],
                    "cache_hits": 0,
                    "peak_side_changes": 0,
                }
            )
        signature = None
        for mode in MODES:
            m = load(path / mode, "segments")
            cfg = m["config"]["segment"]
            rows = m["data"]
            key = tag, mode
            if tag == "old":
                ref[mode] = m
            else:
                expected = ref[mode]["config"]
                old_cfg = expected["segment"]
                require(
                    m["config"]["profiles"] == expected["profiles"]
                    and cfg["smc"] == {"alpha": 0.85, "epsilon": 1e-8}
                    and cfg["surprisal_threshold_gamma"] == GAMMAS[tag],
                    "settings",
                )
                for k in old_cfg:
                    if k not in ("smc", "mode_overrides", "surprisal_threshold_gamma"):
                        require(cfg[k] == old_cfg[k], k)
                require(sum(r["token_count"] for r in rows) == trace["tokens"], "trace length")
                if tag == "g20" and mode != "SMC":
                    # peak_side is the largest graph across ALL modes, including SMC.
                    for x, y in zip(rows, ref[mode]["data"], strict=True):
                        require(
                            dict(x, peak_side=y["peak_side"]) == y,
                            f"different reference {mode} {cid} {g} {x['sid']}",
                        )
                        if mode == "S" and x["peak_side"] != y["peak_side"]:
                            checks[-1]["peak_side_changes"] += 1
            stats[key] = (Counter(), [])
            c, sizes = stats[key]
            points[key] = set()
            n = len(replay(source, m)["events"])
            sig = [(r["tokens"], r["initial"]) for r in rows]
            if signature is None:
                signature = sig
            require(signature == sig, "different Surprise")
            for s, r, old in zip(src, rows, ref[mode]["data"], strict=True):
                require(r["sid"] == s["sid"], "session")
                if tag != "old" and mode == "S":
                    for a, b in zip(r["tokens"], old["tokens"], strict=True):
                        require(
                            (a["id"], a["nll"], a["offset"]) == (b["id"], b["nll"], b["offset"]),
                            "different forward",
                        )
                    require(set(r["initial"]) <= set(old["initial"]), "threshold")
                session(r, s, c, sizes)
                c["token_count"] += r["token_count"]
                c["initial"] += len(r["initial"])
                c["sessions"] += 1
                c["nll"] += r["nll_sum"]
                c["valid"] += r["valid_nll_count"]
                text = s["text"]
                p = set(r["bounds"][1:-1])
                points[key].update((cid, r["sid"], x) for x in p)
                c["colon"] += sum(t["speaker_span"][1] in p for t in s["turns"])
                c["punct"] += sum(text[x] in ".,!?;:" for x in p)
                c["inside_word"] += sum(text[x - 1].isalpha() and text[x].isalpha() for x in p)
                c["apostrophe"] += sum(
                    z.start() in p for z in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", text)
                )
                for b in r["debug"]:
                    for d in b["search"]:
                        c["fallback"] += bool(d.get("fallback"))
                        c["invalid"] += len(d.get("invalid", []))
            require(n == c["events"], "replay count")
    return g, cid, stats, points, checks


def main(wait):
    todo = {(g, f"c{i}") for g in GROUPS for i in range(10)}
    stats = defaultdict(Counter)
    sizes = defaultdict(list)
    points = defaultdict(set)
    checks = []
    per_conv = []
    with ProcessPoolExecutor(4) as pool:
        while todo:
            ready = sorted(
                (g, cid)
                for g, cid in todo
                if all(
                    (ROOT / t / g / cid / "segment/q25_7b_inst/SMC/_SUCCESS").exists()
                    for t in GAMMAS
                )
            )
            if not ready:
                require(wait and not (ROOT / "exit_status").exists(), f"missing outputs {todo}")
                time.sleep(4)
                continue
            for g, cid, items, sets, logs in pool.map(verify, ready):
                for (tag, mode), (c, lens) in items.items():
                    key = g, tag, mode
                    stats[key].update(c)
                    sizes[key].extend(lens)
                    points[key].update(sets[tag, mode])
                    if mode == "SMC":
                        sm = sets[tag, "SM"]
                        p = sets[tag, mode]
                        per_conv.append(
                            {
                                "group": g,
                                "cid": cid,
                                "tag": tag,
                                "events": c["events"],
                                "aligned_pct": 100 * c["aligned"] / c["cuts"],
                                "intact_pct": 100 * c["intact"] / c["messages"],
                                "sm_jaccard": len(sm & p) / len(sm | p),
                            }
                        )
                checks.extend(logs)
                todo.remove((g, cid))
                write("verification.csv", checks)
                print(g, cid, len(checks), flush=True)
    rows = []
    for g in GROUPS:
        for tag in ["old", "g20", "g25"]:
            for m in MODES:
                key = g, tag, m
                c = stats[key]
                z = sorted(sizes[key])
                require(
                    c["sessions"] == 272 and c["token_count"] == 201378 and c["messages"] == 5882,
                    "coverage",
                )
                row = {
                    "group": g,
                    "tag": tag,
                    "mode": m,
                    "gamma": GAMMAS.get(tag, 2.0),
                    "alpha": (0.5 if tag == "old" else 0.85) if m == "SMC" else "",
                    "events": c["events"],
                    "cuts": c["cuts"],
                    "initial": c["initial"],
                    "mean": round(sum(z) / len(z), 2),
                    "median": median(z),
                    "p90": z[int(0.9 * len(z))],
                    "ppl": round(math.exp(c["nll"] / c["valid"]), 5),
                }
                for k in (
                    "aligned",
                    "turn_hits",
                    "colon",
                    "punct",
                    "inside_word",
                    "apostrophe",
                    "intact",
                    "broken_role",
                    "short",
                    "long",
                ):
                    total = (
                        c["messages"]
                        if k in ("intact", "broken_role")
                        else c["events"]
                        if k in ("short", "long")
                        else c["cuts"]
                    )
                    row[k] = c[k]
                    row[k + "_pct"] = round(100 * c[k] / total, 2)
                for k in (
                    "searches",
                    "invalid",
                    "fallback",
                    "best_m",
                    "best_c",
                    "neither",
                    "forced",
                ):
                    row[k] = c[k]
                for target in ["SM", "SC"]:
                    a, b = points[key], points[g, tag, target]
                    row[target + "_jaccard"] = round(len(a & b) / len(a | b), 6)
                rows.append(row)
    write("metrics.csv", rows)
    write("smc_comparison.csv", [r for r in rows if r["mode"] == "SMC"])
    write("conversations.csv", per_conv)
    pairs = []
    for a, b in combinations(sorted(points), 2):
        if a[0] == b[0] and (a[1] == b[1] or a[2] == b[2]):
            x, y = points[a], points[b]
            pairs.append(
                {
                    "group": a[0],
                    "tag1": a[1],
                    "mode1": a[2],
                    "tag2": b[1],
                    "mode2": b[2],
                    "shared": len(x & y),
                    "jaccard": len(x & y) / len(x | y),
                }
            )
    write("pairs.csv", pairs)


if __name__ == "__main__":
    main("--wait" in sys.argv)
