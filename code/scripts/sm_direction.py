"""Conditional rates for SM window selections. Run from code/."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from lico_events.common import load, require

GROUPS = ("b128_C", "b256_C", "b512_C", "round_C", "message_C")
DIRECTIONS = ("left", "same", "right")
FIELDS = (
    "sentence_inside",
    "word_inside",
    "contraction_split",
    "role_split",
    "message_start",
    "sentence_or_line_end",
)


def classify(text, pos, starts, roles):
    aligned = text[pos - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:pos]))
    alpha = text[pos - 1].isalpha() and text[pos].isalpha()
    contraction = any(
        0 < i < len(text) - 1
        and text[i] in "'’"
        and text[i - 1].isalpha()
        and text[i + 1].isalpha()
        for i in (pos - 1, pos)
    )
    return (not aligned, alpha, contraction, pos in roles, pos in starts, aligned)


def main():
    counts = defaultdict(Counter)
    for v in ("v3.3.3", "v3.3.5", "v3.3.6"):
        root = Path("artifacts") / v
        with (root / "metrics.csv").open() as f:
            expected = {r["group"]: r for r in csv.DictReader(f) if r["mode"] == "SM"}
        for group in GROUPS:
            checks = Counter()
            for i in range(10):
                d = root / group / f"c{i}"
                src = load(d / "source", "source")
                obj = load(d / "segment/llama3_8b_inst/SM", "segments")
                require(obj["parents"]["source"] == src["id"], "source")
                for s, r in zip(src["data"]["sessions"], obj["data"], strict=True):
                    require(s["sid"] == r["sid"] and r["text_hash"] == s["text_hash"], "text")
                    text = s["text"]
                    turns = {t["span"][0] for t in s["turns"]}
                    roles = {
                        p
                        for t in s["turns"]
                        for p in range(t["span"][0] + 1, t["content_span"][0] + 1)
                    }
                    tokens = r["tokens"]
                    actual = []
                    for block in r["debug"]:
                        for w in block["search"]:
                            delta = w["selected"] - w["initial"]
                            require(delta == w["displacement"], "wrong displacement")
                            direction = "left" if delta < 0 else "right" if delta > 0 else "same"
                            t = block["start"] + w["selected"]
                            actual.append(t)
                            pos = max(tokens[t]["offset"][0], tokens[t - 1]["offset"][1])
                            require(pos in r["bounds"][1:-1], "unexpected projection")
                            flags = dict(
                                zip(FIELDS, classify(text, pos, turns, roles), strict=True)
                            )
                            for g in (group, "all"):
                                c = counts[v, g, direction]
                                c["n"] += 1
                                c.update(flags)
                            checks["searches"] += 1
                    require(actual == r["refined"], "unmatched window")
                    checks["sessions"] += 1
                    for p in r["bounds"][1:-1]:
                        flags = classify(text, p, turns, roles)
                        checks["aligned"] += flags[-1]
                        checks["inside_word"] += flags[1]
                        checks["cuts"] += 1
            for k, val in checks.items():
                require(val == int(expected[group][k]), f"{v} {group} {k}")
            print(v, group, checks["searches"], flush=True)
    rows = []
    for v in ("v3.3.3", "v3.3.5", "v3.3.6"):
        for g in (*GROUPS, "all"):
            total = sum(counts[v, g, d]["n"] for d in DIRECTIONS)
            for direction in DIRECTIONS:
                c = counts[v, g, direction]
                n = c["n"]
                row = dict(
                    version=v,
                    group=g,
                    direction=direction,
                    n=n,
                    direction_pct=round(100 * n / total, 3),
                )
                for field in FIELDS:
                    row[field] = c[field]
                    row[field + "_pct"] = round(100 * c[field] / n, 3) if n else None
                rows.append(row)
    with Path("docs/sm_direction.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
