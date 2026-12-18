"""Directional refinement statistics for Llama v3.3.3–5, in original character coordinates."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from lico_events.common import load, require
from scripts.sm_offsets import char
from scripts.sweep_v333 import GROUPS, PROFILE

DIRECTIONS = ("left", "stay", "right")
END = re.compile(r"[.!?]\s*$")


def classify(text, p):
    left, right = text[p - 1], text[p]
    word = left.isalpha() and right.isalpha()
    apostrophe = (
        right in "'’" and left.isalpha() and p + 1 < len(text) and text[p + 1].isalpha()
    ) or (left in "'’" and p >= 2 and text[p - 2].isalpha() and right.isalpha())
    sentence = left != "\n" and not END.search(text[:p])
    return dict(sentence=sentence, word=word, word_incl_apostrophe=word or apostrophe)


def stats(version, mode):
    root = Path("artifacts") / version
    with (root / "metrics.csv").open() as f:
        expected = {r["group"]: int(r["searches"]) for r in csv.DictReader(f) if r["mode"] == mode}
    results = []
    for group in GROUPS:
        counts = defaultdict(Counter)
        for i in range(10):
            folder = root / group / f"c{i}"
            src = load(folder / "source", "source")
            obj = load(folder / "segment" / PROFILE / mode, "segments")
            require(obj["parents"]["source"] == src["id"], "input mismatch")
            for s, row in zip(src["data"]["sessions"], obj["data"], strict=True):
                require(
                    s["sid"] == row["sid"] and s["text_hash"] == row["text_hash"],
                    "session mismatch",
                )
                refined = []
                for block in row["debug"]:
                    for w in block["search"]:
                        d = w["selected"] - w["initial"]
                        require(d == w["displacement"], "displacement mismatch")
                        t = block["start"] + w["selected"]
                        refined.append(t)
                        p = char(row, t)
                        require(p in row["bounds"][1:-1], "missing boundary")
                        c = counts["left" if d < 0 else "right" if d > 0 else "stay"]
                        c.update(classify(s["text"], p))
                        c["n"] += 1
                        c["first_token"] += t == 1
                        c["word_first_token"] += (
                            t == 1 and s["text"][p - 1].isalpha() and s["text"][p].isalpha()
                        )
                        c["fallback"] += bool(w.get("fallback"))
                require(refined == row["refined"], "untracked refined cut")
        require(sum(c["n"] for c in counts.values()) == expected[group], "missing searches")
        results.extend((group, d, counts[d]) for d in DIRECTIONS)
    for d in DIRECTIONS:
        results.append(
            ("all", d, sum((c for g, k, c in results if g != "all" and k == d), Counter()))
        )
    for group, d, c in results:
        total = sum((v for g, k, v in results if g == group), Counter())
        out = dict(
            version=version,
            mode=mode,
            group=group,
            direction=d,
            n=c["n"],
            direction_pct=round(100 * c["n"] / total["n"], 3),
        )
        for key in ("sentence", "word", "word_incl_apostrophe"):
            out[key] = c[key]
            out[key + "_pct"] = round(100 * c[key] / c["n"], 3) if c["n"] else None
            out["share_of_" + key + "_pct"] = (
                round(100 * c[key] / total[key], 3) if total[key] else None
            )
        for key in ("first_token", "word_first_token", "fallback"):
            out[key] = c[key]
        yield out


def main():
    with Path("docs/direction_stats.csv").open("w") as f:
        writer = None
        for mode in ("SM", "SC", "SMC", "SMC_RATIO"):
            for v in (3, 4, 5):
                for row in stats(f"v3.3.{v}", mode):
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(mode, v, flush=True)


if __name__ == "__main__":
    main()
