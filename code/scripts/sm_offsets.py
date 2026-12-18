"""SM message_C offsets by original Surprise token, plus exact final character matches."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median
from math import ceil

from lico_events.common import load, require

VERSIONS = ("v3.3.1", "v3.3.2")


def extract(cid, version):
    obj = load(
        Path("artifacts") / version / "message_C" / cid / "segment/llama3_8b_inst/SM", "segments"
    )
    for row in obj["data"]:
        yield row


def searches(row):
    return {
        block["start"] + s["initial"]: (block["start"] + s["selected"], s)
        for block in row["debug"]
        for s in block["search"]
    }


def char(row, t):
    return max(row["tokens"][t]["offset"][0], row["tokens"][t - 1]["offset"][1])


def describe(values):
    absolute = sorted(map(abs, values))
    print(
        len(values),
        "left zero right",
        sum(x < 0 for x in values),
        values.count(0),
        sum(x > 0 for x in values),
        "signed mean",
        mean(values),
        "abs mean median p90 p95 max",
        mean(absolute),
        median(absolute),
        absolute[ceil(len(values) * 0.9) - 1],
        absolute[ceil(len(values) * 0.95) - 1],
        max(absolute),
    )
    print(
        "bins 0,1,2,3-4,5-8,9-16,17-32,>32",
        *[
            sum(l <= x <= r for x in absolute)
            for l, r in [(0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 10000)]
        ],
    )


def main():
    rows = []
    sessions = Counter()
    for i in range(10):
        cid = f"c{i}"
        for a, b in zip(*(extract(cid, v) for v in VERSIONS), strict=True):
            require(
                all(a[k] == b[k] for k in ("text_hash", "sid", "update_ends")), "session mismatch"
            )
            require(
                all(
                    (u["id"], u["offset"]) == (v["id"], v["offset"])
                    for u, v in zip(a["tokens"], b["tokens"], strict=True)
                ),
                "token mismatch",
            )
            x, y = searches(a), searches(b)
            f, g = [set(r["bounds"][1:-1]) for r in (a, b)]
            for r, d in [(a, x), (b, y)]:
                require([p for p, s in d.values()] == r["refined"], "trace mismatch")
            for k in ("initial", "bounds"):
                sessions[k + "_same"] += a[k] == b[k]
            sessions.update(total=1, shared=len(f & g), removed=len(f - g), added=len(g - f))
            for t in sorted(x.keys() | y.keys()):
                p, u = x.get(t, (None, None))
                q, v = y.get(t, (None, None))
                both = u is not None and v is not None
                rows.append(
                    dict(
                        cid=cid,
                        sid=a["sid"],
                        initial_token=t,
                        old_token=p,
                        new_token=q,
                        old_char=char(a, p) if u else None,
                        new_char=char(b, q) if v else None,
                        old_shift=p - t if u else None,
                        new_shift=q - t if v else None,
                        delta_token=q - p if both else None,
                        delta_char=char(b, q) - char(a, p) if both else None,
                        same_graph_range=all(u[k] == v[k] for k in ("first", "last", "subgraph"))
                        if both
                        else None,
                        old_candidate=t in a["initial"],
                        new_candidate=t in b["initial"],
                    )
                )
    print(sessions)
    with Path("docs/sm_offsets.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for key in ("old_shift", "new_shift", "delta_token", "delta_char"):
        print(key)
        values = [r[key] for r in rows if r[key] is not None]
        describe(values)
        if key.startswith("delta"):
            describe([x for x in values if x])
    print(
        "unmatched",
        Counter(
            (r["old_candidate"], r["new_candidate"], r["old_token"] is None)
            for r in rows
            if r["delta_token"] is None
        ),
    )
    moved = [r for r in rows if r["delta_token"]]
    print(
        "moved",
        Counter(r["delta_token"] for r in moved),
        Counter(r["same_graph_range"] for r in moved),
    )
    print("largest", max(moved, key=lambda r: abs(r["delta_token"])))
    print("same range", Counter(r["same_graph_range"] for r in rows))


if __name__ == "__main__":
    main()
