"""Paired SM diagnostics on the saved LoCoMo 7B runs."""

import csv
import itertools
import re
from collections import Counter
from pathlib import Path
from statistics import median

from lico_events.common import load

ROOT = Path("artifacts/v3.1.0")


def searches(row):
    result = {}
    for b in row["debug"]:
        for d in b["search"]:
            a = b["start"]
            result[a + d["initial"]] = (
                a + d["selected"],
                tuple(a + t for t in d["subgraph"]),
                (a + d["first"], a + d["last"]),
            )
    return result


def analyze():
    totals = [Counter(), Counter()]
    lengths = [[], []]
    match = Counter()
    results = []
    for i in range(10):
        paths = [ROOT / f"b{n}_C" / f"c{i}" for n in (2048, 256)]
        source = load(paths[0] / "source", "source")
        runs = [load(p / "segment/q25_7b_inst/SM", "segments") for p in paths]
        assert all(r["parents"]["source"] == source["id"] for r in runs)
        conv = [Counter(), Counter()]
        for s, a, b in zip(
            source["data"]["sessions"], runs[0]["data"], runs[1]["data"], strict=True
        ):
            assert s["sid"] == a["sid"] == b["sid"]
            text = s["text"]
            n = a["token_count"]
            seams = range(256, n, 256)
            A, B = searches(a), searches(b)
            if not i and s["sid"] == "D1":
                print(
                    "D1",
                    n,
                    [
                        (
                            t,
                            A.get(t, (None,))[0],
                            B.get(t, (None,))[0],
                            round(a["tokens"][t]["nll"], 2),
                            round(a["tokens"][t]["threshold"], 2),
                            round(b["tokens"][t]["threshold"], 2),
                        )
                        for t in sorted(A.keys() | B.keys())
                    ],
                )
            match["maxlen"] = max(match["maxlen"], n)
            match["short_sessions"] += n <= 256
            match["short_sessions_changed"] += n <= 256 and a["bounds"] != b["bounds"]
            for x, y in zip(a["tokens"], b["tokens"], strict=True):
                assert (x["id"], x["offset"]) == (y["id"], y["offset"])
                if x["t"] < 16:
                    continue
                match["higher"] += y["threshold"] > x["threshold"]
                match["lower"] += y["threshold"] < x["threshold"]
                match["diff_threshold_only"] += (x["nll"] > y["threshold"]) != x["candidate"]
                match["residual"] += (x["nll"] > y["threshold"]) != y["candidate"]
                if x["candidate"] != y["candidate"]:
                    match["diff_initial"] += 1
                    match["still_diff"] += (x["nll"] > y["threshold"]) != x["candidate"]
            match["initial_common"] += len(set(a["initial"]) & set(b["initial"]))
            match["final_common"] += len(set(a["refined"]) & set(b["refined"]))
            for t in A.keys() & B.keys():
                match["paired"] += 1
                same = A[t][0] == B[t][0]
                match["same"] += same
                match["within2"] += abs(A[t][0] - B[t][0]) <= 2
                region = "near" if any(abs(t - j) <= 32 for j in seams) else "far"
                match[region] += 1
                match[region + "_changed"] += not same
                if A[t][1:] == B[t][1:]:
                    match["same_window"] += 1
                    match["same_window_changed"] += not same
                elif not same:
                    match["changed_graph" if A[t][1] != B[t][1] else "changed_range_only"] += 1
            for j, r in enumerate([a, b]):
                c = conv[j]
                c["possible_seams"] += len(seams)
                for block in r["debug"]:
                    for d in block["search"]:
                        pos = block["start"] + d["selected"]
                        if pos in seams:
                            x = r["tokens"][pos]["offset"][0]
                            c["seam_aligned"] += (
                                text[x - 1] == "\n" or text[:x].rstrip()[-1] in ".!?"
                            )
                            c["seam_shifted"] += d["initial"] != d["selected"]
                            c["seam_left_limit"] += (
                                d["selected"] == 0 and d["initial"] < 32 and block["offset"] > 8
                            )
                points = set(r["bounds"][1:-1])
                tokens = [0, *r["refined"], n]
                sizes = [v - u for u, v in itertools.pairwise(tokens)]
                assert len(sizes) == len(points) + 1 and max(sizes) <= 512
                lengths[j].extend(sizes)
                c["events"] += len(sizes)
                c["cuts"] += len(points)
                c["tiny"] += sum(z <= 16 for z in sizes)
                c["long"] += sum(z >= 64 for z in sizes)
                c["initial"] += len(r["initial"])
                c["turns"] += len(s["turns"])
                for turn in s["turns"]:
                    start, end = turn["content_span"]
                    count = sum(start < p < end for p in points)
                    c["broken"] += count > 0
                    c["multi"] += count >= 2
                    c["colon"] += turn["speaker_span"][1] in points
                c["apostrophe"] += sum(
                    m.start() in points for m in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", text)
                )
                c["aligned"] += sum(
                    bool(re.search(r"[.!?]\s*$", text[:p])) or text[p - 1] == "\n" for p in points
                )
                c["before_punct"] += sum(text[p] in ".,!?;:" for p in points)
                c["seam"] += sum(t % 256 == 0 for t in r["refined"])
                c["seam_pm1"] += sum(
                    any(abs(t - u) <= 1 for u in range(256, n, 256)) for t in r["refined"]
                )
        for j, c in enumerate(conv):
            totals[j].update(c)
            results.append({"cid": i, "block": [2048, 256][j], **c})
        print(
            i,
            [
                (
                    c["events"],
                    c["broken"],
                    c["multi"],
                    c["colon"],
                    c["apostrophe"],
                    round(c["aligned"] / c["cuts"] * 100, 1),
                )
                for c in conv
            ],
        )
    with (ROOT / "paired_2048_256.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    print(match)
    for c, l in zip(totals, lengths):
        print(c, "median", median(l), "mean", sum(l) / len(l), "p90", sorted(l)[int(len(l) * 0.9)])


if __name__ == "__main__":
    analyze()
