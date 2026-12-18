"""Validate hard boundaries, positions, available events and attention budgets."""

import csv
from lico_events.common import load, require
from lico_events.source import replay
from scripts.context_pilot import ROOT, ARMS, BASE


def report():
    src = load(BASE / "c0/source", "source")
    runs = {}
    summaries = []
    sessions = []
    for name, folder in [("reset", BASE), *((n, ROOT / n) for n in ARMS)]:
        obj = load(folder / "c0/segment/llama3_8b_inst/SM", "segments")
        events = replay(src, obj)["events"]
        rows = runs[name] = obj["data"]
        previous = 0
        hard = set()
        updates = ranked = 0
        for r in rows:
            require(
                r["debug"][0]["offset"] == 0 and r["tokens"][0]["nll"] is None,
                "unreset segmentation",
            )
            if name != "reset":
                require(
                    r["context_start"] == previous
                    and r["context_end"] == previous + r["token_count"],
                    "incorrect position",
                )
            hard.add(previous)
            count = 0
            if name == "recall":
                data = r["event_kv"]
                spans = data["spans"]
                for a, b in spans:
                    require(
                        128 <= a < b and b - a <= 512 and not any(a < h < b for h in hard),
                        "cross-session memory block",
                    )
                for d in data["updates"]:
                    require(previous <= d["start"] < d["stop"] <= r["context_end"], "bad query")
                    require(
                        len(d["selected"]) == len(r["layers"]) + 20
                        and d["evicted_until"] == d["stop"] - 4096,
                        "bad layer/time",
                    )
                    for ids in d["selected"]:
                        require(
                            ids == sorted(set(ids)) and ids and ids[-1] < d["available"],
                            "invalid selected blocks",
                        )
                        require(
                            spans[ids[-1]][1] <= d["evicted_until"] <= d["start"], "duplicate KV"
                        )
                        require(
                            sum(spans[i][1] - spans[i][0] for i in ids) <= data["n_mem"],
                            "memory budget",
                        )
                    count += 1
                    ranked += spans[d["available"] - 1][1] - 128 > data["n_mem"]
                updates += count
            sessions.append(
                dict(
                    arm=name,
                    sid=r["sid"],
                    start=previous,
                    tokens=r["token_count"],
                    events=len(r["bounds"]) - 1,
                    recall_updates=count,
                    extrapolated=r.get("rope_extrapolated", False),
                )
            )
            previous += r["token_count"]
        summaries.append(
            dict(
                arm=name,
                sessions=len(rows),
                tokens=previous,
                events=len(events),
                recall_updates=updates,
                ranked_updates=ranked,
            )
        )
    changes = 0
    for a, b in zip(runs["local"], runs["recall"], strict=True):
        require([t["id"] for t in a["tokens"]] == [t["id"] for t in b["tokens"]], "different text")
        if not b["event_kv"]["updates"]:
            require(a["tokens"] == b["tokens"], "early divergence")
        changes += a["bounds"] != b["bounds"]
    require(summaries[2]["ranked_updates"] > 0, "no ranked recall")
    for filename, items in [("summary", summaries), ("sessions", sessions)]:
        with (ROOT / (filename + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=items[0])
            w.writeheader()
            w.writerows(items)
    print("Sessions with changed boundaries versus local", changes)
    print((ROOT / "summary.csv").read_text())


if __name__ == "__main__":
    report()
