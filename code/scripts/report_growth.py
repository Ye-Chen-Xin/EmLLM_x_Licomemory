"""Report cuts produced by each update, excluding session-end flushes."""

import csv
from pathlib import Path

from lico_events.common import load
from lico_events.source import replay


def report(unit, cid="c0"):
    root = Path("artifacts/v3.1.1") / (unit + "_C") / cid
    src = load(root / "source", "source")
    m = load(root / "segment/q25_7b_inst/SM", "segments")
    events = replay(src, m)["events"]
    updates = []
    for s, r in zip(src["data"]["sessions"], m["data"]):
        assert len(r["debug"]) == len(r["update_ends"])
        for j, (b, end) in enumerate(zip(r["debug"], r["update_ends"])):
            start = b["start"]
            selected = [start + t for t in b["refined"]]
            assert all(start <= t < end for t in selected)
            updates.append(
                {
                    "sid": s["sid"],
                    "update": j + 1,
                    "start": start,
                    "end": end,
                    "candidates": len(b["initial"]),
                    "cuts": len(selected),
                    "at_start": int(start in selected),
                    "selected": selected,
                }
            )
    with (root / "updates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=updates[0])
        writer.writeheader()
        writer.writerows(updates)
    print(
        unit,
        "events",
        len(events),
        "updates",
        len(updates),
        "zero/one/many",
        [sum(min(u["cuts"], 2) == n for u in updates) for n in range(3)],
        "at_start",
        sum(u["at_start"] for u in updates),
        "forced",
        sum("max_block" in p["reasons"] for r in m["data"] for p in r["reasons"]),
    )
    print("D1", [u["cuts"] for u in updates if u["sid"] == "D1"])


if __name__ == "__main__":
    for unit in ("message", "round"):
        report(unit)
