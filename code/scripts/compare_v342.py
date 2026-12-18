"""Pair native runs and verify the actual history available at each graph update."""

import csv
import json
from collections import Counter
import yaml
from lico_events.common import require
from scripts.sweep_v342 import paths, GROUPS, MODES, PROFILE


def index(root, file, key):
    with (root / file).open() as f:
        return {(r["group"], r[key]): r for r in csv.DictReader(f) if r["group"] in GROUPS}


def check(root, group, mode, rolling):
    c = Counter()
    for i in range(10):
        path = root / group / f"c{i}" / "segment" / PROFILE / mode / "manifest.json"
        for r in json.loads(path.read_bytes())["data"]:
            prev = None
            start = 0
            for b in r["debug"]:
                at = b["start"]
                distance = at - prev if prev is not None else 0
                expected = (
                    min(distance, 512) if rolling else (distance if distance <= at - start else 0)
                )
                require(b["offset"] == expected, f"bad offset in {path} {r['sid']}")
                if at:
                    c["updates"] += 1
                    c["buffered"] += expected > 0
                    c["cross_update"] += expected > at - start
                    c["capped"] += rolling and distance > 512
                    c["cross_with_points"] += expected > at - start and bool(b["initial"])
                if b["refined"]:
                    prev = at + b["refined"][-1]
                start = at
    return c


def compare(v):
    new, old = paths(v)
    checks = index(new, "verification.csv", "cid")
    control = index(old, "verification.csv", "cid")
    require(len(checks) == 20 and checks.keys() == control.keys(), "incomplete verification")
    for k, r in checks.items():
        require(r["token_trace_sha"] == control[k]["token_trace_sha"], "different initial trace")
    a, b = [index(folder, "metrics.csv", "mode") for folder in (old, new)]
    rows = []
    for g in GROUPS:
        x, y = [
            yaml.safe_load((folder / g / "server.yaml").read_text())["segment"]
            for folder in (old, new)
        ]
        require(y == dict(x, buffer_max_tokens=512), "confounded settings")
        for m in MODES:
            row = dict(baseline=old.name, version=new.name, group=g, mode=m)
            for label, metrics, root in [("old", a, old), ("new", b, new)]:
                for field in (
                    "events",
                    "aligned_pct",
                    "turn_pct",
                    "inside_word",
                    "role_splits",
                    "merged",
                ):
                    row[label + "_" + field] = metrics[g, m][field]
                if m != "S":
                    counts = check(root, g, m, label == "new")
                    for k in ("updates", "buffered", "cross_update", "cross_with_points", "capped"):
                        row[label + "_" + k] = counts[k]
            rows.append(row)
    with (new / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(new, "20 matched initial traces", flush=True)


if __name__ == "__main__":
    for v in ("2", "3"):
        compare(v)
