"""Verify fresh forwards and compare final character boundaries with SC."""

import csv
import json
import math
import re
import time
from collections import Counter

from lico_events.common import load, require
from lico_events.source import replay
from scripts.sweep_ratio import BASE, GROUPS, LOG, ROOTS


def verify(path, gamma):
    obj = load(path / "SMC_RATIO", "segments")
    sc = load(path / "SC", "segments")
    src = load(path.parents[1] / "source", "source")
    cfg = obj["config"]["segment"]
    for key in (
        "graph_precision",
        "search_radius",
        "min_block_size",
        "max_block_size",
        "update_unit",
        "exc_block_size",
        "surprisal_threshold_gamma",
        "n_local",
        "layer_policy",
        "first_event_min_tokens",
        "buffer",
        "search_policy",
    ):
        require(cfg.get(key) == sc["config"]["segment"].get(key), f"changed {key} {path}")
    require(
        cfg["surprisal_threshold_gamma"] == gamma and cfg["smc_ratio"] == {"epsilon": 1e-8},
        "ratio config",
    )
    require(obj["config"]["profiles"] == sc["config"]["profiles"], "different weights")
    c = Counter(events=len(replay(src, obj)["events"]))
    for s, r, old in zip(src["data"]["sessions"], obj["data"], sc["data"], strict=True):
        require(r["sid"] == old["sid"] == s["sid"], "session mismatch")
        c["changed_initial_sessions"] += r["initial"] != old["initial"]
        c["sessions"] += 1
        c["tokens"] += r["token_count"]
        points = set(r["bounds"][1:-1])
        ref = set(old["bounds"][1:-1])
        c["cuts"] += len(points)
        c["shared_SC"] += len(points & ref)
        c["union_SC"] += len(points | ref)
        text = s["text"]
        c["aligned"] += sum(
            text[p - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in points
        )
        c["turn"] += sum(t["span"][0] in points for t in s["turns"])
        for update in r["debug"]:
            for w in update["search"]:
                c["searches"] += 1
                c["fallback"] += bool(w["fallback"])
                c["invalid"] += len(w["invalid"])
                for m, v, j in zip(
                    w["modularity_norm"], w["conductance_norm"], w["scores"], strict=True
                ):
                    if j is not None:
                        require(math.isclose(j, m / (v + 1e-8), rel_tol=1e-14), "ratio mismatch")
                        c["scores"] += 1
                if not w["fallback"]:
                    require(
                        w["scores"][w["selected"] - w["first"]]
                        == max(x for x in w["scores"] if x is not None),
                        "argmax",
                    )
    with (path / "ratio_run/trace.jsonl").open() as f:
        for line in f:
            entry = json.loads(line)
            require(entry["status"] == "ok" and not entry.get("cache_hit"), "trace failure")
            if entry["operation"] == "forward":
                c["forward_tokens"] += entry["unique_tokens"]
                c["forward_calls"] += 1
    require(
        c["tokens"] == c["forward_tokens"] and c["events"] == c["sessions"] + c["cuts"], "coverage"
    )
    return c


def main():
    pending = {(root, g, f"c{i}") for root in ROOTS for g in GROUPS for i in range(10)}
    counts = {(root, g): Counter() for root in ROOTS for g in GROUPS}
    while pending:
        for root, g, cid in sorted(pending):
            path = root / g / cid / BASE
            if (path / "SMC_RATIO/_SUCCESS").exists():
                counts[root, g].update(verify(path, 2 if root == ROOTS[0] else 3))
                pending.remove((root, g, cid))
                print(root, g, cid, len(pending), flush=True)
        if pending:
            if (LOG / "exit_status").exists() and any(
                not (root / g / cid / BASE / "SMC_RATIO/_SUCCESS").exists()
                for root, g, cid in pending
            ):
                raise RuntimeError(f"missing results {pending}")
            time.sleep(5)
    for root in ROOTS:
        rows = []
        for g in GROUPS:
            c = counts[root, g]
            require(c["sessions"] == 272 and c["tokens"] == 201378, "incomplete group")
            rows.append(
                dict(
                    group=g,
                    mode="SMC_RATIO",
                    **c,
                    aligned_pct=round(100 * c["aligned"] / c["cuts"], 2),
                    turn_pct=round(100 * c["turn"] / c["cuts"], 2),
                    jaccard_SC=round(c["shared_SC"] / c["union_SC"], 5),
                )
            )
        with (root / "smc_ratio_metrics.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
