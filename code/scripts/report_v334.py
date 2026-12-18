"""Replay and validate each completed group, including fresh forward and source checks."""

import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations

from lico_events.common import load, require, sha
from lico_events.source import replay
from scripts.sweep_v333 import MODEL
from scripts.sweep_v334 import GROUPS, MODES, ROOT, PROFILE, OLD


def write(name, rows):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def validate(group, cid, stats, positions, source_hashes, revision, ties):
    root = ROOT / group / cid
    src = load(root / "source", "source")
    require(sha(src["data"]) == source_hashes[cid], "unexpected input")
    path = root / "segment" / PROFILE
    signature = None
    for mode in MODES:
        obj = load(path / mode, "segments")
        cfg = obj["config"]["segment"]
        revision.add(obj["config"]["profiles"]["segment"]["resolved_revision"])
        require(len(revision) == 1, "different weights")
        unit = cfg.get("update_unit") or "b" + str(cfg["exc_block_size"])
        require(
            group == unit + "_C"
            and cfg["graph_precision"] == "C"
            and cfg["smc"] == {"alpha": 0.5, "epsilon": 1e-8}
            and cfg["first_event_min_tokens"] == 6
            and cfg["tie_break"] == "nearest"
            and cfg["min_block_size"] == 8
            and cfg["kv_cache"]
            and cfg["attention_sink"]
            and not cfg["kv_offload"]
            and cfg["search_radius"] == 32
            and cfg["surprisal_threshold_gamma"] == 3.0
            and cfg["search_policy"] == "bidirectional"
            and cfg["smc_ratio"] == {"epsilon": 1e-8}
            and obj["config"]["profiles"]["segment"]["id"] == MODEL
            and obj["config"]["profiles"]["segment"]["resolved_revision"]
            == json.loads((ROOT / "profile.json").read_text())["resolved_revision"]
            and obj["config"]["mode"] == mode,
            "bad configuration",
        )
        key = group, mode
        c = stats[key]
        events = replay(src, obj)["events"]
        c["events"] += len(events)
        rows = obj["data"]
        old = load(OLD / group / cid / "segment" / PROFILE / mode, "segments")
        require(
            old["parents"] == obj["parents"]
            and old["config"]["segment"] == dict(cfg, tie_break="first"),
            "different inputs or settings",
        )
        for k in ("code", "smc_code", "profiles", "upstream", "runtime"):
            require(old["config"].get(k) == obj["config"].get(k), f"different {k}")
        for a, b in zip(old["data"], rows, strict=True):
            require(a["sid"] == b["sid"] and a["text_hash"] == b["text_hash"], "session mismatch")
            c["changed_token_trace"] += a["tokens"] != b["tokens"]
            c["changed_initial"] += a["initial"] != b["initial"]
            c["changed_refined"] += a["refined"] != b["refined"]
            c["changed_final"] += a["bounds"] != b["bounds"]
            f, g = set(a["bounds"][1:-1]), set(b["bounds"][1:-1])
            c["shared"] += len(f & g)
            c["removed"] += len(f - g)
            c["added"] += len(g - f)
            for left, right in zip(a["debug"], b["debug"], strict=True):
                require(left["start"] == right["start"], "block mismatch")
                start = left["start"]
                x, y = [{w["initial"]: w for w in block["search"]} for block in (left, right)]
                c["unpaired"] += len(x.keys() ^ y.keys())
                for t in x.keys() & y.keys():
                    u, v = x[t], y[t]
                    c["changed_scores"] += u["scores"] != v["scores"]
                    c["changed_selection"] += u["selected"] != v["selected"]
                    if any(len(w["ties"]) > 1 and not w.get("fallback") for w in (u, v)):
                        ties.append(
                            dict(
                                group=group,
                                mode=mode,
                                cid=cid,
                                sid=a["sid"],
                                initial=start + t,
                                old_ties=[start + p for p in u["ties"]],
                                new_ties=[start + p for p in v["ties"]],
                                first=start + u["selected"],
                                nearest=start + v["selected"],
                                same_scores=u["scores"] == v["scores"],
                            )
                        )

        if signature is None:
            signature = [(r["tokens"], r["initial"]) for r in rows]
        require(
            signature == [(r["tokens"], r["initial"]) for r in rows],
            "modes do not share input and Surprise",
        )
        for s, r in zip(src["data"]["sessions"], rows, strict=True):
            require(
                r["layers"] == list(range(20, 32)) and r["window"] == 4096, "wrong layer or context"
            )
            require(all(t >= 6 for t in r["initial"] + r["refined"]), "prefix violation")
            if mode != "S":
                require(
                    all(y - x >= 8 for x, y in zip(r["refined"], r["refined"][1:])), "gap violation"
                )
            c["prefix_6_7"] += bool(r["refined"] and r["refined"][0] < 8)
            text = s["text"]
            points = set(r["bounds"][1:-1])
            positions[key].update((cid, r["sid"], p) for p in points)
            c["sessions"] += 1
            c["tokens"] += r["token_count"]
            c["initial"] += len(r["initial"])
            c["nll"] += r["nll_sum"]
            c["valid"] += r["valid_nll_count"]
            c["cuts"] += len(points)
            c["turn"] += sum(t["span"][0] in points for t in s["turns"])
            c["colon"] += sum(t["speaker_span"][1] in points for t in s["turns"])
            c["apostrophe"] += sum(
                m.start() in points for m in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", text)
            )
            c["aligned"] += sum(
                text[p - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in points
            )
            c["punct"] += sum(text[p] in ".,!?;:" for p in points)
            c["inside_word"] += sum(text[p - 1].isalpha() and text[p].isalpha() for p in points)
            for b in r["debug"]:
                for d in b["search"]:
                    if not d.get("fallback"):
                        require(
                            min(d["ties"], key=lambda t: (abs(t - d["initial"]), t))
                            == d["selected"],
                            "tie violation",
                        )
                        c["ties"] += len(d["ties"]) > 1
                    c["searches"] += 1
                    c["fallback"] += bool(d.get("fallback"))
                    c["invalid"] += len(d.get("invalid", []))
                    require(abs(d["displacement"]) <= 32, "incorrect radius")
    trace = Counter()
    for line in (path / "trace.jsonl").open():
        item = json.loads(line)
        require(item["status"] == "ok" and not item.get("cache_hit"), "error or stale cache")
        trace[item["operation"]] += 1
        if item["operation"] == "forward":
            trace["unique_tokens"] += item["unique_tokens"]
            trace["processed_tokens"] += item["processed_tokens"]
    require(
        trace["session"] == len(signature)
        and trace["processed_tokens"] == trace["unique_tokens"]
        and trace["unique_tokens"] == sum(len(t) for t, _ in signature),
        "incomplete forward",
    )
    return {
        "group": group,
        "cid": cid,
        "sessions": trace["session"],
        "forward_calls": trace["forward"],
        "input_tokens": trace["unique_tokens"],
        "processed_tokens": trace["processed_tokens"],
        "cache_hits": 0,
        "smc_windows": trace["smc_window"],
        "ratio_windows": trace["smc_ratio_window"],
    }


def main(wait):
    ties = []
    source = json.loads((ROOT / "input/verification.json").read_text())["source_hashes"]
    stats = defaultdict(Counter)
    positions = defaultdict(set)
    todo = [(g, f"c{i}") for i in range(10) for g in GROUPS]
    revision = set()
    checks = []
    while todo:
        for g, cid in todo.copy():
            if not (ROOT / g / cid / "segment/llama3_8b_inst/SMC_RATIO/_SUCCESS").exists():
                continue
            checks.append(validate(g, cid, stats, positions, source, revision, ties))
            todo.remove((g, cid))
            write("verification.csv", checks)
            print(g, cid, len(checks), flush=True)
        if todo:
            require(
                wait
                and (
                    not (ROOT / "exit_status").exists()
                    or all(
                        (ROOT / g / cid / "segment" / PROFILE / "SMC_RATIO/_SUCCESS").exists()
                        for g, cid in todo
                    )
                ),
                f"missing outputs {todo}",
            )
            time.sleep(4)
    rows = []
    for g in GROUPS:
        for m in MODES:
            c = stats[g, m]
            require(
                c["sessions"] == 272 and c["events"] == c["cuts"] + 272 and c["tokens"] == 201335,
                "incomplete data",
            )
            row = {
                "group": g,
                "mode": m,
                "sessions": c["sessions"],
                "tokens": c["tokens"],
                "events": c["events"],
                "cuts": c["cuts"],
                "initial": c["initial"],
                "ppl": round(math.exp(c["nll"] / c["valid"]), 5),
            }
            for k in ("aligned", "turn", "punct", "colon", "apostrophe", "inside_word"):
                row[k] = c[k]
                row[k + "_pct"] = round(100 * c[k] / c["cuts"], 2)
            for k in ("searches", "fallback", "invalid", "ties", "prefix_6_7"):
                row[k] = c[k]
            rows.append(row)
    write("metrics.csv", rows)
    comparisons = []
    for (group, mode), c in sorted(stats.items()):
        row = {"group": group, "mode": mode}
        for field in (
            "sessions",
            "changed_token_trace",
            "changed_initial",
            "changed_refined",
            "changed_final",
            "searches",
            "ties",
            "unpaired",
            "changed_scores",
            "changed_selection",
            "shared",
            "removed",
            "added",
        ):
            row[field] = c[field]
        row["jaccard"] = c["shared"] / (c["shared"] + c["added"] + c["removed"])
        comparisons.append(row)
    write("comparison_v333.csv", comparisons)
    if ties:
        write("tie_details.csv", ties)

    pairs = []
    for a, b in combinations(positions, 2):
        if a[0] == b[0] or a[1] == b[1]:
            x, y = positions[a], positions[b]
            pairs.append(
                {
                    "group1": a[0],
                    "mode1": a[1],
                    "group2": b[0],
                    "mode2": b[1],
                    "shared": len(x & y),
                    "jaccard": len(x & y) / len(x | y),
                }
            )
    write("pairs.csv", pairs)


if __name__ == "__main__":
    main("--wait" in sys.argv)
