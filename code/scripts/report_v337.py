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
from pathlib import Path
from tokenizers import Tokenizer
from scripts.sweep_v333 import GROUPS, MODES, MODEL, PROFILE, LOCAL

from scripts.sweep_v337 import RIGHT

ROOT = Path("artifacts/v3.3.7")
TOKENIZER = Tokenizer.from_file(str(Path(LOCAL) / "tokenizer.json"))


def write(name, rows):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def validate(group, cid, stats, positions, source_hashes, revision):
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
            and not cfg["include_role"]
            and cfg["search_radius_right"] == RIGHT[ROOT.name]
            and cfg["tie_break"] == "first"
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
            require(all(t >= 6 for t in r["initial"] + r["refined"]), "empty prefix")
            if mode == "S":
                text = s["text"]
                if not cfg["include_role"]:
                    text = "\n".join(text[slice(*t["content_span"])] for t in s["turns"])
                encoded = TOKENIZER.encode(text, add_special_tokens=False)
                require(encoded.ids == [t["id"] for t in r["tokens"]], "role input mismatch")
                require(
                    all(
                        t["first_event_protected"] == (t["t"] < 6)
                        and (t["above_threshold"] and t["t"] >= 6) == t["candidate"]
                        for t in r["tokens"]
                    ),
                    "protected token",
                )
            c["prefix_lt6"] += bool(r["refined"] and r["refined"][0] < 6)
            c["first_token"] += bool(r["refined"] and r["refined"][0] == 1)
            if mode != "S":
                require(
                    all(y - x >= 8 for x, y in zip(r["refined"], r["refined"][1:])), "gap violation"
                )
            c["prefix_6_7"] += bool(r["refined"] and r["refined"][0] < 8)
            text = s["text"]
            points = set(r["bounds"][1:-1])
            positions[key].update((cid, r["sid"], p) for p in points)
            role_splits = sum(
                p in points
                for t in s["turns"]
                for p in range(t["span"][0] + 1, t["content_span"][0] + 1)
            )
            if not cfg["include_role"]:
                require(role_splits == 0, "cut inside removed prefix")
            c["role_splits"] += role_splits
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
                        require(d["ties"][0] == d["selected"], "tie violation")
                        c["ties"] += len(d["ties"]) > 1
                    c["searches"] += 1
                    c["fallback"] += bool(d.get("fallback"))
                    c["invalid"] += len(d.get("invalid", []))
                    delta = d["displacement"]
                    upper = RIGHT[ROOT.name]
                    require(
                        -32
                        <= d["first"] - d["initial"]
                        <= 0
                        <= d["last"] - 1 - d["initial"]
                        <= upper,
                        "illegal candidates",
                    )
                    require(
                        -32 <= delta <= upper and delta == d["selected"] - d["initial"],
                        "incorrect radius",
                    )
                    direction = "left" if delta < 0 else "right" if delta > 0 else "same"
                    c[direction] += 1
                    t = b["start"] + d["selected"]
                    p = max(r["tokens"][t]["offset"][0], r["tokens"][t - 1]["offset"][1])
                    require(p in points, "missing refined boundary")
                    c[direction + "_word"] += text[p - 1].isalpha() and text[p].isalpha()
                    c[direction + "_inside"] += not (
                        text[p - 1] == "\n" or re.search(r"[.!?]\s*$", text[:p])
                    )
                    c["max_right"] = max(c["max_right"], delta)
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
        "token_trace_sha": sha(signature),
        "sessions": trace["session"],
        "forward_calls": trace["forward"],
        "input_tokens": trace["unique_tokens"],
        "processed_tokens": trace["processed_tokens"],
        "cache_hits": 0,
        "smc_windows": trace["smc_window"],
        "ratio_windows": trace["smc_ratio_window"],
    }


def main(wait):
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
            checks.append(validate(g, cid, stats, positions, source, revision))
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
                c["sessions"] == 272 and c["events"] == c["cuts"] + 272 and c["tokens"] == 186745,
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
            for k in (
                "searches",
                "fallback",
                "invalid",
                "ties",
                "prefix_6_7",
                "prefix_lt6",
                "first_token",
                "role_splits",
                "left",
                "same",
                "right",
                "max_right",
            ):
                row[k] = c[k]
            for direction in ("left", "same", "right"):
                for kind in ("word", "inside"):
                    k = direction + "_" + kind
                    row[k] = c[k]
                    row[k + "_pct"] = round(100 * c[k] / c[direction], 3) if c[direction] else None
            rows.append(row)
    write("metrics.csv", rows)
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
    require(sys.argv[1] in ("7", "8", "9"), "expected 7, 8 or 9")
    ROOT = Path("artifacts/v3.3." + sys.argv[1])
    main("--wait" in sys.argv)
