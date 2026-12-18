"""Compare 340 and 341, separating speaker-name cuts from cuts inside the message."""

import csv
import json
import sys
import time
from collections import Counter
import yaml
from lico_events.common import require
from scripts.sweep_v341 import GROUPS, MODES, PROFILE, OLD, ROOT

KINDS = ("inside_name", "before_colon", "after_colon", "content_start")


def read(path):
    return json.loads(path.read_bytes())


def metrics(folder):
    with (folder / "metrics.csv").open() as f:
        rows = {(r["group"], r["mode"]): r for r in csv.DictReader(f)}
    require(len(rows) == len(GROUPS) * len(MODES), "incomplete report")
    return rows


def check_config():
    for g in GROUPS:
        a, b = [yaml.safe_load((root / g / "server.yaml").read_text()) for root in (OLD, ROOT)]
        for cfg in (a, b):
            del cfg["output"], cfg["dataset"]["root"]
        require(a["segment"]["include_role"] is False, "unexpected control")
        a["segment"]["include_role"] = True
        require(a == b, "settings changed beyond role")
    require(read(OLD / "profile.json") == read(ROOT / "profile.json"), "different models")


def details(g, cid):
    folder = ROOT / g / cid
    src = read(folder / "source/manifest.json")
    require(src["id"] == read(OLD / g / cid / "source/manifest.json")["id"], "source mismatch")
    result = {}
    for mode in MODES:
        stats = Counter()
        obj = read(folder / "segment" / PROFILE / mode / "manifest.json")
        for s, r in zip(src["data"]["sessions"], obj["data"], strict=True):
            require(s["sid"] == r["sid"], "session mismatch")
            points = set(r["bounds"][1:-1])
            text = s["text"]
            for turn in s["turns"]:
                left, colon = turn["speaker_span"]
                content = turn["content_span"][0]
                require(text[colon:content] == ": ", "unexpected role separator")
                for p in range(left + 1, content + 1):
                    if p not in points:
                        continue
                    kind = "inside_name" if p < colon else KINDS[1 + p - colon]
                    stats[kind] += 1
                    stats["name_word"] += text[p - 1].isalpha() and text[p].isalpha()
        result[mode] = stats
    return result


def compare(wait):
    check_config()
    counts = {(g, m): Counter() for g in GROUPS for m in MODES}
    pending = [(g, f"c{i}") for i in range(10) for g in GROUPS]
    while pending:
        for g, cid in pending.copy():
            if not (ROOT / g / cid / "segment" / PROFILE / MODES[-1] / "_SUCCESS").exists():
                continue
            for m, stats in details(g, cid).items():
                counts[g, m].update(stats)
            pending.remove((g, cid))
            print(g, cid, 50 - len(pending), flush=True)
        if pending:
            require(wait and not (ROOT / "exit_status").exists(), "missing results")
            time.sleep(4)
    for _ in range(180 if wait else 0):
        if (ROOT / "metrics.csv").exists():
            break
        time.sleep(1)
    old, new = metrics(OLD), metrics(ROOT)
    rows = []
    for key, stats in counts.items():
        a, b = old[key], new[key]
        require(sum(stats[k] for k in KINDS) == int(b["role_splits"]), "role mismatch")
        require(stats["before_colon"] == int(b["colon"]), "colon mismatch")
        row = dict(group=key[0], mode=key[1])
        for k in (
            "tokens",
            "events",
            "cuts",
            "aligned_pct",
            "turn_pct",
            "inside_word",
            "role_splits",
            "merged",
            "forced",
        ):
            row[k + "_340"], row[k + "_341"] = a[k], b[k]
        for k in KINDS:
            row[k] = stats[k]
        row["role_split_pct"] = round(100 * int(b["role_splits"]) / int(b["cuts"]), 2)
        row["body_inside_word_341"] = int(b["inside_word"]) - stats["name_word"]
        rows.append(row)
    with (ROOT / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    compare("--wait" in sys.argv)
