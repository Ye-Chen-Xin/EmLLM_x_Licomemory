"""Check aligned inputs, causal local/global partition, context boundaries and routing budgets."""

import csv
import math
import re
import json
from collections import Counter
from lico_events.common import require, load
from lico_events.source import replay
from scripts.sweep_v344 import ROOT, BASE, MODELS, ARMS


def write(name, rows):
    with (ROOT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(src, model, policy):
    native = policy == "em_llm"
    dest = ROOT / model / policy
    require((dest / "status").read_text().strip() == "0", "unfinished job")
    path = dest / "c0/segment" / MODELS[model]
    obj = load(path / "SM", "segments")
    replay(src, obj)
    cfg = obj["config"]["segment"]
    require(
        cfg["n_local"] == 4096
        and cfg["n_init"] == 128
        and cfg["event_kv"]["policy"] == policy
        and not cfg["include_role"]
        and cfg["context_scope"] == "conversation"
        and cfg["event_kv"]["n_mem"] == 4096
        and not cfg["kv_offload"],
        "different run",
    )
    result = []
    total = 0
    prior = set()
    depth = 32 if model == "llama" else 28
    for s, r in zip(src["data"]["sessions"], obj["data"], strict=True):
        require(
            r["context_start"] == total
            and r["debug"][0]["offset"] == 0
            and r["tokens"][0]["nll"] is None,
            "boundary error",
        )
        prior.add(total)
        total += r["token_count"]
        require(
            r["context_end"] == total and r["layers"] == list(range(20, depth)),
            "bad layer or length",
        )
        mem = r["event_kv"]
        if native:
            require(
                mem["repr_topk"] == 4
                and mem["global_rope_index"] == 4095
                and mem["query"] == "block_mean_per_layer"
                and mem["representation"] == "attention_topk_pre_rope"
                and not r["rope_extrapolated"],
                "wrong retrieval",
            )
        spans = mem["spans"]
        left = 128
        for a, b in spans:
            require(
                a == left and 0 < b - a <= 512 and not any(a < h < b for h in prior), "bad event"
            )
            left = b
        ranked = 0
        for entry in mem["updates"]:
            last = entry["available"] - 1
            require(
                r["context_start"] <= entry["start"] < entry["stop"] <= total
                and len(entry["selected"]) == depth
                and spans[last][1] <= entry["evicted_until"]
                and entry["evicted_until"] == (entry["start"] if native else entry["stop"]) - 4096,
                "invalid routing",
            )
            rank = spans[last][1] - 128 > 4096
            ranked += rank
            for selected in entry["selected"]:
                require(
                    selected
                    and selected == sorted(set(selected))
                    and 0 <= selected[0] <= selected[-1] <= last
                    and sum(spans[j][1] - spans[j][0] for j in selected) <= 4096
                    and (rank or len(selected) == last + 1),
                    "retrieval budget or indexing",
                )
        points = set(r["bounds"][1:-1])
        text = s["text"]
        result.append(
            dict(
                model=model,
                policy=policy,
                session=r["sid"],
                tokens=r["token_count"],
                diagnostic_ppl=round(r["ppl"], 4),
                events=len(points) + 1,
                cuts=len(points),
                initial=len(r["initial"]),
                aligned=sum(
                    text[p - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in points
                ),
                turn=sum(t["span"][0] in points for t in s["turns"]),
                inside_word=sum(text[p - 1].isalpha() and text[p].isalpha() for p in points),
                recalled=len(mem["updates"]),
                ranked=ranked,
            )
        )
    trace = [json.loads(x) for x in (path / "trace.jsonl").read_text().splitlines()]
    require(
        all(e["status"] == "ok" and not e.get("cache_hit") for e in trace)
        and sum(e["processed_tokens"] for e in trace if e["operation"] == "forward") == total,
        "bad forward trace",
    )
    return obj, result


def main():
    src = load(BASE / "c0/source", "source")
    summary, detail, diffs = [], [], []
    for model in MODELS:
        runs = []
        for policy in ARMS:
            manifest, rows = check(src, model, policy)
            detail.extend(rows)
            runs.append(manifest)
            sums = Counter()
            for r in rows:
                sums.update({k: v for k, v in r.items() if type(v) is int})
            require(sums["ranked"] > 0 and len(rows) == 19, "no competition")
            nll = sum(r["nll_sum"] for r in manifest["data"])
            valid = sum(r["valid_nll_count"] for r in manifest["data"])
            summary.append(
                dict(
                    model=model,
                    policy=policy,
                    **sums,
                    diagnostic_ppl=round(math.exp(nll / valid), 4),
                    aligned_pct=round(100 * sums["aligned"] / sums["cuts"], 2),
                    turn_pct=round(100 * sums["turn"] / sums["cuts"], 2),
                )
            )
        require(runs[0]["config"]["profiles"] == runs[1]["config"]["profiles"], "different weights")
        for a, b in zip(*(r["data"] for r in runs), strict=True):
            require(
                [t["id"] for t in a["tokens"]] == [t["id"] for t in b["tokens"]], "different inputs"
            )
            x, y = [set(z["bounds"][1:-1]) for z in (a, b)]
            diffs.append(
                dict(
                    model=model,
                    sid=a["sid"],
                    shared=len(x & y),
                    old_only=len(x - y),
                    new_only=len(y - x),
                    initial_changed=a["initial"] != b["initial"],
                )
            )
    write("metrics.csv", summary)
    write("sessions.csv", detail)
    write("comparison.csv", diffs)
    print((ROOT / "metrics.csv").read_text())


if __name__ == "__main__":
    main()
