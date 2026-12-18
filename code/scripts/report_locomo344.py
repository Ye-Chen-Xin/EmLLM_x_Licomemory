"""Validate each completed LoCoMo10 run, then pool raw counts across conversations."""

import csv
import json
import math
import re
import sys
import time
from collections import Counter

from lico_events import common as io
from lico_events.common import require
from lico_events.source import replay
from scripts.locomo344 import ARMS, CONTIGUITY, CONTROL, DEPTH, MODES, PROFILE, RECALL, ROOT, UNITS

CHECKS = ROOT / "checks"


def read(path):
    return json.loads(path.read_bytes())


def check_neighbors(d, spans, edges, prior, counts):
    lengths = [b - a for a, b in spans]
    require(len(d["adjacent"]) == len(d["retained"]) == DEPTH, "incomplete neighbor trace")
    for layer, (sel, adj, n) in enumerate(
        zip(d["selected"], d["adjacent"], d["retained"], strict=True)
    ):
        anchors = set(sel).difference(adj)
        require(
            len(sel) == len(anchors) + len(adj) and 0 <= n <= len(adj),
            "duplicate or missing neighbor",
        )
        fresh = len(adj) - n
        for j in adj[:fresh]:
            a, b = spans[j]
            require(
                (j - 1 in anchors and a not in edges) or (j + 1 in anchors and b not in edges),
                "non-neighbor or cross-session expansion",
            )
        require(set(adj[fresh:]) <= prior[layer], "not in previous buffer")
        prior[layer] = set(adj)
        sim = sum(lengths[j] for j in anchors)
        extra = sum(lengths[j] for j in adj)
        require(0 < sim <= 2867 and extra <= 1229, "partition budget")
        if spans[d["available"] - 1][1] - 128 > 2867:
            counts.update(
                layer_calls=1,
                sim_tokens=sim,
                adj_tokens=extra,
                adj_events=len(adj),
                carried=n,
                with_adj=int(bool(adj)),
            )


def routing(r, arm, ends, prior, counts):
    native = arm == "em_llm"
    mem = r["event_kv"]
    if CONTIGUITY:
        require(
            mem["similarity_budget"] == 2867
            and mem["contiguity_budget"] == 1229
            and mem["neighbor_scope"] == "session"
            and mem["neighbor_offsets"] == [1, -1],
            "wrong budgets",
        )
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
        require(a == left and 0 < b - a <= 512 and not any(a < e < b for e in ends), "event span")
        left = b
    ranked = 0
    for d in mem["updates"]:
        last = d["available"] - 1
        require(
            r["context_start"] <= d["start"] < d["stop"] <= r["context_end"]
            and len(d["selected"]) == DEPTH
            and last >= 0
            and spans[last][1] <= d["evicted_until"]
            and d["evicted_until"] == d["start" if native else "stop"] - 4096,
            "routing",
        )
        rank = spans[last][1] - 128 > mem.get("similarity_budget", 4096)
        ranked += rank
        if CONTIGUITY:
            check_neighbors(d, spans, set(ends), prior, counts)
        for sel in d["selected"]:
            require(
                sel
                and sel == sorted(set(sel))
                and 0 <= sel[0] <= sel[-1] <= last
                and sum(spans[j][1] - spans[j][0] for j in sel) <= 4096
                and (rank or len(sel) == last + 1),
                "retrieval budget",
            )
    return len(mem["updates"]), ranked


def check(job):
    unit, arm, cid, method = job
    base = ROOT / unit / arm / cid
    src = io.load(base / "source", "source")
    require(
        io.sha(src["data"]) == read(ROOT / "input/verification.json")["source_hashes"][cid],
        "source",
    )
    path = base / "segment" / PROFILE
    rows = []
    for mode in MODES if method == "all" else [method]:
        obj = io.load(path / mode, "segments")
        replay(src, obj)
        cfg = obj["config"]
        seg = cfg["segment"]
        recall = arm in RECALL
        require(
            cfg["mode"] == mode
            and cfg["profiles"]["segment"] == read(ROOT / "profile.json")
            and seg["update_unit"] == unit
            and seg["event_kv"]["enabled"] == recall
            and seg["context_scope"]
            == {"reset": "session", "full": "full_conversation"}.get(arm, "conversation")
            and (
                not recall
                or (seg["event_kv"]["policy"] == arm and seg["event_kv"]["n_mem"] == 4096)
            )
            and not seg["kv_offload"]
            and not seg["include_role"]
            and seg["n_local"] == 4096
            and seg["n_init"] == 128
            and seg["max_block_size"] == 512
            and seg["surprisal_threshold_gamma"] == 3,
            "config",
        )
        counts = Counter()
        prior = [set() for _ in range(DEPTH)]
        ids, ends = [], []
        for s, r in zip(src["data"]["sessions"], obj["data"], strict=True):
            start = len(ids)
            tokens = r["tokens"]
            ids.extend(t["id"] for t in tokens)
            ends.append(len(ids))
            require(
                len(tokens) == r["token_count"]
                and tokens[0]["nll"] is None
                and len(r["update_ends"])
                == (len(s["turns"]) if unit == "message" else (len(s["turns"]) + 1) // 2)
                and (
                    arm == "reset" or (r["context_start"] == start and r["context_end"] == len(ids))
                ),
                "session",
            )
            calls, ranked = routing(r, arm, ends, prior, counts) if recall else (0, 0)
            text = s["text"]
            cuts = r["bounds"][1:-1]
            turns = {t["span"][0] for t in s["turns"]}
            disp = [d["displacement"] for b in r["debug"] for d in b["search"]]
            counts.update(
                sessions=1,
                tokens=len(tokens),
                initial=len(r["initial"]),
                cuts=len(cuts),
                events=len(cuts) + 1,
                forced=len(r["forced_cuts"]),
                merged=len(r["merged_cuts"]),
                recalled=calls,
                ranked=ranked,
                aligned=sum(
                    text[p - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:p])) for p in cuts
                ),
                turn=sum(p in turns for p in cuts),
                inside_word=sum(text[p - 1].isalpha() and text[p].isalpha() for p in cuts),
                nll=r["nll_sum"],
                valid=r["valid_nll_count"],
                searched=len(disp),
                left=sum(x < 0 for x in disp),
                right=sum(x > 0 for x in disp),
                shift=sum(disp),
            )
            for phase, a, b in [
                ("early", 0, min(len(tokens), max(0, 8192 - start))),
                ("late", max(0, 8192 - start), len(tokens)),
            ]:
                losses = [t["nll"] for t in tokens[a:b] if t["nll"] is not None]
                for k, v in {
                    "tokens": max(0, b - a),
                    "valid": len(losses),
                    "nll": sum(losses),
                    "initial": sum(a <= p < b for p in r["initial"]),
                    "cuts": sum(a <= p < b for p in r["final_cuts"]),
                    "forced": sum(a <= p < b for p in r["forced_cuts"]),
                }.items():
                    counts[phase + "_" + k] += v
        rows.append(
            {
                "unit": unit,
                "arm": arm,
                "cid": cid,
                "mode": mode,
                "hash": io.sha([ids, ends]),
                "counts": counts,
            }
        )
    if CONTIGUITY:
        baseline = read(CONTROL / "checks" / ("_".join(job) + ".json"))[0]
        require(rows[0]["hash"] == baseline["hash"], "input differs from v3.4.4")
    trace = path if method == "all" else path / "runs" / method
    processed = 0
    with (trace / "trace.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            require(d["status"] == "ok" and not d.get("cache_hit"), "trace")
            if d["operation"] == "forward":
                require(d["processed_tokens"] == d["unique_tokens"], "repeated tokens")
                processed += d["processed_tokens"]
    require(processed == len(ids), "forward coverage")
    return rows


def metrics(rows):
    c = Counter()
    for r in rows:
        c.update(r["counts"])

    def ratio(a, b, factor=1):
        return round(factor * a / b, 4) if b else None

    out = dict(
        **c,
        mean_tokens=ratio(c["tokens"], c["events"]),
        left_pct=ratio(c["left"], c["searched"], 100),
        mean_shift=ratio(c["shift"], c["searched"]),
    )
    for metric in ("aligned", "turn", "inside_word", "forced"):
        out[metric + "_pct"] = ratio(c[metric], c["cuts"], 100)
    for prefix in ("", "early_", "late_"):
        v = c[prefix + "valid"]
        out[prefix + "ppl"] = round(math.exp(c[prefix + "nll"] / v), 4) if v else None
        out[prefix + "peaks_per_k"] = ratio(c[prefix + "initial"], c[prefix + "tokens"], 1000)
    if CONTIGUITY:
        out["mean_sim_tokens"] = ratio(c["sim_tokens"], c["layer_calls"])
        out["mean_adj_tokens"] = ratio(c["adj_tokens"], c["layer_calls"])
        out["with_adj_pct"] = ratio(c["with_adj"], c["layer_calls"], 100)
    return out


def export(filename, rows):
    with (ROOT / filename).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def report(rows, modes):
    result = []
    for cid in range(10):
        require(len({r["hash"] for r in rows if r["cid"] == f"c{cid}"}) == 1, "token mismatch")
    for unit in UNITS:
        for arm in ARMS:
            for mode in modes:
                sub = [r for r in rows if (r["unit"], r["arm"], r["mode"]) == (unit, arm, mode)]
                require(sorted(r["cid"] for r in sub) == [f"c{i}" for i in range(10)], "coverage")
                result.append(dict(unit=unit, arm=arm, mode=mode, **metrics(sub)))
    require(len({(r["tokens"], r["sessions"]) for r in result}) == 1, "unequal coverage")
    export("summary.csv" if len(modes) > 1 else "SM.csv", result)
    export(
        "SM_conversations.csv",
        [
            dict(unit=r["unit"], arm=r["arm"], cid=r["cid"], **metrics([r]))
            for r in rows
            if r["mode"] == "SM"
        ],
    )


def main():
    jobs = read(ROOT / "jobs.json")
    pending = {"_".join(j): j for j in jobs}
    rows = []
    nsm = len(UNITS) * len(ARMS) * 10
    total = nsm * len(MODES)
    sm_ready = False
    while pending:
        for key, job in list(pending.items()):
            if not (ROOT / "claims" / (key + ".done")).exists():
                continue
            dest = CHECKS / (key + ".json")
            if not dest.exists() or "--recheck" in sys.argv:
                print(io.now(), key, flush=True)
                io.write(dest, check(job))
            rows.extend(read(dest))
            del pending[key]
        if not sm_ready and sum(r["mode"] == "SM" for r in rows) == nsm:
            report(rows, ["SM"])
            sm_ready = True
        if pending:
            print(f"{len(rows)}/{total} validated, {len(pending)} jobs pending", flush=True)
            if "--wait" not in sys.argv:
                return
            require(
                not (ROOT / "exit_status").exists()
                or all((ROOT / "claims" / (k + ".done")).exists() for k in pending),
                "jobs failed",
            )
            time.sleep(8)
    report(rows, MODES)
    print(f"{len(rows)}/{total} validated")


if __name__ == "__main__":
    main()
