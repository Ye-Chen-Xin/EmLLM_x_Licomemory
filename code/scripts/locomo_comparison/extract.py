"""Read and cross-check saved LoCoMo results without invoking a model or reading API keys."""

import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lico_events import common as io
from lico_events.qa import ADVERSARIAL_REFERENCE

OUT = Path("results/locomo-comparison-20261226")
ECNU = "ecnu-max"
FLASH = "deepseek-flash"
BASE = "E0"
METHODS = {
    "v5": "V5 关窗",
    "v5-w2": "V5 开窗",
    "v6-greedy": "V6 Greedy 关窗",
    "v6-greedy-w2": "V6 Greedy 开窗",
    "v6.1": "V6.1 关窗",
    "v6.1-w2": "V6.1 开窗",
}
TITLES = {BASE: "Session 基线", **METHODS, "dp": "V6+DP"}
VERSIONS = ("345", "445", "347", "447", "346", "446")
CID = tuple(f"c{i}" for i in range(10))
CATS = {0: "全部", 6: "前四类", 1: "多跳", 2: "时间", 3: "开放域", 4: "单跳", 5: "对抗"}
BUDGETS = (10, 20, 30, 60, 90, 120)


RELATIVE = re.compile(
    r"(?:yesterday|today|tomorrow|(?:last|this|next) (?:week|weekend|year|month|night|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|a|an|\d+) "
    r"(?:day|week|month|year)s? ago)[.!]?",
    re.IGNORECASE,
)
NEGATIVE = re.compile(r"the context (?:does not|doesn['’]t) ", re.IGNORECASE)


def tag(v, g):
    return BASE if g == BASE else f"{v}-{g}"


def paths(v, g, c):
    root = Path("artifacts/v" + ".".join(v))
    sub = {"5": "message/em_llm", "6": "fixed512/em_llm-g3.5", "7": "message/eventlens-v6-dp"}[
        v[-1]
    ]
    sub = Path("locomo10") / sub / c
    dest = (
        root / sub / "E0"
        if g == BASE
        else (root if g == "dp" else root / ("post-messages-" + g))
        / sub
        / "llama3_8b_inst/licomemory"
    )
    return root / sub, dest


def groups(model):
    yield "345", BASE
    if model == FLASH:
        for method in ("v5", "v6-greedy-w2", "v6.1-w2"):
            yield "346", method
        return
    for v in VERSIONS:
        if v.endswith("7"):
            yield v, "dp"
        else:
            for g in METHODS:
                if v.endswith("5") or g.startswith("v6-greedy"):
                    yield v, g


def get_usage():
    # Historical groups may supply exact cached answers. Include their traces only for lookup.
    all_tokens = {}
    for v in VERSIONS:
        for t in Path("artifacts/v" + ".".join(v)).glob("**/answers-*/trace.jsonl"):
            for line in t.open():
                if '"input_tokens"' not in line:
                    continue
                e = json.loads(line)
                if e["operation"] != "answer" or e["status"] != "ok":
                    continue
                k = e["prompt_hash"]
                u = [e["input_tokens"], e["output_tokens"]]
                io.require(k not in all_tokens or u == all_tokens[k], "ambiguous token history")
                all_tokens[k] = u
    return all_tokens


def extract(job):
    model, v, g, c = job
    src, d = paths(v, g, c)
    q = io.load(src / "questions", "questions")
    gold = io.load(src / "gold", "gold")
    ans = io.load(d / f"answers-{model}", "answers")
    judge = io.load(d / f"judge-{model}", "judges")
    profiles = ans["config"]["profiles"]
    profile = profiles["answer"]
    assert profiles["query"]["id"] == model
    jp = judge["config"]["profiles"]["judge"]
    assert profile["id"] == jp["id"] == model and ans["config"]["ranking"] == "weighted"
    assert ans["parents"] == {
        "graph": (d / "graph/_SUCCESS").read_text().strip(),
        "questions": q["id"],
    }
    assert gold["parents"]["questions"] == q["id"]
    assert judge["parents"] == {"gold": gold["id"], "answers": ans["id"]}
    graph = io.load(d / "graph", "graph")
    assert graph["id"] == ans["parents"]["graph"]
    ch = io.load(d / "chunks")["data"]["chunks"]
    cm = {str(x["chunk_id"]): x["dia_ids"] for x in ch}
    if v.startswith("3"):
        ev = [e["dia_ids"] for e in io.load(d / "events")["data"]["events"]]
        facts = src / "facts"
    else:
        ev = [e["dia_ids"] for e in ch]
        facts = d / "facts"
    counts = Counter(i for ids in ev for i in ids)
    assert set(counts) == {i for ids in cm.values() for i in ids}
    skipped = sum("extraction_error" in a for a in io.load(facts, "facts")["data"])
    result = []
    for raw, ref, a, j in zip(q["data"], gold["data"], ans["data"], judge["data"], strict=True):
        assert raw["qid"] == ref["qid"] == a["qid"] == j["qid"]
        assert all(a[k] == raw[k] for k in raw)
        assert all(a[k] == j[k] for k in ["prompt", "question", "response", "chunks", "dia_ids"])
        assert a["response"].strip() and j["status"] == "ok" and j["correct"] in (True, False)
        assert j["correct"] == (j["raw"].strip().lower() == "yes")
        cat = int(ref["category"])
        answer = ref.get("answer") if cat != 5 else ADVERSARIAL_REFERENCE
        assert int(j["category"]) == cat and answer == j["reference"]
        u, w = [Counter(re.findall(r"\w+", str(t).casefold())) for t in (answer, a["response"])]
        assert abs(j["f1"] - 2 * sum((u & w).values()) / max(1, u.total() + w.total())) < 1e-10
        evidence = set(ref.get("evidence", []))
        assert len(a["chunks"]) <= 15
        assert a["dia_ids"] == [x for k in a["chunks"] for x in cm[str(k)] if x]
        ids = list(dict.fromkeys(a["dia_ids"]))

        def recall(seq, evidence=evidence):
            return len(evidence.intersection(seq)) / len(evidence) if evidence else None

        assert j["recall"] == recall(ids)
        result.append(
            dict(
                qid=a["qid"],
                cid=c,
                cat=cat,
                ok=int(j["correct"]),
                f1=j["f1"],
                rec=j["recall"],
                chunks=len(a["chunks"]),
                messages=len(ids),
                evidence=len(evidence),
                hits=len(evidence.intersection(ids)),
                unknown=len(evidence.difference(counts)),
                relative=int(cat == 2 and bool(RELATIVE.fullmatch(a["response"].strip()))),
                negative=int(cat == 5 and bool(NEGATIVE.match(a["response"].strip()))),
                fallback=int(bool(a["fallbacks"])),
                key=io.sha(["answer", profile, a["prompt"]]),
                **{f"r{b}": recall(ids[:b]) for b in BUDGETS},
            )
        )
    meta = {
        "questions": io.sha(q["data"]),
        "gold": io.sha(gold["data"]),
        "partition": io.sha(ev),
        "dataset": gold["config"]["dataset_sha256"],
        "profile": io.sha([profiles, jp]),
        "summaries": len(graph["data"]["summaries"]),
        "events": len(ev),
        "chunks": len(ch),
        "distinct": len(counts),
        "duplicates": sum(x > 1 for x in counts.values()),
        "failures": skipped,
        "graph": ans["parents"]["graph"],
        "answers": ans["id"],
        "judges": judge["id"],
    }
    return model, tag(v, g), c, meta, result


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, v, g, c) for m in (ECNU, FLASH) for v, g in groups(m) for c in CID]
    usage = get_usage()
    dataset = io.filehash("data/locomo10.json")
    raw = json.loads(Path("data/locomo10.json").read_bytes())
    print(len(jobs), "manifests x 2;", len(usage), "model responses in traces", flush=True)
    buffer = {}
    truth = {}
    partition = {}
    profiles = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, (m, key, c, meta, records) in enumerate(pool.map(extract, jobs)):
            for row in records:
                row["tin"], row["tout"] = usage[row.pop("key")]
            assert meta["dataset"] == dataset
            source = raw[int(c[1:])]
            sessions = [s for s in source["conversation"].values() if isinstance(s, list)]
            assert meta["summaries"] == (
                len(sessions) if key.startswith("4") or key == BASE else meta["events"]
            )
            assert meta["gold"] == io.sha(
                [dict(q, qid=f"{c}:{j}") for j, q in enumerate(source["qa"])]
            )
            assert profiles.setdefault(m, meta["profile"]) == meta["profile"]
            qs = (meta["questions"], meta["gold"])
            assert truth.setdefault(c, qs) == qs
            paired = (key[1:] if key != BASE else BASE, c)
            assert partition.setdefault(paired, meta["partition"]) == meta["partition"], (m, key, c)
            entry = buffer.setdefault(m, {}).setdefault(key, {"meta": {}, "rows": []})
            entry["meta"][c] = meta
            entry["rows"].extend(records)
            if c == "c9":
                print(
                    i + 1,
                    m,
                    key,
                    len(entry["rows"]),
                    sum(r["ok"] for r in entry["rows"]),
                    flush=True,
                )
                assert len(entry["rows"]) == len({r["qid"] for r in entry["rows"]}) == 1986
                assert sum(r["rec"] is not None for r in entry["rows"]) == 1982
                assert sum(a["distinct"] for a in entry["meta"].values()) == 5882
    io.write(OUT / "verified.json", buffer)
    print("Verified", len(buffer[ECNU]), len(buffer[FLASH]), flush=True)


if __name__ == "__main__":
    main()
