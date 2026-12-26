"""Attribute local LoCoMo summary/extraction generations and the graphs they produced."""

import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lico_events import common as io
from lico_events.memory import session_documents, validate_facts

from .extract import BASE, CID, ECNU, FLASH, OUT, VERSIONS, groups, paths, tag

MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
STAGES = {"summary": "summaries", "extraction": "facts"}


def origin(v, op):
    # event_window_queue.SharedGenerator shares the two versions' cache by conversation.
    return "446" if op == "extraction" and v == "445" else v


def histories():
    """Index all originating generations in each version, including sources of cache hits."""
    calls = defaultdict(dict)
    for v in VERSIONS:
        root = Path("artifacts/v" + ".".join(v))
        base = paths(v, "dp" if v.endswith("7") else "v6-greedy", "c0")[0].parent
        for op, stage in STAGES.items():
            sub = base.relative_to(root)
            for path in (
                *root.glob(
                    f"post-messages-*/{sub}/c*/llama3_8b_inst/licomemory/{stage}/trace.jsonl"
                ),
                *base.glob(f"c*/E0/{stage}/trace.jsonl"),
                *base.glob(f"c*/llama3_8b_inst/licomemory/{stage}/trace.jsonl"),
                *base.glob(f"c*/{stage}/trace.jsonl"),
            ):
                with path.open() as f:
                    for line in f:
                        t = json.loads(line)
                        if t["operation"] != op or t["cache_hit"]:
                            continue
                        assert t["model_id"] == MODEL
                        history = calls[origin(v, op), op, t["prompt_hash"]]
                        value = t["input_tokens"], t["output_tokens"], t["status"]
                        assert history.setdefault(t["attempt"], value) == value
    return {k: [row[i] for i in range(1, len(row) + 1)] for k, row in calls.items()}


def summary_inputs(src, folder, original):
    from prompt.summary_prompt import SUMMARY_PROMPT

    template = SUMMARY_PROMPT.replace(
        'storytelling on The Daily."\n', 'storytelling on The Daily.",\n'
    ).replace('charm of the show.",\n', 'charm of the show."\n')
    docs = session_documents(
        io.load(src / "source", "source")["data"],
        io.load(folder / "events", "events")["data"],
        original=original,
    )
    for doc in docs:
        sid, date = doc["session_id"], doc["session_time"]
        prompt = template.replace(
            "{text}", f"Session ID: {sid}\nSession Time: {date}\nContext: {doc['context']}"
        )
        yield sid, io.sha(prompt)


def extraction_inputs(chunks):
    from prompt.entity_prompt import LOCOMO_EXTRACTION_PROMPT

    for c in chunks:
        payload = {
            "text": c["text"],
            "session_time": str(c["session_time"]),
            "session_id": str(c["session_id"]),
        }
        yield c["chunk_id"], io.sha(LOCOMO_EXTRACTION_PROMPT.format(text=json.dumps(payload)))


def totals(history):
    s = Counter(units=1, attempts=len(history))
    for i, (tin, tout, status) in enumerate(history):
        s.update(tin=tin, tout=tout)
        if i:
            s.update(retry_in=tin, retry_out=tout)
        if status == "ok":
            s.update(success=1, success_in=tin, success_out=tout)
    assert s["success"] == int(history[-1][-1] == "ok")
    return s


def stage_counts(path, op, inputs, records, v, cid, original):
    parent, idx, field = (
        ("summary_parse", "session_id", "session_id")
        if op == "summary"
        else ("extract_chunk", "chunk_id", "chunk")
    )
    owner = "345" if original else origin(v, op)
    parents = {}
    direct = []
    with (path / "trace.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            if t["operation"] == parent:
                parents[t["span_id"]] = t[idx]
            if t["operation"] == op:
                direct.append(t)
    lookup = dict(inputs)
    assert len(lookup) == len(parents) == len(records)
    assert set(lookup) == set(parents.values())
    s = Counter()
    for r in records:
        h = lookup[r[field]]
        history = HISTORY[owner, op, h]
        counts = totals(history)
        assert counts["success"] == int("extraction_error" not in r), (v, cid, r[field])
        s.update(counts)
    for t in direct:
        h = lookup[parents[t["parent_id"]]]
        assert t.get("prompt_hash", h) == h
        if not t["cache_hit"]:
            assert HISTORY[owner, op, h][t["attempt"] - 1] == (
                t["input_tokens"],
                t["output_tokens"],
                t["status"],
            )
            if not original or v == BASE:
                s.update(new_in=t["input_tokens"], new_out=t["output_tokens"], new_attempts=1)
        else:
            s.update(cached_calls=1)
    s["reused"] = len(records) if original and v != BASE else 0
    return {op + "_" + k: n for k, n in s.items()}


def graph_counts(g, facts, byte_size):
    validate_facts(g["chunks"], facts)
    nodes = dict(g["nodes"])
    rels = g["rels"]
    assert len(nodes) == len(g["nodes"])
    assert len({r["triple_id"] for r in rels}) == len(rels)
    valid = [r for r in rels if r["src"] and r["tgt"] and r["relation"]]
    assert all(r["src"] in nodes and r["tgt"] in nodes for r in valid)
    assert all(len(r["embedding"]) == 1024 for r in rels)
    assert all(len(n["embedding"]) == 1024 for n in nodes.values() if "entity_name" in n)
    touched = {r[k] for r in rels for k in ("src", "tgt")}
    return {
        "summaries": len(g["summaries"]),
        "chunks": len(g["chunks"]),
        "failed": sum("extraction_error" in f for f in facts),
        "raw_entities": sum(len(f["entities"]) for f in facts),
        "raw_rels": sum(len(f["relationships"]) for f in facts),
        "nodes": len(nodes),
        "entity_vectors": sum("embedding" in n for n in nodes.values()),
        "isolated": len(set(nodes) - touched),
        "qa_nodes": len(set(nodes) | touched),
        "valid_edges": len(valid),
        "edges": len(rels),
        "pairs": len({(r["src"], r["tgt"]) for r in rels}),
        "paths": sum(len(r["paths"]) for r in rels),
        "memberships": len(g["memberships"]),
        "bytes": byte_size,
    }


def init(history):
    global HISTORY
    HISTORY = history
    sys.path.insert(0, str(Path("../documents/LiCoMemory-main").resolve()))


def one(job):
    v, method, cid, expected = job
    src, d = paths(v, method, cid)
    key = tag(v, method)
    ver = BASE if key == BASE else v
    orig_src, orig_d = paths("345", BASE, cid)
    original_s = key == BASE or v.startswith("4")
    original_f = v.startswith("3")
    sp = src / "summaries" if v.startswith("4") else d / "summaries"
    fp = src / "facts" if original_f else d / "facts"
    graph = io.load(d / "graph", "graph")
    assert graph["id"] == expected
    facts = io.load(fp, "facts")
    summaries = io.load(sp, "summaries")
    for op, stage in [("summary", summaries), ("extraction", facts)]:
        assert graph["parents"][STAGES[op]] == stage["id"]
        assert stage["config"]["profiles"][op]["id"] == MODEL
    g = graph["data"]
    assert g["summaries"] == summaries["data"]
    if original_s:
        sp = orig_d / "summaries"
        assert io.load(sp, "summaries")["data"] == summaries["data"]
    if original_f:
        fp = orig_src / "facts"
        assert io.load(fp, "facts")["data"] == facts["data"]
    s = graph_counts(g, facts["data"], (d / "graph/manifest.json").stat().st_size)
    s.update(
        stage_counts(
            sp,
            "summary",
            summary_inputs(orig_src if original_s else src, sp.parent, original_s),
            summaries["data"],
            ver,
            cid,
            original_s,
        )
    )
    s.update(
        stage_counts(
            fp, "extraction", extraction_inputs(g["chunks"]), facts["data"], ver, cid, original_f
        )
    )
    assert s["extraction_success"] + s["failed"] == s["chunks"]
    return key, cid, s


def main():
    os.umask(0o077)
    raw = json.loads((OUT / "verified.json").read_bytes())
    jobs = {}
    for model in [ECNU, FLASH]:
        for v, method in groups(model):
            for cid in CID:
                graph = raw[model][tag(v, method)]["meta"][cid]["graph"]
                assert jobs.setdefault((v, method, cid), graph) == graph
    results = defaultdict(dict)
    history = histories()
    print(len(history), "recorded prompt hashes", len(jobs), "graphs", flush=True)
    with ProcessPoolExecutor(max_workers=6, initializer=init, initargs=(history,)) as pool:
        for k, c, s in pool.map(one, [(*job, h) for job, h in jobs.items()]):
            results[k][c] = s
            if c == "c9":
                assert len(results[k]) == len(CID)
                print(k, "verified", flush=True)
    io.write(OUT / "build-verified.json", results)


if __name__ == "__main__":
    main()
