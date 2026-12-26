"""Recover the EventLens hybrid experiment's V6+DP partition, without model inference."""

import json
import os
import runpy
from collections import Counter
from pathlib import Path

from lico_events import common as io
from lico_events.source import message_ranges, replay

COURSE = Path("自然语言项目压缩包/02_EventLens_完整源码与实验材料/course")
EXAMPLES = (
    COURSE.parent
    / "EmLLM_x_Licomemory/code/examples/v3.4.5"
    / "post-messages-v6-greedy-w2/locomo10/message/em_llm"
)
HERE = Path("results/locomo347-447")
MODEL_SHA = "ac0e7f1e233fba1528d57fb9425139821bda1e850096a519351674f205b7b9c4"
DATA_SHA = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"


def validate_partition(spans, size):
    cursor = 0
    for a, b in spans:
        io.require(a == cursor and 1 <= b - a <= 10, "invalid EventLens partition")
        cursor = b
    io.require(cursor == size, "missing messages")


def recover(cid, conv, model, cases, hist):
    root = EXAMPLES / cid
    legacy = io.load(root / "source", "source")
    split = io.load(root / "segment/llama3_8b_inst/SM", "segments")
    replay(legacy, split)
    channels = {k: [] for k in ("one", "SM", "V6+DP")}
    sessions = []
    for s, r in zip(legacy["data"]["sessions"], split["data"], strict=True):
        turns = s["turns"]
        sid = s["sid"]
        raw = conv["conversation"]["session_" + sid[1:]]
        io.require([t["raw"] for t in turns] == raw, "course source mismatch")
        lines = [s["text"][slice(*t["content_span"])] for t in turns]
        ids = [t["dia_id"] for t in turns]
        sm = message_ranges(s, r["message_postprocess"]["original_bounds"])
        v6 = message_ranges(s, r["bounds"])
        spans = model["segment"](lines, [a for a, _ in v6[1:]])
        validate_partition(spans, len(ids))
        name = f"{cid} / {sid}"
        if name in cases:
            case = cases.pop(name)
            io.require(
                case["lines"] == lines
                and case["ids"] == ids
                and case["modes"]["V6+DP"] == [list(x) for x in spans],
                f"case mismatch: {name}",
            )
        hist.update(str(b - a) for a, b in spans)
        for key, ranges in zip(channels, (model["fixed"](lines, 1), sm, spans), strict=True):
            channels[key].extend(list(zip(ids[a:b], lines[a:b])) for a, b in ranges)
        sessions.append({"sid": sid, "dia_ids": ids, "time": s["time"], "ranges": spans})
    return {"source": legacy["id"], "segments": split["id"], "sessions": sessions}, channels


def verify_predictions(i, conv, model, channels, expected):
    # Fusion returns a ranked prefix. Whole-event BM25 packing depends on the
    # budget, so check those searches separately for each of the three sizes.
    hybrid = model["Fusion"](list(channels.values()))
    direct = model["Index"](channels["V6+DP"])
    valid = {group[0][0] for group in channels["one"]}
    count = 0
    for j, qa in enumerate(conv["qa"]):
        gold = set(qa.get("evidence", []))
        if qa["category"] == 5 or not gold or not gold <= valid:
            continue
        question = qa["question"]
        ranked, _ = hybrid.search(question, 32)
        for budget in (8, 16, 32):
            got = {
                "hybrid": {mid for mid, _ in ranked[:budget]},
                "V6+DP": direct.search(question, budget)[1],
            }
            for method, ids in got.items():
                key = (i, j, method, budget)
                ref = expected.pop(key)
                io.require(
                    ref["got"] == sorted(ids) and ref["gold"] == sorted(gold),
                    f"prediction mismatch: {key}",
                )
        count += 1
    return count


def main():
    os.umask(0o077)
    model_file = COURSE / "src/model.py"
    dataset = COURSE / "data/locomo10.json"
    io.require(io.filehash(model_file) == MODEL_SHA, "different EventLens implementation")
    io.require(
        io.filehash(dataset) == DATA_SHA == io.filehash("data/locomo10.json"), "different LoCoMo10"
    )
    model = runpy.run_path(str(model_file))
    results = COURSE / "results"
    cases = {row["name"]: row for row in json.loads((results / "cases.json").read_bytes())}
    expected = {
        (r["c"], r["i"], r["method"], r["budget"]): r
        for r in json.loads((results / "predictions.json").read_bytes())
        if r["method"] in ("hybrid", "V6+DP")
    }
    io.require(len(cases) == 3 and len(expected) == 1527 * 6, "incomplete course results")
    rows, hist, n = {}, Counter(), 0
    for i, conv in enumerate(json.loads(dataset.read_bytes())):
        cid = f"c{i}"
        rows[cid], groups = recover(cid, conv, model, cases, hist)
        checks = verify_predictions(i, conv, model, groups, expected)
        n += checks
        print(cid, len(groups["V6+DP"]), "events,", checks, "questions verified", flush=True)
    reference = json.loads((results / "visual.json").read_bytes())["hist"]["V6+DP"]
    io.require(
        not cases
        and not expected
        and n == 1527
        and hist == reference
        and sum(hist.values()) == 980
        and sum(int(k) * v for k, v in hist.items()) == 5882
        and sum(len(s["sessions"]) for s in rows.values()) == 272,
        "incomplete reproduction",
    )
    result = {
        "conversations": rows,
        "histogram": hist,
        "questions": n,
        "checked_predictions": 6 * n,
        "model": MODEL_SHA,
        "dataset": DATA_SHA,
        "method": "V6+DP",
    }
    path = HERE / "boundaries.json"
    if path.exists():
        io.require(path.read_bytes() == io.encode(result), "different saved partition")
    else:
        io.write(path, result)
    print("VERIFIED", path, io.filehash(path), hist, n * 6, "predictions")


if __name__ == "__main__":
    main()
