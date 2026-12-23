"""Check saved predictions and judgments against source questions and raw message IDs."""

import json
from collections import Counter

from lico_events import common as io
from lico_events.qa import ADVERSARIAL_REFERENCE
from scripts.summary_queue import GROUPS, paths


def extract(root, run, dataset_path):
    timing = root / "judge_queue_ecnu"
    run = run or json.loads((timing / "current_run.json").read_bytes())["run"]
    report = json.loads((timing / "timings" / run / "metrics.json").read_bytes())
    configs, qa_configs, dataset = set(), set(), set()
    data = []
    seg = {g: Counter() for g in GROUPS}
    for c in range(10):
        cid = f"c{c}"
        gold = io.load(root / cid / "gold", "gold")
        dataset.add(gold["config"]["dataset_sha256"])
        rows = {}
        for q in gold["data"]:
            k = q["qid"]
            assert k not in rows
            rows[k] = {
                "cid": cid,
                "qid": k,
                "cat": q["category"],
                "question": q["question"],
                "evidence": sorted(set(q.get("evidence", []))),
                "ref": q.get("answer") if q["category"] != 5 else ADVERSARIAL_REFERENCE,
                "groups": {},
            }
        for g in GROUPS:
            _, _, t = paths(root, g, cid)
            j = io.load(t / "judge-ecnu-max", "judges")
            a = io.load(t / "answers-ecnu-max", "answers")
            assert j["config"]["profiles"]["judge"]["id"] == "ecnu-max"
            assert a["config"]["profiles"]["answer"]["id"] == "ecnu-max"
            configs.add(io.sha(j["config"]))
            qa_configs.add(io.sha(a["config"]))
            assert j["parents"] == {"answers": a["id"], "gold": gold["id"]}
            assert list(rows) == [r["qid"] for r in j["data"]] == [r["qid"] for r in a["data"]]
            events = io.load(t / "events")["data"]["events"]
            chunks = io.load(t / "chunks")["data"]["chunks"]
            chunk_dia = {str(r["chunk_id"]): r["dia_ids"] for r in chunks}
            dia_ids = Counter(d for ev in events for d in ev["dia_ids"])
            assert set(dia_ids) == {d for c1 in chunks for d in c1["dia_ids"]}
            chunk_key = [(ch["chunk_id"], ch["dia_ids"], ch["text"]) for ch in chunks]
            if g == GROUPS[0]:
                chunk_base = chunk_key
            assert chunk_key == chunk_base
            seg[g].update(
                events=len(events),
                messages=sum(dia_ids.values()),
                distinct=len(dia_ids),
                shared=sum(v > 1 for v in dia_ids.values()),
                chunks=len(chunks),
                cross=sum(len(ch["event_ids"]) > 1 for ch in chunks),
            )
            for r, ans in zip(j["data"], a["data"]):
                row = rows[r["qid"]]
                assert (
                    r["status"] == "ok"
                    and isinstance(r["correct"], bool)
                    and r["correct"] == (r["raw"].strip().lower() == "yes")
                )
                assert (
                    r["category"] == row["cat"]
                    and r["question"] == row["question"]
                    and r["reference"] == row["ref"]
                )
                assert r["response"].strip() and all(
                    ans[k] == r[k] for k in ["question", "response", "prompt", "chunks", "dia_ids"]
                )
                assert r["dia_ids"] == [d for ch in r["chunks"] for d in chunk_dia[str(ch)] if d]
                ev = set(row["evidence"])
                hit = ev.intersection(r["dia_ids"])
                assert r["recall"] == (len(hit) / len(ev) if ev else None)
                if g == GROUPS[0]:
                    row["missing"] = sorted(ev.difference(dia_ids))
                cand = sorted((x["src"], x["tgt"], x["relation"]) for x in r["candidates"])
                row["groups"][g] = {
                    "ok": int(r["correct"]),
                    "answer": r["response"],
                    "f1": r["f1"],
                    "rec": r["recall"],
                    "hits": sorted(hit),
                    "chunks": r["chunks"],
                    "chars": len(r["prompt"]),
                    "fallbacks": r["fallbacks"],
                    "candidate": io.sha(cand)[:20],
                    "pool": len(cand),
                    "entities": io.sha([x["name"] for x in r["entities"]])[:20],
                    "prompt": io.sha(r["prompt"])[:20],
                }
            del j, a
        data.extend(rows.values())
        print(cid, len(rows), flush=True)
    assert len({r["qid"] for r in data}) == len(data) == 1986
    for g in GROUPS:
        assert report[g]["complete"]
        assert report[g]["all"]["correct"] == sum(r["groups"][g]["ok"] for r in data)
        for c in range(1, 6):
            assert report[g]["categories"][str(c)]["correct"] == sum(
                r["groups"][g]["ok"] for r in data if r["cat"] == c
            )
    print("unique judge,qa,dataset", len(configs), len(qa_configs), len(dataset))
    print(seg)
    assert dataset == {io.filehash(dataset_path)}, "wrong LoCoMo source file"
    return {
        "run": run,
        "groups": GROUPS,
        "seg": seg,
        "configs": [len(configs), len(qa_configs), len(dataset)],
        "rows": data,
    }
