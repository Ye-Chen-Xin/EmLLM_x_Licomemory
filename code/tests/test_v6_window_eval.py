"""Exercise phase one in temporary directories with no network or real credentials."""

import json
from pathlib import Path

import httpx
import yaml
from openai import OpenAI

from lico_events import common as io
from scripts import v6_window_eval as queue


def local_config(monkeypatch):
    """Use the checked-in QA profiles without a generated v4.4.5 experiment."""
    cfg = yaml.safe_load(Path("configs/server.yaml").read_bytes())
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    return cfg


def test_shared_budget_and_cache(tmp_path, monkeypatch):
    cfg = local_config(monkeypatch)
    monkeypatch.setattr(queue, "RUN", tmp_path / "ledger")
    roots = {v: tmp_path / v / "locomo10/message/em_llm" for v in ("345", "445")}
    monkeypatch.setattr(queue, "ROOTS", roots)
    monkeypatch.setattr(queue, "OLD_CACHES", (tmp_path / "old",))
    profile = queue.query_queue.profile(cfg)
    cid = "c0"
    items = [{"qid": f"{cid}:0", "question": "Q?", "time": ""}]
    for root in roots.values():
        q = io.save(root / cid / "questions", "questions", items, {}, {})
        refs = [dict(items[0], category=1, answer="reference only", evidence=["D1:1"])]
        io.save(root / cid / "gold", "gold", refs, {"questions": q}, {})
    for v, g in queue.JOBS:
        dest = queue.paths(roots[v], g, cid)[2]
        graph = io.save(dest / "graph", "graph", {}, {}, {})
        io.save(
            dest / "retrieval-ecnu-max",
            "retrieval",
            [dict(items[0], prompt=f"context {g}", dia_ids=["D1:1"])],
            {"graph": graph, "questions": q},
            {"batch_size": 9, "profiles": {"query": profile}},
        )
    k = io.sha(["answer", profile, "context v6-greedy-w2"])
    io.write(
        tmp_path / "old" / "responses" / k / "response.json",
        {"raw": "prior", "sha": io.sha("prior")},
    )
    calls = []

    def mock(request):
        data = json.loads(request.content)
        prompt = data["messages"][0]["content"]
        judge = data["max_tokens"] == 10
        assert ("reference only" in prompt) == judge
        assert data["model"] == "ecnu-max"
        calls.append(judge)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "yes" if judge else "same"},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
            },
        )

    with OpenAI(
        api_key="mock",
        base_url=queue.ecnu.URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock)),
    ) as client:
        for _ in range(2):
            queue.process(client, cfg, {cid: 1})
            assert calls.count(False) == 3
            assert calls.count(True) == 2
            ledger = json.loads((queue.RUN / "credits.json").read_bytes())
            assert ledger["requests"] == 5 and ledger["limit"] == 15400 and ledger["reserved"] == 0
            metrics = json.loads((queue.RUN / "metrics.json").read_bytes())
            assert len(metrics) == 6 and all(v["complete"] for v in metrics.values())


def test_followup_ecnu_does_not_change_deepseek(tmp_path, monkeypatch):
    from scripts import window_followup as follow

    assert set(follow.JOBS) == {
        ("345", "v5-w2"),
        ("445", "v5"),
        ("445", "v5-w2"),
        ("346", "v6-greedy"),
        ("346", "v6-greedy-w2"),
        ("446", "v6-greedy"),
        ("446", "v6-greedy-w2"),
    }
    roots = {v: tmp_path / v / "locomo10" / r.parent.name / r.name for v, r in queue.ROOTS.items()}
    monkeypatch.setattr(queue, "ROOTS", roots)
    monkeypatch.setattr(queue, "OLD_CACHES", ())
    cfg = local_config(monkeypatch)
    profile = queue.query_queue.profile(cfg)
    cid = "c0"
    qs = [{"qid": "c0:0", "question": "Q?", "time": ""}]
    for root in roots.values():
        qid = io.save(root / cid / "questions", "questions", qs, {}, {})
        gold = [dict(qs[0], category=1, answer="reference only", evidence=["D1:1"])]
        io.save(root / cid / "gold", "gold", gold, {"questions": qid}, {})
    ds = queue.paths(roots["346"], "v6-greedy-w2", cid)[2]
    for kind in ("answers-deepseek-flash", "judge-deepseek-flash"):
        io.write(ds / kind / "manifest.json", {"data": "DeepSeek result"})
    before = {p: io.inventory(p) for p in ds.glob("*-deepseek-flash")}
    assert len(before) == 2
    for v, g in follow.JOBS:
        dest = queue.paths(roots[v], g, cid)[2]
        graph = io.save(dest / "graph", "graph", {}, {}, {})
        io.save(
            dest / "retrieval-ecnu-max",
            "retrieval",
            [dict(qs[0], prompt=f"prompt {v} {g}", dia_ids=["D1:1"])],
            {"graph": graph, "questions": qid},
            {"batch_size": 9, "profiles": {"query": profile}},
        )
    cache = tmp_path / "phase1"
    key = io.sha(["answer", profile, "prompt 345 v5-w2"])
    io.write(
        cache / "responses" / key / "response.json", {"raw": "cached", "sha": io.sha("cached")}
    )
    calls = []

    def mock(request):
        data = json.loads(request.content)
        assert request.url.host == "chat.ecnu.edu.cn" and data["model"] == "ecnu-max"
        judge = data["max_tokens"] == 10
        prompt = data["messages"][0]["content"]
        assert judge == ("reference only" in prompt)
        calls.append(judge)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "yes" if judge else "answer"},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
            },
        )

    run = tmp_path / "followup"
    with OpenAI(
        api_key="mock",
        base_url=queue.ecnu.URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(mock)),
    ) as client:
        for _ in range(2):
            queue.process(
                client,
                cfg,
                {cid: 1},
                run=run,
                jobs=follow.JOBS,
                cap=follow.CREDIT_CAP,
                extra_caches=(cache,),
            )
            assert calls.count(False) == 6 and calls.count(True) == 2
            assert json.loads((run / "credits.json").read_bytes())["limit"] == 19000
            assert {p: io.inventory(p) for p in before} == before
            for v, g in follow.JOBS:
                dest = queue.paths(roots[v], g, cid)[2]
                assert all((dest / name / "_SUCCESS").is_file() for name in follow.MODEL_DIRS)
                assert io.load(dest / "judge-ecnu-max", "judges")["data"][0]["correct"]
