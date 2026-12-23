import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from lico_events import common as io
from lico_events import ecnu
from scripts import query_queue as queue


def test_ecnu_credit_prices():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=100,
        prompt_tokens_details=SimpleNamespace(cached_tokens=200),
    )
    for t, value in [
        ("2026-12-23T07:59:00+08:00", 0.366),
        ("2026-12-23T08:00:00+08:00", 0.732),
        ("2026-12-23T22:00:00+08:00", 0.366),
        ("2026-12-26T09:00:00+08:00", 0.366),
    ]:
        assert ecnu.credits(usage, datetime.fromisoformat(t))["estimated_credits"] == pytest.approx(
            value
        )


def test_credit_limit_accounts_for_pending_requests_and_restarts(tmp_path):
    budget = ecnu.CreditBudget(tmp_path, 4)
    hold = budget.reserve("hello", 1000)
    other = ecnu.CreditBudget(tmp_path, 4)
    with pytest.raises(ecnu.ServiceError):
        other.reserve("hello", 1000)
    budget.settle(hold, {"estimated_credits": 0.01})
    assert ecnu.CreditBudget(tmp_path, 4).reserve("hello", 1000) == hold


def test_ecnu_cache_and_throttling(tmp_path, monkeypatch):
    attempts = []

    def send(request):
        args = json.loads(request.content)
        assert str(request.url) == ecnu.URL + "/chat/completions"
        assert args["model"] == "ecnu-max" and args["max_tokens"] == 1000
        assert args["temperature"] == 0.1 and args["thinking"] == {"type": "disabled"}
        attempts.append(args)
        if len(attempts) == 1 or len(attempts) > 2:
            return httpx.Response(429, json={"detail": "rejected"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "foo"},
                        "finish_reason": "stop",
                        "index": 0,
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101},
            },
        )

    monkeypatch.setattr(ecnu.time, "sleep", lambda _: None)
    budget = ecnu.CreditBudget(tmp_path, 30)
    with OpenAI(
        api_key="mock-token",
        base_url=ecnu.URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(send)),
    ) as client:
        gen = ecnu.ChatECNU(
            tmp_path, client, {"temperature": 0.1, "max_tokens": 1000}, "query", budget
        )
        with ThreadPoolExecutor(2) as pool:
            assert list(pool.map(gen, ["hello", "hello"])) == ["foo", "foo"]
        assert len(attempts) == 2
        with pytest.raises(ecnu.ServiceError):
            gen("different")
        assert len(attempts) == 5
        assert budget.stopped.is_set()
    ledger = json.loads(budget.file.read_bytes())
    assert ledger["requests"] == 5 and ledger["reserved"] == 0
    assert ledger["output_tokens"] == 1 and ledger["input_tokens"] == 100


def test_sample_resume_and_graph_binding(tmp_path, monkeypatch):
    root = tmp_path / "v" / "locomo10" / "message" / "em_llm"
    target = queue.paths(root, "original", "c0")[2]
    items = [{"qid": f"c0:{i}", "question": str(i), "time": ""} for i in range(5)]
    parents = {"source": "source_id"}
    io.save(root / "c0" / "questions", "questions", items, parents, {})
    io.save(target / "graph", "graph", {}, parents, {"embedding": "bge"})
    meta = {"ranking": "weighted", "embedding": "bge"}
    seen = []

    async def answer(graph, questions, *args, **kwargs):
        seen.append(questions[0]["qid"])
        return [{**questions[0], "response": "foo", "fallbacks": []}]

    monkeypatch.setattr(queue.qa, "query", answer)
    out = target / "answers-ecnu-max"
    with ThreadPoolExecutor(2) as pool:
        args = (root, "original", "c0", (None, None, (None, None)), meta, tmp_path, pool)
        assert queue.conversation(*args, 2)["done"] == 2
        assert not (out / "_SUCCESS").exists()
        assert queue.conversation(*args, None)["done"] == 5
        assert queue.conversation(*args, None)["reused"]
        assert sorted(seen) == [q["qid"] for q in items]
        assert [r["qid"] for r in io.load(out, "answers")["data"]] == sorted(seen)
        meta["embedding"] = "changed"
        with pytest.raises(ValueError, match="BGE"):
            queue.conversation(*args, None)
