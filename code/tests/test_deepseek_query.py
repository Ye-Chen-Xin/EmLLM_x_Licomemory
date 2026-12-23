import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event

import httpx
import pytest

from lico_events import common as io
from lico_events import deepseek
from scripts import query_queue

PROFILE = {
    "id": deepseek.MODEL,
    "base_url": deepseek.URL,
    "thinking": "disabled",
    "temperature": 0.1,
    "max_tokens": 1000,
}


def usage(reasoning=0):
    return {
        "prompt_tokens": 1000,
        "prompt_cache_hit_tokens": 200,
        "completion_tokens": 100,
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }


def test_cost_by_time():
    for hour, factor in [(8, 1), (9, 2), (12, 1), (14, 2), (18, 1)]:
        t = datetime.fromisoformat(f"2026-12-23T{hour:02d}:00:00+08:00")
        assert deepseek.usage_stats(usage(), t)["estimated_cny"] == pytest.approx(0.001204 * factor)


def test_non_thinking_qa_and_resume(tmp_path, monkeypatch):
    calls = []

    def send(request):
        body = json.loads(request.content)
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert body["model"] == "deepseek-flash" and body["thinking"] == {"type": "disabled"}
        assert body["temperature"] == 0.1 and body["max_tokens"] == 1000
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": usage(),
            },
        )

    async def query(g, items, conf, embed, parse, answer, ranking):
        assert parse("same question") == "ok"
        return [{**items[0], "response": answer(g["prompt"]), "fallbacks": []}]

    monkeypatch.setattr(query_queue.qa, "query", query)
    root = tmp_path / "v" / "locomo10" / "fixed512" / "em_llm"
    meta = {
        "profiles": {"query": PROFILE, "answer": PROFILE},
        "ranking": "weighted",
        "embedding": "bge",
    }
    parents = {"source": "src"}
    items = [{"qid": "c0:0", "question": "q", "time": ""}]
    io.save(root / "c0/questions", "questions", items, parents, {})
    with (
        httpx.Client(base_url=deepseek.URL, transport=httpx.MockTransport(send)) as client,
        ThreadPoolExecutor(3) as pool,
    ):
        gens = tuple(
            deepseek.Flash(tmp_path, client, PROFILE, r, Event()) for r in ("query", "answer")
        )
        for group in ["original", "v5"]:
            folder = query_queue.paths(root, group, "c0")[2]
            io.save(folder / "graph", "graph", {"prompt": group}, parents, {"embedding": "bge"})
            args = (root, group, "c0", (None, None, gens), meta, tmp_path, pool, None)
            assert query_queue.conversation(*args)["done"] == 1
            assert query_queue.conversation(*args)["reused"]
            assert (
                io.load(folder / "answers-deepseek-flash", "answers")["data"][0]["response"] == "ok"
            )
            assert not (folder / "answers-ecnu-max").exists()
    ledger = json.loads((tmp_path / "usage.json").read_bytes())
    assert ledger["query_requests"] == 1 and ledger["answer_requests"] == 2 and len(calls) == 3
    assert ledger["reasoning_tokens"] == 0


@pytest.mark.parametrize("status", [401, 402, 200])
def test_safety_pause(tmp_path, status):
    stop = Event()
    calls = []

    def send(request):
        calls.append(1)
        return httpx.Response(
            status,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": usage(2),
            },
        )

    with httpx.Client(base_url=deepseek.URL, transport=httpx.MockTransport(send)) as client:
        gen = deepseek.Flash(tmp_path, client, PROFILE, "answer", stop)
        with pytest.raises(deepseek.Pause):
            gen("a")
        assert stop.is_set()
        with pytest.raises(deepseek.Pause):
            gen("b")
    assert len(calls) == 1 and not list(tmp_path.rglob("response.json"))


def test_key_on_second_line_only(tmp_path):
    path = tmp_path / "test-key"
    path.write_bytes(b"test-id\r\n  test-credential  \r\n")
    with deepseek.connect(path) as client:
        assert client.headers["authorization"] == "Bearer test-credential"
    for invalid in ("test-id", "test-id\n  \n", "test-id\nsecret\nextra"):
        path.write_text(invalid)
        with pytest.raises(deepseek.Pause):
            deepseek.connect(path)
