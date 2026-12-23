import json
from pathlib import Path

import httpx
import pytest
import yaml
from openai import OpenAI

from lico_events import common as io
from lico_events import ecnu, qa
from scripts import judge_queue as queue


def test_ecnu_verdict_validation_and_reuse(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    root = tmp_path / "v" / "locomo10" / "message" / "em_llm"
    folder = tmp_path / "run"
    calls = []

    def send(request):
        data = json.loads(request.content)
        prompt = data["messages"][0]["content"]
        assert "PRIVATE_GRAPH" not in prompt
        assert qa.ADVERSARIAL_REFERENCE in prompt and "DISTRACTOR" not in prompt
        assert data["max_tokens"] == 10 and data["temperature"] == 0
        calls.append(prompt)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "wrong format" if len(calls) == 1 else "Yes\n",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 1, "total_tokens": 111},
            },
        )

    question = {"question": "When?", "qid": "c0:0"}
    gold = {**question, "category": 5, "answer": "DISTRACTOR", "evidence": ["D1:2"]}
    parents = {"questions": "q"}
    io.save(root / "c0" / "gold", "gold", [gold], parents, {})
    with OpenAI(
        api_key="fake",
        base_url=ecnu.URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(send)),
    ) as client:
        gen = ecnu.ChatECNU(
            root,
            client,
            {"max_tokens": 10, "temperature": 0},
            "judge",
            ecnu.CreditBudget(folder, 5),
        )
        for i, g in enumerate(queue.GROUPS[:2]):
            dest = queue.paths(root, g, "c0")[2]
            answer = {
                **question,
                "response": "Not mentioned",
                "prompt": "PRIVATE_GRAPH",
                "dia_ids": ["D1:2"] if i == 0 else [],
            }
            io.save(dest / "answers-ecnu-max", "answers", [answer], parents, {})
            args = (root, g, "c0", gen, {}, 2, folder)
            records, failed = queue.conversation(*args)
            assert not failed and records[0]["correct"] is True and records[0]["recall"] == 1 - i
            assert queue.metrics(records)["all"]["accuracy"] == 1
            assert queue.conversation(*args) == (records, [])
            with pytest.raises(ValueError, match="stale"):
                queue.conversation(root, g, "c0", gen, {"changed": True}, 2, folder)
    assert len(calls) == 2
    assert json.loads((folder / "credits.json").read_bytes())["requests"] == 2


def test_flash_judge_uses_flash_answers_and_retries(tmp_path, monkeypatch):
    from threading import Event

    from lico_events import deepseek

    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    root = tmp_path / "v" / "locomo10" / "fixed512" / "em_llm-g3.5"
    folder = tmp_path / "scores"
    calls = []

    def send(request):
        body = json.loads(request.content)
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert body["model"] == "deepseek-flash" and body["thinking"] == {"type": "disabled"}
        assert body["temperature"] == 0.0 and body["max_tokens"] == 10
        prompt = body["messages"][0]["content"]
        assert "PRIVATE_GRAPH" not in prompt and qa.ADVERSARIAL_REFERENCE in prompt
        calls.append(prompt)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "unclear" if len(calls) == 1 else "Yes\n"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 1},
            },
        )

    q = {"qid": "c0:1", "question": "When?"}
    ref = {**q, "category": 5, "evidence": []}
    answer = {**q, "response": "Unknown", "prompt": "PRIVATE_GRAPH", "dia_ids": []}
    parents = {"questions": "questions-id"}
    io.save(root / "c0/gold", "gold", [ref], parents, {})
    model = {
        "id": deepseek.MODEL,
        "base_url": deepseek.URL,
        "thinking": "disabled",
        "temperature": 0.0,
        "max_tokens": 10,
    }
    meta = {"profiles": {"judge": model}}
    with httpx.Client(base_url=deepseek.URL, transport=httpx.MockTransport(send)) as client:
        gen = deepseek.Flash(folder, client, model, "judge", Event())
        for group in ("original", "v5"):
            dest = queue.paths(root, group, "c0")[2]
            io.save(
                dest / "answers-deepseek-flash",
                "answers",
                [answer],
                parents,
                {"profiles": {"answer": model}},
            )
            rows, failures = queue.conversation(root, group, "c0", gen, meta, 64, folder)
            assert rows[0]["correct"] and not failures
            assert io.load(dest / "judge-deepseek-flash", "judges")["data"] == rows
            assert not (dest / "judge-ecnu-max").exists()
    assert len(calls) == 2
    assert json.loads((folder / "usage.json").read_bytes())["judge_requests"] == 2
