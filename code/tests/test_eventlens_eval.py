"""Exercise the EventLens retrieval/answer/judge handoff without external calls."""

import json
import threading
import time
from collections import Counter
from pathlib import Path

import httpx
import pytest
import yaml
from openai import OpenAI

from lico_events import common as io
from scripts import eventlens_eval as queue


def test_two_layouts_and_resume(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_bytes())
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    roots = {v: tmp_path / v / queue.GROUP for v in ("347", "447")}
    monkeypatch.setattr(queue, "ROOTS", roots)
    monkeypatch.setattr(queue, "RUN", tmp_path / "run")
    profile = queue.query_queue.profile(cfg)
    cid = "c0"
    items = [{"qid": f"c0:{i}", "question": f"Question {i}?", "time": ""} for i in range(9)]
    for k, root in roots.items():
        d = queue.target(root, cid)
        graph = io.save(d / "graph", "graph", {}, {}, {})
        qs = io.save(root / cid / "questions", "questions", items, {}, {})
        io.save(
            root / cid / "gold",
            "gold",
            [dict(row, category=1, answer="reference-only", evidence=["D1:1"]) for row in items],
            {"questions": qs},
            {},
        )
        io.save(
            d / "retrieval-ecnu-max",
            "retrieval",
            [
                dict(row, prompt=f"retrieved-only {k} {i}", dia_ids=["D1:1"])
                for i, row in enumerate(items)
            ],
            {"graph": graph, "questions": qs},
            {"batch_size": 9, "profiles": {"query": profile}},
        )
    lock = threading.Lock()
    calls = Counter()
    active = peak = 0

    def send(request):
        nonlocal active, peak
        params = json.loads(request.content)
        assert str(request.url) == queue.ecnu.URL + "/chat/completions"
        assert params["model"] == "ecnu-max"
        prompt = params["messages"][0]["content"]
        judge = params["max_tokens"] == 10
        assert ("reference-only" in prompt) == judge
        assert ("retrieved-only" in prompt) != judge
        with lock:
            calls["judge" if judge else "qa"] += 1
            active += 1
            peak = max(active, peak)
        time.sleep(0.012)
        with lock:
            active -= 1
        content = "yes" if judge else "response " + prompt.split(" ", 1)[1]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 2, "total_tokens": 102},
            },
        )

    with OpenAI(
        api_key="mock",
        base_url=queue.ecnu.URL,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(send)),
    ) as client:
        for repeat in range(2):
            for phase in ("qa", "judge"):
                queue.process(phase, client, cfg, {cid: 9}, tmp_path / f"{phase}-{repeat}")
            assert calls == {"qa": 18, "judge": 18}
            assert peak == 3
        metrics = json.loads((queue.RUN / "metrics.json").read_bytes())
        for name, root in roots.items():
            dest = queue.target(root, cid)
            answers = io.load(dest / "answers-ecnu-max", "answers")
            judges = io.load(dest / "judge-ecnu-max", "judges")
            assert judges["parents"]["answers"] == answers["id"]
            assert all(r["correct"] and r["recall"] == 1 for r in judges["data"])
            assert metrics[name]["all"]["total"] == len(items)
        (queue.target(roots["347"], cid) / "graph/_SUCCESS").write_text("updated")
        with pytest.raises(ValueError, match="inconsistent retrieval"):
            queue.process("qa", client, cfg, {cid: 9}, tmp_path / "changed")
        assert calls == {"qa": 18, "judge": 18}
