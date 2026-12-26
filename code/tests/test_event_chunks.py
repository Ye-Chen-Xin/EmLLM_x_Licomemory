from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lico_events import common as io
from lico_events import event_chunks, source
from lico_events.models import Generator
from scripts import event_chunk_queue as queue


@pytest.fixture
def example(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    cfg.update(output=str(tmp_path), models=str(tmp_path / "models"))
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    (Path(cfg["models"]) / cfg["memory"]["embedding"]).mkdir(parents=True)
    doc = {
        "conversation": {
            "session_1_date_time": "1:00 pm on 1 Jan, 2024",
            "session_1": [
                {"speaker": "Lin", "text": t, "dia_id": f"D1:{i + 1}"}
                for i, t in enumerate(["I visited Osaka.", 'I read "Perfect".', "Back in Osaka."])
            ],
        },
        "qa": [],
    }
    data, _, _ = source.prepare(doc, "c0")
    d = tmp_path / "c0"
    io.save(d / "source", "source", data, {}, {})
    src = io.load(d / "source")
    s = data["sessions"][0]
    cut = s["turns"][1]["span"][0] + 3
    seg = {
        "parents": {"source": src["id"]},
        "id": "post",
        "data": [
            {
                "sid": "D1",
                "text_hash": s["text_hash"],
                "bounds": [0, cut, len(s["text"])],
                "message_postprocess": {"event_ranges": [[0, 2], [1, 3]]},
            }
        ],
    }
    events = {"parents": {"source": src["id"], "segments": "post"}, "data": source.replay(src, seg)}
    return cfg, d, src, seg, events


def test_event_instead_of_turn_pair(example):
    _, _, src, seg, events = example
    corpus = event_chunks.event_chunks(src, seg, events)
    a, b = corpus["chunks"]
    assert corpus["session_ids"] == ["D1"]
    assert a["dia_ids"] == ["D1:1", "D1:2"] and b["dia_ids"] == ["D1:2", "D1:3"]
    assert a["event_ids"] == b["event_ids"] == ["D1"]
    assert a["source_event"] != b["source_event"]
    assert a["text"].endswith('Lin: I read "Perfect".') and b["text"].endswith("Back in Osaka.")
    events["data"]["events"][0]["text"] = "cut"
    with pytest.raises(ValueError, match="replay mismatch"):
        event_chunks.event_chunks(src, seg, events)


def test_summary_and_graph_provenance(example, monkeypatch):
    from base import embeddings
    from dataset.locomo import parse_date

    cfg, d, src, seg, events = example
    original = {"id": "old-sessions", "parents": {"source": src["id"]}, "data": source.replay(src)}
    summary = {
        "parents": {"source": src["id"], "events": "old-sessions"},
        "data": [
            {"session_id": "D1", "session_time": parse_date(src["data"]["sessions"][0]["time"])}
        ],
    }
    sessions = event_chunks.baseline_sessions(src, src, original, summary)
    other = deepcopy(src)
    other["data"]["sessions"][0]["turns"][0]["raw"]["text"] = "different"
    with pytest.raises(ValueError, match="baseline session mismatch"):
        event_chunks.baseline_sessions(src, other, original, summary)
    sid = io.save(d / "sessions", "events", sessions, {"source": src["id"]}, {})
    parents = {"source": src["id"], "events": sid}
    io.save(
        d / "summaries",
        "summaries",
        summary["data"],
        {**parents, "baseline_summaries": "saved"},
        {},
    )
    corpus = event_chunks.event_chunks(src, seg, events)
    calls = []
    gen = queue.EventGenerator({"id": "test", "max_tokens": 6144}, cfg, False, "extraction")

    def reply(messages, budget):
        calls.append(messages[0]["content"])
        assert budget == 6144
        return (
            (
                '("entity"|Lin|person)##("entity"|Osaka|location)##'
                '("relationship"|2024/01/01|D1|Lin|Osaka|visited|9)####END##'
            ),
            "stop",
            100,
            30,
        )

    monkeypatch.setattr(gen, "_generate_local", reply)

    class Embed:
        def __init__(self, conf):
            self.client = SimpleNamespace(encode=True)

        async def get_embeddings(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(embeddings, "EmbeddingManager", Embed)
    for name in ("v5", "v6"):
        p = d / name
        io.save(p / "chunks", "chunks", corpus, {**parents, "chunk_events": name}, {})
        assert queue.extract_one(cfg, "c0", p, gen)["skipped"] == []
        assert queue.build_one(cfg, "c0", p, 2)["summaries"] == 1
        graph = io.load(p / "graph")["data"]
        assert [r["event"] for r in graph["memberships"]] == ["D1"] * len(corpus["chunks"])
        assert graph["rels"][0]["chunk_ids"] == list(range(len(corpus["chunks"])))
        assert queue.progress(p / "facts") == (len(corpus["chunks"]), 0)
        assert queue.extract_one(cfg, "c0", p, gen)["chunks"] == len(corpus["chunks"])
        corpus["chunks"] = [{**corpus["chunks"][-1], "chunk_id": 0}]
    assert len(calls) == 2
    assert io.load(d / "v5/facts")["id"] != io.load(d / "v6/facts")["id"]


def test_adjust_budget_only_for_long_inputs(monkeypatch):
    gen = queue.EventGenerator({}, {}, False, "extraction")
    gen.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8192))
    gen.tok = SimpleNamespace(apply_chat_template=lambda size, **kw: range(size))
    monkeypatch.setattr(
        Generator, "_local_batch", lambda self, msgs, budget: [(m, budget) for m in msgs]
    )
    assert gen._local_batch([2048, 2181, 1000], 6144) == [(2048, 6144), (2181, 6011), (1000, 6144)]
    with pytest.raises(ValueError, match="prompt exceeds"):
        gen._local_batch([8192], 6144)
