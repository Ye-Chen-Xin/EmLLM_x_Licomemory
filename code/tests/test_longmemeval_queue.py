import json
from pathlib import Path

import pytest
import yaml

from lico_events import common as io
from lico_events import longmemeval as lm
from lico_events.models import ExtractionExhausted, InvalidSummary
from scripts import longmemeval_queue as runner


@pytest.fixture
def history(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("../documents/LiCoMemory-main").resolve()))
    messages = [
        {"role": "assistant", "content": "Welcome"},
        {"role": "user", "content": 'I like "war and peace".', "has_answer": True},
        {"role": "assistant", "content": "Read on."},
        {"role": "user", "content": "Next?"},
        {"role": "user", "content": "Another question."},
    ]
    row = dict(
        haystack_sessions=[messages, messages],
        haystack_dates=["2023/01/01 (Sun) 09:51", "2023/02/01 (Wed) 10:41"],
        haystack_session_ids=["session", "session"],
        question="Question?",
        answer="held out",
        question_id="Q",
        answer_session_ids=["session"],
        question_date="2023/03/01 (Wed) 19:36",
        question_type="single-session-user",
    )
    source, questions, gold = lm.prepare(row, "c0")
    assert questions[0]["time"] == row["question_date"] and gold[0]["answer"] == "held out"
    assert "has_answer" not in json.dumps(source) and "held out" not in json.dumps(source)
    return source


class FakeModel:
    workers = 2

    def __call__(self, prompt, validate, **kwargs):
        if "summary_attempt" in kwargs:
            return validate('{"keys":"book","context":{"theme_1":"book","summary_1":"read"}}')
        assert "User and Assistant MUST" in prompt
        return validate(
            '("entity"|User|person)##("entity"|Book|object)##'
            '("relationship"|BAD|BAD|User|Book|likes|9)##END##'
        )


def test_original_session_pipeline(history, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    docs = lm.documents(history)
    assert len(docs) == 1 and docs[0]["session_time"] == "2023/01/01"
    corpus = lm.chunk_sessions(history)
    chunks = corpus["chunks"]
    assert len(chunks) == 8
    assert chunks[1]["text"] == 'User: I like "war and peace".\nAssistant: Read on.'
    assert chunks[4]["session_time"] == "2023/02/01"
    assert len({mid for c in chunks for mid in c["dia_ids"]}) == 10
    folder = tmp_path / "c0"
    source = io.save(folder / "source", "source", history, {}, {})
    io.save(folder / "chunks", "chunks", corpus, dict(source=source), {})
    job = dict(cid="c0", source=source, summaries=1, chunks=8)
    handles = FakeModel(), lambda prompt: True
    for stage in ["summaries", "facts"]:
        runner.process(stage, job, {}, handles)
        assert runner.process(stage, job, {}, None)["reused"]
    facts = io.load(folder / "facts")["data"]
    assert facts[4]["relationships"][0]["session_time"] == "2023/02/01"
    assert facts[4]["relationships"][0]["session_id"] == "session"

    class Embeddings:
        async def get_embeddings(self, texts):
            return [[0.1, 0.2] for _ in texts]

    conf = lm.memory.native_config(yaml.safe_load(Path("configs/server.yaml").read_text()))
    conf.data_type = "LongmemEval"
    stats = runner.process("graph", job, dict(dimension=2), (conf, Embeddings()))
    assert stats["relationships"] == 1 and stats["entities"] == 2
    graph = io.load(folder / "graph")["data"]
    assert graph["rels"][0]["chunk_ids"] == list(range(8))
    assert len(graph["memberships"]) == 8


def test_overflow_preserves_text_and_original_chunk(history):
    class Capture(FakeModel):
        workers = 1

        def __init__(self):
            self.calls = []

        def __call__(self, prompt, validate, **kwargs):
            assert len(prompt) <= 6000
            self.calls.append(prompt)
            return super().__call__(prompt, validate, **kwargs)

    model = Capture()

    def fits(prompt):
        return len(prompt) <= 6000

    doc = lm.documents(history)[0]
    doc["context"] = "quoted {summary} and {text} 📝 " * 500
    rows, stats = lm.summarize([doc], model, fits)
    assert len(rows) == 1 and stats["windows"] > 1 and stats["fallbacks"] == 0
    assert all(
        "Existing Summary:" in prompt and '"summary_1": "read"' in prompt
        for prompt in model.calls[1:]
    )
    assert (
        "".join(doc["context"][r["start"] : r["end"]] for r in stats["records"]) == doc["context"]
    )
    chunk = lm.chunk_sessions(history)["chunks"][1]
    chunk["text"] = "User: " + "hi\n" * 4000
    rows, stats = lm.extract([chunk], model, fits, "test")
    assert len(rows) == 1 and stats["windows"] > 1
    assert "".join(chunk["text"][i:j] for i, j in stats["split_chunks"]["1"]) == chunk["text"]
    assert len({r["oid"] for r in rows[0]["relationships"]}) == stats["windows"]
    assert {r["chunk_id"] for r in rows[0]["relationships"]} == {1}


def test_failed_attempts_are_bounded(history):
    class Failure(FakeModel):
        workers = 1
        attempts = []

        def __call__(self, prompt, validate, **kwargs):
            if "summary_attempt" in kwargs:
                self.attempts.append(kwargs["summary_attempt"])
                raise InvalidSummary("bad")
            if "Welcome" in prompt:
                raise ExtractionExhausted("bad", "key")
            return super().__call__(prompt, validate, **kwargs)

    model = Failure()
    _, stats = lm.summarize(lm.documents(history), model, lambda _: True)
    assert model.attempts == [0, 1, 2] and stats["fallbacks"] == 1
    rows, stats = lm.extract(lm.chunk_sessions(history)["chunks"], model, lambda _: True, "test")
    assert stats["skipped"] == [0, 4] and rows[-1]["relationships"]
