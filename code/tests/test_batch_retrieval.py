import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from lico_events import common as io
from lico_events.batch_retrieval import BatchIndex
from scripts import query_queue as queue


class Embeddings:
    device = "cpu"

    def __init__(self):
        self.client = self
        self.calls = []

    def encode(self, texts, **options):
        assert options["batch_size"] == 32
        self.calls.append(texts)
        return torch.tensor([[0.0, 1.0] if t == "b" else [1.0, 0.0] for t in texts])

    def transfer_to_tensor(self, rows):
        return torch.tensor(rows)

    def cosine_similarity_tensor(self, left, right):
        return left @ right.T


def test_keys_repeated_in_score_but_encoded_once():
    graph = {
        "summaries": [
            {"session_id": "x", "keys": " A, a, b"},
            {"session_id": "y", "keys": "a, B"},
            {"session_id": "z", "keys": ""},
        ],
        "nodes": [
            ["p", {"entity_name": "p", "embedding": [1.0, 0.0]}],
            ["q", {"entity_name": "q", "embedding": [1.0, 0.0]}],
        ],
        "rels": [{"embedding": [1.0, 0.0]}, {"embedding": [0.0, 1.0]}],
    }
    embed = Embeddings()
    idx = BatchIndex(embed, graph, [{"question": "what?"}, {"question": "where?"}])
    assert embed.calls == [["a", "b", "what?", "where?"]]
    assert [r["name"] for r in idx.similar_entities("what?", [], 2)] == ["p", "q"]
    expected = {"x": 2 / 3, "y": 0.5, "z": 0}
    for _ in range(2):
        scores, chosen = idx.summary_scores("what?", ["A"], 1)
        assert scores == expected and chosen == graph["summaries"][:1]
    assert idx.summary_scores("what?", [], 1)[0] == expected
    assert idx.summary_scores("?", [], 1)[1] == graph["summaries"][:1]
    assert torch.equal(
        idx.transfer_to_tensor([r["embedding"] for r in graph["rels"][::-1]]),
        torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    )
    assert all(n == 1 for n in Counter(t for batch in embed.calls for t in batch).values())


def test_previous_flash_rows_do_not_call_model_twice(tmp_path, monkeypatch):
    root = tmp_path / "v" / "locomo10" / "fixed512" / "em_llm"
    target = queue.paths(root, "v5", "c0")[2]
    items = [{"qid": f"c0:{i}", "question": str(i), "time": ""} for i in range(4)]
    parents = {"source": "src"}
    io.save(root / "c0/questions", "questions", items, parents, {})
    io.save(
        target / "graph",
        "graph",
        {"summaries": [], "nodes": [], "rels": []},
        parents,
        {"embedding": "bge"},
    )
    prior = {
        "profiles": {"answer": {"id": "deepseek-flash"}},
        "code": "old",
        "embedding": "bge",
        "ranking": "weighted",
    }
    current = dict(prior, code="new", batch_size=32)
    calls = []

    async def answer(graph, questions, conf, embed, *args, **kwargs):
        calls.append((questions[0]["qid"], isinstance(embed, BatchIndex)))
        return [{**questions[0], "response": "ok", "fallbacks": []}]

    monkeypatch.setattr(queue.qa, "query", answer)
    with ThreadPoolExecutor(2) as pool:
        args = (root, "v5", "c0", (None, Embeddings(), (None, None)))
        assert queue.conversation(*args, prior, tmp_path, pool, 2)["done"] == 2
        assert (
            queue.conversation(*args, current, tmp_path, pool, None, prior_meta=prior)[
                "previous_rows"
            ]
            == 2
        )
        assert queue.conversation(*args, current, tmp_path, pool, None, prior_meta=prior)["reused"]
        assert sorted(calls) == [(q["qid"], i >= 2) for i, q in enumerate(items)]
        folder = target / "answers-deepseek-flash"
        assert json.loads((folder / "resumed.json").read_text())["qids"] == ["c0:0", "c0:1"]
        assert len(io.load(folder, "answers")["data"]) == 4
        with pytest.raises(ValueError, match="stale output"):
            queue.conversation(
                *args, dict(current, ranking="changed"), tmp_path, pool, None, prior_meta=prior
            )
