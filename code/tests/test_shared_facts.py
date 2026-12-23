from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
import yaml

from lico_events import memory, models
from lico_events.__main__ import run
from lico_events.common import load, save
from lico_events.report import report


@pytest.fixture
def pair(tmp_path, monkeypatch):
    cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
    cfg.update(output=str(tmp_path), models=str(tmp_path / "models"))
    model = cfg["profiles"][cfg["memory"]["extraction"]]
    for name in (model["id"], cfg["memory"]["embedding"]):
        (Path(cfg["models"]) / name).mkdir(parents=True)
    monkeypatch.syspath_prepend(cfg["repos"]["lico"])
    source = tmp_path / "source"
    source_id = save(source, "source", {}, {}, {})
    facts = tmp_path / "facts"

    def group(name, ids, text="Lin: I visited Osaka."):
        d = tmp_path / name
        event_id = save(d / "events", "events", {}, dict(source=source_id), {})
        chunk = dict(
            chunk_id=0,
            text=text,
            dia_ids=["D1:1"],
            session_time="2024/01/01",
            session_id="D1",
            event_ids=ids,
        )
        save(
            d / "chunks",
            "chunks",
            dict(chunks=[chunk], session_ids=ids),
            dict(source=source_id, events=event_id),
            {},
        )
        save(
            d / "summaries",
            "summaries",
            [dict(session_id=i) for i in ids],
            dict(source=source_id, events=event_id),
            {},
        )
        return SimpleNamespace(
            stage="extract",
            chunks=d / "chunks",
            events=d / "events",
            source=source,
            summaries=d / "summaries",
            profile=None,
            resume=True,
            allow_paid=False,
            facts=facts,
        )

    return cfg, group("baseline", ["D1"]), group("events", ["A", "B"]), group


def test_concurrent_sharing_and_separate_graphs(pair, monkeypatch, tmp_path):
    from base import embeddings

    cfg, baseline, events, _ = pair
    calls = []
    start = Barrier(2, timeout=10)

    class FakeGenerator:
        workers = 1

        def __init__(self, profile, cfg, paid, role):
            calls.append(role)

        def __call__(self, prompt, parse):
            assert '"session_id": "D1"' in prompt
            return parse(
                '("entity"|Lin|person)##("entity"|Osaka|location)##'
                '("relationship"|2024/01/01|D1|Lin|Osaka|visited|9)####END##'
            )

    class FakeEmbeddings:
        def __init__(self, conf):
            self.client = SimpleNamespace(encode=True)

        async def get_embeddings(self, texts):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(models, "Generator", FakeGenerator)
    monkeypatch.setattr(embeddings, "EmbeddingManager", FakeEmbeddings)

    def extract(args):
        start.wait()
        return run(args, cfg, args.facts)

    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(extract, [baseline, events]))
    facts = load(baseline.facts, "facts")
    assert ids == [facts["id"]] * 2
    assert calls == ["extraction"]
    assert facts["data"][0]["relationships"][0]["session_id"] == "D1"
    assert "events" not in facts["parents"]
    roots = []
    for args, expected in [(baseline, ["D1"]), (events, ["A", "B"])]:
        d = args.chunks.parent
        args.stage = "build"
        run(args, cfg, d / "graph")
        graph = load(d / "graph")
        assert graph["parents"]["facts"] == facts["id"]
        assert graph["parents"]["chunks"] == load(args.chunks)["id"]
        assert "facts" not in graph["data"]
        (rel,) = graph["data"]["rels"]
        assert rel["session_ids"] == expected
        assert [(p["session_id"], p["chunk_id"]) for p in rel["paths"]] == [
            (sid, 0) for sid in expected
        ]
        assert all(node["session_ids"] == expected for _, node in graph["data"]["nodes"])
        save(d / "judge", "judges", [], dict(gold="gold"), {})
        roots.append(str(d))
    assert load(events.facts) == facts
    report(roots, tmp_path, events.facts)
    assert (tmp_path / "index.html").read_text().count("实体关系抽取结果") == 1


def test_incomplete_retry_and_wrong_inputs(pair, monkeypatch):
    cfg, baseline, events, group = pair
    facts = baseline.facts
    # Simulate interruption after writing some data, before publishing the marker.
    facts.mkdir()
    (facts / "manifest.json").write_text("unfinished")
    monkeypatch.setattr(memory, "extract", lambda *a: [])
    with pytest.raises(ValueError, match="fact coverage"):
        run(baseline, cfg, facts)
    assert not (facts / "_SUCCESS").exists()

    def complete(corpus, gen, workers):
        assert "event_ids" not in corpus["chunks"][0]
        return [dict(chunk=0, session_id="D1", entities=[], relationships=[])]

    monkeypatch.setattr(memory, "extract", complete)
    key = run(events, cfg, facts)
    monkeypatch.setattr(models, "Generator", lambda *a: pytest.fail("unexpected inference"))
    baseline.resume = False
    assert run(baseline, cfg, facts) == key
    wrong = group("changed", ["A"], "other text")
    with pytest.raises(ValueError, match="different original chunks"):
        run(wrong, cfg, facts)
    wrong.stage = "build"
    with pytest.raises(ValueError, match="wrong chunk extraction"):
        run(wrong, cfg, facts.parent / "other-graph")
    cfg["profiles"][cfg["memory"]["extraction"]]["temperature"] = 0.5
    with pytest.raises(ValueError, match="different extraction configuration"):
        run(events, cfg, facts)
    assert load(facts)["id"] == key
    path = facts / "manifest.json"
    path.write_text(path.read_text().replace('"chunk":0', '"chunk":1'))
    with pytest.raises(ValueError, match="invalid facts manifest"):
        run(events, cfg, facts)
