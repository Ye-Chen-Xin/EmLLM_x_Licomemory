import asyncio
import json
import logging
import sys
from pathlib import Path

import pytest
import torch
import yaml

from lico_events import memory, qa
from lico_events.common import load, save, sha
from lico_events.segment import native, project, refine, score
from lico_events.source import prepare, replay

cfg = yaml.safe_load(Path("configs/server.yaml").read_text())
sys.path.insert(0, cfg["repos"]["lico"])
logging.disable(logging.CRITICAL)
torch.set_num_threads(1)


def fixture():
    raw = dict(
        session_1=[
            dict(speaker="A", text="猫猫 Osaka work", dia_id="D1:1"),
            dict(speaker="A", text="ok", dia_id="D1:2"),
        ],
        session_2=[],
        session_3=[dict(speaker="B", text="Osaka", dia_id="D3:1", blip_caption="🌿")],
    )
    return prepare(
        dict(
            conversation=raw,
            qa=[dict(question="Where?", answer="Osaka", evidence=["D1:1"], category=1)],
        ),
        "c0",
    )


def test_source(tmp_path):
    src, q, g = fixture()
    assert "answer" not in str(q) and "qa" not in src
    assert "chunks" not in src
    assert src["sessions"][0]["text"] == "A: 猫猫 Osaka work\nA: ok"
    assert src["hard"][0]["offset"] == src["hard"][1]["offset"]
    assert "🌿" in src["sessions"][2]["text"]
    save(tmp_path, "source", src, {}, {})
    assert len(replay(load(tmp_path))["events"]) == 2
    p = tmp_path / "manifest.json"
    p.write_text(p.read_text().replace("Osaka", "osaka"))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_errors():
    for x in ["", "yes no", "no."]:
        with pytest.raises(ValueError):
            qa.verdict(x)
    assert project([(0, 1), (0, 1), (1, 2)], 2, [1], 128)[0] == [0, 1, 2]


@pytest.mark.parametrize("n", [1, 4095, 4096, 4097, 8193, 16384, 16601])
def test_long(n):
    s = dict(text="x" * n, sid="D1", text_hash=sha("x" * n))

    def blocks():
        for i in range(0, n, 512):
            k = min(512, n - i)
            vals = [1.0] * k
            if not i:
                vals[0] = None
            if k > 10:
                vals[9] = 20.0
            yield i, vals, torch.ones(1, 2, 2, k, 2), max(0, i + k - 4096)

    params = dict(
        n_init=128,
        n_local=4096,
        max_block_size=128,
        min_block_size=8,
        surprisal_threshold_gamma=1.0,
    )
    rows = score(
        s,
        list(range(n)),
        [(i, i + 1) for i in range(n)],
        blocks(),
        native(cfg["repos"]["em"]),
        ["S", "SM", "SC"],
        params,
    )
    for row in rows.values():
        assert row["peak_side"] <= 1024
        assert sum(t["valid"] for t in row["tokens"]) == n - 1
        assert row["bounds"][0] == 0 and row["bounds"][-1] == n
        assert max(b - a for a, b in zip(row["bounds"], row["bounds"][1:])) <= 128


@pytest.mark.parametrize("metric", ["modularity", "conductance"])
def test_native(metric):
    lib = native(cfg["repos"]["em"])
    torch.manual_seed(1)
    k = torch.randn(1, 3, 2, 38, 4)
    A = torch.einsum("blhtd,blhTd->btT", k, k)[0]
    torch.testing.assert_close(
        A, sum(h @ h.T for layer in k[0] for h in layer), atol=1e-6, rtol=1e-5
    )
    cuts, scores = refine(lib, k, [12, 25], 3, metric, 4)
    assert cuts == lib.events_with_similarity_adjustment(
        torch.tensor([12, 25]), A, metric, 4, torch.tensor(3)
    )
    assert scores and scores[0]["last"] == 15
    if metric == "modularity":
        with pytest.raises(ValueError):
            refine(lib, torch.zeros_like(k), [12], 3, metric, 4)


def test_pair(tmp_path):
    from base.embeddings import EmbeddingManager

    class Fake(EmbeddingManager):
        def __init__(self):
            self.device = torch.device("cpu")

        async def get_embeddings(self, texts, need_tensor=False):
            v = [[1.0, 0.0] for t in texts]
            return torch.tensor(v) if need_tensor else v

    src, q, g = fixture()
    conf = memory.native_config(cfg)

    def generate(prompt, validate):
        if "##END##" in prompt:
            assert "occurrence" not in prompt
            return validate(
                '("entity"|A|person)##("entity"|Osaka|location)##'
                '("relationship"|2023/01/01|D1|A|Osaka|visited|9)##'
                '("relationship"|2023/01/01|D1|A|Osaka|worked in|8)####END##'
            )
        return validate(
            json.dumps(
                dict(
                    keys="Osaka",
                    context=dict(theme_1="travel", summary_1="A visited Osaka"),
                )
            )
        )

    source = dict(data=src, id=sha(src))
    rows = [
        dict(sid=s["sid"], text_hash=s["text_hash"], bounds=sorted({0, len(s["text"])}))
        for s in src["sessions"]
    ]
    rows[0]["bounds"][1:1] = [src["sessions"][0]["turns"][0]["span"][1]]
    seg = dict(parents=dict(source=source["id"]), data=rows)
    for i, partition in enumerate([None, seg]):
        events = replay(source, partition, whole_messages=partition is not None)
        docs = memory.session_documents(src, events, original=partition is None)
        sums = memory.summarize(docs, generate)
        corpus = memory.chunk_sessions(src, docs)
        facts = memory.extract(corpus, generate)
        graph = asyncio.run(memory.build(corpus, facts, sums, conf, Fake()))
        assert [c["session_id"] for c in graph["chunks"]] == ["D1", "D3"]
        assert len(facts) == 2 and "facts" not in graph
        for item in [*graph["rels"], *dict(graph["nodes"]).values()]:
            assert item["session_ids"] == corpus["session_ids"]
            assert item["session_id"] is None
            assert item["chunk_ids"] == [0, 1]
            assert [(p["chunk_id"], p["session_id"]) for p in item["paths"]] == [
                (m["chunk"], m["event"]) for m in graph["memberships"]
            ]
        assert [m["chunk"] for m in graph["memberships"]] == [0] * (1 + i) + [1]
        assert [m["event"] for m in graph["memberships"]] == corpus["session_ids"]
        if i:
            a, b = graph["rels"][0]["paths"][:2]
            assert a["oid"] == b["oid"] and a["chunk_id"] == b["chunk_id"] == 0
        assert [p["session_id"] for p in graph["rels"][0]["paths"]] == corpus["session_ids"]
        assert len(graph["rels"]) == 2
        assert all(len(rel["paths"]) == 2 + i for rel in graph["rels"])
        assert len(graph["memberships"]) == 2 + i
        p = tmp_path / str(i)
        save(p, "graph", graph, {}, {})
        ans = asyncio.run(
            qa.query(
                load(p)["data"],
                q,
                conf,
                Fake(),
                lambda _: '("entity"|"A"|"person")',
                lambda _: "Osaka",
            )
        )
        assert {t["relation"] for t in ans[0]["candidates"]} == {"visited", "worked in"}
        assert ans[0]["chunks"] == [0, 1]
        assert all(t["session_ids"] == corpus["session_ids"] for t in ans[0]["candidates"])
        if i:
            from query.triple_reranker import TripleReranker

            lookup = {(r["src"], r["tgt"], r["relation"]): r for r in graph["rels"]}
            for eid in corpus["session_ids"][:2]:
                ranked = qa.rank(TripleReranker(conf), ans[0]["candidates"], lookup, {eid: 1}, "")
                assert ranked and all(t["session_id"] == eid for t in ranked)
                assert all(t["chunk_id"] == 0 and t["chunk_ids"] == [0, 1] for t in ranked)
                assert all(t["session_ids"] == corpus["session_ids"] for t in ranked)
        assert not ans[0]["fallbacks"]

        class Broken(Fake):
            async def get_embeddings(self, texts, need_tensor=False):
                raise RuntimeError("simulated outage")

        fallback = asyncio.run(
            qa.query(
                load(p)["data"],
                q,
                conf,
                Broken(),
                lambda _: '("entity"|Osaka|location)',
                lambda _: "Osaka",
            )
        )[0]
        assert fallback["entities"][0]["name"] == "Osaka"
        assert fallback["fallbacks"] == [
            "entity_string",
            "triple_entity_bonus",
            "summary_incomplete",
        ]
        assert fallback["chunks"] == [0, 1]
        assert ans[0]["prompt"].count("猫猫") == 1
        assert qa.judge(ans, g, lambda _, fn: fn("yes"))[0]["recall"] == 1
    seg["parents"]["source"] = "wrong"
    with pytest.raises(ValueError):
        replay(source, seg)


def test_multiple_sources():
    paths = [
        dict(oid=str(i), timestamp="2023/01/01", chunk_id=i, session_id=str(i)) for i in (0, 3, 6)
    ]
    from query.triple_reranker import TripleReranker

    ranker = TripleReranker(memory.native_config(cfg))
    t = dict(
        src="A",
        tgt="B",
        relation="met",
        session_id="0",
        timestamp="2023/01/01",
        similarity_score=0.5,
        final_score=0.7,
    )
    base = [dict(t)]
    scores = {"0": 0.8, "6": 0.3}
    ranker._apply_cognirank(base, scores, "2023/01/05")
    ranked = qa.rank(ranker, [t], {("A", "B", "met"): dict(paths=paths * 2)}, scores, "2023/01/05")
    assert len(ranked[0]["paths"]) == 3
    assert ranked[0]["reranked_score"] == pytest.approx(base[0]["reranked_score"])


def test_guard(tmp_path):
    from lico_events.models import Generator, reserve

    settings = dict(cfg, output=str(tmp_path))
    with pytest.raises(ValueError):
        Generator(cfg["profiles"]["gpt"], settings, False, "judge")("x")
    settings["runtime"] = dict(cfg["runtime"], max_requests=1, max_usd=1)
    profile = {"usd_per_million": [1, 1]}
    reserve(settings, profile, "x", 128)
    with pytest.raises(ValueError):
        reserve(settings, profile, "x", 128)


def test_report(tmp_path):
    from lico_events.report import report

    roots = []
    for n in ("E0", "E1-M"):
        p = tmp_path / n
        roots.append(str(p))
        save(
            p / "judge",
            "judges",
            [dict(qid="q", question="<script>", correct=True, category=1, recall=None, f1=0.5)],
            dict(gold="g"),
            {},
        )
    report(roots, tmp_path)
    assert "<script>" not in (tmp_path / "index.html").read_text()
    assert json.loads((tmp_path / "metrics.json").read_bytes())[0]["all"]["recall_n"] == 0


@pytest.mark.parametrize("peak", [16, 23])
def test_first_event_guard(peak):
    params = dict(
        n_init=8,
        n_local=256,
        min_block_size=5,
        max_block_size=128,
        first_event_min_tokens=16,
        surprisal_threshold_gamma=3.0,
    )
    loss = [None] + [1.0] * 63
    loss[2] = loss[peak] = 15.0
    blocks = [
        (0, loss, torch.ones(1, 1, 1, 64, 2), 0),
        (64, [15.0] + [1.0] * 63, torch.ones(1, 1, 1, 64, 2), 0),
    ]
    rows = score(
        dict(sid="D1", text="a" * 128, text_hash="test"),
        list(range(128)),
        [(i, i + 1) for i in range(128)],
        blocks,
        native(cfg["repos"]["em"]),
        ["S", "SM", "SC"],
        params,
    )
    for mode, r in rows.items():
        assert r["tokens"][2]["above_threshold"] and not r["tokens"][2]["candidate"]
        assert r["initial"] == [peak, 64]
        assert 16 <= r["bounds"][1] <= peak
        if mode == "SM":
            assert r["bounds"][1] == 16
        if mode == "S":
            assert r["bounds"][1] == peak
        assert r["refined"][1] == 64


def test_native_pairing_survives_event_boundaries():
    from prompt.summary_prompt import SUMMARY_PROMPT

    turns = [
        dict(speaker="Lin", text=text, dia_id=f"D1:{i + 1}")
        for i, text in enumerate(["first", "second", 'a "quoted" word', "four", "five", "six"])
    ]
    src, _, _ = prepare(dict(conversation=dict(session_1=turns), qa=[]), "c0")
    source = dict(id=sha(src), data=src)
    session = src["sessions"][0]
    start, end = session["turns"][2]["span"]

    def split(cut, whole=True):
        row = dict(sid="D1", text_hash=session["text_hash"], bounds=[0, cut, len(session["text"])])
        return replay(
            source, dict(parents=dict(source=source["id"]), data=[row]), whole_messages=whole
        )

    baseline = memory.chunk_sessions(
        src, memory.session_documents(src, replay(source), original=True)
    )
    assert [c["dia_ids"] for c in baseline["chunks"]] == [
        ["D1:1", "D1:2"],
        ["D1:3", "D1:4"],
        ["D1:5", "D1:6"],
    ]
    assert baseline["session_ids"] == ["D1"]
    events = split(end)
    docs = memory.session_documents(src, events)
    prompts = []

    def generate(prompt, validate):
        prompts.append(prompt)
        return validate(json.dumps(dict(keys="k", context=dict(theme_1="t", summary_1="s"))))

    summaries = memory.summarize(docs, generate)
    assert len(prompts) == 2
    assert all(d["context"] in p for d, p in zip(docs, prompts))
    assert prompts[0].startswith(SUMMARY_PROMPT[:20])
    assert 'a "quoted" word' in prompts[0] and "four" not in docs[0]["context"]
    corpus = memory.chunk_sessions(src, docs)
    chunks = corpus["chunks"]
    assert [c["dia_ids"] for c in chunks] == [c["dia_ids"] for c in baseline["chunks"]]
    assert chunks[1]["text"] == 'Lin: a "quoted" word\nLin: four'
    assert [c["chunk_id"] for c in chunks] == [0, 1, 2]
    a, b = [s["session_id"] for s in summaries]
    assert [c["event_ids"] for c in chunks] == [[a], [a, b], [b]]
    assert all(c["session_id"] == "D1" for c in chunks)
    prompts.clear()
    memory.extract(corpus, lambda prompt, parse: (prompts.append(prompt), parse("##END##"))[1])
    for c, prompt in zip(chunks, prompts, strict=True):
        assert json.dumps({k: c[k] for k in ["text", "session_time", "session_id"]}) in prompt

    shared = memory.chunk_sessions(src, memory.session_documents(src, split(start + 1)))["chunks"]
    assert shared[1]["dia_ids"] == ["D1:3", "D1:4"]
    assert [len(c["event_ids"]) for c in shared] == [1, 2, 1]
    assert [c["text"] for c in shared] == [c["text"] for c in chunks]
    with pytest.raises(ValueError, match="missing or duplicate message"):
        memory.chunk_sessions(src, docs[:1])
    with pytest.raises(ValueError, match="complete event messages"):
        memory.session_documents(src, split(start + 1, False))
