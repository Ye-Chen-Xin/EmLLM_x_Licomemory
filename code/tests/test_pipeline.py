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
    assert src["chunks"][0]["text"] == "A: 猫猫 Osaka work\nA: ok"
    assert src["hard"][0]["offset"] == src["hard"][1]["offset"]
    assert "🌿" in src["chunks"][1]["text"]
    save(tmp_path, "source", src, {}, {})
    assert len(replay(load(tmp_path))["events"]) == 2
    p = tmp_path / "manifest.json"
    p.write_text(p.read_text().replace("Osaka", "osaka"))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_errors():
    c = fixture()[0]["chunks"][0]
    assert memory.locate(c, dict(quote="猫", occurrence=1))["span"] == [4, 5]
    for e in [
        dict(quote="猫", occurrence=2),
        dict(quote="missing", occurrence=0),
        dict(quote="", occurrence=0),
    ]:
        with pytest.raises(ValueError):
            memory.locate(c, e)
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
        if "occurrence" in prompt:
            return validate(
                json.dumps(
                    dict(
                        entities=[
                            '("entity"|"A"|"person")',
                            '("entity"|"Osaka"|"location")',
                        ],
                        relationships=[
                            dict(
                                tuple='("relationship"|"2023/01/01"|"D1"|"A"|"Osaka"|"visited"|"9")',
                                evidence=[dict(quote="Osaka", occurrence=0)],
                            )
                        ],
                    )
                )
            )
        return validate(
            json.dumps(
                dict(
                    keys="Osaka",
                    context=dict(theme_1="travel", summary_1="A visited Osaka"),
                )
            )
        )

    facts = memory.extract(src, generate)
    source = dict(data=src, id=sha(src))
    rows = [
        dict(sid=s["sid"], text_hash=s["text_hash"], bounds=sorted({0, len(s["text"])}))
        for s in src["sessions"]
    ]
    rows[0]["bounds"][1:1] = [5, 11]
    seg = dict(parents=dict(source=source["id"]), data=rows)
    for i, partition in enumerate([None, seg]):
        events = replay(source, partition)
        sums = memory.summarize(events, generate)
        graph = asyncio.run(memory.build(src, events, facts, sums, conf, Fake()))
        assert len(graph["rels"]) == 1
        assert len(graph["rels"][0]["paths"]) == 2
        assert len(graph["memberships"]) == 2 + i * 2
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
        assert ans[0]["chunks"] == [0, 1]
        assert ans[0]["prompt"].count("猫猫") == 1
        assert qa.judge(ans, g, lambda _, fn: fn("yes"))[0]["recall"] == 1
    seg["parents"]["source"] = "wrong"
    with pytest.raises(ValueError):
        replay(source, seg)


def test_association():
    r = dict(
        oid="o1",
        session_time="2023/01/01",
        chunk_id=0,
        evidence=[dict(id="a", span=[0, 3]), dict(id="b", span=[6, 9])],
    )
    events = dict(memberships=[dict(chunk=0, event=str(a), span=[a, a + 3]) for a in (0, 3, 6)])
    paths = memory.paths_for(r, events)
    assert [p["session_id"] for p in paths] == ["0", "6"]
    assert all(p["partial_support"] for p in paths)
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
    assert len(ranked[0]["paths"]) == 2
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
