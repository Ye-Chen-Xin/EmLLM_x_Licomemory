import pytest
import torch

from lico_events.segment import bidirectional, native

lib = native("../documents/EM-LLM-model-main")


@pytest.mark.parametrize("metric", ["modularity", "conductance"])
@pytest.mark.parametrize("boundary", [48, 64, 80])
def test_both_endpoints_and_original(metric, boundary):
    labels = torch.arange(96) >= boundary
    graph = (labels[:, None] == labels[None, :]).float()
    cuts, trace = bidirectional(lib, graph, [64], 0, metric, 8, 16, 16)
    assert cuts == [boundary]
    assert trace[0]["subgraph"] == [0, 96]
    assert len(trace[0]["scores"]) == 33


@pytest.mark.parametrize("metric", ["modularity", "conductance"])
def test_same_subgraph(metric):
    keys = torch.randn(256, 12, generator=torch.Generator().manual_seed(123))
    graphs = [keys[:n] @ keys[:n].T for n in (128, 256)]
    a, b = [bidirectional(lib, g, [64], 0, metric, 8, 16, 16) for g in graphs]
    assert a[0] == b[0]
    assert a[1][0]["scores"] == pytest.approx(b[1][0]["scores"], abs=1e-6, rel=1e-5)


def test_buffer_and_ties():
    cuts, trace = bidirectional(
        lib, torch.ones(128, 128), [3, 19, 27, 60, 95], 32, "modularity", 8, 16, 0
    )
    assert cuts == [3, 19, 27, 60, 95]
    assert trace[0]["first"] == 0 and trace[1]["last"] == 20
    assert trace[-1]["last"] == 96


@pytest.mark.parametrize("boundary", [64, 128])
def test_radius_32(boundary):
    labels = torch.arange(192) >= boundary
    graph = (labels[:, None] == labels[None, :]).float()
    cuts, trace = bidirectional(lib, graph, [96], 0, "modularity", 8, 32, 16)
    assert cuts == [boundary]
    assert trace[0]["subgraph"] == [0, 144]
    assert len(trace[0]["scores"]) == 65


@pytest.mark.parametrize("plan", list("ABC"))
def test_precision_stages(plan, monkeypatch):
    from lico_events.segment import score

    keys = torch.ones(1, 1, 1, 128, 4, dtype=torch.bfloat16)
    loss = [None] + [0.0] * 127
    loss[80] = 10.0
    seen = []
    einsum = torch.einsum

    def capture(eq, *args, **kwargs):
        if eq == "blhtd,blhTd->btT":
            seen.append(args[0].dtype)
        return einsum(eq, *args, **kwargs)

    monkeypatch.setattr(torch, "einsum", capture)

    def probe(a, first, last, sim_func):
        seen.append(a.dtype)
        return torch.ones(last - first)

    monkeypatch.setattr(lib, "calc_adjacent_similarity_with_offset", probe)
    cfg = {
        "search_policy": "bidirectional",
        "search_radius": 32,
        "graph_precision": plan,
        "n_local": 4096,
        "min_block_size": 8,
        "max_block_size": 512,
        "surprisal_threshold_gamma": 2.0,
    }
    score(
        {"text": "a" * 128, "sid": "D1", "text_hash": "test"},
        list(range(128)),
        [(i, i + 1) for i in range(128)],
        [(0, loss, keys, 0)],
        lib,
        ["SM"],
        cfg,
    )
    assert seen == [
        torch.float32 if plan == "C" else torch.bfloat16,
        torch.bfloat16 if plan == "A" else torch.float32,
    ]


def test_growth_keeps_unfinished_keys_through_short_updates():
    from lico_events.segment import score

    cfg = {
        "search_policy": "bidirectional",
        "search_radius": 32,
        "graph_precision": "C",
        "n_local": 4096,
        "n_init": 128,
        "min_block_size": 8,
        "max_block_size": 512,
        "surprisal_threshold_gamma": 2.0,
        "update_unit": "message",
    }
    loss = [None] + [0.0] * 69
    loss[32] = loss[54] = 10.0
    blocks = [
        (a, loss[a:b], torch.ones(1, 1, 1, b - a, 4), 0) for a, b in [(0, 48), (48, 50), (50, 70)]
    ]
    row = score(
        {"text": "a" * 70, "sid": "D1", "text_hash": "test"},
        list(range(70)),
        [(i, i + 1) for i in range(70)],
        blocks,
        lib,
        ["SM"],
        cfg,
    )["SM"]
    assert row["refined"] == [32, 54]
    assert row["debug"][1]["refined"] == []
    assert row["debug"][2]["offset"] == 18


@pytest.mark.parametrize("mode", ["SM", "SC", "SMC", "SMC_RATIO"])
def test_first_optimum_and_guard_six(mode, monkeypatch):
    from lico_events.segment import score

    monkeypatch.setattr(lib, "modularity", lambda a, c: float(len(c[0]) > 1))
    monkeypatch.setattr(lib, "conductance", lambda a, c: (float(len(c[0]) == 1),))
    cfg = dict(
        search_policy="bidirectional",
        tie_break="first",
        search_radius=32,
        first_event_min_tokens=6,
        n_local=4096,
        min_block_size=8,
        max_block_size=512,
        surprisal_threshold_gamma=2.0,
    )
    loss = [None] + [0.0] * 127
    for t in (5, 6, 9, 40):
        loss[t] = 10.0
    row = score(
        {"text": "x" * 128, "sid": "D1", "text_hash": "x"},
        list(range(128)),
        [(i, i + 1) for i in range(128)],
        [(0, loss, torch.ones(1, 1, 1, 128, 4), 0)],
        lib,
        [mode],
        cfg,
    )[mode]
    assert row["initial"] == [6, 9, 40]
    assert row["refined"][0] == 6
    assert row["refined"][1] >= 14
    assert len(row["refined"]) == 2


@pytest.mark.parametrize("metric", ["modularity", "conductance", "smc", "smc_ratio"])
def test_first_tie_away_from_initial(metric, monkeypatch):
    monkeypatch.setattr(lib, "modularity", lambda a, c: float(len(c[0]) >= 50))
    monkeypatch.setattr(lib, "conductance", lambda a, c: (float(len(c[0]) < 50),))
    args = (lib, torch.ones(128, 128), [64], 0, metric, 8, 16, 6)
    assert bidirectional(*args, tie_break="first")[0] == [50]
    assert bidirectional(*args, tie_break="nearest")[0] == [64]


@pytest.mark.parametrize("metric", ["modularity", "conductance", "smc", "smc_ratio"])
@pytest.mark.parametrize("right", [0, 8, 32])
def test_asymmetric_search(metric, right, monkeypatch):
    monkeypatch.setattr(lib, "modularity", lambda a, c: float(len(c[0])))
    monkeypatch.setattr(lib, "conductance", lambda a, c: (float(len(c[1])),))
    cuts, trace = bidirectional(
        lib, torch.ones(180, 180), [80], 0, metric, 8, 32, 6, right_radius=right
    )
    assert cuts == [80 + right]
    assert trace[0]["first"] == 48 and trace[0]["last"] == 81 + right
    assert trace[0]["subgraph"] == [0, 120]
