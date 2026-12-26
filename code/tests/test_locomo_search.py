from itertools import product

import pytest
import torch

from lico_events import segment
from scripts.locomo_search import ARMS, DEV, GAMMAS, MODES, TEST, UNITS, get_cfg, screen_jobs
from scripts.native_scores import contiguous_scoring
from scripts.report_locomo_search import BASE, key, shortlist, table
from scripts.segment_quality import measure, metrics


@pytest.mark.parametrize("metric", ["modularity", "conductance", "intra_inter_sim"])
@pytest.mark.parametrize("offset", [0, 37])
def test_native_equivalence(metric, offset):
    lib = segment.native("../documents/EM-LLM-model-main")
    keys = torch.randn(1, 2, 3, 189 + offset, 10, generator=torch.Generator().manual_seed(725))
    points = [1, 37, 59, 77, 163, 182]
    reference = segment.refine(lib, keys, points, offset, metric, 8)
    with contiguous_scoring(segment):
        result = segment.refine(lib, keys, points, offset, metric, 8)
    assert result == reference
    segment.native_trace(points, offset, 8, *result, metric)


def test_grid():
    assert set(TEST).isdisjoint(DEV) and sorted(TEST + DEV) == list(range(10))
    rows = []
    for i, unit, arm, mode, g in screen_jobs():
        if arm == "recall":
            assert mode in MODES
            rows.append((i, unit, arm, mode, g))
        else:
            assert mode == "grid"
            rows.extend((i, unit, arm, m, x) for m, x in product(MODES, GAMMAS))
        p = get_cfg(unit, arm, g or 3.0)["segment"]
        assert p["search_policy"] == "native" and p["graph_precision"] == "C"
        assert p["event_kv"]["enabled"] == (arm == "recall")
        assert (p["context_scope"] == "session") == (arm == "reset")
        assert p["exc_block_size"] == (512 if unit == "fixed" else None)
        assert not p["persist_local_keys"] and not p["kv_offload"]
    assert sorted(rows) == sorted(product(DEV, UNITS, ARMS, MODES, GAMMAS))


def test_measure_and_selection():
    s = {
        "sid": "D1",
        "text_hash": "x",
        "text": "aa\nbb\ncc\ndd\nee",
        "turns": [{"span": [n, n + 2], "content_span": [n, n + 2]} for n in range(0, 13, 3)],
    }
    row = {
        "sid": "D1",
        "text_hash": "x",
        "bounds": [0, 6, 14],
        "final_cuts": [50],
        "tokens": [{"nll": None}] + [{"nll": 2.0}] * 99,
        "forced_cuts": [],
        "token_count": 100,
        "nll_sum": 198.0,
        "valid_nll_count": 99,
    }
    c = measure(s, row, [0.9, 0.1], 8150)
    d = metrics(c)
    assert d["aligned"] == d["middle"] == d["intact"] == 100.0
    assert d["topic"] == pytest.approx(1.0)
    assert d["early_ppl"] == d["late_ppl"]
    candidate = ("fixed", "reset", "IIS", 3.5)
    unstable = ("fixed", "local", "SC", 3.0)
    results = table(
        {BASE: {1: dict(c, intact=3)}, candidate: {1: c}, unstable: {1: dict(c, late_nll=400)}}, [1]
    )
    assert key(results[0]) == candidate and shortlist(results) == sorted([BASE, candidate])
    assert not results[-1]["stable"]
