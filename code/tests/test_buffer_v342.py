import pytest
import torch
from lico_events.segment import score, native


@pytest.mark.parametrize("unit", ["message", "round"])
@pytest.mark.parametrize("limit,expected", [(None, 0), (512, 45), (24, 24)])
def test_history_survives_two_empty_updates(unit, limit, expected):
    cfg = dict(
        update_unit=unit,
        min_block_size=8,
        max_block_size=512,
        search_policy="native",
        event_finalization="em_llm",
        tie_break="first",
        n_local=4096,
        n_init=0,
        surprisal_threshold_gamma=2.0,
        graph_precision="C",
    )
    if limit:
        cfg["buffer_max_tokens"] = limit
    loss = [1.0] * 64
    loss[0], loss[3], loss[60] = None, 10.0, 15.0
    blocks = [(i, loss[i : i + 16], torch.ones(1, 1, 1, 16, 2), 0) for i in range(0, 64, 16)]
    result = score(
        dict(sid="D1", text="a" * 64, text_hash="x"),
        list(range(64)),
        [(i, i + 1) for i in range(64)],
        blocks,
        native("../documents/EM-LLM-model-main"),
        ["SM"],
        cfg,
    )["SM"]
    assert result["initial"] == [3, 60]
    assert result["debug"][0]["offset"] == 0
    assert result["debug"][-1]["offset"] == expected
    assert result["peak_side"] == expected + 16
