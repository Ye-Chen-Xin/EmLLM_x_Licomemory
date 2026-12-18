import torch

from lico_events.segment import content_only, native, score


def test_role_mapping():
    source = {
        "text": "A: Hi B!\nB: A: yes.",
        "turns": [
            {"speaker": "A", "span": [0, 8], "content_span": [3, 8]},
            {"speaker": "B", "span": [9, 19], "content_span": [12, 19]},
        ],
    }
    projected, mapping = content_only(source)
    assert projected["text"] == "Hi B!\nA: yes."
    assert projected["turns"][1]["span"] == [6, 13]
    assert mapping[6] == 9 and mapping[7] == 13
    assert mapping[-1] == len(source["text"])


def test_unprotected_first_token():
    cfg = dict(
        search_policy="bidirectional",
        tie_break="first",
        search_radius=32,
        first_event_min_tokens=0,
        n_local=4096,
        min_block_size=8,
        max_block_size=512,
        surprisal_threshold_gamma=3.0,
    )
    loss = [None] + [0.0] * 127
    loss[1] = loss[39] = 10.0
    rows = score(
        {"text": "x" * 128, "sid": "D1", "text_hash": "x"},
        list(range(128)),
        [(i, i + 1) for i in range(128)],
        [(0, loss, torch.ones(1, 1, 1, 128, 4), 0)],
        native("../documents/EM-LLM-model-main"),
        ["S", "SM", "SC", "SMC", "SMC_RATIO"],
        cfg,
    )
    for row in rows.values():
        assert row["initial"] == [1, 39]
        assert row["refined"][0] == 1 and row["refined"][1] >= 9
        assert not any(t["first_event_protected"] for t in row["tokens"])
