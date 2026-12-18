import pytest

from lico_events.event_kv import EventKV


def memory(budget=12, fraction=0.5):
    m = EventKV(
        {
            "event_kv": {
                "n_mem": budget,
                "use_contiguity_buffer": True,
                "contiguity_buffer_size": fraction,
            },
            "min_block_size": 1,
            "max_block_size": 2,
        },
        0,
    )
    m.spans = [(i, i + 2) for i in range(0, 24, 2)]
    return m


def test_neighbors_budget_order_and_carry():
    m = memory()
    assert m.route(0, [4, 1, 9]) == [1, 2, 3, 4, 5, 9]
    assert m.neighbors[0] == [5, 3, 2]
    assert m.route(0, [0, 1, 2]) == [0, 1, 2, 3, 5]
    assert m.neighbors[0] == [3, 5] and m.retained[0] == 1
    assert m.route(1, [0, 1, 2]) == [0, 1, 2, 3]
    assert m.route(2, [11, 10, 9]) == [8, 9, 10, 11]


def test_hard_edge_and_duplicate():
    m = memory()
    m.flush(12)
    assert m.route(0, [5, 3, 0]) == [0, 1, 2, 3, 4, 5]
    assert m.neighbors[0] == [4, 2, 1]
    assert m.route(1, [6, 7, 8]) == [6, 7, 8, 9]
    assert m.route(2, [1, 6, 11]) == [0, 1, 2, 6, 7, 11]


def test_configuration():
    m = memory(4096, 0.3)
    assert (m.sim_budget, m.adj_budget) == (2867, 1229)
    for bad in [0, 1, -1, True, None, float("nan"), 0.99]:
        with pytest.raises(ValueError):
            memory(12, bad)
