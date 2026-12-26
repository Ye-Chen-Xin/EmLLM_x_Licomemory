import pytest
import torch
from lico_events.segment import native, native_trace, refine, accumulate_events, project


@pytest.mark.parametrize("metric", ["modularity", "conductance", "intra_inter_sim"])
@pytest.mark.parametrize("offset", [0, 4, 22])
def test_native_short_points(metric, offset):
    lib = native("../documents/EM-LLM-model-main")
    keys = torch.randn(1, 1, 1, 64 + offset, 8)
    points = [3, 9, 17, 42, 55]
    cuts, scores = refine(lib, keys, points, offset, metric, 8)
    native_trace(points, offset, 8, cuts, scores, metric)
    assert (3 in cuts) == (offset != 4)
    assert all(d["first"] <= d["selected"] < d["initial"] for d in scores)


def test_accumulation():
    assert accumulate_events([3, 5, 12, 17, 22], 25, 8, 512) == ([12, 22], [3, 5, 17], [])
    assert accumulate_events([3], 4, 8, 512) == ([], [3], [])
    cuts, merged, forced = accumulate_events([512, 516, 1030, 1040], 1041, 8, 512)
    assert (cuts, merged, forced) == ([1040], [516, 1030], [512, 1024])
    assert project([(i, i + 1) for i in range(1041)], 1041, cuts, 512)[0] == [
        0,
        512,
        1024,
        1040,
        1041,
    ]
