import json
from types import SimpleNamespace

import pytest
import torch

from lico_events import smc
from lico_events.segment import native, score

LIB = native("../documents/EM-LLM-model-main")


@pytest.mark.parametrize("alpha", [0, 0.25, 0.5, 0.75, 1])
def test_joint(alpha):
    m = torch.tensor([-1.0, 1.0, 3.0])
    c = torch.tensor([2.0, 5.0, 14.0])
    expected = torch.tensor([1.0, 1.5, 2.0], dtype=torch.float64) ** alpha / torch.tensor(
        [1.0, 1.25, 2.0], dtype=torch.float64
    ) ** (1 - alpha)
    torch.testing.assert_close(smc.smc_score(m, c, alpha).exp(), expected)
    assert not smc.smc_score(m * 1e-12, c * 0).any()
    assert not smc.smc_score(m * 0, c, 1).any()


@pytest.mark.parametrize(
    "bad",
    [
        {"alpha": -1},
        {"alpha": 1.1},
        {"alpha": float("nan")},
        {"epsilon": 0},
        {"epsilon": float("inf")},
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        smc.options({"smc": bad})


def test_window_errors_and_fallback():
    def mod(a, groups):
        if len(groups[0]) == 2:
            raise RuntimeError("failure at 2")
        return float(len(groups[0]))

    def cond(a, groups):
        return (float("inf") if len(groups[0]) == 3 else 1.0, 9.0, 9.0, [])

    lib = SimpleNamespace(modularity=mod, conductance=cond)
    args = (lib, torch.ones(6, 6), 2, 1, 5, 0, smc.options({}))
    cut, d = smc.choose(*args)
    assert cut == 4 and d["modularity_norm"] == [0, None, None, 1]
    assert d["conductance_norm"] == [0, None, None, 0] and len(d["invalid"]) == 2
    assert "failure at 2" in d["invalid"][0]["reason"]
    json.dumps(d, allow_nan=False)
    lib.modularity = lambda *_: float("nan")
    cut, d = smc.choose(*args)
    assert cut == 2 and d["fallback"] == "no_valid_candidates"
    lib.modularity = lambda *_: 1.0
    lib.conductance = lambda *_: (0.0,)
    cut, d = smc.choose(*args)
    assert cut == 2 and d["fallback"] == "both_metrics_flat"


@pytest.mark.parametrize(
    "unit,precision",
    [(u, p) for u in ("fixed", "message", "round") for p in "ABC"] + [("native", "A")],
)
def test_endpoint_and_cache_fields(unit, precision):
    cfg = {
        "search_policy": "native" if unit == "native" else "bidirectional",
        "search_radius": 32,
        "n_init": 128,
        "n_local": 4096,
        "first_event_min_tokens": 16,
        "min_block_size": 8,
        "max_block_size": 64,
        "buffer": True,
        "graph_precision": precision,
        "surprisal_threshold_gamma": 2.0,
    }
    if unit in ("message", "round"):
        cfg["update_unit"] = unit
    n = 220
    keys = torch.rand(1, 2, 2, n, 8, generator=torch.Generator().manual_seed(324)).bfloat16()
    loss = [None] + [0.0] * (n - 1)
    for i in [17, 41, 62, 80, 83, 110, 130, 167, 201]:
        loss[i] = 10.0
    ends = {"message": [24, 60, 72, 105, 162, 180, n], "round": [60, 105, 180, n]}.get(
        unit, [96, 192, n]
    )
    blocks = [(a, loss[a:b], keys[:, :, :, a:b], 0) for a, b in zip([0] + ends, ends)]

    def run(modes, alpha):
        return score(
            {"text": "x" * n, "sid": "D1", "text_hash": "test"},
            list(range(n)),
            [(i, i + 1) for i in range(n)],
            blocks,
            LIB,
            modes,
            dict(cfg, smc={"alpha": alpha}),
        )

    modes = ["S", "SM", "SC"]
    base = run(modes, 0.5)
    mixed = run(modes + ["SMC"], 0.5)
    extended = run(modes + ["SMC", "SMC_RATIO"], 0.5)
    assert all(extended[k] == mixed[k] for k in mixed)
    ratio = extended["SMC_RATIO"]
    assert ratio["smc_ratio"] == {"epsilon": 1e-8}
    assert ratio["tokens"] == base["SM"]["tokens"]
    assert ratio["debug"][0]["search"][0]["objective"] == "M_norm/(C_norm+epsilon)"
    json.dumps(ratio, allow_nan=False)
    assert all(mixed[k] == base[k] for k in modes)
    joint = mixed["SMC"]
    assert joint["tokens"] == base["SM"]["tokens"]
    assert joint["smc"] == {"alpha": 0.5, "epsilon": 1e-8}
    assert joint["debug"][0]["search"]
    json.dumps(joint, allow_nan=False)
    for alpha, mode in [(0, "SC"), (1, "SM")]:
        row = run(["SMC"], alpha)["SMC"]
        for key in ("refined", "bounds", "initial", "tokens", "reasons"):
            assert row[key] == base[mode][key]
        if unit != "native":
            for x, y in zip(row["debug"], base[mode]["debug"], strict=True):
                for dx, dy in zip(x["search"], y["search"], strict=True):
                    assert dx["subgraph"] == dy["subgraph"]
                    assert dx["modularity" if alpha else "conductance"] == dy["scores"]


def test_shared_partition_and_joint_optimum():
    seen = []

    def mod(a, parts):
        seen.append((a, parts))
        return [0.0, 0.9, 1.0][len(parts[0]) - 1]

    def cond(a, parts):
        assert seen[-1][0] is a and seen[-1][1] is parts
        return ([0.0, 0.1, 1.0][len(parts[0]) - 1], 0.0, 0.0, [])

    lib = SimpleNamespace(modularity=mod, conductance=cond)
    # Neither single-metric optimum is the joint optimum.
    pos, d = smc.choose(lib, torch.ones(4, 4), 1, 1, 4, 0, smc.options({}))
    assert pos == 2 and d["invalid"] == [] and len(seen) == 3


def test_tie_and_exact_endpoint():
    lib = SimpleNamespace(
        modularity=lambda a, c: 1e-10 if len(c[0]) == 3 else 0.0,
        conductance=lambda a, c: (float(len(c[0]) == 2),),
    )
    args = lib, torch.ones(4, 4), 2, 1, 4, 0
    assert smc.choose(*args, smc.options({}))[0] == 1
    assert smc.choose(*args, smc.options({"smc": {"alpha": 1}}))[0] == 3


def test_resume_pinned_cache(tmp_path):
    from pathlib import Path

    from lico_events.__main__ import pinned_code, resume_code
    from lico_events.common import filehash, save, sha

    mapping = json.loads(Path("locks/pre_smc.json").read_text())
    files = {key: filehash(Path("lico_events") / (key + ".py")) for key in mapping}
    # Match the segment entry point before checking compatibility with pre-SMC runs.
    files = pinned_code(files, "pre_iis")
    files = pinned_code(files, "pre_extraction_retry")
    files = pinned_code(files, "pre_summary_parser")
    files = pinned_code(files, "pre_shared_facts")
    files = pinned_code(files, "pre_whole_messages")
    old = sha({k: mapping[k][v] for k, v in files.items()})
    save(tmp_path / "SM", "segments", [], {}, {"code": old})
    assert resume_code("segment", tmp_path, files, sha(files)) == old
    files["segment"] = "unrelated-change"
    assert resume_code("segment", tmp_path, files, sha(files)) == sha(files)


def test_ratio_epsilon_and_invalid_pairs():
    def run(m, c):
        lib = SimpleNamespace(
            modularity=lambda a, groups: m[len(groups[0]) - 1],
            conductance=lambda a, groups: (c[len(groups[0]) - 1], -1000),
        )
        params = smc.ratio_options({"smc_ratio": {"epsilon": 0.01}})
        return smc.choose(lib, torch.ones(5, 5), 2, 1, 5, 0, params)

    pos, row = run([4, 2, 6, float("nan")], [3, 4, 5, -100])
    assert pos == 1 and row["scores"] == [50, 0, 1 / 1.01, None]
    assert row["invalid"][0]["position"] == 4
    pos, row = run([0, 1, 2, 0], [0, 1, 4, 0])
    assert pos == 2 and row["scores"] == [0, 0.5 / 0.26, 1 / 1.01, 0]
    pos, row = run([0, 1, 2, 0], [1] * 4)
    assert pos == 3 and row["best_score"] == 100
    pos, row = run([1] * 4, [1] * 4)
    assert pos == 2 and row["fallback"] == "both_metrics_flat"
    pos, row = run([float("inf")] * 4, [1] * 4)
    assert pos == 2 and row["fallback"] == "no_valid_candidates"


@pytest.mark.parametrize("bad", [{"alpha": 0.5}, {"epsilon": 0}, {"epsilon": 1e-320}])
def test_invalid_ratio(bad):
    with pytest.raises(ValueError):
        smc.ratio_options({"smc_ratio": bad})
