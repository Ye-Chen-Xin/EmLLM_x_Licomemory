from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from lico_events.segment import forward, segment
from lico_events.event_kv import EventKV


@pytest.fixture(params=[(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)])
def tiny(request):
    cfg, net = request.param
    with torch.random.fork_rng():
        torch.manual_seed(999)
        return net(
            cfg(
                vocab_size=64,
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=64,
                num_hidden_layers=3,
                max_position_embeddings=256,
            )
        ).eval()


def run(model, ids, budget=8, full=False, cuts=(4,)):
    cfg = dict(event_kv=dict(n_mem=budget), min_block_size=2, max_block_size=8)
    mem = EventKV(cfg, 2) if budget else None
    results = []
    for block in forward(
        model, ids, [0, 1, 2], 4, 8, kv_cache=True, sink=2, event_kv=mem, full_history=full
    ):
        results.append(block)
        if mem:
            start = block[0]
            mem.observe(
                start, [t - start for t in cuts if start <= t < start + 4], start + len(block[1])
            )
    return results, mem


def test_effect_causality_and_budget(tiny):
    ids = list(range(1, 42))
    out, mem = run(tiny, ids)
    plain, _ = run(tiny, ids, 0)
    assert mem.spans[0] == (2, 4)
    assert mem.trace[0]["start"] == 8
    assert out[1][1] == plain[1][1]
    assert out[2][1][1:] != plain[2][1][1:]
    assert not torch.equal(out[2][2][:, 1:], plain[2][2][:, 1:])
    for r in mem.trace:
        assert len(r["selected"]) == 3
        for indices in r["selected"]:
            assert all(mem.spans[i][1] <= r["stop"] - 8 for i in indices)
            assert sum(mem.spans[i][1] - mem.spans[i][0] for i in indices) <= 8
    changed, _ = run(tiny, ids[:34] + [1] * 7)
    torch.testing.assert_close(out[8][2][..., :2, :], changed[8][2][..., :2, :])
    other, _ = run(tiny, ids, cuts=(7, 15))
    assert other[2][1] == plain[2][1]
    assert not tiny.model.layers[0].self_attn._forward_pre_hooks


def test_all_recalled_matches_dense(tiny):
    ids = list(range(1, 37))
    restored, _ = run(tiny, ids, 64, cuts=range(4, 37, 4))
    full, _ = run(tiny, ids, 0, True)
    for a, b in zip(restored, full):
        assert a[1] == pytest.approx(b[1], abs=1e-5)
        torch.testing.assert_close(a[2], b[2], atol=1e-6, rtol=1e-5)


def test_session_isolation(tiny):
    def tok(text, **kwargs):
        return SimpleNamespace(
            input_ids=[ord(c) % 64 for c in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )

    cfg = dict(
        layer_policy="relative_20_of_32",
        n_local=8,
        n_init=2,
        kv_cache=True,
        exc_block_size=4,
        context_scope="conversation",
        event_kv=dict(enabled=True, n_mem=8),
        min_block_size=2,
        max_block_size=8,
        surprisal_threshold_gamma=3.0,
        tie_break="first",
        event_finalization="em_llm",
    )

    def session(context, sid, text):
        return segment(
            dict(sid=sid, text=text, text_hash=sid),
            tiny,
            tok,
            cfg,
            ["S", "SM"],
            "../documents/EM-LLM-model-main",
            context=context,
        )

    ctx = {}
    first = session(ctx, "D1", "abcdefghijklmn")
    second = session(ctx, "D2", "abcdefghijklm")
    fresh = session({}, "D2", "abcdefghijklm")
    assert ctx["S"]["cache"] is not ctx["SM"]["cache"]
    for m, r in second.items():
        assert first[m]["context_end"] == r["context_start"] == 14
        assert r["debug"][0]["offset"] == 0
        assert r["bounds"][0] == 0 and r["bounds"][-1] == 13
        assert 14 in [b for a, b in r["event_kv"]["spans"]]
        assert fresh[m]["context_start"] == 0 and r["nll_sum"] != fresh[m]["nll_sum"]
