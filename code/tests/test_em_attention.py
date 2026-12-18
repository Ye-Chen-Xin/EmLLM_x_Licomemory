import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from lico_events.em_attention import EMEventKV
from lico_events.segment import forward

ROOT = "../documents/EM-LLM-model-main"


@pytest.fixture(params=[(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)])
def tiny(request):
    cfg, net = request.param
    with torch.random.fork_rng():
        torch.manual_seed(88)
        return net(
            cfg(
                vocab_size=64,
                hidden_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=64,
                num_hidden_layers=3,
                max_position_embeddings=128,
            )
        ).eval()


def memory(model):
    return EMEventKV(
        dict(event_kv=dict(n_mem=8, repr_topk=4), min_block_size=2, max_block_size=8),
        2,
        8,
        ROOT,
        model,
    )


def test_topk_and_query(tiny):
    m = memory(tiny)
    raw = torch.arange(6.0).reshape(1, 6, 1).expand(2, 6, 8)
    scores = torch.arange(6.0).repeat(4, 1)
    scores[1] = scores[1].flip(0)
    rep = m.representative(raw, scores).view(4, 8)
    assert rep[:, 0].tolist() == [3.5, 1.5, 3.5, 3.5]
    m.spans = [(2, 10), (10, 18)]
    m.reps[0] = [torch.ones(32), -torch.ones(32)]
    q = torch.ones(1, 4, 3, 8)
    q[:, :, 0] = -1
    assert m.choose(0, q) == [0]
    assert m.choose(0, q[:, :, :1]) == [1]


def test_rollover_and_restore(tiny):
    m = memory(tiny)
    args = (tiny, list(range(1, 42)), [0, 1, 2], 4, 8)
    original = tiny.model.layers[0].self_attn.forward
    plain = list(forward(*args, kv_cache=True, sink=2))
    blocks = []
    for b in forward(*args, kv_cache=True, sink=2, event_kv=m):
        blocks.append(b)
        m.observe(b[0], [2] if len(b[1]) > 2 else [], b[0] + len(b[1]))
    for a, b in zip(plain[:2], blocks[:2]):
        assert a[1] == pytest.approx(b[1], abs=1e-5)
        torch.testing.assert_close(a[2], b[2], atol=1e-6, rtol=1e-5)
    assert original == tiny.model.layers[0].self_attn.forward
    assert m.spans[0] == (2, 6)
    torch.testing.assert_close(
        m.bank[0][0][0], torch.cat([b[2][:, 0] for b in blocks[:2]], dim=2)[:, :, 2:6]
    )
    assert m.trace[0]["start"] == 16
    assert m.summary()["global_rope_index"] == 7
    assert any(len(js) < len(m.spans) for js in m.reps.values()) is False


def test_sliding_attention_no_missing_or_duplicate_kv(tiny):
    # With no ranking yet, the two-stage result must match a dense reference
    # that chooses the local or fixed-angle logit separately for each token.
    m = memory(tiny)
    from transformers import DynamicCache

    cache = DynamicCache()
    layer = tiny.model.layers[0].self_attn
    with torch.inference_mode():
        h = torch.randn(1, 11, 32)
        m.attend(layer, None, h[:, :7], cache)
        actual, _ = m.attend(layer, None, h[:, 7:], cache)
        q = layer.q_proj(h[:, 7:]).view(1, 4, 4, 8).transpose(1, 2)
        k, v = cache[0]
        rope = m.rotaries[q.device]
        lq, lk = rope(q, k)
        gq = rope.apply_rotary_pos_emb_one_angle(q, m.window)
        distance = torch.arange(7, 11)[:, None] - torch.arange(11)

        def logits(q, k):
            return (q @ k.repeat_interleave(2, dim=1).transpose(-2, -1)) / 8**0.5

        x = torch.where(distance >= 8, logits(gq, k), logits(lq, lk))
        p = x.masked_fill(distance < 0, -torch.inf).softmax(-1)
        expected = layer.o_proj(
            (p @ v.repeat_interleave(2, dim=1)).transpose(1, 2).reshape(1, 4, 32)
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            m.local_scores[0].sum(), torch.tensor(28.0) + p.masked_fill(distance >= 8, 0).sum()
        )


@pytest.mark.parametrize("native", [True, False])
def test_contiguity_forward(tiny, native):
    from lico_events.event_kv import EventKV

    cfg = {
        "event_kv": {"n_mem": 10, "use_contiguity_buffer": True, "contiguity_buffer_size": 0.4},
        "min_block_size": 2,
        "max_block_size": 4,
    }
    m = EMEventKV(cfg, 2, 8, ROOT, tiny) if native else EventKV(cfg, 2)
    for b in forward(tiny, list(range(1, 58)), [0, 1, 2], 4, 8, kv_cache=True, sink=2, event_kv=m):
        m.observe(b[0], [0, 2] if len(b[1]) > 2 else [], b[0] + len(b[1]))
    assert any(any(d["adjacent"]) for d in m.trace)
    for d in m.trace:
        for sel, adj in zip(d["selected"], d["adjacent"], strict=True):
            assert sel == sorted(set(sel)) and set(adj) <= set(sel)
            assert len(adj) * 2 <= 4 and (len(sel) - len(adj)) * 2 <= 6
