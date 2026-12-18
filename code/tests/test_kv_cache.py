import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from lico_events.segment import forward


@pytest.fixture(params=[(LlamaConfig, LlamaForCausalLM), (Qwen2Config, Qwen2ForCausalLM)])
def model(request):
    cfg, net = request.param
    with torch.random.fork_rng():
        torch.manual_seed(123)
        return net(
            cfg(
                vocab_size=50,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                max_position_embeddings=128,
            )
        ).eval()


def test_cache_equivalence_and_reset(model):
    ids = list(range(1, 18))
    args = (model, ids, [0, 1], None, 32)
    stops = [1, 4, 10, 11, len(ids)]
    ref = list(forward(*args, stops=stops))
    for _ in range(2):
        cached = list(forward(*args, stops=stops, kv_cache=True, sink=4))
        for expected, actual in zip(ref, cached, strict=True):
            assert actual[0] == expected[0] and actual[3] == expected[3]
            assert actual[1] == pytest.approx(expected[1], abs=1e-5)
            torch.testing.assert_close(actual[2], expected[2], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("prefix", [0, 3])
def test_rolling_prefix(model, prefix):
    observed = []

    def watch(module, args, kwargs, result):
        cache = result.past_key_values
        observed.append(
            (kwargs["position_ids"].tolist()[0], [(k.clone(), v.clone()) for k, v in cache])
        )

    handle = model.model.register_forward_hook(watch, with_kwargs=True)
    try:
        list(forward(model, list(range(1, 31)), [0, 1], 4, 8, kv_cache=True, sink=prefix))
    finally:
        handle.remove()
    assert len(observed) == 8
    end = 0
    for i, (positions, layers) in enumerate(observed):
        assert positions == list(range(end, end + len(positions)))
        end += len(positions)
        for layer, pair in enumerate(layers):
            for kind, tensor in enumerate(pair):
                assert tensor.size(-2) == min(end, 8 + prefix)
                if end > 8 + prefix:
                    first = observed[0][1][layer][kind]
                    prev = observed[i - 1][1][layer][kind]
                    n = 8 - len(positions)
                    assert torch.equal(tensor[..., :prefix, :], first[..., :prefix, :])
                    assert torch.equal(tensor[..., prefix : prefix + n, :], prev[..., -n:, :])
    assert end == 30


def test_no_offload(model):
    model.hf_device_map = {"model.layers.0": "disk"}
    with pytest.raises(ValueError, match="disk offload"):
        list(forward(model, [1, 2], [0], 2, 16, kv_cache=True))
