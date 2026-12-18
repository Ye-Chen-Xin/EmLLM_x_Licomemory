"""Two small native EM blocks. Compare pre-RoPE K and exact refinement inputs."""

import sys
from unittest.mock import patch
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from lico_events.segment import native, refine

root = "../documents/EM-LLM-model-main"
sys.path.insert(0, root)
from em_llm import patch_hf
from em_llm.attention import em_llm


@torch.inference_mode()
def check(metric):
    torch.manual_seed(36)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).eval().cuda()
    tokens = torch.randint(128, (1, 129), device="cuda")
    reference = model(tokens[:, :128], use_cache=False).logits
    patch_hf(
        model,
        "em-llm",
        dict(
            n_init=8,
            n_local=256,
            n_mem=32,
            max_block_size=32,
            max_cached_block=16,
            exc_block_size=64,
            min_block_size=4,
            async_global_stream=False,
            surprisal_threshold_gamma=1.0,
            similarity_refinement_kwargs=dict(
                similarity_refinement=True,
                refine_with_buffer=True,
                refine_from_layer=0,
                similarity_metric=metric,
            ),
        ),
    )
    hooks = [[], []]
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.k_proj.register_forward_hook(
            lambda m, x, y, i=i: hooks[i].append(y.view(1, 64, 2, 16).transpose(1, 2))
        )
    past = None
    fn = em_llm.events_with_similarity_adjustment
    for start in (0, 64):
        with patch.object(em_llm, "events_with_similarity_adjustment", wraps=fn) as call:
            result = model(
                tokens[:, start : start + 64],
                em_labels=tokens[:, start + 1 : start + 65],
                past_key_values=past,
                use_cache=True,
            )
        past = result.past_key_values
        assert call.call_count == 1
        points, A = call.call_args.args
        offset = int(call.call_args.kwargs["offset"])
        k = torch.stack([torch.cat(h, dim=2) for h in hooks], dim=1)
        torch.testing.assert_close(k, torch.stack([p.global_remainder[0] for p in past], dim=1))
        k = k[:, :, :, start - offset :]
        torch.testing.assert_close(
            A, torch.einsum("blhtd,blhTd->btT", k, k)[0], atol=1e-6, rtol=1e-5
        )
        cuts, _ = refine(native(root), k, points.tolist(), offset, metric, 4)
        expected = fn(*call.call_args.args, **call.call_args.kwargs)
        print(
            metric,
            start,
            "offset",
            offset,
            "initial",
            points.tolist(),
            "native",
            expected,
            "adapter",
            cuts,
            "max HF logits delta",
            float((reference[:, start : start + 64] - result.logits).abs().max()),
            flush=True,
        )
        assert expected == cuts


for name in ["modularity", "conductance"]:
    check(name)
