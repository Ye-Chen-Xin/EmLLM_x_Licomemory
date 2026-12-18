import sys

import torch
import transformers
from accelerate import dispatch_model

from lico_events.segment import forward

print(torch.__version__, transformers.__version__, torch.cuda.device_count())
if "cuda" in sys.argv:
    for a, b in [(0, 1)]:
        x = torch.arange(8192, device=f"cuda:{a}")
        assert torch.equal(x.cpu(), x.to(f"cuda:{b}").cpu()) and torch.equal(
            x.cpu(), x.cpu().to(f"cuda:{b}").to(f"cuda:{a}").cpu()
        )
        print(
            a,
            b,
            torch.cuda.can_device_access_peer(a, b),
            torch.equal(x.cpu(), x.to(f"cuda:{b}").cpu()),
            torch.equal(x.cpu(), x.cpu().to(f"cuda:{b}").to(f"cuda:{a}").cpu()),
            flush=True,
        )
torch.manual_seed(5)
torch.set_num_threads(1)
for kind in ["Llama", "Qwen2", "Qwen3"]:
    cfg = getattr(transformers, kind + "Config")(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=8192,
    )
    model = getattr(transformers, kind + "ForCausalLM")(cfg).eval()
    ids = list(range(31))
    for n in [1, 2] if "cuda" in sys.argv else [0]:
        if n == 1:
            model.cuda()
        if n == 2:
            model = dispatch_model(
                model.cpu(),
                device_map={
                    "model.embed_tokens": 0,
                    "model.layers.0": 0,
                    "model.layers.1": 1,
                    "model.norm": 1,
                    "model.rotary_emb": 0,
                    "lm_head": 1,
                },
            )
        x = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
        with torch.no_grad():
            out = model(x, use_cache=False).logits
            ref = torch.nn.functional.cross_entropy(
                out[0, :-1].cpu(), x[0, 1:].cpu(), reduction="none"
            ).cpu()
            rows = list(forward(model, ids, [0, 1], 8, 64))
            loss = torch.tensor(sum([r[1] for r in rows], [])[1:])
            torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-5)
            assert rows[0][2].shape == (1, 2, 2, 8, 8)
            print(kind, n, "max NLL error", float((loss - ref).abs().max()))
