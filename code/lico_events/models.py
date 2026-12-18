import itertools
import json
import os

from .common import Path, inventory, lock, require, sha, span, write


def profile(cfg, name):
    p = cfg["profiles"][name].copy()
    if p.get("backend") == "cloud":
        return p
    mid = p["id"]
    path = Path(p.get("path", Path(cfg["models"]) / mid))
    require(path.is_dir(), f"missing local model {path}")
    require(
        ("Instruct" in mid or mid.startswith("Qwen/Qwen3-")) and "base" not in mid.lower(),
        "instruction weights required",
    )
    with span("hash_model"):
        revision = sha(inventory(path))
    require(
        p.get("revision", "resolve_and_lock") in ("resolve_and_lock", revision),
        "model hash mismatch",
    )
    return dict(p, path=str(path), resolved_revision=revision)


def local(p, runtime):
    import torch
    from .devices import mismatches
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = p["path"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    require(tok.is_fast and tok.chat_template, "fast instruction tokenizer required")
    shard = p.get("parallelism", runtime["parallelism"]) == "layer_shard"
    ids = p.get("device_ids", runtime["device_ids"])
    if ids == "auto":
        ids = list(range(torch.cuda.device_count()))
    if shard:
        require(len(ids) >= 2, "select two or more verified GPUs")
        for i, j in itertools.permutations(ids, 2):
            require(
                mismatches(i, j) == 0,
                f"unsafe GPU copy {i}->{j}",
            )
        mem = {i: p.get("max_memory", {}).get(i, "72GiB") for i in ids}
    else:
        mem = None
    dtype = getattr(torch, p.get("dtype", runtime["dtype"]))
    with span("load", model_id=p["id"]) as log:
        model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=dtype,
            device_map="balanced" if shard else {"": ids[0] if ids else "cpu"},
            max_memory=mem,
            attn_implementation=p.get("attention", "sdpa"),
        ).eval()
        log.update(device_map={k: str(v) for k, v in model.hf_device_map.items()})
        require(
            model.config.model_type in ("llama", "qwen2", "qwen3"),
            "unsupported architecture",
        )
    return model, tok


def reserve(cfg, p, prompt, budget):
    """Reserve a conservative upper estimate before each attempt, including retries."""
    rt = cfg["runtime"]
    price_in, price_out = p.get("usd_per_million", [0, 0])
    require(price_in > 0 and price_out > 0, "configure verified token prices")
    limit = rt.get("max_usd", 0)
    upper = ((len(prompt.encode()) + 256) * price_in + budget * price_out) / 1e6
    path = Path(cfg["output"]) / "billing"
    with lock(path):
        file = path / "reserved.json"
        state = json.loads(file.read_bytes()) if file.exists() else {"usd": 0, "requests": 0}
        state["usd"] += upper
        state["requests"] += 1
        require(
            state["usd"] <= limit and state["requests"] <= rt.get("max_requests", 0),
            "run budget exhausted",
        )
        write(file, state)
    return price_in, price_out


class Generator:
    def __init__(self, p, cfg, paid, role):
        self.p = p
        self.cfg = cfg
        self.role = role
        self.model = None
        self.paid = paid
        self.count = 0

    def __call__(self, prompt, validate=lambda x: x):
        role = self.role
        p = self.p
        rt = self.cfg["runtime"]
        budget = (
            self.cfg["qa"]["judge_max_completion_tokens"]
            if role == "judge"
            else p.get("max_tokens", 4096)
        )
        msgs = [dict(role="user", content=prompt)]
        key = sha(
            [
                role,
                p,
                msgs,
                self.cfg.get("scope"),
                budget,
                {k: rt[k] for k in ("dtype", "device_ids", "parallelism")},
                self.cfg["qa"].get("judge_effort") if role == "judge" else None,
            ]
        )
        path = Path(self.cfg["output"]) / "responses" / key
        with lock(path):
            dest = path / "response.json"
            if dest.exists():
                row = json.loads(dest.read_bytes())
                require(sha(row["raw"]) == row["sha"], "corrupt response")
                with span(role, cache_hit=True):
                    return validate(row["raw"])
            for attempt in range(2):
                with span(
                    role,
                    model_id=p["id"],
                    attempt=attempt + 1,
                    cache_hit=False,
                    prompt_hash=sha(prompt),
                ) as log:
                    if p.get("backend") == "cloud":
                        require(
                            self.paid and rt["allow_paid_api"] and p.get("verified", False),
                            "paid API disabled or model unverified",
                        )
                        require(
                            self.count < rt.get("max_requests", 0),
                            "request cap reached",
                        )
                        from openai import OpenAI

                        price_in, price_out = reserve(self.cfg, p, prompt, budget)
                        self.count += 1
                        args = (
                            dict(reasoning_effort=self.cfg["qa"]["judge_effort"])
                            if role == "judge"
                            else {}
                        )
                        reply = OpenAI(
                            api_key=os.environ[p["api_key_env"]], max_retries=0
                        ).chat.completions.create(
                            model=p["id"],
                            messages=msgs,
                            max_completion_tokens=budget,
                            **args,
                        )
                        raw = reply.choices[0].message.content or ""
                        finish = reply.choices[0].finish_reason
                        log.update(
                            request_id=reply.id,
                            cost=(
                                reply.usage.prompt_tokens * price_in
                                + reply.usage.completion_tokens * price_out
                            )
                            / 1e6,
                            cost_source="configured estimate",
                            input_tokens=reply.usage.prompt_tokens,
                            output_tokens=reply.usage.completion_tokens,
                        )
                    else:
                        if self.model is None:
                            self.model, self.tok = local(p, rt)
                        x = self.tok.apply_chat_template(
                            msgs,
                            add_generation_prompt=True,
                            enable_thinking=False,
                            return_tensors="pt",
                        ).to(self.model.get_input_embeddings().weight.device)
                        y = self.model.generate(
                            x,
                            attention_mask=x.new_ones(x.shape),
                            max_new_tokens=budget,
                            do_sample=False,
                            pad_token_id=self.tok.eos_token_id,
                        )[0, x.size(1) :]
                        eos = self.model.generation_config.eos_token_id
                        finish = (
                            "stop"
                            if int(y[-1]) in (eos if isinstance(eos, list) else [eos])
                            else "length"
                        )
                        raw = self.tok.decode(y, skip_special_tokens=True)
                        log.update(input_tokens=x.size(1), output_tokens=len(y))
                    log.update(finish_reason=finish)
                    write(path / f"attempt{attempt}.json", dict(raw=raw, finish=finish))
                    try:
                        require(
                            finish == "stop" and raw.strip(),
                            "empty/truncated generation",
                        )
                        result = validate(raw)
                    except (ValueError, TypeError, KeyError, IndexError):
                        log.update(status="invalid")
                        if attempt:
                            raise
                        continue
                    write(dest, dict(raw=raw, sha=sha(raw)))
                    return result
