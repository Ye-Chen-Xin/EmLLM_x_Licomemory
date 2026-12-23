import itertools
import json
import os
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Lock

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
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .devices import mismatches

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


EXTRACTION_MAX_ATTEMPTS = 3


class ExtractionExhausted(ValueError):
    """The model returned unusable output for a single chunk on every attempt."""

    def __init__(self, reason, key):
        super().__init__(reason)
        self.key = key


class InvalidSummary(Exception):
    """A model reply that cannot provide a complete structured summary."""

    def __init__(self, raw, fallback=None):
        super().__init__("invalid summary")
        self.raw = raw
        self.fallback = fallback


class Generator:
    def __init__(self, p, cfg, paid, role):
        self.p = p
        self.cfg = cfg
        self.role = role
        self.model = None
        self.paid = paid
        self.pending = Queue()
        self.inference_lock = Lock()
        self.workers = 1
        if role in ("extraction", "summary"):
            options = cfg.get("memory", {})
            if options.get("enable_concurrent", False):
                self.workers = options.get("max_concurrent", 16)
                require(type(self.workers) is int and self.workers > 0, "invalid max_concurrent")
                if p.get("backend") != "cloud":
                    size = options.get("local_batch_size", 4)
                    require(type(size) is int and size > 0, "invalid local_batch_size")
                    self.workers = min(self.workers, size)

    def _local_batch(self, messages, budget):
        import torch

        if self.model is None:
            self.model, self.tok = local(self.p, self.cfg["runtime"])
        inputs = [
            self.tok.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
            )[0]
            for msgs in messages
        ]
        # Left padding keeps the final token at the same column for every prompt.
        device = self.model.get_input_embeddings().weight.device
        width = max(map(len, inputs))
        pad = self.tok.eos_token_id
        x = torch.full((len(inputs), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(x)
        for i, ids in enumerate(inputs):
            x[i, -len(ids) :] = ids.to(device)
            mask[i, -len(ids) :] = 1
        temperature = self.p.get("temperature", 0)
        sampling = {"do_sample": temperature > 0}
        if temperature > 0:
            sampling.update(temperature=temperature, top_p=1.0, top_k=0)
        outputs = self.model.generate(
            x,
            attention_mask=mask,
            max_new_tokens=budget,
            pad_token_id=pad,
            **sampling,
        )[:, width:].tolist()
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        results = []
        for ids, tokens in zip(inputs, outputs, strict=True):
            end = next((j + 1 for j, token in enumerate(tokens) if token in stops), None)
            raw = self.tok.decode(tokens[:end], skip_special_tokens=True)
            results.append((raw, "stop" if end else "length", len(ids), end or len(tokens)))
        return results

    def _generate_local(self, msgs, budget):
        # Each worker retains its own cache lock and validation/retry loop. One
        # worker drains the queue per forward pass, using a single model copy.
        result = Future()
        self.pending.put((msgs, result))
        with self.inference_lock:
            if not result.done():
                batch = [self.pending.get_nowait()]
                while len(batch) < self.workers:
                    try:
                        batch.append(self.pending.get(timeout=0.005))
                    except Empty:
                        break
                try:
                    responses = self._local_batch([m for m, _ in batch], budget)
                    require(len(responses) == len(batch), "missing batch responses")
                except BaseException as exc:
                    for _, future in batch:
                        future.set_exception(exc)
                else:
                    for (_, future), row in zip(batch, responses):
                        future.set_result(row)
        return result.result()

    def __call__(self, prompt, validate=lambda x: x, *, summary_attempt=0, scope=None):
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
                self.cfg.get("scope") if scope is None else scope,
                budget,
                {k: rt[k] for k in ("dtype", "device_ids", "parallelism")},
                self.cfg["qa"].get("judge_effort") if role == "judge" else None,
            ]
        )
        path = Path(self.cfg["output"]) / "responses" / key
        with lock(path):
            dest = path / "response.json"
            # Summary parsing owns its retry budget. Replay each saved attempt
            # once in order, including failures, so resume cannot reset that budget.
            summary = role == "summary"
            if summary:
                saved = path / f"attempt{summary_attempt}.json"
                if saved.exists():
                    row = json.loads(saved.read_bytes())
                    if "sha" in row:
                        require(sha([row["raw"], row["finish"]]) == row["sha"], "corrupt attempt")
                        with span(role, cache_hit=True, attempt=summary_attempt + 1):
                            if row["finish"] != "stop" or not row["raw"].strip():
                                raise InvalidSummary(row["raw"])
                            return validate(row["raw"])
            if dest.exists() and not summary_attempt:
                row = json.loads(dest.read_bytes())
                require(sha(row["raw"]) == row["sha"], "corrupt response")
                with span(role, cache_hit=True):
                    try:
                        return validate(row["raw"])
                    except InvalidSummary:
                        # Older runs could cache a generic fallback as a success.
                        # Keep its raw first reply when a retry replaces response.json.
                        write(
                            path / "attempt0.json",
                            dict(raw=row["raw"], finish="stop", sha=sha([row["raw"], "stop"])),
                        )
                        raise
            extraction = role == "extraction"
            limit = EXTRACTION_MAX_ATTEMPTS if extraction else 2
            attempts = (summary_attempt,) if summary else range(limit)
            for attempt in attempts:
                saved = path / f"attempt{attempt}.json"
                replay = extraction and saved.is_file()
                with span(
                    role,
                    model_id=p["id"],
                    attempt=attempt + 1,
                    cache_hit=replay,
                    prompt_hash=sha(prompt),
                ) as log:
                    if replay:
                        row = json.loads(saved.read_bytes())
                        raw, finish = row["raw"], row["finish"]
                        require(sha([raw, finish]) == row["sha"], "corrupt extraction attempt")
                    elif p.get("backend") == "cloud":
                        require(
                            self.paid and rt["allow_paid_api"] and p.get("verified", False),
                            "paid API disabled or model unverified",
                        )
                        from openai import OpenAI

                        client = {"api_key": os.environ[p["api_key_env"]], "max_retries": 0}
                        if "base_url_env" in p:
                            client["base_url"] = os.environ[p["base_url_env"]]
                            require(client["base_url"].strip(), "missing service URL")
                        if "timeout" in p:
                            client["timeout"] = p["timeout"]
                        args = {p.get("token_parameter", "max_completion_tokens"): budget}
                        if "temperature" in p:
                            args["temperature"] = p["temperature"]
                        if role == "judge" and self.cfg["qa"].get("judge_effort"):
                            args["reasoning_effort"] = self.cfg["qa"]["judge_effort"]
                        price_in, price_out = reserve(self.cfg, p, prompt, budget)
                        reply = OpenAI(**client).chat.completions.create(
                            model=p["id"], messages=msgs, **args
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
                        raw, finish, input_tokens, output_tokens = self._generate_local(
                            msgs, budget
                        )
                        log.update(input_tokens=input_tokens, output_tokens=output_tokens)
                    log.update(finish_reason=finish)
                    if not replay:
                        entry = dict(raw=raw, finish=finish)
                        if summary or extraction:
                            entry["sha"] = sha([raw, finish])
                        write(saved, entry)
                    if summary and (finish != "stop" or not raw.strip()):
                        raise InvalidSummary(raw)
                    try:
                        require(
                            finish == "stop" and raw.strip(),
                            "empty/truncated generation",
                        )
                        result = validate(raw)
                    except (ValueError, TypeError, KeyError, IndexError) as exc:
                        log.update(status="invalid")
                        if extraction and attempt + 1 == limit:
                            raise ExtractionExhausted(str(exc), key) from exc
                        if summary or attempt + 1 == limit:
                            raise
                        continue
                    write(dest, dict(raw=raw, sha=sha(raw)))
                    return result
