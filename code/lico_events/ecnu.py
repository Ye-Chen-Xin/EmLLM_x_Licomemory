"""ChatECNU credit-based inference for LoCoMo retrieval, answering and judging."""

import json
import time
from datetime import datetime, timedelta, timezone
from threading import Event

import httpx
from openai import APIError, OpenAI

from . import common as io

URL = "https://chat.ecnu.edu.cn/open/api/v1"
MODEL = "ecnu-max"
BEIJING = timezone(timedelta(hours=8))
MAX_ATTEMPTS = 3


class ServiceError(RuntimeError):
    """A service-wide error. Stop the queue without logging API bodies or headers."""


def credits(usage, when):
    # https://developer.ecnu.edu.cn/vitepress/llm/limit.html
    local = when.astimezone(BEIJING)
    peak = local.weekday() < 5 and 8 <= local.hour < 22
    cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
    amount = (usage.prompt_tokens - cached) * 300 + cached * 30 + usage.completion_tokens * 1200
    return {
        "input_tokens": usage.prompt_tokens,
        "cached_tokens": cached,
        "output_tokens": usage.completion_tokens,
        "estimated_credits": amount * (2 if peak else 1) / 1_000_000,
    }


class CreditBudget:
    """One shared ledger across processes, retries, concurrent requests and restarts."""

    def __init__(self, folder, limit):
        io.require(0 < limit <= 25000, "invalid credit limit")
        self.folder = folder
        self.file = folder / "credits.json"
        self.limit = limit
        self.stopped = Event()

    def reserve(self, prompt, max_tokens):
        # Hold peak prices with no cache credit. Keep the hold on an ambiguous timeout.
        hold = ((len(prompt.encode()) + 256) * 300 + max_tokens * 1200) * 2 / 1e6
        with io.lock(self.folder):
            if self.stopped.is_set():
                raise ServiceError("queue paused")
            state = (
                json.loads(self.file.read_bytes())
                if self.file.exists()
                else {
                    "requests": 0,
                    "estimated_credits": 0.0,
                    "reserved": 0.0,
                    "input_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                }
            )
            if state["estimated_credits"] + state["reserved"] + hold > self.limit:
                self.stopped.set()
                raise ServiceError("credit limit reached")
            state["limit"] = self.limit
            state["reserved"] = round(state["reserved"] + hold, 6)
            state["requests"] += 1
            io.write(self.file, state)
        return hold

    def settle(self, hold, usage):
        with io.lock(self.folder):
            state = json.loads(self.file.read_bytes())
            state["reserved"] = round(state["reserved"] - hold, 6)
            for name, amount in usage.items():
                state[name] = round(state[name] + amount, 6)
            io.write(self.file, state)


def connect(key_file):
    key = key_file.read_text().strip()
    io.require(key and not any(c.isspace() for c in key), "invalid ECNU key file")
    return OpenAI(
        api_key=key,
        base_url=URL,
        max_retries=0,
        timeout=180,
        http_client=httpx.Client(follow_redirects=False),
    )


class ChatECNU:
    def __init__(self, root, client, profile, role, budget):
        io.require(role in ("query", "answer", "judge"), "invalid ChatECNU role")
        self.root = root
        self.client = client
        self.role = role
        self.profile = profile
        self.budget = budget

    def __call__(self, prompt, validate=None):
        if self.role == "judge":
            io.require(callable(validate), "judge requires a verdict validator")
        key = io.sha([self.role, self.profile, prompt])
        folder = self.root / "responses" / key
        dest = folder / "response.json"
        with io.lock(folder):
            if dest.is_file():
                row = json.loads(dest.read_bytes())
                io.require(io.sha(row["raw"]) == row["sha"], "corrupt ECNU response")
                with io.span(self.role, cache_hit=True, model_id=MODEL):
                    return validate(row["raw"]) if validate else row["raw"]
            for attempt in range(1, MAX_ATTEMPTS + 1):
                with io.span(
                    self.role, cache_hit=False, model_id=MODEL, attempt=attempt, prompt_hash=key
                ) as info:
                    hold = self.budget.reserve(prompt, self.profile["max_tokens"])
                    started = datetime.now(timezone.utc)
                    try:
                        reply = self.client.chat.completions.create(
                            model=MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            temperature=self.profile["temperature"],
                            max_tokens=self.profile["max_tokens"],
                            extra_body={"thinking": {"type": "disabled"}},
                        )
                    except APIError as exc:
                        status = getattr(exc, "status_code", None)
                        info.update(status="api_error", http_status=status)
                        if status is not None and 400 <= status < 500:
                            self.budget.settle(hold, {})
                        if status in (401, 403, 404) or (status == 429 and attempt == MAX_ATTEMPTS):
                            self.budget.stopped.set()
                            raise ServiceError(f"ChatECNU HTTP {status}") from None
                        if status is not None and status < 500 and status not in (408, 409, 429):
                            raise ValueError(f"ChatECNU HTTP {status}") from None
                        if attempt == MAX_ATTEMPTS:
                            raise RuntimeError(f"ChatECNU unavailable ({status})") from None
                        time.sleep((10 if status == 429 else 3) * attempt)
                        continue
                    if reply.usage:
                        usage = credits(reply.usage, started)
                        self.budget.settle(hold, usage)
                        info.update(usage)
                    choice = reply.choices[0] if reply.choices else None
                    raw = choice.message.content if choice and choice.message else None
                    info["finish_reason"] = choice.finish_reason if choice else None
                    if not raw or not raw.strip() or info["finish_reason"] != "stop":
                        info["status"] = "invalid"
                        continue
                    try:
                        parsed = validate(raw) if validate else raw
                    except ValueError:
                        info["status"] = "invalid"
                        if attempt == MAX_ATTEMPTS:
                            raise
                        continue
                    io.write(dest, {"raw": raw, "sha": io.sha(raw)})
                    return parsed
            raise ValueError("empty or truncated ChatECNU response")
