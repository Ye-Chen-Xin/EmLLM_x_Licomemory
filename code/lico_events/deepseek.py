"""Official DeepSeek Flash for non-thinking LoCoMo query parsing, answers and evaluation."""

import json
import time
from datetime import datetime, timedelta, timezone

import httpx

from . import common as io

URL = "https://api.deepseek.com"
MODEL = "deepseek-flash"
BEIJING = timezone(timedelta(hours=8))
MAX_ATTEMPTS = 3


class Pause(Exception):
    """Stop the whole queue, never include server bodies or credentials."""


def connect(key_file):
    # The first line is a platform ID. Never send it as a credential.
    lines = key_file.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2 or any(line.strip() for line in lines[2:]):
        raise Pause("expected the DeepSeek API key on line 2")
    key = lines[1].strip()
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise Pause("invalid DeepSeek key file")
    return httpx.Client(
        base_url=URL,
        headers={"Authorization": "Bearer " + key},
        follow_redirects=False,
        timeout=httpx.Timeout(180, connect=15),
    )


def check_balance(client):
    try:
        response = client.get("/user/balance")
    except httpx.HTTPError as exc:
        raise Pause(f"DeepSeek balance: {type(exc).__name__}") from None
    if response.status_code != 200:
        raise Pause(f"DeepSeek balance HTTP {response.status_code}")
    if not response.json().get("is_available"):
        raise Pause("DeepSeek balance unavailable")


def usage_stats(usage, started):
    # https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
    # Weekday public holidays may be overestimated. The provider's bill is authoritative.
    t = started.astimezone(BEIJING)
    peak = t.weekday() < 5 and (9 <= t.hour < 12 or 14 <= t.hour < 18)
    tokens = usage["prompt_tokens"]
    cached = usage.get("prompt_cache_hit_tokens")
    if cached is None:
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    output = usage["completion_tokens"]
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    cost = (tokens - cached + cached * 0.02 + output * 4) * (2 if peak else 1)
    return {
        "input_tokens": tokens,
        "cached_tokens": cached,
        "output_tokens": output,
        "reasoning_tokens": reasoning,
        "estimated_cny": round(cost / 1_000_000, 8),
    }


class Flash:
    def __init__(self, folder, client, profile, role, stopped):
        io.require(role in ("query", "answer", "judge"), "invalid QA role")
        io.require(
            profile["id"] == MODEL
            and profile["base_url"] == URL
            and profile["thinking"] == "disabled",
            "unexpected Flash configuration",
        )
        self.folder, self.client, self.profile = folder, client, profile
        self.role, self.stopped = role, stopped

    def record(self, **values):
        path = self.folder / "usage.json"
        with io.lock(self.folder):
            state = json.loads(path.read_bytes()) if path.exists() else {}
            for k, v in values.items():
                state[k] = round(state.get(k, 0) + v, 8)
            io.write(path, state)

    def pause(self, message):
        self.stopped.set()
        raise Pause(message)

    def __call__(self, prompt, validate=None):
        if self.role == "judge":
            io.require(callable(validate), "judge requires a verdict validator")
        key = io.sha([self.role, self.profile, prompt])
        folder = self.folder / "responses" / key
        dest = folder / "response.json"
        with io.lock(folder):
            if self.stopped.is_set():
                raise Pause("queue paused")
            if dest.exists():
                saved = json.loads(dest.read_bytes())
                io.require(saved["checksum"] == io.sha([key, saved["raw"]]), "bad Flash cache")
                with io.span(self.role, cache_hit=True, model_id=MODEL):
                    return validate(saved["raw"]) if validate else saved["raw"]
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if self.stopped.is_set():
                    raise Pause("queue paused")
                with io.span(
                    self.role, cache_hit=False, model_id=MODEL, attempt=attempt, prompt_hash=key
                ) as info:
                    self.record(requests=1, **{self.role + "_requests": 1})
                    started = datetime.now(timezone.utc)
                    try:
                        response = self.client.post(
                            "/chat/completions",
                            json={
                                "model": MODEL,
                                "messages": [{"role": "user", "content": prompt}],
                                "thinking": {"type": "disabled"},
                                "stream": False,
                                "temperature": self.profile["temperature"],
                                "max_tokens": self.profile["max_tokens"],
                            },
                        )
                        status = response.status_code
                    except httpx.HTTPError:
                        status = 0
                    if status != 200:
                        info.update(status="api_error", http_status=status)
                        if attempt == MAX_ATTEMPTS or (
                            status < 500 and status not in (0, 408, 409, 429)
                        ):
                            self.pause(
                                f"DeepSeek HTTP {status}" if status else "DeepSeek network error"
                            )
                        time.sleep((10 if status == 429 else 3) * attempt)
                        continue
                    try:
                        reply = response.json()
                        stats = usage_stats(reply["usage"], started)
                        choice = reply["choices"][0]
                        message = choice["message"]
                    except (ValueError, TypeError, IndexError, KeyError):
                        self.pause("unexpected DeepSeek response")
                    self.record(**stats)
                    info.update(stats, finish_reason=choice.get("finish_reason"))
                    if stats["reasoning_tokens"] or message.get("reasoning_content"):
                        self.pause("unexpected reasoning output")
                    raw = message.get("content")
                    if not raw or not raw.strip() or choice.get("finish_reason") != "stop":
                        info["status"] = "invalid"
                        continue
                    try:
                        result = validate(raw) if validate else raw
                    except ValueError:
                        info["status"] = "invalid"
                        if attempt == MAX_ATTEMPTS:
                            raise
                        continue
                    io.write(
                        dest,
                        {
                            "raw": raw,
                            "checksum": io.sha([key, raw]),
                            "usage": stats,
                            "model": reply.get("model"),
                        },
                    )
                    return result
            raise ValueError("empty or truncated DeepSeek response")
