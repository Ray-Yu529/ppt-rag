"""OpenAI-compatible chat client with host allowlist, rate limiter and bounded retries.

Never exercised against the real endpoint in phase 2 (only against a localhost test server).
"""
from __future__ import annotations

import os
import time

import requests

from ..ingest.tokens import count_tokens
from .base import LLMClient, LLMError, LLMResponse, LLMTimeout
from .hosts import check_host, redact


class RateLimiter:
    def __init__(self, rpm: float):
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last = 0.0

    def wait(self):
        now = time.monotonic()
        sleep = self._last + self.min_interval - now
        if sleep > 0:
            time.sleep(sleep)
        self._last = time.monotonic()


class OpenAICompatClient(LLMClient):
    def __init__(self, base_url: str, model: str, mode: str, role: str = "generator",
                 rpm: float = 20, connect_timeout: float = 10, read_timeout: float = 120,
                 max_retries: int = 2, backoff: float = 2.0, api_key_env: str = "NVIDIA_API_KEY",
                 temperature: float = 0.0, extra_body: dict | None = None,
                 max_retries_429: int = 5, backoff_429: float = 5.0):
        check_host(base_url, mode)  # fail early, before any connection
        self.base_url, self.model, self.mode, self.role = base_url.rstrip("/"), model, mode, role
        self.timeouts = (connect_timeout, read_timeout)
        self.max_retries, self.backoff, self.temperature = max_retries, backoff, temperature
        self.api_key_env = api_key_env
        self.extra_body = dict(extra_body or {})
        self.max_retries_429, self.backoff_429 = max_retries_429, backoff_429
        self.limiter = RateLimiter(rpm)

    def chat(self, messages, max_tokens=512) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        check_host(url, self.mode)
        key = os.environ.get(self.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": self.temperature, **self.extra_body}
        last = "unknown"
        kind = LLMError
        n_timeout = n_429 = n_5xx = 0
        while True:
            self.limiter.wait()  # also applied to retries: never bypass the limiter
            t0 = time.monotonic()
            wait = 0.0
            try:
                r = requests.post(url, json=body, headers=headers, timeout=self.timeouts)
            except (requests.Timeout, requests.ConnectionError) as e:
                last, kind = f"timeout/connection: {type(e).__name__}", LLMTimeout
                n_timeout += 1
                if n_timeout > self.max_retries:
                    break
                wait = self.backoff * 2 ** (n_timeout - 1)
            else:
                if r.status_code == 200:
                    d = r.json()
                    msg = (d["choices"][0]["message"].get("content") or "")
                    u = d.get("usage") or {}
                    return LLMResponse(
                        msg, d.get("model", self.model),
                        u.get("prompt_tokens") or sum(count_tokens(m["content"]) for m in messages),
                        u.get("completion_tokens") or count_tokens(msg), time.monotonic() - t0)
                last, kind = f"http {r.status_code}", LLMError
                if r.status_code == 404:  # model removed/renamed: stop, do not swap models
                    raise LLMError(redact(f"model not found (404) for {self.model!r}"))
                if r.status_code == 429:  # rate limited: patient backoff, honour Retry-After, never skip the limiter
                    n_429 += 1
                    if n_429 > self.max_retries_429:
                        break
                    try:
                        ra = float(r.headers.get("Retry-After", ""))
                    except ValueError:
                        ra = 0.0
                    wait = min(60.0, max(ra, self.backoff_429 * 2 ** (n_429 - 1)))
                elif r.status_code in (500, 502, 503, 504):
                    n_5xx += 1
                    if n_5xx > self.max_retries:
                        break
                    wait = self.backoff * 2 ** (n_5xx - 1)
                else:
                    raise LLMError(redact(f"http {r.status_code}"))
            time.sleep(wait)
        raise kind(redact(f"giving up (timeouts={n_timeout}, 429={n_429}, 5xx={n_5xx}): {last}"))
