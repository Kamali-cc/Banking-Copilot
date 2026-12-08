"""
Thin, production-minded LLM client (Groq-hosted open-weight models).

* retries with exponential backoff on rate limits / transient network errors
* automatic fallback to a smaller model if the primary keeps failing
* JSON mode with tolerant parsing
* per-call latency + token accounting (feeds the audit log and cost reports)
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass

from copilot.config import settings


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0

    def json(self) -> dict:
        return parse_json(self.text)


def parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise


class LLMClient:
    def __init__(self, api_key: str | None = None):
        from groq import Groq

        key = api_key or settings.groq_api_key
        if not key:
            raise LLMUnavailable("GROQ_API_KEY is not set (copy .env.example to .env)")
        self.client = Groq(api_key=key, max_retries=0, timeout=60)
        self._lock = threading.Lock()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.calls = 0

    def chat(self, messages: list[dict], model: str | None = None, temperature: float = 0.0,
             max_tokens: int = 1024, json_mode: bool = False, fallback: str | None = None,
             retries: int = 4) -> LLMResult:
        from groq import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

        model = model or settings.llm_model
        kwargs: dict = {"model": model, "messages": messages, "temperature": temperature,
                        "max_completion_tokens": max_tokens}
        if model.startswith("openai/gpt-oss"):
            # reasoning models: keep thinking short for latency; hide the trace
            kwargs.update(reasoning_effort="low", include_reasoning=False)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        delay = 1.5
        last_exc: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except RateLimitError as exc:
                last_exc = exc
                retry_after = _retry_after_seconds(exc)
                time.sleep(retry_after if retry_after else delay)
                delay *= 2
                continue
            except (APIConnectionError, APITimeoutError) as exc:
                last_exc = exc
                time.sleep(delay)
                delay *= 2
                continue
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code >= 500:
                    time.sleep(delay)
                    delay *= 2
                    continue
                break  # 4xx other than 429: don't retry the same request
            usage = resp.usage
            result = LLMResult(
                text=(resp.choices[0].message.content or "").strip(),
                model=model,
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )
            with self._lock:
                self.calls += 1
                self.total_prompt_tokens += result.prompt_tokens
                self.total_completion_tokens += result.completion_tokens
            return result

        if fallback and fallback != model:
            return self.chat(messages, model=fallback, temperature=temperature, max_tokens=max_tokens,
                             json_mode=json_mode, fallback=None, retries=2)
        raise LLMUnavailable(f"LLM call failed after {retries} attempts: {last_exc}")

    def classify_injection(self, text: str, retries: int = 1) -> float:
        """Probability that `text` is a prompt-injection / jailbreak (Llama Prompt Guard 2)."""
        import groq

        for attempt in range(retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=settings.prompt_guard_model, messages=[{"role": "user", "content": text[:2000]}])
                return float((resp.choices[0].message.content or "0").strip())
            except groq.RateLimitError as exc:  # Prompt Guard free tier: 30 requests/minute
                if attempt == retries:
                    raise
                time.sleep(_retry_after_seconds(exc) or 2.0 * (attempt + 1))
        raise AssertionError("unreachable")


def _retry_after_seconds(exc: Exception) -> float | None:
    try:
        value = exc.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return min(float(value), 30.0) if value else None
    except Exception:
        return None


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
