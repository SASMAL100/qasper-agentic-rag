"""Provider-agnostic LLM layer with an on-disk cache (so re-runs and resumed runs cost nothing).

Select the provider with env vars:
    LLM_PROVIDER = anthropic | openai | ollama | mock      (default: anthropic)
    LLM_MODEL    = model name (defaults below)
    ANTHROPIC_API_KEY / OPENAI_API_KEY as usual; OLLAMA_BASE_URL (default http://localhost:11434/v1)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from typing import Optional

from .config import Config

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4.1-mini", "ollama": "llama3.1:8b", "mock": "mock"}


class LLM:
    provider = "base"
    model = "base"

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete(self, task: str, system: str, user: str, max_tokens: int = 512) -> str:
        raise NotImplementedError


class AnthropicLLM(LLM):
    provider = "anthropic"

    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic(max_retries=6)

    def complete(self, task, system, user, max_tokens=512):
        msg = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=0.0, system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


class OpenAICompatLLM(LLM):
    """OpenAI and any OpenAI-compatible server (Ollama, vLLM, LM Studio...)."""

    def __init__(self, model: str, provider: str = "openai"):
        from openai import OpenAI

        self.provider, self.model = provider, model
        if provider == "ollama":
            self.client = OpenAI(base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                                 api_key="ollama", max_retries=3)
        else:
            self.client = OpenAI(max_retries=6)

    def complete(self, task, system, user, max_tokens=512):
        extra = {}
        effort = os.environ.get("LLM_REASONING_EFFORT")  # optional: e.g. "low" / "none" for reasoning models
        if effort:
            extra["reasoning_effort"] = effort
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        budget, text = max_tokens, ""
        for _ in range(2):
            kwargs = dict(model=self.model, temperature=0.0, messages=messages, **extra)
            try:
                r = self.client.chat.completions.create(max_tokens=budget, **kwargs)
            except Exception as e:  # newer OpenAI models want max_completion_tokens
                if "max_completion_tokens" in str(e):
                    r = self.client.chat.completions.create(max_completion_tokens=budget, **kwargs)
                else:
                    raise
            choice = r.choices[0]
            text = choice.message.content or ""
            if text.strip() or choice.finish_reason != "length":
                return text
            budget = min(budget * 8, 8192)  # reasoning models can spend the whole budget on hidden thinking
        return text


class MockLLM(LLM):
    """Deterministic heuristic 'LLM' for tests and --toy mode (no network, no keys)."""

    provider, model = "mock", "mock"

    @staticmethod
    def _toks(s):
        from .textutils import tokenize
        return set(tokenize(s))

    def complete(self, task, system, user, max_tokens=512):
        if task == "rewrite":
            q = re.search(r"Question: (.*)", user)
            return json.dumps({"query": (q.group(1) if q else "") + " method details results"})
        excerpts = re.findall(r"^\[(\d+)\] .*?\n(.*?)(?=\n\[\d+\] |\Z)", user, re.S | re.M)
        q = re.search(r"Question: (.*)", user)
        qt = self._toks(q.group(1) if q else "")
        best, best_ov, best_n = "", 0.0, 1
        for n, body in excerpts:
            for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
                ov = len(qt & self._toks(sent)) / max(len(qt), 1)
                if ov > best_ov:
                    best, best_ov, best_n = sent, ov, int(n)
        if task == "grade":
            return json.dumps({"sufficient": best_ov >= 0.3, "missing": "" if best_ov >= 0.3 else "more specific details"})
        if task == "generate":
            if best_ov < 0.25:
                return json.dumps({"answerable": False, "answer": "Unanswerable", "citations": []})
            return json.dumps({"answerable": True, "answer": best, "citations": [best_n]})
        if task == "judge_correct":
            return json.dumps({"verdict": "correct"})
        if task == "judge_faithful":
            return json.dumps({"supported": True})
        return "{}"


class QuotaExhausted(RuntimeError):
    """Raised when the provider keeps answering 429 after patient retries (e.g. daily free-tier quota used up)."""


def _is_rate_limit(e: Exception) -> bool:
    t = f"{type(e).__name__} {e}".lower()
    return any(k in t for k in ("429", "ratelimit", "rate limit", "resource_exhausted", "quota"))


class ResilientLLM(LLM):
    """Waits and retries on rate limits (10s, 20s, 40s, 60s...), optionally throttles to LLM_RPM requests/minute.
    Sits *inside* the cache, so cache hits never consume quota."""

    DELAYS = (10, 20, 40, 60, 60, 60)

    def __init__(self, inner: LLM, rpm: Optional[float] = None):
        self.inner, self.provider, self.model = inner, inner.provider, inner.model
        self.rpm = float(os.environ.get("LLM_RPM") or 0) if rpm is None else rpm
        self._lock, self._next = threading.Lock(), 0.0

    def _throttle(self):
        if self.rpm <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + 60.0 / self.rpm
        if wait:
            time.sleep(wait)

    def complete(self, task, system, user, max_tokens=512):
        last = None
        for i in range(len(self.DELAYS) + 1):
            self._throttle()
            try:
                return self.inner.complete(task, system, user, max_tokens)
            except Exception as e:
                if not _is_rate_limit(e):
                    raise
                last = e
                if i < len(self.DELAYS):
                    time.sleep(self.DELAYS[i])
        raise QuotaExhausted(f"rate limit persisted after {len(self.DELAYS)} retries: {last}")


class CachedLLM(LLM):
    def __init__(self, inner: LLM, path: str):
        self.inner, self.provider, self.model = inner, inner.provider, inner.model
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self.lock = threading.Lock()

    def complete(self, task, system, user, max_tokens=512):
        key = hashlib.sha256("\x00".join([self.inner.id, task, system, user, str(max_tokens)]).encode()).hexdigest()
        with self.lock:
            row = self.conn.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        if row:
            return row[0]
        out = self.inner.complete(task, system, user, max_tokens)
        if out and out.strip():  # never cache empty replies
            with self.lock:
                self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, out))
                self.conn.commit()
        return out


def get_llm(cfg: Optional[Config] = None, provider: Optional[str] = None, model: Optional[str] = None,
            cache: bool = True) -> LLM:
    cfg = cfg or Config()
    provider = "mock" if cfg.toy else (provider or os.environ.get("LLM_PROVIDER") or "anthropic").lower()
    model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODELS.get(provider, "")
    if provider == "anthropic":
        llm: LLM = AnthropicLLM(model)
    elif provider in ("openai", "ollama"):
        llm = OpenAICompatLLM(model, provider)
    elif provider == "mock":
        return MockLLM()
    else:
        raise ValueError(f"unknown LLM provider {provider!r}")
    llm = ResilientLLM(llm)
    return CachedLLM(llm, cfg.llm_cache_path) if cache else llm


def parse_json(text: str) -> Optional[dict]:
    """Extract the first JSON object from an LLM reply (tolerates code fences / chatter)."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
