"""Provider-agnostic LLM client with token/cost/latency accounting.

All supported providers (Groq, Ollama, any OpenAI-compatible server) expose the OpenAI
chat-completions API, so a single client covers them. In "offline" mode, agents supply a
deterministic heuristic function instead; calls are still logged (at zero cost) so the
trace and cost dashboards behave identically.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from . import config as cfg
from .db import Store

OFFLINE_MODEL = "offline-heuristic"


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) used when the provider returns no usage."""
    return max(1, len(text) // 4)


def price_for(settings: dict, model: str) -> tuple[float, float]:
    """USD per 1M input/output tokens for a model (falls back to the 'default' price)."""
    pricing = settings.get("pricing", {}) or {}
    p = pricing.get(model) or pricing.get("default") or [0.0, 0.0]
    return float(p[0]), float(p[1])


def cost_usd(settings: dict, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Cost of one call in USD from its token counts."""
    pin, pout = price_for(settings, model)
    return prompt_tokens / 1e6 * pin + completion_tokens / 1e6 * pout


def parse_json_loose(text: str) -> dict:
    """Parse a JSON object from an LLM response, tolerating code fences / surrounding prose."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # strip <think> blocks emitted by reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise ValueError("No JSON object found in model response")


class LLMClient:
    """LLM client used by all agents: one OpenAI-compatible API for every provider, plus offline fallbacks."""
    def __init__(self, settings: dict, store: Store | None = None,
                 run_id: str | None = None, doc_id: str | None = None):
        self.settings = settings
        self.store = store
        self.run_id = run_id
        self.doc_id = doc_id
        self.provider = cfg.get(settings, "llm.provider", "offline")
        self._client = None

    # ------------------------------------------------------------------ helpers
    @property
    def is_offline(self) -> bool:
        """True when no LLM provider is configured (deterministic heuristics are used)."""
        return self.provider == "offline"

    def model_for(self, agent: str) -> str:
        """Model configured for an agent (or the offline pseudo-model)."""
        if self.is_offline:
            return OFFLINE_MODEL
        return cfg.get(self.settings, f"agents.{agent}.model", "llama-3.3-70b-versatile")

    def agent_enabled(self, agent: str) -> bool:
        """Whether an agent is allowed to call the LLM."""
        return bool(cfg.get(self.settings, f"agents.{agent}.enabled", True))

    def _openai(self):
        if self._client is None:
            from openai import OpenAI  # imported lazily so offline mode needs no SDK

            base_url = cfg.get(self.settings, f"llm.providers.{self.provider}.base_url")
            if not base_url:
                raise RuntimeError(f"No base_url configured for provider '{self.provider}'")
            key = cfg.api_key_for(self.settings, self.provider)
            if not key:
                if self.provider == "ollama":
                    key = "ollama"
                else:
                    env = cfg.get(self.settings, f"llm.providers.{self.provider}.api_key_env")
                    raise RuntimeError(f"API key missing: set {env} in your environment or .env file")
            self._client = OpenAI(
                base_url=base_url, api_key=key,
                timeout=cfg.get(self.settings, "llm.timeout_seconds", 90),
                max_retries=cfg.get(self.settings, "llm.max_retries", 2),
            )
        return self._client

    def _log(self, **rec: Any) -> None:
        if self.store is None:
            return
        rec.setdefault("run_id", self.run_id)
        rec.setdefault("doc_id", self.doc_id)
        rec.setdefault("provider", self.provider)
        self.store.log_llm_call(rec)

    # ------------------------------------------------------------------ core call
    def chat(self, agent: str, purpose: str, messages: list[dict], *, json_mode: bool = False,
             offline_fn: Callable[[], Any] | None = None) -> tuple[str, dict]:
        """Run one chat completion. Returns (text, usage_record)."""
        prompt_text = "\n\n".join(m["content"] for m in messages)
        started = time.perf_counter()

        if self.is_offline or not self.agent_enabled(agent):
            if offline_fn is None:
                raise RuntimeError(f"Agent '{agent}' has no offline fallback")
            result = offline_fn()
            text = result if isinstance(result, str) else json.dumps(result)
            latency = (time.perf_counter() - started) * 1000
            usage = {"prompt_tokens": estimate_tokens(prompt_text),
                     "completion_tokens": estimate_tokens(text), "cost_usd": 0.0,
                     "model": OFFLINE_MODEL, "latency_ms": latency}
            self._log(agent=agent, purpose=purpose, provider="offline", model=OFFLINE_MODEL,
                      prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"],
                      total_tokens=usage["prompt_tokens"] + usage["completion_tokens"], cost_usd=0.0,
                      latency_ms=latency, success=1, error=None,
                      prompt_preview=prompt_text[:4000], response_preview=text[:4000])
            return text, usage

        model = self.model_for(agent)
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": cfg.get(self.settings, "llm.temperature", 0.0),
            "max_tokens": cfg.get(self.settings, f"agents.{agent}.max_tokens", 1500),
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = self._openai().chat.completions.create(**kwargs)
        except Exception as exc:  # log the failure, then re-raise for the agent to handle
            latency = (time.perf_counter() - started) * 1000
            self._log(agent=agent, purpose=purpose, model=model, prompt_tokens=estimate_tokens(prompt_text),
                      completion_tokens=0, total_tokens=estimate_tokens(prompt_text), cost_usd=0.0,
                      latency_ms=latency, success=0, error=str(exc)[:1000],
                      prompt_preview=prompt_text[:4000], response_preview=None)
            raise
        latency = (time.perf_counter() - started) * 1000
        text = resp.choices[0].message.content or ""
        u = getattr(resp, "usage", None)
        pt = getattr(u, "prompt_tokens", None) or estimate_tokens(prompt_text)
        ct = getattr(u, "completion_tokens", None) or estimate_tokens(text)
        cost = cost_usd(self.settings, model, pt, ct)
        self._log(agent=agent, purpose=purpose, model=model, prompt_tokens=pt, completion_tokens=ct,
                  total_tokens=pt + ct, cost_usd=cost, latency_ms=latency, success=1, error=None,
                  prompt_preview=prompt_text[:4000], response_preview=text[:4000])
        return text, {"prompt_tokens": pt, "completion_tokens": ct, "cost_usd": cost,
                      "model": model, "latency_ms": latency}

    def json(self, agent: str, purpose: str, system: str, user: str,
             offline_fn: Callable[[], dict] | None = None) -> tuple[dict, dict]:
        """Chat call expecting a JSON object. Falls back to offline_fn if the model output is unusable."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text, usage = self.chat(agent, purpose, messages, json_mode=True, offline_fn=offline_fn)
            return parse_json_loose(text), usage
        except Exception as exc:
            if offline_fn is None or self.is_offline:
                raise
            data = offline_fn()
            data["_fallback_reason"] = f"LLM call failed, used heuristic fallback: {str(exc)[:300]}"
            return data, {"model": OFFLINE_MODEL, "cost_usd": 0.0, "fallback": True}

    def test_connection(self) -> tuple[bool, str]:
        """Send a tiny prompt to verify provider, key and model; returns (ok, message)."""
        if self.is_offline:
            return True, "Offline mode - no LLM connection needed."
        try:
            text, usage = self.chat("rag_chat", "connection_test",
                                    [{"role": "user", "content": "Reply with the single word: ready"}])
            return True, f"OK - {usage['model']} replied '{text.strip()[:40]}' in {usage['latency_ms']:.0f} ms"
        except Exception as exc:
            return False, str(exc)
