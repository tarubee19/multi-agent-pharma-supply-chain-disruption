"""
Phase 7 - configurable LLM interface (one provider/model shared by all LLM-powered agents).

Environment variables (never hard-code keys):
    MAPSC_LLM_PROVIDER   openai | anthropic | mock | none          (default: none -> deterministic fallback)
    MAPSC_LLM_MODEL      provider model name
    MAPSC_LLM_API_KEY    API key (read from the environment only)
    MAPSC_LLM_BASE_URL   optional (OpenAI-compatible endpoints)
    MAPSC_LLM_TIMEOUT    seconds (default 20);  MAPSC_LLM_MAX_TOKENS (default 300)
    MAPSC_LLM_PRICE_IN / MAPSC_LLM_PRICE_OUT   USD per 1k tokens, for the cost estimate (default 0)

The LLM only ever returns JSON choosing among enumerated options (validated by the caller) or short narrative text over
recorded facts. Plain HTTPS via urllib: no SDK dependency. Every call is recorded (provider, model, latency, tokens,
success) in `self.calls`.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field


class LLMUnavailable(RuntimeError):
    pass


@dataclass
class LLMCall:
    agent: str
    purpose: str
    provider: str
    model: str
    ok: bool
    latency_s: float
    tokens_in: int
    tokens_out: int
    estimated: bool
    error: str = ""


@dataclass
class LLMClient:
    provider: str = "none"
    model: str = ""
    api_key: str = field(default="", repr=False)
    base_url: str = ""
    timeout: float = 20.0
    max_tokens: int = 300
    price_in: float = 0.0
    price_out: float = 0.0
    mock_fn: object = None                  # mock: callable(agent, purpose, prompt) -> str
    calls: list = field(default_factory=list)

    @classmethod
    def from_env(cls, mock_fn=None):
        e = os.environ.get
        return cls(provider=e("MAPSC_LLM_PROVIDER", "none").lower(), model=e("MAPSC_LLM_MODEL", ""),
                   api_key=e("MAPSC_LLM_API_KEY", ""), base_url=e("MAPSC_LLM_BASE_URL", ""),
                   timeout=float(e("MAPSC_LLM_TIMEOUT", "20")), max_tokens=int(e("MAPSC_LLM_MAX_TOKENS", "300")),
                   price_in=float(e("MAPSC_LLM_PRICE_IN", "0")), price_out=float(e("MAPSC_LLM_PRICE_OUT", "0")), mock_fn=mock_fn)

    @property
    def available(self):
        if self.provider == "mock":
            return self.mock_fn is not None
        return self.provider in ("openai", "anthropic") and bool(self.api_key) and bool(self.model)

    def describe(self):
        return dict(provider=self.provider, model=self.model, base_url=self.base_url or None, timeout=self.timeout,
                    max_tokens=self.max_tokens, temperature=0.0, key_present=bool(self.api_key))

    def complete(self, agent, purpose, system, prompt):
        """Returns text, or raises LLMUnavailable. Always records the call."""
        t0 = time.time()
        if not self.available:
            self.calls.append(LLMCall(agent, purpose, self.provider, self.model, False, 0.0, 0, 0, True, "unavailable"))
            raise LLMUnavailable(f"LLM provider '{self.provider}' not available")
        try:
            if self.provider == "mock":
                txt = self.mock_fn(agent, purpose, prompt)
                ti, to, est = (len(system) + len(prompt)) // 4, len(txt) // 4, True
            elif self.provider == "openai":
                txt, ti, to = self._openai(system, prompt); est = False
            else:
                txt, ti, to = self._anthropic(system, prompt); est = False
            self.calls.append(LLMCall(agent, purpose, self.provider, self.model, True, time.time() - t0, ti, to, est))
            return txt
        except Exception as ex:                                              # timeout, HTTP error, mock failure
            self.calls.append(LLMCall(agent, purpose, self.provider, self.model, False, time.time() - t0, 0, 0, True,
                                      f"{type(ex).__name__}: {str(ex)[:120]}"))
            raise LLMUnavailable(str(ex)) from ex

    def _post(self, url, headers, body):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode())

    def _openai(self, system, prompt):
        url = (self.base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        r = self._post(url, {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                       dict(model=self.model, temperature=0, max_tokens=self.max_tokens,
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}]))
        u = r.get("usage", {})
        return r["choices"][0]["message"]["content"], int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))

    def _anthropic(self, system, prompt):
        url = (self.base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        r = self._post(url, {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                       dict(model=self.model, max_tokens=self.max_tokens, temperature=0, system=system,
                            messages=[{"role": "user", "content": prompt}]))
        u = r.get("usage", {})
        return "".join(b.get("text", "") for b in r.get("content", [])), int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))

    def usage(self):
        ok = [c for c in self.calls if c.ok]
        ti, to = sum(c.tokens_in for c in ok), sum(c.tokens_out for c in ok)
        return dict(calls=len(self.calls), ok=len(ok), failed=len(self.calls) - len(ok), tokens_in=ti, tokens_out=to,
                    tokens_estimated=any(c.estimated for c in ok),
                    est_cost_usd=ti / 1000 * self.price_in + to / 1000 * self.price_out,
                    latency_s=sum(c.latency_s for c in self.calls))


def parse_json_choice(text, key, allowed):
    """Extract {key: value} from LLM text; value must be in `allowed`. Returns (value, payload) or raises ValueError."""
    s = text.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object")
    obj = json.loads(s[i:j + 1])
    v = obj.get(key)
    if v not in allowed:
        raise ValueError(f"{key}={v!r} not in allowed {sorted(map(str, allowed))}")
    return v, obj


# ------------------------------------------------------------------------------------------------ deterministic mock
def mock_llm(agent, purpose, prompt):
    """Deterministic stand-in used for tests and for B3 when no provider is configured. It is NOT a reasoning model: it
    applies the documented priority order to the allowed options it is shown (plumbing / validation / fallback test)."""
    try:
        data = json.loads(prompt[prompt.find("{"):prompt.rfind("}") + 1])
    except Exception:
        data = {}
    if purpose == "route":
        allowed = data.get("allowed_actions", ["audit"])
        sugg = data.get("rule_suggestion")
        return json.dumps(dict(action=sugg if sugg in allowed else allowed[0], reason="mock: follows documented priority"))
    if purpose == "interpret_alert":
        cands = data.get("candidates", [])
        code = data.get("text", "")
        pick = next((c for c in cands if c.split("-", 1)[-1] in code), "unknown")
        return json.dumps(dict(candidate=pick, event_type="unknown", reason="mock: exact site code match only"))
    if purpose == "explain":
        return data.get("template", "")
    return "{}"


def failing_mock(agent, purpose, prompt):
    raise TimeoutError("simulated LLM timeout")


def garbage_mock(agent, purpose, prompt):
    return "I think we should optimise everything! probability=0.93"
