"""LLM explanation layer.

Every recommendation ships with a one-line rationale. We *can* generate a sharper
one with an LLM, but three production concerns govern the design:

  1. Observability — every call is traced (Langfuse) with token count, latency and
     cost, so we can see what the agent costs per scan and where it's slow.
  2. Reliability — the network path is optional. No key, a timeout, or a bad
     response all fall back to the deterministic template. A scan never fails
     because an LLM did.
  3. Hallucination guard — the model may only rephrase facts we gave it. We verify
     the euro figure it returns matches ours; if it drifts, we reject the output.

The guarded imports keep the core package installable without the `llm` extra.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import structlog

from ..config import settings
from ..recommender import _template_rationale
from ..schemas import Recommendation
from .prompts import SYSTEM, USER_TEMPLATE

log = structlog.get_logger(__name__)

# Rough blended price for the default model (USD per 1K tokens). Real pricing should
# come from a billing table keyed by model + date.
_PRICE_PER_1K = 0.0003


@dataclass
class ExplainStats:
    calls: int = 0
    llm_used: int = 0
    fallbacks: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    p95_latency_ms: float = 0.0


def _langfuse_observe():
    """Return Langfuse's @observe if available, else a no-op decorator."""
    try:  # pragma: no cover - depends on optional extra
        from langfuse.decorators import observe

        return observe
    except Exception:  # noqa: BLE001
        def _noop(*_a, **_k):
            def wrap(fn):
                return fn
            return wrap
        return _noop


observe = _langfuse_observe()


class Explainer:
    """Wraps recommendation rationales with an optional, observable LLM pass."""

    def __init__(self) -> None:
        self._client = self._make_client()
        self.stats = ExplainStats()
        self._latencies: list[float] = []

    def _make_client(self):
        if not settings.llm_enabled or not settings.openai_api_key:
            return None
        try:  # pragma: no cover - optional extra
            from openai import OpenAI

            return OpenAI(api_key=settings.openai_api_key, timeout=settings.llm_timeout_s)
        except Exception as exc:  # noqa: BLE001
            log.warning("llm_client_unavailable", error=str(exc))
            return None

    def enrich(self, recs: list[Recommendation]) -> list[Recommendation]:
        for r in recs:
            self.stats.calls += 1
            text = self._explain_one(r)
            if text is None:
                self.stats.fallbacks += 1
                continue
            r.rationale = text
            r.explanation_source = "llm"
            self.stats.llm_used += 1
        if self._latencies:
            self._latencies.sort()
            idx = max(int(len(self._latencies) * 0.95) - 1, 0)
            self.stats.p95_latency_ms = round(self._latencies[idx], 1)
        return recs

    @observe(name="explain_recommendation")
    def _explain_one(self, rec: Recommendation) -> str | None:
        if self._client is None:
            return None
        a = rec.anomaly
        prompt = USER_TEMPLATE.format(
            anomaly_type=a.anomaly_type.value,
            app_name=a.app_name,
            monthly_waste=a.monthly_waste,
            severity=a.severity.value,
            evidence=a.evidence,
        )
        t0 = time.perf_counter()
        try:  # pragma: no cover - network path
            resp = self._client.chat.completions.create(
                model=settings.llm_model,
                max_tokens=settings.llm_max_tokens,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                ],
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("llm_call_failed", app=a.app_name, error=str(exc))
            return None

        latency_ms = (time.perf_counter() - t0) * 1000
        self._latencies.append(latency_ms)
        tokens = getattr(resp.usage, "total_tokens", 0) or 0
        self.stats.tokens += tokens
        self.stats.cost_usd = round(self.stats.cost_usd + tokens / 1000 * _PRICE_PER_1K, 6)

        text = (resp.choices[0].message.content or "").strip()
        if not self._passes_guard(text, rec):
            log.info("hallucination_guard_rejected", app=a.app_name, text=text)
            return None
        return text

    @staticmethod
    def _passes_guard(text: str, rec: Recommendation) -> bool:
        """Reject output that (a) is empty/too long, or (b) states a euro figure we
        never computed. This is the cheap, high-value check: numeric drift is the
        failure mode finance actually cares about."""
        if not text or len(text) > 400:
            return False
        stated = {int(round(float(n.replace(",", "")))) for n in re.findall(r"\d[\d,]*", text)}
        allowed = {
            int(round(rec.monthly_savings)),
            int(round(rec.anomaly.monthly_waste)),
            *_evidence_numbers(rec),
        }
        # Any integer in the sentence must be one we supplied (ignore small ordinals).
        return all(n in allowed or n <= 12 for n in stated)


def _evidence_numbers(rec: Recommendation) -> set[int]:
    nums: set[int] = set()
    for v in rec.anomaly.evidence.values():
        if isinstance(v, (int, float)):
            nums.add(int(round(v)))
    return nums


def explain_or_template(recs: list[Recommendation]) -> tuple[list[Recommendation], ExplainStats]:
    """Public entry point. Always returns usable rationales — LLM where it passed the
    guard, template everywhere else."""
    explainer = Explainer()
    enriched = explainer.enrich(recs)
    for r in enriched:
        if r.explanation_source != "llm" and not r.rationale:
            r.rationale = _template_rationale(r.anomaly)
    return enriched, explainer.stats
