"""Scan orchestration.

One entry point: `scan(snapshot)`. It runs the ML + rule detectors, fuses their
votes, ranks recommendations, and (optionally) enriches rationales with the observed
LLM pass. Structured logs at each stage make a scan traceable end to end.
"""

from __future__ import annotations

import structlog

from .agent import ExplainStats, explain_or_template
from .config import settings
from .detectors import EnsembleScorer, IsolationForestDetector, default_rule_detectors
from .recommender import recommend
from .schemas import AnomalySignal, ScanResult, StackSnapshot

log = structlog.get_logger(__name__)


class SentinelPipeline:
    def __init__(self) -> None:
        self._ml = IsolationForestDetector()
        self._rules = default_rule_detectors()
        self._ensemble = EnsembleScorer()

    def scan(self, snapshot: StackSnapshot, explain: bool = True) -> ScanResult:
        log.info("scan_started", apps=len(snapshot.apps), grants=len(snapshot.grants))

        signals: list[AnomalySignal] = list(self._ml.detect(snapshot))
        for det in self._rules:
            found = det.detect(snapshot)
            signals.extend(found)
            log.debug("detector_ran", detector=det.name, signals=len(found))

        anomalies = self._ensemble.combine(snapshot, signals)
        recs = recommend(anomalies)

        stats: ExplainStats | None = None
        if explain and settings.llm_enabled:
            recs, stats = explain_or_template(recs)
            log.info(
                "explain_done",
                llm_used=stats.llm_used,
                fallbacks=stats.fallbacks,
                tokens=stats.tokens,
                cost_usd=stats.cost_usd,
                p95_ms=stats.p95_latency_ms,
            )

        result = ScanResult(
            scanned_apps=len(snapshot.apps),
            anomalies=anomalies,
            recommendations=recs,
        )
        log.info(
            "scan_complete",
            anomalies=len(anomalies),
            monthly_savings=result.total_monthly_savings,
        )
        return result
