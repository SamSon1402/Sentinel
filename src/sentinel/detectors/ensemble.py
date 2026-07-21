"""Ensemble.

Collapses many `AnomalySignal`s into one `Anomaly` per (app, type). The final
score blends the rule score with the ML novelty prior for the same app; confidence
reflects agreement between the two sources. Monthly waste is computed here so the
downstream recommender only has to rank, not recompute.
"""

from __future__ import annotations

from ..config import settings
from ..schemas import (
    Anomaly,
    AnomalySignal,
    AnomalyType,
    AppRecord,
    StackSnapshot,
)


class EnsembleScorer:
    def __init__(self, rule_weight: float | None = None, ml_weight: float | None = None) -> None:
        self.rule_weight = rule_weight if rule_weight is not None else settings.rule_weight
        self.ml_weight = ml_weight if ml_weight is not None else settings.ml_weight

    def combine(
        self, snapshot: StackSnapshot, signals: list[AnomalySignal]
    ) -> list[Anomaly]:
        apps: dict[str, AppRecord] = {a.app_id: a for a in snapshot.apps}
        ml_prior = {
            s.app_id: s.score for s in signals if s.detector == "isolation_forest"
        }
        typed = [s for s in signals if s.anomaly_type is not None]

        anomalies: list[Anomaly] = []
        for sig in typed:
            app = apps.get(sig.app_id)
            if app is None:
                continue
            prior = ml_prior.get(sig.app_id, 0.0)
            score = self.rule_weight * sig.score + self.ml_weight * prior
            confidence = self._confidence(sig.score, prior)
            anomalies.append(
                Anomaly(
                    anomaly_type=sig.anomaly_type,  # type: ignore[arg-type]
                    app_id=app.app_id,
                    app_name=app.name,
                    score=round(min(score, 0.99), 4),
                    confidence=round(confidence, 4),
                    monthly_waste=self._waste(sig.anomaly_type, app, sig),  # type: ignore[arg-type]
                    evidence={**sig.evidence, "novelty_prior": round(prior, 4)},
                )
            )
        # De-duplicate: keep the strongest anomaly per (app, type).
        best: dict[tuple[str, AnomalyType], Anomaly] = {}
        for a in anomalies:
            key = (a.app_id, a.anomaly_type)
            if key not in best or a.score > best[key].score:
                best[key] = a
        return sorted(best.values(), key=lambda a: a.score, reverse=True)

    @staticmethod
    def _confidence(rule_score: float, prior: float) -> float:
        # High when the rule is strong and the ML prior agrees; penalise disagreement.
        agreement = 1.0 - abs(rule_score - prior)
        return max(0.5, min(0.6 * rule_score + 0.4 * agreement, 0.99))

    @staticmethod
    def _waste(atype: AnomalyType, app: AppRecord, sig: AnomalySignal) -> float:
        """Euro/month recoverable. Conservative on purpose — we would rather
        under-promise a saving than have finance find a gap at renewal."""
        unused = max(app.seats_purchased - app.seats_active_30d, 0)
        match atype:
            case AnomalyType.IDLE_SEATS:
                return round(unused * app.cost_per_seat * 0.85, 2)
            case AnomalyType.GHOST_LICENCE:
                ghosts = int(sig.evidence.get("ghost_accounts", 0))  # type: ignore[arg-type]
                return round(ghosts * app.cost_per_seat, 2)
            case AnomalyType.SHADOW_IT:
                return round(app.monthly_cost * 0.40, 2)
            case AnomalyType.PRIVILEGE_DRIFT:
                return round(app.monthly_cost * 0.12, 2)  # mostly risk, small $ proxy
            case AnomalyType.REDUNDANT_TOOL:
                return round(app.monthly_cost * 0.90, 2)
        return 0.0
