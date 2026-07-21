"""Recommender.

Anomalies are findings; recommendations are decisions. This layer attaches a
concrete action and ranks by expected value — savings weighted by severity — so the
list an IT lead sees is already in the order they should work it.
"""

from __future__ import annotations

from .schemas import Anomaly, AnomalyType, Recommendation, Severity

_ACTION: dict[AnomalyType, str] = {
    AnomalyType.IDLE_SEATS: "Downgrade to active seats",
    AnomalyType.GHOST_LICENCE: "Revoke offboarded access & reclaim seats",
    AnomalyType.SHADOW_IT: "Bring under SSO or block",
    AnomalyType.PRIVILEGE_DRIFT: "Right-size admin roles to least privilege",
    AnomalyType.REDUNDANT_TOOL: "Consolidate onto the incumbent tool",
}

_SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.CRITICAL: 1.4,
    Severity.HIGH: 1.2,
    Severity.MEDIUM: 1.0,
    Severity.LOW: 0.8,
}


def _template_rationale(a: Anomaly) -> str:
    """Deterministic fallback used when the LLM explainer is disabled or fails.
    Intentionally factual — every number here is one we computed, not one a model
    guessed."""
    ev = a.evidence
    match a.anomaly_type:
        case AnomalyType.IDLE_SEATS:
            return (
                f"{a.app_name} is running at {ev.get('utilisation', 0):.0%} seat "
                f"utilisation. {ev.get('unused_seats', 0)} seats went unopened in 30 days."
            )
        case AnomalyType.GHOST_LICENCE:
            return (
                f"{ev.get('ghost_accounts', 0)} offboarded users still hold active "
                f"access to {a.app_name}, {ev.get('admin_ghosts', 0)} of them admin."
            )
        case AnomalyType.SHADOW_IT:
            return f"{a.app_name} was found outside the IdP with no SSO enforced."
        case AnomalyType.PRIVILEGE_DRIFT:
            return (
                f"{ev.get('admin_ratio', 0):.0%} of active {a.app_name} users hold admin "
                f"scope, above the {ev.get('baseline', 0):.0%} baseline."
            )
        case AnomalyType.REDUNDANT_TOOL:
            peers = ", ".join(ev.get("peers", [])) or "another tool"  # type: ignore[arg-type]
            return f"{a.app_name} overlaps with {peers} and sits at low usage."
    return f"Anomaly detected on {a.app_name}."


def recommend(anomalies: list[Anomaly]) -> list[Recommendation]:
    recs: list[Recommendation] = []
    for a in anomalies:
        recs.append(
            Recommendation(
                anomaly=a,
                action=_ACTION[a.anomaly_type],
                rationale=_template_rationale(a),
                monthly_savings=a.monthly_waste,
            )
        )
    # Expected value = savings * severity weight * confidence.
    recs.sort(
        key=lambda r: r.monthly_savings
        * _SEVERITY_WEIGHT[r.anomaly.severity]
        * r.anomaly.confidence,
        reverse=True,
    )
    for i, r in enumerate(recs, start=1):
        r.priority = i
    return recs
