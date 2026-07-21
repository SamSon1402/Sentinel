"""Rule detectors.

These encode the domain knowledge that a good IT lead already has. They are
deterministic, cheap, and fully explainable — each one attaches the exact evidence
that triggered it, so a recommendation is never a black box. The ML prior only
re-ranks these; it never invents an anomaly on its own.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from ..config import settings
from ..schemas import AnomalySignal, AnomalyType, GrantStatus, StackSnapshot


def _now() -> datetime:
    return datetime.now(timezone.utc)


class IdleSeatsDetector:
    name = "idle_seats"

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        out: list[AnomalySignal] = []
        for app in snapshot.apps:
            if app.seats_purchased == 0 or app.utilisation >= settings.idle_seat_threshold:
                continue
            unused = app.seats_purchased - app.seats_active_30d
            # Score scales with how idle the tool is; a mostly-empty seat pool is worse.
            score = min(0.30 + (1 - app.utilisation) * 0.55, 0.95)
            out.append(
                AnomalySignal(
                    detector=self.name,
                    app_id=app.app_id,
                    anomaly_type=AnomalyType.IDLE_SEATS,
                    score=round(score, 4),
                    evidence={
                        "utilisation": app.utilisation,
                        "unused_seats": unused,
                        "unused_cost": round(unused * app.cost_per_seat, 2),
                    },
                )
            )
        return out


class GhostLicenceDetector:
    name = "ghost_licence"

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        cutoff = _now() - timedelta(days=settings.ghost_grace_days)
        out: list[AnomalySignal] = []
        for app in snapshot.apps:
            ghosts = [
                g
                for g in snapshot.grants_for(app.app_id)
                if g.status is GrantStatus.OFFBOARDED
                and g.last_active is not None
                and g.last_active > cutoff
            ]
            if not ghosts:
                continue
            # More retained accounts (and admin ones) => higher score.
            admin_ghosts = sum(1 for g in ghosts if g.is_admin)
            score = min(0.65 + 0.08 * len(ghosts) + 0.10 * admin_ghosts, 0.97)
            out.append(
                AnomalySignal(
                    detector=self.name,
                    app_id=app.app_id,
                    anomaly_type=AnomalyType.GHOST_LICENCE,
                    score=round(score, 4),
                    evidence={
                        "ghost_accounts": len(ghosts),
                        "admin_ghosts": admin_ghosts,
                        "emails": [g.email for g in ghosts][:5],
                    },
                )
            )
        return out


class ShadowITDetector:
    name = "shadow_it"

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        out: list[AnomalySignal] = []
        for app in snapshot.apps:
            # Only the discovery agent sees tools that never touched the IdP; absence
            # of SSO on such a tool is the classic shadow-IT signature.
            if app.discovered_via.value == "agent" and not app.has_sso:
                out.append(
                    AnomalySignal(
                        detector=self.name,
                        app_id=app.app_id,
                        anomaly_type=AnomalyType.SHADOW_IT,
                        score=0.78,
                        evidence={"has_sso": app.has_sso, "discovered_via": "agent"},
                    )
                )
        return out


class PrivilegeDriftDetector:
    name = "privilege_drift"

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        out: list[AnomalySignal] = []
        for app in snapshot.apps:
            grants = [g for g in snapshot.grants_for(app.app_id) if g.status is GrantStatus.ACTIVE]
            if len(grants) < 4:
                continue  # too small to reason about a baseline
            admin_ratio = sum(g.is_admin for g in grants) / len(grants)
            if admin_ratio <= settings.privilege_admin_ratio:
                continue
            score = min(0.45 + (admin_ratio - settings.privilege_admin_ratio) * 1.5, 0.9)
            out.append(
                AnomalySignal(
                    detector=self.name,
                    app_id=app.app_id,
                    anomaly_type=AnomalyType.PRIVILEGE_DRIFT,
                    score=round(score, 4),
                    evidence={
                        "admin_ratio": round(admin_ratio, 3),
                        "baseline": settings.privilege_admin_ratio,
                        "active_grants": len(grants),
                    },
                )
            )
        return out


class RedundantToolDetector:
    name = "redundant_tool"

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        out: list[AnomalySignal] = []
        by_category: dict[str, list] = {}
        for app in snapshot.apps:
            by_category.setdefault(app.category, []).append(app)

        for category, apps in by_category.items():
            if category == "uncategorised" or len(apps) < 2:
                continue
            # In a category with overlap, low-usage tools are consolidation candidates —
            # the team has usually already voted with their feet for the other one.
            for app in apps:
                if app.utilisation < settings.redundant_util_ceiling:
                    out.append(
                        AnomalySignal(
                            detector=self.name,
                            app_id=app.app_id,
                            anomaly_type=AnomalyType.REDUNDANT_TOOL,
                            score=round(0.35 + (1 - app.utilisation) * 0.2, 4),
                            evidence={
                                "category": category,
                                "peers": [a.name for a in apps if a.app_id != app.app_id],
                                "utilisation": app.utilisation,
                            },
                        )
                    )
        return out


def default_rule_detectors() -> list:
    return [
        IdleSeatsDetector(),
        GhostLicenceDetector(),
        ShadowITDetector(),
        PrivilegeDriftDetector(),
        RedundantToolDetector(),
    ]
