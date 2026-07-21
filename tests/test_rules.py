from datetime import datetime, timezone

from sentinel.detectors.rules import (
    GhostLicenceDetector,
    IdleSeatsDetector,
    PrivilegeDriftDetector,
    ShadowITDetector,
)
from sentinel.schemas import (
    AnomalyType,
    AppRecord,
    DiscoverySource,
    GrantStatus,
    IdentityGrant,
    StackSnapshot,
)


def _app(**kw) -> AppRecord:
    base = dict(app_id="x", name="X", monthly_cost=1000, seats_purchased=100, seats_active_30d=90)
    base.update(kw)
    return AppRecord(**base)


def test_idle_seats_flags_low_utilisation():
    snap = StackSnapshot(apps=[_app(seats_active_30d=10)])  # 10% utilisation
    signals = IdleSeatsDetector().detect(snap)
    assert len(signals) == 1
    assert signals[0].anomaly_type is AnomalyType.IDLE_SEATS
    assert signals[0].evidence["unused_seats"] == 90


def test_idle_seats_ignores_healthy_app():
    snap = StackSnapshot(apps=[_app(seats_active_30d=95)])
    assert IdleSeatsDetector().detect(snap) == []


def test_ghost_licence_flags_active_offboarded_user():
    snap = StackSnapshot(
        apps=[_app()],
        grants=[
            IdentityGrant(
                user_id="u1",
                email="gone@acme.io",
                app_id="x",
                status=GrantStatus.OFFBOARDED,
                is_admin=True,
                last_active=datetime.now(timezone.utc),
            )
        ],
    )
    signals = GhostLicenceDetector().detect(snap)
    assert len(signals) == 1
    assert signals[0].evidence["admin_ghosts"] == 1
    assert signals[0].score >= 0.7  # admin ghost should score high


def test_shadow_it_needs_agent_source_and_no_sso():
    flagged = _app(has_sso=False, discovered_via=DiscoverySource.AGENT)
    safe = _app(has_sso=True, discovered_via=DiscoverySource.AGENT)
    assert len(ShadowITDetector().detect(StackSnapshot(apps=[flagged]))) == 1
    assert ShadowITDetector().detect(StackSnapshot(apps=[safe])) == []


def test_privilege_drift_respects_baseline():
    grants = [
        IdentityGrant(user_id=f"u{i}", email=f"{i}@acme.io", app_id="x", is_admin=i < 3)
        for i in range(6)
    ]  # 3/6 admins = 50% >> 15% baseline
    signals = PrivilegeDriftDetector().detect(StackSnapshot(apps=[_app()], grants=grants))
    assert len(signals) == 1
    assert signals[0].evidence["admin_ratio"] == 0.5
