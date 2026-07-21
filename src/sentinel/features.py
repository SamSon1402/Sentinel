"""Feature engineering.

Turns the app inventory into a numeric matrix for the unsupervised model. Kept
deliberately small and interpretable — every feature maps to something an IT lead
would recognise, which matters when we have to justify why a tool was flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schemas import AppRecord, DiscoverySource

FEATURE_NAMES: tuple[str, ...] = (
    "utilisation",
    "cost_per_seat",
    "unused_seats",
    "unused_cost",
    "log_monthly_cost",
    "no_sso",
    "agent_only",
)


@dataclass(frozen=True)
class FeatureMatrix:
    X: np.ndarray                 # shape (n_apps, n_features)
    app_ids: list[str]
    names: tuple[str, ...]


def _row(app: AppRecord) -> list[float]:
    unused_seats = max(app.seats_purchased - app.seats_active_30d, 0)
    unused_cost = unused_seats * app.cost_per_seat
    return [
        app.utilisation,
        app.cost_per_seat,
        float(unused_seats),
        unused_cost,
        float(np.log1p(app.monthly_cost)),
        0.0 if app.has_sso else 1.0,
        1.0 if app.discovered_via is DiscoverySource.AGENT else 0.0,
    ]


def build_features(apps: list[AppRecord]) -> FeatureMatrix:
    if not apps:
        return FeatureMatrix(np.empty((0, len(FEATURE_NAMES))), [], FEATURE_NAMES)
    X = np.asarray([_row(a) for a in apps], dtype=float)
    return FeatureMatrix(X=X, app_ids=[a.app_id for a in apps], names=FEATURE_NAMES)
