"""Unsupervised novelty detector.

Isolation Forest gives us a per-app "how unusual is this spend/usage profile"
prior without needing labels — which is the realistic case, because nobody hands
you a labelled dataset of wasteful licences on day one. The raw decision function
is monotone but unbounded, so we squash it to [0, 1] with a logistic on the
standardised score for a stable, comparable prior.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from ..config import settings
from ..features import FeatureMatrix, build_features
from ..schemas import AnomalySignal, StackSnapshot


class IsolationForestDetector:
    name = "isolation_forest"

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=settings.if_n_estimators,
            contamination=settings.if_contamination,
            random_state=settings.if_random_state,
        )
        self._fitted = False

    def fit(self, fm: FeatureMatrix) -> "IsolationForestDetector":
        if fm.X.shape[0] < 2:
            # Not enough apps to learn a distribution; ensemble falls back to rules.
            return self
        Xs = self._scaler.fit_transform(fm.X)
        self._model.fit(Xs)
        self._fitted = True
        return self

    def _prior(self, fm: FeatureMatrix) -> np.ndarray:
        if not self._fitted or fm.X.shape[0] == 0:
            return np.zeros(fm.X.shape[0])
        Xs = self._scaler.transform(fm.X)
        # Higher decision_function = more normal, so invert. Then logistic-squash.
        raw = -self._model.decision_function(Xs)
        z = (raw - raw.mean()) / (raw.std() + 1e-9)
        return 1.0 / (1.0 + np.exp(-z))

    def detect(self, snapshot: StackSnapshot) -> list[AnomalySignal]:
        fm = build_features(snapshot.apps)
        if not self._fitted:
            self.fit(fm)  # fit-on-scan is fine at this data scale; see TODO below
        priors = self._prior(fm)
        return [
            AnomalySignal(
                detector=self.name,
                app_id=app_id,
                anomaly_type=None,
                score=float(round(p, 4)),
                evidence={"novelty_prior": float(round(p, 4))},
            )
            for app_id, p in zip(fm.app_ids, priors, strict=True)
        ]

    # --- Model lifecycle ------------------------------------------------------
    # TODO(ml-lifecycle): fit-on-scan works at a few hundred apps but should move
    # to a scheduled retrain with a persisted, versioned artefact + drift monitor.
    def save(self, path: Path) -> None:  # pragma: no cover - infra glue
        import joblib

        joblib.dump({"scaler": self._scaler, "model": self._model}, path)

    def load(self, path: Path) -> "IsolationForestDetector":  # pragma: no cover
        import joblib

        blob = joblib.load(path)
        self._scaler, self._model, self._fitted = blob["scaler"], blob["model"], True
        return self
