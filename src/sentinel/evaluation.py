"""Offline evaluation.

Unsupervised detection still needs to be measured or you can't tell a tuning change
from a regression. We evaluate against a labelled set of (app_id, anomaly_type)
pairs curated from resolved tickets. Alongside the standard ranking metrics we track
a savings-weighted precision, because catching a €5k anomaly matters more than a €50
one and plain precision hides that.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import average_precision_score

from .schemas import Anomaly

Label = tuple[str, str]  # (app_id, anomaly_type value)


@dataclass
class EvalReport:
    precision_at_k: float
    recall: float
    pr_auc: float
    savings_weighted_precision: float
    n_predicted: int
    n_labelled: int


def evaluate(
    anomalies: list[Anomaly],
    ground_truth: set[Label],
    k: int = 10,
) -> EvalReport:
    ranked = sorted(anomalies, key=lambda a: a.score, reverse=True)
    top_k = ranked[:k]

    def is_hit(a: Anomaly) -> bool:
        return (a.app_id, a.anomaly_type.value) in ground_truth

    hits_k = [a for a in top_k if is_hit(a)]
    precision_at_k = len(hits_k) / max(len(top_k), 1)
    recall = (
        len({(a.app_id, a.anomaly_type.value) for a in ranked if is_hit(a)})
        / max(len(ground_truth), 1)
    )

    # PR-AUC over the score as a soft detector (needs both classes present).
    y_true = [1 if is_hit(a) else 0 for a in ranked]
    pr_auc = (
        float(average_precision_score(y_true, [a.score for a in ranked]))
        if 0 < sum(y_true) < len(y_true)
        else 0.0
    )

    saved = sum(a.monthly_waste for a in hits_k)
    total = sum(a.monthly_waste for a in top_k)
    swp = saved / total if total else 0.0

    return EvalReport(
        precision_at_k=round(precision_at_k, 4),
        recall=round(recall, 4),
        pr_auc=round(pr_auc, 4),
        savings_weighted_precision=round(swp, 4),
        n_predicted=len(ranked),
        n_labelled=len(ground_truth),
    )
