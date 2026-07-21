from sentinel.recommender import recommend
from sentinel.schemas import Anomaly, AnomalyType


def _anom(app, atype, score, waste, conf=0.9) -> Anomaly:
    return Anomaly(
        anomaly_type=atype,
        app_id=app,
        app_name=app.title(),
        score=score,
        confidence=conf,
        monthly_waste=waste,
    )


def test_recommendations_rank_by_expected_value():
    anomalies = [
        _anom("small", AnomalyType.IDLE_SEATS, 0.5, waste=100),
        _anom("big", AnomalyType.GHOST_LICENCE, 0.85, waste=900),
    ]
    recs = recommend(anomalies)
    assert recs[0].anomaly.app_id == "big"
    assert recs[0].priority == 1
    assert recs[1].priority == 2


def test_annual_savings_derived():
    recs = recommend([_anom("z", AnomalyType.IDLE_SEATS, 0.6, waste=250)])
    assert recs[0].annual_savings == 3000.0


def test_action_present_for_every_type():
    for atype in AnomalyType:
        recs = recommend([_anom("a", atype, 0.6, waste=50)])
        assert recs[0].action
        assert recs[0].rationale
