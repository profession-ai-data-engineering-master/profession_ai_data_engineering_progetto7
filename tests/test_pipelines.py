"""Regressione: la feature engineering robusta non altera i risultati (issue #3)."""

import pytest
from sklearn.model_selection import KFold, cross_val_score

from diabetes.pipelines import build_advanced_model, build_base_model


def test_metrics_unchanged(data):
    """R² di riferimento invariati: base ~0.4440, avanzato ~0.4759."""
    X, y = data
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    base_r2 = cross_val_score(build_base_model(), X, y, cv=kf, scoring="r2").mean()
    adv_r2 = cross_val_score(build_advanced_model(42), X, y, cv=kf, scoring="r2").mean()

    assert base_r2 == pytest.approx(0.4440, abs=1e-3)
    assert adv_r2 == pytest.approx(0.4759, abs=1e-3)
