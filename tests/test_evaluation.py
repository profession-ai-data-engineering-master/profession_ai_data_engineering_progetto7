"""evaluate_model: metriche di errore positive e deviazioni standard >= 0 (issue #4)."""

import pytest
from sklearn.model_selection import KFold

from diabetes.evaluation import evaluate_model
from diabetes.pipelines import build_base_model


def test_evaluate_model_metrics_and_std_signs(data):
    """Le medie di errore sono positive e nessuna deviazione standard è negativa."""
    X, y = data
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    df = evaluate_model(build_base_model(), X, y, kf)

    # le medie delle metriche di errore sono riportate positive
    for m in ("MSE", "RMSE", "MAE"):
        assert df.loc[m, "test_mean"] > 0
        assert df.loc[m, "train_mean"] > 0

    # bug #4: le deviazioni standard non devono mai essere negative
    assert (df["test_std"] >= 0).all()
    assert (df["train_std"] >= 0).all()

    # R² coerente con il riferimento
    assert df.loc["R2", "test_mean"] == pytest.approx(0.4440, abs=1e-3)
