"""Pipeline complete: regressione, fit/predict, no-leakage, riproducibilità."""

import numpy as np
import pytest
from sklearn.model_selection import KFold, cross_val_score

from diabetes.pipelines import build_advanced_model, build_base_model, build_scaling_pipeline


def test_metrics_unchanged(data):
    """R² di riferimento invariati: base ~0.4440, avanzato ~0.4759 (issue #3)."""
    X, y = data
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    base_r2 = cross_val_score(build_base_model(), X, y, cv=kf, scoring="r2").mean()
    adv_r2 = cross_val_score(build_advanced_model(42), X, y, cv=kf, scoring="r2").mean()

    assert base_r2 == pytest.approx(0.4440, abs=1e-3)
    assert adv_r2 == pytest.approx(0.4759, abs=1e-3)


@pytest.mark.parametrize("builder", [build_base_model, lambda: build_advanced_model(42)])
def test_fit_predict_end_to_end(data, builder):
    """I modelli si addestrano e producono previsioni finite, una per riga."""
    X, y = data
    model = builder().fit(X, y)
    preds = model.predict(X)

    assert preds.shape == (len(y),)
    assert np.all(np.isfinite(preds))


def test_preprocessing_is_inside_the_pipeline(data):
    """Il preprocessing è dentro la pipeline del modello: in cross-validation
    viene rifittato a ogni fold, quindi non c'è leakage dal test set."""
    model = build_base_model()
    # il primo step è l'intera pipeline di scaling/preprocessing
    assert model.steps[0][0] == "pipeline_scaling_2_5"
    # l'ultimo step è lo stimatore finale
    assert hasattr(model.steps[-1][1], "fit")


def test_scaling_uses_only_fitted_data(data):
    """Lo scaler impara le statistiche solo dai dati di fit (no leakage):
    fit su metà dataset dà una trasformazione diversa dal fit su tutto."""
    X, _ = data
    half = X.iloc[: len(X) // 2]

    on_half = build_scaling_pipeline().fit(half).transform(half)
    on_full = build_scaling_pipeline().fit(X).transform(half)

    # stesse righe, ma statistiche di fit diverse -> valori diversi
    assert not np.allclose(on_half.to_numpy(), on_full.to_numpy())


def test_reproducibility_same_seed(data):
    """Stesso seed -> previsioni identiche."""
    X, y = data
    preds_a = build_advanced_model(42).fit(X, y).predict(X)
    preds_b = build_advanced_model(42).fit(X, y).predict(X)

    assert np.allclose(preds_a, preds_b)
