"""Valutazione dei modelli di regressione tramite cross-validation."""

import pandas as pd
from sklearn.model_selection import cross_validate

_SCORING = {
    "r2": "r2",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    """Valuta un modello di regressione in cross-validation.

    :param model: Modello/pipeline di regressione da valutare.
    :param X: Feature indipendenti.
    :param y: Variabile target.
    :param cv: Strategia di cross-validation (es. ``KFold``).
    :returns: DataFrame indicizzato per metrica (R2, MSE, RMSE, MAE) con media e
        deviazione standard su train e test. Le metriche di errore sono riportate
        positive; le deviazioni standard restano positive.
    :rtype: pandas.DataFrame
    """
    cv_results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=_SCORING,
        return_train_score=True,
    )

    records = [
        {
            "metric": metric.upper(),
            "test_mean": cv_results[f"test_{metric}"].mean(),
            "test_std": cv_results[f"test_{metric}"].std(),
            "train_mean": cv_results[f"train_{metric}"].mean(),
            "train_std": cv_results[f"train_{metric}"].std(),
        }
        for metric in _SCORING
    ]

    df = pd.DataFrame.from_records(records).set_index("metric").round(4)

    # sklearn restituisce le metriche di errore come negative (neg_*): riporto
    # positiva solo la MEDIA, NON la deviazione standard (che è sempre >= 0).
    for m in ("MSE", "RMSE", "MAE"):
        if m in df.index:
            df.loc[m, ["test_mean", "train_mean"]] *= -1

    return df
