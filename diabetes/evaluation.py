"""Valutazione dei modelli di regressione tramite cross-validation."""

import pandas as pd
from sklearn.model_selection import cross_validate

_SCORING = {
    "r2": "r2",
    "mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}


def evaluate_model(model, X: pd.DataFrame, y: pd.Series, cv) -> None:
    """Valuta un modello di regressione in cross-validation e mostra le metriche.

    :param model: Modello/pipeline di regressione da valutare.
    :param X: Feature indipendenti.
    :param y: Variabile target.
    :param cv: Strategia di cross-validation (es. ``KFold``).

    .. note::
       Le colonne ``*_std`` delle metriche basate sull'errore risultano negate:
       è un bug noto, tracciato nella issue #4. Qui la logica è estratta
       fedelmente dal notebook (issue #2).
    """
    from IPython.display import display

    cv_results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=_SCORING,
        return_train_score=True,
    )

    records = []
    for metric in _SCORING:
        rec = {
            "metric": metric.upper(),
            "test_mean": cv_results[f"test_{metric}"].mean(),
            "test_std": cv_results[f"test_{metric}"].std(),
        }
        rec.update(
            train_mean=cv_results[f"train_{metric}"].mean(),
            train_std=cv_results[f"train_{metric}"].std(),
        )
        records.append(rec)

    df = pd.DataFrame.from_records(records).set_index("metric").round(4)

    for m in ("mse", "rmse", "mae"):
        idx = m.upper()
        if idx in df.index:
            df.loc[idx, ["test_mean", "train_mean"]] *= -1
            df.loc[idx, ["test_std", "train_std"]] *= -1

    display(df)
