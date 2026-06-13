"""Transformer di feature engineering e utility di trasformazione.

Le funzioni vengono usate come ``FunctionTransformer`` all'interno delle pipeline
(vedi :mod:`diabetes.pipelines`). Le feature derivate fanno riferimento ai nomi
colonna prodotti dai ColumnTransformer a monte con ``set_config(transform_output="pandas")``.

.. note::
   I nomi colonna referenziati qui sono quelli "mangled" generati dalla catena di
   ColumnTransformer. La loro fragilità è nota e verrà resa robusta nella issue #3;
   in questo passaggio (issue #2) la logica è estratta fedelmente dal notebook.
"""

import pandas as pd

_PREFIX = "NumericalPassthrough__FunctionTransformerToFloat64__SimpleImputerMean__"


def add_age_bmi_interaction(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge l'interazione tra età e BMI (``age * bmi``)."""
    X = X.copy()
    X["age_bmi_interaction"] = X[f"{_PREFIX}age"] * X[f"{_PREFIX}bmi"]
    return X


def add_bp_per_age(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge la pressione sanguigna divisa per l'età (``bp / age``)."""
    X = X.copy()
    X["bp_per_age"] = X[f"{_PREFIX}bp"] / X[f"{_PREFIX}age"]
    return X


def add_hdl_ratio(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge il rapporto HDL tra ``s3`` e ``s1``."""
    X = X.copy()
    X["hdl_ratio"] = X[f"{_PREFIX}s3"] / X[f"{_PREFIX}s1"]
    return X


def add_is_hyperlipidemic(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge una colonna binaria: ``1`` se ``s4 > 5``."""
    X = X.copy()
    X["is_hyperlipidemic"] = (X[f"{_PREFIX}s4"] > 5).astype(float)
    return X


def add_is_elder(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge una colonna binaria: ``1`` se ``age > 60``."""
    X = X.copy()
    X["is_elder"] = (X[f"{_PREFIX}age"] > 60).astype(float)
    return X


def add_bp_bmi_ratio(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge il rapporto tra pressione sanguigna e BMI (``bp / bmi``)."""
    X = X.copy()
    X["bp_bmi_ratio"] = X[f"{_PREFIX}bp"] / X[f"{_PREFIX}bmi"]
    return X


def to_float64(X: pd.DataFrame) -> pd.DataFrame:
    """Converte tutte le colonne del DataFrame a ``float64``."""
    return X.astype("float64")


def drop_duplicates_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Rimuove le righe duplicate dal DataFrame."""
    return X.drop_duplicates()
