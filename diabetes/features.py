"""Transformer di feature engineering e utility di trasformazione.

Le funzioni vengono usate come ``FunctionTransformer`` all'interno delle pipeline
(vedi :mod:`diabetes.pipelines`) e operano sui **nomi base** delle colonne
(``age``, ``bmi``, ``bp``, ``s1``...): i ColumnTransformer a monte sono configurati
con ``verbose_feature_names_out=False``, quindi non aggiungono prefissi del tipo
``NumericalPassthrough__...``. Di conseguenza la feature engineering è
indipendente dai nomi degli step della pipeline (issue #3).
"""

import pandas as pd


def add_age_bmi_interaction(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge l'interazione tra età e BMI (``age * bmi``)."""
    X = X.copy()
    X["age_bmi_interaction"] = X["age"] * X["bmi"]
    return X


def add_bp_per_age(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge la pressione sanguigna divisa per l'età (``bp / age``)."""
    X = X.copy()
    X["bp_per_age"] = X["bp"] / X["age"]
    return X


def add_hdl_ratio(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge il rapporto HDL tra ``s3`` e ``s1``."""
    X = X.copy()
    X["hdl_ratio"] = X["s3"] / X["s1"]
    return X


def add_is_hyperlipidemic(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge una colonna binaria: ``1`` se ``s4 > 5``."""
    X = X.copy()
    X["is_hyperlipidemic"] = (X["s4"] > 5).astype(float)
    return X


def add_is_elder(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge una colonna binaria: ``1`` se ``age > 60``."""
    X = X.copy()
    X["is_elder"] = (X["age"] > 60).astype(float)
    return X


def add_bp_bmi_ratio(X: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge il rapporto tra pressione sanguigna e BMI (``bp / bmi``)."""
    X = X.copy()
    X["bp_bmi_ratio"] = X["bp"] / X["bmi"]
    return X


def to_float64(X: pd.DataFrame) -> pd.DataFrame:
    """Converte tutte le colonne del DataFrame a ``float64``."""
    return X.astype("float64")


def drop_duplicates_transform(X: pd.DataFrame) -> pd.DataFrame:
    """Rimuove le righe duplicate dal DataFrame."""
    return X.drop_duplicates()
