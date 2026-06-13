"""Factory per le pipeline di preprocessing e per i modelli.

Ogni funzione restituisce una pipeline/transformer scikit-learn nuova e non
addestrata. I ``ColumnTransformer`` usano ``verbose_feature_names_out=False``:
non aggiungono il prefisso del nome dello step, quindi le colonne conservano i
nomi base (``age``, ``bmi``, ``sex_1``...) e la feature engineering in
:mod:`diabetes.features` non dipende dai nomi degli step (issue #3).

Richiede ``set_config(transform_output="pandas")`` attivo nel chiamante, così che
i transformer producano DataFrame con nomi colonna.
"""

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
)

from diabetes.features import (
    add_age_bmi_interaction,
    add_bp_bmi_ratio,
    add_bp_per_age,
    add_hdl_ratio,
    add_is_elder,
    add_is_hyperlipidemic,
    drop_duplicates_transform,
    to_float64,
)


# --- 2.1 Pulizia dei dati ---------------------------------------------------
def build_missing_values_handler() -> ColumnTransformer:
    """2.1.1 — Imputazione: media per le numeriche, moda per le categoriche."""
    return ColumnTransformer(
        transformers=[
            ("SimpleImputerMean", SimpleImputer(strategy="mean"),
             make_column_selector(dtype_include=np.number)),
            ("SimpleImputerMostFrequent", SimpleImputer(strategy="most_frequent"),
             make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )


def build_duplicates_handler() -> Pipeline:
    """2.1.2.2 — Rimozione delle righe duplicate."""
    return Pipeline(
        steps=[
            ("FunctionTransformerDropDuplicates",
             FunctionTransformer(drop_duplicates_transform, validate=False)),
        ]
    )


def build_formats_handler() -> ColumnTransformer:
    """2.1.3 — Uniforma le colonne numeriche a ``float64``."""
    return ColumnTransformer(
        transformers=[
            ("FunctionTransformerToFloat64",
             FunctionTransformer(to_float64, validate=False),
             make_column_selector(dtype_include=np.number)),
            ("CategoricalPassthrough", "passthrough",
             make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )


def build_cleaning_pipeline() -> Pipeline:
    """2.1 — Pipeline di pulizia: imputazione → duplicati → formati."""
    return Pipeline(
        steps=[
            ("gestore_valori_mancanti_2_1_1", build_missing_values_handler()),
            ("gestore_duplicati_2_1_2_2", build_duplicates_handler()),
            ("gestore_formati_2_1_3", build_formats_handler()),
        ]
    )


# --- 2.2 Encoding -----------------------------------------------------------
def build_encoding_handler() -> ColumnTransformer:
    """2.2 — OneHotEncoder sulla categorica ``sex``, passthrough sulle numeriche."""
    return ColumnTransformer(
        transformers=[
            ("NumericalPassthrough", "passthrough",
             make_column_selector(dtype_include=np.number)),
            ("CategoricalOneHotEncoder", OneHotEncoder(sparse_output=False),
             make_column_selector(dtype_exclude=np.number)),
        ],
        verbose_feature_names_out=False,
    )


def build_encoding_pipeline() -> Pipeline:
    """2.2 — Pulizia + encoding delle variabili categoriche."""
    return Pipeline(
        steps=[
            ("pipeline_pulizia_dei_dati_2_1", build_cleaning_pipeline()),
            ("gestore_encoding_2_2", build_encoding_handler()),
        ]
    )


# --- 2.3 Feature engineering ------------------------------------------------
def build_feature_engineering_pipeline() -> Pipeline:
    """2.3 — Aggiunge le 6 feature derivate dopo encoding."""
    return Pipeline(
        steps=[
            ("pipeline_encoding_variabili_categoriche_2_2", build_encoding_pipeline()),
            ("AddAgeBmiInteraction", FunctionTransformer(add_age_bmi_interaction, validate=False)),
            ("AddBpPerAge", FunctionTransformer(add_bp_per_age, validate=False)),
            ("AddHdlRatio", FunctionTransformer(add_hdl_ratio, validate=False)),
            ("AddIsHyperlipidemic", FunctionTransformer(add_is_hyperlipidemic, validate=False)),
            ("AddIsElder", FunctionTransformer(add_is_elder, validate=False)),
            ("AddBpBmiRatio", FunctionTransformer(add_bp_bmi_ratio, validate=False)),
        ]
    )


# --- 2.4 Trasformazione delle distribuzioni ---------------------------------
def build_distribution_pipeline() -> Pipeline:
    """2.4 — Feature engineering + PowerTransformer (yeo-johnson, standardize)."""
    return Pipeline(
        steps=[
            ("pipeline_feature_engineering_2_3", build_feature_engineering_pipeline()),
            ("PTYeoJohnson", PowerTransformer(method="yeo-johnson", standardize=True)),
        ]
    )


# --- 2.5 Scaling ------------------------------------------------------------
def build_scaling_pipeline() -> Pipeline:
    """2.5 — Trasformazione distribuzioni + RobustScaler."""
    return Pipeline(
        steps=[
            ("pipeline_trasformazione_della_distribuzione_2_4", build_distribution_pipeline()),
            ("RobustScaler", RobustScaler()),
        ]
    )


# --- 4. Modelli -------------------------------------------------------------
def build_base_model() -> Pipeline:
    """4.1 — Modello base: scaling → SelectKBest(k=9) → LinearRegression."""
    return Pipeline(
        steps=[
            ("pipeline_scaling_2_5", build_scaling_pipeline()),
            ("modello_base_4_1_selezione_features", SelectKBest(score_func=f_regression, k=9)),
            ("modello_base_4_1", LinearRegression()),
        ]
    )


def build_advanced_model(random_seed: int = 42) -> Pipeline:
    """4.2 — Modello avanzato: scaling → ElasticNetCV (tuning interno)."""
    return Pipeline(
        steps=[
            ("pipeline_scaling_2_5", build_scaling_pipeline()),
            ("predictor", ElasticNetCV(
                alphas=np.logspace(-3, 2, 30),
                l1_ratio=np.linspace(0.1, 1, 10),
                cv=5,
                random_state=random_seed,
                max_iter=10000,
            )),
        ]
    )
