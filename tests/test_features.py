"""Feature engineering: indipendenza dai nomi degli step della pipeline (issue #3)."""

import pandas as pd

from diabetes.features import (
    add_age_bmi_interaction,
    add_bp_bmi_ratio,
    add_bp_per_age,
    add_hdl_ratio,
    add_is_elder,
    add_is_hyperlipidemic,
)
from diabetes.pipelines import build_feature_engineering_pipeline

DERIVED = [
    "age_bmi_interaction",
    "bp_per_age",
    "hdl_ratio",
    "is_hyperlipidemic",
    "is_elder",
    "bp_bmi_ratio",
]


def test_add_functions_work_with_base_names():
    """Le funzioni FE operano sui nomi base, non sui prefissi 'mangled'.

    Regressione diretta della #3: prima del fix richiedevano nomi del tipo
    ``NumericalPassthrough__FunctionTransformerToFloat64__SimpleImputerMean__age``.
    """
    df = pd.DataFrame(
        {
            "age": [2.0, 4.0],
            "bmi": [3.0, 5.0],
            "bp": [10.0, 20.0],
            "s1": [2.0, 4.0],
            "s3": [1.0, 2.0],
            "s4": [6.0, 3.0],
        }
    )
    assert add_age_bmi_interaction(df)["age_bmi_interaction"].tolist() == [6.0, 20.0]
    assert add_bp_per_age(df)["bp_per_age"].tolist() == [5.0, 5.0]
    assert add_hdl_ratio(df)["hdl_ratio"].tolist() == [0.5, 0.5]
    assert add_bp_bmi_ratio(df)["bp_bmi_ratio"].tolist() == [10.0 / 3.0, 4.0]
    assert add_is_hyperlipidemic(df)["is_hyperlipidemic"].tolist() == [1.0, 0.0]
    assert add_is_elder(df)["is_elder"].tolist() == [0.0, 0.0]


def test_feature_engineering_produces_clean_columns(data):
    """L'output della pipeline FE non contiene prefissi 'mangled' e ha le derivate."""
    X, _ = data
    out = build_feature_engineering_pipeline().fit_transform(X)

    assert not any("__" in c for c in out.columns)
    assert set(DERIVED).issubset(out.columns)

    base = {"age", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6", "sex_1", "sex_2"}
    assert base.issubset(out.columns)


def test_fe_robust_to_renamed_transformers(data):
    """Rinominare i transformer del ColumnTransformer non rompe la feature engineering."""
    X, _ = data
    fe = build_feature_engineering_pipeline()
    encoder = (
        fe.named_steps["pipeline_encoding_variabili_categoriche_2_2"]
        .named_steps["gestore_encoding_2_2"]
    )
    encoder.set_params(
        transformers=[
            (f"renamed_{name}", trans, cols) for name, trans, cols in encoder.transformers
        ]
    )

    out = fe.fit_transform(X)

    assert not any("__" in c for c in out.columns)
    assert set(DERIVED).issubset(out.columns)
