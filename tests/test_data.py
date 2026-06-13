"""Test del data layer: caricamento, split e de-duplicazione."""

import pandas as pd
from pandas.api import types as ptypes

from diabetes.data import drop_duplicate_rows, load_raw_dataset, split_features_target

EXPECTED_FEATURES = {"age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"}


def test_load_raw_dataset_schema():
    ds = load_raw_dataset()

    assert ds.shape == (442, 11)
    assert "target" in ds.columns
    assert EXPECTED_FEATURES.issubset(ds.columns)
    # tipi grezzi voluti: sex categorica, age intero
    assert isinstance(ds["sex"].dtype, pd.CategoricalDtype)
    assert ptypes.is_integer_dtype(ds["age"])


def test_split_features_target():
    ds = load_raw_dataset()
    X, y = split_features_target(ds)

    assert "target" not in X.columns
    assert y.name == "target"
    assert len(X) == len(y) == 442


def test_drop_duplicate_rows_removes_and_keeps_alignment():
    X = pd.DataFrame({"a": [1, 1, 2], "b": [10, 10, 20]})
    y = pd.Series([100, 101, 200])

    X_out, y_out = drop_duplicate_rows(X, y)

    # la riga duplicata (indice 1) è rimossa, X e y restano allineati
    assert len(X_out) == len(y_out) == 2
    assert X_out.index.tolist() == y_out.index.tolist() == [0, 2]
    assert y_out.tolist() == [100, 200]


def test_drop_duplicate_rows_noop_without_duplicates():
    X = pd.DataFrame({"a": [1, 2, 3]})
    y = pd.Series([10, 20, 30])

    X_out, y_out = drop_duplicate_rows(X, y)

    assert len(X_out) == 3
    assert y_out.tolist() == [10, 20, 30]
