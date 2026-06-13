"""Fixture condivise per la suite di test."""

import matplotlib

# Backend headless: i test sui grafici non aprono finestre.
matplotlib.use("Agg")

import pytest  # noqa: E402
from sklearn import set_config  # noqa: E402

from diabetes.data import load_raw_dataset, split_features_target  # noqa: E402

# Le pipeline producono feature basate sui nomi colonna: serve output pandas.
set_config(transform_output="pandas")


@pytest.fixture(scope="session")
def data():
    """Restituisce ``(X, y)`` dal dataset diabetes grezzo."""
    ds_raw = load_raw_dataset()
    return split_features_target(ds_raw)
