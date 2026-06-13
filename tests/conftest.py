"""Fixture condivise per la suite di test."""

import pytest
from sklearn import set_config

from diabetes.data import load_raw_dataset, split_features_target

# Le pipeline producono feature basate sui nomi colonna: serve output pandas.
set_config(transform_output="pandas")


@pytest.fixture(scope="session")
def data():
    """Restituisce ``(X, y)`` dal dataset diabetes grezzo."""
    ds_raw = load_raw_dataset()
    return split_features_target(ds_raw)
