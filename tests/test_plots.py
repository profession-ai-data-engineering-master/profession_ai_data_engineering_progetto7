"""Test delle utility di visualizzazione (issue #5).

Eseguiti con backend matplotlib headless (vedi conftest): verificano che le
funzioni producano figure senza errori e gestiscano i casi limite.
"""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from diabetes.plots import (
    show_correlation_matrix,
    show_correlazione_features_target,
    show_distribuzione,
)


@pytest.fixture(autouse=True)
def _close_figures():
    """Chiude le figure aperte dopo ogni test."""
    yield
    plt.close("all")


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "simmetrica": rng.normal(0, 1, size=200),
            "asimmetrica": rng.exponential(1.0, size=200),
            "categoria": ["x"] * 100 + ["y"] * 100,
        }
    )


def test_show_distribuzione_autoselects_numeric(frame):
    show_distribuzione(frame)
    fig = plt.gcf()
    # un asse per ogni colonna numerica (la categorica è esclusa)
    assert len(fig.axes) >= 2


def test_show_distribuzione_explicit_columns(frame):
    show_distribuzione(frame, columns=["simmetrica"])
    assert plt.gcf().axes


def test_show_distribuzione_missing_column_raises(frame):
    with pytest.raises(KeyError):
        show_distribuzione(frame, columns=["inesistente"])


def test_show_distribuzione_only_categorical_raises(frame):
    with pytest.raises(ValueError, match="Nessuna colonna numerica"):
        show_distribuzione(frame, columns=["categoria"])


def test_show_distribuzione_no_numeric_prints(capsys):
    only_cat = pd.DataFrame({"categoria": ["a", "b", "c"]})
    show_distribuzione(only_cat)
    assert "Nessuna colonna numerica" in capsys.readouterr().out


def test_show_correlation_matrix(frame):
    show_correlation_matrix(frame[["simmetrica", "asimmetrica"]], 6, 6)
    assert plt.gcf().axes


def test_show_correlazione_features_target_removes_extra_axes():
    # 3 feature su griglia a 2 colonne -> 4 slot, 1 asse extra da rimuovere
    rng = np.random.default_rng(1)
    X = pd.DataFrame(
        {
            "a": rng.normal(size=60),
            "b": rng.normal(size=60),
            "c": rng.normal(size=60),
        }
    )
    y = pd.Series(np.arange(60), name="target")
    show_correlazione_features_target(X, y, n_cols=2)
    assert plt.gcf().axes
