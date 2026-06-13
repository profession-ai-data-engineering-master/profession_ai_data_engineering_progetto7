"""drop_duplicate_rows: rimuove righe duplicate mantenendo y allineato (issue #4)."""

import pandas as pd

from diabetes.data import drop_duplicate_rows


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
