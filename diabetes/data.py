"""Caricamento del dataset diabetes in forma "grezza".

Il dataset ``load_diabetes`` di scikit-learn viene caricato non scalato e riportato
a uno stato volutamente grezzo (``sex`` come categorica, ``age`` come intero) per
poter svolgere da zero il preprocessing, come richiesto dal caso d'uso.
"""

import pandas as pd
from sklearn.datasets import load_diabetes


def load_raw_dataset() -> pd.DataFrame:
    """Carica il dataset diabetes in forma grezza.

    :returns: DataFrame con le feature cliniche e la colonna ``target``.
    :rtype: pandas.DataFrame
    """
    data_raw = load_diabetes(scaled=False, as_frame=True)
    ds_raw = pd.DataFrame(data_raw.data, columns=data_raw.feature_names)
    ds_raw["target"] = pd.Series(data_raw.target, name="target")

    # Non esiste una trascodifica ufficiale per M/F: per semplicità si usano
    # "1"/"2" come stringhe, così da trattare 'sex' come variabile categorica.
    sex_map = {1: "1", 2: "2"}
    ds_raw["sex"] = ds_raw["sex"].map(sex_map).astype("category")
    ds_raw["age"] = ds_raw["age"].astype("int")
    return ds_raw


def split_features_target(ds_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa le feature indipendenti ``X`` dal target ``y``.

    :param ds_raw: Dataset completo restituito da :func:`load_raw_dataset`.
    :type ds_raw: pandas.DataFrame
    :returns: Tupla ``(X, y)``.
    :rtype: tuple[pandas.DataFrame, pandas.Series]
    """
    X = ds_raw.drop("target", axis=1)
    y = ds_raw["target"]
    return X, y


def drop_duplicate_rows(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Rimuove le righe duplicate da ``X`` mantenendo ``y`` allineato.

    Va eseguita sui dati prima della pipeline: rimuovere righe dentro un
    transformer scikit-learn disallineerebbe ``X`` e ``y``.

    :param X: Feature indipendenti.
    :type X: pandas.DataFrame
    :param y: Variabile target, indicizzata come ``X``.
    :type y: pandas.Series
    :returns: Tupla ``(X, y)`` senza righe duplicate.
    :rtype: tuple[pandas.DataFrame, pandas.Series]
    """
    mask = ~X.duplicated()
    return X.loc[mask], y.loc[mask]
