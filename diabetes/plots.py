"""Utility di visualizzazione per le fasi di Scrub ed Explore."""

import textwrap

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.patches import Patch


def show_distribuzione(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    wrap: int = 22,
    title_size: int = 9,
) -> None:
    """Plotta un istogramma per ogni colonna numerica del DataFrame.

    Il titolo è verde se la distribuzione è circa simmetrica (``|skew| <= 0.5``),
    rosso se asimmetrica.

    :param df: DataFrame sorgente.
    :param columns: Colonne numeriche da plottare; se ``None`` usa tutte le numeriche.
    :param wrap: Numero massimo di caratteri per riga del titolo.
    :param title_size: Dimensione del font dei titoli dei singoli subplot.
    :raises KeyError: Se colonne specificate non esistono nel DataFrame.
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    else:
        missing = set(columns) - set(df.columns)
        if missing:
            raise KeyError(f"Colonne mancanti nel DataFrame: {missing}")

        columns = [col for col in columns if pd.api.types.is_numeric_dtype(df[col])]
        if not columns:
            raise ValueError("Nessuna colonna numerica tra quelle specificate.")

    if not columns:
        print("Nessuna colonna numerica da plottare.")
        return

    skew_values = df[columns].skew()
    axes = df[columns].hist(bins="auto", figsize=(12, 8))

    if not isinstance(axes, np.ndarray):
        axes = np.array([[axes]])

    fig = axes.ravel()[0].figure

    for i, column in enumerate(columns):
        row, col = divmod(i, axes.shape[1])
        ax = axes[row, col]
        skew = skew_values[column]
        color = "green" if abs(skew) <= 0.5 else "red"

        wrapped_title = "\n".join(textwrap.wrap(column, width=wrap))
        ax.set_title(wrapped_title, color=color, fontsize=title_size, pad=8)
        ax.tick_params(axis="both", labelsize=8)

    legend_elements = [
        Patch(facecolor="none", edgecolor="none", label="Distribuzione:"),
        Patch(facecolor="none", edgecolor="green", label="~Simmetrica"),
        Patch(facecolor="none", edgecolor="red", label="Asimmetrica"),
    ]

    fig.legend(
        handles=legend_elements,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
    )

    plt.suptitle("Skewness Features")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def show_correlation_matrix(df: pd.DataFrame, h: float, w: float) -> None:
    """Mostra la matrice di correlazione delle colonne di un DataFrame.

    :param df: DataFrame sorgente.
    :param h: Altezza del grafico.
    :param w: Larghezza del grafico.
    """
    plt.figure(figsize=(h, w))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", center=0)
    plt.title("Matrice di Correlazione", pad=20)
    plt.subplots_adjust(top=0.9, bottom=0.1)
    plt.show()


def show_correlazione_features_target(X: pd.DataFrame, y: pd.Series, n_cols: int) -> None:
    """Mostra i grafici di correlazione tra ciascuna feature di ``X`` e il target ``y``.

    :param X: DataFrame con le feature indipendenti.
    :param y: Serie con il target dipendente.
    :param n_cols: Numero di colonne nella griglia dei grafici.
    """
    n_rows = int(np.ceil(X.shape[1] / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * 3, n_cols * n_rows), squeeze=False)

    for i, feat in enumerate(X.columns.tolist()):
        r, c = divmod(i, n_cols)
        ax = axes[r, c]

        sns.scatterplot(x=X[feat], y=y, ax=ax, alpha=0.6, edgecolor="none")
        sns.regplot(x=X[feat], y=y, ax=ax, scatter=False, color="red")

        title = "\n".join(textwrap.wrap(feat, width=22))
        ax.set_title(title, fontsize=9, pad=8)
        ax.set_xlabel(None)
        ax.set_ylabel("target", fontsize=8)
        ax.tick_params(axis="both", labelsize=7)

    total_plots = len(X.columns)
    for i in range(total_plots, n_rows * n_cols):
        r, c = divmod(i, n_cols)
        fig.delaxes(axes[r][c])

    plt.suptitle("Correlazione Features vs Target", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
