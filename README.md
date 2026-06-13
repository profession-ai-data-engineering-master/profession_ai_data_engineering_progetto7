# Previsione della Progressione del Diabete

[![CI](https://github.com/profession-ai-data-engineering-master/profession_ai_data_engineering_progetto7/actions/workflows/ci.yml/badge.svg)](https://github.com/profession-ai-data-engineering-master/profession_ai_data_engineering_progetto7/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)

Modello di **regressione** che stima la progressione del diabete a partire dai dati clinici di un paziente. Caso d'uso fittizio *MedPredict s.r.l.*: fornire ai medici uno strumento di supporto decisionale per personalizzare i piani terapeutici.

> Progetto del Master in Data Engineering di ProfessionAI — corso *ML Fundamentals*.

## Dataset

Il *Diabetes dataset* di scikit-learn (442 pazienti), caricato non scalato e riportato a uno stato grezzo per svolgere da zero il preprocessing. Feature cliniche: età, sesso, BMI, pressione e sei misure sieriche (`s1`–`s6`). Il target è una misura quantitativa della progressione della malattia a un anno.

## Approccio

Il notebook segue il framework **OSEMN**, con tutta la logica di preprocessing incapsulata in **pipeline scikit-learn** (il fit avviene dentro ogni fold della cross-validation → nessun data leakage):

1. **Obtain** — caricamento del dataset grezzo.
2. **Scrub** — imputazione, de-duplicazione, encoding di `sex` (one-hot), **feature engineering** (6 feature derivate a base clinica: interazione età×BMI, rapporto HDL, ecc.), `PowerTransformer` (yeo-johnson) e `RobustScaler`.
3. **Explore** — matrice di correlazione e relazione feature–target.
4. **Model** — confronto tra un modello **base** e uno **avanzato** in 5-fold cross-validation.
5. **iNterpret** — confronto delle metriche e scelta del modello.

## Risultati

5-fold cross-validation (media sui fold di test):

| Modello | R² | MSE | RMSE | MAE |
|---|---|---|---|---|
| Base — `SelectKBest(9)` + `LinearRegression` | 0.444 | 3213 | 56.6 | 46.4 |
| **Avanzato — `ElasticNetCV`** | **0.476** | **3035** | **55.0** | **44.4** |

Il modello avanzato è quello scelto: **+7.2% R²** e **−5.6% MSE** rispetto al baseline. I valori (~0.48 di R²) sono realistici per questo dataset, intrinsecamente rumoroso.

## Struttura della repo

```
.
├── diabetes/                 # package: tutta la logica testabile
│   ├── data.py               # caricamento dataset + de-duplicazione
│   ├── features.py           # transformer di feature engineering
│   ├── pipelines.py          # factory delle pipeline e dei modelli
│   ├── evaluation.py         # valutazione in cross-validation
│   └── plots.py              # utility di visualizzazione
├── tests/                    # 21 test · coverage 99%
├── profession_ai_data_engineering_progetto7.ipynb   # notebook narrativo (OSEMN)
├── pyproject.toml            # metadata, dipendenze, config ruff/mypy/pytest
└── .github/workflows/ci.yml  # CI: ruff + mypy + pytest
```

Il notebook è la **narrazione**; la logica vive nel package `diabetes/`, così è testabile, type-checkata e riutilizzabile.

## Riproducibilità

Richiede Python 3.12.

```bash
# ambiente virtuale
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# installa il package + dipendenze
pip install -e ".[dev,notebook]"

# qualità: lint, type check, test con coverage
ruff check diabetes tests
mypy
pytest

# notebook
jupyter lab
```

## Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · seaborn · pytest · ruff · mypy · GitHub Actions
