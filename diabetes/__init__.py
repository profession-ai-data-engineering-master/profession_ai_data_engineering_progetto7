"""Package per la previsione della progressione del diabete (caso d'uso MedPredict).

La logica analitica (caricamento dati, transformer di feature engineering, utility
di plotting, valutazione modelli e costruzione delle pipeline) vive qui; il notebook
resta la narrazione che importa e orchestra questi componenti.
"""

from diabetes.data import load_raw_dataset, split_features_target
from diabetes.evaluation import evaluate_model
from diabetes.pipelines import (
    build_advanced_model,
    build_base_model,
    build_cleaning_pipeline,
    build_distribution_pipeline,
    build_duplicates_handler,
    build_encoding_handler,
    build_encoding_pipeline,
    build_feature_engineering_pipeline,
    build_formats_handler,
    build_missing_values_handler,
    build_scaling_pipeline,
)
from diabetes.plots import (
    show_correlation_matrix,
    show_correlazione_features_target,
    show_distribuzione,
)

__version__ = "0.1.0"

__all__ = [
    "load_raw_dataset",
    "split_features_target",
    "evaluate_model",
    "build_missing_values_handler",
    "build_duplicates_handler",
    "build_formats_handler",
    "build_cleaning_pipeline",
    "build_encoding_handler",
    "build_encoding_pipeline",
    "build_feature_engineering_pipeline",
    "build_distribution_pipeline",
    "build_scaling_pipeline",
    "build_base_model",
    "build_advanced_model",
    "show_distribuzione",
    "show_correlation_matrix",
    "show_correlazione_features_target",
    "__version__",
]
