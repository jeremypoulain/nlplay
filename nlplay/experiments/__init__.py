"""Experiment tooling built on the models: benchmarks (benchmark), hyperparameter search (tuning),
cross-validation (cross_validate_torch, imported on first use) and error analysis (error_analysis)."""

from nlplay.utils.lazy_exports import lazy_exports

__all__, __getattr__, __dir__ = lazy_exports(__name__, {
    "CrossValidationResult": ".cross_validation",
    "accuracy_by_length": ".error_analysis",
    "confused_pairs": ".error_analysis",
    "cross_validate_torch": ".cross_validation",
    "explore": ".error_analysis",
    "label_issues": ".error_analysis",
    "overlapping_classes": ".error_analysis",
    "prediction_table": ".error_analysis",
    "prediction_table_from_cv": ".error_analysis",
    "sequence_stats": ".error_analysis",
    "truncation_impact": ".error_analysis",
})
