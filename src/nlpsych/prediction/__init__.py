"""Predictive modeling with cross-validation or a protected test set."""

from .blocks import build_predictor_blocks
from .metrics import calibration_table, metric_values, threshold_table
from .validation import (
    PERMUTATION_ASSUMPTIONS,
    CVConfig,
    detect_task,
    make_development_test_split,
    make_persistent_test_membership,
    make_splits,
    permute_outcome,
)
from .workflow import (
    ModelConfig,
    bootstrap_prediction_intervals,
    corrected_repeated_cv_comparison,
    evaluate_prediction,
    evaluate_prediction_holdout,
)

__all__ = [
    "CVConfig",
    "ModelConfig",
    "evaluate_prediction",
    "evaluate_prediction_holdout",
    "bootstrap_prediction_intervals",
    "corrected_repeated_cv_comparison",
    "detect_task",
    "make_splits",
    "make_development_test_split",
    "make_persistent_test_membership",
    "permute_outcome",
    "metric_values",
    "calibration_table",
    "threshold_table",
    "PERMUTATION_ASSUMPTIONS",
    "build_predictor_blocks",
]
