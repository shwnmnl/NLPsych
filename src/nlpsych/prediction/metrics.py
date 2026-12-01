"""Explicit task-specific metrics; undefined quantities remain missing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn import metrics as skm

REGRESSION_METRICS = ("r2", "mse", "rmse", "mae", "pearson", "spearman")
CLASSIFICATION_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "f1_weighted",
    "precision_macro",
    "recall_macro",
    "sensitivity",
    "specificity",
    "precision",
    "recall",
    "roc_auc",
    "average_precision",
    "roc_auc_ovr_macro",
    "average_precision_macro",
    "brier",
    "log_loss",
    "ece",
)
LOWER_IS_BETTER = {"mse", "rmse", "mae", "brier", "log_loss", "ece"}


def metric_values(task, y, prediction, probabilities=None, *, n_classes=None) -> dict[str, float]:
    y, prediction = np.asarray(y), np.asarray(prediction)
    if len(y) != len(prediction) or not len(y):
        raise ValueError("Metric inputs must be aligned and nonempty.")
    if task == "regression":
        mse = float(skm.mean_squared_error(y, prediction))
        variable = len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0
        return {
            "r2": float(skm.r2_score(y, prediction, force_finite=False))
            if len(y) > 1 and np.std(y) > 0
            else np.nan,
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(skm.mean_absolute_error(y, prediction)),
            "pearson": float(pearsonr(y, prediction).statistic) if variable else np.nan,
            "spearman": float(spearmanr(y, prediction).statistic) if variable else np.nan,
        }
    if task != "classification":
        raise ValueError("Task must be regression or classification.")
    n_classes = int(n_classes or max(np.max(y), np.max(prediction)) + 1)
    labels = np.arange(n_classes)
    result = {metric: np.nan for metric in CLASSIFICATION_METRICS}
    result.update(
        accuracy=float(skm.accuracy_score(y, prediction)),
        balanced_accuracy=float(skm.balanced_accuracy_score(y, prediction)),
        f1_macro=float(
            skm.f1_score(y, prediction, labels=labels, average="macro", zero_division=0)
        ),
        f1_weighted=float(
            skm.f1_score(y, prediction, labels=labels, average="weighted", zero_division=0)
        ),
        precision_macro=float(
            skm.precision_score(y, prediction, labels=labels, average="macro", zero_division=0)
        ),
        recall_macro=float(
            skm.recall_score(y, prediction, labels=labels, average="macro", zero_division=0)
        ),
    )
    if n_classes == 2:
        tn, fp, fn, tp = skm.confusion_matrix(y, prediction, labels=labels).ravel()
        result["sensitivity"] = result["recall"] = float(tp / (tp + fn)) if tp + fn else np.nan
        result["specificity"] = float(tn / (tn + fp)) if tn + fp else np.nan
        result["precision"] = float(tp / (tp + fp)) if tp + fp else np.nan
    if probabilities is None:
        return result
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(y), n_classes) or not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must be finite, with one column per recorded class.")
    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Class probabilities must be within [0,1] and sum to one.")
    onehot = np.eye(n_classes)[y.astype(int)]
    # Binary convention on [0,1]; multiclass sum-of-squares on [0,2], recorded explicitly.
    result["brier"] = (
        float(np.mean((probabilities[:, 1] - y) ** 2))
        if n_classes == 2
        else float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1)))
    )
    result["log_loss"] = float(skm.log_loss(y, probabilities, labels=labels))
    calibration = calibration_table(y, probabilities)
    result["ece"] = float((calibration["absolute_gap"] * calibration["n"]).sum() / len(y))
    if len(np.unique(y)) == n_classes:
        if n_classes == 2:
            result["roc_auc"] = float(skm.roc_auc_score(y, probabilities[:, 1]))
            result["average_precision"] = float(skm.average_precision_score(y, probabilities[:, 1]))
        else:
            result["roc_auc_ovr_macro"] = float(
                skm.roc_auc_score(
                    y, probabilities, multi_class="ovr", average="macro", labels=labels
                )
            )
            result["average_precision_macro"] = float(
                skm.average_precision_score(onehot, probabilities, average="macro")
            )
    return result


def calibration_table(y, probabilities, bins=10):
    """Equal-width binary positive-class or multiclass top-label calibration."""
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if probabilities.shape[1] == 2:
        confidence, observed = probabilities[:, 1], (y == 1).astype(float)
        kind = "positive_class"
    else:
        confidence, observed = (
            probabilities.max(axis=1),
            (probabilities.argmax(axis=1) == y).astype(float),
        )
        kind = "top_label"
    assignments = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        mask = assignments == index
        if mask.any():
            predicted, actual = float(confidence[mask].mean()), float(observed[mask].mean())
            rows.append(
                {
                    "bin": index,
                    "n": int(mask.sum()),
                    "predicted_probability": predicted,
                    "observed_fraction": actual,
                    "absolute_gap": abs(predicted - actual),
                    "kind": kind,
                }
            )
    return pd.DataFrame(rows)


def threshold_table(y, probabilities):
    """Descriptive test-prediction diagnostics, never threshold selection."""
    if np.asarray(probabilities).shape[1] != 2:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "threshold": threshold,
                **metric_values(
                    "classification", y, (probabilities[:, 1] >= threshold).astype(int), n_classes=2
                ),
            }
            for threshold in np.linspace(0, 1, 21)
        ]
    )
