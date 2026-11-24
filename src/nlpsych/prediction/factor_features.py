"""Training-fold-only EFA score features for predictive pipelines."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from nlpsych.measures import ScaleSpec, exploratory_factor_analysis, prepare_items
from nlpsych.measures.scoring import numeric_items


class FactorFeatures(TransformerMixin, BaseEstimator):
    """Refit a saved Pearson EFA configuration on each training fold.

    Parameters are assigned without mutation, making the transformer cloneable.
    Missing rows produce missing factor features for downstream fold-fitted
    imputation. No outcome, held-out response, or full-sample loading is used.

    Parameters
    ----------
    items : tuple of str, optional
        Raw item columns in the order used to fit the EFA. Required for arrays.
    settings : dict, optional
        Recorded EFA settings: extraction, rotation, n_factors, score_method,
        tolerance, and maxiter are honored. Null retention simulations are omitted.
        Correlation must be Pearson. A scoring_spec key is accepted as a fallback.
    scoring_spec : dict, optional
        Explicit ScaleSpec dictionary for range validation and reverse coding.
    factors : tuple of str, optional
        Factor names to emit (e.g. ("factor_1",)); all fitted factors by default.

    Notes
    -----
    Factor order/sign can differ across training folds. If only selected factor
    indices are retained, they do not imply correspondence to a named full-sample
    psychological factor. Using all extracted scores preserves the fitted factor
    space. Spearman EFA is rejected because full-sample midranks must not be reused
    to transform held-out observations.
    """

    def __init__(self, items=None, settings=None, scoring_spec=None, factors=None):
        self.items = items
        self.settings = settings
        self.scoring_spec = scoring_spec
        self.factors = factors

    def _frame(self, X, *, fitting=False):
        if isinstance(X, pd.DataFrame):
            names = (
                tuple(X.columns)
                if fitting and self.items is None
                else tuple(self.items)
                if fitting
                else self.input_features_
            )
            return numeric_items(X, names)
        matrix = np.asarray(X)
        names = (
            tuple(self.items)
            if fitting and self.items is not None
            else getattr(self, "input_features_", ())
        )
        if matrix.ndim != 2 or not names or matrix.shape[1] != len(names):
            raise ValueError(
                "Array factor predictors must be a two-dimensional matrix matching explicit raw item names."
            )
        return numeric_items(pd.DataFrame(matrix, columns=names), names)

    def _prepare(self, frame):
        return prepare_items(frame, self.spec_) if self.spec_ is not None else frame

    def fit(self, X, y=None):
        frame = self._frame(X, fitting=True)
        settings = deepcopy(self.settings or {})
        if settings.get("correlation", "pearson") != "pearson":
            raise ValueError(
                "Predictive factor features currently require Pearson EFA. Spearman needs a validated "
                "training-only out-of-sample rank mapping; full-sample ranks cannot be reused."
            )
        if settings.get("score_method", "regression") == "none":
            raise ValueError(
                "Predictive EFA requires an explicit regression or Bartlett factor-scoring method."
            )
        spec_dict = (
            self.scoring_spec if self.scoring_spec is not None else settings.get("scoring_spec")
        )
        self.spec_ = ScaleSpec.from_dict(spec_dict) if spec_dict is not None else None
        if self.spec_ is not None and tuple(self.spec_.items) != tuple(frame.columns):
            raise ValueError(
                "The predictive factor item order must match the recorded scoring specification."
            )
        prepared = self._prepare(frame)
        allowed = (
            "n_factors",
            "correlation",
            "extraction",
            "rotation",
            "score_method",
            "maxiter",
            "tolerance",
            "cross_loading_cutoff",
            "seed",
        )
        kwargs = {key: settings[key] for key in allowed if key in settings}
        result = exploratory_factor_analysis(
            prepared, tuple(prepared.columns), parallel_iterations=0, **kwargs
        )
        if "score_coefficients" not in result.tables:
            issues = "; ".join(d.message for d in result.diagnostics if d.severity == "error")
            raise ValueError(f"Training-fold EFA cannot produce factor scores: {issues}")
        coefficients = result.tables["score_coefficients"]
        outputs = tuple(coefficients.columns) if self.factors is None else tuple(self.factors)
        if (
            not outputs
            or len(set(outputs)) != len(outputs)
            or not set(outputs).issubset(coefficients.columns)
        ):
            raise ValueError("Selected predictive factors must be distinct fitted factor names.")
        standardization = result.tables["score_standardization"]
        self.input_features_ = tuple(prepared.columns)
        self.feature_names_in_ = np.asarray(self.input_features_, dtype=object)
        self.n_features_in_ = len(self.input_features_)
        self.output_features_ = outputs
        self.mean_ = standardization["mean"].to_numpy().copy()
        self.scale_ = standardization["std_ddof1"].to_numpy().copy()
        self.coefficients_ = coefficients[list(outputs)].to_numpy().copy()
        self.n_complete_training_ = result.results["n_complete"]
        # Keep compact fold provenance; source observations/scores are not retained.
        self.fit_settings_ = result.settings
        self.fit_diagnostics_ = result.diagnostics
        self.fit_statistics_ = result.results
        return self

    def transform(self, X):
        check_is_fitted(self, ("coefficients_", "mean_", "scale_"))
        frame = self._prepare(self._frame(X))
        matrix = frame.to_numpy()
        complete = np.isfinite(matrix).all(axis=1)
        output = np.full((len(matrix), len(self.output_features_)), np.nan)
        output[complete] = ((matrix[complete] - self.mean_) / self.scale_) @ self.coefficients_
        return output

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_features_")
        if input_features is not None and tuple(input_features) != self.input_features_:
            raise ValueError("Input feature names differ from the fitted raw-item order.")
        return np.asarray(self.output_features_, dtype=object)
