"""Paired, repeated/nested predictive evaluation with fold-local preprocessing."""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, ttest_1samp
from scipy.stats import t as student_t
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV
from sklearn.metrics import confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from statsmodels.stats.multitest import multipletests

from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash, json_safe, software_versions

from .metrics import LOWER_IS_BETTER, calibration_table, metric_values, threshold_table
from .validation import (
    PERMUTATION_ASSUMPTIONS,
    CVConfig,
    detect_task,
    make_development_test_split,
    make_splits,
    permute_outcome,
)


@dataclass(frozen=True)
class ModelConfig:
    estimator: str = "linear"
    scale: bool = True
    pca_components: int | None = None
    select_k: int | None = None
    feature_selection_method: str = "f_test"
    parameters: dict = field(default_factory=dict)
    parameter_grid: dict = field(default_factory=dict)
    tuning_metric: str | None = None

    def __post_init__(self):
        if self.estimator not in {"linear", "lasso", "forest", "linear_svc"}:
            raise ValueError("Unknown estimator.")
        if self.pca_components is not None and self.pca_components < 1:
            raise ValueError("PCA dimensions must be positive.")
        if self.select_k is not None and self.select_k < 1:
            raise ValueError("Selected feature count must be positive.")
        if self.feature_selection_method not in {"f_test", "mutual_information"}:
            raise ValueError("Feature selection must use an F-test or mutual information.")
        if len(list(ParameterGrid(self.parameter_grid))) > 40:
            raise ValueError("Limit the tuning grid to 40 candidates per model.")


def _pipeline(X, task, model, seed):
    if model.estimator == "linear":
        estimator = (
            Ridge()
            if task == "regression"
            else LogisticRegression(max_iter=2000, random_state=seed)
        )
    elif model.estimator == "lasso":
        if task != "regression":
            raise ValueError("Lasso is available for continuous regression.")
        estimator = Lasso(max_iter=5000, random_state=seed)
    elif model.estimator == "linear_svc":
        if task != "classification":
            raise ValueError("Linear SVC is a classification estimator.")
        estimator = LinearSVC(random_state=seed, max_iter=5000)
    else:
        estimator = (RandomForestRegressor if task == "regression" else RandomForestClassifier)(
            n_estimators=100, random_state=seed, n_jobs=1
        )
    estimator.set_params(**model.parameters)
    direct = X.attrs.get("direct_columns", list(X))
    numeric = list(X[direct].select_dtypes(include="number").columns)
    categorical = [c for c in direct if c not in numeric]
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if model.scale:
        numeric_steps.append(("scale", StandardScaler()))
    transformers = []
    for index, factor in enumerate(X.attrs.get("factor_blocks", [])):
        from .factor_features import FactorFeatures

        factor_steps = [
            (
                "factor",
                FactorFeatures(
                    items=tuple(factor["items"]),
                    settings=factor["settings"],
                    scoring_spec=factor["scoring_spec"],
                    factors=tuple(factor["factors"]),
                ),
            ),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ]
        if model.scale:
            factor_steps.append(("scale", StandardScaler()))
        transformers.append((f"factor_{index}", Pipeline(factor_steps), factor["items"]))
    if numeric:
        transformers.append(("numeric", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                        ),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )
    steps = [("prepare", ColumnTransformer(transformers, sparse_threshold=0))]
    if model.select_k:
        if model.feature_selection_method == "mutual_information":
            score_function = partial(
                mutual_info_regression if task == "regression" else mutual_info_classif,
                random_state=seed,
            )
        else:
            score_function = f_regression if task == "regression" else f_classif
        steps.append(("select", SelectKBest(score_function, k=model.select_k)))
    if model.pca_components:
        steps.append(("pca", PCA(n_components=model.pca_components, svd_solver="full")))
    steps.append(("model", estimator))
    return Pipeline(steps)


DEFAULT_TUNING_METRIC = {"regression": "r2", "classification": "balanced_accuracy"}


def _log_grid(low, high):
    """Half-decade steps from 10**low to 10**high."""
    return [float(value) for value in np.logspace(low, high, 2 * (high - low) + 1)]


def _default_grid(task, model):
    """Default search space per estimator.

    The penalty ranges are deliberately wide. With sentence embeddings the number of
    features is often close to the number of observations, and the useful amount of
    shrinkage can then be orders of magnitude larger than library defaults; a narrow
    grid can turn real signal into a large negative out-of-sample R².
    """
    if model.estimator == "forest":
        return {"model__max_depth": [None, 5], "model__min_samples_leaf": [1, 5]}
    if model.estimator == "lasso":
        return {"model__alpha": _log_grid(-4, 1)}
    if task == "regression":
        return {"model__alpha": _log_grid(-2, 6)}
    return {"model__C": _log_grid(-6, 2)}


def _search_space(task, model):
    """The estimator's default grid, overridden or extended by user-supplied entries."""
    return {**_default_grid(task, model), **model.parameter_grid}


class _RidgePathSearch(BaseEstimator, RegressorMixin):
    """Grid search over ridge penalties that gives GridSearchCV's answer at a fraction of the cost.

    GridSearchCV refits the whole pipeline (imputation, scaling, column selection) for every
    penalty in every inner fold. Here each inner fold's preprocessing is fit once, and one
    eigendecomposition of its centred training matrix gives (XᵀX + alpha I)⁻¹ Xᵀy for every
    penalty at once. The choice of penalty (mean inner score, first of any ties) and the final
    refit on all training rows are the same as GridSearchCV's.
    """

    def __init__(self, pipeline, alphas, splits, scoring):
        self.pipeline = pipeline
        self.alphas = alphas
        self.splits = splits
        self.scoring = scoring

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        alphas = np.asarray(self.alphas, dtype=float)
        scores = np.empty((len(self.splits), len(alphas)))
        for index, (train, test) in enumerate(self.splits):
            prepare = clone(Pipeline(self.pipeline.steps[:-1]))
            train_matrix = _dense(prepare.fit_transform(X.iloc[train], y[train]))
            test_matrix = _dense(prepare.transform(X.iloc[test]))
            x_mean, y_mean = train_matrix.mean(axis=0), y[train].mean()
            centred, target = train_matrix - x_mean, y[train] - y_mean
            test_centred = test_matrix - x_mean
            # One column of predictions per penalty, from an eigendecomposition of whichever
            # Gram matrix is smaller (features × features, or rows × rows).
            if centred.shape[1] <= centred.shape[0]:
                values, vectors = np.linalg.eigh(centred.T @ centred)
                projected = vectors.T @ (centred.T @ target)
                basis = test_centred @ vectors
            else:
                values, vectors = np.linalg.eigh(centred @ centred.T)
                projected = vectors.T @ target
                basis = test_centred @ (centred.T @ vectors)
            shrink = 1.0 / (np.clip(values, 0, None)[:, None] + alphas[None, :])
            predictions = basis @ (shrink * projected[:, None]) + y_mean
            for column in range(len(alphas)):
                observed, predicted = y[test], predictions[:, column]
                scores[index, column] = (
                    r2_score(observed, predicted)
                    if self.scoring == "r2"
                    else -mean_squared_error(observed, predicted)
                )
        mean = scores.mean(axis=0)
        best = int(np.argmax(mean))
        self.cv_scores_ = scores
        self.best_params_ = {"model__alpha": float(alphas[best])}
        self.best_score_ = float(mean[best])
        self.best_estimator_ = clone(self.pipeline).set_params(**self.best_params_).fit(X, y)
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)


def _dense(matrix):
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix, dtype=float)


def _tuned_estimator(X, y_train, task, cv, model, seed, groups_train, inner_seed):
    """An unfitted estimator that, when tuning is on, tunes only on the training rows it is fit on.

    Two linear cases use scikit-learn's built-in path searches, which give the same answer
    as a grid search over the same candidates at a fraction of the cost:

    - Ridge regression on independent observations: RidgeCV's efficient leave-one-out.
      Grouped data are excluded, because leave-one-out would let one participant's other
      responses inform the choice of penalty.
    - Logistic regression: LogisticRegressionCV over the same inner folds a grid search
      would use (group-aware when groups are given), warm-starting along the C path.

    Everything else uses GridSearchCV over inner folds of the training rows.
    """
    pipeline = _pipeline(X, task, model, seed)
    if not cv.tune:
        return pipeline
    grid = _search_space(task, model)
    scoring = model.tuning_metric or DEFAULT_TUNING_METRIC[task]
    if (
        model.estimator == "linear"
        and task == "regression"
        and groups_train is None
        and set(grid) == {"model__alpha"}
        and scoring in {"r2", "neg_mean_squared_error"}
    ):
        return pipeline.set_params(model=RidgeCV(alphas=grid["model__alpha"]))
    inner = replace(cv, folds=cv.inner_folds, repeats=1, tune=False, seed=inner_seed)
    inner_splits = make_splits(y_train, inner, task=task, groups=groups_train)
    if (
        model.estimator == "linear"
        and task == "regression"
        and set(grid) == {"model__alpha"}
        and set(model.parameters) <= {"alpha"}
        and scoring in {"r2", "neg_mean_squared_error"}
    ):
        return _RidgePathSearch(
            pipeline,
            grid["model__alpha"],
            [(split["train"], split["test"]) for split in inner_splits],
            scoring,
        )
    if model.estimator == "linear" and task == "classification" and set(grid) == {"model__C"}:
        base = pipeline.named_steps["model"]
        return pipeline.set_params(
            model=LogisticRegressionCV(
                Cs=grid["model__C"],
                cv=[(split["train"], split["test"]) for split in inner_splits],
                scoring=scoring,
                max_iter=base.max_iter,
                random_state=base.random_state,
            )
        )
    return GridSearchCV(
        pipeline,
        grid,
        scoring=scoring,
        cv=[(split["train"], split["test"]) for split in inner_splits],
        n_jobs=1,
        error_score="raise",
    )


def _best_columns(parameters):
    """One table column per tuned parameter, e.g. {'model__alpha': 10} -> {'best_alpha': 10}.

    Tables are stored cell by cell in project archives, which cannot hold dicts, and flat
    columns are also easier to read in reports and CSV exports.
    """
    return {f"best_{name.removeprefix('model__')}": value for name, value in parameters.items()}


def _tuning_record(fitted):
    """What tuning selected for one fitted estimator, or None if nothing was tuned."""
    if isinstance(fitted, GridSearchCV):
        return {
            **_best_columns(json_safe(fitted.best_params_)),
            "inner_score": fitted.best_score_,
            "tuning_metric": fitted.scoring,
            "tuning_method": "grid search with inner cross-validation",
        }
    if isinstance(fitted, _RidgePathSearch):
        return {
            **_best_columns(fitted.best_params_),
            "inner_score": fitted.best_score_,
            "tuning_metric": fitted.scoring,
            "tuning_method": "grid search with inner cross-validation (shared ridge path)",
        }
    final = fitted.named_steps.get("model") if isinstance(fitted, Pipeline) else None
    if isinstance(final, RidgeCV):
        return {
            **_best_columns({"model__alpha": float(final.alpha_)}),
            "inner_score": float(final.best_score_),
            "tuning_metric": "neg_mean_squared_error",
            "tuning_method": "efficient leave-one-out (RidgeCV)",
        }
    if isinstance(final, LogisticRegressionCV):
        scores = np.mean(next(iter(final.scores_.values())), axis=0)
        return {
            **_best_columns({"model__C": float(np.ravel(final.C_)[0])}),
            "inner_score": float(scores.max()),
            "tuning_metric": final.scoring,
            "tuning_method": "regularization path with inner cross-validation (LogisticRegressionCV)",
        }
    return None


def _grid_edge_diagnostics(tuning, grid):
    """Warn when most fits select the smallest or largest candidate of a numeric parameter."""
    diagnostics = []
    if tuning is None or tuning.empty:
        return diagnostics
    for parameter, candidates in grid.items():
        numeric = sorted(v for v in candidates if isinstance(v, (int, float)) and v is not None)
        if len(numeric) < 2:
            continue
        column = f"best_{parameter.removeprefix('model__')}"
        if column not in tuning:
            continue
        chosen = [value for value in tuning[column] if value is not None and not pd.isna(value)]
        if not chosen:
            continue
        low = sum(np.isclose(value, numeric[0]) for value in chosen)
        high = sum(np.isclose(value, numeric[-1]) for value in chosen)
        for count, end, meaning in (
            (low, "smallest", "the search range may be too narrow at that end"),
            (
                high,
                "largest",
                "for a penalty this usually means the model shrank toward the "
                "mean prediction (little usable signal); otherwise widen the search range",
            ),
        ):
            if count > len(chosen) / 2:
                diagnostics.append(
                    Diagnostic(
                        "tuning_at_grid_edge",
                        f"{parameter.removeprefix('model__')} was set to its {end} candidate "
                        f"({numeric[0] if end == 'smallest' else numeric[-1]:g}) in {count} of "
                        f"{len(chosen)} tuned fits; {meaning}.",
                        "warning",
                    )
                )
    return diagnostics


def _clean_X(frame):
    frame = frame.copy()
    if not frame.columns.is_unique or not frame.index.is_unique or not len(frame.columns):
        raise ValueError("Predictors need unique variable and row labels and at least one column.")
    for c in frame:
        if pd.api.types.is_numeric_dtype(frame[c]):
            frame[c] = frame[c].astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            frame[c] = (
                frame[c].map(lambda value: str(value) if pd.notna(value) else np.nan).astype(object)
            )
    return frame


def _fit_evaluate(blocks, y, task, cv, model, groups, *, include_baselines=True):
    splits = make_splits(y, cv, task=task, groups=groups)
    n_classes = len(np.unique(y)) if task == "classification" else None
    names = list(blocks)
    if include_baselines:
        names += (
            ["Dummy: mean", "Dummy: median"]
            if task == "regression"
            else ["Dummy: majority", "Dummy: stratified"]
        )
    prediction_rows, fold_rows, tuning_rows, feature_rows = [], [], [], []
    for split in splits:
        train, test, seed = split["train"], split["test"], split["seed"]
        for name in names:
            X = blocks[name] if name in blocks else next(iter(blocks.values()))
            if name.startswith("Dummy:"):
                strategy = name.split(": ")[1]
                fitted = (
                    DummyRegressor(strategy=strategy)
                    if task == "regression"
                    else DummyClassifier(
                        strategy="most_frequent" if strategy == "majority" else "stratified",
                        random_state=seed + split["fold"],
                    )
                )
            else:
                fitted = _tuned_estimator(
                    X,
                    y[train],
                    task,
                    cv,
                    model,
                    seed,
                    np.asarray(groups)[train] if groups is not None else None,
                    inner_seed=seed + 1000 + split["fold"],
                )
            fitted.fit(X.iloc[train], y[train])
            prediction = fitted.predict(X.iloc[test])
            probabilities = (
                fitted.predict_proba(X.iloc[test]) if hasattr(fitted, "predict_proba") else None
            )
            record = _tuning_record(fitted)
            if record is not None:
                tuning_rows.append(
                    {
                        "model": name,
                        "repeat": split["repeat"],
                        "fold": split["fold"],
                        **record,
                        "inner_folds": cv.inner_folds,
                        "inner_seed": seed + 1000 + split["fold"],
                    }
                )
            pipeline = (
                fitted.best_estimator_
                if isinstance(fitted, (GridSearchCV, _RidgePathSearch))
                else fitted
            )
            if isinstance(pipeline, Pipeline):
                if "select" in pipeline.named_steps:
                    feature_names = pipeline.named_steps["prepare"].get_feature_names_out()
                    support = pipeline.named_steps["select"].get_support()
                    for feature, selected in zip(feature_names, support):
                        feature_rows.append(
                            {
                                "model": name,
                                "repeat": split["repeat"],
                                "fold": split["fold"],
                                "feature": feature,
                                "selected": bool(selected),
                            }
                        )
            fold_rows.append(
                {
                    "model": name,
                    "repeat": split["repeat"],
                    "fold": split["fold"],
                    "n_train": len(train),
                    "n_test": len(test),
                    **metric_values(task, y[test], prediction, probabilities, n_classes=n_classes),
                }
            )
            for offset, row in enumerate(test):
                record = {
                    "model": name,
                    "repeat": split["repeat"],
                    "fold": split["fold"],
                    "row_position": int(row),
                    "observed": y[row],
                    "prediction": prediction[offset],
                }
                if probabilities is not None:
                    record.update(
                        {
                            f"probability_{label}": probabilities[offset, label]
                            for label in range(n_classes)
                        }
                    )
                prediction_rows.append(record)
    predictions = pd.DataFrame(prediction_rows)
    repeat_rows = []
    for (name, repeat), values in predictions.groupby(["model", "repeat"], sort=False):
        values = values.sort_values("row_position")
        probability_columns = [f"probability_{i}" for i in range(n_classes or 0)]
        probabilities = (
            values[probability_columns].to_numpy()
            if probability_columns
            and set(probability_columns).issubset(values)
            and values[probability_columns].notna().all().all()
            else None
        )
        repeat_rows.append(
            {
                "model": name,
                "repeat": repeat,
                **metric_values(
                    task, values.observed, values.prediction, probabilities, n_classes=n_classes
                ),
            }
        )
    return (
        predictions,
        pd.DataFrame(repeat_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(tuning_rows),
        pd.DataFrame(feature_rows),
        splits,
    )


def _aggregate_predictions(predictions, task, n_classes):
    result = {}
    for name, values in predictions.groupby("model", sort=False):
        grouped = values.groupby("row_position", sort=True)
        probabilities = None
        probability_columns = [f"probability_{i}" for i in range(n_classes or 0)]
        if (
            probability_columns
            and set(probability_columns).issubset(values)
            and values[probability_columns].notna().all().all()
        ):
            probabilities = grouped[probability_columns].mean().to_numpy()
            predicted = probabilities.argmax(axis=1)
        elif task == "regression":
            predicted = grouped.prediction.mean().to_numpy()
        else:
            predicted = grouped.prediction.agg(lambda x: x.mode().iloc[0]).to_numpy()
        result[name] = (predicted, probabilities)
    return result


def _permutation_null(blocks, permuted, task, cv, model, groups):
    _, repeats, _, _, _, _ = _fit_evaluate(
        blocks, permuted, task, cv, model, groups, include_baselines=False
    )
    return repeats


def _ridge_spectrum(matrix):
    """Centre a training matrix X and return (mean, eigenvalues λ, feature directions V).

    V holds orthonormal eigenvectors of XᵀX for its nonzero eigenvalues λ, so that with the
    training basis B = X V the ridge prediction for new rows is
    (new − mean) V · diag(1 / (λ + alpha)) · Bᵀ y. When there are more columns than rows, V is
    built from the smaller XXᵀ = U diag(λ) Uᵀ as V = Xᵀ U diag(λ^-1/2); directions with zero
    eigenvalue add nothing to a ridge fit and are dropped.
    """
    mean = matrix.mean(axis=0)
    centred = matrix - mean
    if centred.shape[1] <= centred.shape[0]:
        values, vectors = np.linalg.eigh(centred.T @ centred)
        return mean, np.clip(values, 0, None), vectors
    values, vectors = np.linalg.eigh(centred @ centred.T)
    keep = values > max(values.max(), 0) * 1e-12
    values, vectors = values[keep], vectors[:, keep]
    return mean, values, (centred.T @ vectors) / np.sqrt(values)


def _ridge_basis(spectrum):
    """A function mapping rows to their coordinates on a spectrum's feature directions."""
    mean, _, directions = spectrum
    return lambda frame: (frame - mean) @ directions


def _ridge_path_predictions(train_matrix, new_matrix, targets, alphas):
    """Ridge predictions for new rows, for every target column and every penalty.

    Returns an array of shape (alphas, new rows, targets). The intercept is not penalised,
    as in scikit-learn's Ridge.
    """
    spectrum = _ridge_spectrum(train_matrix)
    basis = _ridge_basis(spectrum)
    values = spectrum[1]
    target_mean = targets.mean(axis=0)
    projected = basis(train_matrix).T @ (targets - target_mean)
    new_basis = basis(new_matrix)
    return np.stack(
        [new_basis @ (projected / (values + alpha)[:, None]) + target_mean for alpha in alphas]
    )


def _ridge_leave_one_out_choice(train_matrix, targets, alphas):
    """For each target column, the penalty RidgeCV's efficient leave-one-out would choose.

    Leave-one-out residuals are r / (1 − h), with hat diagonal h = 1/n + Σ basis² / (λ + alpha)
    (the intercept is unpenalised); the penalty with the lowest mean squared leave-one-out
    error is chosen, the first of any ties, as in RidgeCV.
    """
    spectrum = _ridge_spectrum(train_matrix)
    basis = _ridge_basis(spectrum)(train_matrix)
    values = spectrum[1]
    n = len(train_matrix)
    centred = targets - targets.mean(axis=0)
    projected = basis.T @ centred
    errors = np.empty((len(alphas), targets.shape[1]))
    for index, alpha in enumerate(alphas):
        shrink = 1.0 / (values + alpha)
        fitted = basis @ (projected * shrink[:, None])
        hat = 1.0 / n + (basis**2) @ shrink
        errors[index] = np.mean(((centred - fitted) / (1.0 - hat)[:, None]) ** 2, axis=0)
    return np.argmin(errors, axis=0)


def _fast_ridge_nulls(blocks, permuted_outcomes, task, cv, model, groups):
    """Permutation nulls for ridge regression, computed for all permuted outcomes at once.

    Gives the same scores as refitting the full tuned pipeline for every permuted outcome (see
    _run_permutations), because for ridge regression without outcome-based feature selection,
    everything that is expensive depends only on the predictors: the folds (regression folds
    never look at the outcome), the preprocessing, and the eigendecomposition of each training
    matrix. Those are computed once per fold and shared; each permuted outcome then costs only
    matrix products. Returns None when the model is outside these conditions.
    """
    if not (
        model.estimator == "linear"
        and task == "regression"
        and not model.select_k
        and set(model.parameters) <= {"alpha"}
    ):
        return None
    scoring = model.tuning_metric or DEFAULT_TUNING_METRIC[task]
    if cv.tune:
        grid = _search_space(task, model)
        if set(grid) != {"model__alpha"} or scoring not in {"r2", "neg_mean_squared_error"}:
            return None
        alphas = np.asarray(grid["model__alpha"], dtype=float)
    else:
        alphas = np.asarray([float(model.parameters.get("alpha", Ridge().alpha))])
    outcomes = np.column_stack([np.asarray(y, dtype=float) for y in permuted_outcomes])
    n, count = outcomes.shape
    group_values = np.asarray(groups) if groups is not None else None
    splits = make_splits(outcomes[:, 0], cv, task=task, groups=groups)
    # Same order as _fit_evaluate's repeat table: by repeat, then by block.
    repeats = list(dict.fromkeys(split["repeat"] for split in splits))
    predictions = {
        (name, repeat): np.full((n, count), np.nan) for repeat in repeats for name in blocks
    }

    def prepared(X, seed, fit_rows, other_rows):
        prepare = Pipeline(_pipeline(X, task, model, seed).steps[:-1])
        fit_matrix = _dense(prepare.fit_transform(X.iloc[fit_rows]))
        return fit_matrix, _dense(prepare.transform(X.iloc[other_rows]))

    for split in splits:
        train, test, seed = split["train"], split["test"], split["seed"]
        for name, X in blocks.items():
            if not cv.tune:
                chosen = np.zeros(count, dtype=int)
            elif group_values is None:
                train_matrix, _ = prepared(X, seed, train, test)
                chosen = _ridge_leave_one_out_choice(train_matrix, outcomes[train], alphas)
            else:
                inner = replace(
                    cv,
                    folds=cv.inner_folds,
                    repeats=1,
                    tune=False,
                    seed=seed + 1000 + split["fold"],
                )
                inner_splits = make_splits(
                    outcomes[train, 0], inner, task=task, groups=group_values[train]
                )
                scores = np.zeros((len(alphas), count))
                for inner_split in inner_splits:
                    inner_train = train[inner_split["train"]]
                    inner_test = train[inner_split["test"]]
                    fit_matrix, test_matrix = prepared(X, seed, inner_train, inner_test)
                    path = _ridge_path_predictions(
                        fit_matrix, test_matrix, outcomes[inner_train], alphas
                    )
                    observed = outcomes[inner_test][None, :, :]
                    squared = np.sum((observed - path) ** 2, axis=1)
                    if scoring == "r2":
                        total = np.sum(
                            (outcomes[inner_test] - outcomes[inner_test].mean(axis=0)) ** 2, axis=0
                        )
                        scores += 1.0 - squared / total
                    else:
                        scores += -squared / len(inner_test)
                chosen = np.argmax(scores / len(inner_splits), axis=0)
            train_matrix, test_matrix = prepared(X, seed, train, test)
            # Only the penalties some permutation chose; then each permutation's own column.
            used, position = np.unique(chosen, return_inverse=True)
            path = _ridge_path_predictions(train_matrix, test_matrix, outcomes[train], alphas[used])
            predictions[(name, split["repeat"])][test] = path[position, :, np.arange(count)].T
    nulls = []
    for column in range(count):
        rows = [
            {
                "model": name,
                "repeat": repeat,
                **metric_values(task, outcomes[:, column], values[:, column], None),
            }
            for (name, repeat), values in predictions.items()
        ]
        nulls.append(pd.DataFrame(rows))
    return nulls


def _run_permutations(blocks, permuted_outcomes, task, cv, model, groups, *, fast=True):
    """Score every permuted outcome with the full (tuned) CV pipeline, in parallel.

    Ridge regression takes the shared-decomposition path in _fast_ridge_nulls, which gives the
    same scores at a small fraction of the cost. Otherwise each worker is limited to one BLAS
    thread so the processes do not oversubscribe cores. Results come back in input order, so
    they do not depend on scheduling.
    """
    nulls = _fast_ridge_nulls(blocks, permuted_outcomes, task, cv, model, groups) if fast else None
    if nulls is not None:
        return nulls
    if len(permuted_outcomes) < 4:
        return [_permutation_null(blocks, y, task, cv, model, groups) for y in permuted_outcomes]
    return Parallel(n_jobs=-1, inner_max_num_threads=1)(
        delayed(_permutation_null)(blocks, y, task, cv, model, groups) for y in permuted_outcomes
    )


def _incremental_permutation_unavailable(blocks, reference, comparison, task) -> str:
    """Why the incremental permutation test cannot run for this pair, or '' when it can."""
    if task != "regression":
        return (
            "The test of whether one predictor set adds to another permutes residuals, which "
            "needs a continuous outcome."
        )
    if not set(blocks[reference].columns) <= set(blocks[comparison].columns):
        return (
            f"{comparison} does not contain all of {reference}'s predictors, so whether it adds "
            "to them cannot be tested; the two sets' scores are compared descriptively."
        )
    return ""


def _incremental_permutation(
    blocks,
    y,
    reference,
    comparison,
    *,
    task,
    cv,
    model,
    groups,
    n_permutations,
    scheme,
    permutation_blocks,
    metric,
    observed_first_repeat,
):
    """Freedman–Lane permutation test of whether `comparison` predicts beyond `reference`.

    The reference predictors (nested in the comparison set) are fitted to all rows; their
    residuals are permuted under the declared scheme (whole groups for repeated measures) and
    added back to the fitted values. Under the null that the extra predictors add nothing, these
    outcomes keep the reference predictors' relationship with the outcome while breaking any
    further one. Both sets are rerun with the full cross-validation pipeline on every permuted
    outcome; the statistic is the first CV repeat's score difference, as for the chance test.
    """
    X = blocks[reference]
    reduced = _tuned_estimator(
        X, y, task, cv, model, cv.seed, groups, inner_seed=cv.seed + 2000
    ).fit(X, y)
    fitted = reduced.predict(X)
    residuals = y - fitted
    rng = np.random.default_rng(cv.seed + 20000)
    outcomes = [
        fitted
        + permute_outcome(
            residuals, rng, scheme=scheme, groups=groups, blocks=permutation_blocks, confirmed=True
        )
        for _ in range(n_permutations)
    ]
    pair = {reference: X, comparison: blocks[comparison]}
    nulls = _run_permutations(pair, outcomes, task, replace(cv, repeats=1), model, groups)
    lower_better = metric in LOWER_IS_BETTER

    def gain(reference_score, comparison_score):
        return (
            reference_score - comparison_score
            if lower_better
            else comparison_score - reference_score
        )

    null_gains = []
    for null in nulls:
        scores = null.groupby("model")[metric].mean()
        if not np.isfinite(scores).all():
            raise ValueError(
                "A permutation produced an undefined score; inference was withheld rather than "
                "discarding null runs."
            )
        null_gains.append(gain(float(scores[reference]), float(scores[comparison])))
    null_gains = np.asarray(null_gains)
    observed = gain(*observed_first_repeat)
    p_value = (1 + int((null_gains >= observed).sum())) / (1 + n_permutations)
    return (
        {
            "model": f"{comparison} vs {reference}",
            "reference": reference,
            "comparison": comparison,
            "metric": metric,
            "observed": observed,
            "p_value": p_value,
            "p_adjusted": p_value,
            "permutations": n_permutations,
            "statistic": "first CV repeat score difference",
            "scheme": f"freedman_lane_{scheme}",
            "family": "predeclared incremental comparisons",
            "hypothesis": f"{comparison} adds no out-of-sample prediction beyond {reference}",
            "hypothesis_family": "incremental_performance",
            "correction": "none",
        },
        null_gains,
    )


def _corpus_fitted_diagnostic(blocks, *, holdout):
    """Disclose predictors produced by a model fitted on all rows (e.g. topic assignments)."""
    columns = sorted({c for X in blocks.values() for c in X.attrs.get("corpus_fitted_columns", {})})
    if not columns:
        return None
    listed = ", ".join(columns[:6]) + (" …" if len(columns) > 6 else "")
    consequence = (
        "The protected test rows' text helped shape these variables, so the test set is not "
        "fully untouched; treat the test result as optimistic."
        if holdout
        else "Held-out rows' text helped shape these variables, so cross-validated scores may be "
        "slightly optimistic."
    )
    return Diagnostic(
        "corpus_fitted_predictors",
        f"Predictors {listed} come from a model fitted on every row's text (no outcome "
        f"information is used). {consequence}",
        "warning",
        tuple(columns),
    )


def bootstrap_prediction_intervals(
    predictions, y, *, task, metric, groups=None, iterations=500, confidence=0.95, seed=42
):
    """Paired percentile bootstrap conditional on repeated-OOF aggregate predictions.

    Resample whole groups when supplied. Models are NOT refit; these intervals
    exclude uncertainty from training and are never intervals over independent folds.
    """
    if not 20 <= iterations <= 5000 or not 0.5 < confidence < 1:
        raise ValueError("Use 20–5000 bootstrap draws and a confidence level in (0.5, 1).")
    y = np.asarray(y)
    if y.ndim != 1 or len(y) < 3 or pd.isna(y).any():
        raise ValueError(
            "Bootstrap outcomes must be a complete one-dimensional array of at least three observations."
        )
    if groups is not None and (len(groups) != len(y) or pd.isna(groups).any()):
        raise ValueError("Bootstrap group labels must be complete and align with the outcome.")
    for _, values in predictions.groupby(["model", "repeat"]):
        if sorted(values.row_position.tolist()) != list(range(len(y))):
            raise ValueError(
                "Each model/repeat must have exactly one held-out prediction for every outcome row."
            )
    n_classes = len(np.unique(y)) if task == "classification" else None
    aggregate = _aggregate_predictions(predictions, task, n_classes)
    if groups is None:
        units = [np.array([i]) for i in range(len(y))]
    else:
        codes, labels = pd.factorize(groups, sort=False)
        units = [np.flatnonzero(codes == code) for code in range(len(labels))]
    if len(units) < 3:
        raise ValueError("At least three resampling units are required for a bootstrap interval.")
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in aggregate}
    for _ in range(iterations):
        indices = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        for name, (predicted, probabilities) in aggregate.items():
            if task == "classification" and len(np.unique(y[indices])) < n_classes:
                samples[name].append(np.nan)
                continue
            samples[name].append(
                metric_values(
                    task,
                    y[indices],
                    predicted[indices],
                    probabilities[indices] if probabilities is not None else None,
                    n_classes=n_classes,
                ).get(metric, np.nan)
            )
    rows, difference_rows = [], []
    alpha = (1 - confidence) / 2
    for name, draws in samples.items():
        draws = np.asarray(draws)
        finite = draws[np.isfinite(draws)]
        lo, hi = np.quantile(finite, [alpha, 1 - alpha]) if len(finite) >= 20 else (np.nan, np.nan)
        predicted, probabilities = aggregate[name]
        rows.append(
            {
                "model": name,
                "metric": metric,
                "estimate": metric_values(task, y, predicted, probabilities, n_classes=n_classes)[
                    metric
                ],
                "lower": lo,
                "upper": hi,
                "confidence": confidence,
                "valid_draws": len(finite),
                "requested_draws": iterations,
                "unit": "group" if groups is not None else "observation",
                "method": "conditional_OOF_prediction_percentile_bootstrap",
            }
        )
    for left, right in combinations(samples, 2):
        differences = np.asarray(samples[right]) - np.asarray(samples[left])
        finite = differences[np.isfinite(differences)]
        lo, hi = np.quantile(finite, [alpha, 1 - alpha]) if len(finite) >= 20 else (np.nan, np.nan)
        difference_rows.append(
            {
                "reference": left,
                "comparison": right,
                "metric": metric,
                "difference": next(r["estimate"] for r in rows if r["model"] == right)
                - next(r["estimate"] for r in rows if r["model"] == left),
                "lower": lo,
                "upper": hi,
                "valid_draws": len(finite),
                "method": "paired_conditional_OOF_prediction_percentile_bootstrap",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(difference_rows)


def corrected_repeated_cv_comparison(
    fold_metrics: pd.DataFrame,
    *,
    reference: str,
    comparison: str,
    metric: str,
    cv: CVConfig,
    grouped: bool = False,
) -> dict:
    """Nadeau–Bengio/Bouckaert–Frank corrected repeated-CV comparison.

    Positive differences always favor ``comparison``.  This implementation is
    intentionally limited to ordinary or stratified repeated K-fold designs.
    """
    base = {
        "reference": reference,
        "comparison": comparison,
        "metric": metric,
        "method": "Nadeau-Bengio corrected resampled t test; Bouckaert-Frank repeated K-fold formulation",
        "supported": False,
        "hypothesis": "equal expected foldwise predictive performance",
    }
    if grouped or cv.scheme not in {"kfold", "stratified"}:
        return {
            **base,
            "reason": "Corrected repeated-CV inference is limited to ordinary or stratified K-fold designs.",
        }
    left = fold_metrics.loc[
        fold_metrics.model.eq(reference), ["repeat", "fold", "n_train", "n_test", metric]
    ]
    right = fold_metrics.loc[
        fold_metrics.model.eq(comparison), ["repeat", "fold", "n_train", "n_test", metric]
    ]
    paired = left.merge(
        right, on=["repeat", "fold"], suffixes=("_reference", "_comparison"), validate="one_to_one"
    )
    expected = cv.folds * cv.repeats
    if len(paired) != expected:
        return {
            **base,
            "reason": "Every configured repeat/fold must have one matched score for both models.",
        }
    values = paired[[f"{metric}_reference", f"{metric}_comparison"]].to_numpy(float)
    if not np.isfinite(values).all():
        return {**base, "reason": "At least one required fold metric is undefined."}
    ratios = paired["n_test_reference"].to_numpy(float) / paired["n_train_reference"].to_numpy(
        float
    )
    if not np.allclose(paired.n_train_reference, paired.n_train_comparison) or not np.allclose(
        paired.n_test_reference, paired.n_test_comparison
    ):
        return {**base, "reason": "The compared models do not have matched outer train/test sizes."}
    assumed = float(np.mean(ratios))
    if ratios.max() - ratios.min() > max(0.05, 0.25 * assumed):
        return {
            **base,
            "reason": "Outer train/test ratios are too unequal for the repeated K-fold correction.",
            "train_test_ratio_min": float(ratios.min()),
            "train_test_ratio_max": float(ratios.max()),
        }
    difference = values[:, 1] - values[:, 0]
    if metric in LOWER_IS_BETTER:
        difference *= -1
    count = len(difference)
    variance = float(np.var(difference, ddof=1))
    factor = 1 / count + assumed
    standard_error = float(np.sqrt(factor * variance))
    if not np.isfinite(standard_error) or standard_error <= 0:
        return {
            **base,
            "reason": "The matched fold differences have no estimable variance.",
            "mean_difference": float(np.mean(difference)),
            "fold_observations": count,
        }
    mean = float(np.mean(difference))
    degrees = count - 1
    statistic = mean / standard_error
    p_value = float(2 * student_t.sf(abs(statistic), degrees))
    critical = float(student_t.ppf(0.975, degrees))
    return {
        **base,
        "supported": True,
        "mean_difference": mean,
        "difference_direction": f"positive favors {comparison}",
        "standard_error_corrected": standard_error,
        "correction_factor": factor,
        "train_test_ratio": assumed,
        "train_test_ratio_min": float(ratios.min()),
        "train_test_ratio_max": float(ratios.max()),
        "fold_observations": count,
        "folds": cv.folds,
        "repeats": cv.repeats,
        "degrees_freedom": degrees,
        "t_statistic": statistic,
        "p_value": p_value,
        "lower": mean - critical * standard_error,
        "upper": mean + critical * standard_error,
        "confidence": 0.95,
        "interval_scope": "corrected mean foldwise difference",
    }


def evaluate_prediction(
    blocks: dict[str, pd.DataFrame],
    outcome: pd.Series,
    *,
    task="auto",
    cv: CVConfig | None = None,
    model: ModelConfig | None = None,
    groups=None,
    blocks_for_permutation=None,
    n_permutations=0,
    permutation_scheme=None,
    exchangeability_confirmed=False,
    primary_metric=None,
    bootstrap_iterations=0,
    confidence=0.95,
    correction="holm",
    correction_family="current predictor sets",
    positive_class=None,
    primary_comparison=None,
) -> AnalysisResult:
    """Evaluate all named predictor sets and baselines on identical outer splits.

    Tuning is rerun inside each outer training fold, including permutation runs.
    Missing outcomes are removed before splitting; predictor imputation is fitted
    within each training partition. No final full-data fitted model is implied.
    """
    started = time.perf_counter()
    cv, model = cv or CVConfig(), model or ModelConfig()
    if (
        not blocks
        or len(blocks) > 12
        or any(not str(n).strip() or str(n).startswith("Dummy:") for n in blocks)
    ):
        raise ValueError(
            "Define 1–12 distinctly named predictor sets; 'Dummy:' is reserved for baselines."
        )
    if not outcome.index.is_unique or any(
        not X.index.equals(outcome.index) for X in blocks.values()
    ):
        raise ValueError(
            "Every predictor set must exactly match the outcome's unique row identities and order."
        )
    observed = outcome.notna()
    if pd.api.types.is_numeric_dtype(outcome):
        observed &= np.isfinite(outcome.astype(float))
    raw_y = outcome.loc[observed]
    detected, detection_note = detect_task(raw_y)
    task = detected if task == "auto" else task
    if task not in {"regression", "classification"}:
        raise ValueError("Task must be auto, regression, or classification.")
    if task == "regression":
        if not pd.api.types.is_numeric_dtype(raw_y):
            raise ValueError("Regression requires a numeric outcome.")
        y = raw_y.to_numpy(dtype=float)
        classes = []
    else:
        labels = raw_y.map(str)
        if labels.nunique() != raw_y.nunique():
            raise ValueError(
                "Distinct outcome values have the same string representation; recode class labels explicitly."
            )
        classes = sorted(labels.unique())
        if positive_class is not None:
            if len(classes) != 2 or str(positive_class) not in classes:
                raise ValueError(
                    "Positive class must identify one of the two binary outcome classes."
                )
            classes = [c for c in classes if c != str(positive_class)] + [str(positive_class)]
        y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
    aligned_blocks = {str(name): _clean_X(X.loc[observed]) for name, X in blocks.items()}

    def align_labels(labels, name):
        if labels is None:
            return None
        if isinstance(labels, pd.Series):
            if not labels.index.equals(outcome.index):
                raise ValueError(f"{name} must exactly match outcome row identities.")
            labels = labels.loc[observed].to_numpy()
        else:
            labels = np.asarray(labels)
            if len(labels) != len(outcome):
                raise ValueError(f"{name} must be aligned with the full outcome.")
            labels = labels[observed.to_numpy()]
        if pd.isna(labels).any():
            raise ValueError(f"{name} contains missing labels among observations with an outcome.")
        return labels

    groups = align_labels(groups, "Groups")
    permutation_blocks = align_labels(blocks_for_permutation, "Permutation blocks")
    primary_metric = primary_metric or ("r2" if task == "regression" else "balanced_accuracy")
    metric_probe = metric_values(
        task, y, y, np.eye(len(classes))[y] if classes else None, n_classes=len(classes) or None
    )
    if primary_metric not in metric_probe:
        raise ValueError("The selected primary metric is not defined for this task.")
    if n_permutations < 0 or n_permutations > 10000:
        raise ValueError("Permutation count must be between zero and 10000.")
    if n_permutations:
        permute_outcome(
            y,
            np.random.default_rng(cv.seed),
            scheme=permutation_scheme,
            groups=groups,
            blocks=permutation_blocks,
            confirmed=exchangeability_confirmed,
        )
    diagnostics = [
        Diagnostic("task_detection", detection_note),
        Diagnostic(
            "fold_preprocessing",
            "Imputation, category encoding, scaling, selection, PCA, and tuning "
            "are fitted within each training partition. All predictor sets and dummy baselines share outer splits.",
        ),
        Diagnostic(
            "cv_dependence",
            "CV folds and repeats share training observations. Fold standard errors "
            "are not treated as independent-sample confidence intervals.",
        ),
    ]
    if not observed.all():
        diagnostics.append(
            Diagnostic(
                "missing_outcome",
                f"Excluded {int((~observed).sum())} missing/nonfinite outcomes before validation.",
                "warning",
            )
        )
    if groups is not None and cv.scheme not in {"group", "stratified_group"}:
        diagnostics.append(
            Diagnostic(
                "ungrouped_validation",
                "Group labels were supplied but validation does not keep groups together. "
                "This estimates a different generalization setting and can leak participant information.",
                "warning",
            )
        )
    corpus_note = _corpus_fitted_diagnostic(aligned_blocks, holdout=False)
    if corpus_note is not None:
        diagnostics.append(corpus_note)
    if any(X.attrs.get("factor_blocks") for X in aligned_blocks.values()):
        diagnostics.append(
            Diagnostic(
                "fold_factor_identity",
                "Factor models are refit using each training partition. "
                "Factor signs and ordering may change across fits; selecting a single factor index does not "
                "establish correspondence to a named full-sample factor. All selected scoring settings are recorded.",
                "warning",
            )
        )
    if task == "classification":
        diagnostics.append(
            Diagnostic(
                "classification_conventions",
                "Macro metrics weight classes equally; weighted F1 uses observed class frequencies. "
                "Undefined discrimination metrics remain missing. Average precision is a stepwise PR-area summary. "
                "Brier uses the binary [0,1] convention or the multiclass summed [0,2] convention. "
                "Calibration ECE uses ten equal-width bins.",
            )
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predictions, repeats, folds, tuning, features, splits = _fit_evaluate(
            aligned_blocks, y, task, cv, model, groups
        )
    for message in dict.fromkeys(str(w.message) for w in caught):
        diagnostics.append(Diagnostic("estimator_warning", message, "warning"))
    if cv.tune:
        diagnostics.extend(_grid_edge_diagnostics(tuning, _search_space(task, model)))
    summary = (
        repeats.groupby("model", sort=False)
        .mean(numeric_only=True)
        .drop(columns="repeat")
        .reset_index()
    )
    if not np.isfinite(repeats.loc[repeats.model.isin(aligned_blocks), primary_metric]).all():
        raise ValueError(
            "The primary metric is undefined in at least one validation repetition. Select a metric the estimator supports; "
            "undefined repetitions are not silently discarded."
        )
    tables = {
        "metrics": summary,
        "repeat_metrics": repeats,
        "fold_metrics": folds,
        "predictions": predictions,
        "tuning": tuning,
        "feature_selection": features,
    }
    tables["metric_valid_repeats"] = (
        repeats.drop(columns="repeat").groupby("model", sort=False).count()
    )
    if task == "classification":
        tables["class_distribution"] = pd.DataFrame(
            {
                "class": classes,
                "n": [int((y == i).sum()) for i in range(len(classes))],
                "proportion": [float((y == i).mean()) for i in range(len(classes))],
            }
        )
    pair_rows = []
    for reference, comparison in combinations(summary.model, 2):
        left = repeats.loc[repeats.model == reference].set_index("repeat")[primary_metric]
        right = repeats.loc[repeats.model == comparison].set_index("repeat")[primary_metric]
        differences = right - left
        pair_rows.append(
            {
                "reference": reference,
                "comparison": comparison,
                "metric": primary_metric,
                "mean_difference": differences.mean(),
                "repeat_min": differences.min(),
                "repeat_max": differences.max(),
                "repeats": len(differences),
                "direction": "negative favors comparison"
                if primary_metric in LOWER_IS_BETTER
                else "positive favors comparison",
            }
        )
    tables["paired_comparisons"] = pd.DataFrame(pair_rows)
    inference_parts = []
    if primary_comparison is not None:
        reference, comparison = primary_comparison
        if (
            reference not in aligned_blocks
            or comparison not in aligned_blocks
            or reference == comparison
        ):
            raise ValueError(
                "The primary comparison must name two distinct configured predictor sets."
            )
        corrected = corrected_repeated_cv_comparison(
            folds,
            reference=reference,
            comparison=comparison,
            metric=primary_metric,
            cv=cv,
            grouped=groups is not None,
        )
        tables["corrected_cv_comparisons"] = pd.DataFrame([corrected])
        if corrected["supported"]:
            inference_parts.append(
                pd.DataFrame(
                    [
                        {
                            **corrected,
                            "model": f"{comparison} vs {reference}",
                            "scheme": "corrected_repeated_kfold",
                            "family": "predeclared incremental comparisons",
                            "hypothesis_family": "incremental_performance",
                        }
                    ]
                )
            )
        else:
            diagnostics.append(
                Diagnostic("corrected_cv_unsupported", corrected["reason"], "warning")
            )
    if bootstrap_iterations:
        tables["conditional_intervals"], tables["paired_conditional_intervals"] = (
            bootstrap_prediction_intervals(
                predictions,
                y,
                task=task,
                metric=primary_metric,
                groups=groups,
                iterations=bootstrap_iterations,
                confidence=confidence,
                seed=cv.seed + 5000,
            )
        )
        diagnostics.append(
            Diagnostic(
                "bootstrap_scope",
                "Percentile intervals resample observations or supplied whole groups from aggregated "
                "out-of-fold predictions. Models are not refit. These are conditional intervals; they exclude training-set "
                "and model-selection uncertainty and may be optimistic.",
                "warning",
            )
        )
    if n_permutations:
        # The test statistic is the score from the first CV repeat, computed identically for
        # the observed and the permuted outcomes (same splits and seeds; stratification follows
        # the permuted labels; tuning is rerun inside every permutation). Using one repeat keeps
        # the cost at one CV run per permutation; the reported estimate still averages all repeats.
        statistic_cv = replace(cv, repeats=1)
        rng = np.random.default_rng(cv.seed + 10000)
        permuted_outcomes = [
            permute_outcome(
                y,
                rng,
                scheme=permutation_scheme,
                groups=groups,
                blocks=permutation_blocks,
                confirmed=True,
            )
            for _ in range(n_permutations)
        ]
        null_runs = _run_permutations(
            aligned_blocks, permuted_outcomes, task, statistic_cv, model, groups
        )
        permutation_rows = []
        for iteration, perm_repeats in enumerate(null_runs):
            if not np.isfinite(perm_repeats[primary_metric]).all():
                raise ValueError(
                    "A permutation repetition produced an undefined primary metric. Inference was withheld; "
                    "no null repetitions were discarded."
                )
            for name, group in perm_repeats.groupby("model"):
                permutation_rows.append(
                    {"permutation": iteration, "model": name, "score": group[primary_metric].mean()}
                )
        permutation_table = pd.DataFrame(permutation_rows)
        first_repeat = repeats.loc[repeats["repeat"] == 0].set_index("model")[primary_metric]
        infer_rows = []
        for name in aligned_blocks:
            null = permutation_table.loc[permutation_table.model == name, "score"].to_numpy()
            score = float(first_repeat.loc[name])
            if not np.isfinite(null).all():
                raise ValueError(
                    "A permutation produced an undefined score; inference was withheld rather than discarding null runs."
                )
            exceed = null <= score if primary_metric in LOWER_IS_BETTER else null >= score
            infer_rows.append(
                {
                    "model": name,
                    "metric": primary_metric,
                    "observed": score,
                    "p_value": (1 + exceed.sum()) / (1 + n_permutations),
                    "permutations": n_permutations,
                    "statistic": "first CV repeat score",
                    "scheme": permutation_scheme,
                    "family": correction_family,
                }
            )
        inference = pd.DataFrame(infer_rows)
        if correction not in {None, "none", "bonferroni", "holm", "fdr_bh"}:
            raise ValueError(
                "Correction must be none, Bonferroni, Holm, or Benjamini-Hochberg FDR."
            )
        inference["p_adjusted"] = (
            inference.p_value
            if correction in {None, "none"}
            else multipletests(inference.p_value, method=correction)[1]
        )
        inference["correction"] = correction or "none"
        inference["hypothesis"] = (
            "no out-of-sample predictive association under the declared label-exchangeability null"
        )
        inference["hypothesis_family"] = "overall_prediction"
        inference_parts.append(inference)
        tables["permutation_scores"] = permutation_table
        diagnostics.append(
            Diagnostic("exchangeability", PERMUTATION_ASSUMPTIONS[permutation_scheme])
        )
    if (
        primary_comparison is not None
        and n_permutations
        and not tables["corrected_cv_comparisons"]["supported"].iloc[0]
    ):
        reference, comparison = primary_comparison
        reason = _incremental_permutation_unavailable(aligned_blocks, reference, comparison, task)
        if reason:
            diagnostics.append(Diagnostic("incremental_test_unavailable", reason, "warning"))
        else:
            first = repeats.loc[repeats["repeat"] == 0].set_index("model")[primary_metric]
            row, null_gains = _incremental_permutation(
                aligned_blocks,
                y,
                reference,
                comparison,
                task=task,
                cv=cv,
                model=model,
                groups=groups,
                n_permutations=n_permutations,
                scheme=permutation_scheme,
                permutation_blocks=permutation_blocks,
                metric=primary_metric,
                observed_first_repeat=(float(first.loc[reference]), float(first.loc[comparison])),
            )
            inference_parts.append(pd.DataFrame([row]))
            tables["incremental_permutation_scores"] = pd.DataFrame(
                {"permutation": np.arange(len(null_gains)), "gain": null_gains}
            )
            diagnostics.append(
                Diagnostic(
                    "incremental_permutation",
                    f"Whether {comparison} adds to {reference} was tested by permuting the "
                    f"residuals of {reference} (Freedman and Lane, 1983) under the declared "
                    "exchangeability scheme and rerunning both predictor sets on every permuted "
                    "outcome.",
                )
            )
    if inference_parts:
        tables["inference"] = pd.concat(inference_parts, ignore_index=True, sort=False)
    aggregate = _aggregate_predictions(predictions, task, len(classes))
    for name, (predicted, probabilities) in aggregate.items():
        if task == "classification":
            tables[f"confusion::{name}"] = pd.DataFrame(
                confusion_matrix(y, predicted, labels=np.arange(len(classes))),
                index=classes,
                columns=classes,
            )
            if probabilities is not None:
                tables[f"calibration::{name}"] = calibration_table(y, probabilities)
                if len(classes) == 2:
                    tables[f"thresholds::{name}"] = threshold_table(y, probabilities)
    settings = {
        "task": task,
        "cv": cv.to_dict(),
        "model": asdict(model),
        "primary_metric": primary_metric,
        "positive_class": classes[1] if len(classes) == 2 else None,
        "classes": classes,
        "n_permutations": n_permutations,
        "permutation_scheme": permutation_scheme,
        "exchangeability_confirmed": exchangeability_confirmed,
        "bootstrap_iterations": bootstrap_iterations,
        "confidence": confidence,
        "correction": correction,
        "correction_family": correction_family,
        "primary_comparison": list(primary_comparison) if primary_comparison else None,
    }
    settings["resolved_search_space"] = _search_space(task, model) if cv.tune else {}
    settings["resolved_tuning_metric"] = (
        (model.tuning_metric or DEFAULT_TUNING_METRIC[task]) if cv.tune else None
    )
    split_records = [
        {**s, "train": raw_y.index[s["train"]].tolist(), "test": raw_y.index[s["test"]].tolist()}
        for s in splits
    ]
    return AnalysisResult(
        "prediction",
        settings=settings,
        results={
            "n_observations": len(y),
            "n_excluded": int((~observed).sum()),
            "classes": classes,
            "row_ids": raw_y.index.tolist(),
            "elapsed_seconds": time.perf_counter() - started,
        },
        diagnostics=diagnostics,
        provenance={
            "software_versions": software_versions(),
            "splits": split_records,
            "predictor_hashes": {name: dataframe_hash(X) for name, X in aligned_blocks.items()},
            "outcome_hash": dataframe_hash(outcome.to_frame()),
            "seed": cv.seed,
            "aggregation": "Metrics pooled across held-out observations within each repeat, then averaged across repeats.",
        },
        tables=tables,
    )


def evaluate_prediction_holdout(
    blocks: dict[str, pd.DataFrame],
    outcome: pd.Series,
    *,
    task="auto",
    cv: CVConfig | None = None,
    model: ModelConfig | None = None,
    groups=None,
    test_fraction=0.2,
    explicit_test=None,
    primary_metric=None,
    n_permutations=0,
    exchangeability_confirmed=False,
    interval_iterations=0,
    confidence=0.95,
    test_reused=False,
    positive_class=None,
    primary_comparison=None,
) -> AnalysisResult:
    """Develop exclusively on one partition, then evaluate a frozen model once.

    Permutations shuffle test labels against frozen predictions. Intervals, when
    requested, resample IID test cases with the fitted model held fixed.
    """
    started = time.perf_counter()
    cv, model = cv or CVConfig(), model or ModelConfig()
    if not blocks or any(not X.index.equals(outcome.index) for X in blocks.values()):
        raise ValueError("Every predictor set must exactly match the outcome identities and order.")
    observed = outcome.notna()
    if pd.api.types.is_numeric_dtype(outcome):
        observed &= np.isfinite(outcome.astype(float))
    raw = outcome.loc[observed]
    detected, detection_note = detect_task(raw)
    task = detected if task == "auto" else task
    if task == "regression":
        if not pd.api.types.is_numeric_dtype(raw):
            raise ValueError("Regression requires a numeric outcome.")
        y = raw.to_numpy(float)
        classes = []
    elif task == "classification":
        labels = raw.map(str)
        classes = sorted(labels.unique())
        if positive_class is not None:
            if len(classes) != 2 or str(positive_class) not in classes:
                raise ValueError("Positive class must identify one binary class.")
            classes = [value for value in classes if value != str(positive_class)] + [
                str(positive_class)
            ]
        y = labels.map({value: index for index, value in enumerate(classes)}).to_numpy(int)
    else:
        raise ValueError("Task must be auto, regression, or classification.")
    aligned = {str(name): _clean_X(X.loc[observed]) for name, X in blocks.items()}

    def aligned_values(values, label):
        if values is None:
            return None
        if isinstance(values, pd.Series):
            if not values.index.equals(outcome.index):
                raise ValueError(f"{label} must match outcome identities.")
            result = values.loc[observed].to_numpy()
        else:
            values = np.asarray(values)
            if len(values) != len(outcome):
                raise ValueError(f"{label} must align with the full outcome.")
            result = values[observed.to_numpy()]
        if pd.isna(result).any():
            raise ValueError(f"{label} contains missing values in the eligible cohort.")
        return result

    groups = aligned_values(groups, "Groups")
    explicit_test = (
        aligned_values(explicit_test, "Explicit test membership")
        if explicit_test is not None
        else None
    )
    primary_metric = primary_metric or ("mae" if task == "regression" else "accuracy")
    probe = metric_values(
        task, y, y, np.eye(len(classes))[y] if classes else None, n_classes=len(classes) or None
    )
    if primary_metric not in probe:
        raise ValueError("The primary metric is unavailable for this task.")
    train, test = make_development_test_split(
        y,
        task=task,
        test_fraction=test_fraction,
        seed=cv.seed,
        groups=groups,
        explicit_test=explicit_test,
    )
    development_blocks = {name: X.iloc[train] for name, X in aligned.items()}
    development_outcome = raw.iloc[train]
    development_groups = groups[train] if groups is not None else None
    development = evaluate_prediction(
        development_blocks,
        development_outcome,
        task=task,
        cv=replace(cv, repeats=max(1, cv.repeats)),
        model=model,
        groups=development_groups,
        primary_metric=primary_metric,
        positive_class=positive_class,
    )
    names = list(aligned) + (
        ["Dummy: mean", "Dummy: median"]
        if task == "regression"
        else ["Dummy: majority", "Dummy: stratified"]
    )
    prediction_rows, metric_rows, tuning_rows = [], [], []
    frozen = {}
    for name in names:
        X = aligned[name] if name in aligned else next(iter(aligned.values()))
        if name.startswith("Dummy:"):
            strategy = name.split(": ")[1]
            fitted = (
                DummyRegressor(strategy=strategy)
                if task == "regression"
                else DummyClassifier(
                    strategy="most_frequent" if strategy == "majority" else "stratified",
                    random_state=cv.seed,
                )
            )
        else:
            fitted = _tuned_estimator(
                X, y[train], task, cv, model, cv.seed, development_groups, inner_seed=cv.seed + 1000
            )
        fitted.fit(X.iloc[train], y[train])
        prediction = fitted.predict(X.iloc[test])
        probabilities = (
            fitted.predict_proba(X.iloc[test]) if hasattr(fitted, "predict_proba") else None
        )
        metrics = metric_values(
            task, y[test], prediction, probabilities, n_classes=len(classes) or None
        )
        metric_rows.append({"model": name, **metrics})
        record = _tuning_record(fitted)
        if record is not None:
            tuning_rows.append({"model": name, **record, "inner_folds": cv.inner_folds})
        frozen[name] = (prediction, probabilities)
        for offset, position in enumerate(test):
            row = {
                "model": name,
                "repeat": 0,
                "fold": 0,
                "split": "independent_test",
                "row_position": int(position),
                "row_id": raw.index[position],
                "observed": y[position],
                "prediction": prediction[offset],
            }
            if probabilities is not None:
                row.update(
                    {
                        f"probability_{label}": probabilities[offset, label]
                        for label in range(len(classes))
                    }
                )
            prediction_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    selected_scores = metrics.loc[metrics.model.isin(aligned), primary_metric].to_numpy(float)
    if n_permutations and not np.isfinite(selected_scores).all():
        raise ValueError(
            "The selected primary metric is undefined on the protected test set; permutation inference was withheld."
        )
    tables = {
        "metrics": metrics,
        "test_metrics": metrics.copy(),
        "predictions": predictions,
        "development_metrics": development.tables["metrics"],
        "development_repeat_metrics": development.tables["repeat_metrics"],
        "development_fold_metrics": development.tables["fold_metrics"],
        "tuning": pd.DataFrame(tuning_rows),
        "split_summary": pd.DataFrame(
            [
                {"split": "development", "n": len(train)},
                {"split": "independent_test", "n": len(test)},
            ]
        ),
    }
    pair_rows = []
    for reference, comparison in combinations(metrics.model, 2):
        left = predictions.loc[predictions.model == reference].set_index("row_position")
        right = predictions.loc[predictions.model == comparison].set_index("row_position")
        if task == "regression":
            delta = np.abs(right.observed - right.prediction) - np.abs(
                left.observed - left.prediction
            )
            pair_rows.append(
                {
                    "reference": reference,
                    "comparison": comparison,
                    "metric": "absolute_error",
                    "mean_difference": delta.mean(),
                    "n_paired": len(delta),
                    "inference": "descriptive_only",
                }
            )
    tables["paired_comparisons"] = pd.DataFrame(pair_rows)
    diagnostics = [
        Diagnostic("task_detection", detection_note),
        _corpus_fitted_diagnostic(aligned, holdout=True)
        or Diagnostic(
            "protected_test",
            "Preprocessing, tuning, estimator fitting, and any selection use development observations only. The frozen model is evaluated once on the protected test partition.",
            "success",
        ),
        Diagnostic(
            "internal_holdout",
            "This is a dataset-internal holdout, not external transportability evidence.",
            "warning",
        ),
    ]
    if cv.tune:
        diagnostics.extend(_grid_edge_diagnostics(tables["tuning"], _search_space(task, model)))
    if test_reused:
        diagnostics.append(
            Diagnostic(
                "test_reuse",
                "This protected test identity was evaluated previously in this project. Interpret this run as exploratory reuse, not renewed untouched confirmation.",
                "warning",
            )
        )
    inference_parts = []
    # Grouped test sets shuffle whole groups: each test participant's outcomes move as a block
    # to another test participant with the same number of rows.
    test_scheme = (
        "fixed_prediction_test_group_block_shuffle"
        if groups is not None
        else "fixed_prediction_test_label_shuffle"
    )
    if n_permutations:
        if not exchangeability_confirmed:
            raise ValueError(
                "Confirm test-label exchangeability before independent-test permutation."
            )
        rng = np.random.default_rng(cv.seed + 10000)
        test_groups = groups[test] if groups is not None else None
        rows, infer = [], []
        for name in aligned:
            prediction, probabilities = frozen[name]
            observed_score = float(metrics.loc[metrics.model == name, primary_metric].iloc[0])
            null = []
            for iteration in range(n_permutations):
                permuted = (
                    permute_outcome(
                        y[test], rng, scheme="group_level", groups=test_groups, confirmed=True
                    )
                    if test_groups is not None
                    else y[test][rng.permutation(len(test))]
                )
                score = metric_values(
                    task, permuted, prediction, probabilities, n_classes=len(classes) or None
                )[primary_metric]
                if not np.isfinite(score):
                    raise ValueError(
                        "A fixed-test permutation score was undefined; inference was withheld."
                    )
                null.append(score)
                rows.append({"permutation": iteration, "model": name, "score": score})
            null = np.asarray(null)
            exceed = (
                null <= observed_score
                if primary_metric in LOWER_IS_BETTER
                else null >= observed_score
            )
            infer.append(
                {
                    "model": name,
                    "metric": primary_metric,
                    "observed": observed_score,
                    "p_value": (1 + int(exceed.sum())) / (n_permutations + 1),
                    "permutations": n_permutations,
                    "scheme": test_scheme,
                    "tail": "lower" if primary_metric in LOWER_IS_BETTER else "upper",
                }
            )
        overall = pd.DataFrame(infer)
        overall["hypothesis"] = (
            "no predictive association for the frozen model under exchangeable test outcomes"
        )
        overall["hypothesis_family"] = "overall_prediction"
        inference_parts.append(overall)
        tables["permutation_scores"] = pd.DataFrame(rows)
    if interval_iterations:
        if groups is not None:
            raise ValueError(
                "Independent-test intervals are disabled for grouped/repeated observations."
            )
        if not 20 <= interval_iterations <= 5000 or not 0.5 < confidence < 1:
            raise ValueError("Use 20–5000 interval draws and confidence in (0.5,1).")
        interval_rows = []
        paired_interval_rows = []
        rng = np.random.default_rng(cv.seed + 5000)
        alpha = 1 - confidence
        samples = [rng.integers(0, len(test), len(test)) for _ in range(interval_iterations)]
        supported_metrics = (
            {"r2", "mse", "rmse", "mae", "pearson", "spearman"}
            if task == "regression"
            else {"accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"}
        )
        for name in aligned:
            prediction, probabilities = frozen[name]
            estimate = float(metrics.loc[metrics.model == name, primary_metric].iloc[0])
            if not np.isfinite(estimate):
                interval_rows.append(
                    {
                        "model": name,
                        "metric": primary_metric,
                        "estimate": estimate,
                        "supported": False,
                        "reason": "The selected metric is undefined on the protected test observations.",
                    }
                )
                continue
            if primary_metric not in supported_metrics:
                interval_rows.append(
                    {
                        "model": name,
                        "metric": primary_metric,
                        "estimate": estimate,
                        "supported": False,
                        "reason": "No validated independent-test interval is exposed for this metric/design.",
                    }
                )
                continue
            draws = []
            for sample in samples:
                if task == "classification" and len(np.unique(y[test][sample])) < len(classes):
                    draws.append(np.nan)
                    continue
                draws.append(
                    metric_values(
                        task,
                        y[test][sample],
                        prediction[sample],
                        probabilities[sample] if probabilities is not None else None,
                        n_classes=len(classes) or None,
                    ).get(primary_metric, np.nan)
                )
            finite = np.asarray(draws, float)
            finite = finite[np.isfinite(finite)]
            minimum_valid = max(20, int(np.ceil(0.8 * interval_iterations)))
            if len(finite) < minimum_valid:
                interval_rows.append(
                    {
                        "model": name,
                        "metric": primary_metric,
                        "estimate": estimate,
                        "supported": False,
                        "valid_draws": len(finite),
                        "requested_draws": interval_iterations,
                        "reason": "Too many bootstrap samples produced an undefined metric.",
                    }
                )
                continue
            lower, upper = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
            interval_rows.append(
                {
                    "model": name,
                    "metric": primary_metric,
                    "estimate": estimate,
                    "lower": float(lower),
                    "upper": float(upper),
                    "confidence": confidence,
                    "iterations": interval_iterations,
                    "valid_draws": len(finite),
                    "method": "paired IID test-observation percentile bootstrap; frozen model",
                    "unit": "IID test observation",
                    "supported": True,
                }
            )
        tables["conditional_intervals"] = pd.DataFrame(interval_rows)
        if primary_comparison is not None:
            reference, comparison = primary_comparison
            if reference not in aligned or comparison not in aligned or reference == comparison:
                raise ValueError(
                    "The primary comparison must name two distinct configured predictor sets."
                )
            ref_prediction, ref_probabilities = frozen[reference]
            cmp_prediction, cmp_probabilities = frozen[comparison]
            ref_estimate = float(metrics.loc[metrics.model.eq(reference), primary_metric].iloc[0])
            cmp_estimate = float(metrics.loc[metrics.model.eq(comparison), primary_metric].iloc[0])
            observed_difference = (
                ref_estimate - cmp_estimate
                if primary_metric in LOWER_IS_BETTER
                else cmp_estimate - ref_estimate
            )
            draws = []
            for sample in samples:
                if task == "classification" and len(np.unique(y[test][sample])) < len(classes):
                    draws.append(np.nan)
                    continue
                ref_score = metric_values(
                    task,
                    y[test][sample],
                    ref_prediction[sample],
                    ref_probabilities[sample] if ref_probabilities is not None else None,
                    n_classes=len(classes) or None,
                ).get(primary_metric, np.nan)
                cmp_score = metric_values(
                    task,
                    y[test][sample],
                    cmp_prediction[sample],
                    cmp_probabilities[sample] if cmp_probabilities is not None else None,
                    n_classes=len(classes) or None,
                ).get(primary_metric, np.nan)
                draws.append(
                    ref_score - cmp_score
                    if primary_metric in LOWER_IS_BETTER
                    else cmp_score - ref_score
                )
            finite = np.asarray(draws, float)
            finite = finite[np.isfinite(finite)]
            minimum_valid = max(20, int(np.ceil(0.8 * interval_iterations)))
            record = {
                "reference": reference,
                "comparison": comparison,
                "metric": primary_metric,
                "difference": observed_difference,
                "difference_direction": f"positive favors {comparison}",
                "confidence": confidence,
                "requested_draws": interval_iterations,
                "valid_draws": len(finite),
                "method": "paired IID test-observation percentile bootstrap; frozen models",
                "unit": "IID test observation",
                "supported": len(finite) >= minimum_valid,
            }
            if not np.isfinite(observed_difference):
                record["supported"] = False
                record["reason"] = (
                    "The observed paired metric difference is undefined on the protected test observations."
                )
            elif record["supported"]:
                record["lower"], record["upper"] = [
                    float(value) for value in np.quantile(finite, [alpha / 2, 1 - alpha / 2])
                ]
            else:
                record["reason"] = (
                    "Too many paired bootstrap samples produced an undefined comparison."
                )
            paired_interval_rows.append(record)
            tables["paired_conditional_intervals"] = pd.DataFrame(paired_interval_rows)
        diagnostics.append(
            Diagnostic(
                "test_bootstrap_scope",
                "Percentile intervals resample paired independent test observations with fitted models held fixed. They are conditional on the completed development and model-selection procedure.",
                "warning",
            )
        )
    if primary_comparison is not None:
        reference, comparison = primary_comparison
        if reference not in aligned or comparison not in aligned or reference == comparison:
            raise ValueError(
                "The primary comparison must name two distinct configured predictor sets."
            )
        reference_prediction = frozen[reference][0]
        comparison_prediction = frozen[comparison][0]
        if groups is not None:
            diagnostics.append(
                Diagnostic(
                    "paired_test_unsupported",
                    "Observation-level paired incremental tests are unavailable for grouped/repeated test observations.",
                    "warning",
                )
            )
        elif task == "regression":
            reference_loss = np.square(y[test] - reference_prediction)
            comparison_loss = np.square(y[test] - comparison_prediction)
            improvement = reference_loss - comparison_loss
            if (
                len(improvement) < 3
                or not np.isfinite(improvement).all()
                or np.std(improvement, ddof=1) <= 0
            ):
                diagnostics.append(
                    Diagnostic(
                        "paired_test_unsupported",
                        "The paired squared-loss differences do not have enough finite variation for an ordinary paired loss test.",
                        "warning",
                    )
                )
            else:
                test_result = ttest_1samp(improvement, 0, nan_policy="raise")
                inference_parts.append(
                    pd.DataFrame(
                        [
                            {
                                "model": f"{comparison} vs {reference}",
                                "reference": reference,
                                "comparison": comparison,
                                "metric": "mse",
                                "observed": float(np.mean(improvement)),
                                "p_value": float(test_result.pvalue),
                                "statistic": float(test_result.statistic),
                                "n_paired": len(improvement),
                                "scheme": "paired_test_observation_squared_loss_t_test",
                                "hypothesis": "equal expected squared prediction loss for the two frozen models",
                                "hypothesis_family": "incremental_performance",
                                "difference_direction": f"positive favors {comparison}",
                            }
                        ]
                    )
                )
        else:
            ref_correct = reference_prediction == y[test]
            cmp_correct = comparison_prediction == y[test]
            ref_only = int(np.sum(ref_correct & ~cmp_correct))
            cmp_only = int(np.sum(~ref_correct & cmp_correct))
            discordant = ref_only + cmp_only
            p_value = (
                float(
                    binomtest(
                        min(ref_only, cmp_only), discordant, 0.5, alternative="two-sided"
                    ).pvalue
                )
                if discordant
                else 1.0
            )
            inference_parts.append(
                pd.DataFrame(
                    [
                        {
                            "model": f"{comparison} vs {reference}",
                            "reference": reference,
                            "comparison": comparison,
                            "metric": "accuracy",
                            "observed": (cmp_correct.mean() - ref_correct.mean()),
                            "p_value": p_value,
                            "reference_only_correct": ref_only,
                            "comparison_only_correct": cmp_only,
                            "n_discordant": discordant,
                            "n_paired": len(test),
                            "scheme": "exact_mcnemar",
                            "hypothesis": "equal marginal accuracy for the two frozen classifiers",
                            "hypothesis_family": "incremental_performance",
                            "difference_direction": f"positive favors {comparison}",
                        }
                    ]
                )
            )
    if inference_parts:
        tables["inference"] = pd.concat(inference_parts, ignore_index=True, sort=False)
    for name, (prediction, probabilities) in frozen.items():
        if task == "classification":
            tables[f"confusion::{name}"] = pd.DataFrame(
                confusion_matrix(y[test], prediction, labels=np.arange(len(classes))),
                index=classes,
                columns=classes,
            )
    settings = {
        "task": task,
        "evaluation_mode": "development_holdout",
        "cv": cv.to_dict(),
        "model": asdict(model),
        "primary_metric": primary_metric,
        "test_fraction": test_fraction,
        "test_evaluated_before": test_reused,
        "n_permutations": n_permutations,
        "exchangeability_confirmed": exchangeability_confirmed,
        "positive_class": classes[1] if len(classes) == 2 else None,
        "permutation_scheme": test_scheme if n_permutations else None,
        "interval_iterations": interval_iterations,
        "confidence": confidence,
        "classes": classes,
        "validation_scope": "development plus protected internal test",
        "primary_comparison": list(primary_comparison) if primary_comparison else None,
    }
    settings["resolved_search_space"] = _search_space(task, model) if cv.tune else {}
    settings["resolved_tuning_metric"] = (
        (model.tuning_metric or DEFAULT_TUNING_METRIC[task]) if cv.tune else None
    )
    if n_permutations:
        import plotly.graph_objects as go

        null = tables["permutation_scores"]
        evidence = go.Figure()
        for name in aligned:
            evidence.add_histogram(
                x=null.loc[null.model.eq(name), "score"], name=name, opacity=0.58
            )
            evidence.add_vline(
                x=float(metrics.loc[metrics.model.eq(name), primary_metric].iloc[0]),
                line_dash="dash",
                annotation_text=f"{name} observed",
            )
        evidence.update_layout(
            barmode="overlay",
            template="plotly_white",
            height=410,
            title={"text": "Fixed-prediction test-label permutation", "x": 0.02},
            xaxis_title=primary_metric,
            yaxis_title="Null count",
        )
    else:
        evidence = None
    return AnalysisResult(
        "prediction",
        settings=settings,
        results={
            "n_observations": len(y),
            "n_excluded": int((~observed).sum()),
            "n_development": len(train),
            "n_test": len(test),
            "row_ids": raw.index.tolist(),
            "development_ids": raw.index[train].tolist(),
            "test_ids": raw.index[test].tolist(),
            "test_evaluated_before": test_reused,
            "validation_scope": "development plus protected internal test",
            "elapsed_seconds": time.perf_counter() - started,
        },
        diagnostics=diagnostics,
        provenance={
            "software_versions": software_versions(),
            "seed": cv.seed,
            "development_ids": raw.index[train].tolist(),
            "test_ids": raw.index[test].tolist(),
            "unit_of_independence": "group" if groups is not None else "observation",
            "predictor_hashes": {name: dataframe_hash(X) for name, X in aligned.items()},
            "outcome_hash": dataframe_hash(outcome.to_frame()),
            "aggregation": "One frozen-model score over the protected independent-test observations.",
        },
        tables=tables,
        figures={"permutation_null": evidence} if evidence is not None else {},
    )
