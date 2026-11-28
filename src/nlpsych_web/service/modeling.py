"""Predictive modeling experiments and their diagnostic figures."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from nlpsych.shared import configuration_hash, json_safe

from ..contracts import (
    DEFAULT_PENALTY_CANDIDATES,
    AnalysisRunResponse,
    ModelingRunRequest,
)
from .core import (
    WebServiceError,
)

# Upper bound on estimated model fits for one request (permutation runs included).
MAX_ESTIMATED_FITS = 250_000


def estimate_modeling_fits(request: ModelingRunRequest, *, model_count: int) -> int:
    """Approximate number of estimator fits a modeling request will perform.

    Mirrors nlpsych.prediction: every outer fold fits each feature set plus two dummy
    baselines; tuning multiplies a feature set's cost by candidates x inner folds. Ridge
    regression is cheaper: on independent rows its leave-one-out search costs about one fit,
    and on grouped rows every penalty shares one decomposition per inner fold. Each
    permutation reruns a single CV repeat for the feature sets only, except for ridge
    regression, whose permutations all share one pass over the folds.
    """
    ridge = (
        request.estimator == "linear"
        and request.task == "regression"
        and not request.pca_component_values
        and not request.select_k_values
    )
    if not request.tune or (ridge and not request.group_column):
        per_model = 1
    elif ridge:
        per_model = request.inner_folds + 1
    else:
        candidates = (
            len(request.forest_max_depth) * len(request.forest_min_samples_leaf)
            if request.estimator == "forest"
            else len(request.regularization_values or [None] * DEFAULT_PENALTY_CANDIDATES)
        )
        candidates *= max(1, len(request.pca_component_values)) * max(
            1, len(request.select_k_values)
        )
        per_model = candidates * request.inner_folds + 1
    main = request.folds * request.repeats * (2 + model_count * per_model)
    passes = min(request.n_permutations, 1) if ridge else request.n_permutations
    permutations = passes * request.folds * model_count * per_model
    return len(request.outcomes) * (main + permutations)


class ModelingMixin:
    """Predictive modeling experiments and their diagnostic figures. Mixed into WebProjectService."""

    @staticmethod
    def _prediction_figure(result, outcome: str):
        import plotly.graph_objects as go

        predictions = result.tables["predictions"]
        available = [
            name
            for name in predictions["model"].drop_duplicates()
            if not str(name).startswith("Dummy:")
        ]
        comparison = result.settings.get("primary_comparison") or []
        preferred = comparison[1] if len(comparison) == 2 else None
        model = preferred if preferred in available else available[0]
        values = (
            predictions.loc[predictions["model"].eq(model)]
            .groupby("row_position", sort=True)
            .mean(numeric_only=True)
        )
        row_ids = np.asarray(result.results["row_ids"], dtype=object)[
            values.index.to_numpy(dtype=int)
        ]
        holdout = "test_metrics" in result.tables
        prediction_label = "Test-set prediction" if holdout else "Mean out-of-fold prediction"
        if result.settings["task"] == "regression":
            observed = values["observed"].to_numpy(dtype=float)
            predicted = values["prediction"].to_numpy(dtype=float)
            finite = np.isfinite(observed) & np.isfinite(predicted)
            observed, predicted, row_ids = observed[finite], predicted[finite], row_ids[finite]
            lower = float(np.min(np.r_[observed, predicted]))
            upper = float(np.max(np.r_[observed, predicted]))
            n = len(observed)
            # Calibration convention: prediction on x, observed on y. The fitted line of observed
            # on predicted has slope 1 when predictions are well spread; below 1 they are too
            # spread out, above 1 they are shrunk toward the mean (as ridge predictions often are).
            slope, intercept = np.polyfit(predicted, observed, 1) if n > 2 else (np.nan, np.nan)
            r = float(np.corrcoef(predicted, observed)[0, 1]) if n > 2 else float("nan")
            span = np.array([predicted.min(), predicted.max()]) if n else np.array([lower, upper])
            figure = go.Figure(
                [
                    go.Scatter(
                        x=predicted,
                        y=observed,
                        customdata=row_ids,
                        mode="markers",
                        name=model,
                        marker={"size": 6 if n > 500 else 8, "opacity": 0.35 if n > 500 else 0.75},
                        hovertemplate="Row %{customdata}<br>"
                        + ("Test prediction" if holdout else "Out-of-fold prediction")
                        + " %{x:.3g}<br>Observed %{y:.3g}<extra></extra>",
                    ),
                    go.Scatter(
                        x=[lower, upper],
                        y=[lower, upper],
                        mode="lines",
                        name="Perfect prediction (predicted = observed)",
                        line={"dash": "dash", "color": "#94a3b8"},
                        hoverinfo="skip",
                    ),
                    go.Scatter(
                        x=span,
                        y=intercept + slope * span,
                        mode="lines",
                        name="Fit",
                        line={"color": "#d55e00", "width": 2.5},
                        hoverinfo="skip",
                    ),
                ]
            )
            figure.add_annotation(
                xref="x domain",
                yref="y domain",
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="top",
                showarrow=False,
                align="left",
                text=f"r = {r:.2f}<br>slope = {slope:.2f}, intercept = {intercept:.2f}<br>n = {n:,}",
                bgcolor="rgba(255,255,255,0.8)",
            )
            figure.update_layout(
                xaxis_title=prediction_label,
                yaxis_title=f"Observed {outcome}",
                legend={"orientation": "h", "y": -0.18},
            )
        else:
            matrix = result.tables[f"confusion::{model}"]
            counts = matrix.to_numpy()
            totals = counts.sum(axis=1, keepdims=True)
            # Row percentages: of each true class, how much was predicted as each class.
            share = np.divide(
                counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0
            )
            figure = go.Figure(
                go.Heatmap(
                    z=100 * share,
                    x=matrix.columns.map(str),
                    y=matrix.index.map(str),
                    colorscale="Blues",
                    zmin=0,
                    zmax=100,
                    text=[
                        [f"{100 * p:.0f}%<br>({c})" for p, c in zip(rp, rc)]
                        for rp, rc in zip(share, counts)
                    ],
                    texttemplate="%{text}",
                    colorbar={"title": "% of true class"},
                )
            )
            figure.update_yaxes(autorange="reversed")
            figure.update_layout(xaxis_title="Predicted class", yaxis_title="Observed class")
        figure.update_layout(
            title={"text": f"{outcome} · {model}", "x": 0.02},
            template="plotly_white",
            margin={"l": 60, "r": 24, "t": 64, "b": 56},
            height=430,
        )
        return figure

    @staticmethod
    def _permutation_figure(result, outcome: str):
        """Render persisted null scores without rerunning any scientific procedure."""
        import plotly.graph_objects as go

        null = result.tables.get("permutation_scores")
        inference = result.tables.get("inference")
        if null is None or inference is None or null.empty or inference.empty:
            return None
        inference = inference.loc[
            inference["model"].astype(str).isin(null["model"].astype(str).unique())
        ]
        if inference.empty:
            return None
        figure = go.Figure()
        for _, evidence in inference.iterrows():
            model = str(evidence["model"])
            scores = null.loc[null["model"].astype(str).eq(model), "score"]
            if scores.empty:
                continue
            p_value = evidence.get(
                "p_adjusted_family", evidence.get("p_adjusted", evidence.get("p_value"))
            )
            figure.add_histogram(
                x=scores,
                name=model,
                opacity=0.58,
                hovertemplate=f"{model}<br>Null score %{{x:.4g}}<br>Count %{{y}}<extra></extra>",
            )
            figure.add_vline(
                x=float(evidence["observed"]),
                line_dash="dash",
                annotation_text=f"Observed · p {float(p_value):.3g}",
            )
        if not figure.data:
            return None
        metric = str(
            inference.iloc[0].get("metric", result.settings.get("primary_metric", "score"))
        )
        iterations = int(inference.iloc[0].get("permutations", len(null)))
        scheme = str(
            inference.iloc[0].get(
                "scheme", result.settings.get("permutation_scheme", "saved permutation")
            )
        )
        figure.update_layout(
            barmode="overlay",
            template="plotly_white",
            height=410,
            title={"text": f"{outcome} · chance test ({iterations} permutations)", "x": 0.02},
            xaxis_title=metric,
            yaxis_title="Null count",
            annotations=[
                *list(figure.layout.annotations or ()),
                {
                    "text": f"B={iterations} · {scheme}",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 1,
                    "y": 1.14,
                    "showarrow": False,
                    "xanchor": "right",
                },
            ],
            margin={"l": 58, "r": 28, "t": 78, "b": 54},
        )
        return figure

    def run_modeling_experiment(self, request: ModelingRunRequest) -> AnalysisRunResponse:
        from nlpsych.prediction import (
            CVConfig,
            ModelConfig,
            build_predictor_blocks,
            detect_task,
            evaluate_prediction,
            evaluate_prediction_holdout,
            make_persistent_test_membership,
        )
        from nlpsych.shared import AnalysisResult, Diagnostic

        current = self._require_project()
        for saved in current.analyses.values():
            if (
                saved.analysis_type == "prediction_experiment"
                and not saved.stale
                and saved.result.provenance.get("submission_id") == request.submission_id
            ):
                return self._analysis_response(saved.result, analysis_id=saved.id)
        project = self._ensure_revision(request.expected_revision)
        frame = project.frame
        if len(set(request.outcomes)) != len(request.outcomes):
            raise WebServiceError("modeling_invalid", "Choose each outcome once.")
        missing = set(request.outcomes) - set(frame)
        if missing:
            raise WebServiceError(
                "modeling_invalid", f"Outcome variables are absent: {sorted(missing)}"
            )
        definitions = {
            item.name: {
                "variables": item.variables,
                "representations": item.representations,
                "sources": item.sources,
                "source_aggregation": "mean",
            }
            for item in request.predictor_sets
        }
        if len(definitions) != len(request.predictor_sets):
            raise WebServiceError("modeling_invalid", "Predictor-set names must be distinct.")
        direct_sequence = [name for item in request.predictor_sets for name in item.variables]
        direct_predictors = set(direct_sequence)
        overlap = direct_predictors & set(request.outcomes)
        if overlap:
            raise WebServiceError(
                "modeling_invalid", f"Outcomes cannot also be predictors: {sorted(overlap)}"
            )
        if request.test_membership_column and request.test_membership_column in direct_predictors:
            raise WebServiceError(
                "modeling_leakage", "The test-membership variable cannot be used as a predictor."
            )

        def depends_on(variable: str, targets: set[str], seen=None) -> bool:
            if variable in targets:
                return True
            if variable not in project.derived_variables:
                return False
            seen = set() if seen is None else seen
            if variable in seen:
                return False
            seen.add(variable)
            return any(
                depends_on(parent, targets, seen)
                for parent in project.derived_variables[variable].inputs
            )

        leaked = sorted(
            variable
            for variable in direct_predictors
            if depends_on(variable, set(request.outcomes))
        )
        if leaked:
            raise WebServiceError(
                "modeling_leakage",
                f"Predictors contain or descend from an outcome: {leaked}. Remove target-derived features before modeling.",
            )
        if request.group_column and request.group_column not in frame:
            raise WebServiceError("modeling_invalid", "The grouping variable is absent.")
        if request.test_membership_column and request.test_membership_column not in frame:
            raise WebServiceError("modeling_invalid", "The test-membership variable is absent.")
        representations = {
            identifier: saved
            for identifier, saved in project.analyses.items()
            if saved.analysis_type == "representation" and not saved.stale
        }
        representation_ids = {
            identifier for item in request.predictor_sets for identifier in item.representations
        }
        if representation_ids - set(representations):
            raise WebServiceError(
                "modeling_invalid", "A selected representation is missing or stale."
            )
        estimated_fits = estimate_modeling_fits(request, model_count=len(definitions))
        if estimated_fits > MAX_ESTIMATED_FITS:
            raise WebServiceError(
                "modeling_resource_limit",
                f"This request needs about {estimated_fits:,} model fits including permutation "
                f"runs, above the local limit of {MAX_ESTIMATED_FITS:,}. Reduce outcomes, "
                "feature sets, folds, repeats, tuning candidates or permutations.",
            )
        if request.n_permutations and request.permutation_scheme == "group_level":
            if not request.group_column:
                raise WebServiceError(
                    "modeling_inference_invalid",
                    "Group-level permutation needs the unit/group column that identifies participants.",
                )
        if (
            request.n_permutations
            and request.permutation_scheme == "unrestricted"
            and request.group_column
            and request.evaluation_mode == "all_data_cv"
        ):
            raise WebServiceError(
                "modeling_inference_invalid",
                "Rows that share a group are not exchangeable one by one. Use group-level "
                "permutation (when the outcome is constant within each group) or no permutation test.",
            )
        if request.evaluation_mode == "all_data_cv" and request.interval_iterations:
            raise WebServiceError(
                "modeling_inference_invalid",
                "Formal sampling intervals are not supported for all-data cross-validation. Repeat ranges remain descriptive.",
            )
        if bool(request.comparison_reference) != bool(request.comparison_candidate):
            raise WebServiceError(
                "modeling_invalid", "Choose both sides of the primary predictor comparison."
            )
        primary_comparison = (
            (request.comparison_reference, request.comparison_candidate)
            if request.comparison_reference and request.comparison_candidate
            else None
        )
        partition_records = deepcopy(project.configurations.get("modeling_test_partitions_v1", {}))
        test_membership = None
        partition_key = None
        partition_record = None
        if request.evaluation_mode == "development_holdout":
            if request.test_membership_column:
                values = frame[request.test_membership_column]
                if values.isna().any():
                    raise WebServiceError(
                        "modeling_invalid",
                        "Test membership must be nonmissing for every project row.",
                    )
                if request.test_membership_value is not None:
                    test_membership = values.map(str).eq(str(request.test_membership_value))
                elif pd.api.types.is_bool_dtype(values):
                    test_membership = values.astype(bool)
                else:
                    normalized = values.map(lambda value: str(value).strip().lower())
                    if not set(normalized.unique()).issubset(
                        {
                            "0",
                            "1",
                            "false",
                            "true",
                            "no",
                            "yes",
                            "development",
                            "test",
                            "train",
                            "holdout",
                        }
                    ):
                        raise WebServiceError(
                            "modeling_invalid",
                            "Specify which value in the membership column denotes test observations.",
                        )
                    test_membership = normalized.isin({"1", "true", "yes", "test", "holdout"})
                partition_key = configuration_hash(
                    {
                        "mode": "column",
                        "data_hash": project.data_hash,
                        "column": request.test_membership_column,
                        "value": request.test_membership_value,
                    }
                )
                partition_source = "dataset_column"
            else:
                partition_key = configuration_hash(
                    {
                        "mode": "automatic",
                        "data_hash": project.data_hash,
                        "group_column": request.group_column,
                        "test_fraction": request.test_fraction,
                        "seed": request.seed,
                    }
                )
                existing = partition_records.get(partition_key)
                if existing:
                    test_ids = set(existing.get("test_ids", []))
                    test_membership = pd.Series(
                        frame.index.isin(test_ids), index=frame.index, name="is_test"
                    )
                    if len(test_ids) != int(test_membership.sum()):
                        raise WebServiceError(
                            "modeling_invalid",
                            "The saved test partition no longer matches current project row identities.",
                        )
                else:
                    test_membership = make_persistent_test_membership(
                        frame.index,
                        test_fraction=request.test_fraction,
                        seed=request.seed,
                        groups=frame[request.group_column] if request.group_column else None,
                    )
                partition_source = "automatic_stable_project_partition"
            if test_membership is None or not test_membership.any() or test_membership.all():
                raise WebServiceError(
                    "modeling_invalid",
                    "Test membership must leave nonempty development and test partitions.",
                )
            if request.group_column:
                group_values = frame[request.group_column]
                if set(group_values.loc[~test_membership]) & set(group_values.loc[test_membership]):
                    raise WebServiceError(
                        "modeling_invalid",
                        "A participant/group appears in both development and test membership.",
                    )
            partition_record = {
                "version": 1,
                "partition_id": partition_key,
                "source": partition_source,
                "test_ids": frame.index[test_membership].tolist(),
                "development_ids": frame.index[~test_membership].tolist(),
                "group_column": request.group_column,
                "membership_column": request.test_membership_column,
                "membership_value": request.test_membership_value,
                "test_fraction_requested": request.test_fraction,
                "seed": request.seed,
                "established_before_outcome_exclusions": True,
            }
            partition_records[partition_key] = json_safe(partition_record)
        try:
            blocks = build_predictor_blocks(
                frame,
                definitions,
                representations=representations,
                derived_variables=project.derived_variables,
            )
            cv = CVConfig(
                scheme=request.validation_scheme,
                folds=request.folds,
                repeats=request.repeats,
                inner_folds=request.inner_folds,
                tune=request.tune,
                seed=request.seed,
            )
            groups = frame[request.group_column] if request.group_column else None
            completed = []
            summary_rows = []
            inputs = list(
                dict.fromkeys(
                    [
                        *direct_sequence,
                        *request.outcomes,
                        *([request.group_column] if request.group_column else []),
                        *(
                            [request.test_membership_column]
                            if request.test_membership_column
                            else []
                        ),
                    ]
                )
            )
            for outcome in request.outcomes:
                effective_task = (
                    request.task
                    if request.task != "auto"
                    else detect_task(frame[outcome].dropna())[0]
                )
                effective_primary = request.primary_metric or (
                    ("mae" if effective_task == "regression" else "accuracy")
                    if request.evaluation_mode == "development_holdout"
                    else ("r2" if effective_task == "regression" else "balanced_accuracy")
                )
                task_metrics = (
                    {"r2", "mae", "mse"}
                    if effective_task == "regression"
                    else {"balanced_accuracy", "accuracy", "f1_weighted"}
                )
                task_default = "r2" if effective_task == "regression" else "balanced_accuracy"
                requested_tuning_metric = (
                    # Correlations can be reported but cannot rank penalties; fall back to the
                    # task default when the primary metric is one.
                    (effective_primary if effective_primary in task_metrics else task_default)
                    if request.tuning_metric == "primary_metric"
                    else task_default
                    if request.tuning_metric == "task_default"
                    else request.tuning_metric
                )
                if request.tune and requested_tuning_metric not in task_metrics:
                    raise ValueError(
                        f"{requested_tuning_metric.replace('_', ' ')} cannot select {effective_task} hyperparameters. "
                        "Choose a task-compatible tuning objective."
                    )
                scorer = {
                    "r2": "r2",
                    "mae": "neg_mean_absolute_error",
                    "mse": "neg_mean_squared_error",
                    "balanced_accuracy": "balanced_accuracy",
                    "accuracy": "accuracy",
                    "f1_weighted": "f1_weighted",
                }.get(requested_tuning_metric)
                if request.estimator == "forest":
                    parameter_grid = {
                        "model__max_depth": request.forest_max_depth,
                        "model__min_samples_leaf": request.forest_min_samples_leaf,
                    }
                    parameters = {"n_estimators": request.forest_n_estimators}
                else:
                    parameter_name = (
                        "model__alpha" if effective_task == "regression" else "model__C"
                    )
                    parameter_grid = (
                        {parameter_name: request.regularization_values}
                        if request.regularization_values
                        else {}
                    )
                    parameters = {}
                if request.tune and request.pca_component_values:
                    parameter_grid["pca__n_components"] = request.pca_component_values
                if request.tune and request.select_k_values:
                    parameter_grid["select__k"] = request.select_k_values
                model = ModelConfig(
                    estimator=request.estimator,
                    scale=request.scale,
                    pca_components=request.pca_components
                    or (
                        request.pca_component_values[0]
                        if request.tune and request.pca_component_values
                        else None
                    ),
                    select_k=request.select_k
                    or (
                        request.select_k_values[0]
                        if request.tune and request.select_k_values
                        else None
                    ),
                    feature_selection_method=request.feature_selection_method,
                    parameters=parameters,
                    parameter_grid=parameter_grid,
                    tuning_metric=scorer if request.tune else None,
                )
                if request.evaluation_mode == "development_holdout":
                    result = evaluate_prediction_holdout(
                        blocks,
                        frame[outcome],
                        task=effective_task,
                        cv=cv,
                        model=model,
                        groups=groups,
                        test_fraction=request.test_fraction,
                        explicit_test=test_membership,
                        primary_metric=effective_primary,
                        n_permutations=request.n_permutations,
                        exchangeability_confirmed=request.exchangeability_confirmed,
                        interval_iterations=request.interval_iterations,
                        confidence=request.confidence,
                        primary_comparison=primary_comparison,
                    )
                else:
                    result = evaluate_prediction(
                        blocks,
                        frame[outcome],
                        task=effective_task,
                        cv=cv,
                        model=model,
                        groups=groups,
                        primary_metric=effective_primary,
                        n_permutations=request.n_permutations,
                        permutation_scheme=request.permutation_scheme
                        if request.n_permutations
                        else None,
                        exchangeability_confirmed=request.exchangeability_confirmed,
                        correction=request.correction,
                        correction_family="predeclared experiment outcomes and predictor sets",
                        primary_comparison=primary_comparison,
                    )
                if (
                    request.evaluation_mode == "development_holdout"
                    and result.results.get("test_ids")
                    and result.results.get("test_evaluated", True)
                ):
                    reused = any(
                        saved.analysis_type == "prediction"
                        and not saved.stale
                        and saved.result.provenance.get("outcome") == outcome
                        and saved.result.results.get("test_ids") == result.results.get("test_ids")
                        for saved in project.analyses.values()
                    )
                    if reused:
                        result.settings["test_evaluated_before"] = result.results[
                            "test_evaluated_before"
                        ] = True
                        result.diagnostics.append(
                            Diagnostic(
                                "test_reuse",
                                "This protected test identity was evaluated previously in this project. Interpret as exploratory reuse, not renewed untouched confirmation.",
                                "warning",
                            )
                        )
                result.inputs = tuple(
                    dict.fromkeys(
                        [
                            *[name for item in request.predictor_sets for name in item.variables],
                            outcome,
                            *([request.group_column] if request.group_column else []),
                            *(
                                [request.test_membership_column]
                                if request.test_membership_column
                                else []
                            ),
                        ]
                    )
                )
                # Recorded in settings so the result can be replayed from the project file.
                result.settings.update(
                    {
                        "outcome": outcome,
                        "predictor_definitions": definitions,
                        "group": request.group_column,
                    }
                )
                result.provenance.update(
                    {
                        "analysis_dependencies": sorted(representation_ids),
                        "outcome": outcome,
                        "predictor_definitions": definitions,
                        "validation_scope": "development plus protected internal test"
                        if request.evaluation_mode == "development_holdout"
                        else "all-data cross-validation; no independent untouched test set",
                    }
                )
                result.settings["requested_tuning_objective"] = (
                    request.tuning_metric if request.tune else None
                )
                result.settings["resolved_tuning_objective"] = (
                    requested_tuning_metric if request.tune else None
                )
                if partition_record is not None:
                    result.provenance["test_partition"] = partition_record
                    result.results["project_test_ids"] = partition_record["test_ids"]
                    result.results["test_partition_id"] = partition_key
                diagnostic_name = (
                    "observed_vs_predicted"
                    if result.settings["task"] == "regression"
                    else "confusion_matrix"
                )
                if diagnostic_name not in result.figures:
                    result.figures[diagnostic_name] = self._prediction_figure(result, outcome)
                if "permutation_null" not in result.figures:
                    permutation_figure = self._permutation_figure(result, outcome)
                    if permutation_figure is not None:
                        result.figures["permutation_null"] = permutation_figure
                completed.append((outcome, result))
                for row in result.tables["metrics"].to_dict("records"):
                    summary_rows.append(
                        {
                            "outcome": outcome,
                            "task": result.settings["task"],
                            "n": result.results["n_observations"],
                            "excluded": result.results["n_excluded"],
                            **row,
                        }
                    )
        except (KeyError, RuntimeError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "modeling_invalid", str(error), field_errors={"modeling": str(error)}
            ) from error

        staged = deepcopy(project)
        if partition_record is not None:
            staged.configurations["modeling_test_partitions_v1"] = partition_records
        family_rows = {}
        for outcome, result in completed:
            if "inference" in result.tables:
                for index, row in result.tables["inference"].iterrows():
                    family = str(row.get("hypothesis_family", "overall_prediction"))
                    family_rows.setdefault(family, []).append(
                        (outcome, result, index, float(row.p_value))
                    )
        if family_rows:
            from statsmodels.stats.multitest import multipletests

            method = request.correction
            for family, rows in family_rows.items():
                adjusted = (
                    np.asarray([row[3] for row in rows])
                    if method == "none"
                    else multipletests([row[3] for row in rows], method=method)[1]
                )
                members = [
                    f"{outcome}:{result.tables['inference'].loc[index, 'model']}"
                    for outcome, result, index, _ in rows
                ]
                for (outcome, result, index, _), value in zip(rows, adjusted):
                    result.tables["inference"].loc[index, "p_adjusted_family"] = value
                    result.tables["inference"].loc[index, "correction_family"] = (
                        f"predeclared {family} comparisons across outcomes"
                    )
                    result.tables["inference"].loc[index, "correction_method"] = method
                    result.provenance.setdefault("multiplicity_families", {})[family] = members
                    if family == "overall_prediction":
                        result.provenance["multiplicity_family"] = members
        # Enrich the parent overview from already-computed child evidence. This
        # is a presentation join only; no scores, intervals, or tests are rerun.
        for summary in summary_rows:
            child_result = next(
                (result for outcome, result in completed if outcome == summary["outcome"]), None
            )
            if child_result is None:
                continue
            if "inference" in child_result.tables:
                evidence = child_result.tables["inference"]
                matched = evidence.loc[evidence["model"].astype(str).eq(str(summary["model"]))]
                if matched.empty and str(summary["model"]) == str(request.comparison_candidate):
                    matched = evidence.loc[
                        evidence.get(
                            "hypothesis_family", pd.Series(index=evidence.index, dtype=object)
                        )
                        .astype(str)
                        .eq("incremental_performance")
                    ]
                if not matched.empty:
                    record = matched.iloc[0]
                    summary.update(
                        {
                            "p_value": record.get("p_value"),
                            "p_adjusted": record.get("p_adjusted_family", record.get("p_adjusted")),
                            "correction": record.get("correction_method", record.get("correction")),
                            "evidence_hypothesis": record.get("hypothesis"),
                        }
                    )
            if "conditional_intervals" in child_result.tables:
                intervals = child_result.tables["conditional_intervals"]
                matched = intervals.loc[intervals["model"].astype(str).eq(str(summary["model"]))]
                if not matched.empty and bool(matched.iloc[0].get("supported", False)):
                    record = matched.iloc[0]
                    summary.update(
                        {
                            "interval_lower": record.get("lower"),
                            "interval_upper": record.get("upper"),
                            "interval_confidence": record.get("confidence"),
                            "interval_method": record.get("method"),
                        }
                    )
        child_ids: dict[str, str] = {}
        for outcome, result in completed:
            child = staged.save_analysis(result, f"{request.name} · {outcome}")
            child_ids[outcome] = child.id
        parent = AnalysisResult(
            "prediction_experiment",
            inputs=tuple(inputs),
            settings={
                **request.model_dump(exclude={"expected_revision", "submission_id"}),
                "validation_scope": "development plus protected internal test"
                if request.evaluation_mode == "development_holdout"
                else "all-data cross-validation; no independent untouched test set",
                "estimated_fits": estimated_fits,
            },
            results={
                "outcomes_requested": list(request.outcomes),
                "outcomes_completed": len(completed),
                "outcome_analysis_ids": child_ids,
                "status": "complete",
                "validation_scope": "development plus protected internal test"
                if request.evaluation_mode == "development_holdout"
                else "all-data cross-validation; no independent untouched test set",
            },
            diagnostics=[
                Diagnostic(
                    "experiment_complete",
                    f"Completed {len(completed)} genuine outcome-specific backend evaluations.",
                    "success",
                ),
                Diagnostic(
                    "heldout_scope",
                    (
                        "A protected internal test was evaluated after development-only selection."
                        if request.evaluation_mode == "development_holdout"
                        else "Outer-fold observations are held out from fitting, but this workflow has no separate untouched final test set."
                    ),
                    "success" if request.evaluation_mode == "development_holdout" else "warning",
                ),
                Diagnostic(
                    "multi_outcome_cohorts",
                    "Each outcome uses its own nonmissing cohort. Split identities are stored per child result and are not claimed identical across outcomes.",
                ),
                Diagnostic(
                    "inference_scope",
                    "Evidence was computed only where requested and eligible; CV repeat variation remains descriptive, never a confidence interval.",
                ),
            ],
            provenance={
                "submission_id": request.submission_id,
                "outcome_analysis_ids": child_ids,
                "analysis_dependencies": sorted(representation_ids),
                "atomic_multi_outcome": True,
            },
            tables={"outcomes": pd.DataFrame(summary_rows)},
            figures={
                outcome: result.figures.get(
                    "observed_vs_predicted"
                    if result.settings["task"] == "regression"
                    else "confusion_matrix",
                    next(iter(result.figures.values())),
                )
                for outcome, result in completed
            },
        )
        try:
            saved_parent = staged.save_analysis(parent, request.name)
            for identifier in child_ids.values():
                staged.analyses[identifier].result.provenance["experiment_id"] = saved_parent.id
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError("modeling_save_failed", str(error)) from error
        with self._lock:
            project.analyses = staged.analyses
            project.configurations = staged.configurations
            project.revision = staged.revision
            self._dirty = True
        return self._analysis_response(saved_parent.result, analysis_id=saved_parent.id)
