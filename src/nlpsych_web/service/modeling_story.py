"""Plain-language reading of a saved prediction result.

Every number here is read from tables the analysis already saved; nothing is refit. The output
leads the result view (the answer), explains the checks behind it (is it real? how was it
tested?), and gives a methods paragraph written the way a paper would describe the analysis.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

LOWER_IS_BETTER = {"mae", "rmse", "mse", "log_loss", "brier"}
METRIC_NAMES = {
    "r2": "R²",
    "mae": "mean absolute error",
    "rmse": "root mean squared error",
    "mse": "mean squared error",
    "pearson": "Pearson correlation",
    "spearman": "Spearman correlation",
    "balanced_accuracy": "balanced accuracy",
    "accuracy": "accuracy",
    "f1_macro": "macro-averaged F1",
    "roc_auc": "ROC AUC",
    "log_loss": "log loss",
    "brier": "Brier score",
    "f1_weighted": "weighted F1",
    "precision_macro": "macro precision",
    "recall_macro": "macro recall",
    "sensitivity": "sensitivity",
    "specificity": "specificity",
    "precision": "precision",
}
# The order metrics appear in the result's metric table; absent or empty ones are skipped.
METRIC_ORDER = {
    "regression": ["r2", "pearson", "spearman", "mae", "rmse", "mse"],
    "classification": [
        "balanced_accuracy",
        "accuracy",
        "roc_auc",
        "f1_macro",
        "f1_weighted",
        "precision_macro",
        "recall_macro",
        "sensitivity",
        "specificity",
        "precision",
        "log_loss",
        "brier",
    ],
}
ESTIMATORS = {
    ("linear", "regression"): "ridge regression",
    ("linear", "classification"): "L2-regularized logistic regression",
    ("lasso", "regression"): "lasso regression",
    ("lasso", "classification"): "L1-regularized logistic regression",
    ("linear_svc", "classification"): "a linear support vector classifier",
    ("linear_svc", "regression"): "linear support vector regression",
    ("forest", "regression"): "a random forest",
    ("forest", "classification"): "a random forest classifier",
}
PAIRED_TESTS = {
    "paired_test_observation_squared_loss_t_test": "a paired t-test on squared test-set errors",
    "corrected_repeated_kfold": "a corrected repeated cross-validation t-test (Nadeau and Bengio)",
    "exact_mcnemar": "an exact McNemar test on test-set errors",
    "freedman_lane_group_level": (
        "a permutation test of what the added predictors contribute (Freedman and Lane), "
        "permuting whole groups"
    ),
    "freedman_lane_unrestricted": (
        "a permutation test of what the added predictors contribute (Freedman and Lane)"
    ),
}


def metric_name(metric: str) -> str:
    return METRIC_NAMES.get(metric, metric.replace("_", " "))


def number(value: float | None, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}"


def p_text(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _row(table: pd.DataFrame | None, model: str) -> pd.Series | None:
    if table is None or "model" not in table:
        return None
    match = table.loc[table["model"].astype(str).eq(model)]
    return match.iloc[0] if len(match) else None


def _score(row: pd.Series | None, metric: str) -> float | None:
    if row is None or metric not in row or pd.isna(row[metric]):
        return None
    return float(row[metric])


def _outcome(saved) -> str:
    result = saved.result
    return str(
        result.settings.get("outcome")
        or result.provenance.get("outcome")
        or saved.name.rsplit(" · ", 1)[-1]
    )


def _join(items: list[str]) -> str:
    items = [item for item in items if item]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (", and " if len(items) > 2 else " and ") + items[-1]


def variable_label(project, name: str) -> str:
    """A readable name for a variable: 'word count of essay' rather than 'essay__word_count'."""
    from nlpsych.data.linguistics import METRIC_CATALOG
    from nlpsych.data.workspace import TEXT_COUNT_CATALOG

    variable = getattr(project, "derived_variables", {}).get(name) if project is not None else None
    if variable is None or variable.kind not in {"linguistic", "text_count"}:
        return name
    definition = variable.definition if isinstance(variable.definition, dict) else {}
    source = str(definition.get("source_column") or (variable.inputs[0] if variable.inputs else ""))
    metric = str(
        definition.get("metric") or definition.get("operation") or name.rsplit("__", 1)[-1]
    )
    if metric in TEXT_COUNT_CATALOG:
        label = TEXT_COUNT_CATALOG[metric][0]
    elif metric in METRIC_CATALOG:
        label = METRIC_CATALOG[metric][1]
    else:
        return name
    return f"{label.lower()} of {source}" if source else label.lower()


def _group_count(project, result) -> int | None:
    """How many groups the predicted rows came from, when folds kept groups together."""
    group = result.settings.get("group")
    frame = getattr(project, "dataset", None)
    if not group or frame is None or group not in frame:
        return None
    predictions = result.tables.get("predictions")
    if predictions is not None and "row_position" in predictions:
        rows = pd.unique(predictions["row_position"].astype(int))
        return int(frame.iloc[rows][group].nunique())
    return int(frame[group].nunique())


def _predictors(project, definition: dict[str, Any]) -> str:
    parts = [variable_label(project, name) for name in definition.get("variables", ())]
    for identifier in definition.get("representations", ()):
        saved = project.analyses.get(identifier) if project is not None else None
        if saved is None:
            parts.append("text embeddings")
            continue
        settings = saved.result.settings
        model = settings.get("model_id") or settings.get("model") or settings.get("model_name")
        source = _join(list(saved.result.inputs)) or "the text"
        parts.append(
            f"embeddings of {source}" + (f" from {model}" if model else f" ({saved.name})")
        )
    return _join(parts) or "the selected predictors"


def _validation(result, project=None) -> dict[str, Any]:
    settings = result.settings
    cv = settings.get("cv", {})
    tables = result.tables
    results = result.results
    holdout = "test_metrics" in tables
    folds_table = tables.get("development_fold_metrics" if holdout else "fold_metrics")
    n_total = int(results.get("n_observations", 0) or 0)
    k = int(cv.get("folds", 0) or 0)
    repeats = int(cv.get("repeats", 1) or 1)
    inner = int(cv.get("inner_folds", 0) or 0) if cv.get("tune") else 0
    group = settings.get("group")
    layout = []
    if folds_table is not None and len(folds_table) and "n_train" in folds_table:
        first_model = folds_table["model"].iloc[0]
        first = folds_table.loc[
            folds_table["model"].eq(first_model)
            & folds_table.get("repeat", pd.Series(0, index=folds_table.index)).eq(0)
        ]
        layout = [
            {
                "fold": int(row["fold"]) + 1,
                "n_train": int(row["n_train"]),
                "n_test": int(row["n_test"]),
            }
            for _, row in first.iterrows()
        ]
    n_groups = _group_count(project, result) if group else None
    who = "observations" if group else "participants"
    if holdout:
        n_test = int(results.get("n_test", 0) or 0)
        n_dev = int(results.get("n_development", n_total - n_test) or 0)
        share = round(100 * n_test / n_total) if n_total else 0
        text = (
            f"{n_test} of {n_total} {who} ({share}%) were set aside before anything was fitted. "
            f"The model was developed on the other {n_dev} using {k}-fold cross-validation"
            + (f", repeated {repeats} times" if repeats > 1 else "")
            + ", then evaluated once on the set-aside group. Results shown are from that group."
        )
    else:
        n_dev, n_test = n_total, 0
        source = f" (from {n_groups:,} {group} groups)" if n_groups else ""
        text = (
            f"The {n_total:,} {who}{source} were split into {k} parts. Each part took one turn as "
            "the test set while the model was fitted on the rest, so every prediction was made for "
            f"{'a ' + group if group else 'someone'} the model had not seen."
            + (
                f" The whole procedure was repeated {repeats} times with different random splits."
                if repeats > 1
                else ""
            )
        )
    if inner:
        text += (
            f" Within each training portion, the model's settings were chosen with a further "
            f"{inner}-fold split, so tuning never saw the test data."
        )
    if group:
        text += f" All rows from the same {group} were kept in the same part."
    return {
        "kind": "holdout" if holdout else "cv",
        "n_groups": n_groups,
        "n_total": n_total,
        "n_development": n_dev,
        "n_test": n_test,
        "folds": k,
        "repeats": repeats,
        "inner_folds": inner,
        "group": group,
        "layout": layout,
        "text": text,
    }


def _fold_scores(result, metric: str, models: list[str]) -> dict[str, Any] | None:
    tables = result.tables
    table = tables.get("development_fold_metrics", tables.get("fold_metrics"))
    if table is None or metric not in table or "model" not in table:
        return None
    values = {
        model: [
            float(value) for value in table.loc[table["model"].eq(model), metric] if pd.notna(value)
        ]
        for model in models
    }
    values = {model: scores for model, scores in values.items() if scores}
    if not values:
        return None
    holdout = "test_metrics" in tables
    return {
        "metric": metric,
        "metric_label": metric_name(metric),
        "lower_is_better": metric in LOWER_IS_BETTER,
        "models": values,
        "text": (
            "Each dot is one fold of the development cross-validation. The spread shows how much "
            "the score depends on which people land in the test part."
            if holdout
            else "Each dot is one test fold. The spread shows how much the score depends on which "
            "people land in the test part; it is not a confidence interval."
        ),
    }


def _metric_table(
    scores, task: str, reference: str, candidate: str, baseline: str
) -> dict[str, Any] | None:
    """Every saved performance metric for every model, the candidate first."""
    if scores is None or "model" not in scores or not len(scores):
        return None
    keys = [
        key
        for key in METRIC_ORDER.get(task, [])
        if key in scores and pd.to_numeric(scores[key], errors="coerce").notna().any()
    ]
    if not keys:
        return None

    def role(model: str) -> str:
        if model == candidate:
            return "candidate"
        if model == reference:
            return "reference"
        return "baseline" if model.startswith("Dummy:") else "other"

    order = {"candidate": 0, "reference": 1, "other": 2, "baseline": 3}
    rows = []
    for _, row in scores.iterrows():
        model = str(row["model"])
        # One baseline is enough: the one the answer quotes.
        if model.startswith("Dummy:") and model != baseline:
            continue
        rows.append(
            {
                "model": (
                    f"Baseline ({model.split(':', 1)[1].strip()})"
                    if model.startswith("Dummy:")
                    else model
                ),
                "role": role(model),
                "values": {key: (float(row[key]) if pd.notna(row[key]) else None) for key in keys},
            }
        )
    rows.sort(key=lambda item: order[item["role"]])
    return {
        "columns": [
            {
                "key": key,
                "label": metric_name(key)[:1].upper() + metric_name(key)[1:],
                "lower_is_better": key in LOWER_IS_BETTER,
            }
            for key in keys
        ],
        "rows": rows,
    }


def _permutation(result, model: str, outcome: str) -> dict[str, Any] | None:
    tables = result.tables
    inference = tables.get("inference")
    scores = tables.get("permutation_scores")
    if inference is None or scores is None or not len(scores):
        return None
    overall = inference
    if "hypothesis_family" in inference:
        overall = inference.loc[inference["hypothesis_family"].eq("overall_prediction")]
    row = _row(overall, model)
    if row is None:
        return None
    metric = str(row["metric"])
    observed = float(row["observed"])
    null = [float(value) for value in scores.loc[scores["model"].eq(model), "score"]]
    if not null:
        return None
    lower = metric in LOWER_IS_BETTER
    as_good = sum(1 for value in null if (value <= observed if lower else value >= observed))
    p = float(row["p_value"])
    adjusted = row.get("p_adjusted_family", row.get("p_adjusted", p))
    adjusted = float(adjusted) if adjusted is not None and pd.notna(adjusted) else p
    scheme = str(row.get("scheme", ""))
    fixed = scheme.startswith("fixed_prediction")
    how = (
        f"We kept the model's test-set predictions fixed and swapped each test participant's "
        f"{outcome} values, as a block, with another participant's {len(null)} times"
        if "group_block" in scheme
        else f"We kept the model's test-set predictions fixed and shuffled the real {outcome} "
        f"values {len(null)} times"
        if fixed
        else f"We swapped each participant's {outcome} values, as a block, with another "
        f"participant's {len(null)} times and re-ran the whole cross-validation each time"
        if scheme == "group_level"
        else f"We shuffled {outcome} across participants {len(null)} times and re-ran the whole "
        "cross-validation each time"
    )
    text = (
        f"{how}. Shuffling breaks any real link between predictors and outcome, so the shuffled "
        f"scores show what chance looks like. A shuffled outcome scored as well as the real one "
        f"in {as_good} of {len(null)} runs ({p_text(p)}"
        + (f"; {p_text(adjusted)} after correction" if abs(adjusted - p) > 1e-12 else "")
        + ")."
    )
    return {
        "metric": metric,
        "metric_label": metric_name(metric),
        "observed": observed,
        "null": null[:2000],
        "as_good": as_good,
        "runs": len(null),
        "p": p,
        "p_adjusted": adjusted,
        "lower_is_better": lower,
        "grouped": "group_block" in scheme or scheme == "group_level",
        "text": text,
    }


def _added_value(result, reference: str, candidate: str) -> dict[str, Any] | None:
    """The Freedman–Lane test of what the candidate adds, used when folds keep groups together."""
    tables = result.tables
    inference = tables.get("inference")
    pairs = tables.get("paired_comparisons")
    if inference is None or pairs is None or "scheme" not in inference:
        return None
    rows = inference.loc[inference["scheme"].astype(str).str.startswith("freedman_lane")]
    match = pairs.loc[pairs["reference"].eq(reference) & pairs["comparison"].eq(candidate)]
    if not len(rows) or not len(match):
        return None
    row = rows.iloc[0]
    metric = str(row["metric"])
    difference = float(match["mean_difference"].iloc[0])
    lower_better = metric in LOWER_IS_BETTER
    better = (difference < 0) if lower_better else (difference > 0)
    p = float(row["p_value"])
    value = row.get("p_adjusted_family", p)
    adjusted = float(value) if value is not None and pd.notna(value) else p
    test = PAIRED_TESTS.get(str(row["scheme"]), "a permutation test of the added predictors")
    word = ("lower" if better else "higher") if lower_better else ("higher" if better else "lower")
    scores = tables.get("incremental_permutation_scores")
    null = [float(v) for v in scores["gain"]] if scores is not None and "gain" in scores else []
    observed = float(row["observed"])
    return {
        "metric": metric,
        "metric_label": metric_name(metric),
        "difference": difference,
        "observed": observed,
        "null": null,
        "as_good": int(sum(value >= observed for value in null)),
        "lower": None,
        "upper": None,
        "favours_candidate": better,
        "interval_excludes_zero": False,
        "p": p,
        "p_adjusted": adjusted,
        "test": test,
        "runs": int(row.get("permutations", 0) or 0),
        "added_value": True,
        "text": (
            f"With {candidate}, {metric_name(metric)} was {word} by {number(abs(difference))}. "
            f"Tested with {test} ({int(row.get('permutations', 0) or 0)} permutations): "
            f"{p_text(adjusted)}."
        ),
    }


def _paired(result, reference: str, candidate: str) -> dict[str, Any] | None:
    tables = result.tables
    interval = tables.get("paired_conditional_intervals")
    corrected = tables.get("corrected_cv_comparisons")
    record = None
    method = ""
    if interval is not None and len(interval) and bool(interval["supported"].iloc[0]):
        record = interval.iloc[0]
        difference = float(record["difference"])
        method = "a paired bootstrap over test-set participants"
    elif corrected is not None and len(corrected) and bool(corrected["supported"].iloc[0]):
        record = corrected.iloc[0]
        difference = float(record["mean_difference"])
        method = "a corrected repeated cross-validation t interval"
    if record is None:
        return _added_value(result, reference, candidate)
    metric = str(record["metric"])
    lower, upper = float(record["lower"]), float(record["upper"])
    inference = tables.get("inference")
    p = adjusted = None
    test = ""
    if inference is not None and "hypothesis_family" in inference:
        rows = inference.loc[inference["hypothesis_family"].eq("incremental_performance")]
        if len(rows):
            row = rows.iloc[0]
            p = float(row["p_value"])
            value = row.get("p_adjusted_family", p)
            adjusted = float(value) if value is not None and pd.notna(value) else p
            test = PAIRED_TESTS.get(str(row.get("scheme", "")), "a paired test")
    lower_better = metric in LOWER_IS_BETTER
    # Saved differences are oriented so that positive favours the candidate.
    better = difference > 0
    excludes_zero = lower > 0 or upper < 0
    word = ("lower" if better else "higher") if lower_better else ("higher" if better else "lower")
    text = (
        f"With {candidate}, {metric_name(metric)} was {word} by {number(abs(difference))} "
        f"(95% interval {number(lower)} to {number(upper)}, from {method})."
    )
    if p is not None:
        text += f" Tested with {test}: {p_text(adjusted if adjusted is not None else p)}."
    return {
        "metric": metric,
        "metric_label": metric_name(metric),
        "difference": difference,
        "lower": lower,
        "upper": upper,
        "favours_candidate": better,
        "interval_excludes_zero": excludes_zero,
        "p": p,
        "p_adjusted": adjusted,
        "test": test,
        "text": text,
    }


def prediction_story(project, saved) -> dict[str, Any]:
    """The answer, its evidence, and a methods paragraph for one saved outcome result."""
    result = saved.result
    settings = result.settings
    tables = result.tables
    outcome = _outcome(saved)
    task = str(settings.get("task", "regression"))
    holdout = "test_metrics" in tables
    scores = tables.get("test_metrics", tables.get("metrics"))
    metric = str(
        settings.get("primary_metric") or ("r2" if task == "regression" else "balanced_accuracy")
    )
    pair = settings.get("primary_comparison") or []
    reference, candidate = (str(pair[0]), str(pair[1])) if len(pair) == 2 else ("", "")
    models = (
        [str(model) for model in scores["model"] if not str(model).startswith("Dummy:")]
        if scores is not None and "model" in scores
        else []
    )
    if not candidate:
        candidate = models[0] if models else "Model"
    baseline_name = next(
        (
            str(model)
            for model in (scores["model"] if scores is not None else [])
            if str(model).startswith("Dummy:")
        ),
        "",
    )
    candidate_row = _row(scores, candidate)
    reference_row = _row(scores, reference) if reference else None
    baseline_row = _row(scores, baseline_name) if baseline_name else None
    value = _score(candidate_row, metric)
    where = "on the held-out test set" if holdout else "in cross-validation"
    permutation = _permutation(result, candidate, outcome)
    paired = _paired(result, reference, candidate) if reference else None
    n = int(result.results.get("n_observations", 0) or 0)

    facts: list[dict[str, Any]] = []
    if value is not None:
        facts.append(
            {
                "label": f"{candidate} · {metric_name(metric)}",
                "value": number(value),
                "note": (
                    f"{reference}: {number(_score(reference_row, metric))}"
                    if reference_row is not None
                    else None
                ),
            }
        )
    if metric != "r2" and task == "regression" and _score(candidate_row, "r2") is not None:
        facts.append(
            {
                "label": "R²",
                "value": number(_score(candidate_row, "r2")),
                "note": (
                    f"{reference}: {number(_score(reference_row, 'r2'))}"
                    if reference_row is not None
                    else None
                ),
            }
        )
    if baseline_row is not None and _score(baseline_row, metric) is not None:
        facts.append(
            {
                "label": "Baseline",
                "value": number(_score(baseline_row, metric)),
                "note": (
                    "always predicts the average"
                    if task == "regression"
                    else "always predicts the most common class"
                ),
            }
        )
    test_p = (
        paired["p_adjusted"]
        if paired and paired["p_adjusted"] is not None
        else permutation["p_adjusted"]
        if permutation
        else None
    )
    if test_p is not None:
        facts.append(
            {
                "label": (
                    f"Beyond {reference}"
                    if paired and paired.get("added_value")
                    else "Paired test"
                    if paired and paired["p"] is not None
                    else "Permutation test"
                ),
                "value": p_text(test_p),
                "note": (
                    "adjusted for multiple tests"
                    if paired is None
                    and permutation is not None
                    and abs(permutation["p_adjusted"] - permutation["p"]) > 1e-12
                    else None
                ),
            }
        )
    n_groups = _group_count(project, result)
    facts.append(
        {"label": "Observations", "value": f"{n:,}", "note": f"from {n_groups:,} groups"}
        if n_groups
        else {"label": "People", "value": f"{n:,}", "note": None}
    )

    if paired is not None:
        supported = paired["favours_candidate"] and (
            (paired["p_adjusted"] is not None and paired["p_adjusted"] < 0.05)
            or (paired["p"] is None and paired["interval_excludes_zero"])
        )
        verdict = "supported" if supported else "not_supported"
        headline = (
            f"{candidate} predicted {outcome} better than {reference}."
            if supported
            else f"{candidate} did not reliably predict {outcome} better than {reference}."
        )
        r2_ref, r2_cand = _score(reference_row, "r2"), _score(candidate_row, "r2")
        detail = (
            f"R² went from {number(r2_ref)} to {number(r2_cand)} {where}. "
            if r2_cand is not None
            else ""
        ) + paired["text"]
    elif permutation is not None:
        supported = permutation["p_adjusted"] < 0.05
        verdict = "supported" if supported else "not_supported"
        headline = (
            f"{candidate} predicted {outcome} better than chance."
            if supported
            else f"{candidate} did not predict {outcome} better than chance."
        )
        detail = (
            f"{metric_name(metric).capitalize()} was {number(value)} {where} "
            f"(permutation test, {p_text(permutation['p_adjusted'])})."
        )
    else:
        verdict = "untested"
        headline = (
            f"{candidate} reached {metric_name(metric)} {number(value)} for {outcome} {where}."
        )
        detail = "No significance test was requested, so this is a description, not a test."

    validation = _validation(result, project)
    compare_models = [model for model in (reference, candidate) if model] or [candidate]
    return {
        "outcome": outcome,
        "task": task,
        "verdict": verdict,
        "headline": headline,
        "detail": detail,
        "facts": facts,
        "reference": reference or None,
        "candidate": candidate,
        "metric": metric,
        "metric_label": metric_name(metric),
        "permutation": permutation,
        "paired": paired,
        "validation": validation,
        "fold_scores": _fold_scores(result, metric, compare_models),
        "metrics": _metric_table(scores, task, reference, candidate, baseline_name),
        "metrics_scope": "held-out test set"
        if holdout
        else "cross-validation, averaged over repeats",
        "methods_text": methods_paragraph(project, saved, permutation, paired, validation),
    }


def _nested(reference: dict[str, Any], candidate: dict[str, Any]) -> bool:
    return all(
        set(reference.get(key, ())) <= set(candidate.get(key, ()))
        for key in ("variables", "representations")
    )


def methods_paragraph(project, saved, permutation, paired, validation, *, outcome=None) -> str:
    result = saved.result
    settings = result.settings
    model = settings.get("model", {})
    task = str(settings.get("task", "regression"))
    outcome = outcome or _outcome(saved)
    estimator = ESTIMATORS.get(
        (str(model.get("estimator", "linear")), task), str(model.get("estimator", "a model"))
    )
    definitions = settings.get("predictor_definitions", {})
    pair = settings.get("primary_comparison") or []
    sentences = []
    if len(pair) == 2 and pair[0] in definitions and pair[1] in definitions:
        sentences.append(
            f"We used {estimator} to test whether {_predictors(project, definitions[pair[1]])} "
            f"predicted {outcome} better than {_predictors(project, definitions[pair[0]])}"
            + (" alone." if _nested(definitions[pair[0]], definitions[pair[1]]) else ".")
        )
    else:
        definition = next(iter(definitions.values()), {})
        sentences.append(
            f"We used {estimator} to predict {outcome} from {_predictors(project, definition)}."
        )
    if model.get("scale", True):
        sentences.append("Predictors were standardized using the training data of each fold.")
    k, repeats = validation["folds"], validation["repeats"]
    repeated = f", repeated {repeats} times with different random splits" if repeats > 1 else ""
    if validation["kind"] == "holdout":
        sentences.append(
            f"A random {round(100 * validation['n_test'] / max(validation['n_total'], 1))}% of "
            f"participants (n = {validation['n_test']}) was held out as a test set. Models were "
            f"developed on the remaining {validation['n_development']} participants with "
            f"{k}-fold cross-validation{repeated}, and evaluated once on the test set."
        )
    else:
        sentences.append(
            f"Performance was estimated with {k}-fold cross-validation{repeated} "
            f"(N = {validation['n_total']:,})."
        )
    if validation["group"]:
        sentences.append(
            f"Folds were formed so that all observations from the same {validation['group']} "
            + (f"({validation['n_groups']:,} groups) " if validation.get("n_groups") else "")
            + "stayed together."
        )
    if validation["inner_folds"]:
        grid = settings.get("resolved_search_space", {})
        tuned = ", ".join(name.replace("model__", "") for name in grid) or "hyperparameters"
        sentences.append(
            f"The regularization strength ({tuned}) was selected by nested "
            f"{validation['inner_folds']}-fold cross-validation within each training set."
            if "alpha" in tuned or "C" == tuned
            else f"Hyperparameters ({tuned}) were selected by nested "
            f"{validation['inner_folds']}-fold cross-validation within each training set."
        )
    metric = str(
        settings.get("primary_metric") or ("r2" if task == "regression" else "balanced_accuracy")
    )
    baseline = "the outcome mean" if task == "regression" else "the most frequent class"
    sentences.append(
        f"The primary performance measure was {metric_name(metric)}; a baseline that always "
        f"predicts {baseline} is reported for reference."
    )
    if permutation is not None:
        fixed = "test-set" if validation["kind"] == "holdout" else "full cross-validated"
        sentences.append(
            f"Statistical significance was assessed with a permutation test "
            f"({permutation['runs']} permutations of the outcome"
            + (
                ", in which each participant's outcomes were exchanged as a block with those of "
                "another participant with the same number of observations"
                if permutation.get("grouped")
                else ""
            )
            + f"; {fixed} performance compared with its permutation distribution)."
        )
        correction = settings.get("correction") or "Holm"
        if abs(permutation["p_adjusted"] - permutation["p"]) > 1e-12:
            sentences.append(
                f"P-values were adjusted across the outcomes tested with the "
                f"{str(correction).capitalize()} method."
            )
    if paired is not None and paired.get("added_value"):
        reference_name = _predictors(project, definitions.get(pair[0], {})) if pair else ""
        sentences.append(
            f"Whether the added predictors improved prediction beyond {reference_name} was "
            f"tested with a Freedman–Lane permutation test: residuals from a model of {outcome} "
            f"on {reference_name} were permuted ({paired['runs']} permutations"
            + (f", exchanging whole {validation['group']} blocks" if validation["group"] else "")
            + "), added back to its fitted values, and both predictor sets were cross-validated "
            "on every permuted outcome; the observed gain was compared with this distribution."
        )
        if paired["p_adjusted"] is not None and abs(paired["p_adjusted"] - paired["p"]) > 1e-12:
            sentences.append(
                f"These p-values were adjusted across outcomes with the "
                f"{str(settings.get('correction') or 'Holm').capitalize()} method."
            )
    elif paired is not None:
        sentences.append(
            f"The difference between predictor sets was summarized with a 95% interval and "
            f"tested with {paired['test'] or 'a paired test'}."
        )
    try:
        from importlib.metadata import version

        sentences.append(f"Analyses were run in NLPsych {version('nlpsych')} with scikit-learn.")
    except Exception:  # pragma: no cover - metadata missing in unusual installs
        pass
    return " ".join(sentences)


def experiment_story(project, experiment) -> dict[str, Any]:
    """One line across outcomes plus each outcome's own answer."""
    ids = experiment.result.results.get("outcome_analysis_ids", {})
    outcomes = []
    for outcome, child_id in ids.items():
        child = project.analyses.get(child_id)
        if child is None:
            continue
        story = prediction_story(project, child)
        outcomes.append(
            {
                "outcome": outcome,
                "child_id": child_id,
                "verdict": story["verdict"],
                "headline": story["headline"],
            }
        )
    headline = outcomes[0]["headline"] if outcomes else "No outcome results were saved."
    if len(outcomes) > 1:
        # One sentence across outcomes, by the same rules the report uses.
        from .report_draft import _question

        try:
            headline = _question(project, [experiment])["summary"]
        except (KeyError, IndexError, TypeError, ValueError):
            supported = sum(1 for item in outcomes if item["verdict"] == "supported")
            headline = f"{supported} of {len(outcomes)} outcomes were predicted reliably."
    return {"headline": headline, "outcomes": outcomes}
