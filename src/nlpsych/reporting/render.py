"""Factual reports from structured results; the V1 report module stays separate."""

from __future__ import annotations

import math
from html import escape

import numpy as np
import pandas as pd


def selected_analyses(project):
    project.refresh_staleness()
    return [
        entry for entry in project.analyses.values() if entry.include_in_report and not entry.stale
    ]


def methods_text(result):
    """Describe recorded procedures without translating heuristics into validity claims."""
    s, kind = result.settings, result.analysis_type
    if kind == "data_exploration":
        if s.get("panels"):
            kinds = ", ".join(panel.get("kind", "unspecified") for panel in s["panels"])
            return (
                f"The multipanel exploratory figure combined {len(s['panels'])} recorded panels ({kinds}) in a "
                f"{s.get('layout', 'recorded')} layout. Each panel retained its own variables, effective sample size, "
                "summary table and diagnostics; appearance settings are recorded below."
            )
        return (
            f"Data exploration used a {s.get('kind')} display with the recorded variables, groups and panels. "
            f"Correlations used {s.get('method', 'pearson')}; nonfinite numeric responses were omitted. "
            f"Regression line: {s.get('regression', False)}; fitted-mean confidence band: {s.get('confidence_interval', False)}, "
            f"confidence level {s.get('confidence', 0.95)}. KDE bandwidth, bins and appearance settings are recorded below."
        )
    if kind == "linguistic_descriptives":
        languages = ", ".join(
            f"{column}: {record.get('language')}"
            for column, record in s.get("assignments", {}).items()
        )
        return (
            f"Linguistic descriptives were computed separately for the confirmed text-column languages ({languages}). "
            "Surface counts were retained when trained pipeline capabilities were unavailable. POS and syntax were emitted only "
            "by capable pipelines; lexical filters, diversity thresholds, missingness behavior and pipeline provenance are recorded below."
        )
    if kind == "scale_scoring":
        return (
            f"The scale used {len(s.get('items', result.inputs))} items and {s.get('scoring', 'unspecified')} scoring. "
            f"Reversed items: {', '.join(s.get('reverse_items', [])) or 'none'}. "
            f"Maximum missing fraction was {s.get('max_missing_fraction', 0)}; the permitted missing count was rounded down per scale. "
            f"Sum prorating was {s.get('prorate', False)}. The final score multiplier was {s.get('multiplier', 1)} "
            f"and offset was {s.get('offset', 0)}. Item bounds and subscale membership are recorded in the configuration."
        )
    if kind == "reliability":
        return (
            "Raw covariance Cronbach alpha, corrected item-total correlations, and deletion coefficients used a fixed "
            "listwise-complete cohort. "
            + (
                "Omega used a one-factor Gaussian maximum-likelihood congeneric model, "
                "with loadings and residual variances expressed in raw-item units. "
                if s.get("omega")
                else "Omega was not requested. "
            )
            + "Recorded scale specifications determined item reversal and range checks. No qualitative coefficient thresholds were applied."
        )
    if kind == "efa":
        return (
            f"Exploratory factor analysis extracted {s.get('n_factors')} common factors from {s.get('correlation')} correlations "
            f"using {'principal axis' if s.get('extraction') == 'pa' else 'Gaussian maximum likelihood'} extraction and "
            f"{s.get('rotation')} rotation. Missing responses were handled by listwise deletion. "
            f"Factor scoring used {s.get('score_method')}. Parallel analysis used {s.get('parallel_iterations', 0)} "
            f"independent column permutations, null quantile {s.get('parallel_percentile', 0.95)}, and seed {s.get('seed')}; "
            "full-correlation eigenvalues and original squared-partial MAP were component-retention aids. "
            "The common-factor count remained a researcher-selected setting."
        )
    if kind == "representation":
        return (
            f"Texts were represented with {s.get('model_id')}, revision {s.get('revision') or 'unresolved'}, "
            f"using {s.get('strategy')} token handling, maximum length {s.get('maximum_length')}, "
            f"and normalization {s.get('normalize')}. Model, tokenizer, pooling, license and token coverage metadata "
            "are recorded in provenance; unknown fields remain explicitly unknown."
        )
    if kind == "projection":
        return (
            f"The representation was projected with {s.get('method')} to {s.get('dimensions')} dimensions using seed "
            f"{s.get('seed')}. Geometry diagnostics used {s.get('diagnostic_metric')} distance, {s.get('n_neighbors')} "
            f"neighbors, and at most {s.get('max_samples')} observations. Reducer parameters are recorded below."
        )
    if kind == "projection_robustness":
        return (
            f"Projection sensitivity used {s.get('method')}, seeds {s.get('seeds')}, and the recorded bounded parameter "
            f"sets on at most {s.get('max_samples')} observations. The comparisons describe sensitivity within this sample."
        )
    if kind == "representation_comparison":
        return (
            f"Representations were compared on aligned observations with {s.get('n_neighbors')} neighbors, at most "
            f"{s.get('max_samples')} observations, and seed {s.get('seed')}. Pairwise geometry comparisons are descriptive."
        )
    if kind == "structure":
        return (
            "BERTopic exploratory discovery used the recorded representation, reduction, clustering and topic-word "
            f"settings. Random seed: {s.get('random_state')}. Cluster metrics and topic-word summaries are reported "
            "as descriptive diagnostics, with noise handling and metric restrictions retained in the diagnostic notes."
        )
    if kind == "structure_stability":
        return (
            f"Structure sensitivity used {len(s.get('reruns', []))} declared reruns. Topics were matched with "
            f"{s.get('matching')}. Bootstrap comparisons use observed shared document identities, not out-of-bag validation. "
            "Failed reruns and topic-specific matching summaries are retained."
        )
    if kind == "prediction":
        cv, model = s.get("cv", {}), s.get("model", {})
        tuning = (
            f"Nested tuning used {cv.get('inner_folds')} inner folds and the recorded search space. "
            if cv.get("tune")
            else "Hyperparameter tuning was not requested. "
        )
        return (
            f"The {s.get('task')} analysis used {model.get('estimator')} prediction with {cv.get('folds')} outer "
            f"{cv.get('scheme')} folds, {cv.get('repeats')} repetitions, and seed {cv.get('seed')}. "
            + tuning
            + "Imputation, encoding, scaling, any learned factor scoring, feature selection and PCA were fitted within training folds. "
            "Predictor sets and dummy baselines shared outer splits. "
            f"Primary metric: {s.get('primary_metric')}. Permutations: {s.get('n_permutations', 0)}, "
            f"scheme {s.get('permutation_scheme')}, exchangeability confirmed {s.get('exchangeability_confirmed', False)}. "
            f"Bootstrap repetitions: {s.get('bootstrap_iterations', 0)}, confidence level {s.get('confidence')}. "
            f"Multiplicity correction: {s.get('correction')} within '{s.get('correction_family')}'. "
            "Recorded diagnostics specify the uncertainty target and averaging conventions."
        )
    if kind == "prediction_experiment":
        outcomes = result.results.get("outcomes_completed", len(s.get("outcomes", [])))
        return (
            f"The prediction experiment evaluated {outcomes} recorded outcome(s) using the same declared "
            f"{s.get('validation_scheme', s.get('evaluation_mode', 'validation'))} design. Each outcome retains "
            "its matched predictor-set and dummy-baseline rows, eligible sample size, fold evidence and saved "
            "uncertainty or permutation evidence where it was genuinely computed. Cross-validation variability "
            "is descriptive and is not labelled as a confidence interval or significance test."
        )
    return "This result uses the recorded package configuration below. No additional analysis method has been inferred."


def _value(value):
    if value is None or value is pd.NA:
        return "Not available"
    if isinstance(value, (float, np.floating)):
        return format(value, ".6g") if math.isfinite(value) else "Not available"
    return str(value)


def scalar_results(values, prefix=""):
    rows = []
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if value is None or isinstance(value, (str, bool, int, float, np.number)):
            rows.append({"result": name, "value": _value(value)})
        elif isinstance(value, dict):
            rows.extend(scalar_results(value, name))
    return rows


def _md(value):
    value = escape(_value(value), quote=False).replace("\n", " ")
    for character in ("\\", "|", "`", "*", "_", "[", "]", "#"):
        value = value.replace(character, "\\" + character)
    return value


def markdown_table(table, max_rows=200):
    visible = table if max_rows is None else table.head(max_rows)
    columns = ["row", *visible.columns]
    rows = [
        "| " + " | ".join(_md(c) for c in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    rows.extend(
        "| " + " | ".join(_md(v) for v in [index, *row]) + " |" for index, row in visible.iterrows()
    )
    if len(visible) < len(table):
        rows.append(
            f"\nDisplayed {len(visible)} of {len(table)} rows; the bundle contains the complete CSV table."
        )
    return "\n".join(rows)
