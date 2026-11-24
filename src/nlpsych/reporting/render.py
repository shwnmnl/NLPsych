"""Factual reports from structured results; the V1 report module stays separate."""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import asdict
from html import escape
from io import BytesIO

import numpy as np
import pandas as pd

from nlpsych.shared import json_safe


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


def _entry_for_config(project, config):
    return project.analyses.get(config.get("analysis_id")) if config else None


def _table_artifact_path(entry, name):
    if entry is None:
        return None
    from .manifest import safe_artifact_name

    return (
        "analyses/" + safe_artifact_name(entry.id) + "/tables/" + safe_artifact_name(name) + ".csv"
    )


def _figure_artifact_path(entry, name, figure):
    if entry is None:
        return None
    from .manifest import safe_artifact_name

    extension = (
        ".html"
        if hasattr(figure, "to_plotly_json")
        else ".png"
        if hasattr(figure, "savefig")
        else None
    )
    if extension is None:
        return None
    return (
        "analyses/"
        + safe_artifact_name(entry.id)
        + "/figures/"
        + safe_artifact_name(name)
        + extension
    )


def _sections(project):
    entries = selected_analyses(project)
    audit = project.audit
    sections = []
    if audit is not None:
        audit_review_table = pd.DataFrame(
            [
                {
                    "finding": key,
                    "status": review.status,
                    "note": review.note,
                    "fingerprint": review.fingerprint,
                }
                for key, review in project.audit_reviews.items()
            ]
        )
        language_table = pd.DataFrame(
            [
                {"variable": name, **asdict(assignment)}
                for name, assignment in project.text_languages.items()
            ]
        )
        family_table = pd.DataFrame(
            [
                {
                    "family": name,
                    "items": ", ".join(columns),
                    "decision": project.item_family_decisions.get(name, "accepted"),
                }
                for name, columns in project.confirmed_item_families.items()
            ]
        )
        sections.append(
            (
                "Dataset",
                f"The dataset contains {audit.observations} observations and {audit.variables} uploaded variables; "
                f"{audit.duplicate_rows} rows exactly duplicate an earlier row. Variable roles include detected and user-confirmed decisions.",
                {
                    "Variables and missingness": audit.columns,
                    "Variable roles": pd.DataFrame(
                        [
                            {
                                "variable": name,
                                "role": role.role,
                                "detected_role": role.detected_role,
                                "status": role.status,
                            }
                            for name, role in project.roles.items()
                        ]
                    ),
                    **(
                        {"Confirmed questionnaire families": family_table}
                        if not family_table.empty
                        else {}
                    ),
                    **(
                        {"Text language assignments": language_table}
                        if not language_table.empty
                        else {}
                    ),
                    **(
                        {"Audit review responses": audit_review_table}
                        if not audit_review_table.empty
                        else {}
                    ),
                },
                audit.diagnostics,
                {},
            )
        )
        numeric = project.frame.select_dtypes(include="number")
        if len(numeric.columns):
            sections.append(
                (
                    "Descriptive statistics",
                    "Count, mean, sample standard deviation, minimum, quartiles and maximum "
                    "describe available numeric responses. Derived scores and text counts are included where present.",
                    {"Numeric descriptives": numeric.describe().T},
                    [],
                    {},
                )
            )
    if project.scale_specs:
        sections.append(
            (
                "Scoring specifications",
                "The following saved rules define observed questionnaire composites.",
                {},
                [],
                project.scale_specs,
            )
        )
    for entry in entries:
        result = entry.result
        tables = {"Main results": pd.DataFrame(scalar_results(result.results)), **result.tables}
        prose = methods_text(result)
        if getattr(entry, "researcher_note", ""):
            prose += " Researcher-authored note: " + entry.researcher_note
        sections.append(
            (
                entry.name,
                prose,
                tables,
                result.diagnostics,
                {
                    "analysis_id": entry.id,
                    "analysis_type": result.analysis_type,
                    "inputs": result.inputs,
                    "settings": result.settings,
                    "provenance": result.provenance,
                },
            )
        )
    excluded = [
        entry for entry in project.analyses.values() if entry.include_in_report and entry.stale
    ]
    if excluded:
        sections.append(
            (
                "Stale analyses excluded",
                "The following selected analyses were excluded because their dependencies changed.",
                {
                    "Exclusions": pd.DataFrame(
                        [{"name": e.name, "id": e.id, "reason": e.stale_reason} for e in excluded]
                    )
                },
                [],
                {},
            )
        )
    return sections


def render_markdown(
    project,
    *,
    max_table_rows=200,
    inline_tables=True,
    inline_figures=True,
    table_placement="inline",
):
    output = [
        f"# {_md(project.name)}",
        "Generated from recorded NLPsych analysis objects. Scientific interpretation remains the researcher's responsibility.",
    ]
    appendix = []
    for title, prose, tables, diagnostics, config in _sections(project):
        output.extend([f"## {_md(title)}", _md(prose)])
        entry = _entry_for_config(project, config)
        scalar = tables.get("Main results")
        if isinstance(scalar, pd.DataFrame) and len(scalar.columns):
            output.extend(["### Key results", markdown_table(scalar, max_table_rows)])
        if entry and entry.result.figures and inline_figures:
            output.append("### Figures")
            for name, figure in entry.result.figures.items():
                path = _figure_artifact_path(entry, name, figure)
                if path:
                    output.append(
                        f"[{_md(name)}]({path}) (companion artifact in the reproducibility bundle)"
                    )
        renderable_tables = [
            (name, table)
            for name, table in tables.items()
            if name != "Main results" and isinstance(table, pd.DataFrame) and len(table.columns)
        ]
        if inline_tables and table_placement == "inline":
            for name, table in renderable_tables:
                output.extend([f"### {_md(name)}", markdown_table(table, max_table_rows)])
        elif renderable_tables:
            output.append("### Tables")
            for name, table in renderable_tables:
                path = _table_artifact_path(entry, name)
                if path:
                    output.append(f"- [{_md(name)}]({path}) ({len(table)} rows)")
                else:
                    output.append(
                        f"- {_md(name)} ({len(table)} rows; available in the reproducibility bundle when exported)"
                    )
                if inline_tables:
                    appendix.extend([(title, name, table)])
        if diagnostics:
            output.append("### Diagnostics")
            output.extend(f"- **{_md(d.severity)}:** {_md(d.message)}" for d in diagnostics)
        if config:
            recorded = json.dumps(json_safe(config), indent=2, ensure_ascii=False)
            fence = "`" * max(
                3, max((len(value) + 1 for value in re.findall(r"`+", recorded)), default=3)
            )
            output.extend(
                [
                    "### Recorded configuration and provenance",
                    fence + "json\n" + recorded + "\n" + fence,
                ]
            )
    if appendix:
        output.append("## Table Appendix")
        for section, name, table in appendix:
            output.extend(
                [f"### {_md(section)} / {_md(name)}", markdown_table(table, max_table_rows)]
            )
    return "\n\n".join(output) + "\n"


def render_html(
    project,
    *,
    max_table_rows=200,
    inline_tables=True,
    inline_figures=True,
    table_placement="inline",
):
    output = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{escape(project.name)}</title>",
        "<style>body{max-width:1100px;margin:3rem auto;padding:0 1.5rem;font:16px/1.6 system-ui;color:#18212b}"
        "h1,h2,h3{line-height:1.25}section{margin:2.5rem 0}table{border-collapse:collapse;font-size:.88rem}"
        "th,td{padding:.35rem .65rem;border-bottom:1px solid #d4dce2;text-align:left}th{background:#f1f4f6}"
        ".table{overflow:auto}.artifacts{padding-left:1.1rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}.diagnostic{border-left:3px solid #768895;padding:.4rem 1rem}"
        "</style></head><body>",
        f"<h1>{escape(project.name)}</h1>",
        "<p>Generated from recorded NLPsych analysis objects. Scientific interpretation remains the researcher's responsibility.</p>",
    ]
    appendix = []
    for title, prose, tables, diagnostics, config in _sections(project):
        output.extend([f"<section><h2>{escape(title)}</h2><p>{escape(prose)}</p>"])
        entry = _entry_for_config(project, config)
        scalar = tables.get("Main results")
        if isinstance(scalar, pd.DataFrame) and len(scalar.columns):
            visible = scalar if max_table_rows is None else scalar.head(max_table_rows)
            output.extend(
                [
                    "<h3>Key results</h3><div class='table'>",
                    visible.to_html(escape=True, float_format=lambda value: _value(value)),
                    "</div>",
                ]
            )
        if entry and inline_figures:
            for name, figure in entry.result.figures.items():
                if hasattr(figure, "to_plotly_json"):
                    import plotly.io as pio

                    document = pio.to_html(figure, full_html=True, include_plotlyjs=True)
                    output.append(
                        f"<h3>{escape(name)}</h3><iframe title='{escape(name, quote=True)}' "
                        f"sandbox='allow-scripts' style='width:100%;height:650px;border:0' srcdoc='{escape(document, quote=True)}'></iframe>"
                    )
                elif hasattr(figure, "savefig"):
                    buffer = BytesIO()
                    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                    output.append(
                        f"<h3>{escape(name)}</h3><img alt='{escape(name, quote=True)}' style='max-width:100%' src='data:image/png;base64,{encoded}'>"
                    )
        renderable_tables = [
            (name, table)
            for name, table in tables.items()
            if name != "Main results" and isinstance(table, pd.DataFrame) and len(table.columns)
        ]
        if inline_tables and table_placement == "inline":
            for name, table in renderable_tables:
                visible = table if max_table_rows is None else table.head(max_table_rows)
                output.extend(
                    [
                        f"<h3>{escape(name)}</h3><div class='table'>",
                        visible.to_html(escape=True, float_format=lambda value: _value(value)),
                        "</div>",
                    ]
                )
                if len(visible) < len(table):
                    output.append(
                        f"<p>Displayed {len(visible)} of {len(table)} rows; the bundle contains the complete CSV table.</p>"
                    )
        elif renderable_tables:
            output.append("<h3>Tables</h3><ul class='artifacts'>")
            for name, table in renderable_tables:
                path = _table_artifact_path(entry, name)
                if path:
                    output.append(
                        f"<li><a href='{escape(path, quote=True)}'>{escape(name)}</a> ({len(table)} rows)</li>"
                    )
                else:
                    output.append(
                        f"<li>{escape(name)} ({len(table)} rows; available in the reproducibility bundle when exported)</li>"
                    )
                if inline_tables:
                    appendix.append((title, name, table))
            output.append("</ul>")
        if diagnostics:
            output.append("<h3>Diagnostics</h3>")
            output.extend(
                f"<p class='diagnostic'><strong>{escape(d.severity)}:</strong> {escape(d.message)}</p>"
                for d in diagnostics
            )
        if config:
            output.append(
                "<details><summary>Recorded configuration and provenance</summary><pre>"
                + escape(json.dumps(json_safe(config), indent=2, ensure_ascii=False))
                + "</pre></details>"
            )
        output.append("</section>")
    if appendix:
        output.append("<section><h2>Table Appendix</h2>")
        for section, name, table in appendix:
            visible = table if max_table_rows is None else table.head(max_table_rows)
            output.extend(
                [
                    f"<h3>{escape(section)} / {escape(name)}</h3><div class='table'>",
                    visible.to_html(escape=True, float_format=lambda value: _value(value)),
                    "</div>",
                ]
            )
            if len(visible) < len(table):
                output.append(
                    f"<p>Displayed {len(visible)} of {len(table)} rows; the bundle contains the complete CSV table.</p>"
                )
        output.append("</section>")
    output.append("</body></html>")
    return "\n".join(output)
