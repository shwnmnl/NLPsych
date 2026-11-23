"""Streamlit orchestration for the package-first Measures workspace."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
from nlpsych_app.state.widgets import st

from nlpsych.measures import (ScaleSpec, apply_factor_scores, apply_scale, assess_factor_structure,
                              exploratory_factor_analysis, infer_item_types, prepare_items)
from nlpsych.shared import configuration_hash, dataframe_hash, json_safe
from nlpsych_app.components import (diagnostics_panel, full_controls, hidden_controls_notice,
                                    retained_control, section_header)
from nlpsych_app.components import tab_strip


def _numeric(project):
    return project.frame.select_dtypes(include="number").columns.tolist()


def _default_item_range(frame: pd.DataFrame, item: str) -> tuple[float, float]:
    observed = pd.to_numeric(frame[item], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if observed.empty:
        return 0.0, 4.0
    lower, upper = float(observed.min()), float(observed.max())
    if lower >= 1 and upper <= 5 and np.allclose(observed, np.rint(observed)):
        return 1.0, 5.0
    if lower >= 0 and upper <= 4 and np.allclose(observed, np.rint(observed)):
        return 0.0, 4.0
    return float(np.floor(lower)), float(np.ceil(upper))


def _current(project, result):
    try:
        return dataframe_hash(project.frame[list(result.inputs)]) == result.provenance.get("input_hash")
    except KeyError:
        return False


def _save(project, result, key, default):
    name = st.text_input("Analysis name", default, key=f"{key}_save_name",
                         help="Name used for saved analyses, reports, and replay manifests.")
    if st.button("Save to report", key=f"{key}_save", disabled=not _current(project, result),
                 help="Save this result with its settings, diagnostics, and input fingerprints for reports."):
        try:
            project.save_analysis(result, name)
            st.success("Saved to project history and available for reporting.")
        except ValueError as exc:
            st.error(str(exc))
    with st.expander("Recorded configuration"):
        st.json(json_safe(result.settings), expanded=False)


def _scales(project):
    setup, results, diagnostics = st.container(), st.container(), st.container()
    with setup:
        st.markdown("**Define scoring**")
        names = list(project.scale_specs)
        if names:
            editing = st.selectbox("Scoring specification", ["Create a scale", *names], key="measures_edit",
                                   help="Create a new scoring rule or edit a saved scoring specification.")
        else:
            editing = "Create a scale"
        initial = ScaleSpec.from_dict(project.scale_specs[editing]) if editing in names else None
        prefix = "measure_scale_" + editing
        family_names = list(project.confirmed_item_families)
        family = st.selectbox("Item family", ["Select items manually", *family_names], key=prefix + "family",
                              help="Use a questionnaire family confirmed in Data, or manually choose numeric item columns.")
        defaults = list(initial.items) if initial else list(project.confirmed_item_families.get(family, ()))
        candidates = _numeric(project)
        selected = st.multiselect("Questionnaire items", candidates, default=[c for c in defaults if c in candidates],
                                  key=prefix + "items_" + family,
                                  help="Numeric item variables included in the total score and optional subscales.")
        name = st.text_input("Scale variable name", initial.name if initial else "scale_score", key=prefix + "name",
                             help="Output variable name to add to the project when scoring is applied.")
        scoring = st.radio("Scoring", ["mean", "sum"], index=int(initial is not None and initial.scoring == "sum"),
                           horizontal=True, key=prefix + "scoring",
                           help="Mean scores average observed items; sum scores add observed items and can optionally be prorated.")
        if selected:
            st.caption("Declare response bounds and reversals. Out-of-range responses stop scoring.")
            ranges = pd.DataFrame([{"item": item,
                                    "minimum": float(initial.item_ranges.get(item, (initial.minimum, initial.maximum))[0]) if initial else _default_item_range(project.frame, item)[0],
                                    "maximum": float(initial.item_ranges.get(item, (initial.minimum, initial.maximum))[1]) if initial else _default_item_range(project.frame, item)[1],
                                    "reverse": item in initial.reverse_items if initial else False} for item in selected])
            ranges = st.data_editor(ranges, hide_index=True, disabled=["item"], key=prefix + "ranges_" + configuration_hash(selected))
        else:
            ranges = pd.DataFrame(columns=["item", "minimum", "maximum", "reverse"])
        defaults = {
            prefix + "missing": float(initial.max_missing_fraction) if initial else 0.0,
            prefix + "prorate": bool(initial and initial.prorate),
            prefix + "multiply": float(initial.multiplier) if initial else 1.0,
            prefix + "offset": float(initial.offset) if initial else 0.0,
        }
        missing = retained_control(project, prefix + "missing", defaults[prefix + "missing"])
        prorate = retained_control(project, prefix + "prorate", defaults[prefix + "prorate"])
        multiplier = retained_control(project, prefix + "multiply", defaults[prefix + "multiply"])
        offset = retained_control(project, prefix + "offset", defaults[prefix + "offset"])
        subscale_mapping = dict(initial.subscales) if initial else {}
        subscale_issue = None
        if full_controls():
            with st.expander("Full scoring controls"):
                missing = st.number_input("Maximum missing fraction per scale or subscale", min_value=0.0, max_value=0.99,
                                          value=defaults[prefix + "missing"], step=0.05, key=prefix + "missing",
                                          help="Largest fraction of selected items that may be missing before a score is set to missing.")
                st.caption("The permitted number of missing items is rounded down. All-missing rows remain unscored.")
                prorate = st.checkbox("Prorate sums: observed mean × full item count", value=defaults[prefix + "prorate"],
                                      disabled=scoring == "mean", key=prefix + "prorate",
                                      help="For sum scores with allowed missingness, estimate the full sum from the observed item mean.")
                example_items = selected[:min(2, len(selected))] or ["items_1", "items_2"]
                raw_subscales = st.text_area(
                    "Subscales as JSON", value=json.dumps(initial.subscales, indent=2) if initial and initial.subscales else "",
                    key=prefix + "subscales", placeholder=json.dumps({"anxiety": example_items}, indent=2),
                    help="Optional JSON object such as {\"anxiety\": [\"items_1\", \"items_2\"]}. The ghost example shows the required format.",
                )
                multiplier = st.number_input("Final score multiplier", value=defaults[prefix + "multiply"], key=prefix + "multiply",
                                             help="Multiply each final total and subscale score by this value after scoring.")
                offset = st.number_input("Final score offset", value=defaults[prefix + "offset"], key=prefix + "offset",
                                         help="Add this value after applying the score multiplier.")
            try:
                subscale_mapping = json.loads(raw_subscales) if raw_subscales.strip() else {}
            except json.JSONDecodeError as error:
                subscale_mapping = {}
                subscale_issue = f"Subscale JSON is invalid: {error.msg}."
        else:
            hidden_controls_notice(project, defaults)
            with st.expander("Optional subscales"):
                st.caption("Define named subsets when the questionnaire has established subscales.")
                existing = list(subscale_mapping.items())
                count = st.number_input("Number of subscales", 0, 20, len(existing), key=prefix + "subscale_count",
                                        help="Add one row of controls for each established subscale.")
                subscale_mapping = {}
                for index in range(int(count)):
                    initial_name, initial_items = existing[index] if index < len(existing) else ("", [])
                    left_sub, right_sub = st.columns([1, 2])
                    sub_name = left_sub.text_input("Subscale name", initial_name, key=f"{prefix}subscale_name_{index}",
                                                   placeholder="anxiety", help="Output name for this subscale.")
                    sub_items = right_sub.multiselect("Items", selected, default=[item for item in initial_items if item in selected],
                                                      key=f"{prefix}subscale_items_{index}",
                                                      help="Items belonging to this subscale.")
                    if sub_name.strip():
                        subscale_mapping[sub_name.strip()] = sub_items
        candidate, issue = None, subscale_issue
        try:
            candidate = ScaleSpec(name=name, items=tuple(selected),
                                  item_ranges={r["item"]: (float(r["minimum"]), float(r["maximum"])) for r in ranges.to_dict("records")},
                                  reverse_items=tuple(ranges.loc[ranges["reverse"].astype(bool), "item"]),
                                  scoring=scoring, max_missing_fraction=missing, prorate=prorate and scoring == "sum",
                                  subscales=subscale_mapping,
                                  multiplier=multiplier, offset=offset)
        except (ValueError, TypeError, AttributeError) as exc:
            issue = str(exc)
        if st.button("Compute scores", key=prefix + "preview",
                     help="Validate the scoring rules and add the resulting scale and subscale variables to working data."):
            if issue:
                st.error(issue)
            else:
                try:
                    result = apply_scale(project, candidate,
                                         replace=editing in names and candidate.name == editing)
                    project.configurations["measures.scale_preview"] = result
                    st.success("Scores were computed and added to working data.")
                except ValueError as exc:
                    st.error(str(exc))
    result = project.configurations.get("measures.scale_preview")
    with results:
        st.markdown("**Scored variables**")
        if result is None:
            st.info("Select items and compute their scores to continue.")
        else:
            matching = candidate is not None and configuration_hash(candidate.to_dict()) == configuration_hash(result.settings)
            current = _current(project, result)
            if not matching or not current:
                st.warning("These scores reflect a previous configuration or dataset. Compute again to use the current settings.")
            applied = [column for column in result.tables["scores"]
                       if column in project.derived_variables
                       and project.derived_variables[column].definition.get("scale_name") == result.settings.get("name")]
            if applied:
                st.success(f"Available in working data: {', '.join(applied)}")
            else:
                st.info("These computed variables have been removed from working data. Compute again to restore them.")
            st.dataframe(result.tables["scores"].head(100), width="stretch")
            st.dataframe(result.tables["score_distributions"], width="stretch")
            rules_json = json.dumps(json_safe(result.settings), indent=2)
            st.text_area("Copy scoring rules", rules_json, height=180, key="measure_rules_text",
                         help="Copy-ready JSON representation of the scoring rule used for this preview.")
            plot_variable = st.selectbox("Score distribution", list(result.tables["scores"]), key="measure_score_plot",
                                         help="Choose the score or subscale to plot.")
            with st.expander("Appearance"):
                bins = st.slider("Histogram bins", 5, 80, 25, key="measure_score_bins",
                                 help="Number of bins used in the score histogram.")
            st.plotly_chart(px.histogram(result.tables["scores"], x=plot_variable, nbins=bins,
                                          template="plotly_white"), width="stretch")
            analysis_name = st.text_input("Saved result name", f"Scoring · {result.settings.get('name', 'scale')}",
                                          key="measure_scale_result_name",
                                          help="Name for the scoring result in the Project workspace and reports.")
            if st.button("Save to report", disabled=not matching or not current or not analysis_name.strip(),
                         key="measure_apply", help="Save this scoring result and its method details for reporting."):
                try:
                    project.save_analysis(result, analysis_name)
                    st.success("The scoring result is saved and available in Report.")
                except ValueError as exc:
                    st.error(str(exc))
            with st.expander("Manage scored variables"):
                st.caption("Scales and subscales enter working data automatically. Remove any outputs you do not want to reuse.")
                remove = st.multiselect("Variables to remove", applied, key="measure_scale_remove",
                                        help="Remove selected scored variables from working data. The scoring specification remains available.")
                if st.button("Remove selected variables", key="measure_scale_remove_button", disabled=not remove,
                             help="Remove these variables and invalidate analyses that depend on them."):
                    for column in remove:
                        project.remove_derived(column)
                    st.success("Selected scored variables were removed from working data.")
                    st.rerun()
            st.download_button("Export scoring rules", rules_json,
                               "scoring_rules.json", "application/json", key="measure_rules_download",
                               help="Download the scoring rule JSON for documentation or reuse.")
            st.download_button("Export scored data", result.tables["scores"].to_csv(index=True),
                               "scored_data.csv", "text/csv", key="measure_scores_download",
                               help="Download only the newly scored total and subscale variables.")
            if current:
                st.download_button("Export dataset with scored variables", project.frame.to_csv(index=True),
                                   "dataset_with_scores.csv", "text/csv", key="measure_combined_download",
                                   help="Download the current working dataset, including scored variables that have not been removed.")
    with diagnostics:
        if result:
            with st.expander("Scoring checks and method", expanded=any(d.severity in {"warning", "error"} for d in result.diagnostics)):
                diagnostics_panel(result.diagnostics)
                st.caption("Reverse coding precedes missingness and aggregation. Transformations apply after scoring. "
                           "Allowed missingness is evaluated separately for each subscale.")


def _item_source(project, key):
    families = {f"Confirmed family · {name}": tuple(items)
                for name, items in project.confirmed_item_families.items()}
    specifications = {f"Scoring specification · {name}": name for name in project.scale_specs}
    options = [*families, "Choose items manually", *specifications]
    source = st.selectbox("Items and coding", options, key=key + "source",
                          help="Start with a questionnaire family confirmed in Data, choose columns manually, or reuse a saved scale's bounds and reverse coding.")
    specification_name = specifications.get(source)
    spec = ScaleSpec.from_dict(project.scale_specs[specification_name]) if specification_name else None
    if source in families:
        items = list(families[source])
        st.caption(f"Using {len(items)} items from {source.removeprefix('Confirmed family · ')}.")
    elif spec:
        items = list(spec.items)
    else:
        items = st.multiselect("Items", _numeric(project), key=key + "items",
                               help="Numeric item variables included in this measurement analysis.")
    if spec:
        st.caption(f"Uses {len(items)} items with the saved range and reverse-coding rules for {specification_name}. "
                   "Sum/mean scoring and missingness allowances do not impute item responses.")
        subset = st.selectbox("Item set", [specification_name, *spec.subscales], key=key + "subset",
                              help="Analyze the full saved item set or one saved subscale.")
        if subset in spec.subscales:
            items = list(spec.subscales[subset])
            value = spec.to_dict()
            value.update(items=items, subscales={}, reverse_items=[c for c in spec.reverse_items if c in items],
                         item_ranges={c: v for c, v in spec.item_ranges.items() if c in items})
            spec = ScaleSpec.from_dict(value)
    return items, spec


def _efa(project):
    st.markdown("**1. Check the dimensionality**")
    st.caption("Choose the items once. NLPsych checks their coding, correlation structure, and plausible factor counts.")
    items, spec = _item_source(project, "efa_")
    frame = prepare_items(project.frame, spec) if spec and items else project.frame
    inferred_types = infer_item_types(frame[list(items)]) if items else {}

    correlation_labels = {
        "Automatic (recommended)": "auto", "Heterogeneous": "heterogeneous",
        "Pearson": "pearson", "Spearman": "spearman",
    }
    correlation_label = "Automatic (recommended)"
    item_types = inferred_types
    iterations, percentile, seed = 200, 0.95, 42
    rotation, extraction, score_method = "oblimin", "pa", "regression"
    cross_cutoff, maxiter, score_prefix = 0.3, 500, "efa"
    advanced_defaults = {
        "efa_correlation": "auto", "efa_iterations": iterations, "efa_percentile": percentile,
        "efa_seed": seed, "efa_rotation": rotation, "efa_extraction": extraction,
        "efa_scoring": score_method, "efa_cross": cross_cutoff, "efa_maxiter": maxiter,
        "efa_score_prefix": score_prefix,
    }
    if full_controls():
        with st.expander("Advanced method overrides"):
            correlation_label = st.selectbox(
                "Correlation handling", list(correlation_labels), key="efa_correlation",
                help="Automatic uses polychoric correlations between ordinal items, polyserial correlations between ordinal and continuous items, and Pearson correlations between continuous items.",
            )
            if items and correlation_labels[correlation_label] in {"auto", "heterogeneous"}:
                type_table = pd.DataFrame({"item": items, "type": [inferred_types[item] for item in items]})
                st.caption("Automatic typing treats variables with two through seven observed levels as ordinal. Override only when the measurement scale warrants it.")
                type_table = st.data_editor(
                    type_table, hide_index=True, disabled=["item"], key="efa_item_types_" + configuration_hash(items),
                    column_config={"type": st.column_config.SelectboxColumn(options=["ordinal", "continuous"], required=True)},
                )
                item_types = dict(zip(type_table["item"], type_table["type"]))
            iterations = st.number_input("Parallel-analysis permutations", 20, 2000, iterations, 20, key="efa_iterations",
                                         help="Number of independently permuted datasets used to estimate null eigenvalues.")
            percentile = st.number_input("Parallel-analysis null percentile", 0.5, 0.99, percentile, 0.01,
                                         key="efa_percentile", help="Null eigenvalue quantile used as the retention line.")
            seed = st.number_input("Random seed", 0, 2147483647, seed, key="efa_seed",
                                   help="Makes parallel analysis reproducible.")
            rotation = st.selectbox("Rotation", ["oblimin", "varimax", "quartimax", "none"], key="efa_rotation",
                                    help="Oblimin allows psychological factors to correlate and is the default.")
            extraction = st.selectbox("Extraction", ["pa", "ml"],
                                      format_func=lambda value: {"pa": "Principal axis", "ml": "Gaussian maximum likelihood"}[value],
                                      key="efa_extraction", help="Principal axis supports every correlation mode. Gaussian maximum likelihood requires Pearson correlations.")
            score_method = st.selectbox("Factor-score estimation", ["regression", "bartlett", "none"], key="efa_scoring",
                                        help="Regression scores are added to working data automatically when the solution is admissible.")
            cross_cutoff = st.number_input("Cross-loading cutoff", 0.01, 1.0, cross_cutoff, 0.05, key="efa_cross",
                                           help="Loading magnitude used to flag items associated with multiple factors.")
            maxiter = st.number_input("Estimator iteration limit", 50, 5000, maxiter, 50, key="efa_maxiter",
                                      help="Maximum iterations allowed before non-convergence is reported.")
            score_prefix = st.text_input("Factor-score variable prefix", score_prefix, key="efa_score_prefix",
                                         help="Prefix used for factor-score variables added automatically to working data.")
    else:
        hidden_controls_notice(project, advanced_defaults)
    correlation = correlation_labels[correlation_label]

    if st.button("Assess dimensionality", key="efa_assess",
                 help="Run item checks, a scree analysis, parallel analysis, MAP, and KMO before fitting factors."):
        try:
            with st.spinner("Assessing dimensionality…"):
                assessment = assess_factor_structure(
                    frame, items, correlation=correlation, item_types=item_types,
                    parallel_iterations=int(iterations), parallel_percentile=float(percentile), seed=int(seed),
                )
                assessment.settings["scoring_spec"] = spec.to_dict() if spec else None
                assessment.provenance["input_hash"] = dataframe_hash(project.frame[list(items)])
                project.configurations["measures.efa_assessment"] = assessment
        except (ValueError, ArithmeticError) as exc:
            st.error(str(exc))

    assessment = project.configurations.get("measures.efa_assessment")
    assessment_matches = bool(
        assessment and tuple(items) == tuple(assessment.inputs)
        and assessment.settings.get("correlation") == correlation
        and assessment.settings.get("item_types") == item_types and _current(project, assessment)
    )
    if not assessment:
        st.info("Assess dimensionality to receive a factor-count recommendation and unlock the candidate solution.")
        return
    if not assessment_matches:
        st.warning("The items, coding, method, or data changed. Assess dimensionality again before fitting a solution.")

    values = assessment.results
    sample_col, kmo_col, pa_col, map_col = st.columns(4)
    sample_col.metric("Complete observations", values["n_complete"])
    kmo_col.metric("Overall KMO", f"{values['kmo']:.3f}")
    pa_col.metric("Parallel analysis", values["parallel_components"])
    map_col.metric("MAP", values["map_components"])
    retention = assessment.tables["parallel_analysis"]
    st.plotly_chart(px.line(retention, x="component",
                            y=["observed_eigenvalue", "null_percentile", "null_mean"], markers=True,
                            template="plotly_white", title="How many dimensions are supported?"), width="stretch")
    suggested = values["parallel_components"] or values["map_components"] or 1
    types = assessment.settings.get("item_types", {})
    ordinal_count = sum(value == "ordinal" for value in types.values())
    continuous_count = sum(value == "continuous" for value in types.values())
    method = assessment.settings.get("correlation_used", assessment.settings.get("correlation"))
    pair_counts = assessment.tables["correlation_types"].where(
        np.tril(np.ones(assessment.tables["correlation_types"].shape), k=-1).astype(bool)
    ).stack().value_counts().to_dict()
    pair_summary = ", ".join(f"{count} {name.lower()}" for name, count in pair_counts.items())
    method_sentence = (f"NLPsych identified {ordinal_count} ordinal/binary and {continuous_count} continuous item(s) "
                       f"and used a heterogeneous matrix ({pair_summary})." if method == "heterogeneous" else
                       f"NLPsych used {method.title()} correlations for these items.")
    st.info(f"{method_sentence} Parallel analysis suggests {values['parallel_components']} dimension(s), and MAP suggests "
            f"{values['map_components']}. Begin with {suggested} factor(s), then inspect an adjacent solution if the loading pattern is unclear.")
    if not assessment.tables["raw_correlations"].equals(assessment.tables["correlations"]):
        st.warning("The pairwise heterogeneous matrix required a positive-definite adjustment before factor extraction. "
                   "The raw matrix and adjustment details remain available below.")
    with st.expander("Assessment checks and technical tables"):
        diagnostics_panel(assessment.diagnostics)
        st.dataframe(assessment.tables["item_types"], width="stretch")
        st.dataframe(assessment.tables["correlation_types"], width="stretch")
        st.dataframe(assessment.tables["correlations"], width="stretch")
        if not assessment.tables["raw_correlations"].equals(assessment.tables["correlations"]):
            st.caption("Raw pairwise matrix before the recorded positive-definite adjustment")
            st.dataframe(assessment.tables["raw_correlations"], width="stretch")
        st.dataframe(assessment.tables["item_kmo"], width="stretch")
        st.dataframe(assessment.tables["map"], width="stretch")
        st.dataframe(assessment.tables["missingness"], width="stretch")

    st.markdown("**2. Inspect a factor solution**")
    p = len(items)
    factor_options = [count for count in range(1, p) if ((p - count) ** 2 - (p + count)) // 2 >= 0]
    if not factor_options:
        st.warning("This item set does not support an identified common-factor solution.")
        return
    suggested = min(factor_options, key=lambda value: abs(value - int(suggested)))
    n_factors = st.selectbox("Factors to inspect", factor_options, index=factor_options.index(suggested), key="efa_factors",
                             help="The recommended starting value comes from the dimensionality checks above. Nearby solutions can still be informative.")
    if st.button("Fit factor solution", key="efa_run", disabled=not assessment_matches,
                 help="Fit the selected solution and add valid row-level factor scores to working data automatically."):
        try:
            with st.spinner("Fitting the factor solution…"):
                result = exploratory_factor_analysis(
                    frame, items, n_factors=int(n_factors), correlation=correlation, item_types=item_types,
                    extraction=extraction, rotation=rotation, score_method=score_method,
                    parallel_iterations=0, seed=int(seed), cross_loading_cutoff=float(cross_cutoff), maxiter=int(maxiter),
                )
                result.settings["scoring_spec"] = spec.to_dict() if spec else None
                result.provenance["input_hash"] = dataframe_hash(project.frame[list(items)])
                project.configurations["measures.efa"] = result
                if "factor_scores" in result.tables:
                    replace = any(variable.kind == "factor_score" and
                                  (variable.definition.get("factor_score_set") == score_prefix or
                                   (not variable.definition.get("factor_score_set") and name.startswith(score_prefix + "_")))
                                  for name, variable in project.derived_variables.items())
                    outputs = apply_factor_scores(project, result, prefix=score_prefix, replace=replace)
                    st.success(f"Factor solution fitted. Working data now includes {', '.join(outputs)}.")
                else:
                    st.warning("The solution was fitted, but factor scores were withheld because its checks did not pass.")
        except (ValueError, ArithmeticError) as exc:
            st.error(str(exc))

    result = project.configurations.get("measures.efa")
    if not result:
        st.caption("Fit the suggested solution to see the loading pattern and reusable factor scores.")
        return
    solution_matches = bool(
        _current(project, result) and tuple(result.inputs) == tuple(items)
        and result.settings.get("correlation") == correlation
        and result.settings.get("item_types") == item_types
        and result.settings.get("n_factors") == int(n_factors)
        and result.settings.get("rotation") == rotation and result.settings.get("extraction") == extraction
    )
    if not solution_matches:
        st.warning("These results reflect a previous candidate or dataset. Fit the current candidate before saving it.")
    st.markdown("**Factor pattern**")
    fit_col, residual_col, state_col = st.columns(3)
    fit_col.metric("Factors", result.results["n_factors"])
    residual_col.metric("Residual RMSR", f"{result.results['rmsr_off_diagonal']:.3f}")
    state_col.metric("Solution", "Usable" if result.results["converged"] and result.results["admissible"] else "Review required")
    st.plotly_chart(px.imshow(result.tables["loadings"], color_continuous_scale="RdBu_r",
                              color_continuous_midpoint=0, text_auto=".2f", title="Pattern loadings"), width="stretch")
    st.caption("Larger absolute loadings show which items define each candidate factor. Factor signs and order are arbitrary.")
    with st.expander("Loadings, item checks, and technical matrices"):
        diagnostics_panel(result.diagnostics)
        st.caption("Pattern loadings")
        st.dataframe(result.tables["loadings"], width="stretch")
        st.caption("Item diagnostics")
        st.dataframe(result.tables["item_diagnostics"], width="stretch")
        st.caption("Factor relationships")
        st.dataframe(result.tables["factor_correlations"], width="stretch")
        st.caption("Residual correlations")
        st.dataframe(result.tables["residual_correlations"], width="stretch")
    if "factor_scores" in result.tables:
        score_names = [name for name, variable in project.derived_variables.items()
                       if variable.kind == "factor_score" and variable.definition.get("factor_score_set") == score_prefix]
        if score_names:
            st.success(f"Available in working data: {', '.join(score_names)}")
        with st.expander("Manage factor scores"):
            remove = st.multiselect("Factor scores to remove", score_names, key="efa_remove_scores",
                                    help="Remove selected factor scores from working data while retaining this fitted solution.")
            if st.button("Remove selected scores", key="efa_remove_scores_button", disabled=not remove,
                         help="Remove these variables and invalidate analyses that use them."):
                for column in remove:
                    project.remove_derived(column)
                st.success("Selected factor scores were removed from working data.")
                st.rerun()
            st.download_button("Export factor scores", result.tables["factor_scores"].to_csv(), "factor_scores.csv",
                               "text/csv", key="efa_score_download", help="Download row-level factor scores as CSV.")
    _save(project, result, "efa", f"{result.results['n_factors']}-factor solution")


def render(project):
    section_header("Measures", "Score questionnaires and explore the dimensional structure of item sets.")
    if project.dataset is None:
        st.info("Upload a dataset in Data to begin defining measures.")
        return
    scales = [name for name, variable in project.derived_variables.items() if variable.kind == "scale"]
    if scales and len(scales) > 1:
        with st.expander("Opportunities from the study structure"):
            if len(scales) > 1:
                st.caption("Multiple scored variables support exploratory association matrices. Associations alone do not establish convergent or discriminant validity.")
                def explore_associations():
                    st.session_state["workspace_navigation"] = "Data"
                    st.session_state["data_plot_kind"] = "Correlation"
                    st.session_state["data_corr_columns"] = scales
                st.button("Explore associations between scores", key="measures_associations", on_click=explore_associations,
                          help="Jump to Data Plots with scored variables selected for correlation plotting.")
            if project.group_columns:
                st.caption("Group comparisons of measurement require explicit invariance models; differences between group correlations alone do not establish invariance.")
    st.caption("Applied questionnaire scores and factor scores join the shared working data. They can be explored, exported, "
               "or selected later as Modeling outcomes or predictors alongside saved text representations.")
    view = tab_strip(["Scale builder", "Exploratory factors"], key="measures_view", default="Scale builder",
                     project=project, help="Create questionnaire scores or explore an item's common-factor structure.")
    if view == "Scale builder":
        _scales(project)
    else:
        _efa(project)
