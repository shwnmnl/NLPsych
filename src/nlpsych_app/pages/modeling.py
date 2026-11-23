"""Guided predictor selection, paired validation, and model comparison."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import plotly.express as px
from nlpsych_app.state.widgets import st
from nlpsych.prediction import (CVConfig, ModelConfig, evaluate_prediction, build_predictor_blocks,
                                detect_task, make_splits, PERMUTATION_ASSUMPTIONS)
from nlpsych.shared import configuration_hash, json_safe
from nlpsych_app.components import (diagnostics_panel, full_controls, hidden_controls_notice,
                                    metric_cards, retained_control, section_header)


def render(project):
    section_header("Modeling", "Choose an outcome and predictors, review how generalization will be tested, then compare against honest baselines.")
    _workspace(project)


def _depends_on(project, column, source):
    if column == source:
        return True
    variable = project.derived_variables.get(column)
    return bool(variable and any(_depends_on(project, c, source) for c in variable.inputs))


def _outcome_values(frame, target, task):
    observed = frame[target].notna()
    if pd.api.types.is_numeric_dtype(frame[target]):
        observed &= np.isfinite(frame[target].astype(float))
    series = frame.loc[observed, target]
    if task == "regression":
        return series.to_numpy(dtype=float), observed
    return series.map(str).to_numpy(), observed


def _largest_valid_folds(frame, target, task, scheme, group, requested):
    try:
        y, observed = _outcome_values(frame, target, task)
    except (ValueError, TypeError):
        return None, "Outcome values could not be prepared for validation."
    group = group if group in frame else None
    groups = frame.loc[observed, group].to_numpy() if group else None
    upper = min(20, int(requested), len(y))
    messages = []
    for folds in range(upper, 1, -1):
        try:
            make_splits(y, CVConfig(scheme, folds=folds, repeats=1, inner_folds=2, tune=False), task=task, groups=groups)
            return folds, ""
        except ValueError as error:
            messages.append(str(error))
    return None, messages[-1] if messages else "No valid fold count was found."


def _preflight(frame, target, task, scheme, group, requested_folds, definitions, repeats=1):
    y, observed = _outcome_values(frame, target, task)
    group = group if group in frame else None
    valid_folds, issue = _largest_valid_folds(frame, target, task, scheme, group, requested_folds)
    rows = [{"check": "Outcome", "value": target}, {"check": "Detected task", "value": task},
            {"check": "Generalization target", "value": f"New {group} groups" if group else "New observations"},
            {"check": "Usable observations", "value": len(y)}]
    excluded = int((~observed).sum())
    if excluded:
        rows.append({"check": "Missing/nonfinite outcomes excluded", "value": excluded})
    if task == "classification":
        classes, counts = np.unique(y, return_counts=True)
        rows.append({"check": "Smallest class count", "value": int(counts.min())})
        rows.append({"check": "Classes", "value": ", ".join(f"{label} ({count})" for label, count in zip(classes, counts))})
    if group:
        group_values = frame.loc[observed, group]
        rows.append({"check": "Distinct validation groups", "value": int(group_values.nunique(dropna=True))})
        rows.append({"check": "Smallest group size", "value": int(group_values.value_counts(dropna=False).min())})
    rows.append({"check": "Requested folds", "value": int(requested_folds)})
    rows.append({"check": "Folds that will run", "value": valid_folds or "Unavailable"})
    rows.append({"check": "Predictor sets", "value": len(definitions)})
    for name, definition in definitions.items():
        contents = list(definition.get("variables", []))
        contents += [f"representation:{value}" for value in definition.get("representations", [])]
        rows.append({"check": f"Predictors · {name}", "value": ", ".join(contents) or "None"})
    if valid_folds:
        rows.append({"check": "Estimated outer fits", "value": (len(definitions) + 2) * int(valid_folds) * int(repeats)})
    table = pd.DataFrame(rows)
    table["value"] = table["value"].astype(str)
    return {"valid": valid_folds is not None, "folds": valid_folds, "issue": issue, "table": table}


def _workspace(project):
    frame = project.frame
    options = [c for c in frame if c not in project.text_columns and project.roles[c].role != "exclude"]
    if not options:
        st.info("Select outcome and predictor variables in Data, or create questionnaire scores in Measures.")
        return
    st.markdown("**1. Outcome**")
    target_candidates = [c for c in options if project.roles[c].role == "outcome"]
    target_candidates += [c for c in options if project.roles[c].role == "continuous" and c not in project.derived_variables]
    target = st.selectbox("Outcome", options, index=options.index(target_candidates[0]) if target_candidates else 0,
                          key="prediction_target", help="Variable the model should predict.")
    try:
        detected, note = detect_task(frame[target])
    except ValueError as error:
        st.warning(str(error))
        return
    st.caption(note)
    task = st.selectbox("Outcome task", ["regression", "classification"], index=0 if detected == "regression" else 1,
                        key=f"prediction_task_{target}",
                        help="Regression predicts a numeric value; classification predicts categories or classes.")
    positive = None
    if task == "classification":
        classes = sorted(frame[target].dropna().astype(str).unique())
        st.caption(f"{len(classes)} classes: " + ", ".join(classes[:12]))
        if len(classes) == 2:
            positive = st.selectbox("Positive class for binary metrics", classes, index=1, key=f"prediction_positive_{target}",
                                    help="Class treated as positive for binary discrimination and threshold metrics.")
    group_options = [None] + [c for c in options if c != target]
    default_group = next((c for c in project.group_columns if c in options and c != target), None)
    if st.session_state.get("prediction_group") not in group_options:
        st.session_state["prediction_group"] = default_group
    group = st.selectbox("Participant / validation group", group_options,
                         index=group_options.index(default_group) if default_group in group_options else 0,
                         format_func=lambda c: c or "None", key="prediction_group",
                         help="Optional participant or grouping variable. Grouped validation keeps all rows from a group in the same fold.")
    if project.group_columns and group is None:
        st.warning("The dataset contains possible participant/group identifiers. Select the appropriate group when "
                   "performance should generalize to new participants.")
    representations = {i: saved for i, saved in project.analyses.items()
                       if saved.analysis_type == "representation" and not saved.stale}

    st.markdown("**2. Predictors**")
    predictor_options = [c for c in options if c != target and c != group]
    default_predictors = [c for c in predictor_options if pd.api.types.is_numeric_dtype(frame[c]) and project.roles[c].role not in {"group", "outcome"}]
    if not default_predictors and predictor_options:
        default_predictors = predictor_options[:1]
    variables = st.multiselect("Predictor variables", predictor_options, default=default_predictors[:12],
                               key="prediction_guided_variables",
                               help="Variables used as direct predictors in the default guided predictor set.")
    representation_ids = st.multiselect("Saved representations", list(representations),
                                        format_func=lambda i: representations[i].name, key="prediction_guided_representations",
                                        help="Optional saved embeddings to include as predictor features.")
    definitions = {}
    if variables or representation_ids:
        definitions["Selected predictors"] = {"variables": variables, "representations": representation_ids, "source_aggregation": "mean"}

    selected_saved = [name for name in retained_control(project, "prediction_blocks", []) if name in project.predictor_blocks]
    if full_controls():
        with st.expander("Reusable predictor sets"):
            st.caption("Named predictor sets are useful when comparing theory-driven blocks or reusing the same feature definition.")
            name = st.text_input("Predictor set name", "Study variables", key="predictor_block_name",
                                 help="Name for a reusable predictor-set definition.")
            saved_variables = st.multiselect("Predictor variables for saved set", [c for c in options if c != target and c != group],
                                             key="predictor_block_variables",
                                             help="Direct predictor variables included in this reusable set.")
            saved_representation_ids = st.multiselect("Saved representations for saved set", list(representations),
                                                      format_func=lambda i: representations[i].name, key="predictor_block_representations",
                                                      help="Saved embeddings included in this reusable predictor set.")
            st.caption("Representation vectors are averaged across selected text sources within the original row. Missing vectors are imputed inside training folds.")
            if st.button("Save predictor definition", key="predictor_block_save",
                         help="Save or update this reusable predictor-set definition."):
                if not name.strip() or not (saved_variables or saved_representation_ids):
                    st.warning("Give the predictor set a name and select variables or representations.")
                else:
                    project.predictor_blocks[name.strip()] = {"variables": saved_variables, "representations": saved_representation_ids,
                                                              "source_aggregation": "mean"}
                    st.success("Predictor definition saved. Reusing its name explicitly updates that definition.")
            selected_saved = st.multiselect("Also compare saved predictor sets", list(project.predictor_blocks),
                                            default=list(project.predictor_blocks)[:3], key="prediction_blocks",
                                            help="Reusable predictor sets to compare alongside the guided selection.")
    elif selected_saved:
        st.info("Previously selected reusable predictor sets remain active. Switch to Full controls to edit them.")
    for saved_name in selected_saved:
        definitions[saved_name] = project.predictor_blocks[saved_name]
    if not definitions:
        st.info("Select at least one predictor variable or saved representation. Dummy baselines are included automatically.")
        return
    for name, definition in definitions.items():
        if target in definition.get("variables", []):
            st.error(f"{name} includes the outcome as a predictor. Edit that definition before evaluation.")
            return
        if any(_depends_on(project, column, target) for column in definition.get("variables", [])):
            st.error(f"{name} contains a variable derived from the outcome. Remove it before evaluation.")
            return

    st.markdown("**3. Validation**")
    left, right = st.columns(2)
    with left:
        schemes = ["kfold", "group"] if task == "regression" else ["stratified", "stratified_group", "kfold", "group"]
        recommended = ("group" if task == "regression" else "stratified_group") if group else ("kfold" if task == "regression" else "stratified")
        scheme = st.selectbox("Validation scheme", schemes, index=schemes.index(recommended), key=f"prediction_cv_{task}_{bool(group)}",
                              help="How held-out folds are built for model evaluation.")
        folds = st.number_input("Outer folds", 2, 20, 5, key="prediction_folds",
                                help="Requested number of held-out validation folds. The app will reduce this if the data cannot support it.")
        repeats = st.number_input("Validation repetitions", 1, 20, 1, key="prediction_repeats",
                                  help="Number of independently seeded CV repetitions to average.")
    with right:
        estimators = ["linear", "lasso", "forest"] if task == "regression" else ["linear", "forest", "linear_svc"]
        estimator = st.selectbox("Estimator", estimators, key=f"prediction_estimator_{task}",
                                 help="Predictive model family used inside each training fold.")
        metrics = ["r2", "rmse", "mae", "pearson", "spearman", "mse"] if task == "regression" else ["balanced_accuracy", "accuracy", "f1_macro", "f1_weighted", "brier", "roc_auc" if len(classes) == 2 else "roc_auc_ovr_macro"]
        primary = st.selectbox("Primary comparison metric", metrics, key=f"prediction_metric_{task}",
                               help="Metric used for the main model comparison and optional permutation inference.")
        tune = st.checkbox("Tune inside outer training folds", key="prediction_tune",
                           help="Run hyperparameter tuning inside each outer training fold.")
    advanced_defaults = {"prediction_seed": 42, "prediction_inner": 3, "prediction_scale": True,
                         "prediction_pca": 0, "prediction_select": 0, "prediction_grid": "{}",
                         "prediction_bootstrap": 0, "prediction_confidence": .95,
                         "prediction_nperm": 0, "prediction_correction": "holm"}
    seed = retained_control(project, "prediction_seed", 42)
    inner = retained_control(project, "prediction_inner", 3)
    scale = retained_control(project, "prediction_scale", True)
    pca = retained_control(project, "prediction_pca", 0)
    select_k = retained_control(project, "prediction_select", 0)
    grid_text = retained_control(project, "prediction_grid", "{}")
    bootstrap = retained_control(project, "prediction_bootstrap", 0)
    confidence = retained_control(project, "prediction_confidence", .95)
    n_perm = retained_control(project, "prediction_nperm", 0)
    permutation_scheme = retained_control(project, "prediction_permutation_scheme", None) if n_perm else None
    permutation_block = retained_control(project, "prediction_permutation_block", None) if n_perm else None
    correction = retained_control(project, "prediction_correction", "holm")
    family = retained_control(project, "prediction_family", f"Predictor sets for {target}")
    confirmed = bool(n_perm)
    if full_controls():
        with st.expander("Full modeling controls"):
            seed = st.number_input("Random seed", 0, 2147480000, 42, key="prediction_seed",
                                   help="Seed for CV splits, model components that use randomness, bootstrap, and permutations.")
            inner = st.number_input("Inner folds", 2, 10, 3, key="prediction_inner",
                                    help="Inner CV folds used only when tuning is enabled.")
            scale = st.checkbox("Scale numeric features within training folds", True, key="prediction_scale",
                                help="Standardize numeric features using training-fold statistics only.")
            pca = st.number_input("PCA components (0 disables)", 0, 1000, 0, key="prediction_pca",
                                  help="Optional PCA dimension reduction fitted inside training folds.")
            select_k = st.number_input("Select K features (0 disables)", 0, 10000, 0, key="prediction_select",
                                       help="Optional univariate feature selection fitted inside training folds.")
            grid_text = st.text_area("Parameter grid JSON (empty uses recorded default grid)", "{}", key="prediction_grid",
                                     help="Optional JSON search grid for tuning. Leave {} to use the app's default grid.")
            bootstrap = st.number_input("Conditional prediction bootstrap draws (0 disables)", 0, 5000, 0, key="prediction_bootstrap",
                                        help="Resample held-out predictions to summarize conditional uncertainty without refitting models.")
            confidence = st.slider("Interval confidence level", .80, .99, .95, .01, key="prediction_confidence",
                                   help="Confidence level for conditional prediction bootstrap intervals.")
            n_perm = st.number_input("Permutation draws (0 disables)", 0, 10000, 0, key="prediction_nperm",
                                     help="Number of outcome-label permutations for optional descriptive inference.")
            permutation_scheme, permutation_block = None, None
            if n_perm:
                permutation_scheme = st.selectbox("Permutation scheme", list(PERMUTATION_ASSUMPTIONS), key="prediction_permutation_scheme",
                                                  help="How outcome labels are shuffled for the selected study design.")
                st.warning(PERMUTATION_ASSUMPTIONS[permutation_scheme])
                if permutation_scheme == "within_block":
                    permutation_block = st.selectbox("Permutation block", options, key="prediction_permutation_block",
                                                     help="Block variable within which labels are permuted.")
            correction = st.selectbox("Correction across selected predictor-set tests", ["holm", "bonferroni", "fdr_bh", "none"],
                                      key="prediction_correction",
                                      help="Multiple-testing correction for selected predictor-set permutation p-values.")
            family = st.text_input("Hypothesis family name", f"Predictor sets for {target}", key="prediction_family",
                                   help="Name recorded for the family of model-comparison tests.")
    else:
        hidden_controls_notice(project, advanced_defaults)
        if n_perm:
            st.warning("A previously configured permutation test remains active. Switch to Full controls to review its exchangeability scheme.")
    confirmed = bool(n_perm)
    try:
        grid = json.loads(grid_text)
        if not isinstance(grid, dict):
            raise ValueError("The parameter grid must be a JSON object.")
        model = ModelConfig(estimator, scale, int(pca) or None, int(select_k) or None, parameter_grid=grid)
        matrices = build_predictor_blocks(frame, definitions, representations=representations, derived_variables=project.derived_variables)
    except (ValueError, TypeError, KeyError) as error:
        st.error(str(error))
        return
    preflight = _preflight(frame, target, task, scheme, group, int(folds), definitions, repeats=int(repeats))
    with st.expander("Validation preflight", expanded=True):
        st.dataframe(preflight["table"], hide_index=True, width="stretch")
        if preflight["valid"] and preflight["folds"] != int(folds):
            st.warning(f"Outer folds will be reduced from {int(folds)} to {preflight['folds']} for this data and validation scheme.")
        elif preflight["valid"]:
            st.success("The selected validation setup can run.")
        else:
            st.error(f"Validation cannot run with these selections: {preflight['issue']}")
    if not preflight["valid"]:
        return
    effective_folds = int(preflight["folds"])
    cv = CVConfig(scheme, effective_folds, int(repeats), int(inner), tune, int(seed))
    settings_signature = configuration_hash({"target": target, "task": task, "definitions": definitions,
            "cv": cv, "model": model, "group": group, "primary": primary, "bootstrap": bootstrap,
            "confidence": confidence, "n_perm": n_perm, "permutation_scheme": permutation_scheme,
            "confirmed": confirmed, "block": permutation_block, "correction": correction, "family": family, "positive": positive})
    st.caption(f"{len(definitions)} predictor sets + 2 dummy baselines · {effective_folds * int(repeats)} outer fits per model. "
               "Tuning and permutation add refits. Every selected setting is recorded.")
    if st.button("Run paired validation", type="primary", key="prediction_run",
                 help="Run the selected predictor sets and dummy baselines on shared held-out splits."):
        try:
            with st.spinner("Evaluating shared validation splits and baselines…"):
                result = evaluate_prediction(matrices, frame[target], task=task, cv=cv, model=model,
                    groups=frame[group] if group else None, blocks_for_permutation=frame[permutation_block] if permutation_block else None,
                    n_permutations=int(n_perm), permutation_scheme=permutation_scheme, exchangeability_confirmed=confirmed,
                    primary_metric=primary, bootstrap_iterations=int(bootstrap), confidence=confidence,
                    correction=correction, correction_family=family, positive_class=positive)
            inputs = {target} | ({group} if group else set()) | ({permutation_block} if permutation_block else set())
            dependencies = set()
            for definition in definitions.values():
                inputs.update(definition.get("variables", []))
                for identifier in definition.get("representations", []):
                    inputs.update(representations[identifier].result.inputs)
                    dependencies.add(identifier)
            result.inputs = tuple(c for c in frame if c in inputs)
            result.settings.update(predictor_definitions=definitions, outcome=target, group=group, permutation_block=permutation_block)
            result.settings["requested_outer_folds"] = int(folds)
            result.settings["folds_auto_adjusted"] = effective_folds != int(folds)
            result.provenance["analysis_dependencies"] = sorted(dependencies)
            project.configurations["prediction_current"] = {"result": result, "signature": settings_signature,
                                                             "input_hashes": project.input_hashes(result.inputs)}
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as error:
            st.error(f"Validation could not proceed: {error}")
    stored = project.configurations.get("prediction_current")
    if stored is None:
        return
    result = stored["result"]
    if stored["input_hashes"] != project.input_hashes(result.inputs):
        st.warning("The inputs changed. Rerun before using these results.")
        return
    if stored["signature"] != settings_signature:
        st.info("Showing the previous run; the controls have changed. Its recorded configuration appears under Technical diagnostics and provenance.")
    st.markdown("### 4. Results")
    results_tab = st.container()
    diagnostics_tab = st.expander("Technical diagnostics and provenance", expanded=False)
    with results_tab:
        metric = result.settings["primary_metric"]
        model_rows = result.tables["metrics"].loc[~result.tables["metrics"]["model"].astype(str).str.startswith("Dummy:")]
        if not model_rows.empty and metric in model_rows:
            metric_cards({str(row["model"]): f"{row[metric]:.3f}" for _, row in model_rows.head(4).iterrows()})
        st.dataframe(result.tables["metrics"], hide_index=True, width="stretch")
        figure = px.bar(result.tables["metrics"], x="model", y=metric, template="plotly_white")
        st.plotly_chart(figure, width="stretch", key="prediction_metric_figure")
        result.figures["model_comparison"] = figure
        st.caption("Bars show pooled held-out metrics averaged across repeats; no independent-fold error bars are implied.")
        st.dataframe(result.tables["paired_comparisons"], hide_index=True, width="stretch")
        for table in ("conditional_intervals", "paired_conditional_intervals", "inference"):
            if table in result.tables:
                st.markdown(f"**{table.replace('_', ' ').capitalize()}**")
                st.dataframe(result.tables[table], hide_index=True, width="stretch")
        with st.expander("Classification decisions and calibration"):
            for title, table in result.tables.items():
                if title.startswith(("confusion::", "calibration::", "thresholds::")):
                    st.caption(title)
                    st.dataframe(table, width="stretch")
                    if title.startswith("calibration::"):
                        calibration = px.line(table, x="predicted_probability", y="observed_fraction", markers=True,
                                              range_x=[0, 1], range_y=[0, 1], template="plotly_white")
                        calibration.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
                        st.plotly_chart(calibration, width="stretch", key=f"prediction_calibration_{title}")
            st.caption("Threshold tables describe held-out predictions. Selecting a threshold from these tables would require new validation.")
        name = st.text_input("Saved model analysis name", f"Prediction of {result.settings['outcome']}", key="prediction_save_name",
                             help="Name used in Project and reports.")
        if st.button("Save model analysis", key="prediction_save",
                     help="Save this model comparison with predictions, split IDs, diagnostics, and provenance."):
            project.save_analysis(result, name)
            st.success("Saved with predictions, split identities, diagnostics and provenance.")
        st.download_button("Download model metrics", result.tables["metrics"].to_csv(index=False), "model_metrics.csv", "text/csv",
                           help="Download the model-level validation metrics as CSV.")
    with diagnostics_tab:
        diagnostics_panel(result.diagnostics)
        if full_controls():
            st.json(json_safe(result.settings), expanded=False)
        with st.expander("Outer fold and repetition results"):
            st.dataframe(result.tables["fold_metrics"], width="stretch")
            st.dataframe(result.tables["repeat_metrics"], width="stretch")
        with st.expander("Nested tuning and selected features"):
            st.dataframe(result.tables["tuning"], width="stretch")
            features = result.tables["feature_selection"]
            if not features.empty:
                st.dataframe(features.groupby(["model", "feature"]).selected.mean().rename("selection_fraction"), width="stretch")
        with st.expander("Preprocessing and split provenance"):
            st.markdown("Outer training rows → inner training preprocessing and tuning → refit selected pipeline on outer training rows → evaluate outer test rows.")
            st.json(json_safe(result.provenance), expanded=False)
