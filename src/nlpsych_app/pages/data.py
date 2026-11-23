"""Dataset understanding, multilingual descriptives, and exploratory figures."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
from nlpsych_app.state.widgets import st

from nlpsych.data import (
    LANGUAGE_PRESETS,
    audit_fingerprint,
    audit_review_id,
    build_exploration_panel,
    detect_column_language,
    pipeline_installed,
)
from nlpsych.data.exploration import numeric_summary
from nlpsych.data.plotting import multipanel_figure
from nlpsych.project import ROLES, TextLanguage
from nlpsych.shared import AnalysisResult, Diagnostic
from nlpsych_app.components import (
    appearance_settings,
    diagnostics_panel,
    download_table,
    empty_state,
    full_controls,
    metric_cards,
    section_header,
    tab_strip,
)


_AUDIT_GUIDANCE = {
    "empty_dataset": ("There is no analyzable table.", "Load a table containing observations and variables."),
    "duplicate_rows": ("Accidental duplicates can overweight particular responses.", "Check identifiers and design before removing any row."),
    "item_families": ("Names and coding suggest possible questionnaire items, but do not establish a scale.", "Accept, edit, or reject each suggestion above."),
    "missing_values": ("Missingness can change sample sizes and the population represented by an analysis.", "Choose and document an analysis-specific missing-data strategy."),
    "constant_variable": ("A constant variable cannot explain variation.", "Exclude it from scoring or modeling unless the constant is intentional."),
    "nonfinite_values": ("Infinite values are not valid inputs for most summaries and models.", "Correct them at the source or explicitly mark them missing."),
    "repeated_identifiers": ("Repeated observations may violate independent-row validation.", "Confirm the unit of analysis and use grouped validation when appropriate."),
    "candidate_identifier": ("An identifier should not ordinarily become a predictor.", "Confirm or override its role in the role table."),
    "class_imbalance": ("A dominant category can make accuracy and ordinary splits misleading.", "Inspect frequencies and use stratified validation and suitable metrics."),
    "blank_text": ("Blank strings differ from recorded missing values.", "Correct, retain, or exclude blanks using a documented rule."),
    "mixed_values": ("Mixed scalar types can make coding and missingness ambiguous.", "Clean the source column or explicitly confirm its intended role."),
    "duplicate_text": ("Repeated responses may reflect templates, duplicate rows, or repeated participants.", "Determine whether repetition is expected before excluding anything."),
    "language_unknown": ("Language-aware metrics require a confirmed language and compatible pipeline.", "Review and confirm the language in Descriptives."),
}
_DECISION_CODES = {"item_families", "candidate_identifier", "language_unknown", "repeated_identifiers"}
_PROBLEM_CODES = {"empty_dataset", "duplicate_rows", "missing_values", "constant_variable", "nonfinite_values",
                  "class_imbalance", "blank_text", "mixed_values", "duplicate_text"}
_REVIEW_STATUSES = ["Open", "Reviewed—keep as is", "Needs correction", "Not relevant"]
_PLOT_KINDS = ["Histogram", "Density", "ECDF", "Box", "Violin", "Count", "Scatter", "Correlation", "POS composition"]


def render(project) -> None:
    if project.dataset is None:
        empty_state("Upload a dataset or open the demonstration data to begin.")
        return
    section_header("Data", "Understand the dataset, create reusable descriptors, and explore patterns.")
    view = tab_strip(["Dataset", "Descriptives", "Plots"], key="data_view", default="Dataset", project=project,
                     help="Review source data, compute descriptions, or build exploratory figures.")
    if view == "Dataset":
        _dataset(project)
    elif view == "Descriptives":
        _descriptives(project)
    else:
        _explore(project)


def _dataset(project) -> None:
    audit = project.audit
    metric_cards({"Observations": f"{len(project.frame):,}", "Source variables": audit.variables,
                  "Text variables": len(project.text_columns), "Derived variables": len(project.derived_variables)})
    st.markdown("**Variable roles**")
    st.caption("Detection is a starting point. Confirm or override each role; questionnaire roles are assigned only after a family is accepted.")
    records = []
    role_items = project.roles.items() if full_controls() else ((column, project.roles[column]) for column in project.dataset.columns)
    for column, role in role_items:
        records.append({"Variable": column, "Detected role": role.detected_role, "Role": role.role, "Status": role.status})
    if records:
        with st.form("data_roles_form"):
            edited = st.data_editor(
                pd.DataFrame(records), hide_index=True, width="stretch",
                disabled=["Variable", "Detected role", "Status"],
                column_config={"Role": st.column_config.SelectboxColumn(options=list(ROLES), required=True,
                                                                          help="How this variable should be offered in later workflows.")},
                key="data_roles_editor",
            )
            apply_roles = st.form_submit_button("Apply role decisions",
                                                help="Save role decisions and refresh dependent text-count variables.")
        if apply_roles:
            try:
                changed = 0
                for record in edited.to_dict("records"):
                    old = project.roles[record["Variable"]]
                    if record["Role"] != old.role or old.status == "detected":
                        project.set_role(record["Variable"], record["Role"])
                        changed += 1
                if changed:
                    st.success(f"Updated {changed} variable role(s).")
                    st.rerun()
                st.info("The displayed role decisions are already applied.")
            except ValueError as error:
                st.error(str(error))

    _questionnaire_families(project)

    st.markdown("**Data preview**")
    st.dataframe(project.frame.head(1000), width="stretch")
    if len(project.frame) > 1000:
        st.caption("Preview shows the first 1,000 rows; downloads include all observations.")
    st.download_button("Download current data", project.frame.to_csv(index=False).encode("utf-8"),
                       "nlpsych_data.csv", "text/csv", key="data_current_download",
                       help="Download uploaded and currently applied derived variables as CSV.")

    st.markdown("**Data review checklist**")
    st.caption("Record how each finding was handled. These decisions document review and never modify the data.")
    _audit_checklist(project)
    if full_controls():
        with st.expander("Technical variable audit", expanded=False):
            st.dataframe(audit.columns, hide_index=True, width="stretch")
            download_table(audit.columns, "nlpsych_variable_audit.csv", key="data_audit_download")


def _questionnaire_families(project) -> None:
    st.markdown("**Questionnaire item families**")
    st.caption("NLPsych ranks naming and coding patterns. Accepting a suggestion changes selected variables to Questionnaire item; it does not validate or score a scale.")
    candidates = getattr(project.audit, "item_family_candidates", {})
    for family, candidate in candidates.items():
        decision = project.item_family_decisions.get(family, "unreviewed")
        with st.expander(f"{family} · {candidate.confidence} confidence · {decision}", expanded=decision == "unreviewed"):
            st.write(", ".join(candidate.columns))
            st.caption("Evidence: " + "; ".join(candidate.evidence) + ".")
            if candidate.reverse_items:
                st.info("Names suggest possible reverse-coded items: " + ", ".join(candidate.reverse_items) +
                        ". Confirm reversal rules in Measures; NLPsych does not reverse them automatically.")
            name = st.text_input("Family name", family, key=f"data_family_name_{family}",
                                 help="Name used when this confirmed family appears in Measures.")
            items = st.multiselect("Items", list(project.dataset.columns), default=list(candidate.columns),
                                   key=f"data_family_items_{family}",
                                   help="Edit the proposed variables before accepting the family.")
            left, right = st.columns(2)
            if left.button("Accept family", key=f"data_family_accept_{family}", use_container_width=True,
                           help="Confirm this family and assign Questionnaire item roles to its variables."):
                try:
                    project.confirm_item_family(name, items)
                    if name != family:
                        project.item_family_decisions[family] = "accepted_as_" + name
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
            if right.button("Reject suggestion", key=f"data_family_reject_{family}", use_container_width=True,
                            help="Record that these columns should not be treated as one questionnaire family."):
                project.reject_item_family(family)
                st.rerun()
    if project.confirmed_item_families:
        st.markdown("Confirmed families")
        for name, columns in list(project.confirmed_item_families.items()):
            left, right = st.columns([5, 1])
            left.markdown(f"**{name}** · {', '.join(columns)}")
            if right.button("Remove", key=f"data_family_remove_{name}",
                            help="Remove this family and restore its variables to their detected roles."):
                project.remove_item_family(name)
                st.rerun()
    with st.expander("Create a family manually", expanded=not bool(candidates or project.confirmed_item_families)):
        name = st.text_input("New family name", key="data_manual_family_name",
                             help="A unique name for this questionnaire family.")
        items = st.multiselect("Family items", list(project.dataset.columns), key="data_manual_family_items",
                               help="Choose at least two uploaded variables that belong to the same questionnaire.")
        if st.button("Confirm manual family", key="data_manual_family_confirm", disabled=len(items) < 2,
                     help="Save this family and assign Questionnaire item roles."):
            try:
                project.confirm_item_family(name, items)
                st.rerun()
            except ValueError as error:
                st.error(str(error))


def _consolidated_findings(project):
    grouped = {}
    for diagnostic in project.audit.diagnostics:
        grouped.setdefault(diagnostic.code, []).append(diagnostic)
    findings = []
    for code, entries in grouped.items():
        variables = tuple(dict.fromkeys(variable for entry in entries for variable in entry.variables))
        if len(entries) == 1:
            summary, severity = entries[0].message, entries[0].severity
        else:
            summary = f"{len(entries)} {code.replace('_', ' ')} findings affect {len(variables)} variable(s)."
            severity = "error" if any(entry.severity in {"error", "action_required"} for entry in entries) else "warning"
        diagnostic = Diagnostic(code, summary, severity, variables)
        review_id = audit_review_id(diagnostic)
        fingerprint = audit_fingerprint(project.dataset, diagnostic)
        review = project.audit_reviews.get(review_id)
        if review is not None and review.fingerprint != fingerprint:
            review = None
        why, action = _AUDIT_GUIDANCE.get(code, ("This finding may affect an intended analysis.",
                                                  "Review it in the context of the study design."))
        category = "Needs a decision" if code in _DECISION_CODES else "Potential data problems" if code in _PROBLEM_CODES else "For awareness"
        findings.append({"category": category, "diagnostic": diagnostic, "review_id": review_id,
                         "fingerprint": fingerprint, "why": why, "action": action,
                         "status": review.status if review else "Open", "note": review.note if review else ""})
    return findings


def _audit_checklist(project) -> None:
    findings = _consolidated_findings(project)
    if not findings:
        st.success("No findings were produced by the automatic checks.")
        return
    edited_groups = []
    with st.form("data_audit_review_form"):
        for category in ("Needs a decision", "Potential data problems", "For awareness"):
            subset = [finding for finding in findings if finding["category"] == category]
            if not subset:
                continue
            st.markdown(f"**{category}**")
            rows = [{"Finding": finding["diagnostic"].message,
                     "Variables": ", ".join(finding["diagnostic"].variables) or "Whole dataset",
                     "Why it matters": finding["why"], "Suggested action": finding["action"],
                     "Status": finding["status"], "Researcher note": finding["note"]} for finding in subset]
            edited = st.data_editor(
                pd.DataFrame(rows), hide_index=True, width="stretch",
                disabled=["Finding", "Variables", "Why it matters", "Suggested action"],
                column_config={"Status": st.column_config.SelectboxColumn(options=_REVIEW_STATUSES, required=True,
                                                                            help="Record whether this finding is open or how it was handled."),
                               "Researcher note": st.column_config.TextColumn(help="Optional rationale retained with project metadata.")},
                key=f"data_audit_{category.lower().replace(' ', '_')}",
            )
            edited_groups.append((subset, edited))
        save = st.form_submit_button("Save checklist responses",
                                     help="Store review statuses and notes without changing any values.")
    if save:
        for subset, edited in edited_groups:
            for finding, record in zip(subset, edited.to_dict("records")):
                project.set_audit_review(finding["review_id"], status=record["Status"],
                                         note=record["Researcher note"] or "", fingerprint=finding["fingerprint"])
        st.success("Checklist responses saved with the project.")


def _descriptives(project) -> None:
    section_header("Descriptives", "Review prepared linguistic variables and the other numeric information in the working data.")
    if project.text_columns:
        _linguistic_descriptives(project)
    include_derived = st.toggle(
        "Include derived variables in numeric summary", False, key="data_numeric_include_derived",
        help="Include linguistic variables, questionnaire scores, and other calculated columns in the numeric table below.",
    )
    numeric_frame = project.frame if include_derived else project.dataset
    summary = numeric_summary(numeric_frame)
    if not summary.empty:
        st.markdown("### Other numeric variables")
        st.caption("A separate summary of uploaded numeric variables. Enable derived variables when you want to inspect the complete working data.")
        st.dataframe(summary, width="stretch")
        download_table(summary, "nlpsych_numeric_descriptives.csv", key="data_numeric_download")
    categorical = [name for name, role in project.roles.items()
                   if role.role in {"categorical", "group"} and name in project.frame]
    if categorical:
        st.markdown("### Categorical overview")
        st.caption("Use Plots when you need a detailed or publication-ready frequency display.")
        records = []
        for column in categorical:
            values = project.frame[column]
            observed = values.dropna()
            frequencies = observed.value_counts(dropna=False)
            records.append({
                "Variable": column, "Levels": int(observed.nunique()), "Missing": int(values.isna().sum()),
                "Most common value": str(frequencies.index[0]) if len(frequencies) else "",
                "Largest proportion": float(frequencies.iloc[0] / len(observed)) if len(observed) else np.nan,
            })
        st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch",
                     column_config={"Largest proportion": st.column_config.NumberColumn(format="percent")})
    elif summary.empty and not project.text_columns:
        empty_state("Confirm numeric or text variable roles to inspect summaries.")


def _language_setup(project, text_columns, *, expanded: bool = False):
    """Render exception-oriented language controls, collapsed in the routine path."""
    drafts = {}
    suggestion_cache = project.configurations.setdefault("data.language_suggestions", {})
    with st.expander("Language and calculation settings", expanded=expanded):
        st.caption("Defaults are selected automatically. Change them only when language detection or the available pipeline is unsuitable.")
        for column in text_columns:
            cache_key = f"{project.data_hash}:{column}"
            if cache_key not in suggestion_cache:
                suggestion_cache[cache_key] = detect_column_language(project.dataset[column])
            suggestion = suggestion_cache[cache_key]
            existing = project.text_languages.get(column)
            suggested_name = suggestion.language if suggestion.language in LANGUAGE_PRESETS else "English"
            default_language = existing.language if existing and existing.language in LANGUAGE_PRESETS else suggested_name
            options = [*LANGUAGE_PRESETS, "Custom"]
            st.markdown(f"**{column}**")
            if suggestion.status == "suggested":
                st.caption(f"Automatic suggestion: {suggestion.language} · {suggestion.vote_share:.0%} of {suggestion.sampled_responses} eligible responses.")
            elif suggestion.status == "detector_unavailable":
                st.warning("Automatic language detection is unavailable. Select and confirm the language manually.")
            else:
                detail = ", ".join(f"{code}: {share:.0%}" for code, share in suggestion.alternatives)
                st.warning("The text is too short, unsupported, or potentially mixed. Confirm the language manually." +
                           (f" Leading votes: {detail}." if detail else ""))
            language = st.selectbox("Language", options, index=options.index(default_language),
                                    key=f"data_language_{column}",
                                    help="Language used for tokenization, model selection, and readability.")
            if language == "Custom":
                code = st.text_input("spaCy language code", existing.language if existing and existing.language not in LANGUAGE_PRESETS else "xx",
                                     key=f"data_language_code_{column}",
                                     help="Language code used for a tokenizer fallback if the custom pipeline cannot load.")
                model = st.text_input("Installed package or local directory", existing.model if existing else "",
                                      key=f"data_language_model_{column}",
                                      help="Installed spaCy package name or local pipeline directory; embedding model identifiers are not used here.")
                assigned_language = code.strip() or "xx"
            else:
                code, model = LANGUAGE_PRESETS[language]
                assigned_language = language
                installed = pipeline_installed(model)
                st.caption(f"Pipeline: `{model}` · " + ("installed" if installed else "not installed; model-free measures remain available"))
                if not pipeline_installed(model) and st.button(f"Download {model}", key=f"data_download_model_{column}",
                                                               help="Explicitly install this official small spaCy pipeline."):
                    with st.spinner(f"Installing {model}…"):
                        completed = subprocess.run([sys.executable, "-m", "spacy", "download", model],
                                                   capture_output=True, text=True)
                    if completed.returncode == 0:
                        project.set_text_language(column, TextLanguage(assigned_language, model, True,
                                                                       suggestion.language, suggestion.vote_share))
                        project.prepare_linguistic_descriptives(force=True)
                        st.success(f"Installed {model}.")
                        st.rerun()
                    st.error(f"The model could not be installed. Run `{sys.executable} -m spacy download {model}` manually.")
            drafts[column] = TextLanguage(assigned_language, model, True,
                                           suggestion.language if suggestion.status == "suggested" else "",
                                           suggestion.vote_share)
        left, right = st.columns(2)
        if left.button("Apply language settings", key="data_confirm_languages", disabled=not drafts,
                       help="Recompute language-aware measures using these assignments."):
            for column, assignment in drafts.items():
                project.set_text_language(column, assignment)
            project.prepare_linguistic_descriptives(force=True)
            st.success("Language settings applied and descriptives recomputed.")
            st.rerun()
        if right.button("Recompute descriptives", key="data_linguistic_run",
                        help="Recalculate all automatic linguistic variables using the current language assignments."):
            project.prepare_linguistic_descriptives(force=True)
            st.rerun()


def _linguistic_descriptives(project) -> None:
    st.markdown("### Text descriptives")
    stored = project.configurations.get("data.linguistic_descriptives")
    result = stored.get("result") if stored else project.prepare_linguistic_descriptives()
    if result is None:
        message = (project.configurations.get("data.linguistic_descriptives") or {}).get("error")
        st.warning("Text descriptives could not be prepared." + (f" {message}" if message else ""))
        _language_setup(project, project.text_columns, expanded=True)
        return

    unresolved = [column for column in project.text_columns if not project.text_languages.get(column) or
                  not project.text_languages[column].confirmed]
    missing_models = [column for column, details in result.provenance["columns"].items()
                      if details.get("model") and not details.get("model_loaded")]
    available_names = [name for name, variable in project.derived_variables.items() if variable.kind == "linguistic"]
    status = f"{len(available_names)} linguistic variables are ready in working data."
    if unresolved:
        st.warning(status + " Confirm language for " + ", ".join(unresolved) + " to enable language-specific measures.")
    elif missing_models:
        st.info(status + " Install the optional pipeline for " + ", ".join(missing_models) + " to add POS and syntax measures.")
    else:
        st.success(status)
    _language_setup(project, project.text_columns, expanded=bool(unresolved))

    source = st.selectbox("Text variable", project.text_columns, key="data_linguistic_source",
                          help="Choose which already-prepared text variable to inspect.") if len(project.text_columns) > 1 else project.text_columns[0]
    summary = result.tables["summary"]
    source_summary = summary.loc[summary["source_column"] == source].copy()
    rows = result.tables["row_metrics"].xs(source, level="source_column").reindex(project.dataset.index)
    word = source_summary.loc[source_summary.metric == "word_count"]
    assignment = project.text_languages[source]
    metric_cards({
        "Responses": f"{len(rows):,}",
        "Nonblank": f"{int((rows.get('word_count', pd.Series(index=rows.index, dtype=float)).fillna(0) > 0).sum()):,}",
        "Total words": f"{int(word.iloc[0].corpus_total):,}" if not word.empty and pd.notna(word.iloc[0].corpus_total) else "Unavailable",
        "Median words": f"{word.iloc[0]['median']:.1f}" if not word.empty and pd.notna(word.iloc[0]["median"]) else "Unavailable",
        "Language": assignment.language if assignment.confirmed else "Needs confirmation",
    })

    pos = result.tables["pos_composition"]
    source_pos = pos.loc[pos["source_column"] == source].copy() if not pos.empty else pos
    st.markdown("#### Grammatical composition")
    if source_pos.empty:
        st.info("POS composition will appear here when the selected spaCy pipeline provides POS annotations.")
    else:
        value_mode = st.selectbox("Display", ["Proportion", "Count"], key="data_pos_value",
                                  help="Display relative composition or total tagged-token counts.")
        y = "proportion" if value_mode == "Proportion" else "count"
        figure = px.bar(source_pos, x="pos", y=y,
                        labels={"pos": "Universal POS tag", y: value_mode}, title="Part-of-speech composition")
        figure.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(figure, width="stretch", key="data_pos_figure", config={"displaylogo": False})
        st.caption("Denominator: all non-space tokens with a Universal POS tag. Lexical filters do not change POS composition.")

    st.markdown("#### Complete text summary")
    source_summary["status"] = np.where(
        source_summary["available"],
        np.where(source_summary["n"].gt(0), "Available", "Available; no usable responses"),
        source_summary["unavailable_reason"],
    )
    display = source_summary[["group", "measure", "definition", "status", "n", "mean", "sd", "median", "minimum", "maximum"]]
    display.columns = ["Group", "Measure", "Definition", "Status", "Valid N", "Mean", "SD", "Median", "Minimum", "Maximum"]
    st.dataframe(display, hide_index=True, width="stretch")
    st.caption("MATTR requires 50 tokens, MTLD requires 50 tokens, and HD-D requires 42 tokens. Values below those thresholds remain missing.")

    with st.expander("View response-level measurements", expanded=False):
        preview = pd.concat([project.dataset[[source]], rows.drop(columns=["missing"], errors="ignore")], axis=1)
        preview.index.name = "row_id"
        st.dataframe(preview, width="stretch", height=440)
        download_table(preview, f"nlpsych_{source}_response_descriptives.csv", key="data_linguistic_rows_download")

    with st.expander("Corpus totals and composition", expanded=False):
        corpus = result.tables.get("corpus_summary", pd.DataFrame())
        corpus = corpus.loc[corpus["source_column"] == source] if not corpus.empty else corpus
        st.dataframe(corpus, hide_index=True, width="stretch")
        if not source_pos.empty:
            st.dataframe(source_pos, hide_index=True, width="stretch")
        download_table(corpus, f"nlpsych_{source}_corpus_summary.csv", key="data_linguistic_corpus_download")

    with st.expander("Manage derived text variables", expanded=False):
        text_derived = [name for name, variable in project.derived_variables.items()
                        if variable.kind in {"linguistic", "text_count"}]
        st.caption(f"{len(text_derived)} response-level text variables are currently available throughout the project.")
        remove = st.multiselect("Variables to remove", text_derived, key="data_linguistic_remove",
                                help="Remove selected calculated variables from working data. Uploaded variables are never affected.")
        if st.button("Remove selected variables", key="data_linguistic_remove_button", disabled=not remove,
                     help="Remove these derived variables and mark them as intentionally hidden until restored."):
            removed = set(project.configurations.get("data.linguistic_removed", ()))
            for name in remove:
                project.remove_derived(name)
                removed.add(name)
            project.configurations["data.linguistic_removed"] = sorted(removed)
            st.rerun()
        removed = list(project.configurations.get("data.linguistic_removed", ()))
        restore = st.multiselect("Variables to restore", removed, key="data_linguistic_restore",
                                 help="Recreate previously removed automatic text variables.")
        if st.button("Restore selected variables", key="data_linguistic_restore_button", disabled=not restore,
                     help="Recompute and return these variables to working data."):
            project.configurations["data.linguistic_removed"] = sorted(set(removed) - set(restore))
            project.refresh_text_variables()
            project.prepare_linguistic_descriptives(force=True)
            st.rerun()

    with st.expander("Downloads, provenance, and saving", expanded=False):
        download_table(summary, "nlpsych_linguistic_summary.csv", key="data_linguistic_summary_download")
        download_table(result.tables["capabilities"], "nlpsych_linguistic_capabilities.csv", key="data_linguistic_capabilities_download")
        diagnostics_panel(result.diagnostics)
        st.json(result.provenance, expanded=False)
        analysis_name = st.text_input("Saved descriptive analysis name", "Linguistic descriptives",
                                      key="data_linguistic_name", help="Name used in saved analyses and reports.")
        if st.button("Save linguistic analysis", key="data_linguistic_save",
                     help="Save summaries, capabilities, diagnostics, and provenance for reporting."):
            try:
                project.save_analysis(result, analysis_name)
                st.success("Saved to the project and available in Report.")
            except ValueError as error:
                st.error(str(error))


def _option_index(options, value, fallback=0):
    return options.index(value) if value in options else min(fallback, len(options) - 1)


def _default_panel_spec(frame, numeric, *, index=0) -> dict:
    x = numeric[min(index, len(numeric) - 1)] if numeric else next(iter(frame.columns), None)
    return {"source": "Working data", "kind": "Histogram", "x": x, "y": None, "group": None,
            "facet": None, "variables": numeric[:min(6, len(numeric))], "method": "pearson",
            "regression": False, "confidence_interval": True, "confidence": .95, "bins": 30,
            "bandwidth": "scott", "title": "Histogram", "subtitle": "", "x_label": "", "y_label": "",
            "hover_data": [], "appearance": {}}


def _panel_appearance_controls(frame, *, key: str, defaults: dict) -> dict:
    palettes = ["Safe", "Plotly", "Set2", "Dark2", "Pastel", "Bold"]
    fonts = ["Arial", "Helvetica", "Times New Roman", "Georgia"]
    symbols = ["circle", "square", "diamond", "cross", "triangle-up"]
    with st.expander("Panel appearance", expanded=False):
        left, right = st.columns(2)
        with left:
            palette = st.selectbox("Palette", palettes, index=_option_index(palettes, defaults.get("palette", "Safe")),
                                   key=f"{key}_palette", help="Categorical colors used only in this panel.")
            primary = st.color_picker("Primary color", defaults.get("primary_color", "#4C78A8"),
                                      key=f"{key}_primary", help="Color used when this panel has no grouping variable.")
            plot_bg = st.color_picker("Plot background", defaults.get("plot_bgcolor", "#FFFFFF"),
                                      key=f"{key}_plot_bg", help="Background inside this panel's axes.")
            grid_color = st.color_picker("Grid color", defaults.get("grid_color", "#E5E7EB"),
                                         key=f"{key}_grid_color", help="Color of grid lines in this panel.")
            show_grid = st.checkbox("Show grid", defaults.get("show_grid", True), key=f"{key}_grid",
                                    help="Show reference grid lines in this panel.")
            font_family = st.selectbox("Font family", fonts, index=_option_index(fonts, defaults.get("font_family", "Arial")),
                                       key=f"{key}_font_family", help="Typeface for this panel's labels and annotations.")
            font_size = st.slider("Font size", 9, 26, int(defaults.get("font_size", 14)), key=f"{key}_font",
                                  help="Base text size in this panel.")
        with right:
            marker_size = st.slider("Marker size", 2, 24, int(defaults.get("marker_size", 7)), key=f"{key}_marker",
                                    help="Point size for scatter-style panels.")
            marker_symbol = st.selectbox("Marker shape", symbols, index=_option_index(symbols, defaults.get("marker_symbol", "circle")),
                                         key=f"{key}_symbol", help="Point shape for scatter-style panels.")
            opacity = st.slider("Opacity", .1, 1.0, float(defaults.get("opacity", .7)), .05,
                                key=f"{key}_opacity", help="Transparency of marks in this panel.")
            line_width = st.slider("Line width", 1, 8, int(defaults.get("line_width", 2)), key=f"{key}_line_width",
                                   help="Width of density, ECDF, and fitted lines.")
            bar_gap = st.slider("Bar gap", 0.0, .8, float(defaults.get("bar_gap", .1)), .05,
                                key=f"{key}_bar_gap", help="Whitespace between histogram or bar marks.")
            show_legend = st.checkbox("Show legend", defaults.get("show_legend", True), key=f"{key}_legend",
                                      help="Show this panel's grouping legend.")
            legend_title = st.text_input("Legend title", defaults.get("legend_title", ""), key=f"{key}_legend_title",
                                         help="Optional title replacing the grouping variable name.")
            x_scale = st.selectbox("X scale", ["linear", "log"], index=_option_index(["linear", "log"], defaults.get("x_scale", "linear")),
                                   key=f"{key}_x_scale", help="Linear or logarithmic horizontal scale.")
            y_scale = st.selectbox("Y scale", ["linear", "log"], index=_option_index(["linear", "log"], defaults.get("y_scale", "linear")),
                                   key=f"{key}_y_scale", help="Linear or logarithmic vertical scale.")
    return {"palette": palette, "primary_color": primary, "plot_bgcolor": plot_bg, "paper_bgcolor": plot_bg,
            "grid_color": grid_color, "show_grid": show_grid, "font_family": font_family,
            "font_size": font_size, "marker_size": marker_size, "marker_symbol": marker_symbol,
            "opacity": opacity, "line_width": line_width, "bar_gap": bar_gap,
            "show_legend": show_legend, "legend_title": legend_title,
            "x_scale": x_scale, "y_scale": y_scale}


def _panel_controls(frame, numeric, *, key: str, allow_facet: bool, defaults: dict | None = None, project=None) -> dict:
    defaults = deepcopy(defaults or _default_panel_spec(frame, numeric))
    saved_options = {}
    if project is not None:
        saved_options = {f"Saved · {saved.name} · {identifier[:6]}": identifier
                         for identifier, saved in project.analyses.items()
                         if saved.analysis_type == "data_exploration" and not saved.stale and saved.result.figures.get("exploration") is not None}
    source_options = ["Working data", *saved_options]
    default_source = defaults.get("source", "Working data")
    if default_source == "saved_analysis" and defaults.get("analysis_id"):
        default_source = next((label for label, identifier in saved_options.items()
                               if identifier == defaults["analysis_id"]), "Working data")
    source_choice = st.selectbox("Panel source", source_options, index=_option_index(source_options, default_source),
                                 key=f"{key}_source",
                                 help="Build from current working data or insert a current saved Data figure.")
    if source_choice in saved_options:
        saved = project.analyses[saved_options[source_choice]]
        with st.expander("Labels", expanded=False):
            title = st.text_input("Panel title", defaults.get("title", saved.name), key=f"{key}_title",
                                  help="Heading displayed above this panel.")
            subtitle = st.text_input("Panel subtitle", defaults.get("subtitle", ""), key=f"{key}_subtitle",
                                     help="Optional smaller explanatory line below the panel title.")
            x_label = st.text_input("X-axis label", defaults.get("x_label", ""), key=f"{key}_xlabel",
                                    help="Optional replacement for the x-axis label.")
            y_label = st.text_input("Y-axis label", defaults.get("y_label", ""), key=f"{key}_ylabel",
                                    help="Optional replacement for the y-axis label.")
        appearance = _panel_appearance_controls(frame, key=key, defaults=defaults.get("appearance", {}))
        return {"source": "saved_analysis", "analysis_id": saved.id, "kind": "Saved figure",
                "title": title, "subtitle": subtitle, "x_label": x_label, "y_label": y_label,
                "appearance": appearance}
    kind = st.selectbox("Plot type", _PLOT_KINDS, index=_option_index(_PLOT_KINDS, defaults.get("kind")),
                        key=f"{key}_kind", help="Statistical display used for this panel.")
    if kind == "POS composition":
        sources = []
        for column in frame:
            if "__pos_" in column and column.endswith("_count"):
                source = column.split("__pos_", 1)[0]
                if source not in sources:
                    sources.append(source)
        source = st.selectbox("Text source", sources, index=_option_index(sources, defaults.get("text_source")),
                              key=f"{key}_text_source", help="Prepared text variable whose POS composition is displayed.") if sources else None
        variables = [column for column in frame if source and column.startswith(f"{source}__pos_") and column.endswith("_count")]
        pos_values = ["proportion", "count"]
        value = st.selectbox("Value", pos_values, index=_option_index(pos_values, defaults.get("value", "proportion")),
                             key=f"{key}_pos_value", help="Display the relative composition or aggregate token counts.")
        x, y, group, facet = "pos", value, None, None
    elif kind == "Correlation":
        variables = st.multiselect("Variables", numeric,
                                   default=[value for value in defaults.get("variables", []) if value in numeric] or numeric[:min(6, len(numeric))], key=f"{key}_variables",
                                   help="Numeric variables included in the pairwise correlation matrix.")
        x = y = group = facet = None
    else:
        x_options = list(frame.columns) if kind == "Count" else numeric
        x = st.selectbox("X / distribution variable", x_options, index=_option_index(x_options, defaults.get("x")), key=f"{key}_x",
                         help="Variable displayed on the horizontal axis or summarized by this panel.")
        y = None
        if kind == "Scatter":
            y_options = [column for column in numeric if column != x]
            y = st.selectbox("Y variable", y_options, index=_option_index(y_options, defaults.get("y")), key=f"{key}_y",
                             help="Second numeric variable used for a scatter plot.") if y_options else None
        categories = [column for column in frame if column not in {x, y} and frame[column].nunique(dropna=True) <= 30]
        group_options = [None, *categories]
        group = st.selectbox("Group / color", group_options, index=_option_index(group_options, defaults.get("group")), format_func=lambda value: value or "None",
                             key=f"{key}_group", help="Optional categorical variable used to color observations.")
        facet_options = [column for column in categories if column != group and frame[column].nunique(dropna=True) <= 12]
        facet_values = [None, *facet_options]
        facet = st.selectbox("Separate panels", facet_values, index=_option_index(facet_values, defaults.get("facet")), format_func=lambda value: value or "None",
                             key=f"{key}_facet", help="Optional categorical faceting variable.") if allow_facet else None
        variables = []
        source = None
        value = None
    method_options = ["pearson", "spearman"]
    method = st.selectbox("Correlation method", method_options, index=_option_index(method_options, defaults.get("method", "pearson")), key=f"{key}_method",
                          help="Association coefficient used in scatter summaries or correlation matrices.") if kind in {"Scatter", "Correlation"} else "pearson"
    regression = st.checkbox("OLS regression line", defaults.get("regression", False), key=f"{key}_regression",
                             help="Add an ordinary least-squares fitted mean line.") if kind == "Scatter" else False
    confidence_interval = st.checkbox("Confidence band", defaults.get("confidence_interval", True), key=f"{key}_ci", disabled=not regression,
                                      help="Show a confidence interval for the fitted mean.") if kind == "Scatter" else False
    hover_data = st.multiselect("Hover fields", list(frame.columns),
                                default=[value for value in defaults.get("hover_data", []) if value in frame],
                                key=f"{key}_hover", help="Additional variables shown when a reader hovers over a mark.") if kind == "Scatter" else []
    with st.expander("Labels and plot options", expanded=False):
        title = st.text_input("Panel title", defaults.get("title", kind), key=f"{key}_title", help="Heading displayed above this panel.")
        subtitle = st.text_input("Panel subtitle", defaults.get("subtitle", ""), key=f"{key}_subtitle",
                                 help="Optional smaller explanatory line below the panel title.")
        x_label = st.text_input("X-axis label", defaults.get("x_label", ""), key=f"{key}_xlabel", help="Optional replacement for the x-axis label.")
        y_label = st.text_input("Y-axis label", defaults.get("y_label", ""), key=f"{key}_ylabel", help="Optional replacement for the y-axis label.")
        bins = st.slider("Histogram bins", 5, 100, int(defaults.get("bins", 30)), key=f"{key}_bins", help="Approximate histogram bin count.") if kind == "Histogram" else 30
        bandwidths = ["scott", "silverman"]
        bandwidth = st.selectbox("KDE bandwidth", bandwidths, index=_option_index(bandwidths, defaults.get("bandwidth", "scott")), key=f"{key}_bandwidth",
                                 help="Bandwidth rule for Gaussian kernel density estimation.") if kind == "Density" else "scott"
        confidence = st.slider("Confidence level", .80, .99, float(defaults.get("confidence", .95)), .01, key=f"{key}_confidence",
                               help="Confidence level for the fitted-mean band.") if regression else .95
    appearance = _panel_appearance_controls(frame, key=key, defaults=defaults.get("appearance", {}))
    return {"source": "Working data", "kind": kind, "x": x, "y": y, "group": group, "facet": facet, "variables": variables,
            "method": method, "regression": regression, "confidence_interval": confidence_interval,
            "confidence": confidence, "bins": bins, "bandwidth": bandwidth, "title": title,
            "subtitle": subtitle, "x_label": x_label, "y_label": y_label, "hover_data": hover_data,
            "appearance": appearance, "text_source": source if kind == "POS composition" else None,
            "value": value if kind == "POS composition" else None}


def _build_panel(project, frame, specification: dict) -> dict:
    appearance = {**specification.get("appearance", {}), "title": None,
                  "x_label": specification.get("x_label"), "y_label": specification.get("y_label")}
    if specification.get("source") != "saved_analysis":
        return build_exploration_panel(frame, specification, appearance)
    identifier = specification.get("analysis_id")
    saved = project.analyses.get(identifier)
    if saved is None or saved.stale or saved.result.figures.get("exploration") is None:
        raise ValueError("A saved panel source is missing or stale. Choose another source.")
    figure = deepcopy(saved.result.figures["exploration"])
    figure.update_layout(font=dict(family=appearance.get("font_family", "Arial"), size=appearance.get("font_size", 14)),
                         showlegend=appearance.get("show_legend", True),
                         paper_bgcolor=appearance.get("paper_bgcolor", "white"),
                         plot_bgcolor=appearance.get("plot_bgcolor", "white"))
    figure.update_xaxes(title=appearance.get("x_label") or None, showgrid=appearance.get("show_grid", True),
                        gridcolor=appearance.get("grid_color", "#E5E7EB"))
    figure.update_yaxes(title=appearance.get("y_label") or None, showgrid=appearance.get("show_grid", True),
                        gridcolor=appearance.get("grid_color", "#E5E7EB"))
    return {"figure": figure, "tables": saved.result.tables, "diagnostics": [],
            "inputs": saved.result.inputs, "n": int(saved.result.results.get("n_rows", len(frame))),
            "analysis_dependency": saved.id}


def _explore(project) -> None:
    frame = project.frame
    numeric = list(frame.select_dtypes(include="number").columns)
    if not numeric:
        empty_state("Numeric variables are needed for these plots. Apply text or questionnaire measures to reuse them here.")
        return
    section_header("Plots", "Build a focused plot or combine up to four views with shared publication styling.")
    mode = tab_strip(["Single figure", "Multipanel figure"], key="data_explore_mode", default="Single figure", project=project,
                     help="Choose one detailed plot or assemble complementary panels.")
    if mode == "Single figure":
        _single_figure(project, frame, numeric)
    else:
        _multipanel(project, frame, numeric)


def _single_figure(project, frame, numeric) -> None:
    setup, result_area = st.columns([1, 2.5])
    with setup:
        spec = _panel_controls(frame, numeric, key="data_plot", allow_facet=True, project=project)
        appearance = {**spec["appearance"], "title": spec["title"], "subtitle": spec["subtitle"],
                      "x_label": spec["x_label"], "y_label": spec["y_label"], "height": 560}
    with result_area:
        st.markdown("**Preview the figure**")
        try:
            built = _build_panel(project, frame, {**spec, "appearance": appearance})
            st.plotly_chart(built["figure"], width="stretch", key="data_explore_figure",
                            config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": "nlpsych_figure"}})
            for name, table in built["tables"].items():
                if not table.empty:
                    with st.expander(name.replace("_", " ").title(), expanded=name == "summary"):
                        st.dataframe(table, width="stretch")
            _figure_actions(project, built["figure"], {**spec, "appearance": appearance}, built["inputs"],
                            built["tables"], built["diagnostics"],
                            default_name=appearance["title"] or f"{spec['kind']} exploration", key="single",
                            analysis_dependencies=[built["analysis_dependency"]] if built.get("analysis_dependency") else None)
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as error:
            st.warning(f"This figure cannot be drawn with the current selection: {error}")


def _multipanel(project, frame, numeric) -> None:
    panel_ids = st.session_state.setdefault("data_multipanel_ids", [uuid4().hex[:8], uuid4().hex[:8]])
    specs = st.session_state.setdefault("data_multipanel_specs", {})
    for index, panel_id in enumerate(panel_ids):
        specs.setdefault(panel_id, _default_panel_spec(frame, numeric, index=index))
    selected = st.session_state.get("data_multipanel_selected")
    if selected not in panel_ids:
        selected = panel_ids[0]
        st.session_state["data_multipanel_selected"] = selected

    st.markdown("**Figure board**")
    st.caption("Select one panel to edit. Every panel keeps its own data, labels, colors, backgrounds, marks, and statistical options.")
    labels = st.columns(len(panel_ids))
    for index, (column, panel_id) in enumerate(zip(labels, panel_ids)):
        title = specs[panel_id].get("title") or specs[panel_id].get("kind") or f"Panel {index + 1}"
        if column.button(f"{chr(65 + index)} · {title}", key=f"data_panel_select_{panel_id}",
                         type="primary" if panel_id == selected else "secondary", use_container_width=True,
                         help=f"Edit panel {chr(65 + index)}."):
            st.session_state["data_multipanel_selected"] = panel_id
            st.rerun()

    controls = st.columns(5)
    if controls[0].button("Add panel", disabled=len(panel_ids) >= 4, key="data_panel_add",
                          help="Add another independently configured panel, up to four."):
        new = uuid4().hex[:8]
        panel_ids.append(new)
        specs[new] = _default_panel_spec(frame, numeric, index=len(panel_ids) - 1)
        st.session_state["data_multipanel_selected"] = new
        st.rerun()
    if controls[1].button("Duplicate", disabled=len(panel_ids) >= 4, key="data_panel_duplicate",
                          help="Copy the selected panel into a new independent panel."):
        new = uuid4().hex[:8]
        position = panel_ids.index(selected) + 1
        panel_ids.insert(position, new)
        specs[new] = deepcopy(specs[selected])
        st.session_state["data_multipanel_selected"] = new
        st.rerun()
    if controls[2].button("Remove", disabled=len(panel_ids) <= 1, key="data_panel_remove",
                          help="Remove the selected panel from this board."):
        position = panel_ids.index(selected)
        panel_ids.remove(selected)
        specs.pop(selected, None)
        st.session_state["data_multipanel_selected"] = panel_ids[min(position, len(panel_ids) - 1)]
        st.rerun()
    position = panel_ids.index(selected)
    if controls[3].button("Move earlier", key="data_panel_move_earlier", disabled=position == 0,
                          help="Move the selected panel one position earlier."):
        panel_ids[position - 1], panel_ids[position] = panel_ids[position], panel_ids[position - 1]
        st.rerun()
    if controls[4].button("Move later", key="data_panel_move_later", disabled=position == len(panel_ids) - 1,
                          help="Move the selected panel one position later."):
        panel_ids[position + 1], panel_ids[position] = panel_ids[position], panel_ids[position + 1]
        st.rerun()

    if len(panel_ids) == 1:
        layouts = ["1×1"]
    elif len(panel_ids) == 2:
        layouts = ["1×2", "2×1", "2×2", "Wide top"]
    else:
        layouts = ["2×2", "Wide top"]
    board_left, board_right = st.columns([1, 1.65], gap="large")
    with board_left:
        st.markdown(f"**Edit panel {chr(65 + panel_ids.index(selected))}**")
        specs[selected] = _panel_controls(frame, numeric, key=f"data_panel_{selected}", allow_facet=False,
                                          defaults=specs[selected], project=project)
        with st.expander("Board layout", expanded=False):
            layout = st.selectbox("Panel layout", layouts, key="data_panel_layout",
                                  help="Arrangement for the combined figure; unused cells remain empty.")
            panel_letters = st.checkbox("Show panel letters", True, key="data_panel_letters",
                                        help="Prefix subplot titles with A, B, C, and D.")
        appearance = appearance_settings("data_multipanel", default_title="Exploratory overview", publication=True)
    panels = [specs[panel_id] for panel_id in panel_ids]
    try:
        built = []
        for panel in panels:
            built.append(_build_panel(project, frame, panel))
        titles = []
        for index, panel in enumerate(panels):
            title = panel.get("title") or panel.get("kind", "Panel")
            if panel.get("subtitle"):
                title += f"<br><sup>{panel['subtitle']}</sup>"
            titles.append((f"{chr(65 + index)} · " if panel_letters else "") + title)
        figure = multipanel_figure([panel["figure"] for panel in built], panel_titles=titles,
                                   layout=layout, appearance=appearance)
        with board_right:
            st.markdown("**Live canvas**")
            st.plotly_chart(figure, width="stretch", key="data_multipanel_figure",
                            config={"displaylogo": False, "toImageButtonOptions": {"format": "svg", "filename": "nlpsych_multipanel"}})
        tables = {f"panel_{index + 1}_{name}": table for index, panel in enumerate(built)
                  for name, table in panel["tables"].items()}
        diagnostics = [message for panel in built for message in panel["diagnostics"]]
        inputs = tuple(dict.fromkeys(column for panel in built for column in panel["inputs"]))
        settings = {"schema_version": 3, "panels": panels, "layout": layout, "appearance": appearance,
                    "panel_letters": panel_letters}
        with st.expander("Panel tables and checks", expanded=bool(diagnostics)):
            for index, panel in enumerate(built):
                st.markdown(f"**Panel {chr(65 + index)} · effective N: {panel['n']:,}**")
                for name, table in panel["tables"].items():
                    st.caption(name.replace("_", " ").title())
                    st.dataframe(table, width="stretch")
            diagnostics_panel(diagnostics)
        _figure_actions(project, figure, settings, inputs, tables, diagnostics,
                        default_name=appearance["title"] or "Multipanel exploration", key="multipanel",
                        panel_ns=[panel["n"] for panel in built],
                        analysis_dependencies=[panel["analysis_dependency"] for panel in built if panel.get("analysis_dependency")])
    except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as error:
        with board_right:
            st.warning(f"The figure board cannot be drawn with the current selections: {error}")


def _figure_actions(project, figure, settings, inputs, tables, diagnostics, *, default_name, key, panel_ns=None,
                    analysis_dependencies=None) -> None:
    with st.expander("Export and save", expanded=True):
        st.download_button("Download interactive HTML", figure.to_html(include_plotlyjs=True).encode("utf-8"),
                           f"nlpsych_{key}.html", "text/html", key=f"data_{key}_html",
                           help="Download a self-contained interactive figure.")
        st.caption("The Plotly toolbar can export SVG directly in the browser.")
        if importlib.util.find_spec("kaleido") is None:
            st.info("Install the optional `nlpsych[publish]` dependencies to prepare PNG, SVG, or PDF files in the app.")
        else:
            export_format = st.selectbox("Static format", ["png", "svg", "pdf"], key=f"data_{key}_format",
                                         help="File type prepared by the optional Kaleido exporter.")
            if st.button("Prepare static export", key=f"data_{key}_prepare",
                         help="Render the current figure using the selected format and export scale."):
                try:
                    payload = figure.to_image(format=export_format, scale=settings.get("appearance", {}).get("export_scale", 2))
                    st.session_state[f"data_{key}_static"] = (export_format, payload)
                except Exception as error:
                    st.warning(f"Static export is unavailable in this environment: {error}")
            prepared = st.session_state.get(f"data_{key}_static")
            if prepared:
                export_format, payload = prepared
                st.download_button(f"Download {export_format.upper()}", payload, f"nlpsych_{key}.{export_format}",
                                   key=f"data_{key}_static_download", help="Download the prepared static figure.")
        name = st.text_input("Saved figure name", default_name, key=f"data_{key}_name",
                             help="Name used in saved analyses and reports.")
        if st.button("Save to report", key=f"data_{key}_save",
                     help="Save the figure, panel specifications, tables, sample sizes, and diagnostics to the project and include it in reports."):
            result = AnalysisResult(
                analysis_type="data_exploration", inputs=tuple(inputs), settings=settings,
                results={"n_rows": len(project.frame), **({"panel_sample_sizes": panel_ns} if panel_ns else {})},
                figures={"exploration": figure}, tables=tables,
                diagnostics=[Diagnostic("exploration", message, "warning") for message in diagnostics],
                provenance={"missingness": "Each panel records its effective observations.",
                            "schema_version": settings.get("schema_version", 1),
                            "analysis_dependencies": list(analysis_dependencies or ())},
            )
            try:
                project.save_analysis(result, name)
                st.success("Saved to the project and available in Report.")
            except ValueError as error:
                st.error(str(error))
