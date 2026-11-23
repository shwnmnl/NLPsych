"""Project assets, saved results, comparisons, drafts, and portable project files."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from uuid import uuid4

import pandas as pd
from nlpsych_app.state.widgets import st

from nlpsych.project_io import PROJECT_FORMAT, build_project_archive, load_project_archive
from nlpsych.shared import configuration_hash, json_safe
from nlpsych_app.components import diagnostics_panel, full_controls, section_header, tab_strip
from nlpsych_app.state import PROJECT_KEY


_WORKSPACE_FOR_TYPE = {
    "data_exploration": "Data", "linguistic_descriptives": "Data", "scale_scoring": "Measures", "efa": "Measures",
    "representation": "Language", "projection": "Language", "projection_robustness": "Language",
    "representation_comparison": "Language", "structure": "Structure",
    "structure_stability": "Structure", "prediction": "Modeling",
}


def _subnav(project) -> str:
    return tab_strip(["Working variables", "Results", "Compare", "Project file"],
                     default="Results", key="project_view", project=project,
                     help="Inspect reusable variables and results, compare compatible analyses, or save and restore the project.")


def _show(saved, prefix):
    if saved.stale:
        st.warning(saved.stale_reason)
    st.caption(f"{saved.analysis_type.replace('_', ' ').title()} · saved {saved.created_at}")
    for title, figure in saved.result.figures.items():
        if figure is None:
            continue
        st.caption(title.replace("_", " ").title())
        st.plotly_chart(figure, width="stretch", key=f"{prefix}_{title}")
    if saved.result.tables:
        with st.expander("Result tables", expanded=False):
            for title, table in saved.result.tables.items():
                st.markdown(f"**{title.replace('_', ' ').title()}**")
                st.dataframe(table, width="stretch")
                st.download_button("Download table", table.to_csv(index=True),
                                   f"{saved.id}_{title.replace('::', '_')}.csv", "text/csv",
                                   key=f"{prefix}_table_{title}", help="Download this complete saved result table as CSV.")
    if saved.result.diagnostics:
        with st.expander("Checks and diagnostics", expanded=False):
            diagnostics_panel(saved.result.diagnostics)
    if full_controls():
        with st.expander("Technical configuration and provenance"):
            st.json(saved.configuration(), expanded=False)


def _working_variables(project) -> None:
    section_header("Working variables", "Uploaded and created variables available throughout the project.")
    records = []
    for name in project.frame:
        derived = project.derived_variables.get(name)
        dependents = [other for other, value in project.derived_variables.items() if name in value.inputs]
        used_by = [saved.name for saved in project.analyses.values() if name in saved.result.inputs]
        records.append({
            "Variable": name, "Source": "Created in NLPsych" if derived else "Uploaded",
            "Kind": derived.kind if derived else project.roles[name].role,
            "Inputs": ", ".join(derived.inputs) if derived else "",
            "Dependents": len(dependents) + len(used_by),
        })
    table = pd.DataFrame(records)
    query = st.text_input("Find a variable", key="project_variable_search",
                          help="Filter variables by name, source, kind, or input.")
    if query:
        table = table[table.astype(str).apply(lambda row: row.str.contains(query, case=False, regex=False).any(), axis=1)]
    st.dataframe(table, hide_index=True, width="stretch")
    derived_names = list(project.derived_variables)
    if derived_names:
        chosen = st.selectbox("Created variable", derived_names, key="project_variable_choice",
                              help="Choose a created variable to inspect its definition and downstream use.")
        variable = project.derived_variables[chosen]
        dependents = [name for name, item in project.derived_variables.items() if chosen in item.inputs]
        analyses = [saved.name for saved in project.analyses.values() if chosen in saved.result.inputs]
        st.caption(f"Built from {', '.join(variable.inputs) or 'recorded inputs unavailable'} · {variable.kind}")
        if dependents or analyses:
            st.warning("Removing this variable will also remove derived dependents and mark saved results stale. "
                       + "Affected: " + ", ".join(dependents + analyses))
        if full_controls():
            with st.expander("Definition"):
                st.json(json_safe(variable.definition), expanded=False)
        left, middle, right = st.columns(3)
        if left.button("Use as Modeling outcome", key="project_variable_outcome",
                       help="Open Modeling with this variable selected as the outcome."):
            st.session_state["prediction_target"] = chosen
            st.session_state["workspace_navigation"] = "Modeling"
            st.rerun()
        if middle.button("Add as predictor", key="project_variable_predictor",
                         help="Add this variable to the guided Modeling predictor selection and open Modeling."):
            selected = list(st.session_state.get("prediction_guided_variables", []))
            st.session_state["prediction_guided_variables"] = list(dict.fromkeys(selected + [chosen]))
            st.session_state["workspace_navigation"] = "Modeling"
            st.rerun()
        if right.button("Remove created variable", key="project_variable_remove",
                        help="Remove this variable and invalidate results that depend on it."):
            project.remove_derived(chosen)
            st.rerun()


def _drafts(project, drafts) -> None:
    if not drafts:
        return
    st.markdown("### Rerun drafts")
    st.caption("Drafts are independent copies. Running one creates a new saved result and leaves the original unchanged.")
    for identifier, draft in list(drafts.items()):
        with st.expander(draft["name"], expanded=True):
            name = st.text_input("New result name", draft["name"], key=f"draft_name_{identifier}",
                                 help="Name for the replayed analysis result.")
            if full_controls():
                settings_text = st.text_area("Analysis settings (JSON)", json.dumps(json_safe(draft["settings"]), indent=2),
                                             height=200, key=f"draft_settings_{identifier}",
                                             help="Edit recorded method settings before replaying this result.")
            else:
                settings_text = json.dumps(json_safe(draft["settings"]))
                st.info("Switch to Full controls in the sidebar to edit the raw replay settings.")
            allow_downloads = st.checkbox("Allow downloading the recorded language model if needed",
                                          key=f"draft_download_{identifier}",
                                          help="Permit a model download only if this replay requires a representation model not available locally.")
            if st.button("Run as new result", key=f"draft_run_{identifier}",
                         help="Replay this configuration and save the outcome as a separate result."):
                try:
                    settings = json.loads(settings_text)
                    if not isinstance(settings, dict):
                        raise ValueError("Settings must be a JSON object.")
                    configuration = deepcopy(draft)
                    configuration["settings"] = settings
                    from nlpsych.reporting import replay_analysis
                    with st.spinner("Replaying the recorded analysis…"):
                        result = replay_analysis(project, configuration, allow_model_downloads=allow_downloads)
                    project.save_analysis(result, name)
                    st.success("Saved a new independent result.")
                except (ValueError, TypeError, KeyError, ImportError, RuntimeError) as error:
                    st.error(f"The configuration could not be replayed: {error}")
            if st.button("Discard draft", key=f"draft_discard_{identifier}",
                         help="Remove this draft without changing saved results."):
                del drafts[identifier]
                st.rerun()


def _results(project) -> None:
    section_header("Results", "Reopen, annotate, report, rerun, export, or remove saved research results.")
    project.refresh_staleness()
    drafts = project.configurations.setdefault("analysis_drafts", {})
    if not project.analyses:
        st.info("Save a result from a workspace to collect it here for reporting, comparison, and reruns.")
        _drafts(project, drafts)
        return
    table = pd.DataFrame([{
        "Name": saved.name, "Type": saved.analysis_type.replace("_", " ").title(),
        "Status": "Stale" if saved.stale else "Current", "In report": saved.include_in_report,
        "Saved": saved.created_at,
    } for saved in project.analyses.values()])
    st.dataframe(table, hide_index=True, width="stretch")
    identifier = st.selectbox("Saved result", list(project.analyses),
                              format_func=lambda item: project.analyses[item].name, key="history_selected",
                              help="Choose a result to inspect and manage.")
    saved = project.analyses[identifier]
    name = st.text_input("Name", saved.name, key=f"saved_name_{identifier}", help="Rename this saved result.")
    if name.strip() and name.strip() != saved.name:
        project.rename_analysis(identifier, name)
    saved.researcher_note = st.text_area(
        "Researcher note", saved.researcher_note, key=f"saved_note_{identifier}",
        placeholder="Optional context or interpretation written by the researcher…",
        help="Your note is labeled as researcher-authored context in project metadata and reports.",
    )
    saved.include_in_report = st.checkbox("Include in report", saved.include_in_report,
                                          key=f"saved_include_{identifier}",
                                          help="Include this current result in generated reports.")
    dependencies = saved.result.provenance.get("analysis_dependencies", [])
    downstream = [entry.name for entry in project.analyses.values()
                  if identifier in entry.result.provenance.get("analysis_dependencies", [])]
    if dependencies:
        st.caption("Uses: " + ", ".join(project.analyses[item].name for item in dependencies if item in project.analyses))
    if downstream:
        st.caption("Used by: " + ", ".join(downstream))
    actions = st.columns(4)
    actions[0].download_button("Export config", json.dumps(saved.configuration(), indent=2),
                               f"analysis_{identifier}.json", "application/json", key=f"saved_export_{identifier}",
                               help="Download this result's reproducible configuration as JSON.")
    if actions[1].button("Rerun copy", key=f"saved_duplicate_{identifier}",
                         help="Create an editable replay draft while preserving this saved result."):
        draft_id = uuid4().hex
        drafts[draft_id] = deepcopy(saved.configuration())
        drafts[draft_id]["name"] = saved.name + " copy"
        st.session_state["workspace_navigation"] = _WORKSPACE_FOR_TYPE.get(saved.analysis_type, "Project")
        st.success("Created a rerun draft. Its original result remains unchanged.")
    if actions[2].button("Open workspace", key=f"saved_open_{identifier}",
                         help="Open the workspace that created this kind of result."):
        st.session_state["workspace_navigation"] = _WORKSPACE_FOR_TYPE.get(saved.analysis_type, "Project")
        st.rerun()
    delete_help = "Remove this result. Dependent saved results will be marked stale." if downstream else "Remove this result from the project."
    if actions[3].button("Delete", key=f"saved_delete_{identifier}", help=delete_help):
        project.delete_analysis(identifier)
        st.rerun()
    _show(saved, "project_result")
    _drafts(project, drafts)


def _compare(project) -> None:
    section_header("Compare results", "Place compatible saved results side by side without implying that unlike quantities are rankable.")
    current = {identifier: saved for identifier, saved in project.analyses.items() if not saved.stale}
    if len(current) < 2:
        st.info("At least two current saved results are needed for comparison.")
        return
    kind = st.selectbox("Result type", sorted({saved.analysis_type for saved in current.values()}),
                        format_func=lambda value: value.replace("_", " ").title(), key="project_compare_type",
                        help="Only results of the same type are offered together.")
    compatible = {identifier: saved for identifier, saved in current.items() if saved.analysis_type == kind}
    selections = st.multiselect("Results", list(compatible), format_func=lambda item: compatible[item].name,
                                max_selections=3, key="history_compare",
                                help="Choose two or three current results of this type.")
    if len(selections) < 2:
        st.info("Choose at least two results to compare their settings and outputs.")
        return
    for column, identifier in zip(st.columns(len(selections)), selections):
        with column:
            saved = compatible[identifier]
            st.markdown(f"**{saved.name}**")
            if saved.researcher_note:
                st.caption("Researcher note: " + saved.researcher_note)
            if full_controls():
                st.json(json_safe(saved.result.settings), expanded=False)
            _show(saved, f"project_compare_{identifier}")


def _project_file(project) -> None:
    section_header("Project file", "Save or restore the full portable research workspace.")
    st.info("A .nlpsych file includes the uploaded dataset, created variables, saved results, annotations, and stable controls. "
            "It can contain sensitive row-level text and predictions; store and share it as carefully as the source data.")
    omissions = sum("model" in saved.result.results for saved in project.analyses.values())
    st.caption(f"Format {PROJECT_FORMAT} · {len(project.frame):,} observations · {len(project.analyses)} saved results"
               + (f" · {omissions} fitted runtime model(s) will require rerunning for model-dependent new figures" if omissions else ""))
    signature = configuration_hash({
        "revision": project.revision, "name": project.name,
        "analyses": [(key, saved.name, saved.created_at, saved.include_in_report, saved.researcher_note)
                     for key, saved in project.analyses.items()],
    })
    if st.button("Prepare project file", key="project_archive_build",
                 help="Build a validated portable archive. No fitted Python objects or executable code are included."):
        try:
            with st.spinner("Packaging project data and results…"):
                payload = build_project_archive(project)
            st.session_state["project_archive_cache"] = {"signature": signature, "bytes": payload}
        except (ValueError, TypeError, OSError) as error:
            st.error(f"The project file could not be built: {error}")
    cached = st.session_state.get("project_archive_cache")
    if cached and cached.get("signature") == signature:
        size = len(cached["bytes"])
        st.success(f"Project file ready ({size / 1024 / 1024:.1f} MB).")
        st.download_button("Download .nlpsych project", cached["bytes"], "nlpsych_project.nlpsych",
                           "application/zip", key="project_archive_download",
                           help="Download the portable project snapshot.")
    st.divider()
    uploaded = st.file_uploader("Open another .nlpsych project", type=["nlpsych"], key="project_archive_replace_upload",
                                help="Choose a project archive. It is fully validated before the current session changes.")
    if uploaded is not None and st.button("Open and replace current session", key="project_archive_replace",
                                          help="Replace this in-memory project after the selected archive passes validation."):
        try:
            restored = load_project_archive(uploaded.getvalue())
            st.session_state[PROJECT_KEY] = restored
            st.session_state["upload_fingerprint"] = "project:" + hashlib.sha256(uploaded.getvalue()).hexdigest()
            st.session_state["workspace_navigation"] = "Data"
            st.rerun()
        except (ValueError, TypeError, OSError) as error:
            st.error(f"The project could not be opened: {error}")


def render(project):
    section_header("Project", "Manage reusable variables, saved results, comparisons, reruns, and the portable project file.")
    view = _subnav(project)
    if view == "Working variables":
        _working_variables(project)
    elif view == "Results":
        _results(project)
    elif view == "Compare":
        _compare(project)
    else:
        _project_file(project)
