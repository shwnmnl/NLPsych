"""Narrative-first report preview and reproducibility exports."""
import json

import pandas as pd
from nlpsych_app.state.widgets import st
import streamlit.components.v1 as components

from nlpsych.reporting import build_bundle, build_manifest, render_html, render_markdown
from nlpsych.shared import configuration_hash
from nlpsych_app.components import diagnostics_panel, full_controls, section_header, tab_strip


def render(project):
    section_header("Report", "Build a readable account of the project, then export complete evidence and reproducibility artifacts.")
    if project.dataset is None:
        st.info("Upload a dataset in Data to begin a report.")
        return
    project.refresh_staleness()
    st.markdown("### 1. Choose report contents")
    st.caption("The data overview and scoring specifications are included automatically. Current saved results can be selected below.")
    if project.analyses:
        by_type = {}
        for identifier, saved in project.analyses.items():
            by_type.setdefault(saved.analysis_type, []).append((identifier, saved))
        for kind, entries in by_type.items():
            st.markdown(f"**{kind.replace('_', ' ').title()}**")
            for identifier, saved in entries:
                saved.include_in_report = st.checkbox(
                    saved.name + (" · stale" if saved.stale else ""), value=saved.include_in_report,
                    key="report_include_" + identifier,
                    help="Include this saved result in the report. Stale results remain excluded until rerun.",
                )
    else:
        st.info("Save results from the workspaces to add their methods, findings, and figures to this report.")

    st.markdown("### 2. Choose detail level")
    display_mode = tab_strip(
        ["Narrative only", "Narrative + figures", "Include inline tables"],
        default="Narrative + figures", key="report_display_mode", project=project,
        help="Tables are always exported as complete CSV artifacts. This choice only changes inline content.",
    )
    row_limit = 50
    if display_mode == "Include inline tables":
        row_limit = st.selectbox("Maximum inline rows per table", [25, 50, 200, 1000, "All"], index=1,
                                 key="report_row_limit",
                                 help="Limit report length while preserving every row in the reproducibility bundle.")
    max_rows = None if row_limit == "All" else int(row_limit)
    inline_tables = display_mode == "Include inline tables"
    inline_figures = display_mode in {"Narrative + figures", "Include inline tables"}
    table_placement = "appendix" if inline_tables else "inline"

    html = render_html(project, max_table_rows=max_rows, inline_tables=inline_tables,
                       inline_figures=inline_figures, table_placement=table_placement)
    markdown = render_markdown(project, max_table_rows=max_rows, inline_tables=inline_tables,
                               inline_figures=inline_figures, table_placement=table_placement)
    st.markdown("### 3. Preview")
    components.html(html, height=760, scrolling=True)

    st.markdown("### 4. Export")
    left, middle, right = st.columns(3)
    left.download_button("Download HTML", html, "nlpsych_report.html", "text/html", key="report_html",
                         help="Download the narrative report as a self-contained HTML file.")
    middle.download_button("Download Markdown", markdown, "nlpsych_report.md", "text/markdown", key="report_markdown",
                           help="Download the narrative report as editable Markdown.")
    manifest = build_manifest(project)
    right.download_button("Download manifest", json.dumps(manifest, indent=2, ensure_ascii=False),
                          "nlpsych_manifest.json", "application/json", key="report_manifest",
                          help="Download the machine-readable record of data, methods, dependencies, and replay support.")

    with st.expander("Reproducibility bundle and technical details", expanded=False):
        include_data = st.checkbox("Include uploaded dataset for replay", value=False, key="report_include_data",
                                   help="Include uploaded observations in the ZIP so reproduce.py can run without a separate data file.")
        st.caption("The bundle always contains complete result tables, available figures, configurations, a manifest, and reproduce.py. "
                   "It may contain row-level text or predictions. Uploaded observations are included only when selected.")
        signature = configuration_hash({
            "revision": project.revision, "title": project.name, "rows": max_rows,
            "include_data": include_data, "inline_tables": inline_tables,
            "inline_figures": inline_figures, "table_placement": table_placement,
            "analyses": [entry.configuration() for entry in project.analyses.values()],
        })
        if st.button("Build reproducibility bundle", key="report_build_bundle",
                     help="Create a ZIP with reports, complete CSV tables, figures, manifest, and a safe replay script."):
            try:
                with st.spinner("Collecting report artifacts and reproducibility records…"):
                    project.configurations["report.bundle"] = {
                        "signature": signature,
                        "bytes": build_bundle(project, include_data=include_data, max_table_rows=max_rows,
                                              inline_tables=inline_tables, inline_figures=inline_figures,
                                              table_placement=table_placement),
                    }
            except (ValueError, TypeError) as error:
                st.error(f"Bundle could not be created: {error}")
        bundle = project.configurations.get("report.bundle")
        if bundle and bundle["signature"] == signature:
            st.download_button("Download reproducibility bundle", bundle["bytes"], "nlpsych_reproducibility.zip",
                               "application/zip", key="report_bundle_download",
                               help="Download the generated reproducibility ZIP.")
        if full_controls():
            diagnostics_panel(project.audit.diagnostics)
            if manifest["analyses"]:
                st.dataframe(pd.DataFrame([
                    {"analysis": entry["name"], "type": entry["analysis_type"], "stale": entry["stale"],
                     "replay": entry["replay"]["status"], "replay requirements": entry["replay"]["reason"]}
                    for entry in manifest["analyses"]
                ]), hide_index=True, width="stretch")
            st.caption("Replay uses an explicit list of public package functions. It does not load pickled models or execute configuration text.")
