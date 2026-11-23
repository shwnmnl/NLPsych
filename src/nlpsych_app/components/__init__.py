"""Small shared presentation primitives for the research workspaces."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from copy import deepcopy
import re
from nlpsych_app.state.widgets import st


def full_controls() -> bool:
    """Return whether the user has chosen the persistent Full controls view."""
    return st.session_state.get("ui_detail_level", "Guided") == "Full"


def retained_control(project, key: str, default):
    """Use a persisted Full-control value while the Guided interface hides it."""
    return deepcopy(project.configurations.get("widget_controls", {}).get(key, default))


def hidden_controls_notice(project, defaults: dict[str, object]) -> None:
    controls = project.configurations.get("widget_controls", {})
    changed = [key for key, default in defaults.items() if key in controls and controls[key] != default]
    if changed and not full_controls():
        st.info("This workflow is using previously selected Full-control settings. Switch to Full in the sidebar to review or reset them.")


def workspace_link(label: str, workspace: str, *, key: str, help: str) -> None:
    """Render an in-app navigation button without coupling workspaces together."""
    def navigate():
        st.session_state["workspace_navigation"] = workspace
    st.button(label, key=key, on_click=navigate, help=help)


def tab_strip(options, *, key: str, default=None, help: str = "", project=None) -> str:
    """Stateful, testable button navigation with tab-like visual hierarchy."""
    options = list(options)
    if not options:
        raise ValueError("A tab strip needs at least one option.")
    default = default if default in options else options[0]
    saved = project.configurations.get("navigation", {}).get(key) if project is not None else None
    current = st.session_state.get(key, saved if saved in options else default)
    if current not in options:
        current = default
    st.session_state[key] = current
    columns = st.columns(len(options), gap="small")
    for column, option in zip(columns, options):
        suffix = re.sub(r"[^a-z0-9]+", "_", option.lower()).strip("_")
        def select(value=option):
            st.session_state[key] = value
            if project is not None:
                project.configurations.setdefault("navigation", {})[key] = value
        column.button(option, key=f"nav_{key}_{suffix}", use_container_width=True,
                      type="primary" if option == current else "secondary",
                      on_click=select, help=help)
    if project is not None:
        project.configurations.setdefault("navigation", {})[key] = current
    return current


def workflow_step(number: int, title: str, description: str = "") -> None:
    st.markdown(f"<div class='nlpsych-step'><span>{number}</span><strong>{title}</strong></div>",
                unsafe_allow_html=True)
    if description:
        st.caption(description)

CONTROL_HELP = {
    "analysis_name": "Name used in saved analyses, reports, and downloads.",
    "download_table": "Download the complete table shown here as CSV.",
    "include_report": "Include this current saved analysis in the generated report.",
    "advanced": "Optional controls for reproducibility, model behavior, or figure styling.",
}


def section_header(title: str, description: str = "") -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def diagnostics_panel(diagnostics, *, expanded: bool = True) -> None:
    if not diagnostics:
        st.caption("No issues identified by the checks performed.")
        return
    for diagnostic in diagnostics:
        if is_dataclass(diagnostic):
            diagnostic = asdict(diagnostic)
        if isinstance(diagnostic, dict):
            severity = diagnostic.get("severity", "info")
            message = diagnostic.get("message", "")
            variables = diagnostic.get("variables", ())
            if variables:
                message += " Variables: " + ", ".join(map(str, variables)) + "."
        else:
            severity, message = "info", str(diagnostic)
        renderer = {"error": st.error, "action_required": st.error, "warning": st.warning,
                    "concern": st.warning, "success": st.success}.get(severity, st.info)
        renderer(message)


def empty_state(message: str) -> None:
    st.info(message)


def metric_cards(metrics: dict) -> None:
    if metrics:
        for column, (label, value) in zip(st.columns(len(metrics)), metrics.items()):
            column.metric(label, value)


def advanced_settings(label: str = "Advanced"):
    return st.expander(label)


def help_text(key: str, fallback: str = "") -> str:
    return CONTROL_HELP.get(key, fallback)


def note_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="nlpsych-note-card">
          <div class="nlpsych-note-title">{title}</div>
          <div class="nlpsych-note-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def appearance_settings(key: str = "figure", *, default_title: str = "", publication: bool = False) -> dict:
    with st.expander("Appearance"):
        title = st.text_input("Figure title", default_title, key=f"{key}_title",
                              help="Optional title displayed above the figure.")
        left, right = st.columns(2)
        with left:
            template = st.selectbox("Theme", ["plotly_white", "simple_white", "plotly_dark"], key=f"{key}_theme",
                                    help="Plotly theme used for the rendered figure.")
            palette = st.selectbox("Palette", ["Safe", "Plotly", "Set2", "Dark2"], key=f"{key}_palette",
                                   help="Categorical color palette used for groups or classes.")
            font_size = st.slider("Font size", 10, 26, 14, key=f"{key}_font",
                                  help="Text size inside the figure.")
            font_family = st.selectbox("Font family", ["Arial", "Helvetica", "Times New Roman", "Georgia"],
                                       key=f"{key}_font_family", help="Typeface used for titles, axes, and annotations.") if publication else "Arial"
            marker_size = st.slider("Marker size", 3, 18, 7, key=f"{key}_marker",
                                    help="Point size for scatter-style figures.")
            show_legend = st.checkbox("Show legend", True, key=f"{key}_legend",
                                      help="Show or hide the legend for grouped figures.")
        with right:
            height = st.slider("Figure height", 300, 1000, 520, 20, key=f"{key}_height",
                               help="Rendered figure height in pixels.")
            opacity = st.slider("Opacity", 0.15, 1.0, 0.7, 0.05, key=f"{key}_opacity",
                                help="Point opacity; lower values help when many points overlap.")
            grid = st.checkbox("Show grid", True, key=f"{key}_grid",
                               help="Show or hide axis grid lines.")
            x_label = st.text_input("X axis label (optional)", key=f"{key}_xlabel",
                                    help="Override the default horizontal axis label.")
            y_label = st.text_input("Y axis label (optional)", key=f"{key}_ylabel",
                                    help="Override the default vertical axis label.")
            width = st.slider("Figure width", 600, 1800, 1100, 50, key=f"{key}_width",
                              help="Exported figure width in pixels.") if publication else None
            margin = st.slider("Outer margin", 20, 140, 55, 5, key=f"{key}_margin",
                               help="Whitespace around the complete figure in pixels.") if publication else 55
            legend_orientation = st.selectbox("Legend layout", ["v", "h"],
                                              format_func=lambda value: "Vertical" if value == "v" else "Horizontal",
                                              key=f"{key}_legend_orientation",
                                              help="Arrange legend entries vertically or horizontally.") if publication else "v"
            export_scale = st.slider("Static export scale", 1, 4, 2, key=f"{key}_export_scale",
                                     help="Resolution multiplier used for PNG export.") if publication else 2
    return dict(title=title, template=template, palette=palette, font_size=font_size,
                marker_size=marker_size, height=height, opacity=opacity, show_grid=grid,
                x_label=x_label, y_label=y_label, show_legend=show_legend,
                font_family=font_family, width=width, margin=margin,
                legend_orientation=legend_orientation, export_scale=export_scale,
                paper_bgcolor="white", plot_bgcolor="white")


def provenance_summary(provenance) -> None:
    with st.expander("Provenance"):
        st.json(asdict(provenance) if is_dataclass(provenance) else provenance, expanded=False)


def download_table(table, filename: str, *, key: str | None = None) -> None:
    st.download_button("Download table", table.to_csv(index=True).encode("utf-8"),
                       filename, "text/csv", key=key or f"download_{filename}",
                       help=CONTROL_HELP["download_table"])


def saved_analysis_card(analysis) -> None:
    name = getattr(analysis, "name", "Saved analysis")
    st.markdown(f"**{name}**")
    result = getattr(analysis, "result", analysis)
    st.caption(getattr(result, "analysis_type", "Analysis"))
