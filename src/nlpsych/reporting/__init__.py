"""Structured V2 reporting and reproducibility; no Streamlit dependency."""
from .render import methods_text, render_html, render_markdown, selected_analyses
from .manifest import build_bundle, build_manifest, reproduction_script
from .reproduce import replay_project, replay_capability, replay_analysis
from .composition import (
    build_composed_bundle,
    block_statuses,
    default_blocks,
    eligible_analyses,
    export_disclosure,
    make_report_result,
    render_composed_html,
    render_composed_markdown,
)

__all__ = ["methods_text", "render_html", "render_markdown", "selected_analyses", "build_bundle",
           "build_manifest", "reproduction_script", "replay_project", "replay_capability", "replay_analysis",
           "build_composed_bundle", "block_statuses", "default_blocks", "eligible_analyses", "export_disclosure",
           "make_report_result", "render_composed_html", "render_composed_markdown"]
