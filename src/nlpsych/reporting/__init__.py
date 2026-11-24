"""Structured V2 reporting and reproducibility."""

from .composition import (
    block_statuses,
    build_composed_bundle,
    default_blocks,
    eligible_analyses,
    export_disclosure,
    make_report_result,
    render_composed_html,
    render_composed_markdown,
)
from .manifest import build_bundle, build_manifest, reproduction_script
from .render import methods_text, render_html, render_markdown, selected_analyses
from .reproduce import replay_analysis, replay_capability, replay_project

__all__ = [
    "methods_text",
    "render_html",
    "render_markdown",
    "selected_analyses",
    "build_bundle",
    "build_manifest",
    "reproduction_script",
    "replay_project",
    "replay_capability",
    "replay_analysis",
    "build_composed_bundle",
    "block_statuses",
    "default_blocks",
    "eligible_analyses",
    "export_disclosure",
    "make_report_result",
    "render_composed_html",
    "render_composed_markdown",
]
