"""Structured V2 reporting and reproducibility."""

from .composition import (
    block_statuses,
    default_blocks,
    eligible_analyses,
    export_disclosure,
    make_report_result,
    render_composed_html,
    render_composed_markdown,
)
from .manifest import build_manifest
from .render import methods_text, selected_analyses
from .reproduce import replay_analysis, replay_capability
from .verify import verify_project

__all__ = [
    "methods_text",
    "selected_analyses",
    "build_manifest",
    "replay_capability",
    "replay_analysis",
    "verify_project",
    "block_statuses",
    "default_blocks",
    "eligible_analyses",
    "export_disclosure",
    "make_report_result",
    "render_composed_html",
    "render_composed_markdown",
]
