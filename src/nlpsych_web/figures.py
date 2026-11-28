"""Python-authoritative figure construction for the web vertical slice."""

from __future__ import annotations

from collections import defaultdict
from html import escape
from textwrap import wrap
from typing import Iterable

import plotly.graph_objects as go

from .adapters import ProjectionRecord, ProjectionSource
from .contracts import FigureSpec

_COLORS = {
    "Grounded": "#4f8f91",
    "Reflection": "#d6a45f",
    "Vigilant": "#ad625f",
    "All observations": "#4f8f91",
}
_HOVER_TEXT_LIMIT = 320
_HOVER_LINE_WIDTH = 48


def projection_hover_text(source_index: object, text: object) -> str:
    """Return a bounded, escaped Plotly hover label with explicit line breaks."""
    normalized = " ".join(str(text).split())
    truncated = len(normalized) > _HOVER_TEXT_LIMIT
    visible = normalized[:_HOVER_TEXT_LIMIT].rstrip()
    if truncated:
        visible += "…"
    lines = wrap(
        visible or "—",
        width=_HOVER_LINE_WIDTH,
        break_long_words=True,
        break_on_hyphens=False,
    )
    return f"<b>{escape(str(source_index))}</b><br>" + "<br>".join(escape(line) for line in lines)


def _trace(name: str, records: Iterable[ProjectionRecord], spec: FigureSpec) -> go.Scatter:
    selected = list(records)
    labels = [record.source_index if spec.show_labels else "" for record in selected]
    return go.Scatter(
        x=[record.x for record in selected],
        y=[record.y for record in selected],
        mode="markers+text" if spec.show_labels else "markers",
        name=name,
        text=labels,
        textposition="top center",
        customdata=[[record.id, record.source_index] for record in selected],
        marker={
            "size": spec.point_size,
            "opacity": spec.opacity,
            "color": _COLORS.get(name, "#4f8f91"),
            "line": {"width": 1.5, "color": "#ffffff"},
        },
        hovertext=[
            projection_hover_text(record.source_index, record.texts[next(iter(record.texts))])
            for record in selected
        ],
        hovertemplate="%{hovertext}<extra>%{fullData.name}</extra>",
        hoverlabel={"align": "left", "font": {"size": 12}},
    )


def build_projection_figure(source: ProjectionSource, spec: FigureSpec | None = None) -> go.Figure:
    """Regenerate one Plotly figure from a saved source plus presentation spec."""
    spec = spec or FigureSpec()
    figure = go.Figure()
    available = {key for record in source.records for key in record.metadata}
    color_by = spec.color_by
    if color_by == "group" and color_by not in available:
        color_by = "none"
    if color_by not in {"none", *available}:
        raise ValueError(
            f"Color variable {color_by!r} is unavailable or not eligible for this projection."
        )
    if color_by != "none" and all(
        value is None or isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in (record.metadata.get(color_by) for record in source.records)
    ):
        trace = _trace(color_by, source.records, spec)
        trace.marker.color = [record.metadata.get(color_by) for record in source.records]
        trace.marker.colorscale = "Viridis"
        trace.marker.showscale = True
        trace.marker.colorbar = {"title": color_by.replace("_", " ")}
        figure.add_trace(trace)
    elif color_by != "none":
        grouped: dict[str, list[ProjectionRecord]] = defaultdict(list)
        for record in source.records:
            grouped[
                str(
                    record.metadata.get(color_by)
                    if record.metadata.get(color_by) is not None
                    else "Missing"
                )
            ].append(record)
        if len(grouped) > 24:
            raise ValueError(
                f"Color variable {color_by!r} has more than 24 displayed levels; choose a lower-cardinality variable."
            )
        for name in sorted(grouped):
            figure.add_trace(_trace(name, grouped[name], spec))
    else:
        figure.add_trace(_trace("All observations", source.records, spec))
    figure.update_layout(
        title={"text": spec.title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        dragmode="pan",
        hovermode="closest",
        clickmode="event+select",
        # Leave distinct vertical bands for Plotly's title and horizontal legend.
        # The React map keeps this same 96 px minimum for older saved figures.
        margin={"l": 24, "r": 18, "t": 96, "b": 28},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f9fbfb",
        uirevision=source.source_projection_id,
        meta={
            "project_id": source.project_id,
            "project_data_hash": source.project_data_hash,
            "source_representation_id": source.source_representation_id,
            "source_projection_id": source.source_projection_id,
            "figure_spec": spec.model_dump(mode="json"),
            "presentation_only": True,
        },
    )
    method = source.projection_method.upper()
    # The 2D units carry no meaning, so no tick numbers; the title says what the axes are.
    figure.update_xaxes(
        showgrid=True,
        gridcolor="#e8eff0",
        zeroline=False,
        showticklabels=False,
        title_text=f"{method} dimension 1 (for looking only)",
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="#e8eff0",
        zeroline=False,
        showticklabels=False,
        title_text=f"{method} dimension 2",
    )
    return figure
