"""Versioned, source-linked Plotly figure revisions and safe multipanels."""

from __future__ import annotations

import math
from copy import deepcopy
from hashlib import sha256

import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

SUPPORTED_PANEL_TRACES = {"scatter", "bar", "histogram", "box", "violin", "heatmap"}
PALETTES = {
    "brand": ["#7157d9", "#4f7ee8", "#38a89d", "#82b64b", "#d89b3d", "#ca5f7d", "#65758b"],
    "plotly": ["#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3", "#ff6692"],
    "safe": ["#88ccee", "#cc6677", "#ddcc77", "#117733", "#332288", "#aa4499", "#44aa99"],
    "pastel": ["#a8dadc", "#bdb2ff", "#ffd6a5", "#ffadad", "#caffbf", "#9bf6ff", "#ffc6ff"],
}


def trace_hash(figure) -> str:
    """Hash scientific traces independently from mutable presentation layout."""
    payload = pio.to_json(
        go.Figure(data=figure.data), validate=True, remove_uids=True, pretty=False
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def apply_appearance(figure, appearance: dict) -> go.Figure:
    """Return a presentation-only copy without editing trace data."""
    output = go.Figure(deepcopy(figure))
    title = appearance.get("title") or ""
    subtitle = appearance.get("subtitle") or ""
    title_text = title + (f"<br><sup>{subtitle}</sup>" if subtitle else "")
    legend_positions = {
        "top": {"orientation": "h", "x": 0, "y": 1.02, "xanchor": "left", "yanchor": "bottom"},
        "bottom": {"orientation": "h", "x": 0, "y": -0.18, "xanchor": "left", "yanchor": "top"},
        "right": {"orientation": "v", "x": 1.02, "y": 1, "xanchor": "left", "yanchor": "top"},
        "none": {},
    }
    position = appearance.get("legend_position", "top")
    output.update_layout(
        title={"text": title_text or None, "x": 0.02, "xanchor": "left"},
        template=appearance.get("template", "plotly_white"),
        showlegend=bool(appearance.get("show_legend", True)) and position != "none",
        legend={
            **legend_positions.get(position, legend_positions["top"]),
            "title": {"text": appearance.get("legend_title") or None},
        },
        width=appearance.get("width"),
        height=int(appearance.get("height", 520)),
        font={
            "family": appearance.get("font_family", "Arial"),
            "size": int(appearance.get("font_size", 14)),
        },
        paper_bgcolor=appearance.get("paper_bgcolor", "white"),
        plot_bgcolor=appearance.get("plot_bgcolor", "white"),
        margin={
            "l": int(appearance.get("margin_left", 58)),
            "r": int(appearance.get("margin_right", 32)),
            "t": int(appearance.get("margin_top", 82)),
            "b": int(appearance.get("margin_bottom", 56)),
        },
    )
    if appearance.get("x_label") is not None:
        output.update_xaxes(title_text=appearance["x_label"] or None)
    if appearance.get("y_label") is not None:
        output.update_yaxes(title_text=appearance["y_label"] or None)
    output.update_xaxes(
        range=appearance.get("x_range"),
        tickformat=appearance.get("x_tick_format") or None,
        showgrid=bool(appearance.get("show_grid", True)),
    )
    output.update_yaxes(
        range=appearance.get("y_range"),
        tickformat=appearance.get("y_tick_format") or None,
        showgrid=bool(appearance.get("show_grid", True)),
    )
    palette_name = appearance.get("categorical_palette")
    palette = PALETTES.get(palette_name, PALETTES["brand"])
    for index, trace in enumerate(output.data):
        if trace.type in {"scatter", "scattergl"}:
            if appearance.get("marker_size") is not None:
                trace.marker.size = float(appearance["marker_size"])
            if appearance.get("marker_opacity") is not None:
                trace.marker.opacity = float(appearance["marker_opacity"])
            if appearance.get("marker_symbol") is not None:
                trace.marker.symbol = appearance["marker_symbol"]
            if appearance.get("continuous_scale") and (
                getattr(trace.marker, "colorscale", None) is not None
                or getattr(trace.marker, "showscale", False)
            ):
                trace.marker.colorscale = appearance["continuous_scale"]
            elif palette_name and not isinstance(
                getattr(trace.marker, "color", None), (list, tuple)
            ):
                trace.marker.color = palette[index % len(palette)]
            if appearance.get("line_width") is not None:
                trace.line.width = float(appearance["line_width"])
        elif trace.type in {"bar", "histogram", "box", "violin"}:
            if appearance.get("marker_opacity") is not None:
                trace.marker.opacity = float(appearance["marker_opacity"])
            if palette_name:
                trace.marker.color = palette[index % len(palette)]
            if appearance.get("line_width") is not None and hasattr(trace, "line"):
                trace.line.width = float(appearance["line_width"])
        elif trace.type == "heatmap" and appearance.get("continuous_scale"):
            trace.colorscale = appearance["continuous_scale"]
        if appearance.get("sanitize_hover"):
            trace.hovertext = None
            trace.hovertemplate = None
            trace.customdata = None
    annotations = [
        item
        for item in list(output.layout.annotations or ())
        if getattr(item, "name", None) != "nlpsych_user_annotation"
    ]
    if appearance.get("annotation_text"):
        annotations.append(
            go.layout.Annotation(
                name="nlpsych_user_annotation",
                text=appearance["annotation_text"],
                xref="paper",
                yref="paper",
                x=1,
                y=0,
                xanchor="right",
                yanchor="bottom",
                showarrow=False,
                font={"size": max(8, int(appearance.get("font_size", 14)) - 2)},
            )
        )
    output.update_layout(annotations=annotations)
    return output


def _validate_panel(figure) -> None:
    types = {trace.type for trace in figure.data}
    unsupported = types - SUPPORTED_PANEL_TRACES
    if unsupported:
        raise ValueError(
            f"Multipanel editing does not support trace families: {sorted(unsupported)}."
        )
    layout = figure.layout.to_plotly_json()
    extra_axes = [
        name
        for name in layout
        if (name.startswith("xaxis") or name.startswith("yaxis")) and name not in {"xaxis", "yaxis"}
    ]
    if extra_axes:
        raise ValueError(
            "Faceted, secondary-axis, or already-multipanel figures remain available independently but cannot be nested."
        )
    if layout.get("annotations"):
        raise ValueError(
            "Figures with source annotations cannot be composed until annotation-coordinate adaptation is supported."
        )


def compose_figures(figures, labels, *, columns=2, appearance=None) -> go.Figure:
    """Compose 1–12 compatible source figures without recomputing traces."""
    figures, labels = list(figures), list(labels)
    if not 1 <= len(figures) <= 12:
        raise ValueError("Multipanels require between one and twelve source figures.")
    if len(labels) != len(figures):
        raise ValueError("Every panel needs one label.")
    if not 1 <= int(columns) <= 4:
        raise ValueError("Multipanel columns must be between one and four.")
    for figure in figures:
        _validate_panel(figure)
    columns = min(int(columns), len(figures))
    rows = math.ceil(len(figures) / columns)
    appearance = appearance or {}
    if appearance.get("show_panel_letters", True):
        labels = [f"{chr(65 + index)} · {label}" for index, label in enumerate(labels)]
    output = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=labels,
        horizontal_spacing=float(appearance.get("horizontal_spacing", 0.10)),
        vertical_spacing=float(appearance.get("vertical_spacing", 0.14)),
    )
    for index, child in enumerate(figures):
        row, column = index // columns + 1, index % columns + 1
        for trace in child.data:
            copied = deepcopy(trace)
            if len(figures) > 1 and getattr(copied, "showscale", None) is not None:
                copied.showscale = False
            output.add_trace(copied, row=row, col=column)
        xaxis, yaxis = child.layout.xaxis, child.layout.yaxis
        output.update_xaxes(
            title_text=getattr(getattr(xaxis, "title", None), "text", None), row=row, col=column
        )
        output.update_yaxes(
            title_text=getattr(getattr(yaxis, "title", None), "text", None), row=row, col=column
        )
    output.update_layout(
        title={"text": appearance.get("title") or None, "x": 0.02, "xanchor": "left"},
        template=appearance.get("template", "plotly_white"),
        showlegend=bool(appearance.get("show_legend", False)),
        height=int(appearance.get("height", max(440, rows * 360))),
        font={
            "family": appearance.get("font_family", "Arial"),
            "size": int(appearance.get("font_size", 13)),
        },
        paper_bgcolor=appearance.get("paper_bgcolor", "white"),
        plot_bgcolor=appearance.get("plot_bgcolor", "white"),
        margin={"l": 52, "r": 30, "t": 82, "b": 50},
    )
    return output


def source_figure(project, analysis_id: str, figure_name: str):
    saved = project.analyses.get(analysis_id)
    if saved is None or saved.stale:
        raise ValueError("A source analysis is missing or stale.")
    if figure_name == "__projection__":
        from nlpsych_web.adapters import projection_source_from_project
        from nlpsych_web.figures import build_projection_figure

        return build_projection_figure(projection_source_from_project(project, analysis_id))
    figure = saved.result.figures.get(figure_name)
    if figure is None or not hasattr(figure, "to_plotly_json"):
        raise ValueError("The selected source is not an available Plotly figure.")
    return figure


def rebuild_figure(project, result):
    """Rebuild a saved figure result from its pinned project sources and spec."""
    spec = result.settings.get("figure_spec", {})
    kind = spec.get("kind")
    if kind == "styled_copy":
        source = spec["sources"][0]
        return apply_appearance(
            source_figure(project, source["analysis_id"], source["figure_name"]), spec["appearance"]
        )
    if kind == "multipanel":
        sources = spec["sources"]
        return compose_figures(
            [source_figure(project, item["analysis_id"], item["figure_name"]) for item in sources],
            [item["label"] for item in sources],
            columns=spec["columns"],
            appearance=spec["appearance"],
        )
    raise ValueError(
        "This saved result does not have a supported source-linked figure specification."
    )
