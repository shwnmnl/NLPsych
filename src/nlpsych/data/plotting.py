"""Plotly figures from already computed exploratory data and summaries."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def exploration_figure(
    frame,
    *,
    kind,
    x=None,
    y=None,
    group=None,
    facet=None,
    appearance=None,
    summaries=None,
    bins=30,
    regression=False,
    confidence_interval=False,
    correlation=None,
    hover_data=None,
):
    appearance, summaries = appearance or {}, summaries or {}
    palette = getattr(px.colors.qualitative, appearance.get("palette", "Safe"))
    facets = list(frame[facet].drop_duplicates()) if facet else []
    groups = list(frame[group].drop_duplicates()) if group else [None]
    colors = {value: palette[index % len(palette)] for index, value in enumerate(groups)}
    common = dict(
        color=group,
        facet_col=facet,
        facet_col_wrap=3 if facet else 0,
        color_discrete_sequence=palette,
        category_orders={facet: facets} if facet else {},
        hover_data=hover_data or None,
    )
    if kind == "Correlation":
        # Lower triangle only: the upper half repeats it.
        correlation = correlation.where(np.tril(np.ones(correlation.shape, dtype=bool)))
        fig = px.imshow(
            correlation,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
    elif kind == "POS composition":
        fig = px.bar(
            frame,
            x=x,
            y=y,
            color_discrete_sequence=[appearance.get("primary_color", palette[0])],
            hover_data=[
                column for column in ("count", "proportion", "denominator") if column in frame
            ],
        )
    elif kind == "Histogram":
        fig = px.histogram(frame, x=x, nbins=bins, barmode="overlay", **common)
    elif kind == "ECDF":
        fig = px.ecdf(frame, x=x, **common)
    elif kind in {"Count", "Bar"}:
        fig = px.histogram(frame, x=x, barmode="group", **common)
    elif kind == "Density":
        density_common = {
            **common,
            "color": summaries.get("group_key"),
            "facet_col": summaries.get("facet_key"),
            "category_orders": {summaries["facet_key"]: facets} if facet else {},
        }
        fig = px.line(summaries["densities"], x="value", y="density", **density_common)
        fig.update_xaxes(title=x)
    elif kind in {"Box", "Violin"}:
        plotter = px.box if kind == "Box" else px.violin
        fig = plotter(frame, x=group, y=x, points="outliers" if kind == "Box" else False, **common)
    else:
        fig = px.scatter(frame, x=x, y=y, opacity=appearance.get("opacity", 0.7), **common)
        fig.update_traces(marker_size=appearance.get("marker_size", 7))
        lines = summaries.get("lines")
        if regression and lines is not None and not lines.empty:
            nrows = math.ceil(len(facets) / 3) if facet else 1
            for fi, facet_value in enumerate(facets if facet else [None]):
                for group_value in groups:
                    subset = lines
                    if facet:
                        subset = subset.loc[subset[summaries["facet_key"]] == facet_value]
                    if group:
                        subset = subset.loc[subset[summaries["group_key"]] == group_value]
                    if subset.empty:
                        continue
                    color = colors[group_value]
                    placement = dict(row=nrows - fi // 3, col=fi % 3 + 1) if facet else {}
                    traces = []
                    if confidence_interval:
                        traces.extend(
                            [
                                go.Scatter(
                                    x=subset["x"],
                                    y=subset["lower"],
                                    mode="lines",
                                    line=dict(width=0),
                                    showlegend=False,
                                    hoverinfo="skip",
                                ),
                                go.Scatter(
                                    x=subset["x"],
                                    y=subset["upper"],
                                    mode="lines",
                                    line=dict(width=0),
                                    fill="tonexty",
                                    fillcolor=_transparent(color),
                                    showlegend=False,
                                    hoverinfo="skip",
                                ),
                            ]
                        )
                    traces.append(
                        go.Scatter(
                            x=subset["x"],
                            y=subset["mean"],
                            mode="lines",
                            line=dict(color=color),
                            name=f"OLS {group_value or ''}".strip(),
                            showlegend=False,
                        )
                    )
                    for trace in traces:
                        fig.add_trace(trace, **placement)
    fig.update_layout(
        title=appearance.get("title") or None,
        template=appearance.get("template", "plotly_white"),
        font=dict(
            family=appearance.get("font_family", "Arial"), size=appearance.get("font_size", 14)
        ),
        width=appearance.get("width"),
        height=appearance.get("height", 520),
        showlegend=appearance.get("show_legend", True),
        paper_bgcolor=appearance.get("paper_bgcolor", "white"),
        plot_bgcolor=appearance.get("plot_bgcolor", "white"),
        bargap=appearance.get("bar_gap", 0.1),
        legend=dict(
            orientation=appearance.get("legend_orientation", "v"),
            title_text=appearance.get("legend_title") or None,
            x=appearance.get("legend_x"),
            y=appearance.get("legend_y"),
        ),
        margin=dict(l=40, r=30, t=55, b=40),
    )
    if not group and kind in {"Scatter", "Histogram", "Box", "Violin", "Count", "Bar"}:
        fig.update_traces(marker_color=appearance.get("primary_color", palette[0]))
    if kind in {"Density", "ECDF"}:
        fig.update_traces(line_width=appearance.get("line_width", 2))
    if kind == "Scatter":
        fig.update_traces(
            marker_symbol=appearance.get("marker_symbol", "circle"),
            marker_line_width=appearance.get("marker_border_width", 0),
        )
        pairs = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        # Grouped scatters already draw a line per group; one overall line only when ungrouped.
        if (
            not group
            and appearance.get("fit_line", True)
            and len(pairs) > 2
            and pairs[x].nunique() > 1
        ):
            slope, intercept = np.polyfit(pairs[x], pairs[y], 1)
            r = float(np.corrcoef(pairs[x], pairs[y])[0, 1])
            span = np.array([pairs[x].min(), pairs[x].max()])
            fig.add_scatter(
                x=span,
                y=intercept + slope * span,
                mode="lines",
                name="Fit",
                line={"color": "#d55e00", "width": 2.5},
                hoverinfo="skip",
                showlegend=False,
            )
            fig.add_annotation(
                xref="x domain",
                yref="y domain",
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="top",
                showarrow=False,
                text=f"r = {r:.2f}, n = {len(pairs):,}",
                bgcolor="rgba(255,255,255,0.8)",
            )
    fig.update_xaxes(
        showgrid=appearance.get("show_grid", True),
        gridcolor=appearance.get("grid_color", "#E5E7EB"),
        # None lets Plotly keep category axes categorical; forcing "linear" blanks them.
        type=appearance.get("x_scale"),
        range=appearance.get("x_range"),
    )
    fig.update_yaxes(
        showgrid=appearance.get("show_grid", True),
        gridcolor=appearance.get("grid_color", "#E5E7EB"),
        type=appearance.get("y_scale"),
        range=appearance.get("y_range"),
    )
    if appearance.get("x_label"):
        fig.update_xaxes(title=appearance["x_label"])
    if appearance.get("y_label"):
        fig.update_yaxes(title=appearance["y_label"])
    subtitle = appearance.get("subtitle")
    if subtitle and not appearance.get("title"):
        fig.update_layout(title=f"<sup>{subtitle}</sup>")
    elif subtitle:
        fig.update_layout(title=f"{appearance['title']}<br><sup>{subtitle}</sup>")
    return fig


def multipanel_figure(figures, *, panel_titles=None, layout="2×2", appearance=None):
    """Combine one to four Plotly figures without recomputing their statistics."""
    figures = list(figures)
    if not 1 <= len(figures) <= 4:
        raise ValueError("Multipanel figures require between one and four panels.")
    appearance = appearance or {}
    panel_titles = list(panel_titles or [f"Panel {index + 1}" for index in range(len(figures))])
    if layout == "1×1":
        rows, cols, positions, specs = 1, 1, [(1, 1)], None
    elif layout == "1×2":
        rows, cols, positions, specs = 1, 2, [(1, 1), (1, 2)], None
    elif layout == "2×1":
        rows, cols, positions, specs = 2, 1, [(1, 1), (2, 1)], None
    elif layout == "Wide top":
        rows, cols = 2, 3
        specs = [[{"colspan": 3}, None, None], [{}, {}, {}]]
        positions = [(1, 1), (2, 1), (2, 2), (2, 3)]
    else:
        rows, cols, positions, specs = 2, 2, [(1, 1), (1, 2), (2, 1), (2, 2)], None
    if len(figures) > len(positions):
        raise ValueError(f"Layout {layout!r} has fewer cells than the requested panels.")
    positions = positions[: len(figures)]
    combined = make_subplots(
        rows=rows,
        cols=cols,
        specs=specs,
        subplot_titles=panel_titles[: len(figures)],
        horizontal_spacing=0.10,
        vertical_spacing=0.16,
    )
    panel_backgrounds = []
    for panel_index, (child, (row, col)) in enumerate(zip(figures, positions), start=1):
        for trace in child.data:
            trace = deepcopy(trace)
            if child.layout.showlegend is False:
                trace.showlegend = False
            if trace.type == "heatmap":
                trace.update(coloraxis=None, colorscale="RdBu", zmin=-1, zmax=1, showscale=False)
            combined.add_trace(trace, row=row, col=col)
        child_x = getattr(child.layout, "xaxis", None)
        child_y = getattr(child.layout, "yaxis", None)
        x_title = getattr(child_x, "title", None)
        y_title = getattr(child_y, "title", None)
        child_font = getattr(child.layout, "font", None)
        tickfont = dict(
            family=getattr(child_font, "family", None), size=getattr(child_font, "size", None)
        )
        combined.update_xaxes(
            title_text=getattr(x_title, "text", None),
            row=row,
            col=col,
            showgrid=getattr(child_x, "showgrid", True),
            gridcolor=getattr(child_x, "gridcolor", None),
            type=getattr(child_x, "type", None),
            range=getattr(child_x, "range", None),
            tickfont=tickfont,
        )
        combined.update_yaxes(
            title_text=getattr(y_title, "text", None),
            row=row,
            col=col,
            showgrid=getattr(child_y, "showgrid", True),
            gridcolor=getattr(child_y, "gridcolor", None),
            type=getattr(child_y, "type", None),
            range=getattr(child_y, "range", None),
            tickfont=tickfont,
        )
        panel_backgrounds.append((panel_index, getattr(child.layout, "plot_bgcolor", None)))
    combined.update_layout(
        title=appearance.get("title") or None,
        template=appearance.get("template", "plotly_white"),
        font=dict(
            family=appearance.get("font_family", "Arial"), size=appearance.get("font_size", 14)
        ),
        height=appearance.get("height", 720),
        width=appearance.get("width"),
        showlegend=appearance.get("show_legend", True),
        legend=dict(orientation=appearance.get("legend_orientation", "v")),
        margin=dict(
            l=appearance.get("margin", 55),
            r=appearance.get("margin", 55),
            t=max(70, appearance.get("margin", 55)),
            b=appearance.get("margin", 55),
        ),
        paper_bgcolor=appearance.get("paper_bgcolor", "white"),
        plot_bgcolor=appearance.get("plot_bgcolor", "white"),
    )
    # Plotly has one layout background, so place a domain-bound rectangle behind
    # each subplot to preserve independent panel backgrounds.
    for index, color in panel_backgrounds:
        if not color:
            continue
        suffix = "" if index == 1 else str(index)
        combined.add_shape(
            type="rect",
            xref=f"x{suffix} domain",
            yref=f"y{suffix} domain",
            x0=0,
            x1=1,
            y0=0,
            y1=1,
            fillcolor=color,
            line_width=0,
            layer="below",
        )
    return combined


def _transparent(color):
    if color.startswith("rgb("):
        return color.replace("rgb(", "rgba(").replace(")", ", 0.14)")
    if color.startswith("#"):
        rgb = tuple(int(color[offset : offset + 2], 16) for offset in (1, 3, 5))
        return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.14)"
    return "rgba(80, 100, 120, 0.14)"
