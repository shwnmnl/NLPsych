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
    "okabe_ito": ["#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00", "#cc79a7"],
    "tableau": ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1"],
    "viridis": ["#440154", "#443983", "#31688e", "#21918c", "#35b779", "#90d743", "#fde725"],
    "greys": ["#111111", "#555555", "#888888", "#aaaaaa", "#333333", "#777777", "#bbbbbb"],
    "dark": ["#1b4f72", "#7b241c", "#196f3d", "#6c3483", "#9a7d0a", "#1f618d", "#5d6d7e"],
}
LETTER = "nlpsych_panel_letter"
NOTE = "nlpsych_user_annotation"


def note_annotations(appearance) -> list[dict]:
    """The researcher's notes, each placed on its panel's plotting area (0–1 across and up)."""
    notes = list(appearance.get("notes") or [])
    if appearance.get("annotation_text") and not notes:
        notes = [{"text": appearance["annotation_text"], "x": 1, "y": 0}]
    placed = []
    for note in notes:
        panel = int(note.get("panel", 1) or 1)
        suffix = "" if panel == 1 else str(panel)
        placed.append(
            {
                "name": NOTE,
                "text": note["text"],
                "xref": f"x{suffix} domain",
                "yref": f"y{suffix} domain",
                "x": float(note.get("x", 0.98)),
                "y": float(note.get("y", 0.02)),
                "xanchor": "auto",
                "yanchor": "auto",
                "showarrow": False,
                "align": "left",
                "font": {"size": int(note.get("size", 12)), "color": note.get("color", "#333333")},
            }
        )
    return placed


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
    palette = list(appearance.get("custom_colors") or []) or PALETTES.get(
        palette_name, PALETTES["brand"]
    )
    if appearance.get("custom_colors"):
        palette_name = palette_name or "custom"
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
    hidden = {NOTE} | (set() if appearance.get("show_panel_letters", True) else {LETTER})
    annotations = [
        item
        for item in list(output.layout.annotations or ())
        if getattr(item, "name", None) not in hidden
    ]
    annotations += [go.layout.Annotation(**note) for note in note_annotations(appearance)]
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


def _panel_ref(ref: str, axis: str, suffix: str) -> str:
    """Move a reference to one panel's axes: x → x3, x domain → x3 domain, paper → x3 domain."""
    if ref == "paper":
        return f"{axis}{suffix} domain"
    if ref == axis or ref.startswith(f"{axis} "):
        return f"{axis}{suffix}{ref[1:]}"
    return ref


def _moved(items, suffix: str, keep_name: str | None = None) -> list:
    moved = []
    for item in items or ():
        if keep_name and getattr(item, "name", None) == keep_name:
            continue
        data = item.to_plotly_json()
        data["xref"] = _panel_ref(str(data.get("xref", "x")), "x", suffix)
        data["yref"] = _panel_ref(str(data.get("yref", "y")), "y", suffix)
        moved.append(data)
    return moved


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
    output = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=labels,
        horizontal_spacing=float(appearance.get("horizontal_spacing", 0.10)),
        vertical_spacing=float(appearance.get("vertical_spacing", 0.14)),
    )
    # Subplot titles are annotations too; keep them, then add each panel's own marks.
    annotations = list(output.layout.annotations or ())
    shapes = []
    for index, child in enumerate(figures):
        row, column = index // columns + 1, index % columns + 1
        suffix = "" if index == 0 else str(index + 1)
        annotations += _moved(child.layout.annotations, suffix, "nlpsych_user_annotation")
        shapes += _moved(child.layout.shapes, suffix)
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
    if appearance.get("show_panel_letters", True):
        # Letters sit at each panel's top-left corner, outside the plotting area, never in titles.
        for index in range(len(figures)):
            suffix = "" if index == 0 else str(index + 1)
            annotations.append(
                {
                    "name": LETTER,
                    "text": f"<b>{chr(65 + index)}</b>",
                    "xref": f"x{suffix} domain",
                    "yref": f"y{suffix} domain",
                    "x": 0,
                    "y": 1,
                    "xanchor": "right",
                    "yanchor": "bottom",
                    "xshift": -12,
                    "yshift": 6,
                    "showarrow": False,
                    "font": {"size": int(appearance.get("font_size", 13)) + 5},
                }
            )
    annotations += note_annotations(appearance)
    output.update_layout(annotations=annotations, shapes=shapes)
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


# ---- Key figures: the one or two charts each kind of result offers to Figure Studio --------------
# Charts a result page draws from saved tables (rather than storing as figures) are rebuilt here
# from those same tables, so they can be restyled, exported and composed like any saved figure.

KEY_FIGURES: dict[str, list[tuple[str, str]]] = {
    "prediction": [
        ("observed_vs_predicted", "How close the predictions were"),
        ("confusion_matrix", "Which classes were confused"),
        ("incremental_gain", "What the added predictors add"),
        ("paired_difference", "Difference between predictor sets"),
        ("permutation_null", "Could this happen by chance?"),
    ],
    "scale_scoring": [("score_distribution", "Score distribution")],
    "structure": [("document_map", "Document map"), ("topic_sizes", "Topic sizes")],
    "efa": [("loadings", "Loadings")],
    "factor_assessment": [("scree_parallel", "Factors vs random data")],
    "projection": [("__projection__", "Map")],
    "representation_comparison": [("aligned_projection", "Maps side by side")],
}
# Figures people made themselves (styled versions, multipanels, quick plots).
USER_FIGURE_TYPES = {"figure", "multipanel", "data_exploration"}
ACCENT = "#5b63e0"
MUTED = "#a3a8bd"


def _base_layout(figure: go.Figure, title: str, x: str, y: str) -> go.Figure:
    figure.update_layout(
        title={"text": title, "x": 0.02, "xanchor": "left"},
        template="plotly_white",
        height=460,
        margin={"l": 58, "r": 28, "t": 70, "b": 56},
        xaxis_title=x,
        yaxis_title=y,
    )
    return figure


def _score_distribution(result) -> go.Figure:
    name = str(result.settings.get("name"))
    scores = result.tables["scores"]
    values = scores[name].dropna() if name in scores else scores.iloc[:, 0].dropna()
    figure = go.Figure(
        go.Histogram(
            x=values.tolist(),
            name=name,
            marker={"color": ACCENT},
            hovertemplate="%{x}: %{y} people<extra></extra>",
        )
    )
    figure.update_layout(bargap=0.06, showlegend=False)
    settings = result.settings
    low, high = settings.get("minimum"), settings.get("maximum")
    if low is not None and high is not None:
        # The scale's possible range, so a squeezed distribution looks squeezed.
        items = len(settings.get("items") or []) or 1
        factor = items if settings.get("scoring") == "sum" else 1
        pad = (float(high) - float(low)) * factor * 0.03
        figure.update_xaxes(range=[float(low) * factor - pad, float(high) * factor + pad])
    if len(values):
        mean, sd = float(values.mean()), float(values.std())
        figure.add_vline(x=mean, line_color="#1c1f33", line_width=2)
        figure.add_vrect(x0=mean - sd, x1=mean + sd, fillcolor=ACCENT, opacity=0.08, line_width=0)
        figure.add_annotation(
            x=mean,
            yref="paper",
            y=1,
            yanchor="bottom",
            showarrow=False,
            text=f"M = {mean:.2f}, SD = {sd:.2f}, n = {len(values):,}",
        )
    return _base_layout(figure, f"{name} scores", f"{name} score", "People")


def _item_answers(result) -> go.Figure:
    prepared = result.tables["prepared_items"]
    items = list(prepared.columns)
    responses = sorted({float(v) for column in items for v in prepared[column].dropna().unique()})
    figure = go.Figure()
    for position, value in enumerate(responses):
        shade = position / max(1, len(responses) - 1)
        color = f"rgb({int(223 - 165 * shade)},{int(227 - 160 * shade)},{int(251 - 67 * shade)})"
        figure.add_bar(
            y=items,
            x=[int((prepared[item] == value).sum()) for item in items],
            orientation="h",
            name=f"{value:g}",
            marker={"color": color},
            hovertemplate=f"%{{y}} · answer {value:g}: %{{x}} people<extra></extra>",
        )
    figure.update_layout(barmode="stack", legend={"title": {"text": "Answer"}})
    return _base_layout(figure, "Answers per item", "People", "")


def _fold_scores(result) -> go.Figure:
    tables = result.tables
    table = tables.get("development_fold_metrics", tables.get("fold_metrics"))
    metric = str(result.settings.get("primary_metric") or "r2")
    if table is None or metric not in table or "model" not in table:
        raise ValueError("This result has no per-fold scores.")
    figure = go.Figure()
    models = [m for m in dict.fromkeys(table["model"].astype(str)) if not m.startswith("Dummy:")]
    for index, model in enumerate(models):
        values = table.loc[table["model"].astype(str).eq(model), metric].dropna().tolist()
        color = ACCENT if index == len(models) - 1 else MUTED
        figure.add_box(
            y=values,
            name=model,
            boxpoints="all",
            jitter=0.45,
            pointpos=0,
            marker={"color": color},
            line={"color": color},
            boxmean=True,
        )
    figure.update_layout(showlegend=False)
    return _base_layout(figure, "Score in each fold", "", metric.replace("_", " "))


def topic_sizes_figure(result, names: dict | None = None) -> go.Figure:
    """Topics as sorted bars, named by the researcher (top words otherwise), unassigned last."""
    names = names or {}
    topics = result.tables.get("topics")
    if topics is None or topics.empty:
        raise ValueError("This topic solution has no topic table.")
    total = int(result.tables["assignments"].shape[0]) if "assignments" in result.tables else None
    rows = topics.loc[topics["topic_id"].astype(int) >= 0].sort_values("count", ascending=True)
    total = total or int(topics["count"].sum())
    unassigned = total - int(rows["count"].sum())

    def label(row) -> str:
        given = (names.get(str(int(row.topic_id))) or {}).get("label")
        if given:
            return given
        words = [w.strip() for w in str(row.top_terms).split(",")[:3] if w.strip()]
        return f"Topic {int(row.topic_id)}: " + ", ".join(words)

    labels = [label(row) for row in rows.itertuples()]
    counts = rows["count"].astype(int).tolist()
    colors = [ACCENT] * len(counts)
    if unassigned > 0:
        labels, counts, colors = ["Unassigned"] + labels, [unassigned] + counts, [MUTED] + colors
    figure = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker={"color": colors},
            text=[f"{c:,} ({100 * c / total:.0f}%)" for c in counts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x} responses<extra></extra>",
        )
    )
    figure.update_layout(height=max(260, 70 + 42 * len(counts)), showlegend=False)
    figure = _base_layout(figure, "Responses in each topic", "Responses", "")
    figure.update_layout(margin={"l": 20, "r": 70, "t": 60, "b": 50})
    figure.update_yaxes(automargin=True)
    return figure


def _incremental_row(result):
    inference = result.tables.get("inference")
    if inference is None or "scheme" not in inference:
        return None
    rows = inference.loc[inference["scheme"].astype(str).str.startswith("freedman_lane")]
    return rows.iloc[0] if len(rows) else None


def _incremental_gain(result) -> go.Figure:
    """The observed gain of the candidate over the reference against its Freedman–Lane null."""
    row = _incremental_row(result)
    null = result.tables.get("incremental_permutation_scores")
    if row is None or null is None or null.empty:
        raise ValueError("This result has no test of what the added predictors contribute.")
    metric = str(row["metric"]).replace("_", " ")
    p_value = row.get("p_adjusted_family", row["p_value"])
    figure = go.Figure(
        go.Histogram(
            x=null["gain"].tolist(),
            nbinsx=30,
            name="Permuted",
            marker={"color": MUTED},
            hovertemplate="%{y} permutations<extra></extra>",
        )
    )
    figure.add_vline(x=float(row["observed"]), line_color="#1f7a61", line_width=3)
    figure.add_annotation(
        x=float(row["observed"]),
        yref="paper",
        y=1,
        text=f"Observed gain {float(row['observed']):.3f}<br>p = {float(p_value):.3g}, "
        f"{int(row['permutations'])} permutations",
        showarrow=False,
        xanchor="right",
        yanchor="top",
        xshift=-6,
        align="right",
        font={"color": "#1f7a61"},
    )
    figure.update_layout(showlegend=False)
    return _base_layout(
        figure,
        f"What {row['comparison']} adds to {row['reference']}",
        f"Gain in {metric}",
        "Permutations",
    )


def _corrected_row(result):
    table = result.tables.get("corrected_cv_comparisons")
    if table is None or table.empty or not bool(table["supported"].iloc[0]):
        return None
    return table.iloc[0]


def _paired_difference(result) -> go.Figure:
    """The candidate's advantage over the reference with its corrected 95% interval."""
    row = _corrected_row(result)
    if row is None:
        raise ValueError("This result has no corrected comparison of two predictor sets.")
    difference, lower, upper = (float(row[k]) for k in ("mean_difference", "lower", "upper"))
    label = f"{row['comparison']} vs {row['reference']}"
    figure = go.Figure(
        go.Scatter(
            x=[difference],
            y=[label],
            mode="markers",
            marker={"size": 13, "color": ACCENT},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": [upper - difference],
                "arrayminus": [difference - lower],
                "color": ACCENT,
                "thickness": 2,
            },
            hovertemplate=f"{difference:.3f} [{lower:.3f}, {upper:.3f}]<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_dash="dash", line_color=MUTED)
    figure.update_layout(height=260, showlegend=False)
    return _base_layout(
        figure,
        "Difference between predictor sets (95% interval)",
        f"Difference in {str(row['metric']).replace('_', ' ')}",
        "",
    )


DERIVED_FIGURES = {
    ("scale_scoring", "score_distribution"): _score_distribution,
    ("scale_scoring", "item_answers"): _item_answers,
    ("prediction", "fold_scores"): _fold_scores,
    ("prediction", "incremental_gain"): _incremental_gain,
    ("prediction", "paired_difference"): _paired_difference,
}
# Derived figures that exist only when the result holds what they draw.
DERIVED_AVAILABLE = {
    ("prediction", "incremental_gain"): lambda result: _incremental_row(result) is not None,
    ("prediction", "paired_difference"): lambda result: _corrected_row(result) is not None,
}


def has_figure(saved, figure_name: str) -> bool:
    """Whether a saved result can provide this figure (stored, derived, or its projection map)."""
    if figure_name == "__projection__":
        return saved.analysis_type == "projection"
    if figure_name in saved.result.figures:
        return True
    key = (saved.analysis_type, figure_name)
    if key not in DERIVED_FIGURES:
        return False
    return DERIVED_AVAILABLE.get(key, lambda result: True)(saved.result)


def source_figure(project, analysis_id: str, figure_name: str):
    saved = project.analyses.get(analysis_id)
    if saved is None or saved.stale:
        raise ValueError("A source analysis is missing or stale.")
    if figure_name == "__projection__":
        from nlpsych_web.adapters import projection_source_from_project
        from nlpsych_web.figures import build_projection_figure

        return build_projection_figure(projection_source_from_project(project, analysis_id))
    if (saved.analysis_type, figure_name) == ("structure", "topic_sizes"):
        # Always drawn from the topic table, so researcher topic names show as soon as given.
        names = project.configurations.get("structure_topic_annotations", {}).get(analysis_id, {})
        try:
            return topic_sizes_figure(saved.result, names)
        except (KeyError, ValueError):
            pass
    figure = saved.result.figures.get(figure_name)
    if figure is None and (saved.analysis_type, figure_name) in DERIVED_FIGURES:
        try:
            return DERIVED_FIGURES[(saved.analysis_type, figure_name)](saved.result)
        except (KeyError, IndexError) as error:
            raise ValueError("This result's saved tables cannot draw that figure.") from error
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
