"""Named representations, explicit token previews and descriptive comparisons."""
from __future__ import annotations

import html
import io
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
from nlpsych_app.state.widgets import st

from nlpsych.language import (
    compare_representations, find_cached_representation, fit_projection, generate_representation,
    load_representation_model, preview_tokens, projection_robustness,
)
from nlpsych.shared import configuration_hash, dataframe_hash
from nlpsych_app.components import (
    diagnostics_panel, download_table, empty_state, full_controls, hidden_controls_notice,
    metric_cards, retained_control, section_header,
)
from nlpsych_app.components import tab_strip
from nlpsych_app.model_options import EMBEDDING_MODEL_OPTIONS


@st.cache_resource(show_spinner=False)
def _load_model(model_id, revision, local_files_only):
    return load_representation_model(model_id, revision or None, local_files_only=local_files_only)


def _available(project, kind):
    project.refresh_staleness()
    return {key: saved for key, saved in project.analyses.items() if saved.analysis_type == kind and not saved.stale}


def _label(saved):
    return f"{saved.name} · {saved.id[:6]}"


def _model_selector(*, key_prefix: str = "lang2", label: str = "SentenceTransformer model") -> str:
    options = EMBEDDING_MODEL_OPTIONS + ["Custom"]
    model_key = f"{key_prefix}_model"
    choice_key = f"{key_prefix}_model_choice"
    current_custom = st.session_state.get(model_key, "")
    existing_choice = st.session_state.get(choice_key)
    if existing_choice in options:
        choice_index = options.index(existing_choice)
    elif current_custom and current_custom not in EMBEDDING_MODEL_OPTIONS:
        choice_index = len(options) - 1
    elif current_custom in EMBEDDING_MODEL_OPTIONS:
        choice_index = options.index(current_custom)
    else:
        choice_index = 0
    choice = st.selectbox(
        label,
        options,
        index=choice_index,
        key=choice_key,
        help="Choose a common sentence-transformer model or select Custom for a Hugging Face model ID or local directory.",
    )
    if choice == "Custom":
        return st.text_input(
            "Custom model identifier or local directory",
            current_custom if current_custom not in EMBEDDING_MODEL_OPTIONS else "",
            key=model_key,
            placeholder="sentence-transformers/all-MiniLM-L6-v2",
            help="Hugging Face model ID or local model directory. Remote model code is disabled.",
        ).strip()
    return choice


_CATEGORICAL_PALETTES = {
    "Safe": px.colors.qualitative.Safe,
    "Plotly": px.colors.qualitative.Plotly,
    "D3": px.colors.qualitative.D3,
    "Set2": px.colors.qualitative.Set2,
    "Dark24": px.colors.qualitative.Dark24,
    "Pastel": px.colors.qualitative.Pastel,
}
_CONTINUOUS_SCALES = ["Viridis", "Cividis", "Plasma", "Turbo", "Blues", "Reds", "RdBu"]


def _projection_appearance(project) -> dict:
    """Projection-specific exploration and figure controls shown beside the plot."""
    st.markdown("#### Appearance & exploration")
    dimensions = st.selectbox(
        "View dimensions", [2, 3], key="lang2_dimensions",
        format_func=lambda value: f"{value}D",
        help="Choose a two- or three-dimensional reducer fit. Changing this requires fitting the projection again.",
    )
    color_options = ["None", "source_column"] + [
        column for column in project.frame.columns
        if column not in project.text_columns and column != "source_column"
    ]
    color = st.selectbox(
        "Color points by", color_options, key="lang2_color",
        format_func=lambda value: {"None": "No grouping", "source_column": "Source text variable"}.get(value, value),
        help="Color by a canonical project variable, including generated questionnaire or factor scores.",
    )
    inferred_continuous = color not in {"None", "source_column"} and pd.api.types.is_numeric_dtype(project.frame[color])
    color_mode = st.selectbox(
        "Color interpretation", ["Auto", "Categorical", "Continuous"], key="lang2_color_mode",
        help="Auto treats numeric variables as continuous. Override it when numeric codes represent categories.",
    )
    resolved_mode = "continuous" if (color_mode == "Continuous" or (color_mode == "Auto" and inferred_continuous)) else "categorical"
    if color not in {"None", "source_column"} and resolved_mode == "continuous" and not inferred_continuous:
        coercible = pd.to_numeric(project.frame[color], errors="coerce").notna().any()
        if coercible:
            st.caption("Numeric-looking values will be converted for the continuous color scale.")
        else:
            st.warning("This variable has no numeric values, so it will be colored as categories.")
            resolved_mode = "categorical"
    marker_size = st.slider("Point size", 2, 20, 8, key="lang2_projection_marker",
                            help="Marker size in the displayed projection.")
    opacity = st.slider("Point opacity", 0.1, 1.0, 0.85, 0.05, key="lang2_projection_opacity",
                        help="Lower opacity reveals regions where many observations overlap.")
    show_response = st.checkbox("Show response on hover", True, key="lang2_projection_hover_response",
                                help="Show the original represented response when the pointer rests on a point.")

    with st.expander("Hover details"):
        hover_fields = st.multiselect(
            "Additional fields", list(project.frame.columns), key="lang2_projection_hover_fields",
            help="Canonical project variables to add to each point's hover card.",
        )
        hover_width = st.slider("Text wrap width", 35, 100, 65, 5, key="lang2_projection_hover_width",
                                help="Approximate characters per line in long hover text.")
        hover_limit = st.slider("Maximum response characters", 100, 2000, 600, 100,
                                key="lang2_projection_hover_limit",
                                help="Longer responses are shortened in hover cards; downloaded data retain the complete text.")
        show_identity = st.checkbox("Show row identity", True, key="lang2_projection_hover_identity",
                                    help="Include the source dataframe index in hover details.")
        show_source = st.checkbox("Show source text variable", True, key="lang2_projection_hover_source",
                                  help="Identify which selected text column produced each represented document.")

    with st.expander("More styling"):
        categorical_palette, continuous_scale = "Safe", "Viridis"
        if color != "None" and resolved_mode == "continuous":
            continuous_scale = st.selectbox("Continuous color scale", _CONTINUOUS_SCALES,
                                            key="lang2_projection_continuous_scale",
                                            help="Color gradient used for numeric values.")
            reverse_scale = st.checkbox("Reverse color scale", False, key="lang2_projection_reverse_scale",
                                        help="Reverse the low-to-high direction of the continuous color scale.")
        else:
            categorical_palette = st.selectbox("Categorical palette", list(_CATEGORICAL_PALETTES),
                                               key="lang2_projection_palette",
                                               help="Color sequence used for groups or source text variables.")
            reverse_scale = False
        custom_palette = st.text_input(
            "Custom categorical colors", key="lang2_projection_custom_palette",
            placeholder="#4477AA, #EE6677, #228833",
            help="Optional comma-separated CSS or hexadecimal colors. Used only for categorical color.",
        )
        template = st.selectbox(
            "Theme", ["plotly_white", "simple_white", "plotly_dark", "ggplot2", "seaborn", "presentation"],
            key="lang2_projection_theme", help="Plotly theme used for the rendered figure.",
        )
        height = st.slider("Figure height", 350, 1000, 560, 25, key="lang2_projection_height",
                           help="Rendered figure height in pixels.")
        font_size = st.slider("Font size", 10, 26, 14, key="lang2_projection_font",
                              help="Text size inside the figure.")
        show_legend = st.checkbox("Show legend or color scale", True, key="lang2_projection_legend",
                                  help="Show the categorical legend or continuous color bar.")
        show_grid = st.checkbox("Show grid", True, key="lang2_projection_grid",
                                help="Show coordinate grid lines.")
        show_axes = st.checkbox("Show axes and tick labels", True, key="lang2_projection_axes",
                                help="Hide axes for a cleaner presentation-oriented figure.")
        x_label = st.text_input("X axis label", key="lang2_projection_xlabel", placeholder="Dimension 1",
                                help="Optional replacement for the first-axis label.")
        y_label = st.text_input("Y axis label", key="lang2_projection_ylabel", placeholder="Dimension 2",
                                help="Optional replacement for the second-axis label.")
        z_label = st.text_input("Z axis label", key="lang2_projection_zlabel", placeholder="Dimension 3",
                                disabled=dimensions != 3, help="Optional replacement for the third-axis label.")
        figure_title = st.text_input("Figure title", key="lang2_projection_title",
                                     help="Optional display title; the saved analysis name is used when left blank.")
        transparent = st.checkbox("Transparent background", False, key="lang2_projection_transparent",
                                  help="Use a transparent plotting and paper background for exported figures.")
        custom_background = st.checkbox("Custom background colors", False,
                                        disabled=transparent, key="lang2_projection_custom_background",
                                        help="Choose separate colors for the figure canvas and plotting area.")
        paper_background = plot_background = None
        if custom_background and not transparent:
            paper_background = st.color_picker("Canvas background", "#FFFFFF", key="lang2_projection_paper_bg",
                                               help="Color surrounding the axes.")
            plot_background = st.color_picker("Plot background", "#FFFFFF", key="lang2_projection_plot_bg",
                                              help="Color inside the plotting area.")

    parsed_palette = [value.strip() for value in custom_palette.split(",") if value.strip()]
    if parsed_palette:
        try:
            from plotly.colors import validate_colors
            validate_colors(parsed_palette)
        except (TypeError, ValueError):
            st.warning("Custom colors could not be read. The selected categorical palette will be used.")
            parsed_palette = []
    return {
        "dimensions": dimensions, "color": None if color == "None" else color,
        "color_mode": resolved_mode, "categorical_palette": categorical_palette,
        "custom_palette": parsed_palette, "continuous_scale": continuous_scale,
        "reverse_scale": reverse_scale, "marker_size": marker_size, "opacity": opacity,
        "show_response": show_response, "hover_fields": hover_fields, "hover_width": hover_width,
        "hover_limit": hover_limit, "show_identity": show_identity, "show_source": show_source,
        "template": template, "height": height, "font_size": font_size,
        "show_legend": show_legend, "show_grid": show_grid, "show_axes": show_axes,
        "x_label": x_label, "y_label": y_label, "z_label": z_label,
        "figure_title": figure_title, "transparent": transparent,
        "paper_background": paper_background, "plot_background": plot_background,
    }


def _wrap_hover(value, width: int, limit: int | None = None) -> str:
    if pd.isna(value):
        return "(missing)"
    value = str(value).replace("\r", " ").replace("\n", " ").strip()
    if limit and len(value) > limit:
        value = value[: max(1, limit - 1)].rstrip() + "…"
    escaped = html.escape(value)
    return "<br>".join(textwrap.wrap(escaped, width=width, break_long_words=False, break_on_hyphens=False)) or escaped


def _projection_frame(coordinates, metadata, project, texts) -> pd.DataFrame:
    frame = metadata.reset_index(drop=True).copy()
    frame["Dimension 1"], frame["Dimension 2"] = coordinates[:, 0], coordinates[:, 1]
    if coordinates.shape[1] == 3:
        frame["Dimension 3"] = coordinates[:, 2]
    frame["Observation"] = frame["index"].map(str)
    frame["Response"] = list(texts) if texts is not None and len(texts) == len(frame) else ""
    for column in project.frame.columns:
        if column not in frame:
            frame[column] = frame["index"].map(project.frame[column])
    return frame


def _scatter(coordinates, metadata, project, *, texts, appearance, title):
    frame = _projection_frame(coordinates, metadata, project, texts)
    color = appearance["color"]
    if color and appearance["color_mode"] == "categorical":
        frame[color] = frame[color].astype("string").fillna("(missing)")
    elif color:
        frame[color] = pd.to_numeric(frame[color], errors="coerce")

    hover_items = []
    def add_hover(label, column, *, limit=400):
        internal = f"__hover_{len(hover_items)}"
        frame[internal] = frame[column].map(lambda value: _wrap_hover(value, appearance["hover_width"], limit))
        hover_items.append((label, internal, column))

    if appearance["show_response"]:
        add_hover("Response", "Response", limit=appearance["hover_limit"])
    if appearance["show_identity"]:
        add_hover("Observation", "Observation")
    if appearance["show_source"]:
        add_hover("Source", "source_column")
    if color and color not in {source for _, _, source in hover_items}:
        add_hover(color, color)
    for column in appearance["hover_fields"]:
        if column not in {source for _, _, source in hover_items}:
            add_hover(column, column)

    frame["__row_position"] = np.arange(len(frame))
    custom_columns = ["__row_position"] + [column for _, column, _ in hover_items]
    hover_template = "<br>".join(
        f"<b>{html.escape(str(label))}</b>: %{{customdata[{position}]}}"
        for position, (label, _, _) in enumerate(hover_items, start=1)
    ) + "<extra></extra>"
    palette = appearance["custom_palette"] or _CATEGORICAL_PALETTES[appearance["categorical_palette"]]
    continuous_scale = appearance["continuous_scale"] + ("_r" if appearance["reverse_scale"] else "")
    args = dict(data_frame=frame, x="Dimension 1", y="Dimension 2", color=color,
                custom_data=custom_columns, title=appearance["figure_title"] or title,
                color_discrete_sequence=palette, color_continuous_scale=continuous_scale,
                template=appearance["template"], opacity=appearance["opacity"], height=appearance["height"])
    figure = px.scatter_3d(z="Dimension 3", **args) if coordinates.shape[1] == 3 else px.scatter(**args)
    figure.update_traces(marker_size=appearance["marker_size"], hovertemplate=hover_template)
    figure.update_layout(font_size=appearance["font_size"], showlegend=appearance["show_legend"])
    figure.update_coloraxes(showscale=appearance["show_legend"])
    paper = "rgba(0,0,0,0)" if appearance["transparent"] else appearance["paper_background"]
    plot = "rgba(0,0,0,0)" if appearance["transparent"] else appearance["plot_background"]
    if paper:
        figure.update_layout(paper_bgcolor=paper)
    if coordinates.shape[1] == 3:
        axis = {"showgrid": appearance["show_grid"], "visible": appearance["show_axes"]}
        scene = {
            "xaxis": {**axis, "title": appearance["x_label"] or "Dimension 1"},
            "yaxis": {**axis, "title": appearance["y_label"] or "Dimension 2"},
            "zaxis": {**axis, "title": appearance["z_label"] or "Dimension 3"},
        }
        if plot:
            scene["bgcolor"] = plot
        figure.update_layout(scene=scene)
    else:
        figure.update_xaxes(showgrid=appearance["show_grid"], visible=appearance["show_axes"],
                            title=appearance["x_label"] or "Dimension 1")
        figure.update_yaxes(showgrid=appearance["show_grid"], visible=appearance["show_axes"],
                            title=appearance["y_label"] or "Dimension 2")
        if plot:
            figure.update_layout(plot_bgcolor=plot)
    return figure, frame


def _generate(project):
    section_header("Create a representation", "Choose text and a model, review document coverage, then generate reusable embeddings.")
    columns = st.multiselect("Text variables", project.text_columns, default=project.text_columns, key="lang2_columns",
                             help="Text columns to encode. Each non-blank cell becomes one represented document.")
    model_id = _model_selector()
    loading_defaults = {"lang2_revision": "", "lang2_local": False, "lang2_batch": 32, "lang2_threshold": 0.1}
    revision = retained_control(project, "lang2_revision", "")
    local_only = retained_control(project, "lang2_local", False)
    batch_size = retained_control(project, "lang2_batch", 32)
    threshold = retained_control(project, "lang2_threshold", 0.1)
    if full_controls():
        with st.expander("Full model loading controls"):
            revision = st.text_input("Revision (optional commit or tag)", key="lang2_revision",
                                     help="Optional immutable revision, branch, or tag to request from Hugging Face.")
            local_only = st.checkbox("Use local cached model files only", key="lang2_local",
                                     help="Do not download model files; fail if the selected model is unavailable locally.")
            batch_size = st.number_input("Encoding batch size", 1, 256, 32, key="lang2_batch",
                                         help="Number of documents encoded in each model batch.")
            threshold = st.slider("Warn before truncating this proportion of documents", 0.0, 1.0, 0.1, 0.05, key="lang2_threshold",
                                  help="If this fraction of documents exceeds the token limit, require explicit truncation review.")
    else:
        hidden_controls_notice(project, loading_defaults)
    request = {"columns": columns, "model": model_id, "revision": revision, "local": local_only,
               "input_hash": dataframe_hash(project.frame[columns]) if columns else ""}
    request_hash = configuration_hash(request)
    if st.button("Load model and preview token lengths", disabled=not columns or not model_id.strip(), key="lang2_preview",
                 help="Load the tokenizer and inspect document lengths before generating embeddings."):
        try:
            with st.spinner("Loading tokenizer and measuring document lengths…"):
                model, card = _load_model(model_id, revision, local_only)
                preview = preview_tokens(project.frame, columns, model, model_id=model_id, revision=revision or None, card=card)
                project.configurations["language_preview"] = {"request_hash": request_hash, "preview": preview}
        except Exception as exc:
            st.error(str(exc))
    stored = project.configurations.get("language_preview", {})
    if stored.get("request_hash") != request_hash:
        empty_state("Preview the current model and text selection to enable generation.")
        return
    preview = stored["preview"]
    section_header("Document coverage")
    token_fraction = preview.table.tokens_removed_if_truncated.sum() / max(1, preview.table.content_tokens.sum())
    metric_cards({"Documents": len(preview.texts), "Over model limit": f"{preview.exceeding_fraction:.1%}",
                  "Tokens lost if truncated": f"{token_fraction:.1%}", "Model token limit": preview.maximum_length})
    st.plotly_chart(px.histogram(preview.table, x="content_tokens", nbins=30, labels={"content_tokens": "Content tokens"}),
                    width="stretch", key="lang2_lengths")
    with st.expander("Observations most affected by truncation"):
        st.dataframe(preview.table.sort_values("fraction_removed_if_truncated", ascending=False).head(30), hide_index=True)
        download_table(preview.table, "token_preview.csv", key="lang2_preview_download")
    strategy = st.selectbox("Long document strategy", ["truncate", "chunk_mean", "chunk_weighted"],
                            format_func=lambda x: {"truncate": "Truncate at the model limit", "chunk_mean": "Mean across tokenizer chunks",
                                                   "chunk_weighted": "Weight chunks by original token count"}[x], key="lang2_strategy",
                            help="How documents longer than the model token limit should be represented.")
    normalize = st.checkbox("L2 normalize final document embeddings", True, key="lang2_normalize",
                            help="Normalize each final document vector to unit length.")
    acknowledge = False
    substantial = preview.exceeding_fraction > 0 and preview.exceeding_fraction >= threshold
    if preview.exceeding_fraction > 0:
        st.warning(f"{preview.exceeding_fraction:.1%} of documents exceed the limit. Truncation removes tokens according to the tokenizer's truncation side; chunk aggregation changes the document representation.")
    if strategy == "truncate" and substantial:
        acknowledge = st.checkbox("I have reviewed the preview and accept this truncation", key=f"lang2_ack_{request_hash[:12]}",
                                  help="Required only when truncation would affect a substantial fraction of documents.")
    if strategy != "truncate":
        st.caption("Non-overlapping tokenizer chunks are decoded with overflow checks. Chunk vectors are averaged before final normalization.")
    name = st.text_input("Representation name", model_id.split("/")[-1], key="lang2_name",
                         help="Name used when selecting this representation in Structure, Modeling, reports, and comparisons.")
    if st.button("Generate and save representation", type="primary",
                 disabled=not name.strip() or (strategy == "truncate" and substantial and not acknowledge),
                 key="lang2_generate", help="Encode the selected text and save reusable embeddings with provenance."):
        try:
            cached = find_cached_representation(project, preview, strategy=strategy, normalize=normalize)
            if cached:
                st.success(f"Reused {_label(cached)}: the text inputs and representation settings match.")
            else:
                with st.spinner("Encoding documents…"):
                    model, _ = _load_model(model_id, revision, local_only)
                    result = generate_representation(preview, model, strategy=strategy, normalize=normalize,
                                                     acknowledge_truncation=acknowledge, substantial_fraction=threshold,
                                                     batch_size=batch_size)
                    saved = project.save_analysis(result, name)
                    st.success(f"Saved {_label(saved)}.")
                    diagnostics_panel(result.diagnostics)
        except Exception as exc:
            st.error(str(exc))


def _saved(project):
    representations = {key: value for key, value in project.analyses.items() if value.analysis_type == "representation"}
    if not representations:
        empty_state("Generate a representation to save embeddings for Structure, Modeling and comparison.")
        return
    key = st.selectbox("Saved representation", list(representations), format_func=lambda k: _label(representations[k]),
                       key="lang2_saved", help="Saved embedding set to inspect, rename, export, or include in the report.")
    saved = representations[key]
    if saved.stale:
        st.warning(f"Inputs changed: {saved.stale_reason}")
    X = saved.result.results["embeddings"]
    model = saved.result.provenance.get("model_id", saved.result.settings.get("model_id", "Recorded model"))
    strategy = saved.result.settings.get("strategy", "Recorded strategy")
    metric_cards({"Documents": len(X), "Dimensions": X.shape[1], "Model": model, "Long documents": strategy})
    warnings = [diagnostic for diagnostic in saved.result.diagnostics if diagnostic.severity in {"warning", "error"}]
    if warnings:
        diagnostics_panel(warnings)
    with st.expander("Manage and download"):
        name = st.text_input("Name", saved.name, key=f"lang2_rename_{key}", help="Rename this saved representation.")
        left, right = st.columns(2)
        if left.button("Rename", key=f"lang2_rename_btn_{key}", help="Apply the new representation name.") and name.strip():
            project.rename_analysis(key, name)
            st.rerun()
        if right.button("Remove representation", key=f"lang2_delete_{key}",
                        help="Remove this saved representation from the current project session."):
            project.delete_analysis(key)
            st.rerun()
        saved.include_in_report = st.checkbox("Include in report", saved.include_in_report, key=f"lang2_report_{key}",
                                              help="Include this representation summary in the generated report.")
        if "token_diagnostics" in saved.result.tables:
            with st.expander("Token and chunk details"):
                st.dataframe(saved.result.tables["token_diagnostics"], hide_index=True, width="stretch")
        buffer = io.BytesIO()
        np.save(buffer, X, allow_pickle=False)
        st.download_button("Download embeddings (.npy)", buffer.getvalue(), f"representation_{key[:6]}.npy",
                           key=f"lang2_npy_{key}", help="Download the saved embedding matrix as a NumPy array.")
        download_table(saved.result.results["metadata"], f"representation_{key[:6]}_rows.csv", key=f"lang2_rows_{key}")


def _representations(project):
    _generate(project)
    representations = _available(project, "representation")
    if representations:
        st.divider()
        st.caption(f"{len(representations)} current representation(s) are available to Projections, Structure, and Modeling. Manage downloads, names, notes, and report inclusion in Project.")
        if st.button("Manage representations in Project", key="language_manage_representations",
                     help="Open the Project workspace with all reusable results and dependencies."):
            st.session_state["workspace_navigation"] = "Project"
            st.session_state["project_view"] = "Results"
            st.rerun()


def _projections(project):
    representations = _available(project, "representation")
    if not representations:
        empty_state("Save a current representation to inspect its projections.")
        return
    section_header("Create a projection", "Choose a saved representation, a reducer, and how the resulting map should look.")
    key = st.selectbox("Representation", list(representations), format_func=lambda k: _label(representations[k]),
                       key="lang2_proj_rep", help="Saved representation to visualize in two or three dimensions.")
    saved = representations[key]
    X = saved.result.results["embeddings"]
    if len(X) < 3:
        st.info("At least three represented documents are needed for a projection.")
        return
    method = st.selectbox(
        "Reducer", ["pca", "umap", "tsne"], key="lang2_reducer",
        format_func=lambda value: {"pca": "PCA · deterministic global overview",
                                   "umap": "UMAP · nonlinear local neighborhoods",
                                   "tsne": "t-SNE · local visual separation"}[value],
        help="PCA summarizes broad variance; UMAP and t-SNE emphasize local relationships and depend on parameters and random seeds.",
    )
    explanations = {
        "pca": "PCA axes summarize variance in the embeddings. A two-dimensional view may omit substantial structure.",
        "umap": "UMAP emphasizes local neighborhoods. Large-scale distances and visible cluster gaps should be interpreted cautiously.",
        "tsne": "t-SNE emphasizes local visual neighborhoods. Axis directions, global distances, and cluster spacing are not directly meaningful.",
    }
    st.caption(explanations[method])
    title = st.text_input("Projection name", f"{saved.name} / {method}", key="lang2_proj_name",
                          help="Name used in Project and reports.")

    seed, parameters = retained_control(project, "lang2_seed", 42), {}
    thresholds = retained_control(project, "lang2_thresholds", [0.8, 0.9, 0.95])
    reducer_defaults = {"lang2_seed": 42, "lang2_thresholds": [0.8, 0.9, 0.95],
                        "lang2_umap_metric": "cosine", "lang2_umap_dist": 0.1,
                        "lang2_tsne_metric": "cosine", "lang2_tsne_iter": 1000}
    umap_neighbors = retained_control(project, f"lang2_umap_k_{key}", min(15, len(X) - 1))
    umap_dist = retained_control(project, "lang2_umap_dist", 0.1)
    umap_metric = retained_control(project, "lang2_umap_metric", "cosine")
    tsne_perplexity = retained_control(project, f"lang2_perp_{key}", min(30.0, (len(X) - 1) / 2))
    tsne_iterations = retained_control(project, "lang2_tsne_iter", 1000)
    tsne_metric = retained_control(project, "lang2_tsne_metric", "cosine")
    if full_controls():
        with st.expander("Full reducer settings"):
            if method == "pca":
                thresholds = st.multiselect("Cumulative variance thresholds", [0.5, 0.8, 0.9, 0.95, 0.99, 1.0],
                                            default=[0.8, 0.9, 0.95], key="lang2_thresholds",
                                            help="Report how many PCA components are required to reach each selected variance threshold.")
            else:
                seed = st.number_input("Projection seed", 0, 2**31 - 1, 42, key="lang2_seed",
                                       help="Reproduces this stochastic UMAP or t-SNE fit. Different seeds can produce different layouts.")
            if method == "umap":
                umap_metric = st.selectbox("UMAP distance", ["cosine", "euclidean"], key="lang2_umap_metric",
                                           help="Distance UMAP uses to construct its high-dimensional neighborhood graph.")
                umap_neighbors = st.number_input("UMAP neighbors", 2, len(X) - 1, min(15, len(X) - 1),
                                                 key=f"lang2_umap_k_{key}",
                                                 help="Smaller values emphasize very local structure; larger values incorporate broader neighborhoods.")
                umap_dist = st.slider("UMAP minimum distance", 0.0, 1.0, 0.1, key="lang2_umap_dist",
                                      help="Lower values permit tighter visual groupings; higher values spread nearby points.")
            elif method == "tsne":
                tsne_metric = st.selectbox("t-SNE distance", ["cosine", "euclidean"], key="lang2_tsne_metric",
                                           help="Distance t-SNE uses when constructing local similarities.")
                tsne_perplexity = st.number_input("t-SNE perplexity", 1.0, float(len(X) - 1),
                                                  min(30.0, (len(X) - 1) / 2), key=f"lang2_perp_{key}",
                                                  help="Approximate neighborhood scale; useful values depend on sample size.")
                tsne_iterations = st.number_input("t-SNE iterations", 250, 5000, 1000, key="lang2_tsne_iter",
                                                  help="Optimization steps used to form the map.")
    else:
        hidden_controls_notice(project, reducer_defaults)
    if method == "umap":
        parameters = {"n_neighbors": int(umap_neighbors), "min_dist": float(umap_dist), "metric": umap_metric}
    elif method == "tsne":
        parameters = {"perplexity": float(tsne_perplexity), "max_iter": int(tsne_iterations), "metric": tsne_metric}

    cap_default = min(500, len(X))
    cap = retained_control(project, f"lang2_cap_{key}", cap_default)
    cap = min(max(3, int(cap)), min(2000, len(X)))
    maximum_k = max(1, (min(len(X), cap) - 1) // 2)
    k = retained_control(project, f"lang2_k_{key}_{cap}", min(5, maximum_k))
    k = min(max(1, int(k)), maximum_k)
    diagnostic_metric = retained_control(project, "lang2_metric", "cosine")
    quality_defaults = {f"lang2_cap_{key}": cap_default, f"lang2_k_{key}_{cap}": min(5, maximum_k), "lang2_metric": "cosine"}
    if full_controls():
        with st.expander("Projection quality settings"):
            st.caption("These controls evaluate how much of the original embedding geometry survives in the displayed map; they do not change the reducer.")
            cap = st.number_input("Maximum rows to evaluate", 3, min(2000, len(X)), cap_default, key=f"lang2_cap_{key}",
                                  help="Bound pairwise calculations by evaluating a reproducible sample when the representation is large.")
            maximum_k = max(1, (min(len(X), cap) - 1) // 2)
            k = st.number_input("Neighborhood size for quality checks", 1, maximum_k, min(5, maximum_k),
                                key=f"lang2_k_{key}_{cap}",
                                help="Number of nearest neighbors used for trustworthiness, continuity, and neighborhood overlap.")
            diagnostic_metric = st.selectbox("Original-space distance", ["cosine", "euclidean"], key="lang2_metric",
                                             help="Distance used to define relationships in the original embedding space.")
    else:
        hidden_controls_notice(project, quality_defaults)

    # Reserve the action's position above the result while collecting appearance
    # settings beside the plot. Streamlit evaluates the controls before handling
    # the button, so the saved figure records the appearance shown on screen.
    action_area = st.container()
    plot_column, appearance_column = st.columns([3, 1], gap="large")
    with appearance_column:
        with st.container(border=True):
            appearance = _projection_appearance(project)
        dimensions = appearance["dimensions"]
        st.caption("Style and hover changes are immediate. Changing 2D/3D requires fitting again.")

    with action_area:
        if st.button("Fit and save projection", type="primary", key="lang2_fit",
                     help="Create the map, evaluate preserved geometry, and save the result."):
            try:
                result = fit_projection(X, method=method, dimensions=dimensions, seed=seed, parameters=parameters,
                                        n_neighbors=k, diagnostic_metric=diagnostic_metric,
                                        max_samples=cap, thresholds=thresholds)
                result.settings["appearance"] = dict(appearance)
                result.inputs = saved.result.inputs
                result.provenance.update(representation_id=key, representation_analysis_id=key,
                                         analysis_dependencies=[key])
                result.results["metadata"] = saved.result.results["metadata"].copy()
                result.results["texts"] = list(saved.result.results.get("texts", []))
                result.figures["projection"], _ = _scatter(
                    result.results["coordinates"], result.results["metadata"], project,
                    texts=result.results["texts"], appearance=appearance, title=title,
                )
                current = project.save_analysis(result, title)
                project.configurations["language_projection"] = current.id
            except Exception as exc:
                st.error(str(exc))

    current = project.analyses.get(project.configurations.get("language_projection"))
    current_matches = bool(current and not current.stale and current.result.provenance.get("representation_id") == key
                           and current.result.settings.get("method") == method
                           and current.result.settings.get("dimensions") == dimensions)
    with plot_column:
        if current_matches:
            section_header("Projection", current.name)
            display_figure, display_frame = _scatter(
                current.result.results["coordinates"],
                current.result.results["metadata"],
                project,
                texts=current.result.results.get("texts", saved.result.results.get("texts", [])),
                appearance=appearance,
                title=title,
            )
            selection = st.plotly_chart(
                display_figure, width="stretch", key="lang2_projection",
                on_select="rerun", selection_mode=("points", "box", "lasso"),
            )
            selected_positions = []
            selected_points = getattr(getattr(selection, "selection", None), "points", [])
            for point in selected_points:
                custom = point.get("customdata", []) if isinstance(point, dict) else []
                if custom:
                    selected_positions.append(int(custom[0]))
            if selected_positions:
                with st.expander(f"Selected responses ({len(set(selected_positions))})", expanded=True):
                    inspect_columns = ["Observation", "source_column", "Response"]
                    if appearance["color"] and appearance["color"] not in inspect_columns:
                        inspect_columns.append(appearance["color"])
                    inspect_columns += [column for column in appearance["hover_fields"] if column not in inspect_columns]
                    selected_rows = display_frame.iloc[sorted(set(selected_positions))][inspect_columns]
                    st.dataframe(selected_rows, hide_index=True, width="stretch")
                    download_table(selected_rows, "selected_projection_responses.csv",
                                   key="lang2_selected_projection_download")
            export_columns = [column for column in display_frame.columns if not column.startswith("__hover_") and column != "__row_position"]
            download_table(display_frame[export_columns], "projection_coordinates_and_responses.csv",
                           key="lang2_projection_data_download")
            metrics = current.result.results["metrics"]
            metric_cards({"Trustworthiness": f"{metrics['trustworthiness']:.3f}",
                          "Continuity": f"{metrics['continuity']:.3f}",
                          "Neighbor overlap": f"{metrics['neighbor_overlap']:.3f}",
                          "Distance agreement": f"{metrics['distance_spearman']:.3f}"})
            st.caption("Values nearer 1 indicate better preservation. Trustworthiness asks whether displayed neighbors were neighbors originally; "
                       "continuity asks whether original neighbors remain close; overlap is the shared-neighbor proportion; distance agreement is a Spearman correlation.")
            if method == "pca" and "explained_variance" in current.result.tables:
                with st.expander("PCA variance details"):
                    table = current.result.tables["explained_variance"]
                    st.plotly_chart(px.line(table, x="component", y=["explained_variance", "cumulative_variance"],
                                            markers=True), width="stretch", key="lang2_scree")
                    st.dataframe(current.result.tables["variance_thresholds"], hide_index=True, width="stretch")
            with st.expander("Projection checks"):
                diagnostics_panel(current.result.diagnostics)
        else:
            existing = bool(current and not current.stale and current.result.provenance.get("representation_id") == key
                            and current.result.settings.get("method") == method)
            if existing and current.result.settings.get("dimensions") != dimensions:
                empty_state(f"The saved projection is {current.result.settings.get('dimensions')}D. Fit again to create the selected {dimensions}D view.")
            else:
                empty_state("Fit the selected representation and reducer to see its projection.")

    if method in {"umap", "tsne"}:
        with st.expander("Check whether this view is stable"):
            varied = "UMAP neighbors (5, 15, and 30)" if method == "umap" else "t-SNE perplexity (5, 15, and 30)"
            st.markdown(
                f"This check refits **{method.upper()}** using three seeds and up to three settings for {varied}. "
                "Every run uses the same recorded sample. It describes layout sensitivity; it is not a population uncertainty interval."
            )
            st.caption("Neighbor overlap: higher is more stable. Distance Spearman: higher preserves relative distances. "
                       "Procrustes disparity: lower means layouts are more similar after rotation, translation, and scaling.")
            robustness_seeds = (11, 42, 73)
            parameter_sets = None
            if full_controls():
                seeds_text = st.text_input("Seeds (comma separated, up to three)", "11, 42, 73", key="lang2_robust_seeds",
                                           help="Distinct random starts used to test whether the displayed layout depends on initialization.")
                values = st.multiselect("Neighborhood settings", [5, 10, 15, 20, 30], default=[5, 15, 30],
                                        key="lang2_robust_parameters",
                                        help="Up to three plausible neighborhood scales to combine with the selected seeds.")[:3]
                try:
                    robustness_seeds = tuple(int(value.strip()) for value in seeds_text.split(",") if value.strip())
                except ValueError:
                    robustness_seeds = ()
                if method == "umap":
                    parameter_sets = [{"n_neighbors": min(value, len(X) - 1), "min_dist": 0.1,
                                       "metric": diagnostic_metric} for value in values]
                else:
                    parameter_sets = [{"perplexity": min(float(value), (len(X) - 1) / 2),
                                       "metric": diagnostic_metric} for value in values]
            if st.button("Run robustness check", key="lang2_robust",
                         help="Run up to nine bounded refits and summarize how strongly the map changes."):
                try:
                    with st.spinner("Comparing reducer runs…"):
                        result = projection_robustness(X, method=method, seeds=robustness_seeds,
                                                       parameter_sets=parameter_sets, max_samples=cap,
                                                       n_neighbors=k, metric=diagnostic_metric)
                        result.inputs = saved.result.inputs
                        result.provenance.update(representation_id=key, representation_analysis_id=key,
                                                 analysis_dependencies=[key])
                        captured = project.save_analysis(result, f"{saved.name} / {method} robustness")
                        project.configurations["language_robustness"] = captured.id
                except Exception as exc:
                    st.error(str(exc))
            robust = project.analyses.get(project.configurations.get("language_robustness"))
            robust_matches = bool(robust and not robust.stale
                                  and robust.result.provenance.get("representation_id") == key
                                  and robust.result.settings.get("method") == method)
            if robust_matches:
                stability = robust.result.tables["stability"]
                if not stability.empty:
                    summary = stability[["neighbor_overlap", "distance_spearman", "procrustes_disparity"]].agg(["mean", "min", "max"])
                    st.dataframe(summary, width="stretch")
                    download_table(stability, "projection_stability.csv", key="lang2_stability_download")
                with st.expander("Individual robustness runs"):
                    st.dataframe(robust.result.tables["runs"], hide_index=True, width="stretch")
                    diagnostics_panel(robust.result.diagnostics)
    else:
        st.caption("PCA is deterministic for these settings, so a seed-sensitivity check is not needed.")
    if len(_available(project, "projection")) >= 2:
        st.caption("Saved projections can be reopened and compared in Project.")


def _comparisons(project):
    section_header("Compare models", "Generate two representations of the same documents and examine whether the models organize them similarly.")
    columns = st.multiselect("Text variables", project.text_columns, default=project.text_columns,
                             key="lang2_compare_columns",
                             help="The same non-blank documents will be represented by both models.")
    model_a = _model_selector(key_prefix="lang2_compare_a", label="Model A")
    model_b = _model_selector(key_prefix="lang2_compare_b", label="Model B")
    compare_defaults = {"lang2_compare_revision_a": "", "lang2_compare_revision_b": "",
                        "lang2_compare_local": False, "lang2_compare_batch": 32,
                        "lang2_compare_threshold": 0.1}
    revision_a = retained_control(project, "lang2_compare_revision_a", "")
    revision_b = retained_control(project, "lang2_compare_revision_b", "")
    local_only = retained_control(project, "lang2_compare_local", False)
    batch_size = retained_control(project, "lang2_compare_batch", 32)
    threshold = retained_control(project, "lang2_compare_threshold", 0.1)
    if full_controls():
        with st.expander("Full model loading controls"):
            revision_a = st.text_input("Model A revision", key="lang2_compare_revision_a",
                                       help="Optional immutable commit, branch, or tag for Model A.")
            revision_b = st.text_input("Model B revision", key="lang2_compare_revision_b",
                                       help="Optional immutable commit, branch, or tag for Model B.")
            local_only = st.checkbox("Use local cached model files only", key="lang2_compare_local",
                                     help="Do not download model files; both selected models must already be cached locally.")
            batch_size = st.number_input("Encoding batch size", 1, 256, 32, key="lang2_compare_batch",
                                         help="Documents encoded per model batch.")
            threshold = st.slider("Warn before truncating this proportion of documents", 0.0, 1.0, 0.1, 0.05,
                                  key="lang2_compare_threshold",
                                  help="Require review when truncation affects at least this fraction of documents for either model.")
    else:
        hidden_controls_notice(project, compare_defaults)
    request = {
        "columns": columns,
        "models": [model_a, model_b],
        "revisions": [revision_a, revision_b],
        "local": local_only,
        "input_hash": dataframe_hash(project.frame[columns]) if columns else "",
    }
    request_hash = configuration_hash(request)
    invalid_models = not model_a.strip() or not model_b.strip() or model_a == model_b
    if model_a == model_b and model_a:
        st.warning("Choose two different models or model identifiers for a meaningful comparison.")
    if st.button("Preview both models", disabled=not columns or invalid_models, key="lang2_compare_preview",
                 help="Load both tokenizers and compare document coverage before generating embeddings."):
        try:
            previews = []
            with st.spinner("Loading both tokenizers and checking document lengths…"):
                for model_id, revision in ((model_a, revision_a), (model_b, revision_b)):
                    model, card = _load_model(model_id, revision, local_only)
                    previews.append(preview_tokens(project.frame, columns, model, model_id=model_id,
                                                   revision=revision or None, card=card))
            project.configurations["language_comparison_preview"] = {
                "request_hash": request_hash, "previews": previews,
            }
        except Exception as exc:
            st.error(str(exc))
    stored = project.configurations.get("language_comparison_preview", {})
    if stored.get("request_hash") != request_hash:
        empty_state("Preview the current text and model selections to prepare a direct comparison.")
        return
    previews = stored["previews"]
    coverage_rows = []
    for label, model_id, preview in zip(("Model A", "Model B"), (model_a, model_b), previews):
        lost = preview.table.tokens_removed_if_truncated.sum() / max(1, preview.table.content_tokens.sum())
        coverage_rows.append({"Model": label, "Identifier": model_id, "Documents": len(preview.texts),
                              "Token limit": preview.maximum_length,
                              "Documents over limit": preview.exceeding_fraction,
                              "Tokens lost if truncated": lost})
    coverage = pd.DataFrame(coverage_rows)
    st.markdown("**Coverage preview**")
    st.dataframe(coverage, hide_index=True, width="stretch",
                 column_config={"Documents over limit": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                "Tokens lost if truncated": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    strategy = st.selectbox("Long document strategy", ["truncate", "chunk_mean", "chunk_weighted"],
                            format_func=lambda value: {"truncate": "Truncate at each model's token limit",
                                                       "chunk_mean": "Mean across tokenizer chunks",
                                                       "chunk_weighted": "Weight chunks by original token count"}[value],
                            key="lang2_compare_strategy",
                            help="Apply the same high-level handling rule to both model-specific tokenizers.")
    normalize = st.checkbox("L2 normalize final document embeddings", True, key="lang2_compare_normalize",
                            help="Normalize each model's document vectors before geometric comparison.")
    substantial = any(preview.exceeding_fraction >= threshold and preview.exceeding_fraction > 0 for preview in previews)
    acknowledge = False
    if strategy == "truncate" and substantial:
        acknowledge = st.checkbox("I reviewed the coverage preview and accept model-specific truncation",
                                  key=f"lang2_compare_ack_{request_hash[:12]}",
                                  help="Required because truncation materially affects at least one selected model.")
    n_documents = min(len(preview.texts) for preview in previews)
    if n_documents < 3:
        st.warning("At least three shared non-blank documents are required to compare representation geometry.")
        return
    cap_default = min(500, n_documents)
    cap = min(n_documents, int(retained_control(project, "lang2_compare_cap", cap_default)))
    maximum_k = max(1, (min(n_documents, cap) - 1) // 2)
    k = min(maximum_k, int(retained_control(project, f"lang2_compare_k_{cap}", min(5, maximum_k))))
    seed = int(retained_control(project, "lang2_compare_seed", 42))
    comparison_defaults = {"lang2_compare_cap": cap_default,
                           f"lang2_compare_k_{cap}": min(5, maximum_k), "lang2_compare_seed": 42}
    if full_controls():
        with st.expander("Full comparison settings"):
            cap = st.number_input("Comparison sample cap", 3, min(2000, n_documents), cap_default, key="lang2_compare_cap",
                                  help="Maximum aligned documents used for pairwise geometric comparisons.")
            maximum_k = max(1, (min(n_documents, cap) - 1) // 2)
            k = st.number_input("Comparison neighborhood size", 1, maximum_k, min(5, maximum_k),
                                key=f"lang2_compare_k_{cap}",
                                help="Nearest neighbors used to calculate local-neighborhood agreement between models.")
            seed = st.number_input("Comparison sampling seed", 0, 2**31 - 1, 42, key="lang2_compare_seed",
                                   help="Reproduces the aligned document sample when the comparison is capped.")
    else:
        hidden_controls_notice(project, comparison_defaults)
    comparison_name = st.text_input("Comparison name", f"{model_a.split('/')[-1]} vs {model_b.split('/')[-1]}",
                                    key="lang2_compare_name", help="Name used in Project and reports.")
    if st.button("Generate and compare", type="primary",
                 disabled=not comparison_name.strip() or (strategy == "truncate" and substantial and not acknowledge),
                 key="lang2_compare", help="Reuse matching cached embeddings or generate both, then compare them on aligned documents."):
        try:
            generated = []
            with st.spinner("Generating or reusing both representations…"):
                for label, model_id, revision, preview in zip(("Model A", "Model B"), (model_a, model_b),
                                                               (revision_a, revision_b), previews):
                    representation = find_cached_representation(project, preview, strategy=strategy, normalize=normalize)
                    if representation is None:
                        model, _ = _load_model(model_id, revision, local_only)
                        result = generate_representation(preview, model, strategy=strategy, normalize=normalize,
                                                         acknowledge_truncation=acknowledge,
                                                         substantial_fraction=threshold, batch_size=int(batch_size))
                        representation = project.save_analysis(result, f"{label} · {model_id.split('/')[-1]}")
                    generated.append(representation)
                named = {f"Model A · {model_a}": generated[0].result,
                         f"Model B · {model_b}": generated[1].result}
                result = compare_representations(named, n_neighbors=int(k), max_samples=int(cap), seed=int(seed))
                identifiers = [entry.id for entry in generated]
                result.settings.update(model_ids=[model_a, model_b], strategy=strategy, normalize=normalize,
                                       request_hash=request_hash)
                result.provenance.update(representation_ids=identifiers, analysis_dependencies=identifiers)
                captured = project.save_analysis(result, comparison_name)
                project.configurations["language_comparison"] = captured.id
        except Exception as exc:
            st.error(str(exc))
    saved_comparison = project.analyses.get(project.configurations.get("language_comparison"))
    comparison_matches = bool(saved_comparison and not saved_comparison.stale
                              and saved_comparison.result.settings.get("request_hash") == request_hash)
    if comparison_matches:
        section_header("Model comparison", saved_comparison.name)
        comparison_table = saved_comparison.result.tables["comparisons"].copy()
        display_columns = ["representation_a", "representation_b", "similarity_spearman_rsa",
                           "distance_spearman_rsa", "neighbor_overlap", "procrustes_disparity"]
        display = comparison_table[display_columns].rename(columns={
            "representation_a": "Model A", "representation_b": "Model B",
            "similarity_spearman_rsa": "Similarity rank agreement",
            "distance_spearman_rsa": "Distance rank agreement",
            "neighbor_overlap": "Neighbor overlap",
            "procrustes_disparity": "2D alignment disparity",
        })
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption("Rank agreement and neighbor overlap are better when nearer 1. Alignment disparity is better when nearer 0. "
                   "These describe geometry on the shared documents; they do not identify which model is more accurate.")
        with st.expander("Coverage and complete comparison tables"):
            st.dataframe(saved_comparison.result.tables["coverage"], hide_index=True, width="stretch")
            download_table(comparison_table, "representation_comparison.csv", key="lang2_compare_download_comparisons")
            download_table(saved_comparison.result.tables["coverage"], "representation_coverage.csv",
                           key="lang2_compare_download_coverage")
            diagnostics_panel(saved_comparison.result.diagnostics)
        for name, pair in saved_comparison.result.results["aligned_projections"].items():
            combined = pd.concat([
                pd.DataFrame(pair["a"], columns=["X", "Y"]).assign(Representation=pair["name_a"]),
                pd.DataFrame(pair["b"], columns=["X", "Y"]).assign(Representation=pair["name_b"]),
            ], ignore_index=True)
            identities = saved_comparison.result.provenance["sample_identities"]
            combined["Observation"] = [f"{item['source_column']} / {item['index']}" for item in identities] * 2
            st.plotly_chart(px.scatter(combined, x="X", y="Y", facet_col="Representation",
                                       hover_data=["Observation"], title="Aligned two-dimensional views"),
                            width="stretch", key=f"lang2_aligned_{configuration_hash(name)[:10]}")


def render(project):
    section_header("Language", "Inspect document coverage, save reusable representations, and compare their relational structure.")
    if project.dataset is None:
        empty_state("Upload a dataset in Data first.")
        return
    view = tab_strip(["Representations", "Projections", "Compare models"], key="language_view",
                     default="Representations", project=project,
                     help="Create reusable embeddings, inspect a low-dimensional map, or compare two model geometries.")
    if view == "Representations":
        _representations(project)
    elif view == "Projections":
        _projections(project)
    else:
        _comparisons(project)
