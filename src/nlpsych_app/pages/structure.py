"""Exploratory topic discovery separated from bounded sensitivity validation."""
from __future__ import annotations

import html
import re
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
from nlpsych_app.state.widgets import st

from nlpsych.structure import RerunSpec, document_projection, fit_structure, run_stability
from nlpsych_app.components import (diagnostics_panel, download_table, empty_state, full_controls,
                                    hidden_controls_notice, metric_cards, note_card,
                                    retained_control, section_header)
from nlpsych_app.components import tab_strip


def render(project):
    section_header("Structure", "Discover recurring themes, inspect the responses behind them, and check whether the solution survives reasonable changes.")
    view = tab_strip(["Discover", "Stability"], key="structure_view", default="Discover", project=project,
                     help="Discover a topic solution or test how a saved solution changes across bounded reruns.")
    if view == "Discover":
        _discovery(project)
    else:
        _validation(project)


def _available(project, kind):
    return {key: analysis for key, analysis in project.analyses.items() if analysis.analysis_type == kind and not analysis.stale}


def _discovery(project):
    representations = _available(project, "representation")
    if not representations:
        empty_state("Save a named representation in Language to begin a topic analysis with recorded inputs.")
        return
    representation_id = st.selectbox("Saved representation", list(representations),
                                      format_func=lambda key: representations[key].name, key="structure_representation",
                                      help="Saved embedding representation used as the input to topic discovery.")
    representation = representations[representation_id]
    data = representation.result.results
    embeddings = data["embeddings"]
    n, dim = embeddings.shape
    st.caption(f"{n:,} text cells · {dim:,} embedding dimensions · {representation.name}")
    if n < 4:
        empty_state("Discovery requires at least four text observations.")
        return
    st.markdown("**Choose what counts as a useful topic**")
    left, right = st.columns(2)
    with left:
        minimum_cluster = st.number_input(
            "Smallest topic worth identifying", 2, n, min(10, n), key="structure_min_cluster",
            help="The smallest number of responses that may form a topic. Larger values favor fewer, broader topics and more noise.",
        )
    with right:
        name = st.text_input("Solution name", f"Topics · {representation.name}", key="structure_name",
                             help="Name used for this discovery solution, its downstream variables, and reports.")

    defaults = {
        "structure_reducer": "umap", "structure_components": min(5, n, dim), "structure_seed": 42,
        "structure_neighbors": min(15, max(2, n - 1)), "structure_min_dist": 0.0,
        "structure_auto_samples": True, "structure_min_samples": min(5, n - 1),
        "structure_probabilities": True, "structure_terms": 10, "structure_ngram": 2,
        "structure_stopwords": "None", "structure_min_df": 1, "structure_max_df": 1.0,
    }
    reducer = retained_control(project, "structure_reducer", defaults["structure_reducer"])
    components = min(min(n, dim), int(retained_control(project, "structure_components", defaults["structure_components"])))
    seed = int(retained_control(project, "structure_seed", 42))
    neighbors = min(max(2, n - 1), int(retained_control(project, "structure_neighbors", defaults["structure_neighbors"])))
    distance = float(retained_control(project, "structure_min_dist", 0.0))
    automatic_samples = bool(retained_control(project, "structure_auto_samples", True))
    samples = min(n - 1, int(retained_control(project, "structure_min_samples", defaults["structure_min_samples"])))
    probabilities = bool(retained_control(project, "structure_probabilities", True))
    terms = int(retained_control(project, "structure_terms", 10))
    ngram = int(retained_control(project, "structure_ngram", 2))
    stopwords = retained_control(project, "structure_stopwords", "None")
    minimum_df = min(n, int(retained_control(project, "structure_min_df", 1)))
    maximum_df = float(retained_control(project, "structure_max_df", 1.0))
    if full_controls():
        with st.expander("Full clustering controls"):
            reducer = st.selectbox("Reducer used before clustering", ["umap", "pca"], key="structure_reducer",
                                   help="UMAP can preserve nonlinear neighborhoods; PCA is deterministic and easier to reproduce.")
            components = st.number_input("Dimensions used for clustering", 1, min(n, dim), min(5, n, dim),
                                         key="structure_components",
                                         help="Internal reduced dimensions supplied to HDBSCAN. This does not control the two-dimensional result map.")
            seed = st.number_input("Random seed", 0, 2**31 - 1, 42, key="structure_seed",
                                   help="Reproduces stochastic reduction. Seed sensitivity can be checked after discovery.")
            neighbors = st.number_input("UMAP neighbors", 2, max(2, n - 1), min(15, max(2, n - 1)), disabled=reducer != "umap",
                                        key="structure_neighbors", help="UMAP local neighborhood size used before clustering.")
            distance = st.slider("UMAP minimum distance", 0., 1., 0., .05, disabled=reducer != "umap", key="structure_min_dist",
                                 help="UMAP minimum distance between embedded points.")
            automatic_samples = st.checkbox("Use minimum cluster size as HDBSCAN minimum samples", True, key="structure_auto_samples",
                                            help="Use the same value for minimum cluster size and minimum samples.")
            samples = st.number_input("HDBSCAN minimum samples", 1, n - 1, min(5, n - 1), disabled=automatic_samples,
                                      key="structure_min_samples", help="Controls how conservative HDBSCAN is about noise.")
            probabilities = st.checkbox("Calculate topic membership strengths", True, key="structure_probabilities",
                                        help="Ask HDBSCAN/BERTopic to compute membership strengths when available.")
            st.caption("These settings affect the fitted solution. The result map is a separate view; geometry diagnostics use the original embeddings.")
        with st.expander("Full topic-word controls"):
            terms = st.slider("Top terms per topic", 3, 30, 10, key="structure_terms",
                              help="Number of terms reported for each topic.")
            ngram = st.selectbox("Maximum term length (words)", [1, 2, 3], index=1, key="structure_ngram",
                                 help="Maximum number of words allowed in topic phrases.")
            stopwords = st.selectbox("Stopword removal", ["None", "English"], key="structure_stopwords",
                                     help="Optional stopword list applied when summarizing topic words.")
            minimum_df = st.number_input("Minimum aggregated topic documents per term", 1, n, 1, key="structure_min_df",
                                         help="Minimum number of topic-level documents a term must appear in.")
            maximum_df = st.slider("Maximum aggregated topic-document fraction per term", 0.1, 1., 1., 0.05, key="structure_max_df",
                                   help="Drop terms that appear in more than this fraction of topic-level documents.")
            st.caption("Topic words summarize the fitted clusters. Membership strengths are density scores, not calibrated probabilities of substantive membership.")
    else:
        hidden_controls_notice(project, defaults)
    configuration = dict(cluster_reduce_method=reducer, cluster_reduce_n_components=int(components),
                         hdbscan_min_cluster_size=int(minimum_cluster), hdbscan_min_samples=None if automatic_samples else int(samples),
                         random_state=int(seed), umap_n_neighbors=int(neighbors), umap_min_dist=distance,
                         top_n_words=terms, ngram_range=(1, ngram), vectorizer_stop_words=None if stopwords == "None" else "english",
                         vectorizer_min_df=int(minimum_df), vectorizer_max_df=maximum_df, calculate_probabilities=probabilities)

    possible_topics = max(1, n // int(minimum_cluster))
    estimate_columns = st.columns(4)
    estimate_columns[0].metric("Responses", f"{n:,}")
    estimate_columns[1].metric("Embedding dimensions", f"{dim:,}")
    estimate_columns[2].metric("Smallest topic", int(minimum_cluster))
    estimate_columns[3].metric("Maximum by size", f"≤ {possible_topics}")
    if n < 30:
        st.warning("This is a small corpus for exploratory topic discovery. Treat the result as a response grouping to inspect, not a stable topic taxonomy.")
    else:
        st.caption("The maximum is only a size-based upper bound. Density structure may yield fewer topics and may leave some responses as noise.")
    if st.button("Fit and save discovery solution", key="structure_fit", type="primary",
                 help="Fit BERTopic with the selected representation and save the solution with diagnostics."):
        try:
            with st.spinner("Fitting the declared topic configuration and diagnostics…"):
                result = fit_structure(data["texts"], embeddings, data["metadata"], settings=configuration,
                                       representation_id=representation_id, inputs=representation.result.inputs)
                saved = project.save_analysis(result, name)
                project.configurations["structure_latest"] = saved.id
            st.success("Discovery solution saved. Inspect it below and assess sensitivity in Validation.")
        except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as error:
            st.error(str(error))
    latest = project.analyses.get(project.configurations.get("structure_latest"))
    if latest and not latest.stale and latest.result.provenance.get("representation_analysis_id") == representation_id:
        _render_solution(project, latest, key="structure_latest")


def _validation(project):
    solutions = _available(project, "structure")
    references = {key: saved for key, saved in solutions.items() if not saved.result.provenance.get("perturbation")}
    if not references:
        empty_state("Fit a discovery solution before configuring sensitivity analyses.")
        return
    reference_id = st.selectbox("Reference solution", list(references), format_func=lambda key: references[key].name,
                                 key="structure_validation_reference",
                                 help="Saved discovery solution used as the reference for sensitivity reruns.")
    reference = references[reference_id]
    st.markdown("**What uncertainty do you want to examine?**")
    mode = st.selectbox("Stability question", ["Random seeds", "Bootstrap samples", "Parameter sensitivity"],
                        key="structure_validation_kind",
                        help="Choose whether reruns change seeds, resample documents, or vary one topic-model setting.")
    explanations = {
        "Random seeds": "Do stochastic parts of the same analysis recover similar response groupings?",
        "Bootstrap samples": "Does the solution persist when the observed response corpus changes?",
        "Parameter sensitivity": "Does one analyst-selected clustering setting substantially change the solution?",
    }
    note_card(mode, explanations[mode])
    seed = int(retained_control(project, "structure_validation_seed", 101))
    if full_controls():
        seed = st.number_input("First rerun seed", 0, 2**31 - 21, 101, key="structure_validation_seed",
                               help="Seed used for the first rerun; later reruns increment from this value.")
    specifications = []
    if mode in {"Random seeds", "Bootstrap samples"}:
        count = int(retained_control(project, "structure_validation_runs", 5))
        if full_controls():
            count = st.slider("Number of reruns", 2, 20, 5, key="structure_validation_runs",
                              help="Number of complete topic-model refits to run.")
        kind = "seed" if mode == "Random seeds" else "bootstrap"
        specifications = [RerunSpec(kind=kind, random_state=int(seed) + index) for index in range(count)]
    else:
        parameters = ["cluster_reduce_n_components", "hdbscan_min_cluster_size", "hdbscan_min_samples"]
        if reference.result.settings["cluster_reduce_method"] == "umap":
            parameters = ["umap_n_neighbors", "umap_min_dist"] + parameters
        parameter_labels = {
            "umap_n_neighbors": "UMAP neighborhood size", "umap_min_dist": "UMAP minimum distance",
            "cluster_reduce_n_components": "Clustering dimensions",
            "hdbscan_min_cluster_size": "Smallest topic size", "hdbscan_min_samples": "HDBSCAN conservativeness",
        }
        parameter = st.selectbox("Vary one setting", parameters, key="structure_sensitivity_parameter",
                                 format_func=lambda value: parameter_labels[value],
                                 help="Single topic-model setting to vary across sensitivity reruns.")
        default = "0.0, 0.1, 0.3" if parameter == "umap_min_dist" else "5, 10, 15"
        raw = st.text_input("Values (comma separated; at most 20)", default, key=f"structure_sensitivity_values_{parameter}",
                            help="Comma-separated values to test for the selected parameter.")
        try:
            values = [float(value.strip()) if parameter == "umap_min_dist" else int(value.strip()) for value in raw.split(",") if value.strip()]
            values = list(dict.fromkeys(values))
            if not 1 <= len(values) <= 20:
                raise ValueError("Specify between one and twenty unique values.")
            specifications = [RerunSpec(kind="parameter", random_state=int(seed), parameters={parameter: value}) for value in values]
        except ValueError as error:
            st.warning(str(error))
    st.caption("All other settings remain fixed. Choose a defensible range before inspecting results; these reruns describe sensitivity and do not prove substantive validity.")
    if mode == "Bootstrap samples":
        st.info("Each rerun fits n sampled rows with replacement. Comparison counts each observed document identity once. "
                "Unsampled documents are excluded and coverage is reported. Repeated-participant dependence is not addressed by this document bootstrap.")
    name = st.text_input("Validation analysis name", f"{mode} · {reference.name}", key="structure_validation_name",
                         help="Name used for the saved validation audit.")
    memory_mib = int(retained_control(project, "structure_memory_budget", 512))
    estimate = reference.result.results["embeddings"].nbytes * len(specifications) * 3 / 1024**2
    if full_controls():
        with st.expander("Memory budget"):
            memory_mib = st.number_input("Budget for retained embedding copies (MiB)", 64, 4096, 512, 64, key="structure_memory_budget",
                                         help="Lower-bound memory budget for saved embedding copies retained across reruns.")
            st.caption(f"Estimated embedding copies: {estimate:.1f} MiB. Fitted topic models, metadata and temporary computations need additional memory.")
    preflight = st.columns(4)
    preflight[0].metric("Requested fits", len(specifications))
    preflight[1].metric("Responses per fit", len(reference.result.results["texts"]))
    preflight[2].metric("Embedding-copy estimate", f"{estimate:.1f} MiB")
    preflight[3].metric("Configured budget", f"{int(memory_mib)} MiB")
    if st.button("Run bounded validation and save", key="structure_run_validation", disabled=not specifications,
                 help="Run the declared bounded reruns and save both successful solutions and the validation audit."):
        try:
            progress = st.progress(0., text="Starting complete topic-model reruns…")
            result = run_stability(reference.result, specifications, reference_id=reference_id,
                                    max_embedding_bytes=int(memory_mib) * 1024**2,
                                    progress=lambda completed, total: progress.progress(completed / total, text=f"Rerun {completed} of {total}"))
            saved_ids = []
            completed_rows = result.tables["reruns"].loc[result.tables["reruns"]["status"].eq("completed")]
            for solution, row in zip(result.results["solutions"], completed_rows.to_dict("records")):
                saved_ids.append(project.save_analysis(solution, f"{name} · rerun {row['rerun']}").id)
            result.results["solution_analysis_ids"] = saved_ids
            result.provenance["analysis_dependencies"] = list(dict.fromkeys(result.provenance.get("analysis_dependencies", []) + saved_ids))
            result.results.pop("solutions", None)
            saved = project.save_analysis(result, name)
            project.configurations["structure_validation_latest"] = saved.id
            st.success(f"Saved {result.results['completed']} of {result.results['requested']} rerun solutions and the full validation audit.")
        except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError) as error:
            st.error(str(error))
    latest = project.analyses.get(project.configurations.get("structure_validation_latest"))
    if latest and not latest.stale:
        _render_validation(project, latest, key="structure_validation_latest")


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value.strip()).strip("_").lower()
    return value[:48] or "topics"


def _wrapped(value, width=68, limit=700) -> str:
    value = str(value).replace("\r", " ").replace("\n", " ").strip()
    if len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    escaped = html.escape(value)
    return "<br>".join(textwrap.wrap(escaped, width=width, break_long_words=False)) or escaped


def _document_map(project, saved, *, key):
    result = saved.result
    assignments = result.tables["assignments"].reset_index(drop=True).copy()
    coordinates = document_projection(result.results["embeddings"])
    assignments["Dimension 1"], assignments["Dimension 2"] = coordinates[:, 0], coordinates[:, 1]
    assignments["__position"] = np.arange(len(assignments))
    assignments["__response"] = assignments["text"].map(_wrapped)
    assignments["__identity"] = assignments["index"].map(str)
    topic_ids = assignments["topic_id"].drop_duplicates().tolist()
    controls, plot = st.columns([1, 3], gap="large")
    with controls:
        with st.container(border=True):
            st.markdown("#### Explore the map")
            chosen = st.selectbox(
                "Show topic", ["all"] + topic_ids, key=f"{key}_map_topic",
                format_func=lambda value: "All topics" if value == "all" else (
                    "Noise / unassigned" if value == -1 else assignments.loc[assignments.topic_id.eq(value), "topic_label"].iloc[0]
                ), help="Filter the displayed responses without refitting the solution.",
            )
            show_noise = st.checkbox("Show noise responses", True, disabled=chosen != "all",
                                     key=f"{key}_map_noise", help="Include responses HDBSCAN did not assign to a topic.")
            marker_size = st.slider("Point size", 3, 18, 8, key=f"{key}_map_size",
                                    help="Marker size for the document overview.")
            opacity = st.slider("Opacity", .15, 1., .8, .05, key=f"{key}_map_opacity",
                                help="Lower opacity reveals overlapping observations.")
            height = st.slider("Figure height", 400, 900, 560, 20, key=f"{key}_map_height",
                               help="Displayed map height in pixels.")
            show_legend = st.checkbox("Show topic legend", True, key=f"{key}_map_legend",
                                      help="Show or hide the topic legend.")
    displayed = assignments.copy()
    if chosen != "all":
        displayed = displayed.loc[displayed.topic_id.eq(chosen)].copy()
    elif not show_noise:
        displayed = displayed.loc[displayed.topic_id.ne(-1)].copy()
    displayed["Display topic"] = displayed["topic_label"].astype(str)
    figure = px.scatter(
        displayed, x="Dimension 1", y="Dimension 2", color="Display topic",
        custom_data=["__position", "__response", "__identity", "source_column", "topic_probability"],
        opacity=opacity, height=height, template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    figure.update_traces(
        marker_size=marker_size,
        hovertemplate=("<b>Response</b>: %{customdata[1]}<br><b>Row</b>: %{customdata[2]}<br>"
                       "<b>Source</b>: %{customdata[3]}<br><b>Membership strength</b>: %{customdata[4]:.3f}<extra></extra>"),
    )
    figure.update_layout(showlegend=show_legend, legend_title_text="Topic")
    with plot:
        selection = st.plotly_chart(figure, width="stretch", key=f"{key}_document_map",
                                    on_select="rerun", selection_mode=("points", "box", "lasso"))
        points = getattr(getattr(selection, "selection", None), "points", [])
        positions = []
        for point in points:
            custom = point.get("customdata", []) if isinstance(point, dict) else []
            if custom:
                positions.append(int(custom[0]))
        if positions:
            selected = assignments.iloc[sorted(set(positions))][
                ["index", "source_column", "text", "topic_label", "topic_probability", "is_outlier"]
            ]
            with st.expander(f"Selected responses ({len(selected)})", expanded=True):
                st.dataframe(selected, hide_index=True, width="stretch")
                download_table(selected, "selected_topic_responses.csv", key=f"{key}_selected_download")
        download_table(
            displayed[["index", "source_column", "text", "topic_id", "topic_label", "topic_probability",
                       "is_outlier", "Dimension 1", "Dimension 2"]],
            "topic_document_map.csv", key=f"{key}_map_download",
        )
    st.caption("This deterministic PCA map is for inspecting responses. The fitted clusters were formed in the recorded clustering space, not in this two-dimensional display.")


def _topic_browser(project, saved, *, key):
    result = saved.result
    topics = result.tables["topics"]
    available = [int(value) for value in topics["topic_id"] if int(value) != -1]
    if not available:
        st.warning("This fit did not produce a non-noise topic to inspect. Increase the corpus, reduce the minimum topic size, or review advanced clustering settings.")
        return
    annotations = project.configurations.setdefault("structure_topic_annotations", {}).setdefault(saved.id, {})
    selected = st.selectbox(
        "Topic to inspect", available, key=f"{key}_topic_browser",
        format_func=lambda topic: annotations.get(str(topic), {}).get("label")
        or topics.loc[topics.topic_id.eq(topic), "topic_label"].iloc[0],
        help="Choose a topic to inspect its terms, responses, and membership strengths.",
    )
    summary = topics.loc[topics.topic_id.eq(selected)].iloc[0]
    assignments = result.tables["assignments"].loc[result.tables["assignments"].topic_id.eq(selected)].copy()
    strength = pd.to_numeric(assignments["topic_probability"], errors="coerce")
    metric_cards({"Responses": int(summary["count"]), "Share of corpus": f"{summary['share']:.1%}",
                  "Mean membership strength": f"{strength.mean():.3f}" if strength.notna().any() else "Unavailable"})
    st.markdown(f"**Top terms:** {summary['top_terms']}")
    current = annotations.get(str(selected), {})
    label = st.text_input("Researcher label", current.get("label", ""), key=f"{key}_annotation_label_{selected}",
                          placeholder="e.g., difficulty sleeping", help="Optional human interpretation retained with this project session.")
    note = st.text_area("Interpretive note", current.get("note", ""), key=f"{key}_annotation_note_{selected}",
                        placeholder="What makes this topic coherent? Where is it ambiguous?",
                        help="Record a cautious interpretation or concerns about this topic.")
    if st.button("Save topic annotation", key=f"{key}_annotation_save_{selected}",
                 help="Save this label and note with the selected analysis."):
        annotations[str(selected)] = {"label": label.strip(), "note": note.strip()}
        st.success("Topic annotation saved.")
    representatives = assignments.sort_values("topic_probability", ascending=False, na_position="last").head(10)
    st.dataframe(representatives[["index", "source_column", "text", "topic_probability"]],
                 hide_index=True, width="stretch")
    download_table(assignments, f"topic_{selected}_responses.csv", key=f"{key}_topic_download_{selected}")


def _apply_topic_assignments(project, saved, prefix: str, *, replace=False, include_details=True) -> list[str]:
    from nlpsych.structure import apply_topic_assignments

    return apply_topic_assignments(
        project,
        saved,
        prefix,
        replace=replace,
        include_details=include_details,
    )


def _quality_checklist(project, saved):
    result, metrics = saved.result, saved.result.results["metrics"]
    assigned = metrics["assigned_observations"]
    total = metrics["observations"]
    note_card("Coverage", f"{assigned:,} of {total:,} responses were assigned; {metrics['noise_fraction']:.1%} remain noise for inspection.")
    largest = metrics.get("largest_topic_fraction_of_assigned", np.nan)
    size_text = "Topic size balance is unavailable."
    if np.isfinite(largest):
        size_text = f"The largest topic contains {largest:.1%} of assigned responses. Review whether it is coherent or overly broad."
    note_card("Topic size", size_text)
    similarities = result.tables.get("centroid_similarity", pd.DataFrame())
    if len(similarities) > 1:
        values = similarities.to_numpy(dtype=float).copy()
        np.fill_diagonal(values, np.nan)
        note_card("Representation overlap", f"The most similar pair of topic centroids has cosine similarity {np.nanmax(values):.3f}. Inspect high-similarity topics for redundancy.")
    audits = [analysis for analysis in project.analyses.values()
              if analysis.analysis_type == "structure_stability"
              and analysis.result.provenance.get("reference_structure_analysis_id") == saved.id and not analysis.stale]
    note_card("Stability", f"{len(audits)} saved stability audit(s) use this discovery as their reference."
              if audits else "This discovery has not yet been checked across seeds, samples, or parameter choices.")


def _render_solution(project, saved, *, key):
    result = saved.result
    section_header(saved.name, "Explore the responses first; use diagnostics to qualify the interpretation rather than to select a single 'best' score.")
    metrics = result.results["metrics"]
    metric_cards({"Topics": metrics["topics"], "Noise": f"{metrics['noise_fraction']:.1%}",
                  "Assigned responses": metrics["assigned_observations"]})
    st.markdown("**Document map**")
    _document_map(project, saved, key=key)
    st.markdown("**Topic browser**")
    _topic_browser(project, saved, key=key)
    with st.expander("Interpretive checklist", expanded=True):
        _quality_checklist(project, saved)

    with st.expander("Add topic assignments to working data"):
        st.caption("Topic ID and label become available in Data, Language, Modeling, and exports. Multiple text sources receive separate namespaced columns.")
        prefix = st.text_input("Variable prefix", _slug(saved.name), key=f"{key}_apply_prefix",
                               help="Prefix for topic ID, label, membership strength, and noise columns.")
        existing_owned = [name for name, variable in project.derived_variables.items()
                          if variable.definition.get("structure_analysis_id") == saved.id]
        replace = st.checkbox("Refresh this solution's existing assignment variables", bool(existing_owned),
                              key=f"{key}_apply_replace", disabled=not existing_owned,
                              help="Replace variables previously created from this same saved solution.")
        include_details = False
        if full_controls():
            include_details = st.checkbox("Also add membership strength and noise flags", True,
                                          key=f"{key}_apply_details",
                                          help="Add HDBSCAN membership strength and outlier status alongside topic ID and label.")
        if st.button("Add assignments to working data", key=f"{key}_apply", type="primary",
                     help="Create reusable topic assignment variables in the shared working data."):
            try:
                outputs = _apply_topic_assignments(project, saved, prefix, replace=replace,
                                                   include_details=include_details)
                st.success("Added: " + ", ".join(outputs))
            except ValueError as error:
                st.error(str(error))

    with st.expander("Additional topic figures"):
        from nlpsych.topic_modeling import build_topic_plot
        choices = {"Term bars": "barchart", "Topic relationships": "intertopic_map", "Topic heatmap": "heatmap",
                   "Topic hierarchy": "hierarchy", "Term ranks": "term_rank", "BERTopic document view": "documents"}
        label = st.selectbox("Figure", list(choices), key=f"{key}_plot_type",
                             help="Optional BERTopic visualization for the saved solution.")
        plot_type = choices[label]
        runtime_model = result.results.get("model")
        if runtime_model is None:
            st.info("This restored project contains the saved solution and existing figures, but the fitted runtime model was intentionally omitted. Rerun discovery to build a new model-dependent topic figure.")
        if st.button("Build figure", key=f"{key}_plot_build", disabled=runtime_model is None,
                     help="Build the selected optional topic figure from the fitted runtime model."):
            try:
                kwargs = {}
                if plot_type == "documents":
                    kwargs = dict(docs=result.results["texts"], reduced_embeddings=document_projection(result.results["embeddings"]))
                result.figures[plot_type] = build_topic_plot(runtime_model, plot_type, **kwargs)
            except (ValueError, RuntimeError, TypeError, IndexError) as error:
                st.warning(f"This visualization is unavailable for the fitted solution: {error}")
        if plot_type in result.figures:
            st.plotly_chart(result.figures[plot_type], width="stretch", key=f"{key}_topic_figure")

    with st.expander("Technical diagnostics and downloads"):
        st.dataframe(pd.DataFrame([metrics]), width="stretch", hide_index=True)
        for table_key in ["topics", "assignments", "cluster_diagnostics", "topic_quality", "topic_redundancy",
                          "centroid_similarity", "noise_observations"]:
            st.markdown(f"**{table_key.replace('_', ' ').title()}**")
            st.dataframe(result.tables[table_key], width="stretch", hide_index=True)
            download_table(result.tables[table_key], f"{table_key}.csv", key=f"{key}_{table_key}_download")
        diagnostics_panel(result.diagnostics)


def _render_validation(project, saved, *, key):
    section_header(saved.name)
    reference = project.analyses.get(saved.result.provenance.get("reference_structure_analysis_id"))
    _validation_summary(saved.result, reference=reference)
    failed = saved.result.tables.get("reruns", pd.DataFrame())
    if not failed.empty and "status" in failed:
        failed = failed.loc[failed.status.eq("failed")]
        if not failed.empty:
            with st.expander(f"Failed reruns ({len(failed)})", expanded=True):
                st.dataframe(failed, width="stretch", hide_index=True)
    with st.expander("Detailed validation tables and downloads"):
        for name, table in saved.result.tables.items():
            st.markdown(f"**{name.replace('_', ' ').title()}**")
            st.dataframe(table, width="stretch", hide_index=True)
            download_table(table, f"{name}.csv", key=f"{key}_{saved.id}_{name}")
        diagnostics_panel(saved.result.diagnostics)
    st.caption("Observed unmatched topics receive zero Jaccard; topics absent from a resample remain unobserved. ARI includes noise. Ranges are descriptive, not confidence intervals.")


def _validation_summary(result, *, reference=None) -> None:
    reruns = result.tables.get("reruns", pd.DataFrame())
    topics = result.tables.get("topic_stability", pd.DataFrame())
    if reruns.empty:
        empty_state("No completed validation reruns were available to summarize.")
        return
    completed = reruns.loc[reruns["status"].eq("completed")]
    failed = int(reruns["status"].eq("failed").sum()) if "status" in reruns else 0
    metrics = {"Completed reruns": f"{len(completed)} / {len(reruns)}", "Failed reruns": failed}
    for column, label in [("weighted_reference_jaccard", "Topic overlap"), ("ari_including_noise", "ARI")]:
        if column in completed and completed[column].notna().any():
            values = completed[column].dropna()
            metrics[label] = f"{values.mean():.3f} mean · {values.min():.3f}–{values.max():.3f}"
    if "unmatched_candidate_topics" in completed and completed["unmatched_candidate_topics"].notna().any():
        metrics["Unmatched topics"] = int(completed["unmatched_candidate_topics"].sum())
    if "noise_fraction_sampled" in completed and completed["noise_fraction_sampled"].notna().any():
        metrics["Noise range"] = f"{completed['noise_fraction_sampled'].min():.1%} - {completed['noise_fraction_sampled'].max():.1%}"
    metric_cards(metrics)
    chart_columns = [column for column in ["weighted_reference_jaccard", "ari_including_noise", "reference_coverage"]
                     if column in completed and completed[column].notna().any()]
    if chart_columns:
        chart = completed[["rerun"] + chart_columns].melt("rerun", var_name="Measure", value_name="Value")
        labels = {"weighted_reference_jaccard": "Topic membership overlap", "ari_including_noise": "ARI including noise",
                  "reference_coverage": "Reference coverage"}
        chart["Measure"] = chart["Measure"].map(labels)
        st.plotly_chart(px.line(chart, x="rerun", y="Value", color="Measure", markers=True,
                                template="plotly_white", range_y=[0, 1]), width="stretch")
    if reference is not None and "noise_fraction_sampled" in completed and completed["noise_fraction_sampled"].notna().any():
        reference_noise = reference.result.results["metrics"]["noise_fraction"]
        changes = completed["noise_fraction_sampled"] - reference_noise
        note_card("Noise sensitivity", f"The reference solution had {reference_noise:.1%} noise. Reruns changed this by "
                  f"{changes.min():+.1%} to {changes.max():+.1%}.")
    if "weighted_reference_jaccard" in completed and completed["weighted_reference_jaccard"].notna().any():
        values = completed["weighted_reference_jaccard"].dropna()
        note_card("How to read this", f"Observed topic-membership overlap ranged from {values.min():.3f} to {values.max():.3f}. "
                  "Inspect the least stable topics below; no universal cutoff establishes substantive validity.")
    if not topics.empty and "mean" in topics:
        st.markdown("**Topics that changed most**")
        st.dataframe(topics.sort_values("mean", ascending=True).head(10), hide_index=True, width="stretch")
        st.caption("Lowest topic-level membership overlap appears first. Splits, merges, disappearance, and unmatched topics can all reduce it.")


def _saved(project):
    analyses = {
        key: saved for key, saved in project.analyses.items()
        if saved.analysis_type == "structure_stability"
        or (saved.analysis_type == "structure" and not saved.result.provenance.get("perturbation"))
    }
    if not analyses:
        empty_state("Discovery and validation analyses will appear here once saved.")
    else:
        chosen = st.selectbox("Saved Structure analysis", list(analyses),
                              format_func=lambda identifier: analyses[identifier].name
                              + (" · stability audit" if analyses[identifier].analysis_type == "structure_stability" else " · discovery")
                              + (" · stale" if analyses[identifier].stale else ""),
                              key="structure_saved_choice",
                              help="Primary discovery solutions and grouped stability audits. Individual reruns are hidden from this list.")
        saved = analyses[chosen]
        if saved.stale:
            st.warning(f"These results refer to previous inputs: {saved.stale_reason}")
        if saved.analysis_type == "structure":
            _render_solution(project, saved, key="structure_saved")
            children = [entry for entry in project.analyses.values()
                        if entry.analysis_type == "structure"
                        and entry.result.provenance.get("reference_structure_analysis_id") == saved.id
                        and entry.result.provenance.get("perturbation")]
            if children:
                with st.expander(f"Validation rerun solutions ({len(children)})"):
                    st.dataframe(pd.DataFrame([
                        {"name": entry.name, "perturbation": entry.result.provenance.get("perturbation"),
                         "topics": entry.result.results["metrics"]["topics"],
                         "noise": entry.result.results["metrics"]["noise_fraction"], "stale": entry.stale}
                        for entry in children
                    ]), hide_index=True, width="stretch")
        else:
            _render_validation(project, saved, key="structure_saved_validation")
