"""Topic discovery, topic figures, annotations, comparison and stability."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..contracts import (
    AnalysisRunResponse,
    StructureComparisonRequest,
    StructurePlotRequest,
    StructureRunRequest,
    StructureRuntimeResponse,
    StructureSearchRequest,
    StructureStabilityRequest,
    TopicAnnotationRequest,
    TopicMaterializeRequest,
)
from .core import (
    WebServiceError,
)


def _stop_words_for(project, text_columns) -> str | None:
    """English stop words unless every text column is known to be in another language."""
    languages = {
        project.text_languages[column].language
        for column in text_columns
        if column in project.text_languages
    }
    known = languages - {"", "xx"}
    return None if known and "English" not in known else "english"


def _clustering_input(project, representation_id):
    """The saved, verified representation that topic discovery may cluster."""
    representation = project.analyses.get(representation_id)
    if (
        representation is None
        or representation.analysis_type != "representation"
        or representation.stale
    ):
        raise WebServiceError("representation_required", "Choose a current saved representation.")
    if representation.result.provenance.get("verification_status") != "verified":
        raise WebServiceError(
            "representation_unverified",
            "Topic discovery requires an explicitly verified saved representation; provisional previews and prepared display fixtures are not clustering input.",
        )
    return representation


def _topic_settings(project, representation, request):
    """fit_topic_model settings from a request, with 'auto' stop words resolved."""
    settings = request.model_dump(
        exclude={"representation_id", "name", "expected_revision", "min_cluster_sizes", "seeds"}
    )
    if settings["vectorizer_stop_words"] == "auto":
        settings["vectorizer_stop_words"] = _stop_words_for(project, representation.result.inputs)
    return settings


class StructureMixin:
    """Topic discovery, topic figures, annotations, comparison and stability. Mixed into WebProjectService."""

    def run_structure(self, request: StructureRunRequest) -> AnalysisRunResponse:
        from nlpsych.structure import fit_structure

        project = self._ensure_revision(request.expected_revision)
        representation = _clustering_input(project, request.representation_id)
        settings = _topic_settings(project, representation, request)
        try:
            result = fit_structure(
                representation.result.results["texts"],
                representation.result.results["embeddings"],
                representation.result.results["metadata"],
                settings=settings,
                representation_id=request.representation_id,
                inputs=representation.result.inputs,
            )
            saved = project.save_analysis(result, request.name)
        except (
            ImportError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            raise WebServiceError(
                "structure_invalid", str(error), field_errors={"structure": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def search_structure(self, request: StructureSearchRequest) -> AnalysisRunResponse:
        from nlpsych.structure import search_solutions

        project = self._ensure_revision(request.expected_revision)
        representation = _clustering_input(project, request.representation_id)
        settings = _topic_settings(project, representation, request)
        try:
            result = search_solutions(
                representation.result.results["texts"],
                representation.result.results["embeddings"],
                representation.result.results["metadata"],
                settings=settings,
                min_cluster_sizes=request.min_cluster_sizes,
                seeds=request.seeds,
                representation_id=request.representation_id,
                inputs=representation.result.inputs,
            )
            saved = project.save_analysis(result, request.name)
        except (ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
            raise WebServiceError(
                "structure_invalid", str(error), field_errors={"structure": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def structure_runtime(self) -> StructureRuntimeResponse:
        from importlib import metadata

        from nlpsych.structure import topic_model as topic_modeling

        versions = {}
        for package in ("bertopic", "hdbscan", "umap-learn", "numba", "llvmlite"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        blockers = []
        for available, label, error in (
            (
                topic_modeling.HAS_BERTOPIC,
                "BERTopic",
                getattr(topic_modeling, "_BERTOPIC_IMPORT_ERROR", None),
            ),
            (
                topic_modeling.HAS_HDBSCAN,
                "HDBSCAN",
                getattr(topic_modeling, "_HDBSCAN_IMPORT_ERROR", None),
            ),
            (
                topic_modeling.HAS_TOPIC_UMAP,
                "UMAP/Numba",
                getattr(topic_modeling, "_UMAP_IMPORT_ERROR", None),
            ),
        ):
            if not available:
                blockers.append(f"{label} unavailable: {error}")
        return StructureRuntimeResponse(
            bertopic_available=topic_modeling.HAS_BERTOPIC,
            hdbscan_available=topic_modeling.HAS_HDBSCAN,
            umap_available=topic_modeling.HAS_TOPIC_UMAP,
            versions=versions,
            blockers=blockers,
        )

    def build_structure_figure(
        self, analysis_id: str, request: StructurePlotRequest
    ) -> AnalysisRunResponse:
        """Build an authentic BERTopic figure and retain it with the saved solution.

        The fitted model is deliberately absent after a safe archive roundtrip. In
        that case existing saved figures remain available and this method refuses
        to refit or reconstruct a substitute model.
        """
        from nlpsych.structure.diagnostics import document_projection
        from nlpsych.structure.topic_model import build_topic_plot

        project = self._ensure_revision(request.expected_revision)
        saved = project.analyses.get(analysis_id)
        if saved is None or saved.analysis_type != "structure" or saved.stale:
            raise WebServiceError(
                "structure_required",
                "Choose a current saved topic discovery result.",
                status_code=404,
            )
        result = saved.result
        model = result.results.get("model")
        if model is None:
            raise WebServiceError(
                "structure_runtime_unavailable",
                "This project retains the saved topic solution, but its live fitted BERTopic model was intentionally omitted from the safe archive. Existing figures remain available; rerun discovery only if you need a new model-dependent figure.",
            )
        available = {
            int(value)
            for value in result.tables.get("topics", pd.DataFrame()).get(
                "topic_id", pd.Series(dtype=int)
            )
        }
        topics = list(dict.fromkeys(int(value) for value in request.topics))
        missing = [value for value in topics if value not in available or value == -1]
        if missing:
            raise WebServiceError(
                "topic_missing",
                f"These non-noise topic IDs are unavailable: {missing}.",
                field_errors={"topics": "Choose topics from this saved solution."},
            )
        kwargs: dict[str, Any] = {}
        if topics:
            kwargs["topics"] = topics
        elif request.top_n_topics is not None:
            kwargs["top_n_topics"] = request.top_n_topics
        if request.plot_type == "barchart":
            kwargs["n_words"] = request.n_words
        if request.plot_type == "documents":
            kwargs.update(
                docs=result.results["texts"],
                reduced_embeddings=document_projection(result.results["embeddings"]),
            )
        try:
            figure = build_topic_plot(model, request.plot_type, **kwargs)
        except (
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            IndexError,
            np.linalg.LinAlgError,
        ) as error:
            raise WebServiceError(
                "structure_figure_unavailable",
                f"The fitted solution cannot produce this {request.plot_type.replace('_', ' ')} figure: {error}",
                field_errors={"plot_type": str(error)},
            ) from error
        scope = f"_topic_{topics[0]}" if len(topics) == 1 else "_selection" if topics else ""
        figure_name = f"{request.plot_type}{scope}"
        result.figures[figure_name] = figure
        project.revision += 1
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def annotate_topic(
        self, analysis_id: str, request: TopicAnnotationRequest
    ) -> AnalysisRunResponse:
        project = self._ensure_revision(request.expected_revision)
        saved = project.analyses.get(analysis_id)
        if saved is None or saved.analysis_type != "structure" or saved.stale:
            raise WebServiceError(
                "structure_required",
                "Choose a current saved topic discovery result.",
                status_code=404,
            )
        topic_ids = set(map(int, saved.result.tables["assignments"]["topic_id"].unique()))
        if request.topic_id not in topic_ids:
            raise WebServiceError(
                "topic_missing", "The selected raw topic ID is absent from this saved solution."
            )
        annotations = project.configurations.setdefault(
            "structure_topic_annotations", {}
        ).setdefault(analysis_id, {})
        if request.label.strip() or request.note.strip():
            annotations[str(request.topic_id)] = {
                "label": request.label.strip(),
                "note": request.note.strip(),
            }
        else:
            annotations.pop(str(request.topic_id), None)
        project.revision += 1
        with self._lock:
            self._dirty = True
        return self._analysis_response(saved.result, analysis_id=saved.id)

    def compare_structures(self, request: StructureComparisonRequest) -> AnalysisRunResponse:
        from nlpsych.structure import compare_structures

        project = self._ensure_revision(request.expected_revision)
        if request.reference_id == request.candidate_id:
            raise WebServiceError(
                "comparison_invalid", "Choose two distinct saved topic solutions."
            )
        reference, candidate = (
            project.analyses.get(request.reference_id),
            project.analyses.get(request.candidate_id),
        )
        if any(
            item is None or item.analysis_type != "structure" or item.stale
            for item in (reference, candidate)
        ):
            raise WebServiceError(
                "comparison_invalid",
                "Both topic solutions must be current saved discovery results.",
            )
        try:
            result = compare_structures(
                reference.result,
                candidate.result,
                reference_id=reference.id,
                candidate_id=candidate.id,
                minimum_jaccard=request.minimum_jaccard,
            )
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError("comparison_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def run_structure_stability(self, request: StructureStabilityRequest) -> AnalysisRunResponse:
        from nlpsych.structure import run_stability

        project = self._ensure_revision(request.expected_revision)
        reference = project.analyses.get(request.analysis_id)
        if reference is None or reference.analysis_type != "structure" or reference.stale:
            raise WebServiceError(
                "structure_required",
                "Choose a current saved topic discovery result.",
                status_code=404,
            )
        try:
            result = run_stability(
                reference.result,
                request.reruns,
                reference_id=reference.id,
                max_embedding_bytes=request.max_embedding_bytes,
            )
            saved = project.save_analysis(result, request.name)
        except (
            ImportError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            raise WebServiceError("stability_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def materialize_topics(
        self,
        analysis_id: str,
        request: TopicMaterializeRequest,
    ) -> AnalysisRunResponse:
        from nlpsych.structure import apply_topic_assignments

        project = self._ensure_revision(request.expected_revision)
        saved = project.analyses.get(analysis_id)
        if saved is None:
            raise WebServiceError(
                "structure_required", "Choose a saved topic discovery result.", status_code=404
            )
        try:
            outputs = apply_topic_assignments(
                project,
                saved,
                request.prefix,
                replace=request.replace,
                include_details=request.include_details,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError("topic_materialization_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(
            saved.result, analysis_id=saved.id, created_variables=outputs
        )
