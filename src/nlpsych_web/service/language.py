"""Text representations (embeddings), projections and comparisons."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import numpy as np
import plotly.io as pio

from nlpsych.project import ProjectState
from nlpsych.shared import json_safe

from ..adapters import (
    canonical_observation_id,
    projection_source_from_project,
)
from ..contracts import (
    AnalysisRunResponse,
    LanguageModelCatalogResponse,
    LanguageModelDownloadRequest,
    LanguageModelDownloadResponse,
    LanguageModelInfo,
    LanguagePreviewRequest,
    LanguagePreviewResponse,
    ProjectionRunRequest,
    ProjectResponse,
    RepresentationComparisonRequest,
    RepresentationRunRequest,
)
from ..figures import projection_hover_text
from .core import (
    WebServiceError,
)


def _provisional_matches(provisional, preview) -> bool:
    """Whether the preview's provisional encoding can stand in for this preview's encoding.

    The texts must match and so must the settings, model included: a provisional encoding made
    with one model must never be reused for another model's preview of the same texts.
    """
    from nlpsych.language import representation_settings
    from nlpsych.shared import configuration_hash

    return (
        provisional is not None
        and provisional.inputs == preview.inputs
        and provisional.provenance.get("input_hash") == preview.input_hash
        and provisional.provenance.get("settings_hash")
        == configuration_hash(representation_settings(preview, strategy="truncate", normalize=True))
    )


class LanguageMixin:
    """Text representations (embeddings), projections and comparisons. Mixed into WebProjectService."""

    def preview_language(self, request: LanguagePreviewRequest) -> LanguagePreviewResponse:
        from nlpsych.language import (
            find_cached_representation,
            fit_projection,
            generate_representation,
            load_representation_model,
            preview_tokens,
        )

        project = self._require_project()
        invalid = [name for name in request.text_fields if name not in project.text_columns]
        if invalid:
            raise WebServiceError(
                "text_fields_invalid", f"Select confirmed text fields only: {invalid}"
            )
        try:
            model, card = load_representation_model(
                request.model_id,
                request.revision,
                local_files_only=True,
            )
            preview = preview_tokens(
                project.dataset,
                request.text_fields,
                model,
                model_id=request.model_id,
                revision=request.revision,
                card=card,
            )
            cached = find_cached_representation(project, preview)
        except (
            ImportError,
            KeyError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            raise WebServiceError(
                "local_model_unavailable",
                f"The declared model could not be loaded from the local cache: {error}",
                field_errors={"model_id": str(error)},
            ) from error
        counts = preview.table["content_tokens"].to_numpy(dtype=float)
        mean_length = float(np.mean(counts)) if len(counts) else 0.0
        length_variability = {
            "minimum": int(np.min(counts)) if len(counts) else 0,
            "median": float(np.median(counts)) if len(counts) else 0.0,
            "p90": float(np.quantile(counts, 0.9)) if len(counts) else 0.0,
            "maximum": int(np.max(counts)) if len(counts) else 0,
            "coefficient_of_variation": float(np.std(counts) / mean_length) if mean_length else 0.0,
            "high_variability": bool(
                len(counts) >= 3
                and np.quantile(counts, 0.9) / max(1.0, np.quantile(counts, 0.1)) >= 4.0
            ),
        }
        long_context_suggestion = self._long_context_suggestion(project, request.model_id, preview)
        provisional_figure = None
        provisional_status = "blocked"
        provisional_message = "A provisional map was not attempted."
        provisional = None
        if not request.include_provisional_map:
            provisional_message = "No semantic map was requested for this representation preview."
        elif len(preview.texts) < 3:
            provisional_message = "At least three eligible texts are required for a semantic map."
        elif preview.exceeding_fraction >= 0.1:
            provisional_message = (
                f"{preview.exceeding_fraction:.1%} of eligible texts exceed the tokenizer limit. "
                "That is too much silent information loss for an automatic map; choose and inspect "
                "truncate or chunk/aggregate handling in Language."
            )
        else:
            try:
                reusable_provisional = self._provisional_representation
                provisional = (
                    cached.result
                    if cached
                    else (
                        reusable_provisional
                        if _provisional_matches(reusable_provisional, preview)
                        else generate_representation(
                            preview,
                            model,
                            strategy="truncate",
                            normalize=True,
                            acknowledge_truncation=True,
                            batch_size=16,
                        )
                    )
                )
                projected = fit_projection(
                    provisional.results["embeddings"],
                    method="pca",
                    dimensions=2,
                    seed=42,
                    n_neighbors=min(5, max(1, (len(preview.texts) - 1) // 2)),
                )
                import plotly.graph_objects as go

                metadata = provisional.results["metadata"].reset_index(drop=True)
                texts = provisional.results["texts"]
                scatter_type = go.Scattergl if len(texts) > 1500 else go.Scatter
                figure = go.Figure(
                    scatter_type(
                        x=projected.results["coordinates"][:, 0],
                        y=projected.results["coordinates"][:, 1],
                        mode="markers",
                        marker={
                            "size": 7 if len(texts) > 1000 else 9,
                            "opacity": 0.68 if len(texts) > 1000 else 0.82,
                            "color": "#6476e8",
                        },
                        customdata=[
                            [
                                canonical_observation_id(row["index"]),
                                str(row["source_column"]),
                                str(row["index"]),
                            ]
                            for _, row in metadata.iterrows()
                        ],
                        hovertext=[
                            projection_hover_text(metadata.iloc[i]["index"], text)
                            for i, text in enumerate(texts)
                        ],
                        hovertemplate="%{hovertext}<extra>Provisional PCA</extra>",
                        hoverlabel={"align": "left", "font": {"size": 12}},
                    )
                )
                figure.update_layout(
                    title={"text": f"Provisional PCA · {request.text_fields[0]}", "x": 0.02},
                    template="plotly_white",
                    clickmode="event+select",
                    dragmode="pan",
                    margin={"l": 42, "r": 18, "t": 58, "b": 42},
                    xaxis_title="PCA dimension 1",
                    yaxis_title="PCA dimension 2",
                    meta={"provisional": True, "saved": False, "presentation_only": False},
                )
                provisional_figure = json.loads(
                    pio.to_json(figure, validate=True, remove_uids=True)
                )
                provisional_status = "ready"
                provisional_message = (
                    f"Computed locally from all {len(texts):,} eligible texts using a temporary PCA view. "
                    + (
                        f"For this provisional view only, {preview.exceeding_fraction:.1%} of texts were explicitly truncated; "
                        "verify a long-text strategy before saving. "
                        if preview.exceeding_fraction > 0
                        else "The full eligible text was represented without truncation. "
                    )
                    + "The preview is not reusable until explicitly verified and saved."
                )
            except (
                ImportError,
                MemoryError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                np.linalg.LinAlgError,
            ) as error:
                provisional_message = f"The local tokenizer preview succeeded, but an automatic map could not be prepared: {error}"
                provisional = None
        with self._lock:
            self._representation_model = model
            self._representation_preview = preview
            self._representation_preview_revision = project.revision
            self._provisional_representation = provisional
        return LanguagePreviewResponse(
            project_id=self._project_id(),
            project_revision=project.revision,
            model=json_safe(preview.provenance),
            inputs=list(preview.inputs),
            documents=len(preview.texts),
            excluded_text_cells=preview.excluded_rows,
            maximum_length=preview.maximum_length,
            content_limit=preview.content_limit,
            exceeding_fraction=preview.exceeding_fraction,
            length_variability=length_variability,
            long_context_suggestion=long_context_suggestion,
            token_table=self._table_preview(preview.table),
            cached_representation_id=cached.id if cached else None,
            provisional_figure=provisional_figure,
            provisional_status=provisional_status,
            provisional_message=provisional_message,
            provisional_strategy="truncate" if provisional_status == "ready" else None,
        )

    def language_models(self) -> LanguageModelCatalogResponse:
        from ..language_models import (
            CURATED_LANGUAGE_MODELS,
            added_models,
            cached_model_ids,
            model_is_cached,
        )

        cached_ids = cached_model_ids()
        return LanguageModelCatalogResponse(
            models=[
                *[
                    {
                        **{
                            key: value for key, value in item.items() if key != "accessibility_rank"
                        },
                        "installed": model_is_cached(str(item["id"]), cached_ids),
                    }
                    for item in CURATED_LANGUAGE_MODELS
                ],
                # Sentence-transformers models already on this computer, e.g. added by link.
                *added_models(),
            ]
        )

    def lookup_language_model(self, reference: str) -> LanguageModelInfo:
        """Public details of a Hugging Face model, before the user chooses to download it."""
        from ..language_models import lookup_model

        try:
            return LanguageModelInfo(**lookup_model(reference))
        except ValueError as error:
            raise WebServiceError("model_reference_invalid", str(error)) from error
        except Exception as error:  # noqa: BLE001 - network and Hub errors are reported plainly
            raise WebServiceError(
                "model_lookup_failed",
                f"Hugging Face could not be reached or has no such model: {error}",
                retryable=True,
            ) from error

    @staticmethod
    def _long_context_suggestion(
        project: ProjectState, model_id: str, preview
    ) -> dict[str, Any] | None:
        """Choose a compatible accessible alternative and optionally check its cached tokenizer."""
        if preview.exceeding_fraction <= 0:
            return None
        from ..language_models import CURATED_LANGUAGE_MODELS, cached_model_ids, model_is_cached

        selected = next((item for item in CURATED_LANGUAGE_MODELS if item["id"] == model_id), None)
        if selected is None:
            return None
        assignments = [project.text_languages.get(name) for name in preview.inputs]
        confirmed = [
            item.language.strip().lower()
            for item in assignments
            if item is not None and item.confirmed
        ]
        english = bool(confirmed) and all(
            value in {"en", "eng", "english"} or value.startswith("english") for value in confirmed
        )
        require_multilingual = bool(confirmed) and not english
        candidates = [
            item
            for item in CURATED_LANGUAGE_MODELS
            if item["available"]
            and item["id"] != model_id
            and int(item["context_limit"]) > int(preview.maximum_length)
            and (not require_multilingual or item["group"] == "Multilingual models")
        ]
        if not candidates:
            return None
        preferred_group = (
            "English models"
            if english or (not confirmed and selected["group"] == "English models")
            else "Multilingual models"
        )
        candidates.sort(
            key=lambda item: (
                item["group"] != preferred_group,
                int(item["accessibility_rank"]),
                int(item["approx_download_mb"]),
                -int(item["context_limit"]),
            )
        )
        candidate = candidates[0]
        cached_ids = cached_model_ids()
        installed = model_is_cached(str(candidate["id"]), cached_ids)
        fit_fraction = None
        fit_basis = "registry_context_only"
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                candidate["id"], local_files_only=True, trust_remote_code=False
            )
            prefix = str(candidate["input_prefix"])
            prefix_tokens = (
                len(tokenizer(prefix, add_special_tokens=False, truncation=False)["input_ids"])
                if prefix
                else 0
            )
            special = int(tokenizer.num_special_tokens_to_add(pair=False))
            limit = int(candidate["context_limit"]) - prefix_tokens - special
            lengths = [
                len(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
                for text in preview.texts
            ]
            fit_fraction = float(np.mean(np.asarray(lengths) <= limit)) if lengths else 0.0
            fit_basis = "cached_tokenizer"
        except (ImportError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError):
            pass
        return {
            "model_id": candidate["id"],
            "label": candidate["label"],
            "context_limit": candidate["context_limit"],
            "approx_download_mb": candidate["approx_download_mb"],
            "languages": candidate["languages"],
            "installed": installed,
            "fit_fraction": fit_fraction,
            "fit_basis": fit_basis,
        }

    def representation_neighbours(self, representation_id: str, row_id: str) -> list[dict]:
        """The responses most similar to one response, from the saved embeddings."""
        from .language_story import neighbours_for

        project = self._require_project()
        saved = project.analyses.get(representation_id)
        if saved is None or saved.analysis_type != "representation":
            raise WebServiceError(
                "representation_required", "Choose a saved representation.", status_code=404
            )
        try:
            return neighbours_for(saved.result, row_id)
        except KeyError as error:
            raise WebServiceError(
                "row_not_found", "That response is not in this representation.", status_code=404
            ) from error

    def download_language_model(
        self, request: LanguageModelDownloadRequest
    ) -> LanguageModelDownloadResponse:
        from nlpsych.language import load_representation_model

        from ..language_models import curated_model

        specification = curated_model(request.model_id)
        if specification is not None and not specification["available"]:
            raise WebServiceError(
                "model_not_curated",
                specification["deferred_reason"],
                field_errors={"model_id": "Choose another model."},
            )
        if specification is None:
            # A model added by link: only sentence-transformers models, never remote code.
            info = self.lookup_language_model(request.model_id)
            if not info.available:
                raise WebServiceError(
                    "model_not_supported",
                    info.deferred_reason,
                    field_errors={"model_id": info.deferred_reason},
                )
        try:
            model, _ = load_representation_model(request.model_id, local_files_only=False)
            del model
        except (ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError) as error:
            raise WebServiceError(
                "model_download_failed",
                f"The model could not be downloaded and verified: {error}",
                field_errors={"model_id": str(error)},
                retryable=True,
            ) from error
        return LanguageModelDownloadResponse(model_id=request.model_id)

    def run_representation(self, request: RepresentationRunRequest) -> AnalysisRunResponse:
        from nlpsych.language import find_cached_representation, generate_representation

        project = self._ensure_revision(request.expected_revision)
        preview = self._representation_preview
        model = self._representation_model
        if (
            preview is None
            or model is None
            or self._representation_preview_revision != project.revision
        ):
            raise WebServiceError(
                "token_preview_required",
                "Load the local model and preview tokens again before encoding.",
                status_code=409,
            )
        try:
            cached = find_cached_representation(
                project, preview, strategy=request.strategy, normalize=request.normalize
            )
            if cached is not None:
                return self._analysis_response(cached.result, analysis_id=cached.id)
            provisional = self._provisional_representation
            if (
                request.strategy == "truncate"
                and request.normalize
                and _provisional_matches(provisional, preview)
            ):
                result = deepcopy(provisional)
                result.provenance["adopted_from_provisional_preview"] = True
            else:
                result = generate_representation(
                    preview,
                    model,
                    strategy=request.strategy,
                    normalize=request.normalize,
                    acknowledge_truncation=request.acknowledge_truncation,
                    batch_size=request.batch_size,
                )
            result.provenance["verification_status"] = "verified"
            saved = project.save_analysis(result, request.name)
        except (MemoryError, OSError) as error:
            raise WebServiceError(
                "representation_resource_error",
                f"Representation generation exhausted a local resource: {error}",
                status_code=507,
            ) from error
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            raise WebServiceError(
                "representation_invalid", str(error), field_errors={"representation": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
            self._representation_preview_revision = project.revision
        return self._analysis_response(result, analysis_id=saved.id)

    def run_projection(self, request: ProjectionRunRequest) -> AnalysisRunResponse:
        from nlpsych.language import fit_projection

        project = self._ensure_revision(request.expected_revision)
        saved_representation = project.analyses.get(request.representation_id)
        if (
            saved_representation is None
            or saved_representation.analysis_type != "representation"
            or saved_representation.stale
        ):
            raise WebServiceError(
                "representation_required", "Choose a current saved representation."
            )
        try:
            result = fit_projection(
                saved_representation.result.results["embeddings"],
                method=request.method,
                dimensions=request.dimensions,
                seed=request.seed,
                parameters=request.parameters,
                n_neighbors=request.n_neighbors,
                diagnostic_metric=request.diagnostic_metric,
            )
            result.inputs = saved_representation.result.inputs
            result.provenance.update(
                {
                    "source_representation_id": request.representation_id,
                    "analysis_dependencies": [request.representation_id],
                }
            )
            saved = project.save_analysis(result, request.name)
            if request.dimensions == 2:
                self._source = projection_source_from_project(project, saved.id)
        except (
            ImportError,
            KeyError,
            RuntimeError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ) as error:
            raise WebServiceError(
                "projection_invalid", str(error), field_errors={"projection": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def select_projection(self, projection_id: str) -> ProjectResponse:
        """Select an existing 2D projection for the interactive workspace.

        This is presentation state only: it does not revise the project or create
        another scientific result.
        """
        project = self._require_project()
        saved = project.analyses.get(projection_id)
        if (
            saved is None
            or saved.analysis_type != "projection"
            or saved.stale
            or projection_id in self._archived_analysis_ids(project)
        ):
            raise WebServiceError(
                "projection_required", "Choose a current saved 2D projection.", status_code=404
            )
        try:
            source = projection_source_from_project(project, projection_id)
        except (KeyError, ValueError, TypeError) as error:
            raise WebServiceError(
                "projection_invalid", str(error), field_errors={"projection": str(error)}
            ) from error
        with self._lock:
            self._source = source
        return self.project()

    def run_representation_comparison(
        self, request: RepresentationComparisonRequest
    ) -> AnalysisRunResponse:
        import plotly.graph_objects as go

        from nlpsych.language import compare_representations

        project = self._ensure_revision(request.expected_revision)
        if len(set(request.representation_ids)) != len(request.representation_ids):
            raise WebServiceError("comparison_invalid", "Choose distinct saved representations.")
        saved_inputs = []
        for identifier in request.representation_ids:
            saved = project.analyses.get(identifier)
            if saved is None or saved.analysis_type != "representation" or saved.stale:
                raise WebServiceError(
                    "representation_required", f"Representation {identifier} is missing or stale."
                )
            saved_inputs.append(saved)
        try:
            names = {f"{saved.name} [{saved.id[:8]}]": saved.result for saved in saved_inputs}
            result = compare_representations(
                names,
                n_neighbors=request.n_neighbors,
                max_samples=request.max_samples,
                seed=request.seed,
            )
            result.provenance.update(
                {
                    "analysis_dependencies": list(request.representation_ids),
                    "source_representation_ids": list(request.representation_ids),
                }
            )
            for label, aligned in result.results.get("aligned_projections", {}).items():
                figure = go.Figure()
                for key, symbol in (("a", "circle"), ("b", "x")):
                    coordinates = np.asarray(aligned[key], dtype=float)
                    figure.add_trace(
                        go.Scatter(
                            x=coordinates[:, 0],
                            y=coordinates[:, 1],
                            mode="markers",
                            name=str(aligned[f"name_{key}"]),
                            marker={"symbol": symbol, "size": 8, "opacity": 0.72},
                        )
                    )
                figure.update_layout(
                    title={"text": f"Procrustes-aligned 2D aid · {label}", "x": 0.02},
                    template="plotly_white",
                    margin={"l": 42, "r": 18, "t": 58, "b": 42},
                    xaxis_title="Aligned dimension 1",
                    yaxis_title="Aligned dimension 2",
                )
                result.figures["aligned_projection"] = figure
                break
            saved_result = project.save_analysis(result, request.name)
        except (KeyError, RuntimeError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "comparison_invalid", str(error), field_errors={"representations": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved_result.id)
