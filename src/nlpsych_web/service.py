"""Thread-safe local application service over real NLPsych project objects."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import RLock
from typing import Any
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd
import plotly.io as pio

from nlpsych.project import ProjectState
from nlpsych.project_io import build_project_archive, load_project_archive
from nlpsych.shared import AnalysisResult, Diagnostic, configuration_hash, json_safe

from .adapters import (
    ProjectionSource,
    canonical_observation_id,
    objects_from_project,
    projection_source_from_project,
    safe_summary,
)
from .contracts import (
    AnalysisRunResponse,
    DatasetReviewResponse,
    FactorRunRequest,
    FigureProvenance,
    FigureResponse,
    FigureSpec,
    LanguageModelCatalogResponse,
    LanguageModelDownloadRequest,
    LanguageModelDownloadResponse,
    LanguagePreviewRequest,
    LanguagePreviewResponse,
    ModelingRunRequest,
    MultipanelFigureRequest,
    ObjectArchiveRequest,
    ObjectDeleteRequest,
    ObjectDetailResponse,
    ObjectImpactReference,
    ObjectImpactResponse,
    ObjectMetric,
    ObjectRenameRequest,
    ObjectViewPayload,
    ObjectViewSection,
    Observation,
    ObservationsResponse,
    PortableWorkspaceState,
    ProjectionRunRequest,
    ProjectObject,
    ProjectResponse,
    QuickPlotRequest,
    QuickPlotResponse,
    QuickPlotSaveRequest,
    ReliabilityRunRequest,
    ReportCreateRequest,
    ReportResponse,
    ReportRevisionRequest,
    RepresentationComparisonRequest,
    RepresentationRunRequest,
    ReproductionResponse,
    SavedFigureAppearance,
    SavedFigurePreviewRequest,
    SavedFigureResponse,
    SavedFigureRevisionRequest,
    ScaleApplyRequest,
    StructureComparisonRequest,
    StructurePlotRequest,
    StructureRunRequest,
    StructureRuntimeResponse,
    StructureStabilityRequest,
    TextField,
    TopicAnnotationRequest,
    TopicMaterializeRequest,
)
from .demo import FIGURE_ID, PROJECTION_ID, add_prepared_report, build_demo_project
from .figures import build_projection_figure, projection_hover_text

MAX_DATASET_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024


class WebServiceError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        field_errors: dict[str, str] | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.field_errors = field_errors or {}
        self.retryable = retryable


def _safe_filename(value: str, fallback: str) -> str:
    name = Path(value or fallback).name
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    clean = re.sub(r"-{2,}", "-", clean)
    return clean or fallback


def _read_dataset(data: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(data))
    if suffix not in {".csv", ".tsv"}:
        raise WebServiceError(
            "unsupported_dataset_type",
            "Choose one CSV, TSV, or XLSX file.",
            field_errors={"filename": f"Unsupported extension {suffix or '(none)'}."},
        )
    return pd.read_csv(BytesIO(data), sep="\t" if suffix == ".tsv" else ",")


class WebProjectService:
    """One active, local-only project with atomic replacement semantics."""

    def __init__(
        self,
        source: ProjectionSource | None = None,
        *,
        project: ProjectState | None = None,
        synthetic: bool = False,
        dirty: bool = False,
    ) -> None:
        self._lock = RLock()
        self._project = project
        self._source = source
        self._synthetic = synthetic
        self._dirty = dirty
        self._representation_model = None
        self._representation_preview = None
        self._representation_preview_revision: int | None = None
        self._provisional_representation = None

    @classmethod
    def prepared_demo(cls) -> "WebProjectService":
        project = build_demo_project()
        source = projection_source_from_project(project, PROJECTION_ID)
        service = cls(source, project=project, synthetic=True, dirty=False)
        items = ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"]
        service.apply_scale(
            ScaleApplyRequest(
                name="synthetic_anxiety",
                items=items,
                minimum=1,
                maximum=5,
                reverse_items=["anxiety_3r"],
                scoring="mean",
                max_missing_fraction=0.25,
                expected_revision=project.revision,
            )
        )
        service.run_reliability(
            ReliabilityRunRequest(
                name="Synthetic anxiety internal consistency",
                items=items,
                scale_name="synthetic_anxiety",
                omega=False,
                expected_revision=project.revision,
            )
        )
        service.run_factor(
            FactorRunRequest(
                name="Synthetic anxiety factor assessment",
                items=items,
                operation="assessment",
                parallel_iterations=20,
                seed=73,
                apply_scores=False,
                expected_revision=project.revision,
            )
        )
        service.run_factor(
            FactorRunRequest(
                name="Synthetic anxiety one-factor EFA",
                items=items,
                operation="fit",
                n_factors=1,
                rotation="none",
                parallel_iterations=20,
                seed=73,
                apply_scores=False,
                expected_revision=project.revision,
            )
        )
        service.run_modeling_experiment(
            ModelingRunRequest(
                name="Synthetic three-outcome prediction",
                submission_id="m2a-demo-20261026",
                outcomes=["GAD_Total", "reflection_score", "ambiguity_score"],
                predictor_sets=[
                    {"name": "Prepared covariates", "variables": ["occasion", "synthetic_anxiety"]}
                ],
                task="regression",
                estimator="linear",
                validation_scheme="kfold",
                folds=3,
                repeats=1,
                inner_folds=2,
                tune=False,
                scale=True,
                seed=26,
                expected_revision=project.revision,
            )
        )
        for saved in project.analyses.values():
            saved.result.provenance.setdefault("synthetic", True)
            saved.result.provenance.setdefault(
                "demo_note", "Computed by NLPsych from deterministic synthetic inputs."
            )
        add_prepared_report(project)
        service._dirty = False
        return service

    @property
    def has_project(self) -> bool:
        return self._project is not None and self._project.dataset is not None

    @property
    def active_project(self) -> ProjectState | None:
        return self._project

    def _require_project(self) -> ProjectState:
        if not self.has_project:
            raise WebServiceError(
                "project_required", "Create or open a project first.", status_code=404
            )
        assert self._project is not None
        return self._project

    def _project_id(self) -> str:
        project = self._require_project()
        return "project:" + project.data_hash[:20]

    def _check_switch(self, *, force: bool) -> None:
        if self.has_project and self._dirty and not force:
            raise WebServiceError(
                "unsaved_project",
                "The active project has changes that have not been exported. Export it or confirm replacement.",
                status_code=409,
                retryable=True,
            )

    def _replace(self, project: ProjectState, *, synthetic: bool, dirty: bool) -> ProjectResponse:
        # Parsing and archive validation happen before this atomic assignment.
        source: ProjectionSource | None = None
        for identifier, saved in project.analyses.items():
            if (
                saved.analysis_type != "projection"
                or saved.stale
                or identifier in self._archived_analysis_ids(project)
            ):
                continue
            try:
                source = projection_source_from_project(project, identifier)
                break
            except (KeyError, ValueError, TypeError):
                continue
        with self._lock:
            self._project = project
            self._source = source
            self._synthetic = synthetic
            self._dirty = dirty
            self._representation_model = None
            self._representation_preview = None
            self._representation_preview_revision = None
            self._provisional_representation = None
            return self.project()

    @staticmethod
    def _archived_analysis_ids(project: ProjectState) -> set[str]:
        raw = project.configurations.get("object_management_v1", {})
        values = raw.get("archived_analysis_ids", []) if isinstance(raw, dict) else []
        return (
            {str(identifier) for identifier in values if str(identifier) in project.analyses}
            if isinstance(values, list)
            else set()
        )

    def _set_archived_analysis_ids(self, project: ProjectState, identifiers: set[str]) -> None:
        project.configurations["object_management_v1"] = {
            "version": 1,
            "archived_analysis_ids": sorted(
                identifier for identifier in identifiers if identifier in project.analyses
            ),
        }

    def _refresh_projection_source(self) -> None:
        project = self._require_project()
        self._source = None
        archived = self._archived_analysis_ids(project)
        for identifier, saved in project.analyses.items():
            if saved.analysis_type != "projection" or saved.stale or identifier in archived:
                continue
            try:
                self._source = projection_source_from_project(project, identifier)
                break
            except (KeyError, ValueError, TypeError):
                continue

    def create_from_dataset(
        self, data: bytes, filename: str, *, force: bool = False
    ) -> ProjectResponse:
        self._check_switch(force=force)
        if not data:
            raise WebServiceError("empty_upload", "The selected dataset is empty.")
        if len(data) > MAX_DATASET_BYTES:
            raise WebServiceError(
                "dataset_too_large",
                "The dataset exceeds the 64 MiB local import limit.",
                status_code=413,
            )
        safe_name = _safe_filename(filename, "dataset.csv")
        try:
            frame = _read_dataset(data, safe_name)
            project = ProjectState(
                Path(safe_name).stem.replace("_", " ").strip() or "Untitled project"
            )
            project.load_dataset(frame, safe_name)
        except WebServiceError:
            raise
        except (ValueError, TypeError, OSError, ImportError, UnicodeError) as error:
            raise WebServiceError(
                "dataset_invalid",
                f"The dataset could not be loaded: {error}",
                field_errors={"file": str(error)},
            ) from error
        return self._replace(project, synthetic=False, dirty=True)

    def open_archive(self, data: bytes, *, force: bool = False) -> ProjectResponse:
        self._check_switch(force=force)
        if not data:
            raise WebServiceError("empty_upload", "The selected project archive is empty.")
        if len(data) > MAX_ARCHIVE_BYTES:
            raise WebServiceError(
                "archive_too_large",
                "The project archive exceeds the 256 MiB upload limit.",
                status_code=413,
            )
        try:
            project = load_project_archive(data)
        except (ValueError, TypeError, OSError) as error:
            raise WebServiceError(
                "archive_invalid", f"The project could not be opened: {error}"
            ) from error
        synthetic = any(
            bool(saved.result.provenance.get("synthetic")) for saved in project.analyses.values()
        )
        return self._replace(project, synthetic=synthetic, dirty=False)

    def load_example(self, *, force: bool = False) -> ProjectResponse:
        self._check_switch(force=force)
        prepared = type(self).prepared_demo()._require_project()
        return self._replace(prepared, synthetic=True, dirty=True)

    def export_archive(self, workspace: PortableWorkspaceState | None = None) -> tuple[str, bytes]:
        project = self._require_project()
        if workspace is not None:
            project.configurations["react_workspace_v1"] = self._sanitize_workspace(
                workspace
            ).model_dump(mode="json")
        payload = build_project_archive(project)
        stem = _safe_filename(project.name.lower().replace(" ", "-"), "nlpsych-project")
        with self._lock:
            self._dirty = False
        return f"{stem}.nlpsych", payload

    def _sanitize_workspace(
        self, value: PortableWorkspaceState | dict[str, Any]
    ) -> PortableWorkspaceState:
        """Validate portable UI metadata and discard references absent from this project."""
        workspace = (
            value
            if isinstance(value, PortableWorkspaceState)
            else PortableWorkspaceState.model_validate(value)
        )
        project = self._require_project()
        indexed = {item.id: item for item in self._objects()}
        analysis_ids = set(project.analyses)
        available_ids = {
            identifier for identifier, item in indexed.items() if item.status != "archived"
        }
        available_analysis_ids = analysis_ids - self._archived_analysis_ids(project)

        def location_id(location) -> str:
            if location.kind == "activity":
                return f"activity:{location.activity_id}"
            if location.kind in {"catalog", "variables"}:
                return location.kind
            return f"{location.kind}:{location.object_id or 'new'}"

        for composition in workspace.area_stacks.stacks.values():
            retained = []
            seen_ids: set[str] = set()
            for panel in composition.panels:
                location = panel.location
                valid = location.kind in {"catalog", "variables", "activity"}
                if location.kind in {"explore", "savedObject", "figure"}:
                    valid = bool(location.object_id and location.object_id in available_ids)
                if location.kind == "report":
                    valid = location.object_id is None or location.object_id in available_ids
                if not valid:
                    continue
                panel.id = location_id(location)
                if panel.id in seen_ids:
                    continue
                seen_ids.add(panel.id)
                retained.append(panel)
            composition.panels = retained
            valid_ids = {panel.id for panel in retained}
            if composition.active_panel_id not in valid_ids:
                composition.active_panel_id = retained[0].id if retained else None

        frame_names = set(project.frame.columns)
        text_names = set(project.text_columns)
        drafts = workspace.drafts
        for draft in (drafts.measures, drafts.language, drafts.structure, drafts.modeling):
            if draft and draft.saved_result_id not in available_analysis_ids:
                draft.saved_result_id = None
        if drafts.measures:
            values = drafts.measures.values
            values.selected = [name for name in values.selected if name in frame_names]
            values.reverse = [name for name in values.reverse if name in values.selected]
            values.itemRanges = {
                name: limits
                for name, limits in values.itemRanges.items()
                if name in values.selected
            }
            values.subscales = [
                item.model_copy(
                    update={"items": [name for name in item.items if name in values.selected]}
                )
                for item in values.subscales
            ]
        if drafts.language:
            drafts.language.values.fields = [
                name for name in drafts.language.values.fields if name in text_names
            ]
        if drafts.structure:
            values = drafts.structure.values
            for field in ("representationId", "referenceId", "candidateId"):
                if getattr(values, field) not in available_analysis_ids:
                    setattr(values, field, "")
        if drafts.modeling:
            values = drafts.modeling.values
            values.outcomes = [name for name in values.outcomes if name in frame_names]
            values.predictors = [name for name in values.predictors if name in frame_names]
            values.groupColumn = values.groupColumn if values.groupColumn in frame_names else ""
            values.representationId = (
                values.representationId if values.representationId in available_analysis_ids else ""
            )

        if workspace.explorer.active_object not in available_ids:
            workspace.explorer.active_object = "dataset:source"
        if workspace.explorer.text_field not in text_names:
            workspace.explorer.text_field = next(iter(project.text_columns), "")
        if workspace.explorer.sort_by not in frame_names:
            workspace.explorer.sort_by = ""
        for prefix in ("group", "time", "eligibility"):
            column_name = f"{prefix}_column"
            value_name = f"{prefix}_value"
            if getattr(workspace.explorer, column_name) not in frame_names:
                setattr(workspace.explorer, column_name, "")
                setattr(workspace.explorer, value_name, "")

        for key, draft in list(workspace.editors.reports.items()):
            draft.selected = [
                identifier for identifier in draft.selected if identifier in available_analysis_ids
            ]
            draft.blocks = [
                block for block in draft.blocks if block.source_id in available_analysis_ids
            ]
            if draft.report_id not in available_analysis_ids:
                draft.report_id = None
            if (
                not draft.selected
                and not draft.blocks
                and not draft.note
                and draft.name == "Research report"
            ):
                workspace.editors.reports.pop(key, None)
        figure_ids = {
            identifier
            for identifier, item in indexed.items()
            if item.kind == "figure" and item.status != "archived"
        }
        for key, draft in list(workspace.editors.figures.items()):
            if draft.selected_id not in figure_ids:
                workspace.editors.figures.pop(key, None)
                continue
            draft.panels = [
                panel
                for panel in draft.panels
                if panel.analysis_id in available_analysis_ids
                and panel.figure_name in project.analyses[panel.analysis_id].result.figures
            ]
        return workspace

    def portable_workspace(self) -> PortableWorkspaceState | None:
        raw = self._require_project().configurations.get("react_workspace_v1")
        if not raw:
            return None
        try:
            return self._sanitize_workspace(raw)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _contains_reference(value: Any, identifier: str) -> bool:
        if isinstance(value, dict):
            return any(
                WebProjectService._contains_reference(item, identifier) for item in value.values()
            )
        if isinstance(value, (list, tuple, set)):
            return any(WebProjectService._contains_reference(item, identifier) for item in value)
        return value == identifier

    def _persist_sanitized_workspace(self) -> None:
        project = self._require_project()
        if "react_workspace_v1" not in project.configurations:
            return
        workspace = self.portable_workspace()
        if workspace is None:
            project.configurations.pop("react_workspace_v1", None)
        else:
            project.configurations["react_workspace_v1"] = workspace.model_dump(mode="json")

    def object_impact(self, object_id: str) -> ObjectImpactResponse:
        """Inspect authoritative project references before any object mutation."""
        project = self._require_project()
        indexed = {item.id: item for item in self._objects()}
        item = indexed.get(object_id)
        if item is None:
            raise WebServiceError(
                "object_not_found", "That project object does not exist.", status_code=404
            )
        archived = object_id in self._archived_analysis_ids(project)
        dependents: list[ObjectImpactReference] = []
        affected: list[ObjectImpactReference] = []
        seen: set[tuple[str, str]] = set()

        def reference(
            identifier: str, name: str, kind: str, relationship: str, *, blocking: bool = True
        ) -> None:
            key = (identifier, relationship)
            if key in seen:
                return
            seen.add(key)
            target = dependents if blocking else affected
            target.append(
                ObjectImpactReference(
                    id=identifier,
                    name=name,
                    kind=kind,
                    relationship=relationship,
                    blocking=blocking,
                )
            )

        delete_operation = "unsupported"
        can_archive = object_id in project.analyses
        can_rename = object_id in project.analyses
        if object_id in project.analyses:
            delete_operation = "delete_result"
            saved = project.analyses[object_id]
            for figure_name in saved.result.figures:
                figure_id = f"figure:{object_id}:{quote(str(figure_name), safe='')}"
                reference(
                    figure_id,
                    str(figure_name),
                    "figure",
                    "embedded figure removed with its owning result",
                    blocking=False,
                )
            if self._source is not None and self._source.source_projection_id == object_id:
                reference(
                    FIGURE_ID,
                    "Active projection map",
                    "figure",
                    "active view removed with its owning projection",
                    blocking=False,
                )
            for identifier, candidate in project.analyses.items():
                if identifier == object_id:
                    continue
                provenance = candidate.result.provenance
                settings = candidate.result.settings
                relationship = None
                dependencies = provenance.get("analysis_dependencies", [])
                if object_id in dependencies:
                    relationship = (
                        "pinned report source"
                        if candidate.analysis_type == "report"
                        else "saved figure source"
                        if candidate.analysis_type in {"figure", "multipanel"}
                        else "analysis dependency"
                    )
                elif provenance.get("experiment_id") == object_id:
                    relationship = "outcome in this modeling experiment"
                elif (
                    object_id
                    in (candidate.result.results.get("outcome_analysis_ids", {}) or {}).values()
                ):
                    relationship = "outcome referenced by modeling experiment"
                elif settings.get("parent_report_id") == object_id:
                    relationship = "parent report revision"
                elif provenance.get("parent_figure_id") == object_id:
                    relationship = "parent figure revision"
                elif provenance.get("figure_revision_root_id") == object_id:
                    relationship = "figure revision lineage root"
                elif object_id in settings.get("selected_analysis_ids", []):
                    relationship = "selected report source"
                elif any(
                    block.get("source_id") == object_id
                    for block in settings.get("blocks", [])
                    if isinstance(block, dict)
                ):
                    relationship = "pinned report block"
                elif any(
                    source.get("analysis_id") == object_id
                    for source in settings.get("figure_spec", {}).get("sources", [])
                    if isinstance(source, dict)
                ):
                    relationship = "saved figure specification source"
                if relationship:
                    other = indexed.get(identifier)
                    reference(
                        identifier,
                        candidate.name,
                        other.kind if other else candidate.analysis_type,
                        relationship,
                    )
            # Renaming a pinned report source changes the historical fingerprint.
            if any(
                ref.relationship
                in {"pinned report source", "selected report source", "pinned report block"}
                for ref in dependents
            ):
                can_rename = False
        elif object_id.startswith("derived:"):
            name = unquote(object_id.split(":", 1)[1])
            if name not in project.derived_variables:
                raise WebServiceError(
                    "object_not_found", "That derived variable does not exist.", status_code=404
                )
            delete_operation = "remove_derived_variable"
            for dependent_name, variable in project.derived_variables.items():
                if dependent_name != name and name in variable.inputs:
                    reference(
                        f"derived:{quote(dependent_name, safe='')}",
                        dependent_name,
                        "derived_variable",
                        "derived-variable input",
                    )
            for identifier, candidate in project.analyses.items():
                if name in candidate.result.inputs:
                    other = indexed.get(identifier)
                    reference(
                        identifier,
                        candidate.name,
                        other.kind if other else candidate.analysis_type,
                        "saved analysis input",
                    )
            for scale_name, spec in project.scale_specs.items():
                if self._contains_reference(spec, name):
                    reference(
                        f"scale:{quote(scale_name, safe='')}",
                        scale_name,
                        "scale_spec",
                        "saved scale specification",
                    )
            for block_name, spec in project.predictor_blocks.items():
                if self._contains_reference(spec, name):
                    reference(
                        f"predictor-block:{block_name}",
                        block_name,
                        "predictor_block",
                        "saved predictor block",
                    )

        blockers: list[str] = []
        if delete_operation == "unsupported":
            blockers.append(
                "This object type has no validated destructive operation. Manage its owning result or use its dedicated workflow."
            )
        if dependents:
            blockers.append(
                f"{len(dependents)} authoritative project reference{'s' if len(dependents) != 1 else ''} must be resolved first; NLPsych will not cascade or stale them silently."
            )
        if object_id in project.analyses and not can_rename:
            blockers.append(
                "Rename is disabled because a report pins this result's current fingerprint."
            )
        can_delete = delete_operation != "unsupported" and not dependents
        return ObjectImpactResponse(
            object=item,
            archived=archived,
            can_archive=can_archive,
            can_rename=can_rename,
            can_delete=can_delete,
            delete_operation=delete_operation,
            blockers=blockers,
            dependents=dependents,
            affected=affected,
            integrity_note=(
                "Impact is derived from ProjectState analysis provenance, saved report/figure pins, experiment links, "
                "derived-variable inputs and saved scientific configurations—not the Project Library hierarchy."
            ),
        )

    def set_object_archived(self, request: ObjectArchiveRequest) -> ProjectResponse:
        project = self._ensure_revision(request.expected_revision)
        if request.object_id not in project.analyses:
            raise WebServiceError(
                "object_archive_unsupported",
                "Only saved scientific results can be archived. Embedded figures and variables use their owning workflows.",
                status_code=409,
            )
        archived = self._archived_analysis_ids(project)
        if request.archived:
            archived.add(request.object_id)
        else:
            archived.discard(request.object_id)
        self._set_archived_analysis_ids(project, archived)
        project.revision += 1
        self._refresh_projection_source()
        self._persist_sanitized_workspace()
        with self._lock:
            self._dirty = True
        return self.project()

    def rename_object(self, request: ObjectRenameRequest) -> ProjectResponse:
        project = self._ensure_revision(request.expected_revision)
        impact = self.object_impact(request.object_id)
        if not impact.can_rename or request.object_id not in project.analyses:
            raise WebServiceError(
                "object_rename_unsupported",
                impact.blockers[-1] if impact.blockers else "This object cannot be renamed safely.",
                status_code=409,
            )
        try:
            project.rename_analysis(request.object_id, request.name)
        except (KeyError, ValueError) as error:
            raise WebServiceError(
                "object_rename_invalid", str(error), field_errors={"name": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self.project()

    def delete_object(self, request: ObjectDeleteRequest) -> ProjectResponse:
        project = self._ensure_revision(request.expected_revision)
        if request.confirmation != request.object_id:
            raise WebServiceError(
                "object_delete_confirmation",
                "Deletion requires confirmation of the exact object identity.",
                status_code=409,
            )
        impact = self.object_impact(
            request.object_id
        )  # Revalidate authoritative dependencies at execution time.
        if not impact.can_delete:
            raise WebServiceError(
                "object_delete_blocked",
                " ".join(impact.blockers) or "Deletion safety could not be established.",
                status_code=409,
            )
        if impact.delete_operation == "delete_result":
            project.delete_analysis(request.object_id)
            archived = self._archived_analysis_ids(project)
            archived.discard(request.object_id)
            self._set_archived_analysis_ids(project, archived)
            self._refresh_projection_source()
        elif impact.delete_operation == "remove_derived_variable":
            name = unquote(request.object_id.split(":", 1)[1])
            project.remove_derived(name)
            removed = set(project.configurations.get("data.linguistic_removed", []))
            removed.add(name)
            project.configurations["data.linguistic_removed"] = sorted(removed)
        else:  # Defensive: the impact contract must never authorize an unknown operation.
            raise WebServiceError(
                "object_delete_unsupported",
                "Deletion safety could not be established.",
                status_code=409,
            )
        self._persist_sanitized_workspace()
        with self._lock:
            self._dirty = True
        return self.project()

    def _ensure_revision(self, expected_revision: int) -> ProjectState:
        project = self._require_project()
        if project.revision != expected_revision:
            raise WebServiceError(
                "revision_conflict",
                "The project changed since this view loaded. Refresh before applying the edit.",
                status_code=409,
                retryable=True,
                field_errors={"expected_revision": f"Current revision is {project.revision}."},
            )
        return project

    def set_role(self, column: str, role: str, *, expected_revision: int) -> ProjectResponse:
        project = self._ensure_revision(expected_revision)
        source_hash = project.data_hash
        try:
            project.set_role(column, role)
        except ValueError as error:
            raise WebServiceError(
                "role_invalid", str(error), field_errors={"role": str(error)}
            ) from error
        if project.data_hash != source_hash:
            raise RuntimeError("Source data changed during a metadata-only role update.")
        with self._lock:
            self._dirty = True
        return self.project()

    def set_audit_review(
        self,
        key: str,
        *,
        status: str,
        note: str,
        fingerprint: str,
        expected_revision: int,
    ) -> ProjectResponse:
        project = self._ensure_revision(expected_revision)
        valid = {
            self._audit_record(project, diagnostic)["key"]: self._audit_record(project, diagnostic)
            for diagnostic in project.audit.diagnostics
        }
        record = valid.get(key)
        if record is None or record["fingerprint"] != fingerprint:
            raise WebServiceError(
                "audit_review_stale",
                "That audit finding changed; refresh before reviewing it.",
                status_code=409,
            )
        project.set_audit_review(key, status=status, note=note, fingerprint=fingerprint)
        with self._lock:
            self._dirty = True
        return self.project()

    def confirm_item_family(
        self, name: str, columns: list[str], *, expected_revision: int
    ) -> ProjectResponse:
        project = self._ensure_revision(expected_revision)
        try:
            project.confirm_item_family(name, columns)
        except ValueError as error:
            raise WebServiceError("item_family_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self.project()

    def decide_item_family(
        self,
        name: str,
        decision: str,
        columns: list[str],
        *,
        expected_revision: int,
    ) -> ProjectResponse:
        project = self._ensure_revision(expected_revision)
        try:
            if decision == "accept":
                project.confirm_item_family(name, columns)
            elif decision == "reject":
                project.reject_item_family(name)
            else:
                raise ValueError("Choose accept or reject.")
        except ValueError as error:
            raise WebServiceError("item_family_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self.project()

    @staticmethod
    def _dataset_review_signature(project: ProjectState) -> str:
        return configuration_hash(
            {
                "data_hash": project.data_hash,
                "roles": {
                    name: {"role": role.role, "status": role.status}
                    for name, role in project.roles.items()
                },
                "languages": {
                    name: {"language": value.language, "confirmed": value.confirmed}
                    for name, value in project.text_languages.items()
                },
                "audit_reviews": {
                    name: {"status": value.status, "fingerprint": value.fingerprint}
                    for name, value in project.audit_reviews.items()
                },
                "item_families": project.confirmed_item_families,
                "item_family_decisions": project.item_family_decisions,
            }
        )

    def finish_dataset_review(self, *, expected_revision: int) -> ProjectResponse:
        project = self._ensure_revision(expected_revision)
        project.configurations["data.review_status_v1"] = {
            "version": 1,
            "status": "complete",
            "signature": self._dataset_review_signature(project),
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        project.revision += 1
        with self._lock:
            self._dirty = True
        return self.project()

    def set_text_language(
        self, column: str, language: str, model: str, *, expected_revision: int
    ) -> ProjectResponse:
        from nlpsych.project import TextLanguage

        project = self._ensure_revision(expected_revision)
        existing = project.text_languages.get(column)
        try:
            project.set_text_language(
                column,
                TextLanguage(
                    language=language,
                    model=model,
                    confirmed=True,
                    suggested_language=existing.suggested_language if existing else "",
                    confidence=existing.confidence if existing else None,
                ),
            )
            project.prepare_linguistic_descriptives(force=True)
        except (
            ImportError,
            KeyError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            raise WebServiceError("text_language_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self.project()

    @staticmethod
    def _audit_record(project: ProjectState, diagnostic) -> dict[str, Any]:
        from nlpsych.data.workspace import audit_fingerprint, audit_review_id

        key = audit_review_id(diagnostic)
        fingerprint = audit_fingerprint(project.dataset, diagnostic)
        review = project.audit_reviews.get(key)
        if review is not None and review.fingerprint != fingerprint:
            review = None
        return {
            "key": key,
            "code": diagnostic.code,
            "message": diagnostic.message,
            "severity": diagnostic.severity,
            "variables": list(diagnostic.variables),
            "fingerprint": fingerprint,
            "review_status": review.status if review else "Open",
            "review_note": review.note if review else "",
        }

    def dataset_review(self) -> DatasetReviewResponse:
        from nlpsych.data.exploration import numeric_summary
        from nlpsych.data.linguistics import METRIC_CATALOG
        from nlpsych.data.workspace import TEXT_COUNT_CATALOG

        project = self._require_project()
        assert project.dataset is not None and project.audit is not None
        columns = []
        audit_rows = project.audit.columns.set_index("variable")
        for name in project.dataset.columns:
            row = audit_rows.loc[name].to_dict()
            role = project.roles[name]
            language = project.text_languages.get(name)
            columns.append(
                {
                    "name": name,
                    "dtype": str(project.dataset[name].dtype),
                    "role": role.role,
                    "detected_role": role.detected_role,
                    "role_status": role.status,
                    "non_missing": int(row.get("non_missing", 0)),
                    "missing": int(row.get("missing", 0)),
                    "unique": int(row.get("unique", 0)),
                    "word_count_mean": json_safe(row.get("word_count_mean")),
                    "language": language.language if language else "",
                    "language_confirmed": language.confirmed if language else False,
                    "suggested_language": language.suggested_language if language else "",
                }
            )
        numeric = numeric_summary(project.frame).reset_index(names="variable")
        categorical = []
        for name, role in project.roles.items():
            if name not in project.frame or role.role not in {
                "categorical",
                "group",
                "identifier",
                "questionnaire_item",
            }:
                continue
            series = project.frame[name]
            counts = series.value_counts(dropna=False).head(12)
            categorical.append(
                {
                    "variable": name,
                    "n": int(series.notna().sum()),
                    "missing": int(series.isna().sum()),
                    "levels": int(series.nunique(dropna=True)),
                    "top_counts": [
                        {"value": "(missing)" if pd.isna(value) else str(value), "n": int(count)}
                        for value, count in counts.items()
                    ],
                }
            )
        families = []
        names = set(project.audit.item_family_candidates) | set(project.confirmed_item_families)
        for name in sorted(names):
            candidate = project.audit.item_family_candidates.get(name)
            families.append(
                {
                    "name": name,
                    "columns": list(
                        project.confirmed_item_families.get(name)
                        or (candidate.columns if candidate else ())
                    ),
                    "status": project.item_family_decisions.get(name, "suggested"),
                    "confidence": candidate.confidence if candidate else None,
                    "evidence": list(candidate.evidence) if candidate else [],
                    "reverse_items": list(candidate.reverse_items) if candidate else [],
                }
            )
        text_descriptives = []
        linguistic = project.configurations.get("data.linguistic_descriptives", {})
        linguistic_result = linguistic.get("result") if isinstance(linguistic, dict) else None
        linguistic_error = linguistic.get("error", "") if isinstance(linguistic, dict) else ""
        for source in project.text_columns:
            if linguistic_result is None:
                text_descriptives.append(
                    {
                        "source": source,
                        "status": "unavailable",
                        "reason": linguistic_error
                        or "Linguistic descriptives have not been prepared.",
                        "metrics": [],
                    }
                )
                continue
            summary = linguistic_result.tables.get("summary", pd.DataFrame())
            selected = (
                summary.loc[summary["source_column"] == source]
                if not summary.empty
                else pd.DataFrame()
            )
            text_descriptives.append(
                {
                    "source": source,
                    "status": "computed",
                    "reason": "",
                    "metrics": json_safe(
                        selected[
                            [
                                column
                                for column in [
                                    "metric",
                                    "category",
                                    "measure",
                                    "available",
                                    "unavailable_reason",
                                    "n",
                                    "mean",
                                    "median",
                                    "minimum",
                                    "maximum",
                                    "corpus_total",
                                ]
                                if column in selected
                            ]
                        ].to_dict("records")
                    ),
                    "pipeline": json_safe(
                        linguistic_result.provenance.get("columns", {}).get(source, {})
                    ),
                }
            )
        derived_descriptives = []
        for variable_name, variable in project.derived_variables.items():
            if variable.kind not in {"linguistic", "text_count"}:
                continue
            definition = variable.definition if isinstance(variable.definition, dict) else {}
            source = str(
                definition.get("source_column") or (variable.inputs[0] if variable.inputs else "")
            )
            metric = str(
                definition.get("metric")
                or definition.get("operation")
                or variable_name.rsplit("__", 1)[-1]
            )
            if variable.kind == "linguistic" and metric in METRIC_CATALOG:
                category, label, explanation, _ = METRIC_CATALOG[metric]
            elif metric in TEXT_COUNT_CATALOG:
                label, _, explanation = TEXT_COUNT_CATALOG[metric]
                category = "Length transform" if metric == "log_word_count" else "Surface form"
            else:
                label = metric.replace("_", " ").title()
                method = str(
                    definition.get("method") or "the recorded automatic descriptive procedure"
                )
                category = "Text descriptive"
                explanation = (
                    f"Automatically calculated from {source or 'the source text'} using {method}."
                )
            derived_descriptives.append(
                {
                    "variable": variable_name,
                    "source": source,
                    "metric": metric,
                    "category": category,
                    "full_name": f"{source} — {label}" if source else label,
                    "explanation": explanation,
                    "method_version": str(
                        definition.get("method_version")
                        or definition.get("settings", {}).get("method_version", "")
                    ),
                }
            )
        stored_review = project.configurations.get("data.review_status_v1", {})
        review_complete = (
            isinstance(stored_review, dict)
            and stored_review.get("version") == 1
            and stored_review.get("status") == "complete"
            and stored_review.get("signature") == self._dataset_review_signature(project)
        )
        diagnostics = []
        for item in project.audit.diagnostics:
            if item.code == "language_unknown" and item.variables:
                column = item.variables[0]
                role = project.roles.get(column)
                if role is None or role.role != "text":
                    continue
                assignment = project.text_languages.get(column)
                if assignment is not None and assignment.confirmed:
                    continue
                record = self._audit_record(project, item)
                if assignment is not None and assignment.suggested_language:
                    record["message"] = (
                        f"{column}: detected suggestion {assignment.suggested_language}; confirm or change it before language-aware analysis."
                    )
                diagnostics.append(record)
                continue
            diagnostics.append(self._audit_record(project, item))
        return DatasetReviewResponse(
            project_id=self._project_id(),
            revision=project.revision,
            source_data_hash=project.data_hash,
            source_rows=len(project.dataset),
            source_columns=len(project.dataset.columns),
            working_columns=len(project.frame.columns),
            duplicate_rows=project.audit.duplicate_rows,
            columns=columns,
            diagnostics=diagnostics,
            item_families=families,
            scale_specs=[
                {"name": name, **json_safe(spec)} for name, spec in project.scale_specs.items()
            ],
            numeric_summary=json_safe(numeric.to_dict(orient="records")),
            categorical_summary=categorical,
            text_descriptives=text_descriptives,
            derived_descriptives=derived_descriptives,
            review_status="complete" if review_complete else "open",
            review_completed_at=str(stored_review.get("completed_at", ""))
            if review_complete
            else "",
        )

    def export_data_csv(self, frame: str) -> tuple[str, bytes]:
        project = self._require_project()
        if frame not in {"source", "working"}:
            raise WebServiceError("export_scope_invalid", "Choose source or working data.")
        table = project.dataset if frame == "source" else project.frame
        assert table is not None
        name = _safe_filename(Path(project.dataset_name or "dataset.csv").stem, "dataset")
        return f"{name}-{frame}-all-rows.csv", table.to_csv(index=True).encode("utf-8")

    def quick_plot(self, request: QuickPlotRequest) -> QuickPlotResponse:
        from nlpsych.data.exploration import build_exploration_panel

        project = self._require_project()
        specification = request.model_dump(exclude_none=True)
        try:
            panel = build_exploration_panel(project.frame, specification)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "quick_plot_invalid", str(error), field_errors={"plot": str(error)}
            ) from error
        figure = json.loads(pio.to_json(panel["figure"], validate=True, remove_uids=True))
        return QuickPlotResponse(
            figure=figure,
            tables={name: safe_summary(value) for name, value in panel["tables"].items()},
            diagnostics=list(panel["diagnostics"]),
            inputs=list(panel["inputs"]),
            effective_n=int(panel["n"]),
            source_data_hash=project.data_hash,
        )

    def save_quick_plot(self, request: QuickPlotSaveRequest) -> AnalysisRunResponse:
        """Persist a Working Data quick plot as an ordinary scientific result."""
        from nlpsych.data.exploration import build_exploration_panel

        project = self._ensure_revision(request.expected_revision)
        specification = request.model_dump(exclude={"name", "expected_revision"}, exclude_none=True)
        try:
            panel = build_exploration_panel(project.frame, specification)
            result = AnalysisResult(
                analysis_type="data_exploration",
                inputs=tuple(panel["inputs"]),
                settings={**specification, "schema_version": 1},
                results={"effective_n": int(panel["n"]), "n_rows": len(project.frame)},
                figures={"exploration": panel["figure"]},
                tables=panel["tables"],
                diagnostics=[
                    Diagnostic("exploration", message, "warning")
                    for message in panel["diagnostics"]
                ],
                provenance={
                    "missingness": "Each panel records its effective observations.",
                    "schema_version": 1,
                    "workspace_source": "working_data_quick_plot",
                },
            )
            saved = project.save_analysis(result, request.name.strip())
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "quick_plot_save_invalid", str(error), field_errors={"plot": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    @staticmethod
    def _table_preview(table: pd.DataFrame, limit: int = 60) -> dict[str, Any]:
        preview = table.head(limit).copy().reset_index()
        preview.columns = [str(column) for column in preview.columns]
        return {
            "rows": len(table),
            "columns": [str(column) for column in table.columns],
            "truncated": len(table) > limit,
            "records": json_safe(preview.to_dict(orient="records")),
        }

    def _analysis_response(
        self, result, *, analysis_id: str | None, created_variables=()
    ) -> AnalysisRunResponse:
        return AnalysisRunResponse(
            project=self.project(),
            analysis_id=analysis_id,
            analysis_type=result.analysis_type,
            results={
                name: (
                    {"type": "text_list", "rows": len(value)}
                    if name == "texts" and isinstance(value, list)
                    else safe_summary(value)
                )
                for name, value in result.results.items()
            },
            diagnostics=[json_safe(item) for item in result.diagnostics],
            tables={name: self._table_preview(table) for name, table in result.tables.items()},
            figures={
                name: json.loads(pio.to_json(figure, validate=True, remove_uids=True))
                for name, figure in result.figures.items()
            },
            created_variables=list(created_variables),
        )

    def apply_scale(self, request: ScaleApplyRequest) -> AnalysisRunResponse:
        from nlpsych.measures import ScaleSpec, apply_scale

        project = self._ensure_revision(request.expected_revision)
        specification = request.model_dump(exclude={"expected_revision"})
        specification["items"] = tuple(specification["items"])
        specification["reverse_items"] = tuple(specification["reverse_items"])
        specification["subscales"] = {
            name: tuple(items) for name, items in specification["subscales"].items()
        }
        try:
            spec = ScaleSpec(**specification)
            result = apply_scale(project, spec)
            saved = project.save_analysis(result, f"Scoring · {spec.name}")
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "scale_invalid", str(error), field_errors={"scale": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(
            result, analysis_id=saved.id, created_variables=result.tables["scores"].columns
        )

    def preview_scale(self, request: ScaleApplyRequest) -> AnalysisRunResponse:
        """Validate and calculate scores without mutating project or working data."""
        from nlpsych.measures import ScaleSpec, score_scale

        project = self._ensure_revision(request.expected_revision)
        specification = request.model_dump(exclude={"expected_revision"})
        specification["items"] = tuple(specification["items"])
        specification["reverse_items"] = tuple(specification["reverse_items"])
        specification["subscales"] = {
            name: tuple(items) for name, items in specification["subscales"].items()
        }
        try:
            spec = ScaleSpec(**specification)
            result = score_scale(project.frame, spec)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "scale_invalid", str(error), field_errors={"scale": str(error)}
            ) from error
        equivalent = next(
            (
                saved.id
                for saved in project.analyses.values()
                if saved.analysis_type == "scale_scoring"
                and not saved.stale
                and saved.result.settings == result.settings
                and saved.result.provenance.get("input_hash") == result.provenance.get("input_hash")
            ),
            None,
        )
        return self._analysis_response(result, analysis_id=equivalent)

    def run_reliability(self, request: ReliabilityRunRequest) -> AnalysisRunResponse:
        from nlpsych.measures import ScaleSpec, reliability

        project = self._ensure_revision(request.expected_revision)
        try:
            spec = (
                ScaleSpec.from_dict(project.scale_specs[request.scale_name])
                if request.scale_name
                else None
            )
            result = reliability(
                project.frame,
                tuple(request.items),
                spec=spec,
                omega=request.omega,
                omega_if_deleted=request.omega_if_deleted,
            )
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "reliability_invalid", str(error), field_errors={"items": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def run_factor(self, request: FactorRunRequest) -> AnalysisRunResponse:
        from nlpsych.measures import (
            apply_factor_scores,
            assess_factor_structure,
            exploratory_factor_analysis,
        )

        project = self._ensure_revision(request.expected_revision)
        try:
            if request.operation == "assessment":
                result = assess_factor_structure(
                    project.frame,
                    tuple(request.items),
                    correlation=request.correlation,
                    parallel_iterations=request.parallel_iterations,
                    seed=request.seed,
                )
                created: tuple[str, ...] = ()
            else:
                result = exploratory_factor_analysis(
                    project.frame,
                    tuple(request.items),
                    n_factors=request.n_factors,
                    correlation=request.correlation,
                    extraction=request.extraction,
                    rotation=request.rotation,
                    score_method=request.score_method,
                    parallel_iterations=request.parallel_iterations,
                    seed=request.seed,
                )
                created = (
                    apply_factor_scores(project, result, prefix=request.score_prefix)
                    if request.apply_scores
                    else ()
                )
            saved = project.save_analysis(result, request.name)
            for name in created:
                project.derived_variables[name].definition["efa_analysis_id"] = saved.id
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "factor_invalid", str(error), field_errors={"items": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id, created_variables=created)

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
                        if reusable_provisional is not None
                        and reusable_provisional.inputs == preview.inputs
                        and reusable_provisional.provenance.get("input_hash") == preview.input_hash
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
        from .language_models import CURATED_LANGUAGE_MODELS, cached_model_ids, model_is_cached

        cached_ids = cached_model_ids()
        return LanguageModelCatalogResponse(
            models=[
                {
                    **{key: value for key, value in item.items() if key != "accessibility_rank"},
                    "installed": model_is_cached(str(item["id"]), cached_ids),
                }
                for item in CURATED_LANGUAGE_MODELS
            ]
        )

    @staticmethod
    def _long_context_suggestion(
        project: ProjectState, model_id: str, preview
    ) -> dict[str, Any] | None:
        """Choose a compatible accessible alternative and optionally check its cached tokenizer."""
        if preview.exceeding_fraction <= 0:
            return None
        from .language_models import CURATED_LANGUAGE_MODELS, cached_model_ids, model_is_cached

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

    def download_language_model(
        self, request: LanguageModelDownloadRequest
    ) -> LanguageModelDownloadResponse:
        from nlpsych.language import load_representation_model

        from .language_models import curated_model

        specification = curated_model(request.model_id)
        if specification is None or not specification["available"]:
            raise WebServiceError(
                "model_not_curated",
                specification["deferred_reason"]
                if specification
                else "Only a model from the reviewed NLPsych model list can be downloaded here. Custom models must be installed outside the application.",
                field_errors={"model_id": "Choose a curated model."},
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
                provisional is not None
                and request.strategy == "truncate"
                and request.normalize
                and provisional.inputs == preview.inputs
                and provisional.provenance.get("input_hash") == preview.input_hash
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

    def run_structure(self, request: StructureRunRequest) -> AnalysisRunResponse:
        from nlpsych.structure import fit_structure

        project = self._ensure_revision(request.expected_revision)
        representation = project.analyses.get(request.representation_id)
        if (
            representation is None
            or representation.analysis_type != "representation"
            or representation.stale
        ):
            raise WebServiceError(
                "representation_required", "Choose a current saved representation."
            )
        if representation.result.provenance.get("verification_status") != "verified":
            raise WebServiceError(
                "representation_unverified",
                "Topic discovery requires an explicitly verified saved representation; provisional previews and prepared display fixtures are not clustering input.",
            )
        settings = request.model_dump(exclude={"representation_id", "name", "expected_revision"})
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

    @staticmethod
    def _prediction_figure(result, outcome: str):
        import plotly.graph_objects as go

        predictions = result.tables["predictions"]
        available = [
            name
            for name in predictions["model"].drop_duplicates()
            if not str(name).startswith("Dummy:")
        ]
        comparison = result.settings.get("primary_comparison") or []
        preferred = comparison[1] if len(comparison) == 2 else None
        model = preferred if preferred in available else available[0]
        values = (
            predictions.loc[predictions["model"].eq(model)]
            .groupby("row_position", sort=True)
            .mean(numeric_only=True)
        )
        row_ids = np.asarray(result.results["row_ids"], dtype=object)[
            values.index.to_numpy(dtype=int)
        ]
        if result.settings["task"] == "regression":
            lower = float(np.nanmin(np.r_[values["observed"], values["prediction"]]))
            upper = float(np.nanmax(np.r_[values["observed"], values["prediction"]]))
            figure = go.Figure(
                [
                    go.Scatter(
                        x=values["observed"],
                        y=values["prediction"],
                        customdata=row_ids,
                        mode="markers",
                        name=model,
                        hovertemplate="Row %{customdata}<br>Observed %{x:.3g}<br>OOF prediction %{y:.3g}<extra></extra>",
                    ),
                    go.Scatter(
                        x=[lower, upper],
                        y=[lower, upper],
                        mode="lines",
                        name="Identity",
                        line={"dash": "dash", "color": "#64748b"},
                        hoverinfo="skip",
                    ),
                ]
            )
            figure.update_layout(
                xaxis_title=f"Observed {outcome}", yaxis_title="Mean out-of-fold prediction"
            )
        else:
            matrix = result.tables[f"confusion::{model}"]
            figure = go.Figure(
                go.Heatmap(
                    z=matrix.to_numpy(),
                    x=matrix.columns.map(str),
                    y=matrix.index.map(str),
                    colorscale="Blues",
                    text=matrix.to_numpy(),
                    texttemplate="%{text}",
                )
            )
            figure.update_layout(xaxis_title="Predicted class", yaxis_title="Observed class")
        figure.update_layout(
            title={"text": f"{outcome} · {model}", "x": 0.02},
            template="plotly_white",
            margin={"l": 60, "r": 24, "t": 64, "b": 56},
            height=430,
        )
        return figure

    @staticmethod
    def _permutation_figure(result, outcome: str):
        """Render persisted null scores without rerunning any scientific procedure."""
        import plotly.graph_objects as go

        null = result.tables.get("permutation_scores")
        inference = result.tables.get("inference")
        if null is None or inference is None or null.empty or inference.empty:
            return None
        inference = inference.loc[
            inference["model"].astype(str).isin(null["model"].astype(str).unique())
        ]
        if inference.empty:
            return None
        figure = go.Figure()
        for _, evidence in inference.iterrows():
            model = str(evidence["model"])
            scores = null.loc[null["model"].astype(str).eq(model), "score"]
            if scores.empty:
                continue
            p_value = evidence.get(
                "p_adjusted_family", evidence.get("p_adjusted", evidence.get("p_value"))
            )
            figure.add_histogram(
                x=scores,
                name=model,
                opacity=0.58,
                hovertemplate=f"{model}<br>Null score %{{x:.4g}}<br>Count %{{y}}<extra></extra>",
            )
            figure.add_vline(
                x=float(evidence["observed"]),
                line_dash="dash",
                annotation_text=f"Observed · p {float(p_value):.3g}",
            )
        if not figure.data:
            return None
        metric = str(
            inference.iloc[0].get("metric", result.settings.get("primary_metric", "score"))
        )
        iterations = int(inference.iloc[0].get("permutations", len(null)))
        scheme = str(
            inference.iloc[0].get(
                "scheme", result.settings.get("permutation_scheme", "saved permutation")
            )
        )
        figure.update_layout(
            barmode="overlay",
            template="plotly_white",
            height=410,
            title={"text": f"{outcome} · saved permutation null", "x": 0.02},
            xaxis_title=metric,
            yaxis_title="Null count",
            annotations=[
                *list(figure.layout.annotations or ()),
                {
                    "text": f"B={iterations} · {scheme}",
                    "xref": "paper",
                    "yref": "paper",
                    "x": 1,
                    "y": 1.14,
                    "showarrow": False,
                    "xanchor": "right",
                },
            ],
            margin={"l": 58, "r": 28, "t": 78, "b": 54},
        )
        return figure

    def run_modeling_experiment(self, request: ModelingRunRequest) -> AnalysisRunResponse:
        from nlpsych.prediction import (
            CVConfig,
            ModelConfig,
            build_predictor_blocks,
            detect_task,
            evaluate_prediction,
            evaluate_prediction_holdout,
            make_persistent_test_membership,
        )
        from nlpsych.shared import AnalysisResult, Diagnostic

        current = self._require_project()
        for saved in current.analyses.values():
            if (
                saved.analysis_type == "prediction_experiment"
                and not saved.stale
                and saved.result.provenance.get("submission_id") == request.submission_id
            ):
                return self._analysis_response(saved.result, analysis_id=saved.id)
        project = self._ensure_revision(request.expected_revision)
        frame = project.frame
        if len(set(request.outcomes)) != len(request.outcomes):
            raise WebServiceError("modeling_invalid", "Choose each outcome once.")
        missing = set(request.outcomes) - set(frame)
        if missing:
            raise WebServiceError(
                "modeling_invalid", f"Outcome variables are absent: {sorted(missing)}"
            )
        definitions = {
            item.name: {
                "variables": item.variables,
                "representations": item.representations,
                "sources": item.sources,
                "source_aggregation": "mean",
            }
            for item in request.predictor_sets
        }
        if len(definitions) != len(request.predictor_sets):
            raise WebServiceError("modeling_invalid", "Predictor-set names must be distinct.")
        direct_sequence = [name for item in request.predictor_sets for name in item.variables]
        direct_predictors = set(direct_sequence)
        overlap = direct_predictors & set(request.outcomes)
        if overlap:
            raise WebServiceError(
                "modeling_invalid", f"Outcomes cannot also be predictors: {sorted(overlap)}"
            )
        if request.test_membership_column and request.test_membership_column in direct_predictors:
            raise WebServiceError(
                "modeling_leakage", "The test-membership variable cannot be used as a predictor."
            )

        def depends_on(variable: str, targets: set[str], seen=None) -> bool:
            if variable in targets:
                return True
            if variable not in project.derived_variables:
                return False
            seen = set() if seen is None else seen
            if variable in seen:
                return False
            seen.add(variable)
            return any(
                depends_on(parent, targets, seen)
                for parent in project.derived_variables[variable].inputs
            )

        leaked = sorted(
            variable
            for variable in direct_predictors
            if depends_on(variable, set(request.outcomes))
        )
        if leaked:
            raise WebServiceError(
                "modeling_leakage",
                f"Predictors contain or descend from an outcome: {leaked}. Remove target-derived features before modeling.",
            )
        if request.group_column and request.group_column not in frame:
            raise WebServiceError("modeling_invalid", "The grouping variable is absent.")
        if request.test_membership_column and request.test_membership_column not in frame:
            raise WebServiceError("modeling_invalid", "The test-membership variable is absent.")
        representations = {
            identifier: saved
            for identifier, saved in project.analyses.items()
            if saved.analysis_type == "representation" and not saved.stale
        }
        representation_ids = {
            identifier for item in request.predictor_sets for identifier in item.representations
        }
        if representation_ids - set(representations):
            raise WebServiceError(
                "modeling_invalid", "A selected representation is missing or stale."
            )
        model_count = len(definitions)
        tuning_candidates = (
            len(request.forest_max_depth) * len(request.forest_min_samples_leaf)
            if request.estimator == "forest"
            else len(request.regularization_values)
        )
        tuning_candidates *= max(1, len(request.pca_component_values)) * max(
            1, len(request.select_k_values)
        )
        fits_per_outer_partition = 2 + model_count * (
            tuning_candidates * request.inner_folds + 1 if request.tune else 1
        )
        estimated_fits = (
            len(request.outcomes)
            * request.folds
            * request.repeats
            * fits_per_outer_partition
            * (1 + request.n_permutations)
        )
        if estimated_fits > 4000:
            raise WebServiceError(
                "modeling_resource_limit",
                f"This request estimates {estimated_fits} fits including evidence runs; reduce folds, repeats, tuning, or permutations below the local limit of 4000.",
            )
        if request.evaluation_mode == "all_data_cv" and request.interval_iterations:
            raise WebServiceError(
                "modeling_inference_invalid",
                "Formal sampling intervals are not supported for all-data cross-validation. Repeat ranges remain descriptive.",
            )
        if bool(request.comparison_reference) != bool(request.comparison_candidate):
            raise WebServiceError(
                "modeling_invalid", "Choose both sides of the primary predictor comparison."
            )
        primary_comparison = (
            (request.comparison_reference, request.comparison_candidate)
            if request.comparison_reference and request.comparison_candidate
            else None
        )
        partition_records = deepcopy(project.configurations.get("modeling_test_partitions_v1", {}))
        test_membership = None
        partition_key = None
        partition_record = None
        if request.evaluation_mode == "development_holdout":
            if request.test_membership_column:
                values = frame[request.test_membership_column]
                if values.isna().any():
                    raise WebServiceError(
                        "modeling_invalid",
                        "Test membership must be nonmissing for every project row.",
                    )
                if request.test_membership_value is not None:
                    test_membership = values.map(str).eq(str(request.test_membership_value))
                elif pd.api.types.is_bool_dtype(values):
                    test_membership = values.astype(bool)
                else:
                    normalized = values.map(lambda value: str(value).strip().lower())
                    if not set(normalized.unique()).issubset(
                        {
                            "0",
                            "1",
                            "false",
                            "true",
                            "no",
                            "yes",
                            "development",
                            "test",
                            "train",
                            "holdout",
                        }
                    ):
                        raise WebServiceError(
                            "modeling_invalid",
                            "Specify which value in the membership column denotes test observations.",
                        )
                    test_membership = normalized.isin({"1", "true", "yes", "test", "holdout"})
                partition_key = configuration_hash(
                    {
                        "mode": "column",
                        "data_hash": project.data_hash,
                        "column": request.test_membership_column,
                        "value": request.test_membership_value,
                    }
                )
                partition_source = "dataset_column"
            else:
                partition_key = configuration_hash(
                    {
                        "mode": "automatic",
                        "data_hash": project.data_hash,
                        "group_column": request.group_column,
                        "test_fraction": request.test_fraction,
                        "seed": request.seed,
                    }
                )
                existing = partition_records.get(partition_key)
                if existing:
                    test_ids = set(existing.get("test_ids", []))
                    test_membership = pd.Series(
                        frame.index.isin(test_ids), index=frame.index, name="is_test"
                    )
                    if len(test_ids) != int(test_membership.sum()):
                        raise WebServiceError(
                            "modeling_invalid",
                            "The saved test partition no longer matches current project row identities.",
                        )
                else:
                    test_membership = make_persistent_test_membership(
                        frame.index,
                        test_fraction=request.test_fraction,
                        seed=request.seed,
                        groups=frame[request.group_column] if request.group_column else None,
                    )
                partition_source = "automatic_stable_project_partition"
            if test_membership is None or not test_membership.any() or test_membership.all():
                raise WebServiceError(
                    "modeling_invalid",
                    "Test membership must leave nonempty development and test partitions.",
                )
            if request.group_column:
                group_values = frame[request.group_column]
                if set(group_values.loc[~test_membership]) & set(group_values.loc[test_membership]):
                    raise WebServiceError(
                        "modeling_invalid",
                        "A participant/group appears in both development and test membership.",
                    )
            partition_record = {
                "version": 1,
                "partition_id": partition_key,
                "source": partition_source,
                "test_ids": frame.index[test_membership].tolist(),
                "development_ids": frame.index[~test_membership].tolist(),
                "group_column": request.group_column,
                "membership_column": request.test_membership_column,
                "membership_value": request.test_membership_value,
                "test_fraction_requested": request.test_fraction,
                "seed": request.seed,
                "established_before_outcome_exclusions": True,
            }
            partition_records[partition_key] = json_safe(partition_record)
        try:
            blocks = build_predictor_blocks(
                frame,
                definitions,
                representations=representations,
                derived_variables=project.derived_variables,
            )
            cv = CVConfig(
                scheme=request.validation_scheme,
                folds=request.folds,
                repeats=request.repeats,
                inner_folds=request.inner_folds,
                tune=request.tune,
                seed=request.seed,
            )
            groups = frame[request.group_column] if request.group_column else None
            completed = []
            summary_rows = []
            inputs = list(
                dict.fromkeys(
                    [
                        *direct_sequence,
                        *request.outcomes,
                        *([request.group_column] if request.group_column else []),
                        *(
                            [request.test_membership_column]
                            if request.test_membership_column
                            else []
                        ),
                    ]
                )
            )
            for outcome in request.outcomes:
                effective_task = (
                    request.task
                    if request.task != "auto"
                    else detect_task(frame[outcome].dropna())[0]
                )
                effective_primary = request.primary_metric or (
                    ("mae" if effective_task == "regression" else "accuracy")
                    if request.evaluation_mode == "development_holdout"
                    else ("r2" if effective_task == "regression" else "balanced_accuracy")
                )
                task_metrics = (
                    {"r2", "mae", "mse"}
                    if effective_task == "regression"
                    else {"balanced_accuracy", "accuracy", "f1_weighted"}
                )
                requested_tuning_metric = (
                    effective_primary
                    if request.tuning_metric == "primary_metric"
                    else ("r2" if effective_task == "regression" else "balanced_accuracy")
                    if request.tuning_metric == "task_default"
                    else request.tuning_metric
                )
                if request.tune and requested_tuning_metric not in task_metrics:
                    raise ValueError(
                        f"{requested_tuning_metric.replace('_', ' ')} cannot select {effective_task} hyperparameters. "
                        "Choose a task-compatible tuning objective."
                    )
                scorer = {
                    "r2": "r2",
                    "mae": "neg_mean_absolute_error",
                    "mse": "neg_mean_squared_error",
                    "balanced_accuracy": "balanced_accuracy",
                    "accuracy": "accuracy",
                    "f1_weighted": "f1_weighted",
                }.get(requested_tuning_metric)
                if request.estimator == "forest":
                    parameter_grid = {
                        "model__max_depth": request.forest_max_depth,
                        "model__min_samples_leaf": request.forest_min_samples_leaf,
                    }
                    parameters = {"n_estimators": request.forest_n_estimators}
                else:
                    parameter_name = (
                        "model__alpha" if effective_task == "regression" else "model__C"
                    )
                    parameter_grid = {parameter_name: request.regularization_values}
                    parameters = {}
                if request.tune and request.pca_component_values:
                    parameter_grid["pca__n_components"] = request.pca_component_values
                if request.tune and request.select_k_values:
                    parameter_grid["select__k"] = request.select_k_values
                model = ModelConfig(
                    estimator=request.estimator,
                    scale=request.scale,
                    pca_components=request.pca_components
                    or (
                        request.pca_component_values[0]
                        if request.tune and request.pca_component_values
                        else None
                    ),
                    select_k=request.select_k
                    or (
                        request.select_k_values[0]
                        if request.tune and request.select_k_values
                        else None
                    ),
                    feature_selection_method=request.feature_selection_method,
                    parameters=parameters,
                    parameter_grid=parameter_grid,
                    tuning_metric=scorer if request.tune else None,
                )
                if request.evaluation_mode == "development_holdout":
                    result = evaluate_prediction_holdout(
                        blocks,
                        frame[outcome],
                        task=effective_task,
                        cv=cv,
                        model=model,
                        groups=groups,
                        test_fraction=request.test_fraction,
                        explicit_test=test_membership,
                        primary_metric=effective_primary,
                        n_permutations=request.n_permutations,
                        exchangeability_confirmed=request.exchangeability_confirmed,
                        interval_iterations=request.interval_iterations,
                        confidence=request.confidence,
                        primary_comparison=primary_comparison,
                    )
                else:
                    result = evaluate_prediction(
                        blocks,
                        frame[outcome],
                        task=effective_task,
                        cv=cv,
                        model=model,
                        groups=groups,
                        primary_metric=effective_primary,
                        n_permutations=request.n_permutations,
                        permutation_scheme="unrestricted" if request.n_permutations else None,
                        exchangeability_confirmed=request.exchangeability_confirmed,
                        correction=request.correction,
                        correction_family="predeclared experiment outcomes and predictor sets",
                        primary_comparison=primary_comparison,
                    )
                if (
                    request.evaluation_mode == "development_holdout"
                    and result.results.get("test_ids")
                    and result.results.get("test_evaluated", True)
                ):
                    reused = any(
                        saved.analysis_type == "prediction"
                        and not saved.stale
                        and saved.result.provenance.get("outcome") == outcome
                        and saved.result.results.get("test_ids") == result.results.get("test_ids")
                        for saved in project.analyses.values()
                    )
                    if reused:
                        result.settings["test_evaluated_before"] = result.results[
                            "test_evaluated_before"
                        ] = True
                        result.diagnostics.append(
                            Diagnostic(
                                "test_reuse",
                                "This protected test identity was evaluated previously in this project. Interpret as exploratory reuse, not renewed untouched confirmation.",
                                "warning",
                            )
                        )
                result.inputs = tuple(
                    dict.fromkeys(
                        [
                            *[name for item in request.predictor_sets for name in item.variables],
                            outcome,
                            *([request.group_column] if request.group_column else []),
                            *(
                                [request.test_membership_column]
                                if request.test_membership_column
                                else []
                            ),
                        ]
                    )
                )
                result.provenance.update(
                    {
                        "analysis_dependencies": sorted(representation_ids),
                        "outcome": outcome,
                        "predictor_definitions": definitions,
                        "validation_scope": "development plus protected internal test"
                        if request.evaluation_mode == "development_holdout"
                        else "all-data cross-validation; no independent untouched test set",
                    }
                )
                result.settings["requested_tuning_objective"] = (
                    request.tuning_metric if request.tune else None
                )
                result.settings["resolved_tuning_objective"] = (
                    requested_tuning_metric if request.tune else None
                )
                if partition_record is not None:
                    result.provenance["test_partition"] = partition_record
                    result.results["project_test_ids"] = partition_record["test_ids"]
                    result.results["test_partition_id"] = partition_key
                diagnostic_name = (
                    "observed_vs_predicted"
                    if result.settings["task"] == "regression"
                    else "confusion_matrix"
                )
                if diagnostic_name not in result.figures:
                    result.figures[diagnostic_name] = self._prediction_figure(result, outcome)
                if "permutation_null" not in result.figures:
                    permutation_figure = self._permutation_figure(result, outcome)
                    if permutation_figure is not None:
                        result.figures["permutation_null"] = permutation_figure
                completed.append((outcome, result))
                for row in result.tables["metrics"].to_dict("records"):
                    summary_rows.append(
                        {
                            "outcome": outcome,
                            "task": result.settings["task"],
                            "n": result.results["n_observations"],
                            "excluded": result.results["n_excluded"],
                            **row,
                        }
                    )
        except (KeyError, RuntimeError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "modeling_invalid", str(error), field_errors={"modeling": str(error)}
            ) from error

        staged = deepcopy(project)
        if partition_record is not None:
            staged.configurations["modeling_test_partitions_v1"] = partition_records
        family_rows = {}
        for outcome, result in completed:
            if "inference" in result.tables:
                for index, row in result.tables["inference"].iterrows():
                    family = str(row.get("hypothesis_family", "overall_prediction"))
                    family_rows.setdefault(family, []).append(
                        (outcome, result, index, float(row.p_value))
                    )
        if family_rows:
            from statsmodels.stats.multitest import multipletests

            method = request.correction
            for family, rows in family_rows.items():
                adjusted = (
                    np.asarray([row[3] for row in rows])
                    if method == "none"
                    else multipletests([row[3] for row in rows], method=method)[1]
                )
                members = [
                    f"{outcome}:{result.tables['inference'].loc[index, 'model']}"
                    for outcome, result, index, _ in rows
                ]
                for (outcome, result, index, _), value in zip(rows, adjusted):
                    result.tables["inference"].loc[index, "p_adjusted_family"] = value
                    result.tables["inference"].loc[index, "correction_family"] = (
                        f"predeclared {family} comparisons across outcomes"
                    )
                    result.tables["inference"].loc[index, "correction_method"] = method
                    result.provenance.setdefault("multiplicity_families", {})[family] = members
                    if family == "overall_prediction":
                        result.provenance["multiplicity_family"] = members
        # Enrich the parent overview from already-computed child evidence. This
        # is a presentation join only; no scores, intervals, or tests are rerun.
        for summary in summary_rows:
            child_result = next(
                (result for outcome, result in completed if outcome == summary["outcome"]), None
            )
            if child_result is None:
                continue
            if "inference" in child_result.tables:
                evidence = child_result.tables["inference"]
                matched = evidence.loc[evidence["model"].astype(str).eq(str(summary["model"]))]
                if matched.empty and str(summary["model"]) == str(request.comparison_candidate):
                    matched = evidence.loc[
                        evidence.get(
                            "hypothesis_family", pd.Series(index=evidence.index, dtype=object)
                        )
                        .astype(str)
                        .eq("incremental_performance")
                    ]
                if not matched.empty:
                    record = matched.iloc[0]
                    summary.update(
                        {
                            "p_value": record.get("p_value"),
                            "p_adjusted": record.get("p_adjusted_family", record.get("p_adjusted")),
                            "correction": record.get("correction_method", record.get("correction")),
                            "evidence_hypothesis": record.get("hypothesis"),
                        }
                    )
            if "conditional_intervals" in child_result.tables:
                intervals = child_result.tables["conditional_intervals"]
                matched = intervals.loc[intervals["model"].astype(str).eq(str(summary["model"]))]
                if not matched.empty and bool(matched.iloc[0].get("supported", False)):
                    record = matched.iloc[0]
                    summary.update(
                        {
                            "interval_lower": record.get("lower"),
                            "interval_upper": record.get("upper"),
                            "interval_confidence": record.get("confidence"),
                            "interval_method": record.get("method"),
                        }
                    )
        child_ids: dict[str, str] = {}
        for outcome, result in completed:
            child = staged.save_analysis(result, f"{request.name} · {outcome}")
            child_ids[outcome] = child.id
        parent = AnalysisResult(
            "prediction_experiment",
            inputs=tuple(inputs),
            settings={
                **request.model_dump(exclude={"expected_revision", "submission_id"}),
                "validation_scope": "development plus protected internal test"
                if request.evaluation_mode == "development_holdout"
                else "all-data cross-validation; no independent untouched test set",
                "estimated_fits": estimated_fits,
            },
            results={
                "outcomes_requested": list(request.outcomes),
                "outcomes_completed": len(completed),
                "outcome_analysis_ids": child_ids,
                "status": "complete",
                "validation_scope": "development plus protected internal test"
                if request.evaluation_mode == "development_holdout"
                else "all-data cross-validation; no independent untouched test set",
            },
            diagnostics=[
                Diagnostic(
                    "experiment_complete",
                    f"Completed {len(completed)} genuine outcome-specific backend evaluations.",
                    "success",
                ),
                Diagnostic(
                    "heldout_scope",
                    (
                        "A protected internal test was evaluated after development-only selection."
                        if request.evaluation_mode == "development_holdout"
                        else "Outer-fold observations are held out from fitting, but this workflow has no separate untouched final test set."
                    ),
                    "success" if request.evaluation_mode == "development_holdout" else "warning",
                ),
                Diagnostic(
                    "multi_outcome_cohorts",
                    "Each outcome uses its own nonmissing cohort. Split identities are stored per child result and are not claimed identical across outcomes.",
                ),
                Diagnostic(
                    "inference_scope",
                    "Evidence was computed only where requested and eligible; CV repeat variation remains descriptive, never a confidence interval.",
                ),
            ],
            provenance={
                "submission_id": request.submission_id,
                "outcome_analysis_ids": child_ids,
                "analysis_dependencies": sorted(representation_ids),
                "atomic_multi_outcome": True,
            },
            tables={"outcomes": pd.DataFrame(summary_rows)},
            figures={
                outcome: result.figures.get(
                    "observed_vs_predicted"
                    if result.settings["task"] == "regression"
                    else "confusion_matrix",
                    next(iter(result.figures.values())),
                )
                for outcome, result in completed
            },
        )
        try:
            saved_parent = staged.save_analysis(parent, request.name)
            for identifier in child_ids.values():
                staged.analyses[identifier].result.provenance["experiment_id"] = saved_parent.id
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError("modeling_save_failed", str(error)) from error
        with self._lock:
            project.analyses = staged.analyses
            project.configurations = staged.configurations
            project.revision = staged.revision
            self._dirty = True
        return self._analysis_response(saved_parent.result, analysis_id=saved_parent.id)

    def _resolve_saved_figure(self, object_id: str):
        from urllib.parse import unquote

        from nlpsych.figures import source_figure

        project = self._require_project()
        if object_id == FIGURE_ID:
            source = self._require_source()
            saved = project.analyses[source.source_projection_id]
            return saved, "__projection__", source_figure(project, saved.id, "__projection__")
        if object_id.startswith("figure:"):
            _, analysis_id, encoded_name = object_id.split(":", 2)
            figure_name = unquote(encoded_name)
        elif object_id in project.analyses and project.analyses[object_id].result.figures:
            analysis_id = object_id
            figure_name = next(iter(project.analyses[object_id].result.figures))
        else:
            raise WebServiceError(
                "figure_not_found", "Choose a current saved Plotly figure.", status_code=404
            )
        saved = project.analyses.get(analysis_id)
        if saved is None or saved.stale:
            raise WebServiceError(
                "figure_not_found", "The source analysis is missing or stale.", status_code=404
            )
        try:
            figure = source_figure(project, analysis_id, figure_name)
        except ValueError as error:
            raise WebServiceError("figure_not_supported", str(error)) from error
        return saved, figure_name, figure

    @staticmethod
    def _appearance_from_figure(figure) -> dict[str, Any]:
        title = figure.layout.title.text if figure.layout.title else ""
        meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
        projection_spec = meta.get("figure_spec", {}) if isinstance(meta, dict) else {}
        first = figure.data[0] if figure.data else None
        return {
            "title": str(title or ""),
            "subtitle": "",
            "x_label": getattr(getattr(figure.layout.xaxis, "title", None), "text", None),
            "y_label": getattr(getattr(figure.layout.yaxis, "title", None), "text", None),
            "x_range": tuple(figure.layout.xaxis.range) if figure.layout.xaxis.range else None,
            "y_range": tuple(figure.layout.yaxis.range) if figure.layout.yaxis.range else None,
            "x_tick_format": str(figure.layout.xaxis.tickformat or ""),
            "y_tick_format": str(figure.layout.yaxis.tickformat or ""),
            "template": "plotly_white",
            "show_legend": bool(figure.layout.showlegend is not False),
            "legend_position": "top",
            "legend_title": str(
                getattr(getattr(figure.layout.legend, "title", None), "text", None) or ""
            ),
            "width": int(figure.layout.width) if figure.layout.width else None,
            "height": int(figure.layout.height or 520),
            "font_family": str(figure.layout.font.family or "Arial"),
            "font_size": int(figure.layout.font.size or 14),
            "paper_bgcolor": str(figure.layout.paper_bgcolor or "white"),
            "plot_bgcolor": str(figure.layout.plot_bgcolor or "white"),
            "show_grid": bool(figure.layout.xaxis.showgrid is not False),
            "margin_left": int(figure.layout.margin.l or 58),
            "margin_right": int(figure.layout.margin.r or 32),
            "margin_top": int(figure.layout.margin.t or 82),
            "margin_bottom": int(figure.layout.margin.b or 56),
            "marker_size": float(
                getattr(getattr(first, "marker", None), "size", None)
                or projection_spec.get("point_size", 10)
            ),
            "marker_opacity": float(
                getattr(getattr(first, "marker", None), "opacity", None)
                or projection_spec.get("opacity", 0.82)
            ),
            "marker_symbol": "circle",
            "line_width": 2,
            "categorical_palette": "brand",
            "continuous_scale": "Viridis",
            "color_by": projection_spec.get("color_by"),
            "show_labels": bool(projection_spec.get("show_labels", False)),
            "annotation_text": "",
            "sanitize_hover": False,
            "show_panel_letters": True,
            "horizontal_spacing": 0.10,
            "vertical_spacing": 0.14,
        }

    def _projection_root(self, saved) -> str | None:
        """Resolve a styled revision to its authentic 2D projection, if any."""
        project = self._require_project()
        seen: set[str] = set()
        current = saved
        while current is not None and current.id not in seen:
            seen.add(current.id)
            if current.analysis_type == "projection":
                return current.id
            spec = current.result.settings.get("figure_spec", {})
            if spec.get("kind") != "styled_copy" or not spec.get("sources"):
                return None
            current = project.analyses.get(str(spec["sources"][0].get("analysis_id")))
        return None

    def _figure_for_appearance(self, saved, figure, appearance: dict[str, Any]):
        """Rebuild projection grouping from aligned working data; otherwise retain frozen traces."""
        projection_id = self._projection_root(saved)
        if not projection_id or appearance.get("color_by") is None:
            return figure
        source = projection_source_from_project(self._require_project(), projection_id)
        return build_projection_figure(
            source,
            FigureSpec(
                title=appearance.get("title") or "Semantic projection",
                point_size=float(appearance.get("marker_size", 10)),
                opacity=float(appearance.get("marker_opacity", 0.82)),
                color_by=str(appearance.get("color_by") or "none"),
                show_labels=bool(appearance.get("show_labels", False)),
            ),
        )

    def _saved_figure_response(
        self,
        saved,
        figure_name: str,
        figure,
        *,
        object_id: str | None = None,
        appearance: dict[str, Any] | None = None,
    ) -> SavedFigureResponse:
        payload = json.loads(pio.to_json(figure, validate=True, remove_uids=True))
        recorded_appearance = saved.result.settings.get("figure_spec", {}).get("appearance")
        defaults = SavedFigureAppearance().model_dump()
        recorded_values = {
            key: value for key, value in (recorded_appearance or {}).items() if value is not None
        }
        supplied_values = {
            key: value for key, value in (appearance or {}).items() if value is not None
        }
        resolved_appearance = {
            **defaults,
            **self._appearance_from_figure(figure),
            **recorded_values,
            **supplied_values,
        }
        projection_id = self._projection_root(saved)
        color_options = []
        if projection_id:
            linked = projection_source_from_project(self._require_project(), projection_id)
            keys = sorted({key for record in linked.records for key in record.metadata})
            for key in keys:
                values = [record.metadata.get(key) for record in linked.records]
                numeric = all(
                    value is None or isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in values
                )
                color_options.append(
                    {
                        "name": key,
                        "kind": "continuous" if numeric else "categorical",
                        "missing": sum(value is None for value in values),
                        "levels": len({str(value) for value in values if value is not None}),
                    }
                )
        reproduction = f'''"""Rebuild a pinned NLPsych figure revision from its safe project archive."""
from pathlib import Path
from nlpsych.figures import rebuild_figure, source_figure
from nlpsych.project_io import load_project_archive

project = load_project_archive(Path("project.nlpsych").read_bytes())
saved = project.analyses[{saved.id!r}]
# Stored Plotly is the faithful fallback if an upstream runtime source is absent.
# No model refit or unspecified in-session object is required.
try:
    figure = rebuild_figure(project, saved.result) if saved.analysis_type in {{"figure", "multipanel"}} else source_figure(project, saved.id, {figure_name!r})
except (KeyError, ValueError):
    figure = saved.result.figures[{figure_name!r}]
figure.write_json("nlpsych-figure.plotly.json")
figure.write_html("nlpsych-figure.html", include_plotlyjs=True)
'''
        return SavedFigureResponse(
            object_id=object_id or f"figure:{saved.id}:{figure_name}",
            analysis_id=saved.id,
            figure_name=figure_name,
            name=saved.name,
            figure=payload,
            appearance=resolved_appearance,
            provenance=json_safe(
                {
                    "source_data_hash": self._require_project().data_hash,
                    "analysis_type": saved.analysis_type,
                    "analysis_dependencies": saved.result.provenance.get(
                        "analysis_dependencies", []
                    ),
                    "figure_spec": saved.result.settings.get("figure_spec"),
                    "trace_hash": __import__("nlpsych.figures", fromlist=["trace_hash"]).trace_hash(
                        figure
                    ),
                    "projection_id": projection_id,
                    "color_options": color_options,
                    "effective_n": sum(
                        len(getattr(trace, "x", ()))
                        for trace in figure.data
                        if getattr(trace, "x", None) is not None
                    ),
                    "privacy_warning": "Interactive exports may contain row identifiers, hover text, predictions or source labels. They are not automatically deidentified.",
                    "static_export_formats": ["browser_png", "browser_svg"],
                    "static_export_unavailable": {
                        "pdf": "PDF requires an installed Plotly static renderer such as Kaleido; none is bundled."
                    },
                }
            ),
            reproduction_code=reproduction,
        )

    def saved_figure(self, object_id: str) -> SavedFigureResponse:
        saved, figure_name, figure = self._resolve_saved_figure(object_id)
        return self._saved_figure_response(saved, figure_name, figure, object_id=object_id)

    def preview_saved_figure(self, request: SavedFigurePreviewRequest) -> SavedFigureResponse:
        from nlpsych.figures import apply_appearance

        saved, figure_name, figure = self._resolve_saved_figure(request.object_id)
        appearance = request.appearance.model_dump()
        figure = self._figure_for_appearance(saved, figure, appearance)
        return self._saved_figure_response(
            saved,
            figure_name,
            apply_appearance(figure, appearance),
            object_id=request.object_id,
            appearance=appearance,
        )

    def save_figure_revision(self, request: SavedFigureRevisionRequest) -> AnalysisRunResponse:
        from nlpsych.figures import apply_appearance, trace_hash
        from nlpsych.shared import AnalysisResult, Diagnostic

        project = self._ensure_revision(request.expected_revision)
        source, figure_name, figure = self._resolve_saved_figure(request.object_id)
        appearance = request.appearance.model_dump()
        figure = self._figure_for_appearance(source, figure, appearance)
        styled = apply_appearance(figure, appearance)
        source_name = "__projection__" if request.object_id == FIGURE_ID else figure_name
        parent_revision = (
            int(source.result.settings.get("figure_revision", 0))
            if source.analysis_type in {"figure", "multipanel"}
            else 0
        )
        root_id = str(source.result.provenance.get("figure_revision_root_id", source.id))
        figure_spec = {
            "schema_version": 1,
            "kind": "styled_copy",
            "sources": [{"analysis_id": source.id, "figure_name": source_name}],
            "appearance": appearance,
        }
        if not request.intentional_fork:
            duplicate = next(
                (
                    item
                    for item in project.analyses.values()
                    if not item.stale
                    and item.analysis_type == "figure"
                    and item.result.settings.get("figure_spec") == figure_spec
                ),
                None,
            )
            if duplicate is not None:
                raise WebServiceError(
                    "figure_duplicate",
                    f"An identical saved figure revision already exists: {duplicate.name} ({duplicate.id}).",
                )
        result = AnalysisResult(
            "figure",
            inputs=source.result.inputs,
            settings={"figure_spec": figure_spec, "figure_revision": parent_revision + 1},
            results={
                "source_trace_hash": trace_hash(figure),
                "trace_hash": trace_hash(styled),
                "presentation_only_revision": True,
            },
            diagnostics=[
                Diagnostic(
                    "scientific_traces_unchanged",
                    "This revision changes layout presentation only; source trace values are unchanged.",
                    "success",
                )
            ],
            provenance={
                "analysis_dependencies": [source.id],
                "source_figure": {"analysis_id": source.id, "figure_name": source_name},
                "parent_figure_id": source.id
                if source.analysis_type in {"figure", "multipanel"}
                else None,
                "figure_revision_root_id": root_id,
                "source_data_hash": project.data_hash,
                "figure_schema_version": 1,
            },
            figures={"figure": styled},
        )
        try:
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError("figure_save_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(saved.result, analysis_id=saved.id)

    def compose_multipanel(self, request: MultipanelFigureRequest) -> AnalysisRunResponse:
        from nlpsych.figures import compose_figures, source_figure, trace_hash
        from nlpsych.shared import AnalysisResult, Diagnostic

        project = self._ensure_revision(request.expected_revision)
        references = [item.model_dump() for item in request.sources]
        try:
            figures = [
                source_figure(project, item["analysis_id"], item["figure_name"])
                for item in references
            ]
            appearance = request.appearance.model_dump()
            combined = compose_figures(
                figures,
                [item["label"] for item in references],
                columns=request.columns,
                appearance=appearance,
            )
            dependencies = list(dict.fromkeys(item["analysis_id"] for item in references))
            inputs = tuple(
                dict.fromkeys(
                    name
                    for identifier in dependencies
                    for name in project.analyses[identifier].result.inputs
                )
            )
            result = AnalysisResult(
                "multipanel",
                inputs=inputs,
                settings={
                    "figure_spec": {
                        "schema_version": 1,
                        "kind": "multipanel",
                        "sources": references,
                        "columns": request.columns,
                        "appearance": appearance,
                    }
                },
                results={
                    "panels": len(figures),
                    "columns": min(request.columns, len(figures)),
                    "rows": int(np.ceil(len(figures) / min(request.columns, len(figures)))),
                    "source_trace_hashes": [trace_hash(figure) for figure in figures],
                    "trace_hash": trace_hash(combined),
                },
                diagnostics=[
                    Diagnostic(
                        "multipanel_compatibility",
                        "Compatible Plotly xy traces were copied without recomputing scientific values.",
                        "success",
                    )
                ],
                provenance={
                    "analysis_dependencies": dependencies,
                    "source_figures": references,
                    "source_data_hash": project.data_hash,
                    "figure_schema_version": 1,
                },
                figures={"figure": combined},
            )
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "multipanel_invalid", str(error), field_errors={"sources": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(saved.result, analysis_id=saved.id)

    def preview_multipanel(self, request: MultipanelFigureRequest) -> SavedFigureResponse:
        """Build a non-mutating Python multipanel preview from frozen saved sources."""
        from nlpsych.figures import compose_figures, source_figure, trace_hash

        project = self._ensure_revision(request.expected_revision)
        references = [item.model_dump() for item in request.sources]
        try:
            figures = [
                source_figure(project, item["analysis_id"], item["figure_name"])
                for item in references
            ]
            combined = compose_figures(
                figures,
                [item["label"] for item in references],
                columns=request.columns,
                appearance=request.appearance.model_dump(),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "multipanel_invalid", str(error), field_errors={"sources": str(error)}
            ) from error
        payload = json.loads(pio.to_json(combined, validate=True, remove_uids=True))
        return SavedFigureResponse(
            object_id="preview:multipanel",
            analysis_id="",
            figure_name="figure",
            name=request.name,
            figure=payload,
            appearance={**SavedFigureAppearance().model_dump(), **request.appearance.model_dump()},
            provenance=json_safe(
                {
                    "analysis_type": "multipanel_preview",
                    "source_data_hash": project.data_hash,
                    "source_figures": references,
                    "source_trace_hashes": [trace_hash(item) for item in figures],
                    "trace_hash": trace_hash(combined),
                    "panels": len(figures),
                    "columns": min(request.columns, len(figures)),
                    "non_mutating": True,
                    "privacy_warning": "Interactive exports may contain row identifiers, hover text, predictions or source labels. They are not automatically deidentified.",
                }
            ),
            reproduction_code="""# Save this multipanel first to download a project-pinned reconstruction recipe.\n""",
        )

    def saved_figure_html(
        self, object_id: str, appearance: SavedFigureAppearance | None = None
    ) -> str:
        from nlpsych.figures import apply_appearance

        saved, _, figure = self._resolve_saved_figure(object_id)
        if appearance is not None:
            values = appearance.model_dump()
            figure = apply_appearance(self._figure_for_appearance(saved, figure, values), values)
        return pio.to_html(figure, full_html=True, include_plotlyjs=True, validate=True)

    def _resolve_report(self, report_id: str):
        project = self._require_project()
        saved = project.analyses.get(report_id)
        if saved is None or saved.analysis_type != "report" or saved.stale:
            raise WebServiceError(
                "report_not_found", "Choose a current saved report composition.", status_code=404
            )
        return saved

    def _report_response(self, saved) -> ReportResponse:
        from nlpsych.reporting import (
            block_statuses,
            eligible_analyses,
            export_disclosure,
            render_composed_html,
            render_composed_markdown,
        )

        project = self._require_project()
        result = saved.result
        return ReportResponse(
            report_id=saved.id,
            name=saved.name,
            report_revision=int(result.settings.get("report_revision", 1)),
            project_revision=project.revision,
            analysis_ids=list(result.settings.get("selected_analysis_ids", [])),
            blocks=block_statuses(project, result.settings.get("blocks", [])),
            researcher_note=str(result.settings.get("researcher_note", "")),
            html=render_composed_html(project, result),
            markdown=render_composed_markdown(project, result),
            disclosure=export_disclosure(project, result, include_data=False),
            eligible_analyses=[
                {
                    "id": entry.id,
                    "name": entry.name,
                    "analysis_type": entry.analysis_type,
                    "figures": list(entry.result.figures),
                    "created_at": entry.created_at,
                }
                for entry in eligible_analyses(project)
            ],
        )

    def create_report(self, request: ReportCreateRequest) -> ReportResponse:
        from nlpsych.reporting import default_blocks, make_report_result

        project = self._ensure_revision(request.expected_revision)
        try:
            blocks = default_blocks(project, request.analysis_ids)
            result = make_report_result(
                project,
                analysis_ids=request.analysis_ids,
                blocks=blocks,
                researcher_note=request.researcher_note,
            )
            result.settings["report_revision"] = 1
            saved = project.save_analysis(result, request.name)
            saved.include_in_report = False
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "report_invalid", str(error), field_errors={"analysis_ids": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._report_response(saved)

    def report(self, report_id: str) -> ReportResponse:
        return self._report_response(self._resolve_report(report_id))

    def revise_report(self, request: ReportRevisionRequest) -> ReportResponse:
        from nlpsych.reporting import make_report_result

        project = self._ensure_revision(request.expected_revision)
        previous = self._resolve_report(request.report_id)
        requested_blocks = [block.model_dump() for block in request.blocks]
        selected = list(
            dict.fromkeys(
                [
                    *previous.result.settings.get("selected_analysis_ids", []),
                    *(block["source_id"] for block in requested_blocks),
                ]
            )
        )
        try:
            result = make_report_result(
                project,
                analysis_ids=selected,
                blocks=requested_blocks,
                researcher_note=request.researcher_note,
                parent_report_id=previous.id,
            )
            result.settings["report_revision"] = (
                int(previous.result.settings.get("report_revision", 1)) + 1
            )
            saved = project.save_analysis(result, request.name)
            saved.include_in_report = False
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "report_revision_invalid", str(error), field_errors={"blocks": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._report_response(saved)

    def preview_report(self, report_id: str, blocks, researcher_note: str) -> ReportResponse:
        """Render an edited composition without saving or mutating scientific state."""
        from nlpsych.reporting import make_report_result

        previous = self._resolve_report(report_id)
        requested = [block.model_dump() for block in blocks]
        selected = list(
            dict.fromkeys(
                [
                    *previous.result.settings.get("selected_analysis_ids", []),
                    *(block["source_id"] for block in requested),
                ]
            )
        )
        try:
            result = make_report_result(
                self._require_project(),
                analysis_ids=selected,
                blocks=requested,
                researcher_note=researcher_note,
                parent_report_id=previous.id,
            )
            result.settings["report_revision"] = int(
                previous.result.settings.get("report_revision", 1)
            )
            transient = deepcopy(previous)
            transient.result = result
            return self._report_response(transient)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "report_preview_invalid", str(error), field_errors={"blocks": str(error)}
            ) from error

    def export_report(
        self,
        report_id: str,
        export_format: str,
        *,
        include_data: bool = False,
        omit_sensitive: bool = False,
    ) -> tuple[str, bytes, str]:
        from nlpsych.reporting import (
            build_composed_bundle,
            render_composed_html,
            render_composed_markdown,
        )

        project = self._require_project()
        saved = self._resolve_report(report_id)
        stem = _safe_filename(saved.name.lower().replace(" ", "-"), "nlpsych-report")
        if export_format == "html":
            return (
                f"{stem}.html",
                render_composed_html(project, saved.result).encode("utf-8"),
                "text/html",
            )
        if export_format == "markdown":
            return (
                f"{stem}.md",
                render_composed_markdown(project, saved.result).encode("utf-8"),
                "text/markdown",
            )
        if export_format == "bundle":
            return (
                f"{stem}-reproducibility.zip",
                build_composed_bundle(
                    project, saved.result, include_data=include_data, omit_sensitive=omit_sensitive
                ),
                "application/zip",
            )
        raise WebServiceError("report_export_invalid", "Choose HTML, Markdown or bundle export.")

    def _objects(self) -> list[ProjectObject]:
        project = self._require_project()
        records = objects_from_project(project, project_id=self._project_id())
        if self._source is not None:
            records.append(
                {
                    "id": FIGURE_ID,
                    "kind": "figure",
                    "name": "Projection map",
                    "description": "Python-generated Plotly view of the saved projection",
                    "status": "prepared_demo" if self._synthetic else "saved",
                    "parent_id": self._source.source_projection_id,
                    "parent_ids": [self._source.source_projection_id],
                    "search_text": "projection map plotly figure",
                    "revision": project.revision,
                    "analysis_type": "figure",
                }
            )
        return [ProjectObject.model_validate(record) for record in records]

    def project(self) -> ProjectResponse:
        project = self._require_project()
        text_fields = [
            TextField(id=name, label=name.replace("_", " ").title())
            for name in project.text_columns
        ]
        return ProjectResponse(
            id=self._project_id(),
            name=project.name,
            description="Active local NLPsych project backed by the Python ProjectState.",
            synthetic=self._synthetic,
            source_label=(
                "Synthetic example · local Python objects"
                if self._synthetic
                else "Local research project · data remain on this machine"
            ),
            default_object_id="dataset:source",
            text_fields=text_fields,
            objects=self._objects(),
            revision=project.revision,
            data_hash=project.data_hash,
            dataset_name=project.dataset_name,
            dirty=self._dirty,
            workspace=self.portable_workspace(),
        )

    def observations(
        self,
        *,
        offset: int = 0,
        limit: int = 100,
        search: str = "",
        sort_by: str = "",
        sort_direction: str = "asc",
        selected_field: str = "",
        filters: dict[str, tuple[str, str]] | None = None,
    ) -> ObservationsResponse:
        project = self._require_project()
        frame = project.frame
        text_fields = project.text_columns
        coordinates: dict[str, tuple[float, float]] = {}
        if self._source is not None:
            coordinates = {record.id: (record.x, record.y) for record in self._source.records}
        scoped = frame.copy()
        scoped["__nlpsych_row_position__"] = np.arange(len(scoped))
        applied_filters: dict[str, str] = {}
        for scope, (column, value) in (filters or {}).items():
            if not column or value == "":
                continue
            if column not in frame:
                raise WebServiceError(
                    "observation_filter_invalid", f"Unknown {scope} filter variable: {column}"
                )
            mask = (
                scoped[column].isna()
                if value == "__missing__"
                else scoped[column].map(lambda item: "" if pd.isna(item) else str(item)).eq(value)
            )
            scoped = scoped.loc[mask]
            applied_filters[scope] = f"{column}={value}"
        needle = search.strip().casefold()
        if needle:
            searchable = list(
                dict.fromkeys(
                    [
                        *text_fields,
                        *[
                            name
                            for name, role in project.roles.items()
                            if role.role in {"identifier", "group", "categorical"}
                        ],
                    ]
                )
            )
            matches = pd.Series(
                scoped.index.map(lambda item: needle in str(item).casefold()), index=scoped.index
            )
            for column in searchable:
                matches |= (
                    scoped[column]
                    .fillna("")
                    .astype(str)
                    .str.casefold()
                    .str.contains(needle, regex=False)
                )
            scoped = scoped.loc[matches]
            applied_filters["search"] = search.strip()
        if sort_by:
            if sort_by not in frame:
                raise WebServiceError(
                    "observation_sort_invalid", f"Unknown sort variable: {sort_by}"
                )
            scoped = scoped.sort_values(
                [sort_by, "__nlpsych_row_position__"],
                ascending=[sort_direction == "asc", True],
                na_position="last",
                kind="stable",
            )
        else:
            scoped = scoped.sort_values("__nlpsych_row_position__", kind="stable")
        filtered_total = len(scoped)
        participant_field = next(
            (
                name
                for name, role in project.roles.items()
                if role.role in {"identifier", "group"}
                and re.search(r"participant|subject|person", name, re.I)
            ),
            next((name for name, role in project.roles.items() if role.role == "identifier"), None),
        )
        distinct_participants = (
            int(scoped[participant_field].nunique(dropna=True))
            if participant_field in scoped
            else None
        )
        selected = scoped.iloc[offset : offset + limit]
        rows: list[Observation] = []
        metadata_columns = list(
            dict.fromkeys(
                [
                    *[
                        name
                        for name, role in project.roles.items()
                        if role.role in {"identifier", "group", "categorical"}
                    ],
                    selected_field,
                    *[name for name in frame.columns if name not in text_fields],
                ]
            )
        )
        metadata_columns = [
            name for name in metadata_columns if name and name in frame and name not in text_fields
        ]
        from .adapters import canonical_observation_id

        index_is_unique = frame.index.is_unique
        for index, row in selected.iterrows():
            position = int(row["__nlpsych_row_position__"])
            identifier = canonical_observation_id(index)
            if not index_is_unique:
                identifier = f"{identifier}:position:{position}"
            xy = coordinates.get(identifier)
            texts = {field: "" if pd.isna(row[field]) else str(row[field]) for field in text_fields}
            metadata: dict[str, Any] = {}
            for field in metadata_columns:
                value = row[field]
                if pd.isna(value):
                    metadata[field] = None
                elif hasattr(value, "item"):
                    metadata[field] = value.item()
                else:
                    metadata[field] = value
            rows.append(
                Observation(
                    id=identifier,
                    source_index=str(index),
                    texts=texts,
                    metadata=metadata,
                    x=xy[0] if xy else None,
                    y=xy[1] if xy else None,
                )
            )
        return ObservationsResponse(
            project_id=self._project_id(),
            projection_id=self._source.source_projection_id if self._source else None,
            synthetic=self._synthetic,
            total=len(frame),
            filtered_total=filtered_total,
            distinct_participants=distinct_participants,
            participant_field=participant_field,
            offset=offset,
            limit=limit,
            sort_by=sort_by,
            sort_direction=sort_direction,
            applied_filters=applied_filters,
            text_fields=[
                TextField(id=name, label=name.replace("_", " ").title()) for name in text_fields
            ],
            observations=rows,
        )

    def object_detail(self, object_id: str) -> ObjectDetailResponse:
        project = self._require_project()
        indexed = {item.id: item for item in self._objects()}
        try:
            item = indexed[object_id]
        except KeyError as error:
            raise WebServiceError(
                "object_not_found", "That project object does not exist.", status_code=404
            ) from error
        analysis_type = item.kind
        summary: dict[str, Any] = {}
        settings: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        runtime_limitation: str | None = None
        if item.kind == "dataset":
            assert project.dataset is not None
            summary = {
                "rows": len(project.dataset),
                "source_variables": len(project.dataset.columns),
                "working_variables": len(project.frame.columns),
                "audit_diagnostics": len(project.audit.diagnostics) if project.audit else 0,
                "data_hash": project.data_hash,
            }
        elif object_id.startswith("variable:"):
            from urllib.parse import unquote

            name = unquote(object_id.split(":", 1)[1])
            series = project.dataset[name]
            role = project.roles.get(name)
            summary = {
                "role": role.role if role else "unknown",
                "detected_role": role.detected_role if role else "unknown",
                "dtype": str(series.dtype),
                "non_missing": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "sample": [
                    None if pd.isna(value) else str(value)[:240] for value in series.head(8)
                ],
            }
        elif object_id.startswith("derived:"):
            from urllib.parse import unquote

            name = unquote(object_id.split(":", 1)[1])
            variable = project.derived_variables[name]
            summary = safe_summary(variable.values)
            settings = json_safe(variable.definition)
            provenance = {"inputs": list(variable.inputs), "kind": variable.kind}
        elif object_id.startswith("scale:"):
            from urllib.parse import unquote

            name = unquote(object_id.split(":", 1)[1])
            settings = json_safe(project.scale_specs[name])
            summary = {"items": len(project.scale_specs[name].get("items", ()))}
        elif object_id == FIGURE_ID and self._source is not None:
            summary = {"observation_count": len(self._source.records), "presentation_only": True}
            provenance = json_safe(self._provenance().model_dump())
        elif object_id.startswith("figure:"):
            _, analysis_id, figure_name = object_id.split(":", 2)
            from urllib.parse import unquote

            figure = project.analyses[analysis_id].result.figures[unquote(figure_name)]
            summary = safe_summary(figure)
            provenance = {"analysis_id": analysis_id}
        elif object_id in project.analyses:
            saved = project.analyses[object_id]
            analysis_type = saved.analysis_type
            summary = {
                "analysis_type": saved.analysis_type,
                "inputs": list(saved.result.inputs),
                "stale": saved.stale,
                "stale_reason": saved.stale_reason,
                "results": {
                    name: safe_summary(value) for name, value in saved.result.results.items()
                },
                "tables": {
                    name: safe_summary(value) for name, value in saved.result.tables.items()
                },
                "figures": list(saved.result.figures),
                "created_at": saved.created_at,
            }
            if saved.analysis_type in {
                "scale_scoring",
                "reliability",
                "factor_assessment",
                "efa",
                "structure",
                "structure_stability",
                "prediction",
                "prediction_experiment",
            }:
                summary["table_previews"] = {
                    name: self._table_preview(table) for name, table in saved.result.tables.items()
                }
            settings = json_safe(saved.result.settings)
            provenance = json_safe(saved.result.provenance)
            if saved.result.provenance.get("project_archive_runtime_omissions"):
                runtime_limitation = (
                    "Runtime-only fitted objects were intentionally omitted from the safe project archive. "
                    "Stored tables and figures remain inspectable; model-dependent continuation requires a rerun."
                )
        dependencies = [indexed[parent] for parent in item.parent_ids if parent in indexed]
        related_ids = list(
            dict.fromkeys(
                [
                    *item.parent_ids,
                    *[
                        candidate.id
                        for candidate in indexed.values()
                        if object_id in candidate.parent_ids
                    ],
                ]
            )
        )
        if object_id in project.analyses:
            experiment_id = project.analyses[object_id].result.provenance.get("experiment_id")
            if experiment_id:
                related_ids.extend(
                    [
                        experiment_id,
                        *[
                            identifier
                            for identifier, candidate in project.analyses.items()
                            if candidate.result.provenance.get("experiment_id") == experiment_id
                        ],
                    ]
                )
        related = [
            indexed[identifier]
            for identifier in dict.fromkeys(related_ids)
            if identifier != object_id and identifier in indexed
        ]
        view = self._object_view(object_id, item, analysis_type, related, runtime_limitation)
        return ObjectDetailResponse(
            object=item,
            analysis_type=analysis_type,
            view=view,
            summary=summary,
            settings=settings,
            provenance=provenance,
            dependencies=dependencies,
            runtime_limitation=runtime_limitation,
        )

    def _object_view(
        self,
        object_id: str,
        item: ProjectObject,
        analysis_type: str,
        related: list[ProjectObject],
        runtime_limitation: str | None,
    ) -> ObjectViewPayload:
        """Build a bounded, read-only scientific view from the selected saved object."""
        project = self._require_project()
        metrics: list[ObjectMetric] = []
        sections: list[ObjectViewSection] = []
        tables = {}
        figure = None
        figures = {}
        notices = [runtime_limitation] if runtime_limitation else []
        purposes = {
            "dataset": "Source and working-data coverage",
            "variable": "Variable metadata, coverage, and lineage",
            "scale_spec": "Questionnaire scoring specification",
            "representation": "Saved numerical representation of source text",
            "projection": "Exact saved low-dimensional projection",
            "representation_comparison": "Aligned descriptive comparison of saved high-dimensional representations",
            "prediction_experiment": "Multi-outcome predictive experiment overview",
            "prediction": "Outcome-specific cross-validated prediction result",
            "scale_scoring": "Saved scale-scoring execution",
            "reliability": "Saved internal-consistency analysis",
            "factor_assessment": "Saved dimensionality assessment",
            "efa": "Saved exploratory factor analysis",
            "structure": "Saved exploratory structure result",
            "structure_stability": "Saved structure-stability assessment",
            "structure_comparison": "Identity-aligned comparison of two saved topic solutions",
        }
        view_type = (
            analysis_type
            if analysis_type
            in {
                "representation",
                "projection",
                "prediction_experiment",
                "prediction",
                "scale_scoring",
                "reliability",
                "factor_assessment",
                "efa",
                "structure",
            }
            else (
                "dataset"
                if item.kind == "dataset"
                else "scale_spec"
                if item.kind == "scale_spec"
                else "variable"
                if item.kind in {"variable", "text_field", "derived_variable"}
                else "fallback"
            )
        )
        if analysis_type == "representation_comparison":
            view_type = "representation_comparison"
        elif analysis_type == "projection_robustness":
            view_type = "projection"
        elif analysis_type in {"structure_stability", "structure_comparison"}:
            view_type = "structure"

        if item.kind == "dataset":
            assert project.dataset is not None
            metrics = [
                ObjectMetric(label="Rows", value=len(project.dataset)),
                ObjectMetric(label="Source variables", value=len(project.dataset.columns)),
                ObjectMetric(label="Working variables", value=len(project.frame.columns)),
            ]
            sections.append(
                ObjectViewSection(
                    title="Data identity",
                    items=[
                        f"Source file: {project.dataset_name or 'in-memory dataset'}",
                        f"Immutable source hash: {project.data_hash}",
                    ],
                )
            )
        elif object_id.startswith(("variable:", "derived:")):
            from urllib.parse import unquote

            name = unquote(object_id.split(":", 1)[1])
            series = project.frame[name]
            metrics = [
                ObjectMetric(label="Non-missing", value=int(series.notna().sum())),
                ObjectMetric(label="Missing", value=int(series.isna().sum())),
                ObjectMetric(label="Unique", value=int(series.nunique(dropna=True))),
            ]
            lineage = (
                list(project.derived_variables[name].inputs)
                if name in project.derived_variables
                else [project.dataset_name]
            )
            sections.append(
                ObjectViewSection(
                    title="Variable definition",
                    items=[
                        f"Data type: {series.dtype}",
                        f"Lineage: {', '.join(lineage)}",
                        "Values are summarized; participant-level arrays are not included in this view.",
                    ],
                )
            )
        elif object_id.startswith("scale:"):
            from urllib.parse import unquote

            spec = project.scale_specs[unquote(object_id.split(":", 1)[1])]
            items = list(spec.get("items", ()))
            reverse = list(spec.get("reverse_items", ()))
            metrics = [
                ObjectMetric(label="Items", value=len(items)),
                ObjectMetric(label="Reverse-keyed", value=len(reverse)),
                ObjectMetric(label="Scoring", value=str(spec.get("scoring", "mean"))),
            ]
            sections.append(
                ObjectViewSection(
                    title="Scoring rules",
                    items=[
                        f"Items: {', '.join(items)}",
                        f"Reverse-keyed: {', '.join(reverse) or 'None'}",
                        f"Allowed range: {spec.get('minimum', '—')} to {spec.get('maximum', '—')}",
                        f"Maximum missing fraction: {spec.get('max_missing_fraction', 0)}; prorate: {bool(spec.get('prorate', False))}",
                    ],
                )
            )
        elif object_id in project.analyses:
            saved = project.analyses[object_id]
            result = saved.result
            figures = {
                name: json.loads(pio.to_json(value, validate=True, remove_uids=True))
                for name, value in result.figures.items()
            }
            if analysis_type == "prediction" and "permutation_null" not in figures:
                recovered = self._permutation_figure(
                    result, str(result.provenance.get("outcome", saved.name))
                )
                if recovered is not None:
                    figures["permutation_null"] = json.loads(
                        pio.to_json(recovered, validate=True, remove_uids=True)
                    )
            tables = {name: self._table_preview(table) for name, table in result.tables.items()}
            diagnostics = [getattr(value, "message", str(value)) for value in result.diagnostics]
            if diagnostics and analysis_type != "representation_comparison":
                sections.append(
                    ObjectViewSection(
                        title="Diagnostics and interpretation limits", items=diagnostics
                    )
                )
            settings = result.settings
            if analysis_type == "representation":
                shape = np.shape(result.results.get("embeddings", ()))
                metrics = [
                    ObjectMetric(label="Observations", value=int(shape[0]) if shape else 0),
                    ObjectMetric(label="Dimensions", value=int(shape[1]) if len(shape) > 1 else 0),
                    ObjectMetric(
                        label="Model",
                        value=str(settings.get("model", settings.get("model_name", "unspecified"))),
                    ),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Preparation",
                        items=[
                            f"Source fields: {', '.join(result.inputs)}",
                            f"Strategy: {settings.get('strategy', 'prepared fixture')}; normalized: {settings.get('normalize', 'not recorded')}",
                            f"Verification: {result.provenance.get('verification_status', 'saved legacy result')}",
                            f"Eligible coverage: {result.provenance.get('n_documents', shape[0] if shape else 0)} documents; excluded blank/missing cells: {result.provenance.get('excluded_text_cells', 'not recorded')}",
                            "The embedding matrix and source narratives are intentionally omitted from this bounded viewer.",
                        ],
                    )
                )
            elif analysis_type == "representation_comparison":
                comparison = result.tables.get("comparisons")
                coverage = result.tables.get("coverage")
                row = comparison.iloc[0] if comparison is not None and len(comparison) else None
                shared = int(result.provenance.get("common_rows") or 0)
                sampled = len(result.provenance.get("sample_identities", ()))
                neighbors = int(settings.get("n_neighbors") or 0)
                rsa = (
                    float(row.get("similarity_spearman_rsa", np.nan)) if row is not None else np.nan
                )
                overlap = float(row.get("neighbor_overlap", np.nan)) if row is not None else np.nan
                disparity = (
                    float(row.get("procrustes_disparity", np.nan)) if row is not None else np.nan
                )
                chance_overlap = min(1.0, neighbors / max(1, sampled - 1)) if sampled else np.nan
                adjusted_overlap = (
                    (overlap - chance_overlap) / max(1e-12, 1 - chance_overlap)
                    if np.isfinite(overlap) and np.isfinite(chance_overlap) and chance_overlap < 1
                    else np.nan
                )

                if np.isfinite(rsa):
                    global_label = (
                        "very strong"
                        if rsa >= 0.85
                        else "strong"
                        if rsa >= 0.70
                        else "moderate"
                        if rsa >= 0.50
                        else "limited"
                        if rsa >= 0.30
                        else "weak"
                    )
                    global_text = (
                        f"Global semantic geometry showed {global_label} descriptive agreement "
                        f"(rank-order similarity, Spearman RSA = {rsa:.2f}). This asks whether document pairs "
                        "that are relatively similar under one model tend to remain relatively similar under the other."
                    )
                else:
                    global_label = "unavailable"
                    global_text = "Global rank-order agreement was undefined, usually because at least one representation had constant pairwise relations."

                if np.isfinite(overlap):
                    local_label = (
                        "high"
                        if adjusted_overlap >= 0.65
                        else "moderate"
                        if adjusted_overlap >= 0.40
                        else "partial"
                        if adjusted_overlap >= 0.20
                        else "limited"
                    )
                    local_text = (
                        f"The models retained {overlap:.0%} of each document's {neighbors} nearest neighbors on average. "
                        f"For context, unrelated neighbor sets of this size would overlap by roughly {chance_overlap:.0%}; "
                        f"the observed local agreement is therefore {local_label} in this preliminary descriptive guide."
                    )
                else:
                    local_label = "unavailable"
                    local_text = "Local nearest-neighbor agreement could not be computed for this comparison."

                if np.isfinite(rsa) and np.isfinite(adjusted_overlap):
                    if rsa >= 0.70 and adjusted_overlap >= 0.40:
                        synthesis = "Broad geometry and local neighborhoods both converge, so these representations provide a comparatively consistent first view of this corpus."
                    elif rsa >= 0.70:
                        synthesis = "Broad corpus organization is more consistent than exact nearest-neighbor choices; fine-grained document matches remain model-sensitive."
                    elif adjusted_overlap >= 0.40:
                        synthesis = "Immediate document neighborhoods are more stable than the corpus-wide ordering of similarities; global conclusions remain model-sensitive."
                    else:
                        synthesis = "Both broad geometry and local neighborhoods change meaningfully across models; model choice should be treated as a substantive sensitivity factor."
                else:
                    synthesis = "At least one primary agreement metric is unavailable, so this comparison should be interpreted from the technical results with particular caution."

                coverage_items = []
                if coverage is not None and len(coverage):
                    excluded = int(
                        pd.to_numeric(coverage["excluded_from_intersection"], errors="coerce")
                        .fillna(0)
                        .max()
                    )
                    coverage_items.append(
                        f"The comparison used {sampled} sampled documents from {shared} exact shared document identities. "
                        + (
                            f"Up to {excluded} documents from an input were outside the shared intersection."
                            if excluded
                            else "Neither input lost documents at the identity-alignment step."
                        )
                    )
                    if "strategy" in coverage:
                        strategies = [
                            str(value).replace("_", " ") for value in coverage["strategy"].tolist()
                        ]
                        coverage_items.append(
                            f"Recorded long-text handling: {'; '.join(strategies)}."
                        )

                metrics = [
                    ObjectMetric(
                        label="Global geometry",
                        value=round(rsa, 3) if np.isfinite(rsa) else None,
                        note=f"{global_label.title()} · Spearman RSA; higher means more alike",
                    ),
                    ObjectMetric(
                        label="Shared neighbors",
                        value=round(overlap, 3) if np.isfinite(overlap) else None,
                        note=f"{local_label.title()} · k={neighbors}; random baseline ≈ {chance_overlap:.2f}"
                        if np.isfinite(chance_overlap)
                        else local_label.title(),
                    ),
                    ObjectMetric(
                        label="Compared documents",
                        value=sampled,
                        note=f"Drawn from {shared} exact shared identities",
                    ),
                    ObjectMetric(
                        label="2D disparity",
                        value=round(disparity, 3) if np.isfinite(disparity) else None,
                        note="Lower means more alike; visualization aid only",
                    ),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Preliminary interpretation",
                        description="A cautious, rule-based reading of the saved descriptive metrics—not a statistical test or a final substantive conclusion.",
                        items=[global_text, local_text, synthesis],
                    )
                )
                sections.append(
                    ObjectViewSection(
                        title="Coverage and comparability",
                        items=[
                            *coverage_items,
                            "Use downstream sensitivity analyses to determine whether a scientific conclusion—not just representation geometry—changes across models.",
                        ],
                    )
                )
                sections.append(
                    ObjectViewSection(
                        title="About the aligned 2D view",
                        items=[
                            (
                                f"The Procrustes disparity is {disparity:.3f}; lower values indicate more similar aligned PCA views. "
                                if np.isfinite(disparity)
                                else "The 2D alignment metric is unavailable. "
                            )
                            + "This display retains only two PCA dimensions and must not override the high-dimensional metrics above.",
                        ],
                    )
                )
                if diagnostics:
                    sections.append(ObjectViewSection(title="Technical limits", items=diagnostics))
                if figures:
                    figure = figures.get("aligned_projection", next(iter(figures.values())))
            elif analysis_type in {"projection", "projection_robustness"}:
                coords = result.results.get("coordinates")
                shape = np.shape(coords)
                metrics = [
                    ObjectMetric(label="Method", value=str(settings.get("method", analysis_type))),
                    ObjectMetric(
                        label="Dimensions",
                        value=int(shape[1])
                        if len(shape) > 1
                        else int(settings.get("dimensions", 0)),
                    ),
                    ObjectMetric(label="Observations", value=int(shape[0]) if shape else 0),
                    ObjectMetric(label="Seed", value=settings.get("seed")),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Saved projection settings",
                        items=[
                            f"Source representation: {result.provenance.get('source_representation_id', 'not recorded')}",
                            f"Distance/diagnostic metric: {settings.get('diagnostic_metric', settings.get('metric', 'not recorded'))}",
                            "This view renders stored coordinates only; opening it does not refit the projection.",
                        ],
                    )
                )
                if (
                    analysis_type == "projection"
                    and settings.get("method") == "pca"
                    and "explained_variance" in result.tables
                ):
                    import plotly.graph_objects as go

                    variance = result.tables["explained_variance"]
                    scree = go.Figure()
                    scree.add_bar(
                        x=variance["component"],
                        y=variance["explained_variance"],
                        name="Per-component variance",
                    )
                    scree.add_scatter(
                        x=variance["component"],
                        y=variance["cumulative_variance"],
                        name="Cumulative variance",
                        mode="lines+markers",
                        yaxis="y2",
                    )
                    scree.update_layout(
                        title={"text": "PCA variance retained", "x": 0.02},
                        template="plotly_white",
                        height=360,
                        xaxis_title="Principal component",
                        yaxis={"title": "Explained variance", "tickformat": ".0%"},
                        yaxis2={
                            "title": "Cumulative",
                            "overlaying": "y",
                            "side": "right",
                            "range": [0, 1.02],
                            "tickformat": ".0%",
                        },
                        legend={"orientation": "h", "y": 1.12},
                        margin={"l": 58, "r": 58, "t": 76, "b": 50},
                    )
                    figures["pca_scree"] = json.loads(
                        pio.to_json(scree, validate=True, remove_uids=True)
                    )
                    sections.append(
                        ObjectViewSection(
                            title="PCA variance scope",
                            items=[
                                "Explained variance is variance across embedding dimensions after centering; it is not variance in words, outcomes, or a psychological construct.",
                                "The scree and cumulative curve are rendered from stored fit diagnostics. Opening this view does not refit PCA.",
                            ],
                        )
                    )
                try:
                    selected_source = projection_source_from_project(project, object_id)
                    figure = json.loads(
                        pio.to_json(
                            build_projection_figure(
                                selected_source,
                                FigureSpec(title=f"{saved.name} · saved coordinates"),
                            ),
                            validate=True,
                            remove_uids=True,
                        )
                    )
                except (KeyError, TypeError, ValueError):
                    if shape and len(shape) == 2 and shape[1] == 3:
                        try:
                            import plotly.graph_objects as go

                            representation_id = result.provenance["source_representation_id"]
                            source_result = project.analyses[representation_id].result
                            metadata = source_result.results["metadata"].reset_index(drop=True)
                            texts = source_result.results.get("texts", [""] * len(coords))
                            chart = go.Figure(
                                go.Scatter3d(
                                    x=coords[:, 0],
                                    y=coords[:, 1],
                                    z=coords[:, 2],
                                    mode="markers",
                                    marker={"size": 5, "opacity": 0.8, "color": "#6476e8"},
                                    customdata=[
                                        [str(row["source_column"]), str(row["index"])]
                                        for _, row in metadata.iterrows()
                                    ],
                                    hovertext=[
                                        f"<b>{metadata.iloc[i]['index']}</b><br>{str(text)[:140]}"
                                        for i, text in enumerate(texts)
                                    ],
                                    hovertemplate="%{hovertext}<extra>Saved 3D projection</extra>",
                                )
                            )
                            chart.update_layout(
                                title={"text": f"{saved.name} · saved 3D coordinates", "x": 0.02},
                                template="plotly_white",
                                margin={"l": 8, "r": 8, "t": 58, "b": 8},
                            )
                            figure = json.loads(pio.to_json(chart, validate=True, remove_uids=True))
                        except (KeyError, TypeError, ValueError, IndexError):
                            notices.append(
                                "Stored 3D coordinates could not be safely aligned to source rows; no map is shown."
                            )
                    else:
                        notices.append(
                            "Stored coordinates could not be safely aligned to source rows; no map is shown."
                        )
            elif analysis_type in {"prediction", "prediction_experiment"}:
                validation = str(
                    result.results.get(
                        "validation_scope", settings.get("validation_scope", "cross-validation")
                    )
                )
                metrics = [
                    ObjectMetric(
                        label="Outcomes", value=int(result.results.get("outcomes_completed", 1))
                    ),
                    ObjectMetric(label="Task", value=str(settings.get("task", "multiple"))),
                    ObjectMetric(
                        label="Validation",
                        value=str(settings.get("validation_scheme", "cross-validation")),
                    ),
                ]
                final_test_note = (
                    "A protected dataset-internal test was evaluated after development-only selection; this is not external transportability evidence."
                    if "protected internal test" in validation
                    else "No separate untouched final test set is claimed."
                )
                sections.append(
                    ObjectViewSection(
                        title="Validation scope",
                        items=[
                            validation,
                            final_test_note,
                            "Repeat variation is descriptive; no confidence intervals or p-values are inferred unless explicitly stored.",
                        ],
                    )
                )
                if analysis_type == "prediction" and result.figures:
                    preferred = (
                        "observed_vs_predicted"
                        if settings.get("task") == "regression"
                        else "confusion_matrix"
                    )
                    figure = figures.get(preferred, next(iter(figures.values())))
                if self._synthetic:
                    notices.append(
                        "Prepared synthetic fixture: repeated observations originate from 16 base individuals. "
                        "Non-grouped cross-validation demonstrates software behavior, not out-of-person generalization."
                    )
            elif analysis_type == "scale_scoring":
                metrics = [
                    ObjectMetric(label="Rows", value=int(result.results.get("n_rows", 0))),
                    ObjectMetric(
                        label="Scored outputs", value=len(result.results.get("n_scored", {}))
                    ),
                    ObjectMetric(label="Rule", value=str(settings.get("scoring", "mean"))),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Applied rules",
                        items=[
                            f"Items: {', '.join(result.inputs)}",
                            f"Reverse-keyed: {', '.join(settings.get('reverse_items', ())) or 'None'}",
                            f"Missingness threshold: {settings.get('max_missing_fraction', 0)}; prorated: {bool(settings.get('prorate', False))}",
                        ],
                    )
                )
            elif analysis_type == "reliability":
                metrics = [
                    ObjectMetric(label="Alpha", value=result.results.get("alpha")),
                    ObjectMetric(
                        label="Omega",
                        value=result.results.get("omega_one_factor"),
                        note="Not computed"
                        if result.results.get("omega_one_factor") is None
                        else None,
                    ),
                    ObjectMetric(
                        label="Complete N", value=int(result.results.get("n_complete", 0))
                    ),
                    ObjectMetric(label="Items", value=int(result.results.get("n_items", 0))),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Coefficient scope",
                        items=[
                            "Coefficients describe internal consistency; they do not establish validity or unidimensionality.",
                            f"Missing-data cohort: {settings.get('missing', 'not recorded')}.",
                        ],
                    )
                )
            elif analysis_type in {"factor_assessment", "efa"}:
                metrics = [
                    ObjectMetric(label="Items", value=len(result.inputs)),
                    ObjectMetric(
                        label="Factors",
                        value=result.results.get(
                            "n_factors", result.results.get("parallel_components")
                        ),
                    ),
                    ObjectMetric(
                        label="Complete N",
                        value=result.results.get(
                            "n_complete", result.results.get("n_observations")
                        ),
                    ),
                    ObjectMetric(label="Excluded", value=result.results.get("n_excluded")),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Factor method",
                        items=[
                            f"Correlation: {settings.get('correlation', 'not recorded')}",
                            f"Extraction: {settings.get('extraction', 'assessment only')}; rotation: {settings.get('rotation', 'not applicable')}",
                            f"Cohort: listwise complete rows; factor count was {'directly specified' if analysis_type == 'efa' else 'not fitted in this assessment'}.",
                            "EFA is exploratory. Retention aids, loadings and fit diagnostics do not validate a diagnosis or psychological construct.",
                            "Factor scores are shown only when the fitted solution converged, was admissible, and score creation was explicitly requested.",
                        ],
                    )
                )
                if figures:
                    preferred = "loadings" if analysis_type == "efa" else "scree_parallel"
                    figure = figures.get(preferred, next(iter(figures.values())))
            elif analysis_type == "structure":
                assignments = result.tables.get("assignments", pd.DataFrame())
                topic_table = result.tables.get("topics", pd.DataFrame())
                topic_ids = set(assignments.get("topic_id", pd.Series(dtype=int)).astype(int))
                annotations = project.configurations.get("structure_topic_annotations", {}).get(
                    object_id, {}
                )
                annotation_rows = [
                    {
                        "topic_id": int(topic),
                        "researcher_name": values.get("label", ""),
                        "researcher_note": values.get("note", ""),
                    }
                    for topic, values in annotations.items()
                    if int(topic) in topic_ids
                ]
                if annotation_rows:
                    tables["annotations"] = self._table_preview(pd.DataFrame(annotation_rows))
                assigned = (
                    int((assignments.get("topic_id", pd.Series(dtype=int)) != -1).sum())
                    if len(assignments)
                    else 0
                )
                noise = (
                    int((assignments.get("topic_id", pd.Series(dtype=int)) == -1).sum())
                    if len(assignments)
                    else 0
                )
                metrics = [
                    ObjectMetric(label="Eligible documents", value=len(assignments)),
                    ObjectMetric(label="Assigned", value=assigned),
                    ObjectMetric(label="Noise", value=noise),
                    ObjectMetric(
                        label="Topics", value=len([topic for topic in topic_ids if topic != -1])
                    ),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Clustering and visualization scope",
                        items=[
                            f"Clustering reducer: {settings.get('cluster_reduce_method', 'not recorded')} with {settings.get('cluster_reduce_n_components', settings.get('umap_n_components', '—'))} dimensions.",
                            "The topic-document map is a separate two-component PCA view of original saved embeddings. Map proximity does not define membership.",
                            f"Minimum cluster size: {settings.get('hdbscan_min_cluster_size', 'not recorded')}; minimum samples: {settings.get('hdbscan_min_samples', 'backend default')}.",
                            "Topics are exploratory algorithmic groupings, not diagnoses or validated psychological constructs.",
                        ],
                    )
                )
                if figures:
                    figure = figures.get("document_map", next(iter(figures.values())))
                if runtime_limitation:
                    notices = [notice for notice in notices if notice != runtime_limitation]
                    notices.append(
                        "The live fitted BERTopic object was intentionally omitted from the safe archive. Saved assignments, terms, figures, annotations and comparisons remain inspectable; no silent refit occurs."
                    )
                if topic_table.empty:
                    notices.append("No persisted topic summary is available for this saved result.")
            elif analysis_type == "structure_comparison":
                summary = result.results
                metrics = [
                    ObjectMetric(
                        label="Shared documents", value=summary.get("shared_unique_documents")
                    ),
                    ObjectMetric(label="ARI incl. noise", value=summary.get("ari_including_noise")),
                    ObjectMetric(label="Matched topics", value=summary.get("matched_topics")),
                    ObjectMetric(
                        label="Changed memberships", value=summary.get("changed_documents")
                    ),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Comparison definition",
                        items=[
                            "ARI includes noise and uses only exact shared source/text observation identities.",
                            "Topic IDs are solution-local. One-to-one matching maximizes membership Jaccard; split, merge and unmatched overlaps remain explicit.",
                            "Neither agreement nor instability establishes substantive or psychological validity.",
                        ],
                    )
                )
            elif analysis_type == "structure_stability":
                metrics = [
                    ObjectMetric(label="Requested reruns", value=result.results.get("requested")),
                    ObjectMetric(label="Completed reruns", value=result.results.get("completed")),
                    ObjectMetric(label="Status", value=item.status),
                ]
                sections.append(
                    ObjectViewSection(
                        title="Bounded sensitivity scope",
                        items=[
                            "Reruns assess sensitivity to declared seeds, bootstraps or one-parameter changes.",
                            "Stability is not evidence that any solution is uniquely correct or substantively valid.",
                            "Failed reruns and matching coverage remain in the persisted audit tables.",
                        ],
                    )
                )
        if not sections:
            sections.append(
                ObjectViewSection(
                    title="Saved metadata",
                    items=[
                        "No specialized scientific renderer is registered for this subtype.",
                        "Technical provenance remains available below without relabeling this object as another analysis.",
                    ],
                )
            )
        if analysis_type == "prediction_experiment":
            # The parent summarizes outcomes; each child owns its contextual
            # saved figure. Hiding parent figure objects here prevents the same
            # persisted source from being presented twice without deleting it.
            related = [candidate for candidate in related if candidate.kind != "figure"]
        return ObjectViewPayload(
            view_type=view_type,
            purpose=purposes.get(analysis_type, purposes.get(view_type, "Saved project object")),
            metrics=metrics,
            sections=sections,
            tables=tables,
            figure=figure,
            figures=figures,
            related=related[:24],
            notices=[notice for notice in notices if notice],
        )

    def _require_source(self) -> ProjectionSource:
        if self._source is None:
            raise WebServiceError(
                "projection_required",
                "This project has no inspectable saved projection.",
                status_code=404,
            )
        return self._source

    def _provenance(self) -> FigureProvenance:
        source = self._require_source()
        return FigureProvenance(
            project_id=self._project_id(),
            project_data_hash=source.project_data_hash,
            source_representation_id=source.source_representation_id,
            source_projection_id=source.source_projection_id,
            projection_method=source.projection_method,
            synthetic=self._synthetic,
            observation_count=len(source.records),
        )

    def figure(self, figure_id: str, spec: FigureSpec | None = None) -> FigureResponse:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        source = self._require_source()
        spec = spec or FigureSpec()
        figure = build_projection_figure(source, spec)
        payload = json.loads(pio.to_json(figure, validate=True, remove_uids=True))
        return FigureResponse(
            id=FIGURE_ID,
            name="Projection map",
            spec=spec,
            figure=payload,
            provenance=self._provenance(),
        )

    def figure_html(self, figure_id: str, spec: FigureSpec | None = None) -> str:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        return pio.to_html(
            build_projection_figure(self._require_source(), spec or FigureSpec()),
            full_html=True,
            include_plotlyjs=True,
            validate=True,
        )

    def reproduction(self, figure_id: str, spec: FigureSpec | None = None) -> ReproductionResponse:
        if figure_id != FIGURE_ID:
            raise WebServiceError("figure_not_found", "Unknown figure.", status_code=404)
        spec = spec or FigureSpec()
        projection_id = self._require_source().source_projection_id
        code = f'''"""Rebuild a saved NLPsych projection figure from a project archive."""
from pathlib import Path
from nlpsych.project_io import load_project_archive
from nlpsych_web.adapters import projection_source_from_project
from nlpsych_web.contracts import FigureSpec
from nlpsych_web.figures import build_projection_figure

project = load_project_archive(Path("project.nlpsych").read_bytes())
spec = FigureSpec.model_validate_json(Path("projection-figure-v1.spec.json").read_text())
source = projection_source_from_project(project, {projection_id!r})
figure = build_projection_figure(source, spec)
figure.write_json("projection-figure-v1.plotly.json")
figure.write_html("projection-figure-v1.html", include_plotlyjs=True)
'''
        return ReproductionResponse(
            figure_id=FIGURE_ID,
            filename="reproduce_projection_figure.py",
            spec_filename="projection-figure-v1.spec.json",
            code=code,
            spec=spec,
            source_instructions="Place the exported project beside this script as project.nlpsych. No raw data are embedded in the code.",
        )

    def static_bundle(self) -> dict[str, Any]:
        project = self.project()
        return {
            "project": project.model_dump(mode="json"),
            "observations": self.observations().model_dump(mode="json"),
            "figure": self.figure(FIGURE_ID).model_dump(mode="json"),
            "object_details": {
                item.id: self.object_detail(item.id).model_dump(mode="json")
                for item in project.objects
                if item.kind not in {"figure", "report"}
            },
            "reports": {
                item.id: self.report(item.id).model_dump(mode="json")
                for item in project.objects
                if item.kind == "report"
            },
        }

    (FactorRunRequest,)
    (ScaleApplyRequest,)
