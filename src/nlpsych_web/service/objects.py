"""Object lifecycle (archive, rename, delete) and typed object views."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd
import plotly.io as pio

from nlpsych.shared import json_safe

from ..adapters import (
    projection_source_from_project,
    safe_summary,
)
from ..contracts import (
    FigureSpec,
    ObjectArchiveRequest,
    ObjectDeleteRequest,
    ObjectDetailResponse,
    ObjectImpactReference,
    ObjectImpactResponse,
    ObjectMetric,
    ObjectRenameRequest,
    ObjectViewPayload,
    ObjectViewSection,
    ProjectObject,
    ProjectResponse,
)
from ..demo import FIGURE_ID
from ..figures import build_projection_figure
from .core import (
    WebServiceError,
)

# Plain names for the predeclared comparison tests, as shown next to their p-values.
TEST_NAMES = {
    "paired_test_observation_squared_loss_t_test": "paired t-test on test-set squared errors",
    "corrected_repeated_kfold": "corrected repeated cross-validation t-test",
    "exact_mcnemar": "exact McNemar test on test-set errors",
}


class ObjectsMixin:
    """Object lifecycle (archive, rename, delete) and typed object views. Mixed into WebProjectService."""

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

    @staticmethod
    def _comparison_summary(project, experiment) -> pd.DataFrame | None:
        """One row per outcome answering "does the candidate predictor set add to the reference?".

        Collects what each outcome's result already saved: the two models' scores, the paired
        difference with its interval, and the predeclared test. Nothing is recomputed.
        """
        settings = experiment.result.settings
        reference, candidate = (
            settings.get("comparison_reference"),
            settings.get("comparison_candidate"),
        )
        if not reference or not candidate:
            return None
        rows = []
        for outcome, child_id in experiment.result.results.get("outcome_analysis_ids", {}).items():
            child = project.analyses.get(child_id)
            if child is None:
                continue
            tables = child.result.tables
            scores = tables.get("test_metrics", tables.get("metrics"))
            metric = child.result.settings.get("primary_metric") or (
                "r2" if child.result.settings.get("task") == "regression" else "balanced_accuracy"
            )
            row = {"outcome": outcome, "reference": reference, "candidate": candidate}
            if scores is not None:
                for name, model in (("reference", reference), ("candidate", candidate)):
                    match = scores.loc[scores["model"].eq(model)]
                    for score in dict.fromkeys(["r2", metric]):
                        if score in match and len(match):
                            row[f"{name}_{score}"] = float(match[score].iloc[0])
            interval = tables.get("paired_conditional_intervals")
            corrected = tables.get("corrected_cv_comparisons")
            if interval is not None and len(interval) and bool(interval["supported"].iloc[0]):
                record = interval.iloc[0]
                row.update(
                    difference_metric=record["metric"],
                    difference=float(record["difference"]),
                    lower=float(record.get("lower", float("nan"))),
                    upper=float(record.get("upper", float("nan"))),
                    interval_method="paired bootstrap over test observations",
                )
            elif corrected is not None and len(corrected) and bool(corrected["supported"].iloc[0]):
                record = corrected.iloc[0]
                row.update(
                    difference_metric=record["metric"],
                    difference=float(record["mean_difference"]),
                    lower=float(record["lower"]),
                    upper=float(record["upper"]),
                    interval_method="corrected repeated cross-validation t interval",
                )
            inference = tables.get("inference")
            if inference is not None and "hypothesis_family" in inference:
                test = inference.loc[inference["hypothesis_family"].eq("incremental_performance")]
                if len(test):
                    record = test.iloc[0]
                    scheme = str(record.get("scheme", ""))
                    row.update(
                        p_value=float(record["p_value"]),
                        p_adjusted=float(record.get("p_adjusted_family", record["p_value"])),
                        test=TEST_NAMES.get(scheme, scheme.replace("_", " ")),
                    )
            rows.append(row)
        return pd.DataFrame(rows) if rows else None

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
        story = None
        purposes = {
            "dataset": "Source and working-data coverage",
            "variable": "Variable metadata, coverage, and lineage",
            "scale_spec": "Questionnaire scoring specification",
            "representation": "Saved numerical representation of source text",
            "projection": "Exact saved low-dimensional projection",
            "representation_comparison": "Aligned descriptive comparison of saved high-dimensional representations",
            "prediction_experiment": "Predictive modeling experiment",
            "prediction": "Cross-validated prediction for one outcome",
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

            from nlpsych_web.service.measures_story import scale_story

            spec = project.scale_specs[unquote(object_id.split(":", 1)[1])]
            try:
                story = scale_story(project, spec)
            except (KeyError, TypeError, ValueError, IndexError) as error:
                notices.append(f"The scale summary could not be computed: {error}")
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
            from nlpsych.figures import DERIVED_FIGURES, has_figure, source_figure

            # The same figures Figure Studio offers: saved ones as researchers last named them
            # (topic names, app styling), plus those derived from the result's tables.
            names = list(result.figures) + [
                name
                for kind, name in DERIVED_FIGURES
                if kind == saved.analysis_type
                and name not in result.figures
                and has_figure(saved, name)
            ]
            figures = {}
            for name in names:
                try:
                    value = source_figure(project, object_id, name)
                except (KeyError, TypeError, ValueError):
                    value = result.figures.get(name)
                if value is not None and hasattr(value, "to_plotly_json"):
                    figures[name] = json.loads(pio.to_json(value, validate=True, remove_uids=True))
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
                from nlpsych_web.service import language_story

                try:
                    story = language_story.representation_story(project, saved)
                except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
                    # An unusual saved layout keeps its tables; only the summary is skipped.
                    story = None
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
                from nlpsych_web.service import language_story

                try:
                    story = language_story.comparison_story(project, saved)
                except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
                    # An unusual saved layout keeps its tables; only the summary is skipped.
                    story = None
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
            elif analysis_type in {"efa", "factor_assessment"}:
                from nlpsych_web.service.measures_story import structure_story

                try:
                    story = structure_story(saved)
                except (KeyError, TypeError, ValueError, IndexError):
                    story = None
            elif analysis_type in {"prediction", "prediction_experiment"}:
                from nlpsych_web.service.modeling_story import experiment_story, prediction_story

                try:
                    story = (
                        prediction_story(project, saved)
                        if analysis_type == "prediction"
                        else experiment_story(project, saved)
                    )
                except (KeyError, TypeError, ValueError, IndexError):
                    # An unusual saved layout keeps its tables; only the summary is skipped.
                    story = None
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
                        "Synthetic data: invented texts and outcomes, encoded with a real language "
                        "model. The result shows what this workflow reports; it is not an empirical "
                        "finding."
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
                from nlpsych_web.service import structure_story as topic_stories

                try:
                    story = topic_stories.structure_story(project, saved)
                except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                    # An unusual saved layout keeps its tables; only the summary is skipped.
                    story = None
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
                    ObjectMetric(
                        label="Not in any topic",
                        value=f"{noise} ({noise / len(assignments):.0%})"
                        if len(assignments)
                        else 0,
                        note="Responses HDBSCAN left unassigned because they fit no topic.",
                    ),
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
                if len(assignments) and noise / len(assignments) >= 0.2:
                    notices.append(
                        f"{noise / len(assignments):.0%} of responses are not in any topic. "
                        "A smaller smallest-topic size usually assigns more of them; Compare "
                        "candidate sizes shows the trade-off."
                    )
                if figures:
                    figure = figures.get("document_map", next(iter(figures.values())))
                if runtime_limitation:
                    notices = [notice for notice in notices if notice != runtime_limitation]
                    notices.append(
                        "New topic-model figures can't be built for a reopened project, because project files don't store the fitted model. Everything saved here (topics, labels, figures) is available."
                    )
                if topic_table.empty:
                    notices.append("No persisted topic summary is available for this saved result.")
            elif analysis_type == "structure_comparison":
                from nlpsych_web.service import structure_story as topic_stories

                try:
                    story = topic_stories.comparison_story(project, saved)
                except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                    # An unusual saved layout keeps its tables; only the summary is skipped.
                    story = None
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
            comparison = self._comparison_summary(project, project.analyses[object_id])
            if comparison is not None:
                tables["comparison"] = self._table_preview(comparison)
            # The parent summarizes outcomes; each child owns its contextual
            # saved figure. Hiding parent figure objects here prevents the same
            # persisted source from being presented twice without deleting it.
            related = [candidate for candidate in related if candidate.kind != "figure"]
        return ObjectViewPayload(
            view_type=view_type,
            purpose=(
                "Prediction on the held-out test set"
                if analysis_type == "prediction"
                and "test_metrics" in project.analyses[object_id].result.tables
                else purposes.get(analysis_type, purposes.get(view_type, "Saved project object"))
            ),
            metrics=metrics,
            sections=sections,
            tables=tables,
            figure=figure,
            figures=figures,
            related=related[:24],
            notices=[notice for notice in notices if notice],
            story=story,
        )
