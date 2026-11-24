"""Dataset review, variable roles, quick plots and data export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.io as pio

from nlpsych.project import ProjectState
from nlpsych.shared import AnalysisResult, Diagnostic, configuration_hash, json_safe

from ..adapters import (
    safe_summary,
)
from ..contracts import (
    AnalysisRunResponse,
    DatasetReviewResponse,
    ProjectResponse,
    QuickPlotRequest,
    QuickPlotResponse,
    QuickPlotSaveRequest,
)
from .core import (
    WebServiceError,
    _safe_filename,
)


class DataMixin:
    """Dataset review, variable roles, quick plots and data export. Mixed into WebProjectService."""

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
