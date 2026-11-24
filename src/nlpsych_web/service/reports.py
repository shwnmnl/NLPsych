"""Report composition, revisions, preview and export."""

from __future__ import annotations

from copy import deepcopy

from ..contracts import (
    ReportCreateRequest,
    ReportResponse,
    ReportRevisionRequest,
)
from .core import (
    WebServiceError,
    _safe_filename,
)


class ReportsMixin:
    """Report composition, revisions, preview and export. Mixed into WebProjectService."""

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
