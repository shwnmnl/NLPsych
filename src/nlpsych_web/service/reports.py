"""Report composition, revisions, preview and export."""

from __future__ import annotations

from copy import deepcopy

from ..contracts import (
    ReportCreateRequest,
    ReportParagraphEditRequest,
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

    def _report_response(self, saved, *, supplement: bool = True) -> ReportResponse:
        """The report; without `supplement`, the full-record HTML and Markdown are left empty
        (they re-render every figure) and fetched separately when opened."""
        from nlpsych.reporting import (
            block_statuses,
            eligible_analyses,
            export_disclosure,
            render_composed_html,
            render_composed_markdown,
        )

        from .report_draft import report_draft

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
            html=render_composed_html(project, result) if supplement else "",
            markdown=render_composed_markdown(project, result) if supplement else "",
            disclosure=export_disclosure(project, result),
            draft=report_draft(
                self,
                project,
                list(result.settings.get("selected_analysis_ids", [])),
                self._paragraph_edits(project, saved.id),
            ),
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

    @staticmethod
    def _paragraph_edits(project, report_id: str) -> dict:
        return project.configurations.get("report_paragraph_edits", {}).get(report_id, {})

    def edit_report_paragraph(self, request: ReportParagraphEditRequest) -> ReportResponse:
        """Replace one generated paragraph with the researcher's text, or restore it (text None)."""
        project = self._ensure_revision(request.expected_revision)
        saved = self._resolve_report(request.report_id)
        edits = project.configurations.setdefault("report_paragraph_edits", {}).setdefault(
            saved.id, {}
        )
        if request.text is None or not request.text.strip():
            edits.pop(request.paragraph_id, None)
        else:
            edits[request.paragraph_id] = {
                "text": request.text.strip(),
                "generated": request.generated,
            }
        project.revision += 1
        with self._lock:
            self._dirty = True
        return self._report_response(saved, supplement=False)

    def report(self, report_id: str, *, supplement: bool = True) -> ReportResponse:
        return self._report_response(self._resolve_report(report_id), supplement=supplement)

    def report_supplement(self, report_id: str) -> dict[str, str]:
        from nlpsych.reporting import render_composed_html

        saved = self._resolve_report(report_id)
        return {"html": render_composed_html(self._require_project(), saved.result)}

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

    def export_report(self, report_id: str, export_format: str) -> tuple[str, bytes, str]:
        """The report on its own, without data. The full project is exported as .nlpsych."""
        from nlpsych.reporting import render_composed_html, render_composed_markdown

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
        if export_format in {"draft-markdown", "draft-html"}:
            from .report_draft import draft_html, draft_markdown, report_draft

            draft = report_draft(
                self,
                project,
                list(saved.result.settings.get("selected_analysis_ids", [])),
                self._paragraph_edits(project, saved.id),
            )
            note = str(saved.result.settings.get("researcher_note", ""))
            if export_format == "draft-html":
                return (
                    f"{stem}.html",
                    draft_html(saved.name, draft, note).encode("utf-8"),
                    "text/html",
                )
            return (
                f"{stem}.md",
                draft_markdown(saved.name, draft, note).encode("utf-8"),
                "text/markdown",
            )
        raise WebServiceError(
            "report_export_invalid",
            "Choose the paper draft or the supplement, as HTML or Markdown.",
        )
