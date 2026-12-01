"""Versioned local FastAPI adapter and packaged React asset server."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .contracts import (
    AnalysisRunResponse,
    AuditReviewRequest,
    DatasetReviewFinishRequest,
    DatasetReviewResponse,
    FactorRunRequest,
    FigureGalleryResponse,
    FigurePreviewRequest,
    FigureResponse,
    HealthResponse,
    ItemFamilyDecisionRequest,
    ItemFamilyRequest,
    LanguageModelCatalogResponse,
    LanguageModelDownloadRequest,
    LanguageModelDownloadResponse,
    LanguageModelInfo,
    LanguageModelLookupRequest,
    LanguagePreviewRequest,
    LanguagePreviewResponse,
    ModelingRunRequest,
    MultipanelFigureRequest,
    ObjectArchiveRequest,
    ObjectDeleteRequest,
    ObjectDetailResponse,
    ObjectImpactResponse,
    ObjectManagementRequest,
    ObjectRenameRequest,
    ObservationsResponse,
    PortableArchiveExportRequest,
    ProjectionRunRequest,
    ProjectMutationResponse,
    ProjectResponse,
    QuickPlotRequest,
    QuickPlotResponse,
    QuickPlotSaveRequest,
    ReliabilityRunRequest,
    ReportCreateRequest,
    ReportExportRequest,
    ReportGetRequest,
    ReportParagraphEditRequest,
    ReportPreviewRequest,
    ReportResponse,
    ReportRevisionRequest,
    RepresentationComparisonRequest,
    RepresentationRunRequest,
    ReproductionResponse,
    RoleUpdateRequest,
    SavedFigureExportRequest,
    SavedFigureGetRequest,
    SavedFigurePreviewRequest,
    SavedFigureResponse,
    SavedFigureRevisionRequest,
    ScaleApplyRequest,
    SessionResponse,
    StructureComparisonRequest,
    StructurePlotRequest,
    StructureRunRequest,
    StructureRuntimeResponse,
    StructureSearchRequest,
    StructureStabilityRequest,
    TextLanguageRequest,
    TopicAnnotationRequest,
    TopicMaterializeRequest,
)
from .service import WebProjectService, WebServiceError

DEV_ORIGINS = ["http://127.0.0.1:5173", "http://localhost:5173"]


def _packaged_assets() -> Path:
    return Path(str(files("nlpsych_web") / "web_assets"))


def create_app(
    service: WebProjectService | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
    service = service or WebProjectService()
    app = FastAPI(
        title="NLPsych local web adapter",
        version="0.1.0",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver"],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=DEV_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def reject_cross_origin_mutations(request: Request, call_next):
        """CORS controls reads; this guard prevents cross-site localhost writes."""
        if request.url.path.startswith("/api/") and request.method in {
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }:
            origin = request.headers.get("origin")
            if origin:
                host = request.headers.get("host", "")
                same_origin = f"{request.url.scheme}://{host}"
                if origin not in {*DEV_ORIGINS, same_origin}:
                    return JSONResponse(
                        status_code=403,
                        content={
                            "error": {
                                "code": "cross_origin_write_blocked",
                                "message": "Cross-origin state-changing requests to the local NLPsych server are blocked.",
                                "field_errors": {},
                                "retryable": False,
                                "details": {},
                            }
                        },
                    )
        return await call_next(request)

    def error_payload(code: str, message: str, *, field_errors=None, retryable=False, details=None):
        return {
            "error": {
                "code": code,
                "message": message,
                "field_errors": field_errors or {},
                "retryable": retryable,
                "details": details or {},
            }
        }

    @app.exception_handler(WebServiceError)
    async def service_error(_request: Request, error: WebServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content=error_payload(
                error.code,
                error.message,
                field_errors=error.field_errors,
                retryable=error.retryable,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
        fields = {".".join(map(str, item["loc"])): item["msg"] for item in error.errors()}
        readable = []
        for location, message in fields.items():
            field = location.removeprefix("body.").removeprefix("query.").replace("_", " ")
            readable.append(f"{field}: {message.lower()}")
        summary = "; ".join(readable[:4])
        if len(readable) > 4:
            summary += (
                f"; and {len(readable) - 4} more field error{'s' if len(readable) - 4 != 1 else ''}"
            )
        return JSONResponse(
            status_code=422,
            content=error_payload(
                "request_invalid", f"Request validation failed: {summary}.", field_errors=fields
            ),
        )

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/api/v1/session", response_model=SessionResponse)
    def session() -> SessionResponse:
        return SessionResponse(
            has_project=service.has_project,
            project=service.project() if service.has_project else None,
        )

    @app.post("/api/v1/projects/example", response_model=ProjectMutationResponse)
    def example(force: bool = Query(default=False)) -> ProjectMutationResponse:
        return ProjectMutationResponse(
            project=service.load_example(force=force),
            message="Loaded the computed synthetic example project.",
        )

    @app.post("/api/v1/projects/dataset", response_model=ProjectMutationResponse)
    async def dataset(
        request: Request,
        filename: str = Query(min_length=1, max_length=240),
        force: bool = Query(default=False),
    ) -> ProjectMutationResponse:
        project = service.create_from_dataset(await request.body(), filename, force=force)
        return ProjectMutationResponse(
            project=project, message=f"Created a project from {project.dataset_name}."
        )

    @app.post("/api/v1/projects/archive", response_model=ProjectMutationResponse)
    async def open_archive(
        request: Request, force: bool = Query(default=False)
    ) -> ProjectMutationResponse:
        project = service.open_archive(await request.body(), force=force)
        return ProjectMutationResponse(project=project, message=f"Opened {project.name}.")

    @app.get("/api/v1/projects/archive")
    def export_archive() -> Response:
        filename, payload = service.export_archive()
        return Response(
            payload,
            media_type="application/vnd.nlpsych.project+zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/v1/projects/archive/export")
    def export_archive_with_workspace(request: PortableArchiveExportRequest) -> Response:
        filename, payload = service.export_archive(request.workspace)
        return Response(
            payload,
            media_type="application/vnd.nlpsych.project+zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/v1/project", response_model=ProjectResponse)
    def project() -> ProjectResponse:
        return service.project()

    @app.get("/api/v1/data/review", response_model=DatasetReviewResponse)
    def dataset_review() -> DatasetReviewResponse:
        return service.dataset_review()

    @app.patch("/api/v1/data/roles/{column:path}", response_model=ProjectMutationResponse)
    def update_role(column: str, request: RoleUpdateRequest) -> ProjectMutationResponse:
        project = service.set_role(
            column, request.role, expected_revision=request.expected_revision
        )
        return ProjectMutationResponse(project=project, message=f"Updated the role for {column}.")

    @app.patch("/api/v1/data/audit/{key:path}", response_model=ProjectMutationResponse)
    def update_audit(key: str, request: AuditReviewRequest) -> ProjectMutationResponse:
        project = service.set_audit_review(
            key,
            status=request.status,
            note=request.note,
            fingerprint=request.fingerprint,
            expected_revision=request.expected_revision,
        )
        return ProjectMutationResponse(project=project, message="Saved the audit review.")

    @app.post("/api/v1/data/item-families", response_model=ProjectMutationResponse)
    def confirm_item_family(request: ItemFamilyRequest) -> ProjectMutationResponse:
        project = service.confirm_item_family(
            request.name, request.columns, expected_revision=request.expected_revision
        )
        return ProjectMutationResponse(
            project=project, message=f"Confirmed questionnaire family {request.name}."
        )

    @app.patch("/api/v1/data/item-families/{name:path}", response_model=ProjectMutationResponse)
    def decide_item_family(
        name: str, request: ItemFamilyDecisionRequest
    ) -> ProjectMutationResponse:
        project = service.decide_item_family(
            name,
            request.decision,
            request.columns,
            expected_revision=request.expected_revision,
        )
        return ProjectMutationResponse(
            project=project, message=f"Recorded the questionnaire-family decision for {name}."
        )

    @app.post("/api/v1/data/review/finish", response_model=ProjectMutationResponse)
    def finish_dataset_review(request: DatasetReviewFinishRequest) -> ProjectMutationResponse:
        return ProjectMutationResponse(
            project=service.finish_dataset_review(expected_revision=request.expected_revision),
            message="Recorded this dataset-review checkpoint. Later metadata edits will reopen it.",
        )

    @app.patch("/api/v1/data/languages/{column:path}", response_model=ProjectMutationResponse)
    def confirm_text_language(column: str, request: TextLanguageRequest) -> ProjectMutationResponse:
        project = service.set_text_language(
            column,
            request.language,
            request.model,
            expected_revision=request.expected_revision,
        )
        return ProjectMutationResponse(
            project=project, message=f"Confirmed the language for {column}."
        )

    @app.get("/api/v1/data/export")
    def export_data(frame: str = Query(default="source", pattern="^(source|working)$")) -> Response:
        filename, payload = service.export_data_csv(frame)
        return Response(
            payload,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/v1/data/quick-plot", response_model=QuickPlotResponse)
    def quick_plot(request: QuickPlotRequest) -> QuickPlotResponse:
        return service.quick_plot(request)

    @app.post("/api/v1/data/quick-plot/save", response_model=AnalysisRunResponse)
    def save_quick_plot(request: QuickPlotSaveRequest) -> AnalysisRunResponse:
        return service.save_quick_plot(request)

    @app.post("/api/v1/measures/scales", response_model=AnalysisRunResponse)
    def apply_scale(request: ScaleApplyRequest) -> AnalysisRunResponse:
        return service.apply_scale(request)

    @app.post("/api/v1/measures/scales/preview", response_model=AnalysisRunResponse)
    def preview_scale(request: ScaleApplyRequest) -> AnalysisRunResponse:
        return service.preview_scale(request)

    @app.post("/api/v1/measures/reliability", response_model=AnalysisRunResponse)
    def run_reliability(request: ReliabilityRunRequest) -> AnalysisRunResponse:
        return service.run_reliability(request)

    @app.post("/api/v1/measures/factor", response_model=AnalysisRunResponse)
    def run_factor(request: FactorRunRequest) -> AnalysisRunResponse:
        return service.run_factor(request)

    @app.post("/api/v1/language/preview", response_model=LanguagePreviewResponse)
    def preview_language(request: LanguagePreviewRequest) -> LanguagePreviewResponse:
        return service.preview_language(request)

    @app.get("/api/v1/language/models", response_model=LanguageModelCatalogResponse)
    def language_models() -> LanguageModelCatalogResponse:
        return service.language_models()

    @app.post("/api/v1/language/models/download", response_model=LanguageModelDownloadResponse)
    def download_language_model(
        request: LanguageModelDownloadRequest,
    ) -> LanguageModelDownloadResponse:
        return service.download_language_model(request)

    @app.post("/api/v1/language/representations", response_model=AnalysisRunResponse)
    def run_representation(request: RepresentationRunRequest) -> AnalysisRunResponse:
        return service.run_representation(request)

    @app.post("/api/v1/language/projections", response_model=AnalysisRunResponse)
    def run_projection(request: ProjectionRunRequest) -> AnalysisRunResponse:
        return service.run_projection(request)

    @app.post("/api/v1/language/projections/{projection_id}/select", response_model=ProjectResponse)
    def select_projection(projection_id: str) -> ProjectResponse:
        return service.select_projection(projection_id)

    @app.post("/api/v1/language/comparisons", response_model=AnalysisRunResponse)
    def run_representation_comparison(
        request: RepresentationComparisonRequest,
    ) -> AnalysisRunResponse:
        return service.run_representation_comparison(request)

    @app.post("/api/v1/structure/discover", response_model=AnalysisRunResponse)
    def run_structure(request: StructureRunRequest) -> AnalysisRunResponse:
        return service.run_structure(request)

    @app.post("/api/v1/structure/search", response_model=AnalysisRunResponse)
    def search_structure(request: StructureSearchRequest) -> AnalysisRunResponse:
        return service.search_structure(request)

    @app.get("/api/v1/structure/runtime", response_model=StructureRuntimeResponse)
    def structure_runtime() -> StructureRuntimeResponse:
        return service.structure_runtime()

    @app.post("/api/v1/structure/{analysis_id}/figures", response_model=AnalysisRunResponse)
    def build_structure_figure(
        analysis_id: str, request: StructurePlotRequest
    ) -> AnalysisRunResponse:
        return service.build_structure_figure(analysis_id, request)

    @app.patch("/api/v1/structure/{analysis_id}/topics", response_model=AnalysisRunResponse)
    def annotate_topic(analysis_id: str, request: TopicAnnotationRequest) -> AnalysisRunResponse:
        return service.annotate_topic(analysis_id, request)

    @app.post("/api/v1/structure/comparisons", response_model=AnalysisRunResponse)
    def compare_structures(request: StructureComparisonRequest) -> AnalysisRunResponse:
        return service.compare_structures(request)

    @app.post("/api/v1/structure/stability", response_model=AnalysisRunResponse)
    def run_structure_stability(request: StructureStabilityRequest) -> AnalysisRunResponse:
        return service.run_structure_stability(request)

    @app.post("/api/v1/structure/{analysis_id}/materialize", response_model=AnalysisRunResponse)
    def materialize_topics(
        analysis_id: str, request: TopicMaterializeRequest
    ) -> AnalysisRunResponse:
        return service.materialize_topics(analysis_id, request)

    @app.post("/api/v1/modeling/experiments", response_model=AnalysisRunResponse)
    def run_modeling_experiment(request: ModelingRunRequest) -> AnalysisRunResponse:
        return service.run_modeling_experiment(request)

    @app.post("/api/v1/language/models/lookup", response_model=LanguageModelInfo)
    def lookup_language_model(request: LanguageModelLookupRequest) -> LanguageModelInfo:
        return service.lookup_language_model(request.reference)

    @app.get("/api/v1/representations/{representation_id}/neighbours")
    def representation_neighbours(representation_id: str, row: str) -> list[dict]:
        return service.representation_neighbours(representation_id, row)

    @app.get("/api/v1/figure-gallery", response_model=FigureGalleryResponse)
    def figure_gallery() -> FigureGalleryResponse:
        return service.figure_gallery()

    @app.post("/api/v1/saved-figures/get", response_model=SavedFigureResponse)
    def saved_figure(request: SavedFigureGetRequest) -> SavedFigureResponse:
        return service.saved_figure(request.object_id)

    @app.post("/api/v1/saved-figures/preview", response_model=SavedFigureResponse)
    def preview_saved_figure(request: SavedFigurePreviewRequest) -> SavedFigureResponse:
        return service.preview_saved_figure(request)

    @app.post("/api/v1/saved-figures/revisions", response_model=AnalysisRunResponse)
    def save_figure_revision(request: SavedFigureRevisionRequest) -> AnalysisRunResponse:
        return service.save_figure_revision(request)

    @app.post("/api/v1/saved-figures/multipanels", response_model=AnalysisRunResponse)
    def compose_multipanel(request: MultipanelFigureRequest) -> AnalysisRunResponse:
        return service.compose_multipanel(request)

    @app.post("/api/v1/saved-figures/multipanels/preview", response_model=SavedFigureResponse)
    def preview_multipanel(request: MultipanelFigureRequest) -> SavedFigureResponse:
        return service.preview_multipanel(request)

    @app.post("/api/v1/saved-figures/html", response_class=HTMLResponse)
    def saved_figure_html(request: SavedFigureExportRequest) -> HTMLResponse:
        return HTMLResponse(
            service.saved_figure_html(request.object_id, request.appearance),
            headers={"Content-Disposition": 'attachment; filename="nlpsych-figure.html"'},
        )

    @app.post("/api/v1/reports", response_model=ReportResponse)
    def create_report(request: ReportCreateRequest) -> ReportResponse:
        return service.create_report(request)

    @app.post("/api/v1/reports/get", response_model=ReportResponse)
    def get_report(request: ReportGetRequest) -> ReportResponse:
        return service.report(request.report_id, supplement=False)

    @app.post("/api/v1/reports/supplement")
    def report_supplement(request: ReportGetRequest) -> dict[str, str]:
        return service.report_supplement(request.report_id)

    @app.post("/api/v1/reports/revisions", response_model=ReportResponse)
    def revise_report(request: ReportRevisionRequest) -> ReportResponse:
        return service.revise_report(request)

    @app.post("/api/v1/reports/preview", response_model=ReportResponse)
    def preview_report(request: ReportPreviewRequest) -> ReportResponse:
        return service.preview_report(request.report_id, request.blocks, request.researcher_note)

    @app.patch("/api/v1/reports/paragraphs", response_model=ReportResponse)
    def edit_report_paragraph(request: ReportParagraphEditRequest) -> ReportResponse:
        return service.edit_report_paragraph(request)

    @app.post("/api/v1/reports/export/{export_format}")
    def export_report(export_format: str, request: ReportExportRequest) -> Response:
        filename, payload, media_type = service.export_report(request.report_id, export_format)
        return Response(
            payload,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/v1/objects/{object_id:path}", response_model=ObjectDetailResponse)
    def object_detail(object_id: str) -> ObjectDetailResponse:
        return service.object_detail(object_id)

    @app.post("/api/v1/object-management/impact", response_model=ObjectImpactResponse)
    def object_impact(request: ObjectManagementRequest) -> ObjectImpactResponse:
        return service.object_impact(request.object_id)

    @app.patch("/api/v1/object-management/archive", response_model=ProjectMutationResponse)
    def archive_object(request: ObjectArchiveRequest) -> ProjectMutationResponse:
        project = service.set_object_archived(request)
        return ProjectMutationResponse(
            project=project,
            message="Restored the saved object."
            if not request.archived
            else "Archived the saved object without changing its scientific contents.",
        )

    @app.patch("/api/v1/object-management/name", response_model=ProjectMutationResponse)
    def rename_object(request: ObjectRenameRequest) -> ProjectMutationResponse:
        return ProjectMutationResponse(
            project=service.rename_object(request),
            message="Renamed the saved object without changing its identity or scientific contents.",
        )

    @app.post("/api/v1/object-management/delete", response_model=ProjectMutationResponse)
    def delete_object(request: ObjectDeleteRequest) -> ProjectMutationResponse:
        return ProjectMutationResponse(
            project=service.delete_object(request),
            message="Completed the explicitly confirmed destructive operation.",
        )

    @app.get("/api/v1/observations", response_model=ObservationsResponse)
    def observations(
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=200),
        search: str = Query(default="", max_length=1000),
        sort_by: str = Query(default="", max_length=240),
        sort_direction: str = Query(default="asc", pattern="^(asc|desc)$"),
        selected_field: str = Query(default="", max_length=240),
        group_column: str = Query(default="", max_length=240),
        group_value: str = Query(default="", max_length=500),
        time_column: str = Query(default="", max_length=240),
        time_value: str = Query(default="", max_length=500),
        eligibility_column: str = Query(default="", max_length=240),
        eligibility_value: str = Query(default="", max_length=500),
    ) -> ObservationsResponse:
        return service.observations(
            offset=offset,
            limit=limit,
            search=search,
            sort_by=sort_by,
            sort_direction=sort_direction,
            selected_field=selected_field,
            filters={
                "group": (group_column, group_value),
                "time": (time_column, time_value),
                "eligibility": (eligibility_column, eligibility_value),
            },
        )

    @app.get("/api/v1/figures/{figure_id}", response_model=FigureResponse)
    def figure(figure_id: str) -> FigureResponse:
        return service.figure(figure_id)

    @app.post("/api/v1/figures/preview", response_model=FigureResponse)
    def preview(request: FigurePreviewRequest) -> FigureResponse:
        return service.figure(request.figure_id, request.spec)

    @app.get("/api/v1/figures/{figure_id}/code", response_model=ReproductionResponse)
    def reproduction(figure_id: str) -> ReproductionResponse:
        return service.reproduction(figure_id)

    @app.post("/api/v1/figures/html", response_class=HTMLResponse)
    def figure_html(request: FigurePreviewRequest) -> HTMLResponse:
        return HTMLResponse(
            service.figure_html(request.figure_id, request.spec),
            headers={"Content-Disposition": f'attachment; filename="{request.figure_id}.html"'},
        )

    assets = Path(static_dir) if static_dir is not None else _packaged_assets()
    index = assets / "index.html"
    asset_directory = assets / "assets"
    if asset_directory.is_dir():
        app.mount("/assets", StaticFiles(directory=asset_directory), name="web-assets")

    @app.get("/", include_in_schema=False)
    def root():
        if not index.is_file():
            raise WebServiceError(
                "frontend_missing", "The packaged frontend has not been built.", status_code=503
            )
        return FileResponse(index)

    @app.get("/{client_path:path}", include_in_schema=False)
    def client_fallback(client_path: str):
        if client_path.startswith("api/") or "." in client_path:
            raise WebServiceError("not_found", "Not found.", status_code=404)
        if not index.is_file():
            raise WebServiceError(
                "frontend_missing", "The packaged frontend has not been built.", status_code=503
            )
        return FileResponse(index)

    return app

    (ItemFamilyRequest,)
    (RoleUpdateRequest,)
