import staticBundle from "../fixtures/static-demo.json";
import type { PortableWorkspaceSnapshot } from "../workspace/types";
import type {
  ApiErrorPayload,
  AnalysisRunResponse,
  DatasetReview,
  FigureResponse,
  FactorRunSpec,
  FigureSpec,
  LanguagePreviewResponse,
  LanguageModelCatalogResponse,
  ModelingRunSpec,
  FigureGalleryResponse,
  LanguageModelInfo,
  Neighbour,
  FigureSourceSpec,
  SavedFigureAppearance,
  SavedFigureResponse,
  ReportBlock,
  ReportResponse,
  ObjectDetailResponse,
  ObjectImpactResponse,
  ObservationQuery,
  ObservationsResponse,
  ProjectResponse,
  ProjectionRunSpec,
  RepresentationComparisonSpec,
  StructureComparisonSpec,
  StructureRunSpec,
  StructureSearchSpec,
  StructurePlotSpec,
  StructureRuntimeResponse,
  StructureStabilitySpec,
  QuickPlotResponse,
  QuickPlotSpec,
  ReproductionResponse,
  ScaleApplySpec,
  SessionResponse,
  WorkspaceBundle,
} from "../types/contracts";

export class DataSourceError extends Error {
  constructor(
    public code: string,
    message: string,
    public retryable = false,
    public fieldErrors: Record<string, string> = {},
    public details: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

export interface DataSource {
  readonly mode: "local" | "static";
  loadWorkspace(): Promise<WorkspaceBundle | null>;
  loadObservations(query?: ObservationQuery): Promise<ObservationsResponse>;
  loadObject(objectId: string): Promise<ObjectDetailResponse | null>;
  inspectObjectImpact(objectId: string): Promise<ObjectImpactResponse | null>;
  setObjectArchived(objectId: string, archived: boolean, expectedRevision: number): Promise<void>;
  renameObject(objectId: string, name: string, expectedRevision: number): Promise<void>;
  deleteObject(objectId: string, expectedRevision: number): Promise<void>;
  createFromDataset(file: File, force?: boolean): Promise<WorkspaceBundle>;
  openArchive(file: File, force?: boolean): Promise<WorkspaceBundle>;
  loadExample(force?: boolean): Promise<WorkspaceBundle>;
  exportArchive(
    workspace?: PortableWorkspaceSnapshot,
  ): Promise<{ blob: Blob; filename: string } | null>;
  loadDatasetReview(): Promise<DatasetReview | null>;
  updateRole(column: string, role: string, expectedRevision: number): Promise<void>;
  confirmTextLanguage(column: string, language: string, expectedRevision: number): Promise<void>;
  reviewAudit(
    key: string,
    status: string,
    note: string,
    fingerprint: string,
    expectedRevision: number,
  ): Promise<void>;
  decideItemFamily(
    name: string,
    decision: "accept" | "reject",
    columns: string[],
    expectedRevision: number,
  ): Promise<void>;
  finishDatasetReview(expectedRevision: number): Promise<void>;
  quickPlot(spec: QuickPlotSpec): Promise<QuickPlotResponse | null>;
  saveQuickPlot(
    spec: QuickPlotSpec & { name: string; expected_revision: number },
  ): Promise<AnalysisRunResponse | null>;
  exportData(frame: "source" | "working"): Promise<{ blob: Blob; filename: string } | null>;
  applyScale(spec: ScaleApplySpec): Promise<AnalysisRunResponse | null>;
  previewScale(spec: ScaleApplySpec): Promise<AnalysisRunResponse | null>;
  runReliability(
    name: string,
    items: string[],
    scaleName: string | null,
    omega: boolean,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse | null>;
  runFactor(spec: FactorRunSpec): Promise<AnalysisRunResponse | null>;
  loadLanguageModels(): Promise<LanguageModelCatalogResponse | null>;
  downloadLanguageModel(modelId: string): Promise<void>;
  previewLanguage(
    textFields: string[],
    modelId: string,
    includeProvisionalMap?: boolean,
  ): Promise<LanguagePreviewResponse | null>;
  runRepresentation(spec: {
    strategy: "truncate" | "chunk_mean" | "chunk_weighted";
    normalize: boolean;
    acknowledge_truncation: boolean;
    batch_size: number;
    name: string;
    expected_revision: number;
  }): Promise<AnalysisRunResponse | null>;
  runProjection(spec: ProjectionRunSpec): Promise<AnalysisRunResponse | null>;
  selectProjection(projectionId: string): Promise<void>;
  runRepresentationComparison(
    spec: RepresentationComparisonSpec,
  ): Promise<AnalysisRunResponse | null>;
  structureRuntime(): Promise<StructureRuntimeResponse | null>;
  runStructure(spec: StructureRunSpec): Promise<AnalysisRunResponse | null>;
  searchStructure(spec: StructureSearchSpec): Promise<AnalysisRunResponse | null>;
  buildStructureFigure(
    analysisId: string,
    spec: StructurePlotSpec,
  ): Promise<AnalysisRunResponse | null>;
  annotateTopic(
    analysisId: string,
    topicId: number,
    label: string,
    note: string,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse | null>;
  materializeTopics(
    analysisId: string,
    prefix: string,
    includeDetails: boolean,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse | null>;
  compareStructures(spec: StructureComparisonSpec): Promise<AnalysisRunResponse | null>;
  runStructureStability(spec: StructureStabilitySpec): Promise<AnalysisRunResponse | null>;
  runModeling(spec: ModelingRunSpec): Promise<AnalysisRunResponse | null>;
  loadSavedFigure(objectId: string): Promise<SavedFigureResponse | null>;
  /** The responses most similar to one response (local app; the demo ships them precomputed). */
  representationNeighbours(representationId: string, rowId: string): Promise<Neighbour[] | null>;
  /** Public details of a Hugging Face model, by link or name. */
  lookupLanguageModel(reference: string): Promise<LanguageModelInfo | null>;
  /** Figures people made, then each current result's key charts. */
  loadFigureGallery(): Promise<FigureGalleryResponse | null>;
  previewSavedFigure(
    objectId: string,
    appearance: SavedFigureAppearance,
  ): Promise<SavedFigureResponse | null>;
  saveFigureRevision(
    objectId: string,
    name: string,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
    intentionalFork?: boolean,
  ): Promise<AnalysisRunResponse | null>;
  composeMultipanel(
    name: string,
    sources: FigureSourceSpec[],
    columns: number,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse | null>;
  previewMultipanel(
    name: string,
    sources: FigureSourceSpec[],
    columns: number,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
  ): Promise<SavedFigureResponse | null>;
  savedFigureHtml(objectId: string, appearance?: SavedFigureAppearance): Promise<string | null>;
  createReport(
    name: string,
    analysisIds: string[],
    researcherNote: string,
    expectedRevision: number,
  ): Promise<ReportResponse | null>;
  loadReport(reportId: string): Promise<ReportResponse | null>;
  loadReportSupplement(reportId: string): Promise<string | null>;
  editReportParagraph(
    reportId: string,
    paragraphId: string,
    text: string | null,
    generated: string,
    expectedRevision: number,
  ): Promise<ReportResponse | null>;
  reviseReport(
    reportId: string,
    name: string,
    blocks: ReportBlock[],
    researcherNote: string,
    expectedRevision: number,
  ): Promise<ReportResponse | null>;
  previewReport(
    reportId: string,
    blocks: ReportBlock[],
    researcherNote: string,
  ): Promise<ReportResponse | null>;
  exportReport(
    reportId: string,
    format: "html" | "markdown" | "draft-html" | "draft-markdown",
  ): Promise<{ blob: Blob; filename: string } | null>;
  previewFigure(
    figureId: string,
    spec: FigureSpec,
    current: WorkspaceBundle,
  ): Promise<FigureResponse>;
  reproduction(figureId: string): Promise<ReproductionResponse | null>;
  htmlExport(figureId: string, spec: FigureSpec): Promise<string | null>;
}

async function checked(response: Response): Promise<Response> {
  if (response.ok) return response;
  let payload: ApiErrorPayload | undefined;
  try {
    payload = (await response.json()) as ApiErrorPayload;
  } catch {
    /* non-JSON server failure */
  }
  throw new DataSourceError(
    payload?.error.code ?? `http_${response.status}`,
    payload?.error.message ?? `${response.status} ${response.statusText}`,
    payload?.error.retryable ?? false,
    payload?.error.field_errors ?? {},
    payload?.error.details ?? {},
  );
}

async function responseJson<T>(response: Response): Promise<T> {
  return (await (await checked(response)).json()) as T;
}

function contentDispositionFilename(response: Response): string {
  const value = response.headers.get("content-disposition") ?? "";
  return /filename="([^"]+)"/.exec(value)?.[1] ?? "nlpsych-project.nlpsych";
}

export class ApiDataSource implements DataSource {
  readonly mode = "local" as const;

  async loadWorkspace(): Promise<WorkspaceBundle | null> {
    const session = await responseJson<SessionResponse>(await fetch("/api/v1/session"));
    if (!session.has_project || !session.project) return null;
    const observations = await this.loadObservations({ offset: 0, limit: 100 });
    const figure = observations.projection_id
      ? await responseJson<FigureResponse>(await fetch("/api/v1/figures/projection-figure-v1"))
      : null;
    return { project: session.project, observations, figure };
  }

  async loadObservations(query: ObservationQuery = {}): Promise<ObservationsResponse> {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries({ offset: 0, limit: 100, ...query })) {
      if (value !== undefined && value !== "") params.set(key, String(value));
    }
    return responseJson(await fetch(`/api/v1/observations?${params.toString()}`));
  }

  async loadObject(objectId: string): Promise<ObjectDetailResponse> {
    return responseJson(await fetch(`/api/v1/objects/${encodeURIComponent(objectId)}`));
  }

  async inspectObjectImpact(objectId: string): Promise<ObjectImpactResponse> {
    return responseJson(
      await fetch("/api/v1/object-management/impact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ object_id: objectId }),
      }),
    );
  }

  async setObjectArchived(
    objectId: string,
    archived: boolean,
    expectedRevision: number,
  ): Promise<void> {
    await checked(
      await fetch("/api/v1/object-management/archive", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          object_id: objectId,
          archived,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async renameObject(objectId: string, name: string, expectedRevision: number): Promise<void> {
    await checked(
      await fetch("/api/v1/object-management/name", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ object_id: objectId, name, expected_revision: expectedRevision }),
      }),
    );
  }

  async deleteObject(objectId: string, expectedRevision: number): Promise<void> {
    await checked(
      await fetch("/api/v1/object-management/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          object_id: objectId,
          expected_revision: expectedRevision,
          confirmation: objectId,
        }),
      }),
    );
  }

  private async acquire(url: string, body?: Blob): Promise<WorkspaceBundle> {
    await checked(
      await fetch(url, {
        method: "POST",
        body,
        headers: body ? { "Content-Type": "application/octet-stream" } : undefined,
      }),
    );
    const loaded = await this.loadWorkspace();
    if (!loaded)
      throw new DataSourceError(
        "project_missing",
        "The project was accepted but could not be reloaded.",
      );
    return loaded;
  }

  createFromDataset(file: File, force = false): Promise<WorkspaceBundle> {
    return this.acquire(
      `/api/v1/projects/dataset?filename=${encodeURIComponent(file.name)}&force=${force}`,
      file,
    );
  }

  openArchive(file: File, force = false): Promise<WorkspaceBundle> {
    return this.acquire(`/api/v1/projects/archive?force=${force}`, file);
  }

  loadExample(force = false): Promise<WorkspaceBundle> {
    return this.acquire(`/api/v1/projects/example?force=${force}`);
  }

  async exportArchive(
    workspace?: PortableWorkspaceSnapshot,
  ): Promise<{ blob: Blob; filename: string }> {
    const response = await checked(
      await fetch(
        workspace ? "/api/v1/projects/archive/export" : "/api/v1/projects/archive",
        workspace
          ? {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ workspace }),
            }
          : undefined,
      ),
    );
    return { blob: await response.blob(), filename: contentDispositionFilename(response) };
  }

  async loadDatasetReview(): Promise<DatasetReview> {
    return responseJson(await fetch("/api/v1/data/review"));
  }

  async updateRole(column: string, role: string, expectedRevision: number): Promise<void> {
    await checked(
      await fetch(`/api/v1/data/roles/${encodeURIComponent(column)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role, expected_revision: expectedRevision }),
      }),
    );
  }

  async confirmTextLanguage(
    column: string,
    language: string,
    expectedRevision: number,
  ): Promise<void> {
    await checked(
      await fetch(`/api/v1/data/languages/${encodeURIComponent(column)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language, model: "", expected_revision: expectedRevision }),
      }),
    );
  }

  async reviewAudit(
    key: string,
    status: string,
    note: string,
    fingerprint: string,
    expectedRevision: number,
  ): Promise<void> {
    await checked(
      await fetch(`/api/v1/data/audit/${encodeURIComponent(key)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ status, note, fingerprint, expected_revision: expectedRevision }),
      }),
    );
  }

  async decideItemFamily(
    name: string,
    decision: "accept" | "reject",
    columns: string[],
    expectedRevision: number,
  ): Promise<void> {
    await checked(
      await fetch(`/api/v1/data/item-families/${encodeURIComponent(name)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ decision, columns, expected_revision: expectedRevision }),
      }),
    );
  }

  async finishDatasetReview(expectedRevision: number): Promise<void> {
    await checked(
      await fetch("/api/v1/data/review/finish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_revision: expectedRevision }),
      }),
    );
  }

  async quickPlot(spec: QuickPlotSpec): Promise<QuickPlotResponse> {
    return responseJson(
      await fetch("/api/v1/data/quick-plot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async saveQuickPlot(
    spec: QuickPlotSpec & { name: string; expected_revision: number },
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/data/quick-plot/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async exportData(frame: "source" | "working"): Promise<{ blob: Blob; filename: string }> {
    const response = await checked(await fetch(`/api/v1/data/export?frame=${frame}`));
    return { blob: await response.blob(), filename: contentDispositionFilename(response) };
  }

  async applyScale(spec: ScaleApplySpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/measures/scales", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async previewScale(spec: ScaleApplySpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/measures/scales/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async runReliability(
    name: string,
    items: string[],
    scaleName: string | null,
    omega: boolean,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/measures/reliability", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          items,
          scale_name: scaleName,
          omega,
          omega_if_deleted: false,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async runFactor(spec: FactorRunSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/measures/factor", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async loadLanguageModels(): Promise<LanguageModelCatalogResponse> {
    return responseJson(await fetch("/api/v1/language/models"));
  }

  async downloadLanguageModel(modelId: string): Promise<void> {
    await checked(
      await fetch("/api/v1/language/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId, accept_download: true }),
      }),
    );
  }

  async previewLanguage(
    textFields: string[],
    modelId: string,
    includeProvisionalMap = true,
  ): Promise<LanguagePreviewResponse> {
    return responseJson(
      await fetch("/api/v1/language/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text_fields: textFields,
          model_id: modelId,
          local_files_only: true,
          include_provisional_map: includeProvisionalMap,
        }),
      }),
    );
  }

  async runRepresentation(spec: {
    strategy: "truncate" | "chunk_mean" | "chunk_weighted";
    normalize: boolean;
    acknowledge_truncation: boolean;
    batch_size: number;
    name: string;
    expected_revision: number;
  }): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/language/representations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async runProjection(spec: ProjectionRunSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/language/projections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async selectProjection(projectionId: string): Promise<void> {
    await checked(
      await fetch(`/api/v1/language/projections/${encodeURIComponent(projectionId)}/select`, {
        method: "POST",
      }),
    );
  }

  async runRepresentationComparison(
    spec: RepresentationComparisonSpec,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/language/comparisons", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async structureRuntime(): Promise<StructureRuntimeResponse> {
    return responseJson(await fetch("/api/v1/structure/runtime"));
  }

  async runStructure(spec: StructureRunSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/structure/discover", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async searchStructure(spec: StructureSearchSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/structure/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async buildStructureFigure(
    analysisId: string,
    spec: StructurePlotSpec,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch(`/api/v1/structure/${encodeURIComponent(analysisId)}/figures`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async annotateTopic(
    analysisId: string,
    topicId: number,
    label: string,
    note: string,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch(`/api/v1/structure/${encodeURIComponent(analysisId)}/topics`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          topic_id: topicId,
          label,
          note,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async materializeTopics(
    analysisId: string,
    prefix: string,
    includeDetails: boolean,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch(`/api/v1/structure/${encodeURIComponent(analysisId)}/materialize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prefix,
          include_details: includeDetails,
          replace: false,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async compareStructures(spec: StructureComparisonSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/structure/comparisons", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async runStructureStability(spec: StructureStabilitySpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/structure/stability", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async runModeling(spec: ModelingRunSpec): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/modeling/experiments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(spec),
      }),
    );
  }

  async loadFigureGallery(): Promise<FigureGalleryResponse> {
    return responseJson(await fetch("/api/v1/figure-gallery"));
  }

  async representationNeighbours(representationId: string, rowId: string): Promise<Neighbour[]> {
    return responseJson(
      await fetch(
        `/api/v1/representations/${encodeURIComponent(representationId)}/neighbours?row=${encodeURIComponent(rowId)}`,
      ),
    );
  }

  async lookupLanguageModel(reference: string): Promise<LanguageModelInfo> {
    return responseJson(
      await fetch("/api/v1/language/models/lookup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reference }),
      }),
    );
  }

  async loadSavedFigure(objectId: string): Promise<SavedFigureResponse> {
    return responseJson(
      await fetch("/api/v1/saved-figures/get", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ object_id: objectId }),
      }),
    );
  }

  async previewSavedFigure(
    objectId: string,
    appearance: SavedFigureAppearance,
  ): Promise<SavedFigureResponse> {
    return responseJson(
      await fetch("/api/v1/saved-figures/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ object_id: objectId, appearance }),
      }),
    );
  }

  async saveFigureRevision(
    objectId: string,
    name: string,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
    intentionalFork = false,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/saved-figures/revisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          object_id: objectId,
          name,
          appearance,
          expected_revision: expectedRevision,
          intentional_fork: intentionalFork,
        }),
      }),
    );
  }

  async composeMultipanel(
    name: string,
    sources: FigureSourceSpec[],
    columns: number,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
  ): Promise<AnalysisRunResponse> {
    return responseJson(
      await fetch("/api/v1/saved-figures/multipanels", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          sources,
          columns,
          appearance,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async previewMultipanel(
    name: string,
    sources: FigureSourceSpec[],
    columns: number,
    appearance: SavedFigureAppearance,
    expectedRevision: number,
  ): Promise<SavedFigureResponse> {
    return responseJson(
      await fetch("/api/v1/saved-figures/multipanels/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          sources,
          columns,
          appearance,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async savedFigureHtml(objectId: string, appearance?: SavedFigureAppearance): Promise<string> {
    const response = await checked(
      await fetch("/api/v1/saved-figures/html", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ object_id: objectId, appearance }),
      }),
    );
    return response.text();
  }

  async createReport(
    name: string,
    analysisIds: string[],
    researcherNote: string,
    expectedRevision: number,
  ): Promise<ReportResponse> {
    return responseJson(
      await fetch("/api/v1/reports", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          analysis_ids: analysisIds,
          researcher_note: researcherNote,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async editReportParagraph(
    reportId: string,
    paragraphId: string,
    text: string | null,
    generated: string,
    expectedRevision: number,
  ): Promise<ReportResponse> {
    return responseJson(
      await fetch("/api/v1/reports/paragraphs", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          report_id: reportId,
          paragraph_id: paragraphId,
          text,
          generated,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }
  async loadReportSupplement(reportId: string): Promise<string> {
    const body = await responseJson<{ html: string }>(
      await fetch("/api/v1/reports/supplement", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ report_id: reportId }),
      }),
    );
    return body.html;
  }
  async loadReport(reportId: string): Promise<ReportResponse> {
    return responseJson(
      await fetch("/api/v1/reports/get", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ report_id: reportId }),
      }),
    );
  }

  async reviseReport(
    reportId: string,
    name: string,
    blocks: ReportBlock[],
    researcherNote: string,
    expectedRevision: number,
  ): Promise<ReportResponse> {
    return responseJson(
      await fetch("/api/v1/reports/revisions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          report_id: reportId,
          name,
          blocks,
          researcher_note: researcherNote,
          expected_revision: expectedRevision,
        }),
      }),
    );
  }

  async previewReport(
    reportId: string,
    blocks: ReportBlock[],
    researcherNote: string,
  ): Promise<ReportResponse> {
    return responseJson(
      await fetch("/api/v1/reports/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ report_id: reportId, blocks, researcher_note: researcherNote }),
      }),
    );
  }

  async exportReport(
    reportId: string,
    format: "html" | "markdown" | "draft-html" | "draft-markdown",
  ): Promise<{ blob: Blob; filename: string }> {
    const response = await checked(
      await fetch(`/api/v1/reports/export/${format}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ report_id: reportId }),
      }),
    );
    return { blob: await response.blob(), filename: contentDispositionFilename(response) };
  }

  async previewFigure(figureId: string, spec: FigureSpec): Promise<FigureResponse> {
    return responseJson(
      await fetch("/api/v1/figures/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ figure_id: figureId, spec }),
      }),
    );
  }

  async reproduction(figureId: string): Promise<ReproductionResponse> {
    return responseJson(await fetch(`/api/v1/figures/${encodeURIComponent(figureId)}/code`));
  }

  async htmlExport(figureId: string, spec: FigureSpec): Promise<string> {
    const response = await checked(
      await fetch("/api/v1/figures/html", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ figure_id: figureId, spec }),
      }),
    );
    return response.text();
  }
}

function staticPreview(bundle: WorkspaceBundle, spec: FigureSpec): FigureResponse {
  if (!bundle.figure)
    throw new DataSourceError("figure_missing", "The static fixture has no figure.");
  const observations = bundle.observations.observations;
  const prior = bundle.figure.figure;
  const values = observations.map((item) => item.metadata[spec.color_by]);
  const numericColor =
    spec.color_by !== "none" &&
    values.every((value) => value === null || typeof value === "number");
  const categoricalLevels =
    spec.color_by === "none" || numericColor
      ? []
      : [...new Set(values.map((value) => (value === null ? "Missing" : String(value))))];
  if (categoricalLevels.length > 24)
    throw new DataSourceError(
      "figure_color_invalid",
      "Choose a color variable with no more than 24 displayed levels.",
    );
  const baseTrace = (selected: typeof observations, name: string) => ({
    type: "scatter",
    mode: spec.show_labels ? "markers+text" : "markers",
    name,
    x: selected.map((item) => item.x),
    y: selected.map((item) => item.y),
    customdata: selected.map((item) => [item.id]),
    text: selected.map((item) => (spec.show_labels ? item.source_index : "")),
    textposition: "top center",
    marker: {
      size: spec.point_size,
      opacity: spec.opacity,
      color: "#4f8f91",
      line: { width: 1.5, color: "#fff" },
    },
  });
  const data =
    spec.color_by === "none"
      ? [
          {
            type: "scatter",
            mode: spec.show_labels ? "markers+text" : "markers",
            name: "All observations",
            x: observations.map((item) => item.x),
            y: observations.map((item) => item.y),
            customdata: observations.map((item) => [item.id]),
            text: observations.map((item) => (spec.show_labels ? item.source_index : "")),
            textposition: "top center",
            marker: {
              size: spec.point_size,
              opacity: spec.opacity,
              color: "#4f8f91",
              line: { width: 1.5, color: "#fff" },
            },
          },
        ]
      : numericColor
        ? [
            {
              ...baseTrace(observations, spec.color_by),
              marker: {
                ...baseTrace(observations, spec.color_by).marker,
                color: values,
                colorscale: "Viridis",
                showscale: true,
                colorbar: { title: spec.color_by.replaceAll("_", " ") },
              },
            },
          ]
        : categoricalLevels.map((level) =>
            baseTrace(
              observations.filter(
                (item) =>
                  (item.metadata[spec.color_by] === null
                    ? "Missing"
                    : String(item.metadata[spec.color_by])) === level,
              ),
              level,
            ),
          );
  return {
    ...bundle.figure,
    spec,
    figure: {
      data,
      layout: { ...prior.layout, title: { text: spec.title, x: 0.02, xanchor: "left" } },
    },
  };
}

export class StaticFixtureDataSource implements DataSource {
  readonly mode = "static" as const;
  private details: Record<string, ObjectDetailResponse> = {};
  private reports: Record<string, ReportResponse> = {};
  private bundle?: WorkspaceBundle;
  async loadWorkspace(): Promise<WorkspaceBundle> {
    const bundle = structuredClone(staticBundle) as unknown as WorkspaceBundle;
    bundle.project.revision ??= 0;
    bundle.project.data_hash ??= bundle.figure?.provenance.project_data_hash ?? "static-fixture";
    bundle.project.dataset_name ??= "synthetic_narratives.csv";
    bundle.project.dirty = false;
    bundle.project.objects = bundle.project.objects.map((item) => ({
      ...item,
      parent_ids: item.parent_ids ?? (item.parent_id ? [item.parent_id] : []),
      search_text: item.search_text ?? `${item.name} ${item.kind}`,
      revision: item.revision ?? 0,
    }));
    this.details = bundle.object_details ?? {};
    this.reports = bundle.reports ?? {};
    this.bundle = structuredClone(bundle);
    return bundle;
  }
  async loadObservations(query: ObservationQuery = {}): Promise<ObservationsResponse> {
    if (!this.bundle) await this.loadWorkspace();
    const source = structuredClone(this.bundle!.observations);
    const needle = query.search?.trim().toLowerCase() ?? "";
    const pairs = [
      [query.group_column, query.group_value],
      [query.time_column, query.time_value],
      [query.eligibility_column, query.eligibility_value],
    ];
    let rows = source.observations.filter((item) => {
      if (
        needle &&
        !`${item.source_index} ${Object.values(item.texts).join(" ")} ${Object.values(item.metadata).join(" ")}`
          .toLowerCase()
          .includes(needle)
      )
        return false;
      return pairs.every(
        ([column, value]) =>
          !column || value === "" || String(item.metadata[column!] ?? "") === value,
      );
    });
    if (query.sort_by)
      rows.sort(
        (left, right) =>
          String(left.metadata[query.sort_by!] ?? "").localeCompare(
            String(right.metadata[query.sort_by!] ?? ""),
          ) * (query.sort_direction === "desc" ? -1 : 1),
      );
    const offset = query.offset ?? 0;
    const limit = query.limit ?? 100;
    const participantField =
      source.participant_field ??
      ["participant_id", "subject_id", "person_id"].find((field) =>
        source.observations.some((item) => item.metadata[field] != null),
      );
    const distinctParticipants = participantField
      ? new Set(
          rows
            .map((item) => item.metadata[participantField])
            .filter((value) => value != null && value !== ""),
        ).size
      : undefined;
    return {
      ...source,
      offset,
      limit,
      filtered_total: rows.length,
      distinct_participants: distinctParticipants,
      participant_field: participantField,
      observations: rows.slice(offset, offset + limit),
      sort_by: query.sort_by ?? "",
      sort_direction: query.sort_direction ?? "asc",
      applied_filters: {},
    };
  }
  async loadObject(objectId: string): Promise<ObjectDetailResponse | null> {
    return structuredClone(this.details[objectId] ?? null);
  }
  async inspectObjectImpact(): Promise<null> {
    return null;
  }
  async setObjectArchived(): Promise<void> {
    return this.unavailable();
  }
  async renameObject(): Promise<void> {
    return this.unavailable();
  }
  async deleteObject(): Promise<void> {
    return this.unavailable();
  }
  private unavailable(): never {
    throw new DataSourceError(
      "static_read_only",
      "Project imports and exports require the local Python application.",
    );
  }
  async createFromDataset(): Promise<WorkspaceBundle> {
    return this.unavailable();
  }
  async openArchive(): Promise<WorkspaceBundle> {
    return this.unavailable();
  }
  async loadExample(): Promise<WorkspaceBundle> {
    const loaded = await this.loadWorkspace();
    return loaded;
  }
  async exportArchive(): Promise<null> {
    return null;
  }
  async loadDatasetReview(): Promise<DatasetReview | null> {
    if (!this.bundle) await this.loadWorkspace();
    return structuredClone(this.bundle!.dataset_review ?? null);
  }
  async updateRole(): Promise<void> {
    return this.unavailable();
  }
  async confirmTextLanguage(): Promise<void> {
    return this.unavailable();
  }
  async reviewAudit(): Promise<void> {
    return this.unavailable();
  }
  async decideItemFamily(): Promise<void> {
    return this.unavailable();
  }
  async finishDatasetReview(): Promise<void> {
    return this.unavailable();
  }
  async quickPlot(): Promise<null> {
    return null;
  }
  async saveQuickPlot(): Promise<null> {
    return null;
  }
  async exportData(): Promise<null> {
    return null;
  }
  async applyScale(): Promise<null> {
    return null;
  }
  async previewScale(): Promise<null> {
    return null;
  }
  async runReliability(): Promise<null> {
    return null;
  }
  async runFactor(): Promise<null> {
    return null;
  }
  async loadLanguageModels(): Promise<null> {
    return null;
  }
  async downloadLanguageModel(): Promise<void> {
    return this.unavailable();
  }
  async previewLanguage(): Promise<null> {
    return null;
  }
  async runRepresentation(): Promise<null> {
    return null;
  }
  async runProjection(): Promise<null> {
    return null;
  }
  async selectProjection(): Promise<void> {
    return this.unavailable();
  }
  async runRepresentationComparison(): Promise<null> {
    return null;
  }
  async structureRuntime(): Promise<null> {
    return null;
  }
  async searchStructure(): Promise<null> {
    return null;
  }
  async runStructure(): Promise<null> {
    return null;
  }
  async buildStructureFigure(): Promise<null> {
    return null;
  }
  async annotateTopic(): Promise<null> {
    return null;
  }
  async materializeTopics(): Promise<null> {
    return null;
  }
  async compareStructures(): Promise<null> {
    return null;
  }
  async runStructureStability(): Promise<null> {
    return null;
  }
  async runModeling(): Promise<null> {
    return null;
  }
  async representationNeighbours(): Promise<null> {
    return null;
  }
  async lookupLanguageModel(): Promise<null> {
    return null;
  }
  async loadFigureGallery(): Promise<FigureGalleryResponse | null> {
    if (!this.bundle) await this.loadWorkspace();
    return structuredClone(this.bundle!.figure_gallery ?? { entries: [] });
  }

  async loadSavedFigure(objectId: string): Promise<SavedFigureResponse | null> {
    if (!this.bundle) await this.loadWorkspace();
    return structuredClone(this.bundle!.saved_figures?.[objectId] ?? null);
  }
  async previewSavedFigure(): Promise<null> {
    return null;
  }
  async saveFigureRevision(): Promise<null> {
    return null;
  }
  async composeMultipanel(): Promise<null> {
    return null;
  }
  async previewMultipanel(): Promise<null> {
    return null;
  }
  async savedFigureHtml(): Promise<null> {
    return null;
  }
  async createReport(): Promise<null> {
    return null;
  }
  async loadReport(reportId: string): Promise<ReportResponse | null> {
    return structuredClone(this.reports[reportId] ?? null);
  }
  async editReportParagraph(): Promise<null> {
    return null;
  }
  async loadReportSupplement(reportId: string): Promise<string | null> {
    return this.reports[reportId]?.html ?? null;
  }
  async reviseReport(): Promise<null> {
    return null;
  }
  async previewReport(): Promise<null> {
    return null;
  }
  async exportReport(): Promise<null> {
    return null;
  }
  async previewFigure(
    _figureId: string,
    spec: FigureSpec,
    current: WorkspaceBundle,
  ): Promise<FigureResponse> {
    return staticPreview(current, spec);
  }
  async reproduction(): Promise<ReproductionResponse | null> {
    if (!this.bundle) await this.loadWorkspace();
    return structuredClone(this.bundle!.reproduction ?? null);
  }
  async htmlExport(): Promise<null> {
    return null;
  }
}

export function configuredDataSource(): DataSource {
  return import.meta.env.VITE_NLPSYCH_DATA_SOURCE === "static"
    ? new StaticFixtureDataSource()
    : new ApiDataSource();
}
