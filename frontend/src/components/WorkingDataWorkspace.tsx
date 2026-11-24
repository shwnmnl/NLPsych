import { useEffect, useState } from "react";
import type {
  DatasetReview,
  FigureResponse,
  LanguagePreviewResponse,
  Observation,
  ObservationsResponse,
  ProjectResponse,
} from "../types/contracts";
import type { DataSource } from "../services/dataSource";
import type { WorkingDataScope } from "../workspace/types";
import { DataTable } from "./DataTable";
import { DerivedDescriptivesGlossary } from "./DerivedDescriptivesGlossary";
import { ProjectionMap, ProvisionalProjectionMap } from "./ProjectionMap";
import { WorkingDataQuickPlot } from "./WorkingDataQuickPlot";

type View = "table" | "map" | "split";

export function WorkingDataWorkspace({
  source,
  project,
  observations,
  figure,
  provisionalPreview,
  provisionalState,
  provisionalError,
  review,
  selected,
  selectedId,
  textField,
  view,
  scope,
  loading,
  staticMode,
  onSelect,
  onTextField,
  onView,
  onSort,
  onLoadMore,
  onReview,
  onPreparePreview,
  onConfigureLanguage,
  onSelectProjection,
  onCreateProjection,
  onOpenFigure,
  onQuickPlotSaved,
}: {
  source: DataSource;
  project: ProjectResponse;
  observations: ObservationsResponse;
  figure: FigureResponse | null;
  review: DatasetReview | null | undefined;
  provisionalPreview?: LanguagePreviewResponse;
  provisionalState: "idle" | "working" | "ready" | "blocked";
  provisionalError: string;
  selected?: Observation;
  selectedId: string;
  textField: string;
  view: View;
  scope: WorkingDataScope;
  loading: boolean;
  staticMode: boolean;
  onSelect: (id: string) => void;
  onTextField: (id: string) => void;
  onView: (view: View) => void;
  onSort: (field: string) => void;
  onLoadMore: () => void;
  onReview: () => void;
  onPreparePreview: () => void;
  onConfigureLanguage: () => void;
  onOpenFigure: () => void;
  onSelectProjection: (projectionId: string) => Promise<void> | void;
  onCreateProjection: (representationId: string) => Promise<void> | void;
  onQuickPlotSaved: (figureId: string) => Promise<void> | void;
}) {
  const filteredTotal = observations.filtered_total ?? observations.total;
  const hasMore = observations.observations.length < filteredTotal;
  const completed = review?.review_status === "complete";
  const openFindings =
    review?.diagnostics.filter((item) => item.review_status === "Open").length ?? 0;
  const unconfirmedLanguages =
    review?.columns.filter((item) => item.role === "text" && !item.language_confirmed).length ?? 0;
  const suggestedFamilies =
    review?.item_families.filter((item) => item.status === "suggested").length ?? 0;
  const actionableChecks = openFindings + unconfirmedLanguages + suggestedFamilies;
  const savedRepresentation = project.objects.some(
    (item) =>
      item.kind === "representation" && item.status !== "archived" && item.status !== "stale",
  );
  const workingColumns =
    review?.working_columns ??
    new Set(
      observations.observations.flatMap((item) => [
        ...Object.keys(item.metadata),
        ...Object.keys(item.texts),
      ]),
    ).size;
  const mapApplicable = Boolean(figure || textField);
  const effectiveView: View = mapApplicable ? view : "table";
  const provisionalReady =
    provisionalState === "ready" && Boolean(provisionalPreview?.provisional_figure);
  const mapStatus = figure
    ? `Saved projection · review ${completed ? "complete" : "incomplete"}`
    : `Preliminary · review ${completed ? "complete" : "incomplete"} · not saved`;
  const representations = project.objects.filter(
    (item) =>
      item.kind === "representation" && item.status !== "archived" && item.status !== "stale",
  );
  const projections = project.objects.filter(
    (item) =>
      item.analysis_type === "projection" &&
      item.status !== "archived" &&
      item.status !== "stale" &&
      Number(item.computation_identity?.dimensions ?? 2) === 2,
  );
  const activeProjectionId = figure?.provenance.source_projection_id ?? "";
  const activeRepresentationId =
    figure?.provenance.source_representation_id ?? representations[0]?.id ?? "";
  const [mapRepresentationId, setMapRepresentationId] = useState(activeRepresentationId);
  const [mapWorking, setMapWorking] = useState(false);
  useEffect(() => {
    if (activeRepresentationId) setMapRepresentationId(activeRepresentationId);
  }, [activeRepresentationId]);
  const representationName = (projection: (typeof projections)[number]) => {
    const sourceId = String(
      projection.computation_identity?.source_representation_id ?? projection.parent_ids[0] ?? "",
    );
    return representations.find((item) => item.id === sourceId)?.name ?? "saved representation";
  };
  async function selectProjection(projectionId: string) {
    if (!projectionId || projectionId === activeProjectionId) return;
    setMapWorking(true);
    try {
      await onSelectProjection(projectionId);
    } finally {
      setMapWorking(false);
    }
  }
  async function createProjection() {
    if (!mapRepresentationId) return;
    setMapWorking(true);
    try {
      await onCreateProjection(mapRepresentationId);
    } finally {
      setMapWorking(false);
    }
  }

  const provisionalMap =
    provisionalReady && provisionalPreview?.provisional_figure ? (
      <ProvisionalProjectionMap
        figure={provisionalPreview.provisional_figure}
        observations={observations.observations}
        selectedId={selectedId}
        onSelect={onSelect}
      />
    ) : (
      <div className={`provisional-map-state ${provisionalState}`} role="status">
        <strong>
          {provisionalState === "working"
            ? "Preparing a preliminary semantic map…"
            : provisionalState === "blocked"
              ? "Preliminary map unavailable"
              : "Preliminary semantic map not prepared"}
        </strong>
        <p>
          {provisionalState === "working"
            ? "A cached local model is representing eligible text and fitting a temporary PCA view. The table remains available while this runs."
            : provisionalPreview?.provisional_message ||
              provisionalError ||
              "Prepare an unsaved local preview, or configure and verify a representation in Language."}
        </p>
        {provisionalState !== "working" && (
          <div className="button-row">
            <button className="button" disabled={staticMode} onClick={onPreparePreview}>
              {provisionalState === "blocked"
                ? "Try preliminary map again"
                : "Prepare preliminary map"}
            </button>
            <button className="button" disabled={staticMode} onClick={onConfigureLanguage}>
              Configure in Language
            </button>
          </div>
        )}
      </div>
    );

  return (
    <section aria-labelledby="explorer-title" className="working-data-workspace">
      <div className="eyebrow">Project / Working Data</div>
      <div className="title-row">
        <div>
          <h1 id="explorer-title">
            {project.synthetic ? "Explore prepared narratives" : "Explore project observations"}
          </h1>
          <p>
            Inspect the saved projection, retain one record as context, and browse every column in
            the current working dataframe.
          </p>
        </div>
        <span className="badge">
          {project.synthetic ? "Synthetic demonstration" : "Local source data"}
        </span>
      </div>
      <section
        className={`review-status-card ${completed ? "complete" : "open"}`}
        aria-label="Dataset review status"
      >
        <div>
          <p className="overline">Dataset review</p>
          <h2>
            {completed
              ? "Review checkpoint recorded"
              : actionableChecks
                ? "Review requires attention"
                : savedRepresentation
                  ? "Ready to complete review"
                  : "Ready to save the first representation"}
          </h2>
          <p>
            {completed
              ? `Roles, language and quality decisions are recorded.${savedRepresentation ? " A reusable text representation is available in the project." : " No text representation was saved during review."}`
              : actionableChecks
                ? `${actionableChecks} role, language, quality or questionnaire check${actionableChecks === 1 ? "" : "s"} require attention. Preliminary exploration remains available while you review.`
                : savedRepresentation
                  ? "No metadata checks require attention. Record the review checkpoint when ready."
                  : "No metadata checks require attention. Confirm how long texts should be handled, then save the preliminary encoding as a reusable project object."}
          </p>
        </div>
        <div className="review-status-actions">
          <button className="button primary" disabled={staticMode} onClick={onReview}>
            {completed
              ? "Reopen review"
              : actionableChecks
                ? "Start review"
                : savedRepresentation
                  ? "Complete review"
                  : "Prepare representation"}
          </button>
        </div>
      </section>
      <div className="stats working-data-stats">
        <div>
          <strong>{observations.total}</strong>
          <span>Working rows</span>
        </div>
        <div>
          <strong>{workingColumns}</strong>
          <span>Working columns</span>
        </div>
        <div>
          <strong>{observations.distinct_participants ?? "—"}</strong>
          <span>
            {observations.participant_field
              ? `Distinct ${observations.participant_field}`
              : "Distinct participants unknown"}
          </span>
        </div>
        <div>
          <strong>{observations.observations.length}</strong>
          <span>Rows currently loaded</span>
        </div>
      </div>

      <section
        className="card explorer-card observation-explorer"
        aria-labelledby="observation-explorer-title"
      >
        <div className="explorer-toolbar">
          <div>
            <p className="overline">Observation explorer</p>
            <h2 id="observation-explorer-title">Map and narrative table</h2>
            <p>
              {loading
                ? "Loading the next bounded page…"
                : `${observations.observations.length} of ${filteredTotal} observations loaded`}
            </p>
          </div>
          <div className="segments" role="group" aria-label="Dataset view">
            {(["table", "map", "split"] as View[]).map((option) => (
              <button
                key={option}
                disabled={!mapApplicable && option !== "table"}
                title={
                  !mapApplicable && option !== "table"
                    ? "Assign a text field in Data Review to prepare a semantic map"
                    : undefined
                }
                className={effectiveView === option ? "active" : ""}
                onClick={() => onView(option)}
                aria-pressed={effectiveView === option}
              >
                {option === "map" ? "Map" : option[0].toUpperCase() + option.slice(1)}
              </button>
            ))}
          </div>
        </div>
        {!mapApplicable && (
          <div className="inline-note">
            Map and Split require a text field. Start Data Review to confirm or assign one.
          </div>
        )}
        <div className={effectiveView === "split" ? "split-view" : "single-view"}>
          {effectiveView !== "map" && (
            <section className="pane" aria-label="Participant and text table">
              <div className="pane-head">
                <h3>Participants and text</h3>
                <span className="chip">Narrative view</span>
              </div>
              <DataTable
                compact
                observations={observations.observations}
                selectedId={selectedId}
                participantField={observations.participant_field}
                textField={textField}
                sortBy={scope.sort_by}
                sortDirection={scope.sort_direction}
                loading={loading}
                hasMore={hasMore}
                onSort={onSort}
                onLoadMore={onLoadMore}
                onSelect={onSelect}
              />
            </section>
          )}
          {effectiveView !== "table" && (
            <section className="pane" aria-label="Projection map">
              <div className="pane-head">
                <h3>{figure ? "Saved projection" : "Preliminary semantic map"}</h3>
                <span className="chip">{mapStatus}</span>
              </div>
              {!staticMode && (
                <div className="map-source-controls">
                  <label>
                    Map shown
                    <select
                      aria-label="Map shown"
                      value={activeProjectionId}
                      disabled={mapWorking || projections.length === 0}
                      onChange={(event) => void selectProjection(event.target.value)}
                    >
                      {projections.length === 0 && <option value="">No saved map yet</option>}
                      {projections.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.name} · {representationName(item)}
                        </option>
                      ))}
                    </select>
                  </label>
                  <div className="map-create-control">
                    <label>
                      Create a PCA map from
                      <select
                        aria-label="Representation for new map"
                        value={mapRepresentationId}
                        disabled={mapWorking || representations.length === 0}
                        onChange={(event) => setMapRepresentationId(event.target.value)}
                      >
                        {representations.length === 0 && (
                          <option value="">Save a representation first</option>
                        )}
                        {representations.map((item) => (
                          <option key={item.id} value={item.id}>
                            {item.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <button
                      className="button"
                      disabled={mapWorking || !mapRepresentationId}
                      onClick={() => void createProjection()}
                    >
                      {mapWorking ? "Updating…" : "Create map"}
                    </button>
                  </div>
                  <p>
                    Changing an embedding model does not silently replace this map. Save its
                    representation, then create or select the corresponding projection here.
                  </p>
                </div>
              )}
              {figure ? (
                <ProjectionMap
                  figure={figure}
                  observations={observations.observations}
                  selectedId={selectedId}
                  onSelect={onSelect}
                />
              ) : (
                provisionalMap
              )}
            </section>
          )}
        </div>
        <div className="explorer-footer">
          <span>
            {hasMore
              ? "Scroll downward to load the next bounded page."
              : `All ${filteredTotal} observations are available.`}
          </span>
          {figure && (
            <button className="button primary" onClick={onOpenFigure}>
              Open figure editor →
            </button>
          )}
        </div>
      </section>

      {selected && textField && (
        <section className="card selected-card selected-text-card">
          <div>
            <p className="overline">Selected text · {selected.source_index}</p>
            <p>{selected.texts[textField]}</p>
          </div>
          <div className="selected-text-controls">
            {project.text_fields.length > 1 && (
              <label>
                Text field
                <select value={textField} onChange={(event) => onTextField(event.target.value)}>
                  {project.text_fields.map((field) => (
                    <option key={field.id} value={field.id}>
                      {field.label}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <span className="chip">Context only</span>
          </div>
        </section>
      )}

      <section
        className="card explorer-card working-dataframe"
        aria-labelledby="working-dataframe-title"
      >
        <div className="explorer-toolbar">
          <div>
            <p className="overline">Current working data</p>
            <h2 id="working-dataframe-title">Complete working dataframe</h2>
            <p>
              {loading
                ? "Loading the next bounded page…"
                : `${observations.observations.length} of ${filteredTotal} rows loaded · all ${workingColumns} working columns available`}
            </p>
          </div>
        </div>
        <div className="working-data-summary-grid">
          <div className="working-data-left-stack">
            <section className="pane" aria-label="Working dataframe">
              <div className="pane-head">
                <h3>Working dataframe</h3>
                <span className="chip">All {workingColumns} columns</span>
              </div>
              <DataTable
                observations={observations.observations}
                selectedId={selectedId}
                sortBy={scope.sort_by}
                sortDirection={scope.sort_direction}
                loading={loading}
                hasMore={hasMore}
                onSort={onSort}
                onLoadMore={onLoadMore}
                onSelect={onSelect}
              />
            </section>
            <DerivedDescriptivesGlossary review={review} />
          </div>
          <WorkingDataQuickPlot
            key={project.id}
            source={source}
            observations={observations.observations}
            review={review}
            textField={textField}
            projectRevision={project.revision}
            onSaved={onQuickPlotSaved}
          />
        </div>
        <div className="explorer-footer">
          <span>
            {hasMore
              ? "Scroll downward to load the next bounded page; scroll sideways to inspect every column."
              : `All ${filteredTotal} working rows are available.`}
          </span>
        </div>
      </section>
    </section>
  );
}
