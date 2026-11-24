import { useEffect, useMemo, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { ObjectDetailResponse, ProjectResponse, Scalar } from "../types/contracts";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const display = (value: Scalar | undefined) =>
  value === null || value === undefined || value === ""
    ? "—"
    : typeof value === "number" && !Number.isInteger(value)
      ? value.toFixed(3)
      : String(value);
const figureLabels: Record<string, string> = {
  document_map: "Document map",
  topic_sizes: "Topic sizes",
  barchart: "Term bars",
  intertopic_map: "Topic relationships",
  heatmap: "Topic heatmap",
  hierarchy: "Topic hierarchy",
  term_rank: "Term ranks",
  documents: "BERTopic document view",
};
const figureLabel = (name: string) => figureLabels[name] ?? name.replaceAll("_", " ");

export function StructureResultViewer({
  detail,
  source,
  project,
  onChanged,
  onOpenObject,
  onOpenStructure,
}: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  project?: ProjectResponse;
  onChanged?: () => Promise<void>;
  onOpenObject: (id: string) => void;
  onOpenStructure?: (id: string, mode?: "compare" | "stability") => void;
}) {
  const { view } = detail;
  if (detail.analysis_type === "structure_comparison")
    return (
      <section className="object-viewer structure-result" data-viewer-type="structure-comparison">
        <div className="eyebrow">Topic solution comparison / saved</div>
        <div className="title-row">
          <div>
            <h1>{detail.object.name}</h1>
            <p>{view.purpose}</p>
          </div>
          <span className="badge">No refit</span>
        </div>
        <div className="viewer-metrics">
          {view.metrics.map((metric) => (
            <div key={metric.label}>
              <span>{metric.label}</span>
              <strong>{display(metric.value)}</strong>
            </div>
          ))}
        </div>
        {view.sections.map((section) => (
          <section className="card" key={section.title}>
            <p className="overline">Scientific boundary</p>
            <h2>{section.title}</h2>
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        ))}
        <div className="comparison-grid">
          {["topic_matches", "topic_overlaps", "changed_assignments"].map(
            (name) =>
              view.tables[name] && (
                <ScientificTable
                  key={name}
                  name={name.replaceAll("_", " ")}
                  table={view.tables[name]}
                />
              ),
          )}
        </div>
        <section className="card related-objects">
          <h2>Compared solutions</h2>
          <div className="related-grid">
            {view.related.map((item) => (
              <button key={item.id} onClick={() => onOpenObject(item.id)}>
                <span>{item.kind}</span>
                <strong>{item.name}</strong>
              </button>
            ))}
          </div>
        </section>
      </section>
    );
  if (detail.analysis_type === "structure_stability")
    return (
      <section className="object-viewer structure-result" data-viewer-type="structure-stability">
        <div className="eyebrow">Topic sensitivity / saved</div>
        <div className="title-row">
          <div>
            <h1>{detail.object.name}</h1>
            <p>{view.purpose}</p>
          </div>
          <span className="badge">Bounded reruns</span>
        </div>
        <div className="viewer-metrics">
          {view.metrics.map((metric) => (
            <div key={metric.label}>
              <span>{metric.label}</span>
              <strong>{display(metric.value)}</strong>
            </div>
          ))}
        </div>
        {view.sections.map((section) => (
          <section className="card" key={section.title}>
            <h2>{section.title}</h2>
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        ))}
        {Object.entries(view.tables).map(([name, table]) => (
          <ScientificTable key={name} name={name.replaceAll("_", " ")} table={table} />
        ))}
      </section>
    );

  const topicRows = view.tables.topics?.records ?? [];
  const assignmentRows = view.tables.assignments?.records ?? [];
  const annotations = new Map(
    (view.tables.annotations?.records ?? []).map((row) => [Number(row.topic_id), row]),
  );
  const firstTopic = Number(
    topicRows.find((row) => Number(row.topic_id) !== -1)?.topic_id ?? topicRows[0]?.topic_id ?? -1,
  );
  const [selectedTopic, setSelectedTopic] = useState(firstTopic);
  const [showOnly, setShowOnly] = useState(false);
  const [selectedDocument, setSelectedDocument] = useState("");
  const [label, setLabel] = useState("");
  const [note, setNote] = useState("");
  const [prefix, setPrefix] = useState("topics");
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const figureNames = Object.keys(view.figures ?? {});
  const readOnly = source?.mode === "static" || !onChanged;
  const [selectedFigure, setSelectedFigure] = useState(
    view.figures?.document_map ? "document_map" : (figureNames[0] ?? ""),
  );
  const [plotType, setPlotType] = useState<
    "barchart" | "intertopic_map" | "heatmap" | "hierarchy" | "term_rank" | "documents"
  >("barchart");
  const [plotScope, setPlotScope] = useState<"all" | "selected">("all");
  useEffect(() => {
    if (!view.figures?.[selectedFigure])
      setSelectedFigure(view.figures?.document_map ? "document_map" : (figureNames[0] ?? ""));
  }, [detail.object.revision, figureNames.join("|"), selectedFigure]);
  useEffect(() => {
    const annotation = annotations.get(selectedTopic);
    setLabel(String(annotation?.researcher_name ?? ""));
    setNote(String(annotation?.researcher_note ?? ""));
  }, [selectedTopic, detail.object.revision]);
  const visibleAssignments = assignmentRows.filter(
    (row) => selectedTopic === -999 || Number(row.topic_id) === selectedTopic,
  );
  const selectedSavedFigure = view.figures?.[selectedFigure] ?? view.figure;
  const mapData = useMemo(
    () =>
      (selectedSavedFigure?.data ?? []).map((trace) => {
        if (selectedFigure !== "document_map") return trace;
        const isSelected =
          selectedTopic === -1
            ? String(trace.name).startsWith("Noise")
            : trace.name === `Topic ${selectedTopic}`;
        return {
          ...trace,
          visible: showOnly && !isSelected ? false : true,
          marker: {
            ...((trace.marker as Record<string, unknown>) ?? {}),
            opacity: isSelected ? 0.95 : 0.18,
            size: isSelected ? 11 : 7,
          },
        };
      }),
    [selectedSavedFigure, selectedFigure, selectedTopic, showOnly],
  );
  async function saveAnnotation() {
    if (!source || !project || !onChanged) return;
    setBusy("annotation");
    setMessage("");
    try {
      await source.annotateTopic(detail.object.id, selectedTopic, label, note, project.revision);
      await onChanged();
      setMessage("Researcher annotation saved without refitting or changing raw topic IDs.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function materialize() {
    if (!source || !project || !onChanged) return;
    setBusy("materialize");
    setMessage("");
    try {
      const response = await source.materializeTopics(
        detail.object.id,
        prefix,
        true,
        project.revision,
      );
      await onChanged();
      setMessage(
        `Created aligned working variables: ${response?.created_variables.join(", ") || "none"}. Source data remain unchanged.`,
      );
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function buildFigure() {
    if (!source || !project || !onChanged) return;
    setBusy("figure");
    setMessage("");
    try {
      const topics = plotScope === "selected" && selectedTopic >= 0 ? [selectedTopic] : [];
      const response = await source.buildStructureFigure(detail.object.id, {
        plot_type: plotType,
        topics,
        top_n_topics: topics.length ? null : 12,
        n_words: 10,
        expected_revision: project.revision,
      });
      await onChanged();
      const generated = Object.keys(response?.figures ?? {}).find(
        (name) => name.startsWith(plotType) && !figureNames.includes(name),
      );
      if (generated) setSelectedFigure(generated);
      setMessage("Figure generated from the fitted topic model and saved with this solution.");
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  return (
    <section className="object-viewer structure-result" data-viewer-type="structure">
      <div className="eyebrow">Topic discovery / saved</div>
      <div className="title-row">
        <div>
          <h1>{detail.object.name}</h1>
          <p>{view.purpose}</p>
        </div>
        <span className="badge">Revision {detail.object.revision}</span>
      </div>
      {view.notices.map((item) => (
        <div className="inline-note warning" key={item}>
          {item}
        </div>
      ))}
      <div className="object-actions">
        {onOpenStructure && (
          <>
            <button
              className="button primary"
              onClick={() => onOpenStructure(detail.object.id, "compare")}
            >
              Compare with another solution…
            </button>
            <button
              className="button"
              onClick={() => onOpenStructure(detail.object.id, "stability")}
            >
              Run sensitivity…
            </button>
          </>
        )}
        {view.related
          .filter((item) => item.kind === "representation")
          .map((item) => (
            <button className="button" key={item.id} onClick={() => onOpenObject(item.id)}>
              Source · {item.name}
            </button>
          ))}
      </div>
      <div className="viewer-metrics">
        {view.metrics.map((metric) => (
          <div key={metric.label}>
            <span>{metric.label}</span>
            <strong>{display(metric.value)}</strong>
          </div>
        ))}
      </div>
      <div className="topic-inspection-layout">
        <aside className="card topic-browser">
          <p className="overline">Topics</p>
          <h2>Browse memberships</h2>
          <button
            className={`topic-row ${selectedTopic === -999 ? "active" : ""}`}
            onClick={() => {
              setSelectedTopic(-999);
              setShowOnly(false);
            }}
          >
            Clear selection
          </button>
          {topicRows.map((row) => {
            const id = Number(row.topic_id);
            const annotation = annotations.get(id);
            return (
              <button
                className={`topic-row ${selectedTopic === id ? "active" : ""}`}
                key={id}
                onClick={() => setSelectedTopic(id)}
              >
                <span>
                  <strong>
                    {id === -1
                      ? "Noise / unassigned"
                      : String(annotation?.researcher_name || `Topic ${id}`)}
                  </strong>
                  <small>
                    Raw ID {id} · {display(row.count)} documents
                  </small>
                </span>
                <b>
                  {String(row.top_terms ?? "")
                    .split(",")
                    .slice(0, 3)
                    .join(", ")}
                </b>
              </button>
            );
          })}
        </aside>
        <div className="topic-evidence">
          {selectedSavedFigure && (
            <section className="card viewer-figure">
              <div className="viewer-card-head">
                <div>
                  <p className="overline">Python Plotly · saved with solution</p>
                  <h2>{figureLabel(selectedFigure)}</h2>
                  <p>
                    {selectedFigure === "document_map"
                      ? `Two-component PCA display of original embeddings; clustering used ${String(detail.settings.cluster_reduce_method ?? "a separately recorded space")}.`
                      : "This figure is derived from the saved topic solution; it does not refit or change topic memberships."}
                  </p>
                </div>
                <div className="structure-figure-controls">
                  <label>
                    Figure
                    <select
                      aria-label="Topic figure"
                      value={selectedFigure}
                      onChange={(event) => setSelectedFigure(event.target.value)}
                    >
                      {figureNames.map((name) => (
                        <option value={name} key={name}>
                          {figureLabel(name)}
                        </option>
                      ))}
                    </select>
                  </label>
                  {selectedFigure === "document_map" && (
                    <label className="check">
                      <input
                        type="checkbox"
                        checked={showOnly}
                        disabled={selectedTopic === -999}
                        onChange={(event) => setShowOnly(event.target.checked)}
                      />
                      Show only selected
                    </label>
                  )}
                </div>
              </div>
              <Plot
                data={mapData as never}
                layout={{ ...selectedSavedFigure.layout, autosize: true } as never}
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                className="viewer-plot"
                onClick={
                  selectedFigure === "document_map"
                    ? (event) => setSelectedDocument(String(event.points[0]?.customdata?.[0] ?? ""))
                    : undefined
                }
              />
            </section>
          )}
          <section className="card topic-documents">
            <div className="viewer-card-head">
              <div>
                <p className="overline">Identity-aligned source text</p>
                <h2>
                  {selectedTopic === -999
                    ? "All loaded assignments"
                    : selectedTopic === -1
                      ? "Noise documents"
                      : `Topic ${selectedTopic} documents`}
                </h2>
              </div>
              <span className="chip">{visibleAssignments.length} loaded</span>
            </div>
            <div className="topic-document-list">
              {visibleAssignments.map((row) => (
                <button
                  key={String(row.document_id)}
                  className={selectedDocument === row.document_id ? "active" : ""}
                  onClick={() => setSelectedDocument(String(row.document_id))}
                >
                  <span>
                    <strong>{String(row.index)}</strong>
                    <small>
                      {String(row.source_column)} · raw topic {String(row.topic_id)} · strength{" "}
                      {display(row.topic_probability)}
                    </small>
                  </span>
                  <p>{String(row.text)}</p>
                </button>
              ))}
            </div>
            {view.tables.assignments?.truncated && (
              <p className="small muted">
                This viewer is bounded to the first {assignmentRows.length} persisted rows; the
                complete table remains in the project archive.
              </p>
            )}
          </section>
        </div>
      </div>
      {!readOnly && (
        <section className="card topic-figure-builder">
          <div>
            <p className="overline">Additional topic figures</p>
            <h2>Explore the fitted solution</h2>
            <p>
              Build the same model-dependent views available in the legacy app. Generated figures
              stay with this topic result and its project export; they are not added to Figure
              Studio.
            </p>
          </div>
          <div className="model-fields">
            <label>
              Figure type
              <select
                value={plotType}
                onChange={(event) => setPlotType(event.target.value as typeof plotType)}
              >
                <option value="barchart">Term bars</option>
                <option value="intertopic_map">Topic relationships</option>
                <option value="heatmap">Topic heatmap</option>
                <option value="hierarchy">Topic hierarchy</option>
                <option value="term_rank">Term ranks</option>
                <option value="documents">BERTopic document view</option>
              </select>
            </label>
            <label>
              Topic scope
              <select
                value={plotScope}
                onChange={(event) => setPlotScope(event.target.value as typeof plotScope)}
              >
                <option value="all">Largest topics</option>
                <option value="selected" disabled={selectedTopic < 0}>
                  Selected topic {selectedTopic >= 0 ? selectedTopic : ""}
                </option>
              </select>
            </label>
          </div>
          <button
            className="button primary"
            disabled={Boolean(busy) || !source || Boolean(detail.runtime_limitation)}
            onClick={() => void buildFigure()}
          >
            {busy === "figure" ? "Building figure…" : "Build and save figure"}
          </button>
          {detail.runtime_limitation && (
            <p className="muted small">
              New model-dependent figures are unavailable after archive restoration because the live
              fitted model is intentionally not serialized. Existing saved figures remain fully
              available.
            </p>
          )}
        </section>
      )}
      {readOnly && (
        <div className="inline-note">
          <strong>Prepared read-only result.</strong> Use the figure menu, topic browser and
          document list to inspect every saved output. Fitting, annotation and variable creation
          require the local application.
        </div>
      )}
      {!readOnly && selectedTopic !== -999 && (
        <section className="card topic-annotation">
          <p className="overline">Researcher annotation · raw topic {selectedTopic}</p>
          <h2>Name or note this saved topic</h2>
          <p>
            Annotations are solution-local interpretation aids. They do not replace c-TF-IDF terms,
            alter membership, or validate a construct.
          </p>
          <div className="model-fields">
            <label>
              Researcher topic name
              <input
                value={label}
                onChange={(event) => setLabel(event.target.value)}
                maxLength={120}
              />
            </label>
            <label>
              Researcher note
              <textarea
                value={note}
                onChange={(event) => setNote(event.target.value)}
                maxLength={2000}
              />
            </label>
          </div>
          <button
            className="button primary"
            disabled={Boolean(busy)}
            onClick={() => void saveAnnotation()}
          >
            {busy === "annotation" ? "Saving annotation…" : "Save annotation"}
          </button>
        </section>
      )}
      {!readOnly && (
        <section className="card topic-materialize">
          <p className="overline">Explicit working-data action</p>
          <h2>Use assignments as variables</h2>
          <p>
            No topic column was created during fitting. This action adds aligned derived fields with
            saved-solution provenance; missing source rows remain missing and noise keeps raw ID −1.
          </p>
          <div className="language-action-row">
            <label>
              Variable prefix
              <input value={prefix} onChange={(event) => setPrefix(event.target.value)} />
            </label>
            <button
              className="button"
              disabled={Boolean(busy) || !prefix.trim()}
              onClick={() => void materialize()}
            >
              {busy === "materialize"
                ? "Creating aligned fields…"
                : "Create derived topic variables"}
            </button>
          </div>
        </section>
      )}
      {message && (
        <div className="inline-note" role="status">
          {message}
        </div>
      )}
      <div className="viewer-sections">
        {view.sections.map((section) => (
          <section className="card" key={section.title}>
            <p className="overline">Scientific context</p>
            <h2>{section.title}</h2>
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        ))}
      </div>
      <details className="card structure-evidence">
        <summary>Quality, overlap, and clustering evidence</summary>
        <p className="muted">
          These diagnostics qualify interpretation; they do not identify a uniquely correct topic
          solution or validate constructs.
        </p>
        <div className="model-table-stack">
          {[
            "cluster_diagnostics",
            "topic_quality",
            "topic_redundancy",
            "centroid_similarity",
            "noise_observations",
          ].map(
            (name) =>
              view.tables[name] && (
                <ScientificTable
                  key={name}
                  name={name.replaceAll("_", " ")}
                  table={view.tables[name]}
                />
              ),
          )}
        </div>
      </details>
      <details className="card raw-details">
        <summary>Technical settings and provenance</summary>
        <pre className="object-json">
          {JSON.stringify({ settings: detail.settings, provenance: detail.provenance }, null, 2)}
        </pre>
      </details>
    </section>
  );
}
