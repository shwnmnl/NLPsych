// Topic results, answer first. A topic solution's page reads: the answer (how many topics, how
// many responses fit none, do the topics come back when refit?), the topics as cards you can
// name, every saved figure in one View menu beside the responses, then "Is it robust?" with the
// stability check and size search attached to this solution. Built on view.story from the server.
import { useEffect, useMemo, useState, type CSSProperties, type ReactNode } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type {
  ObjectDetailResponse,
  ProjectResponse,
  TopicComparisonStory,
  TopicStory,
} from "../types/contracts";
import { FigureLink } from "./FigureLink";
import { ScientificTable } from "./ScientificTable";
import { stabilityRequest } from "./structureRuns";

const Plot = createPlotlyComponent(Plotly);
const PALETTE = ["#5b63e0", "#268269", "#c46a12", "#c2417a", "#3c8dbc", "#8a6d3b", "#6c757d"];
const figureLabels: Record<string, string> = {
  document_map: "Document map",
  topic_sizes: "Topic sizes",
  barchart: "Top terms per topic",
  intertopic_map: "Topic relationships",
  heatmap: "Topic similarity heatmap",
  hierarchy: "Topic hierarchy",
  term_rank: "Term ranks",
  documents: "Document view (BERTopic)",
};
const figureLabel = (name: string) => {
  const base = Object.keys(figureLabels).find((key) => name === key || name.startsWith(`${key}_`));
  return base
    ? figureLabels[base] + (name === base ? "" : ` (${name.slice(base.length + 1)})`)
    : name.replaceAll("_", " ");
};
const coefficient = (value: number | null | undefined) =>
  value === null || value === undefined || !Number.isFinite(value)
    ? "—"
    : (value < 0 ? "−" : "") + Math.abs(value).toFixed(2).replace(/^0/, "");
const overlapColor = (value: number) =>
  value >= 0.8
    ? "var(--color-success)"
    : value >= 0.5
      ? "var(--color-warning)"
      : "var(--color-danger)";

function AnswerCard({
  verdict,
  overline,
  headline,
  detail,
  facts,
  methods,
  children,
}: {
  verdict: string;
  overline: string;
  headline: string;
  detail?: string;
  facts: Array<{ label: string; value: string; note: string | null }>;
  methods?: string;
  children?: ReactNode;
}) {
  return (
    <section
      className={`model-answer-card ${verdict === "ready" ? "supported" : verdict === "check" ? "not_supported" : ""}`}
      aria-label="Answer"
    >
      <p className="overline">{overline}</p>
      <h2>{headline}</h2>
      {detail && <p>{detail}</p>}
      <div className="model-answer-numbers">
        {facts.map((fact) => (
          <div key={fact.label}>
            <span>{fact.label}</span>
            <strong>{fact.value}</strong>
            {fact.note && <small>{fact.note}</small>}
          </div>
        ))}
      </div>
      {children}
      {methods && (
        <details className="model-methods">
          <summary>Methods paragraph for your paper</summary>
          <p>{methods}</p>
        </details>
      )}
    </section>
  );
}

function TopicSolutionView({
  detail,
  source,
  project,
  onChanged,
  onOpenObject,
  onOpenStructure,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  project?: ProjectResponse;
  onChanged?: () => Promise<void>;
  onOpenObject: (id: string) => void;
  onOpenStructure?: (id: string, mode?: "compare" | "stability") => void;
  onAddToReport?: (id: string) => void;
}) {
  const { view } = detail;
  const story = view.story as TopicStory | null | undefined;
  const readOnly = source?.mode === "static" || !onChanged;
  const annotations = useMemo(
    () =>
      new Map((view.tables.annotations?.records ?? []).map((row) => [Number(row.topic_id), row])),
    [view.tables.annotations],
  );
  const nameOf = (id: number) =>
    id === -1 ? "Fits no topic" : String(annotations.get(id)?.researcher_name || `Topic ${id}`);
  const figureNames = Object.keys(view.figures ?? {});
  const [selectedFigure, setSelectedFigure] = useState(
    view.figures?.document_map ? "document_map" : (figureNames[0] ?? ""),
  );
  useEffect(() => {
    if (!view.figures?.[selectedFigure])
      setSelectedFigure(view.figures?.document_map ? "document_map" : (figureNames[0] ?? ""));
  }, [detail.object.revision, figureNames.join("|")]);
  // Colours follow the saved map so a card and its points match.
  const colors = useMemo(() => {
    const map = new Map<number, string>();
    (view.figures?.document_map?.data ?? []).forEach((trace) => {
      const match = /^Topic (-?\d+)$/.exec(String(trace.name ?? ""));
      const color = (trace.marker as { color?: unknown } | undefined)?.color;
      if (match && typeof color === "string") map.set(Number(match[1]), color);
    });
    (story?.topics ?? []).forEach((topic, index) => {
      if (!map.has(topic.topic_id)) map.set(topic.topic_id, PALETTE[index % PALETTE.length]);
    });
    return map;
  }, [view.figures, story]);
  const [selectedTopic, setSelectedTopic] = useState(-999);
  const [showOnly, setShowOnly] = useState(false);
  const [naming, setNaming] = useState<number | null>(null);
  const [label, setLabel] = useState("");
  const [note, setNote] = useState("");
  const [prefix, setPrefix] = useState("topic");
  const [plotType, setPlotType] = useState<
    "barchart" | "intertopic_map" | "heatmap" | "hierarchy" | "term_rank" | "documents"
  >("barchart");
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const selectedSavedFigure = view.figures?.[selectedFigure] ?? view.figure;
  const mapData = useMemo(
    () =>
      (selectedSavedFigure?.data ?? []).map((trace) => {
        if (selectedFigure !== "document_map") return trace;
        const match = /^Topic (-?\d+)$/.exec(String(trace.name ?? ""));
        const id = match ? Number(match[1]) : String(trace.name).startsWith("Noise") ? -1 : null;
        const name = id !== null && id !== -1 ? nameOf(id) : trace.name;
        if (selectedTopic === -999) return { ...trace, name };
        const chosen = id === selectedTopic;
        return {
          ...trace,
          name,
          visible: showOnly && !chosen ? false : true,
          marker: {
            ...((trace.marker as Record<string, unknown>) ?? {}),
            opacity: chosen ? 0.95 : 0.15,
            size: chosen ? 11 : 7,
          },
        };
      }),
    [selectedSavedFigure, selectedFigure, selectedTopic, showOnly, annotations],
  );
  const assignments = view.tables.assignments?.records ?? [];
  const visibleAssignments = assignments
    .filter((row) => selectedTopic === -999 || Number(row.topic_id) === selectedTopic)
    .sort((a, b) => Number(b.topic_probability ?? 0) - Number(a.topic_probability ?? 0));
  const representation = view.related.find((item) => item.kind === "representation");
  const topicVariables = (project?.objects ?? [])
    .filter(
      (item) =>
        item.kind === "derived_variable" && (item.parent_ids ?? []).includes(detail.object.id),
    )
    .map((item) => item.name);

  async function act(step: string, work: () => Promise<string>) {
    setBusy(step);
    setMessage("");
    try {
      setMessage(await work());
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  const saveName = (id: number) =>
    act("name", async () => {
      await source!.annotateTopic(detail.object.id, id, label, note, project!.revision);
      await onChanged!();
      setNaming(null);
      return label
        ? `Saved the name “${label}”. Topic memberships are unchanged.`
        : "Name cleared.";
    });
  const runStability = () =>
    act("stability", async () => {
      await source!.runStructureStability(
        stabilityRequest(detail.object.id, {
          seed: Number(detail.settings.random_state ?? 42),
          runs: 5,
          kind: "seed",
          revision: project!.revision,
        }),
      );
      await onChanged!();
      return "Stability check finished; the results are below.";
    });
  const materialize = () =>
    act("materialize", async () => {
      const response = await source!.materializeTopics(
        detail.object.id,
        prefix,
        true,
        project!.revision,
      );
      await onChanged!();
      return `Created ${response?.created_variables.join(", ") || "no"} variables. Source data are unchanged.`;
    });
  const buildFigure = () =>
    act("figure", async () => {
      const topics = selectedTopic >= 0 ? [selectedTopic] : [];
      const response = await source!.buildStructureFigure(detail.object.id, {
        plot_type: plotType,
        topics,
        top_n_topics: topics.length ? null : 12,
        n_words: 10,
        expected_revision: project!.revision,
      });
      await onChanged!();
      const made = Object.keys(response?.figures ?? {}).find(
        (name) => name.startsWith(plotType) && !figureNames.includes(name),
      );
      if (made) setSelectedFigure(made);
      return "New view saved with this solution and added to the View menu.";
    });

  const noiseCount = story?.noise ?? 0;
  return (
    <section className="model-result-shell structure-page" data-viewer-type="structure">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Structure · Topics</p>
          <h1>{detail.object.name}</h1>
          {story && (
            <p className="model-lede">
              {story.n} responses
              {representation ? ` · ${representation.name}` : ""}
              {story.fitted_size ? ` · smallest topic size ${story.fitted_size}` : ""}
            </p>
          )}
        </div>
        <div className="model-header-actions">
          {onOpenStructure && (
            <button className="button" onClick={() => onOpenStructure(detail.object.id, "compare")}>
              Compare with…
            </button>
          )}
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add to report
            </button>
          )}
        </div>
      </header>
      <div className="model-story">
        {view.notices.map((item) => (
          <div className="inline-note warning" key={item}>
            {item}
          </div>
        ))}
        {message && (
          <div className="inline-note" role="status">
            {message}
          </div>
        )}
        {story && (
          <AnswerCard
            verdict={story.verdict}
            overline={
              story.verdict === "ready"
                ? "Stable"
                : story.verdict === "check"
                  ? "Worth a closer look"
                  : "Not checked yet"
            }
            headline={story.headline}
            detail={story.detail}
            facts={story.facts}
            methods={story.methods_text}
          >
            {story.verdict === "untested" && !readOnly && (
              <div>
                <button
                  className="button primary"
                  disabled={Boolean(busy)}
                  onClick={() => void runStability()}
                >
                  {busy === "stability" ? "Refitting with 5 seeds…" : "Check stability now"}
                </button>
              </div>
            )}
          </AnswerCard>
        )}

        {story && (
          <section className="structure-topics" aria-labelledby="topics-heading">
            <div className="model-card-head">
              <h2 id="topics-heading">The topics</h2>
              <span className="muted small">
                Click a topic to see it on the map and read its responses.
                {readOnly ? "" : " Names are yours to give: the app does not name topics."}
              </span>
            </div>
            <div className="topic-card-grid">
              {[
                ...story.topics,
                ...(noiseCount
                  ? [
                      {
                        topic_id: -1,
                        count: noiseCount,
                        share: noiseCount / story.n,
                        terms: [],
                        quotes: [],
                        separation: null,
                        separation_label: null,
                        stability: null,
                      },
                    ]
                  : []),
              ].map((topic) => {
                const id = topic.topic_id;
                const color = id === -1 ? "#9aa3b2" : (colors.get(id) ?? PALETTE[0]);
                const named = Boolean(annotations.get(id)?.researcher_name);
                const runs = topic.stability?.reruns ?? [];
                const mean = topic.stability?.mean ?? null;
                return (
                  <article
                    key={id}
                    className={`topic-card ${selectedTopic === id ? "active" : ""} ${id === -1 ? "noise" : ""}`}
                    style={{ "--topic": color } as CSSProperties}
                  >
                    <button
                      className="topic-card-select"
                      aria-pressed={selectedTopic === id}
                      onClick={() => setSelectedTopic(selectedTopic === id ? -999 : id)}
                    >
                      <i aria-hidden="true" />
                      <strong>{nameOf(id)}</strong>
                      <small>
                        {topic.count} responses · {Math.round(topic.share * 100)}%
                      </small>
                    </button>
                    <div className="topic-size-bar" aria-hidden="true">
                      <span style={{ width: `${Math.round(topic.share * 100)}%` }} />
                    </div>
                    {id === -1 ? (
                      <p className="muted small">
                        HDBSCAN leaves out responses that sit between topics. They keep topic −1 if
                        you save memberships as variables.
                      </p>
                    ) : (
                      <>
                        <div className="topic-terms">
                          {topic.terms.slice(0, 6).map((term) => (
                            <span key={term}>{term}</span>
                          ))}
                        </div>
                        <div className="topic-quotes">
                          {topic.quotes.map((quote) => (
                            <blockquote key={quote}>{quote}</blockquote>
                          ))}
                        </div>
                        <div className="topic-badges">
                          {topic.stability && mean !== null && (
                            <span className={mean >= 0.8 ? "good" : mean >= 0.5 ? "warn" : "bad"}>
                              {mean >= 0.8
                                ? `Same in ${runs.filter((value) => value >= 0.8).length} of ${runs.length} refits`
                                : `Changes when refit (overlap ${coefficient(mean)})`}
                            </span>
                          )}
                          {topic.separation_label && (
                            <span
                              className={
                                topic.separation !== null && topic.separation >= 0.5
                                  ? "info"
                                  : "warn"
                              }
                              title={`Silhouette ${coefficient(topic.separation)}`}
                            >
                              {topic.separation_label}
                            </span>
                          )}
                        </div>
                        {!readOnly &&
                          (naming === id ? (
                            <div className="topic-name-form">
                              <label>
                                Name
                                <input
                                  value={label}
                                  maxLength={120}
                                  autoFocus
                                  onChange={(event) => setLabel(event.target.value)}
                                />
                              </label>
                              <label>
                                Note (optional)
                                <textarea
                                  value={note}
                                  maxLength={2000}
                                  onChange={(event) => setNote(event.target.value)}
                                />
                              </label>
                              <div>
                                <button
                                  className="button small primary"
                                  disabled={Boolean(busy)}
                                  onClick={() => void saveName(id)}
                                >
                                  Save
                                </button>
                                <button className="button small" onClick={() => setNaming(null)}>
                                  Cancel
                                </button>
                              </div>
                            </div>
                          ) : (
                            <button
                              className="text-button topic-name-button"
                              onClick={() => {
                                setNaming(id);
                                setLabel(String(annotations.get(id)?.researcher_name ?? ""));
                                setNote(String(annotations.get(id)?.researcher_note ?? ""));
                              }}
                            >
                              {named ? "Rename" : "Name this topic"}
                            </button>
                          ))}
                      </>
                    )}
                  </article>
                );
              })}
            </div>
          </section>
        )}

        <div className="model-chart-grid structure-explore">
          <section className="model-chart-card">
            <div className="model-card-head">
              <h3>
                {selectedFigure === "document_map"
                  ? "Where the responses sit"
                  : figureLabel(selectedFigure)}
              </h3>
              <div className="scale-chart-controls">
                {selectedFigure === "document_map" && selectedTopic !== -999 && (
                  <label>
                    <input
                      type="checkbox"
                      checked={showOnly}
                      onChange={(event) => setShowOnly(event.target.checked)}
                    />
                    Only this topic
                  </label>
                )}
                <label>
                  View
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
              </div>
            </div>
            <div className="model-chart-frame">
              {selectedSavedFigure ? (
                <Plot
                  data={mapData as never}
                  layout={
                    {
                      ...selectedSavedFigure.layout,
                      title: undefined,
                      autosize: true,
                      height: undefined,
                      width: undefined,
                      margin: { l: 48, r: 16, t: 24, b: 44 },
                    } as never
                  }
                  config={{ responsive: true, displaylogo: false } as never}
                  useResizeHandler
                  className="model-chart"
                  style={{ width: "100%", height: 400 }}
                />
              ) : (
                <p className="muted">No saved figures.</p>
              )}
            </div>
            <FigureLink
              analysisId={detail.object.id}
              figure={selectedFigure}
              onOpen={onOpenObject}
            />
            <p>
              {selectedFigure === "document_map"
                ? "Each dot is a response, placed by a 2D projection of its embedding for viewing only. Topics were found in a separate clustering space."
                : "Every saved view of this solution is in the View menu; changing it never changes the topics."}
            </p>
            {!readOnly && !detail.runtime_limitation && (
              <details className="structure-more">
                <summary>Make another view</summary>
                <div className="language-action-row">
                  <label>
                    View
                    <select
                      value={plotType}
                      onChange={(event) => setPlotType(event.target.value as typeof plotType)}
                    >
                      {(
                        [
                          "barchart",
                          "intertopic_map",
                          "heatmap",
                          "hierarchy",
                          "term_rank",
                          "documents",
                        ] as const
                      ).map((name) => (
                        <option key={name} value={name}>
                          {figureLabels[name]}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    className="button"
                    disabled={Boolean(busy)}
                    onClick={() => void buildFigure()}
                  >
                    {busy === "figure"
                      ? "Building…"
                      : selectedTopic >= 0
                        ? `Build for ${nameOf(selectedTopic)}`
                        : "Build for the largest topics"}
                  </button>
                </div>
              </details>
            )}
          </section>
          <section className="model-chart-card">
            <h3>
              {selectedTopic === -999
                ? `All responses (${assignments.length})`
                : `${nameOf(selectedTopic)}: ${visibleAssignments.length} responses`}
            </h3>
            <div className="structure-doc-list">
              {visibleAssignments.map((row) => {
                const id = Number(row.topic_id);
                return (
                  <div key={String(row.document_id)}>
                    <i
                      style={{ background: id === -1 ? "#9aa3b2" : colors.get(id) }}
                      aria-hidden="true"
                    />
                    <div>
                      <p>{String(row.text)}</p>
                      <small>
                        {String(row.index)} · {nameOf(id)}
                        {row.topic_probability !== null && row.topic_probability !== undefined
                          ? ` · fit ${coefficient(Number(row.topic_probability))}`
                          : ""}
                      </small>
                    </div>
                  </div>
                );
              })}
            </div>
            <p>
              Strongest fit first.
              {view.tables.assignments?.truncated
                ? ` Showing ${assignments.length}; the project file has them all.`
                : ""}
            </p>
            {!readOnly && (
              <details className="structure-more">
                <summary>Save topic membership as variables</summary>
                <p className="muted small">
                  {topicVariables.length
                    ? `Already saved: ${topicVariables.join(", ")}.`
                    : "Adds each response's topic (and fit) as working variables, ready for Modeling. Responses that fit no topic get −1."}
                </p>
                <div className="language-action-row">
                  <label>
                    Name prefix
                    <input value={prefix} onChange={(event) => setPrefix(event.target.value)} />
                  </label>
                  <button
                    className="button"
                    disabled={Boolean(busy) || !prefix.trim()}
                    onClick={() => void materialize()}
                  >
                    {busy === "materialize" ? "Saving…" : "Save as variables"}
                  </button>
                </div>
              </details>
            )}
          </section>
        </div>

        {story && (
          <section className="model-tested">
            <h2>Is it robust?</h2>
            <div className="model-chart-grid">
              <section className="model-chart-card">
                <h3>
                  {story.stability
                    ? `With ${story.stability.kind_text}`
                    : "With other random seeds"}
                </h3>
                {story.stability ? (
                  <div className="structure-robust">
                    {story.topics.map((topic) => {
                      const runs = story.stability!.topics[String(topic.topic_id)]?.reruns ?? [];
                      return (
                        <div key={topic.topic_id} className="structure-robust-row">
                          <span>{nameOf(topic.topic_id)}</span>
                          <span className="structure-runs">
                            {runs.map((value, index) => (
                              <i
                                key={index}
                                style={{ background: overlapColor(value) }}
                                title={`Refit ${index + 1}: overlap ${coefficient(value)}`}
                              />
                            ))}
                          </span>
                          <span>
                            overlap{" "}
                            {coefficient(story.stability!.topics[String(topic.topic_id)]?.mean)}
                          </span>
                        </div>
                      );
                    })}
                    <small className="muted">
                      Each block is one refit: green means the topic came back with mostly the same
                      responses, amber partly, red not.
                    </small>
                  </div>
                ) : (
                  <p className="muted">Not checked yet.</p>
                )}
                <p>
                  {story.stability
                    ? story.stability.text
                    : "Refitting with other random seeds shows whether each topic is a stable grouping or an accident of one run."}
                </p>
                {!readOnly && (
                  <div className="language-action-row">
                    <button
                      className="button"
                      disabled={Boolean(busy)}
                      onClick={() =>
                        story.stability && onOpenStructure
                          ? onOpenStructure(detail.object.id, "stability")
                          : void runStability()
                      }
                    >
                      {busy === "stability"
                        ? "Refitting…"
                        : story.stability
                          ? "Run more checks…"
                          : "Check with 5 other seeds"}
                    </button>
                  </div>
                )}
              </section>
              <section className="model-chart-card">
                <h3>With other smallest topic sizes</h3>
                {story.search ? (
                  <div className="structure-sizes" role="img" aria-label={story.search.text}>
                    {story.search.rows.map((row) => {
                      const max = Math.max(
                        ...story.search!.rows.map((item) => item.topics ?? 0),
                        1,
                      );
                      const current = row.size === story.search!.fitted_size;
                      return (
                        <div key={row.size} className={current ? "current" : ""}>
                          <small>{row.topics?.toFixed(row.topics % 1 ? 1 : 0)}</small>
                          <span style={{ height: `${((row.topics ?? 0) / max) * 110}px` }} />
                          <b>
                            {row.size}
                            {current ? " (this)" : ""}
                          </b>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="muted">No size search on this representation yet.</p>
                )}
                <p>
                  {story.search
                    ? `${story.search.text} Bar height is the number of topics.`
                    : "“Find it for me” in Find topics tries several sizes before fitting and shows them here."}
                </p>
              </section>
            </div>
          </section>
        )}

        <details className="model-record">
          <summary>Full record: topic quality, overlap, clustering evidence and settings</summary>
          <div className="model-record-body">
            {view.sections.map((section) => (
              <section key={section.title}>
                <h3>{section.title}</h3>
                <ul>
                  {section.items.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </section>
            ))}
            {[
              "topics",
              "cluster_diagnostics",
              "topic_quality",
              "topic_redundancy",
              "centroid_similarity",
              "noise_observations",
            ].map(
              (name) =>
                view.tables[name] && (
                  <ScientificTable key={name} name={name} table={view.tables[name]} />
                ),
            )}
            {story?.stability && (
              <button
                className="text-button"
                onClick={() => onOpenObject(story.stability!.analysis_id)}
              >
                Open the stability check's own record
              </button>
            )}
            <pre className="object-json">
              {JSON.stringify(
                { settings: detail.settings, provenance: detail.provenance },
                null,
                2,
              )}
            </pre>
          </div>
        </details>
      </div>
    </section>
  );
}

function ComparisonView({
  detail,
  onOpenObject,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
  onAddToReport?: (id: string) => void;
}) {
  const story = detail.view.story as TopicComparisonStory | null | undefined;
  const max = Math.max(1, ...(story?.counts.flat() ?? [1]));
  const topicName = (id: number) => (id === -1 ? "Left out" : `Topic ${id}`);
  return (
    <section className="model-result-shell" data-viewer-type="structure-comparison">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Structure · Comparison</p>
          <h1>{detail.object.name}</h1>
          {story && (
            <p className="model-lede">
              {story.reference.name} vs {story.candidate.name}
            </p>
          )}
        </div>
        <div className="model-header-actions">
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add to report
            </button>
          )}
        </div>
      </header>
      <div className="model-story">
        {story && (
          <AnswerCard
            verdict="neutral"
            overline="What changed"
            headline={story.headline}
            facts={story.facts}
          />
        )}
        {story && (
          <div className="model-chart-grid">
            <section className="model-chart-card">
              <h3>Where each topic's responses went</h3>
              <div className="model-metric-table structure-crosswalk">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">
                        {story.reference.name} ↓ · {story.candidate.name} →
                      </th>
                      {story.columns.map((column) => (
                        <th scope="col" key={column}>
                          {topicName(column)}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {story.rows.map((row, r) => (
                      <tr key={row}>
                        <th scope="row">{topicName(row)}</th>
                        {story.columns.map((column, c) => {
                          const value = story.counts[r][c];
                          const t = value / max;
                          return (
                            <td key={column}>
                              <span
                                style={{
                                  background: value
                                    ? `color-mix(in srgb, var(--color-accent) ${Math.round(15 + t * 75)}%, var(--color-surface))`
                                    : "transparent",
                                  color: t > 0.55 ? "#ffffff" : undefined,
                                }}
                              >
                                {value}
                              </span>
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p>
                Rows are the first solution's topics; cells count where their responses ended up in
                the second. One dark cell per row means the topic survived.
              </p>
            </section>
            <section className="model-chart-card">
              <h3>In words</h3>
              <ul className="structure-changes">
                <li>
                  <b className="good">Kept</b>
                  {story.kept.length ? story.kept.map(topicName).join(", ") : "None unchanged"}
                </li>
                <li>
                  <b className="warn">Merged</b>
                  {story.merged.length ? story.merged.map(topicName).join(", ") : "None"}
                </li>
                <li>
                  <b className="warn">Split</b>
                  {story.split.length ? story.split.map(topicName).join(", ") : "None"}
                </li>
                <li>
                  <b>Moved</b>
                  {story.changed} responses changed topic
                </li>
              </ul>
              <div className="language-action-row">
                <button className="button" onClick={() => onOpenObject(story.reference.id)}>
                  Open {story.reference.name}
                </button>
                <button className="button" onClick={() => onOpenObject(story.candidate.id)}>
                  Open {story.candidate.name}
                </button>
              </div>
            </section>
          </div>
        )}
        <details className="model-record" open={!story}>
          <summary>Full record: matching, overlaps and changed responses</summary>
          <div className="model-record-body">
            {Object.entries(detail.view.tables).map(([name, table]) => (
              <ScientificTable key={name} name={name} table={table} />
            ))}
          </div>
        </details>
      </div>
    </section>
  );
}

function StabilityRecord({
  detail,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
}) {
  const parent = String(detail.provenance.reference_structure_analysis_id ?? "");
  return (
    <section className="model-result-shell" data-viewer-type="structure-stability">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Structure · Stability check</p>
          <h1>{detail.object.name}</h1>
          <p className="model-lede">
            The summary of this check appears on its topic solution's page.
          </p>
        </div>
        {parent && (
          <div className="model-header-actions">
            <button className="button primary" onClick={() => onOpenObject(parent)}>
              Open the topic solution
            </button>
          </div>
        )}
      </header>
      <div className="model-story">
        {Object.entries(detail.view.tables).map(([name, table]) => (
          <ScientificTable key={name} name={name} table={table} />
        ))}
      </div>
    </section>
  );
}

export function StructureResultViewer(props: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  project?: ProjectResponse;
  onChanged?: () => Promise<void>;
  onOpenObject: (id: string) => void;
  onOpenStructure?: (id: string, mode?: "compare" | "stability") => void;
  onAddToReport?: (id: string) => void;
}) {
  if (props.detail.analysis_type === "structure_comparison") return <ComparisonView {...props} />;
  if (props.detail.analysis_type === "structure_stability")
    return <StabilityRecord detail={props.detail} onOpenObject={props.onOpenObject} />;
  return <TopicSolutionView {...props} />;
}
