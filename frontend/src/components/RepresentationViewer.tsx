// A text representation, answer first: were all texts encoded, was anything cut, and do the
// closest responses read as similar? Then a map to colour by any variable, and the next steps.
import { useMemo, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { Neighbour, ObjectDetailResponse, RepresentationStory } from "../types/contracts";
import { FigureLink } from "./FigureLink";
import { ScientificTable } from "./ScientificTable";
import { coefficient } from "./ScaleResultViewer";

const Plot = createPlotlyComponent(Plotly);
const SERIES = ["#0072b2", "#009e73", "#e69f00", "#cc79a7", "#56b4e9", "#d55e00", "#6c757d"];

export function StoryAnswer({
  verdict,
  overline,
  headline,
  detail,
  facts,
  methods,
}: {
  verdict: string;
  overline: string;
  headline: string;
  detail?: string;
  facts: Array<{ label: string; value: string; note: string | null }>;
  methods?: string;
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
      {methods && (
        <details className="model-methods">
          <summary>Methods paragraph for your paper</summary>
          <p>{methods}</p>
        </details>
      )}
    </section>
  );
}

function Neighbours({
  story,
  source,
  representationId,
}: {
  story: RepresentationStory;
  source?: DataSource;
  representationId: string;
}) {
  const [chosen, setChosen] = useState(story.picks[0]?.id ?? "");
  const [typed, setTyped] = useState("");
  const [fetched, setFetched] = useState<{ id: string; neighbours: Neighbour[] }>();
  const [error, setError] = useState("");
  const pick = story.picks.find((item) => item.id === chosen);
  const shown = pick ?? (fetched?.id === chosen ? fetched : undefined);
  const texts = useMemo(
    () => new Map(story.map.ids.map((id, index) => [id, story.map.texts[index]])),
    [story.map],
  );
  async function lookUp() {
    const id = typed.trim();
    if (!id) return;
    setError("");
    if (story.picks.some((item) => item.id === id)) return setChosen(id);
    try {
      const neighbours = await source?.representationNeighbours(representationId, id);
      if (!neighbours) return setError("Looking up other responses needs the local app.");
      setFetched({ id, neighbours });
      setChosen(id);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  }
  return (
    <section className="model-chart-card">
      <div className="model-card-head">
        <h3>The responses most like…</h3>
        <label className="scale-chart-controls">
          <span className="sr-only">Pick a response</span>
          <select value={chosen} onChange={(event) => setChosen(event.target.value)}>
            {story.picks.map((item) => (
              <option key={item.id} value={item.id}>
                {item.id} · {item.text.slice(0, 42)}
                {item.text.length > 42 ? "…" : ""}
              </option>
            ))}
            {fetched && !pick && <option value={fetched.id}>{fetched.id}</option>}
          </select>
        </label>
      </div>
      {story.n > story.picks.length && (
        <div className="language-action-row">
          <label>
            Or a response ID
            <input value={typed} onChange={(event) => setTyped(event.target.value)} />
          </label>
          <button className="button small" onClick={() => void lookUp()}>
            Show
          </button>
        </div>
      )}
      {error && <div className="inline-note error">{error}</div>}
      <blockquote className="language-chosen">
        <small>{chosen}</small>
        {pick?.text ?? texts.get(chosen) ?? ""}
      </blockquote>
      <div className="language-neighbours">
        {(shown?.neighbours ?? []).map((item) => (
          <div key={item.id}>
            <p>
              {item.text}
              <small>{item.id}</small>
            </p>
            <span className="language-similarity">
              <strong>{coefficient(item.similarity)}</strong>
              <span className="scale-fit-track">
                <span style={{ width: `${Math.max(0, item.similarity) * 100}%` }} />
              </span>
            </span>
          </div>
        ))}
      </div>
      <p>
        Similarity runs from 0 (unrelated) to 1 (same meaning). If the closest responses don't read
        as similar to you, try another model before analysing further.
      </p>
    </section>
  );
}

function ResponseMap({
  story,
  onOpenObject,
}: {
  story: RepresentationStory;
  onOpenObject?: (id: string) => void;
}) {
  const variables = story.map.variables;
  const [colourBy, setColourBy] = useState(variables[0]?.name ?? "");
  const variable = variables.find((item) => item.name === colourBy);
  const traces = useMemo(() => {
    const base = {
      type: "scatter",
      mode: "markers",
      hovertemplate: "%{customdata}<extra></extra>",
    };
    if (!variable)
      return [
        {
          ...base,
          x: story.map.x,
          y: story.map.y,
          customdata: story.map.texts,
          marker: { color: "#5b63e0", size: 9, opacity: 0.85 },
        },
      ];
    if (variable.kind === "numeric")
      return [
        {
          ...base,
          x: story.map.x,
          y: story.map.y,
          customdata: story.map.texts,
          marker: {
            color: variable.values,
            colorscale: "Viridis",
            showscale: true,
            colorbar: { title: { text: variable.name }, thickness: 12 },
            size: 9,
            opacity: 0.85,
          },
        },
      ];
    const levels = [...new Set(variable.values.filter((value) => value !== null).map(String))];
    return levels.map((level, index) => {
      const rows = variable.values
        .map((value, row) => (String(value) === level ? row : -1))
        .filter((row) => row >= 0);
      return {
        ...base,
        name: level,
        x: rows.map((row) => story.map.x[row]),
        y: rows.map((row) => story.map.y[row]),
        customdata: rows.map((row) => story.map.texts[row]),
        marker: { color: SERIES[index % SERIES.length], size: 9, opacity: 0.85 },
      };
    });
  }, [story.map, variable]);
  return (
    <section className="model-chart-card">
      <div className="model-card-head">
        <h3>Where the responses sit</h3>
        {variables.length > 0 && (
          <label className="scale-chart-controls">
            Colour by
            <select value={colourBy} onChange={(event) => setColourBy(event.target.value)}>
              {variables.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
              <option value="">Nothing</option>
            </select>
          </label>
        )}
      </div>
      <div className="model-chart-frame">
        <Plot
          data={traces as never}
          layout={
            {
              margin: { l: 24, r: 16, t: 12, b: 24 },
              xaxis: { showticklabels: false, zeroline: false, title: { text: "" } },
              yaxis: { showticklabels: false, zeroline: false, title: { text: "" } },
              legend: { orientation: "h", y: -0.06 },
              autosize: true,
            } as never
          }
          config={{ responsive: true, displaylogo: false } as never}
          useResizeHandler
          className="model-chart"
          style={{ width: "100%", height: 340 }}
        />
      </div>
      <p>
        A 2D view of the {story.dimensions} numbers (PCA) for looking only; analyses use the full
        embeddings.
      </p>
      {story.projection_ids[0] && (
        <FigureLink
          analysisId={story.projection_ids[0]}
          figure="__projection__"
          onOpen={onOpenObject}
        />
      )}
    </section>
  );
}

export function RepresentationViewer({
  detail,
  source,
  onOpenObject,
  onAddToReport,
  onCompareRepresentation,
  onOpenStructure,
  onPredictFrom,
}: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  onOpenObject: (id: string) => void;
  onAddToReport?: (id: string) => void;
  onCompareRepresentation?: (id: string) => void;
  onOpenStructure?: (id: string) => void;
  onPredictFrom?: (id: string) => void;
}) {
  const story = detail.view.story as RepresentationStory;
  const comparisons = detail.view.related.filter(
    (item) => item.analysis_type === "representation_comparison",
  );
  const steps = [
    onOpenStructure && {
      title: "Find topics",
      text: `Group these ${story.fields.join(", ")} responses by what they talk about.`,
      act: () => onOpenStructure(detail.object.id),
    },
    onPredictFrom && {
      title: "Predict an outcome",
      text: "Test whether the text predicts a score or group.",
      act: () => onPredictFrom(detail.object.id),
    },
    onCompareRepresentation && {
      title: "Compare with another model",
      text: "See whether a second model organises the texts the same way.",
      act: () => onCompareRepresentation(detail.object.id),
    },
    ...comparisons.map((item) => ({
      title: `Open ${item.name}`,
      text: "A saved comparison with another model.",
      act: () => onOpenObject(item.id),
    })),
  ].filter(Boolean) as Array<{ title: string; text: string; act: () => void }>;
  return (
    <section className="model-result-shell" data-viewer-type="representation">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Language · Text representation</p>
          <h1>{detail.object.name}</h1>
          <p className="model-lede">
            {story.fields.join(", ")} encoded with {story.model_id} ·{" "}
            <a href={story.model_card} target="_blank" rel="noreferrer">
              model card
            </a>
          </p>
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
        {detail.view.notices.map((notice) => (
          <div className="inline-note" key={notice}>
            {notice}
          </div>
        ))}
        <StoryAnswer
          verdict={story.verdict}
          overline={story.verdict === "ready" ? "Ready to use" : "Worth a closer look"}
          headline={story.headline}
          detail={story.detail}
          facts={story.facts}
          methods={story.methods_text}
        />
        <section className="model-tested">
          <h2>Does it make sense?</h2>
          <div className="model-chart-grid">
            <Neighbours story={story} source={source} representationId={detail.object.id} />
            <ResponseMap story={story} onOpenObject={onOpenObject} />
          </div>
        </section>
        {steps.length > 0 && (
          <section className="model-tested">
            <h2>Use it</h2>
            <div className="language-next">
              {steps.map((step) => (
                <button key={step.title} onClick={step.act}>
                  <strong>{step.title} →</strong>
                  <span>{step.text}</span>
                </button>
              ))}
            </div>
          </section>
        )}
        <details className="model-record">
          <summary>Full record: token counts per text, model details and settings</summary>
          <div className="model-record-body">
            {Object.entries(detail.view.tables).map(([name, table]) => (
              <ScientificTable key={name} name={name} table={table} />
            ))}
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
