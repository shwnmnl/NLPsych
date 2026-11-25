// A modeling result, answer first. The server reads the saved tables into a plain-language
// story (view.story); this view lays it out as Answer / Is it real? / How it was tested /
// Predictions / Methods text, with every saved table one click away in the full record.
import { useEffect, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { ExperimentStory, ModelingStory, ObjectDetailResponse } from "../types/contracts";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const ACCENT = "#5b63e0";
const MUTED = "#a3a8bd";
const GOOD = "#268269";

type Tab = "answer" | "real" | "tested" | "predictions" | "methods" | "record";
const TABS: Array<{ id: Tab; label: string }> = [
  { id: "answer", label: "Answer" },
  { id: "real", label: "Is it real?" },
  { id: "tested", label: "How it was tested" },
  { id: "predictions", label: "Predictions" },
  { id: "methods", label: "Methods text" },
  { id: "record", label: "Full record" },
];

const present = (table: ObjectDetailResponse["view"]["tables"][string] | undefined) =>
  Boolean(table && table.rows > 0 && table.records.length > 0);
const fmt = (value: number) =>
  Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(Math.abs(value) < 1 ? 3 : 2);
const plotConfig = { responsive: true, displaylogo: false } as never;
const baseLayout = (title: string, x: string, y: string) => ({
  title: { text: title, x: 0.01, xanchor: "left", font: { size: 15 } },
  xaxis: { title: { text: x }, automargin: true, zeroline: false },
  yaxis: { title: { text: y }, automargin: true },
  margin: { l: 60, r: 24, t: 50, b: 56 },
  showlegend: false,
  autosize: true,
  height: 340,
});

function AnswerCard({ story }: { story: ModelingStory }) {
  return (
    <section className={`model-answer-card ${story.verdict}`} aria-label="Answer">
      <p className="overline">
        {story.verdict === "supported"
          ? "Supported"
          : story.verdict === "not_supported"
            ? "Not supported"
            : "Description only"}
      </p>
      <h2>{story.headline}</h2>
      <p>{story.detail}</p>
      <div className="model-answer-numbers">
        {story.facts.map((fact) => (
          <div key={fact.label}>
            <span>{fact.label}</span>
            <strong>{fact.value}</strong>
            {fact.note && <small>{fact.note}</small>}
          </div>
        ))}
      </div>
    </section>
  );
}

function SavedFigure({
  detail,
  name,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  name: string;
  onOpenObject: (id: string) => void;
}) {
  const figure = detail.view.figures?.[name];
  if (!figure) return null;
  return (
    <figure className="model-figure">
      <Plot
        data={figure.data as never}
        layout={
          {
            ...figure.layout,
            autosize: true,
            height: 420,
            margin: { l: 62, r: 28, t: 56, b: 58 },
          } as never
        }
        config={plotConfig}
        useResizeHandler
        className="modeling-result-plot"
      />
      <figcaption>
        <button
          className="button small"
          onClick={() => onOpenObject(`figure:${detail.object.id}:${encodeURIComponent(name)}`)}
        >
          Edit in Figure Studio
        </button>
      </figcaption>
    </figure>
  );
}

function PermutationChart({ test }: { test: NonNullable<ModelingStory["permutation"]> }) {
  const values = [...test.null, test.observed];
  const span = Math.max(...values) - Math.min(...values) || 1;
  return (
    <Plot
      data={
        [
          {
            type: "histogram",
            x: test.null,
            nbinsx: 30,
            marker: { color: MUTED },
            name: "Shuffled outcome",
            hovertemplate: "%{y} runs<extra></extra>",
          },
        ] as never
      }
      layout={
        {
          ...baseLayout(
            "Real result compared with shuffled outcomes",
            test.metric_label,
            "Shuffled runs",
          ),
          xaxis: {
            title: { text: test.metric_label },
            automargin: true,
            range: [Math.min(...values) - span * 0.05, Math.max(...values) + span * 0.08],
          },
          shapes: [
            {
              type: "line",
              x0: test.observed,
              x1: test.observed,
              yref: "paper",
              y0: 0,
              y1: 1,
              line: { color: GOOD, width: 3 },
            },
          ],
          annotations: [
            {
              x: test.observed,
              yref: "paper",
              y: 1,
              text: `Real result: ${fmt(test.observed)}`,
              showarrow: false,
              xanchor: test.lower_is_better ? "left" : "right",
              xshift: test.lower_is_better ? 6 : -6,
              yanchor: "top",
              font: { color: GOOD },
            },
          ],
        } as never
      }
      config={plotConfig}
      useResizeHandler
      className="modeling-result-plot"
    />
  );
}

function PairedChart({
  paired,
  candidate,
}: {
  paired: NonNullable<ModelingStory["paired"]>;
  candidate: string;
}) {
  const reach = Math.max(Math.abs(paired.lower), Math.abs(paired.upper), 1e-9) * 1.25;
  return (
    <Plot
      data={
        [
          {
            type: "scatter",
            mode: "markers",
            x: [paired.difference],
            y: [""],
            marker: { color: ACCENT, size: 14 },
            error_x: {
              type: "data",
              symmetric: false,
              array: [paired.upper - paired.difference],
              arrayminus: [paired.difference - paired.lower],
              thickness: 3,
              width: 10,
              color: ACCENT,
            },
            hovertemplate: `${fmt(paired.difference)} [${fmt(paired.lower)}, ${fmt(paired.upper)}]<extra></extra>`,
          },
        ] as never
      }
      layout={
        {
          ...baseLayout(
            `How much ${candidate} improved ${paired.metric_label}`,
            `Improvement in ${paired.metric_label} (right of 0 = ${candidate} better)`,
            "",
          ),
          height: 210,
          xaxis: {
            title: {
              text: `Improvement in ${paired.metric_label} (right of 0 = ${candidate} better)`,
            },
            range: [-reach, reach],
            zeroline: false,
          },
          yaxis: { visible: false },
          shapes: [
            {
              type: "line",
              x0: 0,
              x1: 0,
              yref: "paper",
              y0: 0,
              y1: 1,
              line: { color: MUTED, width: 2, dash: "dot" },
            },
          ],
          annotations: [
            {
              x: 0,
              yref: "paper",
              y: 1,
              text: "No difference",
              showarrow: false,
              yanchor: "bottom",
              font: { color: MUTED, size: 11 },
            },
          ],
        } as never
      }
      config={plotConfig}
      useResizeHandler
      className="modeling-result-plot"
    />
  );
}

/** Which people trained and tested in each fold, drawn to scale from the saved counts. */
function FoldDiagram({ validation }: { validation: ModelingStory["validation"] }) {
  const k = Math.max(validation.layout.length || validation.folds, 1);
  const width = 640;
  const left = 70;
  const barWidth = width - left - 150;
  const rowHeight = 26;
  const holdout = validation.kind === "holdout";
  const devShare =
    holdout && validation.n_total ? validation.n_development / validation.n_total : 1;
  const devWidth = barWidth * devShare;
  const top = holdout ? 54 : 8;
  const height = top + k * rowHeight + 30;
  const train = { fill: "var(--color-selected)", stroke: "var(--color-selected-border)" };
  const test = { fill: "var(--color-accent)" };
  const held = { fill: "var(--color-success)" };
  return (
    <svg
      className="fold-diagram"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={validation.text}
    >
      {holdout && (
        <g>
          <text x={0} y={22} className="fold-label">
            All {validation.n_total}
          </text>
          <rect x={left} y={8} width={devWidth} height={20} rx={4} style={train} />
          <rect
            x={left + devWidth + 2}
            y={8}
            width={barWidth - devWidth - 2}
            height={20}
            rx={4}
            style={held}
          />
          <text x={left + 8} y={22} className="fold-inside">
            Development · {validation.n_development}
          </text>
          <text x={left + barWidth + 8} y={22} className="fold-note">
            Test · {validation.n_test} (used once)
          </text>
        </g>
      )}
      {Array.from({ length: k }, (_, index) => {
        const fold = validation.layout[index];
        const y = top + index * rowHeight;
        const block = devWidth / k;
        return (
          <g key={index}>
            <text x={0} y={y + 15} className="fold-label">
              Fold {index + 1}
            </text>
            {Array.from({ length: k }, (_unused, part) => (
              <rect
                key={part}
                x={left + part * block + 1}
                y={y + 2}
                width={block - 2}
                height={18}
                rx={3}
                style={part === index ? test : train}
              />
            ))}
            {fold && (
              <text x={left + devWidth + (holdout ? 8 : 10)} y={y + 15} className="fold-note">
                fit on {fold.n_train} · tested on {fold.n_test}
              </text>
            )}
          </g>
        );
      })}
      <g transform={`translate(${left}, ${height - 10})`}>
        <rect width={12} height={10} y={-9} rx={2} style={train} />
        <text x={18} y={0} className="fold-note">
          used to fit the model
        </text>
        <rect x={150} width={12} height={10} y={-9} rx={2} style={test} />
        <text x={168} y={0} className="fold-note">
          predicted (not seen during fitting)
        </text>
        {validation.repeats > 1 && (
          <text x={barWidth + 10} y={0} className="fold-note">
            × {validation.repeats} reshuffles
          </text>
        )}
      </g>
    </svg>
  );
}

function FoldScores({
  scores,
  candidate,
}: {
  scores: NonNullable<ModelingStory["fold_scores"]>;
  candidate: string;
}) {
  const names = Object.keys(scores.models);
  return (
    <Plot
      data={
        names.map((name) => ({
          type: "box",
          name,
          y: scores.models[name],
          boxpoints: "all",
          jitter: 0.45,
          pointpos: 0,
          boxmean: true,
          fillcolor: "rgba(0,0,0,0)",
          line: { color: name === candidate ? ACCENT : MUTED, width: 1.5 },
          marker: { color: name === candidate ? ACCENT : MUTED, size: 7, opacity: 0.8 },
          hovertemplate: `${name}: %{y:.3f}<extra></extra>`,
        })) as never
      }
      layout={
        {
          ...baseLayout("Score in each fold", "", scores.metric_label),
          height: 320,
        } as never
      }
      config={plotConfig}
      useResizeHandler
      className="modeling-result-plot"
    />
  );
}

function CopyText({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="button small"
      onClick={() => {
        void navigator.clipboard
          ?.writeText(text)
          .then(() => {
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1600);
          })
          .catch(() => undefined);
      }}
    >
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

function Record({ detail }: { detail: ObjectDetailResponse }) {
  return (
    <div className="model-record">
      <p className="muted small">
        Every table this analysis saved. Long tables show their first rows; the project file has all
        of them.
      </p>
      {Object.entries(detail.view.tables)
        .filter(([, table]) => present(table))
        .map(([name, table]) => (
          <ScientificTable key={name} name={name} table={table} />
        ))}
      <details className="model-disclosure">
        <summary>Settings and provenance</summary>
        <div className="object-detail-grid">
          <section>
            <h3>Settings</h3>
            <pre className="object-json">{JSON.stringify(detail.settings, null, 2)}</pre>
          </section>
          <section>
            <h3>Provenance</h3>
            <pre className="object-json">{JSON.stringify(detail.provenance, null, 2)}</pre>
          </section>
        </div>
      </details>
    </div>
  );
}

function OutcomeBody({
  detail,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
}) {
  const [tab, setTab] = useState<Tab>("answer");
  const story = detail.view.story as ModelingStory | null | undefined;
  useEffect(() => setTab("answer"), [detail.object.id]);
  const classification = story?.task === "classification";
  const mainFigure = classification ? "confusion_matrix" : "observed_vs_predicted";
  const predictionTables = [
    "predictions",
    ...Object.keys(detail.view.tables).filter((name) =>
      /^(confusion|calibration|thresholds)::/.test(name),
    ),
  ].filter((name) => present(detail.view.tables[name]));
  return (
    <>
      {detail.view.notices.map((notice) => (
        <div className="inline-note warning" key={notice}>
          {notice}
        </div>
      ))}
      <nav className="model-result-tabs" aria-label="Result views">
        {TABS.map((item) => (
          <button
            key={item.id}
            aria-current={tab === item.id ? "page" : undefined}
            className={tab === item.id ? "active" : ""}
            onClick={() => setTab(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>
      <div className="model-result-view">
        {tab === "answer" &&
          (story ? (
            <>
              <AnswerCard story={story} />
              <section className="model-answer-figure">
                <h3>
                  {classification
                    ? "Which classes were confused"
                    : "How close the predictions were"}
                </h3>
                <p className="muted">
                  {classification
                    ? "Rows are the true class, columns the predicted class."
                    : "Each dot is one person: the real value against the value predicted when that person was in the test part. Dots on the diagonal are perfect predictions."}
                </p>
                <SavedFigure detail={detail} name={mainFigure} onOpenObject={onOpenObject} />
              </section>
            </>
          ) : (
            <div className="model-empty">
              <strong>No summary for this result</strong>
              <p>Its saved tables are in the full record.</p>
            </div>
          ))}
        {tab === "real" && story && (
          <div className="model-evidence">
            {!story.permutation && !story.paired && (
              <div className="model-empty">
                <strong>No test was run</strong>
                <p>
                  This experiment did not request a permutation test or a paired comparison, so its
                  scores describe performance without testing it. Run the experiment again with a
                  test to check it against chance.
                </p>
              </div>
            )}
            {story.paired && (
              <section className="model-evidence-block">
                <h3>
                  Does {story.candidate} beat {story.reference}?
                </h3>
                <p>{story.paired.text}</p>
                <PairedChart paired={story.paired} candidate={story.candidate} />
              </section>
            )}
            {story.permutation && (
              <section className="model-evidence-block">
                <h3>Could this score happen by chance?</h3>
                <p>{story.permutation.text}</p>
                <PermutationChart test={story.permutation} />
              </section>
            )}
          </div>
        )}
        {tab === "tested" && story && (
          <div className="model-evidence">
            <section className="model-evidence-block">
              <h3>Who trained and who was tested</h3>
              <p>{story.validation.text}</p>
              <FoldDiagram validation={story.validation} />
            </section>
            {story.fold_scores && (
              <section className="model-evidence-block">
                <h3>How much the score varied across folds</h3>
                <p>{story.fold_scores.text}</p>
                <FoldScores scores={story.fold_scores} candidate={story.candidate} />
              </section>
            )}
          </div>
        )}
        {tab === "predictions" && (
          <div className="model-evidence">
            <p className="muted">
              Every prediction, for each person, made while that person was in the test part.
              {story?.validation.repeats && story.validation.repeats > 1
                ? " With repeated cross-validation each person appears once per repeat."
                : ""}
            </p>
            {predictionTables.map((name) => (
              <ScientificTable key={name} name={name} table={detail.view.tables[name]} />
            ))}
          </div>
        )}
        {tab === "methods" && story && (
          <div className="model-evidence">
            <section className="model-methods-text">
              <div>
                <h3>Methods paragraph</h3>
                <CopyText text={story.methods_text} />
              </div>
              <p>{story.methods_text}</p>
              <small className="muted">
                Written from the saved settings. Edit it to match your paper's style and add
                citations for the methods you report.
              </small>
            </section>
            {detail.view.sections.length > 0 && (
              <details className="model-disclosure">
                <summary>Limits to keep in mind</summary>
                {detail.view.sections.map((section) => (
                  <ul key={section.title}>
                    {section.items.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                ))}
              </details>
            )}
          </div>
        )}
        {tab === "record" && <Record detail={detail} />}
      </div>
    </>
  );
}

function ExperimentView({
  detail,
  source,
  onOpenObject,
  onSelectContext,
}: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  onOpenObject: (id: string) => void;
  onSelectContext?: (id: string) => void;
}) {
  const story = detail.view.story as ExperimentStory | null | undefined;
  const outcomes = story?.outcomes ?? [];
  const [selected, setSelected] = useState(outcomes[0]?.child_id ?? "");
  const [child, setChild] = useState<ObjectDetailResponse>();
  const [error, setError] = useState("");
  useEffect(() => setSelected(outcomes[0]?.child_id ?? ""), [detail.object.id]);
  useEffect(() => {
    if (!selected || !source) return;
    let active = true;
    setError("");
    source
      .loadObject(selected)
      .then((loaded) => active && loaded && setChild(loaded))
      .catch(
        (reason) => active && setError(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
    };
  }, [selected, source]);
  return (
    <>
      {outcomes.length > 1 && (
        <div className="model-outcome-switch" role="tablist" aria-label="Outcomes">
          {outcomes.map((item) => (
            <button
              key={item.child_id}
              role="tab"
              aria-selected={selected === item.child_id}
              className={selected === item.child_id ? "active" : ""}
              onClick={() => {
                setSelected(item.child_id);
                onSelectContext?.(item.child_id);
              }}
            >
              <i className={item.verdict} aria-hidden="true" />
              {item.outcome}
            </button>
          ))}
        </div>
      )}
      {error && <div className="inline-note error">{error}</div>}
      {child && child.object.id === selected ? (
        <OutcomeBody detail={child} onOpenObject={onOpenObject} />
      ) : (
        !error && <p className="muted">Loading the result…</p>
      )}
    </>
  );
}

export function ModelingResultViewer({
  detail,
  source,
  onOpenObject,
  onSelectContext,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  source?: DataSource;
  onOpenObject: (id: string) => void;
  onSelectContext?: (id: string) => void;
  onAddToReport?: (id: string) => void;
}) {
  const experiment = detail.analysis_type === "prediction_experiment";
  const parent = experiment
    ? undefined
    : detail.view.related.find((item) => item.analysis_type === "prediction_experiment");
  const story = detail.view.story as (ExperimentStory & ModelingStory) | null | undefined;
  return (
    <section className="model-result-shell" data-viewer-type={detail.view.view_type}>
      <header className="model-result-header">
        <div>
          <p className="eyebrow">
            {experiment ? "Modeling" : parent ? `Modeling · ${parent.name}` : "Modeling"}
          </p>
          <h1>{experiment ? detail.object.name : (story?.outcome ?? detail.object.name)}</h1>
          {experiment && story?.headline && (story.outcomes?.length ?? 0) > 1 && (
            <p className="model-lede">{story.headline}</p>
          )}
        </div>
        <div className="model-header-actions">
          {parent && (
            <button className="button" onClick={() => onOpenObject(parent.id)}>
              All outcomes
            </button>
          )}
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add to report
            </button>
          )}
        </div>
      </header>
      {experiment ? (
        <ExperimentView
          detail={detail}
          source={source}
          onOpenObject={onOpenObject}
          onSelectContext={onSelectContext}
        />
      ) : (
        <OutcomeBody detail={detail} onOpenObject={onOpenObject} />
      )}
    </section>
  );
}
