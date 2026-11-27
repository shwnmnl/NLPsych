// A modeling result, answer first. The server reads the saved tables into a plain-language
// story (view.story); this view lays it out as one page: the answer (methods paragraph folded
// inside), the fit and its chance test side by side, how it was tested, then the full record.
import { useEffect, useState, type ReactNode } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { ExperimentStory, ModelingStory, ObjectDetailResponse } from "../types/contracts";
import { FigureLink } from "./FigureLink";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const ACCENT = "#5b63e0";
const MUTED = "#a3a8bd";
const GOOD = "#268269";

const present = (table: ObjectDetailResponse["view"]["tables"][string] | undefined) =>
  Boolean(table && table.rows > 0 && table.records.length > 0);
const fmt = (value: number) =>
  Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(Math.abs(value) < 1 ? 3 : 2);
const plotConfig = { responsive: true, displaylogo: false } as never;
const baseLayout = (title: string, x: string, y: string) => ({
  title: { text: title, x: 0.01, xanchor: "left", font: { size: 15 } },
  xaxis: { title: { text: x }, automargin: true, zeroline: false },
  yaxis: { title: { text: y }, automargin: true },
  margin: { l: 60, r: 20, t: 24, b: 56 },
  showlegend: false,
  autosize: true,
});
/** Charts get a fixed-height box; Plotly fills it instead of measuring itself (which grew). */
const CHART_STYLE = { width: "100%", height: 340 };

function AnswerCard({ story }: { story: ModelingStory }) {
  const [copied, setCopied] = useState(false);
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
      <details className="model-methods">
        <summary>Methods paragraph for your paper</summary>
        <p>{story.methods_text}</p>
        <div className="model-methods-foot">
          <small className="muted">
            Written from the saved settings. Edit it to match your paper and add citations for the
            methods you report.
          </small>
          <button
            className="button small"
            onClick={() => {
              void navigator.clipboard
                ?.writeText(story.methods_text)
                .then(() => {
                  setCopied(true);
                  window.setTimeout(() => setCopied(false), 1600);
                })
                .catch(() => undefined);
            }}
          >
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
      </details>
    </section>
  );
}

/** Every saved metric for every model; cheap to compute, so all of them are one glance away. */
function MetricTable({
  metrics,
  scope,
}: {
  metrics: NonNullable<ModelingStory["metrics"]>;
  scope?: string;
}) {
  const [copied, setCopied] = useState(false);
  const best = Object.fromEntries(
    metrics.columns.map((column) => {
      const values = metrics.rows
        .filter((row) => row.role !== "baseline")
        .map((row) => row.values[column.key])
        .filter((value): value is number => value !== null && Number.isFinite(value));
      return [
        column.key,
        values.length > 1
          ? column.lower_is_better
            ? Math.min(...values)
            : Math.max(...values)
          : undefined,
      ];
    }),
  );
  const csv = [
    ["model", ...metrics.columns.map((column) => column.key)].join(","),
    ...metrics.rows.map((row) =>
      [
        JSON.stringify(row.model),
        ...metrics.columns.map((column) => row.values[column.key] ?? ""),
      ].join(","),
    ),
  ].join("\n");
  return (
    <section className="model-chart-card">
      <div className="model-card-head">
        <h3>All performance metrics</h3>
        <button
          className="text-button"
          onClick={() => {
            void navigator.clipboard
              ?.writeText(csv)
              .then(() => {
                setCopied(true);
                window.setTimeout(() => setCopied(false), 1600);
              })
              .catch(() => undefined);
          }}
        >
          {copied ? "Copied" : "Copy as CSV"}
        </button>
      </div>
      <div className="model-metric-table">
        <table>
          <thead>
            <tr>
              <th scope="col">Metric</th>
              {metrics.rows.map((row) => (
                <th scope="col" key={row.model} className={row.role}>
                  {row.model}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {metrics.columns.map((column) => (
              <tr key={column.key}>
                <th
                  scope="row"
                  title={column.lower_is_better ? "Lower is better" : "Higher is better"}
                >
                  {column.label}
                  <span aria-hidden="true">{column.lower_is_better ? " ↓" : " ↑"}</span>
                </th>
                {metrics.rows.map((row) => {
                  const value = row.values[column.key];
                  return (
                    <td
                      key={row.model}
                      className={`${row.role} ${value !== null && value === best[column.key] ? "best" : ""}`}
                    >
                      {value === null ? "—" : fmt(value)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Measured on the {scope ?? "test data"}. Arrows show which direction is better; the best
        model on each metric is bold.
      </p>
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
    <>
      <Plot
        data={figure.data as never}
        layout={
          {
            ...figure.layout,
            autosize: true,
            height: undefined,
            width: undefined,
            margin: { l: 62, r: 24, t: 56, b: 58 },
          } as never
        }
        config={plotConfig}
        useResizeHandler
        className="model-chart"
        style={CHART_STYLE}
      />
      <button
        className="text-button model-chart-edit"
        onClick={() => onOpenObject(`figure:${detail.object.id}:${encodeURIComponent(name)}`)}
      >
        Open in Figure Studio
      </button>
    </>
  );
}

function PermutationChart({
  test,
  height = 340,
}: {
  test: NonNullable<ModelingStory["permutation"]>;
  height?: number;
}) {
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
          ...baseLayout("", test.metric_label, "Shuffled runs"),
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
      className="model-chart"
      style={{ ...CHART_STYLE, height }}
    />
  );
}

function PairedChart({ paired: given }: { paired: NonNullable<ModelingStory["paired"]> }) {
  const paired = {
    ...given,
    lower: given.lower ?? given.difference,
    upper: given.upper ?? given.difference,
  };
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
          ...baseLayout("", `Improvement in ${paired.metric_label}`, ""),
          margin: { l: 24, r: 24, t: 30, b: 52 },
          xaxis: {
            title: { text: `Improvement in ${paired.metric_label}` },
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
      className="model-chart"
      style={{ ...CHART_STYLE, height: 170 }}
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
          ...baseLayout("", "", scores.metric_label),
        } as never
      }
      config={plotConfig}
      useResizeHandler
      className="model-chart"
      style={{ ...CHART_STYLE, height: 290 }}
    />
  );
}

function Record({ detail, open = false }: { detail: ObjectDetailResponse; open?: boolean }) {
  const tables = Object.entries(detail.view.tables).filter(([, table]) => present(table));
  return (
    <details className="model-record" open={open}>
      <summary>Full record: every prediction, table and setting ({tables.length} tables)</summary>
      <div className="model-record-body">
        {detail.view.sections.length > 0 && (
          <section>
            <h3>Limits to keep in mind</h3>
            <ul>
              {detail.view.sections.flatMap((section) =>
                section.items.map((item) => <li key={`${section.title}:${item}`}>{item}</li>),
              )}
            </ul>
          </section>
        )}
        {tables.map(([name, table]) => (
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
    </details>
  );
}

function ChartCard({
  title,
  caption,
  children,
}: {
  title: string;
  caption?: string;
  children: ReactNode;
}) {
  return (
    <section className="model-chart-card">
      <h3>{title}</h3>
      <div className="model-chart-frame">{children}</div>
      {caption && <p>{caption}</p>}
    </section>
  );
}

function OutcomeBody({
  detail,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
}) {
  const story = detail.view.story as ModelingStory | null | undefined;
  const classification = story?.task === "classification";
  const mainFigure = classification ? "confusion_matrix" : "observed_vs_predicted";
  const notices = detail.view.notices.map((notice) => (
    <div className="inline-note warning" key={notice}>
      {notice}
    </div>
  ));
  if (!story)
    return (
      <>
        {notices}
        <Record detail={detail} open />
      </>
    );
  return (
    <div className="model-story">
      {notices}
      <AnswerCard story={story} />
      <div className="model-chart-grid">
        <div className="model-chart-stack">
          {detail.view.figures?.[mainFigure] && (
            <ChartCard
              title={
                classification ? "Which classes were confused" : "How close the predictions were"
              }
              caption={
                classification
                  ? "Rows are the true class, columns the predicted class."
                  : "Each dot is one person: the real value against the prediction made while that person was in the test part. Dots on the diagonal are perfect predictions."
              }
            >
              <SavedFigure detail={detail} name={mainFigure} onOpenObject={onOpenObject} />
            </ChartCard>
          )}
          {story.metrics && <MetricTable metrics={story.metrics} scope={story.metrics_scope} />}
        </div>
        <div className="model-chart-stack">
          {story.paired && (
            <ChartCard
              title={`Does ${story.candidate} beat ${story.reference}?`}
              caption={story.paired.text}
            >
              {story.paired.added_value && story.paired.null?.length ? (
                <PermutationChart
                  test={{
                    metric: story.paired.metric,
                    metric_label: `Gain in ${story.paired.metric_label} over ${story.reference}`,
                    observed: story.paired.observed ?? story.paired.difference,
                    null: story.paired.null,
                    as_good: story.paired.as_good ?? 0,
                    runs: story.paired.runs ?? story.paired.null.length,
                    p: story.paired.p ?? 1,
                    p_adjusted: story.paired.p_adjusted ?? story.paired.p ?? 1,
                    lower_is_better: false,
                    text: story.paired.text,
                  }}
                  height={story.permutation ? 230 : 300}
                />
              ) : (
                <PairedChart paired={story.paired} />
              )}
            </ChartCard>
          )}
          {story.permutation && (
            <ChartCard title="Could this score happen by chance?" caption={story.permutation.text}>
              <PermutationChart test={story.permutation} height={story.paired ? 230 : 300} />
              {detail.view.figures?.permutation_null && (
                <FigureLink
                  analysisId={detail.object.id}
                  figure="permutation_null"
                  onOpen={onOpenObject}
                />
              )}
            </ChartCard>
          )}
          {!story.permutation && !story.paired && (
            <section className="model-chart-card model-untested">
              <h3>Could this score happen by chance?</h3>
              <p>
                No test was requested, so these scores describe performance without testing it. Run
                the model again with a permutation test (under "Change settings") to check it
                against chance.
              </p>
            </section>
          )}
        </div>
      </div>
      <section className="model-tested">
        <h2>How it was tested</h2>
        <div className="model-chart-grid">
          <div className="model-chart-stack">
            <p className="model-tested-text">{story.validation.text}</p>
            <section className="model-chart-card">
              <h3>Who trained and who was tested</h3>
              <FoldDiagram validation={story.validation} />
            </section>
          </div>
          {story.fold_scores && (
            <ChartCard
              title="How much the score varied across folds"
              caption={story.fold_scores.text}
            >
              <FoldScores scores={story.fold_scores} candidate={story.candidate} />
              <FigureLink
                analysisId={detail.object.id}
                figure="fold_scores"
                onOpen={onOpenObject}
              />
            </ChartCard>
          )}
        </div>
      </section>
      <Record detail={detail} />
    </div>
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
