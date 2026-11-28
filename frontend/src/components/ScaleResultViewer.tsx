// A questionnaire scale, answer first: does everyone have a score, do the items hang together,
// do they measure one thing? Then the score distribution, each item, the one-factor check,
// subscales, and scoring code that reproduces the app's scores (view.story, built on the server).
import type { MeasuresDraft } from "../workspace/types";
import { useMemo, useState, type ReactNode } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { ObjectDetailResponse, ScaleStory } from "../types/contracts";
import { FigureLink } from "./FigureLink";

const Plot = createPlotlyComponent(Plotly);
const ACCENT = "#5b63e0";
const MUTED = "#a3a8bd";
const CHANCE = "#b26a00";
const SERIES = ["#5b63e0", "#e07b39", "#268269", "#c2417a", "#6c757d", "#b59b00"];
const plotConfig = { responsive: true, displaylogo: false } as never;

/** .89, −.12 */
export const coefficient = (value: number | null | undefined) => {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const text = Math.abs(value).toFixed(2).replace(/^0/, "");
  return (value < 0 ? "−" : "") + text;
};
const fmt = (value: number | null | undefined) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : value.toFixed(2);

/** Light to dark, one shade per response option. */
function shade(index: number, count: number) {
  const light = [223, 227, 251];
  const dark = [58, 67, 184];
  const t = count <= 1 ? 1 : index / (count - 1);
  const mix = light.map((value, channel) => Math.round(value + (dark[channel] - value) * t));
  return `rgb(${mix.join(",")})`;
}

export function ScaleAnswer({ story, children }: { story: ScaleStory; children?: ReactNode }) {
  return (
    <section
      className={`model-answer-card ${story.verdict === "ready" ? "supported" : story.verdict === "check" ? "not_supported" : ""}`}
      aria-label="Answer"
    >
      <p className="overline">
        {story.verdict === "ready"
          ? "Ready to use"
          : story.verdict === "check"
            ? "Worth a closer look"
            : "Description only"}
      </p>
      <h2>{story.headline}</h2>
      {story.detail && <p>{story.detail}</p>}
      <div className="model-answer-numbers">
        {story.facts.map((fact) => (
          <div key={fact.label}>
            <span>{fact.label}</span>
            <strong>{fact.value}</strong>
            {fact.note && <small>{fact.note}</small>}
          </div>
        ))}
      </div>
      {children}
    </section>
  );
}

function ScoreDistribution({
  story,
  onOpenObject,
}: {
  story: ScaleStory;
  onOpenObject?: (id: string) => void;
}) {
  const [scoreName, setScoreName] = useState(story.scores[0]?.name ?? "");
  const [split, setSplit] = useState("");
  const score = story.scores.find((item) => item.name === scoreName) ?? story.scores[0];
  const groups = story.splits.find((item) => item.column === split);
  const traces = useMemo(() => {
    if (!score) return [];
    if (!groups)
      return [
        {
          type: "histogram",
          x: score.values.filter((value) => value !== null),
          marker: { color: ACCENT },
          hovertemplate: "%{x}: %{y} people<extra></extra>",
        },
      ];
    const levels = [...new Set(groups.values.filter((value): value is string => value !== null))];
    return levels.map((level, index) => ({
      type: "histogram",
      name: level,
      x: score.values.filter((value, row) => value !== null && groups.values[row] === level),
      opacity: 0.62,
      marker: { color: SERIES[index % SERIES.length] },
      hovertemplate: `${level} · %{x}: %{y} people<extra></extra>`,
    }));
  }, [score, groups]);
  if (!score) return null;
  return (
    <section className="model-chart-card">
      <div className="model-card-head">
        <h3>How the scores are distributed</h3>
        <div className="scale-chart-controls">
          {story.scores.length > 1 && (
            <label>
              Score
              <select value={score.name} onChange={(event) => setScoreName(event.target.value)}>
                {story.scores.map((item) => (
                  <option key={item.name} value={item.name}>
                    {item.name}
                    {item.kind === "subscale" ? " (subscale)" : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          {story.splits.length > 0 && (
            <label>
              Split by
              <select value={split} onChange={(event) => setSplit(event.target.value)}>
                <option value="">Nothing</option>
                {story.splits.map((item) => (
                  <option key={item.column} value={item.column}>
                    {item.column}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      </div>
      <div className="model-chart-frame">
        <Plot
          data={traces as never}
          layout={
            {
              barmode: "overlay",
              bargap: 0.06,
              margin: { l: 52, r: 16, t: 16, b: 52 },
              xaxis: { title: { text: `${score.name} score` }, automargin: true },
              yaxis: { title: { text: "People" }, automargin: true },
              showlegend: Boolean(groups),
              legend: { orientation: "h", y: 1.12 },
              autosize: true,
            } as never
          }
          config={plotConfig}
          useResizeHandler
          className="model-chart"
          style={{ width: "100%", height: 300 }}
        />
        <FigureLink
          analysisId={story.scoring_analysis_id}
          figure="score_distribution"
          onOpen={onOpenObject}
        />
      </div>
      <p>
        {score.kind === "total" && !groups
          ? story.distribution_text
          : `Mean ${fmt(score.mean)} (SD ${fmt(score.sd)}); ${score.n_scored} people scored.`}
      </p>
    </section>
  );
}

function ItemTable({
  story,
  onOpenObject,
}: {
  story: ScaleStory;
  onOpenObject?: (id: string) => void;
}) {
  const alpha = story.reliability.alpha;
  const discrete = story.responses.length > 0 && story.responses.length <= 9;
  const index = new Map(story.responses.map((value, position) => [value, position]));
  const weakFit = (value: number | null) => value !== null && value < 0.3;
  return (
    <section className="model-chart-card">
      <h3>How each item behaves</h3>
      <div className="model-metric-table scale-item-table">
        <table>
          <thead>
            <tr>
              <th scope="col">Item</th>
              <th scope="col">{discrete ? "How people answered" : "Average answer"}</th>
              <th scope="col">Fits with the rest</th>
              <th scope="col">α without it</th>
            </tr>
          </thead>
          <tbody>
            {story.item_rows.map((row) => {
              const answered = row.counts.reduce((sum, item) => sum + item.count, 0) || 1;
              const raises =
                alpha !== null &&
                row.alpha_if_deleted !== null &&
                row.alpha_if_deleted > alpha + 0.005;
              return (
                <tr key={row.item}>
                  <th scope="row">
                    {row.item}
                    {row.reversed && <small>reverse-keyed</small>}
                  </th>
                  <td>
                    {discrete ? (
                      <div
                        className="scale-answer-bar"
                        role="img"
                        aria-label={row.counts
                          .map((item) => `${item.value}: ${item.count}`)
                          .join(", ")}
                      >
                        {row.counts.map((item) => (
                          <span
                            key={item.value}
                            title={`${item.value}: ${item.count} people`}
                            style={{
                              width: `${(item.count / answered) * 100}%`,
                              background: shade(index.get(item.value) ?? 0, story.responses.length),
                            }}
                          />
                        ))}
                      </div>
                    ) : (
                      fmt(row.mean)
                    )}
                  </td>
                  <td>
                    <div className="scale-fit">
                      <span className="scale-fit-track">
                        <span
                          className={weakFit(row.item_total) ? "weak" : ""}
                          style={{
                            width: `${Math.max(0, Math.min(1, row.item_total ?? 0)) * 100}%`,
                          }}
                        />
                      </span>
                      <span>{coefficient(row.item_total)}</span>
                    </div>
                  </td>
                  <td className={raises ? "scale-raises" : ""}>
                    {coefficient(row.alpha_if_deleted)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {discrete && (
        <div className="scale-legend" aria-hidden="true">
          <span>
            Answers {story.responses[0]} → {story.responses.at(-1)}
          </span>
          <span className="scale-legend-swatches">
            {story.responses.map((value, position) => (
              <i key={value} style={{ background: shade(position, story.responses.length) }} />
            ))}
          </span>
        </div>
      )}
      <p>{story.item_text}</p>
      {discrete && (
        <FigureLink
          analysisId={story.scoring_analysis_id}
          figure="item_answers"
          onOpen={onOpenObject}
        />
      )}
    </section>
  );
}

function Structure({ story }: { story: ScaleStory }) {
  const structure = story.structure;
  if (!structure) return null;
  const k = structure.eigenvalues.map((_, index) => `Factor ${index + 1}`);
  const loadings = story.item_rows.filter((row) => row.loading !== null);
  return (
    <section className="model-tested">
      <h2>Does it measure one thing?</h2>
      <div className="model-chart-grid">
        <section className="model-chart-card">
          <div className="model-chart-frame">
            <Plot
              data={
                [
                  {
                    type: "bar",
                    x: k,
                    y: structure.eigenvalues,
                    name: "Your items",
                    marker: {
                      color: structure.eigenvalues.map((value, index) =>
                        value > structure.chance[index] ? ACCENT : MUTED,
                      ),
                    },
                    hovertemplate: "%{x}: %{y:.2f}<extra></extra>",
                  },
                  {
                    type: "scatter",
                    mode: "lines+markers",
                    x: k,
                    y: structure.chance,
                    name: "Random data (95th percentile)",
                    line: { color: CHANCE, dash: "dash", width: 2 },
                    marker: { color: CHANCE, size: 7 },
                    hovertemplate: "Random data: %{y:.2f}<extra></extra>",
                  },
                ] as never
              }
              layout={
                {
                  margin: { l: 52, r: 16, t: 16, b: 40 },
                  yaxis: { title: { text: "Eigenvalue" }, automargin: true },
                  legend: { orientation: "h", y: 1.14 },
                  autosize: true,
                } as never
              }
              config={plotConfig}
              useResizeHandler
              className="model-chart"
              style={{ width: "100%", height: 280 }}
            />
          </div>
          <p>{structure.text}</p>
        </section>
        {loadings.length > 0 && (
          <section className="model-chart-card">
            <div className="scale-loadings">
              <h3>How strongly each item reflects the factor</h3>
              {loadings.map((row) => (
                <div key={row.item}>
                  <span>{row.item}</span>
                  <span className="scale-fit-track">
                    <span
                      className={(row.loading ?? 0) < 0.4 ? "weak" : ""}
                      style={{ width: `${Math.min(1, Math.abs(row.loading ?? 0)) * 100}%` }}
                    />
                  </span>
                  <span>{coefficient(row.loading)}</span>
                </div>
              ))}
            </div>
            <p>
              Loadings from the one-factor model used for ω
              {story.reverse.length ? ", after reverse-keying" : ""}. Above .40 is usually taken as
              a clear contribution.
            </p>
          </section>
        )}
      </div>
    </section>
  );
}

function Subscales({ story }: { story: ScaleStory }) {
  if (!story.subscales.length) return null;
  return (
    <section className="model-tested">
      <h2>Subscales</h2>
      <div className="model-metric-table">
        <table>
          <thead>
            <tr>
              <th scope="col">Subscale</th>
              <th scope="col">Items</th>
              <th scope="col">α</th>
              <th scope="col">Scored</th>
              <th scope="col">Mean (SD)</th>
            </tr>
          </thead>
          <tbody>
            {story.subscales.map((sub) => (
              <tr key={sub.name}>
                <th scope="row">{sub.name}</th>
                <td className="scale-wrap">{sub.items.join(", ")}</td>
                <td>{coefficient(sub.alpha)}</td>
                <td>{sub.n_scored}</td>
                <td>
                  {fmt(sub.mean)} ({fmt(sub.sd)})
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

function ScoringCode({ story }: { story: ScaleStory }) {
  const [language, setLanguage] = useState<"python" | "r">("python");
  const [copied, setCopied] = useState(false);
  const code = story.export[language];
  const { python_checked: python, r_checked: r } = story.export;
  const scored = story.scores[0]?.n_scored ?? 0;
  const status =
    python === false || r === false
      ? `The ${python === false ? "Python" : "R"} version did not reproduce the app's scores. Please report this; don't use it as is.`
      : python && r
        ? `Gives the same ${scored} scores as the app: both versions were run on your data and checked before being shown.`
        : python && r === null
          ? `The Python version was run on your data and gives the same ${scored} scores. R is not installed here, so the R version is unchecked.`
          : "Written from the saved scale definition.";
  return (
    <section className="model-tested">
      <div className="model-card-head scale-code-head">
        <div>
          <h2>Use this scoring in your own code</h2>
          <p className={python === false || r === false ? "scale-code-warning" : "muted"}>
            {status}
          </p>
        </div>
        <div className="scale-code-actions">
          <div className="segmented" role="tablist" aria-label="Language">
            {(
              [
                ["python", "Python"],
                ["r", "R"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                role="tab"
                aria-selected={language === key}
                className={language === key ? "active" : ""}
                onClick={() => {
                  setLanguage(key);
                  setCopied(false);
                }}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            className="button small"
            onClick={() => {
              void navigator.clipboard
                ?.writeText(code)
                .then(() => {
                  setCopied(true);
                  window.setTimeout(() => setCopied(false), 1600);
                })
                .catch(() => undefined);
            }}
          >
            {copied ? "Copied" : "Copy"}
          </button>
          <button
            className="button small"
            onClick={() =>
              download(`${story.export.function}.${language === "python" ? "py" : "R"}`, code)
            }
          >
            Download
          </button>
        </div>
      </div>
      <pre className="scale-code">
        <code>{code}</code>
      </pre>
    </section>
  );
}

export function ScaleResultViewer({
  detail,
  onOpenObject,
  onAddToReport,
  onStartScale,
}: {
  detail: ObjectDetailResponse;
  onOpenObject?: (id: string) => void;
  onAddToReport?: (id: string) => void;
  onStartScale?: (seed: Partial<MeasuresDraft>) => void;
}) {
  const story = detail.view.story as ScaleStory | null | undefined;
  const settings = detail.settings as Record<string, unknown>;
  return (
    <section className="model-result-shell" data-viewer-type="scale">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Measures · Scale</p>
          <h1>{detail.object.name}</h1>
          {story && (
            <p className="model-lede">
              {story.scoring === "mean" ? "Mean" : story.prorate ? "Prorated sum" : "Sum"} of{" "}
              {story.items.length} items
              {story.reverse.length ? ` · ${story.reverse.join(", ")} reverse-keyed` : ""} · saved
              as a variable
            </p>
          )}
        </div>
        <div className="model-header-actions">
          {onStartScale && Array.isArray(settings.items) && (
            <button
              className="button"
              onClick={() => {
                const subscales = (settings.subscales ?? {}) as Record<string, string[]>;
                onStartScale({
                  mode: "score",
                  scaleName: `${String(settings.name ?? detail.object.name)}_revised`,
                  selected: settings.items as string[],
                  reverse: (settings.reverse_items as string[] | undefined) ?? [],
                  ...(typeof settings.minimum === "number" ? { minimum: settings.minimum } : {}),
                  ...(typeof settings.maximum === "number" ? { maximum: settings.maximum } : {}),
                  ...(settings.scoring === "sum" || settings.scoring === "mean"
                    ? { scoring: settings.scoring }
                    : {}),
                  subscales: Object.entries(subscales).map(([name, items]) => ({ name, items })),
                });
              }}
            >
              Edit scale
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
        {detail.view.notices.map((notice) => (
          <div className="inline-note warning" key={notice}>
            {notice}
          </div>
        ))}
        {story ? (
          <>
            <ScaleAnswer story={story}>
              <details className="model-methods">
                <summary>Methods paragraph for your paper</summary>
                <p>{story.methods_text}</p>
              </details>
            </ScaleAnswer>
            <div className="model-chart-grid">
              <ScoreDistribution story={story} onOpenObject={onOpenObject} />
              <ItemTable story={story} onOpenObject={onOpenObject} />
            </div>
            <Structure story={story} />
            <Subscales story={story} />
            <ScoringCode story={story} />
            {story.notes.map((note) => (
              <div className="inline-note" key={note}>
                {note}
              </div>
            ))}
          </>
        ) : null}
        <details className="model-record">
          <summary>Full record: the saved scale definition</summary>
          <div className="model-record-body">
            <pre className="object-json">{JSON.stringify(settings, null, 2)}</pre>
          </div>
        </details>
      </div>
    </section>
  );
}
