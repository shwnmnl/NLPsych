// Item structure (factor assessment or exploratory factor analysis), answer first: how many
// things do these items measure, and which items go with which factor?
import type { MeasuresDraft } from "../workspace/types";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { ObjectDetailResponse, StructureCheckStory } from "../types/contracts";
import { FigureLink } from "./FigureLink";
import { ScientificTable } from "./ScientificTable";
import { coefficient } from "./ScaleResultViewer";

const Plot = createPlotlyComponent(Plotly);

/** Blue for positive loadings, orange for negative; darker = stronger. */
function cell(value: number) {
  const strength = Math.min(1, Math.abs(value));
  if (strength < 0.3) return { background: "transparent", color: "var(--color-text-muted)" };
  const [light, dark] =
    value >= 0
      ? [
          [223, 227, 251],
          [58, 67, 184],
        ]
      : [
          [250, 226, 196],
          [179, 92, 0],
        ];
  const t = (strength - 0.3) / 0.7;
  const mix = light.map((channel, index) => Math.round(channel + (dark[index] - channel) * t));
  return { background: `rgb(${mix.join(",")})`, color: t > 0.45 ? "#ffffff" : "var(--color-text)" };
}

export function StructureCheckViewer({
  detail,
  onOpenObject,
  onStartScale,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  onOpenObject?: (id: string) => void;
  onAddToReport?: (id: string) => void;
  onStartScale?: (seed: Partial<MeasuresDraft>) => void;
}) {
  const story = detail.view.story as StructureCheckStory;
  const tables = Object.entries(detail.view.tables).filter(([, table]) => table.rows > 0);
  const labels = story.eigenvalues.map((_, index) => `Factor ${index + 1}`);
  return (
    <section className="model-result-shell" data-viewer-type="structure-check">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Measures · Item structure</p>
          <h1>{detail.object.name}</h1>
          <p className="model-lede">{story.items.join(", ")}</p>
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
        <section
          className={`model-answer-card ${story.verdict === "ready" ? "supported" : story.verdict === "check" ? "not_supported" : ""}`}
          aria-label="Answer"
        >
          <p className="overline">
            {story.verdict === "ready"
              ? "Clear structure"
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
          <details className="model-methods">
            <summary>Methods paragraph for your paper</summary>
            <p>{story.methods_text}</p>
          </details>
        </section>
        <div className="model-chart-grid">
          <section className="model-chart-card">
            <h3>How many factors?</h3>
            <div className="model-metric-table structure-methods">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Method</th>
                    <th scope="col">Says</th>
                    <th scope="col">Because</th>
                  </tr>
                </thead>
                <tbody>
                  {story.methods.map((method) => (
                    <tr key={method.method} className={method.primary ? "" : "baseline"}>
                      <th scope="row">{method.method}</th>
                      <td>{method.says}</td>
                      <td className="scale-wrap">{method.because}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {story.eigenvalues.length > 0 && (
              <div className="model-chart-frame">
                <Plot
                  data={
                    [
                      {
                        type: "bar",
                        x: labels,
                        y: story.eigenvalues,
                        name: "Your items",
                        marker: {
                          color: story.eigenvalues.map((value, index) =>
                            story.chance[index] !== undefined && value > story.chance[index]
                              ? "#5b63e0"
                              : "#a3a8bd",
                          ),
                        },
                        hovertemplate: "%{x}: %{y:.2f}<extra></extra>",
                      },
                      ...(story.chance.length
                        ? [
                            {
                              type: "scatter",
                              mode: "lines+markers",
                              x: labels,
                              y: story.chance,
                              name: "Random data (95th percentile)",
                              line: { color: "#b26a00", dash: "dash", width: 2 },
                              marker: { color: "#b26a00", size: 7 },
                            },
                          ]
                        : []),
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
                  config={{ responsive: true, displaylogo: false } as never}
                  useResizeHandler
                  className="model-chart"
                  style={{ width: "100%", height: 260 }}
                />
              </div>
            )}
            {detail.view.figures?.scree_parallel && (
              <FigureLink
                analysisId={detail.object.id}
                figure="scree_parallel"
                onOpen={onOpenObject}
              />
            )}
            <p>
              A factor counts when your items' bar clears what random data give. Parallel analysis
              and MAP are aids, not proof of a single correct number.
            </p>
          </section>
          {story.loadings && (
            <section className="model-chart-card">
              <h3>Which items go with which factor</h3>
              <div className="model-metric-table">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Item</th>
                      {story.loadings.factors.map((factor) => (
                        <th scope="col" key={factor}>
                          {factor.replace("factor_", "Factor ")}
                        </th>
                      ))}
                      <th scope="col">Shared variance</th>
                    </tr>
                  </thead>
                  <tbody>
                    {story.loadings.rows.map((row) => (
                      <tr key={row.item}>
                        <th scope="row">
                          {row.item}
                          {(row.weak || row.cross) && (
                            <small className="structure-flag">
                              {row.weak ? "weak" : "cross-loads"}
                            </small>
                          )}
                        </th>
                        {row.values.map((value, index) => (
                          <td key={index}>
                            <span className="loading-cell" style={cell(value)}>
                              {coefficient(value)}
                            </span>
                          </td>
                        ))}
                        <td>{coefficient(row.communality)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {onStartScale && (
                <div className="button-row">
                  {story.loadings.factors.map((factor, index) => {
                    const rows = story.loadings!.rows.filter((row) => {
                      const strongest = row.values.reduce(
                        (best, value, i) =>
                          Math.abs(value) > Math.abs(row.values[best]) ? i : best,
                        0,
                      );
                      return (
                        strongest === index && Math.abs(row.values[index]) >= story.loadings!.cutoff
                      );
                    });
                    if (rows.length < 2) return null;
                    return (
                      <button
                        key={factor}
                        className="button small"
                        onClick={() =>
                          onStartScale({
                            mode: "score",
                            scaleName: `${factor}_scale`,
                            selected: rows.map((row) => row.item),
                            reverse: rows
                              .filter((row) => row.values[index] < 0)
                              .map((row) => row.item),
                            subscales: [],
                          })
                        }
                      >
                        Make a scale from {factor.replace("factor_", "Factor ")} ({rows.length}{" "}
                        items)
                      </button>
                    );
                  })}
                </div>
              )}
              {detail.view.figures?.loadings && (
                <FigureLink analysisId={detail.object.id} figure="loadings" onOpen={onOpenObject} />
              )}
              <p>
                Darker cells load more strongly; orange cells load negatively; loadings below .30
                are greyed. Shared variance (communality) is how much of an item the factors account
                for.
              </p>
            </section>
          )}
        </div>
        <details className="model-record">
          <summary>Full record: every table and setting ({tables.length} tables)</summary>
          <div className="model-record-body">
            {tables.map(([name, table]) => (
              <ScientificTable key={name} name={name} table={table} />
            ))}
            <pre className="object-json">{JSON.stringify(detail.settings, null, 2)}</pre>
          </div>
        </details>
      </div>
    </section>
  );
}
