import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { ObjectDetailResponse, Scalar } from "../types/contracts";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const display = (value: Scalar) =>
  value === null || value === ""
    ? "—"
    : typeof value === "number" && !Number.isInteger(value)
      ? value.toFixed(3)
      : String(value);

export function RepresentationComparisonViewer({
  detail,
  onOpenObject,
  onAddToReport,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
  onAddToReport?: (id: string) => void;
}) {
  const view = detail.view;
  const interpretation = view.sections.find(
    (section) => section.title === "Preliminary interpretation",
  );
  const coverage = view.sections.find((section) => section.title === "Coverage and comparability");
  const visual = view.sections.find((section) => section.title === "About the aligned 2D view");
  const limits = view.sections.find((section) => section.title === "Technical limits");
  const representations = view.related.filter((object) => object.kind === "representation");

  return (
    <section
      className="object-viewer comparison-viewer"
      aria-labelledby="object-title"
      data-viewer-type="representation_comparison"
    >
      <div className="eyebrow">Representation comparison / {detail.object.status}</div>
      <div className="title-row">
        <div>
          <h1 id="object-title">{detail.object.name}</h1>
          <p>How consistently two text models organize the same documents.</p>
        </div>
        <span className="badge">Revision {detail.object.revision}</span>
      </div>
      <section className="object-actions" aria-label="Object actions">
        {onAddToReport && (
          <button className="button" onClick={() => onAddToReport(detail.object.id)}>
            Add to report
          </button>
        )}
        {representations.map((representation) => (
          <button
            key={representation.id}
            className="button"
            onClick={() => onOpenObject(representation.id)}
          >
            Inspect · {representation.name}
          </button>
        ))}
      </section>

      {interpretation && (
        <section className="card comparison-interpretation">
          <div className="viewer-card-head">
            <div>
              <p className="overline">First-pass reading</p>
              <h2>What this comparison suggests</h2>
              <p>{interpretation.description}</p>
            </div>
            <span className="chip">Descriptive guidance</span>
          </div>
          <div className="comparison-findings">
            {interpretation.items.map((item, index) => (
              <div key={item}>
                <span>{index + 1}</span>
                <p>{item}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {view.metrics.length > 0 && (
        <div className="viewer-metrics comparison-metrics" aria-label="Comparison summary">
          {view.metrics.map((metric) => (
            <div key={metric.label}>
              <span>{metric.label}</span>
              <strong>{display(metric.value)}</strong>
              {metric.note && <small>{metric.note}</small>}
            </div>
          ))}
        </div>
      )}

      <div className="comparison-context-grid">
        {coverage && (
          <section className="card">
            <p className="overline">Fair comparison</p>
            <h2>{coverage.title}</h2>
            <ul>
              {coverage.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        )}
        {visual && (
          <section className="card">
            <p className="overline">Secondary evidence</p>
            <h2>{visual.title}</h2>
            <ul>
              {visual.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        )}
      </div>

      {view.figure && (
        <section className="card viewer-figure comparison-figure">
          <div className="viewer-card-head">
            <div>
              <p className="overline">Aligned two-dimensional aid</p>
              <h2>Where the models place documents differently</h2>
              <p>
                Use this to inspect the pattern visually. The global and neighborhood metrics above
                retain more of the original representation geometry.
              </p>
            </div>
            <span className="chip">PCA display only</span>
          </div>
          <Plot
            data={view.figure.data as never}
            layout={{ ...view.figure.layout, autosize: true } as never}
            config={{ responsive: true, displaylogo: false } as never}
            useResizeHandler
            className="viewer-plot"
          />
        </section>
      )}

      <section className="card related-objects">
        <p className="overline">Compared inputs</p>
        <h2>Source representations</h2>
        {representations.length ? (
          <div className="related-grid">
            {representations.map((object) => (
              <button key={object.id} onClick={() => onOpenObject(object.id)}>
                <span>{object.kind.replaceAll("_", " ")}</span>
                <strong>{object.name}</strong>
                <small>{object.description}</small>
              </button>
            ))}
          </div>
        ) : (
          <p className="muted">The source representation links are unavailable.</p>
        )}
      </section>

      <details className="card comparison-technical">
        <summary>Technical metrics, diagnostics and provenance</summary>
        {limits && (
          <section>
            <h2>Interpretation limits</h2>
            <ul>
              {limits.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        )}
        {Object.entries(view.tables).map(([name, table]) => (
          <ScientificTable
            key={name}
            name={
              name === "comparisons" ? "Complete comparison metrics" : "Coverage by representation"
            }
            table={table}
          />
        ))}
        <details className="raw-details">
          <summary>Raw settings and provenance</summary>
          <div className="object-detail-grid">
            <section>
              <h2>Settings</h2>
              <pre className="object-json">{JSON.stringify(detail.settings, null, 2)}</pre>
            </section>
            <section>
              <h2>Provenance</h2>
              <pre className="object-json">{JSON.stringify(detail.provenance, null, 2)}</pre>
            </section>
          </div>
        </details>
      </details>
    </section>
  );
}
