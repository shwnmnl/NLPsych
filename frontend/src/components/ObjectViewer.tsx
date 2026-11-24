import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { ObjectDetailResponse, ProjectResponse, Scalar } from "../types/contracts";
import { ModelingResultViewer } from "./ModelingResultViewer";
import { ScientificTable } from "./ScientificTable";
import { StructureResultViewer } from "./StructureResultViewer";
import { RepresentationComparisonViewer } from "./RepresentationComparisonViewer";
export { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
const display = (value: Scalar) =>
  value === null || value === ""
    ? "—"
    : typeof value === "number" && !Number.isInteger(value)
      ? value.toFixed(3)
      : String(value);

export function ObjectViewer({
  detail,
  source,
  project,
  onChanged,
  onOpenObject,
  onSelectContext,
  onCompareRepresentation,
  onOpenStructure,
  onAddToReport,
}: {
  detail?: ObjectDetailResponse;
  source?: DataSource;
  project?: ProjectResponse;
  onChanged?: () => Promise<void>;
  onOpenObject: (id: string) => void;
  onSelectContext?: (id: string) => void;
  onCompareRepresentation?: (id: string) => void;
  onOpenStructure?: (id: string, mode?: "compare" | "stability") => void;
  onAddToReport?: (id: string) => void;
}) {
  if (!detail)
    return (
      <section className="card object-view" aria-busy="true">
        <h1>Loading object…</h1>
      </section>
    );
  if (
    ["prediction_experiment", "prediction", "layerwise_prediction"].includes(detail.analysis_type)
  )
    return (
      <>
        <div className="context-action-bar">
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add this result to a report
            </button>
          )}
        </div>
        <ModelingResultViewer
          detail={detail}
          onOpenObject={onOpenObject}
          onSelectContext={onSelectContext}
        />
      </>
    );
  if (["structure", "structure_comparison", "structure_stability"].includes(detail.analysis_type))
    return (
      <>
        <div className="context-action-bar">
          {onAddToReport && (
            <button className="button" onClick={() => onAddToReport(detail.object.id)}>
              Add this result to a report
            </button>
          )}
        </div>
        <StructureResultViewer
          detail={detail}
          source={source}
          project={project}
          onChanged={onChanged}
          onOpenObject={onOpenObject}
          onOpenStructure={onOpenStructure}
        />
      </>
    );
  if (detail.analysis_type === "representation_comparison")
    return (
      <RepresentationComparisonViewer
        detail={detail}
        onOpenObject={onOpenObject}
        onAddToReport={onAddToReport}
      />
    );
  const view = detail.view;
  const projections = view.related.filter((object) => object.analysis_type === "projection");
  const comparisons = view.related.filter(
    (object) => object.analysis_type === "representation_comparison",
  );
  const sourceRepresentations = view.related.filter((object) => object.kind === "representation");
  const outcomes = view.related.filter((object) =>
    ["prediction", "layerwise_prediction"].includes(object.analysis_type ?? ""),
  );
  return (
    <section
      className="object-viewer"
      aria-labelledby="object-title"
      data-viewer-type={view.view_type}
    >
      <div className="eyebrow">
        {detail.analysis_type.replaceAll("_", " ")} / {detail.object.status}
      </div>
      <div className="title-row">
        <div>
          <h1 id="object-title">{detail.object.name}</h1>
          <p>{view.purpose}</p>
        </div>
        <span className="badge">Revision {detail.object.revision}</span>
      </div>
      {view.notices.map((notice) => (
        <div className="inline-note" key={notice}>
          {notice}
        </div>
      ))}
      <section className="object-actions" aria-label="Object actions">
        {onAddToReport && (
          <button className="button" onClick={() => onAddToReport(detail.object.id)}>
            Add to report
          </button>
        )}
        {Object.keys(view.figures ?? {}).map((name) => (
          <button
            key={`figure-${name}`}
            className="button"
            onClick={() => onOpenObject(`figure:${detail.object.id}:${encodeURIComponent(name)}`)}
          >
            Edit figure · {name.replaceAll("_", " ")}
          </button>
        ))}
        {detail.analysis_type === "representation" &&
          projections.map((projection) => (
            <button
              key={projection.id}
              className="button primary"
              onClick={() => onOpenObject(projection.id)}
            >
              View saved map · {projection.name}
            </button>
          ))}
        {detail.analysis_type === "representation" && !projections.length && (
          <span className="muted">
            No saved projection is linked. Open Language from New analysis to configure one; nothing
            runs automatically.
          </span>
        )}
        {detail.analysis_type === "representation" &&
          comparisons.map((comparison) => (
            <button
              key={comparison.id}
              className="button"
              onClick={() => onOpenObject(comparison.id)}
            >
              Open comparison · {comparison.name}
            </button>
          ))}
        {detail.analysis_type === "representation" && onCompareRepresentation && (
          <button className="button" onClick={() => onCompareRepresentation(detail.object.id)}>
            Compare representations…
          </button>
        )}
        {detail.analysis_type === "representation" && onOpenStructure && (
          <button className="button" onClick={() => onOpenStructure(detail.object.id)}>
            Discover topics…
          </button>
        )}
        {detail.analysis_type === "projection" &&
          sourceRepresentations.map((representation) => (
            <button
              key={representation.id}
              className="button"
              onClick={() => onOpenObject(representation.id)}
            >
              View source representation · {representation.name}
            </button>
          ))}
        {detail.analysis_type === "representation_comparison" &&
          sourceRepresentations.map((representation) => (
            <button
              key={representation.id}
              className="button"
              onClick={() => onOpenObject(representation.id)}
            >
              Inspect compared representation · {representation.name}
            </button>
          ))}
        {detail.analysis_type === "prediction_experiment" &&
          outcomes.map((outcome) => (
            <button key={outcome.id} className="button" onClick={() => onOpenObject(outcome.id)}>
              Open outcome · {outcome.name}
            </button>
          ))}
        {["prediction", "layerwise_prediction"].includes(detail.analysis_type) &&
          view.related
            .filter((object) => object.analysis_type === "prediction_experiment")
            .map((experiment) => (
              <button
                key={experiment.id}
                className="button"
                onClick={() => onOpenObject(experiment.id)}
              >
                Return to experiment · {experiment.name}
              </button>
            ))}
      </section>
      {view.metrics.length > 0 && (
        <div className="viewer-metrics" aria-label="Scientific summary">
          {view.metrics.map((metric) => (
            <div key={metric.label}>
              <span>{metric.label}</span>
              <strong>{display(metric.value)}</strong>
              {metric.note && <small>{metric.note}</small>}
            </div>
          ))}
        </div>
      )}
      {view.figure && (
        <section className="card viewer-figure">
          <div className="viewer-card-head">
            <div>
              <p className="overline">Stored scientific output</p>
              <h2>Saved figure</h2>
            </div>
            <span className="chip">Python Plotly</span>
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
      {view.view_type === "projection" &&
        Object.entries(view.figures ?? {})
          .filter(([name]) => name === "pca_scree")
          .map(([name, figure]) => (
            <section className="card viewer-figure" key={name}>
              <div className="viewer-card-head">
                <div>
                  <p className="overline">Stored PCA diagnostics</p>
                  <h2>Scree & cumulative variance</h2>
                  <p>Rendered from the saved fit; no projection is recomputed.</p>
                </div>
                <span className="chip">Fit diagnostic</span>
              </div>
              <Plot
                data={figure.data as never}
                layout={{ ...figure.layout, autosize: true } as never}
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                className="viewer-plot compact"
              />
            </section>
          ))}
      <div className="viewer-sections">
        {view.sections.map((section) => (
          <section className="card" key={section.title}>
            <p className="overline">Scientific context</p>
            <h2>{section.title}</h2>
            {section.description && <p>{section.description}</p>}
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </section>
        ))}
      </div>
      {Object.entries(view.tables).map(([name, table]) => (
        <ScientificTable key={name} name={name} table={table} />
      ))}
      <section className="card related-objects">
        <p className="overline">Project graph</p>
        <h2>Related objects</h2>
        {view.related.length ? (
          <div className="related-grid">
            {view.related.map((object) => (
              <button key={object.id} onClick={() => onOpenObject(object.id)}>
                <span>{object.kind.replaceAll("_", " ")}</span>
                <strong>{object.name}</strong>
                <small>{object.description}</small>
              </button>
            ))}
          </div>
        ) : (
          <p className="muted">No explicit saved-object relationships were recorded.</p>
        )}
      </section>
      <details className="card raw-details">
        <summary>Technical settings and provenance</summary>
        <div className="object-detail-grid">
          <section>
            <h2>Raw summary</h2>
            <pre className="object-json">{JSON.stringify(detail.summary, null, 2)}</pre>
          </section>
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
    </section>
  );
}
