import type { MeasuresDraft } from "../workspace/types";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { ObjectDetailResponse, ProjectResponse, Scalar } from "../types/contracts";
import { ModelingResultViewer } from "./ModelingResultViewer";
import { RepresentationViewer } from "./RepresentationViewer";
import { ScaleResultViewer } from "./ScaleResultViewer";
import { StructureCheckViewer } from "./StructureCheckViewer";
import { humanize } from "./labels";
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

/** The tables worth reading in place for each analysis; the rest sit in one collapsed section. */
const KEY_TABLES: Record<string, string[]> = {
  projection: ["explained_variance"],
  scale_scoring: ["score_distributions"],
  reliability: ["item_summary", "item_statistics"],
  factor_assessment: ["parallel_analysis", "item_kmo"],
  efa: ["loadings", "item_diagnostics", "factor_correlations"],
  representation_comparison: ["comparisons", "coverage"],
  structure_search: ["summary"],
  structure: ["topics", "topic_quality"],
  structure_stability: ["topic_stability", "reruns"],
  data_exploration: ["summary"],
};

export function ObjectViewer({
  detail,
  source,
  project,
  onChanged,
  onOpenObject,
  onSelectContext,
  onCompareRepresentation,
  onPredictFrom,
  onStartScale,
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
  onPredictFrom?: (id: string) => void;
  onStartScale?: (seed: Partial<MeasuresDraft>) => void;
  onOpenStructure?: (id: string, mode?: "compare" | "stability") => void;
  onAddToReport?: (id: string) => void;
}) {
  if (!detail)
    return (
      <section className="card object-view" aria-busy="true">
        <h1>Loading object…</h1>
      </section>
    );
  if (["prediction_experiment", "prediction"].includes(detail.analysis_type))
    return (
      <ModelingResultViewer
        detail={detail}
        source={source}
        onOpenObject={onOpenObject}
        onSelectContext={onSelectContext}
        onAddToReport={onAddToReport}
      />
    );
  if (["efa", "factor_assessment"].includes(detail.analysis_type) && detail.view.story)
    return (
      <StructureCheckViewer
        detail={detail}
        onOpenObject={onOpenObject}
        onAddToReport={onAddToReport}
        onStartScale={onStartScale}
      />
    );
  if (detail.object.kind === "scale_spec")
    return (
      <ScaleResultViewer
        detail={detail}
        onOpenObject={onOpenObject}
        onAddToReport={onAddToReport}
        onStartScale={onStartScale}
      />
    );
  if (["structure", "structure_comparison", "structure_stability"].includes(detail.analysis_type))
    return (
      <StructureResultViewer
        detail={detail}
        source={source}
        project={project}
        onChanged={onChanged}
        onOpenObject={onOpenObject}
        onOpenStructure={onOpenStructure}
        onAddToReport={onAddToReport}
      />
    );
  if (detail.analysis_type === "representation" && detail.view.story)
    return (
      <RepresentationViewer
        detail={detail}
        source={source}
        onOpenObject={onOpenObject}
        onAddToReport={onAddToReport}
        onCompareRepresentation={onCompareRepresentation}
        onOpenStructure={onOpenStructure}
        onPredictFrom={onPredictFrom}
      />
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
  const outcomes = view.related.filter((object) => object.analysis_type === "prediction");
  const keyNames = (KEY_TABLES[detail.analysis_type] ?? []).filter((name) => view.tables[name]);
  const otherTables = Object.entries(view.tables).filter(([name]) => !keyNames.includes(name));
  const keyTables = keyNames.map((name) => (
    <ScientificTable key={name} name={name} table={view.tables[name]} />
  ));
  // A one-factor loading "heatmap" is a single colored column; the loadings table says more.
  const loadingColumns = Object.keys(view.tables.loadings?.records?.[0] ?? {}).length;
  const showFigure = Boolean(view.figure) && !(view.view_type === "efa" && loadingColumns <= 2);
  const tablesFirst = view.view_type === "efa";
  return (
    <section
      className="object-viewer"
      aria-labelledby="object-title"
      data-viewer-type={view.view_type}
    >
      <div className="eyebrow">
        {humanize(detail.analysis_type)}
        {detail.object.status !== "saved" ? ` · ${humanize(detail.object.status)}` : ""}
      </div>
      <div className="title-row">
        <div>
          <h1 id="object-title">{detail.object.name}</h1>
          <p>{view.purpose}</p>
        </div>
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
        {detail.analysis_type === "prediction" &&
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
      {tablesFirst && keyTables}
      {showFigure && view.figure && (
        <section className="card viewer-figure">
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
                <h2>Variance explained by each component</h2>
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
      {!tablesFirst && keyTables}
      {otherTables.length > 0 && (
        <details className="card raw-details">
          <summary>
            {keyNames.length ? "All other result tables" : "Result tables"} ({otherTables.length})
          </summary>
          {otherTables.map(([name, table]) => (
            <ScientificTable key={name} name={name} table={table} />
          ))}
        </details>
      )}
      <section className="card related-objects">
        <h2>Related objects</h2>
        {view.related.length ? (
          <div className="related-grid">
            {view.related.map((object) => (
              <button key={object.id} onClick={() => onOpenObject(object.id)}>
                <span>{humanize(object.analysis_type || object.kind)}</span>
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
        <summary>All settings (technical)</summary>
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
