import { useEffect, useMemo, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { ObjectDetailResponse, Scalar } from "../types/contracts";
import { ScientificTable } from "./ScientificTable";

const Plot = createPlotlyComponent(Plotly);
type ResultTab = "overview" | "predictions" | "validation" | "evidence" | "methods";
const tabs: Array<{ id: ResultTab; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "predictions", label: "Predictions" },
  { id: "validation", label: "Validation" },
  { id: "evidence", label: "Statistical evidence" },
  { id: "methods", label: "Methods & provenance" },
];
const value = (entry: Scalar | undefined) =>
  entry === null || entry === undefined || entry === ""
    ? "—"
    : typeof entry === "number"
      ? entry.toLocaleString(undefined, { maximumFractionDigits: 3 })
      : String(entry);
const present = (table: ObjectDetailResponse["view"]["tables"][string] | undefined) =>
  Boolean(table && table.rows > 0 && table.records.length > 0);

function Tables({ detail, names }: { detail: ObjectDetailResponse; names: string[] }) {
  const available = names.filter((name) => present(detail.view.tables[name]));
  if (!available.length)
    return (
      <div className="model-empty">
        <strong>No saved records for this view</strong>
        <p>
          The analysis did not produce an applicable table. Nothing is inferred from its absence.
        </p>
      </div>
    );
  return (
    <div className="model-table-stack">
      {available.map((name) => (
        <ScientificTable key={name} name={name} table={detail.view.tables[name]} />
      ))}
    </div>
  );
}

function FigureGallery({
  detail,
  preferred,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  preferred?: string;
  onOpenObject: (id: string) => void;
}) {
  const figures = detail.view.figures ?? {};
  const entries = Object.entries(figures);
  const fallback = entries[0]?.[0] ?? "";
  const [selected, setSelected] = useState(
    preferred && detail.view.figures?.[preferred] ? preferred : fallback,
  );
  useEffect(
    () => setSelected(preferred && detail.view.figures?.[preferred] ? preferred : fallback),
    [detail.object.id, fallback, preferred],
  );
  if (!entries.length)
    return (
      <div className="model-empty">
        <strong>No saved figure is available</strong>
        <p>This view does not generate a substitute chart from illustrative data.</p>
      </div>
    );
  const figure = figures[selected] ?? entries[0][1];
  return (
    <section className="model-figure-stage" aria-label="Saved figure gallery">
      <div className="model-figure-toolbar">
        <div>
          <span className="overline">Python Plotly · saved output</span>
          <h3>{selected.replaceAll("_", " ")}</h3>
        </div>
        <div className="button-row">
          {entries.length > 1 && (
            <label>
              Figure
              <select
                aria-label="Figure"
                value={selected}
                onChange={(event) => setSelected(event.target.value)}
              >
                {entries.map(([name]) => (
                  <option key={name} value={name}>
                    {name.replaceAll("_", " ")}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button
            className="button"
            onClick={() =>
              onOpenObject(`figure:${detail.object.id}:${encodeURIComponent(selected)}`)
            }
          >
            Edit in Figure Studio
          </button>
        </div>
      </div>
      <Plot
        data={figure.data as never}
        layout={
          { ...figure.layout, autosize: true, margin: { l: 62, r: 28, t: 62, b: 58 } } as never
        }
        config={{ responsive: true, displaylogo: false } as never}
        useResizeHandler
        className="modeling-result-plot"
      />
    </section>
  );
}

function ExperimentOverview({
  detail,
  onOpenObject,
  onSelectContext,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
  onSelectContext?: (id: string) => void;
}) {
  const rows = detail.view.tables.outcomes?.records ?? [];
  const outcomes = Array.from(new Set(rows.map((row) => String(row.outcome))));
  const [selected, setSelected] = useState(outcomes[0] ?? "");
  const related = detail.view.related.filter((item) =>
    ["prediction", "layerwise_prediction"].includes(item.analysis_type ?? ""),
  );
  const selectedChild =
    related.find((item) => item.name.endsWith(`· ${selected}`)) ??
    related.find((item) => item.name.includes(selected));
  const selectedRows = rows.filter((row) => String(row.outcome) === selected);
  const comparisonCandidate = String(detail.settings.comparison_candidate ?? "");
  const primary =
    selectedRows.find((row) => comparisonCandidate && String(row.model) === comparisonCandidate) ??
    selectedRows.find((row) => !String(row.model).startsWith("Dummy:")) ??
    selectedRows[0];
  const comparisonRows = selectedRows.filter((row) => !String(row.model).startsWith("Dummy:"));
  const metric = ["r2", "mae", "balanced_accuracy", "accuracy", "f1_macro"].find(
    (name) => typeof primary?.[name] === "number",
  );
  const adjustedP = primary?.p_adjusted ?? primary?.p_value;
  return (
    <section className="model-result-shell" data-viewer-type="prediction_experiment">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Modeling experiment · saved</p>
          <h1>{detail.object.name}</h1>
          <p>
            {String(
              (detail.summary.results &&
                (detail.summary.results as Record<string, unknown>).validation_scope) ||
                detail.view.purpose,
            )}
          </p>
        </div>
        <span className="model-status">Complete</span>
      </header>
      {detail.view.notices.map((notice) => (
        <div className="inline-note warning" key={notice}>
          {notice}
        </div>
      ))}
      <div className="model-kpi-row">
        <div>
          <span>Outcomes</span>
          <strong>{outcomes.length}</strong>
        </div>
        <div>
          <span>Evaluation</span>
          <strong>
            {String(detail.settings.evaluation_mode ?? "all-data CV").replaceAll("_", " ")}
          </strong>
        </div>
        <div>
          <span>Estimator</span>
          <strong>{String(detail.settings.estimator ?? "multiple")}</strong>
        </div>
        <div>
          <span>Estimated fits</span>
          <strong>{value(detail.settings.estimated_fits as Scalar)}</strong>
        </div>
      </div>
      <section className="model-outcome-overview card">
        <div className="model-section-heading">
          <div>
            <p className="overline">Outcome navigator</p>
            <h2>Performance across targets</h2>
            <p>
              Select a target to update its summary and saved figure. Open it for predictions,
              validation and evidence.
            </p>
          </div>
          <div className="button-row">
            {detail.view.figures?.[selected] && (
              <button
                className="button"
                onClick={() =>
                  onOpenObject(`figure:${detail.object.id}:${encodeURIComponent(selected)}`)
                }
              >
                Edit figure
              </button>
            )}
            {selectedChild && (
              <button className="button primary" onClick={() => onOpenObject(selectedChild.id)}>
                Inspect {selected}
              </button>
            )}
          </div>
        </div>
        <div className="model-outcome-layout">
          <div className="model-outcome-list" role="listbox" aria-label="Experiment outcomes">
            {outcomes.map((outcome) => {
              const records = rows.filter((row) => String(row.outcome) === outcome);
              const row =
                records.find((item) => !String(item.model).startsWith("Dummy:")) ?? records[0];
              const score = ["r2", "mae", "balanced_accuracy", "accuracy", "f1_macro"].find(
                (name) => typeof row?.[name] === "number",
              );
              const child =
                related.find((item) => item.name.endsWith(`· ${outcome}`)) ??
                related.find((item) => item.name.includes(outcome));
              return (
                <button
                  role="option"
                  aria-selected={selected === outcome}
                  className={selected === outcome ? "active" : ""}
                  key={outcome}
                  onClick={() => {
                    setSelected(outcome);
                    if (child) onSelectContext?.(child.id);
                  }}
                >
                  <span>
                    <strong>{outcome}</strong>
                    <small>
                      N {value(row?.n)} · {value(row?.model)}
                      {typeof row?.p_adjusted === "number"
                        ? ` · adjusted p ${value(row.p_adjusted)}`
                        : " · evidence not run"}
                    </small>
                  </span>
                  <b>
                    {score ? value(row?.[score]) : "—"}
                    <small>{score?.replaceAll("_", " ")}</small>
                  </b>
                </button>
              );
            })}
          </div>
          <div className="model-outcome-focus">
            <div className="model-focus-summary">
              <div>
                <span>Selected outcome</span>
                <strong>{selected}</strong>
              </div>
              <div>
                <span>{metric?.replaceAll("_", " ") ?? "Primary metric"}</span>
                <strong>{value(primary?.[metric ?? ""] as Scalar)}</strong>
              </div>
              <div>
                <span>Eligible N</span>
                <strong>{value(primary?.n as Scalar)}</strong>
              </div>
              <div>
                <span>Evidence</span>
                <strong>
                  {typeof adjustedP === "number" ? `p ${value(adjustedP as Scalar)}` : "Not run"}
                </strong>
              </div>
            </div>
            {comparisonRows.length > 1 && (
              <div className="model-block-results" aria-label="Predictor block results">
                {comparisonRows.map((row) => (
                  <div
                    key={String(row.model)}
                    className={String(row.model) === comparisonCandidate ? "primary" : ""}
                  >
                    <span>{value(row.model)}</span>
                    <strong>{metric ? value(row[metric] as Scalar) : "—"}</strong>
                    <small>{metric?.replaceAll("_", " ")}</small>
                  </div>
                ))}
              </div>
            )}
            {detail.view.figures?.[selected] ? (
              <Plot
                data={detail.view.figures[selected].data as never}
                layout={
                  {
                    ...detail.view.figures[selected].layout,
                    autosize: true,
                    margin: { l: 58, r: 24, t: 52, b: 52 },
                  } as never
                }
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                className="modeling-result-plot"
              />
            ) : (
              <div className="model-empty">
                No compatible parent figure was saved for this target.
              </div>
            )}
          </div>
        </div>
      </section>
      <details className="model-disclosure">
        <summary>Experiment diagnostics and provenance</summary>
        {detail.view.sections.map((section) => (
          <div key={section.title}>
            <h3>{section.title}</h3>
            <ul>
              {section.items.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        ))}
      </details>
    </section>
  );
}

function OutcomeResult({
  detail,
  onOpenObject,
}: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
}) {
  const [tab, setTab] = useState<ResultTab>("overview");
  const parent = detail.view.related.find((item) => item.analysis_type === "prediction_experiment");
  const metrics = detail.view.tables.metrics?.records ?? [];
  const primary = metrics.find((row) => !String(row.model).startsWith("Dummy:")) ?? metrics[0];
  const preferredFigure =
    detail.analysis_type === "layerwise_prediction"
      ? "layer_profile"
      : tab === "evidence"
        ? "permutation_null"
        : detail.settings.task === "classification"
          ? "confusion_matrix"
          : "observed_vs_predicted";
  const hasEvidence =
    present(detail.view.tables.inference) || present(detail.view.tables.conditional_intervals);
  const tabTables = useMemo(
    () => ({
      overview: ["metrics", "paired_comparisons", "corrected_cv_comparisons", "layer_profile"],
      predictions: [
        "predictions",
        ...Object.keys(detail.view.tables).filter(
          (name) =>
            name.startsWith("confusion::") ||
            name.startsWith("calibration::") ||
            name.startsWith("thresholds::"),
        ),
      ],
      validation: [
        "repeat_metrics",
        "fold_metrics",
        "development_metrics",
        "development_repeat_metrics",
        "development_fold_metrics",
        "split_summary",
        "tuning",
        "feature_selection",
        "metric_valid_repeats",
        "layer_repeat_metrics",
      ],
      evidence: [
        "inference",
        "conditional_intervals",
        "paired_conditional_intervals",
        "corrected_cv_comparisons",
        "permutation_scores",
      ],
      methods: [],
    }),
    [detail],
  );
  return (
    <section className="model-result-shell" data-viewer-type={detail.view.view_type}>
      <header className="model-result-header">
        <div>
          <p className="eyebrow">{detail.analysis_type.replaceAll("_", " ")} · saved</p>
          <h1>{detail.object.name}</h1>
          <p>{detail.view.purpose}</p>
        </div>
        <div className="model-header-actions">
          {parent && (
            <button className="button" onClick={() => onOpenObject(parent.id)}>
              ← Experiment
            </button>
          )}
          <span className="model-status">Revision {detail.object.revision}</span>
        </div>
      </header>
      {detail.view.notices.map((notice) => (
        <div className="inline-note warning" key={notice}>
          {notice}
        </div>
      ))}
      <div className="model-kpi-row">
        <div>
          <span>Model</span>
          <strong>{value(primary?.model)}</strong>
        </div>
        <div>
          <span>Eligible N</span>
          <strong>
            {value((detail.summary.results as Record<string, Scalar> | undefined)?.n_observations)}
          </strong>
        </div>
        {["r2", "mae", "balanced_accuracy", "accuracy"]
          .filter((name) => typeof primary?.[name] === "number")
          .slice(0, 2)
          .map((name) => (
            <div key={name}>
              <span>{name.replaceAll("_", " ")}</span>
              <strong>{value(primary[name])}</strong>
            </div>
          ))}
      </div>
      <nav className="model-result-tabs" aria-label="Model result views">
        {tabs.map((item) => (
          <button
            key={item.id}
            aria-current={tab === item.id ? "page" : undefined}
            className={tab === item.id ? "active" : ""}
            onClick={() => setTab(item.id)}
          >
            {item.label}
            {item.id === "evidence" && <i className={hasEvidence ? "available" : ""} />}
          </button>
        ))}
      </nav>
      <div className="model-result-view">
        {tab === "overview" && (
          <>
            <div className="model-view-intro">
              <div>
                <p className="overline">Scientific summary</p>
                <h2>
                  {detail.analysis_type === "layerwise_prediction"
                    ? "Observed layer profile"
                    : "Held-out predictive performance"}
                </h2>
                <p>
                  {detail.analysis_type === "layerwise_prediction"
                    ? "Scores use one matched cohort and split plan. Best observed is descriptive and selection-biased."
                    : "Primary model and baselines are shown on the saved evaluation design; negative results remain visible."}
                </p>
              </div>
            </div>
            <FigureGallery
              detail={detail}
              preferred={preferredFigure}
              onOpenObject={onOpenObject}
            />
            <Tables detail={detail} names={tabTables.overview} />
          </>
        )}
        {tab === "predictions" && (
          <>
            <div className="model-view-intro">
              <div>
                <p className="overline">Observation-level diagnostics</p>
                <h2>Predictions</h2>
                <p>
                  Rows are exact persisted out-of-fold or protected-test predictions. The preview
                  states its bounds.
                </p>
              </div>
            </div>
            <FigureGallery
              detail={detail}
              preferred={preferredFigure}
              onOpenObject={onOpenObject}
            />
            <Tables detail={detail} names={tabTables.predictions} />
          </>
        )}
        {tab === "validation" && (
          <>
            <div className="model-view-intro">
              <div>
                <p className="overline">Resampling design</p>
                <h2>Validation and tuning</h2>
                <p>
                  Fold and repeat variation is descriptive partition variation, not a sampling
                  confidence interval.
                </p>
              </div>
            </div>
            <Tables detail={detail} names={tabTables.validation} />
          </>
        )}
        {tab === "evidence" && (
          <>
            <div className="model-view-intro">
              <div>
                <p className="overline">Predeclared statistical evidence</p>
                <h2>{hasEvidence ? "Saved evidence" : "Evidence was not run"}</h2>
                <p>
                  {hasEvidence
                    ? "P-values and intervals below are shown only for the eligible saved design and declared metric."
                    : "This result contains no inferential evidence. Configure a new experiment to request an eligible test; opening this view never reruns a model."}
                </p>
              </div>
            </div>
            {detail.view.figures?.permutation_null && (
              <FigureGallery
                detail={detail}
                preferred="permutation_null"
                onOpenObject={onOpenObject}
              />
            )}
            <Tables detail={detail} names={tabTables.evidence} />
          </>
        )}
        {tab === "methods" && (
          <>
            <div className="model-view-intro">
              <div>
                <p className="overline">Reproducibility</p>
                <h2>Methods and provenance</h2>
                <p>Exact saved settings, source lineage, seeds and interpretation limits.</p>
              </div>
            </div>
            <div className="model-method-grid">
              {detail.view.sections.map((section) => (
                <section className="card" key={section.title}>
                  <h3>{section.title}</h3>
                  {section.description && <p>{section.description}</p>}
                  <ul>
                    {section.items.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>
            <details className="model-disclosure">
              <summary>Technical settings and provenance</summary>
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
            <details className="model-disclosure">
              <summary>All saved table records</summary>
              <p className="small muted">
                These are bounded previews of the immutable saved tables. Full records remain in the
                exported `.nlpsych` project archive.
              </p>
              {Object.entries(detail.view.tables)
                .filter(([, table]) => present(table))
                .map(([name, table]) => (
                  <ScientificTable key={name} name={name} table={table} />
                ))}
            </details>
          </>
        )}
      </div>
    </section>
  );
}

export function ModelingResultViewer(props: {
  detail: ObjectDetailResponse;
  onOpenObject: (id: string) => void;
  onSelectContext?: (id: string) => void;
}) {
  return props.detail.analysis_type === "prediction_experiment" ? (
    <ExperimentOverview {...props} />
  ) : (
    <OutcomeResult {...props} />
  );
}
