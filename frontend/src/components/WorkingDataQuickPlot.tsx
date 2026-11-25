import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type {
  DatasetReview,
  Observation,
  QuickPlotResponse,
  QuickPlotSpec,
} from "../types/contracts";

const Plot = createPlotlyComponent(Plotly);
type SimpleKind = "Histogram" | "Box" | "Violin" | "Count";
type ColumnOption = { name: string; label: string; numeric: boolean; textSource?: string };

function labelFor(name: string) {
  return name.replace(/__word_count$/, " · word count").replaceAll("_", " ");
}

function wordCount(value: string) {
  return (value.match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu) ?? []).length;
}

function clientPlot(
  kind: SimpleKind,
  option: ColumnOption,
  observations: Observation[],
): QuickPlotResponse {
  const raw = option.textSource
    ? observations.map((item) => wordCount(item.texts[option.textSource!] ?? ""))
    : observations
        .map((item) => item.metadata[option.name])
        .filter((value) => value !== null && value !== "");
  const values = option.numeric ? raw.map(Number).filter(Number.isFinite) : raw.map(String);
  const common = { name: option.label, hovertemplate: "%{x}<extra></extra>" };
  const data =
    kind === "Count"
      ? [
          {
            type: "histogram",
            x: values,
            histfunc: "count",
            marker: { color: "#6466df" },
            ...common,
          },
        ]
      : kind === "Box"
        ? [
            {
              type: "box",
              x: values,
              boxpoints: "outliers",
              marker: { color: "#6466df" },
              ...common,
            },
          ]
        : kind === "Violin"
          ? [
              {
                type: "violin",
                x: values,
                box: { visible: true },
                meanline: { visible: true },
                line: { color: "#6466df" },
                ...common,
              },
            ]
          : [{ type: "histogram", x: values, nbinsx: 24, marker: { color: "#6466df" }, ...common }];
  return {
    figure: {
      data,
      layout: {
        title: { text: `${option.label} distribution`, x: 0.02, xanchor: "left" },
        xaxis: { title: option.label, automargin: true },
        yaxis: {
          title: kind === "Count" || kind === "Histogram" ? "Observations" : "",
          automargin: true,
        },
        showlegend: false,
      },
    },
    tables: {},
    diagnostics: [],
    inputs: [option.name],
    effective_n: values.length,
    temporary: true,
    source_data_hash: "prepared-static-rows",
  };
}

export function WorkingDataQuickPlot({
  source,
  observations,
  review,
  textField,
  workingColumns,
  projectRevision,
  onSaved,
}: {
  source: DataSource;
  observations: Observation[];
  review: DatasetReview | null | undefined;
  textField: string;
  /** Every working column the project has; word-count options are offered only when present. */
  workingColumns: string[];
  projectRevision: number;
  onSaved: (figureId: string) => Promise<void> | void;
}) {
  const options = useMemo<ColumnOption[]>(() => {
    const numericNames = new Set(
      (review?.numeric_summary ?? []).map((item) => String(item.variable)),
    );
    const reviewed = new Map((review?.columns ?? []).map((item) => [item.name, item]));
    const metadataNames = [...new Set(observations.flatMap((item) => Object.keys(item.metadata)))];
    const textNames = [
      ...new Set(
        [textField, ...observations.flatMap((item) => Object.keys(item.texts))].filter(Boolean),
      ),
    ];
    const available = new Set(workingColumns);
    const wordCounts = textNames
      .filter((sourceName) => available.has(`${sourceName}__word_count`))
      .map((sourceName) => ({
        name: `${sourceName}__word_count`,
        label: `${labelFor(sourceName)} · word count`,
        numeric: true,
        textSource: sourceName,
      }));
    const metadata = metadataNames
      .filter((name) => !wordCounts.some((item) => item.name === name))
      .map((name) => {
        const sample = observations
          .map((item) => item.metadata[name])
          .find((value) => value !== null && value !== "");
        const dtype = reviewed.get(name)?.dtype ?? "";
        const numeric =
          numericNames.has(name) ||
          typeof sample === "number" ||
          /(?:int|float|double|decimal|number)/i.test(dtype);
        return { name, label: labelFor(name), numeric };
      });
    return [
      ...wordCounts,
      ...metadata.sort(
        (left, right) =>
          Number(right.numeric) - Number(left.numeric) || left.label.localeCompare(right.label),
      ),
    ];
  }, [observations, review, textField, workingColumns]);
  const [column, setColumn] = useState("");
  const [kind, setKind] = useState<SimpleKind>("Histogram");
  const [plot, setPlot] = useState<QuickPlotResponse>();
  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [savedFigureId, setSavedFigureId] = useState("");
  const request = useRef(0);
  const selected = options.find((item) => item.name === column) ?? options[0];

  useEffect(() => {
    if (options.length && !options.some((item) => item.name === column)) setColumn(options[0].name);
  }, [column, options]);

  useEffect(() => {
    const wordCount = `${textField}__word_count`;
    if (
      textField &&
      (!column || column.endsWith("__word_count")) &&
      workingColumns.includes(wordCount)
    )
      setColumn(wordCount);
  }, [textField]);

  useEffect(() => {
    if (!selected) return;
    const current = ++request.current;
    const effectiveKind: SimpleKind = selected.numeric
      ? kind === "Count"
        ? "Histogram"
        : kind
      : "Count";
    if (effectiveKind !== kind) {
      setKind(effectiveKind);
      return;
    }
    setBusy(true);
    setError("");
    void source
      .quickPlot({ kind: effectiveKind as QuickPlotSpec["kind"], x: selected.name })
      .then((response) => {
        if (current === request.current)
          setPlot(response ?? clientPlot(effectiveKind, selected, observations));
      })
      .catch((reason) => {
        if (current !== request.current) return;
        if (source.mode === "static") setPlot(clientPlot(effectiveKind, selected, observations));
        else setError(reason instanceof Error ? reason.message : String(reason));
      })
      .finally(() => {
        if (current === request.current) setBusy(false);
      });
  }, [kind, observations, selected, source]);

  useEffect(() => {
    setSavedFigureId("");
  }, [kind, selected?.name]);

  async function addToFigureStudio() {
    if (!selected || source.mode !== "local") return;
    if (savedFigureId) {
      await onSaved(savedFigureId);
      return;
    }
    setSaving(true);
    setError("");
    try {
      const result = await source.saveQuickPlot({
        kind: kind as QuickPlotSpec["kind"],
        x: selected.name,
        name: `${selected.label} · ${kind.toLowerCase()}`,
        expected_revision: projectRevision,
      });
      if (!result?.analysis_id)
        throw new Error("The plot was saved without a reusable figure identifier.");
      const figureId = `figure:${result.analysis_id}:exploration`;
      setSavedFigureId(figureId);
      await onSaved(figureId);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setSaving(false);
    }
  }

  if (!selected)
    return (
      <section className="pane working-quick-plot" aria-label="Quick distribution plot">
        <div className="pane-head">
          <h3>Quick distribution</h3>
        </div>
        <p className="muted">No plottable working columns are available.</p>
      </section>
    );
  return (
    <section className="pane working-quick-plot" aria-labelledby="working-quick-plot-title">
      <div className="pane-head">
        <div>
          <h3 id="working-quick-plot-title">Quick distribution</h3>
          <p>Temporary descriptive view · not saved</p>
        </div>
        {plot && <span className="chip">N {plot.effective_n}</span>}
      </div>
      <div className="working-quick-controls">
        <label>
          Column
          <select
            aria-label="Quick plot column"
            value={selected.name}
            onChange={(event) => {
              const next = options.find((item) => item.name === event.target.value);
              setColumn(event.target.value);
              setKind(next?.numeric ? "Histogram" : "Count");
            }}
          >
            {options.map((item) => (
              <option key={item.name} value={item.name}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          View
          <select
            aria-label="Quick plot type"
            value={kind}
            onChange={(event) => setKind(event.target.value as SimpleKind)}
          >
            {selected.numeric ? (
              ["Histogram", "Box", "Violin"].map((item) => <option key={item}>{item}</option>)
            ) : (
              <option>Count</option>
            )}
          </select>
        </label>
      </div>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && !plot ? (
        <div className="quick-plot-loading" role="status">
          Preparing distribution…
        </div>
      ) : (
        plot && (
          <Plot
            data={plot.figure.data as never}
            layout={
              {
                ...plot.figure.layout,
                autosize: true,
                height: 390,
                margin: { l: 58, r: 18, t: 62, b: 58 },
              } as never
            }
            config={{ responsive: true, displaylogo: false } as never}
            useResizeHandler
            className="working-quick-plot-canvas"
          />
        )
      )}
      <div className="working-quick-plot-footer">
        <p className="working-quick-note">
          {source.mode === "local"
            ? "Computed from all rows."
            : "Computed from the prepared demonstration rows in this browser."}
        </p>
        <button
          className="button primary"
          disabled={source.mode !== "local" || busy || saving || !plot}
          title={source.mode === "static" ? "Saving figures requires the local app." : undefined}
          onClick={() => void addToFigureStudio()}
        >
          {saving ? "Adding…" : savedFigureId ? "Open in Figure Studio" : "Add to Figure Studio"}
        </button>
      </div>
    </section>
  );
}
