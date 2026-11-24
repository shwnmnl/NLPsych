import { useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { AnalysisRunResponse, StructureRunSpec } from "../types/contracts";

const Plot = createPlotlyComponent(Plotly);

interface SummaryRow {
  min_cluster_size: number;
  topics_min: number;
  topics_max: number;
  unassigned_fraction: number;
  coherence_npmi: number;
  seed_agreement: number;
  pareto_candidate: boolean;
}

const percent = (value: number) => `${Math.round(value * 100)}%`;
const decimal = (value: number) => (Number.isFinite(value) ? value.toFixed(2) : "–");

/**
 * Guided choice of the smallest topic size (nlpsych.structure.search).
 *
 * Fits a handful of sizes under three seeds and shows the trade-offs; the researcher picks a
 * shortlisted size, which only fills the discovery form. Fitting stays a separate step.
 */
export function TopicSolutionSearch({
  source,
  spec,
  disabled,
  onUse,
  onChanged,
}: {
  source: DataSource;
  spec: StructureRunSpec;
  disabled: boolean;
  onUse: (size: number) => void;
  onChanged: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<AnalysisRunResponse | null>(null);
  const rows = (result?.tables.summary?.records ?? []) as unknown as SummaryRow[];
  const figure = result?.figures.search_overview;

  async function search() {
    setBusy(true);
    setError("");
    try {
      const response = await source.searchStructure({
        ...spec,
        hdbscan_min_cluster_size: null,
        name: `Topic solution search · ${spec.name.replace(/^Topics · /, "")}`,
      });
      if (response) {
        setResult(response);
        await onChanged();
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card structure-section topic-search">
      <p className="overline">Optional · choose the smallest topic size</p>
      <h3>Compare candidate solutions</h3>
      <p className="model-context-note">
        Fits six smallest-topic sizes with three random seeds each and compares them. No single
        number identifies the right solution: look for sizes with high agreement across seeds, few
        unassigned responses and coherent topics, then fit one and read its topics.
      </p>
      <button
        type="button"
        className="button"
        disabled={disabled || busy}
        onClick={() => void search()}
      >
        {busy ? "Comparing solutions…" : "Compare candidate sizes"}
      </button>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {figure && (
        <Plot
          data={figure.data as never}
          layout={{ ...(figure.layout as object), autosize: true } as never}
          config={{ responsive: true, displaylogo: false } as never}
          useResizeHandler
          className="topic-search-plot"
        />
      )}
      {rows.length > 0 && (
        <table className="topic-search-table">
          <thead>
            <tr>
              <th>Smallest topic</th>
              <th>Topics</th>
              <th>Unassigned</th>
              <th>Coherence</th>
              <th>Seed agreement</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.min_cluster_size} className={row.pareto_candidate ? "shortlisted" : ""}>
                <td>{row.min_cluster_size}</td>
                <td>
                  {row.topics_min === row.topics_max
                    ? row.topics_min
                    : `${row.topics_min}–${row.topics_max}`}
                </td>
                <td>{percent(row.unassigned_fraction)}</td>
                <td>{decimal(row.coherence_npmi)}</td>
                <td>{decimal(row.seed_agreement)}</td>
                <td>
                  <button
                    type="button"
                    className="text-button"
                    onClick={() => onUse(row.min_cluster_size)}
                  >
                    {row.pareto_candidate ? "Use · shortlisted" : "Use"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {rows.length > 0 && (
        <p className="model-context-note">
          Shortlisted sizes are not clearly beaten by another size on any criterion. Seed agreement
          (adjusted Rand index) near 1 means the same solution appears regardless of the random
          start; a range of topic counts means the solution depends on the seed.
        </p>
      )}
    </section>
  );
}
