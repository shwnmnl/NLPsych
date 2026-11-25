import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DataSource } from "../services/dataSource";
import type { ObjectDetailResponse, ProjectResponse } from "../types/contracts";
import { ObjectViewer, ScientificTable } from "./ObjectViewer";

vi.mock("react-plotly.js/factory", () => ({
  default: () =>
    function MockPlot() {
      return null;
    },
}));

describe("ScientificTable", () => {
  it("says how much of a long table is shown and hides a plain 0..n index", () => {
    const records = Array.from({ length: 25 }, (_, row) => ({
      index: row,
      ...Object.fromEntries(
        Array.from({ length: 14 }, (_unused, column) => [`column_${column}`, row * 100 + column]),
      ),
    }));
    render(
      <ScientificTable
        name="results"
        table={{ rows: 60, columns: Object.keys(records[0]), records, truncated: true }}
      />,
    );
    expect(
      screen.getByText(
        /Showing 20 of 60 rows and 12 of 14 columns\. The project file has the full table\./,
      ),
    ).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Index" })).not.toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Column 0" })).toBeInTheDocument();
    expect(within(screen.getByRole("table")).getAllByRole("row")).toHaveLength(21);
    expect(within(screen.getByRole("table")).getAllByRole("columnheader")).toHaveLength(12);
  });
});

describe("RepresentationComparisonViewer", () => {
  it("leads with result-specific interpretation and keeps technical diagnostics collapsed", () => {
    const table = (records: Array<Record<string, string | number>>) => ({
      rows: records.length,
      columns: Object.keys(records[0] ?? {}),
      truncated: false,
      records,
    });
    const detail = {
      object: {
        id: "comparison:1",
        kind: "representation",
        name: "Model sensitivity comparison",
        description: "",
        status: "saved",
        parent_id: null,
        parent_ids: [],
        search_text: "",
        revision: 4,
      },
      analysis_type: "representation_comparison",
      summary: {},
      settings: {},
      provenance: {},
      dependencies: [],
      runtime_limitation: null,
      view: {
        view_type: "representation_comparison",
        purpose: "Aligned comparison",
        notices: [],
        metrics: [
          { label: "Global geometry", value: 0.82, note: "Strong · Spearman RSA" },
          { label: "Shared neighbors", value: 0.64, note: "Moderate · k=5" },
        ],
        sections: [
          {
            title: "Preliminary interpretation",
            description: "Rule-based descriptive guidance.",
            items: [
              "Global geometry showed strong agreement.",
              "The models retained 64% of nearest neighbors.",
              "Broad and local structure converge.",
            ],
          },
          {
            title: "Coverage and comparability",
            description: "",
            items: ["40 exact shared documents."],
          },
          { title: "About the aligned 2D view", description: "", items: ["Display aid only."] },
          {
            title: "Technical limits",
            description: "",
            items: ["No independent-pair p-values are reported."],
          },
        ],
        figure: { data: [], layout: {} },
        figures: {},
        tables: { comparisons: table([{ similarity_spearman_rsa: 0.82, neighbor_overlap: 0.64 }]) },
        related: [
          {
            id: "representation:1",
            kind: "representation",
            name: "Model A",
            description: "Saved representation",
            status: "saved",
            parent_id: null,
            parent_ids: [],
            search_text: "",
            revision: 2,
            analysis_type: "representation",
          },
        ],
      },
    } as unknown as ObjectDetailResponse;
    render(<ObjectViewer detail={detail} onOpenObject={vi.fn()} />);
    expect(
      screen.getByRole("heading", { name: "What this comparison suggests" }),
    ).toBeInTheDocument();
    expect(screen.getByText("Global geometry showed strong agreement.")).toBeInTheDocument();
    expect(screen.getByText("No independent-pair p-values are reported.")).not.toBeVisible();
    fireEvent.click(screen.getByText("All metrics and checks"));
    expect(screen.getByText("No independent-pair p-values are reported.")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Complete comparison metrics" }),
    ).toBeInTheDocument();
  });
});

describe("ModelingResultViewer", () => {
  it("organizes authentic saved figures and tables into purpose views", () => {
    const table = (records: Array<Record<string, string | number>>) => ({
      rows: records.length,
      columns: Object.keys(records[0] ?? {}),
      truncated: false,
      records,
    });
    const detail = {
      object: {
        id: "prediction:1",
        kind: "model_result",
        name: "Experiment · score",
        description: "",
        status: "saved",
        parent_id: null,
        parent_ids: [],
        search_text: "",
        revision: 8,
      },
      analysis_type: "prediction",
      summary: { results: { n_observations: 24 } },
      settings: { task: "regression", validation_scheme: "kfold" },
      provenance: {},
      dependencies: [],
      runtime_limitation: null,
      view: {
        view_type: "prediction",
        purpose: "Outcome-specific prediction",
        metrics: [],
        notices: [],
        related: [],
        sections: [{ title: "Validation scope", description: "", items: ["No final test"] }],
        figure: { data: [], layout: {} },
        figures: {
          observed_vs_predicted: { data: [], layout: {} },
          permutation_null: { data: [], layout: {} },
        },
        tables: {
          metrics: table([{ model: "Primary", r2: 0.42, mae: 1.2 }]),
          predictions: table([{ row_id: "P01", observed: 2, prediction: 2.1 }]),
          fold_metrics: table([{ fold: 0, r2: 0.4 }]),
          inference: table([{ p_value: 0.05, p_adjusted_family: 0.1 }]),
          permutation_scores: table([{ permutation: 0, score: -0.1 }]),
        },
      },
    } as unknown as ObjectDetailResponse;
    render(<ObjectViewer detail={detail} onOpenObject={vi.fn()} />);
    expect(
      screen.getByRole("heading", { name: "Held-out predictive performance" }),
    ).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Fold metrics" })).not.toBeInTheDocument();
    expect(screen.getByLabelText("Figure")).toHaveValue("observed_vs_predicted");
    fireEvent.click(screen.getByRole("button", { name: "Validation" }));
    expect(screen.getByRole("heading", { name: "Fold metrics" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Predictions" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Statistical evidence" }));
    expect(screen.getByRole("heading", { name: "Saved evidence" })).toBeInTheDocument();
    expect(screen.getByLabelText("Figure")).toHaveValue("permutation_null");
    expect(screen.getByRole("heading", { name: "Statistical tests" })).toBeInTheDocument();
  });

  it("updates contextual inspection from an experiment outcome without opening a new result", () => {
    const onOpen = vi.fn();
    const onContext = vi.fn();
    const detail = {
      object: {
        id: "experiment:1",
        kind: "prediction_experiment",
        name: "Two target experiment",
        description: "",
        status: "saved",
        parent_id: null,
        parent_ids: [],
        search_text: "",
        revision: 2,
      },
      analysis_type: "prediction_experiment",
      summary: { results: { validation_scope: "all-data cross-validation" } },
      settings: { evaluation_mode: "all_data_cv", estimator: "linear", estimated_fits: 12 },
      provenance: {},
      dependencies: [],
      runtime_limitation: null,
      view: {
        view_type: "prediction_experiment",
        purpose: "Experiment",
        metrics: [],
        notices: [],
        sections: [],
        figure: null,
        figures: { score_a: { data: [], layout: {} }, score_b: { data: [], layout: {} } },
        tables: {
          outcomes: {
            rows: 2,
            columns: ["outcome", "model", "n", "r2"],
            truncated: false,
            records: [
              { outcome: "score_a", model: "Primary", n: 20, r2: 0.2 },
              { outcome: "score_b", model: "Primary", n: 19, r2: 0.3 },
            ],
          },
        },
        related: [
          {
            id: "prediction:a",
            kind: "model_result",
            name: "Two target experiment · score_a",
            description: "",
            status: "saved",
            parent_id: "experiment:1",
            parent_ids: ["experiment:1"],
            search_text: "",
            revision: 2,
            analysis_type: "prediction",
          },
          {
            id: "prediction:b",
            kind: "model_result",
            name: "Two target experiment · score_b",
            description: "",
            status: "saved",
            parent_id: "experiment:1",
            parent_ids: ["experiment:1"],
            search_text: "",
            revision: 2,
            analysis_type: "prediction",
          },
        ],
      },
    } as unknown as ObjectDetailResponse;
    render(<ObjectViewer detail={detail} onOpenObject={onOpen} onSelectContext={onContext} />);
    fireEvent.click(screen.getByRole("option", { name: /score_b/ }));
    expect(onContext).toHaveBeenCalledWith("prediction:b");
    expect(onOpen).not.toHaveBeenCalled();
  });
});

describe("StructureResultViewer", () => {
  it("keeps raw memberships visible and saves interpretation separately", async () => {
    const annotateTopic = vi.fn().mockResolvedValue(null);
    const onChanged = vi.fn().mockResolvedValue(undefined);
    const table = (records: Array<Record<string, string | number | boolean>>) => ({
      rows: records.length,
      columns: Object.keys(records[0] ?? {}),
      truncated: false,
      records,
    });
    const detail = {
      object: {
        id: "structure:1",
        kind: "structure",
        name: "Saved topics",
        description: "",
        status: "saved",
        parent_id: "representation:1",
        parent_ids: ["representation:1"],
        search_text: "",
        revision: 3,
      },
      analysis_type: "structure",
      summary: {},
      settings: { cluster_reduce_method: "pca", cluster_reduce_n_components: 3 },
      provenance: {},
      dependencies: [],
      runtime_limitation: null,
      view: {
        view_type: "structure",
        purpose: "Exploratory topic discovery",
        metrics: [{ label: "Topics", value: 2, note: null }],
        notices: [],
        related: [],
        sections: [],
        figure: { data: [{ name: "Topic 0", x: [0], y: [1], marker: {} }], layout: {} },
        figures: {},
        tables: {
          topics: table([
            { topic_id: 0, count: 2, top_terms: "alpha, beta" },
            { topic_id: 1, count: 1, top_terms: "gamma" },
          ]),
          assignments: table([
            {
              document_id: "doc-a",
              index: "P1",
              source_column: "response",
              text: "alpha narrative",
              topic_id: 0,
              topic_probability: 0.9,
            },
          ]),
        },
      },
    } as unknown as ObjectDetailResponse;
    const project = { revision: 9 } as ProjectResponse;
    render(
      <ObjectViewer
        detail={detail}
        source={{ annotateTopic } as unknown as DataSource}
        project={project}
        onChanged={onChanged}
        onOpenObject={vi.fn()}
      />,
    );
    expect(screen.getByText("Raw ID 0 · 2 documents")).toBeInTheDocument();
    expect(screen.getByText("alpha narrative")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Researcher topic name"), {
      target: { value: "Reflective accounts" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save annotation" }));
    await waitFor(() =>
      expect(annotateTopic).toHaveBeenCalledWith("structure:1", 0, "Reflective accounts", "", 9),
    );
    expect(onChanged).toHaveBeenCalled();
  });
});
