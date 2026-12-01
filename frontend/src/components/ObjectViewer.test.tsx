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
  it("leads with what the two models agree on and keeps technical detail collapsed", () => {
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
        story: {
          verdict: "ready",
          band: "broadly alike",
          agreement: 0.82,
          headline: "The two models organise these texts in much the same way.",
          detail: "Responses that are close under one model tend to be close under the other.",
          facts: [{ label: "Overall agreement", value: ".82", note: null }],
          names: ["Model A", "Model B"],
          representation_ids: ["representation:1", "representation:2"],
          differences: [
            {
              id: "P1",
              text: "A response",
              shared: 2,
              k: 5,
              first: ["A response"],
              second: ["Another response"],
            },
          ],
          methods_text: "Both models were compared.",
        },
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
      screen.getByRole("heading", {
        name: "The two models organise these texts in much the same way.",
      }),
    ).toBeInTheDocument();
    expect(screen.getByText("Broadly alike")).toHaveClass("on");
    // A neighbour with the same wording is named as such rather than repeated.
    expect(screen.getByText("Another response with identical wording")).toBeInTheDocument();
    expect(screen.getByText("No independent-pair p-values are reported.")).not.toBeVisible();
    fireEvent.click(screen.getByText(/Full record: both maps aligned/));
    expect(screen.getByText("No independent-pair p-values are reported.")).toBeVisible();
  });
});

describe("ModelingResultViewer", () => {
  const story = {
    outcome: "score",
    task: "regression",
    verdict: "supported",
    headline: "Text predicted score better than chance.",
    detail: "R² was 0.42 in cross-validation (permutation test, p = 0.010).",
    facts: [{ label: "Text · R²", value: "0.42", note: null }],
    reference: null,
    candidate: "Text",
    metric: "r2",
    metric_label: "R²",
    permutation: {
      metric: "r2",
      metric_label: "R²",
      observed: 0.42,
      null: [-0.1, 0.0, 0.05],
      as_good: 0,
      runs: 3,
      p: 0.01,
      p_adjusted: 0.01,
      lower_is_better: false,
      text: "A shuffled outcome scored as well as the real one in 0 of 3 runs.",
    },
    paired: null,
    validation: {
      kind: "cv",
      n_total: 24,
      n_development: 24,
      n_test: 0,
      folds: 4,
      repeats: 1,
      inner_folds: 0,
      group: null,
      layout: [{ fold: 1, n_train: 18, n_test: 6 }],
      text: "The 24 participants were split into 4 parts.",
    },
    fold_scores: {
      metric: "r2",
      metric_label: "R²",
      lower_is_better: false,
      models: { Text: [0.4, 0.45] },
      text: "Each dot is one test fold.",
    },
    methods_text: "We used ridge regression to predict score from text embeddings.",
  };
  const table = (records: Array<Record<string, string | number>>) => ({
    rows: records.length,
    columns: Object.keys(records[0] ?? {}),
    truncated: false,
    records,
  });
  const outcomeDetail = (id: string, name: string) =>
    ({
      object: {
        id,
        kind: "model_result",
        name,
        description: "",
        status: "saved",
        parent_id: null,
        parent_ids: [],
        search_text: "",
        revision: 8,
      },
      analysis_type: "prediction",
      summary: { results: { n_observations: 24 } },
      settings: { task: "regression" },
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
        figure: null,
        figures: { observed_vs_predicted: { data: [], layout: {} } },
        tables: {
          metrics: table([{ model: "Text", r2: 0.42 }]),
          predictions: table([{ row_id: "P01", observed: 2, prediction: 2.1 }]),
          fold_metrics: table([{ fold: 0, r2: 0.4 }]),
        },
        story,
      },
    }) as unknown as ObjectDetailResponse;

  it("reads top to bottom: answer with folded methods, evidence, how it was tested, record", () => {
    const { container } = render(
      <ObjectViewer
        detail={outcomeDetail("prediction:1", "Experiment · score")}
        onOpenObject={vi.fn()}
      />,
    );
    const page = container.querySelector(".model-story") as HTMLElement;
    const text = page.textContent ?? "";
    const order = [
      "Text predicted score better than chance.",
      "Methods paragraph",
      "Could this score happen by chance?",
      "How it was tested",
      "Full record",
    ].map((phrase) => text.indexOf(phrase));
    expect(order.every((position) => position >= 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    expect(screen.getByText(/0 of 3 runs/)).toBeInTheDocument();
    expect(screen.getByText(/We used ridge regression/)).toBeInTheDocument();
    expect(container.querySelector("details.model-record")).not.toHaveAttribute("open");
    expect(container.querySelector("details.model-methods")).not.toHaveAttribute("open");
  });

  it("switches between an experiment's outcomes in place", async () => {
    const onOpen = vi.fn();
    const onContext = vi.fn();
    const loadObject = vi.fn((id: string) => Promise.resolve(outcomeDetail(id, `Two · ${id}`)));
    const detail = {
      ...outcomeDetail("experiment:1", "Two target experiment"),
      analysis_type: "prediction_experiment",
      view: {
        ...outcomeDetail("experiment:1", "").view,
        view_type: "prediction_experiment",
        story: {
          headline: "2 of 2 outcomes were predicted reliably.",
          outcomes: [
            { outcome: "score_a", child_id: "prediction:a", verdict: "supported", headline: "" },
            { outcome: "score_b", child_id: "prediction:b", verdict: "supported", headline: "" },
          ],
        },
      },
    } as unknown as ObjectDetailResponse;
    render(
      <ObjectViewer
        detail={detail}
        source={{ loadObject } as unknown as DataSource}
        onOpenObject={onOpen}
        onSelectContext={onContext}
      />,
    );
    expect(screen.getByText("2 of 2 outcomes were predicted reliably.")).toBeInTheDocument();
    await waitFor(() => expect(loadObject).toHaveBeenCalledWith("prediction:a"));
    fireEvent.click(screen.getByRole("tab", { name: /score_b/ }));
    expect(onContext).toHaveBeenCalledWith("prediction:b");
    await waitFor(() => expect(loadObject).toHaveBeenCalledWith("prediction:b"));
    expect(onOpen).not.toHaveBeenCalled();
  });
});

describe("StructureResultViewer", () => {
  it("shows topics as cards and saves a researcher's name without changing memberships", async () => {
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
        story: {
          n: 3,
          noise: 0,
          k: 2,
          fitted_size: 2,
          verdict: "untested",
          headline: "The 3 responses fall into two topics. Stability has not been checked yet.",
          detail: "",
          facts: [],
          topics: [
            {
              topic_id: 0,
              count: 2,
              share: 2 / 3,
              terms: ["alpha", "beta"],
              quotes: ["alpha narrative"],
              separation: null,
              separation_label: null,
              stability: null,
            },
            {
              topic_id: 1,
              count: 1,
              share: 1 / 3,
              terms: ["gamma"],
              quotes: [],
              separation: null,
              separation_label: null,
              stability: null,
            },
          ],
          stability: null,
          search: null,
          methods_text: "",
        },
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
    expect(screen.getByText(/two topics/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^Topic 0/ })).toBeInTheDocument();
    expect(screen.getAllByText("alpha narrative").length).toBeGreaterThan(0);
    fireEvent.click(screen.getAllByRole("button", { name: "Name this topic" })[0]);
    fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Reflective accounts" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() =>
      expect(annotateTopic).toHaveBeenCalledWith("structure:1", 0, "Reflective accounts", "", 9),
    );
    expect(onChanged).toHaveBeenCalled();
  });
});
