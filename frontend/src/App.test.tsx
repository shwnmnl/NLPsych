import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ModelingWorkspace } from "./components/ModelingWorkspace";
import { LanguageWorkspace } from "./components/LanguageWorkspace";
import { DraftProvider } from "./workspace/DraftStore";
import { SavedFigureEditor } from "./components/SavedFigureEditor";
import { ReportWorkspace } from "./components/ReportWorkspace";
import { StackWorkspace } from "./components/StackWorkspace";
import { StaticFixtureDataSource, type DataSource } from "./services/dataSource";
import type {
  DatasetReview,
  FigureSpec,
  LanguagePreviewResponse,
  ObservationQuery,
  WorkspaceBundle,
} from "./types/contracts";
import fixture from "./fixtures/static-demo.json";

vi.mock("react-plotly.js/factory", () => ({
  default: () =>
    function MockPlot() {
      return <div data-testid="plotly-map">Rendered Plotly map</div>;
    },
}));
afterEach(() => {
  cleanup();
  localStorage.clear();
  sessionStorage.clear();
  delete document.documentElement.dataset.theme;
  document.documentElement.style.colorScheme = "";
});

function useSystemTheme(dark: boolean) {
  const listeners = new Set<(event: MediaQueryListEvent) => void>();
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: query === "(prefers-color-scheme: dark)" ? dark : false,
      media: query,
      onchange: null,
      addEventListener: (_name: string, listener: (event: MediaQueryListEvent) => void) =>
        listeners.add(listener),
      removeEventListener: (_name: string, listener: (event: MediaQueryListEvent) => void) =>
        listeners.delete(listener),
      addListener: vi.fn(),
      removeListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
}

function fixtureSource(mode: "local" | "static" = "local"): DataSource {
  return {
    mode,
    loadWorkspace: async () => structuredClone(fixture) as unknown as WorkspaceBundle,
    loadObservations: async (query: ObservationQuery = {}) => {
      const response = structuredClone((fixture as unknown as WorkspaceBundle).observations);
      const needle = query.search?.trim().toLowerCase();
      const filtered = needle
        ? response.observations.filter((observation) =>
            Object.values(observation).some((value) =>
              String(value ?? "")
                .toLowerCase()
                .includes(needle),
            ),
          )
        : response.observations;
      const offset = query.offset ?? 0;
      const limit = query.limit ?? filtered.length;
      return {
        ...response,
        observations: filtered.slice(offset, offset + limit),
        offset,
        limit,
        filtered_total: filtered.length,
      };
    },
    loadObject: async () => null,
    inspectObjectImpact: async () => null,
    setObjectArchived: async () => undefined,
    renameObject: async () => undefined,
    deleteObject: async () => undefined,
    createFromDataset: async () => structuredClone(fixture) as unknown as WorkspaceBundle,
    openArchive: async () => structuredClone(fixture) as unknown as WorkspaceBundle,
    loadExample: async () => structuredClone(fixture) as unknown as WorkspaceBundle,
    exportArchive: async () => null,
    loadDatasetReview: async () => null,
    updateRole: async () => undefined,
    confirmTextLanguage: async () => undefined,
    reviewAudit: async () => undefined,
    decideItemFamily: async () => undefined,
    finishDatasetReview: async () => undefined,
    quickPlot: async () => null,
    saveQuickPlot: async () => null,
    exportData: async () => null,
    applyScale: async () => null,
    previewScale: async () => null,
    runReliability: async () => null,
    runFactor: async () => null,
    loadLanguageModels: async () => ({ models: [], network_used: false }),
    downloadLanguageModel: async () => undefined,
    previewLanguage: async () => null,
    runRepresentation: async () => null,
    runProjection: async () => null,
    selectProjection: async () => undefined,
    runRepresentationComparison: async () => null,
    loadLayerFamilies: async () => ({ families: [] }),
    createLayerFamily: async () => null,
    structureRuntime: async () => null,
    runStructure: async () => null,
    buildStructureFigure: async () => null,
    annotateTopic: async () => null,
    materializeTopics: async () => null,
    compareStructures: async () => null,
    runStructureStability: async () => null,
    runModeling: async () => null,
    loadSavedFigure: async () => null,
    previewSavedFigure: async () => null,
    saveFigureRevision: async () => null,
    composeMultipanel: async () => null,
    previewMultipanel: async () => null,
    savedFigureHtml: async () => null,
    createReport: async () => null,
    loadReport: async () => null,
    reviseReport: async () => null,
    previewReport: async () => null,
    exportReport: async () => null,
    previewFigure: async (_id: string, spec: FigureSpec, bundle: WorkspaceBundle) => ({
      ...bundle.figure!,
      spec,
    }),
    reproduction: async () => null,
    htmlExport: async () => null,
  };
}

function reviewFixture(): DatasetReview {
  const project = (fixture as unknown as WorkspaceBundle).project;
  return {
    project_id: project.id,
    revision: project.revision,
    source_data_hash: project.data_hash,
    source_rows: 48,
    source_columns: 2,
    working_columns: 4,
    duplicate_rows: 0,
    source_immutable: true,
    diagnostics: [],
    scale_specs: [],
    numeric_summary: [],
    categorical_summary: [],
    item_families: [],
    review_status: "open",
    review_completed_at: "",
    text_descriptives: [],
    columns: [
      {
        name: "reflection",
        dtype: "object",
        role: "text",
        detected_role: "text",
        role_status: "detected",
        non_missing: 48,
        missing: 0,
        unique: 48,
        word_count_mean: 14,
        language: "English",
        language_confirmed: true,
        suggested_language: "English",
      },
    ],
  };
}

function bundleWithoutProjection(): WorkspaceBundle {
  const prepared = structuredClone(fixture) as unknown as WorkspaceBundle;
  prepared.figure = null;
  prepared.observations.projection_id = null;
  prepared.project.synthetic = false;
  prepared.project.objects = prepared.project.objects.filter(
    (item) => !["representation", "projection"].includes(item.kind),
  );
  return prepared;
}

function readyPreview(projectRevision = 1): LanguagePreviewResponse {
  return {
    project_id: "project:test",
    project_revision: projectRevision,
    model: {},
    inputs: ["reflection"],
    documents: 48,
    excluded_text_cells: 0,
    maximum_length: 256,
    content_limit: 254,
    exceeding_fraction: 0,
    length_variability: {
      minimum: 10,
      median: 14,
      p90: 20,
      maximum: 30,
      coefficient_of_variation: 0.3,
      high_variability: false,
    },
    long_context_suggestion: null,
    token_table: { rows: 48, columns: [], truncated: false, records: [] },
    cached_representation_id: null,
    network_used: false,
    provisional_status: "ready",
    provisional_message: "Computed locally from eligible text.",
    provisional_strategy: "truncate",
    provisional_figure: {
      data: [{ x: [0], y: [0], customdata: [['row:str:"P211"', "reflection", "P211"]] }],
      layout: { title: { text: "Preliminary map" } },
    },
  };
}

describe("object workspace", () => {
  it("opens the only available area block without showing an unnecessary chooser", () => {
    const onAdd = vi.fn();
    render(
      <StackWorkspace
        area="structure"
        areaLabel="Structure"
        panels={[]}
        activePanelId={null}
        objects={[]}
        staticMode={false}
        renderLocation={() => null}
        onAdd={onAdd}
        onActivate={() => undefined}
        onCollapse={() => undefined}
        onEnlarge={() => undefined}
        onRename={() => undefined}
        onMove={() => undefined}
        onMoveTo={() => undefined}
        onRemove={() => undefined}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Add Topic discovery" }));
    expect(onAdd).toHaveBeenCalledWith({ kind: "activity", activityId: "structure" });
    expect(screen.queryByLabelText("Find an available view or activity")).not.toBeInTheDocument();
  });

  it("toggles the research sidebar for focused work", async () => {
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    const hide = screen.getByRole("button", { name: "Hide research sidebar" });
    fireEvent.click(hide);
    expect(screen.getByRole("button", { name: "Show research sidebar" })).toBeInTheDocument();
    expect(document.querySelector(".page-grid")).toHaveClass("browser-closed");
    fireEvent.click(screen.getByRole("button", { name: "Show research sidebar" }));
    expect(document.querySelector(".page-grid")).not.toHaveClass("browser-closed");
  });

  it("opens the same searchable documentation inside the prepared demo without leaving the project", async () => {
    render(<App dataSource={new StaticFixtureDataSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Open documentation" }));
    const dialog = screen.getByRole("dialog", { name: "NLPsych documentation" });
    expect(within(dialog).getByRole("heading", { name: "Documentation" })).toBeInTheDocument();
    fireEvent.change(within(dialog).getByRole("searchbox", { name: "Find guidance" }), {
      target: { value: "layerwise" },
    });
    fireEvent.click(await within(dialog).findByRole("button", { name: "Predict outcomes" }));
    expect(
      within(dialog).getByRole("heading", {
        name: "Declare the generalization question before fitting",
      }),
    ).toBeInTheDocument();
    expect(within(dialog).getByText("Guided example")).toBeInTheDocument();
    expect(within(dialog).queryByText(/By the end/i)).not.toBeInTheDocument();
    expect(within(dialog).getByText("References and further reading")).toBeInTheDocument();
    expect(
      within(dialog).getByText("Where learning is allowed during predictive evaluation"),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText(
        "Performance, null evidence, and uncertainty answer different questions",
      ),
    ).toBeInTheDocument();
    expect(within(dialog).getByRole("link", { name: /Ojala & Garriga/ })).toHaveAttribute(
      "href",
      "https://www.jmlr.org/papers/v11/ojala10a.html",
    );
    fireEvent.change(within(dialog).getByRole("searchbox", { name: "Find guidance" }), {
      target: { value: "semantic similarity" },
    });
    fireEvent.click(await within(dialog).findByRole("button", { name: "How text analysis works" }));
    expect(
      within(dialog).getByText("From language to a model-dependent geometry"),
    ).toBeInTheDocument();
    expect(
      within(dialog).getByText(/Cosine similarity compares vector direction/),
    ).toBeInTheDocument();
    fireEvent.click(within(dialog).getByRole("button", { name: "Close documentation" }));
    expect(screen.queryByRole("dialog", { name: "NLPsych documentation" })).not.toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Explore prepared narratives" }),
    ).toBeInTheDocument();
  });

  it("opens the genuine prepared topic solution as an entirely read-only static workspace", async () => {
    render(<App dataSource={new StaticFixtureDataSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: /Structure Topic solutions/ }));
    await screen.findByRole("heading", { name: "Topic discovery & structure" });
    await screen.findByRole("heading", { name: "Prepared synthetic topic solution" });
    expect(screen.getByText("Reflective meaning-making")).toBeInTheDocument();
    expect(screen.getByText("Evidence-oriented grounding")).toBeInTheDocument();
    expect(screen.getByText("Vigilance under uncertainty")).toBeInTheDocument();
    expect(screen.getByLabelText("Figure")).toHaveValue("document_map");
    expect(screen.getByRole("option", { name: "Term bars" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "BERTopic document view" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Build and save figure" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save annotation" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Create derived topic variables" }),
    ).not.toBeInTheDocument();
  });

  it("uses one compact representation workflow without creating a semantic map", async () => {
    const source = fixtureSource();
    const project = structuredClone((fixture as unknown as WorkspaceBundle).project);
    source.loadDatasetReview = async () => reviewFixture();
    source.loadLanguageModels = async () => ({
      network_used: false,
      models: [
        {
          id: "sentence-transformers/all-MiniLM-L6-v2",
          label: "MiniLM · fast English",
          description: "Fast general-purpose English model.",
          group: "English models",
          languages: "English",
          approx_download_mb: 91,
          context_limit: 256,
          embedding_dimension: 384,
          license: "Apache-2.0",
          pooling: "Mean pooling",
          input_prefix: "",
          normalization: "Final L2",
          model_card_url: "https://example.test/model",
          dependency_notes: "Standard runtime",
          available: true,
          deferred_reason: "",
          installed: true,
        },
      ],
    });
    source.previewLanguage = vi.fn(async () => readyPreview(project.revision));
    const runProjection = vi.spyOn(source, "runProjection");
    render(
      <DraftProvider>
        <LanguageWorkspace
          source={source}
          project={project}
          projectInstanceId="identity-test"
          onChanged={async () => undefined}
          onOpenResult={vi.fn()}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "Create a text representation" });
    await screen.findByText("Represented");
    expect(screen.getByLabelText("Length handling")).toHaveValue("automatic");
    expect(screen.queryByRole("heading", { name: /semantic map/i })).not.toBeInTheDocument();
    expect(source.previewLanguage).toHaveBeenCalledWith(
      ["reflection"],
      "sentence-transformers/all-MiniLM-L6-v2",
      false,
    );
    expect(runProjection).not.toHaveBeenCalled();
  });

  it("uses one comparison action and requests focus for the saved comparison", async () => {
    const source = fixtureSource();
    const project = structuredClone((fixture as unknown as WorkspaceBundle).project);
    const baseline = project.objects.find((item) => item.kind === "representation")!;
    baseline.parent_ids = ["variable:reflection"];
    const alternate = {
      ...baseline,
      id: "representation-alternate",
      name: "Alternate saved representation",
    };
    project.objects.push(alternate);
    source.loadDatasetReview = async () => reviewFixture();
    source.loadLanguageModels = async () => ({
      network_used: false,
      models: [
        {
          id: "sentence-transformers/all-MiniLM-L6-v2",
          label: "MiniLM · fast English",
          description: "Fast English model.",
          group: "English models",
          languages: "English",
          approx_download_mb: 91,
          context_limit: 256,
          embedding_dimension: 384,
          license: "Apache-2.0",
          pooling: "Mean pooling",
          input_prefix: "",
          normalization: "Final L2",
          model_card_url: "https://example.test/model",
          dependency_notes: "Standard runtime",
          available: true,
          deferred_reason: "",
          installed: true,
        },
      ],
    });
    source.previewLanguage = vi.fn(async () => readyPreview(project.revision));
    source.runRepresentationComparison = vi.fn(async () => ({
      project: { ...project, revision: project.revision + 1 },
      analysis_id: "comparison-new",
      analysis_type: "representation_comparison",
      results: {},
      diagnostics: [],
      tables: {},
      figures: {},
      created_variables: [],
    }));
    const changed = vi.fn(async (_focusObjectId?: string) => undefined);
    render(
      <DraftProvider>
        <LanguageWorkspace
          source={source}
          project={project}
          projectInstanceId="comparison-test"
          onChanged={changed}
          onOpenResult={vi.fn()}
        />
      </DraftProvider>,
    );
    const baselineSelect = await screen.findByLabelText("Baseline representation");
    const compare = screen.getByRole("button", { name: "Compare representations" });
    expect(
      screen.queryByRole("button", { name: "Compare selected saved representations" }),
    ).not.toBeInTheDocument();
    fireEvent.change(baselineSelect, { target: { value: baseline.id } });
    fireEvent.change(screen.getByLabelText("Compare with"), {
      target: { value: "saved:representation-alternate" },
    });
    expect(screen.getByLabelText("Compare with")).toHaveValue("saved:representation-alternate");
    await waitFor(() => expect(compare).toBeEnabled());
    fireEvent.click(compare);
    await waitFor(() =>
      expect(source.runRepresentationComparison).toHaveBeenCalledWith(
        expect.objectContaining({ representation_ids: [baseline.id, alternate.id] }),
      ),
    );
    expect(changed).toHaveBeenCalledWith("comparison-new");
  });

  it("uses one focus surface and exposes all real activities through the global catalog", async () => {
    const source = fixtureSource();
    const execute = [
      "applyScale",
      "runReliability",
      "runFactor",
      "previewLanguage",
      "runRepresentation",
      "runProjection",
      "runModeling",
      "createReport",
    ] as const;
    const spies = execute.map((method) => vi.spyOn(source, method));
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(
      screen.queryByRole("heading", { name: /Measures, reliability/ }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: /Language representations/ }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("heading", { name: /predictive experiment/ }),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    await screen.findByRole("heading", { name: "New analysis", level: 1 });
    for (const name of ["Data review", "Measures", "Language", "Modeling", "Report"])
      expect(screen.getByRole("heading", { name })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Find an activity"), {
      target: { value: "reliability" },
    });
    expect(screen.getByRole("heading", { name: "Measures" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Modeling" })).not.toBeInTheDocument();
    spies.forEach((spy) => expect(spy).not.toHaveBeenCalled());
  });

  it("treats the launcher as transient and tracks open blocks across research areas", async () => {
    const source = fixtureSource();
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Topic discovery" }));
    await screen.findByRole("heading", { name: "Topic discovery & structure" });
    expect(
      screen.queryByRole("heading", { name: "New analysis", level: 1 }),
    ).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /New analysis/ }).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await waitFor(() =>
      expect(document.querySelector(".stack-workspace")).toHaveTextContent("Measures"),
    );
    expect(screen.queryByRole("button", { name: "← New analysis" })).not.toBeInTheDocument();
    const globalBlocks = document.querySelector(".global-open-blocks");
    expect(globalBlocks).toHaveTextContent("Structure");
    expect(globalBlocks).toHaveTextContent("Measures");
    await waitFor(() => {
      const { instanceId } = JSON.parse(
        sessionStorage.getItem("nlpsych-focus-project-instance-v1")!,
      );
      const saved = JSON.parse(sessionStorage.getItem(`nlpsych-area-stacks:${instanceId}`)!);
      expect(
        Object.values(saved.stacks)
          .flatMap((stack: any) => stack.panels)
          .some((panel: any) => panel.location.kind === "catalog"),
      ).toBe(false);
    });
  });

  it("opens source-centered Figure Studio and Reports workspaces without generic stack controls", async () => {
    const source = fixtureSource();
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    const areas = within(screen.getByRole("navigation", { name: "Research areas" }));
    fireEvent.click(areas.getByRole("button", { name: /Figure Studio/ }));
    await waitFor(() =>
      expect(document.querySelector(".stack-workspace")).toHaveAttribute(
        "aria-label",
        "Figure Studio",
      ),
    );
    expect(screen.queryByRole("button", { name: "Add block" })).not.toBeInTheDocument();
    expect(document.querySelector(".stack-workspace")).not.toHaveTextContent("No open blocks");
    fireEvent.click(areas.getByRole("button", { name: /Reports/ }));
    await waitFor(() =>
      expect(document.querySelector(".stack-workspace")).toHaveAttribute("aria-label", "Reports"),
    );
    expect(screen.queryByRole("button", { name: "Add block" })).not.toBeInTheDocument();
    expect(document.querySelector(".stack-workspace")).not.toHaveTextContent("No open blocks");
  });

  it("restores distinct Measures and Modeling drafts after navigation, theme change, and remount", async () => {
    const source = fixtureSource();
    const scaleSpy = vi.spyOn(source, "applyScale");
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "hash",
      source_rows: 24,
      source_columns: 4,
      working_columns: 4,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      item_families: [
        {
          name: "mood",
          columns: ["item_1", "item_2"],
          status: "suggested",
          confidence: "high",
          evidence: [],
          reverse_items: ["item_2"],
        },
      ],
      columns: [
        {
          name: "item_1",
          dtype: "float64",
          role: "questionnaire_item",
          detected_role: "questionnaire_item",
          role_status: "detected",
          non_missing: 24,
          missing: 0,
          unique: 5,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "item_2",
          dtype: "float64",
          role: "questionnaire_item",
          detected_role: "questionnaire_item",
          role_status: "detected",
          non_missing: 24,
          missing: 0,
          unique: 5,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "score",
          dtype: "float64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 24,
          missing: 0,
          unique: 24,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "age",
          dtype: "float64",
          role: "continuous",
          detected_role: "continuous",
          role_status: "detected",
          non_missing: 24,
          missing: 0,
          unique: 18,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    const mounted = render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: /Measures, reliability/ });
    await waitFor(() => expect(screen.getByLabelText("Output name")).toHaveValue("mood_score"));
    fireEvent.change(screen.getByLabelText("Output name"), {
      target: { value: "restored_mood_score" },
    });
    fireEvent.change(screen.getByLabelText("Maximum missing fraction"), {
      target: { value: "0.4" },
    });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.change(screen.getByLabelText("Find an activity"), { target: { value: "modeling" } });
    fireEvent.click(screen.getByRole("button", { name: "Open Modeling" }));
    await screen.findByRole("heading", { name: "Predictive modeling" });
    fireEvent.click(screen.getByText("Choose outcomes"));
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Choose predictor sources"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    fireEvent.change(screen.getByLabelText("Validation repeats"), { target: { value: "4" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(screen.getByLabelText("Validation repeats")).toHaveValue(4);
    expect(screen.getByText(/Continue draft/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Measures · modified/ }));
    await screen.findByRole("heading", { name: /Measures, reliability/ });
    expect(screen.getByLabelText("Output name")).toHaveValue("restored_mood_score");
    expect(screen.getByLabelText("Maximum missing fraction")).toHaveValue(0.4);
    expect(scaleSpy).not.toHaveBeenCalled();
    mounted.unmount();
    render(<App dataSource={source} />);
    fireEvent.click(await screen.findByRole("button", { name: /Measures · modified/ }));
    await screen.findByRole("heading", { name: /Measures, reliability/ });
    expect(screen.getByLabelText("Output name")).toHaveValue("restored_mood_score");
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }));
    await waitFor(() => expect(screen.getByLabelText("Output name")).toHaveValue("mood_score"));
    expect(screen.queryByRole("button", { name: /Measures · modified/ })).not.toBeInTheDocument();
  });

  it("keeps a large variable inventory searchable in the hierarchical Project Library without losing IDs", async () => {
    const prepared = structuredClone(fixture) as unknown as WorkspaceBundle;
    const baseVariableCount = prepared.project.objects.filter(
      (item) => item.kind === "variable" || item.kind === "derived_variable",
    ).length;
    prepared.project.objects.push(
      ...Array.from({ length: 70 }, (_, index) => ({
        id: `variable:v_${index}`,
        kind: index < 35 ? ("variable" as const) : ("derived_variable" as const),
        name: `Variable ${index}`,
        description: index < 35 ? "Imported numeric column" : "Derived score with lineage",
        status: index < 35 ? ("source" as const) : ("derived" as const),
        parent_id: index < 35 ? null : "dataset:source",
        parent_ids: index < 35 ? [] : ["dataset:source"],
        search_text: `v_${index}`,
        revision: 1,
      })),
    );
    const source = fixtureSource();
    source.loadWorkspace = async () => structuredClone(prepared);
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Search/ }));
    await screen.findByRole("heading", { name: "Project Library", level: 1 });
    expect(screen.getByText(`${prepared.project.objects.length} records`)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Search project"), { target: { value: "Variable 69" } });
    expect(screen.getByRole("button", { name: /^Open Variable 69/ })).toBeInTheDocument();
    expect(baseVariableCount + 70).toBeGreaterThan(70);
  });

  it("shows authoritative dependency impact and keeps archive separate from guarded deletion", async () => {
    const source = fixtureSource();
    const projection = (fixture as unknown as WorkspaceBundle).project.objects.find(
      (item) => item.id === "projection-synthetic-pca-v1",
    )!;
    source.inspectObjectImpact = vi.fn(async () => ({
      object: projection,
      archived: false,
      can_archive: true,
      can_rename: true,
      can_delete: false,
      delete_operation: "delete_result" as const,
      blockers: ["Deletion is blocked while dependent saved objects remain."],
      dependents: [
        {
          id: "report-1",
          name: "Pinned report",
          kind: "report",
          relationship: "report pins this result",
          blocking: true,
        },
      ],
      affected: [
        {
          id: `${projection.id}:figure:projection`,
          name: "Projection figure",
          kind: "figure",
          relationship: "embedded artifact removed with owner",
          blocking: false,
        },
      ],
      integrity_note:
        "Dependencies come from persisted scientific provenance, not the Library hierarchy.",
    }));
    source.setObjectArchived = vi.fn(async () => undefined);
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Search/ }));
    fireEvent.change(await screen.findByLabelText("Search project"), {
      target: { value: projection.name },
    });
    fireEvent.click(screen.getByRole("button", { name: `Manage ${projection.name}` }));
    await screen.findByRole("heading", { name: projection.name });
    expect(screen.getByText("Pinned report")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Delete result permanently" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Archive saved object" }));
    await waitFor(() =>
      expect(source.setObjectArchived).toHaveBeenCalledWith(
        projection.id,
        true,
        (fixture as unknown as WorkspaceBundle).project.revision,
      ),
    );
  });

  it("namespaces drafts by acquisition instance even when the dataset hash is identical", async () => {
    const source = fixtureSource();
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "same-hash",
      source_rows: 16,
      source_columns: 1,
      working_columns: 1,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      item_families: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      columns: [
        {
          name: "GAD_Total",
          dtype: "float64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 16,
          missing: 0,
          unique: 12,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: /Measures, reliability/ });
    fireEvent.change(screen.getByLabelText("Output name"), {
      target: { value: "project_a_private_draft" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Switch project" }));
    await screen.findByRole("heading", { name: "Switch the active project" });
    fireEvent.click(screen.getByRole("button", { name: /Load example project/ }));
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(screen.queryByRole("button", { name: /Measures · modified/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: /Measures, reliability/ });
    expect(screen.getByLabelText("Output name")).toHaveValue("questionnaire_score");
  });

  it("builds and revises a source-pinned report without changing generated facts in the browser", async () => {
    const source = fixtureSource();
    const project = (fixture as unknown as WorkspaceBundle).project;
    const report = {
      report_id: "report-1",
      name: "Alpha report",
      report_revision: 1,
      project_revision: project.revision + 1,
      analysis_ids: ["projection-synthetic-pca-v1"],
      researcher_note: "Researcher context",
      blocks: [
        {
          id: "analysis:projection",
          kind: "analysis" as const,
          source_id: "projection-synthetic-pca-v1",
          figure_name: null,
          placement: "main" as const,
          visible: true,
          title: "Prepared PCA projection",
          caption: "",
        },
        {
          id: "figure:projection",
          kind: "figure" as const,
          source_id: "projection-synthetic-pca-v1",
          figure_name: "projection",
          placement: "main" as const,
          visible: true,
          title: "Projection figure",
          caption: "",
        },
      ],
      html: "<!doctype html><html><body><h1>Factual report</h1><p>Recorded PCA settings.</p></body></html>",
      markdown: "# Factual report",
      disclosure: {
        uploaded_dataset_included: false,
        row_level_result_artifacts_present: true,
        row_level_artifacts: [
          {
            analysis_id: "projection-synthetic-pca-v1",
            artifact: "figure:projection",
            reason: "trace contains custom row data",
          },
        ],
        warning: "Dataset omitted; result artifacts may contain participant-level information.",
        project_archive_note: ".nlpsych includes source data.",
        inventory_scope: "Complete inventory.",
      },
      eligible_analyses: [],
    };
    source.createReport = vi.fn(async () => report);
    source.reviseReport = vi.fn(async (_id, revisionName, blocks, note) => ({
      ...report,
      report_id: "report-2",
      name: revisionName,
      report_revision: 2,
      blocks,
      researcher_note: note,
      project_revision: project.revision + 2,
    }));
    render(<ReportWorkspace source={source} project={project} onChanged={async () => undefined} />);
    fireEvent.click(screen.getByLabelText(/Prepared PCA projection/));
    fireEvent.change(screen.getByLabelText("Researcher note"), {
      target: { value: "Researcher context" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Generate and save report" }));
    await screen.findByRole("heading", { name: "Report blocks" });
    expect(source.createReport).toHaveBeenCalledWith(
      "Research report",
      ["projection-synthetic-pca-v1"],
      "Researcher context",
      project.revision,
    );
    fireEvent.click(screen.getAllByRole("button", { name: "Move to appendix" })[0]);
    fireEvent.click(screen.getAllByRole("button", { name: "Remove" })[1]);
    fireEvent.change(screen.getByLabelText("Researcher note"), {
      target: { value: "Revised context" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Save as new report revision" }));
    await screen.findByText("Saved immutable report revision 2.");
    expect(source.reviseReport).toHaveBeenCalledWith(
      "report-1",
      "Alpha report · revision 2",
      expect.arrayContaining([
        expect.objectContaining({ id: "analysis:projection", placement: "appendix" }),
        expect.objectContaining({ id: "figure:projection", visible: false }),
      ]),
      "Revised context",
      project.revision + 1,
    );
    expect(screen.getAllByText(/participant-level information/)).toHaveLength(2);
  });

  it("previews presentation in Python and saves a separate figure revision", async () => {
    const source = fixtureSource();
    const prepared = {
      object_id: "figure:source:plot",
      analysis_id: "source",
      figure_name: "plot",
      name: "Source plot",
      figure: {
        data: [{ type: "scatter", x: [1, 2], y: [2, 4] }],
        layout: { title: { text: "Source" } },
      },
      appearance: {
        title: "Source",
        x_label: "X",
        y_label: "Y",
        template: "plotly_white" as const,
        show_legend: true,
        height: 520,
        font_family: "Arial" as const,
        font_size: 14,
        paper_bgcolor: "white",
        plot_bgcolor: "white",
        show_panel_letters: true,
        horizontal_spacing: 0.1,
        vertical_spacing: 0.14,
      },
      provenance: { trace_hash: "same-scientific-traces" },
      reproduction_code: "print('rebuild')",
    };
    source.loadSavedFigure = vi.fn(async () => prepared);
    source.previewSavedFigure = vi.fn(async (_id, spec) => ({
      ...prepared,
      appearance: spec,
      figure: { ...prepared.figure, layout: { title: { text: spec.title } } },
    }));
    source.saveFigureRevision = vi.fn(async () => ({
      project: { ...(fixture as unknown as WorkspaceBundle).project, revision: 8 },
      analysis_id: "revision-2",
      analysis_type: "figure",
      results: { presentation_only_revision: true },
      diagnostics: [],
      tables: {},
      figures: { figure: prepared.figure },
      created_variables: [],
    }));
    render(
      <SavedFigureEditor
        source={source}
        objectId={prepared.object_id}
        project={(fixture as unknown as WorkspaceBundle).project}
        onChanged={async () => undefined}
      />,
    );
    await screen.findByRole("heading", { name: "Source plot" });
    fireEvent.change(screen.getByLabelText("Figure title"), { target: { value: "Revised title" } });
    fireEvent.click(screen.getByRole("button", { name: "Preview with Python" }));
    await waitFor(() =>
      expect(source.previewSavedFigure).toHaveBeenCalledWith(
        prepared.object_id,
        expect.objectContaining({ title: "Revised title" }),
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Save as new revision" }));
    await screen.findByText(/Saved immutable figure revision/);
    expect(source.saveFigureRevision).toHaveBeenCalledWith(
      prepared.object_id,
      "Source plot · revised",
      expect.objectContaining({ title: "Revised title" }),
      (fixture as unknown as WorkspaceBundle).project.revision,
    );
  });

  it("runs a genuine modeling request only after explicit outcome and predictor selection", async () => {
    const source = fixtureSource();
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "hash",
      source_rows: 24,
      source_columns: 3,
      working_columns: 3,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      item_families: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      columns: [
        {
          name: "score",
          dtype: "float64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 24,
          missing: 0,
          unique: 24,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "age",
          dtype: "float64",
          role: "continuous",
          detected_role: "continuous",
          role_status: "detected",
          non_missing: 24,
          missing: 0,
          unique: 18,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    source.runModeling = vi.fn(async (spec) => ({
      project: { ...(fixture as unknown as WorkspaceBundle).project, revision: 10 },
      analysis_id: "experiment-1",
      analysis_type: "prediction_experiment",
      results: { status: "complete", outcomes_completed: 1 },
      diagnostics: [
        {
          code: "heldout_scope",
          message: "No independent untouched test set.",
          severity: "warning",
          variables: [],
        },
      ],
      tables: {
        outcomes: {
          rows: 1,
          columns: ["outcome", "model", "n", "r2", "rmse"],
          truncated: false,
          records: [{ outcome: "score", model: "Primary", n: 24, r2: 0.42, rmse: 1.2 }],
        },
      },
      figures: {
        score: {
          data: [{ type: "scatter", x: [1], y: [1] }],
          layout: { title: { text: "score" } },
        },
      },
      created_variables: [],
    }));
    render(
      <DraftProvider>
        <ModelingWorkspace
          source={source}
          project={(fixture as unknown as WorkspaceBundle).project}
          projectInstanceId="test-project"
          onChanged={async () => undefined}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "Predictive modeling" });
    fireEvent.click(screen.getByText("Choose outcomes"));
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Choose predictor sources"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Nested hyperparameter tuning/ }));
    fireEvent.click(screen.getByText("Advanced training controls"));
    fireEvent.change(screen.getByLabelText("Inner tuning folds"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("Tuning objective"), { target: { value: "mae" } });
    fireEvent.change(screen.getByLabelText("Regularization candidates"), {
      target: { value: "0.05, 0.5" },
    });
    fireEvent.change(screen.getByLabelText("PCA dimension candidates"), {
      target: { value: "1, 2" },
    });
    fireEvent.change(screen.getByLabelText("Retained feature candidates"), {
      target: { value: "2, 4" },
    });
    fireEvent.change(screen.getByLabelText("Feature selection score"), {
      target: { value: "mutual_information" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Run experiment" }));
    await screen.findByRole("heading", { name: "1-outcome run complete" });
    expect(source.runModeling).toHaveBeenCalledWith(
      expect.objectContaining({
        outcomes: ["score"],
        task: "regression",
        validation_scheme: "kfold",
        predictor_sets: [{ name: "Primary", variables: ["age"], representations: [] }],
        tune: true,
        inner_folds: 4,
        tuning_metric: "mae",
        regularization_values: [0.05, 0.5],
        scale: true,
        pca_component_values: [1, 2],
        select_k_values: [2, 4],
        feature_selection_method: "mutual_information",
        expected_revision: 7,
      }),
    );
    expect(screen.getByText("0.420")).toBeInTheDocument();
  });

  it("profiles one bundled layer family and carries a fixed layer into direct prediction", async () => {
    const source = fixtureSource();
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "hash",
      source_rows: 24,
      source_columns: 2,
      working_columns: 2,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      item_families: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      columns: [
        {
          name: "score",
          dtype: "float64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 24,
          missing: 0,
          unique: 24,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "age",
          dtype: "float64",
          role: "continuous",
          detected_role: "continuous",
          role_status: "detected",
          non_missing: 24,
          missing: 0,
          unique: 18,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    source.loadLayerFamilies = async () => ({
      families: [
        {
          id: "family-1",
          name: "MiniLM mean layers",
          source_representation_id: "representation-synthetic-v1",
          source_representation_name: "Prepared representation",
          model_id: "sentence-transformers/all-MiniLM-L6-v2",
          revision: "abc",
          pooling: "mean",
          strategy: "truncate",
          normalize: true,
          layers: [
            {
              state_index: 0,
              kind: "embedding",
              label: "Embedding state",
              transformer_layer: null,
            },
            { state_index: 1, kind: "transformer", label: "Layer 1", transformer_layer: 1 },
          ],
          storage_dtype: "float32",
          uncompressed_bytes: 73728,
        },
      ],
    });
    source.runModeling = vi.fn(async (spec) => ({
      project: { ...(fixture as unknown as WorkspaceBundle).project, revision: 10 },
      analysis_id: spec.fixed_layer_index === null ? "profile-1" : "direct-1",
      analysis_type: "prediction_experiment",
      results: { status: "complete", outcomes_completed: 1 },
      diagnostics: [],
      tables: {
        outcomes: {
          rows: 2,
          columns: ["outcome", "model", "r2"],
          truncated: false,
          records: [
            { outcome: "score", model: "Layer 0", r2: 0.1 },
            { outcome: "score", model: "Layer 1", r2: 0.4 },
          ],
        },
      },
      figures: { score: { data: [{ type: "scatter", x: [0, 1], y: [0.1, 0.4] }], layout: {} } },
      created_variables: [],
    }));
    render(
      <DraftProvider>
        <ModelingWorkspace
          source={source}
          project={(fixture as unknown as WorkspaceBundle).project}
          projectInstanceId="layer-test"
          onChanged={async () => undefined}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "Predictive modeling" });
    fireEvent.click(screen.getByRole("button", { name: /Profile layers/ }));
    fireEvent.click(screen.getByLabelText(/MiniLM mean layers/));
    fireEvent.click(screen.getByText("Choose outcomes"));
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByRole("button", { name: "Run descriptive layer profile" }));
    await screen.findByRole("heading", { name: "Choose a fixed layer for a new prediction" });
    expect(source.runModeling).toHaveBeenLastCalledWith(
      expect.objectContaining({ layer_family_id: "family-1", fixed_layer_index: null }),
    );
    fireEvent.click(screen.getByRole("button", { name: /Layer 1/ }));
    expect(screen.getAllByText("MiniLM mean layers · Layer 1").length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button", { name: "Run experiment" }));
    await waitFor(() => expect(source.runModeling).toHaveBeenCalledTimes(2));
    expect(source.runModeling).toHaveBeenLastCalledWith(
      expect.objectContaining({ layer_family_id: "family-1", fixed_layer_index: 1 }),
    );
  });

  it("submits three matched blocks, stable test membership, and corrected metric names", async () => {
    const source = fixtureSource();
    const representation = (fixture as unknown as WorkspaceBundle).project.objects.find(
      (item) => item.kind === "representation",
    );
    expect(representation).toBeTruthy();
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "hash",
      source_rows: 30,
      source_columns: 4,
      working_columns: 4,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      item_families: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      columns: [
        {
          name: "score",
          dtype: "float64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 30,
          missing: 0,
          unique: 30,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "age",
          dtype: "float64",
          role: "continuous",
          detected_role: "continuous",
          role_status: "detected",
          non_missing: 30,
          missing: 0,
          unique: 25,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "test_set",
          dtype: "object",
          role: "categorical",
          detected_role: "categorical",
          role_status: "confirmed",
          non_missing: 30,
          missing: 0,
          unique: 2,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    source.runModeling = vi.fn(async () => null);
    render(
      <DraftProvider>
        <ModelingWorkspace
          source={source}
          project={(fixture as unknown as WorkspaceBundle).project}
          projectInstanceId="comparison-test"
          onChanged={async () => undefined}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "Predictive modeling" });
    fireEvent.click(screen.getByRole("button", { name: /Compare predictor blocks/ }));
    fireEvent.click(screen.getByText("Choose outcomes"));
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Choose predictor sources"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    fireEvent.change(screen.getByLabelText("Saved text representation"), {
      target: { value: representation!.id },
    });
    fireEvent.click(screen.getByRole("button", { name: /Development \+ protected test/ }));
    fireEvent.change(screen.getByLabelText("Test membership column"), {
      target: { value: "test_set" },
    });
    fireEvent.change(screen.getByLabelText("Test membership value"), { target: { value: "test" } });
    fireEvent.change(screen.getByLabelText("Primary metric"), { target: { value: "pearson" } });
    fireEvent.click(screen.getByRole("button", { name: "Run experiment" }));
    await waitFor(() => expect(source.runModeling).toHaveBeenCalled());
    expect(source.runModeling).toHaveBeenCalledWith(
      expect.objectContaining({
        primary_metric: "pearson",
        test_membership_column: "test_set",
        test_membership_value: "test",
        comparison_reference: "Covariates",
        comparison_candidate: "Combined",
        predictor_sets: [
          { name: "Covariates", variables: ["age"], representations: [] },
          { name: "Embeddings", variables: [], representations: [representation!.id] },
          { name: "Combined", variables: ["age"], representations: [representation!.id] },
        ],
      }),
    );
  });

  it("derives categorical task defaults and requires deliberate interpretation of coded numeric outcomes", async () => {
    const source = fixtureSource();
    source.loadDatasetReview = async () => ({
      project_id: "fixture",
      revision: 7,
      source_data_hash: "hash",
      source_rows: 30,
      source_columns: 3,
      working_columns: 3,
      duplicate_rows: 0,
      source_immutable: true,
      diagnostics: [],
      item_families: [],
      scale_specs: [],
      numeric_summary: [],
      categorical_summary: [],
      columns: [
        {
          name: "diagnosis",
          dtype: "object",
          role: "outcome",
          detected_role: "categorical",
          role_status: "confirmed",
          non_missing: 30,
          missing: 0,
          unique: 3,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "severity_code",
          dtype: "int64",
          role: "outcome",
          detected_role: "continuous",
          role_status: "confirmed",
          non_missing: 30,
          missing: 0,
          unique: 5,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
        {
          name: "age",
          dtype: "float64",
          role: "continuous",
          detected_role: "continuous",
          role_status: "detected",
          non_missing: 30,
          missing: 0,
          unique: 25,
          word_count_mean: null,
          language: "",
          language_confirmed: false,
          suggested_language: "",
        },
      ],
    });
    render(
      <DraftProvider>
        <ModelingWorkspace
          source={source}
          project={(fixture as unknown as WorkspaceBundle).project}
          projectInstanceId="task-default-test"
          onChanged={async () => undefined}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "Predictive modeling" });
    fireEvent.click(screen.getByText("Choose outcomes"));
    fireEvent.click(screen.getByLabelText("Outcome diagnosis"));
    expect(screen.getByLabelText("Modeling task")).toHaveValue("classification");
    expect(screen.getByLabelText("Validation scheme")).toHaveValue("stratified");
    expect(screen.getByText("Majority + stratified")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Outcome diagnosis"));
    fireEvent.click(screen.getByLabelText("Outcome severity_code"));
    expect(screen.getByLabelText("Modeling task")).toHaveValue("auto");
    expect(screen.getByText(/Confirm outcome meaning before modeling/)).toBeInTheDocument();
    expect(screen.getByText(/Confirm how the selected outcome coding/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Modeling task"), { target: { value: "regression" } });
    expect(screen.queryByText(/Confirm how the selected outcome coding/)).not.toBeInTheDocument();
  });

  it("starts with explicit project acquisition and loads the computed example", async () => {
    const prepared = structuredClone(fixture) as unknown as WorkspaceBundle;
    const source = fixtureSource();
    source.loadWorkspace = async () => null;
    source.loadExample = vi.fn(async () => prepared);
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Begin with real project material" });
    expect(screen.getByLabelText("New project dataset")).toHaveAttribute(
      "accept",
      ".csv,.tsv,.xlsx",
    );
    expect(screen.getByLabelText("Open NLPsych project")).toHaveAttribute("accept", ".nlpsych");
    fireEvent.click(screen.getByRole("button", { name: /Load example project/ }));
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(source.loadExample).toHaveBeenCalledWith(false);
  });

  it("opens a new upload in a usable preliminary split view and focuses one review block", async () => {
    const source = fixtureSource();
    const uploaded = bundleWithoutProjection();
    const review = reviewFixture();
    const preview = readyPreview(review.revision);
    preview.exceeding_fraction = 0.04;
    source.loadWorkspace = vi.fn(async () => null);
    source.createFromDataset = vi.fn(async () => structuredClone(uploaded));
    source.loadDatasetReview = vi.fn(async () => review);
    source.previewLanguage = vi.fn(async () => preview);
    source.runRepresentation = vi.fn(async () => ({
      project: { ...uploaded.project, revision: review.revision + 1 },
      analysis_id: "representation:reviewed",
      analysis_type: "representation",
      results: {},
      diagnostics: [],
      tables: {},
      figures: {},
      created_variables: [],
    }));
    source.finishDatasetReview = vi.fn(async () => undefined);
    render(<App dataSource={source} />);
    const file = new File(["reflection\nA sufficiently long English narrative."], "english.csv", {
      type: "text/csv",
    });
    fireEvent.change(await screen.findByLabelText("New project dataset"), {
      target: { files: [file] },
    });
    await screen.findByRole("heading", { name: "Map and narrative table" });
    await waitFor(() =>
      expect(source.previewLanguage).toHaveBeenCalledWith(
        ["reflection"],
        "sentence-transformers/all-MiniLM-L6-v2",
      ),
    );
    expect(screen.getByRole("button", { name: "Split" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("heading", { name: "Participants and text" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Preliminary semantic map" })).toBeInTheDocument();
    expect(screen.getByText("Preliminary · review incomplete · not saved")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Complete working dataframe" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Descriptives" })).not.toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Ready to save the first representation" }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Prepare representation" }));
    const heading = await screen.findByRole("heading", { name: "Dataset review", level: 2 });
    await waitFor(() => expect(heading).toHaveFocus());
    expect(screen.getByText("No checks require attention")).toBeInTheDocument();
    expect(
      screen.getByRole("heading", { name: "Save the preliminary text representation" }),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/preliminary map used explicit truncation for 4.0%/i),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Finish review & save representation" }),
    ).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Long-text handling"), {
      target: { value: "chunk_mean" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Finish review & save representation" }));
    await waitFor(() =>
      expect(source.runRepresentation).toHaveBeenCalledWith(
        expect.objectContaining({
          strategy: "chunk_mean",
          normalize: true,
          expected_revision: review.revision,
        }),
      ),
    );
    expect(source.finishDatasetReview).toHaveBeenCalledWith(review.revision + 1);
    await waitFor(() =>
      expect(
        screen.queryByRole("heading", { name: "Dataset review", level: 2 }),
      ).not.toBeInTheDocument(),
    );
    expect(
      screen.getByText(
        "Dataset review complete. The first reusable text representation was saved.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText("Existing summaries and temporary views")).not.toBeInTheDocument();
  });

  it("does not automatically recompute a provisional map when opening an archive", async () => {
    const source = fixtureSource();
    const reopened = bundleWithoutProjection();
    source.loadWorkspace = vi.fn(async () => null);
    source.openArchive = vi.fn(async () => structuredClone(reopened));
    source.loadDatasetReview = vi.fn(async () => reviewFixture());
    const preview = vi.spyOn(source, "previewLanguage");
    render(<App dataSource={source} />);
    const archive = new File(["archive"], "project.nlpsych", {
      type: "application/vnd.nlpsych.project+zip",
    });
    fireEvent.change(await screen.findByLabelText("Open NLPsych project"), {
      target: { files: [archive] },
    });
    await screen.findByRole("heading", { name: "Map and narrative table" });
    expect(screen.getByRole("button", { name: "Split" })).toBeEnabled();
    expect(screen.getByText("Preliminary semantic map not prepared")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Prepare preliminary map" })).toBeInTheDocument();
    expect(preview).not.toHaveBeenCalled();
  });

  it("opens a saved analysis in a truthful object-specific view", async () => {
    const source = fixtureSource();
    source.loadObject = async (id) =>
      id === "representation-synthetic-v1"
        ? {
            object: {
              id,
              kind: "representation",
              name: "Prepared narrative representation",
              description: "Saved representation",
              status: "saved",
              parent_id: "dataset-source",
              parent_ids: ["dataset-source"],
              search_text: "representation",
              revision: 4,
            },
            analysis_type: "representation",
            view: {
              view_type: "representation",
              purpose: "Saved numerical representation of source text",
              metrics: [
                { label: "Model", value: "deterministic-synthetic-feature-fixture", note: null },
              ],
              sections: [
                { title: "Preparation", description: "", items: ["Source field: reflection"] },
              ],
              tables: {},
              figure: null,
              related: [],
              notices: [],
            },
            summary: {
              analysis_type: "representation",
              results: { embeddings: { type: "array", shape: [16, 6] } },
            },
            settings: { model: "deterministic-synthetic-feature-fixture" },
            provenance: { synthetic: true },
            dependencies: [],
            runtime_limitation: null,
          }
        : null;
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Search/ }));
    fireEvent.change(await screen.findByLabelText("Search project"), {
      target: { value: "Prepared narrative representation" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: /^Open Prepared narrative representation/ }),
    );
    await screen.findByRole("heading", { name: "Prepared narrative representation" });
    expect(
      screen.getByText("deterministic-synthetic-feature-fixture", { selector: "strong" }),
    ).toBeInTheDocument();
  });

  it("synchronizes dataframe selection with Inspector and exposes every working column", async () => {
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Select observation P087" }));
    const inspector = screen.getByRole("complementary", { name: "Context inspector" });
    expect(within(inspector).getByRole("heading", { name: "P087" })).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Text field"), {
      target: { value: "scene_description" },
    });
    expect(within(inspector).getByText(/waiting for someone/)).toBeInTheDocument();
    const workingDataframe = screen.getByLabelText("Working dataframe");
    expect(
      within(workingDataframe).getByRole("heading", { name: "Working dataframe" }),
    ).toBeInTheDocument();
    expect(
      within(workingDataframe).getByRole("button", { name: /GAD Total/i }),
    ).toBeInTheDocument();
    expect(
      within(workingDataframe).getByRole("button", { name: /scene description/i }),
    ).toBeInTheDocument();
    expect(within(inspector).getByRole("heading", { name: "P087" })).toBeInTheDocument();
  });

  it("opens Working Data with a word-count distribution and allows another column", async () => {
    const source = fixtureSource();
    source.quickPlot = vi.fn(async (spec) => ({
      figure: {
        data: [{ type: "histogram", x: [8, 12, 16] }],
        layout: { title: { text: String(spec.x) } },
      },
      tables: {},
      diagnostics: [],
      inputs: [String(spec.x)],
      effective_n: 48,
      temporary: true as const,
      source_data_hash: "fixture",
    }));
    source.saveQuickPlot = vi.fn(async () => ({
      project: (fixture as unknown as WorkspaceBundle).project,
      analysis_id: "working-distribution-1",
      analysis_type: "data_exploration",
      results: { effective_n: 48 },
      diagnostics: [],
      tables: {},
      figures: { exploration: { data: [], layout: {} } },
      created_variables: [],
    }));
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(screen.getByRole("heading", { name: "Quick distribution" })).toBeInTheDocument();
    expect(screen.getByLabelText("Quick plot column")).toHaveValue("reflection__word_count");
    await waitFor(() =>
      expect(source.quickPlot).toHaveBeenCalledWith({
        kind: "Histogram",
        x: "reflection__word_count",
      }),
    );
    fireEvent.change(screen.getByLabelText("Quick plot column"), {
      target: { value: "GAD_Total" },
    });
    await waitFor(() =>
      expect(source.quickPlot).toHaveBeenLastCalledWith({ kind: "Histogram", x: "GAD_Total" }),
    );
    expect(
      screen.getByText("Computed from all working rows by the local Python backend."),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add to Figure Studio" }));
    await waitFor(() =>
      expect(source.saveQuickPlot).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: "Histogram",
          x: "GAD_Total",
          expected_revision: (fixture as unknown as WorkspaceBundle).project.revision,
        }),
      ),
    );
  });

  it("synchronizes a map-point action back to the table and inspector", async () => {
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Select map point P211" }));
    expect(screen.getByRole("button", { name: "Select observation P211" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(
      within(screen.getByRole("complementary", { name: "Context inspector" })).getByRole(
        "heading",
        { name: "P211" },
      ),
    ).toBeInTheDocument();
  });

  it("loads the bounded table page needed to focus a clicked map point", async () => {
    const prepared = structuredClone(fixture) as unknown as WorkspaceBundle;
    const template = prepared.observations.observations[0];
    const allRows = Array.from({ length: 130 }, (_, index) => ({
      ...structuredClone(template),
      id: `row:int:${index}`,
      source_index: String(index),
      texts: { ...template.texts, reflection: `Narrative ${index}` },
    }));
    prepared.observations = {
      ...prepared.observations,
      total: 130,
      filtered_total: 130,
      limit: 100,
      observations: allRows.slice(0, 100),
    };
    prepared.figure = {
      ...prepared.figure!,
      figure: {
        ...prepared.figure!.figure,
        data: [
          {
            type: "scatter",
            mode: "markers",
            x: allRows.map((_, index) => index),
            y: allRows.map(() => 0),
            customdata: allRows.map((item) => [item.id, item.source_index]),
          },
        ],
      },
    };
    const source = fixtureSource();
    source.loadWorkspace = async () => structuredClone(prepared);
    source.loadObservations = vi.fn(async (query: ObservationQuery = {}) => {
      const offset = query.offset ?? 0;
      const limit = query.limit ?? 100;
      return {
        ...structuredClone(prepared.observations),
        offset,
        limit,
        observations: structuredClone(allRows.slice(offset, offset + limit)),
      };
    });
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Select map point 121" }));
    const row = await screen.findByRole("button", { name: "Select observation 121" });
    expect(row).toHaveAttribute("aria-pressed", "true");
    expect(source.loadObservations).toHaveBeenCalledWith(
      expect.objectContaining({ offset: 100, limit: 200 }),
    );
  });

  it("uses the same component tree in static mode without fetching", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    render(<App dataSource={new StaticFixtureDataSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(screen.getByText("Public demonstration · no backend")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    await screen.findByRole("heading", { name: "New analysis", level: 1 });
    expect(screen.getByText(/static mode is read-only/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Open Measures" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Open Report" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  it("round-trips a validated presentation spec through the data source", async () => {
    const source = fixtureSource();
    const preview = vi.spyOn(source, "previewFigure");
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Open figure editor →" }));
    await screen.findByRole("heading", { name: "Edit semantic-map presentation" });
    fireEvent.change(screen.getByLabelText("Figure title"), {
      target: { value: "Edited research figure" },
    });
    fireEvent.submit(
      screen.getByRole("button", { name: "Regenerate with Python" }).closest("form")!,
    );
    await waitFor(() => expect(preview).toHaveBeenCalled());
    expect(preview.mock.calls[0][1].title).toBe("Edited research figure");
  });

  it("uses the system preference initially and persists an explicit theme across remounts", async () => {
    useSystemTheme(true);
    const source = fixtureSource();
    const first = render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    const toggle = screen.getByRole("button", { name: "Switch to light theme" });
    toggle.focus();
    expect(toggle).toHaveFocus();
    fireEvent.click(toggle);
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
    expect(localStorage.getItem("nlpsych-ui-theme")).toBe("light");
    first.unmount();
    delete document.documentElement.dataset.theme;
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
  });

  it("changes theme without resetting explorer state", async () => {
    useSystemTheme(false);
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Select observation P087" }));
    fireEvent.change(screen.getByLabelText("Text field"), {
      target: { value: "scene_description" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Hide context inspector" }));
    expect(screen.getByRole("button", { name: "Show context inspector" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Show context inspector" }));
    expect(screen.getByRole("button", { name: "Hide context inspector" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    fireEvent.click(screen.getByRole("button", { name: "Hide context inspector" }));
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(screen.getByLabelText("Text field")).toHaveValue("scene_description");
    expect(screen.getByRole("heading", { name: "Working dataframe" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Select observation P087" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: "Show context inspector" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.getByRole("button", { name: "Data workspace" })).toHaveAttribute(
      "aria-current",
      "true",
    );
  });

  it("leaves unsaved figure controls and scientific figure data unchanged across theme changes", async () => {
    useSystemTheme(false);
    const source = fixtureSource();
    const preview = vi.spyOn(source, "previewFigure");
    const scientificBefore = JSON.stringify((fixture as unknown as WorkspaceBundle).figure);
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    fireEvent.click(screen.getByRole("button", { name: "Open figure editor →" }));
    await screen.findByRole("heading", { name: "Edit semantic-map presentation" });
    fireEvent.change(screen.getByLabelText("Figure title"), {
      target: { value: "Unsaved scientific presentation" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(screen.getByLabelText("Figure title")).toHaveValue("Unsaved scientific presentation");
    expect(preview).not.toHaveBeenCalled();
    expect(JSON.stringify((fixture as unknown as WorkspaceBundle).figure)).toBe(scientificBefore);
  });

  it("uses persistent per-area Stacks and composes saved-result blocks without computation", async () => {
    const source = fixtureSource();
    const run = vi.spyOn(source, "runModeling");
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    expect(screen.queryByRole("button", { name: "Focus" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Language Representations/ }));
    expect(screen.getByRole("heading", { name: "Language", level: 1 })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Add block" }));
    const chooserInput = screen.getByLabelText("Find an available view or activity");
    fireEvent.change(chooserInput, { target: { value: "PCA projection" } });
    fireEvent.click(
      within(chooserInput.closest(".stack-chooser") as HTMLElement).getByRole("button", {
        name: /Prepared PCA projection/,
      }),
    );
    expect(
      screen.getByRole("button", { name: /Move Prepared PCA projection up/ }),
    ).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole("button", { name: /Prepared PCA projection$/, expanded: true }),
    );
    expect(
      screen.getByRole("button", { name: /Prepared PCA projection$/, expanded: false }),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Close Prepared PCA projection block/ }));
    expect(run).not.toHaveBeenCalled();
  });

  it("dismisses a draft reminder without discarding the catalog-restorable draft", async () => {
    const source = fixtureSource();
    const mounted = render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore prepared narratives" });
    const { instanceId } = JSON.parse(sessionStorage.getItem("nlpsych-focus-project-instance-v1")!);
    mounted.unmount();
    sessionStorage.setItem(
      "nlpsych-focus-drafts-v1",
      JSON.stringify({
        [instanceId]: {
          modeling: {
            activityId: "modeling",
            projectInstanceId: instanceId,
            status: "modified",
            values: {},
            updatedAt: "2026-10-26T12:00:00Z",
          },
        },
      }),
    );
    render(<App dataSource={source} />);
    await screen.findByRole("button", { name: "Dismiss Modeling draft reminder" });
    fireEvent.click(screen.getByRole("button", { name: "Dismiss Modeling draft reminder" }));
    expect(screen.queryByRole("button", { name: /Modeling · modified/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    expect(screen.getByRole("button", { name: "Resume Modeling draft" })).toBeInTheDocument();
  });
});
