import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { ModelingWorkspace } from "./components/ModelingWorkspace";
import { LanguageWorkspace } from "./components/LanguageWorkspace";
import { DraftProvider } from "./workspace/DraftStore";
import { SavedFigureEditor } from "./components/SavedFigureEditor";
import { ReportWorkspace } from "./components/ReportWorkspace";
import { listRows } from "./components/AreaWorkspace";
import { StaticFixtureDataSource, type DataSource } from "./services/dataSource";
import type {
  DatasetReview,
  FigureSpec,
  LanguagePreviewResponse,
  ObservationQuery,
  ProjectObject,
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
    structureRuntime: async () => null,
    runStructure: async () => null,
    searchStructure: async () => null,
    buildStructureFigure: async () => null,
    annotateTopic: async () => null,
    materializeTopics: async () => null,
    compareStructures: async () => null,
    runStructureStability: async () => null,
    runModeling: async () => null,
    representationNeighbours: async () => null,
    lookupLanguageModel: async () => null,
    loadFigureGallery: async () =>
      structuredClone((fixture as unknown as WorkspaceBundle).figure_gallery ?? { entries: [] }),
    loadSavedFigure: async () => null,
    previewSavedFigure: async () => null,
    saveFigureRevision: async () => null,
    composeMultipanel: async () => null,
    previewMultipanel: async () => null,
    savedFigureHtml: async () => null,
    createReport: async () => null,
    loadReport: async () => null,
    editReportParagraph: async () => null,
    loadReportSupplement: async () => null,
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
      data: [{ x: [0], y: [0], customdata: [['row:str:"P006"', "reflection", "P006"]] }],
      layout: { title: { text: "Preliminary map" } },
    },
  };
}

/** The sidebar section of the area currently shown, and its selected entry. */
const currentAreaSection = () =>
  document
    .querySelector('.area-link[aria-current="page"]')
    ?.closest(".area-section") as HTMLElement;
const currentAreaItem = () => currentAreaSection()?.querySelector(".area-item.active") ?? null;

describe("object workspace", () => {
  it("nests maps under their representation and hides an experiment's per-outcome rows", () => {
    const object = (id: string, kind: string, parent: string | null, analysis_type?: string) =>
      ({
        id,
        kind,
        name: id,
        description: "",
        status: "saved",
        parent_id: parent,
        parent_ids: parent ? [parent] : [],
        search_text: "",
        revision: 1,
        analysis_type,
      }) as ProjectObject;
    const rows = listRows([
      object("rep", "representation", "dataset", "representation"),
      object("map", "projection", "rep", "projection"),
      object("experiment", "model_result", "rep", "prediction_experiment"),
      object("outcome", "model_result", "experiment", "prediction"),
      object("figure:outcome:observed", "figure", "outcome", "figure"),
      object("age", "variable", "dataset"),
    ]);
    expect(rows.map((row) => row.object.id)).toEqual(["rep"]);
    expect(rows[0].children.map((child) => child.id)).toEqual(["experiment", "map"]);
  });

  it("toggles the research sidebar for focused work", async () => {
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    const hide = screen.getByRole("button", { name: "Hide research sidebar" });
    fireEvent.click(hide);
    expect(screen.getByRole("button", { name: "Show research sidebar" })).toBeInTheDocument();
    expect(document.querySelector(".page-grid")).toHaveClass("browser-closed");
    fireEvent.click(screen.getByRole("button", { name: "Show research sidebar" }));
    expect(document.querySelector(".page-grid")).not.toHaveClass("browser-closed");
  });

  it("opens the same searchable documentation inside the prepared demo without leaving the project", async () => {
    render(<App dataSource={new StaticFixtureDataSource()} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "Open documentation" }));
    const dialog = screen.getByRole("dialog", { name: "NLPsych documentation" });
    expect(within(dialog).getByRole("heading", { name: "Documentation" })).toBeInTheDocument();
    fireEvent.change(within(dialog).getByRole("searchbox", { name: "Find guidance" }), {
      target: { value: "nested" },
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
    expect(screen.getByRole("heading", { name: "Explore the data" })).toBeInTheDocument();
  });

  it("opens the example topic solution as an entirely read-only static workspace", async () => {
    render(<App dataSource={new StaticFixtureDataSource()} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: /Structure Topics/ }));
    await screen.findByRole("heading", { name: "Topic discovery & structure" });
    await screen.findByRole("heading", { name: "Topics in reflections" });
    for (const name of ["Making sense of reactions", "Staying grounded", "Scanning for threat"])
      expect(screen.getAllByText(name).length).toBeGreaterThan(0);
    // The example's real embeddings give topics that only partly survive refits, and the
    // answer says so.
    expect(screen.getByText(/fall into three topics, but two of them change/)).toBeInTheDocument();
    expect(screen.getByLabelText("Topic figure")).toHaveValue("document_map");
    expect(screen.getByRole("option", { name: "Top terms per topic" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Document view (BERTopic)" })).toBeInTheDocument();
    // Read-only: no fitting, naming or variable creation.
    expect(screen.queryByText("Make another view")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Name this topic|Rename/ }),
    ).not.toBeInTheDocument();
    expect(screen.queryByText("Save topic membership as variables")).not.toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "New text representation" });
    // The length check is one plain sentence once the model has read every text.
    await waitFor(() => expect(source.previewLanguage).toHaveBeenCalled());
    expect(screen.getByLabelText("Length handling")).toHaveValue("automatic");
    // Models are cards, and the custom local-path box is gone in favour of Hugging Face links.
    expect(screen.getByRole("radio", { name: /MiniLM/ })).toHaveAttribute("aria-checked", "true");
    expect(screen.queryByLabelText("Custom model identifier")).not.toBeInTheDocument();
    expect(screen.getByText("＋ Add a model from Hugging Face")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /semantic map/i })).not.toBeInTheDocument();
    expect(source.previewLanguage).toHaveBeenCalledWith(
      ["reflection"],
      "sentence-transformers/all-MiniLM-L6-v2",
      false,
    );
    expect(runProjection).not.toHaveBeenCalled();
  });

  it("uses one comparison action and opens the saved comparison", async () => {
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
    const opened = vi.fn();
    render(
      <DraftProvider>
        <LanguageWorkspace
          source={source}
          project={project}
          projectInstanceId="comparison-test"
          onChanged={changed}
          onOpenResult={opened}
        />
      </DraftProvider>,
    );
    fireEvent.click(await screen.findByRole("button", { name: /Compare two models/ }));
    const baselineSelect = await screen.findByLabelText("Baseline representation");
    const compare = screen.getByRole("button", { name: "Compare" });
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
    // The saved comparison opens straight away.
    await waitFor(() => expect(opened).toHaveBeenCalledWith("comparison-new"));
    expect(changed).toHaveBeenCalled();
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
    await screen.findByRole("heading", { name: "Explore the data" });
    expect(
      screen.queryByRole("heading", { name: "Score a scale" }),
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Topic discovery" }));
    await screen.findByRole("heading", { name: "Find topics" });
    expect(
      screen.queryByRole("heading", { name: "New analysis", level: 1 }),
    ).not.toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /New analysis/ }).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await waitFor(() =>
      expect(document.querySelector('.area-link[aria-current="page"]')).toHaveTextContent(
        "Measures",
      ),
    );
    expect(screen.queryByRole("button", { name: "← New analysis" })).not.toBeInTheDocument();
    expect(currentAreaItem()).toHaveTextContent("Score a scale");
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

  it("opens Figure Studio and Reports directly, with their saved items listed in the sidebar", async () => {
    const source = fixtureSource();
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    const areas = within(screen.getByRole("navigation", { name: "Research areas" }));
    fireEvent.click(areas.getAllByRole("button", { name: /^Figure Studio/ })[0]);
    await waitFor(() =>
      expect(document.querySelector('.area-link[aria-current="page"]')).toHaveTextContent(
        "Figure Studio",
      ),
    );
    expect(document.querySelector(".area-detail")).not.toHaveTextContent("Nothing open");
    fireEvent.click(areas.getAllByRole("button", { name: /^Reports/ })[0]);
    await waitFor(() =>
      expect(document.querySelector('.area-link[aria-current="page"]')).toHaveTextContent(
        "Reports",
      ),
    );
    expect(document.querySelector(".area-detail")).not.toHaveTextContent("Nothing open");
    expect(screen.getByRole("button", { name: /New report/ })).toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: "Score a scale" });
    await waitFor(() => expect(screen.getByLabelText("Scale name")).toHaveValue("mood_score"));
    fireEvent.change(screen.getByLabelText("Scale name"), {
      target: { value: "restored_mood_score" },
    });
    fireEvent.change(screen.getByLabelText("Missing items allowed per person"), {
      target: { value: "0" },
    });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.change(screen.getByLabelText("Find an activity"), { target: { value: "modeling" } });
    fireEvent.click(screen.getByRole("button", { name: "Open Modeling" }));
    await screen.findByRole("heading", { name: "New model" });
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Add variables"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    fireEvent.change(screen.getByLabelText("Validation repeats"), { target: { value: "4" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch to dark theme" }));
    expect(screen.getByLabelText("Validation repeats")).toHaveValue(4);
    expect(currentAreaItem()).toHaveTextContent("Unsaved settings");
    const areaNav = () => within(screen.getByRole("navigation", { name: "Research areas" }));
    fireEvent.click(areaNav().getByRole("button", { name: /^Measures/ }));
    await screen.findByRole("heading", { name: "Score a scale" });
    expect(screen.getByLabelText("Scale name")).toHaveValue("restored_mood_score");
    expect(screen.getByLabelText("Missing items allowed per person")).toHaveValue("0");
    expect(scaleSpy).not.toHaveBeenCalled();
    mounted.unmount();
    render(<App dataSource={source} />);
    await screen.findByRole("navigation", { name: "Research areas" });
    fireEvent.click(areaNav().getByRole("button", { name: /^Measures/ }));
    await screen.findByRole("heading", { name: "Score a scale" });
    expect(screen.getByLabelText("Scale name")).toHaveValue("restored_mood_score");
    expect(currentAreaItem()).toHaveTextContent("Unsaved settings");
    fireEvent.click(screen.getByRole("button", { name: "Discard changes" }));
    await waitFor(() => expect(screen.getByLabelText("Scale name")).toHaveValue("mood_score"));
    expect(currentAreaItem()).not.toHaveTextContent("Unsaved settings");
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Everything/ }));
    await screen.findByRole("heading", { name: "Project Library", level: 1 });
    expect(screen.getByText(`${prepared.project.objects.length} saved items`)).toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Everything/ }));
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: "Score a scale" });
    fireEvent.change(await screen.findByLabelText("Scale name"), {
      target: { value: "project_a_private_draft" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Switch project" }));
    await screen.findByRole("heading", { name: "Switch the active project" });
    fireEvent.click(screen.getByRole("button", { name: /Load example project/ }));
    await screen.findByRole("heading", { name: "Explore the data" });
    expect(screen.queryByRole("button", { name: /Measures · modified/ })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    fireEvent.click(screen.getByRole("button", { name: "Open Measures" }));
    await screen.findByRole("heading", { name: "Score a scale" });
    expect(screen.getByLabelText("Scale name")).not.toHaveValue("project_a_private_draft");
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
    await screen.findByRole("heading", { name: /Edit sections/ });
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
    await screen.findByText("Saved version 2.");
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
    expect(screen.getAllByText(/participant-level information/)).toHaveLength(1);
  });

  it("restyles live, previews in Python and saves a separate figure version", async () => {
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
    fireEvent.change(screen.getByRole("textbox", { name: "Title" }), {
      target: { value: "Revised title" },
    });
    // The server preview follows automatically; there is no Preview button any more.
    await waitFor(() =>
      expect(source.previewSavedFigure).toHaveBeenCalledWith(
        prepared.object_id,
        expect.objectContaining({ title: "Revised title" }),
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Save as my version" }));
    await screen.findByText(/Saved as your version/);
    expect(source.saveFigureRevision).toHaveBeenCalledWith(
      prepared.object_id,
      "Source plot · my version",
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
    const onOpenResult = vi.fn();
    render(
      <DraftProvider>
        <ModelingWorkspace
          source={source}
          project={(fixture as unknown as WorkspaceBundle).project}
          projectInstanceId="test-project"
          onChanged={async () => undefined}
          onOpenResult={onOpenResult}
        />
      </DraftProvider>,
    );
    await screen.findByRole("heading", { name: "New model" });
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Add variables"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    // Tuning is on by default; the advanced controls refine the search.
    expect(screen.getByRole("checkbox", { name: /Nested hyperparameter tuning/ })).toBeChecked();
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
    // A finished run opens its saved result, which leads with the answer.
    await waitFor(() => expect(onOpenResult).toHaveBeenCalledWith("experiment-1"));
    expect(source.runModeling).toHaveBeenCalledWith(
      expect.objectContaining({
        outcomes: ["score"],
        task: "regression",
        validation_scheme: "kfold",
        name: "Does age predict score?",
        predictor_sets: [{ name: "Variables", variables: ["age"], representations: [] }],
        tune: true,
        repeats: 5,
        n_permutations: 200,
        permutation_scheme: "unrestricted",
        exchangeability_confirmed: true,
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
  });

  it("compares user-defined feature sets with stable test membership and corrected metric names", async () => {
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
    await screen.findByRole("heading", { name: "New model" });
    fireEvent.click(screen.getByRole("button", { name: /Does text add to what I have/ }));
    fireEvent.click(screen.getByLabelText("Outcome score"));
    fireEvent.click(screen.getByText("Choose covariates"));
    fireEvent.click(screen.getByLabelText("Predictor age"));
    fireEvent.click(screen.getByRole("button", { name: "Covariates vs text vs both" }));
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
        comparison_candidate: "Covariates + text",
        // A protected test set uses the cheap test-set permutation and bootstrap interval.
        n_permutations: 200,
        interval_iterations: 2000,
        predictor_sets: [
          { name: "Covariates", variables: ["age"], representations: [] },
          { name: "Text", variables: [], representations: [representation!.id] },
          { name: "Covariates + text", variables: ["age"], representations: [representation!.id] },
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
    await screen.findByRole("heading", { name: "New model" });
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
    await screen.findByRole("heading", { name: "Open or start a project" });
    expect(screen.getByLabelText("New project dataset")).toHaveAttribute(
      "accept",
      ".csv,.tsv,.xlsx",
    );
    expect(screen.getByLabelText("Open NLPsych project")).toHaveAttribute("accept", ".nlpsych");
    fireEvent.click(screen.getByRole("button", { name: /Load example project/ }));
    await screen.findByRole("heading", { name: "Explore the data" });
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
    await screen.findByRole("heading", { name: "Responses and map" });
    await waitFor(() =>
      expect(source.previewLanguage).toHaveBeenCalledWith(
        ["reflection"],
        "sentence-transformers/all-MiniLM-L6-v2",
      ),
    );
    expect(screen.getByRole("button", { name: "Split" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("heading", { name: "Participants and text" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Preliminary semantic map" })).toBeInTheDocument();
    expect(screen.getByText("Preview · not saved")).toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "Responses and map" });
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
              name: "Reflections · MiniLM",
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: /Project Library Everything/ }));
    fireEvent.change(await screen.findByLabelText("Search project"), {
      target: { value: "Reflections · MiniLM" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Open Reflections · MiniLM/ }));
    await screen.findByRole("heading", { name: "Reflections · MiniLM" });
    expect(
      screen.getByText("deterministic-synthetic-feature-fixture", { selector: "strong" }),
    ).toBeInTheDocument();
  });

  it("synchronizes dataframe selection with Inspector and exposes every working column", async () => {
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "Select observation P002" }));
    // Selecting a row no longer opens the inspector by itself.
    expect(screen.queryByRole("complementary", { name: "Context inspector" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show context inspector" }));
    const inspector = screen.getByRole("complementary", { name: "Context inspector" });
    expect(within(inspector).getByRole("heading", { name: "P002" })).toBeInTheDocument();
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
      within(workingDataframe).getAllByRole("button", { name: /scene description/i })[0],
    ).toBeInTheDocument();
    expect(within(inspector).getByRole("heading", { name: "P002" })).toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "Explore the data" });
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
    expect(screen.getByText("Computed from all rows.")).toBeInTheDocument();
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "Select map point P006" }));
    expect(screen.getByRole("button", { name: "Select observation P006" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    fireEvent.click(screen.getByRole("button", { name: "Show context inspector" }));
    expect(
      within(screen.getByRole("complementary", { name: "Context inspector" })).getByRole(
        "heading",
        { name: "P006" },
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
    await screen.findByRole("heading", { name: "Explore the data" });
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
    await screen.findByRole("heading", { name: "Explore the data" });
    expect(screen.getByText("Online demo")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    await screen.findByRole("heading", { name: "New analysis", level: 1 });
    expect(screen.getAllByText(/this demo is read-only/).length).toBeGreaterThan(0);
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
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "Open figure editor →" }));
    await screen.findByRole("heading", { name: "Edit semantic-map presentation" });
    fireEvent.change(screen.getByLabelText("Figure title"), {
      target: { value: "Edited research figure" },
    });
    fireEvent.submit(screen.getByRole("button", { name: "Redraw" }).closest("form")!);
    await waitFor(() => expect(preview).toHaveBeenCalled());
    expect(preview.mock.calls[0][1].title).toBe("Edited research figure");
  });

  it("uses the system preference initially and persists an explicit theme across remounts", async () => {
    useSystemTheme(true);
    const source = fixtureSource();
    const first = render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore the data" });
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
    await screen.findByRole("heading", { name: "Explore the data" });
    expect(document.documentElement).toHaveAttribute("data-theme", "light");
  });

  it("changes theme without resetting explorer state", async () => {
    useSystemTheme(false);
    render(<App dataSource={fixtureSource()} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    fireEvent.click(screen.getByRole("button", { name: "Select observation P002" }));
    fireEvent.change(screen.getByLabelText("Text field"), {
      target: { value: "scene_description" },
    });
    // Selecting a point no longer opens the inspector; it opens on request.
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
    expect(screen.getByRole("button", { name: "Select observation P002" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: "Show context inspector" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
    expect(screen.getByRole("button", { name: "Data table and map" })).toHaveAttribute(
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
    await screen.findByRole("heading", { name: "Explore the data" });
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

  it("lists each area's saved results and remembers the open one per area", async () => {
    const source = fixtureSource();
    const run = vi.spyOn(source, "runModeling");
    render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore the data" });
    const areas = within(screen.getByRole("navigation", { name: "Research areas" }));
    fireEvent.click(areas.getByRole("button", { name: /^Language/ }));
    expect(document.querySelector('.area-link[aria-current="page"]')).toHaveTextContent("Language");
    const index = within(currentAreaSection());
    fireEvent.click(index.getByRole("button", { name: /Prepared PCA projection/ }));
    expect(index.getByRole("button", { name: /Prepared PCA projection/ })).toHaveAttribute(
      "aria-current",
      "true",
    );
    fireEvent.click(areas.getByRole("button", { name: /^Modeling/ }));
    fireEvent.click(areas.getByRole("button", { name: /^Language/ }));
    expect(
      within(screen.getByRole("navigation", { name: "Research areas" })).getByRole("button", {
        name: /Prepared PCA projection/,
      }),
    ).toHaveAttribute("aria-current", "true");
    expect(run).not.toHaveBeenCalled();
  });

  it("marks a restored draft in its area list and keeps it resumable from the catalog", async () => {
    const source = fixtureSource();
    const mounted = render(<App dataSource={source} />);
    await screen.findByRole("heading", { name: "Explore the data" });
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
    await screen.findByRole("navigation", { name: "Research areas" });
    expect(screen.queryByText("Continue draft")).not.toBeInTheDocument();
    const areas = within(screen.getByRole("navigation", { name: "Research areas" }));
    fireEvent.click(areas.getByRole("button", { name: /^Modeling/ }));
    expect(screen.getByRole("button", { name: /New model/ })).toHaveTextContent("Unsaved settings");
    fireEvent.click(screen.getByRole("button", { name: "New analysis" }));
    expect(screen.getByRole("button", { name: "Resume Modeling draft" })).toBeInTheDocument();
  });
});
