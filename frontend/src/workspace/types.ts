import type { FigureSourceSpec, ReportBlock, SavedFigureAppearance } from "../types/contracts";

export type ActivityId =
  "data-review" | "measures" | "language" | "structure" | "modeling" | "figures" | "report";

export type DraftStatus = "pristine" | "modified" | "running" | "saved" | "error";

export type WorkspaceLocation =
  | { kind: "explore"; objectId: string }
  | { kind: "catalog" }
  | { kind: "activity"; activityId: ActivityId }
  | { kind: "variables" }
  | { kind: "savedObject"; objectId: string }
  | { kind: "figure"; objectId: string }
  | { kind: "report"; objectId: string | null };

export type ResearchArea =
  | "working-data"
  | "language"
  | "structure"
  | "measures"
  | "modeling"
  | "figures"
  | "reports"
  | "library";
export type StackArea = Exclude<ResearchArea, "library">;

export interface WorkspacePanel {
  id: string;
  location: WorkspaceLocation;
  collapsed: boolean;
  enlarged?: boolean;
  displayTitle?: string;
}

export interface WorkspaceComposition {
  panels: WorkspacePanel[];
  activePanelId: string | null;
}

export interface AreaStacksState {
  activeArea: ResearchArea;
  stacks: Record<StackArea, WorkspaceComposition>;
}

export interface ReportEditorDraft {
  selected: string[];
  blocks: ReportBlock[];
  note: string;
  name: string;
  reportId?: string;
}

export interface FigureEditorDraft {
  selectedId: string;
  appearance?: SavedFigureAppearance;
  name: string;
  mode: "single" | "multipanel";
  panels: FigureSourceSpec[];
  columns: number;
  multiName: string;
  intentionalFork: boolean;
  /** True once the appearance differs from the saved figure. */
  dirty?: boolean;
}

export interface PortableDraftRecord<T> {
  status: DraftStatus;
  updated_at: string;
  saved_result_id?: string | null;
  values: T;
}

export interface PortableWorkspaceSnapshot {
  version: 1;
  workspace_id: string;
  area_stacks: {
    active_area: ResearchArea;
    stacks: Record<
      StackArea,
      {
        panels: Array<{
          id: string;
          location: {
            kind: WorkspaceLocation["kind"];
            object_id?: string | null;
            activity_id?: ActivityId | null;
          };
          collapsed: boolean;
          enlarged: boolean;
          display_title?: string | null;
        }>;
        active_panel_id?: string | null;
      }
    >;
  };
  explorer: {
    active_object?: string | null;
    selected_id: string;
    text_field: string;
    filter: string;
    view: "table" | "map" | "split";
    inspector_open: boolean;
    browser_open?: boolean;
    sort_by?: string;
    sort_direction?: "asc" | "desc";
    group_column?: string;
    group_value?: string;
    time_column?: string;
    time_value?: string;
    eligibility_column?: string;
    eligibility_value?: string;
  };
  drafts: {
    measures?: PortableDraftRecord<MeasuresDraft> | null;
    language?: PortableDraftRecord<LanguageDraft> | null;
    structure?: PortableDraftRecord<StructureDraft> | null;
    modeling?: PortableDraftRecord<ModelingDraft> | null;
  };
  editors: {
    reports: Record<
      string,
      {
        selected: string[];
        blocks: ReportBlock[];
        note: string;
        name: string;
        report_id?: string | null;
      }
    >;
    figures: Record<
      string,
      {
        selected_id: string;
        appearance?: SavedFigureAppearance | null;
        name: string;
        mode: "single" | "multipanel";
        panels: FigureSourceSpec[];
        columns: number;
        multi_name: string;
        intentional_fork: boolean;
      }
    >;
  };
}

export interface WorkingDataScope {
  group_column: string;
  group_value: string;
  time_column: string;
  time_value: string;
  eligibility_column: string;
  eligibility_value: string;
  sort_by: string;
  sort_direction: "asc" | "desc";
}

export const emptyWorkingDataScope = (): WorkingDataScope => ({
  group_column: "",
  group_value: "",
  time_column: "",
  time_value: "",
  eligibility_column: "",
  eligibility_value: "",
  sort_by: "",
  sort_direction: "asc",
});

export interface MeasuresDraft {
  selected: string[];
  reverse: string[];
  scaleName: string;
  minimum: number;
  maximum: number;
  scoring: "mean" | "sum";
  missing: number;
  prorate: boolean;
  omega: boolean;
  correlation: "pearson" | "spearman" | "heterogeneous" | "auto";
  factors: number;
  mode: "score" | "factor" | "reliability";
  itemRanges: Record<string, [number, number]>;
  subscales: Array<{ name: string; items: string[] }>;
  multiplier: number;
  offset: number;
  extraction: "pa" | "ml";
  rotation: "none" | "varimax" | "quartimax" | "oblimin";
  scoreMethod: "regression" | "bartlett" | "none";
  applyFactorScores: boolean;
  factorPrefix: string;
}

export interface LanguageDraft {
  fields: string[];
  modelId: string;
  strategy: "truncate" | "chunk_mean" | "chunk_weighted";
  lengthMode?: "automatic" | "preserve" | "beginning" | "equal_chunks";
  normalize: boolean;
  acknowledge: boolean;
  method: "pca" | "umap" | "tsne";
}

export interface FeatureSetDraft {
  name: string;
  covariates: boolean;
  representationId: string;
}

export interface ModelingDraft {
  purpose: "predict" | "compare";
  outcomes: string[];
  predictors: string[];
  representationId: string;
  incremental: boolean;
  task: "auto" | "regression" | "classification";
  estimator: "linear" | "lasso" | "forest" | "linear_svc";
  taskConfirmed: boolean;
  scheme: "kfold" | "stratified" | "group" | "stratified_group";
  folds: number;
  repeats: number;
  tune: boolean;
  groupColumn: string;
  innerFolds: number;
  tuningMetric:
    | "primary_metric"
    | "task_default"
    | "r2"
    | "mae"
    | "mse"
    | "balanced_accuracy"
    | "accuracy"
    | "f1_weighted";
  regularizationGrid: string;
  forestDepthGrid: string;
  forestLeafGrid: string;
  forestTrees: number;
  scale: boolean;
  pcaComponents: number | null;
  selectK: number | null;
  seed: number;
  pcaGrid: string;
  selectKGrid: string;
  featureSelectionMethod: "f_test" | "mutual_information";
  evaluationMode: "all_data_cv" | "development_holdout";
  testFraction: number;
  testMembershipColumn: string;
  testMembershipValue: string;
  primaryMetric: string;
  permutations: number;
  permutationScheme: "unrestricted" | "group_level";
  exchangeability: boolean;
  intervalIterations: number;
  correction: "none" | "holm" | "fdr_bh";
  compareSets: FeatureSetDraft[];
  comparisonReference: string;
  comparisonCandidate: string;
}

export interface StructureDraft {
  mode: "discover" | "compare" | "stability";
  representationId: string;
  referenceId: string;
  candidateId: string;
  reducer: "pca" | "umap";
  dimensions: number;
  neighbors: number;
  minDist: number;
  minClusterSize: number | null;
  minSamples: number | null;
  topWords: number;
  ngramMax: 1 | 2 | 3;
  minDf: number | null;
  maxDf: number | null;
  stopWords: boolean;
  reduceFrequent: boolean;
  seed: number;
  /** Run the size search first and fit the size it recommends. */
  autoSize: boolean;
  /** Refit with other seeds after fitting. */
  checkStability: boolean;
  stabilityRuns: number;
  stabilityKind: "seed" | "bootstrap";
}

export const draftDefaults = {
  measures: {
    selected: [],
    reverse: [],
    scaleName: "questionnaire_score",
    minimum: 1,
    maximum: 5,
    scoring: "mean",
    missing: 0.25,
    prorate: false,
    omega: false,
    correlation: "pearson",
    factors: 1,
    mode: "score",
    itemRanges: {},
    subscales: [],
    multiplier: 1,
    offset: 0,
    extraction: "pa",
    rotation: "oblimin",
    scoreMethod: "regression",
    applyFactorScores: true,
    factorPrefix: "efa",
  } as MeasuresDraft,
  language: {
    fields: [],
    modelId: "sentence-transformers/all-MiniLM-L6-v2",
    strategy: "chunk_weighted",
    lengthMode: "automatic",
    normalize: true,
    acknowledge: false,
    method: "pca",
  } as LanguageDraft,
  structure: {
    mode: "discover",
    representationId: "",
    referenceId: "",
    candidateId: "",
    reducer: "umap",
    dimensions: 5,
    neighbors: 15,
    minDist: 0,
    minClusterSize: null,
    minSamples: null,
    topWords: 10,
    ngramMax: 2,
    minDf: null,
    maxDf: null,
    stopWords: true,
    reduceFrequent: true,
    seed: 42,
    autoSize: true,
    checkStability: true,
    stabilityRuns: 5,
    stabilityKind: "seed",
  } as StructureDraft,
  modeling: {
    purpose: "predict",
    outcomes: [],
    predictors: [],
    representationId: "",
    incremental: false,
    task: "auto",
    taskConfirmed: false,
    estimator: "linear",
    scheme: "kfold",
    folds: 5,
    repeats: 5,
    tune: true,
    groupColumn: "",
    innerFolds: 3,
    tuningMetric: "primary_metric",
    regularizationGrid: "",
    forestDepthGrid: "none, 5",
    forestLeafGrid: "1, 5",
    forestTrees: 100,
    scale: true,
    pcaComponents: null,
    selectK: null,
    pcaGrid: "",
    selectKGrid: "",
    featureSelectionMethod: "f_test",
    seed: 42,
    evaluationMode: "all_data_cv",
    testFraction: 0.2,
    testMembershipColumn: "",
    testMembershipValue: "",
    primaryMetric: "",
    permutations: 200,
    permutationScheme: "unrestricted",
    exchangeability: true,
    intervalIterations: 2000,
    correction: "holm",
    compareSets: [],
    comparisonReference: "",
    comparisonCandidate: "",
  } as ModelingDraft,
};
