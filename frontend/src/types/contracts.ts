import type { PortableWorkspaceSnapshot } from "../workspace/types";

export type Scalar = string | number | boolean | null;
export type ObjectKind =
  | "dataset"
  | "variable"
  | "text_field"
  | "scale_spec"
  | "derived_variable"
  | "representation"
  | "projection"
  | "structure"
  | "model_result"
  | "figure"
  | "report";

export interface TextField {
  id: string;
  label: string;
}
export interface ProjectObject {
  id: string;
  kind: ObjectKind;
  name: string;
  description: string;
  status:
    "source" | "derived" | "saved" | "stale" | "prepared_demo" | "runtime_limited" | "archived";
  parent_id: string | null;
  parent_ids: string[];
  search_text: string;
  revision: number;
  analysis_type?: string | null;
  computation_identity?: Record<string, unknown> | null;
}
export interface ObjectImpactReference {
  id: string;
  name: string;
  kind: string;
  relationship: string;
  blocking: boolean;
}
export interface ObjectImpactResponse {
  object: ProjectObject;
  archived: boolean;
  can_archive: boolean;
  can_rename: boolean;
  can_delete: boolean;
  delete_operation: "delete_result" | "remove_derived_variable" | "unsupported";
  blockers: string[];
  dependents: ObjectImpactReference[];
  affected: ObjectImpactReference[];
  integrity_note: string;
}
export interface ProjectResponse {
  id: string;
  name: string;
  description: string;
  synthetic: boolean;
  source_label: string;
  default_object_id: string;
  text_fields: TextField[];
  objects: ProjectObject[];
  revision: number;
  data_hash: string;
  dataset_name: string;
  dirty: boolean;
  workspace?: PortableWorkspaceSnapshot | null;
}
export interface SessionResponse {
  has_project: boolean;
  project: ProjectResponse | null;
}
export interface ObjectDetailResponse {
  object: ProjectObject;
  analysis_type: string;
  view: {
    view_type:
      | "dataset"
      | "variable"
      | "scale_spec"
      | "representation"
      | "projection"
      | "representation_comparison"
      | "prediction_experiment"
      | "prediction"
      | "scale_scoring"
      | "reliability"
      | "factor_assessment"
      | "efa"
      | "structure"
      | "fallback";
    purpose: string;
    metrics: Array<{ label: string; value: Scalar; note: string | null }>;
    sections: Array<{ title: string; description: string; items: string[] }>;
    tables: Record<
      string,
      {
        rows: number;
        columns: string[];
        truncated: boolean;
        records: Array<Record<string, Scalar>>;
      }
    >;
    figure: { data: Array<Record<string, unknown>>; layout: Record<string, unknown> } | null;
    figures?: Record<
      string,
      { data: Array<Record<string, unknown>>; layout: Record<string, unknown> }
    >;
    related: ProjectObject[];
    notices: string[];
    story?:
      | ModelingStory
      | ExperimentStory
      | ScaleStory
      | StructureCheckStory
      | TopicStory
      | TopicComparisonStory
      | RepresentationStory
      | RepresentationComparisonStory
      | null;
  };
  summary: Record<string, unknown>;
  settings: Record<string, unknown>;
  provenance: Record<string, unknown>;
  dependencies: ProjectObject[];
  runtime_limitation: string | null;
}
export interface Observation {
  id: string;
  source_index: string;
  texts: Record<string, string>;
  metadata: Record<string, Scalar>;
  x: number | null;
  y: number | null;
}
export interface ObservationsResponse {
  project_id: string;
  projection_id: string | null;
  synthetic: boolean;
  total: number;
  filtered_total?: number;
  distinct_participants?: number | null;
  participant_field?: string | null;
  offset: number;
  limit: number;
  sort_by?: string;
  sort_direction?: "asc" | "desc";
  applied_filters?: Record<string, string>;
  text_fields: TextField[];
  observations: Observation[];
}
export interface FigureSpec {
  title: string;
  point_size: number;
  opacity: number;
  color_by: string;
  show_labels: boolean;
}
export interface FigureResponse {
  id: string;
  name: string;
  spec: FigureSpec;
  figure: { data: Array<Record<string, unknown>>; layout: Record<string, unknown> };
  provenance: {
    project_id: string;
    project_data_hash: string;
    source_representation_id: string;
    source_projection_id: string;
    projection_method: string;
    synthetic: boolean;
    observation_count: number;
    presentation_only: boolean;
  };
}
export interface ReproductionResponse {
  figure_id: string;
  filename: string;
  spec_filename: string;
  code: string;
  spec: FigureSpec;
  source_instructions: string;
}
export interface FigureGalleryEntry {
  object_id: string;
  name: string;
  source_id: string;
  source_name: string;
  area: string;
  group: "yours" | "results";
  analysis_type: string;
}
export interface FigureGalleryResponse {
  entries: FigureGalleryEntry[];
}
export interface WorkspaceBundle {
  project: ProjectResponse;
  observations: ObservationsResponse;
  figure: FigureResponse | null;
  object_details?: Record<string, ObjectDetailResponse>;
  reports?: Record<string, ReportResponse>;
  /** Static demo only: precomputed responses the read-only build cannot request. */
  saved_figures?: Record<string, SavedFigureResponse>;
  figure_gallery?: FigureGalleryResponse;
  dataset_review?: DatasetReview;
  reproduction?: ReproductionResponse;
}
export interface DatasetReview {
  project_id: string;
  revision: number;
  source_data_hash: string;
  source_rows: number;
  source_columns: number;
  working_columns: number;
  duplicate_rows: number;
  source_immutable: true;
  columns: Array<{
    name: string;
    dtype: string;
    role: string;
    detected_role: string;
    role_status: string;
    non_missing: number;
    missing: number;
    unique: number;
    word_count_mean: number | null;
    language: string;
    language_confirmed: boolean;
    suggested_language: string;
  }>;
  diagnostics: Array<{
    key: string;
    code: string;
    message: string;
    severity: string;
    variables: string[];
    fingerprint: string;
    review_status: string;
    review_note: string;
  }>;
  item_families: Array<{
    name: string;
    columns: string[];
    status: string;
    confidence: string | null;
    evidence: string[];
    reverse_items: string[];
  }>;
  scale_specs: Array<{
    name: string;
    items: string[];
    reverse_items: string[];
    [key: string]: unknown;
  }>;
  numeric_summary: Array<Record<string, Scalar>>;
  categorical_summary: Array<Record<string, unknown>>;
  text_descriptives?: Array<{
    source: string;
    status: "computed" | "unavailable";
    reason: string;
    metrics: Array<{
      metric: string;
      category?: string;
      measure: string;
      available: boolean;
      unavailable_reason: string;
      n: number;
      mean: number | null;
      median: number | null;
      minimum: number | null;
      maximum: number | null;
      corpus_total: number | null;
    }>;
    pipeline?: Record<string, unknown>;
  }>;
  derived_descriptives?: Array<{
    variable: string;
    source: string;
    metric: string;
    category: string;
    full_name: string;
    explanation: string;
    method_version: string;
  }>;
  review_status?: "open" | "complete";
  review_completed_at?: string;
}
export interface ObservationQuery {
  offset?: number;
  limit?: number;
  search?: string;
  sort_by?: string;
  sort_direction?: "asc" | "desc";
  selected_field?: string;
  group_column?: string;
  group_value?: string;
  time_column?: string;
  time_value?: string;
  eligibility_column?: string;
  eligibility_value?: string;
}
export interface QuickPlotSpec {
  kind:
    | "Histogram"
    | "Density"
    | "ECDF"
    | "Box"
    | "Violin"
    | "Count"
    | "Scatter"
    | "Correlation"
    | "POS composition";
  x?: string;
  y?: string;
  group?: string;
  facet?: string;
  variables?: string[];
  method?: "pearson" | "spearman";
  bins?: number;
  regression?: boolean;
  confidence_interval?: boolean;
}
export interface QuickPlotResponse {
  figure: { data: Array<Record<string, unknown>>; layout: Record<string, unknown> };
  tables: Record<string, unknown>;
  diagnostics: string[];
  inputs: string[];
  effective_n: number;
  temporary: true;
  source_data_hash: string;
}
export interface AnalysisRunResponse {
  project: ProjectResponse;
  analysis_id: string | null;
  analysis_type: string;
  results: Record<string, unknown>;
  diagnostics: Array<{ code: string; message: string; severity: string; variables: string[] }>;
  tables: Record<
    string,
    { rows: number; columns: string[]; truncated: boolean; records: Array<Record<string, Scalar>> }
  >;
  figures: Record<
    string,
    { data: Array<Record<string, unknown>>; layout: Record<string, unknown> }
  >;
  created_variables: string[];
  story?: ScaleStory | null;
}
export interface ScaleApplySpec {
  name: string;
  items: string[];
  minimum: number;
  maximum: number;
  reverse_items: string[];
  item_ranges: Record<string, [number, number]>;
  scoring: "sum" | "mean";
  max_missing_fraction: number;
  prorate: boolean;
  subscales: Record<string, string[]>;
  multiplier: number;
  offset: number;
  expected_revision: number;
}
export interface FactorRunSpec {
  name: string;
  items: string[];
  operation: "assessment" | "fit";
  correlation: "pearson" | "spearman" | "heterogeneous" | "auto";
  n_factors: number;
  extraction: "pa" | "ml";
  rotation: "none" | "varimax" | "quartimax" | "oblimin";
  score_method: "regression" | "bartlett" | "none";
  parallel_iterations: number;
  seed: number;
  apply_scores: boolean;
  score_prefix: string;
  expected_revision: number;
}
export interface LanguagePreviewResponse {
  project_id: string;
  project_revision: number;
  model: Record<string, unknown>;
  inputs: string[];
  documents: number;
  excluded_text_cells: number;
  maximum_length: number;
  content_limit: number;
  exceeding_fraction: number;
  length_variability: {
    minimum: number;
    median: number;
    p90: number;
    maximum: number;
    coefficient_of_variation: number;
    high_variability: boolean;
  };
  long_context_suggestion: {
    model_id: string;
    label: string;
    context_limit: number;
    approx_download_mb: number;
    languages: string;
    installed: boolean;
    fit_fraction: number | null;
    fit_basis: "cached_tokenizer" | "registry_context_only";
  } | null;
  token_table: {
    rows: number;
    columns: string[];
    truncated: boolean;
    records: Array<Record<string, Scalar>>;
  };
  cached_representation_id: string | null;
  network_used: false;
  provisional_figure: {
    data: Array<Record<string, unknown>>;
    layout: Record<string, unknown>;
  } | null;
  provisional_status: "ready" | "blocked";
  provisional_message: string;
  provisional_strategy: string | null;
}
export interface LanguageModelInfo {
  id: string;
  label: string;
  description: string;
  group: string;
  languages: string;
  approx_download_mb: number;
  context_limit: number;
  embedding_dimension: number;
  license: string;
  pooling: string;
  input_prefix: string;
  normalization: string;
  model_card_url: string;
  dependency_notes: string;
  available: boolean;
  deferred_reason: string;
  installed: boolean;
}
export interface LanguageModelCatalogResponse {
  models: LanguageModelInfo[];
  network_used: false;
}
export interface ProjectionRunSpec {
  representation_id: string;
  name: string;
  method: "pca" | "umap" | "tsne";
  dimensions: 2 | 3;
  seed: number;
  parameters: Record<string, unknown>;
  n_neighbors: number;
  diagnostic_metric: "cosine" | "euclidean";
  expected_revision: number;
}
export interface RepresentationComparisonSpec {
  representation_ids: string[];
  name: string;
  n_neighbors: number;
  max_samples: number;
  seed: number;
  expected_revision: number;
}
export interface StructureRuntimeResponse {
  bertopic_available: boolean;
  hdbscan_available: boolean;
  umap_available: boolean;
  pca_available: true;
  versions: Record<string, string | null>;
  blockers: string[];
  local_only: true;
}
export interface StructureSearchSpec extends StructureRunSpec {
  min_cluster_sizes?: number[] | null;
  seeds?: number[];
}
export interface StructureRunSpec {
  representation_id: string;
  name: string;
  cluster_reduce_method: "pca" | "umap";
  cluster_reduce_n_components: number;
  umap_n_neighbors: number;
  umap_min_dist: number;
  umap_metric: "cosine" | "euclidean";
  hdbscan_min_cluster_size: number | null;
  hdbscan_min_samples: number | null;
  top_n_words: number;
  ngram_range: [number, number];
  vectorizer_stop_words: "auto" | "english" | null;
  vectorizer_min_df: number | null;
  vectorizer_max_df: number | null;
  vectorizer_strip_accents: "unicode" | "ascii" | null;
  reduce_frequent_words: boolean;
  calculate_probabilities: boolean;
  random_state: number;
  expected_revision: number;
}
export interface StructurePlotSpec {
  plot_type: "barchart" | "intertopic_map" | "heatmap" | "hierarchy" | "term_rank" | "documents";
  topics: number[];
  top_n_topics: number | null;
  n_words: number;
  expected_revision: number;
}
export interface StructureComparisonSpec {
  reference_id: string;
  candidate_id: string;
  name: string;
  minimum_jaccard: number;
  expected_revision: number;
}
export interface StructureStabilitySpec {
  analysis_id: string;
  name: string;
  reruns: Array<{
    kind: "seed" | "bootstrap" | "parameter";
    random_state: number;
    parameters: Record<string, number>;
  }>;
  max_embedding_bytes: number;
  expected_revision: number;
}
export interface ModelingRunSpec {
  name: string;
  submission_id: string;
  outcomes: string[];
  predictor_sets: Array<{
    name: string;
    variables: string[];
    representations: string[];
    sources?: Record<string, string[]>;
  }>;
  task: "auto" | "regression" | "classification";
  evaluation_mode: "all_data_cv" | "development_holdout";
  estimator: "linear" | "lasso" | "forest" | "linear_svc";
  validation_scheme: "kfold" | "stratified" | "group" | "stratified_group";
  folds: number;
  repeats: number;
  inner_folds: number;
  tune: boolean;
  group_column: string | null;
  scale: boolean;
  pca_components: number | null;
  select_k: number | null;
  seed: number;
  tuning_metric:
    | "primary_metric"
    | "task_default"
    | "r2"
    | "mae"
    | "mse"
    | "balanced_accuracy"
    | "accuracy"
    | "f1_weighted";
  regularization_values: number[] | null;
  forest_max_depth: Array<number | null>;
  forest_min_samples_leaf: number[];
  forest_n_estimators: number;
  pca_component_values: number[];
  select_k_values: number[];
  feature_selection_method: "f_test" | "mutual_information";
  primary_metric: string | null;
  test_fraction: number;
  n_permutations: number;
  permutation_scheme: "unrestricted" | "group_level";
  test_membership_column: string | null;
  test_membership_value: string | null;
  exchangeability_confirmed: boolean;
  interval_iterations: number;
  confidence: number;
  correction: "none" | "holm" | "fdr_bh";
  comparison_reference: string | null;
  comparison_candidate: string | null;
  expected_revision: number;
}
/** Text placed on a figure; x and y run from 0 (left, bottom) to 1 (right, top) of a panel. */
export interface FigureNote {
  text: string;
  x: number;
  y: number;
  size: number;
  color: string;
  panel: number;
}

export interface SavedFigureAppearance {
  title: string;
  subtitle?: string;
  x_label: string | null;
  y_label: string | null;
  x_range?: [number, number] | null;
  y_range?: [number, number] | null;
  x_tick_format?: string;
  y_tick_format?: string;
  template: "plotly_white" | "plotly_dark" | "simple_white";
  show_legend: boolean;
  legend_position?: "top" | "right" | "bottom" | "none";
  legend_title?: string;
  width?: number | null;
  height: number;
  font_family: "Arial" | "Helvetica" | "Times New Roman" | "Courier New";
  font_size: number;
  paper_bgcolor: string;
  plot_bgcolor: string;
  show_grid?: boolean;
  margin_left?: number;
  margin_right?: number;
  margin_top?: number;
  margin_bottom?: number;
  marker_size?: number;
  marker_opacity?: number;
  marker_symbol?: "circle" | "square" | "diamond" | "cross" | "triangle-up";
  line_width?: number;
  categorical_palette?:
    "brand" | "plotly" | "safe" | "pastel" | "okabe_ito" | "tableau" | "viridis" | "greys" | "dark";
  custom_colors?: string[];
  continuous_scale?:
    | "Viridis"
    | "Cividis"
    | "Plasma"
    | "Magma"
    | "Inferno"
    | "Turbo"
    | "RdBu"
    | "RdYlBu"
    | "Spectral"
    | "Blues"
    | "Greys";
  notes?: FigureNote[];
  color_by?: string | null;
  show_labels?: boolean;
  annotation_text?: string;
  sanitize_hover?: boolean;
  show_panel_letters: boolean;
  horizontal_spacing: number;
  vertical_spacing: number;
}
export interface FigureSourceSpec {
  analysis_id: string;
  figure_name: string;
  label: string;
}
export interface SavedFigureResponse {
  object_id: string;
  analysis_id: string;
  figure_name: string;
  name: string;
  figure: { data: Array<Record<string, unknown>>; layout: Record<string, unknown> };
  appearance: SavedFigureAppearance;
  provenance: Record<string, unknown>;
  reproduction_code: string;
}
export interface ReportBlock {
  id: string;
  kind:
    "analysis" | "figure" | "table" | "appendix" | "researcher_text" | "technical_note" | "section";
  source_id: string;
  figure_name: string | null;
  placement: "main" | "appendix";
  visible: boolean;
  title: string;
  caption: string;
  source_revision?: number | null;
  revision_root_id?: string | null;
  source_fingerprint?: string | null;
  source_status?: "pinned" | "newer_revision_available" | "missing";
  newer_source_id?: string | null;
}
/** The paper draft: template sentences filled from saved results, no interpretation. */
/** One paragraph of the draft; `generated` is what NLPsych wrote, `text` what is shown. */
export interface ReportParagraph {
  id: string;
  text: string;
  generated: string;
  edited: boolean;
  /** The result behind an edited paragraph now writes different text than when edited. */
  changed: boolean;
}

export interface ReportDraft {
  share_checks?: Array<{ ok: boolean; text: string }>;
  summary: ReportParagraph[];
  methods: ReportParagraph[];
  questions: Array<{
    id: string;
    name: string;
    check_ids: string[];
    summary: string;
    methods: string;
    results: ReportParagraph[];
    table: { columns: string[]; rows: string[][] };
    checks: ReportParagraph[];
    gains?: Array<{
      outcome: string;
      observed: number;
      null: number[];
      metric_label: string;
      reference: string;
    }>;
    figures?: Array<{
      outcome: string;
      figure: { data: unknown[]; layout: Record<string, unknown> };
    }>;
  }>;
}

export interface ReportResponse {
  draft?: ReportDraft;
  report_id: string;
  name: string;
  report_revision: number;
  project_revision: number;
  analysis_ids: string[];
  blocks: ReportBlock[];
  researcher_note: string;
  html: string;
  markdown: string;
  disclosure: {
    uploaded_dataset_included: boolean;
    row_level_result_artifacts_present: boolean;
    row_level_artifacts: Array<{ analysis_id: string; artifact: string; reason: string }>;
    warning: string;
    project_archive_note: string;
    inventory_scope: string;
    source_dataset_present?: boolean;
    authored_report_text_present?: boolean;
    activity_history_present?: boolean;
    activity_history_note?: string;
    sensitive_artifacts_omitted?: string[];
    privacy_filter_requested?: boolean;
  };
  eligible_analyses: Array<{
    id: string;
    name: string;
    analysis_type: string;
    figures: string[];
    created_at: string;
  }>;
}
export interface ApiErrorPayload {
  error: {
    code: string;
    message: string;
    field_errors: Record<string, string>;
    retryable: boolean;
    details: Record<string, unknown>;
  };
}

export interface StoryFact {
  label: string;
  value: string;
  note: string | null;
}
export interface ModelingStory {
  outcome: string;
  task: string;
  verdict: "supported" | "not_supported" | "untested";
  headline: string;
  detail: string;
  facts: StoryFact[];
  reference: string | null;
  candidate: string;
  metric: string;
  metric_label: string;
  permutation: {
    metric: string;
    metric_label: string;
    observed: number;
    null: number[];
    as_good: number;
    runs: number;
    p: number;
    p_adjusted: number;
    lower_is_better: boolean;
    grouped?: boolean;
    text: string;
  } | null;
  paired: {
    metric: string;
    metric_label: string;
    difference: number;
    /** Set for the Freedman–Lane test of what the candidate adds: gains under the null. */
    added_value?: boolean;
    observed?: number;
    null?: number[];
    as_good?: number;
    runs?: number;
    lower: number | null;
    upper: number | null;
    favours_candidate: boolean;
    interval_excludes_zero: boolean;
    p: number | null;
    p_adjusted: number | null;
    test: string;
    text: string;
  } | null;
  validation: {
    kind: "holdout" | "cv";
    n_total: number;
    n_development: number;
    n_test: number;
    folds: number;
    repeats: number;
    inner_folds: number;
    group: string | null;
    layout: Array<{ fold: number; n_train: number; n_test: number }>;
    text: string;
  };
  fold_scores: {
    metric: string;
    metric_label: string;
    lower_is_better: boolean;
    models: Record<string, number[]>;
    text: string;
  } | null;
  metrics?: {
    columns: Array<{ key: string; label: string; lower_is_better: boolean }>;
    rows: Array<{
      model: string;
      role: "candidate" | "reference" | "baseline" | "other";
      values: Record<string, number | null>;
    }>;
  } | null;
  metrics_scope?: string;
  methods_text: string;
}
export interface ScaleScore {
  name: string;
  kind: "total" | "subscale";
  items: string[];
  values: Array<number | null>;
  n_scored: number;
  mean: number | null;
  sd: number | null;
  min: number | null;
  max: number | null;
  q1: number | null;
  median: number | null;
  q3: number | null;
}
export interface ScaleStory {
  name: string;
  scoring_analysis_id: string | null;
  items: string[];
  reverse: string[];
  scoring: "mean" | "sum";
  prorate: boolean;
  range: [number, number];
  allowed_missing: number;
  verdict: "ready" | "check" | "untested";
  headline: string;
  detail: string;
  facts: StoryFact[];
  scores: ScaleScore[];
  distribution_text: string;
  splits: Array<{ column: string; values: Array<string | null> }>;
  responses: number[];
  item_rows: Array<{
    item: string;
    reversed: boolean;
    counts: Array<{ value: number; count: number }>;
    item_total: number | null;
    alpha_if_deleted: number | null;
    mean: number | null;
    missing: number;
    loading: number | null;
  }>;
  item_text: string;
  reliability: { alpha: number | null; omega: number | null; n_complete: number };
  structure: {
    eigenvalues: number[];
    chance: number[];
    retained: number;
    map_factors: number | null;
    iterations: number;
    text: string;
  } | null;
  subscales: Array<{
    name: string;
    items: string[];
    alpha: number | null;
    n_complete: number;
    n_scored: number;
    mean: number | null;
    sd: number | null;
  }>;
  suggestions: Array<{ item: string; item_total: number; action: "reverse" | "unreverse" }>;
  export: {
    function: string;
    python: string;
    r: string;
    python_checked: boolean | null;
    r_checked: boolean | null;
  };
  notes: string[];
  methods_text: string;
}
export interface StructureCheckStory {
  kind: "efa" | "assessment";
  items: string[];
  verdict: "ready" | "check" | "untested";
  headline: string;
  detail: string;
  facts: StoryFact[];
  methods: Array<{ method: string; says: number; because: string; primary: boolean }>;
  eigenvalues: number[];
  chance: number[];
  loadings: {
    factors: string[];
    cutoff: number;
    rows: Array<{
      item: string;
      values: number[];
      communality: number | null;
      cross: boolean;
      weak: boolean;
    }>;
  } | null;
  methods_text: string;
}
export interface TopicStability {
  mean: number | null;
  minimum: number | null;
  reruns: number[];
  evaluated: number;
}
export interface TopicStory {
  n: number;
  noise: number;
  k: number;
  fitted_size: number | null;
  verdict: "ready" | "check" | "untested";
  headline: string;
  detail: string;
  facts: StoryFact[];
  topics: Array<{
    topic_id: number;
    count: number;
    share: number;
    terms: string[];
    quotes: string[];
    separation: number | null;
    separation_label: string | null;
    stability: TopicStability | null;
  }>;
  stability: {
    analysis_id: string;
    runs: number;
    kinds: string[];
    kind_text: string;
    topics: Record<string, TopicStability>;
    stable: number;
    mean: number | null;
    text: string;
  } | null;
  search: {
    analysis_id: string;
    rows: Array<{
      size: number;
      topics: number | null;
      topics_min: number;
      topics_max: number;
      unassigned: number | null;
      agreement: number | null;
    }>;
    fitted_size: number | null;
    same_sizes: number[];
    text: string;
  } | null;
  methods_text: string;
}
export interface TopicComparisonStory {
  reference: { id: string; name: string };
  candidate: { id: string; name: string };
  headline: string;
  facts: StoryFact[];
  rows: number[];
  columns: number[];
  counts: number[][];
  kept: number[];
  merged: number[];
  split: number[];
  changed: number;
}
export interface Neighbour {
  id: string;
  text: string;
  similarity: number;
}
export interface RepresentationStory {
  verdict: "ready" | "check";
  headline: string;
  detail: string;
  facts: StoryFact[];
  model_id: string;
  model_label: string;
  model_card: string;
  fields: string[];
  n: number;
  dimensions: number;
  seconds: number | null;
  group_check: { variable: string; within: number; across: number } | null;
  picks: Array<{ id: string; text: string; neighbours: Neighbour[] }>;
  map: {
    ids: string[];
    x: number[];
    y: number[];
    texts: string[];
    variables: Array<{
      name: string;
      kind: "categorical" | "numeric";
      values: Array<string | number | null>;
    }>;
  };
  projection_ids: string[];
  methods_text: string;
}
export interface RepresentationComparisonStory {
  verdict: "ready" | "check";
  band: string;
  agreement: number;
  headline: string;
  detail: string;
  facts: StoryFact[];
  names: string[];
  representation_ids: string[];
  differences: Array<{
    id: string;
    text: string;
    shared: number;
    k: number;
    first: string[];
    second: string[];
  }>;
  methods_text: string;
}
export interface ExperimentStory {
  headline: string;
  outcomes: Array<{
    outcome: string;
    child_id: string;
    verdict: ModelingStory["verdict"];
    headline: string;
  }>;
}
