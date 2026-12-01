"""Small, validated JSON contracts shared by the web adapter and fixtures."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Size of the default penalty grids in nlpsych.prediction.workflow (17 half-decade steps).
DEFAULT_PENALTY_CANDIDATES = 17


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextField(ContractModel):
    id: str
    label: str


class ProjectObject(ContractModel):
    id: str
    kind: Literal[
        "dataset",
        "variable",
        "text_field",
        "scale_spec",
        "derived_variable",
        "representation",
        "projection",
        "structure",
        "model_result",
        "figure",
        "report",
    ]
    name: str
    description: str
    status: Literal[
        "source", "derived", "saved", "stale", "prepared_demo", "runtime_limited", "archived"
    ]
    parent_id: str | None = None
    parent_ids: list[str] = Field(default_factory=list)
    search_text: str = ""
    revision: int = 0
    analysis_type: str | None = None
    computation_identity: dict[str, Any] | None = None


class ProjectResponse(ContractModel):
    id: str
    name: str
    description: str
    synthetic: bool
    source_label: str
    default_object_id: str
    text_fields: list[TextField]
    objects: list[ProjectObject]
    revision: int = 0
    data_hash: str = ""
    dataset_name: str = ""
    dirty: bool = False
    workspace: "PortableWorkspaceState | None" = None


class SessionResponse(ContractModel):
    has_project: bool
    project: ProjectResponse | None = None


class ObjectDetailResponse(ContractModel):
    object: ProjectObject
    analysis_type: str
    view: "ObjectViewPayload"
    summary: dict[str, Any] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[ProjectObject] = Field(default_factory=list)
    runtime_limitation: str | None = None


class ObjectMetric(ContractModel):
    label: str
    value: Scalar
    note: str | None = None


class ObjectViewSection(ContractModel):
    title: str
    description: str = ""
    items: list[str] = Field(default_factory=list)


class ObjectTablePreview(ContractModel):
    rows: int
    columns: list[str]
    truncated: bool
    records: list[dict[str, Scalar]] = Field(default_factory=list)


class ObjectViewPayload(ContractModel):
    view_type: Literal[
        "dataset",
        "variable",
        "scale_spec",
        "representation",
        "projection",
        "representation_comparison",
        "prediction_experiment",
        "prediction",
        "scale_scoring",
        "reliability",
        "factor_assessment",
        "efa",
        "structure",
        "fallback",
    ]
    purpose: str
    metrics: list[ObjectMetric] = Field(default_factory=list)
    sections: list[ObjectViewSection] = Field(default_factory=list)
    tables: dict[str, ObjectTablePreview] = Field(default_factory=dict)
    figure: dict[str, Any] | None = None
    figures: dict[str, dict[str, Any]] = Field(default_factory=dict)
    related: list[ProjectObject] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    # Plain-language reading of the result: the answer first, then the checks behind it.
    story: dict[str, Any] | None = None


class ErrorDetail(ContractModel):
    code: str
    message: str
    field_errors: dict[str, str] = Field(default_factory=dict)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(ContractModel):
    error: ErrorDetail


Scalar = str | int | float | bool | None


class Observation(ContractModel):
    id: str
    source_index: str
    texts: dict[str, str]
    metadata: dict[str, Scalar]
    x: float | None = None
    y: float | None = None


class ObservationsResponse(ContractModel):
    project_id: str
    projection_id: str | None = None
    synthetic: bool
    total: int
    filtered_total: int
    distinct_participants: int | None = None
    participant_field: str | None = None
    offset: int
    limit: int
    sort_by: str = ""
    sort_direction: Literal["asc", "desc"] = "asc"
    applied_filters: dict[str, str] = Field(default_factory=dict)
    text_fields: list[TextField]
    observations: list[Observation]


class FigureSpec(ContractModel):
    title: str = Field(default="Narrative semantic map", min_length=1, max_length=120)
    point_size: float = Field(default=11, ge=4, le=18)
    opacity: float = Field(default=0.82, ge=0.3, le=1.0)
    color_by: str = Field(default="group", min_length=1, max_length=120)
    show_labels: bool = False


class FigureProvenance(ContractModel):
    project_id: str
    project_data_hash: str
    source_representation_id: str
    source_projection_id: str
    projection_method: str
    synthetic: bool
    observation_count: int
    presentation_only: bool = True


class FigureResponse(ContractModel):
    id: str
    name: str
    spec: FigureSpec
    figure: dict[str, Any]
    provenance: FigureProvenance


class FigurePreviewRequest(ContractModel):
    figure_id: str
    spec: FigureSpec


class ReproductionResponse(ContractModel):
    figure_id: str
    filename: str
    spec_filename: str
    code: str
    spec: FigureSpec
    source_instructions: str


class HealthResponse(ContractModel):
    status: Literal["ok"] = "ok"
    app: str = "nlpsych-web"
    mode: Literal["local-python"] = "local-python"


class ProjectMutationResponse(ContractModel):
    project: ProjectResponse
    message: str


class ObjectManagementRequest(ContractModel):
    object_id: str = Field(min_length=1, max_length=500)


class ObjectRenameRequest(ObjectManagementRequest):
    name: str = Field(min_length=1, max_length=160)
    expected_revision: int = Field(ge=0)


class ObjectArchiveRequest(ObjectManagementRequest):
    archived: bool
    expected_revision: int = Field(ge=0)


class ObjectDeleteRequest(ObjectManagementRequest):
    expected_revision: int = Field(ge=0)
    confirmation: str = Field(min_length=1, max_length=500)


class ObjectImpactReference(ContractModel):
    id: str
    name: str
    kind: str
    relationship: str
    blocking: bool = True


class ObjectImpactResponse(ContractModel):
    object: ProjectObject
    archived: bool = False
    can_archive: bool = False
    can_rename: bool = False
    can_delete: bool = False
    delete_operation: Literal["delete_result", "remove_derived_variable", "unsupported"] = (
        "unsupported"
    )
    blockers: list[str] = Field(default_factory=list)
    dependents: list[ObjectImpactReference] = Field(default_factory=list)
    affected: list[ObjectImpactReference] = Field(default_factory=list)
    integrity_note: str


class RoleUpdateRequest(ContractModel):
    role: Literal[
        "unknown",
        "text",
        "identifier",
        "group",
        "categorical",
        "continuous",
        "outcome",
        "questionnaire_item",
        "covariate",
        "exclude",
    ]
    expected_revision: int = Field(ge=0)


class AuditReviewRequest(ContractModel):
    status: Literal["Open", "Reviewed—keep as is", "Needs correction", "Not relevant"]
    note: str = Field(default="", max_length=2000)
    fingerprint: str
    expected_revision: int = Field(ge=0)


class ItemFamilyRequest(ContractModel):
    name: str = Field(min_length=1, max_length=120)
    columns: list[str] = Field(min_length=2)
    expected_revision: int = Field(ge=0)


class TextLanguageRequest(ContractModel):
    language: str = Field(min_length=1, max_length=80)
    model: str = Field(default="", max_length=300)
    expected_revision: int = Field(ge=0)


class DatasetReviewResponse(ContractModel):
    project_id: str
    revision: int
    source_data_hash: str
    source_rows: int
    source_columns: int
    working_columns: int
    duplicate_rows: int
    columns: list[dict[str, Any]]
    diagnostics: list[dict[str, Any]]
    item_families: list[dict[str, Any]]
    scale_specs: list[dict[str, Any]]
    numeric_summary: list[dict[str, Any]]
    categorical_summary: list[dict[str, Any]]
    text_descriptives: list[dict[str, Any]] = Field(default_factory=list)
    derived_descriptives: list[dict[str, Any]] = Field(default_factory=list)
    review_status: Literal["open", "complete"] = "open"
    review_completed_at: str = ""
    source_immutable: Literal[True] = True


class DatasetReviewFinishRequest(ContractModel):
    expected_revision: int = Field(ge=0)


class ItemFamilyDecisionRequest(ContractModel):
    decision: Literal["accept", "reject"]
    columns: list[str] = Field(default_factory=list)
    expected_revision: int = Field(ge=0)


class QuickPlotRequest(ContractModel):
    kind: Literal[
        "Histogram",
        "Density",
        "ECDF",
        "Box",
        "Violin",
        "Count",
        "Scatter",
        "Correlation",
        "POS composition",
    ]
    x: str | None = None
    y: str | None = None
    group: str | None = None
    facet: str | None = None
    variables: list[str] = Field(default_factory=list)
    method: Literal["pearson", "spearman"] = "pearson"
    bins: int = Field(default=30, ge=2, le=200)
    bandwidth: Literal["scott", "silverman"] = "scott"
    confidence: float = Field(default=0.95, gt=0, lt=1)
    regression: bool = False
    confidence_interval: bool = False


class QuickPlotSaveRequest(QuickPlotRequest):
    name: str = Field(min_length=1, max_length=160)
    expected_revision: int = Field(ge=0)


class QuickPlotResponse(ContractModel):
    figure: dict[str, Any]
    tables: dict[str, Any]
    diagnostics: list[str]
    inputs: list[str]
    effective_n: int
    temporary: Literal[True] = True
    source_data_hash: str


class ScaleApplyRequest(ContractModel):
    name: str = Field(min_length=1, max_length=120)
    items: list[str] = Field(min_length=1)
    minimum: float = 0
    maximum: float = 4
    item_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    reverse_items: list[str] = Field(default_factory=list)
    scoring: Literal["sum", "mean"] = "mean"
    max_missing_fraction: float = Field(default=0, ge=0, lt=1)
    prorate: bool = False
    subscales: dict[str, list[str]] = Field(default_factory=dict)
    multiplier: float = 1
    offset: float = 0
    expected_revision: int = Field(ge=0)


class ReliabilityRunRequest(ContractModel):
    name: str = Field(default="Reliability analysis", min_length=1, max_length=120)
    items: list[str] = Field(min_length=2)
    scale_name: str | None = None
    omega: bool = False
    omega_if_deleted: bool = False
    expected_revision: int = Field(ge=0)


class FactorRunRequest(ContractModel):
    name: str = Field(default="Exploratory factor analysis", min_length=1, max_length=120)
    items: list[str] = Field(min_length=3)
    operation: Literal["assessment", "fit"] = "assessment"
    correlation: Literal["pearson", "spearman", "heterogeneous", "auto"] = "pearson"
    n_factors: int = Field(default=1, ge=1)
    extraction: Literal["pa", "ml"] = "pa"
    rotation: Literal["none", "varimax", "quartimax", "oblimin"] = "oblimin"
    score_method: Literal["regression", "bartlett", "none"] = "regression"
    parallel_iterations: int = Field(default=100, ge=0, le=2000)
    seed: int = 42
    apply_scores: bool = True
    score_prefix: str = Field(default="efa", min_length=1, max_length=80)
    expected_revision: int = Field(ge=0)


class AnalysisRunResponse(ContractModel):
    project: ProjectResponse
    analysis_id: str | None = None
    analysis_type: str
    results: dict[str, Any]
    diagnostics: list[dict[str, Any]]
    tables: dict[str, Any]
    figures: dict[str, Any] = Field(default_factory=dict)
    created_variables: list[str] = Field(default_factory=list)
    # A plain-language reading of the result, when the analysis has one (scale previews).
    story: dict[str, Any] | None = None


class LanguagePreviewRequest(ContractModel):
    text_fields: list[str] = Field(min_length=1)
    model_id: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", min_length=1, max_length=300
    )
    revision: str | None = Field(default=None, max_length=160)
    local_files_only: Literal[True] = True
    include_provisional_map: bool = True


class LanguageModelInfo(ContractModel):
    id: str
    label: str
    description: str
    group: str
    languages: str
    approx_download_mb: int
    context_limit: int
    embedding_dimension: int
    license: str
    pooling: str
    input_prefix: str
    normalization: str
    model_card_url: str
    dependency_notes: str
    available: bool = True
    deferred_reason: str = ""
    installed: bool


class LanguageModelSuggestion(ContractModel):
    model_id: str
    label: str
    context_limit: int
    approx_download_mb: int
    languages: str
    installed: bool
    fit_fraction: float | None = None
    fit_basis: Literal["cached_tokenizer", "registry_context_only"]


class LanguageModelCatalogResponse(ContractModel):
    models: list[LanguageModelInfo]
    network_used: Literal[False] = False


class LanguageModelLookupRequest(ContractModel):
    reference: str = Field(min_length=3, max_length=300)


class LanguageModelDownloadRequest(ContractModel):
    model_id: str = Field(min_length=1, max_length=300)
    accept_download: Literal[True]


class LanguageModelDownloadResponse(ContractModel):
    model_id: str
    installed: Literal[True] = True


class LanguagePreviewResponse(ContractModel):
    project_id: str
    project_revision: int
    model: dict[str, Any]
    inputs: list[str]
    documents: int
    excluded_text_cells: int
    maximum_length: int
    content_limit: int
    exceeding_fraction: float
    length_variability: dict[str, float | int | bool]
    long_context_suggestion: LanguageModelSuggestion | None = None
    token_table: dict[str, Any]
    cached_representation_id: str | None = None
    provisional_figure: dict[str, Any] | None = None
    provisional_status: Literal["ready", "blocked"] = "blocked"
    provisional_message: str = ""
    provisional_strategy: str | None = None
    network_used: Literal[False] = False


class RepresentationRunRequest(ContractModel):
    strategy: Literal["truncate", "chunk_mean", "chunk_weighted"] = "truncate"
    normalize: bool = True
    acknowledge_truncation: bool = False
    batch_size: int = Field(default=16, ge=1, le=256)
    name: str = Field(default="Text representation", min_length=1, max_length=120)
    expected_revision: int = Field(ge=0)


class ProjectionRunRequest(ContractModel):
    representation_id: str
    name: str = Field(default="Exploratory projection", min_length=1, max_length=120)
    method: Literal["pca", "umap", "tsne"] = "pca"
    dimensions: Literal[2, 3] = 2
    seed: int = 42
    parameters: dict[str, Any] = Field(default_factory=dict)
    n_neighbors: int = Field(default=5, ge=1)
    diagnostic_metric: Literal["cosine", "euclidean"] = "cosine"
    expected_revision: int = Field(ge=0)


class RepresentationComparisonRequest(ContractModel):
    representation_ids: list[str] = Field(min_length=2, max_length=8)
    name: str = Field(default="Representation comparison", min_length=1, max_length=120)
    n_neighbors: int = Field(default=5, ge=1)
    max_samples: int = Field(default=500, ge=3, le=2000)
    seed: int = 42
    expected_revision: int = Field(ge=0)


class StructureRunRequest(ContractModel):
    representation_id: str
    name: str = Field(default="Topic discovery", min_length=1, max_length=120)
    cluster_reduce_method: Literal["pca", "umap"] = "umap"
    cluster_reduce_n_components: int = Field(default=5, ge=1)
    umap_n_neighbors: int = Field(default=15, ge=2)
    umap_min_dist: float = Field(default=0, ge=0, le=1)
    umap_metric: Literal["cosine", "euclidean"] = "cosine"
    # None: 2% of documents, kept between 5 and 50 (see structure.topic_model).
    hdbscan_min_cluster_size: int | None = Field(default=None, ge=2)
    hdbscan_min_samples: int | None = Field(default=None, ge=1)
    top_n_words: int = Field(default=10, ge=2, le=50)
    ngram_range: tuple[int, int] = (1, 2)
    # auto: English stop words unless the text columns are known to be in another language.
    vectorizer_stop_words: Literal["auto", "english"] | None = "auto"
    vectorizer_min_df: int | None = Field(default=None, ge=1)
    vectorizer_max_df: float | None = Field(default=None, gt=0, le=1)
    vectorizer_strip_accents: Literal["unicode", "ascii"] | None = "unicode"
    reduce_frequent_words: bool = True
    calculate_probabilities: bool = True
    random_state: int = Field(default=42, ge=0)
    expected_revision: int = Field(ge=0)


class StructureSearchRequest(StructureRunRequest):
    """Compare candidate smallest-topic sizes across seeds (see nlpsych.structure.search)."""

    name: str = Field(default="Topic solution search", min_length=1, max_length=120)
    # None: about six sizes around the automatic default.
    min_cluster_sizes: list[int] | None = Field(default=None, min_length=1, max_length=10)
    seeds: list[int] = Field(default_factory=lambda: [42, 43, 44], min_length=2, max_length=5)


class TopicMaterializeRequest(ContractModel):
    prefix: str = Field(min_length=1, max_length=100)
    include_details: bool = True
    replace: bool = False
    expected_revision: int = Field(ge=0)


class StructureRuntimeResponse(ContractModel):
    bertopic_available: bool
    hdbscan_available: bool
    umap_available: bool
    pca_available: bool = True
    versions: dict[str, str | None] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)
    local_only: bool = True


class StructurePlotRequest(ContractModel):
    plot_type: Literal[
        "barchart", "intertopic_map", "heatmap", "hierarchy", "term_rank", "documents"
    ]
    topics: list[int] = Field(default_factory=list, max_length=50)
    top_n_topics: int | None = Field(default=None, ge=1, le=50)
    n_words: int = Field(default=10, ge=2, le=50)
    expected_revision: int = Field(ge=0)


class TopicAnnotationRequest(ContractModel):
    topic_id: int = Field(ge=-1)
    label: str = Field(default="", max_length=120)
    note: str = Field(default="", max_length=2000)
    expected_revision: int = Field(ge=0)


class StructureComparisonRequest(ContractModel):
    reference_id: str = Field(min_length=1, max_length=100)
    candidate_id: str = Field(min_length=1, max_length=100)
    name: str = Field(default="Topic solution comparison", min_length=1, max_length=120)
    minimum_jaccard: float = Field(default=0, ge=0, le=1)
    expected_revision: int = Field(ge=0)


class StructureStabilityRequest(ContractModel):
    analysis_id: str = Field(min_length=1, max_length=100)
    name: str = Field(default="Topic stability assessment", min_length=1, max_length=120)
    reruns: list[dict[str, Any]] = Field(min_length=1, max_length=8)
    max_embedding_bytes: int = Field(
        default=256 * 1024 * 1024, ge=1024 * 1024, le=1024 * 1024 * 1024
    )
    expected_revision: int = Field(ge=0)


class PredictorSetRequest(ContractModel):
    name: str = Field(min_length=1, max_length=80)
    variables: list[str] = Field(default_factory=list)
    representations: list[str] = Field(default_factory=list)
    sources: dict[str, list[str]] = Field(default_factory=dict)


class ModelingRunRequest(ContractModel):
    name: str = Field(default="Predictive experiment", min_length=1, max_length=120)
    submission_id: str = Field(min_length=8, max_length=120)
    outcomes: list[str] = Field(min_length=1, max_length=6)
    predictor_sets: list[PredictorSetRequest] = Field(min_length=1, max_length=4)
    task: Literal["auto", "regression", "classification"] = "auto"
    evaluation_mode: Literal["all_data_cv", "development_holdout"] = "all_data_cv"
    estimator: Literal["linear", "lasso", "forest", "linear_svc"] = "linear"
    validation_scheme: Literal["kfold", "stratified", "group", "stratified_group"] = "kfold"
    folds: int = Field(default=5, ge=2, le=10)
    repeats: int = Field(default=5, ge=1, le=10)
    inner_folds: int = Field(default=3, ge=2, le=5)
    tune: bool = True
    tuning_metric: Literal[
        "primary_metric",
        "task_default",
        "r2",
        "mae",
        "mse",
        "balanced_accuracy",
        "accuracy",
        "f1_weighted",
    ] = "primary_metric"
    # None means the estimator's own wide default grid (see nlpsych.prediction.workflow).
    regularization_values: list[float] | None = Field(default=None, min_length=1, max_length=25)
    forest_max_depth: list[int | None] = Field(
        default_factory=lambda: [None, 5], min_length=1, max_length=8
    )
    forest_min_samples_leaf: list[int] = Field(
        default_factory=lambda: [1, 5], min_length=1, max_length=8
    )
    forest_n_estimators: int = Field(default=100, ge=10, le=2000)
    pca_component_values: list[int] = Field(default_factory=list, max_length=10)
    select_k_values: list[int] = Field(default_factory=list, max_length=10)
    feature_selection_method: Literal["f_test", "mutual_information"] = "f_test"
    group_column: str | None = None
    scale: bool = True
    pca_components: int | None = Field(default=None, ge=1)
    select_k: int | None = Field(default=None, ge=1)
    seed: int = Field(default=42, ge=0)
    primary_metric: str | None = Field(default=None, max_length=80)
    test_fraction: float = Field(default=0.2, ge=0.1, le=0.5)
    test_membership_column: str | None = Field(default=None, max_length=160)
    test_membership_value: str | None = Field(default=None, max_length=240)
    n_permutations: int = Field(default=0, ge=0, le=1000)
    # unrestricted: rows are exchangeable. group_level: each group's outcomes move together as a
    # block to another group with the same number of rows (one score per participant, or
    # repeated measures whose outcome changes by occasion).
    permutation_scheme: Literal["unrestricted", "group_level"] = "unrestricted"
    exchangeability_confirmed: bool = False
    interval_iterations: int = Field(default=0, ge=0, le=5000)
    confidence: float = Field(default=0.95, gt=0.5, lt=1)
    correction: Literal["none", "holm", "fdr_bh"] = "holm"
    comparison_reference: str | None = Field(default=None, max_length=80)
    comparison_candidate: str | None = Field(default=None, max_length=80)
    expected_revision: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_training_controls(self):
        if any(
            not math.isfinite(value) or value <= 0 for value in self.regularization_values or []
        ):
            raise ValueError("Regularization candidates must be finite positive numbers.")
        if any(value is not None and value <= 0 for value in self.forest_max_depth):
            raise ValueError("Forest depths must be positive integers or null for unlimited depth.")
        if any(value <= 0 for value in self.forest_min_samples_leaf):
            raise ValueError("Forest minimum leaf sizes must be positive integers.")
        if any(value <= 0 for value in [*self.pca_component_values, *self.select_k_values]):
            raise ValueError(
                "PCA dimensions and retained-feature candidates must be positive integers."
            )
        if (
            self.pca_component_values
            and self.select_k_values
            and max(self.pca_component_values) > min(self.select_k_values)
        ):
            raise ValueError(
                "Every PCA dimension candidate must be no larger than every retained-feature candidate."
            )
        estimator_candidates = (
            len(self.forest_max_depth) * len(self.forest_min_samples_leaf)
            if self.estimator == "forest"
            else len(self.regularization_values or [None] * DEFAULT_PENALTY_CANDIDATES)
        )
        candidates = (
            estimator_candidates
            * max(1, len(self.pca_component_values))
            * max(1, len(self.select_k_values))
        )
        if candidates > 60:
            raise ValueError("Limit the tuning grid to 60 candidates per model.")
        return self


class FigureNote(ContractModel):
    """Text placed on a figure: x and y run from 0 (left, bottom) to 1 (right, top) of a panel."""

    text: str = Field(min_length=1, max_length=300)
    x: float = Field(default=0.98, ge=-0.2, le=1.2)
    y: float = Field(default=0.02, ge=-0.2, le=1.2)
    size: int = Field(default=12, ge=6, le=40)
    color: str = Field(default="#333333", pattern=r"^#[0-9a-fA-F]{6}$")
    panel: int = Field(default=1, ge=1, le=12)


class SavedFigureAppearance(ContractModel):
    title: str = Field(default="", max_length=160)
    subtitle: str = Field(default="", max_length=240)
    x_label: str | None = Field(default=None, max_length=120)
    y_label: str | None = Field(default=None, max_length=120)
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    x_tick_format: str = Field(default="", max_length=40)
    y_tick_format: str = Field(default="", max_length=40)
    template: Literal["plotly_white", "plotly_dark", "simple_white"] = "plotly_white"
    show_legend: bool = True
    legend_position: Literal["top", "right", "bottom", "none"] = "top"
    legend_title: str = Field(default="", max_length=80)
    width: int | None = Field(default=None, ge=480, le=3200)
    height: int = Field(default=520, ge=300, le=1800)
    font_family: Literal["Arial", "Helvetica", "Times New Roman", "Courier New"] = "Arial"
    font_size: int = Field(default=14, ge=8, le=28)
    paper_bgcolor: str = Field(default="white", max_length=40)
    plot_bgcolor: str = Field(default="white", max_length=40)
    show_grid: bool = True
    margin_left: int = Field(default=58, ge=0, le=300)
    margin_right: int = Field(default=32, ge=0, le=300)
    margin_top: int = Field(default=82, ge=0, le=300)
    margin_bottom: int = Field(default=56, ge=0, le=300)
    marker_size: float | None = Field(default=None, ge=2, le=40)
    marker_opacity: float | None = Field(default=None, ge=0.05, le=1)
    marker_symbol: Literal["circle", "square", "diamond", "cross", "triangle-up"] | None = None
    line_width: float | None = Field(default=None, ge=0, le=12)
    categorical_palette: (
        Literal[
            "brand", "plotly", "safe", "pastel", "okabe_ito", "tableau", "viridis", "greys", "dark"
        ]
        | None
    ) = None
    custom_colors: list[Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]] = Field(
        default_factory=list, max_length=12
    )
    continuous_scale: (
        Literal[
            "Viridis",
            "Cividis",
            "Plasma",
            "Magma",
            "Inferno",
            "Turbo",
            "RdBu",
            "RdYlBu",
            "Spectral",
            "Blues",
            "Greys",
        ]
        | None
    ) = None
    color_by: str | None = Field(default=None, max_length=120)
    show_labels: bool = False
    annotation_text: str = Field(default="", max_length=300)
    notes: list[FigureNote] = Field(default_factory=list, max_length=12)
    sanitize_hover: bool = False
    show_panel_letters: bool = True
    horizontal_spacing: float = Field(default=0.10, ge=0.02, le=0.3)
    vertical_spacing: float = Field(default=0.14, ge=0.02, le=0.3)


class SavedFigureGetRequest(ContractModel):
    object_id: str = Field(min_length=1, max_length=400)


class SavedFigurePreviewRequest(SavedFigureGetRequest):
    appearance: SavedFigureAppearance


class SavedFigureRevisionRequest(SavedFigurePreviewRequest):
    name: str = Field(min_length=1, max_length=120)
    expected_revision: int = Field(ge=0)
    intentional_fork: bool = False


class SavedFigureExportRequest(SavedFigureGetRequest):
    appearance: SavedFigureAppearance | None = None


class FigureSourceRequest(ContractModel):
    analysis_id: str = Field(min_length=1, max_length=100)
    figure_name: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=1, max_length=120)


class MultipanelFigureRequest(ContractModel):
    name: str = Field(min_length=1, max_length=120)
    sources: list[FigureSourceRequest] = Field(min_length=1, max_length=12)
    columns: int = Field(default=2, ge=1, le=4)
    appearance: SavedFigureAppearance
    expected_revision: int = Field(ge=0)


class FigureGalleryEntry(ContractModel):
    object_id: str
    name: str
    source_id: str
    source_name: str
    area: str
    group: Literal["yours", "results"]
    analysis_type: str


class FigureGalleryResponse(ContractModel):
    entries: list[FigureGalleryEntry]


class SavedFigureResponse(ContractModel):
    object_id: str
    analysis_id: str
    figure_name: str
    name: str
    figure: dict[str, Any]
    appearance: dict[str, Any]
    provenance: dict[str, Any]
    reproduction_code: str


class ReportBlock(ContractModel):
    id: str = Field(min_length=1, max_length=400)
    kind: Literal[
        "analysis", "figure", "table", "appendix", "researcher_text", "technical_note", "section"
    ]
    source_id: str = Field(min_length=1, max_length=100)
    figure_name: str | None = Field(default=None, max_length=160)
    placement: Literal["main", "appendix"] = "main"
    visible: bool = True
    title: str = Field(default="", max_length=180)
    caption: str = Field(default="", max_length=2000)
    source_revision: int | None = Field(default=None, ge=1)
    revision_root_id: str | None = Field(default=None, max_length=100)
    source_fingerprint: str | None = Field(default=None, max_length=128)
    source_status: Literal["pinned", "newer_revision_available", "missing"] = "pinned"
    newer_source_id: str | None = Field(default=None, max_length=100)


class ReportCreateRequest(ContractModel):
    name: str = Field(default="Research report", min_length=1, max_length=120)
    analysis_ids: list[str] = Field(min_length=1, max_length=40)
    researcher_note: str = Field(default="", max_length=5000)
    expected_revision: int = Field(ge=0)


class ReportGetRequest(ContractModel):
    report_id: str = Field(min_length=1, max_length=100)


class ReportRevisionRequest(ReportGetRequest):
    name: str = Field(min_length=1, max_length=120)
    blocks: list[ReportBlock] = Field(min_length=1, max_length=200)
    researcher_note: str = Field(default="", max_length=5000)
    expected_revision: int = Field(ge=0)


class ReportParagraphEditRequest(ReportGetRequest):
    paragraph_id: str = Field(min_length=1, max_length=200)
    text: str | None = Field(default=None, max_length=8000)
    generated: str = Field(default="", max_length=8000)
    expected_revision: int = Field(ge=0)


class ReportPreviewRequest(ReportGetRequest):
    blocks: list[ReportBlock] = Field(min_length=1, max_length=200)
    researcher_note: str = Field(default="", max_length=5000)


class ReportExportRequest(ReportGetRequest):
    """Export a report on its own (HTML or Markdown). The full project, report included, is
    exported as a .nlpsych file instead."""


class ReportResponse(ContractModel):
    report_id: str
    name: str
    report_revision: int
    project_revision: int
    analysis_ids: list[str]
    blocks: list[ReportBlock]
    researcher_note: str
    html: str
    markdown: str
    disclosure: dict[str, Any]
    eligible_analyses: list[dict[str, Any]]
    draft: dict[str, Any] = Field(default_factory=dict)


PortableDraftStatus = Literal["pristine", "modified", "running", "saved", "error"]


class PortableWorkspaceLocation(ContractModel):
    kind: Literal["explore", "catalog", "activity", "variables", "savedObject", "figure", "report"]
    object_id: str | None = Field(default=None, max_length=400)
    activity_id: (
        Literal["data-review", "measures", "language", "structure", "modeling", "figures", "report"]
        | None
    ) = None

    @model_validator(mode="after")
    def validate_target(self):
        if self.kind == "activity" and self.activity_id is None:
            raise ValueError("Activity workspace locations require activity_id.")
        if self.kind in {"explore", "savedObject", "figure"} and not self.object_id:
            raise ValueError("Object workspace locations require object_id.")
        return self


class PortableWorkspacePanel(ContractModel):
    id: str = Field(min_length=1, max_length=500)
    location: PortableWorkspaceLocation
    collapsed: bool = False
    enlarged: bool = False
    display_title: str | None = Field(default=None, max_length=180)


class PortableWorkspaceComposition(ContractModel):
    panels: list[PortableWorkspacePanel] = Field(default_factory=list, max_length=100)
    active_panel_id: str | None = Field(default=None, max_length=500)


class PortableAreaStacks(ContractModel):
    active_area: Literal[
        "working-data",
        "language",
        "structure",
        "measures",
        "modeling",
        "figures",
        "reports",
        "library",
    ] = "working-data"
    stacks: dict[
        Literal[
            "working-data", "language", "structure", "measures", "modeling", "figures", "reports"
        ],
        PortableWorkspaceComposition,
    ]


class PortableSubscale(ContractModel):
    name: str = Field(max_length=120)
    items: list[str] = Field(default_factory=list, max_length=500)


class PortableMeasuresValues(ContractModel):
    selected: list[str] = Field(default_factory=list, max_length=500)
    reverse: list[str] = Field(default_factory=list, max_length=500)
    scaleName: str = Field(default="questionnaire_score", max_length=160)
    minimum: float = 1
    maximum: float = 5
    scoring: Literal["mean", "sum"] = "mean"
    missing: float = Field(default=0.25, ge=0, lt=1)
    prorate: bool = False
    omega: bool = False
    correlation: Literal["pearson", "spearman", "heterogeneous", "auto"] = "pearson"
    factors: int = Field(default=1, ge=1, le=500)
    mode: Literal["score", "factor", "reliability"] = "score"
    itemRanges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    subscales: list[PortableSubscale] = Field(default_factory=list, max_length=100)
    multiplier: float = 1
    offset: float = 0
    extraction: Literal["pa", "ml"] = "pa"
    rotation: Literal["none", "varimax", "quartimax", "oblimin"] = "oblimin"
    scoreMethod: Literal["regression", "bartlett", "none"] = "regression"
    applyFactorScores: bool = True
    factorPrefix: str = Field(default="efa", max_length=120)


class PortableLanguageValues(ContractModel):
    fields: list[str] = Field(default_factory=list, max_length=50)
    modelId: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", max_length=300)
    strategy: Literal["truncate", "chunk_mean", "chunk_weighted"] = "truncate"
    lengthMode: Literal["automatic", "preserve", "beginning", "equal_chunks"] | None = None
    normalize: bool = True
    acknowledge: bool = False
    method: Literal["pca", "umap", "tsne"] = "pca"


class PortableStructureValues(ContractModel):
    mode: Literal["discover", "compare", "stability"] = "discover"
    representationId: str = Field(default="", max_length=100)
    referenceId: str = Field(default="", max_length=100)
    candidateId: str = Field(default="", max_length=100)
    reducer: Literal["pca", "umap"] = "umap"
    dimensions: int = Field(default=5, ge=1, le=500)
    neighbors: int = Field(default=15, ge=2, le=1000)
    minDist: float = Field(default=0, ge=0, le=1)
    minClusterSize: int | None = Field(default=None, ge=2)
    minSamples: int | None = Field(default=None, ge=1)
    topWords: int = Field(default=10, ge=1, le=100)
    ngramMax: Literal[1, 2, 3] = 2
    minDf: float | None = Field(default=None, ge=0)
    maxDf: float | None = Field(default=None, gt=0, le=1)
    stopWords: bool = True
    reduceFrequent: bool = True
    seed: int = Field(default=42, ge=0)


class PortableFeatureSet(ContractModel):
    name: str = Field(min_length=1, max_length=80)
    covariates: bool = False
    representationId: str = Field(default="", max_length=100)


class PortableModelingValues(ContractModel):
    purpose: Literal["predict", "compare"] = "predict"
    outcomes: list[str] = Field(default_factory=list, max_length=100)
    predictors: list[str] = Field(default_factory=list, max_length=1000)
    representationId: str = Field(default="", max_length=100)
    incremental: bool = False
    task: Literal["auto", "regression", "classification"] = "auto"
    estimator: Literal["linear", "lasso", "forest", "linear_svc"] = "linear"
    taskConfirmed: bool = False
    scheme: Literal["kfold", "stratified", "group", "stratified_group"] = "kfold"
    folds: int = Field(default=5, ge=2, le=50)
    repeats: int = Field(default=5, ge=1, le=100)
    tune: bool = True
    innerFolds: int = Field(default=3, ge=2, le=5)
    tuningMetric: Literal[
        "primary_metric",
        "task_default",
        "r2",
        "mae",
        "mse",
        "balanced_accuracy",
        "accuracy",
        "f1_weighted",
    ] = "primary_metric"
    regularizationGrid: str = Field(default="", max_length=240)
    forestDepthGrid: str = Field(default="none, 5", max_length=240)
    forestLeafGrid: str = Field(default="1, 5", max_length=240)
    forestTrees: int = Field(default=100, ge=10, le=2000)
    scale: bool = True
    pcaComponents: int | None = Field(default=None, ge=1)
    selectK: int | None = Field(default=None, ge=1)
    pcaGrid: str = Field(default="", max_length=240)
    selectKGrid: str = Field(default="", max_length=240)
    featureSelectionMethod: Literal["f_test", "mutual_information"] = "f_test"
    seed: int = Field(default=42, ge=0)
    groupColumn: str = Field(default="", max_length=160)
    evaluationMode: Literal["all_data_cv", "development_holdout"] = "all_data_cv"
    testFraction: float = Field(default=0.2, ge=0.1, le=0.5)
    testMembershipColumn: str = Field(default="", max_length=160)
    testMembershipValue: str = Field(default="", max_length=240)
    primaryMetric: str = Field(default="", max_length=80)
    permutations: int = Field(default=200, ge=0, le=1000)
    permutationScheme: Literal["unrestricted", "group_level"] = "unrestricted"
    exchangeability: bool = True
    intervalIterations: int = Field(default=2000, ge=0, le=5000)
    correction: Literal["none", "holm", "fdr_bh"] = "holm"
    compareSets: list[PortableFeatureSet] = Field(default_factory=list, max_length=4)
    comparisonReference: str = Field(default="", max_length=80)
    comparisonCandidate: str = Field(default="", max_length=80)

    @model_validator(mode="before")
    @classmethod
    def drop_removed_layer_fields(cls, data):
        # Layer-wise profiling was removed in 2.0.0a1; older archives may still carry its draft fields.
        if isinstance(data, dict):
            data = {
                key: value
                for key, value in data.items()
                if key not in {"layerRepresentationIds", "layerProfileScope"}
            }
            if data.get("purpose") == "layers":
                data["purpose"] = "predict"
        return data


class PortableDraftBase(ContractModel):
    status: PortableDraftStatus = "modified"
    updated_at: str = Field(default="", max_length=80)
    saved_result_id: str | None = Field(default=None, max_length=100)

    @field_validator("status", mode="before")
    @classmethod
    def normalize_running(cls, value):
        return "modified" if value == "running" else value


class PortableMeasuresDraft(PortableDraftBase):
    values: PortableMeasuresValues


class PortableLanguageDraft(PortableDraftBase):
    values: PortableLanguageValues


class PortableStructureDraft(PortableDraftBase):
    values: PortableStructureValues


class PortableModelingDraft(PortableDraftBase):
    values: PortableModelingValues


class PortableActivityDrafts(ContractModel):
    measures: PortableMeasuresDraft | None = None
    language: PortableLanguageDraft | None = None
    structure: PortableStructureDraft | None = None
    modeling: PortableModelingDraft | None = None


class PortableExplorerState(ContractModel):
    active_object: str | None = Field(default=None, max_length=400)
    selected_id: str = Field(default="", max_length=400)
    text_field: str = Field(default="", max_length=240)
    filter: str = Field(default="", max_length=1000)
    view: Literal["table", "map", "split"] = "split"
    inspector_open: bool = True
    browser_open: bool = True
    sort_by: str = Field(default="", max_length=240)
    sort_direction: Literal["asc", "desc"] = "asc"
    group_column: str = Field(default="", max_length=240)
    group_value: str = Field(default="", max_length=500)
    time_column: str = Field(default="", max_length=240)
    time_value: str = Field(default="", max_length=500)
    eligibility_column: str = Field(default="", max_length=240)
    eligibility_value: str = Field(default="", max_length=500)


class PortableReportDraft(ContractModel):
    selected: list[str] = Field(default_factory=list, max_length=100)
    blocks: list[ReportBlock] = Field(default_factory=list, max_length=200)
    note: str = Field(default="", max_length=5000)
    name: str = Field(default="Research report", max_length=120)
    report_id: str | None = Field(default=None, max_length=100)

    @model_validator(mode="before")
    @classmethod
    def drop_removed_bundle_options(cls, data):
        # The separate reproducibility ZIP (and its data toggles) was replaced by the .nlpsych file.
        if isinstance(data, dict):
            data = {k: v for k, v in data.items() if k not in {"include_data", "omit_sensitive"}}
        return data


class PortableFigureDraft(ContractModel):
    selected_id: str = Field(default="", max_length=400)
    appearance: SavedFigureAppearance | None = None
    name: str = Field(default="Figure revision", max_length=120)
    mode: Literal["single", "multipanel"] = "single"
    panels: list[FigureSourceRequest] = Field(default_factory=list, max_length=12)
    columns: int = Field(default=2, ge=1, le=4)
    multi_name: str = Field(default="Publication multipanel", max_length=120)
    intentional_fork: bool = False


class PortableEditorDrafts(ContractModel):
    reports: dict[str, PortableReportDraft] = Field(default_factory=dict)
    figures: dict[str, PortableFigureDraft] = Field(default_factory=dict)


class PortableWorkspaceState(ContractModel):
    version: Literal[1] = 1
    workspace_id: str = Field(min_length=8, max_length=100, pattern=r"^[A-Za-z0-9._:-]+$")
    area_stacks: PortableAreaStacks
    explorer: PortableExplorerState = Field(default_factory=PortableExplorerState)
    drafts: PortableActivityDrafts = Field(default_factory=PortableActivityDrafts)
    editors: PortableEditorDrafts = Field(default_factory=PortableEditorDrafts)


class PortableArchiveExportRequest(ContractModel):
    workspace: PortableWorkspaceState


class ArchiveMetadata(ContractModel):
    filename: str
    data_hash: str
    revision: int


ProjectResponse.model_rebuild()
