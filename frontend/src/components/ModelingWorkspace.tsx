import { useEffect, useMemo, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type {
  AnalysisRunResponse,
  DatasetReview,
  LayerFamilyInfo,
  ModelingRunSpec,
  ProjectResponse,
  SavedFigureAppearance,
} from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { draftDefaults, type ModelingDraft } from "../workspace/types";

const Plot = createPlotlyComponent(Plotly);
const toggle = (items: string[], value: string, enabled: boolean) =>
  enabled ? [...items, value] : items.filter((item) => item !== value);
const titleFor = (value: string) => value.replaceAll("_", " ");
type ReviewedColumn = DatasetReview["columns"][number];
type OutcomeSuggestion = "classification" | "regression" | "ambiguous";
const numericDtype = (dtype: string) => /(?:int|float|double|decimal|number)/i.test(dtype);
function suggestOutcome(column: ReviewedColumn): OutcomeSuggestion {
  if (
    ["categorical", "group"].includes(column.role) ||
    !numericDtype(column.dtype) ||
    column.unique <= 2
  )
    return "classification";
  if (column.unique <= 10) return "ambiguous";
  return "regression";
}
const parsePositiveNumbers = (value: string, integers = false) =>
  value
    .split(",")
    .map((item) => Number(item.trim()))
    .filter((item) => Number.isFinite(item) && item > 0 && (!integers || Number.isInteger(item)));
const parseDepths = (value: string) =>
  value
    .split(",")
    .map((item) => item.trim().toLowerCase())
    .filter(Boolean)
    .map((item) => (["none", "unlimited", "null"].includes(item) ? null : Number(item)))
    .filter((item): item is number | null => item === null || (Number.isInteger(item) && item > 0));
const gridTokens = (value: string) =>
  value
    .split(",")
    .map((item) => item.trim().toLowerCase())
    .filter(Boolean);
const validPositiveGrid = (value: string, integers = false) =>
  gridTokens(value).length > 0 &&
  gridTokens(value).every(
    (item) =>
      Number.isFinite(Number(item)) &&
      Number(item) > 0 &&
      (!integers || Number.isInteger(Number(item))),
  );
const validDepthGrid = (value: string) =>
  gridTokens(value).length > 0 &&
  gridTokens(value).every(
    (item) =>
      ["none", "unlimited", "null"].includes(item) ||
      (Number.isInteger(Number(item)) && Number(item) > 0),
  );
const unique = <T,>(items: T[]) => [...new Set(items)];

export function ModelingWorkspace({
  source,
  project,
  projectInstanceId,
  onChanged,
  onOpenResult,
}: {
  source: DataSource;
  project: ProjectResponse;
  projectInstanceId: string;
  onChanged: () => Promise<void>;
  onOpenResult?: (id: string) => void;
}) {
  const [review, setReview] = useState<DatasetReview | null>();
  const draft = useActivityDraft(projectInstanceId, "modeling", draftDefaults.modeling);
  const values = { ...draftDefaults.modeling, ...draft.values } as ModelingDraft;
  const {
    purpose,
    outcomes,
    predictors,
    representationId,
    task,
    taskConfirmed,
    estimator,
    scheme,
    folds,
    repeats,
    tune,
    groupColumn,
    innerFolds,
    tuningMetric,
    regularizationGrid,
    forestDepthGrid,
    forestLeafGrid,
    forestTrees,
    pcaGrid,
    selectKGrid,
    featureSelectionMethod,
    seed,
    evaluationMode,
    testFraction,
    testMembershipColumn,
    testMembershipValue,
    primaryMetric,
    permutations,
    exchangeability,
    intervalIterations,
    correction,
    layerFamilyId,
    fixedLayerIndex,
    layerSourceRepresentationId,
    layerPooling,
    layerProfileScope,
  } = values;
  const [outcomeQuery, setOutcomeQuery] = useState("");
  const [predictorQuery, setPredictorQuery] = useState("");
  const [showAllOutcomes, setShowAllOutcomes] = useState(false);
  const [result, setResult] = useState<AnalysisRunResponse>();
  const [selectedOutcome, setSelectedOutcome] = useState("");
  const [panels, setPanels] = useState<string[]>([]);
  const [panelColumns, setPanelColumns] = useState(2);
  const [multipanel, setMultipanel] = useState<AnalysisRunResponse>();
  const [figureBusy, setFigureBusy] = useState(false);
  const [layerBusy, setLayerBusy] = useState(false);
  const [layerFamilies, setLayerFamilies] = useState<LayerFamilyInfo[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    void source
      .loadDatasetReview()
      .then(setReview)
      .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
    void source
      .loadLayerFamilies()
      .then((response) => setLayerFamilies(response?.families ?? []))
      .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
  }, [source]);
  const eligible = useMemo(
    () =>
      review?.columns.filter((item) => !["text", "exclude", "identifier"].includes(item.role)) ??
      [],
    [review],
  );
  const recommendedOutcomes = eligible.filter((item) => item.role === "outcome");
  const targetPool = (
    showAllOutcomes || !recommendedOutcomes.length ? eligible : recommendedOutcomes
  ).filter((item) =>
    `${item.name} ${item.role}`.toLowerCase().includes(outcomeQuery.toLowerCase()),
  );
  const predictorPool = eligible.filter(
    (item) =>
      !outcomes.includes(item.name) &&
      `${item.name} ${item.role}`.toLowerCase().includes(predictorQuery.toLowerCase()),
  );
  const representations = project.objects.filter(
    (item) =>
      item.kind === "representation" &&
      item.analysis_type === "representation" &&
      item.status === "saved",
  );
  const selectedRepresentation = representations.find((item) => item.id === representationId);
  const selectedLayerFamily = layerFamilies.find((item) => item.id === layerFamilyId);
  const selectedFixedLayer = selectedLayerFamily?.layers.find(
    (item) => item.state_index === fixedLayerIndex,
  );
  const groups = eligible.filter((item) => ["group", "categorical"].includes(item.role));
  const grouped = ["group", "stratified_group"].includes(scheme) || Boolean(groupColumn);
  const layerMode = purpose === "layers";
  const compareMode = purpose === "compare";
  const selectedOutcomeColumns = outcomes
    .map((name) => eligible.find((item) => item.name === name))
    .filter((item): item is ReviewedColumn => Boolean(item));
  const suggestions = selectedOutcomeColumns.map((column) => ({
    column,
    suggestion: suggestOutcome(column),
  }));
  const ambiguousOutcomes = suggestions.filter((item) => item.suggestion === "ambiguous");
  const continuousOutcomes = suggestions.filter((item) => item.suggestion === "regression");
  const categoricalOutcomes = suggestions.filter((item) => item.suggestion === "classification");
  const mixedTasks = continuousOutcomes.length > 0 && categoricalOutcomes.length > 0;
  const allowedMetrics =
    task === "regression"
      ? ["mae", "mse", "r2", "pearson", "spearman"]
      : task === "classification"
        ? ["accuracy", "balanced_accuracy", "f1_weighted"]
        : [];
  const regularizationValues = unique(parsePositiveNumbers(regularizationGrid));
  const forestDepthValues = unique(parseDepths(forestDepthGrid));
  const forestLeafValues = unique(parsePositiveNumbers(forestLeafGrid, true));
  const pcaValues = unique(parsePositiveNumbers(pcaGrid, true));
  const selectKValues = unique(parsePositiveNumbers(selectKGrid, true));
  const estimatorCandidates =
    estimator === "forest"
      ? forestDepthValues.length * forestLeafValues.length
      : regularizationValues.length;
  const tuningCandidates =
    estimatorCandidates * Math.max(1, pcaValues.length) * Math.max(1, selectKValues.length);
  const tuningObjectiveOptions =
    task === "regression"
      ? ["r2", "mae", "mse"]
      : task === "classification"
        ? ["balanced_accuracy", "accuracy", "f1_weighted"]
        : [];
  const selectedMetricForTuning =
    tuningMetric === "primary_metric"
      ? primaryMetric ||
        (evaluationMode === "development_holdout"
          ? task === "classification"
            ? "accuracy"
            : "mae"
          : task === "classification"
            ? "balanced_accuracy"
            : "r2")
      : tuningMetric;
  const blockCount = layerMode ? (selectedLayerFamily?.layers.length ?? 0) : compareMode ? 3 : 1;
  const fitsPerOuterPartition =
    2 + blockCount * (tune ? Math.max(1, tuningCandidates) * innerFolds + 1 : 1);
  const estimatedFits =
    outcomes.length * folds * repeats * fitsPerOuterPartition * (1 + permutations);
  const preflight = [
    !outcomes.length ? "Select at least one outcome." : "",
    outcomes.length > 0 && !taskConfirmed
      ? "Confirm how the selected outcome coding should be modeled."
      : "",
    task === "regression" && categoricalOutcomes.some(({ column }) => !numericDtype(column.dtype))
      ? "Regression cannot use a non-numeric outcome; select classification or recode the outcome."
      : "",
    task === "auto" && ambiguousOutcomes.length > 0
      ? "Auto detection is intentionally withheld for ambiguous low-cardinality numeric outcomes."
      : "",
    primaryMetric && !allowedMetrics.includes(primaryMetric)
      ? "The selected primary metric is unavailable for the chosen task."
      : "",
    task === "auto" && primaryMetric
      ? "Use task defaults when outcomes require different task families."
      : "",
    task === "classification" && estimator === "lasso"
      ? "Lasso is a regression estimator; choose logistic/linear, forest, or Linear SVC."
      : "",
    task === "regression" && estimator === "linear_svc"
      ? "Linear SVC is a classification estimator; choose linear/ridge, lasso, or forest."
      : "",
    tune && !layerMode && tuningCandidates < 1
      ? "Enter at least one valid positive tuning candidate."
      : "",
    tune && estimator !== "forest" && !validPositiveGrid(regularizationGrid)
      ? "Enter regularization candidates as comma-separated positive numbers."
      : "",
    tune && estimator === "forest" && !validDepthGrid(forestDepthGrid)
      ? "Enter forest depths as positive integers or 'none', separated by commas."
      : "",
    tune && estimator === "forest" && !validPositiveGrid(forestLeafGrid, true)
      ? "Enter forest leaf sizes as comma-separated positive integers."
      : "",
    tune && pcaGrid.trim() && !validPositiveGrid(pcaGrid, true)
      ? "Enter PCA dimensions as comma-separated positive integers, or leave the field blank."
      : "",
    tune && selectKGrid.trim() && !validPositiveGrid(selectKGrid, true)
      ? "Enter retained-feature counts as comma-separated positive integers, or leave the field blank."
      : "",
    tune &&
    pcaValues.length > 0 &&
    selectKValues.length > 0 &&
    Math.max(...pcaValues) > Math.min(...selectKValues)
      ? "Every PCA dimension candidate must be no larger than every retained-feature candidate in the combined search."
      : "",
    tune && !layerMode && tuningCandidates > 40
      ? "Limit the tuning search to 40 candidate combinations."
      : "",
    tune && tuningMetric === "primary_metric" && ["pearson", "spearman"].includes(primaryMetric)
      ? "Correlation can be reported, but it is not available as a tuning objective. Choose a supported tuning objective."
      : "",
    tune &&
    task !== "auto" &&
    !["primary_metric", "task_default", ...tuningObjectiveOptions].includes(tuningMetric)
      ? "Choose a tuning objective compatible with the outcome task."
      : "",
    ["stratified", "stratified_group"].includes(scheme) && task !== "classification"
      ? "Stratified validation is available only for an explicitly categorical task."
      : "",
    ["group", "stratified_group"].includes(scheme) && !groupColumn
      ? "Choose the unit/group column required by grouped validation."
      : "",
    groupColumn && !["group", "stratified_group"].includes(scheme)
      ? "Choose a grouped validation scheme or clear the unit/group column."
      : "",
    permutations > 0 && !primaryMetric
      ? "Predeclare the primary metric before requesting permutation evidence."
      : "",
    layerMode && !selectedLayerFamily ? "Prepare or select one verified layer family." : "",
    !layerMode && !predictors.length && !representationId && !selectedFixedLayer
      ? "Select variables, a saved representation, or a fixed saved layer as predictors."
      : "",
    compareMode && (!predictors.length || !representationId)
      ? "A predictor-block comparison needs covariates and one saved representation."
      : "",
    testMembershipColumn && predictors.includes(testMembershipColumn)
      ? "The test-membership column cannot also be a predictor."
      : "",
    grouped && permutations > 0
      ? "Permutation evidence is not available for grouped/repeated observations."
      : "",
    permutations > 0 && !exchangeability
      ? "Confirm IID label exchangeability before requesting permutation evidence."
      : "",
    estimatedFits > 4000 ? "The estimated fit count exceeds the local safety limit of 4,000." : "",
  ].filter(Boolean);

  if (review === undefined)
    return (
      <section className="card modeling-workspace">
        <h2>Loading Modeling…</h2>
      </section>
    );
  if (review === null || eligible.length < 2) return null;

  const updatePurpose = (next: ModelingDraft["purpose"]) =>
    draft.update({
      purpose: next,
      ...(next === "layers" ? { estimator: "linear" as const, tune: false } : {}),
    });
  const updateOutcomes = (next: string[]) => {
    const selected = next
      .map((name) => eligible.find((item) => item.name === name))
      .filter((item): item is ReviewedColumn => Boolean(item));
    const nextSuggestions = selected.map(suggestOutcome);
    const ambiguous = nextSuggestions.includes("ambiguous");
    const clear = [...new Set(nextSuggestions.filter((item) => item !== "ambiguous"))];
    const nextTask: ModelingRunSpec["task"] =
      ambiguous || clear.length > 1 ? "auto" : (clear[0] ?? "auto");
    const nextScheme = ["group", "stratified_group"].includes(scheme)
      ? nextTask === "classification"
        ? "stratified_group"
        : "group"
      : nextTask === "classification"
        ? "stratified"
        : "kfold";
    const nextEstimator =
      nextTask === "classification" && estimator === "lasso"
        ? "linear"
        : nextTask === "regression" && estimator === "linear_svc"
          ? "linear"
          : estimator;
    draft.update({
      outcomes: next,
      task: nextTask,
      taskConfirmed: !ambiguous,
      scheme: nextScheme,
      estimator: nextEstimator,
      primaryMetric: "",
    });
  };
  const updateTask = (next: ModelingRunSpec["task"]) => {
    const nextScheme = ["group", "stratified_group"].includes(scheme)
      ? next === "classification"
        ? "stratified_group"
        : "group"
      : next === "classification"
        ? "stratified"
        : "kfold";
    const nextEstimator =
      next === "classification" && estimator === "lasso"
        ? "linear"
        : next === "regression" && estimator === "linear_svc"
          ? "linear"
          : estimator;
    draft.update({
      task: next,
      taskConfirmed: true,
      scheme: nextScheme,
      estimator: nextEstimator,
      primaryMetric: "",
    });
  };
  async function run() {
    setBusy(true);
    setError("");
    setResult(undefined);
    draft.mark("running");
    const representationList = representationId ? [representationId] : [];
    const predictorSets = layerMode
      ? [{ name: "Layer family", variables: [], representations: [] }]
      : compareMode
        ? [
            { name: "Covariates", variables: predictors, representations: [] },
            { name: "Embeddings", variables: [], representations: representationList },
            { name: "Combined", variables: predictors, representations: representationList },
          ]
        : [
            {
              name: representationId && !predictors.length ? "Representation" : "Primary",
              variables: predictors,
              representations: representationList,
            },
          ];
    try {
      const response = await source.runModeling({
        name:
          outcomes.length > 1
            ? `${outcomes.length}-outcome predictive experiment`
            : `${outcomes[0]} predictive experiment`,
        submission_id:
          globalThis.crypto?.randomUUID?.() ?? `modeling-${Date.now()}-${Math.random()}`,
        outcomes,
        predictor_sets: predictorSets,
        task,
        estimator,
        evaluation_mode: evaluationMode,
        validation_scheme: scheme,
        folds,
        repeats,
        inner_folds: innerFolds,
        tune,
        group_column: groupColumn || null,
        scale: true,
        pca_components: null,
        select_k: null,
        seed,
        primary_metric: primaryMetric || null,
        tuning_metric: tuningMetric,
        regularization_values: regularizationValues.length ? regularizationValues : [0.1, 1, 10],
        forest_max_depth: forestDepthValues.length ? forestDepthValues : [null, 5],
        forest_min_samples_leaf: forestLeafValues.length ? forestLeafValues : [1, 5],
        forest_n_estimators: forestTrees,
        pca_component_values: tune ? pcaValues : [],
        select_k_values: tune ? selectKValues : [],
        feature_selection_method: featureSelectionMethod,
        test_fraction: testFraction,
        n_permutations: permutations,
        exchangeability_confirmed: exchangeability,
        test_membership_column: testMembershipColumn || null,
        test_membership_value: testMembershipValue || null,
        interval_iterations: intervalIterations,
        confidence: 0.95,
        correction,
        layer_representation_ids: [],
        layer_family_id: layerMode || selectedFixedLayer ? layerFamilyId || null : null,
        fixed_layer_index: !layerMode && selectedFixedLayer ? selectedFixedLayer.state_index : null,
        layer_profile_scope: layerProfileScope,
        comparison_reference: compareMode ? "Covariates" : null,
        comparison_candidate: compareMode ? "Combined" : null,
        expected_revision: review!.revision,
      });
      if (response) {
        setResult(response);
        setSelectedOutcome(outcomes[0]);
        setPanels([...outcomes]);
        setMultipanel(undefined);
        draft.mark("saved", response.analysis_id ?? undefined);
        await onChanged();
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy(false);
    }
  }

  async function createLayerFamily() {
    if (!layerSourceRepresentationId) return;
    setLayerBusy(true);
    setError("");
    try {
      const sourceRepresentation = representations.find(
        (item) => item.id === layerSourceRepresentationId,
      );
      const response = await source.createLayerFamily({
        source_representation_id: layerSourceRepresentationId,
        name: `${sourceRepresentation?.name ?? "Representation"} · ${layerPooling === "mean" ? "mean-pooled" : "CLS"} layers`,
        pooling: layerPooling,
        batch_size: 16,
        expected_revision: project.revision,
      });
      await onChanged();
      const catalog = await source.loadLayerFamilies();
      setLayerFamilies(catalog?.families ?? []);
      if (response?.analysis_id)
        draft.update({ layerFamilyId: response.analysis_id, fixedLayerIndex: null });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setLayerBusy(false);
    }
  }

  function carryLayer(stateIndex: number) {
    draft.update({
      purpose: "predict",
      layerFamilyId,
      fixedLayerIndex: stateIndex,
      representationId: "",
    });
    setResult(undefined);
    globalThis.scrollTo?.({ top: 0, behavior: "smooth" });
  }

  async function buildMultipanel() {
    if (!result?.analysis_id || !panels.length) return;
    setFigureBusy(true);
    setError("");
    const appearance: SavedFigureAppearance = {
      title: `${panels.length}-outcome predictive overview`,
      x_label: null,
      y_label: null,
      template: "plotly_white",
      show_legend: false,
      height: Math.max(520, Math.ceil(panels.length / panelColumns) * 360),
      font_family: "Arial",
      font_size: 13,
      paper_bgcolor: "white",
      plot_bgcolor: "white",
      show_panel_letters: true,
      horizontal_spacing: 0.1,
      vertical_spacing: 0.14,
    };
    try {
      const response = await source.composeMultipanel(
        `${panels.length}-outcome predictive multipanel`,
        panels.map((outcome) => ({
          analysis_id: result.analysis_id!,
          figure_name: outcome,
          label: outcome,
        })),
        panelColumns,
        appearance,
        multipanel?.project.revision ?? result.project.revision,
      );
      if (response) {
        setMultipanel(response);
        await onChanged();
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setFigureBusy(false);
    }
  }

  const outcomeRecords = result?.tables.outcomes?.records ?? [];
  const profiledLayers = outcomeRecords
    .filter((row) => /^Layer \d+$/.test(String(row.model)))
    .map((row) => ({ ...row, stateIndex: Number(String(row.model).replace("Layer ", "")) }))
    .sort((a, b) => a.stateIndex - b.stateIndex);
  const figure = selectedOutcome ? result?.figures[selectedOutcome] : undefined;
  return (
    <section className="modeling-workspace modeling-config" aria-labelledby="modeling-title">
      <header className="modeling-config-header">
        <div>
          <p className="eyebrow">Modeling · new experiment</p>
          <h1 id="modeling-title">Predictive modeling</h1>
          <p>
            Frame the research question, define the evaluation boundary, then run one immutable
            Python experiment.
          </p>
        </div>
        <span className="draft-status modified">Editable draft</span>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && (
        <div className="operation-status" role="status">
          <strong>Running the declared Python experiment…</strong>
          <span>
            Preprocessing, tuning and scoring are being fitted within their validation boundaries.
            Duplicate submission is disabled. This local request has no safe mid-fit cancellation;
            leaving the view does not promise cancellation, and a completed result remains
            discoverable in the project.
          </span>
        </div>
      )}

      <div className="model-purpose" role="group" aria-label="Research purpose">
        <button
          className={purpose === "predict" ? "active" : ""}
          aria-pressed={purpose === "predict"}
          onClick={() => updatePurpose("predict")}
        >
          <strong>Predict outcome(s)</strong>
          <span>Fit one or more target-specific models</span>
        </button>
        <button
          className={purpose === "layers" ? "active" : ""}
          aria-pressed={purpose === "layers"}
          disabled={!representations.length && !layerFamilies.length}
          onClick={() => updatePurpose("layers")}
        >
          <strong>Profile layers</strong>
          <span>Matched descriptive linear probes</span>
        </button>
        <button
          className={purpose === "compare" ? "active" : ""}
          aria-pressed={purpose === "compare"}
          onClick={() => updatePurpose("compare")}
        >
          <strong>Compare predictor blocks</strong>
          <span>Covariates, embeddings and combined</span>
        </button>
      </div>

      <div className="model-config-layout">
        <div className="model-config-main">
          <section className="model-config-section card" aria-labelledby="question-data-title">
            <div className="model-step-index">1</div>
            <div className="model-section-body">
              <div className="model-section-heading">
                <div>
                  <p className="overline">Research question</p>
                  <h2 id="question-data-title">Question & data</h2>
                  <p>Choose target outcomes and the information available to the model.</p>
                </div>
                <span className="section-state">
                  {outcomes.length} outcome{outcomes.length === 1 ? "" : "s"}
                </span>
              </div>
              <div className="selected-inputs">
                <span>Outcomes</span>
                <div>
                  {outcomes.length ? (
                    outcomes.map((name) => (
                      <button
                        key={name}
                        className="selection-chip"
                        aria-label={`Remove outcome ${name}`}
                        onClick={() => updateOutcomes(outcomes.filter((item) => item !== name))}
                      >
                        {name}
                        <i>×</i>
                      </button>
                    ))
                  ) : (
                    <em>None selected</em>
                  )}
                </div>
              </div>
              <details className="model-picker">
                <summary>Choose outcomes</summary>
                <div className="picker-toolbar">
                  <label>
                    Search targets
                    <input
                      value={outcomeQuery}
                      onChange={(event) => setOutcomeQuery(event.target.value)}
                      placeholder="Name or role…"
                    />
                  </label>
                  {recommendedOutcomes.length > 0 && (
                    <button
                      className="text-button"
                      onClick={() => setShowAllOutcomes((current) => !current)}
                    >
                      {showAllOutcomes ? "Show recommended" : "Show all eligible"}
                    </button>
                  )}
                </div>
                <div className="model-option-list">
                  {targetPool.map((column) => (
                    <label key={column.name}>
                      <input
                        aria-label={`Outcome ${column.name}`}
                        type="checkbox"
                        checked={outcomes.includes(column.name)}
                        disabled={!outcomes.includes(column.name) && outcomes.length >= 6}
                        onChange={(event) =>
                          updateOutcomes(toggle(outcomes, column.name, event.target.checked))
                        }
                      />
                      <span>
                        <strong>{column.name}</strong>
                        <small>
                          {column.role} · {column.unique} observed values · {column.non_missing}{" "}
                          eligible before joint filtering
                        </small>
                      </span>
                    </label>
                  ))}
                </div>
              </details>
              {ambiguousOutcomes.length > 0 && (
                <div className="inline-note warning">
                  <strong>Confirm outcome meaning before modeling.</strong>{" "}
                  {ambiguousOutcomes
                    .map(({ column }) => `${column.name} has ${column.unique} numeric values`)
                    .join("; ")}
                  . That coding could represent categories, an ordinal scale, or a quantitative
                  score; choose classification or regression deliberately below.
                </div>
              )}
              {mixedTasks && task === "auto" && (
                <div className="inline-note">
                  The selected outcomes span categorical and continuous types. NLPsych will use
                  task-specific models, metrics and baselines for each outcome.
                </div>
              )}
              {!layerMode && (
                <>
                  <div className="selected-inputs">
                    <span>Predictors</span>
                    <div>
                      {predictors.map((name) => (
                        <button
                          key={name}
                          className="selection-chip"
                          aria-label={`Remove predictor ${name}`}
                          onClick={() =>
                            draft.update({ predictors: predictors.filter((item) => item !== name) })
                          }
                        >
                          {name}
                          <i>×</i>
                        </button>
                      ))}
                      {selectedRepresentation && (
                        <button
                          className="selection-chip representation"
                          onClick={() => draft.update({ representationId: "" })}
                        >
                          {selectedRepresentation.name}
                          <i>×</i>
                        </button>
                      )}
                      {selectedFixedLayer && (
                        <button
                          className="selection-chip representation"
                          onClick={() => draft.update({ fixedLayerIndex: null })}
                        >
                          {selectedLayerFamily?.name} · {selectedFixedLayer.label}
                          <i>×</i>
                        </button>
                      )}
                      {!predictors.length && !selectedRepresentation && !selectedFixedLayer && (
                        <em>None selected</em>
                      )}
                    </div>
                  </div>
                  <details className="model-picker">
                    <summary>Choose predictor sources</summary>
                    <div className="picker-toolbar">
                      <label>
                        Search variables
                        <input
                          value={predictorQuery}
                          onChange={(event) => setPredictorQuery(event.target.value)}
                          placeholder="Name or role…"
                        />
                      </label>
                    </div>
                    <div className="model-option-list compact">
                      {predictorPool.map((column) => (
                        <label key={column.name}>
                          <input
                            aria-label={`Predictor ${column.name}`}
                            type="checkbox"
                            checked={predictors.includes(column.name)}
                            onChange={(event) =>
                              draft.update({
                                predictors: toggle(predictors, column.name, event.target.checked),
                              })
                            }
                          />
                          <span>
                            <strong>{column.name}</strong>
                            <small>{column.role}</small>
                          </span>
                        </label>
                      ))}
                    </div>
                    <label className="model-field">
                      Saved text representation
                      <select
                        value={representationId}
                        onChange={(event) =>
                          draft.update({
                            representationId: event.target.value,
                            fixedLayerIndex: event.target.value ? null : fixedLayerIndex,
                          })
                        }
                      >
                        <option value="">None</option>
                        {representations.map((item) => (
                          <option key={item.id} value={item.id}>
                            {item.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    {!compareMode && layerFamilies.length > 0 && (
                      <label className="model-field">
                        Fixed layer from a saved family
                        <select
                          value={selectedFixedLayer ? `${layerFamilyId}:${fixedLayerIndex}` : ""}
                          onChange={(event) => {
                            const [familyId, layer] = event.target.value.split(":");
                            draft.update({
                              layerFamilyId: familyId || "",
                              fixedLayerIndex: layer === undefined ? null : Number(layer),
                              representationId: event.target.value ? "" : representationId,
                            });
                          }}
                        >
                          <option value="">None</option>
                          {layerFamilies.flatMap((family) =>
                            family.layers.map((layer) => (
                              <option
                                key={`${family.id}:${layer.state_index}`}
                                value={`${family.id}:${layer.state_index}`}
                              >
                                {family.name} · {layer.label}
                              </option>
                            )),
                          )}
                        </select>
                      </label>
                    )}
                  </details>
                </>
              )}
              {layerMode && (
                <div className="layer-family">
                  <div className="inline-note warning">
                    <strong>Descriptive profiling.</strong> Every state uses the same observations,
                    folds and linear probe. The highest observed score is selection-biased and is
                    not a layer-superiority claim.
                  </div>
                  {layerFamilies.length > 0 && (
                    <div className="model-option-list compact">
                      {layerFamilies.map((family) => (
                        <label key={family.id}>
                          <input
                            type="radio"
                            name="layer-family"
                            checked={layerFamilyId === family.id}
                            onChange={() =>
                              draft.update({ layerFamilyId: family.id, fixedLayerIndex: null })
                            }
                          />
                          <span>
                            <strong>{family.name}</strong>
                            <small>
                              {family.layers.length} states · {family.pooling.toUpperCase()} pooling
                              · {family.strategy} ·{" "}
                              {(family.uncompressed_bytes / 1024 / 1024).toFixed(1)} MiB native
                              tensor
                            </small>
                          </span>
                        </label>
                      ))}
                    </div>
                  )}
                  <details
                    className="model-picker layer-family-builder"
                    open={!layerFamilies.length}
                  >
                    <summary>
                      {layerFamilies.length
                        ? "Prepare another layer family"
                        : "Prepare a layer family from a saved representation"}
                    </summary>
                    <p className="small muted">
                      NLPsych reloads the recorded local encoder, reproduces the source
                      representation’s text-length handling, and stores one portable float32 family.
                      Unsupported encoders are refused before saving.
                    </p>
                    <div className="model-fields">
                      <label>
                        Source representation
                        <select
                          value={layerSourceRepresentationId}
                          onChange={(event) =>
                            draft.update({ layerSourceRepresentationId: event.target.value })
                          }
                        >
                          <option value="">Choose a saved representation</option>
                          {representations.map((item) => (
                            <option key={item.id} value={item.id}>
                              {item.name}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label>
                        Layer pooling
                        <select
                          value={layerPooling}
                          onChange={(event) =>
                            draft.update({ layerPooling: event.target.value as "mean" | "cls" })
                          }
                        >
                          <option value="mean">Attention-mask mean</option>
                          <option value="cls">CLS token</option>
                        </select>
                      </label>
                    </div>
                    <button
                      className="button primary"
                      disabled={layerBusy || !layerSourceRepresentationId}
                      onClick={() => void createLayerFamily()}
                    >
                      {layerBusy
                        ? "Extracting local hidden states…"
                        : "Prepare reusable layer family"}
                    </button>
                  </details>
                </div>
              )}
              {compareMode && (
                <p className="model-context-note">
                  Covariates, embeddings and their combined model use the same eligible observations
                  and evaluation boundary. Combined versus covariates is the predeclared incremental
                  comparison.
                </p>
              )}
            </div>
          </section>

          <section className="model-config-section card" aria-labelledby="evaluation-title">
            <div className="model-step-index">2</div>
            <div className="model-section-body">
              <div className="model-section-heading">
                <div>
                  <p className="overline">Generalization boundary</p>
                  <h2 id="evaluation-title">Evaluation</h2>
                  <p>Define which observations are held away from fitting and tuning.</p>
                </div>
              </div>
              <div className="model-choice" role="group" aria-label="Evaluation design">
                <button
                  className={evaluationMode === "all_data_cv" ? "active" : ""}
                  onClick={() =>
                    draft.update({ evaluationMode: "all_data_cv", intervalIterations: 0 })
                  }
                >
                  <strong>All-data cross-validation</strong>
                  <span>
                    Every eligible observation receives held-out predictions; no final untouched
                    test.
                  </span>
                </button>
                <button
                  className={evaluationMode === "development_holdout" ? "active" : ""}
                  onClick={() => draft.update({ evaluationMode: "development_holdout" })}
                >
                  <strong>Development + protected test</strong>
                  <span>
                    Reserve membership before outcome exclusions, develop without it, then evaluate
                    once.
                  </span>
                </button>
              </div>
              <div className="model-fields">
                <label>
                  Validation scheme
                  <select
                    aria-label="Validation scheme"
                    value={scheme}
                    onChange={(event) =>
                      draft.update({
                        scheme: event.target.value as ModelingRunSpec["validation_scheme"],
                      })
                    }
                  >
                    <option value="kfold">K-fold</option>
                    <option value="stratified">Stratified K-fold</option>
                    <option value="group">Grouped K-fold</option>
                    <option value="stratified_group">Stratified grouped K-fold</option>
                  </select>
                </label>
                <label>
                  Unit/group column
                  <select
                    aria-label="Unit or group column"
                    value={groupColumn}
                    onChange={(event) => draft.update({ groupColumn: event.target.value })}
                  >
                    <option value="">Independent observations</option>
                    {groups.map((item) => (
                      <option key={item.name}>{item.name}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Outer folds
                  <input
                    aria-label="Outer folds"
                    type="number"
                    min="2"
                    max="10"
                    value={folds}
                    onChange={(event) => draft.update({ folds: Number(event.target.value) })}
                  />
                </label>
                <label>
                  {evaluationMode === "development_holdout"
                    ? "Development CV repeats"
                    : "Outer CV repeats"}
                  <input
                    aria-label="Validation repeats"
                    type="number"
                    min="1"
                    max="10"
                    value={repeats}
                    onChange={(event) => draft.update({ repeats: Number(event.target.value) })}
                  />
                </label>
                {evaluationMode === "development_holdout" && (
                  <>
                    <label>
                      Protected test fraction
                      <input
                        aria-label="Protected test fraction"
                        type="number"
                        min=".1"
                        max=".5"
                        step=".05"
                        disabled={Boolean(testMembershipColumn)}
                        value={testFraction}
                        onChange={(event) =>
                          draft.update({ testFraction: Number(event.target.value) })
                        }
                      />
                    </label>
                    <label>
                      Test membership column
                      <select
                        aria-label="Test membership column"
                        value={testMembershipColumn}
                        onChange={(event) =>
                          draft.update({
                            testMembershipColumn: event.target.value,
                            testMembershipValue: "",
                          })
                        }
                      >
                        <option value="">Automatic stable split</option>
                        {review.columns.map((item) => (
                          <option key={item.name}>{item.name}</option>
                        ))}
                      </select>
                    </label>
                    {testMembershipColumn && (
                      <label>
                        Value denoting test
                        <input
                          aria-label="Test membership value"
                          value={testMembershipValue}
                          placeholder="e.g. test or 1"
                          onChange={(event) =>
                            draft.update({ testMembershipValue: event.target.value })
                          }
                        />
                      </label>
                    )}
                    {layerMode && (
                      <label>
                        Layer profile boundary
                        <select
                          aria-label="Layer profile boundary"
                          value={layerProfileScope}
                          onChange={(event) =>
                            draft.update({
                              layerProfileScope: event.target.value as "development" | "test",
                            })
                          }
                        >
                          <option value="development">
                            Development only · keep test untouched
                          </option>
                          <option value="test">Evaluate predefined layers once on test</option>
                        </select>
                      </label>
                    )}
                  </>
                )}
              </div>
              <p className="model-context-note">
                {evaluationMode === "development_holdout"
                  ? `Repeats reshuffle only the development cross-validation used for development summaries${tune ? " and outer tuning assessment" : ""}. The protected test is still evaluated exactly once; repeats do not multiply its sample size or create confidence intervals.`
                  : "Each repeat reshuffles the outer folds so every eligible observation receives one held-out prediction per repeat. Scores are pooled within each repeat and then averaged; repeat variation is descriptive partition sensitivity, not a confidence interval or extra sample size."}
              </p>
            </div>
          </section>

          <section className="model-config-section card" aria-labelledby="training-title">
            <div className="model-step-index">3</div>
            <div className="model-section-body">
              <div className="model-section-heading">
                <div>
                  <p className="overline">Estimator</p>
                  <h2 id="training-title">Model & training</h2>
                  <p>
                    Task defaults follow the selected outcome coding. Recommended settings stay
                    simple; advanced controls expose only validated options for the selected
                    estimator.
                  </p>
                </div>
              </div>
              <div className="model-fields">
                <label>
                  Task
                  <select
                    aria-label="Modeling task"
                    value={task}
                    onChange={(event) => updateTask(event.target.value as ModelingRunSpec["task"])}
                  >
                    <option value="regression">Regression · quantitative outcome</option>
                    <option value="classification">Classification · categorical outcome</option>
                    <option value="auto">Task-specific per outcome</option>
                  </select>
                </label>
                <label>
                  Estimator
                  <select
                    aria-label="Estimator"
                    value={estimator}
                    disabled={layerMode}
                    onChange={(event) =>
                      draft.update({
                        estimator: event.target.value as ModelingRunSpec["estimator"],
                      })
                    }
                  >
                    <option value="linear">Linear / ridge or logistic</option>
                    <option value="lasso">Lasso regression</option>
                    <option value="forest">Random forest</option>
                    <option value="linear_svc">Linear SVC</option>
                  </select>
                </label>
                <label>
                  Primary metric
                  <select
                    aria-label="Primary metric"
                    value={primaryMetric}
                    onChange={(event) => draft.update({ primaryMetric: event.target.value })}
                  >
                    <option value="">
                      {task === "regression"
                        ? evaluationMode === "development_holdout"
                          ? "Default · MAE"
                          : "Default · R²"
                        : task === "classification"
                          ? evaluationMode === "development_holdout"
                            ? "Default · accuracy"
                            : "Default · balanced accuracy"
                          : "Task-specific defaults"}
                    </option>
                    {task === "regression" && (
                      <>
                        <option value="mae">MAE</option>
                        <option value="mse">MSE</option>
                        <option value="r2">R²</option>
                        <option value="pearson">Pearson r</option>
                        <option value="spearman">Spearman r</option>
                      </>
                    )}
                    {task === "classification" && (
                      <>
                        <option value="accuracy">Accuracy</option>
                        <option value="balanced_accuracy">Balanced accuracy</option>
                        <option value="f1_weighted">Weighted F1</option>
                      </>
                    )}
                  </select>
                </label>
              </div>
              <p className="model-context-note">
                {task === "regression"
                  ? "Regression retains mean and median dummy baselines."
                  : task === "classification"
                    ? "Classification retains majority and stratified dummy baselines."
                    : "Each outcome receives its detected task’s metrics and matching dummy baselines."}
              </p>
              {layerMode ? (
                <div className="inline-note">
                  <strong>Matched linear probes.</strong> Layer profiles intentionally keep the
                  estimator and training recipe fixed across states; tuning controls are unavailable
                  here. Carry a chosen layer into direct prediction to configure a separate model.
                </div>
              ) : (
                <>
                  <label className="check model-check">
                    <input
                      type="checkbox"
                      checked={tune}
                      onChange={(event) => draft.update({ tune: event.target.checked })}
                    />
                    <span>
                      <strong>Nested hyperparameter tuning</strong>
                      <small>
                        {tune
                          ? `${tuningCandidates || 0} candidate${tuningCandidates === 1 ? "" : "s"} selected independently inside each outer-training partition.`
                          : "Off: the estimator uses its recorded fixed defaults. Turn on to compare a small grid inside each training partition."}
                      </small>
                    </span>
                  </label>
                  <details className="model-disclosure tuning-disclosure">
                    <summary>Advanced training controls</summary>
                    <div className="advanced-modeling-intro">
                      <p>
                        These controls change the estimator search and fold-local preprocessing.
                        They do not expose arbitrary Python parameters, and they never fit
                        preprocessing on held-out observations.
                      </p>
                      <button
                        type="button"
                        className="button subtle"
                        onClick={() =>
                          draft.update({
                            innerFolds: 3,
                            tuningMetric: "primary_metric",
                            regularizationGrid: "0.1, 1, 10",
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
                          })
                        }
                      >
                        Reset recommended defaults
                      </button>
                    </div>
                    {tune && (
                      <div className="model-fields">
                        <label>
                          Inner tuning folds
                          <input
                            aria-label="Inner tuning folds"
                            type="number"
                            min="2"
                            max="5"
                            value={innerFolds}
                            onChange={(event) =>
                              draft.update({ innerFolds: Number(event.target.value) })
                            }
                          />
                        </label>
                        <label>
                          Tuning objective
                          <select
                            aria-label="Tuning objective"
                            value={tuningMetric}
                            onChange={(event) =>
                              draft.update({
                                tuningMetric: event.target.value as ModelingDraft["tuningMetric"],
                              })
                            }
                          >
                            <option value="primary_metric">
                              Match primary metric · recommended
                            </option>
                            <option value="task_default">
                              Task default · R² / balanced accuracy
                            </option>
                            {tuningObjectiveOptions.map((metric) => (
                              <option key={metric} value={metric}>
                                {titleFor(metric)}
                              </option>
                            ))}
                          </select>
                        </label>
                        {estimator === "forest" ? (
                          <>
                            <label>
                              Maximum depths
                              <input
                                aria-label="Forest maximum depths"
                                value={forestDepthGrid}
                                onChange={(event) =>
                                  draft.update({ forestDepthGrid: event.target.value })
                                }
                                placeholder="none, 5, 10"
                              />
                            </label>
                            <label>
                              Minimum leaf sizes
                              <input
                                aria-label="Forest minimum leaf sizes"
                                value={forestLeafGrid}
                                onChange={(event) =>
                                  draft.update({ forestLeafGrid: event.target.value })
                                }
                                placeholder="1, 5"
                              />
                            </label>
                            <label>
                              Trees per forest
                              <input
                                aria-label="Forest trees"
                                type="number"
                                min="10"
                                max="2000"
                                step="10"
                                value={forestTrees}
                                onChange={(event) =>
                                  draft.update({ forestTrees: Number(event.target.value) })
                                }
                              />
                            </label>
                          </>
                        ) : (
                          <label>
                            {task === "classification"
                              ? "C candidates"
                              : task === "regression"
                                ? "Alpha candidates"
                                : "Alpha / C candidates"}
                            <input
                              aria-label="Regularization candidates"
                              value={regularizationGrid}
                              onChange={(event) =>
                                draft.update({ regularizationGrid: event.target.value })
                              }
                              placeholder="0.1, 1, 10"
                            />
                          </label>
                        )}
                      </div>
                    )}
                    <div className="model-fields advanced-preprocessing">
                      <div className="automatic-scaling-note">
                        <strong>Automatic numeric scaling</strong>
                        <small>
                          Always fitted inside each training partition. It is important for
                          regularized linear models, SVC and PCA, and does not change tree split
                          ordering.
                        </small>
                      </div>
                      {tune && (
                        <>
                          <label>
                            PCA dimension candidates
                            <input
                              aria-label="PCA dimension candidates"
                              value={pcaGrid}
                              onChange={(event) => draft.update({ pcaGrid: event.target.value })}
                              placeholder="Off · or 10, 25, 50"
                            />
                            <small>
                              Each candidate is evaluated inside nested CV; leave blank to skip PCA.
                            </small>
                          </label>
                          <label>
                            Retained-feature candidates
                            <input
                              aria-label="Retained feature candidates"
                              value={selectKGrid}
                              onChange={(event) =>
                                draft.update({ selectKGrid: event.target.value })
                              }
                              placeholder="Off · or 25, 50, 100"
                            />
                            <small>
                              Outcome-guided selection is refitted inside every training partition.
                            </small>
                          </label>
                          <label>
                            Feature selection score
                            <select
                              aria-label="Feature selection score"
                              value={featureSelectionMethod}
                              disabled={!selectKGrid.trim()}
                              onChange={(event) =>
                                draft.update({
                                  featureSelectionMethod: event.target
                                    .value as ModelingDraft["featureSelectionMethod"],
                                })
                              }
                            >
                              <option value="f_test">Univariate F-test</option>
                              <option value="mutual_information">Mutual information</option>
                            </select>
                            <small>
                              F1 is a classification evaluation metric, not a feature selector.
                            </small>
                          </label>
                        </>
                      )}
                      <label>
                        Random seed
                        <input
                          aria-label="Modeling random seed"
                          type="number"
                          min="0"
                          value={seed}
                          onChange={(event) =>
                            draft.update({ seed: Math.max(0, Number(event.target.value)) })
                          }
                        />
                        <small>Controls fold reshuffling and stochastic estimators.</small>
                      </label>
                    </div>
                    {tune && (
                      <p className="model-context-note">
                        <strong>
                          {tuningCandidates} candidate{tuningCandidates === 1 ? "" : "s"}
                        </strong>{" "}
                        × {innerFolds} inner folds per outer-training split. Selection objective:{" "}
                        <strong>{titleFor(selectedMetricForTuning)}</strong>. Fold-specific best
                        parameters and inner scores are saved with the result.
                      </p>
                    )}
                  </details>
                </>
              )}
              <div className="model-method-strip">
                <span>Fold-local imputation</span>
                <span>One-hot encoding inside folds</span>
                <span>Automatic scaling inside folds</span>
                <span>Seed {seed}</span>
                <span>
                  {tune
                    ? `Nested search · ${tuningCandidates} candidates`
                    : "Fixed estimator settings"}
                </span>
              </div>
            </div>
          </section>

          <details className="model-evidence card">
            <summary>
              <span>
                <i>4</i>
                <span>
                  <strong>Statistical evidence</strong>
                  <small>
                    {compareMode
                      ? "Predeclared incremental comparison"
                      : "Optional · off by default"}
                  </small>
                </span>
              </span>
              <b>
                {compareMode || permutations || intervalIterations ? "Configured" : "Not requested"}
              </b>
            </summary>
            <div className="model-evidence-body">
              <p>
                {compareMode
                  ? "Combined versus covariates uses the design-appropriate paired comparison. Overall outcome permutation remains a separate no-predictive-association test."
                  : "Evidence is available only for supported IID designs and a predeclared metric. Overall permutation tests do not test differences between models."}
              </p>
              <div className="model-fields">
                <label>
                  Permutations
                  <input
                    type="number"
                    min="0"
                    max="1000"
                    disabled={grouped || layerMode}
                    value={permutations}
                    onChange={(event) => draft.update({ permutations: Number(event.target.value) })}
                  />
                </label>
                <label>
                  Correction
                  <select
                    value={correction}
                    onChange={(event) =>
                      draft.update({
                        correction: event.target.value as ModelingRunSpec["correction"],
                      })
                    }
                  >
                    <option value="holm">Holm</option>
                    <option value="fdr_bh">Benjamini–Hochberg</option>
                    <option value="none">None</option>
                  </select>
                </label>
                {evaluationMode === "development_holdout" && (
                  <label>
                    Interval draws
                    <input
                      type="number"
                      min="0"
                      max="5000"
                      step="100"
                      disabled={grouped}
                      value={intervalIterations}
                      onChange={(event) =>
                        draft.update({ intervalIterations: Number(event.target.value) })
                      }
                    />
                  </label>
                )}
              </div>
              {permutations > 0 && (
                <label className="check model-check">
                  <input
                    type="checkbox"
                    checked={exchangeability}
                    onChange={(event) => draft.update({ exchangeability: event.target.checked })}
                  />
                  <span>
                    <strong>Confirm IID label exchangeability</strong>
                    <small>Required for the selected unrestricted permutation procedure.</small>
                  </span>
                </label>
              )}
              {grouped && (
                <p className="inline-note">
                  Grouped/repeated-observation permutation and sampling intervals are unavailable
                  because no design-specific routine is validated.
                </p>
              )}
            </div>
          </details>
        </div>

        <aside className="model-recipe card" aria-label="Experiment recipe">
          <div>
            <p className="overline">Experiment recipe</p>
            <h2>
              {outcomes.length
                ? `${outcomes.length} target${outcomes.length === 1 ? "" : "s"}`
                : "Incomplete setup"}
            </h2>
          </div>
          <dl>
            <div>
              <dt>Purpose</dt>
              <dd>
                {purpose === "predict"
                  ? "Predict outcomes"
                  : purpose === "layers"
                    ? "Profile layers"
                    : "Compare blocks"}
              </dd>
            </div>
            <div>
              <dt>Outcomes</dt>
              <dd>{outcomes.length ? outcomes.join(", ") : "Not selected"}</dd>
            </div>
            <div>
              <dt>Task</dt>
              <dd>
                {task === "auto" ? "Task-specific per outcome" : titleFor(task)}
                {taskConfirmed ? " · confirmed" : " · needs confirmation"}
              </dd>
            </div>
            <div>
              <dt>Metric</dt>
              <dd>
                {primaryMetric
                  ? titleFor(primaryMetric)
                  : task === "regression"
                    ? evaluationMode === "development_holdout"
                      ? "MAE default"
                      : "R² default"
                    : task === "classification"
                      ? evaluationMode === "development_holdout"
                        ? "Accuracy default"
                        : "Balanced accuracy default"
                      : "Task-specific defaults"}
              </dd>
            </div>
            <div>
              <dt>Sources</dt>
              <dd>
                {layerMode
                  ? `${selectedLayerFamily?.layers.length ?? 0} model states`
                  : `${predictors.length} variables${selectedRepresentation ? " + representation" : selectedFixedLayer ? ` + ${selectedFixedLayer.label}` : ""}`}
              </dd>
            </div>
            <div>
              <dt>Preprocessing</dt>
              <dd>
                Fold-local imputation + encoding + automatic scaling
                {pcaValues.length ? ` + tuned PCA (${pcaValues.join(", ")})` : ""}
                {selectKValues.length ? ` + tuned SelectK (${selectKValues.join(", ")})` : ""}
              </dd>
            </div>
            <div>
              <dt>Evaluation</dt>
              <dd>
                {evaluationMode === "development_holdout"
                  ? `${Math.round(testFraction * 100)}% protected test · ${repeats} development repeat${repeats === 1 ? "" : "s"}`
                  : `${folds} folds × ${repeats} repeats`}
              </dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>
                {titleFor(estimator)} ·{" "}
                {tune ? `${tuningCandidates} candidates / ${innerFolds} inner folds` : "fixed"}
              </dd>
            </div>
            <div>
              <dt>Baselines</dt>
              <dd>
                {task === "regression"
                  ? "Mean + median"
                  : task === "classification"
                    ? "Majority + stratified"
                    : "Task-specific"}
              </dd>
            </div>
            <div>
              <dt>Evidence</dt>
              <dd>
                {compareMode
                  ? `Incremental comparison${permutations ? ` + ${permutations} permutations` : ""}`
                  : permutations
                    ? `${permutations} permutations`
                    : "Not requested"}
              </dd>
            </div>
            <div>
              <dt>Compute</dt>
              <dd>≈ {estimatedFits.toLocaleString()} fits</dd>
            </div>
          </dl>
          {preflight.length > 0 && (
            <div className="model-preflight" role="status">
              <strong>Resolve before running</strong>
              <ul>
                {preflight.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          )}
          <button
            className="button primary model-run"
            disabled={busy || preflight.length > 0}
            onClick={() => void run()}
          >
            {busy
              ? "Running Python models…"
              : layerMode
                ? "Run descriptive layer profile"
                : "Run experiment"}
          </button>
          <p className="small muted">
            Creates an immutable saved experiment. Draft choices remain editable afterward.
          </p>
        </aside>
      </div>

      {result && (
        <section className="model-run-success card">
          <div>
            <span className="success-mark">✓</span>
            <div>
              <p className="overline">Experiment saved</p>
              <h2>{outcomes.length}-outcome run complete</h2>
              <p>
                Open the canonical saved experiment for predictions, validation, statistical
                evidence and provenance.
              </p>
            </div>
          </div>
          {result.analysis_id && onOpenResult && (
            <button className="button primary" onClick={() => onOpenResult(result.analysis_id!)}>
              Open saved experiment →
            </button>
          )}
          <div className="model-run-preview">
            <div className="model-outcome-list" role="listbox" aria-label="Completed outcomes">
              {outcomes.map((outcome) => {
                const row = outcomeRecords.find(
                  (item) => item.outcome === outcome && !String(item.model).startsWith("Dummy:"),
                );
                return (
                  <button
                    key={outcome}
                    className={selectedOutcome === outcome ? "active" : ""}
                    onClick={() => setSelectedOutcome(outcome)}
                  >
                    <span>
                      <strong>{outcome}</strong>
                      <small>{String(row?.model ?? "Saved result")}</small>
                    </span>
                    <b>
                      {typeof row?.r2 === "number"
                        ? row.r2.toFixed(3)
                        : typeof row?.balanced_accuracy === "number"
                          ? row.balanced_accuracy.toFixed(3)
                          : "Saved"}
                    </b>
                  </button>
                );
              })}
            </div>
            {figure && (
              <Plot
                data={figure.data as never}
                layout={
                  {
                    ...figure.layout,
                    autosize: true,
                    margin: { l: 58, r: 24, t: 52, b: 52 },
                  } as never
                }
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                className="modeling-result-plot"
              />
            )}
          </div>
          {layerMode && profiledLayers.length > 0 && (
            <section className="layer-carry-forward">
              <div>
                <p className="overline">Manual carry-forward</p>
                <h3>Choose a fixed layer for a new prediction</h3>
                <p className="small muted">
                  This records that the layer was selected after inspecting this outcome’s profile.
                  The profile itself is not independent confirmation.
                </p>
              </div>
              <div className="layer-choice-grid">
                {profiledLayers.map((row) => {
                  const record = selectedLayerFamily?.layers.find(
                    (item) => item.state_index === row.stateIndex,
                  );
                  const scoreValue = primaryMetric
                    ? (row as Record<string, unknown>)[primaryMetric]
                    : undefined;
                  const score = typeof scoreValue === "number" ? scoreValue.toFixed(3) : "";
                  return (
                    <button
                      className="button"
                      key={row.stateIndex}
                      onClick={() => carryLayer(row.stateIndex)}
                    >
                      <strong>{record?.label ?? `State ${row.stateIndex}`}</strong>
                      {score && <span>{score}</span>}
                    </button>
                  );
                })}
              </div>
            </section>
          )}
          {outcomes.length > 1 && (
            <details className="model-disclosure">
              <summary>Build a source-linked outcome figure</summary>
              <div className="figure-board">
                <div className="model-fields">
                  <label>
                    Columns
                    <select
                      value={panelColumns}
                      onChange={(event) => setPanelColumns(Number(event.target.value))}
                    >
                      {[1, 2, 3, 4].map((number) => (
                        <option key={number}>{number}</option>
                      ))}
                    </select>
                  </label>
                </div>
                {panels.map((outcome, index) => (
                  <div className="figure-board-row" key={outcome}>
                    <span>
                      <strong>{String.fromCharCode(65 + index)}</strong> · {outcome}
                    </span>
                    <button
                      className="button small"
                      onClick={() =>
                        setPanels((current) => current.filter((item) => item !== outcome))
                      }
                    >
                      Remove
                    </button>
                  </div>
                ))}
                <button
                  className="button primary"
                  disabled={figureBusy || !panels.length}
                  onClick={() => void buildMultipanel()}
                >
                  {figureBusy ? "Composing with Python…" : `Save ${panels.length}-panel figure`}
                </button>
              </div>
            </details>
          )}
          {multipanel?.figures.figure && (
            <Plot
              data={multipanel.figures.figure.data as never}
              layout={{ ...multipanel.figures.figure.layout, autosize: true } as never}
              config={{ responsive: true, displaylogo: false } as never}
              useResizeHandler
              className="modeling-result-plot"
            />
          )}
        </section>
      )}
    </section>
  );
}
