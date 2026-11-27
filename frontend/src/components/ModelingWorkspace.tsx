import { useEffect, useMemo, useRef, useState } from "react";
import { useJobStep } from "../workspace/JobStore";
import type { DataSource } from "../services/dataSource";
import type { DatasetReview, ModelingRunSpec, ProjectResponse } from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { featureSetPresets, featureSetProblems, ModelingFeatureSets } from "./ModelingFeatureSets";
import {
  inferencePlan,
  ModelingInferencePlan,
  permutationSchemeFor,
} from "./ModelingInferencePlan";
import { draftDefaults, type ModelingDraft } from "../workspace/types";

const toggle = (items: string[], value: string, enabled: boolean) =>
  enabled ? [...items, value] : items.filter((item) => item !== value);
const titleFor = (value: string) => value.replaceAll("_", " ");
const ESTIMATOR_LABELS: Record<string, string> = {
  linear: "Ridge / logistic regression",
  lasso: "Lasso",
  forest: "Random forest",
  linear_svc: "Linear support vector machine",
};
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
// Keep in sync with nlpsych_web/contracts.py and nlpsych_web/service/modeling.py.
const DEFAULT_PENALTY_CANDIDATES = 17;
const MAX_ESTIMATED_FITS = 250_000;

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
    compareSets,
  } = values;
  const [outcomeQuery, setOutcomeQuery] = useState("");
  // Open while nothing is chosen; then it stays however the user left it, so several outcomes
  // can be picked in a row.
  const [outcomePickerOpen, setOutcomePickerOpen] = useState(() => !outcomes.length);
  const [predictorQuery, setPredictorQuery] = useState("");
  const [showAllOutcomes, setShowAllOutcomes] = useState(false);
  // "Predict an outcome" on a text representation's page opens this form with that text chosen.
  useEffect(() => {
    const key = `nlpsych-modeling-seed:${projectInstanceId}`;
    const seed = sessionStorage.getItem(key);
    if (!seed) return;
    sessionStorage.removeItem(key);
    draft.update({ purpose: "predict", representationId: seed });
  }, [projectInstanceId]);
  const [busyStep, setBusyStep] = useJobStep(projectInstanceId, "modeling", {
    run: "Modeling experiment",
  });
  const busy = Boolean(busyStep);
  const [error, setError] = useState("");
  const mounted = useRef(true);
  useEffect(
    () => () => {
      mounted.current = false;
    },
    [],
  );

  useEffect(() => {
    void source
      .loadDatasetReview()
      .then(setReview)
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
  const groups = eligible.filter((item) => ["group", "categorical"].includes(item.role));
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
      : regularizationValues.length || DEFAULT_PENALTY_CANDIDATES;
  const tuningCandidates =
    estimatorCandidates * Math.max(1, pcaValues.length) * Math.max(1, selectKValues.length);
  const tuningObjectiveOptions =
    task === "regression"
      ? ["r2", "mae", "mse"]
      : task === "classification"
        ? ["balanced_accuracy", "accuracy", "f1_weighted"]
        : [];
  const selectedMetricForTuning =
    tuningMetric === "primary_metric" && ["pearson", "spearman"].includes(primaryMetric)
      ? "r2"
      : tuningMetric === "primary_metric"
        ? primaryMetric ||
          (evaluationMode === "development_holdout"
            ? task === "classification"
              ? "accuracy"
              : "mae"
            : task === "classification"
              ? "balanced_accuracy"
              : "r2")
        : tuningMetric;
  const plan = inferencePlan(values);
  const plannedChecks = plan.filter((test) => test.runs).map((test) => test.question);
  const defaultsLine = [
    evaluationMode === "development_holdout"
      ? `${Math.round(testFraction * 100)}% held-out test set, developed with ${folds}-fold cross-validation`
      : `${folds}-fold cross-validation${repeats > 1 ? `, repeated ${repeats} times` : ""}`,
    `${ESTIMATOR_LABELS[estimator] ?? estimator}${tune ? " with automatic tuning" : ""}`,
    plannedChecks.length ? `checks: ${plannedChecks.join(" ")}` : "no statistical test",
  ].join(" · ");
  const permutationsRun = plan[0].runs ? permutations : 0;
  const comparisonReference = compareSets.some((set) => set.name === values.comparisonReference)
    ? values.comparisonReference
    : (compareSets[0]?.name ?? "");
  const comparisonCandidate = compareSets.some((set) => set.name === values.comparisonCandidate)
    ? values.comparisonCandidate
    : (compareSets.at(-1)?.name ?? "");
  // Mirrors estimate_modeling_fits in nlpsych_web/service/modeling.py.
  const modelCount = compareMode ? compareSets.length : 1;
  // Ridge regression shares one decomposition across penalties and across permutations.
  const ridge =
    estimator === "linear" && task === "regression" && !pcaValues.length && !selectKValues.length;
  const perModelFits =
    !tune || (ridge && !groupColumn)
      ? 1
      : ridge
        ? innerFolds + 1
        : Math.max(1, tuningCandidates) * innerFolds + 1;
  const permutationPasses = ridge ? Math.min(permutationsRun, 1) : permutationsRun;
  const estimatedFits =
    outcomes.length *
    (folds * repeats * (2 + modelCount * perModelFits) +
      permutationPasses * folds * modelCount * perModelFits);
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
    tune && tuningCandidates < 1 ? "Enter at least one valid positive tuning candidate." : "",
    tune &&
    estimator !== "forest" &&
    regularizationGrid.trim() &&
    !validPositiveGrid(regularizationGrid)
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
    tune && tuningCandidates > 60 ? "Limit the tuning search to 60 candidate combinations." : "",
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
    !compareMode && !predictors.length && !representationId
      ? "Select variables or a saved representation as predictors."
      : "",
    compareMode && outcomes.length !== 1 ? "Comparing feature sets uses exactly one outcome." : "",
    ...(compareMode
      ? featureSetProblems(compareSets, predictors.length, comparisonReference, comparisonCandidate)
      : []),

    testMembershipColumn && predictors.includes(testMembershipColumn)
      ? "The test-membership column cannot also be a predictor."
      : "",

    permutationsRun > 0 && !exchangeability
      ? "Confirm the independence assumption for the permutation test, or set permutations to 0."
      : "",
    estimatedFits > MAX_ESTIMATED_FITS
      ? `About ${estimatedFits.toLocaleString()} model fits exceeds the local limit of ${MAX_ESTIMATED_FITS.toLocaleString()}; reduce outcomes, feature sets, folds, repeats or permutations.`
      : "",
  ].filter(Boolean);

  if (review === undefined)
    return (
      <section className="card modeling-workspace">
        <h2>Loading Modeling…</h2>
      </section>
    );
  if (review === null || eligible.length < 2) return null;

  const updatePurpose = (next: ModelingDraft["purpose"]) => {
    if (next === "predict") return draft.update({ purpose: next });
    draft.update({
      purpose: next,
      outcomes: outcomes.slice(0, 1),
      compareSets: compareSets.length ? compareSets : featureSetPresets(representations)[0].sets,
    });
  };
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
    setBusyStep("run");
    setError("");
    draft.mark("running");
    const representationList = representationId ? [representationId] : [];
    const predictorSets = compareMode
      ? compareSets.map((set) => ({
          name: set.name.trim(),
          variables: set.covariates ? predictors : [],
          representations: set.representationId ? [set.representationId] : [],
        }))
      : [
          {
            name: representationId
              ? predictors.length
                ? "Text + variables"
                : "Text"
              : "Variables",
            variables: predictors,
            representations: representationList,
          },
        ];
    try {
      const response = await source.runModeling({
        name: compareMode
          ? `Does ${comparisonCandidate} beat ${comparisonReference} for ${outcomes[0]}?`
          : `Does ${representationId ? "text" : predictors.join(", ")} predict ${outcomes.join(" and ")}?`,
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
        regularization_values: regularizationValues.length ? regularizationValues : null,
        forest_max_depth: forestDepthValues.length ? forestDepthValues : [null, 5],
        forest_min_samples_leaf: forestLeafValues.length ? forestLeafValues : [1, 5],
        forest_n_estimators: forestTrees,
        pca_component_values: tune ? pcaValues : [],
        select_k_values: tune ? selectKValues : [],
        feature_selection_method: featureSelectionMethod,
        test_fraction: testFraction,
        n_permutations: permutationsRun,
        permutation_scheme: permutationSchemeFor(values),
        exchangeability_confirmed: exchangeability,
        test_membership_column: testMembershipColumn || null,
        test_membership_value: testMembershipValue || null,
        interval_iterations:
          evaluationMode === "development_holdout" && plan[1]?.runs ? intervalIterations : 0,
        confidence: 0.95,
        correction,
        comparison_reference: compareMode ? comparisonReference : null,
        comparison_candidate: compareMode ? comparisonCandidate : null,
        expected_revision: review!.revision,
      });
      if (response) {
        draft.mark("saved", response.analysis_id ?? undefined);
        await onChanged();
        // Show the answer right away, unless the user has moved on while it ran.
        if (mounted.current && response.analysis_id) onOpenResult?.(response.analysis_id);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusyStep("");
    }
  }

  return (
    <section className="modeling-workspace modeling-config" aria-labelledby="modeling-title">
      <header className="modeling-config-header">
        <div>
          <p className="eyebrow">Modeling</p>
          <h1 id="modeling-title">New model</h1>
          <p>
            Pick what to predict and what to predict it from. The other settings have defaults that
            suit most studies.
          </p>
        </div>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && (
        <div className="operation-status" role="status">
          <strong>Running the model…</strong>
          <span>
            You can leave this page. It keeps running, and the header shows when it is done.
          </span>
        </div>
      )}

      <div className="model-purpose" role="group" aria-label="Research purpose">
        <button
          className={purpose === "predict" ? "active" : ""}
          aria-pressed={purpose === "predict"}
          onClick={() => updatePurpose("predict")}
        >
          <strong>Predict an outcome</strong>
          <span>Up to six outcomes from the same predictors</span>
        </button>
        <button
          className={purpose === "compare" ? "active" : ""}
          aria-pressed={purpose === "compare"}
          onClick={() => updatePurpose("compare")}
        >
          <strong>Does text add to what I have?</strong>
          <span>Compare two to four sets of predictors on one outcome</span>
        </button>
      </div>

      <div className="model-quick card">
        <section className="model-config-section" aria-labelledby="question-data-title">
          <div className="model-section-body">
            <h2 id="question-data-title">What do you want to predict?</h2>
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
            <details
              className="model-picker"
              open={outcomePickerOpen}
              onToggle={(event) => setOutcomePickerOpen(event.currentTarget.open)}
            >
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
                      disabled={
                        !outcomes.includes(column.name) && outcomes.length >= (compareMode ? 1 : 6)
                      }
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
                . That coding could represent categories, an ordinal scale, or a quantitative score;
                choose classification or regression deliberately below.
              </div>
            )}
            {mixedTasks && task === "auto" && (
              <div className="inline-note">
                The selected outcomes span categorical and continuous types. NLPsych will use
                task-specific models, metrics and baselines for each outcome.
              </div>
            )}
            <h2>{compareMode ? "What to compare" : "Predict it from"}</h2>
            {!compareMode && (
              <label className="model-field model-text-source">
                Text representation
                <select
                  aria-label="Text representation"
                  value={representationId}
                  onChange={(event) => draft.update({ representationId: event.target.value })}
                >
                  <option value="">None (variables only)</option>
                  {representations.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <>
              <div className="selected-inputs">
                <span>{compareMode ? "Covariates in every set" : "Other variables"}</span>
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
                  {!predictors.length && <em>None</em>}
                </div>
              </div>
              <details className="model-picker">
                <summary>{compareMode ? "Choose covariates" : "Add variables"}</summary>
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
              </details>
            </>
            {compareMode && (
              <ModelingFeatureSets
                sets={compareSets}
                representations={representations.map((item) => ({
                  id: item.id,
                  name: item.name,
                }))}
                covariateCount={predictors.length}
                reference={comparisonReference}
                candidate={comparisonCandidate}
                onChange={draft.update}
              />
            )}
          </div>
        </section>
        <div className="model-defaults">
          <span>Settings</span>
          <p>{defaultsLine}</p>
        </div>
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
          {busy ? "Running…" : "Run experiment"}
        </button>
      </div>
      <details className="model-advanced">
        <summary>Change settings</summary>
        <div className="model-config-main">
          <section className="model-config-section card" aria-labelledby="evaluation-title">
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
                        : "Off: the estimator uses fixed library defaults, which can badly under-regularize text embeddings. Recommended: on."}
                    </small>
                  </span>
                </label>
                <details className="model-disclosure tuning-disclosure">
                  <summary>Advanced training controls</summary>
                  <div className="advanced-modeling-intro">
                    <p>
                      These controls change the estimator search and fold-local preprocessing. They
                      never fit preprocessing on held-out observations.
                    </p>
                    <button
                      type="button"
                      className="button subtle"
                      onClick={() =>
                        draft.update({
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
                          <option value="primary_metric">Match primary metric · recommended</option>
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
                            placeholder="Blank: wide default grid (17 values)"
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
                            onChange={(event) => draft.update({ selectKGrid: event.target.value })}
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
          <ModelingInferencePlan values={values} update={draft.update} />
          <aside className="model-recipe card" aria-label="All settings">
            <div>
              <p className="overline">All settings</p>
              <h2>
                {outcomes.length
                  ? `${outcomes.length} target${outcomes.length === 1 ? "" : "s"}`
                  : "Incomplete setup"}
              </h2>
            </div>
            <dl>
              <div>
                <dt>Purpose</dt>
                <dd>{purpose === "predict" ? "Predict outcomes" : "Compare feature sets"}</dd>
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
                  {compareMode
                    ? `${compareSets.length} feature sets · ${comparisonCandidate} vs ${comparisonReference}`
                    : `${predictors.length} variables${selectedRepresentation ? " + representation" : ""}`}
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
                  {plan.some((test) => test.runs)
                    ? `${plan.filter((test) => test.runs).length} planned · ${correction === "none" ? "uncorrected" : correction === "holm" ? "Holm" : "BH"} correction`
                    : "Descriptive only"}
                </dd>
              </div>
              <div>
                <dt>Compute</dt>
                <dd>≈ {estimatedFits.toLocaleString()} fits</dd>
              </div>
            </dl>
          </aside>
        </div>
      </details>
    </section>
  );
}
