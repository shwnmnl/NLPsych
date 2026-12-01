// Plain-language labels for saved results. Python stores machine names (snake_case columns,
// enum values); these helpers turn them into the words a researcher reads.
import type { Scalar } from "../types/contracts";

const WORDS: Record<string, string> = {
  r2: "R²",
  mae: "MAE",
  rmse: "RMSE",
  mse: "MSE",
  n: "N",
  p_value: "p",
  p_adjusted: "Adjusted p",
  p_adjusted_family: "Adjusted p",
  balanced_accuracy: "Balanced accuracy",
  f1_macro: "Macro F1",
  roc_auc: "ROC AUC",
  pearson: "Pearson r",
  spearman: "Spearman ρ",
  npmi: "NPMI",
  dbcv: "DBCV",
  ari: "ARI",
  kmo: "KMO",
  omega: "ω",
  alpha: "α",
};

export const METRIC_LABELS: Record<string, string> = {
  r2: "R²",
  mae: "Mean absolute error",
  rmse: "Root mean squared error",
  mse: "Mean squared error",
  balanced_accuracy: "Balanced accuracy",
  accuracy: "Accuracy",
  f1_macro: "Macro F1",
  roc_auc: "ROC AUC",
};

export const metricLabel = (name: string | undefined) =>
  name ? (METRIC_LABELS[name] ?? humanize(name)) : "Primary metric";

const ANALYSIS_LABELS: Record<string, string> = {
  data_exploration: "Quick plot",
  scale_scoring: "Scale scores",
  reliability: "Reliability",
  factor_assessment: "Number of factors",
  efa: "Exploratory factor analysis",
  representation: "Representation",
  projection: "Map",
  representation_comparison: "Representation comparison",
  structure_search: "Topic size search",
  structure: "Topics",
  structure_stability: "Topic stability",
  structure_comparison: "Topic solution comparison",
  prediction: "Prediction",
  prediction_experiment: "Modeling experiment",
  multipanel: "Multipanel figure",
  derived_variable: "Derived variable",
  scale_spec: "Scale definition",
  text_field: "Text field",
};

/** "omega_item_diagnostics" -> "Omega item diagnostics"; known abbreviations keep their form. */
export function humanize(name: string) {
  if (ANALYSIS_LABELS[name]) return ANALYSIS_LABELS[name];
  if (WORDS[name]) return WORDS[name];
  const words = name
    .replace(/::/g, " · ")
    .split("_")
    .filter(Boolean)
    .map((word) => WORDS[word] ?? word);
  const text = words.join(" ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

const TABLE_TITLES: Record<string, string> = {
  metrics: "Model performance",
  test_metrics: "Held-out test performance",
  inference: "Statistical tests",
  paired_conditional_intervals: "Paired comparison interval",
  conditional_intervals: "Performance intervals",
  corrected_cv_comparisons: "Corrected cross-validation comparison",
  paired_comparisons: "All pairwise differences (descriptive)",
  comparison: "Predictor-set comparison",
  outcomes: "Results by outcome",
  loadings: "Factor loadings",
  structure_loadings: "Structure loadings",
  item_diagnostics: "Item diagnostics",
  item_summary: "Item summary",
  parallel_analysis: "Parallel analysis",
  topics: "Topics",
  topic_quality: "Topic quality",
  topic_stability: "Topic stability across reruns",
  summary: "Summary",
};

export const tableTitle = (name: string) => TABLE_TITLES[name] ?? humanize(name);

export const formatP = (entry: Scalar | undefined) =>
  typeof entry !== "number" ? "—" : entry < 0.001 ? "< 0.001" : entry.toFixed(3);

const ENUM_COLUMNS = new Set([
  "metric",
  "difference_metric",
  "inference",
  "scheme",
  "tail",
  "correction",
  "correction_method",
  "hypothesis_family",
  "family",
  "status",
  "kind",
  "task",
  "method",
  "unit",
  "split",
]);

const isPColumn = (column: string) => /^p(_|$)|_p$|p_value|p_adjusted/.test(column);

/** One table cell: p-values as p, other decimals to 3 places, machine enums as words. */
export function cellText(column: string, entry: Scalar | undefined) {
  if (entry === null || entry === undefined || entry === "") return "—";
  if (typeof entry === "number") {
    if (isPColumn(column)) return formatP(entry);
    return Number.isInteger(entry) ? String(entry) : entry.toFixed(3);
  }
  if (typeof entry === "boolean") return entry ? "Yes" : "No";
  const text = String(entry);
  // Only columns that hold machine terms are reworded; variable and item names stay exact.
  return ENUM_COLUMNS.has(column) && /^[a-z][a-z0-9]*(_[a-z0-9]+)+$/.test(text)
    ? text.replaceAll("_", " ")
    : text;
}
