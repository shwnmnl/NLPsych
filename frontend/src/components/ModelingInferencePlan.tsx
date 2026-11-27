import type { ModelingDraft } from "../workspace/types";

/**
 * The statistical tests a modeling run will perform, given its design and evaluation type.
 *
 * Every question is listed even when it cannot be answered, with the reason, so users can see
 * what a design supports before running it. The availability rules mirror nlpsych.prediction.
 */
interface PlannedTest {
  question: string;
  method: string;
  available: boolean;
  reason?: string;
  runs: boolean;
}

export function inferencePlan(values: ModelingDraft): PlannedTest[] {
  const compare = values.purpose === "compare";
  const grouped =
    Boolean(values.groupColumn) || ["group", "stratified_group"].includes(values.scheme);
  // With a group column the chance test always permutes whole groups (see permutationSchemeFor).
  const groupLevel = Boolean(values.groupColumn);
  const unit = compare ? "feature set" : "outcome";
  const reference = values.comparisonReference || values.compareSets[0]?.name || "reference";
  const candidate = values.comparisonCandidate || values.compareSets.at(-1)?.name || "candidate";
  const tests: PlannedTest[] = [];

  if (values.evaluationMode === "all_data_cv") {
    const permutable = !grouped || groupLevel;
    tests.push({
      question: `Does each ${unit} predict better than chance?`,
      method: groupLevel
        ? `Whole-${values.groupColumn} permutation test: each ${values.groupColumn}'s outcomes move together, as a block, to another ${values.groupColumn} with the same number of rows, ${values.permutations} times, and the full pipeline, tuning included, is refit each time. Repeated measures keep their within-${values.groupColumn} pattern.`
        : `Permutation test: the outcome is shuffled ${values.permutations} times and the full pipeline, tuning included, is refit each time.`,
      available: permutable,
      reason: permutable
        ? undefined
        : "Grouped validation needs the unit/group column that identifies participants before a chance test can run.",
      runs: permutable && values.permutations > 0,
    });
    if (compare) {
      const corrected = !grouped && ["kfold", "stratified"].includes(values.scheme);
      const referenceSet = values.compareSets.find((set) => set.name === reference);
      const candidateSet = values.compareSets.find((set) => set.name === candidate);
      // Freedman–Lane needs the candidate to contain everything the reference uses.
      const nested = Boolean(
        referenceSet &&
        candidateSet &&
        (!referenceSet.covariates || candidateSet.covariates) &&
        (!referenceSet.representationId ||
          referenceSet.representationId === candidateSet.representationId),
      );
      const addedValue = !corrected && groupLevel && nested && values.task !== "classification";
      tests.push({
        question: `Does ${candidate} predict better than ${reference}?`,
        method: corrected
          ? "Corrected repeated cross-validation t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004) on matched folds."
          : `Permutation test of what ${candidate} adds (Freedman & Lane, 1983): the residuals of ${reference} move between whole ${values.groupColumn} blocks ${values.permutations} times, and both sets are refit on every permuted outcome.`,
        available: corrected || addedValue,
        reason:
          corrected || addedValue
            ? undefined
            : values.task === "classification"
              ? "For grouped designs this test permutes residuals, so it needs a continuous outcome."
              : !nested
                ? `${candidate} must include everything in ${reference} to test what it adds; the scores are compared descriptively.`
                : "Grouped validation needs the unit/group column that identifies participants.",
        runs: corrected || (addedValue && values.permutations > 0),
      });
    }
    tests.push({
      question: "How precise is the performance estimate?",
      method: "",
      available: false,
      reason:
        "No valid confidence interval exists for an all-data cross-validation estimate (Bates, Hastie & Tibshirani, 2024). The spread across repeats is shown descriptively; use a protected test set for an interval.",
      runs: false,
    });
  } else {
    const iid = !grouped;
    const groupedReason =
      "Not available when rows share participants: these tests treat test rows as independent.";
    const testPermutable = iid || groupLevel;
    tests.push({
      question: `Does each ${unit} predict better than chance on the test set?`,
      method: groupLevel
        ? `Whole-${values.groupColumn} permutation test: each test ${values.groupColumn}'s outcomes move together, as a block, to another test ${values.groupColumn} with the same number of rows, ${values.permutations} times, against the frozen model's predictions.`
        : `Permutation test: test outcomes are shuffled ${values.permutations} times against the frozen model's predictions.`,
      available: testPermutable,
      reason: testPermutable
        ? undefined
        : "Grouped validation needs the unit/group column that identifies participants before a chance test can run.",
      runs: testPermutable && values.permutations > 0,
    });
    tests.push({
      question: "How precise is the test-set performance?",
      method: `Bootstrap interval: test rows are resampled ${values.intervalIterations} times with the model held fixed.`,
      available: iid,
      reason: iid ? undefined : groupedReason,
      runs: iid && values.intervalIterations > 0,
    });
    if (compare)
      tests.push({
        question: `Does ${candidate} predict better than ${reference} on the test set?`,
        method:
          values.task === "classification"
            ? "Exact McNemar test on the two models' correct and incorrect test predictions."
            : "Paired t-test on the two models' squared errors for the same test rows.",
        available: iid,
        reason: iid ? undefined : groupedReason,
        runs: iid,
      });
  }
  return tests;
}

export function ModelingInferencePlan({
  values,
  update,
}: {
  values: ModelingDraft;
  update: (next: Partial<ModelingDraft>) => void;
}) {
  const tests = inferencePlan(values);
  const adcv = values.evaluationMode === "all_data_cv";
  const usesPermutation = tests[0].runs;
  return (
    <section className="model-config-section card" aria-labelledby="inference-title">
      <div className="model-step-index">4</div>
      <div className="model-section-body">
        <div className="model-section-heading">
          <div>
            <p className="overline">Statistical evidence</p>
            <h2 id="inference-title">Statistical tests</h2>
            <p>What this design can test, and how. Corrections apply within each question.</p>
          </div>
        </div>
        <ul className="inference-plan">
          {tests.map((test) => (
            <li key={test.question} className={test.runs ? "runs" : "unavailable"}>
              <strong>{test.question}</strong>
              <span>{test.available ? test.method : test.reason}</span>
              <em>{test.runs ? "Will run" : test.available ? "Off" : "Not available"}</em>
            </li>
          ))}
        </ul>
        <div className="model-fields">
          <label>
            Permutations
            <input
              aria-label="Permutations"
              type="number"
              min="0"
              max="1000"
              step="50"
              value={values.permutations}
              onChange={(event) => update({ permutations: Number(event.target.value) })}
            />
            <small>
              0 turns the chance test off. With N permutations the smallest p is 1/(N+1).
            </small>
          </label>
          {!adcv && (
            <label>
              Bootstrap draws
              <input
                aria-label="Bootstrap draws"
                type="number"
                min="0"
                max="5000"
                step="500"
                value={values.intervalIterations}
                onChange={(event) => update({ intervalIterations: Number(event.target.value) })}
              />
            </label>
          )}
          <label>
            Multiple-test correction
            <select
              aria-label="Multiple-test correction"
              value={values.correction}
              onChange={(event) =>
                update({ correction: event.target.value as ModelingDraft["correction"] })
              }
            >
              <option value="holm">Holm (family-wise error)</option>
              <option value="fdr_bh">Benjamini–Hochberg (false discovery rate)</option>
              <option value="none">None</option>
            </select>
          </label>
        </div>
        {usesPermutation && (
          <label className="check model-check">
            <input
              type="checkbox"
              checked={values.exchangeability}
              onChange={(event) => update({ exchangeability: event.target.checked })}
            />
            <span>
              <strong>
                {values.groupColumn
                  ? `Different ${values.groupColumn}s are independent of each other. Rows within a ${values.groupColumn} may differ.`
                  : "Rows are independent: no participant contributes more than one row."}
              </strong>
              <small>The permutation test is only valid if this holds.</small>
            </span>
          </label>
        )}
      </div>
    </section>
  );
}

/** The permutation unit a run uses: whole groups whenever a group column is set. */
export const permutationSchemeFor = (values: ModelingDraft) =>
  values.groupColumn ? "group_level" : "unrestricted";
