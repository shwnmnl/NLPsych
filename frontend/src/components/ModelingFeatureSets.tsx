import type { FeatureSetDraft } from "../workspace/types";

/**
 * Feature sets for the "compare feature sets" design.
 *
 * Every set can include the shared covariates and/or one saved text representation, which
 * covers the usual questions: does text add to covariates, which embedding model predicts
 * better, or covariates vs text vs both.
 */
interface RepresentationOption {
  id: string;
  name: string;
}

export const MAX_FEATURE_SETS = 4;

export function featureSetPresets(representations: RepresentationOption[]) {
  const [first, second] = representations;
  return [
    {
      label: "Does text add to the covariates?",
      sets: [
        { name: "Covariates", covariates: true, representationId: "" },
        { name: "Covariates + text", covariates: true, representationId: first?.id ?? "" },
      ],
    },
    {
      label: "Which text representation predicts better?",
      sets: [
        { name: first?.name ?? "Text A", covariates: false, representationId: first?.id ?? "" },
        { name: second?.name ?? "Text B", covariates: false, representationId: second?.id ?? "" },
      ],
      needs: 2,
    },
    {
      label: "Covariates vs text vs both",
      sets: [
        { name: "Covariates", covariates: true, representationId: "" },
        { name: "Text", covariates: false, representationId: first?.id ?? "" },
        { name: "Covariates + text", covariates: true, representationId: first?.id ?? "" },
      ],
    },
  ];
}

/** Problems that must be fixed before a comparison can run (empty when valid). */
export function featureSetProblems(
  sets: FeatureSetDraft[],
  covariateCount: number,
  reference: string,
  candidate: string,
): string[] {
  const problems: string[] = [];
  if (sets.length < 2) problems.push("Define at least two feature sets to compare.");
  const names = sets.map((set) => set.name.trim());
  if (names.some((name) => !name)) problems.push("Give every feature set a name.");
  if (new Set(names).size !== names.length) problems.push("Feature set names must be distinct.");
  if (sets.some((set) => !(set.covariates && covariateCount) && !set.representationId))
    problems.push("Every feature set needs the covariates, a text representation, or both.");
  const contents = sets.map(
    (set) => `${set.covariates && covariateCount > 0}|${set.representationId}`,
  );
  if (new Set(contents).size !== contents.length)
    problems.push("Two feature sets contain the same predictors.");
  if (reference && reference === candidate) problems.push("Compare two different feature sets.");
  return problems;
}

export function ModelingFeatureSets({
  sets,
  representations,
  covariateCount,
  reference,
  candidate,
  onChange,
}: {
  sets: FeatureSetDraft[];
  representations: RepresentationOption[];
  covariateCount: number;
  reference: string;
  candidate: string;
  onChange: (next: {
    compareSets?: FeatureSetDraft[];
    comparisonReference?: string;
    comparisonCandidate?: string;
  }) => void;
}) {
  const updateSet = (index: number, patch: Partial<FeatureSetDraft>) =>
    onChange({ compareSets: sets.map((set, i) => (i === index ? { ...set, ...patch } : set)) });
  const names = sets.map((set) => set.name);
  return (
    <div className="feature-sets">
      <div className="feature-set-presets" role="group" aria-label="Comparison presets">
        {featureSetPresets(representations).map((preset) => (
          <button
            key={preset.label}
            type="button"
            className="button subtle"
            disabled={(preset.needs ?? 1) > representations.length}
            onClick={() =>
              onChange({
                compareSets: preset.sets,
                comparisonReference: preset.sets[0].name,
                comparisonCandidate: preset.sets.at(-1)!.name,
              })
            }
          >
            {preset.label}
          </button>
        ))}
      </div>
      {sets.map((set, index) => (
        <div className="feature-set-row" key={index}>
          <input
            aria-label={`Feature set ${index + 1} name`}
            value={set.name}
            onChange={(event) => updateSet(index, { name: event.target.value })}
          />
          <label className="check">
            <input
              type="checkbox"
              checked={set.covariates}
              onChange={(event) => updateSet(index, { covariates: event.target.checked })}
            />
            Covariates ({covariateCount})
          </label>
          <select
            aria-label={`Feature set ${index + 1} text representation`}
            value={set.representationId}
            onChange={(event) => updateSet(index, { representationId: event.target.value })}
          >
            <option value="">No text</option>
            {representations.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="text-button"
            aria-label={`Remove feature set ${index + 1}`}
            disabled={sets.length <= 2}
            onClick={() => onChange({ compareSets: sets.filter((_, i) => i !== index) })}
          >
            Remove
          </button>
        </div>
      ))}
      <button
        type="button"
        className="text-button"
        disabled={sets.length >= MAX_FEATURE_SETS}
        onClick={() =>
          onChange({
            compareSets: [
              ...sets,
              { name: `Feature set ${sets.length + 1}`, covariates: false, representationId: "" },
            ],
          })
        }
      >
        + Add feature set
      </button>
      <div className="model-fields">
        <label>
          Reference
          <select
            aria-label="Reference feature set"
            value={reference}
            onChange={(event) => onChange({ comparisonReference: event.target.value })}
          >
            {names.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <label>
          Compared with
          <select
            aria-label="Candidate feature set"
            value={candidate}
            onChange={(event) => onChange({ comparisonCandidate: event.target.value })}
          >
            {names.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
      </div>
      <p className="model-context-note">
        All feature sets use the same rows and folds. The formal test compares the two sets chosen
        here; other pairs are reported descriptively.
      </p>
    </div>
  );
}
