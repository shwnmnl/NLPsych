import { useEffect, useMemo, useState } from "react";
import { useJobStep } from "../workspace/JobStore";
import type { DataSource } from "../services/dataSource";
import type {
  AnalysisRunResponse,
  DatasetReview,
  FactorRunSpec,
  ScaleApplySpec,
} from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { draftDefaults } from "../workspace/types";
import { ScientificTable } from "./ScientificTable";

function ResultSummary({
  result,
  onOpen,
}: {
  result: AnalysisRunResponse;
  onOpen?: (id: string) => void;
}) {
  const tables = [
    "scores",
    "item_statistics",
    "loadings",
    "item_diagnostics",
    "parallel_analysis",
  ].filter((name) => result.tables[name]);
  return (
    <section className="card measure-result" role="status">
      <div className="section-heading">
        <div>
          <p className="overline">Saved scientific result</p>
          <h3>{result.analysis_type.replaceAll("_", " ")}</h3>
        </div>
        {result.analysis_id && (
          <button className="button" onClick={() => onOpen?.(result.analysis_id!)}>
            Open saved result →
          </button>
        )}
      </div>
      <div className="viewer-metrics">
        {Object.entries(result.results)
          .filter(([, value]) => ["string", "number", "boolean"].includes(typeof value))
          .slice(0, 6)
          .map(([key, value]) => (
            <div key={key}>
              <span>{key.replaceAll("_", " ")}</span>
              <strong>{String(value)}</strong>
            </div>
          ))}
      </div>
      {result.created_variables.length > 0 && (
        <div className="inline-note success">
          Created aligned working variables: {result.created_variables.join(", ")}
        </div>
      )}
      {tables.map((name) => (
        <ScientificTable key={name} name={name.replaceAll("_", " ")} table={result.tables[name]} />
      ))}
      {result.diagnostics.map((item) => (
        <div className={`inline-note ${item.severity}`} key={item.code}>
          <strong>{item.code.replaceAll("_", " ")}</strong> · {item.message}
        </div>
      ))}
    </section>
  );
}

export function MeasuresWorkspace({
  source,
  projectInstanceId,
  onChanged,
  onCompleted,
}: {
  source: DataSource;
  projectInstanceId: string;
  onChanged: () => Promise<void>;
  onCompleted?: (id: string) => void;
}) {
  const [review, setReview] = useState<DatasetReview | null>();
  const draft = useActivityDraft(projectInstanceId, "measures", draftDefaults.measures);
  const values = { ...draftDefaults.measures, ...draft.values };
  const [preview, setPreview] = useState<AnalysisRunResponse>();
  const [result, setResult] = useState<AnalysisRunResponse>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useJobStep(projectInstanceId, "measures", {
    assessment: "Number of factors",
    factor: "Factor analysis",
  });
  async function reload() {
    setReview(await source.loadDatasetReview());
  }
  useEffect(() => {
    void reload().catch((reason) =>
      setError(reason instanceof Error ? reason.message : String(reason)),
    );
  }, [source]);
  useEffect(() => {
    if (!review || values.selected.length) return;
    const family =
      review.item_families.find((item) => ["accepted", "confirmed"].includes(item.status)) ??
      review.item_families[0];
    if (family)
      draft.replace(
        {
          ...draftDefaults.measures,
          selected: family.columns,
          reverse: ["accepted", "confirmed"].includes(family.status) ? family.reverse_items : [],
          scaleName: `${family.name}_score`,
        },
        "pristine",
      );
  }, [review, values.selected.length]);
  const scoringSignature = JSON.stringify({
    name: values.scaleName,
    selected: values.selected,
    reverse: values.reverse,
    scoring: values.scoring,
    missing: values.missing,
    prorate: values.prorate,
    ranges: values.itemRanges,
    subscales: values.subscales,
    multiplier: values.multiplier,
    offset: values.offset,
  });
  useEffect(() => {
    setPreview(undefined);
  }, [scoringSignature]);
  const eligible = useMemo(
    () =>
      review?.columns.filter(
        (item) => item.role === "questionnaire_item" || /^(int|float)/.test(item.dtype),
      ) ?? [],
    [review],
  );
  if (review === undefined)
    return (
      <section className="card measures-workspace">
        <h2>Loading Measures…</h2>
      </section>
    );
  if (review === null)
    return (
      <section className="card">
        <h2>Measures needs the local app</h2>
      </section>
    );
  const currentReview = review;
  const revision = review.revision;
  const subscales = Object.fromEntries(
    values.subscales
      .filter((item) => item.name.trim())
      .map((item) => [item.name.trim(), item.items]),
  );
  const scaleSpec: ScaleApplySpec = {
    name: values.scaleName,
    items: values.selected,
    minimum: values.minimum,
    maximum: values.maximum,
    item_ranges: Object.fromEntries(
      values.selected.map((item) => [
        item,
        values.itemRanges[item] ?? [values.minimum, values.maximum],
      ]),
    ),
    reverse_items: values.reverse,
    scoring: values.scoring,
    max_missing_fraction: values.missing,
    prorate: values.scoring === "sum" && values.prorate,
    subscales,
    multiplier: values.multiplier,
    offset: values.offset,
    expected_revision: revision,
  };
  const factorSpec = (operation: "assessment" | "fit"): FactorRunSpec => ({
    name:
      operation === "assessment"
        ? "Dimensionality assessment"
        : `${values.factors}-factor exploratory solution`,
    items: values.selected,
    operation,
    correlation: values.correlation,
    n_factors: values.factors,
    extraction: values.extraction,
    rotation: values.factors === 1 ? "none" : values.rotation,
    score_method: values.scoreMethod,
    parallel_iterations: operation === "assessment" ? 100 : 0,
    seed: 42,
    apply_scores: operation === "fit" && values.applyFactorScores,
    score_prefix: values.factorPrefix,
    expected_revision: revision,
  });
  async function run(
    label: string,
    operation: () => Promise<AnalysisRunResponse | null>,
    saved = true,
  ) {
    setBusy(label);
    setError("");
    draft.mark("running");
    try {
      const response = await operation();
      if (response) {
        if (label === "preview") setPreview(response);
        else setResult(response);
        draft.mark(saved ? "saved" : "modified", response.analysis_id ?? undefined);
        if (saved && response.analysis_id) onCompleted?.(response.analysis_id);
      }
      if (saved) {
        await reload();
        await onChanged();
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }
  function chooseFamily(name: string) {
    const family = currentReview.item_families.find((item) => item.name === name);
    if (family)
      draft.update({
        selected: family.columns,
        reverse: ["accepted", "confirmed"].includes(family.status) ? family.reverse_items : [],
        scaleName: `${family.name}_score`,
        itemRanges: {},
        subscales: [],
      });
  }
  function updateRange(item: string, index: 0 | 1, value: number) {
    const current = values.itemRanges[item] ?? [values.minimum, values.maximum];
    draft.update({
      itemRanges: {
        ...values.itemRanges,
        [item]: index === 0 ? [value, current[1]] : [current[0], value],
      },
    });
  }
  return (
    <section className="measures-workspace" aria-labelledby="measures-title">
      <header className="language-header">
        <div>
          <p className="overline">Local scientific workflow</p>
          <h2 id="measures-title">Measures, reliability and exploratory factors</h2>
          <p>
            Define scoring rules, inspect lightweight checks, or compose an exploratory factor
            analysis from individual items across instruments.
          </p>
        </div>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && (
        <div className="operation-status">
          <strong>{busy === "preview" ? "Calculating a non-mutating preview…" : "Running…"}</strong>
          <span>
            No background execution or invented progress is claimed. Duplicate submission is
            disabled.
          </span>
        </div>
      )}
      <div className="model-purpose" role="group" aria-label="Measures workflow">
        {(
          [
            ["score", "Score questionnaire", "Definitions → derived scores"],
            ["factor", "Explore factors", "Assessment or direct EFA"],
            ["reliability", "Internal consistency", "Contextual score check"],
          ] as const
        ).map(([mode, title, note]) => (
          <button
            key={mode}
            className={values.mode === mode ? "active" : ""}
            onClick={() => draft.update({ mode })}
          >
            <strong>{title}</strong>
            <span>{note}</span>
          </button>
        ))}
      </div>
      <div className="measure-layout">
        <aside className="card measure-source">
          <p className="overline">Input composer</p>
          <h3>Researcher-selected variables</h3>
          {review.item_families.length > 0 && (
            <label>
              Detected or confirmed family
              <select value="" onChange={(event) => chooseFamily(event.target.value)}>
                <option value="">Choose a family…</option>
                {review.item_families.map((family) => (
                  <option key={family.name} value={family.name}>
                    {family.name} · {family.status} · {family.columns.length} items
                  </option>
                ))}
              </select>
            </label>
          )}
          <p className="small muted">
            Suggestions are not official keys. Only confirmed families prefill detected reversals;
            every item and range remains editable.
          </p>
          <div className="item-picker">
            {eligible.map((item) => (
              <label key={item.name}>
                <input
                  type="checkbox"
                  checked={values.selected.includes(item.name)}
                  onChange={(event) =>
                    draft.update({
                      selected: event.target.checked
                        ? [...values.selected, item.name]
                        : values.selected.filter((name) => name !== item.name),
                      reverse: event.target.checked
                        ? values.reverse
                        : values.reverse.filter((name) => name !== item.name),
                    })
                  }
                />
                <span>
                  {item.name}
                  <small>
                    {item.role.replaceAll("_", " ")} · {item.missing} missing
                  </small>
                </span>
              </label>
            ))}
          </div>
          <div className="inline-note">
            {values.selected.length} variables selected across{" "}
            {
              review.item_families.filter((family) =>
                family.columns.some((item) => values.selected.includes(item)),
              ).length
            }{" "}
            detected families.
          </div>
        </aside>
        <main className="measure-main">
          {values.mode === "score" && (
            <>
              <section className="card measure-config">
                <p className="overline">Scoring definition</p>
                <h3>Membership, coding & aggregation</h3>
                <div className="model-fields">
                  <label>
                    Output name
                    <input
                      value={values.scaleName}
                      onChange={(event) => draft.update({ scaleName: event.target.value })}
                    />
                  </label>
                  <label>
                    Aggregation
                    <select
                      value={values.scoring}
                      onChange={(event) =>
                        draft.update({ scoring: event.target.value as "mean" | "sum" })
                      }
                    >
                      <option value="mean">Observed-item mean</option>
                      <option value="sum">Sum</option>
                    </select>
                  </label>
                  <label>
                    Maximum missing fraction
                    <input
                      type="number"
                      min="0"
                      max=".99"
                      step=".05"
                      value={values.missing}
                      onChange={(event) => draft.update({ missing: Number(event.target.value) })}
                    />
                  </label>
                  {values.scoring === "sum" && (
                    <label className="check">
                      <input
                        type="checkbox"
                        checked={values.prorate}
                        onChange={(event) => draft.update({ prorate: event.target.checked })}
                      />
                      Prorate: observed mean × full count
                    </label>
                  )}
                </div>
                <div className="measure-item-rules">
                  <div className="rule-head">
                    <span>Item</span>
                    <span>Minimum</span>
                    <span>Maximum</span>
                    <span>Reverse</span>
                  </div>
                  {!values.selected.length && (
                    <div className="measure-rules-empty">
                      Select questionnaire items in the input composer to define their scoring
                      ranges.
                    </div>
                  )}
                  {values.selected.map((item) => {
                    const range = values.itemRanges[item] ?? [values.minimum, values.maximum];
                    return (
                      <div key={item}>
                        <strong>{item}</strong>
                        <input
                          aria-label={`${item} minimum`}
                          type="number"
                          value={range[0]}
                          onChange={(event) => updateRange(item, 0, Number(event.target.value))}
                        />
                        <input
                          aria-label={`${item} maximum`}
                          type="number"
                          value={range[1]}
                          onChange={(event) => updateRange(item, 1, Number(event.target.value))}
                        />
                        <input
                          aria-label={`${item} reverse`}
                          type="checkbox"
                          checked={values.reverse.includes(item)}
                          onChange={(event) =>
                            draft.update({
                              reverse: event.target.checked
                                ? [...values.reverse, item]
                                : values.reverse.filter((name) => name !== item),
                            })
                          }
                        />
                      </div>
                    );
                  })}
                </div>
                <details className="language-disclosure">
                  <summary>Advanced scoring values</summary>
                  <div className="model-fields">
                    <label>
                      Multiplier
                      <input
                        type="number"
                        value={values.multiplier}
                        onChange={(event) =>
                          draft.update({ multiplier: Number(event.target.value) })
                        }
                      />
                    </label>
                    <label>
                      Offset
                      <input
                        type="number"
                        value={values.offset}
                        onChange={(event) => draft.update({ offset: Number(event.target.value) })}
                      />
                    </label>
                  </div>
                </details>
              </section>
              <section className="card measure-config">
                <div className="section-heading">
                  <div>
                    <p className="overline">Structured subscales</p>
                    <h3>Optional named subsets</h3>
                  </div>
                  <button
                    className="button"
                    onClick={() =>
                      draft.update({ subscales: [...values.subscales, { name: "", items: [] }] })
                    }
                  >
                    Add subscale
                  </button>
                </div>
                {!values.subscales.length && (
                  <p className="measure-subscale-empty">
                    No subscales defined. Add one only when the selected items have a planned, named
                    subset.
                  </p>
                )}
                {values.subscales.map((subscale, index) => (
                  <div className="subscale-row" key={index}>
                    <input
                      aria-label={`Subscale ${index + 1} name`}
                      placeholder="Output name"
                      value={subscale.name}
                      onChange={(event) =>
                        draft.update({
                          subscales: values.subscales.map((item, position) =>
                            position === index ? { ...item, name: event.target.value } : item,
                          ),
                        })
                      }
                    />
                    <div>
                      {values.selected.map((item) => (
                        <label key={item}>
                          <input
                            type="checkbox"
                            checked={subscale.items.includes(item)}
                            onChange={(event) =>
                              draft.update({
                                subscales: values.subscales.map((value, position) =>
                                  position === index
                                    ? {
                                        ...value,
                                        items: event.target.checked
                                          ? [...value.items, item]
                                          : value.items.filter((name) => name !== item),
                                      }
                                    : value,
                                ),
                              })
                            }
                          />
                          {item}
                        </label>
                      ))}
                    </div>
                    <button
                      className="button"
                      onClick={() =>
                        draft.update({
                          subscales: values.subscales.filter((_, position) => position !== index),
                        })
                      }
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </section>
              <div className="measure-actions">
                <button
                  className="button"
                  disabled={Boolean(busy) || !values.selected.length}
                  onClick={() => void run("preview", () => source.previewScale(scaleSpec), false)}
                >
                  Preview exact scores
                </button>
                <button
                  className="button primary"
                  disabled={Boolean(busy) || !preview || Boolean(preview.analysis_id)}
                  onClick={() => void run("score", () => source.applyScale(scaleSpec))}
                >
                  {preview?.analysis_id
                    ? "Equivalent saved result exists"
                    : "Create score variables & save"}
                </button>
              </div>
              {preview && (
                <section className="card measure-preview">
                  <div className="section-heading">
                    <div>
                      <p className="overline">Authentic non-mutating preview</p>
                      <h3>Scores, observed items & exclusions</h3>
                    </div>
                    <span className="chip">Source unchanged</span>
                  </div>
                  {preview.analysis_id && (
                    <div className="inline-note success">
                      Equivalent current result: {preview.analysis_id.slice(0, 12)}. Duplicate
                      execution is blocked.
                    </div>
                  )}
                  {["scores", "observed_items", "score_distributions"].map(
                    (name) =>
                      preview.tables[name] && (
                        <ScientificTable
                          key={name}
                          name={name.replaceAll("_", " ")}
                          table={preview.tables[name]}
                        />
                      ),
                  )}
                </section>
              )}
            </>
          )}
          {values.mode === "factor" && (
            <section className="card measure-config">
              <p className="overline">Exploratory factor workflow</p>
              <h3>Assessment or directly specified fit</h3>
              <p>
                Individual items are primary. Mixing instruments is permitted and shown; including
                totals with their constituent items can create redundant evidence.
              </p>
              <div className="model-fields">
                <label>
                  Correlation
                  <select
                    value={values.correlation}
                    onChange={(event) =>
                      draft.update({
                        correlation: event.target.value as FactorRunSpec["correlation"],
                      })
                    }
                  >
                    <option value="pearson">Pearson</option>
                    <option value="spearman">Spearman ranks</option>
                    <option value="auto">Automatic heterogeneous</option>
                    <option value="heterogeneous">Heterogeneous</option>
                  </select>
                </label>
                <label>
                  Factors
                  <input
                    type="number"
                    min="1"
                    max={Math.max(1, values.selected.length - 1)}
                    value={values.factors}
                    onChange={(event) => draft.update({ factors: Number(event.target.value) })}
                  />
                </label>
                <label>
                  Extraction
                  <select
                    value={values.extraction}
                    onChange={(event) =>
                      draft.update({ extraction: event.target.value as "pa" | "ml" })
                    }
                  >
                    <option value="pa">Principal axis</option>
                    <option value="ml">Maximum likelihood</option>
                  </select>
                </label>
                <label>
                  Rotation
                  <select
                    value={values.rotation}
                    disabled={values.factors === 1}
                    onChange={(event) =>
                      draft.update({ rotation: event.target.value as typeof values.rotation })
                    }
                  >
                    <option value="oblimin">Oblimin</option>
                    <option value="varimax">Varimax</option>
                    <option value="quartimax">Quartimax</option>
                    <option value="none">None</option>
                  </select>
                </label>
                <label>
                  Score method
                  <select
                    value={values.scoreMethod}
                    onChange={(event) =>
                      draft.update({ scoreMethod: event.target.value as typeof values.scoreMethod })
                    }
                  >
                    <option value="regression">Regression</option>
                    <option value="bartlett">Bartlett</option>
                    <option value="none">None</option>
                  </select>
                </label>
                <label>
                  Score prefix
                  <input
                    value={values.factorPrefix}
                    disabled={!values.applyFactorScores || values.scoreMethod === "none"}
                    onChange={(event) => draft.update({ factorPrefix: event.target.value })}
                  />
                </label>
              </div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={values.applyFactorScores}
                  disabled={values.scoreMethod === "none"}
                  onChange={(event) => draft.update({ applyFactorScores: event.target.checked })}
                />
                Create aligned scores only after a converged admissible fit
              </label>
              {values.extraction === "ml" && values.correlation !== "pearson" && (
                <div className="inline-note error">
                  Gaussian ML requires Pearson here; no silent method switch occurs.
                </div>
              )}
              <div className="inline-note warning">
                A direct fit is allowed without prior assessment. Scree, parallel analysis and MAP
                are aids—not proof of a uniquely correct factor count.
              </div>
              <div className="button-row">
                <button
                  className="button"
                  disabled={Boolean(busy) || values.selected.length < 3}
                  onClick={() =>
                    void run("assessment", () => source.runFactor(factorSpec("assessment")))
                  }
                >
                  Assess dimensionality
                </button>
                <button
                  className="button primary"
                  disabled={
                    Boolean(busy) ||
                    values.selected.length < 3 ||
                    (values.extraction === "ml" && values.correlation !== "pearson")
                  }
                  onClick={() => void run("factor", () => source.runFactor(factorSpec("fit")))}
                >
                  Fit & save exploratory solution
                </button>
              </div>
            </section>
          )}
          {values.mode === "reliability" && (
            <section className="card measure-config">
              <p className="overline">Optional contextual check</p>
              <h3>Internal consistency</h3>
              <p>
                Alpha, corrected item-total and alpha-if-deleted use one fixed complete-case cohort.
                They do not establish dimensionality, validity or test–retest reliability.
              </p>
              <label className="check">
                <input
                  type="checkbox"
                  checked={values.omega}
                  onChange={(event) => draft.update({ omega: event.target.checked })}
                />
                Attempt one-factor Gaussian omega; report unavailable if inadmissible
              </label>
              <button
                className="button primary"
                disabled={Boolean(busy) || values.selected.length < 2}
                onClick={() =>
                  void run("reliability", () =>
                    source.runReliability(
                      "Internal consistency",
                      values.selected,
                      review.scale_specs.some((item) => item.name === values.scaleName)
                        ? values.scaleName
                        : null,
                      values.omega,
                      revision,
                    ),
                  )
                }
              >
                Run & save internal consistency
              </button>
            </section>
          )}
          {result && <ResultSummary result={result} onOpen={onCompleted} />}
        </main>
      </div>
    </section>
  );
}
