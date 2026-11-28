// Measures: score a questionnaire (the main job) or check how items group (factor analysis).
// Scoring is one short form with a live preview; saving opens the scale's own page, where
// reliability, the one-factor check and reusable scoring code are already worked out.
import type { MeasuresDraft } from "../workspace/types";
import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import { useJobStep } from "../workspace/JobStore";
import type { DataSource } from "../services/dataSource";
import type {
  AnalysisRunResponse,
  DatasetReview,
  FactorRunSpec,
  ScaleApplySpec,
  ScaleStory,
} from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { draftDefaults } from "../workspace/types";
import { coefficient } from "./ScaleResultViewer";

const Plot = createPlotlyComponent(Plotly);

function ItemPicker({
  review,
  selected,
  onChange,
}: {
  review: DatasetReview;
  selected: string[];
  onChange: (items: string[]) => void;
}) {
  const [query, setQuery] = useState("");
  // Open while nothing is chosen; afterwards it stays as the user left it.
  const [open, setOpen] = useState(() => !selected.length);
  const eligible = useMemo(
    () =>
      review.columns
        .filter((item) => item.role === "questionnaire_item" || /^(int|float)/.test(item.dtype))
        .sort(
          (a, b) =>
            Number(b.role === "questionnaire_item") - Number(a.role === "questionnaire_item"),
        ),
    [review],
  );
  const shown = eligible.filter((item) => item.name.toLowerCase().includes(query.toLowerCase()));
  return (
    <section className="measure-step">
      <h3>Items</h3>
      <div className="selected-inputs">
        <div>
          {selected.length ? (
            selected.map((name) => (
              <button
                key={name}
                className="selection-chip"
                aria-label={`Remove item ${name}`}
                onClick={() => onChange(selected.filter((item) => item !== name))}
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
      {review.item_families.length > 0 && (
        <div className="measure-families">
          <span>Detected questionnaires:</span>
          {review.item_families.map((family) => (
            <button
              key={family.name}
              className="text-button"
              onClick={() => onChange(family.columns)}
              title={family.evidence.join(" · ")}
            >
              {family.name} ({family.columns.length} items)
            </button>
          ))}
        </div>
      )}
      <details
        className="model-picker"
        open={open}
        onToggle={(event) => setOpen(event.currentTarget.open)}
      >
        <summary>Choose items</summary>
        <div className="picker-toolbar">
          <label>
            Search columns
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Name…"
            />
          </label>
        </div>
        <div className="item-picker">
          {shown.map((item) => (
            <label key={item.name}>
              <input
                type="checkbox"
                checked={selected.includes(item.name)}
                onChange={(event) =>
                  onChange(
                    event.target.checked
                      ? [...selected, item.name]
                      : selected.filter((name) => name !== item.name),
                  )
                }
              />
              <span>
                {item.name}
                <small>
                  {item.role.replaceAll("_", " ")}
                  {item.missing ? ` · ${item.missing} missing` : ""}
                </small>
              </span>
            </label>
          ))}
          {!shown.length && <p className="muted">No numeric columns match.</p>}
        </div>
      </details>
    </section>
  );
}

function Preview({ story, busy }: { story?: ScaleStory | null; busy: boolean }) {
  const total = story?.scores[0];
  return (
    <aside className="measure-preview-panel" aria-label="Preview" aria-busy={busy}>
      <p className="overline">Preview · updates as you change the form</p>
      {!story ? (
        <p className="muted">
          {busy ? "Calculating…" : "Choose at least one item to see scores and reliability."}
        </p>
      ) : (
        <>
          <div className="measure-preview-facts">
            <div>
              <span>Scored</span>
              <strong>
                {total?.n_scored} of {total?.values.length}
              </strong>
            </div>
            <div>
              <span>Mean (SD)</span>
              <strong>
                {total?.mean?.toFixed(2) ?? "—"} ({total?.sd?.toFixed(2) ?? "—"})
              </strong>
            </div>
            <div>
              <span>α</span>
              <strong className={story.verdict === "check" ? "warn" : ""}>
                {coefficient(story.reliability.alpha)}
              </strong>
            </div>
          </div>
          {total && (
            <Plot
              data={
                [
                  {
                    type: "histogram",
                    x: total.values.filter((value) => value !== null),
                    marker: { color: "#5b63e0" },
                    hovertemplate: "%{x}: %{y} people<extra></extra>",
                  },
                ] as never
              }
              layout={
                {
                  margin: { l: 36, r: 8, t: 8, b: 30 },
                  bargap: 0.06,
                  showlegend: false,
                  autosize: true,
                } as never
              }
              config={{ displayModeBar: false, responsive: true } as never}
              useResizeHandler
              style={{ width: "100%", height: 170 }}
            />
          )}
          <p className="measure-preview-note">{story.headline}</p>
        </>
      )}
    </aside>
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
  // "Edit scale" and "Make a scale from these items" open Measures with a filled-in form.
  useEffect(() => {
    const key = `nlpsych-measures-seed:${projectInstanceId}`;
    const seed = sessionStorage.getItem(key);
    if (!seed) return;
    sessionStorage.removeItem(key);
    try {
      draft.update(JSON.parse(seed) as Partial<MeasuresDraft>);
    } catch {
      // A malformed seed is ignored; the form keeps its current values.
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectInstanceId]);
  const values = { ...draftDefaults.measures, ...draft.values };
  const mode = values.mode === "factor" ? "factor" : "score";
  const [preview, setPreview] = useState<AnalysisRunResponse>();
  const [previewing, setPreviewing] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useJobStep(projectInstanceId, "measures", {
    score: "Saving scale",
    assessment: "Number of factors",
    factor: "Factor analysis",
  });
  const mounted = useRef(true);
  useEffect(
    () => () => {
      mounted.current = false;
    },
    [],
  );
  async function reload() {
    setReview(await source.loadDatasetReview());
  }
  useEffect(() => {
    void reload().catch((reason) =>
      setError(reason instanceof Error ? reason.message : String(reason)),
    );
  }, [source]);
  // Start from the first confirmed questionnaire the dataset review found.
  useEffect(() => {
    if (!review || values.selected.length) return;
    const family =
      review.item_families.find((item) => ["accepted", "confirmed"].includes(item.status)) ??
      review.item_families[0];
    if (family) chooseItems(family.columns, `${family.name}_score`, "pristine");
  }, [review, values.selected.length]);

  const subscales = Object.fromEntries(
    values.subscales
      .filter((item) => item.name.trim() && item.items.length)
      .map((item) => [
        item.name.trim(),
        item.items.filter((name) => values.selected.includes(name)),
      ]),
  );
  const scaleSpec: ScaleApplySpec | null = review
    ? {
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
        reverse_items: values.reverse.filter((item) => values.selected.includes(item)),
        scoring: values.scoring,
        max_missing_fraction: values.missing,
        prorate: values.scoring === "sum" && values.prorate,
        subscales,
        multiplier: values.multiplier,
        offset: values.offset,
        expected_revision: review.revision,
      }
    : null;
  const signature = JSON.stringify(scaleSpec);
  // Live preview, debounced so typing does not fire a request per key.
  useEffect(() => {
    if (mode !== "score" || !scaleSpec || !scaleSpec.items.length || !scaleSpec.name.trim()) {
      setPreview(undefined);
      return;
    }
    let active = true;
    setPreviewing(true);
    const timer = window.setTimeout(() => {
      source
        .previewScale(scaleSpec)
        .then((response) => {
          if (!active) return;
          setPreview(response ?? undefined);
          setError("");
        })
        .catch((reason) => {
          if (!active) return;
          setPreview(undefined);
          setError(reason instanceof Error ? reason.message : String(reason));
        })
        .finally(() => active && setPreviewing(false));
    }, 350);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [signature, mode]);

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

  /** Picks items and sets the possible range from the answers actually in the data. */
  function chooseItems(items: string[], name?: string, status?: "pristine") {
    const observed = (currentReview ?? review)?.numeric_summary.filter((row) =>
      items.includes(String(row.variable)),
    );
    const lows = observed?.map((row) => Number(row.min)).filter(Number.isFinite) ?? [];
    const highs = observed?.map((row) => Number(row.max)).filter(Number.isFinite) ?? [];
    const family = (currentReview ?? review)?.item_families.find(
      (item) => item.columns.join() === items.join(),
    );
    const update = {
      selected: items,
      reverse:
        family && ["accepted", "confirmed"].includes(family.status)
          ? family.reverse_items
          : values.reverse.filter((item) => items.includes(item)),
      subscales: values.subscales.map((sub) => ({
        ...sub,
        items: sub.items.filter((item) => items.includes(item)),
      })),
      ...(lows.length && highs.length
        ? { minimum: Math.min(...lows), maximum: Math.max(...highs) }
        : {}),
      ...(name ? { scaleName: name } : {}),
    };
    if (status === "pristine") draft.replace({ ...values, ...update }, "pristine");
    else draft.update(update);
  }
  const story = preview?.story ?? undefined;
  const observedRange = (() => {
    const rows = review.numeric_summary.filter((row) =>
      values.selected.includes(String(row.variable)),
    );
    if (!rows.length) return null;
    return [
      Math.min(...rows.map((row) => Number(row.min))),
      Math.max(...rows.map((row) => Number(row.max))),
    ];
  })();
  const allowed = Math.floor(values.selected.length * values.missing + 1e-12);
  const toggleReverse = (item: string) =>
    draft.update({
      reverse: values.reverse.includes(item)
        ? values.reverse.filter((name) => name !== item)
        : [...values.reverse, item],
    });
  const factorSpec = (operation: "assessment" | "fit"): FactorRunSpec => ({
    name:
      operation === "assessment"
        ? `How many factors? (${values.selected.length} items)`
        : `${values.factors}-factor item structure`,
    items: values.selected,
    operation,
    correlation: values.correlation,
    n_factors: values.factors,
    extraction: values.extraction,
    rotation: values.factors === 1 ? "none" : values.rotation,
    score_method: values.scoreMethod,
    parallel_iterations: operation === "assessment" ? 100 : 50,
    seed: 42,
    apply_scores: operation === "fit" && values.applyFactorScores,
    score_prefix: values.factorPrefix,
    expected_revision: review.revision,
  });
  async function run(
    label: string,
    operation: () => Promise<AnalysisRunResponse | null>,
    openId?: (response: AnalysisRunResponse) => string | null,
  ) {
    setBusy(label);
    setError("");
    draft.mark("running");
    try {
      const response = await operation();
      if (response) {
        draft.mark("saved", response.analysis_id ?? undefined);
        await reload();
        await onChanged();
        const target = openId ? openId(response) : response.analysis_id;
        if (target && mounted.current) onCompleted?.(target);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }
  const nameTaken = review.scale_specs.some((item) => item.name === values.scaleName.trim());

  return (
    <section className="measures-workspace" aria-labelledby="measures-title">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Measures</p>
          <h1 id="measures-title">{mode === "score" ? "Score a scale" : "Check item structure"}</h1>
          <p className="model-lede">
            {mode === "score"
              ? "Pick the items, check their direction, save. Reliability and a one-factor check come with it."
              : "See how many things a set of items measures and which items go together."}
          </p>
        </div>
      </header>
      <div className="model-purpose" role="group" aria-label="What do you want to do?">
        {(
          [
            ["score", "Score a scale", "Items → one score per person"],
            ["factor", "Check item structure", "How many factors, which items"],
          ] as const
        ).map(([key, title, note]) => (
          <button
            key={key}
            className={mode === key ? "active" : ""}
            onClick={() => draft.update({ mode: key })}
          >
            <strong>{title}</strong>
            <span>{note}</span>
          </button>
        ))}
      </div>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      <div className="measure-columns">
        <div className="measure-form card">
          {mode === "score" && (
            <label className="measure-name">
              Scale name
              <input
                value={values.scaleName}
                onChange={(event) => draft.update({ scaleName: event.target.value })}
              />
              {nameTaken && (
                <small className="warn">
                  A scale with this name is already saved. Pick another name.
                </small>
              )}
            </label>
          )}
          <ItemPicker
            review={review}
            selected={values.selected}
            onChange={(items) => chooseItems(items)}
          />
          {mode === "score" ? (
            <>
              <section className="measure-step">
                <h3>Answer range</h3>
                <div className="measure-range">
                  <span>Answers can run from</span>
                  <input
                    aria-label="Lowest possible answer"
                    type="number"
                    value={values.minimum}
                    onChange={(event) => draft.update({ minimum: Number(event.target.value) })}
                  />
                  <span>to</span>
                  <input
                    aria-label="Highest possible answer"
                    type="number"
                    value={values.maximum}
                    onChange={(event) => draft.update({ maximum: Number(event.target.value) })}
                  />
                  {observedRange && (
                    <small className="muted">
                      In your data: {observedRange[0]} to {observedRange[1]}
                    </small>
                  )}
                </div>
              </section>
              <section className="measure-step">
                <h3>Reverse-keyed items</h3>
                {story?.suggestions.map((suggestion) => (
                  <div className="measure-suggestion" key={suggestion.item}>
                    <span>
                      <strong>{suggestion.item}</strong> runs opposite to the other items (fit{" "}
                      {coefficient(suggestion.item_total)}).
                      {suggestion.action === "reverse" ? " Reverse it?" : " Undo its reversal?"}
                    </span>
                    <button className="button small" onClick={() => toggleReverse(suggestion.item)}>
                      {suggestion.action === "reverse"
                        ? `Reverse ${suggestion.item}`
                        : "Undo reversal"}
                    </button>
                  </div>
                ))}
                <div className="chip-toggle-row">
                  {values.selected.map((item) => (
                    <button
                      key={item}
                      className={`chip-toggle ${values.reverse.includes(item) ? "on" : ""}`}
                      aria-pressed={values.reverse.includes(item)}
                      onClick={() => toggleReverse(item)}
                    >
                      {item}
                    </button>
                  ))}
                </div>
                <small className="muted">
                  Reversed items are scored as {values.minimum} + {values.maximum} − answer.
                </small>
              </section>
              <section className="measure-step">
                <div className="measure-step-head">
                  <h3>Subscales</h3>
                  <button
                    className="text-button"
                    onClick={() =>
                      draft.update({ subscales: [...values.subscales, { name: "", items: [] }] })
                    }
                  >
                    ＋ Add a subscale
                  </button>
                </div>
                {!values.subscales.length && (
                  <small className="muted">
                    Optional: named subsets of the items, each saved as its own score.
                  </small>
                )}
                {values.subscales.map((subscale, index) => (
                  <div className="measure-subscale" key={index}>
                    <div className="measure-subscale-head">
                      <input
                        aria-label={`Subscale ${index + 1} name`}
                        placeholder="Subscale name"
                        value={subscale.name}
                        onChange={(event) =>
                          draft.update({
                            subscales: values.subscales.map((item, position) =>
                              position === index ? { ...item, name: event.target.value } : item,
                            ),
                          })
                        }
                      />
                      <button
                        className="text-button"
                        onClick={() =>
                          draft.update({
                            subscales: values.subscales.filter((_, position) => position !== index),
                          })
                        }
                      >
                        Remove
                      </button>
                    </div>
                    <div className="chip-toggle-row">
                      {values.selected.map((item) => {
                        const on = subscale.items.includes(item);
                        return (
                          <button
                            key={item}
                            className={`chip-toggle ${on ? "on" : ""}`}
                            aria-pressed={on}
                            onClick={() =>
                              draft.update({
                                subscales: values.subscales.map((value, position) =>
                                  position === index
                                    ? {
                                        ...value,
                                        items: on
                                          ? value.items.filter((name) => name !== item)
                                          : [...value.items, item],
                                      }
                                    : value,
                                ),
                              })
                            }
                          >
                            {item}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </section>
              <section className="measure-step">
                <h3>Combine answers by</h3>
                <div className="segmented" role="radiogroup" aria-label="Combine answers by">
                  {(["mean", "sum"] as const).map((key) => (
                    <button
                      key={key}
                      role="radio"
                      aria-checked={values.scoring === key}
                      className={values.scoring === key ? "active" : ""}
                      onClick={() => draft.update({ scoring: key })}
                    >
                      {key === "mean" ? "Mean" : "Sum"}
                    </button>
                  ))}
                </div>
              </section>
              <p className="model-defaults">
                {allowed} of {values.selected.length || "the"} items may be missing per person ·{" "}
                {values.scoring === "sum" && values.prorate ? "prorated" : "no prorating"} ·{" "}
                {values.multiplier !== 1 || values.offset !== 0
                  ? `rescaled × ${values.multiplier} + ${values.offset}`
                  : "no rescaling"}
              </p>
              <details className="model-advanced">
                <summary>Change settings</summary>
                <div className="model-fields">
                  <label>
                    Missing items allowed per person
                    <select
                      value={allowed}
                      onChange={(event) => {
                        const count = Number(event.target.value);
                        draft.update({
                          missing: values.selected.length ? count / values.selected.length : 0,
                        });
                      }}
                    >
                      {Array.from({ length: Math.max(1, values.selected.length) }, (_, count) => (
                        <option key={count} value={count}>
                          {count === 0 ? "None" : `${count} of ${values.selected.length}`}
                        </option>
                      ))}
                    </select>
                  </label>
                  {values.scoring === "sum" && (
                    <label className="check">
                      <input
                        type="checkbox"
                        checked={values.prorate}
                        onChange={(event) => draft.update({ prorate: event.target.checked })}
                      />
                      Prorate partial sums (observed mean × item count)
                    </label>
                  )}
                  <label>
                    Multiply scores by
                    <input
                      type="number"
                      value={values.multiplier}
                      onChange={(event) => draft.update({ multiplier: Number(event.target.value) })}
                    />
                  </label>
                  <label>
                    Then add
                    <input
                      type="number"
                      value={values.offset}
                      onChange={(event) => draft.update({ offset: Number(event.target.value) })}
                    />
                  </label>
                </div>
                <div className="measure-item-rules">
                  <div className="rule-head">
                    <span>Item-specific range</span>
                    <span>Lowest</span>
                    <span>Highest</span>
                  </div>
                  {values.selected.map((item) => {
                    const range = values.itemRanges[item] ?? [values.minimum, values.maximum];
                    const set = (position: 0 | 1, value: number) =>
                      draft.update({
                        itemRanges: {
                          ...values.itemRanges,
                          [item]: position === 0 ? [value, range[1]] : [range[0], value],
                        },
                      });
                    return (
                      <div key={item}>
                        <strong>{item}</strong>
                        <input
                          aria-label={`${item} lowest`}
                          type="number"
                          value={range[0]}
                          onChange={(event) => set(0, Number(event.target.value))}
                        />
                        <input
                          aria-label={`${item} highest`}
                          type="number"
                          value={range[1]}
                          onChange={(event) => set(1, Number(event.target.value))}
                        />
                      </div>
                    );
                  })}
                </div>
              </details>
              <div className="measure-actions">
                <button
                  className="button primary"
                  disabled={
                    Boolean(busy) ||
                    !values.selected.length ||
                    !values.scaleName.trim() ||
                    nameTaken ||
                    !preview
                  }
                  onClick={() =>
                    scaleSpec &&
                    void run(
                      "score",
                      () => source.applyScale(scaleSpec),
                      () => `scale:${encodeURIComponent(values.scaleName.trim())}`,
                    )
                  }
                >
                  {busy === "score" ? "Saving…" : "Save scale"}
                </button>
                <small className="muted">
                  Adds {values.scaleName || "the score"}
                  {Object.keys(subscales).length
                    ? ` and ${Object.keys(subscales).length} subscale score(s)`
                    : ""}{" "}
                  as variables and opens the scale's page.
                </small>
              </div>
            </>
          ) : (
            <>
              <section className="measure-step">
                <h3>Number of factors to fit</h3>
                <div className="measure-range">
                  <input
                    aria-label="Factors"
                    type="number"
                    min="1"
                    max={Math.max(1, values.selected.length - 1)}
                    value={values.factors}
                    onChange={(event) => draft.update({ factors: Number(event.target.value) })}
                  />
                  <small className="muted">
                    Not sure? Run "How many factors?" first: parallel analysis and MAP suggest a
                    number.
                  </small>
                </div>
              </section>
              <p className="model-defaults">
                {values.extraction === "pa" ? "Principal axis" : "Maximum likelihood"} ·{" "}
                {values.factors === 1 ? "no rotation" : `${values.rotation} rotation`} ·{" "}
                {values.correlation} correlations ·{" "}
                {values.applyFactorScores && values.scoreMethod !== "none"
                  ? "factor scores saved"
                  : "no factor scores"}
              </p>
              <details className="model-advanced">
                <summary>Change settings</summary>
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
                      <option value="auto">Automatic (polychoric for ordinal items)</option>
                      <option value="heterogeneous">Heterogeneous</option>
                    </select>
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
                    Factor scores
                    <select
                      value={values.scoreMethod}
                      onChange={(event) =>
                        draft.update({
                          scoreMethod: event.target.value as typeof values.scoreMethod,
                        })
                      }
                    >
                      <option value="regression">Regression</option>
                      <option value="bartlett">Bartlett</option>
                      <option value="none">None</option>
                    </select>
                  </label>
                  <label>
                    Score name prefix
                    <input
                      value={values.factorPrefix}
                      disabled={!values.applyFactorScores || values.scoreMethod === "none"}
                      onChange={(event) => draft.update({ factorPrefix: event.target.value })}
                    />
                  </label>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={values.applyFactorScores}
                      disabled={values.scoreMethod === "none"}
                      onChange={(event) =>
                        draft.update({ applyFactorScores: event.target.checked })
                      }
                    />
                    Save factor scores as variables (only after an admissible fit)
                  </label>
                </div>
                {values.extraction === "ml" && values.correlation !== "pearson" && (
                  <div className="inline-note error">
                    Maximum likelihood needs Pearson correlations here.
                  </div>
                )}
              </details>
              <div className="measure-actions">
                <button
                  className="button"
                  disabled={Boolean(busy) || values.selected.length < 3}
                  onClick={() =>
                    void run("assessment", () => source.runFactor(factorSpec("assessment")))
                  }
                >
                  {busy === "assessment" ? "Checking…" : "How many factors?"}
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
                  {busy === "factor"
                    ? "Fitting…"
                    : `Fit ${values.factors} factor${values.factors === 1 ? "" : "s"}`}
                </button>
                {values.selected.length < 3 && (
                  <small className="muted">Choose at least three items.</small>
                )}
              </div>
            </>
          )}
        </div>
        {mode === "score" && <Preview story={story} busy={previewing} />}
      </div>
    </section>
  );
}
