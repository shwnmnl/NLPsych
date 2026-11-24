import { useEffect, useMemo, useRef, useState } from "react";
import type { DataSource } from "../services/dataSource";
import type { DatasetReview, LanguagePreviewResponse } from "../types/contracts";

const roles = [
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
];
const languages = [
  "English",
  "French",
  "Spanish",
  "German",
  "Italian",
  "Dutch",
  "Portuguese",
  "Multilingual / unknown",
];
type RepresentationStrategy = "truncate" | "chunk_mean" | "chunk_weighted";

export function DataReview({
  source,
  focusRequest = 0,
  preview,
  provisionalState,
  provisionalError,
  textField,
  onPreparePreview,
  onChanged,
  onFinished,
}: {
  source: DataSource;
  focusRequest?: number;
  preview?: LanguagePreviewResponse;
  provisionalState: "idle" | "working" | "ready" | "blocked";
  provisionalError: string;
  textField: string;
  onPreparePreview: () => void;
  onChanged: () => Promise<void>;
  onFinished: (representationId?: string) => void;
}) {
  const [review, setReview] = useState<DatasetReview | null>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState("");
  const [variableQuery, setVariableQuery] = useState("");
  const [reviewOpen, setReviewOpen] = useState(true);
  const [strategy, setStrategy] = useState<RepresentationStrategy>("truncate");
  const [normalize, setNormalize] = useState(true);
  const [acknowledge, setAcknowledge] = useState(false);
  const initializedProject = useRef("");
  const rootRef = useRef<HTMLElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);

  async function reload() {
    setReview(await source.loadDatasetReview());
  }
  useEffect(() => {
    void reload().catch((reason) =>
      setError(reason instanceof Error ? reason.message : String(reason)),
    );
  }, [source]);
  useEffect(() => {
    if (!review || initializedProject.current === review.project_id) return;
    initializedProject.current = review.project_id;
    const openFindings = review.diagnostics.filter((item) => item.review_status === "Open").length;
    const unconfirmedLanguages = review.columns.filter(
      (item) => item.role === "text" && !item.language_confirmed,
    ).length;
    const suggestedFamilies = review.item_families.filter(
      (item) => item.status === "suggested",
    ).length;
    setReviewOpen(openFindings + unconfirmedLanguages + suggestedFamilies > 0);
  }, [review]);
  useEffect(() => {
    if (!focusRequest) return;
    let focusFrame = 0;
    const frame = window.requestAnimationFrame(() => {
      focusFrame = window.requestAnimationFrame(() => {
        const reduceMotion =
          typeof window.matchMedia === "function" &&
          window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        const scroll = rootRef.current?.scrollIntoView;
        if (typeof scroll === "function")
          scroll.call(rootRef.current, {
            block: "start",
            behavior: reduceMotion ? "auto" : "smooth",
          });
        headingRef.current?.focus({ preventScroll: true });
      });
    });
    return () => {
      window.cancelAnimationFrame(frame);
      if (focusFrame) window.cancelAnimationFrame(focusFrame);
    };
  }, [focusRequest, review]);
  const visibleColumns = useMemo(() => {
    const needle = variableQuery.trim().toLowerCase();
    return (
      review?.columns.filter(
        (item) =>
          !needle || `${item.name} ${item.role} ${item.dtype}`.toLowerCase().includes(needle),
      ) ?? []
    );
  }, [review, variableQuery]);

  if (review === undefined)
    return (
      <section ref={rootRef} className="card data-review">
        <h2 ref={headingRef} tabIndex={-1}>
          Loading data review…
        </h2>
      </section>
    );
  if (review === null)
    return (
      <section ref={rootRef} className="card data-review">
        <h2 ref={headingRef} tabIndex={-1}>
          Dataset review
        </h2>
        <p>Available in the local Python application.</p>
      </section>
    );
  const activeReview = review;
  const openFindings = review.diagnostics.filter((item) => item.review_status === "Open").length;
  const unconfirmedLanguages = review.columns.filter(
    (item) => item.role === "text" && !item.language_confirmed,
  ).length;
  const suggestedFamilies = review.item_families.filter(
    (item) => item.status === "suggested",
  ).length;
  const actionableChecks = openFindings + unconfirmedLanguages + suggestedFamilies;
  const truncationPercent = (preview?.exceeding_fraction ?? 0) * 100;
  const truncationNeedsAcknowledgement =
    strategy === "truncate" && Boolean(preview?.exceeding_fraction);

  async function changeRole(column: string, role: string) {
    setBusy(column);
    setError("");
    try {
      await source.updateRole(column, role, activeReview.revision);
      await reload();
      await onChanged();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      await reload();
    } finally {
      setBusy("");
    }
  }
  async function markReviewed(key: string, fingerprint: string) {
    setBusy(key);
    setError("");
    try {
      await source.reviewAudit(
        key,
        "Reviewed—keep as is",
        "Reviewed in the React data workspace.",
        fingerprint,
        activeReview.revision,
      );
      await reload();
      await onChanged();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      await reload();
    } finally {
      setBusy("");
    }
  }
  async function confirmLanguage(column: string, language: string) {
    setBusy(column);
    setError("");
    try {
      await source.confirmTextLanguage(
        column,
        language === "Multilingual / unknown" ? "xx" : language,
        activeReview.revision,
      );
      await reload();
      await onChanged();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      await reload();
    } finally {
      setBusy("");
    }
  }
  async function decideFamily(name: string, decision: "accept" | "reject", columns: string[]) {
    setBusy(`family:${name}`);
    setError("");
    try {
      await source.decideItemFamily(name, decision, columns, activeReview.revision);
      await reload();
      await onChanged();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      await reload();
    } finally {
      setBusy("");
    }
  }
  async function finishReview(saveRepresentation: boolean) {
    setBusy("finish");
    setError("");
    try {
      let finishRevision = activeReview.revision;
      let representationId: string | undefined;
      if (saveRepresentation && textField) {
        const currentPreview =
          preview?.project_revision === activeReview.revision
            ? preview
            : await source.previewLanguage([textField], "sentence-transformers/all-MiniLM-L6-v2");
        if (!currentPreview)
          throw new Error("Prepare the local text representation before finishing review.");
        if (strategy === "truncate" && currentPreview.exceeding_fraction > 0 && !acknowledge)
          throw new Error("Acknowledge the reported truncation, or choose a chunking strategy.");
        const saved = await source.runRepresentation({
          strategy,
          normalize,
          acknowledge_truncation: acknowledge,
          batch_size: 16,
          name: `${textField} · reviewed MiniLM representation`,
          expected_revision: currentPreview.project_revision,
        });
        if (!saved) throw new Error("The local representation could not be saved.");
        finishRevision = saved.project.revision;
        representationId = saved.analysis_id ?? undefined;
      }
      await source.finishDatasetReview(finishRevision);
      await onChanged();
      onFinished(representationId);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      await reload();
    } finally {
      setBusy("");
    }
  }
  async function exportFrame(frame: "source" | "working") {
    const result = await source.exportData(frame);
    if (!result) return;
    const url = URL.createObjectURL(result.blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = result.filename;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 500);
  }

  return (
    <section ref={rootRef} className="data-review" aria-labelledby="data-review-title">
      <div className="section-heading">
        <div>
          <p className="overline">Source / working distinction</p>
          <h2 ref={headingRef} tabIndex={-1} id="data-review-title">
            Dataset review
          </h2>
          <p>
            Resolve any metadata decisions, then turn the preliminary local encoding into the first
            reusable text representation.
          </p>
        </div>
        <span className={`badge ${review.review_status === "complete" ? "success" : ""}`}>
          {review.review_status === "complete"
            ? "Review checkpoint complete"
            : actionableChecks
              ? `${actionableChecks} check${actionableChecks === 1 ? "" : "s"} to review`
              : "No checks require attention"}
        </span>
      </div>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      <div className="review-metrics">
        <span>
          <strong>{review.source_rows}</strong> rows
        </span>
        <span>
          <strong>{review.source_columns}</strong> source columns
        </span>
        <span>
          <strong>{review.working_columns}</strong> working columns
        </span>
        <span>
          <strong>{actionableChecks}</strong> actionable checks
        </span>
      </div>
      <section className="card review-container">
        <header>
          <div>
            <p className="overline">Review</p>
            <h3>
              {actionableChecks
                ? "Roles, language and data quality"
                : "No metadata decisions require attention"}
            </h3>
            <p>
              {actionableChecks
                ? "Source values remain immutable; these are project metadata and review decisions."
                : "Detected roles and confirmed language are ready. Expand only if you want to inspect or change them."}
            </p>
          </div>
          <button
            className="button"
            aria-expanded={reviewOpen}
            onClick={() => setReviewOpen((open) => !open)}
          >
            {reviewOpen ? "Collapse checks" : "Inspect checks"}
          </button>
        </header>
        {reviewOpen && (
          <div className="review-container-body">
            <div className="review-actions">
              <button className="button small" onClick={() => void exportFrame("source")}>
                Export source · all rows
              </button>
              <button className="button small" onClick={() => void exportFrame("working")}>
                Export working · all rows
              </button>
            </div>
            <div className="review-grid">
              <div className="card">
                <div className="section-heading">
                  <h3>Variable roles</h3>
                  <label>
                    Search variables
                    <input
                      value={variableQuery}
                      onChange={(event) => setVariableQuery(event.target.value)}
                    />
                  </label>
                </div>
                <div className="role-table" role="table" aria-label="Variable roles">
                  {visibleColumns.map((column) => (
                    <div className="role-row" role="row" key={column.name}>
                      <div>
                        <strong>{column.name}</strong>
                        <small>
                          {column.dtype} · {column.missing} missing · {column.unique} unique
                        </small>
                        {column.role === "text" && (
                          <small>
                            {column.language_confirmed
                              ? `Confirmed: ${column.language}`
                              : `Language unconfirmed${column.suggested_language ? ` · suggested ${column.suggested_language}` : ""}`}
                          </small>
                        )}
                      </div>
                      <div className="role-controls">
                        <select
                          aria-label={`Role for ${column.name}`}
                          value={column.role}
                          disabled={Boolean(busy)}
                          onChange={(event) => void changeRole(column.name, event.target.value)}
                        >
                          {roles.map((role) => (
                            <option key={role} value={role}>
                              {role.replaceAll("_", " ")}
                            </option>
                          ))}
                        </select>
                        {column.role === "text" && (
                          <select
                            aria-label={`Language for ${column.name}`}
                            value={
                              column.language_confirmed
                                ? column.language === "xx"
                                  ? "Multilingual / unknown"
                                  : column.language
                                : ""
                            }
                            disabled={Boolean(busy)}
                            onChange={(event) =>
                              void confirmLanguage(column.name, event.target.value)
                            }
                          >
                            <option value="" disabled>
                              Confirm language…
                            </option>
                            {languages.map((language) => (
                              <option key={language}>{language}</option>
                            ))}
                          </select>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
              <div className="card">
                <h3>Quality findings</h3>
                <div className="finding-list">
                  {review.diagnostics.length ? (
                    review.diagnostics.map((item) => (
                      <article key={item.key} className={`finding ${item.severity}`}>
                        <div>
                          <strong>{item.code.replaceAll("_", " ")}</strong>
                          <p>{item.message}</p>
                          {item.review_note && <small>{item.review_note}</small>}
                        </div>
                        <button
                          className="button small"
                          disabled={Boolean(busy) || item.review_status !== "Open"}
                          onClick={() => void markReviewed(item.key, item.fingerprint)}
                        >
                          {item.review_status === "Open" ? "Mark reviewed" : item.review_status}
                        </button>
                      </article>
                    ))
                  ) : (
                    <p>No audit findings.</p>
                  )}
                </div>
              </div>
            </div>
            {review.item_families.length > 0 && (
              <div className="card family-review">
                <h3>Questionnaire-family suggestions</h3>
                {review.item_families.map((family) => (
                  <article key={family.name}>
                    <div>
                      <strong>{family.name}</strong>
                      <small>
                        {family.columns.join(", ")} · {family.confidence ?? "reviewed"} confidence
                      </small>
                      <p>{family.evidence.join(" ")}</p>
                    </div>
                    <span className="chip">{family.status}</span>
                    {family.status === "suggested" && (
                      <div className="button-row">
                        <button
                          className="button small"
                          disabled={Boolean(busy)}
                          onClick={() => void decideFamily(family.name, "accept", family.columns)}
                        >
                          Confirm family
                        </button>
                        <button
                          className="button small"
                          disabled={Boolean(busy)}
                          onClick={() => void decideFamily(family.name, "reject", family.columns)}
                        >
                          Not a family
                        </button>
                      </div>
                    )}
                  </article>
                ))}
              </div>
            )}
          </div>
        )}
      </section>
      {textField && (
        <section
          className="card review-representation"
          aria-labelledby="first-representation-title"
        >
          <div className="section-heading">
            <div>
              <p className="overline">First reusable language object</p>
              <h3 id="first-representation-title">Save the preliminary text representation</h3>
              <p>
                The cached local MiniLM encoding behind the preliminary map can become a saved
                project object. Additional models and comparisons remain available in Language.
              </p>
            </div>
            {preview?.cached_representation_id && (
              <span className="badge success">Matching saved representation found</span>
            )}
          </div>
          {preview ? (
            <>
              <div className="review-metrics">
                <span>
                  <strong>{preview.documents}</strong> represented texts
                </span>
                <span>
                  <strong>{preview.excluded_text_cells}</strong> excluded cells
                </span>
                <span>
                  <strong>{preview.content_limit}</strong> token content limit
                </span>
                <span>
                  <strong>{truncationPercent.toFixed(1)}%</strong> exceed limit
                </span>
              </div>
              <div className="language-control-grid">
                <label>
                  Long-text handling
                  <select
                    value={strategy}
                    onChange={(event) => {
                      setStrategy(event.target.value as RepresentationStrategy);
                      setAcknowledge(false);
                    }}
                  >
                    <option value="truncate">Explicit truncation</option>
                    <option value="chunk_mean">Chunk · equal mean</option>
                    <option value="chunk_weighted">Chunk · token-weighted mean</option>
                  </select>
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={normalize}
                    onChange={(event) => setNormalize(event.target.checked)}
                  />
                  Final L2 normalization
                </label>
              </div>
              {preview.exceeding_fraction > 0 ? (
                <div className="inline-note warning">
                  The preliminary map used explicit truncation for {truncationPercent.toFixed(1)}%
                  of eligible texts. Choose how the saved representation handles those texts.
                </div>
              ) : (
                <div className="inline-note">
                  No eligible text exceeded the model content limit; the preliminary representation
                  used the full text.
                </div>
              )}
              {truncationNeedsAcknowledgement && (
                <label className="check">
                  <input
                    type="checkbox"
                    checked={acknowledge}
                    onChange={(event) => setAcknowledge(event.target.checked)}
                  />
                  I acknowledge the reported truncation for the saved representation
                </label>
              )}
            </>
          ) : (
            <div className={`provisional-map-state ${provisionalState}`} role="status">
              <strong>
                {provisionalState === "working"
                  ? "Preparing the local representation…"
                  : "A reusable representation has not been prepared"}
              </strong>
              <p>
                {provisionalState === "working"
                  ? "The participant and text table remains available while the cached local model runs."
                  : provisionalError ||
                    "Prepare the local preview to inspect long-text handling before saving a representation."}
              </p>
              {provisionalState !== "working" && (
                <button className="button" onClick={onPreparePreview}>
                  Prepare local representation
                </button>
              )}
            </div>
          )}
        </section>
      )}
      <div className="finish-review">
        <div>
          <strong>
            {preview && textField
              ? "Finish review and save the first representation"
              : "Finish this review checkpoint"}
          </strong>
          <p>
            {preview && textField
              ? "Saves a reusable scientific object with the selected long-text and normalization settings, then returns to Working Data."
              : textField
                ? "No representation is ready. Finishing now records metadata decisions only."
                : "Records the current role, language, finding and questionnaire-family decisions."}
          </p>
        </div>
        <div className="button-row">
          {textField && !preview && provisionalState !== "working" && (
            <button
              className="button"
              disabled={Boolean(busy)}
              onClick={() => void finishReview(false)}
            >
              Finish without representation
            </button>
          )}
          <button
            className="button primary"
            disabled={
              Boolean(busy) ||
              (Boolean(textField) && (!preview || (truncationNeedsAcknowledgement && !acknowledge)))
            }
            onClick={() => void finishReview(Boolean(textField && preview))}
          >
            {busy === "finish"
              ? "Saving…"
              : preview && textField
                ? "Finish review & save representation"
                : "Finish review"}
          </button>
        </div>
      </div>
    </section>
  );
}
