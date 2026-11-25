import { useEffect, useMemo, useRef, useState } from "react";
import { useJobStep } from "../workspace/JobStore";
import type { DataSource } from "../services/dataSource";
import type {
  AnalysisRunResponse,
  DatasetReview,
  LanguageModelInfo,
  LanguagePreviewResponse,
  ProjectResponse,
} from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { draftDefaults, type LanguageDraft } from "../workspace/types";
import { ScientificTable } from "./ScientificTable";

type LengthMode = NonNullable<LanguageDraft["lengthMode"]>;

function inheritedLengthMode(strategy: LanguageDraft["strategy"]): LengthMode {
  if (strategy === "truncate") return "beginning";
  if (strategy === "chunk_mean") return "equal_chunks";
  return "preserve";
}

function resolvedStrategy(
  mode: LengthMode,
  preview?: LanguagePreviewResponse,
): LanguageDraft["strategy"] {
  if (mode === "beginning") return "truncate";
  if (mode === "equal_chunks") return "chunk_mean";
  if (mode === "preserve") return "chunk_weighted";
  return preview?.exceeding_fraction ? "chunk_weighted" : "truncate";
}

function formatDownloadSize(megabytes: number): string {
  return megabytes >= 1000 ? `about ${(megabytes / 1000).toFixed(1)} GB` : `about ${megabytes} MB`;
}

function formatTokenLimit(tokens: number): string {
  return tokens >= 1000
    ? `${(tokens / 1000).toLocaleString(undefined, { maximumFractionDigits: 1 })}k tokens`
    : `${tokens} tokens`;
}

function modelFromCatalog(models: LanguageModelInfo[], modelId: string) {
  return models.find((item) => item.id === modelId);
}

export function LanguageWorkspace({
  source,
  project,
  projectInstanceId,
  onChanged,
  onOpenResult,
}: {
  source: DataSource;
  project: ProjectResponse;
  projectInstanceId: string;
  onChanged: (focusObjectId?: string) => Promise<void>;
  onOpenResult: (id: string) => void;
}) {
  const [review, setReview] = useState<DatasetReview | null>();
  const [models, setModels] = useState<LanguageModelInfo[]>([]);
  const [preview, setPreview] = useState<LanguagePreviewResponse>();
  const [representation, setRepresentation] = useState<AnalysisRunResponse>();
  const [selectedRepresentation, setSelectedRepresentation] = useState("");
  const [comparisonTarget, setComparisonTarget] = useState("");
  const [error, setError] = useState("");
  const autoAttempt = useRef("");
  const draft = useActivityDraft(projectInstanceId, "language", draftDefaults.language);
  const { fields, modelId, strategy, normalize, acknowledge } = draft.values;
  const lengthMode = draft.values.lengthMode ?? inheritedLengthMode(strategy);
  const activeField = fields[0] ?? "";
  const [busy, setBusy] = useJobStep(projectInstanceId, "language", {
    encode: `Embeddings · ${modelId.split("/").at(-1)}`,
    alternate: "Second representation",
    compare: "Representation comparison",
    download: `Download · ${modelId.split("/").at(-1)}`,
  });

  async function reloadReview() {
    setReview(await source.loadDatasetReview());
  }
  async function reloadModels() {
    setModels((await source.loadLanguageModels())?.models ?? []);
  }
  useEffect(() => {
    void Promise.all([reloadReview(), reloadModels()]).catch((reason) =>
      setError(reason instanceof Error ? reason.message : String(reason)),
    );
  }, [source]);

  const textFields = useMemo(
    () => review?.columns.filter((item) => item.role === "text") ?? [],
    [review],
  );
  const representations = project.objects.filter(
    (item) => item.kind === "representation" && !["stale", "archived"].includes(item.status),
  );
  const comparisons = project.objects.filter(
    (item) =>
      item.analysis_type === "representation_comparison" &&
      !["stale", "archived"].includes(item.status),
  );
  const compatibleRepresentations = representations.filter((item) =>
    item.parent_ids.some(
      (parent) => parent === `variable:${activeField}` || parent.endsWith(`:${activeField}`),
    ),
  );
  const activeModel = modelFromCatalog(models, modelId);
  const targetModelId = comparisonTarget.startsWith("model:") ? comparisonTarget.slice(6) : "";
  const targetRepresentationId = comparisonTarget.startsWith("saved:")
    ? comparisonTarget.slice(6)
    : "";
  const targetModel = modelFromCatalog(models, targetModelId);
  const groupedModels = useMemo(
    () =>
      Object.entries(
        models.reduce<Record<string, LanguageModelInfo[]>>((groups, item) => {
          (groups[item.group] ??= []).push(item);
          return groups;
        }, {}),
      ),
    [models],
  );

  useEffect(() => {
    if (!activeField && textFields[0])
      draft.replace({ ...draft.values, fields: [textFields[0].name] }, "pristine");
  }, [activeField, textFields]);
  useEffect(() => {
    if (!selectedRepresentation && compatibleRepresentations[0])
      setSelectedRepresentation(compatibleRepresentations[0].id);
  }, [compatibleRepresentations.length, selectedRepresentation, activeField]);
  useEffect(() => {
    const savedCandidate = compatibleRepresentations.find(
      (item) => item.id !== selectedRepresentation,
    );
    const modelCandidate =
      models.find((item) => item.available && item.id !== modelId && item.installed) ??
      models.find((item) => item.available && item.id !== modelId);
    const currentValid = targetRepresentationId
      ? compatibleRepresentations.some(
          (item) => item.id === targetRepresentationId && item.id !== selectedRepresentation,
        )
      : Boolean(
          targetModelId &&
          targetModelId !== modelId &&
          models.some((item) => item.id === targetModelId && item.available),
        );
    if (!currentValid) {
      setComparisonTarget(
        savedCandidate
          ? `saved:${savedCandidate.id}`
          : modelCandidate
            ? `model:${modelCandidate.id}`
            : "",
      );
    }
  }, [models, modelId, selectedRepresentation, compatibleRepresentations.length, comparisonTarget]);
  useEffect(() => {
    const key = `nlpsych-language-compare-seed:${projectInstanceId}`;
    const seed = sessionStorage.getItem(key);
    if (seed && representations.some((item) => item.id === seed)) {
      setSelectedRepresentation(seed);
      sessionStorage.removeItem(key);
    }
  }, [projectInstanceId, representations.length]);
  useEffect(() => {
    if (
      source.mode !== "local" ||
      !activeField ||
      !review ||
      models.length === 0 ||
      !activeModel?.installed
    )
      return;
    const key = `${projectInstanceId}:${project.revision}:${activeField}:${modelId}`;
    if (autoAttempt.current === key) return;
    autoAttempt.current = key;
    void loadPreview(true);
  }, [activeField, modelId, projectInstanceId, review, source.mode, models]);

  if (source.mode === "static") {
    return (
      <section className="language-workspace language-shell" aria-labelledby="language-title">
        <header className="language-header">
          <div>
            <p className="overline">Example project</p>
            <h2 id="language-title">Language representations</h2>
            <p>
              These representations were computed in advance. This demo runs no models and downloads
              nothing.
            </p>
          </div>
          <span className="badge">Read-only</span>
        </header>
        <div className="language-static-grid">
          <section className="card">
            <p className="overline">Representation</p>
            <h3>{representations[0]?.name ?? "Prepared representation"}</h3>
            <p>
              Each response's numerical representation, with the model, text field and coverage
              recorded.
            </p>
            {representations[0] && (
              <button
                className="button primary"
                onClick={() => onOpenResult(representations[0].id)}
              >
                Inspect representation
              </button>
            )}
          </section>
          <section className="card">
            <p className="overline">Comparison</p>
            <h3>{comparisons[0]?.name ?? "Representation sensitivity"}</h3>
            <p>How similarly two representations arrange the same responses.</p>
            {comparisons[0] && (
              <button className="button" onClick={() => onOpenResult(comparisons[0].id)}>
                Inspect comparison
              </button>
            )}
          </section>
        </div>
      </section>
    );
  }
  if (review === undefined)
    return (
      <section className="card language-workspace">
        <h2>Loading Language…</h2>
      </section>
    );
  if (review === null || !textFields.length) return null;

  async function loadPreview(automatic = false) {
    if (!activeField) return;
    setBusy("preview");
    setError("");
    setPreview(undefined);
    setRepresentation(undefined);
    try {
      const response = await source.previewLanguage([activeField], modelId, false);
      if (response) setPreview(response);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      if (!automatic) draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  async function downloadModel(item: LanguageModelInfo | undefined) {
    if (!item || !item.available) return;
    if (
      !window.confirm(
        `Download ${item.label} (${formatDownloadSize(item.approx_download_mb)}) for local use? The exact transfer and disk use can vary by model format.`,
      )
    )
      return;
    setBusy(`download:${item.id}`);
    setError("");
    try {
      await source.downloadLanguageModel(item.id);
      await reloadModels();
      if (item.id === modelId) await loadPreview();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }

  async function encode() {
    if (!preview) return;
    const effective = resolvedStrategy(lengthMode, preview);
    setBusy("encode");
    setError("");
    draft.mark("running");
    try {
      const response = await source.runRepresentation({
        strategy: effective,
        normalize,
        acknowledge_truncation: effective === "truncate" ? acknowledge : false,
        batch_size: 16,
        name: `${activeField} · ${modelId.split("/").at(-1)}`,
        expected_revision: preview.project_revision,
      });
      if (response) {
        setRepresentation(response);
        setSelectedRepresentation(response.analysis_id ?? "");
        draft.mark("saved", response.analysis_id ?? undefined);
        await onChanged();
        await reloadReview();
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  async function compareRepresentations() {
    if (!selectedRepresentation || !comparisonTarget) return;
    setBusy(targetModelId ? "alternate" : "compare");
    setError("");
    draft.mark("running");
    try {
      let comparisonId = targetRepresentationId;
      let expectedRevision = project.revision;
      if (targetModelId) {
        const alternatePreview = await source.previewLanguage([activeField], targetModelId, false);
        if (!alternatePreview) return;
        const effective = resolvedStrategy(lengthMode, alternatePreview);
        const alternate = await source.runRepresentation({
          strategy: effective,
          normalize,
          acknowledge_truncation:
            effective === "truncate" && alternatePreview.exceeding_fraction > 0,
          batch_size: 16,
          name: `${activeField} · ${targetModelId.split("/").at(-1)}`,
          expected_revision: alternatePreview.project_revision,
        });
        if (!alternate?.analysis_id) throw new Error("The alternate representation was not saved.");
        comparisonId = alternate.analysis_id;
        expectedRevision = alternate.project.revision;
      }
      if (!comparisonId || comparisonId === selectedRepresentation)
        throw new Error("Choose a representation different from the baseline.");
      setBusy("compare");
      const comparison = await source.runRepresentationComparison({
        representation_ids: [selectedRepresentation, comparisonId],
        name: "Aligned model sensitivity comparison",
        n_neighbors: 5,
        max_samples: 500,
        seed: 42,
        expected_revision: expectedRevision,
      });
      if (comparison) {
        draft.mark("saved", comparison.analysis_id ?? undefined);
        await onChanged(comparison.analysis_id ?? undefined);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  const effectiveStrategy = resolvedStrategy(lengthMode, preview);
  const truncationNeedsAcknowledgement =
    Boolean(preview?.exceeding_fraction) && effectiveStrategy === "truncate";
  const modelReady = Boolean(activeModel?.available && activeModel.installed);

  return (
    <section className="language-workspace language-shell" aria-labelledby="language-title">
      <header className="language-header">
        <div>
          <p className="overline">Local scientific workflow</p>
          <h2 id="language-title">Language representations</h2>
          <p>
            Create a reusable representation from one text field, then compare how another model
            represents the same texts. Text never leaves this computer.
          </p>
        </div>
        <span className="badge">Local models</span>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && (
        <div className="operation-status" role="status">
          <strong>
            {busy === "preview"
              ? "Checking text coverage"
              : busy === "encode"
                ? "Creating the representation"
                : busy === "alternate"
                  ? "Creating the alternate representation"
                  : busy === "compare"
                    ? "Comparing aligned representations"
                    : "Downloading and verifying the selected model"}
            …
          </strong>
          <span>Running on this computer. You can keep working elsewhere.</span>
        </div>
      )}
      <div className="language-journey simplified">
        <section className="card language-create">
          <div className="language-section-title">
            <span>1</span>
            <div>
              <h3>Create a text representation</h3>
              <p>
                Choose the narratives, model and handling policy in one place. No semantic map is
                created automatically.
              </p>
            </div>
          </div>
          <div className="language-setup-grid">
            <label>
              Source text
              <select
                aria-label="Source text"
                value={activeField}
                onChange={(event) => {
                  draft.update({ fields: [event.target.value] });
                  setPreview(undefined);
                  setRepresentation(undefined);
                }}
              >
                {textFields.map((field) => (
                  <option key={field.name} value={field.name}>
                    {field.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Representation model
              <select
                aria-label="Representation model"
                value={activeModel ? modelId : "__custom__"}
                onChange={(event) => {
                  if (event.target.value === "__custom__") return;
                  draft.update({ modelId: event.target.value });
                  setPreview(undefined);
                  setRepresentation(undefined);
                  setError("");
                }}
              >
                {groupedModels.map(([group, items]) => (
                  <optgroup key={group} label={group}>
                    {items.map((item) => (
                      <option key={item.id} value={item.id} disabled={!item.available}>
                        {item.label} · {formatTokenLimit(item.context_limit)} ·{" "}
                        {item.installed
                          ? "Installed"
                          : item.available
                            ? formatDownloadSize(item.approx_download_mb)
                            : "Deferred"}
                      </option>
                    ))}
                  </optgroup>
                ))}
                {!activeModel && <option value="__custom__">Custom locally installed model</option>}
              </select>
            </label>
          </div>
          {activeModel && (
            <div
              className={`language-model-card ${activeModel.installed ? "installed" : "missing"}`}
            >
              <div>
                <strong>{activeModel.label}</strong>
                <p>
                  {activeModel.description} · {activeModel.languages}
                </p>
                <div className="language-model-facts">
                  <span>{formatTokenLimit(activeModel.context_limit)} context</span>
                  <span>{activeModel.embedding_dimension} dimensions</span>
                  <span>{activeModel.pooling}</span>
                  <span>{activeModel.license}</span>
                  <a href={activeModel.model_card_url} target="_blank" rel="noreferrer">
                    Model card ↗
                  </a>
                </div>
                {!activeModel.available && (
                  <p className="language-model-deferred">{activeModel.deferred_reason}</p>
                )}
              </div>
              <span>
                {activeModel.installed
                  ? "Installed"
                  : activeModel.available
                    ? `Download required · ${formatDownloadSize(activeModel.approx_download_mb)}`
                    : "Not installed"}
              </span>
              {activeModel.available && !activeModel.installed && (
                <button
                  className="button small"
                  disabled={Boolean(busy)}
                  onClick={() => void downloadModel(activeModel)}
                >
                  Download for local use
                </button>
              )}
            </div>
          )}
          <details className="language-disclosure">
            <summary>Use a custom Hugging Face model already installed locally</summary>
            <div className="custom-model-row">
              <label>
                Model identifier or local path
                <input
                  aria-label="Custom model identifier"
                  value={activeModel ? "" : modelId}
                  placeholder="organization/model-name"
                  onChange={(event) => {
                    draft.update({ modelId: event.target.value });
                    setPreview(undefined);
                  }}
                />
              </label>
              <button
                className="button"
                disabled={Boolean(busy) || Boolean(activeModel)}
                onClick={() => void loadPreview()}
              >
                Check local model
              </button>
            </div>
            <p className="details">
              Custom models are never downloaded here. Review their model card, license, language
              coverage and intended use before installing them.
            </p>
          </details>

          {modelReady && !preview && !error && (
            <div className="language-empty">
              {busy === "preview"
                ? "Reading the local tokenizer and checking every selected text…"
                : "Text coverage will be checked with the installed model."}
            </div>
          )}
          {preview && (
            <>
              <div className="language-metrics compact">
                <div>
                  <span>Represented</span>
                  <strong>{preview.documents}</strong>
                </div>
                <div>
                  <span>Excluded blank</span>
                  <strong>{preview.excluded_text_cells}</strong>
                </div>
                <div>
                  <span>Token limit</span>
                  <strong>{preview.content_limit}</strong>
                </div>
                <div>
                  <span>Over limit</span>
                  <strong>{(preview.exceeding_fraction * 100).toFixed(1)}%</strong>
                </div>
              </div>
              {preview.long_context_suggestion && (
                <div className="language-model-suggestion">
                  <div>
                    <strong>Longer-context alternative available</strong>
                    <p>
                      <b>{preview.long_context_suggestion.label}</b> accepts up to{" "}
                      {formatTokenLimit(preview.long_context_suggestion.context_limit)} and supports{" "}
                      {preview.long_context_suggestion.languages}.{" "}
                      {preview.long_context_suggestion.fit_fraction !== null
                        ? `${(preview.long_context_suggestion.fit_fraction * 100).toFixed(1)}% of these responses fit according to its cached tokenizer.`
                        : `Its tokenizer is not cached, so exact fit will be checked only after you choose and download it.`}
                    </p>
                    <small>
                      {preview.long_context_suggestion.installed
                        ? "Already downloaded"
                        : `Approximate download: ${formatDownloadSize(preview.long_context_suggestion.approx_download_mb)}`}
                      . NLPsych will never switch models automatically.
                    </small>
                  </div>
                  <button
                    className="button"
                    onClick={() => {
                      draft.update({ modelId: preview.long_context_suggestion!.model_id });
                      setPreview(undefined);
                      setRepresentation(undefined);
                      setError("");
                    }}
                  >
                    Choose this model
                  </button>
                </div>
              )}
              {preview.length_variability.high_variability && (
                <div className="inline-note warning">
                  <strong>Text lengths vary substantially.</strong> The middle text contains about{" "}
                  {Math.round(preview.length_variability.median)} tokens, while the longest contains{" "}
                  {preview.length_variability.maximum}. Longer responses may contain broader
                  semantic information. This setting controls token-limit data loss, but it does not
                  remove possible length effects.
                </div>
              )}
              {preview.excluded_text_cells > 0 && (
                <div className="inline-note warning">
                  {preview.excluded_text_cells} blank or missing text cell
                  {preview.excluded_text_cells === 1 ? " is" : "s are"} excluded. Row identities
                  remain recorded.
                </div>
              )}
            </>
          )}

          <div className="language-control-grid">
            <label>
              Length handling
              <select
                aria-label="Length handling"
                value={lengthMode}
                onChange={(event) => {
                  const mode = event.target.value as LengthMode;
                  const nextStrategy = resolvedStrategy(mode, preview);
                  draft.update({ lengthMode: mode, strategy: nextStrategy, acknowledge: false });
                }}
              >
                <option value="automatic">Automatic · preserve full text when needed</option>
                <option value="preserve">Preserve full text</option>
                <option value="beginning">Use the beginning only</option>
                <option value="equal_chunks">Equal-weight sections · advanced</option>
              </select>
            </label>
            <div className="language-setting-summary">
              <strong>{lengthMode === "automatic" ? "Recommended" : "Selected policy"}</strong>
              <span>
                {lengthMode === "automatic"
                  ? preview?.exceeding_fraction
                    ? "Over-limit texts will be combined using token-weighted chunks."
                    : "Texts fit the current model; no content will be removed."
                  : lengthMode === "preserve"
                    ? "Long texts are combined in proportion to the number of tokens in each chunk."
                    : lengthMode === "beginning"
                      ? "Content beyond the model limit is discarded."
                      : "Every chunk contributes equally, including a shorter final chunk."}
              </span>
            </div>
          </div>
          {truncationNeedsAcknowledgement && (
            <label className="check">
              <input
                type="checkbox"
                checked={acknowledge}
                onChange={(event) => draft.update({ acknowledge: event.target.checked })}
              />
              I understand that {(preview!.exceeding_fraction * 100).toFixed(1)}% of texts will lose
              content beyond the model limit.
            </label>
          )}
          <details className="language-disclosure setting-help">
            <summary>Advanced settings and exact token diagnostics</summary>
            <label className="check">
              <input
                type="checkbox"
                checked={normalize}
                onChange={(event) => draft.update({ normalize: event.target.checked })}
              />
              Normalize each final representation vector to unit length
            </label>
            <p>
              Normalization changes vector magnitude, not the amount of text represented, and does
              not remove possible document-length effects.
            </p>
            <dl>
              <div>
                <dt>Automatic</dt>
                <dd>
                  Uses ordinary encoding when every text fits and token-weighted chunks only for
                  texts that exceed the selected model’s limit.
                </dd>
              </div>
              <div>
                <dt>Preserve full text</dt>
                <dd>
                  Uses token-weighted chunk aggregation for over-limit texts; texts under the limit
                  remain a single chunk.
                </dd>
              </div>
              <div>
                <dt>Beginning only</dt>
                <dd>
                  Uses the model’s initial token window and records estimated information loss.
                </dd>
              </div>
              <div>
                <dt>Equal-weight sections</dt>
                <dd>Gives each chunk equal influence, even if the final chunk is shorter.</dd>
              </div>
            </dl>
            {preview && <ScientificTable name="Token diagnostics" table={preview.token_table} />}
          </details>
          <div className="language-action-row">
            <button
              className="button primary"
              disabled={
                !preview || Boolean(busy) || (truncationNeedsAcknowledgement && !acknowledge)
              }
              onClick={() => void encode()}
            >
              {busy === "encode"
                ? "Creating locally…"
                : preview?.cached_representation_id
                  ? "Reuse matching saved representation"
                  : "Create representation"}
            </button>
            {representation?.analysis_id && (
              <button className="button" onClick={() => onOpenResult(representation.analysis_id!)}>
                Inspect saved representation
              </button>
            )}
          </div>
        </section>

        <section className="card language-compare">
          <div className="language-section-title">
            <span>2</span>
            <div>
              <h3>Compare with another model</h3>
              <p>
                Carry the same source text and length settings into an alternate model, then compare
                aligned documents.
              </p>
            </div>
          </div>
          {compatibleRepresentations.length === 0 ? (
            <div className="language-empty">
              Create a representation above before starting a model comparison.
            </div>
          ) : (
            <div className="language-compare-grid">
              <label>
                Baseline representation
                <select
                  aria-label="Baseline representation"
                  value={selectedRepresentation}
                  onChange={(event) => setSelectedRepresentation(event.target.value)}
                >
                  {compatibleRepresentations.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Compare with
                <select
                  aria-label="Compare with"
                  value={comparisonTarget}
                  onChange={(event) => setComparisonTarget(event.target.value)}
                >
                  {compatibleRepresentations.some((item) => item.id !== selectedRepresentation) && (
                    <optgroup label="Already saved">
                      {compatibleRepresentations
                        .filter((item) => item.id !== selectedRepresentation)
                        .map((item) => (
                          <option key={item.id} value={`saved:${item.id}`}>
                            {item.name} · Ready
                          </option>
                        ))}
                    </optgroup>
                  )}
                  {groupedModels.map(([group, items]) => (
                    <optgroup key={group} label={`Create from ${group}`}>
                      {items
                        .filter((item) => item.available && item.id !== modelId)
                        .map((item) => (
                          <option key={item.id} value={`model:${item.id}`}>
                            {item.label} ·{" "}
                            {item.installed
                              ? "Installed"
                              : formatDownloadSize(item.approx_download_mb)}
                          </option>
                        ))}
                    </optgroup>
                  ))}
                </select>
              </label>
            </div>
          )}
          {targetModel && (
            <div
              className={`language-model-card compact ${targetModel.installed ? "installed" : "missing"}`}
            >
              <div>
                <strong>{targetModel.label}</strong>
                <p>{targetModel.description}</p>
              </div>
              <span>
                {targetModel.installed
                  ? "Will be created, saved, and compared"
                  : `Download required · ${formatDownloadSize(targetModel.approx_download_mb)}`}
              </span>
              {!targetModel.installed && (
                <button
                  className="button small"
                  disabled={Boolean(busy)}
                  onClick={() => void downloadModel(targetModel)}
                >
                  Download
                </button>
              )}
            </div>
          )}
          {targetRepresentationId && (
            <div className="inline-note">
              <strong>Ready to compare.</strong> Both representations are already saved, so no
              representation will be recomputed.
            </div>
          )}
          {targetModelId && (
            <div className="inline-note">
              <strong>Carried over automatically:</strong> {activeField || "source text"} ·{" "}
              {lengthMode.replaceAll("_", " ")} length handling · normalization{" "}
              {normalize ? "on" : "off"}. The selected model’s token limit is checked before it is
              saved.
            </div>
          )}
          <div className="language-action-row">
            <button
              className="button primary"
              disabled={
                !selectedRepresentation ||
                !comparisonTarget ||
                Boolean(targetModel && !targetModel.installed) ||
                Boolean(busy)
              }
              onClick={() => void compareRepresentations()}
            >
              {busy === "alternate" || busy === "compare"
                ? "Preparing comparison…"
                : "Compare representations"}
            </button>
          </div>
        </section>
      </div>
    </section>
  );
}
