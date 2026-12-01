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

/** "MiniLM L6 · fast English" → "MiniLM L6". */
const shortLabel = (item?: LanguageModelInfo) => item?.label.split(" · ")[0] ?? "";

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
  const [mode, setMode] = useState<"create" | "compare">("create");
  const [showAllModels, setShowAllModels] = useState(false);
  const [compareAfter, setCompareAfter] = useState(true);
  const [secondModelId, setSecondModelId] = useState("");
  const [hfReference, setHfReference] = useState("");
  const [hfInfo, setHfInfo] = useState<LanguageModelInfo>();
  const [hfBusy, setHfBusy] = useState(false);
  const mounted = useRef(true);
  useEffect(
    () => () => {
      mounted.current = false;
    },
    [],
  );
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
  const secondChoices = models.filter(
    (item) => item.available && item.installed && item.id !== modelId,
  );
  const secondModel =
    modelFromCatalog(models, secondModelId) ??
    secondChoices.find((item) => item.id.includes("mpnet")) ??
    secondChoices[0];
  const targetModelId = comparisonTarget.startsWith("model:") ? comparisonTarget.slice(6) : "";
  const targetRepresentationId = comparisonTarget.startsWith("saved:")
    ? comparisonTarget.slice(6)
    : "";
  const targetModel = modelFromCatalog(models, targetModelId);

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
      setMode("compare");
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
      setHfInfo(undefined);
      if (item.id === modelId) await loadPreview();
      else draft.update({ modelId: item.id });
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
        name: `${activeField} · ${shortLabel(activeModel) || modelId.split("/").at(-1)}`,
        expected_revision: preview.project_revision,
      });
      if (response) {
        setRepresentation(response);
        setSelectedRepresentation(response.analysis_id ?? "");
        draft.mark("saved", response.analysis_id ?? undefined);
        let openId = response.analysis_id ?? "";
        if (compareAfter && secondModel?.installed && response.analysis_id) {
          const comparisonId = await compareWith(
            response.analysis_id,
            { model: secondModel.id },
            response.project.revision,
          );
          if (comparisonId) openId = comparisonId;
        }
        await onChanged();
        await reloadReview();
        if (openId && mounted.current) onOpenResult(openId);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  /** Create a second representation if needed, compare it with `baseId`, return the comparison. */
  async function compareWith(
    baseId: string,
    target: { model?: string; saved?: string },
    revision: number,
  ): Promise<string | null> {
    let comparisonId = target.saved ?? "";
    let expectedRevision = revision;
    if (target.model) {
      setBusy("alternate");
      const alternatePreview = await source.previewLanguage([activeField], target.model, false);
      if (!alternatePreview) return null;
      const effective = resolvedStrategy(lengthMode, alternatePreview);
      const alternate = await source.runRepresentation({
        strategy: effective,
        normalize,
        acknowledge_truncation: effective === "truncate" && alternatePreview.exceeding_fraction > 0,
        batch_size: 16,
        name: `${activeField} · ${shortLabel(modelFromCatalog(models, target.model)) || target.model.split("/").at(-1)}`,
        expected_revision: alternatePreview.project_revision,
      });
      if (!alternate?.analysis_id) throw new Error("The second representation was not saved.");
      comparisonId = alternate.analysis_id;
      expectedRevision = alternate.project.revision;
    }
    if (!comparisonId || comparisonId === baseId)
      throw new Error("Choose a representation different from the first one.");
    setBusy("compare");
    const names = [baseId, comparisonId].map(
      (id) =>
        representations
          .find((item) => item.id === id)
          ?.name.split(" · ")
          .at(-1) ?? "",
    );
    const comparison = await source.runRepresentationComparison({
      representation_ids: [baseId, comparisonId],
      name:
        names.every(Boolean) && names[0] !== names[1]
          ? `${names[0]} vs ${names[1]}`
          : `${shortLabel(modelFromCatalog(models, modelId)) || "Model"} vs ${shortLabel(modelFromCatalog(models, target.model ?? "")) || "second model"}`,
      n_neighbors: 5,
      max_samples: 500,
      seed: 42,
      expected_revision: expectedRevision,
    });
    return comparison?.analysis_id ?? null;
  }

  async function compareRepresentations() {
    if (!selectedRepresentation || !comparisonTarget) return;
    setError("");
    draft.mark("running");
    try {
      const comparisonId = await compareWith(
        selectedRepresentation,
        targetModelId ? { model: targetModelId } : { saved: targetRepresentationId },
        project.revision,
      );
      if (comparisonId) {
        draft.mark("saved", comparisonId);
        await onChanged();
        if (mounted.current) onOpenResult(comparisonId);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  async function lookUpModel() {
    setHfBusy(true);
    setError("");
    setHfInfo(undefined);
    try {
      const info = await source.lookupLanguageModel(hfReference);
      if (info) setHfInfo(info);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setHfBusy(false);
    }
  }

  const effectiveStrategy = resolvedStrategy(lengthMode, preview);
  const truncationNeedsAcknowledgement =
    Boolean(preview?.exceeding_fraction) && effectiveStrategy === "truncate";
  const modelReady = Boolean(activeModel?.available && activeModel.installed);
  const featured = models.filter((item) => item.available).slice(0, 4);
  const shownModels = showAllModels
    ? models
    : [...featured, ...(activeModel && !featured.includes(activeModel) ? [activeModel] : [])];
  const modelFacts = (item: LanguageModelInfo) =>
    [
      item.embedding_dimension ? `${item.embedding_dimension} dimensions` : "",
      item.context_limit ? formatTokenLimit(item.context_limit) : "",
      item.approx_download_mb ? formatDownloadSize(item.approx_download_mb) : "",
    ]
      .filter(Boolean)
      .join(" · ");
  const lengthLine = !preview
    ? ""
    : preview.exceeding_fraction === 0
      ? `All ${preview.documents} texts fit ${shortLabel(activeModel) || "this model"} (the longest is ${preview.length_variability.maximum} tokens of ${preview.maximum_length}), so no words will be cut.`
      : effectiveStrategy === "truncate"
        ? `${(preview.exceeding_fraction * 100).toFixed(1)}% of texts are longer than ${preview.content_limit} tokens and will be cut to the model's limit.`
        : `${(preview.exceeding_fraction * 100).toFixed(1)}% of texts are longer than ${preview.content_limit} tokens; they'll be split into parts and averaged, so no words are lost.`;
  const steps = [
    {
      title: "Encode the texts",
      text: `Each ${activeField} response becomes a list of numbers with ${shortLabel(activeModel) || "the model"}.`,
    },
    { title: "Check the result", text: "Every text is accounted for before anything is saved." },
    ...(compareAfter && secondModel
      ? [
          {
            title: `Compare with ${shortLabel(secondModel)}`,
            text: `Encode the same texts with ${shortLabel(secondModel)} and measure how much the two agree.`,
          },
        ]
      : []),
  ];

  return (
    <section className="language-workspace" aria-labelledby="language-title">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Language</p>
          <h1 id="language-title">
            {mode === "create" ? "New text representation" : "Compare two models"}
          </h1>
          <p className="model-lede">
            {mode === "create"
              ? "Turn a text column into embeddings that Structure and Modeling can use. Text never leaves this computer."
              : "See whether two models organise the same texts the same way."}
          </p>
        </div>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      <div className="model-purpose" role="group" aria-label="What do you want to do?">
        {(
          [
            ["create", "New text representation", "Texts → embeddings"],
            ["compare", "Compare two models", "Do they agree?"],
          ] as const
        ).map(([key, title, note]) => (
          <button key={key} className={mode === key ? "active" : ""} onClick={() => setMode(key)}>
            <strong>{title}</strong>
            <span>{note}</span>
          </button>
        ))}
      </div>
      {mode === "create" ? (
        <div className="measure-columns">
          <div className="measure-form card">
            <label className="measure-name">
              Which texts?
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
                    {field.name} · {field.non_missing} responses
                    {field.missing ? `, ${field.missing} blank` : ", none blank"}
                  </option>
                ))}
              </select>
            </label>
            <section className="measure-step">
              <div className="measure-step-head">
                <h3>Which model?</h3>
                {models.length > featured.length && (
                  <button className="text-button" onClick={() => setShowAllModels(!showAllModels)}>
                    {showAllModels ? "Show fewer" : `Show all models (${models.length})`}
                  </button>
                )}
              </div>
              <div className="language-model-grid" role="radiogroup" aria-label="Model">
                {shownModels.map((item) => (
                  <button
                    key={item.id}
                    role="radio"
                    aria-checked={item.id === modelId}
                    disabled={!item.available}
                    className={`language-model-option ${item.id === modelId ? "on" : ""}`}
                    title={item.deferred_reason || item.id}
                    onClick={() => {
                      draft.update({ modelId: item.id });
                      setPreview(undefined);
                      setRepresentation(undefined);
                      setError("");
                    }}
                  >
                    <span className="language-model-option-head">
                      <strong>{shortLabel(item)}</strong>
                      <small className={item.installed ? "installed" : ""}>
                        {!item.available
                          ? "Not available"
                          : item.installed
                            ? "On this computer"
                            : "Download"}
                      </small>
                    </span>
                    <span>{item.description}</span>
                    <small>{modelFacts(item)}</small>
                  </button>
                ))}
              </div>
              {activeModel && activeModel.available && !activeModel.installed && (
                <div className="measure-suggestion">
                  <span>
                    <strong>{activeModel.label}</strong> isn't on this computer yet (
                    {formatDownloadSize(activeModel.approx_download_mb)}).
                  </span>
                  <button
                    className="button small"
                    disabled={Boolean(busy)}
                    onClick={() => void downloadModel(activeModel)}
                  >
                    Download
                  </button>
                </div>
              )}
              <details className="model-advanced">
                <summary>＋ Add a model from Hugging Face</summary>
                <div className="language-hf">
                  <div className="language-action-row">
                    <label>
                      Model link or name
                      <input
                        value={hfReference}
                        placeholder="https://huggingface.co/BAAI/bge-small-en-v1.5"
                        onChange={(event) => setHfReference(event.target.value)}
                      />
                    </label>
                    <button
                      className="button"
                      disabled={hfBusy || hfReference.trim().length < 3}
                      onClick={() => void lookUpModel()}
                    >
                      {hfBusy ? "Checking…" : "Check"}
                    </button>
                  </div>
                  <small className="muted">
                    Sentence-embedding models work best. Checking and downloading are the only times
                    NLPsych goes online here, and only the model's name is sent; the model is then
                    kept on this computer.
                  </small>
                  {hfInfo && (
                    <div className={`measure-suggestion ${hfInfo.available ? "" : "warn"}`}>
                      <span>
                        <strong>
                          {hfInfo.label} · {hfInfo.description}
                        </strong>
                        <br />
                        {hfInfo.available
                          ? `${modelFacts(hfInfo)} · ${hfInfo.license} licence · ${hfInfo.languages}`
                          : hfInfo.deferred_reason}
                      </span>
                      {hfInfo.available &&
                        (hfInfo.installed ? (
                          <button
                            className="button small"
                            onClick={() => {
                              draft.update({ modelId: hfInfo.id });
                              setHfInfo(undefined);
                            }}
                          >
                            Use it
                          </button>
                        ) : (
                          <button
                            className="button small primary"
                            disabled={Boolean(busy)}
                            onClick={() => void downloadModel(hfInfo)}
                          >
                            Download and use
                          </button>
                        ))}
                    </div>
                  )}
                </div>
              </details>
            </section>
            {modelReady && (
              <div className={`language-length ${preview?.exceeding_fraction ? "warn" : ""}`}>
                {preview ? lengthLine : "Checking every text against the model's length limit…"}
              </div>
            )}
            {preview?.excluded_text_cells ? (
              <div className="inline-note">
                {preview.excluded_text_cells} blank or missing text cell
                {preview.excluded_text_cells === 1 ? " is" : "s are"} skipped.
              </div>
            ) : null}
            {preview?.long_context_suggestion && (
              <div className="measure-suggestion">
                <span>
                  <strong>{preview.long_context_suggestion.label}</strong> accepts up to{" "}
                  {formatTokenLimit(preview.long_context_suggestion.context_limit)}
                  {preview.long_context_suggestion.fit_fraction !== null
                    ? `; ${(preview.long_context_suggestion.fit_fraction * 100).toFixed(1)}% of these texts would fit whole.`
                    : "."}
                </span>
                <button
                  className="button small"
                  onClick={() => {
                    draft.update({ modelId: preview.long_context_suggestion!.model_id });
                    setPreview(undefined);
                  }}
                >
                  Use it instead
                </button>
              </div>
            )}
            {truncationNeedsAcknowledgement && (
              <label className="check">
                <input
                  type="checkbox"
                  checked={acknowledge}
                  onChange={(event) => draft.update({ acknowledge: event.target.checked })}
                />
                I understand that {(preview!.exceeding_fraction * 100).toFixed(1)}% of texts will
                lose content beyond the model limit.
              </label>
            )}
            {secondChoices.length > 0 && (
              <label className="check">
                <input
                  type="checkbox"
                  checked={compareAfter}
                  onChange={(event) => setCompareAfter(event.target.checked)}
                />
                <span>
                  <strong>Also try a second model and compare</strong>
                  <br />
                  <small className="muted">
                    Shows whether the two models organise your texts the same way, so your results
                    don't hinge on one model.
                  </small>
                  {compareAfter && (
                    <select
                      aria-label="Second model"
                      value={secondModel?.id ?? ""}
                      onChange={(event) => setSecondModelId(event.target.value)}
                    >
                      {secondChoices.map((item) => (
                        <option key={item.id} value={item.id}>
                          {shortLabel(item)}
                        </option>
                      ))}
                    </select>
                  )}
                </span>
              </label>
            )}
            <details className="model-advanced">
              <summary>Change settings</summary>
              <div className="model-fields">
                <label>
                  Texts longer than the model's limit
                  <select
                    aria-label="Length handling"
                    value={lengthMode}
                    onChange={(event) => {
                      const next = event.target.value as LengthMode;
                      draft.update({
                        lengthMode: next,
                        strategy: resolvedStrategy(next, preview),
                        acknowledge: false,
                      });
                    }}
                  >
                    <option value="automatic">
                      Split into parts only when needed (recommended)
                    </option>
                    <option value="preserve">Always split long texts and average</option>
                    <option value="beginning">Keep the beginning only</option>
                    <option value="equal_chunks">Split into equal-weight parts</option>
                  </select>
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={normalize}
                    onChange={(event) => draft.update({ normalize: event.target.checked })}
                  />
                  Normalise each embedding to length 1 (recommended for similarity)
                </label>
              </div>
              {preview && <ScientificTable name="Tokens per text" table={preview.token_table} />}
            </details>
            <div className="measure-actions">
              <button
                className="button primary"
                disabled={
                  !preview || Boolean(busy) || (truncationNeedsAcknowledgement && !acknowledge)
                }
                onClick={() => void encode()}
              >
                {busy === "encode" || busy === "alternate" || busy === "compare"
                  ? "Running…"
                  : preview?.cached_representation_id
                    ? "Open the matching saved representation"
                    : "Create representation"}
              </button>
              {representation?.analysis_id && (
                <button
                  className="button"
                  onClick={() => onOpenResult(representation.analysis_id!)}
                >
                  Open it
                </button>
              )}
              <small className="muted">Runs in the background; you can keep working.</small>
            </div>
          </div>
          <aside className="measure-preview-panel" aria-label="What will happen">
            <p className="overline">What will happen</p>
            <ol className="structure-steps">
              {steps.map((step) => (
                <li key={step.title}>
                  <strong>{step.title}</strong>
                  <small>{step.text}</small>
                </li>
              ))}
            </ol>
            <small className="muted">
              {preview ? `${preview.documents} texts · ` : ""}
              Larger models take longer; the header shows progress.
            </small>
          </aside>
        </div>
      ) : (
        <section className="measure-form card structure-pair">
          {compatibleRepresentations.length === 0 ? (
            <p className="muted">
              Create a text representation first, then compare it with another model.
            </p>
          ) : (
            <div className="model-fields">
              <label>
                First representation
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
                            {item.name}
                          </option>
                        ))}
                    </optgroup>
                  )}
                  <optgroup label="Encode with another model">
                    {models
                      .filter((item) => item.available && item.installed && item.id !== modelId)
                      .map((item) => (
                        <option key={item.id} value={`model:${item.id}`}>
                          {item.label}
                        </option>
                      ))}
                  </optgroup>
                </select>
              </label>
            </div>
          )}
          <p className="muted small">
            {targetModel
              ? `${targetModel.label} encodes the same texts with the same length settings first, then the two are compared.`
              : "Both representations are already saved, so nothing is re-encoded."}
          </p>
          <div className="measure-actions">
            <button
              className="button primary"
              disabled={!selectedRepresentation || !comparisonTarget || Boolean(busy)}
              onClick={() => void compareRepresentations()}
            >
              {busy === "alternate" || busy === "compare" ? "Running…" : "Compare"}
            </button>
          </div>
        </section>
      )}
    </section>
  );
}
