import { useEffect, useRef, useState } from "react";
import { useJobStep } from "../workspace/JobStore";
import { DataSourceError, type DataSource } from "../services/dataSource";
import type {
  ObjectDetailResponse,
  ProjectResponse,
  StructureRunSpec,
  StructureRuntimeResponse,
} from "../types/contracts";
import { useActivityDraft } from "../workspace/DraftStore";
import { draftDefaults, type StructureDraft } from "../workspace/types";
import { StructureResultViewer } from "./StructureResultViewer";
import { chooseTopicSize, stabilityRequest, type SizeSearchRow } from "./structureRuns";

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value && typeof value === "object")
    return `{${Object.entries(value as Record<string, unknown>)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([key, item]) => `${JSON.stringify(key)}:${canonical(item)}`)
      .join(",")}}`;
  return JSON.stringify(value);
}

function structureError(reason: unknown): string {
  if (!(reason instanceof DataSourceError))
    return reason instanceof Error ? reason.message : String(reason);
  const fields = Object.entries(reason.fieldErrors).map(
    ([field, message]) =>
      `${field.replace(/^body\./, "").replaceAll("_", " ")}: ${message.toLowerCase()}`,
  );
  if (reason.code === "request_invalid")
    return `Topic settings were rejected by the local API.${fields.length ? ` ${fields.join("; ")}.` : ""} Review those settings and try again.`;
  if (reason.code === "revision_conflict")
    return `The project changed before the topic fit started. ${reason.message}`;
  if (reason.code === "representation_required" || reason.code === "representation_unverified")
    return `The selected representation cannot be used for topic discovery. ${reason.message}`;
  if (reason.code === "structure_invalid")
    return `Topic-model fitting stopped without saving a result. ${reason.message}`;
  return `Topic discovery stopped. ${reason.message}${fields.length ? ` (${fields.join("; ")})` : ""}`;
}

export function StructureWorkspace({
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
  onOpenResult: (id: string) => void;
}) {
  const draft = useActivityDraft(projectInstanceId, "structure", draftDefaults.structure);
  const values = { ...draftDefaults.structure, ...draft.values } as StructureDraft;
  const [runtime, setRuntime] = useState<StructureRuntimeResponse | null>();
  const [representationDetail, setRepresentationDetail] = useState<ObjectDetailResponse | null>();
  const [activeResult, setActiveResult] = useState<ObjectDetailResponse | null>();
  const [busy, setBusy] = useJobStep(projectInstanceId, "structure", {
    fit: "Topic discovery",
    compare: "Topic comparison",
    stability: "Topic stability check",
  });
  const mounted = useRef(true);
  useEffect(
    () => () => {
      mounted.current = false;
    },
    [],
  );
  const [chosenSize, setChosenSize] = useState("");
  const [error, setError] = useState("");
  const representations = project.objects.filter(
    (item) => item.kind === "representation" && item.status === "saved",
  );
  const solutions = project.objects.filter(
    (item) =>
      item.kind === "structure" &&
      item.analysis_type === "structure" &&
      !["stale", "archived"].includes(item.status),
  );
  useEffect(() => {
    if (source.mode === "local")
      void source
        .structureRuntime()
        .then(setRuntime)
        .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
    else setRuntime(null);
  }, [source]);
  useEffect(() => {
    if (source.mode === "static" && !activeResult && solutions[0]) void loadResult(solutions[0].id);
  }, [source.mode, activeResult, solutions[0]?.id]);
  useEffect(() => {
    if (!values.representationId) {
      setRepresentationDetail(null);
      return;
    }
    void source
      .loadObject(values.representationId)
      .then(setRepresentationDetail)
      .catch((reason) => setError(reason instanceof Error ? reason.message : String(reason)));
  }, [source, values.representationId]);
  useEffect(() => {
    const key = `nlpsych-structure-seed:${projectInstanceId}`;
    const rawSeed = sessionStorage.getItem(key);
    let seed = rawSeed ?? "";
    let seedMode: "compare" | "stability" = "compare";
    if (rawSeed)
      try {
        const parsed = JSON.parse(rawSeed) as { id?: string; mode?: "compare" | "stability" };
        seed = parsed.id ?? rawSeed;
        seedMode = parsed.mode ?? "compare";
      } catch {
        /* backward-compatible raw id */
      }
    if (seed && representations.some((item) => item.id === seed)) {
      draft.update({ mode: "discover", representationId: seed });
      sessionStorage.removeItem(key);
    } else if (seed && solutions.some((item) => item.id === seed)) {
      draft.update({ mode: seedMode, referenceId: seed });
      sessionStorage.removeItem(key);
    } else if (!values.representationId && representations[0])
      draft.prefill({ representationId: representations[0].id });
  }, [projectInstanceId, representations.length, solutions.length]);

  async function loadResult(id: string) {
    setBusy("result");
    setError("");
    try {
      setActiveResult(await source.loadObject(id));
    } catch (reason) {
      setError(structureError(reason));
    } finally {
      setBusy("");
    }
  }

  if (source.mode === "static")
    return (
      <section className="structure-workspace">
        <header className="language-header">
          <div>
            <p className="overline">Prepared offline demonstration</p>
            <h2>Topic discovery & structure</h2>
            <p>
              Inspect the example topic solution. This read-only demo fits nothing and makes no
              external requests.
            </p>
          </div>
          <span className="badge">Read-only</span>
        </header>
        <div className="inline-note">
          These topics were fitted by NLPsych’s BERTopic workflow (UMAP, HDBSCAN, c-TF-IDF) on real
          MiniLM embeddings of synthetic texts. They show what the software produces, not empirical
          findings.
        </div>
        {busy === "result" && (
          <div className="operation-status" role="status">
            Loading prepared topic evidence…
          </div>
        )}
        {!solutions.length && (
          <section className="card">
            <h3>No prepared topic solution</h3>
            <p>The static fixture does not claim a live topic fit.</p>
          </section>
        )}
        {activeResult && (
          <StructureResultViewer
            detail={activeResult}
            source={source}
            project={project}
            onOpenObject={onOpenResult}
          />
        )}
      </section>
    );

  const metrics = Object.fromEntries(
    (representationDetail?.view.metrics ?? []).map((item) => [item.label, item.value]),
  );
  const verified = representationDetail?.provenance.verification_status === "verified";
  const documentCount = Number(metrics.Observations ?? 0);
  // Mirrors default_min_cluster_size in nlpsych/structure/topic_model.py.
  const automaticMinClusterSize = documentCount
    ? Math.min(50, Math.max(5, Math.round(0.02 * documentCount)))
    : null;
  const effectiveSettings = {
    cluster_reduce_method: values.reducer,
    cluster_reduce_n_components: values.dimensions,
    umap_n_neighbors: values.neighbors,
    umap_min_dist: values.minDist,
    umap_metric: "cosine" as const,
    hdbscan_min_cluster_size: values.minClusterSize ?? automaticMinClusterSize,
    hdbscan_min_samples: values.minSamples,
    top_n_words: values.topWords,
    ngram_range: [1, values.ngramMax],
    vectorizer_stop_words: values.stopWords ? ("auto" as const) : null,
    vectorizer_min_df: values.minDf,
    vectorizer_max_df: values.maxDf,
    vectorizer_strip_accents: "unicode" as const,
    reduce_frequent_words: values.reduceFrequent,
    calculate_probabilities: true,
    random_state: values.seed,
  };
  const equivalent = values.autoSize
    ? undefined
    : solutions.find(
        (item) =>
          item.computation_identity?.project_data_hash === project.data_hash &&
          item.computation_identity?.source_representation_id === values.representationId &&
          canonical(item.computation_identity?.settings) === canonical(effectiveSettings),
      );
  const dimensions = Number(metrics.Dimensions ?? 0);
  const preflight = [
    !values.representationId ? "Choose a saved text representation." : "",
    representationDetail && !verified
      ? "This representation has not been verified yet; preview-only representations cannot be used for topics."
      : "",
    runtime && !runtime.bertopic_available ? "BERTopic is unavailable in this runtime." : "",
    runtime && !runtime.hdbscan_available ? "HDBSCAN is unavailable in this runtime." : "",
    values.reducer === "umap" && runtime && !runtime.umap_available
      ? "UMAP is not installed. Choose PCA under Change settings, or install UMAP."
      : "",
    documentCount > 0 && documentCount < 4 ? "At least four texts are needed." : "",
    !values.autoSize && documentCount > 0 && (values.minClusterSize ?? 0) > documentCount
      ? "The smallest topic size cannot exceed the number of texts."
      : "",
    dimensions > 0 && values.dimensions > Math.min(documentCount, dimensions)
      ? "Too many reduction dimensions for this representation."
      : "",
  ].filter(Boolean);

  async function discover(runAgain = false) {
    if (equivalent && !runAgain) {
      onOpenResult(equivalent.id);
      return;
    }
    setError("");
    setChosenSize("");
    draft.mark("running");
    const baseSpec: StructureRunSpec = {
      representation_id: values.representationId,
      name: `Topics · ${representationDetail?.object.name ?? "representation"}`,
      ...effectiveSettings,
      ngram_range: [1, values.ngramMax],
      expected_revision: project.revision,
    };
    try {
      let spec = baseSpec;
      if (values.autoSize) {
        setBusy("fit:search");
        const search = await source.searchStructure({
          ...baseSpec,
          hdbscan_min_cluster_size: null,
          name: `Topic size search · ${representationDetail?.object.name ?? "representation"}`,
        });
        const rows = (search?.tables.summary?.records ?? []) as unknown as SizeSearchRow[];
        const choice = chooseTopicSize(rows);
        if (!choice) throw new Error("The size search found no usable topic size.");
        setChosenSize(choice.reason);
        spec = {
          ...baseSpec,
          hdbscan_min_cluster_size: choice.size,
          expected_revision: search?.project.revision ?? baseSpec.expected_revision,
        };
      }
      setBusy("fit:model");
      const fitted = await source.runStructure(spec);
      const fitId = fitted?.analysis_id;
      if (!fitId) throw new Error("The topic fit returned no saved result.");
      if (values.checkStability) {
        setBusy("fit:stability");
        await source.runStructureStability(
          stabilityRequest(fitId, {
            seed: values.seed,
            runs: values.stabilityRuns,
            kind: values.stabilityKind,
            revision: fitted.project.revision,
          }),
        );
      }
      await onChanged();
      draft.discard();
      if (mounted.current) onOpenResult(fitId);
    } catch (reason) {
      setError(structureError(reason));
      draft.mark("error");
      await onChanged().catch(() => undefined);
    } finally {
      setBusy("");
    }
  }
  async function compare() {
    setBusy("compare");
    setError("");
    draft.mark("running");
    try {
      const response = await source.compareStructures({
        reference_id: values.referenceId,
        candidate_id: values.candidateId,
        name: `${solutions.find((item) => item.id === values.referenceId)?.name ?? "Topics"} vs ${solutions.find((item) => item.id === values.candidateId)?.name ?? "topics"}`.slice(
          0,
          120,
        ),
        minimum_jaccard: 0,
        expected_revision: project.revision,
      });
      await onChanged();
      draft.discard();
      if (response?.analysis_id && mounted.current) onOpenResult(response.analysis_id);
    } catch (reason) {
      setError(structureError(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }
  async function stability() {
    setBusy("stability");
    setError("");
    draft.mark("running");
    try {
      await source.runStructureStability(
        stabilityRequest(values.referenceId, {
          seed: values.seed,
          runs: values.stabilityRuns,
          kind: values.stabilityKind,
          revision: project.revision,
        }),
      );
      await onChanged();
      draft.discard();
      if (mounted.current) onOpenResult(values.referenceId);
    } catch (reason) {
      setError(structureError(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  const fitSteps = [
    ...(values.autoSize
      ? [
          {
            key: "fit:search",
            title: "Try topic sizes",
            text: "Several smallest topic sizes, three seeds each; the most consistent size is used.",
          },
        ]
      : []),
    {
      key: "fit:model",
      title: "Fit the topics",
      text: "Reduce the embeddings, cluster them, and describe each topic by its most typical terms.",
    },
    ...(values.checkStability
      ? [
          {
            key: "fit:stability",
            title: "Check stability",
            text: `Refit with ${values.stabilityRuns} ${values.stabilityKind === "seed" ? "other seeds" : "resampled datasets"} and match each topic to its counterpart.`,
          },
        ]
      : []),
  ];
  const stabilityChoices = (
    <>
      <label>
        Refits
        <select
          value={values.stabilityRuns}
          onChange={(event) => draft.update({ stabilityRuns: Number(event.target.value) })}
        >
          {[3, 5, 8].map((count) => (
            <option key={count} value={count}>
              {count}
            </option>
          ))}
        </select>
      </label>
      <label>
        Each refit uses
        <select
          value={values.stabilityKind}
          onChange={(event) =>
            draft.update({ stabilityKind: event.target.value as "seed" | "bootstrap" })
          }
        >
          <option value="seed">another random seed</option>
          <option value="bootstrap">a resampled dataset</option>
        </select>
      </label>
    </>
  );
  const referenceName = solutions.find((item) => item.id === values.referenceId)?.name;

  return (
    <section className="structure-workspace" aria-labelledby="structure-title">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Structure</p>
          <h1 id="structure-title">
            {values.mode === "compare"
              ? "Compare two solutions"
              : values.mode === "stability"
                ? "Check stability"
                : "Find topics"}
          </h1>
          <p className="model-lede">
            {values.mode === "compare"
              ? "See which topics stay, merge or split between two saved solutions. Nothing is refit."
              : values.mode === "stability"
                ? `Refit ${referenceName ?? "a solution"} and see whether each topic comes back.`
                : "Group responses by what they talk about. The result opens with the topics and how robust they are."}
          </p>
        </div>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {values.mode !== "stability" && (
        <div className="model-purpose" role="group" aria-label="What do you want to do?">
          {(
            [
              ["discover", "Find topics", "Fit a topic solution"],
              ["compare", "Compare two solutions", "What stays, merges or splits"],
            ] as const
          ).map(([key, title, note]) => (
            <button
              key={key}
              className={values.mode === key ? "active" : ""}
              onClick={() => draft.update({ mode: key })}
            >
              <strong>{title}</strong>
              <span>{note}</span>
            </button>
          ))}
        </div>
      )}
      {values.mode === "discover" ? (
        <div className="measure-columns">
          <div className="measure-form card">
            <label className="measure-name">
              Which texts?
              <select
                aria-label="Topic representation"
                value={values.representationId}
                onChange={(event) => draft.update({ representationId: event.target.value })}
              >
                <option value="">Choose a saved text representation…</option>
                {representations.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
              <small className="muted">
                {representationDetail
                  ? `${documentCount} texts · ${dimensions} dimensions · ${verified ? "verified" : "not verified"}`
                  : "Topics are found in a saved text representation (made in Language)."}
              </small>
            </label>
            <section className="measure-step">
              <h3>How small can a topic be?</h3>
              <div className="segmented" role="radiogroup" aria-label="Smallest topic size">
                {(
                  [
                    [true, "Find it for me"],
                    [false, "Set it myself"],
                  ] as const
                ).map(([auto, text]) => (
                  <button
                    key={text}
                    role="radio"
                    aria-checked={values.autoSize === auto}
                    className={values.autoSize === auto ? "active" : ""}
                    onClick={() => draft.update({ autoSize: auto })}
                  >
                    {text}
                  </button>
                ))}
              </div>
              {values.autoSize ? (
                <small className="muted">
                  Tries several smallest topic sizes with three random seeds each, then fits the
                  middle of the range whose topics agree most across seeds and leave the fewest
                  responses out. Every size it tried appears on the result page.
                </small>
              ) : (
                <div className="measure-range">
                  <span>At least</span>
                  <input
                    aria-label="Smallest topic size"
                    type="number"
                    min="2"
                    placeholder={automaticMinClusterSize ? String(automaticMinClusterSize) : "5"}
                    value={values.minClusterSize ?? ""}
                    onChange={(event) =>
                      draft.update({
                        minClusterSize: event.target.value ? Number(event.target.value) : null,
                      })
                    }
                  />
                  <span>responses per topic</span>
                </div>
              )}
            </section>
            <label className="check">
              <input
                type="checkbox"
                checked={values.checkStability}
                onChange={(event) => draft.update({ checkStability: event.target.checked })}
              />
              <span>
                <strong>Check stability afterwards</strong>
                <br />
                <small className="muted">
                  Refits {values.stabilityRuns} times and shows whether each topic comes back.
                </small>
              </span>
            </label>
            <p className="model-defaults">
              {values.reducer === "umap"
                ? `UMAP to ${values.dimensions} dimensions (${values.neighbors} neighbours, cosine)`
                : values.reducer === "pca"
                  ? `PCA to ${values.dimensions} dimensions`
                  : "No reduction"}{" "}
              · HDBSCAN · {values.topWords} terms per topic ·{" "}
              {values.ngramMax === 1
                ? "single words"
                : values.ngramMax === 2
                  ? "words and two-word phrases"
                  : "phrases up to three words"}
              {values.stopWords ? " · common words removed" : ""} · seed {values.seed}
            </p>
            <details className="model-advanced">
              <summary>Change settings</summary>
              <div className="model-fields">
                <label>
                  Reduce before clustering
                  <select
                    value={values.reducer}
                    onChange={(event) =>
                      draft.update({ reducer: event.target.value as "pca" | "umap" })
                    }
                  >
                    <option value="umap">UMAP</option>
                    <option value="pca">PCA</option>
                  </select>
                </label>
                <label>
                  Dimensions
                  <input
                    type="number"
                    min="2"
                    max="50"
                    value={values.dimensions}
                    onChange={(event) => draft.update({ dimensions: Number(event.target.value) })}
                  />
                </label>
                {values.reducer === "umap" && (
                  <>
                    <label>
                      Neighbours
                      <input
                        type="number"
                        min="2"
                        value={values.neighbors}
                        onChange={(event) =>
                          draft.update({ neighbors: Number(event.target.value) })
                        }
                      />
                    </label>
                    <label>
                      Minimum distance
                      <input
                        type="number"
                        min="0"
                        max="1"
                        step=".05"
                        value={values.minDist}
                        onChange={(event) => draft.update({ minDist: Number(event.target.value) })}
                      />
                    </label>
                  </>
                )}
                <label>
                  Minimum samples
                  <input
                    type="number"
                    min="1"
                    placeholder="HDBSCAN default"
                    value={values.minSamples ?? ""}
                    onChange={(event) =>
                      draft.update({
                        minSamples: event.target.value ? Number(event.target.value) : null,
                      })
                    }
                  />
                </label>
                <label>
                  Terms per topic
                  <input
                    type="number"
                    min="2"
                    max="50"
                    value={values.topWords}
                    onChange={(event) => draft.update({ topWords: Number(event.target.value) })}
                  />
                </label>
                <label>
                  Phrases
                  <select
                    value={values.ngramMax}
                    onChange={(event) =>
                      draft.update({ ngramMax: Number(event.target.value) as 1 | 2 | 3 })
                    }
                  >
                    <option value={1}>Single words</option>
                    <option value={2}>Words and two-word phrases</option>
                    <option value={3}>Up to three-word phrases</option>
                  </select>
                </label>
                <label>
                  Minimum document frequency
                  <input
                    type="number"
                    min="1"
                    placeholder="Automatic"
                    value={values.minDf ?? ""}
                    onChange={(event) =>
                      draft.update({
                        minDf: event.target.value ? Number(event.target.value) : null,
                      })
                    }
                  />
                </label>
                <label>
                  Maximum document share
                  <input
                    type="number"
                    min=".1"
                    max="1"
                    step=".05"
                    placeholder="No limit"
                    value={values.maxDf ?? ""}
                    onChange={(event) =>
                      draft.update({
                        maxDf: event.target.value ? Number(event.target.value) : null,
                      })
                    }
                  />
                </label>
                <label>
                  Random seed
                  <input
                    type="number"
                    value={values.seed}
                    onChange={(event) => draft.update({ seed: Number(event.target.value) })}
                  />
                </label>
                {stabilityChoices}
                <label className="check">
                  <input
                    type="checkbox"
                    checked={values.stopWords}
                    onChange={(event) => draft.update({ stopWords: event.target.checked })}
                  />
                  Remove common words (stop words for the text's language)
                </label>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={values.reduceFrequent}
                    onChange={(event) => draft.update({ reduceFrequent: event.target.checked })}
                  />
                  Down-weight words frequent in every topic
                </label>
              </div>
            </details>
            {preflight.length > 0 && (
              <div className="inline-note warning">
                {preflight.map((item) => (
                  <div key={item}>{item}</div>
                ))}
              </div>
            )}
            {runtime?.blockers.map((item) => (
              <div className="inline-note warning" key={item}>
                {item}
              </div>
            ))}
            <div className="measure-actions">
              <button
                className="button primary"
                disabled={Boolean(busy) || preflight.length > 0}
                onClick={() => void discover()}
              >
                {busy.startsWith("fit")
                  ? "Running…"
                  : equivalent
                    ? `Open the saved solution`
                    : "Find topics"}
              </button>
              {equivalent && (
                <button
                  className="button"
                  disabled={Boolean(busy)}
                  onClick={() => void discover(true)}
                >
                  Fit again anyway
                </button>
              )}
              <small className="muted">
                {equivalent
                  ? "A solution with exactly these settings is already saved."
                  : "Runs in the background; you can keep working and come back."}
              </small>
            </div>
          </div>
          <aside className="measure-preview-panel" aria-label="What will happen">
            <p className="overline">What will happen</p>
            <ol className="structure-steps">
              {fitSteps.map((step) => (
                <li
                  key={step.key}
                  className={busy === step.key ? "running" : ""}
                  aria-current={busy === step.key ? "step" : undefined}
                >
                  <strong>{step.title}</strong>
                  <small>{busy === step.key ? "Running now…" : step.text}</small>
                </li>
              ))}
            </ol>
            {chosenSize && <p className="measure-preview-note">Size search: {chosenSize}</p>}
            <small className="muted">
              {documentCount ? `${documentCount} texts · ` : ""}nothing leaves this computer
            </small>
          </aside>
        </div>
      ) : (
        <section className="measure-form card structure-pair">
          <div className="model-fields">
            <label>
              {values.mode === "compare" ? "First solution" : "Solution to check"}
              <select
                value={values.referenceId}
                onChange={(event) => draft.update({ referenceId: event.target.value })}
              >
                <option value="">Choose…</option>
                {solutions.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            {values.mode === "compare" ? (
              <label>
                Second solution
                <select
                  value={values.candidateId}
                  onChange={(event) => draft.update({ candidateId: event.target.value })}
                >
                  <option value="">Choose…</option>
                  {solutions
                    .filter((item) => item.id !== values.referenceId)
                    .map((item) => (
                      <option key={item.id} value={item.id}>
                        {item.name}
                      </option>
                    ))}
                </select>
              </label>
            ) : (
              stabilityChoices
            )}
          </div>
          <p className="muted small">
            {values.mode === "compare"
              ? "Matches the same responses across both solutions and names which topics stay, merge or split. Neither solution is refit."
              : "Each refit is a full topic fit. Stability shows sensitivity to the random start or the sample; it does not prove a topic is meaningful."}
          </p>
          <div className="measure-actions">
            <button
              className="button primary"
              disabled={
                Boolean(busy) ||
                !values.referenceId ||
                (values.mode === "compare" && !values.candidateId)
              }
              onClick={() => void (values.mode === "compare" ? compare() : stability())}
            >
              {busy
                ? "Running…"
                : values.mode === "compare"
                  ? "Compare"
                  : `Refit ${values.stabilityRuns} times`}
            </button>
            {values.mode === "stability" && (
              <button className="button" onClick={() => draft.update({ mode: "discover" })}>
                Back to Find topics
              </button>
            )}
          </div>
        </section>
      )}
    </section>
  );
}
