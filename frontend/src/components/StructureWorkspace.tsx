import { useEffect, useMemo, useState } from "react";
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
import { TopicSolutionSearch } from "./TopicSolutionSearch";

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
  const comparisons = project.objects.filter(
    (item) =>
      item.analysis_type === "structure_comparison" && !["stale", "archived"].includes(item.status),
  );
  const savedResults = project.objects.filter(
    (item) =>
      ["structure", "structure_comparison", "structure_stability"].includes(
        item.analysis_type ?? "",
      ) && !["stale", "archived"].includes(item.status),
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
          These topics were fitted by NLPsych’s BERTopic workflow (UMAP, HDBSCAN, c-TF-IDF) on
          synthetic texts with idealized features. They show what the software produces, not
          empirical findings.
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
  const documentCount = Number(
    (representationDetail?.view.metrics ?? []).find((item) => item.label === "Observations")
      ?.value ?? 0,
  );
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
  const equivalent = solutions.find(
    (item) =>
      item.computation_identity?.project_data_hash === project.data_hash &&
      item.computation_identity?.source_representation_id === values.representationId &&
      canonical(item.computation_identity?.settings) === canonical(effectiveSettings),
  );
  const documents = Number(metrics.Observations ?? 0);
  const dimensions = Number(metrics.Dimensions ?? 0);
  const preflight = [
    !values.representationId ? "Choose a saved representation." : "",
    representationDetail && !verified
      ? "This representation has not been verified yet; preview-only representations cannot be used for topics."
      : "",
    runtime && !runtime.bertopic_available ? "BERTopic is unavailable in this runtime." : "",
    runtime && !runtime.hdbscan_available ? "HDBSCAN is unavailable in this runtime." : "",
    values.reducer === "umap" && runtime && !runtime.umap_available
      ? "UMAP is not installed. Choose PCA instead, or install UMAP."
      : "",
    documents > 0 && documents < 4 ? "At least four eligible texts are required." : "",
    documents > 0 && (values.minClusterSize ?? 0) > documents
      ? "Minimum cluster size cannot exceed eligible documents."
      : "",
    dimensions > 0 && values.dimensions > Math.min(documents, dimensions)
      ? "Reducer dimensions exceed the representation/sample bound."
      : "",
  ].filter(Boolean);

  async function discover(runAgain = false) {
    if (equivalent && !runAgain) {
      await loadResult(equivalent.id);
      return;
    }
    setBusy("fit");
    setError("");
    draft.mark("running");
    try {
      const spec: StructureRunSpec = {
        representation_id: values.representationId,
        name: `Topics · ${representationDetail?.object.name ?? "representation"}`,
        ...effectiveSettings,
        ngram_range: [1, values.ngramMax],
        expected_revision: project.revision,
      };
      const response = await source.runStructure(spec);
      if (response?.analysis_id) {
        await onChanged();
        draft.discard();
        await loadResult(response.analysis_id);
      }
    } catch (reason) {
      setError(structureError(reason));
      draft.mark("error");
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
        name: "Saved topic solution comparison",
        minimum_jaccard: 0,
        expected_revision: project.revision,
      });
      if (response?.analysis_id) {
        await onChanged();
        draft.discard();
        await loadResult(response.analysis_id);
      }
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
      const response = await source.runStructureStability({
        analysis_id: values.referenceId,
        name: "Two-seed topic sensitivity",
        reruns: [
          { kind: "seed", random_state: values.seed + 1, parameters: {} },
          { kind: "seed", random_state: values.seed + 2, parameters: {} },
        ],
        max_embedding_bytes: 256 * 1024 * 1024,
        expected_revision: project.revision,
      });
      if (response?.analysis_id) {
        await onChanged();
        draft.discard();
        await loadResult(response.analysis_id);
      }
    } catch (reason) {
      setError(structureError(reason));
      draft.mark("error");
    } finally {
      setBusy("");
    }
  }

  return (
    <section className="structure-workspace" aria-labelledby="structure-title">
      <header className="language-header">
        <div>
          <h2 id="structure-title">Topic discovery & structure</h2>
          <p>
            Find topics in a saved representation, then label them, compare solutions and check
            their stability.
          </p>
        </div>
        <span className="badge">Local · manual start</span>
      </header>
      {error && (
        <div className="inline-note error" role="alert">
          {error}
        </div>
      )}
      {busy && busy !== "result" && (
        <div className="operation-status" role="status">
          <strong>
            {busy === "fit"
              ? "Fitting reducer, HDBSCAN and c-TF-IDF…"
              : busy === "compare"
                ? "Matching saved memberships…"
                : "Running the stability check…"}
          </strong>
          <span>
            This synchronous local operation has no safe mid-fit cancellation. Duplicate submission
            is disabled; leaving does not promise cancellation, and completed results remain in the
            project.
          </span>
        </div>
      )}
      <div className="model-purpose" role="group" aria-label="Structure workflow">
        <button
          className={values.mode === "discover" ? "active" : ""}
          onClick={() => draft.update({ mode: "discover" })}
        >
          <strong>Discover topics</strong>
          <span>Fit and save a topic solution</span>
        </button>
        <button
          className={values.mode === "compare" ? "active" : ""}
          onClick={() => draft.update({ mode: "compare" })}
        >
          <strong>Compare solutions</strong>
          <span>How two saved solutions differ</span>
        </button>
        <button
          className={values.mode === "stability" ? "active" : ""}
          onClick={() => draft.update({ mode: "stability" })}
        >
          <strong>Stability</strong>
          <span>Refit with other seeds or samples</span>
        </button>
      </div>
      {savedResults.length > 0 && (
        <section className="card structure-result-switcher">
          <div>
            <p className="overline">Saved structure results</p>
            <h3>Inspect without leaving this workspace</h3>
          </div>
          <label>
            Result
            <select
              value={activeResult?.object.id ?? ""}
              onChange={(event) => event.target.value && void loadResult(event.target.value)}
            >
              <option value="">Choose a saved result…</option>
              {savedResults.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
        </section>
      )}
      {values.mode === "discover" ? (
        <div className="structure-config-layout">
          <div className="structure-main">
            <section className="card structure-section">
              <p className="overline">1 · Verified source</p>
              <h3>Representation</h3>
              <label>
                Saved representation
                <select
                  aria-label="Topic representation"
                  value={values.representationId}
                  onChange={(event) => draft.update({ representationId: event.target.value })}
                >
                  <option value="">Choose…</option>
                  {representations.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </label>
              {representationDetail && (
                <div className="language-metrics">
                  <div>
                    <span>Source fields</span>
                    <strong>
                      {String(
                        representationDetail.settings.source_column ??
                          representationDetail.object.name,
                      )}
                    </strong>
                  </div>
                  <div>
                    <span>Documents</span>
                    <strong>{String(metrics.Observations ?? "—")}</strong>
                  </div>
                  <div>
                    <span>Dimensions</span>
                    <strong>{String(metrics.Dimensions ?? "—")}</strong>
                  </div>
                  <div>
                    <span>Verification</span>
                    <strong>{verified ? "Verified" : "Not verified"}</strong>
                  </div>
                </div>
              )}
            </section>
            <TopicSolutionSearch
              source={source}
              spec={{
                representation_id: values.representationId,
                name: `Topics · ${representationDetail?.object.name ?? "representation"}`,
                ...effectiveSettings,
                ngram_range: [1, values.ngramMax],
                expected_revision: project.revision,
              }}
              disabled={!values.representationId || !verified}
              onUse={(size) => draft.update({ minClusterSize: size })}
              onChanged={onChanged}
            />
            <section className="card structure-section">
              <p className="overline">2 · Clustering geometry</p>
              <h3>Reducer & HDBSCAN</h3>
              <div className="model-fields">
                <label>
                  Clustering reducer
                  <select
                    value={values.reducer}
                    onChange={(event) =>
                      draft.update({ reducer: event.target.value as "pca" | "umap" })
                    }
                  >
                    <option value="pca">PCA · deterministic</option>
                    <option value="umap">UMAP · stochastic</option>
                  </select>
                </label>
                <label>
                  Clustering dimensions
                  <input
                    type="number"
                    min="2"
                    max="50"
                    value={values.dimensions}
                    onChange={(event) => draft.update({ dimensions: Number(event.target.value) })}
                  />
                </label>
                <label>
                  Smallest topic size
                  <input
                    type="number"
                    min="2"
                    placeholder={
                      automaticMinClusterSize
                        ? `Automatic (${automaticMinClusterSize})`
                        : "Automatic"
                    }
                    value={values.minClusterSize ?? ""}
                    onChange={(event) =>
                      draft.update({
                        minClusterSize: event.target.value ? Number(event.target.value) : null,
                      })
                    }
                  />
                </label>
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
              </div>
              {values.reducer === "umap" && (
                <details className="language-disclosure">
                  <summary>UMAP clustering reduction</summary>
                  <div className="model-fields">
                    <label>
                      Neighbors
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
                  </div>
                  <p>
                    UMAP shapes the clustering input. It is distinct from the saved 2D document
                    visualization.
                  </p>
                </details>
              )}
              <p className="model-context-note">
                HDBSCAN uses Euclidean distance after the declared reducer, EOM cluster selection,
                prediction data enabled, and may label observations as noise.
              </p>
            </section>
            <section className="card structure-section">
              <p className="overline">3 · Topic descriptions</p>
              <h3>c-TF-IDF terms</h3>
              <div className="model-fields">
                <label>
                  Displayed terms
                  <input
                    type="number"
                    min="2"
                    max="50"
                    value={values.topWords}
                    onChange={(event) => draft.update({ topWords: Number(event.target.value) })}
                  />
                </label>
                <label>
                  Maximum n-gram
                  <select
                    value={values.ngramMax}
                    onChange={(event) =>
                      draft.update({ ngramMax: Number(event.target.value) as 1 | 2 | 3 })
                    }
                  >
                    <option value={1}>Unigrams</option>
                    <option value={2}>Unigrams + bigrams</option>
                    <option value={3}>Up to trigrams</option>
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
              </div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={values.stopWords}
                  onChange={(event) => draft.update({ stopWords: event.target.checked })}
                />
                Remove common words (English stop words unless the text is in another language)
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={values.reduceFrequent}
                  onChange={(event) => draft.update({ reduceFrequent: event.target.checked })}
                />
                Reduce overly frequent c-TF-IDF terms
              </label>
              <p className="model-context-note">
                Terms describe fitted memberships; they are not researcher annotations or validated
                constructs.
              </p>
            </section>
          </div>
          <aside className="card model-recipe">
            <p className="overline">Fit preflight</p>
            <h3>{documents ? `${documents} eligible documents` : "Choose a representation"}</h3>
            <dl>
              <div>
                <dt>Reducer</dt>
                <dd>
                  {values.reducer.toUpperCase()} · {values.dimensions}D
                </dd>
              </div>
              <div>
                <dt>Clustering</dt>
                <dd>
                  HDBSCAN · smallest topic{" "}
                  {values.minClusterSize ?? automaticMinClusterSize ?? "automatic"}
                </dd>
              </div>
              <div>
                <dt>Seed</dt>
                <dd>{values.seed}</dd>
              </div>
              <div>
                <dt>Runtime</dt>
                <dd>
                  {runtime === undefined
                    ? "Checking…"
                    : runtime?.bertopic_available && runtime.hdbscan_available
                      ? "Core ready"
                      : "Blocked"}
                </dd>
              </div>
            </dl>
            {runtime?.blockers.map((item) => (
              <div className="inline-note warning" key={item}>
                {item}
              </div>
            ))}
            <p className="small muted">
              Expect noise/unassigned observations, especially with small or diffuse corpora. No
              model or text leaves this process.
            </p>
            {equivalent && (
              <div className="inline-note success">
                An equivalent saved solution exists. Opening it avoids an accidental identical
                refit.
              </div>
            )}
            {preflight.length > 0 && (
              <div className="model-preflight">
                <strong>Resolve before fitting</strong>
                <ul>
                  {preflight.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
            <button
              className="button primary model-run"
              disabled={Boolean(busy) || preflight.length > 0}
              onClick={() => void discover()}
            >
              {equivalent ? `Open existing · ${equivalent.name}` : "Fit & save topic solution"}
            </button>
            {equivalent && (
              <button
                className="button"
                disabled={Boolean(busy)}
                onClick={() => void discover(true)}
              >
                Run again intentionally
              </button>
            )}
          </aside>
        </div>
      ) : (
        <section className="card structure-pair">
          <p className="overline">
            {values.mode === "compare" ? "Compare solutions" : "Stability check"}
          </p>
          <h3>
            {values.mode === "compare"
              ? "Choose any two topic solutions"
              : "Choose a reference solution"}
          </h3>
          <div className="model-fields">
            <label>
              Reference solution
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
            {values.mode === "compare" && (
              <label>
                Candidate solution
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
            )}
          </div>
          <p>
            Comparison uses exact saved source/text identities, includes noise in ARI, matches
            memberships by Jaccard, and reports splits, merges, unmatched topics and changed source
            texts. It never refits either solution.
          </p>
          {values.mode === "stability" && (
            <div className="inline-note warning">
              This optional batch runs two complete seed perturbations. It measures sensitivity—not
              correctness or construct validity—and records failures.
            </div>
          )}
          <button
            className="button primary"
            disabled={
              Boolean(busy) ||
              !values.referenceId ||
              (values.mode === "compare" && !values.candidateId)
            }
            onClick={() => void (values.mode === "compare" ? compare() : stability())}
          >
            {values.mode === "compare" ? "Compare saved solutions" : "Run two-seed sensitivity"}
          </button>
          {comparisons.map((item) => (
            <button className="button" key={item.id} onClick={() => void loadResult(item.id)}>
              Reopen here · {item.name}
            </button>
          ))}
        </section>
      )}
      {activeResult && (
        <section className="structure-inline-result" aria-label="Topic model result">
          <StructureResultViewer
            detail={activeResult}
            source={source}
            project={project}
            onChanged={async () => {
              await onChanged();
              await loadResult(activeResult.object.id);
            }}
            onOpenObject={onOpenResult}
            onOpenStructure={(id, mode = "compare") => {
              draft.update({ mode, referenceId: id });
              setActiveResult(null);
            }}
          />
        </section>
      )}
    </section>
  );
}
