import { useEffect, useMemo, useRef, useState } from "react";
import type { DataSource } from "../services/dataSource";
import type { ProjectResponse, ReportBlock, ReportResponse } from "../types/contracts";
import type { ReportEditorDraft } from "../workspace/types";

function download(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

export function ReportWorkspace({
  source,
  project,
  reportId,
  onChanged,
  onCompleted,
  portableDraft,
  onPortableDraft,
  storageNamespace,
}: {
  source: DataSource;
  project: ProjectResponse;
  reportId?: string | null;
  onChanged: () => Promise<void>;
  onCompleted?: (id: string) => void;
  portableDraft?: ReportEditorDraft;
  onPortableDraft?: (draft: ReportEditorDraft) => void;
  storageNamespace?: string;
}) {
  const available = useMemo(
    () =>
      project.objects.filter(
        (item) =>
          !item.id.startsWith("figure:") &&
          item.kind !== "report" &&
          ["model_result", "representation", "projection", "structure", "figure"].includes(
            item.kind,
          ) &&
          !["stale", "archived"].includes(item.status),
      ),
    [project.objects],
  );
  const [selected, setSelected] = useState<string[]>(portableDraft?.selected ?? []);
  const [report, setReport] = useState<ReportResponse | null>(null);
  const [blocks, setBlocks] = useState<ReportBlock[]>(portableDraft?.blocks ?? []);
  const [note, setNote] = useState(portableDraft?.note ?? "");
  const [name, setName] = useState(portableDraft?.name ?? "Research report");
  const [includeData, setIncludeData] = useState(portableDraft?.includeData ?? false);
  const [omitSensitive, setOmitSensitive] = useState(portableDraft?.omitSensitive ?? false);
  const [addSource, setAddSource] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const readOnly = source.mode === "static";
  const initialPortableDraft = useRef(portableDraft);
  const portableDraftCallback = useRef(onPortableDraft);
  const draftKey = `nlpsych-report-draft:${storageNamespace ?? project.id}`;
  const currentKey = `nlpsych-current-report:${storageNamespace ?? project.id}`;

  useEffect(() => {
    portableDraftCallback.current = onPortableDraft;
  }, [onPortableDraft]);

  useEffect(() => {
    if (reportId) return;
    if (initialPortableDraft.current) return;
    try {
      const saved = JSON.parse(sessionStorage.getItem(draftKey) || "null") as {
        selected?: string[];
        note?: string;
        name?: string;
        reportId?: string;
        blocks?: ReportBlock[];
      } | null;
      if (saved?.selected) setSelected(saved.selected);
      if (typeof saved?.note === "string") setNote(saved.note);
      if (saved?.name) setName(saved.name);
      if (saved?.blocks) setBlocks(saved.blocks);
      const reportToOpen = saved?.reportId || localStorage.getItem(currentKey);
      if (reportToOpen)
        source
          .loadReport(reportToOpen)
          .then((loaded) => {
            if (!loaded) return;
            setReport(loaded);
            setBlocks(saved?.blocks?.length ? saved.blocks : loaded.blocks);
            setSelected(loaded.analysis_ids);
            setNote(saved?.note ?? loaded.researcher_note);
            setName(saved?.name ?? loaded.name);
          })
          .catch((reason) => setStatus(reason instanceof Error ? reason.message : String(reason)));
    } catch {
      /* ignore an invalid browser-only draft */
    }
    const seedKey = `nlpsych-report-seed:${storageNamespace ?? project.id}`;
    const seed = sessionStorage.getItem(seedKey);
    if (seed && available.some((item) => item.id === seed))
      setSelected((items) => (items.includes(seed) ? items : [...items, seed]));
    sessionStorage.removeItem(seedKey);
  }, [available, currentKey, draftKey, project.id, reportId, source, storageNamespace]);

  useEffect(() => {
    sessionStorage.setItem(
      draftKey,
      JSON.stringify({ selected, note, name, reportId: report?.report_id, blocks }),
    );
    if (report?.report_id) localStorage.setItem(currentKey, report.report_id);
  }, [blocks, currentKey, draftKey, name, note, report?.report_id, selected]);

  useEffect(() => {
    portableDraftCallback.current?.({
      selected,
      blocks,
      note,
      name,
      reportId: report?.report_id ?? initialPortableDraft.current?.reportId,
      includeData,
      omitSensitive,
    });
  }, [blocks, includeData, name, note, omitSensitive, report?.report_id, selected]);

  useEffect(() => {
    let active = true;
    if (!reportId)
      return () => {
        active = false;
      };
    setBusy(true);
    source
      .loadReport(reportId)
      .then((loaded) => {
        if (!active || !loaded) return;
        setReport(loaded);
        const restored = initialPortableDraft.current;
        setBlocks(restored?.blocks.length ? restored.blocks : loaded.blocks);
        setNote(restored?.note ?? loaded.researcher_note);
        setName(restored?.name ?? loaded.name);
        setSelected(restored?.selected.length ? restored.selected : loaded.analysis_ids);
        initialPortableDraft.current = undefined;
      })
      .catch(
        (reason) => active && setStatus(reason instanceof Error ? reason.message : String(reason)),
      )
      .finally(() => active && setBusy(false));
    return () => {
      active = false;
    };
  }, [reportId, source]);

  async function create() {
    if (!selected.length) {
      setStatus("Select at least one saved analysis.");
      return;
    }
    setBusy(true);
    setStatus("");
    try {
      const loaded = await source.createReport(name, selected, note, project.revision);
      if (!loaded) {
        setStatus("Report generation requires the local Python application.");
        return;
      }
      setReport(loaded);
      setBlocks(loaded.blocks);
      setName(loaded.name);
      setStatus("Saved a source-pinned report composition.");
      onCompleted?.(loaded.report_id);
      await onChanged();
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  function updateBlock(index: number, change: Partial<ReportBlock>) {
    setBlocks((items) =>
      items.map((item, position) => (position === index ? { ...item, ...change } : item)),
    );
  }

  function move(index: number, offset: number) {
    setBlocks((items) => {
      const target = index + offset;
      if (target < 0 || target >= items.length) return items;
      const next = [...items];
      [next[index], next[target]] = [next[target], next[index]];
      return next;
    });
  }

  function addResearcherBlock() {
    const sourceId = report?.analysis_ids[0] || selected[0];
    if (!sourceId) return;
    setBlocks((items) => [
      ...items,
      {
        id: `researcher_text:${Date.now()}`,
        kind: "researcher_text",
        source_id: sourceId,
        figure_name: null,
        placement: "main",
        visible: true,
        title: "Researcher note",
        caption: "",
      },
    ]);
  }

  function addSelectedSource() {
    if (!addSource || blocks.some((block) => block.source_id === addSource)) {
      setStatus(
        addSource
          ? "That saved result is already represented in this composition."
          : "Choose a saved result to add.",
      );
      return;
    }
    const item = available.find((candidate) => candidate.id === addSource);
    if (!item) return;
    setBlocks((current) => [
      ...current,
      {
        id: `analysis:${addSource}`,
        kind: "analysis",
        source_id: addSource,
        figure_name: null,
        placement: "main",
        visible: true,
        title: item.name,
        caption: "",
      },
      {
        id: `appendix:${addSource}`,
        kind: "appendix",
        source_id: addSource,
        figure_name: null,
        placement: "appendix",
        visible: true,
        title: `${item.name} — technical record`,
        caption: "",
      },
    ]);
    setAddSource("");
  }

  function updateToNewer(block: ReportBlock) {
    if (!block.newer_source_id) return;
    const old = block.source_id;
    setBlocks((items) =>
      items.map((item) =>
        item.source_id === old
          ? {
              ...item,
              source_id: block.newer_source_id!,
              id: item.id.replace(old, block.newer_source_id!),
              source_revision: undefined,
              revision_root_id: block.revision_root_id,
              source_fingerprint: undefined,
              source_status: "pinned",
              newer_source_id: null,
            }
          : item,
      ),
    );
  }

  async function previewEdits() {
    if (!report) return;
    setBusy(true);
    try {
      const loaded = await source.previewReport(report.report_id, blocks, note);
      if (loaded) {
        setReport(loaded);
        setBlocks(loaded.blocks);
        setStatus("Preview updated without saving or recomputing analyses.");
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function restoreSavedComposition() {
    if (
      !report ||
      !window.confirm(
        "Discard the current unsaved block edits and restore the saved report revision?",
      )
    )
      return;
    setBusy(true);
    try {
      const loaded = await source.loadReport(report.report_id);
      if (loaded) {
        setReport(loaded);
        setBlocks(loaded.blocks);
        setNote(loaded.researcher_note);
        setName(loaded.name);
        setStatus("Restored the saved revision. Scientific sources were unchanged.");
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function saveRevision() {
    if (!report) return;
    setBusy(true);
    setStatus("");
    try {
      const rootName = name.replace(/ · revision \d+$/, "");
      const loaded = await source.reviseReport(
        report.report_id,
        `${rootName} · revision ${report.report_revision + 1}`,
        blocks,
        note,
        report.project_revision,
      );
      if (!loaded) return;
      setReport(loaded);
      setBlocks(loaded.blocks);
      setName(loaded.name);
      setStatus(`Saved immutable report revision ${loaded.report_revision}.`);
      await onChanged();
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function exportArtifact(format: "html" | "markdown" | "bundle") {
    if (!report) return;
    setBusy(true);
    setStatus("");
    try {
      const artifact = await source.exportReport(
        report.report_id,
        format,
        format === "bundle" && includeData,
        format === "bundle" && omitSensitive,
      );
      if (artifact) download(artifact.filename, artifact.blob);
      setStatus(
        `Prepared ${format === "bundle" ? "the reproducibility package" : format.toUpperCase()} from pinned sources.`,
      );
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="workflow report-workspace" aria-labelledby="report-workspace-title">
      <div className="workflow-head">
        <div>
          <p className="eyebrow">Report / reproducibility</p>
          <h2 id="report-workspace-title">Build a factual, source-pinned research report</h2>
          <p>
            Python renders saved facts and figures. Researcher notes remain visibly separate from
            generated methods and results.
          </p>
        </div>
        <span className="badge">
          {report ? `Revision ${report.report_revision}` : "Not yet saved"}
        </span>
      </div>
      {readOnly && (
        <div className="inline-note">
          Prepared synthetic report · read-only. Its facts, tables and figure were rendered by
          Python from exact saved demo objects. Editing, revision and reproducibility export require
          the local application.
        </div>
      )}
      {status && (
        <div className="status" role="status">
          {status}
        </div>
      )}
      {!report ? (
        <div className="card report-create">
          <label>
            Report name
            <input value={name} onChange={(event) => setName(event.target.value)} />
          </label>
          <label>
            Researcher note
            <textarea
              value={note}
              onChange={(event) => setNote(event.target.value)}
              placeholder="Optional context or interpretation written by the researcher"
            />
          </label>
          <fieldset>
            <legend>Select saved analyses and figures</legend>
            <p className="muted small">
              Choose several families in one action. The recipe includes all saved outcomes and
              never filters by statistical significance.
            </p>
            <div className="report-source-list">
              {!available.length && (
                <div className="report-source-empty">
                  <strong>No reportable results yet</strong>
                  <span>
                    Save an analysis or figure first. It will become available here without
                    rebuilding this report draft.
                  </span>
                </div>
              )}
              {available.map((item) => (
                <label key={item.id} className="check-row">
                  <input
                    type="checkbox"
                    checked={selected.includes(item.id)}
                    onChange={() =>
                      setSelected((items) =>
                        items.includes(item.id)
                          ? items.filter((id) => id !== item.id)
                          : [...items, item.id],
                      )
                    }
                  />
                  <span>
                    <strong>{item.name}</strong>
                    <small>
                      {item.kind.replaceAll("_", " ")} · {item.id}
                    </small>
                  </span>
                </label>
              ))}
            </div>
          </fieldset>
          <button
            className="button primary"
            disabled={busy || !selected.length || source.mode === "static"}
            onClick={() => void create()}
          >
            Generate and save report
          </button>
        </div>
      ) : (
        <>
          <div className="report-builder-grid">
            <section className="card report-outline">
              <div className="section-title">
                <div>
                  <p className="overline">Composition</p>
                  <h3>Report blocks</h3>
                </div>
                <span className="chip">
                  {blocks.filter((block) => block.visible).length} visible
                </span>
              </div>
              {readOnly ? (
                <>
                  <div className="prepared-report-note">
                    <strong>Researcher note</strong>
                    <p>{note}</p>
                  </div>
                  <ol className="report-block-list prepared-report-blocks">
                    {blocks
                      .filter((block) => block.visible)
                      .map((block) => (
                        <li key={block.id}>
                          <div className="prepared-report-block-title">
                            <strong>{block.title}</strong>
                            <span className="chip">{block.placement}</span>
                          </div>
                          {block.caption && <p>{block.caption}</p>}
                          <small>
                            {block.kind.replaceAll("_", " ")} · pinned {block.source_id}
                            {block.figure_name ? ` / ${block.figure_name}` : ""}
                            {block.source_revision ? ` · revision ${block.source_revision}` : ""}
                          </small>
                        </li>
                      ))}
                  </ol>
                </>
              ) : (
                <>
                  <label>
                    Researcher note
                    <textarea value={note} onChange={(event) => setNote(event.target.value)} />
                  </label>
                  <div className="report-add-row">
                    <label>
                      Add saved result
                      <select
                        value={addSource}
                        onChange={(event) => setAddSource(event.target.value)}
                      >
                        <option value="">Choose an artifact…</option>
                        {available
                          .filter((item) => !blocks.some((block) => block.source_id === item.id))
                          .map((item) => (
                            <option key={item.id} value={item.id}>
                              {item.name}
                            </option>
                          ))}
                      </select>
                    </label>
                    <button className="button" onClick={addSelectedSource}>
                      Add
                    </button>
                    <button className="button" onClick={addResearcherBlock}>
                      Add authored note
                    </button>
                  </div>
                  <ol className="report-block-list">
                    {blocks.map((block, index) => (
                      <li key={block.id} className={block.visible ? "" : "is-hidden"}>
                        <label>
                          Short heading
                          <input
                            value={block.title}
                            onChange={(event) => updateBlock(index, { title: event.target.value })}
                          />
                        </label>
                        {(block.kind === "figure" || block.kind === "researcher_text") && (
                          <label>
                            {block.kind === "figure"
                              ? "Researcher caption"
                              : "Researcher-authored text"}
                            <textarea
                              value={block.caption}
                              onChange={(event) =>
                                updateBlock(index, { caption: event.target.value })
                              }
                            />
                          </label>
                        )}
                        <div>
                          <small>
                            {block.kind} · {block.placement} · pinned {block.source_id}
                            {block.figure_name ? ` / ${block.figure_name}` : ""}
                            {block.source_revision ? ` · revision ${block.source_revision}` : ""}
                          </small>
                          {block.source_status === "newer_revision_available" && (
                            <div className="inline-note">
                              A newer saved figure revision exists. This report remains pinned.{" "}
                              <button className="button small" onClick={() => updateToNewer(block)}>
                                Update deliberately
                              </button>
                            </div>
                          )}
                          {block.source_status === "missing" && (
                            <div className="inline-note warning">
                              Pinned source is unavailable; it was not silently replaced.
                            </div>
                          )}
                        </div>
                        <div className="button-row">
                          <button
                            className="button small"
                            aria-label={`Move ${block.title} up`}
                            disabled={index === 0}
                            onClick={() => move(index, -1)}
                          >
                            ↑
                          </button>
                          <button
                            className="button small"
                            aria-label={`Move ${block.title} down`}
                            disabled={index === blocks.length - 1}
                            onClick={() => move(index, 1)}
                          >
                            ↓
                          </button>
                          <button
                            className="button small"
                            onClick={() =>
                              updateBlock(index, {
                                placement: block.placement === "main" ? "appendix" : "main",
                              })
                            }
                          >
                            Move to {block.placement === "main" ? "appendix" : "main"}
                          </button>
                          <button
                            className="button small"
                            onClick={() => updateBlock(index, { visible: !block.visible })}
                          >
                            {block.visible ? "Remove" : "Restore"}
                          </button>
                        </div>
                      </li>
                    ))}
                  </ol>
                  <div className="button-row">
                    <button className="button" disabled={busy} onClick={() => void previewEdits()}>
                      Update preview
                    </button>
                    <button
                      className="button"
                      disabled={busy}
                      onClick={() => void restoreSavedComposition()}
                    >
                      Restore saved revision
                    </button>
                    <button
                      className="button primary"
                      disabled={busy}
                      onClick={() => void saveRevision()}
                    >
                      Save as new report revision
                    </button>
                  </div>
                </>
              )}
            </section>
            <section className="card report-preview">
              <div className="section-title">
                <div>
                  <p className="overline">Python render</p>
                  <h3>Readable report preview</h3>
                </div>
                <span className="chip">Main + appendix</span>
              </div>
              <iframe title="Research report preview" srcDoc={report.html} />
            </section>
          </div>
          <section className="card disclosure-card">
            <p className="overline">Pre-export disclosure</p>
            <h3>Data and artifact scope</h3>
            <p>{report.disclosure.warning}</p>
            <p>{report.disclosure.project_archive_note}</p>
            {report.disclosure.row_level_result_artifacts_present && (
              <div className="inline-note">
                Detected {report.disclosure.row_level_artifacts.length} result or figure artifact(s)
                that may contain row-level content.
              </div>
            )}
            {!readOnly && (
              <>
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={includeData}
                    onChange={(event) => setIncludeData(event.target.checked)}
                  />
                  <span>
                    <strong>Include uploaded dataset in reproducibility ZIP</strong>
                    <small>
                      Off by default. Result artifacts may still contain participant-level
                      information.
                    </small>
                  </span>
                </label>
                <label className="check-row">
                  <input
                    type="checkbox"
                    checked={omitSensitive}
                    onChange={(event) => setOmitSensitive(event.target.checked)}
                  />
                  <span>
                    <strong>Omit artifacts flagged as potentially row-level</strong>
                    <small>
                      Conservative name, row-count and embedded-text checks are applied. This cannot
                      prove remaining authored labels are anonymous.
                    </small>
                  </span>
                </label>
              </>
            )}
            <p className="muted small">
              {report.disclosure.activity_history_note ||
                "Activity history is not exported as an exhaustive research record."}
            </p>
            {readOnly ? (
              <div className="inline-note">
                The local application can export this composition as HTML, Markdown, or a
                reproducibility ZIP with explicit data-inclusion choices.
              </div>
            ) : (
              <div className="button-row">
                <button
                  className="button"
                  disabled={busy}
                  onClick={() => void exportArtifact("html")}
                >
                  Download HTML
                </button>
                <button
                  className="button"
                  disabled={busy}
                  onClick={() => void exportArtifact("markdown")}
                >
                  Download Markdown
                </button>
                <button
                  className="button primary"
                  disabled={busy}
                  onClick={() => void exportArtifact("bundle")}
                >
                  Download reproducibility ZIP
                </button>
              </div>
            )}
          </section>
        </>
      )}
    </section>
  );
}
