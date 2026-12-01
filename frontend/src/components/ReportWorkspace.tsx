import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import { useEffect, useMemo, useRef, useState } from "react";
// Loads Plotly and exposes it to the report preview iframe (see plotlyScientific.ts).
import "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type {
  ProjectResponse,
  ReportBlock,
  ReportResponse,
  ReportDraft,
  ReportParagraph,
} from "../types/contracts";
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
  onExportProject,
  onCompleted,
  portableDraft,
  onPortableDraft,
  storageNamespace,
}: {
  source: DataSource;
  project: ProjectResponse;
  reportId?: string | null;
  onChanged: () => Promise<void>;
  /** Downloads the whole project (dataset, analyses and this report) as a .nlpsych file. */
  onExportProject?: () => Promise<void> | void;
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
  const [supplementHtml, setSupplementHtml] = useState("");
  const [blocks, setBlocks] = useState<ReportBlock[]>(portableDraft?.blocks ?? []);
  const [note, setNote] = useState(portableDraft?.note ?? "");
  const [name, setName] = useState(portableDraft?.name ?? "Research report");

  const [addSource, setAddSource] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const readOnly = source.mode === "static";
  // The read-only demo cannot compose reports, so it opens the saved example report.
  const exampleReportId = readOnly
    ? project.objects.find((item) => item.kind === "report")?.id
    : undefined;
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
      const reportToOpen = saved?.reportId || localStorage.getItem(currentKey) || exampleReportId;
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
  }, [
    available,
    currentKey,
    draftKey,
    exampleReportId,
    project.id,
    reportId,
    source,
    storageNamespace,
  ]);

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
    });
  }, [blocks, name, note, report?.report_id, selected]);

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
        setStatus("Building reports requires the local app.");
        return;
      }
      setReport(loaded);
      setBlocks(loaded.blocks);
      setName(loaded.name);
      setStatus("Report saved.");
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
        setStatus("Restored the saved version.");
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
      setStatus(`Saved version ${loaded.report_revision}.`);
      await onChanged();
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function exportArtifact(format: "html" | "markdown" | "draft-html" | "draft-markdown") {
    if (!report) return;
    setBusy(true);
    setStatus("");
    try {
      const artifact = await source.exportReport(report.report_id, format);
      if (artifact) download(artifact.filename, artifact.blob);
      setStatus(`Prepared the ${format.toUpperCase()} report.`);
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
          <p className="eyebrow">Report</p>
          <h2 id="report-workspace-title">{report ? report.name : "Build a report"}</h2>
          <p>
            Methods, results and figures are written from the saved analyses. Your own notes are
            marked as yours.
          </p>
        </div>
        <span className="badge">
          {report ? `Revision ${report.report_revision}` : "Not yet saved"}
        </span>
      </div>
      {readOnly && (
        <div className="inline-note">
          Example report · read-only. Everything in it was computed and rendered by NLPsych from the
          saved example analyses. Editing, revising and exporting require the local application.
        </div>
      )}
      {status && (
        <div className="status" role="status">
          {status}
        </div>
      )}
      {!report && reportId ? (
        <div className="card report-loading" role="status">
          Loading the report…
        </div>
      ) : !report ? (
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
          <div className="report-layout">
            <div className="report-main">
              {report.draft && report.draft.questions.length + report.draft.summary.length > 0 && (
                <ReportDraftView
                  draft={report.draft}
                  onEdit={
                    readOnly
                      ? undefined
                      : async (paragraph, text) => {
                          const updated = await source.editReportParagraph(
                            report.report_id,
                            paragraph.id,
                            text,
                            paragraph.generated,
                            report.project_revision,
                          );
                          if (updated) setReport(updated);
                          await onChanged();
                        }
                  }
                />
              )}
              <div className="report-builder-grid">
                <details
                  className="card report-preview"
                  onToggle={(event) => {
                    if (!(event.currentTarget as HTMLDetailsElement).open) return;
                    if (report.html || supplementHtml) return;
                    void source
                      .loadReportSupplement(report.report_id)
                      .then((html) => setSupplementHtml(html ?? ""))
                      .catch((reason) =>
                        setStatus(reason instanceof Error ? reason.message : String(reason)),
                      );
                  }}
                >
                  <summary className="section-title">
                    <h3>Supplement: every result's full record</h3>
                  </summary>
                  {report.html || supplementHtml ? (
                    <iframe
                      title="Research report preview"
                      srcDoc={report.html || supplementHtml}
                    />
                  ) : (
                    <p className="muted small">Loading every result's full record…</p>
                  )}
                </details>
                <details className="card report-outline">
                  <summary className="section-title">
                    <h3>
                      {readOnly ? "Contents" : "Edit sections"} (
                      {blocks.filter((block) => block.visible).length})
                    </h3>
                  </summary>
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
                                {block.placement === "appendix" && (
                                  <span className="chip">appendix</span>
                                )}
                              </div>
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
                              .filter(
                                (item) => !blocks.some((block) => block.source_id === item.id),
                              )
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
                                onChange={(event) =>
                                  updateBlock(index, { title: event.target.value })
                                }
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
                                {block.kind.replaceAll("_", " ")} · {block.placement}
                                {block.figure_name ? ` / ${block.figure_name}` : ""}
                                {block.source_revision
                                  ? ` · revision ${block.source_revision}`
                                  : ""}
                              </small>
                              {block.source_status === "newer_revision_available" && (
                                <div className="inline-note">
                                  A newer version of this figure exists; the report still uses this
                                  one.{" "}
                                  <button
                                    className="button small"
                                    onClick={() => updateToNewer(block)}
                                  >
                                    Use the newer version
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
                        <button
                          className="button"
                          disabled={busy}
                          onClick={() => void previewEdits()}
                        >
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
                </details>
              </div>
            </div>
            <section className="model-tested report-export">
              <h2>Export and share</h2>
              {report.draft?.share_checks && (
                <ul className="share-checks" aria-label="Before you share">
                  {report.draft.share_checks.map((check) => (
                    <li key={check.text} className={check.ok ? "ok" : "warn"}>
                      {check.text}
                    </li>
                  ))}
                </ul>
              )}
              <p>{report.disclosure.warning}</p>
              <p>{report.disclosure.project_archive_note}</p>
              {report.disclosure.row_level_result_artifacts_present && (
                <div className="inline-note">
                  Detected {report.disclosure.row_level_artifacts.length} result or figure
                  artifact(s) that may contain row-level content.
                </div>
              )}
              <p className="muted small">
                {report.disclosure.activity_history_note ||
                  "Activity history is not exported as an exhaustive research record."}
              </p>
              {readOnly ? (
                <div className="inline-note">
                  The local application exports this report on its own (HTML or Markdown) or as part
                  of the complete project file (.nlpsych).
                </div>
              ) : (
                <div className="button-row">
                  <button
                    className="button primary"
                    disabled={busy}
                    onClick={() => void exportArtifact("draft-markdown")}
                  >
                    Paper draft · Markdown
                  </button>
                  <button
                    className="button"
                    disabled={busy}
                    onClick={() => void exportArtifact("draft-html")}
                  >
                    Paper draft · HTML (print to PDF)
                  </button>
                  <button
                    className="button"
                    disabled={busy}
                    onClick={() => void exportArtifact("html")}
                  >
                    Supplement · HTML
                  </button>
                  <button
                    className="button"
                    disabled={busy}
                    onClick={() => void exportArtifact("markdown")}
                  >
                    Supplement · Markdown
                  </button>
                  {onExportProject && (
                    <button
                      className="button"
                      disabled={busy}
                      onClick={() => void onExportProject()}
                    >
                      Reproducibility package (.nlpsych, includes the data)
                    </button>
                  )}
                </div>
              )}
            </section>
          </div>
        </>
      )}
    </section>
  );
}

const Plot = createPlotlyComponent(Plotly);

type EditParagraph = (paragraph: ReportParagraph, text: string | null) => Promise<void>;

/** A draft paragraph you can rewrite in place; the generated text is kept to restore or compare. */
function Paragraph({
  paragraph,
  onEdit,
  as = "p",
  className,
}: {
  paragraph: ReportParagraph;
  onEdit?: EditParagraph;
  as?: "p" | "li" | "h2";
  className?: string;
}) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(paragraph.text);
  const [saving, setSaving] = useState(false);
  const Tag = as;
  const save = async (value: string | null) => {
    if (!onEdit) return;
    setSaving(true);
    try {
      await onEdit(paragraph, value);
      setEditing(false);
    } finally {
      setSaving(false);
    }
  };
  if (editing)
    return (
      <Tag className={`report-paragraph editing ${className ?? ""}`}>
        <textarea
          aria-label="Edit this paragraph"
          value={text}
          rows={Math.min(12, Math.max(2, Math.ceil(text.length / 90)))}
          onChange={(event) => setText(event.target.value)}
          autoFocus
        />
        <span className="report-paragraph-actions">
          <button
            className="button small primary"
            disabled={saving}
            onClick={() => void save(text)}
          >
            Save
          </button>
          <button
            className="button small"
            onClick={() => (setText(paragraph.text), setEditing(false))}
          >
            Cancel
          </button>
        </span>
      </Tag>
    );
  return (
    <Tag className={`report-paragraph ${paragraph.edited ? "edited" : ""} ${className ?? ""}`}>
      {paragraph.text}
      {paragraph.edited && <span className="report-edit-mark">edited by you</span>}
      {onEdit && (
        <span className="report-paragraph-actions">
          <button
            className="text-button"
            onClick={() => (setText(paragraph.text), setEditing(true))}
          >
            Edit
          </button>
          {paragraph.edited && (
            <button className="text-button" disabled={saving} onClick={() => void save(null)}>
              Restore generated text
            </button>
          )}
        </span>
      )}
      {paragraph.changed && (
        <span className="report-paragraph-changed">
          The result behind this paragraph changed since you edited it. NLPsych now writes: “
          {paragraph.generated}”
        </span>
      )}
    </Tag>
  );
}

function ReportDraftView({ draft, onEdit }: { draft: ReportDraft; onEdit?: EditParagraph }) {
  const [headline, ...rest] = draft.summary;
  return (
    <div className="report-draft">
      {headline && (
        <section className="model-answer-card supported" aria-label="Summary">
          <p className="overline">Summary</p>
          <Paragraph paragraph={headline} onEdit={onEdit} as="h2" />
          {rest.length > 0 && (
            <ul className="report-summary-list">
              {rest.map((line) => (
                <Paragraph key={line.id} paragraph={line} onEdit={onEdit} as="li" />
              ))}
            </ul>
          )}
        </section>
      )}
      <section className="model-tested">
        <h2>Results</h2>
        {draft.questions.map((question, index) => (
          <div key={question.id} className="report-question">
            <h3>{question.name}</h3>
            {question.results.map((paragraph) => (
              <Paragraph key={paragraph.id} paragraph={paragraph} onEdit={onEdit} />
            ))}
            {((question.gains?.length ?? 0) > 0 || (question.figures?.length ?? 0) > 0) && (
              <div className="model-chart-grid">
                {question.gains?.map((gain) => (
                  <section key={`gain-${gain.outcome}`} className="model-chart-card">
                    <div className="model-card-head">
                      <h3>
                        Gain over {gain.reference} · {gain.outcome}
                      </h3>
                    </div>
                    <Plot
                      data={
                        [
                          {
                            type: "histogram",
                            x: gain.null,
                            nbinsx: 30,
                            marker: { color: "#aab0c4" },
                            hovertemplate: "%{y} permutations<extra></extra>",
                          },
                        ] as never
                      }
                      layout={
                        {
                          autosize: true,
                          height: 230,
                          margin: { l: 48, r: 12, t: 8, b: 44 },
                          showlegend: false,
                          xaxis: {
                            title: { text: `Gain in ${gain.metric_label}` },
                            zeroline: false,
                          },
                          yaxis: { title: { text: "Permutations" } },
                          shapes: [
                            {
                              type: "line",
                              x0: gain.observed,
                              x1: gain.observed,
                              yref: "paper",
                              y0: 0,
                              y1: 1,
                              line: { color: "#1f7a61", width: 3 },
                            },
                          ],
                          annotations: [
                            {
                              x: gain.observed,
                              yref: "paper",
                              y: 1,
                              text: `Observed ${gain.observed.toFixed(3)}`,
                              showarrow: false,
                              xanchor: "right",
                              xshift: -6,
                              yanchor: "top",
                              font: { color: "#1f7a61", size: 12 },
                            },
                          ],
                        } as never
                      }
                      config={{ displaylogo: false, responsive: true } as never}
                      useResizeHandler
                      className="model-chart"
                      style={{ width: "100%", height: 230 }}
                    />
                    <p>
                      Observed gain (green) against {gain.null.length} permutations with the added
                      predictors&apos; contribution removed (Freedman–Lane).
                    </p>
                  </section>
                ))}
                {question.figures?.map((panel) => (
                  <section key={`fit-${panel.outcome}`} className="model-chart-card">
                    <div className="model-card-head">
                      <h3>Observed vs predicted · {panel.outcome}</h3>
                    </div>
                    <Plot
                      data={panel.figure.data as never}
                      layout={
                        {
                          ...panel.figure.layout,
                          title: undefined,
                          autosize: true,
                          height: 260,
                          margin: { l: 48, r: 12, t: 8, b: 44 },
                        } as never
                      }
                      config={{ displaylogo: false, responsive: true } as never}
                      useResizeHandler
                      className="model-chart"
                      style={{ width: "100%", height: 260 }}
                    />
                    <p>Each point is one observation&apos;s cross-validated prediction.</p>
                  </section>
                ))}
              </div>
            )}
            {question.table.rows.length > 0 && (
              <div className="table-wrap">
                <table className="scientific-table">
                  <caption>
                    Table {index + 1}. Cross-validated performance, mean over repeats.
                  </caption>
                  <thead>
                    <tr>
                      {question.table.columns.map((column) => (
                        <th key={column}>{column}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {question.table.rows.map((row) => (
                      <tr key={row.join("|")}>
                        {row.map((cell, cellIndex) => (
                          <td key={cellIndex}>{cell}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ))}
      </section>
      {draft.questions.some((question) => question.checks.length) && (
        <section className="model-tested">
          <h2>Robustness</h2>
          <ul className="report-checks">
            {draft.questions.flatMap((question) =>
              question.checks.map((check) => (
                <Paragraph key={check.id} paragraph={check} onEdit={onEdit} as="li" />
              )),
            )}
          </ul>
        </section>
      )}
      <section className="model-tested">
        <h2>Methods</h2>
        {draft.methods.map((paragraph) => (
          <Paragraph
            key={paragraph.id}
            paragraph={paragraph}
            onEdit={onEdit}
            className="report-methods"
          />
        ))}
        <p className="muted small">
          Written from your saved results by fixed templates. Edit any paragraph in place; your text
          is kept, marked as yours, and used in every export. NLPsych adds no interpretation.
        </p>
      </section>
    </div>
  );
}
