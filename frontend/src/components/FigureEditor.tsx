import { useEffect, useMemo, useState } from "react";
import type {
  FigureResponse,
  FigureSpec,
  Observation,
  ReproductionResponse,
  WorkspaceBundle,
} from "../types/contracts";
import type { DataSource } from "../services/dataSource";
import { ProjectionMap } from "./ProjectionMap";

function download(name: string, body: string, type = "application/json") {
  const url = URL.createObjectURL(new Blob([body], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

export function FigureEditor({
  source,
  bundle,
  figure,
  observations,
  selectedId,
  onSelect,
  onFigure,
}: {
  source: DataSource;
  bundle: WorkspaceBundle;
  figure: FigureResponse;
  observations: Observation[];
  selectedId: string;
  onSelect: (id: string) => void;
  onFigure: (figure: FigureResponse) => void;
}) {
  const draftKey = `nlpsych-figure-draft:${bundle.project.data_hash || bundle.project.id}:${figure.id}`;
  const [draft, setDraft] = useState<FigureSpec>(() => {
    try {
      return JSON.parse(sessionStorage.getItem(draftKey) ?? "null") ?? figure.spec;
    } catch {
      return figure.spec;
    }
  });
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const eligibleColors = useMemo(
    () => [...new Set(observations.flatMap((item) => Object.keys(item.metadata)))],
    [observations],
  );
  useEffect(() => {
    sessionStorage.setItem(draftKey, JSON.stringify(draft));
  }, [draftKey, draft]);
  const update = <K extends keyof FigureSpec>(key: K, value: FigureSpec[K]) =>
    setDraft((prior) => ({ ...prior, [key]: value }));
  async function apply() {
    setBusy(true);
    setStatus("");
    try {
      onFigure(await source.previewFigure(figure.id, draft, { ...bundle, figure }));
      setStatus(
        source.mode === "local"
          ? "Redrawn from the unchanged map."
          : "Restyled in your browser (read-only demo).",
      );
    } catch (error) {
      setStatus(
        `Could not update figure: ${error instanceof Error ? error.message : String(error)}`,
      );
    } finally {
      setBusy(false);
    }
  }
  async function reproduction() {
    const result: ReproductionResponse | null = await source.reproduction(figure.id);
    if (!result) {
      setStatus("The Python script is available in the local app.");
      return;
    }
    download(result.filename, result.code, "text/x-python");
    download(result.spec_filename, JSON.stringify(figure.spec, null, 2));
    setStatus("Downloaded the Python script and figure settings.");
  }
  async function htmlExport() {
    try {
      const html = await source.htmlExport(figure.id, figure.spec);
      if (!html) {
        setStatus(
          "Self-contained HTML export is available only in the installed local application.",
        );
        return;
      }
      download(`${figure.id}.html`, html, "text/html");
      setStatus("Downloaded the figure as interactive HTML.");
    } catch (error) {
      setStatus(`Could not export HTML: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  return (
    <section aria-labelledby="figure-editor-title">
      <div className="eyebrow">Figures / Saved projection source</div>
      <div className="title-row">
        <div>
          <h1 id="figure-editor-title">Edit semantic-map presentation</h1>
          <p>Change how the map looks. The positions and texts stay the same.</p>
        </div>
        <span className="badge">Session figure</span>
      </div>
      <div className="editor-grid">
        <div className="card figure-canvas">
          <ProjectionMap
            figure={figure}
            observations={observations}
            selectedId={selectedId}
            onSelect={onSelect}
          />
        </div>
        <form
          className="card editor-controls"
          onSubmit={(event) => {
            event.preventDefault();
            void apply();
          }}
        >
          <h2>Presentation</h2>
          <label>
            Figure title
            <input
              value={draft.title}
              maxLength={120}
              onChange={(event) => update("title", event.target.value)}
            />
          </label>
          <label>
            Point size <output>{draft.point_size}</output>
            <input
              type="range"
              min="4"
              max="18"
              step="1"
              value={draft.point_size}
              onChange={(event) => update("point_size", Number(event.target.value))}
            />
          </label>
          <label>
            Opacity <output>{draft.opacity.toFixed(2)}</output>
            <input
              type="range"
              min="0.3"
              max="1"
              step="0.05"
              value={draft.opacity}
              onChange={(event) => update("opacity", Number(event.target.value))}
            />
          </label>
          <label>
            Color points by
            <select
              value={
                eligibleColors.includes(draft.color_by) || draft.color_by === "none"
                  ? draft.color_by
                  : "none"
              }
              onChange={(event) => update("color_by", event.target.value)}
            >
              <option value="none">One color</option>
              {eligibleColors.map((field) => (
                <option key={field} value={field}>
                  {field.replaceAll("_", " ")}
                </option>
              ))}
            </select>
            <small>
              Numeric variables use a continuous scale; categorical variables are limited to 24
              displayed levels. Missing values remain labeled.
            </small>
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={draft.show_labels}
              onChange={(event) => update("show_labels", event.target.checked)}
            />
            Show observation labels
          </label>
          <button className="button primary" disabled={busy}>
            {busy ? "Regenerating…" : source.mode === "local" ? "Redraw" : "Preview presentation"}
          </button>
          <p className="scope">
            {source.mode === "local"
              ? "The figure is redrawn from your saved results."
              : "Changes apply in your browser only."}
          </p>
        </form>
      </div>
      <div className="card export-card">
        <div>
          <p className="overline">Reproducible output</p>
          <h2>Export this exact view</h2>
          <p>
            Download the figure as Plotly JSON; the local app also offers interactive HTML and a
            Python script that redraws it.
          </p>
        </div>
        <div className="button-row">
          <button
            className="button"
            onClick={() =>
              download(`${figure.id}.plotly.json`, JSON.stringify(figure.figure, null, 2))
            }
          >
            Download Plotly JSON
          </button>
          <button
            className="button"
            onClick={() => download(`${figure.id}.spec.json`, JSON.stringify(figure.spec, null, 2))}
          >
            Download spec
          </button>
          <button
            className="button"
            onClick={() => void htmlExport()}
            disabled={source.mode === "static"}
          >
            Download HTML
          </button>
          <button
            className="button"
            onClick={() => void reproduction()}
            disabled={source.mode === "static"}
          >
            Download Python script
          </button>
        </div>
      </div>
      {status && (
        <p className="status" role="status">
          {status}
        </p>
      )}
    </section>
  );
}
