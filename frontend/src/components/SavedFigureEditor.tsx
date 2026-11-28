import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import { humanize } from "./labels";
import type {
  ProjectResponse,
  SavedFigureAppearance,
  SavedFigureResponse,
  FigureNote,
} from "../types/contracts";
import {
  PALETTES,
  SIZE_PRESETS,
  STYLE_PRESETS,
  applyAppearance,
  PALETTE_LABELS,
  panelCount,
  usesGradient,
} from "./figureAppearance";
import type { FigureEditorDraft } from "../workspace/types";

const Plot = createPlotlyComponent(Plotly);
type ResolvedAppearance = Required<SavedFigureAppearance>;
export const appearanceDefaults: ResolvedAppearance = {
  title: "",
  subtitle: "",
  x_label: null,
  y_label: null,
  x_range: null,
  y_range: null,
  x_tick_format: "",
  y_tick_format: "",
  template: "plotly_white",
  show_legend: true,
  legend_position: "top",
  legend_title: "",
  width: null,
  height: 520,
  font_family: "Arial",
  font_size: 14,
  paper_bgcolor: "white",
  plot_bgcolor: "white",
  show_grid: true,
  margin_left: 58,
  margin_right: 32,
  margin_top: 82,
  margin_bottom: 56,
  marker_size: 10,
  marker_opacity: 0.82,
  marker_symbol: "circle",
  line_width: 2,
  categorical_palette: "brand",
  continuous_scale: "Viridis",
  color_by: null,
  show_labels: false,
  annotation_text: "",
  notes: [],
  custom_colors: [],
  sanitize_hover: false,
  show_panel_letters: true,
  horizontal_spacing: 0.1,
  vertical_spacing: 0.14,
};
function download(name: string, body: string, type = "application/json") {
  const url = URL.createObjectURL(new Blob([body], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
}
function RangeControl({
  label,
  value,
  onChange,
}: {
  label: string;
  value: [number, number] | null;
  onChange: (value: [number, number] | null) => void;
}) {
  return (
    <fieldset className="figure-range">
      <legend>{label}</legend>
      <label>
        Minimum
        <input
          aria-label={`${label} minimum`}
          type="number"
          value={value?.[0] ?? ""}
          placeholder="Auto"
          onChange={(event) =>
            onChange(
              event.target.value === ""
                ? null
                : [Number(event.target.value), value?.[1] ?? Number(event.target.value) + 1],
            )
          }
        />
      </label>
      <label>
        Maximum
        <input
          aria-label={`${label} maximum`}
          type="number"
          value={value?.[1] ?? ""}
          placeholder="Auto"
          onChange={(event) =>
            onChange(
              event.target.value === ""
                ? null
                : [value?.[0] ?? Number(event.target.value) - 1, Number(event.target.value)],
            )
          }
        />
      </label>
      <button type="button" className="button small" onClick={() => onChange(null)}>
        Auto
      </button>
    </fieldset>
  );
}

export function SavedFigureEditor({
  source,
  objectId,
  project,
  onChanged,
  onBack,
  onOpenFigure,
  portableDraft,
  onPortableDraft,
}: {
  source: DataSource;
  objectId: string;
  project: ProjectResponse;
  onChanged: () => Promise<void>;
  /** Back to the Figure Studio gallery. */
  onBack?: () => void;
  /** Open another figure (the version just saved). */
  onOpenFigure?: (id: string) => void;
  portableDraft?: FigureEditorDraft;
  onPortableDraft?: (draft: FigureEditorDraft) => void;
}) {
  const selectedId = objectId;
  const [figure, setFigure] = useState<SavedFigureResponse>();
  const [draft, setDraft] = useState<ResolvedAppearance>();
  const [baseline, setBaseline] = useState<ResolvedAppearance>();
  const [name, setName] = useState(portableDraft?.name ?? "Figure revision");
  const [busy, setBusy] = useState("");
  const [status, setStatus] = useState("");
  const [intentionalFork, setIntentionalFork] = useState(portableDraft?.intentionalFork ?? false);
  const initialPortableDraft = useRef(portableDraft);
  const portableDraftCallback = useRef(onPortableDraft);
  useEffect(() => {
    portableDraftCallback.current = onPortableDraft;
  }, [onPortableDraft]);
  useEffect(() => {
    if (!selectedId) return;
    let active = true;
    setFigure(undefined);
    setDraft(undefined);
    setBaseline(undefined);
    setStatus("");
    source
      .loadSavedFigure(selectedId)
      .then((loaded) => {
        if (!active) return;
        if (!loaded) {
          setStatus("This figure is not available.");
          return;
        }
        const normalized = { ...appearanceDefaults, ...loaded.appearance };
        const restoredDraft = initialPortableDraft.current;
        const restored =
          restoredDraft?.selectedId === selectedId && restoredDraft.appearance
            ? { ...normalized, ...restoredDraft.appearance }
            : normalized;
        setFigure({ ...loaded, appearance: normalized });
        setDraft(restored);
        setBaseline(normalized);
        if (!(restoredDraft?.selectedId === selectedId)) setName(`${loaded.name} · my version`);
        initialPortableDraft.current = undefined;
      })
      .catch(
        (reason) => active && setStatus(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
    };
  }, [source, selectedId]);
  const dirty = Boolean(draft && baseline && JSON.stringify(draft) !== JSON.stringify(baseline));
  useEffect(() => {
    if (!selectedId) return;
    portableDraftCallback.current?.({
      selectedId,
      appearance: draft,
      name,
      mode: "single",
      panels: [],
      columns: 2,
      multiName: "",
      intentionalFork,
      dirty,
    });
  }, [dirty, draft, intentionalFork, name, selectedId]);
  // The local app redraws on the server too (authoritative, and needed for projection recolouring).
  const [serverFigure, setServerFigure] = useState<SavedFigureResponse["figure"]>();
  useEffect(() => {
    setServerFigure(undefined);
    if (!dirty || !draft || source.mode !== "local") return;
    const timer = window.setTimeout(() => {
      source
        .previewSavedFigure(selectedId, draft)
        .then((response) => response && setServerFigure(response.figure))
        .catch((reason) => setStatus(reason instanceof Error ? reason.message : String(reason)));
    }, 450);
    return () => window.clearTimeout(timer);
  }, [dirty, draft, selectedId, source]);
  // Fixed sizes (journal, slide) are drawn at their true size and scaled down to fit the pane,
  // so text keeps the proportions it will have in the downloaded file.
  const previewRef = useRef<HTMLDivElement>(null);
  const [paneWidth, setPaneWidth] = useState(0);
  const loaded = Boolean(figure && draft);
  useEffect(() => {
    const node = previewRef.current;
    if (!node || typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => setPaneWidth(entry.contentRect.width));
    observer.observe(node);
    return () => observer.disconnect();
  }, [loaded]);
  const shown = useMemo(
    () => (figure && draft ? (serverFigure ?? applyAppearance(figure.figure, draft)) : undefined),
    [figure, draft, serverFigure],
  );
  if (!selectedId) return null;
  if (!figure || !draft || !baseline || !shown)
    return (
      <section className="studio-empty-state loading-state">
        <span className="spinner" aria-hidden="true" />
        <div>
          <p className="eyebrow">Figure Studio</p>
          <h1>Loading the figure…</h1>
          {status && <p role="alert">{status}</p>}
        </div>
      </section>
    );
  const update = <K extends keyof ResolvedAppearance>(key: K, value: ResolvedAppearance[K]) =>
    setDraft((prior) => (prior ? { ...prior, [key]: value } : prior));
  const updateMany = (values: Partial<ResolvedAppearance>) =>
    setDraft((prior) => (prior ? { ...prior, ...values } : prior));
  const colorOptions = (figure.provenance.color_options ?? []) as Array<{
    name: string;
    kind: string;
    missing: number;
    levels: number;
  }>;
  const sizeKey =
    SIZE_PRESETS.find((item) => item.width === draft.width && item.height === draft.height)?.key ??
    "";
  const styleKey =
    STYLE_PRESETS.find((item) =>
      Object.entries(item.values).every(
        ([key, value]) => draft[key as keyof ResolvedAppearance] === value,
      ),
    )?.key ?? "";
  const local = source.mode === "local";
  const scale = draft.width && paneWidth ? Math.min(1, (paneWidth - 8) / draft.width) : 1;
  async function save() {
    setBusy("save");
    setStatus("");
    try {
      const response = intentionalFork
        ? await source.saveFigureRevision(selectedId, name, draft!, project.revision, true)
        : await source.saveFigureRevision(selectedId, name, draft!, project.revision);
      if (response) {
        setBaseline(draft);
        await onChanged();
        if (response.analysis_id && onOpenFigure) onOpenFigure(response.analysis_id);
        else setStatus("Saved as your version. The original is unchanged.");
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function exportAs(format: string) {
    setStatus("");
    if (format === "json")
      return download("nlpsych-figure.plotly.json", JSON.stringify(shown, null, 2));
    if (format === "python")
      return download("reproduce_figure.py", figure!.reproduction_code, "text/x-python");
    if (format === "html") {
      const body = await source.savedFigureHtml(selectedId, draft);
      if (body) download("nlpsych-figure.html", body, "text/html");
      return;
    }
    setBusy(format);
    try {
      const engine = Plotly as unknown as {
        toImage: (figure: unknown, options: Record<string, unknown>) => Promise<string>;
      };
      const uri = await engine.toImage(
        { data: shown!.data, layout: shown!.layout },
        {
          format,
          width: draft!.width ?? 1200,
          height: draft!.height,
          scale: format === "png" ? 2 : 1,
        },
      );
      const anchor = document.createElement("a");
      anchor.href = uri;
      anchor.download = `nlpsych-figure.${format}`;
      anchor.click();
    } catch (reason) {
      setStatus(
        `${format.toUpperCase()} export is unavailable in this browser: ${reason instanceof Error ? reason.message : String(reason)}`,
      );
    } finally {
      setBusy("");
    }
  }
  const panels = panelCount(figure.figure);
  const seriesCount = Math.min(8, Math.max(1, figure.figure.data.length));
  const basePalette = PALETTES[draft.categorical_palette ?? "brand"] ?? PALETTES.brand;
  const seriesColours = Array.from(
    { length: seriesCount },
    (_, i) => draft.custom_colors[i] ?? basePalette[i % basePalette.length],
  );
  const sourceLine = `From ${humanize(String(figure.provenance.analysis_type ?? "figure")).toLowerCase()}`;
  return (
    <section className="saved-figure-editor figure-studio" aria-labelledby="saved-figure-title">
      <header className="model-result-header">
        <div>
          {onBack && (
            <button className="text-button" onClick={onBack}>
              ← All figures
            </button>
          )}
          <h1 id="saved-figure-title">{figure.name}</h1>
          <p className="model-lede">{sourceLine} · only the look changes here; the data never do</p>
        </div>
        <div className="model-header-actions">
          <details className="figure-download">
            <summary className="button">Download</summary>
            <div role="menu">
              {(
                [
                  ["png", "PNG · high resolution"],
                  ["svg", "SVG · vector"],
                  ["html", "Interactive HTML"],
                  ["json", "Plotly JSON"],
                  ["python", "Python script that redraws it"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  role="menuitem"
                  disabled={
                    Boolean(busy) || (key === "html" && !local) || (key === "python" && dirty)
                  }
                  title={
                    key === "python" && dirty
                      ? "Save your version first; the script redraws saved figures."
                      : key === "html" && !local
                        ? "Needs the local app."
                        : undefined
                  }
                  onClick={(event) => {
                    (event.currentTarget.closest("details") as HTMLDetailsElement).open = false;
                    void exportAs(key);
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
          </details>
          <button
            className="button primary"
            disabled={!local || busy === "save" || !dirty || !name.trim()}
            title={
              !local
                ? "Saving needs the local app."
                : !dirty
                  ? "Change something first."
                  : undefined
            }
            onClick={() => void save()}
          >
            {busy === "save" ? "Saving…" : "Save as my version"}
          </button>
        </div>
      </header>
      <div className="figure-editor-layout">
        <div className="figure-editor-preview" aria-label="Preview" ref={previewRef}>
          {draft.width ? (
            <div
              className="figure-paper"
              style={{
                width: draft.width * scale,
                height: draft.height * scale,
                overflow: "hidden",
              }}
            >
              <div
                style={{
                  width: draft.width,
                  height: draft.height,
                  transform: `scale(${scale})`,
                  transformOrigin: "top left",
                }}
              >
                <Plot
                  data={shown.data as never}
                  layout={{ ...shown.layout, autosize: false } as never}
                  config={{ displaylogo: false } as never}
                  style={{ width: draft.width, height: draft.height }}
                />
              </div>
            </div>
          ) : (
            <div className="figure-paper" style={{ width: "100%" }}>
              <Plot
                data={shown.data as never}
                layout={{ ...shown.layout, autosize: true } as never}
                config={{ responsive: true, displaylogo: false } as never}
                useResizeHandler
                style={{ width: "100%", height: draft.height }}
              />
            </div>
          )}
          <small className="muted">
            {SIZE_PRESETS.find((item) => item.key === sizeKey)?.label ?? "Custom size"}
            {draft.width && scale < 1 ? ` · shown at ${Math.round(scale * 100)}%` : ""} · changes
            show as you make them
          </small>
        </div>
        <form className="figure-controls-simple" onSubmit={(event) => event.preventDefault()}>
          <label>
            Title
            <input value={draft.title} onChange={(event) => update("title", event.target.value)} />
          </label>
          <div className="compact-fields">
            <label>
              X axis
              <input
                value={draft.x_label ?? ""}
                onChange={(event) => update("x_label", event.target.value)}
              />
            </label>
            <label>
              Y axis
              <input
                value={draft.y_label ?? ""}
                onChange={(event) => update("y_label", event.target.value)}
              />
            </label>
          </div>
          <fieldset className="figure-presets">
            <legend>Size</legend>
            {SIZE_PRESETS.map((item) => (
              <button
                type="button"
                key={item.key}
                className={`chip-toggle ${sizeKey === item.key ? "on" : ""}`}
                aria-pressed={sizeKey === item.key}
                onClick={() =>
                  updateMany({ width: item.width, height: item.height, font_size: item.font })
                }
              >
                {item.label}
              </button>
            ))}
          </fieldset>
          <fieldset className="figure-presets">
            <legend>Style</legend>
            {STYLE_PRESETS.map((item) => (
              <button
                type="button"
                key={item.key}
                className={`chip-toggle ${styleKey === item.key ? "on" : ""}`}
                aria-pressed={styleKey === item.key}
                onClick={() => updateMany(item.values as Partial<ResolvedAppearance>)}
              >
                {item.label}
              </button>
            ))}
          </fieldset>
          <fieldset className="figure-presets figure-colours">
            <legend>Colours for groups</legend>
            {PALETTE_LABELS.map(([key, label]) => (
              <button
                type="button"
                key={key}
                className={`palette-toggle ${!draft.custom_colors.length && draft.categorical_palette === key ? "on" : ""}`}
                aria-pressed={!draft.custom_colors.length && draft.categorical_palette === key}
                onClick={() =>
                  updateMany({
                    categorical_palette: key as ResolvedAppearance["categorical_palette"],
                    custom_colors: [],
                  })
                }
                title={label}
              >
                <span aria-hidden="true">
                  {PALETTES[key].slice(0, 4).map((color) => (
                    <i key={color} style={{ background: color }} />
                  ))}
                </span>
                {label}
              </button>
            ))}
            <div className="custom-colours">
              <span>Or pick each colour</span>
              {seriesColours.map((color, index) => (
                <input
                  key={index}
                  type="color"
                  aria-label={`Colour ${index + 1}`}
                  value={color}
                  onChange={(event) => {
                    const next = [...seriesColours];
                    next[index] = event.target.value;
                    update("custom_colors", next);
                  }}
                />
              ))}
              {draft.custom_colors.length > 0 && (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => update("custom_colors", [])}
                >
                  Back to palette
                </button>
              )}
            </div>
          </fieldset>
          {usesGradient(figure.figure) && (
            <label>
              Colours for a numeric scale
              <select
                value={draft.continuous_scale}
                onChange={(event) =>
                  update(
                    "continuous_scale",
                    event.target.value as ResolvedAppearance["continuous_scale"],
                  )
                }
              >
                {[
                  "Viridis",
                  "Cividis",
                  "Plasma",
                  "Magma",
                  "Inferno",
                  "Turbo",
                  "RdBu",
                  "RdYlBu",
                  "Spectral",
                  "Blues",
                  "Greys",
                ].map((scale) => (
                  <option key={scale}>{scale}</option>
                ))}
              </select>
            </label>
          )}
          <fieldset className="figure-notes">
            <legend>Notes on the figure</legend>
            {draft.notes.map((note, index) => {
              const change = (values: Partial<FigureNote>) =>
                update(
                  "notes",
                  draft.notes.map((item, i) => (i === index ? { ...item, ...values } : item)),
                );
              return (
                <div key={index} className="figure-note">
                  <textarea
                    aria-label={`Note ${index + 1} text`}
                    value={note.text}
                    onChange={(event) => change({ text: event.target.value })}
                  />
                  <div className="figure-note-fields">
                    <label>
                      Across {Math.round(note.x * 100)}%
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.01"
                        value={note.x}
                        onChange={(event) => change({ x: Number(event.target.value) })}
                      />
                    </label>
                    <label>
                      Up {Math.round(note.y * 100)}%
                      <input
                        type="range"
                        min="0"
                        max="1"
                        step="0.01"
                        value={note.y}
                        onChange={(event) => change({ y: Number(event.target.value) })}
                      />
                    </label>
                    <label>
                      Size
                      <input
                        type="number"
                        min="6"
                        max="40"
                        value={note.size}
                        onChange={(event) => change({ size: Number(event.target.value) })}
                      />
                    </label>
                    <label>
                      Colour
                      <input
                        type="color"
                        value={note.color}
                        onChange={(event) => change({ color: event.target.value })}
                      />
                    </label>
                    {panels > 1 && (
                      <label>
                        Panel
                        <select
                          value={note.panel}
                          onChange={(event) => change({ panel: Number(event.target.value) })}
                        >
                          {Array.from({ length: panels }, (_, i) => (
                            <option key={i} value={i + 1}>
                              {String.fromCharCode(65 + i)}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                    <button
                      type="button"
                      className="text-button"
                      onClick={() =>
                        update(
                          "notes",
                          draft.notes.filter((_, i) => i !== index),
                        )
                      }
                    >
                      Remove
                    </button>
                  </div>
                </div>
              );
            })}
            <button
              type="button"
              className="button small"
              onClick={() =>
                update("notes", [
                  ...draft.notes,
                  { text: "Note", x: 0.95, y: 0.95, size: 12, color: "#333333", panel: 1 },
                ])
              }
            >
              ＋ Add a note
            </button>
          </fieldset>
          {colorOptions.length > 0 && (
            <label>
              Colour points by
              <select
                value={draft.color_by ?? "none"}
                onChange={(event) => update("color_by", event.target.value)}
              >
                <option value="none">One colour</option>
                {colorOptions.map((option) => (
                  <option key={option.name} value={option.name}>
                    {option.name}
                    {option.missing ? ` · ${option.missing} missing` : ""}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="check">
            <input
              type="checkbox"
              checked={draft.show_grid}
              onChange={(event) => update("show_grid", event.target.checked)}
            />
            Gridlines
          </label>
          <details className="figure-more">
            <summary>More settings</summary>
            <label>
              Subtitle
              <input
                value={draft.subtitle}
                onChange={(event) => update("subtitle", event.target.value)}
                placeholder="Optional context, cohort, or method"
              />
            </label>
            <div className="compact-fields">
              <label>
                Legend
                <select
                  value={draft.legend_position}
                  onChange={(event) =>
                    update(
                      "legend_position",
                      event.target.value as ResolvedAppearance["legend_position"],
                    )
                  }
                >
                  <option value="top">Top</option>
                  <option value="right">Right</option>
                  <option value="bottom">Bottom</option>
                  <option value="none">Hidden</option>
                </select>
              </label>
              <label>
                Background style
                <select
                  value={draft.template}
                  onChange={(event) =>
                    update("template", event.target.value as ResolvedAppearance["template"])
                  }
                >
                  <option value="plotly_white">Light with grid</option>
                  <option value="simple_white">Plain</option>
                  <option value="plotly_dark">Dark</option>
                </select>
              </label>
              <label>
                Width (px)
                <input
                  type="number"
                  min="480"
                  max="3200"
                  value={draft.width ?? ""}
                  placeholder="Fit"
                  onChange={(event) =>
                    update("width", event.target.value ? Number(event.target.value) : null)
                  }
                />
              </label>
              <label>
                Height (px)
                <input
                  type="number"
                  min="300"
                  max="1800"
                  value={draft.height}
                  onChange={(event) => update("height", Number(event.target.value))}
                />
              </label>
              <label>
                Font
                <select
                  value={draft.font_family}
                  onChange={(event) =>
                    update(
                      "font_family",
                      event.target.value as SavedFigureAppearance["font_family"],
                    )
                  }
                >
                  <option>Arial</option>
                  <option>Helvetica</option>
                  <option>Times New Roman</option>
                  <option>Courier New</option>
                </select>
              </label>
              <label>
                Font size
                <input
                  type="number"
                  min="8"
                  max="28"
                  value={draft.font_size}
                  onChange={(event) => update("font_size", Number(event.target.value))}
                />
              </label>
              <label>
                Point size
                <input
                  type="number"
                  min="2"
                  max="40"
                  value={draft.marker_size}
                  onChange={(event) => update("marker_size", Number(event.target.value))}
                />
              </label>
              <label>
                Opacity
                <input
                  type="number"
                  min=".05"
                  max="1"
                  step=".05"
                  value={draft.marker_opacity}
                  onChange={(event) => update("marker_opacity", Number(event.target.value))}
                />
              </label>
              <label>
                Point shape
                <select
                  value={draft.marker_symbol}
                  onChange={(event) =>
                    update(
                      "marker_symbol",
                      event.target.value as ResolvedAppearance["marker_symbol"],
                    )
                  }
                >
                  <option value="circle">Circle</option>
                  <option value="square">Square</option>
                  <option value="diamond">Diamond</option>
                  <option value="cross">Cross</option>
                  <option value="triangle-up">Triangle</option>
                </select>
              </label>
            </div>
            <RangeControl
              label="X-axis range"
              value={draft.x_range}
              onChange={(value) => update("x_range", value)}
            />
            <RangeControl
              label="Y-axis range"
              value={draft.y_range}
              onChange={(value) => update("y_range", value)}
            />
            <div className="compact-fields">
              <label>
                X tick format
                <input
                  value={draft.x_tick_format}
                  onChange={(event) => update("x_tick_format", event.target.value)}
                />
              </label>
              <label>
                Y tick format
                <input
                  value={draft.y_tick_format}
                  onChange={(event) => update("y_tick_format", event.target.value)}
                />
              </label>
            </div>

            {colorOptions.length > 0 && (
              <label className="check">
                <input
                  type="checkbox"
                  checked={draft.show_labels}
                  onChange={(event) => update("show_labels", event.target.checked)}
                />
                Show point labels
              </label>
            )}
            <label className="check">
              <input
                type="checkbox"
                checked={draft.sanitize_hover}
                onChange={(event) => update("sanitize_hover", event.target.checked)}
              />
              Strip hover text and row IDs from saved and downloaded versions
            </label>
            <p className="small muted">{String(figure.provenance.privacy_warning)}</p>
            <label>
              Name of your version
              <input value={name} onChange={(event) => setName(event.target.value)} />
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={intentionalFork}
                onChange={(event) => setIntentionalFork(event.target.checked)}
              />
              Save even if an identical version exists
            </label>
          </details>
          <button
            type="button"
            className="text-button"
            disabled={!dirty}
            onClick={() => setDraft(baseline)}
          >
            Undo all changes
          </button>
          {status && (
            <p className="status" role="status">
              {status}
            </p>
          )}
        </form>
      </div>
    </section>
  );
}
