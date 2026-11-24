import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type {
  FigureSourceSpec,
  ProjectResponse,
  SavedFigureAppearance,
  SavedFigureResponse,
} from "../types/contracts";
import type { FigureEditorDraft } from "../workspace/types";

const Plot = createPlotlyComponent(Plotly);
type ResolvedAppearance = Required<SavedFigureAppearance>;
const appearanceDefaults: ResolvedAppearance = {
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
  portableDraft,
  onPortableDraft,
}: {
  source: DataSource;
  objectId: string;
  project: ProjectResponse;
  onChanged: () => Promise<void>;
  portableDraft?: FigureEditorDraft;
  onPortableDraft?: (draft: FigureEditorDraft) => void;
}) {
  const figureSources = useMemo(
    () =>
      project.objects.filter(
        (item) => item.kind === "figure" && !["stale", "archived"].includes(item.status),
      ),
    [project.objects],
  );
  const [selectedId, setSelectedId] = useState(
    objectId || portableDraft?.selectedId || figureSources[0]?.id || "",
  );
  const [figure, setFigure] = useState<SavedFigureResponse>();
  const [draft, setDraft] = useState<ResolvedAppearance>();
  const [baseline, setBaseline] = useState<ResolvedAppearance>();
  const [name, setName] = useState(portableDraft?.name ?? "Figure revision");
  const [busy, setBusy] = useState("");
  const [status, setStatus] = useState("");
  const [mode, setMode] = useState<"single" | "multipanel">(portableDraft?.mode ?? "single");
  const [panels, setPanels] = useState<FigureSourceSpec[]>(portableDraft?.panels ?? []);
  const [removed, setRemoved] = useState<FigureSourceSpec>();
  const [columns, setColumns] = useState(portableDraft?.columns ?? 2);
  const [multiName, setMultiName] = useState(portableDraft?.multiName ?? "Publication multipanel");
  const [multiPreview, setMultiPreview] = useState<SavedFigureResponse>();
  const [intentionalFork, setIntentionalFork] = useState(portableDraft?.intentionalFork ?? false);
  const initialPortableDraft = useRef(portableDraft);
  const portableDraftCallback = useRef(onPortableDraft);
  useEffect(() => {
    portableDraftCallback.current = onPortableDraft;
  }, [onPortableDraft]);
  useEffect(() => {
    if (objectId) setSelectedId(objectId);
  }, [objectId]);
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
        if (!active || !loaded) return;
        const normalized = { ...appearanceDefaults, ...loaded.appearance };
        const restoredDraft = initialPortableDraft.current;
        const restored =
          restoredDraft?.selectedId === selectedId && restoredDraft.appearance
            ? { ...normalized, ...restoredDraft.appearance }
            : normalized;
        setFigure({ ...loaded, appearance: normalized });
        setDraft(restored);
        setBaseline(normalized);
        if (!(restoredDraft?.selectedId === selectedId)) setName(`${loaded.name} · revised`);
        initialPortableDraft.current = undefined;
      })
      .catch(
        (reason) => active && setStatus(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
    };
  }, [source, selectedId]);
  useEffect(() => {
    if (!selectedId) return;
    portableDraftCallback.current?.({
      selectedId,
      appearance: draft,
      name,
      mode,
      panels,
      columns,
      multiName,
      intentionalFork,
    });
  }, [columns, draft, intentionalFork, mode, multiName, name, panels, selectedId]);
  const dirty = Boolean(draft && baseline && JSON.stringify(draft) !== JSON.stringify(baseline));
  useEffect(() => {
    if (mode !== "single" || !dirty || !draft || source.mode !== "local") return;
    const timer = window.setTimeout(() => {
      setBusy("preview");
      source
        .previewSavedFigure(selectedId, draft)
        .then((response) => {
          if (response) {
            setFigure(response);
            setStatus("Live Python preview · frozen scientific source, presentation changes only.");
          }
        })
        .catch((reason) => setStatus(reason instanceof Error ? reason.message : String(reason)))
        .finally(() => setBusy(""));
    }, 450);
    return () => window.clearTimeout(timer);
  }, [mode, dirty, draft, selectedId, source]);
  if (!selectedId)
    return (
      <section className="studio-empty-state" aria-labelledby="empty-figure-studio-title">
        <span className="studio-empty-icon" aria-hidden="true">
          ◇
        </span>
        <div>
          <p className="eyebrow">Figures / Global Figure Studio</p>
          <h1 id="empty-figure-studio-title">Figure Studio</h1>
          <p>
            There are no saved Plotly sources to edit yet. Save a plot from an analysis or create an
            eligible quick plot; its scientific source will then appear here automatically.
          </p>
        </div>
        <span className="chip">Source-linked editing</span>
      </section>
    );
  if (!figure || !draft || !baseline)
    return (
      <section className="studio-empty-state loading-state">
        <span className="spinner" aria-hidden="true" />
        <div>
          <p className="eyebrow">Figures / Global Figure Studio</p>
          <h1>Loading Figure Studio…</h1>
          {status && <p role="alert">{status}</p>}
        </div>
      </section>
    );
  const update = <K extends keyof ResolvedAppearance>(key: K, value: ResolvedAppearance[K]) =>
    setDraft((prior) => (prior ? { ...prior, [key]: value } : prior));
  const colorOptions = (figure.provenance.color_options ?? []) as Array<{
    name: string;
    kind: string;
    missing: number;
    levels: number;
  }>;
  const activeFigure = mode === "multipanel" && multiPreview ? multiPreview : figure;
  function addCurrent() {
    const panel = {
      analysis_id: figure!.analysis_id,
      figure_name: figure!.figure_name,
      label: figure!.name,
    };
    if (
      !panels.some(
        (item) => item.analysis_id === panel.analysis_id && item.figure_name === panel.figure_name,
      )
    )
      setPanels((current) => [...current, panel]);
    else
      setStatus(
        "That source is already included. Use Duplicate when repeated presentation is intentional.",
      );
    setMultiPreview(undefined);
  }
  function movePanel(index: number, direction: -1 | 1) {
    const target = index + direction;
    if (target < 0 || target >= panels.length) return;
    const next = [...panels];
    [next[index], next[target]] = [next[target], next[index]];
    setPanels(next);
    setMultiPreview(undefined);
  }
  function removePanel(index: number) {
    setRemoved(panels[index]);
    setPanels((current) => current.filter((_, position) => position !== index));
    setMultiPreview(undefined);
  }
  async function previewMulti() {
    setBusy("multipanel-preview");
    setStatus("");
    try {
      const response = await source.previewMultipanel(
        multiName,
        panels,
        columns,
        draft!,
        project.revision,
      );
      if (response) {
        setMultiPreview(response);
        setStatus(
          `Python composed ${panels.length} frozen source panels without rerunning an analysis.`,
        );
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function saveMulti() {
    setBusy("multipanel-save");
    setStatus("");
    try {
      const response = await source.composeMultipanel(
        multiName,
        panels,
        columns,
        draft!,
        project.revision,
      );
      if (response) {
        setStatus(
          `Saved immutable ${panels.length}-panel figure ${response.analysis_id?.slice(0, 12)}.`,
        );
        await onChanged();
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function previewNow() {
    setBusy("preview");
    setStatus("");
    try {
      const response = await source.previewSavedFigure(selectedId, draft!);
      if (response) {
        setFigure(response);
        setStatus("Python regenerated the presentation from unchanged scientific results.");
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function save() {
    setBusy("save");
    setStatus("");
    try {
      const response = intentionalFork
        ? await source.saveFigureRevision(selectedId, name, draft!, project.revision, true)
        : await source.saveFigureRevision(selectedId, name, draft!, project.revision);
      if (response) {
        setBaseline(draft);
        setStatus(
          `Saved immutable figure revision ${response.analysis_id?.slice(0, 12)}. The source analysis was not rerun.`,
        );
        await onChanged();
      }
    } catch (reason) {
      setStatus(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function html() {
    const body = await source.savedFigureHtml(selectedId, draft);
    if (body) download("nlpsych-figure.html", body, "text/html");
  }
  async function browserImage(format: "png" | "svg") {
    setBusy(format);
    setStatus("");
    try {
      const engine = Plotly as unknown as {
        toImage: (figure: unknown, options: Record<string, unknown>) => Promise<string>;
      };
      const uri = await engine.toImage(
        { data: activeFigure.figure.data, layout: activeFigure.figure.layout },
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
      setStatus(`Exported ${format.toUpperCase()} from the exact visible Plotly specification.`);
    } catch (reason) {
      setStatus(
        `Static ${format.toUpperCase()} export is unavailable in this browser: ${reason instanceof Error ? reason.message : String(reason)}`,
      );
    } finally {
      setBusy("");
    }
  }
  return (
    <section className="saved-figure-editor figure-studio" aria-labelledby="saved-figure-title">
      <div className="eyebrow">Figures / Global Figure Studio</div>
      <div className="title-row">
        <div>
          <h1 id="saved-figure-title">Figure Studio</h1>
          <p>
            Edit authentic Python Plotly results, preserve their source identity, and save explicit
            presentation revisions.
          </p>
        </div>
        <span className={`badge ${dirty ? "warning" : ""}`}>
          {dirty ? "Unsaved appearance" : "Saved source"}
        </span>
      </div>
      <div className="model-purpose figure-mode" role="group" aria-label="Figure Studio mode">
        <button className={mode === "single" ? "active" : ""} onClick={() => setMode("single")}>
          <strong>Single figure</strong>
          <span>Source-linked presentation revision</span>
        </button>
        <button
          className={mode === "multipanel" ? "active" : ""}
          onClick={() => {
            setMode("multipanel");
            if (!panels.length) addCurrent();
          }}
        >
          <strong>Multipanel</strong>
          <span>Combine compatible saved sources</span>
        </button>
      </div>
      <section className="card figure-source-bar">
        <label>
          Authentic figure source
          <select
            aria-label="Authentic figure source"
            value={selectedId}
            onChange={(event) => setSelectedId(event.target.value)}
          >
            {figureSources.map((item) => (
              <option key={item.id} value={item.id}>
                {item.name} · {item.description}
              </option>
            ))}
          </select>
        </label>
        <div>
          <h2>{figure.name}</h2>
          <span>
            {String(figure.provenance.analysis_type ?? "saved figure").replaceAll("_", " ")} ·{" "}
            {String(figure.provenance.effective_n ?? "—")} plotted rows · source{" "}
            {figure.analysis_id.slice(0, 12)}
          </span>
          {mode === "multipanel" && (
            <button className="button small" onClick={addCurrent}>
              Add current source
            </button>
          )}
        </div>
      </section>
      {mode === "multipanel" && (
        <section className="card multipanel-composer">
          <div className="section-heading">
            <div>
              <p className="overline">Frozen source panels</p>
              <h2>Composition order & grid</h2>
            </div>
            <span className="chip">{panels.length} / 12 panels</span>
          </div>
          <div className="compact-fields">
            <label>
              Figure name
              <input value={multiName} onChange={(event) => setMultiName(event.target.value)} />
            </label>
            <label>
              Columns
              <select
                value={columns}
                onChange={(event) => {
                  setColumns(Number(event.target.value));
                  setMultiPreview(undefined);
                }}
              >
                <option value="1">1</option>
                <option value="2">2</option>
                <option value="3">3</option>
                <option value="4">4</option>
              </select>
            </label>
            <label>
              Horizontal gutter
              <input
                type="number"
                min=".02"
                max=".3"
                step=".01"
                value={draft.horizontal_spacing}
                onChange={(event) => update("horizontal_spacing", Number(event.target.value))}
              />
            </label>
            <label>
              Vertical gutter
              <input
                type="number"
                min=".02"
                max=".3"
                step=".01"
                value={draft.vertical_spacing}
                onChange={(event) => update("vertical_spacing", Number(event.target.value))}
              />
            </label>
          </div>
          <div className="multipanel-list">
            {panels.map((panel, index) => (
              <div key={`${panel.analysis_id}:${panel.figure_name}:${index}`}>
                <span className="panel-letter">{String.fromCharCode(65 + index)}</span>
                <label>
                  Panel label
                  <input
                    aria-label={`Panel ${index + 1} label`}
                    value={panel.label}
                    onChange={(event) => {
                      setPanels((current) =>
                        current.map((item, position) =>
                          position === index ? { ...item, label: event.target.value } : item,
                        ),
                      );
                      setMultiPreview(undefined);
                    }}
                  />
                </label>
                <code>
                  {panel.analysis_id.slice(0, 8)} · {panel.figure_name}
                </code>
                <div className="button-row">
                  <button
                    className="button small"
                    disabled={!index}
                    onClick={() => movePanel(index, -1)}
                  >
                    ↑
                  </button>
                  <button
                    className="button small"
                    disabled={index === panels.length - 1}
                    onClick={() => movePanel(index, 1)}
                  >
                    ↓
                  </button>
                  <button
                    className="button small"
                    disabled={panels.length >= 12}
                    onClick={() => {
                      setPanels((current) => [
                        ...current.slice(0, index + 1),
                        { ...panel, label: `${panel.label} copy` },
                        ...current.slice(index + 1),
                      ]);
                      setMultiPreview(undefined);
                    }}
                  >
                    Duplicate
                  </button>
                  <button className="button small" onClick={() => removePanel(index)}>
                    Remove
                  </button>
                </div>
              </div>
            ))}
          </div>
          {removed && (
            <button
              className="button small"
              disabled={panels.length >= 12}
              onClick={() => {
                setPanels((current) => [...current, removed]);
                setRemoved(undefined);
                setMultiPreview(undefined);
              }}
            >
              Restore removed panel · {removed.label}
            </button>
          )}
          <div className="inline-note">
            Only compatible 2D Plotly xy traces are combined. Nested panels, 3D scenes, secondary
            axes and source annotations fail with an explicit reason; no raster is mislabeled as
            editable.
          </div>
          <div className="button-row">
            <button
              className="button"
              disabled={Boolean(busy) || !panels.length}
              onClick={() => void previewMulti()}
            >
              Preview multipanel with Python
            </button>
            <button
              className="button primary"
              disabled={Boolean(busy) || !multiPreview || !multiName.trim()}
              onClick={() => void saveMulti()}
            >
              Save named multipanel
            </button>
          </div>
        </section>
      )}
      <div className="editor-grid figure-studio-grid">
        <div className="card figure-canvas">
          <Plot
            data={activeFigure.figure.data as never}
            layout={
              {
                ...activeFigure.figure.layout,
                autosize: !activeFigure.figure.layout.width,
              } as never
            }
            config={{ responsive: !activeFigure.figure.layout.width, displaylogo: false } as never}
            useResizeHandler={!activeFigure.figure.layout.width}
            className="plotly-map studio-preview"
          />
        </div>
        <form
          className="card editor-controls figure-controls"
          onSubmit={(event) => event.preventDefault()}
        >
          <div className="control-heading">
            <div>
              <p className="overline">Presentation specification</p>
              <h2>Publication controls</h2>
            </div>
            {busy === "preview" && <span className="chip">Updating…</span>}
          </div>
          <label>
            Figure title
            <input value={draft.title} onChange={(event) => update("title", event.target.value)} />
          </label>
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
              X-axis title / units
              <input
                value={draft.x_label ?? ""}
                onChange={(event) => update("x_label", event.target.value)}
              />
            </label>
            <label>
              Y-axis title / units
              <input
                value={draft.y_label ?? ""}
                onChange={(event) => update("y_label", event.target.value)}
              />
            </label>
          </div>
          {colorOptions.length > 0 && (
            <label>
              Color aligned observations by
              <select
                value={draft.color_by ?? "none"}
                onChange={(event) => update("color_by", event.target.value)}
              >
                <option value="none">One presentation color</option>
                {colorOptions.map((option) => (
                  <option key={option.name} value={option.name}>
                    {option.name} · {option.kind}
                    {option.missing ? ` · ${option.missing} missing` : ""}
                    {option.kind === "categorical" ? ` · ${option.levels} levels` : ""}
                  </option>
                ))}
              </select>
              <small>
                Coordinates and row joins remain frozen. Categories above 24 levels are rejected;
                numeric variables use a continuous scale.
              </small>
            </label>
          )}
          <div className="compact-fields">
            <label>
              Chart style
              <select
                value={draft.template}
                onChange={(event) =>
                  update("template", event.target.value as ResolvedAppearance["template"])
                }
              >
                <option value="plotly_white">Publication light</option>
                <option value="plotly_dark">Publication dark</option>
                <option value="simple_white">Minimal light</option>
              </select>
            </label>
            <label>
              Legend position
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
              Width
              <input
                type="number"
                min="480"
                max="3200"
                value={draft.width ?? ""}
                placeholder="Responsive"
                onChange={(event) =>
                  update("width", event.target.value ? Number(event.target.value) : null)
                }
              />
            </label>
            <label>
              Height
              <input
                type="number"
                min="300"
                max="1800"
                value={draft.height}
                onChange={(event) => update("height", Number(event.target.value))}
              />
            </label>
          </div>
          <details>
            <summary>Traces, type & color</summary>
            <div className="compact-fields">
              <label>
                Marker size
                <input
                  type="number"
                  min="2"
                  max="40"
                  value={draft.marker_size}
                  onChange={(event) => update("marker_size", Number(event.target.value))}
                />
              </label>
              <label>
                Marker opacity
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
                Marker shape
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
              <label>
                Line width
                <input
                  type="number"
                  min="0"
                  max="12"
                  step=".5"
                  value={draft.line_width}
                  onChange={(event) => update("line_width", Number(event.target.value))}
                />
              </label>
              <label>
                Categorical palette
                <select
                  value={draft.categorical_palette}
                  onChange={(event) =>
                    update(
                      "categorical_palette",
                      event.target.value as ResolvedAppearance["categorical_palette"],
                    )
                  }
                >
                  <option value="brand">NLPsych brand</option>
                  <option value="safe">Color-safe</option>
                  <option value="plotly">Plotly</option>
                  <option value="pastel">Pastel</option>
                </select>
              </label>
              <label>
                Continuous scale
                <select
                  value={draft.continuous_scale}
                  onChange={(event) =>
                    update(
                      "continuous_scale",
                      event.target.value as ResolvedAppearance["continuous_scale"],
                    )
                  }
                >
                  <option>Viridis</option>
                  <option>Cividis</option>
                  <option>Plasma</option>
                  <option>RdBu</option>
                  <option>Blues</option>
                </select>
              </label>
            </div>
            <label className="check">
              <input
                type="checkbox"
                checked={draft.show_labels}
                disabled={!colorOptions.length}
                onChange={(event) => update("show_labels", event.target.checked)}
              />
              Show aligned observation labels
            </label>
          </details>
          <details>
            <summary>Axes, ranges & grid</summary>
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
            <label className="check">
              <input
                type="checkbox"
                checked={draft.show_grid}
                onChange={(event) => update("show_grid", event.target.checked)}
              />
              Show grid
            </label>
          </details>
          <details>
            <summary>Typography, spacing & annotation</summary>
            <div className="compact-fields">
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
                Top margin
                <input
                  type="number"
                  value={draft.margin_top}
                  onChange={(event) => update("margin_top", Number(event.target.value))}
                />
              </label>
              <label>
                Bottom margin
                <input
                  type="number"
                  value={draft.margin_bottom}
                  onChange={(event) => update("margin_bottom", Number(event.target.value))}
                />
              </label>
            </div>
            <label>
              Figure annotation
              <textarea
                value={draft.annotation_text}
                onChange={(event) => update("annotation_text", event.target.value)}
              />
            </label>
          </details>
          <details>
            <summary>Export privacy</summary>
            <label className="check">
              <input
                type="checkbox"
                checked={draft.sanitize_hover}
                onChange={(event) => update("sanitize_hover", event.target.checked)}
              />
              Remove hover text and row identifiers from this saved/exported presentation
            </label>
            <p className="small muted">
              Interactive figures may otherwise expose row IDs, narratives, predictions, labels, or
              source values. No export is automatically deidentified.
            </p>
          </details>
          <div className="button-row">
            <button
              type="button"
              className="button"
              disabled={Boolean(busy) || !dirty || mode === "multipanel"}
              onClick={() => void previewNow()}
            >
              Preview with Python
            </button>
            <button
              type="button"
              className="button"
              disabled={!dirty}
              onClick={() => {
                setDraft(baseline);
                setMultiPreview(undefined);
              }}
            >
              Reset appearance
            </button>
          </div>
          {mode === "single" && (
            <>
              <hr />
              <label>
                New immutable revision name
                <input value={name} onChange={(event) => setName(event.target.value)} />
              </label>
              <label className="check">
                <input
                  type="checkbox"
                  checked={intentionalFork}
                  onChange={(event) => setIntentionalFork(event.target.checked)}
                />
                Intentional fork if an identical source/spec revision already exists
              </label>
              <button
                type="button"
                className="button primary"
                disabled={
                  busy === "save" || busy.startsWith("multipanel") || !name.trim() || !dirty
                }
                onClick={() => void save()}
              >
                {busy === "save" ? "Saving…" : "Save as new revision"}
              </button>
            </>
          )}
        </form>
      </div>
      <div className="card export-card">
        <div>
          <p className="overline">Reproducible output</p>
          <h2>Export exact visible specification</h2>
          <p>
            JSON, self-contained HTML, and Python reconstruction remain source-linked. Browser
            PNG/SVG uses the current Plotly renderer.
          </p>
        </div>
        <div className="button-row">
          <button
            className="button"
            onClick={() =>
              download("nlpsych-figure.plotly.json", JSON.stringify(activeFigure.figure, null, 2))
            }
          >
            Plotly JSON
          </button>
          <button
            className="button"
            disabled={mode === "multipanel" && Boolean(multiPreview)}
            onClick={() => void html()}
          >
            Interactive HTML
          </button>
          <button
            className="button"
            disabled={dirty || (mode === "multipanel" && Boolean(multiPreview))}
            title={
              dirty ? "Save this revision before downloading a pinned reconstruction." : undefined
            }
            onClick={() =>
              download("reproduce_figure.py", activeFigure.reproduction_code, "text/x-python")
            }
          >
            Python recipe
          </button>
          <button
            className="button"
            disabled={Boolean(busy)}
            onClick={() => void browserImage("svg")}
          >
            SVG
          </button>
          <button
            className="button"
            disabled={Boolean(busy)}
            onClick={() => void browserImage("png")}
          >
            PNG
          </button>
          <button
            className="button"
            disabled
            title="PDF export requires an installed Plotly static renderer such as Kaleido; none is bundled."
          >
            PDF unavailable
          </button>
        </div>
      </div>
      <div className="inline-note warning">
        <strong>Privacy disclosure</strong> · {String(figure.provenance.privacy_warning)}
      </div>
      {status && (
        <p className="status" role="status">
          {status}
        </p>
      )}
    </section>
  );
}
