// Figure Studio: a gallery of every figure the project holds (the ones people made first, then each
// current result's key charts, read live rather than copied), and a multipanel builder where you
// pick a layout and click figures into panels. Single figures open in SavedFigureEditor.
import { useEffect, useMemo, useRef, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { DataSource } from "../services/dataSource";
import type { FigureGalleryEntry, ProjectResponse, SavedFigureResponse } from "../types/contracts";
import { SIZE_PRESETS, panelProblem } from "./figureAppearance";
import { appearanceDefaults } from "./SavedFigureEditor";

const Plot = createPlotlyComponent(Plotly);

// Figures are loaded once per session and shared by thumbnails, tray and panels.
const figureCache = new Map<string, Promise<SavedFigureResponse | null>>();
export function loadFigure(source: DataSource, id: string) {
  const key = `${source.mode}:${id}`;
  if (!figureCache.has(key))
    figureCache.set(
      key,
      source.loadSavedFigure(id).catch(() => {
        figureCache.delete(key);
        return null;
      }),
    );
  return figureCache.get(key)!;
}
export function forgetFigures() {
  figureCache.clear();
}

/** Strip titles, legends and tick labels (on every panel's axes) for a small preview. */
function thumbnailLayout(layout: Record<string, unknown>, height: number) {
  const out: Record<string, unknown> = {
    ...layout,
    title: undefined,
    showlegend: false,
    width: undefined,
    height,
    autosize: true,
    margin: { l: 8, r: 8, t: 8, b: 8 },
    annotations: [],
  };
  for (const key of Object.keys(layout))
    if (/^[xy]axis\d*$/.test(key))
      out[key] = { ...(layout[key] as object), title: undefined, showticklabels: false };
  return out;
}

/** A small static rendering, drawn only once it scrolls into view. */
function Thumbnail({
  source,
  id,
  height = 150,
  onLoaded,
}: {
  source: DataSource;
  id: string;
  height?: number;
  onLoaded?: (figure: SavedFigureResponse | null) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  const [figure, setFigure] = useState<SavedFigureResponse | null>();
  useEffect(() => {
    const node = box.current;
    if (!node || visible) return;
    if (typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => entries.some((entry) => entry.isIntersecting) && setVisible(true),
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [visible]);
  useEffect(() => {
    if (!visible) return;
    let active = true;
    void loadFigure(source, id).then((loaded) => {
      if (!active) return;
      setFigure(loaded);
      onLoaded?.(loaded);
    });
    return () => {
      active = false;
    };
  }, [visible, source, id]);
  return (
    <div className="figure-thumb" ref={box} style={{ height }}>
      {figure ? (
        <Plot
          data={figure.figure.data as never}
          layout={thumbnailLayout(figure.figure.layout, height) as never}
          config={{ staticPlot: true, responsive: true, displayModeBar: false } as never}
          useResizeHandler
          style={{ width: "100%", height }}
        />
      ) : figure === null ? (
        <span className="muted small">Preview unavailable</span>
      ) : (
        <span className="figure-thumb-loading" aria-hidden="true" />
      )}
    </div>
  );
}

function Gallery({
  entries,
  source,
  onOpenFigure,
  onNewMultipanel,
}: {
  entries: FigureGalleryEntry[];
  source: DataSource;
  onOpenFigure: (id: string) => void;
  onNewMultipanel: () => void;
}) {
  const [area, setArea] = useState("All");
  const [query, setQuery] = useState("");
  const areas = [
    "All",
    "Yours",
    ...new Set(entries.filter((e) => e.group === "results").map((e) => e.area)),
  ];
  const shown = entries.filter(
    (entry) =>
      (area === "All" || entry.area === area) &&
      `${entry.name} ${entry.source_name}`.toLowerCase().includes(query.toLowerCase()),
  );
  const yours = shown.filter((entry) => entry.group === "yours");
  const results = shown.filter((entry) => entry.group === "results");
  const card = (entry: FigureGalleryEntry) => (
    <button
      key={entry.object_id}
      className="figure-card"
      onClick={() => onOpenFigure(entry.object_id)}
    >
      <Thumbnail source={source} id={entry.object_id} />
      <span className="figure-card-text">
        <strong>{entry.name}</strong>
        <small>
          {entry.group === "yours" ? entry.source_name : `${entry.area} · ${entry.source_name}`}
        </small>
      </span>
    </button>
  );
  return (
    <section className="figure-studio" aria-labelledby="figure-studio-title">
      <header className="model-result-header">
        <div>
          <p className="eyebrow">Figure Studio</p>
          <h1 id="figure-studio-title">Every figure in this project</h1>
          <p className="model-lede">
            Pick one to restyle it for a paper or slides, or combine several into panels. Originals
            never change.
          </p>
        </div>
        <div className="model-header-actions">
          <button className="button primary" onClick={onNewMultipanel} disabled={!entries.length}>
            ＋ New multipanel figure
          </button>
        </div>
      </header>
      <div className="figure-gallery-tools">
        <label>
          <span className="sr-only">Search figures</span>
          <input
            value={query}
            placeholder="Search figures…"
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        <div className="chip-toggle-row" role="group" aria-label="Show figures from">
          {areas.map((name) => (
            <button
              key={name}
              className={`chip-toggle ${area === name ? "on" : ""}`}
              aria-pressed={area === name}
              onClick={() => setArea(name)}
            >
              {name}{" "}
              <small>
                {name === "All"
                  ? entries.length
                  : entries.filter((entry) => entry.area === name).length}
              </small>
            </button>
          ))}
        </div>
      </div>
      {!entries.length && (
        <div className="empty-state">
          <h2>No figures yet</h2>
          <p>Results you run (a model, a scale, topics) add their key charts here automatically.</p>
        </div>
      )}
      {yours.length > 0 && (
        <section className="figure-gallery-group">
          <h2>Your figures</h2>
          <div className="figure-grid">{yours.map(card)}</div>
        </section>
      )}
      {results.length > 0 && (
        <section className="figure-gallery-group">
          <h2>From your results</h2>
          <p className="muted small">
            Each result's key charts, read live from the result: nothing is copied until you save a
            version. Other charts open here from the “Open in Figure Studio” link on their page.
          </p>
          <div className="figure-grid">{results.map(card)}</div>
        </section>
      )}
    </section>
  );
}

const LAYOUTS = [
  { key: "1x2", label: "1 × 2", columns: 2, slots: 2 },
  { key: "2x1", label: "2 × 1", columns: 1, slots: 2 },
  { key: "2x2", label: "2 × 2", columns: 2, slots: 4 },
  { key: "1x3", label: "1 × 3", columns: 3, slots: 3 },
  { key: "2x3", label: "2 × 3", columns: 3, slots: 6 },
] as const;

interface Slot {
  entry: FigureGalleryEntry;
  label: string;
}

function MultipanelBuilder({
  entries,
  source,
  project,
  onChanged,
  onOpenFigure,
  onBack,
}: {
  entries: FigureGalleryEntry[];
  source: DataSource;
  project: ProjectResponse;
  onChanged: () => Promise<void>;
  onOpenFigure: (id: string) => void;
  onBack: () => void;
}) {
  const [layoutKey, setLayoutKey] = useState<(typeof LAYOUTS)[number]["key"]>("1x2");
  const layout = LAYOUTS.find((item) => item.key === layoutKey)!;
  const [slots, setSlots] = useState<Array<Slot | null>>([null, null]);
  const [letters, setLetters] = useState(true);
  const [title, setTitle] = useState("");
  const [name, setName] = useState("Multipanel figure");
  const [sizeKey, setSizeKey] = useState<string>("double");
  const [figures, setFigures] = useState<Record<string, SavedFigureResponse | null>>({});
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const tray = entries.filter((entry) => entry.analysis_type !== "multipanel");
  useEffect(() => {
    setSlots((current) =>
      Array.from({ length: layout.slots }, (_, index) => current[index] ?? null),
    );
  }, [layout.slots]);
  const placedIds = new Set(slots.filter(Boolean).map((slot) => slot!.entry.object_id));
  const remember = (id: string) => (figure: SavedFigureResponse | null) =>
    setFigures((current) => (id in current ? current : { ...current, [id]: figure }));
  const problems = useMemo(
    () =>
      Object.fromEntries(
        slots
          .filter(Boolean)
          .map((slot) => [
            slot!.entry.object_id,
            panelProblem(figures[slot!.entry.object_id]?.figure, slot!.entry.analysis_type),
          ]),
      ),
    [slots, figures],
  );
  const place = (entry: FigureGalleryEntry) => {
    const index = slots.indexOf(null);
    if (index < 0 || placedIds.has(entry.object_id)) return;
    const next = [...slots];
    next[index] = { entry, label: entry.name };
    setSlots(next);
  };
  const move = (index: number, to: number) => {
    if (to < 0 || to >= slots.length) return;
    const next = [...slots];
    [next[index], next[to]] = [next[to], next[index]];
    setSlots(next);
  };
  const placed = slots.filter(Boolean) as Slot[];
  const blocked = placed.some((slot) => problems[slot.entry.object_id]);
  const size = SIZE_PRESETS.find((item) => item.key === sizeKey) ?? SIZE_PRESETS[2];
  async function save() {
    setBusy(true);
    setMessage("");
    try {
      const panels = await Promise.all(
        placed.map(async (slot) => {
          const figure =
            figures[slot.entry.object_id] ?? (await loadFigure(source, slot.entry.object_id));
          return {
            analysis_id: figure!.analysis_id,
            figure_name: figure!.figure_name,
            label: slot.label,
          };
        }),
      );
      const response = await source.composeMultipanel(
        name.trim(),
        panels,
        layout.columns,
        {
          ...appearanceDefaults,
          template: "simple_white",
          show_legend: false,
          title,
          show_panel_letters: letters,
          width: size.width,
          height: size.height,
          font_size: size.font,
        },
        project.revision,
      );
      await onChanged();
      if (response?.analysis_id) onOpenFigure(response.analysis_id);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }
  const local = source.mode === "local";
  return (
    <section className="figure-studio" aria-labelledby="multipanel-title">
      <header className="model-result-header">
        <div>
          <button className="text-button" onClick={onBack}>
            ← All figures
          </button>
          <h1 id="multipanel-title">New multipanel figure</h1>
          <p className="model-lede">
            Pick a layout, then click figures to place them. Each panel keeps its own data; only the
            arrangement is new.
          </p>
        </div>
        <div className="model-header-actions">
          <label className="figure-name-field">
            Name
            <input value={name} onChange={(event) => setName(event.target.value)} />
          </label>
          <button
            className="button primary"
            disabled={!local || busy || !placed.length || blocked || !name.trim()}
            title={local ? undefined : "Saving needs the local app."}
            onClick={() => void save()}
          >
            {busy ? "Saving…" : "Save"}
          </button>
        </div>
      </header>
      {message && (
        <div className="inline-note error" role="alert">
          {message}
        </div>
      )}
      <div className="multipanel-layout">
        <aside className="multipanel-tray" aria-label="Figures to place">
          <p className="overline">Figures · click to place</p>
          {tray.map((entry) => {
            const used = placedIds.has(entry.object_id);
            return (
              <button
                key={entry.object_id}
                className={`multipanel-tray-item ${used ? "used" : ""}`}
                disabled={used || !slots.includes(null)}
                onClick={() => place(entry)}
              >
                <Thumbnail
                  source={source}
                  id={entry.object_id}
                  height={56}
                  onLoaded={remember(entry.object_id)}
                />
                <span>
                  <strong>{entry.name}</strong>
                  <small>
                    {used ? "Placed" : entry.group === "yours" ? entry.source_name : entry.area}
                  </small>
                </span>
              </button>
            );
          })}
        </aside>
        <section className="multipanel-canvas-wrap" aria-label="Composition">
          <div className="multipanel-toolbar">
            <div className="segmented" role="radiogroup" aria-label="Layout">
              {LAYOUTS.map((item) => (
                <button
                  key={item.key}
                  role="radio"
                  aria-checked={layoutKey === item.key}
                  className={layoutKey === item.key ? "active" : ""}
                  onClick={() => setLayoutKey(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>
            <label className="check">
              <input
                type="checkbox"
                checked={letters}
                onChange={(event) => setLetters(event.target.checked)}
              />
              Panel letters
            </label>
            <label>
              Size
              <select value={sizeKey} onChange={(event) => setSizeKey(event.target.value)}>
                {SIZE_PRESETS.map((item) => (
                  <option key={item.key} value={item.key}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <div className="multipanel-canvas">
            <input
              className="multipanel-title"
              aria-label="Figure title"
              placeholder="Figure title (optional)"
              value={title}
              onChange={(event) => setTitle(event.target.value)}
            />
            <div
              className="multipanel-grid"
              style={{ gridTemplateColumns: `repeat(${layout.columns}, minmax(0, 1fr))` }}
            >
              {slots.map((slot, index) => {
                const letter = String.fromCharCode(65 + index);
                const problem = slot ? problems[slot.entry.object_id] : "";
                return (
                  <div key={index} className={`multipanel-slot ${slot ? "filled" : ""}`}>
                    {slot ? (
                      <>
                        <div className="multipanel-slot-head">
                          {letters && <strong>{letter}</strong>}
                          <input
                            aria-label={`Panel ${letter} label`}
                            value={slot.label}
                            onChange={(event) => {
                              const next = [...slots];
                              next[index] = { ...slot, label: event.target.value };
                              setSlots(next);
                            }}
                          />
                          <span className="multipanel-slot-actions">
                            <button
                              aria-label={`Move panel ${letter} earlier`}
                              onClick={() => move(index, index - 1)}
                            >
                              ←
                            </button>
                            <button
                              aria-label={`Move panel ${letter} later`}
                              onClick={() => move(index, index + 1)}
                            >
                              →
                            </button>
                            <button
                              aria-label={`Remove panel ${letter}`}
                              onClick={() => {
                                const next = [...slots];
                                next[index] = null;
                                setSlots(next);
                              }}
                            >
                              ✕
                            </button>
                          </span>
                        </div>
                        {problem ? (
                          <p className="inline-note warning">{problem}</p>
                        ) : (
                          <Thumbnail
                            source={source}
                            id={slot.entry.object_id}
                            height={layout.columns >= 3 ? 210 : 260}
                            onLoaded={remember(slot.entry.object_id)}
                          />
                        )}
                      </>
                    ) : (
                      <span className="muted small">
                        Panel {letter} · click a figure on the left
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
          <p className="muted small">
            {placed.length
              ? `${placed.length} of ${slots.length} panels placed. Saving combines them into one figure (${size.label.toLowerCase()}) that you can restyle and download like any other.`
              : "Click a figure on the left to fill the first empty panel."}
            {!local && " Saving needs the local app."}
          </p>
        </section>
      </div>
    </section>
  );
}

export function FigureStudio({
  source,
  project,
  onChanged,
  onOpenFigure,
}: {
  source: DataSource;
  project: ProjectResponse;
  onChanged: () => Promise<void>;
  onOpenFigure: (id: string) => void;
}) {
  const [entries, setEntries] = useState<FigureGalleryEntry[]>();
  const [error, setError] = useState("");
  const [mode, setMode] = useState<"gallery" | "multipanel">("gallery");
  useEffect(() => {
    let active = true;
    // Results change between visits; their charts are read fresh.
    forgetFigures();
    source
      .loadFigureGallery()
      .then((response) => active && setEntries(response?.entries ?? []))
      .catch(
        (reason) => active && setError(reason instanceof Error ? reason.message : String(reason)),
      );
    return () => {
      active = false;
    };
  }, [source, project.revision]);
  if (error) return <div className="inline-note error">{error}</div>;
  if (!entries)
    return (
      <section className="studio-empty-state loading-state">
        <span className="spinner" aria-hidden="true" />
        <h1>Loading figures…</h1>
      </section>
    );
  return mode === "gallery" ? (
    <Gallery
      entries={entries}
      source={source}
      onOpenFigure={onOpenFigure}
      onNewMultipanel={() => setMode("multipanel")}
    />
  ) : (
    <MultipanelBuilder
      entries={entries}
      source={source}
      project={project}
      onChanged={onChanged}
      onOpenFigure={onOpenFigure}
      onBack={() => setMode("gallery")}
    />
  );
}
