// Presentation-only restyling in the browser, mirroring nlpsych.figures.apply_appearance for the
// settings people change most (titles, size, fonts, grid, legend, palette, markers). It gives
// instant feedback everywhere, including the read-only demo; the local app still asks the server
// for the authoritative preview, which also handles projection recolouring.
import type { SavedFigureAppearance, SavedFigureResponse } from "../types/contracts";

type Figure = SavedFigureResponse["figure"];
type Trace = Record<string, unknown> & { type?: string; marker?: Record<string, unknown> };

export const PALETTES: Record<string, string[]> = {
  brand: ["#7157d9", "#4f7ee8", "#38a89d", "#82b64b", "#d89b3d", "#ca5f7d", "#65758b"],
  plotly: ["#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3", "#ff6692"],
  safe: ["#88ccee", "#cc6677", "#ddcc77", "#117733", "#332288", "#aa4499", "#44aa99"],
  pastel: ["#a8dadc", "#bdb2ff", "#ffd6a5", "#ffadad", "#caffbf", "#9bf6ff", "#ffc6ff"],
};

/** Journal and slide sizes, in Plotly pixels; PNG export doubles them (≈300 dpi for print). */
export const SIZE_PRESETS = [
  { key: "fit", label: "Fit the window", width: null, height: 520, font: 14 },
  { key: "single", label: "Journal, 1 column", width: 510, height: 420, font: 11 },
  { key: "double", label: "Journal, 2 columns", width: 1060, height: 560, font: 12 },
  { key: "slide", label: "Slide 16:9", width: 1280, height: 720, font: 18 },
] as const;

export const STYLE_PRESETS = [
  {
    key: "publication",
    label: "Publication",
    values: {
      template: "simple_white",
      show_grid: false,
      categorical_palette: "safe",
      font_family: "Arial",
    },
  },
  {
    key: "presentation",
    label: "Presentation",
    values: {
      template: "plotly_white",
      show_grid: true,
      categorical_palette: "brand",
      font_family: "Arial",
    },
  },
  {
    key: "minimal",
    label: "Minimal",
    values: {
      template: "simple_white",
      show_grid: false,
      categorical_palette: "plotly",
      font_family: "Helvetica",
    },
  },
] as const;

const LEGENDS: Record<string, Record<string, unknown>> = {
  top: { orientation: "h", x: 0, y: 1.02, xanchor: "left", yanchor: "bottom" },
  bottom: { orientation: "h", x: 0, y: -0.18, xanchor: "left", yanchor: "top" },
  right: { orientation: "v", x: 1.02, y: 1, xanchor: "left", yanchor: "top" },
};

export function applyAppearance(figure: Figure, appearance: SavedFigureAppearance): Figure {
  const layout = structuredClone(figure.layout) as Record<string, unknown>;
  const data = structuredClone(figure.data) as Trace[];
  const title = appearance.title ?? "";
  const subtitle = appearance.subtitle ?? "";
  const position = appearance.legend_position ?? "top";
  const axis = (key: "xaxis" | "yaxis", label: string | null | undefined, range: unknown) => {
    const current = (layout[key] as Record<string, unknown>) ?? {};
    layout[key] = {
      ...current,
      ...(label !== null && label !== undefined ? { title: { text: label || null } } : {}),
      range: range ?? undefined,
      autorange: range ? false : true,
      showgrid: appearance.show_grid ?? true,
    };
  };
  Object.assign(layout, {
    title: {
      text: title + (subtitle ? `<br><sup>${subtitle}</sup>` : "") || null,
      x: 0.02,
      xanchor: "left",
    },
    showlegend: (appearance.show_legend ?? true) && position !== "none",
    legend: {
      ...(LEGENDS[position] ?? LEGENDS.top),
      title: { text: appearance.legend_title || null },
    },
    width: appearance.width ?? undefined,
    height: appearance.height ?? 520,
    font: { family: appearance.font_family ?? "Arial", size: appearance.font_size ?? 14 },
    paper_bgcolor: appearance.paper_bgcolor ?? "white",
    plot_bgcolor: appearance.plot_bgcolor ?? "white",
  });
  // Templates are resolved server-side; in the browser, grid and background carry the look.
  axis("xaxis", appearance.x_label, appearance.x_range);
  axis("yaxis", appearance.y_label, appearance.y_range);
  const palette = PALETTES[appearance.categorical_palette ?? "brand"] ?? PALETTES.brand;
  data.forEach((trace, index) => {
    const marker = { ...(trace.marker ?? {}) };
    const listColor = Array.isArray(marker.color);
    if (trace.type === "scatter" || trace.type === "scattergl") {
      if (appearance.marker_size !== undefined) marker.size = appearance.marker_size;
      if (appearance.marker_opacity !== undefined) marker.opacity = appearance.marker_opacity;
      if (!listColor && !marker.colorscale) marker.color = palette[index % palette.length];
    } else if (["bar", "histogram", "box", "violin"].includes(String(trace.type))) {
      if (appearance.marker_opacity !== undefined) marker.opacity = appearance.marker_opacity;
      if (!listColor) marker.color = palette[index % palette.length];
    }
    trace.marker = marker;
    if (appearance.sanitize_hover) {
      delete trace.hovertext;
      delete trace.hovertemplate;
      delete trace.customdata;
    }
  });
  return { data, layout } as Figure;
}

const PANEL_TRACES = new Set(["scatter", "bar", "histogram", "box", "violin", "heatmap"]);

/** Why a figure can't go into a multipanel (mirrors nlpsych.figures._validate_panel), or "". */
export function panelProblem(figure: Figure | undefined, analysisType?: string): string {
  if (analysisType === "multipanel") return "Already a multipanel figure; panels can't be nested.";
  if (!figure) return "";
  const types = new Set(figure.data.map((trace) => String(trace.type ?? "scatter")));
  const unsupported = [...types].filter((type) => !PANEL_TRACES.has(type));
  if (unsupported.length)
    return `Contains ${unsupported.join(", ")} traces, which can't share a panel grid.`;
  const layout = figure.layout as Record<string, unknown>;
  if (Object.keys(layout).some((key) => /^[xy]axis\d+$/.test(key)))
    return "Has several axes already; it can't be nested in a panel.";
  return "";
}
