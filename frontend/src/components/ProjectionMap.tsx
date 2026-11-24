import { useEffect, useState } from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { FigureResponse, LanguagePreviewResponse, Observation } from "../types/contracts";

const Plot = createPlotlyComponent(Plotly);

type PlotlyFigure =
  FigureResponse["figure"] | NonNullable<LanguagePreviewResponse["provisional_figure"]>;
type MapPoint = { id: string; label: string };

// Plotly positions the horizontal legend relative to the plotting domain while
// the title sits in the paper margin. Keep enough room for both in saved maps,
// including figures created before the Python default was increased.
const SAVED_MAP_TOP_MARGIN = 96;

function selectedFigure(figure: PlotlyFigure, selectedId: string) {
  return figure.data.map((trace) => {
    const ids = ((trace.customdata as unknown[][] | undefined) ?? []).map((value) =>
      String(value[0]),
    );
    const selectedpoints = ids.reduce<number[]>(
      (positions, id, index) => (id === selectedId ? [...positions, index] : positions),
      [],
    );
    return {
      ...trace,
      selectedpoints,
      selected: {
        marker: {
          opacity: 1,
          size: Number((trace.marker as { size?: number })?.size ?? 11) + 5,
          line: { width: 3, color: "#173f46" },
        },
      },
      unselected: { marker: { opacity: 0.46 } },
    };
  });
}

function mapPoints(figure: PlotlyFigure, observations: Observation[]): MapPoint[] {
  const labels = new Map(observations.map((item) => [item.id, item.source_index]));
  const seen = new Set<string>();
  return figure.data.flatMap((trace) =>
    ((trace.customdata as unknown[] | undefined) ?? []).flatMap((custom) => {
      const values = Array.isArray(custom) ? custom : [custom];
      const id = values[0] == null ? "" : String(values[0]);
      if (!id || seen.has(id)) return [];
      seen.add(id);
      const embeddedLabel =
        values.length >= 3 ? values[2] : values.length >= 2 ? values[1] : undefined;
      return [
        { id, label: labels.get(id) ?? (embeddedLabel == null ? id : String(embeddedLabel)) },
      ];
    }),
  );
}

function InteractiveProjectionMap({
  figure,
  observations,
  selectedId,
  onSelect,
  label,
}: {
  figure: PlotlyFigure;
  observations: Observation[];
  selectedId: string;
  onSelect: (id: string) => void;
  label: string;
}) {
  const [narrow, setNarrow] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(max-width: 650px)").matches,
  );
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia("(max-width: 650px)");
    const update = () => setNarrow(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  const sourceMargin = figure.layout.margin as
    { l?: number; r?: number; t?: number; b?: number } | undefined;
  const savedMapMargin = {
    ...sourceMargin,
    t: Math.max(Number(sourceMargin?.t ?? 0), SAVED_MAP_TOP_MARGIN),
  };
  const layout = narrow
    ? {
        ...figure.layout,
        autosize: true,
        height: 410,
        margin: { l: 42, r: 12, t: 58, b: 86 },
        legend: { orientation: "h", y: -0.22, x: 0 },
      }
    : { ...figure.layout, autosize: true, height: 430, margin: savedMapMargin };
  return (
    <div className="plot-shell" aria-label={label}>
      <Plot
        data={selectedFigure(figure, selectedId) as never}
        layout={layout as never}
        config={
          {
            responsive: true,
            displaylogo: false,
            modeBarButtonsToRemove: ["lasso2d", "select2d"],
          } as never
        }
        useResizeHandler
        className="plotly-map"
        onClick={(event: { points?: Array<{ customdata?: unknown }> }) => {
          const custom = event.points?.[0]?.customdata;
          const id = Array.isArray(custom)
            ? String(custom[0])
            : custom == null
              ? ""
              : String(custom);
          if (id) onSelect(id);
        }}
      />
      <div className="sr-only" aria-label="Keyboard-accessible map points">
        {mapPoints(figure, observations).map((item) => (
          <button
            key={item.id}
            onClick={() => onSelect(item.id)}
            aria-label={`Select map point ${item.label}`}
          >
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ProjectionMap({
  figure,
  observations,
  selectedId,
  onSelect,
}: {
  figure: FigureResponse;
  observations: Observation[];
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  return (
    <InteractiveProjectionMap
      figure={figure.figure}
      observations={observations}
      selectedId={selectedId}
      onSelect={onSelect}
      label="Interactive saved semantic map"
    />
  );
}

export function ProvisionalProjectionMap({
  figure,
  observations,
  selectedId,
  onSelect,
}: {
  figure: NonNullable<LanguagePreviewResponse["provisional_figure"]>;
  observations: Observation[];
  selectedId: string;
  onSelect: (id: string) => void;
}) {
  return (
    <InteractiveProjectionMap
      figure={figure}
      observations={observations}
      selectedId={selectedId}
      onSelect={onSelect}
      label="Interactive preliminary semantic map"
    />
  );
}
