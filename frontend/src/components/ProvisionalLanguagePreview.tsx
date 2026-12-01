import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "../plotlyScientific";
import type { LanguagePreviewResponse } from "../types/contracts";

const Plot = createPlotlyComponent(Plotly);

export function ProvisionalLanguagePreview({
  field,
  status,
  preview,
  error,
  onConfigure,
}: {
  field: string;
  status: "idle" | "working" | "ready" | "blocked";
  preview?: LanguagePreviewResponse;
  error?: string;
  onConfigure: () => void;
}) {
  return (
    <section className={`card import-language-preview ${status}`} aria-live="polite">
      <div className="import-preview-head">
        <div>
          <p className="overline">Automatic local preview · {field || "text"}</p>
          <h2>
            {status === "working"
              ? "Preparing provisional semantic map…"
              : status === "ready"
                ? "Provisional semantic map"
                : "Semantic preview"}
          </h2>
          <p>
            {status === "working"
              ? "Loading only locally cached resources, checking tokenizer limits, then fitting a temporary PCA view. You can keep inspecting the dataset."
              : preview?.provisional_message ||
                error ||
                "A compatible local model and an eligible text field are required."}
          </p>
        </div>
        <span className="badge">
          {status === "ready"
            ? "Provisional · not verified"
            : status === "working"
              ? "Local computation"
              : "Action available"}
        </span>
      </div>
      {preview?.provisional_figure && (
        <Plot
          data={preview.provisional_figure.data as never}
          layout={
            {
              ...preview.provisional_figure.layout,
              autosize: true,
              height: 330,
              margin: { l: 48, r: 18, t: 56, b: 46 },
            } as never
          }
          config={{ responsive: true, displaylogo: false } as never}
          useResizeHandler
          className="import-preview-plot"
        />
      )}
      <div className="import-preview-footer">
        <span>
          {preview
            ? `${preview.documents} represented · ${preview.excluded_text_cells} excluded blank · ${(preview.exceeding_fraction * 100).toFixed(1)}% over token limit`
            : "No source text is transmitted and missing weights are never downloaded automatically."}
        </span>
        <button className="button" onClick={onConfigure}>
          Inspect & configure Language
        </button>
      </div>
    </section>
  );
}
