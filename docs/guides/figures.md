# Refine source-linked scientific figures

Figure Studio gathers every figure in the project, restyles them for a paper or slides, and combines them into panels, without changing the analysis behind them.

## Guided example: Turn a result plot into a report-ready figure

A saved predictive experiment has one observed-versus-predicted plot per outcome. You want a two-panel figure with clearer labels and consistent typography.

1. Open the saved experiment and click Open in Figure Studio under its observed-versus-predicted plot, or find the plot in Figure Studio under From your results: each result adds its key charts there automatically.
2. Change the title and axis labels, pick a size (Journal, 1 column; Journal, 2 columns; Slide 16:9) and a style, and adjust colours or notes. The preview shows exactly what will be exported.
3. Click Save as my version. The experiment remains unchanged, and older versions stay available to reports that use them.
4. Choose New multipanel figure, click the two figures to place them, choose a layout and panel letters, and check spacing at the intended size.
5. Download the format you need: PNG, SVG, interactive HTML, Plotly JSON, or a Python script that redraws a saved version. Keep the JSON or the script when exact reproducibility matters.

> **What this establishes:** You have a presentation-only revision with traceable scientific sources. No model was refitted and no result value changed.

## Single figures and multipanel compositions

- Every result's key charts appear in Figure Studio automatically, read live from the result; nothing is copied until you save a version. Any other chart is one click away with Open in Figure Studio.
- Edit titles, labels, typography, dimensions, template, legend, and compatible presentation settings.
- Compose multiple source figures into a panel layout without copying their scientific result tables.
- Save a new version rather than changing the old one; reports keep the version they use until you deliberately update them.

## Reproducible exports

Available exports include Plotly JSON, interactive HTML, a source-pinned Python reconstruction, and browser-rendered SVG or PNG. The Python script is available for saved versions only. Exact availability depends on figure type and browser/runtime support; unavailable formats are shown as unavailable rather than approximated.

> [!NOTE]
> **Presentation boundary.** Changing appearance does not recompute a model, topic solution, score, or statistical result.
