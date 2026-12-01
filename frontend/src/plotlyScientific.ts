// The complete distribution is required for Python-origin histogram, box,
// violin and heatmap traces. Plotly's basic bundle silently renders unsupported
// traces as scatter data, which is scientifically misleading.
import Plotly from "plotly.js/dist/plotly.min.js";

// The read-only demo's report preview (an iframe) borrows this copy instead of embedding its own.
(window as unknown as { NLPSYCH_PLOTLY?: unknown }).NLPSYCH_PLOTLY = Plotly;

export default Plotly;
