/// <reference types="vite/client" />

declare module "plotly.js-basic-dist-min";
declare module "plotly.js/lib/core";
declare module "plotly.js/lib/scatter";
declare module "plotly.js/lib/bar";
declare module "plotly.js/lib/histogram";
declare module "plotly.js/lib/box";
declare module "plotly.js/lib/violin";
declare module "plotly.js/lib/heatmap";
declare module "plotly.js/dist/plotly.min.js";

interface ImportMetaEnv {
  readonly VITE_NLPSYCH_DATA_SOURCE?: "api" | "static";
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
