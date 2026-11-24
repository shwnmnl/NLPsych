import type { ProjectResponse } from "../types/contracts";
import type { ActivityId } from "./types";

export interface ActivityDefinition {
  id: ActivityId;
  title: string;
  family: string;
  description: string;
  keywords: string[];
  availability: (
    project: ProjectResponse,
    mode: "local" | "static",
  ) => { enabled: boolean; reason: string };
}

const localOnly = (reason: string) => (_project: ProjectResponse, mode: "local" | "static") =>
  mode === "local"
    ? { enabled: true, reason: "Ready in local Python mode." }
    : { enabled: false, reason };

export const activityRegistry: ActivityDefinition[] = [
  {
    id: "data-review",
    title: "Data review",
    family: "Data",
    description: "Resolve dataset checks and save the first reusable text representation.",
    keywords: ["audit", "quality", "roles", "missing", "language", "representation"],
    availability: localOnly(
      "Data review requires the local Python workspace; static mode is read-only.",
    ),
  },
  {
    id: "measures",
    title: "Measures",
    family: "Measurement",
    description:
      "Score scales, assess reliability, and run explicitly exploratory factor analyses.",
    keywords: ["scale", "reliability", "omega", "factor", "efa", "questionnaire"],
    availability: localOnly(
      "Measures require the local Python workspace; static mode cannot compute scores.",
    ),
  },
  {
    id: "language",
    title: "Language",
    family: "Representations",
    description:
      "Preview text limits, encode real representations, and create source-linked projections.",
    keywords: ["text", "embedding", "encoder", "pca", "umap", "tsne"],
    availability: (project, mode) =>
      mode === "static"
        ? { enabled: true, reason: "Prepared synthetic representation and map; no computation." }
        : project.text_fields.length
          ? {
              enabled: true,
              reason: `${project.text_fields.length} text field${project.text_fields.length === 1 ? "" : "s"} available.`,
            }
          : { enabled: false, reason: "Confirm at least one text field in Data review first." },
  },
  {
    id: "structure",
    title: "Topic discovery",
    family: "Structure",
    description:
      "Discover, inspect, compare, annotate, and explicitly materialize topics from verified saved representations.",
    keywords: ["topic", "bertopic", "cluster", "hdbscan", "structure", "stability"],
    availability: (project, mode) => {
      const saved = project.objects.some(
        (item) => item.kind === "structure" && !["stale", "archived"].includes(item.status),
      );
      if (mode === "static")
        return saved
          ? { enabled: true, reason: "Prepared saved topic result; no live fitting." }
          : { enabled: false, reason: "No prepared topic solution is included." };
      const representations = project.objects.filter(
        (item) => item.kind === "representation" && item.status === "saved",
      ).length;
      return representations || saved
        ? {
            enabled: true,
            reason: `${representations} saved representation${representations === 1 ? "" : "s"} available.`,
          }
        : { enabled: false, reason: "Verify and save a Language representation first." };
    },
  },
  {
    id: "modeling",
    title: "Modeling",
    family: "Prediction",
    description:
      "Configure and run held-out predictive experiments over saved variables and representations.",
    keywords: [
      "regression",
      "classification",
      "prediction",
      "validation",
      "cross validation",
      "cv",
    ],
    availability: localOnly(
      "Modeling requires the local Python workspace; static mode shows prepared results only.",
    ),
  },
  {
    id: "figures",
    title: "Figure Studio",
    family: "Communication",
    description: "Edit, version, combine, and export authentic saved Python Plotly figures.",
    keywords: ["figure", "plot", "chart", "multipanel", "publication", "export"],
    availability: (project, mode) => {
      const count = project.objects.filter(
        (item) => item.kind === "figure" && !["stale", "archived"].includes(item.status),
      ).length;
      return count
        ? {
            enabled: mode === "local",
            reason:
              mode === "local"
                ? `${count} saved figure source${count === 1 ? "" : "s"} available.`
                : "Prepared figures remain viewable; saving and export require local mode.",
          }
        : { enabled: false, reason: "Save an analysis plot or eligible quick plot first." };
    },
  },
  {
    id: "report",
    title: "Report",
    family: "Communication",
    description: "Compose a factual report from explicit saved analyses and figures.",
    keywords: ["write", "export", "reproducibility", "html", "markdown"],
    availability: (project, mode) =>
      mode === "static"
        ? {
            enabled: false,
            reason: "Report generation and export require the local Python workspace.",
          }
        : project.objects.some(
              (item) =>
                ["model_result", "structure", "representation", "projection", "figure"].includes(
                  item.kind,
                ) && !["stale", "archived"].includes(item.status),
            )
          ? { enabled: true, reason: "Saved sources are available." }
          : { enabled: false, reason: "Save an analysis or figure before composing a report." },
  },
];

export function activityById(id: ActivityId) {
  return activityRegistry.find((activity) => activity.id === id)!;
}
