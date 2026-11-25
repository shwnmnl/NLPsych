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
  mode === "local" ? { enabled: true, reason: "Ready." } : { enabled: false, reason };

export const activityRegistry: ActivityDefinition[] = [
  {
    id: "data-review",
    title: "Data review",
    family: "Data",
    description: "Resolve dataset checks and save the first reusable text representation.",
    keywords: ["audit", "quality", "roles", "missing", "language", "representation"],
    availability: localOnly("Data review needs the local app; this demo is read-only."),
  },
  {
    id: "measures",
    title: "Measures",
    family: "Measurement",
    description: "Score scales, check reliability, and run exploratory factor analyses.",
    keywords: ["scale", "reliability", "omega", "factor", "efa", "questionnaire"],
    availability: localOnly("Measures needs the local app; this demo is read-only."),
  },
  {
    id: "language",
    title: "Language",
    family: "Representations",
    description:
      "Turn texts into representations with a language model, map them, and compare models.",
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
    description: "Find topics in your texts, label them, and check how stable they are.",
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
    availability: localOnly("Modeling needs the local app; this demo shows saved results only."),
  },
  {
    id: "figures",
    title: "Figure Studio",
    family: "Communication",
    description: "Restyle, combine and export figures from your analyses.",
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
    description: "Write a report from your saved analyses and figures.",
    keywords: ["write", "export", "reproducibility", "html", "markdown"],
    availability: (project, mode) =>
      mode === "static"
        ? {
            enabled: false,
            reason: "Building reports needs the local app.",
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
