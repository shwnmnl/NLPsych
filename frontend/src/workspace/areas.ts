import type { ProjectObject } from "../types/contracts";
import type { ActivityId, ResearchArea, StackArea, WorkspaceLocation } from "./types";

export const areaDefinitions: Array<{
  id: ResearchArea;
  label: string;
  icon: string;
  description: string;
}> = [
  {
    id: "working-data",
    label: "Working Data",
    icon: "▤",
    description: "Source, working variables, review and exploration",
  },
  {
    id: "language",
    label: "Language",
    icon: "◈",
    description: "Representations, projections and comparisons",
  },
  {
    id: "structure",
    label: "Structure",
    icon: "◎",
    description: "Topic solutions, comparisons and annotations",
  },
  {
    id: "measures",
    label: "Measures",
    icon: "∑",
    description: "Scales, reliability and factor studies",
  },
  {
    id: "modeling",
    label: "Modeling",
    icon: "◇",
    description: "Experiments, outcomes and evidence",
  },
  {
    id: "figures",
    label: "Figure Studio",
    icon: "▧",
    description: "Source-linked figures and compositions",
  },
  {
    id: "reports",
    label: "Reports",
    icon: "≡",
    description: "Reports, revisions and reproducibility",
  },
  {
    id: "library",
    label: "Project Library",
    icon: "⌕",
    description: "Search the complete saved project inventory",
  },
];

export function areaForActivity(id: ActivityId): StackArea {
  if (id === "data-review") return "working-data";
  if (id === "figures") return "figures";
  if (id === "report") return "reports";
  return id as StackArea;
}

export function areaForObject(object?: ProjectObject): StackArea {
  if (!object) return "working-data";
  if (["dataset", "variable", "derived_variable", "text_field"].includes(object.kind))
    return "working-data";
  if (
    ["representation", "projection"].includes(object.kind) ||
    object.analysis_type === "representation_comparison"
  )
    return "language";
  if (object.kind === "structure" || String(object.analysis_type ?? "").startsWith("topic_"))
    return "structure";
  if (
    object.kind === "scale_spec" ||
    ["scale_scoring", "reliability", "factor_assessment", "efa"].includes(
      object.analysis_type ?? "",
    )
  )
    return "measures";
  if (
    ["prediction", "prediction_experiment", "layerwise_prediction"].includes(
      object.analysis_type ?? "",
    )
  )
    return "modeling";
  if (object.kind === "figure") return "figures";
  if (object.kind === "report") return "reports";
  return "modeling";
}

export function areaForLocation(
  location: WorkspaceLocation,
  objects: ProjectObject[],
  fallback: StackArea = "working-data",
): StackArea {
  if (location.kind === "activity") return areaForActivity(location.activityId);
  if (location.kind === "catalog") return fallback;
  if (location.kind === "variables" || location.kind === "explore") return "working-data";
  return areaForObject(objects.find((object) => object.id === location.objectId));
}

export function locationForObject(object: ProjectObject): WorkspaceLocation {
  if (object.kind === "text_field" || object.kind === "dataset")
    return { kind: "explore", objectId: object.id };
  if (object.kind === "figure") return { kind: "figure", objectId: object.id };
  if (object.kind === "report") return { kind: "report", objectId: object.id };
  return { kind: "savedObject", objectId: object.id };
}
