import type { ProjectObject } from "../types/contracts";

/** Presentation hierarchy only; every scientific record remains in the project graph/API. */
export function topLevelProjectObjects(objects: ProjectObject[]) {
  const byId = new Map(objects.map((object) => [object.id, object]));
  return objects.filter((object) => {
    if (object.analysis_type === "prediction") {
      const parent = object.parent_ids
        .map((id) => byId.get(id))
        .find((candidate) => candidate?.analysis_type === "prediction_experiment");
      if (parent) return false;
    }
    if (object.kind === "figure") {
      const parent = object.parent_id ? byId.get(object.parent_id) : undefined;
      if (
        parent?.analysis_type === "prediction" ||
        parent?.analysis_type === "prediction_experiment"
      )
        return false;
    }
    return true;
  });
}
