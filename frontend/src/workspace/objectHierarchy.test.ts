import { describe, expect, it } from "vitest";
import type { ProjectObject } from "../types/contracts";
import { topLevelProjectObjects } from "./objectHierarchy";

const object = (
  id: string,
  kind: ProjectObject["kind"],
  analysisType?: string,
  parentId: string | null = null,
): ProjectObject => ({
  id,
  kind,
  name: "Repeated title",
  description: id,
  status: "saved",
  parent_id: parentId,
  parent_ids: parentId ? [parentId] : [],
  search_text: id,
  revision: 1,
  analysis_type: analysisType,
});

describe("scientific presentation hierarchy", () => {
  it("nests experiment outcomes and their figures while preserving orphans and distinct same-title records", () => {
    const objects = [
      object("experiment", "model_result", "prediction_experiment"),
      object("outcome", "model_result", "prediction", "experiment"),
      object("outcome-figure", "figure", "figure", "outcome"),
      object("orphan", "model_result", "prediction"),
      object("projection-a", "projection", "projection"),
      object("projection-b", "projection", "projection"),
    ];
    expect(topLevelProjectObjects(objects).map((item) => item.id)).toEqual([
      "experiment",
      "orphan",
      "projection-a",
      "projection-b",
    ]);
  });
});
