import { describe, expect, it } from "vitest";
import type { DraftRecord, EditorRecords } from "./DraftStore";
import { addPanel, emptyAreaStacks } from "./composition";
import { draftDefaults } from "./types";
import {
  makePortableWorkspace,
  restoreAreaStacks,
  restoredDrafts,
  restoredEditors,
} from "./portable";

describe("portable workspace metadata", () => {
  it("round-trips stack presentation, typed drafts and editor state without preview output", () => {
    const stacks = emptyAreaStacks("measures");
    stacks.stacks.measures = addPanel(stacks.stacks.measures, {
      kind: "activity",
      activityId: "measures",
    });
    stacks.stacks.measures.panels[0] = {
      ...stacks.stacks.measures.panels[0],
      collapsed: true,
      enlarged: true,
      displayTitle: "Scale draft",
    };
    const record: DraftRecord = {
      activityId: "measures",
      projectInstanceId: "runtime-only",
      status: "running",
      values: { ...draftDefaults.measures, scaleName: "portable_scale" },
      updatedAt: "2026-11-04T12:00:00Z",
    };
    const editors: EditorRecords = {
      reports: {
        activity: {
          selected: [],
          blocks: [],
          note: "Interpret later",
          name: "Draft report",
          includeData: false,
          omitSensitive: true,
        },
      },
      figures: {},
    };
    const snapshot = makePortableWorkspace({
      workspaceId: "portable-workspace-test",
      areaStacks: stacks,
      activeObject: "dataset:source",
      selectedId: "row:1",
      textField: "narrative",
      filter: "group A",
      view: "table",
      inspectorOpen: false,
      browserOpen: false,
      records: { measures: record },
      editors,
    });

    expect(snapshot.workspace_id).toBe("portable-workspace-test");
    expect(snapshot.drafts.measures?.status).toBe("modified");
    expect(snapshot.explorer.browser_open).toBe(false);
    expect(snapshot.drafts.measures?.values.scaleName).toBe("portable_scale");
    expect(snapshot.editors.reports.activity).not.toHaveProperty("html");
    const restored = restoreAreaStacks(snapshot);
    expect(restored.activeArea).toBe("measures");
    expect(restored.stacks.measures.panels[0]).toMatchObject({
      collapsed: true,
      enlarged: true,
      displayTitle: "Scale draft",
    });
    expect(restoredDrafts(snapshot).measures?.values).toMatchObject({
      scaleName: "portable_scale",
    });
    expect(restoredEditors(snapshot).reports.activity.note).toBe("Interpret later");
  });
});
