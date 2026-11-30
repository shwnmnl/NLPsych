import { describe, expect, it } from "vitest";
import { addPanel, emptyAreaStacks, removePanel, validAreaStacks } from "./composition";
import type { WorkspaceComposition } from "./types";

const empty: WorkspaceComposition = { panels: [], activePanelId: null };
const ids = (state: WorkspaceComposition) => state.panels.map((panel) => panel.id);

describe("workspace composition", () => {
  it("opens new items on top, refocuses a reopened item in place, and removes items", () => {
    let state = addPanel(empty, { kind: "activity", activityId: "modeling" });
    state = addPanel(state, { kind: "savedObject", objectId: "analysis:a" });
    expect(ids(state)).toEqual(["savedObject:analysis:a", "activity:modeling"]);
    state = addPanel(state, { kind: "activity", activityId: "modeling" });
    expect(ids(state)).toEqual(["savedObject:analysis:a", "activity:modeling"]);
    expect(state.activePanelId).toBe("activity:modeling");
    state = removePanel(state, "activity:modeling");
    expect(ids(state)).toEqual(["savedObject:analysis:a"]);
    expect(state.activePanelId).toBe("savedObject:analysis:a");
  });

  it("fails closed to empty area stacks for invalid restored state", () => {
    expect(validAreaStacks(null)).toEqual(emptyAreaStacks());
    const restored = validAreaStacks({
      activeArea: "not-an-area",
      stacks: { language: { panels: "bad" }, modeling: { panels: [{ id: 3 }] } },
    });
    expect(restored).toEqual(emptyAreaStacks());
  });

  it("keeps independent area stacks and restores display-only block state", () => {
    const state = emptyAreaStacks("language");
    state.stacks.language = addPanel(state.stacks.language, {
      kind: "activity",
      activityId: "language",
    });
    // Titles and enlargement arrive from saved project files.
    state.stacks.language.panels[0] = {
      ...state.stacks.language.panels[0],
      displayTitle: "Primary semantic map",
      enlarged: true,
    };
    state.stacks.modeling = addPanel(state.stacks.modeling, {
      kind: "activity",
      activityId: "modeling",
    });
    const restored = validAreaStacks(JSON.parse(JSON.stringify(state)));
    expect(restored.activeArea).toBe("language");
    expect(restored.stacks.language.panels[0]).toMatchObject({
      displayTitle: "Primary semantic map",
      enlarged: true,
    });
    expect(ids(restored.stacks.modeling)).toEqual(["activity:modeling"]);
    expect(restored.stacks.structure.panels).toEqual([]);
  });

  it("moves a single saved stack from older sessions into Working Data", () => {
    const legacy = addPanel(empty, { kind: "savedObject", objectId: "result:1" });
    const restored = validAreaStacks(JSON.parse(JSON.stringify(legacy)));
    expect(ids(restored.stacks["working-data"])).toEqual(["savedObject:result:1"]);
  });
});
