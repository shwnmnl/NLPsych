import { describe, expect, it } from "vitest";
import {
  addPanel,
  emptyAreaStacks,
  movePanel,
  movePanelToIndex,
  removePanel,
  renamePanel,
  togglePanel,
  togglePanelEnlarged,
  validAreaStacks,
  validComposition,
} from "./composition";
import type { WorkspaceComposition } from "./types";

const empty: WorkspaceComposition = { panels: [], activePanelId: null };

describe("workspace composition", () => {
  it("adds, deduplicates, expands, reorders, and removes panels without touching scientific state", () => {
    let state = addPanel(empty, { kind: "savedObject", objectId: "analysis:a" });
    state = addPanel(state, { kind: "activity", activityId: "modeling" });
    state = togglePanel(state, "savedObject:analysis:a");
    state = addPanel(state, { kind: "savedObject", objectId: "analysis:a" });
    expect(state.panels).toHaveLength(2);
    expect(state.panels[0].collapsed).toBe(false);
    state = movePanel(state, "activity:modeling", -1);
    expect(state.panels[0].id).toBe("activity:modeling");
    state = removePanel(state, "activity:modeling");
    expect(state.panels.map((panel) => panel.id)).toEqual(["savedObject:analysis:a"]);
  });

  it("fails closed to an empty Stack for invalid restored state", () => {
    expect(validComposition({ panels: "bad" })).toEqual({ panels: [], activePanelId: null });
  });

  it("inserts new panels at the visible top, focuses existing panels in place, and supports indexed drag order", () => {
    let state = addPanel(empty, { kind: "activity", activityId: "modeling" });
    state = addPanel(state, { kind: "savedObject", objectId: "analysis:a" });
    expect(state.panels.map((panel) => panel.id)).toEqual([
      "savedObject:analysis:a",
      "activity:modeling",
    ]);
    state = addPanel(state, { kind: "activity", activityId: "modeling" });
    expect(state.activePanelId).toBe("activity:modeling");
    expect(state.panels.map((panel) => panel.id)).toEqual([
      "savedObject:analysis:a",
      "activity:modeling",
    ]);
    state = movePanelToIndex(state, "activity:modeling", 1);
    expect(state.panels.map((panel) => panel.id)).toEqual([
      "savedObject:analysis:a",
      "activity:modeling",
    ]);
  });

  it("keeps independent area stacks and restores display-only block state", () => {
    const state = emptyAreaStacks("language");
    state.stacks.language = addPanel(state.stacks.language, {
      kind: "activity",
      activityId: "language",
    });
    state.stacks.language = renamePanel(
      state.stacks.language,
      "activity:language",
      "Primary semantic map",
    );
    state.stacks.language = togglePanelEnlarged(state.stacks.language, "activity:language");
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
    expect(restored.stacks.modeling.panels[0].id).toBe("activity:modeling");
  });

  it("persists six independently managed blocks without duplicating a reopened object", () => {
    let state = empty;
    for (let index = 0; index < 6; index += 1)
      state = addPanel(state, { kind: "savedObject", objectId: `result:${index}` });
    state = renamePanel(state, "savedObject:result:2", "Comparison result");
    state = togglePanel(state, "savedObject:result:3");
    state = togglePanelEnlarged(state, "savedObject:result:4");
    state = movePanelToIndex(state, "savedObject:result:5", 5);
    const restored = validComposition(JSON.parse(JSON.stringify(state)));
    const reopened = addPanel(restored, { kind: "savedObject", objectId: "result:2" });
    expect(reopened.panels).toHaveLength(6);
    expect(reopened.activePanelId).toBe("savedObject:result:2");
    expect(reopened.panels.find((panel) => panel.id === "savedObject:result:2")?.displayTitle).toBe(
      "Comparison result",
    );
    expect(reopened.panels.find((panel) => panel.id === "savedObject:result:3")?.collapsed).toBe(
      true,
    );
    expect(reopened.panels.find((panel) => panel.id === "savedObject:result:4")?.enlarged).toBe(
      true,
    );
  });
});
