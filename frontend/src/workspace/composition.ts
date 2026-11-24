import type {
  AreaStacksState,
  ResearchArea,
  StackArea,
  WorkspaceComposition,
  WorkspaceLocation,
  WorkspacePanel,
} from "./types";

export const stackAreas: StackArea[] = [
  "working-data",
  "language",
  "structure",
  "measures",
  "modeling",
  "figures",
  "reports",
];

export function emptyComposition(): WorkspaceComposition {
  return { panels: [], activePanelId: null };
}

export function emptyAreaStacks(activeArea: ResearchArea = "working-data"): AreaStacksState {
  return {
    activeArea,
    stacks: Object.fromEntries(stackAreas.map((area) => [area, emptyComposition()])) as Record<
      StackArea,
      WorkspaceComposition
    >,
  };
}

export function locationKey(location: WorkspaceLocation): string {
  if (location.kind === "activity") return `activity:${location.activityId}`;
  if (location.kind === "catalog" || location.kind === "variables") return location.kind;
  return `${location.kind}:${location.objectId ?? "new"}`;
}

export function addPanel(
  state: WorkspaceComposition,
  location: WorkspaceLocation,
): WorkspaceComposition {
  const id = locationKey(location);
  const existing = state.panels.find((panel) => panel.id === id);
  if (existing)
    return {
      ...state,
      activePanelId: id,
      panels: state.panels.map((panel) =>
        panel.id === id ? { ...panel, collapsed: false } : panel,
      ),
    };
  return {
    ...state,
    activePanelId: id,
    panels: [{ id, location, collapsed: false, enlarged: false }, ...state.panels],
  };
}

export function movePanelToIndex(
  state: WorkspaceComposition,
  id: string,
  target: number,
): WorkspaceComposition {
  const index = state.panels.findIndex((panel) => panel.id === id);
  if (index < 0 || target < 0 || target >= state.panels.length || index === target) return state;
  const panels = [...state.panels];
  const [panel] = panels.splice(index, 1);
  panels.splice(target, 0, panel);
  return { ...state, panels, activePanelId: id };
}

export function removePanel(state: WorkspaceComposition, id: string): WorkspaceComposition {
  const index = state.panels.findIndex((panel) => panel.id === id);
  const panels = state.panels.filter((panel) => panel.id !== id);
  const next = panels[Math.min(index, panels.length - 1)] ?? null;
  return {
    ...state,
    panels,
    activePanelId: state.activePanelId === id ? (next?.id ?? null) : state.activePanelId,
  };
}

export function movePanel(
  state: WorkspaceComposition,
  id: string,
  direction: -1 | 1,
): WorkspaceComposition {
  const index = state.panels.findIndex((panel) => panel.id === id);
  const target = index + direction;
  if (index < 0 || target < 0 || target >= state.panels.length) return state;
  const panels = [...state.panels];
  [panels[index], panels[target]] = [panels[target], panels[index]];
  return { ...state, panels };
}

export function togglePanel(state: WorkspaceComposition, id: string): WorkspaceComposition {
  return {
    ...state,
    panels: state.panels.map((panel) =>
      panel.id === id ? { ...panel, collapsed: !panel.collapsed } : panel,
    ),
  };
}

export function togglePanelEnlarged(state: WorkspaceComposition, id: string): WorkspaceComposition {
  return {
    ...state,
    activePanelId: id,
    panels: state.panels.map((panel) =>
      panel.id === id
        ? { ...panel, collapsed: false, enlarged: !panel.enlarged }
        : { ...panel, enlarged: false },
    ),
  };
}

export function renamePanel(
  state: WorkspaceComposition,
  id: string,
  displayTitle: string,
): WorkspaceComposition {
  const title = displayTitle.trim();
  return {
    ...state,
    panels: state.panels.map((panel) =>
      panel.id === id ? { ...panel, displayTitle: title || undefined } : panel,
    ),
  };
}

export function validComposition(value: unknown): WorkspaceComposition {
  const candidate = value as Partial<WorkspaceComposition> | null;
  const panels = Array.isArray(candidate?.panels)
    ? candidate.panels
        .filter((panel): panel is WorkspacePanel =>
          Boolean(
            panel &&
            typeof panel.id === "string" &&
            panel.location &&
            typeof panel.collapsed === "boolean",
          ),
        )
        .map((panel) => ({
          ...panel,
          enlarged: Boolean(panel.enlarged),
          displayTitle: typeof panel.displayTitle === "string" ? panel.displayTitle : undefined,
        }))
    : [];
  return {
    panels,
    activePanelId: panels.some((panel) => panel.id === candidate?.activePanelId)
      ? candidate!.activePanelId!
      : (panels[0]?.id ?? null),
  };
}

export function validAreaStacks(value: unknown): AreaStacksState {
  const candidate = value as
    (Partial<AreaStacksState> & { panels?: unknown; activePanelId?: unknown }) | null;
  const result = emptyAreaStacks(
    candidate?.activeArea && [...stackAreas, "library"].includes(candidate.activeArea)
      ? candidate.activeArea
      : "working-data",
  );
  if (candidate?.stacks && typeof candidate.stacks === "object")
    for (const area of stackAreas)
      result.stacks[area] = validComposition(
        (candidate.stacks as Partial<Record<StackArea, unknown>>)[area],
      );
  else if (candidate && Array.isArray(candidate.panels))
    result.stacks["working-data"] = validComposition(candidate);
  return result;
}
