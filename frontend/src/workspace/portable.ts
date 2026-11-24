import type { DraftRecord, EditorRecords } from "./DraftStore";
import { emptyAreaStacks, stackAreas, validAreaStacks } from "./composition";
import type {
  ActivityId,
  AreaStacksState,
  DraftStatus,
  PortableWorkspaceSnapshot,
  ResearchArea,
  WorkingDataScope,
  WorkspaceLocation,
} from "./types";

const portableActivities = ["measures", "language", "structure", "modeling"] as const;

function portableLocation(location: WorkspaceLocation) {
  if (location.kind === "activity")
    return { kind: location.kind, activity_id: location.activityId };
  if ("objectId" in location) return { kind: location.kind, object_id: location.objectId };
  return { kind: location.kind };
}

function restoredLocation(
  location: PortableWorkspaceSnapshot["area_stacks"]["stacks"][keyof PortableWorkspaceSnapshot["area_stacks"]["stacks"]]["panels"][number]["location"],
): WorkspaceLocation | null {
  if (location.kind === "activity" && location.activity_id)
    return { kind: "activity", activityId: location.activity_id };
  if (location.kind === "explore" && location.object_id)
    return { kind: "explore", objectId: location.object_id };
  if (location.kind === "savedObject" && location.object_id)
    return { kind: "savedObject", objectId: location.object_id };
  if (location.kind === "figure" && location.object_id)
    return { kind: "figure", objectId: location.object_id };
  if (location.kind === "report") return { kind: "report", objectId: location.object_id ?? null };
  if (location.kind === "catalog" || location.kind === "variables") return { kind: location.kind };
  return null;
}

export function restoreAreaStacks(snapshot?: PortableWorkspaceSnapshot | null): AreaStacksState {
  if (!snapshot || snapshot.version !== 1) return emptyAreaStacks();
  const raw = emptyAreaStacks(snapshot.area_stacks.active_area as ResearchArea);
  for (const area of stackAreas) {
    const composition = snapshot.area_stacks.stacks[area];
    if (!composition) continue;
    raw.stacks[area] = {
      panels: composition.panels.flatMap((panel) => {
        const location = restoredLocation(panel.location);
        return location
          ? [
              {
                id: panel.id,
                location,
                collapsed: panel.collapsed,
                enlarged: panel.enlarged,
                displayTitle: panel.display_title ?? undefined,
              },
            ]
          : [];
      }),
      activePanelId: composition.active_panel_id ?? null,
    };
  }
  return validAreaStacks(raw);
}

export function portableDrafts(records: Partial<Record<ActivityId, DraftRecord>>) {
  return Object.fromEntries(
    portableActivities.flatMap((activity) => {
      const record = records[activity];
      if (!record) return [];
      const status: DraftStatus = record.status === "running" ? "modified" : record.status;
      return [
        [
          activity,
          {
            status,
            updated_at: record.updatedAt,
            saved_result_id: record.savedResultId ?? null,
            values: record.values,
          },
        ],
      ];
    }),
  );
}

export function restoredDrafts(snapshot?: PortableWorkspaceSnapshot | null) {
  if (!snapshot) return {};
  return Object.fromEntries(
    portableActivities.flatMap((activity) => {
      const record = snapshot.drafts[activity];
      if (!record) return [];
      return [
        [
          activity,
          {
            status: record.status === "running" ? "modified" : record.status,
            updatedAt: record.updated_at,
            savedResultId: record.saved_result_id ?? undefined,
            values: record.values,
          },
        ],
      ];
    }),
  );
}

export function portableEditors(editors?: EditorRecords) {
  return {
    reports: Object.fromEntries(
      Object.entries(editors?.reports ?? {}).map(([key, value]) => [
        key,
        {
          selected: value.selected,
          blocks: value.blocks,
          note: value.note,
          name: value.name,
          report_id: value.reportId ?? null,
          include_data: value.includeData,
          omit_sensitive: value.omitSensitive,
        },
      ]),
    ),
    figures: Object.fromEntries(
      Object.entries(editors?.figures ?? {}).map(([key, value]) => [
        key,
        {
          selected_id: value.selectedId,
          appearance: value.appearance ?? null,
          name: value.name,
          mode: value.mode,
          panels: value.panels,
          columns: value.columns,
          multi_name: value.multiName,
          intentional_fork: value.intentionalFork,
        },
      ]),
    ),
  };
}

export function restoredEditors(snapshot?: PortableWorkspaceSnapshot | null): EditorRecords {
  return {
    reports: Object.fromEntries(
      Object.entries(snapshot?.editors.reports ?? {}).map(([key, value]) => [
        key,
        {
          selected: value.selected,
          blocks: value.blocks,
          note: value.note,
          name: value.name,
          reportId: value.report_id ?? undefined,
          includeData: value.include_data,
          omitSensitive: value.omit_sensitive,
        },
      ]),
    ),
    figures: Object.fromEntries(
      Object.entries(snapshot?.editors.figures ?? {}).map(([key, value]) => [
        key,
        {
          selectedId: value.selected_id,
          appearance: value.appearance ?? undefined,
          name: value.name,
          mode: value.mode,
          panels: value.panels,
          columns: value.columns,
          multiName: value.multi_name,
          intentionalFork: value.intentional_fork,
        },
      ]),
    ),
  };
}

export function makePortableWorkspace({
  workspaceId,
  areaStacks,
  activeObject,
  selectedId,
  textField,
  filter,
  view,
  inspectorOpen,
  browserOpen,
  scope,
  records,
  editors,
}: {
  workspaceId: string;
  areaStacks: AreaStacksState;
  activeObject: string;
  selectedId: string;
  textField: string;
  filter: string;
  view: "table" | "map" | "split";
  inspectorOpen: boolean;
  browserOpen: boolean;
  scope?: WorkingDataScope;
  records: Partial<Record<ActivityId, DraftRecord>>;
  editors?: EditorRecords;
}): PortableWorkspaceSnapshot {
  return {
    version: 1,
    workspace_id: workspaceId,
    area_stacks: {
      active_area: areaStacks.activeArea,
      stacks: Object.fromEntries(
        stackAreas.map((area) => [
          area,
          {
            panels: areaStacks.stacks[area].panels.map((panel) => ({
              id: panel.id,
              location: portableLocation(panel.location),
              collapsed: panel.collapsed,
              enlarged: Boolean(panel.enlarged),
              display_title: panel.displayTitle ?? null,
            })),
            active_panel_id: areaStacks.stacks[area].activePanelId,
          },
        ]),
      ) as PortableWorkspaceSnapshot["area_stacks"]["stacks"],
    },
    explorer: {
      active_object: activeObject,
      selected_id: selectedId,
      text_field: textField,
      filter,
      view,
      inspector_open: inspectorOpen,
      browser_open: browserOpen,
      ...scope,
    },
    drafts: portableDrafts(records) as PortableWorkspaceSnapshot["drafts"],
    editors: portableEditors(editors),
  };
}
