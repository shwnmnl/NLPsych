// One area at a time: the selected result fills the workspace, and each area's contents (start
// actions and saved results) drop down under that area in the sidebar.
import { useEffect, useRef, type ReactNode } from "react";
import type { ProjectObject } from "../types/contracts";
import { activityRegistry } from "../workspace/activityRegistry";
import { areaForActivity, locationForObject } from "../workspace/areas";
import { locationKey } from "../workspace/composition";
import type { ActivityId, StackArea, WorkspaceLocation } from "../workspace/types";
import { humanize } from "./labels";

const START_LABELS: Record<ActivityId, string> = {
  "data-review": "Review the dataset",
  measures: "Score a scale or check items",
  language: "New text representation",
  structure: "Find topics",
  modeling: "New model",
  figures: "Figure Studio",
  report: "New report",
};

// Kinds that are columns of the data rather than results.
const HIDDEN_KINDS = new Set(["variable", "derived_variable", "text_field", "dataset"]);
// Runs that another result's page summarizes (a scale's scores and internal consistency, a topic
// solution's stability check and size search); the Project Library keeps them.
const SUMMARIZED_ANALYSES = new Set([
  "scale_scoring",
  "reliability",
  "structure_stability",
  "structure_search",
]);

/** Figures generated inside an analysis ("figure:<analysis>:<name>") live with that analysis. */
const isAnalysisFigure = (object: ProjectObject) =>
  object.kind === "figure" && object.id.startsWith("figure:");

export interface Row {
  object: ProjectObject;
  children: ProjectObject[];
}

export function listRows(objects: ProjectObject[]): Row[] {
  const byId = new Map(objects.map((object) => [object.id, object]));
  const visible = objects.filter(
    (object) =>
      !HIDDEN_KINDS.has(object.kind) &&
      !SUMMARIZED_ANALYSES.has(object.analysis_type ?? "") &&
      object.status !== "archived" &&
      !isAnalysisFigure(object) &&
      // An experiment's per-outcome results are reached from the experiment itself.
      !(
        object.analysis_type === "prediction" &&
        byId.get(object.parent_id ?? "")?.analysis_type === "prediction_experiment"
      ),
  );
  const ids = new Set(visible.map((object) => object.id));
  // A result nests under its parent when the parent is listed too (a map under its
  // representation, a stability check under its topics); comparisons stand on their own.
  const nests = (object: ProjectObject) =>
    Boolean(object.parent_id && ids.has(object.parent_id)) &&
    object.analysis_type !== "representation_comparison";
  // The project lists objects oldest first; show newest first.
  const newestFirst = [...visible].reverse();
  return newestFirst
    .filter((object) => !nests(object))
    .map((object) => ({
      object,
      children: newestFirst.filter((child) => nests(child) && child.parent_id === object.id),
    }));
}

function kindLabel(object: ProjectObject) {
  if (object.kind === "report") return "Report";
  if (object.kind === "scale_spec") return "Scale";
  if (object.analysis_type === "structure") return "Topics";
  if (object.analysis_type === "structure_comparison") return "Topic comparison";
  if (object.analysis_type === "efa" || object.analysis_type === "factor_assessment")
    return "Item structure";
  if (object.kind === "figure" && object.analysis_type === "figure") return "Figure";
  return humanize(object.analysis_type ?? object.kind);
}

/** What an area offers, listed under it in the sidebar: start actions, views, saved results. */
export function AreaContents({
  area,
  objects,
  active,
  staticMode,
  draftStatuses,
  runningActivities,
  defaultObjectId,
  onOpen,
}: {
  area: StackArea;
  objects: ProjectObject[];
  active: WorkspaceLocation | undefined;
  staticMode: boolean;
  draftStatuses?: Partial<Record<ActivityId, string>>;
  runningActivities: Set<ActivityId>;
  defaultObjectId: string;
  onOpen: (location: WorkspaceLocation) => void;
}) {
  const activeKey = active ? locationKey(active) : "";
  const activities = activityRegistry.filter(
    (activity) =>
      areaForActivity(activity.id) === area && (!staticMode || activity.id === "figures"),
  );
  const rows = listRows(objects);
  const views: Array<{ label: string; location: WorkspaceLocation }> =
    area === "working-data"
      ? [
          { label: "Data table and map", location: { kind: "explore", objectId: defaultObjectId } },
          { label: "Variables", location: { kind: "variables" } },
        ]
      : [];
  const item = (location: WorkspaceLocation, content: ReactNode, className = "") => {
    const selected = locationKey(location) === activeKey;
    return (
      <li key={locationKey(location)}>
        <button
          className={`area-item ${className} ${selected ? "active" : ""}`}
          aria-current={selected ? "true" : undefined}
          onClick={() => onOpen(location)}
        >
          {content}
        </button>
      </li>
    );
  };
  return (
    <ul className="area-contents">
      {views.map((view) => item(view.location, <strong>{view.label}</strong>, "view"))}
      {activities.map((activity) => {
        const running = runningActivities.has(activity.id);
        const status = draftStatuses?.[activity.id];
        return item(
          { kind: "activity", activityId: activity.id },
          <>
            <strong>
              {activity.id === "figures" ? "" : "＋ "}
              {START_LABELS[activity.id]}
            </strong>
            {running ? (
              <small className="running">Running…</small>
            ) : status === "modified" || status === "error" ? (
              <small>{status === "error" ? "Last run failed" : "Unsaved settings"}</small>
            ) : null}
          </>,
          "start",
        );
      })}
      {active?.kind === "catalog" && item(active, <strong>New analysis</strong>, "start")}
      {rows.map((row) => [
        item(
          locationForObject(row.object),
          <>
            <strong>{row.object.name}</strong>
            <small>
              {kindLabel(row.object)}
              {row.object.status === "stale" ? " · out of date" : ""}
            </small>
          </>,
        ),
        ...row.children.map((child) =>
          item(
            locationForObject(child),
            <>
              <strong>{child.name.replace(`${row.object.name} · `, "")}</strong>
              <small>{kindLabel(child)}</small>
            </>,
            "child",
          ),
        ),
      ])}
      {rows.length === 0 && area !== "working-data" && (
        <li className="area-empty">Nothing saved yet</li>
      )}
    </ul>
  );
}

/** The selected result, with the whole workspace width to itself. */
export function AreaWorkspace({
  areaLabel,
  active,
  staticMode,
  renderLocation,
}: {
  areaLabel: string;
  active: WorkspaceLocation | undefined;
  staticMode: boolean;
  renderLocation: (location: WorkspaceLocation) => ReactNode;
}) {
  const detailRef = useRef<HTMLDivElement>(null);
  const activeKey = active ? locationKey(active) : "";
  useEffect(() => {
    const node = detailRef.current;
    if (node && (node.getBoundingClientRect?.().top ?? 0) < 0)
      node.scrollIntoView?.({ block: "start" });
  }, [activeKey]);
  return (
    <section className="area-detail" ref={detailRef} aria-label={areaLabel}>
      {active ? (
        renderLocation(active)
      ) : (
        <div className="empty-state">
          <h2>Nothing open</h2>
          <p>
            {staticMode
              ? "Pick a saved result under this area in the sidebar."
              : "Pick a saved result under this area in the sidebar, or start something new."}
          </p>
        </div>
      )}
    </section>
  );
}
