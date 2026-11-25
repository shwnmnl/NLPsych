// One area at a time: its saved results on the left, the selected one on the right.
// Replaces the stacked-panel layout, where every opened view piled into one long page.
import { useEffect, useMemo, useRef, type ReactNode } from "react";
import type { ProjectObject } from "../types/contracts";
import { activityRegistry } from "../workspace/activityRegistry";
import { areaForActivity, locationForObject } from "../workspace/areas";
import { locationKey } from "../workspace/composition";
import type { ActivityId, StackArea, WorkspaceLocation } from "../workspace/types";
import { humanize } from "./labels";

const START_LABELS: Record<ActivityId, string> = {
  "data-review": "Review the dataset",
  measures: "Score a scale",
  language: "New text representation",
  structure: "Find topics",
  modeling: "New model",
  figures: "Figure Studio",
  report: "New report",
};

// Kinds that are columns of the data rather than results.
const HIDDEN_KINDS = new Set(["variable", "derived_variable", "text_field", "dataset"]);

/** Figures generated inside an analysis ("figure:<analysis>:<name>") live with that analysis. */
const isAnalysisFigure = (object: ProjectObject) =>
  object.kind === "figure" && object.id.startsWith("figure:");

interface Row {
  object: ProjectObject;
  children: ProjectObject[];
}

export function listRows(objects: ProjectObject[]): Row[] {
  const visible = objects.filter(
    (object) =>
      !HIDDEN_KINDS.has(object.kind) && object.status !== "archived" && !isAnalysisFigure(object),
  );
  const ids = new Set(visible.map((object) => object.id));
  // A result nests under its parent when the parent is listed here too (an outcome under its
  // experiment, a map under its representation); comparisons stand on their own.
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
  if (object.kind === "scale_spec") return "Scale definition";
  if (object.kind === "figure" && object.analysis_type === "figure") return "Figure";
  return humanize(object.analysis_type ?? object.kind);
}

export function AreaWorkspace({
  area,
  areaLabel,
  active,
  objects,
  staticMode,
  draftStatuses,
  runningActivities,
  defaultObjectId,
  renderLocation,
  onOpen,
}: {
  area: StackArea;
  areaLabel: string;
  active: WorkspaceLocation | undefined;
  objects: ProjectObject[];
  staticMode: boolean;
  draftStatuses?: Partial<Record<ActivityId, string>>;
  runningActivities: Set<ActivityId>;
  defaultObjectId: string;
  renderLocation: (location: WorkspaceLocation) => ReactNode;
  onOpen: (location: WorkspaceLocation) => void;
}) {
  const detailRef = useRef<HTMLDivElement>(null);
  const activeKey = active ? locationKey(active) : "";
  useEffect(() => {
    const node = detailRef.current;
    if (node && (node.getBoundingClientRect?.().top ?? 0) < 0)
      node.scrollIntoView?.({ block: "start" });
  }, [activeKey]);
  const activities = activityRegistry.filter(
    (activity) =>
      areaForActivity(activity.id) === area && (!staticMode || activity.id === "figures"),
  );
  const rows = useMemo(() => listRows(objects), [objects]);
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
      <button
        key={locationKey(location)}
        className={`area-index-item ${className} ${selected ? "active" : ""}`}
        aria-current={selected ? "true" : undefined}
        onClick={() => onOpen(location)}
      >
        {content}
      </button>
    );
  };
  return (
    <section className="area-workspace" aria-labelledby="area-title">
      <aside className="area-index" aria-label={`${areaLabel} contents`}>
        <h1 id="area-title">{areaLabel}</h1>
        {(activities.length > 0 || views.length > 0) && (
          <div className="area-index-start">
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
          </div>
        )}
        {active?.kind === "catalog" && item(active, <strong>New analysis</strong>, "start")}
        <div className="area-index-saved">
          {(rows.length > 0 || area !== "working-data") && <h2>Saved</h2>}
          {rows.length === 0
            ? area !== "working-data" && <p className="muted small">Nothing saved here yet.</p>
            : rows.map((row) => (
                <div key={row.object.id} className="area-index-group">
                  {item(
                    locationForObject(row.object),
                    <>
                      <strong>{row.object.name}</strong>
                      <small>
                        {kindLabel(row.object)}
                        {row.object.status === "stale" ? " · out of date" : ""}
                      </small>
                    </>,
                  )}
                  {row.children.map((child) =>
                    item(
                      locationForObject(child),
                      <>
                        <strong>{child.name.replace(`${row.object.name} · `, "")}</strong>
                        <small>{kindLabel(child)}</small>
                      </>,
                      "child",
                    ),
                  )}
                </div>
              ))}
        </div>
      </aside>
      <div className="area-detail" ref={detailRef}>
        {active ? (
          renderLocation(active)
        ) : (
          <div className="empty-state">
            <h2>Nothing open</h2>
            <p>
              {staticMode
                ? "Pick a saved result on the left."
                : "Pick a saved result on the left, or start something new."}
            </p>
          </div>
        )}
      </div>
    </section>
  );
}
