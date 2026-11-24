import { useEffect, useMemo, useRef, useState, type DragEvent, type ReactNode } from "react";
import type { ActivityId, StackArea, WorkspaceLocation, WorkspacePanel } from "../workspace/types";
import type { ProjectObject } from "../types/contracts";
import { activityRegistry } from "../workspace/activityRegistry";
import { locationKey } from "../workspace/composition";
import { areaForActivity } from "../workspace/areas";

export function StackWorkspace({
  area,
  areaLabel,
  panels,
  activePanelId,
  objects,
  staticMode,
  draftStatuses,
  renderLocation,
  onAdd,
  onActivate,
  onCollapse,
  onEnlarge,
  onRename,
  onMove,
  onMoveTo,
  onRemove,
}: {
  area: StackArea;
  areaLabel: string;
  panels: WorkspacePanel[];
  activePanelId: string | null;
  objects: ProjectObject[];
  staticMode: boolean;
  draftStatuses?: Partial<Record<ActivityId, string>>;
  renderLocation: (location: WorkspaceLocation) => ReactNode;
  onAdd: (location: WorkspaceLocation) => void;
  onActivate: (id: string) => void;
  onCollapse: (id: string) => void;
  onEnlarge: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onMove: (id: string, direction: -1 | 1) => void;
  onMoveTo: (id: string, index: number) => void;
  onRemove: (id: string) => void;
}) {
  const [chooserOpen, setChooserOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [dragging, setDragging] = useState("");
  const [renaming, setRenaming] = useState("");
  const panelRefs = useRef(new Map<string, HTMLElement>());
  useEffect(() => {
    const panel = activePanelId ? panelRefs.current.get(activePanelId) : undefined;
    if (!panel) return;
    const frame = requestAnimationFrame(() => {
      if (!panel.isConnected) return;
      panel.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
      panel.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [activePanelId]);
  useEffect(() => {
    setChooserOpen(false);
    setQuery("");
  }, [area]);
  const managedCommunicationArea = area === "figures" || area === "reports";
  const choices = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const openIds = new Set(panels.map((panel) => panel.id));
    const objectChoices = objects
      .filter(
        (object) =>
          object.status !== "archived" &&
          !["variable", "derived_variable", "text_field"].includes(object.kind),
      )
      .map((object) => ({
        key: object.id,
        label: object.name,
        description: object.description,
        location:
          object.kind === "dataset"
            ? ({ kind: "explore", objectId: object.id } as WorkspaceLocation)
            : object.kind === "figure"
              ? ({ kind: "figure", objectId: object.id } as WorkspaceLocation)
              : object.kind === "report"
                ? ({ kind: "report", objectId: object.id } as WorkspaceLocation)
                : ({ kind: "savedObject", objectId: object.id } as WorkspaceLocation),
      }));
    const activities = staticMode
      ? []
      : activityRegistry
          .filter((activity) => areaForActivity(activity.id) === area)
          .map((activity) => ({
            key: `activity:${activity.id}`,
            label: activity.title,
            description: activity.description,
            location: {
              kind: "activity",
              activityId: activity.id as ActivityId,
            } as WorkspaceLocation,
          }));
    return [...objectChoices, ...activities]
      .filter((choice) => !openIds.has(locationKey(choice.location)))
      .filter(
        (choice) =>
          !needle || `${choice.label} ${choice.description}`.toLowerCase().includes(needle),
      );
  }, [area, objects, panels, query, staticMode]);
  function addBlock() {
    if (!chooserOpen && choices.length === 1) {
      onAdd(choices[0].location);
      return;
    }
    setChooserOpen((open) => !open);
  }
  return (
    <section
      className="stack-workspace"
      aria-labelledby={managedCommunicationArea ? undefined : "stack-title"}
      aria-label={managedCommunicationArea ? areaLabel : undefined}
    >
      {!managedCommunicationArea && (
        <div className="stack-heading">
          <div>
            <p className="eyebrow">Research area</p>
            <h1 id="stack-title">{areaLabel}</h1>
            <p>
              Open work and saved views remain arranged in this area. Export project includes this
              layout and compatible unfinished drafts.
            </p>
          </div>
          <button
            className="button primary"
            aria-expanded={choices.length > 1 ? chooserOpen : undefined}
            disabled={choices.length === 0}
            title={choices.length === 1 ? `Open ${choices[0].label}` : undefined}
            onClick={addBlock}
          >
            {choices.length === 1 ? `Add ${choices[0].label}` : "Add block"}
          </button>
        </div>
      )}
      {chooserOpen && (
        <div className="stack-chooser">
          <label>
            Find an available view or activity
            <input autoFocus value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
          <div className="stack-choices">
            {choices.map((choice) => (
              <button
                key={choice.key}
                onClick={() => {
                  onAdd(choice.location);
                  setChooserOpen(false);
                  setQuery("");
                }}
              >
                <strong>{choice.label}</strong>
                <span>{choice.description}</span>
              </button>
            ))}
          </div>
          {choices.length === 0 && (
            <p className="muted small">
              No additional matching blocks. Saved project objects remain available in Project
              Library.
            </p>
          )}
        </div>
      )}
      {panels.length === 0 && (
        <div className="empty-state">
          <h2>
            {managedCommunicationArea ? `Preparing ${areaLabel}` : `No open blocks in ${areaLabel}`}
          </h2>
          <p>
            {managedCommunicationArea
              ? "The source-centered workspace opens automatically when this area is selected."
              : "Add an activity here, or open a saved result from Project Library. Closing a block never deletes its scientific object or draft settings."}
          </p>
        </div>
      )}
      {panels.length > 1 && (
        <nav className="stack-jump" aria-label={`${areaLabel} open blocks`}>
          {panels.map((panel) => (
            <button
              key={panel.id}
              className={panel.id === activePanelId ? "active" : ""}
              onClick={() => onActivate(panel.id)}
            >
              {panel.displayTitle || titleFor(panel.location, objects)}
            </button>
          ))}
        </nav>
      )}
      <div
        className={`stack-panels ${panels.some((panel) => panel.enlarged) ? "has-enlarged" : ""}`}
      >
        {panels.map((panel, index) => {
          const baseTitle = titleFor(panel.location, objects);
          const title = panel.displayTitle || baseTitle;
          const identity = identityFor(panel.location, objects, draftStatuses);
          return (
            <article
              key={panel.id}
              ref={(node) => {
                if (node) panelRefs.current.set(panel.id, node);
                else panelRefs.current.delete(panel.id);
              }}
              tabIndex={-1}
              className={`stack-panel ${activePanelId === panel.id ? "active" : ""} ${dragging === panel.id ? "dragging" : ""} ${panel.enlarged ? "enlarged" : ""}`}
              onFocus={(event) => {
                if (event.currentTarget === event.target) onActivate(panel.id);
              }}
              onClick={(event) => {
                const target = event.target as HTMLElement;
                if (!target.closest("button, input, select, textarea, a, form"))
                  onActivate(panel.id);
              }}
              onDragOver={(event) => {
                if (dragging) event.preventDefault();
              }}
              onDrop={(event) => {
                event.preventDefault();
                if (dragging) onMoveTo(dragging, index);
                setDragging("");
              }}
            >
              <header className="stack-panel-header">
                <button
                  className="stack-drag-handle"
                  draggable
                  aria-label={`Drag ${title} to reorder`}
                  title="Drag to reorder"
                  onClick={(event) => event.stopPropagation()}
                  onDragStart={(event: DragEvent<HTMLButtonElement>) => {
                    event.dataTransfer.effectAllowed = "move";
                    event.dataTransfer.setData("text/plain", panel.id);
                    setDragging(panel.id);
                  }}
                  onDragEnd={() => setDragging("")}
                >
                  ⠿
                </button>
                <span className={`panel-identity ${identity.tone}`}>
                  <span aria-hidden="true">{identity.icon}</span>
                  {identity.label}
                </span>
                {renaming === panel.id ? (
                  <form
                    className="panel-rename"
                    onSubmit={(event) => {
                      event.preventDefault();
                      onRename(
                        panel.id,
                        String(new FormData(event.currentTarget).get("title") ?? ""),
                      );
                      setRenaming("");
                    }}
                  >
                    <label className="sr-only" htmlFor={`rename-${panel.id}`}>
                      Display title
                    </label>
                    <input id={`rename-${panel.id}`} name="title" defaultValue={title} autoFocus />
                    <button className="button small" type="submit">
                      Save
                    </button>
                  </form>
                ) : (
                  <button
                    className="stack-panel-title"
                    aria-expanded={!panel.collapsed}
                    onClick={() => onCollapse(panel.id)}
                  >
                    {panel.collapsed ? "▸" : "▾"} {title}
                  </button>
                )}
                <div className="stack-panel-actions">
                  <button
                    aria-label={`Rename ${title}`}
                    title="Rename display title"
                    onClick={() => setRenaming(panel.id)}
                  >
                    ✎
                  </button>
                  <button
                    aria-label={`${panel.enlarged ? "Restore" : "Enlarge"} ${title}`}
                    aria-pressed={Boolean(panel.enlarged)}
                    title={panel.enlarged ? "Restore block size" : "Enlarge block in this Stack"}
                    onClick={() => onEnlarge(panel.id)}
                  >
                    {panel.enlarged ? "↙" : "↗"}
                  </button>
                  <button
                    aria-label={`Move ${title} up`}
                    title="Move up"
                    disabled={index === 0}
                    onClick={() => onMove(panel.id, -1)}
                  >
                    ↑
                  </button>
                  <button
                    aria-label={`Move ${title} down`}
                    title="Move down"
                    disabled={index === panels.length - 1}
                    onClick={() => onMove(panel.id, 1)}
                  >
                    ↓
                  </button>
                  {!(managedCommunicationArea && panel.location.kind === "activity") && (
                    <button
                      aria-label={`Close ${title} block`}
                      title="Close view; saved results and draft settings remain"
                      onClick={() => onRemove(panel.id)}
                    >
                      ×
                    </button>
                  )}
                </div>
              </header>
              {!panel.collapsed && (
                <div className="stack-panel-body">{renderLocation(panel.location)}</div>
              )}
            </article>
          );
        })}
      </div>
    </section>
  );
}

function identityFor(
  location: WorkspaceLocation,
  objects: ProjectObject[],
  drafts?: Partial<Record<ActivityId, string>>,
) {
  if (location.kind === "activity")
    return drafts?.[location.activityId] && drafts[location.activityId] !== "pristine"
      ? { icon: "●", label: `Draft settings · ${drafts[location.activityId]}`, tone: "draft" }
      : { icon: "＋", label: "New activity", tone: "draft" };
  if (location.kind === "catalog") return { icon: "＋", label: "Launcher", tone: "temporary" };
  if (location.kind === "explore") return { icon: "▤", label: "Working context", tone: "working" };
  if (location.kind === "variables")
    return { icon: "ƒ", label: "Working collection", tone: "working" };
  const object = objects.find((item) => item.id === location.objectId);
  return {
    icon: "◇",
    label:
      object?.status === "stale"
        ? "Saved result · stale"
        : object?.status === "prepared_demo"
          ? "Prepared demo result"
          : "Saved scientific result",
    tone: object?.status === "stale" ? "stale" : "saved",
  };
}

export function titleFor(location: WorkspaceLocation, objects: ProjectObject[]) {
  if (location.kind === "activity")
    return (
      activityRegistry.find((activity) => activity.id === location.activityId)?.title ??
      location.activityId
    );
  if (location.kind === "catalog") return "New analysis";
  if (location.kind === "variables") return "Working variables";
  if (location.kind === "explore") return "Data workspace";
  return objects.find((object) => object.id === location.objectId)?.name ?? "Project view";
}
