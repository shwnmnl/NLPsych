import { useEffect, useState } from "react";
import type { ProjectObject } from "../types/contracts";
import type { ActivityId, ResearchArea, StackArea, WorkspaceLocation } from "../workspace/types";
import { areaDefinitions, areaForObject } from "../workspace/areas";
import { AreaContents, listRows } from "./AreaWorkspace";

interface Props {
  objects: ProjectObject[];
  activeArea: ResearchArea;
  /** The result each area last showed, highlighted in its list. */
  activeLocations: Partial<Record<StackArea, WorkspaceLocation>>;
  staticMode: boolean;
  draftStatuses?: Partial<Record<ActivityId, string>>;
  runningActivities: Set<ActivityId>;
  defaultObjectId: string;
  onArea: (area: ResearchArea) => void;
  onOpen: (area: StackArea, location: WorkspaceLocation) => void;
  onNewAnalysis: () => void;
  mobileOpen: boolean;
}

/** Research areas, each dropping down to the work it holds. The open area is always expanded. */
export function ProjectBrowser({
  objects,
  activeArea,
  activeLocations,
  staticMode,
  draftStatuses,
  runningActivities,
  defaultObjectId,
  onArea,
  onOpen,
  onNewAnalysis,
  mobileOpen,
}: Props) {
  const [expanded, setExpanded] = useState<Set<ResearchArea>>(() => new Set([activeArea]));
  useEffect(() => setExpanded((current) => new Set(current).add(activeArea)), [activeArea]);
  const areaObjects = (area: ResearchArea) =>
    objects.filter((object) => areaForObject(object) === area);
  return (
    <nav
      className={`browser area-browser ${mobileOpen ? "mobile-open" : ""}`}
      aria-label="Research areas"
    >
      <button className="sidebar-new-analysis" onClick={onNewAnalysis}>
        <span aria-hidden="true">＋</span>
        <span>
          <strong>New analysis</strong>
          <small>Score, model, map, report…</small>
        </span>
      </button>
      <div className="area-list">
        {areaDefinitions.map((area) => {
          const stackArea = area.id === "library" ? null : (area.id as StackArea);
          const open = Boolean(stackArea) && expanded.has(area.id);
          const count =
            stackArea && stackArea !== "working-data" ? listRows(areaObjects(stackArea)).length : 0;
          return (
            <div key={area.id} className={`area-section ${open ? "open" : ""}`}>
              <div className="area-row">
                <button
                  className={`area-link ${activeArea === area.id ? "active" : ""}`}
                  onClick={() => onArea(area.id)}
                  aria-current={activeArea === area.id ? "page" : undefined}
                >
                  <span className="area-icon" aria-hidden="true">
                    {area.icon}
                  </span>
                  <span>
                    <strong>{area.label}</strong>
                    {!open && <small>{area.description}</small>}
                  </span>
                  {!open && count > 0 && <b title={`${count} saved`}>{count}</b>}
                </button>
                {stackArea && (
                  <button
                    className="area-toggle"
                    aria-expanded={open}
                    aria-label={`${open ? "Collapse" : "Expand"} ${area.label}`}
                    onClick={() =>
                      setExpanded((current) => {
                        const next = new Set(current);
                        if (next.has(area.id)) next.delete(area.id);
                        else next.add(area.id);
                        return next;
                      })
                    }
                  >
                    <span aria-hidden="true">{open ? "▾" : "▸"}</span>
                  </button>
                )}
              </div>
              {open && stackArea && (
                <AreaContents
                  area={stackArea}
                  objects={areaObjects(stackArea)}
                  active={activeLocations[stackArea]}
                  staticMode={staticMode}
                  draftStatuses={draftStatuses}
                  runningActivities={runningActivities}
                  defaultObjectId={defaultObjectId}
                  onOpen={(location) => onOpen(stackArea, location)}
                />
              )}
            </div>
          );
        })}
      </div>
    </nav>
  );
}
