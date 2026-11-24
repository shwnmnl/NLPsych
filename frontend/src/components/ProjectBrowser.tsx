import type { ProjectObject } from "../types/contracts";
import type { AreaStacksState, ResearchArea, StackArea } from "../workspace/types";
import { areaDefinitions } from "../workspace/areas";
import { titleFor } from "./StackWorkspace";

interface Props {
  objects: ProjectObject[];
  activeArea: ResearchArea;
  stacks: AreaStacksState["stacks"];
  onArea: (area: ResearchArea) => void;
  onPanel: (area: StackArea, id: string) => void;
  onNewAnalysis: () => void;
  mobileOpen: boolean;
}

export function ProjectBrowser({
  objects,
  activeArea,
  stacks,
  onArea,
  onPanel,
  onNewAnalysis,
  mobileOpen,
}: Props) {
  const visiblePanels = (area: StackArea) =>
    stacks[area].panels.filter((panel) => panel.location.kind !== "catalog");
  const openAreas = areaDefinitions
    .flatMap((area) => (area.id === "library" ? [] : [{ ...area, id: area.id as StackArea }]))
    .filter((area) => visiblePanels(area.id).length > 0);
  return (
    <nav
      className={`browser area-browser ${mobileOpen ? "mobile-open" : ""}`}
      aria-label="Research areas"
    >
      <div className="browser-heading">
        <strong>Research areas</strong>
        <span className="chip">Stack</span>
      </div>
      <button className="sidebar-new-analysis" onClick={onNewAnalysis}>
        <span aria-hidden="true">＋</span>
        <span>
          <strong>New analysis</strong>
          <small>Choose a canonical activity</small>
        </span>
      </button>
      <div className="area-list">
        {areaDefinitions.map((area) => (
          <button
            key={area.id}
            className={`area-link ${activeArea === area.id ? "active" : ""}`}
            onClick={() => onArea(area.id)}
            aria-current={activeArea === area.id ? "page" : undefined}
          >
            <span className="area-icon" aria-hidden="true">
              {area.icon}
            </span>
            <span>
              <strong>{area.label}</strong>
              <small>{area.description}</small>
            </span>
            {area.id !== "library" && <b>{visiblePanels(area.id as StackArea).length || ""}</b>}
          </button>
        ))}
      </div>
      {openAreas.length > 0 && (
        <section className="open-blocks global-open-blocks" aria-labelledby="open-blocks-title">
          <div id="open-blocks-title" className="nav-head">
            Open blocks{" "}
            <span>
              {openAreas.reduce((total, area) => total + visiblePanels(area.id).length, 0)}
            </span>
          </div>
          {openAreas.map((area) => (
            <div className="open-block-group" key={area.id}>
              <button className="open-block-area" onClick={() => onArea(area.id)}>
                {area.label}
                <span>{visiblePanels(area.id).length}</span>
              </button>
              {visiblePanels(area.id).map((panel) => (
                <button
                  key={panel.id}
                  className={
                    activeArea === area.id && panel.id === stacks[area.id].activePanelId
                      ? "active"
                      : ""
                  }
                  onClick={() => onPanel(area.id, panel.id)}
                  aria-current={
                    activeArea === area.id && panel.id === stacks[area.id].activePanelId
                      ? "true"
                      : undefined
                  }
                >
                  <span aria-hidden="true">{panel.collapsed ? "▸" : "▾"}</span>
                  <span>{panel.displayTitle || titleFor(panel.location, objects)}</span>
                </button>
              ))}
            </div>
          ))}
        </section>
      )}
      <div className="browser-note">
        <strong>Workspace state</strong>
        <br />
        Block layout and compatible drafts stay local between exports and travel with the next
        `.nlpsych` project archive.
      </div>
    </nav>
  );
}
