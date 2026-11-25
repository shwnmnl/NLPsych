import type { ProjectObject } from "../types/contracts";
import type { ResearchArea } from "../workspace/types";
import { areaDefinitions, areaForObject } from "../workspace/areas";
import { listRows } from "./AreaWorkspace";

interface Props {
  objects: ProjectObject[];
  activeArea: ResearchArea;
  onArea: (area: ResearchArea) => void;
  onNewAnalysis: () => void;
  mobileOpen: boolean;
}

export function ProjectBrowser({ objects, activeArea, onArea, onNewAnalysis, mobileOpen }: Props) {
  const count = (area: ResearchArea) =>
    area === "library" || area === "working-data"
      ? 0
      : listRows(objects.filter((object) => areaForObject(object) === area)).length;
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
            {count(area.id) > 0 && <b title={`${count(area.id)} saved`}>{count(area.id)}</b>}
          </button>
        ))}
      </div>
    </nav>
  );
}
