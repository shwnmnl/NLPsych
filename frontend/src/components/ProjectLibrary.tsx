import { useMemo, useState } from "react";
import type { DataSource } from "../services/dataSource";
import type { ObjectImpactResponse, ObjectKind, ProjectObject } from "../types/contracts";
import { areaDefinitions, areaForObject } from "../workspace/areas";

const kindLabels: Partial<Record<ObjectKind, string>> = {
  dataset: "Data",
  variable: "Variables",
  text_field: "Text fields",
  scale_spec: "Scales",
  derived_variable: "Derived variables",
  representation: "Representations",
  projection: "Projections",
  structure: "Topic structure",
  model_result: "Analysis results",
  figure: "Figures",
  report: "Reports",
};

function searchText(object: ProjectObject) {
  return `${object.name} ${object.description} ${object.kind} ${object.analysis_type ?? ""} ${object.search_text ?? ""} ${object.id}`.toLowerCase();
}

export function ProjectLibrary({
  objects,
  source,
  revision,
  onOpen,
  onChanged,
}: {
  objects: ProjectObject[];
  source: DataSource;
  revision: number;
  onOpen: (id: string) => void;
  onChanged: () => Promise<void>;
}) {
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("all");
  const [status, setStatus] = useState("all");
  const [showArchived, setShowArchived] = useState(false);
  const [impact, setImpact] = useState<ObjectImpactResponse>();
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const [rename, setRename] = useState("");
  const [confirmed, setConfirmed] = useState(false);
  const { roots, children, visibleIds } = useMemo(() => {
    const byId = new Map(objects.map((object) => [object.id, object]));
    const parentById = new Map<string, string>();
    const childMap = new Map<string, ProjectObject[]>();
    for (const object of objects) {
      const parent =
        object.parent_id && byId.has(object.parent_id)
          ? object.parent_id
          : object.parent_ids.find((id) => byId.has(id));
      if (parent) parentById.set(object.id, parent);
    }
    const rootId = (id: string) => {
      const visited = new Set<string>();
      let current = id;
      while (parentById.has(current) && !visited.has(current)) {
        visited.add(current);
        current = parentById.get(current)!;
      }
      return current;
    };
    const rootRows = objects.filter((object) => rootId(object.id) === object.id);
    for (const object of objects) {
      const root = rootId(object.id);
      if (root !== object.id) childMap.set(root, [...(childMap.get(root) ?? []), object]);
    }
    const needle = query.trim().toLowerCase();
    const archivedVisible = showArchived || status === "archived" || Boolean(needle);
    const matching = new Set(
      objects
        .filter(
          (object) =>
            (archivedVisible || object.status !== "archived") &&
            (kind === "all" || object.kind === kind) &&
            (status === "all" || object.status === status) &&
            (!needle || searchText(object).includes(needle)),
        )
        .map((object) => object.id),
    );
    const visible = new Set(matching);
    for (const id of matching) visible.add(rootId(id));
    return {
      roots: rootRows.filter(
        (object) =>
          visible.has(object.id) ||
          (childMap.get(object.id) ?? []).some((child) => visible.has(child.id)),
      ),
      children: childMap,
      visibleIds: visible,
    };
  }, [objects, query, kind, status, showArchived]);
  const statuses = [...new Set(objects.map((object) => object.status))];
  const kinds = [...new Set(objects.map((object) => object.kind))];

  async function manage(object: ProjectObject) {
    setBusy("inspect");
    setMessage("");
    setConfirmed(false);
    setRename(object.name);
    try {
      setImpact((await source.inspectObjectImpact(object.id)) ?? undefined);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  async function mutate(label: string, operation: () => Promise<void>) {
    setBusy(label);
    setMessage("");
    try {
      await operation();
      await onChanged();
      setImpact(undefined);
      setConfirmed(false);
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy("");
    }
  }
  function rowActions(object: ProjectObject) {
    const area = areaDefinitions.find((item) => item.id === areaForObject(object))!;
    return (
      <div className="library-object-actions">
        <button
          aria-label={`Open ${object.name} in ${area.label}`}
          className="button small"
          disabled={object.status === "archived"}
          title={
            object.status === "archived"
              ? "Restore this object before opening it in a Stack."
              : undefined
          }
          onClick={() => onOpen(object.id)}
        >
          Open in {area.label}
        </button>
        {source.mode === "local" && (
          <button
            aria-label={`Manage ${object.name}`}
            className="button small"
            onClick={() => void manage(object)}
          >
            Manage
          </button>
        )}
      </div>
    );
  }
  return (
    <section className="project-library" aria-labelledby="library-title">
      <header className="library-header">
        <div>
          <p className="eyebrow">Canonical saved inventory</p>
          <h1 id="library-title">Project Library</h1>
          <p>
            Manage saved object visibility and identity here. Stack display titles remain
            presentation-only and Close block never changes a scientific object.
          </p>
        </div>
        <span className="chip">{objects.length} records</span>
      </header>
      <div className="library-filters">
        <label>
          Search project
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Name, method, variable, source…"
          />
        </label>
        <label>
          Type
          <select value={kind} onChange={(event) => setKind(event.target.value)}>
            <option value="all">All types</option>
            {kinds.map((value) => (
              <option key={value} value={value}>
                {kindLabels[value] ?? value.replaceAll("_", " ")}
              </option>
            ))}
          </select>
        </label>
        <label>
          Status
          <select value={status} onChange={(event) => setStatus(event.target.value)}>
            <option value="all">All statuses</option>
            {statuses.map((value) => (
              <option key={value}>{value}</option>
            ))}
          </select>
        </label>
        <label className="check library-archive-toggle">
          <input
            type="checkbox"
            checked={showArchived}
            onChange={(event) => setShowArchived(event.target.checked)}
          />
          Show archived
        </label>
      </div>
      {impact && (
        <section
          className="card object-management"
          role="dialog"
          aria-labelledby="object-management-title"
        >
          <div className="section-heading">
            <div>
              <p className="overline">Persistent object management</p>
              <h2 id="object-management-title">{impact.object.name}</h2>
              <code>{impact.object.id}</code>
            </div>
            <button className="button small" onClick={() => setImpact(undefined)}>
              Close management
            </button>
          </div>
          <p>{impact.integrity_note}</p>
          <div className="management-operations">
            <section>
              <h3>Archive / restore</h3>
              <p>
                Hides this result from normal workflows and active Stacks without deleting its
                scientific content.
              </p>
              <button
                className="button"
                disabled={!impact.can_archive || Boolean(busy)}
                onClick={() =>
                  void mutate("archive", () =>
                    source.setObjectArchived(impact.object.id, !impact.archived, revision),
                  )
                }
              >
                {impact.archived ? "Restore saved object" : "Archive saved object"}
              </button>
            </section>
            <section>
              <h3>Scientific object name</h3>
              <p>This changes the saved object name, not any custom Stack block title.</p>
              <label>
                Saved object name
                <input
                  value={rename}
                  disabled={!impact.can_rename}
                  onChange={(event) => setRename(event.target.value)}
                />
              </label>
              <button
                className="button"
                disabled={
                  !impact.can_rename ||
                  !rename.trim() ||
                  rename.trim() === impact.object.name ||
                  Boolean(busy)
                }
                onClick={() =>
                  void mutate("rename", () =>
                    source.renameObject(impact.object.id, rename, revision),
                  )
                }
              >
                Rename saved object
              </button>
            </section>
          </div>
          {(impact.dependents.length > 0 || impact.affected.length > 0) && (
            <div className="management-impact">
              <h3>Dependency and impact inspection</h3>
              {impact.dependents.map((item) => (
                <div className="impact-row blocking" key={`${item.id}:${item.relationship}`}>
                  <strong>{item.name}</strong>
                  <span>
                    {item.kind.replaceAll("_", " ")} · {item.relationship}
                  </span>
                </div>
              ))}
              {impact.affected.map((item) => (
                <div className="impact-row" key={`${item.id}:${item.relationship}`}>
                  <strong>{item.name}</strong>
                  <span>
                    {item.kind.replaceAll("_", " ")} · {item.relationship}
                  </span>
                </div>
              ))}
            </div>
          )}
          {impact.blockers.map((blocker) => (
            <div className="inline-note warning" key={blocker}>
              {blocker}
            </div>
          ))}
          <section className="management-danger">
            <h3>
              {impact.delete_operation === "remove_derived_variable"
                ? "Remove derived variable"
                : "Delete result"}
            </h3>
            <p>
              {impact.delete_operation === "remove_derived_variable"
                ? "Removes this working variable only when no derived variable, analysis, scale or predictor configuration refers to it."
                : "Permanently removes this saved result and its embedded artifacts. It never cascades to dependents."}
            </p>
            <label className="check">
              <input
                type="checkbox"
                checked={confirmed}
                disabled={!impact.can_delete}
                onChange={(event) => setConfirmed(event.target.checked)}
              />
              I reviewed the listed impact and understand this cannot be undone from the active
              project.
            </label>
            <button
              className="button danger"
              disabled={!impact.can_delete || !confirmed || Boolean(busy)}
              onClick={() =>
                void mutate("delete", () => source.deleteObject(impact.object.id, revision))
              }
            >
              {impact.delete_operation === "remove_derived_variable"
                ? "Remove derived variable"
                : "Delete result permanently"}
            </button>
          </section>
        </section>
      )}
      {message && (
        <div className="inline-note error" role="alert">
          {message}
        </div>
      )}
      {busy === "inspect" && (
        <p className="status" role="status">
          Inspecting authoritative dependencies…
        </p>
      )}
      <div className="library-groups">
        {roots.map((root) => {
          const nested = (children.get(root.id) ?? []).filter((child) => visibleIds.has(child.id));
          const area = areaDefinitions.find((item) => item.id === areaForObject(root))!;
          return (
            <details key={root.id} className="library-parent" open={query ? true : undefined}>
              <summary>
                <span className="library-kind" aria-hidden="true">
                  {area.icon}
                </span>
                <span>
                  <strong>{root.name}</strong>
                  <small>
                    {kindLabels[root.kind] ?? root.kind.replaceAll("_", " ")} · {root.status} ·{" "}
                    {area.label}
                  </small>
                </span>
                <span className={`object-status ${root.status}`}>
                  {root.status.replaceAll("_", " ")}
                </span>
                <b>
                  {nested.length ? `${nested.length} child${nested.length === 1 ? "" : "ren"}` : ""}
                </b>
              </summary>
              {rowActions(root)}
              {nested.length > 0 && (
                <div className="library-children">
                  {nested.map((child) => (
                    <div className="library-child" key={child.id}>
                      <div>
                        <span aria-hidden="true">↳</span>
                        <span>
                          <strong>{child.name}</strong>
                          <small>
                            {child.analysis_type?.replaceAll("_", " ") ||
                              child.kind.replaceAll("_", " ")}{" "}
                            · {child.status}
                          </small>
                        </span>
                        <span className={`object-status ${child.status}`}>
                          {child.status.replaceAll("_", " ")}
                        </span>
                      </div>
                      {rowActions(child)}
                    </div>
                  ))}
                </div>
              )}
            </details>
          );
        })}
      </div>
      {roots.length === 0 && (
        <div className="empty-state">
          <h2>No matching project objects</h2>
          <p>
            Clear a filter, show archived objects, or search for a result by scientific name, type
            or source.
          </p>
        </div>
      )}
      <div className="inline-note">
        <strong>Operation boundaries:</strong> Close block changes only the workspace. Archive is
        reversible. Delete result and Remove derived variable are distinct, dependency-checked and
        irreversible.
      </div>
    </section>
  );
}
