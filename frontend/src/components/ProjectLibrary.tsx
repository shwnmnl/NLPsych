import { useMemo, useState } from "react";
import { humanize } from "./labels";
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
  const groups = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const archivedVisible = showArchived || status === "archived" || Boolean(needle);
    const matching = objects.filter(
      (object) =>
        (archivedVisible || object.status !== "archived") &&
        (kind === "all" || object.kind === kind) &&
        (status === "all" || object.status === status) &&
        (!needle || searchText(object).includes(needle)),
    );
    // One list per research area, newest first (the project lists objects oldest first).
    // Results first; the (often long) list of data columns comes last.
    return [...areaDefinitions.filter((area) => area.id !== "working-data"), areaDefinitions[0]]
      .filter((area) => area.id !== "library")
      .map((area) => ({
        area,
        items: matching.filter((object) => areaForObject(object) === area.id).reverse(),
      }))
      .filter((group) => group.items.length > 0);
  }, [objects, query, kind, status, showArchived]);
  const byId = useMemo(() => new Map(objects.map((object) => [object.id, object])), [objects]);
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
          <p className="eyebrow">Everything saved in this project</p>
          <h1 id="library-title">Project Library</h1>
          <p>
            Find, rename, archive or delete saved results. Closing a panel only hides it; it never
            deletes anything.
          </p>
        </div>
        <span className="chip">{objects.length} saved items</span>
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
              <p>Hides this result from lists and open panels without deleting it.</p>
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
              <h3>Name</h3>
              <p>Renames the saved result everywhere it appears.</p>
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
          Checking what depends on this…
        </p>
      )}
      <div className="library-groups">
        {groups.map(({ area, items }) => (
          <section key={area.id} className="library-group" aria-label={area.label}>
            <h2>
              <span className="library-kind" aria-hidden="true">
                {area.icon}
              </span>
              {area.label}
              <small>{items.length}</small>
            </h2>
            <ul>
              {items.map((object) => {
                const parent = [object.parent_id, ...object.parent_ids]
                  .map((id) => (id ? byId.get(id) : undefined))
                  .find((candidate) => candidate && candidate.kind !== "dataset");
                const quiet = ["saved", "source", "derived"].includes(object.status);
                return (
                  <li className="library-row" key={object.id}>
                    <span>
                      <strong>{object.name}</strong>
                      <small>
                        {humanize(object.analysis_type || object.kind)}
                        {parent ? ` · from ${parent.name}` : ""}
                      </small>
                    </span>
                    {!quiet && (
                      <span className={`object-status ${object.status}`}>
                        {humanize(object.status)}
                      </span>
                    )}
                    {rowActions(object)}
                  </li>
                );
              })}
            </ul>
          </section>
        ))}
      </div>
      {groups.length === 0 && (
        <div className="empty-state">
          <h2>Nothing matches</h2>
          <p>Clear a filter, show archived results, or search by name, type or source.</p>
        </div>
      )}
      <div className="inline-note">
        Closing a panel only hides it. Archiving can be undone. Deleting a result or removing a
        variable is permanent, and NLPsych first checks what depends on it.
      </div>
    </section>
  );
}
