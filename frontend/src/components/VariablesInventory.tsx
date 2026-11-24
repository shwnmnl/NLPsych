import { useMemo, useState } from "react";
import type { ProjectObject } from "../types/contracts";

export function VariablesInventory({
  objects,
  onOpen,
}: {
  objects: ProjectObject[];
  onOpen: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const variables = useMemo(
    () => objects.filter((item) => item.kind === "variable" || item.kind === "derived_variable"),
    [objects],
  );
  const visible = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return variables.filter(
      (item) =>
        !needle ||
        `${item.name} ${item.description} ${item.status} ${item.id} ${item.search_text}`
          .toLowerCase()
          .includes(needle),
    );
  }, [variables, query]);
  return (
    <section aria-labelledby="variables-title">
      <div className="focus-heading">
        <div>
          <p className="eyebrow">Project / collection</p>
          <h1 id="variables-title">Variables</h1>
          <p>
            A bounded inventory of source and derived variables. Stable object IDs and lineage
            remain available.
          </p>
        </div>
        <span className="badge">{variables.length} variables</span>
      </div>
      <label className="catalog-search">
        <span>Search variables</span>
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Name, type, lineage, or ID…"
        />
      </label>
      <div className="card variable-inventory">
        <div className="variable-inventory-head">
          <span>{visible.length} shown</span>
          <span>
            Source {variables.filter((item) => item.kind === "variable").length} · Derived{" "}
            {variables.filter((item) => item.kind === "derived_variable").length}
          </span>
        </div>
        <div className="variable-list">
          {visible.map((item) => (
            <button key={item.id} onClick={() => onOpen(item.id)}>
              <span className={`variable-kind ${item.kind}`}>
                {item.kind === "variable" ? "Source" : "Derived"}
              </span>
              <span>
                <strong>{item.name}</strong>
                <small>{item.description || "No description"}</small>
                <code>{item.id}</code>
              </span>
              <span className="variable-meta">
                {item.status}
                <br />
                rev {item.revision}
                {item.parent_id ? (
                  <>
                    <br />
                    from {item.parent_id}
                  </>
                ) : null}
              </span>
            </button>
          ))}
        </div>
        {!visible.length && <div className="empty-state compact">No matching variables</div>}
      </div>
    </section>
  );
}
