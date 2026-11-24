import { useEffect, useMemo, useRef } from "react";
import type { Observation } from "../types/contracts";

export function DataTable({
  observations,
  selectedId,
  textField = "",
  participantField = "",
  compact = false,
  sortBy,
  sortDirection,
  loading,
  hasMore,
  onSelect,
  onSort,
  onLoadMore,
}: {
  observations: Observation[];
  selectedId: string;
  textField?: string;
  participantField?: string | null;
  compact?: boolean;
  sortBy: string;
  sortDirection: "asc" | "desc";
  loading: boolean;
  hasMore: boolean;
  onSelect: (id: string) => void;
  onSort: (field: string) => void;
  onLoadMore: () => void;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const selectedRef = useRef<HTMLTableRowElement>(null);
  const selectedButtonRef = useRef<HTMLButtonElement>(null);
  const lastFocusedId = useRef(selectedId);
  const metadataFields = useMemo(
    () => [...new Set(observations.flatMap((item) => Object.keys(item.metadata)))],
    [observations],
  );
  const textFields = useMemo(
    () => [...new Set(observations.flatMap((item) => Object.keys(item.texts)))],
    [observations],
  );
  useEffect(() => {
    if (!compact) return;
    const wrap = wrapRef.current;
    const row = selectedRef.current;
    const button = selectedButtonRef.current;
    if (lastFocusedId.current === selectedId || !wrap || !row) return;
    lastFocusedId.current = selectedId;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    const visibleTop = wrap.scrollTop;
    const visibleBottom = visibleTop + wrap.clientHeight;
    if (top < visibleTop) wrap.scrollTop = Math.max(0, top - 12);
    else if (bottom > visibleBottom) wrap.scrollTop = Math.max(0, bottom - wrap.clientHeight + 12);
    button?.focus({ preventScroll: true });
  }, [compact, observations, selectedId]);
  function sortLabel(field: string) {
    return sortBy === field ? (sortDirection === "asc" ? "ascending" : "descending") : "none";
  }
  function heading(field: string) {
    return field.replaceAll("_", " ");
  }
  if (compact)
    return (
      <div
        ref={wrapRef}
        className="table-wrap compact-observation-wrap"
        tabIndex={0}
        aria-label="Scrollable participant and text table"
        onScroll={(event) => {
          const target = event.currentTarget;
          if (
            hasMore &&
            !loading &&
            target.scrollHeight - target.scrollTop - target.clientHeight < 120
          )
            onLoadMore();
        }}
      >
        <table className="data-table compact-observation-table">
          <thead>
            <tr>
              <th
                aria-sort={
                  participantField
                    ? sortLabel(participantField)
                    : sortBy
                      ? "none"
                      : sortDirection === "asc"
                        ? "ascending"
                        : "descending"
                }
              >
                <button className="table-sort" onClick={() => onSort(participantField || "")}>
                  {participantField ? heading(participantField) : "Observation"}{" "}
                  <span aria-hidden="true">
                    {sortBy === (participantField || "")
                      ? sortDirection === "asc"
                        ? "↑"
                        : "↓"
                      : "↕"}
                  </span>
                </button>
              </th>
              {textField && (
                <th aria-sort={sortLabel(textField)}>
                  <button className="table-sort" onClick={() => onSort(textField)}>
                    {heading(textField)}{" "}
                    <span aria-hidden="true">
                      {sortBy === textField ? (sortDirection === "asc" ? "↑" : "↓") : "↕"}
                    </span>
                  </button>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {observations.map((item) => (
              <tr
                key={item.id}
                ref={item.id === selectedId ? selectedRef : undefined}
                className={item.id === selectedId ? "active" : ""}
              >
                <td>
                  <button
                    ref={item.id === selectedId ? selectedButtonRef : undefined}
                    onClick={() => onSelect(item.id)}
                    aria-label={`Select observation ${item.source_index}`}
                    aria-pressed={item.id === selectedId}
                  >
                    {participantField
                      ? String(item.metadata[participantField] ?? item.source_index)
                      : item.source_index}
                  </button>
                </td>
                {textField && <td>{item.texts[textField] || "—"}</td>}
              </tr>
            ))}
          </tbody>
        </table>
        <div className="table-load-status" role="status">
          {loading
            ? "Loading observations…"
            : hasMore
              ? "Scroll for more observations"
              : `${observations.length} observations loaded`}
        </div>
      </div>
    );
  return (
    <div
      className="table-wrap full-dataframe-wrap"
      tabIndex={0}
      aria-label="Scrollable working dataframe"
      onScroll={(event) => {
        const target = event.currentTarget;
        if (
          hasMore &&
          !loading &&
          target.scrollHeight - target.scrollTop - target.clientHeight < 120
        )
          onLoadMore();
      }}
    >
      <table className="data-table full-dataframe-table">
        <thead>
          <tr>
            <th aria-sort={sortBy ? "none" : sortDirection === "asc" ? "ascending" : "descending"}>
              <button className="table-sort" onClick={() => onSort("")}>
                Row identity{" "}
                <span aria-hidden="true">
                  {!sortBy ? (sortDirection === "asc" ? "↑" : "↓") : "↕"}
                </span>
              </button>
            </th>
            {metadataFields.map((field) => (
              <th key={field} aria-sort={sortLabel(field)}>
                <button className="table-sort" onClick={() => onSort(field)}>
                  {heading(field)}{" "}
                  <span aria-hidden="true">
                    {sortBy === field ? (sortDirection === "asc" ? "↑" : "↓") : "↕"}
                  </span>
                </button>
              </th>
            ))}
            {textFields.map((field) => (
              <th key={field} aria-sort={sortLabel(field)}>
                <button className="table-sort" onClick={() => onSort(field)}>
                  {heading(field)}{" "}
                  <span aria-hidden="true">
                    {sortBy === field ? (sortDirection === "asc" ? "↑" : "↓") : "↕"}
                  </span>
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {observations.map((item) => (
            <tr
              key={item.id}
              ref={item.id === selectedId ? selectedRef : undefined}
              className={item.id === selectedId ? "active" : ""}
            >
              <td>
                <button
                  onClick={() => onSelect(item.id)}
                  aria-label={`Select working-data row ${item.source_index}`}
                  aria-pressed={item.id === selectedId}
                >
                  {item.source_index}
                </button>
              </td>
              {metadataFields.map((field) => (
                <td key={field}>{String(item.metadata[field] ?? "—")}</td>
              ))}
              {textFields.map((field) => (
                <td className="dataframe-text-cell" key={field}>
                  {item.texts[field] || "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="table-load-status" role="status">
        {loading
          ? "Loading observations…"
          : hasMore
            ? "Scroll for more observations"
            : `${observations.length} observations loaded`}
      </div>
    </div>
  );
}
