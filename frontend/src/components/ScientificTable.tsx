import type { ObjectDetailResponse } from "../types/contracts";
import { cellText, humanize, tableTitle } from "./labels";

const MAX_COLUMNS = 12;
const MAX_ROWS = 20;

export function ScientificTable({
  name,
  table,
}: {
  name: string;
  table: ObjectDetailResponse["view"]["tables"][string];
}) {
  const availableColumns = Array.from(new Set(table.records.flatMap((row) => Object.keys(row))));
  // A 0, 1, 2… index carries no information; a named index (items, topics) is kept.
  const plainIndex =
    availableColumns.includes("index") &&
    table.records.every((row, position) => row.index === position);
  const shownColumns = availableColumns.filter((column) => !(plainIndex && column === "index"));
  const columns = shownColumns.slice(0, MAX_COLUMNS);
  const visibleRows = table.records.slice(0, MAX_ROWS);
  const hiddenRows = table.rows - visibleRows.length;
  const hiddenColumns = shownColumns.length - columns.length;
  return (
    <section className="card scientific-table-card">
      <div className="viewer-card-head">
        <h2>{tableTitle(name)}</h2>
      </div>
      {visibleRows.length ? (
        <div className="table-scroll">
          <table className="scientific-table">
            <thead>
              <tr>
                {columns.map((column) => (
                  <th key={column}>{column === "index" ? "" : humanize(column)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row, index) => (
                <tr key={index}>
                  {columns.map((column) => (
                    <td key={column}>{cellText(column, row[column])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="muted">This table is empty.</p>
      )}
      {(hiddenRows > 0 || hiddenColumns > 0 || table.truncated) && (
        <p className="table-accounting">
          Showing {visibleRows.length} of {table.rows} rows
          {hiddenColumns > 0 ? ` and ${columns.length} of ${shownColumns.length} columns` : ""}. The
          project file has the full table.
        </p>
      )}
    </section>
  );
}
