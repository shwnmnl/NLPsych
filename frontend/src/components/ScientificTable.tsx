import type { ObjectDetailResponse, Scalar } from "../types/contracts";

const display = (value: Scalar) =>
  value === null || value === ""
    ? "—"
    : typeof value === "number" && !Number.isInteger(value)
      ? value.toFixed(3)
      : String(value);

export function ScientificTable({
  name,
  table,
}: {
  name: string;
  table: ObjectDetailResponse["view"]["tables"][string];
}) {
  const availableColumns = Array.from(new Set(table.records.flatMap((row) => Object.keys(row))));
  const columns = availableColumns.slice(0, 12);
  const visibleRows = table.records.slice(0, 20);
  const rowAccounting = `${visibleRows.length} visible of ${table.records.length} loaded · ${table.rows} total row${table.rows === 1 ? "" : "s"}`;
  const columnAccounting = `${columns.length} visible of ${availableColumns.length} available column${availableColumns.length === 1 ? "" : "s"}`;
  return (
    <section className="card scientific-table-card">
      <div className="viewer-card-head">
        <div>
          <p className="overline">Saved table</p>
          <h2>{name.replaceAll("_", " ")}</h2>
        </div>
        <span className="chip">Bounded preview</span>
      </div>
      <p className="table-accounting">
        {rowAccounting}
        <span aria-hidden="true"> · </span>
        {columnAccounting}
      </p>
      {visibleRows.length ? (
        <div className="table-scroll">
          <table className="scientific-table">
            <thead>
              <tr>
                {columns.map((column) => (
                  <th key={column}>{column.replaceAll("_", " ")}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row, index) => (
                <tr key={index}>
                  {columns.map((column) => (
                    <td key={column}>{display(row[column])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="muted">The saved table has no displayable rows.</p>
      )}
      {(visibleRows.length < table.records.length ||
        table.truncated ||
        columns.length < availableColumns.length) && (
        <p className="muted small">
          This initial preview is intentionally bounded. Full records remain in the exported project
          archive.
        </p>
      )}
    </section>
  );
}
