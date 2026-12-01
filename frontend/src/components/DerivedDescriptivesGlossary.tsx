import type { DatasetReview } from "../types/contracts";

export function DerivedDescriptivesGlossary({
  review,
}: {
  review: DatasetReview | null | undefined;
}) {
  const rows = review?.derived_descriptives ?? [];

  return (
    <section className="pane derived-descriptives" aria-labelledby="derived-descriptives-title">
      <div className="pane-head">
        <div>
          <h3 id="derived-descriptives-title">Derived text descriptives</h3>
          <p>Variables NLPsych calculated from uploaded text</p>
        </div>
        <span className="chip">{rows.length}</span>
      </div>
      {rows.length ? (
        <div
          className="derived-descriptives-scroll"
          tabIndex={0}
          aria-label="Scrollable derived text descriptive definitions"
        >
          <table className="derived-descriptives-table">
            <thead>
              <tr>
                <th>Variable</th>
                <th>Full name and explanation</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.variable}>
                  <td>
                    <code>{row.variable}</code>
                  </td>
                  <td>
                    <strong>{row.full_name}</strong>
                    <small>{row.category}</small>
                    <span>{row.explanation}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="derived-descriptives-empty">
          No text-derived descriptive variables are currently available.
        </p>
      )}
    </section>
  );
}
