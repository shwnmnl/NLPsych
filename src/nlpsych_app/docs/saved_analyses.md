# Project workspace and project files

The Project workspace gathers the parts of a research session that need to be found
and reused later: working variables, saved results, comparisons, notes, and a
portable project file. Analytical work still happens in Data, Measures, Language,
Structure, and Modeling.

## Working variables

**Working variables** lists uploaded columns and applied derived variables together.
Search by name or filter by source and kind. Inspecting a variable shows its inputs,
definition, and the saved results that depend on it. Questionnaire scores, factor
scores, linguistic variables, and topic assignments become ordinary columns in the
canonical working dataframe, so Modeling can use them as outcomes or predictors.

Removing a derived variable leaves uploaded data intact. Results that depend on the
removed variable are marked stale instead of being silently rewritten.

## Saved results

A saved result contains its name, analysis type, inputs, settings, structured
results, tables, diagnostics, figures, provenance, creation time, and dependency
links. Representations can be parents of projections, topic solutions, and predictor
blocks. Stability audits depend on a reference discovery solution.

Open a result to:

- Rename it and add a clearly labeled researcher-authored note.
- Include or exclude it from reports.
- Inspect tables, figures, diagnostics, provenance, and dependencies.
- Export its recorded configuration.
- Duplicate the configuration as a draft for a new run.
- Open the workspace that created it.
- Delete it when it is no longer needed.

Deleting a result does not delete uploaded data. It can make dependent results
stale, which remains visible. A replay creates a new result and preserves the
historical object. Raw configuration editing is available only in Full controls.

## Compare alternatives

**Compare** limits the choices to compatible saved result types and displays their
key settings and outputs side by side. Comparisons are an aid to inspection; they do
not turn exploratory selection among many alternatives into confirmatory evidence.

## Portable `.nlpsych` files

Use **Project file** to download the active project. The archive can restore:

- the uploaded dataset and canonical working dataframe;
- roles, scoring specifications, predictor blocks, and selected configurations;
- derived variables and their dependency graph;
- saved result objects, tables, figures, notes, and report choices.

Project files use a versioned manifest, JSON, safe dataframe records, NumPy arrays
loaded with object deserialization disabled, and Plotly figure specifications. Each
payload has a checksum. Import validates the schema, paths, sizes, checksums, IDs,
inputs, dependencies, and derived-variable alignment before replacing the current
session. It never executes archive content or loads pickle files.

Some fitted library objects cannot be represented safely or portably. In particular,
an in-memory fitted topic model is recorded as a **runtime omission**. Its saved
tables, assignments, figures, settings, and provenance remain available, while an
action that requires the fitted object may ask for a refit. The export screen lists
these omissions before download.

Opening a project file replaces the current browser session only after the archive
has passed validation and the user chooses the replace action. Keep the downloaded
file anywhere you normally manage research data; it may contain original text,
outcomes, and other sensitive values.

## Project file versus reproducibility bundle

A project file is for resuming interactive work. A reproducibility bundle is for
reviewing or rerunning a selected research record. The Report workspace produces the
bundle with narrative reports, full CSV table artifacts, a declarative manifest,
environment information, and a replay script. Raw uploaded data is optional in that
bundle. Use both when a project must be resumed and independently audited.

## Stale results and replay

A result becomes stale when its source data, direct input variables, or required
parent result changes or disappears. Stale results remain available for audit but
are excluded from ordinary current-result selectors and reports by default.

Replay is appropriate only when the required inputs, model resources, and method
remain available. Matching data and settings do not guarantee bitwise equality
across different library versions, hardware, or external model revisions.
