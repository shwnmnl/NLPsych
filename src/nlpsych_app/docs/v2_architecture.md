# Developing NLPsych V2

## Package boundary

Existing flat modules remain the V1 reference API. Additive packages own V2 science:
`data`, `measures`, `language`, `structure`, `prediction`, `reporting`, and `shared`.
They do not import Streamlit. `nlpsych.project.ProjectState` is a normal Python
object usable by scripts as well as the app. The distribution still installs the
complete application dependency set, preserving the existing installation contract.

`nlpsych_app.app` owns page configuration, upload parsing and navigation. Both the
repository entry point and installed launcher run that shell. Pages configure
package functions and render their results. `components` provides shared headings,
metrics, diagnostic panels, appearance controls, empty states and downloads.
Reusable exploration figures live in `nlpsych.data.plotting`, alongside statistical
summaries in `nlpsych.data.exploration`, so report replay works without Streamlit.
The application plotting module reexports the same figure builder.

## Project state

The sole authoritative project object lives under `nlpsych_project` in Streamlit
session state. It holds the original dataset, schema/audit, roles, derived variables,
named analyses, scoring specifications, predictor definitions and configurations.
`frame` assembles a copy with derived columns, preserving original row identity.
Uploaded columns cannot be overwritten by generated variables. New datasets are
validated before state replacement. Schema and content hashes include row order.

`nlpsych_app.state.widgets.control_scope` preserves drafts in the project's
configuration store when Streamlit removes controls from unmounted pages. A local
proxy restores valid selections and edited tables without modifying Streamlit's
global functions. Saved names and report inclusion use the saved objects directly.

Roles retain the detected role and a detected/confirmed/overridden status. Heuristics
are disclosed in the audit; they never select a consequential statistical method.
Derived values carry raw inputs, transformation definitions and a kind. Replacing an
upstream variable removes dependent derived values and marks affected saved results
stale. Cycles and row misalignment are rejected.

## Results, diagnostics and saved analyses

Return `AnalysisResult(analysis_type, inputs, settings, results, diagnostics,
provenance, figures, tables)`. Use result-specific keys for scientific outputs;
different analyses do not have to share an artificial scalar schema. Put every
scientifically relevant parameter in settings, plus resolved parameters in provenance
when they differ from a requested default. Use `Diagnostic(code, message, severity,
variables)` for information, concerns, errors or successful checks.

`project.save_analysis(result, name)` copies the result and records software,
dataset and individual-input fingerprints. Set
`result.provenance['analysis_dependencies']` to saved IDs used upstream. Missing or
stale dependencies cannot be saved as fresh results. Removing an upstream object
propagates staleness transitively. Renaming and report inclusion do not alter the
scientific result. Full disk persistence of arbitrary runtime models is deliberately
not attempted; reproducibility bundles use declarative configuration, never pickle.

New modules must register derived variables through `add_derived`, and must identify
data-fitted quantities such as factor scores so predictive pipelines can refit their
estimators inside training folds. Do not pass full-sample fitted transformations into
held-out evaluation.

## Legacy migration

`nlpsych_app.legacy.render_legacy` preserves the original descriptive, embedding,
topic, modeling and report controls. The six eagerly rendered tab bodies were
verified independent before extraction. `nlpsych_app.state.synchronize_legacy`
invalidates their singleton caches on project revisions. Embedding reuse checks
the requested model, columns, row identities and actual document text.

Those compatibility caches remain named session entries during migration. New code
uses typed project objects. Advanced V1 controls and old report language remain
explicitly identified; V2 statistical changes live in additive APIs with separate
tests. `v1-reference` retains the original application and package at `1dda92b`.

## Tests and adding workspaces

Use synthetic data and fake model loaders for deterministic tests. Numerical methods
need reference comparisons and invalid-configuration cases, not visual snapshots.
AppTest covers configuration and meaningful workflow transitions without downloads.
Run tests under the NLPsych environment; `NUMBA_CACHE_DIR` can point to a writable
temporary directory for environments whose default compiled cache is unavailable.

When adding a workspace: define its package API and methodological choices; return
structured results; render Setup/Results/Diagnostics; provide Advanced and Appearance
controls where useful; preserve configuration independently of transient widgets;
save with full dependency IDs; implement bundle replay or state its limitations;
add a user task, concepts explanation and methods reference.
