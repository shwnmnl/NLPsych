# Development and validation

This page points to engineering records for contributors and reviewers. They are not
ordinary instructions for interpreting an analysis.

## Architecture

NLPsych separates package-owned scientific logic from Streamlit pages. Project state
tracks uploaded data, derived variables, saved analyses, configurations, dependency
links, and staleness. `AnalysisResult` provides the shared result contract.

The packaged source file `src/nlpsych_app/docs/v2_architecture.md` records package
boundaries, project state, result objects, legacy migration, and workspace tests.

## Test coverage

The automated suite uses deterministic synthetic fixtures and fake language models
where downloads would make tests slow or network-dependent. Numerical checks cover
scoring, factor methods, projections, topic matching, prediction, report rendering,
manifest construction, and replay.

The supporting records are `src/nlpsych_app/docs/testing_plan.md` and
`src/nlpsych_app/docs/release_validation.md`.

## Historical implementation records

The repository retains the V2 foundation request, roadmap, implementation status,
foundation audit, and cross-workspace UX validation under
`src/nlpsych_app/docs/v2/`. These describe requirements and development
history. They can contain superseded interface plans and should not be read as the
current user guide.

## Current verification

Run the complete suite in the project environment:

```bash
python -m pytest -q
```

Run focused workspace tests while developing, then run the complete suite before a
release or a change to shared project state, saved schemas, reports, or replay.
