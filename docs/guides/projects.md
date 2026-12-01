# Save your work without losing its history

A project holds source data, derived variables, scientific objects, provenance, and portable workspace metadata. Closing a result does not delete it.

## Guided example: Pause today and continue tomorrow

You have reviewed a dataset, created a representation, and started configuring a predictive model—but the model has not been run yet.

1. Leave the unfinished Modeling settings as they are. Unsaved settings are kept as a draft, and the draft travels with the exported project.
2. Use Export project in the local header and save the resulting .nlpsych file somewhere appropriate for the data's sensitivity.
3. Next time, choose Open NLPsych project on the start screen and select that file, or start the app with nlpsych-web --open followed by the file's path.
4. Confirm that your open results, draft settings, saved analyses, and pinned report and figure versions reopen before deleting the older copy.

> **What this establishes:** Reopening restores the configuration without rerunning a computation. Interrupted running drafts return as resumable, nonrunning drafts.

## What a .nlpsych project file contains

- The dataset exactly as analyzed, with roles and language choices.
- Every saved analysis with its settings, seeds, software versions, dependencies and results; figures and report revisions, with a rendered copy of each report.
- A README and a reproducibility manifest for anyone who receives the file. Running nlpsych-replay on the file re-runs every replayable analysis and reports whether each matches its saved numbers.
- The open result in each area, selections and unfinished drafts, so the project reopens as you left it.
- Not included: model weights and live fitted objects such as a BERTopic model; analyses are re-run from their recorded settings instead.

> [!WARNING]
> **Privacy.** A project file contains the complete dataset and row-level outputs. Share it only as your data-governance rules allow; a report exported on its own (HTML or Markdown) contains no dataset.

## Close, archive, and delete mean different things

- **Close a result:** Takes it off the screen. The saved result is not changed.
- **Archive:** Hides a saved result while keeping it and everything that depends on it. It can be restored later and is kept in the project file.
- **Delete:** Permanent. NLPsych first checks which results depend on it and refuses to delete anything that is still used.
- **Rename:** Changes a saved result's name everywhere it appears.

## Static demonstration boundary

GitHub Pages can serve the landing page and prepared synthetic workspace because both are static assets. Reading local files, running Python, fitting models, changing saved objects, and exporting a live project require the local FastAPI application.
