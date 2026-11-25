# For reviewers and readers of studies that used NLPsych

If a manuscript reports analyses run in NLPsych, the authors can share a single **project
file** (`.nlpsych`) that lets you inspect and re-run their analyses. This page explains what
to ask for and how to check it.

## What to ask for

Ask the authors for the `.nlpsych` project file behind the reported results, or for a copy of
it shared under whatever data-access conditions apply. The file contains:

- the dataset exactly as analyzed;
- every saved analysis, with all its settings, the software versions and random seeds used,
  its result tables and figures;
- the reports built from those analyses;
- a `README.md` and a machine-readable `reproducibility/manifest.json` listing every analysis
  configuration and the dataset fingerprint.

Because the file contains the full dataset, authors may only be able to share it under a data
agreement. A report on its own (HTML or Markdown) contains no dataset, but it also cannot be
re-run.

## Check that the results reproduce

Install the NLPsych version named in the file's README, then run:

```bash
pip install nlpsych==<version from the README>
nlpsych-replay study.nlpsych
```

`nlpsych-replay` re-runs every analysis that has a replay procedure and compares the re-run
tables with the saved ones. Each analysis gets one of these statuses:

| Status | Meaning |
|---|---|
| `matches` | Every comparable result table agrees within floating-point tolerance |
| `differs` | At least one value differs; the largest difference is shown |
| `not replayable` | No replay procedure exists, or a requirement such as a model file is missing |
| `failed` | Replay was attempted and raised an error, shown in the detail |
| `not applicable` | Not a computation itself (a multi-outcome container, a figure or a report) |

Analyses built on text embeddings re-encode the texts with the recorded model and model
revision. `nlpsych-replay` uses locally cached models by default; add
`--allow-model-downloads` to fetch them. Results can differ slightly across hardware or library
versions, which is why the README records the versions used.

## Inspect the analyses

Run `nlpsych-web` and open the file from the start screen. Every saved analysis can be opened
with its settings, diagnostics and the exact rows it used. Reports list the analyses they were
built from, and each analysis records which earlier results it depends on.

## What the file cannot tell you

- Whether the reported analyses were the only ones run. The file contains what the authors
  saved; it is not a complete activity log.
- Whether analysis choices were made before or after seeing the results. Preregistration, not
  software, answers that.
