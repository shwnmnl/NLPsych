# Compose reports from saved scientific objects

Reports writes a paper draft from your saved results by fixed rules, with a supplement holding every result's full record and the disclosures to read before sharing.

## Guided example: Draft the results of a study

Your project contains a reviewed representation, a topic solution, a questionnaire score, a predictive experiment, and a revised multipanel figure.

1. Open Reports, name the report, and under Select saved analyses and figures choose only the results it needs. More results do not automatically make a clearer report.
2. Click Generate and save report. The paper draft (Summary, Results, Robustness, Methods) is written from each result's saved reading by fixed rules; no language model is involved. Read each statement against its result page.
3. Use Edit this paragraph where your wording should replace the generated text; Restore generated text undoes it. If the result behind an edited paragraph changes later, NLPsych shows what it would now write.
4. In the supplement, add or remove results and authored notes, and keep the intended figure version; when a newer one exists, you choose whether to use it. Add your interpretation in the researcher note, where it stays distinct from generated text.
5. Click Save as new report revision to keep this version alongside earlier ones.
6. Before exporting, read Before you share about source data and participant-level information in result artifacts.

> **What this establishes:** The report is a reproducible composition of named saved objects—not a screenshot of the current screen and not an automatically validated scientific conclusion.

## Paper draft and supplement

- **Paper draft:** Summary, results, robustness and methods, composed by fixed templates from the plain-language reading that leads each result page. Prediction runs that ask the same question under different validation are grouped: the first selected run is the main result, the others robustness checks. What a result means is left to you.
- **Supplement:** Every selected result's full record as blocks, each pinned to the saved version it came from, with methods, tables, diagnostics and provenance.

## Build a report

1. Choose the saved analyses and figures to include.
2. Generate the report: a paper draft written from the saved results, and a supplement with each result's full record.
3. Edit paragraphs in place, add or remove supplement blocks, and add clearly separated researcher-authored notes.
4. Save a new report revision rather than changing the prior record.

## Pinned evidence

A report records the exact source object and figure revision used. When a newer figure exists, the report remains pinned and offers an explicit update; missing sources are disclosed and never silently replaced.

## Disclosure and replay

- Exports: the paper draft as Markdown or HTML (print to PDF), the supplement as HTML or Markdown, or the reproducibility package (.nlpsych, which includes the data).
- Exports identify whether source data are included and whether result artifacts contain row-level information.
- The manifest records project, analysis, dependency, environment, and replay information supported by the current result type.
- Downloaded model revisions and runtime libraries can affect reproducibility; inspect the manifest and reported limitations.

## References and further reading

- [Reporting and reproducibility](../methods/reporting.md)
- [REFORMS reporting recommendations](https://doi.org/10.1126/sciadv.adk3452)
