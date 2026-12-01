# Getting started

NLPsych (*Natural Language Psychometrics*) is a research workspace for open-ended text alongside
questionnaires and other psychometric data. You load a dataset, review it, and then use only the
parts your question needs:

- **Working Data:** an automatic audit of the file, variable roles, text descriptives and quick plots.
- **Language:** text embeddings from curated models, maps of the responses, and comparisons between models.
- **Structure:** topics in the responses, with checks of how stable they are.
- **Measures:** questionnaire scores, internal consistency and factor structure.
- **Modeling:** whether variables or text predict an outcome for people the model never saw.
- **Figure Studio and Reports:** figures and a paper draft written from saved results.

It runs on your own computer, and your data never leave it. Every saved result records how it was
made, so a whole project can be exported as one `.nlpsych` file and re-run by someone else.

## Install

NLPsych needs Python 3.11 or later and, once, Node.js 20.19+ or 22.12+ to build the interface. Use a
dedicated environment: the scientific dependencies are large.

<details class="install">
<summary>Install on macOS or Linux</summary>

```bash
git clone https://github.com/shwnmnl/nlpsych.git
cd nlpsych
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cd frontend && npm ci && npm run build:local && cd ..
nlpsych-web
```

`nlpsych-web` starts the app at <http://127.0.0.1:8766> and opens it in your browser. Keep the
terminal open while you work; press Ctrl+C to stop.

</details>

<details class="install">
<summary>Install on Windows</summary>

```bash
git clone https://github.com/shwnmnl/nlpsych.git
cd nlpsych
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e .
cd frontend && npm ci && npm run build:local && cd ..
nlpsych-web
```

`nlpsych-web` starts the app at <http://127.0.0.1:8766> and opens it in your browser. Keep the
terminal open while you work; press Ctrl+C to stop.

</details>

<details class="install">
<summary>Just looking? Try the read-only demo</summary>

The public demo shows a prepared synthetic project in the same interface. It needs no Python and
cannot open your files or compute anything new.

</details>

Optional: part-of-speech and syntax descriptives for English text need a spaCy pipeline
(`python -m spacy download en_core_web_sm`).

- **Local:** the complete application. It can open your files, download a model only after
  confirmation, run Python analyses, and export portable projects. The server listens only on
  `127.0.0.1`; the interface talks only to it, unless you approve a model download.
- **Read-only demo:** a synthetic project in the same viewers. It makes no API calls and cannot
  upload data or fit a new analysis.

> [!NOTE]
> **How to tell.** The badge in the application header always says Local or Read-only demo. It
> should say Local before you open files or run analyses.

## Your first session

1. Open a CSV, TSV, XLSX, or an existing .nlpsych project in the local application.
2. Inspect Working Data, then complete Dataset review when NLPsych needs confirmation about roles,
   language, identifiers, or text handling.
3. Create reusable scientific objects, such as a text representation, score, topic solution, or
   predictive experiment, rather than treating a screen as the result.
4. Reopen saved objects from the Project Library, refine figures, and assemble a source-linked
   report.
5. Export the .nlpsych project when you need the data, analyses, and workspace to travel together.
   Store it according to your data-governance requirements. To pick up where you left off, start
   with `nlpsych-web --open` followed by the saved file.

## How a result reads

Every saved result opens on one page that reads from the top: the answer in a sentence or two, the
evidence behind it (the key figure and the checks that matter), a methods paragraph you can paste
into a paper, and the full record (every table, setting and diagnostic) folded away at the bottom.
Read the answer first, then decide how deep to go.

Long runs appear in a tray at the bottom of the screen and keep going while you work elsewhere in
the project.

## Which area answers your question

- **Understand a new file:** begin in [Working Data](guides/working-data.md) and Dataset review.
  Confirm what one row represents, which fields contain text or outcomes, and whether repeated rows
  belong to the same participant.
- **Represent language:** use [Language](guides/language.md) when you need reusable embeddings or
  want to compare how different language models represent the same texts.
- **Explore recurring themes:** use [Structure](guides/structure.md) for exploratory topic discovery
  after you have a reviewed text representation.
- **Build or inspect a measure:** use [Measures](guides/measures.md) to score a scale (its page also
  shows how well the items hang together) or to check item structure with a factor model.
- **Predict an outcome:** use [Modeling](guides/modeling.md) when the question concerns held-out
  predictive performance or whether one set of predictors adds to another.
- **Communicate results:** use [Figure Studio](guides/figures.md) and [Reports](guides/reports.md)
  after a scientific result has been saved. They refine presentation without rerunning the analysis.

The areas are connected, not mandatory. Use only the parts justified by your question and design. A
topic model is not a required precursor to prediction, and a semantic map is not evidence of a
psychological construct.

## Four questions to write down before clicking Run

1. What is the observation: a person, a visit, a document, or something else?
2. What do you want to describe, compare, or predict?
3. Which observations must stay together, for example repeated responses from one participant?
4. What result would change your interpretation, and what would merely be an attractive
   visualization?

> [!NOTE]
> **Why begin here.** These answers determine data roles, validation splits, and the meaning of a
> result more than most model settings do.

## Where to go next

- If you first need to understand the file, continue to [Working Data](guides/working-data.md).
- If you are unsure what embeddings or semantic maps mean, read
  [How text becomes data](concepts/text-as-data.md) before changing settings; for prediction, read
  [How prediction works](concepts/prediction.md).
- If you already have a reviewed project, jump to the guide for the area you need.
- When you have results worth communicating, use Figure Studio and Reports; neither recomputes the
  underlying analysis.
