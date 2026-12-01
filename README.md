<p align="center">
  <img src="assets/NLPsych_logo.png" alt="NLPsych logo" width="150"/>
</p>

<h1 align="center">NLPsych</h1>

NLPsych (*Natural Language Psychometrics*) is a local research workspace for analyzing
open-ended text alongside questionnaire and other psychometric data. You load a dataset,
review it, and then work through connected analyses:

- **Working Data**: automatic dataset audit, variable roles, text descriptives and quick plots.
- **Measures**: scale scoring, internal consistency and exploratory factor analysis.
- **Language**: text embeddings from curated sentence-transformer models, 2D/3D maps and
  model comparisons.
- **Structure**: topic discovery with BERTopic, topic annotation and stability checks.
- **Modeling**: cross-validated or held-out prediction of outcomes from variables and
  embeddings, with baselines, permutation tests and corrected comparisons.
- **Figures and Reports**: editable figures and reports built from saved results.

Every saved result records its inputs, settings and software versions. A whole project, with
its reports, is exported as a single `.nlpsych` file that can be reopened later or checked by
anyone with `nlpsych-replay`, which re-runs every analysis and compares the numbers.

> **Status: 2.0 alpha.** The application is under active development. Interfaces, defaults
> and the project file format may still change before the first stable release.

## Your data stays on your computer

The workspace runs as a local Python server that only listens on `127.0.0.1`. Datasets are
never uploaded anywhere. Embedding models are downloaded from Hugging Face only when you
explicitly choose to download one; after that they are loaded from the local cache.

## Install

Requirements: Python 3.11 and Node.js 20.19+ or 22.12+ (Node is only needed to build the
interface once). Use a dedicated environment; the scientific dependencies are large.

```bash
git clone https://github.com/shwnmnl/nlpsych.git
cd nlpsych
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e .

# Build the web interface (one time, and again after updating the code)
cd frontend && npm ci && npm run build:local && cd ..
```

Optional: part-of-speech and syntax descriptives for English text need a spaCy pipeline:

```bash
python -m spacy download en_core_web_sm
```

## Run

```bash
nlpsych-web
```

This starts the server on <http://127.0.0.1:8766> and opens it in your browser.
Use `--port` to choose another port and `--no-browser` to skip opening a tab.
`--open FILE` starts with a `.nlpsych` project already open, or with a new project made from a
CSV, TSV or XLSX dataset.
Keep the terminal open while you work; press Ctrl+C to stop.

The start screen lets you open your own CSV/TSV/Excel file, reopen a `.nlpsych` project,
or load a prepared example project.

## Documentation

Everything is readable inside the application: open **Docs** in the top bar for the step-by-step
guide, with the method notes below one click away. The same notes in the repository:

- [docs/development.md](docs/development.md): setting up a development environment, tests,
  formatting and builds.
- [docs/architecture.md](docs/architecture.md): how the Python packages, the web service and
  the React interface fit together.
- [docs/for-reviewers.md](docs/for-reviewers.md): what a `.nlpsych` project file is and how
  to check one with `nlpsych-replay`, for reviewers and readers of studies that used NLPsych.
- [docs/references.md](docs/references.md): the literature cited in the documentation.
- [docs/README.md](docs/README.md): the methods reference, with one note per area (data,
  measures, language, topics, modeling, reports) and the concepts behind them.

## License

MIT; see [LICENSE](LICENSE).
