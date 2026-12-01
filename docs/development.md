# Development

How to work on NLPsych locally. For how the pieces fit together, see
[architecture.md](architecture.md).

## Environment

Python 3.11 and Node.js 20.19+ or 22.12+.

```bash
python -m venv .venv && source .venv/bin/activate     # or a conda environment
python -m pip install -e ".[dev]"                      # package + pytest, ruff, httpx
python -m spacy download en_core_web_sm                # optional: POS/syntax descriptives
cd frontend && npm ci && cd ..
```

The editable install (`-e`) means Python changes take effect on the next server start
without reinstalling.

## Running the app while developing

**One server (simplest).** Build the interface, then start the Python server, which serves
both the API and the built interface:

```bash
cd frontend && npm run build:local && cd ..
nlpsych-web --no-browser            # http://127.0.0.1:8766
```

Rebuild with `npm run build:local` after frontend changes; restart `nlpsych-web` after Python
changes. `nlpsych-web --open FILE` starts with a `.nlpsych` project (or a dataset)
already loaded, which saves re-uploading after each restart.

**Two servers (live reload for the interface).** Run the Python server on its default port
and the Vite dev server alongside it; Vite forwards `/api` requests to port 8766:

```bash
nlpsych-web --no-browser            # terminal 1: API on 8766
cd frontend && npm run dev          # terminal 2: interface on http://127.0.0.1:5173
```

The server keeps the active project in memory only. Restarting it discards the session, so
export a `.nlpsych` file first if you want to keep your work.

## Tests

```bash
pytest                              # Python: library, web service and API (~4–5 minutes)
pytest -m "not slow"                # skip the two over-a-minute reproducibility tests
cd frontend && npm test             # Frontend: Vitest + Testing Library (~30 seconds)
```

Python tests use synthetic data and fake model loaders, so they run offline. A few language
tests use the real `all-MiniLM-L6-v2` encoder when it is already in the local Hugging Face
cache and are skipped otherwise.

Guidelines for new tests:

- Prefer checks against known answers: hand-computed values, published formulas, or an
  independent reference implementation (e.g. scikit-learn).
- Test the scientific boundaries that matter: nothing fitted on test data, grouped splits
  never crossing participants, failures leaving the project unchanged.
- Avoid tests that only restate the implementation (mock-heavy dispatch checks, snapshot
  dumps).

## Formatting and linting

```bash
ruff format src tests scripts       # Python formatting (line length 100)
ruff check src tests scripts        # Python lint: real errors and import order
cd frontend && npm run format       # Prettier for TypeScript, CSS and JSON
```

`npm run build:*` also type-checks the frontend with `tsc`.

## Frontend builds

All builds run from `frontend/`:

| Command | Output | Purpose |
|---|---|---|
| `npm run build:local` | `src/nlpsych_web/web_assets/` | Interface served by `nlpsych-web` (not tracked in git) |
| `npm run build:public` | `frontend/dist-public/` | Public website with the prepared demo at `/demo/` |
| `npm run build:static` | `frontend/dist-static/` | The prepared demo on its own |

The public site and static demo are read-only: they use the `StaticFixtureDataSource` and
the bundled synthetic fixture (`frontend/src/fixtures/static-demo.json`) and make no API
requests. Preview the public build with:

```bash
cd frontend && npm run build:public
python -m http.server 8790 --bind 127.0.0.1 --directory dist-public
```

`.github/workflows/pages.yml` builds and deploys `dist-public/` to GitHub Pages. It runs only
when started by hand or when a GitHub release is published, never on an ordinary push.

## Continuous integration

`.github/workflows/tests.yml` runs on pushes to `main` and on pull requests: Python lint,
format check and tests (with model downloads disabled), then the frontend format check,
type-checked build and tests. It mirrors the commands above, so a green local run should mean
a green CI run.

## Regenerating the example project

The example project (**Load example** in the app) and the public read-only demo show the same
results, computed once by `nlpsych_web/showcase.py`: every workflow run on the synthetic
dataset in `nlpsych_web/demo.py`, through the same service methods the interface calls.
Regenerate both after changing an analysis, its outputs or the example itself:

```bash
# The example project file shipped with the package (about a minute)
python scripts/generate_demo_project.py

# The static demo data used by the public site, built from that file
python scripts/generate_web_fixture.py frontend/src/fixtures/static-demo.json
```

`tests/test_web_object_views.py` replays every analysis in the shipped file, so a code change
that alters results fails there until the example is regenerated.

## Building a release

```bash
python -m pip install build
python scripts/build_release.py     # writes the sdist and wheel to dist/
```

The script builds the interface first (the built assets are not tracked in git), then builds
the Python distribution from a clean copy of `src/`, so local data and caches cannot end up
in the package.

## Runtime caches

`nlpsych-web` points Numba's and Matplotlib's caches at the system temporary directory if
`NUMBA_CACHE_DIR` and `MPLCONFIGDIR` are not set. Embedding models live in the standard
Hugging Face cache (`~/.cache/huggingface`, or `HF_HOME`).
