# Testing NLPsych V2

Run the preserved V1 tests and the additive V2 suite together from the repository:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/nlpsych-numba-cache \
python -m pytest -q
```

Use the installed NLPsych development environment or install `.[dev]`. A writable
Numba cache enables the actual BERTopic/UMAP integration in restricted environments.
The suite uses synthetic data and fake embedding loaders; it downloads no language
models and uses no participant records. It includes real reducers, estimators and
an optional BERTopic integration when their dependencies are installed.

## Coverage

- V1 import, preprocessing, descriptive exports, embeddings, modeling, topics,
  reporting and launcher behavior remain regression references.
- Data audit, roles, Unicode/missing text, exact counts, summaries and plot routing.
- Project identity, derived-variable alignment, dependency invalidation and history.
- Hand-checked scoring, reliability and numerical EFA reference comparisons.
- Token diagnostics, chunk aggregation, representation alignment and projection fidelity.
- Topic geometry, matching, noise, bootstrap coverage, rerun and memory budgets.
- Training-only preprocessing/factor estimation, nested/grouped/repeated validation,
  baselines, paired uncertainty, restricted permutations and multiplicity corrections.
- Streamlit AppTest navigation, numeric-only workflows, scale application, saved
  analysis replay, report inclusion and draft configuration persistence.
- Lossless dataset export, escaped reports, manifests and actual generated-script
  replay in a subprocess that prevents importing Streamlit.

Current counts and release artifacts are recorded in
[V2 implementation status](v2/implementation_status.md). Method-specific numerical
references and human release gates are in [release validation](release_validation.md).

## Packaging

```bash
python scripts/build_release.py
```

This syncs packaged help pages and builds a wheel and source archive into `dist/v2`
from a temporary source snapshot excluding local data and stale build metadata.
Install the wheel into an isolated environment for deployment testing. Check the
installed launcher, packaged help and a real model workflow before public release.

Browser accessibility, deployment performance and observed researcher sessions
remain distinct from automated AppTest coverage. Follow the prepared usability
protocol and record actual observations; do not treat passing tests as user testing.
