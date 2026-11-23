# Preliminary V2 release validation

This is a local **2.0.0a1** development release. It has not been published or merged
into the frozen V1 reference branch. Automated numerical and workflow validation
does not replace an independent scientific review or target-audience usability test.

## Automated evidence

- V1 reference: `1dda92b`, branch `v1-reference`; original flat scientific modules preserved.
- Baseline: 75 passed and one cache-related BERTopic skip before the migration.
- A writable `NUMBA_CACHE_DIR` enables the actual optional BERTopic/UMAP integrations.
- New tests use hand calculations, sklearn/statsmodels comparisons, deterministic
  synthetic datasets, fake model loaders and actual reducer/estimator integrations.
- AppTest exercises the canonical shell, all workspaces, numeric-only projects,
  scale preview/application, reliability/EFA, prediction runs, saved results and reports.
- Generated reproduction scripts run in subprocesses through package APIs and are
  checked against the original synthetic numeric analyses.
- Build a wheel and source archive with `python scripts/build_release.py`. The clean
  source snapshot excludes local participant data, caches and old build metadata.
- Inspect package contents, import the built wheel and check installed-resource docs.

The current test count and final command results are recorded in
[implementation status](v2/implementation_status.md). Performance measurements and
browser-testing limitations are in [UX validation](v2_ux_validation.md).

## Numerical reference coverage

| Domain | Evidence |
|---|---|
| Descriptives | Exact text-count fixtures, blank spaCy pipeline and summary export fixtures |
| Scales | Hand-scored reverse coding, partial sums/means, prorating, subscales and invalid ranges |
| Reliability/EFA | Raw covariance alpha, population one-factor omega, statsmodels extraction/rotation/scoring |
| PCA and projections | Full variance spectrum, sklearn rank-based fidelity, real UMAP/t-SNE on synthetic matrices |
| Structure | sklearn geometry, exact membership matching, bootstrap coverage and replay fixtures |
| Regression/classification | sklearn metric definitions, actual CV estimates, calibration and baselines |
| Validation | Shared splits, held-out row coverage, group disjointness, nested fitting and feature transformation |
| Permutation/multiplicity | Allowed rearrangement invariants, deterministic null reruns and correction tests |
| Reproduction | Lossless data identity, allowlisted dispatch, methods/configuration consistency and subprocess replay |

## Human usability protocol — awaiting participants

Recruit three to five researchers who routinely work with verbal reports and study
variables but do not specialize in machine learning. Use the synthetic demo or
non-sensitive test data. Observe a 30–45 minute session per person. Do not provide
the expected answers during the task. Record completion, time, requests for help,
misinterpretations and any workflow the person completed with a mistaken explanation.

| Task | What the observer should check |
|---|---|
| Upload and characterize data | Notices repeated participants, missing responses and editable role suggestions |
| Construct a questionnaire score | Declares ranges/reversals and explains the selected missingness rule |
| Create a representation | Inspects token limits and understands the chosen long-document strategy |
| Inspect a projection | Explains that visible separation is exploratory and low-dimensional fidelity is limited |
| Explore and validate topics | Distinguishes topic words from construct validity and reads unmatched/unstable topics |
| Run a prediction | Chooses a generalization target and an appropriate grouped/stratified split |
| Interpret the baseline | Compares held-out performance against the dummy under identical splits |
| Inspect uncertainty | Distinguishes repeated-run variation and conditional OOF bootstrap intervals |
| Choose permutation structure | Explains what labels are exchangeable and what null is tested |
| Export and reopen results | Understands report inclusion, stale dependencies and data inclusion in a bundle |

For each participant, record their own explanation of “What am I analyzing?”, “What
did I find?”, and “How much should I trust it?” Log unexpected interpretations even
when the task technically succeeds. Prioritize fixes by scientific consequence,
then repeat affected tasks. No participant observations were available during this
implementation; this protocol is prepared, not represented as a completed study.

## Manual release gates still requiring observation

- Actual keyboard-only navigation and screen-reader behavior in a browser.
- Layout and focus at narrow viewport sizes and zoom levels.
- A full real-model text workflow on the intended deployment hardware and model revision.
- Target-audience sessions under the protocol above, followed by fixes and retesting.
- Independent scientific review of the methods/limitations before public research use.

CFA, joint maximum-likelihood ordinal SEM, multilevel measurement, general trajectory
permutation and full refit uncertainty are explicitly outside the supported alpha
methods; see [methods reference](methods_reference.md). Do not remove those scope
statements when distributing the preliminary package.
