# Reporting and reproducibility

## What Reports produces

Reports turns the saved results you select into two documents:

- **A paper draft:** summary, methods, results and robustness, written by fixed templates from
  each result's plain-language reading (the same text that leads its result page). No language
  model is involved and nothing is tuned to a particular dataset. Prediction runs that ask the
  same question (same outcomes, same predictor comparison) under different validation are
  grouped: the first selected run is the main result and the others are reported as robustness
  checks. Other selected results contribute their one-line answer and methods sentence. Any
  paragraph can be edited in place; the edit replaces the generated text and is saved in the
  project.
- **A supplement:** blocks for the selected analyses and figures, each pinned to the exact saved
  version it came from; if a source changes later, the supplement shows that instead of
  silently updating. It describes each analysis's method from its saved configuration, followed
  by numerical results, tables, diagnostics and provenance.

Neither generates psychological interpretations or applies universal qualitative thresholds;
what a result means is left to the researcher. The ideas behind replay and provenance are in
[Concepts](../concepts/reading-results.md).

There are two ways to share them:

- **The reports on their own:** the paper draft as Markdown or as HTML to print to PDF, the
  supplement as HTML or Markdown. They contain no dataset, but tables, labels,
  hover data or narrative text may still contain participant-level information; the disclosure
  panel flags artifacts that look row-level. Interactive figures are embedded, with the Plotly
  library included once so the HTML works offline.
- **The project file** (`.nlpsych`). It contains the complete dataset, every saved analysis,
  a rendered copy of each report, a README and a reproducibility manifest. Anyone with the file
  can reopen it in NLPsych or check it with `nlpsych-replay` (see
  [for-reviewers.md](../reference/for-reviewers.md)).

### Check a project file

```bash
nlpsych-replay study.nlpsych                      # re-run and compare every analysis
nlpsych-replay study.nlpsych --json checks.json   # also save the results
nlpsych-replay study.nlpsych --allow-model-downloads
```

Each analysis is reported as `matches`, `differs` (with the largest difference),
`not replayable` (no replay procedure, or a missing requirement such as a model file),
`failed` (with the error), or `not applicable` (a multi-outcome container, figure or report,
whose sources are checked individually). The command exits with a nonzero status if anything
differs or fails. Models are loaded from local caches unless downloads are allowed; a missing
model is reported, never replaced by another estimator.

### Python API

```python
from nlpsych.project_io import build_project_archive, load_project_archive
from nlpsych.reporting import replay_analysis, verify_project

data = build_project_archive(project)            # bytes of a .nlpsych file
project = load_project_archive(data)

checks = verify_project(project)                 # one row per saved analysis
candidate = replay_analysis(project, saved.configuration())  # a fresh, unsaved result
```

`replay_analysis` re-runs one saved configuration from its recorded settings and the saved
upstream results it depends on, without saving anything or overwriting derived variables.
`verify_project` does this for every saved analysis and compares the tables.

## Concepts

**A report is a record of procedures and results.** Descriptive numerical results,
exploratory analyses, validation diagnostics, and assumptions remain distinct.
Methods prose describes what the software did, not whether a construct is valid or
a model's performance is scientifically useful.

**Reproducibility has dependencies.** Matching the dataset and configuration is
necessary, but model files, library versions, optimization behavior and hardware can
also affect output. A recorded seed does not ensure bitwise equality across all
environments. A model with an unresolved immutable revision remains visibly
conditional; replay cannot manufacture a missing revision.

**Saved analyses form a dependency graph.** Projections and Structure analyses use
saved representations. Stability analyses use a saved discovery solution. Prediction
can use representations, deterministic scores, and factors that are refitted within
training folds. Replaying a dependent result first reconstructs its required inputs.

**A manifest is data, not an executable notebook.** Replay selects from explicitly
implemented package adapters. The system never evaluates Python expressions from
JSON, imports a user-specified callable, or loads pickled estimators.

## Methods and implementation reference

### Manifest contents

The schema identifier is `nlpsych-project-manifest-2.0`. The manifest records:

- NLPsych source version when a recognized checkout is present, installed
  distribution version separately, Python and dependency versions, Git commit and
  dirty flag. Git inspection is limited to the package's recognized source root;
  an installed package does not inspect an unrelated current working directory.
- Dataset name, raw content hash, observation count, column order and dtypes.
- Detected/confirmed/overridden variable roles, derived-variable inputs and
  definitions, questionnaire specifications, and predictor-block definitions.
- The full saved-analysis inventory, original identifiers, names, dates, report
  inclusion status, staleness, input dependency hashes, settings and provenance.
- Recorded model identifiers and revisions, token policies, seeds, reducers,
  cluster configurations, factor extraction/rotation, CV and permutation structure,
  explicit exchangeability confirmation, model definitions and tuning grids.
- Replay capability notes, selected report identifiers, artifact paths, and any
  unsupported figure-export notes.

An uncommitted checkout is marked dirty. Its commit alone therefore does not claim
to identify every local source modification. Preserve the matching source checkout
alongside a project file when its dirty flag is true.

### Data and artifact encoding

The project file stores the dataset as `nlpsych-dataframe-v1`: JSON values plus explicit column
and index dtypes, category levels/order, and a small allowlist of scalar tags for
missingness, infinities, dates, timestamps and timedeltas. Standard JSON float
serialization preserves Python float roundtrips; no fixed decimal truncation is
applied. The reader constructs object values before restoring dtypes, preserving
object-column integers separately from floating-point values. Unsupported scalar
types fail explicitly. The format is not an arbitrary object serializer.

Result tables are stored with the same encoding, so a table cell must be a scalar (no
dicts or lists; tuning results therefore use one column per parameter). Saved opaque
topic/model objects are not exported as executable state; the archive notes their omission
in provenance, and replay recomputes results from recorded settings.

### Replay adapters

| Analysis | Replayed procedure | Requirements and limits |
| --- | --- | --- |
| Data exploration | `correlation_summary`, `grouped_exploration`, `exploration_figure` | Saved histogram/density/box/violin/scatter/correlation settings, grouping, panels and appearance; all helpers live in `nlpsych.data`. |
| Scale scoring | `score_scale(ScaleSpec)` | Exact recorded items, ranges, reversals, missingness, prorating, subscales and affine transformation. |
| Reliability | `reliability` | Saved coding specification and fixed complete-case coefficient options. |
| EFA | `prepare_items`, `exploratory_factor_analysis` | Saved extraction, rotation, correlations, scoring and retention settings; coding is reapplied to raw inputs. |
| Representation | `load_representation_model`, `preview_tokens`, `generate_representation` | Cached/downloadable model, recorded revision and token settings; missing revisions remain conditional. |
| Projection | `fit_projection` | Saved parent representation, reducer, parameters, seed and diagnostic settings. |
| Projection robustness | `projection_robustness` | Parent representation and bounded recorded seed/parameter grid. |
| Representation comparison | `compare_representations` | Ordered parent identifiers and labels; unrecorded external cluster-label inputs cannot be silently reconstructed. |
| Structure | `fit_structure` | Parent representation and exact saved settings. Bootstrap candidate solutions apply recorded sample positions to the original representation. |
| Structure stability | `run_stability` | Saved reference discovery and declared rerun specifications; failed reruns remain in diagnostics. |
| Structure search | `search_solutions` | Parent representation, base settings, candidate sizes and seeds. |
| Prediction | `build_predictor_blocks`, `evaluate_prediction` or `evaluate_prediction_holdout` | Recorded predictor definitions, outcome/group/block columns, CV, estimator, resolved search grid, permutation and uncertainty settings; hold-out results re-evaluate exactly the recorded test rows. |

Prediction results created directly through the package must record
`settings.predictor_definitions` and `settings.outcome` to be replayable. These are
recorded automatically by the Modeling workspace. Raw matrix hashes alone cannot
reconstruct unnamed feature engineering.

Deterministic scale and text-count inputs are reconstructed from their definitions.
Full-sample factor scores can be recreated for descriptive use, but their prediction
block retains `kind='factor_score'`: `FactorFeatures` refits the saved Pearson EFA
inside each predictive training fold. The replay adapter does not substitute PCA or
reuse full-sample loadings for validation. Spearman predictive factor scores remain
unsupported pending a validated training-only out-of-sample rank mapping.

Unknown analysis types and custom derived-variable definitions are explicitly
unsupported for automatic replay until a tested adapter is added. Their selected
report tables and figures can still be exported.

### Verification

`verify_project` is tested on a reopened project file containing scoring, reliability,
EFA and prediction with training-fold factor features: every table must match. The
end-to-end test runs a long session through the web API (two representations, a topic
search and fit, cross-validated and hold-out modeling, a figure revision, a report), exports
the project file, and requires every computation in it to reproduce exactly. Dataset tests
compare values, dtypes, categories, timestamps, row identities and exact hashes across JSON
roundtrips. Report tests cover stale sources, escaped user text, safe archive paths, Data
exploration replay and explicit unsupported states.

Downloaded language models and full BERTopic optimization are dependency-conditional
replay paths. Their presence in the adapter list does not imply that every remote
model/hardware combination was executed during the numeric replay fixture tests.
