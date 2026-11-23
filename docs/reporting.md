# Reporting and reproducibility

## User guide

The Report workspace assembles structured V2 results. Data audit, available numeric
descriptives, and saved scoring specifications appear automatically. Select the
analyses to include in Setup; the same inclusion flags are shared with project
history. A selected stale analysis is listed as an exclusion with its reason rather
than being presented as a current result.

Results offers standalone HTML and Markdown reports, a JSON manifest, and a
reproducibility ZIP. The report uses each analysis's actual saved configuration to
describe its method, followed by numerical results, tables, recorded diagnostics,
and provenance. It does not generate psychological interpretations or assign
universal qualitative thresholds to coefficients or predictive metrics.

Under Appearance, control how many table rows the report displays. The ZIP always
contains full CSV tables. Supported saved Plotly and Matplotlib figures are embedded
in the HTML report and exported as companion HTML/PNG artifacts in the bundle.
Markdown links point to these companion artifacts. Data values and user-supplied
names are escaped in report HTML; artifact filenames use a restricted alphabet and
a name digest to avoid path traversal and sanitized-name collisions.

Select **Include uploaded dataset for replay** only when the raw dataset should be
part of the ZIP. It is off by default. Result tables can still contain observation
identities, document text, assignments or predictions, because they are the selected
analysis outputs. Review selected artifacts before sharing a report.

The V1 report workflow remains available behind the explicitly opened V1 expander.
It continues to use the preserved legacy report implementation; structured V2
analyses are rendered through `nlpsych.reporting`.

### Reproduce a bundle

Install NLPsych and the versions recorded in the manifest, extract the ZIP, and run:

```bash
python reproduce.py --data dataset.json --output reproduced
```

If raw data was not included, supply the original CSV or a dataset exported through
`nlpsych.reporting.dataset.serialize_dataset`. The default replay checks the
content, dtype, and row-identity hash. CSV inference can change dtypes or index
identities; the dedicated JSON dataset format retains them explicitly.

Models are loaded from local caches by default. To permit required model downloads,
use the explicit `--allow-model-downloads` option. A missing model or dependency is
recorded as a replay failure, rather than causing an estimator substitution.

`--allow-data-mismatch` explicitly requests a rerun on changed inputs. The source and
current data hashes, and whether they match, are then recorded in each reproduced
analysis. This is a new-data rerun, not a claim to have reproduced the original
numerical result.

The script writes `replay_status.json`, new reports, and numerical output tables.
It exits with a nonzero status if any requested analysis fails. It replays required
upstream analyses before their dependents, even when those parents were not selected
for inclusion in the original report. The generated script uses the package API and
does not import Streamlit or deserialize opaque fitted-model objects.

### Python API

```python
from nlpsych.reporting import (
    build_manifest, build_bundle, render_html, render_markdown,
    replay_analysis, replay_project,
)

html = render_html(project, max_table_rows=200)
markdown = render_markdown(project)
manifest = build_manifest(project)
archive_bytes = build_bundle(project, include_data=False)

# A new result from current project data; existing saved results are unchanged.
candidate = replay_analysis(project, saved.configuration())
project.save_analysis(candidate, "Rerun candidate")

# Rebuild selected analyses and required upstream inputs from a manifest.
reproduced_project, statuses = replay_project(manifest, original_frame)
```

`replay_analysis` returns a fresh result without saving it or overwriting derived
variables. `replay_project` builds a new project, reconstructs needed derived inputs,
and saves successfully rerun analyses under their original identifiers. Unknown
analysis types, unsupported derived transformations, missing parents, stale parents,
and dependency cycles produce explicit failures.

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
alongside a bundle when its dirty flag is true.

### Data and artifact encoding

The optional dataset uses `nlpsych-dataframe-v1`: JSON values plus explicit column
and index dtypes, category levels/order, and a small allowlist of scalar tags for
missingness, infinities, dates, timestamps and timedeltas. Standard JSON float
serialization preserves Python float roundtrips; no fixed decimal truncation is
applied. The reader constructs object values before restoring dtypes, preserving
object-column integers separately from floating-point values. Unsupported scalar
types fail explicitly. The format is not an arbitrary object serializer.

The ZIP includes `report.html`, `report.md`, `manifest.json`, `reproduce.py`, full
tables, per-analysis configuration JSON, available figure artifacts, and optionally
`dataset.json`. Saved opaque topic/model objects are not exported as executable
state. Numerical result arrays are recomputed through the package during replay.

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
| Prediction | `build_predictor_blocks`, `evaluate_prediction` | Recorded predictor definitions, outcome/group/block columns, CV, estimator, resolved search grid, permutation choices and uncertainty settings. |

Prediction results created directly through the package must record
`settings.predictor_definitions` and `settings.outcome` to be replayable. These are
recorded automatically by the V2 Modeling page. Raw matrix hashes alone cannot
reconstruct unnamed feature engineering.

Deterministic scale and text-count inputs are reconstructed from their definitions.
Full-sample factor scores can be recreated for descriptive use, but their prediction
block retains `kind='factor_score'`: `FactorFeatures` refits the saved Pearson EFA
inside each predictive training fold. The replay adapter does not substitute PCA or
reuse full-sample loadings for validation. Spearman predictive factor scores remain
unsupported pending a validated training-only out-of-sample rank mapping.

Unknown legacy analyses and custom derived-variable definitions are explicitly
unsupported for automatic replay until a tested adapter is added. Their selected
report tables and figures can still be exported. Reproduction script execution does
not depend on Streamlit session state.

### Verification

Numerical tests rebuild scoring, reliability, EFA, and paired prediction with
training-fold factor features from a fresh project and compare output tables with
the originals. A generated `reproduce.py` is executed in a separate process while
Streamlit imports are disabled. Dataset tests compare values, dtypes, categories,
timestamps, row identities and exact hashes across JSON roundtrips. Report tests
cover selected/stale handling, escaped user text, bounded rendered tables, safe ZIP
paths, Data exploration replay and explicit unsupported replay states.

Downloaded language models and full BERTopic optimization are dependency-conditional
replay paths. Their presence in the adapter list does not imply that every remote
model/hardware combination was executed during the numeric replay fixture tests.
