# User guide

## Start a research project

Launch with `nlpsych-app` or `streamlit run streamlit_app.py`. Upload CSV, TSV or
XLSX in the sidebar, or select the entirely synthetic demo. Name the project.
Workspaces are independently accessible; numeric-only data do not require text.
Projects and saved analyses remain in the current session. Export working data
and a reproducibility bundle before closing a session.

**Data → Dataset** shows the variable audit, missingness, duplicate responses,
candidate identifiers, possible item families and descriptive warnings. Confirm or
override variable roles. Detection uses naming and simple distribution heuristics;
it cannot determine what variables mean in your study.

**Data → Descriptives** automatically summarizes numeric and text length variables.
Missing text remains missing; blank responses have zero words and sentences.
`response__log_word_count` is the natural logarithm of one plus the basic word count.
Counts are defined by transparent Unicode rules, not language-specific segmentation.
The Advanced linguistic descriptives area retains spaCy filtering, lexical summaries
and exports from V1.

**Data → Explore** offers histogram, Gaussian density, box, violin, scatter and
correlation plots. Select grouping and panels if useful. Scatter OLS bands concern
the fitted mean under the stated independence/error assumptions. Appearance controls
change labels, theme, colors and sizes. Export HTML or use the figure toolbar for
SVG. Save a figure to make it available in history and Report.

## Construct scores and inspect measurement

In **Measures**, select items manually or from a detected family. Declare valid
item ranges, reversals, sum/mean scoring and permissible missingness. Prorating a
sum is an explicit assumption; preview scored rows before applying. Name subscales
and save scoring specifications. Edit a specification or create another score from
the same items. Generated columns appear throughout the project.

Inspect reliability and item diagnostics, then select an EFA estimator, correlation
type, factor count and rotation explicitly. Retention aids do not select the research
interpretation. Compare alternative saved solutions. Adding factor scores to data is
optional. Full-sample factor scores are descriptive; V2 predictive evaluation refits
their Pearson factor model within training folds. See [Measures methods](measures.md)
for listwise deletion, ordinal/CFA limitations, and score definitions.

## Inspect language representations

Choose a model and revision in **Language**, then inspect tokens before generation.
Loading a model may download weights. Inspect model limit, document coverage and
truncation. Choose ordinary truncation or explicit chunk averaging, confirm warnings
where required, and save a named representation. Several representations can coexist.

Inspect PCA variance, low-dimensional fidelity and bounded reducer robustness.
Compare spaces using shared documents and linked color variables. Distance-matrix
agreement has dependent entries; the UI does not turn those entries into independent
observations for a correlation test. See [Language methods](language.md).

## Explore and validate topic structure

Select a saved representation in **Structure**. Configure the reducer, clustering
and topic representation. Inspect words, documents, topic sizes, noise and diagnostic
metrics. Original BERTopic plotting controls remain available.

Validation reruns a bounded seed, bootstrap or parameter variation. It distinguishes
rerun failure, incomplete bootstrap coverage, unmatched topics and per-topic
membership agreement. A stable subset of topics need not imply a stable entire
solution. Save alternatives instead of overwriting them. See [Structure methods](structure.md).

## Compare predictive models

In **Modeling → Validation and comparison**, choose an outcome and confirm its task.
Define named predictor sets, such as study variables and study variables plus a saved
representation. Select the same outcome and validation design for their comparison.
Choose a participant group when the target is performance on new participants.
Dummy baselines are automatic.

Advanced settings include inner tuning, feature selection, PCA, repeated validation,
conditional prediction bootstrap intervals and permutation inference. Permutations
require an explicit exchangeability confirmation. Read the assumption, especially
for repeated observations. A confidence interval conditional on OOF predictions
does not include uncertainty from refitting models. See [Modeling methods](modeling_v2.md).

## Save, compare and reproduce

**Saved analyses** reopens the original figures, tables, diagnostics and provenance.
Rename results, toggle report inclusion, compare alternatives, export configuration,
or duplicate and edit a configuration to run a new analysis. Deleting an upstream
representation marks dependent analyses stale. Changing derived inputs similarly
invalidates affected results.

**Report** includes selected current analyses, with factual methods and results.
Export the report or a reproduction ZIP. Include input data only when appropriate;
otherwise supply the matching source data when running the exported script. Replay
uses the public Python package, recorded dependency IDs and configuration. Runtime
libraries and downloaded model revisions can affect reproducibility; inspect the
manifest and replay limitations. See [Reporting](reporting.md).

## Python examples

```python
import pandas as pd
from nlpsych.project import ProjectState
from nlpsych.measures import ScaleSpec, apply_scale
from nlpsych.prediction import CVConfig, evaluate_prediction

project = ProjectState(name="Example study")
project.load_dataset(pd.read_csv("study.csv"), "study.csv")
spec = ScaleSpec("score", ("item_1", "item_2"), minimum=1, maximum=5)
apply_scale(project, spec)
frame = project.frame
result = evaluate_prediction(
    {"study predictors": frame[["age", "score"]]}, frame["outcome"],
    task="regression", cv=CVConfig(scheme="group", folds=5),
    groups=frame["participant_id"],
)
result.inputs = ("age", "score", "outcome", "participant_id")
project.save_analysis(result, "Study predictors")
```

The example expects suitable columns and at least five groups; values and missingness
rules must be chosen for the actual study. API results can be used without Streamlit.
