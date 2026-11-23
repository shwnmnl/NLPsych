# Getting started

## Start a project

Launch with `nlpsych-app` or `streamlit run streamlit_app.py`. The landing page
contains the dataset controls: upload a CSV, TSV, or XLSX file, or load the entirely
synthetic demo. The research workspaces appear after the data load succeeds.

Give the project a clear title in the sidebar. The sidebar also shows the active
dataset, result count, a link back to this documentation, and an export of the
current working data. Use **Project → Project file** to download a `.nlpsych` file
before closing the session. Opening that file later restores the dataset, working
variables, settings, results, tables, figures, notes, and dependency history.

Choose **Guided** in the sidebar for the decisions most workflows need. Choose
**Full controls** when the design requires detailed estimator, robustness, or
diagnostic settings. Switching views does not reset previously selected settings.

## 1. Check the data

Start in **Data → Dataset**. Review the checklist for missing values, duplicate
rows, possible identifiers, text variables, and questionnaire-like item families.
Confirm or override the suggested variable roles. Detection uses names and simple
distribution rules; it cannot determine what a variable means in your study.

Use **Descriptives** to review the linguistic variables prepared automatically during
upload. Available response-level measures are already in working data; language or
pipeline controls appear only when a decision is needed, and variable removal remains
in a collapsed management area. Use **Plots** for distributions, scatterplots,
and correlations. Saved figures become available in Reports. See the
[Data guide](/Data-Guide) for definitions and practical checks.

## 2. Construct questionnaire scores or factors

**Measures → Scale builder** turns a declared scoring rule into reusable project
variables. Select items, check their observed coding, and declare valid bounds and
reversed items. Advanced options cover permissible
missingness, prorating, subscales, and final transformations. **Compute scores**
adds the total and subscales to working data immediately. Review their distribution,
remove unwanted outputs in the management area, and save the result when it should
appear in reports.

**Exploratory factors** begins with factorability and dimensionality evidence. Use
the automatically selected Pearson/polyserial/polychoric matrix, scree plot, parallel analysis, and MAP result to identify
plausible candidate dimensions, then fit and compare explicitly named solutions.
Valid factor scores are added to the same working data as questionnaire scores. A
factor solution estimated on the full dataset is descriptive; predictive validation
refits eligible factor models inside each training fold. See the
[Measures guide](/Measures-Guide).

## 3. Represent and explore language

In **Language → Representations**, select text variables and a predefined model, or
choose Custom and enter an exact model identifier or local directory. Preview token
coverage before generating embeddings. Long-document strategies can change the
meaning of a representation, so inspect truncation and chunking information before
saving it.

In **Projections**, select a saved representation and a two- or three-dimensional
view. Appearance controls remain beside the plot so you can color by a project
variable, inspect wrapped response text on hover, filter points, and adjust the
figure while exploring it. Reducer-specific controls appear only when relevant;
robustness tools explain how much the view changes across seeds or parameter values.

**Compare models** generates two selected model representations directly from the
same texts and compares their geometry on aligned observations. You do not need to
create each representation on another tab first. See the
[Language guide](/Language-Guide).

## 4. Explore candidate structure

Select a saved representation in **Structure → Discovery**. The essential setup is
kept short: representation, reducer, minimum cluster size, solution name, and run.
Use advanced controls only when the research design calls for them.

After fitting, read the result in this order: overview, topic browser, document map,
topic relationships, then technical diagnostics. Add topic assignments to the
working data when they should be reused in exploration or modeling.

**Stability** repeats a saved discovery under bounded seed, bootstrap, or parameter
changes. Its plain-language summary separates convergence, membership agreement,
unmatched topics, changes in noise, and failed reruns. Stability describes
sensitivity to the chosen perturbation; it does not validate the substantive topic
labels. See the [Structure guide](/Structure-Guide).

## 5. Compare predictive models

The default **Modeling** workflow is guided: choose an outcome, select predictors,
choose a validation design, review the preflight panel, and run. Preflight reports
the detected task, usable observations, class or group counts, maximum valid folds,
selected folds, and estimated number of fits. When a requested fold count is plainly
impossible, the interface reduces it to a safe value and explains the change.

Named reusable predictor sets, tuning, feature selection, PCA, repeated validation,
conditional prediction intervals, and permutation inference remain under advanced
controls. Permutation options show an exchangeability warning and record the chosen
scheme; the interface does not require a jargon-heavy confirmation checkbox. See
the [Modeling guide](/Modeling-Guide) before interpreting held-out metrics or
permutation results.

## 6. Organize the project and report

**Project** is the shared home for working variables and saved results. Inspect where
a variable came from, open a result, add a researcher note, rename alternatives,
control report inclusion, export configurations, or duplicate a configuration as a
new draft. If an upstream representation or derived input changes, dependent
results remain visible but are marked stale. Use **Compare** to inspect compatible
saved alternatives side by side.

**Report** defaults to a narrative with selected figures. It describes recorded
methods, key results, and diagnostics without assigning universal qualitative labels.
Full tables remain downloadable artifacts and can be placed near the end of the
report when inline tables are requested. Export HTML or Markdown, a manifest, and a
reproducibility ZIP.

A `.nlpsych` project file and a reproducibility ZIP serve different purposes. The
project file resumes interactive work in the app. It uses validated JSON, arrays,
and figure specifications and never loads Python pickle objects. Runtime-only fitted
objects, such as an in-memory topic model, are recorded as omissions and may need to
be refit before a model-dependent action. The reproducibility ZIP is a shareable
research record with reports, complete table artifacts, a manifest, and replay
instructions. See [Project & Files](/Project-Guide) and
[Reports](/Reports-Guide) for details.

## Continue reading

Use [Core Concepts](/Concepts) for the reasoning behind measurement, projections,
validation, permutation, and provenance. The [Python & API guide](/Python-API)
shows how to run the same core operations without Streamlit.
