# Python and API reference

NLPsych separates scientific functions from the Streamlit interface. Analyses can
be run directly in Python and stored in the same project-state model used by the app.

## Installation

Install the library and application dependencies from the project environment:

```bash
pip install -e .
```

Launch the application with:

```bash
nlpsych-app
```

or:

```bash
streamlit run streamlit_app.py
```

## Project state

```python
import pandas as pd
from nlpsych.project import ProjectState

project = ProjectState(name="Example study")
project.load_dataset(pd.read_csv("study.csv"), "study.csv")
frame = project.frame
```

`ProjectState.dataset` retains the uploaded table. `ProjectState.frame` combines it
with applied derived variables. Saved results and derived variables retain explicit
input dependencies.

Portable app projects use a safe, versioned archive rather than Python object
serialization:

```python
from nlpsych.project_io import build_project_archive, load_project_archive

payload = build_project_archive(project)
restored = load_project_archive(payload)
```

The loader validates member paths, sizes, checksums, schemas, variable alignment,
and dependency references before returning a new `ProjectState`. Runtime-only fitted
objects are recorded as omissions and are never unpickled.

## Measures

```python
from nlpsych.measures import ScaleSpec, apply_scale

spec = ScaleSpec(
    "wellbeing",
    ("item_1", "item_2", "item_3"),
    minimum=1,
    maximum=5,
    reverse_items=("item_2",),
)
result = apply_scale(project, spec)
```

The package also exposes dimensionality assessment, exploratory factor analysis,
and reliability functions. Reliability remains available as an API method even
though it is not a primary V2 workspace.

## Language and structure

`nlpsych.language` provides model loading, token preview, representation generation,
projection diagnostics, robustness, and representation comparison. Saved
representations contain aligned embeddings, source/index metadata, and original
texts.

`nlpsych.structure` provides `fit_structure`, `run_stability`, `RerunSpec`, cluster
diagnostics, topic quality, and matching helpers. Structure functions accept saved
embeddings rather than re-encoding text.

## Prediction

```python
from nlpsych.prediction import CVConfig, evaluate_prediction

result = evaluate_prediction(
    {"study variables": project.frame[["age", "wellbeing"]]},
    project.frame["outcome"],
    task="regression",
    cv=CVConfig(scheme="kfold", folds=5),
)
```

Prediction preprocessing is fitted within training folds. Grouped validation,
baselines, tuning, feature selection, uncertainty, and permutation behavior are
configured explicitly.

## Structured results

Scientific functions return `AnalysisResult` objects containing settings, results,
tables, diagnostics, provenance, and figures. Save one with:

```python
saved = project.save_analysis(result, "Primary model")
```

## Reporting and replay

```python
from nlpsych.reporting import build_bundle, build_manifest, render_html

html = render_html(project, inline_tables=False, inline_figures=True)
manifest = build_manifest(project)
archive = build_bundle(project, include_data=False)
```

See the Reports guide for manifest contents, dataset serialization, supported replay
adapters, and model-download limitations.
