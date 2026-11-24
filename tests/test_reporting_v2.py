"""Structured report safety, provenance and executed package-only replay."""

import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from nlpsych.measures import (
    ScaleSpec,
    apply_scale,
    exploratory_factor_analysis,
    prepare_items,
    reliability,
)
from nlpsych.prediction import CVConfig, build_predictor_blocks, evaluate_prediction
from nlpsych.project import ProjectState
from nlpsych.reporting import (
    build_bundle,
    build_manifest,
    methods_text,
    render_html,
    render_markdown,
    replay_analysis,
    replay_project,
)
from nlpsych.reporting.dataset import read_dataset, serialize_dataset
from nlpsych.reporting.manifest import safe_artifact_name
from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash


@pytest.fixture
def numeric_project():
    rng = np.random.default_rng(778)
    latent = rng.normal(size=150)
    data = pd.DataFrame({name: latent + rng.normal(size=150) * 0.6 for name in "abcd"})
    data.b *= -1
    data["outcome"] = latent * 0.7 + rng.normal(size=150) * 0.5
    data.index = pd.Index([f"row-{i}" for i in range(len(data))], name="observation")
    project = ProjectState(name="Measurement study")
    project.load_dataset(data)
    spec = ScaleSpec("total", tuple("abcd"), minimum=-10, maximum=10, reverse_items=("b",))
    scoring = apply_scale(project, spec)
    project.save_analysis(scoring, "Score construction")
    project.save_analysis(
        reliability(project.frame, spec=spec, omega=False), "Internal consistency"
    )
    efa = exploratory_factor_analysis(
        prepare_items(project.frame, spec), spec.items, n_factors=1, parallel_iterations=20
    )
    efa.settings["scoring_spec"] = spec.to_dict()
    efa.provenance["input_hash"] = dataframe_hash(project.frame[list(spec.items)])
    project.save_analysis(efa, "One-factor candidate")
    project.add_derived(
        "latent_score",
        efa.tables["factor_scores"].factor_1,
        inputs=spec.items,
        definition={
            "analysis_type": "efa",
            "settings": efa.settings,
            "factor": "factor_1",
            "input_hash": efa.provenance["input_hash"],
        },
        kind="factor_score",
    )
    definitions = {"scale": {"variables": ["total"]}, "factors": {"variables": ["latent_score"]}}
    blocks = build_predictor_blocks(
        project.frame, definitions, derived_variables=project.derived_variables
    )
    prediction = evaluate_prediction(
        blocks, project.frame.outcome, task="regression", cv=CVConfig(folds=3)
    )
    prediction.inputs = ("outcome", "total", "latent_score")
    prediction.settings.update(
        predictor_definitions=definitions, outcome="outcome", group=None, permutation_block=None
    )
    project.save_analysis(prediction, "Predictive comparison")
    return project


def test_reports_include_data_methods_and_respect_stale_flags(numeric_project):
    project = numeric_project
    hidden = project.save_analysis(
        AnalysisResult("test", inputs=("a",), results={"value": 23}), "Hidden analysis"
    )
    hidden.include_in_report = False
    stale = project.save_analysis(
        AnalysisResult("test", inputs=("a",), results={"value": 91}), "Stale result"
    )
    stale.stale = True
    stale.stale_reason = "Input replaced"
    html, markdown = render_html(project), render_markdown(project)
    for content in (html, markdown):
        assert "Dataset" in content
        assert "Descriptive statistics" in content
        assert "Scoring specifications" in content
        assert "principal axis" in content
        assert "listwise-complete cohort" in content
        assert "Hidden analysis" not in content
        assert "Stale analyses excluded" in content
        assert "Input replaced" in content
    assert "good reliability" not in html
    prediction = next(
        e.result for e in project.analyses.values() if e.analysis_type == "prediction"
    )
    assert "3 outer kfold folds" in methods_text(prediction)


def test_narrative_report_mode_links_tables_without_inlining_rows():
    project = ProjectState(name="Narrative report")
    project.load_dataset(pd.DataFrame({"value": [1, 2, 3]}))
    result = AnalysisResult(
        "example",
        inputs=("value",),
        results={"statistic": 1.23},
        tables={"details": pd.DataFrame({"row_level_text": ["do-not-inline-this-row"]})},
    )
    project.save_analysis(result, "Example analysis")
    html = render_html(project, inline_tables=False, inline_figures=False)
    markdown = render_markdown(project, inline_tables=False, inline_figures=False)
    assert "do-not-inline-this-row" not in html
    assert "do-not-inline-this-row" not in markdown
    assert "analyses/" in html
    assert "details" in markdown
    bundle = ZipFile(BytesIO(build_bundle(project, inline_tables=False, inline_figures=False)))
    detail_paths = [
        name for name in bundle.namelist() if "/tables/details" in name and name.endswith(".csv")
    ]
    assert len(detail_paths) == 1
    assert "do-not-inline-this-row" in bundle.read(detail_paths[0]).decode("utf-8")


def test_user_strings_are_escaped_and_artifact_names_are_safe():
    project = ProjectState(name="<script>alert('title')</script>")
    project.load_dataset(pd.DataFrame({"value": [1, 2, 3]}))
    result = AnalysisResult(
        "example",
        inputs=("value",),
        settings={"note": "```\n<script>oops</script>"},
        diagnostics=[Diagnostic("x", "<img src=x onerror=alert(1)>")],
        tables={"../../danger": pd.DataFrame({"text": ["<script>bad()</script>"]})},
    )
    project.save_analysis(result, "<img src=x onerror=alert(1)>")
    html = render_html(project)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img src" not in html
    markdown = render_markdown(project)
    assert "````json" in markdown
    bundle = ZipFile(BytesIO(build_bundle(project)))
    assert "dataset.json" not in bundle.namelist()
    assert all(
        ".." not in Path(path).parts and not path.startswith("/") for path in bundle.namelist()
    )
    assert "/" not in safe_artifact_name("../../danger")


def test_dataset_codec_preserves_float_bits_types_and_row_identity(tmp_path):
    rng = np.random.default_rng(984)
    frame = pd.DataFrame(
        {
            "float": rng.normal(size=8),
            "integer": pd.array([1, None, 3, 4, 5, 6, 7, 8], dtype="Int64"),
            "category": pd.Categorical(["a", "b"] * 4, categories=["b", "a"], ordered=True),
            "text": pd.array(["hello", None] * 4, dtype="string"),
            "date": pd.date_range("2024-01-01", periods=8, tz="UTC"),
        },
        index=pd.Index([f"x{i}" for i in range(8)], name="row"),
    )
    frame.iloc[2, 0] = np.inf
    frame["object_numbers"] = pd.Series([1, None] * 4, index=frame.index, dtype=object)
    path = tmp_path / "dataset.json"
    path.write_text(serialize_dataset(frame))
    restored = read_dataset(path)
    pd.testing.assert_frame_equal(frame, restored)
    assert dataframe_hash(frame) == dataframe_hash(restored)


def test_manifest_captures_versions_definitions_and_complete_inventory(numeric_project):
    manifest = build_manifest(numeric_project)
    assert manifest["dataset"]["data_hash"] == numeric_project.data_hash
    assert manifest["software_versions"]["python"]
    assert manifest["nlpsych_version"]
    assert "installed_distribution_version" in manifest
    assert "git_dirty" in manifest
    assert (
        manifest["derived_variables"]["latent_score"]["definition"]["settings"]["extraction"]
        == "pa"
    )
    assert manifest["scale_specs"]["total"]["reverse_items"] == ["b"]
    assert len(manifest["report_analysis_ids"]) == 4
    assert all(e["replay"]["status"] == "supported" for e in manifest["analyses"])
    json.dumps(manifest, allow_nan=False)


def test_public_replay_analysis_returns_fresh_result_without_mutation(numeric_project):
    entry = next(e for e in numeric_project.analyses.values() if e.analysis_type == "efa")
    before = entry.result.tables["loadings"].copy()
    rerun = replay_analysis(numeric_project, entry.configuration())
    assert rerun is not entry.result
    np.testing.assert_allclose(rerun.tables["loadings"], before)
    assert rerun.settings["scoring_spec"]["reverse_items"] == ("b",) or rerun.settings[
        "scoring_spec"
    ]["reverse_items"] == ["b"]
    assert len(numeric_project.analyses) == 4


def test_edited_configuration_records_actual_inputs_and_rejects_outcome_leakage(numeric_project):
    from nlpsych.measures import score_scale

    project = numeric_project
    original = project.save_analysis(
        score_scale(project.frame, ScaleSpec("draft", ("a", "b"), minimum=-10, maximum=10)),
        "Editable",
    )
    config = original.configuration()
    config["settings"]["items"] = ["c", "d"]
    rerun = replay_analysis(project, config)
    assert rerun.inputs == ("c", "d")
    saved = project.save_analysis(rerun, "Changed items")
    assert set(saved.dependencies) == {"c", "d"}
    prediction = next(
        entry for entry in project.analyses.values() if entry.analysis_type == "prediction"
    ).configuration()
    prediction["settings"]["predictor_definitions"] = {"changed": {"variables": ["a"]}}
    result = replay_analysis(project, prediction)
    assert set(result.inputs) == {"a", "outcome"}
    prediction["settings"]["predictor_definitions"] = {"leaked": {"variables": ["outcome"]}}
    with pytest.raises(ValueError, match="outcome"):
        replay_analysis(project, prediction)


def test_replay_project_reproduces_numeric_results_and_foldwise_factor_prediction(numeric_project):
    replayed, statuses = replay_project(build_manifest(numeric_project), numeric_project.dataset)
    assert all(status["status"] == "completed" for status in statuses), statuses
    for identifier, original in numeric_project.analyses.items():
        reproduced = replayed.analyses[identifier].result
        table = {
            "scale_scoring": "scores",
            "reliability": "item_statistics",
            "efa": "loadings",
            "prediction": "metrics",
        }[original.analysis_type]
        pd.testing.assert_frame_equal(
            original.result.tables[table],
            reproduced.tables[table],
            check_exact=False,
            atol=1e-9,
            rtol=1e-9,
        )
    assert replayed.derived_variables["latent_score"].kind == "factor_score"


def test_generated_script_executes_without_streamlit(tmp_path, numeric_project):
    with ZipFile(BytesIO(build_bundle(numeric_project, include_data=True))) as archive:
        archive.extractall(tmp_path)
    source = (tmp_path / "reproduce.py").read_text()
    assert "streamlit" not in source.lower()
    assert "pickle" not in source.lower()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    runner = "import runpy,sys; sys.modules['streamlit']=None; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
    outcome = subprocess.run(
        [sys.executable, "-c", runner, str(tmp_path / "reproduce.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert outcome.returncode == 0, outcome.stdout + outcome.stderr
    statuses = json.loads((tmp_path / "reproduced" / "replay_status.json").read_text())
    assert len(statuses) == 4 and all(s["status"] == "completed" for s in statuses)
    assert (tmp_path / "reproduced" / "report.html").exists()


def test_replay_hash_mismatch_and_unsupported_are_explicit(numeric_project):
    manifest = build_manifest(numeric_project)
    changed = numeric_project.dataset.copy()
    changed.iloc[0, 0] += 0.1
    with pytest.raises(ValueError, match="recorded hash"):
        replay_project(manifest, changed)
    entry = numeric_project.save_analysis(
        AnalysisResult("unknown_algorithm", inputs=("a",)), "Unsupported"
    )
    project, statuses = replay_project(
        build_manifest(numeric_project), numeric_project.dataset, analysis_ids=[entry.id]
    )
    assert not project.analyses
    assert statuses[0]["status"] == "failed"
    assert "not implemented" in statuses[0]["reason"]


@pytest.mark.parametrize(
    "kind", ["Scatter", "Correlation", "Histogram", "Density", "Box", "Violin"]
)
def test_data_exploration_replay_and_figure_exports(kind):
    project = ProjectState()
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "y": [2.0, 5.0, 3.0, 6.0, 9.0, 8.0]})
    project.load_dataset(frame)
    config = {
        "analysis_type": "data_exploration",
        "inputs": ["x", "y"],
        "settings": {
            "kind": kind,
            "x": "x",
            "y": "y" if kind == "Scatter" else None,
            "method": "pearson",
            "group": None,
            "facet": None,
            "appearance": {"title": "Example figure"},
            "bins": 5,
            "regression": True,
            "confidence_interval": True,
            "confidence": 0.95,
            "bandwidth": "scott",
        },
    }
    result = replay_analysis(project, config)
    assert len(result.figures["exploration"].data) > 0
    if kind == "Scatter":
        assert result.tables["summary"].iloc[0].correlation == pytest.approx(frame.x.corr(frame.y))
    if kind == "Correlation":
        pd.testing.assert_frame_equal(result.tables["summary"], frame.corr())
    project.save_analysis(result, "Saved exploration")
    if kind == "Scatter":
        html = render_html(project)
        assert "sandbox='allow-scripts'" in html
        bundle = ZipFile(BytesIO(build_bundle(project)))
        manifest = json.loads(bundle.read("manifest.json"))
        figures = [artifact for artifact in manifest["artifacts"] if artifact["type"] == "figure"]
        assert len(figures) == 1 and figures[0]["path"] in bundle.namelist()
    assert build_manifest(project)["analyses"][0]["replay"]["status"] == "supported"
