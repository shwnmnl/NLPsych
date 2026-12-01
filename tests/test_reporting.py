"""Structured report safety, provenance and executed package-only replay."""

import json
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
    build_manifest,
    default_blocks,
    make_report_result,
    methods_text,
    render_composed_html,
    replay_analysis,
    verify_project,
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


def test_reports_state_methods_without_evaluative_language_and_refuse_stale_sources(
    numeric_project,
):
    project = numeric_project
    sources = [entry.id for entry in project.analyses.values()]
    report = make_report_result(
        project, analysis_ids=sources, blocks=default_blocks(project, sources)
    )
    html = render_composed_html(project, report)
    assert "principal axis" in html
    assert "listwise-complete cohort" in html
    assert "good reliability" not in html
    prediction = next(
        e.result for e in project.analyses.values() if e.analysis_type == "prediction"
    )
    assert "3 outer kfold folds" in methods_text(prediction)
    stale = project.save_analysis(
        AnalysisResult("efa", inputs=("a",), results={"value": 91}), "Stale result"
    )
    stale.stale = True
    with pytest.raises(ValueError):
        make_report_result(
            project, analysis_ids=[stale.id], blocks=default_blocks(project, [stale.id])
        )


def test_user_strings_are_escaped_and_archive_paths_are_safe():
    from nlpsych.project_io import build_project_archive

    project = ProjectState(name="<script>alert('title')</script>")
    project.load_dataset(pd.DataFrame({"value": [1, 2, 3]}))
    result = AnalysisResult(
        "data_exploration",
        inputs=("value",),
        settings={"note": "```\n<script>oops</script>"},
        diagnostics=[Diagnostic("x", "<img src=x onerror=alert(1)>")],
        tables={"../../danger": pd.DataFrame({"text": ["<script>bad()</script>"]})},
    )
    saved = project.save_analysis(result, "<img src=x onerror=alert(1)>")
    report = make_report_result(
        project,
        analysis_ids=[saved.id],
        blocks=default_blocks(project, [saved.id]),
        researcher_note="<script>note()</script>",
    )
    html = render_composed_html(project, report)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "<img src" not in html
    project.save_analysis(report, "<script>report</script>")
    archive = ZipFile(BytesIO(build_project_archive(project)))
    assert all(
        ".." not in Path(path).parts and not path.startswith("/") for path in archive.namelist()
    )
    assert any(path.startswith("reports/") for path in archive.namelist())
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


def test_verification_reproduces_numeric_results_and_foldwise_factor_prediction(numeric_project):
    from nlpsych.project_io import build_project_archive, load_project_archive

    # Verify from the saved file, exactly as a reviewer would.
    reopened = load_project_archive(build_project_archive(numeric_project))
    checks = verify_project(reopened)
    assert set(checks.analysis_type) == {"scale_scoring", "reliability", "efa", "prediction"}
    assert (checks.status == "matches").all(), checks[["name", "status", "detail"]]


def test_nlpsych_replay_command_checks_a_saved_project_file(numeric_project, tmp_path, capsys):
    from nlpsych.project_io import build_project_archive
    from nlpsych.reporting.verify import main

    path = tmp_path / "study.nlpsych"
    path.write_bytes(build_project_archive(numeric_project))
    with pytest.raises(SystemExit) as exit_info:
        main([str(path), "--json", str(tmp_path / "replay.json")])
    assert exit_info.value.code == 0
    printed = capsys.readouterr().out
    assert "matches" in printed and "differs" not in printed
    assert json.loads((tmp_path / "replay.json").read_text())


def test_verification_reports_unsupported_and_failed_analyses_explicitly(numeric_project):
    unknown = numeric_project.save_analysis(
        AnalysisResult("unknown_algorithm", inputs=("a",)), "Unsupported"
    )
    checks = verify_project(numeric_project).set_index("id")
    assert checks.loc[unknown.id, "status"] == "not replayable"
    assert "No validated package replay adapter" in checks.loc[unknown.id, "detail"]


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
    saved = project.save_analysis(result, "Saved exploration")
    if kind == "Scatter":
        report = make_report_result(
            project, analysis_ids=[saved.id], blocks=default_blocks(project, [saved.id])
        )
        html = render_composed_html(project, report)
        # Figures render inline; the Plotly library is embedded exactly once.
        assert "Plotly.newPlot" in html
        assert html.count("nlpsych:plotly-library") == 1
    assert build_manifest(project)["analyses"][0]["replay"]["status"] == "supported"
