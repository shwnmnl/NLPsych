"""End-to-end synthetic workspace transitions and predictor assembly."""
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from nlpsych.prediction import build_predictor_blocks
from nlpsych.shared import AnalysisResult


def test_representation_blocks_align_rows_and_fixed_scores_can_be_combined():
    frame = pd.DataFrame({"score": [1., 2., 3.], "target": [3., 4., 5.]}, index=[10, 20, 30])
    representation = AnalysisResult("representation", results={
        "embeddings": np.array([[1., 0.], [3., 2.], [8., 9.]]),
        "metadata": pd.DataFrame({"source_column": ["a", "b", "a"], "index": [20, 20, 10]})})
    matrices = build_predictor_blocks(frame, {"combined": {"variables": ["score"], "representations": ["rep"]}},
                                      representations={"rep": representation})
    matrix = matrices["combined"]
    assert matrix.index.tolist() == [10, 20, 30]
    assert matrix.loc[20, "embedding::rep::0"] == 2
    assert pd.isna(matrix.loc[30, "embedding::rep::0"])
    assert matrix.attrs["direct_columns"] == ["score", "embedding::rep::0", "embedding::rep::1"]


def test_modeling_page_runs_and_saves_numeric_analysis():
    script = '''
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
from nlpsych_app.pages.modeling import render
if 'project_fixture' not in st.session_state:
    rng = np.random.default_rng(42)
    project = ProjectState()
    x = rng.normal(size=36)
    project.load_dataset(pd.DataFrame({'outcome': 2*x+rng.normal(0,.2,36), 'predictor': x}))
    project.predictor_blocks['Study features'] = {'variables':['predictor'], 'representations':[]}
    st.session_state['project_fixture'] = project
    st.session_state['prediction_target'] = 'outcome'
render(st.session_state['project_fixture'])
'''
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, [e.message for e in app.exception]
    app.button(key="prediction_run").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    app.button(key="prediction_save").click().run()
    assert not app.exception, [e.message for e in app.exception]
    saved = list(app.session_state["project_fixture"].analyses.values())
    assert saved[0].analysis_type == "prediction"
    assert "outcome" in saved[0].result.inputs


def test_canonical_shell_loads_demo_and_navigates_independent_workspaces():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    assert not app.exception
    assert app.button(key="use_demo")
    assert not app.tabs
    app.button(key="use_demo").click().run()
    assert not app.exception, [e.message for e in app.exception]
    navigation = [app.button(key=f"nav_workspace_navigation_{name}") for name in
                  ("data", "measures", "language", "structure", "modeling", "report", "project")]
    assert all(navigation)
    labels = [button.label for button in app.button]
    assert "Help" not in labels and "Documentation" not in labels
    assert app.text_input(key="project_name")
    assert app.session_state["nlpsych_project"].dataset is not None


def test_unsaved_methodological_controls_survive_workspace_navigation():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    app.button(key="nav_workspace_navigation_language").click().run()
    app.button(key="nav_ui_detail_level_full").click().run()
    app.selectbox(key="lang2_model_choice").select("Custom").run()
    app.text_input(key="lang2_model").input("local-custom-model").run()
    app.checkbox(key="lang2_local").check().run()
    assert not app.exception, [e.message for e in app.exception]
    assert app.selectbox(key="lang2_model_choice").value == "Custom"
    assert app.text_input(key="lang2_model").value == "local-custom-model"
    assert app.checkbox(key="lang2_local").value is True


def test_demo_scale_preview_uses_detected_item_bounds():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    app.button(key="data_family_accept_items").click().run()
    app.button(key="nav_workspace_navigation_measures").click().run()
    app.selectbox(key="measure_scale_Create a scalefamily").select("items").run()
    app.button(key="measure_scale_Create a scalepreview").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    result = app.session_state["nlpsych_project"].configurations["measures.scale_preview"]
    ranges = result.settings["item_ranges"]
    assert ranges["items_1"] == (1.0, 5.0) or ranges["items_1"] == [1.0, 5.0]
    assert "scale_score" in result.tables["scores"].columns


def test_measure_scores_join_working_data_and_modeling_outcomes():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    app.button(key="data_family_accept_items").click().run()
    app.button(key="nav_workspace_navigation_measures").click().run()
    labels = [button.label for button in app.button]
    assert "Scale builder" in labels
    assert "Exploratory factors" in labels
    assert "Reliability" not in labels

    app.selectbox(key="measure_scale_Create a scalefamily").select("items").run()
    app.button(key="measure_scale_Create a scalepreview").click().run()
    assert "scale_score" in app.session_state["nlpsych_project"].frame
    app.button(key="measure_apply").click().run()

    project = app.session_state["nlpsych_project"]
    assert "scale_score" in project.frame
    assert project.roles["scale_score"].role == "continuous"
    app.button(key="nav_workspace_navigation_modeling").click().run()
    assert "scale_score" in app.selectbox(key="prediction_target").options
    assert not app.exception, [error.message for error in app.exception]


def test_factor_workspace_automatically_handles_mixed_items_and_adds_scores():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    app.button(key="data_family_accept_items").click().run()
    app.button(key="nav_workspace_navigation_measures").click().run()
    app.button(key="nav_measures_view_exploratory_factors").click().run()
    assert app.selectbox(key="efa_source").value == "Confirmed family · items"
    app.button(key="efa_assess").click().run()
    assert not app.exception, [error.message for error in app.exception]
    assessment = app.session_state["nlpsych_project"].configurations["measures.efa_assessment"]
    assert assessment.settings["correlation_used"] == "heterogeneous"
    app.button(key="efa_run").click().run()
    assert not app.exception, [error.message for error in app.exception]
    project = app.session_state["nlpsych_project"]
    result = project.configurations["measures.efa"]
    if "factor_scores" in result.tables:
        assert any(variable.kind == "factor_score" for variable in project.derived_variables.values())


def test_data_upload_prepares_linguistic_results_and_reusable_measures_automatically():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    project = app.session_state["nlpsych_project"]
    result = project.configurations["data.linguistic_descriptives"]["result"]
    assert result is not None
    assert "response__word_count" in project.frame
    assert "response__mean_word_length" in project.frame
    app.button(key="nav_data_view_descriptives").click().run()
    assert not app.exception, [error.message for error in app.exception]
    assert not result.tables["pos_composition"].empty
    assert not [button for button in app.button if button.label == "Compute linguistic descriptives"]
    assert not [button for button in app.button if button.label == "Add selected measures to working data"]


def test_data_explore_exposes_multipanel_mode():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    assert app.button(key="nav_data_view_plots").label == "Plots"
    app.button(key="nav_data_view_plots").click().run()
    app.button(key="nav_data_explore_mode_multipanel_figure").click().run()
    assert not app.exception, [error.message for error in app.exception]
    assert app.selectbox(key="data_panel_layout").options
    assert app.button(key="data_panel_add")
    assert app.button(key="data_multipanel_save").label == "Save to report"


def test_figure_board_keeps_panel_types_independent():
    app = AppTest.from_file("streamlit_app.py", default_timeout=60).run()
    app.button(key="use_demo").click().run()
    app.button(key="nav_data_view_plots").click().run()
    app.button(key="nav_data_explore_mode_multipanel_figure").click().run()
    first, second = app.session_state["data_multipanel_ids"][:2]
    app.selectbox(key=f"data_panel_{first}_kind").select("Correlation").run()
    app.button(key=f"data_panel_select_{second}").click().run()
    app.selectbox(key=f"data_panel_{second}_kind").select("Scatter").run()
    assert app.session_state["data_multipanel_specs"][first]["kind"] == "Correlation"
    assert app.session_state["data_multipanel_specs"][second]["kind"] == "Scatter"
    app.button(key=f"data_panel_select_{first}").click().run()
    assert app.selectbox(key=f"data_panel_{first}_kind").value == "Correlation"
    assert not app.exception, [error.message for error in app.exception]


def test_modeling_preflight_reduces_group_folds_before_run():
    script = '''
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
from nlpsych_app.pages.modeling import render
if 'project_fixture' not in st.session_state:
    x = np.arange(6, dtype=float)
    project = ProjectState()
    project.load_dataset(pd.DataFrame({'participant_id': ['a'] * 3 + ['b'] * 3,
                                       'outcome': x + 0.1,
                                       'predictor': x}))
    st.session_state['project_fixture'] = project
    st.session_state['prediction_target'] = 'outcome'
    st.session_state['prediction_task_outcome'] = 'regression'
    st.session_state['prediction_group'] = 'participant_id'
render(st.session_state['project_fixture'])
'''
    app = AppTest.from_string(script, default_timeout=60).run()
    app.number_input(key="prediction_folds").set_value(5).run()
    app.button(key="prediction_run").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    result = app.session_state["project_fixture"].configurations["prediction_current"]["result"]
    assert result.settings["requested_outer_folds"] == 5
    assert result.settings["cv"]["folds"] == 2
    assert result.settings["folds_auto_adjusted"] is True


def test_saved_configuration_can_be_duplicated_replayed_and_excluded_from_report():
    script = '''
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
from nlpsych.measures import ScaleSpec, score_scale
from nlpsych_app.pages.saved import render
if 'project_fixture' not in st.session_state:
    project = ProjectState()
    project.load_dataset(pd.DataFrame({'a':[1.,2.,3.], 'b':[3.,2.,1.]}))
    project.save_analysis(score_scale(project.frame, ScaleSpec('score',('a','b'))), 'Original scoring')
    st.session_state['project_fixture'] = project
render(st.session_state['project_fixture'])
'''
    app = AppTest.from_string(script, default_timeout=60).run()
    identifier = next(iter(app.session_state["project_fixture"].analyses))
    app.button(key=f"saved_duplicate_{identifier}").click().run()
    draft = next(iter(app.session_state["project_fixture"].configurations["analysis_drafts"]))
    app.button(key=f"draft_run_{draft}").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]
    assert len(app.session_state["project_fixture"].analyses) == 2
    app.checkbox(key=f"saved_include_{identifier}").uncheck().run()
    assert not app.session_state["project_fixture"].analyses[identifier].include_in_report
