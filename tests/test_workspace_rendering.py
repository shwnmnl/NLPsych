"""Workflow smoke checks: configuration renders without triggering computation."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


DATA_SETUP = """
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project import ProjectState
if 'fixture_project' not in st.session_state:
    project = ProjectState()
    frame = pd.DataFrame({'participant_id': list(range(24)),
                          'response': ['This is a sufficiently long verbal response about a personal event.'] * 24,
                          'value': np.linspace(0, 8, 24), 'other': np.sin(np.arange(24)),
                          'condition': ['a', 'b'] * 12,
                          'scale_1': [1, 2, 3, 4] * 6, 'scale_2': [4, 3, 2, 1] * 6})
    project.load_dataset(frame)
    st.session_state['fixture_project'] = project
project = st.session_state['fixture_project']
"""


@pytest.mark.parametrize("workspace", ["descriptives", "language", "structure", "modeling", "report"])
def test_legacy_workspace_configuration_smoke(workspace):
    script = DATA_SETUP + f"\nfrom nlpsych_app.legacy import render_legacy\nrender_legacy({workspace!r}, project.frame, project.text_columns)\n"
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, [error.message for error in app.exception]


@pytest.mark.parametrize("numeric_only", [False, True])
def test_data_workspace_handles_text_and_numeric_only_projects(numeric_only):
    script = DATA_SETUP
    if numeric_only:
        script += "\nif 'response' in project.dataset:\n    project.load_dataset(project.dataset.drop(columns=['response']))\n"
    script += "\nfrom nlpsych_app.pages.data import render\nrender(project)\n"
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, [error.message for error in app.exception]
    app.button(key="nav_data_view_plots").click().run()
    for kind in ["Scatter", "Density", "Box", "Violin", "Correlation"]:
        app.selectbox(key="data_plot_kind").select(kind).run()
        assert not app.exception, [error.message for error in app.exception]
        failures = [warning.value for warning in app.warning if "cannot be drawn" in warning.value]
        assert not failures


def test_legacy_embedding_reuse_checks_content_and_row_identity():
    import numpy as np
    import pandas as pd
    from nlpsych_app.legacy import legacy_embeddings_match

    frame = pd.DataFrame({"text": ["first", "second"]}, index=[10, 20])
    state = dict(embedding_opts={"model_name": "fixture", "text_cols": ("text",)},
                 meta_df=pd.DataFrame({"source_column": ["text", "text"], "index": [10, 20]}),
                 texts=["first", "second"], embeddings=np.eye(2))
    assert legacy_embeddings_match(state, frame, ["text"], "fixture")
    assert not legacy_embeddings_match(state, frame, ["text"], "other")
    assert not legacy_embeddings_match(state, frame.iloc[::-1], ["text"], "fixture")
    changed = frame.copy()
    changed.loc[10, "text"] = "changed"
    assert not legacy_embeddings_match(state, changed, ["text"], "fixture")
