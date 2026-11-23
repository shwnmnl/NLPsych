"""Streamlit state binding; the project itself remains usable from Python."""
from nlpsych.project import DerivedVariable, ProjectState, VariableRole

PROJECT_KEY = "nlpsych_project"


def get_project(session):
    if PROJECT_KEY not in session:
        session[PROJECT_KEY] = ProjectState()
    return session[PROJECT_KEY]


LEGACY_RESULT_KEYS = (
    "stats_df", "overall", "stats_opts", "meta_df", "embeddings", "texts", "embedding_opts",
    "projection_opts", "embed_opts", "plot_df", "topic_model", "topic_assignments_df",
    "topic_summary_df", "cluster_opts", "topic_repr_opts", "topic_plot_fig", "topic_plot_kind",
    "topic_plot_opts", "results_df", "preds", "model_opts",
)


def synchronize_legacy(session, project):
    """Invalidate single-result V1 caches on any data or role revision."""
    if session.get("nlpsych_legacy_revision") != project.revision:
        for key in LEGACY_RESULT_KEYS:
            session.pop(key, None)
        session["nlpsych_legacy_revision"] = project.revision
