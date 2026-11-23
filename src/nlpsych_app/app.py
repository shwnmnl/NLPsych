"""Canonical V2 application shell; science is delegated to nlpsych."""
from __future__ import annotations
import base64
import hashlib
import io
from importlib.resources import files
from pathlib import Path
import sys
_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import numpy as np
import pandas as pd
import streamlit as st
from nlpsych.project_io import load_project_archive
from nlpsych_app.state import PROJECT_KEY, get_project
from nlpsych_app.components import tab_strip

ASSETS = files("nlpsych_app") / "assets"


def demo_dataset() -> pd.DataFrame:
    """Synthetic fixture with repeated observations and questionnaire items."""
    rng = np.random.default_rng(42)
    n = 80
    texts = ["I spent time outside and noticed the changing light.",
             "The task took concentration. I worked through each step.",
             "I spoke with a friend about our plans for the week.",
             "Today was quiet, with time to read and reflect."]
    latent = rng.normal(size=n)
    frame = pd.DataFrame({"participant_id": np.repeat(np.arange(1, 41), 2),
                          "occasion": np.tile([1, 2], 40),
                          "response": [texts[i % 4] for i in range(n)],
                          "condition": np.tile(["A", "B", "B", "A"], 20),
                          "outcome": 10 + latent * 2 + rng.normal(size=n)})
    for i in range(1, 7):
        frame[f"items_{i}"] = np.clip(np.rint(3 + latent + rng.normal(size=n)), 1, 5)
    frame.loc[3, "items_2"] = np.nan
    frame.loc[7, "response"] = ""
    return frame


def read_dataset(data: bytes, name: str) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(io.BytesIO(data))
    if suffix not in {".csv", ".tsv"}:
        raise ValueError("Choose a CSV, TSV, or XLSX file.")
    return pd.read_csv(io.BytesIO(data), sep="\t" if suffix == ".tsv" else ",")


def _load_logo_bytes(filename: str = "NLPsych_logo.png") -> bytes:
    dev_path = Path(__file__).resolve().parents[2] / "assets" / filename
    if dev_path.exists():
        return dev_path.read_bytes()
    package_path = ASSETS / filename
    if package_path.is_file():
        return package_path.read_bytes()
    return b""


def _logo_data_uri() -> str:
    data = _load_logo_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("utf-8") if data else ""


def _documentation_link(label: str = "Open Documentation") -> bool:
    for candidate in ("src/nlpsych_app/pages/Docs.py", "pages/Docs.py"):
        try:
            st.page_link(candidate, label=label)
            return True
        except Exception:
            continue
    st.markdown(f"[{label}](Documentation)")
    return False


def _load_dataset_controls(project) -> None:
    uploaded = st.file_uploader(
        "Upload CSV/TSV/XLSX",
        type=["csv", "tsv", "xlsx"],
        key="dataset_upload",
        help="Upload one rectangular data file. CSV, TSV, and Excel workbooks are supported.",
    )
    use_demo = st.button(
        "Use demo data",
        key="use_demo",
        help="Load a synthetic repeated-observations dataset with text, outcomes, groups, and 1-5 questionnaire items.",
    )
    try:
        if uploaded is not None:
            data = uploaded.getvalue()
            fingerprint = hashlib.sha256(data).hexdigest() + uploaded.name
            if st.session_state.get("upload_fingerprint") != fingerprint:
                project.load_dataset(read_dataset(data, uploaded.name), uploaded.name)
                st.session_state["upload_fingerprint"] = fingerprint
                st.rerun()
        elif use_demo:
            project.load_dataset(demo_dataset(), "Synthetic repeated-observations demo")
            st.session_state["upload_fingerprint"] = "synthetic-demo-v2"
            st.rerun()
    except (ValueError, OSError, ImportError, UnicodeError) as error:
        st.error(f"The dataset could not be loaded: {error}")


def _project_upload(*, replace: bool) -> None:
    label = "Open NLPsych project" if not replace else "Replace session with a project file"
    uploaded = st.file_uploader(label, type=["nlpsych"], key="project_archive_upload",
                                help="Open a portable .nlpsych snapshot containing data, reusable variables, saved results, and project settings.")
    if uploaded is None:
        return
    button_label = "Open project" if not replace else "Open and replace current session"
    if st.button(button_label, key="project_archive_open", help="Validate the archive fully before replacing the current session."):
        try:
            restored = load_project_archive(uploaded.getvalue())
            st.session_state[PROJECT_KEY] = restored
            st.session_state["upload_fingerprint"] = "project:" + hashlib.sha256(uploaded.getvalue()).hexdigest()
            st.session_state["workspace_navigation"] = "Data"
            st.success(f"Opened {restored.name}.")
            st.rerun()
        except (ValueError, TypeError, OSError) as error:
            st.error(f"The project could not be opened: {error}")


def _landing(project) -> None:
    logo = _logo_data_uri()
    left, center, right = st.columns([1, 2, 1])
    with center:
        if logo:
            st.markdown(
                f"<p class='nlpsych-landing-logo'><img src='{logo}' width='150'></p>",
                unsafe_allow_html=True,
            )
        st.markdown("<h1 style='text-align:center;margin-bottom:0.25rem;'>NLPsych</h1>", unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center;color:#444;margin-bottom:1rem;'>"
            "Natural Language Psychometrics for exploratory text, measurement, structure, and prediction workflows."
            "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("How to use NLPsych"):
            st.markdown(
                """
                1. Upload a CSV/TSV/XLSX file or open the synthetic demo.
                2. Confirm variables in Data, then move through Measures, Language, Structure, Modeling, and Report as needed.
                3. Save analyses you want to revisit or include in the final report.
                """
            )
            _documentation_link("Read full documentation")
        _load_dataset_controls(project)
        st.markdown("<div class='nlpsych-or'><span>or</span></div>", unsafe_allow_html=True)
        _project_upload(replace=False)
    if project.dataset is not None:
        st.caption(f"Loaded {project.dataset_name}: {len(project.dataset):,} observations, {len(project.frame.columns)} working variables.")


def _sidebar(project) -> None:
    logo = _logo_data_uri()
    with st.sidebar:
        if logo:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
                  <img src="{logo}" width="36" height="36" style="border-radius:4px;">
                  <div style="font-weight:700;font-size:1.2rem;">NLPsych</div>
                </div>
                <div style="color:#666;font-size:0.9rem;margin-bottom:8px;"><i>Natural Language Psychometrics</i></div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### NLPsych")
        st.markdown(
            """
            <div class="nlpsych-sidebar-card">
              <div class="nlpsych-sidebar-title">About</div>
              <div class="nlpsych-sidebar-muted">Upload text-rich research data, create reusable variables, inspect language structure, compare models, and export reports.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        project.name = st.text_input(
            "Project title",
            project.name,
            key="project_name",
            help="This title appears at the top of the app and in exported reports.",
        )
        st.divider()
        if project.dataset is not None:
            st.caption("Controls")
            detail = tab_strip(
                ["Guided", "Full"], key="ui_detail_level",
                default=project.configurations.get("ui_detail_level", "Guided"), project=project,
                help="Guided shows the decisions most people need. Full reveals technical method and reproducibility controls without changing the analysis.",
            )
            project.configurations["ui_detail_level"] = detail or "Guided"
        _documentation_link()
        st.divider()
        if project.dataset is not None:
            st.caption(f"{project.dataset_name} · {len(project.dataset):,} observations · {len(project.frame.columns)} variables")
            st.caption(f"{len(project.analyses)} saved analyses")
            st.download_button(
                "Export working data",
                project.frame.to_csv(index=False).encode(),
                "nlpsych_data.csv",
                "text/csv",
                help="Download the current working table, including derived variables created in this session.",
            )
            def open_project_workspace():
                st.session_state["workspace_navigation"] = "Project"
            st.button("Save or open project", key="sidebar_project", on_click=open_project_workspace,
                      help="Open the Project workspace to download or restore a portable .nlpsych project file.")


def _project_header(project) -> None:
    stale = sum(saved.stale for saved in project.analyses.values())
    status = f"{len(project.frame):,} observations · {len(project.frame.columns)} working variables · {len(project.analyses)} saved results"
    if stale:
        status += f" · {stale} stale"
    st.markdown(
        f"<div class='nlpsych-project-header'><div><strong>{project.name}</strong>"
        f"<small>{project.dataset_name}</small></div><span>{status}</span></div>",
        unsafe_allow_html=True,
    )


WORKSPACES = {
    "Data": "data", "Measures": "measures", "Language": "language",
    "Structure": "structure", "Modeling": "modeling", "Report": "report", "Project": "project",
}


def _workspace_navigation(project) -> str:
    query = st.query_params.get("workspace")
    by_slug = {slug: label for label, slug in WORKSPACES.items()}
    if "workspace_navigation" not in st.session_state:
        st.session_state["workspace_navigation"] = by_slug.get(query, "Data")
    elif query in by_slug and st.session_state.get("workspace_query_seen") != query:
        st.session_state["workspace_navigation"] = by_slug[query]
    selected = tab_strip(
        list(WORKSPACES), key="workspace_navigation", default="Data", project=project,
        help="Move between project workspaces. Unfinished control values remain available when you return.",
    )
    st.query_params["workspace"] = WORKSPACES[selected]
    st.session_state["workspace_query_seen"] = WORKSPACES[selected]
    return selected


def main() -> None:
    st.set_page_config(page_title="NLPsych", page_icon="◦", layout="wide", initial_sidebar_state="collapsed")
    st.markdown("""<style>
        .block-container {padding-top: .75rem; max-width: 1500px;}
        h1 {font-size: 2rem !important;}
        h2 {font-size: 1.5rem !important;}
        h3 {font-size: 1.2rem !important;}
        [data-testid='stMetricValue'] {font-size: 1.6rem;}
        [data-testid='stSidebar'] {border-right: 1px solid #ddd;}
        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"], section[data-testid="stSidebar"] .stSidebarNav {display: none;}
        section[data-testid="stSidebar"] .block-container,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top:0 !important;}
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            height:2rem !important;
            min-height:2rem !important;
            padding:.2rem .65rem !important;
        }
        .nlpsych-landing-logo {
            text-align:center;
            padding-top:3rem;
            margin:0 0 .35rem;
            line-height:0;
            overflow:visible;
        }
        .nlpsych-sidebar-card {background:#fff;border:1px solid #e6e8eb;border-radius:8px;padding:12px 14px;margin:10px 0;}
        .nlpsych-sidebar-title {font-weight:700;margin-bottom:6px;}
        .nlpsych-sidebar-muted {color:#666;font-size:.9rem;}
        .nlpsych-note-card {background:#fff;border:1px solid #e6e8eb;border-radius:8px;padding:12px 14px;margin:.75rem 0;}
        .nlpsych-note-title {font-weight:700;margin-bottom:4px;}
        .nlpsych-note-body {color:#4f5965;font-size:.92rem;}
        .nlpsych-or {display:flex;align-items:center;gap:.75rem;color:#7a828c;margin:.65rem 0;}
        .nlpsych-or:before,.nlpsych-or:after {content:'';height:1px;background:#e2e5e9;flex:1;}
        .nlpsych-project-header {display:flex;align-items:flex-end;justify-content:space-between;gap:1rem;
            border-bottom:1px solid #e1e4e8;padding:.35rem 0 .8rem;margin-bottom:.6rem;}
        .nlpsych-project-header strong {display:block;font-size:1.28rem;line-height:1.25;}
        .nlpsych-project-header small,.nlpsych-project-header span {color:#69727d;font-size:.84rem;}
        .nlpsych-step {display:flex;align-items:center;gap:.55rem;margin:1.15rem 0 .15rem;}
        .nlpsych-step span {display:inline-grid;place-items:center;width:1.55rem;height:1.55rem;border-radius:50%;
            background:#27364a;color:white;font-size:.78rem;font-weight:700;}
        .nlpsych-workspace-nav [data-testid="stButtonGroup"] {margin:.2rem 0 1rem;}
        .nlpsych-workspace-nav [data-testid="stButtonGroup"] button {min-height:3rem;padding:.65rem 1rem;}
        .nlpsych-workspace-nav [data-testid="stButtonGroup"] button p {font-size:1.08rem;font-weight:650;}
        .st-key-workspace_navigation_bar [data-testid="stHorizontalBlock"] button {min-height:3rem;padding:.6rem .35rem;}
        .st-key-workspace_navigation_bar [data-testid="stHorizontalBlock"] button p {font-size:1.04rem;font-weight:650;}
        /* Nested workflow tabs remain compact; the app-level navigation is more prominent. */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {gap:.15rem;}
        [data-testid="stTabs"] [data-baseweb="tab"] {font-size:.92rem;padding:.45rem .7rem;}
        [data-testid="stTabs"] [data-baseweb="tab"] p {font-size:inherit;}
        .st-key-workspace_navigation [data-testid="stTabs"] > [data-baseweb="tab-list"] {
            gap:.4rem;
            border-bottom:1px solid #d9dde3;
        }
        .st-key-workspace_navigation [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"],
        .st-key-workspace_navigation [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"] p {
            font-size:1.24rem !important;
            font-weight:700 !important;
        }
        .st-key-workspace_navigation [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"] {
            min-height:3.25rem;
            padding:.8rem 1.1rem;
        }
        .st-key-workspace_navigation [data-testid="stTabs"] [data-testid="stTabs"] > [data-baseweb="tab-list"] {
            gap:.15rem;
            border-bottom:0;
        }
        .st-key-workspace_navigation [data-testid="stTabs"] [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"],
        .st-key-workspace_navigation [data-testid="stTabs"] [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"] p {
            font-size:.9rem !important;
            font-weight:500 !important;
        }
        .st-key-workspace_navigation [data-testid="stTabs"] [data-testid="stTabs"] > [data-baseweb="tab-list"] > [data-baseweb="tab"] {
            min-height:2.5rem;
            padding:.4rem .65rem;
        }
        </style>""", unsafe_allow_html=True)
    project = get_project(st.session_state)
    _sidebar(project)
    if project.dataset is None:
        _landing(project)
        return
    _project_header(project)
    from nlpsych_app.state.widgets import control_scope
    from nlpsych_app.pages import data, language, measures, modeling, report, saved, structure
    with st.container(key="workspace_navigation_bar"):
        st.markdown("<div class='nlpsych-workspace-nav'>", unsafe_allow_html=True)
        workspace = _workspace_navigation(project)
        st.markdown("</div>", unsafe_allow_html=True)
    renderers = {"Data": data.render, "Measures": measures.render, "Language": language.render,
                 "Structure": structure.render, "Modeling": modeling.render, "Report": report.render,
                 "Project": saved.render}
    with control_scope(project):
        renderers[workspace](project)


if __name__ == "__main__":
    main()
