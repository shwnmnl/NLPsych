"""Shared shell and navigation for the multipage NLPsych documentation."""
from __future__ import annotations

import base64
from importlib.resources import files

import streamlit as st


DOC_PAGES = [
    ("Start here", "Documentation", "Docs.py", "Documentation"),
    ("Start here", "Getting Started", "Docs_Getting_Started.py", "Getting-Started"),
    ("Start here", "Core Concepts", "Docs_Concepts.py", "Concepts"),
    ("Workspace guides", "Data", "Docs_Data.py", "Data-Guide"),
    ("Workspace guides", "Measures", "Docs_Measures.py", "Measures-Guide"),
    ("Workspace guides", "Language", "Docs_Language.py", "Language-Guide"),
    ("Workspace guides", "Structure", "Docs_Structure.py", "Structure-Guide"),
    ("Workspace guides", "Modeling", "Docs_Modeling.py", "Modeling-Guide"),
    ("Workspace guides", "Reports", "Docs_Reports.py", "Reports-Guide"),
    ("Workspace guides", "Project & Files", "Docs_Saved.py", "Project-Guide"),
    ("Reference", "Python & API", "Docs_Python.py", "Python-API"),
    ("Reference", "Development & Validation", "Docs_Development.py", "Development"),
]


def _resource(path: str):
    return files("nlpsych_app") / path


def load_markdown(filename: str) -> str:
    resource = _resource(f"docs/{filename}")
    if resource.is_file():
        return resource.read_text(encoding="utf-8")
    return f"# Documentation unavailable\n\nThe packaged documentation file `{filename}` could not be found."


def _logo_uri() -> str:
    resource = _resource("assets/NLPsych_logo.png")
    if not resource.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(resource.read_bytes()).decode("utf-8")


def _page_path(filename: str) -> str:
    return f"src/nlpsych_app/pages/{filename}"


def _page_link(container, target: str, label: str, *, icon: str | None = None) -> None:
    """Render a registered page link, with a simple fallback for isolated page tests."""
    try:
        container.page_link(target, label=label, icon=icon)
    except KeyError:
        if target == "src/nlpsych_app/app.py":
            url = "/"
        else:
            filename = target.rsplit("/", 1)[-1]
            route = next((page[3] for page in DOC_PAGES if page[2] == filename), "Documentation")
            url = f"/{route}"
        prefix = f"{icon} " if icon else ""
        container.markdown(f"[{prefix}{label}]({url})")


def _configure(title: str) -> None:
    st.set_page_config(page_title=f"{title} · NLPsych", page_icon="📘", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] div[data-testid="stSidebarNav"],
        section[data-testid="stSidebar"] .stSidebarNav {display:none;}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:0.5rem;}
        .nlpsych-doc-kicker {color:#666; font-size:.92rem; margin-bottom:1.5rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _sidebar(active: str) -> None:
    logo = _logo_uri()
    with st.sidebar:
        if logo:
            st.markdown(
                f"<div style='text-align:center'><img src='{logo}' width='108'></div>"
                "<div style='text-align:center;font-weight:700;font-size:1.15rem'>NLPsych</div>"
                "<div style='text-align:center;color:#666;font-size:.85rem'>Documentation</div>",
                unsafe_allow_html=True,
            )
        _page_link(st, "src/nlpsych_app/app.py", "Back to NLPsych", icon="🏠")
        st.divider()
        current_group = None
        for group, label, filename, _ in DOC_PAGES:
            if group != current_group:
                st.markdown(f"**{group}**")
                current_group = group
            prefix = "• " if label == active else ""
            _page_link(st, _page_path(filename), prefix + label)


def _footer(active: str) -> None:
    labels = [page[1] for page in DOC_PAGES]
    if active not in labels:
        return
    index = labels.index(active)
    st.divider()
    left, right = st.columns(2)
    if index > 0:
        previous = DOC_PAGES[index - 1]
        _page_link(left, _page_path(previous[2]), f"← {previous[1]}")
    if index < len(DOC_PAGES) - 1:
        following = DOC_PAGES[index + 1]
        _page_link(right, _page_path(following[2]), f"{following[1]} →")


def render_document(title: str, filename: str, *, kicker: str = "") -> None:
    _configure(title)
    _sidebar(title)
    if kicker:
        st.markdown(f"<div class='nlpsych-doc-kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.markdown(load_markdown(filename))
    _footer(title)


def render_home() -> None:
    _configure("Documentation")
    _sidebar("Documentation")
    st.markdown(load_markdown("docs_home.md"))
    st.markdown("### Choose a route")
    cards = [
        ("Getting Started", "Load data and complete a first research workflow.", "Docs_Getting_Started.py"),
        ("Core Concepts", "Understand what the methods measure and what they cannot establish.", "Docs_Concepts.py"),
        ("Workspace Guides", "Open the guide matching the workspace you are using.", "Docs_Data.py"),
        ("Preserve Work", "Manage results, portable project files, and reproducibility bundles.", "Docs_Saved.py"),
    ]
    columns = st.columns(2)
    for index, (label, description, filename) in enumerate(cards):
        with columns[index % 2]:
            with st.container(border=True):
                st.markdown(f"#### {label}\n\n{description}")
                _page_link(st, _page_path(filename), f"Open {label}")
    _footer("Documentation")
