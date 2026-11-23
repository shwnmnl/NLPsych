"""Multipage documentation routing and packaged-resource checks."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from nlpsych_app.docs_ui import DOC_PAGES, load_markdown


def test_documentation_catalog_has_unique_routes_and_packaged_sources():
    labels = [label for _, label, _, _ in DOC_PAGES]
    routes = [route for _, _, _, route in DOC_PAGES]
    scripts = [script for _, _, script, _ in DOC_PAGES]

    assert len(labels) == len(set(labels))
    assert len(routes) == len(set(routes))
    assert len(scripts) == len(set(scripts))
    assert labels == [
        "Documentation", "Getting Started", "Core Concepts", "Data", "Measures",
        "Language", "Structure", "Modeling", "Reports", "Project & Files",
        "Python & API", "Development & Validation",
    ]

    pages_root = Path("src/nlpsych_app/pages")
    for _, label, script, _ in DOC_PAGES:
        assert (pages_root / script).is_file(), label


def test_every_documentation_page_loads_its_packaged_markdown():
    source_by_script = {
        "Docs.py": "docs_home.md",
        "Docs_Getting_Started.py": "user_guide.md",
        "Docs_Concepts.py": "concepts.md",
        "Docs_Data.py": "data.md",
        "Docs_Measures.py": "measures.md",
        "Docs_Language.py": "language.md",
        "Docs_Structure.py": "structure.md",
        "Docs_Modeling.py": "modeling_v2.md",
        "Docs_Reports.py": "reporting.md",
        "Docs_Saved.py": "saved_analyses.md",
        "Docs_Python.py": "python_api.md",
        "Docs_Development.py": "development.md",
    }
    assert set(source_by_script) == {script for _, _, script, _ in DOC_PAGES}
    for filename in source_by_script.values():
        markdown = load_markdown(filename)
        assert markdown.startswith("# ")
        assert "Documentation unavailable" not in markdown


def test_documentation_home_renders_as_an_independent_page():
    app = AppTest.from_file("src/nlpsych_app/pages/Docs.py", default_timeout=30).run()
    assert not app.exception, [error.message for error in app.exception]
    body = "\n".join(element.value for element in app.markdown)
    assert "NLPsych Documentation" in body
    assert "Choose a route" in body


def test_workspace_guide_renders_without_loading_the_research_app():
    app = AppTest.from_file("src/nlpsych_app/pages/Docs_Data.py", default_timeout=30).run()
    assert not app.exception, [error.message for error in app.exception]
    body = "\n".join(element.value for element in app.markdown)
    assert "Data workspace" in body
    assert "Canonical working data" in body
