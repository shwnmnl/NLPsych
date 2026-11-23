"""Packaged Streamlit entry point for the app and documentation pages."""
from __future__ import annotations

from pathlib import Path

import streamlit as st


PACKAGE_ROOT = Path(__file__).resolve().parent


def main() -> None:
    if hasattr(st, "navigation") and hasattr(st, "Page"):
        pages_root = PACKAGE_ROOT / "pages"
        navigation = st.navigation({
            "NLPsych": [
                st.Page(str(PACKAGE_ROOT / "app.py"), title="Main", default=True, url_path="")
            ],
            "Start here": [
                st.Page(str(pages_root / "Docs.py"), title="Documentation", url_path="Documentation"),
                st.Page(str(pages_root / "Docs_Getting_Started.py"), title="Getting Started", url_path="Getting-Started"),
                st.Page(str(pages_root / "Docs_Concepts.py"), title="Core Concepts", url_path="Concepts"),
            ],
            "Workspace guides": [
                st.Page(str(pages_root / "Docs_Data.py"), title="Data", url_path="Data-Guide"),
                st.Page(str(pages_root / "Docs_Measures.py"), title="Measures", url_path="Measures-Guide"),
                st.Page(str(pages_root / "Docs_Language.py"), title="Language", url_path="Language-Guide"),
                st.Page(str(pages_root / "Docs_Structure.py"), title="Structure", url_path="Structure-Guide"),
                st.Page(str(pages_root / "Docs_Modeling.py"), title="Modeling", url_path="Modeling-Guide"),
                st.Page(str(pages_root / "Docs_Reports.py"), title="Reports", url_path="Reports-Guide"),
                st.Page(str(pages_root / "Docs_Saved.py"), title="Project & Files", url_path="Project-Guide"),
            ],
            "Reference": [
                st.Page(str(pages_root / "Docs_Python.py"), title="Python & API", url_path="Python-API"),
                st.Page(str(pages_root / "Docs_Development.py"), title="Development & Validation", url_path="Development"),
            ],
        })
        navigation.run()
        return

    from nlpsych_app.app import main as app_main

    app_main()


if __name__ == "__main__":
    main()
