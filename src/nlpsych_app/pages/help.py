from pathlib import Path
import posixpath
import re
from nlpsych_app.state.widgets import st


def render(project):
    st.subheader("Working with NLPsych")
    st.markdown("Choose **Data** to inspect observations and confirm variable roles. "
                "Derived text measures and questionnaire scores become variables throughout the project. "
                "Use **Language**, **Structure**, and **Modeling** as independent workspaces. "
                "Save named results to compare them and include them in **Report**.")
    st.caption("Basic text counts use transparent Unicode rules. Advanced linguistic descriptives retain the spaCy workflow.")
    guides = {"User guide": "user_guide.md", "Concepts": "concepts.md", "Methods reference": "methods_reference.md",
              "Measures methods": "measures.md", "Language methods": "language.md", "Structure methods": "structure.md",
              "Modeling methods": "modeling_v2.md", "Reporting and replay": "reporting.md",
              "Developer architecture": "v2_architecture.md", "Dataset audit": "v2_audit.md",
              "Release validation": "release_validation.md", "UX validation": "v2_ux_validation.md",
              "Testing workflow": "testing_plan.md", "Implementation record": "v2/implementation_status.md",
              "V1 reference guide": "project_overview.md"}
    requested = st.query_params.get("guide")
    if requested in guides.values() and st.session_state.get("help_last_request") != requested:
        st.session_state["help_guide"] = next(k for k, v in guides.items() if v == requested)
        st.session_state["help_last_request"] = requested
    selected = st.selectbox("Documentation", list(guides), key="help_guide",
                            help="Choose a documentation guide to read.")
    roots = [Path(__file__).resolve().parents[3] / "docs", Path(__file__).resolve().parents[1] / "docs"]
    for root in roots:
        path = root / guides[selected]
        if path.exists():
            def help_link(match):
                target = posixpath.normpath(posixpath.join(posixpath.dirname(guides[selected]), match.group(1)))
                return f"](?guide={target})" if target in guides.values() else match.group(0)
            markdown = re.sub(r"\]\(([A-Za-z0-9_./-]+\.md)(?:#[^)]*)?\)", help_link, path.read_text())
            st.markdown(markdown)
            break
    else:
        st.info("This guide is not included in the current build. Run scripts/sync_docs.py before packaging.")
