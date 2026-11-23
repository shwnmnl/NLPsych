"""Validate the canonical Markdown resources shipped with the application."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "src" / "nlpsych_app" / "docs"
required = {
    "docs_home.md", "user_guide.md", "concepts.md", "data.md", "measures.md",
    "language.md", "structure.md", "modeling_v2.md", "reporting.md",
    "saved_analyses.md", "python_api.md", "development.md",
}
missing = sorted(name for name in required if not (source / name).is_file())
if missing:
    raise FileNotFoundError("Missing packaged documentation: " + ", ".join(missing))
