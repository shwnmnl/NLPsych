"""Build from an isolated source snapshot, excluding local data and stale build files."""
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runpy.run_path(str(root / "scripts" / "sync_docs.py"))
destination = root / "dist" / "v2"
destination.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix="nlpsych-release-") as temporary:
    source = Path(temporary)
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in", "requirements.txt", "streamlit_app.py"):
        shutil.copyfile(root / name, source / name)
    for name in ("src/nlpsych", "src/nlpsych_app", "docs", "tests", "scripts"):
        shutil.copytree(root / name, source / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"))
    subprocess.run([sys.executable, "-m", "build", "--no-isolation", "--outdir", str(destination)], cwd=source, check=True)
