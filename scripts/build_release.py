"""Build the sdist and wheel from a clean snapshot of the source tree.

Steps:
1. Build the React bundle into src/nlpsych_web/web_assets (it is not tracked in git).
2. Copy only the files a distribution needs into a temporary directory, so local
   data, caches and stale build output can never end up in the package.
3. Run `python -m build` there and write the results to dist/.

Requires Node.js/npm (for step 1) and the `build` package (pip install build).
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
destination = root / "dist"

subprocess.run(["npm", "ci"], cwd=root / "frontend", check=True)
subprocess.run(["npm", "run", "build:local"], cwd=root / "frontend", check=True)
if not (root / "src" / "nlpsych_web" / "web_assets" / "index.html").is_file():
    sys.exit("Frontend build did not produce src/nlpsych_web/web_assets/index.html")

destination.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix="nlpsych-release-") as temporary:
    source = Path(temporary)
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
        shutil.copyfile(root / name, source / name)
    for name in ("src/nlpsych", "src/nlpsych_web"):
        shutil.copytree(
            root / name,
            source / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
        )
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(destination)],
        cwd=source,
        check=True,
    )
