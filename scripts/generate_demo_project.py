"""Regenerate the example project shipped with the app.

    python scripts/generate_demo_project.py

Runs every workflow once on the synthetic dataset (see ``nlpsych_web.showcase``) and writes
``src/nlpsych_web/fixtures/demo_project.nlpsych``. Afterwards regenerate the public demo's
fixture with ``scripts/generate_web_fixture.py``.
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from nlpsych.project_io import build_project_archive  # noqa: E402
from nlpsych_web.demo import DEMO_PROJECT_FILE  # noqa: E402
from nlpsych_web.showcase import build_showcase, showcase_summary  # noqa: E402


def main() -> None:
    started = time.perf_counter()
    project = build_showcase().active_project
    payload = build_project_archive(project, include_reproducibility=False)
    DEMO_PROJECT_FILE.write_bytes(payload)
    print(showcase_summary(project).to_string(index=False))
    print(
        f"Wrote {DEMO_PROJECT_FILE} ({len(payload) / 1e6:.1f} MB) "
        f"in {time.perf_counter() - started:.0f} s"
    )


if __name__ == "__main__":
    main()
