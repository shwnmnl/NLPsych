"""Reviewer-facing contents of a .nlpsych project file.

A .nlpsych file is the single artifact that accompanies a study: the dataset, every saved
analysis and, added here, a plain-language README, a machine-readable manifest of every
analysis configuration with software versions, and a rendered copy of each saved report.
Someone who receives the file can open it in NLPsych or check it with ``nlpsych-replay``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("nlpsych")
    except PackageNotFoundError:
        return "unknown"


def reproducibility_members(project) -> dict[str, str]:
    """Extra archive members: README.md, reproducibility/manifest.json and reports/*.html."""
    from .composition import render_composed_html
    from .manifest import build_manifest, safe_artifact_name
    from .reproduce import replay_capability

    members: dict[str, str] = {}
    manifest = build_manifest(project)
    members["reproducibility/manifest.json"] = json.dumps(manifest, indent=2, ensure_ascii=False)

    report_lines, skipped = [], []
    for saved in project.analyses.values():
        if saved.analysis_type != "report":
            continue
        path = f"reports/{safe_artifact_name(saved.name)}.html"
        try:
            members[path] = render_composed_html(project, saved.result)
            report_lines.append(f"- `{path}`: {saved.name}")
        except (KeyError, ValueError) as error:
            skipped.append(f"- {saved.name}: not rendered ({error})")

    rows = []
    for saved in project.analyses.values():
        if saved.analysis_type == "report":
            continue
        replay = replay_capability(saved.result)["status"]
        state = "stale" if saved.stale else replay
        rows.append(f"| {saved.name} | {saved.analysis_type} | {state} |")

    version = _version()
    exported = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    members["README.md"] = "\n".join(
        [
            f"# {project.name}: NLPsych project file",
            "",
            f"Exported by NLPsych {version} on {exported}. This file is a ZIP archive.",
            "",
            "**It contains the complete dataset.** Share it only as your ethics approval and "
            "data-governance rules allow. To share results without the data, export the report "
            "on its own (HTML or Markdown) from the Report workspace.",
            "",
            "## Contents",
            "",
            "- `data/original.dataframe.json`: the dataset as uploaded",
            "- `project.json` and `objects/`: every saved analysis with its settings, results, "
            "tables and figures, plus variable roles and derived variables",
            "- `reproducibility/manifest.json`: every analysis configuration, the dataset "
            "fingerprint and the software versions used",
            *(
                ["- `reports/`: rendered copies of the saved reports:", *report_lines]
                if report_lines
                else []
            ),
            *(["", "Reports that could not be rendered:", *skipped] if skipped else []),
            "",
            "## Open it",
            "",
            "Install NLPsych, run `nlpsych-web`, and open this file from the start screen.",
            "",
            "## Check that the results reproduce",
            "",
            "```",
            f"pip install nlpsych=={version}",
            "nlpsych-replay this-file.nlpsych",
            "```",
            "",
            "`nlpsych-replay` re-runs every analysis that has a replay procedure and compares the "
            "re-run tables with the saved ones, reporting `matches`, `differs`, `not replayable` "
            "or `failed` for each. Analyses built on text embeddings need the same embedding "
            "models; locally cached models are used unless `--allow-model-downloads` is given.",
            "",
            "## Analyses",
            "",
            "| Analysis | Type | Replay |",
            "|---|---|---|",
            *rows,
            "",
            "Replay: `supported` can be re-run from this file; `conditional` additionally needs "
            "the recorded model files; `unsupported` has no replay procedure; `stale` means an "
            "input changed after the analysis was saved.",
            "",
        ]
    )
    return members
