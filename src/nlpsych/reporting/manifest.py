"""Portable, non-executable reproducibility manifests and artifact bundles."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from nlpsych.shared import json_safe, software_versions, utc_now

from .dataset import serialize_dataset
from .render import render_html, render_markdown, selected_analyses


def safe_artifact_name(name):
    text = str(name)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")[:65] or "artifact"
    return stem + "_" + sha256(text.encode()).hexdigest()[:10]


def _source_state():
    """Inspect only a recognized source checkout, never an unrelated process cwd."""
    root = Path(__file__).resolve().parents[3]
    path = root / "pyproject.toml"
    state = {"version": None, "git_commit": None, "git_dirty": None}
    try:
        content = path.read_text()
        section = re.search(r"(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)", content)
        if not section or not re.search(
            r"(?m)^name\s*=\s*[\"\']nlpsych[\"\']\s*$", section.group(1)
        ):
            return state
        version = re.search(r"(?m)^version\s*=\s*[\"\']([^\"\']+)[\"\']", section.group(1))
        state["version"] = version.group(1) if version else None
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3
        )
        if completed.returncode == 0:
            state["git_commit"] = completed.stdout.strip()
            dirty = subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=3,
            )
            state["git_dirty"] = bool(dirty.stdout.strip()) if dirty.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return state


def build_manifest(project):
    from .reproduce import replay_capability

    selected = selected_analyses(project)
    source, versions = _source_state(), software_versions()
    analyses = []
    for entry in project.analyses.values():
        configuration = entry.configuration()
        configuration["replay"] = replay_capability(entry.result)
        analyses.append(configuration)
    return json_safe(
        {
            "schema_version": "nlpsych-project-manifest-2.0",
            "created_at": utc_now(),
            "project_name": project.name,
            "software_versions": versions,
            "nlpsych_version": source["version"] or versions.get("nlpsych", "unknown"),
            "installed_distribution_version": versions.get("nlpsych", "unknown"),
            "source_version": source["version"],
            "git_commit": source["git_commit"],
            "git_dirty": source["git_dirty"],
            "dataset": {
                "name": project.dataset_name,
                "data_hash": project.data_hash,
                "rows": len(project.dataset) if project.dataset is not None else 0,
                "columns": list(project.dataset.columns) if project.dataset is not None else [],
                "dtypes": {str(c): str(t) for c, t in project.dataset.dtypes.items()}
                if project.dataset is not None
                else {},
            },
            "roles": {name: asdict(role) for name, role in project.roles.items()},
            "derived_variables": {
                name: {"inputs": value.inputs, "definition": value.definition, "kind": value.kind}
                for name, value in project.derived_variables.items()
            },
            "scale_specs": project.scale_specs,
            "predictor_blocks": project.predictor_blocks,
            "confirmed_item_families": project.confirmed_item_families,
            "item_family_decisions": project.item_family_decisions,
            "text_languages": {
                name: asdict(value) for name, value in project.text_languages.items()
            },
            "audit_reviews": {name: asdict(value) for name, value in project.audit_reviews.items()},
            "report_analysis_ids": [entry.id for entry in selected],
            "analyses": analyses,
            "audit_diagnostics": project.audit.diagnostics if project.audit is not None else [],
            "replay_notes": [
                "Model downloads require an explicit replay flag; cached models are used by default.",
                "Recorded seeds and model revisions improve repeatability; hardware and dependency changes can change numerical output.",
                "Unsupported configurations and missing dependencies produce explicit replay statuses; no estimator is silently substituted.",
            ],
        }
    )


def reproduction_script():
    return '''"""Reproduce supported NLPsych analyses using public package APIs.
Run: python reproduce.py --data dataset.json --output reproduced
Use --allow-model-downloads only when model downloads are intended.
"""
from pathlib import Path
from nlpsych.reporting.reproduce import replay_cli

if __name__ == "__main__":
    replay_cli(Path(__file__).resolve().parent)
'''


def build_bundle(
    project,
    *,
    include_data=False,
    max_table_rows=200,
    inline_tables=True,
    inline_figures=True,
    table_placement="inline",
):
    """Return a ZIP in memory; raw uploaded data is included only on explicit request."""
    if project.dataset is None:
        raise ValueError("A dataset is required to export a reproducibility bundle.")
    manifest = build_manifest(project)
    manifest["dataset"]["included"] = bool(include_data)
    manifest["dataset"]["format"] = "nlpsych-dataframe-v1"
    artifacts, notes = [], []
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "report.html",
            render_html(
                project,
                max_table_rows=max_table_rows,
                inline_tables=inline_tables,
                inline_figures=inline_figures,
                table_placement=table_placement,
            ),
        )
        archive.writestr(
            "report.md",
            render_markdown(
                project,
                max_table_rows=max_table_rows,
                inline_tables=inline_tables,
                inline_figures=inline_figures,
                table_placement=table_placement,
            ),
        )
        archive.writestr("reproduce.py", reproduction_script())
        if include_data:
            archive.writestr("dataset.json", serialize_dataset(project.dataset))
        if project.audit is not None:
            archive.writestr("tables/data_audit.csv", project.audit.columns.to_csv(index=False))
        numeric = project.frame.select_dtypes(include="number")
        if len(numeric.columns):
            archive.writestr("tables/descriptives.csv", numeric.describe().T.to_csv())
        for entry in selected_analyses(project):
            directory = "analyses/" + safe_artifact_name(entry.id)
            archive.writestr(
                directory + "/configuration.json",
                json.dumps(entry.configuration(), indent=2, ensure_ascii=False),
            )
            for name, table in entry.result.tables.items():
                path = directory + "/tables/" + safe_artifact_name(name) + ".csv"
                archive.writestr(path, table.to_csv(index=True))
                artifacts.append(
                    {"analysis_id": entry.id, "type": "table", "name": name, "path": path}
                )
            for name, figure in entry.result.figures.items():
                base = directory + "/figures/" + safe_artifact_name(name)
                if hasattr(figure, "to_plotly_json"):
                    import plotly.io as pio

                    path = base + ".html"
                    archive.writestr(
                        path, pio.to_html(figure, full_html=True, include_plotlyjs=True)
                    )
                elif hasattr(figure, "savefig"):
                    buffer = BytesIO()
                    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
                    path = base + ".png"
                    archive.writestr(path, buffer.getvalue())
                else:
                    notes.append(
                        f"Figure {entry.id}/{name} has unsupported type {type(figure).__name__}; it was not serialized."
                    )
                    continue
                artifacts.append(
                    {"analysis_id": entry.id, "type": "figure", "name": name, "path": path}
                )
        manifest["artifacts"] = artifacts
        manifest["export_notes"] = notes
        archive.writestr(
            "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
        )
        archive.writestr(
            "README.txt",
            "NLPsych reproducibility bundle\n\nOpen report.html or report.md. Full numerical tables are in analyses/.\n"
            "Install the NLPsych version/dependencies recorded in manifest.json. Run python reproduce.py --data dataset.json.\n"
            "If uploaded data was not included, supply the original CSV or NLPsych dataset JSON using --data.\n"
            "Model downloads require --allow-model-downloads. Replay records success, failure and unsupported configurations.\n"
            "Reports include selected current analyses. Manifest inventory also records excluded and stale analyses.\n",
        )
    return output.getvalue()
