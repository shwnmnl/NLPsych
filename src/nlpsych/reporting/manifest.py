"""Portable, non-executable reproducibility manifests and artifact bundles."""

from __future__ import annotations

import re
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from nlpsych.shared import json_safe, software_versions, utc_now

from .render import selected_analyses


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
