"""Safe, portable NLPsych project archives.

Project archives are ZIP containers made only from JSON, NumPy arrays, and Plotly
JSON. They never contain pickle files or executable code.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd

from nlpsych.project import AuditReview, DerivedVariable, ProjectState, TextLanguage, VariableRole
from nlpsych.reporting.dataset import deserialize_dataset, serialize_dataset
from nlpsych.shared import AnalysisResult, Diagnostic, SavedAnalysis

PROJECT_FORMAT = "nlpsych-project-1.0"
_MAX_FILES = 10_000
_MAX_UNCOMPRESSED = 512 * 1024 * 1024
_CONFIGURATION_KEYS = {
    "analysis_drafts",
    "widget_controls",
    "structure_topic_annotations",
    "language_projection",
    "language_robustness",
    "language_comparison",
    "ui_detail_level",
    "navigation",
    "data.linguistic_removed",
    "react_workspace_v1",
    "object_management_v1",
    "data.review_status_v1",
    "modeling_test_partitions_v1",
}


class _ArchiveWriter:
    def __init__(self) -> None:
        self.members: dict[str, bytes] = {}
        self.omissions: list[str] = []
        self.counter = 0

    def add(self, path: str, value: bytes | str) -> str:
        payload = value.encode("utf-8") if isinstance(value, str) else value
        self.members[path] = payload
        return path

    def encode(self, value: Any, path: str = "value") -> Any:
        if is_dataclass(value):
            return self.encode(asdict(value), path)
        if value is None or value is pd.NA or value is pd.NaT:
            return None
        if isinstance(value, (bool, str, int, np.integer)):
            return value.item() if isinstance(value, np.generic) else value
        if isinstance(value, (float, np.floating)):
            number = float(value)
            return number if np.isfinite(number) else {"$type": "float", "value": str(number)}
        if isinstance(value, (pd.Timestamp,)):
            return {"$type": "timestamp", "value": value.isoformat()}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                self.omissions.append(path + " (object array)")
                return {"$type": "runtime_omission", "python_type": "ndarray[object]"}
            name = f"objects/{self.counter:06d}.npy"
            self.counter += 1
            buffer = BytesIO()
            np.save(buffer, value, allow_pickle=False)
            self.add(name, buffer.getvalue())
            return {"$type": "ndarray", "path": name}
        if isinstance(value, pd.DataFrame):
            name = f"objects/{self.counter:06d}.dataframe.json"
            self.counter += 1
            self.add(name, serialize_dataset(value))
            return {"$type": "dataframe", "path": name}
        if isinstance(value, pd.Series):
            name = f"objects/{self.counter:06d}.series.json"
            self.counter += 1
            frame = value.to_frame(name=value.name if value.name is not None else "value")
            self.add(name, serialize_dataset(frame))
            return {"$type": "series", "path": name, "name": value.name}
        if isinstance(value, dict):
            return {str(key): self.encode(item, f"{path}.{key}") for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self.encode(item, f"{path}[{index}]") for index, item in enumerate(value)]
        if hasattr(value, "to_plotly_json"):
            import plotly.io as pio

            name = f"objects/{self.counter:06d}.plotly.json"
            self.counter += 1
            self.add(name, pio.to_json(value, pretty=False, validate=True))
            return {"$type": "plotly", "path": name}
        self.omissions.append(f"{path} ({type(value).__name__})")
        return {"$type": "runtime_omission", "python_type": type(value).__name__}


def _safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def build_project_archive(project: ProjectState, *, include_reproducibility: bool = True) -> bytes:
    """Build a portable project snapshot without executable serialization.

    By default the archive also carries a README, a reproducibility manifest and rendered
    reports (see nlpsych.reporting.project_file); they are checksummed like everything else
    and ignored when the project is loaded.
    """
    if project.dataset is None:
        raise ValueError("Load a dataset before exporting an NLPsych project.")
    writer = _ArchiveWriter()
    writer.add("data/original.dataframe.json", serialize_dataset(project.dataset))
    derived = {}
    for name, variable in project.derived_variables.items():
        derived[name] = {
            "values": writer.encode(variable.values, f"derived.{name}.values"),
            "inputs": list(variable.inputs),
            "definition": writer.encode(variable.definition, f"derived.{name}.definition"),
            "kind": variable.kind,
        }
    analyses = {}
    for identifier, saved in project.analyses.items():
        result = saved.result
        provenance = dict(result.provenance)
        encoded_results = writer.encode(result.results, f"analyses.{identifier}.results")
        result_omissions = [
            entry for entry in writer.omissions if entry.startswith(f"analyses.{identifier}.")
        ]
        if result_omissions:
            provenance["project_archive_runtime_omissions"] = result_omissions
        analyses[identifier] = {
            "name": saved.name,
            "id": saved.id,
            "created_at": saved.created_at,
            "include_in_report": saved.include_in_report,
            "stale": saved.stale,
            "stale_reason": saved.stale_reason,
            "researcher_note": saved.researcher_note,
            "data_hash": saved.data_hash,
            "dependencies": saved.dependencies,
            "result": {
                "analysis_type": result.analysis_type,
                "inputs": list(result.inputs),
                "settings": writer.encode(result.settings, f"analyses.{identifier}.settings"),
                "results": encoded_results,
                "diagnostics": [
                    asdict(item) if is_dataclass(item) else item for item in result.diagnostics
                ],
                "provenance": writer.encode(provenance, f"analyses.{identifier}.provenance"),
                "figures": writer.encode(result.figures, f"analyses.{identifier}.figures"),
                "tables": writer.encode(result.tables, f"analyses.{identifier}.tables"),
            },
        }
    configurations = {
        key: value for key, value in project.configurations.items() if key in _CONFIGURATION_KEYS
    }
    state = {
        "format": PROJECT_FORMAT,
        "name": project.name,
        "dataset_name": project.dataset_name,
        "data_hash": project.data_hash,
        "revision": project.revision,
        "roles": {name: asdict(role) for name, role in project.roles.items()},
        "derived_variables": derived,
        "scale_specs": writer.encode(project.scale_specs, "scale_specs"),
        "predictor_blocks": writer.encode(project.predictor_blocks, "predictor_blocks"),
        "confirmed_item_families": {
            name: list(columns) for name, columns in project.confirmed_item_families.items()
        },
        "item_family_decisions": dict(project.item_family_decisions),
        "text_languages": {name: asdict(value) for name, value in project.text_languages.items()},
        "audit_reviews": {name: asdict(value) for name, value in project.audit_reviews.items()},
        "configurations": writer.encode(configurations, "configurations"),
        "analyses": analyses,
        "runtime_omissions": writer.omissions,
    }
    writer.add(
        "project.json",
        json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
    )
    if include_reproducibility:
        from nlpsych.reporting.project_file import reproducibility_members

        for name, content in reproducibility_members(project).items():
            writer.add(name, content)
    checksums = {name: sha256(payload).hexdigest() for name, payload in writer.members.items()}
    writer.add(
        "manifest.json",
        json.dumps({"format": PROJECT_FORMAT, "checksums": checksums}, sort_keys=True),
    )
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name, payload in writer.members.items():
            archive.writestr(name, payload)
    return output.getvalue()


class _ArchiveReader:
    def __init__(self, members: dict[str, bytes]):
        self.members = members

    def read(self, path: str) -> bytes:
        try:
            return self.members[path]
        except KeyError as error:
            raise ValueError(f"Project archive is missing {path}.") from error

    def decode(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        kind = value.get("$type")
        if not kind:
            return {key: self.decode(item) for key, item in value.items()}
        if kind == "float":
            if value.get("value") not in {"inf", "-inf", "nan"}:
                raise ValueError("Project archive contains an invalid float marker.")
            return float(value["value"])
        if kind == "timestamp":
            return pd.Timestamp(value["value"])
        if kind == "runtime_omission":
            return None
        path = value.get("path", "")
        if not _safe_member(path):
            raise ValueError("Project archive contains an unsafe object path.")
        payload = self.read(path)
        if kind == "ndarray":
            return np.load(BytesIO(payload), allow_pickle=False)
        if kind == "dataframe":
            return deserialize_dataset(payload)
        if kind == "series":
            frame = deserialize_dataset(payload)
            series = frame.iloc[:, 0]
            series.name = value.get("name")
            return series
        if kind == "plotly":
            import plotly.io as pio

            return pio.from_json(payload.decode("utf-8"))
        raise ValueError(f"Project archive contains unsupported object type {kind!r}.")


def load_project_archive(data: bytes) -> ProjectState:
    """Validate and restore a portable project snapshot atomically."""
    try:
        with ZipFile(BytesIO(data), "r") as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_FILES or sum(item.file_size for item in infos) > _MAX_UNCOMPRESSED:
                raise ValueError("Project archive exceeds the supported size limits.")
            if any(not _safe_member(item.filename) for item in infos):
                raise ValueError("Project archive contains an unsafe path.")
            if len({item.filename for item in infos}) != len(infos):
                raise ValueError("Project archive contains duplicate paths.")
            members = {item.filename: archive.read(item.filename) for item in infos}
    except (BadZipFile, OSError, RuntimeError) as error:
        raise ValueError("This is not a valid NLPsych project archive.") from error
    try:
        manifest = json.loads(members["manifest.json"])
        state = json.loads(members["project.json"])
    except (KeyError, json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("Project archive metadata is missing or invalid.") from error
    if manifest.get("format") != PROJECT_FORMAT or state.get("format") != PROJECT_FORMAT:
        raise ValueError("This project archive uses an unsupported schema version.")
    checksums = manifest.get("checksums", {})
    if not isinstance(checksums, dict) or set(checksums) != set(members) - {"manifest.json"}:
        raise ValueError("Project archive file inventory is invalid.")
    if any(sha256(members[name]).hexdigest() != digest for name, digest in checksums.items()):
        raise ValueError("Project archive checksum validation failed.")
    reader = _ArchiveReader(members)
    dataset = deserialize_dataset(reader.read("data/original.dataframe.json"))
    project = ProjectState(name=str(state.get("name") or "Untitled project"))
    project.load_dataset(dataset, str(state.get("dataset_name") or "dataset"))
    if project.data_hash != state.get("data_hash"):
        raise ValueError("Project dataset fingerprint does not match the archive metadata.")
    roles = state.get("roles", {})
    # Loading a dataset may prepare automatic linguistic variables in newer
    # releases. Validate against the archive's own inventory so older archives
    # do not acquire unexpected required roles during restoration.
    expected_role_names = set(dataset.columns) | set(state.get("derived_variables", {}))
    if set(roles) != expected_role_names:
        raise ValueError("Project variable roles do not match the archived dataset.")
    project.roles = {name: VariableRole(**record) for name, record in roles.items()}
    project.derived_variables.clear()
    for name, record in state.get("derived_variables", {}).items():
        values = reader.decode(record["values"])
        if not isinstance(values, pd.Series) or not values.index.equals(dataset.index):
            raise ValueError(f"Derived variable {name!r} does not align with the dataset.")
        inputs = tuple(record.get("inputs", ()))
        if any(item not in dataset and item not in state["derived_variables"] for item in inputs):
            raise ValueError(f"Derived variable {name!r} has a missing dependency.")
        project.derived_variables[name] = DerivedVariable(
            name,
            values,
            inputs,
            reader.decode(record.get("definition", {})),
            record.get("kind", "derived"),
        )
    if any(name in dataset for name in project.derived_variables):
        raise ValueError("A derived variable attempts to overwrite uploaded data.")

    def visit(name: str, visiting: set[str], visited: set[str]) -> None:
        if name in visited:
            return
        if name in visiting:
            raise ValueError("Project archive contains a derived-variable dependency cycle.")
        visiting.add(name)
        for dependency in project.derived_variables[name].inputs:
            if dependency in project.derived_variables:
                visit(dependency, visiting, visited)
        visiting.remove(name)
        visited.add(name)

    checked: set[str] = set()
    for variable_name in project.derived_variables:
        visit(variable_name, set(), checked)
    project.scale_specs = reader.decode(state.get("scale_specs", {}))
    project.predictor_blocks = reader.decode(state.get("predictor_blocks", {}))
    project.confirmed_item_families = {
        str(name): tuple(columns)
        for name, columns in state.get("confirmed_item_families", {}).items()
    }
    if any(
        len(columns) < 2 or any(column not in dataset for column in columns)
        for columns in project.confirmed_item_families.values()
    ):
        raise ValueError("Project archive contains an invalid confirmed questionnaire family.")
    project.item_family_decisions = {
        str(name): str(decision)
        for name, decision in state.get("item_family_decisions", {}).items()
    }
    project.text_languages = {
        str(name): TextLanguage(**record)
        for name, record in state.get("text_languages", {}).items()
    }
    if any(name not in dataset for name in project.text_languages):
        raise ValueError("Project archive contains a language assignment for an unknown variable.")
    project.audit_reviews = {
        str(name): AuditReview(**record) for name, record in state.get("audit_reviews", {}).items()
    }
    project.configurations = reader.decode(state.get("configurations", {}))
    project.analyses.clear()
    for identifier, record in state.get("analyses", {}).items():
        result_record = record["result"]
        diagnostics = [Diagnostic(**item) for item in result_record.get("diagnostics", [])]
        result = AnalysisResult(
            analysis_type=result_record["analysis_type"],
            inputs=tuple(result_record.get("inputs", ())),
            settings=reader.decode(result_record.get("settings", {})),
            results=reader.decode(result_record.get("results", {})),
            diagnostics=diagnostics,
            provenance=reader.decode(result_record.get("provenance", {})),
            figures=reader.decode(result_record.get("figures", {})),
            tables=reader.decode(result_record.get("tables", {})),
        )
        if any(name not in project.frame for name in result.inputs):
            raise ValueError(f"Saved analysis {identifier!r} has a missing input.")
        saved = SavedAnalysis(
            name=record["name"],
            result=result,
            data_hash=record["data_hash"],
            dependencies=record.get("dependencies", {}),
            id=record.get("id", identifier),
            created_at=record["created_at"],
            include_in_report=bool(record.get("include_in_report", True)),
            stale=bool(record.get("stale", False)),
            stale_reason=record.get("stale_reason", ""),
            researcher_note=record.get("researcher_note", ""),
        )
        project.analyses[identifier] = saved
    if any(identifier != saved.id for identifier, saved in project.analyses.items()):
        raise ValueError("Saved analysis identifiers are inconsistent.")
    dependencies = {
        dependency
        for saved in project.analyses.values()
        for dependency in saved.result.provenance.get("analysis_dependencies", [])
    }
    if dependencies - set(project.analyses):
        raise ValueError("A saved analysis dependency is missing from the archive.")
    project.revision = int(state.get("revision", 0))
    project.refresh_staleness()
    return project
