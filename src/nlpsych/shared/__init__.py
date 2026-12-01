"""UI-independent result and diagnostic contracts used throughout NLPsych V2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib import metadata
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """Convert recorded configuration to JSON without serializing executable objects."""
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict(orient="split"))
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    raise TypeError(f"Cannot export configuration value of type {type(value).__name__}.")


def configuration_hash(value: Any) -> str:
    return sha256(
        json.dumps(json_safe(value), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def dataframe_hash(frame: pd.DataFrame) -> str:
    try:
        return _dataframe_hash(frame)
    except UnicodeError as error:
        raise ValueError(
            "Dataset text or labels contain an unpaired Unicode surrogate; provide valid Unicode before analysis."
        ) from error


def _dataframe_hash(frame: pd.DataFrame) -> str:
    """Content/schema/order hash; row identities form part of every analysis input."""
    digest = sha256()
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    digest.update(str([(str(c), str(d)) for c, d in frame.dtypes.items()]).encode())
    digest.update(str(frame.index.names).encode())
    digest.update(str(frame.index.dtype).encode())

    # pandas object hashing can equate a numeric scalar with its string form.
    # Preserve semantic scalar kinds so a type-changing upload invalidates caches.
    def scalar_kind(value):
        if value is None or value is pd.NA or value is pd.NaT or pd.isna(value):
            return "missing"
        if isinstance(value, (bool, np.bool_)):
            return "boolean"
        if isinstance(value, str):
            return "string"
        if isinstance(value, (int, float, complex, np.number)):
            return "number"
        return type(value).__name__

    for column in frame:
        if frame[column].dtype == object:
            kinds = frame[column].map(scalar_kind)
            digest.update(pd.util.hash_pandas_object(kinds, index=False).values.tobytes())
        elif isinstance(frame[column].dtype, pd.CategoricalDtype):
            digest.update(repr(frame[column].dtype).encode())
    if frame.index.dtype == object:
        digest.update(
            pd.util.hash_pandas_object(
                pd.Series(frame.index).map(scalar_kind), index=False
            ).values.tobytes()
        )
    return digest.hexdigest()


def software_versions() -> dict[str, str]:
    import platform

    versions = {"python": platform.python_version()}
    for name in (
        "nlpsych",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "sentence-transformers",
        "transformers",
        "umap-learn",
        "bertopic",
        "hdbscan",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    severity: str = "info"
    variables: tuple[str, ...] = ()

    def __post_init__(self):
        if self.severity not in {"info", "warning", "error", "success"}:
            raise ValueError("Diagnostic severity must be info, warning, error, or success.")


@dataclass
class AnalysisResult:
    analysis_type: str
    inputs: tuple[str, ...] = ()
    settings: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass
class SavedAnalysis:
    name: str
    result: AnalysisResult
    data_hash: str
    dependencies: dict[str, str] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now)
    include_in_report: bool = True
    stale: bool = False
    stale_reason: str = ""
    researcher_note: str = ""

    @property
    def analysis_type(self) -> str:
        return self.result.analysis_type

    def configuration(self) -> dict[str, Any]:
        return json_safe(
            {
                "id": self.id,
                "name": self.name,
                "analysis_type": self.analysis_type,
                "inputs": self.result.inputs,
                "settings": self.result.settings,
                "provenance": self.result.provenance,
                "data_hash": self.data_hash,
                "dependencies": self.dependencies,
                "created_at": self.created_at,
                "include_in_report": self.include_in_report,
                "stale": self.stale,
                "stale_reason": self.stale_reason,
                "researcher_note": self.researcher_note,
            }
        )
