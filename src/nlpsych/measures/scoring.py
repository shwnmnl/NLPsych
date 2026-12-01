"""Construct-agnostic, explicit questionnaire scoring specifications."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash, software_versions

if TYPE_CHECKING:
    from nlpsych.project import ProjectState


@dataclass(frozen=True)
class ScaleSpec:
    name: str
    items: tuple[str, ...]
    minimum: float = 0
    maximum: float = 4
    item_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    reverse_items: tuple[str, ...] = ()
    scoring: str = "mean"
    max_missing_fraction: float = 0
    prorate: bool = False
    subscales: dict[str, tuple[str, ...]] = field(default_factory=dict)
    multiplier: float = 1
    offset: float = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give the scale a nonempty name.")
        if not self.items or len(set(self.items)) != len(self.items):
            raise ValueError("Select at least one item, without duplicate item names.")
        if self.name in self.items or set(self.subscales) & set(self.items):
            raise ValueError("Scored variable names cannot overwrite their items.")
        if self.name in self.subscales or any(not name.strip() for name in self.subscales):
            raise ValueError("Scale and subscale output names must be nonempty and distinct.")
        if self.scoring not in {"sum", "mean"}:
            raise ValueError("Scoring must be sum or mean.")
        if not np.isfinite(self.max_missing_fraction) or not 0 <= self.max_missing_fraction < 1:
            raise ValueError("Allowable missing fraction must be at least 0 and less than 1.")
        if self.prorate and self.scoring != "sum":
            raise ValueError(
                "Prorating applies to sum scores; mean scores already average observed items."
            )
        if not set(self.reverse_items).issubset(self.items) or not set(self.item_ranges).issubset(
            self.items
        ):
            raise ValueError(
                "Reverse coding and item range overrides must refer to selected items."
            )
        for name, items in self.subscales.items():
            if not items or len(set(items)) != len(items) or not set(items).issubset(self.items):
                raise ValueError(f"Subscale {name!r} must contain distinct selected items.")
        for low, high in [(self.minimum, self.maximum), *self.item_ranges.values()]:
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(
                    "Every item minimum must be finite and strictly below its maximum."
                )
        if not np.isfinite([self.multiplier, self.offset]).all() or self.multiplier == 0:
            raise ValueError("Score multiplier must be finite and nonzero; offset must be finite.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "ScaleSpec":
        value = deepcopy(value)
        for key in ("items", "reverse_items"):
            if key in value:
                value[key] = tuple(value[key])
        value["item_ranges"] = {key: tuple(v) for key, v in value.get("item_ranges", {}).items()}
        value["subscales"] = {key: tuple(v) for key, v in value.get("subscales", {}).items()}
        return cls(**value)


def numeric_items(frame: pd.DataFrame, items: tuple[str, ...]) -> pd.DataFrame:
    if not items or len(set(items)) != len(items):
        raise ValueError("Select distinct numeric items.")
    missing = set(items) - set(frame.columns)
    if missing:
        raise ValueError(f"Items are absent from the dataset: {sorted(missing)}")
    if frame.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")
    data = frame.loc[:, list(items)]
    if any(not pd.api.types.is_numeric_dtype(data[c]) for c in items):
        raise ValueError(
            "All selected items must be numeric; recode text categories explicitly first."
        )
    data = data.astype(float)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("Items contain infinite values; correct them before analysis.")
    return data


def prepare_items(frame: pd.DataFrame, spec: ScaleSpec) -> pd.DataFrame:
    """Validate ranges and reverse items using minimum + maximum - response."""
    data = numeric_items(frame, spec.items).copy()
    for item in spec.items:
        low, high = spec.item_ranges.get(item, (spec.minimum, spec.maximum))
        invalid = data[item].notna() & ~data[item].between(low, high)
        if invalid.any():
            raise ValueError(
                f"{item}: {int(invalid.sum())} responses outside [{low}, {high}]. "
                "Correct the data or declared range; values are never clipped."
            )
        if item in spec.reverse_items:
            data[item] = low + high - data[item]
    return data


def score_scale(frame: pd.DataFrame, spec: ScaleSpec) -> AnalysisResult:
    """Preview scores without changing the source data or project state."""
    data = prepare_items(frame, spec)
    scores, counts = pd.DataFrame(index=frame.index), pd.DataFrame(index=frame.index)
    diagnostics = []
    for name, items in {spec.name: spec.items, **spec.subscales}.items():
        subset = data.loc[:, list(items)]
        observed = subset.notna().sum(axis=1)
        allowed_missing = int(np.floor(len(items) * spec.max_missing_fraction + 1e-12))
        valid = observed >= len(items) - allowed_missing
        if spec.scoring == "mean" or spec.prorate:
            score = subset.mean(axis=1)
            if spec.prorate:
                score *= len(items)
        else:
            score = subset.sum(axis=1, min_count=1)
        scores[name] = (score * spec.multiplier + spec.offset).where(valid)
        counts[name] = observed
    if data.isna().any().any():
        diagnostics.append(
            Diagnostic(
                "scale_missing",
                "Missingness is evaluated separately for each scale and "
                "subscale; all-missing responses never receive a score.",
            )
        )
    if spec.max_missing_fraction > 0 and spec.scoring == "sum" and not spec.prorate:
        diagnostics.append(
            Diagnostic(
                "unprorated_sum",
                "Partial sums can include different numbers of items. "
                "Their ranges differ across respondents.",
                "warning",
            )
        )
    if spec.prorate:
        diagnostics.append(
            Diagnostic(
                "prorating",
                "Prorating multiplies the observed item mean by the full "
                "item count. This assumes observed responses represent missing responses.",
            )
        )
    return AnalysisResult(
        "scale_scoring",
        tuple(spec.items),
        spec.to_dict(),
        {"n_rows": len(frame), "n_scored": scores.notna().sum().to_dict()},
        diagnostics,
        {
            "input_hash": dataframe_hash(frame[list(spec.items)]),
            "software_versions": software_versions(),
        },
        tables={
            "scores": scores,
            "observed_items": counts,
            "prepared_items": data,
            "score_distributions": scores.describe().T,
        },
    )


def apply_scale(
    project: "ProjectState", spec: ScaleSpec, *, replace: bool = False
) -> AnalysisResult:
    """Validate every output before atomically registering scale/subscale variables."""
    result = score_scale(project.frame, spec)
    if spec.name in project.scale_specs and not replace:
        raise ValueError(
            "A scoring specification with this name exists; explicitly edit it or choose another name."
        )
    # A staged project makes multi-output application atomic, including dependency checks.
    # Copy the mutation containers, not potentially large saved embedding/model arrays.
    staged = copy(project)
    staged.derived_variables = dict(project.derived_variables)
    staged.roles = dict(project.roles)
    staged.analyses = {key: copy(saved) for key, saved in project.analyses.items()}
    staged.scale_specs = deepcopy(project.scale_specs)
    old_spec = staged.scale_specs.get(spec.name)
    if old_spec and replace:
        removed = set(old_spec.get("subscales", {})) - set(spec.subscales)
        for name in removed:
            variable = staged.derived_variables.get(name)
            if variable and variable.definition.get("scale_name") == spec.name:
                staged.remove_derived(name)
    for name in result.tables["scores"]:
        existing = staged.derived_variables.get(name)
        if existing and (not replace or existing.definition.get("scale_name") != spec.name):
            raise ValueError(
                f"Output {name!r} already belongs to another variable. Choose another name."
            )
        staged.add_derived(
            name,
            result.tables["scores"][name],
            inputs=tuple(spec.items),
            definition={"scale_name": spec.name, "scoring_spec": spec.to_dict(), "output": name},
            kind="scale",
            replace=replace,
        )
    staged.scale_specs[spec.name] = spec.to_dict()
    for attribute in ("derived_variables", "roles", "analyses", "scale_specs", "revision"):
        setattr(project, attribute, getattr(staged, attribute))
    return result
