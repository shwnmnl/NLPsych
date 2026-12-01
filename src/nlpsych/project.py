"""Typed, session-independent research project state and dependency invalidation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from nlpsych.shared import AnalysisResult, SavedAnalysis, dataframe_hash, software_versions

ROLES = (
    "unknown",
    "text",
    "identifier",
    "group",
    "categorical",
    "continuous",
    "outcome",
    "questionnaire_item",
    "covariate",
    "exclude",
)


@dataclass
class VariableRole:
    role: str
    detected_role: str
    status: str = "detected"


@dataclass
class DerivedVariable:
    name: str
    values: pd.Series
    inputs: tuple[str, ...]
    definition: dict[str, Any]
    kind: str = "derived"


@dataclass
class TextLanguage:
    """A confirmed language and optional spaCy pipeline for one text column."""

    language: str
    model: str = ""
    confirmed: bool = False
    suggested_language: str = ""
    confidence: float | None = None


@dataclass
class AuditReview:
    """A researcher's disposition of one fingerprinted data-audit finding."""

    status: str = "Open"
    note: str = ""
    fingerprint: str = ""


@dataclass
class ProjectState:
    name: str = "Untitled project"
    dataset: pd.DataFrame | None = None
    dataset_name: str = ""
    data_hash: str = ""
    audit: Any = None
    roles: dict[str, VariableRole] = field(default_factory=dict)
    derived_variables: dict[str, DerivedVariable] = field(default_factory=dict)
    analyses: dict[str, SavedAnalysis] = field(default_factory=dict)
    scale_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    predictor_blocks: dict[str, dict[str, Any]] = field(default_factory=dict)
    confirmed_item_families: dict[str, tuple[str, ...]] = field(default_factory=dict)
    item_family_decisions: dict[str, str] = field(default_factory=dict)
    text_languages: dict[str, TextLanguage] = field(default_factory=dict)
    audit_reviews: dict[str, AuditReview] = field(default_factory=dict)
    configurations: dict[str, Any] = field(default_factory=dict)
    revision: int = 0

    @property
    def frame(self) -> pd.DataFrame:
        if self.dataset is None:
            return pd.DataFrame()
        if not self.derived_variables:
            return self.dataset.copy()
        derived = pd.concat(
            [variable.values.rename(name) for name, variable in self.derived_variables.items()],
            axis=1,
        )
        return pd.concat([self.dataset.copy(), derived], axis=1)

    @property
    def text_columns(self) -> list[str]:
        return [name for name, role in self.roles.items() if role.role == "text"]

    @property
    def group_columns(self) -> list[str]:
        return [name for name, role in self.roles.items() if role.role in {"identifier", "group"}]

    def load_dataset(
        self, frame: pd.DataFrame, name: str = "dataset", *, derive_text: bool = True
    ) -> bool:
        """Replace the dataset. ``derive_text=False`` skips the automatic text variables, for
        callers (archive loading) that restore their own."""
        from nlpsych.data import audit_dataset, derive_text_variables

        # Parse/validate atomically before changing any project state.
        frame = frame.copy(deep=True)
        audit = audit_dataset(frame)
        fingerprint = dataframe_hash(frame)
        if fingerprint == self.data_hash and self.dataset is not None:
            self.dataset_name = name
            return False
        if derive_text:
            derive_text_variables(frame, [c for c, r in audit.roles.items() if r == "text"])
        for saved in self.analyses.values():
            saved.stale = True
            saved.stale_reason = "The uploaded dataset changed."
        self.dataset, self.audit = frame, audit
        self.dataset_name, self.data_hash = name, fingerprint
        self.roles = {c: VariableRole(r, r) for c, r in audit.roles.items()}
        self.derived_variables.clear()
        self.scale_specs.clear()
        self.predictor_blocks.clear()
        self.confirmed_item_families.clear()
        self.item_family_decisions.clear()
        self.text_languages.clear()
        self.audit_reviews.clear()
        self.configurations.clear()
        self.revision += 1
        if derive_text:
            self.refresh_text_variables()
        return True

    def set_role(self, column: str, role: str) -> None:
        if column not in self.roles:
            raise ValueError(f"Unknown variable: {column}")
        if role not in ROLES:
            raise ValueError(f"Unknown role: {role}")
        old = self.roles[column]
        if role == "text" and old.role != "text":
            from nlpsych.data import derive_text_variables

            if column not in self.dataset:
                raise ValueError("Only uploaded text columns can be assigned a text role.")
            derive_text_variables(self.dataset, self.text_columns + [column])
        self.roles[column] = VariableRole(
            role, old.detected_role, "confirmed" if role == old.detected_role else "overridden"
        )
        if role != old.role:
            self.revision += 1
            self.audit_reviews = {
                key: review for key, review in self.audit_reviews.items() if column not in key
            }
            if "text" in (old.role, role):
                self.refresh_text_variables()
            if role != "text":
                self.text_languages.pop(column, None)
            if role != "questionnaire_item":
                for family, items in list(self.confirmed_item_families.items()):
                    if column not in items:
                        continue
                    retained = tuple(item for item in items if item != column)
                    if len(retained) >= 2:
                        self.confirmed_item_families[family] = retained
                    else:
                        del self.confirmed_item_families[family]
                        self.item_family_decisions[family] = "removed_after_role_change"

    def confirm_item_family(self, name: str, columns: list[str] | tuple[str, ...]) -> None:
        """Confirm an editable questionnaire family and assign its item roles."""
        clean_name = str(name).strip()
        items = tuple(dict.fromkeys(str(column) for column in columns))
        if not clean_name:
            raise ValueError("Give the questionnaire family a name.")
        if len(items) < 2:
            raise ValueError("A questionnaire family needs at least two items.")
        if self.dataset is None or any(column not in self.dataset for column in items):
            raise ValueError("Questionnaire families can contain only uploaded variables.")
        for column in items:
            observed = self.dataset[column].dropna()
            if observed.empty or pd.to_numeric(observed, errors="coerce").isna().any():
                raise ValueError(
                    "Questionnaire items must use numeric or losslessly numeric ordinal coding."
                )
        for old_name, old_items in list(self.confirmed_item_families.items()):
            if old_name != clean_name and set(old_items) & set(items):
                raise ValueError(
                    "A variable is already assigned to another confirmed questionnaire family."
                )
        prior_items = self.confirmed_item_families.get(clean_name, ())
        self.confirmed_item_families[clean_name] = items
        self.item_family_decisions[clean_name] = "accepted"
        for column in items:
            self.set_role(column, "questionnaire_item")
        for column in set(prior_items) - set(items):
            if not any(
                column in family_items for family_items in self.confirmed_item_families.values()
            ):
                self.set_role(column, self.roles[column].detected_role)
        self.revision += 1

    def reject_item_family(self, name: str) -> None:
        """Record that a detected family was reviewed and rejected."""
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Questionnaire family name cannot be empty.")
        self.item_family_decisions[clean_name] = "rejected"
        removed = self.confirmed_item_families.pop(clean_name, ())
        for column in removed:
            if not any(column in items for items in self.confirmed_item_families.values()):
                detected = self.roles[column].detected_role
                self.set_role(column, detected)
        self.revision += 1

    def remove_item_family(self, name: str) -> None:
        if name not in self.confirmed_item_families:
            return
        removed = self.confirmed_item_families.pop(name)
        self.item_family_decisions.pop(name, None)
        for column in removed:
            if not any(column in items for items in self.confirmed_item_families.values()):
                self.set_role(column, self.roles[column].detected_role)
        self.revision += 1

    def set_text_language(self, column: str, assignment: TextLanguage) -> None:
        if column not in self.text_columns or column not in self.dataset:
            raise ValueError("Language can be assigned only to an uploaded text variable.")
        self.text_languages[column] = deepcopy(assignment)
        self.revision += 1

    def prepare_linguistic_descriptives(self, *, force: bool = False):
        """Prepare default linguistic results and reusable variables without UI steps.

        Confident language suggestions are accepted as defaults. Ambiguous text
        still receives language-independent measures through a multilingual
        tokenizer, while the unresolved assignment remains visible to the UI.
        A missing trained pipeline never prevents surface measures.
        """
        if self.dataset is None or not self.text_columns:
            self.configurations.pop("data.linguistic_descriptives", None)
            return None
        from dataclasses import asdict

        from nlpsych.data import (
            LANGUAGE_PRESETS,
            analyze_linguistic_descriptives,
            detect_column_language,
        )
        from nlpsych.shared import configuration_hash, dataframe_hash

        suggestions = self.configurations.setdefault("data.language_suggestions", {})
        assignments: dict[str, TextLanguage] = {}
        for column in self.text_columns:
            cache_key = f"{self.data_hash}:{column}"
            suggestion = suggestions.get(cache_key)
            if suggestion is None:
                suggestion = detect_column_language(self.dataset[column])
                suggestions[cache_key] = suggestion
            existing = self.text_languages.get(column)
            if existing is not None:
                assignment = existing
            elif suggestion.status == "suggested" and suggestion.language in LANGUAGE_PRESETS:
                _, model = LANGUAGE_PRESETS[suggestion.language]
                assignment = TextLanguage(
                    suggestion.language, model, True, suggestion.language, suggestion.vote_share
                )
            else:
                assignment = TextLanguage(
                    "xx", "", False, suggestion.language, suggestion.vote_share
                )
            self.text_languages[column] = deepcopy(assignment)
            assignments[column] = assignment

        options = {
            "alpha_only": True,
            "drop_stopwords": False,
            "use_lemmas": True,
            "mattr_window": 50,
            "mtld_threshold": 0.72,
            "hdd_sample": 42,
        }
        signature = configuration_hash(
            {
                "inputs": {
                    column: dataframe_hash(self.dataset[[column]]) for column in self.text_columns
                },
                "assignments": {
                    column: asdict(assignments[column]) for column in self.text_columns
                },
                **options,
            }
        )
        stored = self.configurations.get("data.linguistic_descriptives")
        if (
            not force
            and stored
            and stored.get("signature") == signature
            and stored.get("result") is not None
        ):
            return stored["result"]
        try:
            result = analyze_linguistic_descriptives(self.dataset, assignments, **options)
        except (
            ImportError,
            KeyError,
            LookupError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            self.configurations["data.linguistic_descriptives"] = {
                "signature": signature,
                "result": None,
                "error": str(error),
            }
            return None
        self.configurations["data.linguistic_descriptives"] = {
            "signature": signature,
            "result": result,
            "error": "",
        }
        removed = set(self.configurations.get("data.linguistic_removed", ()))
        produced: set[str] = set()
        rows = result.tables["row_metrics"]
        for source in self.text_columns:
            source_rows = rows.xs(source, level="source_column").reindex(self.dataset.index)
            for metric in source_rows.select_dtypes(include="number").columns:
                name = f"{source}__{metric}"
                if name in removed or not source_rows[metric].notna().any() or name in self.dataset:
                    continue
                produced.add(name)
                definition = {
                    "analysis_type": "linguistic_descriptives",
                    "metric": metric,
                    "settings": result.settings,
                    "provenance": result.provenance["columns"][source],
                    "source_column": source,
                    "automatic": True,
                }
                self.add_derived(
                    name,
                    source_rows[metric],
                    inputs=(source,),
                    definition=definition,
                    kind="linguistic",
                    replace=name in self.derived_variables,
                )
        for name, variable in list(self.derived_variables.items()):
            if variable.kind == "linguistic" and name not in produced and name not in removed:
                self.remove_derived(name)
        return result

    def set_audit_review(self, key: str, *, status: str, note: str = "", fingerprint: str) -> None:
        allowed = {"Open", "Reviewed—keep as is", "Needs correction", "Not relevant"}
        if status not in allowed:
            raise ValueError("Unknown audit-review status.")
        if status == "Open" and not note.strip():
            self.audit_reviews.pop(key, None)
        else:
            self.audit_reviews[key] = AuditReview(status, note.strip(), fingerprint)
        self.revision += 1

    def refresh_text_variables(self) -> None:
        from nlpsych.data import derive_text_variables

        if self.dataset is None:
            return
        values, definitions = derive_text_variables(self.dataset, self.text_columns)
        removed = set(self.configurations.get("data.linguistic_removed", ()))
        old_names = {n for n, d in self.derived_variables.items() if d.kind == "text_count"}
        for name in old_names - set(values.columns):
            self.remove_derived(name)
        for name in values.columns:
            if name in removed:
                continue
            definition = definitions[name]
            source = definition.get("source_column", definition.get("source"))
            inputs = (
                (source,)
                if source
                else tuple(definition.get("source_columns", definition.get("inputs", ())))
            )
            # Once the full linguistic pass has supplied the same public name,
            # retain its richer provenance instead of replacing it with the
            # lightweight upload-time count definition.
            if name in self.derived_variables and self.derived_variables[name].kind == "linguistic":
                continue
            self.add_derived(
                name,
                values[name],
                inputs=inputs,
                definition=definition,
                kind="text_count",
                replace=name in old_names,
            )
        self.prepare_linguistic_descriptives()

    def add_derived(
        self,
        name: str,
        values: pd.Series,
        *,
        inputs: tuple[str, ...],
        definition: dict[str, Any],
        kind: str = "derived",
        replace: bool = False,
    ) -> None:
        if self.dataset is None:
            raise ValueError("Upload a dataset before adding derived variables.")
        if not name.strip() or name in self.dataset.columns:
            raise ValueError(
                "Derived variable names must be nonempty and cannot overwrite uploaded variables."
            )
        if name in inputs:
            raise ValueError("A derived variable cannot depend on itself.")
        if name in self.derived_variables and not replace:
            raise ValueError(
                f"Derived variable {name!r} already exists; choose a new name or edit it explicitly."
            )
        if not values.index.equals(self.dataset.index):
            raise ValueError("Derived variable row identities must exactly match the dataset.")
        if any(c not in self.frame for c in inputs):
            raise ValueError("A derived variable input is absent from the project.")

        # Prevent indirect cycles when replacing a variable.
        def ancestors(column):
            variable = self.derived_variables.get(column)
            return (
                {column} | set().union(*(ancestors(c) for c in variable.inputs))
                if variable
                else {column}
            )

        if any(name in ancestors(c) for c in inputs):
            raise ValueError("Derived variable dependencies cannot contain cycles.")
        prior = self.derived_variables.get(name)
        if prior is not None and prior.values.equals(values) and prior.definition == definition:
            return
        self.derived_variables[name] = DerivedVariable(
            name, values.copy(), tuple(inputs), deepcopy(definition), kind
        )
        self.roles.setdefault(name, VariableRole("continuous", "continuous", "confirmed"))
        self.revision += 1
        self._invalidate_dependents(name)
        self.refresh_staleness()

    def _invalidate_dependents(self, changed: str) -> None:
        for name in list(self.derived_variables):
            if name in self.derived_variables and changed in self.derived_variables[name].inputs:
                self.remove_derived(name)

    def remove_derived(self, name: str) -> None:
        if name not in self.derived_variables:
            return
        self._invalidate_dependents(name)
        del self.derived_variables[name]
        self.roles.pop(name, None)
        self.revision += 1
        self.refresh_staleness()

    def input_hashes(self, inputs: tuple[str, ...]) -> dict[str, str]:
        from nlpsych.shared import configuration_hash

        frame = self.frame
        return {
            c: configuration_hash(
                {
                    "values": dataframe_hash(frame[[c]]),
                    "definition": self.derived_variables[c].definition
                    if c in self.derived_variables
                    else None,
                }
            )
            for c in inputs
            if c in frame
        }

    def save_analysis(self, result: AnalysisResult, name: str) -> SavedAnalysis:
        if self.dataset is None:
            raise ValueError("An analysis must belong to an uploaded dataset.")
        if not name.strip():
            raise ValueError("Give the analysis a name.")
        missing = set(result.inputs) - set(self.frame)
        if missing:
            raise ValueError(f"Unknown analysis inputs: {sorted(missing)}")
        self.refresh_staleness()
        for analysis_id in result.provenance.get("analysis_dependencies", []):
            if analysis_id not in self.analyses or self.analyses[analysis_id].stale:
                raise ValueError(
                    "An upstream saved analysis is missing or stale; recompute it before saving this result."
                )
        result = deepcopy(result)
        result.provenance.setdefault("software_versions", software_versions())
        result.provenance.setdefault("data_hash", self.data_hash)
        saved = SavedAnalysis(
            name.strip(), result, self.data_hash, self.input_hashes(result.inputs)
        )
        self.analyses[saved.id] = saved
        self.revision += 1
        return saved

    def refresh_staleness(self) -> None:
        changed = True
        while changed:
            changed = False
            for saved in self.analyses.values():
                if saved.stale:
                    continue
                upstream = saved.result.provenance.get("analysis_dependencies", [])
                missing_upstream = any(
                    i not in self.analyses or self.analyses[i].stale for i in upstream
                )
                if (
                    missing_upstream
                    or saved.data_hash != self.data_hash
                    or saved.dependencies != self.input_hashes(saved.result.inputs)
                ):
                    saved.stale = True
                    saved.stale_reason = (
                        "An upstream analysis was removed or became stale."
                        if missing_upstream
                        else "An input variable was changed or removed."
                    )
                    changed = True

    def rename_analysis(self, analysis_id: str, name: str) -> None:
        if not name.strip():
            raise ValueError("Give the analysis a name.")
        self.analyses[analysis_id].name = name.strip()
        self.revision += 1

    def delete_analysis(self, analysis_id: str) -> None:
        del self.analyses[analysis_id]
        self.revision += 1
        self.refresh_staleness()

    def duplicate_configuration(self, analysis_id: str) -> dict[str, Any]:
        saved = self.analyses[analysis_id]
        return deepcopy(
            {
                "analysis_type": saved.analysis_type,
                "inputs": saved.result.inputs,
                "settings": saved.result.settings,
            }
        )
