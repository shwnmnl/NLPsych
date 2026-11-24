"""Cheap, transparent dataset heuristics for the V2 Data workspace.

Detected roles are suggestions, never instructions to score, group, or model data.
Text counts intentionally use a documented, model-free rule and do not replace
the existing spaCy descriptive statistics API.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_scalar

from nlpsych.shared import Diagnostic, configuration_hash, dataframe_hash

WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"[.!?。！？]+|[\r\n]+")
ITEM_PATTERN = re.compile(
    r"^(.+?)(?:[_\- .]|\[)?(\d+)\]?(?:[_\- .]?(r|rev|reverse))?$",
    re.IGNORECASE,
)
REPEATED_MEASURE_PATTERN = re.compile(
    r"(?:^|[_\- .])(?:time|wave|visit|day|week|month|year|session|trial|t)$",
    re.IGNORECASE,
)
IDENTIFIER_PATTERN = re.compile(
    r"(^id$|(?:^|_)(?:id|participant|subject|respondent)(?:_|$)|(?:participant|subject|respondent)id$)",
    re.IGNORECASE,
)
TEXT_NAME_PATTERN = re.compile(
    r"(?:^|_)(?:text|response|report|essay|comment|narrative|note|description)(?:_|$)",
    re.IGNORECASE,
)
# These lightweight measures are available immediately even when a trained
# language pipeline is unavailable. The final item is beginner-facing UI copy;
# the middle item remains the compact method record saved in provenance.
TEXT_COUNT_CATALOG: dict[str, tuple[str, str, str]] = {
    "word_count": (
        "Word count",
        "Unicode letter/number tokens with internal apostrophes",
        "Number of word-like units made from letters or numbers. Apostrophes inside words are retained; blank text is 0 and missing text remains missing.",
    ),
    "log_word_count": (
        "Log word count",
        "natural log1p(word_count)",
        "Natural logarithm of 1 plus the word count. This compresses large differences in response length while keeping a blank response at 0.",
    ),
    "character_count": (
        "Character count",
        "Unicode code points, including whitespace",
        "Number of characters in the response, including letters, numbers, punctuation, spaces, and line breaks. Missing text remains missing.",
    ),
    "sentence_count": (
        "Sentence count",
        "word-containing segments separated by terminal punctuation or newlines",
        "Number of word-containing segments separated by sentence-ending punctuation or line breaks. Blank text is 0 and missing text remains missing.",
    ),
}
COLUMN_FIELDS = [
    "variable",
    "dtype",
    "detected_role",
    "non_missing",
    "missing",
    "missing_fraction",
    "unique",
    "blank",
    "duplicate_texts",
    "word_count_mean",
    "word_count_median",
    "word_count_min",
    "word_count_max",
    "character_count_mean",
    "largest_category_fraction",
    "language",
]


@dataclass
class DatasetAudit:
    observations: int
    variables: int
    columns: pd.DataFrame
    roles: dict[str, str]
    item_families: dict[str, list[str]]
    item_family_candidates: dict[str, "ItemFamilyCandidate"]
    diagnostics: list[Diagnostic]
    duplicate_rows: int


@dataclass(frozen=True)
class ItemFamilyCandidate:
    """A naming-and-coding suggestion that requires researcher confirmation."""

    name: str
    columns: tuple[str, ...]
    score: float
    confidence: str
    evidence: tuple[str, ...]
    reverse_items: tuple[str, ...] = ()


def audit_review_id(diagnostic: Diagnostic) -> str:
    """Stable key for one diagnostic category and variable scope."""
    variables = tuple(sorted(map(str, diagnostic.variables or ())))
    return f"{diagnostic.code}:{'|'.join(variables)}"


def audit_fingerprint(df: pd.DataFrame, diagnostic: Diagnostic) -> str:
    """Fingerprint the data relevant to a review so stale decisions are ignored."""
    variables = tuple(column for column in diagnostic.variables if column in df)
    data_hash = dataframe_hash(df[list(variables)]) if variables else dataframe_hash(df)
    return configuration_hash(
        {
            "code": diagnostic.code,
            "variables": variables,
            "data": data_hash,
            "message": diagnostic.message,
        }
    )


def _validate_frame(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("dataset must be a pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("dataset column names must be unique")
    if any(not isinstance(c, str) or not c.strip() for c in df.columns):
        raise ValueError("dataset column names must be non-empty strings")
    if isinstance(df.index, pd.MultiIndex) or not df.index.is_unique:
        raise ValueError(
            "dataset requires a single, unique row index; assign stable row identifiers first"
        )
    if df.index.hasnans:
        raise ValueError("dataset row identifiers must not be missing")
    for column in df.columns:
        if not all(is_scalar(value) for value in df[column]):
            raise ValueError(
                f"column {column!r} contains non-scalar values; use a rectangular table"
            )


def _text_counts(text: str) -> tuple[int, int, int]:
    words = len(WORD_PATTERN.findall(text))
    # A sentence must contain at least one letter or number. A blank or
    # punctuation-only response is not counted as a sentence.
    sentences = sum(bool(WORD_PATTERN.search(part)) for part in SENTENCE_BOUNDARY.split(text))
    return words, len(text), sentences


def _ordinal_values(values: pd.Series) -> set[float] | None:
    """Return losslessly numeric observed levels, or None for nonnumeric coding."""
    observed = values.dropna()
    if observed.empty or is_bool_dtype(values):
        return None
    numeric = pd.to_numeric(observed, errors="coerce")
    if numeric.isna().any():
        return None
    return set(numeric.astype(float))


def _candidate_family_details(df: pd.DataFrame) -> dict[str, ItemFamilyCandidate]:
    families: dict[str, list[tuple[int, str, bool]]] = {}
    for column in df.columns:
        match = ITEM_PATTERN.match(column)
        if match is None or _ordinal_values(df[column]) is None:
            continue
        prefix = match.group(1).rstrip("_- .[")
        if not prefix or IDENTIFIER_PATTERN.search(column):
            continue
        families.setdefault(prefix, []).append((int(match.group(2)), column, bool(match.group(3))))
    candidates: dict[str, ItemFamilyCandidate] = {}
    for prefix, raw_items in families.items():
        if len(raw_items) < 2:
            continue
        items = sorted(raw_items, key=lambda value: (value[0], value[1]))
        indices = [index for index, _, _ in items]
        columns = tuple(column for _, column, _ in items)
        level_sets = [_ordinal_values(df[column]) or set() for column in columns]
        evidence = [
            "shared stem and numbered item suffixes",
            "numeric or numeric-like ordinal coding",
        ]
        score = 0.65
        compatible = all(levels == level_sets[0] for levels in level_sets[1:])
        overlapping = all(bool(levels & level_sets[0]) for levels in level_sets[1:])
        if compatible:
            score += 0.20
            evidence.append("matching observed response levels")
        elif overlapping:
            score += 0.08
            evidence.append("overlapping observed response levels")
        else:
            evidence.append("response ranges differ; inspect before accepting")
        if indices == list(range(min(indices), max(indices) + 1)):
            score += 0.10
            evidence.append("consecutive item numbers")
        if REPEATED_MEASURE_PATTERN.search(prefix):
            score -= 0.35
            evidence.append("name resembles repeated-measure or time-point data")
        score = min(1.0, max(0.0, score))
        confidence = "High" if score >= 0.85 else "Medium" if score >= 0.65 else "Low"
        candidates[prefix] = ItemFamilyCandidate(
            prefix,
            columns,
            score,
            confidence,
            tuple(evidence),
            tuple(column for _, column, reverse in items if reverse),
        )
    return candidates


def _candidate_families(df: pd.DataFrame) -> dict[str, list[str]]:
    """Backward-compatible candidate mapping; candidates are not confirmed roles."""
    return {
        name: list(candidate.columns) for name, candidate in _candidate_family_details(df).items()
    }


def _detect_role(column: str, values: pd.Series, item_columns: set[str] | None = None) -> str:
    nonmissing = values.dropna()
    if nonmissing.empty:
        return "unknown"
    if IDENTIFIER_PATTERN.search(column):
        return "identifier" if nonmissing.is_unique else "group"
    if is_bool_dtype(values):
        return "categorical"
    if is_numeric_dtype(values):
        return "categorical" if nonmissing.nunique() <= 10 else "continuous"
    if all(isinstance(value, str) for value in nonmissing):
        word_counts = nonmissing.map(lambda value: _text_counts(value)[0])
        if (
            TEXT_NAME_PATTERN.search(column)
            or word_counts.median() >= 4
            or nonmissing.str.len().median() >= 40
        ):
            return "text"
        return "categorical"
    return "unknown"


def audit_dataset(df: pd.DataFrame) -> DatasetAudit:
    """Inspect a rectangular table without downloads or fitted statistical models.

    Empty tables yield an action-required diagnostic. Invalid column names,
    repeated row-index labels, missing row IDs and non-scalar cells raise clearly.
    Duplicate counts count additional occurrences after the first. Categorical
    imbalance (at least 80% in one observed category) is a descriptive flag, not
    an inferential assessment. Missing and blank text are reported separately.
    """
    _validate_frame(df)
    diagnostics: list[Diagnostic] = []
    n_rows = len(df)
    if df.empty:
        diagnostics.append(
            Diagnostic("empty_dataset", "The dataset has no observations or no variables.", "error")
        )
    duplicate_rows = int(df.duplicated().sum()) if len(df.columns) else 0
    if duplicate_rows:
        diagnostics.append(
            Diagnostic(
                "duplicate_rows",
                f"{duplicate_rows} exact duplicate rows occur after their first occurrence. Review before excluding them.",
                "warning",
            )
        )
    candidate_details = _candidate_family_details(df)
    families = {name: list(candidate.columns) for name, candidate in candidate_details.items()}
    item_columns = {column for columns in families.values() for column in columns}
    if families:
        diagnostics.append(
            Diagnostic(
                "item_families",
                "Numeric columns with shared prefixes and numbered suffixes may form item families; confirm their meaning before scoring.",
                variables=tuple(column for column in df.columns if column in item_columns),
            )
        )
    rows: list[dict[str, Any]] = []
    roles: dict[str, str] = {}
    for column in df.columns:
        series = df[column]
        nonmissing = series.dropna()
        missing = int(series.isna().sum())
        unique = int(nonmissing.nunique())
        role = _detect_role(column, series)
        roles[column] = role
        row: dict[str, Any] = dict.fromkeys(COLUMN_FIELDS, np.nan)
        row.update(
            variable=column,
            dtype=str(series.dtype),
            detected_role=role,
            non_missing=len(nonmissing),
            missing=missing,
            missing_fraction=missing / n_rows if n_rows else 0.0,
            unique=unique,
            blank=0,
            duplicate_texts=0,
            language="unknown",
        )
        if missing:
            diagnostics.append(
                Diagnostic(
                    "missing_values",
                    f"{column}: {missing} of {n_rows} values are missing.",
                    "warning",
                    (column,),
                )
            )
        if not nonmissing.empty and unique == 1:
            diagnostics.append(
                Diagnostic(
                    "constant_variable",
                    f"{column} has only one observed value.",
                    "warning",
                    (column,),
                )
            )
        if is_numeric_dtype(series):
            nonfinite = int(np.isinf(nonmissing.to_numpy(dtype=float)).sum())
            if nonfinite:
                diagnostics.append(
                    Diagnostic(
                        "nonfinite_values",
                        f"{column} contains {nonfinite} infinite numeric values.",
                        "warning",
                        (column,),
                    )
                )
        if role == "group":
            repeats = len(nonmissing) - unique
            diagnostics.append(
                Diagnostic(
                    "repeated_identifiers",
                    f"{column} contains {unique} identifiers and {repeats} repeated occurrences. Confirm the unit of analysis and grouping for validation.",
                    "warning",
                    (column,),
                )
            )
        elif role == "identifier":
            diagnostics.append(
                Diagnostic(
                    "candidate_identifier",
                    f"{column} may identify observations; confirm its role.",
                    variables=(column,),
                )
            )
        if role in {"categorical", "questionnaire_item", "group"} and len(nonmissing):
            largest_fraction = float(nonmissing.value_counts().max() / len(nonmissing))
            row["largest_category_fraction"] = largest_fraction
            if role == "categorical" and unique > 1 and largest_fraction >= 0.8:
                diagnostics.append(
                    Diagnostic(
                        "class_imbalance",
                        f"{column}: the largest observed category contains {largest_fraction:.1%} of non-missing values. This is a heuristic flag; relevance depends on the analysis.",
                        "warning",
                        (column,),
                    )
                )
        string_values = nonmissing[nonmissing.map(lambda value: isinstance(value, str))]
        if len(string_values):
            row["blank"] = int(string_values.map(lambda value: not value.strip()).sum())
            if row["blank"]:
                diagnostics.append(
                    Diagnostic(
                        "blank_text",
                        f"{column}: {row['blank']} blank strings are separate from missing values.",
                        "warning",
                        (column,),
                    )
                )
        if len(nonmissing) and 0 < len(string_values) < len(nonmissing):
            diagnostics.append(
                Diagnostic(
                    "mixed_values",
                    f"{column} mixes text and non-text values. Confirm or clean its type before analysis.",
                    "warning",
                    (column,),
                )
            )
        if role == "text":
            nonblank = string_values[string_values.map(lambda value: bool(value.strip()))]
            row["duplicate_texts"] = int(nonblank.duplicated().sum())
            if row["duplicate_texts"]:
                diagnostics.append(
                    Diagnostic(
                        "duplicate_text",
                        f"{column}: {row['duplicate_texts']} non-blank text responses exactly repeat an earlier response.",
                        "warning",
                        (column,),
                    )
                )
            counts = string_values.map(_text_counts)
            word_counts = counts.map(lambda value: value[0])
            if len(word_counts):
                row.update(
                    word_count_mean=float(word_counts.mean()),
                    word_count_median=float(word_counts.median()),
                    word_count_min=int(word_counts.min()),
                    word_count_max=int(word_counts.max()),
                    character_count_mean=float(counts.map(lambda value: value[1]).mean()),
                )
            diagnostics.append(
                Diagnostic(
                    "language_unknown",
                    f"{column}: language has not been inferred. Lightweight Unicode text counts do not establish language or linguistic validity.",
                    variables=(column,),
                )
            )
        rows.append(row)
    return DatasetAudit(
        n_rows,
        len(df.columns),
        pd.DataFrame(rows, columns=COLUMN_FIELDS),
        roles,
        families,
        candidate_details,
        diagnostics,
        duplicate_rows,
    )


def derive_text_variables(
    df: pd.DataFrame, text_columns: Iterable[str]
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Return reusable text counts with unchanged row alignment and provenance.

    Words are Unicode letter/number sequences, permitting internal apostrophes.
    Sentence boundaries are terminal punctuation or newlines; each segment with
    a word counts as one sentence. Characters are Python Unicode code points,
    including whitespace. Missing text produces missing counts; blank text has
    zero words/sentences. Log word count is ``log(1 + word_count)`` (natural log).
    Non-string observed values in selected columns raise; they are not silently
    converted to text. Existing columns are never overwritten.
    """
    _validate_frame(df)
    if isinstance(text_columns, (str, bytes)):
        raise TypeError("text_columns must be an iterable of column names, not a string")
    columns = list(text_columns)
    if len(set(columns)) != len(columns):
        raise ValueError("text_columns must not contain duplicate names")
    missing_columns = [column for column in columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"unknown text columns: {missing_columns}")
    output = pd.DataFrame(index=df.index.copy())
    definitions: dict[str, dict[str, Any]] = {}
    measures = {metric: details[1] for metric, details in TEXT_COUNT_CATALOG.items()}
    for column in columns:
        nonmissing = df[column].dropna()
        if not all(isinstance(value, str) for value in nonmissing):
            raise ValueError(f"text column {column!r} contains non-string observed values")
        for metric in measures:
            name = f"{column}__{metric}"
            if name in df.columns:
                raise ValueError(
                    f"derived column {name!r} already exists; rename or remove the previous variable explicitly"
                )
        counts = [_text_counts(value) if isinstance(value, str) else None for value in df[column]]
        data = {
            "word_count": [value[0] if value is not None else pd.NA for value in counts],
            "log_word_count": [
                math.log1p(value[0]) if value is not None else pd.NA for value in counts
            ],
            "character_count": [value[1] if value is not None else pd.NA for value in counts],
            "sentence_count": [value[2] if value is not None else pd.NA for value in counts],
        }
        for metric, values in data.items():
            name = f"{column}__{metric}"
            output[name] = pd.array(
                values, dtype="Float64" if metric == "log_word_count" else "Int64"
            )
            definitions[name] = {
                "source_columns": [column],
                "operation": metric,
                "method": measures[metric],
                "method_version": "unicode-counts-v1",
                "missingness": "Missing text remains missing; blank strings have zero words and sentences.",
                "transform": "log1p" if metric == "log_word_count" else "identity",
            }
    return output, definitions
