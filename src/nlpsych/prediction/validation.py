"""Recorded repeated validation and explicit exchangeability operators."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)


@dataclass(frozen=True)
class CVConfig:
    scheme: str = "kfold"
    folds: int = 5
    repeats: int = 5
    inner_folds: int = 3
    tune: bool = True
    seed: int = 42

    def __post_init__(self):
        if self.scheme not in {"kfold", "stratified", "group", "stratified_group"}:
            raise ValueError("Unknown validation scheme.")
        if (
            not 2 <= self.folds <= 20
            or not 1 <= self.repeats <= 20
            or not 2 <= self.inner_folds <= 10
        ):
            raise ValueError("Use 2–20 outer folds, 1–20 repetitions, and 2–10 inner folds.")

    def to_dict(self):
        return asdict(self)


def detect_task(y: pd.Series) -> tuple[str, str]:
    observed = y.dropna()
    if observed.nunique() < 2:
        raise ValueError("The outcome must contain at least two distinct observed values.")
    if not pd.api.types.is_numeric_dtype(observed) or observed.nunique() <= 2:
        return "classification", "Non-numeric or binary outcome; confirm the class meanings."
    if observed.nunique() <= 10:
        return (
            "classification",
            "A numeric outcome with few values could be categorical, ordinal, or continuous; explicitly confirm the task.",
        )
    return (
        "regression",
        "Numeric outcome with more than ten observed values; confirm that quantitative regression is appropriate.",
    )


def make_splits(y, config: CVConfig, *, task: str, groups=None):
    y = np.asarray(y)
    n = len(y)
    if n < config.folds:
        raise ValueError("There are fewer observations than outer folds.")
    grouped = config.scheme in {"group", "stratified_group"}
    stratified = config.scheme in {"stratified", "stratified_group"}
    if stratified and task != "classification":
        raise ValueError("Stratification is defined here for categorical outcomes only.")
    if grouped:
        if groups is None or len(groups) != n or pd.isna(groups).any():
            raise ValueError(
                "Grouped validation needs one nonmissing group label for every observation."
            )
        group_codes, unique_groups = pd.factorize(np.asarray(groups), sort=False)
        if len(unique_groups) < config.folds:
            raise ValueError("There are fewer distinct groups than folds.")
    if stratified:
        if min(np.unique(y, return_counts=True)[1]) < config.folds:
            raise ValueError(
                "Every class must have at least as many observations as folds for stratified validation."
            )
        if grouped and any(
            len(np.unique(group_codes[y == label])) < config.folds for label in np.unique(y)
        ):
            raise ValueError(
                "Every class must occur in at least as many groups as stratified grouped folds."
            )
    splits = []
    for repeat in range(config.repeats):
        seed = config.seed + repeat
        if config.scheme == "stratified_group":
            iterator = StratifiedGroupKFold(config.folds, shuffle=True, random_state=seed).split(
                np.zeros((n, 1)), y, group_codes
            )
        elif config.scheme == "group":
            # Randomly partition whole group IDs, so repeats can change group assignment
            # even with sklearn versions whose GroupKFold has no shuffle argument.
            group_folds = KFold(config.folds, shuffle=True, random_state=seed).split(unique_groups)
            iterator = (
                (
                    np.flatnonzero(np.isin(group_codes, train)),
                    np.flatnonzero(np.isin(group_codes, test)),
                )
                for train, test in group_folds
            )
        elif config.scheme == "stratified":
            iterator = StratifiedKFold(config.folds, shuffle=True, random_state=seed).split(
                np.zeros((n, 1)), y
            )
        else:
            iterator = KFold(config.folds, shuffle=True, random_state=seed).split(y)
        for fold, (train, test) in enumerate(iterator):
            if task == "classification" and len(np.unique(y[train])) < len(np.unique(y)):
                raise ValueError(
                    "A training fold lacks an outcome class. Reduce folds or choose an appropriate stratified scheme."
                )
            if task == "regression" and len(test) < 2:
                raise ValueError(
                    "Regression needs at least two held-out observations per fold to report R squared."
                )
            splits.append(
                {"repeat": repeat, "fold": fold, "seed": seed, "train": train, "test": test}
            )
    return splits


def make_development_test_split(
    y, *, task: str, test_fraction: float = 0.2, seed: int = 42, groups=None, explicit_test=None
):
    """Create one protected development/test partition without crossing groups."""
    y = np.asarray(y)
    n = len(y)
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("Independent-test fraction must be between 0.10 and 0.50.")
    if explicit_test is not None:
        mask = np.asarray(explicit_test, dtype=bool)
        if len(mask) != n or not mask.any() or mask.all():
            raise ValueError(
                "Explicit test membership must align and leave nonempty development and test samples."
            )
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    elif groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n or pd.isna(groups).any() or len(np.unique(groups)) < 3:
            raise ValueError(
                "Grouped independent testing needs complete labels for at least three groups."
            )
        candidates = []
        for offset in range(50):
            train, test = next(
                GroupShuffleSplit(1, test_size=test_fraction, random_state=seed + offset).split(
                    np.zeros((n, 1)), y, groups
                )
            )
            if task == "classification" and (
                len(np.unique(y[train])) < len(np.unique(y))
                or len(np.unique(y[test])) < len(np.unique(y))
            ):
                continue
            imbalance = abs(len(test) / n - test_fraction)
            if task == "classification":
                full = np.bincount(y, minlength=len(np.unique(y))) / n
                held = np.bincount(y[test], minlength=len(full)) / len(test)
                imbalance += float(np.abs(full - held).sum())
            candidates.append((imbalance, train, test))
        if not candidates:
            raise ValueError(
                "No grouped holdout retained all outcome classes. Increase sample/groups or change the design."
            )
        _, train, test = min(candidates, key=lambda item: item[0])
    else:
        indices = np.arange(n)
        stratify = y if task == "classification" else None
        try:
            train, test = train_test_split(
                indices, test_size=test_fraction, random_state=seed, shuffle=True, stratify=stratify
            )
        except ValueError as error:
            raise ValueError(
                f"Independent-test split is incompatible with the outcome: {error}"
            ) from error
    if task == "classification" and (
        len(np.unique(y[train])) < len(np.unique(y)) or len(np.unique(y[test])) < len(np.unique(y))
    ):
        raise ValueError("Development and independent test must each contain every outcome class.")
    if groups is not None and set(np.asarray(groups)[train]) & set(np.asarray(groups)[test]):
        raise ValueError("A group appears in both development and independent test partitions.")
    if task == "regression" and len(test) < 3:
        raise ValueError("Independent-test regression needs at least three test observations.")
    return np.asarray(train), np.asarray(test)


def make_persistent_test_membership(
    index, *, test_fraction: float = 0.2, seed: int = 42, groups=None
) -> pd.Series:
    """Reserve test identities before outcome-specific eligibility is applied.

    This deliberately does not inspect an outcome.  The returned membership can
    therefore be reused across outcomes and later analyses.  Outcome-specific
    exclusions are applied only after this project-level boundary exists.
    """
    identities = pd.Index(index)
    if not identities.is_unique or len(identities) < 3:
        raise ValueError("Stable test membership requires at least three unique row identities.")
    if not 0.1 <= test_fraction <= 0.5:
        raise ValueError("Independent-test fraction must be between 0.10 and 0.50.")
    positions = np.arange(len(identities))
    if groups is not None:
        values = np.asarray(groups)
        if len(values) != len(identities) or pd.isna(values).any() or len(np.unique(values)) < 3:
            raise ValueError(
                "Grouped independent testing needs complete labels for at least three groups."
            )
        _, test = next(
            GroupShuffleSplit(1, test_size=test_fraction, random_state=seed).split(
                np.zeros((len(identities), 1)), groups=values
            )
        )
    else:
        _, test = train_test_split(
            positions, test_size=test_fraction, random_state=seed, shuffle=True
        )
    membership = pd.Series(False, index=identities, name="is_test")
    membership.iloc[np.asarray(test)] = True
    return membership


PERMUTATION_ASSUMPTIONS = {
    "unrestricted": "All observation-level outcome labels are exchangeable under the null.",
    "group_level": "Groups are independent and exchangeable: each group's outcomes move together as a block to another group with the same number of rows (repeated measures keep their within-group pattern).",
    "within_group": "Outcome labels are exchangeable within each group; group membership is held fixed.",
    "within_block": "Outcome labels are exchangeable within each specified block; block membership is held fixed.",
}


def permute_outcome(y, rng, *, scheme: str, groups=None, blocks=None, confirmed=False):
    if not confirmed:
        raise ValueError(
            "Explicitly confirm the exchangeability assumption before permutation inference."
        )
    if scheme not in PERMUTATION_ASSUMPTIONS:
        raise ValueError("Select an explicit supported permutation scheme.")
    y = np.asarray(y)
    if scheme == "unrestricted":
        return y[rng.permutation(len(y))]
    labels = blocks if scheme == "within_block" else groups
    if labels is None or len(labels) != len(y) or pd.isna(labels).any():
        raise ValueError("Restricted permutation needs complete, aligned group or block labels.")
    codes, unique = pd.factorize(labels, sort=False)
    indices = [np.flatnonzero(codes == code) for code in range(len(unique))]
    output = y.copy()
    if scheme == "group_level":
        # Whole-group blocks are swapped between groups of equal size, keeping each group's
        # row order. Constant-outcome groups are the special case of blocks of one value;
        # repeated measures whose outcome varies by occasion are handled the same way.
        sizes = np.array([len(index) for index in indices])
        movable = 0
        for size in np.unique(sizes):
            members = [index for index in indices if len(index) == size]
            if len(members) < 2:
                continue
            movable += size * len(members)
            blocks = [y[index] for index in members]
            for target, source in zip(members, rng.permutation(len(members))):
                output[target] = blocks[source]
        if movable < max(2, 0.5 * len(y)):
            raise ValueError(
                "Whole-group permutation swaps groups that have the same number of rows, and "
                "fewer than half of the rows belong to such groups. Run without the permutation "
                "test, or use a design with a more even number of rows per group."
            )
        if len(np.unique(y)) < 2:
            raise ValueError("No outcome variation is available to permute.")
    else:
        if not any(len(np.unique(y[index])) > 1 for index in indices):
            raise ValueError("There is no within-group/block outcome variation to permute.")
        for index in indices:
            output[index] = y[rng.permutation(index)]
    return output
