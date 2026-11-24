"""Reusable predictor definitions with document alignment and learned-score guards."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Derived-variable kinds produced by a model fitted on every row (including rows that later
# serve as held-out or test data). Topic models cannot be refit inside each fold because
# topic identities change between fits, so these are disclosed instead of refit.
CORPUS_FITTED_KINDS = {"topic_assignment": "topic model"}


def corpus_fitted_sources(column, derived_variables, seen=None):
    """Kinds of full-corpus fits that a variable is, or is derived from."""
    seen = set() if seen is None else seen
    derived = derived_variables.get(column)
    if derived is None or column in seen:
        return set()
    seen.add(column)
    found = {derived.kind} & set(CORPUS_FITTED_KINDS)
    for parent in derived.inputs:
        found |= corpus_fitted_sources(parent, derived_variables, seen)
    return found


def build_predictor_blocks(
    frame: pd.DataFrame, definitions: dict, *, representations=None, derived_variables=None
) -> dict[str, pd.DataFrame]:
    representations, derived_variables = representations or {}, derived_variables or {}
    output = {}
    for name, definition in definitions.items():
        variables = definition.get("variables", [])
        absent = set(variables) - set(frame)
        if absent:
            raise ValueError(f"Predictor variables are absent: {sorted(absent)}")
        direct = []
        factor_blocks = []
        corpus_fitted = {}
        data = pd.DataFrame(index=frame.index)
        for column in variables:
            derived = derived_variables.get(column)
            kind = getattr(derived, "kind", None)
            if kind == "factor_score":
                settings = dict(derived.definition["settings"])
                inputs = list(derived.inputs)
                data[inputs] = frame[inputs]
                factor_blocks.append(
                    {
                        "name": column,
                        "items": inputs,
                        "settings": settings,
                        "scoring_spec": settings.get("scoring_spec"),
                        "factors": [derived.definition["factor"]],
                    }
                )
            else:

                def learned_ancestor(variable):
                    if variable not in derived_variables:
                        return False
                    obj = derived_variables[variable]
                    return obj.kind == "factor_score" or any(
                        learned_ancestor(c) for c in obj.inputs
                    )

                if learned_ancestor(column):
                    raise ValueError(
                        "A derived predictor depends on full-data factor scores. Select the factor score directly "
                        "for refitting inside folds, or define a training-only transformation."
                    )
                data[column] = frame[column]
                direct.append(column)
                sources = corpus_fitted_sources(column, derived_variables)
                if sources:
                    corpus_fitted[column] = sorted(CORPUS_FITTED_KINDS[k] for k in sources)
        for identifier in definition.get("representations", []):
            if identifier not in representations:
                raise ValueError("A predictor representation is missing or stale.")
            representation = representations[identifier]
            result = representation.result if hasattr(representation, "result") else representation
            values, metadata = result.results["embeddings"], result.results["metadata"]
            metadata = metadata.copy()
            if (
                len(values) != len(metadata)
                or metadata.duplicated(["source_column", "index"]).any()
            ):
                raise ValueError("Representation metadata must align uniquely with embedding rows.")
            source_choices = definition.get("sources", {}).get(identifier)
            if source_choices:
                mask = metadata.source_column.isin(source_choices).to_numpy()
                values, metadata = np.asarray(values)[mask], metadata.loc[mask]
            if not len(metadata):
                raise ValueError(
                    "The selected representation contains no documents for those text sources."
                )
            if definition.get("source_aggregation", "mean") != "mean":
                raise ValueError(
                    "The supported document aggregation is an explicit arithmetic mean across selected text sources."
                )
            matrix = pd.DataFrame(
                values,
                index=metadata["index"].to_numpy(),
                columns=[
                    f"embedding::{identifier}::{i}" for i in range(np.asarray(values).shape[1])
                ],
            )
            matrix = matrix.groupby(level=0, sort=False).mean().reindex(frame.index)
            if set(matrix.columns) & set(data):
                raise ValueError("Predictor feature names collide.")
            data = data.join(matrix)
            direct.extend(matrix.columns)
        if data.empty or not len(data.columns):
            raise ValueError(f"Predictor set {name!r} has no features.")
        data.attrs["direct_columns"] = list(dict.fromkeys(direct))
        data.attrs["factor_blocks"] = factor_blocks
        data.attrs["corpus_fitted_columns"] = corpus_fitted
        output[name] = data
    return output
