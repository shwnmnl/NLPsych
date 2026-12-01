"""Plain-language reading of text representations and of comparisons between two models.

A representation's page answers "what did the model make of my texts?": were all texts encoded,
was anything cut, and do the closest responses read as similar? A comparison's page answers "do
two models organise the texts the same way?". Everything is read from the saved embeddings; no
model is loaded.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from nlpsych.language.model_registry import curated_embedding_model

NEIGHBOURS_SHOWN = 3
NEIGHBOUR_ROWS = 80  # responses with precomputed neighbours (the rest are fetched on demand)
MAP_ROWS = 5000
TEXT_CHARS = 280
AGREEMENT_BANDS = ((0.3, "different"), (0.6, "partly alike"), (0.85, "broadly alike"))


def _r2(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    text = f"{abs(value):.2f}"
    return ("−" if value < 0 else "") + (text[1:] if text.startswith("0") else text)


def _short(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_CHARS else text[: TEXT_CHARS - 1].rstrip() + "…"


def model_label(model_id: str) -> str:
    curated = curated_embedding_model(model_id)
    if curated:
        return str(curated["label"]).split(" · ")[0]
    return model_id.split("/")[-1]


def _row_ids(result) -> list[str]:
    metadata = result.results["metadata"]
    return [str(value) for value in metadata["index"]]


def _unit(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.where(norms > 0, norms, 1)


def neighbours_for(result, row_id: str, k: int = NEIGHBOURS_SHOWN) -> list[dict[str, Any]]:
    """The k responses most similar (cosine) to one response."""
    ids = _row_ids(result)
    if row_id not in ids:
        raise KeyError(row_id)
    unit = _unit(np.asarray(result.results["embeddings"], dtype=float))
    position = ids.index(row_id)
    similarity = unit @ unit[position]
    similarity[position] = -np.inf
    order = np.argsort(-similarity)[:k]
    texts = result.results["texts"]
    return [
        {"id": ids[j], "text": _short(texts[j]), "similarity": round(float(similarity[j]), 3)}
        for j in order
    ]


def _variables(project, ids: list[str]) -> list[dict[str, Any]]:
    """Variables to colour the map by: categorical (2–12 levels) and numeric outcomes/covariates."""
    frame = project.frame
    out = []
    for name, role in project.roles.items():
        if name not in frame or len(out) >= 6:
            continue
        kind = getattr(role, "role", "")
        series = frame[name].reindex(ids) if frame.index.astype(str).isin(ids).any() else None
        if series is None:
            continue
        if kind in {"categorical", "group", "condition"}:
            levels = series.dropna().unique()
            if 2 <= len(levels) <= 12:
                out.append(
                    {
                        "name": name,
                        "kind": "categorical",
                        "values": [None if pd.isna(v) else str(v) for v in series],
                    }
                )
        elif kind in {"outcome", "covariate", "continuous"} and pd.api.types.is_numeric_dtype(
            series
        ):
            out.append(
                {
                    "name": name,
                    "kind": "numeric",
                    "values": [None if pd.isna(v) else float(v) for v in series],
                }
            )
    return out


def representation_story(project, saved) -> dict[str, Any]:
    result = saved.result
    settings, provenance = result.settings, result.provenance
    embeddings = np.asarray(result.results["embeddings"], dtype=float)
    ids = _row_ids(result)
    texts = result.results["texts"]
    n, dims = embeddings.shape
    model_id = str(settings.get("model_id") or provenance.get("model_id") or "unknown model")
    label = model_label(model_id)
    limit = int(settings.get("maximum_length") or provenance.get("maximum_token_length") or 0)
    strategy = str(settings.get("strategy") or provenance.get("actual_truncation_strategy") or "")
    tokens = result.tables.get("token_diagnostics")
    longest = int(tokens["content_tokens"].max()) if tokens is not None and len(tokens) else None
    over = int(tokens["exceeds_limit"].astype(bool).sum()) if tokens is not None else 0
    excluded = int(provenance.get("excluded_text_cells") or 0)
    seconds = provenance.get("elapsed_seconds")
    fields = ", ".join(result.inputs)
    unit = _unit(embeddings)

    # Does it make sense? Responses that share a group should sit closer than those that don't.
    variables = _variables(project, ids)
    group_check = None
    group = next((v for v in variables if v["kind"] == "categorical"), None)
    if group is not None and n >= 6:
        sample = np.arange(n) if n <= 2000 else np.random.default_rng(0).choice(n, 2000, False)
        values = np.asarray([group["values"][i] for i in sample], dtype=object)
        similarity = unit[sample] @ unit[sample].T
        same = values[:, None] == values[None, :]
        valid = (values[:, None] != None) & (values[None, :] != None)  # noqa: E711
        off = ~np.eye(len(sample), dtype=bool)
        within = similarity[same & valid & off]
        across = similarity[~same & valid]
        if within.size and across.size:
            group_check = {
                "variable": group["name"],
                "within": float(within.mean()),
                "across": float(across.mean()),
            }

    # Short texts that fit, long texts split (chunked) or cut (truncated).
    if over and strategy == "truncate":
        verdict = "check"
        headline = (
            f"{n} texts were turned into embeddings, but {over} long "
            f"{'text was' if over == 1 else 'texts were'} cut to the model's limit."
        )
    elif over:
        verdict = "ready"
        headline = (
            f"All {n} texts were turned into embeddings; {over} long "
            f"{'text was' if over == 1 else 'texts were'} split into parts so no words were lost."
        )
    else:
        verdict = "ready"
        headline = f"All {n} texts were turned into embeddings, and nothing was cut."
    detail = (
        f"Each response is now a list of {dims} numbers that places it near responses with "
        f"similar meaning."
    )
    if longest is not None and limit and not over:
        detail += (
            f" The longest response used {longest} of the model's {limit} tokens, so every word "
            "counted."
        )
    if excluded:
        detail += (
            f" {excluded} blank or missing {'cell was' if excluded == 1 else 'cells were'} skipped."
        )
    if group_check:
        closer = group_check["within"] > group_check["across"]
        detail += (
            f" Responses with the same {group_check['variable']} sit "
            f"{'closer together' if closer else 'no closer'} than responses with a different one."
        )
    facts = [
        {
            "label": "Texts",
            "value": str(n),
            "note": "none blank" if not excluded else f"{excluded} blank skipped",
        },
        {"label": "Model", "value": label, "note": f"{dims} dimensions"},
    ]
    if longest is not None and limit:
        facts.append(
            {
                "label": "Longest text",
                "value": f"{longest} tokens",
                "note": f"limit {limit}" + (" · nothing cut" if not over else f" · {over} over"),
            }
        )
    if group_check:
        facts.append(
            {
                "label": f"Same {group_check['variable']}",
                "value": f"{_r2(group_check['within'])} vs {_r2(group_check['across'])}",
                "note": "similarity within vs across",
            }
        )

    # Neighbours for the first responses; others come from the neighbours endpoint.
    picks = [
        {"id": ids[i], "text": _short(texts[i]), "neighbours": neighbours_for(result, ids[i])}
        for i in range(min(n, NEIGHBOUR_ROWS))
    ]
    # A 2D view for looking (PCA of the unit embeddings); analyses use the full vectors.
    rows = np.arange(n) if n <= MAP_ROWS else np.random.default_rng(0).choice(n, MAP_ROWS, False)
    centred = unit[rows] - unit[rows].mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    coordinates = centred @ vt[:2].T
    projections = [
        item.id
        for item in project.analyses.values()
        if item.analysis_type == "projection"
        and not item.stale
        and item.result.provenance.get("source_representation_id") == saved.id
    ]
    revision = str(settings.get("revision") or "")
    curated = curated_embedding_model(model_id)
    methods = (
        f"Each of the {n} {fields} responses was encoded with the sentence-transformers model "
        f"{model_id}"
        + (f" (revision {revision[:7]})" if revision else "")
        + f", giving {dims}-dimensional embeddings"
        + (", L2-normalised" if settings.get("normalize") else "")
        + ", computed locally with NLPsych."
    )
    if longest is not None and limit:
        methods += (
            f" No response exceeded the model's {limit}-token input limit (maximum {longest} "
            "tokens), so no text was truncated or split."
            if not over
            else f" {over} responses exceeded the {limit}-token limit and were "
            + (
                "truncated."
                if strategy == "truncate"
                else "split into chunks whose embeddings were averaged."
            )
        )
    return {
        "verdict": verdict,
        "headline": headline,
        "detail": detail,
        "facts": facts,
        "model_id": model_id,
        "model_label": label,
        "model_card": (curated or {}).get("model_card_url") or f"https://huggingface.co/{model_id}",
        "fields": list(result.inputs),
        "n": n,
        "dimensions": dims,
        "seconds": float(seconds) if seconds is not None else None,
        "group_check": group_check,
        "picks": picks,
        "map": {
            "ids": [ids[i] for i in rows],
            "x": [round(float(v), 5) for v in coordinates[:, 0]],
            "y": [round(float(v), 5) for v in coordinates[:, 1]],
            "texts": [_short(texts[i]) for i in rows],
            "variables": [
                {**variable, "values": [variable["values"][i] for i in rows]}
                for variable in variables
            ],
        },
        "projection_ids": projections,
        "methods_text": methods,
    }


def _band(value: float) -> str:
    for limit, name in AGREEMENT_BANDS:
        if value < limit:
            return name
    return "nearly identical"


def comparison_story(project, saved) -> dict[str, Any]:
    """Do two models organise the same texts the same way?"""
    result = saved.result
    ids = list(
        result.provenance.get("source_representation_ids")
        or result.provenance.get("analysis_dependencies")
        or []
    )
    reps = [project.analyses.get(identifier) for identifier in ids[:2]]
    if len(reps) < 2 or any(item is None for item in reps):
        raise KeyError("A compared representation is no longer in the project.")
    metrics = result.tables["comparisons"].iloc[0]
    rsa = float(metrics["similarity_spearman_rsa"])
    overlap = float(metrics["neighbor_overlap"])
    k = int(result.settings.get("n_neighbors") or 5)
    names = [model_label(str(item.result.settings.get("model_id") or item.name)) for item in reps]
    coverage = result.tables.get("coverage")
    seconds = (
        [float(value) for value in coverage["elapsed_seconds"]]
        if coverage is not None and "elapsed_seconds" in coverage
        else []
    )
    # Per-response neighbour overlap on the shared responses, from the saved embeddings.
    first, second = reps[0].result, reps[1].result
    ids_a, ids_b = _row_ids(first), _row_ids(second)
    shared = [identifier for identifier in ids_a if identifier in set(ids_b)]
    position_a = {identifier: i for i, identifier in enumerate(ids_a)}
    position_b = {identifier: i for i, identifier in enumerate(ids_b)}
    unit_a = _unit(
        np.asarray(first.results["embeddings"], dtype=float)[[position_a[i] for i in shared]]
    )
    unit_b = _unit(
        np.asarray(second.results["embeddings"], dtype=float)[[position_b[i] for i in shared]]
    )
    n = len(shared)
    chance = k / max(1, n - 1)
    chance_text = "under 1%" if chance < 0.005 else f"{chance * 100:.0f}%"
    differences = []
    per = np.array([])
    if 3 <= n <= 5000:
        sim_a, sim_b = unit_a @ unit_a.T, unit_b @ unit_b.T
        np.fill_diagonal(sim_a, -np.inf)
        np.fill_diagonal(sim_b, -np.inf)
        top_a = np.argsort(-sim_a, axis=1)[:, :k]
        top_b = np.argsort(-sim_b, axis=1)[:, :k]
        per = np.array([len(set(top_a[i]) & set(top_b[i])) / k for i in range(n)])
        texts = first.results["texts"]
        lookup = {identifier: texts[position_a[identifier]] for identifier in shared}
        for i in np.argsort(per, kind="stable")[:3]:
            differences.append(
                {
                    "id": shared[i],
                    "text": _short(lookup[shared[i]]),
                    "shared": int(round(per[i] * k)),
                    "k": k,
                    "first": [_short(lookup[shared[j]]) for j in top_a[i][:2]],
                    "second": [_short(lookup[shared[j]]) for j in top_b[i][:2]],
                }
            )
    band = _band(rsa)
    verdict = "ready" if rsa >= 0.6 else "check"
    headline = {
        "different": "The two models organise these texts differently.",
        "partly alike": "The two models organise these texts only partly alike.",
        "broadly alike": "The two models organise these texts in much the same way.",
        "nearly identical": "The two models organise these texts almost identically.",
    }[band]
    detail = (
        f"Responses that are close under one model tend to be close under the other (rank "
        f"similarity {_r2(rsa)}), and {overlap * 100:.0f}% of each response's {k} nearest "
        f"neighbours are the same under both (chance would give {chance_text})."
    )
    detail += (
        " Results built on either model should agree."
        if verdict == "ready"
        else " Results may depend on the model; check your analysis with both."
    )
    facts = [
        {
            "label": "Overall agreement",
            "value": _r2(rsa),
            "note": "rank similarity · 1 = same ordering",
        },
        {
            "label": "Same nearest neighbours",
            "value": f"{overlap * 100:.0f}%",
            "note": f"chance {chance_text}",
        },
        {"label": "Texts compared", "value": f"{n}", "note": "same responses in both"},
    ]
    if len(seconds) == 2:
        facts.append(
            {
                "label": "Time to encode",
                "value": f"{seconds[0]:.1f} s vs {seconds[1]:.1f} s",
                "note": f"{names[0]} vs {names[1]}",
            }
        )
    methods = (
        f"To check that results did not depend on the embedding model, the {n} responses were "
        f"encoded with both {reps[0].result.settings.get('model_id')} and "
        f"{reps[1].result.settings.get('model_id')}. The rank correlation between their pairwise "
        f"cosine similarities was {_r2(rsa)} (representational similarity analysis), and on "
        f"average {overlap * 100:.0f}% of each response's {k} nearest neighbours were shared "
        f"({chance_text} expected by chance)."
    )
    return {
        "verdict": verdict,
        "band": band,
        "agreement": rsa,
        "headline": headline,
        "detail": detail,
        "facts": facts,
        "names": names,
        "representation_ids": ids[:2],
        "differences": differences,
        "overlap_per_response": [float(value) for value in per],
        "chance": chance,
        "k": k,
        "methods_text": methods,
    }


def neighbour_overlap_figure(project, saved):
    """How many of each response's nearest neighbours the two models share, against chance."""
    import plotly.graph_objects as go

    story = comparison_story(project, saved)
    per = story.get("overlap_per_response") or []
    if not per:
        raise ValueError("Neighbour overlap needs both representations' saved embeddings.")
    k = int(story.get("k", 5))
    figure = go.Figure(
        go.Histogram(
            x=[round(value * k) for value in per],
            xbins={"start": -0.5, "end": k + 0.5, "size": 1},
            marker={"color": "#5b63e0"},
            hovertemplate="%{x} of " + str(k) + " shared: %{y} responses<extra></extra>",
        )
    )
    figure.add_vline(
        x=story["chance"] * k,
        line_dash="dash",
        line_color="#a3a8bd",
        annotation_text="chance",
        annotation_position="top",
    )
    figure.update_layout(
        title={"text": "Shared nearest neighbours per response", "x": 0.02},
        template="plotly_white",
        height=380,
        xaxis={
            "title": f"Of each response's {k} nearest neighbours, how many both models share",
            "dtick": 1,
        },
        yaxis_title="Responses",
        showlegend=False,
    )
    return figure
