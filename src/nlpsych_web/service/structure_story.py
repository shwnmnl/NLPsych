"""Plain-language reading of saved topic solutions and their comparisons.

A topic page leads with the answer (how many topics, how many responses fit none, do the topics
come back when refit?), then the topics themselves, then the robustness checks attached to the
solution: the latest stability check that names it as its reference, and the latest size search on
the same representation. Everything is read from saved tables; nothing is refit.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

NUMBER_WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
    10: "ten",
}
STABLE = 0.8
UNSTABLE = 0.5


def _count(value: int) -> str:
    return NUMBER_WORDS.get(value, str(value))


def _plural(value: int, word: str) -> str:
    return f"{_count(value)} {word}{'' if value == 1 else 's'}"


def _r2(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    text = f"{abs(value):.2f}"
    return ("−" if value < 0 else "") + (text[1:] if text.startswith("0") else text)


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _latest(project, analysis_type: str, predicate) -> Any | None:
    found = None
    for saved in project.analyses.values():
        if saved.analysis_type == analysis_type and not saved.stale and predicate(saved):
            found = saved
    return found


def _stability(project, saved) -> dict[str, Any] | None:
    check = _latest(
        project,
        "structure_stability",
        lambda item: item.result.provenance.get("reference_structure_analysis_id") == saved.id,
    )
    if check is None:
        return None
    tables = check.result.tables
    per_topic = tables.get("topic_stability")
    matches = tables.get("topic_matches")
    reruns = tables.get("reruns")
    if per_topic is None or not len(per_topic):
        return None
    completed = (
        reruns.loc[reruns["status"].eq("completed")] if reruns is not None else pd.DataFrame()
    )
    kinds = sorted(set(completed["kind"].astype(str))) if len(completed) else []
    topics = {}
    for topic, rows in per_topic.groupby("reference_topic"):
        mean = _float(rows["mean"].mean())
        minimum = _float(rows["minimum"].min())
        per_rerun = []
        if matches is not None and len(matches):
            for _, match in (
                matches.loc[matches["reference_topic"].eq(topic)].sort_values("rerun").iterrows()
            ):
                per_rerun.append(_float(match["jaccard"]) or 0.0)
        topics[int(topic)] = {
            "mean": mean,
            "minimum": minimum,
            "reruns": per_rerun,
            "evaluated": int(rows["evaluated_reruns"].max()),
        }
    means = [value["mean"] for value in topics.values() if value["mean"] is not None]
    stable = sum(1 for value in means if value >= STABLE)
    kind_text = " and ".join(
        {"seed": "other random seeds", "bootstrap": "resampled responses"}.get(kind, kind)
        for kind in kinds
    )
    runs = len(completed)
    if means and stable == len(means) and min(means) >= 0.999:
        text = (
            f"{_count(runs).capitalize()} refits with {kind_text} matched every topic to the one here with identical "
            "membership (Jaccard overlap 1.00)."
        )
    elif means:
        text = (
            f"Across {runs} refits with {kind_text}, {stable} of {len(means)} topics came back "
            f"with most of the same responses (average overlap {_r2(sum(means) / len(means))}). "
            "Overlap is the share of responses two topics have in common (Jaccard); 1.00 means "
            "identical."
        )
    else:
        text = "No topics could be matched across refits."
    return {
        "analysis_id": check.id,
        "runs": runs,
        "kinds": kinds,
        "kind_text": kind_text,
        "topics": topics,
        "stable": stable,
        "mean": sum(means) / len(means) if means else None,
        "text": text,
    }


def _search(project, saved, fitted_size: int | None) -> dict[str, Any] | None:
    representation = saved.result.provenance.get("representation_analysis_id")
    search = _latest(
        project,
        "structure_search",
        lambda item: item.result.provenance.get("representation_analysis_id") == representation,
    )
    if search is None:
        return None
    summary = search.result.tables.get("summary")
    if summary is None or not len(summary):
        return None
    rows = [
        {
            "size": int(row["min_cluster_size"]),
            "topics": _float(row["topics_mean"]),
            "topics_min": int(row["topics_min"]),
            "topics_max": int(row["topics_max"]),
            "unassigned": _float(row["unassigned_fraction"]),
            "agreement": _float(row["seed_agreement"]),
        }
        for _, row in summary.sort_values("min_cluster_size").iterrows()
    ]
    current = next((row for row in rows if row["size"] == fitted_size), None)
    text = ""
    same: list[int] = []
    if current is not None:
        target = current["topics"]
        same = [row["size"] for row in rows if row["topics"] == target]
        index = [row["size"] for row in rows].index(fitted_size)
        low = high = index
        while low > 0 and rows[low - 1]["topics"] == target:
            low -= 1
        while high < len(rows) - 1 and rows[high + 1]["topics"] == target:
            high += 1

        def count(row) -> str:
            """'three topics', 'no topics', or '2 to 3 topics depending on the seed'."""
            if row["topics_min"] != row["topics_max"]:
                return f"{row['topics_min']} to {row['topics_max']} topics, depending on the seed"
            if row["topics_min"] == 0:
                return "no topics"
            return _plural(row["topics_min"], "topic")

        span = (
            f"Sizes {rows[low]['size']} to {rows[high]['size']} give"
            if high > low
            else f"Only size {fitted_size} gives"
        )
        text = f"{span} {count(current)}; this solution uses {fitted_size}."
        if low > 0:
            before = rows[low - 1]
            text += f" At {before['size']} there are {count(before)}."
        if high < len(rows) - 1:
            after = rows[high + 1]
            text += f" At {after['size']} there are {count(after)}" + (
                f", with {after['unassigned'] * 100:.0f}% of responses left out."
                if after["unassigned"]
                else "."
            )
    else:
        text = "The latest size search on this representation did not include this solution's size."
    return {
        "analysis_id": search.id,
        "rows": rows,
        "fitted_size": fitted_size,
        "same_sizes": same,
        "text": text,
    }


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join(str(text).split())
    for stop in (". ", "? ", "! "):
        if stop in text[: limit + 2]:
            return text[: text.index(stop) + 1]
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def structure_story(project, saved) -> dict[str, Any]:
    result = saved.result
    tables, settings = result.tables, result.settings
    topics_table = tables["topics"]
    assignments = tables.get("assignments")
    n = int(len(assignments)) if assignments is not None else int(topics_table["count"].sum())
    noise = (
        int(assignments["topic_id"].eq(-1).sum())
        if assignments is not None and "topic_id" in assignments
        else 0
    )
    real = topics_table.loc[topics_table["topic_id"].astype(int) != -1]
    k = int(len(real))
    diagnostics = tables.get("cluster_diagnostics")
    silhouette = (
        {
            int(row["topic_id"]): _float(row.get("sampled_silhouette_mean"))
            for _, row in diagnostics.iterrows()
        }
        if diagnostics is not None and "sampled_silhouette_mean" in diagnostics
        else {}
    )
    fitted_size = settings.get("hdbscan_min_cluster_size")
    fitted_size = int(fitted_size) if fitted_size is not None else None
    stability = _stability(project, saved)
    search = _search(project, saved, fitted_size)

    topics = []
    for _, row in real.sort_values("count", ascending=False).iterrows():
        topic = int(row["topic_id"])
        docs = [part for part in str(row.get("representative_docs") or "").split(" || ") if part]
        sep = silhouette.get(topic)
        topics.append(
            {
                "topic_id": topic,
                "count": int(row["count"]),
                "share": float(row["count"]) / n if n else 0.0,
                "terms": [
                    term.strip()
                    for term in str(row.get("top_terms") or "").split(",")
                    if term.strip()
                ],
                "quotes": [_first_sentence(doc) for doc in docs[:2]],
                "separation": sep,
                "separation_label": (
                    None
                    if sep is None
                    else "Clearly separate"
                    if sep >= 0.5
                    else "Partly overlaps others"
                    if sep >= 0.25
                    else "Overlaps others"
                ),
                "stability": stability["topics"].get(topic) if stability else None,
            }
        )

    left_out = (
        f"{noise} response{'s' if noise != 1 else ''} ({noise / n * 100:.0f}%) fit no topic."
        if noise and n
        else ""
    )
    if k == 0:
        verdict, headline = "check", "No topics were found: every response was left out."
    elif stability is None:
        verdict = "untested"
        headline = f"The {n} responses fall into {_plural(k, 'topic')}. Stability has not been checked yet."
    else:
        means = [t["mean"] for t in stability["topics"].values() if t["mean"] is not None]
        if means and min(means) >= STABLE:
            verdict = "ready"
            headline = (
                f"The {n} responses fall into {_plural(k, 'topic')}, and the same "
                f"{_count(k) if k > 1 else 'topic'} come{'s' if k == 1 else ''} back when the model is refit."
            )
        else:
            verdict = "check"
            weak = sum(1 for value in means if value < STABLE)
            headline = (
                f"The {n} responses fall into {_plural(k, 'topic')}, but {_count(weak)} of them "
                f"change{'s' if weak == 1 else ''} when the model is refit."
            )
    if noise and n and noise / n > 0.3 and verdict == "ready":
        verdict = "check"
    detail = " ".join(
        part
        for part in (
            "Every response was assigned to a topic." if not noise else left_out,
            stability["text"]
            if stability
            else "Check stability to see whether the topics come back with other random seeds.",
            search["text"] if search else "",
        )
        if part
    )
    facts = [
        {
            "label": "Topics",
            "value": str(k),
            "note": "sizes "
            + ", ".join(str(t["count"]) for t in topics[:6])
            + ("…" if k > 6 else ""),
        },
        {
            "label": "Assigned",
            "value": f"{n - noise} of {n}",
            "note": "none left out" if not noise else f"{noise / n * 100:.0f}% fit no topic",
        },
    ]
    if stability:
        identical = all((t["minimum"] or 0) >= 0.999 for t in stability["topics"].values())
        facts.append(
            {
                "label": "Stable topics",
                "value": f"{stability['stable']} of {len(stability['topics'])}",
                "note": (
                    f"identical in all {stability['runs']} refits"
                    if identical
                    else f"average overlap {_r2(stability['mean'])} over {stability['runs']} refits"
                ),
            }
        )
    if search and search["same_sizes"]:
        sizes = search["same_sizes"]
        facts.append(
            {
                "label": "Other topic sizes",
                "value": f"{sizes[0]} – {sizes[-1]}" if len(sizes) > 1 else str(sizes[0]),
                "note": f"give {_plural(k, 'topic')}",
            }
        )
    return {
        "n": n,
        "noise": noise,
        "k": k,
        "fitted_size": fitted_size,
        "verdict": verdict,
        "headline": headline,
        "detail": detail,
        "facts": facts,
        "topics": topics,
        "stability": stability,
        "search": search,
        "methods_text": methods_paragraph(settings, n, noise, k, fitted_size, stability, search),
    }


def methods_paragraph(settings, n, noise, k, fitted_size, stability, search) -> str:
    reducer = str(settings.get("cluster_reduce_method") or "umap")
    dims = settings.get("cluster_reduce_n_components")
    if reducer == "umap":
        reduction = (
            f"reduced to {dims} dimensions with UMAP ({settings.get('umap_n_neighbors', 15)} "
            f"neighbours, {settings.get('umap_metric', 'cosine')} distance)"
        )
    elif reducer == "pca":
        reduction = f"reduced to {dims} dimensions with PCA"
    else:
        reduction = "used without dimension reduction"
    ngram = settings.get("ngram_range") or [1, 1]
    phrases = {1: "single words", 2: "unigrams and bigrams", 3: "terms of up to three words"}.get(
        int(ngram[-1]) if ngram else 1, "terms"
    )
    stop = ", stop words removed" if settings.get("vectorizer_stop_words") else ""
    text = (
        f"Topics were identified with BERTopic. Saved sentence embeddings were {reduction} and "
        f"clustered with HDBSCAN (smallest topic size {fitted_size}); topics were described by "
        f"c-TF-IDF terms ({phrases}{stop})."
    )
    text += (
        f" All {n} responses were assigned to one of {k} topics."
        if not noise
        else f" Of {n} responses, {n - noise} were assigned to one of {k} topics and {noise} "
        f"({noise / n * 100:.0f}%) to none."
    )
    if stability:
        text += (
            f" Refitting with {stability['kind_text']} ({stability['runs']} refits) recovered "
            f"{stability['stable']} of {k} topics (mean Jaccard overlap = {_r2(stability['mean'])})."
        )
    if search and search["same_sizes"] and len(search["same_sizes"]) > 1:
        text += (
            f" Smallest topic sizes from {search['same_sizes'][0]} to {search['same_sizes'][-1]} "
            f"yielded the same number of topics."
        )
    return text


def comparison_story(project, saved) -> dict[str, Any]:
    """What changed between two saved solutions, read from both solutions' assignments."""
    result = saved.result
    reference = project.analyses.get(result.settings.get("reference_id"))
    candidate = project.analyses.get(result.settings.get("candidate_id"))
    if reference is None or candidate is None:
        raise KeyError("A compared solution is no longer in the project.")
    left = reference.result.tables["assignments"].set_index("document_id")["topic_id"].astype(int)
    right = candidate.result.tables["assignments"].set_index("document_id")["topic_id"].astype(int)
    shared = left.index.intersection(right.index)
    table = pd.crosstab(left.loc[shared], right.loc[shared])
    summary = result.tables["summary"].iloc[0]
    overlaps = result.tables.get("topic_overlaps")
    kept, merged, split = [], [], []
    if overlaps is not None and len(overlaps):
        for topic, rows in overlaps.groupby("reference_topic"):
            relations = set(rows["relationship"])
            if (
                relations == {"matched"}
                and len(rows) == 1
                and float(rows["jaccard"].iloc[0]) >= 0.8
            ):
                kept.append(int(topic))
            elif "split" in relations or "split_and_merge" in relations:
                split.append(int(topic))
            if "merge" in relations or "split_and_merge" in relations:
                merged.append(int(topic))
    ref_noise = int((left.loc[shared] == -1).sum())
    cand_noise = int((right.loc[shared] == -1).sum())
    ref_topics = int(summary.get("reference_topics", 0))
    cand_topics = int(summary.get("candidate_topics", 0))
    parts = []
    if kept:
        parts.append(f"{_plural(len(kept), 'topic')} stay{'s' if len(kept) == 1 else ''} the same")
    if merged:
        parts.append(f"{_plural(len(merged), 'topic')} merge")
    if split:
        parts.append(f"{_plural(len(split), 'topic')} split")
    noise_change = cand_noise - ref_noise
    headline = (
        f"{reference.name} has {_plural(ref_topics, 'topic')}, {candidate.name} has {cand_topics}"
        + (": " + ", ".join(parts) if parts else "")
        + "."
    )
    if noise_change:
        headline += (
            f" {abs(noise_change)} more response{'s are' if abs(noise_change) != 1 else ' is'} "
            f"left out in {candidate.name if noise_change > 0 else reference.name}."
        )
    ari = _float(summary.get("ari_including_noise"))
    return {
        "reference": {"id": reference.id, "name": reference.name},
        "candidate": {"id": candidate.id, "name": candidate.name},
        "headline": headline,
        "facts": [
            {"label": "Topics", "value": f"{ref_topics} → {cand_topics}", "note": None},
            {
                "label": "Left out",
                "value": f"{ref_noise} → {cand_noise}",
                "note": f"of {len(shared)} shared responses",
            },
            {
                "label": "Agreement",
                "value": _r2(ari),
                "note": "adjusted Rand index; 1 = identical grouping",
            },
        ],
        "rows": [int(value) for value in table.index],
        "columns": [int(value) for value in table.columns],
        "counts": table.to_numpy().astype(int).tolist(),
        "kept": kept,
        "merged": merged,
        "split": split,
        "changed": int(result.results.get("changed_documents", 0) or 0),
    }
