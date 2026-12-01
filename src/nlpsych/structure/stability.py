"""Identity-aware matching of exploratory cluster solutions."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score


def collapse_resampled_labels(document_ids, labels):
    """Deduplicate bootstrap observations for comparison, not for model fitting.

    Majority labels define an observation's comparison label. Ties are noise.
    Conflicts are counted so a repeated identity never inflates agreement.
    """
    ids, labels = list(document_ids), np.asarray(labels)
    if labels.ndim != 1 or len(ids) != len(labels):
        raise ValueError("Document identities and labels must align.")
    if not np.issubdtype(labels.dtype, np.integer) or np.any(labels < -1):
        raise ValueError("Membership labels must be integers >= -1.")
    groups = {}
    for document_id, label in zip(ids, labels):
        groups.setdefault(document_id, []).append(int(label))
    collapsed, conflicts, ties = [], 0, 0
    for observations in groups.values():
        counts = Counter(observations)
        winners = [label for label, n in counts.items() if n == max(counts.values())]
        conflicts += len(counts) > 1
        ties += len(winners) > 1
        collapsed.append(winners[0] if len(winners) == 1 else -1)
    return {
        "document_ids": list(groups),
        "labels": np.array(collapsed, dtype=int),
        "sampled_rows": len(ids),
        "unique_observations": len(groups),
        "duplicate_rows": len(ids) - len(groups),
        "conflicting_identities": conflicts,
        "tied_identities": ties,
    }


def match_clusters(
    reference_ids, reference_labels, candidate_ids, candidate_labels, *, minimum_jaccard=0.0
):
    """Maximum-total-Jaccard one-to-one matching on shared unique identities.

    Noise is excluded from matching and retained in ARI and noise agreement.
    Observed unmatched topics score zero; unobserved reference topics are NA.
    """
    reference_ids, candidate_ids = list(reference_ids), list(candidate_ids)
    if len(set(reference_ids)) != len(reference_ids) or len(set(candidate_ids)) != len(
        candidate_ids
    ):
        raise ValueError(
            "Comparison requires unique document identities; collapse bootstrap duplicates first."
        )
    if not 0 <= minimum_jaccard <= 1:
        raise ValueError("Minimum Jaccard must lie between zero and one.")
    ref = collapse_resampled_labels(reference_ids, reference_labels)
    cand = collapse_resampled_labels(candidate_ids, candidate_labels)
    a, b = (
        dict(zip(ref["document_ids"], ref["labels"])),
        dict(zip(cand["document_ids"], cand["labels"])),
    )
    shared = [document_id for document_id in reference_ids if document_id in b]
    shared_set = set(shared)
    ref_topics = sorted({int(label) for label in a.values() if label != -1})
    cand_topics = sorted({int(label) for label in b.values() if label != -1})
    ref_sets = {label: {key for key in shared if a[key] == label} for label in ref_topics}
    cand_sets = {label: {key for key in shared if b[key] == label} for label in cand_topics}
    observed_ref = [label for label in ref_topics if ref_sets[label]]
    observed_cand = [label for label in cand_topics if cand_sets[label]]
    matrix = np.zeros((len(observed_ref), len(observed_cand)))
    for i, left in enumerate(observed_ref):
        for j, right in enumerate(observed_cand):
            union = ref_sets[left] | cand_sets[right]
            matrix[i, j] = len(ref_sets[left] & cand_sets[right]) / len(union)
    matches = {}
    if matrix.size:
        rows, columns = linear_sum_assignment(matrix, maximize=True)
        matches = {
            observed_ref[i]: observed_cand[j]
            for i, j in zip(rows, columns)
            if matrix[i, j] > 0 and matrix[i, j] >= minimum_jaccard
        }
    rows = []
    for topic in ref_topics:
        candidate = matches.get(topic)
        shared_n = len(ref_sets[topic])
        score = (
            (
                len(ref_sets[topic] & cand_sets[candidate])
                / len(ref_sets[topic] | cand_sets[candidate])
            )
            if candidate is not None
            else (0.0 if shared_n else np.nan)
        )
        rows.append(
            {
                "reference_topic": topic,
                "candidate_topic": candidate,
                "jaccard": score,
                "reference_n_full": sum(label == topic for label in a.values()),
                "reference_n_shared": shared_n,
                "candidate_n_shared": len(cand_sets[candidate]) if candidate is not None else 0,
                "status": "matched"
                if candidate is not None
                else ("unmatched_reference" if shared_n else "unobserved_reference"),
            }
        )
    for topic in cand_topics:
        if topic not in matches.values():
            rows.append(
                {
                    "reference_topic": None,
                    "candidate_topic": topic,
                    "jaccard": 0.0 if cand_sets[topic] else np.nan,
                    "reference_n_full": 0,
                    "reference_n_shared": 0,
                    "candidate_n_shared": len(cand_sets[topic]),
                    "status": "unmatched_candidate" if cand_sets[topic] else "unobserved_candidate",
                }
            )
    per_topic = pd.DataFrame(
        rows,
        columns=[
            "reference_topic",
            "candidate_topic",
            "jaccard",
            "reference_n_full",
            "reference_n_shared",
            "candidate_n_shared",
            "status",
        ],
    )
    observed_rows = per_topic.loc[per_topic["reference_n_shared"] > 0]
    ref_labels_shared = [a[key] for key in shared]
    cand_labels_shared = [b[key] for key in shared]
    summary = {
        "shared_unique_documents": len(shared),
        "reference_coverage": len(shared) / len(reference_ids) if reference_ids else np.nan,
        "candidate_coverage": len(shared) / len(candidate_ids) if candidate_ids else np.nan,
        "reference_topics": len(ref_topics),
        "candidate_topics": len(cand_topics),
        "matched_topics": len(matches),
        "unmatched_reference_topics": len(observed_ref) - len(matches),
        "unobserved_reference_topics": len(ref_topics) - len(observed_ref),
        "unmatched_candidate_topics": len(observed_cand) - len(matches),
        "mean_reference_jaccard": float(observed_rows["jaccard"].mean())
        if len(observed_rows)
        else np.nan,
        "weighted_reference_jaccard": float(
            np.average(observed_rows["jaccard"], weights=observed_rows["reference_n_shared"])
        )
        if len(observed_rows)
        else np.nan,
        "ari_including_noise": float(adjusted_rand_score(ref_labels_shared, cand_labels_shared))
        if len(shared) >= 2
        else np.nan,
        "noise_agreement": float(
            np.mean((np.asarray(ref_labels_shared) == -1) == (np.asarray(cand_labels_shared) == -1))
        )
        if shared
        else np.nan,
        "reference_noise_fraction_shared": float(np.mean(np.asarray(ref_labels_shared) == -1))
        if shared
        else np.nan,
        "candidate_noise_fraction_shared": float(np.mean(np.asarray(cand_labels_shared) == -1))
        if shared
        else np.nan,
    }
    return {
        "summary": summary,
        "topics": per_topic,
        "jaccard_matrix": pd.DataFrame(matrix, index=observed_ref, columns=observed_cand),
        "shared_ids": shared_set,
    }


def representative_consistency(
    matches, reference_representatives, candidate_representatives, shared_ids
):
    """Identity overlap of geometric representatives on comparison support."""
    # Topic keys become strings when a project is saved and reopened (JSON objects).
    reference_representatives = {int(k): v for k, v in reference_representatives.items()}
    candidate_representatives = {int(k): v for k, v in candidate_representatives.items()}
    rows = []
    for match in matches.to_dict("records"):
        if match["status"] != "matched":
            continue
        reference, candidate = int(match["reference_topic"]), int(match["candidate_topic"])
        a = set(reference_representatives.get(reference, [])) & set(shared_ids)
        b = set(candidate_representatives.get(candidate, [])) & set(shared_ids)
        rows.append(
            {
                "reference_topic": reference,
                "candidate_topic": candidate,
                "reference_representatives_observed": len(a),
                "candidate_representatives_observed": len(b),
                "representative_jaccard": len(a & b) / len(a | b) if a and b else np.nan,
            }
        )
    return pd.DataFrame(rows)
