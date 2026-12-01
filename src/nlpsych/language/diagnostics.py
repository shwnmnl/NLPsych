"""Bounded descriptive geometry diagnostics and aligned representation comparisons."""

from __future__ import annotations

from itertools import combinations, product
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, pairwise_distances

from nlpsych.shared import AnalysisResult, Diagnostic


def _matrix(values, name="embeddings", *, minimum=3):
    result = np.asarray(values, dtype=float)
    if result.ndim != 2 or result.shape[0] < minimum or result.shape[1] < 1:
        raise ValueError(f"{name} must be a 2D array with at least {minimum} rows and one feature.")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values.")
    return result


def _sample_positions(n, max_samples, seed):
    if not isinstance(max_samples, (int, np.integer)) or not 3 <= max_samples <= 2000:
        raise ValueError(
            "max_samples must be an integer from 3 to 2000 to bound pairwise computations."
        )
    return (
        np.sort(np.random.default_rng(seed).choice(n, max_samples, replace=False))
        if n > max_samples
        else np.arange(n)
    )


def _distances(X, metric):
    if metric not in {"euclidean", "cosine"}:
        raise ValueError("Geometry metrics must be euclidean or cosine.")
    if metric == "cosine" and np.any(np.linalg.norm(X, axis=1) == 0):
        raise ValueError(
            "Cosine geometry is undefined for zero embedding vectors; inspect those rows or choose Euclidean distance."
        )
    result = pairwise_distances(X, metric=metric)
    if not np.isfinite(result).all():
        raise ValueError("Distances are non-finite; inspect embedding magnitudes.")
    np.fill_diagonal(result, 0)
    return result


def _association(a, b):
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"pearson": np.nan, "spearman": np.nan}
    return {
        "pearson": float(pearsonr(a, b).statistic),
        "spearman": float(spearmanr(a, b).statistic),
    }


def _neighbors(distance, k):
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    order = np.argsort(work, axis=1, kind="stable")
    ranks = np.empty_like(order)
    ranks[np.arange(len(order))[:, None], order] = np.arange(1, len(order) + 1)
    return order[:, :k], ranks


def _geometry_from_distances(high_distance, low_distance, k):
    n = len(high_distance)
    if not isinstance(k, (int, np.integer)) or not 1 <= k < n / 2:
        raise ValueError(
            "n_neighbors must be positive and strictly smaller than half the sampled observations."
        )
    high_neighbors, high_ranks = _neighbors(high_distance, k)
    low_neighbors, low_ranks = _neighbors(low_distance, k)
    normalization = 2 / (n * k * (2 * n - 3 * k - 1))
    trust_penalty = np.maximum(high_ranks[np.arange(n)[:, None], low_neighbors] - k, 0).sum()
    continuity_penalty = np.maximum(low_ranks[np.arange(n)[:, None], high_neighbors] - k, 0).sum()
    overlap = np.array([len(set(a) & set(b)) / k for a, b in zip(high_neighbors, low_neighbors)])
    triangles = np.triu_indices(n, 1)
    correlations = _association(high_distance[triangles], low_distance[triangles])
    return {
        "trustworthiness": float(1 - normalization * trust_penalty),
        "continuity": float(1 - normalization * continuity_penalty),
        "neighbor_overlap": float(overlap.mean()),
        "distance_pearson": correlations["pearson"],
        "distance_spearman": correlations["spearman"],
    }


def projection_diagnostics(
    embeddings, coordinates, *, n_neighbors=5, metric="cosine", max_samples=500, seed=42
):
    X, Z = _matrix(embeddings), _matrix(coordinates, "coordinates")
    if len(X) != len(Z):
        raise ValueError("Coordinates must align with every embedding row.")
    positions = _sample_positions(len(X), max_samples, seed)
    high, low = _distances(X[positions], metric), _distances(Z[positions], "euclidean")
    metrics = _geometry_from_distances(high, low, n_neighbors)
    diagnostics = [
        Diagnostic(
            "descriptive_geometry",
            "Geometry scores describe the sampled rows. Distance pairs share observations; correlations are descriptive and have no independent-pair p-values.",
        )
    ]
    if len(positions) < len(X):
        diagnostics.append(
            Diagnostic(
                "sampled_geometry",
                f"Pairwise metrics use {len(positions)} of {len(X)} rows selected with seed {seed}; recorded positions identify the sample.",
            )
        )
    triangles = np.triu_indices(len(high), 1)
    if np.any(high[triangles] == 0) or np.any(low[triangles] == 0):
        diagnostics.append(
            Diagnostic(
                "distance_ties",
                "Coincident observations create distance ties; stable input-order tie-breaking can affect neighborhood ranks.",
                "warning",
            )
        )
    if not np.isfinite(metrics["distance_pearson"]):
        diagnostics.append(
            Diagnostic(
                "constant_distances",
                "At least one distance vector is constant; distance correlations are undefined.",
                "warning",
            )
        )
    return {
        "metrics": metrics,
        "sample_positions": positions.tolist(),
        "n_neighbors": int(n_neighbors),
        "high_metric": metric,
        "low_metric": "euclidean",
        "seed": seed,
        "diagnostics": diagnostics,
    }


def pca_diagnostics(embeddings, *, thresholds=(0.5, 0.8, 0.9, 0.95), dimensions=2):
    X = _matrix(embeddings)
    if np.sum(np.var(X, axis=0)) <= 0:
        raise ValueError(
            "PCA variance diagnostics are undefined when all embedding vectors are identical."
        )
    if dimensions not in {2, 3} or dimensions > min(X.shape):
        raise ValueError("PCA requires two or three available dimensions.")
    if not thresholds or any(not 0 < threshold <= 1 for threshold in thresholds):
        raise ValueError("PCA variance thresholds must be in (0, 1].")
    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_
    cumulative = np.minimum(1.0, np.cumsum(explained))
    table = pd.DataFrame(
        {
            "component": np.arange(1, len(explained) + 1),
            "explained_variance": explained,
            "cumulative_variance": cumulative,
            "eigenvalue": pca.explained_variance_,
        }
    )
    required = pd.DataFrame(
        [
            {
                "threshold": threshold,
                "components": min(
                    len(explained), int(np.searchsorted(cumulative + 1e-12, threshold)) + 1
                ),
            }
            for threshold in thresholds
        ]
    )
    diagnostics = [
        Diagnostic(
            "embedding_axes",
            "PCA is centered and unscaled across embedding dimensions. Component coefficients refer to embedding coordinates and are not word or construct loadings.",
        )
    ]
    retained = float(cumulative[dimensions - 1])
    if retained < 0.5:
        diagnostics.append(
            Diagnostic(
                "low_projection_variance",
                f"This {dimensions}D view retains {retained:.1%} of embedding variance. Visible separation may omit substantial structure.",
                "warning",
            )
        )
    return {
        "coordinates": scores[:, :dimensions],
        "variance": table,
        "thresholds": required,
        "components": pca.components_,
        "mean": pca.mean_,
        "retained_variance": retained,
        "diagnostics": diagnostics,
    }


def fit_projection(
    embeddings,
    *,
    method="pca",
    dimensions=2,
    seed=42,
    parameters=None,
    n_neighbors=5,
    diagnostic_metric="cosine",
    max_samples=500,
    thresholds=(0.5, 0.8, 0.9, 0.95),
) -> AnalysisResult:
    X = _matrix(embeddings)
    parameters = dict(parameters or {})
    if dimensions not in {2, 3}:
        raise ValueError("Projection dimensions must be two or three.")
    tables, diagnostics = {}, []
    started = perf_counter()
    if method == "pca":
        if parameters:
            raise ValueError("PCA uses a full deterministic SVD and accepts no reducer parameters.")
        details = pca_diagnostics(X, thresholds=thresholds, dimensions=dimensions)
        Z = details["coordinates"]
        tables = {
            "explained_variance": details["variance"],
            "variance_thresholds": details["thresholds"],
        }
        diagnostics += details["diagnostics"]
    elif method == "umap":
        import umap

        if set(parameters) - {"n_neighbors", "min_dist", "metric"}:
            raise ValueError("UMAP parameters may contain n_neighbors, min_dist and metric.")
        parameters = {
            "n_neighbors": min(15, len(X) - 1),
            "min_dist": 0.1,
            "metric": "cosine",
            **parameters,
        }
        if not 2 <= parameters["n_neighbors"] < len(X) or not 0 <= parameters["min_dist"] <= 1:
            raise ValueError(
                "UMAP neighbors must be between 2 and n-1, and min_dist between 0 and 1."
            )
        Z = umap.UMAP(
            n_components=dimensions, random_state=seed, init="random", n_jobs=1, **parameters
        ).fit_transform(X)
    elif method == "tsne":
        if set(parameters) - {"perplexity", "learning_rate", "metric", "max_iter"}:
            raise ValueError(
                "t-SNE parameters may contain perplexity, learning_rate, metric and max_iter."
            )
        parameters = {
            "perplexity": min(30.0, max(1.0, (len(X) - 1) / 3)),
            "learning_rate": "auto",
            "metric": "cosine",
            "max_iter": 1000,
            **parameters,
        }
        if not 0 < parameters["perplexity"] < len(X) or parameters["max_iter"] < 250:
            raise ValueError(
                "t-SNE perplexity must be positive and below n; iterations must be at least 250."
            )
        Z = TSNE(
            n_components=dimensions,
            random_state=seed,
            init="pca" if X.shape[1] >= dimensions else "random",
            **parameters,
        ).fit_transform(X)
    else:
        raise ValueError("Projection method must be pca, umap or tsne.")
    geometry = projection_diagnostics(
        X, Z, n_neighbors=n_neighbors, metric=diagnostic_metric, max_samples=max_samples, seed=seed
    )
    diagnostics += geometry.pop("diagnostics")
    return AnalysisResult(
        "projection",
        settings={
            "method": method,
            "dimensions": dimensions,
            "seed": seed,
            "parameters": parameters,
            "n_neighbors": n_neighbors,
            "diagnostic_metric": diagnostic_metric,
            "max_samples": max_samples,
            "variance_thresholds": list(thresholds),
        },
        results={"coordinates": np.asarray(Z), "metrics": geometry["metrics"]},
        diagnostics=diagnostics,
        tables=tables,
        provenance={**geometry, "elapsed_seconds": perf_counter() - started},
    )


def projection_robustness(
    embeddings,
    *,
    method="umap",
    seeds=(11, 42, 73),
    parameter_sets=None,
    max_samples=500,
    n_neighbors=5,
    metric="cosine",
) -> AnalysisResult:
    X = _matrix(embeddings)
    if not seeds or len(seeds) > 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Use one to three distinct robustness seeds.")
    positions = _sample_positions(len(X), max_samples, 42)
    X = X[positions]
    if parameter_sets is None:
        if method == "umap":
            choices = sorted(set(min(k, len(X) - 1) for k in (5, 15, 30)))
            parameter_sets = [
                {"n_neighbors": k, "min_dist": 0.1, "metric": metric} for k in choices
            ]
        elif method == "tsne":
            choices = sorted(set(min(p, (len(X) - 1) / 2) for p in (5.0, 15.0, 30.0)))
            parameter_sets = [{"perplexity": p, "metric": metric} for p in choices]
        elif method == "pca":
            parameter_sets = [{}]
        else:
            raise ValueError("Projection method must be pca, umap or tsne.")
    if not parameter_sets or len(parameter_sets) > 3:
        raise ValueError("Use one to three robustness parameter settings (at most nine runs).")
    rows, runs, diagnostics = [], {}, []
    for number, (seed, parameters) in enumerate(product(seeds, parameter_sets), 1):
        key = f"run_{number}"
        try:
            result = fit_projection(
                X,
                method=method,
                seed=seed,
                parameters=parameters,
                n_neighbors=n_neighbors,
                diagnostic_metric=metric,
                max_samples=max_samples,
            )
            runs[key] = result.results["coordinates"]
            rows.append(
                {
                    "run": key,
                    "seed": seed,
                    "parameters": str(parameters),
                    "status": "complete",
                    **result.results["metrics"],
                }
            )
        except (ValueError, RuntimeError) as exc:
            rows.append(
                {"run": key, "seed": seed, "parameters": str(parameters), "status": str(exc)}
            )
            diagnostics.append(Diagnostic("projection_run_failed", f"{key}: {exc}", "warning"))
    if not runs:
        raise ValueError("All robustness runs failed; inspect reducer parameters and sample size.")
    comparisons = []
    for a, b in combinations(runs, 2):
        geometry = _geometry_from_distances(
            _distances(runs[a], "euclidean"), _distances(runs[b], "euclidean"), n_neighbors
        )
        try:
            _, _, disparity = procrustes(runs[a], runs[b])
        except ValueError:
            disparity = np.nan
        comparisons.append(
            {
                "run_a": a,
                "run_b": b,
                "neighbor_overlap": geometry["neighbor_overlap"],
                "distance_spearman": geometry["distance_spearman"],
                "procrustes_disparity": disparity,
            }
        )
    diagnostics.append(
        Diagnostic(
            "robustness_scope",
            "Every reducer is refitted on the same bounded sample. These runs describe seed/parameter sensitivity on that sample, not uncertainty about a population or full-data fit.",
        )
    )
    return AnalysisResult(
        "projection_robustness",
        settings={
            "method": method,
            "seeds": list(seeds),
            "parameter_sets": parameter_sets,
            "n_neighbors": n_neighbors,
            "metric": metric,
            "max_samples": max_samples,
        },
        results={"projections": runs},
        tables={"runs": pd.DataFrame(rows), "stability": pd.DataFrame(comparisons)},
        diagnostics=diagnostics,
        provenance={
            "sample_positions": positions.tolist(),
            "sample_seed": 42,
            "original_rows": len(embeddings),
        },
    )


def _representation_rows(result):
    X = _matrix(result.results["embeddings"])
    metadata = result.results["metadata"]
    if not isinstance(metadata, pd.DataFrame) or not {"source_column", "index"} <= set(metadata):
        raise ValueError("Representations need metadata columns source_column and index.")
    if len(metadata) != len(X) or metadata[["source_column", "index"]].isna().any().any():
        raise ValueError(
            "Representation metadata must align with every embedding and have no missing identities."
        )
    keys = pd.MultiIndex.from_frame(metadata[["source_column", "index"]])
    if not keys.is_unique:
        raise ValueError("Representation source/row identities must be unique.")
    texts = result.results.get("texts")
    if texts is not None and len(texts) != len(X):
        raise ValueError("Representation texts must align with embedding rows.")
    return X, metadata, keys


def compare_representations(
    representations: dict[str, AnalysisResult],
    *,
    n_neighbors=5,
    max_samples=500,
    seed=42,
    labels: dict[str, pd.Series] | None = None,
) -> AnalysisResult:
    """Compare every pair on one explicitly aligned intersection and fixed sample.

    Optional cluster-label Series must use a (source_column, index) MultiIndex.
    ARI excludes missing/noise (-1) labels and reports the included row count.
    """
    if not 2 <= len(representations) <= 8:
        raise ValueError("Compare between two and eight named representations.")
    validated = {name: _representation_rows(result) for name, result in representations.items()}
    names = list(representations)
    common = validated[names[0]][2]
    for name in names[1:]:
        common = common.intersection(validated[name][2], sort=False)
    if len(common) < 3:
        raise ValueError(
            "At least three source/row identities must be shared by every representation."
        )
    positions = _sample_positions(len(common), max_samples, seed)
    sample = common[positions]
    matrices, projections, coverage, diagnostics = {}, {}, [], []
    reference_texts = None
    for name, (X, metadata, keys) in validated.items():
        selected = keys.get_indexer(sample)
        matrices[name] = X[selected]
        texts = representations[name].results.get("texts")
        if texts is not None:
            aligned_texts = [texts[i] for i in keys.get_indexer(common)]
            if reference_texts is not None and aligned_texts != reference_texts:
                raise ValueError(
                    "Shared observation identities contain different text; compare representations of the same documents."
                )
            reference_texts = aligned_texts
        if matrices[name].shape[1] >= 2 and np.var(matrices[name], axis=0).sum() > 0:
            projections[name] = PCA(n_components=2, svd_solver="full").fit_transform(matrices[name])
        provenance = representations[name].provenance
        coverage.append(
            {
                "representation": name,
                "documents": len(X),
                "shared_documents": len(common),
                "excluded_from_intersection": len(X) - len(common),
                "sampled_documents": len(sample),
                "dimensions": X.shape[1],
                "elapsed_seconds": provenance.get("elapsed_seconds", np.nan),
                "truncation_fraction": provenance.get("truncation_fraction", np.nan),
                "strategy": representations[name].settings.get("strategy", "unknown"),
            }
        )
    triangles = np.triu_indices(len(sample), 1)
    rows, aligned_projections = [], {}
    for a, b in combinations(names, 2):
        ac, bc = _distances(matrices[a], "cosine"), _distances(matrices[b], "cosine")
        ae, be = _distances(matrices[a], "euclidean"), _distances(matrices[b], "euclidean")
        cosine = _association(1 - ac[triangles], 1 - bc[triangles])
        euclidean = _association(ae[triangles], be[triangles])
        geometry = _geometry_from_distances(ac, bc, n_neighbors)
        row = {
            "representation_a": a,
            "representation_b": b,
            "similarity_pearson": cosine["pearson"],
            "similarity_spearman_rsa": cosine["spearman"],
            "distance_pearson": euclidean["pearson"],
            "distance_spearman_rsa": euclidean["spearman"],
            "neighbor_overlap": geometry["neighbor_overlap"],
            "procrustes_disparity": np.nan,
            "cluster_ari": np.nan,
            "cluster_rows": 0,
        }
        if a in projections and b in projections:
            az, bz, disparity = procrustes(projections[a], projections[b])
            row["procrustes_disparity"] = float(disparity)
            aligned_projections[f"{a} / {b}"] = {"a": az, "b": bz, "name_a": a, "name_b": b}
        if labels and a in labels and b in labels:
            if not labels[a].index.is_unique or not labels[b].index.is_unique:
                raise ValueError("Cluster-label identities must be unique.")
            al, bl = labels[a].reindex(sample), labels[b].reindex(sample)
            usable = al.notna() & bl.notna() & al.ne(-1) & bl.ne(-1)
            row["cluster_rows"] = int(usable.sum())
            if usable.sum() >= 2:
                row["cluster_ari"] = float(adjusted_rand_score(al[usable], bl[usable]))
        rows.append(row)
    diagnostics += [
        Diagnostic(
            "representation_comparison",
            "Representation similarity is descriptive. Shared pairwise distances are dependent; no independent-pair p-values are reported. PCA/Procrustes alignment compares only the retained two-dimensional views.",
        ),
        Diagnostic(
            "coverage_alignment",
            f"All comparisons share {len(common)} exact (text variable, row ID) identities, with {len(sample)} sampled using seed {seed}. Coverage differences are reported separately.",
        ),
    ]
    if any(
        not np.isfinite(row["similarity_pearson"]) or not np.isfinite(row["distance_pearson"])
        for row in rows
    ):
        diagnostics.append(
            Diagnostic(
                "undefined_comparison",
                "Constant pairwise relations make some comparison coefficients undefined.",
                "warning",
            )
        )
    return AnalysisResult(
        "representation_comparison",
        inputs=tuple(
            dict.fromkeys(c for result in representations.values() for c in result.inputs)
        ),
        settings={
            "representation_names": names,
            "n_neighbors": n_neighbors,
            "max_samples": max_samples,
            "seed": seed,
        },
        results={"aligned_projections": aligned_projections},
        tables={"comparisons": pd.DataFrame(rows), "coverage": pd.DataFrame(coverage)},
        diagnostics=diagnostics,
        provenance={
            "external_labels": bool(labels),
            "sample_positions_in_intersection": positions.tolist(),
            "sample_identities": sample.to_frame(index=False).to_dict("records"),
            "common_rows": len(common),
            "representation_input_hashes": {
                name: result.provenance.get("input_hash", "unknown")
                for name, result in representations.items()
            },
        },
    )
