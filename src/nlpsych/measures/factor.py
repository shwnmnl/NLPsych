"""Exploratory common-factor analysis with explicit estimator diagnostics."""

from __future__ import annotations

import warnings
from copy import copy
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, multivariate_normal, norm
from statsmodels.multivariate.factor import Factor
from statsmodels.stats.correlation_tools import corr_nearest

from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash, software_versions

from .scoring import numeric_items

if TYPE_CHECKING:
    from nlpsych.project import ProjectState


def complete_items(frame, items, *, minimum_items=3):
    data = numeric_items(frame, tuple(items))
    complete = data.dropna()
    if len(items) < minimum_items:
        raise ValueError(f"Select at least {minimum_items} items.")
    if len(complete) < 3:
        raise ValueError("At least three complete observations are required.")
    constant = complete.columns[complete.nunique() < 2].tolist()
    if constant:
        raise ValueError(f"Items are constant among complete observations: {constant}")
    return data, complete


def infer_item_types(data: pd.DataFrame, *, maximum_ordinal_levels: int = 7) -> dict[str, str]:
    """Classify numeric items for an automatic heterogeneous correlation matrix."""
    if maximum_ordinal_levels < 2:
        raise ValueError("maximum_ordinal_levels must be at least two.")
    inferred = {}
    for column in data:
        observed = data[column].dropna()
        levels = observed.nunique()
        inferred[column] = "ordinal" if 2 <= levels <= maximum_ordinal_levels else "continuous"
    return inferred


def _ordinal_thresholds(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    levels, counts = np.unique(values.to_numpy(float), return_counts=True)
    if len(levels) < 2:
        raise ValueError(f"Ordinal item {values.name!r} must contain at least two observed levels.")
    cumulative = np.cumsum(counts)[:-1] / counts.sum()
    thresholds = np.r_[-np.inf, norm.ppf(np.clip(cumulative, 1e-8, 1 - 1e-8)), np.inf]
    return levels, thresholds


def _bivariate_cdf(x: float, y: float, rho: float) -> float:
    if np.isneginf(x) or np.isneginf(y):
        return 0.0
    if np.isposinf(x) and np.isposinf(y):
        return 1.0
    if np.isposinf(x):
        return float(norm.cdf(y))
    if np.isposinf(y):
        return float(norm.cdf(x))
    return float(multivariate_normal.cdf([x, y], mean=[0, 0], cov=[[1, rho], [rho, 1]]))


def _polychoric(x: pd.Series, y: pd.Series) -> tuple[float, list[float], list[float]]:
    x_levels, x_thresholds = _ordinal_thresholds(x)
    y_levels, y_thresholds = _ordinal_thresholds(y)
    x_codes = pd.Categorical(x, categories=x_levels, ordered=True).codes
    y_codes = pd.Categorical(y, categories=y_levels, ordered=True).codes
    counts = np.zeros((len(x_levels), len(y_levels)), dtype=int)
    np.add.at(counts, (x_codes, y_codes), 1)

    def objective(rho):
        likelihood = 0.0
        for i, j in zip(*np.nonzero(counts)):
            probability = (
                _bivariate_cdf(x_thresholds[i + 1], y_thresholds[j + 1], rho)
                - _bivariate_cdf(x_thresholds[i], y_thresholds[j + 1], rho)
                - _bivariate_cdf(x_thresholds[i + 1], y_thresholds[j], rho)
                + _bivariate_cdf(x_thresholds[i], y_thresholds[j], rho)
            )
            likelihood += counts[i, j] * np.log(max(probability, 1e-12))
        return -likelihood

    estimate = minimize_scalar(
        objective, bounds=(-0.995, 0.995), method="bounded", options={"xatol": 1e-6, "maxiter": 250}
    )
    if not estimate.success or not np.isfinite(estimate.fun):
        raise ValueError(f"Polychoric estimation failed for {x.name!r} and {y.name!r}.")
    return float(estimate.x), x_thresholds[1:-1].tolist(), y_thresholds[1:-1].tolist()


def _polyserial(continuous: pd.Series, ordinal: pd.Series) -> tuple[float, list[float]]:
    levels, thresholds = _ordinal_thresholds(ordinal)
    codes = pd.Categorical(ordinal, categories=levels, ordered=True).codes
    standardized = ((continuous - continuous.mean()) / continuous.std(ddof=1)).to_numpy(float)

    def objective(rho):
        scale = np.sqrt(max(1 - rho**2, 1e-10))
        upper = norm.cdf((thresholds[codes + 1] - rho * standardized) / scale)
        lower = norm.cdf((thresholds[codes] - rho * standardized) / scale)
        return float(-np.log(np.maximum(upper - lower, 1e-12)).sum())

    estimate = minimize_scalar(
        objective, bounds=(-0.995, 0.995), method="bounded", options={"xatol": 1e-6, "maxiter": 250}
    )
    if not estimate.success or not np.isfinite(estimate.fun):
        raise ValueError(
            f"Polyserial estimation failed for {continuous.name!r} and {ordinal.name!r}."
        )
    return float(estimate.x), thresholds[1:-1].tolist()


def _normal_scores(data: pd.DataFrame, item_types: dict[str, str]) -> pd.DataFrame:
    transformed = pd.DataFrame(index=data.index)
    for column in data:
        values = data[column]
        if item_types[column] == "continuous":
            transformed[column] = (values - values.mean()) / values.std(ddof=1)
            continue
        levels, thresholds = _ordinal_thresholds(values)
        expected = {}
        for index, level in enumerate(levels):
            lower, upper = thresholds[index], thresholds[index + 1]
            probability = norm.cdf(upper) - norm.cdf(lower)
            expected[level] = (norm.pdf(lower) - norm.pdf(upper)) / probability
        transformed[column] = values.map(expected).astype(float)
    return transformed


def _ordinal_frequency_diagnostics(
    complete: pd.DataFrame, item_types: dict[str, str]
) -> list[Diagnostic]:
    sparse = []
    for column, item_type in item_types.items():
        if item_type == "ordinal":
            smallest = int(complete[column].value_counts().min())
            if smallest < 5:
                sparse.append(f"{column} (smallest category n={smallest})")
    if not sparse:
        return []
    return [
        Diagnostic(
            "sparse_ordinal_categories",
            "Sparse ordinal categories can make threshold correlations unstable: "
            + ", ".join(sparse)
            + ". Consider whether adjacent categories can be combined on substantive grounds.",
            "warning",
        )
    ]


def heterogeneous_correlation(
    data: pd.DataFrame, *, item_types: dict[str, str] | None = None, maximum_ordinal_levels: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Two-step Pearson/polyserial/polychoric correlation matrix.

    The complete input cohort is assumed. A non-positive-definite pairwise matrix
    is adjusted to the nearest correlation matrix and both versions are returned.
    """
    item_types = dict(
        item_types or infer_item_types(data, maximum_ordinal_levels=maximum_ordinal_levels)
    )
    if set(item_types) != set(data) or set(item_types.values()) - {"continuous", "ordinal"}:
        raise ValueError("Item types must identify every selected item as continuous or ordinal.")
    columns = list(data)
    raw = np.eye(len(columns))
    pair_types = pd.DataFrame("", index=columns, columns=columns)
    thresholds: dict[str, list[float]] = {}
    for i, left in enumerate(columns):
        pair_types.loc[left, left] = item_types[left].title()
        for j in range(i):
            right = columns[j]
            left_type, right_type = item_types[left], item_types[right]
            if left_type == right_type == "continuous":
                value, pair_type = float(data[left].corr(data[right])), "Pearson"
            elif left_type == right_type == "ordinal":
                value, left_thresholds, right_thresholds = _polychoric(data[left], data[right])
                thresholds.setdefault(left, left_thresholds)
                thresholds.setdefault(right, right_thresholds)
                pair_type = "Polychoric"
            else:
                continuous, ordinal = (
                    (data[left], data[right])
                    if left_type == "continuous"
                    else (data[right], data[left])
                )
                value, ordinal_thresholds = _polyserial(continuous, ordinal)
                thresholds.setdefault(ordinal.name, ordinal_thresholds)
                pair_type = "Polyserial"
            raw[i, j] = raw[j, i] = value
            pair_types.iloc[i, j] = pair_types.iloc[j, i] = pair_type
    minimum_eigenvalue = float(np.linalg.eigvalsh(raw).min())
    adjusted = minimum_eigenvalue <= 1e-8
    correlation = corr_nearest(raw, threshold=1e-8) if adjusted else raw.copy()
    np.fill_diagonal(correlation, 1.0)
    metadata = {
        "item_types": item_types,
        "thresholds": thresholds,
        "adjusted": adjusted,
        "raw_minimum_eigenvalue": minimum_eigenvalue,
        "adjustment_frobenius": float(np.linalg.norm(correlation - raw)),
        "raw_correlation": pd.DataFrame(raw, index=columns, columns=columns),
    }
    return pd.DataFrame(correlation, index=columns, columns=columns), pair_types, metadata


def _correlation(data, method, item_types=None):
    if method not in {"auto", "pearson", "spearman", "heterogeneous"}:
        raise ValueError("Correlation must be automatic, Pearson, Spearman, or heterogeneous.")
    inferred = dict(item_types or infer_item_types(data))
    resolved = (
        "heterogeneous"
        if method == "auto" and "ordinal" in inferred.values()
        else "pearson"
        if method == "auto"
        else method
    )
    if resolved == "heterogeneous":
        correlation, pair_types, metadata = heterogeneous_correlation(data, item_types=inferred)
        transformed = _normal_scores(data, inferred)
        metadata.update(method="heterogeneous", pair_types=pair_types)
        return transformed, correlation.to_numpy(), metadata
    transformed = data.rank(method="average") if resolved == "spearman" else data
    pair_name = "Spearman" if resolved == "spearman" else "Pearson"
    pair_types = pd.DataFrame(pair_name, index=data.columns, columns=data.columns)
    return (
        transformed,
        transformed.corr().to_numpy(),
        {
            "method": resolved,
            "item_types": inferred,
            "pair_types": pair_types,
            "thresholds": {},
            "adjusted": False,
            "raw_minimum_eigenvalue": float(np.linalg.eigvalsh(transformed.corr()).min()),
            "adjustment_frobenius": 0.0,
            "raw_correlation": transformed.corr(),
        },
    )


def _positive_definite(corr):
    if not np.isfinite(corr).all() or np.linalg.eigvalsh(corr).min() <= 1e-8:
        raise ValueError(
            "The item correlation matrix is singular or nearly singular. Remove redundant items, "
            "inspect constant items and sample size; the matrix is not silently smoothed."
        )


def minimum_average_partial(correlation: np.ndarray) -> pd.DataFrame:
    """Original squared-partial-correlation MAP for component retention (includes zero)."""
    corr = np.asarray(correlation, dtype=float)
    _positive_definite(corr)
    values, vectors = np.linalg.eigh(corr)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    p = len(corr)
    residual, rows = corr.copy(), []
    for removed in range(p):
        if removed:
            residual -= values[removed - 1] * np.outer(
                vectors[:, removed - 1], vectors[:, removed - 1]
            )
        diagonal = np.diag(residual)
        if np.any(diagonal <= 1e-12):
            break
        partial = residual / np.sqrt(np.outer(diagonal, diagonal))
        np.fill_diagonal(partial, 0)
        rows.append(
            {
                "components_removed": removed,
                "mean_squared_partial": np.sum(partial**2) / (p * (p - 1)),
            }
        )
    return pd.DataFrame(rows)


def parallel_analysis(
    frame: pd.DataFrame,
    *,
    correlation="pearson",
    iterations=200,
    percentile=0.95,
    seed=42,
    item_types=None,
) -> pd.DataFrame:
    """Column-permutation parallel analysis of full correlation/PCA eigenvalues.

    The permutation null preserves each empirical item marginal. This is a
    component-retention aid, not a fitted common-factor retention test.
    """
    if not 20 <= iterations <= 2000 or not isinstance(iterations, (int, np.integer)):
        raise ValueError("Parallel analysis iterations must be an integer from 20 to 2000.")
    if not 0.5 <= percentile < 1:
        raise ValueError("Parallel analysis percentile must be at least 0.5 and less than 1.")
    _, complete = complete_items(frame, tuple(frame.columns), minimum_items=2)
    transformed, corr, _ = _correlation(complete, correlation, item_types=item_types)
    matrix = transformed.to_numpy()
    generator = np.random.default_rng(seed)
    null = np.empty((iterations, matrix.shape[1]))
    for i in range(iterations):
        shuffled = np.column_stack(
            [generator.permutation(matrix[:, j]) for j in range(matrix.shape[1])]
        )
        # In heterogeneous mode these are expected latent scores, so the null
        # preserves each fitted ordinal marginal without repeatedly estimating
        # every pair's thresholds.
        null_correlation = np.corrcoef(shuffled, rowvar=False)
        null[i] = np.linalg.eigvalsh(null_correlation)[::-1]
    observed = np.linalg.eigvalsh(corr)[::-1]
    threshold = np.quantile(null, percentile, axis=0)
    # Retain leading consecutive eigenvalues, avoiding scattered late crossings.
    retained = np.cumprod(observed > threshold).astype(bool)
    return pd.DataFrame(
        {
            "component": np.arange(1, matrix.shape[1] + 1),
            "observed_eigenvalue": observed,
            "null_mean": null.mean(axis=0),
            "null_percentile": threshold,
            "retained": retained,
        }
    )


def assess_factor_structure(
    frame: pd.DataFrame,
    items,
    *,
    correlation="pearson",
    item_types=None,
    parallel_iterations=200,
    parallel_percentile=0.95,
    seed=42,
) -> AnalysisResult:
    """Assess factorability and dimensionality before choosing a factor count."""
    items = tuple(items)
    data, complete = complete_items(frame, items)
    n, p = complete.shape
    if n <= p:
        raise ValueError(
            "Dimensionality assessment requires more complete observations than items."
        )
    transformed, corr, correlation_metadata = _correlation(
        complete, correlation, item_types=item_types
    )
    resolved_correlation = correlation_metadata["method"]
    _positive_definite(corr)
    inverse = np.linalg.inv(corr)
    partial = -inverse / np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    np.fill_diagonal(partial, 0)
    correlation_zero = corr.copy()
    np.fill_diagonal(correlation_zero, 0)
    r2, q2 = (correlation_zero**2).sum(axis=0), (partial**2).sum(axis=0)
    denominator = r2 + q2
    item_kmo = np.divide(r2, denominator, out=np.full(p, np.nan), where=denominator > 0)
    overall_kmo = float(r2.sum() / denominator.sum()) if denominator.sum() else np.nan
    bartlett_stat = float(-(n - 1 - (2 * p + 5) / 6) * np.linalg.slogdet(corr)[1])
    bartlett_df = p * (p - 1) // 2
    bartlett_p = (
        float(chi2.sf(bartlett_stat, bartlett_df)) if resolved_correlation == "pearson" else None
    )
    map_table = minimum_average_partial(corr)
    parallel = parallel_analysis(
        complete,
        correlation=correlation,
        item_types=correlation_metadata["item_types"],
        iterations=parallel_iterations,
        percentile=parallel_percentile,
        seed=seed,
    )
    diagnostics = [
        Diagnostic(
            "retention_aids",
            "The scree plot, parallel analysis, and MAP are dimensionality aids. "
            "They can disagree and do not replace substantive interpretation.",
        ),
        Diagnostic(
            "factor_independence",
            "Correlation and retention estimates assume independent observations. "
            "Repeated observations require a separate multilevel measurement analysis.",
        ),
    ]
    if len(complete) < len(data):
        diagnostics.append(
            Diagnostic(
                "factor_listwise",
                f"Listwise deletion retained {n} of {len(data)} rows. "
                "Selective completeness can change the apparent factor structure.",
                "warning",
            )
        )
    if resolved_correlation == "spearman":
        diagnostics.append(
            Diagnostic(
                "factor_ranks",
                "Spearman correlations use midranks. This is not a latent "
                "ordinal or polychoric measurement model.",
            )
        )
    if resolved_correlation == "heterogeneous":
        counts = {
            kind: list(correlation_metadata["item_types"].values()).count(kind)
            for kind in ("ordinal", "continuous")
        }
        diagnostics.append(
            Diagnostic(
                "factor_heterogeneous",
                f"Automatic item typing identified {counts['ordinal']} ordinal and {counts['continuous']} continuous item(s). "
                "The matrix uses polychoric, polyserial, and Pearson correlations under latent-normal assumptions.",
            )
        )
        if correlation_metadata["adjusted"]:
            diagnostics.append(
                Diagnostic(
                    "factor_nearest_correlation",
                    "The pairwise heterogeneous matrix was not positive definite and was adjusted to the nearest "
                    f"correlation matrix (Frobenius change {correlation_metadata['adjustment_frobenius']:.4g}).",
                    "warning",
                )
            )
        diagnostics.extend(
            _ordinal_frequency_diagnostics(complete, correlation_metadata["item_types"])
        )
    tables = {
        "correlations": pd.DataFrame(corr, index=items, columns=items),
        "raw_correlations": correlation_metadata["raw_correlation"],
        "correlation_types": correlation_metadata["pair_types"],
        "item_types": pd.DataFrame({"item_type": pd.Series(correlation_metadata["item_types"])}),
        "scree": pd.DataFrame(
            {
                "component": np.arange(1, p + 1),
                "observed_eigenvalue": np.linalg.eigvalsh(corr)[::-1],
            }
        ),
        "parallel_analysis": parallel,
        "map": map_table,
        "item_kmo": pd.DataFrame({"kmo": item_kmo}, index=items),
        "missingness": data.isna()
        .agg(["sum", "mean"])
        .T.rename(columns={"sum": "missing_n", "mean": "missing_fraction"}),
    }
    results = {
        "n_complete": n,
        "n_excluded": len(data) - n,
        "n_items": p,
        "kmo": overall_kmo,
        "bartlett_chi2": bartlett_stat,
        "bartlett_df": bartlett_df,
        "bartlett_p": bartlett_p,
        "parallel_components": int(parallel["retained"].sum()),
        "map_components": int(
            map_table.loc[map_table.mean_squared_partial.idxmin(), "components_removed"]
        ),
    }
    settings = dict(
        correlation=correlation,
        correlation_used=resolved_correlation,
        item_types=correlation_metadata["item_types"],
        missing="listwise",
        parallel_iterations=parallel_iterations,
        parallel_percentile=parallel_percentile,
        parallel_null="independent_column_permutations",
        seed=seed,
    )
    import plotly.graph_objects as go

    scree_figure = go.Figure()
    scree_figure.add_scatter(
        x=parallel["component"],
        y=parallel["observed_eigenvalue"],
        mode="lines+markers",
        name="Observed",
    )
    scree_figure.add_scatter(
        x=parallel["component"],
        y=parallel["null_percentile"],
        mode="lines+markers",
        name=f"Permutation {parallel_percentile:.0%}",
    )
    scree_figure.add_hline(y=1, line_dash="dot", annotation_text="Eigenvalue 1")
    above = (parallel["observed_eigenvalue"] > parallel["null_percentile"]).to_numpy()
    suggested = int(np.argmin(above)) if not above.all() else len(above)
    if suggested:
        # Parallel analysis keeps the leading components that beat random data.
        scree_figure.add_vline(
            x=float(parallel["component"].iloc[suggested - 1]),
            line_color="#1f7a61",
            line_width=2,
            annotation_text=f"Suggested: {suggested} factor{'s' if suggested > 1 else ''}",
            annotation_position="top right",
        )
    scree_figure.update_layout(
        title={"text": "Scree and parallel-analysis evidence", "x": 0.02},
        template="plotly_white",
        xaxis_title="Component",
        yaxis_title="Eigenvalue",
        margin={"l": 55, "r": 20, "t": 62, "b": 48},
    )
    return AnalysisResult(
        "factor_assessment",
        items,
        settings,
        results,
        diagnostics,
        {"input_hash": dataframe_hash(data), "software_versions": software_versions()},
        tables=tables,
        figures={"scree_parallel": scree_figure},
    )


def exploratory_factor_analysis(
    frame: pd.DataFrame,
    items,
    *,
    n_factors=1,
    correlation="pearson",
    item_types=None,
    extraction="pa",
    rotation="oblimin",
    score_method="regression",
    parallel_iterations=200,
    parallel_percentile=0.95,
    seed=42,
    cross_loading_cutoff=0.3,
    maxiter=500,
    tolerance=1e-7,
) -> AnalysisResult:
    """Fit an explicitly selected EFA solution; return full-row scores and diagnostics.

    Missing rows are deleted listwise for fitting and retain missing factor scores.
    Spearman scoring uses standardized midranks from that same complete cohort.
    """
    items = tuple(items)
    data, complete = complete_items(frame, items)
    n, p = complete.shape
    if n <= p:
        raise ValueError(
            "EFA requires more complete observations than items for an invertible correlation matrix."
        )
    if not isinstance(n_factors, (int, np.integer)) or not 1 <= n_factors < p:
        raise ValueError(
            "The number of factors must be an integer between one and the item count minus one."
        )
    degrees_freedom = ((p - n_factors) ** 2 - (p + n_factors)) // 2
    if degrees_freedom < 0:
        raise ValueError(
            "This factor count has negative model degrees of freedom. Select fewer factors or more items."
        )
    if extraction not in {"pa", "ml"}:
        raise ValueError("Extraction must be principal axis (pa) or maximum likelihood (ml).")
    if rotation not in {"none", "varimax", "quartimax", "oblimin"}:
        raise ValueError(
            "Supported rotations are none, varimax, quartimax, and oblimin (quartimin)."
        )
    if score_method not in {"regression", "bartlett", "none"}:
        raise ValueError("Factor scores must use regression, Bartlett, or none.")
    if not 0 < cross_loading_cutoff <= 1:
        raise ValueError("Cross-loading display cutoff must be greater than zero and at most one.")
    if not isinstance(maxiter, int) or maxiter < 1 or not 0 < tolerance <= 0.01:
        raise ValueError("Use a positive integer iteration limit and tolerance in (0, 0.01].")
    transformed, corr, correlation_metadata = _correlation(
        complete, correlation, item_types=item_types
    )
    resolved_correlation = correlation_metadata["method"]
    if resolved_correlation != "pearson" and extraction == "ml":
        raise ValueError(
            "Gaussian maximum likelihood requires Pearson correlations here. Use principal axis for rank or heterogeneous matrices."
        )
    _positive_definite(corr)
    diagnostics = [
        Diagnostic(
            "efa_exploratory",
            "Factor count, rotation, and item selection are exploratory choices. "
            "Fit and retention diagnostics do not establish a psychological construct.",
        ),
        Diagnostic(
            "efa_independence",
            "Factor estimation and resampling assume independent observations. "
            "Repeated observations require a separate multilevel measurement analysis.",
        ),
    ]
    if len(complete) < len(data):
        diagnostics.append(
            Diagnostic(
                "efa_listwise",
                f"Listwise deletion retained {n} of {len(data)} rows. "
                "Results may be biased when completeness is selective.",
                "warning",
            )
        )
    if resolved_correlation == "spearman":
        diagnostics.append(
            Diagnostic(
                "efa_ranks",
                "Spearman EFA analyzes midrank correlations. Factor scores use "
                "standardized midranks; this is not a latent ordinal/polychoric model.",
            )
        )
    if resolved_correlation == "heterogeneous":
        diagnostics.append(
            Diagnostic(
                "efa_heterogeneous",
                "The factor solution uses a mixed Pearson/polyserial/polychoric matrix. Ordinal variables are represented "
                "by threshold-based latent-normal scores when row-level factor scores are calculated.",
            )
        )
        if correlation_metadata["adjusted"]:
            diagnostics.append(
                Diagnostic(
                    "efa_nearest_correlation",
                    "The raw heterogeneous matrix was not positive definite and was adjusted before extraction. "
                    f"The Frobenius change was {correlation_metadata['adjustment_frobenius']:.4g}.",
                    "warning",
                )
            )
        diagnostics.extend(
            _ordinal_frequency_diagnostics(complete, correlation_metadata["item_types"])
        )
    if extraction == "ml":
        diagnostics.append(
            Diagnostic(
                "efa_gaussian",
                "Maximum likelihood uses a multivariate Gaussian common-factor model.",
            )
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = Factor(
            corr=corr, n_factor=n_factors, method=extraction, nobs=n, endog_names=list(items)
        ).fit(maxiter=maxiter, tol=tolerance, opt={"maxiter": maxiter, "gtol": tolerance})
        if n_factors > 1 and rotation != "none":
            fit.rotate(rotation)
    diagnostics.extend(Diagnostic("efa_estimator", str(w.message), "warning") for w in caught)
    loading = np.asarray(fit.loadings)
    if loading.shape[1] != n_factors:
        raise ValueError(
            "Fewer positive common factors were available than requested. Inspect the correlation matrix and factor count."
        )
    if not np.isfinite(loading).all():
        raise ValueError("Factor estimation produced nonfinite loadings.")
    # Statsmodels rotation convention: Phi = T' T and pattern = A inv(T').
    phi = fit.rotation_matrix.T @ fit.rotation_matrix
    common = loading @ phi @ loading.T
    uniqueness = np.asarray(fit.uniqueness)
    admissible = bool(np.all(uniqueness > 1e-8) and np.all(uniqueness <= 1 + 1e-6))
    if extraction == "ml":
        converged = bool(fit.mle_retvals.success)
    else:
        reduced = corr.copy()
        np.fill_diagonal(reduced, np.diag(common))
        eigenvalues, eigenvectors = np.linalg.eigh(reduced)
        updated = (eigenvectors[:, -n_factors:] ** 2 * np.maximum(eigenvalues[-n_factors:], 0)).sum(
            axis=1
        )
        converged = bool(np.linalg.norm(updated - np.diag(common)) <= tolerance * 2)
    if not converged:
        diagnostics.append(
            Diagnostic(
                "efa_nonconvergence",
                "The solution did not converge at the requested tolerance. "
                "Factor scores are withheld; inspect the configuration.",
                "error",
            )
        )
    if not admissible:
        diagnostics.append(
            Diagnostic(
                "efa_heywood",
                "Nonpositive or out-of-range uniqueness indicates an inadmissible "
                "or boundary solution. Factor scores are withheld.",
                "error",
            )
        )
    fitted = common + np.diag(uniqueness)
    residual = corr - fitted
    off_diagonal = np.triu_indices(p, 1)
    rmsr = float(np.sqrt(np.mean(residual[off_diagonal] ** 2)))
    inverse = np.linalg.inv(corr)
    partial = -inverse / np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    np.fill_diagonal(partial, 0)
    correlation_zero = corr.copy()
    np.fill_diagonal(correlation_zero, 0)
    r2, q2 = (correlation_zero**2).sum(axis=0), (partial**2).sum(axis=0)
    denominator = r2 + q2
    item_kmo = np.divide(r2, denominator, out=np.full(p, np.nan), where=denominator > 0)
    overall_kmo = float(r2.sum() / denominator.sum()) if denominator.sum() else np.nan
    bartlett_stat = float(-(n - 1 - (2 * p + 5) / 6) * np.linalg.slogdet(corr)[1])
    bartlett_df = p * (p - 1) // 2
    # Classical Bartlett reference distribution is not valid for rank correlations.
    bartlett_p = (
        float(chi2.sf(bartlett_stat, bartlett_df)) if resolved_correlation == "pearson" else None
    )
    diagnostics.append(
        Diagnostic(
            "bartlett_assumptions",
            "Bartlett's sphericity test uses a Gaussian independent-row "
            "approximation; its p-value is omitted for rank and heterogeneous correlations.",
        )
    )
    names = [f"factor_{i + 1}" for i in range(n_factors)]

    def table(matrix):
        return pd.DataFrame(matrix, index=items, columns=items)

    tables = {
        "loadings": pd.DataFrame(loading, index=items, columns=names),
        "structure_loadings": pd.DataFrame(loading @ phi, index=items, columns=names),
        "factor_correlations": pd.DataFrame(phi, index=names, columns=names),
        "item_diagnostics": pd.DataFrame(
            {
                "communality": np.diag(common),
                "uniqueness": uniqueness,
                "kmo": item_kmo,
                "cross_loadings": (abs(loading) >= cross_loading_cutoff).sum(axis=1),
            },
            index=items,
        ),
        "correlations": table(corr),
        "raw_correlations": correlation_metadata["raw_correlation"],
        "correlation_types": correlation_metadata["pair_types"],
        "item_types": pd.DataFrame({"item_type": pd.Series(correlation_metadata["item_types"])}),
        "fitted_correlations": table(fitted),
        "residual_correlations": table(residual),
        "scree": pd.DataFrame(
            {"component": np.arange(1, p + 1), "eigenvalue": np.linalg.eigvalsh(corr)[::-1]}
        ),
        "map": minimum_average_partial(corr),
        "missingness": data.isna()
        .agg(["sum", "mean"])
        .T.rename(columns={"sum": "missing_n", "mean": "missing_fraction"}),
    }
    recommended = None
    if parallel_iterations:
        tables["parallel_analysis"] = parallel_analysis(
            complete,
            correlation=correlation,
            item_types=correlation_metadata["item_types"],
            iterations=parallel_iterations,
            percentile=parallel_percentile,
            seed=seed,
        )
        recommended = int(tables["parallel_analysis"]["retained"].sum())
        diagnostics.append(
            Diagnostic(
                "parallel_components",
                "Parallel analysis and MAP describe component retention, "
                "using full correlation eigenvalues. They inform, but do not automatically select, the common-factor count.",
            )
        )
    if score_method != "none" and admissible and converged:
        coefficients = fit.factor_score_params(method=score_method)
        z = (transformed - transformed.mean()) / transformed.std(ddof=1)
        score_frame = pd.DataFrame(np.nan, index=data.index, columns=names)
        # Position assignment also preserves nonunique source indices.
        score_frame.iloc[np.flatnonzero(data.notna().all(axis=1)), :] = z.to_numpy() @ coefficients
        tables["factor_scores"] = score_frame
        tables["score_coefficients"] = pd.DataFrame(coefficients, index=items, columns=names)
        tables["score_standardization"] = pd.DataFrame(
            {"mean": transformed.mean(), "std_ddof1": transformed.std(ddof=1)}
        )
        diagnostics.append(
            Diagnostic(
                "factor_score_prediction",
                "These factor scores are fitted on the full analysis sample. "
                "Predictive validation must refit factor estimation inside each training fold.",
                "warning",
            )
        )
    settings = dict(
        n_factors=n_factors,
        correlation=correlation,
        correlation_used=resolved_correlation,
        item_types=correlation_metadata["item_types"],
        extraction=extraction,
        rotation=rotation,
        score_method=score_method,
        missing="listwise",
        parallel_iterations=parallel_iterations,
        parallel_percentile=parallel_percentile,
        parallel_null="independent_column_permutations",
        parallel_eigenvalues="full_correlation_components",
        seed=seed,
        cross_loading_cutoff=cross_loading_cutoff,
        maxiter=maxiter,
        tolerance=tolerance,
    )
    import plotly.graph_objects as go

    # Items sorted by the factor they load on most, then by loading size, values in the cells.
    matrix = np.asarray(loading, dtype=float)
    main = np.abs(matrix).argmax(axis=1)
    order = sorted(range(len(items)), key=lambda i: (main[i], -abs(matrix[i, main[i]])))
    loading_figure = go.Figure(
        go.Heatmap(
            z=matrix[order],
            x=names,
            y=[list(items)[i] for i in order],
            zmid=0,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(matrix[order], 2),
            texttemplate="%{text:.2f}",
            colorbar={"title": "Loading"},
        )
    )
    loading_figure.update_yaxes(autorange="reversed")
    loading_figure.update_layout(
        title={"text": "Exploratory factor pattern loadings", "x": 0.02},
        template="plotly_white",
        xaxis_title="Factor",
        yaxis_title="Item",
        margin={"l": 100, "r": 30, "t": 62, "b": 48},
    )
    residual_values = np.asarray(residual, dtype=float)
    residual_figure = go.Figure(
        go.Heatmap(
            z=residual_values,
            x=list(items),
            y=list(items),
            zmid=0,
            colorscale="RdBu",
            reversescale=True,
            text=np.round(residual_values, 2),
            texttemplate="%{text:.2f}",
            colorbar={"title": "Residual"},
        )
    )
    # Outline residual correlations above |.10|: local misfit the factors leave unexplained.
    for row, column in zip(*np.nonzero(np.abs(residual_values) > 0.10)):
        if row != column:
            residual_figure.add_shape(
                type="rect",
                x0=column - 0.5,
                x1=column + 0.5,
                y0=row - 0.5,
                y1=row + 0.5,
                line={"color": "#1c1f33", "width": 2},
            )
    residual_figure.update_layout(
        title={"text": "Residual correlation matrix", "x": 0.02},
        template="plotly_white",
        margin={"l": 100, "r": 30, "t": 62, "b": 75},
    )
    return AnalysisResult(
        "efa",
        items,
        settings,
        {
            "n_complete": n,
            "n_excluded": len(data) - n,
            "n_factors": n_factors,
            "model_df": degrees_freedom,
            "kmo": overall_kmo,
            "bartlett_chi2": bartlett_stat,
            "bartlett_df": bartlett_df,
            "bartlett_p": bartlett_p,
            "rmsr_off_diagonal": rmsr,
            "max_absolute_residual": float(abs(residual[off_diagonal]).max()),
            "parallel_components": recommended,
            "map_components": int(
                tables["map"].loc[tables["map"].mean_squared_partial.idxmin(), "components_removed"]
            ),
            "converged": converged,
            "admissible": admissible,
        },
        diagnostics,
        {
            "input_hash": dataframe_hash(data),
            "software_versions": software_versions(),
            "implementation": "statsmodels.multivariate.factor.Factor",
            "correlation_implementation": "NLPsych two-step latent-threshold estimator"
            if resolved_correlation == "heterogeneous"
            else resolved_correlation,
            "score_basis": "midranks"
            if resolved_correlation == "spearman"
            else "threshold_expected_latent_scores"
            if resolved_correlation == "heterogeneous"
            else "raw_items",
        },
        tables=tables,
        figures={"loadings": loading_figure, "residual_correlations": residual_figure},
    )


def apply_factor_scores(
    project: "ProjectState", result: AnalysisResult, *, prefix: str = "efa", replace: bool = False
) -> tuple[str, ...]:
    """Atomically register a fitted EFA result's row scores as project variables."""
    if result.analysis_type != "efa" or "factor_scores" not in result.tables:
        raise ValueError("This factor result does not contain reusable factor scores.")
    prefix = prefix.strip().strip("_")
    if not prefix:
        raise ValueError("Give the factor-score variables a nonempty prefix.")
    scores = result.tables["factor_scores"]
    outputs = {f"{prefix}_{column}": column for column in scores}
    staged = copy(project)
    staged.derived_variables = dict(project.derived_variables)
    staged.roles = dict(project.roles)
    staged.analyses = {key: copy(saved) for key, saved in project.analyses.items()}
    if replace:
        for name, variable in list(staged.derived_variables.items()):
            if variable.kind == "factor_score" and (
                variable.definition.get("factor_score_set") == prefix
                or (
                    not variable.definition.get("factor_score_set")
                    and name.startswith(prefix + "_")
                )
            ):
                staged.remove_derived(name)
    for name, column in outputs.items():
        if name in staged.frame:
            raise ValueError(
                f"Output {name!r} already belongs to another variable. Choose another prefix."
            )
        staged.add_derived(
            name,
            scores[column],
            inputs=result.inputs,
            definition={
                "analysis_type": "efa",
                "factor_score_set": prefix,
                "settings": result.settings,
                "factor": column,
                "input_hash": result.provenance.get("input_hash"),
            },
            kind="factor_score",
        )
    for attribute in ("derived_variables", "roles", "analyses", "revision"):
        setattr(project, attribute, getattr(staged, attribute))
    return tuple(outputs)
