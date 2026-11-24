"""Deterministic exploratory summaries independent of plotting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Describe finite numeric values; retain missing/nonfinite counts explicitly."""
    numeric = frame.select_dtypes(include="number")
    clean = numeric.replace([np.inf, -np.inf], np.nan)
    if clean.shape[1] == 0:
        return pd.DataFrame()
    result = clean.describe().T.rename(columns={"count": "n", "50%": "median"})
    result["missing_or_nonfinite"] = clean.isna().sum()
    result["missing_percent"] = clean.isna().mean() * 100
    return result


def correlation_summary(frame: pd.DataFrame, columns: list[str], method: str = "pearson"):
    """Return pairwise-complete correlations and the sample size of each pair."""
    if method not in {"pearson", "spearman"}:
        raise ValueError("Correlation method must be pearson or spearman.")
    clean = frame[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    observed = clean.notna().astype(int)
    return clean.corr(method=method, min_periods=3), observed.T.dot(observed)


def scatter_summary(
    frame: pd.DataFrame, x: str, y: str, *, method: str = "pearson", confidence: float = 0.95
):
    """Complete-case association and an OLS mean-response confidence band.

    Intervals use the classical independent, homoskedastic Gaussian error model.
    They are confidence intervals for the fitted mean, not prediction intervals.
    """
    import statsmodels.api as sm

    if not 0 < confidence < 1:
        raise ValueError("Confidence level must be strictly between zero and one.")
    if method not in {"pearson", "spearman"}:
        raise ValueError("Correlation method must be pearson or spearman.")
    pair = (
        frame[[x, y]]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    result = {
        "n": len(pair),
        "excluded": len(frame) - len(pair),
        "method": method,
        "correlation": np.nan,
        "p_value": np.nan,
        "line": pd.DataFrame(),
        "confidence": confidence,
        "diagnostics": [],
    }
    if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        result["diagnostics"].append(
            "Association and regression require at least three complete pairs and variation in both variables."
        )
        return result
    xs, ys = pair.iloc[:, 0].to_numpy(float), pair.iloc[:, 1].to_numpy(float)
    correlation = stats.pearsonr(xs, ys) if method == "pearson" else stats.spearmanr(xs, ys)
    result.update(correlation=float(correlation.statistic), p_value=float(correlation.pvalue))
    fit = sm.OLS(ys, sm.add_constant(xs)).fit()
    grid = np.linspace(xs.min(), xs.max(), 120)
    predicted = fit.get_prediction(sm.add_constant(grid)).summary_frame(alpha=1 - confidence)
    result["line"] = pd.DataFrame(
        {
            "x": grid,
            "mean": predicted["mean"],
            "lower": predicted["mean_ci_lower"],
            "upper": predicted["mean_ci_upper"],
        }
    )
    return result


def density_estimate(
    values: pd.Series, *, bandwidth: str = "scott", points: int = 256
) -> pd.DataFrame:
    """Gaussian KDE with an explicit Scott or Silverman bandwidth rule."""
    if bandwidth not in {"scott", "silverman"}:
        raise ValueError("Bandwidth must be scott or silverman.")
    clean = (
        pd.to_numeric(values, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(float)
    )
    if len(clean) < 3 or len(np.unique(clean)) < 2:
        raise ValueError("Density estimation requires three finite observations and variation.")
    if points < 2:
        raise ValueError("Density estimation requires at least two grid points.")
    estimator = stats.gaussian_kde(clean, bw_method=bandwidth)
    pad = 3 * np.sqrt(float(estimator.covariance[0, 0]))
    grid = np.linspace(clean.min() - pad, clean.max() + pad, points)
    return pd.DataFrame({"value": grid, "density": estimator(grid)})


def grouped_exploration(
    frame: pd.DataFrame,
    x: str,
    y: str | None = None,
    *,
    group: str | None = None,
    facet: str | None = None,
    method: str = "pearson",
    confidence: float = 0.95,
    bandwidth: str = "scott",
    density: bool = False,
) -> dict:
    """Compute explicitly stratified summaries; never pool strata implicitly."""
    strata = list(dict.fromkeys(c for c in (facet, group) if c is not None))
    working = frame.copy()
    missing_group_labels = {}
    group_diagnostics = []
    for column in strata:
        nonmissing = working[column].dropna()
        scalar_types = {type(value).__name__ for value in nonmissing}
        if len(scalar_types) > 1:
            values = (
                working[column]
                .map(lambda value: pd.NA if pd.isna(value) else f"{value} [{type(value).__name__}]")
                .astype("string")
            )
            group_diagnostics.append(
                f"{column}: grouping labels include scalar types to keep mixed-type categories distinct."
            )
        else:
            values = working[column].astype("string")
        sentinel, counter = "(missing)", 1
        observed = set(values.dropna())
        while sentinel in observed:
            counter += 1
            sentinel = f"(missing {counter})"
        missing_group_labels[column] = sentinel
        working[column] = values.fillna(sentinel)
    group_key = f"Group: {group}" if group else None
    facet_key = f"Panel: {facet}" if facet else None
    batches = (
        working.groupby(strata, observed=True, sort=False, dropna=False)
        if strata
        else [((), working)]
    )
    associations, lines, densities, diagnostics = [], [], [], group_diagnostics
    for keys, subset in batches:
        keys = keys if isinstance(keys, tuple) else (keys,)
        labels = dict(zip(strata, keys))
        summary_labels = {
            **({group_key: labels[group]} if group else {}),
            **({facet_key: labels[facet]} if facet else {}),
        }
        if density:
            try:
                densities.append(
                    density_estimate(subset[x], bandwidth=bandwidth).assign(**summary_labels)
                )
            except ValueError as error:
                diagnostics.append(f"{labels or 'All observations'}: {error}")
        elif y is not None:
            result = scatter_summary(subset, x, y, method=method, confidence=confidence)
            associations.append(
                {
                    **summary_labels,
                    **{
                        key: value
                        for key, value in result.items()
                        if key not in {"line", "diagnostics"}
                    },
                }
            )
            if not result["line"].empty:
                lines.append(result["line"].assign(**summary_labels))
            diagnostics.extend(
                f"{labels or 'All observations'}: {message}" for message in result["diagnostics"]
            )
    return {
        "data": working,
        "associations": pd.DataFrame(associations),
        "lines": pd.concat(lines, ignore_index=True) if lines else pd.DataFrame(),
        "densities": pd.concat(densities, ignore_index=True) if densities else pd.DataFrame(),
        "diagnostics": diagnostics,
        "group_key": group_key,
        "facet_key": facet_key,
        "missing_group_labels": missing_group_labels,
    }


def build_exploration_panel(
    frame: pd.DataFrame, specification: dict, appearance: dict | None = None
) -> dict:
    """Compute one saved/replayable exploration panel and its supporting tables."""
    from .plotting import exploration_figure

    kind = specification.get("kind")
    supported = {
        "Histogram",
        "Density",
        "ECDF",
        "Box",
        "Violin",
        "Count",
        "Bar",
        "Scatter",
        "Correlation",
        "POS composition",
    }
    if kind not in supported:
        raise ValueError("Unknown data exploration plot type.")
    x, y = specification.get("x"), specification.get("y")
    group, facet = specification.get("group"), specification.get("facet")
    method = specification.get("method", "pearson")
    bins = int(specification.get("bins", 30))
    bandwidth = specification.get("bandwidth", "scott")
    confidence = float(specification.get("confidence", 0.95))
    selected = list(specification.get("variables", ()))
    working = frame.copy()
    effective_n = len(working)
    numeric = list(working.select_dtypes(include="number").columns)
    working[numeric] = working[numeric].replace([np.inf, -np.inf], np.nan)
    summaries, tables, correlation = {}, {}, None
    if kind == "POS composition":
        selected = selected or [
            column for column in working if "__pos_" in column and column.endswith("_count")
        ]
        selected = [column for column in selected if column in working]
        if not selected:
            raise ValueError(
                "No response-level POS count variables are available. Install a capable language pipeline and recompute descriptives."
            )
        counts = working[selected].apply(pd.to_numeric, errors="coerce").sum(axis=0, min_count=1)
        effective_n = int(working[selected].notna().any(axis=1).sum())
        table = pd.DataFrame({"variable": counts.index, "count": counts.values})
        table["pos"] = table["variable"].str.extract(r"__pos_([^_]+)_count$")[0].str.upper()
        table = table.dropna(subset=["pos", "count"])
        denominator = table["count"].sum()
        table["proportion"] = table["count"] / denominator if denominator else np.nan
        table["denominator"] = denominator
        tables = {"summary": table}
        working = table
        x, y, group, facet = "pos", specification.get("value", "proportion"), None, None
        inputs = tuple(selected)
    elif kind == "Correlation":
        if len(selected) < 2:
            raise ValueError("Select at least two variables for a correlation matrix.")
        correlation, counts = correlation_summary(working, selected, method)
        effective_n = int(working[selected].notna().all(axis=1).sum())
        tables = {"summary": correlation, "pairwise_n": counts}
        inputs = tuple(selected)
    else:
        if not x or x not in working:
            raise ValueError("Select a valid variable for this panel.")
        if kind not in {"Count", "Bar"} and x not in numeric:
            raise ValueError("This panel requires a numeric x variable.")
        if kind == "Scatter" and (not y or y not in numeric or y == x):
            raise ValueError("Scatter plots require two different numeric variables.")
        summaries = grouped_exploration(
            working,
            x,
            y,
            group=group,
            facet=facet,
            method=method,
            confidence=confidence,
            bandwidth=bandwidth,
            density=kind == "Density",
        )
        working = summaries["data"]
        required = [column for column in (x, y) if column]
        effective_n = int(working[required].notna().all(axis=1).sum()) if required else len(working)
        if kind == "Density" and summaries["densities"].empty:
            raise ValueError("No density estimates are defined for the selected data.")
        if kind == "Scatter":
            tables["summary"] = summaries["associations"]
        elif kind in {"Count", "Bar"}:
            strata = [column for column in (group,) if column]
            table = (
                working.groupby([x, *strata], dropna=False, observed=True)
                .size()
                .rename("n")
                .reset_index()
            )
            tables["summary"] = table
        else:
            tables["summary"] = pd.DataFrame(
                {"n": [int(pd.to_numeric(working[x], errors="coerce").notna().sum())]}
            )
        inputs = tuple(dict.fromkeys(column for column in (x, y, group, facet) if column))
    figure = exploration_figure(
        working,
        kind=kind,
        x=x,
        y=y,
        group=group,
        facet=facet,
        appearance=appearance or {},
        summaries=summaries,
        bins=bins,
        regression=bool(specification.get("regression", False)),
        confidence_interval=bool(specification.get("confidence_interval", False)),
        correlation=correlation,
        hover_data=specification.get("hover_data"),
    )
    return {
        "figure": figure,
        "tables": tables,
        "diagnostics": summaries.get("diagnostics", []),
        "inputs": inputs,
        "n": effective_n,
        "summaries": summaries,
    }
