"""Internal consistency estimates without universal interpretive thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nlpsych.shared import AnalysisResult, Diagnostic, dataframe_hash, software_versions

from .factor import complete_items, exploratory_factor_analysis
from .scoring import ScaleSpec, prepare_items


def _alpha(data):
    p = data.shape[1]
    if p < 2:
        return np.nan
    covariance = data.cov().to_numpy()
    total_variance = covariance.sum()
    return (
        float(p / (p - 1) * (1 - np.trace(covariance) / total_variance))
        if total_variance > 0
        else np.nan
    )


def _omega(data):
    if data.shape[1] < 3:
        raise ValueError("One-factor omega requires at least three items.")
    fitted = exploratory_factor_analysis(
        data,
        data.columns,
        extraction="ml",
        rotation="none",
        n_factors=1,
        score_method="none",
        parallel_iterations=0,
    )
    if not fitted.results["admissible"] or not fitted.results["converged"]:
        raise ValueError("The one-factor ML model did not yield a converged admissible solution.")
    scales = data.std(ddof=1).to_numpy()
    loading = fitted.tables["loadings"].to_numpy()[:, 0] * scales
    residual_variances = fitted.tables["item_diagnostics"].uniqueness.to_numpy() * scales**2
    common_variance = loading.sum() ** 2
    omega = float(common_variance / (common_variance + residual_variances.sum()))
    return omega, fitted


def reliability(
    frame: pd.DataFrame,
    items=None,
    *,
    spec: ScaleSpec | None = None,
    omega=True,
    omega_if_deleted=False,
) -> AnalysisResult:
    """Alpha, corrected item-total and optional unidimensional congeneric omega.

    A single complete-case cohort is held fixed for all item-deletion estimates.
    Raw-score alpha and omega refer to the unweighted sum of prepared items.
    """
    prepared = prepare_items(frame, spec) if spec is not None else frame
    items = tuple(
        spec.items if spec is not None else (tuple(frame.columns) if items is None else items)
    )
    data, complete = complete_items(prepared, items, minimum_items=2)
    alpha = _alpha(complete)
    diagnostics = [
        Diagnostic(
            "reliability_assumptions",
            "Alpha is a covariance-based internal-consistency coefficient, "
            "not a test of unidimensionality or construct validity. Reliability interpretation requires "
            "a suitable measurement model; no universal coefficient labels are applied.",
        ),
        Diagnostic(
            "reliability_cohort",
            "All coefficients and item-deletion comparisons use the same complete-case cohort. "
            "Item distributions and missingness describe all available responses.",
        ),
    ]
    if not np.isfinite(alpha):
        diagnostics.append(
            Diagnostic(
                "alpha_undefined",
                "Alpha is undefined because the summed score has no positive variance.",
                "warning",
            )
        )
    if len(data) != len(complete):
        diagnostics.append(
            Diagnostic(
                "reliability_missing",
                f"Listwise deletion retained {len(complete)} of {len(data)} rows. "
                "Selective missingness can change the target population.",
                "warning",
            )
        )
    rows = []
    for item in items:
        remainder = complete.drop(columns=item)
        total = remainder.sum(axis=1)
        correlation = float(complete[item].corr(total)) if total.std() > 0 else np.nan
        row = {
            "item": item,
            "corrected_item_total": correlation,
            "alpha_if_deleted": _alpha(remainder),
        }
        if omega_if_deleted:
            try:
                row["omega_if_deleted"] = _omega(remainder)[0]
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["omega_if_deleted"] = np.nan
                diagnostics.append(
                    Diagnostic(
                        "omega_deleted_unavailable",
                        f"Omega after deleting {item}: {exc}",
                        "warning",
                        (item,),
                    )
                )
        rows.append(row)
    results = {
        "alpha": alpha,
        "omega_one_factor": None,
        "n_complete": len(complete),
        "n_excluded": len(data) - len(complete),
        "n_items": len(items),
    }
    distributions = pd.concat(
        [
            data[c]
            .value_counts(dropna=False)
            .rename("count")
            .rename_axis("response")
            .reset_index()
            .assign(item=c)
            for c in items
        ],
        ignore_index=True,
    )
    tables = {
        "item_statistics": pd.DataFrame(rows).set_index("item"),
        "interitem_correlations": complete.corr(),
        "item_distributions": distributions,
        "item_summary": data.describe().T,
        "missingness": pd.DataFrame(
            {"missing_n": data.isna().sum(), "missing_fraction": data.isna().mean()}
        ),
    }
    if omega:
        diagnostics.append(
            Diagnostic(
                "omega_model",
                "Omega uses a one-factor Gaussian congeneric model with uncorrelated "
                "item errors and independent rows. It estimates reliability of the unweighted raw-item sum; "
                "it is not hierarchical omega and does not establish that one factor fits.",
            )
        )
        try:
            results["omega_one_factor"], fitted = _omega(complete)
            results["omega_model_rmsr"] = fitted.results["rmsr_off_diagonal"]
            tables["omega_loadings"] = fitted.tables["loadings"]
            tables["omega_item_diagnostics"] = fitted.tables["item_diagnostics"]
            tables["omega_residual_correlations"] = fitted.tables["residual_correlations"]
            if len(items) == 3:
                diagnostics.append(
                    Diagnostic(
                        "omega_just_identified",
                        "The three-item one-factor model is just identified; "
                        "its residual fit cannot test unidimensionality.",
                    )
                )
        except (ValueError, np.linalg.LinAlgError) as exc:
            diagnostics.append(
                Diagnostic("omega_unavailable", f"Omega was not estimated: {exc}", "warning")
            )
    settings = {
        "missing": "listwise_fixed_cohort",
        "alpha": "raw_covariance",
        "omega": omega,
        "omega_if_deleted": omega_if_deleted,
        "omega_model": "one_factor_gaussian_ml_raw_sum",
        "scoring_spec": spec.to_dict() if spec else None,
    }
    return AnalysisResult(
        "reliability",
        items,
        settings,
        results,
        diagnostics,
        {
            "input_hash": dataframe_hash(frame[list(items)]),
            "software_versions": software_versions(),
        },
        tables=tables,
    )
