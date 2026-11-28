"""Numerical references and failure behavior for V2 measurement workflows."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2
from statsmodels.multivariate.factor import Factor

from nlpsych.measures import (
    ScaleSpec,
    apply_factor_scores,
    apply_scale,
    assess_factor_structure,
    exploratory_factor_analysis,
    heterogeneous_correlation,
    infer_item_types,
    minimum_average_partial,
    parallel_analysis,
    prepare_items,
    reliability,
    score_scale,
)
from nlpsych.project import ProjectState


@pytest.fixture
def two_factors():
    rng = np.random.default_rng(24)
    latent = rng.multivariate_normal([0, 0], [[1, 0.45], [0.45, 1]], size=500)
    loadings = np.array([[0.8, 0], [0.7, 0.1], [0.85, 0], [0, 0.8], [0.1, 0.7], [0, 0.85]])
    return pd.DataFrame(
        latent @ loadings.T + rng.normal(size=(500, 6)) * 0.45, columns=list("abcdef")
    )


def test_scoring_reverse_prorating_subscales_and_transforms():
    data = pd.DataFrame(
        {"q1": [1, 4, np.nan, 2], "q2": [4, np.nan, np.nan, 3], "q3": [2, 3, np.nan, np.nan]},
        index=[9, 2, 7, 4],
    )
    spec = ScaleSpec(
        "total",
        tuple(data),
        minimum=1,
        maximum=4,
        reverse_items=("q2",),
        scoring="sum",
        max_missing_fraction=1 / 3,
        prorate=True,
        subscales={"short": ("q1", "q2")},
        multiplier=2,
        offset=1,
    )
    result = score_scale(data, spec)
    np.testing.assert_allclose(result.tables["scores"].total, [9, 22, np.nan, 13], equal_nan=True)
    np.testing.assert_allclose(
        result.tables["scores"].short, [5, np.nan, np.nan, 9], equal_nan=True
    )
    assert result.tables["scores"].index.equals(data.index)
    assert data.q2.iloc[0] == 4
    assert ScaleSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_missing_sum_is_explicit_and_means_do_not_prorate():
    data = pd.DataFrame({"a": [1, np.nan], "b": [np.nan, np.nan]})
    result = score_scale(
        data, ScaleSpec("sum", ("a", "b"), scoring="sum", max_missing_fraction=0.5)
    )
    assert result.tables["scores"].iloc[0, 0] == 1
    assert pd.isna(result.tables["scores"].iloc[1, 0])
    assert "unprorated_sum" in {d.code for d in result.diagnostics}
    with pytest.raises(ValueError, match="Prorating"):
        ScaleSpec("mean", ("a", "b"), prorate=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum": 4, "maximum": 1},
        {"minimum": np.nan},
        {"items": ("a", "a")},
        {"reverse_items": ("c",)},
        {"max_missing_fraction": 1},
        {"max_missing_fraction": -0.1},
        {"subscales": {"part": ("c",)}},
        {"multiplier": 0},
    ],
)
def test_invalid_scoring_specifications(kwargs):
    config = {"name": "scale", "items": ("a", "b"), **kwargs}
    with pytest.raises(ValueError):
        ScaleSpec(**config)


def test_range_overrides_and_non_numeric_items_fail_informatively():
    data = pd.DataFrame({"a": [1, 5], "b": [2, 3]})
    with pytest.raises(ValueError, match="outside"):
        score_scale(data, ScaleSpec("score", tuple(data)))
    result = prepare_items(
        data, ScaleSpec("score", tuple(data), item_ranges={"a": (1, 5)}, reverse_items=("a",))
    )
    assert result.a.tolist() == [5, 1]
    with pytest.raises(ValueError, match="numeric"):
        score_scale(data.astype(str), ScaleSpec("score", tuple(data)))
    with pytest.raises(ValueError, match="infinite"):
        score_scale(data.replace(5, np.inf), ScaleSpec("score", tuple(data)))


def test_apply_scales_is_atomic_and_records_provenance():
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4], "taken": [3, 2, 1]}))
    with pytest.raises(ValueError, match="overwrite"):
        apply_scale(project, ScaleSpec("total", ("a", "b"), subscales={"taken": ("a",)}))
    assert "total" not in project.frame
    spec = ScaleSpec("total", ("a", "b"), subscales={"part": ("a",)})
    apply_scale(project, spec)
    assert {"total", "part"}.issubset(project.frame)
    assert project.derived_variables["part"].definition["scoring_spec"] == spec.to_dict()
    with pytest.raises(ValueError, match="exists"):
        apply_scale(project, spec)
    replacement = ScaleSpec("total", ("a", "b"), scoring="sum")
    apply_scale(project, replacement, replace=True)
    assert "part" not in project.frame
    np.testing.assert_array_equal(project.frame.total, [3, 5, 7])


def test_alpha_hand_reference_fixed_deletion_cohort_and_item_rest():
    data = pd.DataFrame({"a": [1, 2, 4, 3, 5], "b": [2, 2, 5, 3, np.nan], "c": [1, 3, 4, 5, 2]})
    complete = data.dropna()
    result = reliability(data, tuple(data), omega=False)
    expected = 1.5 * (1 - complete.var().sum() / complete.sum(axis=1).var())
    assert result.results["alpha"] == pytest.approx(expected)
    rest = complete[["b", "c"]]
    expected_deleted = 2 * (1 - rest.var().sum() / rest.sum(axis=1).var())
    assert result.tables["item_statistics"].loc["a", "alpha_if_deleted"] == pytest.approx(
        expected_deleted
    )
    assert result.tables["item_statistics"].loc["a", "corrected_item_total"] == pytest.approx(
        complete.a.corr(rest.sum(axis=1))
    )
    assert result.results["n_complete"] == 4
    assert result.tables["missingness"].loc["b", "missing_n"] == 1


def test_raw_omega_matches_population_congeneric_model():
    rng = np.random.default_rng(543)
    loads = np.array([0.8, 0.7, 0.9, 0.6])
    errors = np.array([0.5, 0.6, 0.4, 0.7])
    scale = np.array([1, 2, 3, 1])
    data = pd.DataFrame(
        (rng.normal(size=(6000, 1)) * loads + rng.normal(size=(6000, 4)) * errors) * scale,
        columns=list("abcd"),
    )
    expected = (loads @ scale) ** 2 / ((loads @ scale) ** 2 + np.sum((errors * scale) ** 2))
    result = reliability(data, tuple(data), omega=True, omega_if_deleted=True)
    assert result.results["omega_one_factor"] == pytest.approx(expected, abs=0.015)
    assert result.tables["item_statistics"].omega_if_deleted.notna().all()


@pytest.mark.parametrize("extraction", ["pa", "ml"])
@pytest.mark.parametrize("rotation", ["none", "varimax", "oblimin"])
def test_efa_reconstructs_reference_and_scores(two_factors, extraction, rotation):
    result = exploratory_factor_analysis(
        two_factors,
        tuple(two_factors),
        n_factors=2,
        extraction=extraction,
        rotation=rotation,
        parallel_iterations=0,
    )
    corr = two_factors.corr().to_numpy()
    reference = Factor(corr=corr, n_factor=2, method=extraction, nobs=len(two_factors)).fit(
        maxiter=500, tol=1e-7, opt={"maxiter": 500, "gtol": 1e-7}
    )
    if rotation != "none":
        reference.rotate(rotation)
    np.testing.assert_allclose(result.tables["loadings"], reference.loadings, atol=1e-8)
    phi = result.tables["factor_correlations"].to_numpy()
    load = result.tables["loadings"].to_numpy()
    implied = load @ phi @ load.T + np.diag(result.tables["item_diagnostics"].uniqueness)
    np.testing.assert_allclose(implied, result.tables["fitted_correlations"], atol=1e-10)
    np.testing.assert_allclose(corr - implied, result.tables["residual_correlations"], atol=1e-10)
    z = (two_factors - two_factors.mean()) / two_factors.std(ddof=1)
    expected_scores = z.to_numpy() @ np.linalg.solve(corr, load @ phi)
    np.testing.assert_allclose(result.tables["factor_scores"], expected_scores, atol=1e-8)
    if rotation == "oblimin":
        assert abs(phi[0, 1]) > 0.2
    else:
        np.testing.assert_allclose(phi, np.eye(2), atol=1e-8)
    statistic = -(len(two_factors) - 1 - (2 * 6 + 5) / 6) * np.linalg.slogdet(corr)[1]
    assert result.results["bartlett_chi2"] == pytest.approx(statistic)
    assert result.results["bartlett_p"] == pytest.approx(chi2.sf(statistic, 15))


def test_spearman_factor_scores_use_midranks_and_preserve_rows(two_factors):
    data = two_factors.round(0)
    data.index = [i // 2 for i in range(len(data))]
    data.iloc[3, 0] = np.nan
    result = exploratory_factor_analysis(
        data,
        tuple(data),
        correlation="spearman",
        n_factors=2,
        parallel_iterations=0,
        score_method="bartlett",
    )
    assert result.results["bartlett_p"] is None
    assert result.tables["factor_scores"].iloc[3].isna().all()
    ranked = data.dropna().rank()
    z = (ranked - ranked.mean()) / ranked.std(ddof=1)
    expected = z.to_numpy() @ result.tables["score_coefficients"].to_numpy()
    np.testing.assert_allclose(result.tables["factor_scores"].dropna(), expected)


def test_retention_is_seeded_and_two_factor_fixture_retains_two(two_factors):
    first = parallel_analysis(two_factors, iterations=40, seed=3)
    second = parallel_analysis(two_factors, iterations=40, seed=3)
    pd.testing.assert_frame_equal(first, second)
    assert first.retained.sum() == 2
    result = minimum_average_partial(two_factors.corr().to_numpy())
    assert result.loc[result.mean_squared_partial.idxmin(), "components_removed"] == 2


def test_dimensionality_assessment_precedes_factor_count(two_factors):
    result = assess_factor_structure(
        two_factors, tuple(two_factors), parallel_iterations=40, seed=3
    )
    assert result.analysis_type == "factor_assessment"
    assert result.results["parallel_components"] == 2
    assert result.results["map_components"] == 2
    assert {"scree", "parallel_analysis", "map", "item_kmo", "missingness"}.issubset(result.tables)
    assert "n_factors" not in result.settings
    assert "scree_parallel" in result.figures


def test_heterogeneous_correlations_infer_and_combine_item_types():
    rng = np.random.default_rng(417)
    latent = rng.multivariate_normal(
        np.zeros(3), [[1, 0.6, 0.45], [0.6, 1, 0.5], [0.45, 0.5, 1]], size=1200
    )
    data = pd.DataFrame(
        {
            "continuous": latent[:, 0],
            "ordinal": np.digitize(latent[:, 1], [-0.7, 0, 0.7]),
            "binary": (latent[:, 2] > 0).astype(int),
        }
    )
    assert infer_item_types(data) == {
        "continuous": "continuous",
        "ordinal": "ordinal",
        "binary": "ordinal",
    }
    correlation, pair_types, metadata = heterogeneous_correlation(data)
    assert pair_types.loc["ordinal", "binary"] == "Polychoric"
    assert pair_types.loc["continuous", "ordinal"] == "Polyserial"
    assert correlation.loc["continuous", "ordinal"] == pytest.approx(0.6, abs=0.08)
    assert correlation.loc["ordinal", "binary"] == pytest.approx(0.5, abs=0.1)
    assert metadata["item_types"] == infer_item_types(data)
    assert np.linalg.eigvalsh(correlation).min() > 0


def test_automatic_factor_assessment_records_heterogeneous_method():
    rng = np.random.default_rng(518)
    latent = rng.normal(size=500)
    data = pd.DataFrame(
        {
            "continuous": latent + rng.normal(size=500) * 0.5,
            "ordinal": np.digitize(latent + rng.normal(size=500) * 0.6, [-0.8, 0, 0.8]),
            "binary": (latent + rng.normal(size=500) * 0.8 > 0).astype(int),
        }
    )
    result = assess_factor_structure(data, tuple(data), correlation="auto", parallel_iterations=20)
    assert result.settings["correlation_used"] == "heterogeneous"
    assert result.settings["item_types"] == {
        "continuous": "continuous",
        "ordinal": "ordinal",
        "binary": "ordinal",
    }
    assert {"Polychoric", "Polyserial"}.issubset(
        set(result.tables["correlation_types"].to_numpy().ravel())
    )
    assert result.results["bartlett_p"] is None


def test_factor_scores_apply_atomically_and_replace_previous_set(two_factors):
    project = ProjectState()
    project.load_dataset(two_factors)
    two = exploratory_factor_analysis(
        project.frame, tuple(two_factors), n_factors=2, parallel_iterations=0
    )
    assert apply_factor_scores(project, two) == ("efa_factor_1", "efa_factor_2")
    assert {"efa_factor_1", "efa_factor_2"}.issubset(project.frame)
    one = exploratory_factor_analysis(
        project.frame, tuple(two_factors), n_factors=1, parallel_iterations=0
    )
    assert apply_factor_scores(project, one, replace=True) == ("efa_factor_1",)
    assert "efa_factor_1" in project.frame and "efa_factor_2" not in project.frame
    assert project.derived_variables["efa_factor_1"].definition["factor_score_set"] == "efa"


def test_efa_persists_authentic_loading_and_residual_figures(two_factors):
    result = exploratory_factor_analysis(
        two_factors, tuple(two_factors), n_factors=2, parallel_iterations=0
    )
    assert set(result.figures) == {"loadings", "residual_correlations"}
    # Rows are sorted by main factor for reading; the values are the saved loadings, item by item.
    heatmap = result.figures["loadings"].data[0]
    np.testing.assert_allclose(
        np.asarray(heatmap.z), result.tables["loadings"].loc[list(heatmap.y)].to_numpy()
    )
    np.testing.assert_allclose(
        np.asarray(result.figures["residual_correlations"].data[0].z),
        result.tables["residual_correlations"],
    )


def test_equicorrelation_kmo_has_hand_checked_value():
    rng = np.random.default_rng(816)
    centered = rng.normal(size=(20, 3))
    centered -= centered.mean(axis=0)
    orthogonal = np.linalg.qr(centered)[0] * np.sqrt(19)
    correlation = np.full((3, 3), 0.5)
    np.fill_diagonal(correlation, 1)
    frame = pd.DataFrame(orthogonal @ np.linalg.cholesky(correlation).T, columns=list("abc"))
    result = exploratory_factor_analysis(frame, tuple(frame), parallel_iterations=0)
    # Every ordinary correlation is 1/2 and every partial correlation is 1/3.
    assert result.results["kmo"] == pytest.approx(9 / 13)
    np.testing.assert_allclose(result.tables["item_diagnostics"].kmo, 9 / 13)


def test_factor_edge_cases_are_rejected_or_diagnosed(two_factors):
    with pytest.raises(ValueError, match="singular"):
        exploratory_factor_analysis(two_factors.assign(b=two_factors.a), tuple(two_factors))
    with pytest.raises(ValueError, match="constant"):
        reliability(two_factors.assign(a=1), tuple(two_factors))
    with pytest.raises(ValueError, match="Pearson"):
        exploratory_factor_analysis(
            two_factors, tuple(two_factors), correlation="spearman", extraction="ml"
        )
    with pytest.raises(ValueError, match="degrees of freedom"):
        exploratory_factor_analysis(two_factors, tuple(two_factors), n_factors=5)
    with pytest.raises(ValueError, match="more complete"):
        exploratory_factor_analysis(two_factors.iloc[:4], tuple(two_factors))
    result = exploratory_factor_analysis(
        two_factors, tuple(two_factors), n_factors=2, maxiter=1, parallel_iterations=0
    )
    assert not result.results["converged"]
    assert "factor_scores" not in result.tables
