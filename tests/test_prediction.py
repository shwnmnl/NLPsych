import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score

from nlpsych.prediction import (
    CVConfig,
    ModelConfig,
    build_predictor_blocks,
    corrected_repeated_cv_comparison,
    evaluate_prediction,
    evaluate_prediction_holdout,
    make_persistent_test_membership,
    make_splits,
    metric_values,
    permute_outcome,
)
from nlpsych.shared import AnalysisResult


def regression_data(n=36):
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"), index=np.arange(n) + 100)
    y = pd.Series(2 * X.a - X.b + rng.normal(0, 0.15, n), name="outcome", index=X.index)
    return X, y


def test_metrics_match_reference_definitions_and_undefined_values():
    y = np.array([0.0, 1.0, 2.0, 4.0])
    pred = np.array([1.0, 2.0, 2.0, 3.0])
    metrics = metric_values("regression", y, pred)
    assert metrics["mse"] == mean_squared_error(y, pred)
    assert metrics["rmse"] ** 2 == pytest.approx(metrics["mse"])
    assert np.isnan(metric_values("regression", y, np.ones(4))["pearson"])
    y = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.6, 0.4, 0.9])
    result = metric_values(
        "classification", y, probability >= 0.5, np.column_stack([1 - probability, probability])
    )
    assert result["roc_auc"] == roc_auc_score(y, probability)
    assert result["average_precision"] == average_precision_score(y, probability)
    assert result["brier"] == pytest.approx(np.mean((y - probability) ** 2))
    assert result["sensitivity"] == result["specificity"] == 0.5


def test_repeated_group_splits_are_disjoint_and_each_row_is_held_out_once_per_repeat():
    groups = np.repeat(np.arange(12), 3)
    y = np.tile([0, 1, 0], 12)
    splits = make_splits(
        y, CVConfig("stratified_group", folds=3, repeats=2), task="classification", groups=groups
    )
    for split in splits:
        assert not set(groups[split["train"]]) & set(groups[split["test"]])
    for repeat in range(2):
        assert sorted(np.concatenate([s["test"] for s in splits if s["repeat"] == repeat])) == list(
            range(len(y))
        )
    with pytest.raises(ValueError, match="groups"):
        make_splits(y, CVConfig("group", folds=4), task="classification", groups=np.zeros(len(y)))


def test_permutation_operators_enforce_exchangeability_structure():
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    groups = np.repeat(np.arange(4), 2)
    with pytest.raises(ValueError, match="confirm"):
        permute_outcome(y, np.random.default_rng(3), scheme="unrestricted")
    result = permute_outcome(
        y, np.random.default_rng(3), scheme="group_level", groups=groups, confirmed=True
    )
    assert all(len(set(result[groups == group])) == 1 for group in np.unique(groups))
    assert sorted(result[::2]) == list(range(4))
    with pytest.raises(ValueError, match="variation"):
        permute_outcome(
            y, np.random.default_rng(3), scheme="within_group", groups=groups, confirmed=True
        )
    varying = np.arange(8)
    result = permute_outcome(
        varying, np.random.default_rng(3), scheme="within_block", blocks=groups, confirmed=True
    )
    for group in np.unique(groups):
        assert set(result[groups == group]) == set(varying[groups == group])


def test_models_baselines_and_nested_tuning_share_outer_splits():
    X, y = regression_data()
    X.loc[X.index[:3], "b"] = np.nan
    result = evaluate_prediction(
        {"full": X, "length": X[["c"]]},
        y,
        task="regression",
        cv=CVConfig(folds=3, repeats=2, tune=True, inner_folds=2),
        model=ModelConfig(parameter_grid={"model__alpha": [0.1, 1.0]}),
        bootstrap_iterations=20,
    )
    assert len(result.tables["tuning"]) == 12
    assert set(result.tables["metrics"].model) == {"full", "length", "Dummy: mean", "Dummy: median"}
    predictions = result.tables["predictions"]
    for _, rows in predictions.groupby(["repeat", "fold"]):
        assert len({tuple(g.row_position) for _, g in rows.groupby("model")}) == 1
    metrics = result.tables["metrics"].set_index("model")
    assert metrics.loc["full", "r2"] > metrics.loc["Dummy: mean", "r2"]
    assert len(result.tables["conditional_intervals"]) == 4
    assert len(result.tables["paired_conditional_intervals"]) == 6


def test_missing_outcomes_alignment_and_permutation_reproducibility():
    X, y = regression_data(24)
    y.iloc[3] = np.nan
    kwargs = dict(
        task="regression",
        cv=CVConfig(folds=3),
        n_permutations=3,
        permutation_scheme="unrestricted",
        exchangeability_confirmed=True,
    )
    first = evaluate_prediction({"features": X}, y, **kwargs)
    second = evaluate_prediction({"features": X}, y, **kwargs)
    pd.testing.assert_frame_equal(
        first.tables["permutation_scores"], second.tables["permutation_scores"]
    )
    assert first.results["n_observations"] == 23
    assert y.index[3] not in first.results["row_ids"]
    assert first.tables["inference"].p_value.iloc[0] in {0.25, 0.5, 0.75, 1.0}
    with pytest.raises(ValueError, match="identities"):
        evaluate_prediction({"bad": X.iloc[::-1]}, y)


@pytest.mark.parametrize("classes", [2, 3])
def test_classification_probabilities_calibration_and_multiclass_metrics(classes):
    rng = np.random.default_rng(10)
    labels = np.tile(np.arange(classes), 18)
    X = pd.DataFrame(
        {
            "signal": labels + rng.normal(0, 0.2, len(labels)),
            "category": ["a", "b"] * (len(labels) // 2),
        }
    )
    y = pd.Series([f"class {value}" for value in labels])
    result = evaluate_prediction(
        {"combined": X}, y, task="classification", cv=CVConfig("stratified", folds=3)
    )
    metrics = result.tables["metrics"].set_index("model")
    assert metrics.loc["combined", "balanced_accuracy"] > 0.8
    assert "calibration::combined" in result.tables
    assert result.tables["confusion::combined"].shape == (classes, classes)
    auc = "roc_auc" if classes == 2 else "roc_auc_ovr_macro"
    assert metrics.loc["combined", auc] > 0.9


def test_nonprobabilistic_classifier_keeps_probability_metrics_missing():
    X, y = regression_data(30)
    y = (y > y.median()).astype(int)
    result = evaluate_prediction(
        {"svc": X},
        y,
        task="classification",
        cv=CVConfig("stratified", folds=3),
        model=ModelConfig(estimator="linear_svc"),
    )
    metrics = result.tables["metrics"].set_index("model")
    assert np.isnan(metrics.loc["svc", "brier"])


def test_imputation_and_scaling_fit_only_training_data():
    from nlpsych.prediction.workflow import _pipeline

    X = pd.DataFrame({"x": [1.0, 3.0, np.nan, 999999.0]})
    pipeline = _pipeline(X, "regression", ModelConfig(), 1)
    pipeline.fit(X.iloc[:3], [0.0, 1.0, 0.5])
    numeric = pipeline.named_steps["prepare"].named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_[0] == 2
    assert numeric.named_steps["scale"].mean_[0] == 2


def test_development_holdout_freezes_test_predictions_and_persists_real_evidence():
    X, y = regression_data(60)
    result = evaluate_prediction_holdout(
        {"signal": X},
        y,
        task="regression",
        cv=CVConfig(folds=3, tune=True, inner_folds=2, seed=17),
        model=ModelConfig(parameter_grid={"model__alpha": [0.1, 1.0]}),
        test_fraction=0.25,
        primary_metric="mae",
        n_permutations=19,
        exchangeability_confirmed=True,
        interval_iterations=100,
    )
    assert not set(result.results["development_ids"]) & set(result.results["test_ids"])
    predictions = result.tables["predictions"].query("model == 'signal'")
    assert predictions.row_id.tolist() == result.results["test_ids"]
    assert result.tables["metrics"].set_index("model").loc["signal", "mae"] == pytest.approx(
        np.mean(np.abs(predictions.observed - predictions.prediction))
    )
    assert result.tables["inference"].p_value.iloc[0] >= 1 / 20
    interval = result.tables["conditional_intervals"].iloc[0]
    assert interval.lower <= interval.estimate <= interval.upper
    assert result.settings["evaluation_mode"] == "development_holdout"


def test_grouped_holdout_never_crosses_people_and_refuses_naive_inference():
    X, y = regression_data(48)
    groups = pd.Series(np.repeat(np.arange(16), 3), index=X.index)
    result = evaluate_prediction_holdout(
        {"signal": X},
        y,
        task="regression",
        cv=CVConfig(seed=8),
        groups=groups,
        primary_metric="mae",
    )
    dev = groups.loc[result.results["development_ids"]]
    test = groups.loc[result.results["test_ids"]]
    assert not set(dev) & set(test)
    with pytest.raises(ValueError, match="disabled for grouped"):
        evaluate_prediction_holdout(
            {"signal": X},
            y,
            task="regression",
            cv=CVConfig(seed=8),
            groups=groups,
            primary_metric="mae",
            interval_iterations=40,
        )
    # The chance test is allowed: it swaps whole test participants, never single rows.
    permuted = evaluate_prediction_holdout(
        {"signal": X},
        y,
        task="regression",
        cv=CVConfig(seed=8),
        groups=groups,
        primary_metric="mae",
        n_permutations=9,
        exchangeability_confirmed=True,
    )
    assert (
        permuted.tables["inference"]["scheme"].iloc[0]
        == "fixed_prediction_test_group_block_shuffle"
    )


def test_project_test_membership_is_outcome_free_reproducible_and_group_safe():
    index = pd.Index([f"row-{i}" for i in range(24)])
    groups = np.repeat(np.arange(8), 3)
    first = make_persistent_test_membership(index, test_fraction=0.25, seed=7, groups=groups)
    second = make_persistent_test_membership(index, test_fraction=0.25, seed=7, groups=groups)
    pd.testing.assert_series_equal(first, second)
    assert not set(groups[~first.to_numpy()]) & set(groups[first.to_numpy()])


def test_corrected_repeated_cv_matches_published_formula():
    differences = np.array([0.10, 0.20, 0.05, 0.15, 0.12, 0.18])
    rows = []
    for position, difference in enumerate(differences):
        repeat, fold = divmod(position, 3)
        rows.extend(
            [
                {
                    "model": "Covariates",
                    "repeat": repeat,
                    "fold": fold,
                    "n_train": 60,
                    "n_test": 30,
                    "mse": 1.0,
                },
                {
                    "model": "Combined",
                    "repeat": repeat,
                    "fold": fold,
                    "n_train": 60,
                    "n_test": 30,
                    "mse": 1.0 - difference,
                },
            ]
        )
    result = corrected_repeated_cv_comparison(
        pd.DataFrame(rows),
        reference="Covariates",
        comparison="Combined",
        metric="mse",
        cv=CVConfig(folds=3, repeats=2),
    )
    expected_se = np.sqrt((1 / 6 + 0.5) * np.var(differences, ddof=1))
    assert result["supported"] is True
    assert result["mean_difference"] == pytest.approx(differences.mean())
    assert result["standard_error_corrected"] == pytest.approx(expected_se)
    assert result["t_statistic"] == pytest.approx(differences.mean() / expected_se)


def test_adcv_primary_block_comparison_uses_foldwise_corrected_inference_only_when_supported():
    X, y = regression_data(60)
    result = evaluate_prediction(
        {"Covariates": X[["c", "d"]], "Combined": X},
        y,
        task="regression",
        cv=CVConfig(folds=3, repeats=2, seed=13),
        primary_metric="mse",
        primary_comparison=("Covariates", "Combined"),
    )
    corrected = result.tables["corrected_cv_comparisons"].iloc[0]
    assert corrected.supported and corrected.fold_observations == 6
    assert corrected.difference_direction == "positive favors Combined"
    assert set(result.tables["inference"].hypothesis_family) == {"incremental_performance"}

    groups = pd.Series(np.repeat(np.arange(20), 3), index=X.index)
    grouped = evaluate_prediction(
        {"Covariates": X[["c", "d"]], "Combined": X},
        y,
        task="regression",
        cv=CVConfig("group", folds=4, repeats=1),
        groups=groups,
        primary_metric="mse",
        primary_comparison=("Covariates", "Combined"),
    )
    assert not grouped.tables["corrected_cv_comparisons"].iloc[0].supported
    assert "inference" not in grouped.tables


@pytest.mark.parametrize("metric", ["r2", "pearson", "spearman"])
def test_holdout_bootstrap_supports_regression_association_metrics(metric):
    X, y = regression_data(72)
    result = evaluate_prediction_holdout(
        {"signal": X},
        y,
        task="regression",
        cv=CVConfig(folds=3, seed=5),
        primary_metric=metric,
        interval_iterations=60,
    )
    interval = result.tables["conditional_intervals"].iloc[0]
    assert interval.supported
    assert interval.lower <= interval.estimate <= interval.upper
    assert interval.valid_draws >= 48


def test_holdout_incremental_inference_uses_paired_predictions_and_bootstrap_samples():
    X, y = regression_data(72)
    blocks = {"Covariates": X[["c", "d"]], "Combined": X}
    result = evaluate_prediction_holdout(
        blocks,
        y,
        task="regression",
        cv=CVConfig(folds=3, seed=11),
        primary_metric="r2",
        interval_iterations=80,
        primary_comparison=("Covariates", "Combined"),
    )
    interval = result.tables["paired_conditional_intervals"].iloc[0]
    inference = (
        result.tables["inference"].query("hypothesis_family == 'incremental_performance'").iloc[0]
    )
    assert interval.supported and interval.difference > 0
    assert inference.scheme == "paired_test_observation_squared_loss_t_test"
    assert inference.n_paired == result.results["n_test"]


def test_holdout_classification_comparison_uses_exact_mcnemar():
    rng = np.random.default_rng(18)
    y = pd.Series(np.tile([0, 1], 40))
    signal = y.to_numpy() + rng.normal(0, 0.25, len(y))
    blocks = {
        "Covariates": pd.DataFrame({"noise": rng.normal(size=len(y))}),
        "Combined": pd.DataFrame({"signal": signal, "noise": rng.normal(size=len(y))}),
    }
    result = evaluate_prediction_holdout(
        blocks,
        y,
        task="classification",
        cv=CVConfig("stratified", folds=3, seed=4),
        primary_metric="accuracy",
        primary_comparison=("Covariates", "Combined"),
    )
    inference = result.tables["inference"].iloc[0]
    assert inference.scheme == "exact_mcnemar"
    assert (
        inference.n_discordant
        == inference.reference_only_correct + inference.comparison_only_correct
    )


def test_representation_blocks_align_rows_and_fixed_scores_can_be_combined():
    frame = pd.DataFrame({"score": [1.0, 2.0, 3.0], "target": [3.0, 4.0, 5.0]}, index=[10, 20, 30])
    representation = AnalysisResult(
        "representation",
        results={
            "embeddings": np.array([[1.0, 0.0], [3.0, 2.0], [8.0, 9.0]]),
            "metadata": pd.DataFrame({"source_column": ["a", "b", "a"], "index": [20, 20, 10]}),
        },
    )
    matrices = build_predictor_blocks(
        frame,
        {"combined": {"variables": ["score"], "representations": ["rep"]}},
        representations={"rep": representation},
    )
    matrix = matrices["combined"]
    assert matrix.index.tolist() == [10, 20, 30]
    assert matrix.loc[20, "embedding::rep::0"] == 2
    assert pd.isna(matrix.loc[30, "embedding::rep::0"])
    assert matrix.attrs["direct_columns"] == ["score", "embedding::rep::0", "embedding::rep::1"]


def test_topic_derived_predictors_are_disclosed_as_fitted_on_all_rows():
    from nlpsych.project import DerivedVariable

    X, y = regression_data(n=60)
    frame = X.assign(topic_probability=X.a.rank() / len(X))
    derived = {
        "topic_probability": DerivedVariable(
            "topic_probability", frame.topic_probability, ("text",), {}, kind="topic_assignment"
        )
    }
    blocks = build_predictor_blocks(
        frame, {"with_topics": {"variables": ["a", "topic_probability"]}}, derived_variables=derived
    )
    assert blocks["with_topics"].attrs["corpus_fitted_columns"] == {
        "topic_probability": ["topic model"]
    }
    cv = CVConfig(folds=3, repeats=1, tune=False)
    adcv = evaluate_prediction(blocks, y, cv=cv)
    holdout = evaluate_prediction_holdout(blocks, y, cv=cv)
    adcv_codes = {d.code for d in adcv.diagnostics}
    holdout_codes = {d.code for d in holdout.diagnostics}
    assert "corpus_fitted_predictors" in adcv_codes
    # A hold-out whose predictors saw the test rows' text must not be described as protected.
    assert "corpus_fitted_predictors" in holdout_codes and "protected_test" not in holdout_codes


def test_group_level_permutation_moves_repeated_measures_as_whole_blocks():
    """Outcomes that vary by occasion are swapped between participants as intact sequences."""
    groups = np.repeat(np.arange(6), 3)
    y = np.arange(18, dtype=float)
    result = permute_outcome(
        y, np.random.default_rng(5), scheme="group_level", groups=groups, confirmed=True
    )
    blocks = {tuple(y[groups == group]) for group in np.unique(groups)}
    assert {tuple(result[groups == group]) for group in np.unique(groups)} == blocks
    assert not np.array_equal(result, y)
    # Groups are swapped only with groups of the same size; a lone size stays put.
    uneven = np.array([0, 0, 1, 1, 2, 2, 3, 3, 3])
    values = np.arange(9, dtype=float)
    shuffled = permute_outcome(
        values, np.random.default_rng(1), scheme="group_level", groups=uneven, confirmed=True
    )
    assert list(shuffled[uneven == 3]) == [6.0, 7.0, 8.0]
    # Too few rows in groups that have a same-size partner: refuse instead of a weak test.
    with pytest.raises(ValueError, match="same number of rows"):
        permute_outcome(
            np.arange(7, dtype=float),
            np.random.default_rng(1),
            scheme="group_level",
            groups=np.array([0, 1, 2, 2, 2, 3, 3]),
            confirmed=True,
        )


def _ridge_case(columns):
    rng = np.random.default_rng(3)
    n = 120
    X = pd.DataFrame(rng.normal(size=(n, columns)), columns=[f"x{i}" for i in range(columns)])
    y = X.iloc[:, :3].sum(axis=1).to_numpy() + rng.normal(scale=2.0, size=n)
    groups = np.repeat(np.arange(n // 4), 4)
    return X, y, groups


@pytest.mark.parametrize("columns", [8, 200])
def test_ridge_path_search_matches_grid_search(columns):
    """The shared-decomposition penalty search picks what GridSearchCV picks, in both Gram forms."""
    from sklearn.model_selection import GridSearchCV

    from nlpsych.prediction.validation import CVConfig, make_splits
    from nlpsych.prediction.workflow import ModelConfig, _pipeline, _RidgePathSearch, _search_space

    X, y, groups = _ridge_case(columns)
    model = ModelConfig(estimator="linear")
    alphas = _search_space("regression", model)["model__alpha"]
    splits = [
        (split["train"], split["test"])
        for split in make_splits(
            y, CVConfig(scheme="group", folds=3, seed=1), task="regression", groups=groups
        )
    ]
    pipeline = _pipeline(X, "regression", model, 0)
    fast = _RidgePathSearch(pipeline, alphas, splits, "r2").fit(X, y)
    slow = GridSearchCV(pipeline, {"model__alpha": alphas}, scoring="r2", cv=splits).fit(X, y)
    assert fast.best_params_ == slow.best_params_
    assert fast.best_score_ == pytest.approx(slow.best_score_, abs=1e-10)
    np.testing.assert_allclose(fast.predict(X), slow.predict(X), atol=1e-10)


@pytest.mark.parametrize("columns", [8, 200])
@pytest.mark.parametrize(
    "scheme, tune, parameters",
    [("group", True, {}), ("kfold", True, {}), ("group", False, {"alpha": 30.0})],
)
def test_fast_ridge_permutation_nulls_match_full_refits(scheme, tune, parameters, columns):
    """Permutation nulls computed once for all outcomes equal refitting the pipeline per outcome,
    with fewer predictors than rows and with more (as with embeddings of small samples)."""
    from nlpsych.prediction.validation import CVConfig
    from nlpsych.prediction.workflow import ModelConfig, _run_permutations

    X, y, groups = _ridge_case(columns)
    blocks = {"Few": X.iloc[:, :2], "All": X}
    rng = np.random.default_rng(5)
    permuted = [rng.permutation(y) for _ in range(4)]
    cv = CVConfig(scheme=scheme, folds=4, repeats=2, inner_folds=3, tune=tune, seed=2)
    model = ModelConfig(estimator="linear", parameters=parameters)
    used_groups = groups if scheme == "group" else None
    fast = _run_permutations(blocks, permuted, "regression", cv, model, used_groups)
    slow = _run_permutations(blocks, permuted, "regression", cv, model, used_groups, fast=False)
    for quick, full in zip(fast, slow):
        assert list(quick.model) == list(full.model)
        assert list(quick["repeat"]) == list(full["repeat"])
        metrics = [column for column in full if column not in {"model", "repeat"}]
        np.testing.assert_allclose(quick[metrics], full[metrics], atol=1e-10)


def _grouped_increment_case(effect):
    rng = np.random.default_rng(11)
    groups = np.repeat(np.arange(30), 5)
    n = len(groups)
    x = rng.normal(size=n)
    extra = 0.5 * x[:, None] + rng.normal(size=(n, 6))
    y = x + effect * extra[:, 0] + rng.normal(size=30)[groups] * 0.5 + rng.normal(size=n)
    reference = pd.DataFrame({"x": x})
    extras = pd.DataFrame(extra, columns=[f"e{i}" for i in range(6)])
    return reference, pd.concat([reference, extras], axis=1), extras, pd.Series(y), groups


def _grouped_run(blocks, y, groups, pair, task="regression"):
    from nlpsych.prediction.validation import CVConfig
    from nlpsych.prediction.workflow import ModelConfig, evaluate_prediction

    return evaluate_prediction(
        blocks,
        y,
        task=task,
        cv=CVConfig(scheme="group", folds=5, repeats=2, inner_folds=3, tune=True, seed=4),
        model=ModelConfig(estimator="linear"),
        groups=groups,
        n_permutations=49,
        permutation_scheme="group_level",
        exchangeability_confirmed=True,
        primary_comparison=pair,
    )


def test_grouped_designs_test_what_a_nested_predictor_set_adds():
    """Freedman–Lane runs where the corrected t-test cannot, and detects a real gain."""
    reference, both, _, y, groups = _grouped_increment_case(effect=1.0)
    result = _grouped_run(
        {"Ref": reference, "Ref + extra": both}, y, groups, ("Ref", "Ref + extra")
    )
    assert not result.tables["corrected_cv_comparisons"]["supported"].iloc[0]
    rows = result.tables["inference"].query("hypothesis_family == 'incremental_performance'")
    assert len(rows) == 1
    row = rows.iloc[0]
    assert row.scheme == "freedman_lane_group_level"
    assert row.observed > 0 and row.p_value == pytest.approx(1 / 50)
    assert len(result.tables["incremental_permutation_scores"]) == 49


def test_grouped_comparisons_without_nesting_explain_why_they_are_untested():
    reference, _, extras, y, groups = _grouped_increment_case(effect=1.0)
    result = _grouped_run({"Ref": reference, "Extra": extras}, y, groups, ("Ref", "Extra"))
    assert "incremental_permutation_scores" not in result.tables
    codes = {diagnostic.code for diagnostic in result.diagnostics}
    assert "incremental_test_unavailable" in codes
