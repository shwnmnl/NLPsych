import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from nlpsych.measures import ScaleSpec, exploratory_factor_analysis
from nlpsych.prediction.factor_features import FactorFeatures


@pytest.fixture
def questionnaire():
    rng = np.random.default_rng(86)
    factors = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], size=260)
    loadings = np.array([[0.8, 0], [0.9, 0], [0.7, 0.1], [0, 0.8], [0.1, 0.7], [0, 0.9]])
    values = factors @ loadings.T + rng.normal(size=(260, 6)) * 0.5
    return pd.DataFrame(values, columns=list("abcdef"))


def test_factor_transformer_uses_training_estimate_and_is_cloneable(questionnaire):
    settings = {
        "n_factors": 2,
        "extraction": "pa",
        "rotation": "oblimin",
        "score_method": "regression",
        "parallel_iterations": 1000,
        "correlation": "pearson",
    }
    transformer = FactorFeatures(items=tuple(questionnaire), settings=settings)
    copied = clone(transformer)
    train, heldout = questionnaire.iloc[:200], questionnaire.iloc[200:]
    copied.fit(train)
    reference = exploratory_factor_analysis(
        train, tuple(train), n_factors=2, extraction="pa", rotation="oblimin", parallel_iterations=0
    )
    np.testing.assert_allclose(copied.transform(train), reference.tables["factor_scores"])
    expected = (
        (heldout.to_numpy() - train.mean().to_numpy()) / train.std(ddof=1).to_numpy()
    ) @ reference.tables["score_coefficients"].to_numpy()
    np.testing.assert_allclose(copied.transform(heldout), expected)
    before = (copied.mean_.copy(), copied.scale_.copy(), copied.coefficients_.copy())
    copied.transform(heldout * 100 + 70)
    for original, current in zip(before, (copied.mean_, copied.scale_, copied.coefficients_)):
        np.testing.assert_array_equal(original, current)
    assert copied.fit_settings_["parallel_iterations"] == 0
    assert settings["parallel_iterations"] == 1000
    assert copied.get_feature_names_out().tolist() == ["factor_1", "factor_2"]


def test_ml_bartlett_and_partial_missing_rows(questionnaire):
    transform = FactorFeatures(
        settings={
            "n_factors": 2,
            "extraction": "ml",
            "rotation": "varimax",
            "score_method": "bartlett",
        }
    )
    train = questionnaire.iloc[:200].copy()
    train.iloc[4, 2] = np.nan
    transform.fit(train)
    heldout = questionnaire.iloc[200:].copy()
    heldout.iloc[0, 1] = np.nan
    output = transform.transform(heldout)
    assert transform.n_complete_training_ == 199
    assert np.isnan(output[0]).all()
    assert np.isfinite(output[1:]).all()
    assert transform.fit_settings_["extraction"] == "ml"
    assert transform.fit_settings_["score_method"] == "bartlett"


def test_predictive_factors_apply_recorded_item_reversals(questionnaire):
    spec = ScaleSpec("total", tuple(questionnaire), minimum=-10, maximum=10, reverse_items=("b",))
    settings = {"n_factors": 2, "scoring_spec": spec.to_dict()}
    transform = FactorFeatures(settings=settings).fit(questionnaire.iloc[:200])
    expected_means = questionnaire.iloc[:200].mean()
    expected_means.b *= -1
    np.testing.assert_allclose(transform.mean_, expected_means)
    with pytest.raises(ValueError, match="outside"):
        transform.transform(questionnaire.iloc[200:] + 100)


def test_factor_transformer_in_column_transformer_pipeline(questionnaire):
    blocks = ColumnTransformer(
        [("factors", FactorFeatures(settings={"n_factors": 2}), list(questionnaire))]
    )
    pipeline = make_pipeline(blocks, SimpleImputer(), Ridge())
    outcome = questionnaire.a * 0.4 + questionnaire.f * 0.6
    pipeline.fit(questionnaire.iloc[:200], outcome.iloc[:200])
    assert np.isfinite(pipeline.predict(questionnaire.iloc[200:])).all()
    assert blocks.get_feature_names_out().tolist() == ["factors__factor_1", "factors__factor_2"]


def test_invalid_or_unsupported_predictive_factors_are_explicit(questionnaire):
    with pytest.raises(ValueError, match="training-only"):
        FactorFeatures(settings={"correlation": "spearman"}).fit(questionnaire)
    with pytest.raises(ValueError, match="explicit"):
        FactorFeatures(settings={"score_method": "none"}).fit(questionnaire)
    with pytest.raises(ValueError, match="distinct fitted"):
        FactorFeatures(settings={"n_factors": 2}, factors=("factor_8",)).fit(questionnaire)
    with pytest.raises(ValueError, match="explicit raw item"):
        FactorFeatures().fit(questionnaire.to_numpy())


def test_array_input_and_selected_factor_features(questionnaire):
    transform = FactorFeatures(
        items=tuple(questionnaire), settings={"n_factors": 2}, factors=("factor_2",)
    )
    transform.fit(questionnaire.to_numpy())
    output = transform.transform(questionnaire.to_numpy())
    assert output.shape == (260, 1)
    assert transform.get_feature_names_out().tolist() == ["factor_2"]
