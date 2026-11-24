"""Known-answer checks for predictive modeling with the default settings.

The data mimic the typical NLPsych case: sentence embeddings, where the number of features
is close to the number of observations and the features are strongly correlated. A planted linear signal must be recovered, and an
outcome unrelated to the features must not look predictable.
"""

import numpy as np
import pandas as pd

from nlpsych.prediction import (
    CVConfig,
    ModelConfig,
    evaluate_prediction,
    evaluate_prediction_holdout,
)

N, P = 240, 200


def embedding_like(seed=0, signal=True, classification=False):
    """Features with the correlated, low-rank structure typical of sentence embeddings.

    Ten latent dimensions drive all 200 features (plus feature-level noise); the outcome
    depends on the latent dimensions with a 1:1 signal-to-noise ratio, so a well-tuned
    linear model can reach an out-of-sample R² of roughly 0.4.
    """
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(N, 10))
    loadings = rng.normal(size=(10, P))
    features = latent @ loadings + rng.normal(scale=2.0, size=(N, P))
    X = pd.DataFrame(features, columns=[f"e{i}" for i in range(P)])
    signal_part = latent @ rng.normal(size=10) if signal else np.zeros(N)
    signal_part = signal_part / (signal_part.std() or 1)
    y = signal_part + rng.normal(size=N)
    if classification:
        y = (y > np.median(y)).astype(int)
    return {"embedding": X}, pd.Series(y, name="outcome")


def primary(result, metric):
    metrics = result.tables["metrics"].set_index("model")
    return float(metrics.loc["embedding", metric])


def test_default_settings_recover_a_planted_signal_in_embedding_sized_data():
    blocks, y = embedding_like()
    result = evaluate_prediction(blocks, y)
    assert primary(result, "r2") > 0.25


def test_default_settings_do_not_find_signal_in_an_unrelated_outcome():
    blocks, y = embedding_like(signal=False)
    r2 = primary(evaluate_prediction(blocks, y), "r2")
    # Tuned shrinkage should pull predictions toward the mean: close to zero, never a large
    # negative R² from an under-regularized fit.
    assert -0.1 < r2 < 0.05


def test_default_classification_recovers_a_planted_signal():
    blocks, y = embedding_like(classification=True)
    result = evaluate_prediction(blocks, y)
    assert primary(result, "balanced_accuracy") > 0.65


def test_default_holdout_recovers_a_planted_signal_on_the_protected_test_set():
    # A single 48-row test set is noisy (one seed gives R² near 0 while its development CV
    # gives 0.35), so check the average over a few independent datasets.
    scores = [
        primary(evaluate_prediction_holdout(*embedding_like(seed=seed)), "r2") for seed in (1, 2, 3)
    ]
    assert np.mean(scores) > 0.25


def test_permutation_test_rejects_for_a_planted_signal():
    blocks, y = embedding_like()
    result = evaluate_prediction(
        blocks,
        y,
        n_permutations=19,
        permutation_scheme="unrestricted",
        exchangeability_confirmed=True,
    )
    inference = result.tables["inference"].set_index("model")
    # With 19 permutations the smallest attainable p-value is 1/20.
    assert inference.loc["embedding", "p_value"] == 0.05


def test_selected_penalty_at_the_edge_of_the_grid_is_reported():
    blocks, y = embedding_like(signal=False)
    narrow = ModelConfig(parameter_grid={"model__alpha": [0.01, 0.1]})
    result = evaluate_prediction(blocks, y, cv=CVConfig(tune=True), model=narrow)
    codes = {diagnostic.code for diagnostic in result.diagnostics}
    assert "tuning_at_grid_edge" in codes
