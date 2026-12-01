# How prediction works

Modeling asks how well predictors, including text representations, predict an outcome for people or responses the model never saw while it was fitted. These ideas decide whether a result means what it seems to mean.

## Prediction and validation

Training performance describes fit to observed outcomes. Held-out evaluation asks
about predictions for observations excluded from fitting. Preprocessing that learns
from all observations can leak information even when the final model is cross-validated.
This includes imputation, scaling, feature selection, PCA and learned factor scores.

Nested CV reserves outer test folds for evaluation while inner folds select settings.
Group-aware splits hold participants or other groups together. The appropriate split
depends on the generalization question: new reports from known participants and new
participants are different targets. Baselines make apparent improvements assessable.
An R squared, accuracy or association coefficient has no universal research value.

Repeating CV measures sensitivity to splits but does not create independent datasets, and an
all-data cross-validation estimate has no valid confidence interval. A protected test set
supports a bootstrap interval with the fitted model held fixed; that interval still excludes
the uncertainty of refitting the whole learning procedure. See [Modeling](../methods/modeling.md),
[Bengio and Grandvalet](https://www.jmlr.org/papers/v5/grandvalet04a.html) and
[Bates, Hastie and Tibshirani](https://doi.org/10.1080/01621459.2023.2197686).

## What the learning pipeline does in each fold

1. Construct the eligible cohort for the outcome and predictor set, preserving declared participant or grouping boundaries.
2. Create an outer training/evaluation split. The evaluation rows remain unavailable to every learned training operation.
3. Within outer training, fit missing-value handling, categorical encoding, scaling, feature selection, and PCA as applicable.
4. When tuning is enabled, use inner cross-validation inside outer training to select estimator and preprocessing settings (Cawley & Talbot, 2010).
5. Refit the selected pipeline on the complete outer-training partition, predict the held-out rows once, and retain identities, predictions, settings, and scores.
6. Rotate the outer fold for all-data CV. Repeats create new partitions and describe split sensitivity, but their scores remain statistically dependent.

> [!WARNING]
> **Information leakage.** If evaluation rows influence imputation, scaling, PCA, feature selection, tuning, or the choice of a reported model, held-out performance can be optimistically biased (Kapoor & Narayanan, 2023).

## Choose the metric before reading the result

For regression, MAE expresses average error in the outcome's units, while RMSE emphasizes larger errors and out-of-sample R² compares squared error with a reference. A negative held-out R² is possible. For classification, accuracy can conceal class imbalance; balanced accuracy, precision, recall, F1, ROC AUC, average precision, log loss, and calibration answer different questions.

> [!NOTE]
> **Primary metric.** Choose the main metric before looking for the most favorable result. Secondary metrics can add context, but should not silently replace the declared one.

## Permutation tests and multiple comparisons

A permutation test compares a statistic to rearrangements allowed by a null
hypothesis and exchangeability assumptions. Grouping for validation alone does not
determine which rearrangements are valid. Between-group label exchange and within-group
exchange test different structures. A test of whether a predictor set beats chance concerns
its total predictive signal; whether one set adds to another is a separate question, with its
own test (Freedman–Lane residual permutation; see [Modeling](../methods/modeling.md)).

Multiplicity correction applies to a stated family of hypotheses. Bonferroni and
Holm control familywise error under their assumptions; Benjamini-Hochberg targets
false discovery rate under its assumptions. A family may extend beyond one displayed
run. Selecting the most favorable analysis repeatedly and correcting only its final
table does not account for that broader search.

## Read statistical evidence at the level it tests

A performance estimate, a null-hypothesis test, and an uncertainty interval are not three versions of the same result. Held-out performance estimates prediction under the declared validation design. A permutation test asks whether that statistic is unusual under a particular null and exchangeability scheme. An interval describes uncertainty only for the quantity and resampling procedure it actually targets.

For a predictive-signal permutation test, the complete eligible evaluation and tuning procedure must be repeated after each permissible outcome rearrangement. Restricted shuffling is required when observations are exchangeable only within groups or blocks (Ojala & Garriga, 2010; Winkler et al., 2014). Evidence that an embeddings model predicts above its null is not automatically evidence that it improves on a covariate model; incremental claims require the matched predictor-block comparison that targets that difference.

<!-- figure: predictive-inference -->

- Repeated cross-validation changes partitions; it does not create independent datasets.
- A Monte Carlo permutation p value uses the +1 correction and is never reported as zero.
- Intervals based on already generated out-of-fold predictions are conditional on those predictions and omit training and selection uncertainty.
- Testing many outcomes, metrics, predictor sets, or saved runs creates a broader multiplicity problem than the rows visible in one result.

> [!WARNING]
> **Interval boundary.** Ordinary cross-validation errors are dependent because training sets overlap. Resampling already-generated out-of-fold predictions is therefore conditional and is not a generally calibrated confidence interval for the entire learning procedure (Bengio & Grandvalet, 2004; Bates, Hastie, & Tibshirani, 2024).

## References and further reading

- [Modeling methods](../methods/modeling.md)
- [Cawley & Talbot (2010): tuning and selection bias](https://www.jmlr.org/papers/v11/cawley10a.html)
- [Kapoor & Narayanan (2023): information leakage](https://doi.org/10.1016/j.patter.2023.100804)
- [Ojala & Garriga (2010): predictive permutation tests](https://www.jmlr.org/papers/v11/ojala10a.html)
- [Winkler et al. (2014): restricted exchangeability](https://doi.org/10.1016/j.neuroimage.2014.01.060)
- [Bengio & Grandvalet (2004): CV variance](https://www.jmlr.org/papers/v5/grandvalet04a.html)
- [Freedman & Lane (1983): residual permutation](https://doi.org/10.1080/07350015.1983.10509354)
- [Bates, Hastie, & Tibshirani (2024): what CV estimates](https://doi.org/10.1080/01621459.2023.2197686)
- [Benjamini & Hochberg (1995): false discovery rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
