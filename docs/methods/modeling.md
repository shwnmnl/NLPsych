# Modeling methods and validation

`nlpsych.prediction` asks how well named predictor sets predict an outcome for observations they
were not fitted to. There are two evaluation types:

- **All-data cross-validation** (`evaluate_prediction`): every observation is held out once per
  repeat. It uses all the data, but its estimate has no valid confidence interval.
- **A protected test set** (`evaluate_prediction_holdout`): a development partition is used for
  every choice, then the frozen model is evaluated once on the test rows.

The ideas behind both are in [How prediction works](../concepts/prediction.md).

## Inputs and defaults

`evaluate_prediction({name: dataframe}, outcome, ...)` takes 1–12 distinctly named predictor sets
and requires identical, unique row identities across all predictor sets and the outcome.
Missing/nonfinite outcomes are removed once for all models. Numeric infinities become missing
predictors. Median imputation, numeric scaling, categorical most-frequent imputation and dense
one-hot encoding are fitted inside training partitions. Categories absent from training are
encoded as all zeroes. All-missing numeric training features become zero after imputation.
Inspect the original Data audit before modeling.

`ModelConfig()` uses Ridge regression or logistic classification, with numeric
scaling. Random forests, Lasso regression and nonprobabilistic linear SVC are also
available. PCA and univariate K-best selection are optional pipeline steps. PCA
uses full SVD; K-best uses the task-specific F statistic or mutual information. Selection
precedes PCA. Invalid component counts fail instead of being silently changed.

Saved predictor definitions select study variables, questionnaire scores, text
lengths, saved representations, and combinations. Embeddings from multiple text
sources are explicitly averaged within each original data row. Saved Pearson EFA
scores select their raw items and refit the same factor estimator within every
training partition through `FactorFeatures`; full-sample fitted factor scores are
never passed directly as predictors. Spearman factor predictors require an
out-of-sample ranking convention and are currently rejected explicitly.

## Validation and tuning

`CVConfig()` defaults to five outer folds repeated five times, three inner folds, tuning on, and
seed 42 (2–20 outer folds, 1–20 repeats and 2–10 inner folds are allowed). The schemes are
ordinary, stratified, grouped and stratified-grouped K-fold. The interface recommends
stratification for classification and a grouped scheme when users select a group. The
recommendation does not establish the study design.

Ordinary and stratified folds use scikit-learn splitters. Grouped folds randomly
partition whole group IDs; group counts, rather than observation counts, are
balanced. Stratified grouped folds use `StratifiedGroupKFold`. Repetitions increment
the seed. Every predictor set and dummy baseline receives identical outer splits.
Regression requires two held-out observations per fold. Training folds must contain
every outcome class. Invalid fold/group/class counts fail with a specific message.

Tuning runs inside each outer training partition, including fold-local preprocessing. Inner
folds preserve the chosen grouping and stratification scheme; the inner seed is the outer seed +
1000 + the outer fold index. The default search spaces are deliberately wide, because with
sentence embeddings the number of features is often close to the number of observations and the
useful amount of shrinkage can be orders of magnitude larger than library defaults:

| Estimator | Default grid |
|---|---|
| Ridge regression | α from 10⁻² to 10⁶ in half-decade steps (17 values) |
| Logistic classification | C from 10⁻⁶ to 10² in half-decade steps (17 values) |
| Lasso regression | α from 10⁻⁴ to 10¹ in half-decade steps (11 values) |
| Random forest | maximum depth {unlimited, 5} × minimum leaf size {1, 5} |

User-supplied grid entries override or extend these, up to 40 candidates per model. Two linear
cases use path searches that give the same answer as a grid search at a fraction of the cost:
Ridge regression on independent observations uses efficient leave-one-out (`RidgeCV`), and
logistic regression uses `LogisticRegressionCV` over the same inner folds. Grouped data never
use leave-one-out, because one participant's other responses would inform the choice of penalty.
Everything else uses `GridSearchCV`. The resolved grid, tuning metric, inner seeds and selected
parameters are recorded, and a selected value at the edge of its grid is flagged.

There is no final full-data deployment model implied by an evaluation result.

## The protected test set

`evaluate_prediction_holdout` reserves a test partition (by default 20% of observations,
0.10–0.50 allowed, never splitting a group) or uses an explicitly supplied one. Preprocessing,
selection and tuning see development rows only. The frozen model is then evaluated once on the
test rows. Test membership is recorded so that replay re-evaluates exactly the same rows, and a
result can record that the test set was reused.

## Metrics

Regression: R squared is `1 - SSE/SST`; MSE is average squared error; RMSE is its
square root; MAE is average absolute error. Pearson and Spearman summarize observed
versus predicted association, not agreement or calibration. Constant predictions
produce missing correlations, rather than a fabricated zero.

Classification: accuracy, balanced accuracy, macro and weighted F1, macro precision
and recall, and binary precision/sensitivity/specificity. Binary positive class is
explicit. Macro quantities weight recorded classes equally; weighted F1 uses class
frequency. F1/macro precision/recall use zero for undefined per-class divisions,
following the configured sklearn convention; binary sensitivity/specificity remain
missing if their conditioning class is absent.

Probabilistic classifiers additionally report binary ROC AUC or multiclass
one-vs-rest macro AUC, binary or macro average precision, log loss, Brier score and
ten-bin expected calibration error (ECE). Average precision is the stepwise
precision-recall area summary, not trapezoidal PR integration. Binary Brier averages
`(p_positive - y)^2` (range 0–1); multiclass Brier averages the sum of squared errors
against one-hot outcomes (range 0–2). ECE uses equal-width positive-class bins for
binary data and top-label confidence/correctness for multiclass data; it is sensitive
to sample size and bins. Linear SVC does not supply probabilities in this workflow,
so probability/discrimination summaries are unavailable for that estimator.

Within each repetition, metrics pool all outer held-out predictions. The main table
averages these repetition metrics. Fold tables are descriptive. Confusion matrices
and calibration use probabilities averaged across repetitions (or mean regression
predictions / modal nonprobabilistic class). Consequently those aggregate prediction
summaries need not equal the mean of repetition metrics.

## Baselines, comparisons and intervals

Mean and median regression dummies, or majority-class and seeded stratified
classification dummies, learn only from the same outer training rows. Paired
differences use shared splits. Their repetition range describes split sensitivity;
it is not a confidence interval based on independent folds.

**All-data cross-validation has no valid confidence interval.** Its estimate refers to models fitted
on many overlapping training sets, and no generally unbiased variance estimator exists from the
folds alone ([Bengio and Grandvalet, 2004](https://www.jmlr.org/papers/v5/grandvalet04a.html);
[Bates, Hastie and Tibshirani, 2024](https://doi.org/10.1080/01621459.2023.2197686)). The
interface therefore offers no interval for it; the spread across repeats is shown descriptively.
(The package function still accepts `bootstrap_iterations`, which resamples the out-of-fold
predictions with the models held fixed. Those intervals are conditional on the fitted models and
exclude training and model-selection uncertainty.)

**A protected test set supports a bootstrap interval** when its cases are independent: test rows
are resampled with the fitted model held fixed. The interval describes uncertainty from the
finite test sample, not from refitting the model.

**Comparing two predictor sets.** For ordinary or stratified repeated K-fold designs, the primary
comparison uses the Nadeau–Bengio corrected resampled t test in the Bouckaert–Frank repeated
K-fold formulation. Grouped designs, where that correction does not apply, use a permutation
test instead (below).

## Permutation tests and multiplicity

Permutation inference is off by default. Users must confirm one of four recorded
exchangeability assumptions:

- **Unrestricted:** all observation-level outcome labels are exchangeable under the null.
- **Group-level:** groups are independent and exchangeable; each group's outcomes move together
  as a block to another group with the same number of rows, so repeated measures keep their
  within-group pattern.
- **Within groups:** outcome labels are exchangeable within each group; group membership is held
  fixed.
- **Within blocks:** outcome labels are exchangeable within each specified block; block
  membership is held fixed.

These operators do not implement general multilevel exchangeability trees.

**Does a predictor set predict better than chance?** Each permuted outcome reruns the full
validation and tuning algorithm with the same seed schedule; stratification follows the permuted
outcome. To keep the cost at one cross-validation run per permutation, the test statistic is the
score of the first repeat, computed identically for the observed and permuted outcomes; the
reported estimate still averages all repeats. On a protected test set, test labels are shuffled
against the frozen model's predictions. The one-sided Monte Carlo p-value is
`(1 + as-or-more-extreme null scores)/(1 + requested permutations)`, with the direction determined
by the metric. Nonfinite null scores withhold inference.

**Does one predictor set add to another?** When the corrected t test is unavailable, a
Freedman–Lane permutation test asks whether a candidate set predicts beyond a reference set that
it contains. The reference predictors are fitted to all rows; their residuals are permuted under
the declared scheme (whole groups for repeated measures) and added back to the fitted values.
Under the null that the extra predictors add nothing, these outcomes keep the reference
predictors' relationship with the outcome while breaking any further one. Both sets are rerun with
the full cross-validation pipeline on every permuted outcome, and the statistic is the
first-repeat score difference. The test needs a continuous outcome and a candidate that contains
all of the reference's predictors; otherwise the two sets are compared descriptively. See
[Freedman and Lane (1983)](https://doi.org/10.1080/07350015.1983.10509354).

Bonferroni, Holm and Benjamini-Hochberg adjust the explicitly named family consisting
of selected predictor sets for one outcome in the current run. Separate saved runs
are never silently combined into a family. If a scientific family spans outcomes
or repeated searches, the researcher must define and correct that wider family.
See [Winkler et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4010955/) for why
exchangeability assumptions determine permissible rearrangements.

## Implementation and reporting

The numerical tests compare metrics against hand calculations and sklearn, verify
group separation and paired splits, check seeded permutation reproducibility and
training-only preprocessing, and exercise actual nested fits on synthetic data.
Reference implementation: [scikit-learn validation](https://scikit-learn.org/stable/modules/cross_validation.html)
and [metrics documentation](https://scikit-learn.org/stable/modules/model_evaluation.html).

Report the outcome coding, observation/group counts, predictor definitions,
representation provenance, estimator, preprocessing, outer/inner folds, repeats,
seeds, tuning space, primary metric, baseline values, evaluation type, interval method (if
any), exchangeability scheme and multiplicity family. Each result page also offers a methods
paragraph that states these choices. Avoid universal performance labels.
