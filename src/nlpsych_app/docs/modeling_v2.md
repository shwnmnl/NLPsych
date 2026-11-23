# Modeling methods and validation

The additive `nlpsych.prediction` API implements the guided Modeling workspace. The
interface leads from outcome to predictors to validation, shows a preflight summary,
and then runs all selected predictor sets and automatic baselines on shared splits.
Named reusable predictor sets and lower-level options remain under Advanced.

## Inputs and defaults

`evaluate_prediction({name: dataframe}, outcome, ...)` requires identical, unique
row identities across all predictor sets and the outcome. Missing/nonfinite outcomes
are removed once for all models. Numeric infinities become missing predictors.
Median imputation, numeric scaling, categorical most-frequent imputation and dense
one-hot encoding are fitted inside training partitions. Categories absent from
training are encoded as all zeroes. All-missing numeric training features become
zero after imputation. Inspect the original Data audit before modeling.

`ModelConfig()` uses Ridge regression or logistic classification, with numeric
scaling. Random forests, Lasso regression and nonprobabilistic linear SVC are also
available. PCA and univariate K-best selection are optional pipeline steps. PCA
uses full SVD; K-best uses the task-specific F statistic. Selection precedes PCA.
Invalid component counts fail instead of being silently changed.

Saved predictor definitions select study variables, questionnaire scores, text
lengths, saved representations, and combinations. Embeddings from multiple text
sources are explicitly averaged within each original data row. Saved Pearson EFA
scores select their raw items and refit the same factor estimator within every
training partition through `FactorFeatures`; full-sample fitted factor scores are
never passed directly as predictors. Spearman factor predictors require an
out-of-sample ranking convention and are currently rejected explicitly.

## Validation and tuning

`CVConfig()` defaults to five shuffled K folds, one repetition, seed 42, and no
tuning. Before running, the UI reports the detected task, usable observations,
class and group counts, the maximum valid fold count, the selected fold count, and
an estimated number of fits. It recommends stratification for classification and a
grouped scheme when users select a group. The recommendation does not establish the
study design.

Ordinary and stratified folds use scikit-learn splitters. Grouped folds randomly
partition whole group IDs; group counts, rather than observation counts, are
balanced. Stratified grouped folds use `StratifiedGroupKFold`. Repetitions increment
the seed. Every predictor set and dummy baseline receives identical outer splits.
Regression requires two held-out observations per fold. Training folds must contain
every outcome class. The interface reduces a plainly impossible requested fold count
when a safe lower count exists and explains that adjustment before fitting. Remaining
invalid fold, group, or class configurations fail with a specific message.

With tuning enabled, `GridSearchCV` runs inside each outer training partition,
including fold-local preprocessing. Inner folds preserve the chosen grouping and
stratification scheme. Inner seed is outer seed + 1000 + outer fold index. Search
spaces are limited to 40 candidates. Defaults are alpha or C in {0.1, 1, 10}, or
forest maximum depth in {unlimited, 5} crossed with minimum leaf size in {1, 5}.
The resolved grid, tuning metric, inner seeds and selected parameters are recorded.

There is no final full-data deployment model implied by an evaluation result.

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

## Baselines, comparison and uncertainty

Mean and median regression dummies, or majority-class and seeded stratified
classification dummies, learn only from the same outer training rows. Paired
differences use shared splits. Their repetition range describes split sensitivity;
it is not a confidence interval based on independent folds.

Optional percentile bootstrap intervals resample the aggregated out-of-fold
prediction rows, or whole supplied groups, using common draws across competing
models. These are **conditional on already-fitted predictions**: models and tuning
are not refit, and the intervals exclude training/model-selection uncertainty.
They should not be interpreted as complete uncertainty about population predictive
performance. Paired intervals use the same bootstrap units. Classification draws
missing a recorded class are counted as invalid; valid counts are reported and
fewer than 20 valid draws withhold the interval. A full refit bootstrap or a dedicated
external test sample addresses a different uncertainty target and is not implemented.

The lack of a generally unbiased variance estimator from K-fold observations alone
is explained by [Bengio and Grandvalet (2004)](https://www.jmlr.org/papers/v5/grandvalet04a.html).

## Permutation and multiplicity

Permutation inference is off by default. The interface warns that the selected
scheme must match the dependence structure and records one of four exchangeability
assumptions: observation-level unrestricted labels; constant group labels exchanged
between groups; labels exchanged within groups; or labels exchanged within blocks.
Constant-within-group outcomes cannot undergo a within-group test.
Group-level permutation here is label permutation, not arbitrary repeated-trajectory
exchange. These operators do not implement nuisance-residual permutation or general
multilevel exchangeability trees.

Each permuted dataset reruns the full validation/tuning algorithm with the same seed
schedule; stratification follows the permuted outcome. The one-sided Monte Carlo
p-value is `(1 + as-or-more-extreme null scores)/(1 + requested permutations)` with
the direction determined by the metric. Nonfinite null scores withhold inference.
The test concerns total predictive signal under the selected null, not the unique
effect of one feature conditional on all others. Paired metric improvements alone
do not constitute a permutation test of incremental signal.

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
seeds, tuning space, primary metric, baseline values, exact interval method,
exchangeability scheme and multiplicity family. Avoid universal performance labels.
