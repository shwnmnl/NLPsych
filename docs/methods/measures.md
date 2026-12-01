# Measures methods

Measures covers scale scoring, internal consistency and exploratory factor analysis. It is
construct agnostic: item names and response coding come from the researcher, and no
instrument-specific interpretation is imposed. The ideas behind it are in
[Measurement](../concepts/measurement.md); the steps are in the [Measures guide](../guides/measures.md).

## Concepts

**Scoring** defines an observed composite. Reversing an item changes its numerical
direction; it does not establish that the item measures the same construct as the
others. Prorating replaces a missing-item contribution with the respondent's mean
over observed items. This can be inappropriate when missing responses systematically
differ from observed responses.

**Reliability coefficients** depend on the item set, population, coding, and model.
Alpha is not evidence of one dimension. Under a one-factor congeneric model, omega
allows unequal loadings and depends on the fit and error-independence assumptions
of that model. A high coefficient can coexist with construct redundancy, biased
measurement, or model misspecification.

**EFA** separates shared item variation from item-specific variation. Principal
components instead account for total variation. Accordingly, this implementation
labels parallel analysis and MAP as *component-retention aids*. Their output helps
inspect the data but does not itself determine the number of common factors.
Oblique rotation permits correlated factors; its pattern and structure loadings are
different tables. A loading display cutoff merely identifies items loading on more
than one factor under the selected rule; it is not an item-deletion recommendation.

## Methods reference

### Workflow choices

- **Scales as variables.** Applying a scoring specification registers the scale and its
  subscales as ordinary project variables; the applied preview must match both the current
  configuration and inputs. Applying again under the same name updates those variables and marks
  dependent analyses stale; a new name creates another scored variable from the same items. A
  scale cannot overwrite uploaded variables or outputs belonging to a different scale, and
  subscales removed during an edit are removed from the project when they belong to that
  specification.
- **Reliability inputs.** Internal consistency takes raw items, a saved scale, or one of its
  subscales. Saved specifications apply range validation and reverse coding before analysis;
  aggregation and prorating do not impute item responses. Results include raw alpha, corrected
  item-total correlations, alpha after deleting each item, item correlations, response
  distributions and missingness, with optional one-factor omega (refitted after each deletion on
  request) and its residual correlation matrix. A numerical omega does not demonstrate that a
  single factor describes the items.
- **EFA defaults.** Principal axis extraction and oblimin rotation are the defaults, because
  common variance and possibly correlated factors are common research objectives; Gaussian
  maximum likelihood, orthogonal rotations or no rotation are explicit choices. Pearson
  correlations are the default; Spearman, heterogeneous (polychoric/polyserial) and
  automatic matrices are explicit choices. The number of
  factors is never chosen automatically: the scree/parallel-analysis plot and MAP are aids for
  choosing candidate counts. Alternative solutions can be saved and compared on the same items
  and observations; the comparison (items, complete sample size, extraction, rotation, factor
  count, residual RMS) is descriptive, not a likelihood-ratio test.
- **Factor scores in prediction.** Regression and Bartlett factor scores are estimated from the
  full measurement-analysis sample, so they are never passed to cross-validated prediction as
  fixed columns. `nlpsych.prediction.factor_features.FactorFeatures` refits the selected Pearson
  EFA extraction, rotation and score rule on each training fold and transforms held-out rows with
  the training means, standard deviations and score coefficients. Missing rows yield missing
  features for a subsequent training-fitted imputer. Only Pearson EFA can feed prediction:
  Spearman and heterogeneous solutions are rejected pending a validated out-of-sample mapping
  of ranks and thresholds. Factor signs/order can vary across folds, so
  selecting a numbered subset does not identify the same named factor across folds; using all
  fitted factors avoids that claim. Scales with fixed, researcher-defined scoring rules have no
  such estimation requirement.

### Scoring rules

- Items must be numeric, finite when observed, and inside their declared inclusive
  range. Non-numeric categories require explicit recoding. Invalid responses stop
  analysis; there is no clipping or automatic category ordering.
- A reversed response is `minimum + maximum - response`, with per-item overrides.
- For a set of `k` items, allowed missing responses are
  `floor(k * max_missing_fraction)`, and the fraction must be in `[0, 1)`.
  The rule is applied separately to the parent scale and every subscale.
- Mean scoring averages observed items. Sum scoring totals observed items.
  Prorated sums equal `observed mean * k`. An unprorated partial sum receives a
  warning because the possible range varies with the number of observed items.
- All-missing rows never receive scores. The final affine transformation is
  `score * multiplier + offset`. A zero multiplier is rejected.
- No rounding, weighting, standardization, or latent missing-data model is implied.
  Preview results record the full specification and input hash; application stages
  all derived-variable changes so invalid subscale outputs cannot partially apply.

### Reliability

All reliability calculations use one listwise-complete cohort, including each
item-deletion estimate. This preserves the sample when comparing coefficients but
can induce selection bias when missingness is not ignorable. Item distributions and
missingness use all available responses. Constant complete-case items cause an
informative failure; an undefined coefficient is not replaced by zero.

For `k` items with sample covariance matrix `S`, raw alpha is
`k/(k-1) * (1 - trace(S)/(1' S 1))`. A corrected item-total correlation is the Pearson
correlation between an item and the sum of all other items. Alpha after deleting an
item applies the same formula to the remaining covariance matrix. At least two
items and three complete observations are required. These formulas use NumPy and
pandas sample covariance (`ddof=1`). See [Cronbach (1951)](https://doi.org/10.1007/BF02310555).

Omega fits a one-factor Gaussian maximum-likelihood model through
`statsmodels.multivariate.factor.Factor`. Correlation-scale loadings and uniquenesses
are converted back to raw-item units using each item's sample standard deviation.
For raw loadings `lambda` and residual variances `theta`, the coefficient is
`(sum(lambda))^2 / ((sum(lambda))^2 + sum(theta))`. It targets the unweighted raw-item
sum, equivalently its nonzero linear rescalings. It is not hierarchical omega, ordinal
omega, or a coefficient for a multidimensional composite. It assumes a suitable
congeneric model, independent item errors and observations, and the Gaussian ML
estimation model. See [Deng and Chan (2017)](https://doi.org/10.1177/0013164416658325)
and [Flora (2020)](https://doi.org/10.1177/2515245920951747) for distinctions among
model-based reliability coefficients and their interpretation.

At least three items and more complete observations than items are required for
omega. Three items give a just-identified one-factor model whose residual fit cannot
test unidimensionality. Nonconvergence, boundary solutions, and singular matrices
withhold omega and produce diagnostics. Item-deletion omega independently checks
the admissibility of every refitted model. Confidence intervals are not implemented.

### EFA estimators and correlations

The implementation wraps the existing
[statsmodels Factor API](https://www.statsmodels.org/stable/generated/statsmodels.multivariate.factor.Factor.html).
The upstream API is documented as experimental. NLPsych restricts its wrapper to
principal-axis extraction (`pa`), Gaussian maximum likelihood (`ml`), and documented
rotations tested upstream against established software. The default iteration limit
is 500 and tolerance is `1e-7`. PA convergence is checked by one communality-update
fixed-point residual because upstream PA does not return a convergence flag. ML uses
the optimizer's convergence result. Estimator warnings are retained as diagnostics.

Pearson uses sample correlations. Spearman applies average-tie ranks separately to
each item in the complete cohort and then computes Pearson correlations of those
ranks. Rank correlations are not represented as a Gaussian raw-item likelihood or a
latent ordinal model.

**Heterogeneous** correlations treat each item as continuous or ordinal (by default,
an item with 2–7 observed levels is ordinal) and combine Pearson correlations for
continuous pairs, polychoric correlations for ordinal pairs and polyserial
correlations for mixed pairs. NLPsych's own two-step estimator first sets each
ordinal item's thresholds from its marginal proportions, then estimates each pair's
latent correlation under bivariate normality. Sparse ordinal categories are flagged,
because they make threshold correlations unstable. If the assembled matrix is not
positive definite, it is adjusted to the nearest correlation matrix; both versions
and the size of the change (Frobenius norm) are recorded, with a warning. **Automatic**
uses the heterogeneous matrix when any selected item is ordinal and Pearson
otherwise; Pearson is the default.

Spearman and heterogeneous matrices support principal-axis extraction only;
Gaussian maximum likelihood requires Pearson correlations. Missingness uses explicit
listwise deletion. There is no pairwise deletion, mean imputation or automatic
redundant-item removal, and apart from the heterogeneous adjustment above no
correlation matrix is smoothed.

The correlation matrix must be positive definite with minimum eigenvalue above
`1e-8`; there must be more complete observations than items. At least three items
are required. Requested factor counts with negative model degrees of freedom
`((p-m)^2 - (p+m))/2` are rejected. This counting check is necessary, not a general
proof of model identification. Degenerate extractions fail informatively.

`oblimin` uses statsmodels' quartimin rotation (the zero-gamma oblimin member).
Varimax and quartimax are orthogonal; no rotation is also available. For one factor,
rotation has no effect. For pattern loadings `L` and rotation transform `T`, factor
correlations are `Phi = T' T`, structure loadings are `L Phi`, and reproduced
correlations are `L Phi L' + diag(uniqueness)`. Communalities are the diagonal of
`L Phi L'`, including the correlated-factor contributions. See the
[rotation API](https://www.statsmodels.org/stable/generated/statsmodels.multivariate.factor.FactorResults.rotate.html).

Nonpositive uniqueness, uniqueness above one, or nonconvergence is exposed in
Diagnostics. Loading and residual tables remain inspectable, but factor scores are
withheld. Off-diagonal RMS residual averages the squared upper-triangle residuals
and takes their square root. This is a descriptive correlation residual statistic;
it is not RMSEA or a universal model-fit pass/fail criterion.

### Factorability and retention diagnostics

- **KMO:** for ordinary correlations `r_ij` and inverse-matrix partial correlations
  `q_ij`, overall KMO is `sum(r_ij^2)/(sum(r_ij^2)+sum(q_ij^2))`, excluding diagonals.
  The same ratio by item gives item-level KMO. Undefined zero denominators return
  missing values. No universal adequacy label is applied.
- **Bartlett:** the sphericity statistic is
  `-(n-1-(2p+5)/6) log(det(R))`, with `p(p-1)/2` chi-square degrees of freedom.
  The approximate p-value assumes independent multivariate Gaussian observations.
  It is omitted for Spearman and heterogeneous correlations. Rejecting identity does not establish a
  factor count or substantive factor interpretation.
- **Parallel analysis:** independently permute each complete item column, preserving
  its empirical marginal distribution. Spearman uses the same midrank basis in
  observed and null matrices; heterogeneous analyses permute the threshold-based
  latent scores, which preserves each ordinal item's fitted marginal without
  re-estimating every pair's thresholds. Compare ordered full-correlation eigenvalues with
  their null quantile (default 95th percentile, 200 permutations, seed 42).
  Count only consecutive leading exceedances; zero is possible. Also display null
  mean eigenvalues. Runs are bounded to 20–2000 permutations. It assumes independent
  observations and is not a multilevel procedure. This is the component version of
  parallel analysis, not iterative principal-axis/common-factor parallel analysis.
  See [Horn (1965)](https://doi.org/10.1007/BF02289447).
- **MAP:** successively partial out leading principal components, standardize the
  residual covariance to correlations, and minimize the mean squared off-diagonal
  residual correlation. The zero-component solution is included, and steps with
  vanishing residual variances stop the computation. This implements the original
  squared-correlation MAP rather than the revised fourth-power criterion. See
  [Velicer (1976)](https://doi.org/10.1007/BF02293557).

### Factor scores, saving and provenance

Regression scoring uses `R^-1 L Phi`. Bartlett scoring uses
`Psi^-1 L (L' Psi^-1 L)^-1`. Both use the documented
[statsmodels score coefficient API](https://www.statsmodels.org/stable/generated/statsmodels.multivariate.factor.FactorResults.factor_score_params.html).
Raw items, complete-cohort midranks (Spearman) or threshold-based expected latent
scores for ordinal items (heterogeneous) are standardized with recorded means and
sample standard deviations (`ddof=1`) before applying coefficients. Source row order
and even nonunique indices are preserved, with missing scores for excluded rows.
Factor-score indeterminacy remains; different scoring rules need not agree.

Every result stores its selected input names, estimator, rotation, missingness rule,
retention settings, seed, scoring method, convergence diagnostics, input hash,
dependency versions, and numerical tables. UI-configured reverse coding is retained
as `settings.scoring_spec`. Saved analyses can coexist and inherit project staleness
tracking. The underlying statsmodels object is not required for reading or exporting
the result.

### Deliberate limits

CFA, modification indices, ordinal omega, multilevel factor models, and
likelihood-based candidate-model tests are not implemented. Polychoric and polyserial
correlations are available for exploratory factor analysis through NLPsych's own
two-step estimator (above). Its tests check that it recovers known latent
correlations in simulated data; it has not yet been compared numerically against
established software. Adding CFA or SEM requires an estimator decision, dependency
review, and numerical validation against established software; substituting a
fragile wrapper would obscure consequential assumptions.

Independent synthetic tests cover hand-checked scoring, missingness and prorating,
alpha and item-deletion formulas, congeneric population omega, PA/ML reference
agreement, orthogonal/oblique reconstruction, regression/Bartlett scoring,
Spearman midranks, seeded retention, duplicate row identities, singular matrices,
constant items, nonconvergence, and atomic project propagation.

## Python use

```python
from nlpsych.measures import ScaleSpec, score_scale, apply_scale
from nlpsych.project import ProjectState

spec = ScaleSpec(
    name="questionnaire_total",
    items=("q1", "q2", "q3", "q4"),
    minimum=1, maximum=5,
    reverse_items=("q2",),
    scoring="sum", max_missing_fraction=0.25, prorate=True,
    subscales={"first_part": ("q1", "q2")},
)
preview = score_scale(frame, spec)  # No project required
scores = preview.tables["scores"]
project = ProjectState()
project.load_dataset(frame)
apply_scale(project, spec)
```

```python
from nlpsych.measures import reliability
result = reliability(frame, spec=spec, omega=True, omega_if_deleted=False)
print(result.results["alpha"], result.results["omega_one_factor"])
```

```python
from nlpsych.measures import exploratory_factor_analysis, prepare_items
items = prepare_items(frame, spec)
solution = exploratory_factor_analysis(
    items, tuple(items), n_factors=1,
    correlation="pearson", extraction="pa", rotation="oblimin",
    score_method="regression", parallel_iterations=200, seed=42,
)
project.save_analysis(solution, "One-factor candidate")
```
