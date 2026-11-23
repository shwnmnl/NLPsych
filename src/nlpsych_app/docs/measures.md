# Measures: user guide, concepts and methods

## User guide

The Measures workspace supports scale scoring and exploratory factor analysis. It is
construct agnostic: item names and response coding come from the researcher, and no
instrument-specific interpretation is imposed. Reliability functions remain in the
Python API and methods reference, but are not a separate app workflow: users who
need them should state the score, population, coding, and measurement model that make
the coefficient relevant.

### Build and reuse questionnaire scores

1. Choose a detected item family or select numeric items manually.
2. Give the scale an output variable name. Declare each item's response minimum,
   maximum, and reversal status in the item editor.
3. Choose sum or mean scoring. In Guided view, add subscales with named item
   selectors. Full controls also expose allowable missingness, sum prorating, final
   transformations, and direct JSON editing. The JSON field includes a ghost example
   such as `{"first_part": ["q1", "q2"]}`.
4. Select **Compute scores**. NLPsych validates every item and immediately registers
   the scale and subscales as working-data variables. Inspect individual scores,
   their distribution, and any row-level range or missingness messages on the same page.
5. Use **Save to report** when the scoring result should appear in project reports.
   Remove unwanted score variables from the collapsed management area; the scoring
   specification remains available so they can be recomputed.

Select an existing specification to edit it. Applying with the same name updates
its variables and marks dependent analyses stale. Changing the name creates another
scored variable from the same items. A scale cannot overwrite uploaded variables or
outputs belonging to a different scale. Subscales removed during an edit are removed
from the project when they belong to that specification.

Export the scoring JSON, scores, or dataset with scores from the result area.
Specifications remain available in the project independently of saved result cards;
the combined action records the scored variables, tables, and actual settings.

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
preview = score_scale(frame, spec)  # No project or Streamlit required
scores = preview.tables["scores"]
project = ProjectState()
project.load_dataset(frame)
apply_scale(project, spec)
```

### Exploratory factors

Select items and confirm their coding first. The page begins with assessment rather
than asking for a final factor count: inspect factorability, the observed eigenvalue
scree, parallel analysis, and MAP suggestions. These are aids for identifying
plausible candidate dimensions; they do not make the substantive decision.

Then fit an explicitly named candidate. Principal axis and oblimin are defaults
because common variance and potentially correlated factors are common research
objectives. Advanced controls expose Gaussian maximum likelihood, orthogonal or no
rotation, correlation choice, scoring, and retention simulation settings. Save
alternative configurations independently. Their summary table retains
items, complete sample size, extraction, rotation, factor count, and residual RMS.
Compare solutions on the same items and observations, with attention to factor sign
and order indeterminacy. The comparison is descriptive; it is not a likelihood-ratio
test or a guarantee that the solution with the smallest residual is scientifically
preferable.

Regression and Bartlett factor scores are optional. Valid scores enter working data
automatically with the recorded prefix and can be removed from a collapsed management
area. Missing input rows retain missing factor scores.
Scores are estimated from the full measurement-analysis sample; using them for
predictive cross-validation requires refitting the factor analysis inside every
training fold. Scales with fixed, researcher-defined scoring rules do not have this
estimation requirement.

For predictive pipelines, `nlpsych.prediction.factor_features.FactorFeatures` refits
the selected Pearson EFA extraction, rotation, and score rule on each training fold.
It transforms held-out rows using the fitted training means, standard deviations,
and score coefficients. Missing rows yield missing features for a subsequent
training-fitted imputer. Spearman factor predictors are explicitly rejected pending
validation of an out-of-sample training-rank mapping. Factor signs/order can vary
across folds; selecting a numbered subset does not identify the same named factor
across folds. Using all fitted factors avoids that subset-correspondence claim.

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

Automatic mode classifies variables with two through seven observed levels as
ordinal and variables with more levels as continuous. It uses two-step polychoric
correlations between ordinal items, polyserial correlations between ordinal and
continuous items, and Pearson correlations between continuous items. Binary items
are ordinal in this workflow. The inferred types are shown after assessment and can
be overridden in Full controls. This follows the heterogeneous-correlation design
documented for R's [`polycor::hetcor`](https://search.r-project.org/CRAN/refmans/polycor/html/hetcor.html),
while using NLPsych's own bounded latent-threshold estimator.

If the assembled heterogeneous matrix is not positive definite, NLPsych retains the
raw matrix, records the adjustment magnitude, and uses the nearest correlation matrix
for extraction. Principal-axis extraction is used for heterogeneous matrices. Row-level
factor scores represent ordinal categories by their expected values on the fitted
latent-normal intervals. These estimates depend on latent-normal and threshold
assumptions and should be interpreted accordingly.

Pearson uses sample correlations. Spearman applies average-tie ranks separately to
each item in the complete cohort and then computes Pearson correlations of those
ranks. Only principal-axis extraction is available for Spearman and heterogeneous
matrices. Missingness uses explicit listwise deletion. There is no pairwise deletion,
mean imputation, or automatic redundant-item removal.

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

Nonpositive uniqueness, uniqueness above one, or nonconvergence is exposed in the
result's technical details. Loading and residual tables remain inspectable, but
factor scores are withheld. Off-diagonal RMS residual averages the squared upper-triangle residuals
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
  observed and null matrices. Compare ordered full-correlation eigenvalues with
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
Raw items or complete-cohort midranks are standardized with recorded means and
sample standard deviations (`ddof=1`) before applying coefficients. Source row order
and even nonunique indices are preserved, with missing scores for excluded rows.
Factor-score indeterminacy remains; different scoring rules need not agree.

Every result stores its selected input names, estimator, rotation, missingness rule,
retention settings, seed, scoring method, convergence diagnostics, input hash,
dependency versions, and numerical tables. UI-configured reverse coding is retained
as `settings.scoring_spec`. Saved results can coexist and inherit project staleness
tracking. The underlying statsmodels object is not required for reading or exporting
the result. The package functions import no Streamlit code.

### Deliberate limits

CFA, modification indices, ordinal omega, multilevel factor models, joint
maximum-likelihood threshold estimation, and likelihood-based candidate-model tests
are not implemented. Mixed correlations use a bounded two-step latent-threshold
estimator and expose inferred types, pair methods, sparse-category warnings, the raw
matrix, and any positive-definite adjustment. This does not turn the exploratory
workflow into a general ordinal SEM engine.

Independent synthetic tests cover hand-checked scoring, missingness and prorating,
alpha and item-deletion formulas, congeneric population omega, PA/ML reference
agreement, orthogonal/oblique reconstruction, regression/Bartlett scoring,
Spearman midranks, mixed continuous/ordinal/binary correlations, seeded retention, duplicate row identities, singular matrices,
constant items, nonconvergence, and atomic project propagation.
