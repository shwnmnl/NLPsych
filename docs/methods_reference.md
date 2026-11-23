# Methods reference

The references below state computations, libraries, defaults, assumptions, limitations
and reporting details. They are separate from the practical [User guide](user_guide.md)
and accessible [Concepts](concepts.md).

| Analysis | Implementation and complete methods |
|---|---|
| Dataset audit and basic text counts | `nlpsych.data`; [audit and heuristic definitions](v2_audit.md) |
| Numeric summaries, KDE, correlations and OLS confidence bands | `nlpsych.data.exploration`; definitions below |
| Questionnaire scales, reliability and EFA | `nlpsych.measures`; [Measures methods](measures.md) |
| Token handling, PCA, reducer diagnostics and representation comparison | `nlpsych.language`; [Language methods](language.md) |
| Topic and cluster diagnostics, bootstrap matching and sensitivity | `nlpsych.structure`; [Structure methods](structure.md) |
| Predictive models, baselines, folds, tuning, metrics, permutations and intervals | `nlpsych.prediction`; [Modeling methods](modeling_v2.md) |
| Structured reporting, manifests and replay | `nlpsych.reporting`; [Reporting methods](reporting.md) |
| Preserved V1 scientific functions | Existing flat `nlpsych` modules; [reference overview](project_overview.md) |

## Data exploration

Numeric summaries use finite observations, sample SD (`ddof=1`), empirical quantiles,
and explicit missing/nonfinite counts. Histogram bins are configurable; binning can
change apparent shapes. Box/violin figures are descriptive distribution displays.

Gaussian KDE uses `scipy.stats.gaussian_kde` with the Scott bandwidth rule by default,
or Silverman by explicit choice. At least three finite values and nonzero variation
are required. The kernel can place density outside a bounded item range and smoothing
can alter apparent modality. Report the bandwidth rule if using a density figure.

Pearson correlation centers/scales the covariance of numeric pairs; Spearman is
Pearson association of average ranks. Correlation matrices use pairwise complete
finite rows with at least three observations per pair and display a pairwise N matrix.
The resulting matrix need not be positive definite; it is not supplied to EFA.
Associations are unadjusted exploratory summaries, not causal estimates.

Scatter regression uses `statsmodels.OLS` with an intercept, separately within each
selected group/panel. The default 95% band is the classical confidence interval for
the fitted mean under independent, homoskedastic Gaussian errors. It is not a
prediction interval and does not handle repeated participants automatically. Report
the grouping, selected pair, missingness rule and interval assumptions. The UI records
these settings in a saved exploration analysis.

Reference APIs: [SciPy KDE](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html),
[SciPy Pearson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html),
[statsmodels OLS](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html).

## Scientific limits of this preliminary implementation

Polychoric/mixed-correlation estimation, a validated CFA/SEM engine, multilevel
measurement models, general repeated-trajectory permutation trees, nuisance-residual
permutation, automatic threshold optimization and full refit bootstrap uncertainty
are not claimed. Where the requests make these conditional on a rigorous maintained
implementation, the interface and methods pages state the supported scope. No heuristic
warning or coefficient threshold is a universal judgment of validity.

Automated tests establish behavior on explicit numerical fixtures; they do not establish
construct validity, model transportability, or comprehensibility to actual research users.
