# Methods reference

The references below state computations, libraries, defaults, assumptions, limitations
and reporting details. They are separate from the practical [User guide](user_guide.md)
and accessible [Concepts](concepts.md).

| Analysis | Implementation and complete methods |
|---|---|
| Dataset audit, multilingual descriptives and basic text counts | `nlpsych.data`; [Data workflow and metric behavior](data.md) |
| Numeric summaries, KDE, correlations and OLS confidence bands | `nlpsych.data.exploration`; definitions below |
| Questionnaire scales, reliability and EFA | `nlpsych.measures`; [Measures methods](measures.md) |
| Token handling, PCA, reducer diagnostics and representation comparison | `nlpsych.language`; [Language methods](language.md) |
| Topic and cluster diagnostics, bootstrap matching and sensitivity | `nlpsych.structure`; [Structure methods](structure.md) |
| Predictive models, baselines, folds, tuning, metrics, permutations and intervals | `nlpsych.prediction`; [Modeling methods](modeling_v2.md) |
| Structured reporting, manifests and replay | `nlpsych.reporting`; [Reporting methods](reporting.md) |
| Preserved V1 scientific functions | Existing flat `nlpsych` modules; [reference overview](project_overview.md) |

## Data exploration

### Dataset heuristics and linguistic measures

Questionnaire-family detection combines a shared numbered stem, numeric or
losslessly numeric coding, observed-level compatibility, consecutive numbering,
reverse-item suffixes, and repeated-measure name penalties. It produces ranked
suggestions only. Questionnaire roles and Measures presets use the separately
confirmed project families.

Column language detection samples at most 100 nonblank responses containing at
least 20 alphabetic characters. `langdetect` is seeded for repeatability and the
top language must receive at least 70% of valid response-level votes from at least
three responses to become a supported suggestion. Detection never changes a
confirmed language and does not route individual rows to different pipelines.

Surface counts are available from a language tokenizer fallback. POS composition
uses the Universal POS labels emitted by the selected spaCy pipeline and all
non-space annotated tokens as its denominator. Lexical filters are applied only to
lexical metrics. Dependency distance is the absolute token-head index distance;
tree depth follows heads to each sentence root. Clause summaries use roots plus
`advcl`, `ccomp`, `xcomp`, `acl`, `relcl`, and `csubj` dependency relations.

TTR is unique types divided by tokens. MATTR averages 50-token moving-window TTRs
by default. Bidirectional MTLD uses a default factor threshold of 0.72 and is omitted
below 50 tokens. HD-D uses the hypergeometric probability that each type appears in
a default 42-token sample and is omitted for shorter responses. Readability uses
the language-specific Flesch variant exposed by `textstat` for English, Spanish,
French, German, Italian, and Dutch; Flesch–Kincaid grade is reported only for English.
These formula scores are language-calibrated descriptions, not universal measures
of psychological or linguistic complexity.

Missing text produces missing measures. Blank strings produce zero counts and
undefined ratios, diversity, syntax, and readability. Pipeline capability checks
are saved with the results so an absent annotation cannot be mistaken for a true
zero.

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

Multipanel figures call the same per-panel summary functions as single figures.
They do not pool samples across panels: each saved panel retains its own inputs,
effective sample size, summary table, diagnostics, and missingness consequences.
ECDF panels display the observed cumulative distribution; count panels retain the
displayed category counts. POS panels aggregate canonical response-level POS counts
and state their denominator. Saved figure dependencies are recorded so a board
becomes stale if an inserted source figure becomes stale or is removed. Static publication export is optional and does not alter
the saved interactive Plotly figure or numerical tables.

Reference APIs: [SciPy KDE](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html),
[SciPy Pearson](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html),
[statsmodels OLS](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html).

## Scientific limits of this preliminary implementation

Validated CFA/SEM and multilevel
measurement models, general repeated-trajectory permutation trees, nuisance-residual
permutation, joint maximum-likelihood threshold estimation and full refit bootstrap uncertainty
are not claimed. Where the requests make these conditional on a rigorous maintained
implementation, the interface and methods pages state the supported scope. No heuristic
warning or coefficient threshold is a universal judgment of validity.

Automated tests establish behavior on explicit numerical fixtures; they do not establish
construct validity, model transportability, or comprehensibility to actual research users.
