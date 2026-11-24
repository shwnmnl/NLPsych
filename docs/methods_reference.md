# Methods reference

The references below state computations, libraries, defaults, assumptions, limitations
and reporting details. They complement the step-by-step guide built into the application (**Docs** in the
top bar) and the accessible [Concepts](concepts.md).

| Analysis | Implementation and complete methods |
|---|---|
| Dataset audit and basic text counts | `nlpsych.data`; [definitions below](#dataset-audit) |
| Numeric summaries, KDE, correlations and OLS confidence bands | `nlpsych.data.exploration`; definitions below |
| Questionnaire scales, reliability and EFA | `nlpsych.measures`; [Measures methods](measures.md) |
| Token handling, PCA, reducer diagnostics and representation comparison | `nlpsych.language`; [Language methods](language.md) |
| Topic and cluster diagnostics, bootstrap matching and sensitivity | `nlpsych.structure`; [Structure methods](structure.md) |
| Predictive models, baselines, folds, tuning, metrics, permutations and intervals | `nlpsych.prediction`; [Modeling methods](modeling_v2.md) |
| Structured reporting, manifests and replay | `nlpsych.reporting`; [Reporting methods](reporting.md) |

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

## Dataset audit

`nlpsych.data.audit_dataset` performs no network requests, model fitting, language
inference or deletion. Its column-role assignments are editable suggestions.

- Names resembling participant/subject/respondent IDs suggest `identifier` when
  observed values are unique and `group` when values repeat. Repeated IDs trigger
  a unit-of-analysis diagnostic; no grouping is automatically applied to models.
- At least two numeric columns with the same prefix and numbered suffix suggest
  an item family. Names are ordered by their numeric suffix. This does not imply
  common item ranges, reverse-keying, construct membership or scale validity.
- Numeric variables with at most ten observed values suggest categorical use;
  others suggest continuous use. Boolean variables suggest categorical use.
  Users must confirm outcomes and roles themselves.
- String columns with text-like names, median word count at least four, or
  median length at least forty characters suggest text use. Other all-string
  columns suggest categorical use. Empty and mixed-type columns remain unknown.
- The categorical imbalance flag means at least 80% of observed values fall in
  one category, with at least two observed categories. This is a descriptive
  heuristic, not a universal modeling criterion.
- Duplicate counts count additional occurrences after the first. Text duplicates
  are exact, case-sensitive matches among nonblank strings in candidate text
  columns. Blank strings and missing values are reported separately.
- The audit itself does not infer language (it reports `unknown`). Language is
  detected separately, per text column, when text descriptives are prepared
  (`nlpsych.data.linguistics.detect_column_language`, using `langdetect` with a fixed
  seed); short texts are marked uncertain and users can override the assignment.
- Empty datasets produce an action-required diagnostic. Constant columns, mixed
  types, missing values and infinite numeric values generate diagnostics.
  Duplicate/non-string/empty column names, missing/repeated/MultiIndex row IDs
  and nonscalar cells raise clear schema errors.

`derive_text_variables` returns new columns with the same row index and a
definition for each output. It never overwrites an existing column or converts
non-string observations to text. Missing observations remain missing. Blank
text has zero word/sentence counts, while character count includes whitespace.

The `unicode-counts-v1` method counts Unicode letter/number sequences as words,
allowing apostrophes within a word. Hyphens/underscores separate words. This is a
transparent heuristic, not a language-specific tokenizer: a contiguous Chinese
or Japanese string can count as one token. Character counts use Unicode code
points, not bytes or grapheme clusters. Sentence counts use punctuation
(`.!?。！？`) and newline boundaries, counting segments that contain a word; this
can split abbreviations and decimals. `log_word_count` is the natural logarithm
of `1 + word_count`. These definitions and a method version are included in
provenance. Existing spaCy descriptives remain available separately and may
produce different counts by design.
