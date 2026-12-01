# Score questionnaires and inspect measurement

Measures supports explicit score definitions, contextual internal-consistency checks, and exploratory factor analysis while keeping assumptions visible.

## Guided example: Score a six-item questionnaire

Your file contains items_1 through items_6, scored from 1 to 5. The published key says items_2 and items_5 are reversed, and a mean may be computed when at least five items are observed.

1. Open Measures, choose Score a scale, and pick the six items under Choose items. A detected questionnaire is only a convenience; verify it against the actual instrument key.
2. Set the answer range to 1–5, mark items_2 and items_5 as reverse-keyed, combine answers by Mean, and under Change settings allow one missing item per person.
3. Read the preview, which updates as you change the form. Check a complete case, a reversed response, and a case at the missingness boundary by hand.
4. Give the scale a meaningful name and click Save scale. It becomes an ordinary project variable with lineage back to the items and scoring rule.
5. On the scale's page, read How each item behaves and Does it measure one thing? as contextual checks, not a pass/fail validity test. Use Check item structure only when the sample and research question support an exploratory latent-variable analysis.

> **What this establishes:** You have a reproducible score definition and derived variable. NLPsych has not established that the instrument is valid in this sample.

## Score questionnaire items

- Select items manually or start from a detected questionnaire; suggestions are never treated as an official key.
- Declare item ranges, reverse coding, sum or mean aggregation, subscales, and the maximum permitted missing fraction.
- Preview scored rows before saving the derived variable and reusable scoring specification. Use this scoring in your own code downloads the rule as a Python or R function.
- Prorating a sum and interpreting a composite are substantive assumptions, not formatting choices.

## Internal consistency

Each scale's page reports these checks under How each item behaves and Does it measure one thing?. Alpha, corrected item-total correlations, alpha-if-deleted, and an optional one-factor Gaussian omega are contextual checks computed on a stated cohort. They do not establish dimensionality, construct validity, temporal stability, or measurement invariance. Interpret them in relation to the instrument, sample, dimensionality, and assumptions—not a universal cutoff (Flora, 2020).

## Item structure (exploratory factors)

Choose Check item structure. How many factors? runs parallel analysis and MAP to suggest candidate counts; Fit N factors fits the model you choose. Correlations can be Pearson, Spearman ranks, or polychoric and polyserial for ordinal items (Automatic or Heterogeneous); maximum likelihood needs Pearson.

Factors are inferred from a statistical model; they are not directly observed psychological traits. Choose correlation, estimator, factor count, rotation, and score method explicitly. Use factorability, scree, parallel analysis, loadings, and residual fit as evidence rather than allowing one diagnostic to decide the interpretation. PCA summarizes total variance and is not interchangeable with common-factor analysis.

> [!WARNING]
> **Prediction boundary.** A factor score fitted on the full dataset must not be treated as independently known inside predictive validation. Use a supported training-fold procedure when factor estimation is part of a predictive pipeline.

## References and further reading

- [Measures guide and methods](../methods/measures.md)
- [Flora (2020): coefficient alpha and omega](https://doi.org/10.1177/2515245920951747)
