# Measurement: scores, reliability and factors

Measures turns questionnaire items into scores and checks how the items behave together. These ideas decide what a score or factor can and cannot stand for.

## Measurements, scores and factors

An item is an observed response; a score applies a declared rule to selected items.
Reverse coding reflects the intended scoring direction and declared range; it does not establish
that the item measures the same construct as the others. Missing item rules change which
respondents receive a score. Prorating replaces a missing item with the respondent's mean over the
observed items, so it assumes the observed items represent the missing ones; it does not recover
those responses, and it can mislead when missing responses differ systematically.

Reliability describes a particular score in a particular sample and model. Alpha
depends on item covariance and item count and does not demonstrate unidimensionality.
Omega is model based: the implemented one-factor omega allows unequal loadings but assumes the
congeneric model used to estimate it, including its fit and independent item errors. A high
coefficient can coexist with redundant items, biased measurement, or a misspecified model, and
neither coefficient has a universal threshold that determines research adequacy. See the assumptions and references in [Measures](../methods/measures.md).

EFA estimates latent covariance structure under an extraction method and rotation: it separates
variation the items share from item-specific variation, whereas principal components account for
total variation.
Factor names and psychological meaning come from scientific interpretation, not the
algorithm. Orthogonal rotation fixes factor correlations to zero; oblique rotation
allows them, and its pattern and structure loadings are different tables. Different factor
counts/rotations can provide plausible alternatives. Parallel analysis and MAP work on principal
components, so they are component-retention aids: they help inspect the data but do not by
themselves decide the number of common factors. A loading display cutoff only marks items that
load on more than one factor under the chosen rule; it is not a recommendation to delete them. Pearson or Spearman analysis of ordinal items is not polychoric
analysis; the heterogeneous option estimates polychoric and polyserial correlations instead.
Factor scores are estimated quantities whose sign/order can vary between fits.

## References and further reading

- [Measures methods](../methods/measures.md)
- [Flora (2020): coefficient alpha and omega](https://doi.org/10.1177/2515245920951747)
