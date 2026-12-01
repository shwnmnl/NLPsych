# Measurement: scores, reliability and factors

Measures turns questionnaire items into scores and checks how the items behave together. These ideas decide what a score or factor can and cannot stand for.

## Measurements, scores and factors

An item is an observed response; a score applies a declared rule to selected items.
Reverse coding reflects the intended scoring direction and declared range. Missing
item rules change which respondents receive a score. Prorating assumes the observed
items represent the missing responses; it does not recover those responses.

Reliability describes a particular score in a particular sample and model. Alpha
depends on item covariance and item count and does not demonstrate unidimensionality.
Omega is model based; the implemented one-factor omega assumes the congeneric model
used to estimate it. Neither has a universal threshold that determines research
adequacy. See the assumptions and references in [Measures](../methods/measures.md).

EFA estimates latent covariance structure under an extraction method and rotation.
Factor names and psychological meaning come from scientific interpretation, not the
algorithm. Orthogonal rotation fixes factor correlations to zero; oblique rotation
allows them. Different factor counts/rotations can provide plausible alternatives.
PCA eigenvalue parallel analysis is a retention aid and is labeled separately from
common-factor estimation. Pearson or Spearman analysis of ordinal items is not polychoric
analysis; the heterogeneous option estimates polychoric and polyserial correlations instead.
Factor scores are estimated quantities whose sign/order can vary between fits.

## References and further reading

- [Measures methods](../methods/measures.md)
- [Flora (2020): coefficient alpha and omega](https://doi.org/10.1177/2515245920951747)
