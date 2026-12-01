# Concepts

## Measurements, scores and factors

An item is an observed response; a score applies a declared rule to selected items.
Reverse coding reflects the intended scoring direction and declared range. Missing
item rules change which respondents receive a score. Prorating assumes the observed
items represent the missing responses; it does not recover those responses.

Reliability describes a particular score in a particular sample and model. Alpha
depends on item covariance and item count and does not demonstrate unidimensionality.
Omega is model based; the implemented one-factor omega assumes the congeneric model
used to estimate it. Neither has a universal threshold that determines research
adequacy. See the assumptions and references in [Measures](measures.md).

EFA estimates latent covariance structure under an extraction method and rotation.
Factor names and psychological meaning come from scientific interpretation, not the
algorithm. Orthogonal rotation fixes factor correlations to zero; oblique rotation
allows them. Different factor counts/rotations can provide plausible alternatives.
PCA eigenvalue parallel analysis is a retention aid and is labeled separately from
common-factor estimation. Pearson or Spearman analysis of ordinal items is not polychoric
analysis; the heterogeneous option estimates polychoric and polyserial correlations instead.
Factor scores are estimated quantities whose sign/order can vary between fits.

## Embeddings and projections

An embedding encodes text as a vector learned from a model's training data. Similar
vectors may reflect common wording, topic or other learned regularities, not verified
psychological similarity. Token limits can discard part of a report. Chunk pooling
changes document representation and must be recorded as a method choice.

A two-dimensional projection compresses a much larger space. PCA reports its
retained variance. UMAP and t-SNE optimize other geometric objectives; attractive
separation is not evidence of independent clusters. Neighbor preservation and
trustworthiness measure particular forms of distortion and depend on metric,
neighborhood size and diagnostic sample. Stability across seeds is only one form of
robustness. See [Language](language.md).

Representation comparison asks whether models preserve similar relations between
the same documents. It requires matching observation identities, not comparing rows
by position in independently filtered arrays. Pairwise matrix entries share documents
and therefore are dependent. Agreement can be high while both models omit relevant
study information.

## Topics and clusters

A cluster is defined by the selected representation, reducer, clustering method and
parameters. Topic words summarize those memberships; they do not validate a construct.
Noise labels indicate observations excluded from density clusters under the chosen
settings. Silhouette, compactness, persistence, diversity and coherence each measure
different properties and have limitations.

Repeated fits can reveal unstable topics, but matching has to account for splits,
merges, omitted bootstrap documents and unmatched topics. The selected comparison
criterion determines the stability number. See [Structure](structure.md).

## Prediction and validation

Training performance describes fit to observed outcomes. Held-out evaluation asks
about predictions for observations excluded from fitting. Preprocessing that learns
from all observations can leak information even when the final model is cross-validated.
This includes imputation, scaling, feature selection, PCA and learned factor scores.

Nested CV reserves outer test folds for evaluation while inner folds select settings.
Group-aware splits hold participants or other groups together. The appropriate split
depends on the generalization question: new reports from known participants and new
participants are different targets. Baselines make apparent improvements assessable.
An R squared, accuracy or association coefficient has no universal research value.

Repeating CV measures sensitivity to splits but does not create independent datasets, and an
all-data cross-validation estimate has no valid confidence interval. A protected test set
supports a bootstrap interval with the fitted model held fixed; that interval still excludes
the uncertainty of refitting the whole learning procedure. See [Modeling](modeling.md),
[Bengio and Grandvalet](https://www.jmlr.org/papers/v5/grandvalet04a.html) and
[Bates, Hastie and Tibshirani](https://doi.org/10.1080/01621459.2023.2197686).

## Permutation and multiple comparisons

A permutation test compares a statistic to rearrangements allowed by a null
hypothesis and exchangeability assumptions. Grouping for validation alone does not
determine which rearrangements are valid. Between-group label exchange and within-group
exchange test different structures. A test of whether a predictor set beats chance concerns
its total predictive signal; whether one set adds to another is a separate question, with its
own test (Freedman–Lane residual permutation; see [Modeling](modeling.md)).

Multiplicity correction applies to a stated family of hypotheses. Bonferroni and
Holm control familywise error under their assumptions; Benjamini-Hochberg targets
false discovery rate under its assumptions. A family may extend beyond one displayed
run. Selecting the most favorable analysis repeatedly and correcting only its final
table does not account for that broader search.

## Exploration, confirmation and provenance

Exploration helps develop questions. Confirmation requires a design that accounts
for how hypotheses and models were chosen. Saving alternatives preserves the actual
analysis history; it does not itself make a procedure confirmatory. Provenance records
inputs, settings, versions and seeds so results can be inspected and reproduced.
Scientific interpretation remains the researcher's responsibility.
