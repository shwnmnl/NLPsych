# Structure: discovery and validation

Topics (the Structure area) uses a named saved Language representation: its embedding
matrix, text cells, and original (source_column, index) identities. Discovery is
exploratory; its configuration and upstream representation are saved. The ideas behind it
are in [How text becomes data](../concepts/text-as-data.md).

## Discovery and geometry

`nlpsych.structure.topic_model.fit_topic_model` fits a declared UMAP (the default)
or PCA reducer, HDBSCAN, and BERTopic's c-TF-IDF term representation;
`fit_structure` wraps it and adds the structured results below. No text is
re-encoded during topic analysis.

Saved outputs include topic sizes and terms, representative text previews,
per-document labels and available membership strengths, noise assignments,
cluster persistence, geometry diagnostics, lexical diagnostics and centroid
similarities. The result page shows a document map and topic sizes;
BERTopic's own views (top terms per topic, topic relationships, a similarity
heatmap, the topic hierarchy, term ranks and a document view) are one choice
away. A document figure uses a separate PCA view of the saved embeddings; it is not evidence that the density structure
exists in two dimensions.

Noise (-1) is excluded from geometric indices. Cosine silhouette uses the
**original embedding space**, using all assigned rows up to a default budget
of 2,000 and a reproducible sample above that budget. Sample size is reported;
small topics can be absent. Zero-norm sampled vectors make cosine silhouette
unavailable. Davies–Bouldin and Calinski–Harabasz use Euclidean geometry in
the original embedding space and all assigned rows. They require at least
two clusters and more assigned observations than clusters. Undefined cases
remain missing with an explanation.

These indices describe different geometric properties and are sensitive to
cluster shape and representation geometry. They are not combined into a
validity score or interpreted with universal qualitative thresholds.
See the [scikit-learn clustering evaluation reference](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation).

HDBSCAN persistence is mapped to BERTopic labels using corresponding raw
HDBSCAN memberships. Topic numbering may be reordered by BERTopic. Where
several raw clusters map to one topic, persistence is weighted by observed
membership counts. Persistence describes the fitted density hierarchy, not
resampling stability. Available HDBSCAN outlier scores accompany noise
observations. See the [HDBSCAN API](https://hdbscan.readthedocs.io/en/latest/api.html).

## Choosing the topic size

HDBSCAN's minimum cluster size (the smallest topic size) is the main decision.
Smaller values give more, narrower topics; larger values merge them. By default
it is 2% of the documents, kept between 5 and 50: a starting point, not a
validated optimum.

The size search (`nlpsych.structure.search.search_solutions`) fits about six
candidate sizes, from half to three times the default and never above half
the documents, under several seeds (42, 43 and 44 by default; two to five are
allowed). For each size it reports criteria that pull in different
directions: the number of topics found and the share of documents left
unassigned; cluster validity on the reduced embeddings (HDBSCAN's DBCV
approximation); NPMI coherence and diversity of the topics' top words; and
agreement between seeds (adjusted Rand index), which asks whether the
solution is a property of the data rather than of one random start. Sizes
that no other size clearly beats (better on one criterion and no worse on
any, beyond small tie margins) are marked as shortlisted.

**Find it for me** applies a fixed rule to the search: ignore sizes that find
fewer than two topics or leave more than half the documents unassigned; keep
the sizes whose seed agreement is within .02 of the best and whose unassigned
share is within 2 points of the fewest among those; then take the middle one,
which sits away from the edges where the solution starts to change. The
choice and its reason are shown; the researcher can pick another size.

## Topic quality

Top-word diversity is unique top terms across topics divided by actual
top-term slots. Pairwise top-word Jaccard overlap describes lexical redundancy.
Different word lists can describe similar concepts and overlapping lists
can have useful substantive distinctions.

Document-level NPMI uses **binary term occurrence in this discovery corpus**.
The fitted vectorizer's analyzer supplies preprocessing and n-grams.
For term probabilities p(a), p(b), and joint probability p(a,b), the score is:

    log[p(a,b) / (p(a)p(b))] / -log[p(a,b)]

Pairs with observed marginal terms but no joint occurrence receive the
limiting score -1. Pairs containing an absent term and ubiquitous pairs
with joint probability 1 are undefined and excluded; counts are reported.
No pseudocounts are silently added. Topic coherence is the mean of defined
pair scores, accompanied by scored-pair and vocabulary-coverage counts.

This is a corpus diagnostic, not a claim to reproduce a particular
sliding-window or external-reference implementation of topic coherence.
Discovery-corpus reuse, document length, preprocessing and vocabulary affect
it. Coherence need not agree with expert interpretation.
[Lau, Newman and Baldwin (2014)](https://aclanthology.org/E14-1056/)
provide primary research on automatic coherence evaluation and its limits.

Geometric representative documents are the five highest-cosine observations
relative to the topic's original-embedding centroid; original row order
resolves ties. They are identified separately from BERTopic's text
representatives. Zero centroids have no geometric representatives.
Repeated bootstrap copies contribute to the fitted centroid, but the ranked
representative list collects distinct identities so duplicates cannot occupy
several representative slots.
Centroid cosine similarities describe representation overlap, not semantic
equivalence.

## Bounded validation

Each batch contains one to twenty complete reruns; the app offers 3, 5 or 8
seed or bootstrap refits (5 by default).
Every successful rerun is saved as its own named Structure solution. Failed
fits remain visible in the batch table with declared settings and an error.

The perturbations are separated:

- **Seeds:** original observations and hyperparameters stay fixed; the fit
  seed changes.
- **Bootstrap:** draw n rows with replacement; the original fit seed and
  hyperparameters stay fixed. Sampling and fitting seeds are both recorded.
- **Parameter sensitivity** (Python only): change one reducer or HDBSCAN
  parameter per run; original observations and the fitting seed stay fixed.

Supported sensitivity parameters are reducer dimensions, UMAP neighbors and
minimum distance, HDBSCAN minimum cluster size and minimum samples. A
parameter unused by the selected reducer is not a meaningful perturbation.
Choose ranges before inspecting results; the tools do not automatically
choose the most visually attractive solution.

Bootstrap models fit the repeated sampled rows. For comparison only,
each observed document identity is counted **once**. If duplicate copies receive
different labels, the majority label is used; a tie becomes noise. Duplicate,
conflicting and tied identity counts are recorded. Unsampled observations
are not assigned inferred memberships or treated as failures. The document
is the resampling unit; this procedure does not correct dependence among
reports from one participant and does not evaluate out-of-bag prediction.

## Matching and interpretation

Matching intersects original document identities present in both solutions.
Each non-noise topic becomes a member set on this shared support. Pairwise
similarity is Jaccard intersection over union. Maximum-total-Jaccard
one-to-one assignment matches the two solutions. Zero-overlap pairs remain
unmatched. This differs from allowing several reference topics to choose
the same candidate independently. The
[SciPy assignment implementation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
solves the one-to-one matching problem.

The resampling idea is related to
[Hennig's cluster-wise stability assessment](https://www.homepages.ucl.ac.uk/~ucakche/papers/clusta.pdf).
Our one-to-one matching and identity-support policy are implementation
choices, not exact equivalence to that paper's independent best-match method.

Tables retain matched topics, unmatched reference/candidate topics and
reference topics not observed in a resample. Observed unmatched reference
topics receive zero Jaccard; unobserved topics remain missing. Splits and
merges are penalized by one-to-one matching. Whole-solution summaries show
unweighted and reference-size-weighted Jaccard, adjusted Rand index including
noise, noise agreement, unmatched counts and coverage.

All-noise solutions can have high ARI or noise agreement while offering no
topic stability; membership Jaccard then remains undefined. Per-topic
summaries are separated by perturbation kind and include evaluable reruns,
mean, median, minimum, maximum and unobserved counts. These ranges are
descriptive, not confidence intervals. Representative consistency compares
centroid-representative identities on shared support and remains missing
when either set has no observed members.

## Python use and replay

~~~python
from nlpsych.structure import fit_structure, RerunSpec, run_stability

solution = fit_structure(
    texts, embeddings, metadata,
    settings={"cluster_reduce_method": "pca",
              "cluster_reduce_n_components": 5,
              "hdbscan_min_cluster_size": 10},
    representation_id="saved-representation-id",
    inputs=("response",),
)
validation = run_stability(
    solution,
    [RerunSpec("seed", 101), RerunSpec("bootstrap", 102),
     RerunSpec("parameter", 103, {"hdbscan_min_cluster_size": 15})],
    reference_id="saved-discovery-id",
)
~~~

**fit_structure** returns AnalysisResult("structure").
**run_stability** returns AnalysisResult("structure_stability"); its Python
result retains successful solutions in results["solutions"]. The app saves
those separately and replaces them with solution_analysis_ids in the
batch object. Upstream IDs are in provenance["analysis_dependencies"].

To replay a sampled saved solution, pass recorded **sample_positions** to
fit_structure with the **original** representation, recorded settings,
representation ID and optional reference ID. Original identities must be
unique; repeated sampled identities are created only after validation.
Full validation replay uses the recorded list of RerunSpec configurations.
Computational replay does not recreate unrecorded human interpretations.

Validation also checks a configurable embedding-copy memory budget (default 512 MiB)
before fitting. The conservative estimate is three times embedding array bytes times
the number of reruns, accounting for input, returned and saved copies. This is a lower
bound on overall memory: fitted models, metadata and temporary reducer allocations
require additional RAM. The app exposes the budget, and replay records and honors it.
