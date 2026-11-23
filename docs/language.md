# Language representations and diagnostics

The V2 Language workspace saves named document representations that Structure
and Modeling can reuse. Existing embedding/projection controls remain available
in **Existing embedding workflow**. New scientific functions live in
`nlpsych.language`; the Streamlit page configures, saves and renders their results.

## Represent documents

1. Select text variables and an exact model identifier or local directory.
2. Load the model and preview token lengths. This action may download model files;
   **Use local cached model files only** prevents downloads. No embeddings are
   generated during the preview.
3. Inspect documents over the model limit, the distribution of token counts and
   the estimated fraction of content tokens that truncation would remove.
4. Select a long-document strategy, review any truncation acknowledgement, then
   explicitly generate and save the representation.

The preview excludes missing/blank text cells and preserves the exact pair
`(source_column, index)` for each represented document. It counts tokenizer
content tokens without truncation and adds the tokenizer's special-token count.
Standard SentenceTransformer stripping and optional lowercasing are reflected in
the preview. NLPsych applies the reviewed symmetric-analysis input format recorded
in the central model registry: most models receive an explicit empty prompt,
while multilingual E5 receives its documented `query: ` prefix for clustering,
similarity and feature use. The prefix consumes part of the context window and is
included in token diagnostics. Generation must use the same model
instance and token limit as the preview. SentenceTransformers documents the
maximum sequence length and truncation behavior in its
[embedding guide](https://www.sbert.net/examples/sentence_transformer/applications/computing-embeddings/README.html).

## Curated model library

| Model | Coverage | Context | Dimensions | Approx. weights | License | NLPsych input/pooling |
|---|---|---:|---:|---:|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | English | 256 | 384 | 91 MB | Apache-2.0 | Native text; mean pooling |
| `sentence-transformers/all-mpnet-base-v2` | English | 384 | 768 | 438 MB | Apache-2.0 | Native text; mean pooling |
| `ibm-granite/granite-embedding-small-english-r2` | English | 8,192 | 384 | 95 MB | Apache-2.0 | Native text; CLS pooling |
| `nomic-ai/nomic-embed-text-v1.5` | English | 8,192 | 768 | 547 MB | Apache-2.0 | **Deferred** under the pinned no-remote-code runtime |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 50 languages | 128 | 384 | 471 MB | Apache-2.0 | Native text; mean pooling |
| `intfloat/multilingual-e5-small` | 100 languages | 512 | 384 | 471 MB | MIT | `query: ` prefix for symmetric analysis; mean pooling |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 200+; enhanced support for 52 | 32,768 | 384 | 195 MB | Apache-2.0 | Native text; CLS pooling |
| `ibm-granite/granite-embedding-311m-multilingual-r2` | 200+; enhanced support for 52 | 32,768 | 768 | 623 MB | Apache-2.0 | Native text; CLS pooling |
| `Qwen/Qwen3-Embedding-0.6B` | 100+ languages | 32,768 | 1,024 | 1.2 GB | Apache-2.0 | Native document text; packaged last-token pooling |

MiniLM L6 remains the default for fast English work. Granite small English R2 is
the accessible longer-context English alternative. Granite 97M multilingual R2
is the accessible longer-context multilingual alternative; the 311M Granite and
Qwen models require progressively more CPU time and memory. Language coverage is
not evidence of equal validity in every language, and model size or context length
is not a performance ranking.

Nomic v1.5 is documented but not selectable or downloadable: with NLPsych's pinned
Transformers 4.54 and SentenceTransformers 5.0 stack, its official package requires
`trust_remote_code=True`. NLPsych keeps remote model code disabled. The model can
be reconsidered when the wider dependency stack can move to the publisher's
documented no-remote-code versions without disrupting BERTopic and existing saved
projects.

Three strategies are available:

- `truncate`: use the model's standard truncation, including its tokenizer's
  truncation side. A configurable fraction of affected documents requires
  explicit acknowledgement; every nonzero truncation fraction remains visible.
- `chunk_mean`: split content token IDs into non-overlapping chunks, decode them,
  check their re-tokenized lengths, encode each chunk and average chunk vectors.
- `chunk_weighted`: use the same chunks, weighted by their original content-token
  counts. This gives shorter final chunks proportionately less influence.

Chunk vectors are requested without additional encode-time normalization;
averaging occurs before optional final document L2 normalization. Models may
themselves contain normalization modules, recorded through their configuration
where available. Decoding/re-tokenizing can normalize whitespace or subword
boundaries and is an explicit part of the method. Pieces that would overflow on
re-tokenization are subdivided; pieces that discard their content fail clearly.
The workflow does not claim that chunk averages reproduce an embedding of an
unlimited-length document. Tokenizer operations follow the official
[Transformers tokenizer API](https://huggingface.co/docs/transformers/main_classes/tokenizer).

## Model provenance and reusable objects

When available, the loader resolves a Hub model revision to an immutable commit
before loading. The saved object records model/requested identifiers, requested
and resolved revisions, tokenizer identifier/revision, token limit, dimension,
pooling configuration, normalization, languages, license, model-card fields,
training dataset metadata, library versions, text input hash, settings hash,
coverage, truncation choices and elapsed encoding time. Missing metadata is
`unknown`; it is never inferred from a model name. Dataset names in a model card
are recorded as training metadata, not substituted for a verified domain summary.
Relevant constructor and encode options are documented by
[SentenceTransformers](https://sbert.net/docs/package_reference/sentence_transformer/model.html).

Results use `AnalysisResult(analysis_type="representation")` with:

```python
result.results["embeddings"]   # n_documents × n_features ndarray
result.results["metadata"]     # aligned DataFrame: index, source_column
result.results["texts"]        # aligned original text list
result.tables["token_diagnostics"]
result.inputs                 # source text-variable tuple
```

Save through `ProjectState.save_analysis(result, name)`. Saved representations can
be renamed, removed, exported and included selectively in reports. Generation
first searches current saved objects for matching text and configuration hashes.
Projection, robustness and comparison saves record parent IDs under
`provenance["analysis_dependencies"]`, allowing project state to invalidate them
when an upstream representation is removed or becomes stale.
Unknown revisions remain explicitly unknown; a local or mutable remote model
requires an externally pinned revision to establish reproducibility beyond the
loaded session. Model loading is cached for the session; refreshing the preview
does not force a download or reload an already loaded model object.

## Projection diagnostics

PCA uses centered, unscaled embedding coordinates and a full deterministic SVD.
The complete explained/cumulative variance spectrum, scree figure and component
counts for selected variance thresholds accompany the projection. The page warns
when a view retains less than 50% of variance; this is a display flag, not a
universal validity threshold. Embedding dimensions are not questionnaire items
or named linguistic features, so component coefficients do not receive semantic
loading interpretations. See
[PCA documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

UMAP exposes neighbors, minimum distance, metric and seed. t-SNE exposes
perplexity, iterations, metric and seed. Invalid configurations fail clearly;
there is no silent switch to another reducer in the new API.

For a selected high-dimensional cosine or Euclidean geometry and low-dimensional
Euclidean geometry, the diagnostics report:

- **Trustworthiness:** rank penalties for neighbors introduced by projection.
- **Continuity:** the analogous reverse rank penalty for neighbors lost during
  projection.
- **Neighbor overlap:** mean fraction of the high-dimensional k-nearest neighbors
  also among the projected k-nearest neighbors.
- **Distance association:** Pearson and Spearman correlations between unique
  off-diagonal pairwise distances.

The rank score is `1 - 2 × penalty / [n k (2n - 3k - 1)]`, with `k < n/2`.
Continuity reverses the two rank matrices. The implementation is checked against
sklearn's trustworthiness in both directions. Its definition and neighborhood
restriction are described in
[sklearn's trustworthiness API](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).

Pairwise computations use at most 2,000 rows, default 500, selected deterministically
without replacement. Sample positions and seeds are saved. These are metrics
within the sampled observations; they need not equal full-dataset neighborhood
metrics. Ties use stable input-order ranking and can affect neighborhood metrics.
Cosine diagnostics reject zero vectors; constant distance vectors produce an
undefined coefficient with a diagnostic. Pairwise distances share observations,
so these coefficients have no naive independent-pair p-values or confidence
intervals.

The predefined robustness analysis runs at most three seeds and three parameter
settings (nine fits). Every reducer is fitted on the same recorded sample,
bounding both fitting and diagnostics. It summarizes run quality and pairwise
neighbor overlap, distance association and Procrustes disparity. This measures
seed/parameter sensitivity, not population sampling uncertainty. Failed runs are
listed; an all-failed analysis raises an error. Saved projections from different
models, methods, dimensions and seeds can be displayed together with shared
coloring. Cross-figure linked selection is not currently implemented.

## Compare representation spaces

Two to eight spaces are aligned on their shared `(source_column, index)` keys,
preserving the first representation's order. Different text at a shared identity
is rejected. Coverage and excluded rows are reported separately. Every pair is
then compared on the same deterministically sampled intersection using:

- Pearson/Spearman association between cosine similarity matrices;
- Pearson/Spearman association between Euclidean distance matrices;
- cosine nearest-neighbor overlap;
- Procrustes alignment of separately fitted two-dimensional PCA views;
- optional adjusted Rand agreement for externally supplied aligned cluster labels,
  excluding missing values and the noise label `-1`.

The Spearman matrix associations are descriptive representational similarity
analysis. Procrustes permits translation, scaling and orthogonal alignment, so
its disparity describes the two-dimensional configurations after those changes;
it is not a comparison of all retained embedding dimensions. Its operation is
documented in [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.procrustes.html).
ARI and the number of included label pairs are returned when labels are provided
through the package API; the comparison page does not invent clusters solely to
produce this metric. Predictive comparisons belong to Modeling and should use
matched held-out observations and validation designs.

## Verification

`tests/test_language_v2.py` uses fake tokenizers/encoders and fixed arrays to check
the no-encoding preview contract, truncation gate, mean versus weighted pooling,
post-pooling normalization, cache matching, source/row alignment, coverage,
PCA variance, bounded sampling, sklearn-equivalent rank scores, orthogonal
representation invariance and optional cluster-label agreement. These tests do
not download models or freeze stochastic semantic outputs.
