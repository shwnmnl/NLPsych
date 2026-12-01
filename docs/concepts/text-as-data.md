# How text becomes data

Computers do not receive meaning directly. NLPsych uses a language model to turn each text into numbers, then uses those numbers for maps, topics, comparisons, and prediction.

## Guided example: A three-response example

Imagine three responses: “I felt supported by my friends,” “My family helped me,” and “I planned tomorrow’s schedule.” A suitable model may place the first two closer together because they share learned patterns about social support.

1. The model converts each response into a long list of numbers called an embedding or representation.
2. Distance between those lists provides one model-dependent notion of similarity.
3. A semantic map compresses hundreds of numbers into two coordinates so you can look for broad patterns.
4. A topic model groups responses using the chosen representation and settings, then summarizes groups with words and example documents.
5. A predictive model asks whether those numbers help predict a declared outcome for held-out observations.

> **What this establishes:** Embedding, map, topic, and prediction are different objects answering different questions. One should never be interpreted as if it were another.

## From a response to a scientific result

Imagine three responses: “I felt supported by my friends,” “My family helped me,” and “I planned tomorrow’s schedule.” A suitable language model may place the first two closer together because they share learned patterns about social support. That relationship is a property of this model's representation—not a direct measurement of the writers' psychology.

1. The model converts each response into a numerical embedding.
2. A semantic map compresses those high-dimensional embeddings into two coordinates for inspection.
3. A topic model groups documents using a chosen representation and clustering procedure.
4. A predictive model asks whether declared inputs predict an outcome for observations excluded from fitting.

> [!NOTE]
> **Keep the objects distinct.** An embedding, projection, topic solution, and predictive experiment answer different questions. One should not be interpreted as if it were another.

## What is a text embedding?

A text embedding is a numerical summary produced by a model trained on large collections of language. Texts used in similar ways often receive similar vectors. The model is capturing learned statistical regularities—not reading intent, diagnosing a person, or discovering causal mechanisms.

Semantic similarity means closeness under a particular model, source text, pooling rule, and similarity function. Cosine similarity compares the angle between vectors: vectors pointing in similar directions receive a higher score even when their magnitudes differ. The score has no universal psychological cutoff and is not the probability that two texts mean the same thing.

<!-- figure: embedding-similarity -->

- **Document:** The unit of text being represented: for example, one open-ended response, note, or narrative.
- **Embedding / representation:** A vector—often hundreds of numbers—that summarizes the document according to a particular model and handling policy.
- **Similarity:** A mathematical comparison between vectors. It may reflect topic, wording, style, length, or other patterns learned by the model.

## Why the model and text handling matter

Different models were trained on different data and objectives, support different languages, and accept different amounts of text. The same responses can therefore have somewhat different relationships in different representation spaces. Comparing representations is a sensitivity analysis, not a contest with a universal winner.

> [!NOTE]
> **Token limits.** A model can only read a limited number of tokens at once. NLPsych makes you choose whether to retain long text through chunking or use only the beginning, and records that choice.

## A map is a compressed view

Embeddings usually have hundreds of dimensions; a screen has two. PCA, UMAP, and similar reducers create a two-dimensional view by preserving particular aspects of the original space. PCA preserves directions of variance through a linear transformation; neighborhood methods such as UMAP optimize a different, nonlinear objective. Nearby points can be informative, but apparent gaps or clusters may be created, exaggerated, or hidden by the projection.

> [!WARNING]
> **Good beginner question.** Ask “how much of the original geometry survives this view?” before asking “what does this cluster mean?”

## Topics and prediction answer different questions

- **Topic discovery:** Exploratory grouping: which responses form coherent neighborhoods under this representation and configuration?
- **Prediction:** Generalization: can inputs predict a declared outcome for observations excluded from fitting?
- **Interpretation:** The researcher's reasoned account of what a pattern may mean, constrained by design, diagnostics, alternatives, and domain knowledge.

## Embeddings and maps in more depth

An embedding encodes text as a vector learned from a model's training data. Similar
vectors may reflect common wording, topic or other learned regularities, not verified
psychological similarity. Token limits can discard part of a report. Chunk pooling
changes document representation and must be recorded as a method choice.

A two-dimensional projection compresses a much larger space. PCA reports its
retained variance. UMAP and t-SNE optimize other geometric objectives; attractive
separation is not evidence of independent clusters. Neighbor preservation and
trustworthiness measure particular forms of distortion and depend on metric,
neighborhood size and diagnostic sample. Stability across seeds is only one form of
robustness. See [Language](../methods/language.md).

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
criterion determines the stability number. See [Structure](../methods/structure.md).

## References and further reading

- [SentenceTransformers documentation](https://www.sbert.net/docs/)
