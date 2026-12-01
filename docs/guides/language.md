# Create and compare reusable text representations

A representation records source text, model identity, token coverage, length handling, normalization, row alignment, and provenance—not just an embedding matrix.

## Guided example: Create your first reusable representation

You have one reviewed English response column. Most responses are short, but several are much longer than the others.

1. Open Language, choose New text representation, and confirm the source text under Which texts?
2. Under Which model?, choose a model whose description covers English and your general use. If it is not on this computer yet, check its stated size before choosing Download and use.
3. Leave Texts longer than the model's limit on Split into parts only when needed (the recommended setting, under Change settings). Text that fits is encoded as is; only over-limit texts are split, with each part weighted by its length.
4. Tick Also try a second model and compare if you want to know how much your results depend on the model.
5. Click Create representation. Its page states how many texts were represented and how long ones were handled; the full record lists token counts per text. Check this before using it in Structure or Modeling.
6. With a second model ticked (or later, with Compare two models), NLPsych carries over the source and length policy, aligns documents, saves the second representation, and opens the comparison.

> **What this establishes:** You should have two source-aligned representations and a comparison describing where their global geometry, neighborhoods, or individual documents differ.

## Choose text and a compatible encoder

The model catalog describes supported SentenceTransformer encoders, language coverage, context limit, output dimension, license, local installation state, and approximate download size. NLPsych never silently downloads or switches a model. A custom Hugging Face identifier must already be installed locally and remains the researcher's responsibility to verify.

## Curated model comparison

- **MiniLM L6 · English:** 256-token context · 384 dimensions · about 91 MB · Apache-2.0. NLPsych's fast default for ordinary English responses.
- **MPNet · English:** 384-token context · 768 dimensions · about 438 MB · Apache-2.0. A larger English sensitivity comparison, with higher CPU and memory cost.
- **Granite small English R2:** 8,192-token context · 384 dimensions · about 95 MB · Apache-2.0. The most accessible curated option for substantially longer English responses.
- **Nomic Embed v1.5 · deferred:** 8,192-token context · 768 dimensions · about 547 MB · Apache-2.0. It currently requires remote model code under NLPsych's pinned runtime, so it is documented but not downloadable in the app.
- **Multilingual MiniLM:** 128-token context · 384 dimensions · about 471 MB · Apache-2.0. Compact inference across 50 languages, but a short context window.
- **Multilingual E5 small:** 512-token context · 384 dimensions · about 471 MB · MIT. Supports roughly 100 languages; NLPsych uses its documented symmetric-task query prefix.
- **Granite 97M multilingual R2:** 32,768-token context · 384 dimensions · about 195 MB · Apache-2.0. The compute-conscious long-context multilingual choice, with enhanced training support for 52 languages.
- **Granite 311M multilingual R2:** 32,768-token context · 768 dimensions · about 623 MB · Apache-2.0. A larger multilingual alternative when local compute and memory permit.
- **Qwen3 Embedding 0.6B:** 32,768-token context · 1,024 dimensions · about 1.2 GB · Apache-2.0. Broad multilingual coverage with the highest CPU and memory cost in this curated list.

## Practical selection guidance

- Begin with MiniLM L6 for English data when responses fit comfortably and you want a fast, reproducible first representation.
- For long English responses, Granite small English R2 increases context substantially without a large download.
- For multilingual data, choose a model whose stated language coverage includes the study languages; broad coverage does not guarantee equal performance in every language.
- Granite 97M multilingual R2 is the accessible long-context multilingual starting point. The 311M Granite and Qwen options require more memory and CPU time.
- Treat a second model as a sensitivity analysis. Do not select a model solely because it is larger or has a longer context window.

> [!WARNING]
> **Context is a capacity, not a promise.** A larger context window prevents forced truncation, but it does not guarantee that very long responses are represented better, remove length effects, or establish validity for a psychological construct.

## Length handling is separate from length variability

- **Automatic:** Uses ordinary encoding when text fits; over-limit text uses token-weighted chunks so content is retained.
- **Preserve full text:** Uses token-weighted chunk aggregation for over-limit documents.
- **Beginning only:** Uses the initial token window and records estimated information loss. Explicit acknowledgement is required when content is dropped.
- **Equal-weight sections:** A more specialized policy in which each chunk contributes equally, including a shorter final chunk.

> [!WARNING]
> **Interpret carefully.** Chunking addresses model token limits. It does not by itself remove associations between document length and semantic content. Unit-vector normalization changes vector magnitude, not how much text was represented.

## Compare aligned representations

Choose a saved baseline and either another saved representation or another installed model. NLPsych carries forward source text and length settings, creates the alternate when necessary, aligns shared observations, and focuses the saved comparison.

- Global geometry summarizes whether pairwise relationships are broadly preserved.
- Nearest-neighbor overlap summarizes local agreement.
- Per-document displacement identifies narratives whose neighborhoods change most.
- These diagnostics describe sensitivity to representation choice; they do not declare one model scientifically correct.

## How to read the comparison without choosing a winner too quickly

1. Start with the plain-language interpretation, which combines the reported metrics rather than presenting a single score as decisive.
2. Use global agreement to ask whether the broad shape is similar, and neighbor overlap to ask whether local document neighborhoods are similar.
3. Inspect the most displaced documents. Differences may reveal domain language, very long responses, negation, or model-specific sensitivity.
4. Prefer a model because its language coverage, intended use, robustness, and downstream validation fit the study—not merely because one agreement statistic is higher.

## References and further reading

- [Language methods and diagnostics](../methods/language.md)
- [SentenceTransformers model and embedding documentation](https://www.sbert.net/docs/)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MPNet model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- [IBM Granite embedding model cards](https://huggingface.co/collections/ibm-granite/granite-embedding-models)
- [Multilingual E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)
- [Qwen3 Embedding model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
