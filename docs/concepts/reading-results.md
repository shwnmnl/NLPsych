# What the evidence does—and does not—support

NLPsych exposes diagnostics and provenance, but software cannot decide construct validity, causal interpretation, exchangeability, or the appropriateness of a research design.

## Guided example: Before writing the Results section

You found visible groups on a map, interpretable topics, alpha above .80, and above-baseline cross-validated prediction. It is tempting to combine these into one strong story.

1. Write one sentence stating exactly what each analysis measured. Do not use the topic model as validation of the questionnaire or the reliability coefficient as validation of the topics.
2. List which choices were made before results were viewed and which were chosen after exploration.
3. Check alternative representations, projections, topic configurations, scoring rules, and validation schemes that were scientifically plausible.
4. Describe held-out predictive performance as prediction. Do not replace “predicted” with “caused,” “explained,” or “diagnosed.”
5. State sample, language, model, missingness, dependence, and privacy limitations that affect transportability.

> **What this establishes:** A cautious account may be less dramatic, but it tells readers which observations are robust, which are exploratory, and which claims the design cannot support.

## Representations are measurements with assumptions

Embeddings compress patterns learned from a model's training data. Semantic proximity is not logical truth, causal structure, clinical equivalence, or proof that a construct has been measured. Language, domain, demographics, text length, and model training data can all affect the geometry.

## Exploration and confirmation

- A PCA map is a projection, not the high-dimensional space itself.
- Topic models organize co-occurrence and geometry; researcher interpretation remains necessary.
- Selecting a model, topic solution, outcome, or metric after inspecting results changes the evidential status of later claims.
- Predictive association is not causal effect, and above-baseline performance is not automatically practically meaningful.
- Reliability is not validity, and factorability diagnostics do not select the correct substantive model.

## Privacy and responsibility

Free text can contain direct identifiers and sensitive information even when ordinary ID columns have been removed. Review consent, governance, data minimization, model licenses, representation bias, and disclosure risks before analysis or sharing.

> [!WARNING]
> **Alpha software.** Verify important findings independently, retain source data and environment records, and inspect saved diagnostics before using results in consequential decisions.

## What these methods do not prove

- Semantic similarity does not prove psychological equivalence.
- A visible cluster does not validate a construct or population taxonomy.
- Prediction does not by itself establish causation or practical importance.
- A model trained on broad internet or literary text may not represent specialized or culturally specific language well.

## Exploration, confirmation and provenance

Exploration helps develop questions. Confirmation requires a design that accounts
for how hypotheses and models were chosen. Saving alternatives preserves the actual
analysis history; it does not itself make a procedure confirmatory. Provenance records
inputs, settings, versions and seeds so results can be inspected and reproduced.
Scientific interpretation remains the researcher's responsibility.

## Reproducibility and replay

**A report is a record of procedures and results.** Descriptive numerical results,
exploratory analyses, validation diagnostics, and assumptions remain distinct.
Methods prose describes what the software did, not whether a construct is valid or
a model's performance is scientifically useful.

**Reproducibility has dependencies.** Matching the dataset and configuration is
necessary, but model files, library versions, optimization behavior and hardware can
also affect output. A recorded seed does not ensure bitwise equality across all
environments. A model with an unresolved immutable revision remains visibly
conditional; replay cannot manufacture a missing revision.

**Saved analyses form a dependency graph.** Projections and Structure analyses use
saved representations. Stability analyses use a saved discovery solution. Prediction
can use representations, deterministic scores, and factors that are refitted within
training folds. Replaying a dependent result first reconstructs its required inputs.

**A manifest is data, not an executable notebook.** Replay selects from explicitly
implemented package adapters. The system never evaluates Python expressions from
JSON, imports a user-specified callable, or loads pickled estimators.

## References and further reading

- [Methods overview and limits](../reference/methods-overview.md)
- [Poldrack, Huckins, & Varoquaux (2020): prediction evidence](https://doi.org/10.1001/jamapsychiatry.2019.3671)
