# Declare the generalization question before fitting

Two designs (predict one or more outcomes, or compare feature sets for one outcome) under two evaluation types (all-data cross-validation or a protected test set). Tuning and the valid statistical tests run by default.

How validation, leakage, metrics and permutation tests work is explained in [How prediction works](../concepts/prediction.md); this page is about running an experiment.

## Guided example: Ask whether language adds predictive information

You want to predict wellbeing_score. Age and condition are established covariates, and you have one saved text representation. Some participants contributed two responses.

1. Choose Does text add to what I have?. Select wellbeing_score as the outcome and age and condition as covariates, then use the preset Does text add to the covariates? It creates two feature sets, Covariates and Covariates + text, and compares the second with the first.
2. Because participants repeat, choose grouped validation and participant_id as the unit/group column. Otherwise one participant's language could appear in both training and evaluation data. Permutation tests then move whole participants: each participant's outcomes travel together.
3. Choose All-data cross-validation when you need held-out predictions for every eligible observation and have no untouched test cohort. Choose Development + protected test only when that test boundary can remain protected during decisions.
4. Leave tuning on (the default). Imputation, encoding, scaling, and tuning stay inside each training partition.
5. Check the Statistical tests panel: it lists what this design can test and why anything is unavailable. Run the experiment and first inspect eligible N, baselines, folds, and predictions before reading the tests.
6. Treat incremental evidence as evidence about this declared comparison—not as causality or proof that the language features measure a construct.

> **What this establishes:** The saved experiment should let another reviewer reconstruct who was evaluated, which folds were used, what was tuned, and whether embeddings improved held-out prediction beyond covariates.

## Two designs

- **Predict an outcome:** One set of predictors (variables, a saved text representation, or both) predicts up to six outcomes. Each outcome is tested against chance, with a multiple-test correction across outcomes.
- **Does text add to what I have?:** One outcome, two to four feature sets evaluated on the same rows and folds. Each set can include the shared covariates and/or one text representation. You name a reference and a comparison set in advance; that pair receives the formal test, and other pairs are descriptive.

## Two evaluation boundaries

<!-- figure: validation-boundary -->

- **All-data cross-validation:** Every eligible observation receives held-out predictions. It estimates cross-validated generalization but leaves no final untouched test set.
- **Development + protected test:** Reserves stable test membership before outcome exclusions. Preprocessing, selection, and tuning use development observations only; the protected test is evaluated deliberately.

> [!WARNING]
> **Repeated observations.** Use grouped validation when observations share a participant or other unit. With all-data cross-validation, permutation tests move whole participants: each participant's outcomes travel together, as a block, to another participant with the same number of rows. Tests that treat rows as independent (test-set permutation, bootstrap intervals, paired comparisons) are unavailable for grouped data.

## Training and evidence

- Imputation, categorical encoding, scaling, and supported feature transformations are fitted inside training boundaries.
- Tuning is on by default and nested within each outer-training partition. The penalty is searched over a wide grid (17 values on a log scale) because text embeddings often have about as many features as there are participants; untuned or narrowly tuned linear models can then badly overfit and report a large negative R² even when real signal exists.
- Dummy baselines match regression or classification tasks.
- Permutation tests refit the whole pipeline, tuning included, on every shuffled outcome. To keep this affordable the test statistic is the score of the first cross-validation repeat (computed identically for real and shuffled outcomes); the reported estimate still averages all repeats.
- A permutation test is only valid if rows (or whole groups) are exchangeable; the Statistical tests panel states the assumption it relies on.
- Repeat-to-repeat CV variation is descriptive partition variation, not a confidence interval.

## Which tests each design supports

- All-data cross-validation, any design: does each outcome or feature set predict better than chance? Permutation test (Ojala & Garriga, 2010).
- All-data cross-validation, compare design: does the comparison set beat the reference? Corrected repeated cross-validation t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004); ungrouped K-fold designs only.
- All-data cross-validation, compare design with grouped data: does the comparison set add to the reference? Freedman–Lane permutation test, moving the reference model's residuals between whole participants (Freedman & Lane, 1983). It needs a continuous outcome and a comparison set that contains everything in the reference.
- All-data cross-validation: no confidence interval for the performance estimate exists (Bates, Hastie, & Tibshirani, 2024); repeat-to-repeat spread is descriptive only.
- Protected test set, any design: test-set permutation test and a bootstrap interval for test performance, with the model held fixed.
- Protected test set, compare design: paired t-test on squared errors (regression) or exact McNemar test (classification) for the two named sets.
- Corrections (Holm by default) apply within each question: across outcomes for the chance tests, and across comparisons for the comparison tests.

> [!WARNING]
> **Small test sets.** A protected test set of a few dozen rows gives a noisy estimate: in NLPsych's own checks, one 48-row test set gave R² near 0 while cross-validation on the same data gave 0.35. Read the bootstrap interval, not just the point estimate.

<details>
<summary>What is saved</summary>

Experiments retain outcome and predictor definitions, eligible identities, fold assignments, preprocessing and tuning history, fold-level scores, predictions, baselines, requested statistical evidence, figures, diagnostics, and provenance needed for later inspection.

</details>

## References and further reading

- [Modeling methods and validation](../methods/modeling.md)
- [Poldrack, Huckins, & Varoquaux (2020): evidence for prediction](https://doi.org/10.1001/jamapsychiatry.2019.3671)
- [Pargent, Schoedel, & Stachl (2023): ML for psychologists](https://doi.org/10.1177/25152459231162559)
- [Cawley & Talbot (2010): tuning and selection bias](https://www.jmlr.org/papers/v11/cawley10a.html)
- [Kapoor & Narayanan (2023): information leakage](https://doi.org/10.1016/j.patter.2023.100804)
- [Ojala & Garriga (2010): predictive permutation tests](https://www.jmlr.org/papers/v11/ojala10a.html)
- [Winkler et al. (2014): restricted exchangeability](https://doi.org/10.1016/j.neuroimage.2014.01.060)
- [Bengio & Grandvalet (2004): CV variance](https://www.jmlr.org/papers/v5/grandvalet04a.html)
- [Nadeau & Bengio (2003): corrected resampled t-test](https://doi.org/10.1023/A:1024068626366)
- [Bouckaert & Frank (2004): repeated cross-validation tests](https://doi.org/10.1007/978-3-540-24775-3_3)
- [Freedman & Lane (1983): residual permutation](https://doi.org/10.1080/07350015.1983.10509354)
- [Bates, Hastie, & Tibshirani (2024): what CV estimates](https://doi.org/10.1080/01621459.2023.2197686)
- [Hawinkel, Waegeman, & Maere (2024): out-of-sample R²](https://doi.org/10.1080/00031305.2023.2216252)
- [Phipson & Smyth (2010): permutation p values](https://doi.org/10.2202/1544-6115.1585)
- [Benjamini & Hochberg (1995): false discovery rate](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
