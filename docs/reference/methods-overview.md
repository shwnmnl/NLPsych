# Methods overview and limits

The method notes state the computations, libraries, defaults, assumptions, limitations and
reporting details behind each analysis. Each one sits under its area's guide; the ideas they rely on
are explained in the concept pages, starting with [How text becomes data](../concepts/text-as-data.md)
and [How prediction works](../concepts/prediction.md).

| Analysis | Implementation and complete methods |
|---|---|
| Dataset audit and basic text counts | `nlpsych.data`; [Data methods](../methods/data.md#dataset-audit) |
| Numeric summaries, KDE, correlations and OLS confidence bands | `nlpsych.data.exploration`; [Data methods](../methods/data.md#data-exploration) |
| Questionnaire scales, reliability and EFA | `nlpsych.measures`; [Measures methods](../methods/measures.md) |
| Token handling, PCA, reducer diagnostics and representation comparison | `nlpsych.language`; [Language methods](../methods/language.md) |
| Topic and cluster diagnostics, size search, bootstrap matching and sensitivity | `nlpsych.structure`; [Structure methods](../methods/structure.md) |
| Predictive models, baselines, folds, tuning, metrics, permutations and intervals | `nlpsych.prediction`; [Modeling methods](../methods/modeling.md) |
| Structured reporting, the paper draft, manifests and replay | `nlpsych.reporting`; [Reporting methods](../methods/reporting.md) |

Works cited across these notes and the guide are listed in [References](references.md). Reviewers
checking a project file should start with [For reviewers](for-reviewers.md).

## Scope and limits

A validated CFA/SEM engine, multilevel measurement models, general repeated-trajectory
permutation trees, automatic threshold optimization and full refit bootstrap uncertainty are not
claimed. Polychoric and polyserial correlations for exploratory factor analysis use NLPsych's
own two-step estimator, so far checked against simulated data rather than established software
(see [Measures methods](../methods/measures.md)). Residual permutation is implemented for one case only:
the Freedman–Lane test of whether one predictor set adds to another (see [Modeling
methods](../methods/modeling.md)). Where a method has a narrower scope than its name suggests, its note and
the interface say so. No heuristic warning or coefficient threshold is a universal judgment of
validity.

Automated tests establish behavior on explicit numerical fixtures; they do not establish
construct validity, model transportability, or comprehensibility to actual research users.
