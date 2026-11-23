# V2 implementation and validation record

Baseline: `1dda92b` on `main`, preserved as `v1-reference`. All V2 work is on
`v2-foundation`; V1 has not been merged into or rewritten. Both original requests
are retained beside this record. The preliminary distribution is **2.0.0a1**.

## Implementation status

| Phase | Delivered |
|---|---|
| 1. Foundation | Repository audit; preserved reference; canonical shell; independent workspaces; typed project/results/diagnostics; automatic Data audit, roles, counts, summaries and plots; derived-variable propagation |
| 2. Measures | Editable scale/subscale specifications, preview/export, missingness/reversals/prorating/transforms, alpha/omega/item diagnostics, Pearson/Spearman EFA, KMO/Bartlett, parallel analysis/MAP, rotations, residuals and scores |
| 3. Language | Model/tokenizer provenance, token preview, explicit truncation/chunk strategies, named representations/cache matching, PCA spectrum, projection fidelity/robustness and aligned representation comparisons |
| 4. Structure | Preserved topic discovery, original-space cluster diagnostics, topic quality, bounded seed/bootstrap/parameter reruns, individual-topic matching/coverage and memory guard |
| 5. Modeling | Regression/binary/multiclass metrics, common-split baselines and predictor blocks, repeated/grouped/nested CV, training-only transforms and factor estimation, paired uncertainty, restricted permutations and explicit correction families |
| 6. Saved analyses | Rename, reopen, compare, duplicate/edit/replay configurations, report inclusion, deletion/export and transitive stale-dependency detection |
| 7. Reporting | Structured restrained reports, recorded methods, figures/tables, lossless optional data export, manifests and allowlisted package-only reproduction scripts |
| 8. Documentation | User guide, concepts, methods reference with definitions/citations, module guides and developer migration guidance; packaged application help |
| 9. Application polish | Shared controls/results/diagnostics, advanced/appearance settings, empty/error states, persistent draft controls and a documented cross-workspace UX review |
| 10. Validation/release preparation | Numerical references, V1 regression and synthetic edge cases, AppTest workflows, reproduction subprocess checks, clean distribution build workflow and prepared human testing protocol |

The code implementation and automated release preparation are delivered. Observed
researcher usability sessions, browser accessibility checks and deployment-scale
real-model validation remain release gates; they have not been represented as
completed. The approved visual mockup was not supplied, so the written visual
principles governed the shell.

## Validation evidence

- Baseline before migration: **75 passed, 1 skipped**. The BERTopic skip was caused
  by the environment's compiled-cache path; a writable `NUMBA_CACHE_DIR` enables it.
- Final full suite on Python 3.11: **222 passed**, no skips, in 60.88 seconds.
  Two upstream Click deprecation warnings originate in spaCy/weasel.
- Wheel/source archive inspection and installed-resource smoke checks are recorded
  alongside the local artifacts after building.
- Original flat V1 analytical modules have no diff against `v1-reference`.
- New fixtures are synthetic; model/tokenizer tests use fakes without downloads.
  Actual UMAP, t-SNE, BERTopic, sklearn and statsmodels integrations are also tested.
- Generated replay executes in a separate process with Streamlit imports prohibited.
- Build outputs live in `dist/v2`; no package has been published and no branch pushed.

See [release validation](../release_validation.md), [UX review](../v2_ux_validation.md)
and [testing workflow](../testing_plan.md) for evidence, methods and manual gates.

## Explicit scientific boundaries

- CFA, polychoric/mixed correlations and measurement invariance are documented as
  unsupported pending separately validated estimators. Repeated-data prompts do not
  claim that a multilevel measurement model has been fitted.
- Prediction intervals summarize conditional out-of-fold resampling, not complete
  model-refit uncertainty; ordinary CV folds are not treated as independent studies.
- Factor transformations are refitted within training folds. Factor index/sign can
  change between fits and does not establish construct identity.
- Restricted permutation requires explicit exchangeability confirmation. General
  exchangeable-block trajectories are not inferred from a grouping column.
- Cluster/projection stability and topic coherence do not establish psychological
  construct validity; no universal qualitative coefficient thresholds are applied.
- External cluster-label representation comparisons are marked non-replayable when
  their label inputs were not recorded. Model replay requires compatible model files.
- Large-data audit benchmarks do not establish full model/browser capacity. The
  Structure embedding-copy budget excludes additional fitted-model and process RAM.

## Preservation and migration

V2 APIs are additive packages. `prediction` avoids shadowing the established
`nlpsych.modeling` module. The original UI is preserved in an explicit legacy adapter;
legacy caches are invalidated on relevant project revisions. New workflows use
named immutable saved snapshots and dependency fingerprints. Full arbitrary-model
disk persistence is deliberately replaced by declarative, inspectable replay bundles.
