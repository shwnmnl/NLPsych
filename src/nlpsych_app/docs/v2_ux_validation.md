# V2 cross-workspace review and synthetic validation

This records an automated and source-level review of the V2 application.
It is **not** a report of target-audience user testing, browser accessibility
certification, or a production capacity benchmark.

## Review scope and evidence

The review used Streamlit AppTest, numerical reference tests, source inspection
and deterministic synthetic tables. The target environment was the local
NLPsych conda environment. Tests did not download embedding models and used
precomputed synthetic matrices and fake topic fits for Structure workflows.

The focused test command is:

~~~sh
conda run -n NLPsych python -m pytest \
  tests/test_v2_edge_cases.py tests/test_data_exploration.py \
  tests/test_workspace_rendering.py tests/test_structure_v2.py -q
~~~

Other numerical and end-to-end suites cover Measures, Language, Modeling,
project state, reporting and V1 regression behavior. The release checklist
should record their complete run separately; passing this focused group does
not substitute for the complete suite.

## Interface review

| Area | Evidence and remaining limits |
| --- | --- |
| Navigation | Top-level workspaces are independently selectable. Dataset loading and project naming remain in the shared sidebar. Canonical-shell integration tests navigate the synthetic project across workspaces. |
| Analysis identity | Data displays source/derived variables and roles. Language names representations; Structure selects named upstream representations and saved references; Modeling names predictor sets and outcomes. Saved results retain their inputs and settings. |
| Results versus diagnostics | Data has Dataset/Descriptives/Explore; Measures uses Setup/Results/Diagnostics; Structure separates Discovery/Validation/Saved solutions; Modeling places results and checks in separate areas. V1 controls remain explicitly identifiable. |
| Terminology | New controls distinguish HDBSCAN persistence from resampling stability, original-space geometry from display projections, and conditional prediction intervals from training uncertainty. No shared coefficient-quality thresholds are introduced. |
| Empty states | AppTest exercises Data, Measures, Language, Structure and Modeling with an empty typed frame, one observation, and constant/all-missing variables. Unavailable operations provide an explanation rather than requiring the user to finish a previous workspace. |
| Loading states | Model loading/encoding, factor estimation and prediction evaluation use explicit spinners. Structure reruns show completed/total progress. No expensive model fit starts merely because a configuration widget renders. |
| Errors and warnings | Shared diagnostic severity controls presentation. Invalid scoring names, insufficient class/group support and undefined cluster geometry fail explicitly. Failed Structure reruns remain visible in saved audit tables. |
| Advanced settings | Scientific settings are grouped in Advanced containers; figure styling uses Appearance controls where implemented. Dense V1 controls remain available in separately identified workflows. |
| Tables and figures | New result tables include sample sizes, missingness or support where needed. Exploratory Data figures support downloadable HTML and SVG through the Plotly toolbar. Saved figures retain configuration and input provenance. |
| Typography and spacing | The shell sets one restrained heading/spacing system. Source inspection found no custom keyboard-interaction layer. Actual visual readability and narrow-screen spacing have not been verified in a rendered browser. |
| Accessibility | Native Streamlit buttons, selectors, labels and form controls are used. AppTest verifies rendered controls and transitions, not focus order, keyboard operation, screen-reader announcements, contrast or color-vision accessibility. Those require browser and human checks. |
| Responsiveness | Wide tables use native scrolling and controls use Streamlit columns. Mobile/narrow-window usability and long-label clipping require a browser review. |

The three intended questions—what is being analyzed, what was found, and what
the checks support—are represented in the new workspace structure. Whether
non-ML researchers interpret those distinctions correctly remains untested.

## Defects found and addressed during the review

- A real category named "(missing)" could be merged with missing grouping
  values in Data plots. Missing placeholders now avoid existing category names
  and are recorded with saved figure settings.
- Numeric and textual group values with the same display string, such as
  integer 1 and string "1", could be collapsed by string conversion. Mixed-type
  grouping labels now include their scalar types and issue a diagnostic.
- Grouping variables called x, value, mean or density could overwrite computed
  regression or KDE columns. Group/panel labels are kept distinct from
  statistical coordinates and covered by grouped/faceted plot tests.
- Empty pandas StringDtype columns could trigger an invalid reduction in
  dataset validation. The shared data checks now handle empty and all-missing
  extension columns using explicit scalar predicates.
- Malformed Unicode could leak a raw encoding exception from dataset hashing.
  The shared hash layer now rejects it with a ValueError before project state
  changes; valid accented, CJK and emoji input is retained.
- Modeling could reuse a V1 embedding cache from another model, row order or
  text selection. The legacy adapter verifies model settings, document
  identities and actual text cells before reuse.
- UMAP sensitivity settings could be offered for a PCA Structure reducer.
  The UI now conditions those choices on the fitted method, and the package
  rejects irrelevant reruns.
- Bootstrap duplicate rows could occupy several geometric representative
  slots. The centroid retains bootstrap weighting, while representative
  selection now collects distinct original document identities.
- Bootstrap or parameter sensitivity could inadvertently alter the fitting
  seed as well as the intended perturbation. Those fits now keep the reference
  seed; seed sensitivity alone changes the fitting seed.

## Synthetic edge coverage

The focused cases include empty StringDtype schemas, one-row data,
all-missing columns, constant values, blank text, repeated text and participant
IDs, valid multilingual text, malformed Unicode, conflicting scoring output
names, rare classes, too few groups for validation, missing category labels,
mixed scalar group types and regression/KDE coordinate-name collisions.

Structure-specific tests include all-noise/one-cluster/all-singleton solutions,
raw HDBSCAN to BERTopic label mapping, perfect label permutations, split
topics, unmatched candidates, reference topics absent from resamples, no
shared support, duplicate bootstrap identities with conflicts/ties, bounded
rerun failures, saved bootstrap replay and representative identity uniqueness.

Numerical comparisons use hand-computable NPMI/Jaccard examples,
scikit-learn cluster indices, polynomial least-squares reference lines,
interval widening with confidence level, and approximate KDE integration.
Projection tests verify bounded, deterministic sample identities.

These tests deliberately do not assert that coefficients are substantively
valid because they are large or that a rendered chart has been understood.

## Data audit timing

Single measured runs used macOS 12.5 x86_64, Python 3.11.13,
NumPy 1.26.4 and pandas 2.3.1. Imports were completed before timing.
The six-column synthetic table included paired participant IDs, a two-sentence
report with accented/CJK text, 1% missing and 1% blank reports, an imbalanced
category, one numeric outcome and two numeric items.

| Rows | Dataset audit | Text derivation | Complete project load, audit and derivation | Source frame deep size | Derived frame deep size |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.348 s | 0.151 s | 0.623 s | 3.712 MB | 0.360 MB |
| 100,000 | 3.183 s | 1.450 s | 6.136 s | 37.117 MB | 3.600 MB |

These are observations from one environment and fixture, not runtime
guarantees. Frame sizes use pandas deep memory accounting, not peak resident
memory; repeated shared strings can be counted more than once. They exclude
Streamlit rendering, browser serialization, downloads, tokenization,
embedding generation, projection fitting, topic fitting and modeling.
Shared hashing was hardened subsequently; a future release benchmark should
repeat the measurement for the final release build.

## Performance and cache review

Uploading identical bytes is checked by the shell before reloading the
project. Dataset revisions invalidate legacy result caches. Saved results
track input hashes and upstream analysis dependencies. Language resources are
cached and identical recorded representation requests can reuse a saved
representation.

Data previews display at most 1,000 rows; downloads include all rows.
Projection pairwise diagnostics default to 500 observations with a permitted
maximum of 2,000. Their sampled identities and seed are recorded. Structure
silhouette defaults to 2,000 assigned observations; repeated Structure fits
are bounded to twenty per batch.

These bounds do not make every operation cheap: Data summaries can scan all
selected values, exact PCA still fits the full representation, and topic
discovery fits the declared corpus. ProjectState.frame constructs a working
dataframe with derived columns; several views request such copies on a rerun.
Saved representations and fitted models are session objects, and saving
independent analyses copies their results.

A 100,000 by 768 float64 matrix alone occupies about 614 MB. A batch retaining
many fitted models and embedding matrices can therefore require several GB,
even when its number of reruns is bounded. Structure now checks an embedding-copy
estimate against a configurable 512 MiB default budget before fitting; this is a
lower bound, not a promise about total process RAM. Full-model peak memory and
100,000-document browser/model workflows were not measured in this review.
Use the final release checklist to distinguish the tested audit size from
untested end-to-end model capacity.

## Remaining release checks

Final implementation adds session-local draft-control restoration and an AppTest
that changes model and local-file controls, leaves Language, and returns with both
values retained. Edited tables also retain a draft snapshot. Measures conditionally
surfaces repeated-observation limitations and routes multiple scored variables to
Data associations. These checks cover the declared workflows; they do not establish
that every browser interaction has been observed.

Before claiming a broadly usable preliminary public release, complete:

1. Browser checks for keyboard traversal, visible focus, accessible labels,
   contrast, narrow layouts and large result tables.
2. Lightweight observed sessions with target-audience researchers. Ask them
   to upload/audit data, score a scale, generate a representation, interpret
   projection/topic checks, choose grouped CV, compare a baseline, explain
   conditional uncertainty and export a report.
3. Record comprehension mistakes separately from mechanical task completion,
   especially cases where a valid-looking output is interpreted incorrectly.
4. Measure final-build performance and peak memory on representative long
   documents and larger saved-model workflows; do not extrapolate this audit
   benchmark to embedding/model throughput.
5. Keep unsupported methods visible in the capability documentation. The
   current two-step mixed-correlation EFA must not be described as CFA or a general
   ordinal SEM implementation, and future measurement-invariance work
   must not be inferred from the existence of grouping variables.

No messages were sent to external test participants, no browser accessibility
results were inferred from AppTest, and no public release was performed as
part of this review.
