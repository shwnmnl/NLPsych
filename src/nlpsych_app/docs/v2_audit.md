# V2 foundation audit and V1 reference

The audited baseline is commit `1dda92b`, preserved on `v1-reference`. V2 work
belongs to `v2-foundation`; it must not be merged into the reference branch as
part of foundation development. The findings below describe the baseline before
the V2 shell and package additions. They distinguish existing behavior from
future scientific changes.

## Current repository

| Area | Baseline structure and behavior |
| --- | --- |
| Python package | Flat public modules in `src/nlpsych`: `descriptive_stats.py`, `embedding.py`, `topic_modeling.py`, `modeling.py`, `report.py`, `utils.py`. `__init__.py` exports these APIs. |
| Streamlit | `src/nlpsych_app/app.py` is a roughly 3,000-line `main()` with six tabs and nested helpers. `streamlit_app.py` routes Main and Docs; `launch.py` provides the installed console entry point. |
| Descriptives | spaCy token filtering, counts, lexical/POS metrics, combined/per-column summaries, Markdown and LaTeX tables. |
| Language | SentenceTransformer encoding with source/index metadata; PCA, UMAP, t-SNE projections; configurable Plotly scatter figures. |
| Structure | BERTopic fitting, c-TF-IDF representation updates, assignments, summaries, probability handling and plot dispatch. |
| Modeling | Classification/regression task detection and overrides; sklearn pipelines, CV, inner tuning, permutation tests and multiple-comparison corrections. |
| State | Singleton result/configuration entries in Streamlit session state. `topic_state.py` provides mapping-based reset/storage helpers. No project registry or multiple named saved results. |
| Reporting | `report.py` returns HTML and Markdown for one session's descriptives, projection and models. Topic results are absent. It has no general result registry or shared report-section model. |
| Documentation | `README.md` introduces usage; `docs/project_overview.md` contains user/developer and methodological orientation; `docs/testing_plan.md` is a staged coverage plan; `pages/Docs.py` renders documentation. |
| Tests | 71 baseline test functions across 14 test modules, including parameterized tests. Most fixtures are synthetic in-memory DataFrames or fake external model objects. |
| Data | `demo_data/nlpsych_dp_demo.csv` is the only committed CSV fixture. It contains report text and three study variables, and is useful for manual compatibility checks. |

The testing plan predates current embedding, report, and launch tests, so its
coverage-gap list is not a current coverage report. Do not infer statement or
branch coverage from counts of test functions.

## Existing boundaries and duplication

Core scientific modules already avoid importing Streamlit. Keep those public
entry points stable and add modules incrementally. Installation is still coupled:
`pyproject.toml` requires Streamlit and the full NLP/model stack, and top-level
package imports eagerly import scientific modules. A future dependency-extras
change needs separate installation/import tests.

The baseline app retains scientific workflow decisions:

- Its nested `_detect_task` duplicates `modeling._detect_task`.
- It defines model choices and parameter-grid parsing.
- It averages embeddings across source text columns for combined modeling.
- It orchestrates independent models by source text and constructs correction
  families across sources/targets.
- It aggregates duplicate row labels during projection color alignment.

The package owns embedding and BERTopic plotting functions, while the app owns
permutation histograms and much projection styling. Keeping Plotly figure
generation in a reusable helper is compatible with independent Python use;
Streamlit-specific display calls belong in the app.

Report generation is in the package but duplicates HTML/Markdown composition and
contains legacy tab labels. It accepts singleton result tables rather than saved
analysis objects. Preserve its content/API during foundation work and introduce
structured project results alongside it.

## Incremental foundation architecture

Add package `data` inspection/derivation and `shared` diagnostic/result contracts;
add app state, reusable components, Data page and plotting helpers. Retain the
flat scientific module names and bridge existing analysis pages into the shell.
Central state can be introduced incrementally because topic-state helpers
already accept ordinary mutable mappings and the analytical APIs accept explicit
inputs. A compatibility adapter should isolate legacy session entries from
project-level dataset/role/derived-variable ownership.

The requested directory sketch is conceptual. Creating a new `modeling/` package
in place of the existing `modeling.py` would add import risk without a foundation
benefit. Keep that migration out of this phase. The second supplied request
assumes foundation work already exists; the audited repository does not satisfy
that premise. Treat its Measures/Language/Structure/Modeling expansions as later
focused phases after this foundation.

## Deterministic baseline fixtures

| Behavior to preserve | Existing fixture/check and useful extension |
| --- | --- |
| Descriptive statistics | `test_descriptive_stats_core.py`: small two-column text corpus and blank English spaCy pipeline; exact counts and combined/per-column totals. `test_descriptive_summary_table.py`: synthetic row metrics and aggregate dictionaries. |
| Text preprocessing | Extend the blank-spaCy corpus with blank/missing values, punctuation, digits, stopwords, repeated words and lemma fallback. Keep model-free automatic V2 counts separately named/documented. |
| Embedding alignment/dimensions | `test_embedding.py`: fake encoder with ordered source/index metadata, missing/non-string text, empty input and reducer doubles. Fixed numeric arrays support PCA invariance checks without downloading models. |
| Cross validation | `test_modeling_task_control.py`: seeded numeric fixtures; `test_modeling_auto_cv_workflow.py`: explicit nonconsecutive row IDs, missing labels/groups and controlled splitters. Add group-disjoint actual fold checks when grouped methods change. |
| Model scores | `test_modeling_core.py`: pipeline order, score direction, invalid fold score; task-control fixtures run small actual estimators. Preserve primary/extra metric distinctions. |
| Permutations | Controlled permutation-score sequence verifies add-one p-values and smaller-is-better direction. A tiny seeded actual regression run can verify repeatability when permutation code changes. |
| Topic helpers | `test_topic_modeling.py` and `test_topic_modeling_edges.py`: fake model documents, probabilities, outliers, representative docs and plot routing; no semantic topic-label snapshots. |
| Report content | `test_report.py`: synthetic descriptive/model outputs and config dictionaries. Assert important content, not full markup snapshots; freeze the clock for full deterministic exports. |
| V2 Data | `test_data_workspace.py`: synthetic verbal reports, Unicode text, missing/blank responses, repeated participant IDs, item-family names, imbalance, schema errors and derived-column collision/alignment checks. |

No participant text is copied into new fixtures. Tests should verify scientific
behavior and data alignment, rather than requiring analytical methods to be
rewritten to accommodate tests.

## Known V1 risks preserved for explicit later work

1. Group-aware CV still uses unrestricted label permutations in
   `modeling._perm_test`. It does not supply a repeated-participant permutation
   design. Retain the baseline implementation and disclose this limitation until
   a deliberate inferential redesign.
2. `get_st_model_base(..., allow_download=False)` calls the same loader as the
   download-enabled path; this flag does not itself enforce offline loading.
3. Descriptive vocabulary/POS dictionaries use `(source_column, index)` keys.
   Duplicate input row labels can overwrite these dictionaries. V2 Data APIs
   require stable unique row identities rather than silently resetting them.
4. Embedding model loading precedes empty-text detection. Avoid model downloads
   during baseline tests by using fake loaders; do not silently change V1 behavior.
5. The report clock and dependency/model revisions affect reproducibility. V1
   tests assert relevant content; V2 saved provenance must record configuration,
   input identity and software versions.
6. HTML report strings interpolate column/target names. Future export hardening
   should escape user-provided text without changing numerical interpretations.

## V2 automatic Data inspection rules

`nlpsych.data.audit_dataset` performs no network requests, model fitting, language
inference or deletion. Its column-role assignments are editable suggestions.

- Names resembling participant/subject/respondent IDs suggest `identifier` when
  observed values are unique and `group` when values repeat. Repeated IDs trigger
  a unit-of-analysis diagnostic; no grouping is automatically applied to models.
- At least two numeric columns with the same prefix and numbered suffix suggest
  an item family. Names are ordered by their numeric suffix. This does not imply
  common item ranges, reverse-keying, construct membership or scale validity.
- Numeric variables with at most ten observed values suggest categorical use;
  others suggest continuous use. Boolean variables suggest categorical use.
  Users must confirm outcomes and roles themselves.
- String columns with text-like names, median word count at least four, or
  median length at least forty characters suggest text use. Other all-string
  columns suggest categorical use. Empty and mixed-type columns remain unknown.
- The categorical imbalance flag means at least 80% of observed values fall in
  one category, with at least two observed categories. This is a descriptive
  heuristic, not a universal modeling criterion.
- Duplicate counts count additional occurrences after the first. Text duplicates
  are exact, case-sensitive matches among nonblank strings in candidate text
  columns. Blank strings and missing values are reported separately.
- Language is explicitly `unknown`; there is no reliable language detector in
  this inexpensive foundation audit.
- Empty datasets produce an action-required diagnostic. Constant columns, mixed
  types, missing values and infinite numeric values generate diagnostics.
  Duplicate/non-string/empty column names, missing/repeated/MultiIndex row IDs
  and nonscalar cells raise clear schema errors.

`derive_text_variables` returns new columns with the same row index and a
definition for each output. It never overwrites an existing column or converts
non-string observations to text. Missing observations remain missing. Blank
text has zero word/sentence counts, while character count includes whitespace.

The `unicode-counts-v1` method counts Unicode letter/number sequences as words,
allowing apostrophes within a word. Hyphens/underscores separate words. This is a
transparent heuristic, not a language-specific tokenizer: a contiguous Chinese
or Japanese string can count as one token. Character counts use Unicode code
points, not bytes or grapheme clusters. Sentence counts use punctuation
(`.!?。！？`) and newline boundaries, counting segments that contain a word; this
can split abbreviations and decimals. `log_word_count` is the natural logarithm
of `1 + word_count`. These definitions and a method version are included in
provenance. Existing spaCy descriptives remain available separately and may
produce different counts by design.
