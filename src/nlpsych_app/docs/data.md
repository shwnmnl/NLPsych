# Data workspace

Data is the entry point to the shared working dataframe. It audits the uploaded
table, lets you confirm how variables should be used, creates transparent text
descriptives, and provides general exploratory plots.

## Load a dataset

Upload CSV, TSV, or XLSX from the landing page, or choose the synthetic demo. Main
workflow tabs appear only after a dataset has loaded. The original upload remains
separate from derived variables created later in Measures, Language, or Structure.

The sidebar shows the active dataset and offers **Export working data**. That export
contains the uploaded variables plus currently applied derived variables.

## Dataset audit and variable roles

The Dataset tab reports row and column counts, missingness, duplicate rows, possible
identifiers, text candidates, numeric variables, and questionnaire-like item
families. Treat these as detection results rather than claims about variable meaning.
Findings are consolidated under **Needs a decision**, **Potential data problems**,
and **For awareness**. A finding can be left open, marked for correction, marked
not relevant, or documented as reviewed and intentionally retained. These responses
and optional notes are saved with the project and reset when their underlying data
change.

Confirm or override roles before downstream analysis. Roles determine where a
variable is offered:

- **Text** variables can be represented in Language.
- **Identifier** and **group** variables can define grouped validation.
- **Continuous**, **categorical**, **covariate**, and **outcome** variables appear in
  exploration and modeling controls.
- **Questionnaire item** variables can be grouped in Measures after a proposed or
  manually defined family is confirmed.
- **Exclude** keeps a variable out of ordinary selectors without deleting it.

Changing a source variable or its role can make dependent saved analyses stale.

## Diagnostics checklist

The audit is organized as a checklist. Address items that affect the intended
analysis, such as missing identifiers, unexpected text detection, duplicated rows,
or item columns outside their expected coding range. Some findings are descriptive
and require no correction.

Item-family suggestions use common numbered suffixes, optional reverse-item suffixes,
numeric-like coding, range compatibility, and penalties for time-point names. The
evidence and confidence are displayed. Names never establish a scale: accept, edit,
reject, or manually create a family before it appears in Measures. Reverse-looking
names are highlighted but never automatically reversed.

NLPsych does not silently remove rows, impute values, rewrite item coding, or assign
questionnaire roles from a name alone.

## Linguistic descriptives

NLPsych prepares linguistic descriptives during upload and adds every successfully
computed response-level measure to working data. Opening Descriptives therefore
shows results rather than a setup form. Basic counts include characters, words,
sentences, and logarithmic word count. Missing text remains missing; blank strings
can have zero counts.

For each text column, NLPsych can suggest a likely language from a deterministic
sample of sufficiently long responses. A confident supported suggestion supplies
the default automatically. Short, mixed, or unsupported text remains uncertain and
produces a compact resolution prompt without blocking model-free measures. Presets cover English, Spanish,
French, German, Portuguese, Italian, and Dutch. A custom installed spaCy package or
local pipeline is also accepted. Missing trained pipelines do not block surface
counts, and downloads occur only after the user presses the corresponding button.

The capability table states whether the selected pipeline provides tokenization,
sentence boundaries, lemmas, POS, morphology, and dependencies. Missing capabilities
produce unavailable measures rather than zeroes. POS composition uses all annotated
non-space tokens and therefore does not change when lexical stopword filters change.

Available descriptors include surface counts; TTR, MATTR, MTLD, and HD-D; lexical
density and function/content proportions; token and n-gram repetition; dependency
distance, tree depth, and clause summaries; and language-supported readability.
MATTR defaults to a 50-token window, MTLD requires at least 50 tokens, and HD-D
defaults to a 42-token sample. Short responses retain missing values for measures
that cannot be estimated. Missing text remains missing; blank text has zero counts
and undefined ratios.

All available response-level measures enter the canonical working dataframe by
default. **Manage derived text variables** can remove or restore selected measures
without changing uploaded data. Their language, pipeline, capabilities, settings,
and source-column fingerprints are retained as provenance for later modeling and
reporting. Corpus totals remain separate because repeating them on every response
would misstate their analytical level.

The complete text table is the authoritative metric inventory; it includes plain
definitions, availability, valid N, central tendency, and range. Response-level
values and corpus totals are available in separate collapsed views. The final
**Other numeric variables** table describes uploaded numeric values and missingness;
derived variables can be included explicitly. A compact categorical overview
replaces the former one-variable frequency selector. Detailed frequency figures
belong in Plots.

## Plots

Plots offers **Single figure** and **Multipanel figure** modes. Single figures retain
categorical faceting. Multipanel mode is an editable figure board: select one panel
to edit while the complete canvas remains visible. Up to four panels can independently
use histograms, densities, ECDFs, box/violin plots, count plots, scatters, correlation
matrices, or prepared POS composition. A current saved Data figure can also be
inserted. Every panel owns its variables, title, subtitle, axis labels, hover fields,
palette, primary color, background, grid, scale, mark styling, and statistical options.
Board controls affect only arrangement, overall dimensions, title, margins, panel
letters, legend behavior, and export scale.

For scatterplots, a fitted line and confidence band describe the selected model of
the conditional mean. They do not establish independence, causality, or a correct
functional form. Correlation matrices summarize pairwise associations and can use
different variables from different effective samples when missingness differs.

Interactive HTML and browser SVG export are always available. The optional
`nlpsych[publish]` installation adds Kaleido-backed PNG, SVG, and PDF preparation;
the interface explains when Kaleido or its browser runtime is unavailable. Saved
figures remain available to Project and Reports, and exported tables retain the
values used to build every panel.

## Canonical working data

Applied questionnaire scores, factor scores, linguistic variables, and topic
assignments join `ProjectState.frame`. This shared dataframe is what later workspace
selectors and **Export working data** use. Each derived variable records its inputs
and definition. Removing or replacing an input invalidates dependent variables and
saved analyses rather than silently reusing obsolete results.

## Common checks

- Confirm identifiers before grouped validation.
- Inspect item ranges before scoring questionnaires.
- Review missingness before interpreting changing sample sizes.
- Keep raw text variables assigned as Text if they will be represented later.
- Use clear names for derived variables because those names appear in Modeling and
  report prose.
