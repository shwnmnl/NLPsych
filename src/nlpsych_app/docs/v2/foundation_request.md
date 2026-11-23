We are beginning a major V2 overhaul of NLPsych.

The current version should now be treated as functionally frozen and preserved as the reference implementation. Development for V2 should occur on a separate branch. Do not make speculative changes to the frozen version unless required for tests or compatibility.

The purpose of this first V2 phase is not to add the full set of planned analyses yet. It is to establish the application architecture, visual system, project state, navigation, and Data workspace that subsequent functionality will build upon.

The long term objective is to evolve NLPsych from a collection of accessible NLP analysis pages into a coherent research workspace for non machine learning experts working with verbal report data, psychometric variables, study variables, and modern language representations.

The Python package itself should remain usable independently of the graphical interface. Scientific logic should live in the package, while the Streamlit application should primarily manage configuration, state, interaction, and rendering.

## 1. Begin by auditing the current project

Before making substantive changes, inspect the entire current repository and summarize:

1. Current package structure
2. Current Streamlit application structure
3. Existing analysis modules
4. Existing plotting functions
5. Existing state management
6. Existing tests
7. Existing reporting architecture
8. Existing documentation structure
9. Places where scientific logic currently lives inside Streamlit code and should eventually be separated
10. Places where functionality is duplicated or overly coupled to the interface

Also identify any changes proposed below that would conflict with the current architecture.

Do not begin a large rewrite before completing this audit.

## 2. Preserve V1 as a reference implementation

The current behavior should be treated as the baseline against which V2 can be checked.

Where feasible, strengthen tests around existing analytical functions before altering them.

At minimum, identify representative fixture datasets that can be used to verify:

1. Descriptive statistics
2. Text preprocessing
3. Embedding dimensions and outputs where deterministic
4. Cross validation behavior
5. Model scoring
6. Permutation behavior
7. Topic modeling helpers where deterministic
8. Report content generation

The purpose is not to freeze every implementation detail forever. The purpose is to ensure that when V2 behavior changes, we know whether that change was deliberate.

Do not rewrite analytical methods merely to make testing easier.

## 3. Create a separate V2 development branch

Use a clearly named branch such as:

`v2-foundation`

or another similarly explicit name.

Do not merge into the frozen reference branch during this task.

## 4. Establish a cleaner package and application boundary

Move toward an architecture conceptually similar to:

```text
src/
    nlpsych/
        data/
        measures/
        language/
        structure/
        modeling/
        reporting/
        shared/

    nlpsych_app/
        state/
        components/
        pages/
        plotting/
        app.py
```

This is a conceptual target rather than a requirement to force this exact directory structure immediately.

The important principle is:

Scientific computation belongs in `nlpsych`.

Streamlit specific interaction and rendering belongs in `nlpsych_app`.

Avoid introducing Streamlit dependencies into core analytical functions.

Do not perform a destructive repository wide refactor purely for organizational neatness. Migrate incrementally where sensible.

## 5. Introduce central project state

V2 should behave as a research project workspace rather than a collection of disconnected pages.

Create a central project state abstraction that can eventually track:

1. Uploaded dataset
2. Dataset metadata
3. Variable roles
4. Text variables
5. Participant or grouping identifiers
6. Outcome variables
7. Questionnaire item families
8. Derived variables
9. Saved embeddings
10. Saved topic or cluster analyses
11. Saved models
12. Saved figures
13. Saved tables
14. Analysis warnings
15. Analysis provenance
16. Report inclusion status

Not every item needs full functionality in this first phase.

The important requirement is that the state model be designed so these objects can be added without redesigning the application later.

The Streamlit session state should not become an unstructured collection of unrelated keys.

Use typed structures or dataclasses where appropriate.

## 6. Redesign the application shell

Implement a new V2 application shell inspired by the approved interactive mockup and the following principles.

The application should feel like one continuous scientific workspace.

Use top level navigation approximately corresponding to:

1. Data
2. Measures
3. Language
4. Structure
5. Modeling
6. Report

These sections should remain independently accessible. Do not turn the application into a forced sequential wizard.

Each page should follow a common visual and conceptual anatomy where appropriate:

### Setup

Controls required to define the analysis.

### Results

The primary outputs, plots, and tables.

### Diagnostics

Warnings, assumptions, uncertainty, validation, provenance, and methodological checks.

Avoid mixing all controls, plots, tables, downloads, and warnings into a single undifferentiated vertical stack.

## 7. Establish a reusable design system

Create reusable Streamlit components or helper functions for common interface elements.

Examples include:

1. Section headers
2. Metric cards
3. Diagnostic cards
4. Warning panels
5. Success or validity panels
6. Analysis status indicators
7. Dataset summary components
8. Download controls
9. Advanced settings containers
10. Appearance settings containers
11. Empty state messages
12. Saved analysis cards
13. Provenance summaries

Use a restrained scientific visual style.

The interface should emphasize data and results more strongly than interface decoration.

Prefer:

1. Clear whitespace
2. Strong typography hierarchy
3. Restrained color
4. Consistent spacing
5. Visually secondary controls
6. Prominent results
7. Distinct but calm warnings
8. Readable statistical tables

Avoid unnecessary card nesting.

Avoid making the application resemble a generic business analytics dashboard.

Avoid decorative visual changes that do not improve comprehension.

## 8. Use progressive disclosure

Do not expose every possible setting at once.

Controls should generally be grouped into:

### Core settings

The small set of choices most users need.

### Advanced

Less commonly changed methodological settings.

### Appearance

Purely visual customization.

Preserve extensive figure customization where it already exists or is useful, but move visual controls away from the primary scientific workflow.

Do not remove functionality merely to simplify the interface.

## 9. Overhaul the Data workspace first

The current Overview and Descriptive Statistics sections should be combined into a single Data workspace.

This should become the first fully redesigned V2 module.

The Data workspace should contain three conceptual areas:

### Dataset

Answers:

What kind of dataset is this?

What variables are present?

Are there structural or quality issues?

### Descriptives

Answers:

What are the basic properties and distributions of the text and other selected variables?

### Explore

Answers:

What relationships and distributions can the user inspect visually?

These can be internal tabs or subsections within the Data page rather than separate top level pages.

## 10. Automatic dataset audit

Uploading a file should automatically trigger inexpensive deterministic inspection.

Do not require a separate button press for basic descriptive calculations.

The Data workspace should attempt to determine or summarize:

1. Number of observations
2. Number of variables
3. Variable types
4. Missingness
5. Exact duplicate rows
6. Exact duplicate text responses
7. Candidate participant or grouping identifiers
8. Repeated observations
9. Candidate text variables
10. Candidate questionnaire item families based on naming patterns
11. Candidate categorical variables
12. Candidate continuous outcomes
13. Class imbalance for categorical variables
14. Text length distributions
15. Word count
16. Log word count
17. Character count
18. Sentence count
19. Basic language detection where practical
20. Potential data quality warnings

Automatic role detection must remain editable by the user.

Do not silently make consequential methodological decisions.

The application should distinguish between:

Detected

User confirmed

User overridden

## 11. Improve descriptive statistics

Preserve the current descriptive statistics functionality.

Add automatically generated variables that can later be reused elsewhere, including at minimum:

`word_count`

`log_word_count`

`character_count`

`sentence_count`

Potentially retain other existing descriptive text features where appropriate.

These derived variables should become part of project state and later be selectable as plot variables, covariates, predictors, or nuisance variables.

Do not yet introduce major new lexical interpretation claims.

## 12. Add a richer exploratory visualization area

Create a flexible Data exploration section.

Initial plot types should include where appropriate:

1. Histogram
2. Density plot
3. Box plot
4. Violin plot
5. Scatter plot
6. Basic correlation visualization

Scatter plots should support:

1. X variable
2. Y variable
3. Optional grouping or coloring variable
4. Optional regression line
5. Optional confidence interval
6. Correlation annotation where appropriate
7. Faceting or multipanel output where practical

Expose substantial visual customization under an Appearance area.

The goal is to allow users to produce both exploratory and publication oriented figures without making appearance settings dominate the main interface.

Do not build a completely general plotting grammar in this phase.

## 13. Create the initial Measures page shell

Do not implement the complete psychometric module yet.

Create the Measures page and project state hooks needed for future functionality.

The intended future scope includes:

1. Questionnaire item family detection
2. Scale scoring
3. Reverse scoring
4. Sum or mean scoring
5. Missing item rules
6. Subscales
7. Internal consistency
8. Exploratory factor analysis
9. Confirmatory factor analysis
10. Other psychometric procedures when supported by the data

For this first phase, either:

1. implement a minimal but functional questionnaire scale builder if it can be done cleanly without delaying the architectural work

or

2. create the Measures structure and leave advanced analysis implementation for the next task

If implementing scoring now, scored variables must propagate into the project state and become visible to downstream pages.

Do not hard code specific psychological instruments or constructs.

The system should remain construct agnostic.

## 14. Preserve existing Language, Structure, Modeling, and Report functionality during this phase

Relocate existing functionality into the new shell where reasonably straightforward.

Do not yet perform the major planned statistical overhaul of these modules.

In particular, do not yet attempt all of the following in this task:

1. Projection stability across seeds
2. Neighborhood preservation metrics
3. Representation comparison
4. Cluster bootstrap validation
5. New modeling metrics
6. Confidence intervals
7. Repeated nested cross validation
8. New baseline models
9. Group restricted permutation inference
10. Full report rewriting
11. Full factor analysis implementation

These belong to subsequent focused phases.

However, design the new UI and state architecture so they have obvious places to live later.

## 15. Add an analysis validity concept

Introduce a reusable mechanism for pages to display methodological status.

For example:

Valid configuration

Potential concern

Action required

Informational note

The Data page might warn about repeated participants.

The future Language page might warn about truncation.

The future Modeling page might warn about class imbalance or invalid permutation structure.

This should be designed as reusable infrastructure rather than page specific formatting.

Do not present heuristic warnings as definitive statistical judgments.

## 16. Prepare for saved analyses

Create a minimal saved analysis abstraction.

A saved analysis should eventually be able to retain:

1. Analysis type
2. Input variables
3. Configuration
4. Result object
5. Diagnostics
6. Figures
7. Tables
8. Provenance
9. User supplied name
10. Report inclusion status

Full persistence to disk is not required in this phase unless trivial.

Session level persistence is sufficient initially.

The architecture should allow users eventually to compare multiple embeddings, models, topic solutions, factor analyses, and figures without overwriting previous results.

## 17. Do not rewrite reporting yet, but prepare for structured results

Begin moving toward analysis functions returning structured result objects rather than the report generator scraping state from many unrelated locations.

A future common conceptual structure could resemble:

```python
AnalysisResult(
    analysis_type=...,
    inputs=...,
    settings=...,
    results=...,
    diagnostics=...,
    warnings=...,
    provenance=...,
    figures=...,
    tables=...
)
```

Do not force every existing analysis into this abstraction during the first pass if doing so would create unnecessary risk.

Establish the interface gradually.

## 18. Documentation expectations

Document the new architecture as it is introduced.

Add developer documentation explaining:

1. Project state
2. Package and UI separation
3. Page organization
4. Shared UI components
5. Derived variables
6. Saved analyses
7. How future modules should register results and diagnostics

Do not attempt a complete scientific documentation overhaul yet.

That will happen alongside subsequent analysis modules.

## 19. Testing expectations

Add tests for new non visual functionality.

Important targets include:

1. Dataset audit helpers
2. Variable role inference
3. Derived text variables
4. Project state mutation
5. Questionnaire scoring if implemented
6. Saved analysis structures
7. Existing analysis functions affected by refactoring

Avoid brittle tests that depend heavily on exact visual layout.

## 20. Completion criteria for this phase

This phase is complete when:

1. V1 remains available as a stable reference
2. V2 runs on its own branch
3. The new navigation and visual system are in place
4. Central project state exists
5. The package and Streamlit interface are more clearly separated
6. Overview and Descriptive Statistics have become a substantially improved Data workspace
7. Data upload automatically populates useful audit and descriptive information
8. Derived variables such as log word count exist in project state
9. Basic exploratory plotting is available from Data
10. Measures has at least a defined architectural place, and preferably basic scale scoring if implementation is clean
11. Existing embedding, topic, modeling, and reporting functionality remains accessible
12. Shared diagnostics and warning components exist
13. The architecture can support the planned later scientific upgrades without another major redesign
14. Existing core functionality has not silently changed

## 21. Before substantial implementation

After auditing the repository, first report back with:

1. Your understanding of the current architecture
2. The concrete V2 architecture you recommend
3. Files or modules you propose to create, move, or modify
4. Any migration risks
5. Any places where the instructions above conflict with the existing code
6. Whether the proposed central project state can be introduced incrementally
7. A short implementation sequence for this phase

If you identify a major architectural issue that would make the plan above counterproductive, explain it before proceeding.

Otherwise, proceed with the V2 foundation implementation after presenting that plan.
