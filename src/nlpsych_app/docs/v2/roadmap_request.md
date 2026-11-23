Assume the V2 foundation phase has been completed successfully and the following are now true:

1. V1 is preserved as a stable reference.
2. V2 has a coherent application shell and navigation system.
3. Central project state exists.
4. Package logic and Streamlit presentation are more clearly separated.
5. The Data workspace has been overhauled.
6. Derived variables can propagate through project state.
7. Shared diagnostic, warning, result, and saved analysis abstractions exist.
8. Existing Language, Structure, Modeling, and Report functionality still works inside the new shell.

The next stages should progressively turn this foundation into a substantially more rigorous and capable NLPsych release.

The priority is not simply to add more algorithms. The priority is to improve scientific validity, transparency, comparison, diagnostics, reproducibility, and ease of use.

# Phase 2: Complete the Measures workspace

The Measures workspace should become a construct agnostic environment for defining and analyzing psychometric variables.

## Questionnaire and scale builder

Implement a full scale construction workflow.

Users should be able to:

1. Select questionnaire items manually.
2. Select automatically detected item families based on shared prefixes or naming patterns.
3. Rename a scale.
4. Define item minimum and maximum values.
5. Mark reverse coded items.
6. Choose sum or mean scoring.
7. Define allowable missingness.
8. Specify prorating rules where appropriate.
9. Define multiple subscales.
10. Preview scoring before applying it.
11. Inspect score distributions.
12. Save scoring specifications.
13. Edit previously created scales.
14. Create multiple scored variables from the same item set.
15. Export scoring rules and scored data.

Generated scales and subscales must become normal derived variables in project state and be available throughout Data, Language, Modeling, and Report.

Scoring provenance should include all item selections, reverse coding rules, missingness rules, and transformations.

Do not hard code known questionnaires or assume specific constructs.

## Reliability

When the available data support it, add internal consistency analyses.

At minimum consider:

1. Cronbach alpha
2. McDonald omega where appropriate
3. Item total correlations
4. Alpha if item deleted
5. Omega if item deleted where practical
6. Interitem correlation matrix
7. Distribution of item responses
8. Missingness by item

Where assumptions or estimator choices matter, expose them clearly.

Do not automatically describe coefficients as acceptable, good, or poor based on universal thresholds.

## Exploratory factor analysis

Implement a rigorous EFA workflow.

Support where feasible:

1. Pearson correlations
2. Spearman correlations
3. Polychoric correlations
4. Mixed correlation approaches if supported cleanly
5. KMO
6. Bartlett test
7. Scree plot
8. Parallel analysis
9. MAP criterion if feasible
10. Multiple extraction methods
11. Oblique and orthogonal rotations
12. Loading tables
13. Communalities
14. Uniqueness
15. Factor correlations
16. Cross loadings
17. Residual correlation diagnostics
18. Factor score estimation
19. Saved factor solutions
20. Comparison of alternative solutions

Factor scores should be optionally added to project state as derived variables.

## Confirmatory factor analysis

If a robust Python implementation is practical and maintainable, add CFA.

Support:

1. User defined factor structures
2. Loading specification
3. Correlated factors
4. Model fit indices
5. Standardized loadings
6. Residuals
7. Modification indices where supported
8. Comparison between candidate models
9. Factor score extraction where justified

Do not implement CFA by wrapping a fragile or poorly maintained dependency merely to claim support.

If Python ecosystem limitations make a scientifically adequate implementation inappropriate, document that limitation rather than forcing the feature.

## Conditional psychometric tools

The Measures workspace should recognize when certain analyses become possible.

Examples:

Repeated scale occasions can enable test retest reliability.

Grouping variables can eventually enable measurement invariance.

Multiple related scales can enable convergent and discriminant association matrices.

Multiple reports from the same participant can enable repeatability related analyses.

These should be surfaced conditionally rather than appearing as a large menu of disabled features.

# Phase 3: Language representation overhaul

The Language workspace should move from embedding generation and visualization toward a full representation inspection and comparison environment.

## Model provenance

For every embedding model, capture and display where available:

1. Exact model identifier
2. Exact revision
3. Library version
4. Tokenizer identifier
5. Maximum token length
6. Embedding dimensionality
7. Pooling strategy
8. Normalization status
9. Supported languages
10. Training domain summary
11. License
12. Relevant model card metadata

These values should be recorded in saved analysis provenance.

## Tokenization and truncation diagnostics

Before embedding generation, inspect document lengths relative to the model limit.

Display:

1. Number and proportion exceeding the limit
2. Distribution of token counts
3. Estimated proportion of text truncated
4. Most severely truncated observations
5. Whether truncation is likely to affect many documents

Users should be warned before analysis proceeds when truncation is substantial.

Where practical, introduce alternative long document strategies such as:

1. Chunking
2. Mean pooling across chunks
3. Weighted pooling
4. Other clearly documented aggregation strategies

Do not silently change document representation.

## PCA diagnostics

When PCA is used, provide:

1. Explained variance per component
2. Cumulative explained variance
3. Scree plots
4. Number of components required for configurable variance thresholds
5. Loadings or feature interpretation only where meaningful
6. Clear warnings that low dimensional visualization may retain little total variance

## Projection diagnostics

For UMAP and t SNE, add diagnostics that quantify how faithfully high dimensional relationships survive projection.

At minimum investigate:

1. Trustworthiness
2. Continuity if practical
3. K nearest neighbor preservation
4. Pairwise distance preservation where meaningful
5. Seed stability
6. Sensitivity to key reducer parameters

Users should be able to launch a predefined robustness analysis that runs a reasonable bounded set of seeds and parameter settings.

The output should summarize stability rather than overwhelm users with dozens of projections.

## Projection comparison

Provide side by side or multipanel comparison of:

1. Different reducers
2. Different seeds
3. Different parameter settings
4. Different embedding models

Allow linked coloring and selection of observations where practical.

## Representation comparison

Create a dedicated representation comparison tool.

For two or more embedding spaces, consider:

1. Correlation between pairwise similarity matrices
2. Correlation between pairwise distance matrices
3. Nearest neighbor overlap
4. Representational similarity analysis
5. Procrustes aligned projection comparisons where appropriate
6. Cluster agreement
7. Downstream predictive comparison
8. Differences in truncation or coverage
9. Computational cost summaries where useful

The goal is to help users answer whether two language models are capturing approximately the same relational structure in their data.

## Saved representations

Embeddings should become named reusable project objects.

Users should be able to:

1. Save several embedding models
2. Rename them
3. Reuse them in Structure
4. Reuse them in Modeling
5. Compare them
6. Remove them
7. Include them selectively in reports

Avoid recomputation when configuration and data hashes match.

# Phase 4: Structure and topic validation overhaul

The Structure workspace should clearly separate exploratory discovery from validation.

## Topic modeling

Preserve current BERTopic functionality and improve its interface.

Users should be able to inspect:

1. Topic sizes
2. Topic words
3. Representative documents
4. Topic probability or membership information where available
5. Noise observations
6. Intertopic similarity
7. Hierarchical relationships
8. Document projections
9. Topic term scores

## Cluster diagnostics

Add suitable cluster quality metrics.

Consider:

1. HDBSCAN persistence
2. Silhouette score where interpretable
3. Davies Bouldin index
4. Calinski Harabasz index where appropriate
5. Noise fraction
6. Cluster size imbalance
7. Outlier summaries

Avoid presenting any one cluster quality metric as definitive.

## Stability analysis

This should be the central validation feature.

Implement bounded repeated analyses across:

1. Random seeds
2. Bootstrap samples
3. Reasonable reducer hyperparameters
4. Reasonable clustering hyperparameters

Develop a principled method for matching clusters or topics across reruns.

Potential approaches include similarity of:

1. Document membership
2. Topic word distributions
3. Topic embedding centroids
4. Representative document sets

Report stability at both the whole solution and individual topic level.

For example, a solution may contain three stable topics and one highly unstable topic.

That distinction should be visible.

## Topic quality

Where scientifically defensible, add:

1. Topic coherence
2. Topic diversity
3. Redundancy between topics
4. Representative document consistency

Document limitations of these metrics.

## Parameter sensitivity

Allow users to inspect how the solution changes across a bounded range of meaningful parameters.

Avoid encouraging hyperparameter fishing for the most visually attractive solution.

Where multiple configurations are compared, preserve them as separate saved analyses.

# Phase 5: Modeling overhaul

This should be treated as a major scientific backend upgrade.

Changes should be implemented with strong tests and benchmark fixtures.

## Outcome type and task detection

Improve automatic task detection while keeping user override.

Support at minimum:

1. Continuous regression
2. Binary classification
3. Multiclass classification

Consider ordinal modeling only if it can be implemented rigorously.

## Metrics

Regression should support:

1. R squared
2. Mean squared error
3. Root mean squared error
4. Mean absolute error
5. Pearson correlation
6. Spearman correlation

Classification should support:

1. Accuracy
2. Balanced accuracy
3. Macro F1
4. Weighted F1
5. Precision
6. Recall
7. Sensitivity
8. Specificity where defined
9. ROC AUC
10. PR AUC
11. Confusion matrices
12. Calibration metrics where probability estimates exist
13. Brier score where appropriate

For multiclass problems, clearly state averaging strategies.

## Baselines

Every modeling analysis should include appropriate baseline comparisons.

Regression:

1. Mean prediction dummy model
2. Median prediction where useful

Classification:

1. Majority class baseline
2. Stratified dummy baseline

Baselines should undergo the same outer validation structure as substantive models.

## Predictor blocks

Generalize modeling beyond one embedding matrix.

Allow users to construct predictor sets such as:

1. Text length variables
2. Linguistic descriptive variables
3. Embeddings
4. Questionnaire scores
5. Factor scores
6. Demographics
7. Experimental variables
8. Custom numeric features
9. Combined feature blocks

Users should be able to save predictor block definitions.

## Incremental prediction

Support explicit comparisons such as:

Baseline variables

Baseline plus embeddings

Questionnaire variables

Questionnaire plus embeddings

Demographics

Demographics plus embeddings

This should enable tests of incremental predictive value.

## Cross validation

Preserve preprocessing within folds.

Support:

1. Ordinary K fold CV
2. Stratified K fold CV
3. Grouped K fold CV
4. Stratified grouped CV
5. Repeated CV
6. Nested CV
7. Repeated nested CV where computationally feasible

The UI should explain why particular schemes are recommended based on dataset structure.

## Hyperparameter tuning

Ensure tuning remains nested inside outer validation.

Record:

1. Search space
2. Inner folds
3. Selected hyperparameters per outer fold
4. Tuning metric
5. Random seeds

## Uncertainty

Add uncertainty estimates around predictive performance.

Investigate statistically defensible approaches for:

1. Repeated CV distributions
2. Bootstrap intervals where appropriate
3. Confidence intervals over repeated outer resampling
4. Paired differences between competing predictor sets

Avoid treating ordinary CV folds as independent observations without qualification.

Document exactly how intervals are obtained.

## Model comparison

Support paired comparison between models evaluated on the same splits.

Display:

1. Absolute metric values
2. Differences between models
3. Uncertainty around differences
4. Permutation based evidence where appropriate

## Group aware permutation testing

Replace unrestricted outcome shuffling when grouped or dependent observations require restricted exchangeability.

The permutation system should explicitly distinguish:

1. Unrestricted permutation
2. Group level permutation
3. Within group permutation
4. Block restricted permutation where supported

Do not infer a valid permutation strategy purely from grouping metadata without explaining the assumption.

Provide recommendations and warnings, but require the user to confirm consequential exchangeability choices.

## Multiple comparisons

Preserve and improve correction options.

Clearly define the family of hypotheses being corrected.

Support existing methods such as:

1. Bonferroni
2. Holm
3. Benjamini Hochberg FDR

Make correction families explicit rather than applying corrections across unrelated analyses automatically.

## Feature reduction and selection

Continue ensuring that PCA, scaling, and feature selection occur entirely within training folds.

Add clear visual diagnostics showing this.

Where feature selection is used, expose:

1. Number of selected features
2. Selection stability across folds where meaningful
3. Relevant hyperparameters

## Calibration and decision diagnostics

For probabilistic classifiers, add:

1. Calibration curves
2. Reliability diagrams
3. Brier score
4. Threshold dependent metrics

Threshold optimization should occur within training data only if implemented.

# Phase 6: Saved analysis and comparison workspace

Once multiple representations, factor solutions, cluster solutions, and models can coexist, saved analyses should become a first class feature.

Users should be able to:

1. Save analyses
2. Rename them
3. Duplicate configurations
4. Reopen them
5. Compare them
6. Add or remove them from reports
7. Inspect provenance
8. Delete them from session state
9. Export configurations

Consider a dedicated analysis history or project sidebar.

Each saved result should retain:

1. Analysis type
2. Input variables
3. Data hash
4. Derived variable dependencies
5. Configuration
6. Results
7. Diagnostics
8. Warnings
9. Figures
10. Tables
11. Provenance
12. Software versions
13. Random seeds
14. Report inclusion state

Analyses whose upstream dependencies change should be marked stale rather than silently reused.

# Phase 7: Reporting and reproducibility overhaul

Only after the major analysis modules are stable should reporting receive its full rewrite.

## Structured results

Move analysis output toward a shared structured representation.

A conceptual interface might contain:

1. Analysis type
2. Data inputs
3. Settings
4. Main results
5. Secondary metrics
6. Diagnostics
7. Warnings
8. Figures
9. Tables
10. Provenance
11. Reproducibility information
12. Reporting notes

Do not force fundamentally different analyses into identical structures where it harms clarity.

## Reporting language

Generated prose should be factual and restrained.

Prefer:

“The model produced cross validated R squared of 0.18.”

Avoid:

“The model demonstrated strong predictive performance.”

Prefer:

“The topic appeared in 82% of bootstrap solutions under the selected matching criterion.”

Avoid:

“This was a robust psychological theme.”

Scientific interpretation should remain the responsibility of the researcher.

## Methods generation

Generate methods text from the actual recorded analysis configuration.

Include where appropriate:

1. Software
2. Package versions
3. Embedding model
4. Model revision
5. Token handling
6. Dimensionality reduction
7. CV strategy
8. Hyperparameter tuning
9. Permutation scheme
10. Metrics
11. Multiple comparison correction
12. Factor analysis estimator
13. Rotation
14. Scale scoring procedures

Methods language should describe procedures rather than claim validity.

## Reproducibility manifest

Every project should be able to export a machine readable manifest including:

1. NLPsych version
2. Git commit where available
3. Python version
4. Dependency versions
5. Data hash
6. Column selections
7. Derived variable definitions
8. Questionnaire scoring definitions
9. Embedding model identifiers and revisions
10. Random seeds
11. Reducer configuration
12. Clustering configuration
13. Model definitions
14. Hyperparameter grids
15. CV structure
16. Permutation structure
17. Multiple comparison procedures
18. Saved analysis identifiers

## Reproduction script

Where feasible, generate a Python script or notebook that reproduces analyses through the public NLPsych package API.

The generated script should not depend on Streamlit internals.

This is an important test of whether the package and interface are properly separated.

# Phase 8: Scientific documentation overhaul

Create three clearly separated documentation layers.

## User guide

Practical instructions for performing analyses in the interface and Python package.

## Concepts

Accessible explanations of:

1. Embeddings
2. Dimensionality reduction
3. Topic modeling
4. Clustering
5. Cross validation
6. Nested validation
7. Permutation testing
8. Questionnaire scoring
9. Reliability
10. Factor analysis
11. Multiple comparisons
12. Model evaluation
13. Representation comparison

## Methods reference

For every implemented analysis, document:

1. What is computed
2. Mathematical or statistical definition
3. Underlying implementation library
4. NLPsych defaults
5. Assumptions
6. Limitations
7. Recommended use
8. Misinterpretations to avoid
9. Relevant methodological citations
10. Reporting information

Where methods remain scientifically contested, document the disagreement rather than implying consensus.

# Phase 9: Final application polish

Once functionality stabilizes, perform a dedicated cross application UX review.

Audit:

1. Navigation consistency
2. Terminology
3. Typography
4. Spacing
5. Empty states
6. Loading states
7. Error messages
8. Warning hierarchy
9. Progressive disclosure
10. Advanced settings
11. Appearance settings
12. Figure consistency
13. Table consistency
14. Accessibility
15. Keyboard navigation
16. Contrast
17. Responsive behavior
18. Performance
19. Caching
20. Memory use
21. Large dataset behavior

The goal is not merely aesthetic uniformity.

The final interface should consistently answer three questions:

“What am I analyzing?”

“What did I find?”

“How much should I trust it?”

# Phase 10: Validation and preliminary release preparation

Before a preliminary public release, perform systematic validation.

## Numerical validation

Compare NLPsych outputs against established libraries or hand checked reference analyses for:

1. Descriptive statistics
2. Scale scoring
3. Reliability
4. Factor analysis
5. PCA
6. Projection diagnostics
7. Cluster metrics
8. Regression
9. Classification
10. Cross validation
11. Baseline models
12. Permutation tests
13. Multiple comparison correction

## Regression testing

Verify that intended changes from V1 are documented.

Unexpected deviations should be investigated.

## Synthetic edge cases

Test:

1. Very small datasets
2. Very large datasets
3. Empty text
4. Extremely long text
5. Missing outcomes
6. Rare classes
7. Single class outcomes
8. Repeated participants
9. Groups smaller than requested fold counts
10. Constant predictors
11. Constant questionnaire items
12. Perfectly correlated items
13. Highly imbalanced outcomes
14. Non English text
15. Mixed language datasets
16. Invalid scoring ranges
17. Duplicate observations

The application should fail informatively rather than silently.

## User testing

Conduct lightweight testing with people from the target audience who are comfortable with psychological research but not necessarily machine learning.

Observe whether they can correctly:

1. Upload and characterize a dataset
2. Create a questionnaire score
3. Produce an embedding
4. Interpret projection diagnostics
5. Explore topic structure
6. Run an appropriate prediction model
7. Understand a baseline
8. Select a valid CV scheme
9. Interpret uncertainty
10. Export a report

Pay particular attention to analyses that users can technically complete while misunderstanding what the output means.

# General implementation principles for all subsequent phases

Preserve the following principles throughout V2 development.

## Construct agnostic

NLPsych should not assume which psychological constructs users are studying.

## Measurement aware

NLPsych should understand item families, repeated observations, grouping, scales, subscales, factor scores, derived variables, and other study structure when present.

## Methodologically opinionated, not methodologically paternalistic

The application should detect likely problems, explain them, recommend safer choices, and prevent clearly invalid configurations where justified.

It should not silently make scientifically consequential decisions on behalf of the user.

## Progressive disclosure

Simple workflows should remain approachable.

Advanced methodological and visual controls should remain available without dominating the interface.

## Exploration and confirmation should be distinguishable

Exploratory projections and topic solutions should not visually imply inferential confirmation.

## Provenance by default

Every scientifically consequential setting should be recorded automatically.

## Reusable analysis objects

Generated variables, embeddings, topic solutions, factor solutions, models, figures, and tables should be reusable across the application.

## No leakage

Any preprocessing, dimensionality reduction, feature selection, scaling, imputation, or tuning that learns from data must occur in the correct training context during predictive evaluation.

## No universal qualitative thresholds without justification

Avoid automatically labeling coefficients, predictive scores, reliability statistics, factor loadings, cluster metrics, or lexical measures as poor, moderate, good, or strong unless a specific validated context supports that interpretation.

## Package first scientific logic

Anything analytically useful should ideally be callable from the Python package independently of Streamlit.

The graphical interface should orchestrate package functionality rather than contain an alternative implementation.

# Recommended sequence after the foundation branch

If the foundation is genuinely stable, proceed approximately in this order:

1. Complete Measures and scale scoring.
2. Implement reliability and EFA.
3. Upgrade Language provenance and truncation handling.
4. Add projection diagnostics and stability.
5. Add representation comparison.
6. Upgrade Structure validation.
7. Overhaul Modeling metrics and baselines.
8. Implement repeated validation and uncertainty.
9. Implement restricted permutation inference.
10. Add flexible predictor blocks and incremental prediction.
11. Mature saved analyses and comparison workflows.
12. Rewrite Report around structured results.
13. Build reproducibility bundles.
14. Overhaul scientific documentation.
15. Perform application wide UX polish.
16. Perform numerical validation and user testing.
17. Prepare preliminary package and interface release.

Do not treat this sequence as rigid if implementation dependencies suggest a cleaner order.

Before beginning each major phase, inspect the existing implementation, propose the concrete design and affected files, and identify methodological decisions that should be resolved explicitly.

When a methodological choice has multiple defensible implementations, do not silently choose one simply because it is easiest to code. Explain the alternatives and recommend an implementation based on the scientific objectives of NLPsych.
