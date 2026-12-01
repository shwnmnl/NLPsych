"""Generate the example project: every NLPsych workflow run once on the synthetic dataset.

The result is shipped as ``fixtures/demo_project.nlpsych`` (see
``scripts/generate_demo_project.py``). Loading the example project in the local app and the
read-only public demo both use that file, so they show identical, genuinely computed results.
Every step goes through the same service methods the interface calls.
"""

from __future__ import annotations

import pandas as pd

from .contracts import (
    FactorRunRequest,
    FigureSourceRequest,
    ModelingRunRequest,
    MultipanelFigureRequest,
    QuickPlotSaveRequest,
    ReliabilityRunRequest,
    RepresentationComparisonRequest,
    SavedFigureAppearance,
    SavedFigureRevisionRequest,
    ScaleApplyRequest,
    StructurePlotRequest,
    StructureRunRequest,
    StructureSearchRequest,
    StructureStabilityRequest,
    TopicAnnotationRequest,
    TopicMaterializeRequest,
)
from .demo import (
    ALTERNATIVE_REPRESENTATION_ID,
    FIGURE_ID,
    PROJECTION_ID,
    REPRESENTATION_ID,
    build_demo_project,
)

ITEMS = ["anxiety_1", "anxiety_2", "anxiety_3r", "anxiety_4"]
TOPIC_LABELS = {
    "Vigilant": "Scanning for threat",
    "Reflection": "Making sense of reactions",
    "Grounded": "Staying grounded",
}
SCOPE_NOTE = (
    "The participants, their narratives and their scores are synthetic: 48 invented people "
    "writing variations on 16 short narratives, with outcomes generated from their narrative "
    "group. The text representations are real: the reflections were encoded with "
    "all-MiniLM-L6-v2 and all-mpnet-base-v2. The example shows what NLPsych reports on real "
    "embeddings of simple texts; it supports no empirical, clinical or causal conclusion."
)


def _appearance(title: str, **overrides) -> SavedFigureAppearance:
    return SavedFigureAppearance(
        **{
            "title": title,
            "template": "plotly_white",
            "font_family": "Arial",
            "font_size": 14,
            "paper_bgcolor": "white",
            "plot_bgcolor": "white",
            **overrides,
        }
    )


REVIEW_NOTES = {
    "candidate_identifier": "participant_id identifies each of the 48 participants; one row per person.",
    "duplicate_text": "Expected: each recruitment wave reuses the same 16 scene descriptions.",
    "item_families": "The four anxiety items form one scale; anxiety_3r is reverse-keyed.",
}


def _complete_review(service, project) -> None:
    """Resolve the dataset review the way a researcher would, with a note for each decision."""
    review = service.dataset_review()
    for column in review.columns:
        if column["role"] == "text" and not column["language_confirmed"]:
            service.set_text_language(
                column["name"],
                "English",
                "researcher-confirmed",
                expected_revision=project.revision,
            )
    for family in service.dataset_review().item_families:
        service.decide_item_family(
            family["name"], "accept", family["columns"], expected_revision=project.revision
        )
    for diagnostic in service.dataset_review().diagnostics:
        if diagnostic["review_status"] != "Open":
            continue
        service.set_audit_review(
            diagnostic["key"],
            status="Reviewed—keep as is",
            note=REVIEW_NOTES.get(diagnostic["code"], "Reviewed for the example."),
            fingerprint=diagnostic["fingerprint"],
            expected_revision=project.revision,
        )
    service.finish_dataset_review(expected_revision=project.revision)


def build_showcase():
    """Return a WebProjectService holding the complete example project."""
    from nlpsych.reporting import default_blocks, make_report_result

    from .adapters import projection_source_from_project
    from .service import WebProjectService

    project = build_demo_project()
    service = WebProjectService(
        projection_source_from_project(project, PROJECTION_ID),
        project=project,
        synthetic=True,
        dirty=False,
    )
    revision = lambda: project.revision  # noqa: E731
    ids = {}

    # Working data: a saved exploratory figure.
    ids["plot"] = service.save_quick_plot(
        QuickPlotSaveRequest(
            name="GAD-7 total by narrative group",
            kind="Violin",
            x="GAD_Total",
            group="group",
            expected_revision=revision(),
        )
    ).analysis_id

    # Measures: score the scale, check reliability, assess and fit a factor model.
    ids["scale"] = service.apply_scale(
        ScaleApplyRequest(
            name="synthetic_anxiety",
            items=ITEMS,
            minimum=1,
            maximum=5,
            reverse_items=["anxiety_3r"],
            scoring="mean",
            max_missing_fraction=0.25,
            expected_revision=revision(),
        )
    ).analysis_id
    ids["reliability"] = service.run_reliability(
        ReliabilityRunRequest(
            name="Anxiety scale internal consistency",
            items=ITEMS,
            scale_name="synthetic_anxiety",
            omega=True,
            expected_revision=revision(),
        )
    ).analysis_id
    for operation, name in (
        ("assessment", "How many anxiety factors?"),
        ("fit", "One-factor anxiety model"),
    ):
        ids[operation] = service.run_factor(
            FactorRunRequest(
                name=name,
                items=ITEMS,
                operation=operation,
                n_factors=1,
                rotation="none",
                parallel_iterations=50,
                seed=73,
                apply_scores=False,
                expected_revision=revision(),
            )
        ).analysis_id

    # Language: compare the two representations.
    ids["comparison"] = service.run_representation_comparison(
        RepresentationComparisonRequest(
            representation_ids=[REPRESENTATION_ID, ALTERNATIVE_REPRESENTATION_ID],
            name="MiniLM vs MPNet",
            n_neighbors=5,
            max_samples=48,
            seed=42,
            expected_revision=revision(),
        )
    ).analysis_id

    # Topics: compare candidate sizes, fit a shortlisted one, label it, check stability,
    # and turn the topics into variables.
    topic_settings = {"representation_id": REPRESENTATION_ID, "random_state": 42}
    search = service.search_structure(
        StructureSearchRequest(
            name="Choosing the smallest topic size", **topic_settings, expected_revision=revision()
        )
    )
    ids["search"] = search.analysis_id
    # The default smallest-topic size for 48 responses. On these templated texts the search
    # shows a real trade-off (many tiny topics at 2, three at 5, two at 10), which the example
    # deliberately keeps visible rather than tuning the data.
    chosen = 5
    structure = service.run_structure(
        StructureRunRequest(
            name="Topics in reflections",
            hdbscan_min_cluster_size=chosen,
            **topic_settings,
            expected_revision=revision(),
        )
    )
    ids["structure"] = structure.analysis_id
    # Model-dependent figures must be built now: project files do not keep the fitted model.
    for plot_type in (
        "barchart",
        "intertopic_map",
        "heatmap",
        "hierarchy",
        "term_rank",
        "documents",
    ):
        service.build_structure_figure(
            ids["structure"],
            StructurePlotRequest(plot_type=plot_type, expected_revision=revision()),
        )
    assignments = project.analyses[ids["structure"]].result.tables["assignments"]
    groups = project.frame["group"]
    for topic_id, members in assignments[assignments.topic_id >= 0].groupby("topic_id"):
        majority = groups.reindex(members["index"]).mode().iloc[0]
        service.annotate_topic(
            ids["structure"],
            TopicAnnotationRequest(
                topic_id=int(topic_id),
                label=TOPIC_LABELS.get(majority, majority),
                note=f"Mostly responses from the {majority} group.",
                expected_revision=revision(),
            ),
        )
    ids["stability"] = service.run_structure_stability(
        StructureStabilityRequest(
            analysis_id=ids["structure"],
            name="Do the topics survive other seeds?",
            reruns=[{"kind": "seed", "random_state": seed} for seed in (43, 44, 45)],
            expected_revision=revision(),
        )
    ).analysis_id
    service.materialize_topics(
        ids["structure"],
        TopicMaterializeRequest(
            prefix="topic", include_details=False, expected_revision=revision()
        ),
    )

    # Modeling: both designs, with the statistical tests on.
    ids["predict"] = service.run_modeling_experiment(
        ModelingRunRequest(
            name="Does text predict anxiety and reflection?",
            submission_id="showcase-predict",
            outcomes=["GAD_Total", "reflection_score"],
            predictor_sets=[
                {"name": "Text", "variables": [], "representations": [REPRESENTATION_ID]}
            ],
            task="regression",
            folds=4,
            repeats=3,
            n_permutations=199,
            exchangeability_confirmed=True,
            seed=26,
            expected_revision=revision(),
        )
    ).analysis_id
    ids["compare"] = service.run_modeling_experiment(
        ModelingRunRequest(
            name="Does text add to age and wave?",
            submission_id="showcase-compare",
            outcomes=["GAD_Total"],
            predictor_sets=[
                {"name": "Covariates", "variables": ["age", "wave"], "representations": []},
                {
                    "name": "Covariates + text",
                    "variables": ["age", "wave"],
                    "representations": [REPRESENTATION_ID],
                },
            ],
            task="regression",
            evaluation_mode="development_holdout",
            test_fraction=0.25,
            folds=4,
            repeats=3,
            n_permutations=199,
            interval_iterations=1000,
            exchangeability_confirmed=True,
            comparison_reference="Covariates",
            comparison_candidate="Covariates + text",
            seed=26,
            expected_revision=revision(),
        )
    ).analysis_id

    # Figures: a styled revision of the map and a two-panel modeling figure.
    ids["figure"] = service.save_figure_revision(
        SavedFigureRevisionRequest(
            object_id=FIGURE_ID,
            name="Map of reflections (styled)",
            appearance=_appearance("Reflections arranged by text similarity"),
            expected_revision=revision(),
        )
    ).analysis_id
    ids["multipanel"] = service.compose_multipanel(
        MultipanelFigureRequest(
            name="Observed vs predicted, two outcomes",
            sources=[
                FigureSourceRequest(analysis_id=ids["predict"], figure_name=outcome, label=label)
                for outcome, label in (
                    ("GAD_Total", "GAD-7 total"),
                    ("reflection_score", "Reflection"),
                )
            ],
            columns=2,
            appearance=_appearance(
                "Held-out predictions from text", height=520, show_panel_letters=True
            ),
            expected_revision=revision(),
        )
    ).analysis_id

    # Last, because scoring and topic variables add columns that reopen the review.
    _complete_review(service, project)

    for saved in project.analyses.values():
        saved.result.provenance.setdefault("synthetic", True)

    # Report: everything above, in reading order, with the researcher's framing.
    selected = [
        ids["plot"],
        ids["scale"],
        ids["reliability"],
        ids["fit"],
        REPRESENTATION_ID,
        ids["comparison"],
        PROJECTION_ID,
        ids["search"],
        ids["structure"],
        ids["stability"],
        ids["predict"],
        ids["compare"],
        ids["figure"],
        ids["multipanel"],
    ]
    blocks = default_blocks(project, selected)
    blocks.insert(
        0,
        {
            "id": f"researcher_text:{ids['plot']}:scope",
            "kind": "researcher_text",
            "source_id": ids["plot"],
            "figure_name": None,
            "placement": "main",
            "visible": True,
            "title": "About this example",
            "caption": SCOPE_NOTE,
        },
    )
    report = make_report_result(
        project,
        analysis_ids=selected,
        blocks=blocks,
        researcher_note="Every result was computed by NLPsych from the synthetic inputs; none "
        "was selected for significance.",
    )
    report.settings["report_revision"] = 1
    saved_report = project.save_analysis(report, "Example study report")
    saved_report.include_in_report = False
    service._dirty = False
    return service


def showcase_summary(project) -> pd.DataFrame:
    """One row per saved object, for checking the generated example at a glance."""
    return pd.DataFrame(
        [
            {"name": saved.name, "type": saved.analysis_type, "stale": saved.stale}
            for saved in project.analyses.values()
        ]
    )
