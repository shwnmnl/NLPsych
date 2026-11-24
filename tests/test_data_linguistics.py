import numpy as np
import pandas as pd
import pytest
import spacy

from nlpsych.data import (
    METRIC_CATALOG,
    analyze_linguistic_descriptives,
    detect_column_language,
    pipeline_capabilities,
)
from nlpsych.project import ProjectState, TextLanguage


def blank_english():
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def test_every_linguistic_metric_has_a_beginner_readable_name_and_definition():
    assert len(METRIC_CATALOG) >= 60
    for metric, (_, name, definition, _) in METRIC_CATALOG.items():
        assert name.strip(), metric
        assert len(definition.split()) >= 8, metric
        assert "Derived variable" not in definition
    assert "overlapping" in METRIC_CATALOG["mattr"][2].lower()
    assert "vocabulary" in METRIC_CATALOG["mtld"][2].lower()
    assert "adjective" in METRIC_CATALOG["pos_adj_count"][2].lower()


def test_language_detection_is_deterministic_and_short_text_is_uncertain():
    english = pd.Series(
        [
            "This is a sufficiently long English response about a personal experience and its meaning."
        ]
        * 5
    )
    first = detect_column_language(english)
    second = detect_column_language(english)
    assert first == second
    assert first.language == "English" and first.status == "suggested"
    assert detect_column_language(pd.Series(["yes", "no", None])).status == "insufficient_text"


def test_surface_metrics_preserve_rows_and_blank_missing_semantics():
    frame = pd.DataFrame({"response": ["Hello world. Hello again!", "", None]}, index=[9, 4, 20])
    result = analyze_linguistic_descriptives(
        frame,
        {"response": TextLanguage("English", "", True)},
        pipelines={"response": blank_english()},
    )
    rows = result.tables["row_metrics"].xs("response", level="source_column")
    assert rows.index.tolist() == [9, 4, 20]
    assert rows.loc[9, "word_count"] == 4
    assert rows.loc[9, "ttr"] == pytest.approx(0.75)
    assert rows.loc[4, "word_count"] == 0
    assert np.isnan(rows.loc[4, "ttr"])
    assert np.isnan(rows.loc[4, "flesch_reading_ease"])
    assert rows.loc[20].drop(labels=["missing"]).isna().all()
    assert not result.tables["capabilities"].set_index("capability").loc["pos", "available"]
    assert result.tables["pos_composition"].empty


def test_diversity_minimum_lengths_and_repetition_are_explicit():
    vocabulary = ["word" + chr(97 + index) for index in range(26)] + [
        "alpha",
        "beta",
        "gamma",
        "delta",
    ]
    long = " ".join(vocabulary[index % 30] for index in range(60))
    frame = pd.DataFrame({"response": [long, "one two three"]})
    result = analyze_linguistic_descriptives(
        frame,
        {"response": TextLanguage("English", "", True)},
        pipelines={"response": blank_english()},
        mattr_window=50,
        hdd_sample=42,
    )
    rows = result.tables["row_metrics"].xs("response", level="source_column")
    assert np.isfinite(rows.loc[0, "mattr"])
    assert np.isfinite(rows.loc[0, "mtld"])
    assert np.isfinite(rows.loc[0, "hdd"])
    assert rows.loc[0, "repeated_token_proportion"] > 0
    assert np.isnan(rows.loc[1, "mattr"])
    assert np.isnan(rows.loc[1, "mtld"])
    assert np.isnan(rows.loc[1, "hdd"])


def test_pipeline_capabilities_do_not_treat_tokenizer_as_pos_or_parser():
    capabilities = pipeline_capabilities(blank_english())
    assert capabilities.tokenizer and capabilities.sentences
    assert not capabilities.pos and not capabilities.parser and not capabilities.lemmatizer


def test_pos_counts_are_visible_only_when_pipeline_emits_pos_annotations():
    nlp = blank_english()
    ruler = nlp.add_pipe("attribute_ruler")
    ruler.add(patterns=[[{}]], attrs={"POS": "NOUN"})
    result = analyze_linguistic_descriptives(
        pd.DataFrame({"response": ["Cats sleep."]}),
        {"response": TextLanguage("English", "rule_pipeline", True)},
        pipelines={"response": nlp},
    )
    rows = result.tables["row_metrics"]
    assert rows.iloc[0]["pos_noun_count"] >= 2
    assert not result.tables["pos_composition"].empty


def test_project_load_prepares_all_available_row_metrics_and_keeps_corpus_totals_separate():
    frame = pd.DataFrame(
        {
            "response": [
                "This is a sufficiently long English response about an event and why it mattered.",
                "Another sufficiently detailed English response describes a different personal experience.",
                "The final response contains enough language for a stable column-level suggestion.",
            ]
        }
    )
    project = ProjectState()
    project.load_dataset(frame)
    stored = project.configurations["data.linguistic_descriptives"]
    result = stored["result"]
    assert result is not None
    rows = result.tables["row_metrics"].xs("response", level="source_column")
    for metric in rows.select_dtypes(include="number"):
        if rows[metric].notna().any():
            assert f"response__{metric}" in project.frame
    assert "response__corpus_total" not in project.frame
    assert set(result.tables["corpus_summary"]["metric"]) >= {"word_count", "character_count"}
    summary = result.tables["summary"].set_index("metric")
    assert {"group", "definition", "available", "corpus_total"}.issubset(summary.columns)


def test_uncertain_language_still_prepares_model_free_variables():
    project = ProjectState()
    project.load_dataset(pd.DataFrame({"response": ["yes", "no", "maybe"]}))
    project.set_role("response", "text")
    assert not project.text_languages["response"].confirmed
    assert "response__word_count" in project.frame
    result = project.configurations["data.linguistic_descriptives"]["result"]
    summary = result.tables["summary"].set_index("metric")
    assert bool(summary.loc["word_count", "available"])
    assert not bool(summary.loc["flesch_reading_ease", "available"])
