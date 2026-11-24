"""Capability-aware multilingual linguistic descriptives.

The functions in this module do not silently download models.  Language
detection is advisory, and every model-derived measure carries capability and
pipeline provenance.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import spacy

from nlpsych.project import TextLanguage
from nlpsych.shared import AnalysisResult, Diagnostic

LANGUAGE_PRESETS = {
    "English": ("en", "en_core_web_sm"),
    "Spanish": ("es", "es_core_news_sm"),
    "French": ("fr", "fr_core_news_sm"),
    "German": ("de", "de_core_news_sm"),
    "Portuguese": ("pt", "pt_core_news_sm"),
    "Italian": ("it", "it_core_news_sm"),
    "Dutch": ("nl", "nl_core_news_sm"),
}
LANGUAGE_NAMES = {code: name for name, (code, _) in LANGUAGE_PRESETS.items()}
UPOS_TAGS = (
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
)
CONTENT_POS = {"ADJ", "ADV", "NOUN", "PROPN", "VERB"}
FUNCTION_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
CLAUSE_DEPS = {"advcl", "ccomp", "xcomp", "acl", "relcl", "csubj"}
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
ALPHA_PATTERN = re.compile(r"[^\W\d_]+", re.UNICODE)


# This catalog drives the results inventory and derived-variable metadata so a
# computed metric cannot silently disappear from the interface.
METRIC_CATALOG: dict[str, tuple[str, str, str, bool]] = {
    "character_count": (
        "Surface form",
        "Character count",
        "Number of characters in the response, including letters, punctuation, numbers, spaces, and line breaks.",
        True,
    ),
    "word_count": (
        "Surface form",
        "Word count",
        "Number of alphabetic word tokens identified in the response by the selected language tokenizer.",
        True,
    ),
    "sentence_count": (
        "Surface form",
        "Sentence count",
        "Number of nonempty sentences identified by the selected language tokenizer.",
        True,
    ),
    "line_count": (
        "Surface form",
        "Line count",
        "Number of lines in the response. Pressing Enter to begin a new line creates another line.",
        True,
    ),
    "paragraph_count": (
        "Surface form",
        "Paragraph count",
        "Number of nonblank text blocks separated by one or more blank lines.",
        True,
    ),
    "punctuation_count": (
        "Surface form",
        "Punctuation count",
        "Number of characters that are neither letters or numbers nor spaces, such as periods, commas, and question marks.",
        True,
    ),
    "digit_count": (
        "Surface form",
        "Digit count",
        "Number of individual numeric characters from 0 to 9 in the response; 2026 therefore contributes four digits.",
        True,
    ),
    "url_count": (
        "Surface form",
        "URL count",
        "Number of web-address-like strings beginning with http, https, or www.",
        True,
    ),
    "mean_word_length": (
        "Surface form",
        "Mean word length",
        "Average number of characters in each identified word token.",
        False,
    ),
    "mean_sentence_length": (
        "Surface form",
        "Mean sentence length",
        "Average number of identified word tokens per sentence.",
        False,
    ),
    "unique_words": (
        "Lexical composition",
        "Unique word count",
        "Number of different analyzed word forms after the recorded lowercasing and lemma settings are applied.",
        False,
    ),
    "ttr": (
        "Lexical diversity",
        "Type–token ratio (TTR)",
        "Unique analyzed words divided by all analyzed words. Higher values mean more varied vocabulary, but the value usually falls as responses become longer.",
        False,
    ),
    "mattr": (
        "Lexical diversity",
        "Moving-average type–token ratio (MATTR)",
        "Vocabulary variety averaged across overlapping 50-word windows. It reduces, but does not eliminate, the effect of response length; short responses may not receive a value.",
        False,
    ),
    "mtld": (
        "Lexical diversity",
        "Measure of textual lexical diversity (MTLD)",
        "Average length of text segments that maintain a chosen level of vocabulary variety. Larger values generally indicate more sustained lexical variety; very short responses may not receive a value.",
        False,
    ),
    "hdd": (
        "Lexical diversity",
        "Hypergeometric distribution diversity (HD-D)",
        "Probability-based estimate of vocabulary variety in a standardized 42-word sample. It reduces length effects; responses shorter than the required sample may not receive a value.",
        False,
    ),
    "stopword_proportion": (
        "Lexical composition",
        "Stopword proportion",
        "Share of identified words marked as common function words by the language model, such as “the,” “and,” or “of” in English.",
        False,
    ),
    "lexical_density": (
        "Lexical composition",
        "Lexical density",
        "Share of part-of-speech-tagged tokens classified as content words: adjectives, adverbs, nouns, proper nouns, or verbs.",
        False,
    ),
    "content_word_proportion": (
        "Lexical composition",
        "Content-word proportion",
        "Share of tagged tokens classified as adjectives, adverbs, nouns, proper nouns, or verbs. In this implementation it is the same quantity as lexical density.",
        False,
    ),
    "function_word_proportion": (
        "Lexical composition",
        "Function-word proportion",
        "Share of tagged tokens classified as grammatical function words, including adpositions, auxiliaries, conjunctions, determiners, particles, pronouns, and subordinating conjunctions.",
        False,
    ),
    "repeated_token_proportion": (
        "Repetition",
        "Repeated-word proportion",
        "Share of analyzed word tokens that repeat a word form already used earlier in the same response.",
        False,
    ),
    "repeated_bigram_proportion": (
        "Repetition",
        "Repeated two-word-sequence proportion",
        "Share of adjacent two-word sequences that repeat a sequence already used earlier in the same response.",
        False,
    ),
    "repeated_trigram_proportion": (
        "Repetition",
        "Repeated three-word-sequence proportion",
        "Share of adjacent three-word sequences that repeat a sequence already used earlier in the same response.",
        False,
    ),
    "mean_dependency_distance": (
        "Syntax",
        "Mean dependency distance",
        "Average number of token positions separating a word from the word it grammatically depends on. It requires a trained dependency parser.",
        False,
    ),
    "mean_tree_depth": (
        "Syntax",
        "Mean dependency-tree depth",
        "Average number of grammatical links connecting tokens to the main syntactic root of their sentence. It requires a trained dependency parser.",
        False,
    ),
    "max_tree_depth": (
        "Syntax",
        "Maximum dependency-tree depth",
        "Largest number of grammatical links between any token and the main syntactic root. It requires a trained dependency parser.",
        False,
    ),
    "clauses_per_sentence": (
        "Syntax",
        "Clauses per sentence",
        "Average number of detected main and subordinate clauses in each sentence. It requires a trained dependency parser.",
        False,
    ),
    "subordinate_clause_proportion": (
        "Syntax",
        "Subordinate-clause proportion",
        "Share of all detected clauses classified as subordinate rather than main clauses. It requires a trained dependency parser.",
        False,
    ),
    "flesch_reading_ease": (
        "Readability",
        "Flesch reading-ease score",
        "Language-specific readability score based mainly on sentence and word length. Higher values usually indicate easier reading; it is not a measure of writing quality or comprehension.",
        False,
    ),
    "flesch_kincaid_grade": (
        "Readability",
        "Flesch–Kincaid grade level",
        "English-only estimate of the U.S. school grade level associated with the response’s sentence and word lengths. It is not a direct test of reader comprehension.",
        False,
    ),
}
POS_NAMES = {
    "ADJ": "adjective",
    "ADP": "adposition or preposition",
    "ADV": "adverb",
    "AUX": "auxiliary verb",
    "CCONJ": "coordinating conjunction",
    "DET": "determiner",
    "INTJ": "interjection",
    "NOUN": "common noun",
    "NUM": "numeral",
    "PART": "particle",
    "PRON": "pronoun",
    "PROPN": "proper noun",
    "PUNCT": "punctuation",
    "SCONJ": "subordinating conjunction",
    "SYM": "symbol",
    "VERB": "verb",
    "X": "other or unclassified token",
}
for _tag in UPOS_TAGS:
    _name = _tag.lower()
    _plain_name = POS_NAMES[_tag]
    METRIC_CATALOG[f"pos_{_name}_count"] = (
        "Grammatical composition",
        f"{_plain_name.capitalize()} count ({_tag})",
        f"Number of tokens the language model labels as {_plain_name}. {_tag} is the corresponding Universal Part-of-Speech tag.",
        True,
    )
    METRIC_CATALOG[f"pos_{_name}_proportion"] = (
        "Grammatical composition",
        f"{_plain_name.capitalize()} proportion ({_tag})",
        f"Share of all part-of-speech-tagged tokens the language model labels as {_plain_name}. {_tag} is the corresponding Universal Part-of-Speech tag.",
        False,
    )


@dataclass(frozen=True)
class LanguageSuggestion:
    language: str
    code: str
    confidence: float | None
    vote_share: float | None
    sampled_responses: int
    status: str
    alternatives: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class PipelineCapabilities:
    tokenizer: bool
    sentences: bool
    lemmatizer: bool
    pos: bool
    morphology: bool
    parser: bool
    pipeline: tuple[str, ...]


def detect_column_language(
    series: pd.Series,
    *,
    max_samples: int = 100,
    minimum_letters: int = 20,
    vote_threshold: float = 0.70,
) -> LanguageSuggestion:
    """Suggest one column language from deterministic response-level votes."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    eligible = []
    for value in series.dropna():
        if (
            isinstance(value, str)
            and sum(len(part) for part in ALPHA_PATTERN.findall(value)) >= minimum_letters
        ):
            eligible.append(value)
    if len(eligible) > max_samples:
        positions = np.linspace(0, len(eligible) - 1, max_samples, dtype=int)
        eligible = [eligible[position] for position in positions]
    if not eligible:
        return LanguageSuggestion("Uncertain", "", None, None, 0, "insufficient_text")
    try:
        from langdetect import DetectorFactory, LangDetectException, detect_langs

        DetectorFactory.seed = 0
    except ImportError:
        return LanguageSuggestion(
            "Unavailable", "", None, None, len(eligible), "detector_unavailable"
        )
    votes: Counter[str] = Counter()
    probabilities: dict[str, list[float]] = {}
    for text in eligible:
        try:
            candidates = detect_langs(text)
        except LangDetectException:
            continue
        if not candidates:
            continue
        top = candidates[0]
        code = str(top.lang).split("-")[0]
        votes[code] += 1
        probabilities.setdefault(code, []).append(float(top.prob))
    if not votes:
        return LanguageSuggestion("Uncertain", "", None, None, len(eligible), "insufficient_text")
    code, count = votes.most_common(1)[0]
    detected = sum(votes.values())
    vote_share = count / detected
    confidence = float(np.median(probabilities[code]))
    alternatives = tuple((candidate, n / detected) for candidate, n in votes.most_common(3))
    supported = code in LANGUAGE_NAMES
    status = (
        "suggested"
        if supported and vote_share >= vote_threshold and detected >= 3
        else "mixed_or_uncertain"
    )
    language = LANGUAGE_NAMES.get(code, code)
    return LanguageSuggestion(
        language, code, confidence, vote_share, detected, status, alternatives
    )


def pipeline_installed(model: str) -> bool:
    return bool(model) and (spacy.util.is_package(model) or Path(model).expanduser().exists())


def load_linguistic_pipeline(language: str, model: str = "") -> tuple[spacy.Language, bool, str]:
    """Load an installed pipeline, falling back to a language tokenizer."""
    code = LANGUAGE_PRESETS.get(language, (language, ""))[0]
    if model:
        try:
            return (
                spacy.load(
                    str(Path(model).expanduser()) if Path(model).expanduser().exists() else model,
                    exclude=["ner"],
                ),
                True,
                "",
            )
        except (OSError, IOError, ValueError) as error:
            problem = str(error)
    else:
        problem = "No trained pipeline was selected."
    try:
        nlp = spacy.blank(code)
    except (ImportError, KeyError):
        nlp = spacy.blank("xx")
    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")
    return nlp, False, problem


def pipeline_capabilities(nlp: spacy.Language) -> PipelineCapabilities:
    pipes = tuple(nlp.pipe_names)
    try:
        probe = nlp("NLPsych capability probe.")
        has_pos = probe.has_annotation("POS")
        has_morph = probe.has_annotation("MORPH")
        has_lemma = probe.has_annotation("LEMMA") and any(token.lemma_ for token in probe)
        has_dep = probe.has_annotation("DEP")
        has_sentences = any(True for _ in probe.sents)
    except (KeyError, RuntimeError, ValueError):
        has_pos = has_morph = has_lemma = has_dep = has_sentences = False
    return PipelineCapabilities(
        tokenizer=True,
        sentences=has_sentences,
        lemmatizer=has_lemma,
        pos=has_pos,
        morphology=has_morph,
        parser=has_dep,
        pipeline=pipes,
    )


def _mattr(tokens: list[str], window: int) -> float:
    if len(tokens) < window:
        return np.nan
    return float(
        np.mean(
            [len(set(tokens[i : i + window])) / window for i in range(len(tokens) - window + 1)]
        )
    )


def _mtld_one(tokens: list[str], threshold: float) -> float:
    factors = 0.0
    types: set[str] = set()
    start = 0
    for index, token in enumerate(tokens, start=1):
        types.add(token)
        length = index - start
        ttr = len(types) / length
        if ttr <= threshold:
            factors += 1
            start = index
            types = set()
    remainder = len(tokens) - start
    if remainder:
        ttr = len(types) / remainder
        factors += (
            (1 - ttr) / (1 - threshold)
            if threshold < ttr < 1
            else (1.0 if ttr <= threshold else 0.0)
        )
    return len(tokens) / factors if factors else float(len(tokens))


def _mtld(tokens: list[str], threshold: float) -> float:
    if len(tokens) < 50:
        return np.nan
    return float((_mtld_one(tokens, threshold) + _mtld_one(list(reversed(tokens)), threshold)) / 2)


def _hdd(tokens: list[str], sample_size: int) -> float:
    n = len(tokens)
    if n < sample_size:
        return np.nan
    frequencies = Counter(tokens)
    denominator = comb(n, sample_size)
    expected = sum(
        1 - comb(n - frequency, sample_size) / denominator if n - frequency >= sample_size else 1.0
        for frequency in frequencies.values()
    )
    return float(expected / sample_size)


def _repeated_ngram_ratio(tokens: list[str], width: int) -> float:
    ngrams = [
        tuple(tokens[index : index + width]) for index in range(max(0, len(tokens) - width + 1))
    ]
    return float((len(ngrams) - len(set(ngrams))) / len(ngrams)) if ngrams else np.nan


def _tree_depth(token) -> int:
    depth, seen, current = 0, set(), token
    while current.head.i != current.i and current.i not in seen:
        seen.add(current.i)
        current = current.head
        depth += 1
    return depth


def _readability(text: str, language_code: str) -> tuple[float, float]:
    if language_code not in {"en", "es", "fr", "de", "it", "nl"}:
        return np.nan, np.nan
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="pkg_resources is deprecated as an API.*", category=UserWarning
            )
            import textstat
        textstat.set_lang(language_code)
        ease = float(textstat.flesch_reading_ease(text))
        grade = float(textstat.flesch_kincaid_grade(text)) if language_code == "en" else np.nan
        return ease, grade
    except (ImportError, KeyError, LookupError, ValueError, ZeroDivisionError):
        return np.nan, np.nan


def _row_metrics(
    text: Any,
    nlp: spacy.Language,
    capabilities: PipelineCapabilities,
    *,
    language_code: str,
    alpha_only: bool,
    drop_stopwords: bool,
    use_lemmas: bool,
    mattr_window: int,
    mtld_threshold: float,
    hdd_sample: int,
) -> dict[str, Any]:
    if pd.isna(text):
        return {"missing": True}
    if not isinstance(text, str):
        raise ValueError("Text variables must contain strings or missing values.")
    doc = nlp(text)
    blank = not text.strip()
    raw_words = [
        token
        for token in doc
        if not token.is_space and (token.is_alpha if alpha_only else not token.is_punct)
    ]
    lexical_tokens = [token for token in raw_words if not (drop_stopwords and token.is_stop)]
    forms = [
        (
            (
                token.lemma_
                if capabilities.lemmatizer and use_lemmas and token.lemma_
                else token.text
            ).lower()
        )
        for token in lexical_tokens
    ]
    sentences = list(doc.sents) if capabilities.sentences and not blank else []
    sentence_lengths = [
        sum(1 for token in sentence if token in raw_words) for sentence in sentences
    ]
    punctuation = sum(
        1 for character in text if not character.isspace() and not character.isalnum()
    )
    digits = sum(1 for character in text if character.isdigit())
    result: dict[str, Any] = {
        "missing": False,
        "character_count": len(text),
        "word_count": len(raw_words),
        "sentence_count": len([length for length in sentence_lengths if length]),
        "line_count": len(text.splitlines()) if text else 0,
        "paragraph_count": len([part for part in re.split(r"(?:\r?\n){2,}", text) if part.strip()]),
        "punctuation_count": punctuation,
        "digit_count": digits,
        "url_count": len(URL_PATTERN.findall(text)),
        "mean_word_length": float(np.mean([len(token.text) for token in raw_words]))
        if raw_words
        else np.nan,
        "mean_sentence_length": float(np.mean(sentence_lengths)) if sentence_lengths else np.nan,
        "unique_words": len(set(forms)),
        "ttr": len(set(forms)) / len(forms) if forms else np.nan,
        "mattr": _mattr(forms, mattr_window),
        "mtld": _mtld(forms, mtld_threshold),
        "hdd": _hdd(forms, hdd_sample),
        "stopword_proportion": sum(token.is_stop for token in raw_words) / len(raw_words)
        if raw_words
        else np.nan,
        "repeated_token_proportion": (len(forms) - len(set(forms))) / len(forms)
        if forms
        else np.nan,
        "repeated_bigram_proportion": _repeated_ngram_ratio(forms, 2),
        "repeated_trigram_proportion": _repeated_ngram_ratio(forms, 3),
    }
    if capabilities.pos:
        pos_tokens = [token for token in doc if not token.is_space and token.pos_]
        counts = Counter(token.pos_ for token in pos_tokens)
        denominator = len(pos_tokens)
        for tag in UPOS_TAGS:
            result[f"pos_{tag.lower()}_count"] = counts[tag]
            result[f"pos_{tag.lower()}_proportion"] = (
                counts[tag] / denominator if denominator else np.nan
            )
        result["lexical_density"] = (
            sum(counts[tag] for tag in CONTENT_POS) / denominator if denominator else np.nan
        )
        result["content_word_proportion"] = result["lexical_density"]
        result["function_word_proportion"] = (
            sum(counts[tag] for tag in FUNCTION_POS) / denominator if denominator else np.nan
        )
    if capabilities.parser and doc.has_annotation("DEP"):
        syntax_tokens = [token for token in doc if not token.is_punct and token.dep_ != "ROOT"]
        distances = [abs(token.i - token.head.i) for token in syntax_tokens]
        depths = [_tree_depth(token) for token in doc if not token.is_punct]
        clauses = sum(
            token.dep_ == "ROOT" or token.dep_ in CLAUSE_DEPS for token in doc if not token.is_punct
        )
        subordinate = sum(token.dep_ in CLAUSE_DEPS for token in doc if not token.is_punct)
        result.update(
            mean_dependency_distance=float(np.mean(distances)) if distances else np.nan,
            mean_tree_depth=float(np.mean(depths)) if depths else np.nan,
            max_tree_depth=max(depths) if depths else np.nan,
            clauses_per_sentence=clauses / len(sentences) if sentences else np.nan,
            subordinate_clause_proportion=subordinate / clauses if clauses else np.nan,
        )
    ease, grade = (np.nan, np.nan) if blank else _readability(text, language_code)
    result["flesch_reading_ease"] = ease
    result["flesch_kincaid_grade"] = grade
    return result


def analyze_linguistic_descriptives(
    frame: pd.DataFrame,
    assignments: Mapping[str, TextLanguage],
    *,
    pipelines: Mapping[str, spacy.Language] | None = None,
    alpha_only: bool = True,
    drop_stopwords: bool = False,
    use_lemmas: bool = True,
    mattr_window: int = 50,
    mtld_threshold: float = 0.72,
    hdd_sample: int = 42,
) -> AnalysisResult:
    """Compute aligned multilingual descriptors and explicit capability metadata."""
    pipelines = pipelines or {}
    unknown = set(assignments) - set(frame)
    if unknown:
        raise ValueError(f"Unknown text variables: {sorted(unknown)}")
    if not 0 < mtld_threshold < 1 or mattr_window < 2 or hdd_sample < 2:
        raise ValueError("Lexical-diversity thresholds are invalid.")
    blocks, availability, diagnostics, provenance = [], [], [], {}
    for column, assignment in assignments.items():
        code, preset_model = LANGUAGE_PRESETS.get(assignment.language, (assignment.language, ""))
        model = assignment.model or preset_model
        nlp = pipelines.get(column)
        loaded = nlp is not None
        problem = ""
        if nlp is None:
            nlp, loaded, problem = load_linguistic_pipeline(assignment.language, model)
        capabilities = pipeline_capabilities(nlp)
        if not loaded:
            diagnostics.append(
                Diagnostic(
                    "linguistic_model_unavailable",
                    f"{column}: trained pipeline {model or '(none)'} is unavailable. Surface and tokenizer-based measures remain available; POS and syntax are omitted.",
                    "warning",
                    (column,),
                )
            )
        records = [
            _row_metrics(
                value,
                nlp,
                capabilities,
                language_code=code,
                alpha_only=alpha_only,
                drop_stopwords=drop_stopwords,
                use_lemmas=use_lemmas,
                mattr_window=mattr_window,
                mtld_threshold=mtld_threshold,
                hdd_sample=hdd_sample,
            )
            for value in frame[column]
        ]
        block = pd.DataFrame(records, index=frame.index)
        block.index = pd.MultiIndex.from_arrays(
            [[column] * len(block), block.index], names=["source_column", "index"]
        )
        blocks.append(block)
        for capability, available in asdict(capabilities).items():
            if capability != "pipeline":
                availability.append(
                    {
                        "source_column": column,
                        "capability": capability,
                        "available": bool(available),
                    }
                )
        provenance[column] = {
            "language": assignment.language,
            "language_code": code,
            "model": model,
            "model_loaded": loaded,
            "pipeline": list(capabilities.pipeline),
            "capabilities": asdict(capabilities),
            "load_problem": problem,
        }
    rows = pd.concat(blocks, axis=0, sort=False) if blocks else pd.DataFrame()
    numeric = rows.drop(columns=["missing"], errors="ignore").select_dtypes(include="number")
    summary_rows = []
    for source in assignments:
        block = (
            numeric.xs(source, level="source_column")
            if not numeric.empty and source in numeric.index.get_level_values("source_column")
            else pd.DataFrame()
        )
        capabilities = provenance[source]["capabilities"]
        code = provenance[source]["language_code"]
        for metric, (group, label, definition, additive) in METRIC_CATALOG.items():
            requires_pos = metric.startswith("pos_") or metric in {
                "lexical_density",
                "content_word_proportion",
                "function_word_proportion",
            }
            requires_parser = metric in {
                "mean_dependency_distance",
                "mean_tree_depth",
                "max_tree_depth",
                "clauses_per_sentence",
                "subordinate_clause_proportion",
            }
            requires_language = metric.startswith("flesch_")
            supported_readability = code in {"en", "es", "fr", "de", "it", "nl"}
            supported_grade = metric != "flesch_kincaid_grade" or code == "en"
            available = not (
                (requires_pos and not capabilities["pos"])
                or (requires_parser and not capabilities["parser"])
                or (requires_language and (not supported_readability or not supported_grade))
            )
            if requires_pos and not capabilities["pos"]:
                reason = "Requires POS annotation from a trained pipeline."
            elif requires_parser and not capabilities["parser"]:
                reason = "Requires dependency parsing from a trained pipeline."
            elif requires_language and not supported_readability:
                reason = "No supported language-specific readability formula is available."
            elif metric == "flesch_kincaid_grade" and not supported_grade:
                reason = "Flesch-Kincaid grade is available for English text only."
            else:
                reason = ""
            values = (
                block[metric].dropna() if available and metric in block else pd.Series(dtype=float)
            )
            summary_rows.append(
                {
                    "source_column": source,
                    "group": group,
                    "metric": metric,
                    "measure": label,
                    "definition": definition,
                    "available": available,
                    "unavailable_reason": reason,
                    "n": len(values),
                    "mean": values.mean() if len(values) else np.nan,
                    "sd": values.std(ddof=1) if len(values) > 1 else 0.0 if len(values) else np.nan,
                    "median": values.median() if len(values) else np.nan,
                    "minimum": values.min() if len(values) else np.nan,
                    "maximum": values.max() if len(values) else np.nan,
                    "corpus_total": values.sum() if additive and len(values) else np.nan,
                }
            )
    summary = pd.DataFrame(summary_rows)
    pos_rows = []
    for source in assignments:
        if rows.empty or source not in rows.index.get_level_values("source_column"):
            continue
        block = rows.xs(source, level="source_column")
        counts = {
            tag: float(block.get(f"pos_{tag.lower()}_count", pd.Series(dtype=float)).sum())
            for tag in UPOS_TAGS
        }
        denominator = sum(counts.values())
        for tag, count in counts.items():
            if count:
                pos_rows.append(
                    {
                        "source_column": source,
                        "pos": tag,
                        "count": int(count),
                        "proportion": count / denominator if denominator else np.nan,
                        "denominator": int(denominator),
                    }
                )
    availability_table = pd.DataFrame(availability)
    corpus_rows = []
    for source in assignments:
        source_summary = (
            summary.loc[summary["source_column"] == source] if not summary.empty else pd.DataFrame()
        )
        for metric in (
            "character_count",
            "word_count",
            "sentence_count",
            "line_count",
            "paragraph_count",
            "punctuation_count",
            "digit_count",
            "url_count",
        ):
            match = source_summary.loc[source_summary["metric"] == metric]
            if not match.empty:
                corpus_rows.append(
                    {
                        "source_column": source,
                        "metric": metric,
                        "measure": match.iloc[0]["measure"],
                        "total": match.iloc[0]["corpus_total"],
                    }
                )
    settings = {
        "assignments": {column: asdict(value) for column, value in assignments.items()},
        "alpha_only": alpha_only,
        "drop_stopwords": drop_stopwords,
        "use_lemmas": use_lemmas,
        "mattr_window": mattr_window,
        "mtld_threshold": mtld_threshold,
        "hdd_sample": hdd_sample,
    }
    return AnalysisResult(
        analysis_type="linguistic_descriptives",
        inputs=tuple(assignments),
        settings=settings,
        results={"n_rows": len(frame), "availability": availability},
        diagnostics=diagnostics,
        tables={
            "row_metrics": rows,
            "summary": summary,
            "pos_composition": pd.DataFrame(pos_rows),
            "capabilities": availability_table,
            "corpus_summary": pd.DataFrame(corpus_rows),
        },
        provenance={
            "columns": provenance,
            "missingness": "Missing text remains missing; blank text has zero counts and undefined ratios.",
            "pos_denominator": "All non-space tokens with a Universal POS tag; lexical filters do not alter POS counts.",
        },
    )
