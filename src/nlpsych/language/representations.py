"""Explicit, auditable document representation workflows without UI dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from nlpsych.shared import (
    AnalysisResult,
    Diagnostic,
    configuration_hash,
    dataframe_hash,
    software_versions,
)

from .model_registry import curated_embedding_model


@dataclass
class TokenPreview:
    metadata: pd.DataFrame
    texts: list[str]
    token_ids: list[list[int]]
    table: pd.DataFrame
    provenance: dict[str, Any]
    inputs: tuple[str, ...]
    input_hash: str
    maximum_length: int
    content_limit: int
    excluded_rows: int
    model_identity: int
    input_prefix: str = ""

    @property
    def exceeding_fraction(self) -> float:
        return float(self.table["exceeds_limit"].mean()) if len(self.table) else 0.0


def load_representation_model(
    model_id: str, revision: str | None = None, *, local_files_only: bool = False
):
    """Load only on an explicit caller action; pin the Hub SHA when resolvable.

    Remote Python code is disabled. Metadata lookup failure is recorded rather
    than treated as evidence about a model's language, training data or license.
    """
    from sentence_transformers import SentenceTransformer

    card: dict[str, Any] = {}
    resolved_revision = revision
    if not model_id.strip():
        raise ValueError("Provide a model identifier or local model directory.")
    if not local_files_only and not Path(model_id).exists():
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(model_id, revision=revision, timeout=15)
            resolved_revision = info.sha or revision
            card = info.card_data.to_dict() if info.card_data is not None else {}
            card["resolved_model_id"] = info.id
            card["resolved_revision"] = info.sha or "unknown"
        except Exception as exc:
            card["metadata_lookup_status"] = f"unavailable ({type(exc).__name__})"
    model = SentenceTransformer(
        model_id,
        revision=resolved_revision,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )
    specification = curated_embedding_model(model_id)
    if specification:
        actual_limit = getattr(model, "max_seq_length", None)
        expected_limit = int(specification["context_limit"])
        if not isinstance(actual_limit, (int, np.integer)) or int(actual_limit) < expected_limit:
            raise ValueError(
                f"The installed model exposes a {actual_limit!r}-token limit; the reviewed contract requires {expected_limit}."
            )
        if int(actual_limit) > expected_limit:
            model.max_seq_length = expected_limit
        dimension = model.get_sentence_embedding_dimension()
        if int(dimension) != int(specification["embedding_dimension"]):
            raise ValueError(
                f"The installed model returns {dimension} dimensions; the reviewed contract requires "
                f"{specification['embedding_dimension']}."
            )
        card.setdefault("license", specification["license"])
        card["nlpsych_registry"] = {
            key: specification[key]
            for key in (
                "context_limit",
                "embedding_dimension",
                "pooling",
                "input_prefix",
                "normalization",
                "model_card_url",
                "dependency_notes",
            )
        }
    return model, card


def model_provenance(
    model, model_id: str, revision: str | None = None, *, card: dict | None = None
) -> dict:
    tokenizer = getattr(model, "tokenizer", None)
    card = dict(card or {})
    local_card = getattr(model, "model_card_data", None)
    for field in ("language", "license", "train_datasets", "model_id", "model_name"):
        value = getattr(local_card, field, None)
        if value is not None and value != [] and value != "":
            card.setdefault(field, value)
    try:
        first = model[0]
    except (TypeError, KeyError, IndexError):
        first = None
    config = getattr(getattr(first, "auto_model", None), "config", None)
    resolved_revision = card.get("resolved_revision") or getattr(config, "_commit_hash", None)
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    resolved_revision = resolved_revision or tokenizer_kwargs.get("_commit_hash") or "unknown"
    pools = []
    for module in getattr(model, "_modules", {}).values():
        if "pooling" in type(module).__name__.lower():
            pools.append(
                module.get_config_dict()
                if hasattr(module, "get_config_dict")
                else type(module).__name__
            )
    maximum = getattr(model, "max_seq_length", None)
    versions = software_versions()
    return {
        "model_id": card.get("resolved_model_id", model_id),
        "requested_model_id": model_id,
        "requested_revision": revision or "default",
        "revision": resolved_revision,
        "tokenizer_id": getattr(tokenizer, "name_or_path", None) or "unknown",
        "tokenizer_revision": tokenizer_kwargs.get("_commit_hash", "unknown"),
        "tokenizer_truncation_side": getattr(tokenizer, "truncation_side", "unknown"),
        "tokenizer_preprocessing": {
            "strip": True,
            "lowercase": bool(getattr(first, "do_lower_case", False)),
        },
        "maximum_token_length": maximum if maximum is not None else "unknown",
        "embedding_dimension": model.get_sentence_embedding_dimension()
        if hasattr(model, "get_sentence_embedding_dimension")
        else "unknown",
        "pooling": pools or "unknown",
        "normalization": "not generated",
        "model_normalization_modules": [
            type(module).__name__
            for module in getattr(model, "_modules", {}).values()
            if "normaliz" in type(module).__name__.lower()
        ],
        "supported_languages": card.get("language", "unknown"),
        "training_domain": card.get("training_domain", "unknown"),
        "training_datasets": card.get("datasets", card.get("train_datasets", "unknown")),
        "license": card.get("license", "unknown"),
        "model_card": card or "unknown",
        "library_version": versions.get("sentence-transformers", "unknown"),
        "software_versions": versions,
        "prompt": "Explicit empty prompt; model default prompts are disabled for this workflow.",
    }


def collect_documents(frame: pd.DataFrame, text_columns) -> tuple[pd.DataFrame, list[str], int]:
    columns = tuple(text_columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Select at least one distinct text variable.")
    if not frame.index.is_unique or isinstance(frame.index, pd.MultiIndex) or frame.index.hasnans:
        raise ValueError("Document rows require unique, non-missing single-level row identities.")
    if not frame.columns.is_unique or any(c not in frame for c in columns):
        raise ValueError("Text variables must exist in a table with unique column names.")
    records, texts = [], []
    for column in columns:
        for row_id, value in frame[column].items():
            if pd.isna(value):
                continue
            if not isinstance(value, str):
                raise ValueError(f"Text variable {column!r} contains a non-string observed value.")
            if value.strip():
                records.append({"index": row_id, "source_column": column})
                texts.append(value)
    if not texts:
        raise ValueError("The selected variables contain no non-blank text.")
    return pd.DataFrame(records), texts, len(frame) * len(columns) - len(texts)


def preview_tokens(
    frame,
    text_columns,
    model,
    *,
    model_id: str,
    revision: str | None = None,
    card: dict | None = None,
    input_prefix: str | None = None,
) -> TokenPreview:
    metadata, texts, excluded = collect_documents(frame, text_columns)
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("This model does not expose a tokenizer for an auditable length preview.")
    maximum = getattr(model, "max_seq_length", None)
    if not isinstance(maximum, (int, np.integer)) or not 2 <= maximum < 1_000_000:
        raise ValueError("The model must expose a finite maximum token length.")
    special = int(tokenizer.num_special_tokens_to_add(pair=False))
    specification = curated_embedding_model(model_id)
    prefix = (
        specification["input_prefix"]
        if input_prefix is None and specification
        else (input_prefix or "")
    )
    prefix_ids = (
        tokenizer(prefix, add_special_tokens=False, truncation=False)["input_ids"] if prefix else []
    )
    content_limit = int(maximum) - special - len(prefix_ids)
    if content_limit < 1:
        raise ValueError("Special tokens leave no room for document content.")
    # No truncation: inspect every document's actual tokenizer length first.
    try:
        lowercase = bool(getattr(model[0], "do_lower_case", False))
    except (TypeError, KeyError, IndexError):
        lowercase = False
    token_ids = [
        list(
            tokenizer(
                text.strip().lower() if lowercase else text.strip(),
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
        )
        for text in texts
    ]
    counts = np.array([len(tokens) for tokens in token_ids])
    removed = np.maximum(counts - content_limit, 0)
    table = metadata.copy()
    table["content_tokens"] = counts
    table["input_prefix_tokens"] = len(prefix_ids)
    table["tokens_with_special"] = counts + special + len(prefix_ids)
    table["exceeds_limit"] = counts > content_limit
    table["tokens_removed_if_truncated"] = removed
    table["fraction_removed_if_truncated"] = removed / np.maximum(counts, 1)
    table["chunks_required"] = np.maximum(1, np.ceil(counts / content_limit)).astype(int)
    provenance = model_provenance(model, model_id, revision, card=card)
    provenance["input_format"] = {
        "prefix": prefix,
        "purpose": "general symmetric semantic analysis"
        if prefix
        else "model-native document encoding",
    }
    provenance["prompt"] = (
        f"Literal reviewed prefix: {prefix!r}"
        if prefix
        else "Explicit empty prompt; model default prompts are disabled."
    )
    return TokenPreview(
        metadata,
        texts,
        token_ids,
        table,
        provenance,
        tuple(text_columns),
        dataframe_hash(frame[list(text_columns)]),
        int(maximum),
        content_limit,
        excluded,
        id(model),
        prefix,
    )


def representation_settings(preview: TokenPreview, *, strategy="truncate", normalize=True) -> dict:
    if strategy not in {"truncate", "chunk_mean", "chunk_weighted"}:
        raise ValueError("Strategy must be truncate, chunk_mean or chunk_weighted.")
    return {
        "model_id": preview.provenance["model_id"],
        "revision": preview.provenance["revision"],
        "requested_revision": preview.provenance["requested_revision"],
        "strategy": strategy,
        "normalize": bool(normalize),
        "maximum_length": preview.maximum_length,
        "content_limit": preview.content_limit,
        "prompt": preview.input_prefix,
        "method_version": "representation-v2.2" if preview.input_prefix else "representation-v2.1",
    }


def find_cached_representation(
    project, preview: TokenPreview, *, strategy="truncate", normalize=True
):
    settings_hash = configuration_hash(
        representation_settings(preview, strategy=strategy, normalize=normalize)
    )
    project.refresh_staleness()
    for saved in project.analyses.values():
        if saved.analysis_type == "representation" and not saved.stale:
            provenance = saved.result.provenance
            if (
                provenance.get("input_hash") == preview.input_hash
                and provenance.get("settings_hash") == settings_hash
            ):
                return saved
    return None


def _decoded_chunks(tokenizer, tokens: list[int], limit: int):
    chunks: list[tuple[str, int]] = []

    def decode_piece(piece):
        text = tokenizer.decode(piece, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        recoded = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if len(recoded) > limit:
            if len(piece) <= 1:
                raise ValueError(
                    "A decoded token exceeds the content limit; this tokenizer cannot safely use text chunking."
                )
            half = len(piece) // 2
            decode_piece(piece[:half])
            decode_piece(piece[half:])
        elif not text.strip() and piece:
            raise ValueError(
                "Tokenizer decoding discarded document content; select truncation or another model."
            )
        else:
            chunks.append((text, max(1, len(piece))))

    for start in range(0, len(tokens), limit):
        decode_piece(tokens[start : start + limit])
    return chunks


def generate_representation(
    preview: TokenPreview,
    model,
    *,
    strategy="truncate",
    normalize=True,
    acknowledge_truncation=False,
    substantial_fraction=0.1,
    batch_size=32,
) -> AnalysisResult:
    settings = representation_settings(preview, strategy=strategy, normalize=normalize)
    if not 0 <= substantial_fraction <= 1 or batch_size < 1:
        raise ValueError("Truncation proportion must be in [0, 1] and batch_size must be positive.")
    if id(model) != preview.model_identity:
        raise ValueError(
            "The loaded model instance changed after preview; preview again before generation."
        )
    if getattr(model, "max_seq_length", None) != preview.maximum_length:
        raise ValueError("The model token limit changed after preview; preview again.")
    if (
        strategy == "truncate"
        and preview.exceeding_fraction > 0
        and preview.exceeding_fraction >= substantial_fraction
        and not acknowledge_truncation
    ):
        raise ValueError(
            "Substantial truncation requires explicit acknowledgement before generation."
        )
    started = perf_counter()
    diagnostics = []
    if preview.excluded_rows:
        diagnostics.append(
            Diagnostic(
                "excluded_text",
                f"{preview.excluded_rows} missing or blank text cells are excluded; row identities are retained.",
            )
        )
    if preview.exceeding_fraction:
        diagnostics.append(
            Diagnostic(
                "long_documents",
                f"{preview.exceeding_fraction:.1%} of represented documents exceed the model limit. Strategy: {strategy}.",
                "warning",
            )
        )
    encoding_args = dict(
        convert_to_numpy=True,
        normalize_embeddings=False,
        batch_size=int(batch_size),
        show_progress_bar=False,
        prompt="",
    )
    counts = np.ones(len(preview.texts), dtype=int)
    if strategy == "truncate":
        embeddings = np.asarray(
            model.encode([preview.input_prefix + text for text in preview.texts], **encoding_args),
            dtype=float,
        )
    else:
        chunks, owners, weights = [], [], []
        for owner, (text, tokens) in enumerate(zip(preview.texts, preview.token_ids)):
            pieces = (
                [(text, max(1, len(tokens)))]
                if len(tokens) <= preview.content_limit
                else _decoded_chunks(model.tokenizer, tokens, preview.content_limit)
            )
            counts[owner] = len(pieces)
            for content, weight in pieces:
                chunks.append(preview.input_prefix + content)
                owners.append(owner)
                weights.append(weight if strategy == "chunk_weighted" else 1)
        encoded = np.asarray(model.encode(chunks, **encoding_args), dtype=float)
        if encoded.ndim != 2 or encoded.shape[0] != len(chunks) or not np.isfinite(encoded).all():
            raise ValueError("The model returned non-finite or misaligned chunk embeddings.")
        embeddings = np.vstack(
            [
                np.average(
                    encoded[np.asarray(owners) == i],
                    axis=0,
                    weights=np.asarray(weights)[np.asarray(owners) == i],
                )
                for i in range(len(preview.texts))
            ]
        )
        diagnostics.append(
            Diagnostic(
                "chunk_aggregation",
                "Non-overlapping tokenizer chunks are decoded and re-tokenized with overflow checks. Raw chunk embeddings are averaged before optional final L2 normalization; this changes document representation.",
            )
        )
    if (
        embeddings.ndim != 2
        or embeddings.shape[0] != len(preview.texts)
        or not np.isfinite(embeddings).all()
    ):
        raise ValueError("The model returned non-finite or misaligned embeddings.")
    norms = np.linalg.norm(embeddings, axis=1)
    if np.any(norms == 0):
        diagnostics.append(
            Diagnostic(
                "zero_embeddings",
                "Some embedding vectors are zero; cosine relationships are undefined for those rows.",
                "warning",
            )
        )
    if normalize:
        embeddings = embeddings / np.where(norms > 0, norms, 1)[:, None]
    token_table = preview.table.copy()
    token_table["actual_chunks"] = counts
    provenance = {
        **preview.provenance,
        "normalization": bool(normalize),
        "input_hash": preview.input_hash,
        "settings_hash": configuration_hash(settings),
        "embedding_dimension": embeddings.shape[1],
        "elapsed_seconds": perf_counter() - started,
        "n_documents": len(embeddings),
        "excluded_text_cells": preview.excluded_rows,
        "truncation_fraction": preview.exceeding_fraction,
        "actual_truncation_strategy": strategy,
        "truncation_acknowledged": bool(acknowledge_truncation),
        "substantial_fraction": substantial_fraction,
        "batch_size": int(batch_size),
        "estimated_removed_token_fraction": float(
            token_table.tokens_removed_if_truncated.sum() / max(1, token_table.content_tokens.sum())
        )
        if strategy == "truncate"
        else 0.0,
    }
    return AnalysisResult(
        "representation",
        inputs=preview.inputs,
        settings=settings,
        results={
            "embeddings": embeddings,
            "metadata": preview.metadata.copy(),
            "texts": list(preview.texts),
        },
        diagnostics=diagnostics,
        provenance=provenance,
        tables={"token_diagnostics": token_table},
    )
