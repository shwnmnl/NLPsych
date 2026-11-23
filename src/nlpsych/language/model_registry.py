"""Reviewed embedding models and their NLPsych encoding contracts.

Values are drawn from the publishers' Hugging Face model cards. Adding a row
is a scientific/runtime compatibility decision, not merely a UI change.
"""
from __future__ import annotations

from typing import Any


CURATED_EMBEDDING_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "sentence-transformers/all-MiniLM-L6-v2", "label": "MiniLM L6 · fast English",
        "description": "Compact default for general English similarity, clustering and prediction.",
        "group": "English models", "languages": "English", "context_limit": 256,
        "embedding_dimension": 384, "approx_download_mb": 91, "license": "Apache-2.0",
        "pooling": "Mean pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
        "dependency_notes": "Standard NLPsych SentenceTransformers runtime.",
        "available": True, "deferred_reason": "", "accessibility_rank": 1,
    },
    {
        "id": "sentence-transformers/all-mpnet-base-v2", "label": "MPNet · higher-capacity English",
        "description": "Higher-capacity English sentence and paragraph encoder; slower and larger than MiniLM.",
        "group": "English models", "languages": "English", "context_limit": 384,
        "embedding_dimension": 768, "approx_download_mb": 438, "license": "Apache-2.0",
        "pooling": "Mean pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/sentence-transformers/all-mpnet-base-v2",
        "dependency_notes": "Standard NLPsych SentenceTransformers runtime.",
        "available": True, "deferred_reason": "", "accessibility_rank": 4,
    },
    {
        "id": "ibm-granite/granite-embedding-small-english-r2", "label": "Granite small R2 · long English",
        "description": "Compact 47M-parameter English encoder with an 8,192-token context window.",
        "group": "English models", "languages": "English", "context_limit": 8192,
        "embedding_dimension": 384, "approx_download_mb": 95, "license": "Apache-2.0",
        "pooling": "CLS pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/ibm-granite/granite-embedding-small-english-r2",
        "dependency_notes": "Flash Attention is optional; NLPsych uses the ordinary PyTorch CPU path.",
        "available": True, "deferred_reason": "", "accessibility_rank": 2,
    },
    {
        "id": "nomic-ai/nomic-embed-text-v1.5", "label": "Nomic Embed v1.5 · deferred",
        "description": "Long-context English model whose safe loading contract is incompatible with NLPsych's pinned runtime.",
        "group": "English models", "languages": "English", "context_limit": 8192,
        "embedding_dimension": 768, "approx_download_mb": 547, "license": "Apache-2.0",
        "pooling": "Mean pooling", "input_prefix": "clustering: ",
        "normalization": "Matryoshka use requires layer normalization, truncation and L2 normalization.",
        "model_card_url": "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5",
        "dependency_notes": "Safe no-remote-code loading requires newer Transformers/SentenceTransformers than NLPsych currently pins.",
        "available": False,
        "deferred_reason": "Deferred: the pinned runtime requires trust_remote_code=True, which NLPsych does not enable for downloaded models.",
        "accessibility_rank": 99,
    },
    {
        "id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "label": "Multilingual MiniLM · compact",
        "description": "Compact sentence-similarity encoder covering 50 languages.",
        "group": "Multilingual models", "languages": "50 languages", "context_limit": 128,
        "embedding_dimension": 384, "approx_download_mb": 471, "license": "Apache-2.0",
        "pooling": "Mean pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "dependency_notes": "Standard NLPsych SentenceTransformers runtime.",
        "available": True, "deferred_reason": "", "accessibility_rank": 3,
    },
    {
        "id": "intfloat/multilingual-e5-small", "label": "Multilingual E5 small",
        "description": "Compact multilingual encoder for similarity, clustering and predictive features.",
        "group": "Multilingual models", "languages": "100 languages; lower-resource performance may vary",
        "context_limit": 512, "embedding_dimension": 384, "approx_download_mb": 471,
        "license": "MIT", "pooling": "Mean pooling", "input_prefix": "query: ",
        "normalization": "NLPsych applies final L2 normalization by default.",
        "model_card_url": "https://huggingface.co/intfloat/multilingual-e5-small",
        "dependency_notes": "Uses the publisher's query prefix for symmetric, clustering and feature tasks—not asymmetric retrieval formatting.",
        "available": True, "deferred_reason": "", "accessibility_rank": 4,
    },
    {
        "id": "ibm-granite/granite-embedding-97m-multilingual-r2",
        "label": "Granite 97M multilingual R2",
        "description": "Compute-conscious multilingual encoder with 32,768-token context and 384-dimensional output.",
        "group": "Multilingual models", "languages": "200+ languages; enhanced support for 52",
        "context_limit": 32768, "embedding_dimension": 384, "approx_download_mb": 195,
        "license": "Apache-2.0", "pooling": "CLS pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2",
        "dependency_notes": "Flash Attention is optional; NLPsych uses the ordinary PyTorch CPU path.",
        "available": True, "deferred_reason": "", "accessibility_rank": 1,
    },
    {
        "id": "ibm-granite/granite-embedding-311m-multilingual-r2",
        "label": "Granite 311M multilingual R2",
        "description": "Higher-capacity multilingual encoder with 32,768-token context and 768-dimensional output.",
        "group": "Multilingual models", "languages": "200+ languages; enhanced support for 52",
        "context_limit": 32768, "embedding_dimension": 768, "approx_download_mb": 623,
        "license": "Apache-2.0", "pooling": "CLS pooling", "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": "https://huggingface.co/ibm-granite/granite-embedding-311m-multilingual-r2",
        "dependency_notes": "Flash Attention is optional; NLPsych uses the ordinary PyTorch CPU path.",
        "available": True, "deferred_reason": "", "accessibility_rank": 5,
    },
    {
        "id": "Qwen/Qwen3-Embedding-0.6B", "label": "Qwen3 Embedding 0.6B",
        "description": "Large multilingual long-context encoder with 1,024-dimensional output.",
        "group": "Multilingual models", "languages": "100+ languages and programming languages",
        "context_limit": 32768, "embedding_dimension": 1024, "approx_download_mb": 1192,
        "license": "Apache-2.0", "pooling": "Last-token pooling", "input_prefix": "",
        "normalization": "The packaged SentenceTransformer performs model-defined normalization; NLPsych records final normalization.",
        "model_card_url": "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
        "dependency_notes": "Requires Transformers >=4.51 and SentenceTransformers >=2.7; NLPsych's pins satisfy both. Flash Attention is optional.",
        "available": True, "deferred_reason": "", "accessibility_rank": 8,
    },
)


def curated_embedding_model(model_id: str) -> dict[str, Any] | None:
    return next((item for item in CURATED_EMBEDDING_MODELS if item["id"] == model_id), None)


def available_embedding_models() -> tuple[dict[str, Any], ...]:
    return tuple(item for item in CURATED_EMBEDDING_MODELS if item["available"])
