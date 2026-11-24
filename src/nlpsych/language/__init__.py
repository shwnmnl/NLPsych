"""Reusable language representations, projection diagnostics and comparisons."""

from .diagnostics import (
    compare_representations,
    fit_projection,
    pca_diagnostics,
    projection_diagnostics,
    projection_robustness,
)
from .model_registry import (
    CURATED_EMBEDDING_MODELS,
    available_embedding_models,
    curated_embedding_model,
)
from .representations import (
    TokenPreview,
    collect_documents,
    find_cached_representation,
    generate_representation,
    load_representation_model,
    model_provenance,
    preview_tokens,
    representation_settings,
)

__all__ = [
    "TokenPreview",
    "collect_documents",
    "find_cached_representation",
    "generate_representation",
    "load_representation_model",
    "model_provenance",
    "preview_tokens",
    "representation_settings",
    "compare_representations",
    "fit_projection",
    "pca_diagnostics",
    "projection_diagnostics",
    "projection_robustness",
]
__all__ += ["CURATED_EMBEDDING_MODELS", "available_embedding_models", "curated_embedding_model"]
