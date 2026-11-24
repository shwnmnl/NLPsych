"""Web-facing access to the centralized reviewed embedding-model registry."""

from __future__ import annotations

from pathlib import Path

from nlpsych.language.model_registry import CURATED_EMBEDDING_MODELS, curated_embedding_model

CURATED_LANGUAGE_MODELS = CURATED_EMBEDDING_MODELS


def curated_model(model_id: str) -> dict | None:
    return curated_embedding_model(model_id)


def cached_model_ids() -> set[str]:
    """Return repositories with actual local weights, not metadata-only snapshots."""
    try:
        from huggingface_hub import scan_cache_dir

        return {
            repo.repo_id
            for repo in scan_cache_dir().repos
            if repo.repo_type == "model"
            and any(
                file.file_name.endswith((".safetensors", ".bin"))
                for revision in repo.revisions
                for file in revision.files
            )
        }
    except (ImportError, OSError, RuntimeError, ValueError):
        return set()


def model_is_cached(model_id: str, cached_ids: set[str] | None = None) -> bool:
    return Path(model_id).exists() or model_id in (
        cached_ids if cached_ids is not None else cached_model_ids()
    )
