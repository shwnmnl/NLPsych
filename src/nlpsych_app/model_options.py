"""User-facing model choices shared by modern and preserved interfaces."""

from nlpsych.language.model_registry import available_embedding_models

EMBEDDING_MODEL_OPTIONS = [item["id"] for item in available_embedding_models()]
