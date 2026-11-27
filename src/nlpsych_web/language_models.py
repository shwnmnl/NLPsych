"""Web-facing access to the centralized reviewed embedding-model registry."""

from __future__ import annotations

import json
import re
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


# ---- Models added from Hugging Face ------------------------------------------------------------

ADDED_GROUP = "Added from Hugging Face"
_REPO = re.compile(r"^[A-Za-z0-9][\w.-]*(/[\w.-]+)?$")


def parse_model_reference(reference: str) -> str:
    """'https://huggingface.co/BAAI/bge-small-en-v1.5' or 'BAAI/bge-small-en-v1.5' → repo id."""
    text = reference.strip().removesuffix("/")
    text = re.sub(r"^https?://(www\.)?huggingface\.co/", "", text)
    text = text.split("?")[0].split("#")[0]
    parts = [part for part in text.split("/") if part]
    if len(parts) >= 4 and parts[2] in {"tree", "blob", "resolve"}:
        parts = parts[:2]
    repo = "/".join(parts[:2])
    if not _REPO.match(repo):
        raise ValueError("Use a Hugging Face model link or a name like BAAI/bge-small-en-v1.5.")
    return repo


def _read(path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _local_info(repo) -> dict | None:
    """Describe a cached sentence-transformers model from its own config files."""
    revisions = sorted(repo.revisions, key=lambda revision: revision.last_modified, reverse=True)
    if not revisions:
        return None
    folder = revisions[0].snapshot_path
    if not (folder / "modules.json").exists():
        return None  # not a sentence-transformers model
    config = _read(folder / "config.json")
    sentence = _read(folder / "sentence_bert_config.json")
    pooling = _read(folder / "1_Pooling" / "config.json")
    dimension = int(pooling.get("word_embedding_dimension") or config.get("hidden_size") or 0)
    mode = next(
        (
            key.replace("pooling_mode_", "").replace("_tokens", "")
            for key, on in pooling.items()
            if key.startswith("pooling_mode_") and on
        ),
        "model-defined",
    )
    return {
        "id": repo.repo_id,
        "label": repo.repo_id.split("/")[-1],
        "description": f"Added from Hugging Face ({repo.repo_id}).",
        "group": ADDED_GROUP,
        "languages": "See the model card",
        "approx_download_mb": int(round(repo.size_on_disk / 1e6)),
        "context_limit": int(
            sentence.get("max_seq_length") or config.get("max_position_embeddings") or 0
        ),
        "embedding_dimension": dimension,
        "license": "See the model card",
        "pooling": f"{mode.capitalize()} pooling",
        "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": f"https://huggingface.co/{repo.repo_id}",
        "dependency_notes": "Not reviewed by NLPsych; remote code stays disabled.",
        "available": True,
        "deferred_reason": "",
        "installed": True,
    }


def added_models() -> list[dict]:
    """Sentence-transformers models on this computer that are not on the reviewed list."""
    try:
        from huggingface_hub import scan_cache_dir

        repos = scan_cache_dir().repos
    except (ImportError, OSError, RuntimeError, ValueError):
        return []
    out = []
    for repo in repos:
        if repo.repo_type != "model" or curated_model(repo.repo_id):
            continue
        info = _local_info(repo)
        if info is not None:
            out.append(info)
    return sorted(out, key=lambda item: item["id"].lower())


def lookup_model(reference: str) -> dict:
    """Read a model's public details from Hugging Face (only the model name is sent)."""
    from huggingface_hub import HfApi, hf_hub_download

    repo = parse_model_reference(reference)
    curated = curated_model(repo)
    info = HfApi().model_info(repo, files_metadata=True)
    tags = set(info.tags or [])
    sentence = "sentence-transformers" in tags or info.library_name == "sentence-transformers"
    card = info.card_data.to_dict() if info.card_data else {}
    weights = [s for s in info.siblings or [] if s.rfilename.endswith((".safetensors", ".bin"))]
    safetensors = [s for s in weights if s.rfilename.endswith(".safetensors")]
    size = sum((s.size or 0) for s in (safetensors or weights))
    dimension = context = 0
    if sentence:
        try:
            config = json.loads(open(hf_hub_download(repo, "config.json")).read())
            dimension = int(config.get("hidden_size") or 0)
            context = int(config.get("max_position_embeddings") or 0)
        except Exception:  # noqa: BLE001 - optional detail
            pass
        try:
            bert = json.loads(open(hf_hub_download(repo, "sentence_bert_config.json")).read())
            context = int(bert.get("max_seq_length") or context)
        except Exception:  # noqa: BLE001 - optional detail
            pass
    languages = card.get("language")
    license_name = card.get("license") or next(
        (tag.split(":", 1)[1] for tag in tags if tag.startswith("license:")), "not stated"
    )
    return {
        "id": repo,
        "label": repo.split("/")[-1],
        "description": f"{info.author or repo.split('/')[0]} · "
        + ("sentence embeddings" if sentence else (info.pipeline_tag or "model")),
        "group": "Reviewed models" if curated else ADDED_GROUP,
        "languages": ", ".join(languages)
        if isinstance(languages, list)
        else str(languages or "not stated"),
        "approx_download_mb": int(round(size / 1e6)),
        "context_limit": context,
        "embedding_dimension": dimension,
        "license": str(license_name),
        "pooling": "model-defined",
        "input_prefix": "",
        "normalization": "NLPsych applies optional final L2 normalization.",
        "model_card_url": f"https://huggingface.co/{repo}",
        "dependency_notes": "Not reviewed by NLPsych; remote code stays disabled.",
        "available": bool(sentence),
        "deferred_reason": ""
        if sentence
        else "This is not a sentence-embedding model. NLPsych needs models built for "
        "sentence-transformers (look for that tag on the model page).",
        "installed": model_is_cached(repo),
    }
