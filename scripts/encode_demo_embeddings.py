"""Encode the example's reflections with two real sentence-embedding models, once.

Writes ``src/nlpsych_web/fixtures/demo_representations.npz`` (the embeddings) and
``demo_representations.json`` (settings, provenance and token diagnostics recorded by NLPsych's
own representation pipeline), so the example project can be rebuilt without the models.

Run from the repository root with the models in the local Hugging Face cache:
    python scripts/encode_demo_embeddings.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from nlpsych.language import generate_representation, load_representation_model, preview_tokens
from nlpsych.shared import json_safe
from nlpsych_web.demo import demo_frame

MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
}
OUT = Path(__file__).resolve().parents[1] / "src" / "nlpsych_web" / "fixtures"


def main() -> None:
    frame = demo_frame()
    arrays, records = {}, {}
    for key, model_id in MODELS.items():
        model, card = load_representation_model(model_id, local_files_only=True)
        preview = preview_tokens(frame, ["reflection"], model, model_id=model_id, card=card)
        result = generate_representation(preview, model, strategy="chunk_weighted", normalize=True)
        arrays[key] = result.results["embeddings"]
        records[key] = {
            "inputs": list(result.inputs),
            "settings": json_safe(result.settings),
            "provenance": json_safe(result.provenance),
            "diagnostics": [json_safe(vars(item)) for item in result.diagnostics],
            "metadata": json_safe(result.results["metadata"].to_dict("list")),
            "texts": list(result.results["texts"]),
            "token_diagnostics": json_safe(
                result.tables["token_diagnostics"].reset_index().to_dict("list")
            ),
        }
        print(
            key, result.results["embeddings"].shape, round(result.provenance["elapsed_seconds"], 2)
        )
    np.savez_compressed(OUT / "demo_representations.npz", **arrays)
    (OUT / "demo_representations.json").write_text(json.dumps(records, indent=1) + "\n")


if __name__ == "__main__":
    main()
