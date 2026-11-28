"""Build the Buechel (2018) paper demo in a running NLPsych app, through the API the interface uses.

Usage: python scripts/build_buechel_demo.py [port]   (default 8778)

Reads demo_data/Buechel_EmpathyDistress_2018.csv and writes demo_data/buechel_demo.nlpsych and
demo_data/buechel_demo_ids.json (both git-ignored: the project file contains the data). If the
project file already exists, it is reopened instead of rebuilt and a fresh report is made.
"""

import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1] / "demo_data"
CSV = ROOT / "Buechel_EmpathyDistress_2018.csv"
ARCHIVE, IDS = ROOT / "buechel_demo.nlpsych", ROOT / "buechel_demo_ids.json"
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8778
client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=None)
revision = 0


def call(method, path, **kw):
    global revision
    started = time.time()
    response = getattr(client, method)(path, **kw)
    if response.status_code != 200:
        sys.exit(f"FAILED {method.upper()} {path}: {response.status_code} {response.text[:600]}")
    body = response.json()
    if isinstance(body, dict) and isinstance(body.get("project"), dict):
        revision = body["project"]["revision"]
    print(f"  {method.upper()} {path} {time.time() - started:.0f}s", flush=True)
    return body


def post(path, payload):
    return call("post", path, json={**payload, "expected_revision": revision})


def patch(path, payload):
    return call("patch", path, json={**payload, "expected_revision": revision})


def report(ids):
    selected = [ids["comparison"], *ids["experiments"].values()]
    post(
        "/api/v1/reports",
        {"name": "Empathy and distress in written reactions", "analysis_ids": selected},
    )


if ARCHIVE.exists() and IDS.exists():
    call(
        "post",
        "/api/v1/projects/archive",
        params={"filename": ARCHIVE.name},
        content=ARCHIVE.read_bytes(),
        headers={"content-type": "application/octet-stream"},
    )
    report(json.loads(IDS.read_text()))
    sys.exit("reopened")

print("1. Data", flush=True)
call(
    "post",
    "/api/v1/projects/dataset",
    params={"filename": CSV.name},
    content=CSV.read_bytes(),
    headers={"content-type": "text/csv"},
)
for column, role in {
    "message_id": "identifier",
    "response_id": "group",
    "article_id": "group",
    "empathy": "outcome",
    "distress": "outcome",
    "essay": "text",
}.items():
    patch(f"/api/v1/data/roles/{column}", {"role": role})
patch("/api/v1/data/languages/essay", {"language": "English", "model": "researcher-confirmed"})
derived = [
    d["variable"] for d in call("get", "/api/v1/data/review").get("derived_descriptives", [])
]
length = next(v for v in derived if v.endswith("word_count") and "log" not in v)

print("2. Language", flush=True)
reps = {}
for label, model in [
    ("MPNet", "sentence-transformers/all-mpnet-base-v2"),
    ("MiniLM", "sentence-transformers/all-MiniLM-L6-v2"),
]:
    preview = call(
        "post",
        "/api/v1/language/preview",
        json={"text_fields": ["essay"], "model_id": model, "local_files_only": True},
    )
    strategy = "chunk_weighted" if preview.get("exceeding_fraction") else "truncate"
    reps[label] = post(
        "/api/v1/language/representations",
        {"strategy": strategy, "normalize": True, "batch_size": 32, "name": f"Essays · {label}"},
    )["analysis_id"]
ids = {"length": length, "representations": reps, "experiments": {}}
ids["comparison"] = post(
    "/api/v1/language/comparisons",
    {
        "representation_ids": [reps["MiniLM"], reps["MPNet"]],
        "name": "MiniLM vs MPNet",
        "n_neighbors": 5,
        "max_samples": 2000,
        "seed": 42,
    },
)["analysis_id"]

print("3. Modeling", flush=True)
common = {
    "outcomes": ["empathy", "distress"],
    "task": "regression",
    "folds": 5,
    "repeats": 5,
    "inner_folds": 3,
    "tune": True,
    "primary_metric": "r2",
    "exchangeability_confirmed": True,
    "seed": 42,
    "forest_max_depth": [None, 5],
    "forest_min_samples_leaf": [1, 5],
    "pca_component_values": [],
    "select_k_values": [],
}
length_set = {"name": "Length", "variables": [length], "representations": []}
both_set = {"name": "Length + text", "variables": [length], "representations": [reps["MPNet"]]}
grouped = {"validation_scheme": "group", "n_permutations": 999, "permutation_scheme": "group_level"}
experiments = {
    "beyond_length": {
        "name": "Does the essay predict empathy and distress beyond length?",
        "predictor_sets": [
            length_set,
            {"name": "Text", "variables": [], "representations": [reps["MPNet"]]},
            both_set,
        ],
        "group_column": "response_id",
        "comparison_reference": "Length",
        "comparison_candidate": "Length + text",
        **grouped,
    },
    "models": {
        "name": "MiniLM or MPNet?",
        "predictor_sets": [
            {"name": "MiniLM", "variables": [], "representations": [reps["MiniLM"]]},
            {"name": "MPNet", "variables": [], "representations": [reps["MPNet"]]},
        ],
        "group_column": "response_id",
        "comparison_reference": "MiniLM",
        "comparison_candidate": "MPNet",
        **grouped,
    },
    "new_articles": {
        "name": "Does it generalise to new news articles?",
        "predictor_sets": [length_set, both_set],
        "group_column": "article_id",
        "comparison_reference": "Length",
        "comparison_candidate": "Length + text",
        **grouped,
    },
    "ignoring_people": {
        "name": "Ordinary cross-validation (ignores that people wrote five essays)",
        "predictor_sets": [length_set, both_set],
        "validation_scheme": "kfold",
        "n_permutations": 0,
        "comparison_reference": "Length",
        "comparison_candidate": "Length + text",
    },
}
for key, spec in experiments.items():
    body = post(
        "/api/v1/modeling/experiments",
        {**common, **spec, "submission_id": f"buechel-{key}-{int(time.time())}"},
    )
    ids["experiments"][key] = body["analysis_id"]
IDS.write_text(json.dumps(ids, indent=1))
ARCHIVE.write_bytes(client.get("/api/v1/projects/archive").content)
report(ids)
print("done", flush=True)
