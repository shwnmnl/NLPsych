"""Verify a saved project by re-running its analyses and comparing the numbers.

This is what a reviewer does with a .nlpsych file: load it, re-run every analysis that has a
replay adapter, and check that the re-run tables match the saved ones. Each analysis gets one
of four statuses:

- ``matches``: every comparable table agrees within tolerance;
- ``differs``: at least one value differs (the largest difference is reported);
- ``not replayable``: no replay adapter exists, or a requirement (e.g. a model) is missing;
- ``failed``: replay was attempted and raised an error;
- ``not applicable``: not a computation in its own right (a multi-outcome container, a figure
  revision or a report); the analyses it is built from are checked individually.

Re-running uses each analysis's saved upstream inputs (e.g. the saved representation a topic
model was fitted on), so every analysis is checked independently of the others.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .reproduce import replay_analysis, replay_capability

# Result tables that legitimately vary between runs (wall-clock timings).
_SKIPPED_COLUMNS = {"elapsed_seconds"}

# Saved objects that are not computations themselves; their sources are verified instead.
_NOT_COMPUTATIONS = {
    "prediction_experiment": "Container for the per-outcome results, which are checked separately.",
    "figure": "Presentation of a saved analysis; the source analysis is checked separately.",
    "multipanel": "Composition of saved figures; their source analyses are checked separately.",
    "report": "Rendered from saved analyses, which are checked separately.",
}


def _compare_tables(saved: pd.DataFrame, rerun: pd.DataFrame, rtol: float, atol: float):
    """Return (comparable, largest numeric difference or None, mismatch description or None)."""
    if not isinstance(saved, pd.DataFrame) or not isinstance(rerun, pd.DataFrame):
        return False, None, None
    columns = [c for c in saved.columns if c in rerun.columns and c not in _SKIPPED_COLUMNS]
    if saved.shape[0] != rerun.shape[0]:
        return True, None, f"{saved.shape[0]} rows saved, {rerun.shape[0]} re-run"
    largest = 0.0
    for column in columns:
        left = saved[column].reset_index(drop=True)
        right = rerun[column].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            a, b = left.to_numpy(float), right.to_numpy(float)
            both_nan = np.isnan(a) & np.isnan(b)
            if (np.isnan(a) != np.isnan(b)).any():
                return True, None, f"column {column!r} has missing values in different rows"
            difference = np.abs(a - b)[~both_nan]
            if difference.size:
                largest = max(largest, float(difference.max()))
            if not np.allclose(a[~both_nan], b[~both_nan], rtol=rtol, atol=atol):
                return True, largest, f"column {column!r} differs"
        elif not left.astype(str).equals(right.astype(str)):
            return True, None, f"column {column!r} differs"
    return True, largest, None


def verify_project(
    project, *, analysis_ids=None, allow_model_downloads=False, rtol=1e-6, atol=1e-9
):
    """Re-run saved analyses and compare their tables with the saved results."""
    rows = []
    for identifier, saved in project.analyses.items():
        if analysis_ids is not None and identifier not in analysis_ids:
            continue
        base = {"id": identifier, "name": saved.name, "analysis_type": saved.analysis_type}
        if saved.analysis_type in _NOT_COMPUTATIONS:
            rows.append(
                {
                    **base,
                    "status": "not applicable",
                    "detail": _NOT_COMPUTATIONS[saved.analysis_type],
                }
            )
            continue
        if saved.stale:
            rows.append(
                {
                    **base,
                    "status": "not replayable",
                    "detail": "Stale: an input changed after it was saved.",
                }
            )
            continue
        capability = replay_capability(saved.result)
        if capability["status"] == "unsupported":
            rows.append({**base, "status": "not replayable", "detail": capability["reason"]})
            continue
        try:
            rerun = replay_analysis(
                project, saved.configuration(), allow_model_downloads=allow_model_downloads
            )
        except Exception as error:  # report every replay failure, never stop the whole check
            rows.append({**base, "status": "failed", "detail": f"{type(error).__name__}: {error}"})
            continue
        compared, largest, problems = 0, 0.0, []
        for name, table in saved.result.tables.items():
            comparable, difference, problem = _compare_tables(
                table, rerun.tables.get(name), rtol, atol
            )
            if not comparable:
                continue
            compared += 1
            largest = max(largest, difference or 0.0)
            if problem:
                problems.append(f"{name}: {problem}")
        if not compared:
            rows.append(
                {**base, "status": "not replayable", "detail": "No comparable result tables."}
            )
        elif problems:
            rows.append(
                {
                    **base,
                    "status": "differs",
                    "detail": "; ".join(problems[:3]),
                    "max_difference": largest,
                }
            )
        else:
            rows.append(
                {
                    **base,
                    "status": "matches",
                    "detail": f"{compared} table(s) agree",
                    "max_difference": largest,
                }
            )
    return pd.DataFrame(
        rows, columns=["id", "name", "analysis_type", "status", "detail", "max_difference"]
    )


def main(argv=None):
    """``nlpsych-replay PROJECT.nlpsych``: re-run a saved project and report agreement."""
    import argparse
    import json
    from pathlib import Path

    from nlpsych.project_io import load_project_archive

    parser = argparse.ArgumentParser(
        description="Re-run every replayable analysis in an .nlpsych project file and check "
        "that the results match the saved ones."
    )
    parser.add_argument("project", type=Path, help="Path to a .nlpsych file")
    parser.add_argument(
        "--allow-model-downloads",
        action="store_true",
        help="Download embedding models that are not in the local cache",
    )
    parser.add_argument("--json", type=Path, help="Also write the results to this JSON file")
    args = parser.parse_args(argv)
    project = load_project_archive(args.project.read_bytes())
    results = verify_project(project, allow_model_downloads=args.allow_model_downloads)
    width = max([len(str(name)) for name in results["name"]] + [8])
    for row in results.itertuples():
        print(f"{row.status:15} {str(row.name):{width}}  {row.detail}")
    counts = results["status"].value_counts().to_dict()
    print("\n" + ", ".join(f"{count} {status}" for status, count in counts.items()))
    if args.json:
        args.json.write_text(json.dumps(results.to_dict("records"), indent=2, default=str))
    raise SystemExit(1 if counts.get("differs") or counts.get("failed") else 0)
