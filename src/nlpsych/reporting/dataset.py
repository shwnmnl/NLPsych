"""Lossless scalar dataset exchange without pickle or arbitrary object loading."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _encode(value):
    if value is None:
        return None
    if value is pd.NA or value is pd.NaT or pd.isna(value):
        return {"type": "missing"}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else {"type": "float", "value": str(value)}
    if isinstance(value, (pd.Timestamp, datetime)):
        return {"type": "timestamp", "value": value.isoformat()}
    if isinstance(value, date):
        return {"type": "date", "value": value.isoformat()}
    if isinstance(value, pd.Timedelta):
        return {"type": "timedelta", "value": value.isoformat()}
    if isinstance(value, str):
        return value
    raise ValueError(f"Dataset export does not support scalar type {type(value).__name__}.")


def _decode(value):
    if not isinstance(value, dict):
        return value
    tag = value.get("type")
    if tag == "missing":
        return np.nan
    if tag == "float" and value.get("value") in {"inf", "-inf"}:
        return float(value["value"])
    if tag == "timestamp":
        return pd.Timestamp(value["value"])
    if tag == "date":
        return date.fromisoformat(value["value"])
    if tag == "timedelta":
        return pd.Timedelta(value["value"])
    raise ValueError("Dataset JSON contains an unsupported scalar tag.")


def serialize_dataset(frame):
    values = {
        "format": "nlpsych-dataframe-v1",
        "columns": list(frame.columns),
        "index": [_encode(v) for v in frame.index],
        "index_name": frame.index.name,
        "index_dtype": str(frame.index.dtype),
        "data": [[_encode(v) for v in row] for row in frame.itertuples(index=False, name=None)],
        "dtypes": {str(c): str(t) for c, t in frame.dtypes.items()},
        "categories": {
            c: {
                "values": [_encode(v) for v in frame[c].cat.categories],
                "ordered": frame[c].cat.ordered,
            }
            for c in frame
            if isinstance(frame[c].dtype, pd.CategoricalDtype)
        },
    }
    return json.dumps(values, ensure_ascii=False, allow_nan=False)


def deserialize_dataset(value):
    """Read a dataframe from the safe scalar JSON representation."""
    record = json.loads(value) if isinstance(value, (str, bytes, bytearray)) else value
    if record.get("format") != "nlpsych-dataframe-v1":
        raise ValueError("Expected an NLPsych dataset JSON or the original CSV.")
    index = pd.Index(
        [_decode(v) for v in record["index"]],
        dtype=record["index_dtype"],
        name=record.get("index_name"),
    )
    # Preserve object-column scalar types before applying the recorded dtype.
    frame = pd.DataFrame(
        {
            name: pd.Series([_decode(row[j]) for row in record["data"]], index=index, dtype=object)
            for j, name in enumerate(record["columns"])
        },
        index=index,
    )
    for name, dtype in record["dtypes"].items():
        if name in record.get("categories", {}):
            category = record["categories"][name]
            dtype = pd.CategoricalDtype(
                [_decode(v) for v in category["values"]], ordered=category["ordered"]
            )
        frame[name] = frame[name].astype(dtype)
    return frame


def read_dataset(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return deserialize_dataset(path.read_text())
