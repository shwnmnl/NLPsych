"""Session-local draft controls without modifying Streamlit's global functions."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy

import streamlit as _streamlit
from nlpsych.shared import dataframe_hash

_project = ContextVar("nlpsych_control_project", default=None)
_CONTROLS = {"checkbox", "radio", "selectbox", "multiselect", "slider", "number_input",
             "text_input", "text_area", "color_picker"}
_AUTHORITATIVE = ("saved_name_", "saved_include_", "report_include_", "lang2_report_", "lang2_rename_")


@contextmanager
def control_scope(project):
    token = _project.set(project)
    try:
        yield
    finally:
        _project.reset(token)


class _Widgets:
    def __getattr__(self, name):
        original = getattr(_streamlit, name)
        if name not in _CONTROLS and name != "data_editor":
            return original

        def widget(*args, **kwargs):
            project, key = _project.get(), kwargs.get("key")
            if project is None or key is None or str(key).startswith(_AUTHORITATIVE):
                return original(*args, **kwargs)
            controls = project.configurations.setdefault("widget_controls", {})
            if name == "data_editor":
                source = args[0] if args else kwargs["data"]
                if not hasattr(source, "columns"):
                    return original(*args, **kwargs)
                fingerprint = dataframe_hash(source)
                record = controls.get(key)
                if not record or record.get("source_hash") != fingerprint:
                    record = {"source_hash": fingerprint, "base": source.copy(), "edited": source.copy()}
                elif key not in _streamlit.session_state:
                    record["base"] = record["edited"].copy()
                if args:
                    args = (record["base"], *args[1:])
                else:
                    kwargs["data"] = record["base"]
                result = original(*args, **kwargs)
                record["edited"] = result.copy()
                controls[key] = record
                return result
            if key not in _streamlit.session_state and key in controls:
                value = deepcopy(controls[key])
                valid = True
                if name in {"selectbox", "radio", "multiselect"}:
                    options = list(kwargs.get("options", args[1] if len(args) > 1 else []))
                    if name == "multiselect":
                        value = [v for v in value if v in options]
                    else:
                        valid = value in options
                if name in {"number_input", "slider"} and isinstance(value, (int, float)):
                    low = kwargs.get("min_value", args[1] if len(args) > 1 else None)
                    high = kwargs.get("max_value", args[2] if len(args) > 2 else None)
                    valid = (low is None or value >= low) and (high is None or value <= high)
                if valid:
                    _streamlit.session_state[key] = value
            result = original(*args, **kwargs)
            controls[key] = deepcopy(result)
            return result
        return widget


st = _Widgets()
