"""Source-pinned report compositions built from saved scientific results."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from hashlib import sha256
from html import escape
from io import BytesIO
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import plotly.io as pio

from nlpsych.shared import AnalysisResult, Diagnostic, json_safe

from .manifest import build_bundle, safe_artifact_name
from .render import _md, _value, markdown_table, methods_text, scalar_results

REPORT_SCHEMA_VERSION = 2
REPORTABLE_TYPES = {
    "data_exploration",
    "linguistic_descriptives",
    "scale_scoring",
    "reliability",
    "efa",
    "representation",
    "projection",
    "projection_robustness",
    "representation_comparison",
    "structure",
    "structure_stability",
    "prediction",
    "prediction_experiment",
    "figure",
    "multipanel",
}


def eligible_analyses(project) -> list[Any]:
    """Return current saved results that can contribute factual report content."""
    project.refresh_staleness()
    return [
        entry
        for entry in project.analyses.values()
        if not entry.stale and entry.analysis_type in REPORTABLE_TYPES
    ]


def _block_id(kind: str, source_id: str, suffix: str = "") -> str:
    return f"{kind}:{source_id}:{suffix}".rstrip(":")


def _source_fingerprint(entry) -> str:
    payload = json.dumps(
        json_safe(entry.configuration()), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _pin(entry) -> dict[str, Any]:
    return {
        "source_revision": int(entry.result.settings.get("figure_revision", 1)),
        "revision_root_id": str(entry.result.provenance.get("figure_revision_root_id", entry.id)),
        "source_fingerprint": _source_fingerprint(entry),
        "source_status": "pinned",
        "newer_source_id": None,
    }


def default_blocks(project, analysis_ids: list[str]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    family_order = {
        "data_exploration": 0,
        "linguistic_descriptives": 0,
        "scale_scoring": 1,
        "reliability": 1,
        "efa": 1,
        "representation": 2,
        "projection": 2,
        "structure": 3,
        "structure_stability": 3,
        "prediction": 4,
        "prediction_experiment": 4,
        "figure": 5,
        "multipanel": 5,
    }
    ordered = sorted(
        enumerate(analysis_ids),
        key=lambda item: (family_order.get(project.analyses[item[1]].analysis_type, 9), item[0]),
    )
    for _, identifier in ordered:
        entry = project.analyses[identifier]
        blocks.append(
            {
                "id": _block_id("analysis", identifier),
                "kind": "analysis",
                "source_id": identifier,
                "figure_name": None,
                "placement": "main",
                "visible": True,
                "title": entry.name,
                "caption": "",
                **_pin(entry),
            }
        )
        for figure_name in entry.result.figures:
            blocks.append(
                {
                    "id": _block_id("figure", identifier, str(figure_name)),
                    "kind": "figure",
                    "source_id": identifier,
                    "figure_name": str(figure_name),
                    "placement": "main",
                    "visible": True,
                    "title": str(figure_name),
                    "caption": "",
                    **_pin(entry),
                }
            )
        blocks.append(
            {
                "id": _block_id("appendix", identifier),
                "kind": "appendix",
                "source_id": identifier,
                "figure_name": None,
                "placement": "appendix",
                "visible": True,
                "title": f"{entry.name} — technical record",
                "caption": "",
                **_pin(entry),
            }
        )
    return blocks


def validate_composition(project, analysis_ids: list[str], blocks: list[dict[str, Any]]) -> None:
    if not analysis_ids:
        raise ValueError("Select at least one current saved analysis.")
    if len(analysis_ids) != len(set(analysis_ids)):
        raise ValueError("Selected analysis identifiers must be unique.")
    eligible = {entry.id for entry in eligible_analyses(project)}
    unknown = set(analysis_ids) - eligible
    if unknown:
        raise ValueError(f"Report sources are missing, stale or unsupported: {sorted(unknown)}")
    block_ids = [str(block.get("id", "")) for block in blocks]
    if any(not identifier for identifier in block_ids) or len(block_ids) != len(set(block_ids)):
        raise ValueError("Report block identifiers must be nonempty and unique.")
    for block in blocks:
        if block.get("kind") not in {
            "analysis",
            "figure",
            "table",
            "appendix",
            "researcher_text",
            "technical_note",
            "section",
        }:
            raise ValueError("Report block kind is unsupported.")
        source_id = block.get("source_id")
        if source_id not in analysis_ids:
            raise ValueError("Every report block must pin one selected source analysis.")
        if block.get("placement") not in {"main", "appendix"}:
            raise ValueError("Report blocks must be placed in main or appendix.")
        if block.get("source_fingerprint") and block.get(
            "source_fingerprint"
        ) != _source_fingerprint(project.analyses[source_id]):
            raise ValueError(
                f"Pinned source {source_id} no longer matches its recorded fingerprint."
            )
        if block.get("kind") == "figure":
            name = block.get("figure_name")
            if name not in project.analyses[source_id].result.figures:
                raise ValueError(f"Pinned figure {source_id}/{name} is unavailable.")


def block_statuses(project, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decorate stored pins for display without silently changing the composition."""
    decorated = deepcopy(blocks)
    for block in decorated:
        source = project.analyses.get(block.get("source_id"))
        if source is None:
            block["source_status"] = "missing"
            continue
        root = str(
            block.get("revision_root_id")
            or source.result.provenance.get("figure_revision_root_id", source.id)
        )
        revisions = [
            entry
            for entry in project.analyses.values()
            if str(entry.result.provenance.get("figure_revision_root_id", entry.id)) == root
            and not entry.stale
        ]
        latest = max(
            revisions,
            key=lambda entry: int(entry.result.settings.get("figure_revision", 1)),
            default=source,
        )
        block["source_status"] = "newer_revision_available" if latest.id != source.id else "pinned"
        block["newer_source_id"] = latest.id if latest.id != source.id else None
    return decorated


def make_report_result(
    project,
    *,
    analysis_ids: list[str],
    blocks: list[dict[str, Any]],
    researcher_note: str = "",
    parent_report_id: str | None = None,
) -> AnalysisResult:
    validate_composition(project, analysis_ids, blocks)
    inputs = tuple(
        dict.fromkeys(
            name
            for identifier in analysis_ids
            for name in project.analyses[identifier].result.inputs
        )
    )
    inventory = [
        {
            "analysis_id": identifier,
            "name": project.analyses[identifier].name,
            "analysis_type": project.analyses[identifier].analysis_type,
            "created_at": project.analyses[identifier].created_at,
        }
        for identifier in analysis_ids
    ]
    main_count = sum(
        bool(block.get("visible", True)) and block.get("placement") == "main" for block in blocks
    )
    appendix_count = sum(
        bool(block.get("visible", True)) and block.get("placement") == "appendix"
        for block in blocks
    )
    return AnalysisResult(
        "report",
        inputs=inputs,
        settings={
            "report_schema_version": REPORT_SCHEMA_VERSION,
            "selected_analysis_ids": list(analysis_ids),
            "blocks": deepcopy(blocks),
            "researcher_note": researcher_note.strip(),
            "parent_report_id": parent_report_id,
        },
        results={
            "selected_analyses": len(analysis_ids),
            "main_blocks": main_count,
            "appendix_blocks": appendix_count,
            "hidden_blocks": sum(not bool(block.get("visible", True)) for block in blocks),
            "selection_policy": "researcher selected; no significance filter",
        },
        tables={"selection_scope": pd.DataFrame(inventory)},
        diagnostics=[
            Diagnostic(
                "report_facts_pinned",
                "Generated scientific facts remain pinned to exact saved analysis and figure identifiers.",
                "success",
            ),
            Diagnostic(
                "report_interpretation_scope",
                "Researcher commentary is stored separately; NLPsych does not generate causal, clinical or diagnostic conclusions.",
            ),
        ],
        provenance={
            "analysis_dependencies": list(analysis_ids),
            "source_data_hash": project.data_hash,
            "selection_includes_significance_filter": False,
            "report_schema_version": REPORT_SCHEMA_VERSION,
        },
    )


def _primary_table(entry) -> tuple[str, pd.DataFrame] | None:
    preferences = (
        "outcomes",
        "metrics",
        "reliability",
        "loadings",
        "scores",
        "topic_summary",
        "topics",
        "summary",
        "comparison",
        "coefficients",
    )
    for name in preferences:
        table = entry.result.tables.get(name)
        if isinstance(table, pd.DataFrame) and len(table.columns):
            return name, table
    return next(
        (
            (name, table)
            for name, table in entry.result.tables.items()
            if isinstance(table, pd.DataFrame) and len(table.columns)
        ),
        None,
    )


def _analysis_markdown(entry, block: dict[str, Any], max_rows: int) -> str:
    output = [f"## {_md(block.get('title') or entry.name)}", _md(methods_text(entry.result))]
    scalars = pd.DataFrame(scalar_results(entry.result.results))
    if len(scalars):
        output.extend(["### Key results", markdown_table(scalars, max_rows)])
    primary = _primary_table(entry)
    if primary is not None:
        name, table = primary
        output.extend([f"### {_md(name)}", markdown_table(table, max_rows)])
    if block.get("caption"):
        output.append("Researcher caption: " + _md(block["caption"]))
    output.append(
        f"System-generated facts · pinned source `{_md(entry.id)}` · fingerprint `{_source_fingerprint(entry)[:12]}`"
    )
    return "\n\n".join(output)


def _analysis_html(entry, block: dict[str, Any], max_rows: int) -> str:
    output = [
        f"<section data-source-id='{escape(entry.id, quote=True)}'><h2>{escape(block.get('title') or entry.name)}</h2>",
        f"<p>{escape(methods_text(entry.result))}</p>",
    ]
    scalars = pd.DataFrame(scalar_results(entry.result.results))
    if len(scalars):
        output.extend(
            [
                "<h3>Key results</h3><div class='table'>",
                scalars.head(max_rows).to_html(index=False, escape=True),
                "</div>",
            ]
        )
    primary = _primary_table(entry)
    if primary is not None:
        name, table = primary
        output.extend(
            [
                f"<h3>{escape(str(name))}</h3><div class='table'>",
                table.head(max_rows).to_html(escape=True, float_format=lambda value: _value(value)),
                "</div>",
            ]
        )
        if len(table) > max_rows:
            output.append(
                f"<p class='artifact-note'>Showing {max_rows} of {len(table)} rows; the package contains the complete CSV.</p>"
            )
    if block.get("caption"):
        output.append(
            f"<p class='researcher-note'><strong>Researcher caption:</strong> {escape(block['caption'])}</p>"
        )
    output.append(
        f"<p class='source-pin'>System-generated facts · pinned source {escape(entry.id)} · fingerprint {_source_fingerprint(entry)[:12]}</p></section>"
    )
    return "\n".join(output)


def _figure_path(entry, figure_name: str) -> str:
    return (
        "analyses/"
        + safe_artifact_name(entry.id)
        + "/figures/"
        + safe_artifact_name(figure_name)
        + ".html"
    )


def _figure_markdown(entry, block: dict[str, Any]) -> str:
    name = str(block["figure_name"])
    output = [
        f"## {_md(block.get('title') or name)}",
        f"[Open the pinned interactive figure]({_figure_path(entry, name)})",
    ]
    if block.get("caption"):
        output.append("Researcher caption: " + _md(block["caption"]))
    output.append(
        f"Pinned source: `{_md(entry.id)}` / `{_md(name)}` · revision {block.get('source_revision', 1)}"
    )
    return "\n\n".join(output)


def _figure_html(entry, block: dict[str, Any]) -> str:
    name = str(block["figure_name"])
    figure = entry.result.figures[name]
    if hasattr(figure, "to_plotly_json"):
        div_id = (
            "nlpsych-report-figure-" + sha256(f"{entry.id}:{name}".encode("utf-8")).hexdigest()[:16]
        )
        document = pio.to_html(
            figure, full_html=True, include_plotlyjs=True, validate=True, div_id=div_id
        )
        view = (
            f"<iframe title='{escape(name, quote=True)}' sandbox='allow-scripts' "
            f"style='width:100%;height:650px;border:0' srcdoc='{escape(document, quote=True)}'></iframe>"
        )
    elif hasattr(figure, "savefig"):
        view = f"<p>Static figure available in the package for pinned source {escape(entry.id)}/{escape(name)}.</p>"
    else:
        view = "<p class='warning'>This saved figure type cannot be rendered; its source remains listed.</p>"
    caption = (
        f"<p class='researcher-note'><strong>Researcher caption:</strong> {escape(block['caption'])}</p>"
        if block.get("caption")
        else ""
    )
    return (
        f"<section data-source-id='{escape(entry.id, quote=True)}'><h2>{escape(block.get('title') or name)}</h2>"
        f"{view}{caption}<p class='source-pin'>Pinned source: {escape(entry.id)} / {escape(name)} · revision {block.get('source_revision', 1)}</p></section>"
    )


def _authored_markdown(block: dict[str, Any]) -> str:
    return f"## {_md(block.get('title') or 'Researcher note')}\n\nResearcher-authored: {_md(block.get('caption') or '')}"


def _authored_html(block: dict[str, Any]) -> str:
    return (
        f"<section class='researcher-note'><h2>{escape(block.get('title') or 'Researcher note')}</h2>"
        f"<p><strong>Researcher-authored:</strong> {escape(block.get('caption') or '')}</p></section>"
    )


def _appendix_markdown(entry, block: dict[str, Any]) -> str:
    output = [f"### {_md(block.get('title') or entry.name)}", _md(methods_text(entry.result))]
    for name, table in entry.result.tables.items():
        if isinstance(table, pd.DataFrame):
            path = (
                "analyses/"
                + safe_artifact_name(entry.id)
                + "/tables/"
                + safe_artifact_name(name)
                + ".csv"
            )
            output.append(f"- [{_md(name)}]({path}) — {len(table)} rows")
    if entry.result.diagnostics:
        output.append("Diagnostics:")
        output.extend(
            f"- **{_md(item.severity)}:** {_md(item.message)}" for item in entry.result.diagnostics
        )
    output.extend(
        [
            "Recorded configuration and provenance:",
            "```json\n"
            + json.dumps(json_safe(entry.configuration()), indent=2, ensure_ascii=False)
            + "\n```",
        ]
    )
    return "\n\n".join(output)


def _appendix_html(entry, block: dict[str, Any]) -> str:
    rows = []
    for name, table in entry.result.tables.items():
        if isinstance(table, pd.DataFrame):
            path = (
                "analyses/"
                + safe_artifact_name(entry.id)
                + "/tables/"
                + safe_artifact_name(name)
                + ".csv"
            )
            rows.append(
                f"<li><a href='{escape(path, quote=True)}'>{escape(str(name))}</a> — {len(table)} rows</li>"
            )
    diagnostics = "".join(
        f"<li><strong>{escape(item.severity)}:</strong> {escape(item.message)}</li>"
        for item in entry.result.diagnostics
    )
    configuration = escape(
        json.dumps(json_safe(entry.configuration()), indent=2, ensure_ascii=False)
    )
    return (
        f"<section data-source-id='{escape(entry.id, quote=True)}'><h3>{escape(block.get('title') or entry.name)}</h3>"
        f"<p>{escape(methods_text(entry.result))}</p><ul>{''.join(rows)}</ul>"
        f"{'<h4>Diagnostics</h4><ul>' + diagnostics + '</ul>' if diagnostics else ''}"
        f"<details><summary>Recorded configuration and provenance</summary><pre>{configuration}</pre></details></section>"
    )


def render_composed_markdown(project, report_result: AnalysisResult, *, max_rows: int = 30) -> str:
    settings = report_result.settings
    validate_composition(project, settings["selected_analysis_ids"], settings["blocks"])
    output = [
        f"# {_md(project.name)}",
        "Generated from pinned NLPsych analysis objects. Scientific interpretation remains the researcher's responsibility.",
        "Selection scope: researcher-selected current analyses; no statistical-significance filter was applied.",
    ]
    note = settings.get("researcher_note", "")
    if note:
        output.extend(["## Researcher note", _md(note)])
    for placement, heading in (("main", None), ("appendix", "# Supporting appendix")):
        if heading:
            output.append(heading)
        for block in settings["blocks"]:
            if not block.get("visible", True) or block.get("placement") != placement:
                continue
            entry = project.analyses[block["source_id"]]
            if block["kind"] == "analysis":
                output.append(_analysis_markdown(entry, block, max_rows))
            elif block["kind"] == "figure":
                output.append(_figure_markdown(entry, block))
            elif block["kind"] == "researcher_text":
                output.append(_authored_markdown(block))
            else:
                output.append(_appendix_markdown(entry, block))
    return "\n\n".join(output) + "\n"


def render_composed_html(project, report_result: AnalysisResult, *, max_rows: int = 30) -> str:
    settings = report_result.settings
    validate_composition(project, settings["selected_analysis_ids"], settings["blocks"])
    output = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{escape(project.name)}</title>",
        "<style>body{max-width:1080px;margin:3rem auto;padding:0 1.5rem;font:16px/1.62 system-ui;color:#17212b}h1,h2,h3{line-height:1.25}section{margin:2.7rem 0}table{border-collapse:collapse;font-size:.88rem}th,td{padding:.4rem .65rem;border-bottom:1px solid #d5dde4;text-align:left}th{background:#f3f5f7}.table{overflow:auto}.researcher-note{border-left:3px solid #7467d7;padding:.65rem 1rem;background:#f7f6ff}.source-pin,.artifact-note{color:#65717d;font-size:.86rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style></head><body>",
        f"<h1>{escape(project.name)}</h1>",
        "<p>Generated from pinned NLPsych analysis objects. Scientific interpretation remains the researcher's responsibility.</p>",
        "<p><strong>Selection scope:</strong> researcher-selected current analyses; no statistical-significance filter was applied.</p>",
    ]
    note = settings.get("researcher_note", "")
    if note:
        output.extend(
            [
                "<section class='researcher-note'><h2>Researcher note</h2>",
                f"<p>{escape(note)}</p></section>",
            ]
        )
    for placement, heading in (("main", None), ("appendix", "Supporting appendix")):
        if heading:
            output.append(f"<h1>{heading}</h1>")
        for block in settings["blocks"]:
            if not block.get("visible", True) or block.get("placement") != placement:
                continue
            entry = project.analyses[block["source_id"]]
            if block["kind"] == "analysis":
                output.append(_analysis_html(entry, block, max_rows))
            elif block["kind"] == "figure":
                output.append(_figure_html(entry, block))
            elif block["kind"] == "researcher_text":
                output.append(_authored_html(block))
            else:
                output.append(_appendix_html(entry, block))
    output.append("</body></html>")
    return "\n".join(output)


_SENSITIVE_COLUMN = re.compile(
    r"(?:text|narrative|prediction|observ|source.?index|participant|subject|response|identifier|\bid\b)",
    re.I,
)


def export_disclosure(
    project, report_result: AnalysisResult, *, include_data: bool
) -> dict[str, Any]:
    """Conservatively identify row-level material even when raw data are omitted."""
    selected = report_result.settings["selected_analysis_ids"]
    findings: list[dict[str, str]] = []
    dataset_rows = len(project.dataset) if project.dataset is not None else 0
    for identifier in selected:
        entry = project.analyses[identifier]
        for name, table in entry.result.tables.items():
            if not isinstance(table, pd.DataFrame) or table.empty:
                continue
            text_columns = [
                str(column) for column in table.columns if _SENSITIVE_COLUMN.search(str(column))
            ]
            object_text = table.select_dtypes(include=["object", "string"]).astype("string")
            long_text = bool(
                not object_text.empty
                and object_text.apply(lambda column: column.str.len().max()).max() >= 40
            )
            row_aligned = bool(dataset_rows and len(table) >= max(2, int(dataset_rows * 0.5)))
            if text_columns or long_text or row_aligned:
                findings.append(
                    {
                        "analysis_id": identifier,
                        "artifact": f"table:{name}",
                        "reason": "row-level columns/text or source-sized records detected",
                    }
                )
        for name, figure in entry.result.figures.items():
            if not hasattr(figure, "to_plotly_json"):
                continue
            payload = figure.to_plotly_json()
            for trace in payload.get("data", []):
                if any(
                    trace.get(field) is not None for field in ("customdata", "hovertext", "text")
                ):
                    findings.append(
                        {
                            "analysis_id": identifier,
                            "artifact": f"figure:{name}",
                            "reason": "trace contains hover, label or custom row data",
                        }
                    )
                    break
    return {
        "uploaded_dataset_included": bool(include_data),
        "source_dataset_present": bool(include_data),
        "authored_report_text_present": bool(
            report_result.settings.get("researcher_note")
            or any(
                block.get("kind") == "researcher_text" and block.get("visible", True)
                for block in report_result.settings.get("blocks", [])
            )
        ),
        "activity_history_present": False,
        "activity_history_note": "No exhaustive activity ledger is exported; saved object timestamps are an incomplete project inventory.",
        "row_level_result_artifacts_present": bool(findings),
        "row_level_artifacts": findings,
        "warning": (
            "The uploaded source dataset is included."
            if include_data
            else "The uploaded source dataset is omitted, but result tables, predictions, labels, hover data or narrative text may still contain participant-level information."
        ),
        "project_archive_note": ".nlpsych project exports include the original source dataset and are a separate editable artifact.",
        "inventory_scope": "The manifest lists every saved analysis; report_analysis_ids lists only selected report sources.",
    }


def build_composed_bundle(
    project,
    report_result: AnalysisResult,
    *,
    include_data: bool = False,
    max_rows: int = 30,
    omit_sensitive: bool = False,
) -> bytes:
    selected = list(report_result.settings["selected_analysis_ids"])
    validate_composition(project, selected, report_result.settings["blocks"])
    scoped = deepcopy(project)
    for entry in scoped.analyses.values():
        entry.include_in_report = entry.id in selected
    base = build_bundle(
        scoped,
        include_data=include_data,
        max_table_rows=max_rows,
        inline_tables=False,
        inline_figures=False,
    )
    disclosure = export_disclosure(project, report_result, include_data=include_data)
    sensitive = {
        (item["analysis_id"], item["artifact"]) for item in disclosure["row_level_artifacts"]
    }
    source = ZipFile(BytesIO(base), "r")
    output = BytesIO()
    with source, ZipFile(output, "w", compression=ZIP_DEFLATED) as target:
        omitted: list[str] = []
        for info in source.infolist():
            if info.filename in {"report.html", "report.md", "manifest.json", "disclosure.json"}:
                continue
            if omit_sensitive and any(
                safe_artifact_name(identifier) in info.filename
                and (
                    (
                        artifact.startswith("table:")
                        and "/tables/" in info.filename
                        and safe_artifact_name(artifact[6:]) in info.filename
                    )
                    or (
                        artifact.startswith("figure:")
                        and "/figures/" in info.filename
                        and safe_artifact_name(artifact[7:]) in info.filename
                    )
                )
                for identifier, artifact in sensitive
            ):
                omitted.append(info.filename)
                continue
            target.writestr(info, source.read(info.filename))
        manifest = json.loads(source.read("manifest.json"))
        manifest["report_analysis_ids"] = selected
        manifest["report_composition"] = json_safe(report_result.settings)
        manifest["selection_scope"] = {
            "selected_report_sources": selected,
            "saved_project_analyses": [entry.id for entry in project.analyses.values()],
            "exported_artifacts": [
                item for item in manifest.get("artifacts", []) if item.get("path") not in omitted
            ],
            "omitted_artifacts": omitted,
        }
        manifest["source_fingerprints"] = {
            identifier: _source_fingerprint(project.analyses[identifier]) for identifier in selected
        }
        manifest["replay_qualification"] = {
            str(item.get("analysis_id") or item.get("id")): item.get("replay", {})
            for item in manifest.get("analyses", [])
        }
        disclosure["sensitive_artifacts_omitted"] = omitted
        disclosure["privacy_filter_requested"] = bool(omit_sensitive)
        manifest["export_disclosure"] = disclosure
        target.writestr(
            "report.html", render_composed_html(project, report_result, max_rows=max_rows)
        )
        target.writestr(
            "report.md", render_composed_markdown(project, report_result, max_rows=max_rows)
        )
        target.writestr("disclosure.json", json.dumps(disclosure, indent=2, ensure_ascii=False))
        target.writestr(
            "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
        )
        hashes = {
            info.filename: sha256(target.read(info.filename)).hexdigest()
            for info in target.infolist()
        }
        target.writestr("package-checksums.json", json.dumps(hashes, indent=2, sort_keys=True))
    return output.getvalue()
