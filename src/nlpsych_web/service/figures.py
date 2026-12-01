"""Saved figures: revisions, multipanels and HTML export."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import plotly.io as pio

from nlpsych.shared import json_safe

from ..adapters import (
    projection_source_from_project,
)
from ..contracts import (
    AnalysisRunResponse,
    FigureGalleryEntry,
    FigureGalleryResponse,
    FigureSpec,
    MultipanelFigureRequest,
    SavedFigureAppearance,
    SavedFigurePreviewRequest,
    SavedFigureResponse,
    SavedFigureRevisionRequest,
)
from ..demo import FIGURE_ID
from ..figures import build_projection_figure
from .core import (
    WebServiceError,
)


class FiguresMixin:
    """Saved figures: revisions, multipanels and HTML export. Mixed into WebProjectService."""

    def _resolve_saved_figure(self, object_id: str):
        from urllib.parse import unquote

        from nlpsych.figures import source_figure

        project = self._require_project()
        if object_id == FIGURE_ID:
            source = self._require_source()
            saved = project.analyses[source.source_projection_id]
            return saved, "__projection__", source_figure(project, saved.id, "__projection__")
        if object_id.startswith("figure:"):
            _, analysis_id, encoded_name = object_id.split(":", 2)
            figure_name = unquote(encoded_name)
        elif object_id in project.analyses and project.analyses[object_id].result.figures:
            analysis_id = object_id
            figure_name = next(iter(project.analyses[object_id].result.figures))
        else:
            raise WebServiceError(
                "figure_not_found", "Choose a current saved Plotly figure.", status_code=404
            )
        saved = project.analyses.get(analysis_id)
        if saved is None or saved.stale:
            raise WebServiceError(
                "figure_not_found", "The source analysis is missing or stale.", status_code=404
            )
        try:
            figure = source_figure(project, analysis_id, figure_name)
        except ValueError as error:
            raise WebServiceError("figure_not_supported", str(error)) from error
        return saved, figure_name, figure

    @staticmethod
    def _appearance_from_figure(figure) -> dict[str, Any]:
        title = figure.layout.title.text if figure.layout.title else ""
        meta = figure.layout.meta if isinstance(figure.layout.meta, dict) else {}
        projection_spec = meta.get("figure_spec", {}) if isinstance(meta, dict) else {}
        first = figure.data[0] if figure.data else None
        return {
            "title": str(title or ""),
            "subtitle": "",
            "x_label": getattr(getattr(figure.layout.xaxis, "title", None), "text", None),
            "y_label": getattr(getattr(figure.layout.yaxis, "title", None), "text", None),
            "x_range": tuple(figure.layout.xaxis.range) if figure.layout.xaxis.range else None,
            "y_range": tuple(figure.layout.yaxis.range) if figure.layout.yaxis.range else None,
            "x_tick_format": str(figure.layout.xaxis.tickformat or ""),
            "y_tick_format": str(figure.layout.yaxis.tickformat or ""),
            "template": "plotly_white",
            "show_legend": bool(figure.layout.showlegend is not False),
            "legend_position": "top",
            "legend_title": str(
                getattr(getattr(figure.layout.legend, "title", None), "text", None) or ""
            ),
            "width": int(figure.layout.width) if figure.layout.width else None,
            "height": int(figure.layout.height or 520),
            "font_family": str(figure.layout.font.family or "Arial"),
            "font_size": int(figure.layout.font.size or 14),
            "paper_bgcolor": str(figure.layout.paper_bgcolor or "white"),
            "plot_bgcolor": str(figure.layout.plot_bgcolor or "white"),
            "show_grid": bool(figure.layout.xaxis.showgrid is not False),
            "margin_left": int(figure.layout.margin.l or 58),
            "margin_right": int(figure.layout.margin.r or 32),
            "margin_top": int(figure.layout.margin.t or 82),
            "margin_bottom": int(figure.layout.margin.b or 56),
            "marker_size": float(
                getattr(getattr(first, "marker", None), "size", None)
                or projection_spec.get("point_size", 10)
            ),
            "marker_opacity": float(
                getattr(getattr(first, "marker", None), "opacity", None)
                or projection_spec.get("opacity", 0.82)
            ),
            "marker_symbol": "circle",
            "line_width": 2,
            "categorical_palette": "brand",
            "continuous_scale": "Viridis",
            "color_by": projection_spec.get("color_by"),
            "show_labels": bool(projection_spec.get("show_labels", False)),
            "annotation_text": "",
            "sanitize_hover": False,
            "show_panel_letters": True,
            "horizontal_spacing": 0.10,
            "vertical_spacing": 0.14,
        }

    def _projection_root(self, saved) -> str | None:
        """Resolve a styled revision to its authentic 2D projection, if any."""
        project = self._require_project()
        seen: set[str] = set()
        current = saved
        while current is not None and current.id not in seen:
            seen.add(current.id)
            if current.analysis_type == "projection":
                return current.id
            spec = current.result.settings.get("figure_spec", {})
            if spec.get("kind") != "styled_copy" or not spec.get("sources"):
                return None
            current = project.analyses.get(str(spec["sources"][0].get("analysis_id")))
        return None

    def _figure_for_appearance(self, saved, figure, appearance: dict[str, Any]):
        """Rebuild projection grouping from aligned working data; otherwise retain frozen traces."""
        projection_id = self._projection_root(saved)
        if not projection_id or appearance.get("color_by") is None:
            return figure
        source = projection_source_from_project(self._require_project(), projection_id)
        return build_projection_figure(
            source,
            FigureSpec(
                title=appearance.get("title") or "Semantic projection",
                point_size=float(appearance.get("marker_size", 10)),
                opacity=float(appearance.get("marker_opacity", 0.82)),
                color_by=str(appearance.get("color_by") or "none"),
                show_labels=bool(appearance.get("show_labels", False)),
            ),
        )

    def _saved_figure_response(
        self,
        saved,
        figure_name: str,
        figure,
        *,
        object_id: str | None = None,
        appearance: dict[str, Any] | None = None,
    ) -> SavedFigureResponse:
        payload = json.loads(pio.to_json(figure, validate=True, remove_uids=True))
        recorded_appearance = saved.result.settings.get("figure_spec", {}).get("appearance")
        defaults = SavedFigureAppearance().model_dump()
        recorded_values = {
            key: value for key, value in (recorded_appearance or {}).items() if value is not None
        }
        supplied_values = {
            key: value for key, value in (appearance or {}).items() if value is not None
        }
        resolved_appearance = {
            **defaults,
            **self._appearance_from_figure(figure),
            **recorded_values,
            **supplied_values,
        }
        projection_id = self._projection_root(saved)
        color_options = []
        if projection_id:
            linked = projection_source_from_project(self._require_project(), projection_id)
            keys = sorted({key for record in linked.records for key in record.metadata})
            for key in keys:
                values = [record.metadata.get(key) for record in linked.records]
                numeric = all(
                    value is None or isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in values
                )
                color_options.append(
                    {
                        "name": key,
                        "kind": "continuous" if numeric else "categorical",
                        "missing": sum(value is None for value in values),
                        "levels": len({str(value) for value in values if value is not None}),
                    }
                )
        reproduction = f'''"""Rebuild a pinned NLPsych figure revision from its safe project archive."""
from pathlib import Path
from nlpsych.figures import rebuild_figure, source_figure
from nlpsych.project_io import load_project_archive

project = load_project_archive(Path("project.nlpsych").read_bytes())
saved = project.analyses[{saved.id!r}]
# Stored Plotly is the faithful fallback if an upstream runtime source is absent.
# No model refit or unspecified in-session object is required.
try:
    figure = rebuild_figure(project, saved.result) if saved.analysis_type in {{"figure", "multipanel"}} else source_figure(project, saved.id, {figure_name!r})
except (KeyError, ValueError):
    figure = saved.result.figures[{figure_name!r}]
figure.write_json("nlpsych-figure.plotly.json")
figure.write_html("nlpsych-figure.html", include_plotlyjs=True)
'''
        return SavedFigureResponse(
            object_id=object_id or f"figure:{saved.id}:{figure_name}",
            analysis_id=saved.id,
            figure_name=figure_name,
            name=saved.name,
            figure=payload,
            appearance=resolved_appearance,
            provenance=json_safe(
                {
                    "source_data_hash": self._require_project().data_hash,
                    "analysis_type": saved.analysis_type,
                    "analysis_dependencies": saved.result.provenance.get(
                        "analysis_dependencies", []
                    ),
                    "figure_spec": saved.result.settings.get("figure_spec"),
                    "trace_hash": __import__("nlpsych.figures", fromlist=["trace_hash"]).trace_hash(
                        figure
                    ),
                    "projection_id": projection_id,
                    "color_options": color_options,
                    "effective_n": sum(
                        len(getattr(trace, "x", ()))
                        for trace in figure.data
                        if getattr(trace, "x", None) is not None
                    ),
                    "privacy_warning": "Interactive exports may contain row identifiers, hover text, predictions or source labels. They are not automatically deidentified.",
                    "static_export_formats": ["browser_png", "browser_svg"],
                    "static_export_unavailable": {
                        "pdf": "PDF requires an installed Plotly static renderer such as Kaleido; none is bundled."
                    },
                }
            ),
            reproduction_code=reproduction,
        )

    def figure_gallery(self) -> FigureGalleryResponse:
        """Figures people made, then the key charts of every current result (nothing is copied)."""
        from urllib.parse import quote

        from nlpsych.figures import KEY_FIGURES, USER_FIGURE_TYPES, has_figure

        project = self._require_project()
        archived = self._archived_analysis_ids(project)
        areas = {
            "prediction": "Modeling",
            "scale_scoring": "Measures",
            "efa": "Measures",
            "factor_assessment": "Measures",
            "structure": "Structure",
            "projection": "Language",
            "representation_comparison": "Language",
            "data_exploration": "Working data",
        }
        yours: list[FigureGalleryEntry] = []
        results: list[FigureGalleryEntry] = []
        for saved in reversed(list(project.analyses.values())):
            if saved.stale or saved.id in archived:
                continue
            kind = saved.analysis_type
            if kind in USER_FIGURE_TYPES and saved.result.figures:
                yours.append(
                    FigureGalleryEntry(
                        object_id=saved.id,
                        name=saved.name,
                        source_id=saved.id,
                        source_name={
                            "figure": "Your version",
                            "multipanel": "Your multipanel",
                            "data_exploration": "Quick plot",
                        }[kind],
                        area="Yours",
                        group="yours",
                        analysis_type=kind,
                    )
                )
                continue
            for figure_name, label in KEY_FIGURES.get(kind, []):
                if not has_figure(saved, figure_name):
                    continue
                if kind == "prediction":
                    outcome = str(saved.result.provenance.get("outcome") or saved.name)
                    name, source = f"{outcome} · {label}", saved.name.split(" · ")[0]
                elif kind == "scale_scoring":
                    scale = str(saved.result.settings.get("name"))
                    name, source = f"{scale} · {label}", f"Scale {scale}"
                else:
                    name, source = f"{saved.name} · {label}", saved.name
                results.append(
                    FigureGalleryEntry(
                        object_id=f"figure:{saved.id}:{quote(figure_name, safe='')}",
                        name=name,
                        source_id=saved.id,
                        source_name=source,
                        area=areas.get(kind, "Results"),
                        group="results",
                        analysis_type=kind,
                    )
                )
        return FigureGalleryResponse(entries=[*yours, *results])

    def saved_figure(self, object_id: str) -> SavedFigureResponse:
        saved, figure_name, figure = self._resolve_saved_figure(object_id)
        return self._saved_figure_response(saved, figure_name, figure, object_id=object_id)

    def preview_saved_figure(self, request: SavedFigurePreviewRequest) -> SavedFigureResponse:
        from nlpsych.figures import apply_appearance

        saved, figure_name, figure = self._resolve_saved_figure(request.object_id)
        appearance = request.appearance.model_dump()
        figure = self._figure_for_appearance(saved, figure, appearance)
        return self._saved_figure_response(
            saved,
            figure_name,
            apply_appearance(figure, appearance),
            object_id=request.object_id,
            appearance=appearance,
        )

    def save_figure_revision(self, request: SavedFigureRevisionRequest) -> AnalysisRunResponse:
        from nlpsych.figures import apply_appearance, trace_hash
        from nlpsych.shared import AnalysisResult, Diagnostic

        project = self._ensure_revision(request.expected_revision)
        source, figure_name, figure = self._resolve_saved_figure(request.object_id)
        appearance = request.appearance.model_dump()
        figure = self._figure_for_appearance(source, figure, appearance)
        styled = apply_appearance(figure, appearance)
        source_name = "__projection__" if request.object_id == FIGURE_ID else figure_name
        parent_revision = (
            int(source.result.settings.get("figure_revision", 0))
            if source.analysis_type in {"figure", "multipanel"}
            else 0
        )
        root_id = str(source.result.provenance.get("figure_revision_root_id", source.id))
        figure_spec = {
            "schema_version": 1,
            "kind": "styled_copy",
            "sources": [{"analysis_id": source.id, "figure_name": source_name}],
            "appearance": appearance,
        }
        if not request.intentional_fork:
            duplicate = next(
                (
                    item
                    for item in project.analyses.values()
                    if not item.stale
                    and item.analysis_type == "figure"
                    and item.result.settings.get("figure_spec") == figure_spec
                ),
                None,
            )
            if duplicate is not None:
                raise WebServiceError(
                    "figure_duplicate",
                    f"An identical saved figure revision already exists: {duplicate.name} ({duplicate.id}).",
                )
        result = AnalysisResult(
            "figure",
            inputs=source.result.inputs,
            settings={"figure_spec": figure_spec, "figure_revision": parent_revision + 1},
            results={
                "source_trace_hash": trace_hash(figure),
                "trace_hash": trace_hash(styled),
                "presentation_only_revision": True,
            },
            diagnostics=[
                Diagnostic(
                    "scientific_traces_unchanged",
                    "This revision changes layout presentation only; source trace values are unchanged.",
                    "success",
                )
            ],
            provenance={
                "analysis_dependencies": [source.id],
                "source_figure": {"analysis_id": source.id, "figure_name": source_name},
                "parent_figure_id": source.id
                if source.analysis_type in {"figure", "multipanel"}
                else None,
                "figure_revision_root_id": root_id,
                "source_data_hash": project.data_hash,
                "figure_schema_version": 1,
            },
            figures={"figure": styled},
        )
        try:
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError("figure_save_invalid", str(error)) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(saved.result, analysis_id=saved.id)

    def compose_multipanel(self, request: MultipanelFigureRequest) -> AnalysisRunResponse:
        from nlpsych.figures import compose_figures, source_figure, trace_hash
        from nlpsych.shared import AnalysisResult, Diagnostic

        project = self._ensure_revision(request.expected_revision)
        references = [item.model_dump() for item in request.sources]
        try:
            figures = [
                source_figure(project, item["analysis_id"], item["figure_name"])
                for item in references
            ]
            appearance = request.appearance.model_dump()
            combined = compose_figures(
                figures,
                [item["label"] for item in references],
                columns=request.columns,
                appearance=appearance,
            )
            dependencies = list(dict.fromkeys(item["analysis_id"] for item in references))
            inputs = tuple(
                dict.fromkeys(
                    name
                    for identifier in dependencies
                    for name in project.analyses[identifier].result.inputs
                )
            )
            result = AnalysisResult(
                "multipanel",
                inputs=inputs,
                settings={
                    "figure_spec": {
                        "schema_version": 1,
                        "kind": "multipanel",
                        "sources": references,
                        "columns": request.columns,
                        "appearance": appearance,
                    }
                },
                results={
                    "panels": len(figures),
                    "columns": min(request.columns, len(figures)),
                    "rows": int(np.ceil(len(figures) / min(request.columns, len(figures)))),
                    "source_trace_hashes": [trace_hash(figure) for figure in figures],
                    "trace_hash": trace_hash(combined),
                },
                diagnostics=[
                    Diagnostic(
                        "multipanel_compatibility",
                        "Compatible Plotly xy traces were copied without recomputing scientific values.",
                        "success",
                    )
                ],
                provenance={
                    "analysis_dependencies": dependencies,
                    "source_figures": references,
                    "source_data_hash": project.data_hash,
                    "figure_schema_version": 1,
                },
                figures={"figure": combined},
            )
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "multipanel_invalid", str(error), field_errors={"sources": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(saved.result, analysis_id=saved.id)

    def preview_multipanel(self, request: MultipanelFigureRequest) -> SavedFigureResponse:
        """Build a non-mutating Python multipanel preview from frozen saved sources."""
        from nlpsych.figures import compose_figures, source_figure, trace_hash

        project = self._ensure_revision(request.expected_revision)
        references = [item.model_dump() for item in request.sources]
        try:
            figures = [
                source_figure(project, item["analysis_id"], item["figure_name"])
                for item in references
            ]
            combined = compose_figures(
                figures,
                [item["label"] for item in references],
                columns=request.columns,
                appearance=request.appearance.model_dump(),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "multipanel_invalid", str(error), field_errors={"sources": str(error)}
            ) from error
        payload = json.loads(pio.to_json(combined, validate=True, remove_uids=True))
        return SavedFigureResponse(
            object_id="preview:multipanel",
            analysis_id="",
            figure_name="figure",
            name=request.name,
            figure=payload,
            appearance={**SavedFigureAppearance().model_dump(), **request.appearance.model_dump()},
            provenance=json_safe(
                {
                    "analysis_type": "multipanel_preview",
                    "source_data_hash": project.data_hash,
                    "source_figures": references,
                    "source_trace_hashes": [trace_hash(item) for item in figures],
                    "trace_hash": trace_hash(combined),
                    "panels": len(figures),
                    "columns": min(request.columns, len(figures)),
                    "non_mutating": True,
                    "privacy_warning": "Interactive exports may contain row identifiers, hover text, predictions or source labels. They are not automatically deidentified.",
                }
            ),
            reproduction_code="""# Save this multipanel first to download a project-pinned reconstruction recipe.\n""",
        )

    def saved_figure_html(
        self, object_id: str, appearance: SavedFigureAppearance | None = None
    ) -> str:
        from nlpsych.figures import apply_appearance

        saved, _, figure = self._resolve_saved_figure(object_id)
        if appearance is not None:
            values = appearance.model_dump()
            figure = apply_appearance(self._figure_for_appearance(saved, figure, values), values)
        return pio.to_html(figure, full_html=True, include_plotlyjs=True, validate=True)
