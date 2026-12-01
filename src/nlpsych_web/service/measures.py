"""Scale scoring, reliability and exploratory factor analysis."""

from __future__ import annotations

import numpy as np

from ..contracts import (
    AnalysisRunResponse,
    FactorRunRequest,
    ReliabilityRunRequest,
    ScaleApplyRequest,
)
from .core import (
    WebServiceError,
)


class MeasuresMixin:
    """Scale scoring, reliability and exploratory factor analysis. Mixed into WebProjectService."""

    def apply_scale(self, request: ScaleApplyRequest) -> AnalysisRunResponse:
        from nlpsych.measures import ScaleSpec, apply_scale

        project = self._ensure_revision(request.expected_revision)
        specification = request.model_dump(exclude={"expected_revision"})
        specification["items"] = tuple(specification["items"])
        specification["reverse_items"] = tuple(specification["reverse_items"])
        specification["subscales"] = {
            name: tuple(items) for name, items in specification["subscales"].items()
        }
        try:
            spec = ScaleSpec(**specification)
            result = apply_scale(project, spec)
            saved = project.save_analysis(result, f"Scoring · {spec.name}")
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "scale_invalid", str(error), field_errors={"scale": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(
            result, analysis_id=saved.id, created_variables=result.tables["scores"].columns
        )

    def preview_scale(self, request: ScaleApplyRequest) -> AnalysisRunResponse:
        """Validate and calculate scores without mutating project or working data."""
        from nlpsych.measures import ScaleSpec, score_scale

        project = self._ensure_revision(request.expected_revision)
        specification = request.model_dump(exclude={"expected_revision"})
        specification["items"] = tuple(specification["items"])
        specification["reverse_items"] = tuple(specification["reverse_items"])
        specification["subscales"] = {
            name: tuple(items) for name, items in specification["subscales"].items()
        }
        try:
            spec = ScaleSpec(**specification)
            result = score_scale(project.frame, spec)
        except (KeyError, TypeError, ValueError) as error:
            raise WebServiceError(
                "scale_invalid", str(error), field_errors={"scale": str(error)}
            ) from error
        equivalent = next(
            (
                saved.id
                for saved in project.analyses.values()
                if saved.analysis_type == "scale_scoring"
                and not saved.stale
                and saved.result.settings == result.settings
                and saved.result.provenance.get("input_hash") == result.provenance.get("input_hash")
            ),
            None,
        )
        from .measures_story import scale_story

        response = self._analysis_response(result, analysis_id=equivalent)
        try:
            # The preview skips the export checks (Rscript) to stay quick while the form changes.
            response.story = scale_story(project, spec.to_dict(), check_exports=False)
        except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
            response.story = None
        return response

    def run_reliability(self, request: ReliabilityRunRequest) -> AnalysisRunResponse:
        from nlpsych.measures import ScaleSpec, reliability

        project = self._ensure_revision(request.expected_revision)
        try:
            spec = (
                ScaleSpec.from_dict(project.scale_specs[request.scale_name])
                if request.scale_name
                else None
            )
            result = reliability(
                project.frame,
                tuple(request.items),
                spec=spec,
                omega=request.omega,
                omega_if_deleted=request.omega_if_deleted,
            )
            saved = project.save_analysis(result, request.name)
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "reliability_invalid", str(error), field_errors={"items": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id)

    def run_factor(self, request: FactorRunRequest) -> AnalysisRunResponse:
        from nlpsych.measures import (
            apply_factor_scores,
            assess_factor_structure,
            exploratory_factor_analysis,
        )

        project = self._ensure_revision(request.expected_revision)
        try:
            if request.operation == "assessment":
                result = assess_factor_structure(
                    project.frame,
                    tuple(request.items),
                    correlation=request.correlation,
                    parallel_iterations=request.parallel_iterations,
                    seed=request.seed,
                )
                created: tuple[str, ...] = ()
            else:
                result = exploratory_factor_analysis(
                    project.frame,
                    tuple(request.items),
                    n_factors=request.n_factors,
                    correlation=request.correlation,
                    extraction=request.extraction,
                    rotation=request.rotation,
                    score_method=request.score_method,
                    parallel_iterations=request.parallel_iterations,
                    seed=request.seed,
                )
                created = (
                    apply_factor_scores(project, result, prefix=request.score_prefix)
                    if request.apply_scores
                    else ()
                )
            saved = project.save_analysis(result, request.name)
            for name in created:
                project.derived_variables[name].definition["efa_analysis_id"] = saved.id
        except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
            raise WebServiceError(
                "factor_invalid", str(error), field_errors={"items": str(error)}
            ) from error
        with self._lock:
            self._dirty = True
        return self._analysis_response(result, analysis_id=saved.id, created_variables=created)
