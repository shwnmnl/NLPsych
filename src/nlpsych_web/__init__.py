"""The local NLPsych workspace: a FastAPI service around `nlpsych` that serves the React interface."""

from .figures import FigureSpec, ProjectionSource, build_projection_figure

__all__ = ["FigureSpec", "ProjectionSource", "build_projection_figure"]
