"""Presentation-only figure builders; statistical calculations live in nlpsych."""
from .exploration import exploration_figure
from nlpsych.data.plotting import multipanel_figure

__all__ = ["exploration_figure", "multipanel_figure"]
