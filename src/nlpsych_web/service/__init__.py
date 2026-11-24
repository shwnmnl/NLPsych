"""Local application service for the NLPsych web workspace.

WebProjectService holds one active ProjectState and is split by workspace area:
each module below contributes one mixin, and core.py owns session state and helpers.
"""

from .core import MAX_ARCHIVE_BYTES, MAX_DATASET_BYTES, ServiceCore, WebServiceError
from .data import DataMixin
from .figures import FiguresMixin
from .language import LanguageMixin
from .measures import MeasuresMixin
from .modeling import ModelingMixin
from .objects import ObjectsMixin
from .reports import ReportsMixin
from .structure import StructureMixin


class WebProjectService(
    ObjectsMixin,
    DataMixin,
    MeasuresMixin,
    LanguageMixin,
    StructureMixin,
    ModelingMixin,
    FiguresMixin,
    ReportsMixin,
    ServiceCore,
):
    """One active, local-only project with atomic replacement semantics."""


__all__ = ["MAX_ARCHIVE_BYTES", "MAX_DATASET_BYTES", "WebProjectService", "WebServiceError"]
