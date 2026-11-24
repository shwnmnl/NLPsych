"""Structure discovery diagnostics and bounded, identity-aware validation."""

from .diagnostics import cluster_diagnostics, document_projection, topic_quality
from .materialize import apply_topic_assignments
from .search import search_solutions
from .stability import collapse_resampled_labels, match_clusters, representative_consistency
from .workflow import RerunSpec, compare_structures, fit_structure, resolved_settings, run_stability

__all__ = [
    "cluster_diagnostics",
    "document_projection",
    "topic_quality",
    "collapse_resampled_labels",
    "match_clusters",
    "representative_consistency",
    "RerunSpec",
    "compare_structures",
    "fit_structure",
    "resolved_settings",
    "run_stability",
    "apply_topic_assignments",
    "search_solutions",
]
