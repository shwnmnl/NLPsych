"""Structure discovery diagnostics and bounded, identity-aware validation."""
from .diagnostics import cluster_diagnostics, document_projection, topic_quality
from .stability import collapse_resampled_labels, match_clusters, representative_consistency
from .workflow import RerunSpec, compare_structures, fit_structure, resolved_settings, run_stability
from .materialize import apply_topic_assignments

__all__ = ["cluster_diagnostics", "document_projection", "topic_quality", "collapse_resampled_labels", "match_clusters",
           "representative_consistency", "RerunSpec", "compare_structures", "fit_structure", "resolved_settings", "run_stability",
           "apply_topic_assignments"]
