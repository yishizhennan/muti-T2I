"""
Evaluation Metrics Package
"""

from .identity_consistency import (
    IdentityConsistencyMetric,
    compute_subject_consistency,
)
from .temporal_coherence import (
    TemporalCoherenceMetric,
    compute_frame_difference,
)
from .background_diversity import (
    FIDMetric,
    LPIPSDiversity,
    InceptionV3Features,
)
from .metrics import (
    MetricsEvaluator,
    EvaluationResult,
    evaluate_generated_video,
)

__all__ = [
    # Identity
    "IdentityConsistencyMetric",
    "compute_subject_consistency",
    # Temporal
    "TemporalCoherenceMetric",
    "compute_frame_difference",
    # Background
    "FIDMetric",
    "LPIPSDiversity",
    "InceptionV3Features",
    # Unified
    "MetricsEvaluator",
    "EvaluationResult",
    "evaluate_generated_video",
]
