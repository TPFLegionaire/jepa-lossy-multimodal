"""Standalone lossy asymmetric multimodal JEPA factorization (`jepa-lossy-multimodal` v0.3.1).

Resolves the lossy partial-observability open problem in Balestriero & LeCun (Oct 2026, arXiv:2610.39302 preprint)
and pairs 20 Hz occlusion-clipped, elevation-safe payload-tared JEPA belief & 1-step predictive pre-contact
cushioning above a passive 200 Hz `<= 8 N` force-admittance inner guard (Ma 2026, arXiv:2609.09597v2 preprint).
"""

from .loss import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    LossyMultimodalOutput,
    compute_sensor_health_gate,
    rbf_hsic_independence_penalty,
)
from .reflex import (
    ForceAdmittanceReflexGuard,
    ForceReflexStepOutput,
)

__version__ = "0.3.1"
__all__ = [
    "ForceAdmittanceReflexGuard",
    "ForceReflexStepOutput",
    "LossyMultimodalBeliefFusion",
    "LossyMultimodalGramLoss",
    "LossyMultimodalOutput",
    "compute_sensor_health_gate",
    "rbf_hsic_independence_penalty",
    "__version__",
]
