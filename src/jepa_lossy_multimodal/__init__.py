"""Standalone lossy asymmetric multimodal JEPA factorization (`jepa-lossy-multimodal` v0.2.1).

Resolves the lossy partial-observability open problem in Balestriero & LeCun (Oct 2026, arXiv:2610.39302)
by decomposing paired embeddings into a cross-predicted shared intersection plus nonlinearly residualized,
precision-gated, action-conditioned modality-private complements.
"""

from .loss import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    LossyMultimodalOutput,
    compute_sensor_health_gate,
    rbf_hsic_independence_penalty,
)

__version__ = "0.2.1"
__all__ = [
    "LossyMultimodalBeliefFusion",
    "LossyMultimodalGramLoss",
    "LossyMultimodalOutput",
    "compute_sensor_health_gate",
    "rbf_hsic_independence_penalty",
    "__version__",
]
