"""Standalone lossy asymmetric multimodal JEPA factorization (`jepa-lossy-multimodal` v0.5.0).

Resolves the lossy partial-observability open problem in Balestriero & LeCun (Oct 2026, arXiv:2610.39302 preprint),
pairs 20 Hz occlusion-clipped, elevation-safe payload-tared JEPA belief & batched `H = 5` latent MPPI
world-model planning above a passive 200 Hz `<= 8 N` force-admittance inner guard (Ma 2026, arXiv:2609.09597v2 preprint),
and validates Sim-to-Real sensor performance via dual-backend Open X-Embodiment (`gs://gresearch/robotics`)
streaming with LOOCV Kalman precision-gated residual contact-spike forecasting on real Kuka IIWA `(50, 6)` F/T
peg insertion and real Franka Panda `6D` wrench pickup & insertion.
"""

from .loss import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    LossyMultimodalOutput,
    compute_sensor_health_gate,
    rbf_hsic_independence_penalty,
)
from .oxe_stream import (
    IAMLAB_CMU_PICKUP_INSERT_DATASET,
    OXE_GCS_BUCKET_PREFIX,
    OXE_HTTPS_BUCKET_PREFIX,
    STANFORD_KUKA_MULTIMODAL_DATASET,
    IamlabFrankaPickupInsertEpisode,
    StanfordKukaMultimodalEpisode,
    build_kuka_real_depth_foreground_occlusion,
    crc32c_bytes,
    dataset2https_url,
    dataset2path,
    iter_tfrecord_buffer,
    masked_crc32c,
    pack_tfrecord_example,
    parse_tf_example_proto,
    stream_iamlab_pickup_insert_episodes,
    stream_stanford_kuka_multimodal_episodes,
    verify_tfrecord_crc32c,
)
from .reflex import (
    ForceAdmittanceReflexGuard,
    ForceReflexStepOutput,
)
from .world_model_planner import (
    LatentMPPIPlanOutput,
    LatentWorldModelMPPIPlanner,
    PrecisionGatedResidualSpikeForecaster,
)

__version__ = "0.5.0"
__all__ = [
    "ForceAdmittanceReflexGuard",
    "ForceReflexStepOutput",
    "IAMLAB_CMU_PICKUP_INSERT_DATASET",
    "IamlabFrankaPickupInsertEpisode",
    "LatentMPPIPlanOutput",
    "LatentWorldModelMPPIPlanner",
    "LossyMultimodalBeliefFusion",
    "LossyMultimodalGramLoss",
    "LossyMultimodalOutput",
    "OXE_GCS_BUCKET_PREFIX",
    "OXE_HTTPS_BUCKET_PREFIX",
    "PrecisionGatedResidualSpikeForecaster",
    "STANFORD_KUKA_MULTIMODAL_DATASET",
    "StanfordKukaMultimodalEpisode",
    "__version__",
    "build_kuka_real_depth_foreground_occlusion",
    "compute_sensor_health_gate",
    "crc32c_bytes",
    "dataset2https_url",
    "dataset2path",
    "iter_tfrecord_buffer",
    "masked_crc32c",
    "pack_tfrecord_example",
    "parse_tf_example_proto",
    "rbf_hsic_independence_penalty",
    "stream_iamlab_pickup_insert_episodes",
    "stream_stanford_kuka_multimodal_episodes",
    "verify_tfrecord_crc32c",
]
