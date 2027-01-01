"""Standalone lossy asymmetric multimodal JEPA factorization (`jepa-lossy-multimodal` v0.6.0).

Addresses modality-unique factor erasure under symmetric cross-modal alignment (Liang et al., NeurIPS 2023;
Dufumier et al., ICLR 2025) and partial-observability limitations of separately trained unimodal JEPAs
(Balestriero & LeCun, Oct 2026, arXiv:2610.39302 preprint), exporting both the compact label-free SSL
`LossyMultimodalJEPALoss` and the action-conditioned world-model `LossyMultimodalGramLoss`,
paired with 20 Hz occlusion-clipped, elevation-safe payload-tared JEPA belief & batched `H = 5` latent MPPI
world-model planning above a passive 200 Hz `<= 8 N` force-admittance inner guard (Ma 2026, arXiv:2609.09597v2 preprint),
and validated on real Kuka IIWA `(50, 6)` F/T peg insertion and real Franka Panda `6D` wrench pickup & insertion
from Open X-Embodiment (`gs://gresearch/robotics`).
"""

from .loss import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    LossyMultimodalJEPALoss,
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

__version__ = "0.6.0"
__all__ = [
    "ForceAdmittanceReflexGuard",
    "ForceReflexStepOutput",
    "IAMLAB_CMU_PICKUP_INSERT_DATASET",
    "IamlabFrankaPickupInsertEpisode",
    "LatentMPPIPlanOutput",
    "LatentWorldModelMPPIPlanner",
    "LossyMultimodalBeliefFusion",
    "LossyMultimodalGramLoss",
    "LossyMultimodalJEPALoss",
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
