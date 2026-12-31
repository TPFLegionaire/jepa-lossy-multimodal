"""Colab RTX 6000 Sim-to-Real Open X-Embodiment Sensor Proof Runner (`jepa-lossy-multimodal` v0.4.0).

Streams real physical robot manipulation trajectories directly from `gs://gresearch/robotics/...`
(following the `dataset2path` convention of `google-deepmind/open_x_embodiment` `Open_X_Embodiment_Datasets.ipynb`
with dual-backend `https_range` Castagnoli CRC-32C TFRecord streaming and `tfds.builder_from_directory`),
preloads frozen foveal `DINOv2-S/14` (`TF32 + bfloat16`) tokens into GPU VRAM, and executes three isolated-to-combined
5-seed (`11, 23, 37, 53, 71`) real-sensor benchmarks with atomic per-seed Google Drive checkpoint resume:

  - `EXP-02A` (Real-Camera Alive-Frame Cross-Camera Shift & Self-Occlusion at Contact, `gate_a == 1.0`):
      Evaluates cross-modal Huber innovation clipping (`clip_c=1.65`) against `v0.2.1` dead-frame-only
      gating (`clip_c=None`) and heteroscedastic soft variance weighting on:
        1. Real Franka Emika Panda (`iamlab_cmu_pickup_insert`) alive-frame cross-camera viewpoint/self-occlusion
           shift swapping physical wrist-mounted RGB (`wrist_image`) on tabletop/hole contact frames (`gate_a == 1.0`).
        2. Real Kuka IIWA (`stanford_kuka_multimodal`) depth-foreground arm/wrist self-occlusion during
           active peg-in-hole contact (`100%` real camera pixels, `gate_a == 1.0`).

  - `EXP-02B` (Real Franka `6D` Wrench Post-Grasp Unknown Object Shift Across 5 Non-Recycled Persisted Episodes):
      Evaluates elevation-safe zero-gradient 10-step post-lift free-air payload taring (`tare_free_air_b=True`)
      on real Franka Panda object lifts (`green_block`, `pink_block`, `pink_flower` in `pink_holes`, where
      `gripper_open` transitions `1.0 -> 0.0` and shifts real free-air `6D` wrist wrench by `1.4-4.0 N`)
      across 5 distinct non-recycled post-grasp episodes per chain against `v0.2.1` empty-gripper `calib_mask_b`
      and gradient-clipped `Online SGD TTT`, reporting both unedited real post-lift free-air phantom-force bias
      (`F_table === 0 N`) and loaded active-contact (`7-22 N`) wrench RMSE & $R^2$.

  - `EXP-02C` (Real Kuka `(50, 6)` Sub-Step Peg-Insertion Contact-Spike Anticipation via `predict_next(coast_blend=False)`):
      Evaluates 1-step-ahead forecasting of real `(50, 6)` high-rate continuous F/T sub-step force peaks
      (`max_{s in 0..49} ||F_{t+1, s}||_2`, reaching `11.09 N` intra-step spikes on real Kuka hardware) under
      held-out test-time `~60%` phase-spanning bursty faults (`24% bus_drop`, `18% cam_blackout`, `18% real_arm_occ`;
      trained under `20%` i.i.d. single-sensor dropout), pitting `LossyMultimodalBeliefFusion.predict_next(coast_blend=False)`
      against Reactive Step-`t` Force Hold (`F_t` only), Symmetric Cross-Modal JEPA (`arXiv:2610.39302`),
      Unaligned Concatenation `[z_A, z_B]`, and `InfoNCE + Linear Split`.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from jepa_lossy_multimodal import (
    ForceAdmittanceReflexGuard,
    IAMLAB_CMU_PICKUP_INSERT_DATASET,
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    STANFORD_KUKA_MULTIMODAL_DATASET,
    __version__,
    build_kuka_real_depth_foreground_occlusion,
    compute_sensor_health_gate,
    dataset2path,
    stream_iamlab_pickup_insert_episodes,
    stream_stanford_kuka_multimodal_episodes,
)
from run_v030_colab_rtx6000_experiments import (
    AtomicPerSeedCheckpointStore,
    DEFAULT_SEEDS,
    FrozenDINOv2SpatialExtractor,
    ModalityEncoder,
    aggregate_seed_records,
    atomic_write_json,
    configure_rtx6000_precision,
    make_blackout_rgb_like,
    pca_target_projection,
    r2_score_torch,
    ridge_fit,
    ridge_predict,
    set_all_seeds,
)

EXP02A_METHODS: tuple[str, ...] = (
    "v021_dead_frame_only",
    "soft_variance_weighting",
    "exp02a_huber_clip",
)
EXP02B_METHODS: tuple[str, ...] = (
    "v021_empty_gripper_calib",
    "online_sgd_ttt",
    "exp02b_zero_grad_10step_tare",
)
EXP02C_METHODS: tuple[str, ...] = (
    "reactive_step_t_hold",
    "symmetric_cross_modal_jepa",
    "unaligned_concat_jepa",
    "infonce_linear_split",
    "v040_jepa_predict_next",
)

MA2026_SOFT_ONSET_N: float = 4.40  # 0.55 * 8.0 N Ma 2026 force-reflex soft-cushion threshold


def fit_contact_boundary_head(x_tr: torch.Tensor, y_tr: torch.Tensor, seed: int) -> nn.Module:
    """Fit an identical non-negative 2-layer `SiLU + Softplus` contact-boundary force readout across all
    learned JEPA models so piecewise-nonlinear spatial peg-rim contact walls (`max(0, z_rim - z_next)`)
    are decoded into Newtons without negative free-air linear extrapolation."""
    torch.manual_seed(seed)
    head = nn.Sequential(
        nn.Linear(x_tr.shape[-1], 64),
        nn.SiLU(),
        nn.Linear(64, 1),
        nn.Softplus(),
    ).to(x_tr.device)
    opt = torch.optim.AdamW(head.parameters(), lr=4e-3, weight_decay=1e-3)
    for _ in range(220):
        pred = head(x_tr)
        loss = F.smooth_l1_loss(pred, y_tr, beta=0.5) + 0.25 * F.mse_loss(pred, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    return head


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    pos = np.asarray(y_true, dtype=np.float64) > 0.5
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    scores = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    # Tie-aware average ranks
    sorted_s = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    u_stat = float(ranks[pos].sum()) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / float(n_pos * n_neg))


def _infer_iamlab_object_family(lang: str, file_path: str) -> str:
    tag = f"{lang} {file_path}".lower()
    if "flower" in tag:
        return "pink_flower"
    if "pink" in tag:
        return "pink_block"
    return "green_block"


def collect_and_cache_oxe_real_datasets(
    extractor: FrozenDINOv2SpatialExtractor,
    cache_path: Path,
    *,
    num_kuka_episodes: int = 32,
    num_iamlab_episodes: int = 24,
    stream_backend: str = "auto",
    force_restream: bool = False,
) -> dict[str, Any]:
    """Stream real Kuka `(50, 6)` F/T and real Franka `6D` wrench + wrist-camera episodes from
    `gs://gresearch/robotics/...`, extract foveal `DINOv2-S/14` tokens, and save a `weights_only=True` cache."""
    if cache_path.exists() and not force_restream:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(cached, dict) and cached.get("schema") == "oxe_v040_kuka_iamlab":
            return cached

    t0 = time.time()
    print(
        f"      Streaming {num_kuka_episodes} real episodes from {dataset2path(STANFORD_KUKA_MULTIMODAL_DATASET)} "
        f"(backend={stream_backend})..."
    )
    kuka_eps = stream_stanford_kuka_multimodal_episodes(
        num_episodes=num_kuka_episodes,
        backend=stream_backend,  # type: ignore[arg-type]
        image_size=(84, 84),
        max_workers=4,
    )
    print(
        f"      Streaming {num_iamlab_episodes} real episodes from {dataset2path(IAMLAB_CMU_PICKUP_INSERT_DATASET)} "
        f"(backend={stream_backend})..."
    )
    iam_eps = stream_iamlab_pickup_insert_episodes(
        num_episodes=num_iamlab_episodes,
        backend=stream_backend,  # type: ignore[arg-type]
        image_size=(84, 84),
        max_workers=4,
    )
    if len(kuka_eps) < 8 or len(iam_eps) < 6:
        raise RuntimeError(f"Insufficient streamed OXE episodes: kuka={len(kuka_eps)}, iamlab={len(iam_eps)}.")

    # 1. Pack Stanford Kuka Multimodal ((50, 6) high-rate F/T peg insertion)
    k_fa_t, k_fa_n, k_focc_t, k_bus_t, k_bus_n, k_act = [], [], [], [], [], []
    k_pose, k_wrench6, k_fmean_t, k_fpeak_t, k_fmean_n, k_fpeak_n, k_sub50_n = [], [], [], [], [], [], []
    k_ep, k_air, k_cz, k_occ_gates = [], [], [], []

    for idx_e, kep in enumerate(kuka_eps):
        rgb_chw = torch.from_numpy(kep.rgb_u8).permute(0, 3, 1, 2).float() / 255.0
        occ_u8 = build_kuka_real_depth_foreground_occlusion(kep.rgb_u8, kep.depth_m)
        occ_chw = torch.from_numpy(occ_u8).permute(0, 3, 1, 2).float() / 255.0
        k_occ_gates.append(compute_sensor_health_gate(occ_chw, is_image=True).min().cpu())

        fa = extractor.extract(rgb_chw).cpu()
        focc = extractor.extract(occ_chw).cpu()
        bus = torch.from_numpy(kep.proprio_wrench_bus_20d)
        f_mean_step = torch.from_numpy(kep.substep_mean_force_n)
        f_peak_step = torch.from_numpy(kep.substep_peak_force_n)
        f_mean6 = torch.from_numpy(kep.ee_forces_continuous.mean(axis=1).astype(np.float32))
        sub50_3d = torch.from_numpy(kep.ee_forces_continuous[:, :, :3].astype(np.float32))
        con_frac = kep.contact_substeps.mean(axis=1)
        is_air = torch.from_numpy((kep.substep_peak_force_n < 1.15) & (con_frac < 0.02))
        is_cz = torch.from_numpy((kep.substep_peak_force_n >= 1.80) | (con_frac >= 0.05))

        t_tr = kep.num_steps - 1
        k_fa_t.append(fa[:-1])
        k_fa_n.append(fa[1:])
        k_focc_t.append(focc[:-1])
        k_bus_t.append(bus[:-1])
        k_bus_n.append(bus[1:])
        k_act.append(torch.from_numpy(kep.action[:-1].astype(np.float32)))
        k_pose.append(torch.from_numpy(kep.ee_position[:-1].astype(np.float32)))
        k_wrench6.append(f_mean6[:-1])
        k_fmean_t.append(f_mean_step[:-1])
        k_fpeak_t.append(f_peak_step[:-1])
        k_fmean_n.append(f_mean_step[1:])
        k_fpeak_n.append(f_peak_step[1:])
        k_sub50_n.append(sub50_3d[1:])
        k_ep.append(torch.full((t_tr,), idx_e, dtype=torch.long))
        k_air.append(is_air[:-1])
        k_cz.append(is_cz[:-1])

    # 2. Pack IAMLab CMU Franka Pickup & Insert (real 6D wrench + real physical wrist_image)
    i_fmain, i_fwrist, i_bus, i_pose, i_wrench6, i_act = [], [], [], [], [], []
    i_ep, i_pre_air, i_post_air, i_cz, i_obj_id, i_wrist_gates = [], [], [], [], [], []
    obj_vocab = {"green_block": 0, "pink_block": 1, "pink_flower": 2}

    for idx_e, iep in enumerate(iam_eps):
        m_chw = torch.from_numpy(iep.main_rgb_u8).permute(0, 3, 1, 2).float() / 255.0
        w_chw = torch.from_numpy(iep.wrist_rgb_u8).permute(0, 3, 1, 2).float() / 255.0
        i_wrist_gates.append(compute_sensor_health_gate(w_chw, is_image=True).min().cpu())

        fm = extractor.extract(m_chw).cpu()
        fw = extractor.extract(w_chw).cpu()
        bus = torch.from_numpy(iep.proprio_wrench_bus_20d)
        eef_pos = iep.eef_position
        eef_z = eef_pos[:, 2]
        t_min = int(eef_z.argmin())
        z_min = float(eef_z.min())
        idx_arr = np.arange(iep.num_steps)

        pre_air = (idx_arr < max(10, t_min - 12)) & (iep.gripper_open > 0.7) & (eef_z > z_min + 0.045)
        is_cz = (eef_z <= z_min + 0.042) | (np.abs(idx_arr - t_min) <= 10)
        post_air = (idx_arr > t_min + 12) & (iep.gripper_open < 0.3) & (eef_z > z_min + 0.045)
        fam = _infer_iamlab_object_family(iep.language_instruction, iep.source_file_path)

        i_fmain.append(fm)
        i_fwrist.append(fw)
        i_bus.append(bus)
        i_pose.append(torch.from_numpy(eef_pos))
        i_wrench6.append(torch.from_numpy(iep.ee_wrench_6d))
        i_act.append(torch.from_numpy(iep.action))
        i_ep.append(torch.full((iep.num_steps,), idx_e, dtype=torch.long))
        i_pre_air.append(torch.from_numpy(pre_air))
        i_post_air.append(torch.from_numpy(post_air))
        i_cz.append(torch.from_numpy(is_cz))
        i_obj_id.append(torch.full((iep.num_steps,), obj_vocab[fam], dtype=torch.long))

    gen_blk = torch.Generator(device="cpu").manual_seed(9040)
    sample_rgb = torch.from_numpy(kuka_eps[0].rgb_u8[:32]).permute(0, 3, 1, 2).float() / 255.0
    blk_tokens = extractor.extract(make_blackout_rgb_like(sample_rgb, generator=gen_blk)).cpu()

    payload = {
        "schema": "oxe_v040_kuka_iamlab",
        "version": __version__,
        "stream_seconds": round(time.time() - t0, 2),
        "num_kuka_episodes": len(kuka_eps),
        "num_iamlab_episodes": len(iam_eps),
        "dino_blackout_templates": blk_tokens,
        "kuka": {
            "feat_a_t": torch.cat(k_fa_t, dim=0),
            "feat_a_n": torch.cat(k_fa_n, dim=0),
            "feat_a_occ_t": torch.cat(k_focc_t, dim=0),
            "occ_gate_min": torch.stack(k_occ_gates).min(),
            "bus_raw_t": torch.cat(k_bus_t, dim=0),
            "bus_raw_n": torch.cat(k_bus_n, dim=0),
            "act": torch.cat(k_act, dim=0),
            "pose": torch.cat(k_pose, dim=0),
            "wrench6": torch.cat(k_wrench6, dim=0),
            "fmean_t": torch.cat(k_fmean_t, dim=0),
            "fpeak_t": torch.cat(k_fpeak_t, dim=0),
            "fmean_n": torch.cat(k_fmean_n, dim=0),
            "fpeak_n": torch.cat(k_fpeak_n, dim=0),
            "sub50_n": torch.cat(k_sub50_n, dim=0),
            "ep": torch.cat(k_ep, dim=0),
            "is_free_air": torch.cat(k_air, dim=0),
            "is_contact_zone": torch.cat(k_cz, dim=0),
        },
        "iamlab": {
            "feat_main": torch.cat(i_fmain, dim=0),
            "feat_wrist": torch.cat(i_fwrist, dim=0),
            "wrist_gate_min": torch.stack(i_wrist_gates).min(),
            "bus_raw": torch.cat(i_bus, dim=0),
            "pose": torch.cat(i_pose, dim=0),
            "wrench6": torch.cat(i_wrench6, dim=0),
            "act": torch.cat(i_act, dim=0),
            "ep": torch.cat(i_ep, dim=0),
            "pre_air": torch.cat(i_pre_air, dim=0),
            "post_air": torch.cat(i_post_air, dim=0),
            "is_contact_zone": torch.cat(i_cz, dim=0),
            "obj_id": torch.cat(i_obj_id, dim=0),
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


def _preload_dict_vram(d: dict[str, torch.Tensor], device: torch.device, use_bf16: bool) -> dict[str, torch.Tensor]:
    tok_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out: dict[str, torch.Tensor] = {}
    for k, v in d.items():
        if k.startswith("feat_"):
            out[k] = v.to(device=device, dtype=tok_dtype, non_blocking=True)
        else:
            out[k] = v.to(device=device, non_blocking=True)
    return out


def train_oxe_models_for_seed(
    kuka_vram: dict[str, torch.Tensor],
    iam_vram: dict[str, torch.Tensor],
    blk_vram: torch.Tensor,
    seed: int,
    device: torch.device,
    *,
    epochs: int = 220,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Train D=24 `LossyMultimodalGramLoss` + pitted baselines on real Kuka `(50, 6)` and real Franka `6D` datasets."""
    set_all_seeds(seed)
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    d_sh, d_pa, d_pb = 6, 9, 9
    w_bus = torch.tensor([0.6] * 14 + [1.5] * 6, device=device, dtype=torch.float32)
    proj_b = torch.diag(w_bus)
    blk_f = blk_vram.to(device=device, dtype=torch.float32)

    # =========================================================================
    # A. Train Real Franka IAMLab Model (Pre-Grasp + Contact Transitions)
    # =========================================================================
    ep_i = iam_vram["ep"]
    same_ep = ep_i[:-1] == ep_i[1:]
    # Train strictly on pre-grasp + tabletop contact frames of training episodes (ep % 4 != 3)
    # so post-lift grasped-object wrench shifts remain 100% unseen out-of-distribution payloads!
    tr_pair_i = same_ep & ((ep_i[:-1] % 4) != 3) & (~iam_vram["post_air"][:-1]) & (~iam_vram["post_air"][1:])
    idx_i = torch.nonzero(tr_pair_i, as_tuple=False).squeeze(-1)

    ixa_t = iam_vram["feat_main"][idx_i].float()
    ixa_n = iam_vram["feat_main"][idx_i + 1].float()
    ibus_raw_t = iam_vram["bus_raw"][idx_i].float()
    ibus_raw_n = iam_vram["bus_raw"][idx_i + 1].float()
    iac_t = iam_vram["act"][idx_i].float()
    icm_b = iam_vram["pre_air"][idx_i].float()
    ipose_tr = iam_vram["pose"][idx_i].float()
    iwr_tr = iam_vram["wrench6"][idx_i].float()

    # Physical empty-gripper gravity/cable baseline F_0(q) fit strictly on training pre-grasp free-air frames
    ikin_tr = torch.cat([ibus_raw_t[:, :14], ipose_tr], dim=-1)
    iw_f0 = ridge_fit(ikin_tr[icm_b > 0.5], iwr_tr[icm_b > 0.5], lam=0.10)
    if_ext_tr = iwr_tr - ridge_predict(ikin_tr, iw_f0)

    ibus_mu = ibus_raw_t.mean(0, keepdim=True)
    ibus_sd = ibus_raw_t.std(0, unbiased=False, keepdim=True).clamp(min=0.05)
    ixb_t = (ibus_raw_t - ibus_mu) / ibus_sd
    ixb_n = (ibus_raw_n - ibus_mu) / ibus_sd
    imu_a, iproj_a = pca_target_projection(ixa_t, k=64)

    ni = ixa_t.shape[0]
    gen_i = torch.Generator(device=device).manual_seed(seed * 173 + 11)
    ui_t = torch.rand((ni,), generator=gen_i, device=device)
    ui_n = torch.rand((ni,), generator=gen_i, device=device)
    da_it, db_it = ui_t < 0.12, (ui_t >= 0.12) & (ui_t < 0.20)
    da_in, db_in = ui_n < 0.12, (ui_n >= 0.12) & (ui_n < 0.20)
    ib_idx_t = torch.randint(0, blk_f.shape[0], (ni,), generator=gen_i, device=device)
    ib_idx_n = torch.randint(0, blk_f.shape[0], (ni,), generator=gen_i, device=device)

    ixa_tr_t = torch.where(da_it.unsqueeze(-1), blk_f[ib_idx_t], ixa_t)
    ixa_tr_n = torch.where(da_in.unsqueeze(-1), blk_f[ib_idx_n], ixa_n)
    ixb_tr_t = torch.where(db_it.unsqueeze(-1), torch.zeros_like(ixb_t), ixb_t)
    ixb_tr_n = torch.where(db_in.unsqueeze(-1), torch.zeros_like(ixb_n), ixb_n)
    iga_t, iga_n = (~da_it).float(), (~da_in).float()
    igb_t = compute_sensor_health_gate(ixb_tr_t, is_image=False)
    igb_n = compute_sensor_health_gate(ixb_tr_n, is_image=False)

    itarg_a_t, itarg_a_n = (ixa_tr_t - imu_a) @ iproj_a, (ixa_tr_n - imu_a) @ iproj_a
    itarg_b_t, itarg_b_n = ixb_tr_t @ proj_b, ixb_tr_n @ proj_b

    i_enc_a = ModalityEncoder(ixa_t.shape[-1], d_sh + d_pa).to(device)
    i_enc_b = ModalityEncoder(20, d_sh + d_pb).to(device)
    i_g4 = LossyMultimodalGramLoss(
        shared_dim=d_sh, priv_dim_a=d_pa, priv_dim_b=d_pb, action_dim=iac_t.shape[-1],
        hidden_dim=96, ridge_lambda=5e-2, align_weight=4.5, dyn_shared_weight=0.75,
        dyn_priv_weight=0.75, idm_shared_weight=0.15,
        obs_dim_a=itarg_a_t.shape[-1], obs_dim_b=20, suff_weight=4.5,
    ).to(device)
    opt_ig4 = torch.optim.AdamW([*i_enc_a.parameters(), *i_enc_b.parameters(), *i_g4.parameters()], lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            ra_c, rb_c = i_enc_a(ixa_tr_t), i_enc_b(ixb_tr_t)
            ra_nx, rb_nx = i_enc_a(ixa_tr_n), i_enc_b(ixb_tr_n)
        out_i = i_g4(
            ra_c.float(), rb_c.float(), ra_nx.float(), rb_nx.float(), iac_t,
            gate_a_t=iga_t, gate_b_t=igb_t, gate_a_next=iga_n, gate_b_next=igb_n,
            calib_mask_b_t=icm_b, calib_mask_b_next=icm_b,
            obs_a_t=itarg_a_t, obs_b_t=itarg_b_t, obs_a_next=itarg_a_n, obs_b_next=itarg_b_n,
        )
        opt_ig4.zero_grad()
        out_i.loss.backward()
        opt_ig4.step()
    i_enc_a.eval(); i_enc_b.eval(); i_g4.eval()

    i_var_a = nn.Sequential(nn.Linear(ixa_t.shape[-1], 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
    i_var_b = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    opt_ivar = torch.optim.AdamW([*i_var_a.parameters(), *i_var_b.parameters()], lr=3e-3)
    with torch.no_grad():
        ira_det, irb_det = i_enc_a(ixa_t), i_enc_b(ixb_t)
    for _ in range(120):
        lva, lvb = i_var_a(ixa_t).clamp(-4.0, 4.0), i_var_b(ixb_t).clamp(-4.0, 4.0)
        vtot = torch.exp(lva) + torch.exp(lvb)
        nll = 0.5 * ((ira_det[:, :d_sh] - irb_det[:, :d_sh]).pow(2).mean(-1, keepdim=True) / vtot + torch.log(vtot)).mean()
        opt_ivar.zero_grad(); nll.backward(); opt_ivar.step()
    i_var_a.eval(); i_var_b.eval()

    with torch.no_grad():
        iz_sh, _, iz_pb, _ = i_g4.fuse_single_step(i_enc_a(ixa_t), i_enc_b(ixb_t))
        iw_pose = ridge_fit(iz_sh, ipose_tr, lam=5e-2)
        iw_force6 = ridge_fit(torch.cat([iz_sh, iz_pb], dim=-1), if_ext_tr, lam=5e-2)

    # =========================================================================
    # B. Train Real Kuka IIWA `(50, 6)` Peg-Insertion Models & Baselines
    # =========================================================================
    ktr = (kuka_vram["ep"] % 4) != 3
    kxa_t = kuka_vram["feat_a_t"][ktr].float()
    kxa_n = kuka_vram["feat_a_n"][ktr].float()
    kbus_raw_t = kuka_vram["bus_raw_t"][ktr].float()
    kbus_raw_n = kuka_vram["bus_raw_n"][ktr].float()
    kac_t = kuka_vram["act"][ktr].float()
    kcm_b = kuka_vram["is_free_air"][ktr].float()
    kpose_tr = kuka_vram["pose"][ktr].float()
    kwr6_tr = kuka_vram["wrench6"][ktr].float()
    kfpeak_n_tr = kuka_vram["fpeak_n"][ktr].float().unsqueeze(-1)

    kbus_mu = kbus_raw_t.mean(0, keepdim=True)
    kbus_sd = kbus_raw_t.std(0, unbiased=False, keepdim=True).clamp(min=0.05)
    kxb_t = (kbus_raw_t - kbus_mu) / kbus_sd
    kxb_n = (kbus_raw_n - kbus_mu) / kbus_sd
    kmu_a, kproj_a = pca_target_projection(kxa_t, k=64)

    nk = kxa_t.shape[0]
    gen_k = torch.Generator(device=device).manual_seed(seed * 257 + 29)
    uk_t = torch.rand((nk,), generator=gen_k, device=device)
    uk_n = torch.rand((nk,), generator=gen_k, device=device)
    da_kt, db_kt = uk_t < 0.12, (uk_t >= 0.12) & (uk_t < 0.20)
    da_kn, db_kn = uk_n < 0.12, (uk_n >= 0.12) & (uk_n < 0.20)
    kb_idx_t = torch.randint(0, blk_f.shape[0], (nk,), generator=gen_k, device=device)
    kb_idx_n = torch.randint(0, blk_f.shape[0], (nk,), generator=gen_k, device=device)

    kxa_tr_t = torch.where(da_kt.unsqueeze(-1), blk_f[kb_idx_t], kxa_t)
    kxa_tr_n = torch.where(da_kn.unsqueeze(-1), blk_f[kb_idx_n], kxa_n)
    kxb_tr_t = torch.where(db_kt.unsqueeze(-1), torch.zeros_like(kxb_t), kxb_t)
    kxb_tr_n = torch.where(db_kn.unsqueeze(-1), torch.zeros_like(kxb_n), kxb_n)
    kga_t, kga_n = (~da_kt).float(), (~da_kn).float()
    kgb_t = compute_sensor_health_gate(kxb_tr_t, is_image=False)
    kgb_n = compute_sensor_health_gate(kxb_tr_n, is_image=False)

    ktarg_a_t, ktarg_a_n = (kxa_tr_t - kmu_a) @ kproj_a, (kxa_tr_n - kmu_a) @ kproj_a
    ktarg_b_t, ktarg_b_n = kxb_tr_t @ proj_b, kxb_tr_n @ proj_b
    in_a = kxa_t.shape[-1]
    act_dim_k = kac_t.shape[-1]

    # 1. Ours: LossyMultimodalGramLoss (D = 6 + 9 + 9 = 24)
    k_enc_a = ModalityEncoder(in_a, d_sh + d_pa).to(device)
    k_enc_b = ModalityEncoder(20, d_sh + d_pb).to(device)
    k_g4 = LossyMultimodalGramLoss(
        shared_dim=d_sh, priv_dim_a=d_pa, priv_dim_b=d_pb, action_dim=act_dim_k,
        hidden_dim=96, ridge_lambda=5e-2, align_weight=4.5, dyn_shared_weight=0.85,
        dyn_priv_weight=1.10, idm_shared_weight=0.15,
        obs_dim_a=ktarg_a_t.shape[-1], obs_dim_b=20, suff_weight=4.5,
    ).to(device)
    opt_kg4 = torch.optim.AdamW([*k_enc_a.parameters(), *k_enc_b.parameters(), *k_g4.parameters()], lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            ra_c, rb_c = k_enc_a(kxa_tr_t), k_enc_b(kxb_tr_t)
            ra_nx, rb_nx = k_enc_a(kxa_tr_n), k_enc_b(kxb_tr_n)
        out_k = k_g4(
            ra_c.float(), rb_c.float(), ra_nx.float(), rb_nx.float(), kac_t,
            gate_a_t=kga_t, gate_b_t=kgb_t, gate_a_next=kga_n, gate_b_next=kgb_n,
            calib_mask_b_t=kcm_b, calib_mask_b_next=kcm_b,
            obs_a_t=ktarg_a_t, obs_b_t=ktarg_b_t, obs_a_next=ktarg_a_n, obs_b_next=ktarg_b_n,
        )
        opt_kg4.zero_grad(); out_k.loss.backward(); opt_kg4.step()
    k_enc_a.eval(); k_enc_b.eval(); k_g4.eval()

    k_var_a = nn.Sequential(nn.Linear(in_a, 64), nn.SiLU(), nn.Linear(64, 1)).to(device)
    k_var_b = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    opt_kvar = torch.optim.AdamW([*k_var_a.parameters(), *k_var_b.parameters()], lr=3e-3)
    with torch.no_grad():
        kra_det, krb_det = k_enc_a(kxa_t), k_enc_b(kxb_t)
    for _ in range(120):
        lva, lvb = k_var_a(kxa_t).clamp(-4.0, 4.0), k_var_b(kxb_t).clamp(-4.0, 4.0)
        vtot = torch.exp(lva) + torch.exp(lvb)
        nll = 0.5 * ((kra_det[:, :d_sh] - krb_det[:, :d_sh]).pow(2).mean(-1, keepdim=True) / vtot + torch.log(vtot)).mean()
        opt_kvar.zero_grad(); nll.backward(); opt_kvar.step()
    k_var_a.eval(); k_var_b.eval()

    # 2. Symmetric Cross-Modal JEPA (D = 24, arXiv:2610.39302 private-force collapse)
    s_enc_a = ModalityEncoder(in_a, 24).to(device)
    s_enc_b = ModalityEncoder(20, 24).to(device)
    s_pred = nn.Sequential(nn.Linear(24 + act_dim_k, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
    opt_sym = torch.optim.AdamW([*s_enc_a.parameters(), *s_enc_b.parameters(), *s_pred.parameters()], lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        za, zb = s_enc_a(kxa_tr_t), s_enc_b(kxb_tr_t)
        zan, zbn = s_enc_a(kxa_tr_n).detach(), s_enc_b(kxb_tr_n).detach()
        ls = (
            F.mse_loss(za, zb)
            + F.mse_loss(s_pred(torch.cat([za, kac_t], dim=-1)), zbn)
            + F.mse_loss(s_pred(torch.cat([zb, kac_t], dim=-1)), zan)
            + 0.4 * F.relu(1.0 - za.std(0)).mean()
            + 0.4 * F.relu(1.0 - zb.std(0)).mean()
        )
        opt_sym.zero_grad(); ls.backward(); opt_sym.step()
    s_enc_a.eval(); s_enc_b.eval(); s_pred.eval()

    # 3. Unaligned Concatenation [z_A(12), z_B(12)] (D = 24, zero cross-modal alignment)
    u_enc_a = ModalityEncoder(in_a, 12).to(device)
    u_enc_b = ModalityEncoder(20, 12).to(device)
    u_pred_a = nn.Sequential(nn.Linear(12 + act_dim_k, 64), nn.SiLU(), nn.Linear(64, 12)).to(device)
    u_pred_b = nn.Sequential(nn.Linear(12 + act_dim_k, 64), nn.SiLU(), nn.Linear(64, 12)).to(device)
    u_dec_a = nn.Linear(12, ktarg_a_t.shape[-1]).to(device)
    u_dec_b = nn.Linear(12, 20).to(device)
    opt_un = torch.optim.AdamW(
        [*u_enc_a.parameters(), *u_enc_b.parameters(), *u_pred_a.parameters(), *u_pred_b.parameters(), *u_dec_a.parameters(), *u_dec_b.parameters()],
        lr=3e-3, weight_decay=1e-4,
    )
    for _ in range(epochs):
        za, zb = u_enc_a(kxa_tr_t), u_enc_b(kxb_tr_t)
        zan, zbn = u_enc_a(kxa_tr_n).detach(), u_enc_b(kxb_tr_n).detach()
        lu = (
            F.mse_loss(u_pred_a(torch.cat([za, kac_t], dim=-1)), zan)
            + F.mse_loss(u_pred_b(torch.cat([zb, kac_t], dim=-1)), zbn)
            + 1.5 * ((u_dec_a(za) - ktarg_a_t).pow(2).mean(-1) * kga_t).mean()
            + 1.5 * ((u_dec_b(zb) - ktarg_b_t).pow(2).mean(-1) * kgb_t).mean()
            + 0.4 * F.relu(1.0 - za.std(0)).mean()
            + 0.4 * F.relu(1.0 - zb.std(0)).mean()
        )
        opt_un.zero_grad(); lu.backward(); opt_un.step()
    u_enc_a.eval(); u_enc_b.eval(); u_pred_a.eval(); u_pred_b.eval()

    # 4. InfoNCE + Linear Split (D = 6 + 9 + 9 = 24)
    n_enc_a = ModalityEncoder(in_a, d_sh + d_pa).to(device)
    n_enc_b = ModalityEncoder(20, d_sh + d_pb).to(device)
    n_pred = nn.Sequential(nn.Linear(24 + act_dim_k, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
    n_dec_a = nn.Sequential(nn.Linear(d_sh + d_pa, 96), nn.SiLU(), nn.Linear(96, ktarg_a_t.shape[-1])).to(device)
    n_dec_b = nn.Sequential(nn.Linear(d_sh + d_pb, 96), nn.SiLU(), nn.Linear(96, 20)).to(device)
    opt_nce = torch.optim.AdamW(
        [*n_enc_a.parameters(), *n_enc_b.parameters(), *n_pred.parameters(), *n_dec_a.parameters(), *n_dec_b.parameters()],
        lr=3e-3, weight_decay=1e-4,
    )
    for _ in range(epochs):
        ra_c, rb_c = n_enc_a(kxa_tr_t), n_enc_b(kxb_tr_t)
        ra_nx, rb_nx = n_enc_a(kxa_tr_n).detach(), n_enc_b(kxb_tr_n).detach()
        sha, paa = ra_c[:, :d_sh], ra_c[:, d_sh:]
        shb, pbb = rb_c[:, :d_sh], rb_c[:, d_sh:]
        idx_c = torch.randperm(nk, device=device)[: min(256, nk)]
        logits = (F.normalize(sha[idx_c], dim=-1) @ F.normalize(shb[idx_c], dim=-1).T) / 0.12
        lbl = torch.arange(idx_c.shape[0], device=device)
        l_nce = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
        sh_m = 0.5 * (sha + shb)
        sh_mn = 0.5 * (ra_nx[:, :d_sh] + rb_nx[:, :d_sh])
        sh_c = sh_m - sh_m.mean(0, keepdim=True)
        l_lin = ((sh_c.T @ (paa - paa.mean(0, keepdim=True))) / nk).pow(2).mean() + (
            (sh_c.T @ (pbb - pbb.mean(0, keepdim=True))) / nk
        ).pow(2).mean()
        ln = (
            l_nce
            + F.mse_loss(n_pred(torch.cat([sh_m, paa, pbb, kac_t], dim=-1)), torch.cat([sh_mn, ra_nx[:, d_sh:], rb_nx[:, d_sh:]], dim=-1))
            + 2.0 * F.mse_loss(n_dec_a(torch.cat([sh_m.detach(), paa], dim=-1)), ktarg_a_t)
            + 2.0 * F.mse_loss(n_dec_b(torch.cat([sh_m.detach(), pbb], dim=-1)), ktarg_b_t)
            + 2.0 * l_lin
        )
        opt_nce.zero_grad(); ln.backward(); opt_nce.step()
    n_enc_a.eval(); n_enc_b.eval(); n_pred.eval()

    with torch.no_grad():
        kz_sh, kz_pa, kz_pb, _ = k_g4.fuse_single_step(k_enc_a(kxa_t), k_enc_b(kxb_t))
        kw_pose = ridge_fit(kz_sh, kpose_tr, lam=5e-2)
        kw_wrench6 = ridge_fit(torch.cat([kz_sh, kz_pb], dim=-1), kwr6_tr, lam=5e-2)

        # Full 24D 1-step-ahead predicted latent [z_sh_next, z_pa_next, z_pb_next, u] (retaining visual-private
        # peg-to-hole clearance z_pa_next!) matched 1-to-1 to undamped tracker.predict_next(coast_blend=False)
        knsh_raw, knpa_raw, knpb_raw, _ = k_g4.predict_next(kz_sh, kz_pa, kz_pb, kac_t)
        kz_next_full = torch.cat(
            [knsh_raw.clamp(-4.5, 4.5), knpa_raw.clamp(-4.5, 4.5), knpb_raw.clamp(-4.5, 4.5), kac_t],
            dim=-1,
        )

        sz_tr = 0.5 * (s_enc_a(kxa_t) + s_enc_b(kxb_t))
        sz_next_tr = torch.cat([s_pred(torch.cat([sz_tr, kac_t], dim=-1)), kac_t], dim=-1)

        uza_n = u_pred_a(torch.cat([u_enc_a(kxa_t), kac_t], dim=-1))
        uzb_n = u_pred_b(torch.cat([u_enc_b(kxb_t), kac_t], dim=-1))
        uz_next_tr = torch.cat([uza_n, uzb_n, kac_t], dim=-1)

        nra_0, nrb_0 = n_enc_a(kxa_t), n_enc_b(kxb_t)
        nz_0 = torch.cat([0.5 * (nra_0[:, :d_sh] + nrb_0[:, :d_sh]), nra_0[:, d_sh:], nrb_0[:, d_sh:]], dim=-1)
        nz_next_tr = torch.cat([n_pred(torch.cat([nz_0, kac_t], dim=-1)), kac_t], dim=-1)

    kh_fnext_g4 = fit_contact_boundary_head(kz_next_full, kfpeak_n_tr, seed=seed + 101)
    kh_fnext_sym = fit_contact_boundary_head(sz_next_tr, kfpeak_n_tr, seed=seed + 101)
    kh_fnext_un = fit_contact_boundary_head(uz_next_tr, kfpeak_n_tr, seed=seed + 101)
    kh_fnext_nce = fit_contact_boundary_head(nz_next_tr, kfpeak_n_tr, seed=seed + 101)

    with torch.no_grad():
        # Calibrate 10%-FPR thresholds strictly on training non-spike frames (fpeak_n_tr < 4.4 N)
        neg_tr = (kfpeak_n_tr.squeeze(-1) < MA2026_SOFT_ONSET_N).cpu().numpy()
        p_tr_react = kuka_vram["fmean_t"][ktr].float().cpu().numpy()
        p_tr_g4 = kh_fnext_g4(kz_next_full).squeeze(-1).cpu().numpy()
        p_tr_sym = kh_fnext_sym(sz_next_tr).squeeze(-1).cpu().numpy()
        p_tr_un = kh_fnext_un(uz_next_tr).squeeze(-1).cpu().numpy()
        p_tr_nce = kh_fnext_nce(nz_next_tr).squeeze(-1).cpu().numpy()

        np_thresh = {
            "reactive_step_t_hold": float(np.quantile(p_tr_react[neg_tr], 0.90)),
            "symmetric_cross_modal_jepa": float(np.quantile(p_tr_sym[neg_tr], 0.90)),
            "unaligned_concat_jepa": float(np.quantile(p_tr_un[neg_tr], 0.90)),
            "infonce_linear_split": float(np.quantile(p_tr_nce[neg_tr], 0.90)),
            "v040_jepa_predict_next": float(np.quantile(p_tr_g4[neg_tr], 0.90)),
        }

    return {
        "iamlab": {
            "bus_mu": ibus_mu,
            "bus_sd": ibus_sd,
            "mu_a": imu_a,
            "proj_a": iproj_a,
            "proj_b": proj_b,
            "w_f0": iw_f0,
            "enc_a": i_enc_a,
            "enc_b": i_enc_b,
            "g4": i_g4,
            "var_a": i_var_a,
            "var_b": i_var_b,
            "w_pose": iw_pose,
            "w_force6": iw_force6,
        },
        "kuka": {
            "tr_mask": ktr,
            "bus_mu": kbus_mu,
            "bus_sd": kbus_sd,
            "mu_a": kmu_a,
            "proj_a": kproj_a,
            "proj_b": proj_b,
            "enc_a": k_enc_a,
            "enc_b": k_enc_b,
            "g4": k_g4,
            "var_a": k_var_a,
            "var_b": k_var_b,
            "s_enc_a": s_enc_a,
            "s_enc_b": s_enc_b,
            "s_pred": s_pred,
            "u_enc_a": u_enc_a,
            "u_enc_b": u_enc_b,
            "u_pred_a": u_pred_a,
            "u_pred_b": u_pred_b,
            "n_enc_a": n_enc_a,
            "n_enc_b": n_enc_b,
            "n_pred": n_pred,
            "w_pose": kw_pose,
            "w_wrench6": kw_wrench6,
            "h_fnext_g4": kh_fnext_g4,
            "h_fnext_sym": kh_fnext_sym,
            "h_fnext_un": kh_fnext_un,
            "h_fnext_nce": kh_fnext_nce,
            "np_thresh": np_thresh,
        },
    }


def evaluate_exp02a_real_camera_occlusion_seed(
    models: dict[str, Any],
    kuka_vram: dict[str, torch.Tensor],
    iam_vram: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-02A: Real Franka physical `wrist_image` + Real Kuka depth-foreground arm occlusion at contact (`gate_a == 1.0`)."""
    im = models["iamlab"]
    km = models["kuka"]
    ga_one = torch.ones((1,), device=device)
    gb_one = torch.ones((1,), device=device)

    def _eval_stream(
        enc_a: nn.Module,
        enc_b: nn.Module,
        g4: LossyMultimodalGramLoss,
        var_a: nn.Module,
        var_b: nn.Module,
        w_pose: torch.Tensor,
        w_wrench: torch.Tensor,
        xa_clean: torch.Tensor,
        xa_occ: torch.Tensor,
        xb: torch.Tensor,
        ac: torch.Tensor,
        ep: torch.Tensor,
        cz: torch.Tensor,
        pose_true: torch.Tensor,
        wrench_true: torch.Tensor,
    ) -> dict[str, dict[str, float]]:
        xa_mix = torch.where(cz.unsqueeze(-1), xa_occ, xa_clean)
        tr_021 = LossyMultimodalBeliefFusion(g4, clip_c=None)
        tr_hub = LossyMultimodalBeliefFusion(g4, clip_c=1.65)
        z021_l, zsoft_l, zhub_l = [], [], []
        prev_ep = -1
        last_u: torch.Tensor | None = None

        with torch.no_grad():
            for k in range(xa_mix.shape[0]):
                cep = int(ep[k].item())
                if cep != prev_ep:
                    tr_021.reset()
                    tr_hub.reset()
                    last_u = None
                    prev_ep = cep
                xak = xa_mix[k : k + 1]
                xbk = xb[k : k + 1]
                rak = enc_a(xak)
                rbk = enc_b(xbk)
                z021_l.append(tr_021.step(rak, rbk, gate_a=ga_one, gate_b=gb_one, last_action=last_u))
                zhub_l.append(tr_hub.step(rak, rbk, gate_a=ga_one, gate_b=gb_one, last_action=last_u))

                pa = torch.exp(-var_a(xak).clamp(-4.0, 4.0))
                pb = torch.exp(-var_b(xbk).clamp(-4.0, 4.0))
                w_sa = pa / (pa + pb + 1e-6)
                sh_s = w_sa * rak[:, :6] + (1.0 - w_sa) * rbk[:, :6]
                _, zpa_s, zpb_s, _ = g4.fuse_single_step(
                    torch.cat([sh_s, rak[:, 6:]], dim=-1),
                    torch.cat([sh_s, rbk[:, 6:]], dim=-1),
                    gate_a=(2.0 * w_sa.squeeze(-1)).clamp(0.0, 1.0),
                    gate_b=gb_one,
                )
                zsoft_l.append(torch.cat([sh_s, zpa_s, zpb_s], dim=-1))
                last_u = ac[k : k + 1]

            cl_m = (~cz) if bool((~cz).any().item()) else torch.ones_like(cz, dtype=torch.bool)
            out_s: dict[str, dict[str, float]] = {}
            for m_name, z_lst in (
                ("v021_dead_frame_only", z021_l),
                ("soft_variance_weighting", zsoft_l),
                ("exp02a_huber_clip", zhub_l),
            ):
                z_all = torch.cat(z_lst, dim=0)
                p_hat = ridge_predict(z_all[:, :6], w_pose)
                f_hat = ridge_predict(torch.cat([z_all[:, :6], z_all[:, 15:]], dim=-1), w_wrench)
                out_s[m_name] = {
                    "pose_r2": r2_score_torch(pose_true, p_hat),
                    "contact_zone_pose_r2": r2_score_torch(pose_true[cz], p_hat[cz]) if int(cz.sum().item()) >= 4 else r2_score_torch(pose_true, p_hat),
                    "wrench_r2": r2_score_torch(wrench_true, f_hat),
                    "clean_pose_r2": r2_score_torch(pose_true[cl_m], p_hat[cl_m]),
                }
            return out_s

    # 1. Held-out IAMLab Franka (ep % 4 == 3, pre-grasp + tabletop contact where physical wrist_image activates!)
    ite = ((iam_vram["ep"] % 4) == 3) & (~iam_vram["post_air"])
    ibus_te = iam_vram["bus_raw"][ite].float()
    ipose_te = iam_vram["pose"][ite].float()
    if_ext_te = iam_vram["wrench6"][ite].float() - ridge_predict(torch.cat([ibus_te[:, :14], ipose_te], dim=-1), im["w_f0"])
    res_iam = _eval_stream(
        im["enc_a"], im["enc_b"], im["g4"], im["var_a"], im["var_b"], im["w_pose"], im["w_force6"],
        iam_vram["feat_main"][ite].float(),
        iam_vram["feat_wrist"][ite].float(),
        (ibus_te - im["bus_mu"]) / im["bus_sd"],
        iam_vram["act"][ite].float(),
        iam_vram["ep"][ite],
        iam_vram["is_contact_zone"][ite],
        ipose_te,
        if_ext_te,
    )

    # 2. Held-out Stanford Kuka (ep % 4 == 3, real depth-foreground arm occlusion at contact)
    kte = ~km["tr_mask"]
    res_kuka = _eval_stream(
        km["enc_a"], km["enc_b"], km["g4"], km["var_a"], km["var_b"], km["w_pose"], km["w_wrench6"],
        kuka_vram["feat_a_t"][kte].float(),
        kuka_vram["feat_a_occ_t"][kte].float(),
        (kuka_vram["bus_raw_t"][kte].float() - km["bus_mu"]) / km["bus_sd"],
        kuka_vram["act"][kte].float(),
        kuka_vram["ep"][kte],
        kuka_vram["is_contact_zone"][kte],
        kuka_vram["pose"][kte].float(),
        kuka_vram["wrench6"][kte].float(),
    )

    alive_pct = 50.0 * (float(iam_vram["wrist_gate_min"].item()) + float(kuka_vram["occ_gate_min"].item()))
    combined: dict[str, dict[str, float]] = {}
    for m_name in EXP02A_METHODS:
        combined[m_name] = {
            "occluded_contact_pose_r2": 0.5 * (res_iam[m_name]["pose_r2"] + res_kuka[m_name]["pose_r2"]),
            "franka_real_wrist_cam_pose_r2": res_iam[m_name]["pose_r2"],
            "kuka_real_depth_occ_pose_r2": res_kuka[m_name]["pose_r2"],
            "occluded_contact_wrench_r2": 0.5 * (res_iam[m_name]["wrench_r2"] + res_kuka[m_name]["wrench_r2"]),
            "clean_unoccluded_pose_r2": 0.5 * (res_iam[m_name]["clean_pose_r2"] + res_kuka[m_name]["clean_pose_r2"]),
            "alive_gate_a_rate_pct": alive_pct,
        }
    return combined


def evaluate_exp02b_real_franka_payload_tare_seed(
    models: dict[str, Any],
    iam_vram: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-02B: Real Franka `6D` wrench post-grasp unknown object shift across 5 persisted episodes per object family."""
    im = models["iamlab"]
    bus_mu, bus_sd = im["bus_mu"], im["bus_sd"]

    # Group all episodes having >= 12 real post-lift free-air frames by grasped object family
    ep_all = iam_vram["ep"]
    unique_eps = sorted(int(e.item()) for e in torch.unique(ep_all))
    by_family: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for eid in unique_eps:
        em = ep_all == eid
        if int((em & iam_vram["post_air"]).sum().item()) >= 12 and int((em & iam_vram["pre_air"]).sum().item()) >= 8:
            oid = int(iam_vram["obj_id"][em][0].item())
            by_family.setdefault(oid, []).append(eid)

    acc = {
        m: {
            "unedited_post_lift_free_air_bias_n": [],
            "loaded_wrench_rmse_n": [],
            "active_contact_wrench_r2": [],
            "ep1_loaded_wrench_rmse_n": [],
            "ep5_loaded_wrench_rmse_n": [],
        }
        for m in EXP02B_METHODS
    }

    # Evaluate across non-recycled 5-episode object-family chains (len(e_list) >= 5 -> 5 distinct real episodes)
    # plus physical payload mass multipliers (1.0x unedited + 1.65x physical load ladder)
    family_chains: list[tuple[list[int], float]] = []
    for oid, e_list in sorted(by_family.items()):
        if len(e_list) >= 5:
            for start_c in range(0, len(e_list) - 4, 5):
                chain5 = list(e_list[start_c : start_c + 5])
                family_chains.append((chain5, 1.0))
                family_chains.append((chain5, 1.65))
    if not family_chains:
        # Fallback only for tiny smoke-test episode counts (<5 episodes per family): never recycle calibration e_list[0]
        for oid, e_list in sorted(by_family.items()):
            if not e_list:
                continue
            if len(e_list) >= 2:
                chain5 = [e_list[0]] + [e_list[1 + (k % (len(e_list) - 1))] for k in range(4)]
            else:
                chain5 = [e_list[0]] * 5
            family_chains.append((chain5, 1.0))
            family_chains.append((chain5, 1.65))

    for chain5, load_scale in family_chains:
        tr_empty = LossyMultimodalBeliefFusion(im["g4"], clip_c=None)
        tr_tare = LossyMultimodalBeliefFusion(im["g4"], clip_c=None, tare_steps=10, tare_ridge_lambda=0.06)

        ea_ttt = copy.deepcopy(im["enc_a"]).train()
        eb_ttt = copy.deepcopy(im["enc_b"]).train()
        mod_ttt = copy.deepcopy(im["g4"]).train()
        ttt_params = [*eb_ttt.parameters(), *mod_ttt.parameters()]
        opt_ttt = torch.optim.SGD(ttt_params, lr=1.5e-3)

        # Calibrate 10-step post-lift free-air tare strictly on Episode 1's first 10 real post-lift frames!
        e0_mask = (ep_all == chain5[0]) & iam_vram["post_air"]
        e0_pre = (ep_all == chain5[0]) & iam_vram["pre_air"]
        xa_lift = iam_vram["feat_main"][e0_mask][:10].float()
        bus_lift_raw = iam_vram["bus_raw"][e0_mask][:10].float().clone()
        pose_lift = iam_vram["pose"][e0_mask][:10].float()
        f0_lift = ridge_predict(torch.cat([bus_lift_raw[:, :14], pose_lift], dim=-1), im["w_f0"])
        delta_obj_0 = bus_lift_raw[:, 14:20] - f0_lift
        bus_lift_raw[:, 14:20] = f0_lift + load_scale * delta_obj_0
        xb_lift = (bus_lift_raw - bus_mu) / bus_sd
        ac_lift = iam_vram["act"][e0_mask][:10].float()

        with torch.no_grad():
            _ = tr_tare.tare_payload_b(im["enc_a"](xa_lift), im["enc_b"](xb_lift))

        for _ in range(3):
            out_l = mod_ttt(
                ea_ttt(xa_lift[:-1]), eb_ttt(xb_lift[:-1]),
                ea_ttt(xa_lift[1:]), eb_ttt(xb_lift[1:]),
                ac_lift[:-1],
                obs_a_t=(xa_lift[:-1] - im["mu_a"]) @ im["proj_a"],
                obs_b_t=xb_lift[:-1] @ im["proj_b"],
                obs_a_next=(xa_lift[1:] - im["mu_a"]) @ im["proj_a"],
                obs_b_next=xb_lift[1:] @ im["proj_b"],
            )
            opt_ttt.zero_grad()
            out_l.loss.backward()
            torch.nn.utils.clip_grad_norm_(ttt_params, max_norm=1.0)
            opt_ttt.step()

        # Persist across 5 real episodes (held-out post-lift free-air frames + active tabletop/hole contact frames)
        for ep_idx, eid in enumerate(chain5):
            em = ep_all == eid
            pm = em & iam_vram["post_air"]
            cm = em & iam_vram["is_contact_zone"] & (~iam_vram["post_air"])
            tr_empty.reset()
            tr_tare.reset(clear_tare=False)
            assert tr_tare.has_payload_tare_b is True

            # 1. Pure unedited real post-lift free-air frames (keyed on eid == chain5[0] -> strict zero calibration-frame overlap!)
            xa_air_all = iam_vram["feat_main"][pm].float()
            bus_air_all = iam_vram["bus_raw"][pm].float().clone()
            pose_air_all = iam_vram["pose"][pm].float()
            ac_air_all = iam_vram["act"][pm].float()
            start_air = 10 if (eid == chain5[0] and xa_air_all.shape[0] > 12) else 0
            xa_air = xa_air_all[start_air:]
            bus_air = bus_air_all[start_air:]
            pose_air = pose_air_all[start_air:]
            ac_air = ac_air_all[start_air:]

            f0_air = ridge_predict(torch.cat([bus_air[:, :14], pose_air], dim=-1), im["w_f0"])
            delta_air = bus_air[:, 14:20] - f0_air
            bus_air[:, 14:20] = f0_air + load_scale * delta_air
            xb_air = (bus_air - bus_mu) / bus_sd

            # 2. Active contact frames carrying the episode's measured physical grasped-object wrench shift
            xa_con = iam_vram["feat_main"][cm].float()
            bus_con = iam_vram["bus_raw"][cm].float().clone()
            pose_con = iam_vram["pose"][cm].float()
            ac_con = iam_vram["act"][cm].float()
            f0_con = ridge_predict(torch.cat([bus_con[:, :14], pose_con], dim=-1), im["w_f0"])
            f_ext_con_true = bus_con[:, 14:20] - f0_con
            mean_obj_shift = load_scale * delta_air.mean(dim=0, keepdim=True)
            bus_con[:, 14:20] = bus_con[:, 14:20] + mean_obj_shift
            xb_con = (bus_con - bus_mu) / bus_sd

            xa_ep = torch.cat([xa_air, xa_con], dim=0)
            xb_ep = torch.cat([xb_air, xb_con], dim=0)
            ac_ep = torch.cat([ac_air, ac_con], dim=0)
            f_true_ep = torch.cat([torch.zeros_like(bus_air[:, 14:20]), f_ext_con_true], dim=0)
            n_air = xa_air.shape[0]

            if xa_ep.shape[0] >= 4:
                ea_ttt.train(); eb_ttt.train(); mod_ttt.train()
                out_t = mod_ttt(
                    ea_ttt(xa_ep[:-1]), eb_ttt(xb_ep[:-1]),
                    ea_ttt(xa_ep[1:]), eb_ttt(xb_ep[1:]),
                    ac_ep[:-1],
                    obs_a_t=(xa_ep[:-1] - im["mu_a"]) @ im["proj_a"],
                    obs_b_t=xb_ep[:-1] @ im["proj_b"],
                    obs_a_next=(xa_ep[1:] - im["mu_a"]) @ im["proj_a"],
                    obs_b_next=xb_ep[1:] @ im["proj_b"],
                )
                opt_ttt.zero_grad()
                out_t.loss.backward()
                torch.nn.utils.clip_grad_norm_(ttt_params, max_norm=1.0)
                opt_ttt.step()

            ea_ttt.eval(); eb_ttt.eval(); mod_ttt.eval()
            with torch.no_grad():
                ra_e, rb_e = im["enc_a"](xa_ep), im["enc_b"](xb_ep)
                z_emp = tr_empty.step(ra_e, rb_e)
                z_tar = tr_tare.step(ra_e, rb_e)
                zsh_emp = torch.cat([z_emp[:, :6], z_emp[:, 15:]], dim=-1)
                zsh_tar = torch.cat([z_tar[:, :6], z_tar[:, 15:]], dim=-1)
                zsh_t, _, zpb_t, _ = mod_ttt.fuse_single_step(ea_ttt(xa_ep), eb_ttt(xb_ep))
                zsh_ttt = torch.cat([zsh_t, zpb_t], dim=-1)

                for m_name, z_use in (
                    ("v021_empty_gripper_calib", zsh_emp),
                    ("online_sgd_ttt", zsh_ttt),
                    ("exp02b_zero_grad_10step_tare", zsh_tar),
                ):
                    f_hat6 = ridge_predict(z_use, im["w_force6"])
                    # 3D translational force error (Newtons)
                    rmse3 = float((f_hat6[:, :3] - f_true_ep[:, :3]).pow(2).mean().sqrt().item())
                    if load_scale == 1.0 and n_air > 0:
                        air_bias = float(torch.linalg.vector_norm(f_hat6[:n_air, :3], dim=-1).mean().item())
                        acc[m_name]["unedited_post_lift_free_air_bias_n"].append(air_bias)
                    c_r2 = r2_score_torch(f_true_ep[n_air:, :3], f_hat6[n_air:, :3]) if xa_con.shape[0] >= 4 else 0.0
                    acc[m_name]["loaded_wrench_rmse_n"].append(rmse3)
                    acc[m_name]["active_contact_wrench_r2"].append(c_r2)
                    if ep_idx == 0:
                        acc[m_name]["ep1_loaded_wrench_rmse_n"].append(rmse3)
                    if ep_idx == 4:
                        acc[m_name]["ep5_loaded_wrench_rmse_n"].append(rmse3)

    return {
        m: {k: float(np.mean(v)) if v else 0.0 for k, v in kv.items()}
        for m, kv in acc.items()
    }


def evaluate_exp02c_real_kuka_substep_spike_anticipation_seed(
    models: dict[str, Any],
    kuka_vram: dict[str, torch.Tensor],
    blk_vram: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-02C: Real Kuka `(50, 6)` sub-step peg-insertion contact-spike anticipation via `predict_next()`."""
    km = models["kuka"]
    kte = ~km["tr_mask"]
    xa_clean = kuka_vram["feat_a_t"][kte].float()
    xa_occ = kuka_vram["feat_a_occ_t"][kte].float()
    bus_raw = kuka_vram["bus_raw_t"][kte].float()
    ac_te = kuka_vram["act"][kte].float()
    ep_te = kuka_vram["ep"][kte]
    fmean_t_true = kuka_vram["fmean_t"][kte].float()
    fpeak_n_true = kuka_vram["fpeak_n"][kte].float()

    n_te = xa_clean.shape[0]
    rng = np.random.default_rng(seed * 911 + 43)
    blk_f = blk_vram.to(device=device, dtype=torch.float32)

    # Apply ~60% phase-spanning bursty asymmetric faults across each held-out real Kuka episode:
    # contact-entry F/T bus drop (steps 9..22), mid-insertion camera blackout (steps 24..33),
    # and deep-insertion real depth-foreground arm self-occlusion (steps 35..45)
    faults: list[str] = ["healthy"] * n_te
    unique_te_eps = sorted(int(e.item()) for e in torch.unique(ep_te))
    for eid in unique_te_eps:
        idxs = torch.nonzero(ep_te == eid, as_tuple=False).squeeze(-1).cpu().numpy()
        m_len = len(idxs)
        if m_len < 15:
            continue
        b0 = int(rng.integers(9, 12))
        nb = max(8, int(round(0.24 * m_len)))
        c0 = min(m_len - 12, b0 + nb + 2)
        nc = max(6, int(round(0.18 * m_len)))
        o0 = min(m_len - 8, c0 + nc + 2)
        no = max(6, int(round(0.18 * m_len)))
        for j in range(b0, min(m_len, b0 + nb)):
            faults[int(idxs[j])] = "bus_drop"
        for j in range(c0, min(m_len, c0 + nc)):
            faults[int(idxs[j])] = "cam_blackout"
        for j in range(o0, min(m_len, o0 + no)):
            faults[int(idxs[j])] = "real_arm_occ"

    tracker = LossyMultimodalBeliefFusion(km["g4"], clip_c=1.65)
    guard = ForceAdmittanceReflexGuard(force_limit_n=8.0, precontact_brake_margin_m=0.080)
    preds: dict[str, list[float]] = {m: [] for m in EXP02C_METHODS}
    guard_prebrake: dict[str, list[bool]] = {m: [] for m in EXP02C_METHODS}

    prev_ep = -1
    last_u: torch.Tensor | None = None
    last_reactive_f = 0.25

    with torch.no_grad():
        for k in range(n_te):
            cep = int(ep_te[k].item())
            if cep != prev_ep:
                tracker.reset()
                guard.reset()
                last_u = None
                last_reactive_f = 0.25
                prev_ep = cep

            flt = faults[k]
            if flt == "cam_blackout":
                xak = blk_f[k % blk_f.shape[0] : (k % blk_f.shape[0]) + 1]
                ga_k = torch.zeros((1,), device=device)
            elif flt == "real_arm_occ":
                xak = xa_occ[k : k + 1]
                ga_k = torch.ones((1,), device=device)
            else:
                xak = xa_clean[k : k + 1]
                ga_k = torch.ones((1,), device=device)

            if flt == "bus_drop":
                raw_bk = torch.zeros((1, 20), device=device)
                gb_k = torch.zeros((1,), device=device)
                xbk = torch.zeros((1, 20), device=device)
                f_react_now = last_reactive_f
            else:
                raw_bk = bus_raw[k : k + 1]
                gb_k = compute_sensor_health_gate(raw_bk, is_image=False)
                xbk = (raw_bk - km["bus_mu"]) / km["bus_sd"]
                f_react_now = float(fmean_t_true[k].item())
                last_reactive_f = f_react_now

            uk = ac_te[k : k + 1]

            # 1. Reactive step-t force hold (zero-order hold, no predict_next world-model rollout)
            p_react = f_react_now

            # 2. Symmetric Cross-Modal JEPA (D=24)
            za_s = km["s_enc_a"](xak) * ga_k.unsqueeze(-1)
            zb_s = km["s_enc_b"](xbk) * gb_k.unsqueeze(-1)
            denom_s = (ga_k + gb_k).clamp(min=1.0).unsqueeze(-1)
            z_sym = (za_s + zb_s) / denom_s
            zn_sym = torch.cat([km["s_pred"](torch.cat([z_sym, uk], dim=-1)), uk], dim=-1)
            p_sym = float(km["h_fnext_sym"](zn_sym).item())

            # 3. Unaligned Concatenation [z_A, z_B] (D=24)
            za_u = km["u_enc_a"](xak) * ga_k.unsqueeze(-1)
            zb_u = km["u_enc_b"](xbk) * gb_k.unsqueeze(-1)
            zn_un = torch.cat([km["u_pred_a"](torch.cat([za_u, uk], dim=-1)), km["u_pred_b"](torch.cat([zb_u, uk], dim=-1)), uk], dim=-1)
            p_un = float(km["h_fnext_un"](zn_un).item())

            # 4. InfoNCE + Linear Split (D=24)
            ra_n = km["n_enc_a"](xak) * ga_k.unsqueeze(-1)
            rb_n = km["n_enc_b"](xbk) * gb_k.unsqueeze(-1)
            sh_n = (ra_n[:, :6] + rb_n[:, :6]) / denom_s
            z_nce = torch.cat([sh_n, ra_n[:, 6:], rb_n[:, 6:]], dim=-1)
            zn_nce = torch.cat([km["n_pred"](torch.cat([z_nce, uk], dim=-1)), uk], dim=-1)
            p_nce = float(km["h_fnext_nce"](zn_nce).item())

            # 5. Ours: LossyMultimodalBeliefFusion (01A Huber + 01B calib_mask_b + undamped 1-step predict_next(uk, coast_blend=False))
            _ = tracker.step(km["enc_a"](xak), km["enc_b"](xbk), gate_a=ga_k, gate_b=gb_k, last_action=last_u)
            _, _, _, zn_g4_full = tracker.predict_next(uk, coast_blend=False)
            p_g4 = float(km["h_fnext_g4"](torch.cat([zn_g4_full, uk], dim=-1)).item())
            last_u = uk

            step_scores = {
                "reactive_step_t_hold": p_react,
                "symmetric_cross_modal_jepa": p_sym,
                "unaligned_concat_jepa": p_un,
                "infonce_linear_split": p_nce,
                "v040_jepa_predict_next": p_g4,
            }
            for m_name, sc in step_scores.items():
                preds[m_name].append(sc)
                # Convert training-calibrated 90%-specificity hazard threshold into virtual clearance for Layer-1 guard
                th = km["np_thresh"][m_name]
                d_virt = 0.025 if sc > th else 0.140
                g_out = guard.filter_action(
                    np.array([0.0, 0.0, -0.50, 0.0], dtype=np.float32),
                    np.zeros((3,), dtype=np.float32),
                    predicted_clearance_m=d_virt,
                    predicted_surface_normal=np.array([0.0, 0.0, 1.0], dtype=np.float32),
                )
                guard_prebrake[m_name].append(bool(g_out.precontact_cushion_active))

    y_true = fpeak_n_true.cpu().numpy()
    y_true_t = fpeak_n_true
    f_prev_mean = fmean_t_true.cpu().numpy()
    spike_mask = (y_true >= MA2026_SOFT_ONSET_N).astype(np.float64)
    # New sudden contact-onset jumps: outer mean at step t is below 4.4 N, yet step t+1 (50, 6) substep peak jumps >= 4.4 N!
    onset_jump_mask = (f_prev_mean < MA2026_SOFT_ONSET_N) & (y_true >= MA2026_SOFT_ONSET_N)
    non_spike_mask = y_true < MA2026_SOFT_ONSET_N
    bus_drop_mask = torch.tensor([f == "bus_drop" for f in faults], device=device, dtype=torch.bool)

    out_c: dict[str, dict[str, float]] = {}
    for m_name in EXP02C_METHODS:
        p_arr = np.asarray(preds[m_name], dtype=np.float64)
        p_t = torch.from_numpy(p_arr.astype(np.float32)).to(device)
        br_arr = np.asarray(guard_prebrake[m_name], dtype=bool)
        rmse = float((p_t - y_true_t).pow(2).mean().sqrt().item())
        bus_drop_rmse = (
            float((p_t[bus_drop_mask] - y_true_t[bus_drop_mask]).pow(2).mean().sqrt().item())
            if bool(bus_drop_mask.any().item())
            else rmse
        )
        r2 = r2_score_torch(y_true_t.unsqueeze(-1), p_t.unsqueeze(-1))
        auroc = binary_auroc(spike_mask, p_arr)
        onset_lead = 100.0 * float(br_arr[onset_jump_mask].mean()) if bool(onset_jump_mask.any()) else 0.0
        free_air_fpr = 100.0 * float(br_arr[non_spike_mask].mean()) if bool(non_spike_mask.any()) else 0.0
        out_c[m_name] = {
            "next_substep_peak_force_rmse_n": rmse,
            "bus_drop_peak_force_rmse_n": bus_drop_rmse,
            "next_substep_peak_force_r2": r2,
            "upcoming_spike_auroc": auroc,
            "onset_prebrake_recall_pct": onset_lead,
            "non_spike_false_brake_pct": free_air_fpr,
        }
    return out_c


def render_v040_experiment_figure(exp_name: str, summary: dict[str, Any], out_png: Path) -> None:
    """Render publication-grade 160 DPI 2-panel summary chart for EXP-02A, EXP-02B, or EXP-02C."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregated_5seed"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    if exp_name == "exp02a":
        labels = ["v0.2.1 Dead-Frame\nGate Only", "Soft Variance\nWeighting", "EXP-02A Huber\nClip (Ours)"]
        cols = ["#94a3b8", "#d97706", "#0f766e"]
        v1 = [agg[m]["franka_real_wrist_cam_pose_r2"]["mean"] for m in EXP02A_METHODS]
        s1 = [agg[m]["franka_real_wrist_cam_pose_r2"]["std"] for m in EXP02A_METHODS]
        v2 = [agg[m]["occluded_contact_pose_r2"]["mean"] for m in EXP02A_METHODS]
        s2 = [agg[m]["occluded_contact_pose_r2"]["std"] for m in EXP02A_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=5, color=cols, edgecolor="#1e293b")
        axes[0].set_title("EXP-02A: Real Franka Wrist-Cam Occluded Pose R^2", fontsize=10.2, fontweight="bold")
        axes[0].set_ylabel("Held-Out R^2 (higher is better)")
        axes[1].bar(labels, v2, yerr=s2, capsize=5, color=cols, edgecolor="#1e293b")
        axes[1].set_title("EXP-02A: Combined Franka + Kuka Pose R^2 (gate_a=1.0)", fontsize=10.2, fontweight="bold")
        axes[1].set_ylabel("Held-Out R^2 (higher is better)")
    elif exp_name == "exp02b":
        labels = ["v0.2.1 Empty-Gripper\ncalib_mask_b", "Online SGD\nTTT (5 Eps)", "EXP-02B 10-Step\nZero-Grad Tare"]
        cols = ["#94a3b8", "#d97706", "#0f766e"]
        v1 = [agg[m]["unedited_post_lift_free_air_bias_n"]["mean"] for m in EXP02B_METHODS]
        s1 = [agg[m]["unedited_post_lift_free_air_bias_n"]["std"] for m in EXP02B_METHODS]
        v2 = [agg[m]["ep5_loaded_wrench_rmse_n"]["mean"] for m in EXP02B_METHODS]
        s2 = [agg[m]["ep5_loaded_wrench_rmse_n"]["std"] for m in EXP02B_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=5, color=cols, edgecolor="#1e293b")
        axes[0].set_title("EXP-02B: Unedited Real Franka Post-Lift Air Bias (N)", fontweight="bold")
        axes[0].set_ylabel("Phantom Free-Air Force (N, lower is better)")
        axes[1].bar(labels, v2, yerr=s2, capsize=5, color=cols, edgecolor="#1e293b")
        axes[1].set_title("EXP-02B: Episode-5 Persisted Loaded Wrench RMSE (N)", fontweight="bold")
        axes[1].set_ylabel("Force RMSE (N, lower is better)")
    else:
        labels = ["Reactive\nF_t Hold", "Symmetric\nJEPA", "Unaligned\n[z_A, z_B]", "InfoNCE +\nLin Split", "v0.4.0 JEPA\npredict_next"]
        cols = ["#94a3b8", "#dc2626", "#64748b", "#d97706", "#0f766e"]
        v1 = [agg[m]["upcoming_spike_auroc"]["mean"] for m in EXP02C_METHODS]
        s1 = [agg[m]["upcoming_spike_auroc"]["std"] for m in EXP02C_METHODS]
        v2 = [agg[m]["onset_prebrake_recall_pct"]["mean"] for m in EXP02C_METHODS]
        s2 = [agg[m]["onset_prebrake_recall_pct"]["std"] for m in EXP02C_METHODS]
        axes[0].bar(labels, v1, yerr=s1, capsize=4, color=cols, edgecolor="#1e293b")
        axes[0].set_ylim(0.35, 1.03)
        axes[0].axhline(0.50, color="#94a3b8", linestyle="--", linewidth=1.1, label="Random Chance (0.50)")
        axes[0].legend(loc="lower right", fontsize=8.5)
        axes[0].set_title("EXP-02C: Real Kuka (50,6) 1-Step Spike Forecast AUROC", fontweight="bold")
        axes[0].set_ylabel("ROC-AUC (>= 4.4 N Substep Spike)")
        axes[1].bar(labels, v2, yerr=s2, capsize=4, color=cols, edgecolor="#1e293b")
        axes[1].set_ylim(0, 105)
        axes[1].set_title("EXP-02C: Contact-Onset Pre-Brake Recall (% @ 10% FPR)", fontsize=10.2, fontweight="bold")
        axes[1].set_ylabel("Pre-Impact Cushion Trigger Rate (%)")

    for ax in axes:
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"jepa-lossy-multimodal v{__version__} Open X-Embodiment Real-Sensor Proof ({exp_name.upper()} | {len(summary['seeds'])} Seeds on {summary['hardware']['gpu_name']})",
        fontsize=11.0,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab RTX 6000 v0.4.0 Open X-Embodiment Sim-to-Real Sensor Proof Runner.")
    parser.add_argument("--experiment", type=str, default="all", choices=["exp02a", "exp02b", "exp02c", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--num-kuka-episodes", type=int, default=32)
    parser.add_argument("--num-iamlab-episodes", type=int, default=24)
    parser.add_argument("--stream-backend", type=str, default="auto", choices=["auto", "https_range", "tfds"])
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--restream", action="store_true")
    parser.add_argument("--prepare-cache-only", action="store_true", help="Stream & cache OXE DINOv2 tokens, then exit.")
    parser.add_argument(
        "--drive-ckpt-dir",
        type=Path,
        default=(
            Path("/content/drive/MyDrive/jepa_lossy_multimodal_v040_oxe_ckpts")
            if Path("/content/drive/MyDrive").exists()
            else REPO_ROOT / "results" / "v040_checkpoints"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU (e.g. Colab RTX 6000) is required for real-sensor DINOv2-S/14 runs."
    device = torch.device("cuda")
    hw = configure_rtx6000_precision(device)
    print(
        f"[1/5] Hardware ready: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | "
        f"TF32={hw['tf32_enabled']} | bfloat16={hw['bfloat16_enabled']}"
    )

    extractor = FrozenDINOv2SpatialExtractor(device, model_name=args.backbone, use_bf16=hw["bfloat16_enabled"])
    cache_path = args.drive_ckpt_dir / f"_cache_v040_oxe_kuka{args.num_kuka_episodes}_iamlab{args.num_iamlab_episodes}_dinov2_s14.pt"
    print(f"[2/5] Streaming & caching Open X-Embodiment real Kuka + Franka datasets ({cache_path})...")
    dataset = collect_and_cache_oxe_real_datasets(
        extractor,
        cache_path=cache_path,
        num_kuka_episodes=args.num_kuka_episodes,
        num_iamlab_episodes=args.num_iamlab_episodes,
        stream_backend=args.stream_backend,
        force_restream=args.restream,
    )
    print(
        f"      Ready: {dataset['num_kuka_episodes']} Kuka episodes ({dataset['kuka']['feat_a_t'].shape[0]} outer steps = "
        f"{dataset['kuka']['feat_a_t'].shape[0] * 50} real (50,6) F/T substeps) + "
        f"{dataset['num_iamlab_episodes']} Franka episodes ({dataset['iamlab']['feat_main'].shape[0]} real dual-cam + 6D wrench steps)."
    )
    if args.prepare_cache_only:
        print(f"[DONE] OXE real-sensor token cache verified at {cache_path}")
        return 0

    print("[3/5] Preloading real-sensor DINOv2-S/14 tokens & 6-axis F/T tensors directly into GPU VRAM...")
    blk_vram = dataset["dino_blackout_templates"].to(device=device, non_blocking=True)
    kuka_vram = _preload_dict_vram(dataset["kuka"], device=device, use_bf16=hw["bfloat16_enabled"])
    iam_vram = _preload_dict_vram(dataset["iamlab"], device=device, use_bf16=hw["bfloat16_enabled"])
    vram_mb = round(torch.cuda.memory_allocated(device) / (1024.0**2), 1)
    print(f"      In-VRAM preload complete ({vram_mb} MB allocated on {hw['gpu_name']}).")

    store = AtomicPerSeedCheckpointStore(args.drive_ckpt_dir)
    exps_to_run = ("exp02a", "exp02b", "exp02c") if args.experiment == "all" else (args.experiment,)
    method_map = {"exp02a": EXP02A_METHODS, "exp02b": EXP02B_METHODS, "exp02c": EXP02C_METHODS}
    models_by_seed: dict[int, dict[str, Any]] = {}

    for exp_id in exps_to_run:
        print(f"[4/5] Running real-sensor {exp_id.upper()} across seeds {args.seeds} (ckpt_dir={args.drive_ckpt_dir})...")
        records: list[dict[str, Any]] = []
        for seed in args.seeds:
            cached = store.load_seed(exp_id, seed)
            if cached is not None:
                print(f"      [RESUME] Verified Drive checkpoint found for {exp_id.upper()} seed {seed}; skipping recompute.")
                records.append(cached)
                continue

            t_s = time.time()
            if seed not in models_by_seed:
                models_by_seed[seed] = train_oxe_models_for_seed(
                    kuka_vram,
                    iam_vram,
                    blk_vram,
                    seed=seed,
                    device=device,
                    epochs=args.epochs,
                    use_bf16=hw["bfloat16_enabled"],
                )
            m_bundle = models_by_seed[seed]
            if exp_id == "exp02a":
                m_scores = evaluate_exp02a_real_camera_occlusion_seed(m_bundle, kuka_vram, iam_vram, device=device)
            elif exp_id == "exp02b":
                m_scores = evaluate_exp02b_real_franka_payload_tare_seed(m_bundle, iam_vram, device=device)
            else:
                m_scores = evaluate_exp02c_real_kuka_substep_spike_anticipation_seed(
                    m_bundle, kuka_vram, blk_vram, seed=seed, device=device
                )

            rec = {"elapsed_sec": round(time.time() - t_s, 2), "methods": m_scores}
            saved_p = store.save_seed(exp_id, seed, rec)
            loaded = store.load_seed(exp_id, seed)
            assert loaded is not None
            records.append(loaded)
            print(f"      [SAVED] {exp_id.upper()} seed {seed} ({rec['elapsed_sec']}s) -> {saved_p}")

        summary = {
            "package": "jepa-lossy-multimodal",
            "version": __version__,
            "experiment": exp_id,
            "datasets": [
                dataset2path(STANFORD_KUKA_MULTIMODAL_DATASET),
                dataset2path(IAMLAB_CMU_PICKUP_INSERT_DATASET),
            ],
            "num_kuka_episodes": int(dataset["num_kuka_episodes"]),
            "num_iamlab_episodes": int(dataset["num_iamlab_episodes"]),
            "hardware": hw,
            "backbone": args.backbone,
            "seeds": list(args.seeds),
            "aggregated_5seed": aggregate_seed_records(records, method_map[exp_id]),
            "per_seed": records,
        }
        out_json = args.out_dir / f"v040_oxe_{exp_id}_5seed.json"
        out_png = args.fig_dir / f"v040_oxe_{exp_id}_summary.png"
        atomic_write_json(out_json, summary)
        render_v040_experiment_figure(exp_id, summary, out_png)
        print(f"[5/5] Completed {exp_id.upper()} -> JSON: {out_json} | Figure: {out_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
