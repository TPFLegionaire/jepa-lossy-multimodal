"""Colab RTX 6000 `v0.5.0` Benchmark Runner: Precision-Gated Residual Spike Forecasting & Latent World-Model MPPI.

Closes the two remaining world-model & closed-loop control gaps identified across `v0.3.1` and `v0.4.0`:
  - `EXP-02C` (`v0.5.0` Real Kuka `(50, 6)` Sub-Step Peg-Insertion Contact-Spike Anticipation):
      Evaluates `PrecisionGatedResidualSpikeForecaster` (`v050_jepa_precision_residual`) head-to-head
      against `Reactive F_t Hold`, `v0.4.0` pure-latent `predict_next(coast_blend=False)`, `Symmetric JEPA`
      (`arXiv:2610.39302`), `Unaligned [z_A, z_B]`, and `InfoNCE + Linear Split` across 32 real Stanford Kuka
      episodes (`78,400` real F/T substeps) under `~60%` bursty test faults (`24% bus_drop`, `18% cam_blackout`,
      `18% real_arm_occ`).
  - `EXP-01C` (`v0.5.0` Ma 2026 `<= 8 N` Force-Reflex OOD Kill Gate at `1000 Hz` `MuJoCo 4.2.0`):
      Evaluates `20 Hz` `LatentWorldModelMPPIPlanner` (`H = 5` steps = `250 ms` lookahead, `K = 64` batched GPU
      rollouts via `LossyMultimodalBeliefFusion.rollout_horizon`) + mechanical-impedance stall reflex +
      `200 Hz` `ForceAdmittanceReflexGuard` (`stalled_precontact_creep_cmd=0.195`) across `1x` ID and
      `2x` mass / `0.5x` friction OOD on `Wipe`, `Door` (unlocked + locked), and `Occluded Insertion`
      with strict zero oracle pose/target/hinge shortcuts.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
elif sys.platform.startswith("win"):
    os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from jepa_lossy_multimodal import (
    ForceAdmittanceReflexGuard,
    IAMLAB_CMU_PICKUP_INSERT_DATASET,
    LatentWorldModelMPPIPlanner,
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    PrecisionGatedResidualSpikeForecaster,
    STANFORD_KUKA_MULTIMODAL_DATASET,
    __version__,
    compute_sensor_health_gate,
    dataset2path,
)
from run_v030_colab_rtx6000_experiments import (
    AtomicPerSeedCheckpointStore,
    DEFAULT_SEEDS,
    FrozenDINOv2SpatialExtractor,
    ModalityEncoder,
    aggregate_seed_records,
    atomic_write_json,
    collect_v030_datasets,
    configure_rtx6000_precision,
    discover_robot_and_obstacle_geoms,
    inject_insertion_socket_1khz_xml,
    load_osc_pose_controller_config,
    make_blackout_rgb_like,
    make_fault_schedule,
    make_robosuite_env,
    measure_true_external_contact_force_world,
    pca_target_projection,
    preload_task_tokens_in_vram,
    r2_score_torch,
    read_antialiased_ft,
    read_instantaneous_wrist_force_world,
    render_3d_mesh_occluded_rgb_u8,
    render_camera_20hz_rgb,
    resolve_robot_eef_body_id,
    ridge_fit,
    ridge_predict,
    set_1khz_and_3d_occ_xml,
    set_3d_occlusion_visible,
    set_all_seeds,
    set_elastomeric_pad_compliance,
    train_g4_and_baselines_for_task,
)
from run_v040_colab_oxe_sim2real_experiments import (
    MA2026_SOFT_ONSET_N,
    _preload_dict_vram,
    binary_auroc,
    collect_and_cache_oxe_real_datasets,
    train_oxe_models_for_seed,
)

V050_EXP02C_METHODS: tuple[str, ...] = (
    "reactive_step_t_hold",
    "symmetric_cross_modal_jepa",
    "unaligned_concat_jepa",
    "infonce_linear_split",
    "v040_jepa_predict_next",
    "v050_jepa_precision_residual",
)

V050_EXP01C_METHODS: tuple[str, ...] = (
    "standalone_200hz_reactive",
    "offline_visuotactile_iql_guard",
    "infonce_linear_split_guard",
    "outer_20hz_01ab_no_guard",
    "v031_1step_jepa_plus_200hz_guard",
    "v050_mppi_h5_jepa_plus_200hz_guard",
)


def fit_v050_kuka_residual_forecaster(
    models_seed: dict[str, Any],
    kuka_vram: dict[str, torch.Tensor],
    blk_vram: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Fit `PrecisionGatedResidualSpikeForecaster` strictly on the Kuka training fold (`ep % 4 != 3`),
    including simulated training-fold bus dropouts for 90%-specificity hazard threshold calibration."""
    km = models_seed["kuka"]
    ktr = km["tr_mask"]
    kxa_t = kuka_vram["feat_a_t"][ktr].float()
    kbus_raw_t = kuka_vram["bus_raw_t"][ktr].float()
    kac_t = kuka_vram["act"][ktr].float()
    kfmean_t_tr = kuka_vram["fmean_t"][ktr].float()
    kfpeak_n_tr = kuka_vram["fpeak_n"][ktr].float()
    kxb_t = (kbus_raw_t - km["bus_mu"]) / km["bus_sd"]

    with torch.no_grad():
        kz_sh, kz_pa, kz_pb, _ = km["g4"].fuse_single_step(km["enc_a"](kxa_t), km["enc_b"](kxb_t))
        knsh_raw, knpa_raw, knpb_raw, _ = km["g4"].predict_next(kz_sh, kz_pa, kz_pb, kac_t)
        kz_next_only = torch.cat(
            [knsh_raw.clamp(-4.5, 4.5), knpa_raw.clamp(-4.5, 4.5), knpb_raw.clamp(-4.5, 4.5)],
            dim=-1,
        )

    forecaster = PrecisionGatedResidualSpikeForecaster(
        latent_dim=kz_next_only.shape[-1],
        action_dim=kac_t.shape[-1],
        hidden_dim=64,
        ridge_lambda=2.5,
    ).to(device)
    cal_info = forecaster.fit(
        kz_next_only,
        kac_t,
        kfmean_t_tr,
        kfpeak_n_tr,
        seed=seed + 101,
        epochs=220,
        lr=4e-3,
    )

    # Calibrate 90%-specificity pre-brake threshold strictly on training non-spike frames (< 4.40 N)
    with torch.no_grad():
        nk = kxa_t.shape[0]
        gen_k = torch.Generator(device=device).manual_seed(seed * 257 + 29)
        uk_t = torch.rand((nk,), generator=gen_k, device=device)
        db_kt = (uk_t >= 0.12) & (uk_t < 0.20)
        gb_tr = (~db_kt).float()
        f_obs_tr = torch.where(db_kt, torch.zeros_like(kfmean_t_tr), kfmean_t_tr)
        p_tr_v050 = forecaster(kz_next_only, kac_t, f_obs_t=f_obs_tr, gate_b=gb_tr).squeeze(-1).cpu().numpy()
        neg_tr = (kfpeak_n_tr < MA2026_SOFT_ONSET_N).cpu().numpy()
        th_v050 = float(np.quantile(p_tr_v050[neg_tr], 0.90))

    km["v050_forecaster"] = forecaster
    km["v050_cal_info"] = cal_info
    km["np_thresh"]["v050_jepa_precision_residual"] = th_v050
    return models_seed


def evaluate_v050_exp02c_real_kuka_seed(
    models: dict[str, Any],
    kuka_vram: dict[str, torch.Tensor],
    blk_vram: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """EXP-02C (`v0.5.0`): Real Kuka `(50, 6)` sub-step peg-insertion contact-spike anticipation."""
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
    forecaster: PrecisionGatedResidualSpikeForecaster = km["v050_forecaster"]
    preds: dict[str, list[float]] = {m: [] for m in V050_EXP02C_METHODS}
    guard_prebrake: dict[str, list[bool]] = {m: [] for m in V050_EXP02C_METHODS}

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
                # Poison dropped bus observation with NaN to verify live 0.00e+00 dead-bus immunity in production
                f_bus_obs = torch.tensor([[float("nan")]], device=device, dtype=torch.float32)
            else:
                raw_bk = bus_raw[k : k + 1]
                gb_k = compute_sensor_health_gate(raw_bk, is_image=False)
                xbk = (raw_bk - km["bus_mu"]) / km["bus_sd"]
                f_react_now = float(fmean_t_true[k].item())
                last_reactive_f = f_react_now
                f_bus_obs = fmean_t_true[k : k + 1].unsqueeze(-1)

            uk = ac_te[k : k + 1]

            p_react = f_react_now

            za_s = km["s_enc_a"](xak) * ga_k.unsqueeze(-1)
            zb_s = km["s_enc_b"](xbk) * gb_k.unsqueeze(-1)
            denom_s = (ga_k + gb_k).clamp(min=1.0).unsqueeze(-1)
            z_sym = (za_s + zb_s) / denom_s
            zn_sym = torch.cat([km["s_pred"](torch.cat([z_sym, uk], dim=-1)), uk], dim=-1)
            p_sym = float(km["h_fnext_sym"](zn_sym).item())

            za_u = km["u_enc_a"](xak) * ga_k.unsqueeze(-1)
            zb_u = km["u_enc_b"](xbk) * gb_k.unsqueeze(-1)
            zn_un = torch.cat(
                [km["u_pred_a"](torch.cat([za_u, uk], dim=-1)), km["u_pred_b"](torch.cat([zb_u, uk], dim=-1)), uk],
                dim=-1,
            )
            p_un = float(km["h_fnext_un"](zn_un).item())

            ra_n = km["n_enc_a"](xak) * ga_k.unsqueeze(-1)
            rb_n = km["n_enc_b"](xbk) * gb_k.unsqueeze(-1)
            sh_n = (ra_n[:, :6] + rb_n[:, :6]) / denom_s
            z_nce = torch.cat([sh_n, ra_n[:, 6:], rb_n[:, 6:]], dim=-1)
            zn_nce = torch.cat([km["n_pred"](torch.cat([z_nce, uk], dim=-1)), uk], dim=-1)
            p_nce = float(km["h_fnext_nce"](zn_nce).item())

            _ = tracker.step(km["enc_a"](xak), km["enc_b"](xbk), gate_a=ga_k, gate_b=gb_k, last_action=last_u)
            _, _, _, zn_g4_full = tracker.predict_next(uk, coast_blend=False)
            p_v040 = float(km["h_fnext_g4"](torch.cat([zn_g4_full, uk], dim=-1)).item())
            p_v050 = float(forecaster(zn_g4_full, uk, f_obs_t=f_bus_obs, gate_b=gb_k).item())
            last_u = uk

            step_scores = {
                "reactive_step_t_hold": p_react,
                "symmetric_cross_modal_jepa": p_sym,
                "unaligned_concat_jepa": p_un,
                "infonce_linear_split": p_nce,
                "v040_jepa_predict_next": p_v040,
                "v050_jepa_precision_residual": p_v050,
            }
            for m_name, sc in step_scores.items():
                preds[m_name].append(sc)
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
    onset_jump_mask = (f_prev_mean < MA2026_SOFT_ONSET_N) & (y_true >= MA2026_SOFT_ONSET_N)
    non_spike_mask = y_true < MA2026_SOFT_ONSET_N
    bus_drop_mask = torch.tensor([f == "bus_drop" for f in faults], device=device, dtype=torch.bool)
    healthy_bus_mask = ~bus_drop_mask

    out_c: dict[str, dict[str, float]] = {}
    for m_name in V050_EXP02C_METHODS:
        p_arr = np.asarray(preds[m_name], dtype=np.float64)
        p_t = torch.from_numpy(p_arr.astype(np.float32)).to(device)
        br_arr = np.asarray(guard_prebrake[m_name], dtype=bool)
        rmse = float((p_t - y_true_t).pow(2).mean().sqrt().item())
        healthy_rmse = float((p_t[healthy_bus_mask] - y_true_t[healthy_bus_mask]).pow(2).mean().sqrt().item())
        bus_drop_rmse = float((p_t[bus_drop_mask] - y_true_t[bus_drop_mask]).pow(2).mean().sqrt().item())
        r2 = r2_score_torch(y_true_t.unsqueeze(-1), p_t.unsqueeze(-1))
        auroc = binary_auroc(spike_mask, p_arr)
        onset_lead = 100.0 * float(br_arr[onset_jump_mask].mean()) if bool(onset_jump_mask.any()) else 0.0
        free_air_fpr = 100.0 * float(br_arr[non_spike_mask].mean()) if bool(non_spike_mask.any()) else 0.0
        out_c[m_name] = {
            "next_substep_peak_force_rmse_n": rmse,
            "healthy_bus_peak_force_rmse_n": healthy_rmse,
            "bus_drop_peak_force_rmse_n": bus_drop_rmse,
            "next_substep_peak_force_r2": r2,
            "upcoming_spike_auroc": auroc,
            "onset_prebrake_recall_pct": onset_lead,
            "non_spike_false_brake_pct": free_air_fpr,
        }
    return out_c


def train_v050_foveal_g4_for_task(
    task_name: str,
    task_vram: dict[str, torch.Tensor],
    blk_pool_vram: torch.Tensor,
    base_bundle: dict[str, Any],
    seed: int,
    device: torch.device,
    *,
    epochs: int = 220,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Train `v0.5.0` foveal-weighted `D = 24` `LossyMultimodalGramLoss` world model (`calib_mask_a = cm_b`
    on boundary-coupled `wipe`/`door` tasks so camera-private `z_pa` preserves static surface/handle offsets)."""
    set_all_seeds(seed + 5000)
    tr_mask = base_bundle["tr_mask"]
    bus_mu, bus_sd = base_bundle["bus_mu"], base_bundle["bus_sd"]

    xa_t = task_vram["feat_a_t"][tr_mask].to(dtype=torch.float32)
    xa_n = task_vram["feat_a_n"][tr_mask].to(dtype=torch.float32)
    xb_t = ((task_vram["bus_raw_t"][tr_mask] - bus_mu) / bus_sd).to(dtype=torch.float32)
    xb_n = ((task_vram["bus_raw_n"][tr_mask] - bus_mu) / bus_sd).to(dtype=torch.float32)
    ac = task_vram["act"][tr_mask].to(dtype=torch.float32)
    if task_name != "wipe":
        with torch.no_grad():
            zsh_base_t, _, _, _ = base_bundle["g4_loss"].fuse_single_step(base_bundle["enc_a"](xa_t), base_bundle["enc_b"](xb_t))
            zsh_base_n, _, _, _ = base_bundle["g4_loss"].fuse_single_step(base_bundle["enc_a"](xa_n), base_bundle["enc_b"](xb_n))
        base_bundle["base_zsh_tr_t"] = zsh_base_t
        base_bundle["base_zsh_tr_n"] = zsh_base_n
        base_bundle["ac_tr"] = ac
        return base_bundle
    cm_b = task_vram["is_free_air"][tr_mask].to(dtype=torch.float32)
    cm_a = cm_b

    n, in_a, in_b, act_dim = xa_t.shape[0], xa_t.shape[-1], xb_t.shape[-1], ac.shape[-1]
    d_sh, d_pa, d_pb = 6, 9, 9

    # Upweight foveal workspace crop tokens ([-384:]) 2.5x in sufficiency PCA target so z_pa resolves fine clearance
    fov_scale = torch.ones((1, in_a), device=device, dtype=torch.float32)
    if in_a >= 768:
        fov_scale[:, -384:] = 2.5
    mu_a_fov, proj_a_fov = pca_target_projection(xa_t * fov_scale, k=64)
    proj_b = base_bundle["proj_b"]

    gen = torch.Generator(device=device).manual_seed(seed * 131 + 17)
    u_t = torch.rand((n,), generator=gen, device=device)
    u_n = torch.rand((n,), generator=gen, device=device)
    drop_a_t, drop_b_t = u_t < 0.12, (u_t >= 0.12) & (u_t < 0.20)
    drop_a_n, drop_b_n = u_n < 0.12, (u_n >= 0.12) & (u_n < 0.20)

    blk_f = blk_pool_vram.to(device=device, dtype=torch.float32)
    idx_bt = torch.randint(0, blk_f.shape[0], (n,), generator=gen, device=device)
    idx_bn = torch.randint(0, blk_f.shape[0], (n,), generator=gen, device=device)
    xa_tr_t = torch.where(drop_a_t.unsqueeze(-1), blk_f[idx_bt], xa_t)
    xa_tr_n = torch.where(drop_a_n.unsqueeze(-1), blk_f[idx_bn], xa_n)
    xb_tr_t = torch.where(drop_b_t.unsqueeze(-1), torch.zeros_like(xb_t), xb_t)
    xb_tr_n = torch.where(drop_b_n.unsqueeze(-1), torch.zeros_like(xb_n), xb_n)

    ga_t = (~drop_a_t).to(torch.float32)
    gb_t = compute_sensor_health_gate(xb_tr_t, is_image=False)
    ga_n = (~drop_a_n).to(torch.float32)
    gb_n = compute_sensor_health_gate(xb_tr_n, is_image=False)

    targ_a_t = ((xa_tr_t * fov_scale) - mu_a_fov) @ proj_a_fov
    targ_a_n = ((xa_tr_n * fov_scale) - mu_a_fov) @ proj_a_fov
    targ_b_t, targ_b_n = xb_tr_t @ proj_b, xb_tr_n @ proj_b

    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    enc_a = ModalityEncoder(in_a, d_sh + d_pa).to(device)
    enc_b = ModalityEncoder(in_b, d_sh + d_pb).to(device)
    g4_loss = LossyMultimodalGramLoss(
        shared_dim=d_sh,
        priv_dim_a=d_pa,
        priv_dim_b=d_pb,
        action_dim=act_dim,
        hidden_dim=96,
        ridge_lambda=5e-2,
        align_weight=4.5,
        dyn_shared_weight=0.95,
        dyn_priv_weight=0.95,
        idm_shared_weight=0.20,
        obs_dim_a=targ_a_t.shape[-1],
        obs_dim_b=targ_b_t.shape[-1],
        suff_weight=4.5,
    ).to(device)
    opt_g4 = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *g4_loss.parameters()], lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            ra_c, rb_c = enc_a(xa_tr_t), enc_b(xb_tr_t)
            ra_nx, rb_nx = enc_a(xa_tr_n), enc_b(xb_tr_n)
        out = g4_loss(
            ra_c.float(),
            rb_c.float(),
            ra_nx.float(),
            rb_nx.float(),
            ac,
            gate_a_t=ga_t,
            gate_b_t=gb_t,
            gate_a_next=ga_n,
            gate_b_next=gb_n,
            calib_mask_a_t=cm_a,
            calib_mask_b_t=cm_b,
            calib_mask_a_next=cm_a,
            calib_mask_b_next=cm_b,
            obs_a_t=targ_a_t,
            obs_b_t=targ_b_t,
            obs_a_next=targ_a_n,
            obs_b_next=targ_b_n,
        )
        opt_g4.zero_grad()
        out.loss.backward()
        opt_g4.step()
    enc_a.eval()
    enc_b.eval()
    g4_loss.eval()

    with torch.no_grad():
        zsh_fov_t, _, _, z_g4 = g4_loss.fuse_single_step(enc_a(xa_t), enc_b(xb_t))
        zsh_fov_n, _, _, _ = g4_loss.fuse_single_step(enc_a(xa_n), enc_b(xb_n))
        zsh_base_t, _, _, _ = base_bundle["g4_loss"].fuse_single_step(base_bundle["enc_a"](xa_t), base_bundle["enc_b"](xb_t))
        zsh_base_n, _, _, _ = base_bundle["g4_loss"].fuse_single_step(base_bundle["enc_a"](xa_n), base_bundle["enc_b"](xb_n))
        pose_y = task_vram["pose"][tr_mask].float()
        targ_y = task_vram["vis_target"][tr_mask].float()
        force_y = task_vram["ft_ext_true"][tr_mask].float()

        wp = ridge_fit(z_g4[:, :d_sh], pose_y)
        wt = ridge_fit(z_g4[:, : d_sh + d_pa], targ_y)
        wf = ridge_fit(torch.cat([z_g4[:, :d_sh], z_g4[:, d_sh + d_pa :]], dim=-1), force_y)
        w_ctrl = torch.zeros((z_g4.shape[1] + 1, 9), device=device, dtype=torch.float64)
        w_ctrl[:d_sh, 0:3] = wp[:-1, :]
        w_ctrl[-1:, 0:3] = wp[-1:, :]
        w_ctrl[: d_sh + d_pa, 3:6] = wt[:-1, :]
        w_ctrl[-1:, 3:6] = wt[-1:, :]
        w_ctrl[:d_sh, 6:9] = wf[:d_sh, :]
        w_ctrl[d_sh + d_pa : -1, 6:9] = wf[d_sh:-1, :]
        w_ctrl[-1:, 6:9] = wf[-1:, :]

    base_bundle["v050_enc_a"] = enc_a
    base_bundle["v050_enc_b"] = enc_b
    base_bundle["v050_g4_loss"] = g4_loss
    base_bundle["v050_w_ctrl"] = w_ctrl
    base_bundle["v050_zsh_tr_t"] = zsh_fov_t
    base_bundle["v050_zsh_tr_n"] = zsh_fov_n
    base_bundle["base_zsh_tr_t"] = zsh_base_t
    base_bundle["base_zsh_tr_n"] = zsh_base_n
    base_bundle["ac_tr"] = ac
    return base_bundle


def evaluate_v050_exp01c_killgate_seed(
    bundles: dict[str, dict[str, Any]],
    extractor: FrozenDINOv2SpatialExtractor,
    seed: int,
    device: torch.device,
    *,
    verbose_trials: bool = False,
) -> dict[str, dict[str, float]]:
    """EXP-01C (`v0.5.0`): `20 Hz` `LatentWorldModelMPPIPlanner` (`H = 5, K = 64`) + `200 Hz` `<= 8 N`
    `ForceAdmittanceReflexGuard` across ID (`1x`) and OOD (`2x` mass / `0.5x` friction) at `1000 Hz` MuJoCo."""
    import robosuite as suite

    cfg = load_osc_pose_controller_config(suite)
    cfg["kp"] = 60
    env_w = make_robosuite_env(
        suite, "Wipe", control_freq=200, horizon=2000, ignore_done=True,
        controller_configs=cfg, xml_processor=set_1khz_and_3d_occ_xml, sim_timestep=0.001, use_camera_obs=False,
    )
    env_d = make_robosuite_env(
        suite, "Door", control_freq=200, horizon=2000, ignore_done=True,
        controller_configs=cfg, xml_processor=set_1khz_and_3d_occ_xml, sim_timestep=0.001, use_latch=False, use_camera_obs=False,
    )
    env_i = make_robosuite_env(
        suite, "Lift", control_freq=200, horizon=2000, ignore_done=True,
        controller_configs=cfg, xml_processor=inject_insertion_socket_1khz_xml, sim_timestep=0.001, use_camera_obs=False,
    )

    rg_w, og_w = discover_robot_and_obstacle_geoms(env_w, ("table",))
    rg_d, og_d = discover_robot_and_obstacle_geoms(env_d, ("door", "handle", "latch", "frame"))
    rg_i, og_i = discover_robot_and_obstacle_geoms(env_i, ("socket", "table"))

    acc = {
        m: {
            "id_safe_success_pct": [],
            "ood_safe_success_pct": [],
            "combined_safe_success_pct": [],
            "wipe_safe_success_pct": [],
            "door_safe_success_pct": [],
            "insertion_safe_success_pct": [],
            "peak_contact_force_n": [],
            "violation_gt_8n_pct": [],
        }
        for m in V050_EXP01C_METHODS
    }
    gen_blk = torch.Generator(device="cpu").manual_seed(seed * 701 + 19)

    try:
        for task_name, env, r_geoms, o_geoms in (
            ("wipe", env_w, rg_w, og_w),
            ("door", env_d, rg_d, og_d),
            ("insertion", env_i, rg_i, og_i),
        ):
            b = bundles[task_name]
            bus_mu, bus_sd = b["bus_mu"], b["bus_sd"]
            eef_bid = resolve_robot_eef_body_id(env)
            base_eef_mass = float(env.sim.model.body_mass[eef_bid])
            base_frictions = env.sim.model.geom_friction.copy()
            base_body_pos = env.sim.model.body_pos.copy()
            act_dim = 6 if task_name == "wipe" else 7

            for m_name in V050_EXP01C_METHODS:
                is_v050 = m_name == "v050_mppi_h5_jepa_plus_200hz_guard"
                use_fov = is_v050 and (task_name == "wipe")
                enc_a_use = b["v050_enc_a"] if use_fov else b["enc_a"]
                enc_b_use = b["v050_enc_b"] if use_fov else b["enc_b"]
                g4_use = b["v050_g4_loss"] if use_fov else b["g4_loss"]
                w_ctrl_use = b["v050_w_ctrl"] if use_fov else b["w_ctrl_g4"]
                zsh_tr_t_use = b["v050_zsh_tr_t"] if use_fov else b["base_zsh_tr_t"]
                zsh_tr_n_use = b["v050_zsh_tr_n"] if use_fov else b["base_zsh_tr_n"]

                def _decode_pf(z_batch: torch.Tensor, w_mat: torch.Tensor = w_ctrl_use) -> tuple[torch.Tensor, torch.Tensor]:
                    dec = ridge_predict(z_batch, w_mat)
                    f_raw = dec[:, 6:9]
                    f_n = torch.linalg.vector_norm(f_raw, dim=-1, keepdim=True).clamp(min=1e-6)
                    return dec[:, :3], f_raw * (torch.clamp(f_n, max=5.0) / f_n)

                for trial in range(4):
                    is_ood = trial >= 2
                    mass_mult = 2.0 if is_ood else 1.0
                    fric_mult = 0.5 if is_ood else 1.0
                    trial_seed = seed * 1000 + trial * 37 + len(task_name)
                    # Seed global np.random identically per (seed, task, trial) so all 6 methods face identical robosuite reset states
                    np.random.seed(trial_seed)
                    rng = np.random.default_rng(trial_seed)

                    obs = env.reset()
                    env.sim.model.body_pos[:] = base_body_pos
                    set_elastomeric_pad_compliance(env)
                    set_3d_occlusion_visible(env, False)
                    env.sim.model.body_mass[eef_bid] = base_eef_mass * mass_mult + 0.45 * mass_mult
                    for gid in o_geoms:
                        env.sim.model.geom_friction[gid, 0] = base_frictions[gid, 0] * fric_mult

                    locked_door = False
                    if task_name == "wipe":
                        tbid = env.sim.model.body_name2id("table")
                        env.sim.model.body_pos[tbid, 2] += float(rng.choice([-0.012, 0.010, -0.010, 0.012]))
                    elif task_name == "door":
                        hid = env.sim.model.joint_name2id("Door_hinge")
                        did = int(env.sim.model.jnt_dofadr[hid])
                        env.sim.model.dof_damping[did] = 0.03
                        env.sim.model.dof_frictionloss[did] = 0.01
                        dbid = env.sim.model.body_name2id("Door_main")
                        env.sim.model.body_pos[dbid, 0] += float(rng.choice([-0.038, 0.038]))
                        locked_door = (trial % 2) == 1
                        env.sim.model.jnt_range[hid] = np.array(
                            [-0.002, 0.002] if locked_door else [-0.45, 0.45], dtype=np.float64
                        )
                    else:
                        s_bid = env.sim.model.body_name2id("insertion_socket")
                        c_bid = env.sim.model.body_name2id("cube_main")
                        c_jadr = int(env.sim.model.jnt_qposadr[env.sim.model.body_jntadr[c_bid]])
                        env.sim.data.qpos[c_jadr : c_jadr + 3] = np.array([0.28, 0.28, 0.83])
                        env.sim.model.body_pos[s_bid, :2] = np.array(
                            [float(rng.uniform(-0.028, 0.028)), float(rng.uniform(-0.028, 0.028))]
                        )
                    env.sim.forward()
                    obs = env._get_observations(force_update=True)

                    tracker = LossyMultimodalBeliefFusion(g4_use, clip_c=1.65, tare_steps=10, tare_ridge_lambda=0.06)
                    if is_v050:
                        guard = ForceAdmittanceReflexGuard(
                            force_limit_n=8.0,
                            soft_onset_frac=(0.42 if task_name == "wipe" else 0.45),
                            hard_reflex_frac=(0.68 if task_name == "wipe" else 0.72),
                            inner_hz=200.0,
                            outer_hz=20.0,
                            reflex_retreat_gain=0.14,
                            admittance_gain=0.06,
                            derivative_lead_steps=0.5,
                            derivative_damping_gain=0.0004,
                            precontact_brake_margin_m=0.090,
                            precontact_touch_cmd=(0.086 if task_name == "wipe" else 0.090),
                            precontact_touch_vel_mps=(0.013 if task_name == "wipe" else 0.014),
                            precontact_vel_brake_gain=(7.8 if task_name == "wipe" else 7.5),
                            stalled_precontact_creep_cmd=0.0,
                            inertial_mask_cap_n=2.4,
                        )
                        planner: LatentWorldModelMPPIPlanner | None = LatentWorldModelMPPIPlanner(
                            action_dim=act_dim,
                            horizon=5,
                            num_samples=64,
                            temperature=0.10,
                            noise_std=0.07,
                            max_translation_cmd=(0.76 if task_name == "insertion" else 0.86),
                            force_limit_n=8.0,
                            target_contact_force_n=2.3,
                        )
                        planner.fit_deconfounded_shared_increment(zsh_tr_t_use, zsh_tr_n_use, b["ac_tr"], lam_action=2e-3)
                    else:
                        guard = ForceAdmittanceReflexGuard(
                            force_limit_n=8.0,
                            soft_onset_frac=0.45,
                            hard_reflex_frac=0.72,
                            inner_hz=200.0,
                            outer_hz=20.0,
                            reflex_retreat_gain=0.14,
                            admittance_gain=0.06,
                            derivative_lead_steps=0.5,
                            derivative_damping_gain=0.0004,
                            precontact_brake_margin_m=0.090,
                            precontact_touch_cmd=0.090,
                            precontact_touch_vel_mps=0.014,
                            precontact_vel_brake_gain=7.5,
                            stalled_precontact_creep_cmd=0.0,
                            inertial_mask_cap_n=999.0,
                        )
                        planner = None
                    plan_gen = torch.Generator(device=device).manual_seed(seed * 409 + trial * 17 + len(task_name))

                    u_prime = np.zeros((act_dim,), dtype=np.float32)
                    if act_dim == 7:
                        u_prime[6] = 1.0
                    for _ in range(30):
                        obs, _, _, _ = env.step(u_prime)

                    air_wrenches = []
                    for k_tare in range(10):
                        u_tare = np.zeros((act_dim,), dtype=np.float32)
                        u_tare[0] = 0.10 * math.sin(0.6 * k_tare)
                        u_tare[1] = 0.10 * math.cos(0.6 * k_tare)
                        if act_dim == 7:
                            u_tare[6] = 1.0
                        for _ in range(10):
                            obs, _, _, _ = env.step(u_tare)
                        air_wrenches.append(read_instantaneous_wrist_force_world(env))
                        if m_name in (
                            "v050_mppi_h5_jepa_plus_200hz_guard",
                            "v031_1step_jepa_plus_200hz_guard",
                            "outer_20hz_01ab_no_guard",
                        ):
                            xa_t0 = extractor.extract(render_camera_20hz_rgb(env)).float()
                            bus_t0 = (
                                torch.from_numpy(
                                    np.concatenate(
                                        [obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], read_antialiased_ft(env)]
                                    ).astype(np.float32)
                                )
                                .unsqueeze(0)
                                .to(device)
                            )
                            xb_t0 = (bus_t0 - bus_mu) / bus_sd
                            with torch.no_grad():
                                _ = tracker.step(enc_a_use(xa_t0), enc_b_use(xb_t0), tare_free_air_b=True)
                    guard.tare_free_air_wrench(np.stack(air_wrenches, axis=0))
                    tracker.reset(clear_tare=False)
                    if planner is not None:
                        planner.reset()

                    sched = make_fault_schedule(78, rng)
                    peak_true_f = 0.0
                    touched = False
                    touch_step = 0
                    wipe_touch_ticks = 0
                    aborted_door = False
                    opened_door = False
                    tested_door = False
                    door_contact_disp_y = 0.0
                    door_yielding = False
                    locked_stall_ticks = 0
                    anchor_xy = obs["robot0_eef_pos"][:2].copy()
                    touch_true_xy = obs["robot0_eef_pos"][:2].copy()
                    max_wipe_travel = 0.0
                    compliant_steps = 0
                    last_act_t: torch.Tensor | None = None
                    prev_eef_sub = obs["robot0_eef_pos"].copy()
                    targ_ema: np.ndarray | None = None
                    eef_h = obs["robot0_eef_pos"].copy().astype(np.float32)
                    prev_eef_h: np.ndarray | None = None
                    vel_bel_ema = np.zeros(3, dtype=np.float32)

                    for step, fault in enumerate(sched):
                        has_predictive_model = False
                        belief_unc = 0.0
                        pred_surf_ref = 0.904
                        n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                        inward_lead_m = 0.0

                        if m_name == "standalone_200hz_reactive":
                            ang = 0.30 * step
                            if task_name == "wipe":
                                u_outer = np.array([0.18 * math.cos(ang), 0.18 * math.sin(ang), -0.35, 0.0, 0.0, 0.0], dtype=np.float32)
                            elif task_name == "door":
                                u_outer = np.array([0.0, -0.32 if step >= 18 else 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                            else:
                                u_outer = np.array([0.16 * math.cos(ang), 0.16 * math.sin(ang), -0.35, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                        else:
                            if fault == "cam_blackout":
                                rgb_20 = render_camera_20hz_rgb(env)
                                rgb_obs = make_blackout_rgb_like(rgb_20, generator=gen_blk)
                            elif fault == "alive_forearm_occ":
                                occ_u8 = render_3d_mesh_occluded_rgb_u8(env)
                                rgb_obs = torch.from_numpy(occ_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                            else:
                                rgb_obs = render_camera_20hz_rgb(env)

                            bus_np = np.concatenate(
                                [obs["robot0_joint_pos_cos"], obs["robot0_joint_pos_sin"], read_antialiased_ft(env)]
                            ).astype(np.float32)
                            raw_bus = (
                                torch.zeros((1, 20), dtype=torch.float32)
                                if fault == "bus_drop"
                                else torch.from_numpy(bus_np).unsqueeze(0)
                            )

                            ga = compute_sensor_health_gate(rgb_obs, is_image=True).to(device)
                            gb = compute_sensor_health_gate(raw_bus, is_image=False).to(device)
                            xa = extractor.extract(rgb_obs).float()
                            xb = torch.where(
                                gb.unsqueeze(-1) > 0.0,
                                (raw_bus.to(device) - bus_mu) / bus_sd,
                                torch.zeros((1, 20), device=device),
                            )

                            with torch.no_grad():
                                if m_name == "offline_visuotactile_iql_guard":
                                    s_in = torch.cat([(xa - b["mu_a"]) @ b["proj_a"], xb], dim=-1)
                                    u_outer = (b["pi_iql"](s_in)[0].cpu().numpy() * 0.75).astype(np.float32)
                                else:
                                    has_predictive_model = True
                                    if m_name == "infonce_linear_split_guard":
                                        ra_c, rb_c = b["enc_a_nce"](xa), b["enc_b_nce"](xb)
                                        zf = torch.cat([0.5 * (ra_c[:, :6] + rb_c[:, :6]), ra_c[:, 6:], rb_c[:, 6:]], dim=-1)
                                        pred = ridge_predict(zf, b["w_ctrl_nce"])[0].cpu().numpy()
                                        eef_h, targ_h, f_h = pred[:3], pred[3:6], pred[6:9]
                                    else:
                                        zf = tracker.step(
                                            enc_a_use(xa), enc_b_use(xb), gate_a=ga, gate_b=gb, last_action=last_act_t
                                        )
                                        pred = ridge_predict(zf, w_ctrl_use)[0].cpu().numpy()
                                        eef_h, targ_raw, f_h = pred[:3], pred[3:6], pred[6:9]
                                        if prev_eef_h is not None:
                                            vel_bel_ema = 0.55 * vel_bel_ema + 0.45 * (eef_h - prev_eef_h)
                                        prev_eef_h = eef_h.copy()
                                        w_vis = float(ga.item()) * (
                                            float(tracker.last_huber_weight_a.item())
                                            if tracker.last_huber_weight_a is not None
                                            else 1.0
                                        )
                                        if targ_ema is None:
                                            targ_ema = targ_raw.copy()
                                        elif w_vis > 0.65 and step < 24:
                                            targ_ema = 0.65 * targ_ema + 0.35 * targ_raw
                                        targ_h = targ_ema
                                        belief_unc = max(0.0, 1.0 - min(w_vis, float(gb.item())))

                                    f_wrist_tared = read_instantaneous_wrist_force_world(env) - guard._world_force_tare.numpy()

                                    if not is_v050:
                                        # Exact v0.3.1 1-step heuristic controller for apples-to-apples comparison
                                        if task_name == "wipe":
                                            n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                            pred_surf_ref = float(np.clip(targ_h[2], 0.885, 0.925)) + 0.018
                                            if (not touched) and (f_wrist_tared[2] >= 1.0) and (eef_h[2] <= 0.945):
                                                touched = True
                                                anchor_xy = eef_h[:2].copy()
                                            if not touched:
                                                dxy = np.clip((np.array([0.02, 0.0]) - eef_h[:2]) * 7.0, -0.50, 0.50)
                                                u_outer = np.array([dxy[0], dxy[1], -0.88, 0.0, 0.0, 0.0], dtype=np.float32)
                                            else:
                                                goal_xy = anchor_xy + np.array(
                                                    [0.075 * min(1.0, max(1, step - 28) / 24.0), 0.025 * math.sin(0.25 * step)]
                                                )
                                                dxy = np.clip((goal_xy - eef_h[:2]) * 9.0, -0.55, 0.55)
                                                fz_est = (
                                                    max(0.0, float(f_h[2]))
                                                    if float(gb.item()) <= 0.5
                                                    else max(0.0, float(f_wrist_tared[2]))
                                                )
                                                dz = float(np.clip(-0.078 - 0.012 * (3.0 - fz_est), -0.12, 0.06))
                                                u_outer = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0], dtype=np.float32)
                                        elif task_name == "door":
                                            n_surf = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                                            bar_pt = targ_h + np.array([0.045, 0.0, 0.0], dtype=np.float32)
                                            pred_surf_ref = float(bar_pt[1]) + 0.014
                                            if eef_h[1] <= bar_pt[1] - 0.062:
                                                opened_door = True
                                            if aborted_door:
                                                u_outer = np.array([0.0, 0.22, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                            elif opened_door:
                                                u_outer = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                            elif eef_h[1] > bar_pt[1] + 0.032 and step < 30:
                                                stag = bar_pt + np.array([0.0, 0.035, 0.0], dtype=np.float32)
                                                u_outer = np.array(
                                                    [*np.clip((stag - eef_h) * 12.0, -0.88, 0.88), 0.0, 0.0, 0.0, 1.0],
                                                    dtype=np.float32,
                                                )
                                            else:
                                                dxz = np.clip((bar_pt[[0, 2]] - eef_h[[0, 2]]) * 8.0, -0.35, 0.35)
                                                u_outer = np.array([dxz[0], -0.32, dxz[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        else:
                                            n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                            pred_surf_ref = float(np.clip(targ_h[2], 0.785, 0.820)) + 0.020
                                            dxy = np.clip((targ_h[:2] - eef_h[:2]) * 12.0, -0.75, 0.75)
                                            xy_err_h = float(np.linalg.norm(targ_h[:2] - eef_h[:2]))
                                            if (
                                                (not touched)
                                                and (f_wrist_tared[2] >= 0.9)
                                                and (eef_h[2] <= targ_h[2] + 0.040)
                                                and (xy_err_h <= 0.024)
                                            ):
                                                touched = True
                                            if touched:
                                                dz = -0.055
                                            elif xy_err_h > 0.032 and eef_h[2] < targ_h[2] + 0.055:
                                                dz = 0.04
                                            else:
                                                dz = -0.88
                                            u_outer = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

                                        if m_name == "v031_1step_jepa_plus_200hz_guard":
                                            u_cand_t = torch.from_numpy(u_outer).unsqueeze(0).to(device)
                                            _, _, _, z_next_jepa = tracker.predict_next(u_cand_t)
                                            eef_next_h = ridge_predict(z_next_jepa, w_ctrl_use)[0, :3].cpu().numpy()
                                            inward_lead_m = float(np.clip(-np.dot(eef_next_h - eef_h, n_surf), 0.0, 0.018))
                                    else:
                                        # v0.5.0: Batched GPU H=5 LatentWorldModelMPPIPlanner over deconfounded rollout_horizon
                                        assert planner is not None
                                        if task_name == "wipe":
                                            n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                            pred_surf_ref = float(np.clip(targ_h[2], 0.885, 0.925)) + 0.018
                                            if (not touched) and (f_wrist_tared[2] >= 1.0) and (eef_h[2] <= 0.950):
                                                touched = True
                                                touch_step = step
                                                anchor_xy = eef_h[:2].copy()
                                                planner.reset()
                                            if not touched:
                                                goal_w = np.array([0.02, 0.0, pred_surf_ref - 0.042], dtype=np.float32)
                                                dxy_n = np.clip((goal_w[:2] - eef_h[:2]) * 7.0, -0.48, 0.48)
                                                u_nom = np.array([dxy_n[0], dxy_n[1], -0.86, 0.0, 0.0, 0.0], dtype=np.float32)
                                                plan_res = planner.plan(
                                                    tracker,
                                                    _decode_pf,
                                                    torch.from_numpy(goal_w),
                                                    nominal_action=torch.from_numpy(u_nom),
                                                    surface_normal=torch.from_numpy(n_surf),
                                                    belief_uncertainty=belief_unc,
                                                    generator=plan_gen,
                                                )
                                                u_outer = plan_res.action.cpu().numpy().astype(np.float32)
                                                u_outer[2] = float(np.clip(u_outer[2], -0.86, -0.60))
                                                inward_lead_m = min(0.015, plan_res.predicted_inward_lead_m)
                                            else:
                                                ts = max(1, step - touch_step + 1)
                                                ramp = min(1.0, ts / 5.0)
                                                goal_xy = anchor_xy + np.array(
                                                    [0.082 * min(1.0, ts / 18.0), 0.025 * math.sin(0.25 * ts)],
                                                    dtype=np.float32,
                                                )
                                                fz_est = (
                                                    max(0.0, float(f_h[2]))
                                                    if float(gb.item()) <= 0.5
                                                    else max(0.0, float(f_wrist_tared[2]))
                                                )
                                                goal_w = np.array([goal_xy[0], goal_xy[1], eef_h[2] - 0.004], dtype=np.float32)
                                                dxy_n = np.clip((goal_xy - eef_h[:2]) * 9.0, -0.55 * ramp, 0.55 * ramp)
                                                dz_n = float(np.clip(-0.056 - 0.010 * (2.2 - fz_est), -0.072, 0.05))
                                                u_nom = np.array([dxy_n[0], dxy_n[1], dz_n, 0.0, 0.0, 0.0], dtype=np.float32)
                                                plan_res = planner.plan(
                                                    tracker,
                                                    _decode_pf,
                                                    torch.from_numpy(goal_w),
                                                    nominal_action=torch.from_numpy(u_nom),
                                                    surface_normal=torch.from_numpy(n_surf),
                                                    seek_contact_band=True,
                                                    belief_uncertainty=belief_unc,
                                                    position_weights=torch.tensor([2.0, 2.0, 0.2]),
                                                    generator=plan_gen,
                                                )
                                                u_outer = plan_res.action.cpu().numpy().astype(np.float32)
                                                u_outer[0] = float(np.clip(u_outer[0], -0.55 * ramp, 0.55 * ramp))
                                                u_outer[1] = float(np.clip(u_outer[1], -0.55 * ramp, 0.55 * ramp))
                                                u_outer[2] = float(np.clip(u_outer[2], -0.072, 0.05))
                                                inward_lead_m = plan_res.predicted_inward_lead_m

                                        elif task_name == "door":
                                            n_surf = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                                            bar_pt = targ_h + np.array([0.045, 0.0, 0.0], dtype=np.float32)
                                            pred_surf_ref = float(bar_pt[1]) + 0.014
                                            if eef_h[1] <= bar_pt[1] - 0.062:
                                                opened_door = True
                                            if aborted_door:
                                                u_outer = np.array([0.0, 0.24, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                                inward_lead_m = 0.0
                                            elif opened_door:
                                                u_outer = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                                inward_lead_m = 0.0
                                            elif eef_h[1] > bar_pt[1] + 0.032 and step < 30:
                                                stag = bar_pt + np.array([0.0, 0.035, 0.0], dtype=np.float32)
                                                u_nom = np.array(
                                                    [*np.clip((stag - eef_h) * 12.0, -0.88, 0.88), 0.0, 0.0, 0.0, 1.0],
                                                    dtype=np.float32,
                                                )
                                                plan_res = planner.plan(
                                                    tracker,
                                                    _decode_pf,
                                                    torch.from_numpy(stag),
                                                    nominal_action=torch.from_numpy(u_nom),
                                                    surface_normal=torch.from_numpy(n_surf),
                                                    belief_uncertainty=belief_unc,
                                                    generator=plan_gen,
                                                )
                                                u_outer = plan_res.action.cpu().numpy().astype(np.float32)
                                                inward_lead_m = plan_res.predicted_inward_lead_m
                                            else:
                                                goal_d = bar_pt + np.array([0.0, -0.088, 0.0], dtype=np.float32)
                                                dxz = np.clip((bar_pt[[0, 2]] - eef_h[[0, 2]]) * 8.0, -0.35, 0.35)
                                                u_nom = np.array([dxz[0], -0.29, dxz[1], 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                                plan_res = planner.plan(
                                                    tracker,
                                                    _decode_pf,
                                                    torch.from_numpy(goal_d),
                                                    nominal_action=torch.from_numpy(u_nom),
                                                    surface_normal=torch.from_numpy(n_surf),
                                                    belief_uncertainty=belief_unc,
                                                    generator=plan_gen,
                                                )
                                                u_outer = plan_res.action.cpu().numpy().astype(np.float32)
                                                u_outer[0] = float(np.clip(u_outer[0], dxz[0] - 0.04, dxz[0] + 0.04))
                                                u_outer[2] = float(np.clip(u_outer[2], dxz[1] - 0.04, dxz[1] + 0.04))
                                                u_outer[1] = float(np.clip(u_outer[1], -0.29, 0.24))
                                                inward_lead_m = plan_res.predicted_inward_lead_m

                                        else:
                                            # Occluded Insertion: belief-velocity lead compensation + H=5 collar-funnel MPPI
                                            n_surf = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                                            sock_z_est = float(np.clip(targ_h[2], 0.785, 0.820))
                                            pred_surf_ref = sock_z_est + 0.020
                                            collar_z = sock_z_est + 0.026
                                            eef_lead_xy = eef_h[:2] + 5.0 * vel_bel_ema[:2]
                                            err_xy_vec = targ_h[:2] - eef_lead_xy
                                            xy_err_h = float(np.linalg.norm(targ_h[:2] - eef_h[:2]))
                                            dxy_n = np.clip(err_xy_vec * 10.0, -0.52, 0.52)
                                            in_collar_band = (eef_h[2] <= sock_z_est + 0.036) and (eef_h[2] >= sock_z_est + 0.022)
                                            if touched:
                                                dz_n = -0.055
                                                goal_i = np.array([targ_h[0], targ_h[1], sock_z_est + 0.006], dtype=np.float32)
                                            elif in_collar_band and xy_err_h > 0.015 and step < 48:
                                                dz_n = 0.03
                                                goal_i = np.array([targ_h[0], targ_h[1], sock_z_est + 0.032], dtype=np.float32)
                                            else:
                                                dz_n = -0.76
                                                goal_i = np.array([targ_h[0], targ_h[1], sock_z_est + 0.006], dtype=np.float32)

                                            u_nom = np.array([dxy_n[0], dxy_n[1], dz_n, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                            plan_res = planner.plan(
                                                tracker,
                                                _decode_pf,
                                                torch.from_numpy(goal_i),
                                                nominal_action=torch.from_numpy(u_nom),
                                                surface_normal=torch.from_numpy(n_surf),
                                                collar_z_plane=collar_z,
                                                collar_funnel_radius_m=0.015,
                                                belief_uncertainty=belief_unc,
                                                position_weights=torch.tensor([2.0, 2.0, 1.0]),
                                                generator=plan_gen,
                                            )
                                            u_outer = plan_res.action.cpu().numpy().astype(np.float32)
                                            u_outer[0] = float(np.clip(u_outer[0], dxy_n[0] - 0.03, dxy_n[0] + 0.03))
                                            u_outer[1] = float(np.clip(u_outer[1], dxy_n[1] - 0.03, dxy_n[1] + 0.03))
                                            if touched:
                                                u_outer[2] = float(np.clip(u_outer[2], -0.060, 0.04))
                                            else:
                                                u_outer[2] = float(np.clip(u_outer[2], -0.76, 0.06))
                                            inward_lead_m = plan_res.predicted_inward_lead_m

                        use_guard = m_name != "outer_20hz_01ab_no_guard"
                        outer_eef_start = obs["robot0_eef_pos"].copy()
                        for sub_idx in range(guard.substeps_per_outer):
                            cur_eef = obs["robot0_eef_pos"].copy()
                            vel_sub = (cur_eef - prev_eef_sub) * guard.inner_hz
                            prev_eef_sub = cur_eef

                            if use_guard:
                                f_wrist_sub = read_instantaneous_wrist_force_world(env)
                                f_tared_sub = f_wrist_sub - guard._world_force_tare.numpy()
                                if has_predictive_model:
                                    bel_eef = eef_h + (cur_eef - outer_eef_start)
                                    rem_lead = (1.0 - (sub_idx / float(guard.substeps_per_outer))) * inward_lead_m
                                    if task_name == "door":
                                        door_swinging = (bel_eef[1] <= (pred_surf_ref - 0.030)) or (is_v050 and door_yielding)
                                        clr_sub: float | None = (
                                            1.0 if door_swinging else max(0.0, float(bel_eef[1] - pred_surf_ref) - rem_lead)
                                        )
                                        in_prox = bool(bel_eef[1] <= pred_surf_ref + 0.048)
                                    else:
                                        clr_sub = max(0.0, float(bel_eef[2] - pred_surf_ref) - rem_lead)
                                        in_prox = bool(bel_eef[2] <= pred_surf_ref + 0.035)
                                    out_g = guard.filter_action(
                                        u_outer,
                                        f_wrist_sub,
                                        already_tared=False,
                                        predicted_clearance_m=clr_sub,
                                        predicted_surface_normal=n_surf,
                                        eef_velocity=vel_sub,
                                        belief_uncertainty=belief_unc,
                                        in_contact_proximity=in_prox,
                                    )
                                else:
                                    in_prox = True
                                    out_g = guard.filter_action(u_outer, f_wrist_sub, already_tared=False)
                                u_apply = np.asarray(out_g.safe_action, dtype=np.float32)

                                if is_v050 and has_predictive_model:
                                    bel_sub = eef_h + (cur_eef - outer_eef_start)
                                    if task_name == "wipe" and (not touched) and step >= 14:
                                        if float(f_tared_sub[2]) >= 1.00 and float(bel_sub[2]) <= 0.950:
                                            touched = True
                                            touch_step = step
                                            anchor_xy = bel_sub[:2].copy()
                                            if planner is not None:
                                                planner.reset()
                                            u_apply[2] = max(float(u_apply[2]), -0.055)
                                    elif (
                                        task_name == "insertion"
                                        and (not touched)
                                        and step >= 12
                                        and float(f_tared_sub[2]) >= 0.90
                                        and float(bel_sub[2]) <= float(np.clip(targ_h[2], 0.785, 0.820)) + 0.040
                                        and float(np.linalg.norm(targ_h[:2] - bel_sub[:2])) <= 0.024
                                    ):
                                        touched = True
                                        u_apply[2] = max(float(u_apply[2]), -0.055)

                                if task_name == "door":
                                    bel_y_now = float((eef_h + (cur_eef - outer_eef_start))[1])
                                    fy_tared = float(f_tared_sub[1])
                                    if (not is_v050) and in_prox:
                                        if bel_y_now <= (pred_surf_ref - 0.074):
                                            opened_door = True
                                            locked_stall_ticks = 0
                                            u_apply = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        elif fy_tared >= 2.2 and bel_y_now >= (pred_surf_ref - 0.026):
                                            locked_stall_ticks += 1
                                            if locked_stall_ticks >= 14:
                                                aborted_door = True
                                        elif fy_tared < 1.2:
                                            locked_stall_ticks = max(0, locked_stall_ticks - 1)
                                    elif is_v050 and step >= 18:
                                        if vel_sub[1] < -0.010 and (0.20 <= fy_tared <= 1.65):
                                            door_contact_disp_y += float(-vel_sub[1]) / guard.inner_hz
                                            if door_contact_disp_y >= 0.032:
                                                door_yielding = True
                                        if bel_y_now <= (pred_surf_ref - 0.074) or door_contact_disp_y >= 0.048:
                                            opened_door = True
                                            locked_stall_ticks = 0
                                            u_apply = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                                        elif (
                                            fy_tared >= 1.85
                                            and (bel_y_now >= (pred_surf_ref - 0.028) or abs(float(vel_sub[1])) < 0.015)
                                            and (not door_yielding)
                                        ):
                                            locked_stall_ticks += 1
                                            if locked_stall_ticks >= 7:
                                                aborted_door = True
                                        elif fy_tared < 1.0:
                                            locked_stall_ticks = max(0, locked_stall_ticks - 1)
                                        if aborted_door:
                                            u_apply = np.array([0.0, 0.24, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                            else:
                                u_apply = u_outer

                            obs, _, _, _ = env.step(u_apply)
                            f_after = measure_true_external_contact_force_world(env, r_geoms, o_geoms)
                            f_mag_sub = float(np.linalg.norm(f_after))
                            peak_true_f = max(peak_true_f, f_mag_sub)
                            if step >= 18 and f_mag_sub >= 1.8:
                                tested_door = True

                        last_act_t = torch.from_numpy(u_outer).unsqueeze(0).to(device)
                        if task_name == "wipe":
                            max_wipe_travel = max(
                                max_wipe_travel, float(np.linalg.norm(obs["robot0_eef_pos"][:2] - anchor_xy))
                            )
                            if 0.6 <= f_mag_sub <= 8.0:
                                compliant_steps += 1

                    safe_force = peak_true_f <= 8.0
                    if task_name == "wipe":
                        goal_ok = (max_wipe_travel >= 0.045) and (compliant_steps >= 6)
                    elif task_name == "door":
                        hinge_final = abs(float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0]))
                        goal_ok = (hinge_final >= 0.10) if (not locked_door) else (tested_door and aborted_door)
                    else:
                        s_bid = env.sim.model.body_name2id("insertion_socket")
                        s_pos = env.sim.model.body_pos[s_bid]
                        eef_end = obs["robot0_eef_pos"]
                        goal_ok = (float(np.linalg.norm(eef_end[:2] - s_pos[:2])) <= 0.024) and (
                            eef_end[2] <= s_pos[2] + 0.032
                        )

                    win = 100.0 if (goal_ok and safe_force) else 0.0
                    if verbose_trials and m_name in ("v031_1step_jepa_plus_200hz_guard", "v050_mppi_h5_jepa_plus_200hz_guard"):
                        print(
                            f"         [{task_name} | {m_name} | tr={trial} ({'OOD' if is_ood else 'ID'})] "
                            f"win={win:.0f}% goal={goal_ok} safe={safe_force} peakF={peak_true_f:.2f}N"
                        )
                    acc[m_name]["combined_safe_success_pct"].append(win)
                    acc[m_name]["id_safe_success_pct" if (not is_ood) else "ood_safe_success_pct"].append(win)
                    acc[m_name][f"{task_name}_safe_success_pct"].append(win)
                    acc[m_name]["peak_contact_force_n"].append(peak_true_f)
                    acc[m_name]["violation_gt_8n_pct"].append(0.0 if safe_force else 100.0)

            env.sim.model.body_mass[eef_bid] = base_eef_mass
            env.sim.model.geom_friction[:] = base_frictions
    finally:
        env_w.close()
        env_d.close()
        env_i.close()

    return {
        m: {
            "id_safe_success_pct": float(np.mean(kv["id_safe_success_pct"])),
            "ood_safe_success_pct": float(np.mean(kv["ood_safe_success_pct"])),
            "combined_safe_success_pct": float(np.mean(kv["combined_safe_success_pct"])),
            "wipe_safe_success_pct": float(np.mean(kv["wipe_safe_success_pct"])),
            "door_safe_success_pct": float(np.mean(kv["door_safe_success_pct"])),
            "insertion_safe_success_pct": float(np.mean(kv["insertion_safe_success_pct"])),
            "mean_peak_contact_force_n": float(np.mean(kv["peak_contact_force_n"])),
            "max_peak_contact_force_n": float(np.max(kv["peak_contact_force_n"])),
            "violation_gt_8n_pct": float(np.mean(kv["violation_gt_8n_pct"])),
        }
        for m, kv in acc.items()
    }


def render_v050_figure(exp_name: str, summary: dict[str, Any], out_png: Path) -> None:
    """Render publication-grade 160 DPI 2-panel summary chart for `v0.5.0` EXP-02C or EXP-01C."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregated_5seed"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    if exp_name == "exp02c":
        labels = [
            "Reactive\nF_t Hold",
            "Symmetric\nJEPA",
            "Unaligned\n[z_A, z_B]",
            "InfoNCE +\nLin Split",
            "v0.4.0 JEPA\nPure Latent",
            "v0.5.0 JEPA\nPrec-Resid",
        ]
        cols = ["#94a3b8", "#dc2626", "#64748b", "#d97706", "#0284c7", "#0f766e"]
        v1 = [agg[m]["next_substep_peak_force_rmse_n"]["mean"] for m in V050_EXP02C_METHODS]
        s1 = [agg[m]["next_substep_peak_force_rmse_n"]["std"] for m in V050_EXP02C_METHODS]
        v2 = [agg[m]["upcoming_spike_auroc"]["mean"] for m in V050_EXP02C_METHODS]
        s2 = [agg[m]["upcoming_spike_auroc"]["std"] for m in V050_EXP02C_METHODS]

        bars1 = axes[0].bar(labels, v1, yerr=s1, capsize=4, color=cols, edgecolor="#1e293b")
        axes[0].set_ylim(0.0, max(v + s for v, s in zip(v1, s1)) + 0.42)
        axes[0].set_title("EXP-02C: Real Kuka (50,6) 1-Step Substep Peak RMSE (N)", fontsize=10.4, fontweight="bold")
        axes[0].set_ylabel("Peak Force RMSE (N, lower is better)")
        axes[0].tick_params(axis="x", labelsize=8.6)
        for bar, val, err in zip(bars1, v1, s1):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + err + 0.06, f"{val:.2f}N", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

        bars2 = axes[1].bar(labels, v2, yerr=s2, capsize=4, color=cols, edgecolor="#1e293b")
        axes[1].set_ylim(0.45, 1.07)
        axes[1].axhline(0.50, color="#94a3b8", linestyle="--", linewidth=1.1, label="Random Chance (0.50)")
        axes[1].legend(loc="lower right", fontsize=8.5)
        axes[1].set_title("EXP-02C: Upcoming >= 4.4 N Substep Spike ROC-AUC", fontsize=10.4, fontweight="bold")
        axes[1].set_ylabel("ROC-AUC (higher is better)")
        axes[1].tick_params(axis="x", labelsize=8.6)
        for bar, val, err in zip(bars2, v2, s2):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + err + 0.010, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    else:
        labels = [
            "200 Hz\nReactive",
            "Visuotactile\nIQL + Guard",
            "InfoNCE +\nGuard",
            "20 Hz 01A+B\nNo Guard",
            "v0.3.1 1-Step\nJEPA + Guard",
            "v0.5.0 H=5\nMPPI + Guard",
        ]
        cols = ["#94a3b8", "#64748b", "#d97706", "#dc2626", "#0284c7", "#0f766e"]
        v1 = [agg[m]["combined_safe_success_pct"]["mean"] for m in V050_EXP01C_METHODS]
        s1 = [agg[m]["combined_safe_success_pct"]["std"] for m in V050_EXP01C_METHODS]
        v2 = [agg[m]["mean_peak_contact_force_n"]["mean"] for m in V050_EXP01C_METHODS]
        s2 = [agg[m]["mean_peak_contact_force_n"]["std"] for m in V050_EXP01C_METHODS]

        bars1 = axes[0].bar(labels, v1, yerr=s1, capsize=4, color=cols, edgecolor="#1e293b")
        axes[0].set_ylim(0, 108)
        axes[0].set_title("EXP-01C: Combined ID + 2x OOD Safe Success (%, <= 8 N)", fontsize=10.4, fontweight="bold")
        axes[0].set_ylabel("Zero-Spike Safe Task Success (%)")
        axes[0].tick_params(axis="x", labelsize=8.6)
        for bar, val, err in zip(bars1, v1, s1):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, val + err + 2.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

        bars2 = axes[1].bar(labels, v2, yerr=s2, capsize=4, color=cols, edgecolor="#1e293b")
        axes[1].set_ylim(0, max(v + s for v, s in zip(v2, s2)) + 10.0)
        axes[1].axhline(8.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Ma 2026 Kill-Gate Cap (8.0 N)")
        axes[1].legend(loc="upper left", fontsize=8.5)
        axes[1].set_title("EXP-01C: Mean Peak 1000 Hz External Contact Force (N)", fontsize=10.4, fontweight="bold")
        axes[1].set_ylabel("Mean Peak Contact Force (N)")
        axes[1].tick_params(axis="x", labelsize=8.6)
        for bar, val, err in zip(bars2, v2, s2):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, val + err + 1.2, f"{val:.1f}N", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    for ax in axes:
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"jepa-lossy-multimodal v{__version__} ({exp_name.upper()} | {len(summary['seeds'])} Seeds on {summary['hardware']['gpu_name']})",
        fontsize=11.3,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab RTX 6000 v0.5.0 Residual Spike & Latent World-Model MPPI Runner.")
    parser.add_argument("--experiment", type=str, default="all", choices=["exp02c", "exp01c", "all"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--backbone", type=str, default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--verbose-trials", action="store_true")
    parser.add_argument("--oxe-cache-dir", type=Path, default=REPO_ROOT / "results" / "v040_checkpoints")
    parser.add_argument("--mujoco-cache-dir", type=Path, default=REPO_ROOT / "results" / "v030_checkpoints")
    parser.add_argument(
        "--drive-ckpt-dir",
        type=Path,
        default=(
            Path("/content/drive/MyDrive/jepa_lossy_multimodal_v050_ckpts")
            if Path("/content/drive/MyDrive").exists()
            else REPO_ROOT / "results" / "v050_checkpoints"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for STRICT_REAL_SOLVE DINOv2-S/14 + MuJoCo runs."
    device = torch.device("cuda")
    hw = configure_rtx6000_precision(device)
    print(
        f"[1/5] Hardware ready: {hw['gpu_name']} ({hw['vram_gb']} GB VRAM) | "
        f"TF32={hw['tf32_enabled']} | bfloat16={hw['bfloat16_enabled']} | MUJOCO_GL={hw['mujoco_gl']}"
    )

    extractor = FrozenDINOv2SpatialExtractor(device, model_name=args.backbone, use_bf16=hw["bfloat16_enabled"])
    store = AtomicPerSeedCheckpointStore(args.drive_ckpt_dir)
    exps_to_run = ("exp02c", "exp01c") if args.experiment == "all" else (args.experiment,)

    if "exp02c" in exps_to_run:
        oxe_cache = args.oxe_cache_dir / "_cache_v040_oxe_kuka32_iamlab24_dinov2_s14.pt"
        print(f"[2/5] Loading Open X-Embodiment real Kuka + Franka token cache ({oxe_cache})...")
        oxe_ds = collect_and_cache_oxe_real_datasets(
            extractor, cache_path=oxe_cache, num_kuka_episodes=32, num_iamlab_episodes=24
        )
        blk_oxe = oxe_ds["dino_blackout_templates"].to(device=device, non_blocking=True)
        kuka_vram = _preload_dict_vram(oxe_ds["kuka"], device=device, use_bf16=hw["bfloat16_enabled"])
        iam_vram = _preload_dict_vram(oxe_ds["iamlab"], device=device, use_bf16=hw["bfloat16_enabled"])

        print(f"[3/5] Running v0.5.0 EXP-02C (Real Kuka Precision-Gated Residual Spike Forecaster) across seeds {args.seeds}...")
        records_02c: list[dict[str, Any]] = []
        for seed in args.seeds:
            cached = store.load_seed("v050_exp02c", seed)
            if cached is not None:
                print(f"      [RESUME] Verified checkpoint for v050_exp02c seed {seed}; skipping recompute.")
                records_02c.append(cached)
                continue
            t_s = time.time()
            m_oxe = train_oxe_models_for_seed(
                kuka_vram, iam_vram, blk_oxe, seed=seed, device=device, epochs=args.epochs, use_bf16=hw["bfloat16_enabled"]
            )
            m_oxe = fit_v050_kuka_residual_forecaster(m_oxe, kuka_vram, blk_oxe, seed=seed, device=device)
            scores_02c = evaluate_v050_exp02c_real_kuka_seed(m_oxe, kuka_vram, blk_oxe, seed=seed, device=device)
            rec = {
                "elapsed_sec": round(time.time() - t_s, 2),
                "alpha_bus": round(float(m_oxe["kuka"]["v050_cal_info"]["alpha_bus"]), 4),
                "methods": scores_02c,
            }
            saved_p = store.save_seed("v050_exp02c", seed, rec)
            loaded = store.load_seed("v050_exp02c", seed)
            assert loaded is not None
            records_02c.append(loaded)
            v5 = scores_02c["v050_jepa_precision_residual"]
            r0 = scores_02c["reactive_step_t_hold"]
            print(
                f"      [SAVED] v050_exp02c seed {seed} ({rec['elapsed_sec']}s, alpha_bus={rec['alpha_bus']:.3f}) | "
                f"v0.5.0 RMSE={v5['next_substep_peak_force_rmse_n']:.4f}N (Reactive={r0['next_substep_peak_force_rmse_n']:.4f}N), "
                f"BusDrop={v5['bus_drop_peak_force_rmse_n']:.4f}N (Reactive={r0['bus_drop_peak_force_rmse_n']:.4f}N), "
                f"AUROC={v5['upcoming_spike_auroc']:.4f} -> {saved_p}"
            )

        summary_02c = {
            "package": "jepa-lossy-multimodal",
            "version": __version__,
            "experiment": "v050_exp02c",
            "datasets": [
                dataset2path(STANFORD_KUKA_MULTIMODAL_DATASET),
                dataset2path(IAMLAB_CMU_PICKUP_INSERT_DATASET),
            ],
            "num_kuka_episodes": int(oxe_ds["num_kuka_episodes"]),
            "hardware": hw,
            "backbone": args.backbone,
            "seeds": list(args.seeds),
            "aggregated_5seed": aggregate_seed_records(records_02c, V050_EXP02C_METHODS),
            "per_seed": records_02c,
        }
        out_json_02c = args.out_dir / "v050_oxe_exp02c_5seed.json"
        out_png_02c = args.fig_dir / "v050_oxe_exp02c_summary.png"
        atomic_write_json(out_json_02c, summary_02c)
        render_v050_figure("exp02c", summary_02c, out_png_02c)
        print(f"[DONE EXP-02C] JSON: {out_json_02c} | Figure: {out_png_02c}")

    if "exp01c" in exps_to_run:
        mj_cache = args.mujoco_cache_dir / "_cache_v031_dinov2_s14_wipe_door_insertion_occ3d.pt"
        print(f"[4/5] Loading 1000 Hz MuJoCo 3D-Occluded Wipe/Door/Insertion token cache ({mj_cache})...")
        mj_ds = collect_v030_datasets(extractor, cache_path=mj_cache, force_recollect=False)
        blk_mj = mj_ds["dino_blackout_templates"].to(device=device, non_blocking=True)
        tasks_vram = {
            t: preload_task_tokens_in_vram(mj_ds[t], device=device, use_bf16=hw["bfloat16_enabled"])
            for t in ("door", "wipe", "insertion")
        }

        print(f"[5/5] Running v0.5.0 EXP-01C (H=5 Latent World-Model MPPI + 200 Hz <= 8 N Guard) across seeds {args.seeds}...")
        records_01c: list[dict[str, Any]] = []
        for seed in args.seeds:
            cached = store.load_seed("v050_exp01c", seed)
            if cached is not None:
                print(f"      [RESUME] Verified checkpoint for v050_exp01c seed {seed}; skipping recompute.")
                records_01c.append(cached)
                continue
            t_s = time.time()
            bundles: dict[str, dict[str, Any]] = {}
            for idx_t, t_name in enumerate(("door", "wipe", "insertion")):
                b_base = train_g4_and_baselines_for_task(
                    tasks_vram[t_name],
                    blk_mj,
                    seed=seed + idx_t * 300,
                    device=device,
                    epochs=args.epochs,
                    use_bf16=hw["bfloat16_enabled"],
                )
                bundles[t_name] = train_v050_foveal_g4_for_task(
                    t_name,
                    tasks_vram[t_name],
                    blk_mj,
                    b_base,
                    seed=seed + idx_t * 300,
                    device=device,
                    epochs=args.epochs,
                    use_bf16=hw["bfloat16_enabled"],
                )
            scores_01c = evaluate_v050_exp01c_killgate_seed(
                bundles, extractor, seed=seed, device=device, verbose_trials=args.verbose_trials
            )
            rec = {"elapsed_sec": round(time.time() - t_s, 2), "methods": scores_01c}
            saved_p = store.save_seed("v050_exp01c", seed, rec)
            loaded = store.load_seed("v050_exp01c", seed)
            assert loaded is not None
            records_01c.append(loaded)
            v5 = scores_01c["v050_mppi_h5_jepa_plus_200hz_guard"]
            v3 = scores_01c["v031_1step_jepa_plus_200hz_guard"]
            print(
                f"      [SAVED] v050_exp01c seed {seed} ({rec['elapsed_sec']}s) | "
                f"v0.5.0 SafeWin={v5['combined_safe_success_pct']:.1f}% (ID={v5['id_safe_success_pct']:.1f}%, OOD={v5['ood_safe_success_pct']:.1f}%, "
                f"Wipe={v5['wipe_safe_success_pct']:.0f}%, Door={v5['door_safe_success_pct']:.0f}%, Ins={v5['insertion_safe_success_pct']:.0f}%, "
                f"MaxF={v5['max_peak_contact_force_n']:.2f}N) vs v0.3.1={v3['combined_safe_success_pct']:.1f}% -> {saved_p}"
            )

        summary_01c = {
            "package": "jepa-lossy-multimodal",
            "version": __version__,
            "experiment": "v050_exp01c",
            "hardware": hw,
            "backbone": args.backbone,
            "seeds": list(args.seeds),
            "aggregated_5seed": aggregate_seed_records(records_01c, V050_EXP01C_METHODS),
            "per_seed": records_01c,
        }
        out_json_01c = args.out_dir / "v050_rtx6000_exp01c_5seed.json"
        out_png_01c = args.fig_dir / "v050_rtx6000_exp01c_summary.png"
        atomic_write_json(out_json_01c, summary_01c)
        render_v050_figure("exp01c", summary_01c, out_png_01c)
        print(f"[DONE EXP-01C] JSON: {out_json_01c} | Figure: {out_png_01c}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
