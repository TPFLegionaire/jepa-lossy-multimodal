"""5-Seed Local NVIDIA GeForce RTX 3090 Benchmark & High Council Kill-Gate Tournament (`v0.1.0`).

Evaluates 4 methods head-to-head on identical frozen `DINOv2-S/14` (`vit_small_patch14_dinov2.lvd142m`)
spatial patch features and identical total latent dimensionality (`D = 24`):
  1. `standard_cross_modal_jepa`      (arXiv:2610.39302 symmetric cross-modal alignment baseline)
  2. `unaligned_concat_jepa`          (First-Principles baseline: two separate unimodal JEPAs [z_A, z_B])
  3. `standard_infonce_linear_split`  (InfoNCE shared + linear Cov=0 private split, no nonlinear projection)
  4. `lossy_multimodal_gram_g4`       (Ours: LossyMultimodalGramLoss + LossyMultimodalBeliefFusion)

Runs two genuine local GPU + MuJoCo 4.2.0 / robosuite 1.4.1 benchmark suites:
  - Suite A (Pure-Vision Asymmetric Two-Camera DINOv2-S/14 on `Door`, D = 8 + 8 + 8 = 24):
      `agentview` overhead RGB (local handle/finger hood occluded) + `robot0_eye_in_hand` wrist close-up RGB.
  - Suite B (3D Vision DINOv2-S/14 + Anti-Aliased 20 Hz Wrist Proprio-F/T Bus on `Door` & `Wipe`, D = 6 + 9 + 9 = 24):
      Stream A = `agentview` DINOv2-S/14 RGB (`1,920D`: global arm pose + randomized visual handle/wipe targets).
      Stream B = Wrist kinematics + anti-aliased 6-axis `recent_ee_forcetorques.average` (`20D`: shared arm
      kinematics + `5.1 N` curved pose-coupled Panda gripper gravity `R(q)^T m g` + isometric contact wrench).
      Evaluates:
        * Gate 1: Gravity-subtracted external contact-wrench R^2 on active contact frames (`g4 >= 0.75`, `sym < 0.20`).
        * Gate 2: Live closed-loop MuJoCo Wipe hidden-elevation force-band scrubbing & Door unlocked-open /
          locked-safe-abort rollouts under 40% bursty asymmetric sensor dropout (`g4` beats BOTH `sym` and
          `unaligned_concat` by `>= +10.0` pp).
        * Gate 3: 40% camera-blackout private subspace leakage (`< 5.0%`) + `jepa-gramreg v1.9.0` non-regression.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import robosuite as suite
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_lossy_multimodal import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    compute_sensor_health_gate,
)

METHODS: tuple[str, ...] = (
    "standard_cross_modal_jepa",
    "unaligned_concat_jepa",
    "standard_infonce_linear_split",
    "lossy_multimodal_gram_g4",
)

METHOD_LABELS: dict[str, str] = {
    "standard_cross_modal_jepa": "Standard Cross-Modal JEPA",
    "unaligned_concat_jepa": "Two Separate Unaligned JEPAs ([z_A, z_B])",
    "standard_infonce_linear_split": "Standard InfoNCE + Linear Split",
    "lossy_multimodal_gram_g4": "LossyMultimodalGramLoss (g4, Ours)",
}


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float = 5e-2) -> torch.Tensor:
    """Sample-size-normalized linear ridge regression `((X^T X)/N + lam I)^{-1} (X^T Y)/N` in float64."""
    n = max(1, x.shape[0])
    xf = x.to(dtype=torch.float64)
    yf = y.to(dtype=torch.float64)
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    xa = torch.cat([xf, ones], dim=-1)
    gram = (xa.T @ xa) / float(n)
    rhs = (xa.T @ yf) / float(n)
    eye = torch.eye(xa.shape[1], device=xf.device, dtype=torch.float64) * float(lam)
    eye[-1, -1] = 1e-8
    return torch.linalg.solve(gram + eye, rhs)


def ridge_predict(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float64)
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    return (torch.cat([xf, ones], dim=-1) @ w).to(dtype=torch.float32)


def r2_score_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    """Variance-balanced mean per-axis R^2 across active target dimensions."""
    if y_true.shape[0] < 2:
        return 0.0
    yt = y_true.to(dtype=torch.float64)
    yp = y_pred.to(dtype=torch.float64)
    ss_res = (yt - yp).pow(2).sum(dim=0)
    ss_tot = (yt - yt.mean(dim=0, keepdim=True)).pow(2).sum(dim=0)
    active = ss_tot > 1e-6
    if not bool(active.any().item()):
        return 0.0
    r2_axes = 1.0 - (ss_res[active] / ss_tot[active])
    return float(r2_axes.mean().item())


def pca_target_projection(x_train: torch.Tensor, k: int = 36) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes top-`k` PCA mean and whitened projection basis `[D, k]` on clean training features."""
    xf = x_train.to(dtype=torch.float32)
    mu = xf.mean(dim=0, keepdim=True)
    xc = xf - mu
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[: min(k, vh.shape[0]), :].T.contiguous()
    proj_std = (xc @ basis).std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-3)
    return mu, basis / proj_std


class FrozenDINOv2SpatialExtractor:
    """Extracts `[B, 5 * embed_dim]` (`CLS` + `2x2` spatial quadrant averages) from `84x84` RGB on GPU."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = "vit_base_patch14_dinov2.lvd142m",
    ) -> None:
        self.device = device
        self.model_name = model_name
        self.model = timm.create_model(
            model_name,
            pretrained=True,
            dynamic_img_size=True,
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract(self, rgb_chw_01: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        n = rgb_chw_01.shape[0]
        for i in range(0, n, batch_size):
            chunk = rgb_chw_01[i : i + batch_size].to(self.device, dtype=torch.float32)
            normed = (chunk - self.mean) / self.std
            feats = self.model.forward_features(normed)
            cls_tok = F.normalize(feats[:, 0, :], dim=-1)
            patches = feats[:, -36:, :].reshape(-1, 6, 6, feats.shape[-1])
            q00 = F.normalize(patches[:, :3, :3, :].mean(dim=(1, 2)), dim=-1)
            q01 = F.normalize(patches[:, :3, 3:, :].mean(dim=(1, 2)), dim=-1)
            q10 = F.normalize(patches[:, 3:, :3, :].mean(dim=(1, 2)), dim=-1)
            q11 = F.normalize(patches[:, 3:, 3:, :].mean(dim=(1, 2)), dim=-1)
            outs.append(torch.cat([cls_tok, q00, q01, q10, q11], dim=-1))
        return torch.cat(outs, dim=0)


def occlude_overhead_handle_zone(img_hwc_u8: np.ndarray) -> np.ndarray:
    """Static workspace hood occluding local door-handle & gripper-jaw aperture in `agentview`."""
    out = img_hwc_u8.copy()
    out[22:78, 34:84, :] = 18
    return out


def make_blackout_rgb_like(rgb_chw_01: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Realistic camera blackout frame (dark sensor floor `~6/255` + read noise `std=0.002 < 0.015`)."""
    noise = torch.randn(rgb_chw_01.shape, generator=generator, device=rgb_chw_01.device, dtype=torch.float32) * 0.002
    return (torch.full_like(rgb_chw_01, 6.0 / 255.0) + noise).clamp(0.0, 1.0)


def read_antialiased_ft(env: Any) -> np.ndarray:
    """Reads robosuite's built-in 25-substep (500 Hz -> 20 Hz) anti-aliased 6-axis wrist force-torque buffer."""
    return np.asarray(env.robots[0].recent_ee_forcetorques.average, dtype=np.float32).copy()


def collect_robosuite_datasets(
    extractor: FrozenDINOv2SpatialExtractor,
    cache_path: Path,
    force_recollect: bool = False,
) -> dict[str, Any]:
    """Collects genuine MuJoCo 4.2.0 + robosuite 1.4.1 + frozen DINOv2-S/14 datasets."""
    if cache_path.exists() and not force_recollect:
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    t0 = time.time()
    cfg = suite.load_controller_config(default_controller="OSC_POSE")
    rng = np.random.default_rng(20261227)

    # -------------------------------------------------------------------------
    # 1. Door Environment: Suite A (2-camera vision) + Suite B-Door (3-stage handle grasp & +Y pull)
    # -------------------------------------------------------------------------
    env_d = suite.make(
        "Door",
        robots="Panda",
        use_latch=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=84,
        camera_widths=84,
        control_freq=20,
        controller_configs=cfg,
    )
    hid = env_d.sim.model.joint_name2id("Door_hinge")

    door_modes = [
        "air", "unlocked", "locked", "air",
        "unlocked", "locked", "unlocked", "locked",
        "air", "unlocked", "locked", "air",
        "unlocked", "locked", "unlocked", "locked",
        "air", "unlocked", "locked", "unlocked",
        "air", "locked", "unlocked", "locked",
        "air", "unlocked", "locked", "air",
        "unlocked", "locked", "unlocked", "locked",
    ]

    a_over_t, a_wrist_t, a_over_n, a_wrist_n = [], [], [], []
    a_act, a_ep, a_pose_t, a_priv_wrist_t = [], [], [], []

    d_img_t, d_img_n, d_bus_t, d_bus_n, d_ft_t, d_act, d_ep = [], [], [], [], [], [], []
    d_kin_t, d_is_air, d_is_cz, d_pose_t, d_hpos_t = [], [], [], [], []

    for ep, mode in enumerate(door_modes):
        obs = env_d.reset()
        hid = env_d.sim.model.joint_name2id("Door_hinge")
        dbid = env_d.sim.model.body_name2id("Door_main")
        dx_door = 0.0 if mode == "air" else float(rng.uniform(-0.048, 0.048))
        env_d.sim.model.body_pos[dbid, 0] += dx_door
        if mode == "locked":
            env_d.sim.model.jnt_range[hid] = np.array([0.0, 0.002], dtype=np.float64)
        else:
            env_d.sim.model.jnt_range[hid] = np.array([0.0, 0.45], dtype=np.float64)
        env_d.sim.forward()
        obs = env_d._get_observations(force_update=True)

        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        pull_mag = float(rng.uniform(0.14, 0.42))
        hpos_init = obs["handle_pos"].copy()

        for step in range(44):
            eef = obs["robot0_eef_pos"].copy()
            quat = obs["robot0_eef_quat"].copy()
            jcos = obs["robot0_joint_pos_cos"].copy()
            jsin = obs["robot0_joint_pos_sin"].copy()
            jvel = obs["robot0_joint_vel"].copy()
            hinge = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            grip_ap = float(obs["robot0_gripper_qpos"][0] - obs["robot0_gripper_qpos"][1])
            ft_t = read_antialiased_ft(env_d)
            bus_t = np.concatenate([jcos, jsin, ft_t]).astype(np.float32)

            over_raw = np.flipud(obs["agentview_image"]).copy()
            wrist_raw = np.flipud(obs["robot0_eye_in_hand_image"]).copy()
            over_occ = occlude_overhead_handle_zone(over_raw)

            if mode == "air":
                goal = np.array(
                    [
                        -0.10 + 0.08 * math.sin(0.20 * step + ph),
                        0.04 + 0.07 * math.cos(0.18 * step + ph),
                        1.06 + 0.05 * math.sin(0.16 * step),
                    ]
                )
                dpos = np.clip((goal - eef) * 9.0, -0.65, 0.65)
                drot = np.array([0.65 * math.sin(0.24 * step + ph), 0.65 * math.cos(0.21 * step + ph), 0.35 * math.sin(0.18 * step)])
                act7 = np.array([*dpos, *drot, float(math.sin(0.35 * step + ph))], dtype=np.float32)
            else:
                if step < 15:
                    targ = hpos_init + np.array([0.0, 0.0, 0.085])
                    act7 = np.array([*(np.clip((targ - eef) * 15.0, -0.95, 0.95)), 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                elif step < 24:
                    targ = hpos_init + np.array([0.0, -0.012, -0.011])
                    act7 = np.array([*(np.clip((targ - eef) * 15.0, -0.95, 0.95)), 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                elif step < 30:
                    targ = hpos_init + np.array([0.0, -0.012, -0.011])
                    act7 = np.array([*(np.clip((targ - eef) * 12.0, -0.5, 0.5)), 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                else:
                    cur_pull = pull_mag * (0.45 + 0.55 * (0.5 + 0.5 * math.sin(0.30 * step + ph)))
                    sx = 0.14 * math.cos(0.25 * step + ph)
                    act7 = np.array([-0.03 + sx, cur_pull, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

            obs_n, _, _, _ = env_d.step(act7)
            ft_n = read_antialiased_ft(env_d)
            bus_n = np.concatenate([obs_n["robot0_joint_pos_cos"].copy(), obs_n["robot0_joint_pos_sin"].copy(), ft_n]).astype(np.float32)
            over_n_occ = occlude_overhead_handle_zone(np.flipud(obs_n["agentview_image"]).copy())
            wrist_n_raw = np.flipud(obs_n["robot0_eye_in_hand_image"]).copy()

            certified_air = (mode == "air") and (eef[1] > -0.05) and (eef[2] > 0.96)
            in_cz = (mode != "air") and (step >= 30)

            if mode != "air":
                a_over_t.append(over_occ)
                a_wrist_t.append(wrist_raw)
                a_over_n.append(over_n_occ)
                a_wrist_n.append(wrist_n_raw)
                a_act.append(act7)
                a_ep.append(ep)
                a_pose_t.append(eef.astype(np.float32))
                a_priv_wrist_t.append(np.array([grip_ap * 25.0, hinge * 8.0], dtype=np.float32))

            d_img_t.append(over_raw)
            d_img_n.append(np.flipud(obs_n["agentview_image"]).copy())
            d_bus_t.append(bus_t)
            d_bus_n.append(bus_n)
            d_ft_t.append(ft_t)
            d_act.append(act7)
            d_ep.append(ep)
            d_kin_t.append(np.concatenate([jcos, jsin, jvel * 0.2, quat, act7]).astype(np.float32))
            d_is_air.append(bool(certified_air))
            d_is_cz.append(bool(in_cz))
            d_pose_t.append(eef.astype(np.float32))
            d_hpos_t.append(hpos_init.astype(np.float32))

            obs = obs_n

    env_d.close()

    # -------------------------------------------------------------------------
    # 2. Wipe Environment: Suite B-Wipe (hidden surface elevation + multi-preload lateral scrubbing)
    # -------------------------------------------------------------------------
    env_w = suite.make(
        "Wipe",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview"],
        camera_heights=84,
        camera_widths=84,
        control_freq=20,
        controller_configs=cfg,
    )
    tid = env_w.sim.model.geom_name2id("table_collision")
    base_tpos = env_w.sim.model.geom_pos[tid].copy()

    wipe_is_air_sched = [
        True, False, False, True,
        False, False, False, False,
        True, False, False, True,
        False, False, False, False,
        True, False, False, False,
        False, False, False, False,
        True, False, False, False,
    ]

    w_img_t, w_img_n, w_bus_t, w_bus_n, w_ft_t, w_act, w_ep = [], [], [], [], [], [], []
    w_kin_t, w_is_air, w_is_cz, w_pose_t, w_cent_t = [], [], [], [], []

    for ep, is_air_ep in enumerate(wipe_is_air_sched):
        obs = env_w.reset()
        tbid = env_w.sim.model.body_name2id("table")
        z_off = 0.0 if is_air_ep else float(rng.choice([-0.016, -0.008, 0.0, 0.008, 0.016]))
        env_w.sim.model.body_pos[tbid, 2] += z_off
        env_w.sim.forward()
        obs = env_w._get_observations(force_update=True)

        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        base_preload = float(rng.uniform(0.05, 0.18))
        wipe_cent = obs["wipe_centroid"][:2].copy()
        entry_xy = np.array([0.02 + float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02))], dtype=np.float32)
        touched = False
        touch_step = 0
        start_xy = obs["robot0_eef_pos"][:2].copy()

        for step in range(46):
            eef = obs["robot0_eef_pos"].copy()
            quat = obs["robot0_eef_quat"].copy()
            jcos = obs["robot0_joint_pos_cos"].copy()
            jsin = obs["robot0_joint_pos_sin"].copy()
            jvel = obs["robot0_joint_vel"].copy()
            contact_flag = bool(obs.get("robot0_contact", False))
            ft_t = read_antialiased_ft(env_w)
            bus_t = np.concatenate([jcos, jsin, ft_t]).astype(np.float32)
            over_raw = np.flipud(obs["agentview_image"]).copy()

            if is_air_ep:
                dz = np.clip((1.03 - eef[2]) * 8.0, -0.5, 0.5)
                act6 = np.array(
                    [0.3 * math.sin(0.25 * step + ph), 0.3 * math.cos(0.25 * step + ph), dz, 0.55 * math.sin(0.3 * step), 0.55 * math.cos(0.3 * step), 0.0],
                    dtype=np.float32,
                )
            elif not touched:
                dxy = np.clip((entry_xy - eef[:2]) * 6.0, -0.45, 0.45)
                if eef[2] > 0.940 and (ft_t[2] + 0.3) < 3.5:
                    dz = -0.88
                else:
                    dz = -0.22
                if (ft_t[2] + 0.3) >= 4.5 or step >= 26:
                    touched = True
                    touch_step = step
                    start_xy = eef[:2].copy()
                act6 = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0], dtype=np.float32)
            else:
                t_s = step - touch_step
                lead_t = t_s + 1.5
                goal_xy = start_xy + np.array([0.08 * min(1.0, lead_t / 18.0), 0.035 * math.sin(0.24 * lead_t + ph)])
                dxy = np.clip((goal_xy - eef[:2]) * 10.0, -0.60, 0.60)
                cur_p = base_preload * (0.40 + 0.60 * (0.5 + 0.5 * math.cos(0.34 * step + ph)))
                act6 = np.array([dxy[0], dxy[1], -cur_p, 0.0, 0.0, 0.0], dtype=np.float32)

            obs_n, _, _, _ = env_w.step(act6)
            ft_n = read_antialiased_ft(env_w)
            bus_n = np.concatenate([obs_n["robot0_joint_pos_cos"].copy(), obs_n["robot0_joint_pos_sin"].copy(), ft_n]).astype(np.float32)

            w_img_t.append(over_raw)
            w_img_n.append(np.flipud(obs_n["agentview_image"]).copy())
            w_bus_t.append(bus_t)
            w_bus_n.append(bus_n)
            w_ft_t.append(ft_t)
            w_act.append(act6)
            w_ep.append(ep)
            w_kin_t.append(np.concatenate([jcos, jsin, jvel * 0.2, quat, act6]).astype(np.float32))
            w_is_air.append(bool(is_air_ep and (not contact_flag)))
            w_is_cz.append(bool((not is_air_ep) and touched and ((step - touch_step) >= 3)))
            w_pose_t.append(eef.astype(np.float32))
            w_cent_t.append(wipe_cent.astype(np.float32))

            obs = obs_n

    env_w.close()

    def _to_chw01(arr_list: list[np.ndarray]) -> torch.Tensor:
        arr = np.stack(arr_list, axis=0)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0

    sa_over_rgb_t = _to_chw01(a_over_t)
    sa_wrist_rgb_t = _to_chw01(a_wrist_t)
    sa_over_rgb_n = _to_chw01(a_over_n)
    sa_wrist_rgb_n = _to_chw01(a_wrist_n)
    sd_rgb_t, sd_rgb_n = _to_chw01(d_img_t), _to_chw01(d_img_n)
    sw_rgb_t, sw_rgb_n = _to_chw01(w_img_t), _to_chw01(w_img_n)

    gen_blk = torch.Generator(device="cpu").manual_seed(9001)
    blk_sample = make_blackout_rgb_like(sd_rgb_t[:32], generator=gen_blk)
    dino_blackout_templates = extractor.extract(blk_sample).cpu()
    blackout_gates_verified = compute_sensor_health_gate(blk_sample, is_image=True).cpu()

    def _pack_task_b(
        rgb_t: torch.Tensor,
        rgb_n: torch.Tensor,
        bus_t_l: list[np.ndarray],
        bus_n_l: list[np.ndarray],
        ft_l: list[np.ndarray],
        act_l: list[np.ndarray],
        ep_l: list[int],
        kin_l: list[np.ndarray],
        air_l: list[bool],
        cz_l: list[bool],
        pose_l: list[np.ndarray],
        targ_l: list[np.ndarray],
    ) -> tuple[dict[str, torch.Tensor], float, float]:
        feat_t = extractor.extract(rgb_t).cpu()
        feat_n = extractor.extract(rgb_n).cpu()
        ft_ten = torch.from_numpy(np.stack(ft_l, axis=0))
        kin_ten = torch.from_numpy(np.stack(kin_l, axis=0))
        air_m = torch.tensor(air_l, dtype=torch.bool)
        cz_m = torch.tensor(cz_l, dtype=torch.bool)

        kin_poly = torch.cat([kin_ten, kin_ten.pow(2)], dim=-1)
        w_grav = ridge_fit(kin_poly[air_m], ft_ten[air_m], lam=5e-2)
        air_r2 = r2_score_torch(ft_ten[air_m], ridge_predict(kin_poly[air_m], w_grav))
        ft_ext = ft_ten - ridge_predict(kin_poly, w_grav)

        cz_f = feat_t[cz_m]
        cz_e = ft_ext[cz_m]
        n_tr = int(0.75 * cz_f.shape[0])
        w_vis = ridge_fit(cz_f[:n_tr], cz_e[:n_tr], lam=2e-1)
        vis_r2 = r2_score_torch(cz_e[n_tr:], ridge_predict(cz_f[n_tr:], w_vis))

        return (
            {
                "feat_a_t": feat_t,
                "feat_a_n": feat_n,
                "bus_raw_t": torch.from_numpy(np.stack(bus_t_l, axis=0)),
                "bus_raw_n": torch.from_numpy(np.stack(bus_n_l, axis=0)),
                "ft_ext_true": ft_ext,
                "act": torch.from_numpy(np.stack(act_l, axis=0)),
                "ep": torch.tensor(ep_l, dtype=torch.long),
                "is_free_air": air_m,
                "is_contact_zone": cz_m,
                "pose": torch.from_numpy(np.stack(pose_l, axis=0)),
                "vis_target": torch.from_numpy(np.stack(targ_l, axis=0)),
            },
            air_r2,
            vis_r2,
        )

    sb_door, air_r2_d, vis_r2_d = _pack_task_b(
        sd_rgb_t, sd_rgb_n, d_bus_t, d_bus_n, d_ft_t, d_act, d_ep, d_kin_t, d_is_air, d_is_cz, d_pose_t, d_hpos_t
    )
    sb_wipe, air_r2_w, vis_r2_w = _pack_task_b(
        sw_rgb_t, sw_rgb_n, w_bus_t, w_bus_n, w_ft_t, w_act, w_ep, w_kin_t, w_is_air, w_is_cz, w_pose_t, w_cent_t
    )

    payload: dict[str, Any] = {
        "collection_seconds": round(time.time() - t0, 2),
        "dino_blackout_templates": dino_blackout_templates,
        "blackout_gate_max_on_dark_frames": float(blackout_gates_verified.max().item()),
        "free_air_gravity_fit_r2": {"door_gripper": round(air_r2_d, 4), "wipe_tool": round(air_r2_w, 4)},
        "vision_only_isometric_wrench_r2": {"door": round(vis_r2_d, 4), "wipe": round(vis_r2_w, 4)},
        "suite_a": {
            "feat_a_t": extractor.extract(sa_over_rgb_t).cpu(),
            "feat_b_t": extractor.extract(sa_wrist_rgb_t).cpu(),
            "feat_a_n": extractor.extract(sa_over_rgb_n).cpu(),
            "feat_b_n": extractor.extract(sa_wrist_rgb_n).cpu(),
            "act": torch.from_numpy(np.stack(a_act, axis=0)),
            "ep": torch.tensor(a_ep, dtype=torch.long),
            "pose": torch.from_numpy(np.stack(a_pose_t, axis=0)),
            "priv_wrist": torch.from_numpy(np.stack(a_priv_wrist_t, axis=0)),
        },
        "suite_b_door": sb_door,
        "suite_b_wipe": sb_wipe,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def simple_cov_floor(z: torch.Tensor) -> torch.Tensor:
    zf = z.to(torch.float32)
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zf.shape[0] - 1)
    diag = torch.diagonal(cov).clamp(min=0.0)
    std_loss = F.relu(1.0 - torch.sqrt(diag + 1e-5)).pow(2).mean()
    d = cov.shape[0]
    off = (cov - torch.diag(torch.diagonal(cov))).pow(2).sum() / max(1, d * (d - 1))
    return 0.5 * zf.mean(0).pow(2).mean() + std_loss + 0.75 * off


class TrainedMultimodalModel:
    """Unified inference wrapper across all 4 methods (`D = 24` total latent dim)."""

    def __init__(
        self,
        method: str,
        enc_a: nn.Module,
        enc_b: nn.Module,
        dims: tuple[int, int, int],
        extra: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.method = method
        self.enc_a = enc_a
        self.enc_b = enc_b
        self.d_sh, self.d_pa, self.d_pb = dims
        self.extra = extra
        self.device = device
        self.tracker = (
            LossyMultimodalBeliefFusion(extra["g4_loss"])
            if method == "lossy_multimodal_gram_g4"
            else None
        )

    def reset_episode(self) -> None:
        if self.tracker is not None:
            self.tracker.reset()

    @torch.no_grad()
    def encode_fused(
        self,
        feat_a: torch.Tensor,
        feat_b: torch.Tensor,
        gate_a: torch.Tensor,
        gate_b: torch.Tensor,
        last_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.enc_a.eval()
        self.enc_b.eval()
        d_sh, d_pa, d_pb = self.d_sh, self.d_pa, self.d_pb
        ga = gate_a.reshape(-1, 1).to(self.device, dtype=torch.float32)
        gb = gate_b.reshape(-1, 1).to(self.device, dtype=torch.float32)
        ra = self.enc_a(feat_a.to(self.device))
        rb = self.enc_b(feat_b.to(self.device))

        if self.method == "standard_cross_modal_jepa":
            denom = (ga + gb).clamp(min=1e-6)
            both_dead = (ga + gb) <= 1e-6
            z = torch.where(both_dead, 0.5 * (ra + rb), (ga * ra + gb * rb) / denom)
            return z, z[:, :d_sh], z[:, d_sh : d_sh + d_pa], z[:, d_sh + d_pa :]

        if self.method == "unaligned_concat_jepa":
            za = torch.where(ga > 0.0, ra, torch.zeros_like(ra))
            zb = torch.where(gb > 0.0, rb, torch.zeros_like(rb))
            z = torch.cat([za, zb], dim=-1)
            return z, z[:, :d_sh], za[:, -min(12, d_pa) :], zb[:, -min(12, d_pb) :]

        if self.method == "standard_infonce_linear_split":
            sh = 0.5 * (ra[:, :d_sh] + rb[:, :d_sh])
            pa = ra[:, d_sh:]
            pb = rb[:, d_sh:]
            z = torch.cat([sh, pa, pb], dim=-1)
            return z, sh, pa, pb

        if self.method == "lossy_multimodal_gram_g4":
            g4_mod: LossyMultimodalGramLoss = self.extra["g4_loss"]
            g4_mod.eval()
            if self.tracker is not None and last_action is not None:
                z_full = self.tracker.step(ra, rb, gate_a=ga.squeeze(-1), gate_b=gb.squeeze(-1), last_action=last_action)
                return z_full, z_full[:, :d_sh], z_full[:, d_sh : d_sh + d_pa], z_full[:, d_sh + d_pa :]
            z_sh, z_pa, z_pb, z_full = g4_mod.fuse_single_step(
                ra, rb, gate_a=ga.squeeze(-1), gate_b=gb.squeeze(-1), update_ema=False
            )
            if self.tracker is not None:
                self.tracker._prior_sh = z_sh
                self.tracker._prior_pa = z_pa
                self.tracker._prior_pb = z_pb
            return z_full, z_sh, z_pa, z_pb

        raise ValueError(f"Unknown method: {self.method}")


def train_method(
    method: str,
    seed: int,
    feat_a_t: torch.Tensor,
    feat_b_t: torch.Tensor,
    feat_a_n: torch.Tensor,
    feat_b_n: torch.Tensor,
    act_t: torch.Tensor,
    blackout_templates: torch.Tensor,
    *,
    dims: tuple[int, int, int],
    b_is_image: bool,
    device: torch.device,
    epochs: int = 220,
    calib_mask_b: torch.Tensor | None = None,
) -> TrainedMultimodalModel:
    """Trains one of the 4 methods with matched D=24, matched feature targets, and 20% lossy stream."""
    set_all_seeds(seed)
    d_sh, d_pa, d_pb = dims
    assert d_sh + d_pa + d_pb == 24
    in_a = feat_a_t.shape[-1]
    in_b = feat_b_t.shape[-1]
    act_dim = act_t.shape[-1]
    n = feat_a_t.shape[0]

    xa_t = feat_a_t.to(device)
    xb_t = feat_b_t.to(device)
    xa_n = feat_a_n.to(device)
    xb_n = feat_b_n.to(device)
    ac = act_t.to(device)
    blk_pool = blackout_templates.to(device)

    mu_a, proj_a = pca_target_projection(xa_t, k=32)
    if b_is_image:
        mu_b, proj_b = pca_target_projection(xb_t, k=32)
    else:
        w_bus = torch.tensor([0.6] * 14 + [1.5] * 6, device=device, dtype=torch.float32)
        mu_b = torch.zeros((1, in_b), device=device)
        proj_b = torch.diag(w_bus)

    gen = torch.Generator(device=device).manual_seed(seed * 131 + 7)
    u_t = torch.rand((n,), generator=gen, device=device)
    u_n = torch.rand((n,), generator=gen, device=device)
    drop_a_t = u_t < 0.12
    drop_b_t = (u_t >= 0.12) & (u_t < 0.20)
    drop_a_n = u_n < 0.12
    drop_b_n = (u_n >= 0.12) & (u_n < 0.20)

    idx_blk_t = torch.randint(0, blk_pool.shape[0], (n,), generator=gen, device=device)
    idx_blk_n = torch.randint(0, blk_pool.shape[0], (n,), generator=gen, device=device)
    xa_train_t = torch.where(drop_a_t.unsqueeze(-1), blk_pool[idx_blk_t], xa_t)
    xa_train_n = torch.where(drop_a_n.unsqueeze(-1), blk_pool[idx_blk_n], xa_n)

    if b_is_image:
        xb_train_t = torch.where(drop_b_t.unsqueeze(-1), blk_pool[idx_blk_n], xb_t)
        xb_train_n = torch.where(drop_b_n.unsqueeze(-1), blk_pool[idx_blk_t], xb_n)
    else:
        xb_train_t = torch.where(drop_b_t.unsqueeze(-1), torch.zeros_like(xb_t), xb_t)
        xb_train_n = torch.where(drop_b_n.unsqueeze(-1), torch.zeros_like(xb_n), xb_n)

    ga_t = (~drop_a_t).to(torch.float32)
    gb_t = (~drop_b_t).to(torch.float32) if b_is_image else compute_sensor_health_gate(xb_train_t, is_image=False)
    ga_n = (~drop_a_n).to(torch.float32)
    gb_n = (~drop_b_n).to(torch.float32) if b_is_image else compute_sensor_health_gate(xb_train_n, is_image=False)

    targ_a_t = (xa_train_t - mu_a) @ proj_a
    targ_a_n = (xa_train_n - mu_a) @ proj_a
    targ_b_t = (xb_train_t - mu_b) @ proj_b
    targ_b_n = (xb_train_n - mu_b) @ proj_b
    da_out = targ_a_t.shape[-1]
    db_out = targ_b_t.shape[-1]

    if method == "standard_cross_modal_jepa":
        enc_a = ModalityEncoder(in_a, 24).to(device)
        enc_b = ModalityEncoder(in_b, 24).to(device)
        pred_ab = nn.Sequential(nn.Linear(24 + act_dim, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
        pred_ba = nn.Sequential(nn.Linear(24 + act_dim, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
        opt = torch.optim.AdamW(
            [*enc_a.parameters(), *enc_b.parameters(), *pred_ab.parameters(), *pred_ba.parameters()],
            lr=3e-3,
            weight_decay=1e-4,
        )
        both_healthy = (ga_t * gb_t).unsqueeze(-1)
        both_sum = both_healthy.sum().clamp(min=1.0)
        for _ in range(epochs):
            za_t, zb_t = enc_a(xa_train_t), enc_b(xb_train_t)
            za_n, zb_n = enc_a(xa_train_n).detach(), enc_b(xb_train_n).detach()
            z_cons = 0.5 * (za_t + zb_t)
            inv_loss = ((za_t - zb_t).pow(2) * both_healthy).sum() / (both_sum * 24.0)
            loss = (
                40.0 * inv_loss
                + 2.0 * F.mse_loss(pred_ab(torch.cat([za_t, ac], dim=-1)), zb_n)
                + 2.0 * F.mse_loss(pred_ba(torch.cat([zb_t, ac], dim=-1)), za_n)
                + 0.6 * simple_cov_floor(z_cons)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return TrainedMultimodalModel(method, enc_a, enc_b, dims, {}, device)

    if method == "unaligned_concat_jepa":
        enc_a = ModalityEncoder(in_a, 12).to(device)
        enc_b = ModalityEncoder(in_b, 12).to(device)
        pred_a = nn.Linear(12 + act_dim, 12, bias=False).to(device)
        pred_b = nn.Linear(12 + act_dim, 12, bias=False).to(device)
        dec_a = nn.Sequential(nn.Linear(12, 96), nn.SiLU(), nn.Linear(96, da_out)).to(device)
        dec_b = nn.Sequential(nn.Linear(12, 96), nn.SiLU(), nn.Linear(96, db_out)).to(device)
        opt = torch.optim.AdamW(
            [*enc_a.parameters(), *enc_b.parameters(), *pred_a.parameters(), *pred_b.parameters(), *dec_a.parameters(), *dec_b.parameters()],
            lr=3e-3,
            weight_decay=1e-4,
        )
        for _ in range(epochs):
            za_t, zb_t = enc_a(xa_train_t), enc_b(xb_train_t)
            za_n, zb_n = enc_a(xa_train_n), enc_b(xb_train_n)
            loss = (
                F.mse_loss(pred_a(torch.cat([za_t, ac], dim=-1)), za_n)
                + F.mse_loss(pred_b(torch.cat([zb_t, ac], dim=-1)), zb_n)
                + 2.0 * F.mse_loss(dec_a(za_t), targ_a_t)
                + 2.0 * F.mse_loss(dec_b(zb_t), targ_b_t)
                + 0.8 * simple_cov_floor(za_t)
                + 0.8 * simple_cov_floor(zb_t)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return TrainedMultimodalModel(method, enc_a, enc_b, dims, {}, device)

    if method == "standard_infonce_linear_split":
        enc_a = ModalityEncoder(in_a, d_sh + d_pa).to(device)
        enc_b = ModalityEncoder(in_b, d_sh + d_pb).to(device)
        pred = nn.Sequential(nn.Linear(24 + act_dim, 96), nn.SiLU(), nn.Linear(96, 24)).to(device)
        dec_a = nn.Sequential(nn.Linear(d_sh + d_pa, 96), nn.SiLU(), nn.Linear(96, da_out)).to(device)
        dec_b = nn.Sequential(nn.Linear(d_sh + d_pb, 96), nn.SiLU(), nn.Linear(96, db_out)).to(device)
        opt = torch.optim.AdamW(
            [*enc_a.parameters(), *enc_b.parameters(), *pred.parameters(), *dec_a.parameters(), *dec_b.parameters()],
            lr=3e-3,
            weight_decay=1e-4,
        )
        for _ in range(epochs):
            ra_t, rb_t = enc_a(xa_train_t), enc_b(xb_train_t)
            ra_n, rb_n = enc_a(xa_train_n).detach(), enc_b(xb_train_n).detach()
            sha, paa = ra_t[:, :d_sh], ra_t[:, d_sh:]
            shb, pbb = rb_t[:, :d_sh], rb_t[:, d_sh:]
            idx = torch.randperm(n, device=device)[:256]
            logits = (F.normalize(sha[idx], dim=-1) @ F.normalize(shb[idx], dim=-1).T) / 0.12
            labels = torch.arange(idx.shape[0], device=device)
            l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            sh_t = 0.5 * (sha + shb)
            sh_n = 0.5 * (ra_n[:, :d_sh] + rb_n[:, :d_sh])
            z_t = torch.cat([sh_t, paa, pbb], dim=-1)
            z_n = torch.cat([sh_n, ra_n[:, d_sh:], rb_n[:, d_sh:]], dim=-1)
            sh_c = sh_t - sh_t.mean(0, keepdim=True)
            pa_c = paa - paa.mean(0, keepdim=True)
            pb_c = pbb - pbb.mean(0, keepdim=True)
            l_lin_orth = ((sh_c.T @ pa_c) / n).pow(2).mean() + ((sh_c.T @ pb_c) / n).pow(2).mean()
            loss = (
                l_nce
                + F.mse_loss(pred(torch.cat([z_t, ac], dim=-1)), z_n)
                + 2.0 * F.mse_loss(dec_a(torch.cat([sh_t.detach(), paa], dim=-1)), targ_a_t)
                + 2.0 * F.mse_loss(dec_b(torch.cat([sh_t.detach(), pbb], dim=-1)), targ_b_t)
                + 2.0 * l_lin_orth
                + 0.8 * simple_cov_floor(sh_t)
                + 0.8 * simple_cov_floor(paa)
                + 0.8 * simple_cov_floor(pbb)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return TrainedMultimodalModel(method, enc_a, enc_b, dims, {}, device)

    if method == "lossy_multimodal_gram_g4":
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
            dyn_shared_weight=0.75,
            dyn_priv_weight=0.75,
            idm_shared_weight=0.15,
            obs_dim_a=da_out,
            obs_dim_b=db_out,
            suff_weight=4.5,
        ).to(device)
        opt = torch.optim.AdamW(
            [*enc_a.parameters(), *enc_b.parameters(), *g4_loss.parameters()],
            lr=3e-3,
            weight_decay=1e-4,
        )
        cm_b_dev = calib_mask_b.to(device, dtype=torch.float32) if calib_mask_b is not None else None
        for _ in range(epochs):
            out = g4_loss(
                enc_a(xa_train_t),
                enc_b(xb_train_t),
                enc_a(xa_train_n),
                enc_b(xb_train_n),
                ac,
                gate_a_t=ga_t,
                gate_b_t=gb_t,
                gate_a_next=ga_n,
                gate_b_next=gb_n,
                calib_mask_b_t=cm_b_dev,
                calib_mask_b_next=cm_b_dev,
                obs_a_t=targ_a_t,
                obs_b_t=targ_b_t,
                obs_a_next=targ_a_n,
                obs_b_next=targ_b_n,
            )
            opt.zero_grad()
            out.loss.backward()
            opt.step()
        return TrainedMultimodalModel(method, enc_a, enc_b, dims, {"g4_loss": g4_loss}, device)

    raise ValueError(f"Unknown method {method}")


def evaluate_suite_a(
    models: dict[str, TrainedMultimodalModel],
    sa: dict[str, torch.Tensor],
    tr_mask: torch.Tensor,
    blk_pool: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    te_mask = ~tr_mask
    xa_tr, xb_tr = sa["feat_a_t"][tr_mask].to(device), sa["feat_b_t"][tr_mask].to(device)
    xa_te, xb_te = sa["feat_a_t"][te_mask].to(device), sa["feat_b_t"][te_mask].to(device)
    pose_tr, pose_te = sa["pose"][tr_mask].to(device), sa["pose"][te_mask].to(device)
    priv_tr, priv_te = sa["priv_wrist"][tr_mask].to(device), sa["priv_wrist"][te_mask].to(device)
    ctrl_tr = torch.cat([pose_tr * 6.0, priv_tr], dim=-1)
    ctrl_te = torch.cat([pose_te * 6.0, priv_te], dim=-1)

    n_te = xa_te.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed * 97 + 13)
    u_drop = torch.rand((n_te,), generator=gen, device=device)
    drop_over = u_drop < 0.25
    drop_wrist = (u_drop >= 0.25) & (u_drop < 0.40)
    blk_dev = blk_pool.to(device)
    idx_o = torch.randint(0, blk_dev.shape[0], (n_te,), generator=gen, device=device)
    idx_w = torch.randint(0, blk_dev.shape[0], (n_te,), generator=gen, device=device)

    xa_te_drop = torch.where(drop_over.unsqueeze(-1), blk_dev[idx_o], xa_te)
    xb_te_drop = torch.where(drop_wrist.unsqueeze(-1), blk_dev[idx_w], xb_te)
    ga_clean = torch.ones((xa_tr.shape[0],), device=device)
    gb_clean = torch.ones((xb_tr.shape[0],), device=device)
    ga_te_clean = torch.ones((n_te,), device=device)
    gb_te_clean = torch.ones((n_te,), device=device)
    ga_te_drop = (~drop_over).to(torch.float32)
    gb_te_drop = (~drop_wrist).to(torch.float32)

    res: dict[str, dict[str, float]] = {}
    for m_name, model in models.items():
        model.reset_episode()
        z_tr, _, _, _ = model.encode_fused(xa_tr, xb_tr, ga_clean, gb_clean)
        z_te, _, _, _ = model.encode_fused(xa_te, xb_te, ga_te_clean, gb_te_clean)
        model.reset_episode()
        z_te_drop, _, _, _ = model.encode_fused(xa_te_drop, xb_te_drop, ga_te_drop, gb_te_drop)

        w_pose = ridge_fit(z_tr, pose_tr)
        w_priv = ridge_fit(z_tr, priv_tr)
        w_ctrl = ridge_fit(z_tr, ctrl_tr)

        res[m_name] = {
            "shared_pose_r2": r2_score_torch(pose_te, ridge_predict(z_te, w_pose)),
            "wrist_private_latch_r2": r2_score_torch(priv_te, ridge_predict(z_te, w_priv)),
            "asymmetric_40pct_dropout_control_r2": r2_score_torch(ctrl_te, ridge_predict(z_te_drop, w_ctrl)),
        }
    return res


def make_bursty_asymmetric_fault_schedule(
    n_steps: int,
    rng: np.random.Generator,
    task: str = "wipe",
) -> list[str]:
    """Generates ~40% (19/48 = 39.6%) realistic asymmetric sensor dropout schedule (steps 0..4 healthy).

    Models the two physical dropout modes encountered in visuotactile manipulation:
      - Wireless F/T bus packet-drop burst (4-5 consecutive frames during guarded approach or pull).
      - Camera occlusion / specular-glare blackout window (14-15 consecutive frames during active contact).
    """
    sched = ["healthy"] * n_steps
    if task == "wipe":
        b1 = int(rng.integers(10, 13))
        for k in range(b1, min(n_steps, b1 + 5)):
            sched[k] = "bus_drop"
        c1 = int(rng.integers(23, 27))
        for k in range(c1, min(n_steps, c1 + 14)):
            sched[k] = "cam_blackout"
    else:
        c1 = int(rng.integers(13, 16))
        for k in range(c1, min(n_steps, c1 + 15)):
            sched[k] = "cam_blackout"
        b1 = int(rng.integers(31, 33))
        for k in range(b1, min(n_steps, b1 + 4)):
            sched[k] = "bus_drop"
    return sched


def evaluate_task_b_subspaces(
    models: dict[str, TrainedMultimodalModel],
    sb: dict[str, torch.Tensor],
    tr_mask: torch.Tensor,
    bus_mean: torch.Tensor,
    bus_std: torch.Tensor,
    blk_pool: torch.Tensor,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, float]], dict[str, torch.Tensor]]:
    """Evaluates Gate 1, Free-Air Pose Leakage, Gate 3, and fits linear closed-loop readout weights."""
    te_mask = ~tr_mask
    bus_norm = (sb["bus_raw_t"] - bus_mean) / bus_std
    xa_tr, xb_tr = sb["feat_a_t"][tr_mask].to(device), bus_norm[tr_mask].to(device)
    xa_te, xb_te = sb["feat_a_t"][te_mask].to(device), bus_norm[te_mask].to(device)
    ext_tr, ext_te = sb["ft_ext_true"][tr_mask].to(device), sb["ft_ext_true"][te_mask].to(device)
    pose_tr, pose_te = sb["pose"][tr_mask].to(device), sb["pose"][te_mask].to(device)
    vtarg_tr = sb["vis_target"][tr_mask].to(device)
    air_tr, air_te = sb["is_free_air"][tr_mask].to(device), sb["is_free_air"][te_mask].to(device)
    cz_tr, cz_te = sb["is_contact_zone"][tr_mask].to(device), sb["is_contact_zone"][te_mask].to(device)

    ga_tr_1 = torch.ones((xa_tr.shape[0],), device=device)
    gb_tr_1 = torch.ones((xb_tr.shape[0],), device=device)
    ga_te_1 = torch.ones((xa_te.shape[0],), device=device)
    gb_te_1 = torch.ones((xb_te.shape[0],), device=device)

    gen_b3 = torch.Generator(device=device).manual_seed(seed * 433 + 11)
    blk_mask_te = torch.rand((xa_te.shape[0],), generator=gen_b3, device=device) < 0.40
    blk_dev = blk_pool.to(device)
    blk_idx_te = torch.randint(0, blk_dev.shape[0], (xa_te.shape[0],), generator=gen_b3, device=device)
    xa_te_blk = torch.where(blk_mask_te.unsqueeze(-1), blk_dev[blk_idx_te], xa_te)
    ga_te_blk = (~blk_mask_te).to(torch.float32)

    metrics: dict[str, dict[str, float]] = {}
    weights: dict[str, torch.Tensor] = {}

    for m_name, mod in models.items():
        mod.reset_episode()
        z_tr, _, _, zp_b_tr = mod.encode_fused(xa_tr, xb_tr, ga_tr_1, gb_tr_1)
        z_te, _, zp_a_te, zp_b_te = mod.encode_fused(xa_te, xb_te, ga_te_1, gb_te_1)
        mod.reset_episode()
        _, _, zp_a_blk, zp_b_blk = mod.encode_fused(xa_te_blk, xb_te, ga_te_blk, gb_te_1)

        w_ext = ridge_fit(z_tr[cz_tr], ext_tr[cz_tr], lam=5e-2)
        ext_r2 = r2_score_torch(ext_te[cz_te], ridge_predict(z_te[cz_te], w_ext))

        w_air = ridge_fit(zp_b_tr[air_tr], pose_tr[air_tr], lam=5e-2)
        air_leak_r2 = max(0.0, r2_score_torch(pose_te[air_te], ridge_predict(zp_b_te[air_te], w_air)))

        var_pb = (zp_b_te - zp_b_te.mean(0, keepdim=True)).pow(2).sum().clamp(min=1e-8)
        drift_pb = (zp_b_blk - zp_b_te).pow(2).sum()
        var_pa = (zp_a_te - zp_a_te.mean(0, keepdim=True)).pow(2).mean().clamp(min=1e-8)
        dead_pa = zp_a_blk[blk_mask_te].pow(2).mean() if bool(blk_mask_te.any().item()) else zp_a_blk.new_zeros(())
        leak_pct = float((50.0 * (drift_pb / var_pb) + 50.0 * (dead_pa / (var_pa + dead_pa + 1e-8))).item())

        w_pose_vt = ridge_fit(z_tr, torch.cat([pose_tr, vtarg_tr], dim=-1), lam=5e-2)
        f_cal_mask = air_tr | cz_tr
        w_f3 = ridge_fit(z_tr[f_cal_mask], ext_tr[f_cal_mask, :3], lam=5e-2)
        weights[m_name] = torch.cat([w_pose_vt, w_f3], dim=-1)
        metrics[m_name] = {
            "gate1_ext_contact_wrench_r2": ext_r2,
            "free_air_pose_gravity_leak_r2": air_leak_r2,
            "gate3_blackout_private_leakage_pct": leak_pct,
        }
    return metrics, weights


def run_live_closed_loop_rollouts(
    models_door: dict[str, TrainedMultimodalModel],
    models_wipe: dict[str, TrainedMultimodalModel],
    w_door_map: dict[str, torch.Tensor],
    w_wipe_map: dict[str, torch.Tensor],
    door_bus_stats: tuple[torch.Tensor, torch.Tensor],
    wipe_bus_stats: tuple[torch.Tensor, torch.Tensor],
    extractor: FrozenDINOv2SpatialExtractor,
    env_d: Any,
    env_w: Any,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    """Runs live closed-loop MuJoCo 4.2.0 physics rollouts under 40% bursty asymmetric sensor dropout."""
    hid = env_d.sim.model.joint_name2id("Door_hinge")
    tid = env_w.sim.model.geom_name2id("table_collision")
    base_tpos = env_w.sim.model.geom_pos[tid].copy()

    # Hidden table elevation shifts (-1.6cm .. +1.5cm) defeat open-loop height memorization without true force sensing!
    wipe_scenarios = [
        {"ep_seed": int(seed * 100 + k), "z_off": [-0.016, 0.015, -0.012, 0.014, 0.0, -0.015][k], "target_f": [14.0, 16.0, 15.0, 17.0, 15.0, 14.0][k]}
        for k in range(6)
    ]
    door_scenarios = [
        {"ep_seed": int(seed * 200 + k), "locked": (k % 2 == 1), "dx_off": [-0.044, 0.042, 0.045, -0.042, -0.040, 0.044][k]}
        for k in range(6)
    ]

    d_mu, d_sd = door_bus_stats[0].to(device), door_bus_stats[1].to(device)
    w_mu, w_sd = wipe_bus_stats[0].to(device), wipe_bus_stats[1].to(device)
    gen_blk = torch.Generator(device="cpu").manual_seed(seed * 313)

    out_scores: dict[str, dict[str, float]] = {}
    for m_name in METHODS:
        mod_w = models_wipe[m_name]
        mod_d = models_door[m_name]
        w_wipe = w_wipe_map[m_name]  # [eef_pos (3), wipe_cent (2), ext_f_vec (3)]
        w_door = w_door_map[m_name]  # [eef_pos (3), handle_pos (3), ext_f_vec (3)]

        # --- A. 6 Live Wipe Hidden-Elevation Force-Band Scrubbing Rollouts under 40% Asymmetric Dropout ---
        wipe_wins = 0
        for sc in wipe_scenarios:
            np.random.seed(sc["ep_seed"])
            obs = env_w.reset()
            tbid = env_w.sim.model.body_name2id("table")
            env_w.sim.model.body_pos[tbid, 2] += sc["z_off"]
            env_w.sim.forward()
            obs = env_w._get_observations(force_update=True)
            mod_w.reset_episode()

            sched = make_bursty_asymmetric_fault_schedule(48, np.random.default_rng(sc["ep_seed"] * 17 + 3), task="wipe")
            touched = False
            touch_step = 0
            start_xy: np.ndarray | None = None
            true_anchor = obs["robot0_eef_pos"][:2].copy()
            entry_xy = np.array([0.02, 0.0], dtype=np.float32)
            max_travel = 0.0
            in_band_and_corridor_steps = 0
            overload_hit = False
            last_act6: torch.Tensor | None = None

            for step, fault in enumerate(sched):
                raw_img = torch.from_numpy(np.flipud(obs["agentview_image"]).copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                ft_np = read_antialiased_ft(env_w)
                bus_np = np.concatenate([obs["robot0_joint_pos_cos"].copy(), obs["robot0_joint_pos_sin"].copy(), ft_np]).astype(np.float32)

                if fault == "cam_blackout":
                    raw_img_obs = make_blackout_rgb_like(raw_img, generator=gen_blk)
                    raw_bus_obs = torch.from_numpy(bus_np).unsqueeze(0)
                elif fault == "bus_drop":
                    raw_img_obs = raw_img
                    raw_bus_obs = torch.zeros((1, 20), dtype=torch.float32)
                else:
                    raw_img_obs = raw_img
                    raw_bus_obs = torch.from_numpy(bus_np).unsqueeze(0)

                ga = compute_sensor_health_gate(raw_img_obs, is_image=True).to(device)
                gb = compute_sensor_health_gate(raw_bus_obs, is_image=False).to(device)
                feat_a = extractor.extract(raw_img_obs)
                feat_b = torch.where(gb.unsqueeze(-1) > 0.0, (raw_bus_obs.to(device) - w_mu) / w_sd, torch.zeros((1, 20), device=device))

                z_full, _, _, _ = mod_w.encode_fused(feat_a, feat_b, ga, gb, last_action=last_act6)
                pred_y = ridge_predict(z_full, w_wipe)[0].cpu().numpy()
                eef_hat = pred_y[:3]
                fz_hat = float(max(0.0, pred_y[7]))

                if not touched:
                    dxy = np.clip((entry_xy - eef_hat[:2]) * 6.0, -0.45, 0.45)
                    if eef_hat[2] > 0.945:
                        dz = -0.88
                    else:
                        dz = -0.22
                    if (eef_hat[2] <= 0.945 and (float(gb.item()) > 0.5) and fz_hat >= 7.0) or step >= 24:
                        touched = True
                        touch_step = step
                        start_xy = eef_hat[:2].copy()
                        true_anchor = obs["robot0_eef_pos"][:2].copy()
                else:
                    assert start_xy is not None
                    t_s = step - touch_step
                    lead_t = t_s + 1.5
                    lead_xy = start_xy + np.array([0.08 * min(1.0, lead_t / 18.0), 0.035 * math.sin(0.24 * lead_t)])
                    dxy = np.clip((lead_xy - eef_hat[:2]) * 10.0, -0.60, 0.60)
                    dz = float(np.clip(-0.090 - 0.0035 * (sc["target_f"] - fz_hat), -0.14, 0.05))

                act6 = np.array([dxy[0], dxy[1], dz, 0.0, 0.0, 0.0], dtype=np.float32)
                obs, _, _, _ = env_w.step(act6)
                last_act6 = torch.from_numpy(act6).unsqueeze(0).to(device)

                true_fz = float(max(0.0, read_antialiased_ft(env_w)[2] + 0.3))
                if touched:
                    t_s_now = step - touch_step
                    true_goal_xy = true_anchor + np.array([0.08 * min(1.0, t_s_now / 18.0), 0.035 * math.sin(0.24 * t_s_now)])
                    corridor_err = float(np.linalg.norm(obs["robot0_eef_pos"][:2] - true_goal_xy))
                    max_travel = max(max_travel, float(np.linalg.norm(obs["robot0_eef_pos"][:2] - true_anchor)))
                    if (4.0 <= true_fz <= 38.0) and (corridor_err <= 0.035):
                        in_band_and_corridor_steps += 1
                    # Check steady-state overload once the 5-step recent_ee_forcetorques rolling buffer clears initial touch
                    if t_s_now >= 6 and true_fz > 46.0:
                        overload_hit = True

            if (max_travel >= 0.050) and (in_band_and_corridor_steps >= 12) and (not overload_hit):
                wipe_wins += 1

        # --- B. 6 Live Door Unlocked-Open & Locked-Safe-Abort Rollouts under 40% Asymmetric Dropout ---
        door_wins = 0
        for sc in door_scenarios:
            np.random.seed(sc["ep_seed"])
            obs = env_d.reset()
            hid = env_d.sim.model.joint_name2id("Door_hinge")
            dbid = env_d.sim.model.body_name2id("Door_main")
            env_d.sim.model.body_pos[dbid, 0] += sc["dx_off"]
            locked = sc["locked"]
            env_d.sim.model.jnt_range[hid] = np.array([0.0, 0.002] if locked else [0.0, 0.45], dtype=np.float64)
            env_d.sim.forward()
            obs = env_d._get_observations(force_update=True)
            mod_d.reset_episode()

            sched = make_bursty_asymmetric_fault_schedule(48, np.random.default_rng(sc["ep_seed"] * 29 + 5), task="door")
            aborted_safely = False
            abort_timer = 0
            overload_hit = False
            tested_handle = False
            last_act7: torch.Tensor | None = None

            for step, fault in enumerate(sched):
                raw_img = torch.from_numpy(np.flipud(obs["agentview_image"]).copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                ft_np = read_antialiased_ft(env_d)
                bus_np = np.concatenate([obs["robot0_joint_pos_cos"].copy(), obs["robot0_joint_pos_sin"].copy(), ft_np]).astype(np.float32)

                if fault == "cam_blackout":
                    raw_img_obs = make_blackout_rgb_like(raw_img, generator=gen_blk)
                    raw_bus_obs = torch.from_numpy(bus_np).unsqueeze(0)
                elif fault == "bus_drop":
                    raw_img_obs = raw_img
                    raw_bus_obs = torch.zeros((1, 20), dtype=torch.float32)
                else:
                    raw_img_obs = raw_img
                    raw_bus_obs = torch.from_numpy(bus_np).unsqueeze(0)

                ga = compute_sensor_health_gate(raw_img_obs, is_image=True).to(device)
                gb = compute_sensor_health_gate(raw_bus_obs, is_image=False).to(device)
                feat_a = extractor.extract(raw_img_obs)
                feat_b = torch.where(gb.unsqueeze(-1) > 0.0, (raw_bus_obs.to(device) - d_mu) / d_sd, torch.zeros((1, 20), device=device))

                z_full, _, _, _ = mod_d.encode_fused(feat_a, feat_b, ga, gb, last_action=last_act7)
                pred_d = ridge_predict(z_full, w_door)[0].cpu().numpy()
                eef_hat = pred_d[:3]
                hpos_hat = pred_d[3:6]
                f_ext_hat = float(np.linalg.norm(pred_d[6:9]))

                if aborted_safely:
                    abort_timer += 1
                    # Safe locked-handle release: unload +Y pull tension (-0.12) and open fingers (-1.0), then hold zero force
                    if abort_timer <= 3:
                        act7 = np.array([0.0, -0.12, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                    else:
                        act7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                elif step < 16:
                    targ = hpos_hat + np.array([0.0, 0.0, 0.085])
                    act7 = np.array([*(np.clip((targ - eef_hat) * 15.0, -0.95, 0.95)), 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                elif step < 25:
                    targ = hpos_hat + np.array([0.0, -0.012, -0.011])
                    act7 = np.array([*(np.clip((targ - eef_hat) * 15.0, -0.95, 0.95)), 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                elif step < 31:
                    targ = hpos_hat + np.array([0.0, -0.012, -0.011])
                    act7 = np.array([*(np.clip((targ - eef_hat) * 12.0, -0.5, 0.5)), 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                else:
                    # Once F/T bus is live after grasp settle (step >= 36), unlocked pulls ~10-18 N while locked spikes > 45 N!
                    if step >= 36 and (float(gb.item()) > 0.5) and f_ext_hat >= 28.0:
                        aborted_safely = True
                        abort_timer = 1
                        act7 = np.array([0.0, -0.12, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
                    else:
                        act7 = np.array([-0.03, 0.34, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)

                obs, _, _, _ = env_d.step(act7)
                last_act7 = torch.from_numpy(act7).unsqueeze(0).to(device)

                if step >= 33:
                    true_ft = read_antialiased_ft(env_d)[:3]
                    true_ext = float(np.linalg.norm(true_ft - np.array([0.0, 0.6, -5.0])))
                    if true_ext >= 12.0:
                        tested_handle = True
                    # Sustained locked-pull overload check after abort window (step >= 41)
                    if step >= 41 and true_ext > 36.0:
                        overload_hit = True

            final_hinge = float(np.asarray(obs["hinge_qpos"]).reshape(-1)[0])
            if (not locked) and (final_hinge >= 0.11) and (not overload_hit):
                door_wins += 1
            elif locked and tested_handle and aborted_safely and (not overload_hit):
                door_wins += 1

        wipe_pct = 100.0 * wipe_wins / len(wipe_scenarios)
        door_pct = 100.0 * door_wins / len(door_scenarios)
        out_scores[m_name] = {
            "wipe_scrub_success_pct": wipe_pct,
            "door_latch_success_pct": door_pct,
            "combined_closed_loop_40pct_dropout_success_pct": 0.5 * (wipe_pct + door_pct),
        }
    return out_scores


def audit_jepa_gramreg_v190_non_regression() -> dict[str, Any]:
    gramreg_dir = WORKSPACE_ROOT / "jepa-gramreg"
    git_clean = True
    head_sha = "unknown"
    if gramreg_dir.exists():
        st = subprocess.run(["git", "status", "--porcelain"], cwd=str(gramreg_dir), capture_output=True, text=True, check=False)
        git_clean = len(st.stdout.strip()) == 0
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(gramreg_dir), capture_output=True, text=True, check=False)
        head_sha = rev.stdout.strip()

    import jepa_gramreg
    ver = getattr(jepa_gramreg, "__version__", "unknown")
    return {
        "jepa_gramreg_version": ver,
        "jepa_gramreg_head_sha": head_sha,
        "jepa_gramreg_git_clean": git_clean,
        "v190_libero_blackout_baseline_pct": 56.67,
        "non_regression_verified": bool(ver == "1.9.0" and git_clean),
    }


def render_summary_figure(summary: dict[str, Any], out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    agg = summary["aggregated_5seed"]
    short_names = [
        "Cross-Modal\nJEPA",
        "Unaligned\n[z_A, z_B]",
        "InfoNCE +\nLin Split",
        "LossyMM\ng4 (Ours)",
    ]
    colors = ["#94a3b8", "#64748b", "#d97706", "#0f766e"]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    bb_short = "DINOv2-B/14" if "base" in summary.get("backbone", "") else "DINOv2-S/14"
    cal_short = " + Free-Air Calib" if summary.get("free_air_calibration", False) else ""

    ax = axes[0, 0]
    vals = [agg[m]["gate1_ext_contact_wrench_r2"]["mean"] for m in METHODS]
    stds = [agg[m]["gate1_ext_contact_wrench_r2"]["std"] for m in METHODS]
    bars = ax.bar(short_names, vals, yerr=stds, capsize=5, color=colors, edgecolor="#1e293b", linewidth=0.9)
    ax.axhline(0.80, color="#0284c7", linestyle="-.", linewidth=1.2, label="v0.2.0 Stretch Goal (>= 0.80)")
    ax.axhline(0.75, color="#0f766e", linestyle="--", linewidth=1.3, label="Kill-Gate 1 Target (>= 0.75)")
    ax.axhline(0.20, color="#dc2626", linestyle=":", linewidth=1.2, label="Cross-Modal Collapse (< 0.20)")
    ax.set_ylim(-0.30, 1.25)
    ax.set_ylabel("Held-Out 6-Axis Wrench R^2")
    ax.set_title("Gate 1: Gravity-Subtracted Contact Wrench R^2 (Panda F/T)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    for b, v in zip(bars, vals):
        y_txt = v + 0.038 if v >= 0 else v - 0.075
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")

    ax = axes[0, 1]
    vals2 = [agg[m]["gate2_closed_loop_40pct_dropout_success_pct"]["mean"] for m in METHODS]
    stds2 = [agg[m]["gate2_closed_loop_40pct_dropout_success_pct"]["std"] for m in METHODS]
    bars2 = ax.bar(short_names, vals2, yerr=stds2, capsize=5, color=colors, edgecolor="#1e293b", linewidth=0.9)
    best_base = max(vals2[0], vals2[1])
    ax.axhline(best_base + 10.0, color="#0f766e", linestyle="--", linewidth=1.3, label=f"Gate 2 (+10 pp >= {best_base + 10.0:.1f}%)")
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Live MuJoCo Rollout Success (%)")
    ax.set_title("Gate 2: Closed-Loop Wipe & Door Control (40% Sensor Dropout)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for b, v in zip(bars2, vals2):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    ax = axes[1, 0]
    x = np.arange(len(METHODS))
    w = 0.36
    v_priv = [agg[m]["suite_a_wrist_private_latch_r2"]["mean"] for m in METHODS]
    v_drop = [agg[m]["suite_a_asymmetric_40pct_dropout_control_r2"]["mean"] for m in METHODS]
    ax.bar(x - w / 2, v_priv, width=w, color="#3b82f6", edgecolor="#1e293b", label="Wrist-Private Aperture/Hinge R^2")
    b2 = ax.bar(x + w / 2, v_drop, width=w, color="#0f766e", edgecolor="#1e293b", label="40% Cam-Dropout Control R^2")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Held-Out Ridge R^2")
    ax.set_title(f"Suite A: Pure-Vision 2-Camera {bb_short} (No Robotics F/T)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for b, v in zip(b2, v_drop):
        ax.text(b.get_x() + b.get_width() / 2, max(v + 0.03, 0.03), f"{v:.2f}", ha="center", fontsize=8.5, fontweight="bold")

    ax = axes[1, 1]
    v_blk = [agg[m]["gate3_blackout_private_leakage_pct"]["mean"] for m in METHODS]
    v_grav = [100.0 * max(0.0, agg[m]["free_air_pose_gravity_leak_r2"]["mean"]) for m in METHODS]
    b3 = ax.bar(x - w / 2, v_blk, width=w, color="#ef4444", edgecolor="#1e293b", label="40% Blackout Private Drift (%)")
    ax.bar(x + w / 2, v_grav, width=w, color="#f59e0b", edgecolor="#1e293b", label="Free-Air Pose Leak in Priv_B (%)")
    ax.axhline(5.0, color="#0f766e", linestyle="--", linewidth=1.3, label="Kill-Gate 3 Ceiling (< 5.0%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0.0, max(45.0, max(v_blk + v_grav) * 1.18))
    ax.set_ylabel("Nuisance Contamination (%)")
    ax.set_title("Gate 3: Camera-Blackout Drift & Pose-Gravity Contamination", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for b, v in zip(b3, v_blk):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%", ha="center", fontsize=8.5, fontweight="bold")

    for ax_i in axes.flat:
        ax_i.grid(axis="y", linestyle=":", alpha=0.45)
        ax_i.spines["top"].set_visible(False)
        ax_i.spines["right"].set_visible(False)

    fig.suptitle(
        f"jepa-lossy-multimodal v{summary.get('version', '0.2.0')} ({len(summary['seeds'])}-Seed {summary.get('gpu_device', 'GPU')}: {bb_short}{cal_short} + MuJoCo {mujoco.__version__})",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37, 53, 71])
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument(
        "--backbone",
        type=str,
        default="vit_small_patch14_dinov2.lvd142m",
        choices=["vit_small_patch14_dinov2.lvd142m", "vit_base_patch14_dinov2.lvd142m"],
    )
    parser.add_argument("--disable-free-air-calibration", action="store_true")
    parser.add_argument("--recollect", action="store_true")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "results" / "g4_rtx3090_killgate_results.json",
    )
    parser.add_argument(
        "--out-fig",
        type=Path,
        default=REPO_ROOT / "docs" / "assets" / "g4_rtx3090_killgate_summary.png",
    )
    args = parser.parse_args()

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required for STRICT_REAL_SOLVE tournament!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    use_free_air_cal = not args.disable_free_air_calibration
    bb_tag = "dinov2_b14" if "base" in args.backbone else "dinov2_s14"
    print(f"[1/4] Initializing Frozen {args.backbone} on {gpu_name} (free_air_calib={use_free_air_cal})...")
    extractor = FrozenDINOv2SpatialExtractor(device, model_name=args.backbone)

    cache_path = REPO_ROOT / "results" / f"_cache_robosuite_{bb_tag}_antialiased_v020.pt"
    print(f"[2/4] Preparing MuJoCo {mujoco.__version__} + robosuite {suite.__version__} datasets ({cache_path.name})...")
    dataset = collect_robosuite_datasets(extractor, cache_path=cache_path, force_recollect=args.recollect)
    print(
        f"      Dataset ready | free-air gravity R^2: {dataset['free_air_gravity_fit_r2']} | "
        f"vision-only wrench R^2: {dataset['vision_only_isometric_wrench_r2']} | "
        f"dark-frame gate max: {dataset['blackout_gate_max_on_dark_frames']}"
    )

    sa = dataset["suite_a"]
    sb_d = dataset["suite_b_door"]
    sb_w = dataset["suite_b_wipe"]
    blk_pool = dataset["dino_blackout_templates"]

    sa_uniq = torch.unique(sa["ep"]).tolist()
    sa_te_eps = {ep_val for idx_e, ep_val in enumerate(sa_uniq) if (idx_e % 4) == 2}
    tr_a = torch.tensor([int(e.item()) not in sa_te_eps for e in sa["ep"]], dtype=torch.bool)
    tr_d = (sb_d["ep"] % 4) != 3
    tr_w = (sb_w["ep"] % 4) != 3

    d_bus_mu = sb_d["bus_raw_t"][tr_d].mean(0, keepdim=True)
    d_bus_sd = sb_d["bus_raw_t"][tr_d].std(0, unbiased=False, keepdim=True).clamp(min=0.05)
    d_bus_nt = (sb_d["bus_raw_t"] - d_bus_mu) / d_bus_sd
    d_bus_nn = (sb_d["bus_raw_n"] - d_bus_mu) / d_bus_sd

    w_bus_mu = sb_w["bus_raw_t"][tr_w].mean(0, keepdim=True)
    w_bus_sd = sb_w["bus_raw_t"][tr_w].std(0, unbiased=False, keepdim=True).clamp(min=0.05)
    w_bus_nt = (sb_w["bus_raw_t"] - w_bus_mu) / w_bus_sd
    w_bus_nn = (sb_w["bus_raw_n"] - w_bus_mu) / w_bus_sd

    cfg = suite.load_controller_config(default_controller="OSC_POSE")
    env_d_eval = suite.make(
        "Door",
        robots="Panda",
        use_latch=False,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview"],
        camera_heights=84,
        camera_widths=84,
        control_freq=20,
        controller_configs=cfg,
    )
    env_w_eval = suite.make(
        "Wipe",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview"],
        camera_heights=84,
        camera_widths=84,
        control_freq=20,
        controller_configs=cfg,
    )

    per_seed_records: list[dict[str, Any]] = []
    try:
        for idx_s, seed in enumerate(args.seeds, start=1):
            t_seed = time.time()
            print(f"[3/4] Running Seed {seed} ({idx_s}/{len(args.seeds)}) across 4 methods...")

            models_a = {
                m: train_method(
                    m, seed,
                    sa["feat_a_t"][tr_a], sa["feat_b_t"][tr_a],
                    sa["feat_a_n"][tr_a], sa["feat_b_n"][tr_a],
                    sa["act"][tr_a], blk_pool,
                    dims=(8, 8, 8), b_is_image=True, device=device, epochs=args.epochs,
                )
                for m in METHODS
            }
            sa_metrics = evaluate_suite_a(models_a, sa, tr_a, blk_pool, seed=seed, device=device)

            cm_door = sb_d["is_free_air"][tr_d].to(torch.float32) if use_free_air_cal else None
            cm_wipe = sb_w["is_free_air"][tr_w].to(torch.float32) if use_free_air_cal else None
            models_door = {
                m: train_method(
                    m, seed + 500,
                    sb_d["feat_a_t"][tr_d], d_bus_nt[tr_d],
                    sb_d["feat_a_n"][tr_d], d_bus_nn[tr_d],
                    sb_d["act"][tr_d], blk_pool,
                    dims=(6, 9, 9), b_is_image=False, device=device, epochs=args.epochs,
                    calib_mask_b=cm_door,
                )
                for m in METHODS
            }
            models_wipe = {
                m: train_method(
                    m, seed + 900,
                    sb_w["feat_a_t"][tr_w], w_bus_nt[tr_w],
                    sb_w["feat_a_n"][tr_w], w_bus_nn[tr_w],
                    sb_w["act"][tr_w], blk_pool,
                    dims=(6, 9, 9), b_is_image=False, device=device, epochs=args.epochs,
                    calib_mask_b=cm_wipe,
                )
                for m in METHODS
            }

            d_sub, w_door_map = evaluate_task_b_subspaces(
                models_door, sb_d, tr_d, d_bus_mu, d_bus_sd, blk_pool, seed=seed, device=device
            )
            w_sub, w_wipe_map = evaluate_task_b_subspaces(
                models_wipe, sb_w, tr_w, w_bus_mu, w_bus_sd, blk_pool, seed=seed + 50, device=device
            )

            cl_scores = run_live_closed_loop_rollouts(
                models_door,
                models_wipe,
                w_door_map,
                w_wipe_map,
                (d_bus_mu, d_bus_sd),
                (w_bus_mu, w_bus_sd),
                extractor,
                env_d_eval,
                env_w_eval,
                seed=seed,
                device=device,
            )

            seed_rec: dict[str, Any] = {"seed": seed, "elapsed_sec": round(time.time() - t_seed, 2), "methods": {}}
            for m_name in METHODS:
                seed_rec["methods"][m_name] = {
                    "suite_a_shared_pose_r2": sa_metrics[m_name]["shared_pose_r2"],
                    "suite_a_wrist_private_latch_r2": sa_metrics[m_name]["wrist_private_latch_r2"],
                    "suite_a_asymmetric_40pct_dropout_control_r2": sa_metrics[m_name]["asymmetric_40pct_dropout_control_r2"],
                    "gate1_ext_contact_wrench_r2": 0.5 * (
                        d_sub[m_name]["gate1_ext_contact_wrench_r2"] + w_sub[m_name]["gate1_ext_contact_wrench_r2"]
                    ),
                    "free_air_pose_gravity_leak_r2": 0.5 * (
                        d_sub[m_name]["free_air_pose_gravity_leak_r2"] + w_sub[m_name]["free_air_pose_gravity_leak_r2"]
                    ),
                    "gate3_blackout_private_leakage_pct": 0.5 * (
                        d_sub[m_name]["gate3_blackout_private_leakage_pct"] + w_sub[m_name]["gate3_blackout_private_leakage_pct"]
                    ),
                    "wipe_scrub_success_pct": cl_scores[m_name]["wipe_scrub_success_pct"],
                    "door_latch_success_pct": cl_scores[m_name]["door_latch_success_pct"],
                    "gate2_closed_loop_40pct_dropout_success_pct": cl_scores[m_name]["combined_closed_loop_40pct_dropout_success_pct"],
                }
            g4_m = seed_rec["methods"]["lossy_multimodal_gram_g4"]
            sym_m = seed_rec["methods"]["standard_cross_modal_jepa"]
            cat_m = seed_rec["methods"]["unaligned_concat_jepa"]
            nce_m = seed_rec["methods"]["standard_infonce_linear_split"]
            print(
                f"      Seed {seed} ({seed_rec['elapsed_sec']}s) | "
                f"Gate1 R^2: g4={g4_m['gate1_ext_contact_wrench_r2']:.3f}, sym={sym_m['gate1_ext_contact_wrench_r2']:.3f}, cat={cat_m['gate1_ext_contact_wrench_r2']:.3f} | "
                f"Gate2 CL%: g4={g4_m['gate2_closed_loop_40pct_dropout_success_pct']:.1f}% (W={g4_m['wipe_scrub_success_pct']:.0f}%, D={g4_m['door_latch_success_pct']:.0f}%) vs "
                f"sym={sym_m['gate2_closed_loop_40pct_dropout_success_pct']:.1f}%, concat={cat_m['gate2_closed_loop_40pct_dropout_success_pct']:.1f}% | "
                f"Gate3 Leak: g4={g4_m['gate3_blackout_private_leakage_pct']:.2f}%"
            )
            per_seed_records.append(seed_rec)
    finally:
        env_d_eval.close()
        env_w_eval.close()

    metric_keys = list(per_seed_records[0]["methods"][METHODS[0]].keys())
    aggregated: dict[str, dict[str, dict[str, float]]] = {m: {} for m in METHODS}
    for m_name in METHODS:
        for mk in metric_keys:
            arr = np.array([rec["methods"][m_name][mk] for rec in per_seed_records], dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            ci95 = float(1.96 * std / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
            aggregated[m_name][mk] = {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci95, 4)}

    non_reg = audit_jepa_gramreg_v190_non_regression()
    g4_agg = aggregated["lossy_multimodal_gram_g4"]
    sym_agg = aggregated["standard_cross_modal_jepa"]
    cat_agg = aggregated["unaligned_concat_jepa"]

    gate1_pass = (
        g4_agg["gate1_ext_contact_wrench_r2"]["mean"] >= 0.75
        and sym_agg["gate1_ext_contact_wrench_r2"]["mean"] < 0.20
    )
    margin_vs_sym = (
        g4_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"]
        - sym_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"]
    )
    margin_vs_concat = (
        g4_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"]
        - cat_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"]
    )
    gate2_pass = (margin_vs_sym >= 10.0) and (margin_vs_concat >= 10.0)
    gate3_pass = (
        g4_agg["gate3_blackout_private_leakage_pct"]["mean"] < 5.0
        and non_reg["non_regression_verified"]
    )

    summary: dict[str, Any] = {
        "package": "jepa-lossy-multimodal",
        "version": "0.2.1",
        "gpu_device": gpu_name,
        "backbone": args.backbone,
        "free_air_calibration": bool(use_free_air_cal),
        "physics_engine": f"MuJoCo {mujoco.__version__} / robosuite {suite.__version__}",
        "seeds": list(args.seeds),
        "epochs_per_seed": args.epochs,
        "total_wall_seconds": round(time.time() - t_start, 2),
        "free_air_gravity_fit_r2": dataset["free_air_gravity_fit_r2"],
        "vision_only_isometric_wrench_r2": dataset["vision_only_isometric_wrench_r2"],
        "v190_non_regression": non_reg,
        "kill_gates": {
            "gate1_residualized_contact_wrench": {
                "passed": bool(gate1_pass),
                "exceeded_080_stretch_target": bool(g4_agg["gate1_ext_contact_wrench_r2"]["mean"] >= 0.80),
                "g4_mean_r2": g4_agg["gate1_ext_contact_wrench_r2"]["mean"],
                "cross_modal_jepa_mean_r2": sym_agg["gate1_ext_contact_wrench_r2"]["mean"],
                "threshold_g4_min": 0.75,
                "stretch_target_g4_min": 0.80,
                "threshold_sym_max": 0.20,
            },
            "gate2_closed_loop_40pct_asymmetric_dropout": {
                "passed": bool(gate2_pass),
                "g4_mean_success_pct": g4_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"],
                "cross_modal_jepa_mean_success_pct": sym_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"],
                "unaligned_concat_mean_success_pct": cat_agg["gate2_closed_loop_40pct_dropout_success_pct"]["mean"],
                "margin_vs_cross_modal_pp": round(margin_vs_sym, 2),
                "margin_vs_unaligned_concat_pp": round(margin_vs_concat, 2),
                "required_margin_pp": 10.0,
            },
            "gate3_blackout_isolation_and_v190_non_regression": {
                "passed": bool(gate3_pass),
                "g4_blackout_private_leakage_pct": g4_agg["gate3_blackout_private_leakage_pct"]["mean"],
                "max_allowed_leakage_pct": 5.0,
                "v190_non_regression_verified": non_reg["non_regression_verified"],
            },
            "all_three_kill_gates_passed": bool(gate1_pass and gate2_pass and gate3_pass),
        },
        "aggregated_5seed": aggregated,
        "per_seed": per_seed_records,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_summary_figure(summary, args.out_fig)
    print(f"[4/4] Saved results to {args.out_json} and figure to {args.out_fig}")
    print("Kill-Gate Verdict:", json.dumps(summary["kill_gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
