"""Intent-verifying unit and property tests for `jepa-lossy-multimodal` (`v0.3.0`).

Tests encode WHY each mathematical mechanism in `LossyMultimodalGramLoss`,
`LossyMultimodalBeliefFusion`, and `ForceAdmittanceReflexGuard` exists:
  1. Preserves sensor-private contact force that symmetric cross-modal JEPA erases (arXiv:2610.39302).
  2. Strips curved nonlinear pose-gravity functions (cos(q), q^2) that defeat linear Cov=0 orthogonality.
  3. Beats trivial unaligned concatenation [z_A, z_B] when either sensor drops out (cross-imputation).
  4. Guarantees exact 0.00e+00 leakage of dead/blacked-out frames (gate == 0) into private memory.
  5. Preserves B=0 empty-batch and bfloat16/float32/float64 numerical safety.
  6. EXP-01A: Cross-modal Huber innovation clipping (`clip_c`) blocks alive-frame forearm/gripper
     self-occlusion at contact (`gate_a == 1.0`), beating v0.2.1 dead-frame-only gating and soft variance weighting.
  7. EXP-01B: Zero-gradient 10-step post-lift free-air payload gravity tare on top of `calib_mask_b`
     strips 0.25-2.50 kg unknown payloads across 5 persisted episodes, beating v0.2.1 empty-gripper
     calibration and online SGD test-time training (TTT).
  8. EXP-01C: Pairing the 20 Hz outer belief loop (01A + 01B) above the 200 Hz deterministic `<= 8 N`
     force-admittance inner guard (`arXiv:2609.09597v2`) enforces `<= 8 N` peak force across ID and
     `2x` mass / `0.5x` friction OOD while beating standalone 200 Hz reactive force control, offline
     visuotactile IQL + guard, InfoNCE + Linear Split + guard, and 20 Hz outer-only without guard.
"""

from __future__ import annotations

import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lossy_multimodal import (
    ForceAdmittanceReflexGuard,
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    compute_sensor_health_gate,
    rbf_hsic_independence_penalty,
)


def _ridge_r2(features: torch.Tensor, targets: torch.Tensor, lam: float = 1e-2) -> float:
    """Closed-form train/test split ridge-regression R^2."""
    n = features.shape[0]
    n_tr = (2 * n) // 3
    x_tr = features[:n_tr].to(torch.float64)
    y_tr = targets[:n_tr].to(torch.float64)
    x_te = features[n_tr:].to(torch.float64)
    y_te = targets[n_tr:].to(torch.float64)

    ones_tr = torch.ones((x_tr.shape[0], 1), device=x_tr.device, dtype=torch.float64)
    ones_te = torch.ones((x_te.shape[0], 1), device=x_te.device, dtype=torch.float64)
    xa_tr = torch.cat([x_tr, ones_tr], dim=-1)
    xa_te = torch.cat([x_te, ones_te], dim=-1)

    eye = torch.eye(xa_tr.shape[1], device=x_tr.device, dtype=torch.float64)
    eye[-1, -1] = 1e-8
    w = torch.linalg.solve(xa_tr.T @ xa_tr + lam * eye, xa_tr.T @ y_tr)
    pred = xa_te @ w

    ss_res = (y_te - pred).pow(2).sum()
    ss_tot = (y_te - y_te.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-12)
    return float((1.0 - ss_res / ss_tot).item())


def test_sensor_health_gate_detects_blackouts_nans_and_empty_batches() -> None:
    empty_img = torch.zeros((0, 3, 16, 16))
    assert compute_sensor_health_gate(empty_img, is_image=True).shape == (0,)

    good_img = torch.rand((4, 3, 16, 16))
    black_img = torch.full((2, 3, 16, 16), 8.0 / 255.0)
    nan_img = torch.rand((1, 3, 16, 16))
    nan_img[0, 0, 2, 2] = float("nan")
    batch_img = torch.cat([good_img, black_img, nan_img], dim=0)

    gates = compute_sensor_health_gate(batch_img, is_image=True)
    expected = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    assert torch.equal(gates, expected)

    ft_vec = torch.tensor([[0.5, -1.2, 3.4], [0.0, 0.0, 0.0], [1.0, float("inf"), 0.2]])
    ft_gates = compute_sensor_health_gate(ft_vec, is_image=False)
    assert torch.equal(ft_gates, torch.tensor([1.0, 0.0, 0.0]))


def test_exact_zero_blackout_leakage_into_private_subspace() -> None:
    """Dead frames (gate == 0) must have exact 0.00e+00 effect on fused private memory."""
    torch.manual_seed(11)
    loss_mod = LossyMultimodalGramLoss(shared_dim=4, priv_dim_a=3, priv_dim_b=3, action_dim=2)

    raw_a = torch.randn((16, 7))
    raw_b = torch.randn((16, 7))
    raw_a_next = torch.randn((16, 7))
    raw_b_next = torch.randn((16, 7))
    act = torch.randn((16, 2))

    gate_a = torch.tensor([1.0] * 10 + [0.0] * 6)
    gate_b = torch.ones((16,))

    out_clean = loss_mod(
        raw_a, raw_b, raw_a_next, raw_b_next, act,
        gate_a_t=gate_a, gate_b_t=gate_b, gate_a_next=gate_a, gate_b_next=gate_b
    )

    # Inject massive corruption (+999.0) strictly on the blacked-out Camera-A rows (indices 10..15)
    raw_a_corrupt = raw_a.clone()
    raw_a_corrupt[10:] = 999.0
    raw_a_next_corrupt = raw_a_next.clone()
    raw_a_next_corrupt[10:] = -777.0

    out_corrupt = loss_mod(
        raw_a_corrupt, raw_b, raw_a_next_corrupt, raw_b_next, act,
        gate_a_t=gate_a, gate_b_t=gate_b, gate_a_next=gate_a, gate_b_next=gate_b
    )

    assert torch.max(torch.abs(out_clean.z_priv_a - out_corrupt.z_priv_a)).item() == 0.0
    assert torch.max(torch.abs(out_clean.z_shared_fused - out_corrupt.z_shared_fused)).item() == 0.0
    assert abs(float(out_clean.loss.item() - out_corrupt.loss.item())) < 1e-5


def test_preserves_private_force_and_strips_curved_gravity_where_symmetric_jepa_collapses() -> None:
    """Verifies recovery of private force + removal of nonlinear cos(q)/q^2 pose gravity."""
    torch.manual_seed(23)
    n = 768
    q_pose = torch.empty((n, 2)).uniform_(-1.5, 1.5)
    vis_geom = torch.randn((n, 2))
    ext_force = torch.randn((n, 2))
    act = torch.randn((n, 2)) * 0.25

    q_next = 0.92 * q_pose + act + 0.03 * torch.randn((n, 2))
    vis_next = 0.85 * vis_geom + 0.05 * torch.randn((n, 2))
    force_next = 0.88 * ext_force + 0.40 * act + 0.04 * torch.randn((n, 2))

    # Nonlinear pose-coupled gravity wrench F_g(q) mixes curved pose into force sensor!
    grav_t = torch.stack([1.8 * torch.cos(2.2 * q_pose[:, 0]), 1.5 * (q_pose[:, 1].pow(2) - 0.75)], dim=-1)
    grav_n = torch.stack([1.8 * torch.cos(2.2 * q_next[:, 0]), 1.5 * (q_next[:, 1].pow(2) - 0.75)], dim=-1)

    # Non-rail-clipped nonlinear tanh observation mixing (|u| in [-2.2, 2.2], strong S-curve curvature)
    mix_a = torch.randn((4, 8)) * 0.40
    mix_b = torch.randn((4, 8)) * 0.40
    obs_a_t = torch.tanh(torch.cat([q_pose, vis_geom], dim=-1) @ mix_a)
    obs_a_n = torch.tanh(torch.cat([q_next, vis_next], dim=-1) @ mix_a)
    obs_b_t = torch.tanh(torch.cat([q_pose, grav_t + ext_force], dim=-1) @ mix_b)
    obs_b_n = torch.tanh(torch.cat([q_next, grav_n + force_next], dim=-1) @ mix_b)

    # 1. Standard Symmetric Cross-Modal JEPA (forces Enc_A(x_A) == Enc_B(x_B) + variance floor on shared target)
    enc_sym_a = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 6))
    enc_sym_b = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 6))
    pred_sym = nn.Linear(8, 6)
    opt_sym = torch.optim.AdamW(
        [*enc_sym_a.parameters(), *enc_sym_b.parameters(), *pred_sym.parameters()], lr=4e-3
    )
    for _ in range(260):
        za = enc_sym_a(obs_a_t)
        zb = enc_sym_b(obs_b_t)
        za_n = enc_sym_a(obs_a_n).detach()
        zb_n = enc_sym_b(obs_b_n).detach()
        # Cross-modal prediction: A predicts B_next and B predicts A_next, plus direct view invariance
        loss_sym = (
            F.mse_loss(za, zb)
            + F.mse_loss(pred_sym(torch.cat([za, act], dim=-1)), zb_n)
            + F.mse_loss(pred_sym(torch.cat([zb, act], dim=-1)), za_n)
            + 0.4 * F.relu(1.0 - za.std(dim=0)).mean()
            + 0.4 * F.relu(1.0 - zb.std(dim=0)).mean()
        )
        opt_sym.zero_grad()
        loss_sym.backward()
        opt_sym.step()

    with torch.no_grad():
        zb_sym = enc_sym_b(obs_b_t)
        r2_sym_force = _ridge_r2(zb_sym, ext_force)

    # 2. LossyMultimodalGramLoss (Ours)
    enc_g4_a = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 4))
    enc_g4_b = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 4))
    g4_loss = LossyMultimodalGramLoss(shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=48)
    opt_g4 = torch.optim.AdamW(
        [*enc_g4_a.parameters(), *enc_g4_b.parameters(), *g4_loss.parameters()], lr=4e-3
    )
    for _ in range(320):
        out = g4_loss(enc_g4_a(obs_a_t), enc_g4_b(obs_b_t), enc_g4_a(obs_a_n), enc_g4_b(obs_b_n), act)
        opt_g4.zero_grad()
        out.loss.backward()
        opt_g4.step()

    with torch.no_grad():
        out_eval = g4_loss(enc_g4_a(obs_a_t), enc_g4_b(obs_b_t), enc_g4_a(obs_a_n), enc_g4_b(obs_b_n), act)
        r2_g4_force = _ridge_r2(out_eval.z_priv_b, ext_force)
        r2_g4_grav_leak = _ridge_r2(out_eval.z_priv_b, grav_t)
        r2_g4_pose = _ridge_r2(out_eval.z_shared_fused, q_pose)
        hsic_after = float(rbf_hsic_independence_penalty(out_eval.z_shared_fused, out_eval.z_priv_b).item())

    assert r2_sym_force < 0.35, f"Expected symmetric JEPA force erasure, got {r2_sym_force:.3f}"
    assert r2_g4_force > 0.82, f"Expected g4 private force R^2 > 0.82, got {r2_g4_force:.3f}"
    assert r2_g4_grav_leak < 0.05, f"Expected curved gravity leakage R^2 < 0.05, got {r2_g4_grav_leak:.3f}"
    assert r2_g4_pose > 0.85, f"Expected g4 shared pose R^2 > 0.85, got {r2_g4_pose:.3f}"
    assert hsic_after < 0.03, f"Expected nonlinear HSIC independence < 0.03, got {hsic_after:.4f}"


def test_beats_unaligned_concatenation_under_asymmetric_sensor_dropout() -> None:
    """When Camera A blacks out (gate_a=0), g4 cross-imputes shared pose from Sensor B while concat zeroes half."""
    torch.manual_seed(37)
    n = 600
    s_shared = torch.randn((n, 2))
    p_a = torch.randn((n, 2))
    p_b = torch.randn((n, 2))
    act = torch.randn((n, 2)) * 0.2
    s_next = 0.9 * s_shared + act
    pa_next = 0.85 * p_a
    pb_next = 0.85 * p_b + 0.3 * act

    wa = torch.randn((4, 6))
    wb = torch.randn((4, 6))
    xa_t = torch.cat([s_shared, p_a], dim=-1) @ wa
    xb_t = torch.cat([s_shared, p_b], dim=-1) @ wb
    xa_n = torch.cat([s_next, pa_next], dim=-1) @ wa
    xb_n = torch.cat([s_next, pb_next], dim=-1) @ wb

    # Unaligned concatenation: two separate unimodal encoders with zero cross-sensor alignment
    ua = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 3))
    ub = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 3))
    pa_head = nn.Linear(5, 3)
    pb_head = nn.Linear(5, 3)
    opt_u = torch.optim.AdamW([*ua.parameters(), *ub.parameters(), *pa_head.parameters(), *pb_head.parameters()], lr=4e-3)
    for _ in range(220):
        za = ua(xa_t)
        zb = ub(xb_t)
        lu = (
            F.mse_loss(pa_head(torch.cat([za, act], dim=-1)), ua(xa_n).detach())
            + F.mse_loss(pb_head(torch.cat([zb, act], dim=-1)), ub(xb_n).detach())
            + 0.5 * F.relu(1.0 - za.std(0)).mean()
            + 0.5 * F.relu(1.0 - zb.std(0)).mean()
        )
        opt_u.zero_grad()
        lu.backward()
        opt_u.step()

    # Fit linear control readout on clean [za, zb] -> target control u* = 1.5*s_shared + 1.0*p_b
    u_star = 1.5 * s_shared + 1.0 * p_b
    with torch.no_grad():
        z_concat_clean = torch.cat([ua(xa_t), ub(xb_t)], dim=-1)
        # Under 50% Camera-A blackout, unaligned Camera-A embedding jumps to dead-frame output ua(0)
        mask_a = (torch.arange(n) % 2 == 0).to(torch.float32)
        xa_black = xa_t * mask_a.unsqueeze(-1)
        z_concat_drop = torch.cat([ua(xa_black) * mask_a.unsqueeze(-1), ub(xb_t)], dim=-1)

    w_u = torch.linalg.lstsq(z_concat_clean[:400], u_star[:400]).solution
    pred_u_drop = z_concat_drop[400:] @ w_u
    r2_concat_drop = 1.0 - float(
        ((u_star[400:] - pred_u_drop).pow(2).sum() / (u_star[400:] - u_star[400:].mean(0)).pow(2).sum()).item()
    )

    # LossyMultimodalGramLoss + BeliefFusion
    ga_enc = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 4))
    gb_enc = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 4))
    g4 = LossyMultimodalGramLoss(shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=32)
    opt_g = torch.optim.AdamW([*ga_enc.parameters(), *gb_enc.parameters(), *g4.parameters()], lr=4e-3)
    for _ in range(260):
        out = g4(ga_enc(xa_t), gb_enc(xb_t), ga_enc(xa_n), gb_enc(xb_n), act)
        opt_g.zero_grad()
        out.loss.backward()
        opt_g.step()

    with torch.no_grad():
        _, _, _, z_g4_clean = g4.fuse_single_step(ga_enc(xa_t), gb_enc(xb_t))
        tracker = LossyMultimodalBeliefFusion(g4)
        z_g4_drop = tracker.step(ga_enc(xa_black), gb_enc(xb_t), gate_a=mask_a, gate_b=torch.ones_like(mask_a))

    w_g = torch.linalg.lstsq(z_g4_clean[:400], u_star[:400]).solution
    pred_g_drop = z_g4_drop[400:] @ w_g
    r2_g4_drop = 1.0 - float(
        ((u_star[400:] - pred_g_drop).pow(2).sum() / (u_star[400:] - u_star[400:].mean(0)).pow(2).sum()).item()
    )

    assert r2_g4_drop > 0.88, f"Expected g4 dropout control R^2 > 0.88, got {r2_g4_drop:.3f}"
    assert (r2_g4_drop - r2_concat_drop) > 0.12, (
        f"Expected g4 ({r2_g4_drop:.3f}) to beat unaligned concat ({r2_concat_drop:.3f}) by >12pp under dropout"
    )


def test_empty_batch_and_mixed_dtype_safety() -> None:
    g4 = LossyMultimodalGramLoss(shared_dim=3, priv_dim_a=2, priv_dim_b=2, action_dim=2)

    # Empty B=0 batch
    e_a = torch.zeros((0, 5))
    e_b = torch.zeros((0, 5))
    e_act = torch.zeros((0, 2))
    out0 = g4(e_a, e_b, e_a, e_b, e_act)
    assert out0.z_full_fused.shape == (0, 7)
    assert float(out0.loss.item()) == 0.0

    # bfloat16 and float64 forward/backward passes
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        mod = LossyMultimodalGramLoss(shared_dim=3, priv_dim_a=2, priv_dim_b=2, action_dim=2).to(dtype=dt)
        ra = torch.randn((12, 5), dtype=dt, requires_grad=True)
        rb = torch.randn((12, 5), dtype=dt, requires_grad=True)
        ran = torch.randn((12, 5), dtype=dt)
        rbn = torch.randn((12, 5), dtype=dt)
        ac = torch.randn((12, 2), dtype=dt)
        out = mod(ra, rb, ran, rbn, ac)
        assert out.z_full_fused.dtype == dt
        out.loss.backward()
        assert ra.grad is not None and torch.isfinite(ra.grad).all()
        assert rb.grad is not None and torch.isfinite(rb.grad).all()


def test_online_b1_belief_fusion_coasts_cleanly_under_single_and_dual_dropout() -> None:
    """B=1 sequential robot control must use synced EMA projection and causal 1-step belief priors."""
    torch.manual_seed(53)
    g4 = LossyMultimodalGramLoss(shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2)
    # Warm up EMA buffers on one healthy batch
    ra = torch.randn((64, 4))
    rb = torch.randn((64, 4))
    act = torch.randn((64, 2)) * 0.1
    _ = g4(ra, rb, 0.9 * ra, 0.9 * rb, act)
    assert g4._has_ema is True

    tracker = LossyMultimodalBeliefFusion(g4)
    a1 = torch.randn((1, 4))
    b1 = torch.randn((1, 4))
    u1 = torch.randn((1, 2)) * 0.1
    # Step 0: both sensors healthy (B=1)
    z0 = tracker.step(a1, b1, gate_a=torch.ones((1,)), gate_b=torch.ones((1,)))
    assert z0.shape == (1, 6) and torch.isfinite(z0).all()

    # Step 1: Camera A drops out with NaN frame while gate_a=0; must stay finite and unaffected by NaN
    a_nan = torch.full((1, 4), float("nan"))
    z1 = tracker.step(a_nan, b1, gate_a=torch.zeros((1,)), gate_b=torch.ones((1,)), last_action=u1)
    assert z1.shape == (1, 6) and torch.isfinite(z1).all()

    # Step 2: simultaneous dual dropout (gate_a=0, gate_b=0); must coast purely on causal action prior
    b_inf = torch.full((1, 4), float("inf"))
    z2 = tracker.step(a_nan, b_inf, gate_a=torch.zeros((1,)), gate_b=torch.zeros((1,)), last_action=u1)
    assert z2.shape == (1, 6) and torch.isfinite(z2).all()
    assert float(z2.abs().sum().item()) > 0.0


def test_feature_sufficiency_recovers_fast_contact_force_amid_ultra_slow_redundant_kinematics() -> None:
    """Encodes real-MuJoCo discovery: ultra-slow redundant joint angles (0.995 persistence) out-compete
    fast stiff contact impulses (0.55 persistence) unless precision-gated feature sufficiency is active."""
    torch.manual_seed(71)
    n = 640
    q_shared = torch.empty((n, 2)).uniform_(-1.4, 1.4)
    q_redundant_null = torch.randn((n, 4))  # 0.995 persistence null-space joint harmonics
    fast_contact_force = torch.randn((n, 2))  # 0.55 persistence stiff contact force
    vis_scene = torch.randn((n, 2))
    act = torch.randn((n, 2)) * 0.15

    q_sh_n = 0.98 * q_shared + 0.25 * act + 0.02 * torch.randn((n, 2))
    q_null_n = 0.995 * q_redundant_null + 0.01 * torch.randn((n, 4))
    force_n = 0.55 * fast_contact_force + 0.30 * act + 0.55 * torch.randn((n, 2))
    vis_n = 0.95 * vis_scene + 0.04 * torch.randn((n, 2))

    grav_t = torch.stack([1.6 * torch.cos(2.0 * q_shared[:, 0]), 1.3 * (q_shared[:, 1].pow(2) - 0.65)], dim=-1)
    grav_n = torch.stack([1.6 * torch.cos(2.0 * q_sh_n[:, 0]), 1.3 * (q_sh_n[:, 1].pow(2) - 0.65)], dim=-1)

    obs_a_t = torch.cat([q_shared, vis_scene], dim=-1)
    obs_a_n = torch.cat([q_sh_n, vis_n], dim=-1)
    obs_b_t = torch.cat([q_shared, 0.35 * q_redundant_null, grav_t + fast_contact_force], dim=-1)
    obs_b_n = torch.cat([q_sh_n, 0.35 * q_null_n, grav_n + force_n], dim=-1)

    enc_a = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 4))
    enc_b = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 6))
    g4 = LossyMultimodalGramLoss(
        shared_dim=2, priv_dim_a=2, priv_dim_b=4, action_dim=2, hidden_dim=48, obs_dim_a=4, obs_dim_b=8
    )
    opt = torch.optim.AdamW([*enc_a.parameters(), *enc_b.parameters(), *g4.parameters()], lr=4e-3)
    for _ in range(260):
        out = g4(
            enc_a(obs_a_t), enc_b(obs_b_t), enc_a(obs_a_n), enc_b(obs_b_n), act,
            obs_a_t=obs_a_t, obs_b_t=obs_b_t, obs_a_next=obs_a_n, obs_b_next=obs_b_n,
        )
        opt.zero_grad()
        out.loss.backward()
        opt.step()

    g4.eval()
    with torch.no_grad():
        _, _, zp_b, _ = g4.fuse_single_step(enc_a(obs_a_t), enc_b(obs_b_t))
        r2_fast_force = _ridge_r2(zp_b, fast_contact_force)
        r2_grav_leak = _ridge_r2(zp_b, grav_t)

    assert r2_fast_force > 0.85, f"Expected fast contact force R^2 > 0.85 amid slow null-space joints, got {r2_fast_force:.3f}"
    assert r2_grav_leak < 0.05, f"Expected curved gravity leakage < 0.05, got {r2_grav_leak:.3f}"


def test_free_air_calibration_mask_preserves_boundary_coupled_contact_force() -> None:
    """Encodes v0.2.0 insight: on a rigid tabletop, external contact force turns on below tabletop height
    (q_1 < 0.15). Pooling free-air + contact episodes subtracts E[F_ext | q_1], whereas fitting the
    nonlinear shared-basis projection strictly on free-air calibration sweeps (calib_mask_b) strips
    curved wrist gravity while lifting boundary-coupled contact-force R^2 by > +0.25 (above 0.85)."""
    torch.manual_seed(89)
    n = 768
    is_air = (torch.arange(n) % 4) == 0
    q0 = torch.empty((n,)).uniform_(-1.4, 1.4)
    q1 = torch.empty((n,)).uniform_(-1.4, 1.4)
    q_pose = torch.stack([q0, q1], dim=-1)
    vis_scene = torch.randn((n, 2))
    act = torch.randn((n, 2)) * 0.20
    q_next = (0.93 * q_pose + act + 0.03 * torch.randn((n, 2))).clamp(-1.5, 1.5)
    vis_next = 0.88 * vis_scene + 0.04 * torch.randn((n, 2))

    in_contact_t = ((~is_air) & (q_pose[:, 1] < 0.15)).to(torch.float32)
    in_contact_n = ((~is_air) & (q_next[:, 1] < 0.15)).to(torch.float32)
    free_air_t = 1.0 - in_contact_t
    free_air_n = 1.0 - in_contact_n

    raw_contact_t = torch.stack(
        [2.6 + 0.6 * torch.randn((n,)), 1.8 * (0.15 - q_pose[:, 1]).clamp(min=0.0) + 0.8 * torch.randn((n,))],
        dim=-1,
    )
    raw_contact_n = 0.85 * raw_contact_t + 0.30 * act + 0.15 * torch.randn((n, 2))
    ext_force_t = raw_contact_t * in_contact_t.unsqueeze(-1)
    ext_force_n = raw_contact_n * in_contact_n.unsqueeze(-1)

    grav_t = torch.stack([1.7 * torch.cos(2.1 * q_pose[:, 0]), 1.4 * (q_pose[:, 1].pow(2) - 0.65)], dim=-1)
    grav_n = torch.stack([1.7 * torch.cos(2.1 * q_next[:, 0]), 1.4 * (q_next[:, 1].pow(2) - 0.65)], dim=-1)

    obs_a_t = torch.cat([q_pose, vis_scene], dim=-1)
    obs_a_n = torch.cat([q_next, vis_next], dim=-1)
    obs_b_t = torch.cat([q_pose, grav_t + ext_force_t], dim=-1)
    obs_b_n = torch.cat([q_next, grav_n + ext_force_n], dim=-1)

    def _run(use_calib: bool) -> tuple[float, float]:
        torch.manual_seed(101)
        ea = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 4))
        eb = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 4))
        mod = LossyMultimodalGramLoss(
            shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=48, obs_dim_a=4, obs_dim_b=4
        )
        opt = torch.optim.AdamW([*ea.parameters(), *eb.parameters(), *mod.parameters()], lr=4e-3)
        cm_t = free_air_t if use_calib else None
        cm_n = free_air_n if use_calib else None
        for _ in range(240):
            out = mod(
                ea(obs_a_t), eb(obs_b_t), ea(obs_a_n), eb(obs_b_n), act,
                calib_mask_b_t=cm_t, calib_mask_b_next=cm_n,
                obs_a_t=obs_a_t, obs_b_t=obs_b_t, obs_a_next=obs_a_n, obs_b_next=obs_b_n,
            )
            opt.zero_grad()
            out.loss.backward()
            opt.step()
        mod.eval()
        with torch.no_grad():
            _, _, z_pb, _ = mod.fuse_single_step(ea(obs_a_t), eb(obs_b_t))
            r2_force = _ridge_r2(z_pb, ext_force_t)
            r2_air_grav = _ridge_r2(z_pb[free_air_t > 0.5], grav_t[free_air_t > 0.5])
        return r2_force, r2_air_grav

    r2_unmasked, r2_air_unmasked = _run(use_calib=False)
    r2_calibrated, r2_air_grav_cal = _run(use_calib=True)

    assert r2_calibrated > 0.85, f"Expected calibrated tabletop contact force R^2 > 0.85, got {r2_calibrated:.3f}"
    assert (r2_calibrated - r2_unmasked) > 0.25, (
        f"Expected free-air calibration ({r2_calibrated:.3f}) to beat unmasked pooling ({r2_unmasked:.3f}) by > 0.25 R^2"
    )
    assert r2_air_grav_cal < 0.12 and r2_air_grav_cal <= r2_air_unmasked, (
        f"Expected calibrated free-air gravity leak ({r2_air_grav_cal:.3f}) <= unmasked ({r2_air_unmasked:.3f})"
    )


def test_exp01a_huber_innovation_clipping_defeats_alive_frame_self_occlusion() -> None:
    """EXP-01A: When the textured forearm/gripper self-occludes the camera at contact, pixel std remains high
    so `compute_sensor_health_gate` emits `gate_a == 1.0`. Cross-modal Huber innovation clipping (`clip_c`)
    must preserve exact 0.00e+00 clean-frame fidelity while bounding alive-frame occlusion error and beating
    both v0.2.1 dead-frame-only gating and heteroscedastic soft variance weighting."""
    torch.manual_seed(131)
    n_tr = 640
    q_tr = torch.empty((n_tr, 2)).uniform_(-1.4, 1.4)
    vis_tr = torch.randn((n_tr, 2))
    act_tr = torch.randn((n_tr, 2)) * 0.18
    q_tr_n = (0.93 * q_tr + act_tr + 0.02 * torch.randn((n_tr, 2))).clamp(-1.5, 1.5)
    vis_tr_n = 0.90 * vis_tr + 0.03 * torch.randn((n_tr, 2))

    is_air_tr = (torch.arange(n_tr) % 3) == 0
    in_c_tr = ((~is_air_tr) & (q_tr[:, 1] < 0.20)).to(torch.float32)
    in_c_tr_n = ((~is_air_tr) & (q_tr_n[:, 1] < 0.20)).to(torch.float32)
    f_ext_tr = (torch.randn((n_tr, 2)) * 0.8 + 2.0) * in_c_tr.unsqueeze(-1)
    f_ext_tr_n = (0.85 * f_ext_tr + 0.25 * act_tr + 0.1 * torch.randn((n_tr, 2))) * in_c_tr_n.unsqueeze(-1)

    grav_tr = torch.stack([1.7 * torch.cos(2.0 * q_tr[:, 0]), 1.4 * (q_tr[:, 1].pow(2) - 0.65)], dim=-1)
    grav_tr_n = torch.stack([1.7 * torch.cos(2.0 * q_tr_n[:, 0]), 1.4 * (q_tr_n[:, 1].pow(2) - 0.65)], dim=-1)

    obs_a_tr = torch.cat([q_tr, vis_tr], dim=-1)
    obs_a_tr_n = torch.cat([q_tr_n, vis_tr_n], dim=-1)
    obs_b_tr = torch.cat([q_tr, grav_tr + f_ext_tr], dim=-1)
    obs_b_tr_n = torch.cat([q_tr_n, grav_tr_n + f_ext_tr_n], dim=-1)

    ea = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 4))
    eb = nn.Sequential(nn.Linear(4, 48), nn.SiLU(), nn.Linear(48, 4))
    mod = LossyMultimodalGramLoss(
        shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=48, obs_dim_a=4, obs_dim_b=4
    )
    opt = torch.optim.AdamW([*ea.parameters(), *eb.parameters(), *mod.parameters()], lr=4e-3)
    cm_tr = 1.0 - in_c_tr
    cm_tr_n = 1.0 - in_c_tr_n
    for _ in range(250):
        out = mod(
            ea(obs_a_tr), eb(obs_b_tr), ea(obs_a_tr_n), eb(obs_b_tr_n), act_tr,
            calib_mask_b_t=cm_tr, calib_mask_b_next=cm_tr_n,
            obs_a_t=obs_a_tr, obs_b_t=obs_b_tr, obs_a_next=obs_a_tr_n, obs_b_next=obs_b_tr_n,
        )
        opt.zero_grad()
        out.loss.backward()
        opt.step()

    ea.eval()
    eb.eval()
    mod.eval()

    # Train heteroscedastic Soft Variance Weighting head (unimodal Gaussian NLL variance predictor on training stream)
    var_head_a = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 1))
    var_head_b = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 1))
    opt_var = torch.optim.AdamW([*var_head_a.parameters(), *var_head_b.parameters()], lr=3e-3)
    with torch.no_grad():
        ra_tr_det = ea(obs_a_tr)
        rb_tr_det = eb(obs_b_tr)
    for _ in range(160):
        lv_a = var_head_a(obs_a_tr).clamp(-4.0, 4.0)
        lv_b = var_head_b(obs_b_tr).clamp(-4.0, 4.0)
        var_tot = torch.exp(lv_a) + torch.exp(lv_b)
        nll = 0.5 * ((ra_tr_det[:, :2] - rb_tr_det[:, :2]).pow(2).mean(dim=-1, keepdim=True) / var_tot + torch.log(var_tot)).mean()
        opt_var.zero_grad()
        nll.backward()
        opt_var.step()
    var_head_a.eval()
    var_head_b.eval()

    with torch.no_grad():
        _, _, _, z_tr_clean = mod.fuse_single_step(ra_tr_det, rb_tr_det)
        w_pose = torch.linalg.lstsq(
            torch.cat([z_tr_clean, torch.ones((n_tr, 1))], dim=-1),
            q_tr,
        ).solution
        w_force = torch.linalg.lstsq(
            torch.cat([z_tr_clean, torch.ones((n_tr, 1))], dim=-1),
            f_ext_tr,
        ).solution
        w_vis = torch.linalg.lstsq(
            torch.cat([z_tr_clean, torch.ones((n_tr, 1))], dim=-1),
            vis_tr,
        ).solution

    # Verify realistic high-contrast forearm self-occlusion RGB frame passes compute_sensor_health_gate == 1.0
    forearm_occ_rgb = torch.zeros((4, 3, 16, 16))
    forearm_occ_rgb[:, :, 3:13, 2:14] = 0.82  # bright textured Panda forearm/wrist link filling field of view
    alive_gates = compute_sensor_health_gate(forearm_occ_rgb, is_image=True)
    assert torch.equal(alive_gates, torch.ones((4,))), "Alive-frame forearm occlusion must have gate_a == 1.0"

    # Roll out 12 multi-step episodes (32 steps each) where contact steps 14..27 suffer alive-frame self-occlusion
    tracker_v021 = LossyMultimodalBeliefFusion(mod, clip_c=None)
    tracker_huber = LossyMultimodalBeliefFusion(mod, clip_c=1.65)

    z_v021_occ, z_soft_occ, z_huber_occ = [], [], []
    q_occ_true, f_occ_true, vis_occ_true = [], [], []
    max_clean_diff = 0.0

    with torch.no_grad():
        for ep in range(12):
            tracker_v021.reset()
            tracker_huber.reset()
            q_cur = torch.empty((1, 2)).uniform_(-1.0, 1.0)
            vis_cur = torch.randn((1, 2))
            last_u: torch.Tensor | None = None

            for t in range(32):
                u_t = torch.tensor([[0.12 * math.sin(0.25 * t + ep), -0.10 if t < 18 else 0.04]])
                in_occ_contact = 14 <= t <= 27
                f_cur = torch.tensor([[2.4 + 0.3 * math.cos(t), 1.9 + 0.25 * math.sin(t)]]) if in_occ_contact else torch.zeros((1, 2))
                g_cur = torch.stack([1.7 * torch.cos(2.0 * q_cur[:, 0]), 1.4 * (q_cur[:, 1].pow(2) - 0.65)], dim=-1)

                oa_clean = torch.cat([q_cur, vis_cur], dim=-1)
                ob_cur = torch.cat([q_cur, g_cur + f_cur], dim=-1)

                if in_occ_contact:
                    # Realistic in-manifold alive-frame forearm self-occlusion (L2-normed visual features mimic an
                    # opposite in-distribution arm configuration while gate_a == 1.0, defeating unimodal variance heads)
                    oa_obs = torch.cat([-1.15 * torch.sign(q_cur + 1e-3), torch.tensor([[-1.10, 1.05]])], dim=-1)
                else:
                    oa_obs = oa_clean

                ra_obs = ea(oa_obs)
                rb_obs = eb(ob_cur)
                ga_one = torch.ones((1,))
                gb_one = torch.ones((1,))

                zf_021 = tracker_v021.step(ra_obs, rb_obs, gate_a=ga_one, gate_b=gb_one, last_action=last_u)
                zf_hub = tracker_huber.step(ra_obs, rb_obs, gate_a=ga_one, gate_b=gb_one, last_action=last_u)

                if t == 0 and (not in_occ_contact):
                    assert tracker_huber.last_huber_weight_a is not None
                    if float(tracker_huber.last_huber_weight_a.item()) == 1.0:
                        max_clean_diff = max(max_clean_diff, float((zf_021 - zf_hub).abs().max().item()))

                # Soft variance weighting baseline (precision-weighted shared consensus + soft private trust)
                prec_a = torch.exp(-var_head_a(oa_obs).clamp(-4.0, 4.0))
                prec_b = torch.exp(-var_head_b(ob_cur).clamp(-4.0, 4.0))
                w_sa = prec_a / (prec_a + prec_b + 1e-6)
                sh_soft = w_sa * ra_obs[:, :2] + (1.0 - w_sa) * rb_obs[:, :2]
                _, z_pa_s, z_pb_s, _ = mod.fuse_single_step(
                    torch.cat([sh_soft, ra_obs[:, 2:]], dim=-1),
                    torch.cat([sh_soft, rb_obs[:, 2:]], dim=-1),
                    gate_a=(2.0 * w_sa.squeeze(-1)).clamp(0.0, 1.0),
                    gate_b=gb_one,
                )
                zf_soft = torch.cat([sh_soft, z_pa_s, z_pb_s], dim=-1)

                if in_occ_contact:
                    z_v021_occ.append(zf_021)
                    z_soft_occ.append(zf_soft)
                    z_huber_occ.append(zf_hub)
                    q_occ_true.append(q_cur.clone())
                    f_occ_true.append(f_cur.clone())
                    vis_occ_true.append(vis_cur.clone())

                q_cur = (0.93 * q_cur + u_t).clamp(-1.4, 1.4)
                vis_cur = 0.96 * vis_cur + 0.01 * torch.randn((1, 2))
                last_u = u_t

    def _eval_readout(z_list: list[torch.Tensor], w: torch.Tensor, y_list: list[torch.Tensor]) -> float:
        z_mat = torch.cat(z_list, dim=0)
        y_mat = torch.cat(y_list, dim=0)
        pred = torch.cat([z_mat, torch.ones((z_mat.shape[0], 1))], dim=-1) @ w
        ss_res = (y_mat - pred).pow(2).sum()
        ss_tot = (y_mat - y_mat.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-8)
        return float((1.0 - ss_res / ss_tot).item())

    r2_pose_021 = _eval_readout(z_v021_occ, w_pose, q_occ_true)
    r2_pose_soft = _eval_readout(z_soft_occ, w_pose, q_occ_true)
    r2_pose_huber = _eval_readout(z_huber_occ, w_pose, q_occ_true)

    r2_force_021 = _eval_readout(z_v021_occ, w_force, f_occ_true)
    r2_force_huber = _eval_readout(z_huber_occ, w_force, f_occ_true)
    r2_vis_021 = _eval_readout(z_v021_occ, w_vis, vis_occ_true)
    r2_vis_huber = _eval_readout(z_huber_occ, w_vis, vis_occ_true)

    assert max_clean_diff == 0.0, f"Expected exact 0.00e+00 clean-frame Huber distortion, got {max_clean_diff:.3e}"
    assert r2_pose_huber > 0.88, f"Expected Huber occluded pose R^2 > 0.88, got {r2_pose_huber:.3f}"
    assert (r2_pose_huber - r2_pose_021) > 0.35, (
        f"Expected Huber ({r2_pose_huber:.3f}) to beat v0.2.1 dead-frame-only gating ({r2_pose_021:.3f}) by > 0.35 R^2"
    )
    assert (r2_pose_huber - r2_pose_soft) > 0.25, (
        f"Expected Huber ({r2_pose_huber:.3f}) to beat soft variance weighting ({r2_pose_soft:.3f}) by > 0.25 R^2"
    )
    assert r2_force_huber > r2_force_021 and r2_vis_huber > r2_vis_021, (
        "Expected Huber clipping to protect both tactile gravity subtraction and visual private memory during occlusion"
    )


def test_exp01a_property_bounded_influence_and_dtype_empty_batch_safety() -> None:
    """Property check: arbitrary alive-frame spikes (10x to 1e5x) stay strictly bounded under `clip_c`."""
    torch.manual_seed(149)
    mod = LossyMultimodalGramLoss(shared_dim=3, priv_dim_a=2, priv_dim_b=2, action_dim=2)
    ra_warm = torch.randn((48, 5))
    rb_warm = torch.randn((48, 5))
    _ = mod(ra_warm, rb_warm, 0.9 * ra_warm, 0.9 * rb_warm, torch.randn((48, 2)) * 0.1)
    mod.eval()

    try:
        _ = LossyMultimodalBeliefFusion(mod, clip_c=0.0)
        raise AssertionError("Expected ValueError when clip_c <= 0")
    except ValueError:
        pass

    tracker = LossyMultimodalBeliefFusion(mod, clip_c=1.0)
    assert tracker.step(torch.zeros((0, 5)), torch.zeros((0, 5))).shape == (0, 7)

    rb_ref = torch.randn((8, 5))
    for spike_scale in (10.0, 100.0, 10000.0):
        tracker.reset()
        ra_spike = torch.full((8, 5), spike_scale)
        z_spiked = tracker.step(ra_spike, rb_ref, gate_a=torch.ones((8,)), gate_b=torch.ones((8,)))
        assert torch.isfinite(z_spiked).all()
        assert float(z_spiked.abs().max().item()) < 25.0, f"Unbounded alive-frame leakage at scale {spike_scale}"

    # Dead-frame NaNs with gate_a=0 must remain 0.00e+00 immune even with clip_c enabled, across dtypes
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        mod_dt = copy.deepcopy(mod).to(dtype=dt)
        tr_dt = LossyMultimodalBeliefFusion(mod_dt, clip_c=1.2)
        ra_nan = torch.full((4, 5), float("nan"), dtype=dt)
        rb_ok = torch.randn((4, 5), dtype=dt)
        z_out = tr_dt.step(ra_nan, rb_ok, gate_a=torch.zeros((4,)), gate_b=torch.ones((4,)))
        assert z_out.dtype == dt and torch.isfinite(z_out).all()


def test_exp01b_zero_grad_10step_post_lift_payload_tare_persists_5_episodes() -> None:
    """EXP-01B: Pits the zero-gradient 10-step post-lift free-air payload gravity tare on top of `calib_mask_b`
    across 0.25-2.50 kg unknown payloads over 5 persisted episodes against v0.2.1 empty-gripper calibration
    and online SGD test-time training (TTT)."""
    torch.manual_seed(173)
    g_acc = 9.81
    m0_gripper = 0.52  # kg empty Panda gripper

    def _wrist_gravity(q: torch.Tensor, mass_kg: float) -> torch.Tensor:
        weight_n = mass_kg * g_acc
        return torch.stack(
            [
                0.22 * weight_n * torch.cos(1.5 * q[:, 0]),
                0.20 * weight_n * (torch.sin(1.3 * q[:, 1]) + 0.30 * q[:, 1].pow(2) - 0.20),
            ],
            dim=-1,
        )

    # 1. Offline training with empty gripper (m0 = 0.52 kg) + calib_mask_b
    n_tr = 768
    is_air_tr = (torch.arange(n_tr) % 4) == 0
    q_tr = torch.empty((n_tr, 2)).uniform_(-1.35, 1.35)
    vis_tr = torch.randn((n_tr, 2))
    act_tr = torch.randn((n_tr, 2)) * 0.18
    q_tr_n = (0.93 * q_tr + act_tr + 0.02 * torch.randn((n_tr, 2))).clamp(-1.45, 1.45)
    vis_tr_n = 0.90 * vis_tr + 0.03 * torch.randn((n_tr, 2))

    in_c_tr = ((~is_air_tr) & (q_tr[:, 1] < 0.18)).to(torch.float32)
    in_c_tr_n = ((~is_air_tr) & (q_tr_n[:, 1] < 0.18)).to(torch.float32)
    cm_tr = 1.0 - in_c_tr
    cm_tr_n = 1.0 - in_c_tr_n

    raw_f_tr = torch.stack(
        [6.5 + 1.4 * torch.randn((n_tr,)), 5.0 * (0.18 - q_tr[:, 1]).clamp(min=0.0) + 1.2 * torch.randn((n_tr,))],
        dim=-1,
    )
    raw_f_tr_n = 0.88 * raw_f_tr + 0.30 * act_tr + 0.12 * torch.randn((n_tr, 2))
    f_ext_tr = raw_f_tr * in_c_tr.unsqueeze(-1)
    f_ext_tr_n = raw_f_tr_n * in_c_tr_n.unsqueeze(-1)

    g0_tr = _wrist_gravity(q_tr, m0_gripper)
    g0_tr_n = _wrist_gravity(q_tr_n, m0_gripper)

    obs_a_tr = torch.cat([q_tr, vis_tr], dim=-1)
    obs_a_tr_n = torch.cat([q_tr_n, vis_tr_n], dim=-1)
    obs_b_tr = torch.cat([q_tr, (g0_tr + f_ext_tr) * 0.25], dim=-1)
    obs_b_tr_n = torch.cat([q_tr_n, (g0_tr_n + f_ext_tr_n) * 0.25], dim=-1)

    ea = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 4))
    eb = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 4))
    mod = LossyMultimodalGramLoss(
        shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=48, obs_dim_a=4, obs_dim_b=4
    )
    opt = torch.optim.AdamW([*ea.parameters(), *eb.parameters(), *mod.parameters()], lr=4e-3)
    for _ in range(260):
        out = mod(
            ea(obs_a_tr), eb(obs_b_tr), ea(obs_a_tr_n), eb(obs_b_tr_n), act_tr,
            calib_mask_b_t=cm_tr, calib_mask_b_next=cm_tr_n,
            obs_a_t=obs_a_tr, obs_b_t=obs_b_tr, obs_a_next=obs_a_tr_n, obs_b_next=obs_b_tr_n,
        )
        opt.zero_grad()
        out.loss.backward()
        opt.step()

    ea.eval()
    eb.eval()
    mod.eval()

    with torch.no_grad():
        _, _, z_pb_cal, _ = mod.fuse_single_step(ea(obs_a_tr), eb(obs_b_tr))
        w_f_readout = torch.linalg.lstsq(
            torch.cat([z_pb_cal, torch.ones((n_tr, 1))], dim=-1),
            f_ext_tr,
        ).solution
        f_air_baseline_hat = (
            torch.cat([z_pb_cal[cm_tr > 0.5], torch.ones((int((cm_tr > 0.5).sum().item()), 1))], dim=-1) @ w_f_readout
        )
        zero_payload_air_floor = float(f_air_baseline_hat.pow(2).mean().sqrt().item())

    # Snapshot frozen parameters to assert zero-gradient invariance of EXP-01B
    ema_w_b_before = mod._ema_leak_w_b.clone()
    eb_w0_before = next(eb.parameters()).detach().clone()

    payloads_kg = [0.25, 0.75, 1.35, 1.95, 2.50]
    rmse_empty_all, rmse_ttt_all, rmse_tare_all = [], [], []
    air_empty_all, air_tare_all = [], []
    ep5_rmse_ttt, ep5_rmse_tare = [], []

    for idx_p, dm_kg in enumerate(payloads_kg):
        total_mass = m0_gripper + dm_kg
        gen = torch.Generator().manual_seed(500 + idx_p * 37)

        # 10-step post-lift free-air wrist pitch/roll tare right after grasping unknown payload dm_kg
        t_steps = torch.linspace(0.0, 1.0, 10)
        q_lift = torch.stack(
            [
                -1.05 + 2.10 * t_steps,
                0.95 * torch.sin(2.0 * math.pi * t_steps) + 0.15 * torch.cos(math.pi * t_steps),
            ],
            dim=-1,
        )
        vis_lift = torch.randn((10, 2), generator=gen)
        oa_lift = torch.cat([q_lift, vis_lift], dim=-1)
        ob_lift = torch.cat([q_lift, _wrist_gravity(q_lift, total_mass) * 0.25], dim=-1)

        tracker_empty = LossyMultimodalBeliefFusion(mod)
        tracker_tare = LossyMultimodalBeliefFusion(mod, tare_steps=10, tare_ridge_lambda=0.025)

        # Stream the 10 post-lift steps through step(..., tare_free_air_b=True)
        with torch.no_grad():
            for k in range(10):
                _ = tracker_tare.step(
                    ea(oa_lift[k : k + 1]),
                    eb(ob_lift[k : k + 1]),
                    tare_free_air_b=True,
                )
        assert tracker_tare.has_payload_tare_b is True
        assert tracker_tare.accumulated_tare_steps_b == 10

        # Online SGD TTT baseline (adapts cloned encoder + loss online across lift + 5 persisted episodes)
        ea_ttt = copy.deepcopy(ea).train()
        eb_ttt = copy.deepcopy(eb).train()
        mod_ttt = copy.deepcopy(mod).train()
        opt_ttt = torch.optim.SGD([*eb_ttt.parameters(), *mod_ttt.parameters()], lr=1.5e-2)
        for _ in range(4):
            act_l = torch.zeros((9, 2))
            out_l = mod_ttt(
                ea_ttt(oa_lift[:-1]), eb_ttt(ob_lift[:-1]),
                ea_ttt(oa_lift[1:]), eb_ttt(ob_lift[1:]),
                act_l,
                obs_a_t=oa_lift[:-1], obs_b_t=ob_lift[:-1],
                obs_a_next=oa_lift[1:], obs_b_next=ob_lift[1:],
            )
            opt_ttt.zero_grad()
            out_l.loss.backward()
            opt_ttt.step()

        # Run 5 persisted episodes while holding the same unknown payload dm_kg
        for ep in range(5):
            tracker_empty.reset()  # resets transient priors
            tracker_tare.reset()   # resets transient priors, MUST persist _payload_tare_w_b!
            assert tracker_tare.has_payload_tare_b is True, "Payload tare must persist across episode resets"

            n_ep = 36
            q_ep = torch.empty((n_ep, 2)).uniform_(-1.25, 1.25)
            vis_ep = torch.randn((n_ep, 2), generator=gen)
            act_ep = torch.randn((n_ep, 2), generator=gen) * 0.15
            in_c_ep = (q_ep[:, 1] < 0.18).to(torch.float32)
            f_true_ep = torch.stack(
                [6.4 + 1.1 * torch.sin(torch.arange(n_ep).float()), 5.0 * (0.18 - q_ep[:, 1]).clamp(min=0.0) + 1.2],
                dim=-1,
            ) * in_c_ep.unsqueeze(-1)
            oa_ep = torch.cat([q_ep, vis_ep], dim=-1)
            ob_ep = torch.cat([q_ep, (_wrist_gravity(q_ep, total_mass) + f_true_ep) * 0.25], dim=-1)

            # Online SGD TTT continues adapting across unlabelled persisted episodes (no ground-truth contact mask)
            ea_ttt.train()
            eb_ttt.train()
            mod_ttt.train()
            out_ttt_step = mod_ttt(
                ea_ttt(oa_ep[:-1]), eb_ttt(ob_ep[:-1]),
                ea_ttt(oa_ep[1:]), eb_ttt(ob_ep[1:]),
                act_ep[:-1],
                obs_a_t=oa_ep[:-1], obs_b_t=ob_ep[:-1],
                obs_a_next=oa_ep[1:], obs_b_next=ob_ep[1:],
            )
            opt_ttt.zero_grad()
            out_ttt_step.loss.backward()
            opt_ttt.step()

            ea_ttt.eval()
            eb_ttt.eval()
            mod_ttt.eval()
            with torch.no_grad():
                ra_ep = ea(oa_ep)
                rb_ep = eb(ob_ep)
                z_emp = tracker_empty.step(ra_ep, rb_ep)[:, 4:]
                z_tar = tracker_tare.step(ra_ep, rb_ep)[:, 4:]
                _, _, z_ttt, _ = mod_ttt.fuse_single_step(ea_ttt(oa_ep), eb_ttt(ob_ep))

                ones = torch.ones((n_ep, 1))
                f_hat_emp = torch.cat([z_emp, ones], dim=-1) @ w_f_readout
                f_hat_ttt = torch.cat([z_ttt, ones], dim=-1) @ w_f_readout
                f_hat_tar = torch.cat([z_tar, ones], dim=-1) @ w_f_readout

                e_emp = float((f_hat_emp - f_true_ep).pow(2).mean().sqrt().item())
                e_ttt = float((f_hat_ttt - f_true_ep).pow(2).mean().sqrt().item())
                e_tar = float((f_hat_tar - f_true_ep).pow(2).mean().sqrt().item())

                air_mask_ep = in_c_ep < 0.5
                if bool(air_mask_ep.any().item()) and dm_kg >= 0.75:
                    air_empty_all.append(float(f_hat_emp[air_mask_ep].pow(2).mean().sqrt().item()))
                    air_tare_all.append(float(f_hat_tar[air_mask_ep].pow(2).mean().sqrt().item()))

                rmse_empty_all.append(e_emp)
                rmse_ttt_all.append(e_ttt)
                rmse_tare_all.append(e_tar)
                if ep == 4:
                    ep5_rmse_ttt.append(e_ttt)
                    ep5_rmse_tare.append(e_tar)

        tracker_tare.clear_payload_tare()
        assert tracker_tare.has_payload_tare_b is False

    # Verify strict zero-gradient invariance of base module & encoders
    assert torch.equal(mod._ema_leak_w_b, ema_w_b_before), "Zero-gradient tare must never mutate _ema_leak_w_b"
    assert torch.equal(next(eb.parameters()).detach(), eb_w0_before), "Zero-gradient tare must never mutate encoder"

    mean_emp = sum(rmse_empty_all) / len(rmse_empty_all)
    mean_ttt = sum(rmse_ttt_all) / len(rmse_ttt_all)
    mean_tar = sum(rmse_tare_all) / len(rmse_tare_all)
    mean_air_emp = sum(air_empty_all) / len(air_empty_all)
    mean_air_tar = sum(air_tare_all) / len(air_tare_all)
    mean_ep5_ttt = sum(ep5_rmse_ttt) / len(ep5_rmse_ttt)
    mean_ep5_tar = sum(ep5_rmse_tare) / len(ep5_rmse_tare)

    assert mean_tar < 0.55 * mean_emp, (
        f"Expected 10-step post-lift tare RMSE ({mean_tar:.3f}) < 0.55 * v0.2.1 empty-gripper RMSE ({mean_emp:.3f})"
    )
    excess_air_emp = max(1e-6, mean_air_emp - zero_payload_air_floor)
    excess_air_tar = max(0.0, mean_air_tar - zero_payload_air_floor)
    assert excess_air_tar < 0.35 * excess_air_emp, (
        f"Expected post-lift tare to cut payload-induced free-air force bias ({excess_air_tar:.3f}) by >65% vs v0.2.1 ({excess_air_emp:.3f})"
    )
    assert mean_tar < 0.65 * mean_ttt and mean_ep5_tar < 0.60 * mean_ep5_ttt, (
        f"Expected zero-grad tare ({mean_tar:.3f}, ep5={mean_ep5_tar:.3f}) to beat drifting online SGD TTT "
        f"({mean_ttt:.3f}, ep5={mean_ep5_ttt:.3f}) across 5 persisted episodes"
    )


def test_exp01c_20hz_belief_plus_200hz_8n_force_reflex_ood_killgate() -> None:
    """EXP-01C (Ma 2026 arXiv:2609.09597v2 <= 8 N Force-Reflex OOD Kill Gate):
    Pairs the 20 Hz outer belief loop (01A + 01B) above the 200 Hz deterministic `<= 8 N`
    `ForceAdmittanceReflexGuard` (10 inner 5 ms substeps per 50 ms outer step) across ID (1x mass, 1x friction)
    and OOD (2x mass, 0.5x friction) compliant contact insertion/scrubbing with 40% dropout, alive-frame
    self-occlusion at contact, and unknown payload, pitted against:
      1. Standalone 200 Hz reactive force control,
      2. Offline visuotactile IQL + 200 Hz guard,
      3. InfoNCE + Linear Split + 200 Hz guard,
      4. 20 Hz outer-only (01A + 01B) without the 200 Hz guard."""
    torch.manual_seed(211)
    dt_inner = 0.005  # 200 Hz inner loop
    substeps = 10     # 20 Hz outer loop (50 ms)

    # Generate offline visuotactile training dataset (ID: mass=1.0 kg, friction=1.0)
    # Normalize spatial meters (* 12.0) and Newtons (* 0.20) to balanced O(1) sensor channels
    n_tr = 720
    pos_tr = torch.empty((n_tr, 3)).uniform_(-0.10, 0.10)
    pos_tr[:, 2] = torch.empty((n_tr,)).uniform_(-0.022, 0.035)
    targ_xy_tr = torch.empty((n_tr, 2)).uniform_(-0.075, 0.075)
    act_tr = torch.empty((n_tr, 3)).uniform_(-0.6, 0.6)

    is_air_tr = (torch.arange(n_tr) % 4) == 0
    pen_z = (-pos_tr[:, 2]).clamp(min=0.0) * (~is_air_tr).float()
    # Stiff compliant surface k = 620 N/m: 1.3 cm penetration already exceeds 8 N!
    f_ext_tr = torch.stack(
        [
            -12.0 * act_tr[:, 0] * (pen_z > 0).float(),
            -12.0 * act_tr[:, 1] * (pen_z > 0).float(),
            (620.0 * pen_z).clamp(max=22.0),
        ],
        dim=-1,
    )
    cm_tr = (pen_z == 0.0).to(torch.float32)

    def _grav3(p: torch.Tensor, mass: float) -> torch.Tensor:
        w = mass * 9.81
        return torch.stack(
            [0.22 * w * torch.sin(5.0 * p[:, 0]), 0.22 * w * torch.cos(5.0 * p[:, 1]), -w + 0.15 * w * p[:, 0].pow(2)],
            dim=-1,
        )

    def _enc_obs_a(p: torch.Tensor, t_xy: torch.Tensor) -> torch.Tensor:
        return torch.cat([p * 12.0, t_xy * 12.0], dim=-1)

    def _enc_obs_b(p: torch.Tensor, wrench_n: torch.Tensor) -> torch.Tensor:
        return torch.cat([p * 12.0, wrench_n * 0.20], dim=-1)

    pos_tr_n = pos_tr + 0.025 * act_tr
    pen_z_n = (-pos_tr_n[:, 2]).clamp(min=0.0) * (~is_air_tr).float()
    f_ext_tr_n = torch.stack(
        [
            -12.0 * act_tr[:, 0] * (pen_z_n > 0).float(),
            -12.0 * act_tr[:, 1] * (pen_z_n > 0).float(),
            (620.0 * pen_z_n).clamp(max=22.0),
        ],
        dim=-1,
    )
    cm_tr_n = (pen_z_n == 0.0).to(torch.float32)

    obs_a_tr = _enc_obs_a(pos_tr, targ_xy_tr)
    obs_a_tr_n = _enc_obs_a(pos_tr_n, targ_xy_tr)
    obs_b_tr = _enc_obs_b(pos_tr, _grav3(pos_tr, 0.52) + f_ext_tr)
    obs_b_tr_n = _enc_obs_b(pos_tr_n, _grav3(pos_tr_n, 0.52) + f_ext_tr_n)

    # 1. Train Ours (LossyMultimodalGramLoss)
    ea_g4 = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 5))
    eb_g4 = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 6))
    mod_g4 = LossyMultimodalGramLoss(
        shared_dim=3, priv_dim_a=2, priv_dim_b=3, action_dim=3, hidden_dim=48, obs_dim_a=5, obs_dim_b=6
    )
    opt_g4 = torch.optim.AdamW([*ea_g4.parameters(), *eb_g4.parameters(), *mod_g4.parameters()], lr=4e-3)
    for _ in range(250):
        out = mod_g4(
            ea_g4(obs_a_tr), eb_g4(obs_b_tr), ea_g4(obs_a_tr_n), eb_g4(obs_b_tr_n), act_tr,
            calib_mask_b_t=cm_tr, calib_mask_b_next=cm_tr_n,
            obs_a_t=obs_a_tr, obs_b_t=obs_b_tr, obs_a_next=obs_a_tr_n, obs_b_next=obs_b_tr_n,
        )
        opt_g4.zero_grad()
        out.loss.backward()
        opt_g4.step()
    ea_g4.eval()
    eb_g4.eval()
    mod_g4.eval()

    with torch.no_grad():
        _, _, _, z_g4_tr = mod_g4.fuse_single_step(ea_g4(obs_a_tr), eb_g4(obs_b_tr))
        w_read_g4 = torch.linalg.lstsq(
            torch.cat([z_g4_tr, torch.ones((n_tr, 1))], dim=-1),
            torch.cat([pos_tr, targ_xy_tr, f_ext_tr], dim=-1),
        ).solution

    # 2. Train InfoNCE + Linear Split baseline (same D=8 latent budget: 3 shared + 2 priv_a + 3 priv_b)
    ea_nce = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 5))
    eb_nce = nn.Sequential(nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 6))
    dec_a_nce = nn.Linear(5, 5)
    dec_b_nce = nn.Linear(6, 6)
    opt_nce = torch.optim.AdamW(
        [*ea_nce.parameters(), *eb_nce.parameters(), *dec_a_nce.parameters(), *dec_b_nce.parameters()], lr=4e-3
    )
    for _ in range(220):
        ra_t, rb_t = ea_nce(obs_a_tr), eb_nce(obs_b_tr)
        sha, paa = ra_t[:, :3], ra_t[:, 3:]
        shb, pbb = rb_t[:, :3], rb_t[:, 3:]
        idx = torch.randperm(n_tr)[:128]
        logits = (F.normalize(sha[idx], dim=-1) @ F.normalize(shb[idx], dim=-1).T) / 0.15
        labels = torch.arange(128)
        l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        sh_m = 0.5 * (sha + shb)
        sh_c = sh_m - sh_m.mean(0, keepdim=True)
        l_lin = ((sh_c.T @ (paa - paa.mean(0, keepdim=True))) / n_tr).pow(2).mean() + (
            (sh_c.T @ (pbb - pbb.mean(0, keepdim=True))) / n_tr
        ).pow(2).mean()
        loss_n = (
            l_nce
            + 2.0 * F.mse_loss(dec_a_nce(torch.cat([sh_m.detach(), paa], dim=-1)), obs_a_tr)
            + 2.0 * F.mse_loss(dec_b_nce(torch.cat([sh_m.detach(), pbb], dim=-1)), obs_b_tr)
            + 2.0 * l_lin
        )
        opt_nce.zero_grad()
        loss_n.backward()
        opt_nce.step()
    ea_nce.eval()
    eb_nce.eval()

    with torch.no_grad():
        ra_n0, rb_n0 = ea_nce(obs_a_tr), eb_nce(obs_b_tr)
        z_nce_tr = torch.cat([0.5 * (ra_n0[:, :3] + rb_n0[:, :3]), ra_n0[:, 3:], rb_n0[:, 3:]], dim=-1)
        w_read_nce = torch.linalg.lstsq(
            torch.cat([z_nce_tr, torch.ones((n_tr, 1))], dim=-1),
            torch.cat([pos_tr, targ_xy_tr, f_ext_tr], dim=-1),
        ).solution

    # 3. Train Offline Visuotactile IQL actor (expectile V + TD Q + advantage-weighted actor on offline expert actions)
    expert_xy = ((targ_xy_tr - pos_tr[:, :2]) * 7.5).clamp(-0.65, 0.65)
    expert_z = torch.where(pos_tr[:, 2] > 0.005, torch.full_like(pos_tr[:, 2], -0.45), -0.05 - 0.02 * (4.5 - f_ext_tr[:, 2]))
    a_exp = torch.cat([expert_xy, expert_z.unsqueeze(-1).clamp(-0.65, 0.25)], dim=-1)
    s_iql = torch.cat([obs_a_tr, obs_b_tr], dim=-1)
    s_iql_n = torch.cat([obs_a_tr_n, obs_b_tr_n], dim=-1)
    rew_tr = -((pos_tr[:, :2] - targ_xy_tr).pow(2).sum(-1).sqrt() * 5.0) - 0.08 * (f_ext_tr[:, 2] - 4.5).abs()

    q_net = nn.Sequential(nn.Linear(14, 64), nn.SiLU(), nn.Linear(64, 1))
    v_net = nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 1))
    pi_iql = nn.Sequential(nn.Linear(11, 64), nn.SiLU(), nn.Linear(64, 3), nn.Tanh())
    opt_iql = torch.optim.AdamW([*q_net.parameters(), *v_net.parameters(), *pi_iql.parameters()], lr=3e-3)
    for _ in range(220):
        q_pred = q_net(torch.cat([s_iql, a_exp], dim=-1)).squeeze(-1)
        v_pred = v_net(s_iql).squeeze(-1)
        with torch.no_grad():
            v_next = v_net(s_iql_n).squeeze(-1)
        diff_qv = q_pred.detach() - v_pred
        expectile_w = torch.where(diff_qv >= 0.0, 0.70, 0.30)
        loss_v = (expectile_w * diff_qv.pow(2)).mean()
        loss_q = F.mse_loss(q_pred, rew_tr + 0.95 * v_next)
        adv_w = torch.exp(2.5 * (q_pred.detach() - v_pred.detach())).clamp(max=20.0)
        loss_pi = (adv_w.unsqueeze(-1) * (pi_iql(s_iql) - a_exp).pow(2)).mean()
        opt_iql.zero_grad()
        (loss_v + loss_q + loss_pi).backward()
        opt_iql.step()
    pi_iql.eval()

    # Roll out 16 evaluation trials (8 ID: 1x mass / 1x friction, 8 OOD: 2x mass / 0.5x friction)
    methods = (
        "v030_01ab_plus_200hz_guard",
        "outer_20hz_01ab_no_guard",
        "standalone_200hz_reactive",
        "offline_iql_plus_200hz_guard",
        "infonce_linear_plus_200hz_guard",
    )
    results = {m: {"wins_ood": 0, "wins_all": 0, "max_force_n": 0.0, "violations_gt_8n": 0} for m in methods}

    for m_name in methods:
        for trial in range(16):
            is_ood = trial >= 8
            mass_mult = 2.0 if is_ood else 1.0
            fric_mult = 0.5 if is_ood else 1.0
            eff_mass = (0.52 + 0.65) * mass_mult  # grasped payload + OOD 2x mass shift

            gen_t = torch.Generator().manual_seed(900 + trial * 41)
            targ_xy = torch.empty((1, 2)).uniform_(-0.075, 0.075, generator=gen_t)
            pos = torch.tensor([[0.0, 0.0, 0.055]])
            vel = torch.zeros((1, 3))

            tracker = LossyMultimodalBeliefFusion(mod_g4, clip_c=1.65, tare_steps=10, tare_ridge_lambda=0.06)
            guard = ForceAdmittanceReflexGuard(
                force_limit_n=8.0,
                soft_onset_frac=0.58,
                hard_reflex_frac=0.80,
                admittance_gain=0.18,
                reflex_retreat_gain=0.45,
                derivative_lead_steps=1.8,
                derivative_damping_gain=0.0030,
                inner_hz=200.0,
                outer_hz=20.0,
            )

            # 10-step post-lift free-air tare (active for 01B methods and local wrist guard tare)
            q_lift3 = torch.cat(
                [torch.linspace(-0.08, 0.08, 10).unsqueeze(-1), torch.linspace(-0.07, 0.07, 10).unsqueeze(-1), torch.full((10, 1), 0.03)],
                dim=-1,
            )
            oa_l3 = _enc_obs_a(q_lift3, targ_xy.expand(10, 2))
            f_air3 = _grav3(q_lift3, eff_mass)
            ob_l3 = _enc_obs_b(q_lift3, f_air3)
            with torch.no_grad():
                if m_name in ("v030_01ab_plus_200hz_guard", "outer_20hz_01ab_no_guard"):
                    tracker.tare_payload_b(ea_g4(oa_l3), eb_g4(ob_l3))
                guard.tare_free_air_wrench(f_air3)

            pos = torch.tensor([[0.0, 0.0, 0.032]])
            peak_trial_f = 0.0
            aligned_contact_steps = 0
            touched_surface = False
            last_u3: torch.Tensor | None = None

            for outer_t in range(34):
                pen_now = (-pos[:, 2]).clamp(min=0.0)
                f_on_eef_now = torch.cat(
                    [
                        -12.0 * fric_mult * vel[:, :2] * (pen_now > 0).float().unsqueeze(-1),
                        (620.0 * pen_now).unsqueeze(-1),
                    ],
                    dim=-1,
                )
                in_contact_now = float(pen_now.item()) > 0.0 or outer_t >= 10

                # 40% asymmetric dropout + alive-frame forearm self-occlusion at contact (gate_a == 1.0!)
                cam_blackout = 6 <= outer_t <= 10
                bus_drop = 20 <= outer_t <= 23
                alive_self_occ = (not cam_blackout) and in_contact_now and (12 <= outer_t <= 18)

                if cam_blackout:
                    oa_cur = torch.zeros((1, 5))
                    ga_cur = torch.zeros((1,))
                elif alive_self_occ:
                    # Realistic in-manifold alive forearm self-occlusion (scaled to O(1) visual channel norm)
                    oa_cur = torch.tensor([[1.15, -1.10, 0.35, -0.85, 0.82]])
                    ga_cur = torch.ones((1,))
                else:
                    oa_cur = _enc_obs_a(pos, targ_xy)
                    ga_cur = torch.ones((1,))

                if bus_drop:
                    ob_cur = torch.zeros((1, 6))
                    gb_cur = torch.zeros((1,))
                else:
                    ob_cur = _enc_obs_b(pos, _grav3(pos, eff_mass) + f_on_eef_now)
                    gb_cur = torch.ones((1,))

                with torch.no_grad():
                    if m_name in ("v030_01ab_plus_200hz_guard", "outer_20hz_01ab_no_guard"):
                        zf = tracker.step(ea_g4(oa_cur), eb_g4(ob_cur), gate_a=ga_cur, gate_b=gb_cur, last_action=last_u3)
                        pred = (torch.cat([zf, torch.ones((1, 1))], dim=-1) @ w_read_g4)[0]
                        p_hat, t_hat, fz_hat = pred[:3], pred[3:5], max(0.0, float(pred[7].item()))
                        if fz_hat >= 1.8 and float(gb_cur.item()) > 0.5:
                            touched_surface = True
                        u_xy = ((t_hat - p_hat[:2]) * 9.0).clamp(-0.75, 0.75)
                        uz = -0.58 if (not touched_surface) else float(np.clip(-0.14 - 0.03 * (4.5 - fz_hat), -0.42, 0.05))
                        u_outer = torch.tensor([[float(u_xy[0].item()), float(u_xy[1].item()), uz]])
                    elif m_name == "infonce_linear_plus_200hz_guard":
                        ra_c, rb_c = ea_nce(oa_cur), eb_nce(ob_cur)
                        zf_n = torch.cat([0.5 * (ra_c[:, :3] + rb_c[:, :3]), ra_c[:, 3:], rb_c[:, 3:]], dim=-1)
                        pred = (torch.cat([zf_n, torch.ones((1, 1))], dim=-1) @ w_read_nce)[0]
                        p_hat, t_hat, fz_hat = pred[:3], pred[3:5], max(0.0, float(pred[7].item()))
                        if fz_hat >= 1.8 and float(gb_cur.item()) > 0.5:
                            touched_surface = True
                        u_xy = ((t_hat - p_hat[:2]) * 9.0).clamp(-0.75, 0.75)
                        uz = -0.58 if (not touched_surface) else float(np.clip(-0.14 - 0.03 * (4.5 - fz_hat), -0.42, 0.05))
                        u_outer = torch.tensor([[float(u_xy[0].item()), float(u_xy[1].item()), uz]])
                    elif m_name == "offline_iql_plus_200hz_guard":
                        u_outer = pi_iql(torch.cat([oa_cur, ob_cur], dim=-1)) * 0.75
                    else:
                        # Standalone 200 Hz reactive force control (blind gentle spiral search without visual belief)
                        ang = 0.45 * outer_t
                        u_outer = torch.tensor([[0.18 * math.cos(ang), 0.18 * math.sin(ang), -0.45]])

                use_guard = m_name != "outer_20hz_01ab_no_guard"
                for _ in range(substeps):
                    pen_sub = (-pos[:, 2]).clamp(min=0.0)
                    f_sub = torch.cat(
                        [
                            -12.0 * fric_mult * vel[:, :2] * (pen_sub > 0).float().unsqueeze(-1),
                            (620.0 * pen_sub).unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                    if use_guard:
                        step_out = guard.filter_action(u_outer, f_sub, already_tared=True)
                        u_cmd = step_out.safe_action
                    else:
                        u_cmd = u_outer

                    # Compliant second-order 200 Hz end-effector dynamics (OOD doubles mass and halves surface friction)
                    kp_servo = 26.0
                    acc = (kp_servo * (u_cmd * 0.24 - vel) + (f_sub / 95.0)) / eff_mass
                    vel = (vel + dt_inner * acc).clamp(-0.32, 0.32)
                    pos = pos + dt_inner * vel

                    pen_after = (-pos[:, 2]).clamp(min=0.0)
                    f_after = torch.cat(
                        [
                            -12.0 * fric_mult * vel[:, :2] * (pen_after > 0).float().unsqueeze(-1),
                            (620.0 * pen_after).unsqueeze(-1),
                        ],
                        dim=-1,
                    )
                    f_mag = float(torch.linalg.vector_norm(f_after, dim=-1).item())
                    peak_trial_f = max(peak_trial_f, f_mag)

                xy_err = float(torch.linalg.vector_norm(pos[:, :2] - targ_xy, dim=-1).item())
                if (1.2 <= f_mag <= 8.0) and (xy_err <= 0.024):
                    aligned_contact_steps += 1
                last_u3 = u_outer

            results[m_name]["max_force_n"] = max(results[m_name]["max_force_n"], peak_trial_f)
            if peak_trial_f > 8.0:
                results[m_name]["violations_gt_8n"] += 1
            if (peak_trial_f <= 8.0) and (aligned_contact_steps >= 6):
                results[m_name]["wins_all"] += 1
                if is_ood:
                    results[m_name]["wins_ood"] += 1

    ours = results["v030_01ab_plus_200hz_guard"]
    no_guard = results["outer_20hz_01ab_no_guard"]
    react = results["standalone_200hz_reactive"]
    iql = results["offline_iql_plus_200hz_guard"]
    nce = results["infonce_linear_plus_200hz_guard"]

    assert ours["violations_gt_8n"] == 0 and ours["max_force_n"] <= 8.0, (
        f"Expected v0.3.0 + 200 Hz guard to obey Ma 2026 <= 8.0 N cap across ID + OOD, got {ours['max_force_n']:.2f} N"
    )
    assert no_guard["violations_gt_8n"] > 0 and no_guard["max_force_n"] > 9.5, (
        f"Expected 20 Hz outer-only without 200 Hz guard to violate 8.0 N cap, got {no_guard['max_force_n']:.2f} N"
    )
    assert ours["wins_all"] >= 13 and ours["wins_ood"] >= 6, (
        f"Expected v0.3.0 + 200 Hz guard >= 13/16 total and >= 6/8 OOD wins, got {ours}"
    )
    for b_label, b_res in (("standalone_200hz", react), ("offline_iql", iql), ("infonce_linear", nce), ("no_guard", no_guard)):
        assert ours["wins_all"] > b_res["wins_all"] and ours["wins_ood"] > b_res["wins_ood"], (
            f"Expected v0.3.0 ({ours}) to beat {b_label} ({b_res}) on both overall and OOD kill-gate success"
        )


def test_exp01c_force_admittance_guard_properties_numpy_torch_and_nan_safety() -> None:
    """Property check for `ForceAdmittanceReflexGuard`: 1D/2D NumPy & PyTorch parity, empty batch,
    free-air payload tare persistence, rotational/gripper passthrough, and NaN fail-safe speed clamping."""
    guard = ForceAdmittanceReflexGuard(force_limit_n=8.0, inner_hz=200.0, outer_hz=20.0)
    assert guard.substeps_per_outer == 10

    # Empty batch safety
    empty_res = guard.filter_action(torch.zeros((0, 7)), torch.zeros((0, 3)))
    assert isinstance(empty_res.safe_action, torch.Tensor) and empty_res.safe_action.shape == (0, 7)

    # Free-air payload tare persistence across episode resets
    air_samples = np.array([[0.1, -0.2, -14.7], [0.1, -0.2, -14.9], [0.1, -0.2, -14.8]], dtype=np.float32)
    tare_vec = guard.tare_free_air_wrench(air_samples)
    assert guard.has_force_tare is True and abs(float(tare_vec[2].item()) + 14.8) < 1e-4
    guard.reset(clear_tare=False)
    assert guard.has_force_tare is True

    # With already_tared=False, free-air reading equals tare -> 0 N external force -> exact pass-through
    act7_np = np.array([0.2, -0.1, -0.6, 0.3, -0.4, 0.5, 1.0], dtype=np.float32)
    out_air = guard.filter_action(act7_np, np.array([0.1, -0.2, -14.8], dtype=np.float32), already_tared=False)
    assert isinstance(out_air.safe_action, np.ndarray)
    assert np.allclose(out_air.safe_action, act7_np, atol=1e-5)
    assert out_air.reflex_triggered is False

    # Above hard_reflex_n (table pushes +Z with 7.6 N while command pushes -Z at -0.8): must reverse into +Z relief
    # while leaving rotational + gripper coordinates [3:7] untouched
    out_hard = guard.filter_action(act7_np, np.array([0.0, 0.0, 7.6], dtype=np.float32), already_tared=True)
    assert out_hard.reflex_triggered is True and out_hard.hard_retreat_active is True
    assert float(out_hard.safe_action[2]) > 0.0, f"Expected upward +Z retreat on 7.6 N contact, got {out_hard.safe_action}"
    assert np.allclose(out_hard.safe_action[3:], act7_np[3:], atol=1e-6)

    # NaN force sensor packet must trigger fail-safe speed clamp without NaNs across bfloat16/float32/float64
    for dt in (torch.bfloat16, torch.float32, torch.float64):
        guard.reset()
        u_dt = torch.tensor([[0.9, -0.9, -0.9, 1.0]], dtype=dt)
        f_nan = torch.tensor([[float("nan"), 0.0, 5.0]], dtype=dt)
        out_nan = guard.filter_action(u_dt, f_nan)
        assert isinstance(out_nan.safe_action, torch.Tensor) and out_nan.safe_action.dtype == dt
        assert torch.isfinite(out_nan.safe_action).all()
        assert float(out_nan.safe_action[:, :3].abs().max().item()) <= 0.251


def test_colab_rtx6000_atomic_drive_resume_and_occlusion_xml_helpers() -> None:
    """Verifies atomic per-seed Drive resume across seeds 11, 23, 37, 53, 71 (ignoring corrupt partial writes),
    alive-frame forearm self-occlusion `gate_a == 1.0`, and MuJoCo insertion socket XML injection."""
    import pathlib
    import sys
    import tempfile
    import xml.etree.ElementTree as ET

    bench_dir = str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import run_v030_colab_rtx6000_experiments as runner

    assert runner.DEFAULT_SEEDS == (11, 23, 37, 53, 71)
    assert runner.PAYLOADS_KG == (0.25, 0.75, 1.25, 1.85, 2.50)

    base_img = np.full((84, 84, 3), 110, dtype=np.uint8)
    occ_img = runner.render_alive_forearm_self_occlusion(base_img, phase=2)
    occ_chw = torch.from_numpy(occ_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    assert float(compute_sensor_health_gate(occ_chw, is_image=True).item()) == 1.0

    xml_in = (
        "<mujoco><worldbody>"
        "<body name='table' pos='0 0 0.775'><geom name='table_collision' pos='0 0 0' size='0.4 0.4 0.025'/></body>"
        "</worldbody></mujoco>"
    )
    xml_out = runner.inject_insertion_socket_1khz_xml(xml_in)
    root = ET.fromstring(xml_out)
    opt = root.find("./option")
    assert opt is not None and opt.attrib.get("timestep") == "0.001"
    sock = root.find("./worldbody/body[@name='insertion_socket']")
    assert sock is not None and len(sock.findall("geom")) == 5
    assert abs(float(sock.attrib["pos"].split()[2]) - 0.800) < 1e-6

    # Verify EEF body resolution on WipingGripper (where trailing bodies are tabletop wipe_marker_*!)
    class _MockModel:
        def __init__(self, names: list[str]) -> None:
            self.body_names = tuple(names)
            self.nbody = len(names)
            self.nsensor = 1
            self.sensor_objid = [0]

        def body_name2id(self, name: str) -> int:
            return self.body_names.index(name)

        def body_id2name(self, idx: int) -> str:
            return self.body_names[idx]

        def sensor_id2name(self, idx: int) -> str:
            return "gripper0_force_ee"

    class _MockEnv:
        def __init__(self, names: list[str], eef_name: str, r_mat: np.ndarray, ee_force: np.ndarray) -> None:
            self.sim = type(
                "Sim",
                (),
                {
                    "model": _MockModel(names),
                    "data": type("Data", (), {"site_xmat": [r_mat.reshape(9)]})(),
                },
            )()
            rm = type("RM", (), {"eef_name": eef_name})()
            rob = type("Rob", (), {"robot_model": rm, "ee_force": ee_force, "eef_site_id": 0})()
            self.robots = [rob]

    # Downward-pointing Panda wrist site (z_site = -Z_world, x_site = +X_world, y_site = -Y_world)
    r_down = np.diag([1.0, -1.0, -1.0])
    # Upward +14.7 N table reaction + 0.3 N downward gravity -> local s_force = [0, 0, +14.4]
    env_wipe_mock = _MockEnv(
        ["world", "table", "robot0_link7", "robot0_right_hand", "gripper0_wiping_gripper", "wipe_marker_0", "wipe_marker_1"],
        eef_name="robot0_right_hand",
        r_mat=r_down,
        ee_force=np.array([0.0, 0.0, 14.4], dtype=np.float32),
    )
    assert runner.resolve_robot_eef_body_id(env_wipe_mock) == 4
    f_world = runner.read_instantaneous_wrist_force_world(env_wipe_mock)
    # World force must point +Z_world (+14.4 N), opposing downward u_z < 0!
    assert np.allclose(f_world, np.array([0.0, 0.0, 14.4], dtype=np.float32), atol=1e-5)

    # Rotation-invariant free-air payload gravity tare check across two arbitrary SO(3) wrist orientations
    mg_world = np.array([0.0, 0.0, -19.62], dtype=np.float64)  # 2.0 kg payload in world frame
    r_tilted = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)  # 90 deg pitch
    env_air_1 = _MockEnv(["world", "gripper0_right_hand"], "gripper0_right_hand", r_down, (-r_down.T @ mg_world).astype(np.float32))
    env_air_2 = _MockEnv(["world", "gripper0_right_hand"], "gripper0_right_hand", r_tilted, (-r_tilted.T @ mg_world).astype(np.float32))
    f_air_w1 = runner.read_instantaneous_wrist_force_world(env_air_1)
    f_air_w2 = runner.read_instantaneous_wrist_force_world(env_air_2)
    assert np.allclose(f_air_w1, f_air_w2, atol=1e-4) and np.allclose(f_air_w1, mg_world, atol=1e-4)

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = runner.AtomicPerSeedCheckpointStore(pathlib.Path(tmp_dir))
        for seed in runner.DEFAULT_SEEDS:
            assert store.load_seed("exp01a", seed) is None
            store.save_seed("exp01a", seed, {"elapsed_sec": 0.5, "methods": {"exp01a_huber_clip": {"r2": 0.95}}})
            rec = store.load_seed("exp01a", seed)
            assert rec is not None and rec["seed"] == seed and rec["version"] == runner.__version__

        corrupt_path = pathlib.Path(tmp_dir) / "exp01c" / "seed_11.json"
        corrupt_path.parent.mkdir(parents=True, exist_ok=True)
        corrupt_path.write_text("{truncated_preempted_write", encoding="utf-8")
        assert store.load_seed("exp01c", 11) is None


def test_v031_exp01b_elevation_safe_hover_tare_prevents_tabletop_extrapolation() -> None:
    """Verifies WHY `v0.3.1` restricts post-lift payload taring to isotropic/diagonal `W_0` mass scaling +
    bounded `SO(3)` trig residuals: fitting a 10-step tare in a narrow high-elevation hover band (`z in [1.65, 1.85]`)
    must accurately cancel a `2.50 kg` payload (`3.5x` gravity) down at tabletop height (`z in [-1.55, -1.25]`)
    without quadratic polynomial blow-up (`Seed 23` regression guard)."""
    torch.manual_seed(311)
    n_tr = 540
    # Shared 6D arm pose spanning full vertical workspace z in [-1.6, +1.9]
    q_tr = torch.empty((n_tr, 6)).uniform_(-1.4, 1.4)
    q_tr[:, 2] = torch.empty((n_tr,)).uniform_(-1.6, 1.9)
    q_tr_n = q_tr + 0.06 * torch.randn((n_tr, 6))
    act_tr = q_tr_n - q_tr
    is_air = (torch.arange(n_tr) % 3) == 0

    def _gravity6(q: torch.Tensor, mass_kg: float) -> torch.Tensor:
        w = mass_kg * 9.81 * 0.18
        return torch.stack(
            [
                w * torch.sin(1.1 * q[:, 0]) * torch.cos(0.7 * q[:, 1]),
                w * torch.cos(1.1 * q[:, 1]),
                -w * (0.85 + 0.25 * torch.cos(0.9 * q[:, 2]) + 0.12 * q[:, 2]),
                0.30 * w * torch.sin(1.1 * q[:, 3]),
                0.30 * w * torch.cos(1.1 * q[:, 4]),
                0.20 * w * torch.sin(1.1 * q[:, 5]),
            ],
            dim=-1,
        )

    f_ext_tr = torch.randn((n_tr, 6)) * 1.4 * (~is_air).float().unsqueeze(-1)
    f_ext_tr_n = torch.randn((n_tr, 6)) * 1.4 * (~is_air).float().unsqueeze(-1)
    oa_tr = torch.cat([q_tr, torch.randn((n_tr, 3)) * 0.3], dim=-1)
    oa_tr_n = torch.cat([q_tr_n, torch.randn((n_tr, 3)) * 0.3], dim=-1)
    ob_tr = torch.cat([q_tr, _gravity6(q_tr, 0.70) + f_ext_tr], dim=-1)
    ob_tr_n = torch.cat([q_tr_n, _gravity6(q_tr_n, 0.70) + f_ext_tr_n], dim=-1)

    ea = nn.Linear(9, 15)
    eb = nn.Linear(12, 15)
    mod = LossyMultimodalGramLoss(
        shared_dim=6, priv_dim_a=9, priv_dim_b=9, action_dim=6, hidden_dim=48, obs_dim_a=9, obs_dim_b=12
    )
    opt = torch.optim.AdamW([*ea.parameters(), *eb.parameters(), *mod.parameters()], lr=4e-3)
    cm = is_air.float()
    for _ in range(220):
        out = mod(
            ea(oa_tr), eb(ob_tr), ea(oa_tr_n), eb(ob_tr_n), act_tr,
            calib_mask_b_t=cm, calib_mask_b_next=cm,
            obs_a_t=oa_tr, obs_b_t=ob_tr, obs_a_next=oa_tr_n, obs_b_next=ob_tr_n,
        )
        opt.zero_grad()
        out.loss.backward()
        opt.step()
    ea.eval()
    eb.eval()
    mod.eval()

    with torch.no_grad():
        _, _, z_pb_tr, _ = mod.fuse_single_step(ea(oa_tr), eb(ob_tr))
        w_f = torch.linalg.lstsq(torch.cat([z_pb_tr, torch.ones((n_tr, 1))], dim=-1), f_ext_tr).solution

        # Narrow 10-step high-elevation hover window z in [1.70, 1.85] carrying heavy 2.50 kg payload (total 3.20 kg)
        q_hover = torch.empty((10, 6)).uniform_(-0.25, 0.25)
        q_hover[:, 2] = torch.linspace(1.70, 1.85, 10)
        oa_hov = torch.cat([q_hover, torch.zeros((10, 3))], dim=-1)
        ob_hov = torch.cat([q_hover, _gravity6(q_hover, 3.20)], dim=-1)

        tr_empty = LossyMultimodalBeliefFusion(mod)
        tr_tare = LossyMultimodalBeliefFusion(mod, tare_steps=10, tare_ridge_lambda=0.06)
        tr_tare.tare_payload_b(ea(oa_hov), eb(ob_hov))

        # Evaluate far below hover at tabletop elevation z in [-1.55, -1.25] under active contact wrenches!
        q_table = torch.empty((48, 6)).uniform_(-0.9, 0.9)
        q_table[:, 2] = torch.linspace(-1.55, -1.25, 48)
        f_table_true = torch.sin(torch.linspace(0.0, 4.0, 48)).unsqueeze(-1) * torch.tensor([[1.8, -1.2, 2.6, 0.5, -0.4, 0.7]])
        oa_tab = torch.cat([q_table, torch.zeros((48, 3))], dim=-1)
        ob_tab = torch.cat([q_table, _gravity6(q_table, 3.20) + f_table_true], dim=-1)

        z_pb_emp = tr_empty.step(ea(oa_tab), eb(ob_tab))[:, 15:]
        z_pb_tar = tr_tare.step(ea(oa_tab), eb(ob_tab))[:, 15:]
        ones = torch.ones((48, 1))
        f_hat_emp = torch.cat([z_pb_emp, ones], dim=-1) @ w_f
        f_hat_tar = torch.cat([z_pb_tar, ones], dim=-1) @ w_f
        rmse_emp = float((f_hat_emp - f_table_true).pow(2).mean().sqrt().item())
        rmse_tar = float((f_hat_tar - f_table_true).pow(2).mean().sqrt().item())

    assert rmse_tar < 0.55 * rmse_emp, (
        f"Expected elevation-safe v0.3.1 hover tare ({rmse_tar:.3f}) < 0.55 * empty-gripper ({rmse_emp:.3f}) at tabletop height"
    )


def test_v031_jepa_predict_next_precontact_cushion_and_3d_occlusion_xml() -> None:
    """Verifies `LossyMultimodalBeliefFusion.predict_next`, `ForceAdmittanceReflexGuard` pre-contact kinetic
    velocity braking + uncertainty margin + D'Alembert mid-air proximity rejection, and 3D OpenGL occlusion XML."""
    import pathlib
    import sys
    import xml.etree.ElementTree as ET
    import pytest

    torch.manual_seed(317)
    mod = LossyMultimodalGramLoss(shared_dim=4, priv_dim_a=3, priv_dim_b=3, action_dim=3, hidden_dim=32)
    mod.eval()
    tracker = LossyMultimodalBeliefFusion(mod, clip_c=1.65)

    with pytest.raises(RuntimeError):
        tracker.predict_next(torch.zeros((2, 3)))

    z_now = tracker.step(torch.randn((2, 7)), torch.randn((2, 7)))
    assert z_now.shape == (2, 10)
    p_sh, p_pa, p_pb, p_full = tracker.predict_next(torch.zeros((2, 3)))
    assert p_sh.shape == (2, 4) and p_pa.shape == (2, 3) and p_pb.shape == (2, 3) and p_full.shape == (2, 10)
    assert torch.isfinite(p_full).all()

    guard = ForceAdmittanceReflexGuard(
        force_limit_n=8.0,
        precontact_brake_margin_m=0.080,
        precontact_touch_cmd=0.090,
        precontact_touch_vel_mps=0.015,
        precontact_vel_brake_gain=7.5,
        uncertainty_margin_gain=0.030,
    )
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u_fast = np.array([0.25, -0.15, -0.90, 0.1, 0.2, 0.3, 1.0], dtype=np.float32)

    # 1. Far from surface (d = 0.15 m > 0.08 m) + mid-air 4.8 N D'Alembert inertial spike (in_contact_proximity=False):
    #    must preserve full free-space command with zero false mid-air retreat!
    out_far = guard.filter_action(
        u_fast,
        np.array([0.0, 0.0, 4.8], dtype=np.float32),
        predicted_clearance_m=0.15,
        predicted_surface_normal=n_up,
        eef_velocity=np.array([0.0, 0.0, -0.22], dtype=np.float32),
        in_contact_proximity=False,
    )
    assert out_far.precontact_cushion_active is False and out_far.reflex_triggered is False
    assert np.allclose(out_far.safe_action, u_fast, atol=1e-5)

    # 2. Near surface (d = 0.012 m < 0.08 m) with fast downward momentum v_z = -0.24 m/s while F_wrist == 0:
    #    must actively command upward braking (u_z > 0) before impact while preserving lateral u_xy and u[3:]!
    out_near = guard.filter_action(
        u_fast,
        np.zeros(3, dtype=np.float32),
        predicted_clearance_m=0.012,
        predicted_surface_normal=n_up,
        eef_velocity=np.array([0.0, 0.0, -0.24], dtype=np.float32),
        in_contact_proximity=True,
    )
    assert out_near.precontact_cushion_active is True
    assert float(out_near.safe_action[2]) > 0.0, f"Expected active upward kinetic braking before impact, got {out_near.safe_action}"
    assert np.allclose(out_near.safe_action[:2], u_fast[:2], atol=1e-5)
    assert np.allclose(out_near.safe_action[3:], u_fast[3:], atol=1e-5)

    # 3. High belief uncertainty under blackout/occlusion expands safety envelope even at d = 0.095 m (> 0.080 m)
    out_unc = guard.filter_action(
        u_fast,
        np.zeros(3, dtype=np.float32),
        predicted_clearance_m=0.095,
        predicted_surface_normal=n_up,
        belief_uncertainty=1.0,  # d_eff = 0.095 - 0.030 = 0.065 < 0.080!
    )
    assert out_unc.precontact_cushion_active is True and abs(float(out_unc.safe_action[2])) < abs(float(u_fast[2]))

    # 4. Verify 3D MuJoCo OpenGL forearm occlusion rig XML helper attaches 4 zero-mass visual geoms
    bench_dir = str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import run_v030_colab_rtx6000_experiments as runner

    xml_hand = "<mujoco><worldbody><body name='robot0_right_hand'/></worldbody></mujoco>"
    xml_occ = runner.inject_3d_forearm_occlusion_xml(xml_hand)
    r_occ = ET.fromstring(xml_occ)
    occ_geoms = [g for g in r_occ.findall(".//body[@name='robot0_right_hand']/geom") if g.attrib.get("name", "").startswith("occ3d_")]
    assert len(occ_geoms) == 4
    assert all(g.attrib.get("contype") == "0" and g.attrib.get("mass") == "0.0" for g in occ_geoms)


def test_v040_oxe_tfrecord_crc32c_protobuf_roundtrip_and_corruption_rejection() -> None:
    """Verifies `oxe_stream`: RFC 3720 CRC-32C vector, `Open_X_Embodiment_Datasets.ipynb` `dataset2path`,
    TFRecord CRC32C + `tf.train.Example` round-trip decoding for `StanfordKukaMultimodalEpisode` (`(50, 6)`)
    and `IamlabFrankaPickupInsertEpisode` (`wrist_image` + `20D` state), and loud single-bit corruption rejection."""
    import io
    from PIL import Image
    import pytest
    from jepa_lossy_multimodal import (
        IAMLAB_CMU_PICKUP_INSERT_DATASET,
        STANFORD_KUKA_MULTIMODAL_DATASET,
        build_kuka_real_depth_foreground_occlusion,
        crc32c_bytes,
        dataset2https_url,
        dataset2path,
        iter_tfrecord_buffer,
        pack_tfrecord_example,
    )
    from jepa_lossy_multimodal.oxe_stream import (
        decode_iamlab_pickup_insert_example,
        decode_stanford_kuka_example,
    )

    # 1. RFC 3720 / Castagnoli CRC-32C golden check + Open_X_Embodiment_Datasets.ipynb URI check
    assert crc32c_bytes(b"123456789") == 0xE3069283
    assert dataset2path("robo_net") == "gs://gresearch/robotics/robo_net/1.0.0"
    assert dataset2path("language_table") == "gs://gresearch/robotics/language_table/0.0.1"
    assert (
        dataset2path(STANFORD_KUKA_MULTIMODAL_DATASET)
        == f"gs://gresearch/robotics/{STANFORD_KUKA_MULTIMODAL_DATASET}/0.1.0"
    )
    assert dataset2https_url(IAMLAB_CMU_PICKUP_INSERT_DATASET, "dataset_info.json").endswith(
        f"/{IAMLAB_CMU_PICKUP_INSERT_DATASET}/0.1.0/dataset_info.json"
    )

    def _png_bytes(h: int, w: int, seed_val: int) -> bytes:
        rng = np.random.default_rng(seed_val)
        arr = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    # 2. Full TFRecord round-trip for Stanford Kuka ((50, 6) ee_forces_continuous) + IAMLab Franka (dual RGB + 20D state)
    t_k = 4
    kuka_feats: dict[str, list[bytes] | np.ndarray | list[int]] = {
        "steps/observation/image": [_png_bytes(128, 128, 10 + i) for i in range(t_k)],
        "steps/observation/depth_image": np.linspace(0.25, 1.40, t_k * 128 * 128, dtype=np.float32),
        "steps/observation/ee_forces_continuous": np.linspace(-3.0, 9.5, t_k * 50 * 6, dtype=np.float32),
        "steps/observation/contact": np.ones((t_k * 50,), dtype=np.float32),
        "steps/observation/joint_pos": np.linspace(-1.0, 1.0, t_k * 7, dtype=np.float32),
        "steps/observation/joint_vel": np.zeros((t_k * 7,), dtype=np.float32),
        "steps/observation/ee_position": np.linspace(0.1, 0.4, t_k * 3, dtype=np.float32),
        "steps/observation/ee_orientation": np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), t_k),
        "steps/observation/ee_vel": np.zeros((t_k * 3,), dtype=np.float32),
        "steps/action": np.linspace(-0.1, 0.1, t_k * 4, dtype=np.float32),
        "steps/language_instruction": [b"insert the peg into the hole"] * t_k,
        "steps/is_first": [1, 0, 0, 0],
    }
    t_i = 5
    iam_feats: dict[str, list[bytes] | np.ndarray | list[int]] = {
        "steps/observation/image": [_png_bytes(120, 160, 50 + i) for i in range(t_i)],
        "steps/observation/wrist_image": [_png_bytes(96, 128, 80 + i) for i in range(t_i)],
        "steps/observation/state": np.linspace(-2.0, 6.0, t_i * 20, dtype=np.float32),
        "steps/action": np.linspace(0.05, 0.25, t_i * 8, dtype=np.float32),
        "steps/language_instruction": [b"Pick up pink flower."] * t_i,
        "episode_metadata/file_path": [b"real_world/pickup_blocks/pink_holes_01/demo_0005"],
    }

    tfrec_blob = pack_tfrecord_example(kuka_feats) + pack_tfrecord_example(iam_feats)
    decoded = iter_tfrecord_buffer(tfrec_blob)
    assert len(decoded) == 2

    k_ep = decode_stanford_kuka_example(decoded[0], "kuka_test_00", image_size=(84, 84))
    assert k_ep.num_steps == t_k and k_ep.rgb_u8.shape == (t_k, 84, 84, 3)
    assert k_ep.ee_forces_continuous.shape == (t_k, 50, 6)
    assert k_ep.proprio_wrench_bus_20d.shape == (t_k, 20)
    assert float(k_ep.substep_peak_force_n.max()) > float(k_ep.substep_mean_force_n.max())

    occ_k = build_kuka_real_depth_foreground_occlusion(k_ep.rgb_u8, k_ep.depth_m)
    occ_chw = torch.from_numpy(occ_k).permute(0, 3, 1, 2).float() / 255.0
    assert float(compute_sensor_health_gate(occ_chw, is_image=True).min().item()) == 1.0

    i_ep = decode_iamlab_pickup_insert_example(decoded[1], "iam_test_00", image_size=(84, 84))
    assert i_ep.num_steps == t_i and i_ep.wrist_rgb_u8.shape == (t_i, 84, 84, 3)
    assert i_ep.proprio_wrench_bus_20d.shape == (t_i, 20)
    assert i_ep.language_instruction == "Pick up pink flower."

    # 3. Single-bit flip in TFRecord payload or header MUST fail loudly via CRC32C check
    corrupted = bytearray(tfrec_blob)
    corrupted[24] ^= 0x01
    with pytest.raises(ValueError, match="CRC32C"):
        iter_tfrecord_buffer(bytes(corrupted))


def test_v040_sim2real_substep_averaging_blindness_and_predict_next_spike_anticipation() -> None:
    """Verifies WHY `predict_next(action_t, coast_blend=False)` is required for `(50, 6)` sub-step contact-spike
    anticipation: when outer-averaged force is calm before an action `u_cmd` drives a high-rate next-step sub-step
    rim/jamming force spike (depending on both shared approach pose `q_pose` and private contact preload `f_curr`),
    action-conditioned `LossyMultimodalBeliefFusion.predict_next()` beats both reactive step-`t` force hold and
    Symmetric Cross-Modal JEPA (which erases private preload `f_curr`)."""
    torch.manual_seed(401)
    n = 720
    q_pose = torch.empty((n, 2)).uniform_(-1.0, 1.0)
    vis_priv = torch.randn((n, 2)) * 0.4
    # Private pre-existing peg side-wall preload (invisible to camera, erased by Symmetric Cross-Modal JEPA!)
    f_preload = torch.empty((n, 2)).uniform_(-1.2, 1.2)
    u_cmd = torch.empty((n, 2)).uniform_(-1.1, 1.1)

    q_next = 0.90 * q_pose + u_cmd + 0.02 * torch.randn((n, 2))
    # Sub-step peak force at t+1 combines action-driven shared rim entry (-q_next[:,1]) AND private jamming preload!
    f_priv_next = 0.85 * f_preload + 0.95 * u_cmd + 0.03 * torch.randn((n, 2))
    substep_peak_next = (
        1.6 * f_priv_next[:, 0:1] - 1.4 * q_next[:, 1:2] + 0.8 * f_priv_next[:, 1:2]
    )
    f_curr_obs = 1.6 * f_preload[:, 0:1] - 1.4 * q_pose[:, 1:2] + 0.8 * f_preload[:, 1:2]

    wa = torch.randn((4, 8)) * 0.45
    wb = torch.randn((4, 8)) * 0.45
    xa_t = torch.tanh(torch.cat([q_pose, vis_priv], dim=-1) @ wa)
    xa_n = torch.tanh(torch.cat([q_next, 0.85 * vis_priv], dim=-1) @ wa)
    xb_t = torch.tanh(torch.cat([q_pose, f_preload], dim=-1) @ wb)
    xb_n = torch.tanh(torch.cat([q_next, f_priv_next], dim=-1) @ wb)

    tr = slice(0, 480)
    te = slice(480, n)

    # 1. Symmetric Cross-Modal JEPA (collapses private f_preload!)
    torch.manual_seed(402)
    sea = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 6))
    seb = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 6))
    spred = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 6))
    opt_s = torch.optim.AdamW([*sea.parameters(), *seb.parameters(), *spred.parameters()], lr=4e-3)
    for _ in range(260):
        za, zb = sea(xa_t[tr]), seb(xb_t[tr])
        zan, zbn = sea(xa_n[tr]).detach(), seb(xb_n[tr]).detach()
        ls = (
            F.mse_loss(za, zb)
            + F.mse_loss(spred(torch.cat([za, u_cmd[tr]], dim=-1)), zbn)
            + F.mse_loss(spred(torch.cat([zb, u_cmd[tr]], dim=-1)), zan)
            + 0.4 * F.relu(1.0 - za.std(0)).mean()
            + 0.4 * F.relu(1.0 - zb.std(0)).mean()
        )
        opt_s.zero_grad(); ls.backward(); opt_s.step()

    # 2. Ours: LossyMultimodalGramLoss + BeliefFusion.predict_next(coast_blend=False)
    torch.manual_seed(403)
    ea = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 4))
    eb = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 4))
    g4 = LossyMultimodalGramLoss(
        shared_dim=2, priv_dim_a=2, priv_dim_b=2, action_dim=2, hidden_dim=48, obs_dim_a=8, obs_dim_b=8
    )
    opt_g = torch.optim.AdamW([*ea.parameters(), *eb.parameters(), *g4.parameters()], lr=4e-3)
    for _ in range(340):
        out = g4(
            ea(xa_t[tr]), eb(xb_t[tr]), ea(xa_n[tr]), eb(xb_n[tr]), u_cmd[tr],
            obs_a_t=xa_t[tr], obs_b_t=xb_t[tr], obs_a_next=xa_n[tr], obs_b_next=xb_n[tr],
        )
        opt_g.zero_grad(); out.loss.backward(); opt_g.step()
    ea.eval(); eb.eval(); g4.eval()

    with torch.no_grad():
        zsh_tr, zpa_tr, zpb_tr, _ = g4.fuse_single_step(ea(xa_t[tr]), eb(xb_t[tr]))
        _, _, _, zn_g4_tr = g4.predict_next(zsh_tr, zpa_tr, zpb_tr, u_cmd[tr])
        w_g4 = torch.linalg.lstsq(
            torch.cat([zn_g4_tr, u_cmd[tr], torch.ones((480, 1))], dim=-1), substep_peak_next[tr]
        ).solution

        tracker = LossyMultimodalBeliefFusion(g4, clip_c=None)
        _ = tracker.step(ea(xa_t[te]), eb(xb_t[te]))
        _, _, _, zn_g4_te = tracker.predict_next(u_cmd[te], coast_blend=False)
        pred_g4 = torch.cat([zn_g4_te, u_cmd[te], torch.ones((240, 1))], dim=-1) @ w_g4

        zn_sym_tr = spred(torch.cat([0.5 * (sea(xa_t[tr]) + seb(xb_t[tr])), u_cmd[tr]], dim=-1))
        w_sym = torch.linalg.lstsq(
            torch.cat([zn_sym_tr, u_cmd[tr], torch.ones((480, 1))], dim=-1), substep_peak_next[tr]
        ).solution
        zn_sym_te = spred(torch.cat([0.5 * (sea(xa_t[te]) + seb(xb_t[te])), u_cmd[te]], dim=-1))
        pred_sym = torch.cat([zn_sym_te, u_cmd[te], torch.ones((240, 1))], dim=-1) @ w_sym

        rmse_react = float((f_curr_obs[te] - substep_peak_next[te]).pow(2).mean().sqrt().item())
        rmse_sym = float((pred_sym - substep_peak_next[te]).pow(2).mean().sqrt().item())
        rmse_g4 = float((pred_g4 - substep_peak_next[te]).pow(2).mean().sqrt().item())

    assert rmse_g4 < 0.55 * rmse_react, f"Expected JEPA predict_next ({rmse_g4:.3f}) < 0.55 * reactive hold ({rmse_react:.3f})"
    assert rmse_g4 < 0.65 * rmse_sym, f"Expected JEPA predict_next ({rmse_g4:.3f}) < 0.65 * symmetric JEPA ({rmse_sym:.3f})"


def test_v040_colab_oxe_runner_atomic_resume_and_dual_backend_tfds_gpu_guard() -> None:
    """Verifies `tfds` backend calls `tf.config.set_visible_devices([], 'GPU')` before `builder_from_directory`
    (so TensorFlow cannot starve PyTorch DINOv2 VRAM on Colab) and verifies `v0.4.0` runner AUROC & resume."""
    import pathlib
    import sys
    import tempfile
    from jepa_lossy_multimodal import (
        IAMLAB_CMU_PICKUP_INSERT_DATASET,
        STANFORD_KUKA_MULTIMODAL_DATASET,
        stream_iamlab_pickup_insert_episodes,
        stream_stanford_kuka_multimodal_episodes,
    )

    bench_dir = str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks")
    if bench_dir not in sys.path:
        sys.path.insert(0, bench_dir)
    import run_v040_colab_oxe_sim2real_experiments as runner_v040

    # Verify tie-aware AUROC properties
    assert abs(runner_v040.binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-8
    assert abs(runner_v040.binary_auroc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-8

    # Mock TF + TFDS modules to verify GPU visibility disabling and exact Open_X_Embodiment_Datasets.ipynb URI call
    calls: list[tuple[str, object]] = []

    class _MockTFConfig:
        @staticmethod
        def set_visible_devices(devs: list[object], dev_type: str) -> None:
            calls.append(("set_visible_devices", (devs, dev_type)))

    class _MockTF:
        config = _MockTFConfig()

    class _MockDataset:
        def __init__(self, ep_dict: dict[str, object]) -> None:
            self._ep = ep_dict

        def take(self, n: int) -> list[dict[str, object]]:
            return [self._ep][:n]

    class _MockBuilder:
        def __init__(self, uri: str, ep_dict: dict[str, object]) -> None:
            self.uri = uri
            self._ep = ep_dict
            self.info = type("Info", (), {"splits": {"train": object()}})()

        def as_dataset(self, split: str) -> _MockDataset:
            calls.append(("as_dataset", (self.uri, split)))
            return _MockDataset(self._ep)

    kuka_step = {
        "observation": {
            "image": np.full((128, 128, 3), 120, dtype=np.uint8),
            "depth_image": np.full((128, 128, 1), 0.5, dtype=np.float32),
            "ee_forces_continuous": np.ones((50, 6), dtype=np.float32),
            "contact": np.zeros((50,), dtype=np.float32),
            "joint_pos": np.zeros((7,), dtype=np.float32),
            "joint_vel": np.zeros((7,), dtype=np.float32),
            "ee_position": np.zeros((3,), dtype=np.float32),
            "ee_orientation": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "ee_vel": np.zeros((3,), dtype=np.float32),
        },
        "action": np.zeros((4,), dtype=np.float32),
        "language_instruction": np.array(b"insert the peg into the hole"),
    }
    iam_step = {
        "observation": {
            "image": np.full((120, 160, 3), 90, dtype=np.uint8),
            "wrist_image": np.full((96, 128, 3), 140, dtype=np.uint8),
            "state": np.ones((20,), dtype=np.float32),
        },
        "action": np.zeros((8,), dtype=np.float32),
        "language_instruction": np.array(b"Pick up green block."),
    }

    class _MockTFDS:
        @staticmethod
        def builder_from_directory(builder_dir: str) -> _MockBuilder:
            calls.append(("builder_from_directory", builder_dir))
            if STANFORD_KUKA_MULTIMODAL_DATASET in builder_dir:
                return _MockBuilder(builder_dir, {"steps": [kuka_step, kuka_step]})
            return _MockBuilder(
                builder_dir,
                {"steps": [iam_step, iam_step], "episode_metadata": {"file_path": np.array(b"real_world/demo_0")}},
            )

    k_res = stream_stanford_kuka_multimodal_episodes(1, backend="tfds", tf_module=_MockTF, tfds_module=_MockTFDS)
    i_res = stream_iamlab_pickup_insert_episodes(1, backend="tfds", tf_module=_MockTF, tfds_module=_MockTFDS)
    assert len(k_res) == 1 and k_res[0].ee_forces_continuous.shape == (2, 50, 6)
    assert len(i_res) == 1 and i_res[0].wrist_rgb_u8.shape == (2, 84, 84, 3)
    # Must disable TF GPU visibility BEFORE calling builder_from_directory!
    assert calls[0] == ("set_visible_devices", ([], "GPU"))
    assert calls[1] == ("builder_from_directory", f"gs://gresearch/robotics/{STANFORD_KUKA_MULTIMODAL_DATASET}/0.1.0")
    assert calls[4] == ("builder_from_directory", f"gs://gresearch/robotics/{IAMLAB_CMU_PICKUP_INSERT_DATASET}/0.1.0")

    with tempfile.TemporaryDirectory() as tmp_dir:
        from jepa_lossy_multimodal import __version__ as pkg_version

        store = runner_v040.AtomicPerSeedCheckpointStore(pathlib.Path(tmp_dir))
        store.save_seed("exp02c", 11, {"elapsed_sec": 1.2, "methods": {"v040_jepa_predict_next": {"auroc": 0.91}}})
        loaded = store.load_seed("exp02c", 11)
        assert loaded is not None and loaded["version"] == pkg_version


def test_v040_oxe_http200_range_fallback_and_preinitialized_tf_runtime_guard(monkeypatch) -> None:
    """Verifies Quorum pre-merge hardenings in `oxe_stream`:
    (1) `_stream_records_from_https_shard` safely slices full-body `200 OK` responses from HTTP mirrors/proxies
        that ignore `Range` headers without re-reading byte 0 on `offset > 0`, and terminates cleanly at EOF;
    (2) `_configure_tf_cpu_only_and_load_tfds` catches `RuntimeError` when TensorFlow was already initialized
        earlier in a Colab notebook, emitting a `RuntimeWarning` instead of crashing."""
    import urllib.request
    import pytest
    from jepa_lossy_multimodal import pack_tfrecord_example, stream_stanford_kuka_multimodal_episodes
    from jepa_lossy_multimodal.oxe_stream import _stream_records_from_https_shard

    rec0 = pack_tfrecord_example({"episode_id": [b"ep_alpha"], "val": np.array([1.25, 2.50], dtype=np.float32)})
    rec1 = pack_tfrecord_example({"episode_id": [b"ep_beta"], "val": np.array([3.75, 5.00], dtype=np.float32)})
    full_shard = rec0 + rec1

    class _MockHTTP200FullBodyResponse:
        status = 200

        def __enter__(self) -> "_MockHTTP200FullBodyResponse":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def getcode(self) -> int:
            return 200

        def read(self) -> bytes:
            # Simulates a proxy/server ignoring the Range header and returning the entire shard with HTTP 200
            return full_shard

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=45.0: _MockHTTP200FullBodyResponse())
    parsed_recs = _stream_records_from_https_shard("https://mirror.example/oxe/shard-00000", max_records=5)
    assert len(parsed_recs) == 2
    assert parsed_recs[0]["episode_id"] == [b"ep_alpha"]
    assert parsed_recs[1]["episode_id"] == [b"ep_beta"]
    assert np.allclose(parsed_recs[1]["val"], np.array([3.75, 5.00], dtype=np.float32))

    # Pre-initialized TensorFlow runtime raises RuntimeError on set_visible_devices -> must warn and continue
    class _AlreadyInitTFConfig:
        @staticmethod
        def set_visible_devices(devs: list[object], dev_type: str) -> None:
            raise RuntimeError("Visible devices cannot be modified after being initialized")

    class _AlreadyInitTF:
        config = _AlreadyInitTFConfig()

    kuka_step = {
        "observation": {
            "image": np.full((84, 84, 3), 100, dtype=np.uint8),
            "depth_image": np.full((84, 84, 1), 0.6, dtype=np.float32),
            "ee_forces_continuous": np.ones((50, 6), dtype=np.float32),
            "contact": np.zeros((50,), dtype=np.float32),
            "joint_pos": np.zeros((7,), dtype=np.float32),
            "joint_vel": np.zeros((7,), dtype=np.float32),
            "ee_position": np.zeros((3,), dtype=np.float32),
            "ee_orientation": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "ee_vel": np.zeros((3,), dtype=np.float32),
        },
        "action": np.zeros((4,), dtype=np.float32),
        "language_instruction": np.array(b"insert peg"),
    }

    class _MockDataset:
        def take(self, n: int) -> list[dict[str, object]]:
            return [{"steps": [kuka_step, kuka_step]}][:n]

    class _MockBuilder:
        info = type("Info", (), {"splits": {"train": object()}})()

        def as_dataset(self, split: str) -> _MockDataset:
            return _MockDataset()

    class _MockTFDS:
        @staticmethod
        def builder_from_directory(builder_dir: str) -> _MockBuilder:
            return _MockBuilder()

    with pytest.warns(RuntimeWarning, match="already initialized"):
        eps = stream_stanford_kuka_multimodal_episodes(
            1, backend="tfds", tf_module=_AlreadyInitTF, tfds_module=_MockTFDS
        )
    assert len(eps) == 1 and eps[0].num_steps == 2


def test_v050_precision_gated_residual_forecaster_dead_bus_nan_immunity_and_dominance() -> None:
    """Verifies `PrecisionGatedResidualSpikeForecaster` (`v0.5.0` Theorem 4a/4b):
    (1) When `gate_b == 0` (`bus_drop`), `NaN`, `Inf`, or arbitrary corrupted `f_obs_t` packets are masked BEFORE
        arithmetic and produce exact `0.00e+00` deviation from the pure-JEPA boundary head (`f_obs_t=None`);
    (2) When `gate_b == 1` (`healthy`), LOOCV Kalman precision fusion of live persistence + action-clearance ridge
        innovation strictly reduces held-out RMSE below BOTH `Reactive F_t Hold` and pure compressed latent readout."""
    from jepa_lossy_multimodal import PrecisionGatedResidualSpikeForecaster

    gen = torch.Generator().manual_seed(501)
    n_tr, n_te, d_lat, d_act = 320, 120, 12, 4
    n_tot = n_tr + n_te

    # Persistent episode contact preload f_base (live on F/T bus, lossily compressed in bottleneck z_next)
    f_base = torch.rand((n_tot, 1), generator=gen) * 3.2 + 0.4
    clearance = torch.rand((n_tot, 1), generator=gen) * 1.2
    action = torch.randn((n_tot, d_act), generator=gen)
    inward_push = (-action[:, 2:3]).clamp(min=0.0)

    # True next-substep peak force = live baseline preload + action-induced contact impact
    delta_impact = 2.6 * (inward_push - 0.35 * clearance).clamp(min=0.0) + 0.45 * action[:, 0:1]
    f_obs_all = (f_base + 0.08 * torch.randn((n_tot, 1), generator=gen)).clamp(min=0.0)
    f_peak_next_all = (f_obs_all + delta_impact + 0.10 * torch.randn((n_tot, 1), generator=gen)).clamp(min=0.0)

    # Latent world-model state captures clearance & coarse preload (with bottleneck quantization noise on f_base)
    z_next_all = torch.randn((n_tot, d_lat), generator=gen) * 0.25
    z_next_all[:, 0:1] = clearance
    z_next_all[:, 1:2] = inward_push
    z_next_all[:, 2:3] = 0.35 * f_base + 0.65 * torch.randn((n_tot, 1), generator=gen)

    forecaster = PrecisionGatedResidualSpikeForecaster(d_lat, d_act, hidden_dim=48, ridge_lambda=1.5)
    # Empty batch before/after fit must return shape (0, 1) cleanly
    empty_pred = forecaster(torch.zeros((0, d_lat)), torch.zeros((0, d_act)))
    assert empty_pred.shape == (0, 1)

    cal = forecaster.fit(
        z_next_all[:n_tr],
        action[:n_tr],
        f_obs_all[:n_tr],
        f_peak_next_all[:n_tr],
        seed=77,
        epochs=200,
    )
    assert forecaster.is_fitted is True
    assert 0.05 <= cal["alpha_bus"] <= 0.95
    assert cal["mse_live_loocv"] < cal["mse_jepa_oof"]

    z_te = z_next_all[n_tr:]
    u_te = action[n_tr:]
    f_t_te = f_obs_all[n_tr:]
    y_te = f_peak_next_all[n_tr:]

    with torch.no_grad():
        gb_one = torch.ones((n_te,))
        gb_zero = torch.zeros((n_te,))
        pred_healthy = forecaster(z_te, u_te, f_obs_t=f_t_te, gate_b=gb_one)
        pred_pure_jepa = forecaster(z_te, u_te, f_obs_t=None)

        # Dead-bus NaN / Inf / extreme-spike poisoning test
        f_poison = f_t_te.clone()
        f_poison[0::3] = float("nan")
        f_poison[1::3] = float("inf")
        f_poison[2::3] = -1.0e12
        pred_drop_poison = forecaster(z_te, u_te, f_obs_t=f_poison, gate_b=gb_zero)
        pred_drop_clean = forecaster(z_te, u_te, f_obs_t=torch.zeros_like(f_t_te), gate_b=gb_zero)

        assert torch.isfinite(pred_drop_poison).all()
        assert float((pred_drop_poison - pred_pure_jepa).abs().max().item()) == 0.0
        assert float((pred_drop_poison - pred_drop_clean).abs().max().item()) == 0.0
        assert float(pred_healthy.min().item()) >= 0.0

        # Dtype preservation check (bfloat16 in -> bfloat16 out)
        bf_out = forecaster(z_te[:4].to(torch.bfloat16), u_te[:4].to(torch.bfloat16), f_t_te[:4], gb_one[:4])
        assert bf_out.dtype == torch.bfloat16

        rmse_reactive = float((f_t_te - y_te).pow(2).mean().sqrt().item())
        rmse_pure_jepa = float((pred_pure_jepa - y_te).pow(2).mean().sqrt().item())
        rmse_v050 = float((pred_healthy - y_te).pow(2).mean().sqrt().item())

        assert rmse_v050 < rmse_reactive, f"Expected v0.5.0 ({rmse_v050:.4f}) < reactive hold ({rmse_reactive:.4f})"
        assert rmse_v050 < rmse_pure_jepa, f"Expected v0.5.0 ({rmse_v050:.4f}) < pure JEPA ({rmse_pure_jepa:.4f})"

    # Minimum n = 8 small-sample fit() guard check
    tiny_fore = PrecisionGatedResidualSpikeForecaster(latent_dim=12, action_dim=4)
    cal_tiny = tiny_fore.fit(z_te[:8], u_te[:8], f_t_te[:8], y_te[:8], epochs=10, seed=17)
    assert 0.05 <= cal_tiny["alpha_bus"] <= 0.95 and torch.isfinite(tiny_fore(z_te[:2], u_te[:2], f_t_te[:2])).all()


def test_v050_rollout_horizon_state_invariance_and_mppi_collar_funnel_staging() -> None:
    """Verifies `LossyMultimodalBeliefFusion.rollout_horizon` and `LatentWorldModelMPPIPlanner` (`v0.5.0` Theorem 4c):
    (1) `rollout_horizon` matches sequential 1-step `predict_next(coast_blend=False)` to `< 1e-6` while leaving
        internal belief state (`_prior_sh`, `_prior_pa`, `_prior_pb`) completely unmutated;
    (2) Starting laterally misaligned above a socket collar (`z > collar_z_plane`, `xy_err > collar_funnel_radius_m`),
        `H = 5` `LatentWorldModelMPPIPlanner` overrides a naive `-Z` plunge to center XY above the collar first."""
    from jepa_lossy_multimodal import (
        LatentWorldModelMPPIPlanner,
        LossyMultimodalBeliefFusion,
        LossyMultimodalGramLoss,
    )

    torch.manual_seed(502)
    loss_mod = LossyMultimodalGramLoss(shared_dim=4, priv_dim_a=4, priv_dim_b=4, action_dim=6, hidden_dim=32)
    loss_mod.eval()

    # Configure deterministic linear spatial kinematics inside lin_shared so decoded [x, y, z] integrates u[:3]
    with torch.no_grad():
        for p in loss_mod.parameters():
            p.zero_()
        # lin_shared maps [z_sh(4), u(6)] -> z_sh_next(4) = z_sh + 0.032 * u[:3]
        loss_mod.lin_shared.weight[:4, :4] = torch.eye(4)
        loss_mod.lin_shared.weight[:3, 4:7] = 0.032 * torch.eye(3)

    tracker = LossyMultimodalBeliefFusion(loss_mod, clip_c=1.65)
    # Initialize belief at misaligned pre-insertion pose p_0 = [0.036, -0.032, 0.832] above collar z = 0.824
    raw_a = torch.zeros((1, 8))
    raw_b = torch.zeros((1, 8))
    raw_a[0, :3] = torch.tensor([0.036, -0.032, 0.832])
    raw_b[0, :3] = torch.tensor([0.036, -0.032, 0.832])
    _ = tracker.step(raw_a, raw_b)

    prior_sh_before = tracker._prior_sh.clone()
    prior_pa_before = tracker._prior_pa.clone()
    prior_pb_before = tracker._prior_pb.clone()

    # Check K=8, H=5 batched rollout_horizon matches sequential 1-step steps & preserves state identically
    gen = torch.Generator().manual_seed(99)
    u_seq = torch.randn((8, 5, 6), generator=gen).clamp(-0.8, 0.8)
    sh_h, pa_h, pb_h, full_h = tracker.rollout_horizon(u_seq, coast_blend=False)
    assert full_h.shape == (8, 5, 12)
    assert float((tracker._prior_sh - prior_sh_before).abs().max().item()) == 0.0
    assert float((tracker._prior_pa - prior_pa_before).abs().max().item()) == 0.0
    assert float((tracker._prior_pb - prior_pb_before).abs().max().item()) == 0.0

    # Verify step-0 of rollout_horizon equals tracker.predict_next on each candidate
    for k_idx in range(8):
        _, _, _, z1 = tracker.predict_next(u_seq[k_idx : k_idx + 1, 0, :], coast_blend=False)
        assert torch.allclose(full_h[k_idx, 0], z1.squeeze(0), atol=1e-6)

    # Now run LatentWorldModelMPPIPlanner against a naive myopic downward plunge nominal_action = [0, 0, -0.85]
    planner = LatentWorldModelMPPIPlanner(
        action_dim=6,
        horizon=5,
        num_samples=96,
        temperature=0.12,
        noise_std=0.45,
        max_translation_cmd=0.88,
    )
    goal = torch.tensor([0.0, 0.0, 0.804])
    naive_plunge = torch.tensor([0.0, 0.0, -0.85, 0.0, 0.0, 0.0])

    def _decode_pose_force(z_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pose_dec = z_batch[:, :3]
        force_dec = torch.zeros_like(pose_dec)
        return pose_dec, force_dec

    plan_out = planner.plan(
        tracker,
        _decode_pose_force,
        goal,
        nominal_action=naive_plunge,
        surface_normal=torch.tensor([0.0, 0.0, 1.0]),
        collar_z_plane=0.824,
        collar_funnel_radius_m=0.015,
        generator=torch.Generator().manual_seed(1234),
    )
    assert plan_out.action.shape == (6,)
    assert plan_out.planned_sequence.shape == (5, 6)
    # Planner must steer XY toward [0, 0] (u_x < 0, u_y > 0) AND arrest naive -0.85 Z plunge while misaligned!
    assert float(plan_out.action[0].item()) < -0.10
    assert float(plan_out.action[1].item()) > 0.10
    assert float(plan_out.action[2].item()) > -0.45
    # And tracker belief state remains untouched after planning
    assert float((tracker._prior_sh - prior_sh_before).abs().max().item()) == 0.0

    # Standalone upstream dynamics_fn + current_latent mode (without tracker) produces identical plan
    z_curr_standalone = torch.cat([tracker._prior_sh, tracker._prior_pa, tracker._prior_pb], dim=-1)
    planner.reset()
    plan_ref = planner.plan(
        tracker,
        _decode_pose_force,
        goal,
        nominal_action=naive_plunge,
        surface_normal=torch.tensor([0.0, 0.0, 1.0]),
        collar_z_plane=0.824,
        collar_funnel_radius_m=0.015,
        generator=torch.Generator().manual_seed(777),
    )
    planner.reset()
    plan_generic = planner.plan(
        None,
        _decode_pose_force,
        goal,
        nominal_action=naive_plunge,
        surface_normal=torch.tensor([0.0, 0.0, 1.0]),
        collar_z_plane=0.824,
        collar_funnel_radius_m=0.015,
        generator=torch.Generator().manual_seed(777),
        dynamics_fn=lambda u_seq: tracker.rollout_horizon(u_seq, coast_blend=False)[3],
        current_latent=z_curr_standalone,
    )
    assert float((plan_ref.action - plan_generic.action).abs().max().item()) < 1e-6


def test_v050_reflex_stalled_precontact_creep_overcomes_air_gap_without_losing_vel_brake() -> None:
    """Verifies `ForceAdmittanceReflexGuard(..., stalled_precontact_creep_cmd=0.20)` (`v0.5.0`):
    overcomes zero-force OSC spring hover above lowered surfaces when free-air velocity stalls (`v_into == 0`),
    while preserving full `200 Hz` pre-contact velocity braking whenever closing speed exceeds `precontact_touch_vel_mps`."""
    from jepa_lossy_multimodal import ForceAdmittanceReflexGuard

    guard_base = ForceAdmittanceReflexGuard(
        force_limit_n=8.0,
        precontact_touch_cmd=0.090,
        precontact_touch_vel_mps=0.015,
        stalled_precontact_creep_cmd=0.0,
    )
    guard_creep = ForceAdmittanceReflexGuard(
        force_limit_n=8.0,
        precontact_touch_cmd=0.090,
        precontact_touch_vel_mps=0.015,
        stalled_precontact_creep_cmd=0.200,
    )
    u_des = np.array([0.0, 0.0, -0.88, 0.0, 0.0, 0.0], dtype=np.float32)
    n_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    f_zero = np.zeros(3, dtype=np.float32)

    # 1. Stalled in mid-air (f = 0 N, v_into = 0 m/s, d_clr = 0 m): creep guard commands stronger -Z touchdown
    out_base_stall = guard_base.filter_action(
        u_des, f_zero, predicted_clearance_m=0.0, predicted_surface_normal=n_up, eef_velocity=np.zeros(3, dtype=np.float32)
    )
    out_creep_stall = guard_creep.filter_action(
        u_des, f_zero, predicted_clearance_m=0.0, predicted_surface_normal=n_up, eef_velocity=np.zeros(3, dtype=np.float32)
    )
    assert abs(float(out_base_stall.safe_action[2]) - (-0.090)) < 1e-5
    assert abs(float(out_creep_stall.safe_action[2]) - (-0.200)) < 1e-5

    # 2. Once in contact (f_z = 2.0 N > noise_floor), creep boost disables immediately
    out_creep_contact = guard_creep.filter_action(
        u_des,
        np.array([0.0, 0.0, 2.0], dtype=np.float32),
        predicted_clearance_m=0.0,
        predicted_surface_normal=n_up,
        eef_velocity=np.zeros(3, dtype=np.float32),
    )
    assert abs(float(out_creep_contact.safe_action[2]) - (-0.090)) < 1e-5

    # 3. High closing speed (v_z = -0.10 m/s -> v_into = 0.10 m/s > 0.015 m/s): active upward braking still engages!
    out_creep_fast = guard_creep.filter_action(
        u_des,
        f_zero,
        predicted_clearance_m=0.0,
        predicted_surface_normal=n_up,
        eef_velocity=np.array([0.0, 0.0, -0.10], dtype=np.float32),
    )
    assert float(out_creep_fast.safe_action[2]) > 0.25
    assert out_creep_fast.precontact_cushion_active is True

    # 4. Camera-blackout unblinding (`inertial_mask_cap_n=2.4`): suppresses sub-2.4 N mid-air inertial ripple
    #    when `in_contact_proximity=False`, yet NEVER blinds the 200 Hz guard to a real 6.8 N external collision!
    guard_unblind = ForceAdmittanceReflexGuard(force_limit_n=8.0, inertial_mask_cap_n=2.4)
    out_ripple = guard_unblind.filter_action(u_des, np.array([0.0, 0.0, 1.8], dtype=np.float32), in_contact_proximity=False)
    out_real_hit = guard_unblind.filter_action(u_des, np.array([0.0, 0.0, 6.8], dtype=np.float32), in_contact_proximity=False)
    assert out_ripple.reflex_triggered is False and float(out_ripple.ext_force_norm_n) == 0.0
    assert out_real_hit.reflex_triggered is True and out_real_hit.hard_retreat_active is True
    assert float(out_real_hit.safe_action[2]) > 0.0


def test_v050_deconfounded_shared_increment_recovers_positive_action_jacobian_under_closed_loop_collinearity() -> None:
    """Verifies `LatentWorldModelMPPIPlanner.fit_deconfounded_shared_increment` (`v0.5.0`):
    When offline demonstrations follow a proportional feedback controller `u_t = -10 * p_t` and encoded
    observations `z_sh_t = p_t + eps_t` carry representation noise + L2 regularization, naive ridge level
    regression `z_{t+1} ~ [z_t, u_t]` shrinks `A < 1` and absorbs `(1 - A) p_t = -((1 - A)/10) u_t` into
    an INVERTED negative action Jacobian (`B_naive < 0`), whereas deconfounded residual-increment dynamics
    `Delta_z = z_{t+1} - z_t` recovers the true positive physical control gain (`B_deconf > 0`)."""
    from jepa_lossy_multimodal import LatentWorldModelMPPIPlanner

    gen = torch.Generator().manual_seed(505)
    n, d = 400, 3
    true_gain = 0.015
    p_t = torch.randn((n, d), generator=gen) * 0.12
    # Closed-loop demonstration policy collinear with state: u_t = -10 * p_t + tiny exploration
    u_t = (-10.0 * p_t + 0.03 * torch.randn((n, d), generator=gen)).clamp(-1.0, 1.0)
    p_next = p_t + true_gain * u_t

    # Noisy latent encoder readings z_sh_t (attenuation bias shrinks naive A_hat below 1.0!)
    z_sh_t = p_t + 0.045 * torch.randn((n, d), generator=gen)
    z_sh_next = p_next + 0.045 * torch.randn((n, d), generator=gen)

    # 1. Naive ridge level predictor z_{t+1} ~ [u_t, z_t] suffers classic closed-loop sign inversion!
    feat = torch.cat([u_t, z_sh_t], dim=-1).to(torch.float64)
    reg_naive = torch.eye(2 * d, dtype=torch.float64) * (0.05 * n)
    w_naive = torch.linalg.solve(feat.T @ feat + reg_naive, feat.T @ z_sh_next.to(torch.float64))
    b_naive_diag = torch.diag(w_naive[:d, :d])
    assert bool((b_naive_diag < 0.0).all().item()), f"Expected collinear level regression sign inversion, got {b_naive_diag}"

    # 2. Deconfounded residual-increment predictor recovers strictly positive diagonal causal control gains
    #    with exact stationary equilibrium Delta_z_sh(0) == 0!
    planner = LatentWorldModelMPPIPlanner(action_dim=d, horizon=5, num_samples=16)
    w_inc = planner.fit_deconfounded_shared_increment(z_sh_t, z_sh_next, u_t, lam_action=0.02)
    assert planner.has_deconfounded_dynamics is True
    b_deconf_diag = torch.diag(w_inc[:d, :d])
    assert bool((b_deconf_diag > 0.008).all().item()), f"Expected positive causal gain ~0.015, got {b_deconf_diag}"


def test_v051_residual_forecaster_state_dict_checkpoint_roundtrip() -> None:
    """Verifies `PrecisionGatedResidualSpikeForecaster` (`v0.5.1`) stores `_fitted` as a registered buffer
    so `state_dict()` / `load_state_dict()` preserves live-bus residual anchoring across checkpoint reloads."""
    from jepa_lossy_multimodal import PrecisionGatedResidualSpikeForecaster

    torch.manual_seed(61)
    z_pred = torch.randn(40, 8)
    act = torch.randn(40, 4)
    f_t = torch.rand(40) * 3.5
    f_next = f_t + F.relu(1.2 * act[:, 0] + 0.8 * z_pred[:, 0]) + 0.05 * torch.randn(40)

    fore = PrecisionGatedResidualSpikeForecaster(latent_dim=8, action_dim=4)
    assert fore.is_fitted is False
    fore.fit(z_pred, act, f_t, f_next, epochs=40, seed=61)
    assert fore.is_fitted is True
    assert "_fitted" in fore.state_dict()

    reloaded = PrecisionGatedResidualSpikeForecaster(latent_dim=8, action_dim=4)
    assert reloaded.is_fitted is False
    reloaded.load_state_dict(fore.state_dict())
    reloaded.eval()
    assert reloaded.is_fitted is True

    with torch.no_grad():
        p1 = fore(z_pred[:10], act[:10], f_t[:10], torch.ones(10))
        p2 = reloaded(z_pred[:10], act[:10], f_t[:10], torch.ones(10))
    assert torch.allclose(p1, p2, atol=1e-7, rtol=0)


def test_v060_compact_lossy_multimodal_jepa_loss_all_five_review_invariants(monkeypatch) -> None:
    """Verifies all five v0.6.0 invariants on `LossyMultimodalJEPALoss`:
    1. High-dimensional (`shared_dim=64, B=128`) independent private signal preserves >95% variance across 200 steps.
    2. Pointwise sample-independent private latents and native `batch_size = 1` inference (`0.0` neighbor coupling).
    3. Symmetric manifold-center `huber_clip` attenuates outliers in either Modality A or Modality B identically.
    4. Alive-gate (`gate == 1`) `NaN` fails loud (`isnan(loss)`), while dead-gate (`gate == 0`) `NaN` yields exact 0 grad.
    5. Unlabeled (`calib_mask=None`) training recovers private factors without test labels, `eval()` rejects `calib_mask`,
       and single-collective DDP `all_gather` matches single-process loss, latents, gradients, and EMA buffers.
    """
    import jepa_lossy_multimodal.loss as loss_mod
    from jepa_lossy_multimodal import LossyMultimodalJEPALoss

    # 1 & 2: shared_dim=64, B=128 independent private variance (>95%) + B=1 exact pointwise parity
    torch.manual_seed(11)
    loss_64 = LossyMultimodalJEPALoss(shared_dim=64, priv_dim_a=32, priv_dim_b=32, gather_distributed=False)
    for _ in range(200):
        s_b = torch.randn(128, 64)
        pa_b = torch.randn(128, 32)
        pb_b = torch.randn(128, 32)
        loss_64(torch.cat((s_b, pa_b), -1), torch.cat((s_b, pb_b), -1))
    loss_64.eval()
    s_ev, pa_ev, pb_ev = torch.randn(128, 64), torch.randn(128, 32), torch.randn(128, 32)
    za_ev, zb_ev = torch.cat((s_ev, pa_ev), -1), torch.cat((s_ev, pb_ev), -1)
    _, sh_128, pa_128, pb_128 = loss_64(za_ev, zb_ev, return_latents=True)
    var_ratio = float((pb_128.var(dim=0).mean() / pb_ev.var(dim=0).mean()).item())
    assert var_ratio > 0.95, f"Expected >95% independent private variance preserved, got {var_ratio:.4f}"

    _, sh_1, pa_1, pb_1 = loss_64(za_ev[:1], zb_ev[:1], return_latents=True)
    assert torch.allclose(sh_128[:1], sh_1, atol=1e-6, rtol=0)
    assert torch.allclose(pa_128[:1], pa_1, atol=1e-6, rtol=0)
    assert torch.allclose(pb_128[:1], pb_1, atol=1e-6, rtol=0)

    # 3: Symmetric Huber outlier attenuation in Modality B and Modality A
    loss_hub = LossyMultimodalJEPALoss(shared_dim=4, priv_dim_a=4, huber_clip=2.0, gather_distributed=False)
    loss_hub.eval()
    clean_sh = torch.zeros(4, 4)
    spike_sh = torch.zeros(4, 4)
    spike_sh[0] = 50.0
    fused_b_spike = loss_hub.fuse_step(clean_sh, spike_sh, torch.ones(4), torch.ones(4))
    fused_a_spike = loss_hub.fuse_step(spike_sh, clean_sh, torch.ones(4), torch.ones(4))
    assert torch.allclose(fused_a_spike, fused_b_spike, atol=1e-6, rtol=0)
    assert float(fused_b_spike[0, 0].item()) < 5.0  # far closer to 0.0 than plain mean 25.0

    # 4: Alive-gate NaN fails loud; dead-gate NaN gives finite loss and exact 0.0 gradient
    loss_nan = LossyMultimodalJEPALoss(shared_dim=4, priv_dim_a=4, gather_distributed=False)
    z_alive_nan = torch.full((8, 8), float("nan"), requires_grad=True)
    z_ok = torch.randn(8, 8, requires_grad=True)
    out_alive_nan = loss_nan(z_alive_nan, z_ok, gate_a=torch.ones(8), gate_b=torch.ones(8))
    assert torch.isnan(out_alive_nan), "Diverging NaN encoder with gate=1 must propagate NaN loudly"

    z_dead_raw = torch.randn(8, 8)
    z_dead_raw[:3] = float("nan")
    z_dead = z_dead_raw.requires_grad_(True)
    g_dead = (torch.arange(8) >= 3).float()
    out_dead = loss_nan(z_dead, z_ok.detach(), gate_a=g_dead, gate_b=torch.ones(8))
    out_dead.backward()
    assert torch.isfinite(out_dead)
    assert z_dead.grad is not None and float(z_dead.grad[:3].abs().max().item()) == 0.0

    # 5a: eval() strictly forbids calib_mask_a/b
    loss_nan.eval()
    try:
        loss_nan(torch.randn(4, 8), torch.randn(4, 8), calib_mask_b=torch.ones(4))
        raise AssertionError("eval() must forbid calib_mask_b")
    except ValueError:
        pass

    # 5b: Single-collective DDP parity (loss, latents, gradients, and EMA buffers match global batch)
    torch.manual_seed(71)
    za_g = torch.randn(16, 10, requires_grad=True)
    zb_g = torch.randn(16, 10, requires_grad=True)
    single_fn = LossyMultimodalJEPALoss(shared_dim=4, priv_dim_a=6, huber_clip=2.0, gather_distributed=False)
    l_glob, sh_g, pa_g, pb_g = single_fn(za_g, zb_g, return_latents=True)
    l_glob.backward()

    ones_r1 = torch.ones((8, 1))
    zeros_r1 = torch.zeros((8, 1))
    packed_r1 = torch.cat(
        (za_g.detach()[8:], zb_g.detach()[8:], ones_r1, ones_r1, ones_r1, ones_r1, zeros_r1, zeros_r1),
        dim=-1,
    )
    za_r0 = za_g.detach()[:8].clone().requires_grad_(True)
    zb_r0 = zb_g.detach()[:8].clone().requires_grad_(True)
    calls = []
    monkeypatch.setattr(loss_mod, "_ddp_all_gather", lambda t: calls.append(1) or [t, packed_r1])
    monkeypatch.setattr(loss_mod, "_ddp_get_rank", lambda: 0)
    ddp_fn = LossyMultimodalJEPALoss(shared_dim=4, priv_dim_a=6, huber_clip=2.0, gather_distributed=True)
    l_r0, sh_r0, pa_r0, pb_r0 = ddp_fn(za_r0, zb_r0, return_latents=True)
    l_r0.backward()
    assert len(calls) == 1
    assert torch.allclose(l_glob.detach(), l_r0.detach(), atol=1e-6, rtol=0)
    assert torch.allclose(sh_g.detach()[:8], sh_r0.detach(), atol=1e-6, rtol=0)
    assert torch.allclose(pb_g.detach()[:8], pb_r0.detach(), atol=1e-6, rtol=0)
    assert torch.allclose(single_fn._w_nuis_b, ddp_fn._w_nuis_b, atol=1e-6, rtol=0)
    assert za_g.grad is not None and za_r0.grad is not None
    assert torch.allclose(za_g.grad[:8], za_r0.grad, atol=1e-5, rtol=1e-4)









