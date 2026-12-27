"""Intent-verifying unit and property tests for `jepa-lossy-multimodal` (`v0.1.0`).

Tests encode WHY each mathematical mechanism in `LossyMultimodalGramLoss` exists:
  1. Preserves sensor-private contact force that symmetric cross-modal JEPA erases (arXiv:2610.39302).
  2. Strips curved nonlinear pose-gravity functions (cos(q), q^2) that defeat linear Cov=0 orthogonality.
  3. Beats trivial unaligned concatenation [z_A, z_B] when either sensor drops out (cross-imputation).
  4. Guarantees exact 0.00e+00 leakage of dead/blacked-out frames (gate == 0) into private memory.
  5. Preserves B=0 empty-batch and bfloat16/float32/float64 numerical safety.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lossy_multimodal import (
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
