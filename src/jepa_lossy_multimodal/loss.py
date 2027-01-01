"""Precision-gated Intersection-Complement Factorization for Lossy Multimodal JEPAs (`v0.6.0`).

Addresses six failure modes in asymmetric multimodal representation learning and contact-rich robotics:
  1. Modality-private erasure under symmetric cross-modal alignment (Liang et al., NeurIPS 2023; Dufumier et al.,
     ICLR 2025; Theorem 1a) and partial-observability breakdown of unimodal Platonic convergence (noted as an open
     limitation by Balestriero & LeCun, 2026, arXiv:2610.39302).
  2. Nonlinear manifold curving (`Cov=0` in linear splits and Domain Separation Networks [Bousmalis et al., 2016]
     cheated by curved pose functions such as `cos(q)` gravity wrench or `z_0^2 - 1`), resolved without `P > N`
     mini-batch overfitting via dataset-wide EMA sufficient-statistic residualization.
  3. Pose-coupled gravity and multiplicative pose-modulation leakage into force-torque latents,
     defeated by excluding z_shared from private Koopman transition predictors.
  4. Action-echo shortcuts on compliant vs. rigid contact, defeated via bidirectional Koopman +
     detached-input nonlinear residual transition dynamics.
  5. Asymmetric sensor dropout collapse in trivial unaligned concatenation [z_A, z_B], defeated via
     zero-mean marginal CCA shared whitening, dropout self-consistency, and causal belief coasting.
  6. Camera-blackout noise absorption into private subspaces, defeated by strict algebraic masking
     and precision-weighting by live sensor-health gates g_A, g_B in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossyMultimodalOutput:
    """Structured output for `LossyMultimodalGramLoss`."""

    loss: torch.Tensor
    z_shared_fused: torch.Tensor
    z_priv_a: torch.Tensor
    z_priv_b: torch.Tensor
    z_full_fused: torch.Tensor
    z_next_full_pred: torch.Tensor
    metrics: dict[str, float]


def compute_sensor_health_gate(
    obs: torch.Tensor,
    *,
    is_image: bool = False,
    min_pixel_std: float = 0.015,
    min_l1_activity: float = 1e-4,
) -> torch.Tensor:
    """Compute per-sample live sensor-health precision gate `g in {0.0, 1.0}` (`[B]`, float32).

    For RGB images (`[B, C, H, W]` in `[0, 1]` or `[0, 255]`), detects camera blackouts, constant dead
    frames, or NaN/Inf corruptions. For vector telemetry (`[B, D]`, such as 6-axis wrist force-torque),
    detects NaN/Inf packet drops or exact all-zero dropped sentinel packets (`|obs|_1 <= min_l1_activity`).
    """
    if obs.shape[0] == 0:
        return torch.zeros((0,), device=obs.device, dtype=torch.float32)

    flat = obs.reshape(obs.shape[0], -1).to(dtype=torch.float32)
    finite = torch.isfinite(flat).all(dim=-1)
    safe = torch.where(torch.isfinite(flat), flat, torch.zeros_like(flat))

    if is_image:
        max_val = safe.abs().amax()
        scale = torch.where(
            max_val > 2.0,
            torch.tensor(255.0, device=obs.device),
            torch.tensor(1.0, device=obs.device),
        )
        normed = safe / scale
        std_ok = normed.std(dim=-1, unbiased=False) > min_pixel_std
        active = finite & std_ok
    else:
        l1_ok = safe.abs().mean(dim=-1) > min_l1_activity
        active = finite & l1_ok

    return active.to(dtype=torch.float32)


def rbf_hsic_independence_penalty(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor | None = None,
    max_samples: int = 96,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fast BLAS-backed weighted RBF Hilbert-Schmidt Independence Criterion (HSIC) (`0` sync stalls)."""
    n = x.shape[0]
    if n < 4 or x.shape[-1] == 0 or y.shape[-1] == 0:
        return x.new_zeros(())

    xf = x.to(dtype=torch.float32)
    yf = y.to(dtype=torch.float32)
    if weight is not None:
        wf = weight.reshape(-1).to(dtype=torch.float32).clamp(0.0, 1.0)
    else:
        wf = torch.ones((n,), device=x.device, dtype=torch.float32)

    xf = torch.where(wf.unsqueeze(-1) > 0.0, xf, torch.zeros_like(xf))
    yf = torch.where(wf.unsqueeze(-1) > 0.0, yf, torch.zeros_like(yf))

    if xf.shape[0] > max_samples:
        stride = max(1, xf.shape[0] // max_samples)
        xf = xf[::stride][:max_samples]
        yf = yf[::stride][:max_samples]
        wf = wf[::stride][:max_samples]

    w_sum = wf.sum().clamp(min=1.0)
    w_norm = wf / w_sum
    w_outer = w_norm.unsqueeze(1) * w_norm.unsqueeze(0)

    # Pure GEMM pairwise squared distances (20x faster than torch.cdist backward on CPU)
    xn2 = xf.pow(2).sum(dim=-1, keepdim=True)
    yn2 = yf.pow(2).sum(dim=-1, keepdim=True)
    dx2 = (xn2 + xn2.T - 2.0 * (xf @ xf.T)).clamp(min=0.0)
    dy2 = (yn2 + yn2.T - 2.0 * (yf @ yf.T)).clamp(min=0.0)

    bw_x = (dx2.detach() * w_outer).sum().clamp(min=1e-2)
    bw_y = (dy2.detach() * w_outer).sum().clamp(min=1e-2)

    kx = torch.exp(-dx2 / (bw_x + eps))
    ky = torch.exp(-dy2 / (bw_y + eps))

    kx_row = (kx * w_norm.unsqueeze(0)).sum(dim=1, keepdim=True)
    kx_col = (kx * w_norm.unsqueeze(1)).sum(dim=0, keepdim=True)
    kx_all = (kx * w_outer).sum()
    kx_c = kx - kx_row - kx_col + kx_all

    ky_row = (ky * w_norm.unsqueeze(0)).sum(dim=1, keepdim=True)
    ky_col = (ky * w_norm.unsqueeze(1)).sum(dim=0, keepdim=True)
    ky_all = (ky * w_outer).sum()
    ky_c = ky - ky_row - ky_col + ky_all

    valid = (wf.sum() >= 4.0).to(dtype=torch.float32)
    hsic = (kx_c * ky_c * w_outer).sum() * valid
    return hsic.to(dtype=x.dtype)


def _shared_basis_dim(shared_dim: int) -> int:
    """Exact column count of `_nonlinear_shared_basis`."""
    d = int(shared_dim)
    m = min(d, 6)
    pairs = (m * (m - 1)) // 2
    if d <= 3:
        return 1 + 10 * d + 8 * pairs
    # For d >= 4, use smooth degree-2 + fundamental trig + bilinear pairs to strip R(q)^T m g
    # without overfitting sharp spatial contact boundaries
    return 1 + 4 * d + pairs


def _nonlinear_shared_basis(
    z_sh: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    bounded_extrapolation: bool = False,
) -> torch.Tensor:
    """Rotation-capable polynomial + trigonometric cross-basis `Phi(z_sh)`."""
    zn = ((z_sh.to(dtype=torch.float32) - mean) / std.clamp(min=0.1)).clamp(-4.5, 4.5)
    if bounded_extrapolation:
        zn = 2.4 * torch.tanh(zn / 2.4)
    bsz, d = zn.shape
    ones = torch.ones((bsz, 1), device=zn.device, dtype=torch.float32)
    if d <= 3:
        feats = [
            ones,
            zn,
            zn.pow(2),
            zn.pow(3),
            zn.pow(4),
            torch.cos(1.1 * zn),
            torch.sin(1.1 * zn),
            torch.cos(2.2 * zn),
            torch.sin(2.2 * zn),
            torch.cos(3.3 * zn),
            torch.sin(3.3 * zn),
        ]
        if d > 1:
            max_pairs = min(d, 6)
            cross = []
            c15 = torch.cos(1.5 * zn[:, :max_pairs])
            s15 = torch.sin(1.5 * zn[:, :max_pairs])
            for i in range(max_pairs):
                for j in range(i + 1, max_pairs):
                    zi = zn[:, i]
                    zj = zn[:, j]
                    cross.extend(
                        [
                            (zi * zj).unsqueeze(-1),
                            (zi.pow(2) * zj).unsqueeze(-1),
                            (zi * zj.pow(2)).unsqueeze(-1),
                            (zi.pow(2) * zj.pow(2)).unsqueeze(-1),
                            (c15[:, i] * c15[:, j]).unsqueeze(-1),
                            (s15[:, i] * s15[:, j]).unsqueeze(-1),
                            (c15[:, i] * s15[:, j]).unsqueeze(-1),
                            (s15[:, i] * c15[:, j]).unsqueeze(-1),
                        ]
                    )
            if cross:
                feats.append(torch.cat(cross, dim=-1))
        return torch.cat(feats, dim=-1)

    feats = [ones, zn, zn.pow(2), torch.cos(1.1 * zn), torch.sin(1.1 * zn)]
    max_pairs = min(d, 6)
    cross = [(zn[:, i] * zn[:, j]).unsqueeze(-1) for i in range(max_pairs) for j in range(i + 1, max_pairs)]
    if cross:
        feats.append(torch.cat(cross, dim=-1))
    return torch.cat(feats, dim=-1)


def _weighted_ridge_solve(
    phi: torch.Tensor,
    target: torch.Tensor,
    gate: torch.Tensor,
    lam: float = 1e-2,
) -> torch.Tensor:
    """Differentiable precision-gated ridge solve avoiding CUDA cuSOLVER tiny-matrix stalls."""
    gf = gate.reshape(-1, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
    g_sum = gf.sum().clamp(min=1.0)
    sqrt_g = torch.sqrt(gf)
    phi_w = phi * sqrt_g
    y_w = target * sqrt_g

    gram = (phi_w.T @ phi_w) / g_sum
    rhs = (phi_w.T @ y_w) / g_sum
    m = gram.shape[0]
    reg = torch.eye(m, device=phi.device, dtype=torch.float32) * float(lam)
    reg[0, 0] = 1e-6
    sys_mat = gram + reg
    if sys_mat.is_cuda and m <= 160:
        return torch.linalg.solve(sys_mat.cpu(), rhs.cpu()).to(phi.device)
    return torch.linalg.solve(sys_mat, rhs)


def _bounded_trig_basis_mask(shared_dim: int, basis_dim: int, device: torch.device) -> torch.Tensor:
    """Boolean mask selecting strictly bounded `[1, cos(...), sin(...)]` SO(3) columns of `_nonlinear_shared_basis`
    while excluding unbounded polynomial columns (`zn^2, zn^3, zn^4, zi*zj`) that extrapolate out-of-band."""
    d = int(shared_dim)
    mask = torch.zeros((basis_dim,), device=device, dtype=torch.bool)
    mask[0] = True
    if d <= 3:
        # Columns: [1 (1), zn (d), zn^2 (d), zn^3 (d), zn^4 (d), cos/sin 1.1..3.3 (6d), pairs (8 * pairs)]
        trig_start = 1 + 4 * d
        trig_end = min(basis_dim, 1 + 10 * d)
        mask[trig_start:trig_end] = True
        idx = 1 + 10 * d
        while idx + 8 <= basis_dim:
            # Last 4 entries of each 8-tuple are bounded trig products (cos*cos, sin*sin, cos*sin, sin*cos)
            mask[idx + 4 : idx + 8] = True
            idx += 8
    else:
        # Columns: [1 (1), zn (d), zn^2 (d), cos(1.1*zn) (d), sin(1.1*zn) (d), zi*zj (pairs)]
        trig_start = 1 + 2 * d
        trig_end = min(basis_dim, 1 + 4 * d)
        mask[trig_start:trig_end] = True
    return mask


def _degree_weighted_tare_ridge_solve(
    phi: torch.Tensor,
    target: torch.Tensor,
    gate: torch.Tensor,
    shared_dim: int,
    lam: float = 0.08,
    base_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Elevation-safe zero-gradient two-stage SO(3) solver for short (`K = 10`) post-lift free-air payload tares.

    Stage 1 estimates an overdetermined isotropic + shrunk-diagonal mass-ratio multiplier `gamma` (`~2` effective
    DOF per channel, never a dense `priv_dim x priv_dim` matrix) on the full-workspace offline `calib_mask_b`
    gravity manifold `Phi(z_sh) @ W_0`, preventing hover-to-table elevation extrapolation.
    Stage 2 fits a strongly shrunk residual strictly on bounded trigonometric `SO(3)` columns (`|cos|, |sin| <= 1`,
    zeroing unbounded `zn^2, zn^3, zn^4, zi*zj` columns when `W_0` is active) to absorb off-center CoM shifts.
    """
    m = phi.shape[-1]
    out_dim = target.shape[-1]
    if phi.shape[0] == 0 or out_dim == 0:
        return torch.zeros((m, out_dim), device=phi.device, dtype=torch.float32)

    gf = gate.reshape(-1, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
    if float(gf.sum().item()) < 1.0:
        return torch.zeros((m, out_dim), device=phi.device, dtype=torch.float32)

    phi_f = phi.to(dtype=torch.float32)
    target_safe = torch.where(gf > 0.0, target.to(dtype=torch.float32), torch.zeros_like(target, dtype=torch.float32))
    g_sum = gf.sum().clamp(min=1.0)
    sqrt_g = torch.sqrt(gf)

    has_base_w = base_w is not None and float(base_w.abs().sum().item()) > 1e-8
    dw_stage1 = torch.zeros((m, out_dim), device=phi.device, dtype=torch.float32)
    if has_base_w:
        assert base_w is not None
        w0 = base_w.to(device=phi.device, dtype=torch.float32)
        g0_hat = phi_f @ w0  # [K, out_dim]
        g0_mean = (g0_hat * gf).sum(dim=0, keepdim=True) / g_sum
        y_mean = (target_safe * gf).sum(dim=0, keepdim=True) / g_sum
        g0_c = torch.where(gf > 0.0, g0_hat - g0_mean, torch.zeros_like(g0_hat))
        y_c = torch.where(gf > 0.0, target_safe - y_mean, torch.zeros_like(target_safe))

        # Global scalar mass ratio across all K * out_dim observations (1 parameter for 20-90+ scalars -> zero overfitting)
        num_iso = (gf * g0_c * y_c).sum()
        den_iso = (gf * g0_c.pow(2)).sum() + 1e-3 * g_sum
        gamma_iso = (num_iso / den_iso).clamp(-0.95, 8.0)

        # Shrunk per-channel diagonal gain refinement (zero cross-channel overfitting)
        res_iso = y_c - gamma_iso * g0_c
        num_diag = (gf * g0_c * res_iso).sum(dim=0)
        den_diag = (gf * g0_c.pow(2)).sum(dim=0) + max(0.05, 2.0 * float(lam)) * g_sum
        gamma_vec = (gamma_iso + num_diag / den_diag).clamp(-0.95, 8.0)  # [out_dim]

        b0_vec = y_mean.squeeze(0) - gamma_vec * g0_mean.squeeze(0)
        dw_stage1 = w0 * gamma_vec.unsqueeze(0)
        dw_stage1[0, :] = dw_stage1[0, :] + b0_vec

    residual = torch.where(gf > 0.0, target_safe - (phi_f @ dw_stage1), torch.zeros_like(target_safe))
    d = int(shared_dim)
    base_lam = max(1e-4, float(lam))

    if has_base_w:
        # Restrict Stage-2 CoM residual strictly to bounded SO(3) [1, cos, sin] columns (zero unbounded polynomial drift!)
        b_mask = _bounded_trig_basis_mask(d, m, phi.device)
        phi_sub = phi_f[:, b_mask]
        phi_w = phi_sub * sqrt_g
        y_w = residual * sqrt_g
        gram_sub = (phi_w.T @ phi_w) / g_sum
        rhs_sub = (phi_w.T @ y_w) / g_sum
        m_sub = gram_sub.shape[0]
        pen_sub = torch.full((m_sub,), max(0.06, 3.5 * base_lam), device=phi.device, dtype=torch.float32)
        pen_sub[0] = 1e-4
        sys_sub = gram_sub + torch.diag(pen_sub)
        w_sub = (
            torch.linalg.solve(sys_sub.cpu(), rhs_sub.cpu()).to(phi.device)
            if (sys_sub.is_cuda and m_sub <= 160)
            else torch.linalg.solve(sys_sub, rhs_sub)
        )
        dw_stage2 = torch.zeros((m, out_dim), device=phi.device, dtype=torch.float32)
        dw_stage2[b_mask, :] = w_sub
        return dw_stage1 + dw_stage2

    phi_w = phi_f * sqrt_g
    y_w = residual * sqrt_g
    gram = (phi_w.T @ phi_w) / g_sum
    rhs = (phi_w.T @ y_w) / g_sum
    pen = torch.full((m,), 25.0 * base_lam, device=phi.device, dtype=torch.float32)
    pen[0] = 1e-5
    if d <= 3:
        pen[1 : 1 + d] = 2.0 * base_lam
        pen[1 + d : 1 + 4 * d] = 40.0 * base_lam
        pen[1 + 4 * d : 1 + 10 * d] = base_lam
    else:
        pen[1 : 1 + d] = 2.0 * base_lam
        pen[1 + 2 * d : 1 + 4 * d] = base_lam
    sys_mat = gram + torch.diag(pen)
    dw_stage2 = (
        torch.linalg.solve(sys_mat.cpu(), rhs.cpu()).to(phi.device)
        if (sys_mat.is_cuda and m <= 160)
        else torch.linalg.solve(sys_mat, rhs)
    )
    return dw_stage1 + dw_stage2


def _weighted_cov_whitening_loss(
    z: torch.Tensor,
    gate: torch.Tensor,
    *,
    target_var: float = 1.0,
    offdiag_weight: float = 1.50,
    mean_weight: float = 0.85,
    quad_skew_weight: float = 0.35,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Zero-sync precision-gated zero-mean, unit-covariance, and cross-quadratic anti-collapse loss."""
    if z.shape[0] < 4 or z.shape[-1] == 0:
        return z.new_zeros(())

    zf = z.to(dtype=torch.float32)
    gf = gate.reshape(-1, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
    zf_safe = torch.where(gf > 0.0, zf, torch.zeros_like(zf))
    g_sum = gf.sum()
    valid = (g_sum >= 3.0).to(dtype=torch.float32)
    denom_mean = g_sum.clamp(min=1.0)
    denom_cov = (g_sum - 1.0).clamp(min=1.0)

    mean = (zf_safe * gf).sum(dim=0, keepdim=True) / denom_mean
    raw_diff = torch.where(gf > 0.0, zf_safe - mean, torch.zeros_like(zf_safe))
    zc = raw_diff * torch.sqrt(gf)
    cov = (zc.T @ zc) / denom_cov
    diag_var = torch.diagonal(cov).clamp(min=0.0)
    std = torch.sqrt(diag_var + eps)
    target_std = float(target_var) ** 0.5

    loss_mean = mean.pow(2).mean()
    loss_std = F.relu(target_std - std).pow(2).mean() + 0.50 * (diag_var - target_var).pow(2).mean()
    d = cov.shape[0]
    if d > 1:
        off_diag = cov - torch.diag(torch.diagonal(cov))
        loss_off = off_diag.pow(2).sum() / float(d * (d - 1))
        # Forbid intra-subspace quadratic duplicates z_j = (z_i^2 - 1)/sqrt(2) that cheat Cov(z_i, z_j) = 0
        znorm = raw_diff / (std.detach().unsqueeze(0) + 1e-3)
        z_sq_c = torch.where(gf > 0.0, (znorm.pow(2).clamp(max=16.0) - 1.0) * torch.sqrt(gf), torch.zeros_like(znorm))
        znorm_w = znorm * torch.sqrt(gf)
        skew_mat = (z_sq_c.T @ znorm_w) / denom_cov
        skew_off = skew_mat - torch.diag(torch.diagonal(skew_mat))
        loss_skew = skew_off.pow(2).sum() / float(d * (d - 1))
    else:
        loss_off = cov.new_zeros(())
        loss_skew = cov.new_zeros(())

    return ((mean_weight * loss_mean + loss_std + offdiag_weight * loss_off + quad_skew_weight * loss_skew) * valid).to(
        dtype=z.dtype
    )


class LossyMultimodalGramLoss(nn.Module):
    """Intersection-Complement Gramian Factorization for asymmetric lossy multimodal JEPAs.

    Splits raw modality projections `raw_a`, `raw_b` (`[B, shared_dim + priv_dim_m]`) into:
      - `z_shared`: precision-gated cross-predicted shared intersection (`[B, shared_dim]`),
      - `z_priv_a`: nonlinearly residualized Modality-A private complement (`[B, priv_dim_a]`),
      - `z_priv_b`: nonlinearly residualized Modality-B private complement (`[B, priv_dim_b]`).

    Three structural invariants isolate true modality-private physical state (such as external contact
    force) while keeping shared state aligned under asymmetric sensor blackouts:
      1. Closed-form nonlinear projection `(I - P_{Phi(sg(z_shared))})` strips curved additive pose
         functions (such as wrist gravity `F_g(q)`) on every step while syncing an EMA operator for `B=1`.
      2. Pose-excluded bidirectional Koopman transition predictors `lin_priv_m(z_priv_m, action)`
         (receiving zero `z_shared` input, with nonlinear residual heads taking `z.detach()`) reject
         multiplicative pose modulation `cos(q) * f` and intra-subspace quadratic duplicates `z_0^2 - 1`.
      3. Strict gate masking `torch.where(gate > 0, ...)` guarantees exact `0.00e+00` blackout leakage.
    """

    def __init__(
        self,
        shared_dim: int,
        priv_dim_a: int,
        priv_dim_b: int,
        action_dim: int,
        *,
        hidden_dim: int = 64,
        prior_precision: float = 0.05,
        ridge_lambda: float = 1e-2,
        align_weight: float = 3.0,
        dyn_shared_weight: float = 1.6,
        dyn_priv_weight: float = 2.5,
        orth_weight: float = 1.0,
        hsic_weight: float = 0.15,
        gram_floor_weight: float = 1.3,
        idm_shared_weight: float = 1.0,
        obs_dim_a: int | None = None,
        obs_dim_b: int | None = None,
        suff_weight: float = 2.5,
    ) -> None:
        super().__init__()
        if shared_dim <= 0 or priv_dim_a < 0 or priv_dim_b < 0 or action_dim <= 0:
            raise ValueError("shared_dim and action_dim must be > 0; priv_dim_a/b must be >= 0.")

        self.shared_dim = int(shared_dim)
        self.priv_dim_a = int(priv_dim_a)
        self.priv_dim_b = int(priv_dim_b)
        self.action_dim = int(action_dim)
        self.full_dim = self.shared_dim + self.priv_dim_a + self.priv_dim_b
        self.prior_precision = float(prior_precision)
        self.ridge_lambda = float(ridge_lambda)

        self.align_weight = float(align_weight)
        self.dyn_shared_weight = float(dyn_shared_weight)
        self.dyn_priv_weight = float(dyn_priv_weight)
        self.orth_weight = float(orth_weight)
        self.hsic_weight = float(hsic_weight)
        self.gram_floor_weight = float(gram_floor_weight)
        self.idm_shared_weight = float(idm_shared_weight)
        self.obs_dim_a = int(obs_dim_a) if obs_dim_a is not None else None
        self.obs_dim_b = int(obs_dim_b) if obs_dim_b is not None else None
        self.suff_weight = float(suff_weight)

        basis_dim = _shared_basis_dim(self.shared_dim)
        self.register_buffer("_ema_sh_mean", torch.zeros((1, self.shared_dim), dtype=torch.float32))
        self.register_buffer("_ema_sh_std", torch.ones((1, self.shared_dim), dtype=torch.float32))
        self.register_buffer("_ema_leak_w_a", torch.zeros((basis_dim, max(1, self.priv_dim_a)), dtype=torch.float32))
        self.register_buffer("_ema_leak_w_b", torch.zeros((basis_dim, max(1, self.priv_dim_b)), dtype=torch.float32))
        self.register_buffer("_ema_innov_scale_a", torch.tensor(0.25, dtype=torch.float32))
        self.register_buffer("_ema_innov_scale_b", torch.tensor(0.25, dtype=torch.float32))
        self._has_ema = False
        self._has_innov_ema = False
        self._calib_bounded_a = False
        self._calib_bounded_b = False

        # Cross-modal residual translators in shared space so surviving modality imputes missing modality
        self.cross_a_to_b = nn.Sequential(
            nn.Linear(self.shared_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.shared_dim),
        )
        self.cross_b_to_a = nn.Sequential(
            nn.Linear(self.shared_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.shared_dim),
        )

        # Koopman linear + detached-state nonlinear residual shared transition predictor + linear shared IDM
        self.lin_shared = nn.Linear(self.shared_dim + self.action_dim, self.shared_dim, bias=False)
        self.lin_shared_rev = nn.Linear(self.shared_dim + self.action_dim, self.shared_dim, bias=False)
        self.lin_idm_shared = nn.Linear(2 * self.shared_dim, self.action_dim, bias=False)
        self.res_shared = nn.Sequential(
            nn.Linear(self.shared_dim + self.action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.shared_dim),
        )

        # Pose-excluded bidirectional Koopman + detached-state residual private predictors
        self.lin_priv_a = (
            nn.Linear(self.priv_dim_a + self.action_dim, self.priv_dim_a, bias=False)
            if self.priv_dim_a > 0
            else None
        )
        self.lin_priv_a_rev = (
            nn.Linear(self.priv_dim_a + self.action_dim, self.priv_dim_a, bias=False)
            if self.priv_dim_a > 0
            else None
        )
        self.res_priv_a = (
            nn.Sequential(
                nn.Linear(self.priv_dim_a + self.action_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.priv_dim_a),
            )
            if self.priv_dim_a > 0
            else None
        )

        self.lin_priv_b = (
            nn.Linear(self.priv_dim_b + self.action_dim, self.priv_dim_b, bias=False)
            if self.priv_dim_b > 0
            else None
        )
        self.lin_priv_b_rev = (
            nn.Linear(self.priv_dim_b + self.action_dim, self.priv_dim_b, bias=False)
            if self.priv_dim_b > 0
            else None
        )
        self.res_priv_b = (
            nn.Sequential(
                nn.Linear(self.priv_dim_b + self.action_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, self.priv_dim_b),
            )
            if self.priv_dim_b > 0
            else None
        )

        # Optional precision-gated split-subspace feature-predictive heads (prevents dropping fast force impulses
        # in favor of ultra-slow kinematic harmonics when sensor streams have mixed temporal persistence)
        self.suff_curr_a = (
            nn.Sequential(
                nn.Linear(self.shared_dim + self.priv_dim_a, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, self.obs_dim_a),
            )
            if self.obs_dim_a is not None
            else None
        )
        self.suff_next_a = (
            nn.Sequential(
                nn.Linear(self.shared_dim + self.priv_dim_a + self.action_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, self.obs_dim_a),
            )
            if self.obs_dim_a is not None
            else None
        )
        self.suff_curr_b = (
            nn.Sequential(
                nn.Linear(self.shared_dim + self.priv_dim_b, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, self.obs_dim_b),
            )
            if self.obs_dim_b is not None
            else None
        )
        self.suff_next_b = (
            nn.Sequential(
                nn.Linear(self.shared_dim + self.priv_dim_b + self.action_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, self.obs_dim_b),
            )
            if self.obs_dim_b is not None
            else None
        )

    def _fuse_shared_only(
        self,
        sh_a: torch.Tensor,
        sh_b: torch.Tensor,
        ga: torch.Tensor,
        gb: torch.Tensor,
        dtype: torch.dtype,
        prior_shared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Precision-gated shared intersection fusion (`exact 0` dependence on gated-off modality)."""
        sh_a_safe = torch.where(ga > 0.0, sh_a, torch.zeros_like(sh_a))
        sh_b_safe = torch.where(gb > 0.0, sh_b, torch.zeros_like(sh_b))

        sh_b_from_a = self.cross_a_to_b(sh_a_safe.to(dtype)).to(torch.float32)
        sh_a_from_b = self.cross_b_to_a(sh_b_safe.to(dtype)).to(torch.float32)

        raw_eff_a = torch.where(ga > 0.0, ga * sh_a_safe + (1.0 - ga) * gb * sh_a_from_b, gb * sh_a_from_b)
        raw_eff_b = torch.where(gb > 0.0, gb * sh_b_safe + (1.0 - gb) * ga * sh_b_from_a, ga * sh_b_from_a)
        norm_a = (ga + (1.0 - ga) * gb).clamp(min=1e-6)
        norm_b = (gb + (1.0 - gb) * ga).clamp(min=1e-6)
        eff_a = raw_eff_a / norm_a
        eff_b = raw_eff_b / norm_b
        w_a = torch.maximum(ga, (1.0 - ga) * gb * 0.5)
        w_b = torch.maximum(gb, (1.0 - gb) * ga * 0.5)

        p_sh = torch.zeros_like(sh_a_safe) if prior_shared is None else prior_shared.to(dtype=torch.float32)
        tau0 = self.prior_precision if prior_shared is not None else 1e-6
        both_dead = (w_a + w_b) <= 1e-6
        denom = (w_a + w_b + tau0).clamp(min=1e-6)
        fused = (w_a * eff_a + w_b * eff_b + tau0 * p_sh) / denom
        return torch.where(both_dead, p_sh, fused)

    def _residualize_private(
        self,
        raw_priv: torch.Tensor,
        z_sh_detached: torch.Tensor,
        gate: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        ema_w_buf: torch.Tensor,
        update_ema: bool,
        calib_mask: torch.Tensor | None = None,
        use_bounded_basis: bool = False,
    ) -> torch.Tensor:
        """Project out `Phi(sg(z_shared))` from `raw_priv` with exact `0` dead-row leakage.

        When `calib_mask` (`[B]` in `[0, 1]`, e.g. `1.0` on free-air calibration frames and `0.0` on
        rigid-tabletop contact frames) is provided, the nonlinear shared-basis operator `W` is fit
        strictly on `gate * calib_mask` frames so boundary-coupled external contact loads are preserved
        while curved pose-dependent gravity `R(q)^T m g` is stripped across all frames.
        """
        bsz = raw_priv.shape[0]
        gf = gate.reshape(bsz, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
        w_fit = (
            gf
            if calib_mask is None
            else (gf * calib_mask.reshape(bsz, 1).to(dtype=torch.float32).clamp(0.0, 1.0))
        )
        safe_priv = torch.where(
            gf > 0.0,
            raw_priv.to(dtype=torch.float32),
            torch.zeros_like(raw_priv, dtype=torch.float32),
        )
        phi = _nonlinear_shared_basis(
            z_sh_detached,
            mean=mean,
            std=std,
            bounded_extrapolation=(calib_mask is not None) or use_bounded_basis,
        )

        if (not self.training) and self._has_ema:
            leak = phi @ ema_w_buf.to(dtype=torch.float32)
        elif bsz >= 24:
            min_fit = 8.0 if calib_mask is not None else 16.0
            lam_use = max(self.ridge_lambda, 5e-2) if calib_mask is not None else self.ridge_lambda
            w_batch = _weighted_ridge_solve(phi, safe_priv, w_fit, lam=lam_use)
            has_enough = (w_fit.sum() >= min_fit).to(dtype=torch.float32)
            if self._has_ema:
                w_eff = has_enough * w_batch + (1.0 - has_enough) * ema_w_buf.to(dtype=torch.float32)
            else:
                w_eff = has_enough * w_batch
            if update_ema and self.training:
                with torch.no_grad():
                    alpha = 0.40 if self._has_ema else 1.0
                    ema_w_buf.lerp_(w_eff.detach().to(dtype=ema_w_buf.dtype), alpha)
            leak = phi @ w_eff
        elif self._has_ema:
            leak = phi @ ema_w_buf.to(dtype=torch.float32)
        elif bsz >= 6:
            w_small = _weighted_ridge_solve(phi, safe_priv, w_fit, lam=0.30)
            has_enough = (w_fit.sum() >= 5.0).to(dtype=torch.float32)
            leak = (phi @ w_small) * has_enough
        else:
            leak = torch.zeros_like(safe_priv)

        return torch.where(gf > 0.0, safe_priv - leak, torch.zeros_like(safe_priv))

    def compute_shared_basis(
        self,
        z_sh: torch.Tensor,
        *,
        use_bounded_basis: bool | None = None,
    ) -> torch.Tensor:
        """Evaluate synced nonlinear shared basis `Phi(z_sh)` using stored EMA shared statistics."""
        mean_use = self._ema_sh_mean.to(device=z_sh.device, dtype=torch.float32)
        std_use = self._ema_sh_std.to(device=z_sh.device, dtype=torch.float32)
        bounded = self._calib_bounded_b if use_bounded_basis is None else bool(use_bounded_basis)
        return _nonlinear_shared_basis(
            z_sh.to(dtype=torch.float32),
            mean=mean_use,
            std=std_use,
            bounded_extrapolation=bounded,
        )

    def fuse_single_step(
        self,
        raw_a: torch.Tensor,
        raw_b: torch.Tensor,
        gate_a: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        *,
        prior_shared: torch.Tensor | None = None,
        prior_priv_a: torch.Tensor | None = None,
        prior_priv_b: torch.Tensor | None = None,
        calib_mask_a: torch.Tensor | None = None,
        calib_mask_b: torch.Tensor | None = None,
        payload_tare_w_b: torch.Tensor | None = None,
        update_ema: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precision-gated fusion returning `(z_shared, z_priv_a, z_priv_b, z_full)` (`0` blackout leakage)."""
        bsz = raw_a.shape[0]
        if bsz == 0:
            empty_sh = raw_a.new_zeros((0, self.shared_dim))
            empty_pa = raw_a.new_zeros((0, self.priv_dim_a))
            empty_pb = raw_b.new_zeros((0, self.priv_dim_b))
            empty_full = raw_a.new_zeros((0, self.full_dim))
            return empty_sh, empty_pa, empty_pb, empty_full

        dtype = raw_a.dtype
        ga = (
            torch.ones((bsz, 1), device=raw_a.device, dtype=torch.float32)
            if gate_a is None
            else gate_a.reshape(bsz, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
        )
        gb = (
            torch.ones((bsz, 1), device=raw_b.device, dtype=torch.float32)
            if gate_b is None
            else gate_b.reshape(bsz, 1).to(dtype=torch.float32).clamp(0.0, 1.0)
        )

        safe_a = torch.where(ga > 0.0, raw_a.to(dtype=torch.float32), torch.zeros_like(raw_a, dtype=torch.float32))
        safe_b = torch.where(gb > 0.0, raw_b.to(dtype=torch.float32), torch.zeros_like(raw_b, dtype=torch.float32))

        sh_a = safe_a[:, : self.shared_dim]
        sh_b = safe_b[:, : self.shared_dim]
        z_sh = self._fuse_shared_only(sh_a, sh_b, ga, gb, dtype=dtype, prior_shared=prior_shared)

        any_g = torch.maximum(ga, gb)
        sh_sg = z_sh.detach()
        if (not self.training) and self._has_ema:
            mean_use = self._ema_sh_mean.to(dtype=torch.float32)
            std_use = self._ema_sh_std.to(dtype=torch.float32)
        elif bsz >= 24:
            g_sum = any_g.sum().clamp(min=1.0)
            b_mean = (sh_sg * any_g).sum(dim=0, keepdim=True) / g_sum
            b_var = ((sh_sg - b_mean).pow(2) * any_g).sum(dim=0, keepdim=True) / g_sum
            b_std = torch.sqrt(b_var + 1e-3).clamp(min=0.1)
            if update_ema and self.training:
                with torch.no_grad():
                    alpha = 0.40 if self._has_ema else 1.0
                    self._ema_sh_mean.lerp_(b_mean.to(dtype=self._ema_sh_mean.dtype), alpha)
                    self._ema_sh_std.lerp_(b_std.to(dtype=self._ema_sh_std.dtype), alpha)
            mean_use, std_use = b_mean, b_std
        else:
            mean_use = self._ema_sh_mean.to(dtype=torch.float32)
            std_use = self._ema_sh_std.to(dtype=torch.float32)

        if self.priv_dim_a > 0:
            if update_ema and self.training and (calib_mask_a is not None):
                self._calib_bounded_a = True
            raw_pa = safe_a[:, self.shared_dim : self.shared_dim + self.priv_dim_a]
            clean_pa = self._residualize_private(
                raw_pa,
                sh_sg,
                ga,
                mean_use,
                std_use,
                self._ema_leak_w_a,
                update_ema=update_ema,
                calib_mask=calib_mask_a,
                use_bounded_basis=self._calib_bounded_a,
            )
            fallback_pa = torch.zeros_like(clean_pa) if prior_priv_a is None else prior_priv_a.to(torch.float32)
            z_pa = torch.where(ga > 0.0, ga * clean_pa + (1.0 - ga) * fallback_pa, fallback_pa)
        else:
            z_pa = raw_a.new_zeros((bsz, 0), dtype=torch.float32)

        if self.priv_dim_b > 0:
            if update_ema and self.training and (calib_mask_b is not None):
                self._calib_bounded_b = True
            raw_pb = safe_b[:, self.shared_dim : self.shared_dim + self.priv_dim_b]
            clean_pb = self._residualize_private(
                raw_pb,
                sh_sg,
                gb,
                mean_use,
                std_use,
                self._ema_leak_w_b,
                update_ema=update_ema,
                calib_mask=calib_mask_b,
                use_bounded_basis=self._calib_bounded_b,
            )
            if payload_tare_w_b is not None:
                phi_tare = self.compute_shared_basis(
                    sh_sg,
                    use_bounded_basis=(calib_mask_b is not None) or self._calib_bounded_b,
                )
                tare_leak = phi_tare @ payload_tare_w_b.to(device=phi_tare.device, dtype=torch.float32)
                clean_pb = torch.where(gb > 0.0, clean_pb - tare_leak, torch.zeros_like(clean_pb))
            fallback_pb = torch.zeros_like(clean_pb) if prior_priv_b is None else prior_priv_b.to(torch.float32)
            z_pb = torch.where(gb > 0.0, gb * clean_pb + (1.0 - gb) * fallback_pb, fallback_pb)
        else:
            z_pb = raw_b.new_zeros((bsz, 0), dtype=torch.float32)

        if update_ema and self.training and bsz >= 24:
            self._has_ema = True

        z_full = torch.cat([z_sh, z_pa, z_pb], dim=-1)
        return z_sh.to(dtype), z_pa.to(dtype), z_pb.to(dtype), z_full.to(dtype)

    def predict_next(
        self,
        z_sh: torch.Tensor,
        z_pa: torch.Tensor,
        z_pb: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict next `(z_sh_next, z_pa_next, z_pb_next, z_full_next)` conditioned on `action`."""
        if z_sh.shape[0] == 0:
            return (
                z_sh.new_zeros((0, self.shared_dim)),
                z_sh.new_zeros((0, self.priv_dim_a)),
                z_sh.new_zeros((0, self.priv_dim_b)),
                z_sh.new_zeros((0, self.full_dim)),
            )
        act = action.to(dtype=z_sh.dtype)
        next_sh = self.lin_shared(torch.cat([z_sh, act], dim=-1)) + 0.15 * self.res_shared(
            torch.cat([z_sh.detach(), act.detach()], dim=-1)
        )

        if self.priv_dim_a > 0 and self.lin_priv_a is not None and self.res_priv_a is not None:
            next_pa = self.lin_priv_a(torch.cat([z_pa, act], dim=-1)) + 0.15 * self.res_priv_a(
                torch.cat([z_pa.detach(), act.detach()], dim=-1)
            )
        else:
            next_pa = z_pa

        if self.priv_dim_b > 0 and self.lin_priv_b is not None and self.res_priv_b is not None:
            next_pb = self.lin_priv_b(torch.cat([z_pb, act], dim=-1)) + 0.15 * self.res_priv_b(
                torch.cat([z_pb.detach(), act.detach()], dim=-1)
            )
        else:
            next_pb = z_pb

        return next_sh, next_pa, next_pb, torch.cat([next_sh, next_pa, next_pb], dim=-1)

    def forward(
        self,
        raw_a_t: torch.Tensor,
        raw_b_t: torch.Tensor,
        raw_a_next: torch.Tensor,
        raw_b_next: torch.Tensor,
        action_t: torch.Tensor,
        *,
        gate_a_t: torch.Tensor | None = None,
        gate_b_t: torch.Tensor | None = None,
        gate_a_next: torch.Tensor | None = None,
        gate_b_next: torch.Tensor | None = None,
        calib_mask_a_t: torch.Tensor | None = None,
        calib_mask_b_t: torch.Tensor | None = None,
        calib_mask_a_next: torch.Tensor | None = None,
        calib_mask_b_next: torch.Tensor | None = None,
        obs_a_t: torch.Tensor | None = None,
        obs_b_t: torch.Tensor | None = None,
        obs_a_next: torch.Tensor | None = None,
        obs_b_next: torch.Tensor | None = None,
    ) -> LossyMultimodalOutput:
        """Compute full precision-gated Intersection-Complement Gramian loss over `(t -> t+1)`."""
        bsz = raw_a_t.shape[0]
        if bsz == 0:
            zero = raw_a_t.sum() * 0.0
            e_sh, e_pa, e_pb, e_f = self.fuse_single_step(raw_a_t, raw_b_t)
            return LossyMultimodalOutput(zero, e_sh, e_pa, e_pb, e_f, e_f, {"batch_size": 0.0})

        dtype = raw_a_t.dtype
        dev = raw_a_t.device
        ga_t = torch.ones((bsz,), device=dev, dtype=torch.float32) if gate_a_t is None else gate_a_t.reshape(bsz).to(torch.float32).clamp(0.0, 1.0)
        gb_t = torch.ones((bsz,), device=dev, dtype=torch.float32) if gate_b_t is None else gate_b_t.reshape(bsz).to(torch.float32).clamp(0.0, 1.0)
        ga_n = torch.ones((bsz,), device=dev, dtype=torch.float32) if gate_a_next is None else gate_a_next.reshape(bsz).to(torch.float32).clamp(0.0, 1.0)
        gb_n = torch.ones((bsz,), device=dev, dtype=torch.float32) if gate_b_next is None else gate_b_next.reshape(bsz).to(torch.float32).clamp(0.0, 1.0)

        cm_a_n = calib_mask_a_t if calib_mask_a_next is None else calib_mask_a_next
        cm_b_n = calib_mask_b_t if calib_mask_b_next is None else calib_mask_b_next

        z_sh_t, z_pa_t, z_pb_t, z_full_t = self.fuse_single_step(
            raw_a_t,
            raw_b_t,
            ga_t,
            gb_t,
            calib_mask_a=calib_mask_a_t,
            calib_mask_b=calib_mask_b_t,
            update_ema=True,
        )
        pred_sh_n, pred_pa_n, pred_pb_n, pred_full_n = self.predict_next(z_sh_t, z_pa_t, z_pb_t, action_t)
        z_sh_n, z_pa_n, z_pb_n, z_full_n = self.fuse_single_step(
            raw_a_next,
            raw_b_next,
            ga_n,
            gb_n,
            prior_shared=pred_sh_n.detach(),
            prior_priv_a=pred_pa_n.detach(),
            prior_priv_b=pred_pb_n.detach(),
            calib_mask_a=cm_a_n,
            calib_mask_b=cm_b_n,
            update_ema=False,
        )

        ga_c = ga_t.unsqueeze(-1)
        gb_c = gb_t.unsqueeze(-1)
        sh_a_t = torch.where(ga_c > 0.0, raw_a_t[:, : self.shared_dim].to(torch.float32), torch.zeros_like(z_sh_t, dtype=torch.float32))
        sh_b_t = torch.where(gb_c > 0.0, raw_b_t[:, : self.shared_dim].to(torch.float32), torch.zeros_like(z_sh_t, dtype=torch.float32))
        sh_a_n = torch.where(ga_n.unsqueeze(-1) > 0.0, raw_a_next[:, : self.shared_dim].to(torch.float32), torch.zeros_like(z_sh_n, dtype=torch.float32))
        sh_b_n = torch.where(gb_n.unsqueeze(-1) > 0.0, raw_b_next[:, : self.shared_dim].to(torch.float32), torch.zeros_like(z_sh_n, dtype=torch.float32))

        # 1. Shared intersection CCA agreement + simulated single-sensor dropout self-consistency
        both_t = ga_t * gb_t
        both_sum = both_t.sum().clamp(min=1.0)
        both_n = ga_n * gb_n
        both_n_sum = both_n.sum().clamp(min=1.0)
        sh_b_hat = self.cross_a_to_b(sh_a_t.detach().to(dtype)).to(torch.float32)
        sh_a_hat = self.cross_b_to_a(sh_b_t.detach().to(dtype)).to(torch.float32)
        err_cross_b = (sh_b_hat - sh_b_t.detach()).pow(2).mean(dim=-1)
        err_cross_a = (sh_a_hat - sh_a_t.detach()).pow(2).mean(dim=-1)
        if self.training and float(both_t.sum().item()) >= 4.0:
            with torch.no_grad():
                rms_ca = torch.sqrt((err_cross_a.detach() * both_t).sum() / both_sum + 1e-6).clamp(0.05, 1.0)
                rms_cb = torch.sqrt((err_cross_b.detach() * both_t).sum() / both_sum + 1e-6).clamp(0.05, 1.0)
                alpha_in = 0.25 if self._has_innov_ema else 1.0
                self._ema_innov_scale_a.lerp_(rms_ca.to(dtype=self._ema_innov_scale_a.dtype), alpha_in)
                self._ema_innov_scale_b.lerp_(rms_cb.to(dtype=self._ema_innov_scale_b.dtype), alpha_in)
                self._has_innov_ema = True
        z_sh_drop_a = self._fuse_shared_only(sh_a_t, sh_b_t, torch.zeros_like(ga_c), gb_c, dtype=dtype)
        z_sh_drop_b = self._fuse_shared_only(sh_a_t, sh_b_t, ga_c, torch.zeros_like(gb_c), dtype=dtype)
        align_err = (
            (sh_a_t - sh_b_t).pow(2).mean(dim=-1)
            + 0.60 * err_cross_b
            + 0.60 * err_cross_a
            + 0.75 * (z_sh_drop_a - z_sh_t.detach().to(torch.float32)).pow(2).mean(dim=-1)
            + 0.75 * (z_sh_drop_b - z_sh_t.detach().to(torch.float32)).pow(2).mean(dim=-1)
        )
        loss_align = (align_err * both_t).sum() / both_sum + 0.50 * (
            ((sh_a_n - sh_b_n).pow(2).mean(dim=-1) * both_n).sum() / both_n_sum
        )

        # 2. Cross-private orthogonality + BLAS RBF-HSIC check (sh_det detached so z_shared stays pure)
        loss_orth = torch.zeros((), device=dev, dtype=torch.float32)
        loss_hsic = torch.zeros((), device=dev, dtype=torch.float32)
        any_t = torch.maximum(ga_t, gb_t)
        sh_det = z_sh_t.detach().to(torch.float32)

        pa_c = torch.zeros((bsz, self.priv_dim_a), device=dev, dtype=torch.float32)
        pb_c = torch.zeros((bsz, self.priv_dim_b), device=dev, dtype=torch.float32)
        if self.priv_dim_a > 0:
            pa_f = z_pa_t.to(torch.float32)
            pa_mean = (pa_f * ga_c).sum(0, keepdim=True) / ga_t.sum().clamp(min=1.0)
            pa_c = torch.where(ga_c > 0.0, (pa_f - pa_mean) * ga_c, torch.zeros_like(pa_f))
            w_hsic_a = (
                ga_t
                if calib_mask_a_t is None
                else (ga_t * calib_mask_a_t.reshape(bsz).to(torch.float32).clamp(0.0, 1.0))
            )
            loss_hsic = loss_hsic + rbf_hsic_independence_penalty(sh_det, pa_f, weight=w_hsic_a).to(torch.float32)
        if self.priv_dim_b > 0:
            pb_f = z_pb_t.to(torch.float32)
            pb_mean = (pb_f * gb_c).sum(0, keepdim=True) / gb_t.sum().clamp(min=1.0)
            pb_c = torch.where(gb_c > 0.0, (pb_f - pb_mean) * gb_c, torch.zeros_like(pb_f))
            w_hsic_b = (
                gb_t
                if calib_mask_b_t is None
                else (gb_t * calib_mask_b_t.reshape(bsz).to(torch.float32).clamp(0.0, 1.0))
            )
            loss_hsic = loss_hsic + rbf_hsic_independence_penalty(sh_det, pb_f, weight=w_hsic_b).to(torch.float32)
        if self.priv_dim_a > 0 and self.priv_dim_b > 0:
            cov_ab = (pa_c * gb_c).T @ (pb_c * ga_c) / both_sum
            loss_orth = loss_orth + cov_ab.pow(2).mean()

        # 3. Pose-excluded bidirectional Koopman-straightened + detached-residual dynamics
        any_n = torch.maximum(ga_n, gb_n)
        w_sh_dyn = any_t * any_n
        act_dt = action_t.to(dtype)
        lin_sh_n = self.lin_shared(torch.cat([z_sh_t, act_dt], dim=-1)).to(torch.float32)
        lin_sh_rev = self.lin_shared_rev(torch.cat([z_sh_n, act_dt], dim=-1)).to(torch.float32)
        err_sh = (
            0.25 * (pred_sh_n.to(torch.float32) - z_sh_n.to(torch.float32)).pow(2).mean(dim=-1)
            + 0.50 * (lin_sh_n - z_sh_n.to(torch.float32)).pow(2).mean(dim=-1)
            + 0.25 * (lin_sh_rev - z_sh_t.to(torch.float32)).pow(2).mean(dim=-1)
        )
        loss_dyn_sh = (err_sh * w_sh_dyn).sum() / w_sh_dyn.sum().clamp(min=1.0)

        # Shared linear inverse-dynamics controllability prevents dropping shared action axes
        pred_act_sh = self.lin_idm_shared(torch.cat([z_sh_t, z_sh_n], dim=-1)).to(torch.float32)
        loss_idm_sh = (
            (pred_act_sh - action_t.to(torch.float32)).pow(2).mean(dim=-1) * w_sh_dyn
        ).sum() / w_sh_dyn.sum().clamp(min=1.0)

        loss_dyn_priv = torch.zeros((), device=dev, dtype=torch.float32)
        if self.priv_dim_a > 0 and self.lin_priv_a is not None and self.lin_priv_a_rev is not None:
            wa_dyn = ga_t * ga_n
            lin_pa_n = self.lin_priv_a(torch.cat([z_pa_t, act_dt], dim=-1)).to(torch.float32)
            lin_pa_rev = self.lin_priv_a_rev(torch.cat([z_pa_n, act_dt], dim=-1)).to(torch.float32)
            err_pa = (
                0.20 * (pred_pa_n.to(torch.float32) - z_pa_n.to(torch.float32)).pow(2).mean(dim=-1)
                + 0.50 * (lin_pa_n - z_pa_n.to(torch.float32)).pow(2).mean(dim=-1)
                + 0.30 * (lin_pa_rev - z_pa_t.to(torch.float32)).pow(2).mean(dim=-1)
            )
            loss_dyn_priv = loss_dyn_priv + (err_pa * wa_dyn).sum() / wa_dyn.sum().clamp(min=1.0)
        if self.priv_dim_b > 0 and self.lin_priv_b is not None and self.lin_priv_b_rev is not None:
            wb_dyn = gb_t * gb_n
            lin_pb_n = self.lin_priv_b(torch.cat([z_pb_t, act_dt], dim=-1)).to(torch.float32)
            lin_pb_rev = self.lin_priv_b_rev(torch.cat([z_pb_n, act_dt], dim=-1)).to(torch.float32)
            err_pb = (
                0.20 * (pred_pb_n.to(torch.float32) - z_pb_n.to(torch.float32)).pow(2).mean(dim=-1)
                + 0.50 * (lin_pb_n - z_pb_n.to(torch.float32)).pow(2).mean(dim=-1)
                + 0.30 * (lin_pb_rev - z_pb_t.to(torch.float32)).pow(2).mean(dim=-1)
            )
            loss_dyn_priv = loss_dyn_priv + (err_pb * wb_dyn).sum() / wb_dyn.sum().clamp(min=1.0)

        # 4. Symmetric t & t+1 zero-mean marginal CCA & private covariance whitening (`0` dead-frame weight)
        loss_gram = 0.5 * (
            _weighted_cov_whitening_loss(sh_a_t, ga_t)
            + _weighted_cov_whitening_loss(sh_b_t, gb_t)
            + 0.6 * _weighted_cov_whitening_loss(sh_a_n, ga_n)
            + 0.6 * _weighted_cov_whitening_loss(sh_b_n, gb_n)
        )
        if self.priv_dim_a > 0:
            loss_gram = (
                loss_gram
                + 0.8 * _weighted_cov_whitening_loss(z_pa_t.to(torch.float32), ga_t)
                + 0.6 * _weighted_cov_whitening_loss(z_pa_n.to(torch.float32), ga_n)
            )
        if self.priv_dim_b > 0:
            loss_gram = (
                loss_gram
                + 0.8 * _weighted_cov_whitening_loss(z_pb_t.to(torch.float32), gb_t)
                + 0.6 * _weighted_cov_whitening_loss(z_pb_n.to(torch.float32), gb_n)
            )

        # 5. Optional precision-gated split-subspace feature sufficiency (`0` weight on blacked-out rows).
        # Allowing sufficiency gradients into `z_sh_t` (while `_residualize_private` and HSIC keep `z_sh_t.detach()`)
        # ensures `z_sh_t` captures full shared pose coordinates rather than collapsing onto static background modes.
        loss_suff = torch.zeros((), device=dev, dtype=torch.float32)
        if self.suff_curr_a is not None and obs_a_t is not None:
            oa_t = torch.where(ga_c > 0.0, obs_a_t.to(torch.float32), torch.zeros_like(obs_a_t, dtype=torch.float32))
            pred_oa_t = self.suff_curr_a(torch.cat([z_sh_t, z_pa_t], dim=-1)).to(torch.float32)
            loss_suff = loss_suff + ((pred_oa_t - oa_t).pow(2).mean(dim=-1) * ga_t).sum() / ga_t.sum().clamp(min=1.0)
            if self.suff_next_a is not None and obs_a_next is not None:
                wa_s = ga_t * ga_n
                oa_n = torch.where(ga_n.unsqueeze(-1) > 0.0, obs_a_next.to(torch.float32), torch.zeros_like(obs_a_next, dtype=torch.float32))
                pred_oa_n = self.suff_next_a(torch.cat([z_sh_t, z_pa_t, act_dt], dim=-1)).to(torch.float32)
                loss_suff = loss_suff + 0.5 * ((pred_oa_n - oa_n).pow(2).mean(dim=-1) * wa_s).sum() / wa_s.sum().clamp(min=1.0)

        if self.suff_curr_b is not None and obs_b_t is not None:
            ob_t = torch.where(gb_c > 0.0, obs_b_t.to(torch.float32), torch.zeros_like(obs_b_t, dtype=torch.float32))
            pred_ob_t = self.suff_curr_b(torch.cat([z_sh_t, z_pb_t], dim=-1)).to(torch.float32)
            loss_suff = loss_suff + ((pred_ob_t - ob_t).pow(2).mean(dim=-1) * gb_t).sum() / gb_t.sum().clamp(min=1.0)
            if self.suff_next_b is not None and obs_b_next is not None:
                wb_s = gb_t * gb_n
                ob_n = torch.where(gb_n.unsqueeze(-1) > 0.0, obs_b_next.to(torch.float32), torch.zeros_like(obs_b_next, dtype=torch.float32))
                pred_ob_n = self.suff_next_b(torch.cat([z_sh_t, z_pb_t, act_dt], dim=-1)).to(torch.float32)
                loss_suff = loss_suff + 0.5 * ((pred_ob_n - ob_n).pow(2).mean(dim=-1) * wb_s).sum() / wb_s.sum().clamp(min=1.0)

        total = (
            self.align_weight * loss_align
            + self.orth_weight * loss_orth
            + self.hsic_weight * loss_hsic
            + self.dyn_shared_weight * loss_dyn_sh
            + self.idm_shared_weight * loss_idm_sh
            + self.dyn_priv_weight * loss_dyn_priv
            + self.gram_floor_weight * loss_gram
            + self.suff_weight * loss_suff
        ).to(dtype)

        metrics = {
            "loss_total": float(total.detach()),
            "loss_align": float(loss_align.detach()),
            "loss_orth": float(loss_orth.detach()),
            "loss_hsic": float(loss_hsic.detach()),
            "loss_dyn_shared": float(loss_dyn_sh.detach()),
            "loss_idm_shared": float(loss_idm_sh.detach()),
            "loss_dyn_priv": float(loss_dyn_priv.detach()),
            "loss_gram_floor": float(loss_gram.detach()),
            "loss_suff": float(loss_suff.detach()),
            "active_pair_frac": float(both_t.mean().detach()),
        }
        return LossyMultimodalOutput(
            loss=total,
            z_shared_fused=z_sh_t,
            z_priv_a=z_pa_t,
            z_priv_b=z_pb_t,
            z_full_fused=z_full_t,
            z_next_full_pred=pred_full_n,
            metrics=metrics,
        )


class LossyMultimodalBeliefFusion:
    """Stateful recurrent inference tracker for closed-loop control under asymmetric dropout,
    alive-frame self-occlusion (`clip_c`), and post-grasp unknown payload shifts (`tare_payload_b`).
    """

    def __init__(
        self,
        module: LossyMultimodalGramLoss,
        private_coast_blend: float = 0.35,
        *,
        clip_c: float | None = None,
        tare_steps: int = 10,
        tare_ridge_lambda: float = 0.08,
    ) -> None:
        if clip_c is not None and float(clip_c) <= 0.0:
            raise ValueError("clip_c must be > 0 when provided.")
        if int(tare_steps) <= 0:
            raise ValueError("tare_steps must be > 0.")
        if float(tare_ridge_lambda) <= 0.0:
            raise ValueError("tare_ridge_lambda must be > 0.")

        self.module = module
        self.private_coast_blend = float(private_coast_blend)
        self.clip_c: float | None = float(clip_c) if clip_c is not None else None
        self.tare_steps: int = int(tare_steps)
        self.tare_ridge_lambda: float = float(tare_ridge_lambda)

        self._prior_sh: torch.Tensor | None = None
        self._prior_pa: torch.Tensor | None = None
        self._prior_pb: torch.Tensor | None = None

        # EXP-01B: Persisted zero-gradient post-lift payload gravity tare on top of calib_mask_b
        self._payload_tare_w_b: torch.Tensor | None = None
        self._tare_buf_sh: list[torch.Tensor] = []
        self._tare_buf_res_pb: list[torch.Tensor] = []
        self._tare_buf_gb: list[torch.Tensor] = []

        # EXP-01A: Diagnostic inspection buffers for last-step cross-modal Huber clipping
        self.last_huber_weight_a: torch.Tensor | None = None
        self.last_huber_weight_b: torch.Tensor | None = None
        self.last_innovation_rms_a: torch.Tensor | None = None

    @property
    def has_payload_tare_b(self) -> bool:
        return self._payload_tare_w_b is not None

    @property
    def accumulated_tare_steps_b(self) -> int:
        return sum(int(t.shape[0]) for t in self._tare_buf_sh)

    def clear_payload_tare(self) -> None:
        """Clear persisted post-grasp payload gravity tare (call when gripper releases object)."""
        self._payload_tare_w_b = None
        self._tare_buf_sh.clear()
        self._tare_buf_res_pb.clear()
        self._tare_buf_gb.clear()

    def reset(self, *, clear_tare: bool = False) -> None:
        """Reset transient episode trajectory priors while persisting payload tare across episodes unless `clear_tare=True`."""
        self._prior_sh = None
        self._prior_pa = None
        self._prior_pb = None
        self._tare_buf_sh.clear()
        self._tare_buf_res_pb.clear()
        self._tare_buf_gb.clear()
        self.last_huber_weight_a = None
        self.last_huber_weight_b = None
        self.last_innovation_rms_a = None
        if clear_tare:
            self._payload_tare_w_b = None

    def _apply_cross_modal_huber_clip(
        self,
        raw_a: torch.Tensor,
        raw_b: torch.Tensor,
        ga: torch.Tensor,
        gb: torch.Tensor,
        p_sh: torch.Tensor | None,
        c: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rotation-invariant radial Huber innovation clipping (`clip_c`) for alive-frame self-occlusion (`gate_a == 1`)."""
        d_sh = self.module.shared_dim
        dtype = raw_a.dtype
        safe_a = torch.where(ga > 0.0, raw_a.to(dtype=torch.float32), torch.zeros_like(raw_a, dtype=torch.float32))
        safe_b = torch.where(gb > 0.0, raw_b.to(dtype=torch.float32), torch.zeros_like(raw_b, dtype=torch.float32))
        sh_a = safe_a[:, :d_sh]
        sh_b = safe_b[:, :d_sh]

        sig_a = float(self.module._ema_innov_scale_a.item())
        sig_b = float(self.module._ema_innov_scale_b.item())
        c_a = max(1e-4, c * sig_a)
        c_b = max(1e-4, c * sig_b)

        both_alive = (ga > 0.0) & (gb > 0.0)
        sh_a_from_b = self.module.cross_b_to_a(sh_b.to(dtype)).to(torch.float32)
        sh_b_from_a = self.module.cross_a_to_b(sh_a.to(dtype)).to(torch.float32)

        if p_sh is not None:
            p_sh_f = p_sh.to(dtype=torch.float32)
            rms_a_p = (sh_a - p_sh_f).pow(2).mean(dim=-1, keepdim=True).sqrt()
            rms_b_p = (sh_b - p_sh_f).pow(2).mean(dim=-1, keepdim=True).sqrt()
            # When both sensors are alive and disagree, causal continuity arbitrates which sensor is the clean anchor
            a_is_outlier = both_alive & (rms_a_p >= rms_b_p)
            b_is_outlier = both_alive & (rms_b_p > rms_a_p)

            nu_a_cross = sh_a - sh_a_from_b
            rms_a_cross = nu_a_cross.pow(2).mean(dim=-1, keepdim=True).sqrt()
            w_ha_cross = (c_a / (rms_a_cross + 1e-12)).clamp(max=1.0)

            nu_b_cross = sh_b - sh_b_from_a
            rms_b_cross = nu_b_cross.pow(2).mean(dim=-1, keepdim=True).sqrt()
            w_hb_cross = (c_b / (rms_b_cross + 1e-12)).clamp(max=1.0)

            # Single-sensor alive fallback (peer dropped out): clip gross jumps relative to causal prior
            c_pa_only = max(2.5 * c_a, 0.35)
            c_pb_only = max(2.5 * c_b, 0.35)
            only_a = (ga > 0.0) & (gb <= 0.0)
            only_b = (gb > 0.0) & (ga <= 0.0)
            w_ha_only = (c_pa_only / (rms_a_p + 1e-12)).clamp(max=1.0)
            w_hb_only = (c_pb_only / (rms_b_p + 1e-12)).clamp(max=1.0)

            sh_a_clip = torch.where(
                a_is_outlier,
                sh_a_from_b + nu_a_cross * w_ha_cross,
                torch.where(only_a, p_sh_f + (sh_a - p_sh_f) * w_ha_only, sh_a),
            )
            sh_b_clip = torch.where(
                b_is_outlier,
                sh_b_from_a + nu_b_cross * w_hb_cross,
                torch.where(only_b, p_sh_f + (sh_b - p_sh_f) * w_hb_only, sh_b),
            )

            w_huber_a = torch.where(a_is_outlier, w_ha_cross, torch.where(only_a, w_ha_only, torch.ones_like(ga)))
            w_huber_b = torch.where(b_is_outlier, w_hb_cross, torch.where(only_b, w_hb_only, torch.ones_like(gb)))
            ga_huber = ga * (w_huber_a * w_huber_a)
            gb_huber = gb * (w_huber_b * w_huber_b)
            rms_a = torch.where(both_alive, rms_a_cross, torch.where(only_a, rms_a_p, torch.zeros_like(ga)))
        else:
            # Stateless / initial-frame cross-modal anchor: alive Stream B anchors Stream A against visual self-occlusion
            nu_a = torch.where(both_alive, sh_a - sh_a_from_b, torch.zeros_like(sh_a))
            rms_a = nu_a.pow(2).mean(dim=-1, keepdim=True).sqrt()
            w_huber_a = torch.where(both_alive, (c_a / (rms_a + 1e-12)).clamp(max=1.0), torch.ones_like(ga))
            sh_a_clip = torch.where(both_alive, sh_a_from_b + nu_a * w_huber_a, sh_a)
            w_huber_b = torch.ones_like(gb)
            sh_b_clip = sh_b
            ga_huber = torch.where(both_alive, ga * (w_huber_a * w_huber_a), ga)
            gb_huber = gb

        self.last_huber_weight_a = w_huber_a.squeeze(-1).detach()
        self.last_huber_weight_b = w_huber_b.squeeze(-1).detach()
        self.last_innovation_rms_a = rms_a.squeeze(-1).detach()

        raw_a_out = torch.cat([sh_a_clip, safe_a[:, d_sh:]], dim=-1).to(dtype=dtype)
        raw_b_out = torch.cat([sh_b_clip, safe_b[:, d_sh:]], dim=-1).to(dtype=dtype)
        return raw_a_out, raw_b_out, ga_huber.squeeze(-1), gb_huber.squeeze(-1)

    @torch.no_grad()
    def tare_payload_b(
        self,
        raw_a_free_air: torch.Tensor,
        raw_b_free_air: torch.Tensor,
        gate_a: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        *,
        lam: float | None = None,
    ) -> torch.Tensor:
        """Fit a zero-gradient post-lift free-air payload gravity tare on top of `calib_mask_b`.

        Solves `Delta W_B` in closed form on post-lift free-air frames (default 10 steps) without mutating
        encoder or `LossyMultimodalGramLoss` parameters, persisting across episodes until `clear_payload_tare()`.
        """
        bsz = raw_a_free_air.shape[0]
        dev = raw_a_free_air.device
        basis_dim = _shared_basis_dim(self.module.shared_dim)
        if bsz == 0 or self.module.priv_dim_b == 0:
            self._payload_tare_w_b = torch.zeros(
                (basis_dim, max(1, self.module.priv_dim_b)),
                device=dev,
                dtype=torch.float32,
            )
            return self._payload_tare_w_b

        ga = (
            torch.ones((bsz, 1), device=dev, dtype=torch.float32)
            if gate_a is None
            else gate_a.reshape(bsz, 1).to(torch.float32).clamp(0.0, 1.0)
        )
        gb = (
            torch.ones((bsz, 1), device=dev, dtype=torch.float32)
            if gate_b is None
            else gate_b.reshape(bsz, 1).to(torch.float32).clamp(0.0, 1.0)
        )

        if self.clip_c is not None:
            ra_use, rb_use, ga_use, gb_use = self._apply_cross_modal_huber_clip(
                raw_a_free_air, raw_b_free_air, ga, gb, None, self.clip_c
            )
        else:
            ra_use, rb_use, ga_use, gb_use = raw_a_free_air, raw_b_free_air, ga.squeeze(-1), gb.squeeze(-1)

        z_sh_0, _, z_pb_untared, _ = self.module.fuse_single_step(
            ra_use,
            rb_use,
            gate_a=ga_use,
            gate_b=gb_use,
            payload_tare_w_b=None,
            update_ema=False,
        )
        phi = self.module.compute_shared_basis(z_sh_0.detach())
        lam_use = self.tare_ridge_lambda if lam is None else float(lam)
        if lam_use <= 0.0:
            raise ValueError("lam must be > 0.")

        self._tare_buf_sh = [z_sh_0.detach().to(torch.float32)]
        self._tare_buf_res_pb = [z_pb_untared.detach().to(torch.float32)]
        self._tare_buf_gb = [gb_use.reshape(-1, 1).detach().to(torch.float32)]
        self._payload_tare_w_b = _degree_weighted_tare_ridge_solve(
            phi,
            z_pb_untared.to(torch.float32),
            gb_use,
            shared_dim=self.module.shared_dim,
            lam=lam_use,
            base_w=self.module._ema_leak_w_b if self.module._has_ema else None,
        )
        return self._payload_tare_w_b

    @torch.no_grad()
    def step(
        self,
        raw_a: torch.Tensor,
        raw_b: torch.Tensor,
        gate_a: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        last_action: torch.Tensor | None = None,
        *,
        clip_c: float | None = None,
        tare_free_air_b: bool = False,
    ) -> torch.Tensor:
        """Fuse current sensor readings with contractive 1-step causal priors, optional cross-modal Huber
        innovation clipping (`clip_c`), and optional streaming 10-step post-lift payload gravity taring.
        """
        bsz = raw_a.shape[0]
        if bsz == 0:
            return raw_a.new_zeros((0, self.module.full_dim))

        c_eff = self.clip_c if clip_c is None else float(clip_c)
        if c_eff is not None and c_eff <= 0.0:
            raise ValueError("clip_c must be > 0 when provided.")

        if (
            last_action is not None
            and self._prior_sh is not None
            and self._prior_pa is not None
            and self._prior_pb is not None
            and self._prior_sh.shape[0] == bsz
        ):
            raw_p_sh, raw_p_pa, raw_p_pb, _ = self.module.predict_next(
                self._prior_sh, self._prior_pa, self._prior_pb, last_action
            )
            alpha = self.private_coast_blend
            p_sh = (0.25 * self._prior_sh + 0.75 * raw_p_sh).clamp(-4.5, 4.5)
            p_pa = ((1.0 - alpha) * self._prior_pa + alpha * raw_p_pa).clamp(-4.5, 4.5)
            p_pb = ((1.0 - alpha) * self._prior_pb + alpha * raw_p_pb).clamp(-4.5, 4.5)
        else:
            p_sh, p_pa, p_pb = None, None, None

        dev = raw_a.device
        ga = (
            torch.ones((bsz, 1), device=dev, dtype=torch.float32)
            if gate_a is None
            else gate_a.reshape(bsz, 1).to(torch.float32).clamp(0.0, 1.0)
        )
        gb = (
            torch.ones((bsz, 1), device=dev, dtype=torch.float32)
            if gate_b is None
            else gate_b.reshape(bsz, 1).to(torch.float32).clamp(0.0, 1.0)
        )

        if c_eff is not None:
            ra_use, rb_use, ga_use, gb_use = self._apply_cross_modal_huber_clip(
                raw_a, raw_b, ga, gb, p_sh, c_eff
            )
        else:
            ra_use, rb_use = raw_a, raw_b
            ga_use, gb_use = ga.squeeze(-1), gb.squeeze(-1)
            self.last_huber_weight_a = torch.ones((bsz,), device=dev, dtype=torch.float32)
            self.last_huber_weight_b = torch.ones((bsz,), device=dev, dtype=torch.float32)
            self.last_innovation_rms_a = torch.zeros((bsz,), device=dev, dtype=torch.float32)

        if tare_free_air_b and self.module.priv_dim_b > 0 and self.accumulated_tare_steps_b < self.tare_steps:
            z_sh_0, _, z_pb_0, _ = self.module.fuse_single_step(
                ra_use,
                rb_use,
                gate_a=ga_use,
                gate_b=gb_use,
                prior_shared=p_sh,
                prior_priv_a=p_pa,
                prior_priv_b=None,
                payload_tare_w_b=None,
                update_ema=False,
            )
            rem = self.tare_steps - self.accumulated_tare_steps_b
            self._tare_buf_sh.append(z_sh_0[:rem].detach().to(torch.float32))
            self._tare_buf_res_pb.append(z_pb_0[:rem].detach().to(torch.float32))
            self._tare_buf_gb.append(gb_use[:rem].reshape(-1, 1).detach().to(torch.float32))

            sh_cat = torch.cat(self._tare_buf_sh, dim=0)
            pb_cat = torch.cat(self._tare_buf_res_pb, dim=0)
            gb_cat = torch.cat(self._tare_buf_gb, dim=0)
            if float(gb_cat.sum().item()) >= 1.0:
                phi_cat = self.module.compute_shared_basis(sh_cat)
                self._payload_tare_w_b = _degree_weighted_tare_ridge_solve(
                    phi_cat,
                    pb_cat,
                    gb_cat,
                    shared_dim=self.module.shared_dim,
                    lam=self.tare_ridge_lambda,
                    base_w=self.module._ema_leak_w_b if self.module._has_ema else None,
                )

        z_sh, z_pa, z_pb, z_full = self.module.fuse_single_step(
            ra_use,
            rb_use,
            ga_use,
            gb_use,
            prior_shared=p_sh,
            prior_priv_a=p_pa,
            prior_priv_b=p_pb,
            payload_tare_w_b=self._payload_tare_w_b,
            update_ema=False,
        )
        self._prior_sh = z_sh
        self._prior_pa = z_pa
        self._prior_pb = z_pb
        return z_full

    @torch.no_grad()
    def predict_next(
        self,
        action: torch.Tensor,
        *,
        coast_blend: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll the current fused multimodal belief 1 step forward under candidate `action` (`20 Hz` JEPA world model)
        to drive predictive pre-contact velocity cushioning and `(50, 6)` sub-step contact-spike anticipation."""
        if self._prior_sh is None or self._prior_pa is None or self._prior_pb is None:
            raise RuntimeError("Call step() at least once before predict_next() so belief state is initialized.")
        if action.shape[0] != self._prior_sh.shape[0]:
            raise ValueError(f"action batch {action.shape[0]} must match belief batch {self._prior_sh.shape[0]}.")
        raw_p_sh, raw_p_pa, raw_p_pb, _ = self.module.predict_next(
            self._prior_sh, self._prior_pa, self._prior_pb, action
        )
        if not coast_blend:
            p_sh_raw = raw_p_sh.clamp(-4.5, 4.5)
            p_pa_raw = raw_p_pa.clamp(-4.5, 4.5)
            p_pb_raw = raw_p_pb.clamp(-4.5, 4.5)
            return p_sh_raw, p_pa_raw, p_pb_raw, torch.cat([p_sh_raw, p_pa_raw, p_pb_raw], dim=-1)
        alpha = self.private_coast_blend
        p_sh = (0.25 * self._prior_sh + 0.75 * raw_p_sh).clamp(-4.5, 4.5)
        p_pa = ((1.0 - alpha) * self._prior_pa + alpha * raw_p_pa).clamp(-4.5, 4.5)
        p_pb = ((1.0 - alpha) * self._prior_pb + alpha * raw_p_pb).clamp(-4.5, 4.5)
        return p_sh, p_pa, p_pb, torch.cat([p_sh, p_pa, p_pb], dim=-1)

    @torch.no_grad()
    def rollout_horizon(
        self,
        action_seq: torch.Tensor,
        *,
        coast_blend: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll the current fused posterior belief forward over `H` steps across `K` parallel candidate
        action sequences `action_seq` (`[K, H, A]`) without mutating tracker state (`v0.5.0` latent MPC)."""
        if self._prior_sh is None or self._prior_pa is None or self._prior_pb is None:
            raise RuntimeError("Call step() at least once before rollout_horizon() so belief state is initialized.")
        if action_seq.ndim != 3:
            raise ValueError(f"action_seq must have shape [K, H, A], got {tuple(action_seq.shape)}.")

        k_cand, horizon, act_dim = action_seq.shape
        if act_dim != self.module.action_dim:
            raise ValueError(f"action_seq last dim {act_dim} must match module.action_dim {self.module.action_dim}.")
        if k_cand == 0 or horizon == 0:
            z_e = self._prior_sh
            return (
                z_e.new_zeros((k_cand, horizon, self.module.shared_dim)),
                z_e.new_zeros((k_cand, horizon, self.module.priv_dim_a)),
                z_e.new_zeros((k_cand, horizon, self.module.priv_dim_b)),
                z_e.new_zeros((k_cand, horizon, self.module.full_dim)),
            )

        b_prior = self._prior_sh.shape[0]
        if b_prior == 1:
            cur_sh = self._prior_sh.expand(k_cand, -1)
            cur_pa = self._prior_pa.expand(k_cand, -1)
            cur_pb = self._prior_pb.expand(k_cand, -1)
        elif b_prior == k_cand:
            cur_sh, cur_pa, cur_pb = self._prior_sh, self._prior_pa, self._prior_pb
        else:
            raise ValueError(f"Belief batch {b_prior} must be 1 or match candidate batch {k_cand}.")

        alpha = self.private_coast_blend
        sh_steps, pa_steps, pb_steps, full_steps = [], [], [], []
        acts = action_seq.to(device=cur_sh.device, dtype=cur_sh.dtype)
        for h_idx in range(horizon):
            raw_sh, raw_pa, raw_pb, _ = self.module.predict_next(cur_sh, cur_pa, cur_pb, acts[:, h_idx, :])
            if coast_blend:
                cur_sh = (0.25 * cur_sh + 0.75 * raw_sh).clamp(-4.5, 4.5)
                cur_pa = ((1.0 - alpha) * cur_pa + alpha * raw_pa).clamp(-4.5, 4.5)
                cur_pb = ((1.0 - alpha) * cur_pb + alpha * raw_pb).clamp(-4.5, 4.5)
            else:
                cur_sh = raw_sh.clamp(-4.5, 4.5)
                cur_pa = raw_pa.clamp(-4.5, 4.5)
                cur_pb = raw_pb.clamp(-4.5, 4.5)
            sh_steps.append(cur_sh)
            pa_steps.append(cur_pa)
            pb_steps.append(cur_pb)
            full_steps.append(torch.cat([cur_sh, cur_pa, cur_pb], dim=-1))

        return (
            torch.stack(sh_steps, dim=1),
            torch.stack(pa_steps, dim=1),
            torch.stack(pb_steps, dim=1),
            torch.stack(full_steps, dim=1),
        )


def _off_diag_flat(mat: torch.Tensor) -> torch.Tensor:
    d = mat.size(0)
    return mat.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()


def _ddp_all_gather(tensor: torch.Tensor) -> list[torch.Tensor]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        if world_size > 1:
            return list(torch.distributed.nn.functional.all_gather(tensor))
    return [tensor]


def _ddp_get_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


class LossyMultimodalJEPALoss(nn.Module):
    """Compact label-free intersection-complement multimodal JEPA objective (`v0.6.0`).

    Symmetric cross-modal alignment objectives erase modality-unique physical factors observed by only
    one sensor (Liang et al., NeurIPS 2023; Dufumier et al., ICLR 2025), while partial and lossy modalities
    violate the noiseless observability assumptions of separately trained unimodal JEPAs (Balestriero &
    LeCun, 2026, arXiv:2610.39302). Unlike stateless per-batch closed-form ridge subtraction, which
    overfits independent private variance when `shared_dim` is large and couples evaluation samples across
    a batch, `LossyMultimodalJEPALoss` maintains dataset-wide EMA Gramian sufficient statistics:

      1. Preserves >95% of independent private variance even at `shared_dim >= 64, batch_size = 128`.
      2. Evaluates private latents strictly pointwise (`batch_size = 1` supported, zero batch-neighbor coupling).
      3. Uses unlabeled linear EMA cross-subspace residualization by default (`calib_mask = None`) so localized
         boundary-coupled signals are never erased, activating bounded Fourier + bilinear EMA calibration only
         when training-time `calib_mask_a/b` is supplied (and forbidding `calib_mask` at `eval()`).
      4. Applies symmetric manifold-center Huber outlier clipping (`huber_clip`) equally to modalities A and B.
      5. Masks only explicitly gated-off rows (`gate == 0`) so diverging `NaN` encoders with `gate == 1` fail loud.
      6. Synchronizes loss, latents, gradients, and all EMA buffers in a single DDP `all_gather` collective
         with zero CUDA-to-CPU `.item()` host synchronizations.
    """

    def __init__(
        self,
        shared_dim: int,
        priv_dim_a: int | None = None,
        priv_dim_b: int | None = None,
        *,
        ema_decay: float = 0.08,
        ridge_lambda: float = 0.10,
        align_coeff: float = 10.0,
        orth_coeff: float = 4.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        huber_clip: float | None = None,
        epsilon: float = 1e-4,
        gather_distributed: bool = True,
    ) -> None:
        super().__init__()
        import math as _math

        if shared_dim < 1:
            raise ValueError("shared_dim must be at least 1.")
        if not _math.isfinite(ema_decay) or not (0.0 < ema_decay <= 1.0):
            raise ValueError("ema_decay must be finite and in (0, 1].")
        if not _math.isfinite(ridge_lambda) or ridge_lambda <= 0.0:
            raise ValueError("ridge_lambda must be finite and positive.")
        if not _math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and positive.")
        if any(not _math.isfinite(c) or c < 0.0 for c in (align_coeff, orth_coeff, std_coeff, cov_coeff)):
            raise ValueError("loss coefficients must be finite and nonnegative.")
        if huber_clip is not None and (not _math.isfinite(huber_clip) or huber_clip <= 0.0):
            raise ValueError("huber_clip must be finite and positive when set.")

        self.shared_dim = int(shared_dim)
        m = min(self.shared_dim, 6)
        ii, jj = torch.triu_indices(m, m, offset=1)
        self.register_buffer("_pair_i", ii, persistent=False)
        self.register_buffer("_pair_j", jj, persistent=False)
        self.lin_basis_dim = 1 + self.shared_dim
        self.full_basis_dim = 1 + 3 * self.shared_dim + ii.numel()

        lin_mask = torch.zeros((self.full_basis_dim, 1), dtype=torch.float32)
        lin_mask[: self.lin_basis_dim] = 1.0
        full_mask = torch.ones((self.full_basis_dim, 1), dtype=torch.float32)
        self.register_buffer("_lin_col_mask", lin_mask, persistent=False)
        self.register_buffer("_full_col_mask", full_mask, persistent=False)

        self.ema_decay = float(ema_decay)
        self.ridge_lambda = float(ridge_lambda)
        self.align_coeff = float(align_coeff)
        self.orth_coeff = float(orth_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.huber_clip = None if huber_clip is None else float(huber_clip)
        self.epsilon = float(epsilon)
        self.gather_distributed = bool(gather_distributed)

        self.register_buffer("_sh_center", torch.zeros((1, self.shared_dim), dtype=torch.float32))
        self.register_buffer("_sh_radius", torch.ones((), dtype=torch.float32))
        self.register_buffer("_nl_active_a", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_nl_active_b", torch.zeros((), dtype=torch.float32))

        pa0 = 0 if priv_dim_a is None else int(priv_dim_a)
        pb0 = pa0 if priv_dim_b is None else int(priv_dim_b)
        k = self.full_basis_dim
        self.register_buffer("_gram_a", torch.eye(k, dtype=torch.float32))
        self.register_buffer("_gram_b", torch.eye(k, dtype=torch.float32))
        self.register_buffer("_rhs_a", torch.zeros((k, pa0), dtype=torch.float32))
        self.register_buffer("_rhs_b", torch.zeros((k, pb0), dtype=torch.float32))
        self.register_buffer("_w_nuis_a", torch.zeros((k, pa0), dtype=torch.float32))
        self.register_buffer("_w_nuis_b", torch.zeros((k, pb0), dtype=torch.float32))

    def _ensure_buffers(self, pa: int, pb: int, dev: torch.device) -> None:
        k = self.full_basis_dim
        if self._w_nuis_a.size(1) != pa or self._w_nuis_a.device != dev:
            self._gram_a = torch.eye(k, device=dev, dtype=torch.float32)
            self._rhs_a = torch.zeros((k, pa), device=dev, dtype=torch.float32)
            self._w_nuis_a = torch.zeros((k, pa), device=dev, dtype=torch.float32)
        if self._w_nuis_b.size(1) != pb or self._w_nuis_b.device != dev:
            self._gram_b = torch.eye(k, device=dev, dtype=torch.float32)
            self._rhs_b = torch.zeros((k, pb), device=dev, dtype=torch.float32)
            self._w_nuis_b = torch.zeros((k, pb), device=dev, dtype=torch.float32)
        if self._sh_center.device != dev:
            self._sh_center = self._sh_center.to(dev)
            self._sh_radius = self._sh_radius.to(dev)
            self._nl_active_a = self._nl_active_a.to(dev)
            self._nl_active_b = self._nl_active_b.to(dev)
            self._lin_col_mask = self._lin_col_mask.to(dev)
            self._full_col_mask = self._full_col_mask.to(dev)
            self._pair_i = self._pair_i.to(dev)
            self._pair_j = self._pair_j.to(dev)

    def _basis(self, z_shared: torch.Tensor) -> torch.Tensor:
        import math as _math

        zb = 2.5 * torch.tanh(z_shared / 2.5)
        hp = 0.5 * _math.pi
        ones = torch.ones((zb.size(0), 1), device=zb.device, dtype=zb.dtype)
        pairs = zb[:, self._pair_i] * zb[:, self._pair_j]
        return torch.cat((ones, zb, torch.cos(hp * zb), torch.sin(hp * zb), pairs), dim=-1)

    def fuse_step(
        self,
        sh_a: torch.Tensor,
        sh_b: torch.Tensor,
        gate_a: torch.Tensor,
        gate_b: torch.Tensor,
    ) -> torch.Tensor:
        """Symmetrically fuse shared coordinates with optional manifold-center radial Huber clipping."""
        ga = gate_a.reshape(-1, 1).float().clamp(0.0, 1.0)
        gb = gate_b.reshape(-1, 1).float().clamp(0.0, 1.0)
        sa, sb = sh_a.float(), sh_b.float()
        if self.huber_clip is not None:
            both = (ga > 0.0) & (gb > 0.0)
            inv_s = 1.0 / (self.shared_dim ** 0.5)
            ra = torch.linalg.vector_norm(sa - self._sh_center, dim=-1, keepdim=True) * inv_s
            rb = torch.linalg.vector_norm(sb - self._sh_center, dim=-1, keepdim=True) * inv_s
            th = self.huber_clip * self._sh_radius.clamp_min(1e-2)
            wa = torch.where(ra > th, th / ra.clamp_min(1e-6), torch.ones_like(ra))
            wb = torch.where(rb > th, th / rb.clamp_min(1e-6), torch.ones_like(rb))
            ga_eff = torch.where(both, ga * wa, ga)
            gb_eff = torch.where(both, gb * wb, gb)
            if self.training:
                with torch.no_grad():
                    g_any = (ga_eff + gb_eff).clamp_min(1e-6)
                    inlier = (ga_eff * sa.detach() + gb_eff * sb.detach()) / g_any
                    alive = ((ga > 0.0) | (gb > 0.0)).to(torch.float32)
                    cnt = alive.sum()
                    upd = ((cnt > 0.0) & torch.isfinite(inlier).all()).to(torch.float32)
                    denom = cnt.clamp_min(1.0)
                    b_ctr = torch.nan_to_num((inlier.clamp(-10.0, 10.0) * alive).sum(0, keepdim=True) / denom)
                    r_mid = torch.nan_to_num(((0.5 * (ra.detach() + rb.detach())).clamp(0.1, 10.0) * alive).sum() / denom)
                    self._sh_center.copy_(torch.where(upd > 0.5, 0.95 * self._sh_center + 0.05 * b_ctr, self._sh_center))
                    self._sh_radius.copy_(torch.where(upd > 0.5, 0.95 * self._sh_radius + 0.05 * r_mid, self._sh_radius))
            ga, gb = ga_eff, gb_eff
        g_sum = ga + gb
        return torch.where(g_sum > 0.0, (ga * sa + gb * sb) / g_sum.clamp_min(1e-6), torch.zeros_like(sa))

    def _residualize_and_orth(
        self,
        phi_full: torch.Tensor,
        raw_priv: torch.Tensor,
        gate: torch.Tensor,
        calib_mask: torch.Tensor,
        has_calib_flag: torch.Tensor,
        nl_flag: torch.Tensor,
        gram_buf: torch.Tensor,
        rhs_buf: torch.Tensor,
        w_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            with torch.no_grad():
                nl_flag.copy_(torch.maximum(nl_flag, (has_calib_flag.sum() > 0.0).to(torch.float32)))

        col_mask = torch.where(nl_flag > 0.5, self._full_col_mask, self._lin_col_mask)
        phi = phi_full * col_mask.T
        z_priv = gate * (raw_priv - phi @ (w_buf * col_mask))

        use_cm = (has_calib_flag.sum() > 0.0).to(torch.float32)
        w_cal = gate * calib_mask
        use_cal_rows = use_cm * (w_cal.sum() >= 2.0).to(torch.float32)
        w_fit = use_cal_rows * w_cal + (1.0 - use_cal_rows) * gate
        nf = w_fit.sum()
        nf_safe = nf.clamp_min(1.0)
        valid_orth = (nf >= 2.0).to(torch.float32)

        phi_no_ic = phi[:, 1:]
        fc = w_fit * (phi_no_ic - (w_fit * phi_no_ic).sum(0, keepdim=True) / nf_safe)
        fn = fc / ((fc.square().sum(0, keepdim=True) / nf_safe) + self.epsilon).sqrt()
        zc = w_fit * (z_priv - (w_fit * z_priv).sum(0, keepdim=True) / nf_safe)
        orth_denom = (col_mask[1:].sum() * z_priv.size(1)).clamp_min(1.0)
        orth_loss = valid_orth * (((fn.T @ zc) / nf_safe).square().sum() / orth_denom)

        if self.training:
            with torch.no_grad():
                upd = ((nf >= 2.0) & torch.isfinite(raw_priv).all() & torch.isfinite(phi_full).all()).to(torch.float32)
                sw = w_fit.sqrt()
                pw = torch.nan_to_num(phi.detach() * sw)
                yw = torch.nan_to_num(raw_priv.detach() * sw)
                gram_b = (pw.T @ pw) / nf_safe
                rhs_b = (pw.T @ yw) / nf_safe
                new_gram = (1.0 - self.ema_decay) * gram_buf + self.ema_decay * gram_b
                new_rhs = (1.0 - self.ema_decay) * rhs_buf + self.ema_decay * rhs_b
                gram_buf.copy_(upd * new_gram + (1.0 - upd) * gram_buf)
                rhs_buf.copy_(upd * new_rhs + (1.0 - upd) * rhs_buf)

                sdev = torch.device("cpu") if phi_full.device.type == "mps" else phi_full.device
                cm64 = col_mask.to(sdev, torch.float64)
                active_outer = cm64 @ cm64.T
                reg_diag = torch.full((self.full_basis_dim,), self.ridge_lambda, device=sdev, dtype=torch.float64)
                reg_diag[0] = 1e-5
                sys_mat = gram_buf.to(sdev, torch.float64) * active_outer + torch.diag(
                    cm64.squeeze(-1) * reg_diag + (1.0 - cm64.squeeze(-1))
                )
                rhs_mat = rhs_buf.to(sdev, torch.float64) * cm64
                w_new = torch.linalg.solve(sys_mat, rhs_mat).to(phi_full.device, torch.float32) * col_mask
                w_buf.copy_(upd * w_new + (1.0 - upd) * w_buf)
        return z_priv, orth_loss

    def _weighted_vcreg(self, z: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        n_eff = gate.sum()
        valid = (n_eff >= 2.0).to(torch.float32)
        ns = n_eff.clamp_min(2.0)
        zc = gate.sqrt() * (z - (gate * z).sum(0, keepdim=True) / ns)
        denom = (ns - 1.0).clamp_min(1.0)
        std_loss = F.relu(1.0 - (zc.square().sum(0) / denom + self.epsilon).sqrt()).mean() * 0.5
        cov_loss = _off_diag_flat((zc.T @ zc) / denom).square().sum() / z.size(1)
        return valid * (self.std_coeff * std_loss + self.cov_coeff * cov_loss)

    def forward(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        gate_a: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
        calib_mask_a: torch.Tensor | None = None,
        calib_mask_b: torch.Tensor | None = None,
        return_latents: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training and (calib_mask_a is not None or calib_mask_b is not None):
            raise ValueError("calib_mask_a and calib_mask_b are training-only; eval() uses stored EMA buffers.")
        if z_a.ndim != 2 or z_b.ndim != 2 or z_a.size(0) != z_b.size(0) or z_a.size(0) < 1:
            raise ValueError(
                f"Expected non-empty paired 2D views with equal batch size, got {tuple(z_a.shape)} and {tuple(z_b.shape)}."
            )
        da, db, s = z_a.size(1), z_b.size(1), self.shared_dim
        if da <= s or db <= s:
            raise ValueError(f"View widths {da} and {db} must exceed shared_dim={s}.")

        b, dev = z_a.size(0), z_a.device
        self._ensure_buffers(da - s, db - s, dev)
        with torch.autocast(device_type=dev.type, enabled=False):
            ones = torch.ones((b, 1), device=dev, dtype=torch.float32)
            zeros_flag = torch.zeros((b, 1), device=dev, dtype=torch.float32)
            ga = ones if gate_a is None else gate_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            gb = ones if gate_b is None else gate_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            cma = ones if calib_mask_a is None else calib_mask_a.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            cmb = ones if calib_mask_b is None else calib_mask_b.reshape(b, 1).to(dev, torch.float32).clamp(0.0, 1.0)
            fca = zeros_flag if calib_mask_a is None else ones
            fcb = zeros_flag if calib_mask_b is None else ones

            # Mask ONLY explicitly gated-off rows (gate == 0); alive NaNs propagate loudly!
            za = torch.where(ga > 0.0, z_a.float(), torch.zeros((b, da), device=dev, dtype=torch.float32))
            zb = torch.where(gb > 0.0, z_b.to(dev, torch.float32), torch.zeros((b, db), device=dev, dtype=torch.float32))

            packed = torch.cat((za, zb, ga, gb, cma, cmb, fca, fcb), dim=-1)
            gathered = _ddp_all_gather(packed) if self.gather_distributed else [packed]
            packed_g = torch.cat(gathered, dim=0)

            za_g, zb_g, ga_g, gb_g, cma_g, cmb_g, fca_g, fcb_g = torch.split(
                packed_g, [da, db, 1, 1, 1, 1, 1, 1], dim=-1
            )
            sh_a, raw_pa, sh_b, raw_pb = za_g[:, :s], za_g[:, s:], zb_g[:, :s], zb_g[:, s:]
            z_sh = self.fuse_step(sh_a, sh_b, ga_g, gb_g)
            w_pair = ga_g * gb_g
            align_loss = (w_pair * (sh_a - sh_b).square()).sum() / (w_pair.sum() * s).clamp_min(1.0)

            phi_full = self._basis(z_sh.detach())
            z_pa, orth_a = self._residualize_and_orth(
                phi_full, raw_pa, ga_g, cma_g, fca_g, self._nl_active_a, self._gram_a, self._rhs_a, self._w_nuis_a
            )
            z_pb, orth_b = self._residualize_and_orth(
                phi_full, raw_pb, gb_g, cmb_g, fcb_g, self._nl_active_b, self._gram_b, self._rhs_b, self._w_nuis_b
            )
            reg_loss = (
                self._weighted_vcreg(z_sh, torch.maximum(ga_g, gb_g))
                + self._weighted_vcreg(z_pa, ga_g)
                + self._weighted_vcreg(z_pb, gb_g)
            )
            loss = self.align_coeff * align_loss + reg_loss + self.orth_coeff * (orth_a + orth_b)

        if return_latents:
            off = _ddp_get_rank() * b if len(gathered) > 1 else 0
            return loss, z_sh[off : off + b], z_pa[off : off + b], z_pb[off : off + b]
        return loss
