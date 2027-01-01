"""Precision-Gated Residual Contact-Spike Forecaster & Batched GPU Latent World-Model MPPI Planner (`v0.5.0`).

Closes the two remaining world-model & closed-loop control bottlenecks identified after `v0.4.0`:
  1. `PrecisionGatedResidualSpikeForecaster`:
     Eliminates the `D = 24` bottleneck persistence gap on healthy wrist F/T frames (`gate_b == 1.0`)
     without sacrificing dropout immunity (`gate_b == 0.0`). Combines a live-bus persistence + closed-form
     LOOCV-calibrated ridge action-clearance innovation branch (`F_t + Delta_F(z_{t+1}^pred, u_t)`) with
     a non-negative 2-layer `SiLU + Softplus` JEPA contact-boundary head via inverse-MSE Kalman precision
     weighting when `gate_b > 0`, while falling back with exact `0.00e+00` NaN/corruption sensitivity to
     the pure JEPA world-model forecast when `gate_b == 0`.
  2. `LatentWorldModelMPPIPlanner`:
     Batched GPU Model Predictive Path Integral (`MPPI`) outer-loop planner rolling `K` candidate action
     sequences across `H` horizon steps (`H = 5` at `20 Hz` = `250 ms` lookahead) through
     `LossyMultimodalBeliefFusion.rollout_horizon(..., coast_blend=False)`, optimizing multi-step target
     alignment, pre-insertion collar-funnel clearance, compliant contact force-band tracking, and
     uncertainty-inflated Ma-2026 (`<= 8 N`) force-barrier penalties above `ForceAdmittanceReflexGuard`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss import LossyMultimodalBeliefFusion


def _ridge_fit_with_loocv_mse(
    x: torch.Tensor,
    y: torch.Tensor,
    lam: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Fit intercept-augmented ridge regression in `float64` and compute exact hat-matrix LOOCV (PRESS) MSE."""
    xf = x.to(dtype=torch.float64)
    yf = y.to(dtype=torch.float64)
    if yf.ndim == 1:
        yf = yf.unsqueeze(-1)
    n = max(1, xf.shape[0])
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    xa = torch.cat([xf, ones], dim=-1)
    reg = torch.eye(xa.shape[1], device=xf.device, dtype=torch.float64) * (float(lam) * float(n))
    reg[-1, -1] = 1e-8
    a_mat = xa.T @ xa + reg
    w = torch.linalg.solve(a_mat, xa.T @ yf)
    y_hat = xa @ w
    # Exact hat-matrix diagonal H_ii = x_i^T (X^T X + n*lam*I)^{-1} x_i (clamped two-sided to [0, 1 - 1e-4])
    a_inv_xt = torch.linalg.solve(a_mat, xa.T)
    h_diag = (xa * a_inv_xt.T).sum(dim=-1, keepdim=True).clamp(min=0.0, max=1.0 - 1e-4)
    loo_resid = (yf - y_hat) / (1.0 - h_diag)
    loocv_mse = float(loo_resid.pow(2).mean().item())
    return w, y_hat.to(dtype=torch.float32), h_diag.to(dtype=torch.float32), loocv_mse


def _ridge_eval(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float64)
    ones = torch.ones((xf.shape[0], 1), device=xf.device, dtype=torch.float64)
    return (torch.cat([xf, ones], dim=-1) @ w.to(device=xf.device, dtype=torch.float64)).to(dtype=torch.float32)


class PrecisionGatedResidualSpikeForecaster(nn.Module):
    """Kalman precision-gated 1-step sub-step contact-force spike forecaster (`v0.5.0`).

    When `gate_b > 0`, fuses live wrist force persistence + regularized JEPA action-clearance innovation
    `ReLU(F_t + Delta_ridge([z_{t+1}^pred, u_t]))` with the pure JEPA boundary forecast `h_jepa([z_{t+1}^pred, u_t])`
    using training-calibrated LOOCV inverse-variance precision `alpha_bus`. When `gate_b == 0` (`bus_drop`),
    masks `F_t` before multiplication (`torch.where`) so `NaN`/`Inf`/zeroed bus packets have exact `0.00e+00`
    influence and predictions reduce seamlessly to `h_jepa([z_{t+1}^pred, u_t])`.
    """

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 64,
        ridge_lambda: float = 2.5,
    ) -> None:
        super().__init__()
        if latent_dim <= 0 or action_dim <= 0:
            raise ValueError("latent_dim and action_dim must be > 0.")
        if ridge_lambda <= 0.0:
            raise ValueError("ridge_lambda must be > 0.")

        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.in_dim = self.latent_dim + self.action_dim
        self.ridge_lambda = float(ridge_lambda)

        self.jepa_boundary_head = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
        self.register_buffer("_w_delta", torch.zeros((self.in_dim + 1, 1), dtype=torch.float64))
        self.register_buffer("_alpha_bus", torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer("_fitted", torch.zeros((), dtype=torch.bool))

    @property
    def alpha_bus(self) -> float:
        return float(self._alpha_bus.item())

    @property
    def is_fitted(self) -> bool:
        return bool(self._fitted)

    def fit(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor,
        f_peak_next: torch.Tensor,
        *,
        seed: int = 101,
        epochs: int = 220,
        lr: float = 4e-3,
    ) -> dict[str, float]:
        """Fit both the pure-JEPA Softplus boundary head and closed-form LOOCV-calibrated residual fusion."""
        if z_next_pred.shape[0] < 8:
            raise ValueError("Require at least 8 transitions to fit PrecisionGatedResidualSpikeForecaster.")
        dev = z_next_pred.device
        x_in = torch.cat([z_next_pred.to(torch.float32), action.to(torch.float32)], dim=-1)
        f_curr = f_obs_t.reshape(-1, 1).to(device=dev, dtype=torch.float32)
        y_next = f_peak_next.reshape(-1, 1).to(device=dev, dtype=torch.float32)

        # Hold out a deterministic 20% validation fold strictly within training data to calibrate
        # out-of-sample precision of the nonlinear Softplus boundary head against LOOCV ridge precision
        n = x_in.shape[0]
        torch.manual_seed(int(seed))
        perm = torch.randperm(n, device=dev)
        n_val = max(4, n // 5) if n >= 20 else max(2, min(n // 5, n - 6))
        val_idx = perm[:n_val]
        sub_idx = perm[n_val:]

        # 1. Estimate out-of-fold MSE of the nonlinear JEPA boundary head
        torch.manual_seed(int(seed))
        val_head = nn.Sequential(
            nn.Linear(self.in_dim, self.jepa_boundary_head[0].out_features),
            nn.SiLU(),
            nn.Linear(self.jepa_boundary_head[0].out_features, 1),
            nn.Softplus(),
        ).to(dev)
        opt_val = torch.optim.AdamW(val_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            p_sub = val_head(x_in[sub_idx])
            l_sub = F.smooth_l1_loss(p_sub, y_next[sub_idx], beta=0.5) + 0.25 * F.mse_loss(p_sub, y_next[sub_idx])
            opt_val.zero_grad()
            l_sub.backward()
            opt_val.step()
        val_head.eval()
        with torch.no_grad():
            mse_jepa_oof = float((val_head(x_in[val_idx]) - y_next[val_idx]).pow(2).mean().item()) + 1e-6

        # 2. Refit final pure-JEPA boundary head on 100% of training transitions (exact parity with v0.4.0 head)
        torch.manual_seed(int(seed))
        for layer in self.jepa_boundary_head:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        self.to(dev)
        self.train()
        opt_full = torch.optim.AdamW(self.jepa_boundary_head.parameters(), lr=lr, weight_decay=1e-3)
        for _ in range(epochs):
            p_all = self.jepa_boundary_head(x_in)
            l_all = F.smooth_l1_loss(p_all, y_next, beta=0.5) + 0.25 * F.mse_loss(p_all, y_next)
            opt_full.zero_grad()
            l_all.backward()
            opt_full.step()
        self.eval()

        # 3. Closed-form regularized ridge innovation Delta_F = F_{t+1}^peak - F_t^obs + exact hat-matrix LOOCV MSE
        with torch.no_grad():
            delta_y = y_next - f_curr
            w_delta, delta_hat, h_diag, _ = _ridge_fit_with_loocv_mse(x_in, delta_y, lam=self.ridge_lambda)
            # Evaluate non-negative clamped LOOCV prediction error against y_next (reusing exact hat-matrix diagonal)
            delta_loo = delta_y - (delta_y - delta_hat) / (1.0 - h_diag)
            f_live_loo = (f_curr + delta_loo).clamp(min=0.0)
            mse_live_oof = float((f_live_loo - y_next).pow(2).mean().item()) + 1e-6

            prec_live = 1.0 / mse_live_oof
            prec_jepa = 1.0 / mse_jepa_oof
            alpha = float(prec_live / (prec_live + prec_jepa))
            alpha = max(0.05, min(0.95, alpha))

            self._w_delta.copy_(w_delta)
            self._alpha_bus.fill_(alpha)
            self._fitted.fill_(True)

        return {
            "mse_live_loocv": mse_live_oof,
            "mse_jepa_oof": mse_jepa_oof,
            "alpha_bus": alpha,
        }

    def forward(
        self,
        z_next_pred: torch.Tensor,
        action: torch.Tensor,
        f_obs_t: torch.Tensor | None = None,
        gate_b: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 1-step-ahead sub-step peak contact force `[B, 1]` (`>= 0`, `0.00e+00` dead-bus leakage)."""
        bsz = z_next_pred.shape[0]
        if bsz == 0:
            return z_next_pred.new_zeros((0, 1))

        orig_dtype = z_next_pred.dtype
        dev = z_next_pred.device
        x_in = torch.cat([z_next_pred.to(torch.float32), action.to(torch.float32)], dim=-1)
        f_jepa = self.jepa_boundary_head(x_in)

        if f_obs_t is None or (not bool(self._fitted)):
            return f_jepa.to(dtype=orig_dtype)

        gb = (
            torch.ones((bsz, 1), device=dev, dtype=torch.float32)
            if gate_b is None
            else gate_b.reshape(bsz, 1).to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        )
        f_raw = f_obs_t.reshape(bsz, 1).to(device=dev)
        # Mask f_raw BEFORE float conversion/arithmetic so NaN/Inf on a dropped bus never propagates
        valid_bus = (gb > 0.0) & torch.isfinite(f_raw)
        gb_eff = torch.where(valid_bus, gb, torch.zeros_like(gb))
        f_safe = torch.where(valid_bus, f_raw.to(dtype=torch.float32), torch.zeros_like(gb))

        delta_hat = _ridge_eval(x_in, self._w_delta)
        f_live = (f_safe + delta_hat).clamp(min=0.0)
        alpha = self._alpha_bus.to(device=dev, dtype=torch.float32)
        f_healthy = alpha * f_live + (1.0 - alpha) * f_jepa
        f_out = torch.where(gb_eff > 0.0, gb_eff * f_healthy + (1.0 - gb_eff) * f_jepa, f_jepa)
        return f_out.to(dtype=orig_dtype)


@dataclass
class LatentMPPIPlanOutput:
    """Structured output of one `20 Hz` `LatentWorldModelMPPIPlanner.plan(...)` optimization step."""

    action: torch.Tensor  # [A] optimal first-step command
    planned_sequence: torch.Tensor  # [H, A] softmax-weighted horizon plan
    predicted_positions: torch.Tensor  # [H, 3] JEPA-predicted trajectory under optimal plan
    predicted_forces: torch.Tensor  # [H, 3] JEPA-predicted contact force trajectory under optimal plan
    predicted_inward_lead_m: float  # [m] predicted 1-step inward displacement along -surface_normal
    min_cost: float


class LatentWorldModelMPPIPlanner:
    """Batched GPU `H`-step Model Predictive Path Integral (`MPPI`) planner over `LossyMultimodalBeliefFusion` (`v0.5.0`).

    Evaluates `K` candidate `[H, A]` action sequences in parallel on GPU via `tracker.rollout_horizon`,
    optimizing multi-step target convergence, pre-insertion collar-funnel alignment, compliant contact
    force-band tracking, and uncertainty-inflated `<= force_limit_n` barrier penalties.
    """

    def __init__(
        self,
        action_dim: int,
        *,
        horizon: int = 5,
        num_samples: int = 64,
        temperature: float = 0.10,
        noise_std: float = 0.12,
        max_translation_cmd: float = 0.88,
        force_limit_n: float = 8.0,
        target_contact_force_n: float = 3.0,
        discount: float = 0.94,
    ) -> None:
        if action_dim < 3:
            raise ValueError("action_dim must be >= 3.")
        if horizon <= 0 or num_samples < 2:
            raise ValueError("Require horizon >= 1 and num_samples >= 2.")
        if temperature <= 0.0 or noise_std <= 0.0 or max_translation_cmd <= 0.0 or force_limit_n <= 0.0:
            raise ValueError("temperature, noise_std, max_translation_cmd, and force_limit_n must be > 0.")

        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.num_samples = int(num_samples)
        self.temperature = float(temperature)
        self.noise_std = float(noise_std)
        self.max_translation_cmd = float(max_translation_cmd)
        self.force_limit_n = float(force_limit_n)
        self.target_contact_force_n = float(target_contact_force_n)
        self.discount = float(discount)

        self._prev_plan: torch.Tensor | None = None
        self._deconf_w_sh: torch.Tensor | None = None
        self._lam_action_inc: float = 0.05
        self._lam_state_drift_inc: float = 40.0

    @property
    def has_deconfounded_dynamics(self) -> bool:
        return self._deconf_w_sh is not None

    def reset(self) -> None:
        """Clear warm-started horizon plan at episode boundaries (preserving fitted deconfounded dynamics)."""
        self._prev_plan = None

    @torch.no_grad()
    def fit_deconfounded_shared_increment(
        self,
        z_sh_t: torch.Tensor,
        z_sh_next: torch.Tensor,
        action_t: torch.Tensor,
        *,
        lam_action: float = 2e-3,
    ) -> torch.Tensor:
        """Fit equilibrium-preserving homogeneous causal residual-increment dynamics `z_sh_next = z_sh_t + u_t @ B_u`.

        Eliminates two offline behavioral-cloning world-model pathologies simultaneously:
          1. State-level collinearity sign inversion (`u_t = -K_p z_t` absorbing `(I - A) z_t` into negative `B_u < 0`);
          2. Unidirectional demonstration intercept drift (`b_0 != 0` predicting phantom motion at `u_t = 0`).
        Guarantees exact stationary equilibrium `Delta_z_sh(0) == 0` over arbitrary MPC horizon `H`.
        """
        if z_sh_t.shape != z_sh_next.shape or z_sh_t.ndim != 2:
            raise ValueError("z_sh_t and z_sh_next must have matching 2D shape [N, D_sh].")
        if action_t.ndim != 2 or action_t.shape[0] != z_sh_t.shape[0] or action_t.shape[1] != self.action_dim:
            raise ValueError("action_t shape must match [N, action_dim].")
        if z_sh_t.shape[0] < 4:
            raise ValueError("Require at least 4 transitions to fit deconfounded shared increment dynamics.")

        # Regress strictly on the 3D translational command channels action_t[:, :3] (zeroing rotational/gripper
        # channels 3:, since constant gripper=1.0 channels otherwise act as a nonzero intercept predicting drift at u[:3]=0!)
        u_trans64 = action_t[:, :3].to(dtype=torch.float64)
        dz64 = (z_sh_next - z_sh_t).to(dtype=torch.float64)
        n = u_trans64.shape[0]
        a_dim = action_t.shape[1]
        reg3 = torch.eye(3, device=u_trans64.device, dtype=torch.float64) * (float(lam_action) * float(n))
        w_trans = torch.linalg.solve(u_trans64.T @ u_trans64 + reg3, u_trans64.T @ dz64).to(dtype=torch.float32)
        w_inc = torch.zeros((a_dim, z_sh_t.shape[1]), device=action_t.device, dtype=torch.float32)
        w_inc[:3, :] = w_trans
        self._deconf_w_sh = w_inc
        self._lam_action_inc = float(lam_action)
        return w_inc.clone()

    def _rollout_candidates(
        self,
        tracker: LossyMultimodalBeliefFusion,
        u_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Roll `u_seq` (`[K, H, A]`) forward using `tracker.rollout_horizon`, substituting homogeneous
        deconfounded residual-increment shared dynamics `z_sh` when `fit_deconfounded_shared_increment` was called."""
        sh_traj, pa_traj, pb_traj, z_traj = tracker.rollout_horizon(u_seq, coast_blend=False)
        if self._deconf_w_sh is None:
            return z_traj
        assert tracker._prior_sh is not None
        k_cand, h_steps, _ = u_seq.shape
        dev = tracker._prior_sh.device
        w_inc = self._deconf_w_sh.to(device=dev, dtype=torch.float32)
        cur_sh = tracker._prior_sh.to(dtype=torch.float32).expand(k_cand, -1)
        sh_list = []
        for t_idx in range(h_steps):
            cur_sh = (cur_sh + u_seq[:, t_idx, :].to(dtype=torch.float32) @ w_inc).clamp(-4.5, 4.5)
            sh_list.append(cur_sh)
        sh_deconf = torch.stack(sh_list, dim=1).to(dtype=z_traj.dtype)
        return torch.cat([sh_deconf, pa_traj, pb_traj], dim=-1)

    @torch.no_grad()
    def plan(
        self,
        tracker: LossyMultimodalBeliefFusion | None,
        decode_pose_and_force_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        goal_position: torch.Tensor,
        *,
        nominal_action: torch.Tensor | None = None,
        surface_normal: torch.Tensor | None = None,
        collar_z_plane: float | None = None,
        collar_funnel_radius_m: float = 0.018,
        seek_contact_band: bool = False,
        belief_uncertainty: float = 0.0,
        position_weights: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        dynamics_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        current_latent: torch.Tensor | None = None,
    ) -> LatentMPPIPlanOutput:
        """Optimize an `H`-step action plan `[H, A]` over `tracker.rollout_horizon` (or a generic upstream
        `dynamics_fn(u_seq: [K, H, A]) -> z_traj: [K, H, D]`) in one batched GPU pass."""
        if dynamics_fn is None:
            if tracker is None or tracker._prior_sh is None:
                raise RuntimeError("Call tracker.step() at least once (or pass dynamics_fn + current_latent) before plan().")
            dev = tracker._prior_sh.device
            z_curr = torch.cat([tracker._prior_sh, tracker._prior_pa, tracker._prior_pb], dim=-1)
        else:
            if current_latent is None:
                raise ValueError("Pass current_latent ([1, D] or [D]) when using a custom dynamics_fn.")
            z_curr = current_latent.reshape(1, -1)
            dev = z_curr.device
        h = self.horizon
        k = self.num_samples
        a = self.action_dim
        u_max = self.max_translation_cmd

        goal = goal_position.reshape(1, 1, 3).to(device=dev, dtype=torch.float32)
        pos_w = (
            torch.ones((1, 1, 3), device=dev, dtype=torch.float32)
            if position_weights is None
            else position_weights.reshape(1, 1, 3).to(device=dev, dtype=torch.float32)
        )
        n_surf = (
            torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
            if surface_normal is None
            else surface_normal.reshape(3).to(device=dev, dtype=torch.float32)
        )
        n_surf = n_surf / torch.linalg.vector_norm(n_surf).clamp(min=1e-6)

        if nominal_action is not None:
            u_nom_step = nominal_action.reshape(1, a).to(device=dev, dtype=torch.float32)
        else:
            u_nom_step = torch.zeros((1, a), device=dev, dtype=torch.float32)
            if a == 7:
                u_nom_step[:, 6] = 1.0

        # Blend shifted warm-start plan with fresh nominal guide so horizon adapts smoothly without lag
        base_seq = u_nom_step.expand(h, a).clone()
        if self._prev_plan is not None and self._prev_plan.shape == (h, a):
            shifted = torch.cat([self._prev_plan[1:], self._prev_plan[-1:]], dim=0).to(device=dev)
            base_seq[:, :3] = 0.35 * shifted[:, :3] + 0.65 * base_seq[:, :3]

        # Sample K candidate 3D translational perturbation sequences (temporally correlated AR(1) smooth noise)
        eps_raw = torch.randn((k, h, 3), generator=generator, device=dev, dtype=torch.float32) * self.noise_std
        eps_smooth = torch.empty_like(eps_raw)
        eps_smooth[:, 0, :] = eps_raw[:, 0, :]
        for t_idx in range(1, h):
            eps_smooth[:, t_idx, :] = 0.55 * eps_smooth[:, t_idx - 1, :] + 0.835 * eps_raw[:, t_idx, :]
        # Slot 0 is always the zero-noise base sequence (guarantees J_min <= J_blended_base, and J_min <= J_nominal on cold start)
        eps_smooth[0].zero_()

        u_cand = base_seq.unsqueeze(0).expand(k, h, a).clone()
        u_cand[:, :, :3] = (u_cand[:, :, :3] + eps_smooth).clamp(-u_max, u_max)

        # Single batched GPU rollout across all K * H latent transitions
        if dynamics_fn is not None:
            z_traj = dynamics_fn(u_cand)
        else:
            assert tracker is not None
            z_traj = self._rollout_candidates(tracker, u_cand)
        z_flat = z_traj.reshape(k * h, -1)
        p_flat, f_flat = decode_pose_and_force_fn(z_flat)
        p_traj = p_flat.reshape(k, h, 3)
        f_traj = f_flat.reshape(k, h, 3)

        # Decode current belief pose p_0 to anchor inward displacement & velocity consistency
        p_curr, _ = decode_pose_and_force_fn(z_curr)  # [1, 3]

        gammas = (self.discount ** torch.arange(h, device=dev, dtype=torch.float32)).view(1, h)

        # 1. Multi-step weighted target tracking cost
        dist_to_goal = torch.linalg.vector_norm(p_traj - goal, dim=-1)
        pos_err_sq = ((p_traj - goal).pow(2) * pos_w).sum(dim=-1) * 1200.0  # [K, H]

        # 2. Pre-insertion collar-funnel cost: penalize descending below collar_z_plane while lateral XY error > radius
        if collar_z_plane is not None:
            xy_dist = torch.linalg.vector_norm(p_traj[:, :, :2] - goal[:, :, :2], dim=-1)
            xy_excess = (xy_dist - float(collar_funnel_radius_m)).clamp(min=0.0)
            z_below = (float(collar_z_plane) - p_traj[:, :, 2]).clamp(min=0.0)
            near_collar = (p_traj[:, :, 2] < float(collar_z_plane) + 0.018).to(dtype=torch.float32)
            funnel_cost = 18000.0 * (xy_excess * z_below + 0.5 * xy_excess.pow(2) * near_collar)
        else:
            funnel_cost = torch.zeros_like(pos_err_sq)

        # 3. Uncertainty-inflated Ma-2026 <= 8 N force barrier (gated to contact neighborhood) + contact-band cost
        f_mag = torch.linalg.vector_norm(f_traj, dim=-1)
        unc_pad = 0.85 * max(0.0, float(belief_uncertainty))
        f_safe_cap = max(1.5, 0.78 * self.force_limit_n - unc_pad)
        near_contact_gate = (dist_to_goal < 0.045).to(dtype=torch.float32)
        if seek_contact_band:
            near_contact_gate = torch.ones_like(near_contact_gate)
        barrier_cost = 10.0 * near_contact_gate * (f_mag - f_safe_cap).clamp(min=0.0).pow(2)
        if seek_contact_band:
            band_cost = 0.35 * (f_mag - self.target_contact_force_n).pow(2)
        else:
            band_cost = torch.zeros_like(pos_err_sq)

        # 4. Action smoothness & in-distribution nominal trust-region regularization (prevents bang-bang OOD overshoot)
        du_first = (u_cand[:, 0:1, :3] - base_seq[0:1, :3].unsqueeze(0)).pow(2).sum(dim=-1)
        if h > 1:
            du_step = (u_cand[:, 1:, :3] - u_cand[:, :-1, :3]).pow(2).sum(dim=-1)
            smooth_cost = torch.cat([du_first, du_step], dim=1) * 0.60
        else:
            smooth_cost = du_first * 0.60
        trust_cost = (u_cand[:, :, :3] - base_seq[:, :3].unsqueeze(0)).pow(2).sum(dim=-1) * 12.0

        step_costs = pos_err_sq + funnel_cost + barrier_cost + band_cost + smooth_cost + trust_cost
        total_costs = (step_costs * gammas).sum(dim=-1)  # [K]

        min_c = total_costs.min()
        weights = torch.softmax(-(total_costs - min_c) / self.temperature, dim=0)  # [K]
        u_opt_seq = torch.sum(weights.view(k, 1, 1) * u_cand, dim=0)
        u_opt_seq[:, :3] = u_opt_seq[:, :3].clamp(-u_max, u_max)
        self._prev_plan = u_opt_seq.detach().clone()

        # Roll the single winning plan forward to report exact predicted trajectory & 1-step inward lead
        if dynamics_fn is not None:
            z_win = dynamics_fn(u_opt_seq.unsqueeze(0))
        else:
            assert tracker is not None
            z_win = self._rollout_candidates(tracker, u_opt_seq.unsqueeze(0))
        p_win, f_win = decode_pose_and_force_fn(z_win.squeeze(0))
        dp_0 = p_win[0] - p_curr[0]
        inward_lead = float(torch.clamp(-torch.dot(dp_0, n_surf), min=0.0, max=0.020).item())

        return LatentMPPIPlanOutput(
            action=u_opt_seq[0],
            planned_sequence=u_opt_seq,
            predicted_positions=p_win,
            predicted_forces=f_win,
            predicted_inward_lead_m=inward_lead,
            min_cost=float(min_c.item()),
        )
