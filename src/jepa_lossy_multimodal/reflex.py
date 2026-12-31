"""Deterministic 200 Hz `<= 8 N` Force-Admittance Inner Guard (`jepa-lossy-multimodal` v0.3.0).

Implements the fast inner force-admittance reflex paired beneath the 20 Hz `LossyMultimodalBeliefFusion`
outer loop for the Ma 2026 (`arXiv:2609.09597v2` preprint) `<= 8 N` OOD contact-force kill gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class ForceReflexStepOutput:
    """Structured output for a single 200 Hz `ForceAdmittanceReflexGuard` inner tick."""

    safe_action: torch.Tensor | np.ndarray
    ext_force_norm_n: float | torch.Tensor
    effective_force_n: float | torch.Tensor
    reflex_triggered: bool | torch.Tensor
    hard_retreat_active: bool | torch.Tensor


class ForceAdmittanceReflexGuard:
    """Deterministic high-rate (`200 Hz`) force-admittance inner safety guard beneath a `20 Hz` belief policy.

    Convention:
      - `desired_action` has translational command in its first 3 coordinates (`[..., :3]`), with any
        trailing rotational / gripper coordinates (`[..., 3:]`) preserved intact.
      - `ext_force_on_eef` (`[..., 3]`, in Newtons) is the calibrated external reaction force exerted
        BY the environment ON the end-effector in the same Cartesian frame as `desired_action[..., :3]`.
        Its unit vector `n_relief = F_on_eef / ||F_on_eef||` points in the natural compliant relief
        direction (upward `+Z` against a horizontal table, `-Y` unloading a `+Y` locked-door pull,
        and inward/upward off a tilted insertion chamfer).
    """

    def __init__(
        self,
        force_limit_n: float = 8.0,
        *,
        soft_onset_frac: float = 0.62,
        hard_reflex_frac: float = 0.85,
        admittance_gain: float = 0.14,
        reflex_retreat_gain: float = 0.34,
        derivative_lead_steps: float = 1.5,
        derivative_damping_gain: float = 0.0022,
        contact_noise_floor_n: float = 0.75,
        inner_hz: float = 200.0,
        outer_hz: float = 20.0,
        max_translation_cmd: float = 1.0,
    ) -> None:
        if force_limit_n <= 0.0:
            raise ValueError("force_limit_n must be > 0.")
        if not (0.0 < soft_onset_frac < hard_reflex_frac < 1.0):
            raise ValueError("Require 0 < soft_onset_frac < hard_reflex_frac < 1.")
        if inner_hz < outer_hz or outer_hz <= 0.0:
            raise ValueError("Require inner_hz >= outer_hz > 0.")
        if max_translation_cmd <= 0.0:
            raise ValueError("max_translation_cmd must be > 0.")

        self.force_limit_n = float(force_limit_n)
        self.soft_onset_n = float(force_limit_n * soft_onset_frac)
        self.hard_reflex_n = float(force_limit_n * hard_reflex_frac)
        self.admittance_gain = float(admittance_gain)
        self.reflex_retreat_gain = float(reflex_retreat_gain)
        self.derivative_lead_sec = float(derivative_lead_steps) / float(inner_hz)
        self.derivative_damping_gain = float(derivative_damping_gain)
        self.contact_noise_floor_n = float(contact_noise_floor_n)
        self.inner_hz = float(inner_hz)
        self.outer_hz = float(outer_hz)
        self.max_translation_cmd = float(max_translation_cmd)

        self._prev_force_norm: torch.Tensor | None = None
        self._world_force_tare: torch.Tensor | None = None

    @property
    def substeps_per_outer(self) -> int:
        return max(1, int(round(self.inner_hz / self.outer_hz)))

    @property
    def has_force_tare(self) -> bool:
        return self._world_force_tare is not None

    def reset(self, *, clear_tare: bool = False) -> None:
        """Reset transient 200 Hz derivative history while persisting post-lift payload tare across episodes."""
        self._prev_force_norm = None
        if clear_tare:
            self._world_force_tare = None

    def clear_force_tare(self) -> None:
        self._world_force_tare = None

    @torch.no_grad()
    def tare_free_air_wrench(self, world_forces_free_air: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Zero-gradient post-lift free-air tare in Cartesian force space (`[K, 3]` or `[3]`)."""
        ft = torch.as_tensor(world_forces_free_air, dtype=torch.float32)
        if ft.ndim == 1:
            if ft.shape[0] != 3:
                raise ValueError("world_forces_free_air must have last dimension 3.")
            ft = ft.unsqueeze(0)
        if ft.ndim != 2 or ft.shape[-1] != 3 or ft.shape[0] == 0:
            raise ValueError("world_forces_free_air must have shape [K, 3] with K >= 1.")
        finite_rows = torch.isfinite(ft).all(dim=-1)
        if not bool(finite_rows.any().item()):
            self._world_force_tare = torch.zeros((3,), device=ft.device, dtype=torch.float32)
        else:
            self._world_force_tare = ft[finite_rows].mean(dim=0)
        return self._world_force_tare.clone()

    @torch.no_grad()
    def filter_action(
        self,
        desired_action: torch.Tensor | np.ndarray,
        ext_force_on_eef: torch.Tensor | np.ndarray,
        *,
        already_tared: bool = True,
    ) -> ForceReflexStepOutput:
        """Filter one `200 Hz` inner control command to enforce the deterministic `<= force_limit_n` guard."""
        is_numpy = isinstance(desired_action, np.ndarray)
        act_t = torch.as_tensor(desired_action)
        orig_dtype = act_t.dtype if not is_numpy else torch.float32
        dev = act_t.device if isinstance(desired_action, torch.Tensor) else torch.device("cpu")

        was_1d = act_t.ndim == 1
        act_2d = act_t.unsqueeze(0).to(device=dev, dtype=torch.float32) if was_1d else act_t.to(device=dev, dtype=torch.float32)
        if act_2d.shape[-1] < 3:
            raise ValueError("desired_action must have at least 3 translational dimensions.")

        bsz = act_2d.shape[0]
        if bsz == 0:
            empty_out = desired_action.copy() if is_numpy else act_t.clone()
            empty_f = torch.zeros((0,), device=dev, dtype=torch.float32)
            empty_b = torch.zeros((0,), device=dev, dtype=torch.bool)
            return ForceReflexStepOutput(empty_out, empty_f, empty_f, empty_b, empty_b)

        f_raw = torch.as_tensor(ext_force_on_eef, device=dev, dtype=torch.float32)
        if f_raw.ndim == 1:
            f_raw = f_raw.unsqueeze(0)
        if f_raw.shape != (bsz, 3):
            raise ValueError(f"ext_force_on_eef shape {tuple(f_raw.shape)} must match batch [{bsz}, 3].")

        if (not already_tared) and (self._world_force_tare is not None):
            f_raw = f_raw - self._world_force_tare.to(device=dev, dtype=torch.float32).unsqueeze(0)

        finite_f = torch.isfinite(f_raw).all(dim=-1, keepdim=True)
        f_safe = torch.where(finite_f, f_raw, torch.zeros_like(f_raw))

        u_pos = act_2d[:, :3]
        u_rest = act_2d[:, 3:]
        u_max = self.max_translation_cmd

        f_norm = torch.linalg.vector_norm(f_safe, dim=-1, keepdim=True)
        n_relief = f_safe / f_norm.clamp(min=1e-6)

        if self._prev_force_norm is not None and self._prev_force_norm.shape == f_norm.shape:
            prev_f = self._prev_force_norm.to(device=dev, dtype=torch.float32)
            df_dt = ((f_norm - prev_f) * self.inner_hz).clamp(min=0.0)
        else:
            df_dt = torch.zeros_like(f_norm)
        self._prev_force_norm = torch.where(finite_f, f_norm.detach(), torch.zeros_like(f_norm))

        in_contact = (f_norm > self.contact_noise_floor_n).to(dtype=torch.float32)
        f_eff = f_norm + in_contact * (self.derivative_lead_sec * df_dt)

        # Decompose desired translation into inward normal push (-n_relief) and surface-parallel tangent
        u_into = (-torch.sum(u_pos * n_relief, dim=-1, keepdim=True)).clamp(min=0.0)
        u_tang = u_pos + u_into * n_relief

        f_soft = self.soft_onset_n
        f_hard = self.hard_reflex_n
        f_lim = self.force_limit_n
        span_soft = max(1e-5, f_hard - f_soft)
        span_hard = max(1e-5, f_lim - f_hard)

        # Zone 2: proportional admittance cushion (F_soft < f_eff <= F_hard)
        alpha_cushion = ((f_hard - f_eff) / span_soft).clamp(0.0, 1.0)
        relief_cushion = self.admittance_gain * (f_eff - f_soft).clamp(min=0.0)
        u_zone2 = u_tang - alpha_cushion * u_into * n_relief + relief_cushion * n_relief

        # Zone 3: hard <= 8 N reflex retreat (f_eff > F_hard)
        tang_damp = (1.0 - 0.55 * ((f_norm - f_hard).clamp(min=0.0) / span_hard)).clamp(0.25, 1.0)
        retreat_mag = (
            self.admittance_gain * span_soft
            + self.reflex_retreat_gain * (f_eff - f_hard).clamp(min=0.0)
            + in_contact * self.derivative_damping_gain * df_dt
        ).clamp(0.0, u_max)
        u_zone3 = tang_damp * u_tang + retreat_mag * n_relief

        u_guarded = torch.where(f_eff <= f_soft, u_pos, torch.where(f_eff <= f_hard, u_zone2, u_zone3))
        # Fail-safe velocity cap if raw force sensor ever emits NaN/Inf
        u_guarded = torch.where(
            finite_f,
            u_guarded.clamp(-u_max, u_max),
            u_pos.clamp(-0.25 * u_max, 0.25 * u_max),
        )

        full_safe = torch.cat([u_guarded, u_rest], dim=-1)
        trig = (f_eff.squeeze(-1) > f_soft) | (~finite_f.squeeze(-1))
        hard = f_eff.squeeze(-1) > f_hard

        if was_1d:
            out_act_t = full_safe.squeeze(0)
            out_act: torch.Tensor | np.ndarray = (
                out_act_t.cpu().numpy().astype(desired_action.dtype, copy=False)
                if is_numpy
                else out_act_t.to(dtype=orig_dtype)
            )
            return ForceReflexStepOutput(
                safe_action=out_act,
                ext_force_norm_n=float(f_norm.item()),
                effective_force_n=float(f_eff.item()),
                reflex_triggered=bool(trig.item()),
                hard_retreat_active=bool(hard.item()),
            )

        out_batch: torch.Tensor | np.ndarray = (
            full_safe.cpu().numpy().astype(desired_action.dtype, copy=False)
            if is_numpy
            else full_safe.to(dtype=orig_dtype)
        )
        return ForceReflexStepOutput(
            safe_action=out_batch,
            ext_force_norm_n=f_norm.squeeze(-1),
            effective_force_n=f_eff.squeeze(-1),
            reflex_triggered=trig,
            hard_retreat_active=hard,
        )
