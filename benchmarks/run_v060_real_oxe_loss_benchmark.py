"""Five-seed Real-Hardware Open X-Embodiment Benchmark for `LossyMultimodalJEPALoss` (`v0.6.0`).

Directly evaluates the compact `jepa_lossy_multimodal.LossyMultimodalJEPALoss` objective across five seeds
(`11, 23, 37, 53, 71`) on real Stanford Kuka IIWA peg-in-hole insertion (`32` episodes, `78,400` 1000 Hz F/T
substeps, Lee et al., ICRA 2019) and real CMU Franka Emika Panda pickup-and-insertion (`24` episodes, `4,852`
dual-camera + 6D wrench steps, Saxena et al., CoRL 2023) with strict episode-level holdout (`ep % 4 == 3` test)
and ZERO test-time calibration labels, pitted head-to-head against:
  - `VICReg` (Bardes et al., ICLR 2022)
  - `CLIP / InfoNCE` (Radford et al., ICML 2021)
  - `DSN` (Domain Separation Networks, Bousmalis et al., NeurIPS 2016)
  - `FactorCL` (Factorized Contrastive Learning, Liang et al., NeurIPS 2023)
  - `CoMM` (Contrastive Multimodal Learning, Dufumier et al., ICLR 2025)
  - `Ungated Linear Split`
  - `LossyMultimodalJEPALoss (Unlabeled, calib_mask=None)`
  - `LossyMultimodalJEPALoss (Train-Only Free-Air Calib, eval calib_mask=None)`

Outputs:
  - `results/v060_oxe_loss_benchmark_5seed.json` (with per-seed metrics, 5-seed mean/std, and paired 95% Student-t CIs)
  - `paper/figures/v060_oxe_loss_benchmark_summary.png` & `docs/assets/v060_oxe_loss_benchmark_summary.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from jepa_lossy_multimodal import LossyMultimodalJEPALoss

SEEDS: tuple[int, ...] = (11, 23, 37, 53, 71)
T_CRIT_DF4_95: float = 2.7764451051977987


def _off_diag(x: torch.Tensor) -> torch.Tensor:
    n = x.size(0)
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _vcreg(z: torch.Tensor, std_coeff: float = 25.0, cov_coeff: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    n = z.size(0)
    if n < 2:
        return z.new_zeros(())
    zc = z - z.mean(0, keepdim=True)
    std_loss = F.relu(1.0 - (zc.square().sum(0) / (n - 1) + eps).sqrt()).mean() * 0.5
    cov_loss = _off_diag((zc.T @ zc) / (n - 1)).square().sum() / z.size(1)
    return std_coeff * std_loss + cov_coeff * cov_loss


def _infonce(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.15) -> torch.Tensor:
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = (z1 @ z2.T) / temp
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def _pca_proj(x_tr: torch.Tensor, k: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    mu = x_tr.mean(0, keepdim=True)
    _, _, vh = torch.linalg.svd(x_tr - mu, full_matrices=False)
    return mu, vh[:k].T


def _ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float = 0.05) -> torch.Tensor:
    xa = torch.cat((x.double(), torch.ones((x.size(0), 1), device=x.device, dtype=torch.float64)), -1)
    reg = lam * torch.eye(xa.size(1), device=x.device, dtype=torch.float64)
    reg[-1, -1] = 1e-8
    return torch.linalg.solve(xa.T @ xa + reg, xa.T @ y.double())


def _ridge_pred(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xa = torch.cat((x.double(), torch.ones((x.size(0), 1), device=x.device, dtype=torch.float64)), -1)
    return (xa @ w).float()


def _r2_probe(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
    if not (torch.isfinite(x_tr).all() and torch.isfinite(x_te).all()):
        return float("-inf")
    pred = _ridge_pred(x_te, _ridge_fit(x_tr, y_tr, lam=1e-2)).double()
    ss_res = (y_te.double() - pred).square().sum()
    ss_tot = (y_te.double() - y_te.double().mean(0, keepdim=True)).square().sum().clamp_min(1e-8)
    return float((1.0 - ss_res / ss_tot).item())


def _make_encoder(in_d: int, out_d: int, hid: int = 128) -> nn.Module:
    return nn.Sequential(nn.Linear(in_d, hid), nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, out_d))


METHODS: tuple[str, ...] = (
    "vicreg_symmetric",
    "clip_infonce",
    "comm_iclr2025",
    "factorcl_neurips2023",
    "dsn_neurips2016",
    "ungated_linear_split",
    "lossy_jepa_v2_unlabeled",
    "lossy_jepa_v2_train_calib",
)

METHOD_LABELS: dict[str, str] = {
    "vicreg_symmetric": "VICReg (Symmetric)",
    "clip_infonce": "CLIP / InfoNCE",
    "comm_iclr2025": "CoMM (ICLR 2025)",
    "factorcl_neurips2023": "FactorCL (NeurIPS 2023)",
    "dsn_neurips2016": "DSN (NeurIPS 2016)",
    "ungated_linear_split": "Ungated Linear Split",
    "lossy_jepa_v2_unlabeled": "LossyMultimodalJEPA (Unlabeled)",
    "lossy_jepa_v2_train_calib": "LossyMultimodalJEPA (Train-Calib)",
}


def evaluate_dataset_seed(
    xa_raw: torch.Tensor,
    xb_raw: torch.Tensor,
    xa_next_raw: torch.Tensor,
    xb_next_raw: torch.Tensor,
    xa_occ_raw: torch.Tensor,
    blk_tokens: torch.Tensor,
    pose: torch.Tensor,
    f_ext: torch.Tensor,
    f_grav_only: torch.Tensor,
    free_air_mask: torch.Tensor,
    tr_mask: torch.Tensor,
    te_mask: torch.Tensor,
    seed: int,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    mu_a, proj_a = _pca_proj(xa_raw[tr_mask], k=64)
    xa = (xa_raw - mu_a) @ proj_a
    xa_nxt = (xa_next_raw - mu_a) @ proj_a
    xa_occ = (xa_occ_raw - mu_a) @ proj_a
    xa_blk = (blk_tokens - mu_a) @ proj_a
    sa = xa[tr_mask].std(0, keepdim=True).clamp_min(0.05)
    xa, xa_nxt, xa_occ, xa_blk = xa / sa, xa_nxt / sa, xa_occ / sa, xa_blk / sa

    mb, sb = xb_raw[tr_mask].mean(0, keepdim=True), xb_raw[tr_mask].std(0, keepdim=True).clamp_min(0.05)
    xb, xb_nxt = (xb_raw - mb) / sb, (xb_next_raw - mb) / sb

    d_sh, d_pa, d_pb = 6, 6, 6
    d_view = d_sh + d_pa
    n_tr, n_te = int(tr_mask.sum().item()), int(te_mask.sum().item())

    gen = torch.Generator(device=device).manual_seed(seed * 313 + 7)
    u_tr = torch.rand(n_tr, generator=gen, device=device)
    da_tr, db_tr = u_tr < 0.12, (u_tr >= 0.12) & (u_tr < 0.22)
    ga_tr, gb_tr = (~da_tr).float(), (~db_tr).float()
    bidx_tr = torch.randint(0, xa_blk.size(0), (n_tr,), generator=gen, device=device)
    xa_tr = torch.where(da_tr.unsqueeze(-1), xa_blk[bidx_tr], xa[tr_mask])
    xb_tr_clean = xb[tr_mask]
    xb_tr_zeroed = torch.where(db_tr.unsqueeze(-1), torch.zeros_like(xb_tr_clean), xb_tr_clean)
    cm_tr = free_air_mask[tr_mask].float()

    u_te = torch.rand(n_te, generator=gen, device=device)
    da_te, db_te = u_te < 0.20, (u_te >= 0.20) & (u_te < 0.40)
    ga_te, gb_te = (~da_te).float(), (~db_te).float()
    bidx_te = torch.randint(0, xa_blk.size(0), (n_te,), generator=gen, device=device)
    xa_te_drop = torch.where(da_te.unsqueeze(-1), xa_blk[bidx_te], xa[te_mask])
    xb_te_drop_zero = torch.where(db_te.unsqueeze(-1), torch.zeros_like(xb[te_mask]), xb[te_mask])
    xb_te_drop_nan = torch.where(db_te.unsqueeze(-1), torch.full_like(xb[te_mask], float("nan")), xb[te_mask])

    xan_tr, xbn_tr = xa_nxt[tr_mask], xb_nxt[tr_mask]
    bsz = 256
    n_epochs = 45 if n_tr > 2000 else 85

    seed_out: dict[str, dict[str, Any]] = {}
    for mkey in METHODS:
        torch.manual_seed(seed)
        enc_a = _make_encoder(xa.size(1), d_view).to(device)
        enc_b = _make_encoder(xb.size(1), d_view).to(device)
        head_a = nn.Linear(d_view, xa.size(1)).to(device)
        head_b = nn.Linear(d_view, xb.size(1)).to(device)
        comm_fuse = _make_encoder(d_view * 2, d_view).to(device) if mkey == "comm_iclr2025" else None

        params = [*enc_a.parameters(), *enc_b.parameters(), *head_a.parameters(), *head_b.parameters()]
        if comm_fuse is not None:
            params += list(comm_fuse.parameters())

        loss_mod = (
            LossyMultimodalJEPALoss(
                shared_dim=d_sh, priv_dim_a=d_pa, priv_dim_b=d_pb, huber_clip=2.2, gather_distributed=False
            ).to(device)
            if mkey.startswith("lossy_jepa_v2_")
            else None
        )

        opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=1e-4)
        for _ in range(n_epochs):
            perm = torch.randperm(n_tr, device=device)
            for mb_idx in perm.split(bsz):
                if mb_idx.numel() < 32:
                    continue
                nb = mb_idx.numel()
                opt.zero_grad()
                xa_b, xb_bz, xb_bc = xa_tr[mb_idx], xb_tr_zeroed[mb_idx], xb_tr_clean[mb_idx]
                xan_b, xbn_b = xan_tr[mb_idx], xbn_tr[mb_idx]
                ga_b, gb_b = ga_tr[mb_idx], gb_tr[mb_idx]
                za, zb = enc_a(xa_b), enc_b(xb_bz)

                if mkey == "vicreg_symmetric":
                    loss = 12.0 * F.mse_loss(za, zb) + _vcreg(za) + _vcreg(zb)
                elif mkey == "clip_infonce":
                    loss = _infonce(za, zb)
                elif mkey == "comm_iclr2025":
                    assert comm_fuse is not None
                    za2, zb2 = enc_a(xan_b), enc_b(xbn_b)
                    zj1 = comm_fuse(torch.cat((za, zb), -1))
                    zj2 = comm_fuse(torch.cat((za2, zb2), -1))
                    zoa = comm_fuse(torch.cat((za, torch.zeros_like(zb)), -1))
                    zob = comm_fuse(torch.cat((torch.zeros_like(za), zb), -1))
                    loss = _infonce(zj1, zj2) + 0.5 * (_infonce(zj1, zoa) + _infonce(zj1, zob))
                elif mkey == "factorcl_neurips2023":
                    za2, zb2 = enc_a(xan_b), enc_b(xbn_b)
                    sh_a, pa, sh_b, pb = za[:, :d_sh], za[:, d_sh:], zb[:, :d_sh], zb[:, d_sh:]
                    ca = ((sh_a - sh_a.mean(0)).T @ (pa - pa.mean(0)) / nb).square().mean()
                    cb = ((sh_b - sh_b.mean(0)).T @ (pb - pb.mean(0)) / nb).square().mean()
                    rec_f = F.mse_loss(head_a(torch.cat((sh_a.detach(), pa), -1)), xa_b) + F.mse_loss(
                        head_b(torch.cat((sh_b.detach(), pb), -1)), xb_bz
                    )
                    loss = (
                        _infonce(sh_a, sh_b)
                        + 0.5 * (_infonce(pa, za2[:, d_sh:]) + _infonce(pb, zb2[:, d_sh:]))
                        + 8.0 * (ca + cb)
                        + 2.0 * rec_f
                    )
                elif mkey == "dsn_neurips2016":
                    sh_a, pa, sh_b, pb = za[:, :d_sh], za[:, d_sh:], zb[:, :d_sh], zb[:, d_sh:]
                    zsh = 0.5 * (sh_a + sh_b)
                    orth = (sh_a.T @ pa / nb).square().mean() + (sh_b.T @ pb / nb).square().mean()
                    rec = F.mse_loss(head_a(torch.cat((zsh.detach(), pa), -1)), xa_b) + F.mse_loss(
                        head_b(torch.cat((zsh.detach(), pb), -1)), xb_bz
                    )
                    loss = 10.0 * F.mse_loss(sh_a, sh_b) + 12.0 * orth + 6.0 * rec + 0.2 * (_vcreg(zsh) + _vcreg(pb))
                elif mkey == "ungated_linear_split":
                    sh_a, pa, sh_b, pb = za[:, :d_sh], za[:, d_sh:], zb[:, :d_sh], zb[:, d_sh:]
                    zsh = 0.5 * (sh_a + sh_b)
                    sh_c = zsh - zsh.mean(0, keepdim=True)
                    orth = ((sh_c.T @ (pa - pa.mean(0, keepdim=True))) / nb).square().mean() + (
                        (sh_c.T @ (pb - pb.mean(0, keepdim=True))) / nb
                    ).square().mean()
                    rec = F.mse_loss(head_a(torch.cat((zsh.detach(), pa), -1)), xa_b) + F.mse_loss(
                        head_b(torch.cat((zsh.detach(), pb), -1)), xb_bz
                    )
                    loss = 10.0 * F.mse_loss(sh_a, sh_b) + 6.0 * orth + _vcreg(zsh) + _vcreg(pa) + _vcreg(pb) + 6.0 * rec
                else:
                    assert loss_mod is not None
                    zb_in = torch.where(gb_b.unsqueeze(-1) > 0, zb, torch.full_like(zb, float("nan")))
                    cm_arg = cm_tr[mb_idx] if mkey == "lossy_jepa_v2_train_calib" else None
                    out_mm = loss_mod(za, zb_in, gate_a=ga_b, gate_b=gb_b, calib_mask_b=cm_arg, return_latents=True)
                    assert isinstance(out_mm, tuple)
                    l_mm, zsh, zpa, zpb = out_mm
                    rec_a = (ga_b.unsqueeze(-1) * (head_a(torch.cat((zsh.detach(), zpa), -1)) - xa_b).square()).sum() / (
                        ga_b.sum() * xa_b.size(1)
                    ).clamp_min(1.0)
                    rec_b = (gb_b.unsqueeze(-1) * (head_b(torch.cat((zsh.detach(), zpb), -1)) - xb_bc).square()).sum() / (
                        gb_b.sum() * xb_bc.size(1)
                    ).clamp_min(1.0)
                    loss = l_mm + 6.0 * (rec_a + rec_b)

                loss.backward()
                opt.step()

        enc_a.eval()
        enc_b.eval()
        if loss_mod is not None:
            loss_mod.eval()
        if comm_fuse is not None:
            comm_fuse.eval()

        with torch.no_grad():
            def extract(xa_i: torch.Tensor, xb_i: torch.Tensor, ga_i=None, gb_i=None):
                za_i, zb_i = enc_a(xa_i), enc_b(xb_i)
                n = za_i.size(0)
                gau = torch.ones((n, 1), device=device) if ga_i is None else ga_i.reshape(n, 1)
                gbu = torch.ones((n, 1), device=device) if gb_i is None else gb_i.reshape(n, 1)
                if loss_mod is not None:
                    # Strictly ZERO calib_mask at evaluation time!
                    out_e = loss_mod(za_i, zb_i, gate_a=gau, gate_b=gbu, return_latents=True)
                    assert isinstance(out_e, tuple)
                    return out_e[1], out_e[3]
                if mkey == "comm_iclr2025":
                    assert comm_fuse is not None
                    zf = comm_fuse(torch.cat((za_i, zb_i), -1))
                    return zf[:, :d_sh], zf[:, d_sh:]
                return 0.5 * (za_i[:, :d_sh] + zb_i[:, :d_sh]), zb_i[:, d_sh:]

            sh_tr, pb_tr = extract(xa[tr_mask], xb[tr_mask])
            sh_te, pb_te = extract(xa[te_mask], xb[te_mask])
            sh_drop, _ = extract(xa_te_drop, xb_te_drop_zero, ga_te, gb_te)
            sh_nan, pb_nan = extract(xa_te_drop, xb_te_drop_nan, ga_te, gb_te)
            nan_safe = bool(torch.isfinite(sh_nan).all().item() and torch.isfinite(pb_nan).all().item())
            sh_occ, _ = extract(xa_occ[te_mask], xb[te_mask])

            # Verify B=1 single-sample pointwise parity on our loss!
            if loss_mod is not None:
                sh_b1, pb_b1 = extract(xa[te_mask][:1], xb[te_mask][:1])
                b1_err = float((pb_te[:1] - pb_b1).abs().max().item())
            else:
                b1_err = 0.0

            air_tr, air_te = tr_mask & free_air_mask, te_mask & free_air_mask
            _, pb_air_tr = extract(xa[air_tr], xb[air_tr])
            _, pb_air_te = extract(xa[air_te], xb[air_te])

            seed_out[mkey] = {
                "pose_r2": round(_r2_probe(sh_tr, pose[tr_mask], sh_te, pose[te_mask]), 4),
                "dropout40_pose_r2": round(_r2_probe(sh_tr, pose[tr_mask], sh_drop, pose[te_mask]), 4),
                "occluded_pose_r2": round(_r2_probe(sh_tr, pose[tr_mask], sh_occ, pose[te_mask]), 4),
                "ext_wrench_r2": round(_r2_probe(pb_tr, f_ext[tr_mask], pb_te, f_ext[te_mask]), 4),
                "free_air_grav_leak_r2": round(_r2_probe(pb_air_tr, f_grav_only[air_tr], pb_air_te, f_grav_only[air_te]), 4),
                "dead_bus_nan_safe": nan_safe,
                "b1_max_diff": round(b1_err, 8),
            }
    return seed_out


def summarize_5seed(per_seed: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    metrics = ("pose_r2", "dropout40_pose_r2", "occluded_pose_r2", "ext_wrench_r2", "free_air_grav_leak_r2")
    agg: dict[str, Any] = {}
    for mkey in METHODS:
        agg[mkey] = {}
        for met in metrics:
            vals = [float(per_seed[str(s)][mkey][met]) for s in SEEDS]
            arr = np.asarray(vals, dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std(ddof=1))
            ci95 = float(T_CRIT_DF4_95 * std / math.sqrt(len(SEEDS)))
            agg[mkey][met] = {"mean": round(mean, 4), "std": round(std, 4), "ci95_t": round(ci95, 4)}
        agg[mkey]["dead_bus_nan_safe_pct"] = round(
            100.0 * sum(1.0 for s in SEEDS if per_seed[str(s)][mkey]["dead_bus_nan_safe"]) / len(SEEDS), 1
        )

    # Paired Student-t (df=4) contrasts: unlabeled LossyMultimodalJEPALoss minus each comparator
    paired: dict[str, Any] = {}
    ref = "lossy_jepa_v2_unlabeled"
    for comp in METHODS:
        if comp == ref:
            continue
        paired[f"{ref}_minus_{comp}"] = {}
        for met in metrics:
            diffs = np.asarray(
                [float(per_seed[str(s)][ref][met]) - float(per_seed[str(s)][comp][met]) for s in SEEDS],
                dtype=np.float64,
            )
            mean = float(diffs.mean())
            std = float(diffs.std(ddof=1))
            half = float(T_CRIT_DF4_95 * std / math.sqrt(len(SEEDS)))
            paired[f"{ref}_minus_{comp}"][met] = {
                "mean_diff": round(mean, 4),
                "ci95_low": round(mean - half, 4),
                "ci95_high": round(mean + half, 4),
            }
    return {"methods": agg, "paired_vs_unlabeled": paired}


def render_figure(summary: dict[str, Any], out_paths: list[Path]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), dpi=180)
    ds_keys = [("kuka", "Real Stanford Kuka IIWA (Vision + 50x 6-Axis F/T)"), ("iamlab", "Real CMU Franka Panda (Dual-Cam + 6D Wrench)")]
    plot_methods = [
        "vicreg_symmetric",
        "comm_iclr2025",
        "factorcl_neurips2023",
        "dsn_neurips2016",
        "ungated_linear_split",
        "lossy_jepa_v2_unlabeled",
        "lossy_jepa_v2_train_calib",
    ]
    short_names = [
        "VICReg",
        "CoMM\n'25",
        "FactorCL\n'23",
        "DSN\n'16",
        "Linear\nSplit",
        "Ours v2\n(Unlab.)",
        "Ours v2\n(Tr-Cal)",
    ]
    colors = ["#94a3b8", "#a855f7", "#f59e0b", "#ef4444", "#64748b", "#0ea5e9", "#10b981"]

    cols = [
        ("dropout40_pose_r2", "40% Dropout Pose $R^2$ ($\\uparrow$)"),
        ("ext_wrench_r2", "External Contact Wrench $R^2$ ($\\uparrow$)"),
        ("free_air_grav_leak_r2", "Free-Air Kinematic Leak $R^2$ ($\\downarrow$)"),
    ]

    for r, (dkey, dtitle) in enumerate(ds_keys):
        mdata = summary[dkey]["methods"]
        for c, (met, mtitle) in enumerate(cols):
            ax = axes[r, c]
            means = [max(-0.35, float(mdata[m][met]["mean"])) for m in plot_methods]
            stds = [float(mdata[m][met]["std"]) for m in plot_methods]
            x = np.arange(len(plot_methods))
            bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, edgecolor="#1e293b", linewidth=0.7)
            ax.axhline(0.0, color="#334155", linewidth=0.8, linestyle="--")
            ax.set_xticks(x)
            ax.set_xticklabels(short_names, fontsize=7.5)
            ax.set_ylim(-0.58, 1.26)
            ax.set_title(f"{dtitle.split('(')[0].strip()}: {mtitle}", fontsize=9.2, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            for b_rect, m_key, std_val in zip(bars, plot_methods, stds):
                raw_val = float(mdata[m_key][met]["mean"])
                bh = float(b_rect.get_height())
                if raw_val >= 0.0:
                    ypos = max(0.0, bh) + std_val + 0.03
                    va = "bottom"
                else:
                    ypos = min(0.0, bh) - std_val - 0.03
                    va = "top"
                ax.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    ypos,
                    f"{raw_val:.2f}",
                    ha="center",
                    va=va,
                    fontsize=7.2,
                )

    fig.suptitle(
        "Direct 5-Seed Real-Hardware Open X-Embodiment Evaluation of Compact LossyMultimodalJEPALoss (Zero Eval Labels)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=180)
    plt.close(fig)


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_path = REPO_ROOT / "results" / "v040_checkpoints" / "_cache_v040_oxe_kuka32_iamlab24_dinov2_s14.pt"
    cache = torch.load(cache_path, map_location=device, weights_only=False)
    blk = cache["dino_blackout_templates"].float()

    k = cache["kuka"]
    tr_k, te_k = (k["ep"] % 4) != 3, (k["ep"] % 4) == 3

    f = cache["iamlab"]
    idx_f = torch.where(f["ep"][:-1] == f["ep"][1:])[0]
    ep_f = f["ep"][idx_f]
    tr_f, te_f = (ep_f % 4) != 3, (ep_f % 4) == 3
    kin_f = torch.cat((f["bus_raw"][idx_f, :14].float(), f["pose"][idx_f].float()), -1)
    air_fit_f = tr_f & f["pre_air"][idx_f]
    f_g0 = _ridge_pred(kin_f, _ridge_fit(kin_f[air_fit_f], f["wrench6"][idx_f][air_fit_f].float(), lam=0.10))
    f_ext_franka = f["wrench6"][idx_f].float() - f_g0

    kuka_seeds: dict[str, dict[str, dict[str, Any]]] = {}
    iam_seeds: dict[str, dict[str, dict[str, Any]]] = {}

    for s in SEEDS:
        ts = time.perf_counter()
        kuka_seeds[str(s)] = evaluate_dataset_seed(
            k["feat_a_t"].float(),
            k["bus_raw_t"].float(),
            k["feat_a_n"].float(),
            k["bus_raw_n"].float(),
            k["feat_a_occ_t"].float(),
            blk,
            k["pose"].float(),
            k["wrench6"].float(),
            k["bus_raw_t"][:, :14].float(),
            k["is_free_air"],
            tr_k,
            te_k,
            s,
            device,
        )
        iam_seeds[str(s)] = evaluate_dataset_seed(
            f["feat_main"][idx_f].float(),
            f["bus_raw"][idx_f].float(),
            f["feat_main"][idx_f + 1].float(),
            f["bus_raw"][idx_f + 1].float(),
            f["feat_wrist"][idx_f].float(),
            blk,
            f["pose"][idx_f].float(),
            f_ext_franka,
            f_g0,
            f["pre_air"][idx_f],
            tr_f,
            te_f,
            s,
            device,
        )
        print(
            f"[Seed {s}] done in {time.perf_counter() - ts:.1f}s | "
            f"Kuka Unlab F_ext={kuka_seeds[str(s)]['lossy_jepa_v2_unlabeled']['ext_wrench_r2']:.4f} "
            f"(VICReg={kuka_seeds[str(s)]['vicreg_symmetric']['ext_wrench_r2']:.4f}) | "
            f"Franka Unlab F_ext={iam_seeds[str(s)]['lossy_jepa_v2_unlabeled']['ext_wrench_r2']:.4f} "
            f"(VICReg={iam_seeds[str(s)]['vicreg_symmetric']['ext_wrench_r2']:.4f})",
            flush=True,
        )

    kuka_sum = summarize_5seed(kuka_seeds)
    iam_sum = summarize_5seed(iam_seeds)

    payload = {
        "package": "jepa-lossy-multimodal",
        "version": "0.6.0",
        "experiment": "v060_oxe_compact_loss_benchmark",
        "loss_class": "jepa_lossy_multimodal.LossyMultimodalJEPALoss",
        "protocol": {
            "eval_calib_mask_used": False,
            "episode_holdout": "ep % 4 != 3 train, ep % 4 == 3 test (zero episode overlap)",
            "seeds": list(SEEDS),
            "latent_budget_per_view": {"shared_dim": 6, "priv_dim": 6, "total_per_view": 12},
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "kuka": {**kuka_sum, "per_seed": kuka_seeds},
        "iamlab": {**iam_sum, "per_seed": iam_seeds},
    }

    out_json = REPO_ROOT / "results" / "v060_oxe_loss_benchmark_5seed.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fig_paths = [
        REPO_ROOT / "paper" / "figures" / "v060_oxe_loss_benchmark_summary.png",
        REPO_ROOT / "docs" / "assets" / "v060_oxe_loss_benchmark_summary.png",
    ]
    render_figure(payload, fig_paths)
    print(f"Saved 5-seed OXE benchmark JSON -> {out_json}")
    for m in METHODS:
        km = kuka_sum["methods"][m]
        im = iam_sum["methods"][m]
        print(
            f"  {METHOD_LABELS[m]:<32} | Kuka: DropPose={km['dropout40_pose_r2']['mean']:.4f}, "
            f"F_ext={km['ext_wrench_r2']['mean']:.4f}, Leak={km['free_air_grav_leak_r2']['mean']:.4f} | "
            f"Franka: DropPose={im['dropout40_pose_r2']['mean']:.4f}, "
            f"F_ext={im['ext_wrench_r2']['mean']:.4f}, Leak={im['free_air_grav_leak_r2']['mean']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
