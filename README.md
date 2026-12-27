# jepa-lossy-multimodal

[![Open Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/lossy_multimodal_jepa_quickstart.ipynb)
[![Open 5-Seed DINOv2-B/14 Runner In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx_pro_dinov2_b14_killgate.ipynb)

`jepa-lossy-multimodal` (`v0.2.0`) is a standalone PyTorch package for multimodal Joint-Embedding Predictive Architectures operating under asymmetric sensor blackouts, telemetry packet drops, and partial observability.

## Why this package exists

In October 2026, Balestriero and LeCun (`arXiv:2610.39302`) proved that symmetric cross-modal JEPA alignment collapses any physical state that only one sensor can observe. When an overhead camera sees workspace geometry and a wrist sensor measures six-axis contact wrench, forcing the two embeddings to match erases contact force from the representation.

Keeping two separate unimodal JEPAs side by side avoids force erasure on clean frames, yet fails when either sensor drops out. Zeroing a dropped sensor removes half of the linear readout weight on shared three-dimensional arm pose and shifts force predictions to the training-set average. Standard linear `Cov = 0` split baselines fail for a third reason: curved pose-dependent gravity loads such as `cos(q)` and `q^2` remain nonlinearly entangled inside the force embedding even when linear cross-covariance equals zero.

`jepa-lossy-multimodal` separates two sensor streams into three parts:

1. `z_shared` holds physical coordinates observed by both sensors and fuses them through live sensor-health gates and cross-modal translators.
2. `z_priv_a` and `z_priv_b` hold sensor-specific signals after projecting out a bounded polynomial and trigonometric basis of detached `z_shared`, combined with off-diagonal quadratic-skewness whitening, pose-excluded bidirectional Koopman predictors, and Hilbert-Schmidt Independence Criterion regularization. In `v0.2.0`, passing `calib_mask_b` fits the nonlinear basis subtraction strictly on free-air calibration frames so tabletop height-coupled external contact loads are preserved in full while curved wrist gravity is removed across all frames.
3. `LossyMultimodalBeliefFusion` maintains causal one-step action-conditioned beliefs during multi-frame camera blackouts and telemetry packet drops while blocking dead-frame corruption with exact zero leakage.

This repository is completely standalone and leaves `jepa-gramreg` (`v1.9.0`) and `lerobot_policy_jepa_gramreg` (`v0.9.0`) untouched.

## Five-seed tournament results (`v0.2.0` `DINOv2-B/14` + free-air calibration)

All four methods ran across five random seeds (`11, 23, 37, 53, 71`) using frozen `DINOv2-B/14` (`vit_base_patch14_dinov2.lvd142m`) spatial patch tokens, `MuJoCo 4.2.0`, `robosuite 1.4.1`, and an identical `D = 24` total latent budget.

![Five-seed tournament summary](docs/assets/g4_rtx3090_killgate_summary.png)

| Metric | Cross-Modal JEPA | Unaligned `[z_A, z_B]` | InfoNCE + Linear Split | `LossyMultimodalGramLoss` (`v0.1.0` `DINOv2-S/14`) | `LossyMultimodalGramLoss` (`v0.2.0` `DINOv2-B/14` + free-air calib) |
|---|---|---|---|---|---|
| Gate 1: 6-axis external contact wrench `R^2` | `-0.1931 +- 0.0057` | `0.8479 +- 0.0218` | `0.8972 +- 0.0125` | `0.7355 +- 0.0402` | `0.8631 +- 0.0270` |
| Gate 2: Closed-loop Wipe and Door under 40% dropout | `0.00% +- 0.00%` | `36.67% +- 9.50%` | `43.33% +- 9.13%` | `71.67% +- 15.14%` | `60.00% +- 12.36%` |
| Wipe hidden-height force-band scrub under 40% dropout | `0.00% +- 0.00%` | `73.33% +- 19.00%` | `76.67% +- 19.00%` | `83.33% +- 11.79%` | `70.00% +- 18.26%` |
| Door randomized-handle open or locked release under 40% dropout | `0.00% +- 0.00%` | `0.00% +- 0.00%` | `10.00% +- 9.13%` | `60.00% +- 19.00%` | `50.00% +- 20.41%` |
| Gate 3: 40% camera-blackout private drift | `49.49% +- 6.51%` | `0.00% +- 0.00%` | `11.92% +- 5.02%` | `3.72% +- 0.90%` | `1.51% +- 0.28%` |
| Free-air curved pose leak into `z_priv_b` | `0.0000 +- 0.0000` | `0.2711 +- 0.0255` | `0.3172 +- 0.0183` | `0.1741 +- 0.0552` | `0.0000 +- 0.0000` |
| Suite A: Pure-vision two-camera 40% dropout control `R^2` | `-0.0093 +- 0.0544` | `0.4647 +- 0.0425` | `0.4033 +- 0.0629` | `0.5871 +- 0.0300` | `0.5467 +- 0.0340` |
| Suite A: Wrist-private aperture and hinge `R^2` | `-0.0066 +- 0.0064` | `0.3187 +- 0.0480` | `0.3535 +- 0.0421` | `0.3353 +- 0.0624` | `0.4252 +- 0.0323` |

### High Council kill-gate verdict (`v0.2.0`)

- Gate 1 passed and exceeded the `0.80` stretch goal. Six-axis gravity-subtracted contact wrench `R^2` rose from `0.7355` in `v0.1.0` to `0.8631 +- 0.0270` in `v0.2.0`, with every individual seed above `0.8219`, while Cross-Modal JEPA collapsed to `-0.1931` and held-out free-air pose-gravity contamination dropped to `0.0000` across all five seeds.
- Gate 2 passed. Live closed-loop `MuJoCo 4.2.0` control under 40% asymmetric sensor dropout reached `60.00%`, beating Unaligned `[z_A, z_B]` at `36.67%` by `+23.33` percentage points and beating Cross-Modal JEPA at `0.00%` by `+60.00` percentage points against a `+10.0` percentage-point requirement.
- Gate 3 passed. Private memory drift under 40% camera blackouts dropped to `1.51% +- 0.28%`, well below the `5.0%` ceiling, while `InfoNCE + Linear Split` failed at `11.92%` and Cross-Modal JEPA failed at `49.49%`.

## Formal and empirical scope

| Claim | Verification layer | Scope boundary |
|---|---|---|
| Symmetric cross-modal alignment collapses unshared private force risk, curved `q^2 - 1` loads cheat linear `Cov = 0`, conditional residualization recovers private force, shared cross-imputation beats unaligned dropout zeroing, and gated fusion has exact zero dead-frame sensitivity | Lean `4.36.0` kernel proof in `lean/LossyMultimodalProof.lean` audited by `scripts/verify_lean_zero_sorry.py` with `0 sorry`, `0 native_decide`, and `0` custom axioms | Proved over discrete algebraic witnesses and exact quadratic risk models rather than continuous non-convex neural network training trajectories |
| Dead-frame zero leakage, curved `cos(q)` and `q^2` gravity stripping, free-air calibration preservation of tabletop contact force, `B = 0` and mixed-dtype gradient safety, and `B = 1` NaN or Inf online belief coasting | Eight `pytest` unit and property tests in `tests/test_lossy_multimodal.py` | Finite-sample PyTorch tensor execution on CPU and CUDA |
| Closed-loop robotics control under 40% asymmetric dropout and pure-vision two-camera dropout control | Five-seed RTX 3090 tournament in `benchmarks/run_g4_rtx3090_killgate.py` on frozen `DINOv2-B/14` and `MuJoCo 4.2.0` | Validated on simulated Panda `Wipe` and `Door` tasks rather than physical robot hardware |

## Quickstart usage

```python
import torch
from jepa_lossy_multimodal import (
    LossyMultimodalBeliefFusion,
    LossyMultimodalGramLoss,
    compute_sensor_health_gate,
)

loss_fn = LossyMultimodalGramLoss(
    shared_dim=6,
    priv_dim_a=9,
    priv_dim_b=9,
    action_dim=7,
)

rgb_t = torch.rand(32, 3, 84, 84)
ft_t = torch.randn(32, 20)
is_free_air_t = (torch.arange(32) < 8).float()

gate_a_t = compute_sensor_health_gate(rgb_t, is_image=True)
gate_b_t = compute_sensor_health_gate(ft_t, is_image=False)

raw_a_t = torch.randn(32, 15, requires_grad=True)
raw_b_t = torch.randn(32, 15, requires_grad=True)
raw_a_next = torch.randn(32, 15)
raw_b_next = torch.randn(32, 15)
action_t = torch.randn(32, 7)

out = loss_fn(
    raw_a_t,
    raw_b_t,
    raw_a_next,
    raw_b_next,
    action_t,
    gate_a_t=gate_a_t,
    gate_b_t=gate_b_t,
    calib_mask_b_t=is_free_air_t,
)
out.loss.backward()

loss_fn.eval()
tracker = LossyMultimodalBeliefFusion(loss_fn)
z_online = tracker.step(
    raw_a_t[:1],
    raw_b_t[:1],
    gate_a=torch.zeros(1),
    gate_b=torch.ones(1),
)
```

## Reproducing tests, proofs, notebooks, and benchmarks

```powershell
# 1. Eight unit and property tests
python -m pytest tests/test_lossy_multimodal.py -v

# 2. Lean 4.36.0 zero-sorry formal proof audit
python scripts/verify_lean_zero_sorry.py

# 3. Full five-seed DINOv2-B/14 + free-air calibration MuJoCo 4.2.0 tournament
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_base_patch14_dinov2.lvd142m --seeds 11 23 37 53 71
```
