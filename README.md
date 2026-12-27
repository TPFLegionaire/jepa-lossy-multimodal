# jepa-lossy-multimodal

[![Open Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/lossy_multimodal_jepa_quickstart.ipynb)
[![Open 2x2 Factorial Runner In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx_pro_dinov2_b14_killgate.ipynb)

`jepa-lossy-multimodal` `v0.2.0` is a standalone PyTorch package for multimodal Joint-Embedding Predictive Architectures operating under asymmetric sensor blackouts, telemetry packet drops, and partial observability.

## Why this package exists

In October 2026, Balestriero and LeCun reported in `arXiv:2610.39302` that symmetric cross-modal JEPA alignment collapses any physical state that only one sensor can observe. When an overhead camera sees workspace geometry and a wrist sensor measures six-axis contact wrench, forcing the two embeddings to match erases contact force from the representation.

Keeping two separate unimodal JEPAs side by side avoids force erasure on clean frames, yet fails when either sensor drops out. Zeroing a dropped sensor removes half of the linear readout weight on shared three-dimensional arm pose and shifts force predictions to the training-set average. Standard linear `Cov = 0` split baselines fail for a third reason: curved pose-dependent gravity loads such as `cos(q)` and `q^2` remain nonlinearly entangled inside the force embedding even when linear cross-covariance equals zero.

`jepa-lossy-multimodal` separates two sensor streams into three parts:

1. `z_shared` holds physical coordinates observed by both sensors and fuses them through live sensor-health gates and cross-modal translators.
2. `z_priv_a` and `z_priv_b` hold sensor-specific signals after projecting out a bounded polynomial and trigonometric basis of detached `z_shared`, combined with off-diagonal quadratic-skewness whitening, pose-excluded bidirectional Koopman predictors, and Hilbert-Schmidt Independence Criterion regularization. In `v0.2.0`, passing `calib_mask_b` fits the nonlinear basis subtraction strictly on free-air calibration frames so tabletop height-coupled external contact loads remain intact while curved wrist gravity is removed across all frames.
3. `LossyMultimodalBeliefFusion` maintains causal one-step action-conditioned beliefs during multi-frame camera blackouts and telemetry packet drops while blocking dead-frame corruption with exact zero leakage.

This repository is completely standalone and leaves `jepa-gramreg` `v1.9.0` and `lerobot_policy_jepa_gramreg` `v0.9.0` untouched.

## Two-by-two factorial ablation: free-air calibration vs. DINOv2 backbone scale

To separate the causal effect of free-air calibration via `calib_mask_b` from doubling the vision encoder input dimension from `1,920` in `DINOv2-S/14` to `3,840` in `DINOv2-B/14`, all four configurations ran across five random seeds `11, 23, 37, 53, 71` for twenty five-seed runs in `MuJoCo 4.2.0` and `robosuite 1.4.1` at an identical `D = 24` latent budget.

![Two-by-two factorial ablation](docs/assets/g4_2x2_factorial_ablation.png)

| Factorial cell across 5 seeds | Kill-gate status | Gate 1: 6-axis contact wrench `R^2` | Gate 2: Closed-loop control at 40% dropout | Gate 3: 40% blackout private drift | Free-air gravity leak `R^2` | Suite A: Wrist-private latch `R^2` | Suite A: 2-cam 40% dropout `R^2` |
|---|---|---|---|---|---|---|---|
| `DINOv2-S/14` + free-air calib, Pareto winner | All 3 pass + `0.80` goal | `0.8938 +- 0.0211` | `70.00% +- 7.45%` | `1.33% +- 0.31%` | `0.0294 +- 0.0337` | `0.3353 +- 0.0624` | `0.5871 +- 0.0300` |
| `DINOv2-B/14` + free-air calib | All 3 pass + `0.80` goal | `0.8631 +- 0.0270` | `60.00% +- 12.36%` | `1.51% +- 0.28%` | `0.0000 +- 0.0000` | `0.4252 +- 0.0323` | `0.5467 +- 0.0340` |
| `DINOv2-B/14` unmasked | All 3 pass, below `0.80` | `0.7704 +- 0.0700` | `65.00% +- 10.87%` | `3.84% +- 1.30%` | `0.0127 +- 0.0140` | `0.4252 +- 0.0323` | `0.5467 +- 0.0340` |
| `DINOv2-S/14` unmasked, `v0.1.0` baseline | 2 of 3 pass, Gate 1 `0.736` | `0.7355 +- 0.0402` | `71.67% +- 15.14%` | `3.72% +- 0.90%` | `0.1741 +- 0.0552` | `0.3353 +- 0.0624` | `0.5871 +- 0.0300` |
| Main effect of `calib_mask_b` | Primary driver of Gate 1 and Gate 3 | `+0.1255` | `-3.33 pp` | `-2.36 pp` | `-0.0787` | `+0.0000` | `+0.0000` |
| Main effect of `S/14` to `B/14` | Aids close-up wrist detail, hurts 1k-frame control | `+0.0021` | `-8.33 pp` | `+0.15 pp` | `-0.0954` | `+0.0899` | `-0.0404` |

### Key findings from the factorial decomposition

- Free-air calibration drives almost the entire Kill-Gate 1 improvement. Enabling `calib_mask_b` adds `+0.1583` `R^2` on `DINOv2-S/14` and `+0.0927` `R^2` on `DINOv2-B/14`, for a `+0.1255` main effect, and removes the Seed 71 contact-force dip on both backbones by lifting `DINOv2-S/14` Seed 71 from `0.6781` to `0.8624` and `DINOv2-B/14` Seed 71 from `0.6524` to `0.8522`.
- Free-air calibration cuts 40% camera-blackout drift by 62 percent, dropping average drift from `3.78%` unmasked to `1.42%` calibrated across backbones.
- Doubling the vision input dimension from `1,920` in `DINOv2-S/14` to `3,840` in `DINOv2-B/14` contributes `+0.0021` net `R^2` on Kill-Gate 1. It raises fine-grained wrist-camera aperture and hinge `R^2` by `+0.0899`, yet reduces closed-loop Wipe and Door rollout success by `8.33` percentage points on one-thousand-frame training buffers due to wider first-layer encoder parameterization.
- `DINOv2-S/14` with free-air calibration is the Pareto winner on one-thousand-frame manipulation datasets, reaching `0.8938 +- 0.0211` on Kill-Gate 1, `70.00% +- 7.45%` on Kill-Gate 2 with `+40.00` percentage points over Unaligned `[z_A, z_B]` at `30.00%` and `+70.00` percentage points over Cross-Modal JEPA at `0.00%`, and `1.33% +- 0.31%` on Kill-Gate 3 while halving closed-loop seed variance relative to unmasked `v0.1.0`.

## Five-seed method comparison across baselines

The table below compares all four multimodal training methods at equal `D = 24` total latent dimension alongside both calibrated `v0.2.0` backbones.

![Five-seed tournament summary](docs/assets/g4_rtx3090_killgate_summary.png)

| Metric | Cross-Modal JEPA on `S/14` | Unaligned `[z_A, z_B]` on `S/14` | InfoNCE + Linear Split on `S/14` | `LossyMultimodalGramLoss` on `S/14` + free-air calib | `LossyMultimodalGramLoss` on `B/14` + free-air calib |
|---|---|---|---|---|---|
| Gate 1: 6-axis external contact wrench `R^2` | `-0.1387 +- 0.0024` | `0.8579 +- 0.0129` | `0.9383 +- 0.0068` | `0.8938 +- 0.0211` | `0.8631 +- 0.0270` |
| Gate 2: Closed-loop Wipe and Door under 40% dropout | `0.00% +- 0.00%` | `30.00% +- 11.18%` | `55.00% +- 12.64%` | `70.00% +- 7.45%` | `60.00% +- 12.36%` |
| Wipe hidden-height force-band scrub under 40% dropout | `0.00% +- 0.00%` | `60.00% +- 22.36%` | `86.67% +- 13.94%` | `73.33% +- 22.36%` | `70.00% +- 18.26%` |
| Door randomized-handle open or locked release under 40% dropout | `0.00% +- 0.00%` | `0.00% +- 0.00%` | `23.33% +- 22.36%` | `66.67% +- 11.79%` | `50.00% +- 20.41%` |
| Gate 3: 40% camera-blackout private drift | `57.39% +- 4.59%` | `0.00% +- 0.00%` | `6.12% +- 3.43%` | `1.33% +- 0.31%` | `1.51% +- 0.28%` |
| Free-air curved pose leak into `z_priv_b` | `0.0000 +- 0.0000` | `0.3554 +- 0.0671` | `0.3998 +- 0.0291` | `0.0294 +- 0.0337` | `0.0000 +- 0.0000` |
| Suite A: Pure-vision two-camera 40% dropout control `R^2` | `-0.0302 +- 0.0069` | `0.4732 +- 0.0243` | `0.4362 +- 0.0420` | `0.5871 +- 0.0300` | `0.5467 +- 0.0340` |
| Suite A: Wrist-private aperture and hinge `R^2` | `-0.0094 +- 0.0056` | `0.3204 +- 0.0558` | `0.3514 +- 0.0566` | `0.3353 +- 0.0624` | `0.4252 +- 0.0323` |

## Formal and empirical scope

| Claim | Verification layer | Scope boundary |
|---|---|---|
| Symmetric cross-modal alignment collapses unshared private force risk, curved `q^2 - 1` loads cheat linear `Cov = 0`, conditional residualization recovers private force, shared cross-imputation beats unaligned dropout zeroing, and gated fusion has exact zero dead-frame sensitivity | Lean `4.36.0` kernel proof in `lean/LossyMultimodalProof.lean` audited by `scripts/verify_lean_zero_sorry.py` with `0 sorry`, `0 native_decide`, and `0` custom axioms | Proved over discrete algebraic witnesses and exact quadratic risk models rather than continuous non-convex neural network training trajectories |
| Dead-frame zero leakage, curved `cos(q)` and `q^2` gravity stripping, free-air calibration preservation of tabletop contact force, `B = 0` and mixed-dtype gradient safety, and `B = 1` NaN or Inf online belief coasting | Eight `pytest` unit and property tests in `tests/test_lossy_multimodal.py` | Finite-sample PyTorch tensor execution on CPU and CUDA |
| Closed-loop robotics control under 40% asymmetric dropout, two-by-two backbone by calibration ablation, and pure-vision two-camera dropout control | Twenty five-seed RTX 3090 runs in `benchmarks/run_g4_rtx3090_killgate.py` on frozen `DINOv2-S/14`, `DINOv2-B/14`, and `MuJoCo 4.2.0` | Validated on simulated Panda `Wipe` and `Door` tasks rather than physical robot hardware |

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

## Reproducing tests, proofs, notebooks, and all four factorial cells

```powershell
# 1. Eight unit and property tests
python -m pytest tests/test_lossy_multimodal.py -v

# 2. Lean 4.36.0 zero-sorry formal proof audit
python scripts/verify_lean_zero_sorry.py

# 3. Pareto-optimal five-seed DINOv2-S/14 + free-air calibration run
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_small_patch14_dinov2.lvd142m --seeds 11 23 37 53 71 --out-json results/g4_rtx3090_killgate_v020_dinov2_s14_calib.json --out-fig docs/assets/g4_dinov2_s14_calib_summary.png

# 4. Five-seed DINOv2-B/14 + free-air calibration run
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_base_patch14_dinov2.lvd142m --seeds 11 23 37 53 71

# 5. Off-diagonal unmasked DINOv2-B/14 ablation cell
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_base_patch14_dinov2.lvd142m --disable-free-air-calibration --seeds 11 23 37 53 71 --out-json results/g4_rtx3090_killgate_v020_dinov2_b14_unmasked.json --out-fig docs/assets/g4_dinov2_b14_unmasked_summary.png
```
