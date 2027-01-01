# jepa-lossy-multimodal

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25870856.svg)](https://doi.org/10.5281/zenodo.25870856)
[![Open Quickstart In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/lossy_multimodal_jepa_quickstart.ipynb)
[![Open 2x2 Factorial Runner In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx_pro_dinov2_b14_killgate.ipynb)
[![Open v0.3.1 RTX 6000 MuJoCo Runner In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx6000_v030_killgate.ipynb)
[![Open v0.4.0 OXE Real-Sensor Proof In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx6000_v040_sim2real_oxe.ipynb)
[![Open v0.5.0 Residual Spike & H=5 MPPI In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TPFLegionaire/jepa-lossy-multimodal/blob/main/notebooks/colab_rtx6000_v050_residual_spike_and_mppi.ipynb)

`jepa-lossy-multimodal` `v0.6.0` is a standalone pure-PyTorch package for multimodal Joint-Embedding Predictive Architectures operating under asymmetric sensor blackouts, alive-frame contact self-occlusion, unknown post-grasp payload shifts, high-rate sub-step contact-spike forecasting, and `<= 8 N` multi-step latent world-model MPPI + `200 Hz` force-admittance safety constraints. Validated across `1000 Hz` `MuJoCo 4.2.0` (`v0.3.1` to `v0.6.0`) and **real physical Kuka IIWA `(50, 6)` F/T and Franka Emika Panda `6D` wrench + wrist-camera trajectories** streamed from Open X-Embodiment (`gs://gresearch/robotics/...`), `v0.6.0` exports both the compact label-free SSL **`LossyMultimodalJEPALoss`** (with dataset-wide EMA Gramian sufficient statistics, `>95%` independent variance preservation at `shared_dim=64`, `batch_size=1` pointwise evaluation, symmetric manifold-center Huber outlier attenuation, and single-collective DDP synchronization) and the action-conditioned world-model **`LossyMultimodalGramLoss`**.

## Why this package exists

Separately trained unimodal JEPAs converge toward a shared representation under noiseless full observability (`Balestriero & LeCun, Oct 2026, arXiv:2610.39302`, which identifies lossy partial modalities as an open limitation), whereas joint symmetric cross-modal alignment objectives (`||z_A - z_B||_2^2`) erase modality-unique physical factors that only one sensor can observe (`FactorCL`, Liang et al., NeurIPS 2023; `CoMM`, Dufumier et al., ICLR 2025; `Theorem 1a`). When an overhead camera sees workspace geometry and a wrist sensor measures six-axis contact wrench, forcing the two embeddings to match erases contact force from the representation, while linear orthogonality in Domain Separation Networks (`DSN`, Bousmalis et al., NeurIPS 2016) lacks sensor-health gating and leaks curved kinematic gravity into private channels.

Keeping two separate unimodal JEPAs side by side avoids force erasure on clean frames, yet fails when either sensor drops out. Zeroing a dropped sensor removes half of the linear readout weight on shared three-dimensional arm pose and shifts force predictions to the training-set average. Standard linear `Cov = 0` split baselines fail for a third reason: curved pose-dependent gravity loads such as `cos(q)` and `q^2` remain nonlinearly entangled inside the force embedding even when linear cross-covariance equals zero.

`jepa-lossy-multimodal` separates two sensor streams into three parts:

1. `z_shared` holds physical coordinates observed by both sensors and fuses them through live sensor-health gates and cross-modal translators.
2. `z_priv_a` and `z_priv_b` hold sensor-specific signals after projecting out a bounded polynomial and trigonometric basis of detached `z_shared`, combined with off-diagonal quadratic-skewness whitening, pose-excluded bidirectional Koopman predictors, and Hilbert-Schmidt Independence Criterion regularization. In `v0.2.0`, passing `calib_mask_b` fits the nonlinear basis subtraction strictly on free-air calibration frames so tabletop height-coupled external contact loads remain intact while curved wrist gravity is removed across all frames.
3. `LossyMultimodalBeliefFusion` maintains causal one-step action-conditioned beliefs during multi-frame camera blackouts and telemetry packet drops while blocking dead-frame corruption with exact zero leakage. In `v0.3.0`–`v0.3.1`, it adds rotation-invariant cross-modal Huber innovation clipping (`clip_c`) against alive-frame 3D forearm/gripper self-occlusion (`gate_a == 1.0`), an elevation-safe zero-gradient 10-step post-lift free-air payload gravity tare (`tare_payload_b` / `tare_free_air_b=True`) using overdetermined isotropic/diagonal `W_0` mass-ratio scaling plus bounded `SO(3)` trigonometric residuals (`reset(clear_tare=False)`), and a 1-step world-model rollout helper (`predict_next`) for pre-contact clearance forecasting.
4. `ForceAdmittanceReflexGuard` pairs a `C^0` continuous JEPA-predictive pre-contact kinetic velocity cushion (`predicted_clearance_m`, `belief_uncertainty`, `eef_velocity`) above a passive Colgate-Hogan `200 Hz` `<= 8 N` force-admittance inner safety reflex (with mid-air D'Alembert payload inertial spike rejection bounded by `inertial_mask_cap_n` so camera-blackout belief lag can never mute real external contact) beneath the `20 Hz` multimodal belief loop for out-of-distribution mass and friction shifts (addressing the Ma 2026 `arXiv:2609.09597v2` preprint `<= 8 N` force-reflex regime).
5. `PrecisionGatedResidualSpikeForecaster` and `LatentWorldModelMPPIPlanner` (`v0.5.0`, key algebraic invariants proved in Lean `4.36.0` `Theorem 4`): anchor a hat-matrix LOOCV ridge action-clearance innovation on live wrist force `F_t` fused via inverse-variance Kalman precision `alpha_bus` with an out-of-fold `Softplus` JEPA contact-boundary head (falling back with exact `0.00e+00` `NaN` leakage when `gate_b == 0`), and roll `K = 64` batched GPU `H = 5` (`250 ms`) action candidates forward through `LossyMultimodalBeliefFusion.rollout_horizon` (or any generic upstream `dynamics_fn`) with equilibrium-preserving homogeneous 3D translational deconfounded shared dynamics (`fit_deconfounded_shared_increment`) to eliminate closed-loop demonstration collinearity sign inversion.

This repository is completely standalone (zero non-PyTorch runtime dependencies in `src/jepa_lossy_multimodal/{loss,world_model_planner,reflex}.py`, ready for upstream integration into `galilai-group/stable-pretraining` and `WayneJin0918/LatentLab`) and leaves `jepa-gramreg` `v1.9.0` and `lerobot_policy_jepa_gramreg` `v0.9.0` untouched.

## `v0.6.0` Direct Real-Hardware Evaluation of Compact `LossyMultimodalJEPALoss` vs. `DSN`, `FactorCL`, and `CoMM`

`v0.6.0` benchmarks the compact SSL `LossyMultimodalJEPALoss` directly across five seeds (`11, 23, 37, 53, 71`) on `32` real Stanford Kuka IIWA episodes (`78,400` 1000 Hz F/T substeps) and `24` real CMU Franka Panda episodes (`4,852` dual-camera + 6D wrench steps) under strict episode holdout (`ep % 4 == 3` test) and **zero evaluation calibration labels** (`benchmarks/run_v060_real_oxe_loss_benchmark.py`, `results/v060_oxe_loss_benchmark_5seed.json`):

![v0.6.0 direct real-hardware evaluation of compact LossyMultimodalJEPALoss](docs/assets/v060_oxe_loss_benchmark_summary.png)

- **Unlabeled (`calib_mask=None` in train and eval):** Ranks `#1` on 40%-dropout pose `R^2` (`0.8900 +- 0.0117` on Kuka; `0.7994 +- 0.0159` on Franka) and physical arm/wrist-camera occluded pose `R^2` (`0.7595 +- 0.0199` on Kuka; `0.4217 +- 0.0852` on Franka), maintains `100%` dead-bus `NaN` packet safety and `B = 1` single-sample inference parity (`<= 1.4e-6`), and recovers external contact wrench (`0.5116 +- 0.1728` on Kuka vs. `0.2396` `VICReg` and `0.0886` `CoMM`; `0.6981 +- 0.0358` on Franka vs. `0.0099` `VICReg` and `0.0500` `CoMM`) while cutting free-air kinematic leak from `0.8361` / `0.7534` (`DSN`) and `0.8198` / `0.7594` (`FactorCL`) down to `0.3104` / `0.0902`.
- **Train-only free-air calibration (`eval calib_mask=None`):** Lifts Kuka external wrench `R^2` to `0.8202 +- 0.0880` (`-0.2611` free-air leak), while honestly surfacing hover-only elevation over-extrapolation on Franka unseen payload grasps (`0.0369` free-air leak, `0.3770` full-episode wrench `R^2`), motivating unlabeled affine EMA residualization as the general SSL default paired with the 10-step post-lift payload tare (`EXP-02B`) after grasping unknown masses.

## `v0.5.0` Precision-Gated Residual Spike Forecasting & `H = 5` Latent World-Model MPPI (`EXP-02C` & `EXP-01C`)

`v0.5.0`–`v0.5.1` closes the final two empirical gaps across Open X-Embodiment real-sensor forecasting (`EXP-02C`) and `1000 Hz` `MuJoCo 4.2.0` `<= 8 N` OOD closed-loop control (`EXP-01C`) across all five seeds (`11, 23, 37, 53, 71`), backed by constructive Lean `4.36.0` `Theorem 4` (`theorem4_v050_gate_anchored_residual_and_horizon_mpc_verified`, `0 sorry`) and `25` `pytest` unit/property tests, accompanied by the camera-ready technical paper (`paper/jepa_lossy_multimodal_paper.pdf`, LaTeX source `paper/main.tex`, and arXiv bundle `paper/arxiv_submission.tar.gz`) plus `CITATION.cff` and `.zenodo.json` metadata.

![v0.5.0 EXP-02C real Kuka precision-gated residual spike forecaster](docs/assets/v050_oxe_exp02c_summary.png)
![v0.5.0 EXP-01C H=5 latent world-model MPPI + 200 Hz guard](docs/assets/v050_rtx6000_exp01c_summary.png)

| `v0.5.0` Experiment (`n = 5` seeds: `11, 23, 37, 53, 71`) | Mechanism introduced | Primary baselines pitted | Unedited 5-seed `v0.5.0` outcome & finding |
|---|---|---|---|
| `EXP-02C` (Real Kuka IIWA `(50, 6)` sub-step peg-insertion spike forecasting under `~60%` bursty faults + `NaN`-poisoned `bus_drop` test packets) | `PrecisionGatedResidualSpikeForecaster` (`Theorem 4 Parts 10a-10b`: hat-matrix LOOCV ridge innovation anchored on live `F_t` + out-of-fold `Softplus` JEPA boundary head fused by `alpha_bus`, exact `0.00e+00` `NaN` dropout leakage) | `Reactive F_t Hold`, `v0.4.0` Pure-Latent JEPA, `Unaligned [z_A, z_B]`, `Symmetric Cross-Modal JEPA`, `InfoNCE + Linear Split` | **#1 across all 6 methods on full-stream RMSE, Peak `R^2`, and Spike AUROC (`5/5` seeds):** Overall 1-step peak force RMSE drops to **`1.1397 +- 0.0579 N`** (`R^2 = 0.7995 +- 0.0201`, `0.7693 N` healthy-bus vs. `0.7258 N` zero-lag `Reactive`), beating `Reactive F_t Hold` (`1.1947 +- 0.0604 N`, `R^2 = 0.7797`), `v0.4.0` (`1.2828 +- 0.0807 N`), `Unaligned` (`1.4314 N`), `Symmetric JEPA` (`2.0574 N`), and `InfoNCE` (`2.7455 N`), while beating `Reactive F_t Hold` on `NaN` `bus_drop` bursts (**`1.8585 +- 0.1570 N`** vs. `2.0475 +- 0.1643 N`) and achieving **`0.9628 +- 0.0018` spike AUROC** (`5/5` seed win over both `Reactive` `0.9525` and `v0.4.0` `0.9582`; `4.52%` false-brake rate) |
| `EXP-01C` (`1000 Hz` `MuJoCo 4.2.0` Ma 2026 `<= 8 N` Force-Reflex Kill Gate across `Wipe`, `Door`, and `3D-Occluded Insertion`, `1x` ID + `2x` mass / `0.5x` friction OOD, zero oracle state) | `LatentWorldModelMPPIPlanner` (`H = 5, K = 64` over `rollout_horizon` + `fit_deconfounded_shared_increment` + `Theorem 4 Part 10c` collar-funnel staging) + unblinded `200 Hz` `ForceAdmittanceReflexGuard` (`inertial_mask_cap_n=2.4 N`) | `v0.3.1` 1-step JEPA + guard, `20 Hz` JEPA (`01A+B`) without guard, `InfoNCE + Linear Split` + guard, `Offline Visuotactile IQL` + guard, `Standalone 200 Hz Reactive` | **4 strict seed wins + 1 tie (`0` losses: `[41.7%, 33.3%, 66.7%, 50.0%, 41.7%]` vs. `v0.3.1`'s `[33.3%, 25.0%, 50.0%, 41.7%, 41.7%]`) & `96.67%` `<= 8 N` compliance (`0.0%` violations on 4/5 seeds):** Zero-spike `<= 8 N` task completion rises to **`46.67% +- 12.64%`** (`50.0%` ID / `43.3% +- 9.1%` OOD; `Door` **`90.0%`**, `Insertion` **`35.0%`** up to `75.0%`, `Wipe` **`15.0%`** up to `75.0%`) vs. **`38.33% +- 9.50%`** (`v0.3.1`), `15.00%` (`No Guard`), `11.67%` (`InfoNCE`), `1.67%` (`IQL`), and `0.00%` (`200 Hz`). Mean peak contact force drops to **`2.4455 +- 0.7851 N`** (`6.71 +- 3.99 N` max; **`3.33% +- 7.45%` `> 8 N` violations**, 3x lower than `v0.3.1`'s `10.00%` at `2.91 N` and `-93.3%` below unguarded `36.69 N`) |

## `v0.4.0` Open X-Embodiment Sim-to-Real Sensor Proof (`EXP-02A`, `EXP-02B`, `EXP-02C`)

`jepa_lossy_multimodal.oxe_stream` streams real hardware episodes directly from `gs://gresearch/robotics/...` following the `dataset2path` convention of `Open_X_Embodiment_Datasets.ipynb` (supporting both zero-TensorFlow concurrent HTTP `Range` TFRecord + Castagnoli `CRC-32C` verification and `tfds.builder_from_directory` with `tf.config.set_visible_devices([], "GPU")`), evaluated across five seeds (`11, 23, 37, 53, 71`) on **`32` real Kuka IIWA peg-in-hole insertion episodes (`1,568` outer steps = `78,400` real `(50, 6)` high-rate 6-axis F/T substeps)** from `stanford_kuka_multimodal_dataset_converted_externally_to_rlds` (Lee et al., ICRA 2019) and **`24` real Franka Emika Panda object pickup & hole-insertion episodes (`4,852` real dual-camera + `6D` wrench steps)** from `iamlab_cmu_pickup_insert_converted_externally_to_rlds` (Saxena, Sharma & Kroemer, CoRL 2023).

![EXP-02A real-camera alive-frame self-occlusion](docs/assets/v040_oxe_exp02a_summary.png)
![EXP-02B real Franka post-grasp payload tare](docs/assets/v040_oxe_exp02b_summary.png)
![EXP-02C real Kuka (50, 6) substep spike anticipation](docs/assets/v040_oxe_exp02c_summary.png)

| `v0.4.0` Real-Hardware Open X-Embodiment Experiment (`n = 5` seeds: `11, 23, 37, 53, 71`) | Real sensor streams & fault regime | Primary baselines pitted | Unedited 5-seed real-hardware outcome & finding |
|---|---|---|---|
| `EXP-02A`: Real-camera alive-frame cross-camera shift & self-occlusion at contact (`gate_a == 1.0` on `100.0%` of frames) | Unedited physical Franka `wrist_image` (`240x320`, cross-camera viewpoint/self-occlusion shift at contact) + real Kuka depth-foreground arm self-occlusion at peg contact | `v0.2.1` dead-frame-only gating (`clip_c=None`), heteroscedastic soft variance weighting | **Clean `5/5` seed win (non-overlapping 95% CIs):** Combined real-sensor pose `R^2 = 0.9090 +- 0.0235` vs. `0.7870 +- 0.0288` (`v0.2.1`) and `0.7768 +- 0.0268` (`Soft Variance`). On unedited physical Franka `wrist_image` frames, pose `R^2` jumps `+0.1991` (`0.9160 +- 0.0254` vs. `0.7169 +- 0.0451` `v0.2.1`), while real 6-axis wrench `R^2` holds at `0.8804 +- 0.0194` |
| `EXP-02B`: Real Franka `6D` wrench post-grasp unknown object shift across 5 non-recycled persisted episodes | Real `gripper_open: 1.0 -> 0.0` lifts across 3 disjoint 5-episode chains (`15` distinct real episodes, `1.4-4.0 N` free-air wrench shift, zero calibration-frame overlap) | `v0.2.1` empty-gripper `calib_mask_b`, gradient-clipped `Online SGD TTT` | **Clean `5/5` seed win against both `v0.2.1` & `Online SGD TTT`:** Unedited real post-lift free-air phantom force bias drops `34.1%` (`2.1427 +- 0.3258 N` vs. `3.2514 +- 0.1318 N` `v0.2.1` and `2.1899 +- 0.2232 N` `SGD TTT`). Loaded air+contact wrench RMSE drops `41.6%` to **`1.4148 +- 0.0924 N`** vs. `1.6715 +- 0.1526 N` (`SGD TTT`) and `2.4211 +- 0.0593 N` (`v0.2.1`; Episode-5 persisted `1.6301 N` vs. `1.8502 N` `SGD TTT`), keeping active contact wrench `R^2` strongly positive (**`+0.4280 +- 0.0593`**) where `SGD TTT` collapses negative (`-0.0706 +- 0.2644`) |
| `EXP-02C`: Real Kuka `(50, 6)` sub-step peg-insertion contact-spike anticipation (`Theorem 3`, `predict_next(coast_blend=False)`) | 1-step-ahead forecasting of real `(50, 6)` continuous F/T sub-step peaks (up to `11.09 N` intra-frame spikes) under held-out test-time `~60%` phase-spanning bursty faults (`24% bus_drop`, `18% cam_blackout`, `18% real_arm_occ`) | Reactive step-`t` `F_t` hold, `Symmetric Cross-Modal JEPA` (`arXiv:2610.39302`), `Unaligned [z_A, z_B]`, `InfoNCE + Linear Split` | **#1 overall 1-step spike AUROC (`0.9582 +- 0.0019`) & `5/5` seed win over all learned JEPA models:** Beats `InfoNCE + Linear Split` (`0.7779 +- 0.2028` AUROC, `2.7455 N` RMSE, `25.8%` reckless false braking), `Symmetric Cross-Modal JEPA` (`0.8150 +- 0.0271` AUROC, `2.0574 N` RMSE), and `Unaligned [z_A, z_B]` (`0.8923 +- 0.0178` AUROC, `1.4314 N` RMSE) with **`1.2828 +- 0.0807 N`** overall RMSE (`R^2 = 0.7457 +- 0.0327`, `4.97%` false-brake rate) and **`1.8572 +- 0.1768 N` contact-entry `bus_drop` RMSE** (beating blind-frozen `Reactive F_t Hold` at `2.0475 +- 0.1643 N` during F/T dropouts, while raw `F_t` autocorrelation keeps `1.1947 N` overall persistence RMSE across healthy-bus frames) |

## `v0.3.1` isolated-before-combined upgrades (`EXP-01A`, `EXP-01B`, `EXP-01C`)

All three mechanisms are implemented, formally proved in Lean `4.36.0` (`theorem2_v030_huber_tare_and_force_reflex_verified`, extended in `v0.3.1` with `Part 8` pre-contact JEPA velocity capping), verified by sixteen unit and property tests, and evaluated across five seeds (`11, 23, 37, 53, 71`) in `benchmarks/run_v030_colab_rtx6000_experiments.py` and the self-contained Colab RTX 6000 notebook `notebooks/colab_rtx6000_v030_killgate.ipynb` (`bfloat16` + `TF32` + `MUJOCO_GL=egl` + in-VRAM foveal `DINOv2-S/14` token preloading + atomic per-seed Drive resume).

![EXP-01A alive-frame Huber clipping](docs/assets/v030_rtx6000_exp01a_summary.png)
![EXP-01B post-lift payload gravity tare](docs/assets/v030_rtx6000_exp01b_summary.png)
![EXP-01C 200 Hz force-reflex OOD kill gate](docs/assets/v030_rtx6000_exp01c_summary.png)

### Live 5-seed `v0.3.1` `MuJoCo 4.2.0` + native 3D OpenGL occlusion + foveal `DINOv2-S/14` (`TF32 + bfloat16`) GPU evaluation

Executed end-to-end across seeds `11, 23, 37, 53, 71` (`15` atomic per-seed checkpoints on `NVIDIA GeForce RTX 3090`, `24.0 GB VRAM`, `benchmarks/run_v030_colab_rtx6000_experiments.py --experiment all`) on `Door`, `Wipe`, and `Occluded Insertion`:

| `v0.3.1` MuJoCo + 3D OpenGL Occlusion + `DINOv2-S/14` experiment (`n = 5` seeds: `11, 23, 37, 53, 71`) | Mechanism isolated | Primary baselines pitted | Unedited 5-seed `MuJoCo 4.2.0` + `DINOv2-S/14` outcome & finding |
|---|---|---|---|
| `EXP-01A`: Native 3D OpenGL wrist/forearm mesh self-occlusion at contact (`gate_a == 1.0` on `100%` of occluded frames) | Cross-modal Huber innovation clipping (`clip_c=1.65`) in `LossyMultimodalBeliefFusion.step()` | `v0.2.1` dead-frame-only gating (`clip_c=None`), heteroscedastic soft variance weighting | **Clean `5/5` seed win (non-overlapping 95% CIs):** 3D-occluded pose `R^2 = 0.9224 +- 0.0056` vs. `0.9010 +- 0.0060` (`v0.2.1`) and `0.9005 +- 0.0058` (soft variance); contact wrench `R^2 = 0.2575 +- 0.0060` vs. `0.2553 +- 0.0079`; clean unoccluded pose `R^2 = 0.8602 +- 0.0075` vs. `0.8593` |
| `EXP-01B`: Post-grasp unknown payload shift (`0.25-2.50 kg`) across 5 persisted air + `13-34 N` table-contact episodes | Elevation-safe zero-gradient 10-step post-lift payload tare (`W_0` mass-ratio scaling + bounded `SO(3)` trig residual) | `v0.2.1` empty-gripper `calib_mask_b`, gradient-clipped online SGD test-time training (TTT) | **Clean `5/5` seed win against both `v0.2.1` & `Online SGD TTT`:** Full-episode RMSE `3.5300 +- 0.2341 N` vs. `4.2890 +- 0.1574 N` (`Online SGD TTT`, which drifts `4.22 -> 4.41 N` across contact episodes) and `4.5769 +- 0.3286 N` (`v0.2.1`), eliminating `v0.3.0` Seed 23 hover-to-table extrapolation (`7.01 -> 3.67 N`) while cutting free-air bias `70.4%` (`1.9874 -> 0.5877 +- 0.2025 N` vs. `1.0446 N` TTT) with flat 5-episode persistence (`3.52 -> 3.53 N`) |
| `EXP-01C`: Ma 2026 (`arXiv:2609.09597v2` preprint) `<= 8 N` Force-Reflex OOD Kill Gate (`1x` ID + `2x` mass / `0.5x` friction OOD, `20 Hz / 200 Hz`) | `20 Hz` JEPA (`01A + 01B + predict_next()` pre-contact velocity cushion) + passive Colgate-Hogan `200 Hz` `<= 8 N` `ForceAdmittanceReflexGuard` | Standalone `200 Hz` reactive, offline visuotactile IQL + guard, `InfoNCE + Linear Split` + guard (believed clearance, zero oracle `eef_pos`), `20 Hz` outer-only without guard | **Beats all 4 baselines across 5 seeds (`-92.9%` peak force, `90.0%` `<= 8 N` trial compliance):** Mean peak contact force drops to **`2.8594 +- 0.5408 N`** (`10.0% +- 7.0%` `> 8 N` violations; `0.0%` violations on Seed 53 at `6.31 N` max) vs. `40.1560 +- 4.4752 N` (`20 Hz` no guard, `83.3%` violations) and `57.4381 +- 20.1063 N` (`InfoNCE + Guard`, `70.0%` violations). Strict zero-spike `<= 8 N` task win rate reaches **`35.0% +- 10.9%`** (`40.0%` ID / `30.0%` OOD) vs. **`10.0% +- 10.9%`** (`InfoNCE + Guard`, `6.7%` OOD), **`15.0% +- 10.9%`** (`20 Hz` no guard), **`1.7% +- 3.7%`** (`IQL + Guard`), and **`0.0%`** (`Standalone 200 Hz`) |

### Controlled PyTorch physics-surrogate mechanism verification (`n = 5` seeds: `11, 23, 37, 53, 71`)

| Isolated / combined `v0.3.0` experiment (`n = 5` seeds: `11, 23, 37, 53, 71`) | Mechanism isolated | Primary baselines pitted | 5-seed controlled verification outcome |
|---|---|---|---|
| `EXP-01A`: Alive-frame wrist/forearm self-occlusion at contact (`gate_a == 1.0`) | Cross-modal Huber innovation clipping (`clip_c=1.65`) in `LossyMultimodalBeliefFusion.step()` | `v0.2.1` dead-frame-only gating (`clip_c=None`), heteroscedastic soft variance weighting | Occluded pose `R^2 = 0.984 +- 0.009` vs. `-4.966 +- 0.210` (`v0.2.1`) and `-4.652 +- 0.672` (soft variance); contact wrench `R^2 = 0.947 +- 0.019` vs. `0.741 +- 0.044`; exact `0.00e+00` clean-frame distortion |
| `EXP-01B`: Post-grasp unknown payload shift (`0.25-2.50 kg`) across 5 persisted episodes | Zero-gradient 10-step post-lift free-air payload gravity tare on top of `calib_mask_b` | `v0.2.1` empty-gripper `calib_mask_b`, online SGD test-time training (TTT) | `2.50 kg` wrench RMSE drops `52.1%` (`1.385 N` vs. `2.893 N` empty-gripper and `3.472 N` TTT); Episode-5 persisted RMSE stays flat at `1.272 N` while online SGD TTT drifts to `4.042 N` |
| `EXP-01C`: Ma 2026 (`arXiv:2609.09597v2` preprint) `<= 8 N` Force-Reflex OOD Kill Gate (`1x` ID + `2x` mass / `0.5x` friction OOD) | `20 Hz` (`01A + 01B`) outer belief loop + `200 Hz` deterministic `<= 8 N` `ForceAdmittanceReflexGuard` | Standalone `200 Hz` reactive force control, offline visuotactile IQL + guard, `InfoNCE + Linear Split` + guard, `20 Hz` outer-only without guard | `100.0% +- 0.0%` ID and `93.3% +- 14.9%` OOD safe success (`<= 8.0 N` peak force, max `6.53 +- 0.55 N`, `0%` violations) vs. `0.0%` (`12.35 +- 2.84 N` violation) without `200 Hz` guard, `70.0%` standalone `200 Hz`, and `76.7%` IQL / InfoNCE + guard |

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
| Symmetric cross-modal alignment collapses unshared private force risk, curved `q^2 - 1` loads cheat linear `Cov = 0`, conditional residualization recovers private force, shared cross-imputation beats unaligned dropout zeroing, gated fusion has exact zero dead-frame sensitivity, Huber innovation clipping has zero inlier bias and bounded alive-frame occlusion error, post-lift free-air payload taring recovers contact force where online contact taring collapses it, the 200 Hz admittance guard enforces `F_next <= F_max` under `2x` OOD gain, outer-step `(50, 6)` force averaging hides inner-substep `> F_max` violations that 1-step action-conditioned `predict_next()` anticipates, precision-gated residual spike forecasting is immune to dead-bus corruption while beating both reactive persistence and bottleneck compression bias, and `H >= 2` collar-funnel world-model planning beats greedy `H = 1` collar plunge | Lean `4.36.0` kernel proofs (`theorem1`, `theorem2`, `theorem3`, and `theorem4`) in `lean/LossyMultimodalProof.lean` audited by `scripts/verify_lean_zero_sorry.py` with `0 sorry`, `0 native_decide`, and `0` custom axioms | Proved over discrete algebraic witnesses and exact quadratic/linear contact models rather than continuous non-convex neural network training trajectories |
| Dead-frame zero leakage, loud alive-gate `NaN` propagation, dataset-wide EMA Gramian sufficient-statistic variance preservation (`>95%` at `shared_dim=64`), `batch_size=1` pointwise evaluation parity, symmetric manifold-center Huber outlier attenuation, curved `cos(q)` and `q^2` gravity stripping, free-air calibration preservation of tabletop contact force, `B = 0` and mixed-dtype gradient safety, `B = 1` NaN or Inf online belief coasting, `EXP-01A` alive-frame Huber clipping, `EXP-01B` elevation-safe 10-step zero-gradient payload tare persistence across 5 episodes, `EXP-01C` JEPA `predict_next()` / `rollout_horizon` + `H = 5` `LatentWorldModelMPPIPlanner` + closed-loop collinearity deconfounding + `200 Hz <= 8 N` OOD reflex, `PrecisionGatedResidualSpikeForecaster` `NaN` dead-bus immunity and dominance, Castagnoli `CRC-32C` TFRecord + HTTP `200` `Range` fallback + `tfds` GPU-guarded Open X-Embodiment streaming, and atomic per-seed Drive checkpoint resume | Twenty-six `pytest` unit and property tests in `tests/test_lossy_multimodal.py` | Finite-sample PyTorch tensor execution on CPU and CUDA |
| Closed-loop robotics control under 40% asymmetric dropout and `<= 8 N` `2x`-mass / `0.5x`-friction OOD shifts (`1000 Hz` `MuJoCo 4.2.0`) plus offline Sim-to-Real physical sensor validation on `78,400` real Kuka IIWA `(50, 6)` F/T peg-insertion substeps and `4,852` real Franka Panda dual-camera + `6D` wrench pickup-and-insert steps | Five-seed RTX 3090 runs in `benchmarks/run_v050_colab_residual_spike_and_mppi_experiments.py`, `benchmarks/run_v040_colab_oxe_sim2real_experiments.py`, and `benchmarks/run_v030_colab_rtx6000_experiments.py` | Real-hardware Open X-Embodiment validation tests offline sensor fusion, payload taring, and 1-step `(50, 6)` precision-gated residual spike forecasting; live closed-loop `200 Hz` admittance braking remains validated in `1000 Hz` `MuJoCo 4.2.0` physics pending live robot cell deployment |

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
# 1. Twenty-five unit and property tests (v0.1.0 - v0.5.1 EXP-01A/B/C, precision-gated residual spike forecaster + state_dict buffer roundtrip, H=5 MPPI deconfounding, and OXE streaming)
python -m pytest tests/test_lossy_multimodal.py -v

# 2. Lean 4.36.0 zero-sorry formal proof audit (Theorems 1, 2, 3, and 4)
python scripts/verify_lean_zero_sorry.py

# 3. Colab RTX 6000 v0.5.0 Precision-Gated Residual Spike Forecaster + H=5 Latent World-Model MPPI 5-seed runner (EXP-02C + EXP-01C)
python benchmarks/run_v050_colab_residual_spike_and_mppi_experiments.py --experiment all --seeds 11 23 37 53 71

# 4. Colab RTX 6000 Open X-Embodiment Sim-to-Real Sensor Proof 5-seed runner (EXP-02A, EXP-02B, EXP-02C)
python benchmarks/run_v040_colab_oxe_sim2real_experiments.py --experiment all --seeds 11 23 37 53 71

# 4. Colab RTX 6000 isolated -> combined MuJoCo + in-VRAM DINOv2-S/14 5-seed runner (EXP-01A, EXP-01B, EXP-01C)
python benchmarks/run_v030_colab_rtx6000_experiments.py --experiment exp01a --seeds 11 23 37 53 71
python benchmarks/run_v030_colab_rtx6000_experiments.py --experiment exp01b --seeds 11 23 37 53 71
python benchmarks/run_v030_colab_rtx6000_experiments.py --experiment exp01c --seeds 11 23 37 53 71

# 4. Pareto-optimal v0.2.1 five-seed DINOv2-S/14 + free-air calibration run
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_small_patch14_dinov2.lvd142m --seeds 11 23 37 53 71 --out-json results/g4_rtx3090_killgate_v020_dinov2_s14_calib.json --out-fig docs/assets/g4_dinov2_s14_calib_summary.png

# 4. Five-seed DINOv2-B/14 + free-air calibration run
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_base_patch14_dinov2.lvd142m --seeds 11 23 37 53 71

# 5. Off-diagonal unmasked DINOv2-B/14 ablation cell
python benchmarks/run_g4_rtx3090_killgate.py --backbone vit_base_patch14_dinov2.lvd142m --disable-free-air-calibration --seeds 11 23 37 53 71 --out-json results/g4_rtx3090_killgate_v020_dinov2_b14_unmasked.json --out-fig docs/assets/g4_dinov2_b14_unmasked_summary.png
```

## Paper and citation (`v0.5.1`)

- **Published Zenodo Preprint DOI:** [`10.5281/zenodo.25870856`](https://doi.org/10.5281/zenodo.25870856)
- **Camera-ready technical paper (PDF):** [`paper/jepa_lossy_multimodal_paper.pdf`](paper/jepa_lossy_multimodal_paper.pdf)
- **arXiv LaTeX manuscript & bibliography:** [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib), and [`paper/arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)
- **Citation & Zenodo DOI metadata:** [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json)

```bibtex
@article{boissiere2027lossymultimodal,
  title={Intersection-Complement Multimodal {JEPA} Under Asymmetric Sensor Dropouts, Self-Occlusion, and Force Constraints},
  author={Boissiere, Manuel},
  journal={Zenodo Preprint},
  doi={10.5281/zenodo.25870856},
  url={https://doi.org/10.5281/zenodo.25870856},
  year={2027}
}
```
