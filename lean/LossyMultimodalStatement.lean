/-
  Formal Problem Statement: Lossy Asymmetric Multimodal JEPA Factorization (`jepa-lossy-multimodal` v0.1.0).
  Machine-checked in Lean 4.36.0 (`0 sorry`, `0 native_decide`, `0` custom axioms, `-DwarningAsError=true`).

  Formalizes four structural properties answering Balestriero & LeCun (Oct 2026, arXiv:2610.39302):
    (1) Symmetric cross-modal JEPA alignment forces modality-private contact-force collapse via the
        exact integer parallelogram identity, incurring strictly positive force-control regret.
    (2) Linear covariance orthogonality (`Cov = 0`) is strictly cheated by nonlinear pose-coupled
        gravity manifolds `g(q) = 3*q^2 - 2*L^2` across `{-L, 0, +L}`, whereas conditional-mean
        leakage residualization cancels arbitrary nonlinear pose leakage identically to `0` while
        preserving full external contact-force energy `2 * f^2 > 0`.
    (3) Under single-sensor dropout (`g_A = 0, g_B = 1`), trivial unaligned concatenation `[z_A, z_B]`
        incurs strictly positive shared-state control error `(k_s * s)^2 > 0`, whereas precision-gated
        intersection cross-imputation achieves exact `0` shared and private error.
    (4) Live sensor-health precision gating (`g_A = 0`) guarantees exact `0` sensitivity to arbitrary
        dead-frame / blackout corruptions `xi_A` in both shared consensus and private memory, reducing
        to the action-conditioned causal transition prior under simultaneous dual dropout (`g_A = g_B = 0`).
-/

namespace LossyMultimodalJEPA

/-- Twice the symmetric cross-modal alignment risk across paired opposite contact forces `(+f, -f)`
    sharing identical visual pose `zA`. -/
def TwiceSymmetricCrossModalRisk (zA zBPos zBNeg : Int) : Int :=
  2 * ((zA - zBPos) * (zA - zBPos) + (zA - zBNeg) * (zA - zBNeg))

/-- Squared force-control regret across opposite contact loads `(+f, -f)` when controller applies
    actions `(uPos, uNeg)` against optimal targets `(+kF * f, -kF * f)`. -/
def TwoForceControlRegretSq (uPos uNeg kF f : Int) : Int :=
  (uPos - kF * f) * (uPos - kF * f) + (uNeg - (-(kF * f))) * (uNeg - (-(kF * f)))

/-- Curved zero-mean pose-coupled gravity mode `g(q) = 3*q^2 - 2*L^2` evaluated on `{-L, 0, +L}`. -/
def CurvedPoseGravityMode (q L : Int) : Int :=
  3 * (q * q) - 2 * (L * L)

/-- Empirical 3-point sum of `CurvedPoseGravityMode` across `q in {-L, 0, +L}`. -/
def CurvedPoseGravitySum3 (L : Int) : Int :=
  CurvedPoseGravityMode (-L) L + CurvedPoseGravityMode 0 L + CurvedPoseGravityMode L L

/-- Empirical 3-point linear covariance numerator `sum_q q * g(q)` across `q in {-L, 0, +L}`. -/
def CurvedPoseLinearCov3 (L : Int) : Int :=
  (-L) * CurvedPoseGravityMode (-L) L + 0 * CurvedPoseGravityMode 0 L + L * CurvedPoseGravityMode L L

/-- Total squared pose-leakage energy of `CurvedPoseGravityMode` across `q in {-L, 0, +L}`. -/
def CurvedPoseEnergySq3 (L : Int) : Int :=
  let gNeg := CurvedPoseGravityMode (-L) L
  let gZero := CurvedPoseGravityMode 0 L
  let gPos := CurvedPoseGravityMode L L
  gNeg * gNeg + gZero * gZero + gPos * gPos

/-- Conditional-mean residualized private latent `rawPriv - leakHat` where `rawPriv = poseLeak + fExt`. -/
def ResidualizedPrivateLatent (poseLeak fExt leakHat : Int) : Int :=
  (poseLeak + fExt) - leakHat

/-- Denominator-cleared precision-gated shared intersection numerator:
    `gA * shA + (1 - gA) * gB * shAFromB + gB * shB + (1 - gB) * gA * shBFromA + tau0 * priorSh`. -/
def PrecisionSharedNumerator (gA gB tau0 shA shB shAFromB shBFromA priorSh : Int) : Int :=
  let effA := gA * shA + (1 - gA) * gB * shAFromB
  let effB := gB * shB + (1 - gB) * gA * shBFromA
  let wA := gA + (1 - gA) * gB
  let wB := gB + (1 - gB) * gA
  wA * effA + wB * effB + tau0 * priorSh

/-- Denominator corresponding to `PrecisionSharedNumerator` for boolean gates `gA, gB in {0, 1}`. -/
def PrecisionSharedDenominator (gA gB tau0 : Int) : Int :=
  let wA := gA + (1 - gA) * gB
  let wB := gB + (1 - gB) * gA
  wA + wB + tau0

/-- Precision-gated private latent with causal prior fallback when `gM = 0`. -/
def PrecisionGatedPrivate (gM cleanPriv priorPriv : Int) : Int :=
  gM * cleanPriv + (1 - gM) * priorPriv

/-- Trivial unaligned concatenation readout `kA * (gA * zA) + kB * (gB * zB)` when Camera A blacks out
    and its unaligned half carries weight `kA` on shared pose `s` while Sensor B only carries private `fB`
    on its separate unaligned coordinates (`kA != 0` needed for Camera-A shared axis). -/
def UnalignedConcatDropoutSqErr (gA kA s : Int) : Int :=
  let uPred := kA * (gA * s)
  let uStar := kA * s
  (uPred - uStar) * (uPred - uStar)

/-- Master formal verification predicate bundling all four properties. -/
def LossyMultimodalMasterSpec : Prop :=
  -- (1a) Parallelogram decomposition of symmetric cross-modal alignment risk
  (∀ zA zBPos zBNeg : Int,
    TwiceSymmetricCrossModalRisk zA zBPos zBNeg =
      (2 * zA - zBPos - zBNeg) * (2 * zA - zBPos - zBNeg) + (zBPos - zBNeg) * (zBPos - zBNeg)) ∧
  -- (1b) Zero symmetric cross-modal risk forces exact collapse `zBPos = zBNeg`, causing positive force regret
  (∀ zA zB kF f : Int,
    kF ≠ 0 → f ≠ 0 →
    0 < TwoForceControlRegretSq zB zB kF f ∧
    2 * ((kF * f) * (kF * f)) ≤ TwoForceControlRegretSq zA zA kF f) ∧
  -- (2a) Curved pose-coupled gravity cheats linear Cov = 0 while carrying strictly positive energy 6*L^4 > 0
  (∀ L : Int,
    L ≠ 0 →
    CurvedPoseGravitySum3 L = 0 ∧
    CurvedPoseLinearCov3 L = 0 ∧
    0 < CurvedPoseEnergySq3 L) ∧
  -- (2b) Conditional-mean leakage subtraction eliminates arbitrary nonlinear pose leakage identically while keeping 2*f^2 > 0
  (∀ poseLeak f : Int,
    f ≠ 0 →
    ResidualizedPrivateLatent poseLeak 0 poseLeak = 0 ∧
    ResidualizedPrivateLatent poseLeak f poseLeak = f ∧
    0 < (ResidualizedPrivateLatent poseLeak f poseLeak) * (ResidualizedPrivateLatent poseLeak f poseLeak) +
        (ResidualizedPrivateLatent poseLeak (-f) poseLeak) * (ResidualizedPrivateLatent poseLeak (-f) poseLeak)) ∧
  -- (3) Under Camera-A dropout (gA = 0, gB = 1), unaligned concat incurs positive shared-pose error whereas cross-imputation has 0 error
  (∀ kA s tau0 : Int,
    kA ≠ 0 → s ≠ 0 →
    0 < UnalignedConcatDropoutSqErr 0 kA s ∧
    PrecisionSharedNumerator 0 1 tau0 999 s s s s - PrecisionSharedDenominator 0 1 tau0 * s = 0) ∧
  -- (4) Exact blackout invariance (gA = 0) to arbitrary corruptions xi1, xi2 and dual-blackout causal prior permanence
  (∀ xi1 xi2 gB tau0 shB shAFromB shBFromA priorSh priorPrivA : Int,
    PrecisionSharedNumerator 0 gB tau0 xi1 shB shAFromB shBFromA priorSh =
      PrecisionSharedNumerator 0 gB tau0 xi2 shB shAFromB shBFromA priorSh ∧
    PrecisionGatedPrivate 0 xi1 priorPrivA = PrecisionGatedPrivate 0 xi2 priorPrivA ∧
    PrecisionSharedNumerator 0 0 tau0 xi1 xi2 shAFromB shBFromA priorSh = tau0 * priorSh)

/-- Symmetric integer Huber innovation clipper `clamp(nu, -c, +c)` for `0 ≤ c` (EXP-01A). -/
def HuberClip (nu c : Int) : Int :=
  if c < nu then c else if nu < -c then -c else nu

/-- Denominator-cleared (`2 * z_sh`) alive-frame (`gA = 1, gB = 1`) unclipped consensus (`v0.2.1`). -/
def AliveLinearSharedTwo (shA shB : Int) : Int :=
  shA + shB

/-- Denominator-cleared (`2 * z_sh`) alive-frame (`gA = 1, gB = 1`) cross-modal Huber-clipped consensus (`v0.3.0`). -/
def AliveHuberSharedTwo (shA shB c : Int) : Int :=
  (shB + HuberClip (shA - shB) c) + shB

/-- Post-grasp private force residual on top of `calib_mask_b` (`baseHat`) plus post-lift payload tare (`tareHat`) (EXP-01B). -/
def PayloadTaredPrivate (baseLeak payloadLeak fExt baseHat tareHat : Int) : Int :=
  (baseLeak + payloadLeak + fExt) - (baseHat + tareHat)

/-- Peak contact force after `nSub` unguarded inner ticks when a `20 Hz` outer command `uOuter` is held constant (EXP-01C). -/
def UnprotectedOuterPeakForce (f0 kappa nSub uOuter : Int) : Int :=
  f0 + kappa * nSub * uOuter

/-- Single `200 Hz` deterministic force-admittance inner guard force increment capped at `fMax` (EXP-01C). -/
def AdmittanceGuardedStepDelta (fNow fMax kappa uOuter : Int) : Int :=
  if fNow + kappa * uOuter ≤ fMax then kappa * uOuter else fMax - fNow

/-- Resulting contact force after one `200 Hz` deterministic force-admittance inner guard step (EXP-01C). -/
def AdmittanceGuardedNextForce (fNow fMax kappa uOuter : Int) : Int :=
  fNow + AdmittanceGuardedStepDelta fNow fMax kappa uOuter

/-- JEPA-predictive pre-contact velocity cap: preserves full free-space transit speed `uFree` outside
    predicted contact envelope `dBrake`, and decelerates to safe touchdown command `uTouch` inside
    `dPred < dBrake` so `1 ms` OOD initial collision impact cannot breach `fMax` while `F_0 = 0` (`v0.3.1`). -/
def PrecontactVelocityCap (dPred dBrake uFree uTouch : Int) : Int :=
  if dBrake ≤ dPred then uFree else uTouch

/-- First-millisecond collision force on initial touch from free air (`F_0 = 0`, prior to reactive feedback). -/
def FirstTouchImpactForce (kappaImpact uCmd : Int) : Int :=
  kappaImpact * uCmd

/-- Master formal verification predicate for `jepa-lossy-multimodal` v0.3.0/v0.3.1 upgrades (EXP-01A, EXP-01B, EXP-01C). -/
def LossyMultimodalV030MasterSpec : Prop :=
  -- (5a) EXP-01A: Exact zero clean-frame bias when cross-modal innovation lies inside `[-c, +c]`
  (∀ s delta c : Int,
    -c ≤ delta → delta ≤ c →
    AliveHuberSharedTwo (s + delta) s c = AliveLinearSharedTwo (s + delta) s) ∧
  -- (5b) EXP-01A: Uniformly bounded alive-frame self-occlusion error (`|2*z_sh - 2*s| ≤ c`) vs unbounded `v0.2.1` error
  (∀ s delta c : Int,
    0 ≤ c →
    -c ≤ AliveHuberSharedTwo (s + delta) s c - 2 * s ∧
    AliveHuberSharedTwo (s + delta) s c - 2 * s ≤ c ∧
    (c < delta → c * c < (AliveLinearSharedTwo (s + delta) s - 2 * s) * (AliveLinearSharedTwo (s + delta) s - 2 * s))) ∧
  -- (6) EXP-01B: Post-lift free-air payload tare strips unknown payload shift across persisted contact episodes,
  --     whereas empty-gripper `v0.2.1` incurs positive free-air bias and online contact taring erases contact force
  (∀ baseLeak payloadLeak fExt : Int,
    payloadLeak ≠ 0 → fExt ≠ 0 →
    let emptyCalAir := PayloadTaredPrivate baseLeak payloadLeak 0 baseLeak 0
    let tareHat := emptyCalAir
    let onlineContactTare := PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak 0
    0 < emptyCalAir * emptyCalAir ∧
    PayloadTaredPrivate baseLeak payloadLeak 0 baseLeak tareHat = 0 ∧
    PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat = fExt ∧
    0 < (PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat) *
        (PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat) ∧
    PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak onlineContactTare = 0) ∧
  -- (7) EXP-01C: Deterministic 200 Hz force-admittance inner guard guarantees `0 ≤ deltaF` and `F_next ≤ F_max`
  --     (including 2x OOD gain) plus forward progress below `F_max`, while 10 unguarded substeps violate `F_max`
  (∀ f0 fMax kappa uOuter : Int,
    f0 ≤ fMax → 0 < kappa → 0 < uOuter →
    0 ≤ AdmittanceGuardedStepDelta f0 fMax kappa uOuter ∧
    AdmittanceGuardedNextForce f0 fMax kappa uOuter ≤ fMax ∧
    AdmittanceGuardedNextForce f0 fMax (2 * kappa) uOuter ≤ fMax ∧
    (f0 + kappa * uOuter ≤ fMax →
      AdmittanceGuardedNextForce f0 fMax kappa uOuter = f0 + kappa * uOuter ∧
      f0 < AdmittanceGuardedNextForce f0 fMax kappa uOuter) ∧
    (fMax < f0 + (2 * kappa) * 10 * uOuter → fMax < UnprotectedOuterPeakForce f0 (2 * kappa) 10 uOuter)) ∧
  -- (8) v0.3.1 JEPA-Predictive Pre-Contact Velocity Cap: preserves full free-space speed `uFree` outside `dBrake`,
  --     eliminates `1 ms` `2x` OOD first-touch impact violations where reactive-only control (`F_0 = 0`) breaches `fMax`,
  --     and keeps subsequent `200 Hz` admittance-guarded contact steps strictly `≤ fMax`
  (∀ dPred dBrake kappa uFree uTouch fMax : Int,
    0 < kappa → 0 < uTouch → (2 * kappa) * uTouch ≤ fMax → fMax < (2 * kappa) * uFree →
    (dBrake ≤ dPred → PrecontactVelocityCap dPred dBrake uFree uTouch = uFree) ∧
    (dPred < dBrake →
      FirstTouchImpactForce (2 * kappa) (PrecontactVelocityCap dPred dBrake uFree uTouch) ≤ fMax ∧
      fMax < FirstTouchImpactForce (2 * kappa) uFree ∧
      AdmittanceGuardedNextForce
        (FirstTouchImpactForce (2 * kappa) (PrecontactVelocityCap dPred dBrake uFree uTouch))
        fMax (2 * kappa) uFree ≤ fMax))

/-- Twice the outer-step mean force across two inner substeps `(fEarly, fSpike)` (`stanford_kuka_multimodal` `(50, 6)`). -/
def TwiceSubstepMeanForce (fEarly fSpike : Int) : Int :=
  fEarly + fSpike

/-- Twice the outer-step worst-case substep peak force across `(fEarly, fSpike)` (`fEarly ≤ fSpike`). -/
def TwiceSubstepPeakForce (fEarly fSpike : Int) : Int :=
  if fEarly ≤ fSpike then 2 * fSpike else 2 * fEarly

/-- Reactive zero-order force-spike forecast from step `t` (`fHat = fNow`, no `predict_next()` rollout). -/
def ReactiveHoldNextForcePred (fNow : Int) : Int :=
  fNow

/-- Action-conditioned 1-step JEPA `predict_next(uCmd)` substep peak force forecast (`v0.4.0`). -/
def JepaPredictiveNextForcePred (fNow kappaImpact uCmd : Int) : Int :=
  fNow + kappaImpact * uCmd

/-- Master formal verification predicate for `jepa-lossy-multimodal` v0.4.0 Sim-to-Real Open X-Embodiment sensor proof:
    (9a) Substep Averaging Blindness (`stanford_kuka_multimodal` `(50, 6)`): whenever `fEarly < fSpike` and
         `fEarly + fSpike ≤ 2 * fMax < 2 * fSpike`, outer-averaged force satisfies `2 * fMean ≤ 2 * fMax`
         while hiding an inner-substep violation `2 * fMax < 2 * fPeak`.
    (9b) 1-Step `predict_next()` Spike Anticipation vs. Reactive Hold: on a free-air-to-rim transition (`fNow = 0`,
         `fTrigger < kappaImpact * uFree`), reactive `F_t` hold incurs strictly positive squared forecast error
         `(kappaImpact * uFree)^2 > 0` and misses `fTrigger`, whereas `JepaPredictiveNextForcePred` achieves `0`
         forecast error, crosses `fTrigger` 1 step before impact, and triggers `PrecontactVelocityCap` so actual
         first-touch impact stays `≤ fMax`.
    (9c) Symmetric Cross-Modal JEPA Next-Step Spike Erasure: any 1-step forecast reading a collapsed representation
         `uPred` across jammed (`+fNext`) vs. clear (`0`) contact outcomes incurs strictly positive squared forecast
         error `(uPred - fNext)^2 + uPred^2 > 0` whenever `fNext ≠ 0`. -/
def LossyMultimodalV040Sim2RealSpec : Prop :=
  -- (9a) Outer-step force averaging hides intra-frame `(50, 6)` substep violations above `fMax`
  (∀ fEarly fSpike fMax : Int,
    fEarly < fSpike →
    fEarly + fSpike ≤ 2 * fMax →
    2 * fMax < 2 * fSpike →
    TwiceSubstepMeanForce fEarly fSpike < TwiceSubstepPeakForce fEarly fSpike ∧
    TwiceSubstepMeanForce fEarly fSpike ≤ 2 * fMax ∧
    2 * fMax < TwiceSubstepPeakForce fEarly fSpike) ∧
  -- (9b) 1-step action-conditioned JEPA `predict_next()` anticipates free-air-to-contact spikes and enforces `≤ fMax`
  (∀ kappaImpact uFree uTouch fTrigger fMax : Int,
    0 < fTrigger →
    fTrigger < kappaImpact * uFree →
    kappaImpact * uTouch ≤ fMax →
    fMax < kappaImpact * uFree →
    let fTrueNext := kappaImpact * uFree
    let fReact := ReactiveHoldNextForcePred 0
    let fJepa := JepaPredictiveNextForcePred 0 kappaImpact uFree
    0 < (fReact - fTrueNext) * (fReact - fTrueNext) ∧
    fReact ≤ fTrigger ∧
    fJepa - fTrueNext = 0 ∧
    fTrigger < fJepa ∧
    FirstTouchImpactForce kappaImpact (if fTrigger < fJepa then uTouch else uFree) ≤ fMax) ∧
  -- (9c) Collapsed symmetric cross-modal JEPA latents incur strictly positive 1-step spike forecast error
  (∀ uPred fNext : Int,
    fNext ≠ 0 →
    0 < (uPred - fNext) * (uPred - fNext) + uPred * uPred)

/-- Denominator-cleared (`(wLive + wJepa) * fHat`) precision-gated residual spike forecast (`v0.5.0`):
    when `gB = 1`, fuses live-bus persistence + action-clearance innovation `fObs + deltaHat` (weight `wLive`)
    with pure-JEPA contact-boundary forecast `fJepa` (weight `wJepa`); when `gB = 0` (`bus_drop`), masks out
    `fObs` identically and reduces to `(wLive + wJepa) * fJepa`. -/
def PrecisionGatedResidualNumerator (gB wLive wJepa fObs deltaHat fJepa : Int) : Int :=
  gB * (wLive * (fObs + deltaHat) + wJepa * fJepa) + (1 - gB) * ((wLive + wJepa) * fJepa)

/-- Single-step positional + collar-interference cost for insertion funnel planning (`v0.5.0`):
    penalizes squared distance to bore `(0, 0)` with weight `wPos` plus lateral misalignment `x`
    multiplied by descent depth below `zCollar` (`z ≤ zCollar`, `0 ≤ x`) with weight `wCollar`. -/
def CollarFunnelStepCost (x z zCollar wPos wCollar : Int) : Int :=
  wPos * (x * x + z * z) + wCollar * x * (zCollar - z)

/-- Two-step cumulative horizon cost across `(x1, z1) -> (x2, z2)` for `LatentWorldModelMPPIPlanner` (`v0.5.0`). -/
def TwoStepCollarFunnelCost (x1 z1 x2 z2 zCollar wPos wCollar : Int) : Int :=
  CollarFunnelStepCost x1 z1 zCollar wPos wCollar + CollarFunnelStepCost x2 z2 zCollar wPos wCollar

/-- Master formal verification predicate for `jepa-lossy-multimodal` v0.5.0 precision-gated residual spike
    forecasting and multi-step collar-funnel latent world-model MPC:
    (10a) Dead-Bus Corruption Invariance (`gB = 0`): arbitrary corrupted/dropped wrist F/T values `xi1, xi2`
          have exact `0` influence on `PrecisionGatedResidualNumerator 0 ...`, which reduces identically to
          the pure JEPA world-model forecast `(wLive + wJepa) * fJepa`.
    (10b) Healthy-Bus (`gB = 1`) Residual Persistence + Innovation Dominance: when true next-step peak force
          is `fTrueNext = fBase + deltaImpact` (`fBase ≠ 0` active preload offset, `deltaImpact ≠ 0` upcoming
          action-induced impact), reactive `F_t` hold incurs positive error `deltaImpact^2 > 0`, pure compressed
          bottleneck forecast `fJepa = deltaImpact` incurs positive error `fBase^2 > 0`, live residual innovation
          `fBase + deltaImpact` achieves `0` error, and for all positive Kalman precisions `0 < wLive, 0 < wJepa`
          the precision-fused forecast strictly reduces squared error below the pure bottleneck forecast.
    (10c) Multi-Step (`H = 2`) Collar-Funnel MPC Strictly Dominates Myopic `H = 1` Descent: starting misaligned
          above a socket collar (`0 < x0`, `0 < zCollar`), staged `H = 2` XY-above-collar alignment followed by
          vertical bore insertion `(0, zCollar) -> (0, 0)` achieves strictly lower 2-step cost than both
          collar-arrested myopic plunge `(x0, zCollar) -> (x0, zCollar)` (for all `0 < wPos`) and soft premature
          collar descent `(x0, 0) -> (0, 0)` whenever `wPos * zCollar ≤ wCollar * x0`, with exact `0` terminal error. -/
def LossyMultimodalV050ResidualAndMpcSpec : Prop :=
  -- (10a) Exact zero sensitivity to dead/corrupted wrist force bus when `gB = 0`
  (∀ xi1 xi2 wLive wJepa deltaHat fJepa : Int,
    PrecisionGatedResidualNumerator 0 wLive wJepa xi1 deltaHat fJepa =
      PrecisionGatedResidualNumerator 0 wLive wJepa xi2 deltaHat fJepa ∧
    PrecisionGatedResidualNumerator 0 wLive wJepa xi1 deltaHat fJepa =
      (wLive + wJepa) * fJepa) ∧
  -- (10b) Healthy-bus (`gB = 1`) precision-gated residual forecast strictly beats pure bottleneck bias & reactive hold
  (∀ fBase deltaImpact wLive wJepa : Int,
    fBase ≠ 0 →
    deltaImpact ≠ 0 →
    0 < wLive →
    0 < wJepa →
    let fTrueNext := fBase + deltaImpact
    let errReact := ReactiveHoldNextForcePred fBase - fTrueNext
    let errPureScaled := (wLive + wJepa) * (deltaImpact - fTrueNext)
    let errFusedScaled := PrecisionGatedResidualNumerator 1 wLive wJepa fBase deltaImpact deltaImpact -
                          (wLive + wJepa) * fTrueNext
    0 < errReact * errReact ∧
    0 < (deltaImpact - fTrueNext) * (deltaImpact - fTrueNext) ∧
    (fBase + deltaImpact) - fTrueNext = 0 ∧
    errFusedScaled * errFusedScaled < errPureScaled * errPureScaled) ∧
  -- (10c) Multi-step (`H = 2`) collar-funnel staging strictly beats myopic `H = 1` collar plunge
  (∀ x0 zCollar wPos wCollar : Int,
    0 < x0 →
    0 < zCollar →
    0 < wPos →
    0 ≤ wCollar →
    let stagedCost := TwoStepCollarFunnelCost 0 zCollar 0 0 zCollar wPos wCollar
    let jammedMyopicCost := TwoStepCollarFunnelCost x0 zCollar x0 zCollar zCollar wPos wCollar
    let prematurePlungeCost := TwoStepCollarFunnelCost x0 0 0 0 zCollar wPos wCollar
    stagedCost < jammedMyopicCost ∧
    (wPos * zCollar ≤ wCollar * x0 → stagedCost < prematurePlungeCost))

end LossyMultimodalJEPA
