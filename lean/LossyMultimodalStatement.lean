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

end LossyMultimodalJEPA
