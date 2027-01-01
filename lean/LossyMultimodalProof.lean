import LossyMultimodalStatement

namespace LossyMultimodalJEPA

private theorem sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  rcases Int.lt_trichotomy x 0 with hlt | heq | hgt
  · have hpos : 0 < -x := Int.neg_pos_of_neg hlt
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hpos hpos
    have heq2 : (-x) * (-x) = x * x := by
      rw [Int.neg_mul_neg]
    rw [← heq2]
    exact hmul
  · exact False.elim (hx heq)
  · exact Int.mul_pos hgt hgt

private theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.lt_trichotomy x 0 with hlt | heq | hgt
  · exact Int.le_of_lt (sq_pos_of_ne_zero x (Int.ne_of_lt hlt))
  · subst heq
    decide
  · exact Int.le_of_lt (Int.mul_pos hgt hgt)

private theorem parallelogram_int (u v : Int) :
    2 * (u * u + v * v) = (u + v) * (u + v) + (u - v) * (u - v) := by
  simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_comm v u]
  omega

theorem part1a_symmetric_parallelogram (zA zBPos zBNeg : Int) :
    TwiceSymmetricCrossModalRisk zA zBPos zBNeg =
      (2 * zA - zBPos - zBNeg) * (2 * zA - zBPos - zBNeg) + (zBPos - zBNeg) * (zBPos - zBNeg) := by
  unfold TwiceSymmetricCrossModalRisk
  have h1 := parallelogram_int (zA - zBPos) (zA - zBNeg)
  have hsum : (zA - zBPos) + (zA - zBNeg) = 2 * zA - zBPos - zBNeg := by omega
  have hdiff : (zA - zBPos) - (zA - zBNeg) = zBNeg - zBPos := by omega
  have hsq : (zBNeg - zBPos) * (zBNeg - zBPos) = (zBPos - zBNeg) * (zBPos - zBNeg) := by
    have hneg : zBNeg - zBPos = -(zBPos - zBNeg) := by omega
    rw [hneg, Int.neg_mul_neg]
  rw [h1, hsum, hdiff, hsq]

theorem part1b_collapsed_force_regret (u kF f : Int) (hk : kF ≠ 0) (hf : f ≠ 0) :
    2 * ((kF * f) * (kF * f)) ≤ TwoForceControlRegretSq u u kF f ∧
    0 < TwoForceControlRegretSq u u kF f := by
  unfold TwoForceControlRegretSq
  let t := kF * f
  change 2 * (t * t) ≤ (u - t) * (u - t) + (u - (-t)) * (u - (-t)) ∧
         0 < (u - t) * (u - t) + (u - (-t)) * (u - (-t))
  have hid : (u - t) * (u - t) + (u - (-t)) * (u - (-t)) = 2 * (u * u) + 2 * (t * t) := by
    have hplus : u - (-t) = u + t := by omega
    rw [hplus, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.add_mul, Int.mul_add, Int.mul_add]
    have hcomm : u * t = t * u := Int.mul_comm u t
    omega
  rw [hid]
  have hu2 : 0 ≤ u * u := sq_nonneg u
  have ht_ne : t ≠ 0 := Int.mul_ne_zero hk hf
  have ht2 : 0 < t * t := sq_pos_of_ne_zero t ht_ne
  constructor
  · omega
  · omega

theorem part2a_curved_pose_gravity_cheats_linear_cov (L : Int) (hL : L ≠ 0) :
    CurvedPoseGravitySum3 L = 0 ∧
    CurvedPoseLinearCov3 L = 0 ∧
    0 < CurvedPoseEnergySq3 L := by
  unfold CurvedPoseGravitySum3 CurvedPoseLinearCov3 CurvedPoseEnergySq3 CurvedPoseGravityMode
  have hnegSq : (-L) * (-L) = L * L := Int.neg_mul_neg L L
  have hzeroSq : (0 : Int) * 0 = 0 := by decide
  rw [hnegSq, hzeroSq]
  let s := L * L
  have hs_pos : 0 < s := sq_pos_of_ne_zero L hL
  have hsum : (3 * s - 2 * s) + (3 * 0 - 2 * s) + (3 * s - 2 * s) = 0 := by omega
  have hcov : (-L) * (3 * s - 2 * s) + 0 * (3 * 0 - 2 * s) + L * (3 * s - 2 * s) = 0 := by
    have hsub : 3 * s - 2 * s = s := by omega
    rw [hsub]
    have hnegMul : (-L) * s = -(L * s) := Int.neg_mul L s
    rw [hnegMul]
    omega
  have henergy :
      0 < (3 * s - 2 * s) * (3 * s - 2 * s) +
          (3 * 0 - 2 * s) * (3 * 0 - 2 * s) +
          (3 * s - 2 * s) * (3 * s - 2 * s) := by
    have hsub1 : 3 * s - 2 * s = s := by omega
    have hsub2 : 3 * 0 - 2 * s = -(2 * s) := by omega
    rw [hsub1, hsub2]
    have hs2 : 0 < s * s := Int.mul_pos hs_pos hs_pos
    have hmid : (-(2 * s)) * (-(2 * s)) = (2 * s) * (2 * s) := Int.neg_mul_neg (2 * s) (2 * s)
    rw [hmid]
    have h2s_pos : 0 < 2 * s := by omega
    have h4s2 : 0 < (2 * s) * (2 * s) := Int.mul_pos h2s_pos h2s_pos
    omega
  exact ⟨hsum, hcov, henergy⟩

theorem part2b_residualization_cancels_nonlinear_leakage (poseLeak f : Int) (hf : f ≠ 0) :
    ResidualizedPrivateLatent poseLeak 0 poseLeak = 0 ∧
    ResidualizedPrivateLatent poseLeak f poseLeak = f ∧
    0 < (ResidualizedPrivateLatent poseLeak f poseLeak) * (ResidualizedPrivateLatent poseLeak f poseLeak) +
        (ResidualizedPrivateLatent poseLeak (-f) poseLeak) * (ResidualizedPrivateLatent poseLeak (-f) poseLeak) := by
  unfold ResidualizedPrivateLatent
  have h0 : (poseLeak + 0) - poseLeak = 0 := by omega
  have h1 : (poseLeak + f) - poseLeak = f := by omega
  have h2 : (poseLeak + (-f)) - poseLeak = -f := by omega
  rw [h0, h1, h2]
  have hf2 : 0 < f * f := sq_pos_of_ne_zero f hf
  have hnf2 : (-f) * (-f) = f * f := Int.neg_mul_neg f f
  rw [hnf2]
  exact ⟨rfl, rfl, by omega⟩

theorem part3_beats_unaligned_concat_under_dropout (kA s tau0 : Int) (hk : kA ≠ 0) (hs : s ≠ 0) :
    0 < UnalignedConcatDropoutSqErr 0 kA s ∧
    PrecisionSharedNumerator 0 1 tau0 999 s s s s - PrecisionSharedDenominator 0 1 tau0 * s = 0 := by
  unfold UnalignedConcatDropoutSqErr PrecisionSharedNumerator PrecisionSharedDenominator
  have hks_ne : kA * s ≠ 0 := Int.mul_ne_zero hk hs
  have herr : (kA * (0 * s) - kA * s) * (kA * (0 * s) - kA * s) = (kA * s) * (kA * s) := by
    have hz : kA * (0 * s) - kA * s = -(kA * s) := by omega
    rw [hz, Int.neg_mul_neg]
  rw [herr]
  have hpos : 0 < (kA * s) * (kA * s) := sq_pos_of_ne_zero (kA * s) hks_ne
  have hcross :
      ((0 + (1 - 0) * 1) * (0 * 999 + (1 - 0) * 1 * s) +
       (1 + (1 - 1) * 0) * (1 * s + (1 - 1) * 0 * s) + tau0 * s) -
      ((0 + (1 - 0) * 1) + (1 + (1 - 1) * 0) + tau0) * s = 0 := by
    have hsimp1 : (0 + (1 - 0) * 1 : Int) = 1 := by decide
    have hsimp2 : (1 + (1 - 1) * 0 : Int) = 1 := by decide
    rw [hsimp1, hsimp2]
    have ha : (0 : Int) * 999 + (1 - 0) * 1 * s = s := by omega
    have hb : (1 : Int) * s + (1 - 1) * 0 * s = s := by omega
    rw [ha, hb, Int.add_mul]
    omega
  exact ⟨hpos, hcross⟩

theorem part4_exact_blackout_invariance
    (xi1 xi2 gB tau0 shB shAFromB shBFromA priorSh priorPrivA : Int) :
    PrecisionSharedNumerator 0 gB tau0 xi1 shB shAFromB shBFromA priorSh =
      PrecisionSharedNumerator 0 gB tau0 xi2 shB shAFromB shBFromA priorSh ∧
    PrecisionGatedPrivate 0 xi1 priorPrivA = PrecisionGatedPrivate 0 xi2 priorPrivA ∧
    PrecisionSharedNumerator 0 0 tau0 xi1 xi2 shAFromB shBFromA priorSh = tau0 * priorSh := by
  unfold PrecisionSharedNumerator PrecisionGatedPrivate
  simp only [Int.zero_mul, Int.zero_add, Int.sub_zero, Int.one_mul, Int.mul_zero, Int.add_zero, and_self]

/-- Master kernel-verified theorem for `jepa-lossy-multimodal` v0.1.0. -/
theorem theorem1_lossy_multimodal_intersection_complement_verified : LossyMultimodalMasterSpec := by
  unfold LossyMultimodalMasterSpec
  refine ⟨part1a_symmetric_parallelogram, ?_, part2a_curved_pose_gravity_cheats_linear_cov,
          part2b_residualization_cancels_nonlinear_leakage, part3_beats_unaligned_concat_under_dropout,
          part4_exact_blackout_invariance⟩
  intro zA zB kF f hk hf
  have hb := part1b_collapsed_force_regret zB kF f hk hf
  have ha := part1b_collapsed_force_regret zA kF f hk hf
  exact ⟨hb.2, ha.1⟩

theorem part5a_huber_inlier_identity (s delta c : Int) (hlo : -c ≤ delta) (hhi : delta ≤ c) :
    AliveHuberSharedTwo (s + delta) s c = AliveLinearSharedTwo (s + delta) s := by
  unfold AliveHuberSharedTwo AliveLinearSharedTwo HuberClip
  have hdiff : (s + delta) - s = delta := by omega
  rw [hdiff]
  split
  · omega
  · split
    · omega
    · omega

theorem part5b_huber_bounded_alive_occlusion (s delta c : Int) (hc : 0 ≤ c) :
    -c ≤ AliveHuberSharedTwo (s + delta) s c - 2 * s ∧
    AliveHuberSharedTwo (s + delta) s c - 2 * s ≤ c ∧
    (c < delta → c * c < (AliveLinearSharedTwo (s + delta) s - 2 * s) * (AliveLinearSharedTwo (s + delta) s - 2 * s)) := by
  have hbounds :
      -c ≤ AliveHuberSharedTwo (s + delta) s c - 2 * s ∧
      AliveHuberSharedTwo (s + delta) s c - 2 * s ≤ c := by
    unfold AliveHuberSharedTwo HuberClip
    have hdiff : (s + delta) - s = delta := by omega
    rw [hdiff]
    split
    · omega
    · split
      · omega
      · omega
  refine ⟨hbounds.1, hbounds.2, ?_⟩
  intro hgt
  unfold AliveLinearSharedTwo
  have hlin : ((s + delta) + s) - 2 * s = delta := by omega
  rw [hlin]
  have hpos1 : 0 < delta - c := by omega
  have hpos2 : 0 < delta + c := by omega
  have hprod : 0 < (delta - c) * (delta + c) := Int.mul_pos hpos1 hpos2
  have hdiffSq : (delta - c) * (delta + c) = delta * delta - c * c := by
    simp only [Int.sub_mul, Int.mul_add, Int.mul_comm c delta]
    omega
  omega

theorem part6_post_lift_payload_tare
    (baseLeak payloadLeak fExt : Int) (hp : payloadLeak ≠ 0) (hf : fExt ≠ 0) :
    let emptyCalAir := PayloadTaredPrivate baseLeak payloadLeak 0 baseLeak 0
    let tareHat := emptyCalAir
    let onlineContactTare := PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak 0
    0 < emptyCalAir * emptyCalAir ∧
    PayloadTaredPrivate baseLeak payloadLeak 0 baseLeak tareHat = 0 ∧
    PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat = fExt ∧
    0 < (PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat) *
        (PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak tareHat) ∧
    PayloadTaredPrivate baseLeak payloadLeak fExt baseLeak onlineContactTare = 0 := by
  dsimp only
  unfold PayloadTaredPrivate
  have hAir : (baseLeak + payloadLeak + 0) - (baseLeak + 0) = payloadLeak := by omega
  rw [hAir]
  have hAirZero : (baseLeak + payloadLeak + 0) - (baseLeak + payloadLeak) = 0 := by omega
  have hTaredExt : (baseLeak + payloadLeak + fExt) - (baseLeak + payloadLeak) = fExt := by omega
  have hOnlineCollapse :
      (baseLeak + payloadLeak + fExt) - (baseLeak + ((baseLeak + payloadLeak + fExt) - (baseLeak + 0))) = 0 := by
    omega
  rw [hAirZero, hTaredExt, hOnlineCollapse]
  have hp2 : 0 < payloadLeak * payloadLeak := sq_pos_of_ne_zero payloadLeak hp
  have hf2 : 0 < fExt * fExt := sq_pos_of_ne_zero fExt hf
  exact ⟨hp2, rfl, rfl, hf2, rfl⟩

theorem part7_force_admittance_inner_guard
    (f0 fMax kappa uOuter : Int) (hf0 : f0 ≤ fMax) (hk : 0 < kappa) (hu : 0 < uOuter) :
    0 ≤ AdmittanceGuardedStepDelta f0 fMax kappa uOuter ∧
    AdmittanceGuardedNextForce f0 fMax kappa uOuter ≤ fMax ∧
    AdmittanceGuardedNextForce f0 fMax (2 * kappa) uOuter ≤ fMax ∧
    (f0 + kappa * uOuter ≤ fMax →
      AdmittanceGuardedNextForce f0 fMax kappa uOuter = f0 + kappa * uOuter ∧
      f0 < AdmittanceGuardedNextForce f0 fMax kappa uOuter) ∧
    (fMax < f0 + (2 * kappa) * 10 * uOuter → fMax < UnprotectedOuterPeakForce f0 (2 * kappa) 10 uOuter) := by
  have hku : 0 < kappa * uOuter := Int.mul_pos hk hu
  have hdelta : 0 ≤ AdmittanceGuardedStepDelta f0 fMax kappa uOuter := by
    unfold AdmittanceGuardedStepDelta
    split
    · omega
    · exact Int.sub_nonneg_of_le hf0
  have hcap1 : AdmittanceGuardedNextForce f0 fMax kappa uOuter ≤ fMax := by
    unfold AdmittanceGuardedNextForce AdmittanceGuardedStepDelta
    split <;> omega
  have hcap2 : AdmittanceGuardedNextForce f0 fMax (2 * kappa) uOuter ≤ fMax := by
    unfold AdmittanceGuardedNextForce AdmittanceGuardedStepDelta
    split <;> omega
  have hpass :
      f0 + kappa * uOuter ≤ fMax →
      AdmittanceGuardedNextForce f0 fMax kappa uOuter = f0 + kappa * uOuter ∧
      f0 < AdmittanceGuardedNextForce f0 fMax kappa uOuter := by
    intro hle
    unfold AdmittanceGuardedNextForce AdmittanceGuardedStepDelta
    split
    · constructor <;> omega
    · omega
  have hviol :
      fMax < f0 + (2 * kappa) * 10 * uOuter → fMax < UnprotectedOuterPeakForce f0 (2 * kappa) 10 uOuter := by
    intro hgt
    unfold UnprotectedOuterPeakForce
    exact hgt
  exact ⟨hdelta, hcap1, hcap2, hpass, hviol⟩

theorem part8_jepa_predictive_precontact_and_admittance_guard
    (dPred dBrake kappa uFree uTouch fMax : Int)
    (_hk : 0 < kappa)
    (_hut : 0 < uTouch)
    (hsafe : (2 * kappa) * uTouch ≤ fMax)
    (hviol : fMax < (2 * kappa) * uFree) :
    (dBrake ≤ dPred → PrecontactVelocityCap dPred dBrake uFree uTouch = uFree) ∧
    (dPred < dBrake →
      FirstTouchImpactForce (2 * kappa) (PrecontactVelocityCap dPred dBrake uFree uTouch) ≤ fMax ∧
      fMax < FirstTouchImpactForce (2 * kappa) uFree ∧
      AdmittanceGuardedNextForce
        (FirstTouchImpactForce (2 * kappa) (PrecontactVelocityCap dPred dBrake uFree uTouch))
        fMax (2 * kappa) uFree ≤ fMax) := by
  constructor
  · intro hfar
    unfold PrecontactVelocityCap
    split
    · rfl
    · omega
  · intro hnear
    have hcap : PrecontactVelocityCap dPred dBrake uFree uTouch = uTouch := by
      unfold PrecontactVelocityCap
      split
      · omega
      · rfl
    rw [hcap]
    unfold FirstTouchImpactForce
    refine ⟨hsafe, hviol, ?_⟩
    unfold AdmittanceGuardedNextForce AdmittanceGuardedStepDelta
    split <;> omega

/-- Master kernel-verified theorem for `jepa-lossy-multimodal` v0.3.0/v0.3.1 (EXP-01A, EXP-01B, EXP-01C). -/
theorem theorem2_v030_huber_tare_and_force_reflex_verified : LossyMultimodalV030MasterSpec := by
  unfold LossyMultimodalV030MasterSpec
  exact ⟨part5a_huber_inlier_identity, part5b_huber_bounded_alive_occlusion,
         part6_post_lift_payload_tare, part7_force_admittance_inner_guard,
         part8_jepa_predictive_precontact_and_admittance_guard⟩

theorem part9a_substep_averaging_blindness
    (fEarly fSpike fMax : Int)
    (hlt : fEarly < fSpike)
    (hmean : fEarly + fSpike ≤ 2 * fMax)
    (hpeak : 2 * fMax < 2 * fSpike) :
    TwiceSubstepMeanForce fEarly fSpike < TwiceSubstepPeakForce fEarly fSpike ∧
    TwiceSubstepMeanForce fEarly fSpike ≤ 2 * fMax ∧
    2 * fMax < TwiceSubstepPeakForce fEarly fSpike := by
  unfold TwiceSubstepMeanForce TwiceSubstepPeakForce
  split
  · refine ⟨by omega, hmean, hpeak⟩
  · omega

theorem part9b_jepa_predict_next_anticipates_spike
    (kappaImpact uFree uTouch fTrigger fMax : Int)
    (htrig : 0 < fTrigger)
    (hcross : fTrigger < kappaImpact * uFree)
    (hsafe : kappaImpact * uTouch ≤ fMax)
    (_hviol : fMax < kappaImpact * uFree) :
    let fTrueNext := kappaImpact * uFree
    let fReact := ReactiveHoldNextForcePred 0
    let fJepa := JepaPredictiveNextForcePred 0 kappaImpact uFree
    0 < (fReact - fTrueNext) * (fReact - fTrueNext) ∧
    fReact ≤ fTrigger ∧
    fJepa - fTrueNext = 0 ∧
    fTrigger < fJepa ∧
    FirstTouchImpactForce kappaImpact (if fTrigger < fJepa then uTouch else uFree) ≤ fMax := by
  dsimp only
  unfold ReactiveHoldNextForcePred JepaPredictiveNextForcePred FirstTouchImpactForce
  have hne : 0 - kappaImpact * uFree ≠ 0 := by omega
  have hsq : 0 < (0 - kappaImpact * uFree) * (0 - kappaImpact * uFree) := sq_pos_of_ne_zero _ hne
  have hjepa : 0 + kappaImpact * uFree = kappaImpact * uFree := Int.zero_add _
  rw [hjepa]
  split
  · refine ⟨hsq, Int.le_of_lt htrig, by omega, hcross, hsafe⟩
  · omega

theorem part9c_collapsed_jepa_spike_forecast_regret
    (uPred fNext : Int)
    (hf : fNext ≠ 0) :
    0 < (uPred - fNext) * (uPred - fNext) + uPred * uPred := by
  rcases Int.lt_trichotomy uPred 0 with hlt | heq | hgt
  · have hu2 : 0 < uPred * uPred := sq_pos_of_ne_zero uPred (Int.ne_of_lt hlt)
    have hdiff2 : 0 ≤ (uPred - fNext) * (uPred - fNext) := sq_nonneg (uPred - fNext)
    omega
  · subst heq
    have hneg : (0 - fNext) * (0 - fNext) = fNext * fNext := by
      have hz : 0 - fNext = -fNext := by omega
      rw [hz, Int.neg_mul_neg]
    rw [hneg]
    have hf2 : 0 < fNext * fNext := sq_pos_of_ne_zero fNext hf
    omega
  · have hu2 : 0 < uPred * uPred := sq_pos_of_ne_zero uPred (Int.ne_of_gt hgt)
    have hdiff2 : 0 ≤ (uPred - fNext) * (uPred - fNext) := sq_nonneg (uPred - fNext)
    omega

/-- Master kernel-verified theorem for `jepa-lossy-multimodal` v0.4.0 Sim-to-Real Open X-Embodiment sensor proof. -/
theorem theorem3_v040_sim2real_substep_anticipation_verified : LossyMultimodalV040Sim2RealSpec := by
  unfold LossyMultimodalV040Sim2RealSpec
  exact ⟨part9a_substep_averaging_blindness, part9b_jepa_predict_next_anticipates_spike,
         part9c_collapsed_jepa_spike_forecast_regret⟩

theorem part10a_dead_bus_residual_invariance
    (xi1 xi2 wLive wJepa deltaHat fJepa : Int) :
    PrecisionGatedResidualNumerator 0 wLive wJepa xi1 deltaHat fJepa =
      PrecisionGatedResidualNumerator 0 wLive wJepa xi2 deltaHat fJepa ∧
    PrecisionGatedResidualNumerator 0 wLive wJepa xi1 deltaHat fJepa =
      (wLive + wJepa) * fJepa := by
  unfold PrecisionGatedResidualNumerator
  simp only [Int.zero_mul, Int.zero_add, Int.sub_zero, Int.one_mul, and_self]

theorem part10b_healthy_bus_residual_dominates_bottleneck_and_reactive
    (fBase deltaImpact wLive wJepa : Int)
    (hfb : fBase ≠ 0)
    (hdi : deltaImpact ≠ 0)
    (hwl : 0 < wLive)
    (hwj : 0 < wJepa) :
    let fTrueNext := fBase + deltaImpact
    let errReact := ReactiveHoldNextForcePred fBase - fTrueNext
    let errPureScaled := (wLive + wJepa) * (deltaImpact - fTrueNext)
    let errFusedScaled := PrecisionGatedResidualNumerator 1 wLive wJepa fBase deltaImpact deltaImpact -
                          (wLive + wJepa) * fTrueNext
    0 < errReact * errReact ∧
    0 < (deltaImpact - fTrueNext) * (deltaImpact - fTrueNext) ∧
    (fBase + deltaImpact) - fTrueNext = 0 ∧
    errFusedScaled * errFusedScaled < errPureScaled * errPureScaled := by
  dsimp only
  unfold ReactiveHoldNextForcePred PrecisionGatedResidualNumerator
  have hreact_eq : fBase - (fBase + deltaImpact) = -deltaImpact := by omega
  have hpure_diff : deltaImpact - (fBase + deltaImpact) = -fBase := by omega
  rw [hreact_eq, hpure_diff, Int.neg_mul_neg deltaImpact deltaImpact, Int.neg_mul_neg fBase fBase]
  have hdi_sq : 0 < deltaImpact * deltaImpact := sq_pos_of_ne_zero deltaImpact hdi
  have hfb_sq : 0 < fBase * fBase := sq_pos_of_ne_zero fBase hfb
  have hfused_eq :
      (1 * (wLive * (fBase + deltaImpact) + wJepa * deltaImpact) +
       (1 - 1) * ((wLive + wJepa) * deltaImpact)) -
      (wLive + wJepa) * (fBase + deltaImpact) = -(wJepa * fBase) := by
    simp only [Int.one_mul, Int.sub_self, Int.zero_mul, Int.add_zero, Int.add_mul, Int.mul_add]
    omega
  have hpure_scaled_eq : (wLive + wJepa) * (-fBase) = -((wLive + wJepa) * fBase) := Int.mul_neg (wLive + wJepa) fBase
  rw [hfused_eq, hpure_scaled_eq,
      Int.neg_mul_neg (wJepa * fBase) (wJepa * fBase),
      Int.neg_mul_neg ((wLive + wJepa) * fBase) ((wLive + wJepa) * fBase)]
  have hdiff_factor :
      ((wLive + wJepa) * fBase) * ((wLive + wJepa) * fBase) - (wJepa * fBase) * (wJepa * fBase) =
      (wLive * (wLive + 2 * wJepa)) * (fBase * fBase) := by
    have h1 : ((wLive + wJepa) * fBase) * ((wLive + wJepa) * fBase) =
              ((wLive + wJepa) * (wLive + wJepa)) * (fBase * fBase) := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    have h2 : (wJepa * fBase) * (wJepa * fBase) = (wJepa * wJepa) * (fBase * fBase) := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    rw [h1, h2, ← Int.sub_mul]
    have hw_expand : (wLive + wJepa) * (wLive + wJepa) - wJepa * wJepa = wLive * (wLive + 2 * wJepa) := by
      have h2w : wLive * (2 * wJepa) = 2 * (wLive * wJepa) := by
        rw [← Int.mul_assoc, Int.mul_comm wLive 2, Int.mul_assoc]
      simp only [Int.add_mul, Int.mul_add, Int.mul_comm wJepa wLive, h2w]
      omega
    rw [hw_expand]
  have hw_factor_pos : 0 < wLive * (wLive + 2 * wJepa) := Int.mul_pos hwl (by omega)
  have hgap_pos : 0 < (wLive * (wLive + 2 * wJepa)) * (fBase * fBase) := Int.mul_pos hw_factor_pos hfb_sq
  exact ⟨hdi_sq, hfb_sq, by omega, by omega⟩

theorem part10c_horizon_funnel_beats_myopic_collar_plunge
    (x0 zCollar wPos wCollar : Int)
    (hx0 : 0 < x0)
    (hzc : 0 < zCollar)
    (hwp : 0 < wPos)
    (_hwc : 0 ≤ wCollar) :
    let stagedCost := TwoStepCollarFunnelCost 0 zCollar 0 0 zCollar wPos wCollar
    let jammedMyopicCost := TwoStepCollarFunnelCost x0 zCollar x0 zCollar zCollar wPos wCollar
    let prematurePlungeCost := TwoStepCollarFunnelCost x0 0 0 0 zCollar wPos wCollar
    stagedCost < jammedMyopicCost ∧
    (wPos * zCollar ≤ wCollar * x0 → stagedCost < prematurePlungeCost) := by
  dsimp only
  unfold TwoStepCollarFunnelCost CollarFunnelStepCost
  have hsub_self : zCollar - zCollar = 0 := Int.sub_self zCollar
  have hsub_zero : zCollar - 0 = zCollar := Int.sub_zero zCollar
  rw [hsub_self, hsub_zero]
  simp only [Int.mul_zero, Int.zero_mul, Int.add_zero, Int.zero_add, Int.mul_add]
  have hx0_sq : 0 < x0 * x0 := Int.mul_pos hx0 hx0
  have hzc_sq : 0 < zCollar * zCollar := Int.mul_pos hzc hzc
  have hpos_x : 0 < wPos * (x0 * x0) := Int.mul_pos hwp hx0_sq
  have hpos_z : 0 < wPos * (zCollar * zCollar) := Int.mul_pos hwp hzc_sq
  constructor
  · omega
  · intro hstiff
    have hmul_zc : (wPos * zCollar) * zCollar ≤ (wCollar * x0) * zCollar :=
      Int.mul_le_mul_of_nonneg_right hstiff (Int.le_of_lt hzc)
    have hassoc1 : (wPos * zCollar) * zCollar = wPos * (zCollar * zCollar) := Int.mul_assoc wPos zCollar zCollar
    rw [hassoc1] at hmul_zc
    omega

/-- Master kernel-verified theorem for `jepa-lossy-multimodal` v0.5.0 precision-gated residual spike
    forecasting and multi-step collar-funnel latent world-model MPC. -/
theorem theorem4_v050_gate_anchored_residual_and_horizon_mpc_verified : LossyMultimodalV050ResidualAndMpcSpec := by
  unfold LossyMultimodalV050ResidualAndMpcSpec
  exact ⟨part10a_dead_bus_residual_invariance,
         part10b_healthy_bus_residual_dominates_bottleneck_and_reactive,
         part10c_horizon_funnel_beats_myopic_collar_plunge⟩

end LossyMultimodalJEPA
