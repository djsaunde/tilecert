/-
  TileCert.Hardware.OptimizerModel
  ================================
  Verified GPU shared-memory layout auto-rewriter (`tilecert optimize`).

  Proves that rewriting a kernel's shared-memory layout via either:
    1. A valid involutive `Swizzle<B, M, S>` (`|S| ≥ B`, `alignBytes ∣ 2^M`, `bufBytes % spanSize = 0`), or
    2. A widened row-stride padding `cols ↦ cols + pad`
  preserves exact logical-to-physical bijectivity (observable producer-consumer equivalence),
  buffer bounds safety, and natural vector alignment — while eliminating shared-memory
  bank conflicts.

  Also provides an executable verified synthesizer (`optimizeWarpSwizzle`, `optimizeTile2D`)
  and Lean 4 certificate emitter (`emitOptimizedLeanCert`).

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.BoundsModel
import TileCert.Hardware.DescriptorModel

namespace TileCert.Hardware

/-! ### Unconditional `Nat`-Level Swizzle Involution & Equivalence Theorems -/

private theorem yyyMskNat_testBit (sw : Swizzle) (i : Nat) :
    sw.yyyMskNat.testBit i = (decide (sw.yShift ≤ i) && decide (i < sw.yShift + sw.B)) := by
  unfold Swizzle.yyyMskNat
  rw [Nat.testBit_shiftLeft]
  by_cases hge : sw.yShift ≤ i
  · have hpow : 1 <<< sw.B = 2 ^ sw.B := by simp [Nat.shiftLeft_eq]
    rw [hpow, Nat.testBit_two_pow_sub_one]
    have hiff : (i - sw.yShift < sw.B) ↔ (i < sw.yShift + sw.B) := by omega
    simp [hge, hiff]
  · simp [hge]

private theorem applyNat_testBit_nonneg (sw : Swizzle) (hs : 0 ≤ sw.S) (x i : Nat) :
    (sw.applyNat x).testBit i =
      (x.testBit i ^^ (decide (sw.M ≤ i) && decide (i < sw.M + sw.B) &&
        x.testBit (i + sw.S.toNat))) := by
  unfold Swizzle.applyNat Swizzle.shiftrNat
  simp only [hs, ↓reduceIte, Nat.testBit_xor, Nat.testBit_shiftRight, Nat.testBit_and]
  have hmsk := yyyMskNat_testBit sw (sw.S.toNat + i)
  unfold Swizzle.yShift at hmsk
  simp only [hs, ↓reduceIte] at hmsk
  rw [hmsk]
  have h1 : (sw.M + sw.S.toNat ≤ sw.S.toNat + i) ↔ (sw.M ≤ i) := by omega
  have h2 : (sw.S.toNat + i < sw.M + sw.S.toNat + sw.B) ↔ (i < sw.M + sw.B) := by omega
  have hcomm : sw.S.toNat + i = i + sw.S.toNat := Nat.add_comm _ _
  simp only [h1, h2]
  rw [hcomm]
  cases x.testBit i <;> cases x.testBit (i + sw.S.toNat) <;>
    by_cases hm : sw.M ≤ i <;> by_cases hb : i < sw.M + sw.B <;> simp [hm, hb]

private theorem applyNat_testBit_neg (sw : Swizzle) (hs : sw.S < 0) (x i : Nat) :
    (sw.applyNat x).testBit i =
      (x.testBit i ^^ (decide (sw.M + sw.S.natAbs ≤ i) && decide (i < sw.M + sw.S.natAbs + sw.B) &&
        x.testBit (i - sw.S.natAbs))) := by
  unfold Swizzle.applyNat Swizzle.shiftrNat
  have hnot : ¬ (0 ≤ sw.S) := by omega
  simp only [hnot, ↓reduceIte, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_and]
  by_cases hge : sw.S.natAbs ≤ i
  · have hmsk := yyyMskNat_testBit sw (i - sw.S.natAbs)
    unfold Swizzle.yShift at hmsk
    simp only [hnot, ↓reduceIte, Nat.add_zero] at hmsk
    rw [hmsk]
    have h1 : (sw.M ≤ i - sw.S.natAbs) ↔ (sw.M + sw.S.natAbs ≤ i) := by omega
    have h2 : (i - sw.S.natAbs < sw.M + sw.B) ↔ (i < sw.M + sw.S.natAbs + sw.B) := by omega
    simp only [hge, decide_true, Bool.true_and, h1, h2]
    cases x.testBit i <;> cases x.testBit (i - sw.S.natAbs) <;>
      by_cases hm : sw.M + sw.S.natAbs ≤ i <;> by_cases hb : i < sw.M + sw.S.natAbs + sw.B <;>
      simp [hm, hb]
  · have hno : ¬ (sw.M + sw.S.natAbs ≤ i) := by omega
    simp [hge, hno]

/-- **Unconditional `Nat`-Level Swizzle Involution:** every valid `Swizzle<B, M, S>` (`|S| ≥ B`)
    satisfies `sw.applyNat (sw.applyNat x) = x` for *all* `x : Nat`. -/
theorem swizzle_applyNat_involution (sw : Swizzle) (hval : sw.Valid) (x : Nat) :
    sw.applyNat (sw.applyNat x) = x := by
  unfold Swizzle.Valid at hval
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hs : 0 ≤ sw.S
  · have hto : sw.S.toNat = sw.S.natAbs := by omega
    rw [applyNat_testBit_nonneg sw hs (sw.applyNat x) i]
    rw [applyNat_testBit_nonneg sw hs x i]
    rw [applyNat_testBit_nonneg sw hs x (i + sw.S.toNat)]
    by_cases hcond : sw.M ≤ i ∧ i < sw.M + sw.B
    · have hnot : ¬ (i + sw.S.toNat < sw.M + sw.B) := by omega
      simp [hcond.1, hcond.2, hnot]
    · by_cases hm : sw.M ≤ i
      · have hb : ¬ (i < sw.M + sw.B) := by omega
        simp [hm, hb]
      · simp [hm]
  · have hlt : sw.S < 0 := by omega
    rw [applyNat_testBit_neg sw hlt (sw.applyNat x) i]
    rw [applyNat_testBit_neg sw hlt x i]
    rw [applyNat_testBit_neg sw hlt x (i - sw.S.natAbs)]
    by_cases hcond : sw.M + sw.S.natAbs ≤ i ∧ i < sw.M + sw.S.natAbs + sw.B
    · have hnot : ¬ (sw.M + sw.S.natAbs ≤ i - sw.S.natAbs) := by omega
      simp [hcond.1, hcond.2, hnot]
    · by_cases hm : sw.M + sw.S.natAbs ≤ i
      · have hb : ¬ (i < sw.M + sw.S.natAbs + sw.B) := by omega
        simp [hm, hb]
      · simp [hm]

/-- **Unconditional `Nat`-Level Bijectivity (Observable Producer-Consumer Equivalence):**
    for any valid `Swizzle`, `sw.applyNat a = sw.applyNat b ↔ a = b`. -/
theorem swizzle_applyNat_eq_iff (sw : Swizzle) (hval : sw.Valid) (a b : Nat) :
    sw.applyNat a = sw.applyNat b ↔ a = b := by
  constructor
  · intro h
    have ha := swizzle_applyNat_involution sw hval a
    have hb := swizzle_applyNat_involution sw hval b
    rw [← ha, ← hb, h]
  · intro h; rw [h]

/-! ### Verified Layout Rewrite Soundness Specifications -/

/-- **Swizzle Rewrite Soundness Predicate:**
    Applying `sw` to both producer and consumer addresses inside a `bufBytes`-byte buffer
    for `alignBytes`-aligned accesses of width `w` is provably sound iff:
      1. `sw` is a bijection on `Nat` (`sw.applyNat a = sw.applyNat b ↔ a = b`, zero aliasing),
      2. `sw` maps `[0, bufBytes)` strictly into `[0, bufBytes)` (no OOB introduced),
      3. `sw` preserves natural `alignBytes` alignment (no XID-13 alignment traps introduced), and
      4. The rewritten warp access pattern is bank-conflict-free under `w`. -/
def SwizzleRewriteSound (sw : Swizzle) (w : AccessWidth) (bufBytes alignBytes : Nat)
    (origAddr : Fin 32 → Nat) : Prop :=
  (∀ a b, sw.applyNat a = sw.applyNat b ↔ a = b) ∧
  (∀ x, x < bufBytes → sw.applyNat x < bufBytes) ∧
  (∀ x, AlignedAccess alignBytes x → AlignedAccess alignBytes (sw.applyNat x)) ∧
  BankConflictFree w (fun l => sw.applyNat (origAddr l))

/-- **Main Soundness Theorem for Verified Swizzle Auto-Rewriting:**
    Discharges full `SwizzleRewriteSound` from four checkable preconditions. -/
theorem swizzleRewriteSound_of_checks (sw : Swizzle) (w : AccessWidth) (bufBytes alignBytes : Nat)
    (origAddr : Fin 32 → Nat)
    (hval : sw.Valid)
    (hbuf : bufBytes % sw.spanSize = 0)
    (halign : alignBytes ∣ sw.maxAlignment)
    (hbcf : BankConflictFree w (fun l => sw.applyNat (origAddr l))) :
    SwizzleRewriteSound sw w bufBytes alignBytes origAddr :=
  ⟨fun a b => swizzle_applyNat_eq_iff sw hval a b,
   fun x hx => SwizzlePreservesBounds sw bufBytes x hbuf hx,
   fun x hx => SwizzlePreservesAlignment sw alignBytes x halign hx,
   hbcf⟩

/-- **Padded Row-Stride Offset Function:** widens row stride from `cols` to `cols + pad`. -/
@[inline] def paddedTileOffset (cols pad elemBytes r c : Nat) : Nat :=
  (r * (cols + pad) + c) * elemBytes

/-- **Padded Row-Stride Soundness Theorem:**
    Widening a `(rows × cols)` tile stride by `pad` elements preserves:
      1. Exact 2D injectivity on `[0, rows) × [0, cols)` (zero aliasing / producer-consumer equivalence),
      2. Strict in-bounds containment inside `rows * (cols + pad) * elemBytes`, and
      3. Natural `alignBytes` alignment whenever `alignBytes ∣ elemBytes`. -/
theorem paddedStrideRewrite_sound {rows cols pad elemBytes alignBytes : Nat}
    (helem : 0 < elemBytes) (halign : alignBytes ∣ elemBytes) :
    (∀ r1 c1 r2 c2, r1 < rows → c1 < cols → r2 < rows → c2 < cols →
      paddedTileOffset cols pad elemBytes r1 c1 = paddedTileOffset cols pad elemBytes r2 c2 →
      r1 = r2 ∧ c1 = c2) ∧
    (∀ r c, r < rows → c < cols →
      InBounds (rows * (cols + pad) * elemBytes) (paddedTileOffset cols pad elemBytes r c) elemBytes) ∧
    (∀ r c, AlignedAccess alignBytes (paddedTileOffset cols pad elemBytes r c)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro r1 c1 r2 c2 _ hc1 _ hc2 heq
    unfold paddedTileOffset at heq
    have hlin : r1 * (cols + pad) + c1 = r2 * (cols + pad) + c2 := Nat.eq_of_mul_eq_mul_right helem heq
    have hc1' : c1 < cols + pad := by omega
    have hc2' : c2 < cols + pad := by omega
    have hcp : 0 < cols + pad := by omega
    have hcm : c1 = c2 := by
      have h1 : (r1 * (cols + pad) + c1) % (cols + pad) = c1 := by
        rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc1']
      have h2 : (r2 * (cols + pad) + c2) % (cols + pad) = c2 := by
        rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc2']
      rw [hlin] at h1
      exact h1.symm.trans h2
    have hrm : r1 = r2 := by
      have h1 : (r1 * (cols + pad) + c1) / (cols + pad) = r1 := by
        rw [Nat.mul_comm r1 (cols + pad), Nat.mul_add_div hcp, Nat.div_eq_of_lt hc1', Nat.add_zero]
      have h2 : (r2 * (cols + pad) + c2) / (cols + pad) = r2 := by
        rw [Nat.mul_comm r2 (cols + pad), Nat.mul_add_div hcp, Nat.div_eq_of_lt hc2', Nat.add_zero]
      rw [hlin] at h1
      exact h1.symm.trans h2
    exact ⟨hrm, hcm⟩
  · intro r c hr hc
    unfold paddedTileOffset
    exact linearIdx2D_inBounds hr (by omega : c < cols + pad)
  · intro r c
    unfold AlignedAccess paddedTileOffset
    exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans halign (Nat.dvd_mul_left elemBytes _))

/-! ### Executable Verified Layout Synthesizer (`tilecert optimize`) -/

/-- Synthesized rewrite strategy. -/
inductive RewriteStrategy where
  | keepOriginal
  | swizzle (sw : Swizzle) (tmaMode : Option TmaSwizzleMode)
  | padStride (padElems : Nat) (newRowBytes : Nat)
  deriving Repr, BEq, DecidableEq

/-- Structured report emitted by `tilecert optimize`. -/
structure OptimizeReport where
  origMaxWay      : Nat
  origExcess      : Nat
  newMaxWay       : Nat
  newExcess       : Nat
  strategy        : RewriteStrategy
  verifiedBcf     : Bool
  verifiedValid   : Bool
  verifiedAligned : Bool
  diagnostic      : String
  deriving Repr, BEq

/-- Canonical TMA modes ordered by preference for a given target GPU architecture. -/
def canonicalTmaModesForArch (arch : GpuArch) : List TmaSwizzleMode :=
  match arch with
  | .sm100 => [.b128_16B, .b64, .b32, .b128_32B, .b128_64B, .disable]
  | .sm90 | .sm120 => [.b128_16B, .b64, .b32, .disable]
  | .sm80 | .sm86 | .sm89 => []

/-- Minimum `MBase` such that `2^M ≥ alignBytes`. -/
private def minMForAlign (alignBytes : Nat) : Nat :=
  if alignBytes ≤ 1 then 0
  else if alignBytes ≤ 2 then 1
  else if alignBytes ≤ 4 then 2
  else if alignBytes ≤ 8 then 3
  else if alignBytes ≤ 16 then 4
  else if alignBytes ≤ 32 then 5
  else 6

/-- General candidate pool of valid involutive `Swizzle<B, M, S>` (`1 ≤ B ≤ 4`, `M ≥ minM`, `B ≤ S ≤ 6`). -/
private def generalSwizzleCandidates (minM : Nat) : List Swizzle :=
  let bs := [1, 2, 3, 4]
  let ms := ([minM, minM + 1, minM + 2].filter (· ≤ 6))
  let ss := [1, 2, 3, 4, 5, 6]
  bs.flatMap fun b =>
    ms.flatMap fun m =>
      ss.filterMap fun s =>
        if b ≤ s then some { B := b, M := m, S := Int.ofNat s } else none

/-- Synthesize a verified bank-conflict-free `Swizzle<B, M, S>` rewrite for a warp address map
    `origAddr : Fin 32 → Nat` under access width `w` and architecture `arch`.
    Checks canonical hardware TMA swizzles first, then general valid involutive swizzles. -/
def optimizeWarpSwizzle (arch : GpuArch) (w : AccessWidth) (origAddr : Fin 32 → Nat)
    (origSw : Option Swizzle := none) : OptimizeReport :=
  let evalOrig : Fin 32 → Nat :=
    match origSw with
    | some sw => fun l => sw.applyNat (origAddr l)
    | none    => origAddr
  let origMW := warpMaxWay w evalOrig
  let origEx := totalExcessWavefronts w evalOrig
  let alignB := w.bytesPerAccess
  let origValid :=
    match origSw with
    | some sw => decide sw.Valid && (sw.maxAlignment % alignB == 0)
    | none    => true
  if origValid && checkBankConflictFree w evalOrig then
    { origMaxWay := origMW, origExcess := origEx, newMaxWay := origMW, newExcess := origEx
      strategy := .keepOriginal, verifiedBcf := true, verifiedValid := true, verifiedAligned := true
      diagnostic := s!"already optimal (0 bank conflicts, maxWay={origMW})" }
  else
    -- 1. Try canonical hardware TMA modes valid for `arch`
    let tmaMatch := (canonicalTmaModesForArch arch).findSome? fun mode =>
      let sw := tmaSwizzleOfMode mode
      if decide sw.Valid && decide (ValidTmaModeForArch arch mode) && (sw.maxAlignment % alignB == 0) then
        let newAddr := fun l => sw.applyNat (origAddr l)
        if checkBankConflictFree w newAddr then
          some (sw, some mode, warpMaxWay w newAddr, totalExcessWavefronts w newAddr)
        else none
      else none
    match tmaMatch with
    | some (sw, modeOpt, newMW, newEx) =>
        { origMaxWay := origMW, origExcess := origEx, newMaxWay := newMW, newExcess := newEx
          strategy := .swizzle sw modeOpt, verifiedBcf := true, verifiedValid := true, verifiedAligned := true
          diagnostic := s!"synthesized canonical hardware swizzle Swizzle<{sw.B},{sw.M},{sw.S}> (maxWay {origMW} -> {newMW}, excess {origEx} -> {newEx})" }
    | none =>
        -- 2. Try general involutive Swizzle<B, M, S> preserving `alignB`
        let minM := minMForAlign alignB
        let genMatch := (generalSwizzleCandidates minM).findSome? fun sw =>
          if decide sw.Valid && (sw.maxAlignment % alignB == 0) then
            let newAddr := fun l => sw.applyNat (origAddr l)
            if checkBankConflictFree w newAddr then
              some (sw, warpMaxWay w newAddr, totalExcessWavefronts w newAddr)
            else none
          else none
        match genMatch with
        | some (sw, newMW, newEx) =>
            { origMaxWay := origMW, origExcess := origEx, newMaxWay := newMW, newExcess := newEx
              strategy := .swizzle sw none, verifiedBcf := true, verifiedValid := true, verifiedAligned := true
              diagnostic := s!"synthesized involutive Swizzle<{sw.B},{sw.M},{sw.S}> (maxWay {origMW} -> {newMW}, excess {origEx} -> {newEx})" }
        | none =>
            { origMaxWay := origMW, origExcess := origEx, newMaxWay := origMW, newExcess := origEx
              strategy := .keepOriginal, verifiedBcf := false, verifiedValid := origValid, verifiedAligned := origValid
              diagnostic := s!"no zero-conflict swizzle found in search space (orig maxWay={origMW}, excess={origEx})" }

/-- Synthesize a verified bank-conflict-free rewrite (swizzle first, then minimal row padding)
    for a 2D `(rows × cols)` column-access tile (`addr l = (l % rows) * rowBytes`, e.g. matrix transpose
    or column-wise SMEM read). -/
def optimizeTile2DColumn (arch : GpuArch) (w : AccessWidth) (rows cols elemBytes : Nat) :
    OptimizeReport :=
  let rowBytes := cols * elemBytes
  let origAddr : Fin 32 → Nat := fun l => (l.val % max 1 rows) * rowBytes
  let swRes := optimizeWarpSwizzle arch w origAddr none
  if swRes.verifiedBcf then
    swRes
  else
    -- Fall back to minimal row-stride padding `pad ∈ 1..32` elements
    let alignB := w.bytesPerAccess
    let padMatch := (List.range 32).findSome? fun k =>
      let pad := k + 1
      let newRowB := (cols + pad) * elemBytes
      if newRowB % alignB == 0 then
        let newAddr : Fin 32 → Nat := fun l => (l.val % max 1 rows) * newRowB
        if checkBankConflictFree w newAddr then
          some (pad, newRowB, warpMaxWay w newAddr, totalExcessWavefronts w newAddr)
        else none
      else none
    match padMatch with
    | some (pad, newRowB, newMW, newEx) =>
        { origMaxWay := swRes.origMaxWay, origExcess := swRes.origExcess
          newMaxWay := newMW, newExcess := newEx
          strategy := .padStride pad newRowB
          verifiedBcf := true, verifiedValid := true, verifiedAligned := true
          diagnostic := s!"synthesized minimal row-stride padding +{pad} elems (rowBytes {rowBytes} -> {newRowB}, maxWay {swRes.origMaxWay} -> {newMW}, excess {swRes.origExcess} -> {newEx})" }
    | none => swRes

/-- Emit a self-contained, kernel-checked Lean 4 proof certificate for a synthesized swizzle rewrite. -/
def emitOptimizedSwizzleLeanCert (certName : String) (sw : Swizzle) (w : AccessWidth)
    (wStr : String) (addrExpr : String) (bufBytes : Nat) : String :=
  let alignB := w.bytesPerAccess
  let lines := [
    "/- Auto-generated by `tilecert optimize` — kernel-checked Lean 4 layout rewrite certificate. -/",
    "import TileCert.Hardware.OptimizerModel",
    "",
    "open TileCert TileCert.Hardware",
    "",
    s!"def {certName}_swizzle : Swizzle := ⟨{sw.B}, {sw.M}, {sw.S}⟩",
    s!"def {certName}_origAddr : Fin 32 → Nat := {addrExpr}",
    "",
    s!"theorem {certName}_swizzle_valid : {certName}_swizzle.Valid := by decide",
    "",
    s!"theorem {certName}_bank_conflict_free :",
    s!"    BankConflictFree .{wStr} (fun l => {certName}_swizzle.applyNat ({certName}_origAddr l)) := by",
    "  decide",
    "",
    s!"theorem {certName}_rewrite_sound :",
    s!"    SwizzleRewriteSound {certName}_swizzle .{wStr} {bufBytes} {alignB} {certName}_origAddr :=",
    s!"  swizzleRewriteSound_of_checks {certName}_swizzle .{wStr} {bufBytes} {alignB} {certName}_origAddr",
    s!"    {certName}_swizzle_valid (by decide) (by decide) {certName}_bank_conflict_free",
    ""
  ]
  String.intercalate "\n" lines

/-! ### Kernel-Checked Regression Theorems for the Auto-Rewriter -/

/-- Unswizzled 128B-row `ldmatrix_x4` has 8-way conflicts; `optimizeWarpSwizzle .sm90 .ldmatrix_x4`
    automatically synthesizes canonical `SM90 SW128` (`Swizzle<3, 4, 3>`) reducing `maxWay 8 -> 1`. -/
theorem optimize_unswizzled_128B_finds_sm90_sw128 :
    let rep := optimizeWarpSwizzle .sm90 .ldmatrix_x4 (fun l => (l.val % 8) * 128)
    rep.origMaxWay = 8 ∧ rep.newMaxWay = 1 ∧ rep.verifiedBcf = true ∧
    rep.strategy = .swizzle HardwareAtoms.sm90Sw128Bytes (some .b128_16B) := by
  decide

/-- FlashAttention FP8 buggy `Swizzle<3, 3, 3>` (misaligned for 16B `ldmatrix_x4`) is rejected as
    invalid/misaligned and automatically repaired to canonical `Swizzle<3, 4, 3>`. -/
theorem optimize_fa_sw333_repairs_to_sw343 :
    let rep := optimizeWarpSwizzle .sm90 .ldmatrix_x4 (fun l => (l.val % 8) * 128)
                 (some { B := 3, M := 3, S := 3 })
    rep.verifiedBcf = true ∧ rep.verifiedAligned = true ∧
    rep.strategy = .swizzle HardwareAtoms.sm90Sw128Bytes (some .b128_16B) := by
  decide

/-- 32×32 FP32 transpose column read (`stride = 128B`, 32-way conflict!) is automatically
    repaired via canonical swizzle or +1 float padding (`rowBytes 128 -> 132`) to 0 conflicts! -/
theorem optimize_fp32_32x32_transpose_zero_conflicts :
    let rep := optimizeTile2DColumn .sm80 .b32 32 32 4
    rep.origMaxWay = 32 ∧ rep.newMaxWay = 1 ∧ rep.verifiedBcf = true := by
  decide

end TileCert.Hardware
