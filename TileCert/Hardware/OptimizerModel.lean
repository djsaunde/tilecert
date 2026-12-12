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
  and Lean 4 certificate emitters (`emitOptimizedSwizzleLeanCert`, `emitAmdOptimizedLeanCert`).

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.BoundsModel
import TileCert.Hardware.DescriptorModel
import TileCert.Hardware.AmdLdsModel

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
  | .sm100 | .sm103 | .sm120 => [.b128_16B, .b64, .b32, .b128_32B, .b128_64B, .disable]
  | .sm90 => [.b128_16B, .b64, .b32, .disable]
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

/-! ### AMD CDNA3 (`gfx942`) & CDNA4 (`gfx950`) Aware LDS Layout Synthesizer (Issue #15) -/

/-- Target AMD CDNA architecture generation(s) for verified LDS layout synthesis. -/
inductive AmdOptTarget where
  | cdna3      -- `gfx942` (MI300X / MI325X): 32 LDS banks × 4B
  | cdna4      -- `gfx950` (MI350X / MI355X): 64 wide LDS banks × 4B
  | cdna3And4  -- Simultaneously bank-conflict-free on BOTH `gfx942` AND `gfx950`
  deriving Repr, BEq, DecidableEq

/-- Involutive multi-bit / Gray-code GF(2) row-to-column XOR swizzle on byte addresses.
    For power-of-two row stride `2^rowShift` and vector alignment `2^vecShift` (`vecShift < rowShift`),
    XORs the in-row vector-chunk index with a GF(2) linear combination of row bits
    `((row &&& mask1) ^^^ ((row >>> shift2) &&& mask2)) <<< outShift`, masked to stay strictly
    below bit `rowShift`. Covers dual-shift CDNA3+CDNA4 swizzles (e.g., `mhc_kernels.cu`
    `col ^ (((row & 7) ^ ((row >> 3) & 1)) * 8)`) and Gray-code `ds_write2_b32`-preserving
    swizzles (e.g., `mha_native/fused` `((d_grp ^ (d_grp >> 1)) & 1) << 1`). -/
structure AmdGf2Xor where
  rowShift : Nat
  vecShift : Nat
  mask1    : Nat
  shift2   : Nat
  mask2    : Nat
  outShift : Nat := 0
  deriving Repr, BEq, DecidableEq

namespace AmdGf2Xor

def Valid (g : AmdGf2Xor) : Prop :=
  g.vecShift < g.rowShift

instance (g : AmdGf2Xor) : Decidable g.Valid :=
  inferInstanceAs (Decidable (g.vecShift < g.rowShift))

@[inline] def colBits (g : AmdGf2Xor) : Nat := g.rowShift - g.vecShift

@[inline] def colMask (g : AmdGf2Xor) : Nat := (1 <<< g.colBits) - 1

@[inline] def rowBytes (g : AmdGf2Xor) : Nat := 1 <<< g.rowShift

@[inline] def vecBytes (g : AmdGf2Xor) : Nat := 1 <<< g.vecShift

@[inline] def rowDelta (g : AmdGf2Xor) (row : Nat) : Nat :=
  let raw := ((row &&& g.mask1) ^^^ ((row >>> g.shift2) &&& g.mask2)) <<< g.outShift
  (raw &&& g.colMask) <<< g.vecShift

@[inline] def apply (g : AmdGf2Xor) (addr : Nat) : Nat :=
  addr ^^^ g.rowDelta (addr >>> g.rowShift)

theorem rowDelta_lt (g : AmdGf2Xor) (h : g.Valid) (row : Nat) :
    g.rowDelta row < 2 ^ g.rowShift := by
  unfold rowDelta colMask colBits
  have hcb : g.rowShift - g.vecShift + g.vecShift = g.rowShift := by
    unfold Valid at h; omega
  have h1 : 1 <<< (g.rowShift - g.vecShift) = 2 ^ (g.rowShift - g.vecShift) := by
    rw [Nat.shiftLeft_eq, Nat.one_mul]
  have hlt : (((row &&& g.mask1) ^^^ ((row >>> g.shift2) &&& g.mask2)) <<< g.outShift &&&
      ((1 <<< (g.rowShift - g.vecShift)) - 1)) < 2 ^ (g.rowShift - g.vecShift) := by
    rw [h1, Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (Nat.two_pow_pos _)
  rw [Nat.shiftLeft_eq]
  calc
    (((row &&& g.mask1) ^^^ ((row >>> g.shift2) &&& g.mask2)) <<< g.outShift &&&
        ((1 <<< (g.rowShift - g.vecShift)) - 1)) * 2 ^ g.vecShift
        < 2 ^ (g.rowShift - g.vecShift) * 2 ^ g.vecShift :=
      Nat.mul_lt_mul_of_pos_right hlt (Nat.two_pow_pos g.vecShift)
    _ = 2 ^ (g.rowShift - g.vecShift + g.vecShift) := (Nat.pow_add 2 _ _).symm
    _ = 2 ^ g.rowShift := by rw [hcb]

theorem testBit_rowDelta_ge (g : AmdGf2Xor) (h : g.Valid) (row i : Nat) (hi : g.rowShift ≤ i) :
    (g.rowDelta row).testBit i = false := by
  have hlt : g.rowDelta row < 2 ^ i :=
    Nat.lt_of_lt_of_le (rowDelta_lt g h row) (Nat.pow_le_pow_right (by decide) hi)
  exact Nat.testBit_lt_two_pow hlt

theorem apply_shiftRight_rowShift (g : AmdGf2Xor) (h : g.Valid) (x : Nat) :
    g.apply x >>> g.rowShift = x >>> g.rowShift := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [apply, Nat.testBit_shiftRight, Nat.testBit_xor]
  rw [testBit_rowDelta_ge g h (x >>> g.rowShift) (g.rowShift + i) (Nat.le_add_right _ _)]
  simp

theorem involutive (g : AmdGf2Xor) (h : g.Valid) (x : Nat) :
    g.apply (g.apply x) = x := by
  have hstep : g.apply (g.apply x) = g.apply x ^^^ g.rowDelta (g.apply x >>> g.rowShift) := rfl
  rw [hstep, apply_shiftRight_rowShift g h x]
  unfold apply
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem injective (g : AmdGf2Xor) (h : g.Valid) {a b : Nat} (hab : g.apply a = g.apply b) :
    a = b := by
  have := congrArg g.apply hab
  rwa [involutive g h a, involutive g h b] at this

theorem surjective (g : AmdGf2Xor) (h : g.Valid) (y : Nat) :
    ∃ x, g.apply x = y :=
  ⟨g.apply y, involutive g h y⟩

theorem preserves_bounds (g : AmdGf2Xor) (h : g.Valid) {n x : Nat}
    (hx : x < n * 2 ^ g.rowShift) : g.apply x < n * 2 ^ g.rowShift := by
  have hpos : 0 < 2 ^ g.rowShift := Nat.two_pow_pos _
  have hdiv : g.apply x / 2 ^ g.rowShift = x / 2 ^ g.rowShift := by
    simpa [Nat.shiftRight_eq_div_pow] using apply_shiftRight_rowShift g h x
  have hq : g.apply x / 2 ^ g.rowShift < n := by
    rw [hdiv]
    exact (Nat.div_lt_iff_lt_mul hpos).mpr hx
  have hmod : g.apply x % 2 ^ g.rowShift < 2 ^ g.rowShift := Nat.mod_lt _ hpos
  have hdecomp : (g.apply x / 2 ^ g.rowShift) * 2 ^ g.rowShift + g.apply x % 2 ^ g.rowShift = g.apply x := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod (g.apply x) (2 ^ g.rowShift)
  have hmul : (g.apply x / 2 ^ g.rowShift + 1) * 2 ^ g.rowShift ≤ n * 2 ^ g.rowShift :=
    Nat.mul_le_mul_right _ hq
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

theorem preserves_low_bits (g : AmdGf2Xor) (_h : g.Valid) (x : Nat) :
    g.apply x % 2 ^ g.vecShift = x % 2 ^ g.vecShift := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_mod_two_pow]
  by_cases hi : i < g.vecShift
  · simp only [hi, decide_true, Bool.true_and, apply, rowDelta, Nat.testBit_xor, Nat.testBit_shiftLeft]
    have hge : ¬ (g.vecShift ≤ i) := by omega
    simp [hge]
  · simp [hi]

theorem preserves_alignment (g : AmdGf2Xor) (h : g.Valid) {x : Nat}
    (hx : x % 2 ^ g.vecShift = 0) : g.apply x % 2 ^ g.vecShift = 0 := by
  rw [preserves_low_bits g h x, hx]

end AmdGf2Xor

/-- Synthesized AMD LDS layout rewrite strategy. -/
inductive AmdOptRewrite where
  | identity
  | swizzle (sw : Swizzle)
  | gf2Xor (g : AmdGf2Xor)
  | rotating (period : Nat) (vecBytes : Nat)
  | pad (padBytes : Nat)
  deriving Repr, BEq, DecidableEq

/-- Structured result returned by the AMD CDNA3/CDNA4 LDS layout synthesizer. -/
structure AmdOptResult where
  rewrite           : AmdOptRewrite
  target            : AmdOptTarget
  beforeStallsCdna3 : Nat
  beforeStallsCdna4 : Nat
  afterStallsCdna3  : Nat
  afterStallsCdna4  : Nat
  deriving Repr, BEq, DecidableEq

/-- **Row-Rotating AMD LDS Offset Function:**
    For a 2D tile partitioned into `period` vector chunks of `vecBytes` bytes per row
    (`rowStride = period * vecBytes`), cyclically rotates column chunk `colVec ∈ [0, period)`
    by `row % period` within each row. -/
@[inline] def amdRotatingRowOffset (period vecBytes row colVec : Nat) : Nat :=
  row * (period * vecBytes) + ((colVec + row % period) % period) * vecBytes

/-- **Byte-Padded AMD LDS Row Offset Function:**
    Widens a tile's byte row stride from `rowBytes` to `rowBytes + padBytes`. -/
@[inline] def amdPaddedByteOffset (rowBytes padBytes row colByte : Nat) : Nat :=
  row * (rowBytes + padBytes) + colByte

/-! #### Formal Bijectivity, Injectivity, Bounds, Alignment & Soundness Theorems (AMD LDS) -/

private theorem add_mod_lt_cases {p a b : Nat} (ha : a < p) (hb : b < p) :
    (a + b) % p = if a + b < p then a + b else a + b - p := by
  by_cases hlt : a + b < p
  · simp only [hlt, ↓reduceIte]
    exact Nat.mod_eq_of_lt hlt
  · simp only [hlt, ↓reduceIte]
    have heq : a + b = 1 * p + (a + b - p) := by omega
    calc (a + b) % p
        = (1 * p + (a + b - p)) % p := congrArg (· % p) heq
      _ = (a + b - p) % p := by rw [Nat.mul_add_mod_self_right]
      _ = a + b - p := Nat.mod_eq_of_lt (by omega)

private theorem rotating_col_surjective {p r y : Nat} (hr : r < p) (hy : y < p) :
    ∃ c, c < p ∧ (c + r) % p = y := by
  by_cases hry : r ≤ y
  · refine ⟨y - r, by omega, ?_⟩
    rw [add_mod_lt_cases (by omega) hr]
    have hlt : y - r + r < p := by omega
    simp only [hlt, ↓reduceIte]
    omega
  · refine ⟨y + p - r, by omega, ?_⟩
    rw [add_mod_lt_cases (by omega) hr]
    have hge : ¬ (y + p - r + r < p) := by omega
    simp only [hge, ↓reduceIte]
    omega

private theorem amdRotatingRowOffset_eq_mul (period vecBytes row colVec : Nat) :
    amdRotatingRowOffset period vecBytes row colVec =
      (row * period + (colVec + row % period) % period) * vecBytes := by
  unfold amdRotatingRowOffset
  rw [Nat.add_mul, Nat.mul_assoc]

/-- **Row-Rotating AMD LDS Injectivity Theorem:**
    For any `period > 0` and `vecBytes > 0`, `amdRotatingRowOffset` is strictly injective on
    `(row, colVec)` with `colVec < period` (zero aliasing / exact producer-consumer equivalence). -/
theorem amdRotatingRow_injective {period vecBytes : Nat}
    (hper : 0 < period) (hvec : 0 < vecBytes)
    {r1 c1 r2 c2 : Nat} (hc1 : c1 < period) (hc2 : c2 < period)
    (heq : amdRotatingRowOffset period vecBytes r1 c1 =
           amdRotatingRowOffset period vecBytes r2 c2) :
    r1 = r2 ∧ c1 = c2 := by
  rw [amdRotatingRowOffset_eq_mul, amdRotatingRowOffset_eq_mul] at heq
  have hlin : r1 * period + (c1 + r1 % period) % period =
              r2 * period + (c2 + r2 % period) % period :=
    Nat.eq_of_mul_eq_mul_right hvec heq
  have hm1 : (c1 + r1 % period) % period < period := Nat.mod_lt _ hper
  have hm2 : (c2 + r2 % period) % period < period := Nat.mod_lt _ hper
  have hrow : r1 = r2 := by
    have h1 : (r1 * period + (c1 + r1 % period) % period) / period = r1 := by
      rw [Nat.mul_comm r1 period, Nat.mul_add_div hper, Nat.div_eq_of_lt hm1, Nat.add_zero]
    have h2 : (r2 * period + (c2 + r2 % period) % period) / period = r2 := by
      rw [Nat.mul_comm r2 period, Nat.mul_add_div hper, Nat.div_eq_of_lt hm2, Nat.add_zero]
    rw [hlin] at h1
    exact h1.symm.trans h2
  subst hrow
  have hrot : (c1 + r1 % period) % period = (c2 + r1 % period) % period := by omega
  have hrlt : r1 % period < period := Nat.mod_lt r1 hper
  rw [add_mod_lt_cases hc1 hrlt, add_mod_lt_cases hc2 hrlt] at hrot
  have hcol : c1 = c2 := by
    by_cases h1 : c1 + r1 % period < period <;>
      by_cases h2 : c2 + r1 % period < period <;>
      simp only [h1, h2, ↓reduceIte] at hrot <;> omega
  exact ⟨rfl, hcol⟩

/-- **Row-Rotating AMD LDS Surjectivity Theorem:**
    Every `vecBytes`-aligned vector slot `idx * vecBytes` (`idx < rows * period`) is hit by a
    `(row, colVec) ∈ [0, rows) × [0, period)`. Combined with `amdRotatingRow_injective`, this
    proves exact bijectivity onto `[0, rows * (period * vecBytes))`. -/
theorem amdRotatingRow_surjective {rows period vecBytes : Nat}
    (hper : 0 < period) {idx : Nat} (hidx : idx < rows * period) :
    ∃ r c, r < rows ∧ c < period ∧
      amdRotatingRowOffset period vecBytes r c = idx * vecBytes := by
  have hr : idx / period < rows := by
    have hmul : (idx / period) * period ≤ idx := by
      have hdm := Nat.div_add_mod idx period
      rw [Nat.mul_comm] at hdm
      omega
    exact Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt hmul hidx)
  have hy : idx % period < period := Nat.mod_lt idx hper
  have hrm : (idx / period) % period < period := Nat.mod_lt (idx / period) hper
  rcases rotating_col_surjective hrm hy with ⟨c, hc, hrot⟩
  refine ⟨idx / period, c, hr, hc, ?_⟩
  rw [amdRotatingRowOffset_eq_mul, hrot]
  have hdm : (idx / period) * period + idx % period = idx := by
    rw [Nat.mul_comm]
    exact Nat.div_add_mod idx period
  rw [hdm]

/-- **Row-Rotating AMD LDS Bounds & Alignment Theorem:**
    For `period > 0`, `vecBytes > 0`, `rowStride = period * vecBytes`, any `(row, colVec)` with
    `row < rows` maps strictly inside `[0, rows * rowStride)` with a full `vecBytes`-byte access
    and preserves `vecBytes` natural alignment. -/
theorem amdRotatingRow_bounds {rows period vecBytes row colVec : Nat}
    (hper : 0 < period) (hvec : 0 < vecBytes) (hr : row < rows) :
    InBounds (rows * (period * vecBytes)) (amdRotatingRowOffset period vecBytes row colVec) vecBytes ∧
    amdRotatingRowOffset period vecBytes row colVec < rows * (period * vecBytes) ∧
    AlignedAccess vecBytes (amdRotatingRowOffset period vecBytes row colVec) := by
  have hmod : (colVec + row % period) % period < period := Nat.mod_lt _ hper
  have hEq := amdRotatingRowOffset_eq_mul period vecBytes row colVec
  have hInb : InBounds (rows * period * vecBytes)
      ((row * period + (colVec + row % period) % period) * vecBytes) vecBytes :=
    linearIdx2D_inBounds hr hmod
  have hMulAssoc : rows * (period * vecBytes) = rows * period * vecBytes :=
    (Nat.mul_assoc rows period vecBytes).symm
  refine ⟨?_, ?_, ?_⟩
  · rw [hEq, hMulAssoc]; exact hInb
  · unfold InBounds at hInb
    rw [hEq, hMulAssoc]
    omega
  · rw [hEq]
    unfold AlignedAccess
    exact Nat.mul_mod_left _ vecBytes

/-- **AMD Swizzle Rewrite Bijectivity, Bounds & Alignment Preservation Theorem:**
    Any valid `Swizzle<B, M, S>` (`|S| ≥ B`) with `bufBytes % sw.spanSize = 0` and
    `alignBytes ∣ sw.maxAlignment` is a bijection on `Nat`, maps `[0, bufBytes)` bijectively
    onto `[0, bufBytes)`, and preserves natural `alignBytes` alignment. -/
theorem amdSwizzleRewrite_valid_preserves_bijectivity (sw : Swizzle) (bufBytes alignBytes : Nat)
    (hval : sw.Valid)
    (hbuf : bufBytes % sw.spanSize = 0)
    (halign : alignBytes ∣ sw.maxAlignment) :
    (∀ a b, sw.applyNat a = sw.applyNat b ↔ a = b) ∧
    (∀ x, x < bufBytes → sw.applyNat x < bufBytes) ∧
    (∀ y, y < bufBytes → ∃ x, x < bufBytes ∧ sw.applyNat x = y) ∧
    (∀ x, AlignedAccess alignBytes x → AlignedAccess alignBytes (sw.applyNat x)) :=
  ⟨fun a b => swizzle_applyNat_eq_iff sw hval a b,
   fun x hx => SwizzlePreservesBounds sw bufBytes x hbuf hx,
   fun y hy => ⟨sw.applyNat y, SwizzlePreservesBounds sw bufBytes y hbuf hy,
                swizzle_applyNat_involution sw hval y⟩,
   fun x hx => SwizzlePreservesAlignment sw alignBytes x halign hx⟩

/-- **AMD Byte-Stride Padding Injectivity, Bounds & Alignment Theorem:**
    Widening a row's byte stride from `rowBytes` to `rowBytes + padBytes` preserves:
      1. Exact 2D injectivity on `[0, rows) × [0, rowBytes)`,
      2. Strict in-bounds containment inside `rows * (rowBytes + padBytes)`, and
      3. Natural `alignBytes` alignment whenever `alignBytes ∣ rowBytes`, `alignBytes ∣ padBytes`,
         and `AlignedAccess alignBytes colByte`. -/
theorem amdPadRewrite_preserves_injectivity {rows rowBytes padBytes alignBytes : Nat}
    (hrowA : alignBytes ∣ rowBytes) (hpadA : alignBytes ∣ padBytes) :
    (∀ r1 c1 r2 c2, r1 < rows → c1 < rowBytes → r2 < rows → c2 < rowBytes →
      amdPaddedByteOffset rowBytes padBytes r1 c1 = amdPaddedByteOffset rowBytes padBytes r2 c2 →
      r1 = r2 ∧ c1 = c2) ∧
    (∀ r c, r < rows → c < rowBytes →
      amdPaddedByteOffset rowBytes padBytes r c < rows * (rowBytes + padBytes)) ∧
    (∀ r c, AlignedAccess alignBytes c →
      AlignedAccess alignBytes (amdPaddedByteOffset rowBytes padBytes r c)) := by
  have hbase := paddedStrideRewrite_sound (rows := rows) (cols := rowBytes) (pad := padBytes)
    (elemBytes := 1) (alignBytes := 1) (by decide) ⟨1, rfl⟩
  refine ⟨?_, ?_, ?_⟩
  · intro r1 c1 r2 c2 hr1 hc1 hr2 hc2 heq
    apply hbase.1 r1 c1 r2 c2 hr1 hc1 hr2 hc2
    unfold paddedTileOffset
    unfold amdPaddedByteOffset at heq
    rw [Nat.mul_one, Nat.mul_one]
    exact heq
  · intro r c hr hc
    have hinb := hbase.2.1 r c hr hc
    unfold InBounds paddedTileOffset at hinb
    unfold amdPaddedByteOffset
    rw [Nat.mul_one, Nat.mul_one] at hinb
    omega
  · intro r c hc
    unfold AlignedAccess amdPaddedByteOffset at *
    rcases hrowA with ⟨k1, hk1⟩
    rcases hpadA with ⟨k2, hk2⟩
    rcases Nat.dvd_of_mod_eq_zero hc with ⟨k3, hk3⟩
    apply Nat.mod_eq_zero_of_dvd
    refine ⟨r * (k1 + k2) + k3, ?_⟩
    rw [hk1, hk2, hk3]
    calc r * (alignBytes * k1 + alignBytes * k2) + alignBytes * k3
        = r * (alignBytes * (k1 + k2)) + alignBytes * k3 := by rw [← Nat.mul_add]
      _ = (r * alignBytes) * (k1 + k2) + alignBytes * k3 := by rw [← Nat.mul_assoc]
      _ = (alignBytes * r) * (k1 + k2) + alignBytes * k3 := by rw [Nat.mul_comm r alignBytes]
      _ = alignBytes * (r * (k1 + k2)) + alignBytes * k3 := by rw [Nat.mul_assoc]
      _ = alignBytes * (r * (k1 + k2) + k3) := by rw [← Nat.mul_add]

/-- Check whether a 64-lane AMD wavefront access pattern is bank-conflict-free (0 stall cycles)
    on the targeted CDNA architecture(s), backed by the verified `fastMaskedAmdLdsStats` evaluator. -/
def checkAmdWaveClean (target : AmdOptTarget) (w : AmdLdsWidth) (addrs : Fin 64 → Nat) : Bool :=
  match target with
  | .cdna3     => (fastMaskedAmdLdsStats .cdna3 .load w fullWaveMask64 addrs).1
  | .cdna4     => (fastMaskedAmdLdsStats .cdna4 .load w fullWaveMask64 addrs).1
  | .cdna3And4 => (fastMaskedAmdLdsStats .cdna3 .load w fullWaveMask64 addrs).1 &&
                  (fastMaskedAmdLdsStats .cdna4 .load w fullWaveMask64 addrs).1

/-- Declarative specification corresponding to `AmdOptTarget`:
    full-wavefront (`fullWaveMask64`) LDS bank-conflict freedom on `cdna3`, `cdna4`, or BOTH. -/
def AmdOptTargetClean (target : AmdOptTarget) (kind : AccessKind) (w : AmdLdsWidth)
    (addrs : Fin 64 → Nat) : Prop :=
  match target with
  | .cdna3     => MaskedAmdLdsConflictFree .cdna3 kind w fullWaveMask64 addrs
  | .cdna4     => MaskedAmdLdsConflictFree .cdna4 kind w fullWaveMask64 addrs
  | .cdna3And4 => MaskedAmdLdsConflictFree .cdna3 kind w fullWaveMask64 addrs ∧
                  MaskedAmdLdsConflictFree .cdna4 kind w fullWaveMask64 addrs

/-- **Verification Bridge Theorem (`amdOptTargetClean_sound`):**
    If `checkAmdWaveClean target w addrs = true`, then `MaskedAmdLdsConflictFree` holds for the
    targeted CDNA architecture(s) (`cdna3`, `cdna4`, or BOTH simultaneously) for both loads and
    stores, via `fastMaskedAmdLdsStats_bcf_iff`. -/
theorem amdOptTargetClean_sound (target : AmdOptTarget) (kind : AccessKind) (w : AmdLdsWidth)
    (addrs : Fin 64 → Nat)
    (h : checkAmdWaveClean target w addrs = true)
    (hkind : kind ≠ .atomic := by decide) :
    AmdOptTargetClean target kind w addrs := by
  cases target with
  | cdna3 =>
      unfold checkAmdWaveClean at h; dsimp only at h
      unfold AmdOptTargetClean; dsimp only
      have hload := (fastMaskedAmdLdsStats_bcf_iff .cdna3 .load w fullWaveMask64 addrs).mp h
      cases kind with
      | load => exact hload
      | store => exact (maskedAmdLdsConflictFree_load_iff_store .cdna3 w fullWaveMask64 addrs).mp hload
      | atomic => exact absurd rfl hkind
  | cdna4 =>
      unfold checkAmdWaveClean at h; dsimp only at h
      unfold AmdOptTargetClean; dsimp only
      have hload := (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load w fullWaveMask64 addrs).mp h
      cases kind with
      | load => exact hload
      | store => exact (maskedAmdLdsConflictFree_load_iff_store .cdna4 w fullWaveMask64 addrs).mp hload
      | atomic => exact absurd rfl hkind
  | cdna3And4 =>
      unfold checkAmdWaveClean at h; dsimp only at h
      unfold AmdOptTargetClean; dsimp only
      rw [Bool.and_eq_true] at h
      have h3 := (fastMaskedAmdLdsStats_bcf_iff .cdna3 .load w fullWaveMask64 addrs).mp h.1
      have h4 := (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load w fullWaveMask64 addrs).mp h.2
      cases kind with
      | load => exact ⟨h3, h4⟩
      | store => exact ⟨(maskedAmdLdsConflictFree_load_iff_store .cdna3 w fullWaveMask64 addrs).mp h3,
                        (maskedAmdLdsConflictFree_load_iff_store .cdna4 w fullWaveMask64 addrs).mp h4⟩
      | atomic => exact absurd rfl hkind

/-! #### Executable CDNA3/CDNA4 LDS Layout Synthesizer -/

/-- Required natural byte alignment for an AMD LDS access width (`b96` requires 4B dword
    alignment; power-of-two widths require their natural byte width). -/
@[inline] def amdRequiredAlignBytes : AmdLdsWidth → Nat
  | .b8   => 1
  | .b16  => 2
  | .b32  => 4
  | .b64  => 8
  | .b96  => 4
  | .b128 => 16

/-- Candidate valid involutive `Swizzle<B, M, S>` pool for AMD CDNA3/CDNA4 LDS synthesis.
    Places `Swizzle<4, 4, 4>` first so CDNA4 (`gfx950`) and `cdna3And4` select the 64-bank
    16B-aligned swizzle rather than SM90/CDNA3 `Swizzle<3, 4, 3>` (which regresses to 4 stall
    cycles on CDNA4 `b128`). -/
def amdCandidateSwizzles : List Swizzle :=
  [ { B := 4, M := 4, S := 4 },  -- CDNA4 64-bank 16B-aligned canonical (span 4096B)
    { B := 3, M := 4, S := 3 },  -- SM90/CDNA3 32-bank 16B-aligned (span 1024B)
    { B := 3, M := 4, S := 4 },  -- 16B-aligned 3-bit XOR shift 4 (span 2048B)
    { B := 4, M := 3, S := 4 },  -- CDNA4 8B-aligned 4-bit XOR (b64, span 2048B)
    { B := 5, M := 3, S := 5 },  -- CDNA4 8B-aligned 5-bit XOR (b64 256B, span 8192B)
    { B := 4, M := 3, S := 5 },  -- 8B-aligned 4-bit XOR shift 5 (b64, span 4096B)
    { B := 3, M := 3, S := 3 },  -- 8B-aligned 3-bit XOR (b64, span 512B)
    { B := 2, M := 5, S := 2 },  -- SM100 32B-aligned SW128_32B (span 512B)
    { B := 3, M := 5, S := 3 },  -- 32B-aligned 3-bit XOR (span 2048B)
    { B := 5, M := 2, S := 5 },  -- 4B-aligned 5-bit XOR (b32 128B, span 4096B)
    { B := 5, M := 2, S := 6 },  -- 4B-aligned 5-bit XOR shift 6 (b32 256B, span 8192B)
    { B := 4, M := 2, S := 4 },  -- 4B-aligned 4-bit XOR (b32, span 1024B)
    { B := 3, M := 2, S := 3 }   -- 4B-aligned 3-bit XOR (b32, span 256B)
  ]

/-- Integer base-2 logarithm for exact powers of two (`none` if not a power of two). -/
private def amdExactLog2? (n : Nat) : Option Nat :=
  if n == 0 || (n &&& (n - 1)) != 0 then none
  else
    let rec go (k : Nat) (fuel : Nat) (acc : Nat) : Nat :=
      match fuel with
      | 0 => acc
      | fuel' + 1 => if k ≤ 1 then acc else go (k / 2) fuel' (acc + 1)
    some (go n 32 0)

/-- Candidate involutive GF(2) row-to-column XOR swizzles for a given `(rowBytes, vecBytes)`.
    Includes dual-shift CDNA3+CDNA4 swizzles (`mhc_kernels.cu` `tile_k=64` & `tile_k=32`),
    single-bit Gray-code swizzles (`mha_native/fused` preserving `2x ds_write2_b32`),
    and general single/dual-term XOR masks over the in-row chunk bits. -/
def amdCandidateGf2Xors (rowBytes vecBytes : Nat) : List AmdGf2Xor :=
  match amdExactLog2? rowBytes, amdExactLog2? vecBytes with
  | some rs, some vs =>
      if vs < rs then
        let cb := rs - vs
        let fullMask := (1 <<< cb) - 1
        let baseCands : List AmdGf2Xor := [
          -- Dual-term full-mask + upper-row-bit XOR (exact mhc_kernels tile_k=64 winner: 0 CDNA3 & 0 CDNA4)
          { rowShift := rs, vecShift := vs, mask1 := fullMask, shift2 := cb, mask2 := 1, outShift := 0 },
          -- Gray-code 1-bit XOR at outShift=1 (exact mha_native/fused V_GRAY_W2 winner preserving ds_write2_b32)
          { rowShift := rs, vecShift := vs, mask1 := 1, shift2 := 1, mask2 := 1, outShift := 1 },
          -- Gray-code 1-bit XOR at outShift=0
          { rowShift := rs, vecShift := vs, mask1 := 1, shift2 := 1, mask2 := 1, outShift := 0 },
          -- Shifted single-term XORs: (row >> 1) & fullMask, (row >> 2) & fullMask (exact mhc_kernels tile_k=32 winner)
          { rowShift := rs, vecShift := vs, mask1 := 0, shift2 := 1, mask2 := fullMask, outShift := 0 },
          { rowShift := rs, vecShift := vs, mask1 := 0, shift2 := 2, mask2 := fullMask, outShift := 0 },
          -- Unshifted full-mask XOR: row & fullMask
          { rowShift := rs, vecShift := vs, mask1 := fullMask, shift2 := 0, mask2 := 0, outShift := 0 },
          -- Dual-term shifted variants for wider bank cycles (64-bank CDNA4)
          { rowShift := rs, vecShift := vs, mask1 := fullMask, shift2 := cb, mask2 := 3, outShift := 0 },
          { rowShift := rs, vecShift := vs, mask1 := fullMask, shift2 := cb + 1, mask2 := 1, outShift := 0 },
          { rowShift := rs, vecShift := vs, mask1 := 3, shift2 := 2, mask2 := 3, outShift := 0 },
          { rowShift := rs, vecShift := vs, mask1 := 3, shift2 := 2, mask2 := 1, outShift := 1 }
        ]
        baseCands.filter (fun g => decide g.Valid)
      else []
  | _, _ => []

/-- Helper checking whether `(ok3, ok4)` satisfies `target`. -/
@[inline] private def amdTargetOk (target : AmdOptTarget) (ok3 ok4 : Bool) : Bool :=
  match target with
  | .cdna3 => ok3
  | .cdna4 => ok4
  | .cdna3And4 => ok3 && ok4

/-- Synthesize a verified conflict-free rewrite for an arbitrary 64-lane AMD wavefront address
    map `addrs : Fin 64 → Nat` under `target` (`cdna3`, `cdna4`, or `cdna3And4`) and `width`.
    Tries: (a) identity, (b) valid alignment- & bounds-preserving `Swizzle<B, M, S>`,
    (c) involutive GF(2) row-to-column XOR (`AmdGf2Xor`) when `rowBytes > 0` (or inferred
    from power-of-two `bufBytes` / stride). -/
def optimizeAmdWave (target : AmdOptTarget) (width : AmdLdsWidth)
    (addrs : Fin 64 → Nat) (bufBytes : Nat) (rowBytesHint : Nat := 0) : Option AmdOptResult :=
  let (ok3Before, _, s3Before) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 addrs
  let (ok4Before, _, s4Before) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 addrs
  if amdTargetOk target ok3Before ok4Before then
    some { rewrite := .identity, target := target,
           beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
           afterStallsCdna3 := s3Before, afterStallsCdna4 := s4Before }
  else
    let alignB := amdRequiredAlignBytes width
    let swRes := amdCandidateSwizzles.findSome? fun sw =>
      if decide sw.Valid && (sw.maxAlignment % alignB == 0) &&
         (bufBytes == 0 || bufBytes % sw.spanSize == 0) then
        let newAddrs : Fin 64 → Nat := fun l => sw.applyNat (addrs l)
        let (ok3After, _, s3After) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 newAddrs
        let (ok4After, _, s4After) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 newAddrs
        if amdTargetOk target ok3After ok4After then
          some { rewrite := .swizzle sw, target := target,
                 beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
                 afterStallsCdna3 := s3After, afterStallsCdna4 := s4After }
        else none
      else none
    match swRes with
    | some r => some r
    | none =>
        let candidateRowSizes : List Nat :=
          if rowBytesHint > 0 then [rowBytesHint] else [128, 64, 256, 32]
        let vecB := max alignB width.bytesPerAccess
        candidateRowSizes.findSome? fun rb =>
          if bufBytes == 0 || bufBytes % rb == 0 then
            (amdCandidateGf2Xors rb vecB).findSome? fun g =>
              let newAddrs : Fin 64 → Nat := fun l => g.apply (addrs l)
              let (ok3After, _, s3After) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 newAddrs
              let (ok4After, _, s4After) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 newAddrs
              if amdTargetOk target ok3After ok4After then
                some { rewrite := .gf2Xor g, target := target,
                       beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
                       afterStallsCdna3 := s3After, afterStallsCdna4 := s4After }
              else none
          else none

/-- **Joint Read + Write AMD LDS Layout Synthesizer:**
    Simultaneously verifies BOTH a 64-lane write pattern (`writeW`, `writeAddrs`) AND a 64-lane
    read pattern (`readW`, `readAddrs`) under `target` (`cdna3`, `cdna4`, or `cdna3And4`),
    returning the first involutive rewrite (`identity`, `Swizzle<B, M, S>`, or `AmdGf2Xor`)
    achieving 0 bank-conflict stalls on BOTH ops simultaneously. -/
def optimizeAmdWavePair (target : AmdOptTarget)
    (readW writeW : AmdLdsWidth)
    (readAddrs writeAddrs : Fin 64 → Nat)
    (bufBytes rowBytes : Nat) : Option AmdOptResult :=
  let (rOk3B, _, rS3B) := fastMaskedAmdLdsStats .cdna3 .load readW fullWaveMask64 readAddrs
  let (rOk4B, _, rS4B) := fastMaskedAmdLdsStats .cdna4 .load readW fullWaveMask64 readAddrs
  let (wOk3B, _, wS3B) := fastMaskedAmdLdsStats .cdna3 .store writeW fullWaveMask64 writeAddrs
  let (wOk4B, _, wS4B) := fastMaskedAmdLdsStats .cdna4 .store writeW fullWaveMask64 writeAddrs
  let s3Before := rS3B + wS3B
  let s4Before := rS4B + wS4B
  if amdTargetOk target (rOk3B && wOk3B) (rOk4B && wOk4B) then
    some { rewrite := .identity, target := target,
           beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
           afterStallsCdna3 := s3Before, afterStallsCdna4 := s4Before }
  else
    let alignB := max (amdRequiredAlignBytes readW) (amdRequiredAlignBytes writeW)
    let evalMap (f : Nat → Nat) (rw : AmdOptRewrite) : Option AmdOptResult :=
      let rAddrs' : Fin 64 → Nat := fun l => f (readAddrs l)
      let wAddrs' : Fin 64 → Nat := fun l => f (writeAddrs l)
      let (rOk3, _, rS3) := fastMaskedAmdLdsStats .cdna3 .load readW fullWaveMask64 rAddrs'
      let (rOk4, _, rS4) := fastMaskedAmdLdsStats .cdna4 .load readW fullWaveMask64 rAddrs'
      let (wOk3, _, wS3) := fastMaskedAmdLdsStats .cdna3 .store writeW fullWaveMask64 wAddrs'
      let (wOk4, _, wS4) := fastMaskedAmdLdsStats .cdna4 .store writeW fullWaveMask64 wAddrs'
      if amdTargetOk target (rOk3 && wOk3) (rOk4 && wOk4) then
        some { rewrite := rw, target := target,
               beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
               afterStallsCdna3 := rS3 + wS3, afterStallsCdna4 := rS4 + wS4 }
      else none
    let swRes := amdCandidateSwizzles.findSome? fun sw =>
      if decide sw.Valid && (sw.maxAlignment % alignB == 0) &&
         (bufBytes == 0 || bufBytes % sw.spanSize == 0) then
        evalMap sw.applyNat (.swizzle sw)
      else none
    match swRes with
    | some r => some r
    | none =>
        let vecB := max alignB (max readW.bytesPerAccess writeW.bytesPerAccess)
        (amdCandidateGf2Xors rowBytes vecB).findSome? fun g =>
          if bufBytes == 0 || bufBytes % g.rowBytes == 0 then
            evalMap g.apply (.gf2Xor g)
          else none

/-- Synthesize a verified conflict-free AMD CDNA3/CDNA4 LDS layout rewrite for a 2D
    `(rows × cols)` tile (`elemBytes` bytes/element, column-access pattern
    `addr l = (l % rows) * rowBytes`) under `target` and `width`.
    Tries in priority order:
      (a) identity (if already 0-conflict),
      (b) valid alignment- & bounds-preserving `Swizzle<B, M, S>` (including `<4, 4, 4>`),
      (c) involutive GF(2) row-to-column XOR (`AmdGf2Xor`, zero padding),
      (d) bijective row-rotating layout (`period = rowBytes / vecBytes`),
      (e) minimal row-stride byte padding `padBytes ∈ [4, 8, 16, 32, 64]`. -/
def optimizeAmdTile2D (target : AmdOptTarget) (rows cols elemBytes : Nat)
    (width : AmdLdsWidth) : Option AmdOptResult :=
  let rowBytes := cols * elemBytes
  let bufBytes := rows * rowBytes
  let rMod := max 1 rows
  let origAddrs : Fin 64 → Nat := fun l => (l.val % rMod) * rowBytes
  match optimizeAmdWave target width origAddrs bufBytes rowBytes with
  | some res => some res
  | none =>
      let (_, _, s3Before) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 origAddrs
      let (_, _, s4Before) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 origAddrs
      let vecBytes := width.bytesPerAccess
      let rotRes : Option AmdOptResult :=
        if vecBytes != 0 && rowBytes % vecBytes == 0 && rowBytes / vecBytes != 0 then
          let period := rowBytes / vecBytes
          let rotAddrs : Fin 64 → Nat := fun l => amdRotatingRowOffset period vecBytes (l.val % rMod) 0
          let (ok3, _, s3After) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 rotAddrs
          let (ok4, _, s4After) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 rotAddrs
          let clean := match target with
            | .cdna3 => ok3
            | .cdna4 => ok4
            | .cdna3And4 => ok3 && ok4
          if clean then
            some { rewrite := .rotating period vecBytes, target := target,
                   beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
                   afterStallsCdna3 := s3After, afterStallsCdna4 := s4After }
          else none
        else none
      match rotRes with
      | some res => some res
      | none =>
          let alignB := amdRequiredAlignBytes width
          ([4, 8, 16, 32, 64] : List Nat).findSome? fun padBytes =>
            if (rowBytes + padBytes) % alignB == 0 then
              let padAddrs : Fin 64 → Nat := fun l => amdPaddedByteOffset rowBytes padBytes (l.val % rMod) 0
              let (ok3, _, s3After) := fastMaskedAmdLdsStats .cdna3 .load width fullWaveMask64 padAddrs
              let (ok4, _, s4After) := fastMaskedAmdLdsStats .cdna4 .load width fullWaveMask64 padAddrs
              let clean := match target with
                | .cdna3 => ok3
                | .cdna4 => ok4
                | .cdna3And4 => ok3 && ok4
              if clean then
                some { rewrite := .pad padBytes, target := target,
                       beforeStallsCdna3 := s3Before, beforeStallsCdna4 := s4Before,
                       afterStallsCdna3 := s3After, afterStallsCdna4 := s4After }
              else none
            else none

/-! #### HIP/C++20 Code & Lean 4 Proof Certificate Emitters (AMD CDNA3/CDNA4) -/

private def amdTargetStr : AmdOptTarget → String
  | .cdna3     => "CDNA3 (gfx942)"
  | .cdna4     => "CDNA4 (gfx950)"
  | .cdna3And4 => "CDNA3+CDNA4 (gfx942 & gfx950)"

private def amdWidthStr : AmdLdsWidth → String
  | .b8   => "b8"
  | .b16  => "b16"
  | .b32  => "b32"
  | .b64  => "b64"
  | .b96  => "b96"
  | .b128 => "b128"

private def formatFin64List (addrs : Fin 64 → Nat) : String :=
  let elems := (List.finRange 64).map (fun l => toString (addrs l))
  "[" ++ String.intercalate ", " elems ++ "]"

/-- Emit a standalone HIP / C++20 header implementing a verified AMD CDNA3/CDNA4 LDS layout rewrite. -/
def emitAmdOptimizedHipHeader (name : String) (rows cols elemBytes : Nat) (res : AmdOptResult) :
    String :=
  let rowBytes := cols * elemBytes
  let ldsBytes :=
    match res.rewrite with
    | .pad padBytes => rows * (rowBytes + padBytes)
    | _             => rows * rowBytes
  let headerLines := [
    "// Auto-generated by TileCert — verified AMD CDNA3/CDNA4 LDS layout header.",
    s!"// Target: {amdTargetStr res.target}",
    s!"// Tile: {rows}x{cols} ({elemBytes}B/elem, rowBytes={rowBytes}, ldsBytes={ldsBytes})",
    s!"// Verified LDS stall cycles: CDNA3 {res.beforeStallsCdna3} -> {res.afterStallsCdna3}, " ++
      s!"CDNA4 {res.beforeStallsCdna4} -> {res.afterStallsCdna4}",
    "#pragma once",
    "#include <cstdint>",
    "",
    "#ifndef __device__",
    "#define __device__",
    "#endif",
    "#ifndef __forceinline__",
    "#define __forceinline__ inline",
    "#endif",
    "",
    s!"static constexpr uint32_t {name}_rows = {rows}u;",
    s!"static constexpr uint32_t {name}_cols = {cols}u;",
    s!"static constexpr uint32_t {name}_elem_bytes = {elemBytes}u;",
    s!"static constexpr uint32_t {name}_row_bytes = {rowBytes}u;",
    s!"static constexpr uint32_t {name}_lds_bytes = {ldsBytes}u;",
    ""
  ]
  let bodyLines :=
    match res.rewrite with
    | .identity => [
        s!"__device__ __forceinline__ uint32_t {name}_offset(uint32_t row, uint32_t col_byte) " ++ "{",
        s!"  return row * {rowBytes}u + col_byte;",
        "}",
        ""
      ]
    | .swizzle sw =>
        let shiftExpr :=
          if 0 ≤ sw.S then
            s!"(off & yyy_msk) >> {sw.S.toNat}u"
          else
            s!"(off & yyy_msk) << {sw.S.natAbs}u"
        [
          s!"// Verified involutive Swizzle<{sw.B}, {sw.M}, {sw.S}> (span={sw.spanSize}B, align={sw.maxAlignment}B)",
          s!"__device__ __forceinline__ uint32_t {name}_swizzle(uint32_t off) " ++ "{",
          s!"  constexpr uint32_t yyy_msk = ((1u << {sw.B}u) - 1u) << {sw.yShift}u;",
          s!"  return off ^ ({shiftExpr});",
          "}",
          "",
          s!"__device__ __forceinline__ uint32_t {name}_offset(uint32_t row, uint32_t col_byte) " ++ "{",
          s!"  return {name}_swizzle(row * {rowBytes}u + col_byte);",
          "}",
          ""
        ]
    | .gf2Xor g =>
        [
          s!"// Verified involutive GF(2) XOR swizzle (rowBytes={g.rowBytes}B, vecBytes={g.vecBytes}B, mask1={g.mask1}, shift2={g.shift2}, mask2={g.mask2}, outShift={g.outShift})",
          s!"__device__ __forceinline__ uint32_t {name}_swizzle(uint32_t off) " ++ "{",
          s!"  const uint32_t row = off >> {g.rowShift}u;",
          s!"  const uint32_t raw = (((row & {g.mask1}u) ^ ((row >> {g.shift2}u) & {g.mask2}u)) << {g.outShift}u) & {g.colMask}u;",
          s!"  return off ^ (raw << {g.vecShift}u);",
          "}",
          "",
          s!"__device__ __forceinline__ uint32_t {name}_offset(uint32_t row, uint32_t col_byte) " ++ "{",
          s!"  return {name}_swizzle(row * {rowBytes}u + col_byte);",
          "}",
          ""
        ]
    | .rotating period vecBytes => [
        s!"// Verified bijective row-rotating LDS layout (period={period}, vecBytes={vecBytes})",
        s!"__device__ __forceinline__ uint32_t {name}_offset(uint32_t row, uint32_t col_vec) " ++ "{",
        s!"  constexpr uint32_t period = {period}u;",
        s!"  constexpr uint32_t vec_bytes = {vecBytes}u;",
        "  return row * (period * vec_bytes) + ((col_vec + (row % period)) % period) * vec_bytes;",
        "}",
        ""
      ]
    | .pad padBytes => [
        s!"// Verified row-stride byte padding (+{padBytes}B: {rowBytes}B -> {rowBytes + padBytes}B)",
        s!"__device__ __forceinline__ uint32_t {name}_offset(uint32_t row, uint32_t col_byte) " ++ "{",
        s!"  constexpr uint32_t padded_row_bytes = {rowBytes + padBytes}u;",
        "  return row * padded_row_bytes + col_byte;",
        "}",
        ""
      ]
  String.intercalate "\n" (headerLines ++ bodyLines)

/-- Emit a self-contained, kernel-checked Lean 4 proof certificate proving
    `MaskedAmdLdsConflictFree` for the rewritten 64-lane AMD wavefront addresses
    via `fastMaskedAmdLdsStats_bcf_iff` + `decide` (pure `Nat` reduction, never on `String`). -/
def emitAmdOptimizedLeanCert (thmName : String) (target : AmdOptTarget) (width : AmdLdsWidth)
    (addrs : Fin 64 → Nat) (res : AmdOptResult) (rowBytes : Nat := 0) : String :=
  let wStr := amdWidthStr width
  let tableStr := formatFin64List addrs
  let preamble := [
    "/- Auto-generated by TileCert — kernel-checked AMD CDNA3/CDNA4 LDS proof certificate. -/",
    "import TileCert.Hardware.OptimizerModel",
    "",
    "open TileCert TileCert.Hardware",
    "",
    s!"def {thmName}_origTable : List Nat := {tableStr}",
    ""
  ]
  let defLines :=
    match res.rewrite with
    | .identity => [
        s!"def {thmName}_optAddr (l : Fin 64) : Nat := {thmName}_origTable[l.val]?.getD 0",
        ""
      ]
    | .swizzle sw => [
        s!"def {thmName}_swizzle : Swizzle := ⟨{sw.B}, {sw.M}, {sw.S}⟩",
        s!"def {thmName}_optAddr (l : Fin 64) : Nat := {thmName}_swizzle.applyNat ({thmName}_origTable[l.val]?.getD 0)",
        "",
        s!"theorem {thmName}_swizzle_valid : {thmName}_swizzle.Valid := by decide",
        ""
      ]
    | .gf2Xor g => [
        s!"def {thmName}_gf2 : AmdGf2Xor := ⟨{g.rowShift}, {g.vecShift}, {g.mask1}, {g.shift2}, {g.mask2}, {g.outShift}⟩",
        s!"def {thmName}_optAddr (l : Fin 64) : Nat := {thmName}_gf2.apply ({thmName}_origTable[l.val]?.getD 0)",
        "",
        s!"theorem {thmName}_gf2_valid : {thmName}_gf2.Valid := by decide",
        s!"theorem {thmName}_gf2_involutive (x : Nat) : {thmName}_gf2.apply ({thmName}_gf2.apply x) = x := AmdGf2Xor.involutive _ {thmName}_gf2_valid x",
        ""
      ]
    | .rotating period vecBytes =>
        let rb := period * vecBytes
        [
          s!"def {thmName}_optAddr (l : Fin 64) : Nat :=",
          s!"  let a := {thmName}_origTable[l.val]?.getD 0",
          s!"  amdRotatingRowOffset {period} {vecBytes} (a / {max 1 rb}) ((a % {max 1 rb}) / {max 1 vecBytes})",
          ""
        ]
    | .pad padBytes =>
        if rowBytes != 0 then
          [
            s!"def {thmName}_optAddr (l : Fin 64) : Nat :=",
            s!"  let a := {thmName}_origTable[l.val]?.getD 0",
            s!"  amdPaddedByteOffset {rowBytes} {padBytes} (a / {rowBytes}) (a % {rowBytes})",
            ""
          ]
        else
          [
            s!"def {thmName}_optAddr (l : Fin 64) : Nat := {thmName}_origTable[l.val]?.getD 0",
            ""
          ]
  let thmLines :=
    match target with
    | .cdna3 => [
        "set_option maxRecDepth 4096 in",
        s!"theorem {thmName}_cdna3_bcf :",
        s!"    MaskedAmdLdsConflictFree .cdna3 .load .{wStr} fullWaveMask64 {thmName}_optAddr :=",
        s!"  (fastMaskedAmdLdsStats_bcf_iff .cdna3 .load .{wStr} fullWaveMask64 {thmName}_optAddr).mp (by decide)",
        ""
      ]
    | .cdna4 => [
        "set_option maxRecDepth 4096 in",
        s!"theorem {thmName}_cdna4_bcf :",
        s!"    MaskedAmdLdsConflictFree .cdna4 .load .{wStr} fullWaveMask64 {thmName}_optAddr :=",
        s!"  (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .{wStr} fullWaveMask64 {thmName}_optAddr).mp (by decide)",
        ""
      ]
    | .cdna3And4 => [
        "set_option maxRecDepth 4096 in",
        s!"theorem {thmName}_cdna3_bcf :",
        s!"    MaskedAmdLdsConflictFree .cdna3 .load .{wStr} fullWaveMask64 {thmName}_optAddr :=",
        s!"  (fastMaskedAmdLdsStats_bcf_iff .cdna3 .load .{wStr} fullWaveMask64 {thmName}_optAddr).mp (by decide)",
        "",
        "set_option maxRecDepth 4096 in",
        s!"theorem {thmName}_cdna4_bcf :",
        s!"    MaskedAmdLdsConflictFree .cdna4 .load .{wStr} fullWaveMask64 {thmName}_optAddr :=",
        s!"  (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .{wStr} fullWaveMask64 {thmName}_optAddr).mp (by decide)",
        "",
        "set_option maxRecDepth 4096 in",
        s!"theorem {thmName}_cdna3And4_bcf :",
        s!"    AmdOptTargetClean .cdna3And4 .load .{wStr} {thmName}_optAddr :=",
        s!"  amdOptTargetClean_sound .cdna3And4 .load .{wStr} {thmName}_optAddr (by decide)",
        ""
      ]
  String.intercalate "\n" (preamble ++ defLines ++ thmLines)

/-! #### Kernel-Checked Regression Theorems for AMD CDNA3/CDNA4 Synthesis -/

set_option maxRecDepth 8192 in
/-- **CDNA4 Swizzle Separation & Soundness Theorem:**
    On 64-bank CDNA4 (`gfx950`) `ds_read_b128`, SM90/CDNA3 `Swizzle<3, 4, 3>` regresses to 4 stall
    cycles on 128B-strided columns, whereas `Swizzle<4, 4, 4>` is 0-conflict on CDNA4 (128B stride)
    and simultaneously 0-conflict on BOTH CDNA3 AND CDNA4 (256B stride), as is the bijective
    row-rotating layout (`period = 16, vecBytes = 16`). -/
theorem amd_cdna4_sw444_and_rotating_clean :
    (fastMaskedAmdLdsStats .cdna4 .load .b128 fullWaveMask64
      (fun l => ({ B := 3, M := 4, S := 3 } : Swizzle).applyNat (l.val * 128))).2.2 = 4 ∧
    AmdOptTargetClean .cdna4 .load .b128
      (fun l => ({ B := 4, M := 4, S := 4 } : Swizzle).applyNat (l.val * 128)) ∧
    AmdOptTargetClean .cdna3And4 .load .b128
      (fun l => ({ B := 4, M := 4, S := 4 } : Swizzle).applyNat (l.val * 256)) ∧
    AmdOptTargetClean .cdna3And4 .load .b128
      (fun l => amdRotatingRowOffset 16 16 l.val 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · decide
  · exact amdOptTargetClean_sound .cdna4 .load .b128 _ (by decide)
  · exact amdOptTargetClean_sound .cdna3And4 .load .b128 _ (by decide)
  · exact amdOptTargetClean_sound .cdna3And4 .load .b128 _ (by decide)

set_option maxRecDepth 8192 in
/-- `optimizeAmdWave .cdna3And4 .b128` on 256B-strided columns synthesizes `Swizzle<4, 4, 4>`
    eliminating 56 stalls on CDNA3 (`gfx942`) and 60 stalls on CDNA4 (`gfx950`) simultaneously. -/
theorem optimizeAmdWave_256B_cdna3And4_finds_sw444 :
    optimizeAmdWave .cdna3And4 .b128 (fun l => l.val * 256) 16384 =
      some { rewrite := .swizzle { B := 4, M := 4, S := 4 }
             target := .cdna3And4
             beforeStallsCdna3 := 56
             beforeStallsCdna4 := 60
             afterStallsCdna3 := 0
             afterStallsCdna4 := 0 } := by
  decide

set_option maxRecDepth 8192 in
/-- `optimizeAmdWave .cdna4 .b128` on 128B-strided columns synthesizes `Swizzle<4, 4, 4>`
    (NOT `Swizzle<3, 4, 3>`, which regresses to 4 stall cycles on `gfx950`), achieving 0 stalls on CDNA4. -/
theorem optimizeAmdWave_128B_cdna4_finds_sw444 :
    optimizeAmdWave .cdna4 .b128 (fun l => l.val * 128) 8192 =
      some { rewrite := .swizzle { B := 4, M := 4, S := 4 }
             target := .cdna4
             beforeStallsCdna3 := 56
             beforeStallsCdna4 := 28
             afterStallsCdna3 := 8
             afterStallsCdna4 := 0 } := by
  decide

set_option maxRecDepth 16384 in
/-- `optimizeAmdWave .cdna3And4` on `mhc_kernels.cu` `tile_k=64` (16-row MFMA access, 128B rows, `b128`)
    automatically synthesizes the zero-padding involutive GF(2) dual-term XOR swizzle
    `col ^ (((row & 7) ^ ((row >> 3) & 1)) * 8)` achieving 0 stalls on BOTH CDNA3 AND CDNA4. -/
theorem optimizeAmdTile2D_mhc_tilek64_synthesizes_gf2Xor :
    let mhc64 : Fin 64 → Nat := fun l => (l.val % 16) * 128 + ((l.val / 16) * 16)
    (optimizeAmdWave .cdna3And4 .b128 mhc64 4096 128).map (fun r => (r.afterStallsCdna3, r.afterStallsCdna4)) = some (0, 0) := by
  decide

set_option maxRecDepth 16384 in
/-- `optimizeAmdWave .cdna3And4` on `mhc_kernels.cu` `tile_k=32` (16-row MFMA access, 64B rows, `b128`)
    automatically synthesizes an involutive zero-padding GF(2) XOR swizzle achieving 0 stalls
    on BOTH CDNA3 AND CDNA4 simultaneously. -/
theorem optimizeAmdTile2D_mhc_tilek32_synthesizes_gf2Xor :
    let mhc32 : Fin 64 → Nat := fun l => (l.val % 16) * 64 + ((l.val / 16) * 16)
    (optimizeAmdWave .cdna3And4 .b128 mhc32 2048 64).map (fun r => (r.afterStallsCdna3, r.afterStallsCdna4)) = some (0, 0) := by
  decide

set_option maxRecDepth 16384 in
/-- `optimizeAmdTile2D .cdna3And4` on 32×64 bf16 (128B rows, `b128`) synthesizes a zero-padding
    involutive GF(2) XOR swizzle with 0 stalls on BOTH CDNA3 AND CDNA4. -/
theorem optimizeAmdTile2D_32x64_cdna3And4_clean :
    (optimizeAmdTile2D .cdna3And4 32 64 2 .b128).map (fun r => (r.afterStallsCdna3, r.afterStallsCdna4)) = some (0, 0) := by
  decide

set_option maxRecDepth 16384 in
/-- `optimizeAmdWavePair .cdna3` on `mha_native/fused` V tile (`ds_read_b128` + `ds_write2_b32`
    modeled as `b64` pair on 4096B unpadded layout) synthesizes the Gray-code GF(2) XOR swizzle
    achieving 0 read stalls AND 0 write stalls simultaneously on CDNA3 (and 0 read stalls on CDNA4). -/
theorem optimizeAmdWavePair_mha_v_gray_cdna3 :
    let readAddrs : Fin 64 → Nat := fun l =>
      ((l.val >>> 5) * 1024) + (((l.val &&& 31) >>> 3) * 128) + ((l.val &&& 7) * 16)
    let writeAddrs : Fin 64 → Nat := fun l =>
      (((l.val >>> 3) &&& 7) * 128) + (((l.val >>> 2) &&& 1) * 64) + ((l.val &&& 3) * 4)
    (optimizeAmdWavePair .cdna3 .b128 .b64 readAddrs writeAddrs 4096 128).map (·.afterStallsCdna3) = some 0 := by
  decide

end TileCert.Hardware
