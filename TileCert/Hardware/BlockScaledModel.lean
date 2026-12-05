/-
  TileCert.Hardware.BlockScaledModel
  ==================================
  Formal model of NVIDIA Blackwell SM100/SM120 block-scaled FP4/FP8 scale-factor (SF)
  layouts (`cutlass::detail::Sm1xxBlockScaledBasicChunk` / `Sm1xxBlockScaledConfig`).

  Primary source:
  - `third_party/cutlass/include/cutlass/detail/sm100_blockscaled_layout.hpp`

  Covers:
  - `NVFP4` (`SFVecSize = 16`, E4M3FN scales; K-tile = 64 elements = 4 scale factors)
  - `MXFP4` / `MXFP6` / `MXFP8` (`SFVecSize = 32`, UE8M0 scales; K-tile = 128 elements = 4 scale factors)
  - Exact 512-byte `(32, 4) × 4` swizzled SF atom (`Shape<Shape<_32,_4>, _4>`, `Stride<Stride<_16,_4>, _1>`)
  - Constructive bijection proofs (`sfAtomOffset` ↔ `sfAtomInverse`) over `[0,128) × [0,4) ↔ [0,512)`
  - Parametric tiled K-major bounds & injectivity theorems for arbitrary `(M, K, L)`
  - Padding / alignment conformance checks catching unpadded `group_k` (e.g., `K = 2880` → 90 vs 92)
    and non-multiple-of-64 `head_size` (e.g., `head_size = 96` on NVFP4) mismatches.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Core

namespace TileCert.Hardware

/-- Supported Blackwell block-scaled quantization formats and their scale-factor vector sizes. -/
inductive BlkScaledFormat where
  | nvfp4  -- SFVecSize = 16 (E4M3FN scale per 16 elements; 4 SFs = 64 K elements)
  | mxfp4  -- SFVecSize = 32 (UE8M0 scale per 32 elements; 4 SFs = 128 K elements)
  | mxfp8  -- SFVecSize = 32 (UE8M0 scale per 32 elements; 4 SFs = 128 K elements)
  deriving Repr, BEq, DecidableEq

/-- Scale-factor vector size (`SFVecSize`) for each Blackwell block-scaled format. -/
def BlkScaledFormat.sfVecSize : BlkScaledFormat → Nat
  | .nvfp4 => 16
  | .mxfp4 => 32
  | .mxfp8 => 32

/-- Canonical CUTLASS `Sm1xxBlockScaledBasicChunk` constants. -/
abbrev sfBlkMN : Nat := 128
abbrev sfBlkK : Nat := 4
abbrev sfAtomBytes : Nat := 512

/-- Ceiling integer division `⌈a / b⌉` (returns `0` when `b = 0`). -/
@[inline] def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

/-- Number of 128-row MN tiles required to cover `mn` rows/columns. -/
@[inline] def numSfMNTiles (mn : Nat) : Nat :=
  ceilDiv mn sfBlkMN

/-- Number of 4-SF K-tiles required to cover `k` elements with vector size `sfVec`. -/
@[inline] def numSfKTiles (k sfVec : Nat) : Nat :=
  ceilDiv k (sfBlkK * sfVec)

/-- Padded MN dimension (`numSfMNTiles mn * 128`). -/
@[inline] def paddedSfMN (mn : Nat) : Nat :=
  numSfMNTiles mn * sfBlkMN

/-- Padded SF-K dimension in scale-factor columns (`numSfKTiles k sfVec * 4`). -/
@[inline] def paddedSfKCols (k sfVec : Nat) : Nat :=
  numSfKTiles k sfVec * sfBlkK

/-- Total padded scale-factor bytes per batch slice for `(mn, k)` with `sfVec`. -/
@[inline] def paddedSfBytesPerBatch (mn k sfVec : Nat) : Nat :=
  numSfMNTiles mn * numSfKTiles k sfVec * sfAtomBytes

/-- Total padded scale-factor bytes across `l` batches. -/
@[inline] def paddedSfTotalBytes (mn k l sfVec : Nat) : Nat :=
  l * paddedSfBytesPerBatch mn k sfVec

/-! ### Exact 512-Byte `Sm1xxBlockScaledBasicChunk` Atom (`((32, 4), 4) : ((16, 4), 1)`) -/

/-- Exact byte offset inside one 512-byte `128 × 4` CUTLASS `SfAtom` for local row `m ∈ [0, 128)`
    and local scale-factor index `s ∈ [0, 4)`:
    `Layout<Shape<Shape<_32, _4>, _4>, Stride<Stride<_16, _4>, _1>>`. -/
@[inline] def sfAtomOffset (m s : Nat) : Nat :=
  (m % 32) * 16 + (m / 32) * 4 + s

/-- Closed-form inverse of `sfAtomOffset`, mapping byte offset `o ∈ [0, 512)` back to `(m, s)`. -/
@[inline] def sfAtomInverse (o : Nat) : Nat × Nat :=
  (((o % 16) / 4) * 32 + o / 16, o % 4)

/-- `sfAtomOffset` maps `[0, 128) × [0, 4)` strictly inside `[0, 512)`. -/
theorem sfAtomOffset_lt_512 {m s : Nat} (hm : m < 128) (hs : s < 4) :
    sfAtomOffset m s < sfAtomBytes := by
  unfold sfAtomOffset sfAtomBytes
  omega

/-- Left-inverse theorem: `sfAtomInverse (sfAtomOffset m s) = (m, s)` for all `m < 128, s < 4`. -/
theorem sfAtomInverse_left {m s : Nat} (hm : m < 128) (hs : s < 4) :
    sfAtomInverse (sfAtomOffset m s) = (m, s) := by
  unfold sfAtomInverse sfAtomOffset
  ext <;> dsimp <;> omega

/-- Right-inverse theorem: `sfAtomOffset` composed with `sfAtomInverse` is the identity on `[0, 512)`. -/
theorem sfAtomInverse_right {o : Nat} (ho : o < 512) :
    let (m, s) := sfAtomInverse o
    m < 128 ∧ s < 4 ∧ sfAtomOffset m s = o := by
  unfold sfAtomInverse sfAtomOffset
  dsimp
  omega

/-- **Atom Bijectivity (Injectivity) Theorem:** distinct `(m, s)` in `[0, 128) × [0, 4)`
    never collide inside a 512-byte `SfAtom`. -/
theorem sfAtomOffset_injective {m1 s1 m2 s2 : Nat}
    (hm1 : m1 < 128) (hs1 : s1 < 4) (hm2 : m2 < 128) (hs2 : s2 < 4)
    (heq : sfAtomOffset m1 s1 = sfAtomOffset m2 s2) :
    m1 = m2 ∧ s1 = s2 := by
  have h1 := sfAtomInverse_left hm1 hs1
  have h2 := sfAtomInverse_left hm2 hs2
  rw [heq] at h1
  rw [h1] at h2
  exact Prod.mk.inj h2

/-- **32-bit TMEM Word Packing Theorem:** for every row `m < 128`, the 4 consecutive K-scale
    factors `s = 0..3` start at a 4-byte aligned offset (`sfAtomOffset m 0 % 4 = 0`) and sit
    contiguously at `base + s`. -/
theorem sfAtomOffset_tmem_word_aligned {m s : Nat} :
    sfAtomOffset m 0 % 4 = 0 ∧ sfAtomOffset m s = sfAtomOffset m 0 + s := by
  unfold sfAtomOffset
  omega

/-- Direct equivalence with our mechanized CuTe `Layout.evalIdx` on `((32, 4), 4) : ((16, 4), 1)`. -/
def sfAtomCuteLayout : TileCert.HTuple.Layout :=
  { shape  := .tuple [.tuple [.atom 32, .atom 4], .atom 4]
    stride := .tuple [.tuple [.atom 16, .atom 4], .atom 1] }

theorem sfAtomCuteLayout_eq_sfAtomOffset (idx : Nat) (h : idx < 512) :
    sfAtomCuteLayout.evalIdx idx = Int.ofNat (sfAtomOffset (idx % 128) (idx / 128)) := by
  simp only [sfAtomCuteLayout, sfAtomOffset, TileCert.HTuple.Layout.evalIdx,
    TileCert.HTuple.idx2crd, TileCert.HTuple.idx2crdList, TileCert.HTuple.crd2offset,
    TileCert.HTuple.crd2offsetList, TileCert.HTuple.size, TileCert.HTuple.sizeList,
    Int.ofNat_eq_natCast]
  omega

/-! ### Full Tiled K-Major `Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA` Layout -/

/-- Exact byte offset produced by CUTLASS `Sm1xxBlockScaledConfig<sfVec>::tile_atom_to_shape_SFA((M, _, K, L))`
    at matrix element coordinate `(m, k, l)` (corresponding to scale-factor column `s = k / sfVec`).
    Matches `tile_to_shape(SfAtom{}, make_shape(M, K, L), Step<_2, _1, _3>{})`. -/
def sfOffsetKMajor (mn k sfVec m kIdx l : Nat) : Nat :=
  let s := kIdx / sfVec
  let nMN := numSfMNTiles mn
  let nK := numSfKTiles k sfVec
  let tileIdx := (l * nMN + m / sfBlkMN) * nK + s / sfBlkK
  tileIdx * sfAtomBytes + sfAtomOffset (m % sfBlkMN) (s % sfBlkK)

/-- Same tiled K-major offset indexed directly by `(m, sfCol, l)` where `sfCol = kIdx / sfVec`. -/
def sfOffsetKMajorBySfCol (mn k sfVec m sfCol l : Nat) : Nat :=
  let nMN := numSfMNTiles mn
  let nK := numSfKTiles k sfVec
  let tileIdx := (l * nMN + m / sfBlkMN) * nK + sfCol / sfBlkK
  tileIdx * sfAtomBytes + sfAtomOffset (m % sfBlkMN) (sfCol % sfBlkK)

theorem sfOffsetKMajor_eq_bySfCol (mn k sfVec m kIdx l : Nat) :
    sfOffsetKMajor mn k sfVec m kIdx l = sfOffsetKMajorBySfCol mn k sfVec m (kIdx / sfVec) l :=
  rfl

private theorem div_lt_ceilDiv {a n b : Nat} (hb : 0 < b) (ha : a < n) :
    a / b < ceilDiv n b := by
  unfold ceilDiv
  have hne : (b == 0) = false := by
    cases b with
    | zero => omega
    | succ _ => rfl
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  rw [Nat.div_lt_iff_lt_mul hb]
  have hdm : b * ((n + b - 1) / b) + (n + b - 1) % b = n + b - 1 := Nat.div_add_mod (n + b - 1) b
  rw [Nat.mul_comm] at hdm
  have hmlt : (n + b - 1) % b < b := Nat.mod_lt _ hb
  omega

/-- **Parametric Bounds Safety Theorem:** for *any* problem dimensions `(mn, k, l)` and `sfVec > 0`,
    every in-bounds coordinate `(m < mn, kIdx < k, batch < l)` lands strictly inside
    `paddedSfTotalBytes mn k l sfVec`. -/
theorem sfOffsetKMajor_lt_total {mn k l sfVec m kIdx batch : Nat}
    (hsfv : 0 < sfVec) (hm : m < mn) (hk : kIdx < k) (hb : batch < l) :
    sfOffsetKMajor mn k sfVec m kIdx batch < paddedSfTotalBytes mn k l sfVec := by
  unfold sfOffsetKMajor paddedSfTotalBytes paddedSfBytesPerBatch
  dsimp only
  have hmTile : m / sfBlkMN < numSfMNTiles mn := div_lt_ceilDiv (by decide) hm
  have h4sfv : 0 < sfBlkK * sfVec := Nat.mul_pos (by decide) hsfv
  have hsTile : (kIdx / sfVec) / sfBlkK < numSfKTiles k sfVec := by
    rw [Nat.div_div_eq_div_mul, Nat.mul_comm]
    exact div_lt_ceilDiv h4sfv hk
  have hatom : sfAtomOffset (m % sfBlkMN) ((kIdx / sfVec) % sfBlkK) < sfAtomBytes :=
    sfAtomOffset_lt_512 (Nat.mod_lt m (by decide)) (Nat.mod_lt _ (by decide))
  have hbm : batch * numSfMNTiles mn + m / sfBlkMN < l * numSfMNTiles mn := by
    have h1 : (batch + 1) * numSfMNTiles mn ≤ l * numSfMNTiles mn := Nat.mul_le_mul_right _ hb
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have htile : (batch * numSfMNTiles mn + m / sfBlkMN) * numSfKTiles k sfVec + (kIdx / sfVec) / sfBlkK <
      l * (numSfMNTiles mn * numSfKTiles k sfVec) := by
    have h1 : (batch * numSfMNTiles mn + m / sfBlkMN + 1) * numSfKTiles k sfVec ≤
        (l * numSfMNTiles mn) * numSfKTiles k sfVec := Nat.mul_le_mul_right _ hbm
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc] at h1
    omega
  have hmul : (((batch * numSfMNTiles mn + m / sfBlkMN) * numSfKTiles k sfVec + (kIdx / sfVec) / sfBlkK) + 1) * sfAtomBytes ≤
      l * (numSfMNTiles mn * numSfKTiles k sfVec * sfAtomBytes) := by
    have h1 := Nat.mul_le_mul_right sfAtomBytes htile
    simpa [Nat.mul_assoc] using h1
  rw [Nat.add_mul, Nat.one_mul] at hmul
  omega

private theorem mul_add_inj {a1 r1 a2 r2 d : Nat}
    (hr1 : r1 < d) (hr2 : r2 < d) (heq : a1 * d + r1 = a2 * d + r2) :
    a1 = a2 ∧ r1 = r2 := by
  have hd : 0 < d := Nat.lt_of_le_of_lt (Nat.zero_le _) hr1
  have hr : r1 = r2 := by
    have h1 : (a1 * d + r1) % d = r1 := by rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hr1]
    have h2 : (a2 * d + r2) % d = r2 := by rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hr2]
    rw [heq] at h1
    exact h1.symm.trans h2
  have ha : a1 = a2 := by
    have h1 : (a1 * d + r1) / d = a1 := by
      rw [Nat.mul_comm a1 d, Nat.mul_add_div hd, Nat.div_eq_of_lt hr1, Nat.add_zero]
    have h2 : (a2 * d + r2) / d = a2 := by
      rw [Nat.mul_comm a2 d, Nat.mul_add_div hd, Nat.div_eq_of_lt hr2, Nat.add_zero]
    rw [heq] at h1
    exact h1.symm.trans h2
  exact ⟨ha, hr⟩

/-- **Parametric Tiled Injectivity Theorem:** across arbitrary `(mn, k, l)` and `sfVec > 0`,
    two distinct scale-factor coordinates `(m1, s1, b1) ≠ (m2, s2, b2)` NEVER collide in
    CUTLASS `Sm1xxBlockScaledConfig`. -/
theorem sfOffsetKMajorBySfCol_injective {mn k l sfVec m1 s1 b1 m2 s2 b2 : Nat}
    (hsfv : 0 < sfVec)
    (hm1 : m1 < mn) (hs1 : s1 < ceilDiv k sfVec) (_hb1 : b1 < l)
    (hm2 : m2 < mn) (hs2 : s2 < ceilDiv k sfVec) (_hb2 : b2 < l)
    (heq : sfOffsetKMajorBySfCol mn k sfVec m1 s1 b1 = sfOffsetKMajorBySfCol mn k sfVec m2 s2 b2) :
    m1 = m2 ∧ s1 = s2 ∧ b1 = b2 := by
  unfold sfOffsetKMajorBySfCol at heq
  dsimp only at heq
  have ha1 : sfAtomOffset (m1 % sfBlkMN) (s1 % sfBlkK) < sfAtomBytes :=
    sfAtomOffset_lt_512 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  have ha2 : sfAtomOffset (m2 % sfBlkMN) (s2 % sfBlkK) < sfAtomBytes :=
    sfAtomOffset_lt_512 (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
  rcases mul_add_inj ha1 ha2 heq with ⟨ht_eq, ha_eq⟩
  rcases sfAtomOffset_injective (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide))
      (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) ha_eq with ⟨hm_mod, hs_mod⟩
  have hmT1 : m1 / sfBlkMN < numSfMNTiles mn := div_lt_ceilDiv (by decide) hm1
  have hmT2 : m2 / sfBlkMN < numSfMNTiles mn := div_lt_ceilDiv (by decide) hm2
  have h4sfv : 0 < sfBlkK * sfVec := Nat.mul_pos (by decide) hsfv
  have hceil_lt : ∀ s, s < ceilDiv k sfVec → s / sfBlkK < numSfKTiles k sfVec := by
    intro s hs
    have hmul_lt : s * sfVec < k := by
      unfold ceilDiv at hs
      have hne : (sfVec == 0) = false := by cases sfVec with | zero => omega | succ _ => rfl
      simp only [hne, Bool.false_eq_true, ↓reduceIte] at hs
      have hdm : sfVec * ((k + sfVec - 1) / sfVec) + (k + sfVec - 1) % sfVec = k + sfVec - 1 :=
        Nat.div_add_mod (k + sfVec - 1) sfVec
      rw [Nat.mul_comm] at hdm
      have hmlt := Nat.mod_lt (k + sfVec - 1) hsfv
      have hle : (s + 1) * sfVec ≤ ((k + sfVec - 1) / sfVec) * sfVec := Nat.mul_le_mul_right sfVec hs
      rw [Nat.add_mul, Nat.one_mul] at hle
      omega
    have hdiv_eq : (s * sfVec) / (sfBlkK * sfVec) = s / sfBlkK := by
      rw [Nat.mul_comm sfBlkK sfVec, ← Nat.div_div_eq_div_mul, Nat.mul_div_cancel s hsfv]
    rw [← hdiv_eq]
    exact div_lt_ceilDiv h4sfv hmul_lt
  have hsT1 : s1 / sfBlkK < numSfKTiles k sfVec := hceil_lt s1 hs1
  have hsT2 : s2 / sfBlkK < numSfKTiles k sfVec := hceil_lt s2 hs2
  rcases mul_add_inj hsT1 hsT2 ht_eq with ⟨hbm_eq, hs_div⟩
  rcases mul_add_inj hmT1 hmT2 hbm_eq with ⟨hb_eq, hm_div⟩
  refine ⟨?_, ?_, hb_eq⟩
  · have h1 := Nat.div_add_mod m1 128
    have h2 := Nat.div_add_mod m2 128
    dsimp [sfBlkMN] at hm_div hm_mod
    omega
  · have h1 := Nat.div_add_mod s1 4
    have h2 := Nat.div_add_mod s2 4
    dsimp [sfBlkK] at hs_div hs_mod
    omega

/-! ### Real-World Padding & Alignment Conformance Checks -/

/-- Exact K-alignment condition for zero scale-factor column padding mismatch:
    `K` is divisible by `4 * sfVec` (`64` for NVFP4, `128` for MXFP4/MXFP8). -/
def SfKAligned (k sfVec : Nat) : Prop :=
  0 < sfVec ∧ k % (sfBlkK * sfVec) = 0

instance instDecidableSfKAligned (k sfVec : Nat) : Decidable (SfKAligned k sfVec) := by
  unfold SfKAligned; infer_instance

/-- **GPT-OSS `K = 2880` MXFP4/MXFP8 Padding Divergence Theorem:**
    For `K = 2880` and `sfVec = 32`, unpadded `group_k = 2880 / 32 = 90` is NOT divisible by `4`,
    so `Sm1xxBlockScaledConfig<32>` pads SF-K to `92` columns (`23` tiles × 4). Using unpadded
    row stride `90 * 128 = 11520` diverges from CUTLASS's `92 * 128 = 11776` starting at `m = 128`! -/
theorem gpt_oss_k2880_mxfp4_sf_padding_divergence :
    ¬ SfKAligned 2880 32 ∧
    paddedSfKCols 2880 32 = 92 ∧
    2880 / 32 = 90 ∧
    sfOffsetKMajor 256 2880 32 128 0 0 = 11776 ∧
    11776 ≠ 128 * (2880 / 32) := by
  decide

/-- **NVFP4 `head_size = 96` Alignment Failure Theorem:**
    For NVFP4 (`sfVec = 16`), a 4-SF K-tile spans `4 * 16 = 64` elements.
    `head_size = 96` is NOT aligned (`96 % 64 = 32 ≠ 0`, padded SF-K = 8 vs unpadded 6),
    whereas `head_size ∈ {64, 128, 256}` are exact multiples with zero padding drift. -/
theorem nvfp4_head_size_alignment_separation :
    ¬ SfKAligned 96 16 ∧
    SfKAligned 64 16 ∧
    SfKAligned 128 16 ∧
    SfKAligned 256 16 := by
  decide

/-- Configuration record for executable CLI validation (`tilecert check --sf`). -/
structure BlkScaledSpec where
  fmt          : BlkScaledFormat
  mn           : Nat
  k            : Nat
  batches      : Nat := 1
  strideSfK    : Option Nat := none  -- optional user SF-K column count to check against paddedSfKCols
  bufBytes     : Option Nat := none  -- optional user buffer size to check against paddedSfTotalBytes
  deriving Repr, BEq, DecidableEq

/-- Executable Blackwell block-scaled SF conformance validator. -/
def checkBlkScaledSpec (spec : BlkScaledSpec) : Except String String :=
  let sfVec := spec.fmt.sfVecSize
  let reqMN := paddedSfMN spec.mn
  let reqSFK := paddedSfKCols spec.k sfVec
  let reqBytes := paddedSfTotalBytes spec.mn spec.k spec.batches sfVec
  if spec.mn == 0 || spec.k == 0 || spec.batches == 0 then
    .error "M/N, K, and batches must all be positive"
  else
    match spec.strideSfK with
    | some userSfK =>
        if userSfK != reqSFK then
          .error s!"SF-K stride mismatch: user strideSfK={userSfK} != required paddedSfKCols={reqSFK} (for K={spec.k}, sfVec={sfVec}, 4-SF tile={4 * sfVec})"
        else
          match spec.bufBytes with
          | some bb =>
              if bb < reqBytes then
                .error s!"SF buffer OOB: bufBytes={bb} < required paddedSfTotalBytes={reqBytes} (paddedMN={reqMN}, paddedSFK={reqSFK}, batches={spec.batches})"
              else
                .ok s!"valid {repr spec.fmt} SF layout (paddedMN={reqMN}, paddedSFK={reqSFK}, totalBytes={reqBytes})"
          | none =>
              .ok s!"valid {repr spec.fmt} SF layout (paddedMN={reqMN}, paddedSFK={reqSFK}, totalBytes={reqBytes})"
    | none =>
        match spec.bufBytes with
        | some bb =>
            if bb < reqBytes then
              .error s!"SF buffer OOB: bufBytes={bb} < required paddedSfTotalBytes={reqBytes} (paddedMN={reqMN}, paddedSFK={reqSFK}, batches={spec.batches})"
            else
              .ok s!"valid {repr spec.fmt} SF layout (paddedMN={reqMN}, paddedSFK={reqSFK}, totalBytes={reqBytes})"
        | none =>
            if spec.k % (sfBlkK * sfVec) != 0 then
              .error s!"unaligned K={spec.k} for {repr spec.fmt} (sfVec={sfVec}): K % {sfBlkK * sfVec} = {spec.k % (sfBlkK * sfVec)} != 0 (requires paddedSFK={reqSFK}, totalBytes={reqBytes})"
            else
              .ok s!"valid aligned {repr spec.fmt} SF layout (paddedMN={reqMN}, paddedSFK={reqSFK}, totalBytes={reqBytes})"

end TileCert.Hardware
