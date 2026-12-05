/-
  TileCert.Hardware.BoundsModel
  =============================
  Symbolic in-bounds memory safety & 32-bit index overflow-freedom model for GPU kernels
  (global memory and swizzled shared memory).

  Highlights:
  - `InBounds`, `WarpInBounds`, `NoOverflowI32`, `NoOverflowU32`, `WarpNoOverflowI32`,
    `WarpNoOverflowU32` with decidable instances.
  - **`SwizzlePreservesBounds`**: for *any* `Swizzle<B, M, S>`, whenever a shared-memory
    buffer size `bufBytes` is a multiple of `sw.spanSize` (`2^(M + B + |S|)`, e.g.,
    1024B for SM90 `SW128`, 512B for SM100 `SW128_32B`), swizzling an in-bounds address
    `x < bufBytes` ALWAYS stays strictly within `[0, bufBytes)`!
  - **`SwizzlePreservesInBounds`** / **`SwizzlePreservesWarpInBounds`**: extends bounds
    preservation to multi-byte vector accesses (`accessBytes ≤ sw.maxAlignment`, e.g.,
    16B `b128`/`ldmatrix` accesses under SM90 `SW128` or 32B accesses under SM100
    `SW128_32B`), proving that swizzling preserves `M`-bit base alignment and never
    crosses the buffer end.
  - **`SwizzlePreservesNoOverflowI32`** / **`SwizzlePreservesNoOverflowU32`**: proves
    swizzling never overflows signed/unsigned 32-bit addressing.
  - Nonlinear 2D/3D symbolic tensor-indexing lemmas (`linearIdx2D_lt`, `linearIdx3D_lt`,
    `linearIdx2D_inBounds`) for dynamic `(M, N, K)` GPU kernels.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Hardware.BankModel

namespace TileCert.Hardware

/-! ### Declarative Memory-Safety & Overflow-Freedom Predicates -/

/-- Single access starting at byte offset `off` of width `accessBytes` fits inside `[0, bufBytes)`. -/
def InBounds (bufBytes : Nat) (off : Nat) (accessBytes : Nat) : Prop :=
  off + accessBytes ≤ bufBytes

/-- Byte offset fits strictly inside unsigned 32-bit addressing (`< 2^32`). -/
def NoOverflowU32 (off : Nat) : Prop :=
  off < 2 ^ 32

/-- Byte offset fits strictly inside signed 32-bit addressing (`< 2^31`, avoiding PTX `s32` wrap). -/
def NoOverflowI32 (off : Nat) : Prop :=
  off < 2 ^ 31

/-- Every lane of a 32-thread warp accesses `[addr l, addr l + accessBytes) ⊆ [0, bufBytes)`. -/
def WarpInBounds (bufBytes accessBytes : Nat) (addr : Fin 32 → Nat) : Prop :=
  ∀ l : Fin 32, addr l + accessBytes ≤ bufBytes

/-- Every lane's byte offset fits strictly inside signed 32-bit integer range (`< 2^31`). -/
def WarpNoOverflowI32 (addr : Fin 32 → Nat) : Prop :=
  ∀ l : Fin 32, addr l < 2 ^ 31

/-- Every lane's byte offset fits strictly inside unsigned 32-bit integer range (`< 2^32`). -/
def WarpNoOverflowU32 (addr : Fin 32 → Nat) : Prop :=
  ∀ l : Fin 32, addr l < 2 ^ 32

instance instDecidableInBounds (bufBytes off accessBytes : Nat) :
    Decidable (InBounds bufBytes off accessBytes) :=
  inferInstanceAs (Decidable (off + accessBytes ≤ bufBytes))

instance instDecidableNoOverflowU32 (off : Nat) : Decidable (NoOverflowU32 off) :=
  inferInstanceAs (Decidable (off < 2 ^ 32))

instance instDecidableNoOverflowI32 (off : Nat) : Decidable (NoOverflowI32 off) :=
  inferInstanceAs (Decidable (off < 2 ^ 31))

instance instDecidableWarpInBounds (bufBytes accessBytes : Nat) (addr : Fin 32 → Nat) :
    Decidable (WarpInBounds bufBytes accessBytes addr) :=
  decidable_of_iff
    ((List.finRange 32).all (fun l => decide (addr l + accessBytes ≤ bufBytes)) = true)
    (by simp [WarpInBounds, List.all_eq_true, List.mem_finRange])

instance instDecidableWarpNoOverflowI32 (addr : Fin 32 → Nat) :
    Decidable (WarpNoOverflowI32 addr) :=
  decidable_of_iff
    ((List.finRange 32).all (fun l => decide (addr l < 2 ^ 31)) = true)
    (by simp [WarpNoOverflowI32, List.all_eq_true, List.mem_finRange])

instance instDecidableWarpNoOverflowU32 (addr : Fin 32 → Nat) :
    Decidable (WarpNoOverflowU32 addr) :=
  decidable_of_iff
    ((List.finRange 32).all (fun l => decide (addr l < 2 ^ 32)) = true)
    (by simp [WarpNoOverflowU32, List.all_eq_true, List.mem_finRange])

/-! ### Bit-Level Helpers & Swizzle Bounds Preservation Theorems -/

private theorem spanSize_eq_pow (sw : Swizzle) : sw.spanSize = 2 ^ sw.windowBits := by
  unfold Swizzle.spanSize
  simp [Nat.shiftLeft_eq]

private theorem maxAlignment_eq_pow (sw : Swizzle) : sw.maxAlignment = 2 ^ sw.M := by
  unfold Swizzle.maxAlignment
  simp [Nat.shiftLeft_eq]

private theorem testBit_false_of_lt_pow {n i : Nat} (h : n < 2 ^ i) : n.testBit i = false := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.div_eq_of_lt h]
  decide

private theorem testBit_yyyMskNat' (sw : Swizzle) (i : Nat) :
    sw.yyyMskNat.testBit i = (decide (sw.yShift ≤ i) && decide (i < sw.yShift + sw.B)) := by
  unfold Swizzle.yyyMskNat
  rw [Nat.testBit_shiftLeft]
  by_cases hge : sw.yShift ≤ i
  · have hpow : 1 <<< sw.B = 2 ^ sw.B := by simp [Nat.shiftLeft_eq]
    rw [hpow, Nat.testBit_two_pow_sub_one]
    have hiff : (i - sw.yShift < sw.B) ↔ (i < sw.yShift + sw.B) := by omega
    simp [hge, hiff]
  · simp [hge]

private theorem shiftrNat_and_yyyMsk_testBit_high (sw : Swizzle) (x i : Nat)
    (hi : sw.windowBits ≤ i) :
    (Swizzle.shiftrNat (x &&& sw.yyyMskNat) sw.S).testBit i = false := by
  unfold Swizzle.shiftrNat Swizzle.windowBits at *
  by_cases hs : 0 ≤ sw.S
  · have hto : sw.S.toNat = sw.S.natAbs := by omega
    simp only [hs, ↓reduceIte, Nat.testBit_shiftRight, Nat.testBit_and, testBit_yyyMskNat',
               Swizzle.yShift]
    have hnot : ¬ (sw.S.toNat + i < sw.M + sw.S.toNat + sw.B) := by omega
    simp [hnot]
  · simp only [hs, ↓reduceIte, Nat.testBit_shiftLeft, Nat.testBit_and, testBit_yyyMskNat',
               Swizzle.yShift]
    by_cases hge : sw.S.natAbs ≤ i
    · have hnot : ¬ (i - sw.S.natAbs < sw.M + sw.B) := by omega
      simp [hge, hnot]
    · simp [hge]

private theorem shiftrNat_and_yyyMsk_testBit_low (sw : Swizzle) (x i : Nat)
    (hi : i < sw.M) :
    (Swizzle.shiftrNat (x &&& sw.yyyMskNat) sw.S).testBit i = false := by
  unfold Swizzle.shiftrNat
  by_cases hs : 0 ≤ sw.S
  · simp only [hs, ↓reduceIte, Nat.testBit_shiftRight, Nat.testBit_and, testBit_yyyMskNat',
               Swizzle.yShift]
    have hnot : ¬ (sw.M + sw.S.toNat ≤ sw.S.toNat + i) := by omega
    simp [hnot]
  · simp only [hs, ↓reduceIte, Nat.testBit_shiftLeft, Nat.testBit_and, testBit_yyyMskNat',
               Swizzle.yShift]
    by_cases hge : sw.S.natAbs ≤ i
    · have hnot : ¬ (sw.M ≤ i - sw.S.natAbs) := by omega
      simp [hge, hnot]
    · simp [hge]

/-- Applying a `Swizzle` to any offset strictly below `sw.spanSize` stays strictly below `sw.spanSize`. -/
theorem swizzle_applyNat_lt_span (sw : Swizzle) (a : Nat) (ha : a < sw.spanSize) :
    sw.applyNat a < sw.spanSize := by
  rw [spanSize_eq_pow] at ha ⊢
  unfold Swizzle.applyNat
  have heq : (a ^^^ Swizzle.shiftrNat (a &&& sw.yyyMskNat) sw.S) =
      (a ^^^ Swizzle.shiftrNat (a &&& sw.yyyMskNat) sw.S) % 2 ^ sw.windowBits := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow]
    by_cases hi : i < sw.windowBits
    · simp [hi]
    · have hge : sw.windowBits ≤ i := by omega
      have hle : 2 ^ sw.windowBits ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hge
      have h1 : a.testBit i = false := testBit_false_of_lt_pow (Nat.lt_of_lt_of_le ha hle)
      have h2 := shiftrNat_and_yyyMsk_testBit_high sw a i hge
      simp [hi, Nat.testBit_xor, h1, h2]
  rw [heq]
  exact Nat.mod_lt _ (Nat.two_pow_pos sw.windowBits)

/-- Applying any `Swizzle` preserves all low `M` bits (`x % sw.maxAlignment`). -/
theorem swizzle_applyNat_mod_maxAlignment (sw : Swizzle) (x : Nat) :
    sw.applyNat x % sw.maxAlignment = x % sw.maxAlignment := by
  rw [maxAlignment_eq_pow]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hi : i < sw.M
  · unfold Swizzle.applyNat
    rw [Nat.testBit_xor, shiftrNat_and_yyyMsk_testBit_low sw x i hi]
    simp [hi]
  · simp [hi]

/-- **Headline Swizzle Bounds Preservation Theorem (`SwizzlePreservesBounds`):**
    If a shared-memory buffer size `bufBytes` is a multiple of `sw.spanSize` (`2^(M + B + |S|)`,
    e.g., 1024B for SM90 `SW128`, 512B for SM100 `SW128_32B`) and `x < bufBytes`, then
    `sw.applyNat x < bufBytes`. Swizzling NEVER pushes an in-bounds address out-of-bounds! -/
theorem SwizzlePreservesBounds (sw : Swizzle) (bufBytes x : Nat)
    (hdiv : bufBytes % sw.spanSize = 0)
    (hx : x < bufBytes) :
    sw.applyNat x < bufBytes := by
  have hpos : 0 < sw.spanSize := by
    rw [spanSize_eq_pow]
    exact Nat.two_pow_pos sw.windowBits
  let S := sw.spanSize
  let q := x / S
  let r := x % S
  have hx_eq : x = q * S + r := by
    have h := Nat.div_add_mod x S
    rw [Nat.mul_comm] at h
    exact h.symm
  have hr : r < S := Nat.mod_lt x hpos
  have hq_align : (q * S) % S = 0 := Nat.mul_mod_left q S
  have hsw : sw.applyNat x = q * S + sw.applyNat r := by
    calc sw.applyNat x = sw.applyNat (q * S + r) := by rw [hx_eq]
      _ = q * S + sw.applyNat r := swizzle_applyNat_add_aligned sw (q * S) r hq_align hr
  have hsw_r : sw.applyNat r < S := swizzle_applyNat_lt_span sw r hr
  have hbuf_eq : bufBytes = (bufBytes / S) * S := by
    have h := Nat.div_add_mod bufBytes S
    rw [hdiv, Nat.add_zero, Nat.mul_comm] at h
    exact h.symm
  have hq_lt : q < bufBytes / S := by
    have h1 : q * S < (bufBytes / S) * S := by
      have : q * S ≤ x := by rw [hx_eq]; exact Nat.le_add_right _ _
      rw [← hbuf_eq]
      exact Nat.lt_of_le_of_lt this hx
    exact Nat.lt_of_mul_lt_mul_right h1
  have hstep : (q + 1) * S ≤ bufBytes := by
    rw [hbuf_eq]
    exact Nat.mul_le_mul_right S hq_lt
  rw [Nat.add_mul, Nat.one_mul] at hstep
  rw [hsw]
  omega

private theorem maxAlignment_dvd_spanSize (sw : Swizzle) : sw.maxAlignment ∣ sw.spanSize := by
  rw [maxAlignment_eq_pow, spanSize_eq_pow]
  have hle : sw.M ≤ sw.windowBits := by
    unfold Swizzle.windowBits
    omega
  have hpow : 2 ^ sw.windowBits = 2 ^ sw.M * 2 ^ (sw.windowBits - sw.M) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  rw [hpow]
  exact Nat.dvd_mul_right _ _

/-- **Vectorized Swizzled Access Bounds Preservation:**
    If `bufBytes` is a multiple of `sw.spanSize`, `x < bufBytes`, and the access stays within
    a single untouched `sw.maxAlignment`-byte (`2^M`) atom (`x % sw.maxAlignment + accessBytes ≤
    sw.maxAlignment` — covering both full-atom 16B SM90 `SW128` accesses and half-atom 16B
    accesses inside a 32B SM100 `SW128_32B` atom), then the entire swizzled access
    `[sw.applyNat x, sw.applyNat x + accessBytes)` stays within `bufBytes`! -/
theorem SwizzlePreservesInBounds (sw : Swizzle) (bufBytes x accessBytes : Nat)
    (hdiv : bufBytes % sw.spanSize = 0)
    (hx : x < bufBytes)
    (hwithin : x % sw.maxAlignment + accessBytes ≤ sw.maxAlignment) :
    InBounds bufBytes (sw.applyNat x) accessBytes := by
  unfold InBounds
  have hlt : sw.applyNat x < bufBytes := SwizzlePreservesBounds sw bufBytes x hdiv hx
  have hswMod : sw.applyNat x % sw.maxAlignment = x % sw.maxAlignment :=
    swizzle_applyNat_mod_maxAlignment sw x
  have hbufAlign : bufBytes % sw.maxAlignment = 0 :=
    Nat.mod_eq_zero_of_dvd (Nat.dvd_trans (maxAlignment_dvd_spanSize sw) (Nat.dvd_of_mod_eq_zero hdiv))
  have hq1 : sw.applyNat x = (sw.applyNat x / sw.maxAlignment) * sw.maxAlignment +
      sw.applyNat x % sw.maxAlignment := by
    have h := Nat.div_add_mod (sw.applyNat x) sw.maxAlignment
    rw [Nat.mul_comm] at h
    exact h.symm
  have hq2 : bufBytes = (bufBytes / sw.maxAlignment) * sw.maxAlignment := by
    have h := Nat.div_add_mod bufBytes sw.maxAlignment
    rw [hbufAlign, Nat.add_zero, Nat.mul_comm] at h
    exact h.symm
  have hqlt : sw.applyNat x / sw.maxAlignment < bufBytes / sw.maxAlignment := by
    have h1 : (sw.applyNat x / sw.maxAlignment) * sw.maxAlignment < (bufBytes / sw.maxAlignment) * sw.maxAlignment := by
      have : (sw.applyNat x / sw.maxAlignment) * sw.maxAlignment ≤ sw.applyNat x := by omega
      rw [← hq2]
      exact Nat.lt_of_le_of_lt this hlt
    exact Nat.lt_of_mul_lt_mul_right h1
  have hstep : (sw.applyNat x / sw.maxAlignment + 1) * sw.maxAlignment ≤ bufBytes := by
    rw [hq2]
    exact Nat.mul_le_mul_right sw.maxAlignment hqlt
  rw [Nat.add_mul, Nat.one_mul] at hstep
  omega

/-- Warp-level swizzled bounds preservation (`WarpInBounds`). -/
theorem SwizzlePreservesWarpInBounds (sw : Swizzle) (bufBytes accessBytes : Nat)
    (addr : Fin 32 → Nat)
    (hdiv : bufBytes % sw.spanSize = 0)
    (hbound : ∀ l : Fin 32, addr l < bufBytes)
    (hwithin : ∀ l : Fin 32, addr l % sw.maxAlignment + accessBytes ≤ sw.maxAlignment) :
    WarpInBounds bufBytes accessBytes (fun l => sw.applyNat (addr l)) := fun l =>
  SwizzlePreservesInBounds sw bufBytes (addr l) accessBytes hdiv (hbound l) (hwithin l)

/-- Swizzling preserves signed 32-bit overflow freedom (`< 2^31`) whenever `sw.windowBits ≤ 31`. -/
theorem SwizzlePreservesNoOverflowI32 (sw : Swizzle) (x : Nat)
    (hwin : sw.windowBits ≤ 31)
    (hx : NoOverflowI32 x) :
    NoOverflowI32 (sw.applyNat x) := by
  unfold NoOverflowI32 at *
  have hdiv : 2 ^ 31 % sw.spanSize = 0 := by
    rw [spanSize_eq_pow]
    have hpow : 2 ^ 31 = 2 ^ sw.windowBits * 2 ^ (31 - sw.windowBits) := by
      rw [← Nat.pow_add]
      congr 1
      omega
    rw [hpow]
    exact Nat.mul_mod_right _ _
  exact SwizzlePreservesBounds sw (2 ^ 31) x hdiv hx

/-- Swizzling preserves unsigned 32-bit overflow freedom (`< 2^32`) whenever `sw.windowBits ≤ 32`. -/
theorem SwizzlePreservesNoOverflowU32 (sw : Swizzle) (x : Nat)
    (hwin : sw.windowBits ≤ 32)
    (hx : NoOverflowU32 x) :
    NoOverflowU32 (sw.applyNat x) := by
  unfold NoOverflowU32 at *
  have hdiv : 2 ^ 32 % sw.spanSize = 0 := by
    rw [spanSize_eq_pow]
    have hpow : 2 ^ 32 = 2 ^ sw.windowBits * 2 ^ (32 - sw.windowBits) := by
      rw [← Nat.pow_add]
      congr 1
      omega
    rw [hpow]
    exact Nat.mul_mod_right _ _
  exact SwizzlePreservesBounds sw (2 ^ 32) x hdiv hx

/-- Warp-level signed 32-bit overflow preservation across swizzling. -/
theorem SwizzlePreservesWarpNoOverflowI32 (sw : Swizzle) (addr : Fin 32 → Nat)
    (hwin : sw.windowBits ≤ 31)
    (hno : WarpNoOverflowI32 addr) :
    WarpNoOverflowI32 (fun l => sw.applyNat (addr l)) := fun l =>
  SwizzlePreservesNoOverflowI32 sw (addr l) hwin (hno l)

/-- Warp-level unsigned 32-bit overflow preservation across swizzling. -/
theorem SwizzlePreservesWarpNoOverflowU32 (sw : Swizzle) (addr : Fin 32 → Nat)
    (hwin : sw.windowBits ≤ 32)
    (hno : WarpNoOverflowU32 addr) :
    WarpNoOverflowU32 (fun l => sw.applyNat (addr l)) := fun l =>
  SwizzlePreservesNoOverflowU32 sw (addr l) hwin (hno l)

/-! ### Symbolic 2D / 3D Tensor Indexing Bounds & Overflow Lemmas -/

/-- Row-major 2D index bound: `m < M` and `n < N` imply `m * N + n < M * N`. -/
theorem linearIdx2D_lt {m M n N : Nat} (hm : m < M) (hn : n < N) :
    m * N + n < M * N := by
  have h1 : (m + 1) * N ≤ M * N := Nat.mul_le_mul_right N hm
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-- Row-major 2D byte-level `InBounds`: `(m * N + n) * elem + elem ≤ M * N * elem`. -/
theorem linearIdx2D_inBounds {m M n N elem : Nat} (hm : m < M) (hn : n < N) :
    InBounds (M * N * elem) ((m * N + n) * elem) elem := by
  unfold InBounds
  have hlt : m * N + n < M * N := linearIdx2D_lt hm hn
  have h1 : (m * N + n + 1) * elem ≤ M * N * elem := Nat.mul_le_mul_right elem hlt
  rw [Nat.add_mul, Nat.one_mul] at h1
  exact h1

/-- Row-major 3D index bound: `b < B`, `m < M`, `n < N` imply `(b * M + m) * N + n < B * M * N`. -/
theorem linearIdx3D_lt {b B m M n N : Nat} (hb : b < B) (hm : m < M) (hn : n < N) :
    (b * M + m) * N + n < B * M * N := by
  have hbm : b * M + m < B * M := linearIdx2D_lt hb hm
  exact linearIdx2D_lt hbm hn

/-- Monotonicity helper for proving `NoOverflowI32` / `NoOverflowU32` on symbolic product bounds. -/
theorem mul_le_mul_of_le {a A b B : Nat} (ha : a ≤ A) (hb : b ≤ B) :
    a * b ≤ A * B :=
  Nat.mul_le_mul ha hb

/-! ### Natural Vector Alignment Trap Safety (`cudaErrorMisalignedAddress` / XID 13) -/

/-- Natural alignment predicate: byte offset `off` is a multiple of `alignBytes`
    (e.g., 8B for `v2`/64-bit, 16B for `v4`/`b128`/`ldmatrix`/`stmatrix`, 32B for `v8`/`b256`). -/
def AlignedAccess (alignBytes : Nat) (off : Nat) : Prop :=
  off % alignBytes = 0

/-- Every lane in a 32-thread warp satisfies natural `alignBytes` alignment. -/
def WarpAligned (alignBytes : Nat) (addr : Fin 32 → Nat) : Prop :=
  ∀ l : Fin 32, addr l % alignBytes = 0

instance instDecidableAlignedAccess (alignBytes off : Nat) :
    Decidable (AlignedAccess alignBytes off) :=
  inferInstanceAs (Decidable (off % alignBytes = 0))

instance instDecidableWarpAligned (alignBytes : Nat) (addr : Fin 32 → Nat) :
    Decidable (WarpAligned alignBytes addr) :=
  decidable_of_iff
    ((List.finRange 32).all (fun l => decide (addr l % alignBytes = 0)) = true)
    (by simp [WarpAligned, List.all_eq_true, List.mem_finRange])

/-- **Swizzle Alignment Preservation Theorem:**
    Any `Swizzle<B, M, S>` leaves the low `M` bits untouched (`sw.maxAlignment = 2^M`), so it
    preserves alignment to any `alignBytes ∣ sw.maxAlignment` (e.g., `16B` whenever `4 ≤ M`,
    `32B` whenever `5 ≤ M`). -/
theorem SwizzlePreservesAlignment (sw : Swizzle) (alignBytes x : Nat)
    (hdvd : alignBytes ∣ sw.maxAlignment)
    (halign : AlignedAccess alignBytes x) :
    AlignedAccess alignBytes (sw.applyNat x) := by
  unfold AlignedAccess at *
  have hmod : sw.applyNat x % sw.maxAlignment = x % sw.maxAlignment := by
    rw [maxAlignment_eq_pow]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hi : i < sw.M
    · simp only [hi, decide_true, Bool.true_and]
      unfold Swizzle.applyNat
      rw [Nat.testBit_xor, shiftrNat_and_yyyMsk_testBit_low sw x i hi, Bool.xor_false]
    · simp [hi]
  have h1 : (sw.applyNat x % sw.maxAlignment) % alignBytes = sw.applyNat x % alignBytes :=
    Nat.mod_mod_of_dvd (sw.applyNat x) hdvd
  have h2 : (x % sw.maxAlignment) % alignBytes = x % alignBytes :=
    Nat.mod_mod_of_dvd x hdvd
  rw [← h1, hmod, h2, halign]

/-- Warp-level alignment preservation across any valid swizzle with `alignBytes ∣ 2^M`. -/
theorem SwizzlePreservesWarpAligned (sw : Swizzle) (alignBytes : Nat) (addr : Fin 32 → Nat)
    (hdvd : alignBytes ∣ sw.maxAlignment)
    (halign : WarpAligned alignBytes addr) :
    WarpAligned alignBytes (fun l => sw.applyNat (addr l)) := fun l =>
  SwizzlePreservesAlignment sw alignBytes (addr l) hdvd (halign l)

/-- **FlashAttention #3309 XID-13 Separation Theorem:**
    `Swizzle<3, 3, 3>` (`M = 3`, 8B base) breaks 16B natural vector alignment at `off = 64`
    (`applyNat 64 = 72`, `72 % 16 = 8 ≠ 0`, causing real H100 `cudaErrorMisalignedAddress`),
    whereas `Swizzle<3, 4, 3>` (`M = 4`, 16B base) preserves 16B alignment for *all* `x`. -/
theorem sw333_breaks_16B_alignment_vs_sw343 :
    (¬ AlignedAccess 16 (({ B := 3, M := 3, S := 3 } : Swizzle).applyNat 64)) ∧
    (∀ x : Nat, AlignedAccess 16 x → AlignedAccess 16 (HardwareAtoms.sm90Sw128Bytes.applyNat x)) := by
  constructor
  · decide
  · intro x hx
    exact SwizzlePreservesAlignment HardwareAtoms.sm90Sw128Bytes 16 x (by decide) hx

end TileCert.Hardware
