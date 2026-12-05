/-
  CuteLean.Hardware.CoalesceModel
  ===============================
  Hardware-faithful NVIDIA GPU global-memory coalescing model (SM70–SM120).

  Models:
  - 32-byte L2/L1TEX memory sectors (`sectorSizeBytes = 32`, 4 sectors per 128B cache line).
  - Global access widths (`gb1`, `gb2`, `gb4`, `gb8`, `gb16`, i.e. 1/2/4/8/16 bytes/lane).
  - Exact count of distinct 32-byte sectors touched across all 32 lanes and every accessed
    byte (`distinctSectors`), matching NVIDIA Nsight Compute's
    `l1tex__t_sectors_pipe_lsu_mem_global_op_ld/st`.
  - Properly distinguishes optimal vectorized loads (e.g. contiguous `b128` touches 16
    sectors over a 512B span where `max - min = 496 ≥ 128`, yet is 100% coalesced!) from
    misaligned/strided patterns.
  - Mechanized equivalence theorem (`mem_laneSectors_iff`) proving our fast endpoint-range
    representation matches byte-by-byte sector enumeration for all access widths.
  - Mechanized modular lifting theorems (`distinctSectors_add_aligned`, `coalesced_add_aligned`,
    `optimalCoalesced_add_aligned`) stripping arbitrary 32-byte-aligned symbolic outer base
    offsets (`base % 32 = 0`) so dynamic pointer bases reduce to finite checks.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

namespace CuteLean.Hardware

/-- Hardware global-memory transaction sector size in bytes (NVIDIA L1TEX/L2 = 32B). -/
abbrev sectorSizeBytes : Nat := 32

/-- Full L1/L2 cache-line size in bytes (`4 × 32B = 128B`). -/
abbrev cacheLineBytes : Nat := 128

/-- Global memory access width per warp lane (1, 2, 4, 8, or 16 bytes). -/
inductive GlobalAccessWidth where
  | gb1   -- ld/st.global.b8   (1B/lane, optimal = 1 sector / warp)
  | gb2   -- ld/st.global.b16  (2B/lane, optimal = 2 sectors / warp)
  | gb4   -- ld/st.global.b32  (4B/lane, optimal = 4 sectors / warp)
  | gb8   -- ld/st.global.b64  (8B/lane, optimal = 8 sectors / warp)
  | gb16  -- ld/st.global.b128 (16B/lane, optimal = 16 sectors / warp)
  deriving Repr, BEq, DecidableEq

namespace GlobalAccessWidth

/-- Access width in bytes per lane. -/
def bytes : GlobalAccessWidth → Nat
  | .gb1  => 1
  | .gb2  => 2
  | .gb4  => 4
  | .gb8  => 8
  | .gb16 => 16

/-- Optimal (minimum) number of 32B sectors for a contiguous 32-lane warp access. -/
def optimalSectors (w : GlobalAccessWidth) : Nat :=
  (32 * w.bytes + sectorSizeBytes - 1) / sectorSizeBytes

end GlobalAccessWidth

/-- Ideal (optimal) number of 32-byte sectors for a warp accessing `bytesPerLane` bytes/lane:
    `⌈32 * bytesPerLane / 32⌉ = (32 * bytesPerLane + 31) / 32`. -/
def optimalSectorCount (bytesPerLane : Nat) : Nat :=
  (32 * bytesPerLane + 31) / 32

/-! ### Exact 32-Byte Sector Enumeration -/

/-- The list of 32-byte sector indices touched by a single lane accessing `[a, a + bytesPerLane)`.
    For any `w > 0`, the contiguous byte interval `[a, a + w - 1]` touches every sector from
    `s0 = a / 32` through `s1 = (a + w - 1) / 32` inclusive (for `w ≤ 32`, this is 1 or 2 sectors). -/
def laneSectors (bytesPerLane a : Nat) : List Nat :=
  if bytesPerLane == 0 then
    []
  else
    let s0 := a / sectorSizeBytes
    let s1 := (a + bytesPerLane - 1) / sectorSizeBytes
    (List.range (s1 - s0 + 1)).map (fun d => s0 + d)

/-- Soundness & completeness of `laneSectors`: a sector `s` appears in `laneSectors w a`
    if and only if some accessed byte `a + b` (`b < w`) falls in sector `s`. -/
theorem mem_laneSectors_iff (w a s : Nat) :
    s ∈ laneSectors w a ↔ ∃ b, b < w ∧ (a + b) / sectorSizeBytes = s := by
  unfold laneSectors sectorSizeBytes
  cases hw : w with
  | zero =>
    simp
  | succ w' =>
    simp only [Nat.succ_ne_zero, beq_iff_eq, ↓reduceIte, List.mem_map, List.mem_range]
    constructor
    · rintro ⟨d, hd, rfl⟩
      have hs0le : a / 32 ≤ (a + (w' + 1) - 1) / 32 := by omega
      by_cases hd0 : d = 0
      · refine ⟨0, by omega, by omega⟩
      · refine ⟨(a / 32 + d) * 32 - a, ?_, ?_⟩ <;> omega
    · rintro ⟨b, hb, rfl⟩
      have hge : a / 32 ≤ (a + b) / 32 := by omega
      have hle : (a + b) / 32 ≤ (a + (w' + 1) - 1) / 32 := by omega
      refine ⟨(a + b) / 32 - a / 32, by omega, by omega⟩

/-- Insert `x` into a deduplicated `List Nat` preserving order. -/
def insertUniqueNat (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x == y then y :: ys else y :: insertUniqueNat x ys

/-- Raw list of all 32B sectors touched by all 32 lanes (with duplicates). -/
def allTouchedSectorsRaw (bytesPerLane : Nat) (addr : Fin 32 → Nat) : List Nat :=
  (List.finRange 32).flatMap fun l => laneSectors bytesPerLane (addr l)

/-- Deduplicated list of distinct 32B sectors touched by a warp instruction. -/
def touchedSectors (bytesPerLane : Nat) (addr : Fin 32 → Nat) : List Nat :=
  (allTouchedSectorsRaw bytesPerLane addr).foldl (fun acc s => insertUniqueNat s acc) []

/-- Exact count of unique 32-byte sectors touched across all 32 lanes of a warp instruction. -/
def distinctSectors (bytesPerLane : Nat) (addr : Fin 32 → Nat) : Nat :=
  (touchedSectors bytesPerLane addr).length

/-! ### Declarative Coalescing Predicates & Concrete Counterexample Witness -/

/-- A warp global-memory access pattern `addr : Fin 32 → Nat` of width `bytesPerLane`
    is `Coalesced` within budget `maxSectors` iff it touches at most `maxSectors`
    distinct 32-byte sectors. -/
def Coalesced (bytesPerLane : Nat) (maxSectors : Nat) (addr : Fin 32 → Nat) : Prop :=
  distinctSectors bytesPerLane addr ≤ maxSectors

/-- A warp global-memory access pattern is `OptimalCoalesced` iff it touches no more than
    the minimum possible number of 32-byte sectors `(32 * bytesPerLane + 31) / 32`
    (e.g., ≤ 4 sectors for `b32`, ≤ 8 for `b64`, ≤ 16 for `b128`). -/
def OptimalCoalesced (bytesPerLane : Nat) (addr : Fin 32 → Nat) : Prop :=
  distinctSectors bytesPerLane addr ≤ (32 * bytesPerLane + 31) / 32

instance instDecidableCoalesced (bytesPerLane maxSectors : Nat) (addr : Fin 32 → Nat) :
    Decidable (Coalesced bytesPerLane maxSectors addr) :=
  inferInstanceAs (Decidable (distinctSectors bytesPerLane addr ≤ maxSectors))

instance instDecidableOptimalCoalesced (bytesPerLane : Nat) (addr : Fin 32 → Nat) :
    Decidable (OptimalCoalesced bytesPerLane addr) :=
  inferInstanceAs (Decidable (distinctSectors bytesPerLane addr ≤ (32 * bytesPerLane + 31) / 32))

theorem optimalCoalesced_iff_coalesced (bytesPerLane : Nat) (addr : Fin 32 → Nat) :
    OptimalCoalesced bytesPerLane addr ↔
    Coalesced bytesPerLane ((32 * bytesPerLane + 31) / 32) addr :=
  Iff.rfl

/-- Concrete diagnostic witness when a warp global-memory access exceeds its 32B sector budget. -/
structure CoalesceWitness where
  actualSectors     : Nat
  maxAllowedSectors : Nat
  sectorsList       : List Nat
  efficiencyPct     : Nat
  deriving Repr, BEq, DecidableEq

instance : ToString CoalesceWitness where
  toString wit :=
    s!"touched {wit.actualSectors} distinct 32B sectors " ++
    s!"(allowed <= {wit.maxAllowedSectors}, efficiency {wit.efficiencyPct}%): " ++
    s!"sectors={wit.sectorsList}"

/-- Compute a concrete `CoalesceWitness` iff `distinctSectors bytesPerLane addr > maxSectors`. -/
def findCoalesceViolation (bytesPerLane maxSectors : Nat) (addr : Fin 32 → Nat) :
    Option CoalesceWitness :=
  let secs := touchedSectors bytesPerLane addr
  let actual := secs.length
  if actual ≤ maxSectors then
    none
  else
    let ideal := optimalSectorCount bytesPerLane
    let eff := if actual == 0 then 100 else min 100 ((ideal * 100) / actual)
    some {
      actualSectors     := actual
      maxAllowedSectors := maxSectors
      sectorsList       := secs
      efficiencyPct     := eff
    }

/-- Soundness & completeness of `findCoalesceViolation`. -/
theorem findCoalesceViolation_none_iff (bytesPerLane maxSectors : Nat) (addr : Fin 32 → Nat) :
    findCoalesceViolation bytesPerLane maxSectors addr = none ↔
    Coalesced bytesPerLane maxSectors addr := by
  unfold findCoalesceViolation Coalesced distinctSectors
  by_cases h : (touchedSectors bytesPerLane addr).length ≤ maxSectors <;> simp [h]

theorem findCoalesceViolation_some_not_coalesced (bytesPerLane maxSectors : Nat)
    (addr : Fin 32 → Nat) (wit : CoalesceWitness)
    (h : findCoalesceViolation bytesPerLane maxSectors addr = some wit) :
    ¬ Coalesced bytesPerLane maxSectors addr := by
  intro hc
  have hnone := (findCoalesceViolation_none_iff bytesPerLane maxSectors addr).mpr hc
  rw [hnone] at h
  cases h

/-! ### Mechanized Modular Lifting Theorem (`base % 32 = 0`) -/

private theorem laneSectors_add_aligned (w base a : Nat) (halign : base % sectorSizeBytes = 0) :
    laneSectors w (base + a) = (laneSectors w a).map (fun s => base / sectorSizeBytes + s) := by
  unfold laneSectors sectorSizeBytes at *
  cases w with
  | zero => rfl
  | succ w' =>
    simp only [Nat.succ_ne_zero, beq_iff_eq, ↓reduceIte, List.map_map]
    have h0 : (base + a) / 32 = base / 32 + a / 32 := by omega
    have h1 : (base + a + (w' + 1) - 1) / 32 = base / 32 + (a + (w' + 1) - 1) / 32 := by omega
    have hdiff : (base + a + (w' + 1) - 1) / 32 - (base + a) / 32 + 1 =
        (a + (w' + 1) - 1) / 32 - a / 32 + 1 := by omega
    rw [hdiff]
    apply List.map_congr_left
    intro d _
    simp only [Function.comp_apply]
    omega

private theorem insertUniqueNat_map_add (k x : Nat) (xs : List Nat) :
    insertUniqueNat (k + x) (xs.map (fun s => k + s)) =
    (insertUniqueNat x xs).map (fun s => k + s) := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.map_cons, insertUniqueNat]
    by_cases hxy : x = y
    · subst hxy
      simp
    · simp [hxy, ih]

private theorem foldl_insertUniqueNat_map_add (k : Nat) (xs acc : List Nat) :
    (xs.map (fun s => k + s)).foldl (fun a s => insertUniqueNat s a) (acc.map (fun s => k + s)) =
    (xs.foldl (fun a s => insertUniqueNat s a) acc).map (fun s => k + s) := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    rw [insertUniqueNat_map_add]
    exact ih (insertUniqueNat x acc)

private theorem flatMap_map_add {α : Type} (k : Nat) (l : List α) (f g : α → List Nat)
    (h : ∀ x, f x = (g x).map (fun s => k + s)) :
    l.flatMap f = (l.flatMap g).map (fun s => k + s) := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    simp only [List.flatMap_cons, List.map_append, h a, ih]

/-- **Exact Sector-Count Shift Invariance (`base % 32 = 0`):**
    Adding any 32-byte-aligned symbolic base address `base` shifts every touched sector by
    `base / 32` without merging or splitting any sectors, preserving `distinctSectors` identically. -/
theorem distinctSectors_add_aligned (bytesPerLane base : Nat) (addr : Fin 32 → Nat)
    (halign : base % sectorSizeBytes = 0) :
    distinctSectors bytesPerLane (fun l => base + addr l) = distinctSectors bytesPerLane addr := by
  unfold distinctSectors touchedSectors allTouchedSectorsRaw
  have hflat :
      (List.finRange 32).flatMap (fun l => laneSectors bytesPerLane (base + addr l)) =
      ((List.finRange 32).flatMap (fun l => laneSectors bytesPerLane (addr l))).map
        (fun s => base / sectorSizeBytes + s) :=
    flatMap_map_add (base / sectorSizeBytes) (List.finRange 32) _ _ (fun l =>
      laneSectors_add_aligned bytesPerLane base (addr l) halign)
  rw [hflat]
  have hfold := foldl_insertUniqueNat_map_add (base / sectorSizeBytes)
    ((List.finRange 32).flatMap (fun l => laneSectors bytesPerLane (addr l))) []
  simp only [List.map_nil] at hfold
  rw [hfold, List.length_map]

/-- Right-associated variant of `distinctSectors_add_aligned`. -/
theorem distinctSectors_add_aligned_right (bytesPerLane shift : Nat) (addr : Fin 32 → Nat)
    (halign : shift % sectorSizeBytes = 0) :
    distinctSectors bytesPerLane (fun l => addr l + shift) = distinctSectors bytesPerLane addr := by
  have hfun : (fun l => addr l + shift) = (fun l => shift + addr l) := by
    funext l; exact Nat.add_comm _ _
  rw [hfun]
  exact distinctSectors_add_aligned bytesPerLane shift addr halign

/-- **Main Modular Lifting Theorem (`coalesced_add_aligned`):**
    For any symbolic `base : Nat` with `base % 32 = 0`, global memory coalescing of
    `fun l => base + addr l` is logically equivalent to coalescing of `addr`. -/
theorem coalesced_add_aligned (bytesPerLane maxSectors base : Nat) (addr : Fin 32 → Nat)
    (halign : base % sectorSizeBytes = 0) :
    Coalesced bytesPerLane maxSectors (fun l => base + addr l) ↔
    Coalesced bytesPerLane maxSectors addr := by
  unfold Coalesced
  rw [distinctSectors_add_aligned bytesPerLane base addr halign]

/-- Right-associated variant of `coalesced_add_aligned`. -/
theorem coalesced_add_aligned_right (bytesPerLane maxSectors shift : Nat) (addr : Fin 32 → Nat)
    (halign : shift % sectorSizeBytes = 0) :
    Coalesced bytesPerLane maxSectors (fun l => addr l + shift) ↔
    Coalesced bytesPerLane maxSectors addr := by
  unfold Coalesced
  rw [distinctSectors_add_aligned_right bytesPerLane shift addr halign]

/-- Corollary for `OptimalCoalesced` under any 32-byte-aligned symbolic base offset. -/
theorem optimalCoalesced_add_aligned (bytesPerLane base : Nat) (addr : Fin 32 → Nat)
    (halign : base % sectorSizeBytes = 0) :
    OptimalCoalesced bytesPerLane (fun l => base + addr l) ↔
    OptimalCoalesced bytesPerLane addr := by
  unfold OptimalCoalesced
  rw [distinctSectors_add_aligned bytesPerLane base addr halign]

end CuteLean.Hardware
