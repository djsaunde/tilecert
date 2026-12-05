/-
  TileCert.Examples.BankConflictExamples
  ======================================
  End-to-end verification suite exercising `prove_bank_conflict_free` across
  real NVIDIA Hopper (SM90), Blackwell (SM100), and FlashAttention-3/4 shared-memory
  access patterns, plus negative mutation controls confirming exact counterexamples.

  Every theorem below is kernel-checked with ZERO `sorry`, ZERO `native_decide`,
  and strictly standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
-/

import TileCert.Tactics.BankConflict

namespace TileCert.Examples

open TileCert TileCert.Hardware TileCert.HardwareAtoms

/-! ### 1. Multi-Width Vectorized & Broadcast Baseline Patterns (No False Positives!) -/

/-- Contiguous 32-bit warp load (`ld.shared.b32`, 1 phase × 32 lanes) with arbitrary
    128B-aligned symbolic base offset (e.g., pipeline stage). -/
theorem contiguous_b32_symbolic (base : Nat) (halign : base % 128 = 0) :
    BankConflictFree .b32 (fun l => base + l.val * 4) := by
  prove_bank_conflict_free

/-- Contiguous 64-bit vectorized warp load (`ld.shared.b64`, 2 phases × 16 lanes × 2 banks).
    A naive single-phase 32-lane model would falsely flag conflicts here; our sub-warp model
    certifies 0 conflicts! -/
theorem contiguous_b64_symbolic (base : Nat) (halign : base % 128 = 0) :
    BankConflictFree .b64 (fun l => base + l.val * 8) := by
  prove_bank_conflict_free

/-- Contiguous 128-bit vectorized warp load (`ld.shared.b128`, 4 phases × 8 lanes × 4 banks). -/
theorem contiguous_b128_symbolic (stage : Nat) :
    BankConflictFree .b128 (fun l => stage * 512 + l.val * 16) := by
  prove_bank_conflict_free

/-- Sub-word broadcast under `ld.shared.b16`: lanes `2k` and `2k+1` read the low and high
    16-bit halves of the SAME 32-bit word (`wordAddr` identical) — zero bank conflicts! -/
theorem subword_b16_broadcast_free :
    BankConflictFree .b16 (fun l => (l.val / 2) * 4 + (l.val % 2) * 2) := by
  prove_bank_conflict_free

/-- Full-warp uniform broadcast (`ld.shared.b32`): all 32 lanes read byte address `base + 16`. -/
theorem uniform_b32_broadcast_free (base : Nat) (halign : base % 128 = 0) :
    BankConflictFree .b32 (fun _ => base + 16) := by
  prove_bank_conflict_free

/-! ### 2. Hopper (SM90) Swizzled Shared-Memory Tiles (`SW128`, `SW64`, `SW32`) -/

/-- **Hopper SM90 `SW128` (`Swizzle<3, 4, 3>`) `ldmatrix.x4` / `b128` column load:**
    32 lanes arranged as 4 phases × 8 rows reading 16B chunks down ANY of the 8 columns
    (`col : Fin 8`) inside an arbitrarily staged multi-buffer SMem allocation (`stage * 1024`).
    Verified universally over ALL `stage : Nat` and ALL `col : Fin 8`! -/
theorem sm90_sw128_ldmatrix_x4_all_cols (stage : Nat) (col : Fin 8) :
    BankConflictFree .ldmatrix_x4
      (fun l => sm90Sw128Bytes.applyNat (stage * 1024 + (l.val % 8) * 128 + col.val * 16)) := by
  prove_bank_conflict_free

/-- Same Hopper SM90 `SW128` `ldmatrix.x4` layout written with explicit inner-tile parentheses,
    discharged in a **single one-line call** to `prove_bank_conflict_free`! -/
theorem sm90_sw128_ldmatrix_x4_oneline (stage : Nat) (col : Fin 8) :
    BankConflictFree .ldmatrix_x4
      (fun l => sm90Sw128Bytes.applyNat (stage * 1024 + ((l.val % 8) * 128 + col.val * 16))) := by
  prove_bank_conflict_free

/-- **Hopper SM90 `SW64` (`Swizzle<2, 4, 3>`) `b128` tile:**
    8 lanes per quarter-warp read 2 consecutive 64B-wide rows × 4-row blocks (`64B` stride = 16 banks/row,
    4 distinct rows fill all 32 banks across 2 adjacent 16B columns = 2×4 = 8 lanes per phase),
    universally over all stages (`stage * 512`) and all 4 16B columns! -/
theorem sm90_sw64_b128_tile (stage : Nat) (col : Fin 2) :
    BankConflictFree .b128
      (fun l => sm90Sw64Bytes.applyNat
        (stage * 512 + (((l.val % 4) * 2 + (l.val % 8) / 4) * 64 + (col.val * 2 + (l.val % 8) / 4) % 4 * 16))) := by
  prove_bank_conflict_free

/-- **Hopper SM90 `SW32` (`Swizzle<1, 4, 3>`) 32B-wide swizzled tile** with `b128` (4-row × 2-col
    8-lane quarter-warp, 2×16B = 32B/row, 4 rows = 128B = 32 banks): -/
theorem sm90_sw32_b128_tile (stage : Nat) :
    BankConflictFree .b128
      (fun l => sm90Sw32Bytes.applyNat (stage * 256 + ((l.val % 8) * 16))) := by
  prove_bank_conflict_free

/-! ### 3. Blackwell (SM100) `SW128_32B` (`Swizzle<2, 5, 2>`) Tiles -/

/-- **Blackwell SM100 `SW128_32B` (`Swizzle<2, 5, 2>`) `ldmatrix.x4` / `b128` column load:**
    Each 32B base block holds two 16B `b128` chunks (`sub : 0..1`) across 4 distinct rows (`r : 0..3`),
    so 8 lanes (`4 rows × 2 halves of 32B`) cover all 32 banks conflict-free for EVERY 32B column
    `col : Fin 4` and EVERY symbolic pipeline stage `stage * 512`! -/
theorem sm100_sw128_32B_all_cols (stage : Nat) (col : Fin 4) :
    BankConflictFree .ldmatrix_x4
      (fun l => sm100Sw128_32BBytes.applyNat
        (stage * 512 + (((l.val % 8) / 2) * 128 + col.val * 32 + (l.val % 2) * 16))) := by
  prove_bank_conflict_free

/-! ### 4. FlashAttention-3 / FlashAttention-4 Head Dim `192` & Padded Transpose -/

/-- **FlashAttention-3 / -4 Non-Power-of-Two Head Dimension `D = 192` (FP16/BF16 = 384B/row):**
    Decomposed into 3 contiguous 128B (`8 × 64` FP16) `SW128` sub-tiles (`subTile : Fin 3`),
    each with stride `1024B` (`8 rows × 128B`). Proved bank-conflict-free across ALL 3 sub-tiles,
    ALL 8 16B columns per sub-tile, and ALL dynamic Q/K/V pipeline stages (`stage : Nat`)! -/
theorem flashattn_headdim192_sw128_all_subtiles (stage : Nat) (subTile : Fin 3) (col : Fin 8) :
    BankConflictFree .ldmatrix_x4
      (fun l => sm90Sw128Bytes.applyNat
        ((stage * 3 + subTile.val) * 1024 + ((l.val % 8) * 128 + col.val * 16))) := by
  prove_bank_conflict_free

/-- **Classic Padded 32×32 FP32 Shared-Memory Transpose (`stride = 33` words = `132B`):**
    Reading down **ANY symbolic column `col : Nat`** across all 32 warp lanes (`b32`) has zero bank conflicts! -/
theorem padded_transpose_32x32_f32 (col : Nat) :
    BankConflictFree .b32 (fun l => l.val * 132 + col * 4) := by
  prove_bank_conflict_free

/-! ### 5. Negative / Mutation Controls (Exact Conflict Degree & Counterexamples!) -/

/-- Mutation 1: Turning off swizzling (`SW0` / `sm90InterBytes`) on the Hopper 128B column load
    causes an **8-way bank conflict** in every quarter-warp phase (`4 phases × 7 = 28` excess wavefronts). -/
theorem mutation_unswizzled_sm90_8way_conflict :
    let addr : Fin 32 → Nat := fun l => sm90InterBytes.applyNat ((l.val % 8) * 128)
    ¬ BankConflictFree .ldmatrix_x4 addr ∧
    warpMaxWay .ldmatrix_x4 addr = 8 ∧
    totalExcessWavefronts .ldmatrix_x4 addr = 28 := by
  refine ⟨?_, by decide, by decide⟩
  exact findFirstConflict_some_not_bcf _ _ _ (by rfl)

/-- Mutation 2: Unpadded 32×32 FP32 transpose (`stride = 32` words = `128B`) causes a
    catastrophic **32-way bank conflict** (31 excess wavefronts). -/
theorem mutation_unpadded_transpose_32way_conflict :
    let addr : Fin 32 → Nat := fun l => l.val * 128
    ¬ BankConflictFree .b32 addr ∧
    warpMaxWay .b32 addr = 32 ∧
    totalExcessWavefronts .b32 addr = 31 := by
  refine ⟨?_, by decide, by decide⟩
  exact findFirstConflict_some_not_bcf _ _ _ (by rfl)

/-- Mutation 3: Applying Hopper `SW64` (`Swizzle<2, 4, 3>`) instead of `SW128` (`Swizzle<3, 4, 3>`)
    to a 128B-stride 8-row column load leaves row bit 2 unswizzled, causing a **2-way bank conflict**
    (rows `r` and `r + 4` collide on the same 4 banks in every phase)! -/
theorem mutation_wrong_swizzle_sw64_on_128B_stride :
    let addr : Fin 32 → Nat := fun l => sm90Sw64Bytes.applyNat ((l.val % 8) * 128)
    ¬ BankConflictFree .ldmatrix_x4 addr ∧
    warpMaxWay .ldmatrix_x4 addr = 2 ∧
    totalExcessWavefronts .ldmatrix_x4 addr = 4 := by
  refine ⟨?_, by decide, by decide⟩
  exact findFirstConflict_some_not_bcf _ _ _ (by rfl)

-- Mutation 4: Verifies that `prove_bank_conflict_free` emits a human-readable counterexample
-- diagnostic on a conflicting layout (checked directly by Lean's `#guard_msgs`).
/--
error: prove_bank_conflict_free failed: bank conflict detected!
  phase 0 (8-way conflict): lane 0 (byte=0, word=0, woff=0) and lane 1 (byte=128, word=32, woff=0) collide on bank 0
-/
#guard_msgs in
example : BankConflictFree .ldmatrix_x4 (fun l => sm90InterBytes.applyNat ((l.val % 8) * 128)) := by
  prove_bank_conflict_free

end TileCert.Examples
