/-
  TileCert/Examples/PtxCertificates.lean
  ======================================
  Proof-carrying PTX layout certificates (TileCert).

  Every address function below was extracted directly from `-O2` NVPTX compiled
  from the REAL unmodified upstream CUDA headers in `third_party/`:
    - `third_party/cutlass/include/cute/swizzle.hpp`
    - `third_party/flashinfer/include/flashinfer/permuted_smem.cuh`
    - `third_party/ThunderKittens/include/kittens.cuh`

  Every certificate theorem below is kernel-checked by Lean 4 using TileCert v2's
  automated tactics (`prove_bank_conflict_free`, `prove_in_bounds_2d`,
  `prove_injective_2d`, `prove_producer_consumer_consistent`, `prove_step_sound`,
  `prove_tma_base_aligned`) with ZERO `sorry` and ZERO `native_decide`.
-/

import TileCert.Hardware.BankModel
import TileCert.Hardware.ConsistencyModel
import TileCert.Tactics.BankConflict
import TileCert.Tactics.HardwareTactics

namespace TileCert.Examples.PtxCertificates

open TileCert.Hardware

/-! ## 1. CUTLASS C++ Header (`cute/swizzle.hpp`) -> `-O2` NVPTX Bank-Conflict Certificates -/

/-- Extracted directly from `-O2` PTX of `cute::Swizzle<3,4,3>{}(lane * 128)`. -/
def ptxCutlassSw343 (l : Nat) : Nat :=
  (((l <<< 4) &&& 112) ||| ((l <<< 7) &&& 3968))

/-- Extracted directly from `-O2` PTX of SM100 `cute::Swizzle<2,5,2>{}(lane * 128)`. -/
def ptxCutlassSw252Sm100 (l : Nat) : Nat :=
  (((((l <<< 2) &&& 16) ||| ((l <<< 6) &&& 1536)) ||| (((l <<< 7) &&& 384) >>> 2)) ||| ((l <<< 7) &&& 384))

/-- Extracted directly from `-O2` PTX of buggy FP8 `cute::Swizzle<3,4,4>{}(lane * 128)`. -/
def ptxCutlassSw344Buggy (l : Nat) : Nat :=
  (((l <<< 3) &&& 112) ||| ((l <<< 7) &&& 3968))

/-- **PTX Certificate:** Real `-O2` PTX of `cute::Swizzle<3,4,3>` is 0-bank-conflict on `b128`. -/
theorem cert_ptx_cutlass_sw343_bcf :
    BankConflictFree .b128 (fun l : Fin 32 => ptxCutlassSw343 l.val) := by
  unfold ptxCutlassSw343
  prove_bank_conflict_free

/-- **PTX Certificate:** Real `-O2` PTX of SM100 `cute::Swizzle<2,5,2>` (`SW128_32B`) is 0-bank-conflict on `b128`. -/
theorem cert_ptx_cutlass_sw252_sm100_bcf :
    BankConflictFree .b128 (fun l : Fin 32 => ptxCutlassSw252Sm100 l.val) := by
  unfold ptxCutlassSw252Sm100
  prove_bank_conflict_free

/-- **PTX Disproof:** Real `-O2` PTX of buggy FP8 `cute::Swizzle<3,4,4>` has 2-way bank conflicts. -/
theorem disproof_ptx_cutlass_sw344_conflicts :
    warpMaxWay .b128 (fun l : Fin 32 => ptxCutlassSw344Buggy l.val) = 2 := by
  decide

/-! ## 2. FlashInfer Header (`permuted_smem.cuh`) -> `-O2` NVPTX Bounds & Bijectivity Certificates -/

/-- Extracted directly from `-O2` PTX of `smem_t<k128B>::get_permuted_offset<16>(r, c)` (byte offset). -/
def ptxFlashInferK128B_s16 (r c : Nat) : Nat :=
  ((((r &&& 7) ^^^ c) + (r <<< 4)) * 16)

/-- Extracted directly from `-O2` PTX of `smem_t<k64B>::get_permuted_offset<4>(r, c)` (byte offset). -/
def ptxFlashInferK64B_s4 (r c : Nat) : Nat :=
  (((((r >>> 1) &&& 3) ^^^ c) + (r <<< 2)) * 16)

/-- Extracted directly from `-O2` PTX of buggy `smem_t<k128B>::get_permuted_offset<12>(r, c)` (byte offset). -/
def ptxFlashInferK128B_s12_buggy (r c : Nat) : Nat :=
  (((r * 12) + ((r &&& 7) ^^^ c)) * 16)

/-- **PTX Certificate:** `k128B` with `stride = 16` (`head_dim = 256` FP8) is in-bounds on `16 × 16`. -/
theorem cert_ptx_flashinfer_k128B_s16_in_bounds :
    InBounds2D ptxFlashInferK128B_s16 16 16 (16 * 16 * 16) := by
  prove_in_bounds_2d

/-- **PTX Certificate:** `k128B` with `stride = 16` is bijective (collision-free) in `O(R·C)` kernel time! -/
theorem cert_ptx_flashinfer_k128B_s16_injective :
    Injective2D ptxFlashInferK128B_s16 16 16 := by
  prove_injective_2d

/-- **PTX Certificate:** `k64B` with `stride = 4` (`head_dim = 64` FP8) is in-bounds & bijective. -/
theorem cert_ptx_flashinfer_k64B_s4_in_bounds :
    InBounds2D ptxFlashInferK64B_s4 16 4 (16 * 4 * 16) := by
  prove_in_bounds_2d

theorem cert_ptx_flashinfer_k64B_s4_injective :
    Injective2D ptxFlashInferK64B_s4 16 4 := by
  prove_injective_2d

/-- **PTX Certificate:** Pointer stepping `advance_offset_by_row<4, 16>` is sound on `k128B` `stride = 16`. -/
theorem cert_ptx_flashinfer_step_row4_s16 :
    StepSound (fiPermutedOffset128B 16) (fiAdvanceRow4_128B 16) 4 0 12 16 := by
  prove_step_sound

/-- **PTX Disproof:** Buggy `stride = 12` PTX writes out-of-bounds at `(15, 8)`. -/
theorem disproof_ptx_flashinfer_k128B_s12_oob :
    ¬ InBounds2D ptxFlashInferK128B_s12_buggy 16 12 (16 * 12 * 16) := by
  intro hb
  have h := hb 15 8 (by decide) (by decide)
  simp [ptxFlashInferK128B_s12_buggy] at h

/-! ## 3. ThunderKittens Header (`kittens.cuh`) -> `-O2` NVPTX Consistency & Bijectivity Certificates -/

/-- Extracted directly from `-O2` PTX of `st<float, 16, 16, true>::idx(data, {r, c})` (byte offset). -/
def ptxTkStFloat16x16Sw64 (r c : Nat) : Nat :=
  (((((((c - ((c + ((c >>> 31) >>> 28)) &&& 4294967280)) + (r <<< 4)) + (((c + ((c >>> 31) >>> 28)) <<< 4) &&& 4294967040)) * 4) >>> 3) &&& 48) ^^^ ((((c - ((c + ((c >>> 31) >>> 28)) &&& 4294967280)) + (r <<< 4)) + (((c + ((c >>> 31) >>> 28)) <<< 4) &&& 4294967040)) * 4))

/-- Extracted directly from `-O2` PTX of `st<float, 16, 16, false>::idx(data, {r, c})` (byte offset). -/
def ptxTkStFloat16x16NoSw (r c : Nat) : Nat :=
  (((r <<< 4) + c) * 4)

/-- **PTX Certificate:** `st<float, 16, 16, true>::idx` PTX is in-bounds & bijective on `16 × 16`. -/
theorem cert_ptx_tk_st_fl_sw64_in_bounds :
    InBounds2D ptxTkStFloat16x16Sw64 16 16 (16 * 16 * 4) := by
  prove_in_bounds_2d

theorem cert_ptx_tk_st_fl_sw64_injective :
    Injective2D ptxTkStFloat16x16Sw64 16 16 := by
  prove_injective_2d

/-- **PTX Certificate:** Producer & consumer using `st<float, 16, 16, false>::idx` are consistent. -/
theorem cert_ptx_tk_st_fl_nosw_consistent :
    ProducerConsumerConsistent ptxTkStFloat16x16NoSw ptxTkStFloat16x16NoSw 16 16 := by
  prove_producer_consumer_consistent

/-- **PTX Disproof:** Mismatched linear producer vs swizzled consumer diverges at `(2, 0)`. -/
theorem disproof_ptx_tk_st_fl_mismatch :
    ¬ ProducerConsumerConsistent ptxTkStFloat16x16NoSw ptxTkStFloat16x16Sw64 16 16 := by
  intro hc
  have h := hc 2 0 (by decide) (by decide)
  simp [ptxTkStFloat16x16NoSw, ptxTkStFloat16x16Sw64] at h

/-! ## 4. TMA Descriptor Alignment Certificates -/

theorem cert_tma_sm90_sw128_stage_aligned (stage : Nat) :
    TmaBaseAligned (stage * 1024) 128 := by
  prove_tma_base_aligned

theorem cert_tma_sm90_sw64_stage_aligned (stage : Nat) :
    TmaBaseAligned (stage * 512) 64 := by
  prove_tma_base_aligned

end TileCert.Examples.PtxCertificates
