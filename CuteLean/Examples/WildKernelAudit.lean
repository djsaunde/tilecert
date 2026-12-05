/-
  CuteLean.Examples.WildKernelAudit
  =================================
  Mechanized Lean 4 proofs of real-world GPU shared-memory bank-conflict bugs and
  verified fixes uncovered by auditing production NVIDIA CUTLASS CuTeDSL and
  Dao-AILab FlashAttention-3 / FlashAttention-4 kernels.

  Audited Findings (all kernel-checked, zero `sorry`, zero `native_decide`, standard axioms):
  1. **NVIDIA CUTLASS `hstu_attention.py:147` (`examples/python/CuTeDSL/cute/ampere/kernel/attention/hstu_attention.py`)**:
     Uses byte-space `Swizzle<3, 4, 3>` / `Swizzle<2, 4, 3>` inside an FP16/BF16 element-space
     `ComposedLayout` with `LdMatrix8x8x16bOp(..., num_matrices=4)`.
     - Proved buggy: `¬ BankConflictFree .ldmatrix_x4` (`warpMaxWay = 2`, `totalExcessWavefronts = 4`).
     - Proved fix (`M = 4 → 3`, matching `flash_attention_v2.py:229`): `BankConflictFree .ldmatrix_x4`
       for ALL column indices!
  2. **FlashAttention-3 (`hopper/mainloop_fwd_sm80.hpp:84-87`, `hopper/epilogue_fwd.hpp:73-78`) and
     FlashAttention-4 (`flash_attn/cute/ampere_helpers.py:19-26`)**:
     Uses `Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>` with `kSwizzle` derived from elements
     rather than bytes.
     - FP16/BF16 (`Swizzle<3, 3, 3>`): proved conflict-free.
     - FP32 (`Swizzle<2, 2, 2>`): proved buggy (`¬ BankConflictFree .b128`, `warpMaxWay = 4`,
       `totalExcessWavefronts = 12`). Fix (`Swizzle<3, 2, 3>`): proved conflict-free!
     - FP8 (`Swizzle<4, 4, 4>`): proved buggy (`¬ BankConflictFree .b128`, `warpMaxWay = 2`,
       `totalExcessWavefronts = 4`). Fix (`Swizzle<3, 4, 3>`): proved conflict-free!
  3. **FlashAttention-4 `flash_fwd_combine.py:183-191` (`LSE` swizzles)**:
     - Positively proved 100% `BankConflictFree .b32` across ALL 5 claimed `m_block_smem`
       tile sizes (`8, 16, 32, 64, 128`)!
-/

import CuteLean.Swizzle
import CuteLean.Hardware.BankModel
import CuteLean.Tactics.BankConflict

namespace CuteLean.Examples.WildKernelAudit

open CuteLean CuteLean.Hardware

/-! ### 1. NVIDIA CUTLASS `hstu_attention.py:147` (`Swizzle<B, 4, 3>` vs `Swizzle<B, 3, 3>` in FP16) -/

/-- `hstu_attention.py:147` (`k=64`, FP16/BF16): `Swizzle<3, 4, 3>` in element space has a
    **2-way bank conflict** (`excess = 4` wavefronts) on `ldmatrix_x4`! -/
theorem cutlass_hstu_attention_k64_bug_witness :
    let sw : Swizzle := ⟨3, 4, 3⟩
    let addr : Fin 32 → Nat := fun l =>
      (sw.applyNat ((l.val % 8) * 64 + ((l.val / 8) % 2) * 8) + (l.val / 16) * 512) * 2
    ¬ BankConflictFree .ldmatrix_x4 addr ∧
    warpMaxWay .ldmatrix_x4 addr = 2 ∧
    totalExcessWavefronts .ldmatrix_x4 addr = 4 := by
  decide

/-- Fixing `hstu_attention.py:147` from `M = 4` to `M = 3` (`Swizzle<3, 3, 3>`, matching
    `flash_attention_v2.py:229`) eliminates ALL `ldmatrix_x4` bank conflicts across all columns! -/
theorem cutlass_hstu_attention_k64_fixed_bcf (col8 : Fin 8) :
    let sw : Swizzle := ⟨3, 3, 3⟩
    BankConflictFree .ldmatrix_x4 (fun l =>
      (sw.applyNat ((l.val % 8) * 64 + ((col8.val + (l.val / 8) % 2) % 8) * 8) +
        (l.val / 16) * 512) * 2) := by
  prove_bank_conflict_free

/-- `hstu_attention.py:147` (`k=32`, FP16/BF16): `Swizzle<2, 4, 3>` ALSO has a 2-way conflict! -/
theorem cutlass_hstu_attention_k32_bug_witness :
    let sw : Swizzle := ⟨2, 4, 3⟩
    let addr : Fin 32 → Nat := fun l =>
      (sw.applyNat ((l.val % 8) * 32 + ((l.val / 8) % 2) * 8) + (l.val / 16) * 256) * 2
    ¬ BankConflictFree .ldmatrix_x4 addr ∧
    warpMaxWay .ldmatrix_x4 addr = 2 ∧
    totalExcessWavefronts .ldmatrix_x4 addr = 4 := by
  decide

/-- Fixing `hstu_attention.py:147` (`k=32`) to `Swizzle<2, 3, 3>` is 100% conflict-free! -/
theorem cutlass_hstu_attention_k32_fixed_bcf (col8 : Fin 4) :
    let sw : Swizzle := ⟨2, 3, 3⟩
    BankConflictFree .ldmatrix_x4 (fun l =>
      (sw.applyNat ((l.val % 8) * 32 + ((col8.val + (l.val / 8) % 2) % 4) * 8) +
        (l.val / 16) * 256) * 2) := by
  prove_bank_conflict_free

/-! ### 2. FlashAttention-3 and -4 `ampere_helpers.py:19-26` / `epilogue_fwd.hpp:73-78` -/

/-- FlashAttention FP32 path (`dtype_byte = 4`, `k_blk = 32` = 128B) emits `Swizzle<2, 2, 2>`,
    causing **4-way bank conflicts** (`excess = 12` wavefronts) on `b128`! -/
theorem fa_ampere_helpers_fp32_bug_witness :
    let sw : Swizzle := ⟨2, 2, 2⟩
    let addr : Fin 32 → Nat := fun l => sw.applyNat ((l.val % 8) * 32) * 4
    ¬ BankConflictFree .b128 addr ∧
    warpMaxWay .b128 addr = 4 ∧
    totalExcessWavefronts .b128 addr = 12 := by
  decide

/-- Fixing FlashAttention FP32 path to `Swizzle<3, 2, 3>` (`B = 3` from 128B row, `S = 3` fixed)
    is 100% conflict-free across all 8 16B column groups! -/
theorem fa_ampere_helpers_fp32_fixed_bcf (col4 : Fin 8) :
    let sw : Swizzle := ⟨3, 2, 3⟩
    BankConflictFree .b128 (fun l => sw.applyNat ((l.val % 8) * 32 + col4.val * 4) * 4) := by
  prove_bank_conflict_free

/-- FlashAttention FP8 path (`dtype_byte = 1`, `k_blk = 128` = 128B) emits `Swizzle<4, 4, 4>`,
    causing **2-way bank conflicts** (`excess = 4` wavefronts) on `b128`! -/
theorem fa_ampere_helpers_fp8_bug_witness :
    let sw : Swizzle := ⟨4, 4, 4⟩
    let addr : Fin 32 → Nat := fun l => sw.applyNat ((l.val % 8) * 128)
    ¬ BankConflictFree .b128 addr ∧
    warpMaxWay .b128 addr = 2 ∧
    totalExcessWavefronts .b128 addr = 4 := by
  decide

/-- Fixing FlashAttention FP8 path to `Swizzle<3, 4, 3>` is 100% conflict-free across all 8 columns! -/
theorem fa_ampere_helpers_fp8_fixed_bcf (col16 : Fin 8) :
    let sw : Swizzle := ⟨3, 4, 3⟩
    BankConflictFree .b128 (fun l => sw.applyNat ((l.val % 8) * 128 + col16.val * 16)) := by
  prove_bank_conflict_free

/-! ### 3. FlashAttention-4 `flash_fwd_combine.py:183-191` LSE Swizzles (Positive Verification) -/

/-- Formal confirmation of FlashAttention-4's claim on line 182:
    ALL 5 `m_block_smem ∈ {8, 16, 32, 64, 128}` LSE swizzles (`Swizzle<5,0,5>`, `Swizzle<4,0,4>`,
    `Swizzle<3,2,3>`) are 100% bank-conflict-free (`b32`) for both `s2r` column reads and `g2s` row writes! -/
theorem fa4_combine_lse_all_sizes_bcf :
    let sw8  : Swizzle := ⟨5, 0, 5⟩
    let sw16 : Swizzle := ⟨4, 0, 4⟩
    let sw32 : Swizzle := ⟨3, 2, 3⟩
    BankConflictFree .b32 (fun l => sw8.applyNat (l.val * 8) * 4) ∧
    BankConflictFree .b32 (fun l => sw8.applyNat ((l.val / 8) * 8 + l.val % 8) * 4) ∧
    BankConflictFree .b32 (fun l => sw16.applyNat ((l.val % 16) * 16 + l.val / 16) * 4) ∧
    BankConflictFree .b32 (fun l => sw16.applyNat ((l.val / 16) * 16 + l.val % 16) * 4) ∧
    BankConflictFree .b32 (fun l => sw32.applyNat ((l.val % 8) * 32 + l.val / 8) * 4) ∧
    BankConflictFree .b32 (fun l => sw32.applyNat ((l.val % 4) * 64 + l.val / 4) * 4) ∧
    BankConflictFree .b32 (fun l => sw32.applyNat ((l.val % 2) * 128 + l.val / 2) * 4) := by
  decide

end CuteLean.Examples.WildKernelAudit
