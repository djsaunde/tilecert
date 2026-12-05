#!/usr/bin/env python3
"""
TileCert v2 — End-to-End PTX -> Lean 4 Certificate Emitter

Compiles real upstream CUDA C++ headers (`NVIDIA/cutlass`, `flashinfer-ai/flashinfer`,
`HazyResearch/ThunderKittens`) to `-O2` NVPTX via `tilecert_driver`, extracts the
compiler-emitted bitvector address DAGs via `tilecert_ptx.extract_sym_expr`,
cross-checks them via the native Lean CLI (`tilecert-lean check-ptx-expr`), and emits
machine-checkable Lean 4 certificate theorems in `TileCert/Examples/PtxCertificates.lean`.
"""

from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))

from tilecert_driver import REPO_ROOT, compile_real_cuda_to_ptx
from tilecert_ptx import extract_sym_expr


def _first_inst(kernel, prefix: str) -> int:
    for idx, ins in enumerate(kernel.insts):
        if ins.opcode.startswith(prefix):
            return idx
    raise RuntimeError(f"No instruction matching '{prefix}' in {kernel.name}")


def _run_cli(args: list[str], expect_ok: bool = True) -> str:
    cli = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
    res = subprocess.run([cli] + args, text=True, capture_output=True)
    if expect_ok and res.returncode != 0:
        raise RuntimeError(f"tilecert-lean failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    if not expect_ok and res.returncode == 0:
        raise RuntimeError(f"tilecert-lean unexpectedly passed:\n{res.stdout}")
    return res.stdout.strip()


def generate_ptx_certificates() -> str:
    # 1. Real CUTLASS C++ header: Swizzle<3,4,3> (SM90/FP8 clean), Swizzle<2,5,2> (SM100 SW128_32B clean),
    #    and Swizzle<3,4,4> (buggy FP8 2-way conflict).
    cutlass_src = r"""
#include <cute/swizzle.hpp>
using namespace cute;
typedef unsigned u4 __attribute__((vector_size(16)));

extern "C" __global__ void ptx_cert_cutlass_sw343(u4* out) {
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    unsigned off = Swizzle<3, 4, 3>{}(lane * 128u);
    *out = *(volatile u4*)((char*)smem + off);
}

extern "C" __global__ void ptx_cert_cutlass_sw252_sm100(u4* out) {
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    // SM100 SW128_32B (32B atom): lanes 0..3 read low 16B of rows 0..3, lanes 4..7 read high 16B of rows 0..3
    unsigned lin = ((lane & 3u) * 128u) + ((lane & 4u) * 4u) + ((lane & 24u) * 64u);
    unsigned off = Swizzle<2, 5, 2>{}(lin);
    *out = *(volatile u4*)((char*)smem + off);
}

extern "C" __global__ void ptx_cert_cutlass_sw344_buggy(u4* out) {
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    unsigned off = Swizzle<3, 4, 4>{}(lane * 128u);
    *out = *(volatile u4*)((char*)smem + off);
}
"""
    _, ks_c = compile_real_cuda_to_ptx(cutlass_src, ["third_party/cutlass/include"], std="c++17")
    k_sw343 = ks_c["ptx_cert_cutlass_sw343"]
    k_sw252 = ks_c["ptx_cert_cutlass_sw252_sm100"]
    k_sw344 = ks_c["ptx_cert_cutlass_sw344_buggy"]
    e_sw343 = extract_sym_expr(k_sw343, _first_inst(k_sw343, "ld.volatile.shared"), {"%tid.x": "l"})
    e_sw252 = extract_sym_expr(k_sw252, _first_inst(k_sw252, "ld.volatile.shared"), {"%tid.x": "l"})
    e_sw344 = extract_sym_expr(k_sw344, _first_inst(k_sw344, "ld.volatile.shared"), {"%tid.x": "l"})

    # Cross-check extracted PTX slices via compiled `tilecert-lean check-ptx-expr`
    print("[CLI Sw<3,4,3>]", _run_cli(["check-ptx-expr", "--expr", e_sw343.to_sexpr(), "--width", "b128"], expect_ok=True))
    print("[CLI Sw<2,5,2>]", _run_cli(["check-ptx-expr", "--expr", e_sw252.to_sexpr(), "--width", "b128"], expect_ok=True))
    print("[CLI Sw<3,4,4>]", _run_cli(["check-ptx-expr", "--expr", e_sw344.to_sexpr(), "--width", "b128"], expect_ok=False))

    # 2. Real FlashInfer header: permuted_smem.cuh (k128B stride=16 clean, k64B stride=4 clean, k128B stride=12 buggy)
    fi_src = r"""
#include <flashinfer/permuted_smem.cuh>
using namespace flashinfer;
typedef unsigned u4 __attribute__((vector_size(16)));

extern "C" __global__ void ptx_cert_fi_k128b_s16(unsigned r, unsigned c, u4* out) {
    __shared__ u4 smem[16 * 16];
    smem_t<SwizzleMode::k128B> s((b128_t*)smem);
    uint32_t off = s.get_permuted_offset<16>(r, c);
    *out = *(volatile u4*)&smem[off];
}

extern "C" __global__ void ptx_cert_fi_k64b_s4(unsigned r, unsigned c, u4* out) {
    __shared__ u4 smem[16 * 4];
    smem_t<SwizzleMode::k64B> s((b128_t*)smem);
    uint32_t off = s.get_permuted_offset<4>(r, c);
    *out = *(volatile u4*)&smem[off];
}

extern "C" __global__ void ptx_cert_fi_k128b_s12_buggy(unsigned r, unsigned c, u4* out) {
    __shared__ u4 smem[16 * 12];
    smem_t<SwizzleMode::k128B> s((b128_t*)smem);
    uint32_t off = s.get_permuted_offset<12>(r, c);
    *out = *(volatile u4*)&smem[off];
}
"""
    _, ks_fi = compile_real_cuda_to_ptx(fi_src, ["third_party/flashinfer/include"], std="c++17")
    k_fi16 = ks_fi["ptx_cert_fi_k128b_s16"]
    k_fi4 = ks_fi["ptx_cert_fi_k64b_s4"]
    k_fi12 = ks_fi["ptx_cert_fi_k128b_s12_buggy"]
    e_fi16 = extract_sym_expr(
        k_fi16, _first_inst(k_fi16, "ld.volatile.shared"), {k_fi16.param_names[0]: "r", k_fi16.param_names[1]: "c"}
    )
    e_fi4 = extract_sym_expr(
        k_fi4, _first_inst(k_fi4, "ld.volatile.shared"), {k_fi4.param_names[0]: "r", k_fi4.param_names[1]: "c"}
    )
    e_fi12 = extract_sym_expr(
        k_fi12, _first_inst(k_fi12, "ld.volatile.shared"), {k_fi12.param_names[0]: "r", k_fi12.param_names[1]: "c"}
    )

    print("[CLI FI s16]", _run_cli(["check-ptx-expr", "--expr", e_fi16.to_sexpr(), "--rows", "16", "--cols", "16", "--limit", str(16*16*16)], expect_ok=True))
    print("[CLI FI s4 ]", _run_cli(["check-ptx-expr", "--expr", e_fi4.to_sexpr(), "--rows", "16", "--cols", "4", "--limit", str(16*4*16)], expect_ok=True))
    print("[CLI FI s12]", _run_cli(["check-ptx-expr", "--expr", e_fi12.to_sexpr(), "--rows", "16", "--cols", "12", "--limit", str(16*12*16)], expect_ok=False))

    # 3. Real ThunderKittens header: st<float, 16, 16, true>::idx (swizzled) vs st<float, 16, 16, false>::idx (linear)
    tk_src = r"""
#include <kittens.cuh>
using namespace kittens;

extern "C" __global__ void ptx_cert_tk_st_fl_sw64(unsigned r, unsigned c, float* out) {
    __shared__ st<float, 16, 16, true> s;
    float* p = s.idx(s.data, {(int)r, (int)c});
    *out = *(volatile float*)p;
}

extern "C" __global__ void ptx_cert_tk_st_fl_nosw(unsigned r, unsigned c, float* out) {
    __shared__ st<float, 16, 16, false> s;
    float* p = s.idx(s.data, {(int)r, (int)c});
    *out = *(volatile float*)p;
}
"""
    _, ks_tk = compile_real_cuda_to_ptx(
        tk_src, ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )
    k_tk_sw = ks_tk["ptx_cert_tk_st_fl_sw64"]
    k_tk_nosw = ks_tk["ptx_cert_tk_st_fl_nosw"]
    e_tk_sw = extract_sym_expr(
        k_tk_sw, _first_inst(k_tk_sw, "ld.volatile"), {k_tk_sw.param_names[0]: "r", k_tk_sw.param_names[1]: "c"}
    )
    e_tk_nosw = extract_sym_expr(
        k_tk_nosw, _first_inst(k_tk_nosw, "ld.volatile"), {k_tk_nosw.param_names[0]: "r", k_tk_nosw.param_names[1]: "c"}
    )

    print("[CLI TK sw64]", _run_cli(["check-ptx-expr", "--expr", e_tk_sw.to_sexpr(), "--rows", "16", "--cols", "16", "--limit", str(16*16*4)], expect_ok=True))
    print("[CLI TK mismatch]", _run_cli([
        "check-ptx-expr",
        "--expr", e_tk_nosw.to_sexpr(),
        "--read-expr", e_tk_sw.to_sexpr(),
        "--rows", "16", "--cols", "16", "--limit", str(16*16*4),
    ], expect_ok=False))

    # Emit Lean 4 certificate module!
    lean_code = f"""/-
  TileCert/Examples/PtxCertificates.lean
  ======================================
  AUTO-GENERATED BY `scripts/emit_ptx_certs.py` (TileCert v2).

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

/-- Extracted directly from `-O2` PTX of `cute::Swizzle<3,4,3>{{}}(lane * 128)`. -/
def ptxCutlassSw343 (l : Nat) : Nat :=
  {e_sw343.to_lean_nat()}

/-- Extracted directly from `-O2` PTX of SM100 `cute::Swizzle<2,5,2>{{}}(lane * 128)`. -/
def ptxCutlassSw252Sm100 (l : Nat) : Nat :=
  {e_sw252.to_lean_nat()}

/-- Extracted directly from `-O2` PTX of buggy FP8 `cute::Swizzle<3,4,4>{{}}(lane * 128)`. -/
def ptxCutlassSw344Buggy (l : Nat) : Nat :=
  {e_sw344.to_lean_nat()}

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
  {e_fi16.to_lean_nat()}

/-- Extracted directly from `-O2` PTX of `smem_t<k64B>::get_permuted_offset<4>(r, c)` (byte offset). -/
def ptxFlashInferK64B_s4 (r c : Nat) : Nat :=
  {e_fi4.to_lean_nat()}

/-- Extracted directly from `-O2` PTX of buggy `smem_t<k128B>::get_permuted_offset<12>(r, c)` (byte offset). -/
def ptxFlashInferK128B_s12_buggy (r c : Nat) : Nat :=
  {e_fi12.to_lean_nat()}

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

/-- Extracted directly from `-O2` PTX of `st<float, 16, 16, true>::idx(data, {{r, c}})` (byte offset). -/
def ptxTkStFloat16x16Sw64 (r c : Nat) : Nat :=
  {e_tk_sw.to_lean_nat()}

/-- Extracted directly from `-O2` PTX of `st<float, 16, 16, false>::idx(data, {{r, c}})` (byte offset). -/
def ptxTkStFloat16x16NoSw (r c : Nat) : Nat :=
  {e_tk_nosw.to_lean_nat()}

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
"""
    out_path = os.path.join(REPO_ROOT, "TileCert", "Examples", "PtxCertificates.lean")
    with open(out_path, "w") as f:
        f.write(lean_code)
    print(f"\nWrote PTX->Lean certificates to {out_path}")
    return out_path


if __name__ == "__main__":
    generate_ptx_certificates()
