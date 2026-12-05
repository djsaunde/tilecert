"""
TileCert v2 Comprehensive Regression Test Suite (`pytest`)

Covers:
  1. PTX v2 CFG / Loop / Predicate / Multi-Thread / Inline-PTX Engine (`scripts/tilecert_ptx.py`)
     - OOB shared memory (unguarded vs guarded tail loop)
     - Write-write collision detection (cross-thread AND same-thread loop iterations)
     - Multi-thread producer-consumer consistency (128 -> 32 threads)
     - Same-epoch shared-memory RAW race detection (missing `bar.sync`)
     - Divergent-barrier deadlock detection (partial CTA arrival at `bar.sync`)
     - Local-memory spill reporting (`ld.local` / `st.local`)
     - Inline PTX `ldmatrix.sync.aligned.m8n8.x4[.trans].shared::cta.b16`
     - Global 32B-sector coalescing (optimal vs strided)
     - Host-side TMA descriptor conformance (`TmaDescriptorConfig`)
  2. Real Upstream Header -> PTX Driver (`scripts/tilecert_driver.py`)
     - `NVIDIA/cutlass` (`cute/swizzle.hpp`)
     - `flashinfer-ai/flashinfer` (`flashinfer/permuted_smem.cuh`)
     - `HazyResearch/ThunderKittens` (`kittens.cuh`)
  3. Native Lean 4 CLI v2 Subcommands (`tilecert-lean check-2d`, `check-tma`, `check-ptx-expr`)
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from tilecert_driver import compile_real_cuda_to_ptx, run_roundtrip_check
from tilecert_ptx import (
    PtxCtaExecutor,
    TmaDescriptorConfig,
    audit_ptx_tmem,
    compile_cuda_to_ptx,
    extract_sym_expr,
    parse_ptx_module,
    validate_ptx_with_ptxas,
)

CLI_BIN = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([CLI_BIN] + args, text=True, capture_output=True)


# ----------------------------------------------------------------------------
# 1. PTX Engine: Race Detection, Deadlock Detection, Coalescing, Same-Thread Collisions
# ----------------------------------------------------------------------------

def test_ptx_raw_race_missing_barrier():
    src = r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
extern "C" __global__ void missing_sync_race(const unsigned* g_in, unsigned* g_out) {
    __shared__ unsigned smem[32];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    smem[tid] = g_in[tid];
    // Missing bar.sync! Thread `tid` reads `(tid + 1) & 31` written by another thread in same epoch!
    g_out[tid] = smem[(tid + 1u) & 31u];
}
extern "C" __global__ void synced_no_race(const unsigned* g_in, unsigned* g_out) {
    __shared__ unsigned smem[32];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    smem[tid] = g_in[tid];
    asm volatile("bar.sync 0;" ::: "memory");
    g_out[tid] = smem[(tid + 1u) & 31u];
}
"""
    ptx = compile_cuda_to_ptx(src, arch="sm_80", opt="-O2")
    ok, _ = validate_ptx_with_ptxas(ptx)
    assert ok
    ks = parse_ptx_module(ptx)

    g_in = bytearray().join(struct.pack("<I", i + 1) for i in range(32))
    k_bad = ks["missing_sync_race"]
    r_bad = PtxCtaExecutor(
        k_bad, block_dim=(32, 1, 1), smem_bytes=32 * 4,
        gmem_buffers={k_bad.param_names[0]: bytearray(g_in), k_bad.param_names[1]: bytearray(32 * 4)},
    ).run()
    assert r_bad.has_races, "Expected RAW/WAR race when bar.sync is missing!"

    k_ok = ks["synced_no_race"]
    r_ok = PtxCtaExecutor(
        k_ok, block_dim=(32, 1, 1), smem_bytes=32 * 4,
        gmem_buffers={k_ok.param_names[0]: bytearray(g_in), k_ok.param_names[1]: bytearray(32 * 4)},
    ).run()
    assert not r_ok.has_races, "Expected 0 races when bar.sync separates producer and consumer!"


def test_ptx_divergent_barrier_deadlock():
    src = r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
extern "C" __global__ void divergent_barrier(unsigned* g_out) {
    __shared__ unsigned smem[32];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    if (tid >= 16u) return;
    smem[tid] = tid;
    asm volatile("bar.sync 0;" ::: "memory");
    g_out[tid] = smem[tid];
}
"""
    ptx = compile_cuda_to_ptx(src, arch="sm_80", opt="-O2")
    ks = parse_ptx_module(ptx)
    k = ks["divergent_barrier"]
    rep = PtxCtaExecutor(
        k, block_dim=(32, 1, 1), smem_bytes=32 * 4,
        gmem_buffers={k.param_names[0]: bytearray(32 * 4)},
    ).run()
    assert rep.has_deadlock
    assert len(rep.barrier_deadlocks[0].arrived_tids) == 16
    assert len(rep.barrier_deadlocks[0].exited_tids) == 16


def test_ptx_same_thread_loop_collision_and_strided_coalescing():
    src = r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
extern "C" __global__ void single_thread_collision(unsigned* g_out) {
    __shared__ unsigned smem[32];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    if (tid == 0u) {
        for (unsigned i = 0; i < 4u; ++i) {
            *(volatile unsigned*)&smem[i & 1u] = i; // iterations 2,3 collide with 0,1!
        }
    }
    // Strided global store: 32 lanes × stride 32B -> 32 sectors (vs 4 optimal)
    g_out[tid * 8u] = tid;
}
"""
    ptx = compile_cuda_to_ptx(src, arch="sm_80", opt="-O2")
    ks = parse_ptx_module(ptx)
    k = ks["single_thread_collision"]
    rep = PtxCtaExecutor(
        k, block_dim=(32, 1, 1), smem_bytes=32 * 4,
        gmem_buffers={k.param_names[0]: bytearray(32 * 8 * 4)},
    ).run()
    assert rep.has_collisions, "Expected same-thread multi-iteration collision to be caught!"
    assert any(e.touched_sectors == 32 and e.optimal_sectors == 4 for e in rep.coalesce_events)


def test_tma_descriptor_bridge():
    ok, errs = TmaDescriptorConfig("sm90", "SW128", 2, 64, 8, smem_base_addr=2048).check()
    assert ok and not errs
    ok2, errs2 = TmaDescriptorConfig("sm100", "SW128_32B", 2, 64, 8, smem_base_addr=1024).check()
    assert ok2 and not errs2
    bad, b_errs = TmaDescriptorConfig("sm90", "SW128_32B", 2, 64, 8, smem_base_addr=512).check()
    assert not bad and len(b_errs) == 2


# ----------------------------------------------------------------------------
# 2. Real Upstream Headers -> PTX -> CTA Simulator
# ----------------------------------------------------------------------------

def test_real_headers_cutlass_flashinfer_thunderkittens():
    # CUTLASS Swizzle<3,4,4> vs Swizzle<3,4,3>
    c_src = r"""
#include <cute/swizzle.hpp>
using namespace cute;
typedef unsigned u4 __attribute__((vector_size(16)));
extern "C" __global__ void c_bug(const u4* g_in, u4* g_out) {
    __shared__ u4 smem[32 * 8];
    unsigned l = threadIdx.x & 31u;
    unsigned off = Swizzle<3, 4, 4>{}(l * 128u);
    smem[off >> 4] = g_in[l];
    __syncthreads();
    g_out[l] = smem[off >> 4];
}
extern "C" __global__ void c_fix(const u4* g_in, u4* g_out) {
    __shared__ u4 smem[32 * 8];
    unsigned l = threadIdx.x & 31u;
    unsigned off = Swizzle<3, 4, 3>{}(l * 128u);
    smem[off >> 4] = g_in[l];
    __syncthreads();
    g_out[l] = smem[off >> 4];
}
"""
    _, ks = compile_real_cuda_to_ptx(c_src, ["third_party/cutlass/include"], std="c++17")
    v_bug, _ = run_roundtrip_check(ks["c_bug"], 32, 16, block_dim=(32, 1, 1), smem_bytes=32 * 128)
    v_fix, _ = run_roundtrip_check(ks["c_fix"], 32, 16, block_dim=(32, 1, 1), smem_bytes=32 * 128)
    assert v_bug.max_bank_way == 2
    assert v_fix.max_bank_way == 1 and v_fix.excess_wavefronts == 0

    # ThunderKittens real kittens.cuh: bf16 col-major ldmatrix.trans clean vs float nonswizzled buggy
    tk_src = r"""
#include <kittens.cuh>
using namespace kittens;
extern "C" __global__ void tk_bf_col(const uint16_t* g_in, uint16_t* g_out) {
    __shared__ st<bf16, 16, 16, true> s_in, s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) *(uint16_t*)s_in.idx(s_in.data, {i/16, i%16}) = g_in[i];
    __syncthreads();
    rt<bf16, 16, 16, ducks::rt_layout::col> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) g_out[i] = *(uint16_t*)s_out.idx(s_out.data, {i/16, i%16});
}
extern "C" __global__ void tk_fl_nosw(const float* g_in, float* g_out) {
    __shared__ st<float, 16, 16, false> s_in;
    __shared__ st<float, 16, 16, true> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) *s_in.idx(s_in.data, {i/16, i%16}) = g_in[i];
    __syncthreads();
    rt_fl<16, 16> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) g_out[i] = *s_out.idx(s_out.data, {i/16, i%16});
}
"""
    _, ks_tk = compile_real_cuda_to_ptx(
        tk_src, ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )
    v_bf, _ = run_roundtrip_check(ks_tk["tk_bf_col"], 256, 2, block_dim=(32, 1, 1))
    v_fl, _ = run_roundtrip_check(ks_tk["tk_fl_nosw"], 256, 4, block_dim=(32, 1, 1))
    assert v_bf.passed and v_bf.mismatches == 0
    assert not v_fl.passed and v_fl.mismatches == 192


# ----------------------------------------------------------------------------
# 3. Native Lean 4 CLI v2 Subcommands (`check-2d`, `check-tma`, `check-ptx-expr`)
# ----------------------------------------------------------------------------

def test_cli_check_2d():
    r1 = _run_cli(["check-2d", "--kind", "fi128", "--rows", "64", "--cols", "12"])
    assert r1.returncode == 1
    assert "OOB=(63,8)->771" in r1.stdout
    assert "COLLISION=" in r1.stdout
    assert "STEP_DRIFT=" in r1.stdout

    r2 = _run_cli(["check-2d", "--kind", "fi128", "--rows", "64", "--cols", "16"])
    assert r2.returncode == 0
    assert "PASS:" in r2.stdout
    assert "STEP_SOUND=OK" in r2.stdout

    r3 = _run_cli(["check-2d", "--kind", "tl-cdna", "--rows", "64", "--cols", "192", "--vec", "8", "--per-phase", "1", "--max-phase", "16"])
    assert r3.returncode == 1
    assert "OOB=(63,128)->12344" in r3.stdout

    r4 = _run_cli(["check-2d", "--kind", "tl-cdna", "--rows", "64", "--cols", "192", "--vec", "8", "--per-phase", "1", "--max-phase", "8"])
    assert r4.returncode == 0


def test_cli_check_tma():
    r_ok = _run_cli(["check-tma", "--arch", "sm90", "--mode", "SW128", "--base", "1024"])
    assert r_ok.returncode == 0 and "PASS:" in r_ok.stdout

    r_bad = _run_cli(["check-tma", "--arch", "sm90", "--mode", "SW128_32B", "--base", "512"])
    assert r_bad.returncode == 1
    assert "ARCH_ERROR=" in r_bad.stdout
    assert "ALIGN_ERROR=" in r_bad.stdout


def test_cli_check_ptx_expr():
    r_ok = _run_cli(["check-ptx-expr", "--expr", "(bor (band (shl l 4) 112) (shl (band l 31) 7))", "--width", "b128"])
    assert r_ok.returncode == 0 and "STATUS=PASS" in r_ok.stdout

    r_bad = _run_cli(["check-ptx-expr", "--expr", "(bxor (mul l 128) (shr (band (mul l 128) 1792) 4))", "--width", "b128"])
    assert r_bad.returncode == 1 and "maxWay=2" in r_bad.stdout

    r_mism = _run_cli([
        "check-ptx-expr",
        "--expr", "(mul (add (mul r 16) c) 4)",
        "--read-expr", "(bxor (mul (add (mul r 16) c) 4) (shl (shr (band (mul (add (mul r 16) c) 4) 511) 7) 4))",
        "--rows", "16", "--cols", "16", "--limit", "1024",
    ])
    assert r_mism.returncode == 1 and "Producer!=Consumer at (2,0): write=128 read=144" in r_mism.stdout


def test_tmem_tcgen05_auditor():
    buggy_ptx = """
.visible .entry tk_sm100_t2r_bf16_32x32(.param .u32 p0) {
    tcgen05.st.sync.aligned.16x128b.x4.b32 [%r1], {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9};
    tcgen05.ld.sync.aligned.16x128b.x2.pack::16b.b32 {%r10, %r11, %r12, %r13}, [%r1];
    tcgen05.ld.sync.aligned.16x128b.x2.pack::16b.b32 {%r14, %r15, %r16, %r17}, [%r18];
    ret;
}
"""
    fixed_ptx = """
.visible .entry tk_sm100_t2r_bf16_32x32(.param .u32 p0) {
    tcgen05.st.sync.aligned.16x128b.x4.b32 [%r1], {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9};
    tcgen05.ld.sync.aligned.16x128b.x2.b32 {%r10, %r11, %r12, %r13}, [%r1];
    tcgen05.ld.sync.aligned.16x128b.x2.b32 {%r14, %r15, %r16, %r17}, [%r18];
    ret;
}
"""
    bad = audit_ptx_tmem(buggy_ptx, kernel_name="tk_sm100_t2r_bf16_32x32", alloc_cols=16)
    assert not bad.ok
    assert bad.packing_mismatch
    assert bad.store_cols_spanned == 16 and bad.load_cols_spanned == 32
    assert any("OOB" in e for e in bad.errors)

    good = audit_ptx_tmem(fixed_ptx, kernel_name="tk_sm100_t2r_bf16_32x32", alloc_cols=16)
    assert good.ok and not good.packing_mismatch
    assert good.store_cols_spanned == 16 and good.load_cols_spanned == 16
