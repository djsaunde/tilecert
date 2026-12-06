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
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tilecert.driver import compile_real_cuda_to_ptx, run_roundtrip_check
from tilecert.ptx import (
    PtxCtaExecutor,
    TmaDescriptorConfig,
    audit_ptx_module,
    audit_ptx_tmem,
    compile_cuda_to_ptx,
    extract_sym_expr,
    extract_sym_expr_paths,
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
    ok, msg = validate_ptx_with_ptxas(ptx)
    assert ok or msg == "ptxas not found", msg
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

@pytest.mark.skipif(
    not (
        os.path.isdir(os.path.join(REPO_ROOT, "third_party/cutlass/include"))
        and os.path.isdir(os.path.join(REPO_ROOT, "third_party/ThunderKittens/include"))
    ),
    reason="third_party reference headers (cutlass/ThunderKittens) not cloned",
)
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


def test_audit_ptx_module_and_griddepcontrol():
    ptx = """
.version 8.7
.target sm_100a
.address_size 64

.weak .entry weak_pdl_kernel(.param .u64 out_ptr) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    griddepcontrol.wait;
    ld.param.u64 %rd1, [out_ptr];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r1;
    griddepcontrol.launch_dependents;
    ret;
}

.visible .entry bad_tmem_alloc(.param .u32 p0) {
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 768;
    ret;
}
"""
    audits = audit_ptx_module(ptx, arch="sm_100a")
    assert len(audits) == 2
    assert audits[0].name == "weak_pdl_kernel" and audits[0].ok
    assert audits[1].name == "bad_tmem_alloc" and not audits[1].ok
    assert any("512" in e for e in audits[1].errors)

    parsed = parse_ptx_module(ptx)
    out_buf = bytearray(32 * 4)
    ex = PtxCtaExecutor(
        parsed["weak_pdl_kernel"],
        block_dim=(32, 1, 1),
        gmem_buffers={"out_ptr": out_buf},
    )
    rep = ex.run()
    assert not rep.has_oob
    for lane in range(32):
        assert struct.unpack_from("<I", out_buf, lane * 4)[0] == lane


def test_cfg_symbolic_slicer_loops_branches_and_neg_offset():
    """Gap 3: CFG-aware symbolic PTX -> Lean lowering across loops (IV `k`), `selp`, diamonds, and `[%r+-8]`."""
    looped_ptx = """
.version 8.7
.target sm_100a
.address_size 64
.extern .shared .align 16 .b8 smem_buf[];

.visible .entry looped_swizzle_kernel(.param .u32 iters) {
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [iters];
    // Conflict-free stride-4B per lane, initialized +8 then accessed at [%r4+-8], loop stride +128B
    shl.b32 %r3, %r1, 2;
    add.s32 %r4, %r3, 8;
    mov.u32 %r5, 0;
$L_LOOP:
    st.shared.u32 [%r4+-8], %r1;
    add.s32 %r4, %r4, 128;
    add.s32 %r5, %r5, 1;
    setp.lt.u32 %p1, %r5, %r2;
    @%p1 bra $L_LOOP;
    ret;
}

.visible .entry selp_branch_kernel(.param .u32 flag) {
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [flag];
    setp.ne.u32 %p1, %r2, 0;
    shl.b32 %r3, %r1, 2;   // 4B stride -> bank-conflict-free
    shl.b32 %r4, %r1, 7;   // 128B stride -> 32-way conflict
    selp.b32 %r5, %r3, %r4, %p1;
    st.shared.u32 [%r5], %r1;
    ret;
}
"""
    parsed = parse_ptx_module(looped_ptx)
    # 1. Looped kernel: extract IV `k` with stride 128 & verify across k=0..31 in native Lean CLI!
    kl = parsed["looped_swizzle_kernel"]
    st_idx = next(i for i, ins in enumerate(kl.insts) if ins.opcode.startswith("st.shared"))
    paths = extract_sym_expr_paths(kl, st_idx, {"%tid.x": "l"})
    assert len(paths) == 1
    assert paths[0].iv_strides == {"k": 128}
    sx = paths[0].expr.to_sexpr()
    r = _run_cli(["check-ptx-expr", "--expr", sx, "--width", "b32", "--iv-bound", "32"])
    assert r.returncode == 0 and "iv_iters=32" in r.stdout

    # Also check `[%r4+-8]` executes cleanly in concrete PtxCtaExecutor with zero OOB/collisions!
    ex = PtxCtaExecutor(kl, block_dim=(32, 1, 1), smem_bytes=1024, params={"iters": 4})
    rep = ex.run()
    assert not rep.has_oob and not rep.has_collisions and rep.bank_conflict_free

    # 2. `selp` kernel: extracts BOTH paths; path 0 is conflict-free, path 1 has 32-way conflict!
    ks = parsed["selp_branch_kernel"]
    st2 = next(i for i, ins in enumerate(ks.insts) if ins.opcode.startswith("st.shared"))
    spaths = extract_sym_expr_paths(ks, st2, {"%tid.x": "l"}, max_paths=4)
    assert len(spaths) == 2
    r_ok = _run_cli(["check-ptx-expr", "--expr", spaths[0].expr.to_sexpr(), "--width", "b32"])
    r_bad = _run_cli(["check-ptx-expr", "--expr", spaths[1].expr.to_sexpr(), "--width", "b32"])
    assert r_ok.returncode == 0 and "BankConflictFree" in r_ok.stdout
    assert r_bad.returncode == 1 and "maxWay=32" in r_bad.stdout


def test_fused_tma_tcgen05_audit_and_abstract_executor():
    """Gap 2: Per-instruction TMEM bounds on fused MMA kernels + abstract TMA/tcgen05 execution."""
    fused_good_ptx = """
.version 8.7
.target sm_100a
.address_size 64

.visible .entry fused_sm100_good(.param .u64 desc_ptr) {
    .shared .align 128 .b8 tile_a[4096];
    .shared .align 8 .b32 tmem_addr_slot[1];
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    mov.u32 %r1, tile_a;
    mov.u32 %r2, tmem_addr_slot;
    elect.sync _|%p1, 0xffffffff;
    @%p1 cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r3, %r4}], [%r2];
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 256;
    ld.shared.u32 %r5, [%r2];
    tcgen05.mma.cta_group::1.kind::f16 [%r5], %rd2, %rd3, %r6, %p1;
    tcgen05.st.sync.aligned.16x128b.x4.b32 [%r5], {%r7, %r8, %r9, %r10};
    tcgen05.ld.sync.aligned.16x128b.x4.b32 {%r11, %r12, %r13, %r14}, [%r5];
    ret;
}

.visible .entry fused_sm100_bad_tmem_oob(.param .u32 p0) {
    .shared .align 8 .b32 tmem_addr_slot[1];
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    .reg .pred %p1;
    mov.u32 %r2, tmem_addr_slot;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r2], 256;
    ld.shared.u32 %r5, [%r2];
    tcgen05.mma.cta_group::1.kind::f16 [%r5], %rd2, %rd3, %r6, %p1;
    add.u32 %r6, %r5, 240;
    // Per-instruction span = 32 cols at offset 240 -> end_col 272 > alloc 256!
    tcgen05.ld.sync.aligned.16x128b.x8.b32 {%r7, %r8, %r9, %r10}, [%r6];
    ret;
}

.visible .entry bad_tmem_non_pow2_and_tma_misalign(.param .u32 p0) {
    .shared .align 128 .b8 tile_a[4096];
    .shared .align 8 .b32 slot[1];
    .reg .b32 %r<8>;
    .reg .b64 %rd<2>;
    mov.u32 %r1, tile_a;
    add.u32 %r2, %r1, 8;
    mov.u32 %r3, slot;
    cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%r2], [%rd1, {%r4, %r5}], [%r3];
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], 96;
    tcgen05.st.sync.aligned.16x128b.x4.b32 [%r6], {%r4, %r5};
    tcgen05.ld.sync.aligned.16x128b.x4.pack::16b.b32 {%r4, %r5}, [%r6];
    ret;
}
"""
    audits = audit_ptx_module(fused_good_ptx, arch="sm_100a")
    by_name = {a.name: a for a in audits}
    assert by_name["fused_sm100_good"].ok
    assert by_name["fused_sm100_good"].tcgen05_mma_ops == 1
    assert by_name["fused_sm100_good"].tma_ops == 1

    # Fused MMA kernel per-instruction TMEM OOB caught statically!
    assert not by_name["fused_sm100_bad_tmem_oob"].ok
    assert any("272" in e and "256" in e for e in by_name["fused_sm100_bad_tmem_oob"].errors)

    # Non-power-of-2 tcgen05.alloc caught statically!
    assert not by_name["bad_tmem_non_pow2_and_tma_misalign"].ok
    assert any("power-of-2" in e for e in by_name["bad_tmem_non_pow2_and_tma_misalign"].errors)

    # Abstract CTA execution checks TMA alignment, TMEM OOB, and TMEM packing mismatches dynamically!
    parsed = parse_ptx_module(fused_good_ptx)
    rep_ok = PtxCtaExecutor(parsed["fused_sm100_good"], block_dim=(32, 1, 1), smem_bytes=8192).run()
    assert not rep_ok.tmem_oobs and not rep_ok.tmem_packing_errors and not rep_ok.tma_alignment_errors

    rep_oob = PtxCtaExecutor(parsed["fused_sm100_bad_tmem_oob"], block_dim=(32, 1, 1), smem_bytes=4096).run()
    assert any("272" in e for e in rep_oob.tmem_oobs)

    rep_bad = PtxCtaExecutor(parsed["bad_tmem_non_pow2_and_tma_misalign"], block_dim=(32, 1, 1), smem_bytes=8192).run()
    assert len(rep_bad.tma_alignment_errors) > 0
    assert len(rep_bad.tmem_packing_errors) > 0
    assert any("96" in e for e in rep_bad.tmem_oobs)


def test_cli_audit_ptx_audit_binary_and_wrap_nvcc(tmp_path):
    """Gap 1: Zero-config `tilecert audit-ptx`, `audit-binary` (cuobjdump), and `wrap-nvcc` + SARIF."""
    import json
    import stat

    good_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry clean_k(.param .u32 p0) {
    .reg .b32 %r<4>;
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    st.shared.u32 [%r2], %r1;
    ret;
}
"""
    bad_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry bad_k(.param .u32 p0) {
    .reg .b32 %r<4>;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 768;
    ret;
}
"""
    ptx_good = tmp_path / "good.ptx"
    ptx_bad = tmp_path / "bad.ptx"
    ptx_good.write_text(good_ptx)
    ptx_bad.write_text(bad_ptx)

    # 1. `tilecert audit-ptx` with `--lean`, `--json`, `--sarif`
    json_out = tmp_path / "audit.json"
    sarif_out = tmp_path / "audit.sarif"
    r1 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "audit-ptx", str(ptx_good), "--lean", "--json", str(json_out), "--sarif", str(sarif_out)],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r1.returncode == 0
    jdata = json.loads(json_out.read_text())
    assert len(jdata) == 1 and jdata[0]["ok"] and jdata[0]["smem_sites_verified_bcf"] == 1
    assert jdata[0]["smem_site_reports"][0]["lean_verified"] is True
    sdata = json.loads(sarif_out.read_text())
    assert sdata["version"] == "2.1.0" and sdata["runs"][0]["results"] == []

    # 2. `tilecert audit-binary` via mock `cuobjdump --dump-ptx` (multi-arch fatbin output)
    mock_cuobjdump = tmp_path / "mock_cuobjdump"
    mock_cuobjdump.write_text(
        f"""#!/usr/bin/env bash
echo "Fatbin ptx code:"
echo "================"
cat "{ptx_good}"
echo "Fatbin ptx code:"
echo "================"
cat "{ptx_bad}"
"""
    )
    mock_cuobjdump.chmod(mock_cuobjdump.stat().st_mode | stat.S_IEXEC)
    fake_so = tmp_path / "libkernels.so"
    fake_so.write_bytes(b"ELF_FAKE")
    sarif_bin = tmp_path / "bin.sarif"
    env = dict(os.environ, TILECERT_CUOBJDUMP=str(mock_cuobjdump))
    r2 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "audit-binary", str(fake_so), "--sarif", str(sarif_bin)],
        cwd=REPO_ROOT, env=env, text=True, capture_output=True,
    )
    assert r2.returncode == 1
    assert "clean_k" in r2.stdout and "bad_k" in r2.stdout
    sbin = json.loads(sarif_bin.read_text())
    assert len(sbin["runs"][0]["results"]) >= 1
    assert sbin["runs"][0]["results"][0]["level"] == "error"

    # 3. `tilecert wrap-nvcc` (transparent build passthrough + sidecar `-ptx` + `--strict` gate)
    mock_nvcc = tmp_path / "mock_nvcc"
    mock_nvcc.write_text(
        f"""#!/usr/bin/env bash
out=""
is_ptx=0
src=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -ptx) is_ptx=1; shift ;;
    *.cu) src="$1"; shift ;;
    *) shift ;;
  esac
done
if [[ "$is_ptx" -eq 1 ]]; then
  if [[ "$src" == *bad* ]]; then
    cat "{ptx_bad}" > "$out"
  else
    cat "{ptx_good}" > "$out"
  fi
else
  echo "OBJ_OK" > "$out"
fi
"""
    )
    mock_nvcc.chmod(mock_nvcc.stat().st_mode | stat.S_IEXEC)
    cu_good = tmp_path / "kernel_good.cu"
    cu_bad = tmp_path / "kernel_bad.cu"
    cu_good.write_text("// stub")
    cu_bad.write_text("// stub")
    rep_dir = tmp_path / "reports"
    env_wrap = dict(os.environ)
    env_wrap.pop("TILECERT_CUOBJDUMP", None)

    # Clean kernel compiles .o AND triggers sidecar -ptx audit -> exit 0 + JSON report written!
    r3 = subprocess.run(
        [
            sys.executable, "-m", "tilecert.cli", "wrap-nvcc",
            "--real-nvcc", str(mock_nvcc), "--report-dir", str(rep_dir), "--strict", "--",
            "-c", "-arch=sm_100a", str(cu_good), "-o", str(tmp_path / "good.o"),
        ],
        cwd=REPO_ROOT, env=env_wrap, text=True, capture_output=True,
    )
    assert r3.returncode == 0
    assert (tmp_path / "good.o").exists()
    assert len(list(rep_dir.glob("*.json"))) == 1

    # Buggy kernel fails under `--strict`!
    r4 = subprocess.run(
        [
            sys.executable, "-m", "tilecert.cli", "wrap-nvcc",
            "--real-nvcc", str(mock_nvcc), "--report-dir", str(rep_dir), "--strict", "--",
            "-c", "-arch=sm_100a", str(cu_bad), "-o", str(tmp_path / "bad.o"),
        ],
        cwd=REPO_ROOT, env=env_wrap, text=True, capture_output=True,
    )
    assert r4.returncode == 1
    assert "768" in r4.stderr


def test_issues_1_5_6_7_arch_store_b256_and_alignment_traps():
    """Verify Issues #1 (SM80/SM89/SM120), #5 (load vs store broadcasts), #6 (b256), #7 (alignment traps)."""
    # Issue #1: SM120 100 KiB SMEM limit & tcgen05 rejection + SM80 TMA rejection
    sm120_bad_smem = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry big_smem(.param .u32 p0) {
    .shared .align 16 .b8 buf[131072];
    ret;
}
.visible .entry bad_tcgen05_on_sm120(.param .u32 p0) {
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 64;
    ret;
}
"""
    a120 = {a.name: a for a in audit_ptx_module(sm120_bad_smem, arch="sm_120a", verify_smem_sites=False)}
    assert not a120["big_smem"].ok and any("102400B" in e for e in a120["big_smem"].errors)
    assert not a120["bad_tcgen05_on_sm120"].ok and any("sm_120a" in e for e in a120["bad_tcgen05_on_sm120"].errors)

    r_sm80 = _run_cli(["check-tma", "--arch", "sm80", "--mode", "SW128", "--base", "1024"])
    assert r_sm80.returncode == 1
    r_sm120_ok = _run_cli(["check-tma", "--arch", "sm120", "--mode", "SW128", "--base", "1024"])
    assert r_sm120_ok.returncode == 0
    # Silicon-verified on physical RTX 5090 (sm_120): SW128_32B (Swizzle<2,5,2>) works on Load & Store,
    # and SW128_64B (Swizzle<1,6,1>) is Store-only across Blackwell (traps on TMA Load, succeeds on TMA Store).
    r_sm120_32b = _run_cli(["check-tma", "--arch", "sm120", "--mode", "SW128_32B", "--base", "1024"])
    assert r_sm120_32b.returncode == 0
    r_sm120_64b = _run_cli(["check-tma", "--arch", "sm120", "--mode", "SW128_64B", "--base", "1024"])
    assert r_sm120_64b.returncode == 0
    ok_120_32b, _ = TmaDescriptorConfig("sm120", "SW128_32B", 2, 64, 8, smem_base_addr=1024, direction="load").check()
    assert ok_120_32b
    ok_120_64b_st, _ = TmaDescriptorConfig("sm120", "SW128_64B", 2, 64, 8, smem_base_addr=1024, direction="store").check()
    assert ok_120_64b_st
    ok_120_64b_ld, errs_120_64b_ld = TmaDescriptorConfig("sm120", "SW128_64B", 2, 64, 8, smem_base_addr=1024, direction="load").check()
    assert not ok_120_64b_ld and any("store-only" in e for e in errs_120_64b_ld)

    # Issue #5 (silicon-validated on real H100 sm_90a & B200 sm_100a NCU):
    #   - Sub-word `st.shared.u8` at addr = tid byte-enable-combines (1-way, 0 conflicts!)
    #   - Same-word `st.shared.u32` at addr = 0 resolves in 1 wavefront (0 conflicts; race checked separately)
    #   - Two distinct words on bank 0 (`(l & 1) * 128`) -> exact 2-way (1 excess wavefront)
    #   - 32 distinct words on bank 0 (`l * 128`) -> exact 32-way (31 excess wavefronts)
    from tilecert.ptx import check_warp_bank_conflicts
    addrs_b8 = {l: l for l in range(32)}
    mw_ld, ex_ld, _ = check_warp_bank_conflicts(addrs_b8, 1, is_store=False)
    mw_st, ex_st, _ = check_warp_bank_conflicts(addrs_b8, 1, is_store=True)
    assert mw_ld == 1 and ex_ld == 0 and mw_st == 1 and ex_st == 0
    mw_2w, ex_2w, _ = check_warp_bank_conflicts({l: (l & 1) * 128 for l in range(32)}, 4, is_store=True)
    assert mw_2w == 2 and ex_2w == 1
    mw_32w, ex_32w, _ = check_warp_bank_conflicts({l: l * 128 for l in range(32)}, 4, is_store=True)
    assert mw_32w == 32 and ex_32w == 31

    # Issue #6: Blackwell b256 (32B contiguous = conflict-free; 64B stride = 2-way conflict)
    r_b256_ok = _run_cli(["check-ptx-expr", "--expr", "(mul l 32)", "--width", "b256"])
    assert r_b256_ok.returncode == 0 and "BankConflictFree (b256" in r_b256_ok.stdout
    r_b256_bad = _run_cli(["check-ptx-expr", "--expr", "(mul l 64)", "--width", "b256"])
    assert r_b256_bad.returncode == 1 and "maxWay=2" in r_b256_bad.stdout

    # Issue #7: Natural 16B alignment trap caught dynamically (FA#3309-style Swizzle<3,3,3> 8B misalignment!)
    misalign_ptx = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry misalign_v4(.param .u32 p0) {
    .shared .align 16 .b8 buf[1024];
    .reg .b32 %r<8>;
    mov.u32 %r1, buf;
    add.s32 %r2, %r1, 8;
    st.shared.v4.u32 [%r2], {%r3, %r4, %r5, %r6};
    ret;
}
"""
    k_ma = parse_ptx_module(misalign_ptx)["misalign_v4"]
    rep_ma = PtxCtaExecutor(k_ma, block_dim=(1, 1, 1), smem_bytes=1024).run()
    assert rep_ma.has_alignment_trap
    assert any("16B-aligned" in t for t in rep_ma.alignment_traps)


def test_unified_tilecert_check_cli(tmp_path):
    """Unified `tilecert check` dispatches cleanly across --layout, --tma, --2d, --ptx-expr, and .ptx files."""
    ptx_f = tmp_path / "k.ptx"
    ptx_f.write_text(".version 8.7\n.target sm_100a\n.address_size 64\n.visible .entry ok_k(.param .u32 p0) { ret; }\n")

    cmds = [
        (["check", "--layout", "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)", "--arch", "sm90", "--width", "b128"], 0),
        (["check", "--tma", "SW128_32B", "--base", "1024", "--arch", "sm100"], 0),
        (["check", "--tma", "SW128_32B", "--base", "1024", "--arch", "sm120"], 0),
        (["check", "--tma", "SW128_64B", "--base", "1024", "--arch", "sm100"], 0),
        (["check", "--tma", "SW128_64B", "--base", "1024", "--arch", "sm120"], 0),
        (["check", "--2d", "fi128", "--rows", "64", "--cols", "12"], 1),
        (["check", "--ptx-expr", "(mul l 32)", "--width", "b256"], 0),
        (["check", "--sf", "nvfp4", "--mn", "128", "--k", "64"], 0),
        (["check", "--sf", "nvfp4", "--mn", "128", "--k", "96"], 1),
        (["check", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "90"], 1),
        (["check", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "92", "--buf-bytes", "23552"], 0),
        (["check", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "92", "--buf-bytes", "23040"], 1),
        (["check", str(ptx_f)], 0),
    ]
    for args, exp_rc in cmds:
        r = subprocess.run([sys.executable, "-m", "tilecert.cli"] + args, cwd=REPO_ROOT, text=True, capture_output=True)
        assert r.returncode == exp_rc, f"args={args} rc={r.returncode} stdout={r.stdout} stderr={r.stderr}"


def test_tilecert_optimize_end_to_end(tmp_path):
    """Verified Layout Auto-Rewriter (`tilecert optimize`): emits & kernel-checks .lean + compiles .hpp."""
    hpp_out = tmp_path / "opt_sw128.hpp"
    lean_out = tmp_path / "opt_sw128.lean"

    # 1. Optimize an 8-way conflicting unswizzled (8, 128) : (128, 1) SMEM tile for SM90 ldmatrix_x4
    r1 = subprocess.run(
        [
            sys.executable, "-m", "tilecert.cli", "optimize",
            "--layout", "Layout<(8,128),(128,1)>",
            "--arch", "sm90", "--width", "ldmatrix_x4", "--access-mode", "col",
            "--name", "Sm90OptTile",
            "--out-hpp", str(hpp_out), "--out-lean", str(lean_out),
        ],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "STATUS=OPTIMIZED" in r1.stdout
    assert "ORIG_MAX_WAY=8" in r1.stdout and "NEW_MAX_WAY=1" in r1.stdout
    assert "SWIZZLE=Swizzle<3,4,3>" in r1.stdout
    assert hpp_out.exists() and lean_out.exists()

    # Kernel-check the emitted standalone Lean 4 equivalence certificate!
    r_lean = subprocess.run(["lake", "env", "lean", str(lean_out)], cwd=REPO_ROOT, text=True, capture_output=True)
    assert r_lean.returncode == 0, f"Emitted Lean cert failed:\n{r_lean.stdout}\n{r_lean.stderr}"

    # Compile the emitted C++20 CuTe header cleanly against CUTLASS with -Wall -Werror (when CUTLASS is present)
    cutlass_inc = os.path.join(REPO_ROOT, "third_party", "cutlass", "include")
    if os.path.isdir(cutlass_inc):
        cpp_check = tmp_path / "check_hpp.cpp"
        cpp_check.write_text(f'#include "{hpp_out}"\nint main() {{ return 0; }}\n')
        try:
            import nvidia.cuda_cccl as cccl
            import nvidia.cuda_nvcc as nvcc
            import nvidia.cuda_runtime as rt
            cmd = [
                "g++", "-std=c++20", "-O2", "-Wall", "-Werror",
                "-I", cutlass_inc,
                "-isystem", os.path.join(cccl.__path__[0], "include"),
                "-isystem", os.path.join(rt.__path__[0], "include"),
                "-isystem", os.path.join(nvcc.__path__[0], "include"),
                str(cpp_check), "-o", str(tmp_path / "check_hpp"),
            ]
            r_cpp = subprocess.run(cmd, text=True, capture_output=True)
            assert r_cpp.returncode == 0, f"Emitted C++20 header failed:\n{r_cpp.stderr}"
        except ImportError:
            pass

    # 2. Optimize a 32-way conflicting FP32 32x32 transpose column access on SM80
    r2 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "optimize", "--rows", "32", "--cols", "32", "--elem-bytes", "4", "--arch", "sm80", "--width", "b32"],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r2.returncode == 0 and "ORIG_MAX_WAY=32" in r2.stdout and "NEW_MAX_WAY=1" in r2.stdout

    # 3. Optimize a bank-conflicting PTX file directly!
    conf_ptx = tmp_path / "conf.ptx"
    conf_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry bad_col_load(.param .u32 p0) {
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 7;
    shl.b32 %r3, %r2, 7;
    ld.shared.v4.u32 {%r4, %r5, %r6, %r7}, [%r3];
    ret;
}
""")
    r3 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "optimize", str(conf_ptx), "--arch", "sm90"],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r3.returncode == 0 and "verified_rewrites=1" in r3.stdout and "Swizzle<3,4,3>" in r3.stdout


def test_issues_2_3_tmem_shapes_cp_and_row_ownership():
    # Issue #2: dp16x64b, dp16x32bx2, and tcgen05.cp scale-factor copies
    cp_ok_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry sf_cp_ok() {
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r0], 256;
    add.u32 %r1, %r0, 252;
    tcgen05.cp.cta_group::2.32x128b.warpx4 [%r1], %rd0;
    tcgen05.st.sync.aligned.16x32bx2.x4.b32 [%r0], {%r2, %r3, %r4, %r5};
    tcgen05.ld.sync.aligned.16x64b.x4.b32 {%r2, %r3, %r4, %r5}, [%r0];
    ret;
}
"""
    rep_ok = audit_ptx_tmem(cp_ok_ptx, alloc_cols=256)
    assert rep_ok.ok and rep_ok.max_single_instr_end_col == 256

    cp_oob_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry sf_cp_oob() {
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    add.u32 %r1, %r0, 254;
    tcgen05.cp.cta_group::2.32x128b.warpx4 [%r1], %rd0;
    ret;
}
"""
    rep_oob = audit_ptx_tmem(cp_oob_ptx, alloc_cols=256)
    assert not rep_oob.ok and rep_oob.max_single_instr_end_col == 258

    # Issue #3: 128-row 4-warp TMEM row ownership in PtxCtaExecutor
    # Warp w owns rows [32*w, 32*w + 32) encoded in taddr[31:16].
    row_ok_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry tmem_row_ok() {
    .shared .align 16 .b8 smem[64];
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r1, %r1, 3;
    shl.b32 %r2, %r1, 21;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [0], 64;
    tcgen05.st.sync.aligned.16x128b.x2.b32 [%r2], {%r4, %r5, %r6, %r7};
    ret;
}
"""
    k_ok = parse_ptx_module(row_ok_ptx)["tmem_row_ok"]
    sim_ok = PtxCtaExecutor(k_ok, block_dim=(128, 1, 1)).run()
    assert not sim_ok.tmem_oobs, f"Expected clean 4-warp TMEM row ownership, got: {sim_ok.tmem_oobs}"

    # Cross-warp bug: warp 0 accesses row 32 (owned by warp 1)!
    row_bad_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry tmem_row_bad() {
    .shared .align 16 .b8 smem[64];
    .reg .b32 %r<12>;
    mov.u32 %r2, 2097152;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [0], 64;
    tcgen05.st.sync.aligned.16x128b.x2.b32 [%r2], {%r4, %r5, %r6, %r7};
    ret;
}
"""
    k_bad = parse_ptx_module(row_bad_ptx)["tmem_row_bad"]
    sim_bad = PtxCtaExecutor(k_bad, block_dim=(32, 1, 1)).run()
    assert sim_bad.tmem_oobs and "outside warp-owned partition" in sim_bad.tmem_oobs[0]


def test_ptx_predicated_active_mask_and_loop_tagging_lean_verified():
    """Verify PTX `@%p` / `elect.sync` / `setp` active-lane masks, `in_loop` CFG tagging, and Lean 4 masked verification."""
    ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry masked_and_looped_kernel(.param .u32 n_iters) {
    .shared .align 128 .b8 smem[4096];
    .reg .pred %p<6>;
    .reg .b32 %r<16>;
    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [n_iters];
    // 1. Single-lane elect.sync store to constant address 0 (one-shot prologue -> NOT a 32-way conflict!)
    elect.sync _|%p1, 0xffffffff;
    @%p1 st.shared.u32 [0], %r0;
    // 2. Branch-guarded `if (lane == 0)` store to constant address 4 (one-shot -> NOT a 32-way conflict!)
    setp.ne.u32 %p2, %r0, 0;
    @%p2 bra $L_AFTER_INIT;
    st.shared.u32 [4], %r0;
$L_AFTER_INIT:
    // 3. Hot-loop 2-way conflicting store across all 32 lanes (stride 64B -> bank conflict inside loop!)
    shl.b32 %r2, %r0, 6;
    mov.u32 %r3, 0;
$L_HOT:
    st.shared.u32 [%r2], %r0;
    add.s32 %r3, %r3, 1;
    setp.lt.u32 %p3, %r3, %r1;
    @%p3 bra $L_HOT;
    ret;
}
"""
    audits = audit_ptx_module(ptx, arch="sm_100a", use_lean=True)
    assert len(audits) == 1
    a = audits[0]
    assert a.smem_sites_sliced == 3
    s_elect, s_branch, s_hot = a.smem_site_reports
    # elect.sync store: 1 active lane, conflict-free, not in loop, Lean-verified!
    assert s_elect.active_lanes == 1 and s_elect.bank_conflict_free and not s_elect.in_loop and s_elect.lean_verified
    # `if (lane == 0)` branch-guarded store: 1 active lane, conflict-free, not in loop, Lean-verified!
    assert s_branch.active_lanes == 1 and s_branch.bank_conflict_free and not s_branch.in_loop and s_branch.lean_verified
    # Hot loop store: 32 active lanes, 16-way conflict, in_loop=True, Lean-verified!
    assert s_hot.active_lanes == 32 and not s_hot.bank_conflict_free and s_hot.in_loop and s_hot.lean_verified


def test_native_lean_audit_ptx_zero_python_tcb(tmp_path):
    """Exercise compiled native `tilecert-lean audit-ptx` directly (zero Python in TCB):
    checks elect.sync/setp masks, hot-loop tagging, exact UInt32 sub/mad wraparound, and TMEM OOB."""
    import json
    lean_cli = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
    assert os.path.isfile(lean_cli), "Build `tilecert-lean` first with `LEAN_NUM_THREADS=2 lake build`"
    ptx_file = tmp_path / "native_ptx_audit.ptx"
    ptx_file.write_text(""".version 8.7
.target sm_100a
.address_size 64
.visible .entry clean_u32_wrap_and_elect(.param .u32 n) {
    .shared .align 128 .b8 smem[4096];
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    elect.sync _|%p1, 0xffffffff;
    @%p1 st.shared.u32 [0], %r0;
    // Exact 32-bit signed negative delta: (16*l + 16464) + (-14*l - 16464) = 2*l (conflict-free u16 load!)
    shl.b32 %r1, %r0, 4;
    add.s32 %r2, %r1, 16464;
    mad.lo.s32 %r3, %r0, -14, -16464;
    add.s32 %r4, %r2, %r3;
    ld.shared.u16 %r5, [%r4];
    ret;
}

.visible .entry bad_tmem_and_loop(.param .u32 n) {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 64;
    add.u32 %r1, %r0, 60;
    tcgen05.st.sync.aligned.16x128b.x2.b32 [%r1], {%r2, %r3, %r4, %r5};
    shl.b32 %r6, %r0, 6;
    mov.u32 %r7, 0;
$L_LOOP:
    st.shared.u32 [%r6], %r0;
    add.s32 %r7, %r7, 1;
    setp.lt.u32 %p2, %r7, 8;
    @%p2 bra $L_LOOP;
    ret;
}
""")
    r = subprocess.run([lean_cli, "audit-ptx", str(ptx_file), "--arch", "sm_100a", "--json"], capture_output=True, text=True)
    assert r.returncode == 1
    data = json.loads(r.stdout)
    assert data["verifier"] == "tilecert-lean" and data["isa"] == "ptx"
    by_name = {k["name"]: k for k in data["kernels"]}
    k_ok = by_name["clean_u32_wrap_and_elect"]
    assert k_ok["ok"] is True
    assert k_ok["smem_sites_sliced"] == 2
    assert k_ok["smem_sites_verified_bcf"] == 2
    assert k_ok["smem_sites_bank_conflicts"] == 0
    assert k_ok["masked_sites"] == 1
    k_bad = by_name["bad_tmem_and_loop"]
    assert k_bad["ok"] is False
    assert any("TMEM per-instruction OOB" in e for e in k_bad["errors"])
    assert k_bad["smem_sites_hot_loop_conflicts"] == 1
    assert k_bad["smem_site_reports"][0]["in_loop"] is True

    # Proof-carrying audit: emit standalone Lean 4 certificate and kernel-check with `lake env lean`!
    cert_path = tmp_path / "PtxAuditCert.lean"
    r_cert = subprocess.run(
        [lean_cli, "audit-ptx", str(ptx_file), "--arch", "sm_100a", "--emit-cert", str(cert_path)],
        capture_output=True, text=True,
    )
    assert r_cert.returncode == 1 and cert_path.exists()
    cert_txt = cert_path.read_text()
    assert "MaskedBankConflictFree" in cert_txt and "sorry" not in cert_txt.replace("Zero `sorry`", "")
    r_lean = subprocess.run(["lake", "env", "lean", str(cert_path)], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r_lean.returncode == 0, f"Emitted PTX cert failed Lean kernel check:\n{r_lean.stdout}\n{r_lean.stderr}"


def test_ptx_ldmatrix_x1_x2_inactive_lanes_and_b256_arch_guards(tmp_path):
    """Verify `ldmatrix.x1`/`.x2` only check active pointer phases (lanes 0..7 / 0..15),
    `ld.shared.v8.b32` is rejected on ALL NVIDIA targets (PTX 8.8 256-bit load/store is .global-only,
    verified via ptxas CUDA 12.9.1 on A100/A10G/L40S/B200/B300/RTX 5090), and `ld.global.v8.u32`
    is accepted on Blackwell (sm_100a / sm_103a / sm_120) while rejected on sm_80..sm_90a."""
    import json

    lean_cli = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
    ptx_ldm = tmp_path / "ldmatrix_x1_x2.ptx"
    ptx_ldm.write_text(""".version 8.8
.target sm_100a
.address_size 64
.visible .entry ldm_x1_clean(.param .u32 n) {
    .shared .align 128 .b8 smem[4096];
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p1, %r0, 8;
    shl.b32 %r1, %r0, 4;
    shl.b32 %r2, %r0, 7;
    selp.u32 %r3, %r1, %r2, %p1;
    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r4}, [%r3];
    ret;
}

.visible .entry b256_shared_invalid(.param .u32 n) {
    .shared .align 128 .b8 smem[4096];
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 5;
    ld.shared.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%r1];
    ret;
}

.visible .entry b256_global_blackwell(.param .u64 ptr) {
    .reg .u64 %rd0;
    .reg .b32 %r<10>;
    ld.param.u64 %rd0, [ptr];
    ld.global.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];
    ret;
}
""")
    # On sm_90a: ldm_x1_clean passes; BOTH b256_shared_invalid AND b256_global_blackwell fail!
    r90 = subprocess.run([lean_cli, "audit-ptx", str(ptx_ldm), "--arch", "sm_90a", "--json"], capture_output=True, text=True)
    assert r90.returncode == 1
    k90 = {k["name"]: k for k in json.loads(r90.stdout)["kernels"]}
    assert k90["ldm_x1_clean"]["ok"] is True
    assert k90["ldm_x1_clean"]["smem_sites_verified_bcf"] == 1
    assert k90["b256_shared_invalid"]["ok"] is False and any("b256" in e for e in k90["b256_shared_invalid"]["errors"])
    assert k90["b256_global_blackwell"]["ok"] is False and any("256-bit" in e for e in k90["b256_global_blackwell"]["errors"])

    # On sm_100a, sm_103a (B300), sm_120 (RTX 5090), and sm_121a (GB10):
    # b256_shared_invalid MUST fail (global state space expected!), while b256_global_blackwell MUST pass!
    for bw_arch in ("sm_100a", "sm_103a", "sm_120", "sm_121a"):
        rbw = subprocess.run([lean_cli, "audit-ptx", str(ptx_ldm), "--arch", bw_arch, "--json"], capture_output=True, text=True)
        kbw = {k["name"]: k for k in json.loads(rbw.stdout)["kernels"]}
        assert kbw["ldm_x1_clean"]["ok"] is True
        assert kbw["b256_shared_invalid"]["ok"] is False and any("global" in e for e in kbw["b256_shared_invalid"]["errors"])
        assert kbw["b256_global_blackwell"]["ok"] is True

    # Python `audit_ptx_module` agrees 100% on sm_90a, sm_100a, sm_103a, sm_120, sm_121a!
    py_90 = {k.name: k for k in audit_ptx_module(ptx_ldm.read_text(), arch="sm_90a")}
    assert py_90["ldm_x1_clean"].ok is True and py_90["ldm_x1_clean"].smem_sites_verified_bcf == 1
    assert py_90["b256_shared_invalid"].ok is False and py_90["b256_global_blackwell"].ok is False
    for bw_arch in ("sm_100a", "sm_103a", "sm_120", "sm_121a"):
        py_bw = {k.name: k for k in audit_ptx_module(ptx_ldm.read_text(), arch=bw_arch)}
        assert py_bw["b256_shared_invalid"].ok is False
        assert py_bw["b256_global_blackwell"].ok is True


def test_h100_and_b200_silicon_concordance_exact():
    """Replay ALL 126 captured NVIDIA `ncu` kernels across 6 architectures
    (A100 sm_80: 20, A10G sm_86: 20, L40S sm_89: 20, H100 sm_90a: 22, B200 sm_100a: 22, B300 sm_103a: 22)
    against compiled Lean 4 `tilecert-oracle`, plus verify B200/B300/RTX PRO 6000 TMA Load/Store captures."""
    import importlib.util
    import json

    harness_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "nvidia_ncu_concordance.py")
    spec = importlib.util.spec_from_file_location("nvidia_ncu_concordance", harness_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    preds = mod.query_lean_predictions(include_b256=False)

    # H100 & B200 (22 kernels each = 44 exact)
    for json_name in ("h100_ncu_concordance.json", "b200_ncu_concordance.json"):
        cap_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", json_name)
        assert os.path.isfile(cap_path), f"Missing silicon capture {cap_path}"
        raw = json.loads(open(cap_path).read())
        rows = raw["rows"]
        assert len(rows) == 22
        for row in rows:
            nm = row["kernel"]
            pr = preds[nm]
            if pr["cat"] == "gmem":
                assert pr["pred_sectors"] == int(round(row["ncu_sectors"])), (
                    f"{json_name} {nm}: Lean pred_sectors={pr['pred_sectors']} != ncu {row['ncu_sectors']}"
                )
            else:
                assert pr["pred_excess_wf"] == int(round(row["ncu_conf"])), (
                    f"{json_name} {nm}: Lean pred_excess_wf={pr['pred_excess_wf']} != ncu {row['ncu_conf']}"
                )

    # A100 (sm_80: 20), A10G (sm_86: 20), L40S (sm_89: 20), B300 (sm_103a: 22) = 82 exact
    for json_name, exp_n in (
        ("a100_calibration.json", 20),
        ("a10g_calibration.json", 20),
        ("l40s_calibration.json", 20),
        ("b300_calibration.json", 22),
    ):
        cap_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", json_name)
        assert os.path.isfile(cap_path), f"Missing silicon capture {cap_path}"
        raw = json.loads(open(cap_path).read())
        rows = raw["ncu_rows"]
        assert len(rows) == exp_n and raw["ncu_exact"] == exp_n
        for row in rows:
            nm = row["kernel"]
            pr = preds[nm]
            if pr["cat"] == "gmem":
                assert pr["pred_sectors"] == int(round(row["ncu_sectors"]))
            else:
                assert pr["pred_excess_wf"] == int(round(row["ncu_conf"]))
                assert pr["pred_total_wf"] == int(round(row["ncu_wf"]))

    # B200 (sm_100a), B300 (sm_103a), RTX PRO 6000 (sm_120), & GB10 (sm_121a) TMA all-7-modes Load+Store matrix
    for json_name in ("b200_calibration.json", "b300_calibration.json", "rtxpro6000_calibration.json", "gb10_calibration.json"):
        cap_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", json_name)
        raw = json.loads(open(cap_path).read())
        by_key = {(m["sid"], m["dir"]): m for m in raw["tma_modes"]}
        assert by_key[(4, "load")]["mismatches_S252"] == 0
        assert by_key[(4, "store")]["mismatches_S252"] == 0
        assert by_key[(5, "load")]["mismatches_flip8b"] == 0
        assert by_key[(5, "store")]["sync_rc"] == 715
        assert by_key[(6, "store")]["mismatches_S161"] == 0
        assert by_key[(6, "load")]["sync_rc"] == 715




