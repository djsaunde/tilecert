#!/usr/bin/env python3
"""
TileCert v2 — Automated Template-Matrix PTX Sweep Across Real Upstream Headers

Compiles real unmodified CUDA C++ headers from:
  1. `third_party/ThunderKittens/include` (tile s2r, tile g2s, tile g2r, vec g2s, vec s2r, vec g2r)
  2. `third_party/flashinfer/include`     (permuted_smem k128B/k64B × stride × row/col stepping)
  3. `third_party/cutlass/include`        (SM80/SM90/SM100 Swizzle & GMMA/UMMA atoms)
directly to `-O2` NVPTX on CPU (validated by `ptxas`), executes full CTA/warp simulations via
`PtxCtaExecutor`, and reports every OOB access, write-write collision, producer-consumer
mismatch, and shared-memory bank conflict found across the template matrix.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(__file__))

from tilecert_driver import (
    REPO_ROOT,
    RoundTripVerdict,
    compile_real_cuda_to_ptx,
    make_unique_payload,
    run_roundtrip_check,
)
from tilecert_ptx import PtxCtaExecutor


@dataclass
class SweepEntry:
    repo: str
    suite: str
    case: str
    status: str  # "PASS" | "BUG_CORRUPT" | "BUG_OOB" | "BUG_COLLISION" | "BANK_CONFLICT" | "COMPILE_SKIP"
    smem_oobs: int = 0
    gmem_oobs: int = 0
    collisions: int = 0
    mismatches: int = 0
    total_elems: int = 0
    max_bank_way: int = 1
    excess_wf: int = 0
    detail: str = ""


def sweep_thunderkittens_tile_s2r() -> List[SweepEntry]:
    """Sweep ThunderKittens `tile/shared_to_register.cuh` across dtype × layout × swizzle × swizzle_bytes."""
    cases = [
        # (name, dtype, raw_t, eb, rows, cols, rt_layout, swizzle, sw_bytes)
        ("fl_16x16_row_sw_def",   "float", "float",    4, 16, 16, "ducks::rt_layout::row", "true",  0),
        ("fl_16x16_row_nosw",     "float", "float",    4, 16, 16, "ducks::rt_layout::row", "false", 0),
        ("fl_16x16_row_sw32",     "float", "float",    4, 16, 16, "ducks::rt_layout::row", "true",  32),
        ("fl_16x32_row_sw_def",   "float", "float",    4, 16, 32, "ducks::rt_layout::row", "true",  0),
        ("fl_16x32_row_sw64",     "float", "float",    4, 16, 32, "ducks::rt_layout::row", "true",  64),
        ("fl_16x32_row_nosw",     "float", "float",    4, 16, 32, "ducks::rt_layout::row", "false", 0),
        ("fl_16x16_col_sw_def",   "float", "float",    4, 16, 16, "ducks::rt_layout::col", "true",  0),
        ("fl_16x16_col_nosw",     "float", "float",    4, 16, 16, "ducks::rt_layout::col", "false", 0),
        ("fl_16x16_col_sw32",     "float", "float",    4, 16, 16, "ducks::rt_layout::col", "true",  32),
        ("fl_16x32_col_sw_def",   "float", "float",    4, 16, 32, "ducks::rt_layout::col", "true",  0),
        ("bf_16x16_row_sw_def",   "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "true",  0),
        ("bf_16x16_row_nosw",     "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "false", 0),
        ("bf_16x32_row_sw_def",   "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row", "true",  0),
        ("bf_16x32_row_sw32",     "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row", "true",  32),
        ("bf_16x32_row_nosw",     "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row", "false", 0),
        ("bf_16x16_col_sw_def",   "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "true",  0),
        ("bf_16x16_col_nosw",     "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "false", 0),
        ("bf_16x32_col_sw_def",   "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::col", "true",  0),
        ("hf_16x16_row_sw_def",   "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "true",  0),
        ("hf_16x16_row_nosw",     "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "false", 0),
        ("hf_16x16_col_sw_def",   "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "true",  0),
        ("hf_16x16_col_nosw",     "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "false", 0),
    ]

    # Batch all cases into one translation unit for fast compilation (~2s total!)
    blocks = ["#include <kittens.cuh>", "using namespace kittens;"]
    for name, dt, rt_raw, eb, R, C, lay, sw, swb in cases:
        st_ty = f"st<{dt}, {R}, {C}, {sw}, {swb}>"
        st_ref = f"st<{dt}, {R}, {C}, true, 0>"
        blocks.append(f"""
extern "C" __global__ void tk_s2r_{name}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    __shared__ {st_ty} s_in;
    __shared__ {st_ref} s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < {R*C}; i += blockDim.x) {{
        *({rt_raw}*)s_in.idx(s_in.data, {{i / {C}, i % {C}}}) = g_in[i];
    }}
    __syncthreads();
    rt<{dt}, {R}, {C}, {lay}> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < {R*C}; i += blockDim.x) {{
        g_out[i] = *({rt_raw}*)s_out.idx(s_out.data, {{i / {C}, i % {C}}});
    }}
}}
""")
    _, kernels = compile_real_cuda_to_ptx(
        "\n".join(blocks), ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )

    results: List[SweepEntry] = []
    for name, dt, rt_raw, eb, R, C, lay, sw, swb in cases:
        k = kernels[f"tk_s2r_{name}"]
        v, rep = run_roundtrip_check(k, R * C, eb, block_dim=(32, 1, 1))
        # Separate bank-conflict check specifically on the warp::load/store epoch (exclude naive init loop)
        # Epoch 1 is warp::load, Epoch 2 is warp::store
        s2r_bc = [bc for bc in rep.bank_conflicts if bc.epoch in (1, 2)]
        mw = max((bc.max_way for bc in s2r_bc), default=1)
        ex = sum(bc.excess_wavefronts for bc in s2r_bc)
        if v.smem_oobs > 0 or v.gmem_oobs > 0:
            st = "BUG_OOB"
        elif v.mismatches > 0:
            st = "BUG_CORRUPT"
        elif v.collisions > 0:
            st = "BUG_COLLISION"
        elif mw > 1:
            st = "BANK_CONFLICT"
        else:
            st = "PASS"
        results.append(SweepEntry(
            repo="ThunderKittens", suite="tile/shared_to_register", case=name, status=st,
            smem_oobs=v.smem_oobs, gmem_oobs=v.gmem_oobs, collisions=v.collisions,
            mismatches=v.mismatches, total_elems=v.total_elems, max_bank_way=mw, excess_wf=ex,
            detail=f"first_mism={v.first_mismatch}" if v.first_mismatch else (f"bc_epochs={[ (b.epoch, b.opcode, b.max_way) for b in s2r_bc[:2] ]}" if s2r_bc else "clean"),
        ))
    return results


def sweep_thunderkittens_vec_and_g2s() -> List[SweepEntry]:
    """
    Sweep UNAUDITED ThunderKittens `vec/` (`sv`, `rv`, `vec/global_to_shared`, `vec/shared_to_register`,
    `vec/global_to_register`) AND `tile/global_to_shared` / `tile/global_to_register` across warp & warpgroup!
    """
    blocks = ["#include <kittens.cuh>", "using namespace kittens;"]
    meta: List[Tuple[str, str, int, int, int, Optional[int]]] = []  # (kname, suite, num_elems, eb, nthreads, smem_lim)

    # 1. `vec/shared_to_register.cuh`: sv <-> rv across dtype × length × rv_layout
    vec_s2r_cases = [
        ("fl_16_ortho",  "float", "float",    4, 16,  "ducks::rv_layout::ortho"),
        ("fl_16_align",  "float", "float",    4, 16,  "ducks::rv_layout::align"),
        ("fl_16_naive",  "float", "float",    4, 16,  "ducks::rv_layout::naive"),
        ("fl_32_ortho",  "float", "float",    4, 32,  "ducks::rv_layout::ortho"),
        ("fl_32_align",  "float", "float",    4, 32,  "ducks::rv_layout::align"),
        ("fl_32_naive",  "float", "float",    4, 32,  "ducks::rv_layout::naive"),
        ("fl_64_ortho",  "float", "float",    4, 64,  "ducks::rv_layout::ortho"),
        ("fl_64_align",  "float", "float",    4, 64,  "ducks::rv_layout::align"),
        ("fl_64_naive",  "float", "float",    4, 64,  "ducks::rv_layout::naive"),
        ("bf_16_ortho",  "bf16",  "uint16_t", 2, 16,  "ducks::rv_layout::ortho"),
        ("bf_16_align",  "bf16",  "uint16_t", 2, 16,  "ducks::rv_layout::align"),
        ("bf_16_naive",  "bf16",  "uint16_t", 2, 16,  "ducks::rv_layout::naive"),
        ("bf_32_ortho",  "bf16",  "uint16_t", 2, 32,  "ducks::rv_layout::ortho"),
        ("bf_32_align",  "bf16",  "uint16_t", 2, 32,  "ducks::rv_layout::align"),
        ("bf_32_naive",  "bf16",  "uint16_t", 2, 32,  "ducks::rv_layout::naive"),
        ("bf_64_ortho",  "bf16",  "uint16_t", 2, 64,  "ducks::rv_layout::ortho"),
        ("bf_64_align",  "bf16",  "uint16_t", 2, 64,  "ducks::rv_layout::align"),
        ("bf_64_naive",  "bf16",  "uint16_t", 2, 64,  "ducks::rv_layout::naive"),
        ("hf_16_ortho",  "half",  "uint16_t", 2, 16,  "ducks::rv_layout::ortho"),
        ("hf_16_align",  "half",  "uint16_t", 2, 16,  "ducks::rv_layout::align"),
        ("hf_32_naive",  "half",  "uint16_t", 2, 32,  "ducks::rv_layout::naive"),
    ]
    for cname, dt, rt_raw, eb, L, rlay in vec_s2r_cases:
        kname = f"tk_vs2r_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    __shared__ sv<{dt}, {L}> s_in;
    __shared__ sv<{dt}, {L}> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < {L}; i += blockDim.x) {{
        *({rt_raw}*)&s_in[i] = g_in[i];
    }}
    __syncthreads();
    rv<{dt}, {L}, {rlay}> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < {L}; i += blockDim.x) {{
        g_out[i] = *({rt_raw}*)&s_out[i];
    }}
}}
""")
        meta.append((kname, "vec/shared_to_register", L, eb, 32, None))

    # 2. `vec/global_to_shared.cuh`: warp (32) and warpgroup (128) load/store on sv<T, L>
    vec_g2s_cases = [
        ("warp_fl_16",  "warp",      32,  "float", "float",    4, 16),
        ("warp_fl_32",  "warp",      32,  "float", "float",    4, 32),
        ("warp_fl_64",  "warp",      32,  "float", "float",    4, 64),
        ("wg_fl_16",    "warpgroup", 128, "float", "float",    4, 16),
        ("wg_fl_32",    "warpgroup", 128, "float", "float",    4, 32),
        ("wg_fl_64",    "warpgroup", 128, "float", "float",    4, 64),
        ("warp_bf_16",  "warp",      32,  "bf16",  "uint16_t", 2, 16),
        ("warp_bf_64",  "warp",      32,  "bf16",  "uint16_t", 2, 64),
        ("wg_bf_16",    "warpgroup", 128, "bf16",  "uint16_t", 2, 16),
        ("wg_bf_32",    "warpgroup", 128, "bf16",  "uint16_t", 2, 32),
        ("wg_bf_64",    "warpgroup", 128, "bf16",  "uint16_t", 2, 64),
    ]
    for cname, grp, nt, dt, rt_raw, eb, L in vec_g2s_cases:
        kname = f"tk_vg2s_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    __shared__ sv<{dt}, {L}> s;
    struct GlH {{ {dt}* raw_ptr; char pad[64]; }} h_in{{const_cast<{dt}*>(reinterpret_cast<const {dt}*>(g_in)), {{}}}}, h_out{{reinterpret_cast<{dt}*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<{dt}, 1, 1, 1, {L}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<{dt}, 1, 1, 1, {L}>*>(&h_out);
    {grp}::load(s, gl_in, {{0, 0, 0, 0}});
    __syncthreads();
    {grp}::store(gl_out, s, {{0, 0, 0, 0}});
}}
""")
        meta.append((kname, "vec/global_to_shared", L, eb, nt, L * eb))

    # 3. `vec/global_to_register.cuh`: warp load/store gmem <-> rv
    vec_g2r_cases = [
        ("fl_16_ortho", "float", "float",    4, 16, "ducks::rv_layout::ortho"),
        ("fl_16_align", "float", "float",    4, 16, "ducks::rv_layout::align"),
        ("fl_16_naive", "float", "float",    4, 16, "ducks::rv_layout::naive"),
        ("fl_32_ortho", "float", "float",    4, 32, "ducks::rv_layout::ortho"),
        ("fl_32_align", "float", "float",    4, 32, "ducks::rv_layout::align"),
        ("fl_32_naive", "float", "float",    4, 32, "ducks::rv_layout::naive"),
        ("bf_16_ortho", "bf16",  "uint16_t", 2, 16, "ducks::rv_layout::ortho"),
        ("bf_16_align", "bf16",  "uint16_t", 2, 16, "ducks::rv_layout::align"),
        ("bf_16_naive", "bf16",  "uint16_t", 2, 16, "ducks::rv_layout::naive"),
        ("bf_32_ortho", "bf16",  "uint16_t", 2, 32, "ducks::rv_layout::ortho"),
        ("bf_32_align", "bf16",  "uint16_t", 2, 32, "ducks::rv_layout::align"),
        ("bf_32_naive", "bf16",  "uint16_t", 2, 32, "ducks::rv_layout::naive"),
    ]
    for cname, dt, rt_raw, eb, L, rlay in vec_g2r_cases:
        kname = f"tk_vg2r_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    struct GlH {{ {dt}* raw_ptr; char pad[64]; }} h_in{{const_cast<{dt}*>(reinterpret_cast<const {dt}*>(g_in)), {{}}}}, h_out{{reinterpret_cast<{dt}*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<{dt}, 1, 1, 1, {L}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<{dt}, 1, 1, 1, {L}>*>(&h_out);
    rv<{dt}, {L}, {rlay}> r;
    warp::load(r, gl_in, {{0, 0, 0, 0}});
    warp::store(gl_out, r, {{0, 0, 0, 0}});
}}
""")
        meta.append((kname, "vec/global_to_register", L, eb, 32, 64))

    # 4. `tile/global_to_register.cuh`: warp load/store gmem <-> rt (COMPLETELY UNAUDITED!)
    tile_g2r_cases = [
        ("fl_16x16_row", "float", "float",    4, 16, 16, "ducks::rt_layout::row"),
        ("fl_16x16_col", "float", "float",    4, 16, 16, "ducks::rt_layout::col"),
        ("fl_16x32_row", "float", "float",    4, 16, 32, "ducks::rt_layout::row"),
        ("bf_16x16_row", "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row"),
        ("bf_16x16_col", "bf16",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col"),
        ("bf_16x32_row", "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row"),
        ("hf_16x16_row", "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::row"),
        ("hf_16x16_col", "half",  "uint16_t", 2, 16, 16, "ducks::rt_layout::col"),
    ]
    for cname, dt, rt_raw, eb, R, C, lay in tile_g2r_cases:
        kname = f"tk_tg2r_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    struct GlH {{ {dt}* raw_ptr; char pad[64]; }} h_in{{const_cast<{dt}*>(reinterpret_cast<const {dt}*>(g_in)), {{}}}}, h_out{{reinterpret_cast<{dt}*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_out);
    rt<{dt}, {R}, {C}, {lay}> r;
    warp::load(r, gl_in, {{0, 0, 0, 0}});
    warp::store(gl_out, r, {{0, 0, 0, 0}});
}}
""")
        meta.append((kname, "tile/global_to_register", R * C, eb, 32, 64))

    # 5. `tile/global_to_shared.cuh`: warp & warpgroup load+store across shapes
    tile_g2s_cases = [
        ("warp_fl_16x16", "warp",      32,  "float", "float",    4, 16, 16),
        ("wg_fl_16x16",   "warpgroup", 128, "float", "float",    4, 16, 16),
        ("wg_bf_16x32",   "warpgroup", 128, "bf16",  "uint16_t", 2, 16, 32),
        ("wg_bf_32x32",   "warpgroup", 128, "bf16",  "uint16_t", 2, 32, 32),
        ("wg_fl_32x16",   "warpgroup", 128, "float", "float",    4, 32, 16),
    ]
    for cname, grp, nt, dt, rt_raw, eb, R, C in tile_g2s_cases:
        kname = f"tk_tg2s_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
    __shared__ st<{dt}, {R}, {C}> s;
    struct GlH {{ {dt}* raw_ptr; char pad[64]; }} h_in{{const_cast<{dt}*>(reinterpret_cast<const {dt}*>(g_in)), {{}}}}, h_out{{reinterpret_cast<{dt}*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_out);
    {grp}::load(s, gl_in, {{0, 0, 0, 0}});
    __syncthreads();
    {grp}::store(gl_out, s, {{0, 0, 0, 0}});
}}
""")
        meta.append((kname, "tile/global_to_shared", R * C, eb, nt, R * C * eb))

    _, kernels = compile_real_cuda_to_ptx(
        "\n".join(blocks), ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )

    results: List[SweepEntry] = []
    for kname, suite, n_elems, eb, nt, smem_lim in meta:
        k = kernels[kname]
        # Note: in rv::ortho / rv::align, multiple lanes read/write the SAME shared/global vector elements
        # intentionally (broadcast), so track_collisions is only strict for tiles, not broadcast vec stores.
        track_col = not suite.startswith("vec/")
        v, rep = run_roundtrip_check(
            k, n_elems, eb, block_dim=(nt, 1, 1), smem_bytes=smem_lim, track_collisions=track_col
        )
        if v.smem_oobs > 0 or v.gmem_oobs > 0:
            st = "BUG_OOB"
        elif v.mismatches > 0:
            st = "BUG_CORRUPT"
        elif v.collisions > 0:
            st = "BUG_COLLISION"
        else:
            st = "PASS"
        results.append(SweepEntry(
            repo="ThunderKittens", suite=suite, case=kname, status=st,
            smem_oobs=v.smem_oobs, gmem_oobs=v.gmem_oobs, collisions=v.collisions,
            mismatches=v.mismatches, total_elems=v.total_elems,
            max_bank_way=v.max_bank_way, excess_wf=v.excess_wavefronts,
            detail=f"first_mism={v.first_mismatch}" if v.first_mismatch else ("clean" if st == "PASS" else f"smem_oobs={v.smem_oobs} gmem_oobs={v.gmem_oobs}"),
        ))
    return results


def sweep_flashinfer_permuted_smem() -> List[SweepEntry]:
    """Sweep FlashInfer `permuted_smem.cuh` across SwizzleMode × stride × advance_offset_by_row/col."""
    blocks = ["#include <flashinfer/permuted_smem.cuh>", "using namespace flashinfer;"]
    meta: List[Tuple[str, str, int, int]] = []

    # 1. k128B across strides 4, 8, 12, 16, 20, 24 (16 rows each)
    for stride in (4, 8, 12, 16, 20, 24):
        kname = f"fi_k128b_s{stride}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const uint4* g_in, uint4* g_out) {{
    __shared__ b128_t smem[16 * {stride}];
    smem_t<SwizzleMode::k128B> s(smem);
    unsigned tid = threadIdx.x;
    for (unsigned r = 0; r < 16; ++r) {{
        if (tid < {stride}) {{
            uint32_t off = s.get_permuted_offset<{stride}>(r, tid);
            smem[off] = *(const b128_t*)&g_in[r * {stride} + tid];
        }}
    }}
    __syncthreads();
    for (unsigned r = 0; r < 16; ++r) {{
        if (tid < {stride}) {{
            uint32_t off = s.get_permuted_offset<{stride}>(r, tid);
            *(b128_t*)&g_out[r * {stride} + tid] = smem[off];
        }}
    }}
}}
""")
        meta.append((kname, "permuted_smem/k128B", 16 * stride, 16))

    # 2. k128B step soundness (`advance_offset_by_row<4>` vs `get_permuted_offset`)
    for stride in (8, 12, 16, 24):
        kname = f"fi_step_r4_s{stride}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const uint4* g_in, uint4* g_out) {{
    __shared__ b128_t smem[16 * {stride}];
    smem_t<SwizzleMode::k128B> s(smem);
    unsigned tid = threadIdx.x;
    // Producer writes via exact get_permuted_offset
    for (unsigned r = 0; r < 16; ++r) {{
        if (tid < {stride}) {{
            uint32_t off = s.get_permuted_offset<{stride}>(r, tid);
            smem[off] = *(const b128_t*)&g_in[r * {stride} + tid];
        }}
    }}
    __syncthreads();
    // Consumer reads by starting at rows 0..3 and stepping via advance_offset_by_row<4>!
    if (tid < {stride}) {{
        for (unsigned r0 = 0; r0 < 4; ++r0) {{
            uint32_t off = s.get_permuted_offset<{stride}>(r0, tid);
            for (unsigned k = 0; k < 4; ++k) {{
                unsigned r = r0 + k * 4;
                *(b128_t*)&g_out[r * {stride} + tid] = smem[off];
                off = s.advance_offset_by_row<4, {stride}>(off);
            }}
        }}
    }}
}}
""")
        meta.append((kname, "permuted_smem/step_row4", 16 * stride, 16))

    # 3. k64B stride=4 + advance_offset_by_row<4> & <8>
    blocks.append("""
extern "C" __global__ void fi_k64b_s4_step(const uint4* g_in, uint4* g_out) {
    __shared__ b128_t smem[16 * 4];
    smem_t<SwizzleMode::k64B> s(smem);
    unsigned tid = threadIdx.x;
    for (unsigned r = 0; r < 16; ++r) {
        if (tid < 4) {
            uint32_t off = s.get_permuted_offset<4>(r, tid);
            smem[off] = *(const b128_t*)&g_in[r * 4 + tid];
        }
    }
    __syncthreads();
    if (tid < 4) {
        for (unsigned r0 = 0; r0 < 4; ++r0) {
            uint32_t off = s.get_permuted_offset<4>(r0, tid);
            for (unsigned k = 0; k < 4; ++k) {
                unsigned r = r0 + k * 4;
                *(b128_t*)&g_out[r * 4 + tid] = smem[off];
                off = s.advance_offset_by_row<4, 4>(off);
            }
        }
    }
}
""")
    meta.append(("fi_k64b_s4_step", "permuted_smem/k64B", 16 * 4, 16))

    _, kernels = compile_real_cuda_to_ptx(
        "\n".join(blocks), ["third_party/flashinfer/include"], std="c++17"
    )
    results: List[SweepEntry] = []
    for kname, suite, n_elems, eb in meta:
        k = kernels[kname]
        v, _ = run_roundtrip_check(k, n_elems, eb, block_dim=(32, 1, 1), smem_bytes=n_elems * eb)
        if v.smem_oobs > 0 or v.gmem_oobs > 0:
            st = "BUG_OOB"
        elif v.mismatches > 0:
            st = "BUG_CORRUPT"
        elif v.collisions > 0:
            st = "BUG_COLLISION"
        else:
            st = "PASS"
        results.append(SweepEntry(
            repo="FlashInfer", suite=suite, case=kname, status=st,
            smem_oobs=v.smem_oobs, gmem_oobs=v.gmem_oobs, collisions=v.collisions,
            mismatches=v.mismatches, total_elems=v.total_elems,
            max_bank_way=v.max_bank_way, excess_wf=v.excess_wavefronts,
            detail="clean" if st == "PASS" else f"oobs={v.smem_oobs} col={v.collisions} mism={v.mismatches}",
        ))
    return results


def sweep_cutlass_atoms() -> List[SweepEntry]:
    """Sweep real CUTLASS SM80/SM90/SM100 Swizzle atoms compiled directly from `cute/swizzle.hpp`."""
    cases = [
        # (name, B, M, S, row_stride_bytes, lin_expr)
        ("SM90_SW128_Sw343",       3, 4, 3, 128, "lane * 128u"),
        ("SM90_SW64_Sw243",        2, 4, 3, 64,  "(lane & 3u) * 128u + ((lane >> 2) & 1u) * 64u + ((lane >> 3) * 512u)"),
        ("SM90_SW32_Sw143",        1, 4, 3, 32,  "((lane & 1u) * 128u) + (((lane >> 1) & 3u) * 32u) + ((lane >> 3) * 256u)"),
        ("SM100_SW128_32B_Sw252",  2, 5, 2, 128, "((lane & 3u) * 128u) + ((lane & 4u) * 4u) + ((lane & 24u) * 64u)"),
        ("SM100_SW128_64B_Sw161",  1, 6, 1, 128, "((lane & 1u) * 128u) + (((lane >> 1) & 3u) * 16u) + ((lane >> 3) * 256u)"),
        ("CUTLASS_FP8_Bug_Sw344",  3, 4, 4, 128, "lane * 128u"),
        ("FA3_FP32_Bug_Sw222",     2, 2, 2, 128, "lane * 128u"),
        ("FA3_FP8_Bug_Sw444",      4, 4, 4, 128, "lane * 128u"),
    ]
    blocks = [
        "#include <cute/swizzle.hpp>",
        "using namespace cute;",
        "typedef unsigned u4 __attribute__((vector_size(16)));",
    ]
    for name, B, M, S, _, lin in cases:
        blocks.append(f"""
extern "C" __global__ void cutlass_atom_{name}(const u4* g_in, u4* g_out) {{
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    unsigned off = Swizzle<{B}, {M}, {S}>{{}}({lin});
    smem[(off >> 4) & 255u] = g_in[lane];
    __syncthreads();
    g_out[lane] = smem[(off >> 4) & 255u];
}}
""")
    _, kernels = compile_real_cuda_to_ptx("\n".join(blocks), ["third_party/cutlass/include"], std="c++17")
    results: List[SweepEntry] = []
    for name, B, M, S, _, _ in cases:
        k = kernels[f"cutlass_atom_{name}"]
        v, rep = run_roundtrip_check(k, 32, 16, block_dim=(32, 1, 1), smem_bytes=32 * 128)
        st = "PASS" if (v.passed and v.max_bank_way == 1) else ("BANK_CONFLICT" if v.passed else "BUG_CORRUPT")
        results.append(SweepEntry(
            repo="CUTLASS", suite="cute/swizzle_atoms", case=name, status=st,
            smem_oobs=v.smem_oobs, gmem_oobs=v.gmem_oobs, collisions=v.collisions,
            mismatches=v.mismatches, total_elems=v.total_elems,
            max_bank_way=v.max_bank_way, excess_wf=v.excess_wavefronts,
            detail=f"Sw<{B},{M},{S}> max_way={v.max_bank_way} excess={v.excess_wavefronts}",
        ))
    return results


def sweep_vllm_marlin_repack() -> List[SweepEntry]:
    """
    Sweep REAL `third_party/vllm/csrc/quantization/marlin/{awq,gptq}_marlin_repack.cu`
    compiled directly to `-O2` NVPTX (256-thread CTA, 8-stage `cp.async` pipeline,
    `extern __shared__ int4 sh[]`) for both 4-bit and 8-bit repacking!
    """
    results: List[SweepEntry] = []
    marlin_dir = os.path.join(REPO_ROOT, "third_party", "vllm", "csrc", "quantization", "marlin")

    for fname, kbase in [
        ("awq_marlin_repack.cu", "awq_marlin_repack_kernel"),
        ("gptq_marlin_repack.cu", "gptq_marlin_repack_kernel"),
    ]:
        with open(os.path.join(marlin_dir, fname)) as f:
            lines = f.read().splitlines()
        # Extract pure CUDA kernel namespace (lines 12..188, zero PyTorch host headers)
        start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("namespace marlin"))
        end = next(i for i, ln in enumerate(lines) if ln.strip().startswith("}  // namespace marlin"))
        kernel_body = "\n".join(lines[start : end + 1])

        src = f"""
#include "marlin.cuh"
{kernel_body}

template __global__ void marlin::{kbase}<marlin::repack_threads, 4>(
    uint32_t const*, uint32_t*, int, int);
template __global__ void marlin::{kbase}<marlin::repack_threads, 8>(
    uint32_t const*, uint32_t*, int, int);
"""
        _, kernels = compile_real_cuda_to_ptx(src, [marlin_dir], std="c++17")
        for num_bits in (4, 8):
            pack_factor = 32 // num_bits
            size_k, size_n = 16, 128  # 1 k-tile × 2 n-tiles
            if "awq" in kbase:
                in_words = size_k * (size_n // pack_factor)
                stage_size_i4 = 16 * ((64 // pack_factor) // 4)
            else:
                in_words = (size_k // pack_factor) * size_n
                stage_size_i4 = (16 // pack_factor) * (64 // 4)
            out_words = (size_k * size_n) // pack_factor
            smem_bytes = stage_size_i4 * 16 * 8  # 8 pipeline stages × int4 (16B)

            # Find mangled kernel matching `<256, num_bits>`
            kname = next(n for n in kernels if kbase in n and f"Li{num_bits}E" in n)
            k = kernels[kname]
            g_in = make_unique_payload(in_words, 4)
            g_out = bytearray(out_words * 4)
            rep = PtxCtaExecutor(
                k,
                block_dim=(256, 1, 1),
                grid_dim=(1, 1, 1),
                smem_bytes=smem_bytes,
                params={k.param_names[2]: size_k, k.param_names[3]: size_n},
                gmem_buffers={k.param_names[0]: g_in, k.param_names[1]: g_out},
                max_steps_per_thread=50000,
                track_collisions=True,
            ).run()
            if rep.has_oob:
                st = "BUG_OOB"
            elif rep.has_deadlock:
                st = "BUG_DEADLOCK"
            elif rep.has_races:
                st = "BUG_RACE"
            elif rep.has_collisions:
                st = "BUG_COLLISION"
            elif not rep.bank_conflict_free:
                st = "BANK_CONFLICT"
            else:
                st = "PASS"
            bc_desc = ""
            if rep.bank_conflicts:
                b0 = rep.bank_conflicts[0]
                bc_desc = f"bc={b0.opcode} way={b0.max_way} excess={rep.total_excess_wavefronts}"
            results.append(SweepEntry(
                repo="vLLM", suite="quantization/marlin",
                case=f"{kbase}_{num_bits}b", status=st,
                smem_oobs=len(rep.smem_oobs), gmem_oobs=len(rep.gmem_oobs),
                collisions=len(rep.smem_collisions), mismatches=0, total_elems=out_words,
                max_bank_way=rep.max_bank_way, excess_wf=rep.total_excess_wavefronts,
                detail=bc_desc or f"clean (epochs={rep.epochs} smem_events={rep.all_smem_events} races={len(rep.smem_races)})",
            ))
    return results


def sweep_thunderkittens_subtile_and_async() -> List[SweepEntry]:
    """Sweep ThunderKittens `st_subtile`, `st::load_async`, and `cst` complex tiles."""
    src = r"""
#include <kittens.cuh>
using namespace kittens;

// 1. st_subtile non-swizzled idx bug (underlying_cols vs cols)
extern "C" __global__ void tk_subtile_nosw_idx(const float* g_in, float* g_out) {
    __shared__ st<float, 32, 32, false> parent;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        *parent.idx(parent.data, {i / 32, i % 32}) = g_in[i];
    }
    __syncthreads();
    st_subtile<st<float, 32, 32, false>, 16, 16> sub(parent, {0, 0});
    for (int i = tid; i < 256; i += blockDim.x) {
        int r = i / 16, c = i % 16;
        g_out[r * 32 + c] = *sub.idx(sub.data, {r, c});
    }
    for (int i = tid; i < 1024; i += blockDim.x) {
        int r = i / 32, c = i % 32;
        if (r >= 16 || c >= 16) g_out[i] = g_in[i];
    }
}

// 2. st_subtile operator= clobbering parent.data[0]
extern "C" __global__ void tk_subtile_assign_clobber(const float* g_in, float* g_out) {
    __shared__ st<float, 32, 32, true> parent;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {
        *parent.idx(parent.data, {i / 32, i % 32}) = g_in[i];
    }
    __syncthreads();
    st_subtile<st<float, 32, 32, true>, 16, 16> sub11(parent, {1, 1});
    if (tid == 0) sub11 = 999.0f;
    __syncthreads();
    // Subtile (0,0) should remain untouched (== g_in)!
    for (int i = tid; i < 1024; i += blockDim.x) {
        int r = i / 32, c = i % 32;
        if (r < 16 && c < 16) g_out[i] = *parent.idx(parent.data, {r, c});
        else g_out[i] = g_in[i];
    }
}

// 3. warpgroup::load_async (cp.async) on st_fl<16, 16> OOB check
extern "C" __global__ void tk_wg_load_async_fl_16x16(const float* g_in, float* g_out) {
    __shared__ st_fl<16, 16> s;
    struct GlH { float* raw_ptr; char pad[64]; } h_in{const_cast<float*>(g_in), {}};
    const auto& gl_in = *reinterpret_cast<const gl<float, 1, 1, 16, 16>*>(&h_in);
    warpgroup::load_async(s, gl_in, {0, 0, 0, 0});
    __syncthreads();
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        g_out[i] = *s.idx(s.data, {i / 16, i % 16});
    }
}

// 4. warp::load_async on st_bf<16, 32> (clean cp.async)
extern "C" __global__ void tk_warp_load_async_bf_16x32(const uint16_t* g_in, uint16_t* g_out) {
    __shared__ st_bf<16, 32> s;
    struct GlH { bf16* raw_ptr; char pad[64]; } h_in{const_cast<bf16*>(reinterpret_cast<const bf16*>(g_in)), {}};
    const auto& gl_in = *reinterpret_cast<const gl<bf16, 1, 1, 16, 32>*>(&h_in);
    warp::load_async(s, gl_in, {0, 0, 0, 0});
    __syncthreads();
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 512; i += blockDim.x) {
        g_out[i] = *(uint16_t*)s.idx(s.data, {i / 32, i % 32});
    }
}
"""
    _, kernels = compile_real_cuda_to_ptx(
        src, ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )
    configs = [
        ("tk_subtile_nosw_idx",        "types/st_subtile",     1024, 4, 32,  1024 * 4),
        ("tk_subtile_assign_clobber",  "types/st_subtile",     1024, 4, 32,  1024 * 4),
        ("tk_wg_load_async_fl_16x16",  "tile/load_async",      256,  4, 128, 256 * 4),
        ("tk_warp_load_async_bf_16x32","tile/load_async",      512,  2, 32,  512 * 2),
    ]
    results: List[SweepEntry] = []
    for kname, suite, n, eb, nt, slim in configs:
        v, rep = run_roundtrip_check(kernels[kname], n, eb, block_dim=(nt, 1, 1), smem_bytes=slim)
        if v.smem_oobs > 0 or v.gmem_oobs > 0:
            st = "BUG_OOB"
        elif v.mismatches > 0:
            st = "BUG_CORRUPT"
        elif v.collisions > 0:
            st = "BUG_COLLISION"
        else:
            st = "PASS"
        results.append(SweepEntry(
            repo="ThunderKittens", suite=suite, case=kname, status=st,
            smem_oobs=v.smem_oobs, gmem_oobs=v.gmem_oobs, collisions=v.collisions,
            mismatches=v.mismatches, total_elems=v.total_elems,
            max_bank_way=v.max_bank_way, excess_wf=v.excess_wavefronts,
            detail=f"oobs={v.smem_oobs} mism={v.mismatches}" if st != "PASS" else "clean",
        ))
    return results


def run_all_sweeps() -> None:
    all_res: List[SweepEntry] = []
    for fn_name, fn in [
        ("ThunderKittens tile/shared_to_register", sweep_thunderkittens_tile_s2r),
        ("ThunderKittens vec/* & tile/g2s,g2r", sweep_thunderkittens_vec_and_g2s),
        ("ThunderKittens st_subtile & load_async", sweep_thunderkittens_subtile_and_async),
        ("FlashInfer permuted_smem.cuh", sweep_flashinfer_permuted_smem),
        ("CUTLASS SM80/SM90/SM100 Swizzle Atoms", sweep_cutlass_atoms),
        ("vLLM Marlin AWQ/GPTQ Repack (256-thread cp.async)", sweep_vllm_marlin_repack),
    ]:
        print(f"\n=== Sweeping {fn_name} ===")
        res = fn()
        all_res.extend(res)
        for e in res:
            mark = "PASS" if e.status == "PASS" else f"**{e.status}**"
            print(
                f"  [{mark:15s}] {e.suite}/{e.case:26s} "
                f"oob=({e.smem_oobs},{e.gmem_oobs}) col={e.collisions} "
                f"mism={e.mismatches}/{e.total_elems} way={e.max_bank_way} ({e.detail})"
            )

    total = len(all_res)
    passed = sum(1 for e in all_res if e.status == "PASS")
    bugs = [e for e in all_res if e.status != "PASS"]
    print(f"\n=== SWEEP SUMMARY: {passed}/{total} PASS, {len(bugs)} NON-PASS ===")
    for b in bugs:
        print(f"  - [{b.status}] {b.repo} {b.suite}/{b.case}: {b.detail}")

    out_json = os.path.join(REPO_ROOT, "tests", "ptx_v2_sweep_results.json")
    with open(out_json, "w") as f:
        json.dump([asdict(e) for e in all_res], f, indent=2)
    print(f"Saved full sweep results to {out_json}")


if __name__ == "__main__":
    run_all_sweeps()
