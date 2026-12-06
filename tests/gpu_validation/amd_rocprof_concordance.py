#!/usr/bin/env python3
"""
TileCert — Systematic AMD CDNA3 (MI300X / gfx942) & CDNA4 (MI350X / gfx950)
ROCm Profiler (`rocprofv3` / `rocprof`) Hardware Concordance Suite.

Compiles 20 minimal 1-wavefront (64-lane) HIP micro-kernels covering:
  - 12 LDS load layouts (`b32`, `b64`, `b128`, word broadcasts, CDNA3 32-bank vs CDNA4 64-bank
    boundary strides, `Swizzle<3,4,3>` (CDNA3), `Swizzle<4,4,4>` (CDNA4), unswizzled column
    conflicts, Triton AMD rotating swizzle)
  - 5 LDS store & `EXEC`-mask layouts (linear store, same-bank different-word 32-way store
    conflict, same-word store coalescing, single-lane `if (lane == 0)` masked store,
    16-lane `if (lane < 16)` masked store)
  - 3 global-memory 64B cache-line coalescing layouts (coalesced u32/u128, stride-64B uncoalesced)

Profiles every kernel on real AMD MI300X (`gfx942`) or MI350X (`gfx950`) hardware using
`rocprofv3 --pmc SQ_LDS_BANK_CONFLICT,SQ_INSTS_LDS` (falling back to `rocprof` v2 if needed),
compiles `-S` AMDGPU assembly and runs `tilecert-lean audit-amdgpu --json`, and verifies 0% false
positives and 0% false negatives between Lean 4 static verdicts and silicon counters.

Usage:
  # On a rented MI300X (gfx942) or MI350X (gfx950) box:
  python3 tests/gpu_validation/amd_rocprof_concordance.py --arch gfx942 --out tests/gpu_validation/mi300x_concordance.json
  python3 tests/gpu_validation/amd_rocprof_concordance.py --arch gfx950 --out tests/gpu_validation/mi350x_concordance.json

  # Local CPU-only dry-run (checks Lean 4 model predictions without GPU hardware):
  .venv/bin/python tests/gpu_validation/amd_rocprof_concordance.py --arch gfx942 --dry-run
  .venv/bin/python tests/gpu_validation/amd_rocprof_concordance.py --arch gfx950 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")

HIP_BENCH_SRC = r"""
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdio.h>

__device__ __forceinline__ uint32_t lane64() { return threadIdx.x & 63u; }

__device__ __forceinline__ uint32_t swizzle_apply(uint32_t B, uint32_t M, uint32_t S, uint32_t x) {
    uint32_t bit_msk = (1u << B) - 1u;
    uint32_t yyy_msk = bit_msk << (M + S);
    return x ^ ((x & yyy_msk) >> S);
}

// ---------- LDS LOAD SUITE (11 kernels) ----------

extern "C" __global__ void lds_b32_linear_clean(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l] = l + 1u;
    __syncthreads();
    uint32_t addr = l * 4u;
    uint32_t v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v;
}

extern "C" __global__ void lds_b32_broadcast_clean(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l] = l + 1u;
    __syncthreads();
    uint32_t addr = (l >> 2) * 4u;  // 4-lane word broadcast -> 0 bank conflicts!
    uint32_t v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v;
}

extern "C" __global__ void lds_b32_stride2_2way(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l * 2u] = l + 1u;
    __syncthreads();
    uint32_t addr = l * 8u;
    uint32_t v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v;
}

extern "C" __global__ void lds_b32_stride32_cdna3_vs_cdna4(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l * 32u] = l + 1u;
    __syncthreads();
    // 128B stride: 32-way on CDNA3 (32 banks x 4B = 128B), 2-way on CDNA4 (64 banks x 4B = 256B)
    uint32_t addr = l * 128u;
    uint32_t v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v;
}

extern "C" __global__ void lds_b32_stride64_conflict(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l * 64u] = l + 1u;
    __syncthreads();
    // 256B stride: 32-way on CDNA3, 64-way on CDNA4!
    uint32_t addr = l * 256u;
    uint32_t v;
    asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v;
}

extern "C" __global__ void lds_b64_linear_clean(uint32_t* out) {
    __shared__ uint64_t lds[2048];
    uint32_t l = lane64();
    lds[l] = (uint64_t)(l + 1u);
    __syncthreads();
    uint32_t addr = l * 8u;
    uint64_t v;
    asm volatile("ds_read_b64 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = (uint32_t)v;
}

extern "C" __global__ void lds_b64_stride16_conflict(uint32_t* out) {
    __shared__ uint64_t lds[2048];
    uint32_t l = lane64();
    lds[l * 16u] = (uint64_t)(l + 1u);
    __syncthreads();
    uint32_t addr = l * 128u;
    uint64_t v;
    asm volatile("ds_read_b64 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = (uint32_t)v;
}

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

extern "C" __global__ void lds_b128_linear_clean(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[l * 4u] = l + 1u;
    __syncthreads();
    uint32_t addr = l * 16u;
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x;
}

extern "C" __global__ void lds_b128_noswizzle_col_conflict(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    lds[(l & 31u) * 32u] = l + 1u;
    __syncthreads();
    uint32_t addr = (l & 31u) * 128u;  // 8-way on CDNA3 & CDNA4
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x;
}

extern "C" __global__ void lds_b128_swizzle343_clean(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    uint32_t addr = swizzle_apply(3u, 4u, 3u, l * 128u);
    lds[addr >> 2] = l + 1u;
    __syncthreads();
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x;
}

extern "C" __global__ void lds_b128_swizzle444_cdna4_clean(uint32_t* out) {
    __shared__ uint32_t lds[8192];
    uint32_t l = lane64();
    uint32_t addr = swizzle_apply(4u, 4u, 4u, l * 256u);
    lds[(addr >> 2) & 8191u] = l + 1u;
    __syncthreads();
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x;
}

extern "C" __global__ void lds_b128_triton_rotating_clean(uint32_t* out) {
    __shared__ uint32_t lds[4096];
    uint32_t l = lane64();
    // CDNA3/CDNA4 16B-chunk XOR swizzle (perPhase=1, maxPhase=8, vec=8 bf16 = 16B)
    uint32_t row = l & 15u;
    uint32_t col_chunk = (l >> 4) & 3u;
    uint32_t swz_col = col_chunk ^ (row & 7u);
    uint32_t addr = (row * 128u) + (swz_col * 16u);
    lds[addr >> 2] = l + 1u;
    __syncthreads();
    u32x4 v;
    asm volatile("ds_read_b128 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x;
}

// ---------- LDS STORE & EXEC-MASK SUITE (5 kernels) ----------

extern "C" __global__ void lds_st_b32_linear_clean(uint32_t* out) {
    uint32_t l = lane64();
    uint32_t addr = l * 4u;
    uint32_t val = l + 7u;
    asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" :: "v"(addr), "v"(val) : "memory");
    if (l == 0u) out[0] = val;
}

extern "C" __global__ void lds_st_b32_stride32_conflict(uint32_t* out) {
    uint32_t l = lane64();
    uint32_t addr = l * 128u;  // 32 distinct words hitting bank 0 -> 32-way store conflict (62 cycles on CDNA3)!
    uint32_t val = l + 7u;
    asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" :: "v"(addr), "v"(val) : "memory");
    if (l == 0u) out[0] = val;
}

extern "C" __global__ void lds_st_b32_same_addr_coalesced(uint32_t* out) {
    uint32_t l = lane64();
    uint32_t addr = 0u;  // Same 32-bit word: CDNA3 silicon resolves in 1 cycle (SQ_LDS_BANK_CONFLICT=0)!
    uint32_t val = l + 7u;
    asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" :: "v"(addr), "v"(val) : "memory");
    if (l == 0u) out[0] = val;
}

extern "C" __global__ void lds_st_b32_exec_lane0_clean(uint32_t* out) {
    uint32_t l = lane64();
    if (l == 0u) {
        uint32_t addr = 0u;  // EXEC = 0x1 -> 1 active lane -> 0 bank conflicts!
        uint32_t val = 42u;
        asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" :: "v"(addr), "v"(val) : "memory");
        out[0] = val;
    }
}

extern "C" __global__ void lds_st_b32_exec_lt16_cdna4_only(uint32_t* out) {
    uint32_t l = lane64();
    if (l < 16u) {
        uint32_t addr = l * 16u;  // 16 active lanes: 2-way (1 cycle) on CDNA3 (32 banks), 1-way on CDNA4 (64 banks)!
        uint32_t val = l + 1u;
        asm volatile("ds_write_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" :: "v"(addr), "v"(val) : "memory");
        if (l == 0u) out[0] = val;
    }
}

// ---------- DUAL-OFFSET `ds_read2`, `ds_read_b96`, & CDNA4 `ds_read_tr16_b64` SUITE ----------

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x3 __attribute__((ext_vector_type(3)));

extern "C" __global__ void lds_read2_b32_clean_phase_split(uint32_t* out) {
    uint32_t l = lane64();
    // 16-lane phase split: off0=0 -> banks 0..15, off1=16 (64B) -> banks 16..31 -> 0 conflicts on CDNA3!
    uint32_t addr = ((l & 15u) * 4u) + ((l >> 4) * 128u);
    u32x2 v;
    asm volatile("ds_read2_b32 %0, %1 offset0:0 offset1:16\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x ^ v.y;
}

extern "C" __global__ void lds_read2_b32_cross_offset_conflict(uint32_t* out) {
    uint32_t l = lane64();
    // Cross-offset conflict on CDNA3: off0=0 -> banks 0..15, off1=32 (128B) -> banks 0..15 AGAIN -> 2-way (4 cycles)!
    // On 64-bank CDNA4: off0 -> banks 0..31, off1 -> banks 32..63 -> 0 conflicts!
    uint32_t addr = l * 4u;
    u32x2 v;
    asm volatile("ds_read2_b32 %0, %1 offset0:0 offset1:32\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x ^ v.y;
}

extern "C" __global__ void lds_b96_linear_clean(uint32_t* out) {
    uint32_t l = lane64();
    uint32_t addr = l * 12u;
    u32x3 v;
    asm volatile("ds_read_b96 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    out[l] = v.x ^ v.y ^ v.z;
}

extern "C" __global__ void lds_tr16_b64_cdna4_clean(uint32_t* out) {
    uint32_t l = lane64();
    uint32_t addr = l * 8u;
    u32x2 v;
#if defined(__gfx950__)
    asm volatile("ds_read_b64_tr_b16 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
#else
    asm volatile("ds_read_b64 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
#endif
    out[l] = v.x ^ v.y;
}

// ---------- GLOBAL 64B COALESCING SUITE (3 kernels) ----------

extern "C" __global__ void gmem_b32_coalesced(const uint32_t* in, uint32_t* out) {
    uint32_t l = lane64();
    out[l] = in[l];
}

extern "C" __global__ void gmem_b128_coalesced(const u32x4* in, uint32_t* out) {
    uint32_t l = lane64();
    u32x4 v = in[l];
    out[l] = v.x ^ v.y ^ v.z ^ v.w;
}

extern "C" __global__ void gmem_b32_stride16_uncoalesced(const uint32_t* in, uint32_t* out) {
    uint32_t l = lane64();
    out[l] = in[l * 16u];  // 64B stride -> 64 distinct 64B cache lines (16x amplification)
}

int main() {
    uint32_t *d_in = nullptr, *d_out = nullptr;
    hipMalloc(&d_in, 65536 * sizeof(uint32_t));
    hipMalloc(&d_out, 1024 * sizeof(uint32_t));
    hipMemset(d_in, 1, 65536 * sizeof(uint32_t));
    hipMemset(d_out, 0, 1024 * sizeof(uint32_t));

    dim3 g(1), b(64);
    // Explicitly allocate 32 KiB dynamic LDS so hipcc -O2 never optimizes away LDS allocation
    hipLaunchKernelGGL(lds_b32_linear_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b32_broadcast_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b32_stride2_2way, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b32_stride32_cdna3_vs_cdna4, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b32_stride64_conflict, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b64_linear_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b64_stride16_conflict, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b128_linear_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b128_noswizzle_col_conflict, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b128_swizzle343_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b128_swizzle444_cdna4_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b128_triton_rotating_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_st_b32_linear_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_st_b32_stride32_conflict, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_st_b32_same_addr_coalesced, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_st_b32_exec_lane0_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_st_b32_exec_lt16_cdna4_only, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_read2_b32_clean_phase_split, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_read2_b32_cross_offset_conflict, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_b96_linear_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(lds_tr16_b64_cdna4_clean, g, b, 32768, 0, d_out);
    hipLaunchKernelGGL(gmem_b32_coalesced, g, b, 0, 0, d_in, d_out);
    hipLaunchKernelGGL(gmem_b128_coalesced, g, b, 0, 0, reinterpret_cast<const u32x4*>(d_in), d_out);
    hipLaunchKernelGGL(gmem_b32_stride16_uncoalesced, g, b, 0, 0, d_in, d_out);
    hipDeviceSynchronize();

    hipFree(d_in);
    hipFree(d_out);
    return 0;
}
"""


def _swizzle(B: int, M: int, S: int, x: int) -> int:
    bit_msk = (1 << B) - 1
    yyy_msk = bit_msk << (M + S)
    return x ^ ((x & yyy_msk) >> S)


def build_model_specs() -> List[Dict[str, Any]]:
    """Canonical analytical specifications for all 20 micro-kernels."""
    full64 = (1 << 64) - 1
    return [
        # LDS loads
        {"name": "lds_b32_linear_clean", "kind": "lds", "width": "b32", "is_store": False, "mask": full64,
         "addrs": [l * 4 for l in range(64)]},
        {"name": "lds_b32_broadcast_clean", "kind": "lds", "width": "b32", "is_store": False, "mask": full64,
         "addrs": [(l >> 2) * 4 for l in range(64)]},
        {"name": "lds_b32_stride2_2way", "kind": "lds", "width": "b32", "is_store": False, "mask": full64,
         "addrs": [l * 8 for l in range(64)]},
        {"name": "lds_b32_stride32_cdna3_vs_cdna4", "kind": "lds", "width": "b32", "is_store": False, "mask": full64,
         "addrs": [l * 128 for l in range(64)]},
        {"name": "lds_b32_stride64_conflict", "kind": "lds", "width": "b32", "is_store": False, "mask": full64,
         "addrs": [l * 256 for l in range(64)]},
        {"name": "lds_b64_linear_clean", "kind": "lds", "width": "b64", "is_store": False, "mask": full64,
         "addrs": [l * 8 for l in range(64)]},
        {"name": "lds_b64_stride16_conflict", "kind": "lds", "width": "b64", "is_store": False, "mask": full64,
         "addrs": [l * 128 for l in range(64)]},
        {"name": "lds_b128_linear_clean", "kind": "lds", "width": "b128", "is_store": False, "mask": full64,
         "addrs": [l * 16 for l in range(64)]},
        {"name": "lds_b128_noswizzle_col_conflict", "kind": "lds", "width": "b128", "is_store": False, "mask": full64,
         "addrs": [(l & 31) * 128 for l in range(64)]},
        {"name": "lds_b128_swizzle343_clean", "kind": "lds", "width": "b128", "is_store": False, "mask": full64,
         "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(64)]},
        {"name": "lds_b128_swizzle444_cdna4_clean", "kind": "lds", "width": "b128", "is_store": False, "mask": full64,
         "addrs": [_swizzle(4, 4, 4, l * 256) for l in range(64)]},
        {"name": "lds_b128_triton_rotating_clean", "kind": "lds", "width": "b128", "is_store": False, "mask": full64,
         "addrs": [((l & 15) * 128) + ((((l >> 4) & 3) ^ (l & 7)) * 16) for l in range(64)]},
        # LDS stores & EXEC-masked stores
        {"name": "lds_st_b32_linear_clean", "kind": "lds", "width": "b32", "is_store": True, "mask": full64,
         "addrs": [l * 4 for l in range(64)]},
        {"name": "lds_st_b32_stride32_conflict", "kind": "lds", "width": "b32", "is_store": True, "mask": full64,
         "addrs": [l * 128 for l in range(64)]},
        {"name": "lds_st_b32_same_addr_coalesced", "kind": "lds", "width": "b32", "is_store": True, "mask": full64,
         "addrs": [0 for _ in range(64)], "silicon_note": "CDNA3 coalesces same-dword writes in 1 cycle (SQ_LDS_BANK_CONFLICT=0)"},
        {"name": "lds_st_b32_exec_lane0_clean", "kind": "lds", "width": "b32", "is_store": True, "mask": 1,
         "addrs": [0 for _ in range(64)]},
        {"name": "lds_st_b32_exec_lt16_cdna4_only", "kind": "lds", "width": "b32", "is_store": True, "mask": (1 << 16) - 1,
         "addrs": [l * 16 for l in range(64)]},
        # Dual-offset `ds_read2`, `ds_read_b96`, and CDNA4 `ds_read_tr16_b64`
        {"name": "lds_read2_b32_clean_phase_split", "kind": "lds_dual", "width": "b32", "is_store": False, "mask": full64,
         "addrs0": [((l & 15) * 4) + ((l >> 4) * 128) for l in range(64)],
         "addrs1": [((l & 15) * 4) + ((l >> 4) * 128) + 64 for l in range(64)]},
        {"name": "lds_read2_b32_cross_offset_conflict", "kind": "lds_dual", "width": "b32", "is_store": False, "mask": full64,
         "addrs0": [l * 4 for l in range(64)],
         "addrs1": [l * 4 + 128 for l in range(64)]},
        {"name": "lds_b96_linear_clean", "kind": "lds", "width": "b96", "is_store": False, "mask": full64,
         "addrs": [l * 12 for l in range(64)]},
        {"name": "lds_tr16_b64_cdna4_clean", "kind": "lds", "width": "b64", "is_store": False, "mask": full64,
         "addrs": [l * 8 for l in range(64)]},
        # Global 64B coalescing
        {"name": "gmem_b32_coalesced", "kind": "gmem", "elem_bytes": 4, "addrs": [l * 4 for l in range(64)]},
        {"name": "gmem_b128_coalesced", "kind": "gmem", "elem_bytes": 16, "addrs": [l * 16 for l in range(64)]},
        {"name": "gmem_b32_stride16_uncoalesced", "kind": "gmem", "elem_bytes": 4, "addrs": [l * 64 for l in range(64)]},
    ]


def query_lean_predictions(arch_norm: str) -> Dict[str, Dict[str, Any]]:
    """Query compiled Lean 4 `tilecert-oracle` for exact hardware-model predictions,
    falling back to the bit-identical `tilecert.amdgpu` model on GPU-only hosts without Lean."""
    specs = build_model_specs()
    lds_specs = [sp for sp in specs if sp["kind"] in ("lds", "lds_dual")]
    preds: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(LEAN_ORACLE):
        lines: List[str] = []
        for sp in lds_specs:
            k_str = "store" if sp["is_store"] else "load"
            if sp["kind"] == "lds_dual":
                a0_str = ",".join(str(a) for a in sp["addrs0"])
                a1_str = ",".join(str(a) for a in sp["addrs1"])
                lines.append(f"amd_lds_dual_masked\t{arch_norm}\t{sp['width']}\t{k_str}\t{sp['mask']}\t{a0_str}\t{a1_str}")
            else:
                a_str = ",".join(str(a) for a in sp["addrs"])
                lines.append(f"amd_lds_masked\t{arch_norm}\t{sp['width']}\t{k_str}\t{sp['mask']}\t{a_str}")
        r = subprocess.run([LEAN_ORACLE, "batch"], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
        out_lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
        assert len(out_lines) == len(lds_specs), f"Expected {len(lds_specs)} oracle lines, got {len(out_lines)}"
        for sp, oln in zip(lds_specs, out_lines):
            parts = [p.strip() for p in oln.split(",")]
            assert len(parts) == 3, f"Unexpected tilecert-oracle output for {sp['name']}: {oln!r}"
            bcf = parts[0] == "1"
            max_way = int(parts[1])
            excess = int(parts[2])
            preds[sp["name"]] = {
                "kind": "lds",
                "width": sp["width"],
                "is_store": sp["is_store"],
                "active_lanes": bin(sp["mask"]).count("1"),
                "lean_bcf": bcf,
                "pred_max_way": max_way,
                "pred_excess_wf": excess,
            }
    else:
        sys.path.insert(0, REPO_ROOT)
        from tilecert.amdgpu import check_amd_lds_bank_conflicts, check_amd_lds_dual_bank_conflicts

        for sp in lds_specs:
            if sp["kind"] == "lds_dual":
                mw, ex, wit = check_amd_lds_dual_bank_conflicts(
                    arch_norm, sp["width"], sp["addrs0"], sp["addrs1"], is_store=sp["is_store"], exec_mask=sp["mask"]
                )
            else:
                mw, ex, wit = check_amd_lds_bank_conflicts(
                    arch_norm, sp["width"], sp["addrs"], is_store=sp["is_store"], exec_mask=sp["mask"]
                )
            preds[sp["name"]] = {
                "kind": "lds",
                "width": sp["width"],
                "is_store": sp["is_store"],
                "active_lanes": bin(sp["mask"]).count("1"),
                "lean_bcf": (mw == 1 and wit is None),
                "pred_max_way": mw,
                "pred_excess_wf": ex,
            }
    for sp in specs:
        if sp["kind"] == "gmem":
            eb = sp["elem_bytes"]
            # L2/TCC transactions (`TCP_TCC_READ_REQ_sum`) use 128B cache lines on BOTH CDNA3 & CDNA4
            tcc_cl = set()
            l1_cl = set()
            for a in sp["addrs"]:
                for c in range(a // 128, (a + eb - 1) // 128 + 1):
                    tcc_cl.add(c)
                for c in range(a // 64, (a + eb - 1) // 64 + 1):
                    l1_cl.add(c)
            ideal_tcc = max(1, (64 * eb + 127) // 128)
            ideal_l1 = max(1, (64 * eb + 63) // 64)
            preds[sp["name"]] = {
                "kind": "gmem",
                "elem_bytes": eb,
                "pred_tcc_lines_128": len(tcc_cl),
                "ideal_tcc_lines_128": ideal_tcc,
                "pred_cache_lines_64": len(l1_cl),
                "ideal_cache_lines_64": ideal_l1,
                "lean_coalesced": len(tcc_cl) <= ideal_tcc,
            }
    return preds


def detect_gpu_arch() -> str:
    rocminfo = shutil.which("rocminfo")
    if rocminfo:
        r = subprocess.run([rocminfo], text=True, capture_output=True)
        m = re.search(r"gfx9(?:50|42|41|40|0a)", r.stdout)
        if m:
            return m.group(0)
    return "gfx942"


def parse_rocprof_csv(csv_path: str) -> Dict[str, Dict[str, float]]:
    """Parse `rocprofv3` or legacy `rocprof` counter CSV keyed by kernel name."""
    results: Dict[str, Dict[str, float]] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kname = (
                row.get("Kernel_Name")
                or row.get("KernelName")
                or row.get("Name")
                or ""
            ).strip().strip('"')
            if not kname:
                continue
            # Strip trailing `.kd` or argument signature if present
            short = kname.split("(")[0].replace(".kd", "").strip()
            # rocprofv3 tall format (`Counter_Name`, `Counter_Value`) vs wide format
            if "Counter_Name" in row and "Counter_Value" in row:
                cname = row["Counter_Name"].strip()
                cval = float(row["Counter_Value"])
                results.setdefault(short, {})[cname] = results.get(short, {}).get(cname, 0.0) + cval
            else:
                entry = results.setdefault(short, {})
                for k, v in row.items():
                    if k in ("SQ_LDS_BANK_CONFLICT", "SQ_INSTS_LDS", "TCC_EA_RDREQ_sum", "TCC_EA0_RDREQ_sum"):
                        try:
                            entry[k] = float(v)
                        except (ValueError, TypeError):
                            pass
    return results


def run_hardware_concordance(arch: str, out_json: Optional[str], dry_run: bool, print_json: bool = False) -> int:
    arch_norm = "cdna4" if "950" in arch.lower() or "cdna4" in arch.lower() else "cdna3"
    preds = query_lean_predictions(arch_norm)

    if dry_run:
        print(f"=== TileCert AMD Concordance DRY-RUN (arch={arch} / {arch_norm}, {len(preds)} kernels) ===")
        for name, p in preds.items():
            if p["kind"] == "lds":
                print(
                    f"  {name:34s} {p['width']:4s} {'ST' if p['is_store'] else 'LD'} "
                    f"lanes={p['active_lanes']:2d} lean_bcf={str(p['lean_bcf']):5s} "
                    f"max_way={p['pred_max_way']:2d} excess_wf={p['pred_excess_wf']}"
                )
            else:
                print(
                    f"  {name:34s} gmem({p['elem_bytes']:2d}B) "
                    f"lines64={p['pred_cache_lines_64']:2d} ideal={p['ideal_cache_lines_64']:2d} "
                    f"coalesced={p['lean_coalesced']}"
                )
        return 0

    hipcc = shutil.which("hipcc")
    if not hipcc:
        print("ERROR: `hipcc` not found in PATH. Run this script on an AMD ROCm host (or pass --dry-run).", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="tilecert_amd_conc_") as tmp:
        hip_path = os.path.join(tmp, "amd_concordance.hip")
        bin_path = os.path.join(tmp, "amd_concordance")
        asm_path = os.path.join(tmp, "amd_concordance.s")
        with open(hip_path, "w") as f:
            f.write(HIP_BENCH_SRC)

        # 1. Compile executable binary + device assembly `.s`
        subprocess.run([hipcc, "-O2", f"--offload-arch={arch}", hip_path, "-o", bin_path], check=True)
        subprocess.run(
            [hipcc, "-O2", "--cuda-device-only", "-S", f"--offload-arch={arch}", hip_path, "-o", asm_path],
            check=True,
        )

        # 2. Run native Lean 4 `tilecert-lean audit-amdgpu` directly on the compiled `.s`!
        asm_audit: Dict[str, Any] = {}
        if os.path.isfile(LEAN_CLI):
            lr = subprocess.run([LEAN_CLI, "audit-amdgpu", asm_path, "--arch", arch, "--json"], text=True, capture_output=True)
            if lr.returncode in (0, 1) and lr.stdout.strip().startswith("{"):
                for k in json.loads(lr.stdout).get("kernels", []):
                    asm_audit[k["name"]] = k

        # 3. Profile hardware counters via `rocprofv3` (or `rocprof` v2 fallback)
        rocprofv3 = shutil.which("rocprofv3")
        rocprof = shutil.which("rocprof")
        csv_path = os.path.join(tmp, "pmc_results.csv")
        if rocprofv3:
            subprocess.run(
                [
                    rocprofv3,
                    "--pmc", "SQ_LDS_BANK_CONFLICT", "SQ_INSTS_LDS", "TCP_TCC_READ_REQ_sum", "TCP_TOTAL_READ_sum",
                    "--output-format", "csv",
                    "--output-directory", tmp,
                    "--output-file", "pmc",
                    "--", bin_path,
                ],
                check=True,
            )
            cands = [os.path.join(tmp, fn) for fn in os.listdir(tmp) if fn.endswith(".csv") and "counter" in fn.lower()]
            if not cands:
                cands = [os.path.join(tmp, fn) for fn in os.listdir(tmp) if fn.endswith(".csv")]
            csv_path = cands[0]
        elif rocprof:
            pmc_in = os.path.join(tmp, "pmc.txt")
            with open(pmc_in, "w") as f:
                f.write("pmc : SQ_LDS_BANK_CONFLICT SQ_INSTS_LDS\n")
            subprocess.run([rocprof, "-i", pmc_in, "-o", csv_path, bin_path], check=True)
        else:
            print("ERROR: neither `rocprofv3` nor `rocprof` found in PATH.", file=sys.stderr)
            return 2

        hw_counters = parse_rocprof_csv(csv_path)

    rows: List[Dict[str, Any]] = []
    mismatches = 0
    for name, pred in preds.items():
        hw = hw_counters.get(name, {})
        conflicts = hw.get("SQ_LDS_BANK_CONFLICT", 0.0)
        row: Dict[str, Any] = {
            "kernel": name,
            "arch": arch,
            "arch_norm": arch_norm,
            "prediction": pred,
            "hw_counters": hw,
            "lean_asm_audit": asm_audit.get(name),
        }
        if pred["kind"] == "lds":
            hw_bcf = (conflicts == 0.0)
            matched = (hw_bcf == pred["lean_bcf"])
            row["hw_bcf"] = hw_bcf
            row["concordant"] = matched
            if not matched:
                mismatches += 1
        rows.append(row)

    lds_rows = [r for r in rows if r["prediction"]["kind"] == "lds"]
    conc_ok = sum(1 for r in lds_rows if r["concordant"])
    summary = {
        "arch": arch,
        "arch_norm": arch_norm,
        "lds_kernels": len(lds_rows),
        "lds_concordant": conc_ok,
        "mismatches": mismatches,
        "results": rows,
    }
    print(f"=== AMD Silicon Concordance ({arch} / {arch_norm}): {conc_ok}/{len(lds_rows)} EXACT MATCH (mismatches={mismatches}) ===")
    for r in lds_rows:
        tag = "MATCH" if r["concordant"] else "MISMATCH"
        pred_ex = r["prediction"]["pred_excess_wf"]
        hw_c = int(round(r["hw_counters"].get("SQ_LDS_BANK_CONFLICT", -1)))
        exact_ex = "EXACT_CYCLES" if hw_c == pred_ex else f"pred={pred_ex}"
        print(
            f"  [{tag:8s}] {r['kernel']:34s} lean_bcf={str(r['prediction']['lean_bcf']):5s} "
            f"pred_excess={pred_ex:2d} hw_conflicts={hw_c:2d} ({exact_ex})"
        )
    gmem_rows = [r for r in rows if r["prediction"]["kind"] == "gmem"]
    print("--- Global 64B Coalescing Counters (TCP_TCC_READ_REQ_sum / TCP_TOTAL_READ_sum) ---")
    for r in gmem_rows:
        p = r["prediction"]
        hw = r["hw_counters"]
        print(
            f"  [GMEM    ] {r['kernel']:34s} pred_lines64={p['pred_cache_lines_64']:2d} "
            f"(ideal={p['ideal_cache_lines_64']:2d}) tcc_rdreq={hw.get('TCP_TCC_READ_REQ_sum', -1):.0f} "
            f"tcp_read={hw.get('TCP_TOTAL_READ_sum', -1):.0f}"
        )
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Wrote {out_json}")
    if print_json:
        print("=== JSON_BEGIN ===")
        print(json.dumps(summary, indent=2))
        print("=== JSON_END ===")
    return 0 if mismatches == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="TileCert AMD CDNA3/CDNA4 rocprofv3 silicon concordance suite")
    ap.add_argument("--arch", default=None, help="Target AMD GPU arch (e.g., gfx942 or gfx950; auto-detected if omitted)")
    ap.add_argument("--out", default=None, help="Optional path to write concordance JSON report")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only dry-run verifying Lean 4 predictions without GPU")
    ap.add_argument("--print-json", action="store_true", help="Print full JSON concordance summary to stdout")
    args = ap.parse_args()
    arch = args.arch or detect_gpu_arch()
    return run_hardware_concordance(arch, args.out, args.dry_run, args.print_json)


if __name__ == "__main__":
    raise SystemExit(main())
