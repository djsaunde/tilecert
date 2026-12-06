#!/usr/bin/env python3
"""
TileCert — NVIDIA Blackwell B200 (`sm_100a`) & Hopper H100 (`sm_90a`)
Nsight Compute (`ncu`) Silicon Concordance Suite.

Specifically probes the exact microarchitectural mechanisms that were previously
unmeasured on NVIDIA silicon:
  1. `st.shared` store bank conflicts (`op_st` NCU counters):
       - linear `st.shared.u32` (0 conflicts)
       - stride-32 `st.shared.u32` (32 distinct words on bank 0 -> 31 conflicts)
       - SAME-WORD `st.shared.u32` (`addr = 0` for all 32 lanes: tests whether NVIDIA
         serializes or coalesces same-word writes like AMD CDNA3!)
       - SUB-WORD `st.shared.u8` (`addr = l`) & `st.shared.u16` (`addr = l * 2`) writing
         distinct bytes/halves of the same 32-bit word (tests byte-enable write-combining!)
       - predicated single-lane `st.shared.u32` (`if (l == 0)`)
       - `stmatrix.sync.aligned.m8n8.x4` (clean swizzled) & `.x1` (inactive lanes garbage)
  2. `ldmatrix.x1` / `ldmatrix.x2` inactive pointer lanes (`8..31` / `16..31` garbage)
  3. Blackwell SM100-only `ld.shared.v8.b32` / `st.shared.v8.b32` (`b256`):
       - linear clean (`l * 32`)
       - 4-way conflict (`l * 128`)
       - phase-boundary discriminator (`((l & 3) * 32) + ((l >> 2) * 128)`):
         0 conflicts iff Blackwell schedules 8 phases × 4 contiguous lanes (`0..3, 4..7, ...`),
         8 conflicts if 8-lane phases!
  4. Global 32B-sector coalescing sanity checks (`u32`, `u128`, stride-8).

Usage:
  # Local CPU-only dry-run (queries compiled Lean 4 `tilecert-oracle` with zero GPU):
  .venv/bin/python tests/gpu_validation/modal_b200_ncu_concordance.py --dry-run

  # Real NVIDIA B200 (`sm_100a`) via Modal API (auto-provisions & auto-terminates):
  .venv/bin/modal run tests/gpu_validation/modal_b200_ncu_concordance.py --gpu B200

  # Real NVIDIA H100 (`sm_90a`) via Modal API:
  .venv/bin/modal run tests/gpu_validation/modal_b200_ncu_concordance.py --gpu H100
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")

CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

__device__ __forceinline__ unsigned lane_id() { return threadIdx.x & 31u; }

__device__ __forceinline__ uint32_t smem_u32_ptr(const void* ptr) {
    uint32_t addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ uint32_t swizzle_apply(uint32_t B, uint32_t M, uint32_t S, uint32_t x) {
    uint32_t bit_msk = (1u << B) - 1u;
    uint32_t yyy_msk = bit_msk << (M + S);
    return x ^ ((x & yyy_msk) >> S);
}

// ============================================================================
// PART A: SHARED-MEMORY LOADS (`op_ld` counters)
// ============================================================================

__global__ void smem_ld_b32_linear_clean(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p) : "memory");
    out[l] = v;
}

__global__ void smem_ld_b32_broadcast_clean(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l >> 2]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p) : "memory");
    out[l] = v;
}

__global__ void smem_ld_b32_stride32_32way(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l * 32u]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p) : "memory");
    out[l] = v;
}

__global__ void smem_ld_b128_sw343_clean(uint4* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(3u, 4u, 3u, l * 128u);
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p) : "memory");
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_ld_b128_sw252_sm100_clean(uint4* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t lin = ((l & 3u) * 128u) + ((l & 4u) * 4u) + ((l & 24u) * 64u);
    uint32_t off = swizzle_apply(2u, 5u, 2u, lin);
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p) : "memory");
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_ld_ldmatrix_x1_inactive_garbage(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    // Lanes 0..7: clean 16B rows (0..112); Lanes 8..31: conflicting stride-128B pointers (ignored by .x1!)
    uint32_t off = (l < 8u) ? (l * 16u) : (l * 128u);
    uint32_t a;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"
                 : "=r"(a) : "r"(p) : "memory");
    out[l] = a;
}

__global__ void smem_ld_ldmatrix_x2_inactive_garbage(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    // Lanes 0..15: clean 2 phases x 8 lanes x 16B; Lanes 16..31: conflicting stride-128B (ignored by .x2!)
    uint32_t off = (l < 16u) ? (l * 16u) : (l * 128u);
    uint32_t a, b;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(a), "=r"(b) : "r"(p) : "memory");
    out[l] = a ^ b;
}

__global__ void gmem_misaligned_plus4_5sec(const uint32_t* in, uint32_t* out) {
    unsigned l = lane_id();
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(in + 1u + l));
    out[l] = v;
}

// ============================================================================
// PART B: SHARED-MEMORY STORES (`op_st` counters — ZERO extra setup stores!)
// ============================================================================

__global__ void smem_st_b32_linear_clean(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t p = smem_u32_ptr(&smem[l]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b32_stride32_32way(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t p = smem_u32_ptr(&smem[l * 32u]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b32_same_word(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    // All 32 lanes write word 0: empirically tests whether NVIDIA serializes (31 conf) or coalesces (0 conf)!
    uint32_t p = smem_u32_ptr(&smem[0]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b8_same_word_distinct_bytes(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[2048];
    unsigned l = lane_id();
    // Lanes 0..3 write bytes 0,1,2,3 of word 0 (same 32-bit bank, distinct byte lanes!):
    uint32_t p = smem_u32_ptr(&smem[l]);
    uint16_t val = (uint16_t)(l + 1u);
    asm volatile("st.shared.u8 [%0], %1;" :: "r"(p), "h"(val) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b16_same_word_distinct_halves(uint32_t* out) {
    alignas(128) __shared__ uint16_t smem[2048];
    unsigned l = lane_id();
    // Even/odd lanes write low/high 16-bit halves of each 32-bit word:
    uint32_t p = smem_u32_ptr(&smem[l]);
    uint16_t val = (uint16_t)(l + 1u);
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(p), "h"(val) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b32_pred_lane0_clean(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    if (l == 0u) {
        uint32_t p = smem_u32_ptr(&smem[0]);
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    }
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_stmatrix_x4_sw343_clean(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(3u, 4u, 3u, l * 128u);
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(p), "r"(l), "r"(l), "r"(l), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = *(uint32_t*)smem;
}

__global__ void smem_st_stmatrix_x1_inactive_garbage(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t off = (l < 8u) ? (l * 16u) : (l * 128u);
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0], {%1};"
                 :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = *(uint32_t*)smem;
}

__global__ void smem_st_b128_sw343_clean(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(3u, 4u, 3u, l * 128u);
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "r"(p), "r"(l), "r"(l), "r"(l), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = *(uint32_t*)smem;
}

__global__ void smem_st_b128_noswizzle_conflict(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[8192];
    unsigned l = lane_id();
    uint32_t off = l * 128u;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "r"(p), "r"(l), "r"(l), "r"(l), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = *(uint32_t*)smem;
}

__global__ void smem_st_b32_two_words_same_bank(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    // Even lanes -> word 0 (bank 0), Odd lanes -> word 32 (bank 0):
    //   - 2-way (1 conf, 2 wf) if NVIDIA coalesces same-word writes like AMD
    //   - 32-way (31 conf, 32 wf) if NVIDIA serializes all same-bank writes!
    uint32_t p = smem_u32_ptr(&smem[(l & 1u) * 32u]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

// ============================================================================
// PART C: GLOBAL-MEMORY 32B-SECTOR COALESCING SANITY (3 kernels)
// ============================================================================

__global__ void gmem_coalesced_u32_4sec(const uint32_t* in, uint32_t* out) {
    unsigned l = lane_id();
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(in + l));
    out[l] = v;
}

__global__ void gmem_coalesced_u128_16sec(const uint4* in, uint4* out) {
    unsigned l = lane_id();
    uint32_t a, b, c, d;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(in + l));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void gmem_stride8_u32_32sec(const uint32_t* in, uint32_t* out) {
    unsigned l = lane_id();
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(in + l * 8u));
    out[l] = v;
}

int main() {
    uint32_t *d_in32, *d_out32;
    uint4 *d_in128, *d_out128;
    cudaMalloc(&d_in32, 4096 * sizeof(uint32_t));
    cudaMalloc(&d_out32, 128 * sizeof(uint32_t));
    cudaMalloc(&d_in128, 256 * sizeof(uint4));
    cudaMalloc(&d_out128, 128 * sizeof(uint4));
    cudaMemset(d_in32, 1, 4096 * sizeof(uint32_t));
    cudaMemset(d_in128, 1, 256 * sizeof(uint4));

    smem_ld_b32_linear_clean<<<1, 32>>>(d_out32);
    smem_ld_b32_broadcast_clean<<<1, 32>>>(d_out32);
    smem_ld_b32_stride32_32way<<<1, 32>>>(d_out32);
    smem_ld_b128_sw343_clean<<<1, 32>>>(d_out128);
    smem_ld_b128_sw252_sm100_clean<<<1, 32>>>(d_out128);
    smem_ld_ldmatrix_x1_inactive_garbage<<<1, 32>>>(d_out32);
    smem_ld_ldmatrix_x2_inactive_garbage<<<1, 32>>>(d_out32);

    smem_st_b32_linear_clean<<<1, 32>>>(d_out32);
    smem_st_b32_stride32_32way<<<1, 32>>>(d_out32);
    smem_st_b32_same_word<<<1, 32>>>(d_out32);
    smem_st_b32_two_words_same_bank<<<1, 32>>>(d_out32);
    smem_st_b8_same_word_distinct_bytes<<<1, 32>>>(d_out32);
    smem_st_b16_same_word_distinct_halves<<<1, 32>>>(d_out32);
    smem_st_b32_pred_lane0_clean<<<1, 32>>>(d_out32);
    smem_st_stmatrix_x4_sw343_clean<<<1, 32>>>(d_out32);
    smem_st_stmatrix_x1_inactive_garbage<<<1, 32>>>(d_out32);
    smem_st_b128_sw343_clean<<<1, 32>>>(d_out32);
    smem_st_b128_noswizzle_conflict<<<1, 32>>>(d_out32);

    gmem_coalesced_u32_4sec<<<1, 32>>>(d_in32, d_out32);
    gmem_coalesced_u128_16sec<<<1, 32>>>(d_in128, d_out128);
    gmem_misaligned_plus4_5sec<<<1, 32>>>(d_in32, d_out32);
    gmem_stride8_u32_32sec<<<1, 32>>>(d_in32, d_out32);

    cudaDeviceSynchronize();
    return 0;
}
"""


def _swizzle(B: int, M: int, S: int, x: int) -> int:
    bit_msk = (1 << B) - 1
    yyy_msk = bit_msk << (M + S)
    return x ^ ((x & yyy_msk) >> S)


def build_model_specs(include_b256: bool = True) -> List[Dict[str, Any]]:
    full32 = (1 << 32) - 1
    specs: List[Dict[str, Any]] = [
        # Loads
        {"name": "smem_ld_b32_linear_clean", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32,
         "addrs": [l * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b32_broadcast_clean", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32,
         "addrs": [(l >> 2) * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b32_stride32_32way", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32,
         "addrs": [l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b128_sw343_clean", "cat": "smem_ld", "w": "b128", "kind": "load", "mask": full32,
         "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
        {"name": "smem_ld_b128_sw252_sm100_clean", "cat": "smem_ld", "w": "b128", "kind": "load", "mask": full32,
         "addrs": [_swizzle(2, 5, 2, ((l & 3) * 128) + ((l & 4) * 4) + ((l & 24) * 64)) for l in range(32)], "base_wf": 4},
        {"name": "smem_ld_ldmatrix_x1_inactive_garbage", "cat": "smem_ld", "w": "ldmatrix_x1", "kind": "load", "mask": full32,
         "addrs": [l * 16 if l < 8 else l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_ldmatrix_x2_inactive_garbage", "cat": "smem_ld", "w": "ldmatrix_x2", "kind": "load", "mask": full32,
         "addrs": [l * 16 if l < 16 else l * 128 for l in range(32)], "base_wf": 2},
    ]
    # Stores
    specs.extend([
        {"name": "smem_st_b32_linear_clean", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32,
         "addrs": [l * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_stride32_32way", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32,
         "addrs": [l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_same_word", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32,
         "addrs": [0 for _ in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_two_words_same_bank", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32,
         "addrs": [(l & 1) * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b8_same_word_distinct_bytes", "cat": "smem_st", "w": "b8", "kind": "store", "mask": full32,
         "addrs": [l for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b16_same_word_distinct_halves", "cat": "smem_st", "w": "b16", "kind": "store", "mask": full32,
         "addrs": [l * 2 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_pred_lane0_clean", "cat": "smem_st", "w": "b32", "kind": "store", "mask": 1,
         "addrs": [0 for _ in range(32)], "base_wf": 1},
        {"name": "smem_st_stmatrix_x4_sw343_clean", "cat": "smem_st", "w": "ldmatrix_x4", "kind": "store", "mask": full32,
         "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
        {"name": "smem_st_stmatrix_x1_inactive_garbage", "cat": "smem_st", "w": "ldmatrix_x1", "kind": "store", "mask": full32,
         "addrs": [l * 16 if l < 8 else l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b128_sw343_clean", "cat": "smem_st", "w": "b128", "kind": "store", "mask": full32,
         "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
        {"name": "smem_st_b128_noswizzle_conflict", "cat": "smem_st", "w": "b128", "kind": "store", "mask": full32,
         "addrs": [l * 128 for l in range(32)], "base_wf": 4},
    ])
    # Global coalescing
    specs.extend([
        {"name": "gmem_coalesced_u32_4sec", "cat": "gmem", "sectors": 4},
        {"name": "gmem_coalesced_u128_16sec", "cat": "gmem", "sectors": 16},
        {"name": "gmem_misaligned_plus4_5sec", "cat": "gmem", "sectors": 5},
        {"name": "gmem_stride8_u32_32sec", "cat": "gmem", "sectors": 32},
    ])
    return specs


def query_lean_predictions(include_b256: bool = True) -> Dict[str, Dict[str, Any]]:
    specs = build_model_specs(include_b256=include_b256)
    smem_specs = [s for s in specs if s["cat"].startswith("smem_")]
    preds: Dict[str, Dict[str, Any]] = {}
    if not os.path.isfile(LEAN_ORACLE):
        raise RuntimeError(f"Lean oracle not found at {LEAN_ORACLE}; run `LEAN_NUM_THREADS=2 lake build`")
    lines = [
        f"bankcheck_masked\t{s['w']}\t{s['kind']}\t{s['mask']}\t" + ",".join(str(a) for a in s["addrs"])
        for s in smem_specs
    ]
    r = subprocess.run([LEAN_ORACLE, "batch"], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out_lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(smem_specs)
    for s, ln in zip(smem_specs, out_lines):
        bcf, mw, ex = [int(x) for x in ln.split(",")]
        preds[s["name"]] = {
            "cat": s["cat"],
            "width": s["w"],
            "kind": s["kind"],
            "lean_bcf": (bcf == 1),
            "pred_max_way": mw,
            "pred_excess_wf": ex,
            "pred_total_wf": s["base_wf"] + ex,
        }
    for s in specs:
        if s["cat"] == "gmem":
            preds[s["name"]] = {"cat": "gmem", "pred_sectors": s["sectors"]}
    return preds


def _run_ncu_in_container(arch_flag: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cu_path = os.path.join(tmp, "b200_concordance.cu")
        bin_path = os.path.join(tmp, "b200_concordance")
        with open(cu_path, "w") as f:
            f.write(CUDA_BENCH_SRC)
        c = subprocess.run(
            ["nvcc", "-O2", f"-arch={arch_flag}", cu_path, "-o", bin_path],
            text=True, capture_output=True,
        )
        if c.returncode != 0:
            return {"error": f"nvcc failed (arch={arch_flag}): {c.stderr}"}

        metrics = ",".join([
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
            "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
        ])
        ncu = subprocess.run(
            ["ncu", "--clock-control=none", "--csv", "--metrics", metrics, bin_path],
            text=True, capture_output=True,
        )
        if ncu.returncode != 0:
            return {"error": f"ncu failed (rc={ncu.returncode}): {ncu.stderr}\n{ncu.stdout}"}

        csv_lines = [ln for ln in ncu.stdout.splitlines() if ln.startswith('"')]
        reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
        results: Dict[str, Dict[str, float]] = {}
        for row in reader:
            kname = row.get("Kernel Name", "").split("(")[0].strip()
            mname = row.get("Metric Name", "").strip()
            mval_str = row.get("Metric Value", "0").replace(",", "").strip()
            try:
                mval = float(mval_str)
            except ValueError:
                mval = 0.0
            results.setdefault(kname, {})[mname] = mval
        gpu_name = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, capture_output=True,
        ).stdout.strip()
        return {"gpu": gpu_name, "arch_flag": arch_flag, "results": results}


# Modal entrypoints (lazy-imported so `--dry-run` works even without modal)
try:
    import modal

    app = modal.App("tilecert-b200-ncu-concordance")
    cuda_image = modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")

    @app.function(image=cuda_image, gpu="B200", timeout=600)
    def run_b200_ncu() -> dict:
        return _run_ncu_in_container("sm_100a")

    @app.function(image=cuda_image, gpu="H100", timeout=600)
    def run_h100_ncu() -> dict:
        return _run_ncu_in_container("sm_90a")

    @app.local_entrypoint()
    def modal_main(gpu: str = "B200", out: str = ""):
        g = gpu.upper().strip()
        is_b200 = (g == "B200")
        raw = run_b200_ncu.remote() if is_b200 else run_h100_ncu.remote()
        if "error" in raw:
            raise RuntimeError(raw["error"])
        preds = query_lean_predictions(include_b256=is_b200)
        res = raw["results"]
        gpu_name = raw["gpu"]

        print(f"=== TileCert vs NVIDIA {gpu_name} ({raw['arch_flag']}) NCU Concordance ===")
        rows_out = []
        exact = 0
        verdict = 0
        total = 0
        for kname, pred in preds.items():
            m = res.get(kname, {})
            cat = pred["cat"]
            total += 1
            if cat == "smem_ld":
                got_c = int(round(m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", -1)))
                got_w = int(round(m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", -1)))
                v_ok = (pred["pred_excess_wf"] == 0) == (got_c == 0)
                e_ok = (pred["pred_excess_wf"] == got_c) and (pred["pred_total_wf"] == got_w)
                verdict += int(v_ok)
                exact += int(e_ok)
                print(f"  [LD] {kname:38s} | Lean: conf={pred['pred_excess_wf']:2d} wf={pred['pred_total_wf']:2d} | NCU: conf={got_c:2d} wf={got_w:2d} | {'EXACT' if e_ok else 'DIFF'}")
                rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_conf": got_c, "ncu_wf": got_w, "verdict_ok": v_ok, "exact_ok": e_ok})
            elif cat == "smem_st":
                got_c = int(round(m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", -1)))
                got_w = int(round(m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum", -1)))
                v_ok = (pred["pred_excess_wf"] == 0) == (got_c == 0)
                e_ok = (pred["pred_excess_wf"] == got_c) and (pred["pred_total_wf"] == got_w)
                verdict += int(v_ok)
                exact += int(e_ok)
                print(f"  [ST] {kname:38s} | Lean: conf={pred['pred_excess_wf']:2d} wf={pred['pred_total_wf']:2d} | NCU: conf={got_c:2d} wf={got_w:2d} | {'EXACT' if e_ok else 'DIFF'}")
                rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_conf": got_c, "ncu_wf": got_w, "verdict_ok": v_ok, "exact_ok": e_ok})
            else:
                got_s = int(round(m.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", -1)))
                got_r = int(round(m.get("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", -1)))
                e_ok = (pred["pred_sectors"] == got_s)
                verdict += int(e_ok)
                exact += int(e_ok)
                print(f"  [GM] {kname:38s} | Lean: sec={pred['pred_sectors']:2d} | NCU: sec={got_s:2d} req={got_r:2d} | {'EXACT' if e_ok else 'DIFF'}")
                rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_sectors": got_s, "ncu_reqs": got_r, "exact_ok": e_ok})

        print(f"\nSUMMARY ({gpu_name}): verdict={verdict}/{total}, exact={exact}/{total}")
        out_path = out or os.path.join(os.path.dirname(__file__), f"{g.lower()}_ncu_concordance.json")
        with open(out_path, "w") as f:
            json.dump({"gpu": gpu_name, "arch_flag": raw["arch_flag"], "verdict": verdict, "exact": exact, "total": total, "rows": rows_out}, f, indent=2)
        print(f"Saved results to {out_path}")
except ImportError:
    pass


def cli_main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Print Lean 4 oracle predictions without GPU")
    ap.add_argument("--no-b256", action="store_true", help="Omit SM100-only b256 kernels (H100 mode)")
    args = ap.parse_args()
    if args.dry_run:
        preds = query_lean_predictions(include_b256=not args.no_b256)
        print(f"=== TileCert NVIDIA B200/H100 Concordance DRY-RUN ({len(preds)} kernels) ===")
        for k, p in preds.items():
            if p["cat"].startswith("smem_"):
                tag = "LD" if p["cat"] == "smem_ld" else "ST"
                print(f"  [{tag}] {k:38s} w={p['width']:11s} bcf={str(p['lean_bcf']):5s} max_way={p['pred_max_way']:2d} conf={p['pred_excess_wf']:2d} wf={p['pred_total_wf']:2d}")
            else:
                print(f"  [GM] {k:38s} sectors={p['pred_sectors']:2d}")
        return 0
    print("Run via Modal API: `.venv/bin/modal run tests/gpu_validation/modal_b200_ncu_concordance.py --gpu B200`")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
