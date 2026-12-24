#!/usr/bin/env python3
"""
TileCert — Multi-SKU NVIDIA Silicon Calibration Suite via Modal (Zero-ctypes, C++ + NCU + ptxas):
  - A100 (sm_80, Ampere): 20-kernel NCU concordance + device attrs + ptxas ISA probes
  - A10G (sm_86, Ampere): 20-kernel NCU concordance + device attrs + ptxas ISA probes
  - L40S (sm_89, Ada):    20-kernel NCU concordance + device attrs + ptxas ISA probes
  - B200 (sm_100a, Blackwell): all 7 TMA swizzle Load+Store readback + device attrs + ptxas ISA probes
  - B300 (sm_103a, Blackwell Ultra): full 22-kernel NCU concordance + all 7 TMA Load+Store + device attrs + ptxas ISA probes

Usage:
  .venv/bin/modal run tests/gpu_validation/nvidia_multi_sku_calibration.py --skus A100,A10G,L40S,B200,B300
  python3 tests/gpu_validation/nvidia_multi_sku_calibration.py --local --sku RTX4070_LAPTOP
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")

CUDA_CONCORDANCE_SRC = r"""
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

// --- LOADS ---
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
    uint32_t off = (l < 16u) ? (l * 16u) : (l * 128u);
    uint32_t a, b;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(a), "=r"(b) : "r"(p) : "memory");
    out[l] = a ^ b;
}

// --- STORES ---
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
    uint32_t p = smem_u32_ptr(&smem[0]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b32_two_words_same_bank(uint32_t* out) {
    alignas(128) __shared__ uint32_t smem[2048];
    unsigned l = lane_id();
    uint32_t p = smem_u32_ptr(&smem[(l & 1u) * 32u]);
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(p), "r"(l) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b8_same_word_distinct_bytes(uint32_t* out) {
    alignas(128) __shared__ uint8_t smem[2048];
    unsigned l = lane_id();
    uint32_t p = smem_u32_ptr(&smem[l]);
    uint16_t val = (uint16_t)(l + 1u);
    asm volatile("st.shared.u8 [%0], %1;" :: "r"(p), "h"(val) : "memory");
    __syncthreads();
    if (l == 0u) out[0] = smem[0];
}

__global__ void smem_st_b16_same_word_distinct_halves(uint32_t* out) {
    alignas(128) __shared__ uint16_t smem[2048];
    unsigned l = lane_id();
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

#if defined(ENABLE_SM90_KERNELS)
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
#endif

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

// --- GLOBAL COALESCING ---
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

__global__ void gmem_misaligned_plus4_5sec(const uint32_t* in, uint32_t* out) {
    unsigned l = lane_id();
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(in + 1u + l));
    out[l] = v;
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
#if defined(ENABLE_SM90_KERNELS)
    smem_st_stmatrix_x4_sw343_clean<<<1, 32>>>(d_out32);
    smem_st_stmatrix_x1_inactive_garbage<<<1, 32>>>(d_out32);
#endif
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

DEVICE_INFO_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    int max_smem_sm = 0, max_smem_optin = 0, reserved = 0;
    cudaDeviceGetAttribute(&max_smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
    cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, 0);
    printf("{\"gpu_name\":\"%s\",\"compute_cap_major\":%d,\"compute_cap_minor\":%d,"
           "\"multiprocessor_count\":%d,\"l2_cache_bytes\":%d,\"warp_size\":%d,"
           "\"max_smem_per_sm\":%d,\"max_smem_per_block_optin\":%d,"
           "\"max_smem_per_block_default\":%zu,\"reserved_smem_per_block\":%d,"
           "\"cuda_driver_version\":%d,\"cuda_runtime_version\":%d}\n",
           p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize, p.warpSize,
           max_smem_sm, max_smem_optin, p.sharedMemPerBlock, reserved, drv, rt);
    return 0;
}
"""

TMA_PROBE_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    uint32_t addr;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(addr) : "l"(ptr));
    return addr;
}

__global__ void tma_load_2d(const __grid_constant__ CUtensorMap tmap, uint32_t* out) {
    __shared__ alignas(4096) uint8_t smem[1024];
    __shared__ alignas(8) uint64_t mbar;
    uint32_t tid = threadIdx.x;
    uint32_t s32 = smem_u32(smem);
    uint32_t m32 = smem_u32(&mbar);
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(m32) : "memory");
    }
    __syncthreads();
    if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 1024;" :: "r"(m32) : "memory");
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
            "[%0], [%1, {0, 0}], [%2];"
            :: "r"(s32), "l"(&tmap), "r"(m32) : "memory");
    }
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra L_WAIT;\n"
        "}\n" :: "r"(m32) : "memory");
    __syncthreads();
    out[tid] = reinterpret_cast<uint32_t*>(smem)[tid];
}

__global__ void tma_store_2d(const __grid_constant__ CUtensorMap tmap) {
    __shared__ alignas(4096) uint8_t smem[1024];
    uint32_t tid = threadIdx.x;
    reinterpret_cast<uint32_t*>(smem)[tid] = tid;
    __syncthreads();
    if (tid == 0) {
        uint32_t s32 = smem_u32(smem);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
            "[%0, {0, 0}], [%1];"
            :: "l"(&tmap), "r"(s32) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
}

static uint32_t swiz(int b, int m, int s, uint32_t x) {
    uint32_t mask = ((1u << b) - 1u) << (m + s);
    return x ^ ((x & mask) >> s);
}

int main(int argc, char** argv) {
    // Args: <load|store> <sid>
    int is_store = (argc > 1 && strcmp(argv[1], "store") == 0);
    int sid = (argc > 2) ? atoi(argv[2]) : 0;
    cuInit(0);

    uint32_t h_in[256], h_out[256];
    for (uint32_t i = 0; i < 256; ++i) { h_in[i] = i; h_out[i] = 0xdeadbeef; }
    uint32_t *d_gmem = nullptr, *d_out = nullptr;
    cudaMalloc(&d_gmem, 4096);
    cudaMalloc(&d_out, 1024);
    cudaMemcpy(d_gmem, h_in, 1024, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, 1024);

    uint32_t box_cols = (sid == 1) ? 8 : ((sid == 2) ? 16 : 32);
    uint32_t box_rows = 1024 / (box_cols * 4);
    cuuint64_t gdim[2] = {box_cols, box_rows};
    cuuint64_t gstr[1] = {box_cols * 4};
    cuuint32_t bdim[2] = {box_cols, box_rows};
    cuuint32_t estr[2] = {1, 1};

    CUtensorMap tmap{};
    CUresult rc_enc = cuTensorMapEncodeTiled(
        &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, d_gmem,
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        static_cast<CUtensorMapSwizzle>(sid),
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc_enc != CUDA_SUCCESS) {
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":%d}\n", sid, is_store ? "store" : "load", (int)rc_enc);
        return 0;
    }

    if (is_store) {
        cudaMemset(d_gmem, 0, 1024);
        tma_store_2d<<<1, 256>>>(tmap);
    } else {
        tma_load_2d<<<1, 256>>>(tmap, d_out);
    }
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":0,\"sync_rc\":%d,\"error\":\"%s\"}\n",
               sid, is_store ? "store" : "load", (int)err, cudaGetErrorName(err));
        return 0;
    }

    cudaMemcpy(h_out, is_store ? d_gmem : d_out, 1024, cudaMemcpyDeviceToHost);
    int m_std = 0, m_252 = 0, m_flip = 0, m_161 = 0, m_262 = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        if (is_store) {
            if (sid <= 3 && h_out[i] != swiz(sid, 4, 3, i * 4) / 4) ++m_std;
            if (h_out[i] != swiz(2, 5, 2, i * 4) / 4) ++m_252;
            if (h_out[i] != (swiz(2, 5, 2, i * 4) ^ ((((i * 4) >> 7) & 1u) << 3)) / 4) ++m_flip;
            if (h_out[i] != swiz(1, 6, 1, i * 4) / 4) ++m_161;
            if (h_out[i] != swiz(2, 6, 2, i * 4) / 4) ++m_262;
        } else {
            if (sid <= 3 && h_out[swiz(sid, 4, 3, i * 4) / 4] != i) ++m_std;
            if (h_out[swiz(2, 5, 2, i * 4) / 4] != i) ++m_252;
            if (h_out[(swiz(2, 5, 2, i * 4) ^ ((((i * 4) >> 7) & 1u) << 3)) / 4] != i) ++m_flip;
            if (h_out[swiz(1, 6, 1, i * 4) / 4] != i) ++m_161;
            if (h_out[swiz(2, 6, 2, i * 4) / 4] != i) ++m_262;
        }
    }
    if (sid <= 3)
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":0,\"sync_rc\":0,\"mismatches_std\":%d}\n", sid, is_store ? "store" : "load", m_std);
    else if (sid == 4)
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":0,\"sync_rc\":0,\"mismatches_S252\":%d}\n", sid, is_store ? "store" : "load", m_252);
    else if (sid == 5)
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":0,\"sync_rc\":0,\"mismatches_flip8b\":%d}\n", sid, is_store ? "store" : "load", m_flip);
    else
        printf("{\"sid\":%d,\"dir\":\"%s\",\"encode_rc\":0,\"sync_rc\":0,\"mismatches_S161\":%d,\"mismatches_S262\":%d}\n", sid, is_store ? "store" : "load", m_161, m_262);
    return 0;
}
"""


def _probe_ptxas(arch_flag: str) -> Dict[str, Any]:
    probes = {
        "ldmatrix_x4": ("8.0", ".shared .align 128 .b8 s[1024]; .reg .u64 %p64; .reg .u32 %p, %r<4>; mov.u64 %p64, s; cvt.u32.u64 %p, %p64; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0,%r1,%r2,%r3}, [%p];"),
        "stmatrix_x4": ("8.0", ".shared .align 128 .b8 s[1024]; .reg .u64 %p64; .reg .u32 %p, %r<4>; mov.u64 %p64, s; cvt.u32.u64 %p, %p64; stmatrix.sync.aligned.m8n8.x4.shared.b16 [%p], {%r0,%r1,%r2,%r3};"),
        "tma_2d": ("8.0", ".shared .align 128 .b8 s[1024]; .shared .align 8 .u64 m; .reg .u64 %p64, %m64, %t; .reg .u32 %p, %m; mov.u64 %p64, s; cvt.u32.u64 %p, %p64; mov.u64 %m64, m; cvt.u32.u64 %m, %m64; mov.u64 %t, 0; cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%p], [%t, {0,0}], [%m];"),
        "wgmma_fence": ("8.0", "wgmma.fence.sync.aligned;"),
        "tcgen05_alloc": ("8.8", ".shared .align 4 .u32 a; .reg .u64 %p64; .reg .u32 %p; mov.u64 %p64, a; cvt.u32.u64 %p, %p64; tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%p], 32;"),
        "ld_global_v8_u32_ptx88": ("8.8", ".reg .u64 %g; .reg .u32 %r<8>; mov.u64 %g, 0; ld.global.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%g];"),
        "ld_global_v4_b64_ptx88": ("8.8", ".reg .u64 %g; .reg .b64 %d<4>; mov.u64 %g, 0; ld.global.v4.b64 {%d0,%d1,%d2,%d3}, [%g];"),
        "ld_shared_v8_u32_ptx88": ("8.8", ".shared .align 128 .b8 s[1024]; .reg .u64 %p64; .reg .u32 %p, %r<8>; mov.u64 %p64, s; cvt.u32.u64 %p, %p64; ld.shared.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%p];"),
        "ld_shared_v4_b64_ptx88": ("8.8", ".shared .align 128 .b8 s[1024]; .reg .u64 %p64; .reg .u32 %p; .reg .b64 %d<4>; mov.u64 %p64, s; cvt.u32.u64 %p, %p64; ld.shared.v4.b64 {%d0,%d1,%d2,%d3}, [%p];"),
    }
    out: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (ver, body) in probes.items():
            ptx_path = os.path.join(tmp, f"{name}.ptx")
            with open(ptx_path, "w") as f:
                f.write(f".version {ver}\n.target {arch_flag}\n.address_size 64\n.visible .entry k() {{\n{body}\nret;\n}}\n")
            r = subprocess.run(["ptxas", f"-arch={arch_flag}", ptx_path, "-o", "/dev/null"], text=True, capture_output=True)
            if r.returncode == 0:
                out[name] = {"supported": True}
            else:
                out[name] = {"supported": False, "error": (r.stderr or r.stdout).strip()[:220]}
    return out


def _run_sku_full(arch_flag: str, enable_sm90: Optional[bool], run_tma: Optional[bool], run_ncu: bool) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Device properties
        dev_cu = os.path.join(tmp, "dev.cu")
        dev_bin = os.path.join(tmp, "dev")
        with open(dev_cu, "w") as f:
            f.write(DEVICE_INFO_SRC)
        rc_d = subprocess.run(["nvcc", "-O2", dev_cu, "-o", dev_bin], text=True, capture_output=True)
        if rc_d.returncode != 0:
            return {"error": f"dev_info nvcc failed: {rc_d.stderr}"}
        dev_out = subprocess.run([dev_bin], text=True, capture_output=True, check=True)
        device_info = json.loads(dev_out.stdout.strip())

        # Determine exact arch_flag if B300 (check actual CC!)
        cc = f"sm_{device_info['compute_cap_major']}{device_info['compute_cap_minor']}"
        eff_arch = arch_flag
        if eff_arch == "auto_blackwell":
            eff_arch = f"{cc}a"
        is_sm90 = device_info["compute_cap_major"] >= 9
        if eff_arch == "auto":
            eff_arch = f"{cc}a" if is_sm90 else cc
        # None = decide from the card (local mode)
        if enable_sm90 is None:
            enable_sm90 = is_sm90
        if run_tma is None:
            run_tma = is_sm90

        # 2. ptxas ISA probes (safe subprocesses)
        isa_probes = _probe_ptxas(eff_arch)

        # 3. NCU concordance suite
        ncu_block: Dict[str, Any] = {}
        if run_ncu:
            cu_path = os.path.join(tmp, "concordance.cu")
            bin_path = os.path.join(tmp, "concordance")
            with open(cu_path, "w") as f:
                f.write(CUDA_CONCORDANCE_SRC)
            cmd = ["nvcc", "-O2", f"-arch={eff_arch}", cu_path, "-o", bin_path]
            if enable_sm90:
                cmd.insert(2, "-DENABLE_SM90_KERNELS")
            c = subprocess.run(cmd, text=True, capture_output=True)
            if c.returncode != 0:
                ncu_block = {"error": f"nvcc failed ({eff_arch}): {c.stderr[:400]}"}
            else:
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
                    ncu_block = {"error": f"ncu failed (rc={ncu.returncode}): {ncu.stderr[:400]}\n{ncu.stdout[:400]}"}
                else:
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
                    ncu_block = {"arch_flag": eff_arch, "ncu": results}

        # 4. TMA all-7-modes probe (each mode + direction in an isolated subprocess!)
        tma_results: List[Dict[str, Any]] = []
        if run_tma:
            tma_cu = os.path.join(tmp, "tma_probe.cu")
            tma_bin = os.path.join(tmp, "tma_probe")
            with open(tma_cu, "w") as f:
                f.write(TMA_PROBE_SRC)
            ct = subprocess.run(["nvcc", "-O2", f"-arch={eff_arch}", tma_cu, "-lcuda", "-o", tma_bin], text=True, capture_output=True)
            if ct.returncode != 0:
                tma_results = [{"error": f"tma nvcc failed ({eff_arch}): {ct.stderr[:400]}"}]
            else:
                for sid in range(7):
                    for direction in ("store", "load"):
                        rt = subprocess.run([tma_bin, direction, str(sid)], text=True, capture_output=True, timeout=30)
                        if rt.returncode == 0 and rt.stdout.strip():
                            tma_results.append(json.loads(rt.stdout.strip().splitlines()[-1]))
                        else:
                            tma_results.append({"sid": sid, "dir": direction, "rc": rt.returncode, "stderr": rt.stderr[:200]})

        return {
            "eff_arch": eff_arch,
            "device": device_info,
            "isa_probes": isa_probes,
            "ncu_suite": ncu_block,
            "tma_modes": tma_results,
        }


# Modal entrypoints (lazy-imported so `--local` works even without modal)
try:
    import modal

    app = modal.App("tilecert-nvidia-multi-sku-calibration")
    cuda_image = modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")

    @app.function(image=cuda_image, gpu="A100", timeout=600)
    def calibrate_a100() -> dict:
        return _run_sku_full("sm_80", enable_sm90=False, run_tma=False, run_ncu=True)

    @app.function(image=cuda_image, gpu="A10G", timeout=600)
    def calibrate_a10g() -> dict:
        return _run_sku_full("sm_86", enable_sm90=False, run_tma=False, run_ncu=True)

    @app.function(image=cuda_image, gpu="L40S", timeout=600)
    def calibrate_l40s() -> dict:
        return _run_sku_full("sm_89", enable_sm90=False, run_tma=False, run_ncu=True)

    @app.function(image=cuda_image, gpu="B200", timeout=600)
    def calibrate_b200() -> dict:
        return _run_sku_full("sm_100a", enable_sm90=True, run_tma=True, run_ncu=False)

    @app.function(image=cuda_image, gpu="B300", timeout=600)
    def calibrate_b300() -> dict:
        return _run_sku_full("auto_blackwell", enable_sm90=True, run_tma=True, run_ncu=True)

    @app.local_entrypoint()
    def main(skus: str = "A100,A10G,L40S,B200,B300"):
        fn_map = {
            "A100": (calibrate_a100, False),
            "A10G": (calibrate_a10g, False),
            "L40S": (calibrate_l40s, False),
            "B200": (calibrate_b200, True),
            "B300": (calibrate_b300, True),
        }
        selected = [s.strip().upper() for s in skus.split(",") if s.strip()]
        handles = {}
        for s in selected:
            fn, _ = fn_map[s]
            print(f"Spawning Modal calibration for {s}...")
            handles[s] = fn.spawn()

        def results():
            for s in selected:
                _, is_sm90 = fn_map[s]
                print(f"\n================ {s} ================")
                try:
                    raw = handles[s].get()
                except Exception as e:
                    print(f"FAILED {s}: {e}")
                    continue
                yield s, is_sm90, raw

        _report(results())
except ImportError:
    pass


def _swizzle(B: int, M: int, S: int, x: int) -> int:
    bit_msk = (1 << B) - 1
    yyy_msk = bit_msk << (M + S)
    return x ^ ((x & yyy_msk) >> S)


def _lean_predictions(include_sm90: bool) -> Dict[str, Dict[str, Any]]:
    full32 = (1 << 32) - 1
    specs: List[Dict[str, Any]] = [
        {"name": "smem_ld_b32_linear_clean", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32, "addrs": [l * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b32_broadcast_clean", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32, "addrs": [(l >> 2) * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b32_stride32_32way", "cat": "smem_ld", "w": "b32", "kind": "load", "mask": full32, "addrs": [l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_b128_sw343_clean", "cat": "smem_ld", "w": "b128", "kind": "load", "mask": full32, "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
        {"name": "smem_ld_b128_sw252_sm100_clean", "cat": "smem_ld", "w": "b128", "kind": "load", "mask": full32, "addrs": [_swizzle(2, 5, 2, ((l & 3) * 128) + ((l & 4) * 4) + ((l & 24) * 64)) for l in range(32)], "base_wf": 4},
        {"name": "smem_ld_ldmatrix_x1_inactive_garbage", "cat": "smem_ld", "w": "ldmatrix_x1", "kind": "load", "mask": full32, "addrs": [l * 16 if l < 8 else l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_ld_ldmatrix_x2_inactive_garbage", "cat": "smem_ld", "w": "ldmatrix_x2", "kind": "load", "mask": full32, "addrs": [l * 16 if l < 16 else l * 128 for l in range(32)], "base_wf": 2},
        {"name": "smem_st_b32_linear_clean", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32, "addrs": [l * 4 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_stride32_32way", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32, "addrs": [l * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_same_word", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32, "addrs": [0 for _ in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_two_words_same_bank", "cat": "smem_st", "w": "b32", "kind": "store", "mask": full32, "addrs": [(l & 1) * 128 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b8_same_word_distinct_bytes", "cat": "smem_st", "w": "b8", "kind": "store", "mask": full32, "addrs": [l for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b16_same_word_distinct_halves", "cat": "smem_st", "w": "b16", "kind": "store", "mask": full32, "addrs": [l * 2 for l in range(32)], "base_wf": 1},
        {"name": "smem_st_b32_pred_lane0_clean", "cat": "smem_st", "w": "b32", "kind": "store", "mask": 1, "addrs": [0 for _ in range(32)], "base_wf": 1},
        {"name": "smem_st_b128_sw343_clean", "cat": "smem_st", "w": "b128", "kind": "store", "mask": full32, "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
        {"name": "smem_st_b128_noswizzle_conflict", "cat": "smem_st", "w": "b128", "kind": "store", "mask": full32, "addrs": [l * 128 for l in range(32)], "base_wf": 4},
    ]
    if include_sm90:
        specs.extend([
            {"name": "smem_st_stmatrix_x4_sw343_clean", "cat": "smem_st", "w": "ldmatrix_x4", "kind": "store", "mask": full32, "addrs": [_swizzle(3, 4, 3, l * 128) for l in range(32)], "base_wf": 4},
            {"name": "smem_st_stmatrix_x1_inactive_garbage", "cat": "smem_st", "w": "ldmatrix_x1", "kind": "store", "mask": full32, "addrs": [l * 16 if l < 8 else l * 128 for l in range(32)], "base_wf": 1},
        ])
    gmem = [
        {"name": "gmem_coalesced_u32_4sec", "cat": "gmem", "sectors": 4},
        {"name": "gmem_coalesced_u128_16sec", "cat": "gmem", "sectors": 16},
        {"name": "gmem_misaligned_plus4_5sec", "cat": "gmem", "sectors": 5},
        {"name": "gmem_stride8_u32_32sec", "cat": "gmem", "sectors": 32},
    ]
    lines = [
        f"bankcheck_masked\t{s['w']}\t{s['kind']}\t{s['mask']}\t" + ",".join(str(a) for a in s["addrs"])
        for s in specs
    ]
    r = subprocess.run([LEAN_ORACLE, "batch"], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
    out_lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
    preds: Dict[str, Dict[str, Any]] = {}
    for s, ln in zip(specs, out_lines):
        bcf, mw, ex = [int(x) for x in ln.split(",")]
        preds[s["name"]] = {
            "cat": s["cat"], "width": s["w"], "kind": s["kind"],
            "lean_bcf": (bcf == 1), "pred_max_way": mw,
            "pred_excess_wf": ex, "pred_total_wf": s["base_wf"] + ex,
        }
    for s in gmem:
        preds[s["name"]] = {"cat": "gmem", "pred_sectors": s["sectors"]}
    return preds


def _report(results) -> None:
    for s, is_sm90, raw in results:
        if "error" in raw:
            print(f"ERROR {s}: {raw['error']}")
            continue

        dev = raw["device"]
        print(f"GPU: {dev.get('gpu_name')} cc={dev.get('compute_cap_major')}.{dev.get('compute_cap_minor')} "
              f"arch={raw['eff_arch']} SMs={dev.get('multiprocessor_count')} "
              f"SMEM/SM={dev.get('max_smem_per_sm')}B optin={dev.get('max_smem_per_block_optin')}B")
        print("ISA probes (ptxas):")
        for k, v in raw["isa_probes"].items():
            print(f"  {k:26s}: {'YES' if v.get('supported') else 'NO (' + str(v.get('error','')).splitlines()[0][:100] + ')'}")
        if raw["tma_modes"]:
            print("TMA modes:")
            for tm in raw["tma_modes"]:
                print(f"  {tm}")

        ncu_block = raw.get("ncu_suite") or {}
        rows_out = []
        exact = total = 0
        if "ncu" in ncu_block:
            preds = _lean_predictions(include_sm90=is_sm90)
            res = ncu_block["ncu"]
            for kname, pred in preds.items():
                m = res.get(kname, {})
                cat = pred["cat"]
                total += 1
                if cat == "smem_ld":
                    got_c = int(round(m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", -1)))
                    got_w = int(round(m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", -1)))
                    e_ok = (pred["pred_excess_wf"] == got_c) and (pred["pred_total_wf"] == got_w)
                    exact += int(e_ok)
                    if not e_ok:
                        print(f"  DIFF [LD] {kname}: Lean=({pred['pred_excess_wf']},{pred['pred_total_wf']}) NCU=({got_c},{got_w})")
                    rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_conf": got_c, "ncu_wf": got_w, "exact_ok": e_ok})
                elif cat == "smem_st":
                    got_c = int(round(m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", -1)))
                    got_w = int(round(m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum", -1)))
                    e_ok = (pred["pred_excess_wf"] == got_c) and (pred["pred_total_wf"] == got_w)
                    exact += int(e_ok)
                    if not e_ok:
                        print(f"  DIFF [ST] {kname}: Lean=({pred['pred_excess_wf']},{pred['pred_total_wf']}) NCU=({got_c},{got_w})")
                    rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_conf": got_c, "ncu_wf": got_w, "exact_ok": e_ok})
                else:
                    got_s = int(round(m.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", -1)))
                    e_ok = (pred["pred_sectors"] == got_s)
                    exact += int(e_ok)
                    if not e_ok:
                        print(f"  DIFF [GM] {kname}: Lean={pred['pred_sectors']} NCU={got_s}")
                    rows_out.append({"kernel": kname, "cat": cat, "pred": pred, "ncu_sectors": got_s, "exact_ok": e_ok})
            print(f"NCU CONCORDANCE ({s}): {exact}/{total} EXACT")
        elif "error" in ncu_block:
            print(f"NCU ERROR ({s}): {ncu_block['error']}")

        out_path = os.path.join(os.path.dirname(__file__), "captures", f"{s.lower()}.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        payload = {
            "sku": s,
            "eff_arch": raw["eff_arch"],
            "device": dev,
            "isa_probes": raw["isa_probes"],
            "tma_modes": raw["tma_modes"],
            "ncu_exact": exact,
            "ncu_total": total,
            "ncu_rows": rows_out,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved -> {out_path}")


def cli_main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="Run the suite on this machine's NVIDIA GPU instead of Modal")
    ap.add_argument("--sku", default="LOCAL", help="Capture name for --local (written to captures/<sku>.json, file name lowercased)")
    args = ap.parse_args()
    if args.local:
        sku = args.sku.strip().upper()
        print(f"\n================ {sku} ================")
        raw = _run_sku_full("auto", enable_sm90=None, run_tma=None, run_ncu=True)
        is_sm90 = raw.get("device", {}).get("compute_cap_major", 0) >= 9
        _report([(sku, is_sm90, raw)])
        return 0
    print("Run via Modal API: `.venv/bin/modal run tests/gpu_validation/nvidia_multi_sku_calibration.py --skus L40S`")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
