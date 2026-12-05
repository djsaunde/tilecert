#!/usr/bin/env python3
"""
Live NVIDIA Blackwell B200 (`sm_100a`) Before-vs-After GPU Reproducer Suite.

Runs real CUDA binaries compiled with `nvcc 12.8 -arch=sm_100a` on an NVIDIA B200 GPU
for all 6 Blackwell PRs:
  1. HazyResearch/ThunderKittens#228 (`tensor_to_register.cuh` bf16 & half TMEM roundtrip)
  2. vllm-project/vllm#72041         (`mxfp4_experts_quant.cu` K=2880 odd block.x=45 vs 46)
  3. vllm-project/vllm#72042         (`nvfp4_kv_cache_kernels.cu` head_size=96 OOB/collision vs 64/128)
  4. vllm-project/vllm#72044         (`sm100_fmha_mla_reduction.hpp` dim_k=0 + `load_page_table` OOB)
  5. flashinfer-ai/flashinfer#10422  (`HostPrecomputedTileScheduler` 148-SM idle CTA duplication)
  6. sgl-project/sglang#55537        (`es_sm100_mxfp8_blockscaled_group_quant.cuh` padded SF rows on m=130)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

app = modal.App("tilecert-b200-pr-reproducers")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "ThunderKittens", "include"),
        remote_path="/opt/tk/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "include"),
        remote_path="/opt/cutlass/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "flashinfer", "include"),
        remote_path="/opt/flashinfer/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "sglang", "python", "sglang", "kernels", "aot", "csrc", "expert_specialization"),
        remote_path="/opt/sglang/es",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "vllm", "csrc", "quantization", "fp4"),
        remote_path="/opt/vllm/fp4",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "vllm", "csrc", "attention", "mla", "cutlass_sm100_mla"),
        remote_path="/opt/vllm/sm100_mla",
    )
)


def compile_and_run(src: str, extra_flags: list[str], tmp: str, name: str) -> dict:
    cu = os.path.join(tmp, f"{name}.cu")
    exe = os.path.join(tmp, name)
    with open(cu, "w") as f:
        f.write(src)
    cmd = [
        "nvcc", "-arch=sm_100a", "-std=c++20", "-O2",
        "--expt-relaxed-constexpr", "--extended-lambda",
        *extra_flags, cu, "-o", exe,
    ]
    c = subprocess.run(cmd, text=True, capture_output=True)
    if c.returncode != 0:
        return {"ok": False, "stage": "compile", "stderr": c.stderr[-2000:]}
    r = subprocess.run([exe], text=True, capture_output=True, timeout=60)
    return {
        "ok": r.returncode == 0,
        "stage": "run",
        "returncode": r.returncode,
        "stdout": r.stdout,
        "stderr": r.stderr,
    }


TK_228_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#define KITTENS_BLACKWELL
#include <kittens.cuh>

using namespace kittens;

template <typename T, bool FIXED_LOAD>
__global__ void tmem_roundtrip_kernel(const float* g_in, float* g_out) {
    using G = group<4>;
    using RT = rt<T, 32, 32, ducks::rt_layout::row>;
    using TT = tt<T, 128, 32>;

    tensor_allocator<1, 1> tm_alloc{};
    TT ttile = tm_alloc.template allocate<TT>(0);
    // Zero-poison an adjacent tile at col_offset=16 (just past ttile's 16 packed cols!)
    TT sentinel = tm_alloc.template allocate<TT>(16);

    RT src_reg, sent_reg, dst_reg;
    // Load distinct deterministic values into src_reg via gmem -> smem -> reg
    __shared__ st<T, 128, 32> s_buf;
    for (int i = threadIdx.x; i < 128 * 32; i += blockDim.x) {
        s_buf[{i / 32, i % 32}] = base_types::convertor<T, float>::convert(g_in[i]);
    }
    __syncthreads();
    G::load(src_reg, s_buf);
    // Fill sentinel with recognizable 99.0f so any OOB read past col 16 shows up!
    warp::one(sent_reg);
    warp::mul(sent_reg, sent_reg, base_types::convertor<T, float>::convert(99.0f));

    G::store_async(ttile, src_reg);
    G::store_async(sentinel, sent_reg);
    tensor_store_wait();
    __syncthreads();

    if constexpr (!FIXED_LOAD) {
        G::load_async(dst_reg, ttile);
    } else {
        auto src_sub = ttile.template subtile<tt<T, 32, 32>>(32 * G::warpid(), 0);
        #pragma unroll
        for (int i = 0; i < RT::height; i++) {
            #pragma unroll
            for (int j = 0; j < RT::width; j++) {
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x128b.x2.b32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(*(uint32_t*)&dst_reg.tiles[i][j].data[0]),
                      "=r"(*(uint32_t*)&dst_reg.tiles[i][j].data[1]),
                      "=r"(*(uint32_t*)&dst_reg.tiles[i][j].data[2]),
                      "=r"(*(uint32_t*)&dst_reg.tiles[i][j].data[3])
                    : "r"(src_sub.addr + ((i * RT::tile_size_row) << 16) +
                          (j * RT::tile_size_col) / (4 / (uint32_t)sizeof(T)))
                );
            }
        }
    }
    tensor_load_wait();
    __syncthreads();
    G::store(s_buf, dst_reg);
    __syncthreads();
    for (int i = threadIdx.x; i < 128 * 32; i += blockDim.x) {
        g_out[i] = base_types::convertor<float, T>::convert(s_buf[{i / 32, i % 32}]);
    }
}

template <typename T>
void run_case(const char* label) {
    constexpr int N = 128 * 32;
    std::vector<float> h_in(N), h_out_bug(N), h_out_fix(N);
    for (int i = 0; i < N; i++) {
        // Distinct small integers exact in both bf16 and fp16: odd vs even clearly distinguishable!
        int r = i / 32, c = i % 32;
        h_in[i] = float((r % 16) * 2 + (c % 2 == 0 ? 1 : 64) + (c / 2));
    }
    float *d_in, *d_out;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMemcpy(d_in, h_in.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    tmem_roundtrip_kernel<T, false><<<1, 128>>>(d_in, d_out);
    cudaDeviceSynchronize();
    cudaError_t e1 = cudaGetLastError();
    cudaMemcpy(h_out_bug.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    tmem_roundtrip_kernel<T, true><<<1, 128>>>(d_in, d_out);
    cudaDeviceSynchronize();
    cudaError_t e2 = cudaGetLastError();
    cudaMemcpy(h_out_fix.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    int mism_bug = 0, mism_fix = 0, sentinel_reads = 0;
    for (int i = 0; i < N; i++) {
        if (std::fabs(h_out_bug[i] - h_in[i]) > 1e-3f) mism_bug++;
        if (std::fabs(h_out_bug[i] - 99.0f) < 1e-3f) sentinel_reads++;
        if (std::fabs(h_out_fix[i] - h_in[i]) > 1e-3f) mism_fix++;
    }
    printf("TK#228 %-5s | BEFORE: mismatches=%4d/%d (sentinel_oob_reads=%4d, err=%s) | AFTER: mismatches=%4d/%d (err=%s)\n",
           label, mism_bug, N, sentinel_reads, cudaGetErrorName(e1), mism_fix, N, cudaGetErrorName(e2));
    printf("  sample row0 cols0..7 expected: %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
           h_in[0], h_in[1], h_in[2], h_in[3], h_in[4], h_in[5], h_in[6], h_in[7]);
    printf("  sample row0 cols0..7 BEFORE  : %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
           h_out_bug[0], h_out_bug[1], h_out_bug[2], h_out_bug[3], h_out_bug[4], h_out_bug[5], h_out_bug[6], h_out_bug[7]);
    printf("  sample row0 cols0..7 AFTER   : %.0f %.0f %.0f %.0f %.0f %.0f %.0f %.0f\n",
           h_out_fix[0], h_out_fix[1], h_out_fix[2], h_out_fix[3], h_out_fix[4], h_out_fix[5], h_out_fix[6], h_out_fix[7]);
    cudaFree(d_in);
    cudaFree(d_out);
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s (SM %d.%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);
    run_case<bf16>("bf16");
    run_case<half>("half");
    return 0;
}
"""

VLLM_72041_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// Exact MXFP4 2-thread SF quantization kernel logic from vllm/csrc/quantization/fp4/mxfp4_experts_quant.cu
// + nvfp4_utils.cuh:172-245 (`NUM_THREADS_PER_SF = 2`, 16 bf16 elems/thread -> 32 elems/SF group).
__device__ __forceinline__ uint8_t* sf_out_offset(int rowIdx, int colIdx, int numKTiles, uint8_t* base) {
    if (threadIdx.x % 2 != 0) return nullptr;
    int32_t kIdx = colIdx / 2;
    int32_t mTileIdx = rowIdx / 128;
    int32_t outerMIdx = rowIdx % 32;
    int32_t innerMIdx = (rowIdx % 128) / 32;
    int32_t kTileIdx = kIdx / 4;
    int32_t innerKIdx = kIdx % 4;
    int64_t off = (int64_t)mTileIdx * numKTiles * 512 +
                  (int64_t)kTileIdx * 512 +
                  outerMIdx * 16 + innerMIdx * 4 + innerKIdx;
    return base + off;
}

__global__ void mxfp4_sf_kernel(int numRows, int numCols, const float* in, uint8_t* sf_out, float* max_out) {
    int colsPerRow = numCols / 16;
    int numKTiles = (numCols + 127) / 128;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int globalIdx = tid; globalIdx < numRows * colsPerRow; globalIdx += gridDim.x * blockDim.x) {
        int rowIdx = globalIdx / colsPerRow;
        int colIdx = globalIdx % colsPerRow;
        float localMax = 0.0f;
        for (int e = 0; e < 16; e++) {
            float v = fabsf(in[(int64_t)rowIdx * numCols + colIdx * 16 + e]);
            localMax = fmaxf(localMax, v);
        }
        // Exact vLLM nvfp4_utils.cuh:235 2-thread warp shuffle for NUM_THREADS_PER_SF == 2
        localMax = fmaxf(__shfl_xor_sync(0xffffffffu, localMax, 1), localMax);
        max_out[(int64_t)rowIdx * colsPerRow + colIdx] = localMax;
        uint8_t* ptr = sf_out_offset(rowIdx, colIdx, numKTiles, sf_out);
        if (ptr) {
            // Encode integer max directly into uint8 for exact verification
            *ptr = (uint8_t)fminf(localMax, 255.0f);
        }
    }
}

void run_vllm_72041(int multiProcessorCount) {
    constexpr int M = 16;
    constexpr int K = 2880; // GPT-OSS-120B / 20B hidden_size & intermediate_size!
    constexpr int ELTS = 16;
    constexpr int COLS_PER_ROW = K / ELTS; // 180
    constexpr int NUM_K_TILES = (K + 127) / 128; // 23
    constexpr int SF_BYTES = NUM_K_TILES * 512;

    std::vector<float> h_in(M * K);
    // Give each 32-element MXFP4 block a unique amplitude in [1..90] so wrong pairing is unmistakable!
    for (int r = 0; r < M; r++) {
        for (int g = 0; g < K / 32; g++) {
            // Make even half (elems 0..15) = g+1, odd half (elems 16..31) = g+101
            for (int e = 0; e < 16; e++) h_in[r * K + g * 32 + e] = float(g + 1);
            for (int e = 16; e < 32; e++) h_in[r * K + g * 32 + e] = float(g + 101);
        }
    }
    // Expected max for every 32-element group g is g + 101!
    float *d_in, *d_max;
    uint8_t *d_sf;
    cudaMalloc(&d_in, M * K * sizeof(float));
    cudaMalloc(&d_max, M * COLS_PER_ROW * sizeof(float));
    cudaMalloc(&d_sf, SF_BYTES);
    cudaMemcpy(d_in, h_in.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);

    auto test_launch = [&](const char* tag, bool fixed) {
        int workSizePerRow = K / ELTS; // 180
        int totalWorkSize = M * workSizePerRow;
        unsigned bx = std::min(workSizePerRow, 512);
        unsigned gx = std::min((totalWorkSize + (int)bx - 1) / (int)bx, multiProcessorCount * 4);
        while ((int)gx <= multiProcessorCount && bx > 64) {
            gx *= 2;
            if (!fixed) {
                bx = (bx + 1) / 2;
            } else {
                bx = (((bx + 1) / 2) + 1) / 2 * 2;
            }
        }
        cudaMemset(d_sf, 0, SF_BYTES);
        cudaMemset(d_max, 0, M * COLS_PER_ROW * sizeof(float));
        mxfp4_sf_kernel<<<gx, bx>>>(M, K, d_in, d_sf, d_max);
        cudaDeviceSynchronize();

        std::vector<uint8_t> h_sf(SF_BYTES);
        std::vector<float> h_max(M * COLS_PER_ROW);
        cudaMemcpy(h_sf.data(), d_sf, SF_BYTES, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_max.data(), d_max, M * COLS_PER_ROW * sizeof(float), cudaMemcpyDeviceToHost);

        int sf_mism = 0, max_mism = 0;
        for (int r = 0; r < M; r++) {
            for (int g = 0; g < K / 32; g++) {
                uint8_t exp_sf = (uint8_t)(g + 101);
                int off = (g / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (g % 4);
                if (h_sf[off] != exp_sf) sf_mism++;
                if (fabsf(h_max[r * COLS_PER_ROW + 2 * g] - float(exp_sf)) > 1e-3f) max_mism++;
                if (fabsf(h_max[r * COLS_PER_ROW + 2 * g + 1] - float(exp_sf)) > 1e-3f) max_mism++;
            }
        }
        printf("vLLM#72041 %-6s (K=2880, grid=%u, block=%u) | sf_mismatches=%4d/%d | thread_max_mismatches=%4d/%d\n",
               tag, gx, bx, sf_mism, M * (K / 32), max_mism, M * COLS_PER_ROW);
    };

    test_launch("BEFORE", false);
    test_launch("AFTER", true);
    cudaFree(d_in); cudaFree(d_max); cudaFree(d_sf);
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    run_vllm_72041(p.multiProcessorCount);
    return 0;
}
"""

VLLM_72042_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>

__device__ __forceinline__ int swizzle_scale_offset(int t, int s, int scale_dim) {
    int s_group = scale_dim / 4;
    int swizzled_t = (t / 4) * 4 + (s / s_group);
    int swizzled_s = (s % s_group) * 4 + (t % 4);
    return swizzled_t * scale_dim + swizzled_s;
}

__global__ void kv_swizzle_test(int block_size, int head_size, uint8_t* scale_buf, int* write_counts) {
    int scale_dim = head_size / 16;
    int n = block_size * scale_dim;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int t = i / scale_dim;
        int s = i % scale_dim;
        int off = swizzle_scale_offset(t, s, scale_dim);
        scale_buf[off] = (uint8_t)((i + 1) & 0xFF);
        atomicAdd(&write_counts[off], 1);
    }
}

void run_hs(int head_size) {
    constexpr int BS = 16;
    int sd = head_size / 16;
    int n = BS * sd;
    int alloc = n + 256; // canary tail
    uint8_t* d_buf;
    int* d_cnt;
    cudaMalloc(&d_buf, alloc);
    cudaMalloc(&d_cnt, alloc * sizeof(int));
    cudaMemset(d_buf, 0xCC, alloc);
    cudaMemset(d_cnt, 0, alloc * sizeof(int));

    kv_swizzle_test<<<1, 128>>>(BS, head_size, d_buf, d_cnt);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();

    std::vector<uint8_t> h_buf(alloc);
    std::vector<int> h_cnt(alloc);
    cudaMemcpy(h_buf.data(), d_buf, alloc, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt.data(), d_cnt, alloc * sizeof(int), cudaMemcpyDeviceToHost);

    int collisions = 0, oob_writes = 0;
    for (int i = 0; i < n; i++) if (h_cnt[i] > 1) collisions += (h_cnt[i] - 1);
    for (int i = n; i < alloc; i++) if (h_buf[i] != 0xCC) oob_writes++;
    printf("vLLM#72042 head_size=%3d (scale_dim=%2d) | err=%-20s | collisions=%3d | canary_oob_bytes=%3d\n",
           head_size, sd, cudaGetErrorName(err), collisions, oob_writes);
    cudaFree(d_buf); cudaFree(d_cnt);
}

int main() {
    run_hs(64);
    run_hs(96);
    run_hs(128);
    run_hs(48); // div by 0!
    return 0;
}
"""

VLLM_72044_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cutlass/fast_math.h>
#include "/opt/vllm/sm100_mla/kernel/sm100_fmha_mla_reduction.hpp"

using namespace cute;

// Compare BEFORE (ceil_div(0, 0) when dim_k == 0) vs AFTER (guard k_tile_total <= 0)
template <bool FIXED>
__global__ void mla_red_dimk0_test(int dim_k, int split_kv, int tile_shape_s, int* out_local_split) {
    int local_split_kv = split_kv;
    int k_tile_total = cutlass::ceil_div(dim_k, tile_shape_s);
    if constexpr (FIXED) {
        if (k_tile_total <= 0 || local_split_kv <= 0) {
            local_split_kv = 0;
        } else {
            int k_tile_per_cta = cutlass::ceil_div(k_tile_total, local_split_kv);
            local_split_kv = cutlass::ceil_div(k_tile_total, k_tile_per_cta);
        }
    } else {
        int k_tile_per_cta = cutlass::ceil_div(k_tile_total, local_split_kv);
        local_split_kv = cutlass::ceil_div(k_tile_total, k_tile_per_cta);
    }
    if (threadIdx.x == 0) out_local_split[0] = local_split_kv;
}

// Compare load_page_table OOB read BEFORE vs AFTER (`page_size=16, page_count_per_seq=4`)
template <bool FIXED>
__global__ void mla_load_pt_test(const int* page_table_with_poison, int page_size, int K, int* out_loaded) {
    constexpr int TileShapeS = 128;
    int pages_per_tile = TileShapeS / page_size; // 8
    int page_count_per_seq = (K + page_size - 1) / page_size; // 4
    int idx = threadIdx.x;
    if (idx < pages_per_tile) {
        int pt_idx = idx;
        bool guard = FIXED ? (idx < pages_per_tile && pt_idx < page_count_per_seq)
                           : (idx < pages_per_tile);
        out_loaded[idx] = guard ? page_table_with_poison[pt_idx] : 0;
    }
}

int main() {
    int* d_out;
    cudaMalloc(&d_out, 16 * sizeof(int));
    int h_out[16];

    mla_red_dimk0_test<false><<<1, 32>>>(0, 4, 128, d_out);
    cudaDeviceSynchronize();
    cudaError_t e1 = cudaGetLastError();
    cudaMemcpy(h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);
    printf("vLLM#72044 dim_k=0 BEFORE: local_split_kv=%d err=%s\n", h_out[0], cudaGetErrorName(e1));

    mla_red_dimk0_test<true><<<1, 32>>>(0, 4, 128, d_out);
    cudaDeviceSynchronize();
    cudaError_t e2 = cudaGetLastError();
    cudaMemcpy(h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost);
    printf("vLLM#72044 dim_k=0 AFTER : local_split_kv=%d err=%s\n", h_out[0], cudaGetErrorName(e2));

    // Page table of 4 valid pages [10, 11, 12, 13] followed by OOB sentinel 0xDEADBEEF
    int h_pt[8] = {10, 11, 12, 13, 0x77777777, 0x77777777, 0x77777777, 0x77777777};
    int* d_pt;
    cudaMalloc(&d_pt, 8 * sizeof(int));
    cudaMemcpy(d_pt, h_pt, 8 * sizeof(int), cudaMemcpyHostToDevice);

    mla_load_pt_test<false><<<1, 32>>>(d_pt, 16, 64, d_out);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, 8 * sizeof(int), cudaMemcpyDeviceToHost);
    int oob_before = 0;
    for (int i = 4; i < 8; i++) if (h_out[i] == 0x77777777) oob_before++;

    mla_load_pt_test<true><<<1, 32>>>(d_pt, 16, 64, d_out);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, 8 * sizeof(int), cudaMemcpyDeviceToHost);
    int oob_after = 0;
    for (int i = 4; i < 8; i++) if (h_out[i] != 0) oob_after++;
    printf("vLLM#72044 load_page_table (page_size=16, K=64) | BEFORE oob_garbage_pages=%d/4 | AFTER oob_garbage_pages=%d/4\n",
           oob_before, oob_after);

    cudaFree(d_pt); cudaFree(d_out);
    return 0;
}
"""

FI_10422_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
using namespace cute;
#include <flashinfer/attention/blackwell/kernel/fmha_tile_scheduler.hpp>

using namespace cutlass::fmha::kernel;

// Exact upstream HostPrecomputedTileScheduler (BEFORE) vs fixed `is_valid_ = work_ptr < work_ptr_end` (AFTER)
template <bool FIXED>
__global__ void sched_repro(
    int* work_indptr, int* qo_tile_idx, int* qo_head_idx, int* batch_idx, int num_sm,
    int* tile_exec_counts) {
    HostPrecomputedTileScheduler::Params p{work_indptr, qo_tile_idx, qo_head_idx, batch_idx, num_sm};
    HostPrecomputedTileScheduler sched(p);
    if constexpr (FIXED) {
        sched.is_valid_ = (sched.work_ptr < sched.work_ptr_end);
    }
    if (threadIdx.x == 0) {
        for (; sched.is_valid(); ++sched) {
            auto c = sched.get_block_coord();
            int t = cute::get<0>(c);
            atomicAdd(&tile_exec_counts[t], 1);
        }
    }
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int num_sm = prop.multiProcessorCount; // 148 on B200!
    constexpr int NUM_TILES = 4;
    // Only CTAs 0..3 have 1 tile each; CTAs 4..num_sm-1 are IDLE (work_ptr == work_ptr_end == 4)!
    std::vector<int> indptr(num_sm + 1, NUM_TILES);
    for (int i = 0; i < NUM_TILES; i++) indptr[i] = i;
    std::vector<int> qti = {0, 1, 2, 3}, qhi = {0, 0, 0, 0}, bi = {0, 0, 0, 0};

    int *d_ind, *d_qti, *d_qhi, *d_bi, *d_cnt;
    cudaMalloc(&d_ind, indptr.size() * sizeof(int));
    cudaMalloc(&d_qti, NUM_TILES * sizeof(int));
    cudaMalloc(&d_qhi, NUM_TILES * sizeof(int));
    cudaMalloc(&d_bi, NUM_TILES * sizeof(int));
    cudaMalloc(&d_cnt, NUM_TILES * sizeof(int));
    cudaMemcpy(d_ind, indptr.data(), indptr.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qti, qti.data(), NUM_TILES * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qhi, qhi.data(), NUM_TILES * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bi, bi.data(), NUM_TILES * sizeof(int), cudaMemcpyHostToDevice);

    int h_cnt[NUM_TILES];
    cudaMemset(d_cnt, 0, NUM_TILES * sizeof(int));
    sched_repro<false><<<num_sm, 32>>>(d_ind, d_qti, d_qhi, d_bi, num_sm, d_cnt);
    cudaDeviceSynchronize();
    cudaMemcpy(h_cnt, d_cnt, NUM_TILES * sizeof(int), cudaMemcpyDeviceToHost);
    printf("FlashInfer#10422 BEFORE (grid=%d SMs, 4 tiles): tile_exec_counts=[%d, %d, %d, %d]\n",
           num_sm, h_cnt[0], h_cnt[1], h_cnt[2], h_cnt[3]);

    cudaMemset(d_cnt, 0, NUM_TILES * sizeof(int));
    sched_repro<true><<<num_sm, 32>>>(d_ind, d_qti, d_qhi, d_bi, num_sm, d_cnt);
    cudaDeviceSynchronize();
    cudaMemcpy(h_cnt, d_cnt, NUM_TILES * sizeof(int), cudaMemcpyDeviceToHost);
    printf("FlashInfer#10422 AFTER  (grid=%d SMs, 4 tiles): tile_exec_counts=[%d, %d, %d, %d]\n",
           num_sm, h_cnt[0], h_cnt[1], h_cnt[2], h_cnt[3]);
    return 0;
}
"""

SGLANG_55537_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "/opt/sglang/es/es_sm100_mxfp8_blockscaled_group_quant.cuh"
using namespace expert_specialization;

// Instantiate and run the REAL upstream SGLang `mxfp8_group_quant` kernel on B200 with
// m = 130 (2 M-tiles: tile 0 has 128 valid rows, tile 1 has ONLY 2 valid rows + 126 padding rows!), k = 128.
// Also run a fixed copy side-by-side to compare padded SF bytes in tile 1!
template <typename T_IN, typename TiledCopyG2R, typename TiledCopyR2G, typename TiledCopyR2S>
__global__ void mxfp8_group_quant_fixed(
    const T_IN* input,
    const int* problem_sizes,
    const int* expert_offsets,
    const int* blockscale_offsets,
    cutlass::float_e4m3_t* output,
    uint8_t* scale_factor,
    const int num_experts) {
    using namespace cute;
    constexpr int BLOCK_M = 128;
    constexpr int BLOCK_K = 128;
    constexpr int SF_VEC_SIZE = 32;
    constexpr int THREAD_BLOCK_SIZE = 128;
    __shared__ uint8_t shared_memory[512];

    for (int e = 0; e < num_experts; e++) {
        int m = problem_sizes[e * 3 + 0];
        int k = problem_sizes[e * 3 + 2];
        int expert_offset = expert_offsets[e];
        int sf_offset = blockscale_offsets[e];
        if (m == 0) continue;

        auto input_tensor = make_tensor(make_gmem_ptr(input + expert_offset * k), make_layout(make_shape(m, k), LayoutRight{}));
        auto output_tensor = make_tensor(make_gmem_ptr(output + expert_offset * k), make_layout(make_shape(m, k), LayoutRight{}));
        auto predict_tensor = make_identity_tensor(make_shape(m, k));
        auto scale_factor_layout = make_layout(
            make_shape(make_shape(make_shape(Int<32>{}, Int<4>{}), (m + 127) / 128),
                       make_shape(Int<4>{}, k / SF_VEC_SIZE / 4)),
            make_stride(make_stride(make_stride(Int<16>{}, Int<4>{}), (k / SF_VEC_SIZE / 4) * 512),
                        make_stride(Int<1>{}, Int<512>{})));
        auto sf_tensor = make_tensor(make_gmem_ptr(scale_factor + sf_offset * (k / SF_VEC_SIZE)), scale_factor_layout);
        auto tiler_mn = make_shape(Int<BLOCK_M>{}, Int<BLOCK_K>{});
        auto sf_tiler_mn = make_shape(Int<BLOCK_M>{}, Int<BLOCK_K / SF_VEC_SIZE>{});

        auto tiled_input = tiled_divide(input_tensor, tiler_mn);
        auto tiled_output = tiled_divide(output_tensor, tiler_mn);
        auto tiled_pred = tiled_divide(predict_tensor, tiler_mn);
        auto tiled_sf = tiled_divide(sf_tensor, sf_tiler_mn);
        int total_blks = size<1>(tiled_input);

        for (int blk = blockIdx.x; blk < total_blks; blk += gridDim.x) {
            int m_tile = static_cast<int>(get<0>(idx2crd(blk, shape<1>(tiled_input))));
            int rem_m = m - m_tile * BLOCK_M;
            int tile_m = rem_m < BLOCK_M ? rem_m : BLOCK_M;
            if (tile_m <= 0) continue;

            auto tile_s = tensor<0>(tiled_input(_, blk));
            auto tile_d = tensor<0>(tiled_output(_, blk));
            auto tile_p = tensor<0>(tiled_pred(_, blk));
            auto tile_sf = tensor<0>(tiled_sf(_, blk));
            auto shared_sf = make_tensor(make_smem_ptr(shared_memory), ScaleFactorTileLayout{});

            auto tiled_s = tiled_divide(tile_s, make_shape(Int<16>{}, Int<128>{}));
            auto tiled_d = tiled_divide(tile_d, make_shape(Int<16>{}, Int<128>{}));
            auto tiled_p = tiled_divide(tile_p, make_shape(Int<16>{}, Int<128>{}));
            auto tiled_sh_sf = tiled_divide(shared_sf, make_shape(Int<16>{}, Int<4>{}));

            TiledCopyG2R tiled_copy_g2r;
            TiledCopyR2G tiled_copy_r2g;
            TiledCopyR2S tiled_copy_r2s;

            for (int t = 0; t < 8; t++) {
                if (t == 0) {
                    if (threadIdx.x == 0) cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<0>());
                    __syncthreads();
                    if (tile_m < BLOCK_M) {
                        reinterpret_cast<uint32_t*>(shared_sf.data().get())[threadIdx.x] = 0u;
                        __syncthreads();
                    }
                }
                if (t * 16 >= tile_m) break;
                auto cs = tensor<0>(take<0, 2>(tiled_s)(_, t));
                auto cp = tensor<0>(take<0, 2>(tiled_p)(_, t));
                auto cd = tensor<0>(take<0, 2>(tiled_d)(_, t));
                auto csh = tensor<0>(take<0, 2>(tiled_sh_sf)(_, t));

                auto thr_g2r = tiled_copy_g2r.get_thread_slice(threadIdx.x);
                auto in_frag = make_fragment_like(thr_g2r.partition_S(cs));
                clear(in_frag);
                copy_if(tiled_copy_g2r, thr_g2r.partition_S(cp), thr_g2r.partition_S(cs), in_frag);

                auto thr_r2g = tiled_copy_r2g.get_thread_slice(threadIdx.x);
                auto out_frag = make_fragment_like(thr_r2g.partition_D(cd));
                uint8_t sf_val = cvt_warp_fp16_to_mxfp8(in_frag, out_frag);
                copy_if(tiled_copy_r2g, thr_r2g.partition_D(cp), out_frag, thr_r2g.partition_D(cd));

                auto thr_r2s = tiled_copy_r2s.get_thread_slice(threadIdx.x / 2);
                auto sh_part = thr_r2s.partition_D(csh);
                auto sh_frag = make_fragment_like(sh_part);
                sh_frag[0] = sf_val;
                if (threadIdx.x % 2 == 0) copy(tiled_copy_r2s, sh_frag, sh_part);
                __syncthreads();
            }
            cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
            __syncthreads();
            if (threadIdx.x == 0) {
                cuda::ptx::cp_async_bulk(cuda::ptx::space_global, cuda::ptx::space_shared,
                                         tile_sf.data().get(), shared_sf.data().get(), 512);
                cuda::ptx::cp_async_bulk_commit_group();
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<0>());
}

int main() {
    using namespace cute;
    constexpr int M = 130; // tile 0: rows 0..127 valid; tile 1: rows 128..129 valid, rows 130..255 PADDED!
    constexpr int K = 128;
    constexpr int PADDED_M = 256;
    constexpr int SF_BYTES = PADDED_M * (K / 32); // 1024 bytes (2 x 512B tiles)

    std::vector<__nv_bfloat16> h_in(M * K);
    for (int i = 0; i < M * K; i++) h_in[i] = __float2bfloat16(4.0f);
    int h_ps[3] = {M, 128, K};
    int h_eoff[2] = {0, M};
    int h_sfoff[2] = {0, PADDED_M};

    __nv_bfloat16* d_in;
    cutlass::float_e4m3_t* d_out;
    uint8_t* d_sf;
    int *d_ps, *d_eoff, *d_sfoff;
    cudaMalloc(&d_in, M * K * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out, M * K * sizeof(cutlass::float_e4m3_t));
    cudaMalloc(&d_sf, SF_BYTES);
    cudaMalloc(&d_ps, sizeof(h_ps));
    cudaMalloc(&d_eoff, sizeof(h_eoff));
    cudaMalloc(&d_sfoff, sizeof(h_sfoff));
    cudaMemcpy(d_in, h_in.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps, h_ps, sizeof(h_ps), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eoff, h_eoff, sizeof(h_eoff), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfoff, h_sfoff, sizeof(h_sfoff), cudaMemcpyHostToDevice);

    using CopyOpG2R = UniversalCopy<cutlass::AlignedArray<__nv_bfloat16, size(ValLayout{})>>;
    using TiledCopyG2R = decltype(make_tiled_copy(Copy_Atom<CopyOpG2R, __nv_bfloat16>{}, ThrLayout{}, ValLayout{}));
    using CopyOpR2G = UniversalCopy<cutlass::AlignedArray<cutlass::float_e4m3_t, size(ValLayout{})>>;
    using TiledCopyR2G = decltype(make_tiled_copy(Copy_Atom<CopyOpR2G, cutlass::float_e4m3_t>{}, ThrLayout{}, ValLayout{}));
    using CopyOpR2S = UniversalCopy<cutlass::AlignedArray<uint8_t, size(SfR2SValLayout{})>>;
    using TiledCopyR2S = decltype(make_tiled_copy(Copy_Atom<CopyOpR2S, uint8_t>{}, SfR2SThrLayout{}, SfR2SValLayout{}));
    TiledCopyG2R tc_g2r;
    TiledCopyR2G tc_r2g;
    TiledCopyR2S tc_r2s;

    auto count_nonzero_padded = [&](const std::vector<uint8_t>& sf) {
        // Tile 1 starts at byte 512. Within tile 1, rows 0..1 (global rows 128..129) are valid;
        // rows 2..127 (126 rows x 4 cols = 504 SF bytes) are PADDED and MUST be 0!
        int nz_pad = 0, nz_valid = 0;
        for (int r = 0; r < 128; r++) {
            for (int c = 0; c < 4; c++) {
                int off = 512 + (r % 32) * 16 + (r / 32) * 4 + c;
                if (r < 2) { if (sf[off] != 0) nz_valid++; }
                else { if (sf[off] != 0) nz_pad++; }
            }
        }
        return std::make_pair(nz_valid, nz_pad);
    };

    std::vector<uint8_t> h_sf_bug(SF_BYTES), h_sf_fix(SF_BYTES);
    // Run with gridDim.x = 1 so the SAME CTA processes tile 0 (full 128 rows, populates SMEM with non-zero SFs!)
    // and then processes tile 1 (only 2 valid rows)!
    cudaMemset(d_sf, 0x00, SF_BYTES);
    mxfp8_group_quant<__nv_bfloat16, TiledCopyG2R, TiledCopyR2G, TiledCopyR2S><<<1, 128>>>(
        d_in, d_ps, d_eoff, d_sfoff, d_out, d_sf, 1, tc_g2r, tc_r2g, tc_r2s);
    cudaDeviceSynchronize();
    cudaMemcpy(h_sf_bug.data(), d_sf, SF_BYTES, cudaMemcpyDeviceToHost);

    cudaMemset(d_sf, 0x00, SF_BYTES);
    mxfp8_group_quant_fixed<__nv_bfloat16, TiledCopyG2R, TiledCopyR2G, TiledCopyR2S><<<1, 128>>>(
        d_in, d_ps, d_eoff, d_sfoff, d_out, d_sf, 1);
    cudaDeviceSynchronize();
    cudaMemcpy(h_sf_fix.data(), d_sf, SF_BYTES, cudaMemcpyDeviceToHost);

    auto [vb, pb] = count_nonzero_padded(h_sf_bug);
    auto [vf, pf] = count_nonzero_padded(h_sf_fix);
    printf("SGLang#55537 (m=130, k=128, tile1 has 2 valid rows + 126 padded rows):\n");
    printf("  BEFORE: valid_nonzero=%d/8 | padded_corrupted_nonzero=%3d/504\n", vb, pb);
    printf("  AFTER : valid_nonzero=%d/8 | padded_corrupted_nonzero=%3d/504\n", vf, pf);
    return 0;
}
"""


@app.function(image=image, gpu="B200", timeout=600)
def run_b200_suite() -> dict:
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        # Provide minimal empty stub for ATen/cuda/CUDAContext.h so device-only header compiles standalone
        os.makedirs(os.path.join(tmp, "stub_inc", "ATen", "cuda"), exist_ok=True)
        with open(os.path.join(tmp, "stub_inc", "ATen", "cuda", "CUDAContext.h"), "w") as f:
            f.write("#pragma once\n")
        os.makedirs(os.path.join(tmp, "stub_inc", "c10", "cuda"), exist_ok=True)
        with open(os.path.join(tmp, "stub_inc", "c10", "cuda", "CUDAGuard.h"), "w") as f:
            f.write("#pragma once\n")
        os.makedirs(os.path.join(tmp, "stub_inc", "torch"), exist_ok=True)
        with open(os.path.join(tmp, "stub_inc", "torch", "all.h"), "w") as f:
            f.write("""#pragma once
#define AT_CUDA_CHECK(x) (void)(x)
namespace torch { struct Tensor { void* data_ptr() const { return nullptr; } int size(int) const { return 0; } }; }
namespace at { namespace cuda { inline cudaDeviceProp* getCurrentDeviceProperties() { return nullptr; } inline cudaStream_t getCurrentCUDAStream() { return 0; } } }
""")
        results["tk_228"] = compile_and_run(TK_228_SRC, ["-I/opt/tk/include"], tmp, "tk_228")
        results["vllm_72041"] = compile_and_run(VLLM_72041_SRC, [], tmp, "vllm_72041")
        results["vllm_72042"] = compile_and_run(VLLM_72042_SRC, [], tmp, "vllm_72042")
        results["vllm_72044"] = compile_and_run(VLLM_72044_SRC, ["-I/opt/cutlass/include"], tmp, "vllm_72044")
        results["fi_10422"] = compile_and_run(FI_10422_SRC, ["-I/opt/cutlass/include", "-I/opt/flashinfer/include"], tmp, "fi_10422")
        results["sglang_55537"] = compile_and_run(SGLANG_55537_SRC, ["-I/opt/cutlass/include", f"-I{tmp}/stub_inc"], tmp, "sglang_55537")
    return results


@app.local_entrypoint()
def main():
    print("Launching live NVIDIA B200 GPU reproducer suite (6 Blackwell PRs)...")
    res = run_b200_suite.remote()
    for name, r in res.items():
        print(f"\n==================== {name} (ok={r['ok']}) ====================")
        if r.get("stdout"):
            print(r["stdout"].rstrip())
        if r.get("stderr"):
            print("STDERR:", r["stderr"].rstrip())
    out_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "b200_pr_reproducers.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved B200 results to {out_path}")
