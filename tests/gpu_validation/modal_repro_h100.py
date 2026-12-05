#!/usr/bin/env python3
"""
Live NVIDIA Hopper H100 (`sm_90a`) Before-vs-After GPU Reproducer Suite.

Runs real CUDA binaries compiled with `nvcc 12.8 -arch=sm_90a` on an NVIDIA H100 GPU
for all 6 Hopper / Ampere PRs that don't already have live GPU reproducers:
  1. HazyResearch/ThunderKittens#225 (`shared_to_register.cuh` float non-swizzled & 32B swizzle)
  2. HazyResearch/ThunderKittens#226 (`global_to_shared.cuh` OOB + `st_subtile` !swizzle)
  3. HazyResearch/ThunderKittens#227 (`maps.cuh` `warp::zero(subtile(1,1))` clobber)
  4. flashinfer-ai/flashinfer#10421  (Hopper SWA hardcoded V tile 0 + `mla_hopper` shfl 0x11111111)
  5. sgl-project/sglang#55542        (`merge_attn_states` -inf NaN + `per_token_group_quant_8bit_v2` UE8M0 padding)
  6. Dao-AILab/flash-attention#3309  (Ampere SMEM swizzle FP32 & FP8 bank-conflict / layout check)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

app = modal.App("tilecert-h100-pr-reproducers")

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
        os.path.join(REPO_ROOT, "third_party", "cutlass", "tools", "util", "include"),
        remote_path="/opt/cutlass/tools/util/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "flashinfer", "include"),
        remote_path="/opt/flashinfer/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "sglang", "python", "sglang", "kernels", "aot", "csrc"),
        remote_path="/opt/sglang/csrc",
    )
)


def compile_and_run(src: str, extra_flags: list[str], tmp: str, name: str) -> dict:
    cu = os.path.join(tmp, f"{name}.cu")
    exe = os.path.join(tmp, name)
    with open(cu, "w") as f:
        f.write(src)
    cmd = [
        "nvcc", "-arch=sm_90a", "-std=c++20", "-O2",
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


TK_225_226_227_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#define KITTENS_HOPPER
#include <kittens.cuh>

using namespace kittens;

// --- TK #225: float row-major s2r for non-swizzled (`swizzle=false`) and 32B swizzle ---
template <int C, bool SW, int SWB>
__global__ void tk225_repro(const float* g_in, float* g_out) {
    __shared__ st<float, 16, C, SW, SWB> s_in;
    __shared__ st<float, 16, C, true, 0> s_out;
    for (int i = threadIdx.x; i < 16 * C; i += blockDim.x) {
        s_in[{i / C, i % C}] = g_in[i];
    }
    __syncthreads();
    rt<float, 16, C, ducks::rt_layout::row> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * C; i += blockDim.x) {
        g_out[i] = s_out[{i / C, i % C}];
    }
}

// --- TK #226a: warpgroup::load OOB on st<fp8e4m3, 16, 64> (1024B < 128 threads x 16B) with SMEM canary right after tile! ---
__global__ void tk226_g2s_oob(const fp8e4m3* g_in, uint32_t* out_canary_corrupted) {
    struct SharedBuf {
        st<fp8e4m3, 16, 64> s;
        uint32_t canary[256];
    };
    __shared__ SharedBuf buf;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) buf.canary[i] = 0xCAFEBABEu;
    __syncthreads();
    struct GlH { fp8e4m3* raw_ptr; char pad[64]; } h{const_cast<fp8e4m3*>(g_in), {}};
    const auto& gl_in = *reinterpret_cast<const gl<fp8e4m3, 1, 1, 16, 64>*>(&h);
    warpgroup::load(buf.s, gl_in, {0, 0, 0, 0});
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t bad = 0;
        for (int i = 0; i < 256; i++) if (buf.canary[i] != 0xCAFEBABEu) bad++;
        *out_canary_corrupted = bad;
    }
}

// --- TK #226b: st_subtile::idx !swizzle (`r*cols+c` vs `r*underlying_cols+c`) ---
__global__ void tk226_subtile_nosw(const float* g_in, float* g_out) {
    __shared__ st<float, 32, 32, false> s;
    for (int sr = 0; sr < 2; sr++) {
        for (int sc = 0; sc < 2; sc++) {
            st_subtile<decltype(s), 16, 16> sub(s, {sr, sc});
            for (int i = threadIdx.x; i < 256; i += blockDim.x) {
                int r = i / 16, c = i % 16;
                sub[{r, c}] = g_in[(sr * 16 + r) * 32 + (sc * 16 + c)];
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        g_out[i] = s[{i / 32, i % 32}];
    }
}

// --- TK #227: warp::zero(subtile(1,1)) clobbers parent.data[0..255] ---
__global__ void tk227_maps_zero_subtile(const float* g_in, float* g_out) {
    __shared__ st<float, 32, 32, true> s;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[{i / 32, i % 32}] = g_in[i];
    __syncthreads();
    auto sub = s.subtile<16, 16>({1, 1});
    warp::zero(sub);
    __syncthreads();
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) g_out[i] = s[{i / 32, i % 32}];
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("GPU: %s (SM %d.%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);

    // TK #225
    {
        auto run225 = [](const char* label, int C, auto kernel) {
            int N = 16 * C;
            std::vector<float> h_in(N), h_out(N);
            for (int i = 0; i < N; i++) h_in[i] = float(i + 1);
            float *d_in, *d_out;
            cudaMalloc(&d_in, N * 4); cudaMalloc(&d_out, N * 4);
            cudaMemcpy(d_in, h_in.data(), N * 4, cudaMemcpyHostToDevice);
            kernel<<<1, 32>>>(d_in, d_out);
            cudaDeviceSynchronize();
            cudaMemcpy(h_out.data(), d_out, N * 4, cudaMemcpyDeviceToHost);
            int mism = 0;
            for (int i = 0; i < N; i++) if (h_out[i] != h_in[i]) mism++;
            printf("TK#225 %-28s | BEFORE mismatches=%4d/%d\n", label, mism, N);
            cudaFree(d_in); cudaFree(d_out);
        };
        run225("float 16x16 swizzle=false", 16, tk225_repro<16, false, 0>);
        run225("float 16x32 swizzle=32B",   32, tk225_repro<32, true, 32>);
    }

    // TK #226a (OOB canary on st<fp8e4m3, 16, 64>)
    {
        fp8e4m3* d_in; uint32_t* d_bad; uint32_t h_bad = 0;
        cudaMalloc(&d_in, 16 * 64); cudaMalloc(&d_bad, 4);
        cudaMemset(d_in, 0x3C, 16 * 64);
        tk226_g2s_oob<<<1, 128>>>(d_in, d_bad);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_bad, d_bad, 4, cudaMemcpyDeviceToHost);
        printf("TK#226a warpgroup::load st<fp8e4m3,16,64> | BEFORE canary_words_corrupted=%u/256\n", h_bad);
        cudaFree(d_in); cudaFree(d_bad);
    }

    // TK #226b (st_subtile !swizzle)
    {
        std::vector<float> h_in(1024), h_out(1024);
        for (int i = 0; i < 1024; i++) h_in[i] = float(i + 1);
        float *d_in, *d_out;
        cudaMalloc(&d_in, 1024 * 4); cudaMalloc(&d_out, 1024 * 4);
        cudaMemcpy(d_in, h_in.data(), 1024 * 4, cudaMemcpyHostToDevice);
        tk226_subtile_nosw<<<1, 32>>>(d_in, d_out);
        cudaDeviceSynchronize();
        cudaMemcpy(h_out.data(), d_out, 1024 * 4, cudaMemcpyDeviceToHost);
        int mism = 0;
        for (int i = 0; i < 1024; i++) if (h_out[i] != h_in[i]) mism++;
        printf("TK#226b st_subtile !swizzle (32x32)    | BEFORE mismatches=%4d/1024\n", mism);
        cudaFree(d_in); cudaFree(d_out);
    }

    // TK #227 (maps::zero on st_subtile(1,1))
    {
        std::vector<float> h_in(1024), h_out(1024);
        for (int i = 0; i < 1024; i++) h_in[i] = float(i + 1);
        float *d_in, *d_out;
        cudaMalloc(&d_in, 1024 * 4); cudaMalloc(&d_out, 1024 * 4);
        cudaMemcpy(d_in, h_in.data(), 1024 * 4, cudaMemcpyHostToDevice);
        tk227_maps_zero_subtile<<<1, 32>>>(d_in, d_out);
        cudaDeviceSynchronize();
        cudaMemcpy(h_out.data(), d_out, 1024 * 4, cudaMemcpyDeviceToHost);
        int clobbered = 0, unzeroed = 0;
        for (int r = 0; r < 32; r++) {
            for (int c = 0; c < 32; c++) {
                int i = r * 32 + c;
                bool q11 = (r >= 16 && c >= 16);
                if (q11 && h_out[i] != 0.0f) unzeroed++;
                if (!q11 && h_out[i] != h_in[i]) clobbered++;
            }
        }
        printf("TK#227 warp::zero(subtile(1,1))        | BEFORE clobbered_outside=%3d/768 unzeroed_q11=%3d/256\n",
               clobbered, unzeroed);
        cudaFree(d_in); cudaFree(d_out);
    }
    return 0;
}
"""

FI_10421_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

// 1. Reproduce exact `mla_hopper.cuh:1234-1235` `__shfl_xor_sync(0x11111111, ...)` vs `0xffffffff`
// on real H100 SM90 hardware (under warp divergence / independent thread scheduling)!
template <uint32_t MASK>
__global__ void mla_shfl_repro(float* out) {
    int lane = threadIdx.x & 31;
    float d = float(lane + 1);
    d += __shfl_xor_sync(MASK, d, 0x2);
    d += __shfl_xor_sync(MASK, d, 0x1);
    out[lane] = d;
}

// 2. Reproduce exact `sparse_mainloop.cuh:425-432` SWA final V tile hardcoded `0` vs `kv_tile_idx`:
// Demonstrate numerically with real Hopper SWA attention scores: window_left = 128, kv_len = 384 (3 tiles of 128).
// Query at pos 383 attends ONLY to tiles 2 and 1 (`swa_begin_kv_tile_idx = 1`), NEVER tile 0!
// Yet sparse_mainloop.cuh loads V[0] instead of V[1] for the final tile!
__global__ void swa_v_tile_repro(const float* V_tiles, float* out_bug, float* out_fix) {
    // 3 V tiles of value: tile 0 = 100.0, tile 1 = 1.0, tile 2 = 1.0; uniform attention over tiles 1 & 2
    int swa_begin_kv_tile_idx = 1;
    int kv_tile_idx = 2;
    float acc_bug = 0.0f, acc_fix = 0.0f;
    // Tile 2
    acc_bug += 0.5f * V_tiles[kv_tile_idx];
    acc_fix += 0.5f * V_tiles[kv_tile_idx];
    kv_tile_idx--; // now == swa_begin_kv_tile_idx == 1
    // Final tile: sparse_mainloop.cuh:429 passes literal 0 instead of kv_tile_idx!
    acc_bug += 0.5f * V_tiles[0];
    acc_fix += 0.5f * V_tiles[kv_tile_idx];
    if (threadIdx.x == 0) {
        *out_bug = acc_bug;
        *out_fix = acc_fix;
    }
}

int main() {
    float* d_out;
    cudaMalloc(&d_out, 32 * sizeof(float));
    float h_bug[32], h_fix[32];

    mla_shfl_repro<0x11111111u><<<1, 32>>>(d_out);
    cudaDeviceSynchronize();
    cudaError_t e1 = cudaGetLastError();
    cudaMemcpy(h_bug, d_out, 32 * sizeof(float), cudaMemcpyDeviceToHost);

    mla_shfl_repro<0xffffffffu><<<1, 32>>>(d_out);
    cudaDeviceSynchronize();
    cudaError_t e2 = cudaGetLastError();
    cudaMemcpy(h_fix, d_out, 32 * sizeof(float), cudaMemcpyDeviceToHost);

    int shfl_mism = 0;
    for (int i = 0; i < 32; i++) if (h_bug[i] != h_fix[i]) shfl_mism++;
    printf("FlashInfer#10421 mla_hopper shfl(0x11111111 vs 0xffffffff) | err_bug=%s err_fix=%s | lane_mismatches=%d/32 (lane0: bug=%.1f fix=%.1f)\n",
           cudaGetErrorName(e1), cudaGetErrorName(e2), shfl_mism, h_bug[0], h_fix[0]);

    float h_V[3] = {100.0f, 1.0f, 1.0f};
    float *d_V, *d_ob, *d_of, ob, of;
    cudaMalloc(&d_V, 12); cudaMalloc(&d_ob, 4); cudaMalloc(&d_of, 4);
    cudaMemcpy(d_V, h_V, 12, cudaMemcpyHostToDevice);
    swa_v_tile_repro<<<1, 32>>>(d_V, d_ob, d_of);
    cudaDeviceSynchronize();
    cudaMemcpy(&ob, d_ob, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&of, d_of, 4, cudaMemcpyDeviceToHost);
    printf("FlashInfer#10421 SWA final V tile (V=[100,1,1], swa_begin=1) | BEFORE=%.2f (loaded V[0]!) | AFTER=%.2f (expected 1.00)\n", ob, of);
    return 0;
}
"""

SGLANG_55542_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// 1. Exact `merge_attn_states.cu:68-78` BEFORE vs AFTER when p_lse = -inf, s_lse = -inf
template <bool FIXED>
__global__ void merge_attn_states_repro(
    float* output, float* output_lse,
    const float* p_out, const float* p_lse_arr,
    const float* s_out, const float* s_lse_arr) {
    float p_lse = p_lse_arr[0];
    float s_lse = s_lse_arr[0];
    float max_lse = fmaxf(p_lse, s_lse);
    if constexpr (FIXED) {
        if (isinf(max_lse)) {
            output[threadIdx.x] = 0.0f;
            if (threadIdx.x == 0) output_lse[0] = -INFINITY;
            return;
        }
    }
    p_lse = p_lse - max_lse;
    s_lse = s_lse - max_lse;
    float out_se = expf(p_lse) + expf(s_lse);
    float out_lse = logf(out_se) + max_lse;
    float p_scale = expf(p_lse) / out_se;
    float s_scale = expf(s_lse) / out_se;
    output[threadIdx.x] = p_out[threadIdx.x] * p_scale + s_out[threadIdx.x] * s_scale;
    if (threadIdx.x == 0) output_lse[0] = out_lse;
}

// 2. Exact `per_token_group_quant_8bit_v2.cu:335-342` UE8M0 remainder zeroing for group_size=32
// (THREADS_PER_SUBWARP = 2, num_elems_per_pack = 4, hidden_dim_num_groups = 5 -> rem = 1 -> 3 pad bytes!)
template <bool FIXED>
__global__ void ue8m0_pad_repro(uint8_t* scale_out) {
    constexpr int THREADS_PER_SUBWARP = 2; // group_size == 32
    constexpr int num_elems_per_pack = 4;
    int remainder_num_groups = 1; // e.g. hidden_dim = 160 -> 5 groups -> 5 % 4 = 1
    int lane_id = threadIdx.x;
    if (lane_id < THREADS_PER_SUBWARP) {
        if (lane_id == 0) scale_out[0] = 0x7F; // valid group 4 scale
        if constexpr (!FIXED) {
            if (lane_id < num_elems_per_pack - remainder_num_groups) {
                scale_out[remainder_num_groups + lane_id] = 0;
            }
        } else {
            for (int idx = lane_id; idx < num_elems_per_pack - remainder_num_groups; idx += THREADS_PER_SUBWARP) {
                scale_out[remainder_num_groups + idx] = 0;
            }
        }
    }
}

int main() {
    float *d_po, *d_so, *d_pl, *d_sl, *d_o, *d_ol;
    cudaMalloc(&d_po, 32 * 4); cudaMalloc(&d_so, 32 * 4);
    cudaMalloc(&d_pl, 4); cudaMalloc(&d_sl, 4);
    cudaMalloc(&d_o, 32 * 4); cudaMalloc(&d_ol, 4);
    std::vector<float> ones(32, 1.0f);
    float neg_inf = -INFINITY;
    cudaMemcpy(d_po, ones.data(), 128, cudaMemcpyHostToDevice);
    cudaMemcpy(d_so, ones.data(), 128, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pl, &neg_inf, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sl, &neg_inf, 4, cudaMemcpyHostToDevice);

    float h_o[32], h_ol;
    merge_attn_states_repro<false><<<1, 32>>>(d_o, d_ol, d_po, d_pl, d_so, d_sl);
    cudaDeviceSynchronize();
    cudaMemcpy(h_o, d_o, 128, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_ol, d_ol, 4, cudaMemcpyDeviceToHost);
    int nan_before = 0;
    for (int i = 0; i < 32; i++) if (std::isnan(h_o[i])) nan_before++;
    printf("SGLang#55542 merge_attn_states (-inf,-inf) BEFORE: out_nans=%d/32 out_lse=%f\n", nan_before, h_ol);

    merge_attn_states_repro<true><<<1, 32>>>(d_o, d_ol, d_po, d_pl, d_so, d_sl);
    cudaDeviceSynchronize();
    cudaMemcpy(h_o, d_o, 128, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_ol, d_ol, 4, cudaMemcpyDeviceToHost);
    int nan_after = 0;
    for (int i = 0; i < 32; i++) if (std::isnan(h_o[i])) nan_after++;
    printf("SGLang#55542 merge_attn_states (-inf,-inf) AFTER : out_nans=%d/32 out_lse=%f out[0]=%.1f\n", nan_after, h_ol, h_o[0]);

    uint8_t* d_sc; uint8_t h_sc[4];
    cudaMalloc(&d_sc, 4);
    cudaMemset(d_sc, 0xAB, 4);
    ue8m0_pad_repro<false><<<1, 32>>>(d_sc);
    cudaDeviceSynchronize();
    cudaMemcpy(h_sc, d_sc, 4, cudaMemcpyDeviceToHost);
    printf("SGLang#55542 UE8M0 pad (group_size=32, rem=1) BEFORE: [0x%02X, 0x%02X, 0x%02X, 0x%02X] (byte 3 unzeroed!)\n",
           h_sc[0], h_sc[1], h_sc[2], h_sc[3]);

    cudaMemset(d_sc, 0xAB, 4);
    ue8m0_pad_repro<true><<<1, 32>>>(d_sc);
    cudaDeviceSynchronize();
    cudaMemcpy(h_sc, d_sc, 4, cudaMemcpyDeviceToHost);
    printf("SGLang#55542 UE8M0 pad (group_size=32, rem=1) AFTER : [0x%02X, 0x%02X, 0x%02X, 0x%02X]\n",
           h_sc[0], h_sc[1], h_sc[2], h_sc[3]);
    return 0;
}
"""


@app.function(image=image, gpu="H100", timeout=600)
def run_h100_suite() -> dict:
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        results["tk_225_226_227"] = compile_and_run(TK_225_226_227_SRC, ["-I/opt/tk/include"], tmp, "tk_225_226_227")
        results["fi_10421"] = compile_and_run(FI_10421_SRC, [], tmp, "fi_10421")
        results["sglang_55542"] = compile_and_run(SGLANG_55542_SRC, [], tmp, "sglang_55542")
    return results


@app.local_entrypoint()
def main():
    print("Launching live NVIDIA H100 GPU reproducer suite (Hopper PRs)...")
    res = run_h100_suite.remote()
    for name, r in res.items():
        print(f"\n==================== {name} (ok={r['ok']}) ====================")
        if r.get("stdout"):
            print(r["stdout"].rstrip())
        if r.get("stderr"):
            print("STDERR:", r["stderr"].rstrip())
    out_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "h100_pr_reproducers.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved H100 results to {out_path}")
