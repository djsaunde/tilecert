#!/usr/bin/env python3
"""
Live GPU Reproducers for:
  1. sgl-project/sglang#55537 (real upstream vs PR #55537 header on NVIDIA B200, 2 experts: e0 m=128 -> e1 m=1!)
  2. Dao-AILab/flash-attention#3309 (FP8 Swizzle<3,3,3> hardware MisalignedAddress trap + FP32 ncu bank conflicts on H100!)
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SGLANG_HDR_REL = "python/sglang/kernels/aot/csrc/expert_specialization/es_sm100_mxfp8_blockscaled_group_quant.cuh"

app = modal.App("tilecert-sglang-fa-reproducers")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "include"),
        remote_path="/opt/cutlass/include",
    )
)

SGLANG_DRIVER = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "target_hdr.cuh"

using namespace cute;
using namespace expert_specialization;

int main() {
    // 2 experts processed sequentially by the same CTA (grid=1):
    //   Expert 0: m=128, k=128 (fills all 512B of shared_memory with non-zero SFs from input=4.0)
    //   Expert 1: m=1,   k=128 (only row 0 is valid! rows 1..127 = 508 SF bytes are PADDED and MUST be 0!)
    // On upstream main:
    //   - t=0 leaves rows 1..15 in uninitialized input_fragment (or stale regs from Expert 0!)
    //   - t=1 breaks early (16 >= 1), leaving rows 16..127 (448 bytes!) in shared_memory with STALE Expert 0 SFs!
    //   - cp_async_bulk(..., 512) DMAs all 448+ stale bytes into Expert 1's scale_factor!
    constexpr int M0 = 128, M1 = 1, K = 128;
    constexpr int TOTAL_M = M0 + M1;
    constexpr int SF_BYTES = 2 * 512; // 512B for Expert 0 + 512B for Expert 1

    std::vector<__nv_bfloat16> h_in(TOTAL_M * K);
    for (int i = 0; i < M0 * K; i++) h_in[i] = __float2bfloat16(8.0f);
    for (int i = M0 * K; i < TOTAL_M * K; i++) h_in[i] = __float2bfloat16(2.0f);

    int h_ps[6] = {M0, 128, K, M1, 128, K};
    int h_eoff[3] = {0, M0, TOTAL_M};
    int h_sfoff[3] = {0, 128, 256};

    __nv_bfloat16* d_in;
    cutlass::float_e4m3_t* d_out;
    uint8_t* d_sf;
    int *d_ps, *d_eoff, *d_sfoff;
    cudaMalloc(&d_in, TOTAL_M * K * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out, TOTAL_M * K * sizeof(cutlass::float_e4m3_t));
    cudaMalloc(&d_sf, SF_BYTES);
    cudaMalloc(&d_ps, sizeof(h_ps));
    cudaMalloc(&d_eoff, sizeof(h_eoff));
    cudaMalloc(&d_sfoff, sizeof(h_sfoff));
    cudaMemcpy(d_in, h_in.data(), TOTAL_M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps, h_ps, sizeof(h_ps), cudaMemcpyHostToDevice);
    cudaMemcpy(d_eoff, h_eoff, sizeof(h_eoff), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sfoff, h_sfoff, sizeof(h_sfoff), cudaMemcpyHostToDevice);
    cudaMemset(d_sf, 0x00, SF_BYTES);

    using CopyOpG2R = UniversalCopy<cutlass::AlignedArray<__nv_bfloat16, size(ValLayout{})>>;
    auto tc_g2r = make_tiled_copy(Copy_Atom<CopyOpG2R, __nv_bfloat16>{}, ThrLayout{}, ValLayout{});
    using CopyOpR2G = UniversalCopy<cutlass::AlignedArray<cutlass::float_e4m3_t, size(ValLayout{})>>;
    auto tc_r2g = make_tiled_copy(Copy_Atom<CopyOpR2G, cutlass::float_e4m3_t>{}, ThrLayout{}, ValLayout{});
    using CopyOpR2S = UniversalCopy<cutlass::AlignedArray<uint8_t, size(SfR2SValLayout{})>>;
    auto tc_r2s = make_tiled_copy(Copy_Atom<CopyOpR2S, uint8_t>{}, SfR2SThrLayout{}, SfR2SValLayout{});

    mxfp8_group_quant<__nv_bfloat16, decltype(tc_g2r), decltype(tc_r2g), decltype(tc_r2s)><<<1, 128>>>(
        d_in, d_ps, d_eoff, d_sfoff, d_out, d_sf, 2, tc_g2r, tc_r2g, tc_r2s);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();

    std::vector<uint8_t> h_sf(SF_BYTES);
    cudaMemcpy(h_sf.data(), d_sf, SF_BYTES, cudaMemcpyDeviceToHost);

    // Check Expert 1 (starts at byte 512): row 0 (4 bytes) valid, rows 1..127 (508 bytes) PADDED!
    int nz_valid = 0, nz_pad_rows1_15 = 0, nz_pad_rows16_127 = 0;
    for (int r = 0; r < 128; r++) {
        for (int c = 0; c < 4; c++) {
            int off = 512 + (r % 32) * 16 + (r / 32) * 4 + c;
            if (r == 0) { if (h_sf[off] != 0) nz_valid++; }
            else if (r < 16) { if (h_sf[off] != 0) nz_pad_rows1_15++; }
            else { if (h_sf[off] != 0) nz_pad_rows16_127++; }
        }
    }
    printf("err=%s | e1_valid_nonzero=%d/4 | e1_pad_rows1_15_corrupt=%d/60 | e1_pad_rows16_127_stale=%d/448 | total_pad_corrupt=%d/508\n",
           cudaGetErrorName(err), nz_valid, nz_pad_rows1_15, nz_pad_rows16_127, nz_pad_rows1_15 + nz_pad_rows16_127);
    return 0;
}
"""

FA_3309_FP8_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

using namespace cute;

template <int B, int M, int S>
__global__ void fa3309_fp8_128b(const uint8_t* g_in, uint8_t* g_out) {
    using Atom = decltype(composition(Swizzle<B, M, S>{}, Layout<Shape<_8, _128>, Stride<_128, _1>>{}));
    __shared__ __align__(128) uint8_t smem[8 * 128];
    auto sT = make_tensor(make_smem_ptr(smem), Atom{});
    int tid = threadIdx.x; // 32 threads: each loads/stores 16B (128-bit) chunk across 8 rows x 8 chunks/row
    for (int i = tid; i < 64; i += 32) {
        int r = i / 8;
        int c = (i % 8) * 16;
        *(uint4*)&sT(r, c) = *(const uint4*)&g_in[r * 128 + c];
    }
    __syncthreads();
    for (int i = tid; i < 64; i += 32) {
        int r = i / 8;
        int c = (i % 8) * 16;
        *(uint4*)&g_out[r * 128 + c] = *(const uint4*)&sT(r, c);
    }
}

int main() {
    uint8_t *d_in, *d_out;
    cudaMalloc(&d_in, 1024); cudaMalloc(&d_out, 1024);
    cudaMemset(d_in, 0x5A, 1024);

    // AFTER first (clean Swizzle<3,4,3> -> 16B base):
    fa3309_fp8_128b<3, 4, 3><<<1, 32>>>(d_in, d_out);
    cudaDeviceSynchronize();
    printf("FA#3309 FP8 AFTER  (Swizzle<3,4,3>): err=%s\n", cudaGetErrorName(cudaGetLastError()));

    // BEFORE (Swizzle<3,3,3> -> 8B base breaks 16B alignment on odd rows -> hardware trap!):
    fa3309_fp8_128b<3, 3, 3><<<1, 32>>>(d_in, d_out);
    cudaDeviceSynchronize();
    printf("FA#3309 FP8 BEFORE (Swizzle<3,3,3>): err=%s\n", cudaGetErrorName(cudaGetLastError()));
    return 0;
}
"""

FA_3309_FP32_SRC = r"""
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

using namespace cute;

template <int B, int M, int S>
__global__ void fa3309_fp32_col_read(const float* g_in, float* g_out) {
    using Atom = decltype(composition(Swizzle<B, M, S>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}));
    __shared__ __align__(128) float smem[8 * 32];
    auto sT = make_tensor(make_smem_ptr(smem), Atom{});
    int tid = threadIdx.x;
    for (int i = tid; i < 64; i += 32) {
        int r = i / 8, c = (i % 8) * 4;
        *(float4*)&sT(r, c) = *(const float4*)&g_in[r * 32 + c];
    }
    __syncthreads();
    // 32 lanes read 8 rows x 4 floats (column 0..3 across rows 0..7 repeated x4 across 4 col-groups)
    float4 acc = make_float4(0, 0, 0, 0);
    #pragma unroll 1
    for (int it = 0; it < 200; it++) {
        int r = tid & 7;
        int c = ((tid >> 3) & 3) * 4;
        float4 v = *(const float4*)&sT(r, c);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *(float4*)&g_out[tid * 4] = acc;
}

int main() {
    float *d_in, *d_out;
    cudaMalloc(&d_in, 4096); cudaMalloc(&d_out, 4096);
    cudaMemset(d_in, 0, 4096);
    fa3309_fp32_col_read<3, 3, 3><<<1, 32>>>(d_in, d_out); // BEFORE (M=3 -> 32B base, 2-way conflict!)
    fa3309_fp32_col_read<3, 2, 3><<<1, 32>>>(d_in, d_out); // AFTER  (M=2 -> 16B base, 0 bank conflicts!)
    cudaDeviceSynchronize();
    printf("FA#3309 FP32 err=%s\n", cudaGetErrorName(cudaGetLastError()));
    return 0;
}
"""


@app.function(image=image, gpu="B200", timeout=300)
def run_sglang_55537_b200(before_hdr: str, after_hdr: str) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "stub_inc", "ATen", "cuda"), exist_ok=True)
        open(os.path.join(tmp, "stub_inc", "ATen", "cuda", "CUDAContext.h"), "w").write("#pragma once\n")
        os.makedirs(os.path.join(tmp, "stub_inc", "c10", "cuda"), exist_ok=True)
        open(os.path.join(tmp, "stub_inc", "c10", "cuda", "CUDAGuard.h"), "w").write("#pragma once\n")
        os.makedirs(os.path.join(tmp, "stub_inc", "torch"), exist_ok=True)
        open(os.path.join(tmp, "stub_inc", "torch", "all.h"), "w").write(
            "#pragma once\n"
            "#define AT_CUDA_CHECK(x) (void)(x)\n"
            "namespace torch { struct Tensor { void* data_ptr() const { return nullptr; } int size(int) const { return 0; } }; }\n"
            "namespace at { namespace cuda { inline cudaDeviceProp* getCurrentDeviceProperties() { return nullptr; } inline cudaStream_t getCurrentCUDAStream() { return 0; } } }\n"
        )
        for label, hdr in [("BEFORE", before_hdr), ("AFTER", after_hdr)]:
            open(os.path.join(tmp, "target_hdr.cuh"), "w").write(hdr)
            cu = os.path.join(tmp, f"drv_{label}.cu")
            exe = os.path.join(tmp, f"drv_{label}")
            open(cu, "w").write(SGLANG_DRIVER)
            c = subprocess.run(
                ["nvcc", "-arch=sm_100a", "-std=c++20", "-O2", "--expt-relaxed-constexpr",
                 "-I/opt/cutlass/include", f"-I{tmp}/stub_inc", f"-I{tmp}", cu, "-o", exe],
                text=True, capture_output=True,
            )
            if c.returncode != 0:
                out[label] = {"ok": False, "stderr": c.stderr[-1500:]}
                continue
            r = subprocess.run([exe], text=True, capture_output=True, timeout=60)
            out[label] = {"ok": r.returncode == 0, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}
    return out


@app.function(image=image, gpu="H100", timeout=300)
def run_fa_3309_h100() -> dict:
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        # 1. FP8 alignment trap test
        cu8 = os.path.join(tmp, "fa3309_fp8.cu")
        exe8 = os.path.join(tmp, "fa3309_fp8")
        open(cu8, "w").write(FA_3309_FP8_SRC)
        subprocess.run(
            ["nvcc", "-arch=sm_90a", "-std=c++20", "-O2", "--expt-relaxed-constexpr",
             "-I/opt/cutlass/include", cu8, "-o", exe8],
            check=True, text=True, capture_output=True,
        )
        r8 = subprocess.run([exe8], text=True, capture_output=True, timeout=60)
        res["fp8"] = r8.stdout.strip()

        # 2. FP32 ncu bank-conflict test (--clock-control none for Modal H100!)
        cu32 = os.path.join(tmp, "fa3309_fp32.cu")
        exe32 = os.path.join(tmp, "fa3309_fp32")
        open(cu32, "w").write(FA_3309_FP32_SRC)
        subprocess.run(
            ["nvcc", "-arch=sm_90a", "-std=c++20", "-O2", "--expt-relaxed-constexpr",
             "-I/opt/cutlass/include", cu32, "-o", exe32],
            check=True, text=True, capture_output=True,
        )
        ncu = subprocess.run(
            ["ncu", "--clock-control", "none",
             "--metrics", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
             "--csv", exe32],
            text=True, capture_output=True, timeout=120,
        )
        res["fp32_ncu_rc"] = ncu.returncode
        res["fp32_ncu_csv"] = "\n".join(ln for ln in ncu.stdout.splitlines() if "fa3309_fp32" in ln or "Metric Name" in ln)
    return res


@app.local_entrypoint()
def main():
    sgl_repo = os.path.join(REPO_ROOT, "third_party", "sglang")
    before_hdr = subprocess.check_output(["git", "-C", sgl_repo, "show", f"origin/main:{SGLANG_HDR_REL}"], text=True)
    after_hdr = subprocess.check_output(["git", "-C", sgl_repo, "show", f"fix-sm100-mxfp8-group-quant-padding:{SGLANG_HDR_REL}"], text=True)

    print("Launching B200 (SGLang#55537 2-expert BEFORE vs AFTER) and H100 (FA#3309 FP8 trap + FP32 ncu) in parallel...")
    f_sgl = run_sglang_55537_b200.spawn(before_hdr, after_hdr)
    f_fa = run_fa_3309_h100.spawn()

    r_sgl = f_sgl.get()
    r_fa = f_fa.get()
    print("\n=== SGLang#55537 on NVIDIA B200 ===")
    print(json.dumps(r_sgl, indent=2))
    print("\n=== FA#3309 on NVIDIA H100 ===")
    print(r_fa["fp8"])
    print("FP32 ncu rc:", r_fa["fp32_ncu_rc"])
    print(r_fa["fp32_ncu_csv"])

    out_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "sglang_fa_pr_reproducers.json")
    with open(out_path, "w") as f:
        json.dump({"sglang_55537_b200": r_sgl, "fa_3309_h100": r_fa}, f, indent=2)
    print(f"Saved to {out_path}")
