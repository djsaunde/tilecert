#!/usr/bin/env python3
"""
Full End-to-End Live NVIDIA H100 (`sm_90a`) Reproducer for `flashinfer-ai/flashinfer#10421`:
Compiles and executes the REAL `BatchPrefillWithPagedKVCacheKernelTraitsDispatched`
(`PrefillWithKVCacheKernel` + `SparseCollectiveMainloop`, `LEFT_SLIDING_WINDOW=true`,
`CAUSAL=true`, BF16, `HEAD_DIM=128`, `page_size=16`) comparing `origin/main` vs PR `#10421`!
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPARSE_ML_REL = "include/flashinfer/attention/hopper/sparse_mainloop.cuh"

app = modal.App("tilecert-fi-10421-e2e-h100")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "flashinfer", "include"),
        remote_path="/opt/flashinfer/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "include"),
        remote_path="/opt/cutlass/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "tools", "util", "include"),
        remote_path="/opt/cutlass/tools/util/include",
    )
)

DRIVER_CU = r"""
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda/cmath>
namespace cuda {
template <typename T>
struct fast_mod_div {
    T d;
    __host__ __device__ fast_mod_div(T d_ = 1) : d(d_) {}
    friend __host__ __device__ T operator/(T n, const fast_mod_div& f) { return n / f.d; }
};
}
#include <flashinfer/attention/hopper/default_params.cuh>
#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include <flashinfer/attention/hopper/variants.cuh>

using namespace flashinfer;

int main() {
    constexpr int QO_LEN = 512;
    constexpr int KV_LEN = 512;
    constexpr int PAGE_SIZE = 16;
    constexpr int NUM_PAGES = KV_LEN / PAGE_SIZE; // 32
    constexpr int NUM_HEADS = 1;
    constexpr int HEAD_DIM = 128;
    constexpr int WINDOW_LEFT = 128;
    constexpr int CTA_Q = 128;
    constexpr int CTA_KV = 128;
    constexpr int NUM_Q_TILES = QO_LEN / CTA_Q; // 4

    using DType = cutlass::bfloat16_t;
    using Params = BatchPrefillPagedParams<DType, DType, DType, int32_t>;
    using Traits = AttentionKernelTraits</*USE_TMA_LOAD_KV=*/false, HEAD_DIM, HEAD_DIM, CTA_Q, CTA_KV,
                                         /*NUM_STAGES=*/2, DType, DType, DType, int32_t, StandardAttention>;

    // Q = 0, K = 0 -> uniform attention over all valid (causal + SWA) KV tokens!
    // V[0..127] = NaN (representing expired/uninitialized KV tile 0 outside the sliding window!)
    // V[128..511] = 1.0f (valid KV tiles 1..3)
    // Note: get_swa_begin_kv_tile_idx subtracts 1 (utils.cuh:40), so for Q tile 3 (rows 384..511),
    // swa_begin_kv_tile_idx = 1 (valid finite V=1.0). Upstream sparse_mainloop.cuh:427 hardcodes tile 0,
    // loading V[0] = NaN into WGMMA -> 0.0 * NaN = NaN poisons all 16,384 outputs of Q tile 3!
    std::vector<DType> h_q(QO_LEN * NUM_HEADS * HEAD_DIM, DType(0.0f));
    std::vector<DType> h_k(KV_LEN * NUM_HEADS * HEAD_DIM, DType(0.0f));
    std::vector<DType> h_v(KV_LEN * NUM_HEADS * HEAD_DIM, DType(1.0f));
    for (int t = 0; t < 128; t++) {
        for (int d = 0; d < HEAD_DIM; d++) {
            h_v[t * HEAD_DIM + d] = DType(NAN);
        }
    }

    DType *d_q, *d_k, *d_v, *d_o;
    float *d_lse;
    cudaMalloc(&d_q, h_q.size() * sizeof(DType));
    cudaMalloc(&d_k, h_k.size() * sizeof(DType));
    cudaMalloc(&d_v, h_v.size() * sizeof(DType));
    cudaMalloc(&d_o, h_q.size() * sizeof(DType));
    cudaMalloc(&d_lse, QO_LEN * NUM_HEADS * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(DType), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(DType), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(DType), cudaMemcpyHostToDevice);
    cudaMemset(d_o, 0, h_q.size() * sizeof(DType));

    // Scheduler metadata for 1 sequence, 1 head, 4 Q-tiles (SAME_SCHEDULE_FOR_ALL_HEADS = true)
    std::vector<int32_t> h_work_indptr = {0, 1, 2, 3, 4};
    std::vector<int32_t> h_qo_tile_idx = {0, 1, 2, 3};
    std::vector<int32_t> h_head_idx = {0, 0, 0, 0};
    std::vector<int32_t> h_qo_indptr = {0, 0, 0, 0};
    std::vector<int32_t> h_kv_indptr = {0, 0, 0, 0};
    std::vector<int32_t> h_qo_lens = {QO_LEN, QO_LEN, QO_LEN, QO_LEN};
    std::vector<int32_t> h_kv_lens = {KV_LEN, KV_LEN, KV_LEN, KV_LEN};
    std::vector<int32_t> h_batch_idx = {0, 0, 0, 0};
    std::vector<int32_t> h_kv_indices(NUM_PAGES);
    for (int p = 0; p < NUM_PAGES; p++) h_kv_indices[p] = p;

    auto upload = [](const std::vector<int32_t>& v) {
        int32_t* p;
        cudaMalloc(&p, v.size() * sizeof(int32_t));
        cudaMemcpy(p, v.data(), v.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        return p;
    };

    Params params{};
    params.q_ptr = d_q;
    params.k_ptr = d_k;
    params.v_ptr = d_v;
    params.o_ptr = d_o;
    params.lse_ptr = d_lse;
    params.work_indptr = upload(h_work_indptr);
    params.qo_tile_indices = upload(h_qo_tile_idx);
    params.head_indices = upload(h_head_idx);
    params.qo_indptr = upload(h_qo_indptr);
    params.kv_indptr = upload(h_kv_indptr);
    params.kv_indices = upload(h_kv_indices);
    params.qo_lens = upload(h_qo_lens);
    params.kv_lens = upload(h_kv_lens);
    params.batch_indices = upload(h_batch_idx);
    params.additional_params.sm_scale = 1.0f / sqrtf((float)HEAD_DIM);
    params.q_stride_n = HEAD_DIM;
    params.k_stride_n = HEAD_DIM;
    params.v_stride_n = HEAD_DIM;
    params.o_stride_n = HEAD_DIM;
    params.q_stride_h = QO_LEN * HEAD_DIM;
    params.k_stride_h = KV_LEN * HEAD_DIM;
    params.v_stride_h = KV_LEN * HEAD_DIM;
    params.o_stride_h = QO_LEN * HEAD_DIM;
    params.nnz_qo = QO_LEN;
    params.k_page_stride = PAGE_SIZE * HEAD_DIM;
    params.v_page_stride = PAGE_SIZE * HEAD_DIM;
    params.num_qo_heads = NUM_HEADS;
    params.num_kv_heads = NUM_HEADS;
    params.group_size = 1;
    params.page_size = PAGE_SIZE;
    params.window_left = WINDOW_LEFT;
    params.causal = true;

    cudaError_t err = BatchPrefillWithPagedKVCacheKernelTraitsDispatched<
        Traits, /*LEFT_SLIDING_WINDOW=*/true, /*CAUSAL=*/true,
        /*SAME_SCHEDULE_FOR_ALL_HEADS=*/true, Params>(params, 0);
    cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaGetLastError();

    std::vector<DType> h_o(h_q.size());
    cudaMemcpy(h_o.data(), d_o, h_o.size() * sizeof(DType), cudaMemcpyDeviceToHost);

    // Check Q tile 3 (rows 384..511): exact reference is 1.0f for EVERY element!
    float max_err_tile3 = 0.0f;
    int bad_tile3 = 0, nan_tile3 = 0;
    for (int r = 384; r < 512; r++) {
        for (int d = 0; d < HEAD_DIM; d++) {
            float got = float(h_o[r * HEAD_DIM + d]);
            if (std::isnan(got)) { nan_tile3++; bad_tile3++; }
            else {
                float diff = fabsf(got - 1.0f);
                if (diff > max_err_tile3) max_err_tile3 = diff;
                if (diff > 0.05f) bad_tile3++;
            }
        }
    }
    printf("err=%s | Q_tile3(rows 384..511): sample_row384=%.3f sample_row448=%.3f expected=1.000 | nan_elems=%d/%d | bad_elems=%d/%d\n",
           cudaGetErrorName(err), float(h_o[384 * HEAD_DIM]), float(h_o[448 * HEAD_DIM]),
           nan_tile3, 128 * HEAD_DIM, bad_tile3, 128 * HEAD_DIM);
    return 0;
}
"""


@app.function(image=image, gpu="H100", timeout=300)
def run_e2e_h100(before_sparse_ml: str, after_sparse_ml: str) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        # Copy /opt/flashinfer/include/flashinfer/attention/hopper/sparse_mainloop.cuh via override dir
        for label, content in [("BEFORE", before_sparse_ml), ("AFTER", after_sparse_ml)]:
            ovr = os.path.join(tmp, f"ovr_{label}", "flashinfer", "attention", "hopper")
            os.makedirs(ovr, exist_ok=True)
            open(os.path.join(ovr, "sparse_mainloop.cuh"), "w").write(content)
            # Also overwrite directly in a copied include tree? Simpler: -I ovr_root comes BEFORE -I /opt/flashinfer/include!
            # Note: prefill_sm90.cuh includes "sparse_mainloop.cuh" with quotes (same directory), so copy prefill_sm90.cuh too or patch /opt/flashinfer/include directly!
            open("/opt/flashinfer/include/flashinfer/attention/hopper/sparse_mainloop.cuh", "w").write(content)
            cu = os.path.join(tmp, f"fi_swa_{label}.cu")
            exe = os.path.join(tmp, f"fi_swa_{label}")
            open(cu, "w").write(DRIVER_CU)
            c = subprocess.run(
                ["nvcc", "-arch=sm_90a", "-std=c++20", "-O2", "--expt-relaxed-constexpr", "--extended-lambda",
                 "-I/opt/flashinfer/include", "-I/opt/cutlass/include", "-I/opt/cutlass/tools/util/include",
                 cu, "-o", exe, "-lcuda"],
                text=True, capture_output=True,
            )
            if c.returncode != 0:
                out[label] = {"ok": False, "stderr": c.stderr[-2000:]}
                continue
            r = subprocess.run([exe], text=True, capture_output=True, timeout=60)
            out[label] = {"ok": r.returncode == 0, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}
    return out


@app.local_entrypoint()
def main():
    fi_repo = os.path.join(REPO_ROOT, "third_party", "flashinfer")
    before_ml = subprocess.check_output(["git", "-C", fi_repo, "show", f"origin/main:{SPARSE_ML_REL}"], text=True)
    after_ml = subprocess.check_output(["git", "-C", fi_repo, "show", f"fix-hopper-swa-mla-shfl-convert:{SPARSE_ML_REL}"], text=True)
    print("Running full end-to-end Hopper SWA PrefillWithKVCacheKernel on NVIDIA H100 (BEFORE vs AFTER)...")
    res = run_e2e_h100.remote(before_ml, after_ml)
    print(json.dumps(res, indent=2))
    out_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "fi_10421_e2e_h100.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved to {out_path}")
