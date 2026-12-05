#!/usr/bin/env python3
"""
TileCert — Systematic NVIDIA H100 Nsight Compute (`ncu`) Hardware Concordance Suite

Compiles 19 minimal 1-warp (32-thread) CUDA micro-kernels covering:
  - 14 shared-memory layouts (b32, b64, b128, ldmatrix.x4, broadcasts, SM90/SM100 atoms,
    real CUTLASS/FA3 bugs, and systematic swizzle mutations)
  - 5 global-memory layouts (coalesced u32/u128, +4B misaligned, stride-2, stride-8)

Profiles every kernel on Modal H100 via `ncu --clock-control=none --csv` and compares
exact hardware counters against TileCert's Lean 4 static verdicts & predicted excess
wavefronts / 32B sectors to verify 0% false positives and 0% false negatives.
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import tempfile

import modal

app = modal.App("tilecert-h100-ncu-concordance")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
)

CUDA_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

// Prevent compiler from eliminating loads by sinking into a per-lane output buffer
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

// ---------- SHARED-MEMORY BANK CONFLICT SUITE (14 kernels) ----------

__global__ void smem_b32_linear_clean(uint32_t* out) {
    __shared__ uint32_t smem[1024];
    unsigned l = lane_id();
    smem[l] = l + 1u;
    __syncthreads();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b32_broadcast_clean(uint32_t* out) {
    __shared__ uint32_t smem[1024];
    unsigned l = lane_id();
    smem[l] = l + 1u;
    __syncthreads();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l / 4u]); // 4-way word broadcast -> 0 conflicts!
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b32_stride2_2way(uint32_t* out) {
    __shared__ uint32_t smem[1024];
    unsigned l = lane_id();
    smem[l * 2u] = l + 1u;
    __syncthreads();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l * 2u]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b32_stride32_32way(uint32_t* out) {
    __shared__ uint32_t smem[1024];
    unsigned l = lane_id();
    smem[l * 32u] = l + 1u;
    __syncthreads();
    uint32_t v;
    uint32_t p = smem_u32_ptr(&smem[l * 32u]);
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b64_linear_clean(uint64_t* out) {
    __shared__ uint64_t smem[512];
    unsigned l = lane_id();
    smem[l] = l + 1ull;
    __syncthreads();
    uint64_t v;
    uint32_t p = smem_u32_ptr(&smem[l]);
    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b64_stride2_2way(uint64_t* out) {
    __shared__ uint64_t smem[512];
    unsigned l = lane_id();
    smem[l * 2u] = l + 1ull;
    __syncthreads();
    uint64_t v;
    uint32_t p = smem_u32_ptr(&smem[l * 2u]);
    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(p));
    out[l] = v;
}

__global__ void smem_b128_sw343_clean(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(3u, 4u, 3u, l * 128u);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_b128_sw344_cutlass_bug(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(3u, 4u, 4u, l * 128u);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_b128_sw243_mutated(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(2u, 4u, 3u, l * 128u);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_b128_sw043_noswizzle(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t off = l * 128u;
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_b128_sw222_fa3_fp32_bug(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t off = swizzle_apply(2u, 4u, 2u, l * 128u); // element Sw<2,2,2> on FP32 = byte Sw<2,4,2>
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_b128_sw252_sm100_clean(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    uint32_t lin = ((l & 3u) * 128u) + ((l & 4u) * 4u) + ((l & 24u) * 64u);
    uint32_t off = swizzle_apply(2u, 5u, 2u, lin);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_ldmatrix_x4_sw333_clean(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    // Element-space Sw<3,3,3> on FP16 = byte-space Sw<3,4,3>
    uint32_t off = swizzle_apply(3u, 4u, 3u, l * 128u);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

__global__ void smem_ldmatrix_x4_hstu_bug(uint4* out) {
    alignas(16) __shared__ uint8_t smem[4096];
    unsigned l = lane_id();
    // HSTU PISL Sw<3,4,3> on FP16 = byte-space Sw<3,5,3> -> 2-way conflict!
    uint32_t off = swizzle_apply(3u, 5u, 3u, l * 128u);
    *(uint4*)(smem + off) = make_uint4(l, l, l, l);
    __syncthreads();
    uint32_t a, b, c, d;
    uint32_t p = smem_u32_ptr(smem + off);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p));
    out[l] = make_uint4(a, b, c, d);
}

// ---------- GLOBAL-MEMORY 32B-SECTOR COALESCING SUITE (5 kernels) ----------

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

__global__ void gmem_stride2_u32_8sec(const uint32_t* in, uint32_t* out) {
    unsigned l = lane_id();
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(in + l * 2u));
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
    uint64_t *d_out64;
    uint4 *d_in128, *d_out128;
    cudaMalloc(&d_in32, 4096 * sizeof(uint32_t));
    cudaMalloc(&d_out32, 128 * sizeof(uint32_t));
    cudaMalloc(&d_out64, 128 * sizeof(uint64_t));
    cudaMalloc(&d_in128, 256 * sizeof(uint4));
    cudaMalloc(&d_out128, 128 * sizeof(uint4));
    cudaMemset(d_in32, 1, 4096 * sizeof(uint32_t));
    cudaMemset(d_in128, 1, 256 * sizeof(uint4));

    smem_b32_linear_clean<<<1, 32>>>(d_out32);
    smem_b32_broadcast_clean<<<1, 32>>>(d_out32);
    smem_b32_stride2_2way<<<1, 32>>>(d_out32);
    smem_b32_stride32_32way<<<1, 32>>>(d_out32);
    smem_b64_linear_clean<<<1, 32>>>(d_out64);
    smem_b64_stride2_2way<<<1, 32>>>(d_out64);
    smem_b128_sw343_clean<<<1, 32>>>(d_out128);
    smem_b128_sw344_cutlass_bug<<<1, 32>>>(d_out128);
    smem_b128_sw243_mutated<<<1, 32>>>(d_out128);
    smem_b128_sw043_noswizzle<<<1, 32>>>(d_out128);
    smem_b128_sw222_fa3_fp32_bug<<<1, 32>>>(d_out128);
    smem_b128_sw252_sm100_clean<<<1, 32>>>(d_out128);
    smem_ldmatrix_x4_sw333_clean<<<1, 32>>>(d_out128);
    smem_ldmatrix_x4_hstu_bug<<<1, 32>>>(d_out128);

    gmem_coalesced_u32_4sec<<<1, 32>>>(d_in32, d_out32);
    gmem_coalesced_u128_16sec<<<1, 32>>>(d_in128, d_out128);
    gmem_misaligned_plus4_5sec<<<1, 32>>>(d_in32, d_out32);
    gmem_stride2_u32_8sec<<<1, 32>>>(d_in32, d_out32);
    gmem_stride8_u32_32sec<<<1, 32>>>(d_in32, d_out32);

    cudaDeviceSynchronize();
    return 0;
}
"""


@app.function(image=image, gpu="H100", timeout=600)
def run_h100_ncu() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cu_path = os.path.join(tmp, "concordance.cu")
        bin_path = os.path.join(tmp, "concordance")
        with open(cu_path, "w") as f:
            f.write(CUDA_BENCH_SRC)
        c = subprocess.run(
            ["nvcc", "-O2", "-arch=sm_90", cu_path, "-o", bin_path],
            text=True, capture_output=True,
        )
        if c.returncode != 0:
            return {"error": f"nvcc failed: {c.stderr}"}

        metrics = ",".join([
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
        ])
        ncu = subprocess.run(
            ["ncu", "--clock-control=none", "--csv", "--metrics", metrics, bin_path],
            text=True, capture_output=True,
        )
        if ncu.returncode != 0:
            return {"error": f"ncu failed (rc={ncu.returncode}): {ncu.stderr}\n{ncu.stdout}"}

        # Parse CSV rows from ncu stdout
        csv_lines = [ln for ln in ncu.stdout.splitlines() if ln.startswith('"')]
        reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
        results: dict[str, dict[str, float]] = {}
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
        return {"gpu": gpu_name, "results": results}


@app.local_entrypoint()
def main():
    out = run_h100_ncu.remote()
    if "error" in out:
        raise RuntimeError(out["error"])
    gpu = out["gpu"]
    res = out["results"]

    # Ground-truth predictions from TileCert's Lean 4 BankModel & CoalesceModel:
    # smem: (expected_conflicts_excess_wf, expected_total_ld_wavefronts)
    smem_expected = {
        "smem_b32_linear_clean":         (0, 1),
        "smem_b32_broadcast_clean":      (0, 1),
        "smem_b32_stride2_2way":         (1, 2),
        "smem_b32_stride32_32way":       (31, 32),
        "smem_b64_linear_clean":         (0, 2),
        "smem_b64_stride2_2way":         (2, 4),
        "smem_b128_sw343_clean":         (0, 4),
        "smem_b128_sw344_cutlass_bug":   (4, 8),
        "smem_b128_sw243_mutated":       (4, 8),
        "smem_b128_sw043_noswizzle":     (28, 32),
        "smem_b128_sw222_fa3_fp32_bug":  (12, 16),
        "smem_b128_sw252_sm100_clean":   (0, 4),
        "smem_ldmatrix_x4_sw333_clean":  (0, 4),
        "smem_ldmatrix_x4_hstu_bug":     (4, 8),
    }
    gmem_expected = {
        "gmem_coalesced_u32_4sec":     4,
        "gmem_coalesced_u128_16sec":   16,
        "gmem_misaligned_plus4_5sec":  5,
        "gmem_stride2_u32_8sec":       8,
        "gmem_stride8_u32_32sec":      32,
    }

    print(f"=== TileCert vs NVIDIA {gpu} Nsight Compute (`ncu`) Concordance ===")
    print("\n--- Shared-Memory Bank Conflicts (14 kernels) ---")
    exact_matches = 0
    verdict_matches = 0
    rows_out = []
    for k, (exp_conf, exp_wf) in smem_expected.items():
        m = res.get(k, {})
        got_conf = int(m.get("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", -1))
        got_wf = int(m.get("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum", -1))
        v_ok = (exp_conf == 0) == (got_conf == 0)
        e_ok = (exp_conf == got_conf) and (exp_wf == got_wf)
        verdict_matches += int(v_ok)
        exact_matches += int(e_ok)
        print(f"  {k:32s} | Lean: conf={exp_conf:2d} wf={exp_wf:2d} | H100 ncu: conf={got_conf:2d} wf={got_wf:2d} | verdict={'OK' if v_ok else 'MISMATCH'} exact={'EXACT' if e_ok else 'DIFF'}")
        rows_out.append({"kernel": k, "kind": "smem", "lean_conf": exp_conf, "lean_wf": exp_wf, "ncu_conf": got_conf, "ncu_wf": got_wf, "verdict_ok": v_ok, "exact_ok": e_ok})

    print("\n--- Global-Memory 32B-Sector Coalescing (5 kernels) ---")
    g_exact = 0
    for k, exp_sec in gmem_expected.items():
        m = res.get(k, {})
        got_sec = int(m.get("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", -1))
        got_req = int(m.get("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", -1))
        ok = (exp_sec == got_sec)
        g_exact += int(ok)
        print(f"  {k:32s} | Lean: sectors={exp_sec:2d} | H100 ncu: sectors={got_sec:2d} reqs={got_req:2d} | {'EXACT' if ok else 'DIFF'}")
        rows_out.append({"kernel": k, "kind": "gmem", "lean_sectors": exp_sec, "ncu_sectors": got_sec, "ncu_reqs": got_req, "exact_ok": ok})

    print(f"\nSUMMARY: SMEM verdict concordance={verdict_matches}/14, SMEM exact counter match={exact_matches}/14, GMEM exact sector match={g_exact}/5")
    out_path = os.path.join(os.path.dirname(__file__), "h100_ncu_concordance.json")
    with open(out_path, "w") as f:
        json.dump({"gpu": gpu, "rows": rows_out}, f, indent=2)
    print(f"Saved results to {out_path}")
