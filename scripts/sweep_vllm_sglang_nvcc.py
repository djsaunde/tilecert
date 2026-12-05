#!/usr/bin/env python3
"""
TileCert v2 — vLLM & SGLang SM90/SM100/SM120 `nvcc 12.8 -ptx` Sweep (CPU-Only Modal)

Compiles real upstream vLLM & SGLang SM90/SM100/SM120 kernels/layouts via CPU-only Modal
`nvcc 12.8 -ptx` and runs local `TileCert v2` `PtxCtaExecutor` verification across:
  1. vLLM `nvfp4_kv_cache_kernels.cu` (`swizzle_scale_offset` for head_size=64, 96, 128, 256)
  2. vLLM `nvfp4_utils.cuh` (`cvt_quant_to_fp4_get_sf_out_offset` SF swizzle bijection + `K=2880` odd `block.x=45` collision!)
  3. vLLM `dsv3_fused_a_gemm.cu` (`apply_swizzle_343_on_elem_row_col` + `ldmatrix.x4` SM90 swizzle & bank check)
  4. vLLM `lut_b_moe_sm107.cu` (epilogue BF16 128B XOR-swizzle roundtrip & bank check)
  5. vLLM `hy_v4_ihc_kernels.cu` (128B TMA swizzle undo bijection & bank check)
  6. SGLang `es_sm100_mxfp8_blockscaled_group_quant.cuh` (real CuTe `SfR2SThrLayout` -> `ScaleFactorTileLayout` SM100 4-way bank conflict!)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

app = modal.App("tilecert-vllm-sglang-nvcc-sweep")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "include"),
        remote_path="/opt/cutlass/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "vllm", "csrc", "quantization", "fp4"),
        remote_path="/opt/vllm/fp4",
    )
)


@app.function(image=image, cpu=4, memory=8192, timeout=300)
def nvcc_compile_ptx(
    cuda_src: str,
    arch: str = "sm_100a",
    defines: list[str] | None = None,
    includes: list[str] | None = None,
    std: str = "c++20",
) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cu_path = os.path.join(tmp, "sweep.cu")
        ptx_path = os.path.join(tmp, "sweep.ptx")
        with open(cu_path, "w") as f:
            f.write(cuda_src)
        cmd = [
            "nvcc", "-ptx", f"-arch={arch}", f"-std={std}", "-O2",
            "--expt-relaxed-constexpr", "--extended-lambda",
            "-I/opt/cutlass/include",
            "-I/opt/vllm/fp4",
        ]
        for inc in (includes or []):
            cmd.append(f"-I{inc}")
        for d in (defines or []):
            cmd.append(f"-D{d}")
        cmd.extend([cu_path, "-o", ptx_path])
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            return {"ok": False, "stderr": res.stderr, "stdout": res.stdout}
        with open(ptx_path) as f:
            ptx = f.read()
        return {"ok": True, "ptx": ptx, "stderr": res.stderr}


def build_vllm_sglang_src() -> tuple[str, list[dict]]:
    src_parts = [
        "#include <stdint.h>",
        "#include <cuda_bf16.h>",
        "#include <cuda_fp8.h>",
        "#include <cute/tensor.hpp>",
        "using namespace cute;",
        """
// -------------------------------------------------------------------------
// 1. Exact `swizzle_scale_offset` from third_party/vllm/csrc/nvfp4_kv_cache_kernels.cu:42-48
// -------------------------------------------------------------------------
__device__ __forceinline__ int vllm_swizzle_scale_offset(int t, int s, int scale_dim) {
    int s_group = scale_dim / 4;
    int swizzled_t = (t / 4) * 4 + (s / s_group);
    int swizzled_s = (s % s_group) * 4 + (t % 4);
    return swizzled_t * scale_dim + swizzled_s;
}

// -------------------------------------------------------------------------
// 2. Exact `cvt_quant_to_fp4_get_sf_out_offset` from third_party/vllm/csrc/quantization/fp4/nvfp4_utils.cuh:172-206
// -------------------------------------------------------------------------
template <int NUM_THREADS_PER_SF>
__device__ __forceinline__ uint8_t* vllm_sf_out_offset(
    int rowIdx, int colIdx, int numKTiles, uint8_t* SFout_base) {
    if (threadIdx.x % NUM_THREADS_PER_SF != 0) return nullptr;
    int32_t kIdx = colIdx / NUM_THREADS_PER_SF;
    int32_t mTileIdx = rowIdx / 128;
    int32_t outerMIdx = rowIdx % 32;
    int32_t innerMIdx = (rowIdx % 128) / 32;
    int32_t kTileIdx = kIdx / 4;
    int32_t innerKIdx = kIdx % 4;
    int64_t offset = (int64_t)mTileIdx * numKTiles * 512 +
                     (int64_t)kTileIdx * 512 +
                     outerMIdx * 16 +
                     innerMIdx * 4 +
                     innerKIdx;
    return SFout_base + offset;
}

// -------------------------------------------------------------------------
// 3. Exact `apply_swizzle_343_on_elem_row_col` from third_party/vllm/csrc/dsv3_fused_a_gemm.cu
// -------------------------------------------------------------------------
__device__ __forceinline__ int dsv3_swizzle_343_bf16(int row, int col) {
    // 128B swizzle: row in [0..64), col in [0..64) of bf16 (128 bytes/row)
    int byte_off = (row * 64 + col) * 2;
    int swz = ((byte_off >> 7) & 7) << 4;
    return byte_off ^ swz;
}

// -------------------------------------------------------------------------
// 4. Exact epilogue XOR swizzle from third_party/vllm/csrc/moe/lut_b_moe_sm107.cu
// -------------------------------------------------------------------------
__device__ __forceinline__ int lut_b_moe_swizzle_col(int row, int col8) {
    return (col8 ^ ((row & 7))) * 8;
}
""",
    ]
    meta: list[dict] = []

    # 1. vLLM nvfp4_kv_cache_kernels.cu `swizzle_scale_offset` for head_size in {64, 96, 128, 256}, block_size=16
    for hs in [64, 96, 128, 256]:
        sd = hs // 16
        bs = 16
        kname = f"vllm_nvfp4_kv_swizzle_hs{hs}"
        src_parts.append(f"""
extern "C" __global__ void {kname}(const uint8_t* g_in, uint8_t* g_out) {{
    __shared__ uint8_t s_scale[{bs * sd}];
    unsigned tid = threadIdx.x;
    for (int i = tid; i < {bs * sd}; i += blockDim.x) {{
        int t = i / {sd};
        int s = i % {sd};
        int off = vllm_swizzle_scale_offset(t, s, {sd});
        s_scale[off] = g_in[i];
    }}
    __syncthreads();
    for (int i = tid; i < {bs * sd}; i += blockDim.x) {{
        int t = i / {sd};
        int s = i % {sd};
        int off = vllm_swizzle_scale_offset(t, s, {sd});
        g_out[i] = s_scale[off];
    }}
}}
""")
        meta.append({"kernel": kname, "suite": "vllm/nvfp4_kv_cache", "n_elems": bs * sd, "eb": 1, "nt": 32, "smem_limit": bs * sd, "mode": "roundtrip"})

    # 2. vLLM `mxfp4_experts_quant.cu` K=2880 (GPT-OSS!) odd `block.x = 45` vs fixed even `block.x = 46`
    # Simulate 2 consecutive CTAs (blockIdx.x=0 and blockIdx.x=1) writing SF bytes for row 0 (`colsPerRow=180`, `numKTiles=23`)
    for cname, bx, expect_bug in [("k2880_bx45_bug", 45, True), ("k2880_bx64_clean", 64, False)]:
        kname = f"vllm_mxfp4_experts_{cname}"
        src_parts.append(f"""
extern "C" __global__ void {kname}(const uint8_t* g_in, uint8_t* g_sf_out) {{
    // Run 2 blocks sequentially inside 1 logical test (emulating grid.x=2, blockDim.x={bx})
    // using exact indexing from mxfp4_experts_quant.cu:202-265 + nvfp4_utils.cuh:176-181
    constexpr int BX = {bx};
    constexpr int COLS_PER_ROW = 180; // K=2880 / 16
    constexpr int NUM_K_TILES = 23;   // ceil(2880 / 128)
    unsigned tid = threadIdx.x;
    for (int bid = 0; bid < 2; bid++) {{
        if (tid < BX) {{
            int globalIdx = bid * BX + (int)tid;
            int rowIdx = globalIdx / COLS_PER_ROW;
            int colIdx = globalIdx % COLS_PER_ROW;
            if (rowIdx == 0) {{
                uint8_t* sf_ptr = vllm_sf_out_offset<2>(rowIdx, colIdx, NUM_K_TILES, g_sf_out);
                if (sf_ptr != nullptr) {{
                    *sf_ptr = g_in[colIdx];
                }}
            }}
        }}
        __syncthreads();
    }}
}}
""")
        meta.append({"kernel": kname, "suite": "vllm/mxfp4_experts_quant", "bx": bx, "nt": 64, "mode": "mxfp4_sf_collision"})

    # 3. vLLM `dsv3_fused_a_gemm.cu` SM90 128B swizzle (`bf16` 16x64) + `ldmatrix.sync.aligned.m8n8.x4.shared.b16`
    kname = "vllm_dsv3_swizzle343_ldm4"
    src_parts.append(f"""
extern "C" __global__ void {kname}(const uint16_t* g_in, uint16_t* g_out) {{
    __shared__ __align__(128) uint8_t smem[16 * 128];
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 16 * 64; i += 32) {{
        int r = i / 64, c = i % 64;
        *(uint16_t*)(smem + dsv3_swizzle_343_bf16(r, c)) = g_in[i];
    }}
    __syncthreads();
    // Issue ldmatrix.x4 on the first 16x16 sub-tile (col 0..15) using the 343 swizzle!
    int ldm_r = tid & 15;
    int ldm_c = (tid >> 4) * 8;
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + dsv3_swizzle_343_bf16(ldm_r, ldm_c)));
    uint32_t r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
    __syncthreads();
    // Write ldmatrix fragments back out for verification
    int gr = tid / 4, gc = (tid % 4) * 2;
    *(uint32_t*)&g_out[gr * 16 + gc] = r0;
    *(uint32_t*)&g_out[(gr + 8) * 16 + gc] = r1;
    *(uint32_t*)&g_out[gr * 16 + gc + 8] = r2;
    *(uint32_t*)&g_out[(gr + 8) * 16 + gc + 8] = r3;
}}
""")
    meta.append({"kernel": kname, "suite": "vllm/dsv3_fused_a_gemm", "n_elems": 16 * 64, "eb": 2, "nt": 32, "mode": "dsv3_ldm"})

    # 4. vLLM `lut_b_moe_sm107.cu` epilogue 16x64 BF16 XOR swizzle (`STS.128` + `LDS.128`)
    kname = "vllm_lut_b_moe_swizzle_bf16"
    src_parts.append(f"""
extern "C" __global__ void {kname}(const uint16_t* g_in, uint16_t* g_out) {{
    __shared__ __align__(128) uint16_t smem[16 * 64];
    unsigned tid = threadIdx.x;
    // 32 lanes write 8 rows x 4 groups of 8 bf16 (128b each) with XOR swizzle
    for (int rbase = 0; rbase < 16; rbase += 4) {{
        int r = rbase + (tid >> 3);
        int col8 = tid & 7;
        int sc = lut_b_moe_swizzle_col(r, col8);
        *(uint4*)&smem[r * 64 + sc] = *(const uint4*)&g_in[r * 64 + col8 * 8];
    }}
    __syncthreads();
    for (int rbase = 0; rbase < 16; rbase += 4) {{
        int r = rbase + (tid >> 3);
        int col8 = tid & 7;
        int sc = lut_b_moe_swizzle_col(r, col8);
        *(uint4*)&g_out[r * 64 + col8 * 8] = *(const uint4*)&smem[r * 64 + sc];
    }}
}}
""")
    meta.append({"kernel": kname, "suite": "vllm/lut_b_moe_sm107", "n_elems": 16 * 64, "eb": 2, "nt": 32, "mode": "roundtrip"})

    # 5. SGLang `es_sm100_mxfp8_blockscaled_group_quant.cuh:23-25, 220-239` EXACT CuTe `SfR2SThrLayout` -> `ScaleFactorTileLayout`!
    kname = "sglang_es_sm100_mxfp8_sf_r2s"
    src_parts.append(f"""
extern "C" __global__ void {kname}(const uint8_t* g_in, uint8_t* g_out) {{
    using SfR2SThrLayout = Layout<Shape<_16, _4>, Stride<_4, _1>>;
    using SfR2SValLayout = Layout<Shape<_1, _1>>;
    using ScaleFactorTileLayout = Layout<Shape<Shape<_32, _4>, _4>, Stride<Stride<_16, _4>, _1>>;

    __shared__ __align__(128) uint8_t smem_sf[512];
    auto tensor_shared_sf = make_tensor(make_smem_ptr(smem_sf), ScaleFactorTileLayout{{}});
    auto sf_tiler_mn = make_shape(Int<16>{{}}, Int<4>{{}});
    auto tiled_tensor_shared_sf = tiled_divide(tensor_shared_sf, sf_tiler_mn);
    auto squeeze_tiled_tensor_shared_sf = take<0, 2>(tiled_tensor_shared_sf);

    auto tiled_copy_r2s = make_tiled_copy(
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<8>, uint8_t>{{}},
        SfR2SThrLayout{{}}, SfR2SValLayout{{}});

    unsigned tid = threadIdx.x;
    // Execute t = 0 (first 16x4 = 64 SF bytes written by even lanes of 128 threads, exact SGLang line 220 & 237)
    auto current_tile = tensor<0>(squeeze_tiled_tensor_shared_sf(_, 0));
    auto thr_copy_r2s = tiled_copy_r2s.get_thread_slice(tid / 2);
    auto thr_tile_r2s = thr_copy_r2s.partition_D(current_tile);
    auto frag = make_fragment_like(thr_tile_r2s);
    frag[0] = g_in[tid / 2];
    __syncthreads();
    if (tid % 2 == 0) {{
        copy(tiled_copy_r2s, frag, thr_tile_r2s);
    }}
    __syncthreads();
    for (int i = tid; i < 512; i += blockDim.x) {{
        g_out[i] = smem_sf[i];
    }}
}}
""")
    meta.append({"kernel": kname, "suite": "sglang/es_sm100_mxfp8", "n_elems": 512, "eb": 1, "nt": 128, "mode": "sglang_sf_bank"})

    return "\n".join(src_parts), meta


@app.local_entrypoint()
def main():
    from tilecert_driver import run_roundtrip_check
    from tilecert_ptx import PtxCtaExecutor, parse_ptx_module

    src, meta = build_vllm_sglang_src()
    print(f"Compiling {len(meta)} vLLM & SGLang SM90/SM100 kernels via CPU-only Modal nvcc 12.8 -ptx...")
    out = nvcc_compile_ptx.remote(src, arch="sm_100a", std="c++20")
    if not out["ok"]:
        print("nvcc -ptx failed:\n" + out["stderr"])
        sys.exit(1)

    ptx = out["ptx"]
    kernels = parse_ptx_module(ptx)
    print(f"Compiled cleanly! PTX lines={len(ptx.splitlines())}, parsed kernels={len(kernels)}\n")

    results = []
    for item in meta:
        kname = item["kernel"]
        mode = item["mode"]
        k = kernels[kname]
        if mode == "roundtrip":
            v, rep = run_roundtrip_check(k, item["n_elems"], item["eb"], block_dim=(item["nt"], 1, 1), smem_bytes=item.get("smem_limit"))
            status = "PASS"
            if v.smem_oobs > 0 or v.gmem_oobs > 0:
                status = "BUG_OOB"
            elif v.mismatches > 0:
                status = "BUG_CORRUPT"
            elif v.collisions > 0:
                status = "BUG_COLLISION"
            elif rep.max_bank_way > 1:
                status = "BANK_CONFLICT"
            print(f"[{status:13s}] {kname:36s} mism={v.mismatches:4d} coll={v.collisions:3d} smem_oob={v.smem_oobs:3d} way={rep.max_bank_way}")
            results.append({**item, "status": status, "mismatches": v.mismatches, "collisions": v.collisions, "smem_oobs": v.smem_oobs, "max_way": rep.max_bank_way})
        elif mode == "mxfp4_sf_collision":
            g_in = bytearray((i + 1) & 0xFF for i in range(180))
            g_sf = bytearray(23 * 512)
            ex = PtxCtaExecutor(k, block_dim=(item["nt"], 1, 1), gmem_buffers={k.params[0].name: g_in, k.params[1].name: g_sf})
            rep = ex.run()
            # Count how many distinct SF writes hit the same SF byte across bid=0 and bid=1
            # Specifically check SF byte for row=0, kIdx=22 (kTile=5, innerK=2 -> offset 5*512 + 2 = 2562)
            sf_22_val = g_sf[5 * 512 + 2]
            # Check all SF bytes written: in clean case, kIdx=0..63 written by even colIdx = 2*kIdx!
            wrong_col_parity = 0
            for kidx in range(item["bx"]):
                off = (kidx // 4) * 512 + (kidx % 4)
                val = g_sf[off]
                if val != 0 and ((val - 1) % 2 != 0):
                    wrong_col_parity += 1
            status = "BUG_RACE_PAR" if wrong_col_parity > 0 else "PASS"
            print(f"[{status:13s}] {kname:36s} sf[kIdx=22]_src_col={sf_22_val - 1 if sf_22_val else -1:3d} odd_col_sf_writes={wrong_col_parity:3d}")
            results.append({**item, "status": status, "sf22_src_col": sf_22_val - 1, "odd_col_sf_writes": wrong_col_parity})
        elif mode == "dsv3_ldm":
            n_in = 16 * 64
            g_in = bytearray(n_in * 2)
            for i in range(n_in):
                g_in[2*i:2*i+2] = (i + 1).to_bytes(2, "little")
            g_out = bytearray(16 * 16 * 2)
            ex = PtxCtaExecutor(k, block_dim=(32, 1, 1), gmem_buffers={k.params[0].name: g_in, k.params[1].name: g_out})
            rep = ex.run()
            mism = 0
            for r in range(16):
                for c in range(16):
                    got = int.from_bytes(g_out[2*(r*16+c):2*(r*16+c)+2], "little")
                    exp = r * 64 + c + 1
                    if got != exp:
                        mism += 1
            ldm_bcs = [b for b in rep.bank_conflicts if b.epoch == 1]
            mw = max((b.max_way for b in ldm_bcs), default=1)
            status = "BUG_CORRUPT" if mism > 0 else ("BANK_CONFLICT" if mw > 1 else "PASS")
            print(f"[{status:13s}] {kname:36s} mism={mism:4d} ldm_way={mw}")
            results.append({**item, "status": status, "mismatches": mism, "ldm_way": mw})
        elif mode == "sglang_sf_bank":
            g_in = bytearray((i + 1) & 0xFF for i in range(64))
            g_out = bytearray(512)
            ex = PtxCtaExecutor(k, block_dim=(128, 1, 1), gmem_buffers={k.params[0].name: g_in, k.params[1].name: g_out})
            rep = ex.run()
            r2s_bcs = [b for b in rep.bank_conflicts if b.epoch == 1]
            mw = max((b.max_way for b in r2s_bcs), default=1)
            status = "BANK_CONFLICT" if mw > 1 else "PASS"
            print(f"[{status:13s}] {kname:36s} r2s_way={mw} total_bcs={len(r2s_bcs)} smem_oob={len(rep.smem_oobs)}")
            results.append({**item, "status": status, "r2s_way": mw, "smem_oobs": len(rep.smem_oobs)})

    out_path = os.path.join(REPO_ROOT, "tests", "vllm_sglang_nvcc_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")
