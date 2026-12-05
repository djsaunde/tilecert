#!/usr/bin/env python3
"""
TileCert v2 — Hopper (`sm_90a`) & Blackwell (`sm_100a`) `nvcc -ptx` Sweep (CPU-Only Modal!)

Uses a **CPU-only** Modal container with NVIDIA CUDA 12.8 (`nvcc -ptx`, ZERO GPU needed!)
to compile `nvcc`-only Hopper (`KITTENS_HOPPER`, `sm_90a`) headers (`stmatrix`, `fp8e4m3`,
`fp8e5m2`, `st_descriptor`, `warpgroup::load/store`) into real `-O2` NVPTX, then executes
the returned PTX locally through `TileCert v2`'s `PtxCtaExecutor`!
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

app = modal.App("tilecert-nvcc-ptx-cpu-compiler")

# CPU-only container (NO GPU attached!) with CUDA 12.8 `nvcc` + ThunderKittens headers
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "ThunderKittens", "include"),
        remote_path="/opt/tk/include",
    )
)


@app.function(image=image, cpu=4, memory=8192, timeout=300)
def nvcc_compile_ptx(
    cuda_src: str,
    arch: str = "sm_90a",
    defines: list[str] | None = None,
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
            "-I/opt/tk/include",
        ]
        for d in (defines or []):
            cmd.append(f"-D{d}")
        cmd.extend([cu_path, "-o", ptx_path])
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            return {"ok": False, "stderr": res.stderr, "stdout": res.stdout}
        with open(ptx_path) as f:
            ptx = f.read()
        return {"ok": True, "ptx": ptx, "stderr": res.stderr}


def build_hopper_tk_sweep_src() -> tuple[str, list[tuple[str, str, int, int, int, int | None]]]:
    """Build Hopper (`KITTENS_HOPPER`, `sm_90a`) template-matrix sweep covering stmatrix & FP8!"""
    blocks = ["#include <kittens.cuh>", "using namespace kittens;"]
    meta: list[tuple[str, str, int, int, int, int | None]] = []

    # 1. Hopper `stmatrix.sync.aligned.m8n8.x4[.trans]` (`bf16`/`half` row & col × swizzle × swizzle_bytes)
    s2r_cases = [
        # (name, dtype, raw_t, eb, R, C, rt_layout, swizzle, sw_bytes)
        ("bf_16x16_row_sw_def",   "bf16",    "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "true",  0),
        ("bf_16x16_row_nosw",     "bf16",    "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "false", 0),
        ("bf_16x32_row_sw_def",   "bf16",    "uint16_t", 2, 16, 32, "ducks::rt_layout::row", "true",  0),
        ("bf_16x32_row_sw32",     "bf16",    "uint16_t", 2, 16, 32, "ducks::rt_layout::row", "true",  32),
        ("bf_16x16_col_sw_def",   "bf16",    "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "true",  0),
        ("bf_16x16_col_nosw",     "bf16",    "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "false", 0),
        ("bf_16x32_col_sw_def",   "bf16",    "uint16_t", 2, 16, 32, "ducks::rt_layout::col", "true",  0),
        ("bf_16x32_col_sw32",     "bf16",    "uint16_t", 2, 16, 32, "ducks::rt_layout::col", "true",  32),
        ("hf_16x16_row_sw_def",   "half",    "uint16_t", 2, 16, 16, "ducks::rt_layout::row", "true",  0),
        ("hf_16x16_col_sw_def",   "half",    "uint16_t", 2, 16, 16, "ducks::rt_layout::col", "true",  0),
        # Hopper FP8 (`fp8e4m3`, `fp8e5m2`) row-major with ldsm4 + stsm4!
        ("fp8e4m3_16x32_row_sw_def", "fp8e4m3", "uint8_t", 1, 16, 32, "ducks::rt_layout::row", "true",  0),
        ("fp8e4m3_16x32_row_nosw",   "fp8e4m3", "uint8_t", 1, 16, 32, "ducks::rt_layout::row", "false", 0),
        ("fp8e4m3_16x64_row_sw_def", "fp8e4m3", "uint8_t", 1, 16, 64, "ducks::rt_layout::row", "true",  0),
        ("fp8e4m3_16x64_row_sw32",   "fp8e4m3", "uint8_t", 1, 16, 64, "ducks::rt_layout::row", "true",  32),
        ("fp8e4m3_16x64_row_nosw",   "fp8e4m3", "uint8_t", 1, 16, 64, "ducks::rt_layout::row", "false", 0),
        ("fp8e4m3_16x128_row_sw_def","fp8e4m3", "uint8_t", 1, 16, 128,"ducks::rt_layout::row", "true",  0),
        ("fp8e5m2_16x32_row_sw_def", "fp8e5m2", "uint8_t", 1, 16, 32, "ducks::rt_layout::row", "true",  0),
        ("fp8e5m2_16x64_row_sw_def", "fp8e5m2", "uint8_t", 1, 16, 64, "ducks::rt_layout::row", "true",  0),
    ]
    for cname, dt, rt_raw, eb, R, C, lay, sw, swb in s2r_cases:
        kname = f"tk_sm90_s2r_{cname}"
        st_ty = f"st<{dt}, {R}, {C}, {sw}, {swb}>"
        st_ref = f"st<{dt}, {R}, {C}, true, 0>"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {rt_raw}* g_in, {rt_raw}* g_out) {{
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
        meta.append((kname, "sm90/tile/s2r", R * C, eb, 32, None))

    # 2. Hopper `warpgroup::load/store` on `fp8e4m3` tiles (`16x64` OOB vs `32x64` clean!)
    for cname, grp, nt, R, C in [
        ("warp_fp8_16x32", "warp",      32,  16, 32),
        ("wg_fp8_16x64",   "warpgroup", 128, 16, 64),
        ("wg_fp8_32x64",   "warpgroup", 128, 32, 64),
        ("wg_fp8_16x128",  "warpgroup", 128, 16, 128),
    ]:
        kname = f"tk_sm90_g2s_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const uint8_t* g_in, uint8_t* g_out) {{
    __shared__ st<fp8e4m3, {R}, {C}> s;
    struct GlH {{ fp8e4m3* raw_ptr; char pad[64]; }} h_in{{const_cast<fp8e4m3*>(reinterpret_cast<const fp8e4m3*>(g_in)), {{}}}}, h_out{{reinterpret_cast<fp8e4m3*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<fp8e4m3, 1, 1, {R}, {C}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<fp8e4m3, 1, 1, {R}, {C}>*>(&h_out);
    {grp}::load(s, gl_in, {{0, 0, 0, 0}});
    __syncthreads();
    {grp}::store(gl_out, s, {{0, 0, 0, 0}});
}}
""")
        meta.append((kname, "sm90/tile/g2s_fp8", R * C, 1, nt, R * C))

    return "\n".join(blocks), meta


@app.local_entrypoint()
def main():
    from tilecert_driver import run_roundtrip_check
    from tilecert_ptx import parse_ptx_module

    src, meta = build_hopper_tk_sweep_src()
    print(f"Compiling {len(meta)} ThunderKittens KITTENS_HOPPER (sm_90a) kernels via CPU-only Modal nvcc 12.8 -ptx...")
    out = nvcc_compile_ptx.remote(src, arch="sm_90a", defines=["KITTENS_HOPPER"], std="c++20")
    if not out["ok"]:
        raise RuntimeError(f"nvcc -ptx failed:\n{out['stderr']}")

    ptx = out["ptx"]
    kernels = parse_ptx_module(ptx)
    print(f"Compiled cleanly! PTX lines={len(ptx.splitlines())}, parsed kernels={len(kernels)}\n")

    passed = 0
    non_pass = []
    for kname, suite, n_elems, eb, nt, slim in meta:
        k = kernels[kname]
        v, rep = run_roundtrip_check(k, n_elems, eb, block_dim=(nt, 1, 1), smem_bytes=slim)
        # Filter bank conflicts to epochs 1, 2 (load & store ops) for s2r
        if "s2r" in suite:
            bcs = [b for b in rep.bank_conflicts if b.epoch in (1, 2)]
            mw = max((b.max_way for b in bcs), default=1)
        else:
            bcs = rep.bank_conflicts
            mw = rep.max_bank_way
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
        if st == "PASS":
            passed += 1
        else:
            non_pass.append((st, suite, kname, v, bcs))
        mark = "PASS" if st == "PASS" else f"**{st}**"
        print(
            f"  [{mark:15s}] {suite}/{kname:36s} "
            f"oob=({v.smem_oobs},{v.gmem_oobs}) col={v.collisions} "
            f"mism={v.mismatches}/{v.total_elems} way={mw}"
        )

    print(f"\n=== HOPPER SM90A NVCC SWEEP SUMMARY: {passed}/{len(meta)} PASS, {len(non_pass)} NON-PASS ===")
    for st, suite, kname, v, bcs in non_pass:
        bc_str = f"bc={[(b.epoch, b.opcode, b.max_way) for b in bcs[:2]]}" if bcs else ""
        print(f"  - [{st}] {kname}: oob=({v.smem_oobs},{v.gmem_oobs}) mism={v.mismatches}/{v.total_elems} first={v.first_mismatch} {bc_str}")
