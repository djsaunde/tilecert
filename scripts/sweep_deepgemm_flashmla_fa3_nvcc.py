#!/usr/bin/env python3
"""
TileCert — Strictly Automated End-to-End `nvcc 12.8` + `cuobjdump` + `wrap-nvcc` Sweep
over DeepGEMM, FlashMLA & FlashAttention-3 (CPU-Only Modal, Zero GPU, Zero LLM Auditing)

Verifies all 3 closed automation gaps live against real NVIDIA CUDA 12.8 toolchains:
  - Gap 1: Real `tilecert wrap-nvcc` compiling `.cu -> .o` with real `nvcc 12.8` + real
    `cuobjdump --dump-ptx` fatbin extraction (zero manual `-ptx` flag!)
  - Gap 2: Upgraded `audit_ptx_module` (per-instruction TMEM offset/bounds, SMEM capacity &
    alignment, TMA/WGMMA/tcgen05 inventory, per-site symbolic SMEM slicing)
  - Gap 3: CFG-aware loop-IV & branch symbolic PTX lowering + concrete `PtxCtaExecutor`
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, REPO_ROOT)

app = modal.App("tilecert-deepgemm-flashmla-fa3-sweep")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(os.path.join(REPO_ROOT, "tilecert"), remote_path="/opt/tilecert/tilecert")
    .add_local_file(
        os.path.join(REPO_ROOT, "scripts", "tilecert_ptx.py"),
        remote_path="/opt/tilecert/scripts/tilecert_ptx.py",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "cutlass", "include"),
        remote_path="/opt/cutlass/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "DeepGEMM", "deep_gemm", "include"),
        remote_path="/opt/deepgemm/include",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "FlashMLA", "csrc"),
        remote_path="/opt/flashmla/csrc",
    )
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "flash-attention", "hopper"),
        remote_path="/opt/fa3/hopper",
    )
)


@app.function(image=image, cpu=4, memory=8192, timeout=360)
def wrap_nvcc_compile_and_audit(
    label: str,
    arch: str,
    cu_path: str | None = None,
    cu_src: str | None = None,
    includes: list[str] | None = None,
    defines: list[str] | None = None,
    compile_obj: bool = False,
) -> dict:
    """
    Compiles a real upstream kernel using `tilecert wrap-nvcc` (when `compile_obj=True`, compiles
    to a real `.o` fatbin and audits via real `cuobjdump --dump-ptx`; otherwise compiles `-ptx`).
    """
    with tempfile.TemporaryDirectory() as tmp:
        if cu_src is not None:
            src_file = os.path.join(tmp, f"{label}.cu")
            with open(src_file, "w") as f:
                f.write(cu_src)
        else:
            assert cu_path is not None
            src_file = cu_path

        rep_dir = os.path.join(tmp, "reports")
        env = dict(os.environ, PYTHONPATH="/opt/tilecert:/opt/tilecert/scripts")

        if compile_obj:
            out_file = os.path.join(tmp, f"{label}.o")
            compute = arch.replace("sm_", "compute_")
            nvcc_args = [
                "-c", f"-gencode=arch={compute},code=[{arch},{compute}]",
                "-std=c++20", "-O2", "--expt-relaxed-constexpr", "--extended-lambda",
                "-I/opt/cutlass/include",
            ]
        else:
            out_file = os.path.join(tmp, f"{label}.ptx")
            nvcc_args = [
                "-ptx", f"-arch={arch}",
                "-std=c++20", "-O2", "--expt-relaxed-constexpr", "--extended-lambda",
                "-I/opt/cutlass/include",
            ]
        for inc in (includes or []):
            nvcc_args.append(f"-I{inc}")
        for d in (defines or []):
            nvcc_args.append(f"-D{d}")
        nvcc_args.extend([src_file, "-o", out_file])

        cmd = [
            sys.executable, "-m", "tilecert.cli", "wrap-nvcc",
            "--report-dir", rep_dir, "--",
        ] + nvcc_args
        res = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if res.returncode != 0:
            return {
                "label": label, "arch": arch, "ok": False, "compile_obj": compile_obj,
                "stderr": (res.stderr[:1800] + "\n...\n" + res.stderr[-800:]) if len(res.stderr) > 2600 else res.stderr,
            }

        # Read JSON reports generated automatically by `tilecert wrap-nvcc`!
        entries = []
        if os.path.isdir(rep_dir):
            for fn in sorted(os.listdir(rep_dir)):
                if fn.endswith(".json"):
                    with open(os.path.join(rep_dir, fn)) as rf:
                        entries.extend(json.load(rf))

        ptx_out = None
        if not compile_obj and os.path.isfile(out_file):
            with open(out_file) as pf:
                ptx_out = pf.read()
        return {
            "label": label,
            "arch": arch,
            "ok": True,
            "compile_obj": compile_obj,
            "obj_exists": os.path.isfile(out_file),
            "wrapper_stderr": res.stderr.strip(),
            "entries": entries,
            "ptx": ptx_out if label == "deepgemm_layout_sm100" else None,
        }


DEEPGEMM_LAYOUT_INST_SRC = r"""
#include <stdint.h>
#include <deep_gemm/impls/smxx_layout.cuh>

template __global__ void deep_gemm::transpose_fp32<64, 16, 8, 16>(const float*, float*, const uint32_t);
template __global__ void deep_gemm::transpose_fp32<64, 16, 16, 16>(const float*, float*, const uint32_t);
template __global__ void deep_gemm::transpose_fp32<64, 16, 32, 16>(const float*, float*, const uint32_t);
template __global__ void deep_gemm::transpose_fp32<128, 32, 8, 16>(const float*, float*, const uint32_t);
"""


CUTLASS_OBJ_SMOKE_SRC = r"""
#include <stdint.h>
#include <cute/swizzle.hpp>

extern "C" __global__ void cutlass_sw343_smem_store(uint32_t* out) {
    __shared__ __align__(128) uint4 smem[128];
    uint32_t lane = threadIdx.x & 31u;
    cute::Swizzle<3, 4, 3> sw;
    uint32_t byte_off = sw(lane * 16u);
    smem[byte_off / 16u] = make_uint4(lane, lane + 1, lane + 2, lane + 3);
    __syncthreads();
    out[lane] = smem[lane].x;
}
"""


@app.local_entrypoint()
def main():
    from tilecert.cli import _to_sarif
    from tilecert_ptx import PtxCtaExecutor, parse_ptx_module

    jobs = [
        # 1. Real CUTLASS Swizzle<3,4,3> compiled with `nvcc 12.8 -c` -> `.o` fatbin -> REAL `cuobjdump --dump-ptx`!
        ("cutlass_sw343_sm100_obj", "sm_100a", None, CUTLASS_OBJ_SMOKE_SRC, [], [], True),
        # 2. DeepGEMM SM100 layout (`smxx_layout.cuh` + full dynamic PtxCtaExecutor verification)
        ("deepgemm_layout_sm100", "sm_100a", None, DEEPGEMM_LAYOUT_INST_SRC, ["/opt/deepgemm/include"], [], False),
        # 3. FlashMLA combine.cu (10 instantiations) via `tilecert wrap-nvcc`!
        ("flashmla_combine_sm100", "sm_100a",
         "/opt/flashmla/csrc/cuda_kernels/smxx/decode/combine/combine.cu",
         None, ["/opt/flashmla/csrc", "/opt/flashmla/csrc/3rdparty/kerutils/include"],
         ["FLASH_MLA_IS_BUILD_ON_CUDA", "NDEBUG"], False),
        # 4. FlashAttention-3 Hopper BF16 (10 kernels, ~105k PTX lines) via `tilecert wrap-nvcc`!
        ("fa3_fwd_bf16_h128_sm90", "sm_90a",
         "/opt/fa3/hopper/instantiations/flash_fwd_hdim128_bf16_sm90.cu",
         None, ["/opt/fa3/hopper", "/opt/cutlass/include"], [], False),
        # 5. FlashAttention-3 Hopper FP8 E4M3 (9 kernels, ~137k PTX lines) via `tilecert wrap-nvcc`!
        ("fa3_fwd_e4m3_h128_sm90", "sm_90a",
         "/opt/fa3/hopper/instantiations/flash_fwd_hdim128_e4m3_sm90.cu",
         None, ["/opt/fa3/hopper", "/opt/cutlass/include"], [], False),
    ]

    print(f"Launching {len(jobs)} parallel CPU-only Modal `tilecert wrap-nvcc` jobs (real nvcc 12.8 + cuobjdump)...")
    futs = [
        wrap_nvcc_compile_and_audit.spawn(lbl, arch, cp, cs, incs, defs, obj)
        for lbl, arch, cp, cs, incs, defs, obj in jobs
    ]
    outputs = [f.get() for f in futs]

    summary = []
    all_records = []
    for out in outputs:
        lbl, arch = out["label"], out["arch"]
        if not out["ok"]:
            print(f"[COMPILE_FAIL] {lbl:28s} ({arch}): {out['stderr'][:400]}")
            summary.append({"label": lbl, "arch": arch, "compiled": False, "stderr": out["stderr"]})
            continue

        entries = out["entries"]
        all_records.extend(entries)
        mode = "OBJ+cuobjdump" if out["compile_obj"] else "PTX"
        print(f"[VERIFIED    ] {lbl:28s} ({arch}, {mode:13s}) | kernels={len(entries):2d} | {out['wrapper_stderr']}")
        for e in entries:
            st = "PASS" if e["ok"] else "FAIL"
            print(
                f"    [{st}] {e['name'][:44]:44s} smem={e['static_smem_bytes']:6d}B spills={e['local_spill_ops']:3d} "
                f"ldm={e['ldmatrix_ops']:2d} stm={e['stmatrix_ops']:2d} wgmma={e['wgmma_ops']:3d} "
                f"tma={e['tma_ops']:2d} sites={e['smem_sites_sliced']}/{e['smem_sites_total']} "
                f"(bcf={e['smem_sites_verified_bcf']},conf={e['smem_sites_bank_conflicts']})"
            )

        dyn_rows = []
        if lbl == "deepgemm_layout_sm100" and out["ptx"]:
            parsed = parse_ptx_module(out["ptx"])
            for kname, kobj in parsed.items():
                if "Lj64ELj16ELj8ELj16E" in kname:
                    nt, bmn, sfk, smem_b = 64, 16, 8, 16 * 9 * 4
                elif "Lj64ELj16ELj16ELj16E" in kname:
                    nt, bmn, sfk, smem_b = 64, 16, 16, 16 * 17 * 4
                elif "Lj128ELj32ELj8ELj16E" in kname:
                    nt, bmn, sfk, smem_b = 128, 32, 8, 32 * 9 * 4
                else:
                    continue
                mn = bmn
                g_in = bytearray(mn * sfk * 4)
                for r in range(mn):
                    for c in range(sfk):
                        struct.pack_into("<f", g_in, (r * sfk + c) * 4, float(r * 100 + c + 1))
                g_out = bytearray(mn * sfk * 4)
                ex = PtxCtaExecutor(
                    kobj, block_dim=(nt, 1, 1), smem_bytes=smem_b,
                    params={kobj.params[2].name: mn},
                    gmem_buffers={kobj.params[0].name: g_in, kobj.params[1].name: g_out},
                )
                rep = ex.run()
                mism = sum(
                    1 for r in range(mn) for c in range(sfk)
                    if struct.unpack_from("<f", g_out, (c * mn + r) * 4)[0] != float(r * 100 + c + 1)
                )
                print(
                    f"    [DYN_PTX] {kname[:44]:44s} mism={mism:3d}/{mn*sfk} smem_oob={len(rep.smem_oobs)} "
                    f"gmem_oob={len(rep.gmem_oobs)} coll={len(rep.smem_collisions)} max_way={rep.max_bank_way}"
                )
                dyn_rows.append({
                    "name": kname, "mismatches": mism, "smem_oobs": len(rep.smem_oobs),
                    "gmem_oobs": len(rep.gmem_oobs), "collisions": len(rep.smem_collisions),
                    "max_bank_way": rep.max_bank_way,
                })

        summary.append({
            "label": lbl, "arch": arch, "compiled": True, "compile_obj": out["compile_obj"],
            "entries": entries, "dynamic_checks": dyn_rows,
        })

    json_path = os.path.join(REPO_ROOT, "tests", "deepgemm_flashmla_fa3_sweep.json")
    sarif_path = os.path.join(REPO_ROOT, "tests", "deepgemm_flashmla_fa3_sweep.sarif")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    with open(sarif_path, "w") as f:
        json.dump(_to_sarif(all_records), f, indent=2)
    print(f"\nSaved automated sweep results to {json_path} and {sarif_path}")
