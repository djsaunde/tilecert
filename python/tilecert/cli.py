#!/usr/bin/env python3
"""Unified thin `tilecert` CLI backed 100% by native `tilecert-lean` (zero Python in the verification TCB).

Python handles only outer-loop developer ergonomics:
  - `.cu` / `.hip` compilation with DWARF `-lineinfo` (`nvcc`/`hipcc`/`clang++`)
  - Binary unpacking (`cuobjdump --dump-ptx`, `llvm-objdump -d`) for `.cubin`/`.so`/`.o`/`.hsaco`
  - Triton `.ttgir` capture (`TRITON_DUMP_DIR` / `TRITON_CACHE_DIR`)
  - Drop-in `nvcc` / `hipcc` build wrappers (`wrap-nvcc`, `wrap-hipcc`)
  - Multi-file SARIF 2.1.0 merging & diff-only baseline gating (`tilecert.baseline`)
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tilecert import __version__


def _resolve_repo_root() -> str:
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here.parent.parent, here.parent.parent.parent):
        if (cand / "lakefile.toml").is_file() or (cand / ".lake").is_dir():
            return str(cand)
    return str(here.parent.parent)


REPO_ROOT = _resolve_repo_root()
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")

AUDIT_EXTS = (".cu", ".hip", ".ptx", ".s", ".amdgcn", ".ttgir")
NVIDIA_BIN_EXTS = (".cubin", ".fatbin", ".o", ".so", ".a")
AMD_BIN_EXTS = (".hsaco", ".co")

_COMMON_VEC_SHIM = r"""
struct alignas(4) char4 { signed char x, y, z, w; };
struct alignas(4) uchar4 { unsigned char x, y, z, w; };
struct alignas(4) short2 { short x, y; };
struct alignas(8) short4 { short x, y, z, w; };
struct alignas(4) ushort2 { unsigned short x, y; };
struct alignas(8) ushort4 { unsigned short x, y, z, w; };
struct alignas(8) int2 { int x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(8) uint2 { unsigned int x, y; };
struct alignas(16) uint4 { unsigned int x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(16) double2 { double x, y; };
struct alignas(2) __half { unsigned short __x; __device__ __host__ __half() = default; __device__ __host__ __half(float f) : __x(static_cast<unsigned short>(f)) {} __device__ __host__ operator float() const { return static_cast<float>(__x); } };
typedef __half half;
struct alignas(4) __half2 { __half x, y; };
typedef __half2 half2;
struct alignas(2) __nv_bfloat16 { unsigned short __x; __device__ __host__ __nv_bfloat16() = default; __device__ __host__ __nv_bfloat16(float f) : __x(static_cast<unsigned short>(f)) {} __device__ __host__ operator float() const { return static_cast<float>(__x); } };
struct alignas(4) __nv_bfloat162 { __nv_bfloat16 x, y; };
__device__ __forceinline__ float2 make_float2(float x, float y) { return {x, y}; }
__device__ __forceinline__ float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
__device__ __forceinline__ int2 make_int2(int x, int y) { return {x, y}; }
__device__ __forceinline__ int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
__device__ __forceinline__ uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
__device__ __forceinline__ uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
template <typename T> __device__ __forceinline__ T __ldg(const T* p) { return *p; }
"""

_MINIMAL_CUDA_SHIM = (
    r"""
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
struct __tc_dim3 { unsigned int x, y, z; };
__device__ __forceinline__ unsigned int __tc_tidx() { unsigned int r; asm("mov.u32 %0, %%tid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_tidy() { unsigned int r; asm("mov.u32 %0, %%tid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_tidz() { unsigned int r; asm("mov.u32 %0, %%tid.z;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bidx() { unsigned int r; asm("mov.u32 %0, %%ctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bidy() { unsigned int r; asm("mov.u32 %0, %%ctaid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bidz() { unsigned int r; asm("mov.u32 %0, %%ctaid.z;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bdx() { unsigned int r; asm("mov.u32 %0, %%ntid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bdy() { unsigned int r; asm("mov.u32 %0, %%ntid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_bdz() { unsigned int r; asm("mov.u32 %0, %%ntid.z;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_gdx() { unsigned int r; asm("mov.u32 %0, %%nctaid.x;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_gdy() { unsigned int r; asm("mov.u32 %0, %%nctaid.y;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned int __tc_gdz() { unsigned int r; asm("mov.u32 %0, %%nctaid.z;" : "=r"(r)); return r; }
#define threadIdx (__tc_dim3{__tc_tidx(), __tc_tidy(), __tc_tidz()})
#define blockIdx (__tc_dim3{__tc_bidx(), __tc_bidy(), __tc_bidz()})
#define blockDim (__tc_dim3{__tc_bdx(), __tc_bdy(), __tc_bdz()})
#define gridDim (__tc_dim3{__tc_gdx(), __tc_gdy(), __tc_gdz()})
static constexpr int warpSize = 32;
__device__ __forceinline__ void __syncwarp(unsigned int mask = 0xffffffffu) { asm volatile("bar.warp.sync %0;" :: "r"(mask) : "memory"); }
"""
    + _COMMON_VEC_SHIM
)

_MINIMAL_HIP_SHIM = (
    r"""
#pragma once
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
struct __tc_dim3 { unsigned int x, y, z; };
#define threadIdx (__tc_dim3{__builtin_amdgcn_workitem_id_x(), __builtin_amdgcn_workitem_id_y(), __builtin_amdgcn_workitem_id_z()})
#define blockIdx (__tc_dim3{__builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y(), __builtin_amdgcn_workgroup_id_z()})
__device__ __forceinline__ void __syncthreads() { __builtin_amdgcn_s_barrier(); }
"""
    + _COMMON_VEC_SHIM
)

_CUDA_STUB_HEADERS = (
    "cuda.h",
    "cuda_runtime.h",
    "cuda_runtime_api.h",
    "cuda_fp16.h",
    "cuda_bf16.h",
    "device_launch_parameters.h",
)


def _is_executable_file(path: Optional[str]) -> bool:
    return bool(path and os.path.isfile(path) and os.access(path, os.X_OK))


def _lean_cli_missing_msg() -> str:
    return (
        f"ERROR: `tilecert-lean` executable not found (checked TILECERT_LEAN_CLI, {LEAN_CLI}, and PATH). "
        "Download a prebuilt release tarball from https://github.com/djsaunde/tilecert/releases "
        "or build from source with `LEAN_NUM_THREADS=2 lake build`."
    )


def _find_lean_cli() -> Optional[str]:
    env_cli = os.environ.get("TILECERT_LEAN_CLI")
    if _is_executable_file(env_cli):
        return env_cli
    if _is_executable_file(LEAN_CLI):
        return LEAN_CLI
    found = shutil.which("tilecert-lean")
    return found if _is_executable_file(found) else None


def _split_eq_flags(args: List[str]) -> List[str]:
    out: List[str] = []
    for a in args:
        if a.startswith("--") and "=" in a:
            k, v = a.split("=", 1)
            out.extend([k, v])
        else:
            out.append(a)
    return out


def _delegate_lean(subcmd: str, rest: List[str]) -> int:
    cli = _find_lean_cli()
    if not cli:
        print(_lean_cli_missing_msg(), file=sys.stderr)
        return 2
    return subprocess.run([cli, subcmd] + _split_eq_flags(rest)).returncode


def _which_excluding(name: str, exclude_real: Optional[str]) -> Optional[str]:
    w = shutil.which(name)
    if w and (not exclude_real or os.path.realpath(w) != exclude_real):
        return w
    if not exclude_real:
        return None
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if not d:
            continue
        cand = os.path.join(d, name)
        if _is_executable_file(cand) and os.path.realpath(cand) != exclude_real:
            return cand
    return None


def _find_tool(env_var: str, candidates: Tuple[str, ...]) -> Optional[str]:
    self_wrap = os.environ.get("TILECERT_WRAPPER_SELF")
    exclude_real = os.path.realpath(self_wrap) if self_wrap else None
    ev = os.environ.get(env_var)
    if _is_executable_file(ev):
        if not exclude_real or os.path.realpath(ev) != exclude_real:
            return ev
    for c in candidates:
        p = c if os.path.isabs(c) else _which_excluding(c, exclude_real)
        if _is_executable_file(p):
            if exclude_real and os.path.realpath(p) == exclude_real:
                continue
            return p
    return None


def _nvcc_candidates() -> Tuple[str, ...]:
    cands: List[str] = ["nvcc"]
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_key)
        if base:
            cands.append(os.path.join(base, "bin", "nvcc"))
    cands.extend([
        os.path.expanduser("~/.local/cuda/bin/nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ])
    return tuple(cands)


def _hipcc_candidates() -> Tuple[str, ...]:
    cands: List[str] = ["hipcc"]
    for env_key in ("ROCM_PATH", "HIP_PATH"):
        base = os.environ.get(env_key)
        if base:
            cands.append(os.path.join(base, "bin", "hipcc"))
    cands.extend([
        os.path.expanduser("~/.local/rocm/bin/hipcc"),
        "/opt/rocm/bin/hipcc",
    ])
    return tuple(cands)


def _detect_ptx_arch(ptx_text: str, default: str = "sm_100a") -> str:
    m = re.search(r"^\s*\.target\s+(sm_[0-9a-zA-Z_]+)", ptx_text, flags=re.M)
    return m.group(1) if m else default


def parse_sass_smem_ops(sass_text: str) -> Dict[str, Dict[str, int]]:
    """Parse `cuobjdump --dump-sass` or `nvdisasm` output into per-kernel SMEM op histograms.
    Distinguishes scalar (`LDS.32`/`STS.32`) vs vectorized (`LDS.64`/`LDS.128`/`STS.64`/`STS.128`)
    and matrix (`LDSM`/`STSM`) instructions to catch `ptxas` vectorization/fusion regressions."""
    kernels: Dict[str, Dict[str, int]] = {}
    cur_kernel: Optional[str] = None

    def ensure_kernel(name: str) -> Dict[str, int]:
        if name not in kernels:
            kernels[name] = {
                "lds_8": 0, "lds_16": 0, "lds_32": 0, "lds_64": 0, "lds_128": 0,
                "sts_8": 0, "sts_16": 0, "sts_32": 0, "sts_64": 0, "sts_128": 0,
                "ldsm": 0, "stsm": 0, "total": 0,
            }
        return kernels[name]

    fn_re = re.compile(r"^\s*Function\s*:\s*(\S+)")
    glob_re = re.compile(r"^\s*\.global\s+(\S+)")
    lbl_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_.$]*):\s*$")
    inst_re = re.compile(r"^\s*(?:/\*[0-9a-fA-F]+\*/\s*)?(?:@!?[A-Za-z0-9_]+\s+)?([A-Z][A-Z0-9_.]+)\b")

    for ln in sass_text.splitlines():
        m = fn_re.match(ln)
        if m:
            cur_kernel = m.group(1)
            ensure_kernel(cur_kernel)
            continue
        m = glob_re.match(ln)
        if m:
            cur_kernel = m.group(1)
            ensure_kernel(cur_kernel)
            continue
        m = lbl_re.match(ln)
        if m and not m.group(1).startswith((".L", "BB")):
            cur_kernel = m.group(1)
            ensure_kernel(cur_kernel)
            continue
        m = inst_re.match(ln)
        if not m:
            continue
        op = m.group(1)
        parts = op.split(".")
        base = parts[0]
        mods = set(parts[1:])
        key: Optional[str] = None
        if base == "LDSM":
            key = "ldsm"
        elif base == "STSM":
            key = "stsm"
        elif base == "LDS":
            if "128" in mods or "U128" in mods:
                key = "lds_128"
            elif "64" in mods or "U64" in mods:
                key = "lds_64"
            elif "16" in mods or "U16" in mods or "S16" in mods:
                key = "lds_16"
            elif "8" in mods or "U8" in mods or "S8" in mods:
                key = "lds_8"
            else:
                key = "lds_32"
        elif base == "STS":
            if "128" in mods or "U128" in mods:
                key = "sts_128"
            elif "64" in mods or "U64" in mods:
                key = "sts_64"
            elif "16" in mods or "U16" in mods or "S16" in mods:
                key = "sts_16"
            elif "8" in mods or "U8" in mods or "S8" in mods:
                key = "sts_8"
            else:
                key = "sts_32"
        if key is not None:
            kn = cur_kernel or "<sass>"
            d = ensure_kernel(kn)
            d[key] += 1
            d["total"] += 1
    return kernels


def _extract_sass_smem_ops(fpath: str) -> Optional[Dict[str, Dict[str, int]]]:
    """Disassemble an NVIDIA binary (`.cubin`/`.o`/`.so`) via `cuobjdump --dump-sass` or `nvdisasm`."""
    cuobjdump = _find_tool("TILECERT_CUOBJDUMP", (
        "cuobjdump", "/usr/local/cuda/bin/cuobjdump",
        os.path.join(REPO_ROOT, ".venv/lib/python3.13/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
        os.path.join(REPO_ROOT, ".venv/lib/python3.12/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
    ))
    if cuobjdump:
        r = subprocess.run([cuobjdump, "--dump-sass", fpath], text=True, capture_output=True)
        if r.returncode == 0 and r.stdout.strip():
            parsed = parse_sass_smem_ops(r.stdout)
            if parsed:
                return parsed
    nvdisasm = _find_tool("TILECERT_NVDISASM", ("nvdisasm", "/usr/local/cuda/bin/nvdisasm"))
    if nvdisasm and fpath.lower().endswith(".cubin"):
        r = subprocess.run([nvdisasm, fpath], text=True, capture_output=True)
        if r.returncode == 0 and r.stdout.strip():
            parsed = parse_sass_smem_ops(r.stdout)
            if parsed:
                return parsed
    return None


def _split_cuobjdump_ptx(dump_text: str) -> List[Tuple[str, str]]:
    sections: List[Tuple[str, str]] = []
    cur: List[str] = []
    in_ptx = False
    for ln in dump_text.splitlines():
        if re.match(r"^\s*\.version\s+\d+\.\d+", ln):
            if in_ptx and cur:
                txt = "\n".join(cur)
                sections.append((_detect_ptx_arch(txt), txt))
            cur = [ln]
            in_ptx = True
        elif in_ptx:
            if ln.startswith(("Fatbin ", "=====")):
                txt = "\n".join(cur)
                sections.append((_detect_ptx_arch(txt), txt))
                cur = []
                in_ptx = False
            else:
                cur.append(ln)
    if in_ptx and cur:
        txt = "\n".join(cur)
        sections.append((_detect_ptx_arch(txt), txt))
    return sections


def _normalize_uri(uri: str, base_dir: str, fallback_source: str) -> str:
    if not uri or uri in ("<stdin>", "<unknown>"):
        uri = fallback_source
    if ("tilecert_audit_" in uri or "tilecert_action_" in uri) and fallback_source:
        uri = fallback_source
    try:
        rel = os.path.relpath(os.path.abspath(uri), os.path.abspath(base_dir))
        if not rel.startswith(".."):
            return rel.replace(os.sep, "/")
    except Exception:
        pass
    return uri.replace(os.sep, "/")


def merge_sarif_docs(docs: List[Tuple[Dict[str, Any], str]], base_dir: str) -> Dict[str, Any]:
    from tilecert.baseline import _RULES

    known_rules: Dict[str, Dict[str, Any]] = {
        rid: {"id": rid, "shortDescription": {"text": desc}, "defaultConfiguration": {"level": level}}
        for rid, level, desc in _RULES.values()
    }
    rules_by_id: Dict[str, Dict[str, Any]] = {}
    all_results: List[Dict[str, Any]] = []
    for doc, fallback_src in docs:
        for run in doc.get("runs", []):
            driver = (run.get("tool") or {}).get("driver") or {}
            for rule in driver.get("rules") or []:
                rid = rule.get("id")
                if rid and rid not in rules_by_id:
                    rules_by_id[rid] = rule
            for res in run.get("results") or []:
                rc = json.loads(json.dumps(res))
                rid = rc.get("ruleId")
                if rid and rid not in rules_by_id:
                    rules_by_id[rid] = known_rules.get(
                        rid,
                        {"id": rid, "shortDescription": {"text": rid}},
                    )
                for loc in rc.get("locations") or []:
                    al = (loc.get("physicalLocation") or {}).get("artifactLocation")
                    if isinstance(al, dict) and "uri" in al:
                        al["uri"] = _normalize_uri(str(al["uri"]), base_dir, fallback_src)
                all_results.append(rc)
    return {
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [{
            "tool": {
                "driver": {
                    "name": "TileCert",
                    "version": __version__,
                    "informationUri": "https://github.com/djsaunde/tilecert",
                    "rules": list(rules_by_id.values()),
                }
            },
            "results": all_results,
        }],
    }


def compile_cu_to_ptx(
    cu_path: str,
    out_ptx: str,
    arch: str = "sm_90a",
    compiler: str = "auto",
    std: str = "c++20",
    includes: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
    extra_flags: Optional[List[str]] = None,
) -> Tuple[bool, str, str]:
    inc_flags = [f"-I{d}" for d in (includes or [])]
    def_flags = [f"-D{d}" for d in (defines or [])]
    x_flags = list(extra_flags or [])
    eff_arch = "sm_90a" if arch == "auto" else arch
    if compiler == "hipcc":
        return False, eff_arch, "compiler 'hipcc' cannot compile CUDA .cu files; use nvcc, clang, or auto"

    nvcc_bin = _find_tool("TILECERT_REAL_NVCC", _nvcc_candidates())
    clang_bin = _find_tool("TILECERT_CLANG", ("clang++", "clang++-18", "clang++-19", "clang++-17", "/opt/rocm/llvm/bin/clang++"))

    nvcc_err = ""
    if compiler == "nvcc" or (compiler == "auto" and nvcc_bin):
        if not nvcc_bin:
            return False, eff_arch, "nvcc not found"
        cmd = [nvcc_bin, "-ptx", "-O2", "-lineinfo", f"-std={std}", f"-arch={eff_arch}"] + inc_flags + def_flags + x_flags + [cu_path, "-o", out_ptx]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0 and os.path.isfile(out_ptx):
            return True, eff_arch, ""
        nvcc_err = (res.stderr or res.stdout).strip()
        if compiler == "nvcc" or not clang_bin:
            return False, eff_arch, nvcc_err

    if not clang_bin:
        return False, eff_arch, "neither nvcc nor clang++ found to compile .cu to PTX"

    clang_arch = eff_arch if eff_arch.startswith("sm_") else "sm_90"
    shim_dir = tempfile.mkdtemp(prefix="tilecert_cuda_shim_")
    shim_path = os.path.join(shim_dir, "__tc_cuda_shim.h")
    Path(shim_path).write_text(_MINIMAL_CUDA_SHIM)
    for hdr in _CUDA_STUB_HEADERS:
        Path(os.path.join(shim_dir, hdr)).write_text("#pragma once\n")
    arch_cands = [clang_arch] + ([clang_arch[:-1]] if clang_arch.endswith("a") else [])
    clang_x_flags = [f for f in x_flags if not f.startswith("--expt-")]
    last_err = ""
    try:
        for ca in arch_cands:
            base_cmd = [
                clang_bin, "-x", "cuda", "--cuda-device-only", "-S", "-O2",
                "-gline-tables-only", f"-std={std}", f"--cuda-gpu-arch={ca}",
            ] + inc_flags + def_flags + clang_x_flags
            for extra in ([], ["-nocudalib", "-nocudainc", "-I", shim_dir, "-include", shim_path]):
                res = subprocess.run(base_cmd + extra + [cu_path, "-o", out_ptx], text=True, capture_output=True)
                if res.returncode == 0 and os.path.isfile(out_ptx):
                    return True, eff_arch, ""
                last_err = (res.stderr or res.stdout).strip()
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)
    if nvcc_err:
        return False, eff_arch, f"nvcc failed:\n{nvcc_err}\nclang++ fallback failed:\n{last_err}"
    return False, eff_arch, last_err


def compile_hip_to_asm(
    hip_path: str,
    out_s: str,
    arch: str = "gfx942",
    compiler: str = "auto",
    std: str = "c++20",
    includes: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
    extra_flags: Optional[List[str]] = None,
) -> Tuple[bool, str, str]:
    inc_flags = [f"-I{d}" for d in (includes or [])]
    def_flags = [f"-D{d}" for d in (defines or [])]
    x_flags = list(extra_flags or [])
    eff_arch = "gfx942" if arch == "auto" else arch
    if eff_arch.lower() in ("cdna3", "mi300", "mi300x"):
        eff_arch = "gfx942"
    elif eff_arch.lower() in ("cdna4", "mi350", "mi350x", "mi355", "mi355x"):
        eff_arch = "gfx950"
    if compiler == "nvcc":
        return False, eff_arch, "compiler 'nvcc' cannot compile HIP .hip files; use hipcc, clang, or auto"

    hipcc_bin = _find_tool("TILECERT_REAL_HIPCC", _hipcc_candidates())
    clang_bin = _find_tool("TILECERT_CLANG", ("clang++", "clang++-18", "clang++-19", "clang++-17", "/opt/rocm/llvm/bin/clang++"))

    hipcc_err = ""
    if compiler == "hipcc" or (compiler == "auto" and hipcc_bin):
        if not hipcc_bin:
            return False, eff_arch, "hipcc not found"
        cmd = [
            hipcc_bin, "-x", "hip", "--cuda-device-only", "-S", "-O2",
            "-gline-tables-only", f"-std={std}", f"--offload-arch={eff_arch}",
        ] + inc_flags + def_flags + x_flags + [hip_path, "-o", out_s]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0 and os.path.isfile(out_s):
            return True, eff_arch, ""
        hipcc_err = (res.stderr or res.stdout).strip()
        if compiler == "hipcc" or not clang_bin:
            return False, eff_arch, hipcc_err

    if not clang_bin:
        return False, eff_arch, "neither hipcc nor clang++ found to compile .hip to AMDGPU assembly"

    shim_path = out_s + ".hip_shim.h"
    Path(shim_path).write_text(_MINIMAL_HIP_SHIM)
    last_err = ""
    try:
        base_cmd = [
            clang_bin, "-x", "hip", "--cuda-device-only", "-S", "-O2",
            "-gline-tables-only", f"-std={std}", f"--offload-arch={eff_arch}",
        ] + inc_flags + def_flags + x_flags
        for extra in ([], ["-nogpulib", "-nogpuinc", "-include", shim_path], ["-nogpulib", "-nogpuinc"]):
            res = subprocess.run(base_cmd + extra + [hip_path, "-o", out_s], text=True, capture_output=True)
            if res.returncode == 0 and os.path.isfile(out_s):
                return True, eff_arch, ""
            last_err = (res.stderr or res.stdout).strip()
    finally:
        if os.path.exists(shim_path):
            os.unlink(shim_path)
    if hipcc_err:
        return False, eff_arch, f"hipcc failed:\n{hipcc_err}\nclang++ fallback failed:\n{last_err}"
    return False, eff_arch, last_err


def _load_compile_commands_flags(
    cc_path: Optional[str], target_file: str
) -> Tuple[List[str], List[str], Optional[str]]:
    """Extract (-I includes, -D defines, std) for `target_file` from a CMake compile_commands.json."""
    if not cc_path or not os.path.isfile(cc_path):
        return [], [], None
    import shlex
    try:
        entries = json.loads(Path(cc_path).read_text(encoding="utf-8"))
    except Exception:
        return [], [], None
    if not isinstance(entries, list):
        return [], [], None
    target_abs = os.path.realpath(target_file)
    target_base = os.path.basename(target_file)
    matched: Optional[Dict[str, Any]] = None
    for ent in entries:
        if not isinstance(ent, dict):
            continue
        ef = str(ent.get("file", ""))
        edir = str(ent.get("directory", ""))
        cand = os.path.realpath(ef if os.path.isabs(ef) else os.path.join(edir, ef))
        if cand == target_abs:
            matched = ent
            break
    if matched is None:
        for ent in entries:
            if isinstance(ent, dict) and os.path.basename(str(ent.get("file", ""))) == target_base:
                matched = ent
                break
    if matched is None:
        return [], [], None
    edir = str(matched.get("directory", ""))
    toks = matched.get("arguments")
    if not isinstance(toks, list):
        try:
            toks = shlex.split(str(matched.get("command", "")))
        except ValueError:
            return [], [], None
    incs: List[str] = []
    defs: List[str] = []
    std_out: Optional[str] = None
    i = 0
    while i < len(toks):
        t = str(toks[i])
        if t in ("-I", "-isystem") and i + 1 < len(toks):
            inc = str(toks[i + 1])
            incs.append(inc if os.path.isabs(inc) or not edir else os.path.normpath(os.path.join(edir, inc)))
            i += 2
            continue
        if t.startswith("-I") and len(t) > 2:
            inc = t[2:]
            incs.append(inc if os.path.isabs(inc) or not edir else os.path.normpath(os.path.join(edir, inc)))
        elif t == "-D" and i + 1 < len(toks):
            defs.append(str(toks[i + 1]))
            i += 2
            continue
        elif t.startswith("-D") and len(t) > 2:
            defs.append(t[2:])
        elif t.startswith("-std="):
            std_out = t.split("=", 1)[1]
        i += 1
    return incs, defs, std_out


def _run_lean_audit(
    lean_cli: str,
    subcmd: str,
    artifact_path: str,
    arch: Optional[str],
    suggest_fix: bool,
    hot_only: bool,
    strict: bool,
    assumes: List[str],
    cert_path: Optional[str],
    want_sarif: bool,
    first_party_only: bool = False,
    check_global: bool = False,
) -> Tuple[int, Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    def build_flags(with_cert: bool) -> List[str]:
        fl: List[str] = [artifact_path]
        if arch and arch != "auto":
            fl += ["--arch", arch]
        if suggest_fix:
            fl.append("--suggest-fix")
        if hot_only and subcmd in ("audit-ptx", "audit-amdgpu"):
            fl.append("--hot-only")
        if first_party_only and subcmd in ("audit-ptx", "audit-amdgpu"):
            fl.append("--first-party-only")
        if check_global and subcmd in ("audit-ptx", "audit-amdgpu"):
            fl.append("--check-global")
        if strict and subcmd in ("audit-ptx", "audit-amdgpu"):
            fl.append("--strict")
        if subcmd in ("audit-ptx", "audit-amdgpu"):
            for a in assumes:
                fl += ["--assume", a]
        if with_cert and cert_path:
            fl += ["--emit-cert", cert_path]
        return fl

    r_json = subprocess.run([lean_cli, subcmd] + build_flags(True) + ["--json"], text=True, capture_output=True)
    j_obj: Optional[Dict[str, Any]] = None
    if r_json.stdout.strip().startswith("{"):
        try:
            j_obj = json.loads(r_json.stdout)
        except json.JSONDecodeError:
            j_obj = None

    s_obj: Optional[Dict[str, Any]] = None
    if want_sarif and j_obj is not None:
        r_sarif = subprocess.run([lean_cli, subcmd] + build_flags(False) + ["--format", "sarif"], text=True, capture_output=True)
        if r_sarif.stdout.strip().startswith("{"):
            try:
                s_obj = json.loads(r_sarif.stdout)
            except json.JSONDecodeError:
                s_obj = None
    return r_json.returncode, j_obj, s_obj, r_json.stderr.strip()


def _print_lean_summary(
    source: str, subcmd: str, json_obj: Dict[str, Any], stream=None, check_global: bool = False
) -> Tuple[int, int, int]:
    if stream is None:
        stream = sys.stdout
    n_err = 0
    n_conf = 0
    fixes = json_obj.get("suggested_fixes") or []
    fix_by_kpc: Dict[Tuple[str, int], str] = {
        (f.get("kernel", ""), int(f.get("pc", -1))): str(f.get("fix", ""))
        for f in fixes
    }
    if subcmd == "audit-ttgir":
        sites = json_obj.get("shared_allocs") or json_obj.get("sites") or []
        errs = json_obj.get("errors") or []
        n_err += len(errs)
        for s in sites:
            if not s.get("bank_conflict_free", s.get("bcf", True)):
                n_conf += 1
        tag = "FAIL" if n_err > 0 else ("WARN" if n_conf > 0 else "PASS")
        arch = json_obj.get("arch", "ttgir")
        print(f"[{tag}] {source} (ttgir/{arch}): shared_allocs={len(sites)} conflicts={n_conf} errors={n_err}", file=stream)
        grouped_ttg: Dict[Tuple[str, str, Optional[str]], Dict[str, Any]] = {}
        n_fix = 0
        for s in sites:
            if not s.get("bank_conflict_free", s.get("bcf", True)):
                kn = str(s.get("kernel", ""))
                ln = int(s.get("line", -1))
                enc = str(s.get("encoding_name", s.get("name", "site")))
                fx = s.get("suggested_fix") or fix_by_kpc.get((kn, ln))
                if fx:
                    n_fix += 1
                gkey = (kn, enc, fx)
                entry = grouped_ttg.get(gkey)
                stall = s.get("stall_metric", s.get("max_way", "?"))
                if entry is None:
                    grouped_ttg[gkey] = {"count": 1, "line": ln, "stall": stall, "shape": s.get("shape_per_cta")}
                else:
                    entry["count"] += 1
        for (kn, enc, fx), info in grouped_ttg.items():
            cnt = info["count"]
            cnt_s = f" (x{cnt} allocs)" if cnt > 1 else ""
            loc_s = f" line {info['line']}" if info["line"] >= 0 else ""
            print(
                f"  CONFLICT {kn}{loc_s} {enc}{cnt_s} stall={info['stall']}"
                + (f" -> FIX: {fx}" if fx else ""),
                file=stream,
            )
        for e in errs:
            print(f"  ERROR: {e}", file=stream)
        return n_err, n_conf, n_fix

    for k in json_obj.get("kernels") or []:
        kname = k.get("name", "<kernel>")
        arch = k.get("arch", "")
        k_errs = k.get("errors") or []
        unmodeled = 0
        if subcmd == "audit-ptx":
            sites = k.get("smem_site_reports") or []
            kc = int(k.get("smem_sites_bank_conflicts", 0))
            tot_s = int(k.get("smem_sites_sliced", len(sites)))
            tot_all = int(k.get("smem_sites_total", tot_s))
        else:
            sites = k.get("lds_site_reports") or []
            kc = int(k.get("lds_sites_bank_conflicts", 0))
            tot_s = int(k.get("lds_sites_sliced", len(sites)))
            tot_all = int(k.get("lds_sites_total", tot_s))
            unmodeled = int(k.get("unmodeled_lds_ops", 0))
        psites = k.get("parametric_sites") or []
        param_always_conf = sum(
            1
            for ps in psites
            if ps.get("verdict") == "ALWAYS_CONFLICT"
            and ps.get("periodicity_proved", True)
            and ps.get("kind") != "atomic"
        )
        kc += param_always_conf
        n_err += len(k_errs)
        n_conf += kc
        if k_errs:
            tag = "FAIL"
        elif kc > 0:
            tag = "WARN"
        elif (tot_all > 0 or unmodeled > 0) and tot_s == 0 and not psites:
            tag = "UNVERIFIED"
        elif tot_s + len(psites) < tot_all:
            tag = "PARTIAL"
        elif psites:
            tag = "PARAM"
        else:
            tag = "PASS"
        param_sfx = f" param={len(psites)}" if psites else ""
        print(f"[{tag}] {source} :: {kname} ({arch}) sites={tot_s}/{tot_all}{param_sfx} conflicts={kc} errors={len(k_errs)}", file=stream)
        sass = k.get("sass_smem_ops")
        if isinstance(sass, dict) and sass.get("total", 0) > 0:
            extra_m = ""
            if sass.get("ldsm", 0) or sass.get("stsm", 0):
                extra_m = f" LDSM={sass.get('ldsm', 0)} STSM={sass.get('stsm', 0)}"
            print(
                f"  SASS SMEM: LDS.32={sass.get('lds_32', 0)} LDS.64={sass.get('lds_64', 0)} LDS.128={sass.get('lds_128', 0)} "
                f"STS.32={sass.get('sts_32', 0)} STS.64={sass.get('sts_64', 0)} STS.128={sass.get('sts_128', 0)}{extra_m}",
                file=stream,
            )
        # Group repeated conflict/fix lines by (source_file, source_line, fix) (or opcode when no fix)
        grouped: Dict[Tuple[Optional[str], Optional[int], Optional[str], Optional[str]], Dict[str, Any]] = {}
        for s in sites:
            if not s.get("bank_conflict_free", True) and s.get("impact_tier") != "likely-ptxas-fused":
                pc = int(s.get("pc", -1))
                op = str(s.get("opcode", "mem"))
                mw = s.get("max_way", "?")
                sf, sl = s.get("source_file"), s.get("source_line")
                fx = fix_by_kpc.get((kname, pc))
                gkey = (sf, sl, fx, None if fx else op)
                entry = grouped.get(gkey)
                if entry is None:
                    grouped[gkey] = {"count": 1, "first_pc": pc, "first_op": op, "max_way": mw}
                else:
                    entry["count"] += 1
                    if isinstance(mw, int) and isinstance(entry["max_way"], int):
                        entry["max_way"] = max(entry["max_way"], mw)
        for (sf, sl, fx, _), info in grouped.items():
            loc = f" ({os.path.basename(sf)}:{sl})" if sf and sl else (f" (line {sl})" if sl else "")
            cnt = info["count"]
            if cnt == 1:
                print(
                    f"  CONFLICT pc={info['first_pc']} {info['first_op']}{loc} maxWay={info['max_way']}"
                    + (f" -> FIX: {fx}" if fx else ""),
                    file=stream,
                )
            else:
                print(
                    f"  CONFLICT{loc} (x{cnt} sites, e.g. pc={info['first_pc']} {info['first_op']}, maxWay={info['max_way']})"
                    + (f" -> FIX: {fx}" if fx else ""),
                    file=stream,
                )
        for ps in k.get("parametric_sites") or []:
            p_lbl = ps.get("param_name", "param")
            if ps.get("param2_name"):
                p_lbl = f"{p_lbl},{ps['param2_name']}"
            wit = ps.get("worst_witness")
            wit_s = f" (worst={ps.get('worst_way', 1)}-way @ {ps.get('param_name', 'p')}={wit})" if wit is not None else ""
            print(
                f"  PARAM pc={ps.get('pc')} {ps.get('opcode')} param={p_lbl} "
                f"verdict={ps.get('verdict')} precondition: {ps.get('precondition')}{wit_s}",
                file=stream,
            )
        if check_global:
            for g in k.get("global_site_reports") or []:
                if not g.get("coalesced", True):
                    if "distinct_sectors_32b" in g:
                        print(
                            f"  [GLOBAL] pc={g.get('pc')} {g.get('opcode')}: "
                            f"{g.get('distinct_sectors_32b')} 32B sectors (ideal {g.get('ideal_sectors_32b')})",
                            file=stream,
                        )
                    else:
                        print(
                            f"  [GLOBAL] pc={g.get('pc')} {g.get('opcode')}: "
                            f"{g.get('distinct_cache_lines_64b')} cache lines (ideal {g.get('ideal_cache_lines_64b')})",
                            file=stream,
                        )
        for e in k_errs:
            print(f"  ERROR: {e}", file=stream)
    return n_err, n_conf, len(fixes)


GRID_FILENAMES = (".tilecert-grid.json", "tilecert-grid.json")
_SKIP_GRID_DIRS = {".git", ".venv", "venv", "node_modules", ".lake", "__pycache__", "build", "dist", "third_party"}


def _discover_grid_files(raw_targets: List[str]) -> List[str]:
    found: List[str] = []
    seen = set()
    for t in raw_targets:
        matched = glob.glob(t, recursive=True) if any(ch in t for ch in "*?[") else [t]
        for p in matched:
            if os.path.isdir(p):
                for root, dnames, fnames in os.walk(p):
                    dnames[:] = sorted(d for d in dnames if d not in _SKIP_GRID_DIRS)
                    for fn in sorted(fnames):
                        if fn in GRID_FILENAMES:
                            fp = os.path.join(root, fn)
                            rp = os.path.realpath(fp)
                            if rp not in seen:
                                seen.add(rp)
                                found.append(fp)
            elif os.path.isfile(p) and os.path.basename(p) in GRID_FILENAMES:
                rp = os.path.realpath(p)
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
    return found


def _is_auditable_filename(fn: str, include_bins: bool = True) -> bool:
    low = fn.lower()
    exts = AUDIT_EXTS + (NVIDIA_BIN_EXTS + AMD_BIN_EXTS if include_bins else ())
    return low.endswith(exts) or (include_bins and ".so." in low)


def _expand_targets(raw_targets: List[str], include_bins: bool = True) -> List[str]:
    files: List[str] = []
    seen = set()
    for t in raw_targets:
        matched = glob.glob(t, recursive=True) if any(ch in t for ch in "*?[") else [t]
        for p in matched:
            if os.path.isdir(p):
                for root, dnames, fnames in os.walk(p):
                    dnames[:] = sorted(d for d in dnames if d not in _SKIP_GRID_DIRS)
                    for fn in sorted(fnames):
                        if _is_auditable_filename(fn, include_bins=include_bins):
                            fp = os.path.join(root, fn)
                            rp = os.path.realpath(fp)
                            if rp not in seen:
                                seen.add(rp)
                                files.append(fp)
            elif os.path.isfile(p):
                rp = os.path.realpath(p)
                if rp not in seen:
                    seen.add(rp)
                    files.append(p)
    return files


def _unpack_binary(fpath: str, tmpdir: str, idx: int, arch: str) -> Tuple[List[Tuple[str, str, str]], Optional[str]]:
    """Unpack `.cubin`/`.so`/`.o` via `cuobjdump` or `.hsaco`/`.co` via `llvm-objdump`.
    Returns `(list of (subcmd, artifact_path, eff_arch), error_msg)`."""
    low = fpath.lower()
    if low.endswith(AMD_BIN_EXTS):
        objdump = _find_tool("TILECERT_LLVM_OBJDUMP", ("llvm-objdump", "/opt/rocm/llvm/bin/llvm-objdump", "llvm-objdump-18"))
        if not objdump:
            return [], f"llvm-objdump not found to disassemble {fpath}"
        r = subprocess.run([objdump, "-d", fpath], text=True, capture_output=True)
        if r.returncode != 0 or not r.stdout.strip():
            return [], f"llvm-objdump failed on {fpath}: {r.stderr.strip()}"
        out_s = os.path.join(tmpdir, f"{idx}_{Path(fpath).stem}.s")
        Path(out_s).write_text(r.stdout)
        return [("audit-amdgpu", out_s, "gfx942" if arch == "auto" else arch)], None

    cuobjdump = _find_tool("TILECERT_CUOBJDUMP", (
        "cuobjdump", "/usr/local/cuda/bin/cuobjdump",
        os.path.join(REPO_ROOT, ".venv/lib/python3.13/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
        os.path.join(REPO_ROOT, ".venv/lib/python3.12/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
    ))
    if not cuobjdump:
        return [], f"cuobjdump not found to unpack {fpath}"
    r = subprocess.run([cuobjdump, "--dump-ptx", fpath], text=True, capture_output=True)
    if r.returncode != 0:
        return [], f"cuobjdump failed on {fpath}: {r.stderr.strip()}"
    sections = _split_cuobjdump_ptx(r.stdout)
    out: List[Tuple[str, str, str]] = []
    for si, (sec_arch, sec_txt) in enumerate(sections):
        p = os.path.join(tmpdir, f"{idx}_{si}_{Path(fpath).stem}.ptx")
        Path(p).write_text(sec_txt)
        out.append(("audit-ptx", p, sec_arch if arch == "auto" else arch))
    return out, None


def cmd_audit(argv: List[str], prog: str = "tilecert audit", flat_json_records: bool = False) -> int:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Native Lean 4 GPU kernel audit (.cu, .hip, .ptx, .s, .ttgir, .cubin/.so/.hsaco, or dirs).",
    )
    p.add_argument("targets", nargs="+", help="Files, globs, or directories")
    p.add_argument("--arch", default="auto", help="Target arch (auto, sm_80, sm_90a, sm_100a, sm_120, gfx942, gfx950)")
    p.add_argument("--compiler", default="auto", choices=["auto", "nvcc", "clang", "hipcc"])
    p.add_argument("--std", default="c++20")
    p.add_argument("-I", "--include", action="append", default=[])
    p.add_argument("-D", "--define", action="append", default=[])
    p.add_argument("--compile-commands", default=None, help="Path to CMake compile_commands.json for per-file -I/-D flags")
    p.add_argument("--suggest-fix", dest="suggest_fix", action="store_true", default=True, help="Synthesize verified swizzle/padding fixes (default: on)")
    p.add_argument("--no-suggest-fix", dest="suggest_fix", action="store_false", help="Disable fix synthesis")
    p.add_argument("--hot-only", action="store_true", help="Report only loop-hot bank conflicts")
    p.add_argument("--first-party-only", action="store_true", help="Omit vendor CUB/Thrust/rocPRIM template kernels")
    p.add_argument("--check-global", action="store_true", help="Report uncoalesced global memory accesses")
    p.add_argument("--strict", action="store_true", help="Fail on unverified/opaque memory sites")
    p.add_argument("--lean", action="store_true", help="(always enabled; kept for CLI compatibility)")
    p.add_argument("--assume", action="append", default=[], help="Symbolic assumption: name=val or name%%mod=0")
    p.add_argument("--emit-cert", default=None, help="Output .lean certificate file or directory")
    p.add_argument("--json", default=None, help="Write JSON audit report to path")
    p.add_argument("--sarif", default=None, help="Write SARIF 2.1.0 report to path")
    p.add_argument("--baseline", default=None, help="Diff-only baseline JSON (exit 1 only on new findings)")
    p.add_argument("--quiet", "-q", action="store_true", help="Suppress per-kernel stdout summaries")
    p.add_argument("--fail-on-conflict", action="store_true", help="Exit 1 on bank conflicts in addition to hard errors")
    args = p.parse_args(argv)

    lean_cli = _find_lean_cli()
    if not lean_cli:
        print(_lean_cli_missing_msg(), file=sys.stderr)
        return 2

    baseline_doc: Any = None
    if args.baseline:
        from tilecert.baseline import load_baseline
        try:
            baseline_doc = load_baseline(args.baseline)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            print(f"ERROR: failed to load --baseline '{args.baseline}': {exc}", file=sys.stderr)
            return 2

    for t in args.targets:
        if not any(ch in t for ch in "*?[") and not os.path.exists(t):
            print(f"ERROR: target not found: {t}", file=sys.stderr)
            return 2

    grid_files = _discover_grid_files(args.targets)
    grid_set = {os.path.realpath(gf) for gf in grid_files}
    files = [f for f in _expand_targets(args.targets) if os.path.realpath(f) not in grid_set]
    bad_explicit = [f for f in files if not _is_auditable_filename(os.path.basename(f), include_bins=True)]
    if bad_explicit:
        print(f"ERROR: unsupported file type(s): {', '.join(bad_explicit)}", file=sys.stderr)
        return 2
    if not files and not grid_files:
        print(f"ERROR: no auditable targets matched: {args.targets}", file=sys.stderr)
        return 2

    base_dir = os.getcwd()
    all_json: List[Dict[str, Any]] = []
    flat_kernels: List[Dict[str, Any]] = []
    sarif_docs: List[Tuple[Dict[str, Any], str]] = []
    total_err = total_conf = total_fixes = compile_errors = 0

    with tempfile.TemporaryDirectory(prefix="tilecert_audit_") as tmpdir:
        for idx, fpath in enumerate(files):
            low = fpath.lower()
            jobs: List[Tuple[str, str, str]] = []
            sass_ops: Optional[Dict[str, Dict[str, int]]] = None
            if low.endswith(".cu"):
                out_ptx = os.path.join(tmpdir, f"{idx}_{Path(fpath).stem}.ptx")
                cc_inc, cc_def, cc_std = _load_compile_commands_flags(args.compile_commands, fpath)
                ok, ea, err = compile_cu_to_ptx(
                    fpath, out_ptx, args.arch, args.compiler,
                    cc_std or args.std, cc_inc + args.include, cc_def + args.define,
                )
                if not ok:
                    print(f"[FAIL] {fpath}: CUDA->PTX compilation failed:\n{err}", file=sys.stderr)
                    compile_errors += 1
                    continue
                jobs = [("audit-ptx", out_ptx, ea)]
            elif low.endswith(".hip"):
                out_s = os.path.join(tmpdir, f"{idx}_{Path(fpath).stem}.s")
                cc_inc, cc_def, cc_std = _load_compile_commands_flags(args.compile_commands, fpath)
                ok, ea, err = compile_hip_to_asm(
                    fpath, out_s, args.arch, args.compiler,
                    cc_std or args.std, cc_inc + args.include, cc_def + args.define,
                )
                if not ok:
                    print(f"[FAIL] {fpath}: HIP->AMDGPU compilation failed:\n{err}", file=sys.stderr)
                    compile_errors += 1
                    continue
                jobs = [("audit-amdgpu", out_s, ea)]
            elif low.endswith(".ptx"):
                ea = _detect_ptx_arch(Path(fpath).read_text(errors="replace")) if args.arch == "auto" else args.arch
                jobs = [("audit-ptx", fpath, ea)]
            elif low.endswith((".s", ".amdgcn")):
                jobs = [("audit-amdgpu", fpath, args.arch)]
            elif low.endswith(".ttgir"):
                jobs = [("audit-ttgir", fpath, args.arch)]
            elif low.endswith(NVIDIA_BIN_EXTS + AMD_BIN_EXTS) or ".so." in low:
                jobs, err = _unpack_binary(fpath, tmpdir, idx, args.arch)
                if low.endswith(NVIDIA_BIN_EXTS) or ".so." in low:
                    sass_ops = _extract_sass_smem_ops(fpath)
                if err:
                    print(f"[FAIL] {fpath}: {err}", file=sys.stderr)
                    compile_errors += 1
                    continue
                if not jobs and sass_ops:
                    rec = {"source_file": fpath, "kernels": [], "sass_smem_ops": sass_ops}
                    all_json.append(rec)
                    if not args.quiet:
                        for sk, sd in sass_ops.items():
                            if sd.get("total", 0) > 0:
                                print(
                                    f"[SASS] {fpath} :: {sk} LDS.32={sd['lds_32']} LDS.64={sd['lds_64']} LDS.128={sd['lds_128']} "
                                    f"STS.32={sd['sts_32']} STS.64={sd['sts_64']} STS.128={sd['sts_128']}"
                                )
                    continue
            else:
                continue

            for ji, (subcmd, artifact_path, eff_arch) in enumerate(jobs):
                cert_out: Optional[str] = None
                if args.emit_cert:
                    if len(files) == 1 and len(jobs) == 1 and args.emit_cert.endswith(".lean"):
                        Path(args.emit_cert).parent.mkdir(parents=True, exist_ok=True)
                        cert_out = args.emit_cert
                    else:
                        os.makedirs(args.emit_cert, exist_ok=True)
                        safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(fpath).stem)
                        cert_out = os.path.join(args.emit_cert, f"{idx}_{safe_stem}_{ji}_cert.lean")
                rc, j_obj, s_obj, stderr_txt = _run_lean_audit(
                    lean_cli, subcmd, artifact_path,
                    arch=None if eff_arch == "auto" else eff_arch,
                    suggest_fix=args.suggest_fix, hot_only=args.hot_only,
                    strict=args.strict, assumes=args.assume,
                    cert_path=cert_out, want_sarif=bool(args.sarif and not args.baseline),
                    first_party_only=args.first_party_only,
                    check_global=args.check_global,
                )
                if j_obj is None:
                    print(f"[FAIL] {fpath}: tilecert-lean exited {rc}: {stderr_txt}", file=sys.stderr)
                    compile_errors += 1
                    continue
                j_obj["source_file"] = fpath
                if sass_ops:
                    j_obj["sass_smem_ops"] = sass_ops
                    for k in j_obj.get("kernels") or []:
                        if isinstance(k, dict) and k.get("name") in sass_ops:
                            k["sass_smem_ops"] = sass_ops[k["name"]]
                all_json.append(j_obj)
                for k in j_obj.get("kernels") or []:
                    if isinstance(k, dict):
                        flat_kernels.append(dict(k, source=fpath))
                if s_obj is not None:
                    sarif_docs.append((s_obj, fpath))
                if not args.quiet:
                    ec, cc, fc = _print_lean_summary(fpath, subcmd, j_obj, check_global=args.check_global)
                else:
                    ec = sum(len(k.get("errors") or []) for k in (j_obj.get("kernels") or []) if isinstance(k, dict)) + len(j_obj.get("errors") or [])
                    if subcmd == "audit-ttgir":
                        ttg_sites = j_obj.get("shared_allocs") or j_obj.get("sites") or []
                        cc = sum(1 for s in ttg_sites if isinstance(s, dict) and not s.get("bank_conflict_free", s.get("bcf", True)))
                    else:
                        cc = sum(
                            int(k.get("smem_sites_bank_conflicts", k.get("lds_sites_bank_conflicts", 0)))
                            + sum(
                                1
                                for ps in (k.get("parametric_sites") or [])
                                if ps.get("verdict") == "ALWAYS_CONFLICT"
                                and ps.get("periodicity_proved", True)
                                and ps.get("kind") != "atomic"
                            )
                            for k in (j_obj.get("kernels") or [])
                            if isinstance(k, dict)
                        )
                    fc = len(j_obj.get("suggested_fixes") or [])
                total_err += ec
                total_conf += cc
                total_fixes += fc
                if not args.quiet and cert_out and os.path.isfile(cert_out):
                    print(f"  EMITTED_CERT={cert_out}")

    # Auto-discovered parametric swizzle grids (.tilecert-grid.json / tilecert-grid.json)
    for gf in grid_files:
        rg = subprocess.run([lean_cli, "check-parametric", "--grid-file", gf, "--json"], text=True, capture_output=True)
        try:
            gdoc = json.loads(rg.stdout) if rg.stdout.strip() else {"verified": False, "error": rg.stderr.strip()}
        except json.JSONDecodeError:
            gdoc = {"verified": False, "error": rg.stderr.strip() or rg.stdout.strip()}
        gdoc["source"] = gf
        all_json.append(gdoc)
        if gdoc.get("verified"):
            if not args.quiet:
                print(
                    f"[PASS] {gf} (parametric grid: {gdoc.get('points_checked', 0)} points verified, "
                    f"arch={gdoc.get('arch', '')}, width={gdoc.get('width', '')})"
                )
        else:
            total_err += 1
            ce = gdoc.get("counterexample")
            if isinstance(ce, dict):
                msg = (
                    f"parametric grid counterexample at param_n={ce.get('param_n')} "
                    f"{ce.get('swizzle')} (row={ce.get('row_bytes')}B): {ce.get('reason')}"
                )
            else:
                msg = str(gdoc.get("error", "parametric grid check failed"))
            if not args.quiet:
                print(f"[FAIL] {gf}: {msg}")
            sarif_docs.append((
                {
                    "runs": [{
                        "results": [{
                            "ruleId": "tilecert/parametric-grid-failure",
                            "level": "error",
                            "message": {"text": msg},
                            "locations": [{
                                "physicalLocation": {
                                    "artifactLocation": {"uri": gf},
                                    "region": {"startLine": 1},
                                }
                            }],
                        }]
                    }]
                },
                gf,
            ))

    if args.json:
        try:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            payload: Any = flat_kernels if flat_json_records else {"files": all_json}
            Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: failed to write --json '{args.json}': {exc}", file=sys.stderr)
            return 2

    if args.baseline:
        from tilecert.baseline import diff_against_baseline, findings_to_sarif
        diff = diff_against_baseline(all_json, baseline_doc, hot_only=args.hot_only)
        if args.sarif:
            norm_new = []
            for f in diff["new_findings"]:
                fc = dict(f)
                if fc.get("source_file"):
                    fc["source_file"] = _normalize_uri(str(fc["source_file"]), base_dir, "")
                norm_new.append(fc)
            try:
                Path(args.sarif).parent.mkdir(parents=True, exist_ok=True)
                Path(args.sarif).write_text(
                    json.dumps(findings_to_sarif(norm_new, tool_version=__version__), indent=2),
                    encoding="utf-8",
                )
            except OSError as exc:
                print(f"ERROR: failed to write --sarif '{args.sarif}': {exc}", file=sys.stderr)
                return 2
        if not args.quiet:
            print(
                f"BASELINE_DIFF: new={len(diff['new_findings'])} resolved={len(diff['resolved_findings'])} "
                f"unchanged={diff['unchanged_count']} compile_errors={compile_errors}"
            )
        return 0 if (diff["passed"] and compile_errors == 0) else 1

    if args.sarif:
        merged = merge_sarif_docs(sarif_docs, base_dir)
        try:
            Path(args.sarif).parent.mkdir(parents=True, exist_ok=True)
            Path(args.sarif).write_text(json.dumps(merged, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"ERROR: failed to write --sarif '{args.sarif}': {exc}", file=sys.stderr)
            return 2

    if not args.quiet:
        print(
            f"SUMMARY: files={len(files)} compile_errors={compile_errors} "
            f"errors={total_err} conflicts={total_conf} verified_fixes={total_fixes}"
        )
    if compile_errors > 0 or total_err > 0:
        return 1
    if args.fail_on_conflict and total_conf > 0:
        return 1
    return 0


def _collect_triton_artifacts(scan_dir: str, include_lowered: bool = True) -> List[str]:
    """Collect `.ttgir` and (by default) lowered `.amdgcn`/`.s`/`.ptx` files from a Triton
    cache/dump directory, deduplicating identical artifacts emitted in both `cache/` and `dump/`."""
    exts = (".ttgir", ".amdgcn", ".s", ".ptx") if include_lowered else (".ttgir",)
    found: List[str] = []
    seen_hashes: set[Tuple[str, str]] = set()
    for root, _, fnames in sorted(os.walk(scan_dir)):
        for fn in sorted(fnames):
            low = fn.lower()
            if not low.endswith(exts):
                continue
            fp = os.path.join(root, fn)
            try:
                digest = hashlib.sha256(Path(fp).read_bytes()).hexdigest()
            except OSError:
                continue
            ext = Path(low).suffix
            key = (ext, digest)
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            found.append(fp)
    # Order `.ttgir` before lowered assembly for predictable reports
    order = {".ttgir": 0, ".ptx": 1, ".amdgcn": 2, ".s": 3}
    found.sort(key=lambda p: (order.get(Path(p.lower()).suffix, 9), p))
    return found


def _parse_triton_kv(items: List[str], *, parse_literals: bool = False) -> Dict[str, Any]:
    """Parse repeatable `k=v` or comma-separated `k1=v1,k2=v2` CLI options."""
    out: Dict[str, Any] = {}
    for raw in items:
        for part in raw.split(","):
            tok = part.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"expected key=value pair, got '{tok}'")
            k, v = tok.split("=", 1)
            k, v = k.strip(), v.strip()
            if parse_literals:
                try:
                    out[k] = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    out[k] = v
            else:
                out[k] = v
    return out


def _resolve_triton_target_spec(arch: str, warp_size: Optional[int] = None) -> Tuple[str, Any, int]:
    """Map a TileCert `--arch` string to Triton `GPUTarget(backend, arch, warp_size)` arguments."""
    a = (arch or "sm_90a").strip().lower()
    if a in ("auto", "sm_90a", "sm_90", "sm90", "hopper", "h100"):
        return ("cuda", 90, warp_size or 32)
    if a in ("sm_100a", "sm_100", "sm100", "blackwell", "b200"):
        return ("cuda", 100, warp_size or 32)
    if a in ("sm_120", "sm120", "sm_120a"):
        return ("cuda", 120, warp_size or 32)
    if a in ("sm_80", "sm80", "ampere", "a100"):
        return ("cuda", 80, warp_size or 32)
    if a in ("sm_89", "sm89", "ada"):
        return ("cuda", 89, warp_size or 32)
    if a in ("gfx942", "cdna3", "mi300x"):
        return ("hip", "gfx942", warp_size or 64)
    if a in ("gfx950", "cdna4", "mi350x", "mi355x"):
        return ("hip", "gfx950", warp_size or 64)
    if a.startswith("gfx"):
        return ("hip", a, warp_size or 64)
    m = re.match(r"^sm_?(\d+)", a)
    if m:
        return ("cuda", int(m.group(1)), warp_size or 32)
    raise ValueError(f"unsupported Triton offline target arch '{arch}'")


def _default_divisible_indices(
    arg_names: List[str],
    signature: Dict[str, str],
    explicit: Optional[List[str]] = None,
) -> Tuple[int, ...]:
    """Compute parameter indices that should receive `tt.divisibility=16` during offline
    Triton compilation (matching Triton JIT hints so AMD buffer ops avoid
    `unrealized_conversion_cast` failures)."""
    if explicit is not None:
        wanted = {x.strip() for x in explicit if x.strip()}
        return tuple(i for i, nm in enumerate(arg_names) if nm in wanted)
    idxs: List[int] = []
    for i, nm in enumerate(arg_names):
        ty = signature.get(nm, "")
        if not ty:
            continue
        low = nm.lower()
        if ty.startswith("*") or "stride" in low or low.startswith("ld"):
            idxs.append(i)
    return tuple(idxs)


def _compile_triton_offline(
    *,
    py_file: str,
    kernel_name: str,
    signature: Dict[str, str],
    constexprs: Dict[str, Any],
    arch: str,
    out_dir: str,
    num_warps: int = 4,
    num_stages: int = 2,
    warp_size: Optional[int] = None,
    divisibility_hints: bool = True,
    divisible_args: Optional[List[str]] = None,
) -> List[str]:
    """Compile a `@triton.jit` / `@gluon.jit` kernel offline (no GPU required) via
    `triton.compile(ASTSource(...), target=GPUTarget(...))` and dump `.ttgir` + lowered
    `.ptx`/`.amdgcn` into `out_dir`."""
    try:
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
    except ImportError as exc:
        raise RuntimeError(
            f"offline Triton compilation requires `triton` to be installed in this Python environment ({exc})"
        ) from exc

    mod_path = Path(py_file).resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Triton kernel source file not found: {py_file}")
    backend, arch_val, ws = _resolve_triton_target_spec(arch, warp_size=warp_size)

    # Install lightweight GPU-less torch.cuda mocks when running on a CPU-only machine so
    # kernel modules that query device properties at import time load cleanly.
    torch_orig: Dict[str, Any] = {}
    try:
        import torch  # type: ignore[import-not-found]
        if not torch.cuda.is_available():
            is_hip = backend == "hip"
            cap = (9, 0) if not is_hip else (9, 5 if "950" in str(arch_val) else 4)
            if not is_hip and isinstance(arch_val, int):
                cap = (arch_val // 10, arch_val % 10)

            class _OfflineDevProps:
                major, minor = cap
                multi_processor_count = 132
                total_memory = 80 * 1024**3
                warp_size = 64 if is_hip else 32
                name = "AMD Instinct MI350X" if is_hip else "NVIDIA H100 80GB HBM3"
                gcnArchName = str(arch_val) if is_hip else ""

            for attr, fn_mock in (
                ("is_available", lambda: True),
                ("device_count", lambda: 1),
                ("current_device", lambda: 0),
                ("get_device_capability", lambda device=None: cap),
                ("get_device_properties", lambda device=None: _OfflineDevProps()),
            ):
                if hasattr(torch.cuda, attr):
                    torch_orig[attr] = getattr(torch.cuda, attr)
                    setattr(torch.cuda, attr, fn_mock)
    except Exception:
        pass

    parent_dir = str(mod_path.parent)
    added_path = parent_dir not in sys.path
    if added_path:
        sys.path.insert(0, parent_dir)
    try:
        spec = importlib.util.spec_from_file_location(f"_tilecert_triton_{mod_path.stem}", str(mod_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load Python module from {py_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if added_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)
        if torch_orig:
            try:
                import torch  # type: ignore[import-not-found]
                for attr, orig in torch_orig.items():
                    setattr(torch.cuda, attr, orig)
            except Exception:
                pass

    fn = getattr(mod, kernel_name, None)
    if fn is None:
        raise AttributeError(f"kernel '{kernel_name}' not found in {py_file}")

    arg_names: List[str] = list(getattr(fn, "arg_names", list(signature.keys())))
    target = GPUTarget(backend, arch_val, ws)

    attrs: Any = None
    if divisibility_hints:
        div16 = _default_divisible_indices(arg_names, signature, explicit=divisible_args)
        if div16:
            try:
                from triton.backends.compiler import AttrsDescriptor

                attrs = AttrsDescriptor(divisible_by_16=div16)
            except Exception:
                attrs = {(i,): [["tt.divisibility", 16]] for i in div16}

    src_kwargs: Dict[str, Any] = {"fn": fn, "signature": signature, "constexprs": constexprs}
    if attrs is not None:
        src_kwargs["attrs"] = attrs
    try:
        src = ASTSource(**src_kwargs)
    except TypeError:
        # Older Triton versions use `constants` instead of `constexprs`
        src_kwargs.pop("constexprs", None)
        src_kwargs["constants"] = constexprs
        src = ASTSource(**src_kwargs)

    options = {"num_warps": num_warps, "num_stages": num_stages}
    compiled = triton.compile(src, target=target, options=options)

    emitted: List[str] = []
    asm_map = getattr(compiled, "asm", {}) or {}
    safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", kernel_name)
    for key, ext in (("ttgir", ".ttgir"), ("ptx", ".ptx"), ("amdgcn", ".amdgcn")):
        content = asm_map.get(key)
        if content:
            out_path = os.path.join(out_dir, f"{safe_name}{ext}")
            if isinstance(content, bytes):
                Path(out_path).write_bytes(content)
            else:
                Path(out_path).write_text(str(content), encoding="utf-8")
            emitted.append(out_path)
    return emitted


def cmd_audit_triton(argv: List[str]) -> int:
    cmd_args: List[str] = []
    if "--" in argv:
        sep = argv.index("--")
        opt_argv, cmd_args = argv[:sep], argv[sep + 1 :]
    else:
        opt_argv = argv

    p = argparse.ArgumentParser(prog="tilecert audit-triton")
    p.add_argument("--dir", default=None, help="Directory of pre-dumped Triton .ttgir/.amdgcn/.ptx artifacts")
    p.add_argument("--offline", action="store_true", help="Compile a Triton/Gluon kernel offline without a GPU")
    p.add_argument("--file", default=None, help="Python file containing the @triton.jit/@gluon.jit kernel (--offline)")
    p.add_argument("--kernel", default=None, help="Kernel function name (or file.py:kernel_name) (--offline)")
    p.add_argument("--sig", action="append", default=[], help="Signature pairs k=ty (e.g. x_ptr=*bf16,stride=i32)")
    p.add_argument("--constexpr", action="append", default=[], help="Constexpr pairs k=val (e.g. BLOCK_M=64)")
    p.add_argument("--num-warps", type=int, default=4, help="Triton num_warps for --offline (default: 4)")
    p.add_argument("--num-stages", type=int, default=2, help="Triton num_stages for --offline (default: 2)")
    p.add_argument("--warp-size", type=int, default=None, help="Override Triton GPUTarget warp_size")
    p.add_argument("--divisible-by-16", default=None, help="Comma-separated arg names for tt.divisibility=16 hints")
    p.add_argument("--no-divisibility-hints", action="store_true", help="Disable automatic tt.divisibility=16 hints")
    p.add_argument("--dump-dir", default=None, help="Optional directory to keep compiled offline artifacts")
    p.add_argument("--ttgir-only", action="store_true", help="Audit only .ttgir (skip lowered .amdgcn/.ptx)")
    p.add_argument("--arch", default="auto")
    p.add_argument("--suggest-fix", dest="suggest_fix", action="store_true", default=True)
    p.add_argument("--no-suggest-fix", dest="suggest_fix", action="store_false")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--hot-only", action="store_true")
    p.add_argument("--emit-cert", default=None)
    p.add_argument("--json", default=None)
    p.add_argument("--sarif", default=None)
    p.add_argument("--fail-on-conflict", action="store_true")
    args = p.parse_args(opt_argv)

    if not args.offline and not args.dir and not cmd_args:
        print("ERROR: provide `--dir <triton_dir>`, `--offline --file F --kernel K --sig ...`, or `-- <command...>`", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="tilecert_triton_") as tmpdir:
        artifacts: List[str] = []
        if args.offline:
            py_file = args.file
            kname = args.kernel
            if not py_file and kname and ":" in kname:
                py_file, kname = kname.rsplit(":", 1)
            if not py_file or not kname:
                print("ERROR: `--offline` requires `--file <kernel.py> --kernel <fn_name>` (or `--kernel file.py:fn`)", file=sys.stderr)
                return 2
            try:
                sig = _parse_triton_kv(args.sig, parse_literals=False)
                cexpr = _parse_triton_kv(args.constexpr, parse_literals=True)
                div_list = [x.strip() for x in args.divisible_by_16.split(",") if x.strip()] if args.divisible_by_16 else None
                out_dir = args.dump_dir or tmpdir
                os.makedirs(out_dir, exist_ok=True)
                eff_arch = "sm_90a" if args.arch == "auto" else args.arch
                artifacts = _compile_triton_offline(
                    py_file=py_file,
                    kernel_name=kname,
                    signature=sig,
                    constexprs=cexpr,
                    arch=eff_arch,
                    out_dir=out_dir,
                    num_warps=args.num_warps,
                    num_stages=args.num_stages,
                    warp_size=args.warp_size,
                    divisibility_hints=not args.no_divisibility_hints,
                    divisible_args=div_list,
                )
            except Exception as exc:
                print(f"ERROR: offline Triton compilation failed: {exc}", file=sys.stderr)
                return 2
            if args.ttgir_only:
                artifacts = [a for a in artifacts if a.lower().endswith(".ttgir")]
        else:
            scan_dir = args.dir
            if scan_dir:
                if not os.path.isdir(scan_dir):
                    print(f"ERROR: Triton artifact directory not found: {scan_dir}", file=sys.stderr)
                    return 2
            else:
                cache_dir, dump_dir = os.path.join(tmpdir, "cache"), os.path.join(tmpdir, "dump")
                os.makedirs(cache_dir, exist_ok=True)
                os.makedirs(dump_dir, exist_ok=True)
                env = dict(os.environ, TRITON_CACHE_DIR=cache_dir, TRITON_ALWAYS_COMPILE="1", TRITON_KERNEL_DUMP="1", TRITON_DUMP_DIR=dump_dir)
                print(f"[TileCert audit-triton] running: {' '.join(cmd_args)}", file=sys.stderr)
                try:
                    res = subprocess.run(cmd_args, env=env)
                except OSError as exc:
                    print(f"ERROR: failed to execute command '{cmd_args[0]}': {exc}", file=sys.stderr)
                    return 2
                if res.returncode != 0:
                    return res.returncode
                scan_dir = tmpdir
            artifacts = _collect_triton_artifacts(scan_dir, include_lowered=not args.ttgir_only)

        if not artifacts:
            print("[TileCert audit-triton] WARNING: no .ttgir/.amdgcn/.ptx artifacts found", file=sys.stderr)
            return 0
        fwd = list(artifacts)
        if args.arch != "auto":
            fwd += ["--arch", args.arch]
        if not args.suggest_fix:
            fwd.append("--no-suggest-fix")
        if args.strict:
            fwd.append("--strict")
        if args.hot_only:
            fwd.append("--hot-only")
        if args.emit_cert:
            fwd += ["--emit-cert", args.emit_cert]
        if args.json:
            fwd += ["--json", args.json]
        if args.sarif:
            fwd += ["--sarif", args.sarif]
        if args.fail_on_conflict:
            fwd.append("--fail-on-conflict")
        return cmd_audit(fwd, prog="tilecert audit-triton")


def _cmd_wrap_compiler(argv: List[str], kind: str) -> int:
    is_hip = kind == "hipcc"
    env_key = "TILECERT_REAL_HIPCC" if is_hip else "TILECERT_REAL_NVCC"
    real_bin = os.environ.get(env_key)
    report_dir = os.environ.get("TILECERT_REPORT_DIR", ".tilecert_reports")
    strict = os.environ.get("TILECERT_STRICT", "0") == "1"

    comp_args: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            comp_args.extend(argv[i + 1 :])
            break
        if a in ("--real-nvcc", "--real-hipcc") and i + 1 < len(argv):
            real_bin = argv[i + 1]
            i += 2
            continue
        if a == "--report-dir" and i + 1 < len(argv):
            report_dir = argv[i + 1]
            i += 2
            continue
        if a == "--strict":
            strict = True
            i += 1
            continue
        if a in ("--lean", "--no-smem-sites"):
            i += 1
            continue
        comp_args.append(a)
        i += 1

    cands = _hipcc_candidates() if is_hip else _nvcc_candidates()
    if real_bin:
        tool = real_bin if os.path.isabs(real_bin) else shutil.which(real_bin)
        if not _is_executable_file(tool):
            print(f"ERROR: TileCert wrap-{kind}: real compiler '{real_bin}' not found or not executable", file=sys.stderr)
            return 2
    else:
        tool = _find_tool(env_key, cands)
    if not tool:
        print(f"ERROR: TileCert wrap-{kind} could not locate real `{kind}`", file=sys.stderr)
        return 2

    rc = subprocess.run([tool] + comp_args).returncode
    if rc != 0 or any(f in comp_args for f in ("--version", "-V", "--help", "-h", "-E", "-M", "-MM")):
        return rc

    inputs = [a for a in comp_args if a.endswith((".hip", ".cu", ".cuh"))]
    if not inputs:
        return 0
    lean_cli = _find_lean_cli()
    if not lean_cli:
        print(f"[TileCert wrap-{kind}] WARNING: tilecert-lean not found; skipping audit", file=sys.stderr)
        return 1 if strict else 0

    sidecar: List[str] = []
    skip_next = False
    for a in comp_args:
        if skip_next:
            skip_next = False
            continue
        if a in ("-o", "--output-file", "-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if a in ("-c", "-S", "-ptx", "--ptx", "-cubin", "--cubin", "-fatbin", "--genco", "-fgpu-rdc", "-dc", "-rdc=true", "-MD", "-MMD", "-MP"):
            continue
        if a.startswith("--output-file="):
            continue
        if a.startswith("-o") and len(a) > 2 and not a.startswith(("-offload", "-opt", "-obj", "-openmp")):
            continue
        sidecar.append(a)

    suf = ".s" if is_hip else ".ptx"
    with tempfile.NamedTemporaryFile(suffix=suf, delete=False) as tf:
        tmp_out = tf.name
    try:
        scmd = ([tool, "--cuda-device-only", "-S", "-gline-tables-only"] if is_hip else [tool, "-ptx", "-lineinfo"]) + sidecar + ["-o", tmp_out]
        sres = subprocess.run(scmd, text=True, capture_output=True)
        if sres.returncode != 0 or not os.path.isfile(tmp_out):
            if strict:
                print(f"[TileCert wrap-{kind}] WARNING: sidecar IR emission failed for {inputs[0]}: {(sres.stderr or sres.stdout).strip()[:200]}", file=sys.stderr)
            return 0
        src_label = inputs[0]
        subcmd = "audit-amdgpu" if is_hip else "audit-ptx"
        arch: Optional[str] = None
        if is_hip:
            for a in comp_args:
                if a.startswith("--offload-arch="):
                    arch = a.split("=", 1)[1].split(":")[0]
                    break
        else:
            arch = _detect_ptx_arch(Path(tmp_out).read_text(errors="replace"))
        lrc, j_obj, _, _ = _run_lean_audit(lean_cli, subcmd, tmp_out, arch, True, False, strict, [], None, False)
        if j_obj is None:
            return 0
        os.makedirs(report_dir, exist_ok=True)
        digest = hashlib.sha1((src_label + ":" + " ".join(comp_args)).encode()).hexdigest()[:10]
        safe_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(src_label))
        rep_path = os.path.join(report_dir, f"{safe_base}.{digest}.json")
        with tempfile.NamedTemporaryFile("w", dir=report_dir, prefix=".tmp_", suffix=".json", delete=False, encoding="utf-8") as rtf:
            rtf.write(json.dumps(j_obj, indent=2))
            tmp_rep = rtf.name
        os.replace(tmp_rep, rep_path)
        n_err, n_conf, n_fix = _print_lean_summary(src_label, subcmd, j_obj, stream=sys.stderr)
        print(f"[TileCert wrap-{kind}] {src_label}: errors={n_err} conflicts={n_conf} fixes={n_fix} -> {rep_path}", file=sys.stderr)
        return 1 if (strict and (lrc != 0 or n_err > 0)) else 0
    finally:
        if os.path.exists(tmp_out):
            os.unlink(tmp_out)


def _first_positional(argv: List[str]) -> Optional[str]:
    val_flags = {
        "--arch", "--width", "--elem-bytes", "--access-mode", "--tma", "--eval-idx", "--2d", "--kind",
        "--rows", "--cols", "--limit", "--vec", "--per-phase", "--max-phase", "--swizzle", "--mode",
        "--base", "--ptx-expr", "--expr", "--read-expr", "--iv-bound", "--layout", "--compiler", "--std",
        "-I", "--include", "-D", "--define", "--json", "--sarif", "--sf", "--fmt", "--mn", "--k",
        "--batches", "--stride-sfk", "--buf-bytes", "--baseline", "--assume", "--emit-cert",
        "--compile-commands",
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            return argv[i + 1] if i + 1 < len(argv) else None
        if a in val_flags:
            i += 2
            continue
        if a.startswith("-"):
            i += 1
            continue
        return a
    return None


def _has_flag(argv: List[str], flag: str) -> bool:
    pfx = flag + "="
    return any(a == flag or a.startswith(pfx) for a in argv)


def _replace_flag(argv: List[str], old: str, new: str) -> List[str]:
    pfx = old + "="
    out: List[str] = []
    for a in argv:
        if a == old:
            out.append(new)
        elif a.startswith(pfx):
            out.append(new + "=" + a[len(pfx):])
        else:
            out.append(a)
    return out


def _cmd_unified_check(argv: List[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: tilecert check <target|flags>")
        print("  tilecert check <file.cu|.hip|.ptx|.s|.ttgir|.cubin|.hsaco|.so|dir> [--arch ...] [--json F] [--sarif F] [--strict]")
        print("  tilecert check <file.cuh|.hpp|.py> [--arch sm90|sm100]")
        print("  tilecert check --layout \"<expr>\" [--arch sm90|sm100] [--width b32|b64|b128|b256|ldmatrix_x4]")
        print("  tilecert check --tma <DISABLE|SW32|SW64|SW128|SW128_32B|SW128_64B> --base <bytes> [--arch sm90|sm100|sm120]")
        print("  tilecert check --2d <fi128|tl-cdna|swizzle> --rows R --cols C [--limit L]")
        print("  tilecert check --sf <nvfp4|mxfp4|mxfp8> --mn M --k K [--batches L] [--stride-sfk N] [--buf-bytes B]")
        print("  tilecert check --ptx-expr \"<sexpr>\" [--width <w>] [--iv-bound N]")
        return 0
    if _has_flag(argv, "--layout"):
        return _delegate_lean("check", argv)
    if _has_flag(argv, "--tma"):
        return _delegate_lean("check-tma", _replace_flag(argv, "--tma", "--mode"))
    if _has_flag(argv, "--2d"):
        return _delegate_lean("check-2d", _replace_flag(argv, "--2d", "--kind"))
    if _has_flag(argv, "--sf"):
        return _delegate_lean("check-sf", _replace_flag(argv, "--sf", "--fmt"))
    if _has_flag(argv, "--ptx-expr"):
        return _delegate_lean("check-ptx-expr", _replace_flag(argv, "--ptx-expr", "--expr"))
    target = _first_positional(argv)
    if target is None:
        print("ERROR: `tilecert check` requires a file/directory target or --layout / --tma / --2d / --sf / --ptx-expr", file=sys.stderr)
        return 2
    if target.lower().endswith((".cuh", ".hpp", ".h", ".py")):
        return _delegate_lean("scan", argv)
    return cmd_audit(argv, prog="tilecert check", flat_json_records=True)


def _is_store_opcode(op: str) -> bool:
    o = (op or "").lower()
    return (
        o.startswith("st.")
        or o.startswith("ds_write")
        or o.startswith("ds_store")
        or o.startswith("atom.")
        or o.startswith("red.")
        or "stmatrix" in o
    )


def _first_present_int(d: Dict[str, Any], keys: Tuple[str, ...], default: int) -> int:
    for k in keys:
        v = d.get(k)
        if v is not None and not isinstance(v, bool):
            return int(v)
    return default


def _extract_rw_metrics(k: Dict[str, Any]) -> Dict[str, int]:
    reports = k.get("smem_site_reports") or k.get("lds_site_reports") or k.get("sites") or []
    rd_sites = wr_sites = 0
    rd_conf = wr_conf = 0
    rd_hot = wr_hot = 0
    rd_max = wr_max = 1
    rd_excess = wr_excess = 0
    total_wf = 0
    for s in reports:
        if not isinstance(s, dict):
            continue
        op = str(s.get("opcode") or "")
        is_st = bool(s["is_store"]) if "is_store" in s else _is_store_opcode(op)
        if is_st:
            wr_sites += 1
        else:
            rd_sites += 1
        if s.get("impact_tier") == "likely-ptxas-fused":
            total_wf += _first_present_int(s, ("total_wavefronts",), 1)
            continue
        way = int(s.get("max_way", 1) or 1)
        hot = bool(s.get("in_loop", False))
        ex = _first_present_int(
            s,
            ("excess_wavefronts", "extra_wavefronts", "stall_cycles", "excess_stall_cycles"),
            max(0, way - 1),
        )
        total_wf += _first_present_int(s, ("total_wavefronts",), 1 + ex)
        if way > 1 or ex > 0:
            if is_st:
                wr_conf += 1
                wr_max = max(wr_max, way)
                wr_excess += ex
                if hot:
                    wr_hot += 1
            else:
                rd_conf += 1
                rd_max = max(rd_max, way)
                rd_excess += ex
                if hot:
                    rd_hot += 1
    return {
        "rd_sites": rd_sites,
        "wr_sites": wr_sites,
        "rd_conflicts": rd_conf,
        "wr_conflicts": wr_conf,
        "rd_hot": rd_hot,
        "wr_hot": wr_hot,
        "rd_max_way": rd_max,
        "wr_max_way": wr_max,
        "rd_excess": rd_excess,
        "wr_excess": wr_excess,
        "total_sites": int(k.get("smem_sites_total") or k.get("lds_sites_total") or len(reports)),
        "computed_wf": total_wf,
    }


def _compare_ttgir_reports(before_doc: Dict[str, Any], after_doc: Dict[str, Any]) -> Dict[str, Any]:
    def _summarize(doc: Dict[str, Any]) -> Dict[str, Any]:
        allocs = [a for a in (doc.get("shared_allocs") or []) if isinstance(a, dict)]
        confs = sum(
            1 for a in allocs
            if a.get("bank_conflict_free") is False or a.get("valid") is False or int(a.get("max_way", 1) or 1) > 1
        )
        stalls = sum(int(a.get("stall_metric", 0) or 0) for a in allocs)
        tmem_bad = sum(1 for t in (doc.get("tmem_allocs") or []) if isinstance(t, dict) and t.get("valid") is False)
        errs = [str(e) for e in (doc.get("errors") or [])]
        return {"allocs": len(allocs), "conflicts": confs, "stalls": stalls, "tmem_bad": tmem_bad, "errors": errs}

    b = _summarize(before_doc)
    a = _summarize(after_doc)
    regressions: List[str] = []
    if a["conflicts"] > b["conflicts"] or a["stalls"] > b["stalls"]:
        regressions.append(
            f"[TTGIR CONFLICT REGRESSION] conflicts {b['conflicts']}->{a['conflicts']}, stalls {b['stalls']}->{a['stalls']}"
        )
    if a["tmem_bad"] > b["tmem_bad"]:
        regressions.append(f"[TMEM REGRESSION] invalid TMEM allocs {b['tmem_bad']}->{a['tmem_bad']}")
    new_errs = [e for e in a["errors"] if e not in b["errors"]]
    for e in new_errs:
        regressions.append(f"[NEW ERROR] <ttgir>: {e}")

    if regressions:
        status = "CONFLICT_REGRESSION" if (a["conflicts"] > b["conflicts"] or a["stalls"] > b["stalls"]) else "ERROR_REGRESSION"
    elif a["conflicts"] < b["conflicts"] or a["stalls"] < b["stalls"] or a["tmem_bad"] < b["tmem_bad"] or len(a["errors"]) < len(b["errors"]):
        status = "IMPROVED"
    else:
        status = "UNCHANGED"

    return {
        "passed": len(regressions) == 0,
        "isa": "ttgir",
        "dropped_kernels": [],
        "regressions": regressions,
        "kernels": [{
            "kernel": "<ttgir>",
            "status": status,
            "before_conflicts": b["conflicts"],
            "after_conflicts": a["conflicts"],
            "before_wavefronts": b["stalls"],
            "after_wavefronts": a["stalls"],
            "wavefront_delta": a["stalls"] - b["stalls"],
            "before_ops": {"b32": 0, "b64": 0, "b128": 0},
            "after_ops": {"b32": 0, "b64": 0, "b128": 0},
            "vectorization_regression": False,
            "wavefront_regression": a["stalls"] > b["stalls"],
            "load_regression": False,
            "store_regression": False,
            "spill_regression": False,
            "new_errors": new_errs,
        }],
    }


def _is_ttgir_doc(doc: Dict[str, Any]) -> bool:
    return doc.get("isa") == "ttgir" or ("shared_allocs" in doc and "kernels" not in doc)


def compare_ptx_reports(before_doc: Dict[str, Any], after_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two TileCert JSON reports (PTX, AMDGPU, or TTGIR) before vs after a kernel patch
    for separate load/store bank-conflict regressions, vectorization splits, register spills,
    new safety/descriptor errors, and dropped kernels."""
    b_ttgir = _is_ttgir_doc(before_doc)
    a_ttgir = _is_ttgir_doc(after_doc)
    if b_ttgir != a_ttgir:
        return {
            "passed": False,
            "dropped_kernels": [],
            "regressions": [
                "[ISA MISMATCH] cannot compare a TTGIR report against a PTX/AMDGPU kernel report"
            ],
            "kernels": [],
        }
    if b_ttgir and a_ttgir:
        return _compare_ttgir_reports(before_doc, after_doc)

    b_kernels = [k for k in (before_doc.get("kernels") or []) if isinstance(k, dict)]
    a_kernels = [k for k in (after_doc.get("kernels") or []) if isinstance(k, dict)]
    a_by_name = {str(k.get("name", "")): k for k in a_kernels}
    b_names = {str(k.get("name", "")) for k in b_kernels}

    pairs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    dropped_kernels: List[str] = []
    matched_after: set[str] = set()
    for bk in b_kernels:
        nm = str(bk.get("name", "<kernel>"))
        if nm in a_by_name:
            pairs.append((nm, bk, a_by_name[nm]))
            matched_after.add(nm)
        else:
            dropped_kernels.append(nm)
    # Single-kernel fallback when before/after use different symbol names
    if not pairs and len(b_kernels) == 1 and len(a_kernels) == 1:
        nm = f"{b_kernels[0].get('name', '<before>')} -> {a_kernels[0].get('name', '<after>')}"
        pairs.append((nm, b_kernels[0], a_kernels[0]))
        matched_after.add(str(a_kernels[0].get("name", "")))
        dropped_kernels = []

    results: List[Dict[str, Any]] = []
    regressions: List[str] = []
    for dk in dropped_kernels:
        regressions.append(f"[DROPPED KERNEL] {dk} disappeared after patch")

    any_regression = bool(dropped_kernels)
    for ak in a_kernels:
        anm = str(ak.get("name", "<kernel>"))
        if anm in matched_after or anm in b_names:
            continue
        am_new = _extract_rw_metrics(ak)
        new_k_errs = [str(e) for e in (ak.get("errors") or [])]
        new_k_conf = int(ak.get("smem_sites_bank_conflicts", ak.get("lds_sites_bank_conflicts", am_new["rd_conflicts"] + am_new["wr_conflicts"])))
        if new_k_errs:
            any_regression = True
            for e in new_k_errs:
                regressions.append(f"[ADDED KERNEL ERROR] {anm}: {e}")
        if new_k_conf > 0:
            any_regression = True
            regressions.append(f"[ADDED KERNEL CONFLICT] {anm}: new kernel has {new_k_conf} bank conflict(s)")
    for nm, bk, ak in pairs:
        bm = _extract_rw_metrics(bk)
        am = _extract_rw_metrics(ak)

        b_conf = int(bk.get("smem_sites_bank_conflicts", bk.get("lds_sites_bank_conflicts", bm["rd_conflicts"] + bm["wr_conflicts"])))
        a_conf = int(ak.get("smem_sites_bank_conflicts", ak.get("lds_sites_bank_conflicts", am["rd_conflicts"] + am["wr_conflicts"])))
        b_wf = int(bk.get("total_smem_wavefronts", bk.get("total_lds_wavefronts", bm["computed_wf"])))
        a_wf = int(ak.get("total_smem_wavefronts", ak.get("total_lds_wavefronts", am["computed_wf"])))
        b_b32 = int(bk.get("smem_ops_b32", 0))
        a_b32 = int(ak.get("smem_ops_b32", 0))
        b_b64 = int(bk.get("smem_ops_b64", 0))
        a_b64 = int(ak.get("smem_ops_b64", 0))
        b_b128 = int(bk.get("smem_ops_b128", 0))
        a_b128 = int(ak.get("smem_ops_b128", 0))
        b_vec = b_b64 + b_b128
        a_vec = a_b64 + a_b128
        b_spills = int(bk.get("local_spill_ops", 0) or 0)
        a_spills = int(ak.get("local_spill_ops", 0) or 0)

        # Also check SASS histograms when available on both reports
        b_sass = bk.get("sass_smem_ops") if isinstance(bk.get("sass_smem_ops"), dict) else None
        a_sass = ak.get("sass_smem_ops") if isinstance(ak.get("sass_smem_ops"), dict) else None
        sass_vec_regressed = False
        if b_sass and a_sass:
            b_sv = int(b_sass.get("lds_64", 0)) + int(b_sass.get("lds_128", 0)) + int(b_sass.get("sts_64", 0)) + int(b_sass.get("sts_128", 0))
            a_sv = int(a_sass.get("lds_64", 0)) + int(a_sass.get("lds_128", 0)) + int(a_sass.get("sts_64", 0)) + int(a_sass.get("sts_128", 0))
            b_s32 = int(b_sass.get("lds_32", 0)) + int(b_sass.get("sts_32", 0))
            a_s32 = int(a_sass.get("lds_32", 0)) + int(a_sass.get("sts_32", 0))
            sass_vec_regressed = (a_sv < b_sv) and (a_s32 > b_s32)

        vec_regressed = sass_vec_regressed or (
            (a_vec < b_vec) and (a_b32 > b_b32) and (a_wf >= b_wf)
        ) or (
            b_b128 > 0 and a_b128 < b_b128 and am["total_sites"] > bm["total_sites"]
        ) or (
            b_b64 > 0 and a_b64 < b_b64 and a_b128 <= b_b128 and am["total_sites"] > bm["total_sites"]
        )

        rd_improved = (am["rd_excess"] < bm["rd_excess"]) or (am["rd_max_way"] < bm["rd_max_way"])
        wr_improved = (am["wr_excess"] < bm["wr_excess"]) or (am["wr_max_way"] < bm["wr_max_way"])
        rd_reg = (
            am["rd_max_way"] > bm["rd_max_way"]
            or am["rd_excess"] > bm["rd_excess"]
            or am["rd_hot"] > bm["rd_hot"]
        )
        wr_reg = (
            am["wr_max_way"] > bm["wr_max_way"]
            or am["wr_excess"] > bm["wr_excess"]
            or am["wr_hot"] > bm["wr_hot"]
        )
        spill_reg = a_spills > b_spills
        wf_regressed = a_wf > b_wf
        conf_regressed = a_conf > b_conf

        b_errs = [str(e) for e in (bk.get("errors") or [])]
        a_errs = [str(e) for e in (ak.get("errors") or [])]
        new_errs = [e for e in a_errs if e not in b_errs]

        b_psites = bk.get("parametric_sites") or []
        a_psites = ak.get("parametric_sites") or []
        b_param_always_conf = sum(
            1
            for p in b_psites
            if p.get("verdict") == "ALWAYS_CONFLICT"
            and p.get("periodicity_proved", True)
            and p.get("kind") != "atomic"
        )
        a_param_always_conf = sum(
            1
            for p in a_psites
            if p.get("verdict") == "ALWAYS_CONFLICT"
            and p.get("periodicity_proved", True)
            and p.get("kind") != "atomic"
        )
        b_param_worst_way = max((int(p.get("worst_way", 1)) for p in b_psites), default=1)
        a_param_worst_way = max((int(p.get("worst_way", 1)) for p in a_psites), default=1)
        param_reg = (a_param_always_conf > b_param_always_conf) or (
            bool(b_psites) and a_param_worst_way > b_param_worst_way
        )
        param_improved = bool(b_psites) and (
            a_param_always_conf < b_param_always_conf or a_param_worst_way < b_param_worst_way
        )

        if vec_regressed:
            regressions.append(
                f"[VECTORIZATION REGRESSION] {nm}: ops(b32/b64/b128) {b_b32}/{b_b64}/{b_b128} -> {a_b32}/{a_b64}/{a_b128}"
            )
        if wr_reg:
            trap = " (2-sided buffer trap: loads improved while stores regressed)" if rd_improved else ""
            regressions.append(
                f"[STORE REGRESSION] {nm}: WR max {bm['wr_max_way']}w->{am['wr_max_way']}w, "
                f"hot {bm['wr_hot']}->{am['wr_hot']}, excess {bm['wr_excess']}->{am['wr_excess']}{trap}"
            )
        if rd_reg:
            trap = " (stores improved while loads regressed)" if wr_improved else ""
            regressions.append(
                f"[LOAD REGRESSION] {nm}: RD max {bm['rd_max_way']}w->{am['rd_max_way']}w, "
                f"hot {bm['rd_hot']}->{am['rd_hot']}, excess {bm['rd_excess']}->{am['rd_excess']}{trap}"
            )
        if spill_reg:
            regressions.append(f"[SPILL REGRESSION] {nm}: local spill ops {b_spills}->{a_spills}")
        for e in new_errs:
            regressions.append(f"[NEW ERROR] {nm}: {e}")
        if wf_regressed and not (vec_regressed or rd_reg or wr_reg):
            regressions.append(f"[WAVEFRONT REGRESSION] {nm}: wavefronts {b_wf}->{a_wf}")
        if conf_regressed and not (rd_reg or wr_reg):
            regressions.append(f"[CONFLICT REGRESSION] {nm}: conflicts {b_conf}->{a_conf}")
        if param_reg:
            regressions.append(
                f"[PARAMETRIC REGRESSION] {nm}: parametric always_conflict {b_param_always_conf}->{a_param_always_conf}, "
                f"worst_way {b_param_worst_way}w->{a_param_worst_way}w"
            )

        if vec_regressed:
            status = "VECTORIZATION_REGRESSION"
            any_regression = True
        elif wr_reg:
            status = "STORE_REGRESSION"
            any_regression = True
        elif rd_reg:
            status = "LOAD_REGRESSION"
            any_regression = True
        elif spill_reg:
            status = "SPILL_REGRESSION"
            any_regression = True
        elif new_errs:
            status = "ERROR_REGRESSION"
            any_regression = True
        elif param_reg:
            status = "PARAMETRIC_REGRESSION"
            any_regression = True
        elif wf_regressed:
            status = "WAVEFRONT_REGRESSION"
            any_regression = True
        elif conf_regressed:
            status = "CONFLICT_REGRESSION"
            any_regression = True
        elif a_wf < b_wf or a_conf < b_conf or rd_improved or wr_improved or param_improved:
            status = "IMPROVED"
        else:
            status = "UNCHANGED"

        results.append({
            "kernel": nm,
            "status": status,
            "before_parametric_sites": len(b_psites),
            "after_parametric_sites": len(a_psites),
            "before_conflicts": b_conf,
            "after_conflicts": a_conf,
            "before_wavefronts": b_wf,
            "after_wavefronts": a_wf,
            "wavefront_delta": a_wf - b_wf,
            "before_ops": {"b32": b_b32, "b64": b_b64, "b128": b_b128},
            "after_ops": {"b32": a_b32, "b64": a_b64, "b128": a_b128},
            "before_rd": {"max_way": bm["rd_max_way"], "excess": bm["rd_excess"], "hot": bm["rd_hot"], "conflicts": bm["rd_conflicts"]},
            "after_rd": {"max_way": am["rd_max_way"], "excess": am["rd_excess"], "hot": am["rd_hot"], "conflicts": am["rd_conflicts"]},
            "before_wr": {"max_way": bm["wr_max_way"], "excess": bm["wr_excess"], "hot": bm["wr_hot"], "conflicts": bm["wr_conflicts"]},
            "after_wr": {"max_way": am["wr_max_way"], "excess": am["wr_excess"], "hot": am["wr_hot"], "conflicts": am["wr_conflicts"]},
            "before_spills": b_spills,
            "after_spills": a_spills,
            "new_errors": new_errs,
            "vectorization_regression": vec_regressed,
            "wavefront_regression": wf_regressed,
            "load_regression": rd_reg,
            "store_regression": wr_reg,
            "spill_regression": spill_reg,
            "parametric_regression": param_reg,
        })

    return {
        "passed": not any_regression,
        "dropped_kernels": dropped_kernels,
        "regressions": regressions,
        "kernels": results,
    }


compare_audit_reports = compare_ptx_reports


def _audit_single_for_compare(
    fpath: str, arch: str, lean_cli: str, tmpdir: str, tag: str, *, first_party_only: bool = False
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not os.path.isfile(fpath):
        return None, f"file not found: {fpath}"
    low = fpath.lower()
    if low.endswith(".json"):
        try:
            doc = json.loads(Path(fpath).read_text(encoding="utf-8"))
            if isinstance(doc, dict) and ("kernels" in doc or "shared_allocs" in doc):
                return doc, None
            if isinstance(doc, dict) and isinstance(doc.get("files"), list) and doc["files"]:
                return doc["files"][0], None
            return None, f"unrecognized JSON audit report: {fpath}"
        except Exception as exc:
            return None, f"failed to read JSON {fpath}: {exc}"

    subcmd = "audit-ptx"
    artifact = fpath
    eff_arch = arch
    sass_ops: Optional[Dict[str, Dict[str, int]]] = None
    if low.endswith(".cu"):
        artifact = os.path.join(tmpdir, f"{tag}_{Path(fpath).stem}.ptx")
        ok, eff_arch, err = compile_cu_to_ptx(fpath, artifact, arch=arch)
        if not ok:
            return None, f"CUDA->PTX failed for {fpath}: {err}"
    elif low.endswith(".hip"):
        subcmd = "audit-amdgpu"
        artifact = os.path.join(tmpdir, f"{tag}_{Path(fpath).stem}.s")
        ok, eff_arch, err = compile_hip_to_asm(fpath, artifact, arch=arch)
        if not ok:
            return None, f"HIP->AMDGPU failed for {fpath}: {err}"
    elif low.endswith((".s", ".amdgcn")):
        subcmd = "audit-amdgpu"
    elif low.endswith(".ttgir"):
        subcmd = "audit-ttgir"
    elif low.endswith(NVIDIA_BIN_EXTS) or ".so." in low or low.endswith(AMD_BIN_EXTS):
        jobs, err = _unpack_binary(fpath, tmpdir, 0 if tag == "before" else 1, arch)
        if not low.endswith(AMD_BIN_EXTS):
            sass_ops = _extract_sass_smem_ops(fpath)
        if err or not jobs:
            return None, err or f"no device IR found in binary {fpath}"
        subcmd, artifact, eff_arch = jobs[0]
    elif low.endswith(".ptx"):
        if eff_arch == "auto":
            eff_arch = _detect_ptx_arch(Path(fpath).read_text(errors="replace"))
    else:
        return None, f"unsupported file type for compare: {fpath}"

    rc, j_obj, _, stderr_txt = _run_lean_audit(
        lean_cli, subcmd, artifact,
        arch=None if eff_arch == "auto" else eff_arch,
        suggest_fix=False, hot_only=False, strict=False,
        assumes=[], cert_path=None, want_sarif=False,
        first_party_only=first_party_only,
    )
    if j_obj is None:
        return None, f"tilecert-lean exited {rc}: {stderr_txt}"
    if sass_ops:
        j_obj["sass_smem_ops"] = sass_ops
        for k in j_obj.get("kernels") or []:
            if isinstance(k, dict) and k.get("name") in sass_ops:
                k["sass_smem_ops"] = sass_ops[k["name"]]
    return j_obj, None


def cmd_compare(argv: List[str]) -> int:
    p = argparse.ArgumentParser(
        prog="tilecert compare",
        description="Compare before/after PTX, AMDGPU .s, TTGIR, .cu/.hip, binaries, or audit JSON for load/store bank conflicts, vectorization splits, spills, and safety regressions.",
    )
    p.add_argument("before", help="Baseline .ptx, .s, .ttgir, .cu, .hip, .cubin, .hsaco, or audit JSON")
    p.add_argument("after", help="Patched .ptx, .s, .ttgir, .cu, .hip, .cubin, .hsaco, or audit JSON")
    p.add_argument("--arch", default="auto", help="Target arch (auto, sm_80, sm_90a, sm_100a, sm_120, gfx942, gfx950)")
    p.add_argument("--first-party-only", action="store_true", help="Skip third-party library headers (CUB/Thrust/rocPRIM) during audit")
    p.add_argument("--json", dest="json_out", action="store_true", help="Print comparison report as JSON")
    args = p.parse_args(argv)

    lean_cli = _find_lean_cli()
    if not lean_cli and not (args.before.lower().endswith(".json") and args.after.lower().endswith(".json")):
        print(_lean_cli_missing_msg(), file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="tilecert_cmp_") as tmpdir:
        b_doc, b_err = _audit_single_for_compare(
            args.before, args.arch, lean_cli or "", tmpdir, "before", first_party_only=args.first_party_only
        )
        if b_doc is None:
            print(f"ERROR: {b_err}", file=sys.stderr)
            return 2
        a_doc, a_err = _audit_single_for_compare(
            args.after, args.arch, lean_cli or "", tmpdir, "after", first_party_only=args.first_party_only
        )
        if a_doc is None:
            print(f"ERROR: {a_err}", file=sys.stderr)
            return 2

    report = compare_ptx_reports(b_doc, a_doc)
    if args.json_out:
        print(json.dumps(report, indent=2))
    else:
        for k in report["kernels"]:
            bo = k["before_ops"]
            ao = k["after_ops"]
            rw_sfx = ""
            if "before_rd" in k and "before_wr" in k:
                brd, ard = k["before_rd"], k["after_rd"]
                bwr, awr = k["before_wr"], k["after_wr"]
                rw_sfx = (
                    f" RD {brd['max_way']}w({brd['excess']})->{ard['max_way']}w({ard['excess']})"
                    f" WR {bwr['max_way']}w({bwr['excess']})->{awr['max_way']}w({awr['excess']})"
                )
            spill_sfx = ""
            if k.get("before_spills") or k.get("after_spills"):
                spill_sfx = f" spills {k['before_spills']}->{k['after_spills']}"
            print(
                f"[{k['status']}] {k['kernel']}: "
                f"wavefronts {k['before_wavefronts']}->{k['after_wavefronts']} ({k['wavefront_delta']:+d}) "
                f"conflicts {k['before_conflicts']}->{k['after_conflicts']}{rw_sfx}{spill_sfx} "
                f"ops(b32/b64/b128) {bo['b32']}/{bo['b64']}/{bo['b128']} -> {ao['b32']}/{ao['b64']}/{ao['b128']}"
            )
        for reg in report.get("regressions") or []:
            print(f"  {reg}")
    return 0 if report["passed"] else 1


def _cmd_optimize(argv: List[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: tilecert optimize <target.ptx|.s | flags>")
        print("  tilecert optimize --layout \"<expr>\" [--arch sm90|sm100] [--width <w>] [--out-hpp F] [--out-lean F]")
        print("  tilecert optimize --rows R --cols C --elem-bytes E [--arch sm80|sm90|sm100|cdna3|cdna4|cdna34|gfx942|gfx950] [--width <w>]")
        print("  tilecert optimize --ptx-expr \"<sexpr>\" [--arch sm90|sm100] [--width <w>] [--out-lean F]")
        print("  tilecert optimize --parametric --kind <pad|swizzle|gf2> [--arch sm90|cdna3|cdna4|cdna3And4] [--width b128] [--emit-cert F] [--out-hpp F]")
        print("  tilecert optimize <file.ptx|.s> [--arch sm_90a|gfx950] [--emit-cert Out.lean]")
        return 0
    if "--parametric" in argv:
        return _delegate_lean("optimize-parametric", [a for a in argv if a != "--parametric"])
    if any(_has_flag(argv, f) for f in ("--layout", "--ptx-expr", "--expr", "--rows", "--cols")):
        return _delegate_lean("optimize", _replace_flag(argv, "--ptx-expr", "--expr"))
    return cmd_audit(argv, prog="tilecert optimize")


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    lean_passthrough = {
        "parse",
        "scan",
        "export",
        "check-2d",
        "check-tma",
        "check-ptx-expr",
        "check-sf",
        "check-parametric",
        "optimize-parametric",
        "audit-amdgpu",
        "audit-ttgir",
    }

    if argv and argv[0] in ("-V", "--version"):
        print(f"tilecert {__version__}")
        return 0
    if not argv or argv[0] in ("-h", "--help"):
        print(f"TileCert v{__version__} — Lean 4 GPU Layout, NVPTX, AMDGPU & Triton Verifier")
        print("\nCommands:")
        print("  tilecert audit         <files|dirs...>  One-command audit (.cu, .hip, .ptx, .s, .amdgcn, .ttgir, binaries) + SARIF & fixes")
        print("  tilecert audit-cuda    <file.cu...>     Compile CUDA .cu -> PTX (supports --compile-commands) and audit with tilecert-lean")
        print("  tilecert audit-hip     <file.hip...>    Compile HIP .hip -> AMDGPU asm (supports --compile-commands) and audit with tilecert-lean")
        print("  tilecert audit-binary  <bin...>         Unpack & audit compiled GPU binaries (.cubin, .fatbin, .so, .o, .hsaco, .co) + SASS")
        print("  tilecert audit-triton  [--dir D | --offline --file F --kernel K --sig ... | -- <cmd...>]  Audit Triton .ttgir + lowered .ptx/.amdgcn")
        print("  tilecert check         <target|flags>   Verify layouts, TMA, SF, 2D swizzles, headers, PTX/AMDGPU/binaries")
        print("  tilecert check-parametric  <flags>      Verify parametric swizzle grids (e.g. quack) & symbolic stride preconditions")
        print("  tilecert compare       <before> <after> Compare before/after PTX/AMDGPU/TTGIR/.cu/.hip/binaries/JSON for load/store, spill & vectorization regressions")
        print("  tilecert optimize      <target|flags>   Synthesize & prove bank-conflict-free swizzle/padding rewrites")
        print("  tilecert optimize-parametric <flags>    Synthesize verified ∀-quantified pad/swizzle/gf2 rules (.lean cert + C++20 .hpp)")
        print("  tilecert export        --name N --layout \"...\" [-o out.hpp]  Export verified C++20 CuTe header")
        print("  tilecert wrap-nvcc     [--report-dir DIR] [--strict] [--] <nvcc args...>   Drop-in NVCC build interceptor")
        print("  tilecert wrap-hipcc    [--report-dir DIR] [--strict] [--] <hipcc args...>  Drop-in HIPCC build interceptor")
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd == "audit":
        return cmd_audit(rest)
    if cmd == "audit-cuda":
        if "--arch" not in rest and "-h" not in rest and "--help" not in rest:
            rest = ["--arch", "sm_90a"] + rest
        return cmd_audit(rest, prog="tilecert audit-cuda")
    if cmd == "audit-hip":
        if "--arch" not in rest and "-h" not in rest and "--help" not in rest:
            rest = ["--arch", "gfx950"] + rest
        return cmd_audit(rest, prog="tilecert audit-hip")
    if cmd == "audit-triton":
        return cmd_audit_triton(rest)
    if cmd == "check":
        return _cmd_unified_check(rest)
    if cmd == "compare":
        return cmd_compare(rest)
    if cmd == "optimize":
        return _cmd_optimize(rest)
    if cmd == "wrap-nvcc":
        return _cmd_wrap_compiler(rest, "nvcc")
    if cmd == "wrap-hipcc":
        return _cmd_wrap_compiler(rest, "hipcc")
    if cmd in ("audit-ptx", "audit-binary"):
        return cmd_audit(rest, prog=f"tilecert {cmd}", flat_json_records=True)
    if cmd in lean_passthrough:
        return _delegate_lean(cmd, rest)

    print(f"ERROR: unknown command '{cmd}' (run `tilecert --help`)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
