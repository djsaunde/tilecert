#!/usr/bin/env python3
"""Developer-ergonomics layer for TileCert:
  - One-command `tilecert audit` for `.cu`, `.hip`, `.ptx`, `.s`, `.ttgir`, binaries, and directories
    with automatic `-lineinfo` compilation, DWARF `.loc` SARIF URI normalization, and native
    `tilecert-lean` verification + verified fix suggestions.
  - `tilecert audit-triton` hooking `TRITON_CACHE_DIR` / `TRITON_KERNEL_DUMP` to audit all compiled
    `.ttgir` kernels from any Python/PyTorch/Triton run.
  - `tilecert wrap-hipcc` drop-in ROCm `hipcc` build interceptor (mirroring `wrap-nvcc`).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")

AUDIT_EXTS = (".cu", ".hip", ".ptx", ".s", ".ttgir")


def _find_lean_cli() -> Optional[str]:
    env_cli = os.environ.get("TILECERT_LEAN_CLI")
    if env_cli and os.path.isfile(env_cli):
        return env_cli
    if os.path.isfile(LEAN_CLI):
        return LEAN_CLI
    found = shutil.which("tilecert-lean")
    if found:
        return found
    return None


def _find_clang() -> Optional[str]:
    for cand in ("clang++", "clang++-18", "clang++-19", "clang++-17", "/opt/rocm/llvm/bin/clang++"):
        p = shutil.which(cand) if not os.path.isabs(cand) else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def _normalize_uri(uri: str, base_dir: str, fallback_source: str) -> str:
    if not uri or uri in ("<stdin>", "<unknown>"):
        uri = fallback_source
    # If tilecert compiled to a temporary .ptx/.s artifact, map back to the original source file
    if ("tilecert_audit_" in uri or "tilecert_action_" in uri) and fallback_source:
        uri = fallback_source
    try:
        abs_u = os.path.abspath(uri)
        abs_b = os.path.abspath(base_dir)
        rel = os.path.relpath(abs_u, abs_b)
        if not rel.startswith(".."):
            return rel.replace(os.sep, "/")
    except Exception:
        pass
    return uri.replace(os.sep, "/")


def merge_sarif_docs(docs: List[Tuple[Dict[str, Any], str]], base_dir: str) -> Dict[str, Any]:
    """Merge multiple SARIF 2.1.0 documents and normalize artifact URIs relative to `base_dir`."""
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
                res_copy = json.loads(json.dumps(res))
                for loc in res_copy.get("locations") or []:
                    al = (loc.get("physicalLocation") or {}).get("artifactLocation")
                    if isinstance(al, dict) and "uri" in al:
                        al["uri"] = _normalize_uri(str(al["uri"]), base_dir, fallback_src)
                all_results.append(res_copy)
    return {
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "TileCert",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/djsaunde/tilecert",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": all_results,
            }
        ],
    }


def _clang_cu_arch(arch: str) -> str:
    a = arch.lower().strip()
    if a == "auto":
        return "sm_90"
    # clang++ accepts sm_90 (not always sm_90a on older builds) unless exact
    if a.startswith("sm_"):
        return a
    return "sm_90"


_MINIMAL_CUDA_SHIM = r"""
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
#define threadIdx (__tc_dim3{__tc_tidx(), __tc_tidy(), __tc_tidz()})
#define blockIdx (__tc_dim3{__tc_bidx(), __tc_bidy(), __tc_bidz()})
#define blockDim (__tc_dim3{__tc_bdx(), __tc_bdy(), __tc_bdz()})
"""

_MINIMAL_HIP_SHIM = r"""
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


def compile_cu_to_ptx(
    cu_path: str,
    out_ptx: str,
    arch: str = "sm_90a",
    compiler: str = "auto",
    std: str = "c++20",
    includes: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
) -> Tuple[bool, str, str]:
    """Compile a `.cu` file to `-O2` NVPTX with DWARF `-lineinfo`. Returns `(ok, eff_arch, err)`."""
    inc_flags = [f"-I{d}" for d in (includes or [])]
    def_flags = [f"-D{d}" for d in (defines or [])]
    eff_arch = "sm_90a" if arch == "auto" else arch

    nvcc_bin = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else None)
    clang_bin = _find_clang()

    use_nvcc = (compiler == "nvcc") or (compiler == "auto" and nvcc_bin is not None)
    if use_nvcc:
        if not nvcc_bin:
            return False, eff_arch, "nvcc not found"
        cmd = [nvcc_bin, "-ptx", "-O2", "-lineinfo", f"-std={std}", f"-arch={eff_arch}"] + inc_flags + def_flags + [cu_path, "-o", out_ptx]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0 and os.path.isfile(out_ptx):
            return True, eff_arch, ""
        if compiler == "nvcc" or not clang_bin:
            return False, eff_arch, (res.stderr or res.stdout).strip()

    if not clang_bin:
        return False, eff_arch, "neither nvcc nor clang++ found to compile .cu to PTX"

    clang_arch = _clang_cu_arch(eff_arch)
    shim_path = out_ptx + ".cuda_shim.h"
    Path(shim_path).write_text(_MINIMAL_CUDA_SHIM)
    arch_candidates = [clang_arch] + ([clang_arch[:-1]] if clang_arch.endswith("a") else [])
    last_err = ""
    try:
        for ca in arch_candidates:
            base_cmd = [
                clang_bin, "-x", "cuda", "--cuda-device-only", "-S", "-O2",
                "-gline-tables-only", f"-std={std}", f"--cuda-gpu-arch={ca}",
            ] + inc_flags + def_flags
            for extra in ([], ["-nocudalib", "-nocudainc", "-include", shim_path], ["-nocudalib", "-nocudainc"]):
                cmd = base_cmd + extra + [cu_path, "-o", out_ptx]
                res = subprocess.run(cmd, text=True, capture_output=True)
                if res.returncode == 0 and os.path.isfile(out_ptx):
                    return True, eff_arch, ""
                last_err = (res.stderr or res.stdout).strip()
    finally:
        if os.path.exists(shim_path):
            os.unlink(shim_path)
    return False, eff_arch, last_err


def compile_hip_to_asm(
    hip_path: str,
    out_s: str,
    arch: str = "gfx942",
    compiler: str = "auto",
    std: str = "c++20",
    includes: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
) -> Tuple[bool, str, str]:
    """Compile a `.hip` file to `-O2` AMDGPU assembly with DWARF line info."""
    inc_flags = [f"-I{d}" for d in (includes or [])]
    def_flags = [f"-D{d}" for d in (defines or [])]
    eff_arch = "gfx942" if arch == "auto" else arch
    if eff_arch.lower() in ("cdna3", "mi300", "mi300x"):
        eff_arch = "gfx942"
    elif eff_arch.lower() in ("cdna4", "mi350", "mi350x", "mi355"):
        eff_arch = "gfx950"

    hipcc_bin = shutil.which("hipcc") or ("/opt/rocm/bin/hipcc" if os.path.isfile("/opt/rocm/bin/hipcc") else None)
    clang_bin = _find_clang()

    use_hipcc = (compiler == "hipcc") or (compiler == "auto" and hipcc_bin is not None)
    if use_hipcc:
        if not hipcc_bin:
            return False, eff_arch, "hipcc not found"
        cmd = [
            hipcc_bin, "-x", "hip", "--cuda-device-only", "-S", "-O2",
            "-gline-tables-only", f"-std={std}", f"--offload-arch={eff_arch}",
        ] + inc_flags + def_flags + [hip_path, "-o", out_s]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0 and os.path.isfile(out_s):
            return True, eff_arch, ""
        if compiler == "hipcc" or not clang_bin:
            return False, eff_arch, (res.stderr or res.stdout).strip()

    if not clang_bin:
        return False, eff_arch, "neither hipcc nor clang++ found to compile .hip to AMDGPU assembly"

    shim_path = out_s + ".hip_shim.h"
    Path(shim_path).write_text(_MINIMAL_HIP_SHIM)
    last_err = ""
    try:
        base_cmd = [
            clang_bin, "-x", "hip", "--cuda-device-only", "-S", "-O2",
            "-gline-tables-only", f"-std={std}", f"--offload-arch={eff_arch}",
        ] + inc_flags + def_flags
        for extra in ([], ["-nogpulib", "-nogpuinc", "-include", shim_path], ["-nogpulib", "-nogpuinc"]):
            cmd = base_cmd + extra + [hip_path, "-o", out_s]
            res = subprocess.run(cmd, text=True, capture_output=True)
            if res.returncode == 0 and os.path.isfile(out_s):
                return True, eff_arch, ""
            last_err = (res.stderr or res.stdout).strip()
    finally:
        if os.path.exists(shim_path):
            os.unlink(shim_path)
    return False, eff_arch, last_err


def _expand_targets(raw_targets: List[str]) -> List[str]:
    files: List[str] = []
    seen = set()
    for t in raw_targets:
        matched = glob.glob(t, recursive=True) if any(ch in t for ch in "*?[") else [t]
        for p in matched:
            if os.path.isdir(p):
                for root, _, fnames in os.walk(p):
                    for fn in sorted(fnames):
                        if fn.endswith(AUDIT_EXTS):
                            fp = os.path.join(root, fn)
                            if fp not in seen:
                                seen.add(fp)
                                files.append(fp)
            elif os.path.isfile(p):
                if p not in seen:
                    seen.add(p)
                    files.append(p)
    return files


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
) -> Tuple[int, Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    """Run native `tilecert-lean audit-{ptx,amdgpu,ttgir}` and return `(rc, json_obj, sarif_obj, stderr)`."""
    base_flags: List[str] = [artifact_path]
    if arch and arch != "auto":
        base_flags += ["--arch", arch]
    if suggest_fix:
        base_flags.append("--suggest-fix")
    if hot_only and subcmd in ("audit-ptx", "audit-amdgpu"):
        base_flags.append("--hot-only")
    if strict and subcmd in ("audit-ptx", "audit-amdgpu"):
        base_flags.append("--strict")
    if subcmd in ("audit-ptx", "audit-amdgpu"):
        for a in assumes:
            base_flags += ["--assume", a]
    if cert_path:
        base_flags += ["--emit-cert", cert_path]

    r_json = subprocess.run([lean_cli, subcmd] + base_flags + ["--json"], text=True, capture_output=True)
    json_obj: Optional[Dict[str, Any]] = None
    if r_json.stdout.strip():
        try:
            json_obj = json.loads(r_json.stdout)
        except json.JSONDecodeError:
            json_obj = None

    sarif_obj: Optional[Dict[str, Any]] = None
    if want_sarif:
        # Don't re-emit cert on the second pass
        sarif_flags = [artifact_path]
        if arch and arch != "auto":
            sarif_flags += ["--arch", arch]
        if suggest_fix:
            sarif_flags.append("--suggest-fix")
        if hot_only and subcmd in ("audit-ptx", "audit-amdgpu"):
            sarif_flags.append("--hot-only")
        if strict and subcmd in ("audit-ptx", "audit-amdgpu"):
            sarif_flags.append("--strict")
        if subcmd in ("audit-ptx", "audit-amdgpu"):
            for a in assumes:
                sarif_flags += ["--assume", a]
        r_sarif = subprocess.run([lean_cli, subcmd] + sarif_flags + ["--format", "sarif"], text=True, capture_output=True)
        if r_sarif.stdout.strip():
            try:
                sarif_obj = json.loads(r_sarif.stdout)
            except json.JSONDecodeError:
                sarif_obj = None

    return r_json.returncode, json_obj, sarif_obj, r_json.stderr.strip()


def _print_lean_summary(source: str, subcmd: str, json_obj: Dict[str, Any]) -> Tuple[int, int, int]:
    """Print human-readable summary for a single audited file. Returns `(errors, conflicts, fixes)`."""
    n_err = 0
    n_conf = 0
    fixes = json_obj.get("suggested_fixes") or []
    fix_by_kpc: Dict[Tuple[str, int], str] = {
        (f.get("kernel", ""), int(f.get("pc", -1))): str(f.get("fix", ""))
        for f in fixes
    }

    if subcmd == "audit-ttgir":
        sites = json_obj.get("sites") or []
        errs = json_obj.get("errors") or []
        n_err += len(errs)
        for s in sites:
            bcf = s.get("bank_conflict_free", s.get("bcf", True))
            if not bcf:
                n_conf += 1
        tag = "FAIL" if n_err > 0 else ("WARN" if n_conf > 0 else "PASS")
        print(f"[{tag}] {source} (ttgir): sites={len(sites)} conflicts={n_conf} errors={n_err}")
        for s in sites:
            if not s.get("bank_conflict_free", s.get("bcf", True)):
                fx = s.get("suggested_fix")
                print(f"  CONFLICT {s.get('name', 'site')}: maxWay={s.get('max_way', '?')}" + (f" -> FIX: {fx}" if fx else ""))
        for e in errs:
            print(f"  ERROR: {e}")
        return n_err, n_conf, sum(1 for s in sites if s.get("suggested_fix"))

    kernels = json_obj.get("kernels") or []
    for k in kernels:
        kname = k.get("name", "<kernel>")
        arch = k.get("arch", "")
        k_errs = k.get("errors") or []
        if subcmd == "audit-ptx":
            sites = k.get("smem_site_reports") or []
            kc = int(k.get("smem_sites_bank_conflicts", 0))
            tot_s = int(k.get("smem_sites_sliced", len(sites)))
        else:
            sites = k.get("lds_site_reports") or []
            kc = int(k.get("lds_sites_bank_conflicts", 0))
            tot_s = int(k.get("lds_sites_sliced", len(sites)))
        n_err += len(k_errs)
        n_conf += kc
        tag = "FAIL" if k_errs else ("WARN" if kc > 0 else "PASS")
        print(f"[{tag}] {source} :: {kname} ({arch}) sites={tot_s} conflicts={kc} errors={len(k_errs)}")
        for s in sites:
            if not s.get("bank_conflict_free", True):
                pc = int(s.get("pc", -1))
                op = s.get("opcode", "mem")
                mw = s.get("max_way", "?")
                sf = s.get("source_file")
                sl = s.get("source_line")
                loc = f" ({os.path.basename(sf)}:{sl})" if sf and sl else ""
                fx = fix_by_kpc.get((kname, pc))
                print(f"  CONFLICT pc={pc} {op}{loc} maxWay={mw}" + (f" -> FIX: {fx}" if fx else ""))
        for e in k_errs:
            print(f"  ERROR: {e}")
    return n_err, n_conf, len(fixes)


def cmd_audit(argv: List[str]) -> int:
    """One-command native Lean audit for `.cu`, `.hip`, `.ptx`, `.s`, `.ttgir`, and directories."""
    p = argparse.ArgumentParser(
        prog="tilecert audit",
        description="One-command GPU kernel audit (.cu, .hip, .ptx, .s, .ttgir, or dirs) backed by native tilecert-lean.",
    )
    p.add_argument("targets", nargs="+", help="Files, globs, or directories (.cu, .hip, .ptx, .s, .ttgir)")
    p.add_argument("--arch", default="auto", help="Target arch (auto, sm_80, sm_90a, sm_100a, sm_120, gfx942, gfx950)")
    p.add_argument("--compiler", default="auto", choices=["auto", "nvcc", "clang", "hipcc"], help="Source compiler for .cu/.hip")
    p.add_argument("--std", default="c++20", help="C++ standard for .cu/.hip compilation (default: c++20)")
    p.add_argument("-I", "--include", action="append", default=[], help="Include directory for .cu/.hip")
    p.add_argument("-D", "--define", action="append", default=[], help="Preprocessor define for .cu/.hip")
    p.add_argument("--suggest-fix", dest="suggest_fix", action="store_true", default=True, help="Synthesize verified fixes for conflicts (default: on)")
    p.add_argument("--no-suggest-fix", dest="suggest_fix", action="store_false", help="Disable fix synthesis")
    p.add_argument("--hot-only", action="store_true", help="Only report/fix bank conflicts inside loops")
    p.add_argument("--strict", action="store_true", help="Fail closed on unsliced SMEM/LDS sites or unresolved generic/flat ops")
    p.add_argument("--assume", action="append", default=[], help="Dynamic precondition (`name=val` or `name%%mod=0`, repeatable)")
    p.add_argument("--emit-cert", default=None, help="Output .lean file (single target) or directory (multiple targets)")
    p.add_argument("--json", default=None, help="Write unified JSON report to file")
    p.add_argument("--sarif", default=None, help="Write merged SARIF 2.1.0 report (repo-relative URIs) to file")
    p.add_argument("--fail-on-conflict", action="store_true", help="Exit non-zero on bank conflicts as well as hard errors")
    args = p.parse_args(argv)

    lean_cli = _find_lean_cli()
    if not lean_cli:
        print("ERROR: `tilecert-lean` binary not found. Run `LEAN_NUM_THREADS=2 lake build` first.", file=sys.stderr)
        return 2

    files = _expand_targets(args.targets)
    if not files:
        print(f"ERROR: no auditable targets matched: {args.targets}", file=sys.stderr)
        return 2

    base_dir = os.getcwd()
    all_json: List[Dict[str, Any]] = []
    sarif_docs: List[Tuple[Dict[str, Any], str]] = []
    total_err = 0
    total_conf = 0
    total_fixes = 0
    compile_errors = 0

    with tempfile.TemporaryDirectory(prefix="tilecert_audit_") as tmpdir:
        for idx, fpath in enumerate(files):
            ext = os.path.splitext(fpath)[1].lower()
            artifact_path = fpath
            subcmd = "audit-ptx"
            eff_arch = args.arch

            if ext == ".cu":
                out_ptx = os.path.join(tmpdir, f"{idx}_{Path(fpath).stem}.ptx")
                ok, eff_arch, err = compile_cu_to_ptx(
                    fpath, out_ptx, arch=args.arch, compiler=args.compiler,
                    std=args.std, includes=args.include, defines=args.define,
                )
                if not ok:
                    print(f"[FAIL] {fpath}: CUDA->PTX compilation failed:\n{err}", file=sys.stderr)
                    compile_errors += 1
                    continue
                artifact_path = out_ptx
                subcmd = "audit-ptx"
            elif ext == ".hip":
                out_s = os.path.join(tmpdir, f"{idx}_{Path(fpath).stem}.s")
                ok, eff_arch, err = compile_hip_to_asm(
                    fpath, out_s, arch=args.arch, compiler=args.compiler,
                    std=args.std, includes=args.include, defines=args.define,
                )
                if not ok:
                    print(f"[FAIL] {fpath}: HIP->AMDGPU compilation failed:\n{err}", file=sys.stderr)
                    compile_errors += 1
                    continue
                artifact_path = out_s
                subcmd = "audit-amdgpu"
            elif ext == ".ptx":
                subcmd = "audit-ptx"
            elif ext == ".s":
                subcmd = "audit-amdgpu"
            elif ext == ".ttgir":
                subcmd = "audit-ttgir"
            else:
                continue

            cert_out: Optional[str] = None
            if args.emit_cert:
                if len(files) == 1 and args.emit_cert.endswith(".lean"):
                    cert_out = args.emit_cert
                else:
                    os.makedirs(args.emit_cert, exist_ok=True)
                    safe_stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(fpath).stem)
                    cert_out = os.path.join(args.emit_cert, f"{safe_stem}_cert.lean")

            rc, j_obj, s_obj, stderr_txt = _run_lean_audit(
                lean_cli, subcmd, artifact_path,
                arch=None if eff_arch == "auto" else eff_arch,
                suggest_fix=args.suggest_fix, hot_only=args.hot_only,
                strict=args.strict, assumes=args.assume,
                cert_path=cert_out, want_sarif=bool(args.sarif),
            )
            if j_obj is None:
                print(f"[FAIL] {fpath}: tilecert-lean exited {rc}: {stderr_txt}", file=sys.stderr)
                compile_errors += 1
                continue
            j_obj["source_file"] = fpath
            all_json.append(j_obj)
            if s_obj is not None:
                sarif_docs.append((s_obj, fpath))
            e_cnt, c_cnt, f_cnt = _print_lean_summary(fpath, subcmd, j_obj)
            total_err += e_cnt
            total_conf += c_cnt
            total_fixes += f_cnt
            if cert_out and os.path.isfile(cert_out):
                print(f"  EMITTED_CERT={cert_out}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"files": all_json}, indent=2))
    if args.sarif:
        merged = merge_sarif_docs(sarif_docs, base_dir)
        Path(args.sarif).parent.mkdir(parents=True, exist_ok=True)
        Path(args.sarif).write_text(json.dumps(merged, indent=2))

    print(
        f"SUMMARY: files={len(files)} compile_errors={compile_errors} "
        f"errors={total_err} conflicts={total_conf} verified_fixes={total_fixes}"
    )
    if compile_errors > 0 or total_err > 0:
        return 1
    if args.fail_on_conflict and total_conf > 0:
        return 1
    return 0


def cmd_audit_triton(argv: List[str]) -> int:
    """Capture `.ttgir` files from a Triton/PyTorch run (or existing directory) and audit them via `tilecert-lean audit-ttgir`."""
    cmd_args: List[str] = []
    if "--" in argv:
        sep = argv.index("--")
        opt_argv, cmd_args = argv[:sep], argv[sep + 1 :]
    else:
        opt_argv = argv

    p = argparse.ArgumentParser(
        prog="tilecert audit-triton",
        description="Capture Triton .ttgir IR from a command (or existing dump dir) and audit via native tilecert-lean.",
    )
    p.add_argument("--dir", default=None, help="Existing directory containing .ttgir files (skips running a command)")
    p.add_argument("--arch", default="auto", help="Target arch for audit-ttgir (default: auto)")
    p.add_argument("--suggest-fix", dest="suggest_fix", action="store_true", default=True)
    p.add_argument("--no-suggest-fix", dest="suggest_fix", action="store_false")
    p.add_argument("--emit-cert", default=None, help="Directory to write per-kernel .lean certificates")
    p.add_argument("--json", default=None, help="Write unified JSON report to file")
    p.add_argument("--sarif", default=None, help="Write merged SARIF 2.1.0 report to file")
    p.add_argument("--fail-on-conflict", action="store_true", help="Exit non-zero on bank conflicts")
    args = p.parse_args(opt_argv)

    if not args.dir and not cmd_args:
        print("ERROR: provide either `--dir <ttgir_dir>` or `-- <command...>` (e.g., `tilecert audit-triton -- python train.py`)", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="tilecert_triton_") as tmpdir:
        scan_dir = args.dir
        if not scan_dir:
            cache_dir = os.path.join(tmpdir, "cache")
            dump_dir = os.path.join(tmpdir, "dump")
            os.makedirs(cache_dir, exist_ok=True)
            os.makedirs(dump_dir, exist_ok=True)
            env = os.environ.copy()
            env["TRITON_CACHE_DIR"] = cache_dir
            env["TRITON_ALWAYS_COMPILE"] = "1"
            env["TRITON_KERNEL_DUMP"] = "1"
            env["TRITON_DUMP_DIR"] = dump_dir
            print(f"[TileCert audit-triton] running: {' '.join(cmd_args)}", file=sys.stderr)
            res = subprocess.run(cmd_args, env=env)
            if res.returncode != 0:
                print(f"[TileCert audit-triton] command exited with code {res.returncode}", file=sys.stderr)
                return res.returncode
            scan_dir = tmpdir

        ttgirs: List[str] = []
        for root, _, fnames in os.walk(scan_dir):
            for fn in sorted(fnames):
                if fn.endswith(".ttgir"):
                    ttgirs.append(os.path.join(root, fn))
        if not ttgirs:
            print(f"[TileCert audit-triton] WARNING: no .ttgir files found under {scan_dir}", file=sys.stderr)
            return 0

        fwd = list(ttgirs)
        if args.arch != "auto":
            fwd += ["--arch", args.arch]
        if not args.suggest_fix:
            fwd.append("--no-suggest-fix")
        if args.emit_cert:
            fwd += ["--emit-cert", args.emit_cert]
        if args.json:
            fwd += ["--json", args.json]
        if args.sarif:
            fwd += ["--sarif", args.sarif]
        if args.fail_on_conflict:
            fwd.append("--fail-on-conflict")
        return cmd_audit(fwd)


def cmd_wrap_hipcc(argv: List[str]) -> int:
    """Drop-in `hipcc` build interceptor: runs real `hipcc`, compiles a sidecar `-S --cuda-device-only`
    assembly file for `.hip`/`.cu` inputs, and audits it via native `tilecert-lean audit-amdgpu`."""
    real_hipcc = os.environ.get("TILECERT_REAL_HIPCC")
    report_dir = os.environ.get("TILECERT_REPORT_DIR", ".tilecert_reports")
    strict = os.environ.get("TILECERT_STRICT", "0") == "1"

    hipcc_args: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            hipcc_args.extend(argv[i + 1 :])
            break
        if a == "--real-hipcc" and i + 1 < len(argv):
            real_hipcc = argv[i + 1]; i += 2; continue
        if a == "--report-dir" and i + 1 < len(argv):
            report_dir = argv[i + 1]; i += 2; continue
        if a == "--strict":
            strict = True; i += 1; continue
        hipcc_args.append(a); i += 1

    hipcc_bin = real_hipcc or shutil.which("hipcc") or ("/opt/rocm/bin/hipcc" if os.path.isfile("/opt/rocm/bin/hipcc") else None)
    if not hipcc_bin:
        print("ERROR: TileCert wrap-hipcc could not locate real `hipcc` (set TILECERT_REAL_HIPCC)", file=sys.stderr)
        return 2

    rc = subprocess.run([hipcc_bin] + hipcc_args).returncode
    if rc != 0:
        return rc
    if any(f in hipcc_args for f in ("--version", "-V", "--help", "-h", "-E", "-M", "-MM")):
        return 0

    hip_inputs = [a for a in hipcc_args if a.endswith((".hip", ".cu", ".cpp"))]
    if not hip_inputs:
        return 0

    lean_cli = _find_lean_cli()
    if not lean_cli:
        return 0

    # Detect offload-arch from hipcc args
    arch = "gfx942"
    for a in hipcc_args:
        if a.startswith("--offload-arch="):
            arch = a.split("=", 1)[1].split(":")[0]
            break

    # Build sidecar assembly compilation command
    sidecar: List[str] = []
    skip_next = False
    for a in hipcc_args:
        if skip_next:
            skip_next = False
            continue
        if a in ("-o", "--output-file", "-MF", "-MT", "-MQ"):
            skip_next = True
            continue
        if a in ("-c", "-S", "--genco", "-fgpu-rdc"):
            continue
        if a.startswith("-o"):
            continue
        sidecar.append(a)

    with tempfile.NamedTemporaryFile(suffix=".s", delete=False) as tf:
        tmp_s = tf.name
    try:
        sres = subprocess.run(
            [hipcc_bin, "--cuda-device-only", "-S", "-gline-tables-only"] + sidecar + ["-o", tmp_s],
            text=True, capture_output=True,
        )
        if sres.returncode != 0 or not os.path.isfile(tmp_s):
            return 0
        src_label = hip_inputs[0]
        lrc, j_obj, _, _ = _run_lean_audit(
            lean_cli, "audit-amdgpu", tmp_s, arch=arch,
            suggest_fix=True, hot_only=False, strict=strict,
            assumes=[], cert_path=None, want_sarif=False,
        )
        if j_obj is None:
            return 0
        os.makedirs(report_dir, exist_ok=True)
        digest = hashlib.sha1((src_label + ":" + " ".join(hipcc_args)).encode()).hexdigest()[:10]
        safe_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(src_label))
        rep_path = os.path.join(report_dir, f"{safe_base}.{digest}.json")
        Path(rep_path).write_text(json.dumps(j_obj, indent=2))
        n_err, n_conf, n_fix = _print_lean_summary(src_label, "audit-amdgpu", j_obj)
        print(f"[TileCert wrap-hipcc] {src_label}: errors={n_err} conflicts={n_conf} fixes={n_fix} -> {rep_path}", file=sys.stderr)
        if strict and (lrc != 0 or n_err > 0):
            return 1
        return 0
    finally:
        if os.path.exists(tmp_s):
            os.unlink(tmp_s)
