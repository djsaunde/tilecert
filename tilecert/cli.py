#!/usr/bin/env python3
"""
Unified `tilecert` CLI wrapping:
  - Native Lean 4 layout verifier & optimizer (`tilecert-lean`)
  - NVPTX CTA & memory-hierarchy verifier (`tilecert.ptx`)
  - AMDGPU CDNA3/CDNA4 ISA, LLVM-IR & code-object verifier (`tilecert.amdgpu`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")


def _delegate_lean(subcmd: str, rest: list[str]) -> int:
    if not os.path.exists(LEAN_CLI):
        print(
            f"ERROR: Lean CLI not built at {LEAN_CLI}. Run `LEAN_NUM_THREADS=2 lake build` first.",
            file=sys.stderr,
        )
        return 2
    return subprocess.run([LEAN_CLI, subcmd] + rest).returncode


def _detect_ptx_arch(ptx_text: str, default: str = "sm_100a") -> str:
    m = re.search(r"^\s*\.target\s+(sm_[0-9a-zA-Z_]+)", ptx_text, flags=re.M)
    return m.group(1) if m else default


def _split_cuobjdump_ptx(dump_text: str) -> List[Tuple[str, str]]:
    """
    Split `cuobjdump --dump-ptx` output into `(arch, ptx_module_text)` pairs.
    Each embedded fatbin PTX section starts with `.version X.Y`.
    """
    sections: List[Tuple[str, str]] = []
    cur_lines: List[str] = []
    in_ptx = False
    for ln in dump_text.splitlines():
        if re.match(r"^\s*\.version\s+\d+\.\d+", ln):
            if in_ptx and cur_lines:
                txt = "\n".join(cur_lines)
                sections.append((_detect_ptx_arch(txt), txt))
            cur_lines = [ln]
            in_ptx = True
        elif in_ptx:
            if ln.startswith("Fatbin ") or ln.startswith("====="):
                txt = "\n".join(cur_lines)
                sections.append((_detect_ptx_arch(txt), txt))
                cur_lines = []
                in_ptx = False
            else:
                cur_lines.append(ln)
    if in_ptx and cur_lines:
        txt = "\n".join(cur_lines)
        sections.append((_detect_ptx_arch(txt), txt))
    return sections


def _find_cuobjdump() -> Optional[str]:
    env_bin = os.environ.get("TILECERT_CUOBJDUMP")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    found = shutil.which("cuobjdump")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/cuobjdump",
        os.path.join(REPO_ROOT, ".venv/lib/python3.13/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
        os.path.join(REPO_ROOT, ".venv/lib/python3.12/site-packages/nvidia/cuda_cuobjdump/bin/cuobjdump"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _audit_to_dict(a: Any, source: str, arch: str) -> Dict[str, Any]:
    return {
        "source": source,
        "arch": arch,
        "name": a.name,
        "ok": a.ok,
        "ptx_lines": a.ptx_lines,
        "static_smem_bytes": a.static_smem_bytes,
        "local_spill_ops": a.local_spill_ops,
        "ldmatrix_ops": a.ldmatrix_ops,
        "stmatrix_ops": a.stmatrix_ops,
        "wgmma_ops": a.wgmma_ops,
        "tcgen05_mma_ops": a.tcgen05_mma_ops,
        "tma_ops": a.tma_ops,
        "tmem_alloc_cols": a.tmem_alloc_cols,
        "tmem_stores": len(a.tmem_report.stores),
        "tmem_store_packing": a.tmem_report.store_packing,
        "tmem_loads": len(a.tmem_report.loads),
        "tmem_load_packing": a.tmem_report.load_packing,
        "tmem_max_end_col": a.tmem_report.max_single_instr_end_col,
        "smem_sites_total": a.smem_sites_total,
        "smem_sites_sliced": a.smem_sites_sliced,
        "smem_sites_verified_bcf": a.smem_sites_verified_bcf,
        "smem_sites_bank_conflicts": a.smem_sites_bank_conflicts,
        "smem_site_reports": [
            {
                "pc": sr.pc,
                "opcode": sr.opcode,
                "access_bytes": sr.access_bytes,
                "sexpr": sr.sexpr,
                "iv_strides": sr.iv_strides,
                "max_way": sr.max_way,
                "bank_conflict_free": sr.bank_conflict_free,
                "lean_verified": sr.lean_verified,
                "witness": sr.witness,
            }
            for sr in a.smem_site_reports
        ],
        "errors": list(a.errors),
        "warnings": list(a.warnings),
    }


def _site_location_for_msg(rec: Dict[str, Any], msg: str) -> Tuple[str, Optional[int], Optional[str]]:
    """Match an error/warning string to a site's DWARF source_file/source_line & impact_tier if present."""
    src = rec.get("source", "")
    sites = rec.get("smem_site_reports") or rec.get("lds_site_reports") or rec.get("sites") or []
    for s in sites:
        op = s.get("opcode", "")
        if op and op in msg:
            sf = s.get("source_file") or src
            sl = s.get("source_line")
            tier = s.get("impact_tier")
            return sf, sl if isinstance(sl, int) and sl > 0 else None, tier
    return src, None, None


def _to_sarif(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build a SARIF 2.1.0 report for GitHub Code Scanning / CI integration."""
    results: List[Dict[str, Any]] = []
    for rec in records:
        kname = rec["name"]
        for err in rec.get("errors", []):
            sf, sl, tier = _site_location_for_msg(rec, err)
            phys: Dict[str, Any] = {"artifactLocation": {"uri": sf}}
            if sl is not None:
                phys["region"] = {"startLine": sl}
            entry: Dict[str, Any] = {
                "ruleId": "tilecert/memory-layout-error",
                "level": "error",
                "message": {"text": f"[{kname}] {err}"},
                "locations": [{"physicalLocation": phys}],
            }
            if tier:
                entry["properties"] = {"impactTier": tier}
            results.append(entry)
        for warn in rec.get("warnings", []):
            sf, sl, tier = _site_location_for_msg(rec, warn)
            phys = {"artifactLocation": {"uri": sf}}
            if sl is not None:
                phys["region"] = {"startLine": sl}
            entry = {
                "ruleId": "tilecert/memory-layout-warning",
                "level": "warning",
                "message": {"text": f"[{kname}] {warn}"},
                "locations": [{"physicalLocation": phys}],
            }
            if tier:
                entry["properties"] = {"impactTier": tier}
            results.append(entry)
        # Emit per-site PTX bank conflicts as SARIF warnings (when not already in errors)
        if rec.get("backend") != "amdgpu":
            err_blob = "\n".join(rec.get("errors", []))
            for s in rec.get("smem_site_reports", []):
                mw = s.get("max_way", 1)
                if isinstance(mw, int) and mw > 1:
                    op = s.get("opcode", "smem")
                    if op in err_blob and "bank conflict" in err_blob:
                        continue
                    sf = s.get("source_file") or rec.get("source", "")
                    sl = s.get("source_line")
                    tier = s.get("impact_tier")
                    phys = {"artifactLocation": {"uri": sf}}
                    if isinstance(sl, int) and sl > 0:
                        phys["region"] = {"startLine": sl}
                    entry = {
                        "ruleId": "tilecert/memory-layout-warning",
                        "level": "warning",
                        "message": {"text": f"[{kname}] {mw}-way bank conflict at {op}"},
                        "locations": [{"physicalLocation": phys}],
                    }
                    if tier:
                        entry["properties"] = {"impactTier": tier}
                    results.append(entry)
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
                        "rules": [
                            {
                                "id": "tilecert/memory-layout-error",
                                "shortDescription": {"text": "TileCert GPU memory-layout / TMEM / TMA violation"},
                            },
                            {
                                "id": "tilecert/memory-layout-warning",
                                "shortDescription": {"text": "TileCert GPU memory-layout warning (spills / alignment / packing)"},
                            },
                        ],
                    }
                },
                "results": results,
            }
        ],
    }


def _print_audit_record(rec: Dict[str, Any], stream=sys.stdout) -> None:
    st = "PASS" if rec["ok"] else "FAIL"
    short = rec["name"][:46]
    if rec.get("backend") == "amdgpu":
        print(
            f"  [{st}] {short:46s} arch={rec['arch']:8s} lds={rec['static_lds_bytes']:6d}B "
            f"scratch={rec['private_scratch_bytes']:4d}B ds_r={rec['ds_read_ops']:3d} ds_w={rec['ds_write_ops']:3d} "
            f"ds_tr={rec['ds_transpose_ops']:2d} mfma={rec['mfma_ops']:3d} buf_lds={rec['buffer_lds_ops']:2d} "
            f"sites={rec['lds_sites_sliced']}/{rec['lds_sites_total']} "
            f"(bcf={rec['lds_sites_verified_bcf']},conf={rec['lds_sites_bank_conflicts']})",
            file=stream,
        )
    else:
        print(
            f"  [{st}] {short:46s} arch={rec['arch']:8s} smem={rec['static_smem_bytes']:6d}B "
            f"spills={rec['local_spill_ops']:3d} ldm={rec['ldmatrix_ops']:2d} stm={rec['stmatrix_ops']:2d} "
            f"wgmma={rec['wgmma_ops']:3d} tc05={rec['tcgen05_mma_ops']:2d} tma={rec['tma_ops']:2d} "
            f"tmem={str(rec['tmem_alloc_cols']):4s} sites={rec['smem_sites_sliced']}/{rec['smem_sites_total']} "
            f"(bcf={rec['smem_sites_verified_bcf']},conf={rec['smem_sites_bank_conflicts']})",
            file=stream,
        )
    for e in rec["errors"]:
        print(f"      ERROR: {e}", file=stream)
    for w in rec["warnings"]:
        print(f"      WARN : {w}", file=stream)


def _audit_ptx_text(
    ptx_text: str,
    source: str,
    arch: Optional[str] = None,
    verify_smem_sites: bool = True,
    use_lean: bool = False,
) -> List[Dict[str, Any]]:
    eff_arch = arch or _detect_ptx_arch(ptx_text)
    # Zero-Python TCB default: invoke native compiled `tilecert-lean audit-ptx` directly
    if os.path.isfile(LEAN_CLI):
        cmd = [LEAN_CLI, "audit-ptx", "-", "--arch", eff_arch, "--json"]
        if not verify_smem_sites:
            cmd.extend(["--max-sites", "0"])
        res = subprocess.run(cmd, input=ptx_text, text=True, capture_output=True)
        if res.returncode in (0, 1) and res.stdout.strip().startswith("{"):
            data = json.loads(res.stdout)
            out: List[Dict[str, Any]] = []
            for k in data.get("kernels", []):
                k["source"] = source
                k["backend"] = "ptx"
                k["verifier"] = "tilecert-lean"
                out.append(k)
            return out

    from tilecert.ptx import audit_ptx_module

    audits = audit_ptx_module(
        ptx_text,
        arch=eff_arch,
        verify_smem_sites=verify_smem_sites,
        use_lean=use_lean,
        lean_cli_path=LEAN_CLI,
    )
    return [_audit_to_dict(a, source=source, arch=eff_arch) for a in audits]


def _audit_amd_text(
    asm_text: str,
    source: str,
    arch: Optional[str] = None,
    use_lean: bool = False,
) -> List[Dict[str, Any]]:
    # Zero-Python TCB default: invoke native compiled `tilecert-lean audit-amdgpu` directly
    if os.path.isfile(LEAN_CLI) and not source.endswith(".ll"):
        cmd = [LEAN_CLI, "audit-amdgpu", "-", "--json"]
        if arch:
            cmd.extend(["--arch", arch])
        res = subprocess.run(cmd, input=asm_text, text=True, capture_output=True)
        if res.returncode in (0, 1) and res.stdout.strip().startswith("{"):
            data = json.loads(res.stdout)
            out: List[Dict[str, Any]] = []
            for k in data.get("kernels", []):
                k["source"] = source
                k["backend"] = "amdgpu"
                k["verifier"] = "tilecert-lean"
                out.append(k)
            return out

    from tilecert.amdgpu import amd_audit_to_dict, audit_amdgpu_module

    audits = audit_amdgpu_module(
        asm_text,
        arch=arch,
        use_lean=use_lean,
        lean_oracle_path=LEAN_ORACLE,
    )
    return [amd_audit_to_dict(a, source=source) for a in audits]


def _collect_artifact_files(paths: List[str]) -> List[str]:
    exts = (".ptx", ".cubin", ".fatbin", ".o", ".so", ".a", ".s", ".amdgpu.s", ".ll", ".hsaco", ".co")
    out: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    if fn.endswith(exts) or ".so." in fn:
                        out.append(os.path.join(root, fn))
        else:
            out.append(p)
    return out


def _is_amd_arch(arch: Optional[str]) -> bool:
    if not arch:
        return False
    a = arch.lower()
    return any(tok in a for tok in ("gfx9", "cdna3", "cdna4", "mi300", "mi350"))


def _audit_artifact_file(
    path: str,
    arch: Optional[str],
    verify_smem_sites: bool,
    use_lean: bool,
    cuobjdump: Optional[str],
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    if path.endswith(".ptx"):
        with open(path, "r", errors="replace") as f:
            txt = f.read()
        return _audit_ptx_text(txt, source=path, arch=arch, verify_smem_sites=verify_smem_sites, use_lean=use_lean), None

    if path.endswith((".s", ".amdgpu.s", ".ll")):
        with open(path, "r", errors="replace") as f:
            txt = f.read()
        return _audit_amd_text(txt, source=path, arch=arch, use_lean=use_lean), None

    if path.endswith((".hsaco", ".co")) or _is_amd_arch(arch):
        from tilecert.amdgpu import disassemble_hsaco

        disasm, err = disassemble_hsaco(path)
        if err:
            return [], err
        return _audit_amd_text(disasm, source=path, arch=arch, use_lean=use_lean), None

    if not cuobjdump:
        return [], f"cuobjdump not found (required to extract PTX from binary artifact {path})"
    res = subprocess.run([cuobjdump, "--dump-ptx", path], text=True, capture_output=True)
    if res.returncode != 0:
        return [], f"cuobjdump failed on {path}: {res.stderr.strip()}"
    sections = _split_cuobjdump_ptx(res.stdout)
    records: List[Dict[str, Any]] = []
    for sec_arch, ptx_txt in sections:
        records.extend(
            _audit_ptx_text(
                ptx_txt,
                source=path,
                arch=arch or sec_arch,
                verify_smem_sites=verify_smem_sites,
                use_lean=use_lean,
            )
        )
    return records, None


def _cmd_audit_ptx_or_binary(argv: list[str], prog: str) -> int:
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument("paths", nargs="+", help="PTX file(s), CUDA binaries (.cubin/.o/.so/.a), or directories")
    p.add_argument("--arch", default=None, help="Override target SM arch (auto-detected from .target by default)")
    p.add_argument("--lean", action="store_true", help="Cross-verify sliced SMEM address expressions with native tilecert-lean")
    p.add_argument("--no-smem-sites", action="store_true", help="Skip per-site symbolic SMEM slicing")
    p.add_argument("--json", dest="json_out", default=None, help="Write JSON audit report to path")
    p.add_argument("--sarif", dest="sarif_out", default=None, help="Write SARIF 2.1.0 report to path")
    p.add_argument("--baseline", dest="baseline_path", default=None, help="Diff against baseline JSON and fail only on new findings")
    p.add_argument("--strict", action="store_true", help="Exit 1 on warnings as well as errors")
    p.add_argument("--quiet", action="store_true", help="Suppress per-kernel stdout lines")
    args = p.parse_args(argv)

    cuobjdump = _find_cuobjdump()
    files = _collect_artifact_files(args.paths)
    all_records: List[Dict[str, Any]] = []
    had_tool_error = False

    for fp in files:
        if not os.path.exists(fp):
            print(f"ERROR: path not found: {fp}", file=sys.stderr)
            had_tool_error = True
            continue
        recs, err = _audit_artifact_file(
            fp,
            arch=args.arch,
            verify_smem_sites=(not args.no_smem_sites),
            use_lean=args.lean,
            cuobjdump=cuobjdump,
        )
        if err:
            print(f"ERROR: {err}", file=sys.stderr)
            had_tool_error = True
            continue
        if not args.quiet:
            print(f"[TileCert] {fp}: {len(recs)} kernel(s)")
            for r in recs:
                _print_audit_record(r)
        all_records.extend(recs)

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(all_records, f, indent=2)

    if args.baseline_path:
        from tilecert.baseline import diff_against_baseline, findings_to_sarif, load_baseline

        base_rep = load_baseline(args.baseline_path)
        diff = diff_against_baseline(all_records, base_rep)
        if args.sarif_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.sarif_out)), exist_ok=True)
            with open(args.sarif_out, "w") as f:
                json.dump(findings_to_sarif(diff["new_findings"]), f, indent=2)
        if not args.quiet:
            print(
                f"BASELINE_DIFF: new={len(diff['new_findings'])} "
                f"resolved={len(diff['resolved_findings'])} unchanged={diff['unchanged_count']}"
            )
        if had_tool_error:
            return 2
        return 0 if diff["passed"] else 1

    if args.sarif_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.sarif_out)), exist_ok=True)
        with open(args.sarif_out, "w") as f:
            json.dump(_to_sarif(all_records), f, indent=2)

    n_err = sum(1 for r in all_records if not r["ok"])
    n_warn = sum(1 for r in all_records if r["warnings"])
    if not args.quiet:
        print(f"SUMMARY: kernels={len(all_records)} passed={len(all_records) - n_err} failed={n_err} with_warnings={n_warn}")
    if had_tool_error:
        return 2
    if n_err > 0 or (args.strict and n_warn > 0):
        return 1
    return 0


def _find_real_nvcc(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit
    env_nvcc = os.environ.get("TILECERT_REAL_NVCC")
    if env_nvcc and os.path.isfile(env_nvcc):
        return env_nvcc
    self_paths = {
        os.path.realpath(os.path.join(SCRIPTS_DIR, "tilecert-nvcc")),
        os.path.realpath(sys.argv[0]),
    }
    for d in os.environ.get("PATH", "").split(os.pathsep):
        cand = os.path.join(d, "nvcc")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            if os.path.realpath(cand) not in self_paths:
                return cand
    if os.path.isfile("/usr/local/cuda/bin/nvcc"):
        return "/usr/local/cuda/bin/nvcc"
    return None


def _build_ptx_sidecar_args(nvcc_args: List[str], out_ptx: str) -> Optional[List[str]]:
    """
    Transform a normal `nvcc` compile invocation into a `-ptx -o <out_ptx>` sidecar command.
    Returns `None` if the invocation is not a CUDA compile (e.g., `--version`, link-only).
    """
    skip_flags = {"-c", "--compile", "-cubin", "--cubin", "-fatbin", "--fatbin", "-shared", "--shared", "-E", "-M", "-MM", "-MD", "-MMD"}
    has_cu = any(a.endswith((".cu", ".cuh")) for a in nvcc_args)
    if not has_cu:
        return None
    out: List[str] = []
    i = 0
    while i < len(nvcc_args):
        a = nvcc_args[i]
        if a in skip_flags:
            i += 1
            continue
        if a in ("-o", "--output-file"):
            i += 2
            continue
        if a.startswith("-o") and len(a) > 2:
            i += 1
            continue
        if a in ("-MF", "-MT", "-MQ"):
            i += 2
            continue
        out.append(a)
        i += 1
    out.extend(["-ptx", "-o", out_ptx])
    return out


def _cmd_wrap_nvcc(argv: list[str]) -> int:
    """
    Drop-in `nvcc` compiler interceptor (`CMAKE_CUDA_COMPILER` / `NVCC` wrapper):
      1. Executes the real `nvcc` verbatim (never breaks or alters normal builds).
      2. Extracts PTX from the compiled output (directly if `-ptx`, via `cuobjdump --dump-ptx`
         on `.o/.cubin/.so`, or via a sidecar `-ptx` pass if no PTX was embedded).
      3. Runs TileCert's automated PTX audit + symbolic SMEM slicing and writes a JSON report
         to `TILECERT_REPORT_DIR` (default `.tilecert_reports/`).
    """
    real_nvcc: Optional[str] = None
    report_dir = os.environ.get("TILECERT_REPORT_DIR", ".tilecert_reports")
    use_lean = os.environ.get("TILECERT_LEAN", "0") == "1"
    strict = os.environ.get("TILECERT_STRICT", "0") == "1"
    verify_sites = os.environ.get("TILECERT_NO_SMEM_SITES", "0") != "1"

    nvcc_args: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            nvcc_args.extend(argv[i + 1 :])
            break
        if a == "--real-nvcc" and i + 1 < len(argv):
            real_nvcc = argv[i + 1]
            i += 2
            continue
        if a == "--report-dir" and i + 1 < len(argv):
            report_dir = argv[i + 1]
            i += 2
            continue
        if a == "--lean":
            use_lean = True
            i += 1
            continue
        if a == "--strict":
            strict = True
            i += 1
            continue
        if a == "--no-smem-sites":
            verify_sites = False
            i += 1
            continue
        nvcc_args.append(a)
        i += 1

    nvcc_bin = _find_real_nvcc(real_nvcc)
    if not nvcc_bin:
        print("ERROR: TileCert wrap-nvcc could not locate real `nvcc` (set TILECERT_REAL_NVCC or --real-nvcc)", file=sys.stderr)
        return 2

    # 1. Always run the real nvcc command transparently first
    rc = subprocess.run([nvcc_bin] + nvcc_args).returncode
    if rc != 0:
        return rc

    # Skip info-only invocations (`--version`, `-V`, `--help`)
    if any(f in nvcc_args for f in ("--version", "-V", "--help", "-h", "-E", "-M", "-MM")):
        return 0

    # Determine output file path (`-o <path>` or `-o<path>`)
    out_path: Optional[str] = None
    for idx, a in enumerate(nvcc_args):
        if a in ("-o", "--output-file") and idx + 1 < len(nvcc_args):
            out_path = nvcc_args[idx + 1]
        elif a.startswith("-o") and len(a) > 2:
            out_path = a[2:]

    is_ptx_mode = ("-ptx" in nvcc_args) or ("--ptx" in nvcc_args)
    cu_inputs = [a for a in nvcc_args if a.endswith((".cu", ".cuh"))]
    source_label = cu_inputs[0] if cu_inputs else (out_path or "nvcc_unit")

    records: List[Dict[str, Any]] = []
    # Strategy A: output is already a `.ptx` file
    if is_ptx_mode and out_path and os.path.isfile(out_path):
        with open(out_path, "r", errors="replace") as f:
            records = _audit_ptx_text(f.read(), source=source_label, verify_smem_sites=verify_sites, use_lean=use_lean)
    else:
        # Strategy B: extract embedded PTX from output `.o`/`.cubin`/`.so` via `cuobjdump`
        cuobjdump = _find_cuobjdump()
        if out_path and os.path.isfile(out_path) and cuobjdump:
            recs, _ = _audit_artifact_file(out_path, arch=None, verify_smem_sites=verify_sites, use_lean=use_lean, cuobjdump=cuobjdump)
            records = recs

        # Strategy C: sidecar `nvcc -ptx` fallback when binary didn't embed PTX (or cuobjdump unavailable)
        if not records and cu_inputs:
            with tempfile.NamedTemporaryFile(suffix=".ptx", delete=False) as tf:
                tmp_ptx = tf.name
            try:
                sidecar = _build_ptx_sidecar_args(nvcc_args, tmp_ptx)
                if sidecar is not None:
                    sres = subprocess.run([nvcc_bin] + sidecar, text=True, capture_output=True)
                    if sres.returncode == 0 and os.path.isfile(tmp_ptx):
                        with open(tmp_ptx, "r", errors="replace") as f:
                            records = _audit_ptx_text(f.read(), source=source_label, verify_smem_sites=verify_sites, use_lean=use_lean)
            finally:
                if os.path.exists(tmp_ptx):
                    os.unlink(tmp_ptx)

    if not records:
        return 0

    os.makedirs(report_dir, exist_ok=True)
    digest = hashlib.sha1((source_label + ":" + " ".join(nvcc_args)).encode()).hexdigest()[:10]
    safe_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", os.path.basename(source_label))
    rep_path = os.path.join(report_dir, f"{safe_base}.{digest}.json")
    with open(rep_path, "w") as f:
        json.dump(records, f, indent=2)

    n_fail = sum(1 for r in records if not r["ok"])
    n_warn = sum(1 for r in records if r["warnings"])
    print(
        f"[TileCert] audited {source_label}: kernels={len(records)} failed={n_fail} warnings={n_warn} -> {rep_path}",
        file=sys.stderr,
    )
    for r in records:
        if not r["ok"]:
            _print_audit_record(r, stream=sys.stderr)

    if strict and n_fail > 0:
        return 1
    return 0


def _cmd_check_ptx(argv: list[str]) -> int:
    from tilecert.driver import compile_real_cuda_to_ptx
    from tilecert.ptx import PtxCtaExecutor

    p = argparse.ArgumentParser(prog="tilecert check-ptx")
    p.add_argument("file", help="CUDA (.cu/.cuh) source file to compile to -O2 NVPTX and verify")
    p.add_argument("--kernel", default=None, help="Specific kernel entry name (defaults to all kernels)")
    p.add_argument("--arch", default="sm_80", help="Target SM arch for clang++/nvcc/ptxas (default: sm_80)")
    p.add_argument("--compiler", default="auto", choices=["auto", "clang", "nvcc"], help="CUDA->PTX compiler backend")
    p.add_argument("--std", default="c++20", help="C++ standard (default: c++20)")
    p.add_argument("--block", default="32,1,1", help="CTA blockDim x,y,z (default: 32,1,1)")
    p.add_argument("--smem", type=int, default=None, help="Shared-memory allocation limit in bytes")
    p.add_argument("-I", "--include", action="append", default=[], help="Extra include directory")
    p.add_argument("-D", "--define", action="append", default=[], help="Extra preprocessor define")
    args = p.parse_args(argv)

    with open(args.file) as f:
        src = f.read()

    _, kernels = compile_real_cuda_to_ptx(
        src,
        include_dirs=args.include,
        defines=args.define,
        arch=args.arch,
        std=args.std,
        compiler=args.compiler,
    )
    bdim = tuple(int(x) for x in args.block.split(","))
    if len(bdim) != 3:
        print("ERROR: --block must be x,y,z (e.g. 32,1,1)", file=sys.stderr)
        return 2

    targets = [args.kernel] if args.kernel else list(kernels.keys())
    any_fail = False
    for kname in targets:
        if kname not in kernels:
            print(f"ERROR: kernel '{kname}' not found (available: {list(kernels.keys())})", file=sys.stderr)
            return 2
        k = kernels[kname]
        # Allocate default 64 KiB dummy global buffers for pointer params
        gbufs = {pm.name: bytearray(65536) for pm in k.params if pm.ptype in (".u64", ".b64")}
        rep = PtxCtaExecutor(
            k, block_dim=bdim, smem_bytes=args.smem, gmem_buffers=gbufs
        ).run()
        ok = (
            not rep.has_oob
            and not rep.has_collisions
            and not rep.has_races
            and not rep.has_deadlock
            and rep.bank_conflict_free
            and not rep.tmem_oobs
            and not rep.tmem_packing_errors
            and not rep.tma_alignment_errors
            and not rep.has_alignment_trap
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {rep.summary()}")
        if not ok:
            any_fail = True
            if rep.smem_oobs:
                print(f"  first smem OOB: {rep.smem_oobs[0]}")
            if rep.smem_collisions:
                print(f"  first collision: {rep.smem_collisions[0]}")
            if rep.smem_races:
                print(f"  first RAW/WAR race: {rep.smem_races[0]}")
            if rep.barrier_deadlocks:
                print(f"  barrier deadlock: {rep.barrier_deadlocks[0]}")
            if rep.bank_conflicts:
                print(f"  first bank conflict: {rep.bank_conflicts[0]}")
            if rep.tmem_oobs:
                print(f"  first TMEM OOB: {rep.tmem_oobs[0]}")
            if rep.tmem_packing_errors:
                print(f"  first TMEM packing error: {rep.tmem_packing_errors[0]}")
            if rep.tma_alignment_errors:
                print(f"  first TMA align error: {rep.tma_alignment_errors[0]}")
            if rep.alignment_traps:
                print(f"  first alignment trap: {rep.alignment_traps[0]}")
    return 1 if any_fail else 0


def _first_positional(argv: List[str]) -> Optional[str]:
    value_flags = {
        "--arch", "--width", "--elem-bytes", "--access-mode", "--tma", "--eval-idx",
        "--2d", "--kind", "--rows", "--cols", "--limit", "--vec", "--per-phase",
        "--max-phase", "--swizzle", "--mode", "--base", "--ptx-expr", "--expr",
        "--read-expr", "--iv-bound", "--layout", "--kernel", "--compiler", "--std",
        "--block", "--smem", "-I", "--include", "-D", "--define", "--json", "--sarif",
        "--sf", "--fmt", "--mn", "--k", "--batches", "--stride-sfk", "--buf-bytes",
        "--baseline",
    }
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            return argv[i + 1] if i + 1 < len(argv) else None
        if a in value_flags:
            i += 2
            continue
        if a.startswith("-"):
            i += 1
            continue
        return a
    return None


def _replace_flag(argv: List[str], old: str, new: str) -> List[str]:
    return [new if a == old else a for a in argv]


def _cmd_unified_check(argv: List[str]) -> int:
    """
    Unified `tilecert check` entry point — dispatches automatically on flag or target type:
      - `--layout "..."`         -> CuTe layout / swizzle / bank-conflict verification (Lean 4)
      - `--tma <MODE>`           -> TMA swizzle & base alignment conformance (Lean 4)
      - `--2d <KIND>`            -> 2D swizzle injectivity, bounds, and step soundness (Lean 4)
      - `--ptx-expr "<SEXPR>"`   -> Symbolic PTX S-expression verification (Lean 4)
      - `<file.ptx|.so|.cubin|.o|dir>` -> NVPTX / binary memory-hierarchy audit (`cuobjdump`)
      - `<file.cu>`              -> Compile CUDA source to -O2 NVPTX and simulate CTA
      - `<file.cuh|.hpp|.h|.py>` -> Scan header/Python CuTe DSL layout declarations (Lean 4)
    """
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: tilecert check <target|flags>")
        print("  tilecert check <file.ptx|.so|.cubin|.o|.s|.hsaco|dir> [--arch sm_100a|gfx942|gfx950] [--lean] [--json F] [--sarif F] [--strict]")
        print("  tilecert check <file.cu> [--kernel K] [--arch sm_80] [--block 32,1,1] [-I dir] [-D def]")
        print("  tilecert check <file.cuh|.hpp|.py> [--arch sm90|sm100]")
        print("  tilecert check --layout \"<expr>\" [--arch sm90|sm100] [--width b32|b64|b128|b256|ldmatrix_x4]")
        print("  tilecert check --tma <DISABLE|SW32|SW64|SW128|SW128_32B|SW128_64B> --base <bytes> [--arch sm90|sm100|sm120]")
        print("  tilecert check --2d <fi128|tl-cdna|swizzle> --rows R --cols C [--limit L]")
        print("  tilecert check --sf <nvfp4|mxfp4|mxfp8> --mn M --k K [--batches L] [--stride-sfk N] [--buf-bytes B]")
        print("  tilecert check --ptx-expr \"<sexpr>\" [--width <w>] [--iv-bound N]")
        return 0

    if "--layout" in argv:
        return _delegate_lean("check", argv)
    if "--tma" in argv:
        return _delegate_lean("check-tma", _replace_flag(argv, "--tma", "--mode"))
    if "--2d" in argv:
        return _delegate_lean("check-2d", _replace_flag(argv, "--2d", "--kind"))
    if "--sf" in argv:
        return _delegate_lean("check-sf", _replace_flag(argv, "--sf", "--fmt"))
    if "--ptx-expr" in argv:
        return _delegate_lean("check-ptx-expr", _replace_flag(argv, "--ptx-expr", "--expr"))

    target = _first_positional(argv)
    if target is None:
        print("ERROR: `tilecert check` requires a file/directory target or --layout / --tma / --2d / --ptx-expr", file=sys.stderr)
        return 2

    if os.path.isdir(target) or target.endswith((".ptx", ".cubin", ".fatbin", ".o", ".so", ".a", ".s", ".amdgpu.s", ".ll", ".hsaco", ".co")) or ".so." in target:
        return _cmd_audit_ptx_or_binary(argv, prog="tilecert check")
    if target.endswith(".cu"):
        return _cmd_check_ptx(argv)
    if target.endswith((".cuh", ".hpp", ".h", ".py")):
        return _delegate_lean("scan", argv)
    return _cmd_audit_ptx_or_binary(argv, prog="tilecert check")


def _cmd_optimize(argv: List[str]) -> int:
    """
    Verified GPU layout auto-rewriter (`tilecert optimize`):
      - `--layout`, `--ptx-expr`, or `--rows/--cols`: delegates directly to `tilecert-lean optimize`
        (can emit both verified C++20 CuTe headers via `--out-hpp` and kernel-checked Lean 4
        equivalence certificates via `--out-lean`).
      - `<file.ptx>`: scans every kernel via `audit_ptx_module`, finds bank-conflicting SMEM sites,
        and synthesizes verified zero-conflict swizzle rewrites for each site.
    """
    if not argv or argv[0] in ("-h", "--help"):
        print("Usage: tilecert optimize <target.ptx | flags>")
        print("  tilecert optimize --layout \"<expr>\" [--arch sm90|sm100] [--width <w>] [--access-mode col|linear] [--out-hpp F] [--out-lean F]")
        print("  tilecert optimize --rows R --cols C --elem-bytes E [--arch sm80|sm90|sm100|cdna3|cdna4|cdna34|gfx942|gfx950] [--width b32|b64|b128|ldmatrix_x4] [--out-hpp F] [--out-lean F]")
        print("  tilecert optimize --ptx-expr \"<sexpr>\" [--arch sm90|sm100] [--width <w>] [--out-lean F]")
        print("  tilecert optimize <file.ptx> [--arch sm_90a|sm_100a]")
        return 0

    if any(f in argv for f in ("--layout", "--ptx-expr", "--rows", "--cols")):
        # Forward `--ptx-expr` as `--expr` only if needed; TileCertCLI accepts `--expr`
        fwd = ["--expr" if a == "--ptx-expr" else a for a in argv]
        return _delegate_lean("optimize", fwd)

    target = _first_positional(argv)
    if target is None or not os.path.isfile(target):
        print("ERROR: `tilecert optimize` requires --layout / --ptx-expr / --rows --cols, or an existing .ptx file", file=sys.stderr)
        return 2

    arch_cli = "sm90"
    for idx, a in enumerate(argv):
        if a == "--arch" and idx + 1 < len(argv):
            a_val = argv[idx + 1].lower().replace("_", "").rstrip("a")
            if a_val in ("sm80", "sm89", "sm90", "sm100", "sm120"):
                arch_cli = a_val

    with open(target, "r", errors="replace") as f:
        ptx_txt = f.read()
    from tilecert.ptx import _width_name_from_bytes, audit_ptx_module

    eff_arch = _detect_ptx_arch(ptx_txt)
    audits = audit_ptx_module(ptx_txt, arch=eff_arch, verify_smem_sites=True)
    fixed = 0
    total_conf = 0
    for a in audits:
        conf_sites = [s for s in a.smem_site_reports if not s.bank_conflict_free]
        if not conf_sites:
            continue
        print(f"[TileCert optimize] kernel={a.name} conflicting_sites={len(conf_sites)}")
        for sr in conf_sites:
            total_conf += 1
            wname = _width_name_from_bytes(sr.access_bytes)
            r = subprocess.run(
                [LEAN_CLI, "optimize", "--expr", sr.sexpr, "--arch", arch_cli, "--width", wname],
                text=True, capture_output=True,
            )
            diag = next((ln for ln in r.stdout.splitlines() if ln.startswith("DIAGNOSTIC=")), r.stdout.strip())
            if r.returncode == 0:
                fixed += 1
                print(f"  [FIXED] pc={sr.pc} {sr.opcode} ({wname}): {diag}")
            else:
                print(f"  [OPEN ] pc={sr.pc} {sr.opcode} ({wname}): {diag}")
    print(f"SUMMARY: conflicting_sites={total_conf} verified_rewrites={fixed}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    lean_legacy_cmds = {"parse", "scan", "export", "check-2d", "check-tma", "check-ptx-expr", "check-sf", "audit-amdgpu"}

    if not argv or argv[0] in ("-h", "--help"):
        print("TileCert v0.1.0 — Lean 4 GPU Layout, NVPTX, AMDGPU & Triton Verifier")
        print("\nCommands:")
        print("  tilecert audit         <files|dirs...>  One-command audit (.cu, .hip, .ptx, .s, .ttgir) with DWARF SARIF & verified fixes")
        print("  tilecert audit-triton  [--dir D | -- <cmd...>]  Capture & audit Triton .ttgir kernels from a Python/PyTorch run")
        print("  tilecert check         <target|flags>   Verify PTX/binaries, CUDA/headers, layouts, TMA, SF, or 2D swizzles")
        print("  tilecert optimize      <target|flags>   Synthesize & prove bank-conflict-free swizzle/padding rewrites")
        print("  tilecert export        --name N --layout \"...\" [-o out.hpp]  Export a verified C++20 CuTe header")
        print("  tilecert wrap-nvcc     [--report-dir DIR] [--strict] [--] <nvcc args...>   Drop-in NVCC build interceptor")
        print("  tilecert wrap-hipcc    [--report-dir DIR] [--strict] [--] <hipcc args...>  Drop-in HIPCC build interceptor")
        print("\nRun `tilecert audit --help`, `tilecert check --help`, or `tilecert optimize --help` for options.")
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd == "audit":
        from tilecert.ergonomics import cmd_audit
        return cmd_audit(rest)
    if cmd == "audit-triton":
        from tilecert.ergonomics import cmd_audit_triton
        return cmd_audit_triton(rest)
    if cmd == "wrap-hipcc":
        from tilecert.ergonomics import cmd_wrap_hipcc
        return cmd_wrap_hipcc(rest)
    if cmd == "check":
        return _cmd_unified_check(rest)
    if cmd == "optimize":
        return _cmd_optimize(rest)
    if cmd == "wrap-nvcc":
        return _cmd_wrap_nvcc(rest)
    if cmd in lean_legacy_cmds:
        return _delegate_lean(cmd, rest)
    # Backwards-compatible aliases
    if cmd in ("audit-ptx", "audit-binary"):
        return _cmd_audit_ptx_or_binary(rest, prog=f"tilecert {cmd}")
    if cmd == "check-ptx":
        return _cmd_check_ptx(rest)

    print(f"ERROR: unknown command '{cmd}' (run `tilecert --help`)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
