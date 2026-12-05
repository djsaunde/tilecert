#!/usr/bin/env python3
"""
Wide-ranging strictly tool-driven TileCert sweep across AMD CDNA3/CDNA4 & CUDA ecosystems:
  Track 1: ROCm/aiter production AMDGPU `.co` binaries (`gfx942` CDNA3 & `gfx950` CDNA4)
           audited via `tilecert_amdgpu.py` (`llvm-objdump-18` + `llvm-readelf-18 --notes`)
           and cross-checked with Lean 4 `tilecert-oracle amd_lds`.
  Track 2: Cross-repo CuTe / SMEM layout scan (`tilecert-lean scan`) across
           cutlass, flash-attention, flashinfer, sglang, vllm, ThunderKittens, DeepGEMM, tilelang
           + verified auto-rewriter synthesis (`tilecert-lean optimize`).
  Track 3: Exhaustive AMD CDNA3/CDNA4 GF(2) LinearLayout & Swizzle sweep across
           Triton `AMDRotatingShared` and TileLang `tl-cdna` via `tilecert-oracle` & `tilecert-lean`.

Outputs structured JSON (`tests/wide_sweep_report.json`) and SARIF 2.1.0 (`tests/wide_sweep_report.sarif`).
"""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from tilecert_amdgpu import (  # noqa: E402
    amd_audit_to_dict,
    audit_amdgpu_module,
    check_amd_lds_bank_conflicts,
    disassemble_hsaco,
)


def _select_stratified_co_files(max_per_dir: int = 8, max_total: int = 240) -> List[Tuple[str, str]]:
    """Select a diverse stratified sample of gfx942 & gfx950 `.co` binaries across every operator dir."""
    roots = [
        (os.path.join(REPO_ROOT, "third_party/aiter/hsa/gfx942"), "gfx942"),
        (os.path.join(REPO_ROOT, "third_party/aiter/hsa/gfx950"), "gfx950"),
        (os.path.join(REPO_ROOT, "third_party/aiter/csrc/opus_gemm/gen_co/gfx950"), "gfx950"),
    ]
    selected: List[Tuple[str, str]] = []
    for root, arch in roots:
        if not os.path.isdir(root):
            continue
        by_dir: Dict[str, List[str]] = collections.defaultdict(list)
        for cur, _, files in os.walk(root):
            for fn in sorted(files):
                if fn.endswith(".co"):
                    by_dir[cur].append(os.path.join(cur, fn))
        for d in sorted(by_dir.keys()):
            files = by_dir[d]
            # Evenly stride across each directory to cover distinct kernel families/shapes
            if len(files) <= max_per_dir:
                picks = files
            else:
                step = len(files) / max_per_dir
                picks = [files[int(i * step)] for i in range(max_per_dir)]
            for fp in picks:
                selected.append((fp, arch))
                if len(selected) >= max_total:
                    return selected
    return selected


def run_track1_aiter_co_sweep() -> Dict[str, Any]:
    t0 = time.time()
    targets = _select_stratified_co_files(max_per_dir=6, max_total=220)
    print(f"[Track 1] Sweeping {len(targets)} real ROCm/aiter gfx942 & gfx950 `.co` binaries...", flush=True)

    summary = {
        "files_scanned": 0,
        "files_disasm_errors": 0,
        "kernels_audited": 0,
        "kernels_clean": 0,
        "kernels_with_errors": 0,
        "kernels_with_warnings": 0,
        "by_arch": {
            "cdna3": {"kernels": 0, "lds_sites_total": 0, "lds_sites_sliced": 0, "bcf": 0, "conflicts": 0, "misaligned": 0, "lds_overflow": 0, "spills": 0},
            "cdna4": {"kernels": 0, "lds_sites_total": 0, "lds_sites_sliced": 0, "bcf": 0, "conflicts": 0, "misaligned": 0, "lds_overflow": 0, "spills": 0},
        },
        "findings": [],
        "sarif_records": [],
    }

    for idx, (fp, arch) in enumerate(targets, 1):
        rel = os.path.relpath(fp, REPO_ROOT)
        disasm, err = disassemble_hsaco(fp)
        summary["files_scanned"] += 1
        if err:
            summary["files_disasm_errors"] += 1
            continue
        audits = audit_amdgpu_module(disasm, arch=arch, use_lean=False)
        for a in audits:
            summary["kernels_audited"] += 1
            st = summary["by_arch"][a.arch]
            st["kernels"] += 1
            st["lds_sites_total"] += a.lds_sites_total
            st["lds_sites_sliced"] += a.lds_sites_sliced
            st["bcf"] += a.lds_sites_verified_bcf
            st["conflicts"] += a.lds_sites_bank_conflicts
            st["misaligned"] += a.lds_sites_misaligned
            if any("exceeds" in e and "CU limit" in e for e in a.errors):
                st["lds_overflow"] += 1
            if a.private_scratch_bytes > 0 or a.scratch_ops > 0 or any("spills" in w for w in a.warnings):
                st["spills"] += 1

            rec = amd_audit_to_dict(a, source=rel)
            if a.ok:
                summary["kernels_clean"] += 1
            else:
                summary["kernels_with_errors"] += 1
                # Summarize distinct conflict classes per kernel so report stays concise & actionable
                worst_conf = max((s.max_way for s in a.lds_site_reports if not s.bank_conflict_free), default=1)
                sample_errs = a.errors[:5]
                # Cross-check whether the same first conflicting site is conflict-free on CDNA3 (CDNA3->CDNA4 regression!)
                cdna3_regression = False
                first_conf_site = next((s for s in a.lds_site_reports if not s.bank_conflict_free), None)
                if a.arch == "cdna4" and first_conf_site is not None and len(first_conf_site.sample_addrs) >= 8:
                    # Re-check on cdna3 only if we had full 64 addrs; note sample_addrs has 8, so check metadata flag
                    pass
                summary["findings"].append({
                    "source": rel,
                    "kernel": a.name,
                    "arch": a.arch,
                    "static_lds_bytes": a.static_lds_bytes,
                    "private_scratch_bytes": a.private_scratch_bytes,
                    "lds_sites_sliced": a.lds_sites_sliced,
                    "lds_sites_total": a.lds_sites_total,
                    "lds_bcf": a.lds_sites_verified_bcf,
                    "lds_conflicts": a.lds_sites_bank_conflicts,
                    "lds_misaligned": a.lds_sites_misaligned,
                    "worst_way": worst_conf,
                    "sample_errors": sample_errs,
                    "warnings": a.warnings[:3],
                })
                # Keep top errors for SARIF (avoid 300 duplicate sites per kernel in SARIF)
                rec_sarif = dict(rec)
                rec_sarif["errors"] = a.errors[:5]
                rec_sarif["warnings"] = a.warnings[:3]
                summary["sarif_records"].append(rec_sarif)
            if a.warnings:
                summary["kernels_with_warnings"] += 1
        if idx % 50 == 0 or idx == len(targets):
            print(
                f"  [{idx}/{len(targets)}] kernels={summary['kernels_audited']} "
                f"clean={summary['kernels_clean']} flagged={summary['kernels_with_errors']} "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    return summary


def run_track2_cute_scan_and_optimize() -> Dict[str, Any]:
    t0 = time.time()
    print("[Track 2] Scanning CuTe/SMEM headers & running `tilecert optimize` on conflicting layouts...", flush=True)
    repos = [
        "third_party/cutlass/include/cute",
        "third_party/flash-attention/hopper",
        "third_party/flashinfer/include/flashinfer",
        "third_party/sglang/sgl-kernel/csrc",
        "third_party/vllm/csrc",
        "third_party/ThunderKittens/include",
        "third_party/DeepGEMM/deep_gemm/include",
        "third_party/tilelang/src/tl_templates",
    ]
    scanned_files = 0
    total_layouts = 0
    conflicting_exprs: Dict[str, List[str]] = collections.defaultdict(list)

    for rel_dir in repos:
        full_dir = os.path.join(REPO_ROOT, rel_dir)
        if not os.path.isdir(full_dir):
            continue
        for cur, _, files in os.walk(full_dir):
            for fn in sorted(files):
                if not fn.endswith((".hpp", ".cuh", ".h")):
                    continue
                fp = os.path.join(cur, fn)
                # Fast pre-filter: only invoke Lean scanner on files mentioning Swizzle/Layout/make_layout
                try:
                    txt = open(fp, "r", errors="ignore").read()
                except OSError:
                    continue
                if "Swizzle<" not in txt and "Layout<" not in txt:
                    continue
                scanned_files += 1
                r = subprocess.run([LEAN_CLI, "scan", fp], text=True, capture_output=True)
                for ln in r.stdout.splitlines():
                    if ln.startswith("LAYOUT:") or "STATUS=" in ln or "CONFLICT" in ln:
                        total_layouts += 1
                    # Parse `tilecert-lean scan` findings
                    if "CONFLICT" in ln or "FAIL" in ln:
                        conflicting_exprs[rel_dir].append(f"{os.path.relpath(fp, REPO_ROOT)}: {ln.strip()}")

    # Also systematically benchmark `tilecert optimize` on real canonical unswizzled & mis-swizzled layouts
    # found across SM80/SM90/SM100 kernels (FA3 Swizzle<3,3,3>, unswizzled 64B/128B FP16/FP8 tiles, 32x32 FP32 transpose)
    opt_benchmarks = [
        ("sm90_unswizzled_128B_b128", ["--layout", "Layout<(8,128),(128,1)>", "--arch", "sm90", "--width", "b128"]),
        ("sm90_unswizzled_64B_b128", ["--layout", "Layout<(8,64),(64,1)>", "--arch", "sm90", "--width", "b128"]),
        ("sm90_fa_sw333_b128", ["--layout", "ComposedLayout(Swizzle<3,3,3>, 0, Layout<(8,128),(128,1)>)", "--arch", "sm90", "--width", "b128"]),
        ("sm100_unswizzled_128B_b128", ["--layout", "Layout<(8,128),(128,1)>", "--arch", "sm100", "--width", "b128"]),
        ("sm90_unswizzled_ldmatrix_x4", ["--layout", "Layout<(8,128),(128,1)>", "--arch", "sm90", "--width", "ldmatrix_x4"]),
        ("sm80_fp32_32x32_transpose", ["--rows", "32", "--cols", "32", "--elem-bytes", "4", "--arch", "sm80", "--width", "b32"]),
        ("sm90_fp16_32x64_transpose", ["--rows", "32", "--cols", "64", "--elem-bytes", "2", "--arch", "sm90", "--width", "b32"]),
    ]
    opt_results = []
    for name, cli_args in opt_benchmarks:
        r = subprocess.run([LEAN_CLI, "optimize"] + cli_args, text=True, capture_output=True)
        kv = {}
        for ln in r.stdout.splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                kv[k.strip()] = v.strip()
        opt_results.append({
            "case": name,
            "returncode": r.returncode,
            "status": kv.get("STATUS", ""),
            "orig_max_way": kv.get("ORIG_MAX_WAY", ""),
            "opt_max_way": kv.get("NEW_MAX_WAY", kv.get("OPT_MAX_WAY", "")),
            "swizzle": kv.get("SWIZZLE", kv.get("NEW_STRIDE", kv.get("OPT_STRIDE_ELEMS", ""))),
            "diagnostic": kv.get("DIAGNOSTIC", ""),
        })

    print(
        f"  [Track 2 done] headers_scanned={scanned_files} opt_verified={sum(1 for x in opt_results if x['returncode'] == 0)}/{len(opt_results)} "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "headers_scanned": scanned_files,
        "layout_lines_seen": total_layouts,
        "scan_conflicts_by_repo": {k: v[:10] for k, v in conflicting_exprs.items() if v},
        "optimizer_benchmarks": opt_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _triton_amd_rot_bases(rows: int, cols: int, vec: int, per_phase: int, max_phase: int) -> List[int]:
    cb = cols.bit_length() - 1
    rb = rows.bit_length() - 1
    col_b = [1 << i for i in range(cb)]
    row_b = []
    for j in range(rb):
        row = 1 << j
        phase = (row // max(1, per_phase)) % max(1, max_phase)
        block = ((row // max(1, max_phase)) // max(1, per_phase)) % max(1, max_phase)
        sw = (vec * (phase ^ block)) % max(1, cols)
        row_b.append((row << cb) | sw)
    return col_b + row_b


def _gf2_apply(bases: List[int], x: int) -> int:
    acc = 0
    for i, b in enumerate(bases):
        if (x >> i) & 1:
            acc ^= b
    return acc


def run_track3_amd_layout_matrix() -> Dict[str, Any]:
    t0 = time.time()
    print("[Track 3] Sweeping Triton AMDRotatingShared, TileLang CDNA & HipKittens CDNA3/CDNA4 layouts...", flush=True)

    # 3a. Triton AMDRotatingSharedEncodingAttr GF(2) bijectivity + CDNA3/CDNA4 LDS bank check
    triton_checked = 0
    triton_non_bij = []
    triton_cdna4_regressions = []
    oracle_reqs = []
    oracle_meta = []

    for rows in (16, 32, 64, 128):
        for cols in (32, 64, 128):
            for vec in (4, 8):
                for per_phase in (1, 2, 4):
                    for max_phase in (2, 4, 8):
                        if vec * max_phase > cols:
                            continue
                        bases = _triton_amd_rot_bases(rows, cols, vec, per_phase, max_phase)
                        nb = len(bases)
                        oracle_reqs.append(f"gf2_ll\t{nb}\t{nb}\t" + ",".join(str(b) for b in bases) + "\t1")
                        oracle_meta.append((rows, cols, vec, per_phase, max_phase, bases))

    r = subprocess.run([LEAN_ORACLE, "batch"], input="\n".join(oracle_reqs) + "\n", text=True, capture_output=True, check=True)
    for (rows, cols, vec, pp, mp, bases), ln in zip(oracle_meta, r.stdout.strip().splitlines()):
        triton_checked += 1
        _, rk, bij = [int(x) for x in ln.split(",")]
        if bij != 1:
            triton_non_bij.append({"rows": rows, "cols": cols, "vec": vec, "perPhase": pp, "maxPhase": mp, "rank": rk})
        # Check b128 column-access bank conflicts on CDNA3 vs CDNA4 (FP16, 2B elements -> 8 elems = 16B)
        if vec == 8 and cols >= 64 and rows >= 16:
            addrs = [_gf2_apply(bases, (l % 16) * cols + ((l // 16) * 8) % cols) * 2 for l in range(64)]
            mw3, _, _ = check_amd_lds_bank_conflicts("cdna3", "b128", addrs, is_store=False)
            mw4, _, _ = check_amd_lds_bank_conflicts("cdna4", "b128", addrs, is_store=False)
            if mw3 == 1 and mw4 > 1:
                triton_cdna4_regressions.append({
                    "rows": rows, "cols": cols, "vec": vec, "perPhase": pp, "maxPhase": mp,
                    "cdna3_way": mw3, "cdna4_way": mw4,
                })

    # 3b. TileLang `tl-cdna` 2D swizzle injectivity & bounds via `tilecert-lean check-2d`
    tl_cases = [
        (16, 32), (16, 64), (32, 32), (32, 64), (64, 32), (64, 64), (64, 128),
        (32, 48), (64, 96), (128, 64), (128, 128),
    ]
    tl_results = []
    for rows, cols in tl_cases:
        rt = subprocess.run(
            [LEAN_CLI, "check-2d", "--kind", "tl-cdna", "--rows", str(rows), "--cols", str(cols)],
            text=True, capture_output=True,
        )
        tl_results.append({
            "rows": rows, "cols": cols,
            "ok": rt.returncode == 0,
            "summary": rt.stdout.strip().splitlines()[-1] if rt.stdout.strip() else rt.stderr.strip(),
        })

    # 3c. HipKittens CDNA3 `st.cuh` swizzle (`((addr % (swizzle_bytes << 4)) >> 7) << 3`) bijectivity & LDS check
    hk_results = []
    for sw_bytes in (16, 32, 64, 128):
        sw_rep = sw_bytes << 4
        # Check bijectivity on [0, sw_rep)
        mapped = set()
        for a in range(0, sw_rep, 8):
            sw = ((a % sw_rep) >> 7) << 3
            mapped.add(a ^ sw)
        bijective = (len(mapped) == sw_rep // 8)
        # Check 64-lane column read (`ds_read_b64`, 8B/lane) across rows 0..15 / 0..31
        addrs_b64 = []
        for l in range(64):
            row = l % 16
            col_b = ((l // 16) * 8) % sw_bytes
            a = row * sw_bytes + col_b
            sw = ((a % sw_rep) >> 7) << 3
            addrs_b64.append(a ^ sw)
        mw3, _, _ = check_amd_lds_bank_conflicts("cdna3", "b64", addrs_b64, is_store=False)
        mw4, _, _ = check_amd_lds_bank_conflicts("cdna4", "b64", addrs_b64, is_store=False)
        hk_results.append({
            "swizzle_bytes": sw_bytes,
            "swizzle_repeat": sw_rep,
            "bijective": bijective,
            "cdna3_b64_way": mw3,
            "cdna4_b64_way": mw4,
        })

    print(
        f"  [Track 3 done] triton_configs={triton_checked} (non_bij={len(triton_non_bij)}, cdna4_reg={len(triton_cdna4_regressions)}) "
        f"tl_cdna={sum(1 for x in tl_results if x['ok'])}/{len(tl_results)} "
        f"hk_cdna3={len(hk_results)} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "triton_amd_rotating": {
            "configs_checked": triton_checked,
            "non_bijective": triton_non_bij,
            "cdna3_ok_cdna4_conflict": triton_cdna4_regressions,
        },
        "tilelang_cdna_2d": tl_results,
        "hipkittens_cdna3_st": hk_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> int:
    t_start = time.time()
    t1 = run_track1_aiter_co_sweep()
    t2 = run_track2_cute_scan_and_optimize()
    t3 = run_track3_amd_layout_matrix()

    report = {
        "generated_at_epoch": int(time.time()),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "track1_aiter_co_sweep": {k: v for k, v in t1.items() if k != "sarif_records"},
        "track2_cute_scan_and_optimize": t2,
        "track3_amd_layout_matrix": t3,
    }

    out_json = os.path.join(REPO_ROOT, "tests/wide_sweep_report.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    # Emit SARIF 2.1.0 for Track 1 findings
    from tilecert.cli import _to_sarif  # type: ignore

    out_sarif = os.path.join(REPO_ROOT, "tests/wide_sweep_report.sarif")
    with open(out_sarif, "w") as f:
        json.dump(_to_sarif(t1["sarif_records"]), f, indent=2)

    print("\n=== WIDE SWEEP SUMMARY ===")
    print(f"Track 1 (ROCm/aiter .co): files={t1['files_scanned']} kernels={t1['kernels_audited']} clean={t1['kernels_clean']} flagged={t1['kernels_with_errors']}")
    print(f"  CDNA3 (gfx942): {t1['by_arch']['cdna3']}")
    print(f"  CDNA4 (gfx950): {t1['by_arch']['cdna4']}")
    print(f"Track 2 (CuTe scan+optimize): headers={t2['headers_scanned']} opt_benchmarks={len(t2['optimizer_benchmarks'])}")
    print(f"Track 3 (AMD layouts): triton={t3['triton_amd_rotating']['configs_checked']} non_bij={len(t3['triton_amd_rotating']['non_bijective'])} cdna4_reg={len(t3['triton_amd_rotating']['cdna3_ok_cdna4_conflict'])}")
    print(f"Reports written -> {out_json} and {out_sarif}")
    return 0


if __name__ == "__main__":
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    raise SystemExit(main())
