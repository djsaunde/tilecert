#!/usr/bin/env python3
"""
Diff-only baseline comparison and SARIF 2.1.0 reporting for TileCert audits.

Supports JSON outputs from:
  - `tilecert-lean audit-ptx --json`
  - `tilecert-lean audit-amdgpu --json`
  - `tilecert check --json` (flat list of kernel records)
  - Multi-file wrapped lists of audit reports
  - Canonical TileCert baseline JSON files (`write_baseline` / `load_baseline`)

Uses Python stdlib only so it can run standalone inside GitHub Actions without
installing third-party packages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple, Union


BASELINE_SCHEMA_VERSION = 1
DEFAULT_TOOL_VERSION = "0.2.0"
SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"
TILECERT_INFO_URI = "https://github.com/djsaunde/tilecert"


class FindingKey(NamedTuple):
    """Stable finding fingerprint insensitive to line-number / PC shifts."""

    kernel_name: str
    category: str
    opcode: str
    site_sig: str

    def as_list(self) -> List[str]:
        return [self.kernel_name, self.category, self.opcode, self.site_sig]

    def fingerprint(self) -> str:
        return f"{self.kernel_name}|{self.category}|{self.opcode}|{self.site_sig}"


CATEGORY_RULES: Dict[str, Dict[str, str]] = {
    "bank_conflict": {
        "id": "tilecert/bank-conflict",
        "name": "SharedMemoryBankConflict",
        "short": "Shared-memory / LDS bank conflict detected",
        "default_level": "error",
    },
    "alignment_trap": {
        "id": "tilecert/alignment-trap",
        "name": "MemoryAlignmentTrap",
        "short": "Misaligned shared-memory / LDS / TMA access",
        "default_level": "error",
    },
    "write_race": {
        "id": "tilecert/write-race",
        "name": "IntraWarpWriteRace",
        "short": "Intra-warp / wavefront write-write data race",
        "default_level": "error",
    },
    "bounds_violation": {
        "id": "tilecert/bounds-violation",
        "name": "SharedMemoryBoundsViolation",
        "short": "Shared-memory / LDS out-of-bounds access",
        "default_level": "error",
    },
    "uninit_read": {
        "id": "tilecert/uninit-read",
        "name": "UninitializedSharedMemoryRead",
        "short": "Read from uninitialized shared memory / LDS",
        "default_level": "error",
    },
    "tmem_error": {
        "id": "tilecert/tmem-error",
        "name": "TensorMemoryViolation",
        "short": "Blackwell tcgen05 Tensor Memory (TMEM) packing or bounds error",
        "default_level": "error",
    },
    "smem_limit": {
        "id": "tilecert/smem-limit",
        "name": "SharedMemoryCapacityExceeded",
        "short": "Static shared-memory / LDS allocation exceeds architecture limit",
        "default_level": "error",
    },
    "arch_error": {
        "id": "tilecert/arch-error",
        "name": "ArchitectureCompatibilityError",
        "short": "Instruction or memory mode unsupported on target GPU architecture",
        "default_level": "error",
    },
    "kernel_error": {
        "id": "tilecert/kernel-error",
        "name": "KernelMemoryLayoutError",
        "short": "TileCert GPU memory-layout verification error",
        "default_level": "error",
    },
}


_PC_RE = re.compile(r"\bpc\s*=\s*(\d+)\b", re.IGNORECASE)
_LINE_RE = re.compile(r"\bline\s+\d+\b", re.IGNORECASE)
_BACKTICK_OP_RE = re.compile(r"`([^`]+)`")


def _to_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _to_opt_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _normalize_path(path: str) -> str:
    norm = path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _normalize_error_sig(msg: str) -> str:
    sig = _PC_RE.sub("pc=*", msg.strip())
    sig = _LINE_RE.sub("line *", sig)
    sig = re.sub(r"\s+", " ", sig)
    return sig


def _extract_opcode_from_msg(msg: str) -> str:
    m = _BACKTICK_OP_RE.search(msg)
    if m:
        return m.group(1).strip()
    return ""


def _extract_pc_from_msg(msg: str) -> Optional[int]:
    m = _PC_RE.search(msg)
    if m:
        return int(m.group(1))
    return None


def _classify_error_message(msg: str) -> str:
    low = msg.lower()
    if (
        "tmem" in low
        or "tcgen05.alloc" in low
        or "tcgen05 st/ld" in low
        or ("tcgen05" in low and ("pack" in low or "col" in low or "oob" in low))
    ):
        return "tmem_error"
    if "exceeds" in low and any(
        tok in low for tok in ("smem", ".shared", "lds", "capacity", "cu limit", "shared memory")
    ):
        return "smem_limit"
    if any(
        tok in low
        for tok in (
            "unsupported on",
            "requires sm_",
            "requires datacenter",
            "cdna4-only",
            "incompatible arch",
            "requires sm100",
        )
    ):
        return "arch_error"
    if "uninit" in low:
        return "uninit_read"
    if any(tok in low for tok in ("out-of-bounds", "out of bounds", "bounds violation", " oob", "oob:")):
        return "bounds_violation"
    if any(tok in low for tok in ("write-write", "write race", "write collision", "data race")):
        return "write_race"
    if any(tok in low for tok in ("misaligned", "alignment trap", "align=", "alignment")):
        return "alignment_trap"
    if "bank conflict" in low:
        return "bank_conflict"
    return "kernel_error"


def _site_signature(site: Dict[str, Any]) -> str:
    src_file = site.get("source_file") or site.get("file")
    if isinstance(src_file, str) and src_file.strip():
        return _normalize_path(src_file)

    sexpr = site.get("sexpr")
    if isinstance(sexpr, str) and sexpr.strip():
        return f"sexpr:{sexpr.strip()}"

    parts: List[str] = ["store" if site.get("is_store") else "load"]
    access_bytes = _to_opt_int(site.get("access_bytes"))
    if access_bytes is not None:
        parts.append(f"{access_bytes}B")
    width = site.get("width")
    if isinstance(width, str) and width.strip():
        parts.append(f"w={width.strip()}")
    offset = _to_opt_int(site.get("offset"))
    if offset is not None:
        parts.append(f"off={offset}")
    offset1 = _to_opt_int(site.get("offset1"))
    if offset1 is not None:
        parts.append(f"off1={offset1}")
    return ":".join(parts)


def _make_finding(
    *,
    kernel_name: str,
    category: str,
    opcode: str,
    site_sig: str,
    message: str,
    source_file: Optional[str] = None,
    source_line: Optional[int] = None,
    impact_tier: Optional[str] = None,
    severity: Optional[str] = None,
    arch: Optional[str] = None,
    isa: Optional[str] = None,
    pc: Optional[int] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    key = FindingKey(
        kernel_name=str(kernel_name),
        category=str(category),
        opcode=str(opcode),
        site_sig=str(site_sig),
    )
    rule = CATEGORY_RULES.get(category, CATEGORY_RULES["kernel_error"])
    norm_src = _normalize_path(source_file) if isinstance(source_file, str) and source_file.strip() else None
    eff_line = source_line if (source_line is not None and source_line >= 1) else None
    eff_tier = str(impact_tier) if impact_tier not in (None, "") else None
    eff_sev = severity or rule["default_level"]
    return {
        "key": key.as_list(),
        "fingerprint": key.fingerprint(),
        "kernel_name": key.kernel_name,
        "category": key.category,
        "opcode": key.opcode,
        "site_sig": key.site_sig,
        "source_file": norm_src,
        "source_line": eff_line,
        "impact_tier": eff_tier,
        "severity": eff_sev,
        "message": message,
        "arch": arch,
        "isa": isa,
        "pc": pc,
        "details": details or {},
    }


def _normalize_existing_finding(raw: Dict[str, Any]) -> Dict[str, Any]:
    raw_key = raw.get("key")
    if isinstance(raw_key, (list, tuple)) and len(raw_key) == 4:
        kname, cat, op, sig = (str(x) for x in raw_key)
    else:
        kname = str(raw.get("kernel_name", ""))
        cat = str(raw.get("category", "kernel_error"))
        op = str(raw.get("opcode", ""))
        sig = str(raw.get("site_sig", ""))
    return _make_finding(
        kernel_name=kname,
        category=cat,
        opcode=op,
        site_sig=sig,
        message=str(raw.get("message", "")),
        source_file=raw.get("source_file"),
        source_line=_to_opt_int(raw.get("source_line")),
        impact_tier=raw.get("impact_tier"),
        severity=raw.get("severity"),
        arch=raw.get("arch"),
        isa=raw.get("isa"),
        pc=_to_opt_int(raw.get("pc")),
        details=dict(raw.get("details") or {}),
    )


def _extract_kernel_findings(
    kernel: Dict[str, Any],
    *,
    default_isa: Optional[str] = None,
    default_source: Optional[str] = None,
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    kernel_name = str(kernel.get("name") or kernel.get("kernel_name") or "<unknown>")
    arch = kernel.get("arch")
    isa = kernel.get("isa") or kernel.get("backend") or default_isa
    if isa is None:
        if "lds_site_reports" in kernel or "static_lds_bytes" in kernel:
            isa = "amdgpu"
        elif "smem_site_reports" in kernel or "static_smem_bytes" in kernel:
            isa = "ptx"
    kernel_src = kernel.get("source_file") or kernel.get("source") or default_source
    kernel_tier = kernel.get("impact_tier")

    # Track site-level findings by (category, pc) to avoid duplicating identical
    # entries that AMDGPU also mirrors into `kernel["errors"]`.
    site_covered_pcs: set[Tuple[str, int]] = set()
    emitted_msgs: set[Tuple[str, str]] = set()

    site_lists: List[Sequence[Any]] = []
    for field in ("smem_site_reports", "lds_site_reports", "sites"):
        val = kernel.get(field)
        if isinstance(val, list):
            site_lists.append(val)

    for sites in site_lists:
        for site in sites:
            if not isinstance(site, dict):
                continue
            opcode = str(site.get("opcode") or "")
            pc = _to_opt_int(site.get("pc"))
            site_src = site.get("source_file") or site.get("file") or kernel_src
            site_line = _to_opt_int(site.get("source_line") if "source_line" in site else site.get("line"))
            impact_tier = site.get("impact_tier") if site.get("impact_tier") not in (None, "") else kernel_tier
            sig = _site_signature(site)

            # 1. Shared-memory / LDS bank conflicts
            max_way = _to_int(site.get("max_way"), default=1)
            stall_cycles = _to_int(site.get("stall_cycles"), default=0)
            extra_wf = _to_int(site.get("extra_wavefronts"), default=0)
            excess_wf = _to_int(site.get("excess_wavefronts"), default=0)
            bcf = site.get("bank_conflict_free")
            if max_way > 1 or stall_cycles > 0 or extra_wf > 0 or excess_wf > 0 or bcf is False:
                extra_parts: List[str] = []
                if max_way > 1:
                    extra_parts.append(f"{max_way}-way")
                if stall_cycles > 0:
                    extra_parts.append(f"stall_cycles={stall_cycles}")
                if extra_wf > 0:
                    extra_parts.append(f"extra_wavefronts={extra_wf}")
                elif excess_wf > 0:
                    extra_parts.append(f"excess_wavefronts={excess_wf}")
                if site.get("in_loop"):
                    extra_parts.append("in_loop")
                detail_str = ", ".join(extra_parts) if extra_parts else "conflict"
                pc_str = f" at pc={pc}" if pc is not None else ""
                msg = f"[{kernel_name}] bank conflict ({detail_str}) on `{opcode}`{pc_str}"
                details = {
                    "max_way": max_way,
                    "stall_cycles": stall_cycles,
                    "extra_wavefronts": extra_wf if extra_wf > 0 else excess_wf,
                    "in_loop": bool(site.get("in_loop", False)),
                }
                sev = "warning" if impact_tier == "low" else "error"
                findings.append(
                    _make_finding(
                        kernel_name=kernel_name,
                        category="bank_conflict",
                        opcode=opcode,
                        site_sig=sig,
                        message=msg,
                        source_file=site_src,
                        source_line=site_line,
                        impact_tier=impact_tier,
                        severity=sev,
                        arch=arch,
                        isa=isa,
                        pc=pc,
                        details=details,
                    )
                )
                if pc is not None:
                    site_covered_pcs.add(("bank_conflict", pc))

            # 2. Alignment traps
            if bool(site.get("misaligned")) or site.get("aligned") is False or bool(site.get("alignment_trap")):
                pc_str = f" at pc={pc}" if pc is not None else ""
                req = site.get("required_align") or site.get("access_bytes")
                req_str = f" (required {req}B alignment)" if req else ""
                msg = f"[{kernel_name}] alignment trap on `{opcode}`{pc_str}{req_str}"
                findings.append(
                    _make_finding(
                        kernel_name=kernel_name,
                        category="alignment_trap",
                        opcode=opcode,
                        site_sig=sig,
                        message=msg,
                        source_file=site_src,
                        source_line=site_line,
                        impact_tier=impact_tier,
                        severity="error",
                        arch=arch,
                        isa=isa,
                        pc=pc,
                        details={"access_bytes": site.get("access_bytes")},
                    )
                )
                if pc is not None:
                    site_covered_pcs.add(("alignment_trap", pc))

            # 3. Intra-warp / wavefront write-write races
            if (
                bool(site.get("write_race"))
                or bool(site.get("write_collision"))
                or bool(site.get("write_conflict"))
                or site.get("write_collision_free") is False
            ):
                pc_str = f" at pc={pc}" if pc is not None else ""
                msg = f"[{kernel_name}] intra-warp/wavefront write-write race on `{opcode}`{pc_str}"
                findings.append(
                    _make_finding(
                        kernel_name=kernel_name,
                        category="write_race",
                        opcode=opcode,
                        site_sig=sig,
                        message=msg,
                        source_file=site_src,
                        source_line=site_line,
                        impact_tier=impact_tier,
                        severity="error",
                        arch=arch,
                        isa=isa,
                        pc=pc,
                    )
                )
                if pc is not None:
                    site_covered_pcs.add(("write_race", pc))

            # 4. SMEM / LDS bounds violations (OOB)
            if (
                bool(site.get("bounds_violation"))
                or bool(site.get("oob"))
                or site.get("in_bounds") is False
                or site.get("bounds_ok") is False
            ):
                pc_str = f" at pc={pc}" if pc is not None else ""
                oob_info = site.get("oob_detail") or site.get("bounds_detail") or ""
                extra = f": {oob_info}" if oob_info else ""
                msg = f"[{kernel_name}] SMEM/LDS out-of-bounds access on `{opcode}`{pc_str}{extra}"
                findings.append(
                    _make_finding(
                        kernel_name=kernel_name,
                        category="bounds_violation",
                        opcode=opcode,
                        site_sig=sig,
                        message=msg,
                        source_file=site_src,
                        source_line=site_line,
                        impact_tier=impact_tier,
                        severity="error",
                        arch=arch,
                        isa=isa,
                        pc=pc,
                    )
                )
                if pc is not None:
                    site_covered_pcs.add(("bounds_violation", pc))

            # 5. Uninitialized SMEM / LDS reads
            if (
                bool(site.get("uninit_read"))
                or bool(site.get("uninitialized_read"))
                or site.get("initialized") is False
            ):
                pc_str = f" at pc={pc}" if pc is not None else ""
                msg = f"[{kernel_name}] uninitialized SMEM/LDS read on `{opcode}`{pc_str}"
                findings.append(
                    _make_finding(
                        kernel_name=kernel_name,
                        category="uninit_read",
                        opcode=opcode,
                        site_sig=sig,
                        message=msg,
                        source_file=site_src,
                        source_line=site_line,
                        impact_tier=impact_tier,
                        severity="error",
                        arch=arch,
                        isa=isa,
                        pc=pc,
                    )
                )
                if pc is not None:
                    site_covered_pcs.add(("uninit_read", pc))

    # Helper for kernel-level structured lists (`tmem_errors`, `bounds_violations`, etc.)
    def _ingest_structured_list(items: Any, category: str, default_opcode: str = "") -> int:
        added = 0
        if isinstance(items, str) and items.strip():
            items = [items]
        if not isinstance(items, list):
            return 0
        for item in items:
            if isinstance(item, dict):
                raw_msg = str(item.get("message") or item.get("detail") or item.get("error") or category)
                op = str(item.get("opcode") or _extract_opcode_from_msg(raw_msg) or default_opcode)
                src_f = item.get("source_file") or item.get("file") or kernel_src
                src_l = _to_opt_int(item.get("source_line") if "source_line" in item else item.get("line"))
                tier = item.get("impact_tier") if item.get("impact_tier") not in (None, "") else kernel_tier
                pc_v = _to_opt_int(item.get("pc"))
                if pc_v is None:
                    pc_v = _extract_pc_from_msg(raw_msg)
                sig_v = (
                    _normalize_path(item["source_file"])
                    if isinstance(item.get("source_file"), str) and item["source_file"].strip()
                    else _normalize_error_sig(raw_msg)
                )
            else:
                raw_msg = str(item).strip()
                if not raw_msg:
                    continue
                op = _extract_opcode_from_msg(raw_msg) or default_opcode
                src_f = kernel_src
                src_l = None
                tier = kernel_tier
                pc_v = _extract_pc_from_msg(raw_msg)
                sig_v = _normalize_error_sig(raw_msg)

            dedup_key = (category, _normalize_error_sig(raw_msg))
            if dedup_key in emitted_msgs:
                continue
            emitted_msgs.add(dedup_key)
            if pc_v is not None:
                site_covered_pcs.add((category, pc_v))
            findings.append(
                _make_finding(
                    kernel_name=kernel_name,
                    category=category,
                    opcode=op,
                    site_sig=sig_v,
                    message=f"[{kernel_name}] {raw_msg}",
                    source_file=src_f,
                    source_line=src_l,
                    impact_tier=tier,
                    severity="error",
                    arch=arch,
                    isa=isa,
                    pc=pc_v,
                )
            )
            added += 1
        return added

    # 6. Structured kernel-level TMEM / bounds / uninit / race / alignment fields
    tmem_added = 0
    for fld in ("tmem_errors", "tmem_oobs", "tmem_packing_errors"):
        tmem_added += _ingest_structured_list(kernel.get(fld), "tmem_error", default_opcode="tcgen05")

    for fld in ("bounds_violations", "oob_sites", "smem_oobs", "lds_oobs"):
        _ingest_structured_list(kernel.get(fld), "bounds_violation")
    for fld in ("uninit_reads", "uninitialized_reads"):
        _ingest_structured_list(kernel.get(fld), "uninit_read")
    for fld in ("write_races", "smem_races", "smem_collisions"):
        _ingest_structured_list(kernel.get(fld), "write_race")
    for fld in ("alignment_traps",):
        _ingest_structured_list(kernel.get(fld), "alignment_trap")

    # 7. Kernel `errors` array (arch errors, SMEM/LDS limits, TMEM errors, etc.)
    raw_errors = kernel.get("errors")
    if isinstance(raw_errors, list):
        for err in raw_errors:
            if isinstance(err, dict):
                raw_msg = str(err.get("message") or err.get("error") or "").strip()
                cat = str(err.get("category") or _classify_error_message(raw_msg))
                op = str(err.get("opcode") or _extract_opcode_from_msg(raw_msg))
                src_f = err.get("source_file") or err.get("file") or kernel_src
                src_l = _to_opt_int(err.get("source_line") if "source_line" in err else err.get("line"))
                tier = err.get("impact_tier") if err.get("impact_tier") not in (None, "") else kernel_tier
                pc_v = _to_opt_int(err.get("pc"))
                if pc_v is None:
                    pc_v = _extract_pc_from_msg(raw_msg)
                sig_v = (
                    _normalize_path(err["source_file"])
                    if isinstance(err.get("source_file"), str) and err["source_file"].strip()
                    else _normalize_error_sig(raw_msg)
                )
            else:
                raw_msg = str(err).strip()
                if not raw_msg:
                    continue
                cat = _classify_error_message(raw_msg)
                op = _extract_opcode_from_msg(raw_msg)
                src_f = kernel_src
                src_l = None
                tier = kernel_tier
                pc_v = _extract_pc_from_msg(raw_msg)
                sig_v = _normalize_error_sig(raw_msg)

            if pc_v is not None and (cat, pc_v) in site_covered_pcs:
                continue
            dedup_key = (cat, _normalize_error_sig(raw_msg))
            if dedup_key in emitted_msgs:
                continue
            emitted_msgs.add(dedup_key)
            if cat == "tmem_error":
                tmem_added += 1
            findings.append(
                _make_finding(
                    kernel_name=kernel_name,
                    category=cat,
                    opcode=op,
                    site_sig=sig_v,
                    message=f"[{kernel_name}] {raw_msg}",
                    source_file=src_f,
                    source_line=src_l,
                    impact_tier=tier,
                    severity="error",
                    arch=arch,
                    isa=isa,
                    pc=pc_v,
                )
            )

    # Boolean TMEM failure flags when no explicit TMEM error string was already emitted
    if kernel.get("tmem_bounds_ok") is False and tmem_added == 0:
        findings.append(
            _make_finding(
                kernel_name=kernel_name,
                category="tmem_error",
                opcode="tcgen05",
                site_sig="tmem_bounds_ok=false",
                message=f"[{kernel_name}] TMEM bounds check failed (tmem_bounds_ok=false)",
                source_file=kernel_src,
                source_line=None,
                impact_tier=kernel_tier,
                severity="error",
                arch=arch,
                isa=isa,
                pc=None,
            )
        )
        tmem_added += 1
    if kernel.get("tmem_packing_ok") is False and tmem_added == 0:
        findings.append(
            _make_finding(
                kernel_name=kernel_name,
                category="tmem_error",
                opcode="tcgen05",
                site_sig="tmem_packing_ok=false",
                message=f"[{kernel_name}] TMEM packing check failed (tmem_packing_ok=false)",
                source_file=kernel_src,
                source_line=None,
                impact_tier=kernel_tier,
                severity="error",
                arch=arch,
                isa=isa,
                pc=None,
            )
        )

    return findings


def extract_findings(report: Union[Dict[str, Any], List[Any], None]) -> List[Dict[str, Any]]:
    """
    Extract canonical finding records from any TileCert JSON report shape:
      - `tilecert-lean audit-ptx --json` / `audit-amdgpu --json` envelope (`{"kernels": [...]}`)
      - `tilecert check --json` list of kernel dicts
      - Multi-file list of wrapped reports
      - Canonical baseline envelope (`{"schema_version": 1, "findings": [...]}`)
      - Single kernel dict
    """
    if report is None:
        return []

    if isinstance(report, list):
        out: List[Dict[str, Any]] = []
        for item in report:
            out.extend(extract_findings(item))
        return out

    if not isinstance(report, dict):
        return []

    # Canonical baseline envelope
    if isinstance(report.get("findings"), list) and "kernels" not in report:
        return [
            _normalize_existing_finding(f)
            for f in report["findings"]
            if isinstance(f, dict)
        ]

    # Multi-report wrapper
    if isinstance(report.get("reports"), list):
        return extract_findings(report["reports"])

    # Standard `tilecert-lean` output: {"verifier": "tilecert-lean", "isa": "...", "kernels": [...]}
    if isinstance(report.get("kernels"), list):
        isa = report.get("isa")
        src = report.get("source") or report.get("source_file")
        out = []
        for k in report["kernels"]:
            if isinstance(k, dict):
                out.extend(_extract_kernel_findings(k, default_isa=isa, default_source=src))
        return out

    # Pre-extracted single finding dict
    if "category" in report and "kernel_name" in report and "key" in report:
        return [_normalize_existing_finding(report)]

    # Single kernel record dict
    if any(
        fld in report
        for fld in (
            "smem_site_reports",
            "lds_site_reports",
            "sites",
            "errors",
            "tmem_errors",
            "tmem_bounds_ok",
            "tmem_packing_ok",
            "bounds_violations",
            "uninit_reads",
            "write_races",
            "alignment_traps",
            "name",
        )
    ):
        return _extract_kernel_findings(report)

    return []


def _finding_key_of(finding: Dict[str, Any]) -> FindingKey:
    raw = finding.get("key")
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return FindingKey(str(raw[0]), str(raw[1]), str(raw[2]), str(raw[3]))
    return FindingKey(
        str(finding.get("kernel_name", "")),
        str(finding.get("category", "kernel_error")),
        str(finding.get("opcode", "")),
        str(finding.get("site_sig", "")),
    )


def _loc_sig(finding: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    return (_to_opt_int(finding.get("source_line")), _to_opt_int(finding.get("pc")))


def diff_against_baseline(
    current_report: Union[Dict[str, Any], List[Any], None],
    baseline_report: Union[Dict[str, Any], List[Any], None],
) -> Dict[str, Any]:
    """
    Compare `current_report` against `baseline_report` using stable `FindingKey`
    multiset matching (insensitive to line-number / PC shifts).

    Returns:
      {
        "new_findings": [...],
        "resolved_findings": [...],
        "unchanged_count": int,
        "passed": bool,  # True iff len(new_findings) == 0
      }
    """
    cur_findings = extract_findings(current_report)
    base_findings = extract_findings(baseline_report)

    cur_by_key: Dict[FindingKey, List[Dict[str, Any]]] = defaultdict(list)
    base_by_key: Dict[FindingKey, List[Dict[str, Any]]] = defaultdict(list)

    for f in cur_findings:
        cur_by_key[_finding_key_of(f)].append(f)
    for f in base_findings:
        base_by_key[_finding_key_of(f)].append(f)

    new_findings: List[Dict[str, Any]] = []
    resolved_findings: List[Dict[str, Any]] = []
    unchanged_count = 0

    all_keys = sorted(set(cur_by_key.keys()) | set(base_by_key.keys()))
    for key in all_keys:
        cur_list = list(cur_by_key.get(key, []))
        base_list = list(base_by_key.get(key, []))

        # Pass 1: pair findings whose exact (source_line, pc) stayed identical
        base_by_loc: Dict[Tuple[Optional[int], Optional[int]], List[int]] = defaultdict(list)
        for bi, bf in enumerate(base_list):
            base_by_loc[_loc_sig(bf)].append(bi)

        matched_cur: set[int] = set()
        matched_base: set[int] = set()
        for ci, cf in enumerate(cur_list):
            loc = _loc_sig(cf)
            if base_by_loc[loc]:
                bi = base_by_loc[loc].pop(0)
                matched_cur.add(ci)
                matched_base.add(bi)
                unchanged_count += 1

        rem_cur = [cf for ci, cf in enumerate(cur_list) if ci not in matched_cur]
        rem_base = [bf for bi, bf in enumerate(base_list) if bi not in matched_base]

        # Pass 2: pair remaining findings with the same stable FindingKey
        # (absorbs line-number / PC shifts without causing false churn)
        shifted_common = min(len(rem_cur), len(rem_base))
        unchanged_count += shifted_common
        if len(rem_cur) > shifted_common:
            new_findings.extend(rem_cur[shifted_common:])
        if len(rem_base) > shifted_common:
            resolved_findings.extend(rem_base[shifted_common:])

    return {
        "new_findings": new_findings,
        "resolved_findings": resolved_findings,
        "unchanged_count": unchanged_count,
        "passed": len(new_findings) == 0,
    }


def write_baseline(
    report: Union[Dict[str, Any], List[Any]],
    path: Union[str, os.PathLike[str]],
) -> Dict[str, Any]:
    """Extract canonical findings from `report` and write a baseline JSON file."""
    findings = extract_findings(report)
    payload: Dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "tool": "tilecert",
        "findings": findings,
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return payload


def load_baseline(path: Union[str, os.PathLike[str]]) -> Union[Dict[str, Any], List[Any]]:
    """Load a TileCert baseline (or raw audit report) JSON file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def findings_to_sarif(
    findings: Iterable[Dict[str, Any]],
    tool_version: str = DEFAULT_TOOL_VERSION,
) -> Dict[str, Any]:
    """
    Convert extracted findings into a valid SARIF 2.1.0 log suitable for
    GitHub Code Scanning (`github/codeql-action/upload-sarif@v3`).
    """
    results: List[Dict[str, Any]] = []
    for raw in findings:
        f = _normalize_existing_finding(raw)
        cat = f["category"]
        rule = CATEGORY_RULES.get(cat, CATEGORY_RULES["kernel_error"])
        level = f.get("severity") or rule["default_level"]
        if level not in ("error", "warning", "note", "none"):
            level = "error"

        uri = f.get("source_file") or f.get("kernel_name") or "unknown"
        phys_loc: Dict[str, Any] = {
            "artifactLocation": {"uri": uri},
        }
        src_line = f.get("source_line")
        if isinstance(src_line, int) and src_line >= 1:
            phys_loc["region"] = {"startLine": src_line}

        props: Dict[str, Any] = {
            "kernel": f["kernel_name"],
            "category": cat,
        }
        if f.get("opcode"):
            props["opcode"] = f["opcode"]
        if f.get("impact_tier"):
            props["impactTier"] = f["impact_tier"]
        if f.get("arch"):
            props["arch"] = f["arch"]
        if f.get("pc") is not None:
            props["pc"] = f["pc"]

        result_obj: Dict[str, Any] = {
            "ruleId": rule["id"],
            "level": level,
            "message": {"text": f["message"] or f"[{f['kernel_name']}] {rule['short']}"},
            "locations": [{"physicalLocation": phys_loc}],
            "partialFingerprints": {
                "tilecert/findingKey/v1": f["fingerprint"],
            },
            "properties": props,
        }
        results.append(result_obj)

    rules_list = [
        {
            "id": meta["id"],
            "name": meta["name"],
            "shortDescription": {"text": meta["short"]},
            "defaultConfiguration": {"level": meta["default_level"]},
        }
        for meta in CATEGORY_RULES.values()
    ]

    return {
        "version": "2.1.0",
        "$schema": SARIF_SCHEMA_URL,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "TileCert",
                        "version": tool_version,
                        "informationUri": TILECERT_INFO_URI,
                        "rules": rules_list,
                    }
                },
                "results": results,
            }
        ],
    }


def _load_json_inputs(paths: Sequence[str]) -> Union[Dict[str, Any], List[Any]]:
    if len(paths) == 1:
        with Path(paths[0]).open("r", encoding="utf-8") as fh:
            return json.load(fh)
    merged: List[Any] = []
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as fh:
            merged.append(json.load(fh))
    return merged


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tilecert.baseline",
        description="Diff TileCert audit JSON reports against a baseline and emit SARIF 2.1.0.",
    )
    parser.add_argument(
        "--current",
        nargs="+",
        required=True,
        help="Path(s) to current TileCert audit JSON report(s)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional path to baseline JSON file for diff-only gating",
    )
    parser.add_argument(
        "--sarif",
        default=None,
        help="Optional output path for SARIF 2.1.0 report of new findings",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional output path for diff summary JSON",
    )
    parser.add_argument(
        "--write-baseline",
        default=None,
        help="Write canonical baseline JSON from --current to this path and exit 0",
    )
    parser.add_argument(
        "--tool-version",
        default=DEFAULT_TOOL_VERSION,
        help=f"Tool version embedded in SARIF output (default: {DEFAULT_TOOL_VERSION})",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress human-readable stdout summary",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    for p in args.current:
        if not os.path.isfile(p):
            print(f"ERROR: current report not found: {p}", file=sys.stderr)
            return 2

    current_data = _load_json_inputs(args.current)

    if args.write_baseline:
        payload = write_baseline(current_data, args.write_baseline)
        if not args.quiet:
            print(f"Wrote TileCert baseline ({len(payload['findings'])} finding(s)) to {args.write_baseline}")
        return 0

    baseline_data: Union[Dict[str, Any], List[Any]] = {"findings": []}
    if args.baseline:
        if not os.path.isfile(args.baseline):
            print(f"ERROR: baseline report not found: {args.baseline}", file=sys.stderr)
            return 2
        baseline_data = load_baseline(args.baseline)

    diff = diff_against_baseline(current_data, baseline_data)

    if args.sarif:
        sarif_doc = findings_to_sarif(diff["new_findings"], tool_version=args.tool_version)
        sarif_path = Path(args.sarif)
        sarif_path.parent.mkdir(parents=True, exist_ok=True)
        with sarif_path.open("w", encoding="utf-8") as fh:
            json.dump(sarif_doc, fh, indent=2)
            fh.write("\n")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(diff, fh, indent=2)
            fh.write("\n")

    if not args.quiet:
        status = "PASS" if diff["passed"] else "FAIL"
        print(
            f"[TileCert diff] {status}: new={len(diff['new_findings'])} "
            f"resolved={len(diff['resolved_findings'])} unchanged={diff['unchanged_count']}"
        )
        for nf in diff["new_findings"]:
            loc = ""
            if nf.get("source_file"):
                loc = f"{nf['source_file']}:{nf['source_line']}" if nf.get("source_line") else nf["source_file"]
                loc = f" ({loc})"
            tier = f" [tier={nf['impact_tier']}]" if nf.get("impact_tier") else ""
            print(f"  NEW [{nf['category']}]{tier}: {nf['message']}{loc}")

    return 0 if diff["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
