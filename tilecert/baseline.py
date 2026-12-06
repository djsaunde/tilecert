#!/usr/bin/env python3
"""Diff-only baseline comparison and SARIF 2.1.0 formatter for TileCert audit reports."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

BASELINE_SCHEMA_VERSION = 1
DEFAULT_TOOL_VERSION = "0.1.0"

_RULES: Dict[str, Tuple[str, str, str]] = {
    "bank_conflict":    ("tilecert/bank-conflict",    "warning", "Shared-memory / LDS bank conflict"),
    "bounds_violation": ("tilecert/bounds-violation", "error",   "Shared-memory / LDS out-of-bounds access"),
    "uninit_read":      ("tilecert/uninit-read",      "error",   "Read from uninitialized shared memory / LDS"),
    "alignment_trap":   ("tilecert/alignment-trap",   "error",   "Misaligned shared-memory / LDS vector access"),
    "write_race":       ("tilecert/write-race",       "error",   "Intra-warp / wavefront write-write data race"),
    "tmem_error":       ("tilecert/tmem-error",       "error",   "Blackwell tcgen05 TMEM packing or column-bounds error"),
    "smem_limit":       ("tilecert/smem-limit",       "error",   "Static shared-memory / LDS exceeds hardware capacity"),
    "arch_error":       ("tilecert/arch-error",       "error",   "Instruction unsupported on target GPU architecture"),
    "kernel_error":     ("tilecert/kernel-error",     "error",   "TileCert kernel memory-layout error"),
}


class FindingKey(NamedTuple):
    kernel_name: str
    category: str
    opcode: str
    site_sig: str

    def as_str(self) -> str:
        return f"{self.kernel_name}|{self.category}|{self.opcode}|{self.site_sig}"


def _norm_path(p: Optional[str]) -> Optional[str]:
    if not p:
        return None
    s = p.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s or None


def _to_int(v: Any, default: int = 0) -> int:
    try:
        return int(v) if v is not None and not isinstance(v, bool) else default
    except (TypeError, ValueError):
        return default


def _classify_err(msg: str) -> str:
    low = msg.lower()
    if "tmem" in low or "tcgen05" in low:
        return "tmem_error"
    if "exceeds" in low and any(k in low for k in ("smem", "lds", "shared", "capacity", "limit")):
        return "smem_limit"
    if "unsupported" in low or "requires sm_" in low or "cdna4-only" in low:
        return "arch_error"
    if "uninitialized" in low or "uninit" in low:
        return "uninit_read"
    if "out-of-bounds" in low or "oob" in low or "bounds" in low:
        return "bounds_violation"
    if "misalign" in low or "alignment" in low:
        return "alignment_trap"
    if "write-write" in low or "write race" in low or "write collision" in low:
        return "write_race"
    if "bank conflict" in low:
        return "bank_conflict"
    return "kernel_error"


def _site_sig(site: Dict[str, Any]) -> str:
    sf = _norm_path(site.get("source_file"))
    parts = [sf] if sf else []
    if site.get("sexpr"):
        parts.append(str(site["sexpr"]))
    elif site.get("offset") is not None:
        parts.append(f"off={site['offset']}")
    if site.get("access_bytes"):
        parts.append(f"b={site['access_bytes']}")
    return ":".join(parts) or "site"


def _finding(
    kernel: str,
    category: str,
    opcode: str,
    sig: str,
    msg: str,
    *,
    source_file: Optional[str] = None,
    source_line: Optional[int] = None,
    impact_tier: Optional[str] = None,
    pc: Optional[int] = None,
) -> Dict[str, Any]:
    key = FindingKey(kernel, category, opcode, sig)
    out: Dict[str, Any] = {
        "key": key.as_str(),
        "kernel_name": kernel,
        "category": category,
        "opcode": opcode,
        "site_sig": sig,
        "message": msg,
        "source_file": _norm_path(source_file),
        "source_line": int(source_line) if isinstance(source_line, int) and source_line > 0 else None,
        "impact_tier": impact_tier or None,
    }
    if isinstance(pc, int):
        out["pc"] = pc
    return out


def _extract_kernel(k: Dict[str, Any], default_src: Optional[str]) -> List[Dict[str, Any]]:
    kname = str(k.get("name") or k.get("kernel_name") or "<unknown>")
    src = _norm_path(k.get("source") or default_src)
    out: List[Dict[str, Any]] = []
    emitted_pcs: set[Tuple[str, int]] = set()

    sites = k.get("smem_site_reports") or k.get("lds_site_reports") or k.get("sites") or []
    for s in sites:
        if not isinstance(s, dict):
            continue
        op = str(s.get("opcode") or "")
        sig = _site_sig(s)
        sf = s.get("source_file") or src
        sl = s.get("source_line")
        tier = s.get("impact_tier")
        pc = s.get("pc") if isinstance(s.get("pc"), int) else None

        mw = _to_int(s.get("max_way"), 1)
        stalls = max(
            _to_int(s.get("stall_cycles")),
            _to_int(s.get("extra_wavefronts")),
            _to_int(s.get("excess_wavefronts")),
            _to_int(s.get("excess_stall_cycles")),
        )
        if mw > 1 or stalls > 0 or s.get("bank_conflict_free") is False:
            out.append(_finding(kname, "bank_conflict", op, sig,
                f"[{kname}] {mw}-way bank conflict at `{op}` (stalls={stalls})",
                source_file=sf, source_line=sl, impact_tier=tier, pc=pc))
            if pc is not None:
                emitted_pcs.add(("bank_conflict", pc))

        if s.get("bounds_violation") or s.get("oob") or s.get("in_bounds") is False or s.get("bounds_ok") is False:
            out.append(_finding(kname, "bounds_violation", op, sig,
                f"[{kname}] out-of-bounds memory access at `{op}`",
                source_file=sf, source_line=sl, impact_tier=tier, pc=pc))
            if pc is not None:
                emitted_pcs.add(("bounds_violation", pc))

        if s.get("uninit_read") or s.get("uninitialized_read") or s.get("initialized") is False:
            out.append(_finding(kname, "uninit_read", op, sig,
                f"[{kname}] read from uninitialized memory at `{op}`",
                source_file=sf, source_line=sl, impact_tier=tier, pc=pc))
            if pc is not None:
                emitted_pcs.add(("uninit_read", pc))

        if s.get("misaligned") or s.get("alignment_trap") or s.get("aligned") is False:
            out.append(_finding(kname, "alignment_trap", op, sig,
                f"[{kname}] misaligned vector access at `{op}`",
                source_file=sf, source_line=sl, impact_tier=tier, pc=pc))
            if pc is not None:
                emitted_pcs.add(("alignment_trap", pc))

        if s.get("write_race") or s.get("write_collision") or s.get("write_conflict") or s.get("write_collision_free") is False:
            out.append(_finding(kname, "write_race", op, sig,
                f"[{kname}] intra-warp/wavefront write race at `{op}`",
                source_file=sf, source_line=sl, impact_tier=tier, pc=pc))
            if pc is not None:
                emitted_pcs.add(("write_race", pc))

    if k.get("tmem_bounds_ok") is False:
        out.append(_finding(kname, "tmem_error", "tcgen05", "tmem_bounds",
            f"[{kname}] TMEM column bounds violation", source_file=src))
    if k.get("tmem_packing_ok") is False:
        out.append(_finding(kname, "tmem_error", "tcgen05", "tmem_packing",
            f"[{kname}] TMEM packing mismatch", source_file=src))
    for te in k.get("tmem_errors") or []:
        sig = re.sub(r"\bpc=\d+\b", "pc=*", str(te)).strip()
        out.append(_finding(kname, "tmem_error", "tcgen05", sig, f"[{kname}] {te}", source_file=src))

    for err in k.get("errors") or []:
        msg = str(err)
        cat = _classify_err(msg)
        m_pc = re.search(r"\bpc=(\d+)\b", msg)
        if m_pc and (cat, int(m_pc.group(1))) in emitted_pcs:
            continue
        m_op = re.search(r"`([^`]+)`", msg)
        op = m_op.group(1) if m_op else ""
        sig = re.sub(r"\bpc=\d+\b", "pc=*", msg).strip()
        out.append(_finding(kname, cat, op, sig, f"[{kname}] {msg}", source_file=src))
    return out


def extract_findings(report: Union[Dict[str, Any], List[Any], None]) -> List[Dict[str, Any]]:
    if report is None:
        return []
    if isinstance(report, list):
        out: List[Dict[str, Any]] = []
        for item in report:
            out.extend(extract_findings(item))
        return out
    if not isinstance(report, dict):
        return []
    if isinstance(report.get("findings"), list):
        return [
            _finding(
                str(f.get("kernel_name") or "<unknown>"),
                str(f.get("category") or "kernel_error"),
                str(f.get("opcode") or ""),
                str(f.get("site_sig") or ""),
                str(f.get("message") or ""),
                source_file=f.get("source_file"),
                source_line=f.get("source_line"),
                impact_tier=f.get("impact_tier"),
                pc=f.get("pc"),
            )
            for f in report["findings"] if isinstance(f, dict)
        ]
    if isinstance(report.get("kernels"), list):
        src = report.get("source")
        out = []
        for k in report["kernels"]:
            if isinstance(k, dict):
                out.extend(_extract_kernel(k, src))
        return out
    if "name" in report or "smem_site_reports" in report or "lds_site_reports" in report:
        return _extract_kernel(report, report.get("source"))
    return []


def diff_against_baseline(current_report: Any, baseline_report: Any) -> Dict[str, Any]:
    cur_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    base_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in extract_findings(current_report):
        cur_groups[f["key"]].append(f)
    for f in extract_findings(baseline_report):
        base_groups[f["key"]].append(f)

    new_findings: List[Dict[str, Any]] = []
    resolved_findings: List[Dict[str, Any]] = []
    unchanged = 0
    for key in sorted(set(cur_groups) | set(base_groups)):
        c_list = cur_groups.get(key, [])
        b_list = base_groups.get(key, [])
        matched = min(len(c_list), len(b_list))
        unchanged += matched
        if len(c_list) > matched:
            new_findings.extend(c_list[matched:])
        if len(b_list) > matched:
            resolved_findings.extend(b_list[matched:])
    return {
        "new_findings": new_findings,
        "resolved_findings": resolved_findings,
        "unchanged_count": unchanged,
        "passed": len(new_findings) == 0,
    }


def write_baseline(report: Any, path: Union[str, os.PathLike[str]]) -> Dict[str, Any]:
    doc = {"schema_version": BASELINE_SCHEMA_VERSION, "findings": extract_findings(report)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def load_baseline(path: Union[str, os.PathLike[str]]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def findings_to_sarif(findings: Sequence[Dict[str, Any]], tool_version: str = DEFAULT_TOOL_VERSION) -> Dict[str, Any]:
    rules = [{"id": rid, "shortDescription": {"text": desc}} for rid, _, desc in _RULES.values()]
    results: List[Dict[str, Any]] = []
    for f in findings:
        rid, level, _ = _RULES.get(f.get("category", "kernel_error"), _RULES["kernel_error"])
        phys: Dict[str, Any] = {"artifactLocation": {"uri": f.get("source_file") or f.get("kernel_name") or "unknown"}}
        if isinstance(f.get("source_line"), int) and f["source_line"] > 0:
            phys["region"] = {"startLine": f["source_line"]}
        res: Dict[str, Any] = {
            "ruleId": rid,
            "level": level,
            "message": {"text": f.get("message") or f["key"]},
            "locations": [{"physicalLocation": phys}],
            "partialFingerprints": {"tilecert/findingKey/v1": f["key"]},
        }
        if f.get("impact_tier"):
            res["properties"] = {"impactTier": f["impact_tier"]}
        results.append(res)
    return {
        "version": "2.1.0",
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "runs": [{
            "tool": {"driver": {
                "name": "TileCert",
                "version": tool_version,
                "informationUri": "https://github.com/djsaunde/tilecert",
                "rules": rules,
            }},
            "results": results,
        }],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m tilecert.baseline")
    p.add_argument("--current", nargs="+", required=True, help="Current JSON audit report(s)")
    p.add_argument("--baseline", default=None, help="Baseline JSON report")
    p.add_argument("--sarif", default=None, help="Write SARIF 2.1.0 output for new findings")
    p.add_argument("--json", dest="json_out", default=None, help="Write diff summary JSON")
    p.add_argument("--write-baseline", default=None, help="Write canonical baseline JSON and exit 0")
    p.add_argument("--tool-version", default=DEFAULT_TOOL_VERSION)
    args = p.parse_args(argv)

    cur_data = [load_baseline(fp) for fp in args.current]
    if args.write_baseline:
        doc = write_baseline(cur_data, args.write_baseline)
        print(f"Wrote baseline ({len(doc['findings'])} findings) to {args.write_baseline}")
        return 0

    base_data = load_baseline(args.baseline) if args.baseline else {"findings": []}
    diff = diff_against_baseline(cur_data, base_data)
    if args.sarif:
        sp = Path(args.sarif)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(findings_to_sarif(diff["new_findings"], args.tool_version), indent=2) + "\n", encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if diff["passed"] else "FAIL"
    print(f"BASELINE {status}: new={len(diff['new_findings'])} resolved={len(diff['resolved_findings'])} unchanged={diff['unchanged_count']}")
    return 0 if diff["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
