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

from tilecert import __version__

BASELINE_SCHEMA_VERSION = 1
DEFAULT_TOOL_VERSION = __version__

_RULES: Dict[str, Tuple[str, str, str]] = {
    "bank_conflict":            ("tilecert/bank-conflict",            "warning", "Shared-memory / LDS bank conflict"),
    "parametric_bank_conflict": ("tilecert/parametric-bank-conflict", "warning", "Parametric shared-memory / LDS bank conflict across symbolic parameter values"),
    "parametric_grid_failure":  ("tilecert/parametric-grid-failure",  "error",   "Parametric swizzle grid verification failure"),
    "bounds_violation":         ("tilecert/bounds-violation",         "error",   "Shared-memory / LDS out-of-bounds access"),
    "uninit_read":              ("tilecert/uninit-read",              "error",   "Read from uninitialized shared memory / LDS"),
    "alignment_trap":           ("tilecert/alignment-trap",           "error",   "Misaligned shared-memory / LDS vector access"),
    "write_race":               ("tilecert/write-race",               "error",   "Intra-warp / wavefront write-write data race"),
    "tmem_error":               ("tilecert/tmem-error",               "error",   "Blackwell tcgen05 TMEM packing or column-bounds error"),
    "invalid_swizzle":          ("tilecert/invalid-swizzle",          "error",   "Invalid shared-memory swizzle or layout encoding"),
    "smem_limit":               ("tilecert/smem-limit",               "error",   "Static shared-memory / LDS exceeds hardware capacity"),
    "arch_error":               ("tilecert/arch-error",               "error",   "Instruction unsupported on target GPU architecture"),
    "kernel_error":             ("tilecert/kernel-error",             "error",   "TileCert kernel memory-layout error"),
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


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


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
        "source_line": int(source_line) if _is_int(source_line) and source_line > 0 else None,
        "impact_tier": impact_tier or None,
    }
    if _is_int(pc):
        out["pc"] = pc
    return out


def _extract_kernel(
    k: Dict[str, Any],
    default_src: Optional[str],
    *,
    hot_only: bool = False,
    fixes_by_site: Optional[Dict[Tuple[str, Optional[int], str], str]] = None,
) -> List[Dict[str, Any]]:
    kname = str(k.get("name") or k.get("kernel_name") or "<unknown>")
    src = _norm_path(k.get("source") or default_src)
    out: List[Dict[str, Any]] = []
    emitted_pcs: set[Tuple[str, int]] = set()
    fixes_map = fixes_by_site or {}

    sites = k.get("smem_site_reports") or k.get("lds_site_reports") or k.get("sites") or []
    for s in sites:
        if not isinstance(s, dict):
            continue
        op = str(s.get("opcode") or "")
        sig = _site_sig(s)
        sf = s.get("source_file") or src
        sl = s.get("source_line")
        tier = s.get("impact_tier")
        pc = s.get("pc") if _is_int(s.get("pc")) else None

        mw = _to_int(s.get("max_way"), 1)
        stalls = max(
            _to_int(s.get("stall_cycles")),
            _to_int(s.get("extra_wavefronts")),
            _to_int(s.get("excess_wavefronts")),
            _to_int(s.get("excess_stall_cycles")),
        )
        if (mw > 1 or stalls > 0 or s.get("bank_conflict_free") is False) and tier != "likely-ptxas-fused":
            if not (hot_only and s.get("in_loop") is False):
                fix_txt = fixes_map.get((kname, pc, op)) if pc is not None else fixes_map.get((kname, None, op))
                fix_sfx = f" | suggested fix: {fix_txt}" if fix_txt else ""
                out.append(_finding(kname, "bank_conflict", op, sig,
                    f"[{kname}] {mw}-way bank conflict at `{op}` (stalls={stalls}){fix_sfx}",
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

    for ps in k.get("parametric_sites") or []:
        if not isinstance(ps, dict):
            continue
        if (
            ps.get("verdict") == "ALWAYS_CONFLICT"
            and ps.get("periodicity_proved", True)
            and ps.get("kind") != "atomic"
        ):
            if hot_only and ps.get("in_loop") is False:
                continue
            op = str(ps.get("opcode") or "")
            p_lbl = str(ps.get("param_name") or "param")
            if ps.get("param2_name"):
                p_lbl = f"{p_lbl},{ps['param2_name']}"
            sf = ps.get("source_file") or src
            sl = ps.get("source_line")
            pc = ps.get("pc") if _is_int(ps.get("pc")) else None
            ww = _to_int(ps.get("worst_way"), 2)
            ab = ps.get("access_bytes")
            sig_parts = [_norm_path(sf)] if _norm_path(sf) else []
            sig_parts.append(f"param={p_lbl}")
            if ab:
                sig_parts.append(f"b={ab}")
            psig = ":".join(sig_parts)
            precond = str(ps.get("precondition") or "ALWAYS_CONFLICT")
            out.append(_finding(
                kname,
                "parametric_bank_conflict",
                op,
                psig,
                f"[{kname}] parametric {ww}-way ALWAYS_CONFLICT at `{op}` (param={p_lbl}, {precond})",
                source_file=sf,
                source_line=sl,
                pc=pc,
            ))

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


def _extract_ttgir(report: Dict[str, Any], default_src: Optional[str]) -> List[Dict[str, Any]]:
    src = _norm_path(report.get("source") or default_src)
    out: List[Dict[str, Any]] = []
    emitted_invalid_encs: set[str] = set()
    emitted_invalid_lines: set[int] = set()
    for a in report.get("shared_allocs") or []:
        if not isinstance(a, dict):
            continue
        kname = str(a.get("kernel") or "<ttgir>")
        enc = str(a.get("encoding_name") or a.get("encoding_kind") or "shared_alloc")
        shape = a.get("shape_per_cta") or a.get("shape") or []
        sig = f"{enc}:shape={shape}"
        ln = a.get("line") if _is_int(a.get("line")) else None
        if a.get("valid") is False:
            out.append(_finding(kname, "invalid_swizzle", enc, sig,
                f"[{kname}] invalid TTGIR shared encoding `{enc}` (shape={shape})",
                source_file=src, source_line=ln))
            emitted_invalid_encs.add(enc)
            if ln is not None:
                emitted_invalid_lines.add(ln)
        elif a.get("bank_conflict_free") is False:
            stalls = _to_int(a.get("stall_metric"))
            out.append(_finding(kname, "bank_conflict", enc, sig,
                f"[{kname}] TTGIR bank conflict on `{enc}` (shape={shape}, stalls={stalls})",
                source_file=src, source_line=ln))
    for t in report.get("tmem_allocs") or []:
        if not isinstance(t, dict):
            continue
        if t.get("valid") is False:
            kname = str(t.get("kernel") or "<ttgir>")
            enc = str(t.get("encoding_name") or "tmem_alloc")
            shape = t.get("shape") or []
            ln = t.get("line") if _is_int(t.get("line")) else None
            out.append(_finding(kname, "tmem_error", enc, f"{enc}:shape={shape}",
                f"[{kname}] invalid TTGIR TMEM allocation `{enc}` (shape={shape})",
                source_file=src, source_line=ln))
            emitted_invalid_encs.add(enc)
            if ln is not None:
                emitted_invalid_lines.add(ln)
    for err in report.get("errors") or []:
        msg = str(err)
        m_ln = re.search(r"\bline (\d+)\b", msg)
        if m_ln and int(m_ln.group(1)) in emitted_invalid_lines:
            continue
        if any(enc and enc in msg for enc in emitted_invalid_encs):
            continue
        cat = _classify_err(msg)
        sig = re.sub(r"\bline \d+\b", "line *", msg).strip()
        out.append(_finding("<ttgir>", cat, "ttgir", sig, msg, source_file=src))
    return out


def _index_suggested_fixes(report: Dict[str, Any]) -> Dict[Tuple[str, Optional[int], str], str]:
    fixes: Dict[Tuple[str, Optional[int], str], str] = {}
    for fx in report.get("suggested_fixes") or []:
        if not isinstance(fx, dict):
            continue
        kn = str(fx.get("kernel") or "")
        op = str(fx.get("opcode") or "")
        fix_str = str(fx.get("fix") or "")
        pc = fx.get("pc") if _is_int(fx.get("pc")) else None
        if kn and fix_str:
            fixes[(kn, pc, op)] = fix_str
            fixes.setdefault((kn, None, op), fix_str)
    return fixes


def extract_findings(
    report: Union[Dict[str, Any], List[Any], None],
    *,
    hot_only: bool = False,
) -> List[Dict[str, Any]]:
    if report is None:
        return []
    if isinstance(report, list):
        out: List[Dict[str, Any]] = []
        for item in report:
            out.extend(extract_findings(item, hot_only=hot_only))
        return out
    if not isinstance(report, dict):
        return []
    if isinstance(report.get("files"), list):
        out = []
        for entry in report["files"]:
            if not isinstance(entry, dict):
                continue
            if isinstance(entry.get("report"), dict):
                sub = dict(entry["report"])
                if entry.get("source") and not sub.get("source"):
                    sub["source"] = entry["source"]
                out.extend(extract_findings(sub, hot_only=hot_only))
            else:
                out.extend(extract_findings(entry, hot_only=hot_only))
        return out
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
    if report.get("isa") == "ttgir" or "shared_allocs" in report or "tmem_allocs" in report:
        return _extract_ttgir(report, report.get("source") or report.get("source_file"))
    if "verified" in report and ("mode" in report or "counterexample" in report or "points_checked" in report):
        if report.get("verified") is False:
            src = report.get("source") or report.get("source_file") or "tilecert-grid.json"
            ce = report.get("counterexample")
            if isinstance(ce, dict):
                sig = f"n={ce.get('param_n')}:{ce.get('swizzle')}:row={ce.get('row_bytes')}"
                msg = (
                    f"parametric grid counterexample at param_n={ce.get('param_n')} "
                    f"{ce.get('swizzle')} (row={ce.get('row_bytes')}B): {ce.get('reason')}"
                )
            else:
                msg = str(report.get("error") or "parametric grid verification failed")
                sig = msg.strip()
            return [_finding("<parametric-grid>", "parametric_grid_failure", "swizzle-grid", sig, msg, source_file=src, source_line=1)]
        return []
    if isinstance(report.get("kernels"), list):
        src = report.get("source") or report.get("source_file")
        fixes_map = _index_suggested_fixes(report)
        out = []
        for k in report["kernels"]:
            if isinstance(k, dict):
                out.extend(_extract_kernel(k, src, hot_only=hot_only, fixes_by_site=fixes_map))
        for err in report.get("errors") or []:
            msg = str(err)
            cat = _classify_err(msg)
            out.append(_finding("<file>", cat, "", msg.strip(), msg, source_file=src))
        return out
    if "name" in report or "smem_site_reports" in report or "lds_site_reports" in report:
        return _extract_kernel(report, report.get("source") or report.get("source_file"), hot_only=hot_only, fixes_by_site=_index_suggested_fixes(report))
    return []


def diff_against_baseline(
    current_report: Any,
    baseline_report: Any,
    *,
    hot_only: bool = False,
) -> Dict[str, Any]:
    cur_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    base_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in extract_findings(current_report, hot_only=hot_only):
        cur_groups[f["key"]].append(f)
    for f in extract_findings(baseline_report, hot_only=hot_only):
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


def write_baseline(
    report: Any,
    path: Union[str, os.PathLike[str]],
    *,
    hot_only: bool = False,
) -> Dict[str, Any]:
    doc = {"schema_version": BASELINE_SCHEMA_VERSION, "findings": extract_findings(report, hot_only=hot_only)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def load_baseline(path: Union[str, os.PathLike[str]]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sanitize_sarif_uri(raw: Optional[str]) -> str:
    if not raw:
        return "unknown"
    cleaned = re.sub(r"[<>]", "", str(raw)).strip()
    return cleaned or "unknown"


def findings_to_sarif(findings: Sequence[Dict[str, Any]], tool_version: str = DEFAULT_TOOL_VERSION) -> Dict[str, Any]:
    rules = [
        {"id": rid, "shortDescription": {"text": desc}, "defaultConfiguration": {"level": level}}
        for rid, level, desc in _RULES.values()
    ]
    results: List[Dict[str, Any]] = []
    for f in findings:
        rid, level, _ = _RULES.get(f.get("category", "kernel_error"), _RULES["kernel_error"])
        uri = _sanitize_sarif_uri(f.get("source_file") or f.get("kernel_name"))
        phys: Dict[str, Any] = {"artifactLocation": {"uri": uri}}
        if _is_int(f.get("source_line")) and f["source_line"] > 0:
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
    p.add_argument("--hot-only", action="store_true", help="Only include loop-hot bank conflicts")
    p.add_argument("--tool-version", default=DEFAULT_TOOL_VERSION)
    args = p.parse_args(argv)

    try:
        cur_data = [load_baseline(fp) for fp in args.current]
        if args.write_baseline:
            doc = write_baseline(cur_data, args.write_baseline, hot_only=args.hot_only)
            print(f"Wrote baseline ({len(doc['findings'])} findings) to {args.write_baseline}")
            return 0

        base_data = load_baseline(args.baseline) if args.baseline else {"findings": []}
        diff = diff_against_baseline(cur_data, base_data, hot_only=args.hot_only)
        if args.sarif:
            sp = Path(args.sarif)
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(json.dumps(findings_to_sarif(diff["new_findings"], args.tool_version), indent=2) + "\n", encoding="utf-8")
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    status = "PASS" if diff["passed"] else "FAIL"
    print(f"BASELINE {status}: new={len(diff['new_findings'])} resolved={len(diff['resolved_findings'])} unchanged={diff['unchanged_count']}")
    return 0 if diff["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
