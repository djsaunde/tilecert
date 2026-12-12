#!/usr/bin/env python3
"""Check Lean 4 sources for forbidden constructs (`sorry`, `admit`, `native_decide`,
custom `axiom`) and optionally verify `#print axioms` on every theorem in `TileCert/`.

Used by both `.pre-commit-config.yaml` (fast static check on staged files) and
`.github/workflows/ci.yml` (`--axioms` full kernel axiom audit).
"""

from __future__ import annotations

import argparse
import glob
import re
import subprocess
import sys
from pathlib import Path

STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

_AXIOM_DECL_RE = re.compile(
    r"^\s*(?:(?:@\[[^\]]+\]|private|protected|unsafe|noncomputable|local|scoped)\s+)*axiom\b"
)
_THEOREM_DECL_RE = re.compile(
    r"^\s*(?:(?:@\[[^\]]+\]|protected|noncomputable)\s+)*(?:theorem|lemma)\s+([A-Za-z0-9_.']+)"
)


def strip_lean_comments(txt: str) -> str:
    """Strip Lean 4 line comments (`--`) and arbitrarily nested block comments (`/- ... -/`),
    while preserving newlines and ignoring comment tokens inside string literals."""
    out: list[str] = []
    n = len(txt)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False
    while i < n:
        ch = txt[i]
        nxt = txt[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
        elif block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
        elif in_string:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append('"')
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        else:
            if ch == '"':
                in_string = True
                out.append('"')
                i += 1
            elif ch == "-" and nxt == "-":
                in_line_comment = True
                i += 2
            elif ch == "/" and nxt == "-":
                block_depth = 1
                i += 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def check_files(paths: list[str]) -> tuple[list[str], list[str]]:
    bad: list[str] = []
    decls: list[str] = []
    for p in paths:
        if not Path(p).is_file():
            continue
        txt = Path(p).read_text(encoding="utf-8")
        stripped = strip_lean_comments(txt)
        for idx, ln in enumerate(stripped.splitlines(), 1):
            if re.search(r"\b(sorry|admit|native_decide)\b", ln) or _AXIOM_DECL_RE.match(ln):
                bad.append(f"{p}:{idx}: {ln.strip()}")
        if p.startswith("TileCert/") or Path(p).parts[:1] == ("TileCert",):
            # Stack of (kind, name) where kind in {"ns", "sec"}
            scopes: list[tuple[str, str]] = []
            for ln in stripped.splitlines():
                m_ns = re.match(r"^\s*namespace\s+([A-Za-z0-9_.]+)", ln)
                if m_ns:
                    scopes.append(("ns", m_ns.group(1)))
                    continue
                m_sec = re.match(r"^\s*(section|mutual)(?:\s+([A-Za-z0-9_.]+))?\b", ln)
                if m_sec:
                    scopes.append((m_sec.group(1), m_sec.group(2) or ""))
                    continue
                m_end = re.match(r"^\s*end(?:\s+([A-Za-z0-9_.]+))?\b", ln)
                if m_end and scopes:
                    end_nm = m_end.group(1) or ""
                    if not end_nm:
                        scopes.pop()
                    else:
                        # Pop matching scope (or top if qualified)
                        for si in range(len(scopes) - 1, -1, -1):
                            if scopes[si][1] == end_nm or scopes[si][1].endswith("." + end_nm):
                                del scopes[si]
                                break
                    continue
                m_th = _THEOREM_DECL_RE.match(ln)
                if m_th:
                    ns_parts = [name for kind, name in scopes if kind == "ns" and name]
                    decls.append(".".join(ns_parts + [m_th.group(1)]) if ns_parts else m_th.group(1))
    return bad, decls


def verify_axioms(decls: list[str]) -> tuple[bool, list[str]]:
    lean_src = "import TileCert\n" + "\n".join(f"#print axioms {d}" for d in decls) + "\n"
    res = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        input=lean_src,
        text=True,
        capture_output=True,
    )
    errors: list[str] = []
    if res.returncode != 0:
        errors.append(f"lean exited {res.returncode}: {(res.stderr or res.stdout).strip()[:400]}")
        return False, errors

    checked = 0
    for m in re.finditer(
        r"'([^']+)'\s+(?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)",
        res.stdout,
        flags=re.S,
    ):
        checked += 1
        decl_nm = m.group(1)
        ax_body = m.group(2)
        if ax_body is not None:
            axioms = [a.strip() for a in ax_body.split(",") if a.strip()]
            bad_ax = [a for a in axioms if a not in STD_AXIOMS]
            if bad_ax:
                errors.append(f"{decl_nm}: non-standard axiom(s) {bad_ax}")
    for line in res.stdout.splitlines():
        s = line.strip()
        if "error:" in s or "unknown constant" in s.lower():
            errors.append(s)

    if checked != len(decls):
        errors.append(f"expected {len(decls)} axiom reports, got {checked}")
    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="TileCert Lean 4 hygiene & axiom audit")
    parser.add_argument("files", nargs="*", help="Lean files to check (default: all TileCert sources)")
    parser.add_argument(
        "--axioms",
        action="store_true",
        help="Run `lake env lean --stdin` `#print axioms` across all theorems in TileCert/.",
    )
    args = parser.parse_args()

    paths = args.files or sorted(
        glob.glob("TileCert/**/*.lean", recursive=True) + ["TileCert.lean", "TileCertCLI.lean", "Main.lean"]
    )
    bad, decls = check_files(paths)
    if bad:
        print("FAIL: forbidden Lean constructs found:", file=sys.stderr)
        for item in bad:
            print(f"  {item}", file=sys.stderr)
        return 1

    if args.axioms:
        if not decls:
            print("FAIL: no theorems discovered under TileCert/", file=sys.stderr)
            return 1
        ok, errs = verify_axioms(decls)
        if not ok:
            print("FAIL: axiom verification failed:", file=sys.stderr)
            for err in errs:
                print(f"  {err}", file=sys.stderr)
            return 1
        print(f"PASS: 0 forbidden constructs, {len(decls)} theorems use standard Lean axioms only")
    else:
        print(f"PASS: 0 forbidden constructs across {len(paths)} Lean file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
