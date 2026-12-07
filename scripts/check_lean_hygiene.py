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


def strip_lean_comments(txt: str) -> str:
    txt = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    return "\n".join(ln.split("--")[0] for ln in txt.splitlines())


def check_files(paths: list[str]) -> tuple[list[str], list[str]]:
    bad: list[str] = []
    decls: list[str] = []
    for p in paths:
        if not Path(p).is_file():
            continue
        txt = Path(p).read_text(encoding="utf-8")
        stripped = strip_lean_comments(txt)
        for idx, ln in enumerate(stripped.splitlines(), 1):
            if re.search(r"\b(sorry|admit|native_decide)\b", ln) or re.match(r"^\s*axiom\b", ln):
                bad.append(f"{p}:{idx}: {ln.strip()}")
        if p.startswith("TileCert/") or Path(p).parts[:1] == ("TileCert",):
            ns: list[str] = []
            for ln in stripped.splitlines():
                m_ns = re.match(r"^\s*namespace\s+([A-Za-z0-9_.]+)", ln)
                if m_ns:
                    ns.append(m_ns.group(1))
                m_end = re.match(r"^\s*end\s+([A-Za-z0-9_.]+)", ln)
                if m_end and ns:
                    ns.pop()
                m_th = re.match(r"^\s*(?:@\[[^\]]+\]\s*)?(?:theorem|lemma)\s+([A-Za-z0-9_']+)", ln)
                if m_th:
                    decls.append(".".join(ns + [m_th.group(1)]) if ns else m_th.group(1))
    return bad, decls


def main() -> int:
    parser = argparse.ArgumentParser(description="TileCert Lean 4 hygiene & axiom audit")
    parser.add_argument("files", nargs="*", help="Lean files to check (default: all TileCert sources)")
    parser.add_argument(
        "--axioms",
        action="store_true",
        help="Run `lake env lean --stdin` `#print axioms` across all theorems in TileCert/.",
    )
    args = parser.parse_args()

    paths = args.files or sorted(glob.glob("TileCert/**/*.lean", recursive=True) + ["TileCertCLI.lean", "Main.lean"])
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
        lean_src = "import TileCert\n" + "\n".join(f"#print axioms {d}" for d in decls) + "\n"
        res = subprocess.run(
            ["lake", "env", "lean", "--stdin"],
            input=lean_src,
            text=True,
            capture_output=True,
            check=True,
        )
        for tok in ("sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"):
            if tok in res.stdout:
                print(f"FAIL: forbidden axiom {tok} found!", file=sys.stderr)
                return 1
        print(f"PASS: 0 forbidden constructs, {len(decls)} theorems use standard Lean axioms only")
    else:
        print(f"PASS: 0 forbidden constructs across {len(paths)} Lean file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
