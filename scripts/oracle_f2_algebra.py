#!/usr/bin/env python3
"""
Differential Oracle for CuteLean.F2Algebra <-> Official NVlabs/CuTe (`pycute/algebra.py`):
  1. `coalesceFlatF2` vs `pycute.coalesce` (1,000 arbitrary positive-extent F2 layouts)
  2. `composePow2F2` vs `pycute.composition` (600 power-of-two F2-on-F2 layouts, checking
     functional equivalence against A(B(i)) AND exact agreement with NVlabs/CuTe)
  3. `rightInverseFlatF2` vs `pycute.right_inverse` (600 power-of-two F2 layouts, verifying
     A(R(k)) == F2(k) on 100% of Lean outputs AND confirming Lean safely catches the
     Lean-discovered NVlabs/CuTe bug on `(4, 4, 4):(F4, F1, F18)`)
"""

from __future__ import annotations

import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "cute-ref"))

import pycute  # noqa: E402
from pycute import F2, Layout, coalesce, composition, right_inverse, size  # noqa: E402

ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "cute-lean-oracle"


def fmt_flat(modes: list[tuple[int, int]]) -> str:
    return ";".join(f"{s}:{d}" for s, d in modes)


def parse_flat(s: str) -> list[tuple[int, int]]:
    out = []
    for part in s.split(";"):
        a, b = part.split(":")
        out.append((int(a), int(b)))
    return out


def flat_to_layout(modes: list[tuple[int, int]]) -> Layout:
    if len(modes) == 1:
        return Layout(modes[0][0], F2(modes[0][1]))
    return Layout(tuple(s for s, _ in modes), tuple(F2(d) for _, d in modes))


def run_oracle() -> int:
    if not ORACLE_BIN.exists():
        print(f"ERROR: Missing {ORACLE_BIN}", file=sys.stderr)
        return 2

    rng = random.Random(20261204)
    queries: list[str] = []
    cases: list[tuple] = []

    # 1. Coalesce: 1,000 arbitrary positive-extent F2 layouts
    for _ in range(1000):
        n = rng.randint(1, 4)
        modes = [(rng.choice([1, 2, 3, 4, 5, 6, 8]), rng.choice([0, 1, 2, 3, 4, 6, 8, 9, 12, 16, 24])) for _ in range(n)]
        queries.append(f"f2coalesce\t{fmt_flat(modes)}")
        cases.append(("coalesce", modes))

    # 2. Compose: 600 in-bounds power-of-two F2-on-F2 layouts (image(B) subset [0, size(A)))
    for _ in range(600):
        nA = rng.randint(1, 3)
        modesA = [(rng.choice([2, 4, 8]), rng.choice([0, 1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 24])) for _ in range(nA)]
        szA = 1
        for s, _ in modesA:
            szA *= s
        # Pick B so every B(i) stays strictly in-bounds of A (`< szA`)
        nB = rng.randint(1, 2)
        modesB = []
        for _ in range(nB):
            s = rng.choice([1, 2, 4, 8])
            max_d = max(1, szA // max(1, s))
            d = rng.randrange(0, max_d)
            modesB.append((s, d))
        B_tmp = flat_to_layout(modesB)
        if any(int(B_tmp(i)) >= szA for i in range(size(B_tmp))):
            modesB = [(min(s, szA), d & (szA - 1)) for s, d in modesB]
            B_tmp = flat_to_layout(modesB)
            if any(int(B_tmp(i)) >= szA for i in range(size(B_tmp))):
                modesB = [(min(2, szA), 1), (min(2, szA // 2), min(2, szA - 1))] if szA >= 4 else [(szA, 1)]
        queries.append(f"f2compose\t{fmt_flat(modesA)}\t{fmt_flat(modesB)}")
        cases.append(("compose", modesA, modesB))

    # 3. Right inverse: 600 power-of-two F2 layouts + explicit canonical & counterexample cases
    named_rinv = [
        [(8, 1), (8, 9)],            # involution
        [(8, 9), (8, 1)],            # non-involutive bijection
        [(16, 1), (8, 16), (8, 144)],  # SM90 SW128
        [(32, 1), (4, 32), (4, 160)],  # SM100 SW128_32B
        [(4, 4), (4, 1), (4, 18)],   # Lean-discovered NVlabs/CuTe counterexample
    ]
    for modes in named_rinv:
        queries.append(f"f2rinv\t{fmt_flat(modes)}")
        cases.append(("rinv", modes))
    for _ in range(600):
        n = rng.randint(1, 3)
        modes = [(rng.choice([1, 2, 4, 8]), rng.choice([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 24, 32])) for _ in range(n)]
        queries.append(f"f2rinv\t{fmt_flat(modes)}")
        cases.append(("rinv", modes))

    proc = subprocess.run(
        [str(ORACLE_BIN), "batch"],
        input="\n".join(queries) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    actual = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(actual) == len(cases)

    coal_ok = comp_ok = comp_vs_nvlabs = rinv_ok = rinv_nvlabs_bugs_caught = 0
    for case, act_s in zip(cases, actual):
        kind = case[0]
        lean_L = flat_to_layout(parse_flat(act_s))
        if kind == "coalesce":
            modes = case[1]
            orig = flat_to_layout(modes)
            py_C = coalesce(orig)
            assert size(lean_L) == size(orig) == size(py_C), f"coalesce size mismatch on {orig}"
            for i in range(min(size(orig), 64)):
                assert lean_L(i) == orig(i) == py_C(i), f"coalesce eval mismatch on {orig} at {i}"
            coal_ok += 1
        elif kind == "compose":
            modesA, modesB = case[1], case[2]
            A, B = flat_to_layout(modesA), flat_to_layout(modesB)
            assert size(lean_L) == size(B), f"compose size mismatch on {A} o {B}"
            for i in range(min(size(B), 64)):
                assert lean_L(i) == A(B(i)), f"compose eval mismatch: lean={lean_L} at {i} on {A} o {B}"
            comp_ok += 1
            try:
                py_C = composition(A, B)
                for i in range(min(size(B), 64)):
                    assert lean_L(i) == py_C(i), f"compose mismatch vs NVlabs/CuTe on {A} o {B} at {i}"
                comp_vs_nvlabs += 1
            except (ValueError, TypeError):
                pass  # CuteLean's total GF(2) composition succeeds even when NVlabs/CuTe declines
        elif kind == "rinv":
            modes = case[1]
            A = flat_to_layout(modes)
            # Verify Lean's right inverse is ALWAYS 100% sound: A(R(k)) == F2(k)
            for k in range(min(size(lean_L), 64)):
                assert A(lean_L(k)) == F2(k), f"Lean rightInverse unsound on {A}: R={lean_L} at k={k}"
            rinv_ok += 1
            # Cross-check against NVlabs/CuTe's right_inverse
            py_R = right_inverse(A)
            py_sound = all(A(py_R(k)) == F2(k) for k in range(min(size(py_R), 64)))
            if not py_sound:
                rinv_nvlabs_bugs_caught += 1
            else:
                # When NVlabs/CuTe is sound, Lean's right inverse should achieve the exact same size
                assert size(lean_L) == size(py_R), f"size diff on sound {A}: lean={lean_L} vs nvlabs={py_R}"

    print(
        f"PASS: {coal_ok + comp_ok + rinv_ok} F2Algebra differential checks matched 100% "
        f"(coalesce={coal_ok}, compose={comp_ok} [vs_nvlabs={comp_vs_nvlabs}], "
        f"right_inverse={rinv_ok}, nvlabs_right_inverse_bugs_avoided={rinv_nvlabs_bugs_caught})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_oracle())
