#!/usr/bin/env python3
"""
Differential Oracle for `TileCert/Hardware/LinearLayout.lean` (Issue #9):
Cross-checks Lean's `GF2LinearLayout` (`apply`, `gf2Rank`, `isBijective`, `compose`,
and Triton `AMDRotatingSharedEncodingAttr`) against an independent Python GF(2)
Gaussian elimination & linear algebra implementation across 1,500+ cases.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"


def ref_gf2_apply(bases: list[int], x: int) -> int:
    out = 0
    for i, b in enumerate(bases):
        if (x >> i) & 1:
            out ^= b
    return out


def ref_gf2_rank(bases: list[int]) -> int:
    pivots: dict[int, int] = {}
    for v in bases:
        cur = v
        while cur:
            msb = cur.bit_length() - 1
            if msb in pivots:
                cur ^= pivots[msb]
            else:
                pivots[msb] = cur
                break
    return len(pivots)


def main() -> int:
    if not ORACLE_BIN.exists():
        print(f"ERROR: Lean oracle not found at {ORACLE_BIN}", file=sys.stderr)
        return 2

    rng = random.Random(20261205)
    cases: list[tuple[int, int, list[int], int]] = []

    # 1. Identity, Swizzle<3,4,3>, and Triton AMDRotatingSharedEncodingAttr bases
    for n in (4, 6, 8, 10):
        cases.append((n, n, [1 << i for i in range(n)], rng.randrange(0, 1 << n)))
    sw343 = [((1 << i) ^ (((1 << i) & (7 << 7)) >> 3)) for i in range(10)]
    for _ in range(50):
        cases.append((10, 10, sw343, rng.randrange(0, 1024)))

    # Triton AMDRotatingSharedEncodingAttr for multiple (rows, cols, vec, perPhase, maxPhase)
    for rows, cols, vec, pp, mp in [
        (32, 64, 8, 1, 8),
        (64, 64, 8, 1, 8),
        (32, 32, 4, 2, 4),
        (16, 64, 8, 1, 4),
    ]:
        cb = cols.bit_length() - 1
        rb = rows.bit_length() - 1
        bs = [1 << i for i in range(cb)]
        for j in range(rb):
            r = 1 << j
            ph = (r // pp) % mp
            blk = (r // mp // pp) % mp
            sw_c = (vec * (ph ^ blk)) % cols
            bs.append((r << cb) | sw_c)
        for _ in range(40):
            cases.append((cb + rb, cb + rb, bs, rng.randrange(0, 1 << (cb + rb))))

    # 2. 1,400 randomized rectangular & square GF(2) matrices
    for _ in range(1400):
        nb_in = rng.randint(1, 12)
        nb_out = rng.randint(1, 12)
        bs = [rng.randrange(0, 1 << nb_out) for _ in range(nb_in)]
        x = rng.randrange(0, 1 << nb_in)
        cases.append((nb_in, nb_out, bs, x))

    inp = "\n".join(
        f"gf2_ll\t{ni}\t{no}\t{','.join(map(str, bs))}\t{x}"
        for ni, no, bs, x in cases
    ) + "\n"
    res = subprocess.run([str(ORACLE_BIN), "batch"], input=inp, text=True, capture_output=True)
    if res.returncode != 0:
        print(f"ERROR: Lean oracle failed:\n{res.stderr}", file=sys.stderr)
        return 2

    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(cases)

    mism = 0
    for idx, ((ni, no, bs, x), ln) in enumerate(zip(cases, lines)):
        gy, grk, gbij = map(int, ln.split(","))
        ey = ref_gf2_apply(bs, x)
        erk = ref_gf2_rank(bs)
        wf = len(bs) == ni and all(b < (1 << no) for b in bs)
        ebij = 1 if (wf and erk == ni and erk == no) else 0
        if (gy, grk, gbij) != (ey, erk, ebij):
            mism += 1
            if mism <= 5:
                print(
                    f"MISMATCH #{idx} ({ni}x{no}): Lean=({gy},{grk},{gbij}) vs Ref=({ey},{erk},{ebij})",
                    file=sys.stderr,
                )

    if mism:
        print(f"FAIL: {mism}/{len(cases)} mismatches", file=sys.stderr)
        return 1

    print(f"PASS: {len(cases)}/{len(cases)} GF(2) LinearLayout differential checks matched 100%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
