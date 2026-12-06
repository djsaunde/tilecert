#!/usr/bin/env python3
"""
Differential Oracle for TileCert Hardware Models:
  1. CoalesceModel (32-byte L1TEX/L2 sector counter across b8/b16/b32/b64/b128)
  2. DescriptorModel (SM90 wgmma/TMA & SM100 tcgen05/TMA shared-memory descriptors)

Independently implements byte-level 32B sector enumeration and hardware descriptor
validation rules in Python and cross-checks 2,000+ randomized & structured cases
against the compiled Lean executable `.lake/build/bin/tilecert-oracle`.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"


def ref_distinct_sectors(bytes_per_lane: int, addrs: list[int]) -> int:
    """Independent byte-by-byte 32-byte sector counter."""
    assert len(addrs) == 32
    sectors: set[int] = set()
    for a in addrs:
        for b in range(bytes_per_lane):
            sectors.add((a + b) // 32)
    return len(sectors)


TMA_MODES = {
    "disable":  ((0, 4, 3), 16,  {"sm90", "sm100", "sm103", "sm120"}),
    "b32":      ((1, 4, 3), 32,  {"sm90", "sm100", "sm103", "sm120"}),
    "b64":      ((2, 4, 3), 64,  {"sm90", "sm100", "sm103", "sm120"}),
    "b128_16B": ((3, 4, 3), 128, {"sm90", "sm100", "sm103", "sm120"}),
    "b128_32B": ((2, 5, 2), 128, {"sm100", "sm103", "sm120"}),
    "b128_64B": ((1, 6, 1), 128, {"sm100", "sm103", "sm120"}),
}


def ref_valid_descriptor(
    arch: str,
    mode: str,
    b: int,
    m: int,
    s: int,
    base: int,
    lbo: int,
    sbo: int,
    elem: int,
    row: int,
) -> bool:
    """Independent SM90/SM100 shared-memory descriptor validator."""
    if abs(s) < b:
        return False
    expected_sw, period, allowed_archs = TMA_MODES[mode]
    if arch not in allowed_archs:
        return False
    if (b, m, s) != expected_sw:
        return False
    max_align = 1 << m
    if base % max_align != 0 or base % 16 != 0:
        return False
    if lbo % 16 != 0:
        return False
    if sbo % 16 != 0 or sbo == 0:
        return False
    if row == 0 or row % max_align != 0 or row % period != 0:
        return False
    return True


def build_coalesce_cases(rng: random.Random) -> list[tuple[int, list[int]]]:
    cases: list[tuple[int, list[int]]] = []
    # Structured cases across b8..b128
    for w in (1, 2, 4, 8, 16):
        # Contiguous aligned
        cases.append((w, [l * w for l in range(32)]))
        # Contiguous with 32B-aligned offset
        cases.append((w, [4096 + l * w for l in range(32)]))
        # Misaligned by +4, +16, +1
        for shift in (1, 4, 12, 16, 28):
            cases.append((w, [shift + l * w for l in range(32)]))
        # Broadcast (all lanes same address)
        cases.append((w, [64 for _ in range(32)]))
        cases.append((w, [31 for _ in range(32)]))  # straddles sector boundary for w >= 2
        # Strided column access
        for stride in (4, 8, 16, 32, 64, 128, 256):
            cases.append((w, [l * stride for l in range(32)]))
        # Reversed warp
        cases.append((w, [(31 - l) * w for l in range(32)]))
        # Permuted warp (XOR lane)
        cases.append((w, [(l ^ 0x15) * w for l in range(32)]))
    # 1,500 randomized cases (structured + wild)
    for _ in range(1500):
        w = rng.choice([0, 1, 2, 4, 8, 16, 32])
        kind = rng.randrange(5)
        if kind == 0:
            base = rng.randrange(0, 100000)
            stride = rng.choice([0, 1, 2, 4, 8, 16, 32, 64, 128, 132])
            addrs = [base + l * stride for l in range(32)]
        elif kind == 1:
            base = rng.randrange(0, 10000)
            addrs = [base + rng.randrange(0, 256) for _ in range(32)]
        elif kind == 2:
            # 2D tile warp access
            row_stride = rng.choice([16, 32, 64, 96, 128, 256])
            cols = rng.choice([2, 4, 8, 16])
            base = rng.randrange(0, 4096)
            addrs = [base + (l // cols) * row_stride + (l % cols) * w for l in range(32)]
        elif kind == 3:
            # Random addresses over wide 16-bit space
            addrs = [rng.randrange(0, 65536) for _ in range(32)]
        else:
            # Sub-warp duplicates / broadcasts
            pool = [rng.randrange(0, 1024) for _ in range(rng.choice([1, 2, 4, 8]))]
            addrs = [rng.choice(pool) for _ in range(32)]
        cases.append((w, addrs))
    return cases


def build_descriptor_cases(rng: random.Random) -> list[tuple]:
    cases: list[tuple] = []
    archs = ["sm80", "sm86", "sm89", "sm90", "sm100", "sm103", "sm120"]
    modes = list(TMA_MODES.keys())
    # Exhaustive structured valid + single-fault mutants for every (arch, mode)
    for arch in archs:
        for mode in modes:
            (b, m, s), period, _ = TMA_MODES[mode]
            # Canonical valid (if arch supports mode)
            cases.append((arch, mode, b, m, s, 0, 128, 1024, 2, period))
            cases.append((arch, mode, b, m, s, 1024, 0, 512, 2, period * 2))
            cases.append((arch, mode, b, m, s, 4096, 256, 2048, 1, period * 4))
            # Mutate each constraint individually
            cases.append((arch, mode, b, m, s, 8, 128, 1024, 2, period))      # bad base % 16
            cases.append((arch, mode, b, m, s, 16, 128, 1024, 2, period))     # bad base % maxAlignment (for 32B/64B)
            cases.append((arch, mode, b, m, s, 32, 128, 1024, 2, period))     # bad base % 64 (for 64B)
            cases.append((arch, mode, b, m, s, 0, 8, 1024, 2, period))        # bad lbo % 16
            cases.append((arch, mode, b, m, s, 0, 128, 0, 2, period))         # zero sbo
            cases.append((arch, mode, b, m, s, 0, 128, 24, 2, period))        # bad sbo % 16
            cases.append((arch, mode, b, m, s, 0, 128, 1024, 2, 0))           # zero row
            cases.append((arch, mode, b, m, s, 0, 128, 1024, 2, 16))          # bad row % period (for >16)
            cases.append((arch, mode, b, m, s, 0, 128, 1024, 2, 96))          # non-multiple of 128
            cases.append((arch, mode, 3, 4, 2, 0, 128, 1024, 2, period))      # invalid swizzle |S| < B
            cases.append((arch, mode, 2, 4, 3, 0, 128, 1024, 2, period))      # mismatched swizzle

    # 500 randomized descriptor cases
    for _ in range(500):
        arch = rng.choice(archs)
        mode = rng.choice(modes)
        (eb, em, es), period, _ = TMA_MODES[mode]
        if rng.random() < 0.7:
            b, m, s = eb, em, es
        else:
            b = rng.randrange(0, 5)
            m = rng.randrange(0, 7)
            s = rng.randrange(-4, 5)
        base = rng.choice([0, 8, 16, 32, 64, 128, 512, 1024, rng.randrange(0, 4096)])
        lbo = rng.choice([0, 8, 16, 64, 128, 256, rng.randrange(0, 512)])
        sbo = rng.choice([0, 8, 16, 128, 512, 1024, rng.randrange(0, 2048)])
        elem = rng.choice([1, 2, 4])
        row = rng.choice([0, 16, 32, 48, 64, 96, 128, 256, 384, rng.randrange(0, 512)])
        cases.append((arch, mode, b, m, s, base, lbo, sbo, elem, row))
    return cases


def main() -> int:
    if not ORACLE_BIN.exists():
        print(f"ERROR: Lean oracle binary not found at {ORACLE_BIN}. Run `lake build` first.", file=sys.stderr)
        return 2

    rng = random.Random(20260412)
    coalesce_cases = build_coalesce_cases(rng)
    desc_cases = build_descriptor_cases(rng)

    lines: list[str] = []
    expected: list[tuple[str, str]] = []

    for w, addrs in coalesce_cases:
        addr_csv = ",".join(str(a) for a in addrs)
        lines.append(f"coalescecheck\t{w}\t{addr_csv}")
        expected.append(("coalesce", str(ref_distinct_sectors(w, addrs))))

    for arch, mode, b, m, s, base, lbo, sbo, elem, row in desc_cases:
        lines.append(f"desccheck\t{arch}\t{mode}\t{b}\t{m}\t{s}\t{base}\t{lbo}\t{sbo}\t{elem}\t{row}")
        expected.append(("desc", "1" if ref_valid_descriptor(arch, mode, b, m, s, base, lbo, sbo, elem, row) else "0"))

    proc = subprocess.run(
        [str(ORACLE_BIN), "batch"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"ERROR: tilecert-oracle failed (rc={proc.returncode}):\n{proc.stderr}", file=sys.stderr)
        return 1

    actual = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if len(actual) != len(expected):
        print(f"ERROR: output length mismatch: got {len(actual)}, expected {len(expected)}", file=sys.stderr)
        return 1

    mismatches = 0
    for i, ((kind, exp), act) in enumerate(zip(expected, actual)):
        if act != exp:
            mismatches += 1
            if mismatches <= 10:
                print(f"MISMATCH #{mismatches} [{kind}] line {i}: cmd={lines[i]} expected={exp} got={act}", file=sys.stderr)

    if mismatches:
        print(f"FAIL: {mismatches} mismatches out of {len(expected)} checks.", file=sys.stderr)
        return 1

    print(
        f"PASS: {len(expected)}/{len(expected)} hardware-model differential checks matched "
        f"({len(coalesce_cases)} CoalesceModel + {len(desc_cases)} DescriptorModel)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
