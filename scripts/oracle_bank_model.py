#!/usr/bin/env python3
"""
Differential Oracle for TileCert.Hardware.BankModel.

Independently simulates NVIDIA SM70–SM120 32-bank shared memory (4-byte words,
access-width sub-warp transaction phases, multi-bank footprints, word-level
broadcasts, and exact k-way replay wavefront counts) and cross-checks 2,000+
randomized & hardware-structured warp patterns against Lean's `tilecert-oracle`.
"""

from __future__ import annotations

import pathlib
import random
import subprocess
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "cutlass" / "python"))

try:
    import pycute  # noqa: E402
    _Swizzle = pycute.Swizzle
except ImportError:
    class _Swizzle:
        def __init__(self, B: int, M: int, S: int):
            self.B, self.M, self.S = B, M, S
            self.yyy_msk = ((1 << B) - 1) << (M + max(0, S))
        def __call__(self, x: int) -> int:
            masked = x & self.yyy_msk
            shifted = (masked >> self.S) if self.S >= 0 else (masked << (-self.S))
            return x ^ shifted

ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"

# (num_phases, lanes_per_phase, words_per_lane, align_bytes)
WIDTH_SPEC = {
    "b8":          (1, 32, 1, 1),
    "b16":         (1, 32, 1, 2),
    "b32":         (1, 32, 1, 4),
    "b64":         (2, 16, 2, 8),
    "b128":        (4,  8, 4, 16),
    "b256":        (8,  4, 8, 32),
    "ldmatrix_x1": (1,  8, 4, 16),
    "ldmatrix_x2": (2,  8, 4, 16),
    "ldmatrix_x4": (4,  8, 4, 16),
}


def sim_hardware_banks(width: str, addrs: list[int]) -> tuple[int, int, int]:
    """Independent reference simulator for NVIDIA 32-bank shared memory."""
    num_phases, lanes_per_phase, words_per_lane, _ = WIDTH_SPEC[width]
    max_way = 1
    excess_wavefronts = 0
    for p in range(num_phases):
        bank_to_words: dict[int, set[int]] = defaultdict(set)
        for k in range(lanes_per_phase):
            lane = p * lanes_per_phase + k
            base_word = addrs[lane] // 4
            for j in range(words_per_lane):
                w = base_word + j
                bank_to_words[w % 32].add(w)
        phase_way = max((len(ws) for ws in bank_to_words.values()), default=1)
        max_way = max(max_way, phase_way)
        excess_wavefronts += phase_way - 1
    conflict_free = 1 if max_way == 1 else 0
    return (conflict_free, max_way, excess_wavefronts)


def sim_hardware_banks_masked(width: str, kind: str, mask: int, addrs: list[int]) -> tuple[int, int, int]:
    """Silicon-validated reference simulator (H100 sm_90a & B200 sm_100a NCU):
    counts distinct 32-bit words per bank for both loads and stores under 32-bit mask."""
    _ = kind
    num_phases, lanes_per_phase, words_per_lane, _ = WIDTH_SPEC[width]
    max_way = 1
    excess_wavefronts = 0
    for p in range(num_phases):
        bank_to_words: dict[int, set[int]] = defaultdict(set)
        for k in range(lanes_per_phase):
            lane = p * lanes_per_phase + k
            if not ((mask >> lane) & 1):
                continue
            base_word = addrs[lane] // 4
            for j in range(words_per_lane):
                w = base_word + j
                bank_to_words[w % 32].add(w)
        phase_way = max((len(ws) for ws in bank_to_words.values()), default=1)
        max_way = max(max_way, phase_way)
        excess_wavefronts += phase_way - 1
    conflict_free = 1 if max_way == 1 else 0
    return (conflict_free, max_way, excess_wavefronts)
def run_bank_oracle(num_random: int = 2000, seed: int = 20261205) -> None:
    if not ORACLE_BIN.exists():
        raise SystemExit(f"Missing Lean oracle binary: {ORACLE_BIN}. Run `LEAN_NUM_THREADS=4 lake build` first.")

    rng = random.Random(seed)
    queries: list[str] = []
    expected: list[str] = []
    meta: list[str] = []

    def add_case(desc: str, width: str, addrs: list[int]) -> None:
        assert len(addrs) == 32
        cf, mw, ex = sim_hardware_banks(width, addrs)
        queries.append(f"bankcheck\t{width}\t" + ",".join(str(a) for a in addrs))
        expected.append(f"{cf},{mw},{ex}")
        meta.append(f"{desc} [{width}]")

    # 1. Structured real-world GPU patterns (positive + negative)
    # Contiguous vectorized loads
    add_case("contig_b32", "b32", [l * 4 for l in range(32)])
    add_case("contig_b64", "b64", [l * 8 for l in range(32)])
    add_case("contig_b128", "b128", [l * 16 for l in range(32)])
    # Sub-word b16 broadcast & uniform broadcast
    add_case("b16_subword_broadcast", "b16", [(l // 2) * 4 + (l % 2) * 2 for l in range(32)])
    add_case("b32_uniform_broadcast", "b32", [16 for _ in range(32)])
    # Padded vs unpadded 32x32 FP32 transpose
    add_case("transpose_padded_132B", "b32", [l * 132 for l in range(32)])
    add_case("transpose_unpadded_128B", "b32", [l * 128 for l in range(32)])
    # Hopper SM90 SW128 vs SW64 vs SW0 (all columns)
    sw128 = _Swizzle(3, 4, 3)
    sw64 = _Swizzle(2, 4, 3)
    sw0 = _Swizzle(0, 4, 3)
    sw100_32b = _Swizzle(2, 5, 2)
    for col in range(8):
        add_case(f"SM90_SW128_col{col}", "ldmatrix_x4", [sw128((l % 8) * 128 + col * 16) for l in range(32)])
        add_case(f"SM90_SW64_on_128B_col{col}", "ldmatrix_x4", [sw64((l % 8) * 128 + col * 16) for l in range(32)])
        add_case(f"SM90_SW0_on_128B_col{col}", "ldmatrix_x4", [sw0((l % 8) * 128 + col * 16) for l in range(32)])
    for col in range(4):
        add_case(
            f"SM100_SW128_32B_col{col}",
            "ldmatrix_x4",
            [sw100_32b(((l % 8) // 2) * 128 + col * 32 + (l % 2) * 16) for l in range(32)],
        )

    # 2. Randomized fuzzing across all 8 AccessWidth modes (strided, broadcast, swizzled, adversarial)
    widths = list(WIDTH_SPEC.keys())
    for i in range(num_random):
        w = rng.choice(widths)
        _, _, _, align = WIDTH_SPEC[w]
        mode = rng.choice(["strided", "random_aligned", "broadcast_mix", "swizzled_strided"])
        if mode == "strided":
            base = rng.randrange(0, 2048, align)
            stride = rng.choice([0, 1, 2, 4, 8, 12, 16, 32, 64, 128, 132, 256])
            addrs = [base + l * stride for l in range(32)]
        elif mode == "random_aligned":
            addrs = [rng.randrange(0, 1024, align) for _ in range(32)]
        elif mode == "broadcast_mix":
            pool = [rng.randrange(0, 512, align) for _ in range(rng.randint(1, 16))]
            addrs = [rng.choice(pool) for _ in range(32)]
        else:
            B = rng.randint(0, 3)
            M = rng.randint(2, 5)
            S = rng.randint(max(1, B), B + 3)
            sw = _Swizzle(B, M, S)
            stride = rng.choice([4, 8, 16, 32, 64, 128])
            col_off = rng.choice([0, 4, 8, 16, 32, 48])
            addrs = [sw((l % 8) * stride + col_off) for l in range(32)]
        add_case(f"rand_{i}_{mode}", w, addrs)

    # 3. Silicon-validated masked load & store checks (`bankcheck_masked`)
    full32 = (1 << 32) - 1
    def add_masked(desc: str, width: str, kind: str, mask: int, addrs: list[int]) -> None:
        cf, mw, ex = sim_hardware_banks_masked(width, kind, mask, addrs)
        queries.append(f"bankcheck_masked\t{width}\t{kind}\t{mask}\t" + ",".join(str(a) for a in addrs))
        expected.append(f"{cf},{mw},{ex}")
        meta.append(f"{desc} [{width},{kind}]")

    for kind in ("load", "store"):
        add_masked("same_word_b32", "b32", kind, full32, [0] * 32)
        add_masked("two_words_same_bank_b32", "b32", kind, full32, [(l & 1) * 128 for l in range(32)])
        add_masked("subword_b8_coalesce", "b8", kind, full32, list(range(32)))
        add_masked("subword_b16_coalesce", "b16", kind, full32, [l * 2 for l in range(32)])
        add_masked("pred_lane0", "b32", kind, 1, [0] * 32)
        add_masked("ldm_x1_inactive", "ldmatrix_x1", kind, full32, [l * 16 if l < 8 else l * 128 for l in range(32)])
        add_masked("ldm_x2_inactive", "ldmatrix_x2", kind, full32, [l * 16 if l < 16 else l * 128 for l in range(32)])
        for j in range(150):
            w = rng.choice(widths)
            m = rng.getrandbits(32)
            addrs = [rng.choice([0, 1, 2, 4, 8, 128, rng.randrange(0, 512)]) for _ in range(32)]
            add_masked(f"rand_masked_{j}", w, kind, m, addrs)

    proc = subprocess.run(
        [str(ORACLE_BIN), "batch"],
        input="\n".join(queries) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    actual = [line.strip() for line in proc.stdout.splitlines() if line.strip() != ""]
    assert len(actual) == len(expected), f"Output count mismatch: {len(actual)} vs {len(expected)}"

    mismatches = []
    for desc, exp, act in zip(meta, expected, actual):
        if exp != act:
            mismatches.append((desc, exp, act))

    if mismatches:
        for desc, exp, act in mismatches[:10]:
            print(f"MISMATCH {desc}: py_sim={exp} vs lean={act}", file=sys.stderr)
        raise SystemExit(f"FAILED: {len(mismatches)} / {len(expected)} mismatches!")

    cf_total = sum(1 for e in expected if e.startswith("1,"))
    print(
        f"PASS: {len(expected)} bank-model differential checks across all 8 access widths matched 100% "
        f"(conflict_free={cf_total}, conflicting={len(expected) - cf_total})."
    )


if __name__ == "__main__":
    run_bank_oracle()
