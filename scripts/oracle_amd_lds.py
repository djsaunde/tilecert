#!/usr/bin/env python3
"""
Differential Oracle for `TileCert/Hardware/AmdLdsModel.lean` (Issue #8):
  - AMD CDNA3 (`gfx942` / MI300X): 64-lane wavefront, 32 LDS banks × 4B
  - AMD CDNA4 (`gfx950` / MI350X): 64-lane wavefront, 64 LDS banks × 4B
  - 64-byte global L1/L2 cache-line coalescing across 64-lane wavefronts

Cross-checks 2,000+ structured & randomized 64-lane wavefront cases against `.lake/build/bin/tilecert-oracle`.
"""

from __future__ import annotations

import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"

# (default_banks, {width: (num_phases, lanes_per_phase, words_per_lane, bytes, eff_banks, base_cycles)})
ARCH_SPECS = {
    "cdna3": (
        32,
        {
            "b8":   (2, 32, 1,  1, 32, 1),
            "b16":  (2, 32, 1,  2, 32, 1),
            "b32":  (2, 32, 1,  4, 32, 1),
            "b64":  (4, 16, 2,  8, 32, 1),
            "b96":  (8,  8, 3, 12, 32, 1),
            "b128": (8,  8, 4, 16, 32, 1),
        },
    ),
    "cdna4": (
        64,
        {
            "b8":   (2, 32, 1,  1, 32, 1),
            "b16":  (2, 32, 1,  2, 32, 1),
            "b32":  (2, 32, 1,  4, 32, 1),
            "b64":  (2, 32, 2,  8, 64, 1),
            "b96":  (2, 32, 3, 12, 64, 2),
            "b128": (2, 32, 4, 16, 64, 2),
        },
    ),
}


def ref_amd_lds(arch: str, width: str, addrs: list[int]) -> tuple[int, int, int]:
    _, wmap = ARCH_SPECS[arch]
    num_phases, lanes_per_phase, words_per_lane, _, eff_banks, base_cycles = wmap[width]
    max_way = 1
    excess = 0
    for p in range(num_phases):
        bank_words: dict[int, set[int]] = defaultdict(set)
        for k in range(lanes_per_phase):
            lane = p * lanes_per_phase + k
            base_w = addrs[lane] // 4
            for j in range(words_per_lane):
                w = base_w + j
                bank_words[w % eff_banks].add(w)
        raw = max((len(ws) for ws in bank_words.values()), default=1)
        pmw = 1 + max(0, raw - base_cycles)
        max_way = max(max_way, pmw)
        excess += pmw - 1
    bcf = 1 if max_way == 1 else 0
    return bcf, max_way, excess


def ref_amd_lds_masked(arch: str, width: str, kind: str, mask: int, addrs: list[int]) -> tuple[int, int, int]:
    _ = kind  # CDNA3/CDNA4 silicon counts distinct 32-bit dwords per bank for both loads and stores
    _, wmap = ARCH_SPECS[arch]
    num_phases, lanes_per_phase, words_per_lane, _, eff_banks, base_cycles = wmap[width]
    max_way = 1
    excess = 0
    for p in range(num_phases):
        bank_words: dict[int, set[int]] = defaultdict(set)
        for k in range(lanes_per_phase):
            lane = p * lanes_per_phase + k
            if not ((mask >> lane) & 1):
                continue
            base_w = addrs[lane] // 4
            for j in range(words_per_lane):
                w = base_w + j
                bank_words[w % eff_banks].add(w)
        raw = max((len(ws) for ws in bank_words.values()), default=1)
        pmw = 1 + max(0, raw - base_cycles)
        max_way = max(max_way, pmw)
        excess += pmw - 1
    bcf = 1 if max_way == 1 else 0
    return bcf, max_way, excess


def ref_amd_write_collision(width: str, mask: int, addrs: list[int]) -> tuple[int, int, int]:
    _, wmap = ARCH_SPECS["cdna3"]
    _, _, words_per_lane, _, _, _ = wmap[width]
    counts: dict[int, int] = defaultdict(int)
    for lane in range(64):
        if not ((mask >> lane) & 1):
            continue
        base_w = addrs[lane] // 4
        for j in range(words_per_lane):
            counts[base_w + j] += 1
    max_w = max(counts.values(), default=1)
    col_w = sum(1 for c in counts.values() if c > 1)
    cf = 1 if max_w == 1 else 0
    return cf, max_w, col_w


def ref_amd_lds_dual_masked(
    arch: str, width: str, kind: str, mask: int, addrs0: list[int], addrs1: list[int]
) -> tuple[int, int, int]:
    _ = kind
    if arch == "cdna4" and width in ("b8", "b16", "b32"):
        bcf0, mw0, ex0 = ref_amd_lds_masked(arch, width, kind, mask, addrs0)
        bcf1, mw1, ex1 = ref_amd_lds_masked(arch, width, kind, mask, addrs1)
        return (1 if (bcf0 and bcf1) else 0), max(mw0, mw1), ex0 + ex1
    _, wmap = ARCH_SPECS[arch]
    dual_w = "b64" if width in ("b8", "b16", "b32") else "b128"
    num_phases, lanes_per_phase, _, _, eff_banks, base_cycles = wmap[dual_w]
    _, _, words_per_lane, _, _, _ = wmap[width]
    max_way = 1
    excess = 0
    for p in range(num_phases):
        bank_words: dict[int, set[int]] = defaultdict(set)
        for k in range(lanes_per_phase):
            lane = p * lanes_per_phase + k
            if not ((mask >> lane) & 1):
                continue
            for base_a in (addrs0[lane], addrs1[lane]):
                base_w = base_a // 4
                for j in range(words_per_lane):
                    w = base_w + j
                    bank_words[w % eff_banks].add(w)
        raw = max((len(ws) for ws in bank_words.values()), default=1)
        pmw = 1 + max(0, raw - base_cycles)
        max_way = max(max_way, pmw)
        excess += pmw - 1
    bcf = 1 if max_way == 1 else 0
    return bcf, max_way, excess


def ref_amd_coalesce(arch: str, bpl: int, addrs: list[int]) -> int:
    lb = 64 if arch == "cdna3" else 128
    lines: set[int] = set()
    for a in addrs:
        for b in range(bpl):
            lines.add((a + b) // lb)
    return len(lines)


def ref_swizzle_apply(B: int, M: int, S: int, x: int) -> int:
    bit_msk = (1 << B) - 1
    y_shift = M + max(0, S)
    yyy_msk = bit_msk << y_shift
    masked = x & yyy_msk
    shifted = (masked >> S) if S >= 0 else (masked << (-S))
    return x ^ shifted


def ref_amd_rotating_row(period: int, vec_bytes: int, row: int, col_vec: int) -> int:
    return row * (period * vec_bytes) + ((col_vec + (row % period)) % period) * vec_bytes


def ref_amd_padded_byte(row_bytes: int, pad_bytes: int, row: int, col_byte: int) -> int:
    return row * (row_bytes + pad_bytes) + col_byte


def build_cdna4_optimizer_cases() -> list[tuple[str, str, str, list[int], tuple[int, int, int]]]:
    """Structured Issue #15 CDNA4-aware swizzle / rotating / padding synthesis cross-checks.
    Each entry is (label, arch, width, addrs64, expected_(bcf, max_way, stalls)).
    """
    orig_128 = [l * 128 for l in range(64)]
    orig_256 = [l * 256 for l in range(64)]
    sw343_128 = [ref_swizzle_apply(3, 4, 3, a) for a in orig_128]
    sw444_128 = [ref_swizzle_apply(4, 4, 4, a) for a in orig_128]
    sw343_256 = [ref_swizzle_apply(3, 4, 3, a) for a in orig_256]
    sw444_256 = [ref_swizzle_apply(4, 4, 4, a) for a in orig_256]
    rot16_64 = [ref_amd_rotating_row(16, 16, l, 0) for l in range(64)]
    rot16_24 = [ref_amd_rotating_row(16, 16, l % 24, 0) for l in range(64)]
    pad16_128 = [ref_amd_padded_byte(128, 16, l, 0) for l in range(64)]
    pad16_256 = [ref_amd_padded_byte(256, 16, l, 0) for l in range(64)]
    sw535_256 = [ref_swizzle_apply(5, 3, 5, a) for a in orig_256]
    sw525_128 = [ref_swizzle_apply(5, 2, 5, a) for a in orig_128]

    return [
        # 128B stride b128: Swizzle<3,4,3> is clean on CDNA3 but regresses to 4 stalls on CDNA4!
        ("orig_128B_b128",      "cdna3", "b128", orig_128,  (0,  8, 56)),
        ("orig_128B_b128",      "cdna4", "b128", orig_128,  (0, 15, 28)),
        ("sw343_128B_b128",     "cdna3", "b128", sw343_128, (1,  1,  0)),
        ("sw343_128B_b128",     "cdna4", "b128", sw343_128, (0,  3,  4)),
        ("sw444_128B_b128",     "cdna3", "b128", sw444_128, (0,  2,  8)),
        ("sw444_128B_b128",     "cdna4", "b128", sw444_128, (1,  1,  0)),
        ("pad16_128B_b128",     "cdna3", "b128", pad16_128, (1,  1,  0)),
        ("pad16_128B_b128",     "cdna4", "b128", pad16_128, (1,  1,  0)),
        # 256B stride b128: Swizzle<4,4,4>, rotating(16,16), and pad(+16) all achieve 0 stalls on BOTH!
        ("orig_256B_b128",      "cdna3", "b128", orig_256,  (0,  8, 56)),
        ("orig_256B_b128",      "cdna4", "b128", orig_256,  (0, 31, 60)),
        ("sw343_256B_b128",     "cdna3", "b128", sw343_256, (0,  2,  8)),
        ("sw343_256B_b128",     "cdna4", "b128", sw343_256, (0,  7, 12)),
        ("sw444_256B_b128",     "cdna3", "b128", sw444_256, (1,  1,  0)),
        ("sw444_256B_b128",     "cdna4", "b128", sw444_256, (1,  1,  0)),
        ("rot16_64r_256B_b128", "cdna3", "b128", rot16_64,  (1,  1,  0)),
        ("rot16_64r_256B_b128", "cdna4", "b128", rot16_64,  (1,  1,  0)),
        ("rot16_24r_256B_b128", "cdna3", "b128", rot16_24,  (1,  1,  0)),
        ("rot16_24r_256B_b128", "cdna4", "b128", rot16_24,  (1,  1,  0)),
        ("pad16_256B_b128",     "cdna3", "b128", pad16_256, (1,  1,  0)),
        ("pad16_256B_b128",     "cdna4", "b128", pad16_256, (1,  1,  0)),
        # b64 (256B stride) & b32 (128B stride) dual-arch swizzles
        ("sw535_256B_b64",      "cdna3", "b64",  sw535_256, (1,  1,  0)),
        ("sw535_256B_b64",      "cdna4", "b64",  sw535_256, (1,  1,  0)),
        ("sw525_128B_b32",      "cdna3", "b32",  sw525_128, (1,  1,  0)),
        ("sw525_128B_b32",      "cdna4", "b32",  sw525_128, (1,  1,  0)),
    ]


def verify_cdna4_rewrite_bijectivity() -> None:
    """Verify bijectivity, bounds, and natural alignment of CDNA4 swizzle/rotating/padding rewrites."""
    # Swizzle<4,4,4> on 4096B span: involution, bijection on [0, 4096), preserves 16B alignment
    seen_sw: set[int] = set()
    for x in range(4096):
        y = ref_swizzle_apply(4, 4, 4, x)
        assert 0 <= y < 4096, f"Swizzle<4,4,4> OOB: {x} -> {y}"
        assert ref_swizzle_apply(4, 4, 4, y) == x, f"Swizzle<4,4,4> not involution at {x}"
        if x % 16 == 0:
            assert y % 16 == 0, f"Swizzle<4,4,4> broke 16B alignment at {x} -> {y}"
        seen_sw.add(y)
    assert len(seen_sw) == 4096

    # Row-rotating (period=16, vecBytes=16) on 24x16 tile: exact bijection on 384 16B slots
    seen_rot: set[int] = set()
    for r in range(24):
        for c in range(16):
            off = ref_amd_rotating_row(16, 16, r, c)
            assert 0 <= off < 24 * 256
            assert off % 16 == 0
            seen_rot.add(off)
    assert len(seen_rot) == 24 * 16

    # Byte-padded (rowBytes=128, padBytes=16) on 64x128B tile: injective, in-bounds, 16B-aligned
    seen_pad: set[int] = set()
    for r in range(64):
        for cb in range(0, 128, 16):
            off = ref_amd_padded_byte(128, 16, r, cb)
            assert 0 <= off < 64 * (128 + 16)
            assert off % 16 == 0
            seen_pad.add(off)
    assert len(seen_pad) == 64 * 8


def main() -> int:
    if not ORACLE_BIN.exists():
        print(f"ERROR: Lean oracle not found at {ORACLE_BIN}", file=sys.stderr)
        return 2

    rng = random.Random(20261205)
    lds_cases: list[tuple[str, str, list[int]]] = []
    for arch in ("cdna3", "cdna4"):
        for w, (_, _, _, nbytes, _, _) in ARCH_SPECS[arch][1].items():
            # Structured patterns: contiguous, broadcast, strided, XOR-swizzled, shifted
            lds_cases.append((arch, w, [l * nbytes for l in range(64)]))
            lds_cases.append((arch, w, [0 for _ in range(64)]))
            lds_cases.append((arch, w, [l * 128 for l in range(64)]))
            lds_cases.append((arch, w, [l * 256 for l in range(64)]))
            lds_cases.append((arch, w, [(l % 32) * 8 for l in range(64)]))
            lds_cases.append((arch, w, [((l * 16) ^ (((l * 16) & 0x700) >> 4)) for l in range(64)]))
            # 120 randomized patterns per (arch, width)
            for _ in range(120):
                kind = rng.randrange(4)
                if kind == 0:
                    stride = rng.choice([1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 132, 256, 260])
                    base = rng.randrange(0, 1024)
                    addrs = [base + l * stride for l in range(64)]
                elif kind == 1:
                    addrs = [rng.randrange(0, 512) * 4 for _ in range(64)]
                elif kind == 2:
                    mask = rng.choice([7, 15, 31, 63])
                    stride = rng.choice([4, 8, 16, 32, 64, 128])
                    addrs = [(l & mask) * stride for l in range(64)]
                else:
                    addrs = [rng.randrange(0, 2048) for _ in range(64)]
                lds_cases.append((arch, w, addrs))

    coal_cases: list[tuple[str, int, list[int]]] = []
    for arch in ("cdna3", "cdna4"):
        for bpl in (1, 2, 4, 8, 16):
            coal_cases.append((arch, bpl, [l * bpl for l in range(64)]))
            coal_cases.append((arch, bpl, [l * bpl + 4 for l in range(64)]))
            coal_cases.append((arch, bpl, [l * bpl * 2 for l in range(64)]))
            coal_cases.append((arch, bpl, [0 for _ in range(64)]))
            for _ in range(60):
                stride = rng.choice([1, 2, 4, 8, 16, 32, 64, 128])
                base = rng.randrange(0, 256)
                coal_cases.append((arch, bpl, [base + l * stride for l in range(64)]))

    masked_cases: list[tuple[str, str, str, int, list[int]]] = []
    full64 = (1 << 64) - 1
    for arch in ("cdna3", "cdna4"):
        for w in ("b8", "b32", "b64", "b128"):
            for kind in ("load", "store"):
                # Same-dword broadcast / coalesced store, full-mask & masked
                masked_cases.append((arch, w, kind, full64, [0] * 64))
                masked_cases.append((arch, w, kind, full64, [l * 128 for l in range(64)]))
                masked_cases.append((arch, w, kind, 1, [0] * 64))
                masked_cases.append((arch, w, kind, (1 << 16) - 1, [l * 16 for l in range(64)]))
                masked_cases.append((arch, w, kind, 0, [l * 128 for l in range(64)]))
                for _ in range(25):
                    m = rng.getrandbits(64)
                    addrs = [rng.choice([0, 4, 8, 128, 256, rng.randrange(0, 512) * 4]) for _ in range(64)]
                    masked_cases.append((arch, w, kind, m, addrs))

    wc_cases: list[tuple[str, int, list[int]]] = []
    for w in ("b8", "b32", "b64", "b128"):
        wc_cases.append((w, full64, [0] * 64))
        wc_cases.append((w, full64, [l * 16 for l in range(64)]))
        wc_cases.append((w, 1, [0] * 64))
        wc_cases.append((w, 0, [0] * 64))
        for _ in range(40):
            m = rng.getrandbits(64)
            addrs = [rng.randrange(0, 128) * 4 for _ in range(64)]
            wc_cases.append((w, m, addrs))

    dual_cases: list[tuple[str, str, str, int, list[int], list[int]]] = []
    for arch in ("cdna3", "cdna4"):
        for w in ("b32", "b64"):
            for kind in ("load", "store"):
                # Clean non-overlapping dual offsets (16 lanes x 2 words = 32 banks on CDNA3)
                dual_cases.append((arch, w, kind, full64, [l * 8 for l in range(64)], [l * 8 + 4 for l in range(64)]))
                # Cross-offset conflict: off0 hits banks 0..15, off1 = off0 + 128 hits banks 0..15 again!
                dual_cases.append((arch, w, kind, full64, [l * 4 for l in range(64)], [l * 4 + 128 for l in range(64)]))
                # 16-lane phase boundary: lanes 0..15 and 16..31 are in DIFFERENT phases of ds_read2_b32 on CDNA3!
                dual_cases.append((arch, w, kind, full64, [(l % 16) * 4 + (l // 16) * 128 for l in range(64)], [(l % 16) * 4 + 64 + (l // 16) * 128 for l in range(64)]))
                for _ in range(25):
                    m = rng.getrandbits(64)
                    a0 = [rng.randrange(0, 256) * 4 for _ in range(64)]
                    off = rng.choice([4, 8, 64, 128, 256])
                    a1 = [x + off for x in a0]
                    dual_cases.append((arch, w, kind, m, a0, a1))

    cdna4_opt_cases = build_cdna4_optimizer_cases()
    verify_cdna4_rewrite_bijectivity()

    lines_in = []
    for arch, w, addrs in lds_cases:
        lines_in.append(f"amd_lds\t{arch}\t{w}\t" + ",".join(map(str, addrs)))
    for arch, bpl, addrs in coal_cases:
        lines_in.append(f"amd_coalesce_arch\t{arch}\t{bpl}\t" + ",".join(map(str, addrs)))
    for arch, w, kind, m, addrs in masked_cases:
        lines_in.append(f"amd_lds_masked\t{arch}\t{w}\t{kind}\t{m}\t" + ",".join(map(str, addrs)))
    for w, m, addrs in wc_cases:
        lines_in.append(f"amd_lds_write_collision\t{w}\t{m}\t" + ",".join(map(str, addrs)))
    for arch, w, kind, m, a0, a1 in dual_cases:
        lines_in.append(
            f"amd_lds_dual_masked\t{arch}\t{w}\t{kind}\t{m}\t"
            + ",".join(map(str, a0))
            + "\t"
            + ",".join(map(str, a1))
        )
    for _, arch, w, addrs, _ in cdna4_opt_cases:
        lines_in.append(f"amd_lds\t{arch}\t{w}\t" + ",".join(map(str, addrs)))

    res = subprocess.run([str(ORACLE_BIN), "batch"], input="\n".join(lines_in) + "\n", text=True, capture_output=True)
    if res.returncode != 0:
        print(f"ERROR: Lean oracle failed:\n{res.stderr}", file=sys.stderr)
        return 2

    out_lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == (
        len(lds_cases) + len(coal_cases) + len(masked_cases) + len(wc_cases)
        + len(dual_cases) + len(cdna4_opt_cases)
    )

    mism = 0
    for i, (arch, w, addrs) in enumerate(lds_cases):
        got = tuple(map(int, out_lines[i].split(",")))
        exp = ref_amd_lds(arch, w, addrs)
        if got != exp:
            mism += 1
            if mism <= 5:
                print(f"LDS MISMATCH #{i} ({arch}, {w}): Lean={got} vs Ref={exp}", file=sys.stderr)

    off = len(lds_cases)
    for j, (arch, bpl, addrs) in enumerate(coal_cases):
        got = int(out_lines[off + j])
        exp = ref_amd_coalesce(arch, bpl, addrs)
        if got != exp:
            mism += 1
            if mism <= 5:
                print(f"COALESCE MISMATCH #{j} ({arch}, bpl={bpl}): Lean={got} vs Ref={exp}", file=sys.stderr)

    off2 = off + len(coal_cases)
    for k, (arch, w, kind, m, addrs) in enumerate(masked_cases):
        got = tuple(map(int, out_lines[off2 + k].split(",")))
        exp = ref_amd_lds_masked(arch, w, kind, m, addrs)
        if got != exp:
            mism += 1
            if mism <= 5:
                print(f"MASKED LDS MISMATCH #{k} ({arch}, {w}, {kind}): Lean={got} vs Ref={exp}", file=sys.stderr)

    off3 = off2 + len(masked_cases)
    for t, (w, m, addrs) in enumerate(wc_cases):
        got = tuple(map(int, out_lines[off3 + t].split(",")))
        exp = ref_amd_write_collision(w, m, addrs)
        if got != exp:
            mism += 1
            if mism <= 5:
                print(f"WRITE COLLISION MISMATCH #{t} ({w}): Lean={got} vs Ref={exp}", file=sys.stderr)

    off4 = off3 + len(wc_cases)
    for d, (arch, w, kind, m, a0, a1) in enumerate(dual_cases):
        got = tuple(map(int, out_lines[off4 + d].split(",")))
        exp = ref_amd_lds_dual_masked(arch, w, kind, m, a0, a1)
        if got != exp:
            mism += 1
            if mism <= 5:
                print(f"DUAL LDS MISMATCH #{d} ({arch}, {w}, {kind}): Lean={got} vs Ref={exp}", file=sys.stderr)

    off5 = off4 + len(dual_cases)
    for c_idx, (label, arch, w, addrs, expected) in enumerate(cdna4_opt_cases):
        got = tuple(map(int, out_lines[off5 + c_idx].split(",")))
        ref = ref_amd_lds(arch, w, addrs)
        if got != expected or ref != expected:
            mism += 1
            if mism <= 10:
                print(
                    f"CDNA4 OPT MISMATCH #{c_idx} ({label}, {arch}, {w}): "
                    f"Lean={got} Ref={ref} Exp={expected}",
                    file=sys.stderr,
                )

    if mism:
        print(f"FAIL: {mism} mismatches", file=sys.stderr)
        return 1

    total = (
        len(lds_cases) + len(coal_cases) + len(masked_cases)
        + len(wc_cases) + len(dual_cases) + len(cdna4_opt_cases)
    )
    print(
        f"PASS: {total}/{total} "
        f"AMD CDNA3/CDNA4 checks matched 100% "
        f"(lds={len(lds_cases)}, coalesce64={len(coal_cases)}, masked={len(masked_cases)}, "
        f"write_collision={len(wc_cases)}, dual={len(dual_cases)}, cdna4_opt={len(cdna4_opt_cases)})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
