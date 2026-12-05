#!/usr/bin/env python3
"""
Differential Oracle: CuteLean (Lean 4) <-> Official NVlabs/CuTe Reference Implementation.

Cross-checks Lean's `cute-lean-oracle` binary (in batch mode) against NVIDIA's
official `NVlabs/CuTe` (`third_party/cute-ref/pycute`) reference implementation across:
  1. Core `idx2crd`, `crd2idx`, and `Layout` offset evaluation (nested shapes/signed strides)
  2. `Swizzle<B, M, S>` (positive, negative, AND `S = 0` shifts, `|S| >= B`, `Nat` & `BitVec 64`)
  3. `ComposedLayout<Swizzle, Offset, Layout>` (randomized offsets & nested inner layouts)
  4. All canonical Hopper (SM90) & Blackwell (SM100) hardware swizzle atoms across full domains
  5. `F2` binary-field stride algebra (`+`, `*`, `divmod`, carry-free & carrying `idx2crd`,
     `F2`-strided `Layout` evaluation at both `int` and `F2` indices, SM90/SM100 `F2` atoms,
     and CuTe Whitepaper Figure 6)
"""

from __future__ import annotations

import itertools
import pathlib
import random
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CUTE_REF = ROOT / "third_party" / "cute-ref"
if not CUTE_REF.is_dir():
    raise SystemExit(
        f"Missing NVlabs/CuTe reference repo at {CUTE_REF}. "
        "Clone via: git clone --depth 1 https://github.com/NVlabs/CuTe.git third_party/cute-ref"
    )
sys.path.insert(0, str(CUTE_REF))

import pycute  # noqa: E402

ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "cute-lean-oracle"


def fmt_tuple(x) -> str:
    if isinstance(x, tuple):
        return "(" + ",".join(fmt_tuple(e) for e in x) + ")"
    if isinstance(x, pycute.F2):
        return str(int(x))
    return str(x)


def to_f2_tuple(x):
    if isinstance(x, tuple):
        return tuple(to_f2_tuple(e) for e in x)
    return pycute.F2(x)


def rand_shape(rng: random.Random, max_depth: int = 3) -> int | tuple:
    if max_depth <= 0 or rng.random() < 0.4:
        return rng.randint(1, 8)
    n = rng.randint(1, 3)
    return tuple(rand_shape(rng, max_depth - 1) for _ in range(n))


def rand_stride_like(rng: random.Random, shape, nonneg: bool = False) -> int | tuple:
    if isinstance(shape, tuple):
        return tuple(rand_stride_like(rng, s, nonneg=nonneg) for s in shape)
    choices = [0, 1, 2, 3, 4, 8, 16, 32] if nonneg else [-8, -2, -1, 0, 1, 2, 3, 4, 8, 16, 32]
    return rng.choice(choices)


def run_differential(num_shapes: int = 250, num_swizzles: int = 80, seed: int = 20261204) -> None:
    if not ORACLE_BIN.exists():
        raise SystemExit(f"Missing Lean oracle binary: {ORACLE_BIN}. Run `LEAN_NUM_THREADS=2 lake build` first.")

    rng = random.Random(seed)
    queries: list[str] = []
    expected: list[str] = []
    meta: list[str] = []

    # 1. Core HTuple / Layout checks
    core_count = 0
    for _ in range(num_shapes):
        shape = rand_shape(rng, max_depth=3)
        stride = rand_stride_like(rng, shape)
        total = pycute.size(shape)
        if total <= 16:
            indices = list(range(total))
        else:
            indices = sorted({0, 1, total // 2, total - 1} | {rng.randrange(total) for _ in range(8)})

        shape_s = fmt_tuple(shape)
        stride_s = fmt_tuple(stride)
        layout = pycute.Layout(shape, stride)

        for idx in indices:
            py_crd = pycute.idx2crd(idx, shape)
            queries.append(f"idx2crd\t{idx}\t{shape_s}")
            expected.append(fmt_tuple(py_crd))
            meta.append(f"idx2crd({idx}, {shape_s})")

            py_idx = pycute.crd2idx(py_crd, shape)
            assert py_idx == idx, f"NVlabs/CuTe round-trip failed: {py_idx} != {idx}"
            queries.append(f"crd2idx\t{fmt_tuple(py_crd)}\t{shape_s}")
            expected.append(str(py_idx))
            meta.append(f"crd2idx({fmt_tuple(py_crd)}, {shape_s})")

            py_off = layout(idx)
            queries.append(f"eval\t{idx}\t{shape_s}\t{stride_s}")
            expected.append(str(py_off))
            meta.append(f"Layout({shape_s}:{stride_s})({idx})")
            core_count += 3

    # 2. Randomized Swizzle<B, M, S> checks (positive, negative, AND S=0 — no workaround needed!)
    swizzle_count = 0
    # Explicitly test S=0 identity swizzles first (previously triggered RecursionError in deprecated cutlass pycute)
    for M in range(5):
        sw = pycute.Swizzle(0, M, 0)
        for x in [0, 1, 7, (1 << M), 255, 1024]:
            py_out = sw(x)
            assert py_out == x
            queries.append(f"swizzle\t0\t{M}\t0\t{x}")
            expected.append(str(py_out))
            meta.append(f"Swizzle(0,{M},0)({x})")
            swizzle_count += 1

    for _ in range(num_swizzles):
        B = rng.randint(0, 4)
        M = rng.randint(0, 6)
        abs_s = rng.randint(B, B + 4)
        S = abs_s if rng.random() < 0.6 else -abs_s
        sw = pycute.Swizzle(B, M, S)
        span = 1 << (M + B + abs(S))
        xs = sorted({0, 1, (1 << M), span - 1, span + 7} | {rng.randrange(max(16, span * 2)) for _ in range(20)})
        for x in xs:
            py_out = sw(x)
            assert sw(py_out) == x, f"NVlabs/CuTe involution failed for Swizzle({B},{M},{S})({x})"
            queries.append(f"swizzle\t{B}\t{M}\t{S}\t{x}")
            expected.append(str(py_out))
            meta.append(f"Swizzle({B},{M},{S})({x})")
            swizzle_count += 1

    # 3. Randomized ComposedLayout(Swizzle, offset, Layout) checks
    composed_count = 0
    for _ in range(100):
        B = rng.randint(0, 3)
        M = rng.randint(0, 5)
        abs_s = rng.randint(B, B + 3)
        S = abs_s if rng.random() < 0.7 else -abs_s
        sw = pycute.Swizzle(B, M, S)
        shape = rand_shape(rng, max_depth=2)
        stride = rand_stride_like(rng, shape, nonneg=True)
        offset = rng.choice([0, 4, 16, 32, 64, 128, 256])
        inner = pycute.Layout(shape, stride)
        total = pycute.size(shape)
        indices = list(range(total)) if total <= 16 else sorted({0, 1, total - 1} | {rng.randrange(total) for _ in range(10)})
        shape_s = fmt_tuple(shape)
        stride_s = fmt_tuple(stride)
        for idx in indices:
            py_out = sw(offset + inner(idx))
            queries.append(f"composed\t{B}\t{M}\t{S}\t{offset}\t{idx}\t{shape_s}\t{stride_s}")
            expected.append(str(py_out))
            meta.append(f"ComposedLayout(SW({B},{M},{S}), {offset}, {shape_s}:{stride_s})({idx})")
            composed_count += 1

    # 4. Exhaustive checks on canonical SM90 (Hopper) & SM100 (Blackwell) hardware atoms
    hw_atoms = [
        ("SM90_K_SW32_f16",        1, 3, 3, 0, (8, 16),  (16, 1)),
        ("SM90_K_SW64_f16",        2, 3, 3, 0, (8, 32),  (32, 1)),
        ("SM90_K_SW128_f16",       3, 3, 3, 0, (8, 64),  (64, 1)),
        ("SM90_MN_SW128_f16",      3, 3, 3, 0, (64, 8),  (1, 64)),
        ("SM90_K_SW128_f32",       3, 2, 3, 0, (8, 32),  (32, 1)),
        ("SM90_K_SW128_bytes",     3, 4, 3, 0, (8, 128), (128, 1)),
        ("SM100_MN_SW128_32B_f16", 2, 4, 2, 0, (64, 4),  (1, 64)),
        ("SM100_MN_SW128_32B_bytes", 2, 5, 2, 0, (128, 4), (1, 128)),
    ]
    hw_count = 0
    for name, B, M, S, off, sh, st in hw_atoms:
        sw = pycute.Swizzle(B, M, S)
        inner = pycute.Layout(sh, st)
        total = pycute.size(sh)
        sh_s, st_s = fmt_tuple(sh), fmt_tuple(st)
        for idx in range(total):
            py_out = sw(off + inner(idx))
            queries.append(f"composed\t{B}\t{M}\t{S}\t{off}\t{idx}\t{sh_s}\t{st_s}")
            expected.append(str(py_out))
            meta.append(f"{name}({idx})")
            hw_count += 1

    # 5. NVlabs/CuTe F2 binary-field stride algebra & F2Layout checks
    f2_count = 0
    # 5a. F2 add & mul (exhaustive small + randomized 12-bit)
    for a in range(16):
        for b in range(16):
            queries.append(f"f2add\t{a}\t{b}")
            expected.append(str(int(pycute.F2(a) + pycute.F2(b))))
            meta.append(f"F2({a}) + F2({b})")
            queries.append(f"f2mul\t{a}\t{b}")
            expected.append(str(int(pycute.F2(a) * pycute.F2(b))))
            meta.append(f"F2({a}) * F2({b})")
            f2_count += 2
    for _ in range(250):
        a = rng.randrange(0, 4096)
        b = rng.randrange(0, 4096)
        queries.append(f"f2add\t{a}\t{b}")
        expected.append(str(int(pycute.F2(a) + pycute.F2(b))))
        meta.append(f"F2({a}) + F2({b})")
        queries.append(f"f2mul\t{a}\t{b}")
        expected.append(str(int(pycute.F2(a) * pycute.F2(b))))
        meta.append(f"F2({a}) * F2({b})")
        f2_count += 2

    # 5b. F2 divmod (exhaustive [0..47] x [1..16] + 250 random pairs)
    for a in range(48):
        for d in range(1, 17):
            q, r = divmod(pycute.F2(a), d)
            queries.append(f"f2divmod\t{a}\t{d}")
            expected.append(f"{int(q)},{int(r)}")
            meta.append(f"divmod(F2({a}), {d})")
            f2_count += 1
    for _ in range(250):
        a = rng.randrange(0, 4096)
        d = rng.randrange(1, 256)
        q, r = divmod(pycute.F2(a), d)
        queries.append(f"f2divmod\t{a}\t{d}")
        expected.append(f"{int(q)},{int(r)}")
        meta.append(f"divmod(F2({a}), {d})")
        f2_count += 1

    # 5c. F2 idx2crd across all rank-3 shapes in [1..6]^3 (carry-free AND carrying rejection!)
    for sh in itertools.product(range(1, 7), repeat=3):
        idx = rng.randrange(0, pycute.size(sh) * 2)
        sh_s = fmt_tuple(sh)
        try:
            py_crd = pycute.idx2crd(pycute.F2(idx), sh)
            exp = fmt_tuple(py_crd)
        except ValueError:
            exp = "NONE"
        queries.append(f"f2idx2crd\t{idx}\t{sh_s}")
        expected.append(exp)
        meta.append(f"idx2crd(F2({idx}), {sh_s})")
        f2_count += 1

    # 5d. Named & randomized F2Layouts (evaluating at BOTH int and F2 coordinates)
    named_f2_layouts = [
        ("Whitepaper_Fig6", (4, (4, 3)), (1, (5, 16))),
        ("Involution_8x8",  (8, 8),      (1, 9)),
        ("Transpose_8x8",   (8, 8),      (9, 1)),
        ("SM90_SW128_F2",   (16, 8, 8),  (1, 16, 144)),
        ("SM100_SW128_32B_F2", (32, 4, 4), (1, 32, 160)),
        ("Carrying_3x3x3",  (3, 3, 3),   (1, 3, 9)),
    ]
    for name, sh, st in named_f2_layouts:
        L = pycute.Layout(sh, to_f2_tuple(st))
        sh_s, st_s = fmt_tuple(sh), fmt_tuple(st)
        total = pycute.size(sh)
        indices = list(range(total)) if total <= 64 else sorted({0, 1, 15, 16, total - 1} | {rng.randrange(total) for _ in range(48)})
        for idx in indices:
            # Integer index evaluation
            queries.append(f"f2eval\t{idx}\t{sh_s}\t{st_s}")
            expected.append(str(int(L(idx))))
            meta.append(f"{name}({idx})")
            f2_count += 1
            # F2 index evaluation
            try:
                val_f2 = str(int(L(pycute.F2(idx))))
            except ValueError:
                val_f2 = "NONE"
            queries.append(f"f2evalf2\t{idx}\t{sh_s}\t{st_s}")
            expected.append(val_f2)
            meta.append(f"{name}(F2({idx}))")
            f2_count += 1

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
        for desc, exp, act in mismatches[:15]:
            print(f"MISMATCH {desc}: NVlabs/CuTe={exp} vs lean={act}", file=sys.stderr)
        raise SystemExit(f"FAILED: {len(mismatches)} / {len(expected)} mismatches!")

    print(
        f"PASS: {len(expected)} differential checks matched NVlabs/CuTe 100% "
        f"(core={core_count}, swizzle={swizzle_count}, composed={composed_count}, "
        f"hw_atoms={hw_count}, f2={f2_count})."
    )


if __name__ == "__main__":
    run_differential()
