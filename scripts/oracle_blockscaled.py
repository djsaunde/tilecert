#!/usr/bin/env python3
"""
Differential Oracle for `TileCert/Hardware/BlockScaledModel.lean` vs. REAL C++20 NVIDIA CUTLASS
`cutlass::detail::Sm1xxBlockScaledConfig<16>` (NVFP4) and `<32>` (MXFP4/MXFP8)
(`third_party/cutlass/include/cutlass/detail/sm100_blockscaled_layout.hpp`).

Compiles a host-only C++20 harness with `g++ -std=c++20 -O2` directly against CUTLASS
and cross-checks 2,500+ structured & randomized `(sfVec, M, K, L, m, k, l)` tuples
against `.lake/build/bin/tilecert-oracle` (`sf_offset`).
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"
CUTLASS_INC = ROOT / "third_party" / "cutlass" / "include"

CPP_HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <iostream>
#include "cute/tensor.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"

template <int SFVec>
void eval_one(int M, int K, int L, int m, int k, int b) {
    using Cfg = cutlass::detail::Sm1xxBlockScaledConfig<SFVec>;
    auto layout = Cfg::tile_atom_to_shape_SFA(cute::make_shape(M, 1, K, L));
    auto off = layout(cute::make_coord(m, k, b));
    auto tot = cute::size(cute::filter_zeros(layout));
    std::printf("%lld,%lld\n", (long long)off, (long long)tot);
}

int main() {
    int sfv, M, K, L, m, k, b;
    while (std::cin >> sfv >> M >> K >> L >> m >> k >> b) {
        if (sfv == 16) {
            eval_one<16>(M, K, L, m, k, b);
        } else if (sfv == 32) {
            eval_one<32>(M, K, L, m, k, b);
        } else {
            return 2;
        }
    }
    return 0;
}
"""


def build_cases(rng: random.Random) -> list[tuple[int, int, int, int, int, int, int]]:
    cases: list[tuple[int, int, int, int, int, int, int]] = []
    # 1. Exhaustive single 512B atom check for both NVFP4 (16) and MXFP4/8 (32)
    for sfv in (16, 32):
        for m in range(128):
            for s in range(4):
                cases.append((sfv, 128, 4 * sfv, 1, m, s * sfv + (m % sfv), 0))
    # 2. Structured real-world edge shapes: GPT-OSS K=2880, NVFP4 head_size=96, odd M/K/L
    shapes = [
        (32, 256, 2880, 2),
        (32, 129, 2880, 1),
        (16, 128, 96, 1),
        (16, 64, 64, 3),
        (16, 1, 16, 1),
        (32, 17, 33, 2),
        (32, 300, 512, 4),
        (16, 300, 256, 3),
    ]
    for sfv, M, K, L in shapes:
        for _ in range(80):
            m = rng.randrange(0, M)
            k = rng.randrange(0, K)
            b = rng.randrange(0, L)
            cases.append((sfv, M, K, L, m, k, b))
    # 3. 1,000 completely randomized multi-batch problem sizes
    for _ in range(1000):
        sfv = rng.choice([16, 32])
        M = rng.randint(1, 640)
        K = rng.randint(1, 3072)
        L = rng.randint(1, 4)
        m = rng.randrange(0, M)
        k = rng.randrange(0, K)
        b = rng.randrange(0, L)
        cases.append((sfv, M, K, L, m, k, b))
    return cases


def main() -> int:
    if not ORACLE_BIN.exists():
        print(f"ERROR: Lean oracle not found at {ORACLE_BIN}. Run `LEAN_NUM_THREADS=2 lake build` first.", file=sys.stderr)
        return 2

    rng = random.Random(20261205)
    cases = build_cases(rng)

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "cutlass_sf_oracle.cpp"
        exe = Path(tmp) / "cutlass_sf_oracle"
        src.write_text(CPP_HARNESS)
        cmd = ["g++", "-std=c++20", "-O2", "-I", str(CUTLASS_INC)]
        for sub in ("nvidia/cuda_cccl/include", "nvidia/cuda_runtime/include", "nvidia/cuda_nvcc/include"):
            for pyv in ("python3.13", "python3.12", "python3.11"):
                inc = ROOT / ".venv" / "lib" / pyv / "site-packages" / sub
                if inc.is_dir():
                    cmd.extend(["-isystem", str(inc)])
        cmd.extend([str(src), "-o", str(exe)])
        comp = subprocess.run(cmd, text=True, capture_output=True)
        if comp.returncode != 0:
            print(f"ERROR: g++ CUTLASS harness failed:\n{comp.stderr}", file=sys.stderr)
            return 2

        cpp_in = "\n".join(f"{sfv} {M} {K} {L} {m} {k} {b}" for sfv, M, K, L, m, k, b in cases) + "\n"
        cpp_res = subprocess.run([str(exe)], input=cpp_in, text=True, capture_output=True)
        if cpp_res.returncode != 0:
            print(f"ERROR: CUTLASS harness failed: {cpp_res.stderr}", file=sys.stderr)
            return 2
        cpp_lines = [ln.strip() for ln in cpp_res.stdout.splitlines() if ln.strip()]

    lean_in = "\n".join(f"sf_offset\t{sfv}\t{M}\t{K}\t{L}\t{m}\t{k}\t{b}" for sfv, M, K, L, m, k, b in cases) + "\n"
    lean_res = subprocess.run([str(ORACLE_BIN), "batch"], input=lean_in, text=True, capture_output=True)
    if lean_res.returncode != 0:
        print(f"ERROR: Lean oracle failed: {lean_res.stderr}", file=sys.stderr)
        return 2
    lean_lines = [ln.strip() for ln in lean_res.stdout.splitlines() if ln.strip()]

    assert len(cpp_lines) == len(cases) == len(lean_lines), (
        f"line count mismatch: cpp={len(cpp_lines)}, lean={len(lean_lines)}, cases={len(cases)}"
    )

    mismatches = 0
    for idx, (case, cl, ll) in enumerate(zip(cases, cpp_lines, lean_lines)):
        c_off, c_tot = map(int, cl.split(","))
        l_off, l_tot, _, _ = map(int, ll.split(","))
        if c_off != l_off or c_tot != l_tot:
            mismatches += 1
            if mismatches <= 5:
                print(
                    f"MISMATCH #{idx} case={case}: CUTLASS=(off={c_off}, tot={c_tot}) vs Lean=(off={l_off}, tot={l_tot})",
                    file=sys.stderr,
                )

    if mismatches:
        print(f"FAIL: {mismatches}/{len(cases)} mismatches vs CUTLASS Sm1xxBlockScaledConfig", file=sys.stderr)
        return 1

    print(
        f"PASS: {len(cases)}/{len(cases)} differential checks matched real C++20 CUTLASS "
        f"Sm1xxBlockScaledConfig<16/32> 100% (off & padded total bytes)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
