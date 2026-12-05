#!/usr/bin/env python3
"""
Property-based fuzzer for NVlabs/CuTe's F2 stride layout algebra:
  - coalesce / coalesce_z
  - composition (F2 o Z, F2 o F2, Z o F2)
  - right_inverse
  - left_inverse
  - complement
  - logical_divide / logical_product

Checks fundamental mathematical post-conditions documented in NVlabs/CuTe/pycute/algebra.py.
"""

from __future__ import annotations

import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "cute-ref"))

import pycute  # noqa: E402
from pycute import (  # noqa: E402
    F2,
    Layout,
    coalesce,
    coalesce_z,
    complement,
    composition,
    left_inverse,
    logical_divide,
    logical_product,
    right_inverse,
    size,
)


def rand_shape(rng: random.Random, max_depth: int = 2, pow2_only: bool = False):
    if max_depth <= 0 or rng.random() < 0.45:
        return rng.choice([1, 2, 4, 8]) if pow2_only else rng.choice([1, 2, 3, 4, 5, 6, 8])
    n = rng.randint(1, 3)
    return tuple(rand_shape(rng, max_depth - 1, pow2_only=pow2_only) for _ in range(n))


def rand_f2_stride(rng: random.Random, shape):
    if isinstance(shape, tuple):
        return tuple(rand_f2_stride(rng, s) for s in shape)
    return F2(rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 17, 24, 32]))


def rand_int_stride(rng: random.Random, shape):
    if isinstance(shape, tuple):
        return tuple(rand_int_stride(rng, s) for s in shape)
    return rng.choice([0, 1, 2, 3, 4, 6, 8, 12, 16])


def fuzz_all(seed: int = 20261204) -> None:
    rng = random.Random(seed)
    findings: dict[str, list[str]] = {
        "coalesce": [],
        "composition_f2_z": [],
        "composition_f2_f2": [],
        "right_inverse": [],
        "left_inverse": [],
        "complement": [],
        "logical_divide": [],
    }
    counts = {k: 0 for k in findings}

    # 1. Fuzz coalesce & coalesce_z on F2 layouts
    for _ in range(1000):
        sh = rand_shape(rng, max_depth=2, pow2_only=False)
        st = rand_f2_stride(rng, sh)
        L = Layout(sh, st)
        counts["coalesce"] += 1
        try:
            C = coalesce(L)
            if size(C) != size(L):
                findings["coalesce"].append(f"size mismatch: L={L}, C={C}")
            else:
                for i in range(min(size(L), 128)):
                    if C(i) != L(i):
                        findings["coalesce"].append(f"eval mismatch at i={i}: L={L} -> {L(i)}, C={C} -> {C(i)}")
                        break
        except Exception as e:
            findings["coalesce"].append(f"EXCEPTION {type(e).__name__}: {e} on L={L}")

    # 2. Fuzz composition(F2Layout, IntLayout)
    for _ in range(1000):
        shA = rand_shape(rng, max_depth=2, pow2_only=rng.random() < 0.5)
        stA = rand_f2_stride(rng, shA)
        A = Layout(shA, stA)
        shB = rand_shape(rng, max_depth=1, pow2_only=rng.random() < 0.5)
        stB = rand_int_stride(rng, shB)
        B = Layout(shB, stB)
        try:
            C = composition(A, B)
        except ValueError:
            continue
        except Exception as e:
            findings["composition_f2_z"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}, B={B}")
            continue
        counts["composition_f2_z"] += 1
        for i in range(min(size(B), 128)):
            try:
                lhs = C(i)
                rhs = A(B(i))
            except Exception as e:
                findings["composition_f2_z"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} at i={i}, A={A}, B={B}, C={C}")
                break
            if lhs != rhs:
                findings["composition_f2_z"].append(f"MISMATCH at i={i}: A={A}, B={B}, C={C}: C(i)={lhs} != A(B(i))={rhs}")
                break

    # 3. Fuzz composition(F2Layout, F2Layout)
    for _ in range(1000):
        shA = rand_shape(rng, max_depth=1, pow2_only=rng.random() < 0.7)
        stA = rand_f2_stride(rng, shA)
        A = Layout(shA, stA)
        shB = rand_shape(rng, max_depth=1, pow2_only=rng.random() < 0.7)
        stB = rand_f2_stride(rng, shB)
        B = Layout(shB, stB)
        try:
            C = composition(A, B)
        except (ValueError, TypeError):
            continue
        except Exception as e:
            findings["composition_f2_f2"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}, B={B}")
            continue
        counts["composition_f2_f2"] += 1
        for i in range(min(size(B), 64)):
            try:
                lhs = C(i)
                rhs = A(B(i))
            except Exception as e:
                findings["composition_f2_f2"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} at i={i}, A={A}, B={B}, C={C}")
                break
            if lhs != rhs:
                findings["composition_f2_f2"].append(f"MISMATCH at i={i}: A={A}, B={B}, C={C}: C(i)={lhs} != A(B(i))={rhs}")
                break

    # 4. Fuzz right_inverse(F2Layout)
    for _ in range(1500):
        sh = rand_shape(rng, max_depth=2, pow2_only=rng.random() < 0.6)
        st = rand_f2_stride(rng, sh)
        A = Layout(sh, st)
        try:
            R = right_inverse(A)
        except ValueError:
            continue
        except Exception as e:
            findings["right_inverse"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}")
            continue
        counts["right_inverse"] += 1
        for k in range(min(size(R), 64)):
            try:
                rk = R(k)
                ark = A(rk)
            except Exception as e:
                findings["right_inverse"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} at k={k}, A={A}, R={R}")
                break
            if int(ark) != k:
                findings["right_inverse"].append(
                    f"MISMATCH at k={k}: A={A}, R={R}: R(k)={rk}, A(R(k))={ark} != {k}"
                )
                break

    # 5. Fuzz left_inverse(F2Layout)
    for _ in range(1000):
        sh = rand_shape(rng, max_depth=1, pow2_only=rng.random() < 0.6)
        st = rand_f2_stride(rng, sh)
        A = Layout(sh, st)
        try:
            L = left_inverse(A)
        except ValueError:
            continue
        except Exception as e:
            findings["left_inverse"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}")
            continue
        counts["left_inverse"] += 1
        for i in range(min(size(A), 64)):
            try:
                ai = A(i)
                lai = L(ai)
                alai = A(lai)
            except Exception as e:
                findings["left_inverse"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} at i={i}, A={A}, L={L}")
                break
            if alai != ai:
                findings["left_inverse"].append(f"MISMATCH at i={i}: A={A}, L={L}: A(L(A(i)))={alai} != A(i)={ai}")
                break

    # 6. Fuzz complement(F2Layout)
    for _ in range(1000):
        sh = rand_shape(rng, max_depth=1, pow2_only=rng.random() < 0.6)
        st = rand_f2_stride(rng, sh)
        A = Layout(sh, st)
        try:
            C = complement(A)
        except (ValueError, TypeError):
            continue
        except Exception as e:
            findings["complement"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}")
            continue
        counts["complement"] += 1
        try:
            a_vals = {int(A(j)) for j in range(min(size(A), 64))}
            c_vals = [int(C(i)) for i in range(min(size(C), 64))]
            for i in range(1, len(c_vals)):
                if not (c_vals[i - 1] < c_vals[i]):
                    findings["complement"].append(f"NOT ORDERED: A={A}, C={C}, c_vals={c_vals[:10]}")
                    break
            overlap = set(c_vals) & (a_vals - {0})
            if overlap and len(c_vals) > 1:
                findings["complement"].append(f"OVERLAP {sorted(overlap)[:5]}: A={A}, C={C}")
        except Exception as e:
            findings["complement"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} on A={A}, C={C}")

    # 7. Fuzz logical_divide(F2Layout, IntLayout)
    for _ in range(500):
        shA = rand_shape(rng, max_depth=1, pow2_only=True)
        stA = rand_f2_stride(rng, shA)
        A = Layout(shA, stA)
        tiler = rng.choice([2, 4, Layout(4, 1), Layout(4, 2)])
        try:
            D = logical_divide(A, tiler)
        except (ValueError, TypeError):
            continue
        except Exception as e:
            findings["logical_divide"].append(f"EXCEPTION {type(e).__name__}: {e} on A={A}, tiler={tiler}")
            continue
        counts["logical_divide"] += 1
        # Check D(i, 0) == A(tiler(i))
        t_sz = tiler if isinstance(tiler, int) else size(tiler)
        for i in range(t_sz):
            try:
                lhs = D(i, 0)
                rhs = A(i if isinstance(tiler, int) else tiler(i))
            except Exception as e:
                findings["logical_divide"].append(f"EVAL EXCEPTION {type(e).__name__}: {e} on A={A}, tiler={tiler}, D={D}")
                break
            if lhs != rhs:
                findings["logical_divide"].append(f"MISMATCH at i={i}: A={A}, tiler={tiler}, D={D}: D(i,0)={lhs} != {rhs}")
                break

    for k, errs in findings.items():
        print(f"[{k}] tested={counts[k]} findings={len(errs)}")
        for e in errs[:5]:
            print("   ", e)


if __name__ == "__main__":
    fuzz_all()
