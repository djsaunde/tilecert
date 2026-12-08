#!/usr/bin/env python3
"""
Differential Oracle against Upstream Triton C++ (`TileCert/Isa/Ttgir.lean`):
Cross-checks Lean 4's compiled `swizzledSharedToGF2`, `amdRotatingSharedToGF2`,
`evalSharedByteAddr`, and `ttgirSharedAllocBytes` (`tilecert-oracle`) directly
against real upstream Triton C++ (`triton._C.libtriton`) across randomized:
  1. `#ttg.swizzled_shared` (`gluon_ir.get_layout_view` -> C++ `toLinearLayout`)
  2. `#ttg.amd_rotating_shared` (`parse_mlir_module` + `amd.passes.ttgpuir.add_to_llvmir`)
  3. `#ttg.nvmma_shared` (`gluon_ir.get_layout_view` -> C++ `toLinearLayout`)
  4. `#ttg.padded_shared` (`add_allocate_shared_memory` + `add_to_llvmir`, 2D & 3D)
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORACLE_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-oracle"
DEFAULT_TRITON_PYTHON = Path.home() / ".local" / "share" / "tilecert-toolkits" / "pygpu-venv" / "bin" / "python"


def _ensure_triton_python() -> None:
    try:
        import triton._C.libtriton  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get("_TILECERT_TRITON_REEXEC") == "1":
        print("Skipping oracle_triton_cpp.py (triton not importable)", file=sys.stderr)
        raise SystemExit(0)
    cand = Path(os.environ.get("TILECERT_TRITON_PYTHON", str(DEFAULT_TRITON_PYTHON)))
    if cand.is_file() and os.access(cand, os.X_OK):
        env = dict(os.environ)
        env["_TILECERT_TRITON_REEXEC"] = "1"
        os.execve(str(cand), [str(cand), str(Path(__file__).resolve()), *sys.argv[1:]], env)
    print("Skipping oracle_triton_cpp.py (Triton toolkit venv not installed)")
    raise SystemExit(0)


def parse_hw_view(view: str) -> dict[tuple[int, int], int]:
    """Parse Triton C++ `get_layout_view(..., True)` lines: `Offset: K -> (r, c)`."""
    mapping: dict[tuple[int, int], int] = {}
    for ln in view.splitlines():
        m = re.match(r"\s*Offset:\s*(\d+)\s*->\s*\(\s*(\d+),\s*(\d+)\)", ln)
        if m:
            off, r, c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            mapping[(r, c)] = off
    return mapping


def lower_amd_shared_llvm(
    ctx: object,
    lt: object,
    attr_str: str,
    rows: int,
    cols: int,
    elem_ty: str,
) -> tuple[int, dict[tuple[int, int], int]]:
    """Lower a 2D `ttg.local_alloc` through real Triton C++ AMDGPU LLVMIR passes and
    evaluate the exact per-coordinate LDS byte offset for all `(row, col)` entries."""
    tpw_c = min(64, cols)
    tpw_r = 64 // tpw_c
    ir_txt = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [{tpw_r}, {tpw_c}], warpsPerCTA = [1, 1], order = [1, 0]}}>
{attr_str}
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test(%arg0: tensor<{rows}x{cols}x{elem_ty}, #blocked>) {{
    %0 = ttg.local_alloc %arg0 : (tensor<{rows}x{cols}x{elem_ty}, #blocked>) -> !ttg.memdesc<{rows}x{cols}x{elem_ty}, #shared, #smem>
    tt.return
  }}
}}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
        f.write(ir_txt)
        tmp_path = f.name
    try:
        m = lt.ir.parse_mlir_module(tmp_path, ctx)
        m.context = ctx
        pm = lt.ir.pass_manager(ctx)
        lt.amd.passes.ttgpuir.add_allocate_shared_memory(pm, "gfx950")
        lt.amd.passes.ttgpuir.add_to_llvmir(pm, "gfx950", False)
        lt.passes.common.add_canonicalizer(pm)
        lt.passes.common.add_cse(pm)
        pm.run(m, "lower")
        ir = str(m)
    finally:
        os.unlink(tmp_path)

    m_sh = re.search(r"ttg\.shared = (\d+)", ir)
    if not m_sh:
        raise RuntimeError("Missing ttg.shared attribute in lowered Triton IR")
    shared_bytes = int(m_sh.group(1))

    ops: list[tuple] = []
    stores: list[tuple[str, str]] = []
    extracts: dict[str, int] = {}
    inserts: dict[str, str] = {}
    geps: dict[str, str] = {}
    for ln in ir.splitlines():
        s = ln.strip()
        if m := re.match(r"(%\d+) = llvm\.mlir\.constant\((-?\d+) : i\d+\)", s):
            ops.append(("const", m.group(1), int(m.group(2)) & 0xFFFFFFFF))
        elif m := re.match(r"(%\d+) = rocdl\.workitem\.id\.x", s):
            ops.append(("tid", m.group(1)))
        elif m := re.match(
            r"(%\d+) = llvm\.(and|or|xor|shl|lshr|add|sub|mul|udiv|urem)(?: disjoint| nuw| nsw)* (%\d+), (%\d+)",
            s,
        ):
            ops.append((m.group(2), m.group(1), m.group(3), m.group(4)))
        elif m := re.match(r'(%\d+) = llvm\.icmp "(\w+)" (%\d+), (%\d+)', s):
            ops.append(("icmp", m.group(1), m.group(2), m.group(3), m.group(4)))
        elif m := re.match(r"(%\d+) = llvm\.select (%\d+), (%\d+), (%\d+)", s):
            ops.append(("select", m.group(1), m.group(2), m.group(3), m.group(4)))
        elif m := re.match(r"(%\d+) = llvm\.extractvalue %arg0\[(\d+)\]", s):
            extracts[m.group(1)] = int(m.group(2))
        elif m := re.match(r"(%\d+) = llvm\.insertelement (%\d+), (%\d+)\[", s):
            inserts[m.group(1)] = m.group(2)
        elif m := re.match(r"(%\d+) = llvm\.getelementptr(?: inbounds)? %\d+\[(%\d+|\d+)\]", s):
            geps[m.group(1)] = m.group(2)
        elif m := re.match(r"llvm\.store (%\d+), (%\d+)", s):
            stores.append((m.group(1), m.group(2)))

    n_col_reps = cols // tpw_c
    mapping: dict[tuple[int, int], int] = {}
    for tid in range(64):
        env: dict[str, int] = {}
        for op in ops:
            k = op[0]
            if k == "const":
                env[op[1]] = op[2]
            elif k == "tid":
                env[op[1]] = tid
            elif k == "icmp":
                pred, a, b = op[2], env[op[3]], env[op[4]]
                if pred == "eq":
                    env[op[1]] = int(a == b)
                elif pred == "ne":
                    env[op[1]] = int(a != b)
                elif pred == "ult":
                    env[op[1]] = int(a < b)
                elif pred == "ule":
                    env[op[1]] = int(a <= b)
                elif pred == "ugt":
                    env[op[1]] = int(a > b)
                elif pred == "uge":
                    env[op[1]] = int(a >= b)
                else:
                    raise ValueError(f"Unsupported icmp predicate: {pred}")
            elif k == "select":
                env[op[1]] = env[op[3]] if env[op[2]] else env[op[4]]
            else:
                a, b = env[op[2]], env[op[3]]
                if k == "and":
                    env[op[1]] = a & b
                elif k == "or":
                    env[op[1]] = a | b
                elif k == "xor":
                    env[op[1]] = a ^ b
                elif k == "shl":
                    env[op[1]] = (a << (b & 31)) & 0xFFFFFFFF
                elif k == "lshr":
                    env[op[1]] = (a & 0xFFFFFFFF) >> (b & 31)
                elif k == "add":
                    env[op[1]] = (a + b) & 0xFFFFFFFF
                elif k == "sub":
                    env[op[1]] = (a - b) & 0xFFFFFFFF
                elif k == "mul":
                    env[op[1]] = (a * b) & 0xFFFFFFFF
                elif k == "udiv":
                    env[op[1]] = a // b
                elif k == "urem":
                    env[op[1]] = a % b
        tr, tc = tid // tpw_c, tid % tpw_c
        for val_reg, ptr_reg in stores:
            v = val_reg
            while v in inserts:
                v = inserts[v]
            idx = extracts[v]
            off_tok = geps[ptr_reg]
            byte_off = int(off_tok) if off_tok.isdigit() else env[off_tok]
            r_rep, c_rep = idx // n_col_reps, idx % n_col_reps
            mapping[(tr + r_rep * tpw_r, tc + c_rep * tpw_c)] = byte_off
    return shared_bytes, mapping


def query_triton_padded_alloc_bytes(
    ctx: object,
    lt: object,
    shape: tuple[int, ...],
    interval: int,
    pad: int,
    elem_ty: str,
) -> int:
    shp_str = "x".join(map(str, shape))
    sh2d = list(shape[-2:])
    ir_txt = f"""
#shared = #ttg.padded_shared<[{interval}:+{pad}] {{order = [1, 0], shape = {sh2d}}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx950", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test() {{
    %0 = ttg.local_alloc : () -> !ttg.memdesc<{shp_str}x{elem_ty}, #shared, #smem, mutable>
    tt.return
  }}
}}
"""
    with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
        f.write(ir_txt)
        tmp_path = f.name
    try:
        m = lt.ir.parse_mlir_module(tmp_path, ctx)
        m.context = ctx
        pm = lt.ir.pass_manager(ctx)
        lt.amd.passes.ttgpuir.add_allocate_shared_memory(pm, "gfx950")
        pm.run(m, "alloc")
        m_sh = re.search(r"ttg\.shared = (\d+)", str(m))
        if not m_sh:
            raise RuntimeError("Missing ttg.shared attribute")
        return int(m_sh.group(1))
    finally:
        os.unlink(tmp_path)


def main() -> int:
    _ensure_triton_python()

    import triton
    import triton._C.libtriton as lt
    from triton.experimental.gluon.language._layouts import NVMMASharedLayout, SwizzledSharedLayout

    if not ORACLE_BIN.exists():
        print(f"ERROR: Lean oracle not found at {ORACLE_BIN}", file=sys.stderr)
        return 2

    ctx = lt.ir.context()
    lt.ir.load_dialects(ctx)
    lt.amd.load_dialects(ctx)
    lt.nvidia.load_dialects(ctx)

    rng = random.Random(20261208)
    batch_cmds: list[str] = []
    expected: list[tuple[str, tuple[int, ...]]] = []

    counts = {"swizzled": 0, "amd_rotating": 0, "nvmma": 0, "padded_elem": 0, "padded_bytes": 0}

    # 1. `#ttg.swizzled_shared` (12 randomized configs × 64 coordinates each = 768 checks)
    swiz_cfgs = [
        (16, 64, 8, 1, 8, [1, 0], 2),
        (16, 16, 8, 1, 8, [1, 0], 2),
        (16, 16, 4, 2, 4, [1, 0], 2),
        (32, 32, 4, 1, 8, [1, 0], 2),
        (32, 16, 2, 4, 4, [1, 0], 4),
        (64, 16, 8, 1, 8, [0, 1], 2),
        (32, 64, 4, 2, 8, [1, 0], 1),
        (16, 32, 8, 1, 4, [1, 0], 2),
        (32, 32, 1, 1, 1, [1, 0], 4),
        (16, 64, 16, 1, 4, [1, 0], 1),
        (32, 16, 4, 1, 4, [0, 1], 2),
        (16, 32, 2, 2, 8, [1, 0], 2),
    ]
    for rows, cols, vec, pp, mp, order, eb in swiz_cfgs:
        lay = SwizzledSharedLayout(vec=vec, per_phase=pp, max_phase=mp, order=order)
        triton_map = parse_hw_view(lt.gluon_ir.get_layout_view(lay, [rows, cols], True))
        assert len(triton_map) == rows * cols
        nr, nc = (rows, cols) if order == [1, 0] else (cols, rows)
        coords = rng.sample(list(triton_map.keys()), min(64, len(triton_map)))
        for r, c in coords:
            rr, cc = (r, c) if order == [1, 0] else (c, r)
            exp_byte = triton_map[(r, c)] * eb
            batch_cmds.append(f"ttgir_swizzled\t{nr}\t{nc}\t{vec}\t{pp}\t{mp}\t{eb}\t{rr}\t{cc}")
            expected.append((f"swizzled({rows}x{cols},v={vec},pp={pp},mp={mp},ord={order},rc=({r},{c}))", (exp_byte, exp_byte, 1)))
            counts["swizzled"] += 1

    # 2. `#ttg.amd_rotating_shared` (10 configs × 64 coordinates = 640 checks via real Triton LLVMIR lowering)
    amd_rot_cfgs = [
        (16, 64, 8, 1, 8, [1, 0], 2),
        (32, 64, 8, 1, 8, [1, 0], 2),
        (32, 32, 4, 2, 4, [1, 0], 2),
        (64, 64, 8, 1, 8, [1, 0], 2),
        (16, 64, 8, 1, 4, [1, 0], 2),
        (32, 64, 4, 2, 8, [1, 0], 2),
        (16, 128, 16, 1, 8, [1, 0], 1),
        (16, 32, 4, 1, 8, [1, 0], 4),
        (64, 16, 4, 1, 4, [0, 1], 2),
        (64, 32, 8, 1, 8, [1, 0], 2),
    ]
    elem_map = {1: "i8", 2: "f16", 4: "f32"}
    for rows, cols, vec, pp, mp, order, eb in amd_rot_cfgs:
        attr = f"#shared = #ttg.amd_rotating_shared<{{vec = {vec}, perPhase = {pp}, maxPhase = {mp}, order = {order}}}>"
        sh_b, triton_map = lower_amd_shared_llvm(ctx, lt, attr, rows, cols, elem_map[eb])
        assert sh_b == rows * cols * eb
        assert len(triton_map) == rows * cols
        nr, nc = (rows, cols) if order == [1, 0] else (cols, rows)
        coords = rng.sample(list(triton_map.keys()), min(64, len(triton_map)))
        for r, c in coords:
            rr, cc = (r, c) if order == [1, 0] else (c, r)
            exp_byte = triton_map[(r, c)]
            batch_cmds.append(f"ttgir_amd_rot\t{nr}\t{nc}\t{vec}\t{pp}\t{mp}\t{eb}\t{rr}\t{cc}")
            expected.append((f"amd_rot({rows}x{cols},v={vec},pp={pp},mp={mp},ord={order},rc=({r},{c}))", (exp_byte, exp_byte, 1)))
            counts["amd_rotating"] += 1

    # 3. `#ttg.nvmma_shared` (14 configs across sw={0,32,64,128}, eb={8,16,32}, transposed={False,True})
    nvmma_cfgs = [
        (0, 16, False, 8, 64),
        (32, 16, False, 8, 16),
        (32, 16, False, 16, 32),
        (64, 16, False, 8, 32),
        (64, 16, False, 16, 64),
        (128, 16, False, 8, 64),
        (128, 16, False, 16, 128),
        (128, 8, False, 8, 128),
        (128, 8, False, 16, 256),
        (128, 32, False, 8, 32),
        (64, 32, False, 16, 32),
        (32, 8, False, 16, 64),
        (128, 16, True, 64, 8),
        (64, 16, True, 32, 16),
    ]
    for sw, eb_bits, trans, rows, cols in nvmma_cfgs:
        lay = NVMMASharedLayout(
            swizzle_byte_width=sw, element_bitwidth=eb_bits, rank=2, transposed=trans
        )
        triton_map = parse_hw_view(lt.gluon_ir.get_layout_view(lay, [rows, cols], True))
        assert len(triton_map) == rows * cols
        eb = eb_bits // 8
        nr, nc = (cols, rows) if trans else (rows, cols)
        coords = rng.sample(list(triton_map.keys()), min(64, len(triton_map)))
        for r, c in coords:
            rr, cc = (c, r) if trans else (r, c)
            exp_byte = triton_map[(r, c)] * eb
            batch_cmds.append(f"ttgir_nvmma\t{nr}\t{nc}\t{sw}\t{1 if trans else 0}\t{eb}\t{rr}\t{cc}")
            expected.append((f"nvmma(sw={sw},eb={eb_bits},tr={trans},{rows}x{cols},rc=({r},{c}))", (exp_byte,)))
            counts["nvmma"] += 1

    # 4. `#ttg.padded_shared` (6 configs × 64 coordinates + 8 2D/3D allocation byte checks)
    padded_cfgs = [
        (16, 64, 32, 4, 2),
        (16, 64, 64, 8, 2),
        (32, 64, 32, 4, 2),
        (16, 64, 16, 2, 2),
        (32, 32, 32, 4, 4),
        (16, 128, 64, 8, 1),
    ]
    for rows, cols, iv, pad, eb in padded_cfgs:
        attr = f"#shared = #ttg.padded_shared<[{iv}:+{pad}] {{order = [1, 0], shape = [{rows}, {cols}]}}>"
        sh_b, triton_map = lower_amd_shared_llvm(ctx, lt, attr, rows, cols, elem_map[eb])
        assert len(triton_map) == rows * cols
        coords = rng.sample(list(triton_map.keys()), min(64, len(triton_map)))
        for r, c in coords:
            batch_cmds.append(f"ttgir_padded\t{rows}\t{cols}\t{iv}\t{pad}\t{eb}\t{r}\t{c}")
            expected.append((f"padded({rows}x{cols},[{iv}:+{pad}],eb={eb},rc=({r},{c}))", (triton_map[(r, c)], sh_b)))
            counts["padded_elem"] += 1

    padded_byte_cfgs = [
        ((16, 64), 32, 4, 2),
        ((3, 16, 64), 32, 4, 2),
        ((3, 16, 64), 64, 8, 2),
        ((2, 16, 64), 32, 4, 2),
        ((4, 32, 32), 32, 4, 4),
        ((16, 64), 128, 16, 2),
        ((3, 64, 64), 64, 4, 2),
        ((2, 32, 64), 64, 8, 1),
    ]
    for shp, iv, pad, eb in padded_byte_cfgs:
        triton_bytes = query_triton_padded_alloc_bytes(ctx, lt, shp, iv, pad, elem_map[eb])
        shp_csv = ",".join(map(str, shp))
        batch_cmds.append(f"ttgir_padded_bytes\t{shp_csv}\t{iv}\t{pad}\t{eb}")
        expected.append((f"padded_bytes(shp={shp},[{iv}:+{pad}],eb={eb})", (triton_bytes,)))
        counts["padded_bytes"] += 1

    res = subprocess.run(
        [str(ORACLE_BIN), "batch"],
        input="\n".join(batch_cmds) + "\n",
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        print(f"ERROR: Lean oracle failed:\n{res.stderr}", file=sys.stderr)
        return 2

    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    if len(lines) != len(expected):
        print(f"ERROR: expected {len(expected)} oracle lines, got {len(lines)}", file=sys.stderr)
        return 2

    mism = 0
    for (desc, exp_tup), ln in zip(expected, lines):
        got_tup = tuple(int(x) for x in ln.split(","))
        if got_tup != exp_tup:
            mism += 1
            if mism <= 10:
                print(f"MISMATCH {desc}: Lean={got_tup} vs Triton-{triton.__version__}={exp_tup}", file=sys.stderr)

    if mism:
        print(f"FAIL: {mism}/{len(expected)} mismatches against Triton {triton.__version__}", file=sys.stderr)
        return 1

    total = len(expected)
    print(
        f"PASS: {total}/{total} differential checks matched real Triton {triton.__version__} C++ 100% "
        f"(swizzled={counts['swizzled']}, amd_rotating={counts['amd_rotating']}, "
        f"nvmma={counts['nvmma']}, padded_elem={counts['padded_elem']}, padded_bytes={counts['padded_bytes']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
