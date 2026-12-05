#!/usr/bin/env python3
"""
PTX Shared-Memory Address Slicer & Layout Verifier Prototype (`TileCert`)

Compiles CUDA C++ kernels to real NVPTX assembly via `clang++ --cuda-device-only -S`
(and optionally validates PTX syntax with NVIDIA `ptxas`), then:
  1. Locates shared-memory instructions (`ld.shared`, `st.shared`, `ldmatrix`, `stmatrix`, `cp.async`).
  2. Backward-slices the PTX SSA register DAG (`mov`, `add`, `sub`, `mul`, `mad`, `shl`, `shr`,
     `and`, `or`, `xor`, `rem`, `div`, `cvt`, `cvta.to.shared`, `lop3.b32`, `bfi`, `bfe`, `selp`,
     `%tid.x`, kernel `.param` args, shared symbol base addresses).
  3. Evaluates the extracted `(lane, row, col) -> smem_byte_offset` mapping directly against:
     - 2D Bijectivity (`Injective2D`) & Bounds (`InBounds2D`)
     - Cross-Proxy Producer-Consumer Consistency (`write_map == read_map`)
     - Hardware-Faithful Shared-Memory Bank Conflict Model (`b32` / `b64` / `b128` phases + broadcasts)

Zero GPU required.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class PtxInst:
    opcode: str
    dst: Optional[str]
    srcs: List[str]
    raw: str
    pred: Optional[str] = None


@dataclass
class SmemAccess:
    kind: str          # "load" | "store" | "ldmatrix" | "stmatrix" | "cp.async"
    access_bytes: int  # 4, 8, 16
    addr_reg: str
    addr_offset: int
    raw: str
    inst_idx: int


@dataclass
class ParsedKernel:
    name: str
    params: List[str]
    insts: List[PtxInst]
    smem_accesses: List[SmemAccess]
    smem_symbols: Dict[str, int] = field(default_factory=dict)


def compile_cuda_to_ptx(cuda_src: str, arch: str = "sm_80", opt: str = "-O2") -> str:
    cmd = [
        "clang++", "-x", "cuda", "--cuda-device-only", "-S",
        "-nocudalib", "-nocudainc", f"--cuda-gpu-arch={arch}", opt,
        "-o", "-", "-",
    ]
    res = subprocess.run(cmd, input=cuda_src, text=True, capture_output=True, check=True)
    return res.stdout


def validate_ptx_with_ptxas(ptx: str, arch: str = "sm_80") -> Tuple[bool, str]:
    ptxas = ".venv/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas"
    if not os.path.exists(ptxas):
        return False, "ptxas not found"
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
        ptx_path = f.name
    cubin_path = ptx_path + ".cubin"
    try:
        res = subprocess.run(
            [ptxas, f"-arch={arch}", ptx_path, "-o", cubin_path],
            text=True, capture_output=True,
        )
        return res.returncode == 0, (res.stdout + res.stderr).strip()
    finally:
        for p in (ptx_path, cubin_path):
            if os.path.exists(p):
                os.unlink(p)


def parse_ptx_kernels(ptx: str) -> Dict[str, ParsedKernel]:
    kernels: Dict[str, ParsedKernel] = {}
    lines = ptx.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^\.visible\s+\.entry\s+([A-Za-z0-9_]+)\s*\(", lines[i].strip())
        if not m:
            i += 1
            continue
        kname = m.group(1)
        params: List[str] = []
        i += 1
        while i < len(lines) and ")" not in lines[i]:
            pm = re.search(r"\.param\s+\.[a-z0-9]+\s+([A-Za-z0-9_]+)", lines[i])
            if pm:
                params.append(pm.group(1))
            i += 1
        # Find opening '{'
        while i < len(lines) and "{" not in lines[i]:
            i += 1
        i += 1
        body: List[str] = []
        depth = 1
        while i < len(lines) and depth > 0:
            ln = lines[i]
            depth += ln.count("{") - ln.count("}")
            if depth > 0:
                body.append(ln)
            i += 1
        kernels[kname] = _parse_kernel_body(kname, params, body)
    return kernels


def _access_bytes_from_opcode(opcode: str) -> int:
    if "ldmatrix" in opcode or "stmatrix" in opcode:
        return 16
    if ".v4." in opcode:
        if any(t in opcode for t in (".u32", ".s32", ".b32", ".f32")):
            return 16
        if any(t in opcode for t in (".u16", ".s16", ".b16", ".f16")):
            return 8
        if any(t in opcode for t in (".u8", ".s8", ".b8")):
            return 4
    if ".v2." in opcode:
        if any(t in opcode for t in (".u32", ".s32", ".b32", ".f32")):
            return 8
        if any(t in opcode for t in (".u64", ".s64", ".b64", ".f64")):
            return 16
    if any(t in opcode for t in (".u64", ".s64", ".b64", ".f64")):
        return 8
    if any(t in opcode for t in (".u32", ".s32", ".b32", ".f32")):
        return 4
    if any(t in opcode for t in (".u16", ".s16", ".b16", ".f16")):
        return 2
    if any(t in opcode for t in (".u8", ".s8", ".b8")):
        return 1
    return 4


def _split_operands(s: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    brace = 0
    for ch in s:
        if ch in "{[":
            brace += 1
            cur.append(ch)
        elif ch in "}]":
            brace -= 1
            cur.append(ch)
        elif ch == "," and brace == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _parse_addr_bracket(tok: str) -> Tuple[str, int]:
    inner = tok.strip()
    assert inner.startswith("[") and inner.endswith("]"), f"Not bracketed addr: {tok}"
    inner = inner[1:-1].strip()
    m = re.match(r"^([%A-Za-z0-9_.$]+)\s*([+-])\s*(0x[0-9a-fA-F]+|\d+)$", inner)
    if m:
        reg = m.group(1)
        off = int(m.group(3), 0)
        return reg, (off if m.group(2) == "+" else -off)
    return inner, 0


def _parse_kernel_body(name: str, params: List[str], body: List[str]) -> ParsedKernel:
    insts: List[PtxInst] = []
    smem_accesses: List[SmemAccess] = []
    smem_symbols: Dict[str, int] = {}

    for raw in body:
        ln = raw.split("//")[0].strip()
        if not ln:
            continue
        sm = re.match(r"^\.shared\s+.*?([A-Za-z0-9_.$]+)\s*(?:\[(\d+)\])?;", ln)
        if sm:
            smem_symbols[sm.group(1)] = 0
            continue
        if ln.startswith(".") or ln.endswith(":"):
            continue
        if ln.endswith(";"):
            ln = ln[:-1].strip()
        pred = None
        pm = re.match(r"^(@!?%[A-Za-z0-9_]+)\s+(.*)$", ln)
        if pm:
            pred = pm.group(1)
            ln = pm.group(2).strip()
        parts = ln.split(None, 1)
        if not parts:
            continue
        opcode = parts[0]
        ops = _split_operands(parts[1]) if len(parts) > 1 else []

        # Detect shared-memory instructions
        if opcode.startswith("ld.shared") or opcode.startswith("ld.volatile.shared"):
            addr_reg, addr_off = _parse_addr_bracket(ops[1])
            smem_accesses.append(SmemAccess(
                kind="load",
                access_bytes=_access_bytes_from_opcode(opcode),
                addr_reg=addr_reg,
                addr_offset=addr_off,
                raw=raw.strip(),
                inst_idx=len(insts),
            ))
            insts.append(PtxInst(opcode=opcode, dst=ops[0], srcs=ops[1:], raw=raw.strip(), pred=pred))
        elif opcode.startswith("st.shared") or opcode.startswith("st.volatile.shared"):
            addr_reg, addr_off = _parse_addr_bracket(ops[0])
            smem_accesses.append(SmemAccess(
                kind="store",
                access_bytes=_access_bytes_from_opcode(opcode),
                addr_reg=addr_reg,
                addr_offset=addr_off,
                raw=raw.strip(),
                inst_idx=len(insts),
            ))
            insts.append(PtxInst(opcode=opcode, dst=None, srcs=ops, raw=raw.strip(), pred=pred))
        elif opcode.startswith("ldmatrix") or opcode.startswith("stmatrix"):
            kind = "ldmatrix" if opcode.startswith("ldmatrix") else "stmatrix"
            bracket_op = ops[1] if kind == "ldmatrix" else ops[0]
            addr_reg, addr_off = _parse_addr_bracket(bracket_op)
            smem_accesses.append(SmemAccess(
                kind=kind,
                access_bytes=16,
                addr_reg=addr_reg,
                addr_offset=addr_off,
                raw=raw.strip(),
                inst_idx=len(insts),
            ))
            insts.append(PtxInst(opcode=opcode, dst=ops[0] if kind == "ldmatrix" else None, srcs=ops, raw=raw.strip(), pred=pred))
        elif opcode.startswith("cp.async"):
            addr_reg, addr_off = _parse_addr_bracket(ops[0])
            nbytes = int(ops[2], 0) if len(ops) >= 3 and re.match(r"^\d+$", ops[2]) else 16
            smem_accesses.append(SmemAccess(
                kind="cp.async",
                access_bytes=nbytes,
                addr_reg=addr_reg,
                addr_offset=addr_off,
                raw=raw.strip(),
                inst_idx=len(insts),
            ))
            insts.append(PtxInst(opcode=opcode, dst=None, srcs=ops, raw=raw.strip(), pred=pred))
        else:
            dst = ops[0] if ops else None
            srcs = ops[1:] if len(ops) > 1 else []
            insts.append(PtxInst(opcode=opcode, dst=dst, srcs=srcs, raw=raw.strip(), pred=pred))

    return ParsedKernel(name=name, params=params, insts=insts, smem_accesses=smem_accesses, smem_symbols=smem_symbols)


def _eval_lop3(a: int, b: int, c: int, imm: int) -> int:
    # PTX lop3.b32 truth table: bit (4*a_i + 2*b_i + c_i) of imm
    res = 0
    for bit in range(32):
        ai = (a >> bit) & 1
        bi = (b >> bit) & 1
        ci = (c >> bit) & 1
        idx = (ai << 2) | (bi << 1) | ci
        if (imm >> idx) & 1:
            res |= (1 << bit)
    return res


def eval_ptx_address(
    kernel: ParsedKernel,
    access: SmemAccess,
    env: Dict[str, int],
) -> int:
    """
    Evaluate the backward SSA slice of `access.addr_reg` up to `access.inst_idx`
    under concrete register/param bindings `env` (e.g. `{"%tid.x": lane, "param_0": row}`).
    Shared-memory symbol bases evaluate to 0 so the result is the exact byte offset within smem.
    """
    # Build latest definition map before access.inst_idx (PTX from clang/nvcc is in SSA form)
    defs: Dict[str, PtxInst] = {}
    for inst in kernel.insts[: access.inst_idx]:
        if inst.dst is not None:
            defs[inst.dst] = inst

    memo: Dict[str, int] = {}

    def eval_tok(tok: str) -> int:
        tok = tok.strip()
        if tok in memo:
            return memo[tok]
        if tok in env:
            return env[tok]
        if tok in kernel.smem_symbols:
            return 0
        if tok.startswith("[") and tok.endswith("]"):
            inner = tok[1:-1].strip()
            if inner in env:
                return env[inner]
            if inner in kernel.smem_symbols:
                return 0
            raise KeyError(f"Unbound param/symbol: {tok}")
        if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)U?$", tok):
            return int(tok.rstrip("U"), 0) & 0xFFFFFFFFFFFFFFFF
        if tok not in defs:
            raise KeyError(f"Undefined PTX register/token: {tok}")

        inst = defs[tok]
        op = inst.opcode
        base_op = op.split(".")[0]
        is_64 = ".u64" in op or ".s64" in op or ".b64" in op
        mask = 0xFFFFFFFFFFFFFFFF if is_64 else 0xFFFFFFFF

        if op.startswith("ld.param"):
            val = eval_tok(inst.srcs[0])
        elif base_op == "mov":
            val = eval_tok(inst.srcs[0])
        elif base_op == "cvt":
            val = eval_tok(inst.srcs[0])
        elif base_op == "cvta":
            val = eval_tok(inst.srcs[0])
        elif base_op == "add":
            val = (eval_tok(inst.srcs[0]) + eval_tok(inst.srcs[1])) & mask
        elif base_op == "sub":
            val = (eval_tok(inst.srcs[0]) - eval_tok(inst.srcs[1])) & mask
        elif base_op == "mul":
            val = (eval_tok(inst.srcs[0]) * eval_tok(inst.srcs[1])) & mask
        elif base_op == "mad":
            val = (eval_tok(inst.srcs[0]) * eval_tok(inst.srcs[1]) + eval_tok(inst.srcs[2])) & mask
        elif base_op == "shl":
            val = (eval_tok(inst.srcs[0]) << (eval_tok(inst.srcs[1]) & 63)) & mask
        elif base_op == "shr":
            val = (eval_tok(inst.srcs[0]) & mask) >> (eval_tok(inst.srcs[1]) & 63)
        elif base_op == "and":
            val = (eval_tok(inst.srcs[0]) & eval_tok(inst.srcs[1])) & mask
        elif base_op == "or":
            val = (eval_tok(inst.srcs[0]) | eval_tok(inst.srcs[1])) & mask
        elif base_op == "xor":
            val = (eval_tok(inst.srcs[0]) ^ eval_tok(inst.srcs[1])) & mask
        elif base_op == "rem":
            val = (eval_tok(inst.srcs[0]) % eval_tok(inst.srcs[1])) & mask
        elif base_op == "div":
            val = (eval_tok(inst.srcs[0]) // eval_tok(inst.srcs[1])) & mask
        elif base_op == "lop3":
            a = eval_tok(inst.srcs[0]) & 0xFFFFFFFF
            b = eval_tok(inst.srcs[1]) & 0xFFFFFFFF
            c = eval_tok(inst.srcs[2]) & 0xFFFFFFFF
            imm = eval_tok(inst.srcs[3]) & 0xFF
            val = _eval_lop3(a, b, c, imm)
        elif base_op == "bfi":
            f = eval_tok(inst.srcs[0]) & mask
            a = eval_tok(inst.srcs[1]) & mask
            pos = eval_tok(inst.srcs[2]) & 0xFF
            length = eval_tok(inst.srcs[3]) & 0xFF
            bit_mask = ((1 << length) - 1) << pos
            val = ((a & ~bit_mask) | ((f << pos) & bit_mask)) & mask
        elif base_op == "bfe":
            a = eval_tok(inst.srcs[0]) & mask
            pos = eval_tok(inst.srcs[1]) & 0xFF
            length = eval_tok(inst.srcs[2]) & 0xFF
            val = (a >> pos) & ((1 << length) - 1)
        elif base_op == "prmt":
            raise NotImplementedError(f"Unsupported PTX op: {inst.raw}")
        else:
            raise NotImplementedError(f"Unsupported PTX op: {inst.raw}")

        memo[tok] = val
        return val

    return eval_tok(access.addr_reg) + access.addr_offset


def check_bank_conflicts(byte_addrs: List[int], access_bytes: int) -> Tuple[int, int]:
    """Hardware-faithful shared-memory bank-conflict model (b32/b64/b128 phases + broadcasts)."""
    phase_lanes = {4: 32, 8: 16, 16: 8}[access_bytes]
    words_per_lane = access_bytes // 4
    max_way = 1
    excess = 0
    for p in range(32 // phase_lanes):
        bank_words: Dict[int, set] = {}
        for l in range(p * phase_lanes, (p + 1) * phase_lanes):
            base = byte_addrs[l]
            for w in range(words_per_lane):
                word = (base + 4 * w) // 4
                bank = word % 32
                bank_words.setdefault(bank, set()).add(word)
        pmw = max(len(ws) for ws in bank_words.values())
        max_way = max(max_way, pmw)
        excess += pmw - 1
    return max_way, excess


def run_validation_suite() -> None:
    cuda_src = r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

typedef unsigned u4 __attribute__((vector_size(16)));

// 1. FlashInfer k128B get_permuted_offset: buggy stride=12 vs fixed stride=16
extern "C" __global__ void flashinfer_k128B_stride12(unsigned row, unsigned col, u4* out) {
    __shared__ u4 smem[64 * 12];
    unsigned off = row * 12u + (col ^ (row & 7u));
    u4 v = {row, col, 0u, 0u};
    *(volatile u4*)&smem[off] = v;
    *out = *(volatile u4*)&smem[off];
}

extern "C" __global__ void flashinfer_k128B_stride16(unsigned row, unsigned col, u4* out) {
    __shared__ u4 smem[64 * 16];
    unsigned off = row * 16u + (col ^ (row & 7u));
    u4 v = {row, col, 0u, 0u};
    *(volatile u4*)&smem[off] = v;
    *out = *(volatile u4*)&smem[off];
}

// 2. ThunderKittens st<float, 16, 16, false>: producer st::idx (linear) vs buggy consumer (unconditional XOR)
extern "C" __global__ void tk_float_nonswizzled_mismatch(unsigned row, unsigned col, float val, float* out) {
    __shared__ float smem[16 * 16];
    // Producer: st<float, 16, 16, false>::idx -> no swizzle
    unsigned w_off = row * 16u + col;
    *(volatile float*)&smem[w_off] = val;
    // Consumer: shared_to_register.cuh:71-95 -> unconditional swizzle XOR
    unsigned byte_addr = (row * 16u + col) * 4u;
    unsigned swz = ((byte_addr & 511u) >> 7) << 4;
    unsigned r_byte_addr = byte_addr ^ swz;
    *out = *(volatile float*)((char*)smem + r_byte_addr);
}

// 3. CUTLASS tensorop_gemm.py FP8: buggy Swizzle<3,4,4> (2-way conflict) vs fixed Swizzle<3,4,3> (0-conflict)
extern "C" __global__ void cutlass_fp8_sw344_buggy(u4* out) {
    __shared__ char smem[32 * 128];
    unsigned lane = __nvvm_read_ptx_sreg_tid_x() & 31u;
    unsigned lin = lane * 128u;
    unsigned swz = lin ^ ((lin & (7u << 8)) >> 4); // Swizzle<3, 4, 4>
    u4 v = *(volatile u4*)(smem + swz);
    *out = v;
}

extern "C" __global__ void cutlass_fp8_sw343_fixed(u4* out) {
    __shared__ char smem[32 * 128];
    unsigned lane = __nvvm_read_ptx_sreg_tid_x() & 31u;
    unsigned lin = lane * 128u;
    unsigned swz = lin ^ ((lin & (7u << 7)) >> 3); // Swizzle<3, 4, 3>
    u4 v = *(volatile u4*)(smem + swz);
    *out = v;
}
"""
    ptx = compile_cuda_to_ptx(cuda_src, arch="sm_80", opt="-O2")
    ptxas_ok, ptxas_msg = validate_ptx_with_ptxas(ptx, arch="sm_80")
    print(f"[ptxas validation] ok={ptxas_ok} {ptxas_msg}")
    assert ptxas_ok, f"ptxas rejected generated PTX: {ptxas_msg}"

    kernels = parse_ptx_kernels(ptx)
    print(f"[parsed kernels] {list(kernels.keys())}")

    # Test 1: FlashInfer stride=12 (buggy) vs stride=16 (fixed)
    for kname, stride, rows in [("flashinfer_k128B_stride12", 12, 64), ("flashinfer_k128B_stride16", 16, 64)]:
        k = kernels[kname]
        st = [a for a in k.smem_accesses if a.kind == "store"][0]
        seen: Dict[int, Tuple[int, int]] = {}
        collisions = []
        oobs = []
        limit_bytes = rows * stride * 16
        for r in range(rows):
            for c in range(stride):
                b_off = eval_ptx_address(k, st, {k.params[0]: r, k.params[1]: c})
                if b_off >= limit_bytes:
                    oobs.append(((r, c), b_off // 16))
                if b_off in seen:
                    collisions.append((seen[b_off], (r, c), b_off // 16))
                else:
                    seen[b_off] = (r, c)
        print(f"[PTX -> {kname}] collisions={len(collisions)} (e.g. {collisions[:1]}), oobs={len(oobs)} (e.g. {oobs[:1]})")
        if stride == 12:
            assert len(collisions) == 124 and len(oobs) == 4
        else:
            assert len(collisions) == 0 and len(oobs) == 0

    # Test 2: ThunderKittens cross-proxy producer-consumer mismatch directly from PTX!
    k_tk = kernels["tk_float_nonswizzled_mismatch"]
    st_tk = [a for a in k_tk.smem_accesses if a.kind == "store"][0]
    ld_tk = [a for a in k_tk.smem_accesses if a.kind == "load"][0]
    mismatches = []
    for r in range(16):
        for c in range(16):
            w_addr = eval_ptx_address(k_tk, st_tk, {k_tk.params[0]: r, k_tk.params[1]: c})
            r_addr = eval_ptx_address(k_tk, ld_tk, {k_tk.params[0]: r, k_tk.params[1]: c})
            if w_addr != r_addr:
                mismatches.append(((r, c), w_addr, r_addr))
    print(f"[PTX -> tk_float_nonswizzled_mismatch] producer!=consumer coords: {len(mismatches)}/256 (first={mismatches[0]})")
    assert len(mismatches) == 192 and mismatches[0] == ((2, 0), 128, 144)

    # Test 3: CUTLASS FP8 Swizzle<3,4,4> vs Swizzle<3,4,3> bank conflicts directly from PTX!
    for kname, expect_way, expect_excess in [
        ("cutlass_fp8_sw344_buggy", 2, 4),
        ("cutlass_fp8_sw343_fixed", 1, 0),
    ]:
        k = kernels[kname]
        ld = [a for a in k.smem_accesses if a.kind == "load"][0]
        addrs = [eval_ptx_address(k, ld, {"%tid.x": lane}) for lane in range(32)]
        mw, ex = check_bank_conflicts(addrs, ld.access_bytes)
        print(f"[PTX -> {kname}] access_bytes={ld.access_bytes}, max_way={mw}, excess={ex}")
        assert (mw, ex) == (expect_way, expect_excess)

    print("\nALL PTX SLICER VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    run_validation_suite()
