#!/usr/bin/env python3
"""
TileCert v2 — Full NVPTX CFG / Multi-Thread Layout Verifier & Lean 4 Certificate Emitter

Upgrades the v1.5 straight-line PTX prototype to handle real compiled CUDA kernels:
  1. Full PTX Parser:
     - `.entry` & `.func`, static `.shared` (with exact byte sizes) & `.extern .shared`,
       inline PTX (`asm volatile`), multi-statement lines, nested `{}` blocks, labels,
       predicates `@%p` / `@!%p`, vector operands `{r0, r1, ...}`, `.shared::cta/.cluster`.
  2. Multi-Thread CTA/Warp CFG Simulator (`PtxCtaExecutor`):
     - Executes all threads of a warp/CTA across real loops (`bra`), branches, predicates,
       `bar.sync`, `shfl.sync`, `ld.shared`, `st.shared`, `ldmatrix`, `stmatrix`, `cp.async`,
       `cp.async.bulk.tensor` (TMA), `ld.global`, `st.global`, and full integer/bitwise PTX ISA
       (`add`, `sub`, `mul.{lo,hi,wide}`, `mad.{lo,hi,wide}`, `div`, `rem`, `shl`, `shr`,
       `shf.{l,r}`, `and`, `or`, `xor`, `not`, `lop3.b32`, `bfi`, `bfe`, `prmt`, `setp`, `selp`,
       `min`, `max`, `neg`, `abs`, `clz`, `popc`, `brev`, `cvt`, `cvta`).
     - Automatically verifies on every dynamic execution:
       * Predicated shared-memory bounds (`InBounds` per allocation, catching missing guards!)
       * Predicated global-memory bounds
       * Write-write collision / bijectivity check across threads & loop iterations
       * Multi-thread producer-consumer consistency (exact byte/element round-trip verification)
       * Hardware-faithful shared-memory bank conflicts (`b8/b16/b32/b64/b128`, `ldmatrix`,
         `stmatrix`, active lane masks, sub-warp phases, word-level broadcasts)
       * Global 32B-sector memory coalescing (`ld.global`, `st.global`, `cp.async`)
       * Host-side TMA descriptor conformance (`TmaDescriptorConfig`)
  3. Symbolic Bitvector Slice Extractor & Lean 4 Codegen (`extract_sym_expr`, `emit_lean_cert`):
     - Extracts simplified symbolic bitvector expressions from PTX address slices and emits
       machine-checkable Lean 4 certificate theorems targeting `TileCert.Hardware`.

Zero GPU required; validates generated PTX with NVIDIA `ptxas` when present.
"""

from __future__ import annotations

import math
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union


# ============================================================================
# 1. Data Structures & PTX Parser
# ============================================================================

@dataclass
class PtxInst:
    opcode: str
    dst: Optional[str]
    srcs: List[str]
    raw: str
    pred: Optional[str] = None
    line_no: int = 0
    is_label: bool = False
    label: Optional[str] = None


@dataclass
class SmemDecl:
    name: str
    elem_bytes: int
    count: int
    total_bytes: int
    is_extern: bool = False
    base_offset: int = 0


@dataclass
class ParamDecl:
    name: str
    ptype: str
    idx: int


@dataclass
class ParsedKernel:
    name: str
    params: List[ParamDecl]
    insts: List[PtxInst]
    labels: Dict[str, int]
    smem_decls: Dict[str, SmemDecl]
    const_decls: Dict[str, bytearray] = field(default_factory=dict)
    is_entry: bool = True
    ret_param: Optional[str] = None

    @property
    def param_names(self) -> List[str]:
        return [p.name for p in self.params]


@dataclass
class TmaDescriptorConfig:
    """Host-side `cuTensorMapEncodeTiled` descriptor parameters for cross-proxy verification."""
    arch: str                # "sm90" | "sm100"
    swizzle_mode: str        # "DISABLE" | "SW32" | "SW64" | "SW128" | "SW128_32B" | "SW128_64B"
    elem_bytes: int          # 1, 2, 4
    box_inner_elems: int     # contiguous inner box dimension in elements
    box_outer_elems: int     # outer box dimension (rows)
    smem_base_addr: int = 0

    def swizzle_bytes(self) -> int:
        return {
            "DISABLE": 16,
            "SW32": 32,
            "SW64": 64,
            "SW128": 128,
            "SW128_32B": 128,
            "SW128_64B": 128,
        }[self.swizzle_mode]

    def check(self) -> Tuple[bool, List[str]]:
        errs: List[str] = []
        if self.arch == "sm90" and self.swizzle_mode in ("SW128_32B", "SW128_64B"):
            errs.append(f"TMA mode {self.swizzle_mode} requires sm100 (Blackwell), not sm90")
        sw_b = self.swizzle_bytes()
        req_align = 16 if self.swizzle_mode == "DISABLE" else 8 * sw_b
        if self.smem_base_addr % req_align != 0:
            errs.append(
                f"TMA smem base {self.smem_base_addr} not aligned to {req_align}B "
                f"(8 * {sw_b}B for {self.swizzle_mode})"
            )
        inner_bytes = self.box_inner_elems * self.elem_bytes
        if self.swizzle_mode != "DISABLE":
            if inner_bytes % sw_b != 0 and inner_bytes > sw_b:
                errs.append(
                    f"TMA box inner bytes ({inner_bytes}B) not a multiple of swizzle span ({sw_b}B)"
                )
            if inner_bytes < sw_b and self.swizzle_mode != "DISABLE":
                errs.append(
                    f"TMA box inner bytes ({inner_bytes}B) < swizzle span ({sw_b}B) for {self.swizzle_mode}"
                )
        if self.box_outer_elems % 8 != 0 and self.swizzle_mode != "DISABLE":
            errs.append(
                f"TMA box outer dim ({self.box_outer_elems}) not a multiple of 8 rows for {self.swizzle_mode}"
            )
        return len(errs) == 0, errs

    def tma_byte_offset(self, row: int, col_elem: int) -> int:
        """Exact hardware TMA swizzled byte offset for (row, col_elem)."""
        byte_lin = row * (self.box_inner_elems * self.elem_bytes) + col_elem * self.elem_bytes
        if self.swizzle_mode == "DISABLE":
            return self.smem_base_addr + byte_lin
        # Exact CUTLASS/Hardware Swizzle<B, M, S> in byte space:
        sw_params = {
            "SW32": (1, 4, 3),
            "SW64": (2, 4, 3),
            "SW128": (3, 4, 3),
            "SW128_32B": (2, 5, 2),
            "SW128_64B": (1, 6, 1),
        }
        B, M, S = sw_params[self.swizzle_mode]
        bit_msk = (1 << B) - 1
        yyy_msk = bit_msk << (M + S)
        swz = byte_lin ^ ((byte_lin & yyy_msk) >> S)
        return self.smem_base_addr + swz


def _type_bytes(t: str) -> int:
    t = t.lstrip(".")
    if t in ("b8", "u8", "s8"):
        return 1
    if t in ("b16", "u16", "s16", "f16"):
        return 2
    if t in ("b32", "u32", "s32", "f32"):
        return 4
    if t in ("b64", "u64", "s64", "f64"):
        return 8
    if t in ("b128", "v4"):
        return 16
    return 4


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
        if any(t in opcode for t in (".u64", ".s64", ".b64", ".f64")):
            return 16
        if any(t in opcode for t in (".u32", ".s32", ".b32", ".f32")):
            return 8
        if any(t in opcode for t in (".u16", ".s16", ".b16", ".f16")):
            return 4
        if any(t in opcode for t in (".u8", ".s8", ".b8")):
            return 2
    if any(t in opcode for t in (".b128", ".v4.b32")):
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
            tok = "".join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        out.append(tok)
    return out


def _parse_addr_bracket(tok: str) -> Tuple[str, int]:
    inner = tok.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1].strip()
    m = re.match(r"^([%A-Za-z0-9_.$]+)\s*([+-])\s*(0x[0-9a-fA-F]+|\d+)$", inner)
    if m:
        reg = m.group(1)
        off = int(m.group(3), 0)
        return reg, (off if m.group(2) == "+" else -off)
    return inner, 0


def _parse_vec_regs(tok: str) -> List[str]:
    tok = tok.strip()
    if tok.startswith("{") and tok.endswith("}"):
        return [x.strip() for x in tok[1:-1].split(",") if x.strip()]
    return [tok]


def _strip_ptx_comments(ptx: str) -> str:
    # Remove /* ... */ block comments and // line comments
    ptx = re.sub(r"/\*.*?\*/", "", ptx, flags=re.S)
    return "\n".join(line.split("//")[0] for line in ptx.splitlines())


def _parse_smem_decl(ln: str) -> Optional[SmemDecl]:
    is_extern = ".extern" in ln
    m = re.match(
        r"^(?:\.extern\s+)?\.shared(?:\s+\.align\s+\d+)?\s+(\.[a-z0-9]+)\s+([A-Za-z0-9_.$]+)\s*(?:\[(\d*)\])?\s*;?$",
        ln,
    )
    if not m:
        return None
    eb = _type_bytes(m.group(1))
    name = m.group(2)
    cnt_str = m.group(3)
    if is_extern or cnt_str == "":
        return SmemDecl(name=name, elem_bytes=eb, count=0, total_bytes=0, is_extern=True)
    cnt = int(cnt_str) if cnt_str is not None else 1
    return SmemDecl(name=name, elem_bytes=eb, count=cnt, total_bytes=eb * cnt, is_extern=False)


def _parse_const_decl(ln: str) -> Optional[Tuple[str, bytearray]]:
    """Parse module-level `.global`/`.const` initialized byte/int arrays."""
    m = re.match(
        r"^(?:\.visible\s+)?\.(?:global|const)(?:\s+\.align\s+\d+)?\s+(\.[a-z0-9]+)\s+([A-Za-z0-9_.$]+)\s*\[(\d+)\]\s*=\s*\{([^}]*)\}\s*;?$",
        ln,
    )
    if not m:
        return None
    eb = _type_bytes(m.group(1))
    name = m.group(2)
    vals = [int(x.strip(), 0) for x in m.group(4).split(",") if x.strip()]
    buf = bytearray()
    mask = (1 << (8 * eb)) - 1
    for v in vals:
        buf.extend((v & mask).to_bytes(eb, "little"))
    return name, buf


def parse_ptx_module(ptx: str) -> Dict[str, ParsedKernel]:
    """Parse all `.entry` kernels and `.func` helpers from a PTX module."""
    clean = _strip_ptx_comments(ptx)
    lines = clean.splitlines()
    global_smem: Dict[str, SmemDecl] = {}
    global_consts: Dict[str, bytearray] = {}
    kernels: Dict[str, ParsedKernel] = {}

    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue

        # Module-level .shared / .extern .shared declarations
        if ln.startswith(".shared") or ln.startswith(".extern .shared"):
            decl = _parse_smem_decl(ln)
            if decl:
                global_smem[decl.name] = decl
            i += 1
            continue

        # Module-level .global / .const initialized lookup tables
        if ln.startswith((".global", ".const", ".visible .global", ".visible .const")):
            cdecl = _parse_const_decl(ln)
            if cdecl:
                global_consts[cdecl[0]] = cdecl[1]
            i += 1
            continue

        # Match `.visible .entry name(` or `.entry name(` or `.func ... name(`
        em = re.match(r"^(?:\.visible\s+|\.weak\s+)?\.entry\s+([A-Za-z0-9_.$]+)\s*\(", ln)
        fm = re.match(
            r"^(?:\.visible\s+|\.weak\s+)?\.func\s+(?:\([^)]*\)\s+)?([A-Za-z0-9_.$]+)\s*\(",
            ln,
        )
        if not em and not fm:
            i += 1
            continue

        is_entry = em is not None
        kname = em.group(1) if em else fm.group(1)  # type: ignore[union-attr]

        # Collect header up to opening '{' (skip forward declarations ending with ';')
        hdr_lines = [ln]
        while i < len(lines) and "{" not in lines[i] and ";" not in lines[i]:
            i += 1
            if i < len(lines):
                hdr_lines.append(lines[i].strip())
        if i >= len(lines):
            break
        if ";" in lines[i] and "{" not in lines[i]:
            i += 1
            continue

        hdr = " ".join(hdr_lines)
        # Extract params inside (...)
        pm_block = re.search(rf"{re.escape(kname)}\s*\(([^)]*)\)", hdr)
        params: List[ParamDecl] = []
        if pm_block:
            for idx, ptok in enumerate(pm_block.group(1).split(",")):
                ptok = ptok.strip()
                pm = re.search(r"\.param\s+(?:\.align\s+\d+\s+)?(\.[a-z0-9]+)\s+([A-Za-z0-9_.$]+)", ptok)
                if pm:
                    params.append(ParamDecl(name=pm.group(2), ptype=pm.group(1), idx=idx))

        # Collect body until matching '}'
        brace_pos = lines[i].find("{")
        first_rest = lines[i][brace_pos + 1 :]
        body_lines: List[Tuple[int, str]] = []
        depth = 1
        if first_rest.strip():
            depth += first_rest.count("{") - first_rest.count("}")
            if depth > 0:
                body_lines.append((i + 1, first_rest))
        i += 1
        while i < len(lines) and depth > 0:
            cur = lines[i]
            # Count braces carefully: `{ %r1, %r2 }` on instruction lines have balanced braces
            depth += cur.count("{") - cur.count("}")
            if depth > 0:
                body_lines.append((i + 1, cur))
            i += 1

        k = _parse_kernel_body(kname, params, body_lines, global_smem, is_entry)
        k.const_decls = {ck: bytearray(cv) for ck, cv in global_consts.items()}
        kernels[kname] = k

    return kernels


def _split_ptx_statements(line: str) -> List[str]:
    """Split a PTX line containing multiple `;`-separated statements (e.g. inline PTX)."""
    stmts: List[str] = []
    cur: List[str] = []
    brace = 0
    for ch in line:
        if ch == "{":
            # Bare block open `{` vs register vector `{ %r0, %r1 }`
            cur.append(ch)
            brace += 1
        elif ch == "}":
            cur.append(ch)
            brace = max(0, brace - 1)
        elif ch == ";" and brace == 0:
            s = "".join(cur).strip()
            if s:
                stmts.append(s)
            cur = []
        else:
            cur.append(ch)
    rem = "".join(cur).strip()
    if rem:
        stmts.append(rem)
    return stmts


def _parse_kernel_body(
    name: str,
    params: List[ParamDecl],
    body_lines: List[Tuple[int, str]],
    global_smem: Dict[str, SmemDecl],
    is_entry: bool,
) -> ParsedKernel:
    insts: List[PtxInst] = []
    labels: Dict[str, int] = {}
    smem_decls: Dict[str, SmemDecl] = {k: SmemDecl(**v.__dict__) for k, v in global_smem.items()}

    # Assign contiguous non-overlapping offsets to static shared symbols (aligned to 128B)
    next_smem_off = 0
    for decl in smem_decls.values():
        if not decl.is_extern:
            decl.base_offset = next_smem_off
            next_smem_off = (next_smem_off + max(decl.total_bytes, 16) + 127) & ~127

    for line_no, raw_line in body_lines:
        stripped = raw_line.strip()
        if not stripped or stripped in ("{", "}"):
            continue
        # Remove leading/trailing bare block braces from inline asm blocks `{ inst; }`
        if stripped.startswith("{") and not re.match(r"^\{\s*%", stripped):
            stripped = stripped[1:].strip()
        if stripped.endswith("}") and not re.search(r"%\w+\s*\}$", stripped):
            stripped = stripped[:-1].strip()
        if not stripped:
            continue

        for stmt in _split_ptx_statements(stripped):
            stmt = stmt.strip()
            if not stmt or stmt in ("{", "}"):
                continue

            # Labels (possibly followed by instruction on same line; never split `::` qualifiers like `shared::cta`)
            lm = re.match(r"^([A-Za-z0-9_.$]+):(?!:)\s*(.*)$", stmt)
            if lm and not stmt.startswith("."):
                lbl = lm.group(1)
                labels[lbl] = len(insts)
                insts.append(PtxInst(opcode="LABEL", dst=None, srcs=[], raw=lbl + ":", line_no=line_no, is_label=True, label=lbl))
                stmt = lm.group(2).strip()
                if not stmt:
                    continue

            # Local `.shared` declarations
            if stmt.startswith(".shared") or stmt.startswith(".extern .shared"):
                decl = _parse_smem_decl(stmt)
                if decl:
                    if not decl.is_extern:
                        decl.base_offset = next_smem_off
                        next_smem_off = (next_smem_off + max(decl.total_bytes, 16) + 127) & ~127
                    smem_decls[decl.name] = decl
                continue

            # Skip other directives (`.reg`, `.loc`, `.pragma`, `.param`, etc.)
            if stmt.startswith("."):
                continue

            pred = None
            pm = re.match(r"^(@!?%[A-Za-z0-9_]+)\s+(.*)$", stmt)
            if pm:
                pred = pm.group(1)
                stmt = pm.group(2).strip()

            parts = stmt.split(None, 1)
            if not parts:
                continue
            opcode = parts[0]
            ops = _split_operands(parts[1]) if len(parts) > 1 else []

            # Determine dst vs srcs depending on instruction class
            if opcode.startswith(("st.", "cp.async", "bra", "bar.", "barrier.", "fence.", "membar.", "ret", "exit", "trap", "stmatrix")):
                insts.append(PtxInst(opcode=opcode, dst=None, srcs=ops, raw=stmt, pred=pred, line_no=line_no))
            elif opcode.startswith("setp."):
                # setp can have 1 or 2 dst predicates (`%p1` or `%p1|%p2`)
                insts.append(PtxInst(opcode=opcode, dst=ops[0], srcs=ops[1:], raw=stmt, pred=pred, line_no=line_no))
            elif opcode.startswith("shfl."):
                # shfl.sync.idx.b32 dst[|pred], src, lane, clamp, mask
                insts.append(PtxInst(opcode=opcode, dst=ops[0], srcs=ops[1:], raw=stmt, pred=pred, line_no=line_no))
            else:
                dst = ops[0] if ops else None
                srcs = ops[1:] if len(ops) > 1 else []
                insts.append(PtxInst(opcode=opcode, dst=dst, srcs=srcs, raw=stmt, pred=pred, line_no=line_no))

    return ParsedKernel(
        name=name,
        params=params,
        insts=insts,
        labels=labels,
        smem_decls=smem_decls,
        is_entry=is_entry,
    )


# ============================================================================
# 2. Hardware-Faithful Bank Conflict & Global 32B-Sector Coalescing Models
# ============================================================================

@dataclass
class BankConflictEvent:
    warp_id: int
    epoch: int
    pc: int
    opcode: str
    access_bytes: int
    active_lanes: int
    max_way: int
    excess_wavefronts: int
    first_witness: Optional[Tuple[int, int, int, int, int, int]] = None  # (phase, l1, l2, bank, a1, a2)


@dataclass
class CoalesceEvent:
    warp_id: int
    epoch: int
    pc: int
    opcode: str
    access_bytes: int
    active_lanes: int
    touched_sectors: int
    optimal_sectors: int


@dataclass
class OobEvent:
    space: str  # "shared" | "global"
    tid: int
    pc: int
    opcode: str
    byte_addr: int
    access_bytes: int
    limit_bytes: int


@dataclass
class CollisionEvent:
    epoch: int
    byte_addr: int
    writer1: Tuple[int, int, int]  # (tid, pc, hit)
    writer2: Tuple[int, int, int]  # (tid, pc, hit)


def check_warp_bank_conflicts(
    lane_addrs: Dict[int, int],
    access_bytes: int,
) -> Tuple[int, int, Optional[Tuple[int, int, int, int, int, int]]]:
    """
    Hardware-faithful shared-memory bank-conflict model:
      - b8/b16/b32: 1 phase × 32 lanes × 1 bank/lane
      - b64:        2 phases × 16 lanes × 2 banks/lane
      - b128/ldm:   4 phases ×  8 lanes × 4 banks/lane
      - Word-level broadcasts (`addr // 4` identical) are conflict-free.
      - Inactive lanes (missing from `lane_addrs`) do not participate.
    """
    if not lane_addrs:
        return 1, 0, None
    phase_lanes = 32 if access_bytes <= 4 else (16 if access_bytes == 8 else 8)
    words_per_lane = max(1, access_bytes // 4)
    max_way = 1
    excess = 0
    first_wit = None
    for p in range(32 // phase_lanes):
        bank_words: Dict[int, Dict[int, Tuple[int, int]]] = {}
        for l in range(p * phase_lanes, (p + 1) * phase_lanes):
            if l not in lane_addrs:
                continue
            base = lane_addrs[l]
            for w in range(words_per_lane):
                byte_a = base + 4 * w
                word = byte_a // 4
                bank = word % 32
                entries = bank_words.setdefault(bank, {})
                if word not in entries:
                    if entries and first_wit is None:
                        other_l, other_a = next(iter(entries.values()))
                        first_wit = (p, other_l, l, bank, other_a, byte_a)
                    entries[word] = (l, byte_a)
        if bank_words:
            pmw = max(len(ws) for ws in bank_words.values())
            max_way = max(max_way, pmw)
            excess += pmw - 1
    return max_way, excess, first_wit


def check_warp_global_coalescing(
    lane_addrs: Dict[int, int],
    access_bytes: int,
) -> Tuple[int, int]:
    """
    Hardware-faithful 32-byte sector global coalescing model:
      - Counts distinct 32B sectors `[addr // 32 .. (addr + access_bytes - 1) // 32]`
        touched by active lanes in the warp.
      - Computes optimal lower bound `ceil(len(unique_bytes) / 32)`.
    """
    if not lane_addrs:
        return 0, 0
    sectors: Set[int] = set()
    min_a = min(lane_addrs.values())
    max_a = max(a + access_bytes for a in lane_addrs.values())
    total_active_bytes = len(lane_addrs) * access_bytes
    for base in lane_addrs.values():
        s0 = base // 32
        s1 = (base + access_bytes - 1) // 32
        for s in range(s0, s1 + 1):
            sectors.add(s)
    # Optimal assumes contiguous packing of the active lanes' accessed bytes (capped by span if broadcast)
    unique_words = len({(base + i) for base in lane_addrs.values() for i in range(access_bytes)})
    opt = max(1, (unique_words + 31) // 32)
    return len(sectors), opt


# ============================================================================
# 3. Full PTX Integer / Bitwise / Float Helper Functions
# ============================================================================

def _to_signed(v: int, bits: int) -> int:
    mask = (1 << bits) - 1
    v &= mask
    if v & (1 << (bits - 1)):
        return v - (1 << bits)
    return v


def _c_div(a: int, b: int) -> int:
    """C/PTX signed integer division (truncates toward zero)."""
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _c_rem(a: int, b: int) -> int:
    """C/PTX signed integer remainder (matches `a - _c_div(a, b) * b`)."""
    if b == 0:
        return 0
    return a - _c_div(a, b) * b


def _eval_lop3(a: int, b: int, c: int, imm: int) -> int:
    res = 0
    for bit in range(32):
        idx = (((a >> bit) & 1) << 2) | (((b >> bit) & 1) << 1) | ((c >> bit) & 1)
        if (imm >> idx) & 1:
            res |= 1 << bit
    return res


def _eval_prmt(a: int, b: int, sel: int) -> int:
    """Default mode PTX `prmt.b32`: selects 4 bytes from `{a[0..3], b[0..3]}`."""
    src = [(a >> (8 * k)) & 0xFF for k in range(4)] + [(b >> (8 * k)) & 0xFF for k in range(4)]
    out = 0
    for i in range(4):
        nib = (sel >> (4 * i)) & 0xF
        idx = nib & 0x7
        byte = src[idx]
        if nib & 0x8:
            byte = 0xFF if (byte & 0x80) else 0x00
        out |= byte << (8 * i)
    return out


def _op_bits_and_signed(opcode: str) -> Tuple[int, bool]:
    parts = opcode.split(".")
    for p in reversed(parts):
        if p in ("s64",):
            return 64, True
        if p in ("u64", "b64", "f64"):
            return 64, False
        if p in ("s32",):
            return 32, True
        if p in ("u32", "b32", "f32"):
            return 32, False
        if p in ("s16",):
            return 16, True
        if p in ("u16", "b16", "f16"):
            return 16, False
        if p in ("s8",):
            return 8, True
        if p in ("u8", "b8"):
            return 8, False
    return 32, False


def _f32_from_bits(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_bits(x: float) -> int:
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


# ============================================================================
# 4. Multi-Thread CTA/Warp PTX CFG Simulator
# ============================================================================

@dataclass
class ThreadState:
    tid_x: int
    tid_y: int
    tid_z: int
    flat_tid: int
    pc: int = 0
    regs: Dict[str, int] = field(default_factory=dict)
    preds: Dict[str, bool] = field(default_factory=dict)
    local_mem: bytearray = field(default_factory=lambda: bytearray(4096))
    exited: bool = False
    at_barrier: bool = False
    steps: int = 0


@dataclass
class RaceEvent:
    kind: str  # "RAW" | "WAR"
    epoch: int
    byte_addr: int
    actor1: Tuple[int, int]  # (tid, pc)
    actor2: Tuple[int, int]  # (tid, pc)


@dataclass
class BarrierDeadlockEvent:
    pc: int
    arrived_tids: List[int]
    exited_tids: List[int]


@dataclass
class CtaTraceReport:
    kernel_name: str
    block_dim: Tuple[int, int, int]
    smem_limit_bytes: int
    total_steps: int
    epochs: int
    smem_oobs: List[OobEvent] = field(default_factory=list)
    gmem_oobs: List[OobEvent] = field(default_factory=list)
    smem_collisions: List[CollisionEvent] = field(default_factory=list)
    smem_races: List[RaceEvent] = field(default_factory=list)
    barrier_deadlocks: List[BarrierDeadlockEvent] = field(default_factory=list)
    local_spill_events: int = 0
    bank_conflicts: List[BankConflictEvent] = field(default_factory=list)
    coalesce_events: List[CoalesceEvent] = field(default_factory=list)
    smem_final: bytearray = field(default_factory=bytearray)
    gmem_buffers: Dict[str, bytearray] = field(default_factory=dict)
    all_smem_events: int = 0
    max_bank_way: int = 1
    total_excess_wavefronts: int = 0

    @property
    def has_oob(self) -> bool:
        return bool(self.smem_oobs or self.gmem_oobs)

    @property
    def has_collisions(self) -> bool:
        return bool(self.smem_collisions)

    @property
    def has_races(self) -> bool:
        return bool(self.smem_races)

    @property
    def has_deadlock(self) -> bool:
        return bool(self.barrier_deadlocks)

    @property
    def bank_conflict_free(self) -> bool:
        return self.max_bank_way <= 1

    def summary(self) -> str:
        return (
            f"kernel={self.kernel_name} block={self.block_dim} smem_events={self.all_smem_events} "
            f"smem_oobs={len(self.smem_oobs)} gmem_oobs={len(self.gmem_oobs)} "
            f"collisions={len(self.smem_collisions)} races={len(self.smem_races)} "
            f"deadlocks={len(self.barrier_deadlocks)} spills={self.local_spill_events} "
            f"max_bank_way={self.max_bank_way} excess_wf={self.total_excess_wavefronts}"
        )


class PtxCtaExecutor:
    """
    Executes a full CTA (warp or warpgroup) over a parsed PTX kernel with:
      - Loops (`bra`), conditionals (`setp`, `@%p`, `@!%p`, `selp`)
      - Lockstep warp-level collective ops (`ldmatrix`, `stmatrix`, `shfl.sync`)
      - CTA barriers (`bar.sync` / `barrier.sync`)
      - Shared & global memory bounds, write-write collision, bank-conflict,
        and 32B-sector global coalescing instrumentation.
    """

    # Virtual address tags so generic pointers can distinguish shared, local, and global buffers
    SMEM_VA_BASE = 0x1000_0000_0000_0000
    LMEM_VA_BASE = 0x1800_0000_0000_0000
    GMEM_VA_STEP = 0x0100_0000_0000_0000

    def __init__(
        self,
        kernel: ParsedKernel,
        block_dim: Tuple[int, int, int] = (32, 1, 1),
        grid_dim: Tuple[int, int, int] = (1, 1, 1),
        cta_id: Tuple[int, int, int] = (0, 0, 0),
        smem_bytes: Optional[int] = None,
        params: Optional[Dict[str, int]] = None,
        gmem_buffers: Optional[Dict[str, bytearray]] = None,
        max_steps_per_thread: int = 20000,
        track_collisions: bool = True,
        smem_init: Optional[bytes] = None,
    ):
        self.kernel = kernel
        self.block_dim = block_dim
        self.grid_dim = grid_dim
        self.cta_id = cta_id
        self.max_steps = max_steps_per_thread
        self.track_collisions = track_collisions

        # Compute static shared memory footprint
        max_static = 0
        for d in kernel.smem_decls.values():
            if not d.is_extern:
                max_static = max(max_static, d.base_offset + d.total_bytes)
        self.smem_limit = smem_bytes if smem_bytes is not None else max(max_static, 4096)
        # Allocate extra guard space so simulator does not crash on OOB (we record exact OobEvent!)
        self.smem_alloc_size = self.smem_limit + 65536
        self.smem = bytearray(self.smem_alloc_size)
        if smem_init:
            n = min(len(smem_init), len(self.smem))
            self.smem[:n] = smem_init[:n]

        # Global memory buffers keyed by param name or buffer name
        self.gmem_map: Dict[int, Tuple[str, bytearray]] = {}
        self.param_values: Dict[str, int] = {}
        self.gmem_buffers: Dict[str, bytearray] = {}
        next_va = 0x2000_0000_0000_0000
        # Register module-level .global/.const initialized arrays in virtual address space
        for cname, cbuf in kernel.const_decls.items():
            self.gmem_map[next_va] = (cname, cbuf)
            self.param_values[cname] = next_va
            next_va += self.GMEM_VA_STEP
        if gmem_buffers:
            for bname, buf in gmem_buffers.items():
                self.gmem_buffers[bname] = buf
                self.gmem_map[next_va] = (bname, buf)
                self.param_values[bname] = next_va
                next_va += self.GMEM_VA_STEP
        if params:
            for k, v in params.items():
                self.param_values[k] = v

        # Build threads
        bx, by, bz = block_dim
        self.threads: List[ThreadState] = []
        fid = 0
        for z in range(bz):
            for y in range(by):
                for x in range(bx):
                    self.threads.append(ThreadState(tid_x=x, tid_y=y, tid_z=z, flat_tid=fid))
                    fid += 1
        self.num_threads = len(self.threads)

        # Instrumentation state
        self.epoch = 0
        self.smem_oobs: List[OobEvent] = []
        self.gmem_oobs: List[OobEvent] = []
        self.smem_collisions: List[CollisionEvent] = []
        self.smem_races: List[RaceEvent] = []
        self.barrier_deadlocks: List[BarrierDeadlockEvent] = []
        self.local_spill_events: int = 0
        self.bank_conflicts: List[BankConflictEvent] = []
        self.coalesce_events: List[CoalesceEvent] = []
        self.epoch_writers: Dict[int, Tuple[int, int, int]] = {}  # byte_addr -> (tid, pc, hit)
        self.epoch_readers: Dict[int, Tuple[int, int]] = {}       # byte_addr -> (tid, pc)
        self.all_smem_events = 0

        # Track per-(warp_id, epoch, pc, dyn_count) lane addresses for warp-level bank/coalescing analysis
        self._warp_smem_log: Dict[Tuple[int, int, int, int], Tuple[str, int, Dict[int, int]]] = {}
        self._warp_gmem_log: Dict[Tuple[int, int, int, int], Tuple[str, int, Dict[int, int]]] = {}
        self._thread_pc_hits: List[Dict[int, int]] = [{} for _ in range(self.num_threads)]

    def _resolve_gmem(self, addr: int) -> Optional[Tuple[str, bytearray, int]]:
        for base_va, (name, buf) in self.gmem_map.items():
            if base_va <= addr < base_va + self.GMEM_VA_STEP:
                return name, buf, addr - base_va
        return None

    def _to_smem_offset(self, addr: int) -> int:
        if addr >= self.SMEM_VA_BASE and addr < self.SMEM_VA_BASE + self.GMEM_VA_STEP:
            return addr - self.SMEM_VA_BASE
        # Signed 32-bit negative offset wraps around 0x100000000
        if addr >= 0x8000_0000 and addr < 0x1_0000_0000:
            return addr - 0x1_0000_0000
        return addr

    def _to_lmem_offset(self, addr: int) -> int:
        if self.LMEM_VA_BASE <= addr < self.LMEM_VA_BASE + self.GMEM_VA_STEP:
            return addr - self.LMEM_VA_BASE
        return addr

    def _is_lmem_va(self, addr: int) -> bool:
        return self.LMEM_VA_BASE <= addr < self.LMEM_VA_BASE + self.GMEM_VA_STEP

    def _read_lmem(self, th: ThreadState, addr: int, nbytes: int) -> bytes:
        self.local_spill_events += 1
        off = self._to_lmem_offset(addr)
        if off < 0:
            return bytes(nbytes)
        if off + nbytes > len(th.local_mem):
            th.local_mem.extend(bytearray(off + nbytes - len(th.local_mem)))
        return bytes(th.local_mem[off : off + nbytes])

    def _write_lmem(self, th: ThreadState, addr: int, data: bytes) -> None:
        self.local_spill_events += 1
        off = self._to_lmem_offset(addr)
        if off < 0:
            return
        if off + len(data) > len(th.local_mem):
            th.local_mem.extend(bytearray(off + len(data) - len(th.local_mem)))
        th.local_mem[off : off + len(data)] = data

    def _read_smem(self, tid: int, pc: int, opcode: str, addr: int, nbytes: int) -> bytes:
        off = self._to_smem_offset(addr)
        self.all_smem_events += 1
        self._record_warp_smem(tid, pc, opcode, off, nbytes)
        if off < 0 or off + nbytes > self.smem_limit:
            self.smem_oobs.append(OobEvent("shared", tid, pc, opcode, off, nbytes, self.smem_limit))
            if off < 0 or off + nbytes > len(self.smem):
                return bytes(nbytes)
        if off >= 0:
            for b in range(off, off + nbytes):
                if b in self.epoch_writers:
                    w_tid, w_pc, _ = self.epoch_writers[b]
                    if w_tid != tid:
                        self.smem_races.append(RaceEvent("RAW", self.epoch, b, (w_tid, w_pc), (tid, pc)))
                if b not in self.epoch_readers:
                    self.epoch_readers[b] = (tid, pc)
        return bytes(self.smem[off : off + nbytes])

    def _write_smem(self, tid: int, pc: int, opcode: str, addr: int, data: bytes) -> None:
        off = self._to_smem_offset(addr)
        nbytes = len(data)
        self.all_smem_events += 1
        self._record_warp_smem(tid, pc, opcode, off, nbytes)
        if off < 0 or off + nbytes > self.smem_limit:
            self.smem_oobs.append(OobEvent("shared", tid, pc, opcode, off, nbytes, self.smem_limit))
        if off >= 0:
            for b in range(off, off + nbytes):
                if b in self.epoch_readers:
                    r_tid, r_pc = self.epoch_readers[b]
                    if r_tid != tid:
                        self.smem_races.append(RaceEvent("WAR", self.epoch, b, (r_tid, r_pc), (tid, pc)))
        if self.track_collisions and off >= 0:
            hit = self._thread_pc_hits[tid].get(pc, 0)
            cur_writer = (tid, pc, hit)
            for b in range(off, off + nbytes):
                if b in self.epoch_writers:
                    prev = self.epoch_writers[b]
                    if prev != cur_writer:
                        self.smem_collisions.append(CollisionEvent(self.epoch, b, prev, cur_writer))
                else:
                    self.epoch_writers[b] = cur_writer
        if 0 <= off and off + nbytes <= len(self.smem):
            self.smem[off : off + nbytes] = data

    def _read_gmem(self, tid: int, pc: int, opcode: str, addr: int, nbytes: int) -> bytes:
        res = self._resolve_gmem(addr)
        if res is None:
            self.gmem_oobs.append(OobEvent("global", tid, pc, opcode, addr, nbytes, 0))
            return bytes(nbytes)
        _, buf, off = res
        self._record_warp_gmem(tid, pc, opcode, off, nbytes)
        if off < 0 or off + nbytes > len(buf):
            self.gmem_oobs.append(OobEvent("global", tid, pc, opcode, off, nbytes, len(buf)))
            return bytes(nbytes)
        return bytes(buf[off : off + nbytes])

    def _write_gmem(self, tid: int, pc: int, opcode: str, addr: int, data: bytes) -> None:
        res = self._resolve_gmem(addr)
        nbytes = len(data)
        if res is None:
            self.gmem_oobs.append(OobEvent("global", tid, pc, opcode, addr, nbytes, 0))
            return
        _, buf, off = res
        self._record_warp_gmem(tid, pc, opcode, off, nbytes)
        if off < 0 or off + nbytes > len(buf):
            self.gmem_oobs.append(OobEvent("global", tid, pc, opcode, off, nbytes, len(buf)))
            return
        buf[off : off + nbytes] = data

    def _record_warp_smem(self, tid: int, pc: int, opcode: str, byte_off: int, nbytes: int) -> None:
        warp_id = tid // 32
        lane = tid % 32
        hit = self._thread_pc_hits[tid].get(pc, 0)
        key = (warp_id, self.epoch, pc, hit)
        if key not in self._warp_smem_log:
            self._warp_smem_log[key] = (opcode, nbytes, {})
        self._warp_smem_log[key][2][lane] = byte_off

    def _record_warp_gmem(self, tid: int, pc: int, opcode: str, byte_off: int, nbytes: int) -> None:
        warp_id = tid // 32
        lane = tid % 32
        hit = self._thread_pc_hits[tid].get(pc, 0)
        key = (warp_id, self.epoch, pc, hit)
        if key not in self._warp_gmem_log:
            self._warp_gmem_log[key] = (opcode, nbytes, {})
        self._warp_gmem_log[key][2][lane] = byte_off

    def _eval_tok(self, th: ThreadState, tok: str) -> int:
        tok = tok.strip()
        if tok == "%tid.x":
            return th.tid_x
        if tok == "%tid.y":
            return th.tid_y
        if tok == "%tid.z":
            return th.tid_z
        if tok == "%ntid.x":
            return self.block_dim[0]
        if tok == "%ntid.y":
            return self.block_dim[1]
        if tok == "%ntid.z":
            return self.block_dim[2]
        if tok == "%ctaid.x":
            return self.cta_id[0]
        if tok == "%ctaid.y":
            return self.cta_id[1]
        if tok == "%ctaid.z":
            return self.cta_id[2]
        if tok == "%nctaid.x":
            return self.grid_dim[0]
        if tok == "%nctaid.y":
            return self.grid_dim[1]
        if tok == "%nctaid.z":
            return self.grid_dim[2]
        if tok == "%laneid":
            return th.flat_tid % 32
        if tok == "%warpid":
            return th.flat_tid // 32
        if tok == "%nwarpid":
            return (self.num_threads + 31) // 32
        if tok == "%lanemask_lt":
            return (1 << (th.flat_tid % 32)) - 1
        if tok == "%lanemask_le":
            return (1 << ((th.flat_tid % 32) + 1)) - 1
        if tok == "%lanemask_eq":
            return 1 << (th.flat_tid % 32)
        if tok in th.regs:
            return th.regs[tok]
        if tok in th.preds:
            return 1 if th.preds[tok] else 0
        if tok in self.kernel.smem_decls:
            return self.kernel.smem_decls[tok].base_offset
        if tok in self.param_values:
            return self.param_values[tok]
        if tok.startswith("[") and tok.endswith("]"):
            reg, off = _parse_addr_bracket(tok)
            return self._eval_tok(th, reg) + off
        # Float hex literal `0f3f800000`
        if re.match(r"^0[fF][0-9a-fA-F]{8}$", tok):
            return int(tok[2:], 16)
        if re.match(r"^0[dD][0-9a-fA-F]{16}$", tok):
            return int(tok[2:], 16)
        if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)[uU]?$", tok):
            return int(tok.rstrip("uU"), 0) & 0xFFFFFFFFFFFFFFFF
        if tok == "_":
            return 0
        # Default fallback for uninitialized local regs / unknown params
        return 0

    def _eval_pred(self, th: ThreadState, pred: Optional[str]) -> bool:
        if pred is None:
            return True
        neg = pred.startswith("@!")
        reg = pred[2:] if neg else pred[1:]
        val = th.preds.get(reg, False)
        return (not val) if neg else val

    def _step_thread(self, th: ThreadState) -> Optional[str]:
        """
        Execute one instruction for thread `th`.
        Returns:
          - None: normal step
          - "BARRIER": thread hit `bar.sync`
          - "WARP_SYNC": thread hit warp-collective (`ldmatrix`/`stmatrix`/`shfl.sync`)
          - "EXIT": thread terminated
        """
        if th.exited or th.pc >= len(self.kernel.insts):
            th.exited = True
            return "EXIT"

        inst = self.kernel.insts[th.pc]
        if inst.is_label:
            th.pc += 1
            return None

        th.steps += 1
        if th.steps > self.max_steps:
            raise RuntimeError(f"Thread {th.flat_tid} exceeded max_steps={self.max_steps} at pc={th.pc} ({inst.raw})")

        if not self._eval_pred(th, inst.pred):
            th.pc += 1
            return None

        op = inst.opcode
        base_op = op.split(".")[0]

        # Barriers & warp collectives pause for lockstep execution
        if base_op in ("bar", "barrier"):
            th.at_barrier = True
            th.pc += 1
            return "BARRIER"
        if base_op in ("ldmatrix", "stmatrix", "shfl"):
            return "WARP_SYNC"

        pc = th.pc
        self._thread_pc_hits[th.flat_tid][pc] = self._thread_pc_hits[th.flat_tid].get(pc, 0) + 1

        if base_op in ("ret", "exit"):
            th.exited = True
            return "EXIT"
        if base_op == "trap":
            raise RuntimeError(f"PTX trap executed by tid={th.flat_tid} at pc={pc}")
        if base_op in ("fence", "membar", "prefetch", "prefetchu", "nanosleep"):
            th.pc += 1
            return None
        if base_op == "bra":
            tgt = inst.srcs[0].strip()
            th.pc = self.kernel.labels[tgt]
            return None

        # Memory operations
        if op.startswith("ld.param"):
            pname = inst.srcs[0].strip().strip("[]")
            if pname in self.param_values:
                th.regs[inst.dst] = self.param_values[pname]  # type: ignore[index]
            else:
                # Try positional param lookup if caller passed "param_0" or arg index
                th.regs[inst.dst] = self._eval_tok(th, inst.srcs[0])  # type: ignore[index]
            th.pc += 1
            return None

        if op.startswith(("ld.shared", "ld.volatile.shared")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            raw_b = self._read_smem(th.flat_tid, pc, op, addr, nbytes)
            dsts = _parse_vec_regs(inst.dst or "")
            elem_b = max(1, nbytes // len(dsts))
            for k, r in enumerate(dsts):
                if r != "_":
                    th.regs[r] = int.from_bytes(raw_b[k * elem_b : (k + 1) * elem_b], "little")
            th.pc += 1
            return None

        if op.startswith(("st.shared", "st.volatile.shared")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            val_regs = _parse_vec_regs(inst.srcs[1])
            elem_b = max(1, nbytes // len(val_regs))
            buf = bytearray()
            for r in val_regs:
                v = self._eval_tok(th, r) & ((1 << (8 * elem_b)) - 1)
                buf.extend(v.to_bytes(elem_b, "little"))
            self._write_smem(th.flat_tid, pc, op, addr, bytes(buf))
            th.pc += 1
            return None

        if op.startswith(("ld.local", "ld.volatile.local")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            raw_b = self._read_lmem(th, addr, nbytes)
            dsts = _parse_vec_regs(inst.dst or "")
            elem_b = max(1, nbytes // len(dsts))
            for k, r in enumerate(dsts):
                if r != "_":
                    th.regs[r] = int.from_bytes(raw_b[k * elem_b : (k + 1) * elem_b], "little")
            th.pc += 1
            return None

        if op.startswith(("st.local", "st.volatile.local")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            val_regs = _parse_vec_regs(inst.srcs[1])
            elem_b = max(1, nbytes // len(val_regs))
            buf = bytearray()
            for r in val_regs:
                v = self._eval_tok(th, r) & ((1 << (8 * elem_b)) - 1)
                buf.extend(v.to_bytes(elem_b, "little"))
            self._write_lmem(th, addr, bytes(buf))
            th.pc += 1
            return None

        if op.startswith(("ld.global", "ld.volatile.global", "ld.nc.global")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            raw_b = self._read_gmem(th.flat_tid, pc, op, addr, nbytes)
            dsts = _parse_vec_regs(inst.dst or "")
            elem_b = max(1, nbytes // len(dsts))
            for k, r in enumerate(dsts):
                if r != "_":
                    th.regs[r] = int.from_bytes(raw_b[k * elem_b : (k + 1) * elem_b], "little")
            th.pc += 1
            return None

        if op.startswith(("st.global", "st.volatile.global")):
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            val_regs = _parse_vec_regs(inst.srcs[1])
            elem_b = max(1, nbytes // len(val_regs))
            buf = bytearray()
            for r in val_regs:
                v = self._eval_tok(th, r) & ((1 << (8 * elem_b)) - 1)
                buf.extend(v.to_bytes(elem_b, "little"))
            self._write_gmem(th.flat_tid, pc, op, addr, bytes(buf))
            th.pc += 1
            return None

        # Generic ld/st (dispatches to global, local, or shared based on VA tag!)
        if base_op == "ld":
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            if self._resolve_gmem(addr) is not None:
                raw_b = self._read_gmem(th.flat_tid, pc, op, addr, nbytes)
            elif self._is_lmem_va(addr):
                raw_b = self._read_lmem(th, addr, nbytes)
            else:
                raw_b = self._read_smem(th.flat_tid, pc, op, addr, nbytes)
            dsts = _parse_vec_regs(inst.dst or "")
            elem_b = max(1, nbytes // len(dsts))
            for k, r in enumerate(dsts):
                if r != "_":
                    th.regs[r] = int.from_bytes(raw_b[k * elem_b : (k + 1) * elem_b], "little")
            th.pc += 1
            return None

        if base_op == "st":
            nbytes = _access_bytes_from_opcode(op)
            addr = self._eval_tok(th, inst.srcs[0])
            val_regs = _parse_vec_regs(inst.srcs[1])
            elem_b = max(1, nbytes // len(val_regs))
            buf = bytearray()
            for r in val_regs:
                v = self._eval_tok(th, r) & ((1 << (8 * elem_b)) - 1)
                buf.extend(v.to_bytes(elem_b, "little"))
            if self._resolve_gmem(addr) is not None:
                self._write_gmem(th.flat_tid, pc, op, addr, bytes(buf))
            elif self._is_lmem_va(addr):
                self._write_lmem(th, addr, bytes(buf))
            else:
                self._write_smem(th.flat_tid, pc, op, addr, bytes(buf))
            th.pc += 1
            return None

        if op.startswith("cp.async.commit_group") or op.startswith("cp.async.wait"):
            th.pc += 1
            return None

        if op.startswith("cp.async") and "bulk" not in op:
            smem_addr = self._eval_tok(th, inst.srcs[0])
            gmem_addr = self._eval_tok(th, inst.srcs[1])
            nbytes = self._eval_tok(th, inst.srcs[2]) if len(inst.srcs) >= 3 else 16
            src_size = self._eval_tok(th, inst.srcs[3]) if len(inst.srcs) >= 4 else nbytes
            raw_b = bytearray(nbytes)
            if src_size > 0:
                got = self._read_gmem(th.flat_tid, pc, op, gmem_addr, min(nbytes, src_size))
                raw_b[: len(got)] = got
            self._write_smem(th.flat_tid, pc, op, smem_addr, bytes(raw_b))
            th.pc += 1
            return None

        # ALU & Bitwise operations
        bits, signed = _op_bits_and_signed(op)
        mask = (1 << bits) - 1

        if base_op == "mov":
            dsts = _parse_vec_regs(inst.dst or "")
            srcs = _parse_vec_regs(inst.srcs[0])
            if len(dsts) == 2 and len(srcs) == 1:
                half_b = bits // 2
                hmask = (1 << half_b) - 1
                v = self._eval_tok(th, srcs[0])
                th.regs[dsts[0]] = v & hmask
                th.regs[dsts[1]] = (v >> half_b) & hmask
            elif len(dsts) == 1 and len(srcs) == 2:
                half_b = bits // 2
                hmask = (1 << half_b) - 1
                lo = self._eval_tok(th, srcs[0]) & hmask
                hi = self._eval_tok(th, srcs[1]) & hmask
                th.regs[dsts[0]] = lo | (hi << half_b)
            elif len(dsts) == 4 and len(srcs) == 1:
                q_b = bits // 4
                qmask = (1 << q_b) - 1
                v = self._eval_tok(th, srcs[0])
                for k, r in enumerate(dsts):
                    th.regs[r] = (v >> (q_b * k)) & qmask
            elif len(dsts) == 1 and len(srcs) == 4:
                q_b = bits // 4
                qmask = (1 << q_b) - 1
                v = 0
                for k, r in enumerate(srcs):
                    v |= (self._eval_tok(th, r) & qmask) << (q_b * k)
                th.regs[dsts[0]] = v
            else:
                v = self._eval_tok(th, inst.srcs[0])
                if ".pred" in op:
                    th.preds[inst.dst] = bool(v)  # type: ignore[index]
                else:
                    th.regs[inst.dst] = v & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "cvta":
            v = self._eval_tok(th, inst.srcs[0])
            if ".to.shared" in op:
                th.regs[inst.dst] = self._to_smem_offset(v) & mask  # type: ignore[index]
            elif ".shared" in op:
                th.regs[inst.dst] = self.SMEM_VA_BASE + self._to_smem_offset(v)  # type: ignore[index]
            elif ".to.local" in op:
                th.regs[inst.dst] = self._to_lmem_offset(v) & mask  # type: ignore[index]
            elif ".local" in op:
                th.regs[inst.dst] = self.LMEM_VA_BASE + self._to_lmem_offset(v)  # type: ignore[index]
            else:
                th.regs[inst.dst] = v & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "cvt":
            parts = op.split(".")
            # cvt[.rnd][.sat].dtype.atype
            atype = parts[-1]
            dtype = parts[-2]
            src_bits = _type_bytes(atype) * 8
            dst_bits = _type_bytes(dtype) * 8
            v = self._eval_tok(th, inst.srcs[0])
            if atype.startswith("f") and dtype.startswith(("s", "u")):
                fv = _f32_from_bits(v)
                iv = int(fv)
                th.regs[inst.dst] = iv & ((1 << dst_bits) - 1)  # type: ignore[index]
            elif dtype.startswith("f") and atype.startswith(("s", "u")):
                iv = _to_signed(v, src_bits) if atype.startswith("s") else (v & ((1 << src_bits) - 1))
                th.regs[inst.dst] = _f32_to_bits(float(iv))  # type: ignore[index]
            else:
                if atype.startswith("s"):
                    sv = _to_signed(v, src_bits)
                    th.regs[inst.dst] = sv & ((1 << dst_bits) - 1)  # type: ignore[index]
                else:
                    th.regs[inst.dst] = (v & ((1 << src_bits) - 1)) & ((1 << dst_bits) - 1)  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "setp":
            parts = op.split(".")
            cmp_op = parts[1]
            # Optional boolean combiner: `setp.lt.and.s32`
            bool_op = parts[2] if len(parts) >= 4 and parts[2] in ("and", "or", "xor") else None
            a_raw = self._eval_tok(th, inst.srcs[0])
            b_raw = self._eval_tok(th, inst.srcs[1])
            if ".f32" in op:
                a = _f32_from_bits(a_raw)
                b = _f32_from_bits(b_raw)
            elif signed:
                a = _to_signed(a_raw, bits)
                b = _to_signed(b_raw, bits)
            else:
                a = a_raw & mask
                b = b_raw & mask
            if cmp_op in ("eq", "equ"):
                res = a == b
            elif cmp_op in ("ne", "neu"):
                res = a != b
            elif cmp_op in ("lt", "lo", "ltu"):
                res = a < b
            elif cmp_op in ("le", "ls", "leu"):
                res = a <= b
            elif cmp_op in ("gt", "hi", "gtu"):
                res = a > b
            elif cmp_op in ("ge", "hs", "geu"):
                res = a >= b
            else:
                raise NotImplementedError(f"Unsupported setp comparator: {op}")
            if bool_op is not None and len(inst.srcs) >= 3:
                c_tok = inst.srcs[2].strip()
                c_neg = c_tok.startswith("!")
                c_reg = c_tok[1:] if c_neg else c_tok
                c_val = th.preds.get(c_reg, False)
                if c_neg:
                    c_val = not c_val
                if bool_op == "and":
                    res = res and c_val
                elif bool_op == "or":
                    res = res or c_val
                elif bool_op == "xor":
                    res = res != c_val
            if "|" in (inst.dst or ""):
                p1, p2 = [x.strip() for x in inst.dst.split("|")]  # type: ignore[union-attr]
                th.preds[p1] = res
                th.preds[p2] = not res
            else:
                th.preds[inst.dst] = res  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "selp":
            a = self._eval_tok(th, inst.srcs[0])
            b = self._eval_tok(th, inst.srcs[1])
            p_tok = inst.srcs[2].strip()
            p_val = th.preds.get(p_tok, bool(self._eval_tok(th, p_tok)))
            th.regs[inst.dst] = (a if p_val else b) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "add":
            if ".f32" in op:
                a = _f32_from_bits(self._eval_tok(th, inst.srcs[0]))
                b = _f32_from_bits(self._eval_tok(th, inst.srcs[1]))
                th.regs[inst.dst] = _f32_to_bits(a + b)  # type: ignore[index]
            else:
                a = self._eval_tok(th, inst.srcs[0])
                b = self._eval_tok(th, inst.srcs[1])
                th.regs[inst.dst] = (a + b) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "sub":
            if ".f32" in op:
                a = _f32_from_bits(self._eval_tok(th, inst.srcs[0]))
                b = _f32_from_bits(self._eval_tok(th, inst.srcs[1]))
                th.regs[inst.dst] = _f32_to_bits(a - b)  # type: ignore[index]
            else:
                a = self._eval_tok(th, inst.srcs[0])
                b = self._eval_tok(th, inst.srcs[1])
                th.regs[inst.dst] = (a - b) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "mul":
            if ".f32" in op:
                a = _f32_from_bits(self._eval_tok(th, inst.srcs[0]))
                b = _f32_from_bits(self._eval_tok(th, inst.srcs[1]))
                th.regs[inst.dst] = _f32_to_bits(a * b)  # type: ignore[index]
            else:
                a_raw = self._eval_tok(th, inst.srcs[0])
                b_raw = self._eval_tok(th, inst.srcs[1])
                a = _to_signed(a_raw, bits) if signed else (a_raw & mask)
                b = _to_signed(b_raw, bits) if signed else (b_raw & mask)
                prod = a * b
                if ".wide." in op:
                    wmask = (1 << (2 * bits)) - 1
                    th.regs[inst.dst] = prod & wmask  # type: ignore[index]
                elif ".hi." in op:
                    th.regs[inst.dst] = (prod >> bits) & mask  # type: ignore[index]
                else:
                    th.regs[inst.dst] = prod & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op in ("mad", "fma"):
            if ".f32" in op:
                a = _f32_from_bits(self._eval_tok(th, inst.srcs[0]))
                b = _f32_from_bits(self._eval_tok(th, inst.srcs[1]))
                c = _f32_from_bits(self._eval_tok(th, inst.srcs[2]))
                th.regs[inst.dst] = _f32_to_bits(a * b + c)  # type: ignore[index]
            else:
                a_raw = self._eval_tok(th, inst.srcs[0])
                b_raw = self._eval_tok(th, inst.srcs[1])
                c_raw = self._eval_tok(th, inst.srcs[2])
                a = _to_signed(a_raw, bits) if signed else (a_raw & mask)
                b = _to_signed(b_raw, bits) if signed else (b_raw & mask)
                if ".wide." in op:
                    wbits = 2 * bits
                    wmask = (1 << wbits) - 1
                    c = _to_signed(c_raw, wbits) if signed else (c_raw & wmask)
                    th.regs[inst.dst] = (a * b + c) & wmask  # type: ignore[index]
                elif ".hi." in op:
                    c = _to_signed(c_raw, bits) if signed else (c_raw & mask)
                    th.regs[inst.dst] = (((a * b) >> bits) + c) & mask  # type: ignore[index]
                else:
                    c = _to_signed(c_raw, bits) if signed else (c_raw & mask)
                    th.regs[inst.dst] = (a * b + c) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "div":
            a_raw = self._eval_tok(th, inst.srcs[0])
            b_raw = self._eval_tok(th, inst.srcs[1])
            if signed:
                val = _c_div(_to_signed(a_raw, bits), _to_signed(b_raw, bits))
            else:
                b = b_raw & mask
                val = (a_raw & mask) // b if b else 0
            th.regs[inst.dst] = val & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "rem":
            a_raw = self._eval_tok(th, inst.srcs[0])
            b_raw = self._eval_tok(th, inst.srcs[1])
            if signed:
                val = _c_rem(_to_signed(a_raw, bits), _to_signed(b_raw, bits))
            else:
                b = b_raw & mask
                val = (a_raw & mask) % b if b else 0
            th.regs[inst.dst] = val & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "shl":
            a = self._eval_tok(th, inst.srcs[0]) & mask
            sh = self._eval_tok(th, inst.srcs[1]) & 0xFFFFFFFF
            th.regs[inst.dst] = 0 if sh >= bits else ((a << sh) & mask)  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "shr":
            a_raw = self._eval_tok(th, inst.srcs[0])
            sh = self._eval_tok(th, inst.srcs[1]) & 0xFFFFFFFF
            if signed:
                a = _to_signed(a_raw, bits)
                val = (-1 if a < 0 else 0) if sh >= bits else (a >> sh)
                th.regs[inst.dst] = val & mask  # type: ignore[index]
            else:
                a = a_raw & mask
                th.regs[inst.dst] = 0 if sh >= bits else (a >> sh)  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "shf":
            # shf.{l,r}.{clamp,wrap}.b32 d, a, b, c
            a = self._eval_tok(th, inst.srcs[0]) & 0xFFFFFFFF
            b = self._eval_tok(th, inst.srcs[1]) & 0xFFFFFFFF
            c = self._eval_tok(th, inst.srcs[2]) & 0xFFFFFFFF
            n = min(c, 32) if ".clamp" in op else (c & 31)
            combined = (b << 32) | a
            if ".l." in op:
                val = ((combined << n) >> 32) & 0xFFFFFFFF
            else:
                val = (combined >> n) & 0xFFFFFFFF
            th.regs[inst.dst] = val  # type: ignore[index]
            th.pc += 1
            return None

        if base_op in ("and", "or", "xor"):
            if ".pred" in op:
                pa = th.preds.get(inst.srcs[0].strip(), bool(self._eval_tok(th, inst.srcs[0])))
                pb = th.preds.get(inst.srcs[1].strip(), bool(self._eval_tok(th, inst.srcs[1])))
                if base_op == "and":
                    th.preds[inst.dst] = pa and pb  # type: ignore[index]
                elif base_op == "or":
                    th.preds[inst.dst] = pa or pb  # type: ignore[index]
                else:
                    th.preds[inst.dst] = pa != pb  # type: ignore[index]
            else:
                a = self._eval_tok(th, inst.srcs[0]) & mask
                b = self._eval_tok(th, inst.srcs[1]) & mask
                if base_op == "and":
                    th.regs[inst.dst] = a & b  # type: ignore[index]
                elif base_op == "or":
                    th.regs[inst.dst] = a | b  # type: ignore[index]
                else:
                    th.regs[inst.dst] = a ^ b  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "not":
            if ".pred" in op:
                pa = th.preds.get(inst.srcs[0].strip(), bool(self._eval_tok(th, inst.srcs[0])))
                th.preds[inst.dst] = not pa  # type: ignore[index]
            else:
                a = self._eval_tok(th, inst.srcs[0]) & mask
                th.regs[inst.dst] = (~a) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "neg":
            a = self._eval_tok(th, inst.srcs[0])
            th.regs[inst.dst] = (-_to_signed(a, bits)) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "abs":
            a = _to_signed(self._eval_tok(th, inst.srcs[0]), bits)
            th.regs[inst.dst] = abs(a) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op in ("min", "max"):
            a_raw = self._eval_tok(th, inst.srcs[0])
            b_raw = self._eval_tok(th, inst.srcs[1])
            a = _to_signed(a_raw, bits) if signed else (a_raw & mask)
            b = _to_signed(b_raw, bits) if signed else (b_raw & mask)
            val = min(a, b) if base_op == "min" else max(a, b)
            th.regs[inst.dst] = val & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "lop3":
            a = self._eval_tok(th, inst.srcs[0]) & 0xFFFFFFFF
            b = self._eval_tok(th, inst.srcs[1]) & 0xFFFFFFFF
            c = self._eval_tok(th, inst.srcs[2]) & 0xFFFFFFFF
            imm = self._eval_tok(th, inst.srcs[3]) & 0xFF
            th.regs[inst.dst] = _eval_lop3(a, b, c, imm)  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "bfi":
            f = self._eval_tok(th, inst.srcs[0]) & mask
            a = self._eval_tok(th, inst.srcs[1]) & mask
            pos = self._eval_tok(th, inst.srcs[2]) & 0xFF
            length = self._eval_tok(th, inst.srcs[3]) & 0xFF
            bit_mask = ((1 << length) - 1) << pos
            th.regs[inst.dst] = ((a & ~bit_mask) | ((f << pos) & bit_mask)) & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "bfe":
            a_raw = self._eval_tok(th, inst.srcs[0]) & mask
            pos = self._eval_tok(th, inst.srcs[1]) & 0xFF
            length = self._eval_tok(th, inst.srcs[2]) & 0xFF
            if length == 0:
                val = 0
            else:
                val = (a_raw >> pos) & ((1 << length) - 1)
                if signed and (val & (1 << (length - 1))):
                    val |= ~((1 << length) - 1)
            th.regs[inst.dst] = val & mask  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "prmt":
            a = self._eval_tok(th, inst.srcs[0]) & 0xFFFFFFFF
            b = self._eval_tok(th, inst.srcs[1]) & 0xFFFFFFFF
            sel = self._eval_tok(th, inst.srcs[2]) & 0xFFFFFFFF
            th.regs[inst.dst] = _eval_prmt(a, b, sel)  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "clz":
            a = self._eval_tok(th, inst.srcs[0]) & mask
            th.regs[inst.dst] = bits - a.bit_length()  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "popc":
            a = self._eval_tok(th, inst.srcs[0]) & mask
            th.regs[inst.dst] = bin(a).count("1")  # type: ignore[index]
            th.pc += 1
            return None

        if base_op == "brev":
            a = self._eval_tok(th, inst.srcs[0]) & mask
            res = 0
            for k in range(bits):
                if (a >> k) & 1:
                    res |= 1 << (bits - 1 - k)
            th.regs[inst.dst] = res  # type: ignore[index]
            th.pc += 1
            return None

        raise NotImplementedError(f"Unsupported PTX instruction: {inst.raw}")

    def _exec_warp_collective(self, warp_id: int, pc: int) -> None:
        """Execute a lockstep warp collective (`ldmatrix`, `stmatrix`, `shfl.sync`) for 32 lanes."""
        inst = self.kernel.insts[pc]
        op = inst.opcode
        base_op = op.split(".")[0]
        w_threads = self.threads[warp_id * 32 : (warp_id + 1) * 32]
        active = [th for th in w_threads if not th.exited and th.pc == pc and self._eval_pred(th, inst.pred)]

        for th in active:
            self._thread_pc_hits[th.flat_tid][pc] = self._thread_pc_hits[th.flat_tid].get(pc, 0) + 1

        if base_op == "ldmatrix":
            n_mat = 4 if ".x4." in op else (2 if ".x2." in op else 1)
            trans = ".trans." in op
            # Lanes 0 .. 8*n_mat - 1 supply 16-byte row addresses
            row_bytes: List[bytes] = [bytes(16) for _ in range(8 * n_mat)]
            for th in active:
                lane = th.flat_tid % 32
                if lane < 8 * n_mat:
                    addr = self._eval_tok(th, inst.srcs[0])
                    row_bytes[lane] = self._read_smem(th.flat_tid, pc, op, addr, 16)
            dsts = _parse_vec_regs(inst.dst or "")
            for th in active:
                lane = th.flat_tid % 32
                for m in range(n_mat):
                    if not trans:
                        r = lane // 4
                        c = lane % 4
                        word = int.from_bytes(row_bytes[m * 8 + r][4 * c : 4 * c + 4], "little")
                    else:
                        r0 = 2 * (lane % 4)
                        r1 = r0 + 1
                        col = lane // 4
                        lo = int.from_bytes(row_bytes[m * 8 + r0][2 * col : 2 * col + 2], "little")
                        hi = int.from_bytes(row_bytes[m * 8 + r1][2 * col : 2 * col + 2], "little")
                        word = lo | (hi << 16)
                    if m < len(dsts) and dsts[m] != "_":
                        th.regs[dsts[m]] = word
                th.pc += 1
            return

        if base_op == "stmatrix":
            n_mat = 4 if ".x4." in op else (2 if ".x2." in op else 1)
            trans = ".trans." in op
            # Assemble 16-byte rows from active lanes
            row_bufs = [bytearray(16) for _ in range(8 * n_mat)]
            src_regs = _parse_vec_regs(inst.srcs[1])
            for th in active:
                lane = th.flat_tid % 32
                for m in range(n_mat):
                    word = self._eval_tok(th, src_regs[m]) & 0xFFFFFFFF
                    if not trans:
                        r = lane // 4
                        c = lane % 4
                        row_bufs[m * 8 + r][4 * c : 4 * c + 4] = word.to_bytes(4, "little")
                    else:
                        r0 = 2 * (lane % 4)
                        r1 = r0 + 1
                        col = lane // 4
                        row_bufs[m * 8 + r0][2 * col : 2 * col + 2] = (word & 0xFFFF).to_bytes(2, "little")
                        row_bufs[m * 8 + r1][2 * col : 2 * col + 2] = ((word >> 16) & 0xFFFF).to_bytes(2, "little")
            for th in active:
                lane = th.flat_tid % 32
                if lane < 8 * n_mat:
                    addr = self._eval_tok(th, inst.srcs[0])
                    self._write_smem(th.flat_tid, pc, op, addr, bytes(row_bufs[lane]))
                th.pc += 1
            return

        if base_op == "shfl":
            mode = op.split(".")[2]  # idx | up | down | bfly
            src_vals = {th.flat_tid % 32: self._eval_tok(th, inst.srcs[0]) & 0xFFFFFFFF for th in active}
            dst_parts = [x.strip() for x in (inst.dst or "").split("|")]
            dst_reg = dst_parts[0]
            dst_pred = dst_parts[1] if len(dst_parts) > 1 else None
            for th in active:
                lane = th.flat_tid % 32
                bval = self._eval_tok(th, inst.srcs[1]) & 0x1F
                cval = self._eval_tok(th, inst.srcs[2]) & 0xFFFF
                seg_mask = (cval >> 8) & 0x1F
                max_lane = cval & 0x1F
                min_lane = lane & seg_mask
                if mode == "idx":
                    src_lane = min_lane | (bval & ~seg_mask)
                    in_range = src_lane <= max_lane
                elif mode == "bfly":
                    src_lane = lane ^ bval
                    in_range = src_lane <= max_lane
                elif mode == "up":
                    src_lane = lane - bval
                    in_range = src_lane >= max_lane
                elif mode == "down":
                    src_lane = lane + bval
                    in_range = src_lane <= max_lane
                else:
                    src_lane = lane
                    in_range = True
                th.regs[dst_reg] = src_vals.get(src_lane, src_vals[lane]) if in_range else src_vals[lane]
                if dst_pred:
                    th.preds[dst_pred] = in_range
                th.pc += 1
            return

    def run(self) -> CtaTraceReport:
        num_warps = (self.num_threads + 31) // 32
        while any(not th.exited for th in self.threads):
            # Step each warp until all its threads hit a barrier, warp-collective, or exit
            for w in range(num_warps):
                w_threads = self.threads[w * 32 : (w + 1) * 32]
                while True:
                    progressed = False
                    warp_sync_pcs: Set[int] = set()
                    for th in w_threads:
                        if th.exited or th.at_barrier:
                            continue
                        status = self._step_thread(th)
                        if status == "WARP_SYNC":
                            warp_sync_pcs.add(th.pc)
                        elif status is None:
                            progressed = True
                    if not progressed:
                        if warp_sync_pcs:
                            # Execute the lowest waiting warp-collective PC
                            sync_pc = min(warp_sync_pcs)
                            self._exec_warp_collective(w, sync_pc)
                        else:
                            break

            # Release CTA barrier if threads are waiting at bar.sync (detect divergent deadlock!)
            arrived = [th for th in self.threads if th.at_barrier]
            if arrived:
                exited = [th for th in self.threads if th.exited]
                if exited:
                    self.barrier_deadlocks.append(
                        BarrierDeadlockEvent(
                            pc=arrived[0].pc - 1,
                            arrived_tids=[t.flat_tid for t in arrived],
                            exited_tids=[t.flat_tid for t in exited],
                        )
                    )
                    break
                self.epoch += 1
                self.epoch_writers.clear()
                self.epoch_readers.clear()
                for th in self.threads:
                    th.at_barrier = False

        # Compute warp bank-conflict & global coalescing metrics
        max_way = 1
        total_excess = 0
        for (warp_id, epoch, pc, _hit), (opcode, nbytes, lane_addrs) in sorted(self._warp_smem_log.items()):
            mw, ex, wit = check_warp_bank_conflicts(lane_addrs, nbytes)
            max_way = max(max_way, mw)
            total_excess += ex
            if mw > 1:
                self.bank_conflicts.append(
                    BankConflictEvent(
                        warp_id=warp_id,
                        epoch=epoch,
                        pc=pc,
                        opcode=opcode,
                        access_bytes=nbytes,
                        active_lanes=len(lane_addrs),
                        max_way=mw,
                        excess_wavefronts=ex,
                        first_witness=wit,
                    )
                )

        for (warp_id, epoch, pc, _hit), (opcode, nbytes, lane_addrs) in sorted(self._warp_gmem_log.items()):
            touched, opt = check_warp_global_coalescing(lane_addrs, nbytes)
            self.coalesce_events.append(
                CoalesceEvent(
                    warp_id=warp_id,
                    epoch=epoch,
                    pc=pc,
                    opcode=opcode,
                    access_bytes=nbytes,
                    active_lanes=len(lane_addrs),
                    touched_sectors=touched,
                    optimal_sectors=opt,
                )
            )

        return CtaTraceReport(
            kernel_name=self.kernel.name,
            block_dim=self.block_dim,
            smem_limit_bytes=self.smem_limit,
            total_steps=sum(th.steps for th in self.threads),
            epochs=self.epoch + 1,
            smem_oobs=self.smem_oobs,
            gmem_oobs=self.gmem_oobs,
            smem_collisions=self.smem_collisions,
            smem_races=self.smem_races,
            barrier_deadlocks=self.barrier_deadlocks,
            local_spill_events=self.local_spill_events,
            bank_conflicts=self.bank_conflicts,
            coalesce_events=self.coalesce_events,
            smem_final=self.smem[: self.smem_limit],
            gmem_buffers=self.gmem_buffers,
            all_smem_events=self.all_smem_events,
            max_bank_way=max_way,
            total_excess_wavefronts=total_excess,
        )


# ============================================================================
# 5. Symbolic Bitvector Expression Extractor & Lean 4 Certificate Emitter
# ============================================================================

@dataclass(frozen=True)
class SymExpr:
    op: str
    args: Tuple[Any, ...]

    def to_lean_nat(self) -> str:
        if self.op == "const":
            return str(self.args[0])
        if self.op == "var":
            return str(self.args[0])
        if self.op == "add":
            return f"({self.args[0].to_lean_nat()} + {self.args[1].to_lean_nat()})"
        if self.op == "sub":
            return f"({self.args[0].to_lean_nat()} - {self.args[1].to_lean_nat()})"
        if self.op == "mul":
            return f"({self.args[0].to_lean_nat()} * {self.args[1].to_lean_nat()})"
        if self.op == "div":
            return f"({self.args[0].to_lean_nat()} / {self.args[1].to_lean_nat()})"
        if self.op == "rem":
            return f"({self.args[0].to_lean_nat()} % {self.args[1].to_lean_nat()})"
        if self.op == "shl":
            return f"({self.args[0].to_lean_nat()} <<< {self.args[1].to_lean_nat()})"
        if self.op == "shr":
            return f"({self.args[0].to_lean_nat()} >>> {self.args[1].to_lean_nat()})"
        if self.op == "and":
            return f"({self.args[0].to_lean_nat()} &&& {self.args[1].to_lean_nat()})"
        if self.op == "or":
            return f"({self.args[0].to_lean_nat()} ||| {self.args[1].to_lean_nat()})"
        if self.op == "xor":
            return f"({self.args[0].to_lean_nat()} ^^^ {self.args[1].to_lean_nat()})"
        if self.op == "bfe":
            a, pos, length = self.args
            mask = (1 << length.args[0]) - 1
            return f"(({a.to_lean_nat()} >>> {pos.to_lean_nat()}) &&& {mask})"
        if self.op == "bfi":
            f, a, pos, length = self.args
            mask = ((1 << length.args[0]) - 1) << pos.args[0]
            # Use bit-clear via `(a - (a &&& mask))` which is exact on Nat!
            return f"(({a.to_lean_nat()} - ({a.to_lean_nat()} &&& {mask})) ||| (({f.to_lean_nat()} <<< {pos.to_lean_nat()}) &&& {mask}))"
        if self.op == "lop3":
            a, b, c, imm_expr = self.args
            imm = imm_expr.args[0]
            return _lop3_to_lean(a, b, c, imm)
        raise NotImplementedError(f"Cannot lower SymExpr op={self.op} to Lean Nat")

    def to_ptx_ir_json(self) -> Dict[str, Any]:
        if self.op == "const":
            return {"op": "const", "val": self.args[0]}
        if self.op == "var":
            return {"op": "var", "name": self.args[0]}
        return {"op": self.op, "args": [a.to_ptx_ir_json() for a in self.args]}

    def to_sexpr(self) -> str:
        """Serialize `SymExpr` to S-expression accepted by `tilecert-lean check-ptx-expr`."""
        if self.op == "const":
            return str(self.args[0])
        if self.op == "var":
            return str(self.args[0])
        if self.op in ("add", "sub", "mul", "div", "rem", "shl", "shr", "and", "or", "xor"):
            op_map = {"and": "band", "or": "bor", "xor": "bxor"}
            nm = op_map.get(self.op, self.op)
            return f"({nm} {self.args[0].to_sexpr()} {self.args[1].to_sexpr()})"
        if self.op == "bfe":
            a, pos, length = self.args
            mask = (1 << length.args[0]) - 1
            return f"(band (shr {a.to_sexpr()} {pos.to_sexpr()}) {mask})"
        if self.op == "bfi":
            f, a, pos, length = self.args
            mask = ((1 << length.args[0]) - 1) << pos.args[0]
            sa = a.to_sexpr()
            return f"(bor (sub {sa} (band {sa} {mask})) (band (shl {f.to_sexpr()} {pos.to_sexpr()}) {mask}))"
        if self.op == "lop3":
            a, b, c, imm = self.args
            return f"(lop3 {a.to_sexpr()} {b.to_sexpr()} {c.to_sexpr()} {imm.args[0]})"
        raise NotImplementedError(f"Cannot serialize op={self.op} to S-expr")


def _lop3_to_lean(a: SymExpr, b: SymExpr, c: SymExpr, imm: int) -> str:
    """Lower common PTX `lop3.b32` truth tables cleanly to Lean bitwise ops."""
    sa, sb, sc = a.to_lean_nat(), b.to_lean_nat(), c.to_lean_nat()
    # Common truth tables emitted by clang/nvcc for swizzles:
    # A = 0xF0, B = 0xCC, C = 0xAA
    if imm == 0x96:  # A ^ B ^ C
        return f"({sa} ^^^ {sb} ^^^ {sc})"
    if imm == 0x3C:  # A ^ B
        return f"({sa} ^^^ {sb})"
    if imm == 0x5A:  # A ^ C
        return f"({sa} ^^^ {sc})"
    if imm == 0x66:  # B ^ C
        return f"({sb} ^^^ {sc})"
    if imm == 0x78:  # A ^ (B & C)
        return f"({sa} ^^^ ({sb} &&& {sc}))"
    if imm == 0x6A:  # C ^ (A & B)
        return f"({sc} ^^^ ({sa} &&& {sb}))"
    if imm == 0xB4:  # B ^ (A & C)
        return f"({sb} ^^^ ({sa} &&& {sc}))"
    if imm == 0xF8:  # A | (B & C)
        return f"({sa} ||| ({sb} &&& {sc}))"
    if imm == 0xEA:  # C | (A & B)
        return f"({sc} ||| ({sa} &&& {sb}))"
    if imm == 0xFC:  # A | B
        return f"({sa} ||| {sb})"
    if imm == 0xFA:  # A | C
        return f"({sa} ||| {sc})"
    if imm == 0xEE:  # B | C
        return f"({sb} ||| {sc})"
    if imm == 0xC0:  # A & B
        return f"({sa} &&& {sb})"
    if imm == 0xA0:  # A & C
        return f"({sa} &&& {sc})"
    if imm == 0x88:  # B & C
        return f"({sb} &&& {sc})"
    if imm == 0x80:  # A & B & C
        return f"({sa} &&& {sb} &&& {sc})"
    if imm == 0xE2:  # (A & B) | (~A & C) = mux
        return f"((({sa} &&& {sb})) ||| (({sc}) - ({sa} &&& {sc})))"
    # General 32-bit fallback via `TileCert.Hardware.ptxLop3`
    return f"(TileCert.Hardware.ptxLop3 {sa} {sb} {sc} {imm})"


def _simplify_sym(op: str, args: Tuple[SymExpr, ...]) -> SymExpr:
    # Constant folding
    if all(a.op == "const" for a in args):
        vs = [a.args[0] for a in args]
        if op == "add":
            return SymExpr("const", (vs[0] + vs[1],))
        if op == "sub" and vs[0] >= vs[1]:
            return SymExpr("const", (vs[0] - vs[1],))
        if op == "mul":
            return SymExpr("const", (vs[0] * vs[1],))
        if op == "shl":
            return SymExpr("const", (vs[0] << vs[1],))
        if op == "shr":
            return SymExpr("const", (vs[0] >> vs[1],))
        if op == "and":
            return SymExpr("const", (vs[0] & vs[1],))
        if op == "or":
            return SymExpr("const", (vs[0] | vs[1],))
        if op == "xor":
            return SymExpr("const", (vs[0] ^ vs[1],))
    # Algebraic identities
    if op == "add":
        if args[0] == SymExpr("const", (0,)):
            return args[1]
        if args[1] == SymExpr("const", (0,)):
            return args[0]
    if op == "sub" and args[1] == SymExpr("const", (0,)):
        return args[0]
    if op == "mul":
        if args[0] == SymExpr("const", (0,)) or args[1] == SymExpr("const", (0,)):
            return SymExpr("const", (0,))
        if args[0] == SymExpr("const", (1,)):
            return args[1]
        if args[1] == SymExpr("const", (1,)):
            return args[0]
    if op in ("shl", "shr") and args[1] == SymExpr("const", (0,)):
        return args[0]
    if op == "xor":
        if args[0] == SymExpr("const", (0,)):
            return args[1]
        if args[1] == SymExpr("const", (0,)):
            return args[0]
    if op == "or":
        if args[0] == SymExpr("const", (0,)):
            return args[1]
        if args[1] == SymExpr("const", (0,)):
            return args[0]
    if op == "and":
        if args[0] == SymExpr("const", (0,)) or args[1] == SymExpr("const", (0,)):
            return SymExpr("const", (0,))
    return SymExpr(op, args)


def extract_sym_expr(
    kernel: ParsedKernel,
    inst_idx: int,
    var_map: Dict[str, str],
) -> SymExpr:
    """
    Backward-slice the SSA definition of the shared-memory address operand at `inst_idx`
    into a simplified symbolic `SymExpr` suitable for Lean 4 certificate emission.
    """
    inst = kernel.insts[inst_idx]
    op = inst.opcode
    if op.startswith(("ld.shared", "ld.volatile.shared", "ldmatrix")):
        addr_tok = inst.srcs[0]
    else:
        addr_tok = inst.srcs[0]
    reg, off = _parse_addr_bracket(addr_tok)

    defs: Dict[str, PtxInst] = {}
    for ins in kernel.insts[:inst_idx]:
        if ins.dst is not None:
            defs[ins.dst] = ins

    memo: Dict[str, SymExpr] = {}

    def build(tok: str) -> SymExpr:
        tok = tok.strip()
        if tok in memo:
            return memo[tok]
        if tok in var_map:
            return SymExpr("var", (var_map[tok],))
        if tok in kernel.smem_decls:
            return SymExpr("const", (kernel.smem_decls[tok].base_offset,))
        if tok.startswith("[") and tok.endswith("]"):
            r2, o2 = _parse_addr_bracket(tok)
            base_e = build(r2)
            return _simplify_sym("add", (base_e, SymExpr("const", (o2,)))) if o2 >= 0 else _simplify_sym("sub", (base_e, SymExpr("const", (-o2,))))
        if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)[uU]?$", tok):
            v = int(tok.rstrip("uU"), 0)
            if v < 0:
                v &= 0xFFFFFFFF
            return SymExpr("const", (v,))
        if tok not in defs:
            raise KeyError(f"Unbound PTX token during symbolic slicing: {tok}")

        d = defs[tok]
        dop = d.opcode
        bop = dop.split(".")[0]
        if dop.startswith("ld.param"):
            res = build(d.srcs[0])
        elif bop in ("mov", "cvt", "cvta"):
            res = build(d.srcs[0])
        elif bop == "add":
            res = _simplify_sym("add", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "sub":
            res = _simplify_sym("sub", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "mul":
            res = _simplify_sym("mul", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "mad":
            prod = _simplify_sym("mul", (build(d.srcs[0]), build(d.srcs[1])))
            res = _simplify_sym("add", (prod, build(d.srcs[2])))
        elif bop == "div":
            res = _simplify_sym("div", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "rem":
            res = _simplify_sym("rem", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "shl":
            res = _simplify_sym("shl", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "shr":
            res = _simplify_sym("shr", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "and":
            res = _simplify_sym("and", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "or":
            res = _simplify_sym("or", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "xor":
            res = _simplify_sym("xor", (build(d.srcs[0]), build(d.srcs[1])))
        elif bop == "bfe":
            res = SymExpr("bfe", (build(d.srcs[0]), build(d.srcs[1]), build(d.srcs[2])))
        elif bop == "bfi":
            res = SymExpr("bfi", (build(d.srcs[0]), build(d.srcs[1]), build(d.srcs[2]), build(d.srcs[3])))
        elif bop == "lop3":
            res = SymExpr("lop3", (build(d.srcs[0]), build(d.srcs[1]), build(d.srcs[2]), build(d.srcs[3])))
        else:
            raise NotImplementedError(f"Unsupported op in symbolic slice: {d.raw}")
        memo[tok] = res
        return res

    base = build(reg)
    if off > 0:
        return _simplify_sym("add", (base, SymExpr("const", (off,))))
    if off < 0:
        return _simplify_sym("sub", (base, SymExpr("const", (-off,))))
    return base


# ============================================================================
# 6. Compilation & ptxas Helpers
# ============================================================================

def find_cuda_sdk_includes() -> List[str]:
    """Locate bundled CUDA 12.9 headers inside `.venv` (zero system CUDA required)."""
    candidates = [
        ".venv/lib/python3.13/site-packages/nvidia/cuda_runtime/include",
        ".venv/lib/python3.13/site-packages/nvidia/cuda_cccl/include",
        ".venv/lib/python3.12/site-packages/nvidia/cuda_runtime/include",
        ".venv/lib/python3.12/site-packages/nvidia/cuda_cccl/include",
    ]
    return [os.path.abspath(p) for p in candidates if os.path.isdir(p)]


def find_ptxas() -> Optional[str]:
    for p in (
        ".venv/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas",
        ".venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas",
        "/usr/local/cuda/bin/ptxas",
    ):
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


def compile_cuda_to_ptx(
    cuda_src: str,
    arch: str = "sm_80",
    opt: str = "-O2",
    include_dirs: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
    extra_flags: Optional[List[str]] = None,
    use_cuda_sdk: bool = False,
) -> str:
    cmd = [
        "clang++", "-x", "cuda", "--cuda-device-only", "-S",
        "-nocudalib", f"--cuda-gpu-arch={arch}", opt,
    ]
    if not use_cuda_sdk:
        cmd.append("-nocudainc")
    else:
        cmd.append("-nocudainc")
        for inc in find_cuda_sdk_includes():
            cmd.extend(["-isystem", inc])
        cmd.append("-D__CUDACC__")
    for inc in (include_dirs or []):
        cmd.extend(["-I", inc])
    for d in (defines or []):
        cmd.append(f"-D{d}")
    for fl in (extra_flags or []):
        cmd.append(fl)
    cmd.extend(["-o", "-", "-"])
    res = subprocess.run(cmd, input=cuda_src, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"clang++ CUDA->PTX failed (rc={res.returncode}):\n{res.stderr}")
    return res.stdout


def validate_ptx_with_ptxas(ptx: str, arch: str = "sm_80") -> Tuple[bool, str]:
    ptxas = find_ptxas()
    if not ptxas:
        return False, "ptxas not found"
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
        ptx_path = f.name
    cubin_path = ptx_path + ".cubin"
    try:
        res = subprocess.run(
            [ptxas, f"-arch={arch}", ptx_path, "-o", cubin_path],
            text=True,
            capture_output=True,
        )
        return res.returncode == 0, (res.stdout + res.stderr).strip()
    finally:
        for p in (ptx_path, cubin_path):
            if os.path.exists(p):
                os.unlink(p)


# ============================================================================
# 7. Built-in Self-Test Suite (Loops, Predicates, Multi-Thread, TMA, Coalescing)
# ============================================================================

def run_self_tests() -> None:
    cuda_src = r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define SYNC() asm volatile("bar.sync 0;" ::: "memory")
typedef unsigned u4 __attribute__((vector_size(16)));

// Test 1: Looped CTA load WITHOUT `if (row < 16)` guard (ThunderKittens warpgroup::load OOB bug)
extern "C" __global__ void looped_load_oob_buggy(const float* g_in, float* g_out) {
    __shared__ float smem[16 * 16]; // 1024 bytes
    unsigned tid = __nvvm_read_ptx_sreg_tid_x(); // 128 threads, 4 floats/thread = 512 > 256!
    for (unsigned call = 0; call < 1; ++call) {
        unsigned idx = (call * 128u + tid) * 4u;
        unsigned row = idx / 16u;
        unsigned col = idx % 16u;
        // Missing `if (row < 16u)` guard! Threads 64..127 write OOB!
        for (unsigned k = 0; k < 4u; ++k) {
            smem[row * 16u + col + k] = g_in[(row % 16u) * 16u + col + k];
        }
    }
    SYNC();
    if (tid < 32u) {
        g_out[tid] = smem[tid];
    }
}

// Test 2: Looped CTA load WITH `if (row < 16)` guard (Fixed!)
extern "C" __global__ void looped_load_guarded_fixed(const float* g_in, float* g_out) {
    __shared__ float smem[16 * 16];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    for (unsigned call = 0; call < 1; ++call) {
        unsigned idx = (call * 128u + tid) * 4u;
        unsigned row = idx / 16u;
        unsigned col = idx % 16u;
        if (row < 16u) {
            for (unsigned k = 0; k < 4u; ++k) {
                smem[row * 16u + col + k] = g_in[row * 16u + col + k];
            }
        }
    }
    SYNC();
    // Multi-thread producer (128 threads) -> different consumer threads (32 threads) read back all 256 floats!
    if (tid < 32u) {
        for (unsigned i = 0; i < 8u; ++i) {
            unsigned elem = tid * 8u + i;
            g_out[elem] = smem[elem];
        }
    }
}

// Test 3: Multi-thread producer-consumer swizzle mismatch (128-thread linear write vs 32-thread swizzled read)
extern "C" __global__ void multithread_swizzle_mismatch(const float* g_in, float* g_out) {
    __shared__ float smem[16 * 16];
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    if (tid < 64u) {
        unsigned base = tid * 4u;
        for (unsigned k = 0; k < 4u; ++k) {
            smem[base + k] = g_in[base + k];
        }
    }
    SYNC();
    if (tid < 32u) {
        for (unsigned i = 0; i < 8u; ++i) {
            unsigned elem = tid * 8u + i;
            unsigned byte_addr = elem * 4u;
            unsigned swz = ((byte_addr & 511u) >> 7) << 4;
            g_out[elem] = *(float*)((char*)smem + (byte_addr ^ swz));
        }
    }
}

// Test 4: Looped FlashInfer k128B write (stride=12 buggy vs stride=16 fixed)
extern "C" __global__ void flashinfer_loop_stride12(const u4* g_in) {
    __shared__ u4 smem[16 * 12]; // 3072 bytes
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    for (unsigned r = 0; r < 16u; ++r) {
        if (tid < 12u) {
            unsigned off = r * 12u + (tid ^ (r & 7u));
            *(volatile u4*)&smem[off] = g_in[r * 12u + tid];
        }
    }
}

extern "C" __global__ void flashinfer_loop_stride16(const u4* g_in) {
    __shared__ u4 smem[16 * 16]; // 4096 bytes
    unsigned tid = __nvvm_read_ptx_sreg_tid_x();
    for (unsigned r = 0; r < 16u; ++r) {
        if (tid < 16u) {
            unsigned off = r * 16u + (tid ^ (r & 7u));
            *(volatile u4*)&smem[off] = g_in[r * 16u + tid];
        }
    }
}

// Test 5: Bank conflict & global coalescing (strided gmem vs coalesced gmem + Swizzle<3,4,4> vs <3,4,3>)
extern "C" __global__ void cutlass_fp8_bank_buggy(const u4* g_in, u4* g_out) {
    __shared__ char smem[32 * 128];
    unsigned lane = __nvvm_read_ptx_sreg_tid_x() & 31u;
    unsigned lin = lane * 128u;
    unsigned swz = lin ^ ((lin & (7u << 8)) >> 4); // Swizzle<3,4,4> -> 2-way conflict
    *(u4*)(smem + swz) = g_in[lane];
    SYNC();
    g_out[lane] = *(u4*)(smem + swz);
}

extern "C" __global__ void cutlass_fp8_bank_fixed(const u4* g_in, u4* g_out) {
    __shared__ char smem[32 * 128];
    unsigned lane = __nvvm_read_ptx_sreg_tid_x() & 31u;
    unsigned lin = lane * 128u;
    unsigned swz = lin ^ ((lin & (7u << 7)) >> 3); // Swizzle<3,4,3> -> 0 conflicts
    *(u4*)(smem + swz) = g_in[lane];
    SYNC();
    g_out[lane] = *(u4*)(smem + swz);
}

// Test 8: Inline PTX `ldmatrix.sync.aligned.m8n8.x4.shared.b16` with Swizzle<3,4,3>
extern "C" __global__ void ldmatrix_x4_sw343(const u4* g_in, unsigned* g_out) {
    __shared__ char smem[32 * 128];
    unsigned lane = __nvvm_read_ptx_sreg_tid_x() & 31u;
    unsigned lin = lane * 128u;
    unsigned swz = lin ^ ((lin & (7u << 7)) >> 3);
    *(u4*)(smem + swz) = g_in[lane];
    SYNC();
    unsigned smem_u32;
    asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
                 : "=r"(smem_u32) : "l"(smem + swz));
    unsigned r0, r1, r2, r3;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32));
    g_out[lane * 4u + 0u] = r0;
    g_out[lane * 4u + 1u] = r1;
    g_out[lane * 4u + 2u] = r2;
    g_out[lane * 4u + 3u] = r3;
}
"""
    ptx = compile_cuda_to_ptx(cuda_src, arch="sm_80", opt="-O2")
    ok, msg = validate_ptx_with_ptxas(ptx, arch="sm_80")
    print(f"[ptxas] ok={ok} {msg}")
    assert ok, f"ptxas failed: {msg}"
    kernels = parse_ptx_module(ptx)
    print(f"[parsed] {list(kernels.keys())}")

    # Build 256-float test input
    g_in_256 = bytearray()
    for i in range(256):
        g_in_256.extend(struct.pack("<f", float(i + 1)))

    # 1. Looped OOB buggy (128 threads, missing guard)
    k1 = kernels["looped_load_oob_buggy"]
    r1 = PtxCtaExecutor(
        k1, block_dim=(128, 1, 1), smem_bytes=16 * 16 * 4,
        gmem_buffers={k1.param_names[0]: bytearray(g_in_256), k1.param_names[1]: bytearray(32 * 4)},
    ).run()
    print(f"[Test 1 OOB buggy]   {r1.summary()}")
    assert len(r1.smem_oobs) > 0, "Expected OOB on unguarded looped load!"

    # 2. Looped guarded fixed (128 threads -> 32 threads round-trip)
    k2 = kernels["looped_load_guarded_fixed"]
    g_out2 = bytearray(256 * 4)
    r2 = PtxCtaExecutor(
        k2, block_dim=(128, 1, 1), smem_bytes=16 * 16 * 4,
        gmem_buffers={k2.param_names[0]: bytearray(g_in_256), k2.param_names[1]: g_out2},
    ).run()
    print(f"[Test 2 OOB fixed]   {r2.summary()}")
    assert not r2.has_oob and not r2.has_collisions
    assert g_out2 == g_in_256, "Expected exact 256-float multi-thread round-trip!"

    # 3. Multi-thread swizzle mismatch
    k3 = kernels["multithread_swizzle_mismatch"]
    g_out3 = bytearray(256 * 4)
    r3 = PtxCtaExecutor(
        k3, block_dim=(128, 1, 1), smem_bytes=16 * 16 * 4,
        gmem_buffers={k3.param_names[0]: bytearray(g_in_256), k3.param_names[1]: g_out3},
    ).run()
    mism = sum(1 for i in range(256) if g_out3[4*i:4*i+4] != g_in_256[4*i:4*i+4])
    print(f"[Test 3 PC mismatch] {r3.summary()} roundtrip_mismatches={mism}/256")
    assert mism == 192, f"Expected 192/256 mismatches, got {mism}"

    # 4. Looped FlashInfer stride=12 (collisions + OOB) vs stride=16 (clean)
    k4a = kernels["flashinfer_loop_stride12"]
    r4a = PtxCtaExecutor(
        k4a, block_dim=(32, 1, 1), smem_bytes=16 * 12 * 16,
        gmem_buffers={k4a.param_names[0]: bytearray(16 * 12 * 16)},
    ).run()
    print(f"[Test 4a FI str=12]  {r4a.summary()}")
    assert r4a.has_oob and r4a.has_collisions

    k4b = kernels["flashinfer_loop_stride16"]
    r4b = PtxCtaExecutor(
        k4b, block_dim=(32, 1, 1), smem_bytes=16 * 16 * 16,
        gmem_buffers={k4b.param_names[0]: bytearray(16 * 16 * 16)},
    ).run()
    print(f"[Test 4b FI str=16]  {r4b.summary()}")
    assert not r4b.has_oob and not r4b.has_collisions

    # 5. Bank conflict + Global coalescing
    k5a = kernels["cutlass_fp8_bank_buggy"]
    g_in5 = bytearray(bytes(range(256)) * 2)
    g_out5a = bytearray(32 * 16)
    r5a = PtxCtaExecutor(
        k5a, block_dim=(32, 1, 1), smem_bytes=32 * 128,
        gmem_buffers={k5a.param_names[0]: bytearray(g_in5), k5a.param_names[1]: g_out5a},
    ).run()
    print(f"[Test 5a Sw<3,4,4>]  {r5a.summary()} coalescing={(r5a.coalesce_events[0].touched_sectors, r5a.coalesce_events[0].optimal_sectors)}")
    assert r5a.max_bank_way == 2 and not r5a.has_oob and g_out5a == g_in5

    k5b = kernels["cutlass_fp8_bank_fixed"]
    g_out5b = bytearray(32 * 16)
    r5b = PtxCtaExecutor(
        k5b, block_dim=(32, 1, 1), smem_bytes=32 * 128,
        gmem_buffers={k5b.param_names[0]: bytearray(g_in5), k5b.param_names[1]: g_out5b},
    ).run()
    print(f"[Test 5b Sw<3,4,3>]  {r5b.summary()} coalescing={(r5b.coalesce_events[0].touched_sectors, r5b.coalesce_events[0].optimal_sectors)}")
    assert r5b.max_bank_way == 1 and r5b.total_excess_wavefronts == 0 and g_out5b == g_in5
    assert all(e.touched_sectors == e.optimal_sectors for e in r5b.coalesce_events)

    # 6. Symbolic extraction + Lean 4 lowering check
    st_idx = next(idx for idx, ins in enumerate(k5b.insts) if ins.opcode.startswith("st.shared"))
    sym = extract_sym_expr(k5b, st_idx, {"%tid.x": "l"})
    print(f"[Test 6 Sym->Lean]   {sym.to_lean_nat()}")

    # 7. TMA host descriptor bridge check
    tma_ok, tma_errs = TmaDescriptorConfig("sm90", "SW128", 2, 64, 8, smem_base_addr=1024).check()
    assert tma_ok and not tma_errs
    tma_bad, tma_bad_errs = TmaDescriptorConfig("sm90", "SW128_32B", 2, 64, 8, smem_base_addr=512).check()
    assert not tma_bad and len(tma_bad_errs) == 2
    print(f"[Test 7 TMA bridge]  valid=OK invalid_caught={len(tma_bad_errs)} ({tma_bad_errs})")

    # 8. Inline PTX `ldmatrix.sync.aligned.m8n8.x4.shared.b16`
    k8 = kernels["ldmatrix_x4_sw343"]
    g_in8 = bytearray()
    for i in range(32 * 4):
        g_in8.extend(struct.pack("<I", 0x1000 + i))
    g_out8 = bytearray(32 * 16)
    r8 = PtxCtaExecutor(
        k8, block_dim=(32, 1, 1), smem_bytes=32 * 128,
        gmem_buffers={k8.param_names[0]: g_in8, k8.param_names[1]: g_out8},
    ).run()
    # Verify exact ldmatrix distribution: lane `t` matrix `m` receives word `(m*8 + t//4)*4 + t%4`
    for t in range(32):
        for m in range(4):
            got = struct.unpack_from("<I", g_out8, (t * 4 + m) * 4)[0]
            exp = 0x1000 + (m * 8 + t // 4) * 4 + (t % 4)
            assert got == exp, f"ldmatrix mismatch at lane={t} m={m}: got={hex(got)} exp={hex(exp)}"
    print(f"[Test 8 ldmatrix.x4] {r8.summary()} (exact 128-word ldmatrix distribution verified!)")
    assert r8.bank_conflict_free and not r8.has_oob

    # 9. Blackwell SM100 `tcgen05` TMEM packing & column-bounds audit
    buggy_tmem_ptx = """
    .visible .entry tk_bf16_bug(.param .u32 p0) {
        tcgen05.st.sync.aligned.16x128b.x4.b32 [%r1], {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9};
        tcgen05.ld.sync.aligned.16x128b.x2.pack::16b.b32 {%r10, %r11, %r12, %r13}, [%r1];
        add.s32 %r14, %r1, 16;
        tcgen05.ld.sync.aligned.16x128b.x2.pack::16b.b32 {%r15, %r16, %r17, %r18}, [%r14];
        ret;
    }
    """
    fixed_tmem_ptx = """
    .visible .entry tk_bf16_fix(.param .u32 p0) {
        tcgen05.st.sync.aligned.16x128b.x4.b32 [%r1], {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9};
        tcgen05.ld.sync.aligned.16x128b.x2.b32 {%r10, %r11, %r12, %r13}, [%r1];
        add.s32 %r14, %r1, 8;
        tcgen05.ld.sync.aligned.16x128b.x2.b32 {%r15, %r16, %r17, %r18}, [%r14];
        ret;
    }
    """
    tmem_bad = audit_ptx_tmem(buggy_tmem_ptx, alloc_cols=16)
    tmem_ok = audit_ptx_tmem(fixed_tmem_ptx, alloc_cols=16)
    assert not tmem_bad.ok and tmem_bad.packing_mismatch and tmem_bad.load_cols_spanned == 32
    assert tmem_ok.ok and not tmem_ok.packing_mismatch and tmem_ok.load_cols_spanned == 16
    print(f"[Test 9 tcgen05 TMEM] buggy_caught=({tmem_bad.errors}) fixed_ok={tmem_ok.ok}")

    print("\nALL TILECERT PTX ENGINE SELF-TESTS PASSED!")


# =============================================================================
# Blackwell SM100 `tcgen05` TMEM Layout, Packing & Column-Bounds Auditor
# Mirrors `TileCert/Hardware/TmemModel.lean` and CUTLASS `copy_traits_sm100.hpp`
# =============================================================================

_TMEM_SHAPE_BASE_COLS = {
    "16x128b": 4,
    "16x256b": 8,
    "32x32b": 1,
    "16x64b": 2,
}

_TMEM_INST_RE = re.compile(
    r"tcgen05\.(ld|st)\.(?:[A-Za-z0-9_:]+\.)*?"
    r"(16x128b|16x256b|32x32b|16x64b)\.x(\d+)"
    r"(?:\.(pack::16b|unpack::16b))?\.b32"
)


@dataclass
class TmemInstr:
    op: str          # "ld" or "st"
    shape: str       # "16x128b", "16x256b", "32x32b", "16x64b"
    mult: int        # repeat multiplier (.x1, .x2, .x4, .x8, ...)
    packing: str     # "packed" or "sparse16b"
    cols_per_instr: int
    raw: str


@dataclass
class TmemAuditReport:
    ok: bool
    stores: List[TmemInstr]
    loads: List[TmemInstr]
    store_packing: Optional[str]
    load_packing: Optional[str]
    packing_mismatch: bool
    store_cols_spanned: int
    load_cols_spanned: int
    alloc_cols: Optional[int]
    errors: List[str]


def audit_ptx_tmem(
    ptx_text: str,
    kernel_name: Optional[str] = None,
    alloc_cols: Optional[int] = None,
) -> TmemAuditReport:
    """
    Parse all `tcgen05.st` and `tcgen05.ld` instructions from SM100a PTX (optionally scoped
    to `kernel_name`) and verify packing consistency and TMEM column bounds against
    `TileCert/Hardware/TmemModel.lean` (SM100 max 512 columns).
    """
    lines = ptx_text.splitlines()
    if kernel_name is not None:
        scoped: List[str] = []
        in_k = False
        for ln in lines:
            if not in_k and re.match(rf"^\s*\.visible\s+\.entry\s+{re.escape(kernel_name)}\s*\(", ln):
                in_k = True
            if in_k:
                scoped.append(ln)
                if ln.strip() == "}":
                    break
        lines = scoped

    stores: List[TmemInstr] = []
    loads: List[TmemInstr] = []
    for ln in lines:
        s = ln.strip()
        m = _TMEM_INST_RE.search(s)
        if not m:
            continue
        op, shape, mult_s, pack_mod = m.group(1), m.group(2), m.group(3), m.group(4)
        mult = int(mult_s)
        packing = "sparse16b" if pack_mod in ("pack::16b", "unpack::16b") else "packed"
        cols = _TMEM_SHAPE_BASE_COLS[shape] * mult * (2 if packing == "sparse16b" else 1)
        inst = TmemInstr(op=op, shape=shape, mult=mult, packing=packing, cols_per_instr=cols, raw=s)
        if op == "st":
            stores.append(inst)
        else:
            loads.append(inst)

    store_packs = {i.packing for i in stores}
    load_packs = {i.packing for i in loads}
    store_packing = next(iter(store_packs)) if len(store_packs) == 1 else ("mixed" if store_packs else None)
    load_packing = next(iter(load_packs)) if len(load_packs) == 1 else ("mixed" if load_packs else None)

    store_cols = sum(i.cols_per_instr for i in stores)
    load_cols = sum(i.cols_per_instr for i in loads)
    errors: List[str] = []

    packing_mismatch = bool(stores and loads and store_packs != load_packs)
    if packing_mismatch:
        errors.append(
            f"TMEM packing mismatch: tcgen05.st uses {sorted(store_packs)} "
            f"while tcgen05.ld uses {sorted(load_packs)}"
        )
    if stores and loads and store_cols != load_cols:
        errors.append(
            f"TMEM column-span mismatch: store spans {store_cols} cols vs load spans {load_cols} cols"
        )
    if alloc_cols is not None:
        if alloc_cols > 512:
            errors.append(f"TMEM alloc_cols={alloc_cols} exceeds SM100 hardware limit 512")
        if store_cols > alloc_cols:
            errors.append(f"TMEM store OOB: spans {store_cols} cols > alloc_cols={alloc_cols}")
        if load_cols > alloc_cols:
            errors.append(f"TMEM load OOB: spans {load_cols} cols > alloc_cols={alloc_cols}")

    return TmemAuditReport(
        ok=(len(errors) == 0),
        stores=stores,
        loads=loads,
        store_packing=store_packing,
        load_packing=load_packing,
        packing_mismatch=packing_mismatch,
        store_cols_spanned=store_cols,
        load_cols_spanned=load_cols,
        alloc_cols=alloc_cols,
        errors=errors,
    )


if __name__ == "__main__":
    run_self_tests()
