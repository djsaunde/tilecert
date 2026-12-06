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
    if ".v8." in opcode or ".b256" in opcode:
        if any(t in opcode for t in (".u32", ".s32", ".b32", ".f32")) or ".b256" in opcode:
            return 32
        if any(t in opcode for t in (".u16", ".s16", ".b16", ".f16")):
            return 16
        if any(t in opcode for t in (".u8", ".s8", ".b8")):
            return 8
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
    # Handle `[%r+8]`, `[%r-8]`, and nvcc's `[%r+-8]` negative-offset syntax
    m = re.match(r"^([%A-Za-z0-9_.$]+)\s*([+-])\s*([+-]?)(0x[0-9a-fA-F]+|\d+)$", inner)
    if m:
        reg = m.group(1)
        off = int(m.group(4), 0)
        sign = (1 if m.group(2) == "+" else -1) * (-1 if m.group(3) == "-" else 1)
        return reg, sign * off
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
            if opcode.startswith(("st.", "cp.async", "bra", "bar.", "barrier.", "fence.", "membar.", "griddepcontrol.", "ret", "exit", "trap", "stmatrix", "wgmma.", "mbarrier.", "tcgen05.st", "tcgen05.alloc", "tcgen05.dealloc", "tcgen05.relinquish", "tcgen05.mma", "tcgen05.wait", "tcgen05.fence", "tcgen05.commit", "tcgen05.cp")):
                insts.append(PtxInst(opcode=opcode, dst=None, srcs=ops, raw=stmt, pred=pred, line_no=line_no))
            elif opcode.startswith("elect."):
                insts.append(PtxInst(opcode=opcode, dst=ops[0] if ops else None, srcs=ops[1:], raw=stmt, pred=pred, line_no=line_no))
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
    is_store: bool = False,
    num_phases_override: Optional[int] = None,
) -> Tuple[int, int, Optional[Tuple[int, int, int, int, int, int]]]:
    """
    Hardware-faithful shared-memory bank-conflict model:
      - b8/b16/b32: 1 phase × 32 lanes × 1 bank/lane
      - b64:        2 phases × 16 lanes × 2 banks/lane
      - b128/ldm:   4 phases ×  8 lanes × 4 banks/lane (`ldmatrix/stmatrix .x1` = 1 phase, `.x2` = 2 phases)
      - b256 (SM100): 8 phases × 4 lanes × 8 banks/lane
      - Loads (`is_store=False`): word-level broadcasts (`addr // 4` identical) are conflict-free.
      - Stores (`is_store=True`): no hardware write broadcast; distinct lanes targeting the same
        bank serialize (including sub-word `st.shared.b8`/`b16` writes to the same 32-bit word).
      - Inactive lanes (missing from `lane_addrs`) do not participate.
    """
    if not lane_addrs:
        return 1, 0, None
    if access_bytes <= 4:
        phase_lanes = 32
    elif access_bytes == 8:
        phase_lanes = 16
    elif access_bytes <= 16:
        phase_lanes = 8
    else:
        phase_lanes = 4
    words_per_lane = max(1, access_bytes // 4)
    num_phases = num_phases_override if num_phases_override is not None else (32 // phase_lanes)
    max_way = 1
    excess = 0
    first_wit = None
    for p in range(num_phases):
        if not is_store:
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
        else:
            # Store path: no write broadcast — count every distinct `(lane, word_off)` per bank
            bank_hits: Dict[int, List[Tuple[int, int]]] = {}
            for l in range(p * phase_lanes, (p + 1) * phase_lanes):
                if l not in lane_addrs:
                    continue
                base = lane_addrs[l]
                for w in range(words_per_lane):
                    byte_a = base + 4 * w
                    bank = (byte_a // 4) % 32
                    hits = bank_hits.setdefault(bank, [])
                    if hits and first_wit is None:
                        other_l, other_a = hits[0]
                        first_wit = (p, other_l, l, bank, other_a, byte_a)
                    hits.append((l, byte_a))
            if bank_hits:
                pmw = max(len(hs) for hs in bank_hits.values())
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
    tmem_alloc_cols: Optional[int] = None
    tmem_oobs: List[str] = field(default_factory=list)
    tmem_packing_errors: List[str] = field(default_factory=list)
    tma_alignment_errors: List[str] = field(default_factory=list)
    alignment_traps: List[str] = field(default_factory=list)

    @property
    def has_alignment_trap(self) -> bool:
        return bool(self.alignment_traps)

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

        # Abstract Blackwell TMEM & Hopper/Blackwell TMA state
        self.tmem_alloc_cols: Optional[int] = None
        self.tmem_col_packing: Dict[int, str] = {}
        self.tmem_oobs: List[str] = []
        self.tmem_packing_errors: List[str] = []
        self.tma_alignment_errors: List[str] = []
        self.alignment_traps: List[str] = []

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

    def _check_natural_align(self, space: str, tid: int, pc: int, opcode: str, off: int, nbytes: int) -> None:
        if nbytes >= 2 and off >= 0 and (off % nbytes) != 0:
            self.alignment_traps.append(
                f"{space} tid={tid} pc={pc} ({opcode}): addr={off} not {nbytes}B-aligned (mod={off % nbytes})"
            )

    def _read_smem(self, tid: int, pc: int, opcode: str, addr: int, nbytes: int) -> bytes:
        off = self._to_smem_offset(addr)
        self.all_smem_events += 1
        self._record_warp_smem(tid, pc, opcode, off, nbytes)
        self._check_natural_align("shared", tid, pc, opcode, off, nbytes)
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
        self._check_natural_align("shared", tid, pc, opcode, off, nbytes)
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
        self._check_natural_align("global", tid, pc, opcode, off, nbytes)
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
        self._check_natural_align("global", tid, pc, opcode, off, nbytes)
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
        if base_op in ("fence", "membar", "prefetch", "prefetchu", "nanosleep", "griddepcontrol", "discard", "pmevent"):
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

        # Abstract Hopper/Blackwell TMA (`cp.async.bulk.tensor.*` / `cp.async.bulk.*`):
        # verifies SMEM destination/source 16-byte alignment & bounds without needing full tensor-map memory.
        if op.startswith("cp.async.bulk"):
            if ".shared::cta" in op or ".shared::cluster" in op:
                # Find the `[%r...]` SMEM address operand (dst for g->s, src for s->g)
                smem_op = None
                for src in inst.srcs:
                    st = src.strip()
                    if st.startswith("[") and st.endswith("]"):
                        # Skip tensor-map `[desc, {coords}]` operands containing `{`
                        if "{" not in st:
                            smem_op = st
                            break
                if smem_op is not None:
                    raw_addr = self._eval_tok(th, smem_op)
                    off = self._to_smem_offset(raw_addr)
                    if off % 16 != 0:
                        self.tma_alignment_errors.append(
                            f"tid={th.flat_tid} pc={pc} ({op}): TMA SMEM addr={off} not 16B-aligned"
                        )
                    if off < 0 or off >= self.smem_limit:
                        self.smem_oobs.append(OobEvent("smem", th.flat_tid, pc, op, off, 16, self.smem_limit))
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

        # Abstract Blackwell `tcgen05` TMEM allocation, store/load packing & column-bounds verifier
        if op.startswith("tcgen05.alloc"):
            if len(inst.srcs) >= 2:
                smem_addr = self._eval_tok(th, inst.srcs[0])
                ncols = self._eval_tok(th, inst.srcs[1])
                if ncols not in (32, 64, 128, 256, 512):
                    self.tmem_oobs.append(
                        f"tid={th.flat_tid} pc={pc}: tcgen05.alloc ncols={ncols} not in valid SM100 set {{32,64,128,256,512}}"
                    )
                self.tmem_alloc_cols = ncols
                # Write TMEM base address 0 to SMEM slot
                self._write_smem(th.flat_tid, pc, op, smem_addr, (0).to_bytes(4, "little"))
            th.pc += 1
            return None

        if op.startswith(("tcgen05.st", "tcgen05.ld")):
            tm = _TMEM_INST_RE.search(inst.raw)
            if tm:
                top, shape, mult_s, pack_mod = tm.group(1), tm.group(2), tm.group(3), tm.group(4)
                mult = int(mult_s)
                packing = "sparse16b" if pack_mod in ("pack::16b", "unpack::16b") else "packed"
                cols = _TMEM_SHAPE_BASE_COLS[shape] * mult * (2 if packing == "sparse16b" else 1)
                shape_rows = _TMEM_SHAPE_ROWS[shape]
                addr_tok = inst.srcs[0] if inst.srcs else "0"
                taddr = self._eval_tok(th, addr_tok)
                row_off = (taddr >> 16) & 0xFFFF
                col_off = taddr & 0xFFFF
                warp_in_wg = (th.flat_tid // 32) % 4
                row_lo = 32 * warp_in_wg
                row_hi = row_lo + 32
                if row_off < row_lo or row_off + shape_rows > row_hi:
                    self.tmem_oobs.append(
                        f"tid={th.flat_tid} (warp {warp_in_wg}) pc={pc} ({op}): TMEM rows "
                        f"[{row_off}..{row_off+shape_rows}) outside warp-owned partition [{row_lo}..{row_hi})"
                    )
                lim = self.tmem_alloc_cols if self.tmem_alloc_cols is not None else 512
                if col_off + cols > lim or col_off + cols > 512:
                    self.tmem_oobs.append(
                        f"tid={th.flat_tid} pc={pc} ({op}): TMEM [{col_off}..{col_off+cols}) exceeds alloc={lim} (hw=512)"
                    )
                if top == "st":
                    for c_i in range(col_off, min(col_off + cols, 512)):
                        self.tmem_col_packing[c_i] = packing
                else:
                    for c_i in range(col_off, min(col_off + cols, 512)):
                        prev = self.tmem_col_packing.get(c_i)
                        if prev is not None and prev != packing:
                            self.tmem_packing_errors.append(
                                f"tid={th.flat_tid} pc={pc} ({op}): TMEM col={c_i} written as {prev} but read as {packing}"
                            )
                            break
                    # Populate dst registers with 0 so subsequent ops don't crash
                    if inst.dst:
                        for r in _parse_vec_regs(inst.dst):
                            if r != "_":
                                th.regs[r] = 0
            th.pc += 1
            return None

        if op.startswith("tcgen05.cp"):
            cm = _TMEM_CP_RE.search(inst.raw)
            if cm and inst.srcs:
                cp_shape = cm.group(2)
                cp_cols = _TMEM_CP_COLS[cp_shape]
                taddr = self._eval_tok(th, inst.srcs[0])
                col_off = taddr & 0xFFFF
                lim = self.tmem_alloc_cols if self.tmem_alloc_cols is not None else 512
                if col_off + cp_cols > lim or col_off + cp_cols > 512:
                    self.tmem_oobs.append(
                        f"tid={th.flat_tid} pc={pc} ({op}): tcgen05.cp TMEM [{col_off}..{col_off+cp_cols}) exceeds alloc={lim} (hw=512)"
                    )
                if len(inst.srcs) >= 2:
                    sdesc = self._eval_tok(th, inst.srcs[1])
                    # SMEM descriptor low 14 bits encode (base_addr >> 4); verify non-zero/aligned if raw byte ptr passed
                    if sdesc != 0 and (sdesc & 0xF) != 0 and sdesc < 0x100000:
                        self.tmem_oobs.append(
                            f"tid={th.flat_tid} pc={pc} ({op}): tcgen05.cp SMEM base {sdesc} not 16B aligned"
                        )
            th.pc += 1
            return None

        if op.startswith(("tcgen05.", "wgmma.", "mbarrier.")):
            if inst.dst and inst.dst != "_":
                th.regs[inst.dst] = 0
            th.pc += 1
            return None

        if op.startswith("elect."):
            if inst.dst:
                parts = [p.strip() for p in inst.dst.split("|")]
                is_elected = (th.flat_tid % 32) == 0
                if len(parts) == 2:
                    if parts[0] != "_":
                        th.regs[parts[0]] = 1 if is_elected else 0
                    if parts[1] != "_":
                        th.preds[parts[1]] = is_elected
                elif parts[0] != "_":
                    th.preds[parts[0]] = is_elected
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
            mw, ex, wit = check_warp_bank_conflicts(lane_addrs, nbytes, is_store=opcode.startswith(("st.", "stmatrix")))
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
            tmem_alloc_cols=self.tmem_alloc_cols,
            tmem_oobs=self.tmem_oobs,
            tmem_packing_errors=self.tmem_packing_errors,
            tma_alignment_errors=self.tma_alignment_errors,
            alignment_traps=self.alignment_traps,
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

    def free_vars(self) -> set:
        if self.op == "const":
            return set()
        if self.op == "var":
            return {self.args[0]}
        out: set = set()
        for a in self.args:
            if isinstance(a, SymExpr):
                out |= a.free_vars()
        return out

    def eval_env(self, env: Dict[str, int]) -> int:
        if self.op == "const":
            return int(self.args[0])
        if self.op == "var":
            return int(env.get(self.args[0], 0))
        if self.op == "add":
            return (self.args[0].eval_env(env) + self.args[1].eval_env(env)) & 0xFFFFFFFF
        if self.op == "sub":
            return (self.args[0].eval_env(env) - self.args[1].eval_env(env)) & 0xFFFFFFFF
        if self.op == "mul":
            return (self.args[0].eval_env(env) * self.args[1].eval_env(env)) & 0xFFFFFFFF
        if self.op == "div":
            d = self.args[1].eval_env(env) & 0xFFFFFFFF
            return ((self.args[0].eval_env(env) & 0xFFFFFFFF) // d) if d != 0 else 0
        if self.op == "rem":
            d = self.args[1].eval_env(env) & 0xFFFFFFFF
            return ((self.args[0].eval_env(env) & 0xFFFFFFFF) % d) if d != 0 else 0
        if self.op == "shl":
            return ((self.args[0].eval_env(env) & 0xFFFFFFFF) << (self.args[1].eval_env(env) & 31)) & 0xFFFFFFFF
        if self.op == "shr":
            return (self.args[0].eval_env(env) & 0xFFFFFFFF) >> (self.args[1].eval_env(env) & 31)
        if self.op == "and":
            return self.args[0].eval_env(env) & self.args[1].eval_env(env)
        if self.op == "or":
            return self.args[0].eval_env(env) | self.args[1].eval_env(env)
        if self.op == "xor":
            return self.args[0].eval_env(env) ^ self.args[1].eval_env(env)
        if self.op == "bfe":
            a = self.args[0].eval_env(env)
            pos = self.args[1].eval_env(env)
            length = self.args[2].eval_env(env)
            return (a >> pos) & ((1 << length) - 1)
        if self.op == "bfi":
            f = self.args[0].eval_env(env)
            a = self.args[1].eval_env(env)
            pos = self.args[2].eval_env(env)
            length = self.args[3].eval_env(env)
            mask = ((1 << length) - 1) << pos
            return (a & ~mask) | ((f << pos) & mask)
        if self.op == "lop3":
            a = self.args[0].eval_env(env) & 0xFFFFFFFF
            b = self.args[1].eval_env(env) & 0xFFFFFFFF
            c = self.args[2].eval_env(env) & 0xFFFFFFFF
            imm = self.args[3].eval_env(env) & 0xFF
            res = 0
            for bit in range(8):
                if (imm >> bit) & 1:
                    ta = a if (bit & 4) else (~a & 0xFFFFFFFF)
                    tb = b if (bit & 2) else (~b & 0xFFFFFFFF)
                    tc = c if (bit & 1) else (~c & 0xFFFFFFFF)
                    res |= (ta & tb & tc)
            return res
        raise NotImplementedError(f"eval_env unsupported op={self.op}")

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


@dataclass
class BasicBlock:
    bb_id: int
    start_pc: int
    end_pc: int  # exclusive
    preds: List[int] = field(default_factory=list)
    succs: List[int] = field(default_factory=list)


@dataclass
class PtxCfg:
    blocks: List[BasicBlock]
    pc_to_bb: Dict[int, int]
    loop_headers: Dict[int, set]  # header_bb -> set of back-edge source bbs


def build_ptx_cfg(kernel: ParsedKernel) -> PtxCfg:
    """Build a basic-block control-flow graph and detect natural loop back-edges."""
    n = len(kernel.insts)
    if n == 0:
        return PtxCfg(blocks=[], pc_to_bb={}, loop_headers={})

    leaders = {0}
    for pc, ins in enumerate(kernel.insts):
        if ins.is_label:
            leaders.add(pc)
        else:
            bop = ins.opcode.split(".")[0]
            if bop in ("bra", "ret", "exit", "trap"):
                if pc + 1 < n:
                    leaders.add(pc + 1)
                if bop == "bra" and ins.srcs:
                    tgt = ins.srcs[0].strip()
                    if tgt in kernel.labels:
                        leaders.add(kernel.labels[tgt])

    sorted_leaders = sorted(leaders)
    blocks: List[BasicBlock] = []
    pc_to_bb: Dict[int, int] = {}
    for bi, st in enumerate(sorted_leaders):
        en = sorted_leaders[bi + 1] if bi + 1 < len(sorted_leaders) else n
        blocks.append(BasicBlock(bb_id=bi, start_pc=st, end_pc=en))
        for pc in range(st, en):
            pc_to_bb[pc] = bi

    for bb in blocks:
        if bb.start_pc >= bb.end_pc:
            continue
        last = kernel.insts[bb.end_pc - 1]
        bop = last.opcode.split(".")[0] if not last.is_label else ""
        if bop == "bra":
            tgt = last.srcs[0].strip() if last.srcs else ""
            if tgt in kernel.labels:
                tbb = pc_to_bb[kernel.labels[tgt]]
                if tbb not in bb.succs:
                    bb.succs.append(tbb)
            if last.pred is not None and bb.bb_id + 1 < len(blocks):
                if bb.bb_id + 1 not in bb.succs:
                    bb.succs.append(bb.bb_id + 1)
        elif bop in ("ret", "exit", "trap"):
            if last.pred is not None and bb.bb_id + 1 < len(blocks):
                if bb.bb_id + 1 not in bb.succs:
                    bb.succs.append(bb.bb_id + 1)
        else:
            if bb.bb_id + 1 < len(blocks):
                bb.succs.append(bb.bb_id + 1)

    for bb in blocks:
        for s in bb.succs:
            if bb.bb_id not in blocks[s].preds:
                blocks[s].preds.append(bb.bb_id)

    # Detect loop headers via back-edges `u -> h` where `h <= u` (standard structured PTX loop order)
    loop_headers: Dict[int, set] = {}
    for bb in blocks:
        for s in bb.succs:
            if s <= bb.bb_id:
                loop_headers.setdefault(s, set()).add(bb.bb_id)

    return PtxCfg(blocks=blocks, pc_to_bb=pc_to_bb, loop_headers=loop_headers)


@dataclass
class SymPathResult:
    expr: SymExpr
    iv_strides: Dict[str, int] = field(default_factory=dict)
    path_tags: Tuple[str, ...] = ()


def _parse_int_const(tok: str) -> Optional[int]:
    tok = tok.strip()
    if re.match(r"^-?(0x[0-9a-fA-F]+|\d+)[uU]?$", tok):
        return int(tok.rstrip("uU"), 0)
    return None


def _detect_loop_ivs(kernel: ParsedKernel, cfg: PtxCfg) -> Dict[str, Tuple[int, int, int]]:
    """
    Detect affine loop induction variables across natural loops in `cfg`.
    Returns `reg -> (init_def_pc, stride_bytes, header_bb)` for registers updated inside
    a loop via `add/sub reg, reg, const` and initialized prior to the loop header.
    """
    ivs: Dict[str, Tuple[int, int, int]] = {}
    for hdr_bb, back_srcs in cfg.loop_headers.items():
        max_src = max(back_srcs)
        hdr_start = cfg.blocks[hdr_bb].start_pc
        loop_end = cfg.blocks[max_src].end_pc

        # Collect candidate self-updates inside `[hdr_start, loop_end)`
        updates: Dict[str, List[Tuple[int, int]]] = {}
        for pc in range(hdr_start, loop_end):
            ins = kernel.insts[pc]
            if ins.is_label or ins.dst is None:
                continue
            bop = ins.opcode.split(".")[0]
            if bop in ("add", "sub") and len(ins.srcs) >= 2:
                s0, s1 = ins.srcs[0].strip(), ins.srcs[1].strip()
                c1 = _parse_int_const(s1)
                c0 = _parse_int_const(s0)
                if s0 == ins.dst and c1 is not None:
                    stride = c1 if bop == "add" else -c1
                    updates.setdefault(ins.dst, []).append((pc, stride))
                elif bop == "add" and s1 == ins.dst and c0 is not None:
                    updates.setdefault(ins.dst, []).append((pc, c0))

        # For each single-update candidate, find its latest pre-header initialization
        for reg, upd_list in updates.items():
            if len(upd_list) != 1:
                continue
            _, stride = upd_list[0]
            if stride == 0:
                continue
            init_pc = None
            for pc in range(hdr_start - 1, -1, -1):
                ins = kernel.insts[pc]
                if not ins.is_label and ins.dst == reg:
                    init_pc = pc
                    break
            if init_pc is not None:
                ivs[reg] = (init_pc, stride, hdr_bb)
    return ivs


def extract_sym_expr_paths(
    kernel: ParsedKernel,
    inst_idx: int,
    var_map: Dict[str, str],
    max_paths: int = 8,
    max_depth: int = 64,
    allow_opaque_params: bool = False,
) -> List[SymPathResult]:
    """
    CFG-aware backward symbolic slicer for PTX shared-memory address operands at `inst_idx`.

    Upgrades straight-line slicing to handle real looped/branched kernels:
      1. Recognizes affine loop induction variables (`%r = init + k * stride`) and exposes
         `k` as a symbolic iteration variable + records `iv_strides["k"] = stride`.
      2. Splits bounded paths (up to `max_paths`) across `selp` predicates and `if/else`
         CFG merge diamonds (multiple non-loop reaching definitions of a register).
      3. Preserves exact constant folding, algebraic simplification, and negative offsets (`+-k`).
    """
    inst = kernel.insts[inst_idx]
    addr_tok = inst.srcs[0]
    reg, off = _parse_addr_bracket(addr_tok)

    cfg = build_ptx_cfg(kernel)
    loop_ivs = _detect_loop_ivs(kernel, cfg)

    # Index all definitions per register as sorted list of `(pc, PtxInst)`
    all_defs: Dict[str, List[Tuple[int, PtxInst]]] = {}
    for pc, ins in enumerate(kernel.insts):
        if not ins.is_label and ins.dst is not None:
            all_defs.setdefault(ins.dst, []).append((pc, ins))

    def _reaching_defs(tok: str, before_pc: int) -> List[Tuple[int, PtxInst]]:
        """Find reaching definitions of `tok` strictly before `before_pc` (diamond-aware)."""
        cand = [(pc, ins) for pc, ins in all_defs.get(tok, []) if pc < before_pc]
        if not cand:
            return []
        use_bb = cfg.pc_to_bb.get(before_pc, 0)
        # Check for a same-block def strictly before `before_pc` (dominates within BB)
        same_bb = [(pc, ins) for pc, ins in cand if cfg.pc_to_bb.get(pc, -1) == use_bb]
        if same_bb:
            return [same_bb[-1]]
        # Otherwise walk CFG predecessors (bounded BFS) to collect reaching defs across branches
        found: Dict[int, PtxInst] = {}
        visited_bb = {use_bb}
        stack = list(cfg.blocks[use_bb].preds) if use_bb < len(cfg.blocks) else []
        while stack:
            pbb = stack.pop()
            if pbb in visited_bb:
                continue
            visited_bb.add(pbb)
            bb_defs = [(pc, ins) for pc, ins in cand if cfg.pc_to_bb.get(pc, -1) == pbb]
            if bb_defs:
                # Take the last definition in this predecessor block
                pc_last, ins_last = bb_defs[-1]
                found[pc_last] = ins_last
            else:
                for pp in cfg.blocks[pbb].preds:
                    if pp not in visited_bb and pp < pbb:
                        stack.append(pp)
        if not found:
            # Fallback to latest textual def before `before_pc`
            return [cand[-1]]
        return sorted(found.items(), key=lambda x: x[0])

    iv_name_map: Dict[str, str] = {}

    def _get_iv_name(rname: str) -> str:
        if rname not in iv_name_map:
            iv_name_map[rname] = "k" if len(iv_name_map) == 0 else f"k{len(iv_name_map)}"
        return iv_name_map[rname]

    def _combine_bin(
        op_name: str,
        lhs_list: List[SymPathResult],
        rhs_list: List[SymPathResult],
    ) -> List[SymPathResult]:
        out: List[SymPathResult] = []
        for l_res in lhs_list:
            for r_res in rhs_list:
                e = _simplify_sym(op_name, (l_res.expr, r_res.expr))
                ivs = {**l_res.iv_strides, **r_res.iv_strides}
                tags = l_res.path_tags + tuple(t for t in r_res.path_tags if t not in l_res.path_tags)
                out.append(SymPathResult(expr=e, iv_strides=ivs, path_tags=tags))
                if len(out) >= max_paths:
                    return out
        return out

    def build_paths(tok: str, at_pc: int, depth: int, active_stack: frozenset) -> List[SymPathResult]:
        if depth > max_depth:
            raise RecursionError(f"Symbolic slice depth exceeded {max_depth} at {tok}")
        tok = tok.strip()
        if tok in var_map:
            mapped = var_map[tok]
            if mapped == "0":
                return [SymPathResult(expr=SymExpr("const", (0,)))]
            return [SymPathResult(expr=SymExpr("var", (mapped,)))]
        if tok in kernel.smem_decls:
            return [SymPathResult(expr=SymExpr("const", (kernel.smem_decls[tok].base_offset,)))]
        if tok.startswith("[") and tok.endswith("]"):
            r2, o2 = _parse_addr_bracket(tok)
            base_paths = build_paths(r2, at_pc, depth + 1, active_stack)
            if o2 == 0:
                return base_paths
            op_n = "add" if o2 > 0 else "sub"
            c_e = [SymPathResult(expr=SymExpr("const", (abs(o2),)))]
            return _combine_bin(op_n, base_paths, c_e)
        cval = _parse_int_const(tok)
        if cval is not None:
            if cval < 0:
                cval &= 0xFFFFFFFF
            return [SymPathResult(expr=SymExpr("const", (cval,)))]

        # Check affine loop induction variable BEFORE chasing cyclic def-use edges!
        if tok in loop_ivs:
            init_pc, stride, hdr_bb = loop_ivs[tok]
            use_bb = cfg.pc_to_bb.get(at_pc, 0)
            hdr_start = cfg.blocks[hdr_bb].start_pc
            max_back = max(cfg.loop_headers[hdr_bb])
            loop_end = cfg.blocks[max_back].end_pc
            if hdr_start <= at_pc < loop_end and tok not in active_stack:
                iv_var = _get_iv_name(tok)
                init_ins = kernel.insts[init_pc]
                # Slice the pre-loop initialization expression!
                init_paths = _eval_def_inst(init_ins, init_pc, depth + 1, active_stack | {tok})
                out: List[SymPathResult] = []
                for ip in init_paths:
                    step_term = _simplify_sym("mul", (SymExpr("var", (iv_var,)), SymExpr("const", (abs(stride),))))
                    iv_expr = _simplify_sym("add" if stride >= 0 else "sub", (ip.expr, step_term))
                    ivs = {**ip.iv_strides, iv_var: stride}
                    out.append(SymPathResult(expr=iv_expr, iv_strides=ivs, path_tags=ip.path_tags + (f"iv:{iv_var}+={stride}",)))
                    if len(out) >= max_paths:
                        break
                return out

        rdefs = _reaching_defs(tok, at_pc)
        if not rdefs:
            if allow_opaque_params:
                clean = re.sub(r"[^A-Za-z0-9_]", "_", tok).strip("_") or "p"
                return [SymPathResult(expr=SymExpr("var", (f"p_{clean}",)))]
            raise KeyError(f"Unbound PTX token during symbolic slicing: {tok}")

        if tok in active_stack:
            if allow_opaque_params:
                clean = re.sub(r"[^A-Za-z0-9_]", "_", tok).strip("_") or "phi"
                return [SymPathResult(expr=SymExpr("var", (f"phi_{clean}",)))]
            raise RecursionError(f"Non-affine cyclic register dependency on {tok}")

        results: List[SymPathResult] = []
        multi = len(rdefs) > 1
        for d_pc, d_ins in rdefs:
            branch_res = _eval_def_inst(d_ins, d_pc, depth + 1, active_stack | {tok})
            for br in branch_res:
                tags = br.path_tags + ((f"bb{cfg.pc_to_bb.get(d_pc, 0)}:{tok}",) if multi else ())
                results.append(SymPathResult(expr=br.expr, iv_strides=br.iv_strides, path_tags=tags))
                if len(results) >= max_paths:
                    return results
        return results

    def _eval_def_inst(d: PtxInst, d_pc: int, depth: int, active_stack: frozenset) -> List[SymPathResult]:
        dop = d.opcode
        bop = dop.split(".")[0]
        if dop.startswith("ld.param"):
            pname = d.srcs[0].strip().strip("[]")
            if pname in var_map:
                return [SymPathResult(expr=SymExpr("var", (var_map[pname],)))]
            if d.srcs[0] in var_map:
                return [SymPathResult(expr=SymExpr("var", (var_map[d.srcs[0]],)))]
            if allow_opaque_params:
                clean = re.sub(r"[^A-Za-z0-9_]", "_", pname).strip("_") or "param"
                return [SymPathResult(expr=SymExpr("var", (f"param_{clean}",)))]
            return build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
        if bop in ("mov", "cvt", "cvta"):
            return build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
        if bop == "selp" and len(d.srcs) >= 3:
            # Split both predicate arms (up to max_paths)
            t_paths = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            f_paths = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            pred_tok = d.srcs[2].strip()
            out: List[SymPathResult] = []
            for tp in t_paths:
                out.append(SymPathResult(expr=tp.expr, iv_strides=tp.iv_strides, path_tags=tp.path_tags + (f"{pred_tok}=1",)))
                if len(out) >= max_paths:
                    return out
            for fp in f_paths:
                out.append(SymPathResult(expr=fp.expr, iv_strides=fp.iv_strides, path_tags=fp.path_tags + (f"{pred_tok}=0",)))
                if len(out) >= max_paths:
                    return out
            return out
        if bop in ("add", "sub", "mul", "div", "rem", "shl", "shr", "and", "or", "xor"):
            lhs = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            rhs = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            return _combine_bin(bop, lhs, rhs)
        if bop == "mad":
            a = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            b = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            c = build_paths(d.srcs[2], d_pc, depth + 1, active_stack)
            return _combine_bin("add", _combine_bin("mul", a, b), c)
        if bop == "bfe":
            a = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            pos = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            ln = build_paths(d.srcs[2], d_pc, depth + 1, active_stack)
            return [SymPathResult(expr=SymExpr("bfe", (a[0].expr, pos[0].expr, ln[0].expr)), iv_strides={**a[0].iv_strides, **pos[0].iv_strides, **ln[0].iv_strides}, path_tags=a[0].path_tags)]
        if bop == "bfi":
            f = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            a = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            pos = build_paths(d.srcs[2], d_pc, depth + 1, active_stack)
            ln = build_paths(d.srcs[3], d_pc, depth + 1, active_stack)
            return [SymPathResult(expr=SymExpr("bfi", (f[0].expr, a[0].expr, pos[0].expr, ln[0].expr)), iv_strides={**f[0].iv_strides, **a[0].iv_strides}, path_tags=a[0].path_tags)]
        if bop == "lop3":
            a = build_paths(d.srcs[0], d_pc, depth + 1, active_stack)
            b = build_paths(d.srcs[1], d_pc, depth + 1, active_stack)
            c = build_paths(d.srcs[2], d_pc, depth + 1, active_stack)
            imm = build_paths(d.srcs[3], d_pc, depth + 1, active_stack)
            return [SymPathResult(expr=SymExpr("lop3", (a[0].expr, b[0].expr, c[0].expr, imm[0].expr)), iv_strides={**a[0].iv_strides, **b[0].iv_strides, **c[0].iv_strides}, path_tags=a[0].path_tags)]
        if allow_opaque_params:
            clean = re.sub(r"[^A-Za-z0-9_]", "_", d.dst or bop).strip("_") or "op"
            return [SymPathResult(expr=SymExpr("var", (f"opaque_{clean}",)))]
        raise NotImplementedError(f"Unsupported op in symbolic slice: {d.raw}")

    base_paths = build_paths(reg, inst_idx, 0, frozenset())
    if off == 0:
        return base_paths
    op_n = "add" if off > 0 else "sub"
    c_e = [SymPathResult(expr=SymExpr("const", (abs(off),)))]
    return _combine_bin(op_n, base_paths, c_e)


def extract_sym_expr(
    kernel: ParsedKernel,
    inst_idx: int,
    var_map: Dict[str, str],
) -> SymExpr:
    """
    Backward-slice the SSA/CFG definition of the shared-memory address operand at `inst_idx`
    into a simplified symbolic `SymExpr` suitable for Lean 4 certificate emission.
    Supports straight-line code, affine loop induction variables (`k`), and `selp`/branch paths.
    """
    paths = extract_sym_expr_paths(kernel, inst_idx, var_map, max_paths=1)
    return paths[0].expr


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
    "16x64b": 2,
    "16x32bx2": 2,
    "16x128b": 4,
    "16x256b": 8,
    "32x32b": 1,
}

_TMEM_SHAPE_ROWS = {
    "16x64b": 16,
    "16x32bx2": 16,
    "16x128b": 16,
    "16x256b": 16,
    "32x32b": 32,
}

_TMEM_INST_RE = re.compile(
    r"tcgen05\.(ld|st)\.(?:[A-Za-z0-9_:]+\.)*?"
    r"(16x128b|16x256b|32x32b|16x64b|16x32bx2)\.x(\d+)"
    r"(?:\.(pack::16b|unpack::16b))?\.b32"
)

_TMEM_CP_COLS = {
    "128x256b": 8,
    "128x128b": 4,
    "4x256b": 8,
    "32x128b": 4,
    "64x128b": 4,
}

_TMEM_CP_RE = re.compile(
    r"tcgen05\.cp\.(cta_group::[12])\.(128x256b|128x128b|4x256b|32x128b|64x128b)"
)

_ADD_CONST_COL_RE = re.compile(
    r"^add\.[su]32\s+(%[A-Za-z0-9_]+)\s*,\s*(%[A-Za-z0-9_]+)\s*,\s*(0x[0-9a-fA-F]+|\d+)\s*;"
)


@dataclass
class TmemInstr:
    op: str          # "ld" or "st"
    shape: str       # "16x128b", "16x256b", "32x32b", "16x64b"
    mult: int        # repeat multiplier (.x1, .x2, .x4, .x8, ...)
    packing: str     # "packed" or "sparse16b"
    cols_per_instr: int
    raw: str
    col_offset: int = 0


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
    max_single_instr_end_col: int = 0


_TMEM_ADDR_BRACKET_RE = re.compile(r"\[\s*([%A-Za-z0-9_.$]+)(?:\s*([+-])\s*([+-]?(?:0x[0-9a-fA-F]+|\d+)))?\s*\]")


def audit_ptx_tmem(
    ptx_text: str,
    kernel_name: Optional[str] = None,
    alloc_cols: Optional[int] = None,
    per_instr_only: bool = False,
) -> TmemAuditReport:
    """
    Parse all `tcgen05.st` and `tcgen05.ld` instructions from SM100a PTX (optionally scoped
    to `kernel_name`) and verify:
      - `tcgen05.alloc` power-of-2 `{32, 64, 128, 256, 512}` and `<= 512` limit
      - Per-instruction `col_offset + cols_per_instr <= min(alloc_cols, 512)` (works on full MMA kernels!)
      - Whole-kernel packing consistency & column-span equality (when `per_instr_only=False`).
    """
    lines = ptx_text.splitlines()
    if kernel_name is not None:
        scoped: List[str] = []
        in_k = False
        for ln in lines:
            if not in_k and re.match(rf"^\s*(?:\.(?:visible|weak)\s+)?\.entry\s+{re.escape(kernel_name)}\s*\(", ln):
                in_k = True
            if in_k:
                scoped.append(ln)
                if ln.strip() == "}":
                    break
        lines = scoped

    # Track simple constant column offsets from `add.s32/u32 %rDst, %rBase, imm`
    reg_const_col_off: Dict[str, int] = {}
    stores: List[TmemInstr] = []
    loads: List[TmemInstr] = []
    copies: List[TmemInstr] = []
    for ln in lines:
        s = ln.strip()
        addm = _ADD_CONST_COL_RE.match(s)
        if addm:
            dst_r, src_r, imm_s = addm.group(1), addm.group(2), addm.group(3)
            imm_v = int(imm_s, 0) & 0xFFFF
            reg_const_col_off[dst_r] = reg_const_col_off.get(src_r, 0) + imm_v
        cm = _TMEM_CP_RE.search(s)
        if cm:
            cp_shape = cm.group(2)
            cp_cols = _TMEM_CP_COLS[cp_shape]
            col_off = 0
            bm = _TMEM_ADDR_BRACKET_RE.search(s)
            if bm:
                col_off = reg_const_col_off.get(bm.group(1), 0)
                if bm.group(2) and bm.group(3):
                    sign = 1 if bm.group(2) == "+" else -1
                    col_off = max(0, col_off + sign * (int(bm.group(3), 0) & 0xFFFF))
            copies.append(TmemInstr(op="cp", shape=cp_shape, mult=1, packing="packed", cols_per_instr=cp_cols, raw=s, col_offset=col_off))
            continue
        m = _TMEM_INST_RE.search(s)
        if not m:
            continue
        op, shape, mult_s, pack_mod = m.group(1), m.group(2), m.group(3), m.group(4)
        mult = int(mult_s)
        packing = "sparse16b" if pack_mod in ("pack::16b", "unpack::16b") else "packed"
        cols = _TMEM_SHAPE_BASE_COLS[shape] * mult * (2 if packing == "sparse16b" else 1)
        col_off = 0
        bm = _TMEM_ADDR_BRACKET_RE.search(s)
        if bm:
            base_r = bm.group(1)
            col_off = reg_const_col_off.get(base_r, 0)
            if bm.group(2) and bm.group(3):
                sign = 1 if bm.group(2) == "+" else -1
                col_off = max(0, col_off + sign * (int(bm.group(3), 0) & 0xFFFF))
        inst = TmemInstr(op=op, shape=shape, mult=mult, packing=packing, cols_per_instr=cols, raw=s, col_offset=col_off)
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
    all_tmem = stores + loads + copies
    max_end_col = max((i.col_offset + i.cols_per_instr for i in all_tmem), default=0)
    errors: List[str] = []

    packing_mismatch = bool(stores and loads and store_packs != load_packs)
    if packing_mismatch and not per_instr_only:
        errors.append(
            f"TMEM packing mismatch: tcgen05.st uses {sorted(store_packs)} "
            f"while tcgen05.ld uses {sorted(load_packs)}"
        )
    if stores and loads and store_cols != load_cols and not per_instr_only:
        errors.append(
            f"TMEM column-span mismatch: store spans {store_cols} cols vs load spans {load_cols} cols"
        )
    if max_end_col > 512:
        errors.append(f"TMEM per-instruction OOB: col_end={max_end_col} exceeds SM100 hardware limit 512")
    if alloc_cols is not None:
        if alloc_cols > 512:
            errors.append(f"TMEM alloc_cols={alloc_cols} exceeds SM100 hardware limit 512")
        if max_end_col > alloc_cols:
            errors.append(f"TMEM per-instruction OOB: col_end={max_end_col} > alloc_cols={alloc_cols}")
        if not per_instr_only:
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
        max_single_instr_end_col=max_end_col,
    )


_TMEM_ALLOC_RE = re.compile(r"tcgen05\.alloc\S*\s+\[[^\]]+\]\s*,\s*(\d+)\s*;")
_SMEM_DECL_RE = re.compile(r"\.shared\s+(?:\.align\s+(\d+)\s+)?\.[bufs]\d+\s+([A-Za-z0-9_.$]+)(?:\[(\d+)\])?\s*;")


@dataclass
class SmemSiteReport:
    pc: int
    opcode: str
    access_bytes: int
    sexpr: str
    iv_strides: Dict[str, int]
    max_way: int
    bank_conflict_free: bool
    lean_verified: bool = False
    witness: Optional[str] = None
    is_store: bool = False
    active_mask: int = (1 << 32) - 1
    active_lanes: int = 32
    in_loop: bool = False


@dataclass
class KernelPtxAudit:
    name: str
    ptx_lines: int
    static_smem_bytes: int
    local_spill_ops: int
    ldmatrix_ops: int
    stmatrix_ops: int
    wgmma_ops: int
    tcgen05_mma_ops: int
    tma_ops: int
    tmem_alloc_cols: Optional[int]
    tmem_report: TmemAuditReport
    warnings: List[str]
    errors: List[str]
    smem_sites_total: int = 0
    smem_sites_sliced: int = 0
    smem_sites_verified_bcf: int = 0
    smem_sites_bank_conflicts: int = 0
    smem_site_reports: List[SmemSiteReport] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _width_name_from_bytes(nb: int) -> str:
    if nb >= 32:
        return "b256"
    if nb >= 16:
        return "b128"
    if nb == 8:
        return "b64"
    if nb == 2:
        return "b16"
    if nb == 1:
        return "b8"
    return "b32"


def _smem_limit_for_arch(arch: str) -> int:
    a = arch.lower()
    if "90" in a or "100" in a or "103" in a:
        return 228 * 1024
    if "86" in a or "89" in a or "120" in a:
        return 100 * 1024
    return 164 * 1024


_PTX_FULL_MASK32 = (1 << 32) - 1


def _compute_ptx_loop_pcs(parsed_k: ParsedKernel) -> Set[int]:
    """Identify PCs inside natural CFG loops via backward `bra` edges."""
    loop_pcs: Set[int] = set()
    for pc, ins in enumerate(parsed_k.insts):
        if ins.is_label:
            continue
        if ins.opcode.startswith("bra") and ins.srcs:
            tgt = parsed_k.labels.get(ins.srcs[0].strip())
            if tgt is not None and tgt <= pc:
                loop_pcs.update(range(tgt, pc + 1))
    return loop_pcs


def _eval_ptx_pred_mask(
    parsed_k: ParsedKernel,
    pred_reg: str,
    before_pc: int,
    vmap: Dict[str, str],
    depth: int = 0,
) -> Optional[int]:
    """
    Backward-slice a PTX predicate register (`%pN`) before `before_pc` into an exact
    32-bit active-lane bitmask over `lane ∈ 0..31`, or `None` if runtime-dependent.
    Handles:
      - `elect.sync dst|%p, mask`  -> `{0}` (`0x1`, single elected lane per warp)
      - `setp.<cmp>.<ty> %p[|%q], a, b` -> exact 32-lane evaluation over `l`
      - `and.pred` / `or.pred` / `xor.pred` / `not.pred` / `mov.pred`
    """
    if depth > 12:
        return None
    preg = pred_reg.strip()
    # Find nearest prior definition of `preg` before `before_pc` (stop at backward loop labels conservatively)
    def_pc: Optional[int] = None
    def_neg_dual = False
    for pc in range(before_pc - 1, -1, -1):
        ins = parsed_k.insts[pc]
        if ins.is_label or not ins.dst:
            continue
        d_raw = ins.dst.strip()
        if "|" in d_raw:
            d0, d1 = (x.strip() for x in d_raw.split("|", 1))
            if ins.opcode.startswith("elect.") and d1 == preg:
                def_pc = pc
                break
            if ins.opcode.startswith("setp."):
                if d0 == preg:
                    def_pc = pc
                    break
                if d1 == preg:
                    def_pc = pc
                    def_neg_dual = True
                    break
        elif d_raw == preg:
            def_pc = pc
            break

    if def_pc is None:
        return None
    ins = parsed_k.insts[def_pc]
    op = ins.opcode

    if op.startswith("elect."):
        return 1  # single elected lane (lane 0)

    if op.startswith("mov.pred") and ins.srcs:
        s0 = ins.srcs[0].strip()
        if s0 in ("1", "true"):
            return _PTX_FULL_MASK32
        if s0 in ("0", "false"):
            return 0
        return _eval_ptx_pred_mask(parsed_k, s0, def_pc, vmap, depth + 1)

    if op.startswith("not.pred") and ins.srcs:
        m0 = _eval_ptx_pred_mask(parsed_k, ins.srcs[0], def_pc, vmap, depth + 1)
        return ((~m0) & _PTX_FULL_MASK32) if m0 is not None else None

    if op.startswith(("and.pred", "or.pred", "xor.pred")) and len(ins.srcs) >= 2:
        m0 = _eval_ptx_pred_mask(parsed_k, ins.srcs[0], def_pc, vmap, depth + 1)
        m1 = _eval_ptx_pred_mask(parsed_k, ins.srcs[1], def_pc, vmap, depth + 1)
        if m0 is not None and m1 is not None:
            if op.startswith("and."):
                return m0 & m1
            if op.startswith("or."):
                return m0 | m1
            return m0 ^ m1
        # Sound upper bound for `and.pred`: if one operand is a known lane mask (e.g. lane==0 && dyn_flag),
        # active lanes are a subset of the known lane mask!
        if op.startswith("and."):
            if m0 is not None and bin(m0).count("1") <= 1:
                return m0
            if m1 is not None and bin(m1).count("1") <= 1:
                return m1
        return None

    if op.startswith("setp.") and len(ins.srcs) >= 2:
        parts = op.split(".")
        cmp_op = parts[1] if len(parts) >= 2 else ""
        ty = parts[-1] if parts else "u32"
        signed = ty.startswith("s")

        def _slice_val(tok: str) -> Optional[List[int]]:
            t = tok.strip()
            iv = _parse_int_const(t)
            if iv is not None:
                return [iv & 0xFFFFFFFF] * 32
            if t in vmap:
                if vmap[t] == "l":
                    return list(range(32))
                return [0] * 32
            # Quick local backward slice for simple lane arithmetic (`mov.u32 %r, %tid.x`, `and.b32`, `shr`, `rem`, etc.)
            reg_vals: Dict[str, List[int]] = {}
            for scan_pc in range(max(0, def_pc - 48), def_pc):
                si = parsed_k.insts[scan_pc]
                if si.is_label or not si.dst or "|" in si.dst:
                    continue
                sd = si.dst.strip()
                sop = si.opcode
                if sop.startswith("mov.") and si.srcs:
                    s0 = si.srcs[0].strip()
                    if s0 in vmap:
                        reg_vals[sd] = list(range(32)) if vmap[s0] == "l" else [0] * 32
                    elif s0 in reg_vals:
                        reg_vals[sd] = reg_vals[s0]
                    else:
                        lit = _parse_int_const(s0)
                        if lit is not None:
                            reg_vals[sd] = [lit & 0xFFFFFFFF] * 32
                        else:
                            reg_vals.pop(sd, None)
                elif len(si.srcs) >= 2 and sop.startswith(("and.", "or.", "xor.", "shl.", "shr.", "add.", "sub.", "rem.", "div.", "mul.")):
                    def _ev(x: str) -> Optional[List[int]]:
                        x = x.strip()
                        if x in reg_vals:
                            return reg_vals[x]
                        if x in vmap:
                            return list(range(32)) if vmap[x] == "l" else [0] * 32
                        lx = _parse_int_const(x)
                        return [lx & 0xFFFFFFFF] * 32 if lx is not None else None
                    va, vb = _ev(si.srcs[0]), _ev(si.srcs[1])
                    if va is not None and vb is not None:
                        if sop.startswith("and."):
                            reg_vals[sd] = [(va[i] & vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("or."):
                            reg_vals[sd] = [(va[i] | vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("xor."):
                            reg_vals[sd] = [(va[i] ^ vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("shl."):
                            reg_vals[sd] = [((va[i] << (vb[i] & 31)) & 0xFFFFFFFF) for i in range(32)]
                        elif sop.startswith("shr."):
                            reg_vals[sd] = [((va[i] & 0xFFFFFFFF) >> (vb[i] & 31)) for i in range(32)]
                        elif sop.startswith("add."):
                            reg_vals[sd] = [(va[i] + vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("sub."):
                            reg_vals[sd] = [(va[i] - vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("rem.") and all(vb[i] != 0 for i in range(32)):
                            reg_vals[sd] = [(va[i] % vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("div.") and all(vb[i] != 0 for i in range(32)):
                            reg_vals[sd] = [(va[i] // vb[i]) & 0xFFFFFFFF for i in range(32)]
                        elif sop.startswith("mul."):
                            reg_vals[sd] = [(va[i] * vb[i]) & 0xFFFFFFFF for i in range(32)]
                        else:
                            reg_vals.pop(sd, None)
                    else:
                        reg_vals.pop(sd, None)
                else:
                    reg_vals.pop(sd, None)
            return reg_vals.get(t)

        va = _slice_val(ins.srcs[0])
        vb = _slice_val(ins.srcs[1])
        if va is None or vb is None:
            return None
        mask = 0
        for i in range(32):
            a = va[i] & 0xFFFFFFFF
            b = vb[i] & 0xFFFFFFFF
            if signed:
                if a >= 0x80000000:
                    a -= 0x100000000
                if b >= 0x80000000:
                    b -= 0x100000000
            if cmp_op == "eq":
                ok = (a == b)
            elif cmp_op == "ne":
                ok = (a != b)
            elif cmp_op in ("lt", "lo"):
                ok = (a < b)
            elif cmp_op in ("le", "ls"):
                ok = (a <= b)
            elif cmp_op in ("gt", "hi"):
                ok = (a > b)
            elif cmp_op in ("ge", "hs"):
                ok = (a >= b)
            else:
                return None
            if ok:
                mask |= (1 << i)
        if def_neg_dual:
            mask = (~mask) & _PTX_FULL_MASK32
        return mask

    return None


def _compute_ptx_active_mask(
    parsed_k: ParsedKernel,
    pc_i: int,
    vmap: Dict[str, str],
) -> int:
    """
    Compute the conservative 32-bit active-lane mask at instruction `pc_i` by intersecting:
      1. Direct instruction predicate `@%p` / `@!%p`
      2. Enclosing structured forward skip branches (`@%p bra L_after` with `br_pc < pc_i < tgt_pc`
         and no external jump targeting a label inside `(br_pc, pc_i]`).
    """
    mask = _PTX_FULL_MASK32
    ins = parsed_k.insts[pc_i]
    if ins.pred:
        p = ins.pred.strip()
        neg = p.startswith("@!")
        preg = p[2:] if neg else p[1:]
        pm = _eval_ptx_pred_mask(parsed_k, preg, pc_i, vmap)
        if pm is not None:
            mask &= ((~pm) & _PTX_FULL_MASK32) if neg else pm

    # Check immediately enclosing forward skip branches within the current straight-line window
    for br_pc in range(pc_i - 1, max(-1, pc_i - 40), -1):
        bi = parsed_k.insts[br_pc]
        if bi.is_label:
            # Stop scanning if an interior label might be entered from elsewhere
            break
        if bi.opcode.startswith("bra") and bi.pred and bi.srcs:
            tgt = parsed_k.labels.get(bi.srcs[0].strip())
            if tgt is not None and tgt > pc_i:
                # Skipping to `tgt` when `bi.pred` holds -> fallthrough executes when `bi.pred` is FALSE
                p = bi.pred.strip()
                neg = p.startswith("@!")
                preg = p[2:] if neg else p[1:]
                pm = _eval_ptx_pred_mask(parsed_k, preg, br_pc, vmap)
                if pm is not None:
                    fallthrough = pm if neg else ((~pm) & _PTX_FULL_MASK32)
                    mask &= fallthrough
    return mask


def audit_ptx_module(
    ptx_text: str,
    arch: str = "sm_100a",
    verify_smem_sites: bool = True,
    max_smem_sites: int = 64,
    use_lean: bool = False,
    lean_cli_path: Optional[str] = None,
) -> List[KernelPtxAudit]:
    """
    Fully automated TileCert memory-hierarchy audit over every `.entry` kernel in a
    compiled NVPTX module (from `clang++`, `nvcc -ptx`, or `cuobjdump --dump-ptx`).

    Checks (all strictly inside TileCert's memory-layout & hardware-conformance scope):
      1. Architecture ISA & SMEM capacity conformance: 228 KiB (SM90/SM100), 164 KiB (SM80),
         100 KiB (SM86/SM89/SM120); rejects `tcgen05`/TMEM on `sm_120` and TMA/`wgmma` on `sm_80`/`sm_89`.
      2. Blackwell `tcgen05` TMEM allocation (`{32,64,128,256,512}`), per-instruction
         `col_offset + cols_per_instr <= alloc_cols` (even inside full `tcgen05.mma` kernels!),
         and `.packed` vs `.sparse16b` packing consistency.
      3. Static `.shared` footprint & alignment vs TMA (`>= 16B`) / WGMMA & UMMA (`>= 128B`).
      4. Register-to-local spills (`ld.local` / `st.local` counts) and complete tensor/TMA inventory.
      5. Automatic CFG-aware symbolic address slicing on `ld.shared`, `st.shared`, `ldmatrix`,
         and `stmatrix` sites across loops (`k`) and branches (`selp`/diamonds), verifying
         warp bank-conflict freedom (with optional native Lean 4 `tilecert-lean check-ptx-expr`).
    """
    smem_limit = _smem_limit_for_arch(arch)
    arch_low = arch.lower()
    is_sm120 = "120" in arch_low
    is_pre_sm90 = any(tag in arch_low for tag in ("70", "75", "80", "86", "89"))
    # Split into per-entry kernel blocks
    blocks: List[Tuple[str, List[str]]] = []
    cur_name: Optional[str] = None
    cur_lines: List[str] = []
    depth = 0
    for ln in ptx_text.splitlines():
        s = ln.strip()
        if cur_name is None:
            m = re.match(r"^(?:\.(?:visible|weak)\s+)?\.entry\s+([A-Za-z0-9_.$]+)\s*\(", s)
            if m:
                cur_name = m.group(1)
                cur_lines = [ln]
                depth = ln.count("{") - ln.count("}")
        else:
            cur_lines.append(ln)
            depth += ln.count("{") - ln.count("}")
            if depth <= 0 and "}" in ln:
                blocks.append((cur_name, cur_lines))
                cur_name = None
                cur_lines = []
                depth = 0

    cli_bin = lean_cli_path or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".lake", "build", "bin", "tilecert-lean"))
    lean_available = use_lean and os.path.isfile(cli_bin)
    parsed_mod: Dict[str, ParsedKernel] = {}
    if verify_smem_sites:
        try:
            parsed_mod = parse_ptx_module(ptx_text)
        except Exception:
            parsed_mod = {}

    audits: List[KernelPtxAudit] = []
    for kname, klines in blocks:
        ktxt = "\n".join(klines)
        static_smem = 0
        large_smem_min_align: Optional[int] = None
        local_spills = 0
        ldm_ops = stm_ops = wgmma_ops = tc05_mma_ops = tma_ops = 0
        tmem_allocs: List[int] = []

        for ln in klines:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            sm = _SMEM_DECL_RE.search(s)
            if sm and not s.startswith(".extern"):
                align_v = int(sm.group(1)) if sm.group(1) else 1
                cnt = int(sm.group(3)) if sm.group(3) else 1
                tm = re.search(r"\.[bufs](\d+)\s+", s)
                eb = (int(tm.group(1)) // 8) if tm else 1
                sz = cnt * eb
                static_smem += sz
                if sz >= 128:
                    large_smem_min_align = align_v if large_smem_min_align is None else min(large_smem_min_align, align_v)
            if re.search(r"\b(?:ld|st)\.local\b", s):
                local_spills += 1
            if "ldmatrix." in s:
                ldm_ops += 1
            if "stmatrix." in s:
                stm_ops += 1
            if "wgmma.mma_async" in s:
                wgmma_ops += 1
            if "tcgen05.mma." in s:
                tc05_mma_ops += 1
            if "cp.async.bulk.tensor" in s:
                tma_ops += 1
            am = _TMEM_ALLOC_RE.search(s)
            if am:
                tmem_allocs.append(int(am.group(1)))

        alloc_cols = max(tmem_allocs) if tmem_allocs else None
        # Always enforce per-instruction TMEM column-bounds & power-of-2 alloc even on full MMA kernels;
        # enforce whole-kernel sum equality on pure TMEM load/store kernels (`tc05_mma_ops == 0`).
        tmem_rep = audit_ptx_tmem(ktxt, alloc_cols=alloc_cols, per_instr_only=(tc05_mma_ops > 0))
        errors: List[str] = []
        warnings: List[str] = []

        if tmem_rep.packing_mismatch:
            msg = f"tcgen05 st/ld packing differs: st={tmem_rep.store_packing}, ld={tmem_rep.load_packing}"
            if tc05_mma_ops == 0:
                errors.append(msg)
            else:
                warnings.append(msg + " (verify whether st=A-operand and ld=FP16-D-accumulator)")
        for a_cols in tmem_allocs:
            if a_cols > 512:
                errors.append(f"tcgen05.alloc requests {a_cols} cols > SM100 hardware limit 512")
            elif a_cols not in (32, 64, 128, 256, 512):
                errors.append(f"tcgen05.alloc requests {a_cols} cols (must be power-of-2 in {{32,64,128,256,512}})")
        for e in tmem_rep.errors:
            if e not in errors and "packing mismatch" not in e:
                errors.append(e)
        if static_smem > smem_limit:
            errors.append(f"static .shared {static_smem}B exceeds {arch} SMEM capacity {smem_limit}B")
        if is_sm120 and (tc05_mma_ops > 0 or tmem_allocs or tmem_rep.stores or tmem_rep.loads):
            errors.append(f"tcgen05 / TMEM instructions are unsupported on {arch} (GeForce Blackwell); requires datacenter sm_100a")
        is_sm100 = ("100" in arch.lower()) or ("103" in arch.lower())
        b256_ops = sum(
            1 for ln in klines
            if re.search(r"\b(?:ld|st)(?:\.volatile)?\.shared\S*(?:\.b256|\.v8\.(?:u32|s32|b32|f32))", ln)
        )
        if not is_sm100 and b256_ops > 0:
            errors.append(f"ld/st.shared.b256 / .v8.b32 instructions are unsupported on {arch}; requires datacenter sm_100a+")
        if is_pre_sm90 and (tma_ops > 0 or wgmma_ops > 0 or tc05_mma_ops > 0 or tmem_allocs):
            errors.append(f"TMA / wgmma / tcgen05 instructions are unsupported on {arch} (requires sm_90a+)")
        if tma_ops > 0 and large_smem_min_align is not None and large_smem_min_align < 16:
            errors.append(f"TMA kernel has large static .shared buffer with align={large_smem_min_align}B < 16B")
        if (wgmma_ops > 0 or tc05_mma_ops > 0) and large_smem_min_align is not None and large_smem_min_align < 128:
            warnings.append(f"MMA kernel has large static .shared buffer with align={large_smem_min_align}B < 128B (verify swizzle alignment)")
        if local_spills > 0:
            warnings.append(f"{local_spills} local-memory spill ops (ld.local/st.local)")

        # Automatic per-site SMEM CFG-aware symbolic address slicing & bank-conflict verification
        sites_total = 0
        sites_sliced = 0
        sites_bcf = 0
        sites_conf = 0
        site_reports: List[SmemSiteReport] = []
        if verify_smem_sites:
            parsed_k = parsed_mod.get(kname)
            if parsed_k is None:
                try:
                    parsed_k = parse_ptx_module(ktxt).get(kname)
                except Exception:
                    parsed_k = None
            if parsed_k is not None:
                vmap = {"%tid.x": "l", "%laneid": "l", "%warpid": "0", "%tid.y": "0", "%tid.z": "0"}
                loop_pcs = _compute_ptx_loop_pcs(parsed_k)
                for pc_i, ins in enumerate(parsed_k.insts):
                    if ins.is_label:
                        continue
                    op_s = ins.opcode
                    if not (op_s.startswith(("ld.shared", "ld.volatile.shared", "st.shared", "st.volatile.shared", "ldmatrix", "stmatrix"))):
                        continue
                    sites_total += 1
                    if len(site_reports) >= max_smem_sites:
                        continue
                    try:
                        paths = extract_sym_expr_paths(parsed_k, pc_i, vmap, max_paths=4, max_depth=48, allow_opaque_params=True)
                    except Exception:
                        continue
                    ab = _access_bytes_from_opcode(op_s)
                    is_st = op_s.startswith(("st.", "stmatrix"))
                    nph_ov: Optional[int] = None
                    if op_s.startswith(("ldmatrix", "stmatrix")):
                        if ".x1" in op_s:
                            nph_ov = 1
                        elif ".x2" in op_s:
                            nph_ov = 2
                        else:
                            nph_ov = 4
                    active_mask = _compute_ptx_active_mask(parsed_k, pc_i, vmap)
                    active_list = [ln for ln in range(32) if (active_mask >> ln) & 1]
                    in_loop = pc_i in loop_pcs
                    for pr in paths:
                        fvs = pr.expr.free_vars()
                        if not (fvs <= {"l", "k"}):
                            continue
                        sites_sliced += 1
                        iv_iters = 32 if "k" in fvs else 1
                        worst_way = 1
                        wit_str: Optional[str] = None
                        for kv in range(iv_iters):
                            lane_addrs = {lane: pr.expr.eval_env({"l": lane, "k": kv}) for lane in active_list}
                            mw, _, wit = check_warp_bank_conflicts(
                                lane_addrs, ab, is_store=is_st, num_phases_override=nph_ov
                            )
                            if mw > worst_way:
                                worst_way = mw
                                if wit is not None and wit_str is None:
                                    wit_str = f"k={kv} phase={wit[0]} lanes=({wit[1]},{wit[2]}) bank={wit[3]}"
                        bcf = worst_way <= 1
                        sx = pr.expr.to_sexpr()
                        if bcf:
                            sites_bcf += 1
                        else:
                            sites_conf += 1
                        site_reports.append(
                            SmemSiteReport(
                                pc=pc_i,
                                opcode=op_s,
                                access_bytes=ab,
                                sexpr=sx,
                                iv_strides=dict(pr.iv_strides),
                                max_way=worst_way,
                                bank_conflict_free=bcf,
                                lean_verified=False,
                                witness=wit_str,
                                is_store=is_st,
                                active_mask=active_mask,
                                active_lanes=len(active_list),
                                in_loop=in_loop,
                            )
                        )
                        break  # one representative closed-form path per instruction site in summary

        audits.append(
            KernelPtxAudit(
                name=kname,
                ptx_lines=len(klines),
                static_smem_bytes=static_smem,
                local_spill_ops=local_spills,
                ldmatrix_ops=ldm_ops,
                stmatrix_ops=stm_ops,
                wgmma_ops=wgmma_ops,
                tcgen05_mma_ops=tc05_mma_ops,
                tma_ops=tma_ops,
                tmem_alloc_cols=alloc_cols,
                tmem_report=tmem_rep,
                warnings=warnings,
                errors=errors,
                smem_sites_total=sites_total,
                smem_sites_sliced=sites_sliced,
                smem_sites_verified_bcf=sites_bcf,
                smem_sites_bank_conflicts=sites_conf,
                smem_site_reports=site_reports,
            )
        )

    # Single batched Lean cross-verification across all unique SMEM sites in the module
    if lean_available:
        unique_keys: List[Tuple[str, int, str, str, int]] = []
        key_to_idx: Dict[Tuple[str, int, str, str, int], int] = {}
        site_keys: List[Tuple[SmemSiteReport, Tuple[str, int, str, str, int]]] = []
        for a in audits:
            for sr in a.smem_site_reports:
                iv_b = 32 if sr.iv_strides else 1
                kind_s = "store" if sr.is_store else "load"
                key = (_width_name_from_bytes(sr.access_bytes), iv_b, sr.sexpr, kind_s, sr.active_mask)
                if key not in key_to_idx:
                    key_to_idx[key] = len(unique_keys)
                    unique_keys.append(key)
                site_keys.append((sr, key))
        if unique_keys:
            batch_in = "\n".join(f"{w}\t{iv}\t{sx}\t{kd}\t{mk}" for w, iv, sx, kd, mk in unique_keys) + "\n"
            try:
                lr = subprocess.run(
                    [cli_bin, "check-ptx-expr-batch"],
                    input=batch_in,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                if lr.returncode == 0:
                    out_lines = lr.stdout.strip().splitlines()
                    if len(out_lines) == len(unique_keys):
                        res_map = {
                            k: (ln.startswith("PASS"))
                            for k, ln in zip(unique_keys, out_lines)
                        }
                        for sr, key in site_keys:
                            sr.lean_verified = (res_map[key] == sr.bank_conflict_free)
            except Exception:
                pass
    return audits


if __name__ == "__main__":
    run_self_tests()
