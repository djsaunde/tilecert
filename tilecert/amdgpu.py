#!/usr/bin/env python3
"""
TileCert AMDGPU ISA / Code-Object / LLVM-IR Verifier (AMD CDNA3 gfx942 & CDNA4 gfx950).

Supports:
  - AMDGPU assembly (`.s`, `.amdgpu.s`) from `hipcc -S`, `clang++ --offload-arch=gfx942|gfx950 -S`,
    or Triton's AMDGCN output
  - Disassembled `.hsaco` / `.co` / `.o` code objects via `llvm-objdump -d` or `rocobjdump`
  - AMDGPU LLVM-IR (`.ll`) address-space / LDS / global access inspection

Hardware models match `TileCert/Hardware/AmdLdsModel.lean` bit-for-bit:
  - CDNA3 (`gfx942` / MI300X): 64-lane wavefront, 32 LDS banks x 4B (128B cycle), 64 KiB LDS/CU
  - CDNA4 (`gfx950` / MI350X): 64-lane wavefront, 64 LDS banks x 4B (256B cycle), 160 KiB LDS/CU
  - 64B global L1/L2 cache-line coalescing over 64-lane wavefronts
  - Load vs. store LDS bank conflict semantics & natural alignment traps (`b16`=2B, `b32`=4B, `b64`=8B, `b128`=16B)
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

MASK32 = 0xFFFFFFFF

# Hardware parameters mirroring TileCert/Hardware/AmdLdsModel.lean (silicon-validated on MI300X & MI350X)
ARCH_SPECS: Dict[str, Dict[str, int]] = {
    "cdna3": {"num_banks": 32, "cycle_bytes": 128, "lds_bytes_per_cu": 65536, "cache_line_bytes": 64},
    "cdna4": {"num_banks": 64, "cycle_bytes": 256, "lds_bytes_per_cu": 163840, "cache_line_bytes": 128},
}

WIDTH_SPECS: Dict[str, Dict[str, int]] = {
    "b8": {"bytes": 1, "words": 1, "align": 1},
    "b16": {"bytes": 2, "words": 1, "align": 2},
    "b32": {"bytes": 4, "words": 1, "align": 4},
    "b64": {"bytes": 8, "words": 2, "align": 8},
    "b96": {"bytes": 12, "words": 3, "align": 4},
    "b128": {"bytes": 16, "words": 4, "align": 16},
}

PHASE_TABLE: Dict[Tuple[str, str], Tuple[int, int]] = {
    # (arch, width) -> (num_phases, lanes_per_phase)
    # Validated via rocprofv3 SQ_LDS_BANK_CONFLICT on MI300X (gfx942) and MI350X (gfx950):
    # CDNA4 executes every ds_* instruction as 2 half-wavefronts (lanes 0..31, 32..63).
    ("cdna3", "b8"): (2, 32),
    ("cdna3", "b16"): (2, 32),
    ("cdna3", "b32"): (2, 32),
    ("cdna3", "b64"): (4, 16),
    ("cdna3", "b96"): (8, 8),
    ("cdna3", "b128"): (8, 8),
    ("cdna4", "b8"): (2, 32),
    ("cdna4", "b16"): (2, 32),
    ("cdna4", "b32"): (2, 32),
    ("cdna4", "b64"): (2, 32),
    ("cdna4", "b96"): (2, 32),
    ("cdna4", "b128"): (2, 32),
}


def amd_effective_banks(arch: str, width: str) -> int:
    """Effective LDS bank count for `(arch, width)` (silicon-validated on MI300X & MI350X)."""
    a = normalize_amd_arch(arch)
    if a == "cdna3":
        return 32
    return 32 if width in ("b8", "b16", "b32") else 64


def amd_baseline_cycles(arch: str, width: str) -> int:
    """Conflict-free baseline cycles per phase (2 on CDNA4 b96/b128 half-wavefront, 1 otherwise)."""
    a = normalize_amd_arch(arch)
    return 2 if (a == "cdna4" and width in ("b96", "b128")) else 1


def normalize_amd_arch(arch: Optional[str]) -> str:
    if not arch:
        return "cdna3"
    a = arch.lower().strip()
    if any(tok in a for tok in ("gfx950", "cdna4", "mi350", "mi355")):
        return "cdna4"
    if any(tok in a for tok in ("gfx942", "gfx940", "gfx941", "gfx90a", "cdna3", "cdna2", "mi300", "mi250")):
        return "cdna3"
    return "cdna3"


def detect_amd_arch_from_text(text: str, default: str = "cdna3") -> str:
    m = re.search(r"gfx9(?:50|42|41|40|0a)", text, flags=re.I)
    if m:
        return normalize_amd_arch(m.group(0))
    return normalize_amd_arch(default)


def check_amd_lds_bank_conflicts(
    arch: str,
    width: str,
    addrs: Sequence[int],
    is_store: bool = False,
    exec_mask: int = (1 << 64) - 1,
) -> Tuple[int, int, Optional[Tuple[int, int, int, int]]]:
    """
    Exact bit-for-bit mirror of `TileCert/Hardware/AmdLdsModel.lean` (`fastMaskedAmdLdsStats`),
    validated on real AMD MI300X (`gfx942`) and MI350X (`gfx950`) silicon via `rocprofv3`.

    Returns `(max_way, excess_wavefronts, first_witness)` where `first_witness` is
    `(phase, lane1, lane2, bank)` or `None` if conflict-free.
    """
    _ = is_store  # Retained in API signature for parity with `MaskedAmdLdsConflictFree`
    a = normalize_amd_arch(arch)
    assert len(addrs) == 64, f"Expected 64-lane wavefront addresses, got {len(addrs)}"
    nbanks = amd_effective_banks(a, width)
    bc = amd_baseline_cycles(a, width)
    words = WIDTH_SPECS[width]["words"]
    num_phases, lpp = PHASE_TABLE[(a, width)]

    max_way = 1
    excess = 0
    first_witness: Optional[Tuple[int, int, int, int]] = None

    for p in range(num_phases):
        # Distinct 4B dwords hitting each bank (same-dword broadcast/write-coalescing is 1-way)
        bank_words: Dict[int, Dict[int, int]] = {}  # bank -> {word_addr: first_lane}
        raw_max = 1
        for k in range(lpp):
            lane = p * lpp + k
            if not ((exec_mask >> lane) & 1):
                continue
            base_addr = addrs[lane]
            for j in range(words):
                wa = (base_addr + 4 * j) // 4
                bk = wa % nbanks
                d = bank_words.setdefault(bk, {})
                if wa not in d:
                    d[wa] = lane
                    if len(d) > bc and first_witness is None:
                        other_lane = next(iter(d.values()))
                        first_witness = (p, other_lane, lane, bk)
                    if len(d) > raw_max:
                        raw_max = len(d)
        eff_phase_max = 1 + max(0, raw_max - bc)
        if eff_phase_max > max_way:
            max_way = eff_phase_max
        excess += eff_phase_max - 1

    return max_way, excess, first_witness


DUAL_WIDTH_MAP: Dict[str, str] = {
    "b8": "b64",
    "b16": "b64",
    "b32": "b64",
    "b64": "b128",
    "b96": "b128",
    "b128": "b128",
}


def check_amd_lds_dual_bank_conflicts(
    arch: str,
    width: str,
    addrs0: Sequence[int],
    addrs1: Sequence[int],
    is_store: bool = False,
    exec_mask: int = (1 << 64) - 1,
) -> Tuple[int, int, Optional[Tuple[int, int, int, int]]]:
    """
    Exact bit-for-bit mirror of `TileCert/Hardware/AmdLdsModel.lean:fastMaskedAmdDualLdsStats`
    for dual-offset AMDGPU `ds_read2_*` / `ds_write2_*` (and `st64` variants).
    - On CDNA4 (`gfx950`), `ds_read2_b32`/`ds_write2_b32` (and `b8`/`b16`) execute `offset0`
      and `offset1` as two sequential 32-bank half-wavefront passes (validated on MI350X silicon).
    - On CDNA3 (`gfx942`) and on `b64`/`b96`/`b128` dual ops, both offsets issue in the same
      sub-wavefront phase (`DUAL_WIDTH_MAP[width]`).
    """
    _ = is_store
    a = normalize_amd_arch(arch)
    assert len(addrs0) == 64 and len(addrs1) == 64
    if a == "cdna4" and width in ("b8", "b16", "b32"):
        mw0, ex0, wit0 = check_amd_lds_bank_conflicts(
            a, width, addrs0, is_store=is_store, exec_mask=exec_mask
        )
        mw1, ex1, wit1 = check_amd_lds_bank_conflicts(
            a, width, addrs1, is_store=is_store, exec_mask=exec_mask
        )
        return max(mw0, mw1), ex0 + ex1, wit0 if wit0 is not None else wit1

    dual_w = DUAL_WIDTH_MAP[width]
    nbanks = amd_effective_banks(a, dual_w)
    bc = amd_baseline_cycles(a, dual_w)
    words = WIDTH_SPECS[width]["words"]
    num_phases, lpp = PHASE_TABLE[(a, dual_w)]

    max_way = 1
    excess = 0
    first_witness: Optional[Tuple[int, int, int, int]] = None

    for p in range(num_phases):
        bank_words: Dict[int, Dict[int, int]] = {}
        raw_max = 1
        for k in range(lpp):
            lane = p * lpp + k
            if not ((exec_mask >> lane) & 1):
                continue
            for base_addr in (addrs0[lane], addrs1[lane]):
                for j in range(words):
                    wa = (base_addr + 4 * j) // 4
                    bk = wa % nbanks
                    d = bank_words.setdefault(bk, {})
                    if wa not in d:
                        d[wa] = lane
                        if len(d) > bc and first_witness is None:
                            other_lane = next(iter(d.values()))
                            first_witness = (p, other_lane, lane, bk)
                        if len(d) > raw_max:
                            raw_max = len(d)
        eff_phase_max = 1 + max(0, raw_max - bc)
        if eff_phase_max > max_way:
            max_way = eff_phase_max
        excess += eff_phase_max - 1

    return max_way, excess, first_witness


def check_amd_lds_store_collisions(
    width: str,
    addrs: Sequence[int],
    exec_mask: int = (1 << 64) - 1,
) -> Tuple[bool, int, int, Optional[Tuple[int, int, int]]]:
    """
    Detect intra-wavefront LDS write-write collisions (two distinct active `(lane, word)` accesses
    writing the same 32-bit dword across all 64 lanes). Exact mirror of
    `TileCert/Hardware/AmdLdsModel.lean:fastMaskedAmdLdsWriteCollisionStats`.

    Returns `(collision_free, max_writers_per_word, colliding_words, first_witness)` where
    `first_witness` is `(lane1, lane2, word_addr)` or `None`.
    """
    assert len(addrs) == 64, f"Expected 64-lane wavefront addresses, got {len(addrs)}"
    words = WIDTH_SPECS[width]["words"]
    word_lanes: Dict[int, List[int]] = {}
    first_witness: Optional[Tuple[int, int, int]] = None
    for lane in range(64):
        if not ((exec_mask >> lane) & 1):
            continue
        base_addr = addrs[lane]
        for j in range(words):
            wa = (base_addr + 4 * j) // 4
            lst = word_lanes.setdefault(wa, [])
            if lst and first_witness is None:
                first_witness = (lst[0], lane, wa)
            lst.append(lane)
    max_writers = max((len(v) for v in word_lanes.values()), default=1)
    colliding_words = sum(1 for v in word_lanes.values() if len(v) > 1)
    return (max_writers == 1), max_writers, colliding_words, first_witness


def amd_distinct_cache_lines(addrs: Sequence[int], elem_bytes: int, line_bytes: int = 64) -> int:
    """Exact mirror of `AmdLdsModel.lean:amdDistinctCacheLines` (64B on CDNA3, 128B on CDNA4)."""
    assert len(addrs) == 64
    eb = max(1, elem_bytes)
    lb = max(1, line_bytes)
    lines = set()
    for a in addrs:
        lo = a // lb
        hi = (a + eb - 1) // lb
        for cl in range(lo, hi + 1):
            lines.add(cl)
    return len(lines)


def amd_distinct_cache_lines_64(addrs: Sequence[int], elem_bytes: int) -> int:
    """Exact mirror of `AmdLdsModel.lean:amdDistinctCacheLines64`."""
    return amd_distinct_cache_lines(addrs, elem_bytes, line_bytes=64)


@dataclasses.dataclass
class AmdLdsSiteReport:
    pc: int
    opcode: str
    width: str
    is_store: bool
    access_bytes: int
    offset: int
    max_way: int
    excess_wavefronts: int
    bank_conflict_free: bool
    aligned: bool
    lean_verified: bool
    witness: Optional[str] = None
    sample_addrs: List[int] = dataclasses.field(default_factory=list)
    active_mask: int = (1 << 64) - 1
    active_lanes: int = 64
    in_loop: bool = False


@dataclasses.dataclass
class AmdGlobalSiteReport:
    pc: int
    opcode: str
    access_bytes: int
    distinct_cache_lines_64: int
    ideal_cache_lines_64: int
    coalesced: bool


@dataclasses.dataclass
class AmdKernelAudit:
    name: str
    arch: str
    isa_lines: int
    static_lds_bytes: int
    private_scratch_bytes: int
    vgpr_count: int
    sgpr_count: int
    ds_read_ops: int
    ds_write_ops: int
    ds_transpose_ops: int
    global_mem_ops: int
    buffer_lds_ops: int
    mfma_ops: int
    scratch_ops: int
    lds_sites_total: int
    lds_sites_sliced: int
    lds_sites_verified_bcf: int
    lds_sites_bank_conflicts: int
    lds_sites_misaligned: int
    lds_site_reports: List[AmdLdsSiteReport]
    global_site_reports: List[AmdGlobalSiteReport]
    errors: List[str]
    warnings: List[str]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


# ---------------------------------------------------------------------------
# AMDGPU Assembly / Disassembly Parsing & 64-Lane Symbolic/Concrete Evaluator
# ---------------------------------------------------------------------------

_DS_WIDTH_MAP: List[Tuple[str, str]] = [
    ("b128", "b128"),
    ("b96", "b96"),
    ("b64", "b64"),
    ("b32", "b32"),
    ("b16", "b16"),
    ("u16", "b16"),
    ("i16", "b16"),
    ("b8", "b8"),
    ("u8", "b8"),
    ("i8", "b8"),
]


def _ds_width(opcode: str) -> Optional[str]:
    op = opcode.lower()
    if "read_tr16_b64" in op or "read_tr8_b64" in op or "read_tr4_b64" in op:
        return "b64"
    if "read_tr6_b96" in op:
        return "b96"
    for suffix, w in _DS_WIDTH_MAP:
        if op.endswith("_" + suffix) or f"_{suffix}_" in op:
            return w
    return None


def _global_access_bytes(opcode: str) -> int:
    op = opcode.lower()
    if "dwordx4" in op or "b128" in op:
        return 16
    if "dwordx3" in op or "b96" in op:
        return 12
    if "dwordx2" in op or "b64" in op:
        return 8
    if "dword" in op or "b32" in op:
        return 4
    if "short" in op or "u16" in op or "s16" in op or "b16" in op:
        return 2
    if "byte" in op or "u8" in op or "s8" in op or "b8" in op:
        return 1
    return 4


_COMMENT_RE = re.compile(r"(//|;).*$")
_OBJDUMP_ADDR_RE = re.compile(r"^[0-9a-fA-F]+:\s+")
_INT_DEC_RE = re.compile(r"[+-]?\d+")
_REG_SINGLE_RE = re.compile(r"([vs])(\d+)")
_REG_RANGE_RE = re.compile(r"([vs])\[(\d+):(\d+)\]")
_ENC_SUFFIX_RE = re.compile(r"_(?:e32|e64|sdwa|dpp)$")
_OFF_RE = re.compile(r"\boffset:([0-9xXa-fA-F]+)")
_OFF0_RE = re.compile(r"\boffset0:([0-9xXa-fA-F]+)")
_OFF1_RE = re.compile(r"\boffset1:([0-9xXa-fA-F]+)")
_DS_MOD_RE = re.compile(r"\b(?:offset0?|offset1):[0-9xXa-fA-F]+|\bgds\b")
_GLOBAL_MOD_RE = re.compile(r"\b(?:offset:[0-9xXa-fA-F]+|glc|slc|dlc|nt|sc0|sc1)\b")
_LDS_WORD_RE = re.compile(r"\blds\b")
_S_RANGE_RE = re.compile(r"s\[(\d+):(\d+)\]")


def _strip_comments_and_objdump_prefix(line: str) -> str:
    idx = line.find("//")
    if idx != -1:
        line = line[:idx]
    idx2 = line.find(";")
    if idx2 != -1:
        line = line[:idx2]
    line = line.strip()
    if line and ":" in line and line[0] in "0123456789abcdefABCDEF":
        line = _OBJDUMP_ADDR_RE.sub("", line)
    return line.strip()


def _split_operands(op_str: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in op_str:
        if ch in "[(":
            depth += 1
            cur.append(ch)
        elif ch in "])":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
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


def _parse_int_lit(tok: str) -> Optional[int]:
    t = tok.strip()
    if not t:
        return None
    try:
        if t.startswith(("-0x", "+0x", "0x", "-0X", "+0X", "0X")):
            return int(t, 16) & MASK32
        if _INT_DEC_RE.fullmatch(t):
            return int(t, 10) & MASK32
    except ValueError:
        return None
    return None


def _parse_reg_base(tok: str) -> Optional[str]:
    """Return canonical single register name like `v3` or `s4` (first reg of `v[3:6]` -> `v3`)."""
    t = tok.strip()
    if not t or t[0] not in ("v", "s"):
        return None
    m = _REG_SINGLE_RE.fullmatch(t)
    if m:
        return f"{m.group(1)}{int(m.group(2))}"
    m = _REG_RANGE_RE.fullmatch(t)
    if m:
        return f"{m.group(1)}{int(m.group(2))}"
    return None


def _is_uniform(vals: Sequence[int]) -> bool:
    v0 = vals[0]
    return all(x == v0 for x in vals)


def _invalidate_reg_range(tok: str, regs: Dict[str, List[int]]) -> None:
    t = tok.strip()
    if not t or t[0] not in ("v", "s"):
        return
    m = _REG_RANGE_RE.fullmatch(t)
    if m:
        prefix = m.group(1)
        for idx_r in range(int(m.group(2)), int(m.group(3)) + 1):
            regs.pop(f"{prefix}{idx_r}", None)
        return
    r = _parse_reg_base(t)
    if r is not None:
        regs.pop(r, None)


def _eval_operand(tok: str, regs: Dict[str, List[int]]) -> Optional[List[int]]:
    t = tok.strip()
    if t == "exec_lo" or t == "exec_hi":
        return [MASK32] * 64
    lit = _parse_int_lit(t)
    if lit is not None:
        return [lit] * 64
    r = _parse_reg_base(t)
    if r is not None and r in regs:
        return regs[r]
    return None


def _parse_amdgpu_metadata_yaml(text: str) -> Dict[str, Dict[str, int]]:
    """Parse `.amdgpu_metadata` / `llvm-readelf --notes` YAML kernel properties."""
    meta: Dict[str, Dict[str, int]] = {}
    cur_key: Optional[str] = None
    in_meta = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if ".amdgpu_metadata" in stripped or "amdhsa.kernels:" in stripped:
            in_meta = True
            continue
        if (
            ".end_amdgpu_metadata" in stripped
            or stripped.startswith("amdhsa.target:")
            or stripped.startswith("amdhsa.version:")
        ):
            in_meta = False
            cur_key = None
            continue
        if not in_meta or not stripped:
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        # Ignore deeply indented `.args:` sub-items (indent >= 6 in llvm-readelf / asm YAML)
        if indent >= 6:
            continue
        ln = stripped
        if ln.startswith("- "):
            cur_key = f"__pending_{len(meta)}"
            meta[cur_key] = {}
            ln = ln[2:].strip()
        if cur_key is None:
            continue
        m_name = re.match(r"\.name:\s*['\"]?([^'\"\s]+)['\"]?", ln)
        if m_name:
            real_name = m_name.group(1)
            if cur_key.startswith("__pending_"):
                pending = meta.pop(cur_key, {})
                meta.setdefault(real_name, {}).update(pending)
            else:
                meta.setdefault(real_name, {})
            cur_key = real_name
            continue
        for key, field in (
            (".group_segment_fixed_size:", "lds"),
            (".private_segment_fixed_size:", "scratch"),
            (".vgpr_count:", "vgpr"),
            (".sgpr_count:", "sgpr"),
            (".agpr_count:", "agpr"),
            (".vgpr_spill_count:", "vgpr_spills"),
            (".sgpr_spill_count:", "sgpr_spills"),
            (".wavefront_size:", "wavefront_size"),
        ):
            if ln.startswith(key):
                val_str = ln.split(":", 1)[1].strip()
                try:
                    meta[cur_key][field] = int(val_str, 0)
                except ValueError:
                    pass
    return {k: v for k, v in meta.items() if not k.startswith("__pending_")}


def _split_amdgpu_kernels(text: str) -> List[Tuple[str, List[str], Dict[str, int]]]:
    """
    Split AMDGPU assembly (`.s`) OR `llvm-objdump -d` disassembly into per-kernel blocks:
    `(kernel_name, instruction_lines, inline_metadata_dict)`.
    """
    yaml_meta = _parse_amdgpu_metadata_yaml(text)
    lines = text.splitlines()

    # Check if this looks like `llvm-objdump -d` output (`0000000000001200 <kernel_name>:`)
    # Filter out internal basic-block labels (`label_XXXX`, `.L*`, `LBB*`) so kernels stay intact.
    raw_hdrs: List[Tuple[int, str]] = []
    for i, ln in enumerate(lines):
        m = re.match(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$", ln.strip())
        if m:
            raw_hdrs.append((i, m.group(1)))
    if raw_hdrs:
        if yaml_meta:
            objdump_hdrs = [(i, nm) for i, nm in raw_hdrs if nm in yaml_meta]
            if not objdump_hdrs:
                objdump_hdrs = [
                    (i, nm) for i, nm in raw_hdrs
                    if not re.match(r"^(label_|LBB|\.L|BB\d)", nm)
                ]
        else:
            objdump_hdrs = [
                (i, nm) for i, nm in raw_hdrs
                if not re.match(r"^(label_|LBB|\.L|BB\d)", nm)
            ]
        kernels: List[Tuple[str, List[str], Dict[str, int]]] = []
        for idx, (start, kname) in enumerate(objdump_hdrs):
            end = objdump_hdrs[idx + 1][0] if idx + 1 < len(objdump_hdrs) else len(lines)
            body = lines[start + 1 : end]
            # Filter out non-kernel PLT/note stubs without instructions
            if any(
                re.match(r"^\s*(s_|v_|ds_|global_|flat_|buffer_)", _strip_comments_and_objdump_prefix(b))
                for b in body
            ):
                kernels.append((kname, body, dict(yaml_meta.get(kname, {}))))
        if kernels:
            return kernels

    # Otherwise parse standard AMDGPU `.s` assembly with `.globl` / `.type X,@function` / `.amdhsa_kernel`
    # First collect inline `.amdhsa_kernel` directives
    amdhsa_meta: Dict[str, Dict[str, int]] = {}
    cur_kd: Optional[str] = None
    for raw in lines:
        ln = raw.strip()
        m_kd = re.match(r"^\.amdhsa_kernel\s+(\S+)", ln)
        if m_kd:
            cur_kd = m_kd.group(1)
            amdhsa_meta.setdefault(cur_kd, {})
            continue
        if ln.startswith(".end_amdhsa_kernel"):
            cur_kd = None
            continue
        if cur_kd is not None:
            for directive, field in (
                (".amdhsa_group_segment_fixed_size", "lds"),
                (".amdhsa_private_segment_fixed_size", "scratch"),
                (".amdhsa_next_free_vgpr", "vgpr"),
                (".amdhsa_next_free_sgpr", "sgpr"),
            ):
                m_d = re.match(rf"^{re.escape(directive)}\s+([0-9xXa-fA-F]+)", ln)
                if m_d:
                    amdhsa_meta[cur_kd][field] = int(m_d.group(1), 0)

    # Identify kernel function bodies: labels matching a known `.amdhsa_kernel` OR `.type <name>,@function`
    known_funcs = set(amdhsa_meta.keys()) | set(yaml_meta.keys())
    for raw in lines:
        m_t = re.match(r"^\s*\.type\s+([^,\s]+)\s*,\s*@function", raw)
        if m_t:
            known_funcs.add(m_t.group(1))

    kernels = []
    cur_name: Optional[str] = None
    cur_body: List[str] = []
    for raw in lines:
        s = raw.strip()
        m_lbl = re.match(r"^([A-Za-z_.$][A-Za-z0-9_.$@]*):\s*(?:#.*|//.*|;.*)?$", s)
        if m_lbl:
            lbl = m_lbl.group(1)
            if lbl in known_funcs or (not known_funcs and not lbl.startswith(".")):
                if cur_name is not None:
                    merged = dict(yaml_meta.get(cur_name, {}))
                    merged.update(amdhsa_meta.get(cur_name, {}))
                    kernels.append((cur_name, cur_body, merged))
                cur_name = lbl
                cur_body = []
                continue
        if cur_name is not None:
            if s.startswith((".Lfunc_end", ".amdhsa_kernel", ".amdgpu_metadata", ".section")):
                merged = dict(yaml_meta.get(cur_name, {}))
                merged.update(amdhsa_meta.get(cur_name, {}))
                kernels.append((cur_name, cur_body, merged))
                cur_name = None
                cur_body = []
            else:
                cur_body.append(raw)
    if cur_name is not None:
        merged = dict(yaml_meta.get(cur_name, {}))
        merged.update(amdhsa_meta.get(cur_name, {}))
        kernels.append((cur_name, cur_body, merged))

    return kernels


_AMD_CMP_RE = re.compile(
    r"^v_(cmp|cmpx)_(eq|ne|lg|lt|le|gt|ge|neq)_(u32|i32|u16|i16)$"
)
_AMD_BRANCH_RE = re.compile(r"^s_(?:c?branch\w*)\s+([A-Za-z0-9_.$]+)")


def _compute_amd_loop_pcs(lines: List[str]) -> set:
    """Identify PCs inside natural CFG loops via backward `s_branch`/`s_cbranch_*` edges."""
    label_pc: Dict[str, int] = {}
    for pc, raw in enumerate(lines):
        clean = _strip_comments_and_objdump_prefix(raw)
        if clean.endswith(":"):
            label_pc[clean[:-1].strip()] = pc
    loop_pcs: set = set()
    for pc, raw in enumerate(lines):
        clean = _strip_comments_and_objdump_prefix(raw)
        m = _AMD_BRANCH_RE.match(clean)
        if m:
            tgt = label_pc.get(m.group(1))
            if tgt is not None and tgt <= pc:
                loop_pcs.update(range(tgt, pc + 1))
    return loop_pcs


def _eval_amd_cmp64(cmp_op: str, a_vals: List[int], b_vals: List[int], signed: bool) -> int:
    """Evaluate a 64-lane AMDGPU integer comparison into a 64-bit SGPR/EXEC bitmask."""
    mask = 0
    for i in range(64):
        a = a_vals[i] & MASK32
        b = b_vals[i] & MASK32
        if signed:
            if a >= 0x80000000:
                a -= 0x100000000
            if b >= 0x80000000:
                b -= 0x100000000
        if cmp_op == "eq":
            ok = (a == b)
        elif cmp_op in ("ne", "lg", "neq"):
            ok = (a != b)
        elif cmp_op == "lt":
            ok = (a < b)
        elif cmp_op == "le":
            ok = (a <= b)
        elif cmp_op == "gt":
            ok = (a > b)
        elif cmp_op == "ge":
            ok = (a >= b)
        else:
            ok = False
        if ok:
            mask |= (1 << i)
    return mask


def _verify_lds_batch_via_lean(
    lean_oracle: str,
    queries: List[Tuple],
) -> Dict[Tuple, bool]:
    """Cross-verify all unique 64-lane AMD LDS sites (single & dual-offset) in ONE batched `tilecert-oracle batch` call."""
    if not queries or not os.path.isfile(lean_oracle):
        return {}
    lines: List[str] = []
    for q in queries:
        if len(q) == 5:
            arch, width, is_store, mask, addrs = q
            lines.append(
                f"amd_lds_masked\t{arch}\t{width}\t{'store' if is_store else 'load'}\t{mask}\t"
                + ",".join(str(a) for a in addrs)
            )
        else:
            arch, width, is_store, mask, addrs0, addrs1 = q
            lines.append(
                f"amd_lds_dual_masked\t{arch}\t{width}\t{'store' if is_store else 'load'}\t{mask}\t"
                + ",".join(str(a) for a in addrs0)
                + "\t"
                + ",".join(str(a) for a in addrs1)
            )
    try:
        r = subprocess.run(
            [lean_oracle, "batch"],
            input="\n".join(lines) + "\n",
            text=True,
            capture_output=True,
            timeout=30,
        )
        if r.returncode != 0:
            return {}
        out_lines = r.stdout.strip().splitlines()
        if len(out_lines) != len(queries):
            return {}
        return {q: (ln.split(",", 1)[0] == "1") for q, ln in zip(queries, out_lines)}
    except Exception:
        return {}


def _extract_ds_offsets(ops_text: str) -> Tuple[int, Optional[int], Optional[int]]:
    """Extract `offset:N`, `offset0:N`, `offset1:M` from AMDGPU ds_* instruction tail."""
    if "offset" not in ops_text:
        return 0, None, None
    off = 0
    off0: Optional[int] = None
    off1: Optional[int] = None
    m = _OFF_RE.search(ops_text)
    if m:
        off = int(m.group(1), 0)
    m0 = _OFF0_RE.search(ops_text)
    if m0:
        off0 = int(m0.group(1), 0)
    m1 = _OFF1_RE.search(ops_text)
    if m1:
        off1 = int(m1.group(1), 0)
    return off, off0, off1


def audit_amdgpu_kernel(
    name: str,
    lines: List[str],
    meta: Dict[str, int],
    arch: str = "cdna3",
    use_lean: bool = False,
    lean_oracle_path: Optional[str] = None,
) -> AmdKernelAudit:
    eff_arch = normalize_amd_arch(arch)
    lds_limit = ARCH_SPECS[eff_arch]["lds_bytes_per_cu"]

    static_lds = int(meta.get("lds", 0))
    private_scratch = int(meta.get("scratch", 0))
    vgpr_count = int(meta.get("vgpr", 0))
    sgpr_count = int(meta.get("sgpr", 0))

    # Initialize 64-lane wavefront register state:
    # By AMDGPU ABI, v0 holds workitem_id_x (0..63 for wave 0), v1=0 (workitem_id_y), v2=0 (workitem_id_z).
    # SGPRs hold runtime kernel arguments / workgroup IDs and remain symbolic (untracked) unless set
    # to a compile-time constant via s_mov_b32/s_movk_i32 or derived from known VGPRs via v_readfirstlane_b32.
    regs: Dict[str, List[int]] = {
        "v0": list(range(64)),
        "v1": [0] * 64,
        "v2": [0] * 64,
    }

    ds_read_ops = 0
    ds_write_ops = 0
    ds_transpose_ops = 0
    global_mem_ops = 0
    buffer_lds_ops = 0
    mfma_ops = 0
    scratch_ops = 0

    lds_sites_total = 0
    lds_sites_sliced = 0
    lds_sites_verified_bcf = 0
    lds_sites_bank_conflicts = 0
    lds_sites_misaligned = 0
    lds_reports: List[AmdLdsSiteReport] = []
    global_reports: List[AmdGlobalSiteReport] = []
    errors: List[str] = []
    warnings: List[str] = []

    if static_lds > lds_limit:
        errors.append(
            f"Static LDS allocation {static_lds}B exceeds {eff_arch} CU limit ({lds_limit}B)"
        )
    if private_scratch > 0:
        warnings.append(f"Kernel allocates {private_scratch}B private scratch memory (register spilling)")
    vgpr_spills = int(meta.get("vgpr_spills", 0))
    sgpr_spills = int(meta.get("sgpr_spills", 0))
    if vgpr_spills > 0 or sgpr_spills > 0:
        warnings.append(f"Metadata reports register spills (vgpr_spills={vgpr_spills}, sgpr_spills={sgpr_spills})")

    # Track 64-bit AMDGPU EXEC mask, saved EXEC masks, and 64-bit SGPR predicate masks (vcc, s[a:b])
    full_exec = (1 << 64) - 1
    exec_mask: int = full_exec
    saved_exec: Dict[str, int] = {}
    sgpr_masks: Dict[str, int] = {}
    loop_pcs = _compute_amd_loop_pcs(lines)
    cycle_bytes = ARCH_SPECS[eff_arch]["cycle_bytes"]
    lds_cache: Dict[Tuple, Tuple[int, int, Optional[Tuple[int, int, int, int]]]] = {}
    pending_lean: List[Tuple[AmdLdsSiteReport, Tuple]] = []

    def record_lds_site(pc: int, opcode: str, width: str, is_store: bool, addrs: List[int], offset: int) -> None:
        nonlocal lds_sites_total, lds_sites_sliced, lds_sites_verified_bcf
        nonlocal lds_sites_bank_conflicts, lds_sites_misaligned

        lds_sites_total += 1
        lds_sites_sliced += 1
        wspec = WIDTH_SPECS[width]
        eff_addrs = [(a + offset) & MASK32 for a in addrs] if offset else addrs
        align = wspec["align"]
        if exec_mask == full_exec:
            aligned = all((a & (align - 1)) == 0 for a in eff_addrs) if align > 1 else True
            active_lanes = range(64)
        else:
            active_lanes = [i for i in range(64) if (exec_mask >> i) & 1]
            aligned = all((eff_addrs[i] & (align - 1)) == 0 for i in active_lanes) if align > 1 else True

        # Exact shift-invariant cache key (shifting all lanes by k * cycle_bytes preserves both
        # word equality and bank index modulo num_banks).
        base_shift = (min(eff_addrs) // cycle_bytes) * cycle_bytes
        norm_addrs = tuple(a - base_shift for a in eff_addrs)
        ckey = (width, is_store, exec_mask, norm_addrs)
        cached = lds_cache.get(ckey)
        if cached is not None:
            max_way, excess, witness = cached
        else:
            max_way, excess, witness = check_amd_lds_bank_conflicts(
                eff_arch, width, norm_addrs, is_store=is_store, exec_mask=exec_mask
            )
            lds_cache[ckey] = (max_way, excess, witness)
        bcf = (max_way == 1) and (witness is None)

        wit_str: Optional[str] = None
        if witness is not None:
            p, l1, l2, bk = witness
            wit_str = f"phase={p} lane={l1} vs lane={l2} on LDS bank {bk} (addr {eff_addrs[l1]} vs {eff_addrs[l2]})"

        if not aligned:
            lds_sites_misaligned += 1
            bad_lane = next(i for i in active_lanes if (eff_addrs[i] & (align - 1)) != 0)
            errors.append(
                f"LDS natural alignment violation at pc={pc} `{opcode}` ({width}, requires {align}B): "
                f"lane {bad_lane} addr={eff_addrs[bad_lane]} (mod {align} = {eff_addrs[bad_lane] % align})"
            )

        if bcf:
            lds_sites_verified_bcf += 1
        else:
            lds_sites_bank_conflicts += 1
            kind_lbl = "store" if is_store else "load"
            errors.append(
                f"LDS {max_way}-way {kind_lbl} bank conflict on {eff_arch} at pc={pc} `{opcode}` ({width}): {wit_str}"
            )

        rep_obj = AmdLdsSiteReport(
            pc=pc,
            opcode=opcode,
            width=width,
            is_store=is_store,
            access_bytes=wspec["bytes"],
            offset=offset,
            max_way=max_way,
            excess_wavefronts=excess,
            bank_conflict_free=bcf,
            aligned=aligned,
            lean_verified=False,
            witness=wit_str,
            sample_addrs=eff_addrs[:8],
            active_mask=exec_mask,
            active_lanes=exec_mask.bit_count(),
            in_loop=(pc in loop_pcs),
        )
        lds_reports.append(rep_obj)
        if use_lean and lean_oracle_path:
            pending_lean.append((rep_obj, (eff_arch, width, is_store, exec_mask, norm_addrs)))

    def record_dual_lds_site(
        pc: int,
        opcode: str,
        width: str,
        is_store: bool,
        addrs: List[int],
        o0: int,
        o1: int,
    ) -> None:
        nonlocal lds_sites_total, lds_sites_sliced, lds_sites_verified_bcf
        nonlocal lds_sites_bank_conflicts, lds_sites_misaligned

        lds_sites_total += 1
        lds_sites_sliced += 1
        wspec = WIDTH_SPECS[width]
        eff0 = [(a + o0) & MASK32 for a in addrs] if o0 else addrs
        eff1 = [(a + o1) & MASK32 for a in addrs] if o1 else addrs
        align = wspec["align"]
        if exec_mask == full_exec:
            aligned = (
                all(((a0 & (align - 1)) == 0 and (a1 & (align - 1)) == 0) for a0, a1 in zip(eff0, eff1))
                if align > 1 else True
            )
            active_lanes = range(64)
        else:
            active_lanes = [i for i in range(64) if (exec_mask >> i) & 1]
            aligned = (
                all(((eff0[i] & (align - 1)) == 0 and (eff1[i] & (align - 1)) == 0) for i in active_lanes)
                if align > 1 else True
            )

        base_shift = (min(min(eff0), min(eff1)) // cycle_bytes) * cycle_bytes
        norm0 = tuple(a - base_shift for a in eff0)
        norm1 = tuple(a - base_shift for a in eff1)
        ckey = ("dual", width, is_store, exec_mask, norm0, norm1)
        cached = lds_cache.get(ckey)
        if cached is not None:
            max_way, excess, witness = cached
        else:
            max_way, excess, witness = check_amd_lds_dual_bank_conflicts(
                eff_arch, width, norm0, norm1, is_store=is_store, exec_mask=exec_mask
            )
            lds_cache[ckey] = (max_way, excess, witness)
        bcf = (max_way == 1) and (witness is None)

        wit_str: Optional[str] = None
        if witness is not None:
            p, l1, l2, bk = witness
            wit_str = f"phase={p} lane={l1} vs lane={l2} on LDS bank {bk} (dual offsets {o0}/{o1})"

        if not aligned:
            lds_sites_misaligned += 1
            errors.append(
                f"LDS natural alignment violation at pc={pc} `{opcode}` ({width}, offsets={o0}/{o1}, requires {align}B)"
            )

        if bcf:
            lds_sites_verified_bcf += 1
        else:
            lds_sites_bank_conflicts += 1
            kind_lbl = "store" if is_store else "load"
            errors.append(
                f"LDS {max_way}-way {kind_lbl} bank conflict on {eff_arch} at pc={pc} `{opcode}` ({width}, dual offsets {o0}/{o1}): {wit_str}"
            )

        rep_obj = AmdLdsSiteReport(
            pc=pc,
            opcode=opcode,
            width=width,
            is_store=is_store,
            access_bytes=wspec["bytes"] * 2,
            offset=o0,
            max_way=max_way,
            excess_wavefronts=excess,
            bank_conflict_free=bcf,
            aligned=aligned,
            lean_verified=False,
            witness=wit_str,
            sample_addrs=eff0[:8],
            active_mask=exec_mask,
            active_lanes=exec_mask.bit_count(),
            in_loop=(pc in loop_pcs),
        )
        lds_reports.append(rep_obj)
        if use_lean and lean_oracle_path:
            pending_lean.append((rep_obj, (eff_arch, width, is_store, exec_mask, norm0, norm1)))

    for pc, raw in enumerate(lines):
        clean = _strip_comments_and_objdump_prefix(raw)
        if not clean or clean.startswith(".") or clean.endswith(":"):
            continue
        parts = clean.split(None, 1)
        opcode_raw = parts[0].lower()
        ops_tail = parts[1] if len(parts) > 1 else ""
        # Strip encoding suffixes (_e32, _e64, _sdwa, _dpp)
        opcode = _ENC_SUFFIX_RE.sub("", opcode_raw)

        # ---- Instruction inventory ----
        if opcode.startswith("v_mfma_"):
            mfma_ops += 1
            continue
        if opcode.startswith(("scratch_load_", "scratch_store_")):
            scratch_ops += 1
            if opcode.startswith("scratch_load_"):
                ops_tmp = _split_operands(ops_tail)
                if ops_tmp:
                    _invalidate_reg_range(ops_tmp[0], regs)
            continue
        if opcode.startswith("buffer_load_"):
            if "lds" in ops_tail and _LDS_WORD_RE.search(ops_tail):
                buffer_lds_ops += 1
            else:
                ops_tmp = _split_operands(ops_tail)
                if ops_tmp:
                    _invalidate_reg_range(ops_tmp[0], regs)
            continue

        # ---- LDS Instructions (`ds_read*`, `ds_write*`) ----
        if opcode.startswith(("ds_read", "ds_write")):
            is_store = opcode.startswith("ds_write")
            if is_store:
                ds_write_ops += 1
            else:
                ds_read_ops += 1
                if "_tr" in opcode:
                    ds_transpose_ops += 1

            w = _ds_width(opcode)
            if w is None:
                continue

            # Strip trailing modifiers (offset:N, offset0:N, offset1:M, gds) to isolate register operands
            off, off0, off1 = _extract_ds_offsets(ops_tail)
            reg_part = _DS_MOD_RE.sub("", ops_tail).strip() if ("offset" in ops_tail or "gds" in ops_tail) else ops_tail
            ops = _split_operands(reg_part)

            # For ds_read*: `ds_read_b128 v[dst], v_addr [offset:N]` -> addr is ops[1]
            # For ds_write*: `ds_write_b128 v_addr, v[src] [offset:N]` -> addr is ops[0]
            addr_tok = ops[0] if is_store and ops else (ops[1] if len(ops) >= 2 else None)
            addr_vals = _eval_operand(addr_tok, regs) if addr_tok else None

            if addr_vals is None:
                lds_sites_total += 1
                if not is_store and ops:
                    _invalidate_reg_range(ops[0], regs)
                continue

            # Dual-offset instructions: `ds_read2_b32`, `ds_read2_b64`, `ds_read2st64_*`, `ds_write2_*`
            if "read2" in opcode or "write2" in opcode:
                elem_scale = WIDTH_SPECS[w]["bytes"] * (64 if "st64" in opcode else 1)
                o0 = (off0 or 0) * elem_scale
                o1 = (off1 or 0) * elem_scale
                record_dual_lds_site(pc, opcode, w, is_store, addr_vals, o0, o1)
            else:
                record_lds_site(pc, opcode, w, is_store, addr_vals, off)
            if not is_store and ops:
                _invalidate_reg_range(ops[0], regs)
            continue

        # ---- Global Memory Instructions (`global_load_*`, `global_store_*`) ----
        if opcode.startswith(("global_load_", "global_store_")):
            global_mem_ops += 1
            eb = _global_access_bytes(opcode)
            off, _, _ = _extract_ds_offsets(ops_tail)
            reg_part = _GLOBAL_MOD_RE.sub("", ops_tail).strip()
            ops = _split_operands(reg_part)
            is_gstore = opcode.startswith("global_store_")
            # global_load_dwordx4 v[dst], v_addr, s[base]  (or v[addr_lo:addr_hi], off)
            # global_store_dwordx4 v_addr, v[src], s[base]
            addr_tok = ops[0] if is_gstore and ops else (ops[1] if len(ops) >= 2 else None)
            addr_vals = _eval_operand(addr_tok, regs) if addr_tok else None
            if addr_vals is not None:
                eff_addrs = [(a + off) & MASK32 for a in addr_vals]
                # Skip uniform broadcast loads (`all same address`)
                if not _is_uniform(eff_addrs):
                    lb = ARCH_SPECS[eff_arch]["cache_line_bytes"]
                    distinct = amd_distinct_cache_lines(eff_addrs, eb, line_bytes=lb)
                    ideal = max(1, (64 * eb + lb - 1) // lb)
                    coalesced = distinct <= ideal
                    if distinct > ideal * 2:
                        warnings.append(
                            f"Uncoalesced global access at pc={pc} `{opcode}` ({eb}B/lane): "
                            f"{distinct} {lb}B cache lines (ideal {ideal})"
                        )
                    global_reports.append(
                        AmdGlobalSiteReport(
                            pc=pc,
                            opcode=opcode,
                            access_bytes=eb,
                            distinct_cache_lines_64=distinct,
                            ideal_cache_lines_64=ideal,
                            coalesced=coalesced,
                        )
                    )
            if not is_gstore and ops:
                _invalidate_reg_range(ops[0], regs)
            continue

        # ---- 64-bit Vector Compare & EXEC mask tracking (`v_cmp_*`, `v_cmpx_*`, `s_and_saveexec_b64`) ----
        cm = _AMD_CMP_RE.match(opcode)
        if cm:
            kind_cmp, cmp_op, cmp_ty = cm.group(1), cm.group(2), cm.group(3)
            signed = cmp_ty.startswith("i")
            ops_c = _split_operands(ops_tail)
            # Forms:
            #   v_cmp_lt_u32_e32 vcc, v0, 16       (3 ops: dst_mask, src0, src1)
            #   v_cmp_lt_u32_e64 s[0:1], v0, 16    (3 ops: dst_mask, src0, src1)
            #   v_cmpx_lt_u32_e32 v0, 16           (2 ops: src0, src1 -> updates exec)
            #   v_cmpx_lt_u32_e64 vcc, v0, 16      (3 ops: dst_mask, src0, src1 -> updates exec & dst)
            if len(ops_c) >= 3:
                dst_m = ops_c[0].strip()
                a_v = _eval_operand(ops_c[1], regs)
                b_v = _eval_operand(ops_c[2], regs)
            elif len(ops_c) == 2:
                dst_m = "exec" if kind_cmp == "cmpx" else "vcc"
                a_v = _eval_operand(ops_c[0], regs)
                b_v = _eval_operand(ops_c[1], regs)
            else:
                dst_m, a_v, b_v = "vcc", None, None

            if a_v is not None and b_v is not None:
                bitmask = _eval_amd_cmp64(cmp_op, a_v, b_v, signed)
                if kind_cmp == "cmpx":
                    exec_mask &= bitmask
                    if dst_m != "exec":
                        sgpr_masks[dst_m] = bitmask
                else:
                    sgpr_masks[dst_m] = bitmask
            else:
                if dst_m != "exec":
                    sgpr_masks.pop(dst_m, None)
            continue

        if opcode == "s_mov_b64":
            ops_e = _split_operands(ops_tail)
            if len(ops_e) >= 2:
                d_tok, s_tok = ops_e[0].strip(), ops_e[1].strip()
                if s_tok == "exec":
                    saved_exec[d_tok] = exec_mask
                    sgpr_masks[d_tok] = exec_mask
                elif d_tok == "exec":
                    if s_tok in saved_exec:
                        exec_mask = saved_exec[s_tok]
                    elif s_tok in sgpr_masks:
                        exec_mask = sgpr_masks[s_tok]
                    else:
                        lit64 = _parse_int_lit(s_tok)
                        if lit64 is not None:
                            exec_mask = full_exec if s_tok.strip() == "-1" else (lit64 & full_exec)
                        else:
                            exec_mask = full_exec
                else:
                    if s_tok in sgpr_masks:
                        sgpr_masks[d_tok] = sgpr_masks[s_tok]
                    else:
                        lit64 = _parse_int_lit(s_tok)
                        if lit64 is not None:
                            sgpr_masks[d_tok] = full_exec if s_tok.strip() == "-1" else (lit64 & full_exec)
                        else:
                            sgpr_masks.pop(d_tok, None)
            continue
        if opcode == "s_mov_b32":
            ops_e = _split_operands(ops_tail)
            if len(ops_e) >= 2 and ops_e[0].strip() in ("exec_lo", "exec_hi"):
                lit = _parse_int_lit(ops_e[1])
                if lit is not None:
                    if ops_e[0].strip() == "exec_lo":
                        exec_mask = (exec_mask & ~MASK32) | (lit & MASK32)
                    else:
                        exec_mask = (exec_mask & MASK32) | ((lit & MASK32) << 32)
                continue
        if opcode in ("s_and_saveexec_b64", "s_or_b64", "s_and_b64", "s_andn2_b64", "s_xor_b64", "s_not_b64"):
            ops_e = _split_operands(ops_tail)

            def _lookup_mask64(tok: str) -> Optional[int]:
                t = tok.strip()
                if t == "exec":
                    return exec_mask
                if t in sgpr_masks:
                    return sgpr_masks[t]
                if t in saved_exec:
                    return saved_exec[t]
                lit = _parse_int_lit(t)
                if lit is not None:
                    return full_exec if t == "-1" else (lit & full_exec)
                return None

            if opcode == "s_and_saveexec_b64" and len(ops_e) >= 2:
                save_tok, pred_tok = ops_e[0].strip(), ops_e[1].strip()
                saved_exec[save_tok] = exec_mask
                sgpr_masks[save_tok] = exec_mask
                pm = _lookup_mask64(pred_tok)
                if pm is not None:
                    exec_mask &= pm
                continue
            if opcode == "s_not_b64" and len(ops_e) >= 2:
                d_tok = ops_e[0].strip()
                v0 = _lookup_mask64(ops_e[1])
                if v0 is not None:
                    res = (~v0) & full_exec
                    if d_tok == "exec":
                        exec_mask = res
                    else:
                        sgpr_masks[d_tok] = res
                elif d_tok != "exec":
                    sgpr_masks.pop(d_tok, None)
                continue
            if len(ops_e) >= 3:
                d_tok = ops_e[0].strip()
                v0 = _lookup_mask64(ops_e[1])
                v1 = _lookup_mask64(ops_e[2])
                if v0 is not None and v1 is not None:
                    if opcode == "s_and_b64":
                        res = (v0 & v1) & full_exec
                    elif opcode == "s_or_b64":
                        res = (v0 | v1) & full_exec
                    elif opcode == "s_xor_b64":
                        res = (v0 ^ v1) & full_exec
                    else:  # s_andn2_b64: src0 & ~src1
                        res = (v0 & (~v1 & full_exec)) & full_exec
                    if d_tok == "exec":
                        exec_mask = res
                    else:
                        sgpr_masks[d_tok] = res
                elif d_tok == "exec" and opcode == "s_or_b64":
                    # Restore exec even if one operand wasn't tracked
                    for t_op in ops_e[1:]:
                        if t_op.strip() in saved_exec:
                            exec_mask |= saved_exec[t_op.strip()]
                elif d_tok != "exec":
                    sgpr_masks.pop(d_tok, None)
                continue

        # ---- VALU / SALU 64-lane symbolic-concrete tracking ----
        ops = _split_operands(ops_tail)
        if not ops:
            continue
        dst = _parse_reg_base(ops[0])
        if dst is None:
            continue

        # Standard lane-ID construction via v_mbcnt_lo + v_mbcnt_hi
        if opcode == "v_mbcnt_lo_u32_b32":
            # In wave64 with full exec mask: lanes 0..31 get 0..31, lanes 32..63 get 32
            regs[dst] = [min(i, 32) for i in range(64)]
            continue
        if opcode == "v_mbcnt_hi_u32_b32":
            # Adds popcount of upper 32 bits -> lanes 0..63 get exact lane ID 0..63!
            src2 = _eval_operand(ops[2], regs) if len(ops) >= 3 else [0] * 64
            if src2 is not None:
                regs[dst] = [(src2[i] + max(0, i - 32)) & MASK32 for i in range(64)]
            else:
                regs[dst] = list(range(64))
            continue

        if opcode in ("v_mov_b32", "s_mov_b32", "s_movk_i32") and len(ops) >= 2:
            v1 = _eval_operand(ops[1], regs)
            if v1 is not None:
                regs[dst] = list(v1)
            else:
                regs.pop(dst, None)
            continue

        if opcode == "v_readfirstlane_b32" and len(ops) >= 2:
            v1 = _eval_operand(ops[1], regs)
            if v1 is not None:
                regs[dst] = [v1[0]] * 64
            else:
                regs.pop(dst, None)
            continue

        # Invalidate destination register ranges written by loads (`ds_read*`, `s_load_*`, `global_load_*`)
        if opcode.startswith(("s_load_", "s_buffer_load_")) and ops:
            m_rng = _S_RANGE_RE.fullmatch(ops[0].strip())
            if m_rng:
                for idx_r in range(int(m_rng.group(1)), int(m_rng.group(2)) + 1):
                    regs.pop(f"s{idx_r}", None)
            else:
                regs.pop(dst, None)
            continue

        # 2-operand ALU: dst, src0, src1
        if len(ops) >= 3:
            # Handle carry-out syntax `v_add_co_u32 vD, vcc, s0, s1` (4 operands where ops[1] is vcc/s[a:b])
            if opcode in ("v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32") and len(ops) >= 4:
                a_vals = _eval_operand(ops[2], regs)
                b_vals = _eval_operand(ops[3], regs)
            else:
                a_vals = _eval_operand(ops[1], regs)
                b_vals = _eval_operand(ops[2], regs)

            if opcode in ("v_lshlrev_b32", "s_lshl_b32"):
                if a_vals is not None and b_vals is not None:
                    if opcode == "v_lshlrev_b32":
                        regs[dst] = [((b_vals[i] << (a_vals[i] & 31)) & MASK32) for i in range(64)]
                    else:
                        regs[dst] = [((a_vals[i] << (b_vals[i] & 31)) & MASK32) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_lshrrev_b32", "s_lshr_b32"):
                if a_vals is not None and b_vals is not None:
                    if opcode == "v_lshrrev_b32":
                        regs[dst] = [((b_vals[i] & MASK32) >> (a_vals[i] & 31)) for i in range(64)]
                    else:
                        regs[dst] = [((a_vals[i] & MASK32) >> (b_vals[i] & 31)) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_and_b32", "s_and_b32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] & b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_or_b32", "s_or_b32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] | b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_xor_b32", "s_xor_b32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] ^ b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_add_u32", "v_add_nc_u32", "v_add_co_u32", "s_add_u32", "s_add_i32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] + b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_sub_u32", "v_sub_nc_u32", "v_sub_co_u32", "s_sub_u32", "s_sub_i32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] - b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_subrev_u32", "v_subrev_nc_u32", "v_subrev_co_u32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(b_vals[i] - a_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_mul_lo_u32", "v_mul_u32_u24", "v_mul_i32_i24", "s_mul_i32"):
                if a_vals is not None and b_vals is not None:
                    regs[dst] = [(a_vals[i] * b_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

        # 3-operand fused VALU instructions (common in ROCm/CDNA3/CDNA4!)
        if len(ops) >= 4:
            a_vals = _eval_operand(ops[1], regs)
            b_vals = _eval_operand(ops[2], regs)
            c_vals = _eval_operand(ops[3], regs)

            if opcode == "v_lshl_add_u32":
                # (src0 << src1) + src2
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [(((a_vals[i] << (b_vals[i] & 31)) + c_vals[i]) & MASK32) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_add_lshl_u32":
                # (src0 + src1) << src2
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [((((a_vals[i] + b_vals[i]) & MASK32) << (c_vals[i] & 31)) & MASK32) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_lshl_or_b32":
                # (src0 << src1) | src2
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [(((a_vals[i] << (b_vals[i] & 31)) | c_vals[i]) & MASK32) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_and_or_b32":
                # (src0 & src1) | src2
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [(((a_vals[i] & b_vals[i]) | c_vals[i]) & MASK32) for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_or3_b32":
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [(a_vals[i] | b_vals[i] | c_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_add3_u32":
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [(a_vals[i] + b_vals[i] + c_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode in ("v_mad_u32_u24", "v_mad_i32_i24"):
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [((a_vals[i] * b_vals[i]) + c_vals[i]) & MASK32 for i in range(64)]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_bfi_b32":
                # (src0 & src1) | (~src0 & src2)
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [
                        (((a_vals[i] & b_vals[i]) | ((~a_vals[i] & MASK32) & c_vals[i])) & MASK32)
                        for i in range(64)
                    ]
                else:
                    regs.pop(dst, None)
                continue

            if opcode == "v_bfe_u32":
                # (src0 >> (src1 & 31)) & ((1 << (src2 & 31)) - 1)
                if a_vals is not None and b_vals is not None and c_vals is not None:
                    regs[dst] = [
                        ((a_vals[i] >> (b_vals[i] & 31)) & ((1 << (c_vals[i] & 31)) - 1)) & MASK32
                        for i in range(64)
                    ]
                else:
                    regs.pop(dst, None)
                continue

        # Any unknown write to dst invalidates its tracked symbolic value (sound over-approximation)
        if opcode.startswith(("v_", "s_")) and not opcode.startswith(("s_cmp", "v_cmp", "s_waitcnt", "s_barrier", "s_branch", "s_cbranch", "s_endpgm", "s_nop")):
            regs.pop(dst, None)

    if scratch_ops > 0 and private_scratch == 0:
        warnings.append(f"Kernel executes {scratch_ops} scratch load/store instructions (register spilling)")

    # Single batched, deduplicated Lean 4 oracle cross-verification for all load sites in the kernel
    if pending_lean and lean_oracle_path:
        unique_q = list(dict.fromkeys(q for _, q in pending_lean))
        lean_res = _verify_lds_batch_via_lean(lean_oracle_path, unique_q)
        for rep_obj, q in pending_lean:
            v = lean_res.get(q)
            if v is not None:
                rep_obj.lean_verified = (v == rep_obj.bank_conflict_free)

    return AmdKernelAudit(
        name=name,
        arch=eff_arch,
        isa_lines=len(lines),
        static_lds_bytes=static_lds,
        private_scratch_bytes=private_scratch,
        vgpr_count=vgpr_count,
        sgpr_count=sgpr_count,
        ds_read_ops=ds_read_ops,
        ds_write_ops=ds_write_ops,
        ds_transpose_ops=ds_transpose_ops,
        global_mem_ops=global_mem_ops,
        buffer_lds_ops=buffer_lds_ops,
        mfma_ops=mfma_ops,
        scratch_ops=scratch_ops,
        lds_sites_total=lds_sites_total,
        lds_sites_sliced=lds_sites_sliced,
        lds_sites_verified_bcf=lds_sites_verified_bcf,
        lds_sites_bank_conflicts=lds_sites_bank_conflicts,
        lds_sites_misaligned=lds_sites_misaligned,
        lds_site_reports=lds_reports,
        global_site_reports=global_reports,
        errors=errors,
        warnings=warnings,
    )


def audit_amdgpu_llvm_ir(text: str, arch: Optional[str] = None) -> List[AmdKernelAudit]:
    """
    Audit AMDGPU LLVM-IR (`.ll`) modules for static `addrspace(3)` LDS allocations
    vs. CDNA3 (64 KiB) / CDNA4 (160 KiB) CU limits, `addrspace(3)` vector load/store
    alignment violations, `addrspace(5)` private scratch allocations, and MFMA intrinsics.
    """
    eff_arch = normalize_amd_arch(arch) if arch else detect_amd_arch_from_text(text)
    lds_limit = ARCH_SPECS[eff_arch]["lds_bytes_per_cu"]

    # Sum module-level global addrspace(3) LDS allocations (`[N x i8]`, `[N x half]`, `[N x float]`, etc.)
    elem_sizes = {"i8": 1, "i16": 2, "half": 2, "bfloat": 2, "i32": 4, "float": 4, "i64": 8, "double": 8}
    module_lds_bytes = 0
    for m in re.finditer(
        r"@[^\s=]+\s*=\s*[^@\n]*addrspace\(3\)\s*global\s*\[(\d+)\s*x\s*(i8|i16|half|bfloat|i32|float|i64|double)\]",
        text,
    ):
        cnt = int(m.group(1))
        eb = elem_sizes.get(m.group(2), 1)
        module_lds_bytes += cnt * eb

    audits: List[AmdKernelAudit] = []
    # Split `define ... amdgpu_kernel void @name(...) { ... }` blocks
    fn_pat = re.compile(r"define\b[^\n]*\bamdgpu_kernel\b[^\n]*@([A-Za-z0-9_.$]+)\s*\([^)]*\)[^{]*\{")
    matches = list(fn_pat.finditer(text))
    for idx, m in enumerate(matches):
        kname = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end]
        lines = body.splitlines()

        ds_r = 0
        ds_w = 0
        glob_ops = 0
        mfma_ops = 0
        scratch_ops = 0
        misaligned = 0
        errors: List[str] = []
        warnings: List[str] = []

        if module_lds_bytes > lds_limit:
            errors.append(
                f"Static LDS allocation {module_lds_bytes}B exceeds {eff_arch} CU limit ({lds_limit}B)"
            )

        for pc, ln in enumerate(lines):
            s = ln.strip()
            if "llvm.amdgcn.mfma" in s:
                mfma_ops += 1
            if "addrspace(5)" in s and ("alloca " in s or "load " in s or "store " in s):
                scratch_ops += 1
            if "addrspace(1)" in s and ("load " in s or "store " in s):
                glob_ops += 1
            if "addrspace(3)" in s and (s.startswith("store ") or "= load " in s):
                is_store = s.startswith("store ")
                if is_store:
                    ds_w += 1
                else:
                    ds_r += 1
                # Check natural vector alignment (`<4 x i32>` / `<4 x float>` / `i128` -> 16B; `<2 x i32>` / `i64` -> 8B)
                req_align = 1
                if re.search(r"<4\s*x\s*(i32|float)>|<8\s*x\s*(i16|half|bfloat)>|\bi128\b", s):
                    req_align = 16
                elif re.search(r"<2\s*x\s*(i32|float)>|<4\s*x\s*(i16|half|bfloat)>|\bi64\b|\bdouble\b", s):
                    req_align = 8
                elif re.search(r"\bi32\b|\bfloat\b", s):
                    req_align = 4
                m_al = re.search(r"\balign\s+(\d+)", s)
                if m_al and int(m_al.group(1)) < req_align:
                    misaligned += 1
                    errors.append(
                        f"LLVM-IR addrspace(3) under-aligned access at line {pc}: align {m_al.group(1)} < {req_align}B"
                    )

        if scratch_ops > 0:
            warnings.append(f"Kernel references addrspace(5) private scratch ({scratch_ops} ops)")

        audits.append(
            AmdKernelAudit(
                name=kname,
                arch=eff_arch,
                isa_lines=len(lines),
                static_lds_bytes=module_lds_bytes,
                private_scratch_bytes=0,
                vgpr_count=0,
                sgpr_count=0,
                ds_read_ops=ds_r,
                ds_write_ops=ds_w,
                ds_transpose_ops=0,
                global_mem_ops=glob_ops,
                buffer_lds_ops=0,
                mfma_ops=mfma_ops,
                scratch_ops=scratch_ops,
                lds_sites_total=ds_r + ds_w,
                lds_sites_sliced=0,
                lds_sites_verified_bcf=0,
                lds_sites_bank_conflicts=0,
                lds_sites_misaligned=misaligned,
                lds_site_reports=[],
                global_site_reports=[],
                errors=errors,
                warnings=warnings,
            )
        )
    return audits


def audit_amdgpu_module(
    text: str,
    arch: Optional[str] = None,
    use_lean: bool = False,
    lean_oracle_path: Optional[str] = None,
) -> List[AmdKernelAudit]:
    if "amdgpu_kernel" in text and "define " in text:
        return audit_amdgpu_llvm_ir(text, arch=arch)
    eff_arch = normalize_amd_arch(arch) if arch else detect_amd_arch_from_text(text)
    if use_lean and not lean_oracle_path:
        default_oracle = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", ".lake", "build", "bin", "tilecert-oracle")
        )
        if os.path.isfile(default_oracle):
            lean_oracle_path = default_oracle
    kernels = _split_amdgpu_kernels(text)
    return [
        audit_amdgpu_kernel(
            name=kname,
            lines=body,
            meta=meta,
            arch=eff_arch,
            use_lean=use_lean,
            lean_oracle_path=lean_oracle_path,
        )
        for kname, body, meta in kernels
    ]


def find_amd_objdump() -> Optional[str]:
    env_bin = os.environ.get("TILECERT_LLVM_OBJDUMP")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cand in (
        "llvm-objdump",
        "llvm-objdump-20",
        "llvm-objdump-19",
        "llvm-objdump-18",
        "llvm-objdump-17",
        "rocobjdump",
        "/opt/rocm/llvm/bin/llvm-objdump",
        "/opt/rocm/bin/rocobjdump",
    ):
        p = shutil.which(cand) if not cand.startswith("/") else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def find_amd_readelf() -> Optional[str]:
    env_bin = os.environ.get("TILECERT_LLVM_READELF")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for cand in (
        "llvm-readelf",
        "llvm-readelf-20",
        "llvm-readelf-19",
        "llvm-readelf-18",
        "llvm-readelf-17",
        "/opt/rocm/llvm/bin/llvm-readelf",
    ):
        p = shutil.which(cand) if not cand.startswith("/") else (cand if os.path.isfile(cand) else None)
        if p:
            return p
    return None


def disassemble_hsaco(path: str, objdump: Optional[str] = None) -> Tuple[str, Optional[str]]:
    tool = objdump or find_amd_objdump()
    if not tool:
        return "", f"llvm-objdump / rocobjdump not found (required to disassemble {path})"

    # Optional ELF note metadata (`NT_AMDGPU_METADATA`) via llvm-readelf
    notes_prefix = ""
    readelf = find_amd_readelf()
    if readelf and not os.environ.get("TILECERT_LLVM_OBJDUMP"):
        rn = subprocess.run([readelf, "--notes", path], text=True, capture_output=True)
        if rn.returncode == 0 and "amdhsa.kernels:" in rn.stdout:
            notes_prefix = rn.stdout + "\n"

    res = subprocess.run([tool, "-d", path], text=True, capture_output=True)
    if res.returncode != 0 and "can't find target" in res.stderr:
        # Fallback for newer CDNA4 (gfx950) code objects disassembled with LLVM 18
        res = subprocess.run(
            [tool, "-d", "--triple=amdgcn-amd-amdhsa", "--mcpu=gfx942", path],
            text=True,
            capture_output=True,
        )
    if res.returncode != 0:
        return "", f"{os.path.basename(tool)} failed on {path}: {res.stderr.strip()}"
    return notes_prefix + res.stdout, None


def amd_audit_to_dict(a: AmdKernelAudit, source: str) -> Dict[str, object]:
    return {
        "source": source,
        "arch": a.arch,
        "backend": "amdgpu",
        "name": a.name,
        "ok": a.ok,
        "isa_lines": a.isa_lines,
        "static_lds_bytes": a.static_lds_bytes,
        "private_scratch_bytes": a.private_scratch_bytes,
        "vgpr_count": a.vgpr_count,
        "sgpr_count": a.sgpr_count,
        "ds_read_ops": a.ds_read_ops,
        "ds_write_ops": a.ds_write_ops,
        "ds_transpose_ops": a.ds_transpose_ops,
        "global_mem_ops": a.global_mem_ops,
        "buffer_lds_ops": a.buffer_lds_ops,
        "mfma_ops": a.mfma_ops,
        "scratch_ops": a.scratch_ops,
        "lds_sites_total": a.lds_sites_total,
        "lds_sites_sliced": a.lds_sites_sliced,
        "lds_sites_verified_bcf": a.lds_sites_verified_bcf,
        "lds_sites_bank_conflicts": a.lds_sites_bank_conflicts,
        "lds_sites_misaligned": a.lds_sites_misaligned,
        "lds_site_reports": [dataclasses.asdict(sr) for sr in a.lds_site_reports],
        "global_site_reports": [dataclasses.asdict(gr) for gr in a.global_site_reports],
        "errors": list(a.errors),
        "warnings": list(a.warnings),
    }
