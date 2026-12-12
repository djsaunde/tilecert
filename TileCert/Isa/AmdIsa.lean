/-
  TileCert.Isa.AmdIsa
  ===================
  Verified Lean 4 AMDGPU CDNA3 (`gfx942`) & CDNA4 (`gfx950`) ISA operational semantics,
  assembly/disassembly decoder, CFG loop detector, and LDS bank-conflict auditor.

  Eliminates Python from the Trusted Computing Base (TCB) for AMDGPU verification:
  - Typed `AmdInstr` AST covering 64-lane VALU/SALU address arithmetic, 64-bit `v_cmp_*` /
    `v_cmpx_*` / `s_and_saveexec_b64` / `s_andn2_b64` / `s_or_b64` `EXEC`-mask tracking,
    `ds_read*` / `ds_write*` (including dual-offset `read2`/`write2`/`st64` and CDNA4
    transpose loads `ds_read_b64_tr_b8`), `global_load/store`, `v_mfma_*`, and `scratch_*`.
  - Exact 64-lane `UInt32` + 64-bit `EXEC` operational semantics (`stepAmdInstr`).
  - Mechanized soundness theorems (standard Lean axioms only, zero `sorry` / `native_decide`):
      * `auditAmdSite_bcf_iff`: executable site checker ↔ `MaskedAmdLdsConflictFree`
      * `saveExecAnd_exec_subset`: `s_and_saveexec_b64` monotonically restricts `EXEC`
      * `singleLane_cmp_saveExec_bcf`: `v_cmp_eq` on `v0` + `s_and_saveexec_b64` guarantees
        LDS bank-conflict-freedom for any `ds_read`/`ds_write`
      * `auditAmdProgram_sound`: every site passing `auditAmdProgram` provably satisfies
        `MaskedAmdLdsConflictFree` under the exact 64-lane operational semantics.
-/

import Std.Data.HashMap
import Std.Data.HashSet
import TileCert.Hardware.AmdLdsModel
import TileCert.Hardware.Parametric
import TileCert.Isa.Common

namespace TileCert.Isa

open TileCert.Hardware

/-! ### 1. Typed AMDGPU ISA AST -/

inductive AmdRegKind where
  | vgpr
  | sgpr
  deriving Repr, BEq, DecidableEq

structure AmdReg where
  kind : AmdRegKind
  idx  : Nat
  deriving Repr, BEq, DecidableEq

inductive AmdOperand where
  | reg (r : AmdReg)
  | lit (v : UInt32)
  | execHalf  -- `exec_lo` / `exec_hi` (0xFFFFFFFF for full exec)
  | unknown
  deriving Repr, BEq, DecidableEq

inductive AmdBinOp where
  | lshl | lshlrev | lshr | lshrrev
  | band | bor | bxor
  | add | sub | subrev | mul
  | minU | minS | maxU | maxS | mulHiU | mulHiS
  | ashr | ashrrev | bcnt | bfrev | clz | ctz | bnot | absS
  deriving Repr, BEq, DecidableEq

inductive AmdTriOp where
  | lshlAdd | addLshl | lshlOr | andOr | or3 | add3 | mad | bfi | bfe
  | alignbit | perm | med3U | med3S | addc
  deriving Repr, BEq, DecidableEq

inductive AmdShuffleOp where
  | dsSwizzle (imm : Nat)            -- ds_swizzle_b32 vdst, vsrc offset:imm
  | dsBpermute (off : Nat)           -- ds_bpermute_b32 vdst, vaddr, vsrc [offset:off]
  | readlane (laneIdx? : Option Nat) -- v_readlane_b32 sdst, vsrc, laneIdx
  | permlane16 (x16 : Bool)          -- v_permlane16_b32 / v_permlanex16_b32
  deriving Repr, BEq, DecidableEq

inductive AmdCmpOp where
  | eq | ne | lt | le | gt | ge
  deriving Repr, BEq, DecidableEq

inductive AmdMaskBinOp where
  | band | bor | bxor | bandn2
  deriving Repr, BEq, DecidableEq

structure AmdRegRange where
  kind : AmdRegKind
  lo   : Nat
  hi   : Nat
  deriving Repr, BEq, DecidableEq

inductive AmdInstr where
  | label (name : String)
  | branch (target : String)
  | mfma
  | scratch (isLoad : Bool) (dstInv? : Option AmdRegRange)
  | bufferLoadLds
  | mbcntLo (dst : AmdReg)
  | mbcntHi (dst : AmdReg) (src2 : AmdOperand)
  | mov (dst : AmdReg) (src : AmdOperand)
  | readfirstlane (dst : AmdReg) (src : AmdOperand)
  | laneShuffle (op : AmdShuffleOp) (dst : AmdReg) (src : AmdOperand)
                (idx : AmdOperand) (idx2 : AmdOperand := .unknown)
  | permlaneSwap (is32 : Bool) (dst src : AmdReg)
  | binOp (op : AmdBinOp) (dst : AmdReg) (a b : AmdOperand)
  | triOp (op : AmdTriOp) (dst : AmdReg) (a b c : AmdOperand)
  | cmp (isCmpx : Bool) (op : AmdCmpOp) (signed : Bool) (dstMask : String) (a b : AmdOperand)
  | movMask64 (dst src : String)
  | movExecHalf (isHi : Bool) (val : UInt32)
  | saveExecAnd (saveDst predSrc : String)
  | notMask64 (dst src : String)
  | maskBinOp (op : AmdMaskBinOp) (dst a b : String)
  | dsMem (opcode : String) (width : AmdLdsWidth) (kind : AccessKind)
          (addr : AmdOperand) (offsets : List Nat) (dstInv? : Option AmdRegRange)
  | globalMem (opcode : String) (bytes : Nat) (isStore : Bool)
              (addr : AmdOperand) (offset : Nat) (dstInv? : Option AmdRegRange)
  | invalidate (rng : AmdRegRange)
  | nop
  deriving Repr, BEq, Inhabited

/-! ### 2. Exact 64-Lane Wavefront Operational Semantics -/

abbrev LaneVec64 := Fin 64 → UInt32

def laneVecConst (v : UInt32) : LaneVec64 := fun _ => v
def laneVecId : LaneVec64 := fun l => UInt32.ofNat l.val

structure AmdWaveState where
  vregs     : Nat → Option LaneVec64
  sregs     : Nat → Option LaneVec64
  execMask  : Nat
  savedExec : List (String × Nat)
  sgprMasks : List (String × Nat)

def AmdWaveState.init : AmdWaveState := {
  vregs := fun i =>
    if i == 0 then some laneVecId
    else if i == 1 || i == 2 then some (laneVecConst 0)
    else none
  sregs := fun _ => none
  execMask := fullWaveMask64
  savedExec := []
  sgprMasks := []
}

@[inline] def AmdWaveState.getReg (st : AmdWaveState) (r : AmdReg) : Option LaneVec64 :=
  match r.kind with
  | .vgpr => st.vregs r.idx
  | .sgpr => st.sregs r.idx

@[inline] def AmdWaveState.setReg (st : AmdWaveState) (r : AmdReg) (v : Option LaneVec64) : AmdWaveState :=
  match r.kind with
  | .vgpr => { st with vregs := fun i => if i == r.idx then v else st.vregs i }
  | .sgpr => { st with sregs := fun i => if i == r.idx then v else st.sregs i }

@[inline] def AmdWaveState.invRange (st : AmdWaveState) (rng : AmdRegRange) : AmdWaveState :=
  match rng.kind with
  | .vgpr => { st with vregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then none else st.vregs i }
  | .sgpr => { st with sregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then none else st.sregs i }

@[inline] def AmdWaveState.evalOperand (st : AmdWaveState) : AmdOperand → Option LaneVec64
  | .reg r    => st.getReg r
  | .lit v    => some (laneVecConst v)
  | .execHalf => some (laneVecConst 0xFFFFFFFF)
  | .unknown  => none

private def alistGet (xs : List (String × Nat)) (k : String) : Option Nat :=
  match xs with
  | [] => none
  | (k', v) :: rest => if k == k' then some v else alistGet rest k

private def alistSet (xs : List (String × Nat)) (k : String) (v : Nat) : List (String × Nat) :=
  (k, v) :: xs.filter (fun p => p.1 != k)

private def alistErase (xs : List (String × Nat)) (k : String) : List (String × Nat) :=
  xs.filter (fun p => p.1 != k)

@[inline] private def hasSubstr (s sub : String) : Bool :=
  fastHasSub s sub

private def parseNatHexOrDec? (s : String) : Option Nat := Id.run do
  let t := fastTrimSlice s 0 s.utf8ByteSize
  let n := t.utf8ByteSize
  if n == 0 then return none
  if n ≥ 2 && fastByteAt t 0 == '0'.toUInt8 &&
     (fastByteAt t 1 == 'x'.toUInt8 || fastByteAt t 1 == 'X'.toUInt8) then
    if n == 2 then return none
    let mut acc : Nat := 0
    for i in [2:n] do
      let b := fastByteAt t i
      if '0'.toUInt8 ≤ b && b ≤ '9'.toUInt8 then
        acc := acc * 16 + (b - '0'.toUInt8).toNat
      else if 'a'.toUInt8 ≤ b && b ≤ 'f'.toUInt8 then
        acc := acc * 16 + (b - 'a'.toUInt8).toNat + 10
      else if 'A'.toUInt8 ≤ b && b ≤ 'F'.toUInt8 then
        acc := acc * 16 + (b - 'A'.toUInt8).toNat + 10
      else
        return none
    return some acc
  else
    return t.toNat?

private def parseLit64? (s : String) : Option Nat :=
  let t := s.trimAscii.toString
  if t == "-1" then some fullWaveMask64
  else parseNatHexOrDec? t

def AmdWaveState.lookupMask64 (st : AmdWaveState) (tok : String) : Option Nat :=
  let t := tok.trimAscii.toString
  if t == "exec" then some st.execMask
  else match alistGet st.sgprMasks t with
  | some m => some m
  | none =>
      match alistGet st.savedExec t with
      | some m => some m
      | none => (parseLit64? t).map (fun m => m &&& fullWaveMask64)

@[inline] private def u32ToI32 (x : UInt32) : Int :=
  if x.toNat ≥ 0x80000000 then Int.ofNat x.toNat - 0x100000000 else Int.ofNat x.toNat

@[inline] private def mulHiS32 (a b : UInt32) : UInt32 :=
  let prod : Int := u32ToI32 a * u32ToI32 b
  let u64 : Nat :=
    if prod < 0 then (prod + (0x100000000 : Int) * (0x100000000 : Int)).toNat
    else prod.toNat
  UInt32.ofNat (u64 >>> 32)

@[inline] private def ashr32 (a sh : UInt32) : UInt32 :=
  let s := (sh &&& 31).toNat
  let lo := a.toNat >>> s
  if a.toNat ≥ 0x80000000 ∧ s > 0 then
    let signMask := (0xFFFFFFFF <<< (32 - s)) &&& 0xFFFFFFFF
    UInt32.ofNat (lo ||| signMask)
  else
    UInt32.ofNat lo

@[inline] private def popcount32 (n : Nat) : Nat :=
  (List.range 32).foldl (fun acc i => if n.testBit i then acc + 1 else acc) 0

@[inline] private def bfrev32 (a : UInt32) : UInt32 :=
  let an := a.toNat
  let res := (List.range 32).foldl (fun acc i =>
    if an.testBit i then acc ||| (1 <<< (31 - i)) else acc) 0
  UInt32.ofNat res

private def clz32Aux (n : Nat) : Nat → UInt32
  | 0     => 0xFFFFFFFF
  | k + 1 => if n.testBit k then UInt32.ofNat (31 - k) else clz32Aux n k

@[inline] private def clz32 (a : UInt32) : UInt32 :=
  clz32Aux a.toNat 32

private def ctz32Aux (n : Nat) : Nat → UInt32
  | 0     => 0xFFFFFFFF
  | k + 1 =>
      let bit := 31 - k
      if n.testBit bit then UInt32.ofNat bit else ctz32Aux n k

@[inline] private def ctz32 (a : UInt32) : UInt32 :=
  ctz32Aux a.toNat 32

@[inline] private def permByte (a b : Nat) (sel : Nat) : Nat :=
  if sel < 4 then (b >>> (8 * sel)) &&& 0xFF
  else if sel < 8 then (a >>> (8 * (sel - 4))) &&& 0xFF
  else if sel == 8 then 0x00
  else if sel == 9 then if b.testBit 15 then 0xFF else 0x00
  else if sel == 10 then if b.testBit 31 then 0xFF else 0x00
  else if sel == 11 then if a.testBit 15 then 0xFF else 0x00
  else if sel == 12 then if a.testBit 31 then 0xFF else 0x00
  else 0xFF

@[inline] private def evalPermB32 (a b c : UInt32) : UInt32 :=
  let an := a.toNat
  let bn := b.toNat
  let cn := c.toNat
  let r0 := permByte an bn (cn &&& 0xFF)
  let r1 := permByte an bn ((cn >>> 8) &&& 0xFF)
  let r2 := permByte an bn ((cn >>> 16) &&& 0xFF)
  let r3 := permByte an bn ((cn >>> 24) &&& 0xFF)
  UInt32.ofNat (r0 ||| (r1 <<< 8) ||| (r2 <<< 16) ||| (r3 <<< 24))

@[inline] def evalAmdBinOp (op : AmdBinOp) (a b : UInt32) : UInt32 :=
  match op with
  | .lshl    => a <<< (b &&& 31)
  | .lshlrev => b <<< (a &&& 31)
  | .lshr    => a >>> (b &&& 31)
  | .lshrrev => b >>> (a &&& 31)
  | .band    => a &&& b
  | .bor     => a ||| b
  | .bxor    => a ^^^ b
  | .add     => a + b
  | .sub     => a - b
  | .subrev  => b - a
  | .mul     => a * b
  | .minU    => if a ≤ b then a else b
  | .minS    => if u32ToI32 a ≤ u32ToI32 b then a else b
  | .maxU    => if a ≥ b then a else b
  | .maxS    => if u32ToI32 a ≥ u32ToI32 b then a else b
  | .mulHiU  => UInt32.ofNat ((a.toNat * b.toNat) >>> 32)
  | .mulHiS  => mulHiS32 a b
  | .ashr    => ashr32 a b
  | .ashrrev => ashr32 b a
  | .bcnt    => UInt32.ofNat (popcount32 a.toNat) + b
  | .bfrev   => bfrev32 a
  | .clz     => clz32 a
  | .ctz     => ctz32 a
  | .bnot    => a ^^^ 0xFFFFFFFF
  | .absS    => if a.toNat ≥ 0x80000000 then (0 : UInt32) - a else a

@[inline] def evalAmdTriOp (op : AmdTriOp) (a b c : UInt32) : UInt32 :=
  match op with
  | .lshlAdd => (a <<< (b &&& 31)) + c
  | .addLshl => (a + b) <<< (c &&& 31)
  | .lshlOr  => (a <<< (b &&& 31)) ||| c
  | .andOr   => (a &&& b) ||| c
  | .or3     => a ||| b ||| c
  | .add3    => a + b + c
  | .mad     => a * b + c
  | .bfi     => (a &&& b) ||| ((~~~a) &&& c)
  | .bfe     =>
      let sh := (b &&& 31).toNat
      let wd := (c &&& 31).toNat
      let mask : Nat := (1 <<< wd) - 1
      UInt32.ofNat ((a.toNat >>> sh) &&& mask)
  | .alignbit =>
      UInt32.ofNat ((((a.toNat <<< 32) ||| b.toNat) >>> (c.toNat &&& 31)) &&& 0xFFFFFFFF)
  | .perm => evalPermB32 a b c
  | .med3U =>
      let mn := if a ≤ b then a else b
      let mx := if a ≥ b then a else b
      let m2 := if mx ≤ c then mx else c
      if mn ≥ m2 then mn else m2
  | .med3S =>
      let mn := if u32ToI32 a ≤ u32ToI32 b then a else b
      let mx := if u32ToI32 a ≥ u32ToI32 b then a else b
      let m2 := if u32ToI32 mx ≤ u32ToI32 c then mx else c
      if u32ToI32 mn ≥ u32ToI32 m2 then mn else m2
  | .addc => a + b + (c &&& 1)

/-- Exact 64-lane wave-level shuffle semantics (`ds_swizzle_b32`, `ds_bpermute_b32`,
    `v_readlane_b32`, `v_permlane16_b32`, `v_permlanex16_b32`). -/
def evalAmdShuffle (op : AmdShuffleOp) (vsrc : LaneVec64)
    (vidx? : Option LaneVec64) (vidx2? : Option LaneVec64 := none) : Option LaneVec64 :=
  match op with
  | .dsSwizzle imm =>
      some fun l =>
        let ln := l.val
        let srcLane :=
          if (imm &&& 0x8000) != 0 then
            (ln &&& 60) ||| ((imm >>> (2 * (ln % 4))) &&& 3)
          else
            let andM := imm &&& 0x1F
            let orM  := (imm >>> 5) &&& 0x1F
            let xorM := (imm >>> 10) &&& 0x1F
            (ln &&& 32) ||| ((((ln % 32) &&& andM) ||| orM) ^^^ xorM)
        vsrc ⟨srcLane % 64, Nat.mod_lt srcLane (by decide)⟩
  | .dsBpermute off =>
      match vidx? with
      | none => none
      | some vi =>
          some fun l =>
            let srcLane := ((vi l).toNat + off) / 4
            vsrc ⟨srcLane % 64, Nat.mod_lt srcLane (by decide)⟩
  | .readlane laneIdx? =>
      match laneIdx? with
      | some k =>
          some (laneVecConst (vsrc ⟨k % 64, Nat.mod_lt k (by decide)⟩))
      | none =>
          match vidx? with
          | none => none
          | some vi =>
              let k := (vi ⟨0, by decide⟩).toNat
              some (laneVecConst (vsrc ⟨k % 64, Nat.mod_lt k (by decide)⟩))
  | .permlane16 x16 =>
      match vidx?, vidx2? with
      | some vs0, some vs1 =>
          let s0 := (vs0 ⟨0, by decide⟩).toNat
          let s1 := (vs1 ⟨0, by decide⟩).toNat
          some fun l =>
            let ln := l.val
            let row := ln % 16
            let nibble :=
              if row < 8 then (s0 >>> (4 * row)) &&& 0xF
              else (s1 >>> (4 * (row - 8))) &&& 0xF
            let halfBase := (ln &&& 48) ^^^ (if x16 then 16 else 0)
            let srcLane := halfBase + nibble
            vsrc ⟨srcLane % 64, Nat.mod_lt srcLane (by decide)⟩
      | _, _ => none

/-- Array-backed 64-lane wave-level shuffle semantics (exact parity with `evalAmdShuffle`). -/
def evalAmdShuffleArr (op : AmdShuffleOp) (vsrc : Array UInt32)
    (vidx? : Option (Array UInt32)) (vidx2? : Option (Array UInt32) := none) : Option (Array UInt32) :=
  if vsrc.size < 64 then none
  else match op with
  | .dsSwizzle imm =>
      some ((Array.range 64).map fun ln =>
        let srcLane :=
          if (imm &&& 0x8000) != 0 then
            (ln &&& 60) ||| ((imm >>> (2 * (ln % 4))) &&& 3)
          else
            let andM := imm &&& 0x1F
            let orM  := (imm >>> 5) &&& 0x1F
            let xorM := (imm >>> 10) &&& 0x1F
            (ln &&& 32) ||| ((((ln % 32) &&& andM) ||| orM) ^^^ xorM)
        vsrc[srcLane % 64]!)
  | .dsBpermute off =>
      match vidx? with
      | none => none
      | some vi =>
          if vi.size < 64 then none
          else some ((Array.range 64).map fun ln =>
            let srcLane := (vi[ln]!.toNat + off) / 4 % 64
            vsrc[srcLane]!)
  | .readlane laneIdx? =>
      match laneIdx? with
      | some k => some (Array.replicate 64 vsrc[k % 64]!)
      | none =>
          match vidx? with
          | none => none
          | some vi =>
              if vi.size == 0 then none
              else some (Array.replicate 64 vsrc[vi[0]!.toNat % 64]!)
  | .permlane16 x16 =>
      match vidx?, vidx2? with
      | some vs0, some vs1 =>
          if vs0.size == 0 || vs1.size == 0 then none
          else
            let s0 := vs0[0]!.toNat
            let s1 := vs1[0]!.toNat
            some ((Array.range 64).map fun ln =>
              let row := ln % 16
              let nibble :=
                if row < 8 then (s0 >>> (4 * row)) &&& 0xF
                else (s1 >>> (4 * (row - 8))) &&& 0xF
              let halfBase := (ln &&& 48) ^^^ (if x16 then 16 else 0)
              vsrc[(halfBase + nibble) % 64]!)
      | _, _ => none

@[inline] def evalCmpLane (op : AmdCmpOp) (signed : Bool) (a b : UInt32) : Bool :=
  if signed then
    let sa : Int := if a.toNat ≥ 0x80000000 then Int.ofNat a.toNat - 0x100000000 else Int.ofNat a.toNat
    let sb : Int := if b.toNat ≥ 0x80000000 then Int.ofNat b.toNat - 0x100000000 else Int.ofNat b.toNat
    match op with
    | .eq => sa == sb | .ne => sa != sb | .lt => sa < sb
    | .le => sa ≤ sb  | .gt => sa > sb  | .ge => sa ≥ sb
  else
    match op with
    | .eq => a == b | .ne => a != b | .lt => a < b
    | .le => a ≤ b  | .gt => a > b  | .ge => a ≥ b

def evalCmpMask64 (op : AmdCmpOp) (signed : Bool) (a b : LaneVec64) : Nat :=
  (List.finRange 64).foldl (fun acc l =>
    if evalCmpLane op signed (a l) (b l) then acc ||| (1 <<< l.val) else acc) 0

/-- Exact CDNA4 (`gfx950` / MI350X / MI355X) `v_permlane16_swap_b32` / `v_permlane32_swap_b32`
    bidirectional lane-swap semantics between `vdst` and `vsrc0`. -/
def evalPermlaneSwap (is32 : Bool) (vd vs : LaneVec64) : LaneVec64 × LaneVec64 :=
  if is32 then
    (fun l => if h : l.val ≥ 32 then vs ⟨l.val - 32, by omega⟩ else vd l,
     fun l => if h : l.val < 32 then vd ⟨l.val + 32, by omega⟩ else vs l)
  else
    (fun l => if h : (l.val / 16) % 2 = 1 then vs ⟨l.val - 16, by omega⟩ else vd l,
     fun l => if h : (l.val / 16) % 2 = 0 then vd ⟨l.val + 16, by omega⟩ else vs l)

private def evalPermlaneSwapArr (is32 : Bool) (vd vs : Array UInt32) : Array UInt32 × Array UInt32 :=
  if is32 then
    ((Array.range 64).map (fun i => if i ≥ 32 then vs[i - 32]! else vd[i]!),
     (Array.range 64).map (fun i => if i < 32 then vd[i + 32]! else vs[i]!))
  else
    ((Array.range 64).map (fun i => if (i / 16) % 2 == 1 then vs[i - 16]! else vd[i]!),
     (Array.range 64).map (fun i => if (i / 16) % 2 == 0 then vd[i + 16]! else vs[i]!))

/-- Single-step 64-lane operational semantics for one AMDGPU instruction. -/

def stepAmdInstr (st : AmdWaveState) (ins : AmdInstr) : AmdWaveState :=
  match ins with
  | .label _ | .branch _ | .mfma | .bufferLoadLds | .nop => st
  | .scratch isLoad dstInv? =>
      if isLoad then match dstInv? with | some rng => st.invRange rng | none => st
      else st
  | .mbcntLo dst =>
      st.setReg dst (some fun l => UInt32.ofNat (min l.val 32))
  | .mbcntHi dst src2 =>
      match st.evalOperand src2 with
      | some v2 => st.setReg dst (some fun l => v2 l + UInt32.ofNat (l.val - 32))
      | none    => st.setReg dst (some laneVecId)
  | .mov dst src =>
      st.setReg dst (st.evalOperand src)
  | .readfirstlane dst src =>
      match st.evalOperand src with
      | some v => st.setReg dst (some (laneVecConst (v ⟨0, by decide⟩)))
      | none   => st.setReg dst none
  | .laneShuffle op dst src idx idx2 =>
      match st.evalOperand src with
      | some vs =>
          st.setReg dst (evalAmdShuffle op vs (st.evalOperand idx) (st.evalOperand idx2))
      | none => st.setReg dst none
  | .permlaneSwap is32 dst src =>
      match st.evalOperand (.reg dst), st.evalOperand (.reg src) with
      | some vd, some vs =>
          let (vd', vs') := evalPermlaneSwap is32 vd vs
          (st.setReg dst (some vd')).setReg src (some vs')
      | _, _ => (st.setReg dst none).setReg src none
  | .binOp op dst a b =>
      match st.evalOperand a, st.evalOperand b with
      | some va, some vb => st.setReg dst (some fun l => evalAmdBinOp op (va l) (vb l))
      | _, _             => st.setReg dst none
  | .triOp op dst a b c =>
      match st.evalOperand a, st.evalOperand b, st.evalOperand c with
      | some va, some vb, some vc =>
          st.setReg dst (some fun l => evalAmdTriOp op (va l) (vb l) (vc l))
      | _, _, _ => st.setReg dst none
  | .cmp isCmpx op signed dstMask a b =>
      match st.evalOperand a, st.evalOperand b with
      | some va, some vb =>
          let m := evalCmpMask64 op signed va vb
          if isCmpx then
            let st1 := { st with execMask := st.execMask &&& m }
            if dstMask != "exec" then { st1 with sgprMasks := alistSet st1.sgprMasks dstMask m } else st1
          else
            { st with sgprMasks := alistSet st.sgprMasks dstMask m }
      | _, _ =>
          if dstMask != "exec" then { st with sgprMasks := alistErase st.sgprMasks dstMask } else st
  | .movMask64 dst src =>
      let d := dst.trimAscii.toString
      let s := src.trimAscii.toString
      if s == "exec" then
        { st with
          savedExec := alistSet st.savedExec d st.execMask
          sgprMasks := alistSet st.sgprMasks d st.execMask }
      else if d == "exec" then
        let newE := (st.lookupMask64 s).getD fullWaveMask64
        { st with execMask := newE }
      else
        match st.lookupMask64 s with
        | some m => { st with sgprMasks := alistSet st.sgprMasks d m }
        | none   => { st with sgprMasks := alistErase st.sgprMasks d }
  | .movExecHalf isHi val =>
      let lo32 := st.execMask &&& 0xFFFFFFFF
      let hi32 := (st.execMask >>> 32) &&& 0xFFFFFFFF
      let newE := if isHi then lo32 ||| (val.toNat <<< 32) else val.toNat ||| (hi32 <<< 32)
      { st with execMask := newE }
  | .saveExecAnd saveDst predSrc =>
      let sd := saveDst.trimAscii.toString
      let st1 := { st with
        savedExec := alistSet st.savedExec sd st.execMask
        sgprMasks := alistSet st.sgprMasks sd st.execMask }
      match st1.lookupMask64 predSrc with
      | some pm => { st1 with execMask := st1.execMask &&& pm }
      | none    => st1
  | .notMask64 dst src =>
      let d := dst.trimAscii.toString
      match st.lookupMask64 src with
      | some v0 =>
          let res := (fullWaveMask64 ^^^ (v0 &&& fullWaveMask64))
          if d == "exec" then { st with execMask := res }
          else { st with sgprMasks := alistSet st.sgprMasks d res }
      | none =>
          if d != "exec" then { st with sgprMasks := alistErase st.sgprMasks d } else st
  | .maskBinOp op dst a b =>
      let d := dst.trimAscii.toString
      match st.lookupMask64 a, st.lookupMask64 b with
      | some v0, some v1 =>
          let res := match op with
            | .band   => (v0 &&& v1) &&& fullWaveMask64
            | .bor    => (v0 ||| v1) &&& fullWaveMask64
            | .bxor   => (v0 ^^^ v1) &&& fullWaveMask64
            | .bandn2 => (v0 &&& (fullWaveMask64 ^^^ (v1 &&& fullWaveMask64))) &&& fullWaveMask64
          if d == "exec" then { st with execMask := res }
          else { st with sgprMasks := alistSet st.sgprMasks d res }
      | _, _ =>
          if d == "exec" && op == .bor then
            let e1 := match alistGet st.savedExec a.trimAscii.toString with | some m => st.execMask ||| m | none => st.execMask
            let e2 := match alistGet st.savedExec b.trimAscii.toString with | some m => e1 ||| m | none => e1
            { st with execMask := e2 }
          else if d != "exec" then
            { st with sgprMasks := alistErase st.sgprMasks d }
          else st
  | .dsMem _ _ kind _ _ dstInv? =>
      match kind, dstInv? with
      | .load, some rng | .atomic, some rng => st.invRange rng
      | _, _ => st
  | .globalMem _ _ isStore _ _ dstInv? =>
      if !isStore then match dstInv? with | some rng => st.invRange rng | none => st
      else st
  | .invalidate rng => st.invRange rng

/-! ### 3. Mechanized Soundness Theorems (Verified Operational Semantics → `MaskedAmdLdsConflictFree`) -/

/-- Exact byte address function for an LDS instruction site with immediate offset `off`. -/
@[inline] def amdSiteAddrFn (va : LaneVec64) (off : Nat) : Fin 64 → Nat :=
  fun l => ((va l).toNat + off) % (2 ^ 32)

/-- Verified site-level bank-conflict check directly backed by `checkMaskedAmdLdsConflictFree`. -/
def checkAmdSiteBcf (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (va : LaneVec64) (off : Nat) : Bool :=
  checkMaskedAmdLdsConflictFree arch kind w st.execMask (amdSiteAddrFn va off)

/-- **Soundness & Completeness of `checkAmdSiteBcf`:**
    A `true` verdict from the ISA site auditor holds iff the 64-lane address vector under the
    machine's current `EXEC` mask satisfies the formal `MaskedAmdLdsConflictFree` specification. -/
theorem checkAmdSiteBcf_eq_true_iff (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (va : LaneVec64) (off : Nat) :
    checkAmdSiteBcf arch kind w st va off = true ↔
      MaskedAmdLdsConflictFree arch kind w st.execMask (amdSiteAddrFn va off) :=
  checkMaskedAmdLdsConflictFree_eq_true_iff arch kind w st.execMask (amdSiteAddrFn va off)

/-- **Fast-Checker Equivalence for AMDGPU Sites:**
    The `O(lanes × words)` runtime `fastMaskedAmdLdsStats` used by `auditAmdKernelLines` agrees
    bit-for-bit with `checkAmdSiteBcf` (and thus with `MaskedAmdLdsConflictFree`). -/
theorem checkAmdSiteBcf_eq_fastStats (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (va : LaneVec64) (off : Nat) :
    checkAmdSiteBcf arch kind w st va off =
      (fastMaskedAmdLdsStats arch kind w st.execMask (amdSiteAddrFn va off)).1 := by
  apply Bool.eq_iff_iff.mpr
  rw [checkAmdSiteBcf_eq_true_iff, fastMaskedAmdLdsStats_bcf_iff]

/-- **Monotonicity of `s_and_saveexec_b64`:**
    Executing `s_and_saveexec_b64` never activates a previously inactive lane. -/
theorem saveExecAnd_exec_subset (st : AmdWaveState) (saveDst predSrc : String) (l : Fin 64) :
    laneActive64 (stepAmdInstr st (.saveExecAnd saveDst predSrc)).execMask l = true →
    laneActive64 st.execMask l = true := by
  intro h
  unfold stepAmdInstr at h
  dsimp only at h
  cases hlk : (AmdWaveState.lookupMask64
      { vregs := st.vregs, sregs := st.sregs, execMask := st.execMask,
        savedExec := alistSet st.savedExec saveDst.trimAscii.toString st.execMask,
        sgprMasks := alistSet st.sgprMasks saveDst.trimAscii.toString st.execMask } predSrc) with
  | none =>
      rw [hlk] at h
      exact h
  | some pm =>
      rw [hlk] at h
      unfold laneActive64 at h ⊢
      rw [Nat.testBit_and, Bool.and_eq_true] at h
      exact h.1

/-- **Branch Preservation Theorem:**
    Any LDS access that is conflict-free under `st.execMask` remains provably conflict-free
    after narrowing `EXEC` via `s_and_saveexec_b64`. -/
theorem saveExecAnd_preserves_bcf (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (saveDst predSrc : String) (addr : Fin 64 → Nat)
    (hbcf : MaskedAmdLdsConflictFree arch kind w st.execMask addr) :
    MaskedAmdLdsConflictFree arch kind w (stepAmdInstr st (.saveExecAnd saveDst predSrc)).execMask addr :=
  maskedAmdLdsConflictFree_mono arch kind w _ st.execMask addr
    (fun l hl => saveExecAnd_exec_subset st saveDst predSrc l hl) hbcf

/-- **Single-Lane Guard Theorem (`if (lane == c)`):**
    Whenever `EXEC` has been restricted to a single lane `1 <<< c` (e.g., via `v_cmp_eq_u32`
    + `s_and_saveexec_b64`), any subsequent `ds_read` or `ds_write` is provably
    bank-conflict-free under `checkAmdSiteBcf`. -/
theorem singleLane_exec_site_bcf (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (c : Fin 64) (va : LaneVec64) (off : Nat)
    (hexec : st.execMask = 1 <<< c.val) :
    checkAmdSiteBcf arch kind w st va off = true := by
  rw [checkAmdSiteBcf_eq_true_iff, hexec]
  exact maskedAmdLdsConflictFree_single_lane arch kind w c (amdSiteAddrFn va off)

/-- Verified site-level bank-conflict check for dual-offset `ds_read2*`/`ds_write2*`. -/
def checkAmdDualSiteBcf (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (va : LaneVec64) (off0 off1 : Nat) : Bool :=
  (fastMaskedAmdDualLdsStats arch kind w st.execMask (amdSiteAddrFn va off0) (amdSiteAddrFn va off1)).1

theorem checkAmdDualSiteBcf_eq_true_iff (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (st : AmdWaveState) (va : LaneVec64) (off0 off1 : Nat) :
    checkAmdDualSiteBcf arch kind w st va off0 off1 = true ↔
      MaskedAmdDualLdsConflictFree arch kind w st.execMask (amdSiteAddrFn va off0) (amdSiteAddrFn va off1) :=
  fastMaskedAmdDualLdsStats_bcf_iff arch kind w st.execMask (amdSiteAddrFn va off0) (amdSiteAddrFn va off1)

/-- **Whole-Program Soundness Spec (`AllSlicedSitesBcf`):**
    Inductively asserts that every sliced `dsMem` instruction reached during symbolic/concrete
    execution of `prog` from state `st` satisfies `MaskedAmdLdsConflictFree` (for single-offset
    `ds_read`/`ds_write`) or `MaskedAmdDualLdsConflictFree` (for dual-offset `ds_read2`/`ds_write2`). -/
def AllSlicedSitesBcf (arch : AmdGpuArch) : AmdWaveState → List AmdInstr → Prop
  | _, [] => True
  | st, ins :: rest =>
      (match ins with
       | .dsMem _ w kind addrOp offs _ =>
           match st.evalOperand addrOp with
           | some va =>
               match offs with
               | [o0, o1] => MaskedAmdDualLdsConflictFree arch kind w st.execMask
                               (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)
               | _ => ∀ off ∈ offs, MaskedAmdLdsConflictFree arch kind w st.execMask (amdSiteAddrFn va off)
           | none => True
       | _ => True) ∧
      AllSlicedSitesBcf arch (stepAmdInstr st ins) rest

/-- Executable whole-program checker corresponding directly to `AllSlicedSitesBcf`. -/
def checkAllSlicedSitesBcf (arch : AmdGpuArch) : AmdWaveState → List AmdInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .dsMem _ w kind addrOp offs _ =>
            match st.evalOperand addrOp with
            | some va =>
                match offs with
                | [o0, o1] => checkAmdDualSiteBcf arch kind w st va o0 o1
                | _ => offs.all fun off => checkAmdSiteBcf arch kind w st va off
            | none => true
        | _ => true
      okHere && checkAllSlicedSitesBcf arch (stepAmdInstr st ins) rest

/-- **End-to-End Whole-Program Soundness & Completeness Theorem:**
    `checkAllSlicedSitesBcf arch st prog = true` iff EVERY sliced LDS load/store site in `prog`
    provably satisfies `MaskedAmdLdsConflictFree` (or `MaskedAmdDualLdsConflictFree` for dual-offset
    `ds_read2*`/`ds_write2*`) under the exact 64-lane AMDGPU semantics. -/
theorem checkAllSlicedSitesBcf_eq_true_iff (arch : AmdGpuArch) (st : AmdWaveState)
    (prog : List AmdInstr) :
    checkAllSlicedSitesBcf arch st prog = true ↔ AllSlicedSitesBcf arch st prog := by
  induction prog generalizing st with
  | nil => simp [checkAllSlicedSitesBcf, AllSlicedSitesBcf]
  | cons ins rest ih =>
      simp only [checkAllSlicedSitesBcf, AllSlicedSitesBcf, Bool.and_eq_true]
      rw [ih (stepAmdInstr st ins)]
      apply and_congr_left
      intro _
      cases ins with
      | dsMem op w kind addrOp offs dstInv? =>
          cases h : st.evalOperand addrOp with
          | none => simp [h]
          | some va =>
              simp only [h]
              match offs with
              | [o0, o1] =>
                  exact checkAmdDualSiteBcf_eq_true_iff arch kind w st va o0 o1
              | [] =>
                  simp
              | [o0] =>
                  simp only [List.all_cons, List.all_nil, Bool.and_true, List.mem_singleton, forall_eq]
                  exact checkAmdSiteBcf_eq_true_iff arch kind w st va o0
              | o0 :: o1 :: o2 :: tail =>
                  simp only [List.all_eq_true]
                  constructor
                  · intro hall off hoff
                    exact (checkAmdSiteBcf_eq_true_iff arch kind w st va off).mp (hall off hoff)
                  · intro hall off hoff
                    exact (checkAmdSiteBcf_eq_true_iff arch kind w st va off).mpr (hall off hoff)
      | _ => simp

/-! ### 4. Native Compiled AMDGPU Assembly / Disassembly Parser & Fast Auditor -/

@[inline] private def isHexByte (b : UInt8) : Bool :=
  ('0'.toUInt8 ≤ b && b ≤ '9'.toUInt8) ||
  ('a'.toUInt8 ≤ b && b ≤ 'f'.toUInt8) ||
  ('A'.toUInt8 ≤ b && b ≤ 'F'.toUInt8)

private def stripCommentsAndObjdump (line : String) : String := Id.run do
  let n := line.utf8ByteSize
  let mut hi := n
  let mut i := 0
  while i < n do
    let b := fastByteAt line i
    if b == ';'.toUInt8 then
      hi := i
      break
    if b == '/'.toUInt8 && i + 1 < n && fastByteAt line (i + 1) == '/'.toUInt8 then
      hi := i
      break
    i := i + 1
  -- Trim [0, hi)
  let mut lo := 0
  while lo < hi && isAsciiWs (fastByteAt line lo) do
    lo := lo + 1
  while hi > lo && isAsciiWs (fastByteAt line (hi - 1)) do
    hi := hi - 1
  if lo ≥ hi then return ""
  -- Strip `llvm-objdump` hex address prefix like `00001234: ...`
  let mut j := lo
  let mut allHex := true
  while j < hi do
    let b := fastByteAt line j
    if b == ':'.toUInt8 then
      if j > lo && allHex && j + 1 < hi && fastByteAt line (j + 1) == ' '.toUInt8 then
        return fastTrimSlice line (j + 1) hi
      break
    if !isHexByte b then
      allHex := false
      break
    j := j + 1
  return fastSlice line lo hi

private def splitOperands (s : String) : List String := Id.run do
  let n := s.utf8ByteSize
  let mut depth : Nat := 0
  let mut start : Nat := 0
  let mut out : Array String := #[]
  for i in [0:n] do
    let b := fastByteAt s i
    if b == '['.toUInt8 || b == '('.toUInt8 then
      depth := depth + 1
    else if b == ']'.toUInt8 || b == ')'.toUInt8 then
      depth := depth - 1
    else if b == ','.toUInt8 && depth == 0 then
      let tok := fastTrimSlice s start i
      if !tok.isEmpty then out := out.push tok
      start := i + 1
  let last := fastTrimSlice s start n
  if !last.isEmpty then out := out.push last
  return out.toList

private def stripEncSuffix (op : String) : String :=
  if op.endsWith "_e32" then (op.dropEnd 4).toString
  else if op.endsWith "_e64" then (op.dropEnd 4).toString
  else if op.endsWith "_sdwa" then (op.dropEnd 5).toString
  else if op.endsWith "_dpp" then (op.dropEnd 4).toString
  else op

private def parseUInt32Lit? (s : String) : Option UInt32 :=
  let t := trimStr s
  if t.isEmpty then none
  else if t.startsWith "-" then
    (parseNatHexOrDec? (t.drop 1).toString).map (fun n => UInt32.ofNat ((0x100000000 - (n % 0x100000000)) % 0x100000000))
  else if t.startsWith "+" then
    (parseNatHexOrDec? (t.drop 1).toString).map UInt32.ofNat
  else
    (parseNatHexOrDec? t).map UInt32.ofNat

private def parseRegRange? (tok : String) : Option AmdRegRange :=
  let t := trimStr tok
  if t.startsWith "v[" && t.endsWith "]" then
    let inner := ((t.drop 2).dropEnd 1).toString
    match inner.splitOn ":" with
    | [loS, hiS] =>
        match loS.toNat?, hiS.toNat? with
        | some lo, some hi => some { kind := .vgpr, lo := lo, hi := hi }
        | _, _ => none
    | _ => none
  else if t.startsWith "s[" && t.endsWith "]" then
    let inner := ((t.drop 2).dropEnd 1).toString
    match inner.splitOn ":" with
    | [loS, hiS] =>
        match loS.toNat?, hiS.toNat? with
        | some lo, some hi => some { kind := .sgpr, lo := lo, hi := hi }
        | _, _ => none
    | _ => none
  else if t.startsWith "v" then
    match (t.drop 1).toString.toNat? with
    | some n => some { kind := .vgpr, lo := n, hi := n }
    | none => none
  else if t.startsWith "s" then
    match (t.drop 1).toString.toNat? with
    | some n => some { kind := .sgpr, lo := n, hi := n }
    | none => none
  else none

private def parseRegBase? (tok : String) : Option AmdReg :=
  (parseRegRange? tok).map (fun r => { kind := r.kind, idx := r.lo })

private def parseOperand (tok : String) : AmdOperand :=
  let t := trimStr tok
  if t == "exec_lo" || t == "exec_hi" then .execHalf
  else match parseUInt32Lit? t with
  | some v => .lit v
  | none =>
      match parseRegBase? t with
      | some r => .reg r
      | none => .unknown

private def isDsTransposeOp (op : String) : Bool :=
  let s := op.toLower
  hasSubstr s "read_tr" || hasSubstr s "load_tr" || hasSubstr s "_tr_b" || hasSubstr s "_tr_"

def isDsAtomicOp (op : String) : Bool :=
  let s := op.toLower
  s.startsWith "ds_add_" || s.startsWith "ds_sub_" || s.startsWith "ds_rsub_" ||
  s.startsWith "ds_inc_" || s.startsWith "ds_dec_" || s.startsWith "ds_min_" ||
  s.startsWith "ds_max_" || s.startsWith "ds_and_" || s.startsWith "ds_or_" ||
  s.startsWith "ds_xor_" || s.startsWith "ds_mskor_" || s.startsWith "ds_cmpswap_" ||
  s.startsWith "ds_wrxchg_" || s.startsWith "ds_condxchg" || s.startsWith "ds_pk_add_" ||
  s.startsWith "ds_add_f" || s.startsWith "ds_add_rtn" || s.startsWith "ds_sub_rtn" ||
  s.startsWith "ds_min_rtn" || s.startsWith "ds_max_rtn" || s.startsWith "ds_and_rtn" ||
  s.startsWith "ds_or_rtn" || s.startsWith "ds_xor_rtn" || s.startsWith "ds_cmpswap_rtn" ||
  s.startsWith "ds_wrxchg_rtn" || s.startsWith "ds_inc_rtn" || s.startsWith "ds_dec_rtn"

def dsAtomicWidthOf (op : String) : AmdLdsWidth :=
  let s := op.toLower
  if hasSubstr s "b64" || hasSubstr s "u64" || hasSubstr s "i64" || hasSubstr s "f64" then
    .b64
  else if hasSubstr s "pk_" || hasSubstr s "x2" then
    .b32
  else if hasSubstr s "b16" || hasSubstr s "u16" || hasSubstr s "i16" ||
          hasSubstr s "f16" || hasSubstr s "bf16" then
    .b16
  else
    .b32

private def dsWidthOf? (op : String) : Option AmdLdsWidth :=
  let s := op.toLower
  if hasSubstr s "tr16_b64" || hasSubstr s "tr8_b64" || hasSubstr s "tr4_b64" ||
     hasSubstr s "b64_tr_b16" || hasSubstr s "b64_tr_b8" || hasSubstr s "b64_tr_b4" then
    some .b64
  else if hasSubstr s "tr6_b96" || hasSubstr s "b96_tr_b6" then
    some .b96
  else if s.endsWith "_b128" || hasSubstr s "_b128_" then some .b128
  else if s.endsWith "_b96" || hasSubstr s "_b96_" then some .b96
  else if s.endsWith "_b64" || hasSubstr s "_b64_" then some .b64
  else if s.endsWith "_b32" || hasSubstr s "_b32_" then some .b32
  else if s.endsWith "_b16" || s.endsWith "_u16" || s.endsWith "_i16" ||
          hasSubstr s "_b16_" || hasSubstr s "_u16_" || hasSubstr s "_i16_" then some .b16
  else if s.endsWith "_b8" || s.endsWith "_u8" || s.endsWith "_i8" ||
          hasSubstr s "_b8_" || hasSubstr s "_u8_" || hasSubstr s "_i8_" then some .b8
  else none

private def globalAccessBytes (op : String) : Nat :=
  let s := op.toLower
  if hasSubstr s "dwordx4" || hasSubstr s "b128" then 16
  else if hasSubstr s "dwordx3" || hasSubstr s "b96" then 12
  else if hasSubstr s "dwordx2" || hasSubstr s "b64" then 8
  else if hasSubstr s "dword" || hasSubstr s "b32" then 4
  else if hasSubstr s "short" || hasSubstr s "u16" || hasSubstr s "s16" || hasSubstr s "b16" then 2
  else if hasSubstr s "byte" || hasSubstr s "u8" || hasSubstr s "s8" || hasSubstr s "b8" then 1
  else 4

private def stripTrailComma (s : String) : String :=
  let t := trimStr s
  if t.endsWith "," then trimStr (t.dropEnd 1).toString else t

private def extractModifiersAndClean (tail : String) : (Nat × Option Nat × Option Nat × String) :=
  let toks := tail.splitOn " "
  let rec go (ts : List String) (off : Nat) (o0 o1 : Option Nat) (kept : List String) :
      (Nat × Option Nat × Option Nat × String) :=
    match ts with
    | [] => (off, o0, o1, String.intercalate " " kept.reverse)
    | tok :: rest =>
        let t := stripTrailComma tok
        if t.startsWith "offset:" then
          let v := (parseNatHexOrDec? (t.drop 7).toString).getD off
          go rest v o0 o1 kept
        else if t.startsWith "offset0:" then
          go rest off (parseNatHexOrDec? (t.drop 8).toString) o1 kept
        else if t.startsWith "offset1:" then
          go rest off o0 (parseNatHexOrDec? (t.drop 8).toString) kept
        else if t == "gds" || t == "glc" || t == "slc" || t == "dlc" || t == "nt" || t == "sc0" || t == "sc1" then
          go rest off o0 o1 kept
        else
          go rest off o0 o1 (tok :: kept)
  go toks 0 none none []

private def parseCmpHeader? (op : String) : Option (Bool × AmdCmpOp × Bool) :=
  if !(op.startsWith "v_cmp_" || op.startsWith "v_cmpx_") then none
  else
    let isCmpx := op.startsWith "v_cmpx_"
    let rest := if isCmpx then (op.drop 7).toString else (op.drop 6).toString
    match rest.splitOn "_" with
    | [cmpS, tyS] =>
        let cmpOpt : Option AmdCmpOp := match cmpS with
          | "eq" => some .eq | "ne" | "lg" | "neq" => some .ne
          | "lt" => some .lt | "le" => some .le | "gt" => some .gt | "ge" => some .ge
          | _ => none
        let signedOpt : Option Bool := match tyS with
          | "u32" | "u16" => some false
          | "i32" | "i16" => some true
          | _ => none
        match cmpOpt, signedOpt with
        | some c, some sg => some (isCmpx, c, sg)
        | _, _ => none
    | _ => none

@[inline] private def splitFirstWs (s : String) : (String × String) :=
  fastSplitFirstWs s

private def parseSwizzleMacro? (s : String) : Option Nat :=
  let t := trimStr s
  let low := t.toLower
  if !(low.startsWith "swizzle(") then none
  else
    let afterOpen := (t.drop 8).toString
    match afterOpen.splitOn ")" with
    | inner :: _ =>
        let parts := (inner.splitOn ",").map trimStr
        match parts with
        | mode :: args =>
            let m := mode.toLower
            if m == "quad_perm" || m == "qdmode" then
              match args with
              | [p0s, p1s, p2s, p3s] =>
                  match parseNatHexOrDec? p0s, parseNatHexOrDec? p1s,
                        parseNatHexOrDec? p2s, parseNatHexOrDec? p3s with
                  | some p0, some p1, some p2, some p3 =>
                      some (0x8000 ||| (p0 &&& 3) ||| ((p1 &&& 3) <<< 2) |||
                            ((p2 &&& 3) <<< 4) ||| ((p3 &&& 3) <<< 6))
                  | _, _, _, _ => none
              | _ => none
            else if m == "bitmode" then
              match args with
              | [aS, oS, xS] =>
                  match parseNatHexOrDec? aS, parseNatHexOrDec? oS, parseNatHexOrDec? xS with
                  | some am, some om, some xm =>
                      some ((am &&& 0x1F) ||| ((om &&& 0x1F) <<< 5) ||| ((xm &&& 0x1F) <<< 10))
                  | _, _, _ => none
              | _ => none
            else if m == "broadcast" then
              match args with
              | [gS, iS] =>
                  match parseNatHexOrDec? gS, parseNatHexOrDec? iS with
                  | some grp, some idx =>
                      if grp == 2 || grp == 4 || grp == 8 || grp == 16 || grp == 32 then
                        let am := 32 - grp
                        some ((am &&& 0x1F) ||| ((idx &&& 0x1F) <<< 5))
                      else none
                  | _, _ => none
              | _ => none
            else if m == "swap" then
              match args with
              | [gS] =>
                  match parseNatHexOrDec? gS with
                  | some grp =>
                      if grp == 1 || grp == 2 || grp == 4 || grp == 8 || grp == 16 then
                        some (0x1F ||| ((grp &&& 0x1F) <<< 10))
                      else none
                  | none => none
              | _ => none
            else if m == "reverse" then
              match args with
              | [gS] =>
                  match parseNatHexOrDec? gS with
                  | some grp =>
                      if grp == 2 || grp == 4 || grp == 8 || grp == 16 || grp == 32 then
                        some (0x1F ||| (((grp - 1) &&& 0x1F) <<< 10))
                      else none
                  | none => none
              | _ => none
            else none
        | [] => none
    | [] => none

private def parseDsSwizzleOffset? (tail : String) : Option (Nat × String) :=
  match tail.splitOn "offset:" with
  | [regPart] => some (0, regPart)
  | regPart :: rest :: _ =>
      let offRaw := trimStr rest
      if offRaw.toLower.startsWith "swizzle(" then
        (parseSwizzleMacro? offRaw).map (fun imm => (imm, regPart))
      else
        let (tok, _) := splitFirstWs offRaw
        (parseNatHexOrDec? (stripTrailComma tok)).map (fun imm => (imm, regPart))
  | [] => some (0, tail)

/-- Decode one raw AMDGPU assembly line into a typed `AmdInstr`. -/
def parseAmdLine (raw : String) : AmdInstr :=
  let b0 := firstNonWsByte raw
  if b0 == 0 || b0 == 59 || (b0 == 46 && !fastHasSub raw ":") then .nop
  else
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty then .nop
  else if clean.endsWith ":" then
    .label (fastTrimSlice clean 0 (clean.utf8ByteSize - 1))
  else if fastByteAt clean 0 == 46 then .nop
  else
    let (opRaw, opsTail) := splitFirstWs clean
    let op := stripEncSuffix opRaw.toLower
    if op.startsWith "s_branch" || op.startsWith "s_cbranch" then
      let (tgt, _) := splitFirstWs opsTail
      .branch tgt
    else if op.startsWith "v_mfma_" then .mfma
    else if op.startsWith "scratch_load_" || op.startsWith "scratch_store_" then
      let isLd := op.startsWith "scratch_load_"
      let ops := splitOperands opsTail
      let inv? := if isLd then ops.head?.bind parseRegRange? else none
      .scratch isLd inv?
    else if op.startsWith "buffer_load_" then
      let toks := opsTail.splitOn " "
      if toks.any (fun t => let tt := stripTrailComma t; tt == "lds" || tt.endsWith ",lds") then
        .bufferLoadLds
      else
        let ops := splitOperands opsTail
        match ops.head?.bind parseRegRange? with
        | some rng => .invalidate rng
        | none => .nop
    else if op.startsWith "global_load_lds_" then
      .bufferLoadLds
    else if op.startsWith "ds_read" || op.startsWith "ds_write" ||
            op.startsWith "ds_load" || op.startsWith "ds_store" then
      let isStore := op.startsWith "ds_write" || op.startsWith "ds_store"
      let kind : AccessKind := if isStore then .store else .load
      match dsWidthOf? op with
      | none => .nop
      | some w =>
          let (off, o0?, o1?, regPart) := extractModifiersAndClean opsTail
          let ops := splitOperands regPart
          let addrTok? := if isStore then ops.head? else ops[1]?
          let addrOp := match addrTok? with | some t => parseOperand t | none => .unknown
          let dstInv? := if !isStore then ops.head?.bind parseRegRange? else none
          let offs : List Nat :=
            if hasSubstr op "read2" || hasSubstr op "write2" || hasSubstr op "2addr" then
              let scale := w.bytesPerAccess * (if hasSubstr op "st64" then 64 else 1)
              [(o0?.getD 0) * scale, (o1?.getD 0) * scale]
            else [off]
          .dsMem op w kind addrOp offs dstInv?
    else if isDsAtomicOp op then
      let isRtn := hasSubstr op "_rtn" || op.endsWith "_rtn"
      let (off, _, _, regPart) := extractModifiersAndClean opsTail
      let ops := splitOperands regPart
      let dstInv? := if isRtn then ops.head?.bind parseRegRange? else none
      let addrTok? := if isRtn then ops[1]? else ops.head?
      let addrOp := match addrTok? with | some t => parseOperand t | none => .unknown
      .dsMem op (dsAtomicWidthOf op) .atomic addrOp [off] dstInv?
    else if op == "ds_swizzle_b32" then
      match parseDsSwizzleOffset? opsTail with
      | some (imm, regPart) =>
          let ops := splitOperands regPart
          match ops.head?.bind parseRegBase?, ops[1]? with
          | some dst, some srcTok =>
              .laneShuffle (.dsSwizzle imm) dst (parseOperand srcTok) (.lit 0)
          | some dst, none => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          | none, _ => .nop
      | none =>
          let ops := splitOperands opsTail
          match ops.head?.bind parseRegBase? with
          | some dst => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          | none => .nop
    else if op == "ds_bpermute_b32" then
      let (off, _, _, regPart) := extractModifiersAndClean opsTail
      let ops := splitOperands regPart
      match ops.head?.bind parseRegBase?, ops[1]?, ops[2]? with
      | some dst, some addrTok, some srcTok =>
          .laneShuffle (.dsBpermute off) dst (parseOperand srcTok) (parseOperand addrTok)
      | some dst, _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
      | none, _, _ => .nop
    else if op.startsWith "global_load_" || op.startsWith "global_store_" then
      let isStore := op.startsWith "global_store_"
      let eb := globalAccessBytes op
      let (off, _, _, regPart) := extractModifiersAndClean opsTail
      let ops := splitOperands regPart
      let addrTok? := if isStore then ops.head? else ops[1]?
      let addrOp := match addrTok? with | some t => parseOperand t | none => .unknown
      let dstInv? := if !isStore then ops.head?.bind parseRegRange? else none
      .globalMem op eb isStore addrOp off dstInv?
    else match parseCmpHeader? op with
    | some (isCmpx, cmpOp, signed) =>
        let ops := splitOperands opsTail
        match ops with
        | d :: a :: b :: _ => .cmp isCmpx cmpOp signed (trimStr d) (parseOperand a) (parseOperand b)
        | [a, b] =>
            let d := if isCmpx then "exec" else "vcc"
            .cmp isCmpx cmpOp signed d (parseOperand a) (parseOperand b)
        | _ => .nop
    | none =>
      if op == "s_mov_b64" then
        match splitOperands opsTail with
        | d :: s :: _ => .movMask64 d s
        | _ => .nop
      else if op == "s_mov_b32" then
        match splitOperands opsTail with
        | d :: s :: _ =>
            let dt := trimStr d
            if dt == "exec_lo" || dt == "exec_hi" then
              match parseUInt32Lit? s with
              | some v => .movExecHalf (dt == "exec_hi") v
              | none => .nop
            else match parseRegBase? d with
            | some r => .mov r (parseOperand s)
            | none => .nop
        | _ => .nop
      else if op == "s_and_saveexec_b64" then
        match splitOperands opsTail with
        | sd :: pr :: _ => .saveExecAnd sd pr
        | _ => .nop
      else if op == "s_not_b64" then
        match splitOperands opsTail with
        | d :: s :: _ => .notMask64 d s
        | _ => .nop
      else if op == "s_and_b64" || op == "s_or_b64" || op == "s_xor_b64" || op == "s_andn2_b64" then
        let mop : AmdMaskBinOp := match op with
          | "s_and_b64" => .band | "s_or_b64" => .bor | "s_xor_b64" => .bxor | _ => .bandn2
        match splitOperands opsTail with
        | d :: a :: b :: _ => .maskBinOp mop d a b
        | _ => .nop
      else
        let ops := splitOperands opsTail
        if op.startsWith "s_load_" || op.startsWith "s_buffer_load_" then
          match ops.head?.bind parseRegRange? with
          | some rng => .invalidate rng
          | none => .nop
        else match ops.head?.bind parseRegBase? with
        | none => .nop
        | some dst =>
          if op == "v_mbcnt_lo_u32_b32" then .mbcntLo dst
          else if op == "v_mbcnt_hi_u32_b32" then
            .mbcntHi dst (match ops[2]? with | some t => parseOperand t | none => .lit 0)
          else if op == "v_mov_b32" || op == "s_movk_i32" then
            match ops[1]? with | some s => .mov dst (parseOperand s) | none => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else if op == "v_readfirstlane_b32" then
            match ops[1]? with | some s => .readfirstlane dst (parseOperand s) | none => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else if op == "v_readlane_b32" then
            match ops[1]?, ops[2]? with
            | some srcTok, some laneTok =>
                let lt := (splitFirstWs (trimStr laneTok)).1
                match parseUInt32Lit? lt with
                | some k => .laneShuffle (.readlane (some k.toNat)) dst (parseOperand srcTok) (.lit k)
                | none   => .laneShuffle (.readlane none) dst (parseOperand srcTok) (parseOperand lt)
            | _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else if op == "v_permlane16_swap_b32" || op == "v_permlane32_swap_b32" then
            let is32 := op == "v_permlane32_swap_b32"
            match ops[1]? with
            | some srcTok =>
                match parseRegBase? (splitFirstWs (trimStr srcTok)).1 with
                | some srcReg => .permlaneSwap is32 dst srcReg
                | none => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
            | none => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else if op == "v_permlane16_b32" || op == "v_permlanex16_b32" then
            let x16 := op == "v_permlanex16_b32"
            match ops[1]?, ops[2]?, ops[3]? with
            | some srcTok, some sel0Tok, some sel1Tok =>
                let s0 := (splitFirstWs (trimStr sel0Tok)).1
                let s1 := (splitFirstWs (trimStr sel1Tok)).1
                .laneShuffle (.permlane16 x16) dst (parseOperand srcTok) (parseOperand s0) (parseOperand s1)
            | _, _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else if op == "v_addc_co_u32" || op == "v_addc_u32" then
            if ops.length ≥ 5 then
              match ops[2]?, ops[3]?, ops[4]? with
              | some a, some b, some carryTok =>
                  let ct := (splitFirstWs (trimStr carryTok)).1
                  match parseUInt32Lit? ct with
                  | some c => .triOp .addc dst (parseOperand a) (parseOperand b) (.lit (c &&& 1))
                  | none   => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
              | _, _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
            else
              .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
          else
            -- 2-operand ALU (including 4-op carry-out forms)
            let binOpt? : Option AmdBinOp := match op with
              | "v_lshlrev_b32" => some .lshlrev | "s_lshl_b32" => some .lshl
              | "v_lshrrev_b32" => some .lshrrev | "s_lshr_b32" => some .lshr
              | "v_ashrrev_i32" => some .ashrrev | "s_ashr_i32" | "v_ashr_i32" => some .ashr
              | "v_and_b32" | "s_and_b32" => some .band
              | "v_or_b32"  | "s_or_b32"  => some .bor
              | "v_xor_b32" | "s_xor_b32" => some .bxor
              | "v_add_u32" | "v_add_nc_u32" | "v_add_co_u32" | "s_add_u32" | "s_add_i32" => some .add
              | "v_sub_u32" | "v_sub_nc_u32" | "v_sub_co_u32" | "s_sub_u32" | "s_sub_i32" => some .sub
              | "v_subrev_u32" | "v_subrev_nc_u32" | "v_subrev_co_u32" => some .subrev
              | "v_mul_lo_u32" | "v_mul_u32_u24" | "v_mul_i32_i24" | "s_mul_i32" => some .mul
              | "v_min_u32" | "s_min_u32" => some .minU
              | "v_min_i32" | "s_min_i32" => some .minS
              | "v_max_u32" | "s_max_u32" => some .maxU
              | "v_max_i32" | "s_max_i32" => some .maxS
              | "v_mul_hi_u32" | "v_mul_hi_u32_u24" | "s_mul_hi_u32" => some .mulHiU
              | "v_mul_hi_i32" | "v_mul_hi_i32_i24" | "s_mul_hi_i32" => some .mulHiS
              | "v_bcnt_u32_b32" => some .bcnt
              | _ => none
            match binOpt? with
            | some bop =>
                let isCarry4 := (op == "v_add_co_u32" || op == "v_sub_co_u32" || op == "v_subrev_co_u32") && ops.length ≥ 4
                let aTok? := if isCarry4 then ops[2]? else ops[1]?
                let bTok? := if isCarry4 then ops[3]? else ops[2]?
                match aTok?, bTok? with
                | some a, some b => .binOp bop dst (parseOperand a) (parseOperand b)
                | _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
            | none =>
                let unOpt? : Option AmdBinOp := match op with
                  | "v_bfrev_b32" | "s_brev_b32"      => some .bfrev
                  | "v_ffbh_u32"  | "s_flbit_i32_b32" => some .clz
                  | "v_ffbl_b32"  | "s_ff1_i32_b32"   => some .ctz
                  | "v_not_b32"   | "s_not_b32"       => some .bnot
                  | "s_abs_i32"                       => some .absS
                  | "s_bcnt1_i32_b32"                 => some .bcnt
                  | _ => none
                match unOpt? with
                | some uop =>
                    match ops[1]? with
                    | some s => .binOp uop dst (parseOperand s) (.lit 0)
                    | none   => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
                | none =>
                    let triOpt? : Option AmdTriOp := match op with
                      | "v_lshl_add_u32" => some .lshlAdd | "v_add_lshl_u32" => some .addLshl
                      | "v_lshl_or_b32"  => some .lshlOr  | "v_and_or_b32"   => some .andOr
                      | "v_or3_b32"      => some .or3     | "v_add3_u32"     => some .add3
                      | "v_mad_u32_u24" | "v_mad_i32_i24" => some .mad
                      | "v_bfi_b32"      => some .bfi     | "v_bfe_u32"      => some .bfe
                      | "v_alignbit_b32" => some .alignbit
                      | "v_perm_b32"     => some .perm
                      | "v_med3_u32"     => some .med3U   | "v_med3_i32"     => some .med3S
                      | _ => none
                    match triOpt? with
                    | some top =>
                        match ops[1]?, ops[2]?, ops[3]? with
                        | some a, some b, some c => .triOp top dst (parseOperand a) (parseOperand b) (parseOperand c)
                        | _, _, _ => .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
                    | none =>
                        if (op.startsWith "v_" || op.startsWith "s_") &&
                           !(op.startsWith "s_cmp" || op.startsWith "v_cmp" || op.startsWith "s_waitcnt" ||
                             op.startsWith "s_barrier" || op.startsWith "s_endpgm" || op.startsWith "s_nop") then
                          .invalidate ⟨dst.kind, dst.idx, dst.idx⟩
                        else .nop

/-! ### 5. Fast Array-Backed Runtime Executor & Module Auditor -/

structure AmdSiteResult where
  pc                    : Nat
  opcode                : String
  width                 : AmdLdsWidth
  isStore               : Bool
  accessBytes           : Nat
  offset                : Nat
  maxWay                : Nat
  excessWavefronts      : Nat
  bankConflictFree      : Bool
  aligned               : Bool
  activeMask            : Nat
  activeLanes           : Nat
  inLoop                : Bool
  sampleAddrs           : Array Nat := #[]
  offset1               : Option Nat := none
  sampleAddrs1          : Array Nat := #[]
  sourceFile            : Option String := none
  sourceLine            : Option Nat := none
  loopDepth             : Nat := 0
  impactTier            : String := "clean"
  priorityScore         : Nat := 0
  boundsOk              : Bool := true
  boundsViolationMaxEnd : Option Nat := none
  uninitRead            : Bool := false
  isDirectLds           : Bool := false
  isTranspose           : Bool := false
  writeCollision        : Bool := false
  ivStrides             : List Nat := []
  stageMod              : Option Nat := none
  kind                  : AccessKind := .load
  hasAlignedBase        : Bool := false
  deriving Repr

structure AmdGlobalSiteResult where
  pc                   : Nat
  opcode               : String
  accessBytes          : Nat
  distinctCacheLines64 : Nat
  idealCacheLines64    : Nat
  coalesced            : Bool
  deriving Repr

structure AmdKernelMeta where
  lds        : Nat := 0
  scratch    : Nat := 0
  vgpr       : Nat := 0
  sgpr       : Nat := 0
  vgprSpills : Nat := 0
  sgprSpills : Nat := 0
  deriving Repr

def AmdKernelMeta.ldsBytes (m : AmdKernelMeta) : Nat := m.lds

structure AmdParamSiteResult where
  pc               : Nat
  opcode           : String
  width            : AmdLdsWidth
  isStore          : Bool
  offset           : Nat
  activeMask       : Nat
  activeLanes      : Nat
  inLoop           : Bool
  paramName        : String
  modulus          : Nat
  alignStep        : Nat
  verdict          : ParamVerdict
  precondition     : String
  goodResidues     : List Nat
  badResidues      : List Nat
  worstWay         : Nat
  worstWitness     : Option Nat
  sourceFile       : Option String := none
  sourceLine       : Option Nat := none
  kind              : AccessKind := .load
  sampleGoodAddrs?  : Option (Nat × Array Nat) := none
  affineColBase?    : Option (Nat × Nat) := none
  periodicityProved : Bool := true
  param2Name        : Option String := none
  deriving Repr

structure AmdKernelResult where
  name                 : String
  arch                 : AmdGpuArch
  isaLines             : Nat
  staticLdsBytes       : Nat
  scratchBytes         : Nat
  vgprCount            : Nat
  sgprCount            : Nat
  dsReadOps            : Nat
  dsWriteOps           : Nat
  dsTransposeOps       : Nat
  globalMemOps         : Nat
  bufferLdsOps         : Nat
  mfmaOps              : Nat
  scratchOps           : Nat
  ldsSitesTotal        : Nat
  ldsSitesSliced       : Nat
  ldsSitesBcf          : Nat
  ldsSitesConf         : Nat
  ldsSitesHotConf      : Nat
  ldsSitesMisaligned   : Nat
  maskedSites          : Nat
  sites                : Array AmdSiteResult
  globalSites          : Array AmdGlobalSiteResult
  errors               : Array String
  warnings             : Array String
  ldsBoundsViolations  : Nat := 0
  ldsUninitReads       : Nat := 0
  directLdsSitesTotal  : Nat := 0
  directLdsSitesSliced : Nat := 0
  certAstOps           : Array String := #[]
  certAstHasBcfSite    : Bool := false
  certAstEligible      : Bool := false
  dsAtomicOps          : Nat := 0
  unmodeledLdsOps      : Nat := 0
  assumptions          : Array String := #[]
  constAssumptions     : List (String × Nat) := []
  alignedAssumptions   : List (String × Nat) := []
  parametricSites      : Array AmdParamSiteResult := #[]
  deriving Repr

private def popcount64 (m : Nat) : Nat := Id.run do
  let mut c := 0
  for i in [0:64] do
    if m.testBit i then c := c + 1
  return c

private def stripInlineComment (s : String) : String := Id.run do
  let n := s.utf8ByteSize
  let mut hi := n
  let mut i := 0
  while i < n do
    let b := fastByteAt s i
    if b == ';'.toUInt8 || b == '#'.toUInt8 then
      hi := i
      break
    if b == '/'.toUInt8 && i + 1 < n && fastByteAt s (i + 1) == '/'.toUInt8 then
      hi := i
      break
    i := i + 1
  return fastTrimSlice s 0 hi

private def isUniform64 (arr : Array UInt32) : Bool := Id.run do
  if arr.size == 0 then return true
  let v0 := arr[0]!
  for i in [1:arr.size] do
    if arr[i]! != v0 then return false
  return true

private inductive AmdSymExpr where
  | const (v : Nat)
  | lane (waveOff : Nat)
  | concrete (vals : Array UInt32)
  | param (name : String)
  | bin (op : AmdBinOp) (a b : AmdSymExpr)
  | tri (op : AmdTriOp) (a b c : AmdSymExpr)
  deriving Repr, BEq

private def AmdSymExpr.usesParam : AmdSymExpr → Bool
  | .const _ | .lane _ | .concrete _ => false
  | .param _ => true
  | .bin _ a b => a.usesParam || b.usesParam
  | .tri _ a b c => a.usesParam || b.usesParam || c.usesParam

private def AmdSymExpr.paramPeriodicity : AmdSymExpr → Bool × Bool
  | .const _ | .lane _ | .concrete _ => (false, true)
  | .param _ => (true, true)
  | .bin op a b =>
      let (ua, pa) := a.paramPeriodicity
      let (ub, pb) := b.paramPeriodicity
      let u := ua || ub
      if !u then (false, true)
      else
        let p := match op with
          | .add | .sub | .subrev | .mul | .band | .bor | .bxor => pa && pb
          | .lshl => pa && !ub
          | .lshlrev => pb && !ua
          | .bnot => pa
          | .lshr | .lshrrev | .ashr | .ashrrev | .minU | .minS | .maxU | .maxS
          | .mulHiU | .mulHiS | .bcnt | .bfrev | .clz | .ctz | .absS => false
        (true, p)
  | .tri op a b c =>
      let (ua, pa) := a.paramPeriodicity
      let (ub, pb) := b.paramPeriodicity
      let (uc, pc) := c.paramPeriodicity
      let u := ua || ub || uc
      if !u then (false, true)
      else
        let p := match op with
          | .lshlAdd | .lshlOr => pa && !ub && pc
          | .addLshl => pa && pb && !uc
          | .andOr | .or3 | .add3 | .mad | .addc => pa && pb && pc
          | .bfi | .bfe | .alignbit | .perm | .med3U | .med3S => false
        (true, p)

private def AmdSymExpr.isPeriodicMod256 (e : AmdSymExpr) : Bool :=
  e.paramPeriodicity.2

private def amdPow2Factor256 (c : Nat) : Nat :=
  if c == 0 then 256
  else if c % 256 == 0 then 256
  else if c % 128 == 0 then 128
  else if c % 64 == 0 then 64
  else if c % 32 == 0 then 32
  else if c % 16 == 0 then 16
  else if c % 8 == 0 then 8
  else if c % 4 == 0 then 4
  else if c % 2 == 0 then 2
  else 1

private def AmdSymExpr.constVal? : AmdSymExpr → Option Nat
  | .const v => some v
  | .concrete arr =>
      if arr.size > 0 && isUniform64 arr then some arr[0]!.toNat else none
  | _ => none

private def AmdSymExpr.paramMulPow2 (pv : String) : AmdSymExpr → Nat
  | .const _ | .lane _ | .concrete _ => 256
  | .param nm => if nm == pv then 1 else 256
  | .bin op a b =>
      match op with
      | .add | .sub | .subrev | .band | .bor | .bxor => min (a.paramMulPow2 pv) (b.paramMulPow2 pv)
      | .mul =>
          match a.constVal?, b.constVal? with
          | _, some c => min 256 (a.paramMulPow2 pv * amdPow2Factor256 c)
          | some c, _ => min 256 (b.paramMulPow2 pv * amdPow2Factor256 c)
          | _, _ => min (a.paramMulPow2 pv) (b.paramMulPow2 pv)
      | .lshl =>
          match b.constVal? with
          | some s => min 256 (a.paramMulPow2 pv * (1 <<< min 8 (s &&& 31)))
          | none => 1
      | .lshlrev =>
          match a.constVal? with
          | some s => min 256 (b.paramMulPow2 pv * (1 <<< min 8 (s &&& 31)))
          | none => 1
      | .bnot => a.paramMulPow2 pv
      | _ => 1
  | .tri op a b c =>
      match op with
      | .lshlAdd | .lshlOr =>
          let ga := match b.constVal? with
            | some s => min 256 (a.paramMulPow2 pv * (1 <<< min 8 (s &&& 31)))
            | none => 1
          min ga (c.paramMulPow2 pv)
      | .addLshl =>
          match c.constVal? with
          | some s => min 256 (min (a.paramMulPow2 pv) (b.paramMulPow2 pv) * (1 <<< min 8 (s &&& 31)))
          | none => 1
      | .add3 | .or3 | .andOr | .addc =>
          min (a.paramMulPow2 pv) (min (b.paramMulPow2 pv) (c.paramMulPow2 pv))
      | .mad =>
          let gab := match a.constVal?, b.constVal? with
            | _, some k => min 256 (a.paramMulPow2 pv * amdPow2Factor256 k)
            | some k, _ => min 256 (b.paramMulPow2 pv * amdPow2Factor256 k)
            | _, _ => min (a.paramMulPow2 pv) (b.paramMulPow2 pv)
          min gab (c.paramMulPow2 pv)
      | _ => 1

private def AmdSymExpr.additiveUniformInfo (pv : String) : AmdSymExpr → Bool × Bool × Bool
  | .const _ => (false, false, true)
  | .lane _ => (false, true, true)
  | .concrete arr => (false, !isUniform64 arr, true)
  | .param nm => (nm == pv, false, true)
  | .bin op a b =>
      let (ua, la, okA) := a.additiveUniformInfo pv
      let (ub, lb, okB) := b.additiveUniformInfo pv
      let u := ua || ub
      let l := la || lb
      let ok :=
        if !u || !l then true
        else match op with
          | .add | .sub | .subrev => okA && okB
          | _ => false
      (u, l, ok)
  | .tri op a b c =>
      let (ua, la, okA) := a.additiveUniformInfo pv
      let (ub, lb, okB) := b.additiveUniformInfo pv
      let (uc, lc, okC) := c.additiveUniformInfo pv
      let u := ua || ub || uc
      let l := la || lb || lc
      let ok :=
        if !u || !l then true
        else match op with
          | .add3 => okA && okB && okC
          | .lshlAdd => (!ub) && ((!(ua && la)) || (!ua)) && okC && (if ua then !la else true)
          | _ => false
      (u, l, ok)

private def AmdSymExpr.isAdditiveUniformInParam (pv : String) (e : AmdSymExpr) : Bool :=
  (e.additiveUniformInfo pv).2.2

private def AmdSymExpr.paramVars? (e : AmdSymExpr) : Option (List String) :=
  let rec go (x : AmdSymExpr) (acc : List String) : Option (List String) :=
    match x with
    | .const _ | .lane _ | .concrete _ => some acc
    | .param nm =>
        if acc.contains nm then some acc
        else if acc.length < 2 then some (acc ++ [nm])
        else none
    | .bin _ a b => (go a acc).bind (go b)
    | .tri _ a b c => ((go a acc).bind (go b)).bind (go c)
  match go e [] with
  | some vs => if vs.isEmpty then none else some vs
  | none => none

private def AmdSymExpr.evalWithParam2 (e : AmdSymExpr) (pv1 pv2 : String) (p1Val p2Val lane : Nat) : UInt32 :=
  match e with
  | .const v => UInt32.ofNat v
  | .lane wOff => UInt32.ofNat (wOff + lane)
  | .concrete arr => if h : lane < arr.size then arr[lane] else 0
  | .param nm =>
      if nm == pv1 then UInt32.ofNat p1Val
      else if nm == pv2 then UInt32.ofNat p2Val
      else 0
  | .bin op a b => evalAmdBinOp op (a.evalWithParam2 pv1 pv2 p1Val p2Val lane) (b.evalWithParam2 pv1 pv2 p1Val p2Val lane)
  | .tri op a b c =>
      evalAmdTriOp op
        (a.evalWithParam2 pv1 pv2 p1Val p2Val lane)
        (b.evalWithParam2 pv1 pv2 p1Val p2Val lane)
        (c.evalWithParam2 pv1 pv2 p1Val p2Val lane)

private def AmdSymExpr.evalWithParam (e : AmdSymExpr) (pVal lane : Nat) : UInt32 :=
  match e with
  | .const v => UInt32.ofNat v
  | .lane wOff => UInt32.ofNat (wOff + lane)
  | .concrete arr => if h : lane < arr.size then arr[lane] else 0
  | .param _ => UInt32.ofNat pVal
  | .bin op a b => evalAmdBinOp op (a.evalWithParam pVal lane) (b.evalWithParam pVal lane)
  | .tri op a b c =>
      evalAmdTriOp op (a.evalWithParam pVal lane) (b.evalWithParam pVal lane) (c.evalWithParam pVal lane)

private def parseKernargLoad? (raw : String) : Option (AmdRegRange × String) :=
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then none
  else
    let (opRaw, opsTail) := splitFirstWs clean
    let op := stripEncSuffix opRaw.toLower
    if op == "s_load_dword" || op == "s_load_dwordx2" || op == "s_load_dwordx4" || op == "s_load_dwordx8" ||
       op == "s_load_b32" || op == "s_load_b64" || op == "s_load_b128" || op == "s_load_b256" then
      let ops := splitOperands opsTail
      match ops[0]?.bind parseRegRange?, ops[2]? with
      | some rng, some offTok =>
          let offClean := (splitFirstWs (trimStr offTok)).1
          if offClean.isEmpty then none
          else some (rng, "kernarg_" ++ offClean)
      | _, _ => none
    else none

private inductive M0Update where
  | mov (src : String)
  | bin (op : AmdBinOp) (a b : String)
  | readfirstlane (src : String)
  | unknown

private def parseM0Update? (raw : String) : Option M0Update :=
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then none
  else
    let (opRaw, opsTail) := splitFirstWs clean
    let op := stripEncSuffix opRaw.toLower
    let ops := splitOperands opsTail
    match ops with
    | d :: rest =>
        if trimStr d != "m0" then none
        else if op == "s_mov_b32" || op == "s_movk_i32" then
          match rest with | s :: _ => some (.mov (trimStr s)) | _ => some .unknown
        else if op == "v_readfirstlane_b32" then
          match rest with | s :: _ => some (.readfirstlane (trimStr s)) | _ => some .unknown
        else if op == "s_add_u32" || op == "s_add_i32" || op == "s_addk_i32" then
          match rest with
          | [a, b] => some (.bin .add (trimStr a) (trimStr b))
          | [imm]  => some (.bin .add "m0" (trimStr imm))
          | _      => some .unknown
        else if op == "s_sub_u32" || op == "s_sub_i32" then
          match rest with
          | [a, b] => some (.bin .sub (trimStr a) (trimStr b))
          | _      => some .unknown
        else if op == "s_and_b32" then
          match rest with | [a, b] => some (.bin .band (trimStr a) (trimStr b)) | _ => some .unknown
        else if op == "s_or_b32" then
          match rest with | [a, b] => some (.bin .bor (trimStr a) (trimStr b)) | _ => some .unknown
        else if op == "s_xor_b32" then
          match rest with | [a, b] => some (.bin .bxor (trimStr a) (trimStr b)) | _ => some .unknown
        else if op == "s_lshl_b32" then
          match rest with | [a, b] => some (.bin .lshl (trimStr a) (trimStr b)) | _ => some .unknown
        else if op == "s_lshr_b32" then
          match rest with | [a, b] => some (.bin .lshr (trimStr a) (trimStr b)) | _ => some .unknown
        else some .unknown
    | [] => none

private def directLdsWidthOf (op : String) : AmdLdsWidth × Nat :=
  let s := op.toLower
  if hasSubstr s "dwordx4" || hasSubstr s "b128" then (.b128, 16)
  else if hasSubstr s "dwordx3" || hasSubstr s "b96" then (.b96, 12)
  else if hasSubstr s "dwordx2" || hasSubstr s "b64" then (.b64, 8)
  else if hasSubstr s "dword" || hasSubstr s "b32" then (.b32, 4)
  else if hasSubstr s "short" || hasSubstr s "u16" || hasSubstr s "i16" || hasSubstr s "b16" then (.b16, 2)
  else if hasSubstr s "byte" || hasSubstr s "u8" || hasSubstr s "i8" || hasSubstr s "b8" then (.b8, 1)
  else (.b32, 4)

private def parseDirectLdsInfo? (raw : String) : Option (String × AmdLdsWidth × Nat × Nat) :=
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then none
  else
    let (opRaw, opsTail) := splitFirstWs clean
    let op := stripEncSuffix opRaw.toLower
    let isBufLds :=
      op.startsWith "buffer_load_" &&
      (opsTail.splitOn " ").any (fun t => let tt := stripTrailComma t; tt == "lds" || tt.endsWith ",lds")
    let isGlobLds := op.startsWith "global_load_lds_"
    if isBufLds || isGlobLds then
      let (w, eb) := directLdsWidthOf op
      let (off, _, _, _) := extractModifiersAndClean opsTail
      some (op, w, eb, off)
    else none

private def isBarrierLine (raw : String) : Bool :=
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then false
  else
    let (opRaw, _) := splitFirstWs clean
    let op := stripEncSuffix opRaw.toLower
    op == "s_barrier" || op.startsWith "s_barrier_wait"

private def isUnknownDsWriteLine (raw : String) (ins : AmdInstr) : Bool :=
  match ins with
  | .dsMem _ _ _ _ _ _ | .laneShuffle _ _ _ _ _ | .permlaneSwap _ _ _ => false
  | _ =>
    let clean := stripCommentsAndObjdump raw
    if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then false
    else
      let (opRaw, _) := splitFirstWs clean
      let op := stripEncSuffix opRaw.toLower
      op.startsWith "ds_" &&
      !(op.startsWith "ds_read" || op.startsWith "ds_load" ||
        op.startsWith "ds_swizzle" || op.startsWith "ds_permute" ||
        op.startsWith "ds_bpermute" || op.startsWith "ds_nop")

def isUnmodeledLdsOrFlatLine (raw : String) (ins : AmdInstr) : Bool :=
  match ins with
  | .dsMem _ _ _ _ _ _ | .laneShuffle _ _ _ _ _ | .permlaneSwap _ _ _ => false
  | _ =>
    let clean := stripCommentsAndObjdump raw
    if clean.isEmpty || clean.endsWith ":" || clean.startsWith "." then false
    else
      let (opRaw, _) := splitFirstWs clean
      let op := stripEncSuffix opRaw.toLower
      if op == "ds_nop" then false
      else if op.startsWith "ds_" then true
      else if op.startsWith "flat_load_" || op.startsWith "flat_store_" || op.startsWith "flat_atomic_" then true
      else false

/-- Parse a `path:line[:col]` frame extracted from a DWARF `.loc` inline comment
    (e.g. `kimi_sparse_mla_gluon.py:446:22` or `/abs/path/kernel.py:120`). -/
private def parseInlineLocFrame? (raw : String) : Option (String × Nat) :=
  let beforeClose :=
    match raw.splitOn "]" with
    | h :: _ => h
    | [] => raw
  let s := trimStr beforeClose
  if s.isEmpty then none
  else
    let parts := s.splitOn ":"
    let rev := parts.reverse
    match rev with
    | colTok :: lineTok :: f0 :: restRev =>
        match colTok.toNat?, lineTok.toNat? with
        | some _, some lnum =>
            let fpath := trimStr (String.intercalate ":" (f0 :: restRev).reverse)
            if fpath.isEmpty then none else some (fpath, lnum)
        | some lnum, none =>
            let fpath := trimStr (String.intercalate ":" (lineTok :: f0 :: restRev).reverse)
            if fpath.isEmpty then none else some (fpath, lnum)
        | none, some lnum =>
            let fpath := trimStr (String.intercalate ":" (f0 :: restRev).reverse)
            if fpath.isEmpty then none else some (fpath, lnum)
        | none, none => none
    | [lineTok, fpathRaw] =>
        match lineTok.toNat? with
        | some lnum =>
            let fpath := trimStr fpathRaw
            if fpath.isEmpty then none else some (fpath, lnum)
        | none => none
    | _ => none

/-- Extract inline callsite frames from a `.loc` line's trailing comment, e.g.
    `.loc 1 293 12 ; triton/language/standard.py:293:12 @[ kimi_sparse_mla_gluon.py:446:22 ]`.
    Returns `(primaryFileId, primaryLine, inlineFramesInnermostFirst)`. -/
private def parseDwarfLoc? (raw : String) : Option (Nat × Nat × List (String × Nat)) :=
  let ln := trimStr (stripCommentsAndObjdump raw)
  if ln.startsWith ".loc" then
    let (_, rest) := splitFirstWs ln
    let (fTok, rest2) := splitFirstWs rest
    let (lTok, _) := splitFirstWs rest2
    match fTok.toNat?, lTok.toNat? with
    | some fid, some lnum =>
        let inlineFrames : List (String × Nat) :=
          match raw.splitOn "@[" with
          | [] | [_] => []
          | _ :: tailParts =>
              tailParts.filterMap parseInlineLocFrame?
        some (fid, lnum, inlineFrames)
    | _, _ => none
  else none

private def parseDwarfFileTable (lines : Array String) : Std.HashMap Nat String := Id.run do
  let mut tbl : Std.HashMap Nat String := {}
  for raw in lines do
    if firstNonWsByte raw != 46 then continue
    let ln := trimStr raw
    if ln.startsWith ".file" then
      let (_, rest) := splitFirstWs ln
      let (idTok, afterId) := splitFirstWs rest
      if let some fid := idTok.toNat? then
        let qStrs := extractQuotedStrings afterId
        match qStrs with
        | [path] =>
            tbl := tbl.insert fid path
        | dir :: fname :: _ =>
            let full :=
              if dir.isEmpty || fname.startsWith "/" then fname
              else if dir.endsWith "/" then dir ++ fname
              else dir ++ "/" ++ fname
            tbl := tbl.insert fid full
        | [] => pure ()
  return tbl

private def amdRegKey (r : AmdReg) : Nat :=
  match r.kind with
  | .vgpr => r.idx
  | .sgpr => 1000 + r.idx

private structure LoopAnalysis where
  depths    : Array Nat
  loopTails : Std.HashMap Nat Nat
  regIvs    : Array (Nat × Nat × Nat × Nat)  -- (hdr, tail, regKey, stride)
  m0Ivs     : Array (Nat × Nat × Nat)        -- (hdr, tail, stride)

private def computeLoopAnalysis (instrs : Array AmdInstr) (lines : Array String) : LoopAnalysis := Id.run do
  let mut lblPc : Std.HashMap String Nat := {}
  for pc in [0:instrs.size] do
    match instrs[pc]! with
    | .label nm => lblPc := lblPc.insert nm pc
    | _ => pure ()
  let mut loopTails : Std.HashMap Nat Nat := {}
  for pc in [0:instrs.size] do
    match instrs[pc]! with
    | .branch tgt =>
        match lblPc[tgt]? with
        | some tpc =>
            if tpc ≤ pc then
              let prev := loopTails.getD tpc pc
              loopTails := loopTails.insert tpc (max prev pc)
        | none => pure ()
    | _ => pure ()
  let loops := loopTails.toList
  let mut depths := Array.replicate instrs.size 0
  let mut regIvs : Array (Nat × Nat × Nat × Nat) := #[]
  let mut m0Ivs : Array (Nat × Nat × Nat) := #[]
  for (hdr, tail) in loops do
    let hi := min (tail + 1) instrs.size
    for j in [hdr : hi] do
      depths := depths.set! j (depths[j]! + 1)
      match instrs[j]! with
      | .binOp .add dst a b =>
          match a, b with
          | .reg r, .lit c =>
              if r == dst && c.toNat > 0 then regIvs := regIvs.push (hdr, tail, amdRegKey dst, c.toNat)
          | .lit c, .reg r =>
              if r == dst && c.toNat > 0 then regIvs := regIvs.push (hdr, tail, amdRegKey dst, c.toNat)
          | _, _ => pure ()
      | .binOp .sub dst a b =>
          match a, b with
          | .reg r, .lit c =>
              if r == dst && c.toNat > 0 then
                let s := (256 - (c.toNat % 256)) % 256
                if s > 0 then regIvs := regIvs.push (hdr, tail, amdRegKey dst, s)
          | _, _ => pure ()
      | _ => pure ()
      if j < lines.size && fastHasSub lines[j]! "m0" then
        match parseM0Update? lines[j]! with
        | some (.bin .add a b) =>
            if a == "m0" then
              if let some c := parseUInt32Lit? b then
                if c.toNat > 0 then m0Ivs := m0Ivs.push (hdr, tail, c.toNat)
            else if b == "m0" then
              if let some c := parseUInt32Lit? a then
                if c.toNat > 0 then m0Ivs := m0Ivs.push (hdr, tail, c.toNat)
        | _ => pure ()
  return { depths := depths, loopTails := loopTails, regIvs := regIvs, m0Ivs := m0Ivs }

private def mergeIvList (xs ys : List (Nat × Nat)) : List (Nat × Nat) :=
  ys.foldl (fun acc (hdr, st) =>
    if st == 0 then acc
    else if acc.any (fun p => p.1 == hdr && p.2 == st) then acc
    else acc ++ [(hdr, st)]) xs

private def scaleIvList (xs : List (Nat × Nat)) (factor : Nat) : List (Nat × Nat) :=
  if factor == 0 then []
  else xs.map (fun (hdr, st) => (hdr, st * factor))

private def scaleStage (st? : Option (Nat × Nat)) (factor : Nat) : Option (Nat × Nat) :=
  if factor == 0 then none
  else st?.map (fun (n, s) => (n, s * factor))

private def isStageMask (v : Nat) : Bool :=
  v == 1 || v == 3 || v == 7 || v == 15

private def checkLdsAddrsBounds (ldsBytes execMask elemBytes : Nat)
    (addrFn : Fin 64 → Nat) : Bool × Option Nat := Id.run do
  if ldsBytes == 0 then return (true, none)
  let mut ok := true
  let mut maxEnd : Nat := 0
  for i in [0:64] do
    if h : i < 64 then
      if execMask.testBit i then
        let a := addrFn ⟨i, h⟩
        let wrap := ldsBytes < 0x10000000 && a ≥ 0x80000000
        let endByte := a + elemBytes
        if wrap || endByte > ldsBytes then
          ok := false
          if endByte > maxEnd then maxEnd := endByte
  return (ok, if ok then none else some maxEnd)

private def markWordsWritten (written : Array Bool) (execMask elemBytes : Nat)
    (addrFn : Fin 64 → Nat) : Array Bool := Id.run do
  if written.size == 0 then return written
  let mut w := written
  let eb := max 1 elemBytes
  for i in [0:64] do
    if h : i < 64 then
      if execMask.testBit i then
        let a := addrFn ⟨i, h⟩
        if a < 0x80000000 then
          let wLo := a / 4
          let wHi := (a + eb - 1) / 4
          if wLo < w.size then
            let hiClamped := min wHi (w.size - 1)
            for wi in [wLo : hiClamped + 1] do
              w := w.set! wi true
  return w

private def checkWordsWritten (written : Array Bool) (execMask elemBytes : Nat)
    (addrFn : Fin 64 → Nat) : Bool := Id.run do
  if written.size == 0 then return true
  let eb := max 1 elemBytes
  for i in [0:64] do
    if h : i < 64 then
      if execMask.testBit i then
        let a := addrFn ⟨i, h⟩
        if a < 0x80000000 then
          let wLo := a / 4
          let wHi := (a + eb - 1) / 4
          if wLo < written.size then
            let hiClamped := min wHi (written.size - 1)
            for wi in [wLo : hiClamped + 1] do
              if !written[wi]! then return false
  return true

/-- Hardware LDS alignment requirement on AMD CDNA3/CDNA4 (GCN/CDNA ISA):
    `b8` requires 1B, `b16` requires 2B, and all 32/64/96/128-bit LDS ops require 4B (dword) alignment. -/
private def widthAlign : AmdLdsWidth → Nat
  | .b8 => 1 | .b16 => 2 | .b32 => 4 | .b64 => 4 | .b96 => 4 | .b128 => 4

def amdWidthStr : AmdLdsWidth → String
  | .b8 => "b8" | .b16 => "b16" | .b32 => "b32" | .b64 => "b64" | .b96 => "b96" | .b128 => "b128"

def amdArchStr : AmdGpuArch → String
  | .cdna3 => "cdna3" | .cdna4 => "cdna4"

private def fastDistinctCacheLines (lineBytes : Nat) (addrs : Array Nat) (elemBytes : Nat) : Nat := Id.run do
  let lb := max 1 lineBytes
  let eb := max 1 elemBytes
  let mut seen : List Nat := []
  for a in addrs do
    let lo := a / lb
    let hi := (a + eb - 1) / lb
    for cl in [lo : hi + 1] do
      if !seen.contains cl then seen := cl :: seen
  return seen.length

private def fmtCertReg (r : AmdReg) : String :=
  let k := match r.kind with | .vgpr => ".vgpr" | .sgpr => ".sgpr"
  s!"⟨{k}, {r.idx}⟩"

private def fmtCertRange (rng : AmdRegRange) : String :=
  let k := match rng.kind with | .vgpr => ".vgpr" | .sgpr => ".sgpr"
  s!"⟨{k}, {rng.lo}, {rng.hi}⟩"

private def fmtCertOp : AmdOperand → String
  | .reg r    => s!"(.reg {fmtCertReg r})"
  | .lit v    => s!"(.lit {v.toNat})"
  | .execHalf => ".execHalf"
  | .unknown  => ".unknown"

private def fmtCertBinOp : AmdBinOp → String
  | .lshl => ".lshl" | .lshlrev => ".lshlrev"
  | .lshr => ".lshr" | .lshrrev => ".lshrrev"
  | .band => ".band" | .bor => ".bor" | .bxor => ".bxor"
  | .add  => ".add"  | .sub => ".sub" | .subrev => ".subrev" | .mul => ".mul"
  | .minU => ".minU" | .minS => ".minS" | .maxU => ".maxU" | .maxS => ".maxS"
  | .mulHiU => ".mulHiU" | .mulHiS => ".mulHiS"
  | .ashr => ".ashr" | .ashrrev => ".ashrrev"
  | .bcnt => ".bcnt" | .bfrev => ".bfrev" | .clz => ".clz" | .ctz => ".ctz"
  | .bnot => ".bnot" | .absS => ".absS"

private def fmtCertTriOp : AmdTriOp → String
  | .lshlAdd => ".lshlAdd" | .addLshl => ".addLshl" | .lshlOr => ".lshlOr"
  | .andOr   => ".andOr"   | .or3     => ".or3"     | .add3   => ".add3"
  | .mad     => ".mad"     | .bfi     => ".bfi"     | .bfe    => ".bfe"
  | .alignbit => ".alignbit" | .perm => ".perm"
  | .med3U => ".med3U" | .med3S => ".med3S" | .addc => ".addc"

private def fmtCertWidth : AmdLdsWidth → String
  | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
  | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"

private def fmtCertOptRange : Option AmdRegRange → String
  | none => "none"
  | some rng => s!"(some {fmtCertRange rng})"

private def fmtCertNatList (xs : List Nat) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

private def regInArrayBounds (r : AmdReg) : Bool :=
  match r.kind with
  | .vgpr => r.idx < 256
  | .sgpr => r.idx < 128

private def activeSweepParams (ivList : List (Nat × Nat)) (stage? : Option (Nat × Nat)) :
    (Nat × Nat × Nat × Nat × List Nat × Option Nat) :=
  let strides := ivList.foldl (fun acc (_, st) =>
    if st > 0 && !acc.contains st then acc ++ [st] else acc) []
  let s1 := match strides with | a :: _ => a | [] => 0
  let s2 := match strides with | _ :: b :: _ => b | _ => 0
  let (stN, stStride, stMod?) :=
    match stage? with
    | some (n, ss) => if n > 1 && ss > 0 then (n, ss, some n) else (1, 0, none)
    | none => (1, 0, none)
  (s1, s2, stN, stStride, strides, stMod?)

private def boundedSweepTriples (s1 s2 stN : Nat) : (Nat × Nat × Nat) :=
  let rawP1 := if s1 == 0 then 1 else amdPeriod256 s1
  let rawP2 := if s2 == 0 then 1 else amdPeriod256 s2
  let p1 := min rawP1 16
  let p2 := min rawP2 (max 1 (64 / p1))
  let stLim := min (max 1 stN) (max 1 (64 / (p1 * p2)))
  (p1, p2, stLim)

private def boundedMultiIvDeltas (ivStrides : List Nat) (stN stStride : Nat) : List Nat := Id.run do
  if ivStrides.length ≤ 2 then
    let s1 := match ivStrides with | a :: _ => a | [] => 0
    let s2 := match ivStrides with | _ :: b :: _ => b | _ => 0
    let (p1, p2, stLim) := boundedSweepTriples s1 s2 stN
    let mut out : Array Nat := #[]
    for r1 in [0:p1] do
      for r2 in [0:p2] do
        for st in [0:stLim] do
          out := out.push (r1 * s1 + r2 * s2 + st * stStride)
    return out.toList
  let maxTuples : Nat := 512
  let effStN := max 1 stN
  let fullProd :=
    ivStrides.foldl (fun acc s =>
      let p := if s == 0 then 1 else amdPeriod256 s
      min (maxTuples + 1) (acc * p)) 1
  let totalProd := min (maxTuples + 1) (fullProd * effStN)
  let numDims := ivStrides.length + (if effStN > 1 then 1 else 0)
  let perDimCap :=
    if totalProd ≤ maxTuples then maxTuples
    else if numDims ≤ 3 then 8
    else if numDims == 4 then 4
    else if numDims ≤ 6 then 3
    else 2
  let mut acc : Array Nat := #[0]
  for s in ivStrides do
    let rawP := if s == 0 then 1 else amdPeriod256 s
    let budget := max 1 (maxTuples / max 1 acc.size)
    let p := min rawP (min perDimCap budget)
    if p > 1 then
      let mut next : Array Nat := #[]
      for d in acc do
        for r in [0:p] do
          next := next.push (d + r * s)
      acc := next
  if effStN > 1 && stStride > 0 then
    let budget := max 1 (maxTuples / max 1 acc.size)
    let stLim := min effStN (min perDimCap budget)
    if stLim > 1 then
      let mut next : Array Nat := #[]
      for d in acc do
        for st in [0:stLim] do
          next := next.push (d + st * stStride)
      acc := next
  return acc.toList

/-- Parse a single AMDGPU register name (`"s4"` → `some ⟨.sgpr, 4⟩`, `"v1"` → `some ⟨.vgpr, 1⟩`). -/
def parseRegName? (nm : String) : Option AmdReg :=
  let t := (trimStr nm).toLower
  if t.startsWith "s" then
    match (t.drop 1).toString.toNat? with
    | some idx => some ⟨.sgpr, idx⟩
    | none => none
  else if t.startsWith "v" then
    match (t.drop 1).toString.toNat? with
    | some idx => some ⟨.vgpr, idx⟩
    | none => none
  else none

private def parseScalarCmp? (rawLine : String) : Option (String × AmdOperand × AmdOperand) :=
  let ln := trimStr (stripCommentsAndObjdump rawLine)
  if ln.isEmpty || ln.startsWith "." || ln.endsWith ":" then none
  else
    let (op0, rest) := splitFirstWs ln
    let op := op0.toLower
    if op.startsWith "s_cmp_" then
      let ops := splitOperands rest
      match ops[0]?, ops[1]? with
      | some a, some b => some (op, parseOperand a, parseOperand b)
      | _, _ => none
    else none

private def evalScalarCmp32 (op : String) (a b : UInt32) : Option Bool :=
  let asI : Int := if a.toNat ≥ 0x80000000 then Int.ofNat a.toNat - 0x100000000 else Int.ofNat a.toNat
  let bsI : Int := if b.toNat ≥ 0x80000000 then Int.ofNat b.toNat - 0x100000000 else Int.ofNat b.toNat
  if op == "s_cmp_eq_u32" || op == "s_cmp_eq_i32" then some (a == b)
  else if op == "s_cmp_lg_u32" || op == "s_cmp_lg_i32" then some (a != b)
  else if op == "s_cmp_gt_u32" then some (a.toNat > b.toNat)
  else if op == "s_cmp_ge_u32" then some (a.toNat ≥ b.toNat)
  else if op == "s_cmp_lt_u32" then some (a.toNat < b.toNat)
  else if op == "s_cmp_le_u32" then some (a.toNat ≤ b.toNat)
  else if op == "s_cmp_gt_i32" then some (asI > bsI)
  else if op == "s_cmp_ge_i32" then some (asI ≥ bsI)
  else if op == "s_cmp_lt_i32" then some (asI < bsI)
  else if op == "s_cmp_le_i32" then some (asI ≤ bsI)
  else none

private def isScalarAluClobberingScc (rawLine : String) : Bool :=
  let ln := trimStr (stripCommentsAndObjdump rawLine)
  let (op0, _) := splitFirstWs ln
  let op := op0.toLower
  op.startsWith "s_add" || op.startsWith "s_sub" || op.startsWith "s_and" ||
  op.startsWith "s_or" || op.startsWith "s_xor" || op.startsWith "s_lsh" ||
  op.startsWith "s_ash" || op.startsWith "s_min" || op.startsWith "s_max" ||
  op.startsWith "s_abs" || op.startsWith "s_not" || op.startsWith "s_bitcmp" ||
  op.startsWith "s_cmpk_"

private structure AmdJoinSnap where
  vregs      : Array (Option (Array UInt32))
  sregs      : Array (Option (Array UInt32))
  vAligned   : Array Bool
  sAligned   : Array Bool
  vIvStrides : Array (List (Nat × Nat))
  sIvStrides : Array (List (Nat × Nat))
  vStage     : Array (Option (Nat × Nat))
  sStage     : Array (Option (Nat × Nat))
  execMask   : Nat
  sgprMasks  : Std.HashMap String Nat
  savedExec  : Std.HashMap String Nat
  laneSpills : Std.HashMap (Nat × Nat) UInt32 := {}
  scc?       : Option Bool := none
  vSym       : Array (Option (AmdSymExpr × Nat)) := #[]
  sSym       : Array (Option (AmdSymExpr × Nat)) := #[]

private def joinSymArrays (snaps : Array (Array (Option (AmdSymExpr × Nat)))) (sz : Nat) :
    Array (Option (AmdSymExpr × Nat)) := Id.run do
  if snaps.isEmpty || snaps.all (·.isEmpty) then return #[]
  let mut out : Array (Option (AmdSymExpr × Nat)) := Array.replicate sz none
  for i in [0:sz] do
    let first? : Option (AmdSymExpr × Nat) :=
      if i < snaps[0]!.size then snaps[0]![i]! else none
    match first? with
    | none => pure ()
    | some e0 =>
        let allEq := snaps.all fun a => (if i < a.size then a[i]! else none) == some e0
        if allEq then out := out.set! i (some e0)
  return out

private def alistToMap (xs : List (String × Nat)) : Std.HashMap String Nat :=
  xs.foldl (fun m (k, v) => m.insert k v) {}

private def mapToAlist (m : Std.HashMap String Nat) : List (String × Nat) :=
  m.toList

private def joinRegArrays
    (snaps : Array (Array (Option (Array UInt32))))
    (alignSnaps : Array (Array Bool))
    (ivSnaps : Array (Array (List (Nat × Nat))))
    (stSnaps : Array (Array (Option (Nat × Nat))))
    (sz : Nat) :
    Array (Option (Array UInt32)) × Array Bool × Array (List (Nat × Nat)) × Array (Option (Nat × Nat)) := Id.run do
  let mut outRegs : Array (Option (Array UInt32)) := Array.replicate sz none
  let mut outAl   : Array Bool := Array.replicate sz false
  let mut outIvs  : Array (List (Nat × Nat)) := Array.replicate sz []
  let mut outSt   : Array (Option (Nat × Nat)) := Array.replicate sz none
  if snaps.isEmpty then
    return (outRegs, outAl, outIvs, outSt)
  for i in [0:sz] do
    let first? : Option (Array UInt32) :=
      if i < snaps[0]!.size then snaps[0]![i]! else none
    match first? with
    | none => pure ()
    | some firstArr =>
        let mut allEq := true
        for k in [1:snaps.size] do
          let other? : Option (Array UInt32) :=
            if i < snaps[k]!.size then snaps[k]![i]! else none
          match other? with
          | some arr => if arr != firstArr then allEq := false
          | none => allEq := false
        if allEq then
          outRegs := outRegs.set! i (some firstArr)
          let al := alignSnaps.any fun a => if i < a.size then a[i]! else false
          outAl := outAl.set! i al
          let mut mergedIvs : List (Nat × Nat) := []
          for ivA in ivSnaps do
            if i < ivA.size then
              mergedIvs := mergeIvList mergedIvs ivA[i]!
          outIvs := outIvs.set! i mergedIvs
          let firstSt : Option (Nat × Nat) :=
            if !stSnaps.isEmpty && i < stSnaps[0]!.size then stSnaps[0]![i]! else none
          let stAgree := stSnaps.all fun stA =>
            (if i < stA.size then stA[i]! else none) == firstSt
          outSt := outSt.set! i (if stAgree then firstSt else none)
  return (outRegs, outAl, outIvs, outSt)

private def joinMaskMaps (maps : Array (Std.HashMap String Nat)) : Std.HashMap String Nat := Id.run do
  if h : 0 < maps.size then
    let first := maps[0]
    let mut out : Std.HashMap String Nat := {}
    for (k, v) in first.toList do
      if maps.all (fun m => m[k]? == some v) then
        out := out.insert k v
    return out
  else
    return {}

private def joinLaneSpills (maps : Array (Std.HashMap (Nat × Nat) UInt32)) :
    Std.HashMap (Nat × Nat) UInt32 := Id.run do
  if h : 0 < maps.size then
    let first := maps[0]
    let mut out : Std.HashMap (Nat × Nat) UInt32 := {}
    for (k, v) in first.toList do
      if maps.all (fun m => m[k]? == some v) then
        out := out.insert k v
    return out
  else
    return {}

private def parseWritelane? (rawLine : String) : Option (Nat × AmdOperand × Nat) :=
  let ln := trimStr (stripInlineComment rawLine)
  if ln.isEmpty || ln.startsWith "." || ln.endsWith ":" then none
  else
    let (op0, rest) := splitFirstWs ln
    let op := op0.toLower
    if op == "v_writelane_b32" || op == "v_writelane_b32_e32" || op == "v_writelane_b32_e64" then
      let ops := splitOperands rest
      match ops[0]?, ops[1]?, ops[2]? with
      | some dstTok, some srcTok, some laneTok =>
          match parseRegBase? dstTok with
          | some ⟨.vgpr, vIdx⟩ =>
              let lt := (splitFirstWs (trimStr laneTok)).1
              match parseUInt32Lit? lt with
              | some k => if k.toNat < 64 then some (vIdx, parseOperand srcTok, k.toNat) else none
              | none => none
          | _ => none
      | _, _, _ => none
    else none

private def eraseVgprLaneSpills (spills : Std.HashMap (Nat × Nat) UInt32) (vIdx : Nat) :
    Std.HashMap (Nat × Nat) UInt32 :=
  if spills.isEmpty then spills
  else Id.run do
    let mut out : Std.HashMap (Nat × Nat) UInt32 := {}
    for (k, v) in spills.toList do
      if k.1 != vIdx then out := out.insert k v
    return out

private def eraseSgprPairMasks (al : List (String × Nat)) (sIdx : Nat) : List (String × Nat) :=
  let al1 := alistErase al s!"s[{sIdx}:{sIdx + 1}]"
  if sIdx > 0 then alistErase al1 s!"s[{sIdx - 1}:{sIdx}]" else al1

private def syncSgprPairSregs (sregs : Array (Option (Array UInt32))) (dstTok : String)
    (m? : Option Nat) : Array (Option (Array UInt32)) :=
  match parseRegRange? dstTok with
  | some ⟨.sgpr, lo, hi⟩ =>
      if hi == lo + 1 && hi < sregs.size then
        match m? with
        | some m =>
            let loArr := Array.replicate 64 (UInt32.ofNat (m &&& 0xFFFFFFFF))
            let hiArr := Array.replicate 64 (UInt32.ofNat ((m >>> 32) &&& 0xFFFFFFFF))
            (sregs.set! lo (some loArr)).set! hi (some hiArr)
        | none =>
            (sregs.set! lo none).set! hi none
      else sregs
  | _ => sregs

private def joinSnaps (snaps : Array AmdJoinSnap) : AmdJoinSnap :=
  let (vregs, vAl, vIvs, vSt) := joinRegArrays
    (snaps.map (·.vregs)) (snaps.map (·.vAligned))
    (snaps.map (·.vIvStrides)) (snaps.map (·.vStage)) 256
  let (sregs, sAl, sIvs, sSt) := joinRegArrays
    (snaps.map (·.sregs)) (snaps.map (·.sAligned))
    (snaps.map (·.sIvStrides)) (snaps.map (·.sStage)) 128
  let em :=
    if snaps.isEmpty then fullWaveMask64
    else snaps.foldl (fun acc s => acc ||| s.execMask) 0
  let sgprM := joinMaskMaps (snaps.map (·.sgprMasks))
  let savedE := joinMaskMaps (snaps.map (·.savedExec))
  let spills := joinLaneSpills (snaps.map (·.laneSpills))
  let sccJoined : Option Bool :=
    if h : 0 < snaps.size then
      let first := snaps[0].scc?
      if snaps.all (fun s => s.scc? == first) then first else none
    else none
  let vSymJ := joinSymArrays (snaps.map (·.vSym)) 256
  let sSymJ := joinSymArrays (snaps.map (·.sSym)) 128
  { vregs := vregs, sregs := sregs,
    vAligned := vAl, sAligned := sAl,
    vIvStrides := vIvs, sIvStrides := sIvs,
    vStage := vSt, sStage := sSt,
    execMask := em, sgprMasks := sgprM, savedExec := savedE, laneSpills := spills, scc? := sccJoined,
    vSym := vSymJ, sSym := sSymJ }

/-- Single-wavefront array-backed runtime audit of an AMDGPU kernel (parameterized by `waveIdx`
    so wave-specialized consumer blocks with `v0 = waveIdx * 64 + lane` are verified live). -/
private def auditAmdKernelLinesWave (name : String) (arch : AmdGpuArch) (metaInfo : AmdKernelMeta)
    (lines : Array String) (instrs : Array AmdInstr) (loopInfo : LoopAnalysis)
    (fileTable : Std.HashMap Nat String := {})
    (constArgs : List (String × Nat) := [])
    (alignedArgs : List (String × Nat) := [])
    (waveIdx : Nat := 0) : (AmdKernelResult × Bool) := Id.run do
  let mut isLibCache : Std.HashMap Nat Bool := {}
  for (fid, fpath) in fileTable.toList do
    isLibCache := isLibCache.insert fid (TileCert.Isa.isLibraryOrHeaderPath fpath)

  let mut ldsBytes := metaInfo.lds
  if ldsBytes == 0 then
    for raw in lines do
      if fastHasSub raw ".amdhsa_group_segment_fixed_size" then
        let ln := trimStr (stripInlineComment raw)
        if ln.startsWith ".amdhsa_group_segment_fixed_size" then
          let (_, rest) := splitFirstWs ln
          let (vTok, _) := splitFirstWs rest
          if let some n := parseNatHexOrDec? vTok then ldsBytes := n

  let mut vregs : Array (Option (Array UInt32)) := Array.replicate 256 none
  let mut sregs : Array (Option (Array UInt32)) := Array.replicate 128 none
  let mut vAligned : Array Bool := Array.replicate 256 false
  let mut sAligned : Array Bool := Array.replicate 128 false
  let mut vIvStrides : Array (List (Nat × Nat)) := Array.replicate 256 []
  let mut sIvStrides : Array (List (Nat × Nat)) := Array.replicate 128 []
  let mut vStage : Array (Option (Nat × Nat)) := Array.replicate 256 none
  let mut sStage : Array (Option (Nat × Nat)) := Array.replicate 128 none
  let mut vSym : Array (Option (AmdSymExpr × Nat)) := Array.replicate 256 none
  let mut sSym : Array (Option (AmdSymExpr × Nat)) := Array.replicate 128 none
  let mut anyParamSym : Bool := false
  let mut parametricSites : Array AmdParamSiteResult := #[]

  let v0Arr : Array UInt32 := (Array.range 64).map (fun l => UInt32.ofNat (waveIdx * 64 + l))
  let zeroArr : Array UInt32 := Array.replicate 64 0
  let onesArr : Array UInt32 := Array.replicate 64 0xFFFFFFFF
  vregs := vregs.set! 0 (some v0Arr)
  vregs := vregs.set! 1 (some zeroArr)
  vregs := vregs.set! 2 (some zeroArr)

  let reqCycle := arch.bankCycleBytes
  for (nm, val) in constArgs do
    if let some r := parseRegName? nm then
      let arr := Array.replicate 64 (UInt32.ofNat val)
      match r.kind with
      | .vgpr =>
          if r.idx < vregs.size then
            vregs := vregs.set! r.idx (some arr)
            vAligned := vAligned.set! r.idx false
      | .sgpr =>
          if r.idx < sregs.size then
            sregs := sregs.set! r.idx (some arr)
            sAligned := sAligned.set! r.idx false
  for (nm, al) in alignedArgs do
    if al > 0 && al % reqCycle == 0 then
      if let some r := parseRegName? nm then
        match r.kind with
        | .vgpr =>
            if r.idx < vregs.size then
              vregs := vregs.set! r.idx (some zeroArr)
              vAligned := vAligned.set! r.idx true
        | .sgpr =>
            if r.idx < sregs.size then
              sregs := sregs.set! r.idx (some zeroArr)
              sAligned := sAligned.set! r.idx true

  -- `m0State`: `none` = never explicitly written (0-based default);
  -- `some (some v)` = known exact `m0`; `some none` = written with unknown value.
  let mut m0State : Option (Option UInt32) := none

  let mut execMask : Nat := fullWaveMask64
  let mut savedExec : List (String × Nat) := []
  let mut sgprMasks : List (String × Nat) := []
  -- Track LLVM SGPR-to-VGPR spill slots (`v_writelane_b32 vD, sS, lane` / `v_readlane_b32 sD, vS, lane`)
  -- so spilled 64-bit wave/EXEC masks remain exact under register pressure.
  let mut laneSpills : Std.HashMap (Nat × Nat) UInt32 := {}

  let maxTrackWords := min ((ldsBytes + 3) / 4) 40960
  let mut writtenWords : Array Bool := Array.replicate maxTrackWords false
  let mut seenAnyLdsWrite := false
  let mut seenBarrierAfterWrite := false
  let mut hasUnknownLdsWrite := false

  -- Conservative soundness guards (mirrors PtxIsa.lean's multi-warp & unknown-guard suppression):
  -- Single-wavefront simulation (v0 = 0..63, v1 = v2 = 0) must not emit false OOB or
  -- uninitialized-LDS errors on multi-wavefront workgroups (e.g. wave_id = v0 >> 6,
  -- packed workitem_id v_bfe_u32, s_getreg_b32) or dynamically guarded branches.
  let isMultiWave : Bool := lines.any fun raw =>
    if !(fastHasSub raw "s_getreg_b32" || fastHasSub raw "v_bfe_u32" || fastHasSub raw "v_lshrrev_b32") then
      false
    else
      let l := stripInlineComment raw
      fastHasSub l "s_getreg_b32" ||
      fastHasSub l "v_bfe_u32" ||
      (fastHasSub l "v_lshrrev_b32" &&
        (fastHasSub l ", 6, v0" || fastHasSub l ", 7, v0" ||
         fastHasSub l ", 8, v0" || fastHasSub l ", 10, v0" ||
         fastHasSub l ", 20, v0"))
  let mut hasDynamicBranch := false
  let mut sawStaticWaveSkip := false
  let mut scc? : Option Bool := none
  let mut seenLabels : Std.HashSet String := {}
  let mut pendingJoins : Std.HashMap String (Array AmdJoinSnap) := {}
  let mut deadFallthrough : Bool := false

  let makeSnap (vrs srs : Array (Option (Array UInt32)))
      (vAl sAl : Array Bool)
      (vIvs sIvs : Array (List (Nat × Nat)))
      (vSt sSt : Array (Option (Nat × Nat)))
      (em : Nat) (sm se : List (String × Nat))
      (spills : Std.HashMap (Nat × Nat) UInt32)
      (sc : Option Bool)
      (vS sS : Array (Option (AmdSymExpr × Nat))) (hasSym : Bool) : AmdJoinSnap :=
    { vregs := vrs, sregs := srs,
      vAligned := vAl, sAligned := sAl,
      vIvStrides := vIvs, sIvStrides := sIvs,
      vStage := vSt, sStage := sSt,
      execMask := em,
      sgprMasks := alistToMap sm,
      savedExec := alistToMap se,
      laneSpills := spills,
      scc? := sc,
      vSym := if hasSym then vS else #[],
      sSym := if hasSym then sS else #[] }

  let mut curSourceFile : Option String := none
  let mut curSourceLine : Option Nat := none

  let evalOp (vrs srs : Array (Option (Array UInt32))) : AmdOperand → Option (Array UInt32)
    | .reg r =>
        match r.kind with
        | .vgpr => if h : r.idx < vrs.size then vrs[r.idx] else none
        | .sgpr => if h : r.idx < srs.size then srs[r.idx] else none
    | .lit v    => some (Array.replicate 64 v)
    | .execHalf => some onesArr
    | .unknown  => none

  let evalParamSymOp (vS sS : Array (Option (AmdSymExpr × Nat))) : AmdOperand → Option (AmdSymExpr × Nat)
    | .reg r =>
        match r.kind with
        | .vgpr => if h : r.idx < vS.size then vS[r.idx] else none
        | .sgpr => if h : r.idx < sS.size then sS[r.idx] else none
    | _ => none

  let evalSymOrConcrete (vrs srs : Array (Option (Array UInt32)))
      (vS sS : Array (Option (AmdSymExpr × Nat))) (op : AmdOperand) : Option (AmdSymExpr × Nat) :=
    match evalParamSymOp vS sS op with
    | some se => some se
    | none =>
        match op with
        | .lit v => some (.const v.toNat, 1)
        | .reg r =>
            match evalOp vrs srs (.reg r) with
            | some arr =>
                if isUniform64 arr && arr.size > 0 then some (.const arr[0]!.toNat, 1)
                else some (.concrete arr, 1)
            | none => none
        | _ => none

  let evalScalarTok (vrs srs : Array (Option (Array UInt32))) (m0S : Option (Option UInt32))
      (tok : String) : Option UInt32 :=
    let t := trimStr tok
    if t == "m0" then
      match m0S with
      | none => some 0
      | some v? => v?
    else match parseUInt32Lit? t with
    | some v => some v
    | none =>
        match parseRegBase? t with
        | some r =>
            match evalOp vrs srs (.reg r) with
            | some arr => if arr.size > 0 then some arr[0]! else none
            | none => none
        | none => none

  let getRegIvs (pc : Nat) (vIvs sIvs : Array (List (Nat × Nat))) (r : AmdReg) : List (Nat × Nat) := Id.run do
    let base := match r.kind with
      | .vgpr => if h : r.idx < vIvs.size then vIvs[r.idx] else []
      | .sgpr => if h : r.idx < sIvs.size then sIvs[r.idx] else []
    let mut acc := base.filter (fun (hdr, _) => hdr ≤ pc && pc ≤ loopInfo.loopTails.getD hdr 0)
    let rk := amdRegKey r
    for (hdr, tail, ivRk, st) in loopInfo.regIvs do
      if ivRk == rk && hdr ≤ pc && pc ≤ tail then
        acc := mergeIvList acc [(hdr, st)]
    return acc

  let getOpIvs (pc : Nat) (vIvs sIvs : Array (List (Nat × Nat))) : AmdOperand → List (Nat × Nat)
    | .reg r => getRegIvs pc vIvs sIvs r
    | _      => []

  let getOpStage (vSt sSt : Array (Option (Nat × Nat))) : AmdOperand → Option (Nat × Nat)
    | .reg r =>
        match r.kind with
        | .vgpr => if h : r.idx < vSt.size then vSt[r.idx] else none
        | .sgpr => if h : r.idx < sSt.size then sSt[r.idx] else none
    | _ => none

  let opIsAligned (vAl sAl : Array Bool) : AmdOperand → Bool
    | .reg r =>
        match r.kind with
        | .vgpr => if h : r.idx < vAl.size then vAl[r.idx] else false
        | .sgpr => if h : r.idx < sAl.size then sAl[r.idx] else false
    | _ => false

  let findConstReg (kind : AmdRegKind) (idx : Nat) : Option Nat :=
    (constArgs.find? fun (nm, _) =>
      match parseRegName? nm with
      | some r => r.kind == kind && r.idx == idx
      | none => false).map Prod.snd

  let hasAlignedReg (kind : AmdRegKind) (idx : Nat) : Bool :=
    alignedArgs.any fun (nm, al) =>
      al > 0 && al % reqCycle == 0 &&
      match parseRegName? nm with
      | some r => r.kind == kind && r.idx == idx
      | none => false

  let lookupMask (em : Nat) (se sm : List (String × Nat))
      (srs : Array (Option (Array UInt32))) (tok : String) : Option Nat :=
    let t := trimStr tok
    if t == "exec" then some em
    else match alistGet sm t with
    | some m => some m
    | none =>
        match alistGet se t with
        | some m => some m
        | none =>
            match parseRegRange? t with
            | some ⟨.sgpr, lo, hi⟩ =>
                if hi == lo + 1 && hi < srs.size then
                  match srs[lo]!, srs[hi]! with
                  | some vlo, some vhi =>
                      if vlo.size > 0 && vhi.size > 0 then
                        some ((vlo[0]!.toNat ||| (vhi[0]!.toNat <<< 32)) &&& fullWaveMask64)
                      else none
                  | _, _ => none
                else (parseLit64? t).map (fun m => m &&& fullWaveMask64)
            | _ => (parseLit64? t).map (fun m => m &&& fullWaveMask64)

  let mut mfmaOps := 0
  let mut dsReadOps := 0
  let mut dsWriteOps := 0
  let mut dsAtomicOps := 0
  let mut dsTransposeOps := 0
  let mut unmodeledLdsOps := 0
  let mut globalMemOps := 0
  let mut bufferLdsOps := 0
  let mut scratchOps := 0
  let mut sitesTotal := 0
  let mut sitesSliced := 0
  let mut sitesBcf := 0
  let mut sitesConf := 0
  let mut sitesHotConf := 0
  let mut sitesMis := 0
  let mut maskedSites := 0
  let mut ldsBoundsViolations := 0
  let mut ldsUninitReads := 0
  let mut directLdsSitesTotal := 0
  let mut directLdsSitesSliced := 0
  let mut sites : Array AmdSiteResult := #[]
  let mut globalSites : Array AmdGlobalSiteResult := #[]
  let mut errors : Array String := #[]
  let mut warnings : Array String := #[]

  let mut certAstOps : Array String := #[]
  let mut certAstHasBcfSite := false
  let mut certAstEligible := constArgs.isEmpty && alignedArgs.isEmpty

  if ldsBytes > arch.maxLdsBytes then
    errors := errors.push s!"Static LDS {ldsBytes}B exceeds {arch.maxLdsBytes}B CU limit"
  if metaInfo.vgprSpills > 0 || metaInfo.sgprSpills > 0 then
    warnings := warnings.push s!"Register spills reported in metadata: vgpr_spills={metaInfo.vgprSpills}, sgpr_spills={metaInfo.sgprSpills}"

  for pc in [0:instrs.size] do
    let rawLine := if h : pc < lines.size then lines[pc] else ""
    let ins := instrs[pc]!
    let lpDepth := if h : pc < loopInfo.depths.size then loopInfo.depths[pc] else 0
    let inLp := lpDepth > 0

    if fastHasSub rawLine ".loc" then
      if let some (fid, lnum, inlineFrames) := parseDwarfLoc? rawLine then
        let primaryFile? := fileTable[fid]?
        let primaryIsLib := isLibCache.getD fid false
        let userFrame? :=
          if (primaryIsLib || primaryFile?.isNone) && !inlineFrames.isEmpty then
            let resolveFramePath (fp : String) : String :=
              if fp.contains '/' then fp
              else
                let suffix := "/" ++ fp
                match fileTable.toList.find? (fun (_, full) => full == fp || full.endsWith suffix) with
                | some (_, full) => full
                | none => fp
            inlineFrames.findSome? fun (fp, fl) =>
              let resolved := resolveFramePath fp
              if !TileCert.Isa.isLibraryOrHeaderPath resolved then some (resolved, fl)
              else none
          else none
        match userFrame? with
        | some (uf, ul) =>
            curSourceFile := some uf
            curSourceLine := some ul
        | none =>
            curSourceFile := primaryFile?
            curSourceLine := some lnum

    if deadFallthrough then
      match ins with
      | .label _ => pure ()
      | _ => continue

    if (fastHasSub rawLine "barrier" || fastHasSub rawLine "BARRIER") && isBarrierLine rawLine then
      if seenAnyLdsWrite then
        seenBarrierAfterWrite := true

    if (fastHasSub rawLine "ds_" || fastHasSub rawLine "DS_") && isUnknownDsWriteLine rawLine ins then
      seenAnyLdsWrite := true
      hasUnknownLdsWrite := true

    if (fastHasSub rawLine "ds_" || fastHasSub rawLine "DS_" ||
        fastHasSub rawLine "flat_" || fastHasSub rawLine "FLAT_") &&
       isUnmodeledLdsOrFlatLine rawLine ins then
      unmodeledLdsOps := unmodeledLdsOps + 1

    if fastHasSub rawLine "m0" then
      if let some m0Upd := parseM0Update? rawLine then
        match m0Upd with
        | .mov src =>
            m0State := some (evalScalarTok vregs sregs m0State src)
        | .readfirstlane src =>
            m0State := some (evalScalarTok vregs sregs m0State src)
        | .bin bop a b =>
            match evalScalarTok vregs sregs m0State a, evalScalarTok vregs sregs m0State b with
            | some va, some vb => m0State := some (some (evalAmdBinOp bop va vb))
            | _, _ => m0State := some none
        | .unknown =>
            m0State := some none

    let prevExecMask := execMask
    let writelaneHit? :=
      if fastHasSub rawLine "writelane" || fastHasSub rawLine "WRITELANE" then
        parseWritelane? rawLine
      else none
    if let some (vIdx, srcOp, laneIdx) := writelaneHit? then
      match evalOp vregs sregs srcOp with
      | some va =>
          if va.size > 0 then
            laneSpills := laneSpills.insert (vIdx, laneIdx) va[0]!
          else
            laneSpills := laneSpills.erase (vIdx, laneIdx)
      | none =>
          laneSpills := laneSpills.erase (vIdx, laneIdx)

    if (fastHasSub rawLine "s_cmp_" || fastHasSub rawLine "S_CMP_") then
      if let some (cmpOp, opA, opB) := parseScalarCmp? rawLine then
        match evalOp vregs sregs opA, evalOp vregs sregs opB with
        | some va, some vb =>
            if va.size > 0 && vb.size > 0 then
              scc? := evalScalarCmp32 cmpOp va[0]! vb[0]!
            else scc? := none
        | _, _ => scc? := none
      else if scc?.isSome && isScalarAluClobberingScc rawLine then
        scc? := none
    else if scc?.isSome && (fastHasSub rawLine "s_" || fastHasSub rawLine "S_") && isScalarAluClobberingScc rawLine then
      scc? := none

    match ins with
    | .label nm =>
        seenLabels := seenLabels.insert nm
        if let some snaps := pendingJoins[nm]? then
          if !snaps.isEmpty then
            let incoming :=
              if deadFallthrough then snaps
              else snaps.push (makeSnap vregs sregs vAligned sAligned vIvStrides sIvStrides vStage sStage execMask sgprMasks savedExec laneSpills scc? vSym sSym anyParamSym)
            let joined := joinSnaps incoming
            vregs := joined.vregs
            sregs := joined.sregs
            vAligned := joined.vAligned
            sAligned := joined.sAligned
            vIvStrides := joined.vIvStrides
            sIvStrides := joined.sIvStrides
            vStage := joined.vStage
            sStage := joined.sStage
            execMask := joined.execMask
            sgprMasks := mapToAlist joined.sgprMasks
            savedExec := mapToAlist joined.savedExec
            laneSpills := joined.laneSpills
            scc? := joined.scc?
            if !joined.vSym.isEmpty then vSym := joined.vSym
            else if anyParamSym then vSym := Array.replicate 256 none
            if !joined.sSym.isEmpty then sSym := joined.sSym
            else if anyParamSym then sSym := Array.replicate 128 none
            certAstEligible := false
            pendingJoins := pendingJoins.erase nm
        deadFallthrough := false
    | .branch tgt =>
        -- Forward branches record a snapshot for sound diamond / if-else CFG join at `tgt`.
        -- Backward branches (loops) leave `pendingJoins` and `deadFallthrough` untouched.
        if !seenLabels.contains tgt then
          let lowLn := rawLine.toLower
          let isCond := fastHasSub lowLn "s_cbranch"
          let cur := makeSnap vregs sregs vAligned sAligned vIvStrides sIvStrides vStage sStage execMask sgprMasks savedExec laneSpills scc? vSym sSym anyParamSym
          let staticTaken? : Option Bool :=
            if !isCond then some true
            else if hasSubstr lowLn "s_cbranch_scc0" then scc?.map (!·)
            else if hasSubstr lowLn "s_cbranch_scc1" then scc?
            else if hasSubstr lowLn "s_cbranch_execz" && execMask == 0 then some true
            else none
          match staticTaken? with
          | some true =>
              if isCond then sawStaticWaveSkip := true
              pendingJoins := pendingJoins.insert tgt ((pendingJoins.getD tgt #[]).push cur)
              deadFallthrough := true
          | some false =>
              sawStaticWaveSkip := true
          | none =>
              hasDynamicBranch := true
              pendingJoins := pendingJoins.insert tgt ((pendingJoins.getD tgt #[]).push cur)
    | .nop => pure ()
    | .bufferLoadLds =>
        bufferLdsOps := bufferLdsOps + 1
        directLdsSitesTotal := directLdsSitesTotal + 1
        sitesTotal := sitesTotal + 1
        seenAnyLdsWrite := true
        match parseDirectLdsInfo? rawLine with
        | none =>
            hasUnknownLdsWrite := true
        | some (opcode, w, elemBytes, immOff) =>
            let m0Known? : Option Nat := match m0State with
              | none => some 0
              | some (some v) => some v.toNat
              | some none => none
            match m0Known? with
            | none =>
                hasUnknownLdsWrite := true
            | some m0Base =>
                directLdsSitesSliced := directLdsSitesSliced + 1
                sitesSliced := sitesSliced + 1
                let activeLanes := popcount64 execMask
                if activeLanes < 64 then maskedSites := maskedSites + 1
                let mut m0IvList : List (Nat × Nat) := []
                for (hdr, tail, st) in loopInfo.m0Ivs do
                  if hdr ≤ pc && pc ≤ tail then
                    m0IvList := mergeIvList m0IvList [(hdr, st)]
                let (s1, _, stN, stStride, ivListOut, stModOut) := activeSweepParams m0IvList none
                let deltas := boundedMultiIvDeltas ivListOut stN stStride
                let baseAddrFn : Fin 64 → Nat := amdBufferLoadLdsAddr m0Base immOff elemBytes
                let sampleArr : Array Nat :=
                  (Array.range 64).map (fun i => (m0Base + immOff + i * elemBytes) % 0x100000000)
                let mut bcf := true
                let mut mw : Nat := 1
                let mut ex : Nat := 0
                let mut addrsBuf : Array Nat := Array.replicate 64 0
                for delta in deltas do
                  for li in [0:64] do
                    if execMask.testBit li then
                      addrsBuf := addrsBuf.set! li ((sampleArr[li]! + delta) % 0x100000000)
                  let (b1, m1, e1) := fastMaskedAmdLdsStatsArr arch .store w execMask addrsBuf
                  bcf := bcf && b1
                  if m1 > mw then mw := m1
                  if e1 > ex then ex := e1
                let align := min 4 (widthAlign w)
                let mut alOk := true
                if align > 1 then
                  for i in [0:64] do
                    if h : i < 64 then
                      if execMask.testBit i && baseAddrFn ⟨i, h⟩ % align != 0 then
                        alOk := false
                if !alOk then
                  sitesMis := sitesMis + 1
                  errors := errors.push s!"Misaligned direct-to-LDS `{opcode}` at pc={pc} (m0={m0Base}, offset={immOff}, required {align}B alignment)"
                let (bOk, bMaxEnd) :=
                  if !hasDynamicBranch && !isMultiWave && m0State.isSome then
                    checkLdsAddrsBounds ldsBytes execMask elemBytes baseAddrFn
                  else (true, none)
                if !bOk then
                  ldsBoundsViolations := ldsBoundsViolations + 1
                  errors := errors.push s!"LDS out-of-bounds direct-to-LDS `{opcode}` at pc={pc}: max end byte {bMaxEnd.getD 0} exceeds static LDS size {ldsBytes}B"
                let wCol := !(fastMaskedAmdLdsWriteCollisionStats w execMask baseAddrFn).1
                writtenWords := markWordsWritten writtenWords execMask elemBytes baseAddrFn
                if s1 > 0 && ldsBytes > 0 then
                  let k1Lim := min 64 (ldsBytes / s1 + 1)
                  for k1 in [1:k1Lim] do
                    let af : Fin 64 → Nat := fun l => (baseAddrFn l + k1 * s1) % 0x100000000
                    writtenWords := markWordsWritten writtenWords execMask elemBytes af
                if bcf then sitesBcf := sitesBcf + 1
                else
                  sitesConf := sitesConf + 1
                  if inLp then sitesHotConf := sitesHotConf + 1
                  errors := errors.push s!"LDS {mw}-way store bank conflict on {amdArchStr arch} at pc={pc} `{opcode}` ({amdWidthStr w}, direct-to-LDS)"
                sites := sites.push {
                  pc := pc, opcode := opcode, width := w, isStore := true, kind := .store,
                  accessBytes := elemBytes, offset := immOff,
                  maxWay := mw, excessWavefronts := ex,
                  bankConflictFree := bcf, aligned := alOk,
                  activeMask := execMask, activeLanes := activeLanes, inLoop := inLp,
                  sampleAddrs := sampleArr,
                  sourceFile := curSourceFile, sourceLine := curSourceLine,
                  loopDepth := lpDepth,
                  boundsOk := bOk, boundsViolationMaxEnd := bMaxEnd,
                  uninitRead := false, isDirectLds := true, isTranspose := false,
                  writeCollision := wCol, ivStrides := ivListOut, stageMod := stModOut
                }
    | .mfma => mfmaOps := mfmaOps + 1
    | .scratch isLoad dstInv? =>
        scratchOps := scratchOps + 1
        if isLoad then
          if let some rng := dstInv? then
            if certAstEligible && certAstOps.size < 40 then
              certAstOps := certAstOps.push s!".invalidate {fmtCertRange rng}"
            else if certAstOps.size ≥ 40 then certAstEligible := false
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr =>
                  vregs := vregs.set! i none
                  vAligned := vAligned.set! i false
                  vIvStrides := vIvStrides.set! i []
                  vStage := vStage.set! i none
                  if anyParamSym then vSym := vSym.set! i none
              | .sgpr =>
                  sregs := sregs.set! i none
                  sAligned := sAligned.set! i false
                  sIvStrides := sIvStrides.set! i []
                  sStage := sStage.set! i none
                  if anyParamSym then sSym := sSym.set! i none
    | .mbcntLo dst =>
        let arr := (Array.range 64).map (fun i => UInt32.ofNat (min i 32))
        if regInArrayBounds dst then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".mbcntLo {fmtCertReg dst}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx (some arr)
              vAligned := vAligned.set! dst.idx false
              vIvStrides := vIvStrides.set! dst.idx []
              vStage := vStage.set! dst.idx none
              if anyParamSym then vSym := vSym.set! dst.idx none
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx (some arr)
              sAligned := sAligned.set! dst.idx false
              sIvStrides := sIvStrides.set! dst.idx []
              sStage := sStage.set! dst.idx none
              if anyParamSym then sSym := sSym.set! dst.idx none
    | .mbcntHi dst src2 =>
        let srcVal := evalOp vregs sregs src2
        let arr := match srcVal with
          | some v2 => (Array.range 64).map (fun i => v2[i]! + UInt32.ofNat (if i ≥ 32 then i - 32 else 0))
          | none => v0Arr
        if regInArrayBounds dst && srcVal.isSome then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".mbcntHi {fmtCertReg dst} {fmtCertOp src2}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx (some arr)
              vAligned := vAligned.set! dst.idx false
              vIvStrides := vIvStrides.set! dst.idx []
              vStage := vStage.set! dst.idx none
              if anyParamSym then vSym := vSym.set! dst.idx none
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx (some arr)
              sAligned := sAligned.set! dst.idx false
              sIvStrides := sIvStrides.set! dst.idx []
              sStage := sStage.set! dst.idx none
              if anyParamSym then sSym := sSym.set! dst.idx none
    | .mov dst src =>
        let v := evalOp vregs sregs src
        let symV := if anyParamSym then evalParamSymOp vSym sSym src else none
        let al := v.isSome && opIsAligned vAligned sAligned src
        let ivs := getOpIvs pc vIvStrides sIvStrides src
        let stg := getOpStage vStage sStage src
        if regInArrayBounds dst then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".mov {fmtCertReg dst} {fmtCertOp src}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx v
              vAligned := vAligned.set! dst.idx al
              vIvStrides := vIvStrides.set! dst.idx ivs
              vStage := vStage.set! dst.idx stg
              if anyParamSym then vSym := vSym.set! dst.idx symV
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx v
              sAligned := sAligned.set! dst.idx al
              sIvStrides := sIvStrides.set! dst.idx ivs
              sStage := sStage.set! dst.idx stg
              if anyParamSym then sSym := sSym.set! dst.idx symV
    | .readfirstlane dst src =>
        let v := (evalOp vregs sregs src).map (fun a => Array.replicate 64 a[0]!)
        let symV := if anyParamSym then evalParamSymOp vSym sSym src else none
        let al := v.isSome && opIsAligned vAligned sAligned src
        let ivs := getOpIvs pc vIvStrides sIvStrides src
        let stg := getOpStage vStage sStage src
        if regInArrayBounds dst then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".readfirstlane {fmtCertReg dst} {fmtCertOp src}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx v
              vAligned := vAligned.set! dst.idx al
              vIvStrides := vIvStrides.set! dst.idx ivs
              vStage := vStage.set! dst.idx stg
              if anyParamSym then vSym := vSym.set! dst.idx symV
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx v
              sAligned := sAligned.set! dst.idx al
              sIvStrides := sIvStrides.set! dst.idx ivs
              sStage := sStage.set! dst.idx stg
              if anyParamSym then sSym := sSym.set! dst.idx symV
    | .laneShuffle op dst src idx idx2 =>
        let v := match evalOp vregs sregs src with
          | some vs => evalAmdShuffleArr op vs (evalOp vregs sregs idx) (evalOp vregs sregs idx2)
          | none =>
              match op, src with
              | .readlane (some k), .reg ⟨.vgpr, vIdx⟩ =>
                  (laneSpills[(vIdx, k)]?).map (fun u => Array.replicate 64 u)
              | _, _ => none
        let ivs := getOpIvs pc vIvStrides sIvStrides src
        let stg := getOpStage vStage sStage src
        certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx v
              vAligned := vAligned.set! dst.idx false
              vIvStrides := vIvStrides.set! dst.idx ivs
              vStage := vStage.set! dst.idx stg
              if anyParamSym then vSym := vSym.set! dst.idx none
              laneSpills := eraseVgprLaneSpills laneSpills dst.idx
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx v
              sAligned := sAligned.set! dst.idx false
              sIvStrides := sIvStrides.set! dst.idx ivs
              sStage := sStage.set! dst.idx stg
              if anyParamSym then sSym := sSym.set! dst.idx none
              sgprMasks := eraseSgprPairMasks sgprMasks dst.idx
              savedExec := eraseSgprPairMasks savedExec dst.idx
    | .permlaneSwap is32 dst src =>
        let (vd', vs') :=
          match evalOp vregs sregs (.reg dst), evalOp vregs sregs (.reg src) with
          | some vd, some vs =>
              let (a, b) := evalPermlaneSwapArr is32 vd vs
              (some a, some b)
          | _, _ => (none, none)
        let ivs := mergeIvList (getOpIvs pc vIvStrides sIvStrides (.reg dst)) (getOpIvs pc vIvStrides sIvStrides (.reg src))
        certAstEligible := false
        if dst.kind == .vgpr && dst.idx < vregs.size then
          vregs := vregs.set! dst.idx vd'
          vAligned := vAligned.set! dst.idx false
          vIvStrides := vIvStrides.set! dst.idx ivs
          vStage := vStage.set! dst.idx none
          if anyParamSym then vSym := vSym.set! dst.idx none
          laneSpills := eraseVgprLaneSpills laneSpills dst.idx
        if src.kind == .vgpr && src.idx < vregs.size then
          vregs := vregs.set! src.idx vs'
          vAligned := vAligned.set! src.idx false
          vIvStrides := vIvStrides.set! src.idx ivs
          vStage := vStage.set! src.idx none
          if anyParamSym then vSym := vSym.set! src.idx none
          laneSpills := eraseVgprLaneSpills laneSpills src.idx
    | .binOp op dst a b =>
        let v := match evalOp vregs sregs a, evalOp vregs sregs b with
          | some va, some vb =>
              some ((Array.range 64).map (fun i => evalAmdBinOp op va[i]! vb[i]!))
          | _, _ => none
        let symV : Option (AmdSymExpr × Nat) :=
          if !anyParamSym then none
          else
            let pa := evalParamSymOp vSym sSym a
            let pb := evalParamSymOp vSym sSym b
            if pa.isNone && pb.isNone then none
            else match evalSymOrConcrete vregs sregs vSym sSym a, evalSymOrConcrete vregs sregs vSym sSym b with
              | some (sa, nA), some (sb, nB) =>
                  let sz := 1 + nA + nB
                  if sz ≤ 48 then some (.bin op sa sb, sz) else none
              | _, _ => none
        let ivA := getOpIvs pc vIvStrides sIvStrides a
        let ivB := getOpIvs pc vIvStrides sIvStrides b
        let stA := getOpStage vStage sStage a
        let stB := getOpStage vStage sStage b
        let (newIvs, newStg) : List (Nat × Nat) × Option (Nat × Nat) :=
          match op with
          | .add | .sub | .subrev =>
              (mergeIvList ivA ivB, match stA with | some s => some s | none => stB)
          | .lshl =>
              match b with
              | .lit sh => let f := 1 <<< (sh.toNat &&& 31); (scaleIvList ivA f, scaleStage stA f)
              | _ => ([], none)
          | .lshlrev =>
              match a with
              | .lit sh => let f := 1 <<< (sh.toNat &&& 31); (scaleIvList ivB f, scaleStage stB f)
              | _ => ([], none)
          | .mul =>
              match a, b with
              | _, .lit c => (scaleIvList ivA c.toNat, scaleStage stA c.toNat)
              | .lit c, _ => (scaleIvList ivB c.toNat, scaleStage stB c.toNat)
              | _, _ => ([], none)
          | .band =>
              match a, b with
              | _, .lit m =>
                  if inLp && !ivA.isEmpty && isStageMask m.toNat then ([], some (m.toNat + 1, 1))
                  else ([], none)
              | .lit m, _ =>
                  if inLp && !ivB.isEmpty && isStageMask m.toNat then ([], some (m.toNat + 1, 1))
                  else ([], none)
              | _, _ => ([], none)
          | .bor | .bxor =>
              (mergeIvList ivA ivB, match stA with | some s => some s | none => stB)
          | .lshr | .lshrrev | .minU | .minS | .maxU | .maxS | .mulHiU | .mulHiS
          | .ashr | .ashrrev | .bcnt | .bfrev | .clz | .ctz | .bnot | .absS => ([], none)
        let newAl :=
          if v.isNone then false
          else match op with
          | .add | .sub | .subrev | .mul =>
              opIsAligned vAligned sAligned a || opIsAligned vAligned sAligned b
          | _ => false
        if regInArrayBounds dst then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".binOp {fmtCertBinOp op} {fmtCertReg dst} {fmtCertOp a} {fmtCertOp b}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx v
              vAligned := vAligned.set! dst.idx newAl
              vIvStrides := vIvStrides.set! dst.idx newIvs
              vStage := vStage.set! dst.idx newStg
              if anyParamSym then vSym := vSym.set! dst.idx symV
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx v
              sAligned := sAligned.set! dst.idx newAl
              sIvStrides := sIvStrides.set! dst.idx newIvs
              sStage := sStage.set! dst.idx newStg
              if anyParamSym then sSym := sSym.set! dst.idx symV
    | .triOp op dst a b c =>
        let v := match evalOp vregs sregs a, evalOp vregs sregs b, evalOp vregs sregs c with
          | some va, some vb, some vc =>
              some ((Array.range 64).map (fun i => evalAmdTriOp op va[i]! vb[i]! vc[i]!))
          | _, _, _ => none
        let symV : Option (AmdSymExpr × Nat) :=
          if !anyParamSym then none
          else
            let pa := evalParamSymOp vSym sSym a
            let pb := evalParamSymOp vSym sSym b
            let pcSym := evalParamSymOp vSym sSym c
            if pa.isNone && pb.isNone && pcSym.isNone then none
            else match evalSymOrConcrete vregs sregs vSym sSym a,
                       evalSymOrConcrete vregs sregs vSym sSym b,
                       evalSymOrConcrete vregs sregs vSym sSym c with
              | some (sa, nA), some (sb, nB), some (sc, nC) =>
                  let sz := 1 + nA + nB + nC
                  if sz ≤ 48 then some (.tri op sa sb sc, sz) else none
              | _, _, _ => none
        let ivA := getOpIvs pc vIvStrides sIvStrides a
        let ivB := getOpIvs pc vIvStrides sIvStrides b
        let ivC := getOpIvs pc vIvStrides sIvStrides c
        let stA := getOpStage vStage sStage a
        let stB := getOpStage vStage sStage b
        let stC := getOpStage vStage sStage c
        let (newIvs, newStg) : List (Nat × Nat) × Option (Nat × Nat) :=
          match op with
          | .lshlAdd | .lshlOr =>
              match b with
              | .lit sh =>
                  let f := 1 <<< (sh.toNat &&& 31)
                  (mergeIvList (scaleIvList ivA f) ivC,
                   match scaleStage stA f with | some s => some s | none => stC)
              | _ => (ivC, stC)
          | .addLshl =>
              match c with
              | .lit sh =>
                  let f := 1 <<< (sh.toNat &&& 31)
                  let stAB := match stA with | some s => some s | none => stB
                  (scaleIvList (mergeIvList ivA ivB) f, scaleStage stAB f)
              | _ => ([], none)
          | .mad =>
              match a, b with
              | _, .lit k =>
                  (mergeIvList (scaleIvList ivA k.toNat) ivC,
                   match scaleStage stA k.toNat with | some s => some s | none => stC)
              | .lit k, _ =>
                  (mergeIvList (scaleIvList ivB k.toNat) ivC,
                   match scaleStage stB k.toNat with | some s => some s | none => stC)
              | _, _ => (ivC, stC)
          | .add3 | .or3 | .andOr =>
              let stAB := match stA with | some s => some s | none => stB
              (mergeIvList (mergeIvList ivA ivB) ivC, match stAB with | some s => some s | none => stC)
          | .addc =>
              match c with
              | .lit v =>
                  if v == 0 then (mergeIvList ivA ivB, match stA with | some s => some s | none => stB)
                  else ([], none)
              | _ => ([], none)
          | .bfi | .bfe | .alignbit | .perm | .med3U | .med3S => ([], none)
        let newAl :=
          if v.isNone then false
          else match op with
          | .add3 =>
              opIsAligned vAligned sAligned a || opIsAligned vAligned sAligned b || opIsAligned vAligned sAligned c
          | .lshlAdd =>
              opIsAligned vAligned sAligned a || opIsAligned vAligned sAligned c
          | .mad =>
              opIsAligned vAligned sAligned c
          | _ => false
        if regInArrayBounds dst then
          if certAstEligible && certAstOps.size < 40 then
            certAstOps := certAstOps.push s!".triOp {fmtCertTriOp op} {fmtCertReg dst} {fmtCertOp a} {fmtCertOp b} {fmtCertOp c}"
          else if certAstOps.size ≥ 40 then certAstEligible := false
        else certAstEligible := false
        match dst.kind with
        | .vgpr =>
            if dst.idx < vregs.size then
              vregs := vregs.set! dst.idx v
              vAligned := vAligned.set! dst.idx newAl
              vIvStrides := vIvStrides.set! dst.idx newIvs
              vStage := vStage.set! dst.idx newStg
              if anyParamSym then vSym := vSym.set! dst.idx symV
        | .sgpr =>
            if dst.idx < sregs.size then
              sregs := sregs.set! dst.idx v
              sAligned := sAligned.set! dst.idx newAl
              sIvStrides := sIvStrides.set! dst.idx newIvs
              sStage := sStage.set! dst.idx newStg
              if anyParamSym then sSym := sSym.set! dst.idx symV
    | .cmp isCmpx op signed dstMask a b =>
        match evalOp vregs sregs a, evalOp vregs sregs b with
        | some va, some vb =>
            let mut m : Nat := 0
            for i in [0:64] do
              if evalCmpLane op signed va[i]! vb[i]! then m := m ||| (1 <<< i)
            if isCmpx then
              execMask := execMask &&& m
              if dstMask != "exec" then
                sgprMasks := alistSet sgprMasks dstMask m
                sregs := syncSgprPairSregs sregs dstMask (some m)
            else
              sgprMasks := alistSet sgprMasks dstMask m
              sregs := syncSgprPairSregs sregs dstMask (some m)
        | _, _ =>
            hasDynamicBranch := true
            if dstMask != "exec" then
              sgprMasks := alistErase sgprMasks dstMask
              sregs := syncSgprPairSregs sregs dstMask none
    | .movMask64 dst src =>
        let d := trimStr dst
        let s := trimStr src
        if s == "exec" then
          savedExec := alistSet savedExec d execMask
          sgprMasks := alistSet sgprMasks d execMask
          sregs := syncSgprPairSregs sregs d (some execMask)
        else if d == "exec" then
          execMask := (lookupMask execMask savedExec sgprMasks sregs s).getD fullWaveMask64
        else
          match lookupMask execMask savedExec sgprMasks sregs s with
          | some m =>
              sgprMasks := alistSet sgprMasks d m
              sregs := syncSgprPairSregs sregs d (some m)
          | none =>
              sgprMasks := alistErase sgprMasks d
              sregs := syncSgprPairSregs sregs d none
    | .movExecHalf isHi val =>
        let lo32 := execMask &&& 0xFFFFFFFF
        let hi32 := (execMask >>> 32) &&& 0xFFFFFFFF
        execMask := if isHi then lo32 ||| (val.toNat <<< 32) else val.toNat ||| (hi32 <<< 32)
    | .saveExecAnd saveDst predSrc =>
        let sd := trimStr saveDst
        savedExec := alistSet savedExec sd execMask
        sgprMasks := alistSet sgprMasks sd execMask
        sregs := syncSgprPairSregs sregs sd (some execMask)
        if let some pm := lookupMask execMask savedExec sgprMasks sregs predSrc then
          execMask := execMask &&& pm
    | .notMask64 dst src =>
        let d := trimStr dst
        match lookupMask execMask savedExec sgprMasks sregs src with
        | some v0 =>
            let res := fullWaveMask64 ^^^ (v0 &&& fullWaveMask64)
            if d == "exec" then execMask := res
            else
              sgprMasks := alistSet sgprMasks d res
              sregs := syncSgprPairSregs sregs d (some res)
        | none =>
            if d != "exec" then
              sgprMasks := alistErase sgprMasks d
              sregs := syncSgprPairSregs sregs d none
    | .maskBinOp op dst a b =>
        let d := trimStr dst
        match lookupMask execMask savedExec sgprMasks sregs a, lookupMask execMask savedExec sgprMasks sregs b with
        | some v0, some v1 =>
            let res := match op with
              | .band   => (v0 &&& v1) &&& fullWaveMask64
              | .bor    => (v0 ||| v1) &&& fullWaveMask64
              | .bxor   => (v0 ^^^ v1) &&& fullWaveMask64
              | .bandn2 => (v0 &&& (fullWaveMask64 ^^^ (v1 &&& fullWaveMask64))) &&& fullWaveMask64
            if d == "exec" then execMask := res
            else
              sgprMasks := alistSet sgprMasks d res
              sregs := syncSgprPairSregs sregs d (some res)
        | _, _ =>
            if d == "exec" && op == .bor then
              if let some m := alistGet savedExec (trimStr a) then execMask := execMask ||| m
              if let some m := alistGet savedExec (trimStr b) then execMask := execMask ||| m
            else if d != "exec" then
              sgprMasks := alistErase sgprMasks d
              sregs := syncSgprPairSregs sregs d none
    | .dsMem opcode w kind addrOp offs dstInv? =>
        let isTr := isDsTransposeOp opcode
        match kind with
        | .store =>
            dsWriteOps := dsWriteOps + 1
            seenAnyLdsWrite := true
        | .load => dsReadOps := dsReadOps + 1
        | .atomic =>
            dsAtomicOps := dsAtomicOps + 1
            seenAnyLdsWrite := true
        if isTr then
          dsTransposeOps := dsTransposeOps + 1
          if arch == .cdna3 then
            errors := errors.push s!"CDNA4-only transpose LDS instruction `{opcode}` at pc={pc} is unsupported on CDNA3 (gfx942)"
        match evalOp vregs sregs addrOp with
        | none =>
            sitesTotal := sitesTotal + 1
            if kind == .store || kind == .atomic then hasUnknownLdsWrite := true
            if anyParamSym && parametricSites.size < 64 then
              if let some (symE, _) := evalParamSymOp vSym sSym addrOp then
                let o0 := offs.headD 0
                let alignReq := max 1 w.bytesPerAccess
                let modCyc := arch.bankCycleBytes
                let isPer := symE.isPeriodicMod256
                match symE.paramVars? with
                | some [pname] =>
                    let evalLaneAt (pVal : Nat) (l : Fin 64) : Nat :=
                      ((symE.evalWithParam pVal l.val).toNat + o0) % 0x100000000
                    let allAlignedAt (pVal : Nat) : Bool := Id.run do
                      for li in [0:64] do
                        if execMask.testBit li then
                          if (((symE.evalWithParam pVal li).toNat + o0) % alignReq) != 0 then return false
                      return true
                    let paramStep :=
                      (([1, 2, 4, 8, 16] : List Nat).find? (fun s => allAlignedAt (modCyc + s))).getD (max 4 alignReq)
                    let effPeriod : Nat :=
                      if !isPer then modCyc
                      else
                        let mulG := min modCyc (symE.paramMulPow2 pname)
                        let baseP := max paramStep (modCyc / max 1 mulG)
                        if symE.isAdditiveUniformInParam pname then
                          if mulG ≥ 4 then paramStep else min baseP (max paramStep 4)
                        else baseP
                    let analysis := analyzeAmdSymbolicParam pname arch kind w execMask evalLaneAt paramStep effPeriod
                    let preStr :=
                      if isPer then analysis.precondition
                      else analysis.precondition ++ " (bounded sample — non-periodic op on param)"
                    let affCol? : Option (Nat × Nat) :=
                      if isPer then
                        let base0 := evalLaneAt modCyc ⟨0, by decide⟩
                        let v0 := evalLaneAt modCyc ⟨1, by decide⟩
                        let v1 := evalLaneAt (modCyc + 1) ⟨1, by decide⟩
                        if v1 > v0 then
                          let sc := v1 - v0
                          let ok := Id.run do
                            for pvTest in ([modCyc, modCyc + 1, modCyc + 4, modCyc + 8] : List Nat) do
                              for li in [0:64] do
                                if ((symE.evalWithParam pvTest li).toNat + o0) % 0x100000000 != (base0 + li * (pvTest * sc)) % 0x100000000 then
                                  return false
                            return true
                          if ok then some (base0, sc) else none
                        else none
                      else none
                    let goodSample? : Option (Nat × Array Nat) :=
                      match analysis.goodResidues.head? with
                      | some r0 =>
                          let p0 := r0 + analysis.modulus
                          some (p0, (Array.range 64).map fun li =>
                            ((symE.evalWithParam p0 li).toNat + o0) % 0x100000000)
                      | none => none
                    parametricSites := parametricSites.push {
                      pc := pc, opcode := opcode, width := w, isStore := (kind == .store), offset := o0,
                      activeMask := execMask, activeLanes := popcount64 execMask, inLoop := inLp,
                      paramName := analysis.paramName, modulus := analysis.modulus,
                      alignStep := analysis.alignStep, verdict := analysis.verdict,
                      precondition := preStr, goodResidues := analysis.goodResidues,
                      badResidues := analysis.badResidues, worstWay := analysis.worstWay,
                      worstWitness := analysis.worstWitness, sourceFile := curSourceFile,
                      sourceLine := curSourceLine, kind := kind, sampleGoodAddrs? := goodSample?,
                      affineColBase? := affCol?, periodicityProved := isPer, param2Name := none
                    }
                | some [p1, p2] =>
                    let eval2 (v1 v2 : Nat) (l : Fin 64) : Nat :=
                      ((symE.evalWithParam2 p1 p2 v1 v2 l.val).toNat + o0) % 0x100000000
                    let al1 (v : Nat) : Bool := Id.run do
                      for li in [0:64] do
                        if execMask.testBit li then
                          if (((symE.evalWithParam2 p1 p2 v modCyc li).toNat + o0) % alignReq) != 0 then return false
                      return true
                    let al2 (v : Nat) : Bool := Id.run do
                      for li in [0:64] do
                        if execMask.testBit li then
                          if (((symE.evalWithParam2 p1 p2 modCyc v li).toNat + o0) % alignReq) != 0 then return false
                      return true
                    let step1 := (([1, 2, 4, 8, 16] : List Nat).find? (fun s => al1 (modCyc + s))).getD (max 4 alignReq)
                    let step2 := (([1, 2, 4, 8, 16] : List Nat).find? (fun s => al2 (modCyc + s))).getD (max 4 alignReq)
                    let effP1 : Nat :=
                      if !isPer then modCyc
                      else
                        let g1 := min modCyc (symE.paramMulPow2 p1)
                        let bp := max step1 (modCyc / max 1 g1)
                        if symE.isAdditiveUniformInParam p1 then (if g1 ≥ 4 then step1 else min bp (max step1 4))
                        else bp
                    let effP2 : Nat :=
                      if !isPer then modCyc
                      else
                        let g2 := min modCyc (symE.paramMulPow2 p2)
                        let bp := max step2 (modCyc / max 1 g2)
                        if symE.isAdditiveUniformInParam p2 then (if g2 ≥ 4 then step2 else min bp (max step2 4))
                        else bp
                    let maxAx := if isPer then 16 else 4
                    let a2 := analyzeAmdSymbolicParam2 p1 p2 arch kind w execMask eval2 step1 step2 effP1 effP2 maxAx
                    let preStr :=
                      if isPer then a2.precondition
                      else a2.precondition ++ " (bounded sample — non-periodic op on param)"
                    parametricSites := parametricSites.push {
                      pc := pc, opcode := opcode, width := w, isStore := (kind == .store), offset := o0,
                      activeMask := execMask, activeLanes := popcount64 execMask, inLoop := inLp,
                      paramName := p1, modulus := a2.modulus,
                      alignStep := a2.step1, verdict := a2.verdict,
                      precondition := preStr, goodResidues := [], badResidues := [],
                      worstWay := a2.worstWay, worstWitness := a2.worstWitness.map Prod.fst,
                      sourceFile := curSourceFile, sourceLine := curSourceLine,
                      kind := kind, sampleGoodAddrs? := none, affineColBase? := none,
                      periodicityProved := isPer, param2Name := some p2
                    }
                | _ => pure ()
            if kind == .load || kind == .atomic then
              if let some rng := dstInv? then
                if certAstEligible && certAstOps.size < 40 then
                  certAstOps := certAstOps.push s!".invalidate {fmtCertRange rng}"
                else if certAstOps.size ≥ 40 then certAstEligible := false
        | some va =>
            let addrAligned := opIsAligned vAligned sAligned addrOp
            let activeLanes := popcount64 execMask
            let align := widthAlign w
            let rawIvs := getOpIvs pc vIvStrides sIvStrides addrOp
            let rawStg := if inLp then getOpStage vStage sStage addrOp else none
            let (s1, _, stN, stStride, ivListOut, stModOut) := activeSweepParams rawIvs rawStg
            let deltas := boundedMultiIvDeltas ivListOut stN stStride
            let mut siteBaseBcf := true
            match offs with
            | [o0, o1] =>
                sitesTotal := sitesTotal + 1
                sitesSliced := sitesSliced + 1
                if activeLanes < 64 then maskedSites := maskedSites + 1
                let addrFn0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0) % 0x100000000
                let addrFn1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1) % 0x100000000
                let (baseBcf, _, _) := fastMaskedAmdDualLdsStats arch kind w execMask addrFn0 addrFn1
                siteBaseBcf := baseBcf
                let mut bcf := true
                let mut mw : Nat := 1
                let mut ex : Nat := 0
                for delta in deltas do
                  let af0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0 + delta) % 0x100000000
                  let af1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1 + delta) % 0x100000000
                  let (b1, m1, e1) := fastMaskedAmdDualLdsStats arch kind w execMask af0 af1
                  bcf := bcf && b1
                  if m1 > mw then mw := m1
                  if e1 > ex then ex := e1
                let mut alOk := true
                if align > 1 then
                  for i in [0:64] do
                    if execMask.testBit i &&
                        (((va[i]!.toNat + o0) % align != 0) || ((va[i]!.toNat + o1) % align != 0)) then
                      alOk := false
                if !alOk then
                  sitesMis := sitesMis + 1
                  errors := errors.push s!"Misaligned LDS `{opcode}` at pc={pc} (offset0={o0}, offset1={o1}, required {align}B alignment)"
                let mut bOk := true
                let mut bMaxEnd : Option Nat := none
                if !hasDynamicBranch && !isMultiWave then
                  for st in [0:stN] do
                    let delta := st * stStride
                    let af0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0 + delta) % 0x100000000
                    let af1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1 + delta) % 0x100000000
                    let (ok0, me0) := checkLdsAddrsBounds ldsBytes execMask w.bytesPerAccess af0
                    let (ok1, me1) := checkLdsAddrsBounds ldsBytes execMask w.bytesPerAccess af1
                    if !ok0 then
                      bOk := false
                      bMaxEnd := some (max (bMaxEnd.getD 0) (me0.getD 0))
                    if !ok1 then
                      bOk := false
                      bMaxEnd := some (max (bMaxEnd.getD 0) (me1.getD 0))
                if !bOk then
                  ldsBoundsViolations := ldsBoundsViolations + 1
                  errors := errors.push s!"LDS out-of-bounds access at pc={pc} `{opcode}` (dual offsets {o0}/{o1}): max end byte {bMaxEnd.getD 0} exceeds static LDS size {ldsBytes}B"
                let mut uninit := false
                let mut wCol := false
                if kind == .store || kind == .atomic then
                  if kind == .store then
                    let c0 := !(fastMaskedAmdLdsWriteCollisionStats w execMask addrFn0).1
                    let c1 := !(fastMaskedAmdLdsWriteCollisionStats w execMask addrFn1).1
                    wCol := c0 || c1
                  for st in [0:stN] do
                    let delta := st * stStride
                    let af0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0 + delta) % 0x100000000
                    let af1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1 + delta) % 0x100000000
                    writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af0
                    writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af1
                  if s1 > 0 && ldsBytes > 0 then
                    let k1Lim := min 64 (ldsBytes / s1 + 1)
                    for k1 in [1:k1Lim] do
                      let af0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0 + k1 * s1) % 0x100000000
                      let af1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1 + k1 * s1) % 0x100000000
                      writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af0
                      writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af1
                else if seenBarrierAfterWrite && !hasUnknownLdsWrite && !isMultiWave && !hasDynamicBranch && ldsBytes > 0 then
                  if !(checkWordsWritten writtenWords execMask w.bytesPerAccess addrFn0) ||
                     !(checkWordsWritten writtenWords execMask w.bytesPerAccess addrFn1) then
                    uninit := true
                    ldsUninitReads := ldsUninitReads + 1
                    errors := errors.push s!"Uninitialized LDS read after s_barrier at pc={pc} `{opcode}` (dual offsets {o0}/{o1}): active lane reads unwritten LDS word"
                if bcf then sitesBcf := sitesBcf + 1
                else
                  sitesConf := sitesConf + 1
                  if inLp then sitesHotConf := sitesHotConf + 1
                  let kindLbl := match kind with | .store => "store" | .load => "load" | .atomic => "atomic"
                  errors := errors.push s!"LDS {mw}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={pc} `{opcode}` ({amdWidthStr w}, dual offsets {o0}/{o1})"
                let sampleArr0 : Array Nat :=
                  (Array.range 64).map (fun i => (va[i]!.toNat + o0) % 0x100000000)
                let sampleArr1 : Array Nat :=
                  (Array.range 64).map (fun i => (va[i]!.toNat + o1) % 0x100000000)
                sites := sites.push {
                  pc := pc, opcode := opcode, width := w, isStore := (kind == .store), kind := kind,
                  accessBytes := w.bytesPerAccess * 2, offset := o0, offset1 := some o1,
                  maxWay := mw, excessWavefronts := ex,
                  bankConflictFree := bcf, aligned := alOk,
                  activeMask := execMask, activeLanes := activeLanes, inLoop := inLp,
                  sampleAddrs := sampleArr0, sampleAddrs1 := sampleArr1,
                  sourceFile := curSourceFile, sourceLine := curSourceLine,
                  loopDepth := lpDepth,
                  boundsOk := bOk, boundsViolationMaxEnd := bMaxEnd,
                  uninitRead := uninit, isDirectLds := false, isTranspose := isTr,
                  writeCollision := wCol, ivStrides := ivListOut, stageMod := stModOut,
                  hasAlignedBase := addrAligned
                }
            | _ =>
                for off in offs do
                  sitesTotal := sitesTotal + 1
                  sitesSliced := sitesSliced + 1
                  if activeLanes < 64 then maskedSites := maskedSites + 1
                  let sampleArr : Array Nat :=
                    (Array.range 64).map (fun i => (va[i]!.toNat + off) % 0x100000000)
                  let addrFn : Fin 64 → Nat := fun l => sampleArr[l.val]!
                  let (baseBcf, baseMw, baseEx) := fastMaskedAmdLdsStatsArr arch kind w execMask sampleArr
                  siteBaseBcf := siteBaseBcf && baseBcf
                  let mut bcf := true
                  let mut mw : Nat := 1
                  let mut ex : Nat := 0
                  let mut addrsBuf : Array Nat := Array.replicate 64 0
                  for delta in deltas do
                    let (b1, m1, e1) :=
                      if delta == 0 then (baseBcf, baseMw, baseEx)
                      else Id.run do
                        let mut buf := addrsBuf
                        for li in [0:64] do
                          if execMask.testBit li then
                            buf := buf.set! li ((sampleArr[li]! + delta) % 0x100000000)
                        return fastMaskedAmdLdsStatsArr arch kind w execMask buf
                    bcf := bcf && b1
                    if m1 > mw then mw := m1
                    if e1 > ex then ex := e1
                  let mut alOk := true
                  if align > 1 then
                    for i in [0:64] do
                      if execMask.testBit i && sampleArr[i]! % align != 0 then
                        alOk := false
                  if !alOk then
                    sitesMis := sitesMis + 1
                    errors := errors.push s!"Misaligned LDS `{opcode}` at pc={pc} (offset={off}, required {align}B alignment)"
                  let mut bOk := true
                  let mut bMaxEnd : Option Nat := none
                  if !hasDynamicBranch && !isMultiWave then
                    for st in [0:stN] do
                      let delta := st * stStride
                      let af : Fin 64 → Nat := fun l => (va[l.val]!.toNat + off + delta) % 0x100000000
                      let (ok0, me0) := checkLdsAddrsBounds ldsBytes execMask w.bytesPerAccess af
                      if !ok0 then
                        bOk := false
                        bMaxEnd := some (max (bMaxEnd.getD 0) (me0.getD 0))
                  if !bOk then
                    ldsBoundsViolations := ldsBoundsViolations + 1
                    errors := errors.push s!"LDS out-of-bounds access at pc={pc} `{opcode}` (offset={off}): max end byte {bMaxEnd.getD 0} exceeds static LDS size {ldsBytes}B"
                  let mut uninit := false
                  let mut wCol := false
                  if kind == .store || kind == .atomic then
                    if kind == .store then
                      wCol := !(fastMaskedAmdLdsWriteCollisionStats w execMask addrFn).1
                    for st in [0:stN] do
                      let delta := st * stStride
                      let af : Fin 64 → Nat := fun l => (va[l.val]!.toNat + off + delta) % 0x100000000
                      writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af
                    if s1 > 0 && ldsBytes > 0 then
                      let k1Lim := min 64 (ldsBytes / s1 + 1)
                      for k1 in [1:k1Lim] do
                        let af : Fin 64 → Nat := fun l => (va[l.val]!.toNat + off + k1 * s1) % 0x100000000
                        writtenWords := markWordsWritten writtenWords execMask w.bytesPerAccess af
                  else if seenBarrierAfterWrite && !hasUnknownLdsWrite && !isMultiWave && !hasDynamicBranch && ldsBytes > 0 then
                    if !(checkWordsWritten writtenWords execMask w.bytesPerAccess addrFn) then
                      uninit := true
                      ldsUninitReads := ldsUninitReads + 1
                      errors := errors.push s!"Uninitialized LDS read after s_barrier at pc={pc} `{opcode}` (offset={off}): active lane reads unwritten LDS word"
                  if bcf then sitesBcf := sitesBcf + 1
                  else
                    sitesConf := sitesConf + 1
                    if inLp then sitesHotConf := sitesHotConf + 1
                    let kindLbl := match kind with | .store => "store" | .load => "load" | .atomic => "atomic"
                    errors := errors.push s!"LDS {mw}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={pc} `{opcode}` ({amdWidthStr w})"
                  sites := sites.push {
                    pc := pc, opcode := opcode, width := w, isStore := (kind == .store), kind := kind,
                    accessBytes := w.bytesPerAccess, offset := off,
                    maxWay := mw, excessWavefronts := ex,
                    bankConflictFree := bcf, aligned := alOk,
                    activeMask := execMask, activeLanes := activeLanes, inLoop := inLp,
                    sampleAddrs := sampleArr,
                    sourceFile := curSourceFile, sourceLine := curSourceLine,
                    loopDepth := lpDepth,
                    boundsOk := bOk, boundsViolationMaxEnd := bMaxEnd,
                    uninitRead := uninit, isDirectLds := false, isTranspose := isTr,
                    writeCollision := wCol, ivStrides := ivListOut, stageMod := stModOut,
                    hasAlignedBase := addrAligned
                  }
            if siteBaseBcf && (offs.length == 1 || offs.length == 2) && certAstEligible && certAstOps.size < 40 then
              let kindCtor := match kind with | .store => ".store" | .load => ".load" | .atomic => ".atomic"
              certAstOps := certAstOps.push
                s!".dsMem {fmtCertWidth w} {kindCtor} {fmtCertOp addrOp} {fmtCertNatList offs} {fmtCertOptRange dstInv?}"
              certAstHasBcfSite := true
            else if kind == .load || kind == .atomic then
              if let some rng := dstInv? then
                if certAstEligible && certAstOps.size < 40 then
                  certAstOps := certAstOps.push s!".invalidate {fmtCertRange rng}"
                else if certAstOps.size ≥ 40 then certAstEligible := false
        if kind == .load || kind == .atomic then
          if let some rng := dstInv? then
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr =>
                  vregs := vregs.set! i none
                  vAligned := vAligned.set! i false
                  vIvStrides := vIvStrides.set! i []
                  vStage := vStage.set! i none
                  if anyParamSym then vSym := vSym.set! i none
              | .sgpr =>
                  sregs := sregs.set! i none
                  sAligned := sAligned.set! i false
                  sIvStrides := sIvStrides.set! i []
                  sStage := sStage.set! i none
                  if anyParamSym then sSym := sSym.set! i none
    | .globalMem opcode eb isStore addrOp off dstInv? =>
        globalMemOps := globalMemOps + 1
        if let some va := evalOp vregs sregs addrOp then
          let effU32 := va.map (fun a => a + UInt32.ofNat off)
          if !isUniform64 effU32 then
            let effNat := effU32.map (fun a => a.toNat)
            let lb := arch.cacheLineBytes
            let distinct := fastDistinctCacheLines lb effNat eb
            let ideal := max 1 ((64 * eb + lb - 1) / lb)
            let coal := distinct ≤ ideal
            if distinct > ideal * 2 then
              warnings := warnings.push s!"Uncoalesced global access at pc={pc} `{opcode}` ({eb}B/lane): {distinct} {lb}B cache lines (ideal {ideal})"
            globalSites := globalSites.push {
              pc := pc, opcode := opcode, accessBytes := eb,
              distinctCacheLines64 := distinct, idealCacheLines64 := ideal, coalesced := coal
            }
        if !isStore then
          if let some rng := dstInv? then
            if certAstEligible && certAstOps.size < 40 then
              certAstOps := certAstOps.push s!".invalidate {fmtCertRange rng}"
            else if certAstOps.size ≥ 40 then certAstEligible := false
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr =>
                  vregs := vregs.set! i none
                  vAligned := vAligned.set! i false
                  vIvStrides := vIvStrides.set! i []
                  vStage := vStage.set! i none
                  if anyParamSym then vSym := vSym.set! i none
              | .sgpr =>
                  sregs := sregs.set! i none
                  sAligned := sAligned.set! i false
                  sIvStrides := sIvStrides.set! i []
                  sStage := sStage.set! i none
                  if anyParamSym then sSym := sSym.set! i none
    | .invalidate rng =>
        if certAstEligible && certAstOps.size < 40 then
          certAstOps := certAstOps.push s!".invalidate {fmtCertRange rng}"
        else if certAstOps.size ≥ 40 then certAstEligible := false
        let kernLoad? := parseKernargLoad? rawLine
        for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
          let restoredConst := findConstReg rng.kind i
          let restoredAlign := hasAlignedReg rng.kind i
          match rng.kind with
          | .vgpr =>
              match restoredConst with
              | some val =>
                  vregs := vregs.set! i (some (Array.replicate 64 (UInt32.ofNat val)))
                  vAligned := vAligned.set! i false
              | none =>
                  if restoredAlign then
                    vregs := vregs.set! i (some zeroArr)
                    vAligned := vAligned.set! i true
                  else
                    vregs := vregs.set! i none
                    vAligned := vAligned.set! i false
              if anyParamSym then vSym := vSym.set! i none
              vIvStrides := vIvStrides.set! i []
              vStage := vStage.set! i none
              if writelaneHit?.isNone then
                laneSpills := eraseVgprLaneSpills laneSpills i
          | .sgpr =>
              match restoredConst with
              | some val =>
                  sregs := sregs.set! i (some (Array.replicate 64 (UInt32.ofNat val)))
                  sAligned := sAligned.set! i false
                  if anyParamSym then sSym := sSym.set! i none
              | none =>
                  if restoredAlign then
                    sregs := sregs.set! i (some zeroArr)
                    sAligned := sAligned.set! i true
                    if anyParamSym then sSym := sSym.set! i none
                  else
                    sregs := sregs.set! i none
                    sAligned := sAligned.set! i false
                    match kernLoad? with
                    | some (_, kName) =>
                        anyParamSym := true
                        let nm := if i == rng.lo then kName else s!"{kName}_w{i - rng.lo}"
                        sSym := sSym.set! i (some (.param nm, 1))
                    | none =>
                        if anyParamSym then sSym := sSym.set! i none
              sIvStrides := sIvStrides.set! i []
              sStage := sStage.set! i none
              sgprMasks := eraseSgprPairMasks sgprMasks i
              savedExec := eraseSgprPairMasks savedExec i

    -- Synchronize 64-bit `EXEC` changes into the string-free `AmdCertInstr` AST
    if execMask != prevExecMask then
      let lo32 := execMask &&& 0xFFFFFFFF
      let hi32 := (execMask >>> 32) &&& 0xFFFFFFFF
      if certAstEligible && certAstOps.size + 2 ≤ 40 then
        certAstOps := certAstOps.push s!".movExecHalf false {lo32}"
        certAstOps := certAstOps.push s!".movExecHalf true {hi32}"
      else
        certAstEligible := false

  -- Compute hot-loop impact tier & priority score using full-kernel op counts
  let ldsOps := dsReadOps + dsWriteOps + dsAtomicOps + bufferLdsOps
  sites := sites.map fun s =>
    let (tier, score) :=
      if !s.boundsOk || s.uninitRead || !s.aligned || s.writeCollision then
        ("correctness", 1000)
      else if s.excessWavefronts == 0 then
        ("clean", 0)
      else if s.loopDepth == 0 then
        ("epilogue/init", 10 + s.excessWavefronts)
      else if globalMemOps ≥ 2 * ldsOps && mfmaOps == 0 then
        ("likely-hbm-bound", 25 + s.excessWavefronts)
      else
        ("hot-loop", 100 * s.loopDepth + 10 * s.excessWavefronts)
    { s with impactTier := tier, priorityScore := score }

  if scratchOps > 0 || metaInfo.scratch > 0 then
    warnings := warnings.push s!"Scratch/register spill activity: {scratchOps} scratch ops, {metaInfo.scratch}B private segment"

  let assumptions : Array String :=
    (constArgs.map (fun p => s!"{p.1}={p.2}") ++
     alignedArgs.map (fun p => s!"{p.1}%{p.2}=0")).toArray

  return ({
    name := name, arch := arch, isaLines := lines.size,
    staticLdsBytes := ldsBytes, scratchBytes := metaInfo.scratch,
    vgprCount := metaInfo.vgpr, sgprCount := metaInfo.sgpr,
    dsReadOps := dsReadOps, dsWriteOps := dsWriteOps, dsTransposeOps := dsTransposeOps,
    globalMemOps := globalMemOps, bufferLdsOps := bufferLdsOps,
    mfmaOps := mfmaOps, scratchOps := scratchOps,
    ldsSitesTotal := sitesTotal, ldsSitesSliced := sitesSliced,
    ldsSitesBcf := sitesBcf, ldsSitesConf := sitesConf,
    ldsSitesHotConf := sitesHotConf, ldsSitesMisaligned := sitesMis,
    maskedSites := maskedSites, sites := sites, globalSites := globalSites,
    errors := errors, warnings := warnings,
    ldsBoundsViolations := ldsBoundsViolations,
    ldsUninitReads := ldsUninitReads,
    directLdsSitesTotal := directLdsSitesTotal,
    directLdsSitesSliced := directLdsSitesSliced,
    certAstOps := certAstOps,
    certAstHasBcfSite := certAstHasBcfSite,
    certAstEligible := certAstEligible,
    dsAtomicOps := dsAtomicOps,
    unmodeledLdsOps := unmodeledLdsOps,
    assumptions := assumptions,
    constAssumptions := constArgs,
    alignedAssumptions := alignedArgs,
    parametricSites := parametricSites
  }, sawStaticWaveSkip)

/-- Fast array-backed runtime audit of a single AMDGPU kernel (exact parity with `stepAmdInstr`
    and `fastMaskedAmdLdsStats`), with wave-specialization live-wavefront probing (`waveIdx = 0..7`),
    static LDS bounds, cross-`s_barrier` read-before-write, direct-to-LDS DMA, CDNA4 transpose,
    multi-IV & ring-buffer periodicity, DWARF `.loc` mapping, hot-loop impact ranking, and
    string-free `AmdCertInstr` AST capture. -/
def auditAmdKernelLines (name : String) (arch : AmdGpuArch) (metaInfo : AmdKernelMeta)
    (lines : Array String) (fileTable : Std.HashMap Nat String := {})
    (constArgs : List (String × Nat) := [])
    (alignedArgs : List (String × Nat) := []) : AmdKernelResult := Id.run do
  let instrs := lines.map parseAmdLine
  let loopInfo := computeLoopAnalysis instrs lines
  let (res0, sawWaveSkip) := auditAmdKernelLinesWave name arch metaInfo lines instrs loopInfo fileTable constArgs alignedArgs 0
  let hasDeadSite := res0.sites.any (fun s => s.activeLanes == 0)
  if !sawWaveSkip && !hasDeadSite then
    return res0
  -- Wave-specialization probing: re-simulate consumer wavefronts `waveIdx = 1..7` so blocks
  -- guarded by `v0 >= 64` / `wave_id >= 1` (`s_and_saveexec_b64` + `s_cbranch_execz` or
  -- `s_cmp_ge_u32` + `s_cbranch_scc0`) are verified on their live wavefronts instead of dead wave 0.
  let mut siteMap : Std.HashMap (Nat × Nat) AmdSiteResult := {}
  let mut siteKeys : Array (Nat × Nat) := #[]
  for s in res0.sites do
    let key := (s.pc, s.offset)
    if !siteMap.contains key then siteKeys := siteKeys.push key
    siteMap := siteMap.insert key s
  let mut extraErrors : Array String := #[]
  let mut extraTotal : Nat := 0
  let mut extraSliced : Nat := 0
  let mut extraDirectTotal : Nat := 0
  let mut extraDirectSliced : Nat := 0
  for wi in [1:8] do
    let (rw, _) := auditAmdKernelLinesWave name arch metaInfo lines instrs loopInfo fileTable constArgs alignedArgs wi
    for s in rw.sites do
      if s.activeLanes == 0 then continue
      let key := (s.pc, s.offset)
      match siteMap[key]? with
      | none =>
          siteKeys := siteKeys.push key
          siteMap := siteMap.insert key s
          extraTotal := extraTotal + 1
          extraSliced := extraSliced + 1
          if s.isDirectLds then
            extraDirectTotal := extraDirectTotal + 1
            extraDirectSliced := extraDirectSliced + 1
          if !s.bankConflictFree then
            let kindLbl := match s.kind with | .store => "store" | .load => "load" | .atomic => "atomic"
            extraErrors := extraErrors.push s!"LDS {s.maxWay}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={s.pc} `{s.opcode}` ({amdWidthStr s.width}, wave={wi})"
          if !s.aligned then
            extraErrors := extraErrors.push s!"Misaligned LDS `{s.opcode}` at pc={s.pc} (offset={s.offset}, wave={wi})"
      | some prev =>
          if prev.activeLanes == 0 then
            siteMap := siteMap.insert key s
            if !s.bankConflictFree then
              let kindLbl := match s.kind with | .store => "store" | .load => "load" | .atomic => "atomic"
              extraErrors := extraErrors.push s!"LDS {s.maxWay}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={s.pc} `{s.opcode}` ({amdWidthStr s.width}, wave={wi})"
            if !s.aligned then
              extraErrors := extraErrors.push s!"Misaligned LDS `{s.opcode}` at pc={s.pc} (offset={s.offset}, wave={wi})"
  let mergedSites : Array AmdSiteResult :=
    (siteKeys.filterMap (fun k => siteMap[k]?)).qsort (fun a b => a.pc < b.pc || (a.pc == b.pc && a.offset < b.offset))
  let mut bcf := 0
  let mut conf := 0
  let mut hotConf := 0
  let mut mis := 0
  let mut masked := 0
  for s in mergedSites do
    if s.activeLanes < 64 then masked := masked + 1
    if !s.aligned then mis := mis + 1
    if s.bankConflictFree then bcf := bcf + 1
    else
      conf := conf + 1
      if s.inLoop then hotConf := hotConf + 1
  return { res0 with
    ldsSitesTotal := res0.ldsSitesTotal + extraTotal,
    ldsSitesSliced := res0.ldsSitesSliced + extraSliced,
    ldsSitesBcf := bcf,
    ldsSitesConf := conf,
    ldsSitesHotConf := hotConf,
    ldsSitesMisaligned := mis,
    maskedSites := masked,
    sites := mergedSites,
    errors := res0.errors ++ extraErrors,
    directLdsSitesTotal := res0.directLdsSitesTotal + extraDirectTotal,
    directLdsSitesSliced := res0.directLdsSitesSliced + extraDirectSliced
  }

/-- Detect CDNA3 (`gfx942`) vs CDNA4 (`gfx950`) from `.amdgcn_target` or ISA text. -/
def detectAmdArch (text : String) : AmdGpuArch :=
  if fastHasSub text "gfx950" || fastHasSub text "GFX950" ||
     fastHasSub text "cdna4"  || fastHasSub text "CDNA4"  ||
     fastHasSub text "mi350"  || fastHasSub text "MI350"  ||
     fastHasSub text "mi355"  || fastHasSub text "MI355" then
    .cdna4
  else
    .cdna3

private def leadingSpaces (s : String) : Nat := Id.run do
  let n := s.utf8ByteSize
  let mut i := 0
  while i < n && fastByteAt s i == ' '.toUInt8 do
    i := i + 1
  return i

private def unquoteYaml (s : String) : String :=
  let t := trimStr s
  let t := if t.startsWith "'" || t.startsWith "\"" then (t.drop 1).toString else t
  let t := if t.endsWith "'" || t.endsWith "\"" then (t.dropEnd 1).toString else t
  trimStr t

private def parseAmdYamlMeta (lines : Array String) : Std.HashMap String AmdKernelMeta := Id.run do
  let mut metaMap : Std.HashMap String AmdKernelMeta := {}
  let mut curKey : Option String := none
  let mut curMeta : AmdKernelMeta := {}
  let mut inMeta := false
  let flush (m : Std.HashMap String AmdKernelMeta) (k? : Option String) (v : AmdKernelMeta) :=
    match k? with
    | some k => if k.startsWith "__pending" then m else m.insert k v
    | none => m
  for raw in lines do
    if !inMeta then
      if !(fastHasSub raw ".amdgpu_metadata" || fastHasSub raw "amdhsa.kernels:") then
        continue
    let stripped := trimStr raw
    if hasSubstr stripped ".amdgpu_metadata" || hasSubstr stripped "amdhsa.kernels:" then
      inMeta := true
      continue
    if hasSubstr stripped ".end_amdgpu_metadata" || stripped.startsWith "amdhsa.target:" || stripped.startsWith "amdhsa.version:" then
      metaMap := flush metaMap curKey curMeta
      inMeta := false
      curKey := none
      curMeta := {}
      continue
    if !inMeta || stripped.isEmpty then continue
    if leadingSpaces raw ≥ 6 then continue
    let mut ln := stripped
    if ln.startsWith "- " then
      metaMap := flush metaMap curKey curMeta
      curKey := some "__pending"
      curMeta := {}
      ln := trimStr (ln.drop 2).toString
    if curKey.isNone then continue
    if ln.startsWith ".name:" then
      let nm := unquoteYaml (stripInlineComment (ln.drop 6).toString)
      if !nm.isEmpty then curKey := some nm
    else if ln.startsWith ".group_segment_fixed_size:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 26).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with lds := n }
    else if ln.startsWith ".private_segment_fixed_size:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 28).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with scratch := n }
    else if ln.startsWith ".vgpr_count:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 12).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with vgpr := n }
    else if ln.startsWith ".sgpr_count:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 12).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with sgpr := n }
    else if ln.startsWith ".vgpr_spill_count:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 18).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with vgprSpills := n }
    else if ln.startsWith ".sgpr_spill_count:" then
      let (vTok, _) := splitFirstWs (stripInlineComment (ln.drop 18).toString)
      if let some n := parseNatHexOrDec? vTok then curMeta := { curMeta with sgprSpills := n }
  metaMap := flush metaMap curKey curMeta
  return metaMap

private def isHexStr (s : String) : Bool :=
  !s.isEmpty && s.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f') || ('A' ≤ c && c ≤ 'F'))

private def parseObjdumpHeader? (s : String) : Option String :=
  if !fastHasSub s ">:" then none
  else
  let t := trimStr s
  if !(t.endsWith ">:") then none
  else
    let (addr, rest) := splitFirstWs t
    if isHexStr addr && rest.startsWith "<" && rest.endsWith ">:" then
      some ((rest.drop 1).dropEnd 2).toString
    else none

private def isInternalLabel (nm : String) : Bool :=
  nm.startsWith "label_" || nm.startsWith "LBB" || nm.startsWith ".L" || nm.startsWith "BB"

private def looksLikeAmdInstr (raw : String) : Bool :=
  let c := stripCommentsAndObjdump raw
  c.startsWith "s_" || c.startsWith "v_" || c.startsWith "ds_" ||
  c.startsWith "global_" || c.startsWith "flat_" || c.startsWith "buffer_"

private def splitAmdModuleLines (lineArr : Array String) : Array (String × AmdKernelMeta × Array String) := Id.run do
  let yamlMeta := parseAmdYamlMeta lineArr

  -- Check for `llvm-objdump -d` headers (`0000000000001200 <kernel_name>:`)
  let mut rawHdrs : Array (Nat × String) := #[]
  for i in [0:lineArr.size] do
    if let some nm := parseObjdumpHeader? lineArr[i]! then
      rawHdrs := rawHdrs.push (i, nm)
  if !rawHdrs.isEmpty then
    let mut objHdrs :=
      if !yamlMeta.isEmpty then rawHdrs.filter (fun p => yamlMeta.contains p.2)
      else #[]
    if objHdrs.isEmpty then
      objHdrs := rawHdrs.filter (fun p => !isInternalLabel p.2)
    let mut kernels : Array (String × AmdKernelMeta × Array String) := #[]
    for idx in [0:objHdrs.size] do
      let (start, kname) := objHdrs[idx]!
      let stop := if idx + 1 < objHdrs.size then objHdrs[idx + 1]!.1 else lineArr.size
      let mut body : Array String := #[]
      let mut hasInstr := false
      for j in [start + 1 : stop] do
        let ln := lineArr[j]!
        if looksLikeAmdInstr ln then hasInstr := true
        body := body.push ln
      if hasInstr then
        let m := yamlMeta.getD kname {}
        kernels := kernels.push (kname, m, body)
    if !kernels.isEmpty then
      return kernels

  -- Pass 1: collect `.amdhsa_kernel` / `.type X,@function` metadata
  let mut knownFuncs : Std.HashSet String := {}
  for (k, _) in yamlMeta.toList do
    knownFuncs := knownFuncs.insert k
  let mut amdhsaMeta : Std.HashMap String AmdKernelMeta := {}
  let mut curKd : Option String := none
  let mut curKdMeta : AmdKernelMeta := {}
  for raw in lineArr do
    if firstNonWsByte raw != 46 then continue
    let ln := stripInlineComment raw
    if ln.startsWith ".amdhsa_kernel" then
      if let some prev := curKd then amdhsaMeta := amdhsaMeta.insert prev curKdMeta
      let (_, rest) := splitFirstWs ln
      let (kn, _) := splitFirstWs rest
      if !kn.isEmpty then
        curKd := some kn
        curKdMeta := yamlMeta.getD kn {}
        knownFuncs := knownFuncs.insert kn
    else if ln.startsWith ".end_amdhsa_kernel" then
      if let some prev := curKd then amdhsaMeta := amdhsaMeta.insert prev curKdMeta
      curKd := none
      curKdMeta := {}
    else if curKd.isSome then
      if ln.startsWith ".amdhsa_group_segment_fixed_size" then
        let (_, rest) := splitFirstWs ln
        let (vTok, _) := splitFirstWs rest
        if let some n := parseNatHexOrDec? vTok then curKdMeta := { curKdMeta with lds := n }
      else if ln.startsWith ".amdhsa_private_segment_fixed_size" then
        let (_, rest) := splitFirstWs ln
        let (vTok, _) := splitFirstWs rest
        if let some n := parseNatHexOrDec? vTok then curKdMeta := { curKdMeta with scratch := n }
      else if ln.startsWith ".amdhsa_next_free_vgpr" then
        let (_, rest) := splitFirstWs ln
        let (vTok, _) := splitFirstWs rest
        if let some n := parseNatHexOrDec? vTok then curKdMeta := { curKdMeta with vgpr := n }
      else if ln.startsWith ".amdhsa_next_free_sgpr" then
        let (_, rest) := splitFirstWs ln
        let (vTok, _) := splitFirstWs rest
        if let some n := parseNatHexOrDec? vTok then curKdMeta := { curKdMeta with sgpr := n }
    else if ln.startsWith ".type" && hasSubstr ln "@function" then
      let (_, rest) := splitFirstWs ln
      match rest.splitOn "," with
      | kn :: _ =>
          let k := trimStr kn
          if !k.isEmpty then knownFuncs := knownFuncs.insert k
      | _ => pure ()
  if let some prev := curKd then amdhsaMeta := amdhsaMeta.insert prev curKdMeta

  let getMeta (nm : String) : AmdKernelMeta :=
    match amdhsaMeta[nm]? with
    | some m => m
    | none => yamlMeta.getD nm {}

  -- Pass 2: split kernel bodies
  let mut out : Array (String × AmdKernelMeta × Array String) := #[]
  let mut curName : Option String := none
  let mut curBody : Array String := #[]
  for raw in lineArr do
    let b0 := firstNonWsByte raw
    if b0 == 0 then
      if curName.isSome then curBody := curBody.push raw
      continue
    if b0 != 46 && fastHasSub raw ":" then
      let s := trimStr raw
      if s.endsWith ":" && !s.startsWith ".L" && !(s.contains ' ') then
        let noCmt := stripCommentsAndObjdump s
        if noCmt.endsWith ":" then
          let lbl := trimStr (noCmt.dropEnd 1).toString
          if knownFuncs.contains lbl || (knownFuncs.isEmpty && !lbl.startsWith ".") then
            if let some nm := curName then
              out := out.push (nm, getMeta nm, curBody)
            curName := some lbl
            curBody := #[]
            continue
      else
        let noCmt := stripCommentsAndObjdump s
        if noCmt.endsWith ":" && !noCmt.startsWith ".L" && !(noCmt.contains ' ') then
          let lbl := trimStr (noCmt.dropEnd 1).toString
          if knownFuncs.contains lbl || (knownFuncs.isEmpty && !lbl.startsWith ".") then
            if let some nm := curName then
              out := out.push (nm, getMeta nm, curBody)
            curName := some lbl
            curBody := #[]
            continue
    if let some nm := curName then
      if b0 == 46 then
        let s := trimStr raw
        if s.startsWith ".Lfunc_end" || s.startsWith ".amdhsa_kernel" || s.startsWith ".amdgpu_metadata" || s.startsWith ".section" then
          out := out.push (nm, getMeta nm, curBody)
          curName := none
          curBody := #[]
          continue
      curBody := curBody.push raw
  if let some nm := curName then
    out := out.push (nm, getMeta nm, curBody)
  return out

/-- Split AMDGPU `.s` assembly OR `llvm-objdump -d` disassembly into `(name, meta, bodyLines)`. -/
def splitAmdModule (text : String) : Array (String × AmdKernelMeta × Array String) :=
  splitAmdModuleLines (fastSplitLines text)

/-- Audit an entire AMDGPU `.s` or `llvm-objdump` text natively in Lean 4 (parallelized across
    kernels, with optional pre-audit vendor-kernel filtering). -/
def auditAmdAsmTextFiltered (text : String) (archOpt : Option AmdGpuArch := none)
    (constArgs : List (String × Nat) := [])
    (alignedArgs : List (String × Nat) := [])
    (firstPartyOnly : Bool := false) : Array AmdKernelResult × Nat :=
  let arch := archOpt.getD (detectAmdArch text)
  let lineArr := fastSplitLines text
  let fileTable := parseDwarfFileTable lineArr
  let parsed := splitAmdModuleLines lineArr
  let selected :=
    if firstPartyOnly then parsed.filter (fun (nm, _, _) => !isVendorMangledKernel nm)
    else parsed
  let omitted := parsed.size - selected.size
  let res := parallelMapBalanced selected (fun (_, _, body) => body.size + 1) fun (nm, m, body) =>
    auditAmdKernelLines nm arch m body fileTable constArgs alignedArgs
  (res, omitted)

/-- Audit an entire AMDGPU `.s` or `llvm-objdump` text natively in Lean 4 (zero Python). -/
def auditAmdAsmText (text : String) (archOpt : Option AmdGpuArch := none)
    (constArgs : List (String × Nat) := [])
    (alignedArgs : List (String × Nat) := []) : Array AmdKernelResult :=
  (auditAmdAsmTextFiltered text archOpt constArgs alignedArgs false).1

/-! ### 6. JSON Serializer for Native CLI Output -/

private def jsonOptStr : Option String → String
  | some s => jsonStr s
  | none   => "null"

private def jsonOptNat : Option Nat → String
  | some n => toString n
  | none   => "null"

private def jsonNatList (xs : List Nat) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def amdSiteKindStr (s : AmdSiteResult) : String :=
  match s.kind with
  | .atomic => "atomic"
  | .store  => "store"
  | .load   => if s.isStore then "store" else "load"

private def amdSiteToJson (s : AmdSiteResult) : String :=
  "{" ++ String.intercalate "," [
    s!"\"pc\":{s.pc}",
    s!"\"opcode\":{jsonStr s.opcode}",
    s!"\"width\":{jsonStr (amdWidthStr s.width)}",
    s!"\"is_store\":{s.isStore}",
    s!"\"kind\":{jsonStr (amdSiteKindStr s)}",
    s!"\"access_bytes\":{s.accessBytes}",
    s!"\"offset\":{s.offset}",
    s!"\"max_way\":{s.maxWay}",
    s!"\"excess_wavefronts\":{s.excessWavefronts}",
    s!"\"bank_conflict_free\":{s.bankConflictFree}",
    s!"\"aligned\":{s.aligned}",
    s!"\"active_mask\":{s.activeMask}",
    s!"\"active_lanes\":{s.activeLanes}",
    s!"\"in_loop\":{s.inLoop}",
    "\"lean_verified\":true",
    s!"\"source_file\":{jsonOptStr s.sourceFile}",
    s!"\"source_line\":{jsonOptNat s.sourceLine}",
    s!"\"loop_depth\":{s.loopDepth}",
    s!"\"impact_tier\":{jsonStr s.impactTier}",
    s!"\"priority_score\":{s.priorityScore}",
    s!"\"bounds_ok\":{s.boundsOk}",
    s!"\"bounds_violation_max_end\":{jsonOptNat s.boundsViolationMaxEnd}",
    s!"\"uninit_read\":{s.uninitRead}",
    s!"\"is_direct_lds\":{s.isDirectLds}",
    s!"\"is_transpose\":{s.isTranspose}",
    s!"\"write_collision\":{s.writeCollision}",
    s!"\"iv_strides\":{jsonNatList s.ivStrides}",
    s!"\"stage_mod\":{jsonOptNat s.stageMod}"
  ] ++ "}"

private def amdGlobalSiteToJson (g : AmdGlobalSiteResult) : String :=
  "{" ++ String.intercalate "," [
    s!"\"pc\":{g.pc}",
    s!"\"opcode\":{jsonStr g.opcode}",
    s!"\"access_bytes\":{g.accessBytes}",
    s!"\"distinct_cache_lines_64\":{g.distinctCacheLines64}",
    s!"\"ideal_cache_lines_64\":{g.idealCacheLines64}",
    s!"\"coalesced\":{g.coalesced}"
  ] ++ "}"

private def amdParamSiteToJson (p : AmdParamSiteResult) : String :=
  let kindStr := match p.kind with | .load => "load" | .store => "store" | .atomic => "atomic"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{p.pc}",
    s!"\"opcode\":{jsonStr p.opcode}",
    s!"\"kind\":{jsonStr kindStr}",
    s!"\"width\":{jsonStr (amdWidthStr p.width)}",
    s!"\"is_store\":{p.isStore}",
    s!"\"offset\":{p.offset}",
    s!"\"active_mask\":{p.activeMask}",
    s!"\"active_lanes\":{p.activeLanes}",
    s!"\"in_loop\":{p.inLoop}",
    s!"\"param_name\":{jsonStr p.paramName}",
    s!"\"param2_name\":{jsonOptStr p.param2Name}",
    s!"\"modulus\":{p.modulus}",
    s!"\"align_step\":{p.alignStep}",
    s!"\"periodicity_proved\":{p.periodicityProved}",
    s!"\"verdict\":{jsonStr p.verdict.toStr}",
    s!"\"precondition\":{jsonStr p.precondition}",
    s!"\"good_residues\":{jsonNatList p.goodResidues}",
    s!"\"bad_residues\":{jsonNatList p.badResidues}",
    s!"\"worst_way\":{p.worstWay}",
    s!"\"worst_witness\":{jsonOptNat p.worstWitness}",
    s!"\"source_file\":{jsonOptStr p.sourceFile}",
    s!"\"source_line\":{jsonOptNat p.sourceLine}"
  ] ++ "}"

def amdKernelResultToJson (k : AmdKernelResult) : String :=
  let sitesJson := "[" ++ String.intercalate "," (k.sites.toList.map amdSiteToJson) ++ "]"
  let gsitesJson := "[" ++ String.intercalate "," (k.globalSites.toList.map amdGlobalSiteToJson) ++ "]"
  let psitesJson := "[" ++ String.intercalate "," (k.parametricSites.toList.map amdParamSiteToJson) ++ "]"
  let errsJson := "[" ++ String.intercalate "," (k.errors.toList.map jsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (k.warnings.toList.map jsonStr) ++ "]"
  let assumesJson := "[" ++ String.intercalate "," (k.assumptions.toList.map jsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"name\":{jsonStr k.name}",
    s!"\"arch\":{jsonStr (amdArchStr k.arch)}",
    s!"\"ok\":{k.errors.isEmpty}",
    s!"\"isa_lines\":{k.isaLines}",
    s!"\"static_lds_bytes\":{k.staticLdsBytes}",
    s!"\"private_scratch_bytes\":{k.scratchBytes}",
    s!"\"vgpr_count\":{k.vgprCount}",
    s!"\"sgpr_count\":{k.sgprCount}",
    s!"\"ds_read_ops\":{k.dsReadOps}",
    s!"\"ds_write_ops\":{k.dsWriteOps}",
    s!"\"ds_atomic_ops\":{k.dsAtomicOps}",
    s!"\"ds_transpose_ops\":{k.dsTransposeOps}",
    s!"\"unmodeled_lds_ops\":{k.unmodeledLdsOps}",
    s!"\"global_mem_ops\":{k.globalMemOps}",
    s!"\"buffer_lds_ops\":{k.bufferLdsOps}",
    s!"\"mfma_ops\":{k.mfmaOps}",
    s!"\"scratch_ops\":{k.scratchOps}",
    s!"\"lds_sites_total\":{k.ldsSitesTotal}",
    s!"\"lds_sites_sliced\":{k.ldsSitesSliced}",
    s!"\"lds_sites_verified_bcf\":{k.ldsSitesBcf}",
    s!"\"lds_sites_bank_conflicts\":{k.ldsSitesConf}",
    s!"\"lds_sites_hot_loop_conflicts\":{k.ldsSitesHotConf}",
    s!"\"lds_sites_misaligned\":{k.ldsSitesMisaligned}",
    s!"\"masked_sites\":{k.maskedSites}",
    s!"\"lds_bounds_violations\":{k.ldsBoundsViolations}",
    s!"\"lds_uninit_reads\":{k.ldsUninitReads}",
    s!"\"direct_lds_sites_total\":{k.directLdsSitesTotal}",
    s!"\"direct_lds_sites_sliced\":{k.directLdsSitesSliced}",
    s!"\"assumptions\":{assumesJson}",
    s!"\"lds_site_reports\":{sitesJson}",
    s!"\"parametric_sites\":{psitesJson}",
    s!"\"global_site_reports\":{gsitesJson}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

def auditAmdResultsToJson (ks : Array AmdKernelResult) : String :=
  "{\"verifier\":\"tilecert-lean\",\"isa\":\"amdgpu\",\"kernels\":[" ++
    String.intercalate "," (ks.toList.map amdKernelResultToJson) ++ "]}"

/-! ### 7. Proof-Carrying Standalone Lean 4 Certificate Emitter (`--emit-cert`) -/

private abbrev sanitizeAmdIdent (s : String) : String := sanitizeIdent s

private def amdArchLeanCtor : AmdGpuArch → String
  | .cdna3 => ".cdna3" | .cdna4 => ".cdna4"

private def amdArchFullCtor : AmdGpuArch → String
  | .cdna3 => "AmdGpuArch.cdna3" | .cdna4 => "AmdGpuArch.cdna4"

private def amdWidthLeanCtor : AmdLdsWidth → String
  | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
  | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"

abbrev fmtAmdUserAssumeBinders := fmtUserAssumeBinders

private def extractFirstCycleAligned (reqCycle : Nat) :
    List (String × Nat) → Option ((String × Nat) × List (String × Nat))
  | [] => none
  | (nm, al) :: rest =>
      if al > 0 && al % reqCycle == 0 then
        some ((nm, al), rest)
      else
        match extractFirstCycleAligned reqCycle rest with
        | some (hit, rem) => some (hit, (nm, al) :: rem)
        | none => none

/-- Emit a standalone, independently kernel-checkable Lean 4 certificate file proving both:
    1. String-free `AmdCertInstr` AST soundness (`AmdCertAstSound` via `amd_ast_cert_theorem`), and
    2. Per-site `MaskedAmdLdsConflictFree` / `MaskedAmdDualLdsConflictFree` theorems
       (carrying explicit hypotheses for all user `--assume` preconditions). -/
def emitAmdLeanCert (ks : Array AmdKernelResult) (maxCertSites : Nat := 32) : String := Id.run do
  let mut lines : Array String := #[
    "import TileCert.Hardware.AmdLdsModel",
    "import TileCert.Hardware.Parametric",
    "import TileCert.Isa.Soundness",
    "",
    "/-!",
    "  Auto-generated TileCert Proof-Carrying AMDGPU Audit Certificate",
    "  Independently kernel-checkable via `lake env lean <this_file.lean>`.",
    "  Zero `sorry`, zero `native_decide`, standard Lean axioms only.",
    "-/",
    "",
    "open TileCert.Hardware TileCert.Isa",
    "set_option maxRecDepth 16384",
    "",
    "namespace TileCert.Cert.AmdGpu",
    ""
  ]
  let mut emitted := 0
  let mut kIdx := 0
  for k in ks do
    let kTag := sanitizeAmdIdent k.name
    let archCtor := amdArchLeanCtor k.arch
    let archFull := amdArchFullCtor k.arch
    let allAssumeBinders := fmtAmdUserAssumeBinders k.constAssumptions k.alignedAssumptions
    let shiftedAligned? := extractFirstCycleAligned k.arch.bankCycleBytes k.alignedAssumptions
    -- Emit string-free AST soundness certificate (`amd_ast_cert_theorem`) when eligible
    if k.certAstEligible && k.certAstHasBcfSite && !k.certAstOps.isEmpty && k.certAstOps.size ≤ 40 then
      let astDefName := s!"k{kIdx}_{kTag}_ast"
      let astThmName := s!"k{kIdx}_{kTag}_ast_sound"
      lines := lines.push s!"/-- String-free AMDGPU AST certificate for `{k.name}` ({k.certAstOps.size} instructions). -/"
      lines := lines.push s!"def {astDefName} : List AmdCertInstr :="
      for idx in [0:k.certAstOps.size] do
        let pfx := if idx == 0 then "  [ " else "  , "
        let sfx := if idx + 1 == k.certAstOps.size then " ]" else ""
        lines := lines.push s!"{pfx}{k.certAstOps[idx]!}{sfx}"
      lines := lines.push ""
      lines := lines.push s!"theorem {astThmName} :"
      lines := lines.push s!"    AmdCertAstSound {archCtor} (AmdCertAbsState.init 8) {astDefName} :="
      lines := lines.push s!"  amd_ast_cert_theorem {archCtor} (AmdCertAbsState.init 8) {astDefName}"
      lines := lines.push "    (by decide) (by decide) (by decide)"
      lines := lines.push ""
    for s in k.sites do
      if emitted ≥ maxCertSites then break
      if !s.bankConflictFree || s.sampleAddrs.size != 64 then continue
      let kindCtor := match s.kind with
        | .atomic => ".atomic"
        | .store  => ".store"
        | .load   => if s.isStore then ".store" else ".load"
      let wCtor := amdWidthLeanCtor s.width
      let arrStr := String.intercalate ", " (s.sampleAddrs.toList.map toString)
      if s.sampleAddrs1.size == 64 then
        let arrStr1 := String.intercalate ", " (s.sampleAddrs1.toList.map toString)
        let off1Val := s.offset1.getD 0
        let thmName := s!"k{kIdx}_{kTag}_pc{s.pc}_off{s.offset}_{off1Val}_dual_bcf"
        lines := lines.push s!"/-- Verified dual-offset AMDGPU `{s.opcode}` at pc={s.pc} (offsets={s.offset}/{off1Val}, active_lanes={s.activeLanes}). -/"
        lines := lines.push s!"theorem {thmName}{allAssumeBinders} :"
        lines := lines.push s!"    MaskedAmdDualLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask} (fun l => #[{arrStr}][l.val]!) (fun l => #[{arrStr1}][l.val]!) :="
        lines := lines.push s!"  (fastMaskedAmdDualLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {s.activeMask} _ _).mp (by decide)"
        lines := lines.push ""
      else
        let thmName := s!"k{kIdx}_{kTag}_pc{s.pc}_off{s.offset}_bcf"
        let siteKind : AccessKind := match s.kind with
          | .atomic => .atomic
          | .store  => .store
          | .load   => if s.isStore then .store else .load
        let multiIvOk : Bool :=
          if s.ivStrides.length ≥ 3 && s.stageMod.isNone && !s.hasAlignedBase then
            let prod := s.ivStrides.foldl (fun acc st => min 65 (acc * amdPeriod256 st)) 1
            if prod ≤ 64 then
              let baseFn : Fin 64 → Nat := fun l => s.sampleAddrs[l.val]!
              checkAmdAffineList256 k.arch siteKind s.width s.activeMask baseFn s.ivStrides
            else false
          else false
        if multiIvOk then
          let stridesStr := fmtCertNatList s.ivStrides
          lines := lines.push s!"/-- Verified universal N-loop AMDGPU `{s.opcode}` at pc={s.pc} (offset={s.offset}, active_lanes={s.activeLanes}, strides={stridesStr}). -/"
          lines := lines.push s!"theorem {thmName}{allAssumeBinders} :"
          lines := lines.push s!"    ∀ ks : List Nat,"
          lines := lines.push s!"      MaskedAmdLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask}"
          lines := lines.push s!"        (fun l => (#[{arrStr}] : Array Nat)[l.val]! + affineDot ks {stridesStr}) :="
          lines := lines.push s!"  maskedAmdLdsConflictFree_affineList_of_check {archCtor} {kindCtor} {wCtor} {s.activeMask}"
          lines := lines.push s!"    {stridesStr} (fun l => (#[{arrStr}] : Array Nat)[l.val]!) (by decide)"
          lines := lines.push ""
        else match (if s.hasAlignedBase then shiftedAligned? else none) with
        | some ((alNm, alBytes), remAligned) =>
            let (otherBinders, alId) := Id.run do
              let mut used : Std.HashSet String := {}
              let mut out := ""
              for (nm, v) in k.constAssumptions do
                let (id, u') := freshAssumeId used nm; used := u'
                out := out ++ s!" (assume_{id} : Nat) (_h_assume_{id} : assume_{id} = {v})"
              for (nm, al) in remAligned do
                let (id, u') := freshAssumeId used nm; used := u'
                out := out ++ s!" (assume_{id} : Nat) (_h_assume_{id} : assume_{id} % {al} = 0)"
              let (aid, _) := freshAssumeId used alNm
              return (out, aid)
            lines := lines.push s!"/-- Verified AMDGPU `{s.opcode}` at pc={s.pc} (offset={s.offset}, active_lanes={s.activeLanes}, explicit aligned-base hypothesis `{sanitizeCommentStr alNm}%{alBytes}=0`). -/"
            lines := lines.push s!"theorem {thmName}{otherBinders} (assume_{alId} : Nat) (h_assume_{alId} : assume_{alId} % {alBytes} = 0) :"
            lines := lines.push s!"    MaskedAmdLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + assume_{alId}) := by"
            lines := lines.push s!"  have hmul : assume_{alId} = {archFull}.bankCycleBytes * (assume_{alId} / {archFull}.bankCycleBytes) := by"
            lines := lines.push "    dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks]; omega"
            lines := lines.push s!"  have hfun : (fun l : Fin 64 => (#[{arrStr}] : Array Nat)[l.val]! + assume_{alId}) ="
            lines := lines.push s!"      (fun l : Fin 64 => (#[{arrStr}] : Array Nat)[l.val]! + {archFull}.bankCycleBytes * (assume_{alId} / {archFull}.bankCycleBytes)) := by"
            lines := lines.push s!"    funext l; exact congrArg ((#[{arrStr}] : Array Nat)[l.val]! + ·) hmul"
            lines := lines.push "  rw [hfun, maskedAmdLdsConflictFree_add_const_mul_cycle]"
            lines := lines.push s!"  exact (fastMaskedAmdLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {s.activeMask} _).mp (by decide)"
            lines := lines.push ""
        | none =>
            lines := lines.push s!"/-- Verified AMDGPU `{s.opcode}` at pc={s.pc} (offset={s.offset}, active_lanes={s.activeLanes}). -/"
            lines := lines.push s!"theorem {thmName}{allAssumeBinders} :"
            lines := lines.push s!"    MaskedAmdLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask} (fun l => #[{arrStr}][l.val]!) :="
            lines := lines.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {s.activeMask} _).mp (by decide)"
            lines := lines.push ""
      emitted := emitted + 1
    let mut paramEmitted := 0
    for ps in k.parametricSites do
      if paramEmitted ≥ maxCertSites then break
      let pTag := sanitizeAmdIdent ps.paramName
      let pVar := s!"p_{pTag}"
      let pDoc := sanitizeCommentStr ps.paramName
      let preDoc := sanitizeCommentStr ps.precondition
      let thmName := s!"k{kIdx}_{kTag}_pc{ps.pc}_param_{pTag}_bcf"
      let kindCtor := match ps.kind with | .atomic => ".atomic" | .store => ".store" | .load => ".load"
      let wCtor := amdWidthLeanCtor ps.width
      match ps.affineColBase? with
      | some (base, sc) =>
          if sc > 0 && ps.periodicityProved && ps.activeMask == fullWaveMask64 && ps.kind != .atomic then
            match k.arch, ps.width with
            | .cdna3, .b32 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA3 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 8 = 4) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna3 .b32 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna3_col_stride_b32_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .cdna3, .b64 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA3 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 16 = 8) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna3 .b64 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna3_col_stride_b64_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .cdna3, .b128 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA3 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 32 = 16) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna3 .b128 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna3_col_stride_b128_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .cdna4, .b32 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA4 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 8 = 4) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna4 .b32 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna4_col_stride_b32_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .cdna4, .b64 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA4 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 16 = 8) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna4 .b64 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna4_col_stride_b64_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .cdna4, .b128 =>
                lines := lines.push s!"/-- Universally verified AMDGPU CDNA4 parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 32 = 16) :"
                lines := lines.push s!"    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  amd_cdna4_col_stride_b128_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | _, _ => pure ()
      | none =>
          match ps.sampleGoodAddrs? with
          | some (p0, addrs) =>
              if addrs.size == 64 then
                let arrStr := String.intercalate ", " (addrs.toList.map toString)
                lines := lines.push s!"/-- Verified AMDGPU parametric witness `{pDoc} = {p0}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName}_witness :"
                lines := lines.push s!"    MaskedAmdLdsConflictFree {archCtor} {kindCtor} {wCtor} {ps.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]!) :="
                lines := lines.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {ps.activeMask} _).mp (by decide)"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
          | none => pure ()
    kIdx := kIdx + 1
  lines := lines.push "end TileCert.Cert.AmdGpu"
  return String.intercalate "\n" lines.toList ++ "\n"

end TileCert.Isa
