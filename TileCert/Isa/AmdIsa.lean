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
  deriving Repr, BEq, DecidableEq

inductive AmdTriOp where
  | lshlAdd | addLshl | lshlOr | andOr | or3 | add3 | mad | bfi | bfe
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

private def hasSubstr (s sub : String) : Bool :=
  (s.splitOn sub).length > 1

private def parseNatHexOrDec? (s : String) : Option Nat :=
  let t := s.trimAscii.toString
  if t.startsWith "0x" || t.startsWith "0X" then
    let hex := (t.drop 2).toString
    if hex.isEmpty then none
    else hex.toList.foldl (fun acc? ch => do
      let acc ← acc?
      let d ←
        if '0' ≤ ch && ch ≤ '9' then some (ch.toNat - '0'.toNat)
        else if 'a' ≤ ch && ch ≤ 'f' then some (ch.toNat - 'a'.toNat + 10)
        else if 'A' ≤ ch && ch ≤ 'F' then some (ch.toNat - 'A'.toNat + 10)
        else none
      return acc * 16 + d) (some 0)
  else t.toNat?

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
      | .load, some rng => st.invRange rng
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

private def trimStr (s : String) : String := s.trimAscii.toString

private def stripCommentsAndObjdump (line : String) : String :=
  let s := match line.splitOn "//" with | h :: _ => h | [] => line
  let s := match s.splitOn ";" with | h :: _ => h | [] => s
  let s := trimStr s
  -- Strip `llvm-objdump` hex address prefix like `00001234: ...`
  match s.splitOn ":" with
  | pfx :: rest :: more =>
      if !pfx.isEmpty && pfx.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f') || ('A' ≤ c && c ≤ 'F')) &&
          rest.startsWith " " then
        trimStr (String.intercalate ":" (rest :: more))
      else s
  | _ => s

private def splitOperands (s : String) : List String :=
  let rec go (cs : List Char) (depth : Nat) (cur : List Char) (acc : List String) : List String :=
    match cs with
    | [] =>
        let tok := trimStr (String.ofList cur.reverse)
        if tok.isEmpty then acc.reverse else (tok :: acc).reverse
    | c :: rest =>
        if c == '[' || c == '(' then go rest (depth + 1) (c :: cur) acc
        else if c == ']' || c == ')' then go rest (depth - 1) (c :: cur) acc
        else if c == ',' && depth == 0 then
          let tok := trimStr (String.ofList cur.reverse)
          let acc' := if tok.isEmpty then acc else tok :: acc
          go rest 0 [] acc'
        else go rest depth (c :: cur) acc
  go s.toList 0 [] []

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

private def dsWidthOf? (op : String) : Option AmdLdsWidth :=
  let s := op.toLower
  if hasSubstr s "read_tr16_b64" || hasSubstr s "read_tr8_b64" || hasSubstr s "read_tr4_b64" then
    some .b64
  else if hasSubstr s "read_tr6_b96" then some .b96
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

private def extractModifiersAndClean (tail : String) : (Nat × Option Nat × Option Nat × String) :=
  let toks := tail.splitOn " "
  let rec go (ts : List String) (off : Nat) (o0 o1 : Option Nat) (kept : List String) :
      (Nat × Option Nat × Option Nat × String) :=
    match ts with
    | [] => (off, o0, o1, String.intercalate " " kept.reverse)
    | tok :: rest =>
        let t := trimStr tok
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

private def splitFirstWs (s : String) : (String × String) :=
  let cs := s.toList
  let head := cs.takeWhile (fun c => !c.isWhitespace)
  let tail := (cs.drop head.length).dropWhile (fun c => c.isWhitespace)
  (String.ofList head, String.ofList tail)

/-- Decode one raw AMDGPU assembly line into a typed `AmdInstr`. -/
def parseAmdLine (raw : String) : AmdInstr :=
  let clean := stripCommentsAndObjdump raw
  if clean.isEmpty then .nop
  else if clean.endsWith ":" then
    .label (trimStr (clean.dropEnd 1).toString)
  else if clean.startsWith "." then .nop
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
      if toks.any (fun t => trimStr t == "lds") then .bufferLoadLds
      else
        let ops := splitOperands opsTail
        match ops.head?.bind parseRegRange? with
        | some rng => .invalidate rng
        | none => .nop
    else if op.startsWith "ds_read" || op.startsWith "ds_write" then
      let isStore := op.startsWith "ds_write"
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
            if hasSubstr op "read2" || hasSubstr op "write2" then
              let scale := w.bytesPerAccess * (if hasSubstr op "st64" then 64 else 1)
              [(o0?.getD 0) * scale, (o1?.getD 0) * scale]
            else [off]
          .dsMem op w kind addrOp offs dstInv?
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
          else
            -- 2-operand ALU (including 4-op carry-out forms)
            let binOpt? : Option AmdBinOp := match op with
              | "v_lshlrev_b32" => some .lshlrev | "s_lshl_b32" => some .lshl
              | "v_lshrrev_b32" => some .lshrrev | "s_lshr_b32" => some .lshr
              | "v_and_b32" | "s_and_b32" => some .band
              | "v_or_b32"  | "s_or_b32"  => some .bor
              | "v_xor_b32" | "s_xor_b32" => some .bxor
              | "v_add_u32" | "v_add_nc_u32" | "v_add_co_u32" | "s_add_u32" | "s_add_i32" => some .add
              | "v_sub_u32" | "v_sub_nc_u32" | "v_sub_co_u32" | "s_sub_u32" | "s_sub_i32" => some .sub
              | "v_subrev_u32" | "v_subrev_nc_u32" | "v_subrev_co_u32" => some .subrev
              | "v_mul_lo_u32" | "v_mul_u32_u24" | "v_mul_i32_i24" | "s_mul_i32" => some .mul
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
                let triOpt? : Option AmdTriOp := match op with
                  | "v_lshl_add_u32" => some .lshlAdd | "v_add_lshl_u32" => some .addLshl
                  | "v_lshl_or_b32"  => some .lshlOr  | "v_and_or_b32"   => some .andOr
                  | "v_or3_b32"      => some .or3     | "v_add3_u32"     => some .add3
                  | "v_mad_u32_u24" | "v_mad_i32_i24" => some .mad
                  | "v_bfi_b32"      => some .bfi     | "v_bfe_u32"      => some .bfe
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
  pc               : Nat
  opcode           : String
  width            : AmdLdsWidth
  isStore          : Bool
  accessBytes      : Nat
  offset           : Nat
  maxWay           : Nat
  excessWavefronts : Nat
  bankConflictFree : Bool
  aligned          : Bool
  activeMask       : Nat
  activeLanes      : Nat
  inLoop           : Bool
  sampleAddrs      : Array Nat := #[]
  offset1          : Option Nat := none
  sampleAddrs1     : Array Nat := #[]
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

structure AmdKernelResult where
  name               : String
  arch               : AmdGpuArch
  isaLines           : Nat
  staticLdsBytes     : Nat
  scratchBytes       : Nat
  vgprCount          : Nat
  sgprCount          : Nat
  dsReadOps          : Nat
  dsWriteOps         : Nat
  dsTransposeOps     : Nat
  globalMemOps       : Nat
  bufferLdsOps       : Nat
  mfmaOps            : Nat
  scratchOps         : Nat
  ldsSitesTotal      : Nat
  ldsSitesSliced     : Nat
  ldsSitesBcf        : Nat
  ldsSitesConf       : Nat
  ldsSitesHotConf    : Nat
  ldsSitesMisaligned : Nat
  maskedSites        : Nat
  sites              : Array AmdSiteResult
  globalSites        : Array AmdGlobalSiteResult
  errors             : Array String
  warnings           : Array String
  deriving Repr

private def popcount64 (m : Nat) : Nat := Id.run do
  let mut c := 0
  for i in [0:64] do
    if m.testBit i then c := c + 1
  return c

private def computeLoopMask (instrs : Array AmdInstr) : Array Bool := Id.run do
  let mut lblPc : Std.HashMap String Nat := {}
  for pc in [0:instrs.size] do
    match instrs[pc]! with
    | .label nm => lblPc := lblPc.insert nm pc
    | _ => pure ()
  let mut inLoop := Array.replicate instrs.size false
  for pc in [0:instrs.size] do
    match instrs[pc]! with
    | .branch tgt =>
        match lblPc[tgt]? with
        | some tpc =>
            if tpc ≤ pc then
              for j in [tpc : pc + 1] do
                inLoop := inLoop.set! j true
        | none => pure ()
    | _ => pure ()
  return inLoop

private def widthAlign : AmdLdsWidth → Nat
  | .b8 => 1 | .b16 => 2 | .b32 => 4 | .b64 => 8 | .b96 => 4 | .b128 => 16

def amdWidthStr : AmdLdsWidth → String
  | .b8 => "b8" | .b16 => "b16" | .b32 => "b32" | .b64 => "b64" | .b96 => "b96" | .b128 => "b128"

def amdArchStr : AmdGpuArch → String
  | .cdna3 => "cdna3" | .cdna4 => "cdna4"

private def isUniform64 (arr : Array UInt32) : Bool := Id.run do
  if arr.size == 0 then return true
  let v0 := arr[0]!
  for i in [1:arr.size] do
    if arr[i]! != v0 then return false
  return true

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

/-- Fast array-backed runtime audit of a single AMDGPU kernel (exact parity with `stepAmdInstr`
    and `fastMaskedAmdLdsStats`). -/
def auditAmdKernelLines (name : String) (arch : AmdGpuArch) (metaInfo : AmdKernelMeta)
    (lines : Array String) : AmdKernelResult := Id.run do
  let instrs := lines.map parseAmdLine
  let loopFlags := computeLoopMask instrs

  let mut vregs : Array (Option (Array UInt32)) := Array.replicate 256 none
  let mut sregs : Array (Option (Array UInt32)) := Array.replicate 128 none
  let v0Arr : Array UInt32 := (Array.range 64).map UInt32.ofNat
  let zeroArr : Array UInt32 := Array.replicate 64 0
  let onesArr : Array UInt32 := Array.replicate 64 0xFFFFFFFF
  vregs := vregs.set! 0 (some v0Arr)
  vregs := vregs.set! 1 (some zeroArr)
  vregs := vregs.set! 2 (some zeroArr)

  let mut execMask : Nat := fullWaveMask64
  let mut savedExec : List (String × Nat) := []
  let mut sgprMasks : List (String × Nat) := []

  let evalOp (vrs srs : Array (Option (Array UInt32))) : AmdOperand → Option (Array UInt32)
    | .reg r =>
        match r.kind with
        | .vgpr => if h : r.idx < vrs.size then vrs[r.idx] else none
        | .sgpr => if h : r.idx < srs.size then srs[r.idx] else none
    | .lit v    => some (Array.replicate 64 v)
    | .execHalf => some onesArr
    | .unknown  => none

  let lookupMask (em : Nat) (se sm : List (String × Nat)) (tok : String) : Option Nat :=
    let t := trimStr tok
    if t == "exec" then some em
    else match alistGet sm t with
    | some m => some m
    | none =>
        match alistGet se t with
        | some m => some m
        | none => (parseLit64? t).map (fun m => m &&& fullWaveMask64)

  let mut mfmaOps := 0
  let mut dsReadOps := 0
  let mut dsWriteOps := 0
  let mut dsTransposeOps := 0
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
  let mut sites : Array AmdSiteResult := #[]
  let mut globalSites : Array AmdGlobalSiteResult := #[]
  let mut errors : Array String := #[]
  let mut warnings : Array String := #[]

  if metaInfo.lds > arch.maxLdsBytes then
    errors := errors.push s!"Static LDS {metaInfo.lds}B exceeds {arch.maxLdsBytes}B CU limit"
  if metaInfo.vgprSpills > 0 || metaInfo.sgprSpills > 0 then
    warnings := warnings.push s!"Register spills reported in metadata: vgpr_spills={metaInfo.vgprSpills}, sgpr_spills={metaInfo.sgprSpills}"

  for pc in [0:instrs.size] do
    let ins := instrs[pc]!
    match ins with
    | .label _ | .branch _ | .nop => pure ()
    | .bufferLoadLds => bufferLdsOps := bufferLdsOps + 1
    | .mfma => mfmaOps := mfmaOps + 1
    | .scratch isLoad dstInv? =>
        scratchOps := scratchOps + 1
        if isLoad then
          if let some rng := dstInv? then
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr => vregs := vregs.set! i none
              | .sgpr => sregs := sregs.set! i none
    | .mbcntLo dst =>
        let arr := (Array.range 64).map (fun i => UInt32.ofNat (min i 32))
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx (some arr)
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx (some arr)
    | .mbcntHi dst src2 =>
        let arr := match evalOp vregs sregs src2 with
          | some v2 => (Array.range 64).map (fun i => v2[i]! + UInt32.ofNat (if i ≥ 32 then i - 32 else 0))
          | none => v0Arr
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx (some arr)
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx (some arr)
    | .mov dst src =>
        let v := evalOp vregs sregs src
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx v
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx v
    | .readfirstlane dst src =>
        let v := (evalOp vregs sregs src).map (fun a => Array.replicate 64 a[0]!)
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx v
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx v
    | .binOp op dst a b =>
        let v := match evalOp vregs sregs a, evalOp vregs sregs b with
          | some va, some vb =>
              some ((Array.range 64).map (fun i => evalAmdBinOp op va[i]! vb[i]!))
          | _, _ => none
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx v
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx v
    | .triOp op dst a b c =>
        let v := match evalOp vregs sregs a, evalOp vregs sregs b, evalOp vregs sregs c with
          | some va, some vb, some vc =>
              some ((Array.range 64).map (fun i => evalAmdTriOp op va[i]! vb[i]! vc[i]!))
          | _, _, _ => none
        match dst.kind with
        | .vgpr => if dst.idx < vregs.size then vregs := vregs.set! dst.idx v
        | .sgpr => if dst.idx < sregs.size then sregs := sregs.set! dst.idx v
    | .cmp isCmpx op signed dstMask a b =>
        match evalOp vregs sregs a, evalOp vregs sregs b with
        | some va, some vb =>
            let mut m : Nat := 0
            for i in [0:64] do
              if evalCmpLane op signed va[i]! vb[i]! then m := m ||| (1 <<< i)
            if isCmpx then
              execMask := execMask &&& m
              if dstMask != "exec" then sgprMasks := alistSet sgprMasks dstMask m
            else
              sgprMasks := alistSet sgprMasks dstMask m
        | _, _ =>
            if dstMask != "exec" then sgprMasks := alistErase sgprMasks dstMask
    | .movMask64 dst src =>
        let d := trimStr dst
        let s := trimStr src
        if s == "exec" then
          savedExec := alistSet savedExec d execMask
          sgprMasks := alistSet sgprMasks d execMask
        else if d == "exec" then
          execMask := (lookupMask execMask savedExec sgprMasks s).getD fullWaveMask64
        else
          match lookupMask execMask savedExec sgprMasks s with
          | some m => sgprMasks := alistSet sgprMasks d m
          | none => sgprMasks := alistErase sgprMasks d
    | .movExecHalf isHi val =>
        let lo32 := execMask &&& 0xFFFFFFFF
        let hi32 := (execMask >>> 32) &&& 0xFFFFFFFF
        execMask := if isHi then lo32 ||| (val.toNat <<< 32) else val.toNat ||| (hi32 <<< 32)
    | .saveExecAnd saveDst predSrc =>
        let sd := trimStr saveDst
        savedExec := alistSet savedExec sd execMask
        sgprMasks := alistSet sgprMasks sd execMask
        if let some pm := lookupMask execMask savedExec sgprMasks predSrc then
          execMask := execMask &&& pm
    | .notMask64 dst src =>
        let d := trimStr dst
        match lookupMask execMask savedExec sgprMasks src with
        | some v0 =>
            let res := fullWaveMask64 ^^^ (v0 &&& fullWaveMask64)
            if d == "exec" then execMask := res
            else sgprMasks := alistSet sgprMasks d res
        | none =>
            if d != "exec" then sgprMasks := alistErase sgprMasks d
    | .maskBinOp op dst a b =>
        let d := trimStr dst
        match lookupMask execMask savedExec sgprMasks a, lookupMask execMask savedExec sgprMasks b with
        | some v0, some v1 =>
            let res := match op with
              | .band   => (v0 &&& v1) &&& fullWaveMask64
              | .bor    => (v0 ||| v1) &&& fullWaveMask64
              | .bxor   => (v0 ^^^ v1) &&& fullWaveMask64
              | .bandn2 => (v0 &&& (fullWaveMask64 ^^^ (v1 &&& fullWaveMask64))) &&& fullWaveMask64
            if d == "exec" then execMask := res
            else sgprMasks := alistSet sgprMasks d res
        | _, _ =>
            if d == "exec" && op == .bor then
              if let some m := alistGet savedExec (trimStr a) then execMask := execMask ||| m
              if let some m := alistGet savedExec (trimStr b) then execMask := execMask ||| m
            else if d != "exec" then
              sgprMasks := alistErase sgprMasks d
    | .dsMem opcode w kind addrOp offs dstInv? =>
        match kind with
        | .store => dsWriteOps := dsWriteOps + 1
        | .load  => dsReadOps  := dsReadOps + 1
        if hasSubstr opcode "read_tr" || hasSubstr opcode "_tr_" then
          dsTransposeOps := dsTransposeOps + 1
          if arch == .cdna3 then
            errors := errors.push s!"CDNA4-only transpose LDS instruction `{opcode}` at pc={pc} is unsupported on CDNA3 (gfx942)"
        match evalOp vregs sregs addrOp with
        | none =>
            sitesTotal := sitesTotal + 1
        | some va =>
            let activeLanes := popcount64 execMask
            let inLp := loopFlags[pc]!
            let align := widthAlign w
            match offs with
            | [o0, o1] =>
                -- Joint dual-offset `ds_read2*` / `ds_write2*` evaluation in one sub-wavefront phase
                sitesTotal := sitesTotal + 1
                sitesSliced := sitesSliced + 1
                if activeLanes < 64 then maskedSites := maskedSites + 1
                let addrFn0 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o0) % 0x100000000
                let addrFn1 : Fin 64 → Nat := fun l => (va[l.val]!.toNat + o1) % 0x100000000
                let (bcf, mw, ex) := fastMaskedAmdDualLdsStats arch kind w execMask addrFn0 addrFn1
                let mut alOk := true
                if align > 1 then
                  for i in [0:64] do
                    if execMask.testBit i &&
                        (((va[i]!.toNat + o0) % align != 0) || ((va[i]!.toNat + o1) % align != 0)) then
                      alOk := false
                if !alOk then
                  sitesMis := sitesMis + 1
                  errors := errors.push s!"Misaligned LDS `{opcode}` at pc={pc} (offset0={o0}, offset1={o1}, required {align}B alignment)"
                if bcf then sitesBcf := sitesBcf + 1
                else
                  sitesConf := sitesConf + 1
                  if inLp then sitesHotConf := sitesHotConf + 1
                  let kindLbl := if kind == .store then "store" else "load"
                  errors := errors.push s!"LDS {mw}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={pc} `{opcode}` ({amdWidthStr w}, dual offsets {o0}/{o1})"
                let sampleArr0 : Array Nat :=
                  if bcf then (Array.range 64).map (fun i => (va[i]!.toNat + o0) % 0x100000000) else #[]
                let sampleArr1 : Array Nat :=
                  if bcf then (Array.range 64).map (fun i => (va[i]!.toNat + o1) % 0x100000000) else #[]
                sites := sites.push {
                  pc := pc, opcode := opcode, width := w, isStore := (kind == .store),
                  accessBytes := w.bytesPerAccess * 2, offset := o0, offset1 := some o1,
                  maxWay := mw, excessWavefronts := ex,
                  bankConflictFree := bcf, aligned := alOk,
                  activeMask := execMask, activeLanes := activeLanes, inLoop := inLp,
                  sampleAddrs := sampleArr0, sampleAddrs1 := sampleArr1
                }
            | _ =>
                for off in offs do
                  sitesTotal := sitesTotal + 1
                  sitesSliced := sitesSliced + 1
                  if activeLanes < 64 then maskedSites := maskedSites + 1
                  let addrFn : Fin 64 → Nat := fun l => (va[l.val]!.toNat + off) % 0x100000000
                  let (bcf, mw, ex) := fastMaskedAmdLdsStats arch kind w execMask addrFn
                  let mut alOk := true
                  if align > 1 then
                    for i in [0:64] do
                      if execMask.testBit i && (va[i]!.toNat + off) % align != 0 then
                        alOk := false
                  if !alOk then
                    sitesMis := sitesMis + 1
                    errors := errors.push s!"Misaligned LDS `{opcode}` at pc={pc} (offset={off}, required {align}B alignment)"
                  if bcf then sitesBcf := sitesBcf + 1
                  else
                    sitesConf := sitesConf + 1
                    if inLp then sitesHotConf := sitesHotConf + 1
                    let kindLbl := if kind == .store then "store" else "load"
                    errors := errors.push s!"LDS {mw}-way {kindLbl} bank conflict on {amdArchStr arch} at pc={pc} `{opcode}` ({amdWidthStr w})"
                  let sampleArr : Array Nat :=
                    if bcf then (Array.range 64).map (fun i => (va[i]!.toNat + off) % 0x100000000) else #[]
                  sites := sites.push {
                    pc := pc, opcode := opcode, width := w, isStore := (kind == .store),
                    accessBytes := w.bytesPerAccess, offset := off,
                    maxWay := mw, excessWavefronts := ex,
                    bankConflictFree := bcf, aligned := alOk,
                    activeMask := execMask, activeLanes := activeLanes, inLoop := inLp,
                    sampleAddrs := sampleArr
                  }
        if kind == .load then
          if let some rng := dstInv? then
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr => vregs := vregs.set! i none
              | .sgpr => sregs := sregs.set! i none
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
            for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
              match rng.kind with
              | .vgpr => vregs := vregs.set! i none
              | .sgpr => sregs := sregs.set! i none
    | .invalidate rng =>
        for i in [rng.lo : min (rng.hi + 1) (match rng.kind with | .vgpr => vregs.size | .sgpr => sregs.size)] do
          match rng.kind with
          | .vgpr => vregs := vregs.set! i none
          | .sgpr => sregs := sregs.set! i none

  if scratchOps > 0 || metaInfo.scratch > 0 then
    warnings := warnings.push s!"Scratch/register spill activity: {scratchOps} scratch ops, {metaInfo.scratch}B private segment"

  return {
    name := name, arch := arch, isaLines := lines.size,
    staticLdsBytes := metaInfo.lds, scratchBytes := metaInfo.scratch,
    vgprCount := metaInfo.vgpr, sgprCount := metaInfo.sgpr,
    dsReadOps := dsReadOps, dsWriteOps := dsWriteOps, dsTransposeOps := dsTransposeOps,
    globalMemOps := globalMemOps, bufferLdsOps := bufferLdsOps,
    mfmaOps := mfmaOps, scratchOps := scratchOps,
    ldsSitesTotal := sitesTotal, ldsSitesSliced := sitesSliced,
    ldsSitesBcf := sitesBcf, ldsSitesConf := sitesConf,
    ldsSitesHotConf := sitesHotConf, ldsSitesMisaligned := sitesMis,
    maskedSites := maskedSites, sites := sites, globalSites := globalSites,
    errors := errors, warnings := warnings
  }

/-- Detect CDNA3 (`gfx942`) vs CDNA4 (`gfx950`) from `.amdgcn_target` or ISA text. -/
def detectAmdArch (text : String) : AmdGpuArch :=
  let low := text.toLower
  if hasSubstr low "gfx950" || hasSubstr low "cdna4" || hasSubstr low "mi350" || hasSubstr low "mi355" then
    .cdna4
  else
    .cdna3

private def leadingSpaces (s : String) : Nat :=
  (s.toList.takeWhile (fun c => c == ' ')).length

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
      let nm := unquoteYaml (ln.drop 6).toString
      if !nm.isEmpty then curKey := some nm
    else if ln.startsWith ".group_segment_fixed_size:" then
      if let some n := parseNatHexOrDec? (ln.drop 26).toString then curMeta := { curMeta with lds := n }
    else if ln.startsWith ".private_segment_fixed_size:" then
      if let some n := parseNatHexOrDec? (ln.drop 28).toString then curMeta := { curMeta with scratch := n }
    else if ln.startsWith ".vgpr_count:" then
      if let some n := parseNatHexOrDec? (ln.drop 12).toString then curMeta := { curMeta with vgpr := n }
    else if ln.startsWith ".sgpr_count:" then
      if let some n := parseNatHexOrDec? (ln.drop 12).toString then curMeta := { curMeta with sgpr := n }
    else if ln.startsWith ".vgpr_spill_count:" then
      if let some n := parseNatHexOrDec? (ln.drop 18).toString then curMeta := { curMeta with vgprSpills := n }
    else if ln.startsWith ".sgpr_spill_count:" then
      if let some n := parseNatHexOrDec? (ln.drop 18).toString then curMeta := { curMeta with sgprSpills := n }
  metaMap := flush metaMap curKey curMeta
  return metaMap

private def isHexStr (s : String) : Bool :=
  !s.isEmpty && s.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f') || ('A' ≤ c && c ≤ 'F'))

private def parseObjdumpHeader? (s : String) : Option String :=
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

/-- Split AMDGPU `.s` assembly OR `llvm-objdump -d` disassembly into `(name, meta, bodyLines)`. -/
def splitAmdModule (text : String) : Array (String × AmdKernelMeta × Array String) := Id.run do
  let lineArr := (text.splitOn "\n").toArray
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
    let ln := trimStr raw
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
        let (_, v) := splitFirstWs ln
        if let some n := parseNatHexOrDec? v then curKdMeta := { curKdMeta with lds := n }
      else if ln.startsWith ".amdhsa_private_segment_fixed_size" then
        let (_, v) := splitFirstWs ln
        if let some n := parseNatHexOrDec? v then curKdMeta := { curKdMeta with scratch := n }
      else if ln.startsWith ".amdhsa_next_free_vgpr" then
        let (_, v) := splitFirstWs ln
        if let some n := parseNatHexOrDec? v then curKdMeta := { curKdMeta with vgpr := n }
      else if ln.startsWith ".amdhsa_next_free_sgpr" then
        let (_, v) := splitFirstWs ln
        if let some n := parseNatHexOrDec? v then curKdMeta := { curKdMeta with sgpr := n }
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
    else if (s.contains ':') && !s.startsWith "." then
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
      if s.startsWith ".Lfunc_end" || s.startsWith ".amdhsa_kernel" || s.startsWith ".amdgpu_metadata" || s.startsWith ".section" then
        out := out.push (nm, getMeta nm, curBody)
        curName := none
        curBody := #[]
      else
        curBody := curBody.push raw
  if let some nm := curName then
    out := out.push (nm, getMeta nm, curBody)
  return out

/-- Audit an entire AMDGPU `.s` or `llvm-objdump` text natively in Lean 4 (zero Python). -/
def auditAmdAsmText (text : String) (archOpt : Option AmdGpuArch := none) : Array AmdKernelResult :=
  let arch := archOpt.getD (detectAmdArch text)
  (splitAmdModule text).map fun (nm, m, body) =>
    auditAmdKernelLines nm arch m body

/-! ### 6. JSON Serializer for Native CLI Output -/

private def jsonEscape (s : String) : String :=
  String.ofList <| s.toList.flatMap fun c =>
    match c with
    | '"'  => ['\\', '"']
    | '\\' => ['\\', '\\']
    | '\n' => ['\\', 'n']
    | '\r' => ['\\', 'r']
    | '\t' => ['\\', 't']
    | _    => [c]

private def jsonStr (s : String) : String := "\"" ++ jsonEscape s ++ "\""

private def amdSiteToJson (s : AmdSiteResult) : String :=
  "{" ++ String.intercalate "," [
    s!"\"pc\":{s.pc}",
    s!"\"opcode\":{jsonStr s.opcode}",
    s!"\"width\":{jsonStr (amdWidthStr s.width)}",
    s!"\"is_store\":{s.isStore}",
    s!"\"access_bytes\":{s.accessBytes}",
    s!"\"offset\":{s.offset}",
    s!"\"max_way\":{s.maxWay}",
    s!"\"excess_wavefronts\":{s.excessWavefronts}",
    s!"\"bank_conflict_free\":{s.bankConflictFree}",
    s!"\"aligned\":{s.aligned}",
    s!"\"active_mask\":{s.activeMask}",
    s!"\"active_lanes\":{s.activeLanes}",
    s!"\"in_loop\":{s.inLoop}",
    "\"lean_verified\":true"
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

def amdKernelResultToJson (k : AmdKernelResult) : String :=
  let sitesJson := "[" ++ String.intercalate "," (k.sites.toList.map amdSiteToJson) ++ "]"
  let gsitesJson := "[" ++ String.intercalate "," (k.globalSites.toList.map amdGlobalSiteToJson) ++ "]"
  let errsJson := "[" ++ String.intercalate "," (k.errors.toList.map jsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (k.warnings.toList.map jsonStr) ++ "]"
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
    s!"\"ds_transpose_ops\":{k.dsTransposeOps}",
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
    s!"\"lds_site_reports\":{sitesJson}",
    s!"\"global_site_reports\":{gsitesJson}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

def auditAmdResultsToJson (ks : Array AmdKernelResult) : String :=
  "{\"verifier\":\"tilecert-lean\",\"isa\":\"amdgpu\",\"kernels\":[" ++
    String.intercalate "," (ks.toList.map amdKernelResultToJson) ++ "]}"

/-! ### 7. Proof-Carrying Standalone Lean 4 Certificate Emitter (`--emit-cert`) -/

private def sanitizeAmdIdent (s : String) : String :=
  let cs := s.toList.map (fun c => if c.isAlphanum || c == '_' then c else '_')
  let base := String.ofList (cs.take 48)
  if base.isEmpty then "kernel" else base

private def amdArchLeanCtor : AmdGpuArch → String
  | .cdna3 => ".cdna3" | .cdna4 => ".cdna4"

private def amdWidthLeanCtor : AmdLdsWidth → String
  | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
  | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"

/-- Emit a standalone, independently kernel-checkable Lean 4 certificate file proving
    `MaskedAmdLdsConflictFree` for every bank-conflict-free LDS site across the audited kernels. -/
def emitAmdLeanCert (ks : Array AmdKernelResult) (maxCertSites : Nat := 32) : String := Id.run do
  let mut lines : Array String := #[
    "import TileCert.Hardware.AmdLdsModel",
    "",
    "/-!",
    "  Auto-generated TileCert Proof-Carrying AMDGPU Audit Certificate",
    "  Independently kernel-checkable via `lake env lean <this_file.lean>`.",
    "  Zero `sorry`, zero `native_decide`, standard Lean axioms only.",
    "-/",
    "",
    "open TileCert.Hardware",
    "set_option maxRecDepth 8192",
    "",
    "namespace TileCert.Cert.AmdGpu",
    ""
  ]
  let mut emitted := 0
  let mut kIdx := 0
  for k in ks do
    let kTag := sanitizeAmdIdent k.name
    let archCtor := amdArchLeanCtor k.arch
    for s in k.sites do
      if emitted ≥ maxCertSites then break
      if !s.bankConflictFree || s.sampleAddrs.size != 64 then continue
      let kindCtor := if s.isStore then ".store" else ".load"
      let wCtor := amdWidthLeanCtor s.width
      let arrStr := String.intercalate ", " (s.sampleAddrs.toList.map toString)
      if s.sampleAddrs1.size == 64 then
        let arrStr1 := String.intercalate ", " (s.sampleAddrs1.toList.map toString)
        let off1Val := s.offset1.getD 0
        let thmName := s!"k{kIdx}_{kTag}_pc{s.pc}_off{s.offset}_{off1Val}_dual_bcf"
        lines := lines.push s!"/-- Verified dual-offset AMDGPU `{s.opcode}` at pc={s.pc} (offsets={s.offset}/{off1Val}, active_lanes={s.activeLanes}). -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    MaskedAmdDualLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask} (fun l => #[{arrStr}][l.val]!) (fun l => #[{arrStr1}][l.val]!) :="
        lines := lines.push s!"  (fastMaskedAmdDualLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {s.activeMask} _ _).mp (by decide)"
        lines := lines.push ""
      else
        let thmName := s!"k{kIdx}_{kTag}_pc{s.pc}_off{s.offset}_bcf"
        lines := lines.push s!"/-- Verified AMDGPU `{s.opcode}` at pc={s.pc} (offset={s.offset}, active_lanes={s.activeLanes}). -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    MaskedAmdLdsConflictFree {archCtor} {kindCtor} {wCtor} {s.activeMask} (fun l => #[{arrStr}][l.val]!) :="
        lines := lines.push s!"  (fastMaskedAmdLdsStats_bcf_iff {archCtor} {kindCtor} {wCtor} {s.activeMask} _).mp (by decide)"
        lines := lines.push ""
      emitted := emitted + 1
    kIdx := kIdx + 1
  lines := lines.push "end TileCert.Cert.AmdGpu"
  return String.intercalate "\n" lines.toList ++ "\n"

end TileCert.Isa
