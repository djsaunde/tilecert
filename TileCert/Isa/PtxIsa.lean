/-
  TileCert.Isa.PtxIsa
  ===================
  Verified Lean 4 NVPTX (`sm_80` / `sm_89` / `sm_90a` / `sm_100a` / `sm_103a` / `sm_120`)
  ISA operational semantics, module parser, CFG-aware symbolic address slicer, predicate-mask
  analyzer, Blackwell `tcgen05` TMEM auditor, and shared-memory bank-conflict verifier.

  Eliminates Python from the Trusted Computing Base (TCB) for NVPTX verification:
  - Typed `PtxInstr` AST and exact 32-lane `UInt32` + 32-bit predicate operational semantics
    (`stepPtxInstr`).
  - Mechanized soundness theorems (standard Lean axioms only, zero `sorry` / `native_decide`):
      * `checkPtxSiteBcf_eq_true_iff`: executable site checker ↔ `MaskedBankConflictFree`
      * `electSync_site_bcf`: `elect.sync` single-lane guard guarantees `MaskedBankConflictFree`
      * `predAnd_preserves_bcf`: predicate narrowing preserves `MaskedBankConflictFree`
      * `checkTmemInstrBounds_iff`: executable TMEM bounds checker ↔ `TmemModel` specification
      * `checkAllPtxSitesBcf_eq_true_iff`: whole-program soundness over `stepPtxInstr`
  - Compiled native PTX module auditor (`auditPtxText`) with full CFG-aware symbolic slicing,
    loop IV (`k`) sweeping, `@%p` / `elect.sync` / `setp` / forward-skip active-lane masking,
    `tcgen05` TMEM column-bounds & packing verification, and arch/SMEM capacity checks.
-/

import Std.Data.HashMap
import Std.Data.HashSet
import TileCert.Hardware.BankModel
import TileCert.Hardware.DescriptorModel
import TileCert.Hardware.Parametric
import TileCert.Hardware.TmemModel
import TileCert.Isa.Common

namespace TileCert.Isa

open TileCert.Hardware

/-! ### 1. Typed NVPTX ISA AST & Exact 32-Lane Operational Semantics -/

inductive PtxBinOp where
  | add | sub | mul | div | rem | shl | shr | band | bor | bxor
  | minU | minS | maxU | maxS | mulHiU | mulHiS
  | ashr | ashr16 | shr16 | shl16 | mulWideS16 | mulWideU16
  deriving Repr, BEq, DecidableEq

inductive PtxUnOp where
  | brev | clz | popc | bnot | neg | absS
  | sext8 | sext16 | zext8 | zext16
  deriving Repr, BEq, DecidableEq

inductive PtxShflMode where
  | bfly | up | down | idx
  deriving Repr, BEq, DecidableEq

inductive PtxCmpOp where
  | eq | ne | lt | le | gt | ge
  deriving Repr, BEq, DecidableEq

inductive PtxPredBinOp where
  | band | bor | bxor
  deriving Repr, BEq, DecidableEq

inductive PtxOperand where
  | reg (name : String)
  | lit (val : UInt32)
  | laneId
  | zero
  | unknown
  deriving Repr, BEq, DecidableEq

inductive PtxPredGuard where
  | none
  | pos (preg : String)
  | neg (preg : String)
  deriving Repr, BEq, DecidableEq

inductive PtxInstr where
  | label (name : String)
  | mov (dst : String) (src : PtxOperand)
  | binOp (op : PtxBinOp) (dst : String) (a b : PtxOperand)
  | mad (dst : String) (a b c : PtxOperand)
  | lop3 (dst : String) (a b c : PtxOperand) (imm : Nat)
  | electSync (dstPred : String)
  | movPred (dst : String) (src : String)
  | notPred (dst : String) (src : String)
  | predBinOp (op : PtxPredBinOp) (dst a b : String)
  | setp (op : PtxCmpOp) (signed : Bool) (dst : String) (dstNeg? : Option String) (a b : PtxOperand)
  | smemMem (opcode : String) (width : AccessWidth) (kind : AccessKind)
            (guard : PtxPredGuard) (addr : PtxOperand) (offset : Int)
  | invalidate (dst : String)
  | nop
  deriving Repr, BEq, Inhabited

abbrev LaneVec32 := Fin 32 → UInt32

def laneVec32Const (v : UInt32) : LaneVec32 := fun _ => v
def laneVec32Id : LaneVec32 := fun l => UInt32.ofNat l.val

structure PtxWarpState where
  regs  : String → Option LaneVec32
  preds : String → Option Nat

def PtxWarpState.init : PtxWarpState := {
  regs  := fun _ => none
  preds := fun _ => none
}

@[inline] def PtxWarpState.setReg (st : PtxWarpState) (r : String) (v : Option LaneVec32) : PtxWarpState :=
  { st with regs := fun k => if k == r then v else st.regs k }

@[inline] def PtxWarpState.setPred (st : PtxWarpState) (p : String) (m : Option Nat) : PtxWarpState :=
  { st with preds := fun k => if k == p then m else st.preds k }

@[inline] def PtxWarpState.evalOperand (st : PtxWarpState) : PtxOperand → Option LaneVec32
  | .reg r   => st.regs r
  | .lit v   => some (laneVec32Const v)
  | .laneId  => some laneVec32Id
  | .zero    => some (laneVec32Const 0)
  | .unknown => none

@[inline] def toSigned32 (x : UInt32) : Int :=
  if x.toNat ≥ 0x80000000 then Int.ofNat x.toNat - 0x100000000 else Int.ofNat x.toNat

@[inline] def toSigned16 (x : UInt32) : Int :=
  let lo := x.toNat &&& 0xFFFF
  if lo ≥ 0x8000 then Int.ofNat lo - 0x10000 else Int.ofNat lo

@[inline] def evalPtxBinOp (op : PtxBinOp) (a b : UInt32) : UInt32 :=
  match op with
  | .add    => a + b
  | .sub    => a - b
  | .mul    => a * b
  | .div    => if b == 0 then 0 else a / b
  | .rem    => if b == 0 then 0 else a % b
  | .shl    => a <<< (b &&& 31)
  | .shr    => a >>> (b &&& 31)
  | .band   => a &&& b
  | .bor    => a ||| b
  | .bxor   => a ^^^ b
  | .minU   => if a ≤ b then a else b
  | .minS   => if toSigned32 a ≤ toSigned32 b then a else b
  | .maxU   => if a ≥ b then a else b
  | .maxS   => if toSigned32 a ≥ toSigned32 b then a else b
  | .mulHiU => UInt32.ofNat ((a.toNat * b.toNat) >>> 32)
  | .mulHiS =>
      let prod : Int := toSigned32 a * toSigned32 b
      let p64 : Nat :=
        if prod < 0 then (prod + (0x10000000000000000 : Int)).toNat
        else prod.toNat
      UInt32.ofNat (p64 >>> 32)
  | .ashr =>
      let sh := b.toNat
      if sh ≥ 32 then
        if a.toNat ≥ 0x80000000 then UInt32.ofNat 0xFFFFFFFF else 0
      else if a.toNat ≥ 0x80000000 then
        let mask := if sh == 0 then 0 else (0xFFFFFFFF <<< (32 - sh)) &&& 0xFFFFFFFF
        UInt32.ofNat ((a.toNat >>> sh) ||| mask)
      else
        UInt32.ofNat (a.toNat >>> sh)
  | .ashr16 =>
      let lo := a.toNat &&& 0xFFFF
      let sh := b.toNat
      let res16 :=
        if sh ≥ 16 then
          if lo ≥ 0x8000 then 0xFFFF else 0
        else if lo ≥ 0x8000 then
          let mask := if sh == 0 then 0 else (0xFFFF <<< (16 - sh)) &&& 0xFFFF
          ((lo >>> sh) ||| mask) &&& 0xFFFF
        else
          (lo >>> sh) &&& 0xFFFF
      UInt32.ofNat res16
  | .shr16 =>
      let lo := a.toNat &&& 0xFFFF
      let sh := b.toNat
      UInt32.ofNat (if sh ≥ 16 then 0 else lo >>> sh)
  | .shl16 =>
      let lo := a.toNat &&& 0xFFFF
      let sh := b.toNat
      UInt32.ofNat (if sh ≥ 16 then 0 else (lo <<< sh) &&& 0xFFFF)
  | .mulWideS16 =>
      let prod : Int := toSigned16 a * toSigned16 b
      let u32 : Nat :=
        if prod < 0 then (prod + (0x100000000 : Int)).toNat
        else prod.toNat
      UInt32.ofNat (u32 &&& 0xFFFFFFFF)
  | .mulWideU16 =>
      UInt32.ofNat ((a.toNat &&& 0xFFFF) * (b.toNat &&& 0xFFFF))

@[inline] def evalPtxUnOp (op : PtxUnOp) (x : UInt32) : UInt32 :=
  match op with
  | .brev =>
      let xn := x.toNat
      let res := (List.range 32).foldl (fun acc bit =>
        if xn.testBit bit then acc ||| (1 <<< (31 - bit)) else acc) 0
      UInt32.ofNat res
  | .clz =>
      let xn := x.toNat
      let hi := (List.range 32).foldl (fun acc bit =>
        if xn.testBit bit then some bit else acc) (none : Option Nat)
      match hi with
      | some b => UInt32.ofNat (31 - b)
      | none   => UInt32.ofNat 32
  | .popc =>
      let xn := x.toNat
      let res := (List.range 32).foldl (fun acc bit =>
        if xn.testBit bit then acc + 1 else acc) 0
      UInt32.ofNat res
  | .bnot   => x ^^^ 0xFFFFFFFF
  | .neg    => 0 - x
  | .absS   => if x.toNat ≥ 0x80000000 then 0 - x else x
  | .sext8  =>
      let b := x.toNat &&& 0xFF
      UInt32.ofNat (if b ≥ 0x80 then b ||| 0xFFFFFF00 else b)
  | .sext16 =>
      let h := x.toNat &&& 0xFFFF
      UInt32.ofNat (if h ≥ 0x8000 then h ||| 0xFFFF0000 else h)
  | .zext8  => UInt32.ofNat (x.toNat &&& 0xFF)
  | .zext16 => UInt32.ofNat (x.toNat &&& 0xFFFF)

@[inline] def evalPtxPrmt (a b sel : UInt32) : UInt32 :=
  let an := a.toNat
  let bn := b.toNat
  let sn := sel.toNat
  let res := (List.range 4).foldl (fun acc i =>
    let nib := (sn >>> (4 * i)) &&& 0xF
    let srcIdx := nib &&& 7
    let srcByte :=
      if srcIdx < 4 then (an >>> (8 * srcIdx)) &&& 0xFF
      else (bn >>> (8 * (srcIdx - 4))) &&& 0xFF
    let outByte :=
      if nib ≥ 8 then (if srcByte ≥ 0x80 then 0xFF else 0x00)
      else srcByte
    acc ||| (outByte <<< (8 * i))) 0
  UInt32.ofNat res

@[inline] def evalPtxShflLane (mode : PtxShflMode) (lane : Nat) (off : Nat) (clamp : Nat) : Nat :=
  let l := lane % 32
  match mode with
  | .bfly =>
      let seg := if clamp == 0 then 31 else clamp &&& 0x1F
      let src := l ^^^ (off % 32)
      if src ≤ (l ||| seg) then src else l
  | .down =>
      let maxL := if clamp == 0 then 31 else clamp &&& 0x1F
      if l + off ≤ maxL then l + off else l
  | .up =>
      let minL := clamp &&& 0x1F
      if l ≥ minL + off then l - off else l
  | .idx =>
      let segMask := (clamp >>> 8) &&& 0x1F
      let minL := l &&& segMask
      let maxL := clamp &&& 0x1F
      let src := minL ||| (off &&& (31 ^^^ segMask))
      if src ≤ maxL then src else l

@[inline] def evalPtxLop3U32 (a b c : UInt32) (imm : Nat) : UInt32 :=
  let an := a.toNat
  let bn := b.toNat
  let cn := c.toNat
  let res := (List.range 32).foldl (fun acc bit =>
    let idx := ((if an.testBit bit then 4 else 0) +
                (if bn.testBit bit then 2 else 0) +
                (if cn.testBit bit then 1 else 0))
    if imm.testBit idx then acc ||| (1 <<< bit) else acc) 0
  UInt32.ofNat res

@[inline] def evalPtxCmpLane (op : PtxCmpOp) (signed : Bool) (a b : UInt32) : Bool :=
  if signed then
    let sa := toSigned32 a
    let sb := toSigned32 b
    match op with
    | .eq => sa == sb | .ne => sa != sb | .lt => sa < sb
    | .le => sa ≤ sb  | .gt => sa > sb  | .ge => sa ≥ sb
  else
    match op with
    | .eq => a == b | .ne => a != b | .lt => a < b
    | .le => a ≤ b  | .gt => a > b  | .ge => a ≥ b

def evalPtxCmpMask32 (op : PtxCmpOp) (signed : Bool) (a b : LaneVec32) : Nat :=
  (List.finRange 32).foldl (fun acc l =>
    if evalPtxCmpLane op signed (a l) (b l) then acc ||| (1 <<< l.val) else acc) 0

@[inline] def PtxWarpState.evalGuardMask (st : PtxWarpState) : PtxPredGuard → Nat
  | .none => fullWarpMask32
  | .pos p => (st.preds p).getD fullWarpMask32
  | .neg p =>
      match st.preds p with
      | some m => fullWarpMask32 ^^^ (m &&& fullWarpMask32)
      | none   => fullWarpMask32

/-- Single-step 32-lane operational semantics for one NVPTX instruction. -/
def stepPtxInstr (st : PtxWarpState) (ins : PtxInstr) : PtxWarpState :=
  match ins with
  | .label _ | .nop | .smemMem _ _ _ _ _ _ => st
  | .invalidate dst => st.setReg dst none
  | .mov dst src => st.setReg dst (st.evalOperand src)
  | .binOp op dst a b =>
      match st.evalOperand a, st.evalOperand b with
      | some va, some vb => st.setReg dst (some fun l => evalPtxBinOp op (va l) (vb l))
      | _, _ => st.setReg dst none
  | .mad dst a b c =>
      match st.evalOperand a, st.evalOperand b, st.evalOperand c with
      | some va, some vb, some vc => st.setReg dst (some fun l => va l * vb l + vc l)
      | _, _, _ => st.setReg dst none
  | .lop3 dst a b c imm =>
      match st.evalOperand a, st.evalOperand b, st.evalOperand c with
      | some va, some vb, some vc => st.setReg dst (some fun l => evalPtxLop3U32 (va l) (vb l) (vc l) imm)
      | _, _, _ => st.setReg dst none
  | .electSync dstPred =>
      st.setPred dstPred (some 1)
  | .movPred dst src =>
      if src == "1" || src == "true" then st.setPred dst (some fullWarpMask32)
      else if src == "0" || src == "false" then st.setPred dst (some 0)
      else st.setPred dst (st.preds src)
  | .notPred dst src =>
      match st.preds src with
      | some m => st.setPred dst (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
      | none   => st.setPred dst none
  | .predBinOp op dst a b =>
      match st.preds a, st.preds b with
      | some ma, some mb =>
          let res := match op with
            | .band => (ma &&& mb) &&& fullWarpMask32
            | .bor  => (ma ||| mb) &&& fullWarpMask32
            | .bxor => (ma ^^^ mb) &&& fullWarpMask32
          st.setPred dst (some res)
      | _, _ => st.setPred dst none
  | .setp op signed dst dstNeg? a b =>
      match st.evalOperand a, st.evalOperand b with
      | some va, some vb =>
          let m := evalPtxCmpMask32 op signed va vb
          let st1 := st.setPred dst (some m)
          match dstNeg? with
          | some dn => st1.setPred dn (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
          | none    => st1
      | _, _ =>
          let st1 := st.setPred dst none
          match dstNeg? with
          | some dn => st1.setPred dn none
          | none    => st1

/-! ### 2. Mechanized Soundness Theorems (NVPTX Semantics → `MaskedBankConflictFree` & `TmemModel`) -/

/-- Exact 32-bit wrapped byte address function for a PTX shared-memory site. -/
@[inline] def ptxSiteAddrFn (va : LaneVec32) (off : Int) : Fin 32 → Nat :=
  fun l =>
    let offU : Nat := (off % (0x100000000 : Int)).toNat
    ((va l).toNat + offU) % 0x100000000

/-- Executable site-level bank-conflict verifier backed by `checkMaskedBankConflictFree`. -/
def checkPtxSiteBcf (kind : AccessKind) (w : AccessWidth) (mask : Nat)
    (va : LaneVec32) (off : Int) : Bool :=
  checkMaskedBankConflictFree kind w mask (ptxSiteAddrFn va off)

/-- **Soundness & Completeness of `checkPtxSiteBcf`:**
    Executable verdict equals `true` iff the 32-lane warp access under `mask` provably
    satisfies `MaskedBankConflictFree`. -/
theorem checkPtxSiteBcf_eq_true_iff (kind : AccessKind) (w : AccessWidth) (mask : Nat)
    (va : LaneVec32) (off : Int) :
    checkPtxSiteBcf kind w mask va off = true ↔
      MaskedBankConflictFree kind w mask (ptxSiteAddrFn va off) :=
  checkMaskedBankConflictFree_eq_true_iff kind w mask (ptxSiteAddrFn va off)

/-- **Fast-Checker Equivalence for PTX Sites:**
    The `O(lanes × words)` runtime `fastMaskedBankStats` used by `auditPtxKernel` agrees
    bit-for-bit with `checkPtxSiteBcf` (and thus with `MaskedBankConflictFree`). -/
theorem checkPtxSiteBcf_eq_fastStats (kind : AccessKind) (w : AccessWidth) (mask : Nat)
    (va : LaneVec32) (off : Int) :
    checkPtxSiteBcf kind w mask va off =
      (fastMaskedBankStats kind w mask (ptxSiteAddrFn va off)).1 := by
  apply Bool.eq_iff_iff.mpr
  rw [checkPtxSiteBcf_eq_true_iff, fastMaskedBankStats_bcf_iff]

/-- **Single-Lane Election Theorem (`elect.sync`):**
    Any shared-memory load or store predicated on a register produced by `elect.sync`
    executes on at most one elected lane (`lane 0`, mask `1 = 1 <<< 0`) and is therefore
    provably bank-conflict-free for every access width and load/store kind. -/
theorem electSync_site_bcf (kind : AccessKind) (w : AccessWidth)
    (st : PtxWarpState) (p : String) (va : LaneVec32) (off : Int) :
    checkPtxSiteBcf kind w ((stepPtxInstr st (.electSync p)).evalGuardMask (.pos p)) va off = true := by
  have hmask : (stepPtxInstr st (.electSync p)).evalGuardMask (.pos p) = 1 <<< (⟨0, by decide⟩ : Fin 32).val := by
    simp [stepPtxInstr, PtxWarpState.setPred, PtxWarpState.evalGuardMask]
  rw [checkPtxSiteBcf_eq_true_iff, hmask]
  exact maskedBankConflictFree_single_lane kind w ⟨0, by decide⟩ (ptxSiteAddrFn va off)

/-- **Predicate Conjunction Monotonicity (`and.pred` / nested `@%p`):**
    Intersecting an active-lane mask with any predicate `pm` never activates an inactive lane. -/
theorem predAnd_lane_subset (mask pm : Nat) (l : Fin 32) :
    laneActive32 (mask &&& pm) l = true → laneActive32 mask l = true := by
  intro h
  unfold laneActive32 at h ⊢
  rw [Nat.testBit_and, Bool.and_eq_true] at h
  exact h.1

/-- **Predicate Narrowing Preserves Bank-Conflict-Freedom:**
    Any bank-conflict-free warp access remains bank-conflict-free under any tighter predicate mask. -/
theorem predAnd_preserves_bcf (kind : AccessKind) (w : AccessWidth)
    (mask pm : Nat) (addr : Fin 32 → Nat)
    (hbcf : MaskedBankConflictFree kind w mask addr) :
    MaskedBankConflictFree kind w (mask &&& pm) addr :=
  maskedBankConflictFree_mono kind w (mask &&& pm) mask addr (predAnd_lane_subset mask pm) hbcf

/-- Executable per-instruction Blackwell `tcgen05` TMEM column-bounds check. -/
def checkTmemInstrBounds (shape : TmemShape) (mult : Nat) (packing : TmemPacking)
    (colOffset allocCols : Nat) : Bool :=
  decide (colOffset + tmemColsPerInstr shape mult packing ≤ allocCols ∧
          allocCols ≤ SM100_MAX_TMEM_COLS)

/-- **Soundness & Completeness of `checkTmemInstrBounds`:**
    Directly ties the compiled PTX TMEM checker to `TileCert.Hardware.tmemOpInBounds`. -/
theorem checkTmemInstrBounds_iff (shape : TmemShape) (mult : Nat) (packing : TmemPacking)
    (colOffset allocCols : Nat) :
    checkTmemInstrBounds shape mult packing colOffset allocCols = true ↔
      tmemOpInBounds allocCols
        { shape := shape, instrMult := mult, packing := packing,
          baseCol := colOffset, colStride := 0, numIters := 1 } := by
  unfold checkTmemInstrBounds tmemOpInBounds TmemOpSpec.maxCol TmemOpSpec.colSpan
  simp

/-- **Whole-Program Soundness Spec (`AllPtxSitesBcf`):**
    Asserts that every sliced `smemMem` instruction reached during 32-lane execution of `prog`
    satisfies `MaskedBankConflictFree` under its exact predicate mask. -/
def AllPtxSitesBcf : PtxWarpState → List PtxInstr → Prop
  | _, [] => True
  | st, ins :: rest =>
      (match ins with
       | .smemMem _ w kind guard addrOp off =>
           match st.evalOperand addrOp with
           | some va => MaskedBankConflictFree kind w (st.evalGuardMask guard) (ptxSiteAddrFn va off)
           | none => True
       | _ => True) ∧
      AllPtxSitesBcf (stepPtxInstr st ins) rest

/-- Executable whole-program checker matching `AllPtxSitesBcf`. -/
def checkAllPtxSitesBcf : PtxWarpState → List PtxInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .smemMem _ w kind guard addrOp off =>
            match st.evalOperand addrOp with
            | some va => checkPtxSiteBcf kind w (st.evalGuardMask guard) va off
            | none => true
        | _ => true
      okHere && checkAllPtxSitesBcf (stepPtxInstr st ins) rest

/-- **End-to-End Whole-Program Soundness & Completeness Theorem:**
    `checkAllPtxSitesBcf st prog = true` iff EVERY sliced SMEM site in `prog` provably
    satisfies `MaskedBankConflictFree` under the exact 32-lane NVPTX operational semantics. -/
theorem checkAllPtxSitesBcf_eq_true_iff (st : PtxWarpState) (prog : List PtxInstr) :
    checkAllPtxSitesBcf st prog = true ↔ AllPtxSitesBcf st prog := by
  induction prog generalizing st with
  | nil => simp [checkAllPtxSitesBcf, AllPtxSitesBcf]
  | cons ins rest ih =>
      simp only [checkAllPtxSitesBcf, AllPtxSitesBcf, Bool.and_eq_true]
      rw [ih (stepPtxInstr st ins)]
      apply and_congr_left
      intro _
      cases ins with
      | smemMem op w kind guard addrOp off =>
          cases h : st.evalOperand addrOp with
          | none => simp [h]
          | some va =>
              simp only [h]
              exact checkPtxSiteBcf_eq_true_iff kind w (st.evalGuardMask guard) va off
      | _ => simp

/-! ### 3. Native Compiled NVPTX Parser, CFG-Aware Symbolic Slicer & Auditor -/

private def trimS (s : String) : String := s.trimAscii.toString

@[inline] private def hasSub (s sub : String) : Bool := fastHasSub s sub

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '.' || c == '$' || c == '%'

private def parseNatHexDec? (s : String) : Option Nat := Id.run do
  let n := s.utf8ByteSize
  let mut b := 0
  let mut e := n
  while b < e && isAsciiWs (fastByteAt s b) do b := b + 1
  while e > b && isAsciiWs (fastByteAt s (e - 1)) do e := e - 1
  if b ≥ e then return none
  if b + 2 ≤ e && fastByteAt s b == 48 && (fastByteAt s (b + 1) == 120 || fastByteAt s (b + 1) == 88) then
    let mut i := b + 2
    if i ≥ e then return none
    let mut acc : Nat := 0
    while i < e do
      let ch := fastByteAt s i
      let d : Nat :=
        if 48 ≤ ch && ch ≤ 57 then (ch - 48).toNat
        else if 97 ≤ ch && ch ≤ 102 then (ch - 97).toNat + 10
        else if 65 ≤ ch && ch ≤ 70 then (ch - 65).toNat + 10
        else 99
      if d ≥ 16 then return none
      acc := acc * 16 + d
      i := i + 1
    return some acc
  else
    let mut i := b
    let mut acc : Nat := 0
    while i < e do
      let ch := fastByteAt s i
      if 48 ≤ ch && ch ≤ 57 then
        acc := acc * 10 + (ch - 48).toNat
        i := i + 1
      else return none
    return some acc

private def parseIntConst? (s : String) : Option Int :=
  let t := trimS s
  if t.isEmpty then none
  else if fastByteAt t 0 == 45 then
    (parseNatHexDec? (fastSlice t 1 t.utf8ByteSize)).map (fun n => -(Int.ofNat n))
  else if fastByteAt t 0 == 43 then
    (parseNatHexDec? (fastSlice t 1 t.utf8ByteSize)).map Int.ofNat
  else
    (parseNatHexDec? t).map Int.ofNat

@[inline] private def splitFirstWsPtx (s : String) : (String × String) := fastSplitFirstWs s

private def splitPtxOperands (s : String) : List String := Id.run do
  let n := s.utf8ByteSize
  let mut out : Array String := #[]
  let mut start := 0
  let mut depth : Nat := 0
  let mut i := 0
  while i < n do
    let b := fastByteAt s i
    if b == 123 || b == 91 then depth := depth + 1
    else if b == 125 || b == 93 then depth := depth - 1
    else if b == 44 && depth == 0 then
      let tok := fastTrimSlice s start i
      if !tok.isEmpty then out := out.push tok
      start := i + 1
    i := i + 1
  let tok := fastTrimSlice s start n
  if !tok.isEmpty then out := out.push tok
  return out.toList

private def splitPtxStmts (line : String) : List String := Id.run do
  let n := line.utf8ByteSize
  let mut out : Array String := #[]
  let mut start := 0
  let mut depth : Nat := 0
  let mut i := 0
  while i < n do
    let b := fastByteAt line i
    if b == 123 then depth := depth + 1
    else if b == 125 then depth := depth - 1
    else if b == 59 && depth == 0 then
      let tok := fastTrimSlice line start i
      if !tok.isEmpty then out := out.push tok
      start := i + 1
    i := i + 1
  let tok := fastTrimSlice line start n
  if !tok.isEmpty then out := out.push tok
  return out.toList

/-- Strip `/* ... */` block comments and `//` line comments from PTX text using zero-`List`
    `ByteArray.copySlice` spans (handles 17 MB+ PTX files in milliseconds). -/
private def stripPtxComments (ptx : String) : String := Id.run do
  let bytes := ptx.toUTF8
  let n := bytes.size
  let mut out := ByteArray.emptyWithCapacity n
  let mut spanStart := 0
  let mut i := 0
  let mut inBlock := false
  let mut inLine := false
  while i < n do
    let b := bytes.get! i
    if inBlock then
      if b == 42 && i + 1 < n && bytes.get! (i + 1) == 47 then
        inBlock := false
        i := i + 2
        spanStart := i
      else
        if b == 10 then out := out.push 10
        i := i + 1
    else if inLine then
      if b == 10 then
        inLine := false
        out := out.push 10
        i := i + 1
        spanStart := i
      else
        i := i + 1
    else
      if b == 47 && i + 1 < n && bytes.get! (i + 1) == 42 then
        if i > spanStart then
          out := ByteArray.copySlice bytes spanStart out out.size (i - spanStart) false
        inBlock := true
        i := i + 2
      else if b == 47 && i + 1 < n && bytes.get! (i + 1) == 47 then
        if i > spanStart then
          out := ByteArray.copySlice bytes spanStart out out.size (i - spanStart) false
        inLine := true
        i := i + 2
      else
        i := i + 1
  if !inBlock && !inLine && n > spanStart then
    out := ByteArray.copySlice bytes spanStart out out.size (n - spanStart) false
  return (String.fromUTF8? out).getD ""

private def ptxTypeBytes (t : String) : Nat :=
  let s := if t.startsWith "." then (t.drop 1).toString else t
  match s with
  | "b8" | "u8" | "s8" | "e4m3" | "e5m2" | "pred" => 1
  | "b16" | "u16" | "s16" | "f16" | "bf16" => 2
  | "b32" | "u32" | "s32" | "f32" | "tf32" => 4
  | "b64" | "u64" | "s64" | "f64" => 8
  | "b128" | "v4" => 16
  | _ => 4

private def ptxAccessBytes (op : String) : Nat :=
  if hasSub op "ldmatrix" || hasSub op "stmatrix" then 16
  else if op.startsWith "atom." || op.startsWith "red." then
    if hasSub op ".b64" || hasSub op ".u64" || hasSub op ".s64" || hasSub op ".f64" then 8
    else if hasSub op ".f16x2" || hasSub op ".bf16x2" then 4
    else if hasSub op ".b16" || hasSub op ".u16" || hasSub op ".s16" || hasSub op ".f16" || hasSub op ".bf16" then 2
    else 4
  else if hasSub op ".v8." || hasSub op ".b256" then
    if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" || hasSub op ".b256" then 32
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 16
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 8
    else 32
  else if hasSub op ".v4." then
    if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 32
    else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 16
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 8
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 4
    else 16
  else if hasSub op ".v2." then
    if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 16
    else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 8
    else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 4
    else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 2
    else 8
  else if hasSub op ".b128" || hasSub op ".v4.b32" then 16
  else if hasSub op ".u64" || hasSub op ".s64" || hasSub op ".b64" || hasSub op ".f64" then 8
  else if hasSub op ".f16x2" || hasSub op ".bf16x2" then 4
  else if hasSub op ".u32" || hasSub op ".s32" || hasSub op ".b32" || hasSub op ".f32" then 4
  else if hasSub op ".u16" || hasSub op ".s16" || hasSub op ".b16" || hasSub op ".f16" || hasSub op ".bf16" then 2
  else if hasSub op ".u8" || hasSub op ".s8" || hasSub op ".b8" then 1
  else 4

private def accessWidthFromBytes (nb : Nat) : AccessWidth :=
  if nb ≥ 32 then .b256
  else if nb ≥ 16 then .b128
  else if nb == 8 then .b64
  else if nb == 2 then .b16
  else if nb == 1 then .b8
  else .b32

/-- Exact `AccessWidth` for NVPTX shared-memory instructions, preserving `ldmatrix`/`stmatrix`
    `.x1` (1 phase × lanes `0..7`), `.x2` (2 phases × lanes `0..15`), and `.x4` (4 phases × lanes `0..31`)
    so inactive pointer lanes in `.x1`/`.x2` never produce false-positive bank conflicts. -/
private def ptxAccessWidth (op : String) : AccessWidth :=
  if hasSub op "ldmatrix" || hasSub op "stmatrix" then
    if hasSub op ".x1" then .ldmatrix_x1
    else if hasSub op ".x2" then .ldmatrix_x2
    else .ldmatrix_x4
  else
    accessWidthFromBytes (ptxAccessBytes op)

private def parseAddrBracket (tok : String) : (String × Int) := Id.run do
  let t := trimS tok
  let n0 := t.utf8ByteSize
  let inner :=
    if n0 ≥ 2 && fastByteAt t 0 == 91 && fastByteAt t (n0 - 1) == 93 then
      fastTrimSlice t 1 (n0 - 1)
    else t
  let n := inner.utf8ByteSize
  let mut i := 0
  while i < n && isPtxIdentByte (fastByteAt inner i) do i := i + 1
  let reg := fastSlice inner 0 i
  let rest := fastTrimSlice inner i n
  if rest.isEmpty then return (inner, 0)
  let r0 := fastByteAt rest 0
  if r0 == 43 then
    match parseIntConst? (fastSlice rest 1 rest.utf8ByteSize) with
    | some v => return (reg, v)
    | none => return (inner, 0)
  else if r0 == 45 then
    match parseIntConst? (fastSlice rest 1 rest.utf8ByteSize) with
    | some v => return (reg, -v)
    | none => return (inner, 0)
  else return (inner, 0)

structure RawPtxInst where
  opcode     : String
  dst        : Option String
  srcs       : Array String
  pred       : Option String
  isLabel    : Bool
  label      : String
  raw        : String
  sourceFile : Option String := none
  sourceLine : Option Nat := none
  scopeId    : Nat := 0
  deriving Repr, Inhabited

structure PtxSmemDecl where
  name       : String
  elemBytes  : Nat
  count      : Nat
  totalBytes : Nat
  alignBytes : Nat
  isExtern   : Bool
  baseOffset : Nat := 0
  deriving Repr

private def isSmemDeclLine (ln : String) : Bool :=
  let s := trimS ln
  s.startsWith ".shared" || s.startsWith ".extern .shared" ||
  s.startsWith ".visible .shared" || s.startsWith ".weak .shared" ||
  s.startsWith ".common .shared" || s.startsWith ".visible .extern .shared"

private def parseSmemDecl? (ln : String) : Option PtxSmemDecl := Id.run do
  let mut s := trimS ln
  if s.endsWith ";" then s := trimS (s.dropEnd 1).toString
  let mut isExt := false
  let mut stripping := true
  while stripping do
    if s.startsWith ".extern" then
      isExt := true
      let (_, rest) := splitFirstWsPtx s
      s := rest
    else if s.startsWith ".visible" || s.startsWith ".weak" || s.startsWith ".common" then
      let (_, rest) := splitFirstWsPtx s
      s := rest
    else
      stripping := false
  if !s.startsWith ".shared" then return none
  let (_, rest0) := splitFirstWsPtx s
  let mut cur := rest0
  let mut alignB := 1
  let mut vecLen := 1
  let mut doneMods := false
  while !doneMods do
    let (tok, rest) := splitFirstWsPtx cur
    if tok == ".align" then
      let (alTok, r2) := splitFirstWsPtx rest
      if let some a := parseNatHexDec? alTok then alignB := a
      cur := r2
    else if tok == ".v2" then
      vecLen := 2; cur := rest
    else if tok == ".v4" then
      vecLen := 4; cur := rest
    else if tok == ".v8" then
      vecLen := 8; cur := rest
    else
      doneMods := true
  let (tyTok, r3) := splitFirstWsPtx cur
  if !tyTok.startsWith "." then return none
  let eb := vecLen * ptxTypeBytes tyTok
  let restName := trimS r3
  if restName.isEmpty then return none
  match restName.splitOn "[" with
  | [nm] =>
      let n := trimS nm
      if n.isEmpty then return none
      if isExt then return some { name := n, elemBytes := eb, count := 0, totalBytes := 0, alignBytes := alignB, isExtern := true }
      return some { name := n, elemBytes := eb, count := 1, totalBytes := eb, alignBytes := alignB, isExtern := false }
  | nm :: cntPart :: _ =>
      let n := trimS nm
      let cntStr := match cntPart.splitOn "]" with | h :: _ => trimS h | [] => ""
      if isExt || cntStr.isEmpty then
        return some { name := n, elemBytes := eb, count := 0, totalBytes := 0, alignBytes := alignB, isExtern := true }
      match parseNatHexDec? cntStr with
      | some c => return some { name := n, elemBytes := eb, count := c, totalBytes := eb * c, alignBytes := alignB, isExtern := false }
      | none => return none
  | _ => return none

private def parsePtxFileDirective? (ln : String) : Option (Nat × String) :=
  let s := trimS ln
  let (kw, rest) := splitFirstWsPtx s
  if kw != ".file" then none
  else
    let (idTok, tail) := splitFirstWsPtx rest
    let idClean := if idTok.endsWith "," then trimS (idTok.dropEnd 1).toString else idTok
    match parseNatHexDec? idClean with
    | none => none
    | some fid =>
        match extractQuotedStrings tail with
        | [p] => some (fid, p)
        | dir :: fname :: _ =>
            if dir.isEmpty || fname.startsWith "/" then some (fid, fname)
            else if dir.endsWith "/" then some (fid, dir ++ fname)
            else some (fid, dir ++ "/" ++ fname)
        | [] => none

/-- Parse a PTX `.loc` directive, returning `(primaryFid, primaryLine, inlinedAtFrames)`.
    Handles `.loc <fid> <line> <col>, function_name ..., inlined_at <ufid> <uline> <ucol>`. -/
private def parsePtxLocDirective? (ln : String) : Option (Nat × Nat × List (Nat × Nat)) :=
  let s := trimS ln
  let (kw, rest) := splitFirstWsPtx s
  if kw != ".loc" then none
  else
    let cleanTok (t : String) : String :=
      let t1 := if t.endsWith "," || t.endsWith ";" then (t.dropEnd 1).toString else t
      trimS t1
    let (fTok, r1) := splitFirstWsPtx rest
    let (lTok, r2) := splitFirstWsPtx r1
    match parseNatHexDec? (cleanTok fTok), parseNatHexDec? (cleanTok lTok) with
    | some fid, some lineNo =>
        let inlined : List (Nat × Nat) :=
          match r2.splitOn "inlined_at" with
          | [] | [_] => []
          | _ :: tailParts =>
              tailParts.filterMap fun part =>
                let (ufTok, ur1) := splitFirstWsPtx (trimS part)
                let (ulTok, _) := splitFirstWsPtx ur1
                match parseNatHexDec? (cleanTok ufTok), parseNatHexDec? (cleanTok ulTok) with
                | some ufid, some uline => some (ufid, uline)
                | _, _ => none
        some (fid, lineNo, inlined)
    | _, _ => none

private def isBarrierOpcode (op : String) : Bool :=
  op.startsWith "bar.sync" || op.startsWith "barrier.sync" ||
  op.startsWith "bar.arrive" || op.startsWith "barrier.arrive" ||
  op.startsWith "cp.async.wait_all" || op.startsWith "cp.async.wait_group"

private def parseEntryName? (ln : String) : Option String :=
  let s0 := trimS ln
  let s :=
    if s0.startsWith ".visible" then (splitFirstWsPtx s0).2
    else if s0.startsWith ".weak" then (splitFirstWsPtx s0).2
    else s0
  if !s.startsWith ".entry" then none
  else
    let (_, rest) := splitFirstWsPtx s
    let nmPart := match rest.splitOn "(" with | h :: _ => trimS h | [] => ""
    if nmPart.isEmpty || !(rest.contains '(') then none else some nmPart

@[inline] private def countChar (s : String) (ch : Char) : Nat :=
  fastCountByte s ch.toNat.toUInt8

private def isNoDstOpcode (op : String) : Bool :=
  op.startsWith "st." || op.startsWith "red." || op.startsWith "cp.async" || op.startsWith "bra" ||
  op.startsWith "bar." || op.startsWith "barrier." || op.startsWith "fence." ||
  op.startsWith "membar." || op.startsWith "griddepcontrol." || op == "ret" ||
  op.startsWith "ret." || op == "exit" || op.startsWith "exit." || op == "trap" ||
  op.startsWith "stmatrix" || op.startsWith "wgmma." || op.startsWith "mbarrier." ||
  op.startsWith "tcgen05.st" || op.startsWith "tcgen05.alloc" ||
  op.startsWith "tcgen05.dealloc" || op.startsWith "tcgen05.relinquish" ||
  op.startsWith "tcgen05.mma" || op.startsWith "tcgen05.wait" ||
  op.startsWith "tcgen05.fence" || op.startsWith "tcgen05.commit" ||
  op.startsWith "tcgen05.cp"

/-- Check if `stmt` starts with `<label>:` (NOT `::` qualifier, NOT `.directive`). -/
private def splitLeadingLabel? (stmt : String) : Option (String × String) := Id.run do
  let n := stmt.utf8ByteSize
  if n == 0 || fastByteAt stmt 0 == 46 then return none
  let mut i := 0
  while i < n && isPtxIdentByte (fastByteAt stmt i) do i := i + 1
  if i == 0 || i ≥ n || fastByteAt stmt i != 58 then return none
  if i + 1 < n && fastByteAt stmt (i + 1) == 58 then return none
  return some (fastSlice stmt 0 i, fastTrimSlice stmt (i + 1) n)

structure ParsedPtxKernel where
  name         : String
  rawLines     : Array String
  insts        : Array RawPtxInst
  labels       : Std.HashMap String Nat
  scopedLabels : Std.HashMap (Nat × String) Nat := {}
  smemDecls    : Std.HashMap String PtxSmemDecl
  staticSmem   : Nat
  minLargeAlign : Option Nat

private def resolvePtxLabel? (k : ParsedPtxKernel) (fromPc : Nat) (lbl : String) : Option Nat :=
  let sc := if fromPc < k.insts.size then k.insts[fromPc]!.scopeId else 0
  if sc > 0 then
    match k.scopedLabels[(sc, lbl)]? with
    | some pc => some pc
    | none => k.labels[lbl]?
  else
    k.labels[lbl]?

private def parsePtxKernelBody (name : String) (rawLines : Array String)
    (globalSmem : Std.HashMap String PtxSmemDecl)
    (fileTable0 : Std.HashMap Nat String := {}) : ParsedPtxKernel := Id.run do
  let mut insts : Array RawPtxInst := Array.mkEmpty (rawLines.size / 2 + 8)
  let mut labels : Std.HashMap String Nat := {}
  let mut scopedLabels : Std.HashMap (Nat × String) Nat := {}
  let mut scopeStack : Array Nat := #[0]
  let mut nextScopeId : Nat := 1
  let mut smemDecls : Std.HashMap String PtxSmemDecl := {}
  let mut nextOff : Nat := 0
  for (k, d) in globalSmem.toList do
    if !d.isExtern then
      let d' := { d with baseOffset := nextOff }
      smemDecls := smemDecls.insert k d'
      nextOff := ((nextOff + max d.totalBytes 16 + 127) / 128) * 128
    else
      smemDecls := smemDecls.insert k d

  let mut localStaticSmem : Nat := 0
  let mut minLargeAlign : Option Nat := none
  let mut fileTable := fileTable0
  let mut isLibCache : Std.HashMap Nat Bool := {}
  for (fid, fpath) in fileTable0.toList do
    isLibCache := isLibCache.insert fid (TileCert.Isa.isLibraryOrHeaderPath fpath)
  let mut curFile? : Option String := none
  let mut curLine? : Option Nat := none

  for raw in rawLines do
    let mut stripped := trimS raw
    if stripped.isEmpty then continue
    if stripped == "{" then
      scopeStack := scopeStack.push nextScopeId
      nextScopeId := nextScopeId + 1
      continue
    if stripped == "}" then
      if scopeStack.size > 1 then scopeStack := scopeStack.pop
      continue
    -- Fast skip for `.reg`/`.param`/`.local`/`.pragma`/`.align` declarations (huge in mega-PTX)
    if fastByteAt stripped 0 == 46 && !fastHasSub stripped ";" then
      let b1 := fastByteAt stripped 1
      if b1 != 108 && b1 != 102 && b1 != 115 && b1 != 101 && b1 != 118 && b1 != 119 && b1 != 99 then
        continue
    if fastByteAt stripped 0 == 46 then
      if stripped.startsWith ".reg" || stripped.startsWith ".param" ||
         stripped.startsWith ".local" || stripped.startsWith ".pragma" then
        if !fastHasSub stripped "{" && !fastHasSub stripped "}" then
          continue
    let mut popAfter := false
    if stripped.startsWith "{" && !(trimS (fastSlice stripped 1 stripped.utf8ByteSize)).startsWith "%" then
      scopeStack := scopeStack.push nextScopeId
      nextScopeId := nextScopeId + 1
      stripped := trimS (fastSlice stripped 1 stripped.utf8ByteSize)
    if stripped.endsWith "}" then
      let before := trimS (fastSlice stripped 0 (stripped.utf8ByteSize - 1))
      if !before.endsWith "%" && !(hasSub before "{") then
        stripped := before
        popAfter := true
    let curScope := scopeStack.back?.getD 0
    if !stripped.isEmpty then
      for stmt0 in splitPtxStmts stripped do
        let mut stmt := trimS stmt0
        if stmt.isEmpty || stmt == "{" || stmt == "}" then continue
        if let some (lbl, rest) := splitLeadingLabel? stmt then
          if curScope > 0 then
            scopedLabels := scopedLabels.insert (curScope, lbl) insts.size
          else
            labels := labels.insert lbl insts.size
          insts := insts.push {
            opcode := "LABEL", dst := none, srcs := #[], pred := none,
            isLabel := true, label := lbl, raw := lbl ++ ":",
            sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
          }
          stmt := rest
          if stmt.isEmpty then continue
        if fastByteAt stmt 0 == 46 then
          if stmt.startsWith ".file" then
            if let some (fid, fpath) := parsePtxFileDirective? stmt then
              fileTable := fileTable.insert fid fpath
              isLibCache := isLibCache.insert fid (TileCert.Isa.isLibraryOrHeaderPath fpath)
            continue
          if stmt.startsWith ".loc" then
            if let some (fid, lno, inlined) := parsePtxLocDirective? stmt then
              let pf? := fileTable[fid]?
              let primaryIsLib := isLibCache.getD fid true
              let userLoc? :=
                if primaryIsLib || pf?.isNone then
                  inlined.findSome? fun (ufid, uline) =>
                    if !(isLibCache.getD ufid true) then
                      (fileTable[ufid]?).map (fun uf => (uf, uline))
                    else none
                else none
              match userLoc? with
              | some (uf, ul) =>
                  curFile? := some uf
                  curLine? := some ul
              | none =>
                  curFile? := pf?
                  curLine? := some lno
            continue
          if isSmemDeclLine stmt then
            if let some d := parseSmemDecl? stmt then
              if !d.isExtern then
                let d' := { d with baseOffset := nextOff }
                smemDecls := smemDecls.insert d.name d'
                nextOff := ((nextOff + max d.totalBytes 16 + 127) / 128) * 128
                localStaticSmem := localStaticSmem + d.totalBytes
                if d.totalBytes ≥ 128 then
                  minLargeAlign := some (match minLargeAlign with | some m => min m d.alignBytes | none => d.alignBytes)
              else
                smemDecls := smemDecls.insert d.name d
            continue
          continue
        let mut pred? : Option String := none
        if fastByteAt stmt 0 == 64 then
          let (pTok, rest) := splitFirstWsPtx stmt
          if pTok.utf8ByteSize > 1 && !rest.isEmpty then
            pred? := some pTok
            stmt := rest
        let splitOpcodeAndTail (s : String) : String × String := Id.run do
          let n := s.utf8ByteSize
          let mut i := 0
          while i < n do
            let b := fastByteAt s i
            if isAsciiWs b || b == 123 || b == 91 then break
            i := i + 1
          return (fastSlice s 0 i, fastTrimSlice s i n)
        let (op, tail) := splitOpcodeAndTail stmt
        if op.isEmpty then continue
        let ops := (splitPtxOperands tail).toArray
        if isNoDstOpcode op then
          insts := insts.push {
            opcode := op, dst := none, srcs := ops, pred := pred?,
            isLabel := false, label := "", raw := stmt,
            sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
          }
        else
          let dst := ops[0]?
          let srcs := if ops.size > 1 then ops.extract 1 ops.size else #[]
          insts := insts.push {
            opcode := op, dst := dst, srcs := srcs, pred := pred?,
            isLabel := false, label := "", raw := stmt,
            sourceFile := curFile?, sourceLine := curLine?, scopeId := curScope
          }
    if popAfter && scopeStack.size > 1 then
      scopeStack := scopeStack.pop

  -- Include module-scope static `.shared` declarations referenced by this kernel
  for (gnm, gd) in globalSmem.toList do
    if !gd.isExtern && gd.totalBytes > 0 then
      let referenced := insts.any (fun ins =>
        !ins.isLabel && (ins.srcs.any (fun s => hasSub s gnm) || hasSub ins.raw gnm))
      if referenced then
        localStaticSmem := localStaticSmem + gd.totalBytes
        if gd.totalBytes ≥ 128 then
          minLargeAlign := some (match minLargeAlign with | some m => min m gd.alignBytes | none => gd.alignBytes)

  return {
    name := name, rawLines := rawLines, insts := insts, labels := labels,
    scopedLabels := scopedLabels,
    smemDecls := smemDecls, staticSmem := localStaticSmem, minLargeAlign := minLargeAlign
  }

/-- Fast single-pass scan extracting raw `(kernelName, bodyLines)` spans plus module-level
    `.shared` and DWARF `.file` tables without parsing kernel bodies (enabling pre-parse
    `--first-party-only` filtering and load-balanced parallel kernel parsing). -/
private def scanPtxRawEntries (ptx : String) :
    Array (String × Array String) × Std.HashMap String PtxSmemDecl × Std.HashMap Nat String := Id.run do
  let clean := stripPtxComments ptx
  let lines := fastSplitLines clean
  let mut globalSmem : Std.HashMap String PtxSmemDecl := {}
  let mut fileTable : Std.HashMap Nat String := {}
  let mut out : Array (String × Array String) := #[]
  let mut i := 0
  while i < lines.size do
    let rawLn := lines[i]!
    if firstNonWsByte rawLn != 46 then
      i := i + 1
      continue
    let ln := trimS rawLn
    if ln.startsWith ".file" then
      if let some (fid, fpath) := parsePtxFileDirective? ln then
        fileTable := fileTable.insert fid fpath
      i := i + 1
      continue
    if isSmemDeclLine ln then
      if let some d := parseSmemDecl? ln then
        globalSmem := globalSmem.insert d.name d
      i := i + 1
      continue
    match parseEntryName? ln with
    | none => i := i + 1
    | some kname =>
        let mut hdrIdx := i
        while hdrIdx < lines.size && !(fastHasSub lines[hdrIdx]! "{") && !(fastHasSub lines[hdrIdx]! ";") do
          hdrIdx := hdrIdx + 1
        if hdrIdx ≥ lines.size then break
        let hLine := lines[hdrIdx]!
        if fastHasSub hLine ";" && !(fastHasSub hLine "{") then
          i := hdrIdx + 1
          continue
        let mut body : Array String := #[]
        let mut depth : Int := Int.ofNat (fastCountByte hLine 123) - Int.ofNat (fastCountByte hLine 125)
        match hLine.splitOn "{" with
        | _ :: restParts =>
            let after := String.intercalate "{" restParts
            if depth > 0 then
              if !(trimS after).isEmpty then body := body.push after
            else
              -- Single-line `.entry k() { ... }` body: extract up to matching `}`
              let trimmed :=
                let partsR := after.splitOn "}"
                if partsR.length > 1 then
                  String.intercalate "}" (partsR.take (partsR.length - 1))
                else after
              if !(trimS trimmed).isEmpty then body := body.push trimmed
        | _ => pure ()
        let mut j := hdrIdx + 1
        while j < lines.size && depth > 0 do
          let cur := lines[j]!
          depth := depth + Int.ofNat (fastCountByte cur 123) - Int.ofNat (fastCountByte cur 125)
          if depth > 0 then body := body.push cur
          j := j + 1
        out := out.push (kname, body)
        i := j
  return (out, globalSmem, fileTable)

/-- Split a PTX module into parsed `.entry` kernels. -/
def parsePtxModuleEntries (ptx : String) : Array ParsedPtxKernel :=
  let (rawEntries, globalSmem, fileTable) := scanPtxRawEntries ptx
  rawEntries.map fun (kname, body) => parsePtxKernelBody kname body globalSmem fileTable

/-! ### 4. CFG Construction, Affine Loop-IV Detection & Symbolic Address Slicer -/

structure PtxBasicBlock where
  id      : Nat
  startPc : Nat
  endPc   : Nat
  succs   : Array Nat := #[]
  preds   : Array Nat := #[]
  deriving Repr, Inhabited

structure PtxCfg where
  blocks      : Array PtxBasicBlock
  pcToBb      : Array Nat
  loopHeaders : Std.HashMap Nat (Array Nat)
  loopPcs     : Array Bool
  bbLoopDepth : Array Nat := #[]
  bbIdom      : Array Int := #[]
  loopSpans   : Array (Nat × Nat × Nat × Nat) := #[]  -- sorted by spanLen: (spanLen, hdrStart, maxEnd, hdrBb)

private def buildPtxCfg (k : ParsedPtxKernel) : PtxCfg := Id.run do
  let n := k.insts.size
  if n == 0 then
    return { blocks := #[], pcToBb := #[], loopHeaders := {}, loopPcs := #[], bbLoopDepth := #[] }
  let mut isLeader := Array.replicate n false
  isLeader := isLeader.set! 0 true
  for pc in [0:n] do
    let ins := k.insts[pc]!
    if ins.isLabel then
      isLeader := isLeader.set! pc true
    else if ins.opcode.startsWith "bra" || ins.opcode == "ret" || ins.opcode == "exit" then
      if pc + 1 < n then isLeader := isLeader.set! (pc + 1) true
      if ins.opcode.startsWith "bra" && ins.srcs.size > 0 then
        if let some tpc := resolvePtxLabel? k pc (trimS ins.srcs[0]!) then
          if tpc < n then isLeader := isLeader.set! tpc true
  let mut leaders : Array Nat := #[]
  for pc in [0:n] do
    if isLeader[pc]! then leaders := leaders.push pc

  let mut blocks : Array PtxBasicBlock := #[]
  let mut pcToBb := Array.replicate n 0
  for idx in [0:leaders.size] do
    let st := leaders[idx]!
    let en := if idx + 1 < leaders.size then leaders[idx + 1]! else n
    blocks := blocks.push { id := idx, startPc := st, endPc := en }
    for pc in [st:en] do
      pcToBb := pcToBb.set! pc idx

  let mut loopHdrs : Std.HashMap Nat (Array Nat) := {}
  let mut loopPcs := Array.replicate n false
  for idx in [0:blocks.size] do
    let bb := blocks[idx]!
    if bb.startPc < bb.endPc then
      let lastPc := bb.endPc - 1
      let last := k.insts[lastPc]!
      let mut succs : Array Nat := #[]
      if last.opcode == "ret" || last.opcode == "exit" then
        pure ()
      else if last.opcode.startsWith "bra" then
        if last.srcs.size > 0 then
          if let some tpc := resolvePtxLabel? k lastPc (trimS last.srcs[0]!) then
            if tpc < n then
              let tbb := pcToBb[tpc]!
              succs := succs.push tbb
              if tbb ≤ idx then
                let cur := loopHdrs.getD tbb #[]
                loopHdrs := loopHdrs.insert tbb (cur.push idx)
              if tpc ≤ lastPc then
                for p in [tpc : lastPc + 1] do
                  loopPcs := loopPcs.set! p true
        if last.pred.isSome && idx + 1 < blocks.size then
          if !succs.contains (idx + 1) then succs := succs.push (idx + 1)
      else if idx + 1 < blocks.size then
        succs := succs.push (idx + 1)
      blocks := blocks.set! idx { bb with succs := succs }

  -- Populate preds
  for idx in [0:blocks.size] do
    for s in blocks[idx]!.succs do
      if s < blocks.size then
        let sb := blocks[s]!
        if !sb.preds.contains idx then
          blocks := blocks.set! s { sb with preds := sb.preds.push idx }

  -- Compute per-basic-block natural loop nesting depth (0 = straight-line, 1 = single loop, 2+ = nested)
  let mut bbLoopDepth := Array.replicate blocks.size 0
  for (hdrBb, backBbs) in loopHdrs.toList do
    let mut inLoop : Std.HashSet Nat := ({} : Std.HashSet Nat).insert hdrBb
    let mut bodyBbs : Array Nat := #[hdrBb]
    let mut work : Array Nat := #[]
    for b in backBbs do
      if !inLoop.contains b then
        inLoop := inLoop.insert b
        bodyBbs := bodyBbs.push b
        work := work.push b
    while !work.isEmpty do
      let cur := work[work.size - 1]!
      work := work.pop
      if cur < blocks.size then
        for p in blocks[cur]!.preds do
          if !inLoop.contains p && p ≥ hdrBb then
            inLoop := inLoop.insert p
            bodyBbs := bodyBbs.push p
            work := work.push p
    for b in bodyBbs do
      if b < bbLoopDepth.size then
        bbLoopDepth := bbLoopDepth.set! b (bbLoopDepth[b]! + 1)

  for pc in [0:n] do
    let bb := pcToBb[pc]!
    if bb < bbLoopDepth.size && bbLoopDepth[bb]! > 0 then
      loopPcs := loopPcs.set! pc true

  -- Compute immediate dominators (`bbIdom : Array Int`, `-1` unreachable, `0` entry)
  -- via Cooper-Harvey-Kennedy over reverse-postorder from entry block 0.
  let numBbs := blocks.size
  let mut bbIdom : Array Int := Array.replicate numBbs (-1)
  if numBbs > 0 then
    let mut visitedRpo := Array.replicate numBbs false
    let mut postorder : Array Nat := #[]
    let mut dfsStack : Array (Nat × Nat) := #[(0, 0)]
    visitedRpo := visitedRpo.set! 0 true
    while !dfsStack.isEmpty do
      let (u, sIdx) := dfsStack[dfsStack.size - 1]!
      let uSuccs := blocks[u]!.succs
      if sIdx < uSuccs.size then
        dfsStack := dfsStack.set! (dfsStack.size - 1) (u, sIdx + 1)
        let v := uSuccs[sIdx]!
        if v < numBbs && !visitedRpo[v]! then
          visitedRpo := visitedRpo.set! v true
          dfsStack := dfsStack.push (v, 0)
      else
        dfsStack := dfsStack.pop
        postorder := postorder.push u
    let rpo := postorder.reverse
    let mut rpoRank := Array.replicate numBbs numBbs
    for idx in [0:rpo.size] do
      rpoRank := rpoRank.set! rpo[idx]! idx
    bbIdom := bbIdom.set! 0 0
    let intersect (idom : Array Int) (b1 b2 : Nat) : Nat := Id.run do
      let mut f1 := b1
      let mut f2 := b2
      let mut guard := 0
      while f1 != f2 && guard < numBbs + 2 do
        guard := guard + 1
        while rpoRank[f1]! > rpoRank[f2]! && guard < numBbs + 2 do
          guard := guard + 1
          let d1 := idom[f1]!
          if d1 < 0 then break
          f1 := d1.toNat
        while rpoRank[f2]! > rpoRank[f1]! && guard < numBbs + 2 do
          guard := guard + 1
          let d2 := idom[f2]!
          if d2 < 0 then break
          f2 := d2.toNat
      return f1
    let mut changed := true
    let mut domIter := 0
    while changed && domIter < 64 do
      changed := false
      domIter := domIter + 1
      for idx in [1:rpo.size] do
        let b := rpo[idx]!
        let mut newIdom : Int := -1
        for p in blocks[b]!.preds do
          if p < numBbs && bbIdom[p]! ≥ 0 then
            if newIdom < 0 then
              newIdom := Int.ofNat p
            else
              newIdom := Int.ofNat (intersect bbIdom p newIdom.toNat)
        if newIdom ≥ 0 && bbIdom[b]! != newIdom then
          bbIdom := bbIdom.set! b newIdom
          changed := true

  let mut loopSpans : Array (Nat × Nat × Nat × Nat) := #[]
  for (hdrBb, backBbs) in loopHdrs.toList do
    if hdrBb < blocks.size then
      let hdrStart := blocks[hdrBb]!.startPc
      let mut maxEnd := hdrStart
      for bb in backBbs do
        if bb < blocks.size then maxEnd := max maxEnd blocks[bb]!.endPc
      loopSpans := loopSpans.push (maxEnd - hdrStart, hdrStart, maxEnd, hdrBb)
  let loopSpansSorted := loopSpans.qsort (fun a b => a.1 < b.1)

  return {
    blocks := blocks, pcToBb := pcToBb, loopHeaders := loopHdrs,
    loopPcs := loopPcs, bbLoopDepth := bbLoopDepth, bbIdom := bbIdom,
    loopSpans := loopSpansSorted
  }

private structure PtxLoopIvInfo where
  initPc    : Nat
  stride    : Int
  hdrBb     : Nat
  hdrStart  : Nat
  maxEnd    : Nat
  tripBound : Option Nat := none
  deriving Repr

private def detectLoopIvs (k : ParsedPtxKernel) (cfg : PtxCfg) :
    Std.HashMap String PtxLoopIvInfo := Id.run do
  let mut ivs : Std.HashMap String PtxLoopIvInfo := {}
  for (hdrBb, backBbs) in cfg.loopHeaders.toList do
    if hdrBb ≥ cfg.blocks.size then continue
    let hdrStart := cfg.blocks[hdrBb]!.startPc
    let mut maxEnd := hdrStart
    for bb in backBbs do
      if bb < cfg.blocks.size then maxEnd := max maxEnd cfg.blocks[bb]!.endPc
    let mut updates : Std.HashMap String Int := {}
    let mut nonAffine : Std.HashSet String := {}
    let endPcClamped := min maxEnd k.insts.size
    for pc in [hdrStart : endPcClamped] do
      let ins := k.insts[pc]!
      if ins.isLabel then continue
      if let some dst := ins.dst then
        let bop := fastBeforeDot ins.opcode
        if (bop == "add" || bop == "sub") && ins.srcs.size ≥ 2 then
          let s0 := trimS ins.srcs[0]!
          let s1 := trimS ins.srcs[1]!
          if s0 == dst then
            if let some c := parseIntConst? s1 then
              let delta := if bop == "add" then c else -c
              updates := updates.insert dst (updates.getD dst 0 + delta)
              continue
          else if bop == "add" && s1 == dst then
            if let some c := parseIntConst? s0 then
              updates := updates.insert dst (updates.getD dst 0 + c)
              continue
        if dst.contains '|' then
          for part in dst.splitOn "|" do
            let p := trimS part
            if !p.isEmpty then nonAffine := nonAffine.insert p
        else
          nonAffine := nonAffine.insert dst
    for (reg, stride) in updates.toList do
      if nonAffine.contains reg || stride == 0 then continue
      let mut initPc? : Option Nat := none
      let mut p := hdrStart
      while p > 0 do
        p := p - 1
        let ins := k.insts[p]!
        if !ins.isLabel && ins.dst == some reg then
          initPc? := some p
          break
      if let some ipc := initPc? then
        -- Detect optional constant trip bound for positive affine IVs initialized to 0
        let mut tripB? : Option Nat := none
        if stride > 0 then
          let initIns := k.insts[ipc]!
          let initIsZero :=
            initIns.opcode.startsWith "mov" && initIns.srcs.size > 0 &&
            (parseIntConst? initIns.srcs[0]! == some 0)
          if initIsZero then
            for pc in [hdrStart : endPcClamped] do
              let ci := k.insts[pc]!
              if (ci.opcode.startsWith "setp.lt." || ci.opcode.startsWith "setp.lo." ||
                  ci.opcode.startsWith "setp.ne.") && ci.srcs.size ≥ 2 then
                if trimS ci.srcs[0]! == reg then
                  if let some lim := parseNatHexDec? ci.srcs[1]! then
                    if lim > 0 then
                      let stN := stride.natAbs
                      tripB? := some ((lim + stN - 1) / stN)
                      break
        let info : PtxLoopIvInfo := {
          initPc := ipc, stride := stride, hdrBb := hdrBb,
          hdrStart := hdrStart, maxEnd := maxEnd, tripBound := tripB?
        }
        match ivs[reg]? with
        | some prev =>
            if maxEnd - hdrStart < prev.maxEnd - prev.hdrStart then
              ivs := ivs.insert reg info
        | none =>
            ivs := ivs.insert reg info
  return ivs

private def enclosingLoopHeaders (cfg : PtxCfg) (atPc : Nat) : Array Nat := Id.run do
  let mut out : Array Nat := #[]
  for (_, hdrStart, maxEnd, hdrBb) in cfg.loopSpans do
    if hdrStart ≤ atPc && atPc < maxEnd then
      out := out.push hdrBb
  return out

private def findArrayIdx (xs : Array Nat) (x : Nat) : Option Nat := Id.run do
  for i in [0:xs.size] do
    if xs[i]! == x then return some i
  return none

/-- Symbolic expression AST matching `TileCert/Hardware/ConsistencyModel.lean:PtxExpr` plus
    `bfe`/`bfi`, arbitrary-depth nested loop IVs (`k`, `k2`, `iv slot`), ring-buffer `stage`,
    and aligned kernel args. -/
inductive SymPtxExpr where
  | const (v : Nat)
  | var (name : String)
  | k2
  | iv (slot : Nat)
  | stage (modulus : Nat)
  | argAligned (name : String) (alignBytes : Nat)
  | bin (op : PtxBinOp) (a b : SymPtxExpr)
  | lop3 (a b c : SymPtxExpr) (imm : Nat)
  | bfe (a pos len : SymPtxExpr)
  | bfi (f a pos len : SymPtxExpr)
  | unOp (op : PtxUnOp) (a : SymPtxExpr)
  | prmt (a b sel : SymPtxExpr)
  | shfl (mode : PtxShflMode) (src : SymPtxExpr) (off clamp : Nat)
  deriving Repr, BEq, Inhabited

def SymPtxExpr.eval (e : SymPtxExpr) (lane kVal : Nat) (k2Val : Nat := 0) (stageVal : Nat := 0) : Nat :=
  let m32 := 0x100000000
  match e with
  | .const v => v % m32
  | .var nm =>
      if nm == "l" then lane % m32
      else if nm == "k" then kVal % m32
      else 0
  | .k2 => k2Val % m32
  | .iv _ => 0
  | .stage m => (if m == 0 then 0 else stageVal % m) % m32
  | .argAligned _ _ => 0
  | .bin op a b =>
      let av := UInt32.ofNat (a.eval lane kVal k2Val stageVal)
      let bv := UInt32.ofNat (b.eval lane kVal k2Val stageVal)
      (evalPtxBinOp op av bv).toNat
  | .lop3 a b c imm =>
      (evalPtxLop3U32 (UInt32.ofNat (a.eval lane kVal k2Val stageVal))
        (UInt32.ofNat (b.eval lane kVal k2Val stageVal))
        (UInt32.ofNat (c.eval lane kVal k2Val stageVal)) imm).toNat
  | .bfe a pos len =>
      let av := a.eval lane kVal k2Val stageVal
      let p := pos.eval lane kVal k2Val stageVal &&& 31
      let l := len.eval lane kVal k2Val stageVal &&& 31
      let mask := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      ((av >>> p) &&& mask) % m32
  | .bfi f a pos len =>
      let fv := f.eval lane kVal k2Val stageVal
      let av := a.eval lane kVal k2Val stageVal
      let p := pos.eval lane kVal k2Val stageVal &&& 31
      let l := len.eval lane kVal k2Val stageVal &&& 31
      let m := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      let insMask := (m <<< p) &&& 0xFFFFFFFF
      (((av &&& (0xFFFFFFFF ^^^ insMask)) ||| (((fv &&& m) <<< p) &&& insMask)) &&& 0xFFFFFFFF) % m32
  | .unOp op a =>
      (evalPtxUnOp op (UInt32.ofNat (a.eval lane kVal k2Val stageVal))).toNat
  | .prmt a b sel =>
      (evalPtxPrmt (UInt32.ofNat (a.eval lane kVal k2Val stageVal))
        (UInt32.ofNat (b.eval lane kVal k2Val stageVal))
        (UInt32.ofNat (sel.eval lane kVal k2Val stageVal))).toNat
  | .shfl mode src off clamp =>
      src.eval (evalPtxShflLane mode (lane % 32) off clamp) kVal k2Val stageVal

theorem SymPtxExpr.eval_lt (e : SymPtxExpr) (lane kVal : Nat) (k2Val : Nat := 0) (stageVal : Nat := 0) :
    e.eval lane kVal k2Val stageVal < 2 ^ 32 := by
  induction e generalizing lane with
  | const _ => exact Nat.mod_lt _ (by decide)
  | var nm =>
      unfold SymPtxExpr.eval
      by_cases h1 : nm == "l"
      · simp only [h1, ite_true]; exact Nat.mod_lt _ (by decide)
      · simp only [h1, Bool.false_eq_true, ite_false]
        by_cases h2 : nm == "k"
        · simp only [h2, ite_true]; exact Nat.mod_lt _ (by decide)
        · simp only [h2, Bool.false_eq_true, ite_false]; decide
  | k2 => exact Nat.mod_lt _ (by decide)
  | iv _ => simp [SymPtxExpr.eval]
  | stage _ => exact Nat.mod_lt _ (by decide)
  | argAligned _ _ => simp [SymPtxExpr.eval]
  | bin _ _ _ _ _ => exact UInt32.toNat_lt _
  | lop3 _ _ _ _ _ _ _ => exact UInt32.toNat_lt _
  | bfe _ _ _ _ _ _ => exact Nat.mod_lt _ (by decide)
  | bfi _ _ _ _ _ _ _ _ => exact Nat.mod_lt _ (by decide)
  | unOp _ _ _ => exact UInt32.toNat_lt _
  | prmt _ _ _ _ _ _ => exact UInt32.toNat_lt _
  | shfl mode _ off clamp ih => exact ih (evalPtxShflLane mode (lane % 32) off clamp)

def SymPtxExpr.onlyLK : SymPtxExpr → Bool
  | .const _ => true
  | .var nm => nm == "l" || nm == "k"
  | .k2 => true
  | .iv _ => true
  | .stage m => m > 0
  | .argAligned _ _ => false
  | .bin _ a b => a.onlyLK && b.onlyLK
  | .lop3 a b c _ => a.onlyLK && b.onlyLK && c.onlyLK
  | .bfe a p l => a.onlyLK && p.onlyLK && l.onlyLK
  | .bfi f a p l => f.onlyLK && a.onlyLK && p.onlyLK && l.onlyLK
  | .unOp _ a => a.onlyLK
  | .prmt a b sel => a.onlyLK && b.onlyLK && sel.onlyLK
  | .shfl _ src _ _ => src.onlyLK

/-- True iff `e` references any unconstrained runtime `ld.param` variable (`param_*`). -/
def SymPtxExpr.usesParam : SymPtxExpr → Bool
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => false
  | .var nm => nm.startsWith "param_"
  | .bin _ a b => a.usesParam || b.usesParam
  | .lop3 a b c _ => a.usesParam || b.usesParam || c.usesParam
  | .bfe a pos len => a.usesParam || pos.usesParam || len.usesParam
  | .bfi f a pos len => f.usesParam || a.usesParam || pos.usesParam || len.usesParam
  | .unOp _ a => a.usesParam
  | .prmt a b sel => a.usesParam || b.usesParam || sel.usesParam
  | .shfl _ src _ _ => src.usesParam

/-- Single-pass bottom-up periodicity check returning `(usesParam, isPeriodicMod256)` in O(AST size).
    Avoids exponential re-traversal of shared DAG subtrees. -/
private def SymPtxExpr.paramPeriodicity : SymPtxExpr → Bool × Bool
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => (false, true)
  | .var nm => (nm.startsWith "param_", true)
  | .bin op a b =>
      let (ua, pa) := a.paramPeriodicity
      let (ub, pb) := b.paramPeriodicity
      let u := ua || ub
      if !u then (false, true)
      else
        let p := match op with
          | .add | .sub | .mul | .band | .bor | .bxor | .mulWideS16 | .mulWideU16 => pa && pb
          | .shl | .shl16 => pa && !ub
          | .div | .rem | .shr | .ashr | .shr16 | .ashr16 | .minU | .minS | .maxU | .maxS
          | .mulHiU | .mulHiS => false
        (true, p)
  | .lop3 a b c _ =>
      let (ua, pa) := a.paramPeriodicity
      let (ub, pb) := b.paramPeriodicity
      let (uc, pc) := c.paramPeriodicity
      let u := ua || ub || uc
      (u, !u || (pa && pb && pc))
  | .unOp op a =>
      let (ua, pa) := a.paramPeriodicity
      if !ua then (false, true)
      else
        let p := match op with
          | .bnot | .neg | .sext8 | .sext16 | .zext8 | .zext16 => pa
          | .brev | .clz | .popc | .absS => false
        (true, p)
  | .shfl _ src _ _ => src.paramPeriodicity
  | .bfe a pos len =>
      let u := a.usesParam || pos.usesParam || len.usesParam
      (u, !u)
  | .bfi f a pos len =>
      let u := f.usesParam || a.usesParam || pos.usesParam || len.usesParam
      (u, !u)
  | .prmt a b sel =>
      let u := a.usesParam || b.usesParam || sel.usesParam
      (u, !u)

/-- Sound syntactic check that `e` is congruent modulo `256` (and hence modulo `128`) in all
    runtime `param_*` variables: allows ring/low-bit ops (`add`, `sub`, `mul`, `band`, `bor`,
    `bxor`, `lop3`, `shl` by non-param, `bnot`/`neg`/`sext`/`zext`), and rejects non-periodic
    ops (`div`, `rem`, `shr`, `ashr`, `min`, `max`, `mulHi`, `bfe`, `bfi`, `prmt`, `clz`,
    `popc`, `brev`, `absS`) when applied to param-dependent subexpressions. -/
def SymPtxExpr.isPeriodicMod256 (e : SymPtxExpr) : Bool :=
  e.paramPeriodicity.2

private def natPow2Factor256 (c : Nat) : Nat :=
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

/-- Syntactically compute a guaranteed power-of-2 multiplier `g ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256}`
    such that shifting `pv` by `256 / g` leaves `e` invariant modulo `256` (when `isPeriodicMod256`).
    Returns `256` when `pv` does not appear in `e`. -/
private def SymPtxExpr.paramMulPow2 (pv : String) : SymPtxExpr → Nat
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => 256
  | .var nm => if nm == pv then 1 else 256
  | .bin op a b =>
      match op with
      | .add | .sub | .band | .bor | .bxor => min (a.paramMulPow2 pv) (b.paramMulPow2 pv)
      | .mul | .mulWideS16 | .mulWideU16 =>
          match a, b with
          | _, .const c => min 256 (a.paramMulPow2 pv * natPow2Factor256 c)
          | .const c, _ => min 256 (b.paramMulPow2 pv * natPow2Factor256 c)
          | _, _ => min (a.paramMulPow2 pv) (b.paramMulPow2 pv)
      | .shl | .shl16 =>
          match b with
          | .const s => min 256 (a.paramMulPow2 pv * (1 <<< min 8 (s &&& 31)))
          | _ => 1
      | _ => 1
  | .lop3 a b c _ => min (a.paramMulPow2 pv) (min (b.paramMulPow2 pv) (c.paramMulPow2 pv))
  | .unOp op a =>
      match op with
      | .bnot | .neg | .sext8 | .sext16 | .zext8 | .zext16 => a.paramMulPow2 pv
      | _ => 1
  | .shfl _ src _ _ => src.paramMulPow2 pv
  | .bfe _ _ _ | .bfi _ _ _ _ | .prmt _ _ _ => 1

/-- Single-pass check returning `(usesPv, hasLane, additiveUniformInPv)`:
    `additiveUniformInPv = true` means every occurrence of `pv` enters only as a lane-uniform
    additive/subtractive offset (e.g. `base(l, k) + uniform(pv)`), so any 4B-aligned change in
    `pv` shifts all 32 lanes' banks cyclically by the same constant and preserves bank conflicts! -/
private def SymPtxExpr.additiveUniformInfo (pv : String) : SymPtxExpr → Bool × Bool × Bool
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => (false, false, true)
  | .var nm =>
      if nm == pv then (true, false, true)
      else if nm == "l" then (false, true, true)
      else (false, false, true)
  | .bin op a b =>
      let (ua, la, okA) := a.additiveUniformInfo pv
      let (ub, lb, okB) := b.additiveUniformInfo pv
      let u := ua || ub
      let l := la || lb
      let ok :=
        if !u then true
        else if !l then true
        else match op with
          | .add | .sub => okA && okB
          | _ => false
      (u, l, ok)
  | .lop3 a b c _ =>
      let (ua, la, _) := a.additiveUniformInfo pv
      let (ub, lb, _) := b.additiveUniformInfo pv
      let (uc, lc, _) := c.additiveUniformInfo pv
      let u := ua || ub || uc
      let l := la || lb || lc
      (u, l, !u || !l)
  | .unOp op a =>
      let (ua, la, okA) := a.additiveUniformInfo pv
      let ok := if !ua || !la then true else (op == .neg && okA)
      (ua, la, ok)
  | .shfl _ src _ _ =>
      let (us, ls, _) := src.additiveUniformInfo pv
      (us, ls, !us || !ls)
  | .bfe a p l =>
      let (ua, la, _) := a.additiveUniformInfo pv
      let (up, lp, _) := p.additiveUniformInfo pv
      let (ul, ll, _) := l.additiveUniformInfo pv
      let u := ua || up || ul
      let ln := la || lp || ll
      (u, ln, !u || !ln)
  | .bfi f a p l =>
      let (uf, lf, _) := f.additiveUniformInfo pv
      let (ua, la, _) := a.additiveUniformInfo pv
      let (up, lp, _) := p.additiveUniformInfo pv
      let (ul, ll, _) := l.additiveUniformInfo pv
      let u := uf || ua || up || ul
      let ln := lf || la || lp || ll
      (u, ln, !u || !ln)
  | .prmt a b sel =>
      let (ua, la, _) := a.additiveUniformInfo pv
      let (ub, lb, _) := b.additiveUniformInfo pv
      let (us, ls, _) := sel.additiveUniformInfo pv
      let u := ua || ub || us
      let ln := la || lb || ls
      (u, ln, !u || !ln)

private def SymPtxExpr.isAdditiveUniformInParam (pv : String) (e : SymPtxExpr) : Bool :=
  (e.additiveUniformInfo pv).2.2

/-- Collect up to 2 distinct unconstrained runtime `ld.param` variables (`param_*`) when `e`
    contains no other unresolved symbols. Returns `none` if 0 params, > 2 params, or any
    non-`l`/`k`/`param_*` opaque symbol appears. -/
def SymPtxExpr.paramVars? (e : SymPtxExpr) : Option (List String) :=
  let rec go (x : SymPtxExpr) (acc : List String) : Option (List String) :=
    match x with
    | .const _ | .k2 | .iv _ | .stage _ => some acc
    | .argAligned _ _ => none
    | .var nm =>
        if nm == "l" || nm == "k" then some acc
        else if nm.startsWith "param_" then
          if acc.contains nm then some acc
          else if acc.length < 2 then some (acc ++ [nm])
          else none
        else none
    | .bin _ a b => (go a acc).bind (go b)
    | .lop3 a b c _ => ((go a acc).bind (go b)).bind (go c)
    | .bfe a pos len => ((go a acc).bind (go pos)).bind (go len)
    | .bfi f a pos len => (((go f acc).bind (go a)).bind (go pos)).bind (go len)
    | .unOp _ a => go a acc
    | .prmt a b sel => ((go a acc).bind (go b)).bind (go sel)
    | .shfl _ src _ _ => go src acc
  match go e [] with
  | some vs => if vs.isEmpty then none else some vs
  | none => none

/-- If `e` depends on a single unconstrained runtime `ld.param` variable (`param_*`) plus
    `l`/`k`/loop IVs (and no other unresolved symbols), return `some paramVar`. -/
def SymPtxExpr.singleParamVar? (e : SymPtxExpr) : Option String :=
  match e.paramVars? with
  | some [pv] => some pv
  | _ => none

/-- Evaluate a `SymPtxExpr` substituting concrete values for up to 2 runtime parameters. -/
def SymPtxExpr.evalWithParam2 (e : SymPtxExpr) (pv1 pv2 : String) (p1Val p2Val lane kVal : Nat)
    (k2Val : Nat := 0) (stageVal : Nat := 0) : Nat :=
  let m32 := 0x100000000
  match e with
  | .const v => v % m32
  | .var nm =>
      if nm == "l" then lane % m32
      else if nm == "k" then kVal % m32
      else if nm == pv1 then p1Val % m32
      else if nm == pv2 then p2Val % m32
      else 0
  | .k2 => k2Val % m32
  | .iv _ => 0
  | .stage m => (if m == 0 then 0 else stageVal % m) % m32
  | .argAligned _ _ => 0
  | .bin op a b =>
      let av := UInt32.ofNat (a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal)
      let bv := UInt32.ofNat (b.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal)
      (evalPtxBinOp op av bv).toNat
  | .lop3 a b c imm =>
      (evalPtxLop3U32
        (UInt32.ofNat (a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))
        (UInt32.ofNat (b.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))
        (UInt32.ofNat (c.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal)) imm).toNat
  | .bfe a pos len =>
      let av := a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal
      let p := pos.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal &&& 31
      let l := len.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal &&& 31
      let mask := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      ((av >>> p) &&& mask) % m32
  | .bfi f a pos len =>
      let fv := f.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal
      let av := a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal
      let p := pos.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal &&& 31
      let l := len.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal &&& 31
      let m := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      let insMask := (m <<< p) &&& 0xFFFFFFFF
      (((av &&& (0xFFFFFFFF ^^^ insMask)) ||| (((fv &&& m) <<< p) &&& insMask)) &&& 0xFFFFFFFF) % m32
  | .unOp op a =>
      (evalPtxUnOp op (UInt32.ofNat (a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))).toNat
  | .prmt a b sel =>
      (evalPtxPrmt
        (UInt32.ofNat (a.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))
        (UInt32.ofNat (b.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))
        (UInt32.ofNat (sel.evalWithParam2 pv1 pv2 p1Val p2Val lane kVal k2Val stageVal))).toNat
  | .shfl mode src off clamp =>
      src.evalWithParam2 pv1 pv2 p1Val p2Val (evalPtxShflLane mode (lane % 32) off clamp) kVal k2Val stageVal

/-- Evaluate a `SymPtxExpr` substituting a concrete value `pVal` for runtime parameter `paramVar`. -/
def SymPtxExpr.evalWithParam (e : SymPtxExpr) (paramVar : String) (pVal lane kVal : Nat)
    (k2Val : Nat := 0) (stageVal : Nat := 0) : Nat :=
  e.evalWithParam2 paramVar paramVar pVal pVal lane kVal k2Val stageVal

def SymPtxExpr.hasK : SymPtxExpr → Bool
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => false
  | .var nm => nm == "k"
  | .bin _ a b => a.hasK || b.hasK
  | .lop3 a b c _ => a.hasK || b.hasK || c.hasK
  | .bfe a p l => a.hasK || p.hasK || l.hasK
  | .bfi f a p l => f.hasK || a.hasK || p.hasK || l.hasK
  | .unOp _ a => a.hasK
  | .prmt a b sel => a.hasK || b.hasK || sel.hasK
  | .shfl _ src _ _ => src.hasK

def SymPtxExpr.hasK2 : SymPtxExpr → Bool
  | .k2 => true
  | .const _ | .var _ | .iv _ | .stage _ | .argAligned _ _ => false
  | .bin _ a b => a.hasK2 || b.hasK2
  | .lop3 a b c _ => a.hasK2 || b.hasK2 || c.hasK2
  | .bfe a p l => a.hasK2 || p.hasK2 || l.hasK2
  | .bfi f a p l => f.hasK2 || a.hasK2 || p.hasK2 || l.hasK2
  | .unOp _ a => a.hasK2
  | .prmt a b sel => a.hasK2 || b.hasK2 || sel.hasK2
  | .shfl _ src _ _ => src.hasK2

def SymPtxExpr.hasExtraIv : SymPtxExpr → Bool
  | .iv _ => true
  | .const _ | .var _ | .k2 | .stage _ | .argAligned _ _ => false
  | .bin _ a b => a.hasExtraIv || b.hasExtraIv
  | .lop3 a b c _ => a.hasExtraIv || b.hasExtraIv || c.hasExtraIv
  | .bfe a p l => a.hasExtraIv || p.hasExtraIv || l.hasExtraIv
  | .bfi f a p l => f.hasExtraIv || a.hasExtraIv || p.hasExtraIv || l.hasExtraIv
  | .unOp _ a => a.hasExtraIv
  | .prmt a b sel => a.hasExtraIv || b.hasExtraIv || sel.hasExtraIv
  | .shfl _ src _ _ => src.hasExtraIv

def SymPtxExpr.hasIvSlot (slot : Nat) : SymPtxExpr → Bool
  | .var nm => slot == 0 && nm == "k"
  | .k2 => slot == 1
  | .iv s => slot == s
  | .const _ | .stage _ | .argAligned _ _ => false
  | .bin _ a b => a.hasIvSlot slot || b.hasIvSlot slot
  | .lop3 a b c _ => a.hasIvSlot slot || b.hasIvSlot slot || c.hasIvSlot slot
  | .bfe a p l => a.hasIvSlot slot || p.hasIvSlot slot || l.hasIvSlot slot
  | .bfi f a p l => f.hasIvSlot slot || a.hasIvSlot slot || p.hasIvSlot slot || l.hasIvSlot slot
  | .unOp _ a => a.hasIvSlot slot
  | .prmt a b sel => a.hasIvSlot slot || b.hasIvSlot slot || sel.hasIvSlot slot
  | .shfl _ src _ _ => src.hasIvSlot slot

private def insertSortedUniqueNat (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys =>
      if x < y then x :: y :: ys
      else if x == y then y :: ys
      else y :: insertSortedUniqueNat x ys

private def mergeSortedUniqueNat : List Nat → List Nat → List Nat
  | [], ys => ys
  | x :: xs, ys => mergeSortedUniqueNat xs (insertSortedUniqueNat x ys)

def SymPtxExpr.ivSlots : SymPtxExpr → List Nat
  | .var nm => if nm == "k" then [0] else []
  | .k2 => [1]
  | .iv s => [s]
  | .const _ | .stage _ | .argAligned _ _ => []
  | .bin _ a b => mergeSortedUniqueNat a.ivSlots b.ivSlots
  | .lop3 a b c _ => mergeSortedUniqueNat a.ivSlots (mergeSortedUniqueNat b.ivSlots c.ivSlots)
  | .bfe a p l => mergeSortedUniqueNat a.ivSlots (mergeSortedUniqueNat p.ivSlots l.ivSlots)
  | .bfi f a p l => mergeSortedUniqueNat f.ivSlots (mergeSortedUniqueNat a.ivSlots (mergeSortedUniqueNat p.ivSlots l.ivSlots))
  | .unOp _ a => a.ivSlots
  | .prmt a b sel => mergeSortedUniqueNat a.ivSlots (mergeSortedUniqueNat b.ivSlots sel.ivSlots)
  | .shfl _ src _ _ => src.ivSlots

def SymPtxExpr.evalMulti (e : SymPtxExpr) (lane : Nat) (ivVals : Array Nat) (stVal : Nat) : Nat :=
  let m32 := 0x100000000
  match e with
  | .const v => v % m32
  | .var nm =>
      if nm == "l" then lane % 32
      else if nm == "k" then (ivVals.getD 0 0) % m32
      else 0
  | .k2 => (ivVals.getD 1 0) % m32
  | .iv s => (ivVals.getD s 0) % m32
  | .stage m => (if m == 0 then 0 else stVal % m) % m32
  | .argAligned _ _ => 0
  | .bin op a b =>
      let av := UInt32.ofNat (a.evalMulti lane ivVals stVal)
      let bv := UInt32.ofNat (b.evalMulti lane ivVals stVal)
      (evalPtxBinOp op av bv).toNat
  | .lop3 a b c imm =>
      (evalPtxLop3U32 (UInt32.ofNat (a.evalMulti lane ivVals stVal))
        (UInt32.ofNat (b.evalMulti lane ivVals stVal))
        (UInt32.ofNat (c.evalMulti lane ivVals stVal)) imm).toNat
  | .bfe a pos len =>
      let av := a.evalMulti lane ivVals stVal
      let p := pos.evalMulti lane ivVals stVal &&& 31
      let l := len.evalMulti lane ivVals stVal &&& 31
      let mask := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      ((av >>> p) &&& mask) % m32
  | .bfi f a pos len =>
      let fv := f.evalMulti lane ivVals stVal
      let av := a.evalMulti lane ivVals stVal
      let p := pos.evalMulti lane ivVals stVal &&& 31
      let l := len.evalMulti lane ivVals stVal &&& 31
      let m := if l ≥ 32 then 0xFFFFFFFF else (1 <<< l) - 1
      let insMask := (m <<< p) &&& 0xFFFFFFFF
      (((av &&& (0xFFFFFFFF ^^^ insMask)) ||| (((fv &&& m) <<< p) &&& insMask)) &&& 0xFFFFFFFF) % m32
  | .unOp op a =>
      (evalPtxUnOp op (UInt32.ofNat (a.evalMulti lane ivVals stVal))).toNat
  | .prmt a b sel =>
      (evalPtxPrmt (UInt32.ofNat (a.evalMulti lane ivVals stVal))
        (UInt32.ofNat (b.evalMulti lane ivVals stVal))
        (UInt32.ofNat (sel.evalMulti lane ivVals stVal))).toNat
  | .shfl mode src off clamp =>
      src.evalMulti (evalPtxShflLane mode (lane % 32) off clamp) ivVals stVal

def SymPtxExpr.hasStage : SymPtxExpr → Bool
  | .stage _ => true
  | .const _ | .var _ | .k2 | .iv _ | .argAligned _ _ => false
  | .bin _ a b => a.hasStage || b.hasStage
  | .lop3 a b c _ => a.hasStage || b.hasStage || c.hasStage
  | .bfe a p l => a.hasStage || p.hasStage || l.hasStage
  | .bfi f a p l => f.hasStage || a.hasStage || p.hasStage || l.hasStage
  | .unOp _ a => a.hasStage
  | .prmt a b sel => a.hasStage || b.hasStage || sel.hasStage
  | .shfl _ src _ _ => src.hasStage

def SymPtxExpr.hasL : SymPtxExpr → Bool
  | .const _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => false
  | .var nm => nm == "l"
  | .bin _ a b => a.hasL || b.hasL
  | .lop3 a b c _ => a.hasL || b.hasL || c.hasL
  | .bfe a p l => a.hasL || p.hasL || l.hasL
  | .bfi f a p l => f.hasL || a.hasL || p.hasL || l.hasL
  | .unOp _ a => a.hasL
  | .prmt a b sel => a.hasL || b.hasL || sel.hasL
  | .shfl _ src _ _ => src.hasL

def SymPtxExpr.stageMod? : SymPtxExpr → Option Nat
  | .stage m => if m > 0 then some m else none
  | .const _ | .var _ | .k2 | .iv _ | .argAligned _ _ => none
  | .bin _ a b => a.stageMod?.orElse (fun _ => b.stageMod?)
  | .lop3 a b c _ => a.stageMod?.orElse (fun _ => b.stageMod?.orElse (fun _ => c.stageMod?))
  | .bfe a p l => a.stageMod?.orElse (fun _ => p.stageMod?.orElse (fun _ => l.stageMod?))
  | .bfi f a p l => f.stageMod?.orElse (fun _ => a.stageMod?.orElse (fun _ => p.stageMod?.orElse (fun _ => l.stageMod?)))
  | .unOp _ a => a.stageMod?
  | .prmt a b sel => a.stageMod?.orElse (fun _ => b.stageMod?.orElse (fun _ => sel.stageMod?))
  | .shfl _ src _ _ => src.stageMod?

def SymPtxExpr.detectStageMod? : SymPtxExpr → Option Nat
  | .stage m => if m > 0 then some m else none
  | .bin .rem x (.const m) =>
      if !x.hasL && (m == 2 || m == 3 || m == 4 || m == 8) then some m
      else x.detectStageMod?
  | .bin .band x (.const m) =>
      if !x.hasL && (m == 1 || m == 3 || m == 7) then some (m + 1)
      else x.detectStageMod?
  | .bin .band (.const m) x =>
      if !x.hasL && (m == 1 || m == 3 || m == 7) then some (m + 1)
      else x.detectStageMod?
  | .bin _ a b => a.detectStageMod?.orElse (fun _ => b.detectStageMod?)
  | .lop3 a b c _ => a.detectStageMod?.orElse (fun _ => b.detectStageMod?.orElse (fun _ => c.detectStageMod?))
  | .bfe a p l => a.detectStageMod?.orElse (fun _ => p.detectStageMod?.orElse (fun _ => l.detectStageMod?))
  | .bfi f a p l => f.detectStageMod?.orElse (fun _ => a.detectStageMod?.orElse (fun _ => p.detectStageMod?.orElse (fun _ => l.detectStageMod?)))
  | .unOp _ a => a.detectStageMod?
  | .prmt a b sel => a.detectStageMod?.orElse (fun _ => b.detectStageMod?.orElse (fun _ => sel.detectStageMod?))
  | .shfl _ src _ _ => src.detectStageMod?
  | _ => none

/-- Detect a lane-uniform expression whose value is guaranteed to be a multiple of `minAlign`
    (a positive power of 2, e.g. `128` for bank-period stripping or `1024` for `SW128` swizzles). -/
def SymPtxExpr.isUniformAligned (minAlign : Nat) : SymPtxExpr → Bool
  | .const c => minAlign > 0 && c % minAlign == 0
  | .argAligned _ al => minAlign > 0 && al > 0 && al % minAlign == 0
  | .var _ | .k2 | .iv _ | .stage _ => false
  | .bin .shl x (.const s) =>
      let sh := s &&& 31
      minAlign > 0 &&
      (!x.hasL) && (!x.hasK) && (!x.hasK2) && (!x.hasExtraIv) && (!x.hasStage) &&
      ((1 <<< sh) % minAlign == 0 || x.isUniformAligned minAlign ||
        match x with | .argAligned _ al => al > 0 && (al <<< sh) % minAlign == 0 | _ => false)
  | .bin .mul x y =>
      let xUnif := (!x.hasL) && (!x.hasK) && (!x.hasK2) && (!x.hasExtraIv) && (!x.hasStage)
      let yUnif := (!y.hasL) && (!y.hasK) && (!y.hasK2) && (!y.hasExtraIv) && (!y.hasStage)
      minAlign > 0 && (
        (x.isUniformAligned minAlign && yUnif) ||
        (y.isUniformAligned minAlign && xUnif) ||
        match x, y with
        | .argAligned _ al, .const c => al > 0 && (al * c) % minAlign == 0
        | .const c, .argAligned _ al => al > 0 && (c * al) % minAlign == 0
        | _, _ => false)
  | .bin .add x y => x.isUniformAligned minAlign && y.isUniformAligned minAlign
  | .bin .sub x y => x.isUniformAligned minAlign && y.isUniformAligned minAlign
  | .unOp .neg x => x.isUniformAligned minAlign
  | .shfl _ src _ _ => src.isUniformAligned minAlign
  | _ => false

/-- Detect a lane-uniform expression whose value is guaranteed to be a multiple of 128 bytes
    (e.g., `stage_idx << 14`, `tile_id * 1024`, `128`-aligned runtime base pointers / kernel args).
    By `maskedBankConflictFree_add_const_mul_128`, adding such a term never affects bank conflicts. -/
def SymPtxExpr.isUniformAligned128 (e : SymPtxExpr) : Bool :=
  e.isUniformAligned 128

private def nextPow2Gt (n : Nat) : Nat := Id.run do
  let mut p : Nat := 1
  for _ in [0:31] do
    if p > n then return p
    p := p * 2
  return p

private def constMaskBound? : SymPtxExpr → Option Nat
  | .const m => some m
  | .bin .band _ (.const m) => some m
  | .bin .band (.const m) _ => some m
  | _ => none

/-- **Algebraic Soundness Lemma 1 (`u32_add_pow2_shr_and`):**
    If `base` is aligned to `2^k` (`(base &&& ((1 <<< k) - 1)) = 0`) and every bit selected by
    `m` shifted left by `sh` lies strictly below `2^k`, then adding `base` before `(· >>> sh) &&& m`
    has zero effect on the extracted swizzle bits (e.g. `.align 1024` `__dynamic_shmem__0` under
    CuTe `SW128` `(addr >>> 3) & 112`). -/
theorem u32_add_pow2_shr_and (base x : UInt32) (k sh : Nat) (m : UInt32)
    (hk : k < 32) (hsh : sh < 32)
    (hBase : ∀ i : Nat, i < k → base.toBitVec.getLsbD i = false)
    (hMask : ∀ i : Nat, i < 32 → m.toBitVec.getLsbD i = true → sh + i < k) :
    (((base + x) >>> UInt32.ofNat sh) &&& m) = ((x >>> UInt32.ofNat sh) &&& m) := by
  have hMod : (base.toNat + x.toNat) % 2 ^ k = x.toNat % 2 ^ k := by
    have hDiv : 2 ^ k ∣ base.toNat := by
      have hModZ : base.toNat % 2 ^ k = 0 := by
        have hlt : ∀ i, i < k → base.toNat.testBit i = false := by
          intro i hi
          have := hBase i hi
          simpa [UInt32.toBitVec, BitVec.getLsbD] using this
        apply Nat.eq_of_testBit_eq
        intro i
        rw [Nat.testBit_mod_two_pow]
        by_cases hik : i < k
        · simp [hik, hlt i hik]
        · simp [hik]
      exact Nat.dvd_of_mod_eq_zero hModZ
    rcases hDiv with ⟨q, hq⟩
    rw [hq, Nat.mul_add_mod]
  have hAddBits : ∀ j : Nat, j < k → (base + x).toBitVec.getLsbD j = x.toBitVec.getLsbD j := by
    intro j hj
    have hjk : j < 32 := Nat.lt_trans hj hk
    have hToNat : (base + x).toNat % 2 ^ k = x.toNat % 2 ^ k := by
      have h1 : (base + x).toNat = (base.toNat + x.toNat) % 2 ^ 32 := rfl
      rw [h1]
      have hPow : 2 ^ k ∣ 2 ^ 32 := Nat.pow_dvd_pow 2 (Nat.le_of_lt hk)
      rw [Nat.mod_mod_of_dvd _ hPow, hMod]
    have htb : (base + x).toNat.testBit j = x.toNat.testBit j := by
      have hL := congrArg (fun n => n.testBit j) hToNat
      simpa [Nat.testBit_mod_two_pow, hj] using hL
    simpa [UInt32.toBitVec, BitVec.getLsbD, hjk] using htb
  apply UInt32.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [UInt32.toBitVec_and, UInt32.toBitVec_shiftRight, BitVec.getLsbD_and]
  cases hm : m.toBitVec.getLsbD i
  · simp
  · have hsi : sh + i < k := hMask i hi hm
    have hshNat : (UInt32.ofNat sh).toNat = sh := by
      rw [UInt32.toNat_ofNat']
      exact Nat.mod_eq_of_lt (Nat.lt_trans hsh (by decide))
    simpa [hshNat, Nat.mod_eq_of_lt hsh] using hAddBits (sh + i) hsi

/-- **Algebraic Soundness Lemma 2 (`u32_add_pow2_xor`):**
    If `base` is aligned to `2^k` and `m < 2^k` (e.g. `base % 128 = 0` and swizzle mask `m ≤ 112`),
    then XORing `m` commutes with adding `base`: `(base + x) ^^^ m = base + (x ^^^ m)`. -/
theorem u32_add_pow2_xor (base x m : UInt32) (k : Nat) (hk : k < 32)
    (hBase : base.toNat % 2 ^ k = 0) (hM : m.toNat < 2 ^ k) :
    ((base + x) ^^^ m) = base + (x ^^^ m) := by
  have h2kPos : 0 < 2 ^ k := Nat.two_pow_pos k
  have hB : base.toNat = 2 ^ k * (base.toNat / 2 ^ k) := by
    have := Nat.div_add_mod base.toNat (2 ^ k)
    omega
  have hX : x.toNat = 2 ^ k * (x.toNat / 2 ^ k) + x.toNat % 2 ^ k := by
    have := Nat.div_add_mod x.toNat (2 ^ k)
    omega
  have hRlt : x.toNat % 2 ^ k < 2 ^ k := Nat.mod_lt _ h2kPos
  have hDisj : ∀ q r : Nat, r < 2 ^ k → 2 ^ k * q + r = (2 ^ k * q) ||| r := by
    intro q r hr
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_or]
    by_cases hi : i < k
    · have hq0 : (2 ^ k * q).testBit i = false := by
        rw [Nat.testBit_two_pow_mul]; simp [Nat.not_le.mpr hi]
      have hsum : (2 ^ k * q + r).testBit i = r.testBit i := by
        have hm : (2 ^ k * q + r) % 2 ^ k = r := by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
        have htb := congrArg (fun n => n.testBit i) hm
        rw [Nat.testBit_mod_two_pow] at htb
        simpa [hi] using htb
      simp [hq0, hsum]
    · have hr0 : r.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hr (Nat.pow_le_pow_right (by omega) (Nat.le_of_not_lt hi)))
      have hsum : (2 ^ k * q + r).testBit i = (2 ^ k * q).testBit i := by
        rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
        have hki : k ≤ i := Nat.le_of_not_lt hi
        have hd : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by rw [← Nat.pow_add, Nat.add_sub_cancel' hki]
        rw [hd, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul]
        rw [Nat.mul_add_div h2kPos, Nat.div_eq_of_lt hr, Nat.add_zero, Nat.mul_div_right _ h2kPos]
      simp [hr0, hsum]
  have hAddXor : ∀ q r : Nat, r < 2 ^ k → (2 ^ k * q + r) ^^^ m.toNat = 2 ^ k * q + (r ^^^ m.toNat) := by
    intro q r hr
    have hrX : r ^^^ m.toNat < 2 ^ k := Nat.xor_lt_two_pow hr hM
    rw [hDisj q r hr, hDisj q (r ^^^ m.toNat) hrX]
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_xor, Nat.testBit_or]
    by_cases hi : i < k
    · have hq0 : (2 ^ k * q).testBit i = false := by
        rw [Nat.testBit_two_pow_mul]; simp [Nat.not_le.mpr hi]
      simp [hq0]
    · have hm0 : m.toNat.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hM (Nat.pow_le_pow_right (by omega) (Nat.le_of_not_lt hi)))
      simp [hm0]
  apply UInt32.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  change (((base.toNat + x.toNat) % 2 ^ 32) ^^^ m.toNat) = (base.toNat + (x.toNat ^^^ m.toNat)) % 2 ^ 32
  have hModXor : ∀ a : Nat, (a % 2 ^ 32) ^^^ m.toNat = (a ^^^ m.toNat) % 2 ^ 32 := by
    intro a
    have hmlt32 : m.toNat < 2 ^ 32 := Nat.lt_trans hM (Nat.pow_lt_pow_right (by omega) hk)
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_xor, Nat.testBit_mod_two_pow]
    by_cases hi : i < 32
    · simp [hi]
    · have hm0 : m.toNat.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hmlt32 (Nat.pow_le_pow_right (by omega) (Nat.le_of_not_lt hi)))
      simp [hi, hm0]
  rw [hModXor]
  have hLHS : base.toNat + x.toNat = 2 ^ k * (base.toNat / 2 ^ k + x.toNat / 2 ^ k) + x.toNat % 2 ^ k := by
    rw [Nat.mul_add, ← hB, Nat.add_assoc, ← hX]
  rw [hLHS, hAddXor _ _ hRlt]
  have hXxor : x.toNat ^^^ m.toNat = 2 ^ k * (x.toNat / 2 ^ k) + (x.toNat % 2 ^ k ^^^ m.toNat) := by
    conv => lhs; rw [hX]
    exact hAddXor _ _ hRlt
  rw [hXxor, Nat.mul_add, ← hB, Nat.add_assoc]

/-- Strip lane-uniform `minAlign`-aligned additive base terms (sound by
    `maskedBankConflictFree_add_const_mul_128`, `u32_add_pow2_shr_and`, and `u32_add_pow2_xor`). -/
def SymPtxExpr.stripAlignedMod : SymPtxExpr → Nat → SymPtxExpr
  | .argAligned nm al, minAlign =>
      if minAlign > 0 && al > 0 && al % minAlign == 0 then .const 0 else .argAligned nm al
  | .bin .add a b, minAlign =>
      let a' := a.stripAlignedMod minAlign
      let b' := b.stripAlignedMod minAlign
      if a'.isUniformAligned minAlign && !a'.onlyLK then b'
      else if b'.isUniformAligned minAlign && !b'.onlyLK then a'
      else if a' == .const 0 && a != .const 0 then b'
      else if b' == .const 0 && b != .const 0 then a'
      else .bin .add a' b'
  | .bin .sub a b, minAlign =>
      let a' := a.stripAlignedMod minAlign
      let b' := b.stripAlignedMod minAlign
      if b'.isUniformAligned minAlign && !b'.onlyLK then a'
      else if b' == .const 0 && b != .const 0 then a'
      else .bin .sub a' b'
  | .bin .band (.bin .shr inner (.const s)) (.const m), minAlign =>
      let sh := s &&& 31
      if m < 0x100000 && sh < 20 then
        let req := max minAlign (nextPow2Gt (m <<< sh))
        .bin .band (.bin .shr (inner.stripAlignedMod req) (.const s)) (.const m)
      else .bin .band (.bin .shr inner (.const s)) (.const m)
  | .bin .band (.const m) (.bin .shr inner (.const s)), minAlign =>
      let sh := s &&& 31
      if m < 0x100000 && sh < 20 then
        let req := max minAlign (nextPow2Gt (m <<< sh))
        .bin .band (.const m) (.bin .shr (inner.stripAlignedMod req) (.const s))
      else .bin .band (.const m) (.bin .shr inner (.const s))
  | .bin .band a (.const m), minAlign =>
      if m < 0x100000 then
        let req := max minAlign (nextPow2Gt m)
        .bin .band (a.stripAlignedMod req) (.const m)
      else .bin .band a (.const m)
  | .bin .band (.const m) a, minAlign =>
      if m < 0x100000 then
        let req := max minAlign (nextPow2Gt m)
        .bin .band (.const m) (a.stripAlignedMod req)
      else .bin .band (.const m) a
  | .bin .bxor a b, minAlign =>
      let aOk := match constMaskBound? a with | some m => m < minAlign | none => false
      let bOk := match constMaskBound? b with | some m => m < minAlign | none => false
      if aOk || bOk then
        .bin .bxor (a.stripAlignedMod minAlign) (b.stripAlignedMod minAlign)
      else .bin .bxor a b
  | .shfl mode src off clamp, minAlign =>
      let src' := src.stripAlignedMod minAlign
      if src'.isUniformAligned minAlign && !src'.onlyLK then .const 0
      else .shfl mode src' off clamp
  | e, minAlign =>
      if e.isUniformAligned minAlign && !e.onlyLK then .const 0 else e

/-- Strip lane-uniform 128B-aligned additive base terms (sound by `maskedBankConflictFree_add_const_mul_128`). -/
def SymPtxExpr.stripAligned128 (e : SymPtxExpr) : SymPtxExpr :=
  e.stripAlignedMod 128

/-- Detect pure affine dependence on loop IV `k` (`base(l) + k * stride`, returning `some stride`). -/
def SymPtxExpr.affineKStride? : SymPtxExpr → Option Nat
  | .var nm => if nm == "k" then some 1 else none
  | .bin .mul (.var nm) (.const s) => if nm == "k" then some (s % 0x100000000) else none
  | .bin .mul (.const s) (.var nm) => if nm == "k" then some (s % 0x100000000) else none
  | .bin .shl (.var nm) (.const s) => if nm == "k" then some ((1 <<< (s &&& 31)) % 0x100000000) else none
  | .bin .add a b =>
      if !a.hasK then b.affineKStride?
      else if !b.hasK then a.affineKStride?
      else match a.affineKStride?, b.affineKStride? with
           | some sa, some sb => some ((sa + sb) % 0x100000000)
           | _, _ => none
  | .shfl _ src _ _ => src.affineKStride?
  | _ => none

/-- Detect pure affine dependence on outer loop IV `k2` (`base(l) + k2 * stride`, returning `some stride`). -/
def SymPtxExpr.affineK2Stride? : SymPtxExpr → Option Nat
  | .k2 => some 1
  | .bin .mul .k2 (.const s) => some (s % 0x100000000)
  | .bin .mul (.const s) .k2 => some (s % 0x100000000)
  | .bin .shl .k2 (.const s) => some ((1 <<< (s &&& 31)) % 0x100000000)
  | .bin .add a b =>
      if !a.hasK2 then b.affineK2Stride?
      else if !b.hasK2 then a.affineK2Stride?
      else match a.affineK2Stride?, b.affineK2Stride? with
           | some sa, some sb => some ((sa + sb) % 0x100000000)
           | _, _ => none
  | .shfl _ src _ _ => src.affineK2Stride?
  | _ => none

/-- Detect pure affine dependence on loop IV at `slot`
    (`0` = `.var "k"`, `1` = `.k2`, `s ≥ 2` = `.iv s`). -/
def SymPtxExpr.affineIvStride? (slot : Nat) : SymPtxExpr → Option Nat
  | .var nm => if slot == 0 && nm == "k" then some 1 else none
  | .k2 => if slot == 1 then some 1 else none
  | .iv s => if slot == s then some 1 else none
  | .bin .mul a (.const s) =>
      (a.affineIvStride? slot).map fun st => (st * s) % 0x100000000
  | .bin .mul (.const s) a =>
      (a.affineIvStride? slot).map fun st => (s * st) % 0x100000000
  | .bin .shl a (.const s) =>
      (a.affineIvStride? slot).map fun st => (st * (1 <<< (s &&& 31))) % 0x100000000
  | .bin .add a b =>
      if !a.hasIvSlot slot then b.affineIvStride? slot
      else if !b.hasIvSlot slot then a.affineIvStride? slot
      else match a.affineIvStride? slot, b.affineIvStride? slot with
           | some sa, some sb => some ((sa + sb) % 0x100000000)
           | _, _ => none
  | .bin .sub a b =>
      if !b.hasIvSlot slot then a.affineIvStride? slot
      else if !a.hasIvSlot slot then
        (b.affineIvStride? slot).map fun sb => (0x100000000 - (sb % 0x100000000)) % 0x100000000
      else match a.affineIvStride? slot, b.affineIvStride? slot with
           | some sa, some sb =>
               some ((sa + (0x100000000 - (sb % 0x100000000))) % 0x100000000)
           | _, _ => none
  | .shfl _ src _ _ => src.affineIvStride? slot
  | _ => none

/-- Detect pure affine dependence on ring-buffer `stage` (`(stage % N) * stride`, returning `some (N, stride)`). -/
def SymPtxExpr.affineStageStride? : SymPtxExpr → Option (Nat × Nat)
  | .stage m => if m > 0 then some (m, 1) else none
  | .bin .mul (.stage m) (.const s) => if m > 0 then some (m, s % 0x100000000) else none
  | .bin .mul (.const s) (.stage m) => if m > 0 then some (m, s % 0x100000000) else none
  | .bin .shl (.stage m) (.const s) => if m > 0 then some (m, (1 <<< (s &&& 31)) % 0x100000000) else none
  | .bin .add a b =>
      if !a.hasStage then b.affineStageStride?
      else if !b.hasStage then a.affineStageStride?
      else match a.affineStageStride?, b.affineStageStride? with
           | some (ma, sa), some (mb, sb) =>
               if ma == mb then some (ma, (sa + sb) % 0x100000000) else none
           | _, _ => none
  | .shfl _ src _ _ => src.affineStageStride?
  | _ => none

private def replaceKModWithStage (useK2 : Bool) : SymPtxExpr → SymPtxExpr
  | .bin .rem x (.const m) =>
      let isTarget := if useK2 then x == .k2 else x == .var "k"
      if isTarget && (m == 2 || m == 3 || m == 4 || m == 8) then .stage m
      else .bin .rem (replaceKModWithStage useK2 x) (.const m)
  | .bin .band x (.const m) =>
      let isTarget := if useK2 then x == .k2 else x == .var "k"
      if isTarget && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
      else .bin .band (replaceKModWithStage useK2 x) (.const m)
  | .bin .band (.const m) x =>
      let isTarget := if useK2 then x == .k2 else x == .var "k"
      if isTarget && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
      else .bin .band (.const m) (replaceKModWithStage useK2 x)
  | .bin op a b => .bin op (replaceKModWithStage useK2 a) (replaceKModWithStage useK2 b)
  | .lop3 a b c imm =>
      .lop3 (replaceKModWithStage useK2 a) (replaceKModWithStage useK2 b) (replaceKModWithStage useK2 c) imm
  | .bfe a p l =>
      .bfe (replaceKModWithStage useK2 a) (replaceKModWithStage useK2 p) (replaceKModWithStage useK2 l)
  | .bfi f a p l =>
      .bfi (replaceKModWithStage useK2 f) (replaceKModWithStage useK2 a)
        (replaceKModWithStage useK2 p) (replaceKModWithStage useK2 l)
  | .unOp op a => .unOp op (replaceKModWithStage useK2 a)
  | .prmt a b sel =>
      .prmt (replaceKModWithStage useK2 a) (replaceKModWithStage useK2 b) (replaceKModWithStage useK2 sel)
  | .shfl mode src off clamp =>
      .shfl mode (replaceKModWithStage useK2 src) off clamp
  | e => e

/-- Promote a ring-buffer IV (`k % N` or `k & (N - 1)`) to `.stage N` when the IV is used
    exclusively as a ring-buffer stage index (preserving exact correlation when also used linearly). -/
private def normalizeRingStage (e : SymPtxExpr) : SymPtxExpr :=
  if e.hasStage then e
  else
    let e1 := replaceKModWithStage false e
    if e.hasK && !e1.hasK && e1.hasStage then e1
    else
      let e2 := replaceKModWithStage true e
      if e.hasK2 && !e2.hasK2 && e2.hasStage then e2
      else e

def simplifyBin (op : PtxBinOp) (a b : SymPtxExpr) : SymPtxExpr :=
  match a, b with
  | .const va, .const vb => .const (evalPtxBinOp op (UInt32.ofNat va) (UInt32.ofNat vb)).toNat
  | _, _ =>
      match op, a, b with
      | .add, x, .const 0 => x
      | .add, .const 0, y => y
      | .sub, x, .const 0 => x
      | .mul, _, .const 0 => .const 0
      | .mul, .const 0, _ => .const 0
      | .mul, x, .const 1 => x
      | .mul, .const 1, y => y
      | .shl, x, .const 0 => x
      | .shr, x, .const 0 => x
      | .bor, x, .const 0 => x
      | .bor, .const 0, y => y
      | .bxor, x, .const 0 => x
      | .bxor, .const 0, y => y
      | .band, _, .const 0 => .const 0
      | .band, .const 0, _ => .const 0
      | _, _, _ => .bin op a b

private theorem u32_ofNat_toNat_eq (n : Nat) (h : n < 2 ^ 32) :
    (UInt32.ofNat n).toNat = n := by
  rw [UInt32.toNat_ofNat']
  exact Nat.mod_eq_of_lt h

private theorem u32_ofNat_mod (n : Nat) :
    UInt32.ofNat (n % 0x100000000) = UInt32.ofNat n := by
  apply UInt32.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  simp [UInt32.toNat_ofNat']

/-- **Soundness of the PTX Algebraic Simplifier (`simplifyBin_sound`):**
    Every constant-folding and identity rewrite in `simplifyBin` preserves exact 32-bit
    `UInt32` evaluation semantics for all lanes `lane` and loop/stage values. -/
theorem simplifyBin_sound (op : PtxBinOp) (a b : SymPtxExpr) (lane kVal : Nat)
    (k2Val : Nat := 0) (stageVal : Nat := 0) :
    (simplifyBin op a b).eval lane kVal k2Val stageVal =
      (SymPtxExpr.bin op a b).eval lane kVal k2Val stageVal := by
  have ha : (UInt32.ofNat (a.eval lane kVal k2Val stageVal)).toNat = a.eval lane kVal k2Val stageVal :=
    u32_ofNat_toNat_eq _ (a.eval_lt lane kVal k2Val stageVal)
  have hb : (UInt32.ofNat (b.eval lane kVal k2Val stageVal)).toNat = b.eval lane kVal k2Val stageVal :=
    u32_ofNat_toNat_eq _ (b.eval_lt lane kVal k2Val stageVal)
  unfold simplifyBin
  split
  · simp only [SymPtxExpr.eval, u32_ofNat_mod]
    exact Nat.mod_eq_of_lt (UInt32.toNat_lt _)
  · split
    all_goals simp [SymPtxExpr.eval, evalPtxBinOp, ha, hb]

private def ptxBinOpOf? (dop : String) : Option PtxBinOp :=
  if dop.startsWith "mul.wide.s16" then some .mulWideS16
  else if dop.startsWith "mul.wide.u16" then some .mulWideU16
  else if dop.startsWith "mul.hi.s" then some .mulHiS
  else if dop.startsWith "mul.hi." then some .mulHiU
  else if dop.startsWith "mul." || dop == "mul" then some .mul
  else if dop.startsWith "shr.s16" then some .ashr16
  else if dop.startsWith "shr.u16" || dop.startsWith "shr.b16" then some .shr16
  else if dop.startsWith "shr.s32" || dop.startsWith "shr.s64" then some .ashr
  else if dop.startsWith "shl.b16" then some .shl16
  else if dop.startsWith "min.s" then some .minS
  else if dop.startsWith "min." || dop == "min" then some .minU
  else if dop.startsWith "max.s" then some .maxS
  else if dop.startsWith "max." || dop == "max" then some .maxU
  else
    let bop := fastBeforeDot dop
    match bop with
    | "add" => some .add | "sub" => some .sub
    | "div" => some .div | "rem" => some .rem | "shl" => some .shl
    | "shr" => some .shr | "and" => some .band | "or" => some .bor
    | "xor" => some .bxor
    | _ => none

private def is16BitPtxOp (dop : String) : Bool :=
  dop.endsWith ".s16" || dop.endsWith ".u16" || dop.endsWith ".b16"

private def is16BitCvtDst (dop : String) : Bool :=
  match (dop.splitOn ".").reverse with
  | _ :: dtype :: _ => dtype == "s16" || dtype == "u16" || dtype == "b16"
  | _ => false

private def is8BitCvtDst (dop : String) : Bool :=
  match (dop.splitOn ".").reverse with
  | _ :: dtype :: _ => dtype == "s8" || dtype == "u8" || dtype == "b8"
  | _ => false

/-- Exact sign/zero-extension operator for integer PTX `cvt.<dtype>.<stype>` instructions
    (e.g. `cvt.s16.s8`, `cvt.s32.s16`, `cvt.u32.u16`, `cvt.u16.u32`). Returns `none` for
    same-width or 32↔64 integer conversions (identity in 32-bit lane arithmetic). -/
private def ptxCvtUnOp? (dop : String) : Option PtxUnOp :=
  let parts := dop.splitOn "."
  match parts.reverse with
  | stype :: dtype :: _ =>
      if stype == "s8" then some .sext8
      else if stype == "s16" then some .sext16
      else if stype == "u8" || stype == "b8" then some .zext8
      else if stype == "u16" || stype == "b16" then some .zext16
      else if dtype == "s8" || dtype == "u8" || dtype == "b8" then some .zext8
      else if dtype == "s16" || dtype == "u16" || dtype == "b16" then some .zext16
      else none
  | _ => none

private def findStrIdx (xs : Array String) (x : String) : Option Nat := Id.run do
  for i in [0:xs.size] do
    if xs[i]! == x then return some i
  return none

private def isFloatCvt (dop : String) : Bool :=
  hasSub dop ".f16" || hasSub dop ".f32" || hasSub dop ".f64" ||
  hasSub dop ".bf16" || hasSub dop ".tf32" || hasSub dop ".e4m3" || hasSub dop ".e5m2"

private def parsePtxRegTuple? (tok : String) : Option (Array String) :=
  let s := trimS tok
  if s.startsWith "{" && s.endsWith "}" then
    let inner := ((s.drop 1).dropEnd 1).toString
    let elems := (inner.splitOn ",").toArray.map trimS |>.filter (fun e => !e.isEmpty)
    if elems.isEmpty then none else some elems
  else none

private def ptxUnOpOf? (dop : String) : Option PtxUnOp :=
  let bop := fastBeforeDot dop
  match bop with
  | "brev" => some .brev
  | "clz"  => some .clz
  | "popc" => some .popc
  | "not"  => if dop == "not.pred" then none else some .bnot
  | "neg"  => if hasSub dop ".f" || hasSub dop ".bf" then none else some .neg
  | "abs"  => if hasSub dop ".f" || hasSub dop ".bf" then none else some .absS
  | _      => none

private def ptxShflModeOf? (dop : String) : Option PtxShflMode :=
  if dop.startsWith "shfl.sync.bfly" || dop.startsWith "shfl.bfly" then some .bfly
  else if dop.startsWith "shfl.sync.up" || dop.startsWith "shfl.up" then some .up
  else if dop.startsWith "shfl.sync.down" || dop.startsWith "shfl.down" then some .down
  else if dop.startsWith "shfl.sync.idx" || dop.startsWith "shfl.idx" then some .idx
  else none

private def isDefaultPrmt (dop : String) : Bool :=
  let bop := fastBeforeDot dop
  bop == "prmt" &&
  !(hasSub dop ".f4e" || hasSub dop ".b4e" || hasSub dop ".rc8" ||
    hasSub dop ".ecl" || hasSub dop ".ecr" || hasSub dop ".rc16")

private def ptxSpecialAliases (tok : String) : List String :=
  match tok with
  | "%ntid.x"   => ["%ntid.x", "ntid.x", "blockDim.x"]
  | "%ntid.y"   => ["%ntid.y", "ntid.y", "blockDim.y"]
  | "%ntid.z"   => ["%ntid.z", "ntid.z", "blockDim.z"]
  | "%nctaid.x" => ["%nctaid.x", "nctaid.x", "gridDim.x"]
  | "%nctaid.y" => ["%nctaid.y", "nctaid.y", "gridDim.y"]
  | "%nctaid.z" => ["%nctaid.z", "nctaid.z", "gridDim.z"]
  | "%ctaid.x"  => ["%ctaid.x", "ctaid.x", "blockIdx.x"]
  | "%ctaid.y"  => ["%ctaid.y", "ctaid.y", "blockIdx.y"]
  | "%ctaid.z"  => ["%ctaid.z", "ctaid.z", "blockIdx.z"]
  | "%tid.y"    => ["%tid.y", "tid.y", "threadIdx.y"]
  | "%tid.z"    => ["%tid.z", "tid.z", "threadIdx.z"]
  | "%warpid"   => ["%warpid", "warpid"]
  | _           => []

private def lookupConstArg? (constArgs : List (String × Nat)) (tok0 : String) : Option Nat :=
  if constArgs.isEmpty then none
  else
    let tok := trimS tok0
    let aliases := ptxSpecialAliases tok
    let stripped := if tok.startsWith "%" then (tok.drop 1).toString else tok
    match constArgs.find? (fun (nm, _) =>
      nm == tok ||
      (tok.startsWith "%" && nm == stripped) ||
      "%" ++ nm == tok ||
      aliases.contains nm) with
    | some (_, v) => some v
    | none => none

private def mapSpecialVar? (tok : String) (warpIdx : Nat := 0) : Option SymPtxExpr :=
  match tok with
  | "%tid.x" => some (if warpIdx == 0 then .var "l" else .bin .add (.var "l") (.const (warpIdx * 32)))
  | "%laneid" => some (.var "l")
  | "%warpid" => some (.const warpIdx)
  | "%tid.y" | "%tid.z" => some (.const 0)
  | _ => none

/-- Binary search for the last element in sorted `arr` strictly less than `bound`. -/
private def lastLtSorted? (arr : Array Nat) (bound : Nat) : Option Nat := Id.run do
  if arr.isEmpty || arr[0]! ≥ bound then return none
  let mut lo : Nat := 0
  let mut hi : Nat := arr.size
  while lo + 1 < hi do
    let mid := (lo + hi) / 2
    if arr[mid]! < bound then lo := mid else hi := mid
  return some arr[lo]!

private def reachingDefs (allDefs : Std.HashMap String (Array Nat)) (cfg : PtxCfg)
    (tok : String) (beforePc : Nat) : Array Nat := Id.run do
  let some candsAll := allDefs[tok]? | return #[]
  let some lastBefore := lastLtSorted? candsAll beforePc | return #[]
  if candsAll.size == 1 then return #[lastBefore]
  let useBb := if beforePc < cfg.pcToBb.size then cfg.pcToBb[beforePc]! else 0
  if lastBefore < cfg.pcToBb.size && cfg.pcToBb[lastBefore]! == useBb then
    return #[lastBefore]
  -- Bounded CFG predecessor BFS using O(log D) per-block PC range lookup
  let mut found : Array Nat := #[]
  let mut visited : Std.HashSet Nat := ({} : Std.HashSet Nat).insert useBb
  let mut stack : Array Nat := if useBb < cfg.blocks.size then cfg.blocks[useBb]!.preds else #[]
  while !stack.isEmpty do
    let pbb := stack[stack.size - 1]!
    stack := stack.pop
    if visited.contains pbb then continue
    visited := visited.insert pbb
    if pbb < cfg.blocks.size then
      let pBb := cfg.blocks[pbb]!
      let hiPc := min beforePc pBb.endPc
      match lastLtSorted? candsAll hiPc with
      | some pcLast =>
          if pcLast ≥ pBb.startPc then
            if !found.contains pcLast then found := found.push pcLast
          else
            for pp in pBb.preds do
              if !visited.contains pp && pp < pbb then stack := stack.push pp
      | none =>
          for pp in pBb.preds do
            if !visited.contains pp && pp < pbb then stack := stack.push pp
  if found.isEmpty then
    return #[lastBefore]
  return found.qsort (· < ·)

private def symExprSizeBounded (cap : Nat) : SymPtxExpr → Nat
  | .const _ | .var _ | .k2 | .iv _ | .stage _ | .argAligned _ _ => 1
  | .unOp _ a | .shfl _ a _ _ =>
      if cap ≤ 1 then cap else min cap (1 + symExprSizeBounded (cap - 1) a)
  | .bin _ a b =>
      if cap ≤ 1 then cap
      else
        let sa := symExprSizeBounded (cap - 1) a
        if 1 + sa ≥ cap then cap
        else min cap (1 + sa + symExprSizeBounded (cap - 1 - sa) b)
  | .lop3 a b c _ | .bfe a b c | .prmt a b c =>
      if cap ≤ 1 then cap
      else
        let sa := symExprSizeBounded (cap - 1) a
        if 1 + sa ≥ cap then cap
        else
          let sb := symExprSizeBounded (cap - 1 - sa) b
          if 1 + sa + sb ≥ cap then cap
          else min cap (1 + sa + sb + symExprSizeBounded (cap - 1 - sa - sb) c)
  | .bfi f a p l =>
      if cap ≤ 1 then cap
      else
        let sf := symExprSizeBounded (cap - 1) f
        if 1 + sf ≥ cap then cap
        else
          let sa := symExprSizeBounded (cap - 1 - sf) a
          if 1 + sf + sa ≥ cap then cap
          else
            let sp := symExprSizeBounded (cap - 1 - sf - sa) p
            if 1 + sf + sa + sp ≥ cap then cap
            else min cap (1 + sf + sa + sp + symExprSizeBounded (cap - 1 - sf - sa - sp) l)

private def simplifyRingMod (op : PtxBinOp) (l r : SymPtxExpr) : SymPtxExpr :=
  -- Collapse identical-operand DAG diamonds (`add x x -> shl x 1`, `xor x x -> 0`, etc.)
  -- and bound total AST tree size so downstream evaluation stays linear-time on mega-kernels.
  if l == r then
    match op with
    | .add => simplifyBin .shl l (.const 1)
    | .sub | .bxor => .const 0
    | .band | .bor => l
    | _ =>
        if symExprSizeBounded 512 l * 2 ≥ 512 then .var "opaque_dag"
        else simplifyBin op l r
  else
    let sl := symExprSizeBounded 512 l
    let sr := symExprSizeBounded 512 r
    if sl + sr ≥ 512 then .var "opaque_dag"
    else
      match op, l, r with
      | .rem, x, .const m =>
          if (!x.hasL) && (!x.onlyLK) && (m == 2 || m == 3 || m == 4 || m == 8) then .stage m
          else simplifyBin op l r
      | .band, x, .const m =>
          if (!x.hasL) && (!x.onlyLK) && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
          else simplifyBin op l r
      | .band, .const m, x =>
          if (!x.hasL) && (!x.onlyLK) && (m == 1 || m == 3 || m == 7) then .stage (m + 1)
          else simplifyBin op l r
      | _, _, _ => simplifyBin op l r

private def combinePaths (op : PtxBinOp) (lhs rhs : Array SymPtxExpr) (maxPaths : Nat) : Array SymPtxExpr := Id.run do
  let mut out : Array SymPtxExpr := #[]
  for l in lhs do
    for r in rhs do
      out := out.push (simplifyRingMod op l r)
      if out.size ≥ maxPaths then return out
  return out

private def symHasPhi : SymPtxExpr → Bool
  | .var nm => nm.startsWith "phi_" || nm == "opaque_budget"
  | .const _ | .k2 | .stage _ | .iv _ | .argAligned _ _ => false
  | .bin _ a b => symHasPhi a || symHasPhi b
  | .unOp _ a => symHasPhi a
  | .bfe a p l => symHasPhi a || symHasPhi p || symHasPhi l
  | .bfi f a p l => symHasPhi f || symHasPhi a || symHasPhi p || symHasPhi l
  | .lop3 a b c _ => symHasPhi a || symHasPhi b || symHasPhi c
  | .prmt a b s => symHasPhi a || symHasPhi b || symHasPhi s
  | .shfl _ a _ _ => symHasPhi a

private structure PtxSliceState where
  memo    : Std.HashMap (String × Nat) (Array SymPtxExpr) := {}
  defMemo : Std.HashMap Nat (Array SymPtxExpr) := {}
  budget  : Nat := 2048

private partial def slicePtxToken (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (alignedArgs : List (String × Nat))
    (constArgs : List (String × Nat))
    (siteLoopOrder : Array Nat)
    (tok0 : String) (atPc depth maxPaths : Nat) (active : List String)
    (warpIdx : Nat := 0) :
    StateM PtxSliceState (Array SymPtxExpr) := do
  if depth > 96 then return #[.var "opaque_depth"]
  let tok := trimS tok0
  match lookupConstArg? constArgs tok with
  | some v => return #[.const (v % 0x100000000)]
  | none => pure ()
  match mapSpecialVar? tok warpIdx with
  | some e => return #[e]
  | none => pure ()
  match k.smemDecls[tok]? with
  | some d =>
      if d.isExtern then return #[.argAligned d.name (max d.alignBytes 128)]
      else return #[.const d.baseOffset]
  | none => pure ()
  if tok.startsWith "[" && tok.endsWith "]" then
    let (r2, o2) := parseAddrBracket tok
    let bp ← slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder r2 atPc (depth + 1) maxPaths active warpIdx
    if o2 == 0 then return bp
    else
      let op := if o2 > 0 then PtxBinOp.add else PtxBinOp.sub
      return combinePaths op bp #[.const o2.natAbs] maxPaths
  match parseIntConst? tok with
  | some v =>
      let u := (v % (0x100000000 : Int)).toNat
      return #[.const u]
  | none => pure ()
  let st0 ← get
  if st0.budget == 0 then return #[.var "opaque_budget"]
  if !(active.contains tok) then
    if let some cached := st0.memo[(tok, atPc)]? then
      return if cached.size > maxPaths then cached.extract 0 maxPaths else cached
  set { st0 with budget := st0.budget - 1 }
  -- Check affine loop IV before chasing cyclic edges (inner loop -> `k`, outer loop -> `k2`)
  match loopIvs[tok]? with
  | some info =>
      if !(active.contains tok) && info.hdrStart ≤ atPc && atPc < info.maxEnd then
        let initPaths ← slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
          k.insts[info.initPc]! info.initPc depth maxPaths (tok :: active) warpIdx
        let ivExpr : SymPtxExpr :=
          match findArrayIdx siteLoopOrder info.hdrBb with
          | some idx => if idx == 0 then .var "k" else if idx == 1 then .k2 else .iv idx
          | none => .var "k"
        let stepTerm := simplifyBin .mul ivExpr (.const info.stride.natAbs)
        let op := if info.stride ≥ 0 then PtxBinOp.add else PtxBinOp.sub
        let res := initPaths.map fun ip => simplifyBin op ip stepTerm
        if res.all (fun e => !symHasPhi e) then
          modify fun s => { s with memo := s.memo.insert (tok, atPc) res }
        return res
  | none => pure ()
  let rdefs := reachingDefs allDefs cfg tok atPc
  if rdefs.isEmpty then
    match lookupConstArg? constArgs tok with
    | some v => return #[.const (v % 0x100000000)]
    | none =>
      match alignedArgs.find? (fun (nm, _) => nm == tok || (tok.startsWith "%" && nm == (tok.drop 1).toString)) with
      | some (_, al) => return #[.argAligned tok al]
      | none => return #[.var ("p_" ++ tok)]
  else if active.contains tok then
    return #[.var ("phi_" ++ tok)]
  else
    let mut res : Array SymPtxExpr := #[]
    for dPc in rdefs do
      let d := k.insts[dPc]!
      let canUseDefMemo :=
        rdefs.size == 1 &&
        !(match d.dst with | some ds => fastByteAt (trimS ds) 0 == 123 | none => false)
      let stCur ← get
      let sub ←
        if canUseDefMemo then
          match stCur.defMemo[dPc]? with
          | some cached =>
              pure (if cached.size > maxPaths then cached.extract 0 maxPaths else cached)
          | none => do
              let s ← slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
                d dPc depth maxPaths (tok :: active) warpIdx
              let stAfter ← get
              if stAfter.budget > 0 && s.all (fun e => !symHasPhi e) then
                modify fun st => { st with defMemo := st.defMemo.insert dPc s }
              pure s
        else
          slicePtxDef k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder
            d dPc depth maxPaths (tok :: active) warpIdx
      for e in sub do
        res := res.push e
        if res.size ≥ maxPaths then break
      if res.size ≥ maxPaths then break
    let stEnd ← get
    if stEnd.budget > 0 && res.all (fun e => !symHasPhi e) then
      modify fun s => { s with memo := s.memo.insert (tok, atPc) res }
    return res
where
  slicePtxDef (k : ParsedPtxKernel) (cfg : PtxCfg)
      (allDefs : Std.HashMap String (Array Nat))
      (loopIvs : Std.HashMap String PtxLoopIvInfo)
      (alignedArgs : List (String × Nat))
      (constArgs : List (String × Nat))
      (siteLoopOrder : Array Nat)
      (d : RawPtxInst) (dPc depth maxPaths : Nat) (active : List String)
      (warpIdx : Nat := 0) :
      StateM PtxSliceState (Array SymPtxExpr) := do
    let recSlice (tok : String) (mp : Nat := maxPaths) :=
      slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder tok dPc (depth + 1) mp active warpIdx
    let dop := d.opcode
    let bop := fastBeforeDot dop
    let applyUn (uOp : PtxUnOp) (es : Array SymPtxExpr) : Array SymPtxExpr :=
      es.map fun ae =>
        match uOp, ae with
        | _, .const v => .const (evalPtxUnOp uOp (UInt32.ofNat v)).toNat
        | .zext16, .unOp .zext16 x => .unOp .zext16 x
        | .zext16, .unOp .zext8 x => .unOp .zext8 x
        | .zext8, .unOp .zext8 x => .unOp .zext8 x
        | _, _ => .unOp uOp ae
    if dop.startsWith "ld.param" then
      let (pname, poff) := if d.srcs.size > 0 then parseAddrBracket d.srcs[0]! else ("param", 0)
      -- Indirect register loads `ld.param [%rd351+off]` read from a dynamic pointer (e.g. a
      -- by-value struct array or per-lane ABI frame) and MUST NOT be treated as a single
      -- lane-uniform kernel parameter symbol!
      if pname.startsWith "%" then
        return #[.var ("opaque_ld_param_" ++ pname)]
      else
        let fullPname := if poff == 0 then pname else s!"{pname}+{poff}"
        match constArgs.find? (fun (nm, _) => nm == fullPname || nm == pname || hasSub pname nm) with
        | some (_, val) => return #[.const (val % 0x100000000)]
        | none =>
          match alignedArgs.find? (fun (nm, _) => nm == fullPname || nm == pname || hasSub pname nm) with
          | some (_, al) => return #[.argAligned fullPname al]
          | none => return #[.var ("param_" ++ fullPname)]
    else if bop == "mov" then
      if d.srcs.size > 0 then
        -- Handle vector unpack `mov.b32 {%rs1, %rs2}, %r0` / `mov.b64 {%r1, %r2}, %rd0`
        match d.dst.bind parsePtxRegTuple?, active.head? with
        | some dstElems, some targetReg =>
            let srcPaths ← recSlice d.srcs[0]!
            match findStrIdx dstElems targetReg with
            | some 0 =>
                return if dop.endsWith "32" && dstElems.size == 2 then applyUn .zext16 srcPaths
                else srcPaths
            | some 1 =>
                return if dop.endsWith "32" && dstElems.size == 2 then
                  combinePaths .shr srcPaths #[.const 16] maxPaths
                else #[.var "opaque_mov_hi"]
            | _ => return #[.var "opaque_mov_vec"]
        | _, _ =>
            -- Handle vector pack `mov.b32 %r0, {%rs1, %rs2}` / `mov.b64 %rd0, {%r1, %r2}`
            match parsePtxRegTuple? d.srcs[0]! with
            | some srcElems =>
                if srcElems.size == 2 && dop.endsWith "32" then
                  let lo := applyUn .zext16 (← recSlice srcElems[0]!)
                  let hi := applyUn .zext16 (← recSlice srcElems[1]!)
                  return combinePaths .bor lo (combinePaths .shl hi #[.const 16] maxPaths) maxPaths
                else if srcElems.size == 2 && dop.endsWith "64" then
                  recSlice srcElems[0]!
                else return #[.var "opaque_mov_pack"]
            | none =>
                let sp ← recSlice d.srcs[0]!
                return if is16BitPtxOp dop then applyUn .zext16 sp else sp
      else return #[.var "opaque_mov"]
    else if bop == "cvt" then
      if isFloatCvt dop then return #[.var "opaque_cvt_fp"]
      else if d.srcs.size > 0 then
        let srcPaths ← recSlice d.srcs[0]!
        let extPaths :=
          match ptxCvtUnOp? dop with
          | some uOp => applyUn uOp srcPaths
          | none => srcPaths
        -- Truncate narrowed destination width (`cvt.s16.s8` produces 16-bit sign-extended value `0x0000FFFF`, not `0xFFFFFFFF`)
        if is16BitCvtDst dop then return applyUn .zext16 extPaths
        else if is8BitCvtDst dop then return applyUn .zext8 extPaths
        else return extPaths
      else return #[.var "opaque_cvt"]
    else if bop == "cvta" then
      if d.srcs.size > 0 then
        recSlice d.srcs[0]!
      else return #[.var "opaque_mov"]
    else if bop == "shf" && d.srcs.size ≥ 3 then
      let shVal? : Option Nat ←
        match parseIntConst? d.srcs[2]! with
        | some iv => pure (some iv.toNat)
        | none => do
            let sp ← recSlice d.srcs[2]! 1
            match sp[0]? with
            | some (SymPtxExpr.const v) => pure (some v)
            | _ => pure none
      match shVal? with
      | some sv =>
          let s := if hasSub dop ".wrap" then sv % 32 else min sv 32
          if hasSub dop ".r." then
            if s == 0 then
              recSlice d.srcs[0]!
            else if s ≥ 32 then
              recSlice d.srcs[1]!
            else
              let a ← recSlice d.srcs[0]!
              let b ← recSlice d.srcs[1]!
              return combinePaths .bor (combinePaths .shr a #[.const s] maxPaths) (combinePaths .shl b #[.const (32 - s)] maxPaths) maxPaths
          else if hasSub dop ".l." then
            if s == 0 then
              recSlice d.srcs[1]!
            else if s ≥ 32 then
              recSlice d.srcs[0]!
            else
              let a ← recSlice d.srcs[0]!
              let b ← recSlice d.srcs[1]!
              return combinePaths .bor (combinePaths .shl b #[.const s] maxPaths) (combinePaths .shr a #[.const (32 - s)] maxPaths) maxPaths
          else return #[.var "opaque_shf"]
      | none => return #[.var "opaque_shf"]
    else if bop == "selp" && d.srcs.size ≥ 3 then
      let tp ← recSlice d.srcs[0]!
      let fp ← recSlice d.srcs[1]!
      let comb := tp ++ fp
      return if comb.size > maxPaths then comb.extract 0 maxPaths else comb
    else if let some bOp := ptxBinOpOf? dop then
      if d.srcs.size ≥ 2 then
        let lhs0 ← recSlice d.srcs[0]!
        let rhs0 ← recSlice d.srcs[1]!
        if is16BitPtxOp dop && bOp != .mulWideS16 && bOp != .mulWideU16 && bOp != .ashr16 && bOp != .shr16 && bOp != .shl16 then
          let (lhs, rhs) :=
            if dop.endsWith ".s16" && (bOp == .minS || bOp == .maxS) then
              (applyUn .sext16 lhs0, applyUn .sext16 rhs0)
            else if dop.endsWith ".u16" && (bOp == .minU || bOp == .maxU || bOp == .div || bOp == .rem) then
              (applyUn .zext16 lhs0, applyUn .zext16 rhs0)
            else
              (lhs0, rhs0)
          return applyUn .zext16 (combinePaths bOp lhs rhs maxPaths)
        else
          return combinePaths bOp lhs0 rhs0 maxPaths
      else return #[.var "opaque_bin"]
    else if bop == "mad" && d.srcs.size ≥ 3 then
      let a ← recSlice d.srcs[0]!
      let b ← recSlice d.srcs[1]!
      let c ← recSlice d.srcs[2]!
      let mulOp : PtxBinOp :=
        if dop.startsWith "mad.wide.s16" then .mulWideS16
        else if dop.startsWith "mad.wide.u16" then .mulWideU16
        else if dop.startsWith "mad.hi.s" then .mulHiS
        else if dop.startsWith "mad.hi." then .mulHiU
        else .mul
      let res := combinePaths .add (combinePaths mulOp a b maxPaths) c maxPaths
      return if dop.startsWith "mad.lo.s16" || dop.startsWith "mad.lo.u16" then applyUn .zext16 res else res
    else if let some uOp := ptxUnOpOf? dop then
      if d.srcs.size ≥ 1 then
        let a ← recSlice d.srcs[0]!
        if dop == "abs.s16" then
          return applyUn .zext16 (applyUn .absS (applyUn .sext16 a))
        else if dop == "neg.s16" || dop == "not.b16" then
          return applyUn .zext16 (applyUn uOp a)
        else
          return applyUn uOp a
      else return #[.var "opaque_unop"]
    else if isDefaultPrmt dop && d.srcs.size ≥ 3 then
      let a ← recSlice d.srcs[0]! 1
      let b ← recSlice d.srcs[1]! 1
      let sel ← recSlice d.srcs[2]! 1
      if a.size > 0 && b.size > 0 && sel.size > 0 then
        match a[0]!, b[0]!, sel[0]! with
        | .const va, .const vb, .const vs =>
            return #[.const (evalPtxPrmt (UInt32.ofNat va) (UInt32.ofNat vb) (UInt32.ofNat vs)).toNat]
        | ae, be, se => return #[.prmt ae be se]
      else return #[.var "opaque_prmt"]
    else if let some mode := ptxShflModeOf? dop then
      if d.srcs.size ≥ 2 then
        let srcPaths ← recSlice d.srcs[0]!
        let offVal? : Option Nat ←
          match parseIntConst? d.srcs[1]! with
          | some iv => pure (some ((iv % (0x100000000 : Int)).toNat))
          | none => do
              let opaths ← recSlice d.srcs[1]! 1
              match opaths[0]? with
              | some (SymPtxExpr.const v) => pure (some v)
              | _ => pure none
        let clampVal? : Option Nat ←
          if d.srcs.size ≥ 3 then
            match parseIntConst? d.srcs[2]! with
            | some iv => pure (some ((iv % (0x100000000 : Int)).toNat))
            | none => do
                let cpaths ← recSlice d.srcs[2]! 1
                match cpaths[0]? with
                | some (SymPtxExpr.const v) => pure (some v)
                | _ => pure none
          else pure (some 0x1f)
        match offVal?, clampVal? with
        | some ov, some cv =>
            return srcPaths.map fun se =>
              if !se.hasL then se else .shfl mode se ov cv
        | _, _ => return #[.var "opaque_shfl"]
      else return #[.var "opaque_shfl"]
    else if bop == "bfe" && d.srcs.size ≥ 3 then
      let a ← recSlice d.srcs[0]! 1
      let p ← recSlice d.srcs[1]! 1
      let l ← recSlice d.srcs[2]! 1
      return if a.size > 0 && p.size > 0 && l.size > 0 then #[.bfe a[0]! p[0]! l[0]!] else #[.var "opaque_bfe"]
    else if bop == "bfi" && d.srcs.size ≥ 4 then
      let f ← recSlice d.srcs[0]! 1
      let a ← recSlice d.srcs[1]! 1
      let p ← recSlice d.srcs[2]! 1
      let l ← recSlice d.srcs[3]! 1
      return if f.size > 0 && a.size > 0 && p.size > 0 && l.size > 0 then #[.bfi f[0]! a[0]! p[0]! l[0]!] else #[.var "opaque_bfi"]
    else if bop == "lop3" && d.srcs.size ≥ 4 then
      let a ← recSlice d.srcs[0]! 1
      let b ← recSlice d.srcs[1]! 1
      let c ← recSlice d.srcs[2]! 1
      let imm := parseIntConst? d.srcs[3]!
      match imm with
      | some iv => return if a.size > 0 && b.size > 0 && c.size > 0 then #[.lop3 a[0]! b[0]! c[0]! iv.toNat] else #[.var "opaque_lop3"]
      | none => return #[.var "opaque_lop3"]
    else return #[.var ("opaque_" ++ bop)]

private def extractPtxSymPathsCached (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (alignedArgs : List (String × Nat))
    (constArgs : List (String × Nat))
    (siteLoopOrder : Array Nat)
    (defMemo : Std.HashMap Nat (Array SymPtxExpr))
    (instIdx : Nat) (maxPaths : Nat := 4) (budget : Nat := 2048)
    (warpIdx : Nat := 0) : Array SymPtxExpr × Std.HashMap Nat (Array SymPtxExpr) :=
  let ins := k.insts[instIdx]!
  if ins.srcs.isEmpty then (#[], defMemo)
  else
    let (reg, off) := parseAddrBracket ins.srcs[0]!
    let (bp, stOut) := (slicePtxToken k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder reg instIdx 0 maxPaths [] warpIdx).run
      { defMemo := defMemo, budget := budget }
    let out :=
      if off == 0 then bp
      else
        let op := if off > 0 then PtxBinOp.add else PtxBinOp.sub
        combinePaths op bp #[.const off.natAbs] maxPaths
    (out, stOut.defMemo)

private def extractPtxSymPaths (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (alignedArgs : List (String × Nat))
    (constArgs : List (String × Nat))
    (instIdx : Nat) (maxPaths : Nat := 4) (budget : Nat := 2048)
    (warpIdx : Nat := 0) : Array SymPtxExpr :=
  let siteLoopOrder := enclosingLoopHeaders cfg instIdx
  (extractPtxSymPathsCached k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder {} instIdx maxPaths budget warpIdx).1

/-- Trace the backward address slice of `instIdx` to identify a unique static `.shared` symbol
    (for per-symbol SMEM bounds checking) and detect multi-warp thread/CTA coordinate usage. -/
private def findSmemSymAndMultiWarp (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (instIdx : Nat) : (Option PtxSmemDecl × Bool × Bool) := Id.run do
  let ins0 := k.insts[instIdx]!
  if ins0.srcs.isEmpty then return (none, false, false)
  let (reg0, _) := parseAddrBracket ins0.srcs[0]!
  let mut work : Array (String × Nat × Bool) := #[(reg0, instIdx, false)]
  let mut visitedStates : Std.HashSet (Nat × Bool) := {}
  let mut foundSym? : Option PtxSmemDecl := none
  let mut sawExtern := false
  let mut ambiguous := false
  let mut multiWarp := false
  let mut tidXWarp := false
  let mut steps := 0
  while !work.isEmpty && steps < 96 do
    steps := steps + 1
    let (tokRaw, atPc, underShift) := work[work.size - 1]!
    work := work.pop
    let tok := trimS tokRaw
    if tok == "%warpid" || tok == "%tid.y" || tok == "%tid.z" ||
       tok == "%ntid.x" || tok == "%ntid.y" || tok.startsWith "%ctaid" then
      multiWarp := true
      continue
    if let some d := k.smemDecls[tok]? then
      if d.isExtern then sawExtern := true
      else
        match foundSym? with
        | none => foundSym? := some d
        | some prev => if prev.name != d.name then ambiguous := true
      continue
    if tok.startsWith "[" && tok.endsWith "]" then
      let (r2, _) := parseAddrBracket tok
      work := work.push (r2, atPc, underShift)
      continue
    if tok == "%tid.x" then
      if underShift then tidXWarp := true
      continue
    if (parseIntConst? tok).isSome || tok == "%laneid" then continue
    for dPc in reachingDefs allDefs cfg tok atPc do
      if visitedStates.contains (dPc, underShift) then continue
      visitedStates := visitedStates.insert (dPc, underShift)
      let d := k.insts[dPc]!
      let dop := d.opcode
      let bop := fastBeforeDot dop
      if bop == "mov" || bop == "cvt" || bop == "cvta" || bop == "selp" ||
         bop == "mad" || bop == "bfe" || bop == "bfi" || bop == "lop3" || bop == "shf" ||
         isDefaultPrmt dop ||
         (ptxBinOpOf? dop).isSome || (ptxUnOpOf? dop).isSome || (ptxShflModeOf? dop).isSome then
        let lim := if bop == "selp" then min 2 d.srcs.size
                   else if bop == "lop3" then min 3 d.srcs.size
                   else if bop == "shf" then min 2 d.srcs.size
                   else if (ptxShflModeOf? dop).isSome then min 2 d.srcs.size
                   else if isDefaultPrmt dop then min 3 d.srcs.size
                   else d.srcs.size
        -- Detect warp-ID extraction from `%tid.x` (`shr.u32 %r, %tid.x, 3/4/5`, `div`, `bfe` of bits ≥ 5),
        -- resetting `underShift` if `%tid.x` was masked down to lane bits (`and _, 31` or `rem _, 32`).
        let childShift : Bool :=
          if bop == "shr" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some sh => if sh ≥ 1 then true else underShift
            | none => true
          else if bop == "div" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some dv => if dv ≥ 2 then true else underShift
            | none => true
          else if bop == "bfe" && d.srcs.size ≥ 3 then
            match parseIntConst? (trimS d.srcs[1]!), parseIntConst? (trimS d.srcs[2]!) with
            | some pos, some len => if pos + len > 5 then true else underShift
            | _, _ => true
          else if bop == "and" && d.srcs.size ≥ 2 then
            let m0 := parseIntConst? (trimS d.srcs[0]!)
            let m1 := parseIntConst? (trimS d.srcs[1]!)
            match m0, m1 with
            | some m, _ => if m ≥ 0 && m ≤ 31 then false else underShift
            | _, some m => if m ≥ 0 && m ≤ 31 then false else underShift
            | _, _ => underShift
          else if bop == "rem" && d.srcs.size ≥ 2 then
            match parseIntConst? (trimS d.srcs[1]!) with
            | some m => if m > 0 && m ≤ 32 then false else underShift
            | none => underShift
          else underShift
        for si in [0:lim] do
          let sShift := if (bop == "shr" || bop == "div" || bop == "bfe") && si > 0 then underShift else childShift
          work := work.push (d.srcs[si]!, dPc, sShift)
  return (if !sawExtern && !ambiguous then foundSym? else none, multiWarp, tidXWarp)

/-- Resolved state space for a generic-space PTX memory instruction (`ld.*`/`st.*`/`atom.*`/`red.*`). -/
inductive GenericSpace where
  | shared
  | nonShared
  | unresolved
  deriving Repr, BEq, DecidableEq

/-- Recognize per-lane `cp.async.{ca,cg}.shared*` copies (excluding bulk/commit/wait/mbarrier). -/
def isCpAsyncSmem (op : String) : Bool :=
  (op.startsWith "cp.async.ca.shared" || op.startsWith "cp.async.cg.shared") &&
  !(op.startsWith "cp.async.bulk") &&
  !(op.startsWith "cp.async.commit") &&
  !(op.startsWith "cp.async.wait") &&
  !(op.startsWith "cp.async.mbarrier")

private def cpAsyncAccessInfo (op : String) (srcs : Array String) : (Nat × AccessWidth) :=
  let fallback := if op.startsWith "cp.async.cg.shared" then 16 else 4
  let sz := match srcs[2]? with
    | some tok => (parseNatHexDec? tok).getD fallback
    | none     => fallback
  if sz == 16 then (16, .b128)
  else if sz == 8 then (8, .b64)
  else (4, .b32)

/-- True for generic-space `ld.*`/`st.*`/`atom.*`/`red.*` without an explicit state-space qualifier. -/
def isGenericMemOp (op : String) : Bool :=
  (op.startsWith "ld." || op.startsWith "st." ||
   op.startsWith "atom." || op.startsWith "red.") &&
  !(hasSub op ".shared" || hasSub op ".global" || hasSub op ".param" ||
    hasSub op ".local" || hasSub op ".const" || hasSub op ".tensor" ||
    hasSub op ".ldu" || op.startsWith "ldmatrix" || op.startsWith "stmatrix" ||
    op.startsWith "st.bulk" || op.startsWith "st.async")

private def isExplicitSmemLoad (op : String) : Bool :=
  op.startsWith "ld.shared" || op.startsWith "ld.volatile.shared" ||
  (op.startsWith "ld." && hasSub op ".shared") || op.startsWith "ldmatrix"

private def isExplicitSmemStore (op : String) : Bool :=
  op.startsWith "st.shared" || op.startsWith "st.volatile.shared" ||
  (op.startsWith "st." && hasSub op ".shared" && !op.startsWith "st.bulk" && !op.startsWith "st.async") ||
  op.startsWith "stmatrix"

private def isExplicitSmemAtomic (op : String) : Bool :=
  (op.startsWith "atom." || op.startsWith "red.") && hasSub op ".shared"

/-- Bounded backward BFS from a generic memory instruction's address operand to classify
    whether it aliases `.shared` (`cvta.shared` / `cvta.to.shared` / `.shared` symbol),
    a non-shared space (`cvta.global` / `cvta.local` / `cvta.const` / `cvta.param` / `ld.param`),
    or remains `.unresolved`. -/
def classifyGenericAddrSpace (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (instIdx : Nat) : GenericSpace := Id.run do
  if instIdx ≥ k.insts.size then return .unresolved
  let ins0 := k.insts[instIdx]!
  if ins0.srcs.isEmpty then return .unresolved
  let (reg0, _) := parseAddrBracket ins0.srcs[0]!
  let mut work : Array (String × Nat) := #[(reg0, instIdx)]
  let mut head : Nat := 0
  let mut visitedPcs : Std.HashSet Nat := {}
  let mut sawShared := false
  let mut sawNonShared := false
  let mut steps := 0
  while head < work.size && steps < 64 do
    steps := steps + 1
    let (tokRaw, atPc) := work[head]!
    head := head + 1
    let tok := trimS tokRaw
    if tok.isEmpty then continue
    let (baseTok, _) := parseAddrBracket tok
    if k.smemDecls.contains tok || k.smemDecls.contains baseTok then
      sawShared := true
      continue
    if tok.startsWith "[" && tok.endsWith "]" then
      work := work.push (baseTok, atPc)
      continue
    if (parseIntConst? tok).isSome || tok == "%tid.x" || tok == "%laneid" ||
       tok == "%warpid" || tok == "%tid.y" || tok == "%tid.z" ||
       tok == "%ntid.x" || tok == "%ntid.y" || tok == "%ntid.z" ||
       tok.startsWith "%ctaid" || tok.startsWith "%nctaid" then
      continue
    for dPc in reachingDefs allDefs cfg tok atPc do
      if visitedPcs.contains dPc then continue
      visitedPcs := visitedPcs.insert dPc
      let d := k.insts[dPc]!
      let dop := d.opcode
      if dop.startsWith "cvta.to.shared" || dop.startsWith "cvta.shared" then
        sawShared := true
        continue
      if dop.startsWith "cvta.global" || dop.startsWith "cvta.to.global" ||
         dop.startsWith "cvta.local" || dop.startsWith "cvta.to.local" ||
         dop.startsWith "cvta.const" || dop.startsWith "cvta.to.const" ||
         dop.startsWith "cvta.param" || dop.startsWith "cvta.to.param" ||
         dop.startsWith "ld.param" then
        sawNonShared := true
        continue
      let bop := fastBeforeDot dop
      if bop == "mov" || bop == "cvt" || bop == "cvta" || bop == "selp" ||
         bop == "mad" || bop == "bfe" || bop == "bfi" || bop == "lop3" || bop == "shf" ||
         isDefaultPrmt dop ||
         (ptxBinOpOf? dop).isSome || (ptxUnOpOf? dop).isSome || (ptxShflModeOf? dop).isSome then
        let lim := if bop == "selp" then min 2 d.srcs.size
                   else if bop == "lop3" then min 3 d.srcs.size
                   else if bop == "shf" then min 2 d.srcs.size
                   else if (ptxShflModeOf? dop).isSome then min 1 d.srcs.size
                   else if isDefaultPrmt dop then min 2 d.srcs.size
                   else d.srcs.size
        for si in [0:lim] do
          work := work.push (d.srcs[si]!, dPc)
  if sawShared && !sawNonShared then return .shared
  else if sawNonShared && !sawShared then return .nonShared
  else return .unresolved

private def loopTripBoundForSlot? (cfg : PtxCfg) (loopIvs : Std.HashMap String PtxLoopIvInfo)
    (atPc slotIdx : Nat) : Option Nat := Id.run do
  let order := enclosingLoopHeaders cfg atPc
  if slotIdx ≥ order.size then return none
  let targetHdr := order[slotIdx]!
  let mut best? : Option Nat := none
  for (_, info) in loopIvs.toList do
    if info.hdrBb == targetHdr then
      if let some tb := info.tripBound then
        best? := some (match best? with | some b => min b tb | none => tb)
  return best?

/-! ### 5. Active-Lane Predicate Mask Analyzer (`@%p`, `elect.sync`, `setp`, skip `bra`) -/

private def popcount32 (m : Nat) : Nat := Id.run do
  let mut c := 0
  for i in [0:32] do
    if m.testBit i then c := c + 1
  return c

private partial def sliceLocalVal32 (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (defPc : Nat) (tok0 : String)
    (constArgs : List (String × Nat) := []) (depth : Nat := 0)
    (warpIdx : Nat := 0) : Option (Array UInt32) := Id.run do
  if depth > 24 then return none
  let t := trimS tok0
  if let some cv := lookupConstArg? constArgs t then
    return some (Array.replicate 32 (UInt32.ofNat (cv % 0x100000000)))
  if let some iv := parseIntConst? t then
    let u := UInt32.ofNat ((iv % (0x100000000 : Int)).toNat)
    return some (Array.replicate 32 u)
  if t == "%tid.x" then
    return some ((Array.range 32).map fun l => UInt32.ofNat (warpIdx * 32 + l))
  if t == "%laneid" then
    return some ((Array.range 32).map UInt32.ofNat)
  if t == "%warpid" then
    return some (Array.replicate 32 (UInt32.ofNat warpIdx))
  if t == "%tid.y" || t == "%tid.z" then
    return some (Array.replicate 32 0)
  -- Reject loop-carried registers (defined both before and at/after `defPc` inside a loop)
  let candsAll := allDefs.getD t #[]
  if defPc < cfg.loopPcs.size && cfg.loopPcs[defPc]! &&
     candsAll.any (fun pc2 => pc2 ≥ defPc && pc2 < cfg.loopPcs.size && cfg.loopPcs[pc2]!) then
    return none
  let rdefs := reachingDefs allDefs cfg t defPc
  if rdefs.size != 1 then return none
  let dPc := rdefs[0]!
  let si := k.insts[dPc]!
  if si.isLabel then return none
  let dop := si.opcode
  let bop := fastBeforeDot dop
  let ev (x : String) := sliceLocalVal32 k cfg allDefs dPc x constArgs (depth + 1) warpIdx
  if let some sd0 := si.dst then
    if sd0.contains '|' then
      let parts := sd0.splitOn "|"
      let primary := match parts with | h :: _ => trimS h | [] => ""
      if primary == t then
        if let some mode := ptxShflModeOf? dop then
          if si.srcs.size ≥ 2 then
            let clampOpt :=
              if si.srcs.size ≥ 3 then ev si.srcs[2]!
              else some (Array.replicate 32 (UInt32.ofNat 0x1f))
            match ev si.srcs[0]!, ev si.srcs[1]!, clampOpt with
            | some vsrc, some voff, some vcl =>
                return some ((Array.range 32).map (fun i =>
                  let srcL := evalPtxShflLane mode i voff[i]!.toNat vcl[i]!.toNat
                  vsrc[srcL % 32]!))
            | _, _, _ => return none
      return none
  if dop.startsWith "ld.param" && si.srcs.size > 0 then
    let pname := (parseAddrBracket si.srcs[0]!).1
    match constArgs.find? (fun (nm, _) => nm == pname || hasSub pname nm) with
    | some (_, cv) => return some (Array.replicate 32 (UInt32.ofNat (cv % 0x100000000)))
    | none => return none
  else if bop == "mov" && si.srcs.size > 0 then
    match si.dst.bind parsePtxRegTuple? with
    | some dstElems =>
        match findStrIdx dstElems t, ev si.srcs[0]! with
        | some 0, some va =>
            if dop.endsWith "32" && dstElems.size == 2 then
              return some (va.map (evalPtxUnOp .zext16))
            else return some va
        | some 1, some va =>
            if dop.endsWith "32" && dstElems.size == 2 then
              return some (va.map (fun x => evalPtxBinOp .shr x 16))
            else return none
        | _, _ => return none
    | none =>
        match parsePtxRegTuple? si.srcs[0]! with
        | some srcElems =>
            if srcElems.size == 2 && dop.endsWith "32" then
              match ev srcElems[0]!, ev srcElems[1]! with
              | some vlo, some vhi =>
                  return some ((Array.range 32).map fun i =>
                    evalPtxUnOp .zext16 vlo[i]! ||| (evalPtxUnOp .zext16 vhi[i]! <<< 16))
              | _, _ => return none
            else return none
        | none => return ev si.srcs[0]!
  else if bop == "cvt" && si.srcs.size > 0 then
    if isFloatCvt dop then return none
    match ev si.srcs[0]! with
    | some va =>
        match ptxCvtUnOp? dop with
        | some uOp => return some (va.map (evalPtxUnOp uOp))
        | none => return some va
    | none => return none
  else if let some bOp := ptxBinOpOf? dop then
    if si.srcs.size ≥ 2 then
      match ev si.srcs[0]!, ev si.srcs[1]! with
      | some va, some vb =>
          let okDiv := (bOp != .div && bOp != .rem) || vb.all (fun x => x != 0)
          if okDiv then
            return some ((Array.range 32).map (fun i => evalPtxBinOp bOp va[i]! vb[i]!))
          else return none
      | _, _ => return none
    else return none
  else if bop == "mad" && si.srcs.size ≥ 3 then
    match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
    | some va, some vb, some vc =>
        let mulOp : PtxBinOp :=
          if dop.startsWith "mad.wide.s16" then .mulWideS16
          else if dop.startsWith "mad.wide.u16" then .mulWideU16
          else if dop.startsWith "mad.hi.s" then .mulHiS
          else if dop.startsWith "mad.hi." then .mulHiU
          else .mul
        return some ((Array.range 32).map (fun i => evalPtxBinOp mulOp va[i]! vb[i]! + vc[i]!))
    | _, _, _ => return none
  else if let some uOp := ptxUnOpOf? dop then
    if si.srcs.size ≥ 1 then
      match ev si.srcs[0]! with
      | some va => return some ((Array.range 32).map (fun i => evalPtxUnOp uOp va[i]!))
      | none => return none
    else return none
  else if isDefaultPrmt dop && si.srcs.size ≥ 3 then
    match ev si.srcs[0]!, ev si.srcs[1]!, ev si.srcs[2]! with
    | some va, some vb, some vs =>
        return some ((Array.range 32).map (fun i => evalPtxPrmt va[i]! vb[i]! vs[i]!))
    | _, _, _ => return none
  else if let some mode := ptxShflModeOf? dop then
    if si.srcs.size ≥ 2 then
      let clampOpt :=
        if si.srcs.size ≥ 3 then ev si.srcs[2]!
        else some (Array.replicate 32 (UInt32.ofNat 0x1f))
      match ev si.srcs[0]!, ev si.srcs[1]!, clampOpt with
      | some vsrc, some voff, some vcl =>
          return some ((Array.range 32).map (fun i =>
            let srcL := evalPtxShflLane mode i voff[i]!.toNat vcl[i]!.toNat
            vsrc[srcL % 32]!))
      | _, _, _ => return none
    else return none
  return none

private partial def evalPtxPredMask (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (predReg : String) (beforePc : Nat)
    (depth : Nat := 0) (constArgs : List (String × Nat) := [])
    (warpIdx : Nat := 0) : Option Nat := Id.run do
  if depth > 12 then return none
  let preg := trimS predReg
  let candsAll := allDefs.getD preg #[]
  if beforePc < cfg.loopPcs.size && cfg.loopPcs[beforePc]! &&
     candsAll.any (fun pc2 => pc2 ≥ beforePc && pc2 < cfg.loopPcs.size && cfg.loopPcs[pc2]!) then
    return none
  let rdefs := reachingDefs allDefs cfg preg beforePc
  if rdefs.size != 1 then return none
  let dPc := rdefs[0]!
  let ins := k.insts[dPc]!
  let mut defNegDual := false
  if let some dRaw := ins.dst then
    let d := trimS dRaw
    if d.contains '|' then
      match d.splitOn "|" with
      | _ :: d1 :: _ =>
          if ins.opcode.startsWith "setp." && trimS d1 == preg then
            defNegDual := true
      | _ => pure ()
  let op := ins.opcode
  if op.startsWith "elect." then return some 1
  if op.startsWith "mov.pred" && ins.srcs.size > 0 then
    let s0 := trimS ins.srcs[0]!
    if s0 == "1" || s0 == "true" then return some fullWarpMask32
    if s0 == "0" || s0 == "false" then return some 0
    return evalPtxPredMask k cfg allDefs s0 dPc (depth + 1) constArgs warpIdx
  if op.startsWith "not.pred" && ins.srcs.size > 0 then
    return (evalPtxPredMask k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx).map (fun m => fullWarpMask32 ^^^ (m &&& fullWarpMask32))
  if (op.startsWith "and.pred" || op.startsWith "or.pred" || op.startsWith "xor.pred") && ins.srcs.size ≥ 2 then
    let m0? := evalPtxPredMask k cfg allDefs ins.srcs[0]! dPc (depth + 1) constArgs warpIdx
    let m1? := evalPtxPredMask k cfg allDefs ins.srcs[1]! dPc (depth + 1) constArgs warpIdx
    match m0?, m1? with
    | some m0, some m1 =>
        if op.startsWith "and." then return some (m0 &&& m1)
        if op.startsWith "or." then return some (m0 ||| m1)
        return some (m0 ^^^ m1)
    | some m0, none =>
        if op.startsWith "and." && popcount32 m0 ≤ 1 then return some m0 else return none
    | none, some m1 =>
        if op.startsWith "and." && popcount32 m1 ≤ 1 then return some m1 else return none
    | none, none => return none
  if op.startsWith "setp." && ins.srcs.size ≥ 2 then
    let parts := op.splitOn "."
    let cmpS := parts[1]?.getD ""
    let tyS := parts.getLast?.getD "u32"
    let signed := tyS.startsWith "s"
    let cmpOpt? : Option PtxCmpOp := match cmpS with
      | "eq" => some .eq | "ne" => some .ne
      | "lt" | "lo" => some .lt | "le" | "ls" => some .le
      | "gt" | "hi" => some .gt | "ge" | "hs" => some .ge
      | _ => none
    let some cmpOp := cmpOpt? | return none
    let some va := sliceLocalVal32 k cfg allDefs dPc ins.srcs[0]! constArgs 0 warpIdx | return none
    let some vb := sliceLocalVal32 k cfg allDefs dPc ins.srcs[1]! constArgs 0 warpIdx | return none
    let mut mask : Nat := 0
    for i in [0:32] do
      if evalPtxCmpLane cmpOp signed va[i]! vb[i]! then
        mask := mask ||| (1 <<< i)
    if defNegDual then mask := fullWarpMask32 ^^^ (mask &&& fullWarpMask32)
    return some mask
  return none

private def bbDominates (bbIdom : Array Int) (a b : Nat) : Bool := Id.run do
  if a == b then return true
  if b ≥ bbIdom.size then return false
  let mut cur := b
  let mut steps := 0
  while cur != 0 && steps < bbIdom.size do
    steps := steps + 1
    let id := bbIdom[cur]!
    if id < 0 then return false
    let next := id.toNat
    if next == a then return true
    if next == cur then return false
    cur := next
  return a == 0

private def computePtxBbMask (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (bbStart : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : Nat := Id.run do
  let mut mask := fullWarpMask32
  if bbStart < cfg.blocks.size && cfg.bbIdom.size == cfg.blocks.size then
    let mut c := bbStart
    let mut steps := 0
    while c != 0 && c < cfg.blocks.size && steps < 256 do
      steps := steps + 1
      let id := cfg.bbIdom[c]!
      if id < 0 then break
      let p := id.toNat
      if p == c || p ≥ cfg.blocks.size then break
      let cBb := cfg.blocks[c]!
      let uniqueExternalFromP :=
        !cBb.preds.isEmpty &&
        cBb.preds.all (fun q => q == p || bbDominates cfg.bbIdom c q)
      if uniqueExternalFromP then
        let pBb := cfg.blocks[p]!
        if pBb.startPc < pBb.endPc then
          let brPc := pBb.endPc - 1
          let bi := k.insts[brPc]!
          if bi.opcode.startsWith "bra" && bi.pred.isSome && bi.srcs.size > 0 then
            if let some tgtPc := resolvePtxLabel? k brPc (trimS bi.srcs[0]!) then
              if tgtPc < cfg.pcToBb.size then
                let tgtBb := cfg.pcToBb[tgtPc]!
                let fallBb := p + 1
                if tgtBb != fallBb && (c == fallBb || c == tgtBb) then
                  let pr := trimS bi.pred.get!
                  let neg := pr.startsWith "@!"
                  let preg := if neg then fastSlice pr 2 pr.utf8ByteSize else fastSlice pr 1 pr.utf8ByteSize
                  if let some pm := evalPtxPredMask k cfg allDefs preg brPc 0 constArgs warpIdx then
                    let taken := if neg then fullWarpMask32 ^^^ (pm &&& fullWarpMask32) else pm
                    let edgeMask := if c == tgtBb then taken else fullWarpMask32 ^^^ (taken &&& fullWarpMask32)
                    mask := mask &&& edgeMask
                    if mask == 0 then return 0
      c := p
  return mask

private def computePtxActiveMaskCached (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat))
    (bbCache : Std.HashMap (Nat × Nat) Nat) (pcI : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) :
    Nat × Std.HashMap (Nat × Nat) Nat := Id.run do
  let mut cache := bbCache
  let bb := if pcI < cfg.pcToBb.size then cfg.pcToBb[pcI]! else 0
  let bbMask ← match cache[(bb, warpIdx)]? with
    | some m => pure m
    | none =>
        let m := computePtxBbMask k cfg allDefs bb constArgs warpIdx
        cache := cache.insert (bb, warpIdx) m
        pure m
  let mut mask := bbMask
  if mask != 0 then
    let ins := k.insts[pcI]!
    if let some p0 := ins.pred then
      let p := trimS p0
      let neg := p.startsWith "@!"
      let preg := if neg then fastSlice p 2 p.utf8ByteSize else fastSlice p 1 p.utf8ByteSize
      if let some pm := evalPtxPredMask k cfg allDefs preg pcI 0 constArgs warpIdx then
        mask := mask &&& (if neg then fullWarpMask32 ^^^ (pm &&& fullWarpMask32) else pm)
  return (mask, cache)

private def computePtxActiveMask (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (pcI : Nat)
    (constArgs : List (String × Nat) := []) (warpIdx : Nat := 0) : Nat :=
  (computePtxActiveMaskCached k cfg allDefs {} pcI constArgs warpIdx).1

/-- True when `pcI` is guarded by an `@p` instruction predicate or a dominating conditional
    branch `@p bra` whose lane mask could not be statically narrowed below `fullWarpMask32`. -/
private def hasUnresolvedPtxGuard (k : ParsedPtxKernel) (cfg : PtxCfg)
    (pcI : Nat) (activeMask : Nat) : Bool := Id.run do
  if activeMask != fullWarpMask32 then return false
  let ins := k.insts[pcI]!
  if ins.pred.isSome then return true
  if pcI < cfg.pcToBb.size && cfg.bbIdom.size == cfg.blocks.size then
    let mut c := cfg.pcToBb[pcI]!
    let mut steps := 0
    while c != 0 && c < cfg.blocks.size && steps < 256 do
      steps := steps + 1
      let id := cfg.bbIdom[c]!
      if id < 0 then break
      let p := id.toNat
      if p == c || p ≥ cfg.blocks.size then break
      let cBb := cfg.blocks[c]!
      let uniqueExternalFromP :=
        !cBb.preds.isEmpty &&
        cBb.preds.all (fun q => q == p || bbDominates cfg.bbIdom c q)
      if uniqueExternalFromP then
        let pBb := cfg.blocks[p]!
        if pBb.startPc < pBb.endPc then
          let brPc := pBb.endPc - 1
          let bi := k.insts[brPc]!
          if bi.opcode.startsWith "bra" && bi.pred.isSome && bi.srcs.size > 0 then
            if let some tgtPc := resolvePtxLabel? k brPc (trimS bi.srcs[0]!) then
              if tgtPc < cfg.pcToBb.size then
                let tgtBb := cfg.pcToBb[tgtPc]!
                let fallBb := p + 1
                if tgtBb != fallBb && (c == fallBb || c == tgtBb) then
                  return true
      c := p
  return false

/-! ### 6. Blackwell SM100 `tcgen05` TMEM Auditor & Whole-Module PTX Auditor -/

private def parseTmemShape? (op : String) : Option TmemShape :=
  if hasSub op ".16x128b." then some .dp16x128b
  else if hasSub op ".16x256b." then some .dp16x256b
  else if hasSub op ".32x32b." then some .dp32x32b
  else if hasSub op ".16x64b." then some .dp16x64b
  else if hasSub op ".16x32bx2." then some .dp16x32bx2
  else none

private def parseTmemMult? (op : String) : Option Nat := Id.run do
  for tok in op.splitOn "." do
    if tok.startsWith "x" then
      if let some n := (tok.drop 1).toString.toNat? then
        return some n
  return none

private def parseTmemCpCols? (op : String) : Option Nat :=
  if hasSub op ".128x256b" || hasSub op ".4x256b" then some 8
  else if hasSub op ".128x128b" || hasSub op ".32x128b" || hasSub op ".64x128b" then some 4
  else none

structure PtxSiteResult where
  pc                    : Nat
  opcode                : String
  accessBytes           : Nat
  isStore               : Bool
  maxWay                : Nat
  bankConflictFree      : Bool
  activeMask            : Nat
  activeLanes           : Nat
  inLoop                : Bool
  hasLoopIv             : Bool
  universalLoopIv       : Bool := false
  affineKStride?        : Option Nat := none
  sampleAddrs           : Array Nat := #[]
  accessWidth           : AccessWidth := .b32
  affineK2Stride?       : Option Nat := none
  affineStageStride?    : Option (Nat × Nat) := none
  ivStrides             : List Nat := []
  stageMod              : Option Nat := none
  boundsOk              : Bool := true
  boundsViolationMaxEnd : Option Nat := none
  allocBytes            : Option Nat := none
  uninitRead            : Bool := false
  misaligned            : Bool := false
  writeRace             : Bool := false
  sourceFile            : Option String := none
  sourceLine            : Option Nat := none
  loopDepth             : Nat := 0
  excessWavefronts      : Nat := 0
  impactTier            : String := "clean"
  priorityScore         : Nat := 0
  hasAlignedBase        : Bool := false
  certExpr?             : Option SymPtxExpr := none
  kind                  : AccessKind := .load
  ptxasFusedWidth?      : Option AccessWidth := none
  ptxasFusedMaxWay?     : Option Nat := none
  deriving Repr

instance : Inhabited PtxSiteResult where
  default := {
    pc := 0, opcode := "", accessBytes := 4, isStore := false,
    maxWay := 1, bankConflictFree := true, activeMask := 0,
    activeLanes := 0, inLoop := false, hasLoopIv := false
  }

/-- Total shared-memory wavefronts for one warp execution of this site (`base phases + excess conflict wavefronts`). -/
def PtxSiteResult.totalWavefronts (s : PtxSiteResult) : Nat :=
  s.accessWidth.numPhases + s.excessWavefronts

/-- Effective vector width after accounting for `ptxas` contiguous scalar fusion (`LDS.64`/`STS.128`). -/
def PtxSiteResult.effectiveWidth (s : PtxSiteResult) : AccessWidth :=
  s.ptxasFusedWidth?.getD s.accessWidth

private theorem foldl_max_ge_init {α : Type} (f : α → Nat) (xs : List α) :
    ∀ (m ex : Nat),
      m ≤ (xs.foldl (fun acc x => (max acc.1 (f x), acc.2 + (f x - 1))) (m, ex)).1 := by
  induction xs with
  | nil => intro m _; exact Nat.le_refl m
  | cons x xs ih =>
      intro m ex
      simp only [List.foldl]
      exact Nat.le_trans (Nat.le_max_left m (f x)) (ih (max m (f x)) (ex + (f x - 1)))

private theorem foldl_max_one_implies_excess_zero {α : Type} (f : α → Nat) (xs : List α) :
    ∀ (m ex : Nat), m ≥ 1 →
      (xs.foldl (fun acc x => (max acc.1 (f x), acc.2 + (f x - 1))) (m, ex)).1 = 1 →
      ex = 0 →
      (xs.foldl (fun acc x => (max acc.1 (f x), acc.2 + (f x - 1))) (m, ex)).2 = 0 := by
  induction xs with
  | nil => intro _ _ _ _ hex; exact hex
  | cons x xs ih =>
      intro m ex hm h1 hex
      simp only [List.foldl] at h1 ⊢
      have hge := foldl_max_ge_init f xs (max m (f x)) (ex + (f x - 1))
      have hmax_le : max m (f x) ≤ 1 := by omega
      have hfx : f x - 1 = 0 := by omega
      exact ih (max m (f x)) (ex + (f x - 1)) (by omega) h1 (by omega)

/-- **Optimal Wavefront Theorem (`fastMaskedBankStats_bcf_excess_zero`):**
    Whenever a site is verified bank-conflict-free (`(fastMaskedBankStats kind w mask addr).1 = true`),
    its excess conflict wavefronts are zero and total wavefronts equal the hardware minimum `w.numPhases`. -/
theorem fastMaskedBankStats_bcf_excess_zero (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (addr : Fin 32 → Nat)
    (h : (fastMaskedBankStats kind w mask addr).1 = true) :
    (fastMaskedBankStats kind w mask addr).2.2 = 0 := by
  unfold fastMaskedBankStats at h ⊢
  dsimp only at h ⊢
  have h1 : (List.foldl (fun acc (p : Fin w.numPhases) =>
      let pmw := match kind with
        | .load | .store => phaseLoadMaxWay 32 (warpPhaseEntries w mask addr p)
        | .atomic        => phaseStoreMaxWay 32 ((warpPhaseEntries w mask addr p).map Prod.fst)
      (max acc.1 pmw, acc.2 + (pmw - 1))) (1, 0) (List.finRange w.numPhases)).1 = 1 :=
    beq_iff_eq.mp h
  exact foldl_max_one_implies_excess_zero
    (fun (p : Fin w.numPhases) =>
      match kind with
      | .load | .store => phaseLoadMaxWay 32 (warpPhaseEntries w mask addr p)
      | .atomic        => phaseStoreMaxWay 32 ((warpPhaseEntries w mask addr p).map Prod.fst))
    (List.finRange w.numPhases) 1 0 (Nat.le_refl 1) h1 rfl

structure PtxGlobalSiteResult where
  pc                 : Nat
  opcode             : String
  accessBytes        : Nat
  isStore            : Bool
  distinctSectors32  : Nat
  idealSectors32     : Nat
  coalesced          : Bool
  inLoop             : Bool := false
  sourceFile         : Option String := none
  sourceLine         : Option Nat := none
  deriving Repr

/-! ### Formal Hopper `wgmma.mma_async` 64-Bit Matrix Descriptor Model & Known-Bits Slicer -/

/-- Reserved bits mask in NVIDIA Hopper `GmmaDescriptor` (`mma_sm90_desc.hpp:108-126`):
    bits `[15:14]`, `[31:30]`, `[48:46]`, and `[61:52]` MUST be zero. -/
def wgmmaReservedMask64 : UInt64 := 0x3FF1C000C000C000

/-- Exact Hopper `SM90::GMMA::LayoutType` decoding (`bits [63:62]`):
    `0 = INTERLEAVE`, `1 = B128`, `2 = B64`, `3 = B32`. -/
def decodeWgmmaLayoutType (lt : Nat) : TmaSwizzleMode :=
  match lt with
  | 0 => .disable
  | 1 => .b128_16B
  | 2 => .b64
  | 3 => .b32
  | _ => .disable

def wgmmaSwizzleModeName : TmaSwizzleMode → String
  | .disable  => "INTERLEAVE"
  | .b32      => "SWIZZLE_32B"
  | .b64      => "SWIZZLE_64B"
  | .b128_16B => "SWIZZLE_128B"
  | .b128_32B => "SWIZZLE_128B_32B"
  | .b128_64B => "SWIZZLE_128B_64B"

/-- Decoded fields of a 64-bit Hopper `wgmma` shared-memory matrix descriptor. -/
structure DecodedWgmmaDesc where
  raw64            : UInt64
  startAddrBytes   : Nat
  lboBytes         : Nat
  sboBytes         : Nat
  baseOffset       : Nat
  layoutTypeRaw    : Nat
  swizzleMode      : TmaSwizzleMode
  reservedBitsZero : Bool
  deriving Repr, BEq, DecidableEq

/-- Decode a 64-bit Hopper `GmmaDescriptor` word per `cute/arch/mma_sm90_desc.hpp`. -/
def decodeWgmmaDesc64 (raw : UInt64) : DecodedWgmmaDesc :=
  let startAddr := ((raw &&& 0x3FFF).toNat) <<< 4
  let lbo       := (((raw >>> 16) &&& 0x3FFF).toNat) <<< 4
  let sbo       := (((raw >>> 32) &&& 0x3FFF).toNat) <<< 4
  let baseOff   := ((raw >>> 49) &&& 0x7).toNat
  let ltRaw     := ((raw >>> 62) &&& 0x3).toNat
  {
    raw64            := raw
    startAddrBytes   := startAddr
    lboBytes         := lbo
    sboBytes         := sbo
    baseOffset       := baseOff
    layoutTypeRaw    := ltRaw
    swizzleMode      := decodeWgmmaLayoutType ltRaw
    reservedBitsZero := (raw &&& wgmmaReservedMask64) == 0
  }

/-- Hopper PTX ISA §9.7.14.5.15 `base_offset` bound per swizzle mode:
    `INTERLEAVE` / `B32` require `base_offset = 0`; `B64` requires `< 4`; `B128` requires `< 8`. -/
def validWgmmaBaseOffset (mode : TmaSwizzleMode) (bo : Nat) : Prop :=
  match mode with
  | .disable  => bo = 0
  | .b32      => bo = 0
  | .b64      => bo < 4
  | .b128_16B => bo < 8
  | _         => False

instance instDecidableValidWgmmaBaseOffset (mode : TmaSwizzleMode) (bo : Nat) :
    Decidable (validWgmmaBaseOffset mode bo) := by
  cases mode <;> unfold validWgmmaBaseOffset <;> infer_instance

/-- Formal Hopper `wgmma` matrix descriptor legality predicate linking PTX 64-bit descriptor
    fields directly to `TileCert.Hardware.DescriptorModel`. -/
def ValidWgmmaDesc (arch : GpuArch) (d : DecodedWgmmaDesc) : Prop :=
  arch.supportsWgmma = true ∧
  (tmaSwizzleOfMode d.swizzleMode).Valid ∧
  ValidTmaModeForArch arch d.swizzleMode ∧
  d.reservedBitsZero = true ∧
  0 < d.sboBytes ∧
  d.startAddrBytes % 16 = 0 ∧
  d.lboBytes % 16 = 0 ∧
  d.sboBytes % 16 = 0 ∧
  validWgmmaBaseOffset d.swizzleMode d.baseOffset

/-- Executable Hopper `wgmma` 64-bit matrix descriptor checker. -/
def checkWgmmaDesc64 (arch : GpuArch) (raw : UInt64) : Except String DecodedWgmmaDesc :=
  let d := decodeWgmmaDesc64 raw
  if !arch.supportsWgmma then
    .error s!"wgmma descriptor unsupported on {repr arch} (requires Hopper sm_90a)"
  else if !d.reservedBitsZero then
    .error s!"wgmma descriptor has non-zero reserved bits (raw={raw.toNat}, mask={wgmmaReservedMask64.toNat})"
  else if d.sboBytes == 0 then
    .error "wgmma descriptor has stride_byte_offset (SBO) = 0 (must be > 0)"
  else if !decide (validWgmmaBaseOffset d.swizzleMode d.baseOffset) then
    .error s!"wgmma descriptor base_offset={d.baseOffset} invalid for {wgmmaSwizzleModeName d.swizzleMode}"
  else if !decide (ValidTmaModeForArch arch d.swizzleMode) then
    .error s!"wgmma descriptor swizzle mode {wgmmaSwizzleModeName d.swizzleMode} unsupported on {repr arch}"
  else
    .ok d

private theorem decodeWgmmaLayoutType_valid (lt : Nat) :
    (tmaSwizzleOfMode (decodeWgmmaLayoutType lt)).Valid := by
  unfold decodeWgmmaLayoutType
  split <;> exact tmaSwizzleOfMode_valid _

private theorem shiftLeft4_mod16 (n : Nat) : (n <<< 4) % 16 = 0 := by
  rw [Nat.shiftLeft_eq]
  change (n * 16) % 16 = 0
  exact Nat.mul_mod_left n 16

/-- **Soundness Theorem (`checkWgmmaDesc64_sound`):**
    If `checkWgmmaDesc64 arch raw = .ok d`, then every Hopper hardware descriptor invariant
    (`arch.supportsWgmma`, valid involutive byte-space `Swizzle`, `ValidTmaModeForArch`,
    zero reserved bits, positive 16B-aligned `SBO`, 16B-aligned `start_addr`/`LBO`, and valid
    `base_offset`) holds formally. -/
theorem checkWgmmaDesc64_sound (arch : GpuArch) (raw : UInt64) (d : DecodedWgmmaDesc)
    (h : checkWgmmaDesc64 arch raw = .ok d) :
    ValidWgmmaDesc arch d := by
  unfold checkWgmmaDesc64 at h
  dsimp only at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  rename_i hArch hRes hSbo hBo hMode
  cases h
  have hArchT : arch.supportsWgmma = true := by
    cases hb : arch.supportsWgmma
    · simp [hb] at hArch
    · rfl
  have hResT : (decodeWgmmaDesc64 raw).reservedBitsZero = true := by
    cases hb : (decodeWgmmaDesc64 raw).reservedBitsZero
    · simp [hb] at hRes
    · rfl
  have hSboPos : 0 < (decodeWgmmaDesc64 raw).sboBytes := by
    have hNe : (decodeWgmmaDesc64 raw).sboBytes ≠ 0 := by
      intro hz
      simp [hz] at hSbo
    omega
  have hBoV : validWgmmaBaseOffset (decodeWgmmaDesc64 raw).swizzleMode (decodeWgmmaDesc64 raw).baseOffset := by
    cases hd : decide (validWgmmaBaseOffset (decodeWgmmaDesc64 raw).swizzleMode (decodeWgmmaDesc64 raw).baseOffset)
    · simp [hd] at hBo
    · exact of_decide_eq_true hd
  have hModeV : ValidTmaModeForArch arch (decodeWgmmaDesc64 raw).swizzleMode := by
    cases hd : decide (ValidTmaModeForArch arch (decodeWgmmaDesc64 raw).swizzleMode)
    · simp [hd] at hMode
    · exact of_decide_eq_true hd
  refine ⟨hArchT, decodeWgmmaLayoutType_valid _, hModeV, hResT, hSboPos,
          shiftLeft4_mod16 _, shiftLeft4_mod16 _, shiftLeft4_mod16 _, hBoV⟩

/-- 64-bit known-bits abstract domain for slicing `wgmma` descriptors even when the dynamic
    SMEM `start_address_` (`bits [13:0]`) is symbolic.
    Invariant: `(val &&& mask) = val`, and for every concrete word `x` matching `kb`,
    `(x &&& kb.mask) = (kb.val &&& kb.mask)`. -/
structure KnownBits64 where
  mask : UInt64
  val  : UInt64
  deriving Repr, BEq, DecidableEq, Inhabited

def KnownBits64.Matches (kb : KnownBits64) (x : UInt64) : Prop :=
  (x &&& kb.mask) = (kb.val &&& kb.mask)

def KnownBits64.top : KnownBits64 := ⟨0, 0⟩
def KnownBits64.const (c : UInt64) : KnownBits64 := ⟨0xFFFFFFFFFFFFFFFF, c⟩

def kbAnd (a b : KnownBits64) : KnownBits64 :=
  let aZero := a.mask &&& (~~~a.val)
  let bZero := b.mask &&& (~~~b.val)
  let bothKnown := a.mask &&& b.mask
  let m := aZero ||| bZero ||| bothKnown
  let v := (a.val &&& b.val) &&& m
  ⟨m, v⟩

def kbOr (a b : KnownBits64) : KnownBits64 :=
  let aOne := a.mask &&& a.val
  let bOne := b.mask &&& b.val
  let bothKnown := a.mask &&& b.mask
  let m := aOne ||| bOne ||| bothKnown
  let v := (aOne ||| bOne ||| (a.val ||| b.val)) &&& m
  ⟨m, v⟩

def kbXor (a b : KnownBits64) : KnownBits64 :=
  let m := a.mask &&& b.mask
  ⟨m, (a.val ^^^ b.val) &&& m⟩

def kbShl (a : KnownBits64) (sh : Nat) : KnownBits64 :=
  if sh ≥ 64 then ⟨0xFFFFFFFFFFFFFFFF, 0⟩
  else if sh == 0 then a
  else
    let s := UInt64.ofNat sh
    let lowOnes : UInt64 := (1 <<< s) - 1
    let m := (a.mask <<< s) ||| lowOnes
    let v := (a.val <<< s) &&& m
    ⟨m, v⟩

def kbShr (a : KnownBits64) (sh : Nat) : KnownBits64 :=
  if sh ≥ 64 then ⟨0xFFFFFFFFFFFFFFFF, 0⟩
  else if sh == 0 then a
  else
    let s := UInt64.ofNat sh
    let hiOnes : UInt64 := ~~~((1 <<< UInt64.ofNat (64 - sh)) - 1)
    let m := (a.mask >>> s) ||| hiOnes
    let v := (a.val >>> s) &&& m
    ⟨m, v⟩

/-- **Soundness of `kbAnd`:** every concrete `x &&& y` satisfies `kbAnd a b` whenever
    `x` matches `a` and `y` matches `b`. -/
theorem kbAnd_sound (a b : KnownBits64) (x y : UInt64)
    (hx : a.Matches x) (hy : b.Matches y) :
    (kbAnd a b).Matches (x &&& y) := by
  unfold KnownBits64.Matches kbAnd at *
  have hx' : x.toBitVec &&& a.mask.toBitVec = a.val.toBitVec &&& a.mask.toBitVec :=
    congrArg UInt64.toBitVec hx
  have hy' : y.toBitVec &&& b.mask.toBitVec = b.val.toBitVec &&& b.mask.toBitVec :=
    congrArg UInt64.toBitVec hy
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hxi := congrArg (fun bv : BitVec 64 => bv.getLsbD i) hx'
  have hyi := congrArg (fun bv : BitVec 64 => bv.getLsbD i) hy'
  simp only [UInt64.toBitVec_and, UInt64.toBitVec_or, UInt64.toBitVec_not,
    BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not, hi, decide_true, Bool.true_and] at hxi hyi ⊢
  cases hx0 : x.toBitVec.getLsbD i <;> cases hy0 : y.toBitVec.getLsbD i <;>
  cases ham : a.mask.toBitVec.getLsbD i <;> cases hbm : b.mask.toBitVec.getLsbD i <;>
  cases hav : a.val.toBitVec.getLsbD i <;> cases hbv : b.val.toBitVec.getLsbD i <;>
  simp_all

/-- **Soundness of `kbOr`:** every concrete `x ||| y` satisfies `kbOr a b` whenever
    `x` matches `a` and `y` matches `b`. -/
theorem kbOr_sound (a b : KnownBits64) (x y : UInt64)
    (hx : a.Matches x) (hy : b.Matches y) :
    (kbOr a b).Matches (x ||| y) := by
  unfold KnownBits64.Matches kbOr at *
  have hx' : x.toBitVec &&& a.mask.toBitVec = a.val.toBitVec &&& a.mask.toBitVec :=
    congrArg UInt64.toBitVec hx
  have hy' : y.toBitVec &&& b.mask.toBitVec = b.val.toBitVec &&& b.mask.toBitVec :=
    congrArg UInt64.toBitVec hy
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hxi := congrArg (fun bv : BitVec 64 => bv.getLsbD i) hx'
  have hyi := congrArg (fun bv : BitVec 64 => bv.getLsbD i) hy'
  simp only [UInt64.toBitVec_and, UInt64.toBitVec_or,
    BitVec.getLsbD_and, BitVec.getLsbD_or] at hxi hyi ⊢
  cases hx0 : x.toBitVec.getLsbD i <;> cases hy0 : y.toBitVec.getLsbD i <;>
  cases ham : a.mask.toBitVec.getLsbD i <;> cases hbm : b.mask.toBitVec.getLsbD i <;>
  cases hav : a.val.toBitVec.getLsbD i <;> cases hbv : b.val.toBitVec.getLsbD i <;>
  simp_all

/-- Per-site PTX `wgmma.mma_async` descriptor audit report. -/
structure PtxWgmmaDescResult where
  pc             : Nat
  opcode         : String
  operand        : String      -- "A" or "B"
  swizzleMode    : String
  lboBytes       : Option Nat := none
  sboBytes       : Option Nat := none
  baseOffset     : Option Nat := none
  startAddrBytes : Option Nat := none
  kbMask         : UInt64 := 0
  kbVal          : UInt64 := 0
  ok             : Bool := true
  errors         : Array String := #[]
  sourceFile     : Option String := none
  sourceLine     : Option Nat := none
  deriving Repr

/-! ### Formal Blackwell `tcgen05.mma` (`UMMA::SmemDescriptor`) 64-Bit Matrix Descriptor Model -/

/-- Reserved bits mask in NVIDIA Blackwell `UMMA::SmemDescriptor` (`mma_sm100_desc.hpp:101-135`):
    bits `[15:14]`, `[31:30]`, `[48]`, and `[60:53]` MUST be zero
    (bits `[47:46]` are `version_` = 1; bit `[52]` is `lbo_mode_`; bits `[63:61]` are 3-bit `layout_type_`). -/
def ummaReservedMask64 : UInt64 := 0x1FE10000C000C000

/-- Exact Blackwell `UMMA::LayoutType` 3-bit decoding (`bits [63:61]`):
    `0 = SWIZZLE_NONE`, `1 = SWIZZLE_128B_BASE32B`, `2 = SWIZZLE_128B`,
    `4 = SWIZZLE_64B`, `6 = SWIZZLE_32B`; `{3, 5, 7}` are illegal (`none`). -/
def decodeUmmaLayoutType? (lt : Nat) : Option TmaSwizzleMode :=
  match lt with
  | 0 => some .disable
  | 1 => some .b128_32B
  | 2 => some .b128_16B
  | 4 => some .b64
  | 6 => some .b32
  | _ => none

/-- Decoded fields of a 64-bit Blackwell `tcgen05` `UMMA::SmemDescriptor` word. -/
structure DecodedUmmaDesc where
  raw64            : UInt64
  startAddrBytes   : Nat
  lboBytes         : Nat
  sboBytes         : Nat
  version          : Nat
  baseOffset       : Nat
  lboMode          : Nat
  layoutTypeRaw    : Nat
  swizzleMode?     : Option TmaSwizzleMode
  reservedBitsZero : Bool
  deriving Repr, BEq, DecidableEq

/-- Decode a 64-bit Blackwell `UMMA::SmemDescriptor` per `cute/arch/mma_sm100_desc.hpp`. -/
def decodeUmmaDesc64 (raw : UInt64) : DecodedUmmaDesc :=
  let startAddr := ((raw &&& 0x3FFF).toNat) <<< 4
  let lbo       := (((raw >>> 16) &&& 0x3FFF).toNat) <<< 4
  let sbo       := (((raw >>> 32) &&& 0x3FFF).toNat) <<< 4
  let ver       := ((raw >>> 46) &&& 0x3).toNat
  let baseOff   := ((raw >>> 49) &&& 0x7).toNat
  let lboM      := ((raw >>> 52) &&& 0x1).toNat
  let ltRaw     := ((raw >>> 61) &&& 0x7).toNat
  {
    raw64            := raw
    startAddrBytes   := startAddr
    lboBytes         := lbo
    sboBytes         := sbo
    version          := ver
    baseOffset       := baseOff
    lboMode          := lboM
    layoutTypeRaw    := ltRaw
    swizzleMode?     := decodeUmmaLayoutType? ltRaw
    reservedBitsZero := (raw &&& ummaReservedMask64) == 0
  }

/-- Blackwell PTX ISA `base_offset` bound per UMMA swizzle mode. -/
def validUmmaBaseOffset (mode : TmaSwizzleMode) (bo : Nat) : Prop :=
  match mode with
  | .disable  => bo = 0
  | .b32      => bo = 0
  | .b64      => bo < 4
  | .b128_16B => bo < 8
  | .b128_32B => bo < 8
  | _         => False

instance instDecidableValidUmmaBaseOffset (mode : TmaSwizzleMode) (bo : Nat) :
    Decidable (validUmmaBaseOffset mode bo) := by
  cases mode <;> unfold validUmmaBaseOffset <;> infer_instance

/-- Formal Blackwell `tcgen05` `UMMA::SmemDescriptor` legality predicate linking PTX 64-bit
    descriptor fields directly to `TileCert.Hardware.DescriptorModel`. -/
def ValidUmmaDesc (arch : GpuArch) (d : DecodedUmmaDesc) (mode : TmaSwizzleMode) : Prop :=
  arch.supportsTcgen05 = true ∧
  d.swizzleMode? = some mode ∧
  (tmaSwizzleOfMode mode).Valid ∧
  ValidTmaModeForArch arch mode ∧
  d.version = 1 ∧
  d.reservedBitsZero = true ∧
  0 < d.sboBytes ∧
  d.startAddrBytes % 16 = 0 ∧
  d.lboBytes % 16 = 0 ∧
  d.sboBytes % 16 = 0 ∧
  validUmmaBaseOffset mode d.baseOffset

/-- Executable Blackwell `tcgen05` 64-bit SMEM descriptor checker. -/
def checkUmmaDesc64 (arch : GpuArch) (raw : UInt64) : Except String (DecodedUmmaDesc × TmaSwizzleMode) :=
  let d := decodeUmmaDesc64 raw
  if !arch.supportsTcgen05 then
    .error s!"tcgen05 UMMA descriptor unsupported on {repr arch} (requires Blackwell sm_100a/sm_103a)"
  else if !d.reservedBitsZero then
    .error s!"tcgen05 UMMA descriptor has non-zero reserved bits (raw={raw.toNat})"
  else if d.version != 1 then
    .error s!"tcgen05 UMMA descriptor version={d.version} != 1 (Blackwell requires bits [47:46] = 1)"
  else if d.sboBytes == 0 then
    .error "tcgen05 UMMA descriptor has stride_byte_offset (SBO) = 0 (must be > 0)"
  else
    match d.swizzleMode? with
    | none =>
        .error s!"tcgen05 UMMA descriptor has illegal layout_type={d.layoutTypeRaw} (valid: 0,1,2,4,6)"
    | some mode =>
        if !decide (validUmmaBaseOffset mode d.baseOffset) then
          .error s!"tcgen05 UMMA descriptor base_offset={d.baseOffset} invalid for {wgmmaSwizzleModeName mode}"
        else if !decide (ValidTmaModeForArch arch mode) then
          .error s!"tcgen05 UMMA descriptor swizzle mode {wgmmaSwizzleModeName mode} unsupported on {repr arch}"
        else
          .ok (d, mode)

private theorem decodeUmmaLayoutType_valid (lt : Nat) (m : TmaSwizzleMode)
    (h : decodeUmmaLayoutType? lt = some m) : (tmaSwizzleOfMode m).Valid := by
  unfold decodeUmmaLayoutType? at h
  split at h <;> cases h <;> exact tmaSwizzleOfMode_valid _

/-- **Soundness Theorem (`checkUmmaDesc64_sound`):**
    If `checkUmmaDesc64 arch raw = .ok (d, mode)`, then every Blackwell `UMMA::SmemDescriptor`
    hardware invariant (`arch.supportsTcgen05`, valid 3-bit `layout_type`, `version = 1`, zero
    reserved bits, positive 16B-aligned `SBO`, 16B-aligned `start_addr`/`LBO`, and valid
    `base_offset`) holds formally. -/
theorem checkUmmaDesc64_sound (arch : GpuArch) (raw : UInt64) (d : DecodedUmmaDesc)
    (mode : TmaSwizzleMode) (h : checkUmmaDesc64 arch raw = .ok (d, mode)) :
    ValidUmmaDesc arch d mode := by
  unfold checkUmmaDesc64 at h
  dsimp only at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  rename_i hArch hRes hVer hSbo
  cases hm : (decodeUmmaDesc64 raw).swizzleMode? with
  | none =>
      simp [hm] at h
  | some m =>
      simp only [hm] at h
      split at h
      · cases h
      split at h
      · cases h
      rename_i hBo hMode
      cases h
      have hArchT : arch.supportsTcgen05 = true := by
        cases hb : arch.supportsTcgen05
        · simp [hb] at hArch
        · rfl
      have hResT : (decodeUmmaDesc64 raw).reservedBitsZero = true := by
        cases hb : (decodeUmmaDesc64 raw).reservedBitsZero
        · simp [hb] at hRes
        · rfl
      have hVer1 : (decodeUmmaDesc64 raw).version = 1 := by
        by_cases hv : (decodeUmmaDesc64 raw).version = 1
        · exact hv
        · exfalso; apply hVer; simp [hv]
      have hSboPos : 0 < (decodeUmmaDesc64 raw).sboBytes := by
        have hNe : (decodeUmmaDesc64 raw).sboBytes ≠ 0 := by
          intro hz; simp [hz] at hSbo
        omega
      have hBoV : validUmmaBaseOffset mode (decodeUmmaDesc64 raw).baseOffset := by
        cases hd : decide (validUmmaBaseOffset mode (decodeUmmaDesc64 raw).baseOffset)
        · simp [hd] at hBo
        · exact of_decide_eq_true hd
      have hModeV : ValidTmaModeForArch arch mode := by
        cases hd : decide (ValidTmaModeForArch arch mode)
        · simp [hd] at hMode
        · exact of_decide_eq_true hd
      refine ⟨hArchT, hm, decodeUmmaLayoutType_valid _ mode hm, hModeV, hVer1, hResT, hSboPos,
              shiftLeft4_mod16 _, shiftLeft4_mod16 _, shiftLeft4_mod16 _, hBoV⟩

/-! ### Universal Known-Bits Descriptor Certification Theorems (for `--emit-cert`) -/

/-- Required known-bits mask to universally certify a Hopper `wgmma` descriptor over all
    dynamic `start_address_` (`bits [13:0]`): covers `[63:32]` + reserved `[31:30]` and `[15:14]`. -/
def wgmmaCertMask64 : UInt64 := 0xFFFFFFFFC000C000

/-- Required known-bits mask to universally certify a Blackwell `tcgen05` `umma` descriptor over
    all dynamic `start_address_` (`bits [13:0]`): covers `[63:32]` + reserved `[31:30]` and `[15:14]`. -/
def ummaCertMask64 : UInt64 := 0xFFFFFFFFC000C000

/-- Executable universal certificate check for a known-bits Hopper `wgmma` descriptor. -/
def checkWgmmaDescKbBool (arch : GpuArch) (kb : KnownBits64) : Bool :=
  ((kb.mask &&& wgmmaCertMask64) == wgmmaCertMask64) &&
  (match checkWgmmaDesc64 arch (kb.val &&& kb.mask) with
   | .ok _ => true
   | .error _ => false)

/-- Executable universal certificate check for a known-bits Blackwell `tcgen05` `umma` descriptor. -/
def checkUmmaDescKbBool (arch : GpuArch) (kb : KnownBits64) : Bool :=
  ((kb.mask &&& ummaCertMask64) == ummaCertMask64) &&
  (match checkUmmaDesc64 arch (kb.val &&& kb.mask) with
   | .ok _ => true
   | .error _ => false)

private theorem u64_and_eq_of_submask (x y m sub : UInt64)
    (hm : (m &&& sub) = sub) (hxy : (x &&& m) = (y &&& m)) :
    (x &&& sub) = (y &&& sub) := by
  have h1 : (x &&& m) &&& sub = (y &&& m) &&& sub := congrArg (· &&& sub) hxy
  rw [UInt64.and_assoc, UInt64.and_assoc, hm] at h1
  exact h1

private theorem u64_shr_and_eq_of_mask (x y : UInt64) (sh mask fieldMask : UInt64)
    (h : (x &&& fieldMask) = (y &&& fieldMask))
    (hspec : ∀ a : UInt64, ((a &&& fieldMask) >>> sh) &&& mask = (a >>> sh) &&& mask) :
    ((x >>> sh) &&& mask) = ((y >>> sh) &&& mask) := by
  rw [← hspec x, ← hspec y, h]

private theorem u64_field_eq_of_matches (raw v m sub : UInt64)
    (hm : (m &&& sub) = sub) (hmatch : (raw &&& m) = (v &&& m)) :
    (raw &&& sub) = ((v &&& m) &&& sub) := by
  have h1 := u64_and_eq_of_submask raw v m sub hm hmatch
  have h2 : (v &&& m) &&& sub = v &&& sub := by rw [UInt64.and_assoc, hm]
  rw [h2]
  exact h1

private theorem u64_submask_of_cert (m cert sub : UInt64)
    (hcm : (m &&& cert) = cert) (hsub : (cert &&& sub) = sub) :
    (m &&& sub) = sub := by
  have h1 : (m &&& cert) &&& sub = cert &&& sub := congrArg (· &&& sub) hcm
  rw [UInt64.and_assoc, hsub] at h1
  exact h1

private theorem wgmma_res_submask : (wgmmaCertMask64 &&& wgmmaReservedMask64) = wgmmaReservedMask64 := by
  decide

private theorem wgmma_sbo_submask : (wgmmaCertMask64 &&& 0x00003FFF00000000) = 0x00003FFF00000000 := by
  decide

private theorem wgmma_bo_submask : (wgmmaCertMask64 &&& 0x000E000000000000) = 0x000E000000000000 := by
  decide

private theorem wgmma_lt_submask : (wgmmaCertMask64 &&& 0xC000000000000000) = 0xC000000000000000 := by
  decide

private theorem umma_res_submask : (ummaCertMask64 &&& ummaReservedMask64) = ummaReservedMask64 := by
  decide

private theorem umma_sbo_submask : (ummaCertMask64 &&& 0x00003FFF00000000) = 0x00003FFF00000000 := by
  decide

private theorem umma_ver_submask : (ummaCertMask64 &&& 0x0000C00000000000) = 0x0000C00000000000 := by
  decide

private theorem umma_bo_submask : (ummaCertMask64 &&& 0x000E000000000000) = 0x000E000000000000 := by
  decide

private theorem umma_lt_submask : (ummaCertMask64 &&& 0xE000000000000000) = 0xE000000000000000 := by
  decide

private theorem u64_extract_eq_of_and (x y sh mask fmask : UInt64)
    (hsh : sh.toNat < 64)
    (hfm : ∀ i : Nat, i < 64 → (mask.toBitVec.getLsbD i = true) →
      (fmask.toBitVec.getLsbD (sh.toNat + i) = true))
    (h : (x &&& fmask) = (y &&& fmask)) :
    ((x >>> sh) &&& mask) = ((y >>> sh) &&& mask) := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have heq := congrArg (fun u : UInt64 => u.toBitVec.getLsbD (sh.toNat + i)) h
  simp only [UInt64.toBitVec_and, UInt64.toBitVec_shiftRight, BitVec.getLsbD_and] at heq ⊢
  cases hm : mask.toBitVec.getLsbD i
  · simp
  · have hfb := hfm i hi hm
    simp [hfb] at heq
    simp [Nat.mod_eq_of_lt hsh]
    exact heq

/-- **Universal Known-Bits Hopper `wgmma` Certification Theorem (`checkWgmmaDescKbBool_sound`):**
    Whenever `checkWgmmaDescKbBool arch kb = true`, **every** concrete 64-bit descriptor `raw`
    matching `kb` (across all possible dynamic SMEM `start_address_` values) satisfies `ValidWgmmaDesc`. -/
theorem checkWgmmaDescKbBool_sound (arch : GpuArch) (kb : KnownBits64)
    (h : checkWgmmaDescKbBool arch kb = true) :
    ∀ raw : UInt64, kb.Matches raw → ValidWgmmaDesc arch (decodeWgmmaDesc64 raw) := by
  unfold checkWgmmaDescKbBool at h
  have hAnd := Bool.and_eq_true_iff.mp h
  have hMask : (kb.mask &&& wgmmaCertMask64) = wgmmaCertMask64 := by
    exact beq_iff_eq.mp hAnd.1
  cases hc : checkWgmmaDesc64 arch (kb.val &&& kb.mask) with
  | error _ => simp [hc] at hAnd
  | ok rep =>
      have hRep : ValidWgmmaDesc arch rep := checkWgmmaDesc64_sound arch (kb.val &&& kb.mask) rep hc
      have hRepEq : rep = decodeWgmmaDesc64 (kb.val &&& kb.mask) := by
        unfold checkWgmmaDesc64 at hc
        dsimp only at hc
        repeat (split at hc; · cases hc)
        cases hc; rfl
      subst hRepEq
      intro raw hMatch
      have hMatch' : (raw &&& kb.mask) = (kb.val &&& kb.mask) := hMatch
      let c := kb.val &&& kb.mask
      have hResEq : (raw &&& wgmmaReservedMask64) = (c &&& wgmmaReservedMask64) :=
        u64_field_eq_of_matches raw kb.val kb.mask wgmmaReservedMask64
          (u64_submask_of_cert kb.mask wgmmaCertMask64 wgmmaReservedMask64 hMask wgmma_res_submask) hMatch'
      have hSboEq : ((raw >>> (32 : UInt64)) &&& (0x3FFF : UInt64)) = ((c >>> (32 : UInt64)) &&& (0x3FFF : UInt64)) :=
        u64_extract_eq_of_and raw c 32 0x3FFF 0x00003FFF00000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0x00003FFF00000000
            (u64_submask_of_cert kb.mask wgmmaCertMask64 0x00003FFF00000000 hMask wgmma_sbo_submask) hMatch')
      have hBoEq : ((raw >>> (49 : UInt64)) &&& (0x7 : UInt64)) = ((c >>> (49 : UInt64)) &&& (0x7 : UInt64)) :=
        u64_extract_eq_of_and raw c 49 0x7 0x000E000000000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0x000E000000000000
            (u64_submask_of_cert kb.mask wgmmaCertMask64 0x000E000000000000 hMask wgmma_bo_submask) hMatch')
      have hLtEq : ((raw >>> (62 : UInt64)) &&& (0x3 : UInt64)) = ((c >>> (62 : UInt64)) &&& (0x3 : UInt64)) :=
        u64_extract_eq_of_and raw c 62 0x3 0xC000000000000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0xC000000000000000
            (u64_submask_of_cert kb.mask wgmmaCertMask64 0xC000000000000000 hMask wgmma_lt_submask) hMatch')
      obtain ⟨hA, hSw, hTm, hRes, hSbo, _, _, _, hBo⟩ := hRep
      unfold decodeWgmmaDesc64 at hSw hTm hRes hSbo hBo
      dsimp only at hSw hTm hRes hSbo hBo
      unfold ValidWgmmaDesc decodeWgmmaDesc64
      dsimp only
      rw [hLtEq, hResEq, hSboEq, hBoEq]
      exact ⟨hA, hSw, hTm, hRes, hSbo, shiftLeft4_mod16 _, shiftLeft4_mod16 _, shiftLeft4_mod16 _, hBo⟩

/-- **Universal Known-Bits Blackwell `tcgen05` `umma` Certification Theorem (`checkUmmaDescKbBool_sound`):**
    Whenever `checkUmmaDescKbBool arch kb = true`, **every** concrete 64-bit descriptor `raw`
    matching `kb` (across all dynamic SMEM `start_address_` values) satisfies `ValidUmmaDesc`. -/
theorem checkUmmaDescKbBool_sound (arch : GpuArch) (kb : KnownBits64)
    (h : checkUmmaDescKbBool arch kb = true) :
    ∀ raw : UInt64, kb.Matches raw → ∃ mode, ValidUmmaDesc arch (decodeUmmaDesc64 raw) mode := by
  unfold checkUmmaDescKbBool at h
  have hAnd := Bool.and_eq_true_iff.mp h
  have hMask : (kb.mask &&& ummaCertMask64) = ummaCertMask64 := beq_iff_eq.mp hAnd.1
  cases hc : checkUmmaDesc64 arch (kb.val &&& kb.mask) with
  | error _ => simp [hc] at hAnd
  | ok pair =>
      rcases pair with ⟨rep, mode⟩
      have hRep : ValidUmmaDesc arch rep mode := checkUmmaDesc64_sound arch (kb.val &&& kb.mask) rep mode hc
      have hRepEq : rep = decodeUmmaDesc64 (kb.val &&& kb.mask) := by
        unfold checkUmmaDesc64 at hc
        dsimp only at hc
        split at hc; · cases hc
        split at hc; · cases hc
        split at hc; · cases hc
        split at hc; · cases hc
        cases hm : (decodeUmmaDesc64 (kb.val &&& kb.mask)).swizzleMode? with
        | none => simp [hm] at hc
        | some m =>
            simp only [hm] at hc
            split at hc; · cases hc
            split at hc; · cases hc
            cases hc; rfl
      subst hRepEq
      intro raw hMatch
      have hMatch' : (raw &&& kb.mask) = (kb.val &&& kb.mask) := hMatch
      let c := kb.val &&& kb.mask
      have hResEq : (raw &&& ummaReservedMask64) = (c &&& ummaReservedMask64) :=
        u64_field_eq_of_matches raw kb.val kb.mask ummaReservedMask64
          (u64_submask_of_cert kb.mask ummaCertMask64 ummaReservedMask64 hMask umma_res_submask) hMatch'
      have hSboEq : ((raw >>> (32 : UInt64)) &&& (0x3FFF : UInt64)) = ((c >>> (32 : UInt64)) &&& (0x3FFF : UInt64)) :=
        u64_extract_eq_of_and raw c 32 0x3FFF 0x00003FFF00000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0x00003FFF00000000
            (u64_submask_of_cert kb.mask ummaCertMask64 0x00003FFF00000000 hMask umma_sbo_submask) hMatch')
      have hVerEq : ((raw >>> (46 : UInt64)) &&& (0x3 : UInt64)) = ((c >>> (46 : UInt64)) &&& (0x3 : UInt64)) :=
        u64_extract_eq_of_and raw c 46 0x3 0x0000C00000000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0x0000C00000000000
            (u64_submask_of_cert kb.mask ummaCertMask64 0x0000C00000000000 hMask umma_ver_submask) hMatch')
      have hBoEq : ((raw >>> (49 : UInt64)) &&& (0x7 : UInt64)) = ((c >>> (49 : UInt64)) &&& (0x7 : UInt64)) :=
        u64_extract_eq_of_and raw c 49 0x7 0x000E000000000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0x000E000000000000
            (u64_submask_of_cert kb.mask ummaCertMask64 0x000E000000000000 hMask umma_bo_submask) hMatch')
      have hLtEq : ((raw >>> (61 : UInt64)) &&& (0x7 : UInt64)) = ((c >>> (61 : UInt64)) &&& (0x7 : UInt64)) :=
        u64_extract_eq_of_and raw c 61 0x7 0xE000000000000000 (by decide)
          (by intro i hi; revert i; decide)
          (u64_field_eq_of_matches raw kb.val kb.mask 0xE000000000000000
            (u64_submask_of_cert kb.mask ummaCertMask64 0xE000000000000000 hMask umma_lt_submask) hMatch')
      obtain ⟨hA, hSwM, hSw, hTm, hVer, hRes, hSbo, _, _, _, hBo⟩ := hRep
      unfold decodeUmmaDesc64 at hSwM hVer hRes hSbo hBo
      dsimp only at hSwM hVer hRes hSbo hBo
      refine ⟨mode, ?_⟩
      unfold ValidUmmaDesc decodeUmmaDesc64
      dsimp only
      rw [hLtEq, hVerEq, hResEq, hSboEq, hBoEq]
      exact ⟨hA, hSwM, hSw, hTm, hVer, hRes, hSbo, shiftLeft4_mod16 _, shiftLeft4_mod16 _, shiftLeft4_mod16 _, hBo⟩

/-- Upper-32-bit known mask for descriptors constructed as `{dynamic_lo32, const_hi32}`
    (e.g. Blackwell `tcgen05` `mov.b64 b0d, {b0lo, 0x40004040}` or Hopper `mov.b64 %rd, {%rlo, 0x40000040}`). -/
def descUpperCertMask64 : UInt64 := 0xFFFFFFFF00000000

/-- Low-32-bit reserved bit-pairs (`bits [31:30]` and `[15:14]`) in both Hopper `GmmaDescriptor`
    and Blackwell `UMMA::SmemDescriptor`. -/
def descLowResMask64 : UInt64 := 0x00000000C000C000

/-- Combine a known-bits state with the explicit hypothesis that low reserved bits `[31:30]`/`[15:14]` are zero. -/
def kbAssumeLowResZero (kb : KnownBits64) : KnownBits64 :=
  ⟨kb.mask ||| descLowResMask64, (kb.val &&& kb.mask) &&& (~~~descLowResMask64)⟩

def checkWgmmaDescHiKbBool (arch : GpuArch) (kb : KnownBits64) : Bool :=
  ((kb.mask &&& descUpperCertMask64) == descUpperCertMask64) &&
  checkWgmmaDescKbBool arch (kbAssumeLowResZero kb)

def checkUmmaDescHiKbBool (arch : GpuArch) (kb : KnownBits64) : Bool :=
  ((kb.mask &&& descUpperCertMask64) == descUpperCertMask64) &&
  checkUmmaDescKbBool arch (kbAssumeLowResZero kb)

private theorem kbAssumeLowResZero_matches (kb : KnownBits64) (raw : UInt64)
    (hMatch : kb.Matches raw) (hLow : (raw &&& descLowResMask64) = 0) :
    (kbAssumeLowResZero kb).Matches raw := by
  unfold KnownBits64.Matches kbAssumeLowResZero at *
  have h1 : (raw &&& kb.mask) = (kb.val &&& kb.mask) := hMatch
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hi1 := congrArg (fun u : UInt64 => u.toBitVec.getLsbD i) h1
  have hi2 := congrArg (fun u : UInt64 => u.toBitVec.getLsbD i) hLow
  simp only [UInt64.toBitVec_and, UInt64.toBitVec_or, UInt64.toBitVec_not,
    BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_not, hi, decide_true, Bool.true_and] at hi1 hi2 ⊢
  cases hr : raw.toBitVec.getLsbD i <;>
  cases hm : kb.mask.toBitVec.getLsbD i <;>
  cases hv : kb.val.toBitVec.getLsbD i <;>
  cases hl : descLowResMask64.toBitVec.getLsbD i <;>
  simp_all

/-- **Upper-Half Hopper `wgmma` Certification Theorem (`checkWgmmaDescHiKbBool_sound`):**
    When bits `[63:32]` are statically known and valid, every concrete descriptor `raw` matching `kb`
    whose dynamic low 32-bit half keeps reserved bits `[31:30]`/`[15:14]` zero satisfies `ValidWgmmaDesc`. -/
theorem checkWgmmaDescHiKbBool_sound (arch : GpuArch) (kb : KnownBits64)
    (h : checkWgmmaDescHiKbBool arch kb = true) :
    ∀ raw : UInt64, kb.Matches raw → (raw &&& descLowResMask64) = 0 →
      ValidWgmmaDesc arch (decodeWgmmaDesc64 raw) := by
  unfold checkWgmmaDescHiKbBool at h
  have hAnd := Bool.and_eq_true_iff.mp h
  intro raw hMatch hLow
  exact checkWgmmaDescKbBool_sound arch (kbAssumeLowResZero kb) hAnd.2 raw
    (kbAssumeLowResZero_matches kb raw hMatch hLow)

/-- **Upper-Half Blackwell `tcgen05` `umma` Certification Theorem (`checkUmmaDescHiKbBool_sound`):**
    When bits `[63:32]` are statically known and valid (e.g. `mov.b64 b0d, {b0lo, 0x40004040}`),
    every concrete descriptor `raw` matching `kb` whose dynamic low 32-bit half keeps reserved bits
    `[31:30]`/`[15:14]` zero satisfies `ValidUmmaDesc`. -/
theorem checkUmmaDescHiKbBool_sound (arch : GpuArch) (kb : KnownBits64)
    (h : checkUmmaDescHiKbBool arch kb = true) :
    ∀ raw : UInt64, kb.Matches raw → (raw &&& descLowResMask64) = 0 →
      ∃ mode, ValidUmmaDesc arch (decodeUmmaDesc64 raw) mode := by
  unfold checkUmmaDescHiKbBool at h
  have hAnd := Bool.and_eq_true_iff.mp h
  intro raw hMatch hLow
  exact checkUmmaDescKbBool_sound arch (kbAssumeLowResZero kb) hAnd.2 raw
    (kbAssumeLowResZero_matches kb raw hMatch hLow)

/-- Per-site PTX `tcgen05.mma` (`UMMA::SmemDescriptor`) audit report. -/
structure PtxUmmaDescResult where
  pc             : Nat
  opcode         : String
  operand        : String      -- "A" or "B"
  swizzleMode    : String
  version        : Option Nat := none
  lboBytes       : Option Nat := none
  sboBytes       : Option Nat := none
  baseOffset     : Option Nat := none
  startAddrBytes : Option Nat := none
  kbMask         : UInt64 := 0
  kbVal          : UInt64 := 0
  ok             : Bool := true
  errors         : Array String := #[]
  sourceFile     : Option String := none
  sourceLine     : Option Nat := none
  deriving Repr

private def parseU64Const? (tok0 : String) : Option UInt64 :=
  let t0 := trimS tok0
  let t :=
    if t0.endsWith "ULL" || t0.endsWith "ull" then (t0.dropEnd 3).toString
    else if t0.endsWith "UL" || t0.endsWith "ul" || t0.endsWith "LL" || t0.endsWith "ll" then (t0.dropEnd 2).toString
    else if t0.endsWith "U" || t0.endsWith "u" || t0.endsWith "L" || t0.endsWith "l" then (t0.dropEnd 1).toString
    else t0
  match parseIntConst? t with
  | some v =>
      if v ≥ 0 then some (UInt64.ofNat v.toNat)
      else
        let mod64 : Int := (1 : Int) <<< 64
        let u := ((v % mod64) + mod64) % mod64
        some (UInt64.ofNat u.toNat)
  | none => none

private def gpuArchFromPtxStr (arch : String) : GpuArch :=
  let a := arch.toLower
  if a.startsWith "sm_80" then .sm80
  else if a.startsWith "sm_86" then .sm86
  else if a.startsWith "sm_89" then .sm89
  else if a.startsWith "sm_90" then .sm90
  else if a.startsWith "sm_103" then .sm103
  else if a.startsWith "sm_100" then .sm100
  else if a.startsWith "sm_120" || a.startsWith "sm_121" then .sm120
  else .sm90

private partial def slicePtxKnownBits64M (k : ParsedPtxKernel) (cfg : PtxCfg)
    (allDefs : Std.HashMap String (Array Nat)) (tok0 : String) (atPc depth : Nat)
    (active : List String) : StateM (Std.HashMap Nat KnownBits64) (KnownBits64 × Bool) := do
  if depth > 48 then return (KnownBits64.top, false)
  let tok := trimS tok0
  match parseU64Const? tok with
  | some c => return (KnownBits64.const c, true)
  | none =>
    if active.contains tok then return (KnownBits64.top, false)
    let rdefs := reachingDefs allDefs cfg tok atPc
    match rdefs.toList with
    | [dPc] =>
        let memo ← get
        if let some cached := memo[dPc]? then
          return (cached, true)
        let d := k.insts[dPc]!
        let dop := d.opcode
        let bop := fastBeforeDot dop
        let recTok (t : String) :=
          slicePtxKnownBits64M k cfg allDefs t dPc (depth + 1) (tok :: active)
        let (res, cacheable) ←
          if bop == "mov" && d.srcs.size > 0 then
            match parsePtxRegTuple? d.srcs[0]! with
            | some elems =>
                if elems.size == 2 && dop.endsWith "64" then
                  let (lo0, c0) ← recTok elems[0]!
                  let (hi0, c1) ← recTok elems[1]!
                  let lo := kbAnd lo0 (KnownBits64.const 0xFFFFFFFF)
                  let hi := kbShl hi0 32
                  pure (kbOr lo hi, c0 && c1)
                else pure (KnownBits64.top, true)
            | none => recTok d.srcs[0]!
          else if bop == "cvt" && d.srcs.size > 0 then
            let (sv, c0) ← recTok d.srcs[0]!
            if dop.startsWith "cvt.u64.u32" || dop.startsWith "cvt.u64.b32" then
              pure (kbAnd sv (KnownBits64.const 0xFFFFFFFF), c0)
            else if dop.startsWith "cvt.u64.u16" then
              pure (kbAnd sv (KnownBits64.const 0xFFFF), c0)
            else if dop.startsWith "cvt.u32." || dop.startsWith "cvt.s32." || dop.startsWith "cvt.b32." then
              pure (kbAnd sv (KnownBits64.const 0xFFFFFFFF), c0)
            else pure (sv, c0)
          else if bop == "cvta" && d.srcs.size > 0 then
            if hasSub dop ".shared" then
              let (sv, c0) ← recTok d.srcs[0]!
              pure (kbAnd sv (KnownBits64.const 0xFFFFFFFF), c0)
            else pure (KnownBits64.top, true)
          else if bop == "or" && d.srcs.size ≥ 2 then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            pure (kbOr a b, c0 && c1)
          else if bop == "and" && d.srcs.size ≥ 2 then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            pure (kbAnd a b, c0 && c1)
          else if bop == "xor" && d.srcs.size ≥ 2 then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            pure (kbXor a b, c0 && c1)
          else if bop == "shl" && d.srcs.size ≥ 2 then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            if b.mask == 0xFFFFFFFFFFFFFFFF then
              let r := kbShl a b.val.toNat
              pure (if dop.endsWith "32" then kbAnd r (KnownBits64.const 0xFFFFFFFF) else r, c0 && c1)
            else pure (KnownBits64.top, c0 && c1)
          else if bop == "shr" && d.srcs.size ≥ 2 && (hasSub dop ".u" || hasSub dop ".b") then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            if b.mask == 0xFFFFFFFFFFFFFFFF then
              let a' := if dop.endsWith "32" then kbAnd a (KnownBits64.const 0xFFFFFFFF) else a
              pure (kbShr a' b.val.toNat, c0 && c1)
            else pure (KnownBits64.top, c0 && c1)
          else if bop == "add" && d.srcs.size ≥ 2 then
            let (a, c0) ← recTok d.srcs[0]!
            let (b, c1) ← recTok d.srcs[1]!
            let okC := c0 && c1
            if a.mask == 0xFFFFFFFFFFFFFFFF && b.mask == 0xFFFFFFFFFFFFFFFF then
              pure (KnownBits64.const (a.val + b.val), okC)
            else
              let (baseKb, offKb) := if b.mask == 0xFFFFFFFFFFFFFFFF then (a, b) else (b, a)
              if offKb.mask == 0xFFFFFFFFFFFFFFFF then
                let c := offKb.val
                let hi50 : UInt64 := 0xFFFFFFFFFFFFC000
                if ((baseKb.mask &&& hi50) == hi50) && ((baseKb.val &&& hi50) == 0) &&
                   ((c &&& 0xC000) == 0) then
                  let cLo := c &&& 0x3FFF
                  let unknownLo := (~~~baseKb.mask) &&& 0x3FFF
                  let lowBound := unknownLo &&& (0 - unknownLo)
                  let lowMask := lowBound - 1
                  let baseLow := baseKb.val &&& lowMask
                  if cLo == 0 then
                    pure (kbOr baseKb offKb, okC)
                  else if unknownLo != 0 && cLo < lowBound && baseLow + cLo < lowBound then
                    let m := baseKb.mask ||| hi50
                    let v := ((baseKb.val &&& (~~~lowMask)) ||| (baseLow + cLo) ||| (c &&& hi50)) &&& m
                    pure (⟨m, v⟩, okC)
                  else
                    pure (⟨0xFFFFFFFFFFFF0000, c &&& 0xFFFFFFFFFFFF0000⟩, okC)
                else if c < 0x4000 &&
                   ((baseKb.mask &&& 0xC000) == 0xC000) && ((baseKb.val &&& 0xC000) == 0) then
                  let unknownLo := (~~~baseKb.mask) &&& 0x3FFF
                  let lowBound := unknownLo &&& (0 - unknownLo)
                  let lowMask := lowBound - 1
                  let baseLow := baseKb.val &&& lowMask
                  if c == 0 then
                    pure (baseKb, okC)
                  else if unknownLo != 0 && c < lowBound && baseLow + c < lowBound then
                    let v := ((baseKb.val &&& (~~~lowMask)) ||| (baseLow + c)) &&& baseKb.mask
                    pure (⟨baseKb.mask, v⟩, okC)
                  else
                    pure (⟨baseKb.mask &&& 0xFFFFFFFFFFFF0000, baseKb.val &&& 0xFFFFFFFFFFFF0000⟩, okC)
                else pure (KnownBits64.top, okC)
              else pure (KnownBits64.top, okC)
          else if (ptxShflModeOf? dop).isSome && d.srcs.size > 0 then
            recTok d.srcs[0]!
          else if bop == "bfi" && d.srcs.size ≥ 4 then
            let (f, c0) ← recTok d.srcs[0]!
            let (a, c1) ← recTok d.srcs[1]!
            let (p, c2) ← recTok d.srcs[2]!
            let (l, c3) ← recTok d.srcs[3]!
            let okC := c0 && c1 && c2 && c3
            if p.mask == 0xFFFFFFFFFFFFFFFF && l.mask == 0xFFFFFFFFFFFFFFFF then
              let pos := p.val.toNat
              let len := l.val.toNat
              if pos < 64 && len > 0 && pos + len ≤ 64 then
                let fieldMask : UInt64 := if len == 64 then 0xFFFFFFFFFFFFFFFF else (1 <<< UInt64.ofNat len) - 1
                let placedMask : UInt64 := fieldMask <<< UInt64.ofNat pos
                let keepA := kbAnd a (KnownBits64.const (~~~placedMask))
                let insF := kbShl (kbAnd f (KnownBits64.const fieldMask)) pos
                pure (kbOr keepA insF, okC)
              else pure (KnownBits64.top, okC)
            else pure (KnownBits64.top, okC)
          else pure (KnownBits64.top, true)
        if cacheable then
          modify fun m => m.insert dPc res
        return (res, cacheable)
    | _ => return (KnownBits64.top, true)

/-- Validate all known fields of a sliced 64-bit Hopper `wgmma` matrix descriptor. -/
private def evaluateWgmmaDescKb (arch : GpuArch) (pc : Nat) (opcode operand : String)
    (kb : KnownBits64) (srcFile : Option String) (srcLine : Option Nat) :
    Option PtxWgmmaDescResult :=
  let ltMask : UInt64 := 0xC000000000000000
  let sboMask : UInt64 := 0x00003FFF00000000
  let lboMask : UInt64 := 0x000000003FFF0000
  let boMask  : UInt64 := 0x000E000000000000
  let saMask  : UInt64 := 0x0000000000003FFF
  let ltKnown  := (kb.mask &&& ltMask) == ltMask
  let sboKnown := (kb.mask &&& sboMask) == sboMask
  let lboKnown := (kb.mask &&& lboMask) == lboMask
  let boKnown  := (kb.mask &&& boMask) == boMask
  let saKnown  := (kb.mask &&& saMask) == saMask
  let resNonZero := ((kb.mask &&& kb.val) &&& wgmmaReservedMask64) != 0
  if !(ltKnown || sboKnown || lboKnown || resNonZero) then none
  else Id.run do
    let mut errs : Array String := #[]
    if !arch.supportsWgmma then
      errs := errs.push s!"wgmma.mma_async ({operand} desc) unsupported on {repr arch} (requires Hopper sm_90a)"
    if resNonZero then
      errs := errs.push s!"wgmma {operand} descriptor has non-zero reserved bit(s) (bits [15:14]/[31:30]/[48:46]/[61:52])"
    let modeOpt : Option TmaSwizzleMode :=
      if ltKnown then some (decodeWgmmaLayoutType (((kb.val >>> 62) &&& 0x3).toNat))
      else none
    let sboOpt : Option Nat :=
      if sboKnown then some ((((kb.val >>> 32) &&& 0x3FFF).toNat) <<< 4)
      else none
    let lboOpt : Option Nat :=
      if lboKnown then some ((((kb.val >>> 16) &&& 0x3FFF).toNat) <<< 4)
      else none
    let boOpt : Option Nat :=
      if boKnown then some (((kb.val >>> 49) &&& 0x7).toNat)
      else none
    let saOpt : Option Nat :=
      if saKnown then some (((kb.val &&& 0x3FFF).toNat) <<< 4)
      else none
    if let some sbo := sboOpt then
      if sbo == 0 then
        errs := errs.push s!"wgmma {operand} descriptor has SBO = 0 (stride_byte_offset must be > 0)"
    match modeOpt, boOpt with
    | some mode, some bo =>
        if !decide (validWgmmaBaseOffset mode bo) then
          errs := errs.push s!"wgmma {operand} descriptor base_offset={bo} invalid for {wgmmaSwizzleModeName mode}"
    | _, _ => pure ()
    let modeName := match modeOpt with
      | some m => wgmmaSwizzleModeName m
      | none => "UNKNOWN"
    return some {
      pc := pc, opcode := opcode, operand := operand, swizzleMode := modeName,
      lboBytes := lboOpt, sboBytes := sboOpt, baseOffset := boOpt, startAddrBytes := saOpt,
      kbMask := kb.mask, kbVal := kb.val,
      ok := errs.isEmpty, errors := errs, sourceFile := srcFile, sourceLine := srcLine
    }

/-- Validate all known fields of a sliced 64-bit Blackwell `tcgen05` `UMMA::SmemDescriptor`. -/
private def evaluateUmmaDescKb (arch : GpuArch) (pc : Nat) (opcode operand : String)
    (kb : KnownBits64) (srcFile : Option String) (srcLine : Option Nat) :
    Option PtxUmmaDescResult :=
  let ltMask  : UInt64 := 0xE000000000000000
  let sboMask : UInt64 := 0x00003FFF00000000
  let verMask : UInt64 := 0x0000C00000000000
  let lboMask : UInt64 := 0x000000003FFF0000
  let boMask  : UInt64 := 0x000E000000000000
  let saMask  : UInt64 := 0x0000000000003FFF
  let ltKnown  := (kb.mask &&& ltMask) == ltMask
  let sboKnown := (kb.mask &&& sboMask) == sboMask
  let verKnown := (kb.mask &&& verMask) == verMask
  let lboKnown := (kb.mask &&& lboMask) == lboMask
  let boKnown  := (kb.mask &&& boMask) == boMask
  let saKnown  := (kb.mask &&& saMask) == saMask
  let resNonZero := ((kb.mask &&& kb.val) &&& ummaReservedMask64) != 0
  if !(ltKnown || sboKnown || verKnown || lboKnown || resNonZero) then none
  else Id.run do
    let mut errs : Array String := #[]
    if !arch.supportsTcgen05 then
      errs := errs.push s!"tcgen05.mma ({operand} desc) unsupported on {repr arch} (requires Blackwell sm_100a/sm_103a)"
    if resNonZero then
      errs := errs.push s!"tcgen05 UMMA {operand} descriptor has non-zero reserved bit(s)"
    let verOpt : Option Nat :=
      if verKnown then some (((kb.val >>> 46) &&& 0x3).toNat) else none
    if let some v := verOpt then
      if v != 1 then
        errs := errs.push s!"tcgen05 UMMA {operand} descriptor version={v} != 1 (Blackwell requires bits [47:46] = 1)"
    let ltRawOpt : Option Nat :=
      if ltKnown then some (((kb.val >>> 61) &&& 0x7).toNat) else none
    let modeOpt : Option TmaSwizzleMode := ltRawOpt.bind decodeUmmaLayoutType?
    if let some ltRaw := ltRawOpt then
      if modeOpt.isNone then
        errs := errs.push s!"tcgen05 UMMA {operand} descriptor illegal layout_type={ltRaw} (valid: 0,1,2,4,6)"
    let sboOpt : Option Nat :=
      if sboKnown then some ((((kb.val >>> 32) &&& 0x3FFF).toNat) <<< 4) else none
    let lboOpt : Option Nat :=
      if lboKnown then some ((((kb.val >>> 16) &&& 0x3FFF).toNat) <<< 4) else none
    let boOpt : Option Nat :=
      if boKnown then some (((kb.val >>> 49) &&& 0x7).toNat) else none
    let saOpt : Option Nat :=
      if saKnown then some (((kb.val &&& 0x3FFF).toNat) <<< 4) else none
    if let some sbo := sboOpt then
      if sbo == 0 then
        errs := errs.push s!"tcgen05 UMMA {operand} descriptor has SBO = 0 (stride_byte_offset must be > 0)"
    match modeOpt, boOpt with
    | some mode, some bo =>
        if !decide (validUmmaBaseOffset mode bo) then
          errs := errs.push s!"tcgen05 UMMA {operand} descriptor base_offset={bo} invalid for {wgmmaSwizzleModeName mode}"
    | _, _ => pure ()
    let modeName := match modeOpt with
      | some m => wgmmaSwizzleModeName m
      | none =>
          match ltRawOpt with
          | some r => s!"ILLEGAL({r})"
          | none => "UNKNOWN"
    return some {
      pc := pc, opcode := opcode, operand := operand, swizzleMode := modeName,
      version := verOpt, lboBytes := lboOpt, sboBytes := sboOpt, baseOffset := boOpt,
      startAddrBytes := saOpt, kbMask := kb.mask, kbVal := kb.val,
      ok := errs.isEmpty, errors := errs, sourceFile := srcFile, sourceLine := srcLine
    }

structure PtxParamSiteResult where
  pc              : Nat
  opcode          : String
  accessBytes     : Nat
  accessWidth     : AccessWidth
  isStore         : Bool
  activeMask      : Nat
  activeLanes     : Nat
  inLoop          : Bool
  paramName       : String
  modulus         : Nat
  alignStep       : Nat
  verdict         : ParamVerdict
  precondition    : String
  goodResidues    : List Nat
  badResidues     : List Nat
  worstWay        : Nat
  worstWitness    : Option Nat
  sourceFile      : Option String := none
  sourceLine      : Option Nat := none
  kind            : AccessKind := .load
  affineColBase?    : Option (Nat × Nat) := none
  sampleGoodAddrs?  : Option (Nat × Array Nat) := none
  periodicityProved : Bool := true
  param2Name        : Option String := none
  deriving Repr

structure PtxKernelResult where
  name                 : String
  arch                 : String
  ptxLines             : Nat
  staticSmemBytes      : Nat
  localSpillOps        : Nat
  ldmatrixOps          : Nat
  stmatrixOps          : Nat
  wgmmaOps             : Nat
  wgmmaDescsChecked    : Nat := 0
  wgmmaDescsInvalid    : Nat := 0
  wgmmaDescReports     : Array PtxWgmmaDescResult := #[]
  tcgen05MmaOps        : Nat
  ummaDescsChecked     : Nat := 0
  ummaDescsInvalid     : Nat := 0
  ummaDescReports      : Array PtxUmmaDescResult := #[]
  tmaOps               : Nat
  tmemAllocCols        : Option Nat
  smemSitesTotal       : Nat
  smemSitesSliced      : Nat
  smemSitesBcf         : Nat
  smemSitesConf        : Nat
  smemSitesHotConf     : Nat
  maskedSites          : Nat
  sites                : Array PtxSiteResult
  errors               : Array String
  warnings             : Array String
  smemBoundsViolations : Nat := 0
  smemUninitReads      : Nat := 0
  globalMemOps         : Nat := 0
  sharedMemOps         : Nat := 0
  tmemCtaGroups        : Array String := #[]
  tmemMaxRowEnd        : Nat := 0
  tmemMaxColEnd        : Nat := 0
  smemAtomicOps        : Nat := 0
  smemAtomicContention : Nat := 0
  smemLayoutConflicts  : Nat := 0
  unresolvedGenericMemOps : Nat := 0
  globalSitesTotal     : Nat := 0
  globalSitesSliced    : Nat := 0
  globalSitesUncoalesced : Nat := 0
  globalSites          : Array PtxGlobalSiteResult := #[]
  assumptions          : Array String := #[]
  constAssumptions     : List (String × Nat) := []
  alignedAssumptions   : List (String × Nat) := []
  totalSmemWavefronts  : Nat := 0
  smemOpsB32           : Nat := 0
  smemOpsB64           : Nat := 0
  smemOpsB128          : Nat := 0
  ptxasFusedGroups     : Nat := 0
  parametricSites      : Array PtxParamSiteResult := #[]
  deriving Repr

private def smemLimitForArch (arch : String) : Nat :=
  let a := arch.toLower
  if hasSub a "90" || hasSub a "100" || hasSub a "103" then 228 * 1024
  else if hasSub a "86" || hasSub a "87" || hasSub a "89" || hasSub a "120" || hasSub a "121" then 100 * 1024
  else 164 * 1024

/-- Audit one parsed NVPTX `.entry` kernel natively in Lean 4 (zero Python). -/
def auditPtxKernel (k : ParsedPtxKernel) (arch : String := "sm_100a")
    (maxSmemSites : Nat := 512) (alignedArgs : List (String × Nat) := [])
    (constArgs : List (String × Nat) := []) : PtxKernelResult := Id.run do
  let smemLimit := smemLimitForArch arch
  let aLow := arch.toLower
  let isSm100 := hasSub aLow "100" || hasSub aLow "103"
  let isSm120 := hasSub aLow "120" || hasSub aLow "121"
  let isPreSm90 := hasSub aLow "70" || hasSub aLow "75" || hasSub aLow "80" || hasSub aLow "86" || hasSub aLow "87" || hasSub aLow "89"

  let mut localSpills := 0
  let mut ldmOps := 0
  let mut stmOps := 0
  let mut b256SmemOps := 0
  let mut b256GlobalOps := 0
  let mut wgmmaOps := 0
  let mut tc05MmaOps := 0
  let mut mmaSyncOps := 0
  let mut tmaOps := 0
  let mut globalMemOps := 0
  let mut sharedMemOps := 0
  let mut hasAsyncDma := false
  let mut hasAnySmemStore := false
  let mut tmemAllocs : Array Nat := #[]
  let mut tmemAllocCols1 : Array Nat := #[]
  let mut tmemDeallocCols1 : Array Nat := #[]
  let mut tmemAllocCols2 : Array Nat := #[]
  let mut tmemDeallocCols2 : Array Nat := #[]
  let mut hasAlloc1 := false
  let mut hasDealloc1 := false
  let mut hasOp1 := false
  let mut hasAlloc2 := false
  let mut hasDealloc2 := false
  let mut hasOp2 := false
  let mut regConstVal : Std.HashMap String Nat := {}
  let mut regConstColOff : Std.HashMap String Nat := {}
  let mut regConstRowMax : Std.HashMap String Nat := {}
  let mut regShl16 : Std.HashMap String Bool := {}
  let mut storePacks : Array TmemPacking := #[]
  let mut loadPacks : Array TmemPacking := #[]
  let mut storeCols := 0
  let mut loadCols := 0
  let mut maxEndCol := 0
  let mut maxEndRow := 0
  let mut hasTmemSt := false
  let mut hasTmemLd := false
  let mut syncState : TmemSyncState := {}
  let mut syncErrors : Array String := #[]

  let hasTcgen05 := k.insts.any fun ins => !ins.isLabel && ins.opcode.startsWith "tcgen05."

  let resolveConst? (tok : String) (consts : Std.HashMap String Nat) : Option Nat :=
    let t := trimS tok
    match parseNatHexDec? t with
    | some n => some n
    | none => consts[t]?

  for ins in k.insts do
    if ins.isLabel then
      -- Reset intra-block pendingSt hazard tracking across basic-block boundaries
      -- (warp-specialized PTX kernels place producer/epilogue warps in separate blocks).
      if hasTcgen05 then
        syncState := { syncState with pendingSt := false, pendingLd := false }
      continue
    let op := ins.opcode
    if hasTcgen05 && (op.startsWith "bra" || op == "ret" || op.startsWith "ret." || op == "exit") then
      syncState := { syncState with pendingSt := false, pendingLd := false }
    if op.startsWith "ld.local" || op.startsWith "st.local" then localSpills := localSpills + 1
    if op.startsWith "ldmatrix." then ldmOps := ldmOps + 1
    if op.startsWith "stmatrix." then stmOps := stmOps + 1
    if op.startsWith "ld.global" || op.startsWith "st.global" ||
       op.startsWith "ld.volatile.global" || op.startsWith "st.volatile.global" ||
       op.startsWith "cp.async" then
      globalMemOps := globalMemOps + 1
    if isExplicitSmemLoad op || isExplicitSmemStore op || isExplicitSmemAtomic op || isCpAsyncSmem op then
      sharedMemOps := sharedMemOps + 1
    if isExplicitSmemStore op || isExplicitSmemAtomic op then
      hasAnySmemStore := true
    if op.startsWith "cp.async" || op.startsWith "tcgen05." || op.startsWith "wgmma." ||
       op.startsWith "mbarrier." || op.startsWith "call" then
      hasAsyncDma := true
    if (op.startsWith "ld.shared" || op.startsWith "ld.volatile.shared" ||
        op.startsWith "st.shared" || op.startsWith "st.volatile.shared") && ptxAccessBytes op ≥ 32 then
      b256SmemOps := b256SmemOps + 1
    if (op.startsWith "ld.global" || op.startsWith "ld.volatile.global" ||
        op.startsWith "st.global" || op.startsWith "st.volatile.global") && ptxAccessBytes op ≥ 32 then
      b256GlobalOps := b256GlobalOps + 1
    if op.startsWith "wgmma.mma_async" then wgmmaOps := wgmmaOps + 1
    if hasTcgen05 && op.startsWith "tcgen05.mma." then tc05MmaOps := tc05MmaOps + 1
    if op.startsWith "mma.sync" then mmaSyncOps := mmaSyncOps + 1
    if op.startsWith "cp.async.bulk.tensor" then tmaOps := tmaOps + 1

    -- Track 32-bit integer constants & 2D TMEM `(row << 16 | col)` register bounds (Blackwell `tcgen05` only)
    if !hasTcgen05 then continue
    if let some dRaw := ins.dst then
      let d := trimS dRaw
      if op == "mov.b32" || op == "mov.u32" || op == "mov.s32" then
        if ins.srcs.size ≥ 1 then
          let s0 := trimS ins.srcs[0]!
          if let some cv := resolveConst? s0 regConstVal then
            regConstVal := regConstVal.insert d cv
            regConstColOff := regConstColOff.insert d (tmemAddrCol cv)
            regConstRowMax := regConstRowMax.insert d (tmemAddrRow cv)
            regShl16 := regShl16.erase d
          else
            regConstVal := regConstVal.erase d
            if let some c0 := regConstColOff[s0]? then
              regConstColOff := regConstColOff.insert d c0
            else regConstColOff := regConstColOff.erase d
            if let some r0 := regConstRowMax[s0]? then
              regConstRowMax := regConstRowMax.insert d r0
            else regConstRowMax := regConstRowMax.erase d
            if regShl16.getD s0 false then
              regShl16 := regShl16.insert d true
            else regShl16 := regShl16.erase d
      else if op == "shl.b32" && ins.srcs.size ≥ 2 then
        regConstVal := regConstVal.erase d
        let s0 := trimS ins.srcs[0]!
        if parseNatHexDec? ins.srcs[1]! == some 16 then
          regConstColOff := regConstColOff.insert d 0
          if let some cv := resolveConst? s0 regConstVal then
            regConstRowMax := regConstRowMax.insert d (cv % 65536)
            regShl16 := regShl16.erase d
          else
            regConstRowMax := regConstRowMax.erase d
            regShl16 := regShl16.insert d true
        else
          regConstColOff := regConstColOff.erase d
          regConstRowMax := regConstRowMax.erase d
          regShl16 := regShl16.erase d
      else if op == "and.b32" && ins.srcs.size ≥ 2 then
        regConstVal := regConstVal.erase d
        let s0 := trimS ins.srcs[0]!
        if let some mask := resolveConst? ins.srcs[1]! regConstVal then
          let mRow := tmemAddrRow mask
          let mCol := tmemAddrCol mask
          -- Only narrow a known row bound, or bound a dynamic `shl 16` warp row when
          -- the mask explicitly caps row < 128; ignore wide alignment masks like
          -- `(%tid.x << 16) & 0x03E00000` (mRow=992) emitted by nvcc for `tid.x & ~31`.
          if let some r0 := regConstRowMax[s0]? then
            regConstRowMax := regConstRowMax.insert d (min r0 mRow)
          else if regShl16.getD s0 false && mRow < SM100_MAX_TMEM_ROWS then
            regConstRowMax := regConstRowMax.insert d mRow
          else
            regConstRowMax := regConstRowMax.erase d
          if mCol == 0 then
            regConstColOff := regConstColOff.insert d 0
          else if let some c0 := regConstColOff[s0]? then
            regConstColOff := regConstColOff.insert d (min c0 mCol)
          else
            regConstColOff := regConstColOff.erase d
        else
          regConstRowMax := regConstRowMax.erase d
          regConstColOff := regConstColOff.erase d
        regShl16 := regShl16.erase d
      else if (op == "add.s32" || op == "add.u32" || op == "or.b32") && ins.srcs.size ≥ 2 then
        regConstVal := regConstVal.erase d
        regShl16 := regShl16.erase d
        let s0 := trimS ins.srcs[0]!
        let s1 := trimS ins.srcs[1]!
        if let some iv := resolveConst? s1 regConstVal then
          let isSelf := s0 == d
          if !isSelf then
            let baseC := regConstColOff.getD s0 0
            let addC := tmemAddrCol iv
            let baseR := regConstRowMax.getD s0 0
            let addR := tmemAddrRow iv
            let newC := if op == "or.b32" then baseC ||| addC else baseC + addC
            let newR := if op == "or.b32" then baseR ||| addR else baseR + addR
            if regConstColOff.contains s0 || addC > 0 then
              regConstColOff := regConstColOff.insert d newC
            if regConstRowMax.contains s0 || addR > 0 then
              regConstRowMax := regConstRowMax.insert d newR
          else
            -- Self-incrementing register (e.g. loop IV): do not accumulate unboundedly
            regConstColOff := regConstColOff.erase d
            regConstRowMax := regConstRowMax.erase d
        else if s0 != d && s1 != d then
          -- Combine e.g. `add.s32 %r251, %r669, %r673` where %r673 holds masked warp row `(tid<<16)&0x600000`
          if regConstRowMax.contains s0 || regConstRowMax.contains s1 then
            let r0 := regConstRowMax.getD s0 0
            let r1 := regConstRowMax.getD s1 0
            regConstRowMax := regConstRowMax.insert d (if op == "or.b32" then r0 ||| r1 else r0 + r1)
          else
            regConstRowMax := regConstRowMax.erase d
          if regConstColOff.contains s0 && regConstColOff.contains s1 then
            let c0 := regConstColOff.getD s0 0
            let c1 := regConstColOff.getD s1 0
            regConstColOff := regConstColOff.insert d (if op == "or.b32" then c0 ||| c1 else c0 + c1)
          else
            regConstColOff := regConstColOff.erase d
        else
          regConstColOff := regConstColOff.erase d
          regConstRowMax := regConstRowMax.erase d
      else
        -- Any other write to `d` (e.g. `ld.shared.u32 %r669, [tmem_base]`) clears stale constants
        regConstVal := regConstVal.erase d
        regConstColOff := regConstColOff.erase d
        regConstRowMax := regConstRowMax.erase d
        regShl16 := regShl16.erase d

    -- Track Blackwell `tcgen05` `cta_group::{1,2}` lifecycle & synchronization events
    let isGrp1 := hasSub op ".cta_group::1"
    let isGrp2 := hasSub op ".cta_group::2"
    if op.startsWith "tcgen05.alloc" then
      if isGrp1 then hasAlloc1 := true
      if isGrp2 then hasAlloc2 := true
      let (st', _) := stepTmemSync syncState .alloc
      syncState := st'
      if ins.srcs.size ≥ 2 then
        if let some n := resolveConst? ins.srcs[1]! regConstVal then
          tmemAllocs := tmemAllocs.push n
          if isGrp1 && !tmemAllocCols1.contains n then tmemAllocCols1 := tmemAllocCols1.push n
          if isGrp2 && !tmemAllocCols2.contains n then tmemAllocCols2 := tmemAllocCols2.push n
    if op.startsWith "tcgen05.dealloc" then
      if isGrp1 then hasDealloc1 := true
      if isGrp2 then hasDealloc2 := true
      let (st', err?) := stepTmemSync syncState .dealloc
      syncState := st'
      -- Only flag intra-block unwaited `tcgen05.st` before `dealloc` (missing alloc is checked globally below)
      if let some em := err? then
        if hasSub em "wait::st" then
          syncErrors := syncErrors.push em
      if ins.srcs.size ≥ 2 then
        if let some n := resolveConst? ins.srcs[1]! regConstVal then
          if isGrp1 && !tmemDeallocCols1.contains n then tmemDeallocCols1 := tmemDeallocCols1.push n
          if isGrp2 && !tmemDeallocCols2.contains n then tmemDeallocCols2 := tmemDeallocCols2.push n
    if op.startsWith "tcgen05.mma." || op.startsWith "tcgen05.cp." ||
       op.startsWith "tcgen05.commit." || op.startsWith "tcgen05.relinquish" then
      if isGrp1 then hasOp1 := true
      if isGrp2 then hasOp2 := true
    if op.startsWith "tcgen05.wait::ld" then
      let (st', _) := stepTmemSync syncState .waitLd
      syncState := st'
    if op.startsWith "tcgen05.wait::st" then
      let (st', _) := stepTmemSync syncState .waitSt
      syncState := st'
    if op.startsWith "tcgen05.fence::before_thread_sync" then
      let (st', _) := stepTmemSync syncState .fenceBeforeSync
      syncState := st'
    if op.startsWith "tcgen05.fence::after_thread_sync" then
      let (st', _) := stepTmemSync syncState .fenceAfterSync
      syncState := st'

    if op.startsWith "tcgen05.cp." then
      if let some cpCols := parseTmemCpCols? op then
        let colOff :=
          match ins.srcs.find? (fun s => (trimS s).startsWith "[") with
          | some tok =>
              let (br, bo) := parseAddrBracket tok
              let base := regConstColOff.getD br 0
              let sum : Int := Int.ofNat base + bo
              if sum > 0 then sum.toNat else 0
          | none => 0
        maxEndCol := max maxEndCol (colOff + cpCols)
    if (op.startsWith "tcgen05.ld." || op.startsWith "tcgen05.st.") && hasSub op ".b32" then
      if let (some shp, some mult) := (parseTmemShape? op, parseTmemMult? op) then
        let isSt := op.startsWith "tcgen05.st."
        let (st', _) := stepTmemSync syncState (if isSt then .st else .ld)
        syncState := st'
        let packing : TmemPacking :=
          if hasSub op ".pack::16b" || hasSub op ".unpack::16b" then .sparse16b else .packed
        let cols := tmemColsPerInstr shp mult packing
        let addrSrc? := ins.srcs.find? (fun s => (trimS s).startsWith "[")
        let (rowOff, colOff) :=
          match addrSrc? with
          | some tok =>
              let (br, bo) := parseAddrBracket tok
              let baseC := regConstColOff.getD br 0
              let baseR := regConstRowMax.getD br 0
              let sumC : Int := Int.ofNat baseC + bo
              (baseR, if sumC > 0 then sumC.toNat else 0)
          | none => (0, 0)
        maxEndCol := max maxEndCol (colOff + cols)
        maxEndRow := max maxEndRow (rowOff + shp.datapathRows)
        if isSt then
          hasTmemSt := true
          storeCols := storeCols + cols
          if !storePacks.contains packing then storePacks := storePacks.push packing
        else
          hasTmemLd := true
          loadCols := loadCols + cols
          if !loadPacks.contains packing then loadPacks := loadPacks.push packing

  let allocCols? : Option Nat :=
    if tmemAllocs.isEmpty then none else some (tmemAllocs.foldl max 0)

  let ctaSummary : TmemCtaGroupSummary := {
    hasAlloc1 := hasAlloc1, hasDealloc1 := hasDealloc1, hasOp1 := hasOp1,
    hasAlloc2 := hasAlloc2, hasDealloc2 := hasDealloc2, hasOp2 := hasOp2,
    allocCols1 := tmemAllocCols1.toList, deallocCols1 := tmemDeallocCols1.toList,
    allocCols2 := tmemAllocCols2.toList, deallocCols2 := tmemDeallocCols2.toList
  }
  let mut tmemCtaGroups : Array String := #[]
  if hasAlloc1 || hasDealloc1 || hasOp1 then tmemCtaGroups := tmemCtaGroups.push "cta_group::1"
  if hasAlloc2 || hasDealloc2 || hasOp2 then tmemCtaGroups := tmemCtaGroups.push "cta_group::2"

  let mut errors : Array String := #[]
  let mut warnings : Array String := #[]
  for se in syncErrors do
    errors := errors.push se
  if !checkTmemCtaGroupConsistent ctaSummary then
    if hasOp1 && !hasAlloc1 then
      errors := errors.push "tcgen05 cta_group::1 op without matching tcgen05.alloc.cta_group::1"
    if hasAlloc1 && !hasDealloc1 then
      errors := errors.push "tcgen05.alloc.cta_group::1 without matching tcgen05.dealloc.cta_group::1"
    if hasOp2 && !hasAlloc2 then
      errors := errors.push "tcgen05 cta_group::2 op without matching tcgen05.alloc.cta_group::2"
    if hasAlloc2 && !hasDealloc2 then
      errors := errors.push "tcgen05.alloc.cta_group::2 without matching tcgen05.dealloc.cta_group::2"
    if !tmemAllocCols1.isEmpty then
      for dc in tmemDeallocCols1 do
        if !tmemAllocCols1.contains dc then
          errors := errors.push s!"tcgen05.dealloc.cta_group::1 frees {dc} cols not matching alloc {tmemAllocCols1.toList}"
    if !tmemAllocCols2.isEmpty then
      for dc in tmemDeallocCols2 do
        if !tmemAllocCols2.contains dc then
          errors := errors.push s!"tcgen05.dealloc.cta_group::2 frees {dc} cols not matching alloc {tmemAllocCols2.toList}"
  let perInstrOnly := tc05MmaOps > 0
  let packMismatch := hasTmemSt && hasTmemLd && (storePacks != loadPacks)
  if packMismatch then
    if !perInstrOnly then
      errors := errors.push "tcgen05 st/ld packing mismatch"
    else
      warnings := warnings.push "tcgen05 st/ld packing differs (verify st=A-operand vs ld=FP16-D-accumulator)"
  if hasTmemSt && hasTmemLd && storeCols != loadCols && !perInstrOnly then
    errors := errors.push s!"TMEM column-span mismatch: store spans {storeCols} cols vs load spans {loadCols} cols"
  for ac in tmemAllocs do
    if ac > SM100_MAX_TMEM_COLS then
      errors := errors.push s!"tcgen05.alloc requests {ac} cols > SM100 hardware limit 512"
    else if !validTmemAllocCols ac then
      errors := errors.push s!"tcgen05.alloc requests {ac} cols (must be power-of-2 in 32/64/128/256/512)"
  if maxEndRow > SM100_MAX_TMEM_ROWS then
    errors := errors.push s!"TMEM 2D row OOB: row_end={maxEndRow} exceeds SM100 hardware limit 128"
  if maxEndCol > SM100_MAX_TMEM_COLS then
    errors := errors.push s!"TMEM per-instruction OOB: col_end={maxEndCol} exceeds SM100 hardware limit 512"
  if let some ac := allocCols? then
    if maxEndCol > ac then
      errors := errors.push s!"TMEM per-instruction OOB: col_end={maxEndCol} > alloc_cols={ac}"
    if !perInstrOnly then
      if storeCols > ac then errors := errors.push s!"TMEM store OOB: spans {storeCols} cols > alloc_cols={ac}"
      if loadCols > ac then errors := errors.push s!"TMEM load OOB: spans {loadCols} cols > alloc_cols={ac}"
  if k.staticSmem > smemLimit then
    errors := errors.push s!"static .shared {k.staticSmem}B exceeds {arch} SMEM capacity {smemLimit}B"
  if isSm120 && (tc05MmaOps > 0 || !tmemAllocs.isEmpty || hasTmemSt || hasTmemLd) then
    errors := errors.push s!"tcgen05 / TMEM instructions are unsupported on {arch} (GeForce Blackwell); requires datacenter sm_100a"
  if b256SmemOps > 0 then
    errors := errors.push s!"ld/st.shared.b256 / .v8.b32 instructions are unsupported on {arch} (PTX 8.8 256-bit load/store requires .global state space)"
  if !(isSm100 || isSm120) && b256GlobalOps > 0 then
    errors := errors.push s!"ld/st.global 256-bit (.v8.b32 / .v4.b64) instructions are unsupported on {arch}; requires Blackwell sm_100+/sm_120 (PTX 8.8)"
  if isPreSm90 && (tmaOps > 0 || wgmmaOps > 0 || tc05MmaOps > 0 || !tmemAllocs.isEmpty) then
    errors := errors.push s!"TMA / wgmma / tcgen05 instructions are unsupported on {arch} (requires sm_90a+)"
  if wgmmaOps > 0 && !(arch.toLower.startsWith "sm_90") && !isPreSm90 then
    errors := errors.push s!"wgmma.mma_async instructions are Hopper-only (unsupported on {arch}; requires sm_90a)"
  if wgmmaOps > 0 || tc05MmaOps > 0 then
    if let some ma := k.minLargeAlign then
      if ma < 128 then
        warnings := warnings.push s!"MMA kernel has large static .shared buffer with align={ma}B < 128B (verify swizzle alignment)"
  if localSpills > 0 then
    warnings := warnings.push s!"{localSpills} local-memory spill ops (ld.local/st.local)"

  -- CFG-aware SMEM symbolic slicing + Lean MaskedBankConflictFree + Bounds + Uninit-Read verification
  let cfg := buildPtxCfg k
  let loopIvs := detectLoopIvs k cfg
  let mut allDefs : Std.HashMap String (Array Nat) := {}
  for pc in [0:k.insts.size] do
    let ins := k.insts[pc]!
    if !ins.isLabel then
      if let some d0 := ins.dst then
        let d := trimS d0
        if d.contains '|' then
          for part in d.splitOn "|" do
            let p := trimS part
            if !p.isEmpty && p != "_" then
              let cur := allDefs.getD p #[]
              allDefs := allDefs.insert p (cur.push pc)
        else if let some elems := parsePtxRegTuple? d then
          for p in elems do
            if !p.isEmpty && p != "_" then
              let cur := allDefs.getD p #[]
              allDefs := allDefs.insert p (cur.push pc)
        else if !d.isEmpty then
          let cur := allDefs.getD d #[]
          allDefs := allDefs.insert d (cur.push pc)

  -- Target-buffer TMA alignment check: only flag static `.shared` buffers actually referenced by
  -- `cp.async.bulk.tensor` (or, if none resolve statically, only when ALL large `.shared` buffers
  -- in the kernel have `align < 16B`, avoiding false alarms on small `.align 1` scratch buffers).
  if tmaOps > 0 then
    let mut tmaBadAlign? : Option Nat := none
    let mut resolvedAnyTmaBuf := false
    for pcI in [0:k.insts.size] do
      let ins := k.insts[pcI]!
      if !ins.isLabel && ins.opcode.startsWith "cp.async.bulk.tensor" then
        let (sym?, _, _) := findSmemSymAndMultiWarp k cfg allDefs pcI
        if let some d := sym? then
          resolvedAnyTmaBuf := true
          if d.alignBytes < 16 then
            tmaBadAlign? := some (match tmaBadAlign? with | some m => min m d.alignBytes | none => d.alignBytes)
    match tmaBadAlign? with
    | some ba =>
        errors := errors.push s!"TMA target static .shared buffer has align={ba}B < 16B"
    | none =>
        if !resolvedAnyTmaBuf then
          let mut maxLargeAlign : Nat := 0
          let mut hasLarge := false
          for (_, d) in k.smemDecls.toList do
            if !d.isExtern && d.totalBytes ≥ 256 then
              hasLarge := true
              maxLargeAlign := max maxLargeAlign d.alignBytes
          if hasLarge && maxLargeAlign < 16 then
            errors := errors.push s!"TMA kernel has large static .shared buffer with align={maxLargeAlign}B < 16B"

  let mut hasExternSmem := false
  let mut totalLayoutBytes := k.staticSmem
  for (_, d) in k.smemDecls.toList do
    if d.isExtern then hasExternSmem := true
    else totalLayoutBytes := max totalLayoutBytes (d.baseOffset + d.totalBytes)

  if !hasAnySmemStore && !hasAsyncDma then
    for pcI in [0:k.insts.size] do
      let ins := k.insts[pcI]!
      if !ins.isLabel && isGenericMemOp ins.opcode then
        let op := ins.opcode
        if op.startsWith "st." || op.startsWith "atom." || op.startsWith "red." then
          if classifyGenericAddrSpace k cfg allDefs pcI == .shared then
            hasAnySmemStore := true
            break

  let trackUninit : Bool :=
    (!hasAsyncDma) && hasAnySmemStore && k.staticSmem > 0 &&
    totalLayoutBytes > 0 && totalLayoutBytes ≤ 65536
  let mut writtenBytes : Array Bool :=
    if trackUninit then Array.replicate totalLayoutBytes false else #[]
  let mut unknownStoreSeen := false
  let mut seenStore := false
  let mut seenBarrierAfterStore := false

  let mmaOps := wgmmaOps + tc05MmaOps + mmaSyncOps
  let mut sitesTotal := 0
  let mut sitesSliced := 0
  let mut sitesBcf := 0
  let mut sitesConf := 0
  let mut sitesHotConf := 0
  let mut maskedSites := 0
  let mut smemBoundsViolations := 0
  let mut smemUninitReads := 0
  let mut smemAtomicOps := 0
  let mut smemAtomicContention := 0
  let mut smemLayoutConflicts := 0
  let mut unresolvedGenericMemOps := 0
  let mut globalSitesTotal := 0
  let mut globalSitesSliced := 0
  let mut globalSitesUncoalesced := 0
  let mut globalSites : Array PtxGlobalSiteResult := #[]
  let mut sites : Array PtxSiteResult := #[]
  let mut parametricSites : Array PtxParamSiteResult := #[]
  let mut bbMaskCache : Std.HashMap (Nat × Nat) Nat := {}
  let mut sliceDefMemo : Std.HashMap Nat (Array SymPtxExpr) := {}
  let mut lastSliceKey : Array Nat × Nat := (#[], 0)

  for pcI in [0:k.insts.size] do
    let ins := k.insts[pcI]!
    if ins.isLabel then continue
    let op := ins.opcode
    if isBarrierOpcode op then
      if seenStore then seenBarrierAfterStore := true
      continue
    let mut siteKind? : Option AccessKind := none
    let mut isCpAsync := false
    if isExplicitSmemAtomic op then
      siteKind? := some .atomic
    else if isCpAsyncSmem op then
      siteKind? := some .store
      isCpAsync := true
    else if isExplicitSmemStore op then
      siteKind? := some .store
    else if isExplicitSmemLoad op then
      siteKind? := some .load
    else if isGenericMemOp op then
      match classifyGenericAddrSpace k cfg allDefs pcI with
      | .shared =>
          sharedMemOps := sharedMemOps + 1
          if op.startsWith "atom." || op.startsWith "red." then
            siteKind? := some .atomic
          else if op.startsWith "st." then
            siteKind? := some .store
          else
            siteKind? := some .load
      | .nonShared => pure ()
      | .unresolved =>
          unresolvedGenericMemOps := unresolvedGenericMemOps + 1
          if trackUninit && (op.startsWith "st." || op.startsWith "atom." || op.startsWith "red.") then
            seenStore := true
            unknownStoreSeen := true
    let some kind := siteKind? | continue
    if kind == .atomic then
      smemAtomicOps := smemAtomicOps + 1
    let isSt := kind == .store
    let writesSmem := kind == .store || kind == .atomic
    sitesTotal := sitesTotal + 1
    if sites.size ≥ maxSmemSites then
      if writesSmem && trackUninit then
        seenStore := true
        unknownStoreSeen := true
      continue
    -- Warp-specialization-aware active mask (with kernel-wide per-BB dominator cache):
    let mut siteWarpIdx : Nat := 0
    let (m0, bbc0) := computePtxActiveMaskCached k cfg allDefs bbMaskCache pcI constArgs 0
    bbMaskCache := bbc0
    let mut activeMask := m0
    if activeMask == 0 then
      for wi in [1:16] do
        let (mw, bbcW) := computePtxActiveMaskCached k cfg allDefs bbMaskCache pcI constArgs wi
        bbMaskCache := bbcW
        if mw != 0 then
          siteWarpIdx := wi
          activeMask := mw
          break
    let siteLoopOrder := enclosingLoopHeaders cfg pcI
    let curSliceKey := (siteLoopOrder, siteWarpIdx)
    if curSliceKey != lastSliceKey then
      sliceDefMemo := {}
      lastSliceKey := curSliceKey
    let (paths, nextDefMemo) :=
      extractPtxSymPathsCached k cfg allDefs loopIvs alignedArgs constArgs siteLoopOrder sliceDefMemo pcI 4 2048 siteWarpIdx
    sliceDefMemo := nextDefMemo
    let (symDecl?, usesMultiWarp, usesTidXWarp) :=
      if k.staticSmem > 0 || trackUninit then
        findSmemSymAndMultiWarp k cfg allDefs pcI
      else (none, false, false)
    let (ab, w) : (Nat × AccessWidth) :=
      if isCpAsync then cpAsyncAccessInfo op ins.srcs
      else (ptxAccessBytes op, ptxAccessWidth op)
    let activeLanes := popcount32 activeMask
    let laneLimit := min 32 (w.numPhases * w.lanesPerPhase)
    let inLp := if pcI < cfg.loopPcs.size then cfg.loopPcs[pcI]! else false
    let bbId := if pcI < cfg.pcToBb.size then cfg.pcToBb[pcI]! else 0
    let loopDepth :=
      if bbId < cfg.bbLoopDepth.size then cfg.bbLoopDepth[bbId]!
      else if inLp then 1 else 0
    let mut didSlice := false
    let mut normPaths : Array SymPtxExpr := #[]
    for exprRaw in paths do
      let exprNorm := normalizeRingStage exprRaw
      let expr := exprNorm.stripAligned128
      normPaths := normPaths.push expr
      if !expr.onlyLK then continue
      didSlice := true
      sitesSliced := sitesSliced + 1
      if activeLanes < 32 then maskedSites := maskedSites + 1
      let hadAlignedBase := (!exprNorm.onlyLK) && expr.onlyLK
      let hasK := expr.hasK
      let hasK2 := expr.hasK2
      let hasSt := expr.hasStage
      let hasExtraIv := expr.hasExtraIv
      let hasAnyIv := hasK || hasK2 || hasSt || hasExtraIv
      let affK? := if hasK then (if hasExtraIv then expr.affineIvStride? 0 else expr.affineKStride?) else none
      let affK2? := if hasK2 then (if hasExtraIv then expr.affineIvStride? 1 else expr.affineK2Stride?) else none
      let affSt? := if hasSt then expr.affineStageStride? else none
      let stageMod? := expr.detectStageMod?

      let nStage :=
        if !hasSt then 1
        else match expr.stageMod? with
          | some m => if m > 0 then min m 16 else 1
          | none   => 1

      let mut univK := false
      let mut ivStrides : List Nat := []
      let mut worstWay := 1
      let mut worstExcess := 0
      let mut misaligned := false
      let mut writeRace := false

      if !hasExtraIv then
        let mut p1 :=
          if !hasK then 1
          else match affK? with
            | some st => ptxPeriod128 st
            | none    => if hasK2 || hasSt then 32 else 128
        let mut p2 :=
          if !hasK2 then 1
          else match affK2? with
            | some st => ptxPeriod128 st
            | none    => 16
        let mut sweepCapped := false
        if p1 * p2 * nStage > 512 then
          sweepCapped := true
          if p2 > 8 then p2 := 8
          if p1 * p2 * nStage > 512 then
            p1 := max 1 (512 / max 1 (p2 * nStage))

        univK :=
          ((!hasK) || affK?.isSome) &&
          ((!hasK2) || affK2?.isSome) &&
          (!sweepCapped)

        ivStrides :=
          (match affK? with | some s => [s] | none => []) ++
          (match affK2? with | some s => [s] | none => [])

        for kv in [0:p1] do
          for k2v in [0:p2] do
            for stv in [0:nStage] do
              let mut addrs := Array.replicate 32 0
              for li in [0:laneLimit] do
                if activeMask.testBit li then
                  let a := expr.eval li kv k2v stv
                  addrs := addrs.set! li a
                  if ab > 1 && !misaligned && (a % ab != 0) then
                    misaligned := true
              let (_, mw, ex) := fastMaskedBankStatsArr kind w activeMask addrs
              if mw > worstWay then worstWay := mw
              if ex > worstExcess then worstExcess := ex
              if isSt && !writeRace then
                if !fastCheckMaskedWarpByteWriteRaceFreeArr w activeMask addrs then
                  writeRace := true
      else
        let slots := expr.ivSlots
        let slotInfos : Array (Nat × Option Nat × Nat) := slots.toArray.map fun sl =>
          let a? := expr.affineIvStride? sl
          let per := match a? with | some st => ptxPeriod128 st | none => 8
          (sl, a?, per)
        ivStrides := slotInfos.toList.filterMap (fun (_, a?, _) => a?)
        let prodOf (ps : Array Nat) : Nat := ps.foldl (· * ·) nStage
        let mut periods : Array Nat := slotInfos.map (fun (_, _, per) => max 1 per)
        let mut sweepCapped := false
        if prodOf periods > 512 then
          sweepCapped := true
          for cap in ([8, 4, 2, 1] : List Nat) do
            let mut idx := periods.size
            while idx > 0 && prodOf periods > 512 do
              idx := idx - 1
              if periods[idx]! > cap then
                periods := periods.set! idx cap
        univK := (!sweepCapped) && slots.all (fun sl => (expr.affineIvStride? sl).isSome)
        let tupleCount := periods.foldl (· * ·) 1
        let slotArr := slotInfos.map (fun (sl, _, _) => sl)
        let arrLen := (slotArr.foldl max 0) + 1
        for t in [0:tupleCount] do
          let mut ivArr := Array.replicate arrLen 0
          let mut rem := t
          for si in [0:slotArr.size] do
            let p := periods[si]!
            ivArr := ivArr.set! slotArr[si]! (rem % p)
            rem := rem / p
          for stv in [0:nStage] do
            let mut addrs := Array.replicate 32 0
            for li in [0:laneLimit] do
              if activeMask.testBit li then
                let a := expr.evalMulti li ivArr stv
                addrs := addrs.set! li a
                if ab > 1 && !misaligned && (a % ab != 0) then
                  misaligned := true
            let (_, mw, ex) := fastMaskedBankStatsArr kind w activeMask addrs
            if mw > worstWay then worstWay := mw
            if ex > worstExcess then worstExcess := ex
            if isSt && !writeRace then
              if !fastCheckMaskedWarpByteWriteRaceFreeArr w activeMask addrs then
                writeRace := true

      -- Static SMEM bounds verification (concrete / symbol-relative addresses only)
      let mut boundsOk := true
      let mut boundsViolationMaxEnd : Option Nat := none
      let mut wrapOob := false
      let (loBound, hiBound, allocBytes?) : (Nat × Nat × Option Nat) :=
        if exprNorm.onlyLK && !usesMultiWarp then
          match symDecl? with
          | some d => (d.baseOffset, d.baseOffset + d.totalBytes, some d.totalBytes)
          | none =>
              if !hasExternSmem && k.staticSmem > 0 then (0, k.staticSmem, some k.staticSmem)
              else (0, 0, none)
        else (0, 0, none)
      if let some allocSz := allocBytes? then
        let bK :=
          if !hasK then 1
          else match loopTripBoundForSlot? cfg loopIvs pcI 0 with
            | some tb => min tb 64
            | none    => 1
        let bK2 :=
          if !hasK2 then 1
          else match loopTripBoundForSlot? cfg loopIvs pcI 1 with
            | some tb => min tb 64
            | none    => 1
        let mut maxEndSeen := 0
        for kv in [0:bK] do
          for k2v in [0:bK2] do
            for stv in [0:nStage] do
              for li in [0:laneLimit] do
                if hli : li < 32 then
                  let l : Fin 32 := ⟨li, hli⟩
                  if laneActive32 activeMask l then
                    let a := exprNorm.eval li kv k2v stv
                    if a ≥ 0x80000000 && hiBound < 0x10000000 then
                      boundsOk := false
                      wrapOob := true
                    else if a < loBound then
                      boundsOk := false
                      maxEndSeen := max maxEndSeen (loBound - a)
                    else if a + ab > hiBound then
                      boundsOk := false
                      maxEndSeen := max maxEndSeen (a + ab - loBound)
        if !boundsOk then
          if hasUnresolvedPtxGuard k cfg pcI activeMask then
            boundsOk := true
            boundsViolationMaxEnd := none
            if wrapOob then
              warnings := warnings.push s!"Potential SMEM out-of-bounds wraparound (predicate-guarded) at pc={pcI} ({op}) in {allocSz}B buffer"
            else
              warnings := warnings.push s!"Potential SMEM out-of-bounds (predicate-guarded; verify lane bound) at pc={pcI} ({op}): max_end={maxEndSeen}B > alloc={allocSz}B"
          else
            smemBoundsViolations := smemBoundsViolations + 1
            if wrapOob then
              errors := errors.push s!"SMEM out-of-bounds wraparound/negative offset at pc={pcI} ({op}) in {allocSz}B buffer"
            else
              boundsViolationMaxEnd := some maxEndSeen
              errors := errors.push s!"SMEM out-of-bounds at pc={pcI} ({op}): max_end={maxEndSeen}B > alloc={allocSz}B"

      -- Cross-barrier read-before-write (uninitialized SMEM) verification
      let mut uninitRead := false
      if trackUninit then
        if writesSmem then
          seenStore := true
          if !exprNorm.onlyLK || usesMultiWarp || usesTidXWarp then
            unknownStoreSeen := true
          else
            let stK? := if !hasK then some 1 else loopTripBoundForSlot? cfg loopIvs pcI 0
            let stK2? := if !hasK2 then some 1 else loopTripBoundForSlot? cfg loopIvs pcI 1
            match stK?, stK2? with
            | some tk, some tk2 =>
                for kv in [0:min tk 256] do
                  for k2v in [0:min tk2 64] do
                    for stv in [0:nStage] do
                      for li in [0:laneLimit] do
                        if hli : li < 32 then
                          let l : Fin 32 := ⟨li, hli⟩
                          if laneActive32 activeMask l then
                            let a := exprNorm.eval li kv k2v stv
                            if a < writtenBytes.size then
                              let hi := min (a + ab) writtenBytes.size
                              for bi in [a:hi] do
                                writtenBytes := writtenBytes.set! bi true
            | _, _ =>
                unknownStoreSeen := true
        else
          if !unknownStoreSeen && exprNorm.onlyLK && !usesMultiWarp && (seenBarrierAfterStore || !seenStore) then
            let mut firstUninit? : Option Nat := none
            for stv in [0:nStage] do
              for li in [0:laneLimit] do
                if hli : li < 32 then
                  let l : Fin 32 := ⟨li, hli⟩
                  if laneActive32 activeMask l then
                    let a := exprNorm.eval li 0 0 stv
                    if a < writtenBytes.size && a + ab ≤ writtenBytes.size then
                      for bi in [a : a + ab] do
                        if !writtenBytes[bi]! then
                          uninitRead := true
                          if firstUninit?.isNone then firstUninit? := some bi
            if uninitRead then
              smemUninitReads := smemUninitReads + 1
              let uOff := firstUninit?.getD 0
              errors := errors.push s!"Uninitialized SMEM read at pc={pcI} ({op}): byte offset {uOff} not written before load"

      let bcf := worstWay ≤ 1
      let addrs0 : Array Nat :=
        if hasExtraIv then (Array.range 32).map (fun l => expr.evalMulti l #[] 0)
        else (Array.range 32).map (fun l => expr.eval l 0 0 0)
      if bcf then sitesBcf := sitesBcf + 1
      else
        sitesConf := sitesConf + 1
        if kind == .atomic then
          smemAtomicContention := smemAtomicContention + 1
        else
          smemLayoutConflicts := smemLayoutConflicts + 1
        if inLp && kind != .atomic then sitesHotConf := sitesHotConf + 1

      let (impactTier, priorityScore) : (String × Nat) :=
        if !boundsOk || uninitRead || misaligned || writeRace then
          ("correctness", 1000)
        else if worstWay ≤ 1 then
          ("clean", 0)
        else if kind == .atomic then
          ("atomic-contention", 5 + worstExcess)
        else if loopDepth == 0 then
          ("epilogue/init", 10 + worstExcess)
        else if globalMemOps ≥ 2 * sharedMemOps && mmaOps == 0 then
          ("likely-hbm-bound", 25 + worstExcess)
        else
          ("hot-loop", 100 * loopDepth + 10 * worstExcess)

      sites := sites.push {
        pc := pcI, opcode := op, accessBytes := ab, isStore := isSt,
        maxWay := worstWay, bankConflictFree := bcf,
        activeMask := activeMask, activeLanes := activeLanes,
        inLoop := inLp, hasLoopIv := hasAnyIv,
        universalLoopIv := univK, affineKStride? := affK?,
        sampleAddrs := addrs0,
        accessWidth := w,
        affineK2Stride? := affK2?,
        affineStageStride? := affSt?,
        ivStrides := ivStrides,
        stageMod := stageMod?,
        boundsOk := boundsOk,
        boundsViolationMaxEnd := boundsViolationMaxEnd,
        allocBytes := allocBytes?,
        uninitRead := uninitRead,
        misaligned := misaligned,
        writeRace := writeRace,
        sourceFile := ins.sourceFile,
        sourceLine := ins.sourceLine,
        loopDepth := loopDepth,
        excessWavefronts := worstExcess,
        impactTier := impactTier,
        priorityScore := priorityScore,
        hasAlignedBase := hadAlignedBase,
        certExpr? := some expr,
        kind := kind
      }
      break
    if !didSlice && parametricSites.size < 64 then
      let multiPath := normPaths.size > 1
      for expr in normPaths do
        -- Hard O(1) DAG-blowup guard: real parametric stride/offset expressions have
        -- tree size << 128; reject huge shared DAGs before running recursive AST passes!
        if symExprSizeBounded 129 expr > 128 then continue
        match expr.paramVars? with
        | some [pv] =>
            -- Skip lane-uniform partial branches from multi-path `selp`/CFG diamonds (e.g. clamping
            -- a data-dependent `ld.global` index against a uniform `ld.param` bound).
            if multiPath && !expr.hasL then continue
            let isPer := expr.isPeriodicMod256
            let kIters :=
              if !expr.hasK then 1
              else match expr.affineKStride? with
                | some st => min 8 (ptxPeriod128 st)
                | none => 4
            let alignReq := max 1 w.bytesPerAccess
            let cleanName := if pv.startsWith "param_" then (pv.drop 6).toString else pv
            let allAlignedAt (pVal : Nat) : Bool := Id.run do
              for li in [0:32] do
                if activeMask.testBit li then
                  if (expr.evalWithParam pv pVal li 0) % alignReq != 0 then return false
              return true
            let paramStep :=
              (([1, 2, 4, 8, 16] : List Nat).find? (fun s => allAlignedAt (128 + s))).getD (max 4 ab)
            let effPeriod : Nat :=
              if !isPer then 128
              else
                let mulG := min 128 (expr.paramMulPow2 pv)
                let baseP := max paramStep (128 / max 1 mulG)
                if expr.isAdditiveUniformInParam pv then
                  if mulG ≥ 4 then paramStep else min baseP (max paramStep 4)
                else baseP
            let maxSamp := if isPer then 128 else 16
            let analysis := analyzeNvidiaSymbolicParamLoop cleanName kind w activeMask
              (fun pVal kVal l => expr.evalWithParam pv pVal l.val kVal) paramStep kIters effPeriod maxSamp
            let preStr :=
              if isPer then analysis.precondition
              else analysis.precondition ++ " (bounded sample — non-periodic op on param)"
            -- Detect exact affine column-stride form `base + l * (p * scale)` for universal `∀ p` certs
            -- (only sound when periodicity is syntactically proved and `k`-independent)
            let affCol? : Option (Nat × Nat) :=
              if isPer && !expr.hasK && expr.hasL then
                let base0 := expr.evalWithParam pv 128 0 0
                let v128 := expr.evalWithParam pv 128 1 0
                let v129 := expr.evalWithParam pv 129 1 0
                if v129 > v128 then
                  let sc := v129 - v128
                  let ok := Id.run do
                    for pvTest in ([128, 129, 132, 136] : List Nat) do
                      for li in [0:32] do
                        if expr.evalWithParam pv pvTest li 0 != (base0 + li * (pvTest * sc)) % 0x100000000 then
                          return false
                    return true
                  if ok then some (base0, sc) else none
                else none
              else none
            let goodSample? : Option (Nat × Array Nat) :=
              match analysis.goodResidues.head? with
              | some r0 =>
                  let p0 := r0 + analysis.modulus
                  some (p0, (Array.range 32).map fun l => expr.evalWithParam pv p0 l 0)
              | none => none
            parametricSites := parametricSites.push {
              pc := pcI, opcode := op, accessBytes := ab, accessWidth := w,
              isStore := isSt, activeMask := activeMask, activeLanes := activeLanes,
              inLoop := inLp, paramName := analysis.paramName,
              modulus := analysis.modulus, alignStep := analysis.alignStep,
              verdict := analysis.verdict, precondition := preStr,
              goodResidues := analysis.goodResidues, badResidues := analysis.badResidues,
              worstWay := analysis.worstWay, worstWitness := analysis.worstWitness,
              sourceFile := ins.sourceFile, sourceLine := ins.sourceLine,
              kind := kind, affineColBase? := affCol?, sampleGoodAddrs? := goodSample?,
              periodicityProved := isPer, param2Name := none
            }
            break
        | some [pv1, pv2] =>
            if multiPath && !expr.hasL then continue
            let isPer := expr.isPeriodicMod256
            let kIters :=
              if !expr.hasK then 1
              else match expr.affineKStride? with
                | some st => min 4 (ptxPeriod128 st)
                | none => 4
            let alignReq := max 1 w.bytesPerAccess
            let clean1 := if pv1.startsWith "param_" then (pv1.drop 6).toString else pv1
            let clean2 := if pv2.startsWith "param_" then (pv2.drop 6).toString else pv2
            let aligned1 (v : Nat) : Bool := Id.run do
              for li in [0:32] do
                if activeMask.testBit li then
                  if (expr.evalWithParam2 pv1 pv2 v 128 li 0) % alignReq != 0 then return false
              return true
            let aligned2 (v : Nat) : Bool := Id.run do
              for li in [0:32] do
                if activeMask.testBit li then
                  if (expr.evalWithParam2 pv1 pv2 128 v li 0) % alignReq != 0 then return false
              return true
            let step1 := (([1, 2, 4, 8, 16] : List Nat).find? (fun s => aligned1 (128 + s))).getD (max 4 ab)
            let step2 := (([1, 2, 4, 8, 16] : List Nat).find? (fun s => aligned2 (128 + s))).getD (max 4 ab)
            let effP1 : Nat :=
              if !isPer then 128
              else
                let g1 := min 128 (expr.paramMulPow2 pv1)
                let bp := max step1 (128 / max 1 g1)
                if expr.isAdditiveUniformInParam pv1 then (if g1 ≥ 4 then step1 else min bp (max step1 4))
                else bp
            let effP2 : Nat :=
              if !isPer then 128
              else
                let g2 := min 128 (expr.paramMulPow2 pv2)
                let bp := max step2 (128 / max 1 g2)
                if expr.isAdditiveUniformInParam pv2 then (if g2 ≥ 4 then step2 else min bp (max step2 4))
                else bp
            let maxAx := if isPer then 16 else 4
            let a2 := analyzeNvidiaSymbolicParam2 clean1 clean2 kind w activeMask
              (fun v1 v2 kVal l => expr.evalWithParam2 pv1 pv2 v1 v2 l.val kVal) step1 step2 kIters effP1 effP2 maxAx
            let preStr :=
              if isPer then a2.precondition
              else a2.precondition ++ " (bounded sample — non-periodic op on param)"
            parametricSites := parametricSites.push {
              pc := pcI, opcode := op, accessBytes := ab, accessWidth := w,
              isStore := isSt, activeMask := activeMask, activeLanes := activeLanes,
              inLoop := inLp, paramName := clean1,
              modulus := a2.modulus, alignStep := a2.step1,
              verdict := a2.verdict, precondition := preStr,
              goodResidues := [], badResidues := [],
              worstWay := a2.worstWay, worstWitness := a2.worstWitness.map Prod.fst,
              sourceFile := ins.sourceFile, sourceLine := ins.sourceLine,
              kind := kind, affineColBase? := none, sampleGoodAddrs? := none,
              periodicityProved := isPer, param2Name := some clean2
            }
            break
        | _ => pure ()
    if !didSlice && writesSmem && trackUninit then
      seenStore := true
      unknownStoreSeen := true

  -- Global-memory 32-byte L2 sector coalescing analysis (non-failing; surfaced via `--check-global` / JSON)
  for pcI in [0:k.insts.size] do
    let ins := k.insts[pcI]!
    if ins.isLabel then continue
    let op := ins.opcode
    let isGlobLd := op.startsWith "ld.global" || op.startsWith "ld.volatile.global"
    let isGlobSt := op.startsWith "st.global" || op.startsWith "st.volatile.global"
    if !isGlobLd && !isGlobSt then continue
    globalSitesTotal := globalSitesTotal + 1
    if globalSites.size ≥ 32 then continue
    let gLoopOrder := enclosingLoopHeaders cfg pcI
    let gSliceKey := (gLoopOrder, 0)
    if gSliceKey != lastSliceKey then
      sliceDefMemo := {}
      lastSliceKey := gSliceKey
    let (paths, nextDefMemo) :=
      extractPtxSymPathsCached k cfg allDefs loopIvs alignedArgs constArgs gLoopOrder sliceDefMemo pcI 2 512 0
    sliceDefMemo := nextDefMemo
    let ab := ptxAccessBytes op
    let inLp := if pcI < cfg.loopPcs.size then cfg.loopPcs[pcI]! else false
    for exprRaw in paths do
      let expr := (normalizeRingStage exprRaw).stripAligned128
      if !expr.onlyLK then continue
      let (activeMask, bbcG) := computePtxActiveMaskCached k cfg allDefs bbMaskCache pcI constArgs 0
      bbMaskCache := bbcG
      let activeLanes := popcount32 activeMask
      globalSitesSliced := globalSitesSliced + 1
      let mut sectors : Std.HashSet Nat := {}
      for li in [0:32] do
        if hli : li < 32 then
          let l : Fin 32 := ⟨li, hli⟩
          if laneActive32 activeMask l then
            let a := expr.eval li 0 0 0
            let s0 := a / 32
            let s1 := (a + max 1 ab - 1) / 32
            for sec in [s0 : s1 + 1] do
              sectors := sectors.insert sec
      let distinct := sectors.size
      let ideal := max 1 ((max 1 activeLanes * max 1 ab + 31) / 32)
      let coal := distinct ≤ ideal
      if !coal then globalSitesUncoalesced := globalSitesUncoalesced + 1
      globalSites := globalSites.push {
        pc := pcI, opcode := op, accessBytes := ab, isStore := isGlobSt,
        distinctSectors32 := distinct, idealSectors32 := ideal, coalesced := coal,
        inLoop := inLp, sourceFile := ins.sourceFile, sourceLine := ins.sourceLine
      }
      break

  -- Hopper `wgmma.mma_async` 64-bit matrix descriptor verification (A/B SMEM descriptors)
  let mut wgmmaDescReports : Array PtxWgmmaDescResult := #[]
  let mut wgmmaDescsChecked : Nat := 0
  let mut wgmmaDescsInvalid : Nat := 0
  let mut kbMemo : Std.HashMap Nat KnownBits64 := {}
  if wgmmaOps > 0 then
    let gArch := gpuArchFromPtxStr arch
    for pcI in [0:k.insts.size] do
      let ins := k.insts[pcI]!
      if !ins.isLabel && ins.opcode.startsWith "wgmma.mma_async" then
        if ins.srcs.size ≥ 2 then
          let t := trimS ins.srcs[1]!
          if !t.isEmpty && !t.startsWith "{" then
            let ((kb, _), memo') := (slicePtxKnownBits64M k cfg allDefs t pcI 0 []).run kbMemo
            kbMemo := memo'
            if let some rep := evaluateWgmmaDescKb gArch pcI ins.opcode "A" kb ins.sourceFile ins.sourceLine then
              wgmmaDescsChecked := wgmmaDescsChecked + 1
              if !rep.ok then
                wgmmaDescsInvalid := wgmmaDescsInvalid + 1
                for e in rep.errors do
                  errors := errors.push s!"pc={pcI}: {e}"
              wgmmaDescReports := wgmmaDescReports.push rep
        if ins.srcs.size ≥ 3 then
          let t := trimS ins.srcs[2]!
          if !t.isEmpty && !t.startsWith "{" then
            let ((kb, _), memo') := (slicePtxKnownBits64M k cfg allDefs t pcI 0 []).run kbMemo
            kbMemo := memo'
            if let some rep := evaluateWgmmaDescKb gArch pcI ins.opcode "B" kb ins.sourceFile ins.sourceLine then
              wgmmaDescsChecked := wgmmaDescsChecked + 1
              if !rep.ok then
                wgmmaDescsInvalid := wgmmaDescsInvalid + 1
                for e in rep.errors do
                  errors := errors.push s!"pc={pcI}: {e}"
              wgmmaDescReports := wgmmaDescReports.push rep

  -- Blackwell `tcgen05.mma` 64-bit `UMMA::SmemDescriptor` verification (A/B SMEM descriptors)
  let mut ummaDescReports : Array PtxUmmaDescResult := #[]
  let mut ummaDescsChecked : Nat := 0
  let mut ummaDescsInvalid : Nat := 0
  if tc05MmaOps > 0 then
    let gArch := gpuArchFromPtxStr arch
    for pcI in [0:k.insts.size] do
      let ins := k.insts[pcI]!
      if !ins.isLabel && ins.opcode.startsWith "tcgen05.mma" then
        if ins.srcs.size ≥ 2 then
          let t := trimS ins.srcs[1]!
          if !t.isEmpty && !t.startsWith "[" && !t.startsWith "{" then
            let ((kb, _), memo') := (slicePtxKnownBits64M k cfg allDefs t pcI 0 []).run kbMemo
            kbMemo := memo'
            if let some rep := evaluateUmmaDescKb gArch pcI ins.opcode "A" kb ins.sourceFile ins.sourceLine then
              ummaDescsChecked := ummaDescsChecked + 1
              if !rep.ok then
                ummaDescsInvalid := ummaDescsInvalid + 1
                for e in rep.errors do
                  errors := errors.push s!"pc={pcI}: {e}"
              ummaDescReports := ummaDescReports.push rep
        if ins.srcs.size ≥ 3 then
          let t := trimS ins.srcs[2]!
          if !t.isEmpty && !t.startsWith "[" && !t.startsWith "{" then
            let ((kb, _), memo') := (slicePtxKnownBits64M k cfg allDefs t pcI 0 []).run kbMemo
            kbMemo := memo'
            if let some rep := evaluateUmmaDescKb gArch pcI ins.opcode "B" kb ins.sourceFile ins.sourceLine then
              ummaDescsChecked := ummaDescsChecked + 1
              if !rep.ok then
                ummaDescsInvalid := ummaDescsInvalid + 1
                for e in rep.errors do
                  errors := errors.push s!"pc={pcI}: {e}"
              ummaDescReports := ummaDescReports.push rep

  -- Post-pass: detect contiguous same-BB `ld/st.shared.b32` groups that `ptxas` fuses into
  -- `LDS.64`/`STS.64` (2-wide, 8B-aligned) or `LDS.128`/`STS.128` (4-wide, 16B-aligned),
  -- evaluate bank conflicts at the fused vector width, and compute exact effective SMEM wavefronts.
  let noBarrierOrAliasBetween (pcA pcB : Nat) (kind : AccessKind) : Bool := Id.run do
    let lo := min pcA pcB
    let hi := max pcA pcB
    for p in [lo + 1 : hi] do
      let pi := k.insts[p]!
      if pi.isLabel then return false
      if isBarrierOpcode pi.opcode then return false
      if isExplicitSmemAtomic pi.opcode then return false
      if kind == .load && isExplicitSmemStore pi.opcode then return false
      if kind == .store && isExplicitSmemLoad pi.opcode then return false
    return true
  let addrsShiftedBy (baseA candA : Array Nat) (mask : Nat) (delta : Nat) : Bool := Id.run do
    if baseA.size < 32 || candA.size < 32 then return false
    for l in [0:32] do
      if mask.testBit l then
        if (baseA[l]! + delta) % 0x100000000 != candA[l]! % 0x100000000 then
          return false
    return true
  let addrsAlignedTo (addrs : Array Nat) (mask : Nat) (al : Nat) : Bool := Id.run do
    if addrs.size < 32 || al == 0 then return false
    for l in [0:32] do
      if mask.testBit l then
        if addrs[l]! % al != 0 then return false
    return true
  let mut fusedMember : Array Bool := Array.replicate sites.size false
  let mut ptxasFusedGroups : Nat := 0
  let mut totalSmemWavefronts : Nat := 0
  let mut smemOpsB32 : Nat := 0
  let mut smemOpsB64 : Nat := 0
  let mut smemOpsB128 : Nat := 0
  for i in [0:sites.size] do
    if fusedMember[i]! then continue
    let si := sites[i]!
    if si.accessWidth == .b32 && (si.kind == .load || si.kind == .store) &&
       si.sampleAddrs.size == 32 && si.pc < cfg.pcToBb.size then
      let bb0 := cfg.pcToBb[si.pc]!
      let findOffsetIdx (delta : Nat) : Option Nat := Id.run do
        for j in [i + 1 : sites.size] do
          if fusedMember[j]! then continue
          let sj := sites[j]!
          if sj.pc ≥ cfg.pcToBb.size || cfg.pcToBb[sj.pc]! != bb0 then continue
          if sj.kind != si.kind || sj.accessWidth != .b32 || sj.activeMask != si.activeMask then continue
          if sj.sampleAddrs.size != 32 then continue
          if addrsShiftedBy si.sampleAddrs sj.sampleAddrs si.activeMask delta &&
             noBarrierOrAliasBetween si.pc sj.pc si.kind then
            return some j
        return none
      let try4? : Option (Array Nat) :=
        if addrsAlignedTo si.sampleAddrs si.activeMask 16 then
          match findOffsetIdx 4, findOffsetIdx 8, findOffsetIdx 12 with
          | some j1, some j2, some j3 => some #[i, j1, j2, j3]
          | _, _, _ => none
        else none
      let try2? : Option (Array Nat) :=
        if addrsAlignedTo si.sampleAddrs si.activeMask 8 then
          match findOffsetIdx 4 with
          | some j1 => some #[i, j1]
          | none => none
        else none
      match try4?, try2? with
      | some idxs, _ =>
          let fusedW : AccessWidth := .b128
          let (fBcf, fMw, fEx) := fastMaskedBankStats si.kind fusedW si.activeMask (fun l => si.sampleAddrs[l.val]!)
          ptxasFusedGroups := ptxasFusedGroups + 1
          smemOpsB128 := smemOpsB128 + 1
          totalSmemWavefronts := totalSmemWavefronts + (fusedW.numPhases + fEx)
          let mut anyConfScalar := false
          for idx in idxs do
            fusedMember := fusedMember.set! idx true
            let sm := sites[idx]!
            if !sm.bankConflictFree then anyConfScalar := true
            let (newTier, newScore) :=
              if !sm.bankConflictFree && fBcf then ("likely-ptxas-fused", 5)
              else (sm.impactTier, sm.priorityScore)
            sites := sites.set! idx {
              sm with
              ptxasFusedWidth? := some fusedW,
              ptxasFusedMaxWay? := some fMw,
              impactTier := newTier,
              priorityScore := newScore
            }
          if anyConfScalar && fBcf then
            warnings := warnings.push s!"4 contiguous `{si.opcode}` sites starting at pc={si.pc} are 1-way conflict-free if ptxas fuses to 128-bit (STS.128/LDS.128); verify in SASS/ncu"
          continue
      | none, some idxs =>
          let fusedW : AccessWidth := .b64
          let (fBcf, fMw, fEx) := fastMaskedBankStats si.kind fusedW si.activeMask (fun l => si.sampleAddrs[l.val]!)
          ptxasFusedGroups := ptxasFusedGroups + 1
          smemOpsB64 := smemOpsB64 + 1
          totalSmemWavefronts := totalSmemWavefronts + (fusedW.numPhases + fEx)
          let mut anyConfScalar := false
          for idx in idxs do
            fusedMember := fusedMember.set! idx true
            let sm := sites[idx]!
            if !sm.bankConflictFree then anyConfScalar := true
            let (newTier, newScore) :=
              if !sm.bankConflictFree && fBcf then ("likely-ptxas-fused", 5)
              else (sm.impactTier, sm.priorityScore)
            sites := sites.set! idx {
              sm with
              ptxasFusedWidth? := some fusedW,
              ptxasFusedMaxWay? := some fMw,
              impactTier := newTier,
              priorityScore := newScore
            }
          if anyConfScalar && fBcf then
            warnings := warnings.push s!"2 contiguous `{si.opcode}` sites starting at pc={si.pc} are 1-way conflict-free if ptxas fuses to 64-bit (STS.64/LDS.64); verify in SASS/ncu"
          continue
      | none, none => pure ()
    -- Unfused site: count directly by native width
    totalSmemWavefronts := totalSmemWavefronts + si.totalWavefronts
    match si.accessWidth with
    | .b8 | .b16 | .b32 => smemOpsB32 := smemOpsB32 + 1
    | .b64 => smemOpsB64 := smemOpsB64 + 1
    | .b128 | .b256 | .ldmatrix_x1 | .ldmatrix_x2 | .ldmatrix_x4 => smemOpsB128 := smemOpsB128 + 1

  let assumptions : Array String :=
    (constArgs.map (fun p => s!"{p.1}={p.2}") ++
     alignedArgs.map (fun p => s!"{p.1}%{p.2}=0")).toArray

  return {
    name := k.name, arch := arch, ptxLines := k.rawLines.size,
    staticSmemBytes := k.staticSmem, localSpillOps := localSpills,
    ldmatrixOps := ldmOps, stmatrixOps := stmOps, wgmmaOps := wgmmaOps,
    wgmmaDescsChecked := wgmmaDescsChecked, wgmmaDescsInvalid := wgmmaDescsInvalid,
    wgmmaDescReports := wgmmaDescReports,
    tcgen05MmaOps := tc05MmaOps,
    ummaDescsChecked := ummaDescsChecked, ummaDescsInvalid := ummaDescsInvalid,
    ummaDescReports := ummaDescReports,
    tmaOps := tmaOps, tmemAllocCols := allocCols?,
    smemSitesTotal := sitesTotal, smemSitesSliced := sitesSliced,
    smemSitesBcf := sitesBcf, smemSitesConf := sitesConf,
    smemSitesHotConf := sitesHotConf, maskedSites := maskedSites,
    sites := sites, errors := errors, warnings := warnings,
    smemBoundsViolations := smemBoundsViolations,
    smemUninitReads := smemUninitReads,
    globalMemOps := globalMemOps,
    sharedMemOps := sharedMemOps,
    tmemCtaGroups := tmemCtaGroups,
    tmemMaxRowEnd := maxEndRow,
    tmemMaxColEnd := maxEndCol,
    smemAtomicOps := smemAtomicOps,
    smemAtomicContention := smemAtomicContention,
    smemLayoutConflicts := smemLayoutConflicts,
    unresolvedGenericMemOps := unresolvedGenericMemOps,
    globalSitesTotal := globalSitesTotal,
    globalSitesSliced := globalSitesSliced,
    globalSitesUncoalesced := globalSitesUncoalesced,
    globalSites := globalSites,
    assumptions := assumptions,
    constAssumptions := constArgs,
    alignedAssumptions := alignedArgs,
    totalSmemWavefronts := totalSmemWavefronts,
    smemOpsB32 := smemOpsB32,
    smemOpsB64 := smemOpsB64,
    smemOpsB128 := smemOpsB128,
    ptxasFusedGroups := ptxasFusedGroups,
    parametricSites := parametricSites
  }

/-- Audit an entire NVPTX module natively in Lean 4 (parallelized across kernels, with optional
    pre-audit vendor-kernel filtering to skip CUB/Thrust templates before slicing). -/
def auditPtxTextFiltered (ptx : String) (arch : String := "sm_100a") (maxSmemSites : Nat := 512)
    (alignedArgs : List (String × Nat) := [])
    (constArgs : List (String × Nat) := [])
    (firstPartyOnly : Bool := false) :
    Array PtxKernelResult × Nat :=
  let (rawEntries, globalSmem, fileTable) := scanPtxRawEntries ptx
  let selected :=
    if firstPartyOnly then rawEntries.filter (fun (nm, _) => !isVendorMangledKernel nm)
    else rawEntries
  let omitted := rawEntries.size - selected.size
  let res := parallelMapBalanced selected (fun (_, body) => body.size) fun (nm, body) =>
    let k := parsePtxKernelBody nm body globalSmem fileTable
    auditPtxKernel k arch maxSmemSites alignedArgs constArgs
  (res, omitted)

/-- Audit an entire NVPTX module natively in Lean 4 (zero Python). -/
def auditPtxText (ptx : String) (arch : String := "sm_100a") (maxSmemSites : Nat := 512)
    (alignedArgs : List (String × Nat) := [])
    (constArgs : List (String × Nat) := []) :
    Array PtxKernelResult :=
  (auditPtxTextFiltered ptx arch maxSmemSites alignedArgs constArgs false).1

/-! ### 7. JSON Serializer for Native CLI Output -/

private abbrev ptxJsonStr := jsonStr

private def accessKindStr : AccessKind → String
  | .load   => "load"
  | .store  => "store"
  | .atomic => "atomic"

private def ptxWidthStr : AccessWidth → String
  | .b8 => "b8" | .b16 => "b16" | .b32 => "b32" | .b64 => "b64"
  | .b128 => "b128" | .b256 => "b256"
  | .ldmatrix_x1 => "ldmatrix_x1" | .ldmatrix_x2 => "ldmatrix_x2" | .ldmatrix_x4 => "ldmatrix_x4"

private def ptxSiteToJson (s : PtxSiteResult) : String :=
  let srcFileJson := match s.sourceFile with | some f => ptxJsonStr f | none => "null"
  let srcLineJson := match s.sourceLine with | some ln => toString ln | none => "null"
  let stageModJson := match s.stageMod with | some m => toString m | none => "null"
  let ivStridesJson := "[" ++ String.intercalate "," (s.ivStrides.map toString) ++ "]"
  let fusedWJson := match s.ptxasFusedWidth? with | some w => ptxJsonStr (ptxWidthStr w) | none => "null"
  let fusedMwJson := match s.ptxasFusedMaxWay? with | some m => toString m | none => "null"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{s.pc}",
    s!"\"opcode\":{ptxJsonStr s.opcode}",
    s!"\"access_bytes\":{s.accessBytes}",
    s!"\"is_store\":{s.isStore}",
    s!"\"access_kind\":{ptxJsonStr (accessKindStr s.kind)}",
    s!"\"max_way\":{s.maxWay}",
    s!"\"excess_wavefronts\":{s.excessWavefronts}",
    s!"\"total_wavefronts\":{s.totalWavefronts}",
    s!"\"bank_conflict_free\":{s.bankConflictFree}",
    s!"\"ptxas_fused_width\":{fusedWJson}",
    s!"\"ptxas_fused_max_way\":{fusedMwJson}",
    s!"\"active_mask\":{s.activeMask}",
    s!"\"active_lanes\":{s.activeLanes}",
    s!"\"in_loop\":{s.inLoop}",
    s!"\"has_loop_iv\":{s.hasLoopIv}",
    s!"\"source_file\":{srcFileJson}",
    s!"\"source_line\":{srcLineJson}",
    s!"\"loop_depth\":{s.loopDepth}",
    s!"\"impact_tier\":{ptxJsonStr s.impactTier}",
    s!"\"priority_score\":{s.priorityScore}",
    s!"\"bounds_ok\":{s.boundsOk}",
    s!"\"uninit_read\":{s.uninitRead}",
    s!"\"misaligned\":{s.misaligned}",
    s!"\"write_race\":{s.writeRace}",
    s!"\"iv_strides\":{ivStridesJson}",
    s!"\"stage_mod\":{stageModJson}",
    "\"lean_verified\":true"
  ] ++ "}"

private def ptxGlobalSiteToJson (g : PtxGlobalSiteResult) : String :=
  let srcFileJson := match g.sourceFile with | some f => ptxJsonStr f | none => "null"
  let srcLineJson := match g.sourceLine with | some ln => toString ln | none => "null"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{g.pc}",
    s!"\"opcode\":{ptxJsonStr g.opcode}",
    s!"\"access_bytes\":{g.accessBytes}",
    s!"\"is_store\":{g.isStore}",
    s!"\"distinct_sectors_32b\":{g.distinctSectors32}",
    s!"\"ideal_sectors_32b\":{g.idealSectors32}",
    s!"\"coalesced\":{g.coalesced}",
    s!"\"in_loop\":{g.inLoop}",
    s!"\"source_file\":{srcFileJson}",
    s!"\"source_line\":{srcLineJson}"
  ] ++ "}"

private def optNatJson : Option Nat → String
  | some n => toString n
  | none => "null"

private def ptxWgmmaDescToJson (w : PtxWgmmaDescResult) : String :=
  let srcFileJson := match w.sourceFile with | some sf => ptxJsonStr sf | none => "null"
  let srcLineJson := match w.sourceLine with | some sl => toString sl | none => "null"
  let errsJson := "[" ++ String.intercalate "," (w.errors.toList.map ptxJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{w.pc}",
    s!"\"opcode\":{ptxJsonStr w.opcode}",
    s!"\"operand\":{ptxJsonStr w.operand}",
    s!"\"swizzle_mode\":{ptxJsonStr w.swizzleMode}",
    s!"\"lbo_bytes\":{optNatJson w.lboBytes}",
    s!"\"sbo_bytes\":{optNatJson w.sboBytes}",
    s!"\"base_offset\":{optNatJson w.baseOffset}",
    s!"\"start_addr_bytes\":{optNatJson w.startAddrBytes}",
    s!"\"ok\":{w.ok}",
    s!"\"errors\":{errsJson}",
    s!"\"source_file\":{srcFileJson}",
    s!"\"source_line\":{srcLineJson}"
  ] ++ "}"

private def ptxUmmaDescToJson (u : PtxUmmaDescResult) : String :=
  let srcFileJson := match u.sourceFile with | some sf => ptxJsonStr sf | none => "null"
  let srcLineJson := match u.sourceLine with | some sl => toString sl | none => "null"
  let errsJson := "[" ++ String.intercalate "," (u.errors.toList.map ptxJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{u.pc}",
    s!"\"opcode\":{ptxJsonStr u.opcode}",
    s!"\"operand\":{ptxJsonStr u.operand}",
    s!"\"swizzle_mode\":{ptxJsonStr u.swizzleMode}",
    s!"\"version\":{optNatJson u.version}",
    s!"\"lbo_bytes\":{optNatJson u.lboBytes}",
    s!"\"sbo_bytes\":{optNatJson u.sboBytes}",
    s!"\"base_offset\":{optNatJson u.baseOffset}",
    s!"\"start_addr_bytes\":{optNatJson u.startAddrBytes}",
    s!"\"ok\":{u.ok}",
    s!"\"errors\":{errsJson}",
    s!"\"source_file\":{srcFileJson}",
    s!"\"source_line\":{srcLineJson}"
  ] ++ "}"

private def ptxParamSiteToJson (p : PtxParamSiteResult) : String :=
  let srcFileJson := match p.sourceFile with | some sf => ptxJsonStr sf | none => "null"
  let srcLineJson := match p.sourceLine with | some sl => toString sl | none => "null"
  let p2Json := match p.param2Name with | some s => ptxJsonStr s | none => "null"
  let kindStr := match p.kind with | .load => "load" | .store => "store" | .atomic => "atomic"
  let goodJson := "[" ++ String.intercalate "," (p.goodResidues.map toString) ++ "]"
  let badJson := "[" ++ String.intercalate "," (p.badResidues.map toString) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"pc\":{p.pc}",
    s!"\"opcode\":{ptxJsonStr p.opcode}",
    s!"\"kind\":{ptxJsonStr kindStr}",
    s!"\"access_bytes\":{p.accessBytes}",
    s!"\"is_store\":{p.isStore}",
    s!"\"active_mask\":{p.activeMask}",
    s!"\"active_lanes\":{p.activeLanes}",
    s!"\"in_loop\":{p.inLoop}",
    s!"\"param_name\":{ptxJsonStr p.paramName}",
    s!"\"param2_name\":{p2Json}",
    s!"\"modulus\":{p.modulus}",
    s!"\"align_step\":{p.alignStep}",
    s!"\"periodicity_proved\":{p.periodicityProved}",
    s!"\"verdict\":{ptxJsonStr p.verdict.toStr}",
    s!"\"precondition\":{ptxJsonStr p.precondition}",
    s!"\"good_residues\":{goodJson}",
    s!"\"bad_residues\":{badJson}",
    s!"\"worst_way\":{p.worstWay}",
    s!"\"worst_witness\":{optNatJson p.worstWitness}",
    s!"\"source_file\":{srcFileJson}",
    s!"\"source_line\":{srcLineJson}"
  ] ++ "}"

def ptxKernelResultToJson (k : PtxKernelResult) : String :=
  let sitesJson := "[" ++ String.intercalate "," (k.sites.toList.map ptxSiteToJson) ++ "]"
  let paramSitesJson := "[" ++ String.intercalate "," (k.parametricSites.toList.map ptxParamSiteToJson) ++ "]"
  let globalSitesJson := "[" ++ String.intercalate "," (k.globalSites.toList.map ptxGlobalSiteToJson) ++ "]"
  let wgmmaDescsJson := "[" ++ String.intercalate "," (k.wgmmaDescReports.toList.map ptxWgmmaDescToJson) ++ "]"
  let ummaDescsJson := "[" ++ String.intercalate "," (k.ummaDescReports.toList.map ptxUmmaDescToJson) ++ "]"
  let errsJson := "[" ++ String.intercalate "," (k.errors.toList.map ptxJsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (k.warnings.toList.map ptxJsonStr) ++ "]"
  let assumesJson := "[" ++ String.intercalate "," (k.assumptions.toList.map ptxJsonStr) ++ "]"
  let tmemStr := match k.tmemAllocCols with | some n => toString n | none => "null"
  let ctaGrpsJson := "[" ++ String.intercalate "," (k.tmemCtaGroups.toList.map ptxJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"name\":{ptxJsonStr k.name}",
    s!"\"arch\":{ptxJsonStr k.arch}",
    s!"\"ok\":{k.errors.isEmpty}",
    s!"\"ptx_lines\":{k.ptxLines}",
    s!"\"static_smem_bytes\":{k.staticSmemBytes}",
    s!"\"local_spill_ops\":{k.localSpillOps}",
    s!"\"ldmatrix_ops\":{k.ldmatrixOps}",
    s!"\"stmatrix_ops\":{k.stmatrixOps}",
    s!"\"wgmma_ops\":{k.wgmmaOps}",
    s!"\"wgmma_descs_checked\":{k.wgmmaDescsChecked}",
    s!"\"wgmma_descs_invalid\":{k.wgmmaDescsInvalid}",
    s!"\"wgmma_desc_reports\":{wgmmaDescsJson}",
    s!"\"tcgen05_mma_ops\":{k.tcgen05MmaOps}",
    s!"\"umma_descs_checked\":{k.ummaDescsChecked}",
    s!"\"umma_descs_invalid\":{k.ummaDescsInvalid}",
    s!"\"umma_desc_reports\":{ummaDescsJson}",
    s!"\"tma_ops\":{k.tmaOps}",
    s!"\"tmem_alloc_cols\":{tmemStr}",
    s!"\"tmem_cta_groups\":{ctaGrpsJson}",
    s!"\"tmem_max_row_end\":{k.tmemMaxRowEnd}",
    s!"\"tmem_max_col_end\":{k.tmemMaxColEnd}",
    s!"\"smem_sites_total\":{k.smemSitesTotal}",
    s!"\"smem_sites_sliced\":{k.smemSitesSliced}",
    s!"\"smem_sites_verified_bcf\":{k.smemSitesBcf}",
    s!"\"smem_sites_bank_conflicts\":{k.smemSitesConf}",
    s!"\"smem_sites_hot_loop_conflicts\":{k.smemSitesHotConf}",
    s!"\"smem_layout_conflicts\":{k.smemLayoutConflicts}",
    s!"\"smem_atomic_contention\":{k.smemAtomicContention}",
    s!"\"total_smem_wavefronts\":{k.totalSmemWavefronts}",
    s!"\"smem_ops_b32\":{k.smemOpsB32}",
    s!"\"smem_ops_b64\":{k.smemOpsB64}",
    s!"\"smem_ops_b128\":{k.smemOpsB128}",
    s!"\"ptxas_fused_groups\":{k.ptxasFusedGroups}",
    s!"\"masked_sites\":{k.maskedSites}",
    s!"\"smem_bounds_violations\":{k.smemBoundsViolations}",
    s!"\"smem_uninit_reads\":{k.smemUninitReads}",
    s!"\"global_mem_ops\":{k.globalMemOps}",
    s!"\"shared_mem_ops\":{k.sharedMemOps}",
    s!"\"smem_atomic_ops\":{k.smemAtomicOps}",
    s!"\"unresolved_generic_mem_ops\":{k.unresolvedGenericMemOps}",
    s!"\"global_sites_total\":{k.globalSitesTotal}",
    s!"\"global_sites_sliced\":{k.globalSitesSliced}",
    s!"\"global_sites_uncoalesced\":{k.globalSitesUncoalesced}",
    s!"\"global_site_reports\":{globalSitesJson}",
    s!"\"assumptions\":{assumesJson}",
    s!"\"smem_site_reports\":{sitesJson}",
    s!"\"parametric_sites\":{paramSitesJson}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

def auditPtxResultsToJson (ks : Array PtxKernelResult) : String :=
  "{\"verifier\":\"tilecert-lean\",\"isa\":\"ptx\",\"kernels\":[" ++
    String.intercalate "," (ks.toList.map ptxKernelResultToJson) ++ "]}"

/-! ### 8. Proof-Carrying Standalone Lean 4 Certificate Emitter (`--emit-cert`) -/

private def accessWidthLeanCtor : AccessWidth → String
  | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32" | .b64 => ".b64"
  | .b128 => ".b128" | .b256 => ".b256"
  | .ldmatrix_x1 => ".ldmatrix_x1" | .ldmatrix_x2 => ".ldmatrix_x2" | .ldmatrix_x4 => ".ldmatrix_x4"

private def ptxBinOpLeanCtor : PtxBinOp → String
  | .add => ".add" | .sub => ".sub" | .mul => ".mul" | .div => ".div" | .rem => ".rem"
  | .shl => ".shl" | .shr => ".shr" | .band => ".band" | .bor => ".bor" | .bxor => ".bxor"
  | .minU => ".minU" | .minS => ".minS" | .maxU => ".maxU" | .maxS => ".maxS"
  | .mulHiU => ".mulHiU" | .mulHiS => ".mulHiS"
  | .ashr => ".ashr" | .ashr16 => ".ashr16" | .shr16 => ".shr16" | .shl16 => ".shl16"
  | .mulWideS16 => ".mulWideS16" | .mulWideU16 => ".mulWideU16"

/-- Compile a straight-line lane-indexed `SymPtxExpr` into string-free `PtxCertInstr` source terms. -/
private def compileSymExprToCert : SymPtxExpr → Nat → Option (List String × String × Nat)
  | .const 0, nextR => some ([], ".zero", nextR)
  | .const v, nextR => some ([], s!"(.lit {v % 0x100000000})", nextR)
  | .var "l", nextR => some ([], ".laneId", nextR)
  | .bin op a b, nextR => do
      let (insA, opA, r1) ← compileSymExprToCert a nextR
      let (insB, opB, r2) ← compileSymExprToCert b r1
      let ins := s!".binOp {ptxBinOpLeanCtor op} {r2} {opA} {opB}"
      let all := insA ++ insB ++ [ins]
      if all.length > 16 then none
      else some (all, s!"(.reg {r2})", r2 + 1)
  | .lop3 a b c imm, nextR => do
      let (insA, opA, r1) ← compileSymExprToCert a nextR
      let (insB, opB, r2) ← compileSymExprToCert b r1
      let (insC, opC, r3) ← compileSymExprToCert c r2
      let ins := s!".lop3 {r3} {opA} {opB} {opC} {imm}"
      let all := insA ++ insB ++ insC ++ [ins]
      if all.length > 16 then none
      else some (all, s!"(.reg {r3})", r3 + 1)
  | .iv _, _ => none
  | _, _ => none

/-- Emit a standalone, independently kernel-checkable Lean 4 certificate file proving
    `MaskedBankConflictFree`, AST-linked `PtxCertAstSound` (via `ptx_ast_cert_theorem`),
    and universal `∀ k : Nat` / `∀ k1 k2 stage : Nat` periodicity theorems for every
    bank-conflict-free SMEM site across the audited PTX kernels. -/
def emitPtxLeanCert (ks : Array PtxKernelResult) (maxCertSites : Nat := 32) : String := Id.run do
  let mut lines : Array String := #[
    "import TileCert.Hardware.BankModel",
    "import TileCert.Hardware.Parametric",
    "import TileCert.Isa.Soundness",
    "",
    "/-!",
    "  Auto-generated TileCert Proof-Carrying NVPTX Audit Certificate",
    "  Independently kernel-checkable via `lake env lean <this_file.lean>`.",
    "  Zero `sorry`, zero `native_decide`, standard Lean axioms only.",
    "-/",
    "",
    "open TileCert.Hardware TileCert.Isa",
    "set_option maxRecDepth 8192",
    "",
    "namespace TileCert.Cert.Ptx",
    ""
  ]
  let mut emitted := 0
  let mut kIdx := 0
  for k in ks do
    let kTag := sanitizeIdent k.name
    let userAssumeBinders := fmtUserAssumeBinders k.constAssumptions k.alignedAssumptions
    for s in k.sites do
      if emitted ≥ maxCertSites then break
      if !s.bankConflictFree || s.sampleAddrs.size != 32 then continue
      let kind : AccessKind :=
        match s.kind with
        | .atomic => .atomic
        | .store  => .store
        | .load   => if s.isStore then .store else .load
      let kindCtor :=
        match kind with
        | .atomic => ".atomic"
        | .store  => ".store"
        | .load   => ".load"
      let w := s.accessWidth
      let wCtor := accessWidthLeanCtor w
      let arrStr := String.intercalate ", " (s.sampleAddrs.toList.map toString)
      let thmName := s!"k{kIdx}_{kTag}_pc{s.pc}_bcf"
      let baseFn : Fin 32 → Nat := fun l => s.sampleAddrs[l.val]!
      if !s.hasLoopIv then
        if s.hasAlignedBase then
          lines := lines.push s!"/-- Verified NVPTX `{s.opcode}` at pc={s.pc} (active_lanes={s.activeLanes}, explicit 128B base-alignment hypothesis). -/"
          lines := lines.push s!"theorem {thmName}{userAssumeBinders} (base : Nat) (hBase : base % 128 = 0) :"
          lines := lines.push s!"    MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + base) :="
          lines := lines.push s!"  (TileCert.Hardware.maskedBankConflictFree_add_aligned128 {kindCtor} {wCtor} {s.activeMask} _ base hBase).mpr"
          lines := lines.push s!"    ((fastMaskedBankStats_bcf_iff {kindCtor} {wCtor} {s.activeMask} _).mp (by decide))"
          lines := lines.push ""
          match k.alignedAssumptions with
          | [(alNm, al)] =>
              if al > 0 && al % 128 == 0 then
                let mut usedConst : Std.HashSet String := {}
                let mut constBinders := ""
                for (cnm, cv) in k.constAssumptions do
                  let (cid, used') := freshAssumeId usedConst cnm
                  usedConst := used'
                  constBinders := constBinders ++ s!" (assume_{cid} : Nat) (_h_assume_{cid} : assume_{cid} = {cv})"
                let (alId, _) := freshAssumeId usedConst alNm
                let alProof := if al == 128 then s!"h_assume_{alId}" else "(by omega)"
                lines := lines.push s!"/-- Load-bearing user alignment certificate (`{alNm} % {al} = 0`) for `{s.opcode}` at pc={s.pc}. -/"
                lines := lines.push s!"theorem {thmName}_aligned_assume{constBinders} (assume_{alId} : Nat) (h_assume_{alId} : assume_{alId} % {al} = 0) :"
                lines := lines.push s!"    MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + assume_{alId}) :="
                lines := lines.push s!"  (TileCert.Hardware.maskedBankConflictFree_add_aligned128 {kindCtor} {wCtor} {s.activeMask} _ assume_{alId} {alProof}).mpr"
                lines := lines.push s!"    ((fastMaskedBankStats_bcf_iff {kindCtor} {wCtor} {s.activeMask} _).mp (by decide))"
                lines := lines.push ""
          | _ => pure ()
        else
          lines := lines.push s!"/-- Verified NVPTX `{s.opcode}` at pc={s.pc} (active_lanes={s.activeLanes}). -/"
          lines := lines.push s!"theorem {thmName}{userAssumeBinders} :"
          lines := lines.push s!"    MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]!) :="
          lines := lines.push s!"  (fastMaskedBankStats_bcf_iff {kindCtor} {wCtor} {s.activeMask} _).mp (by decide)"
          lines := lines.push ""
        -- Emit AST-linked string-free `PtxCertInstr` soundness theorem via `ptx_ast_cert_theorem`
        let useShifted := s.hasAlignedBase && s.sampleAddrs.all (fun a => a < 2 ^ 31)
        let compiled? := match s.certExpr? with
          | some e => compileSymExprToCert e 1
          | none => none
        let (stateExpr, progList) : (String × List String) :=
          match compiled? with
          | some (insList, addrOp, nextR) =>
              let baseSt :=
                if useShifted then "(PtxCertAbsState.init 7).withBaseReg 0"
                else "PtxCertAbsState.init 7"
              let (stE, gStr) :=
                if s.activeMask == fullWarpMask32 then (baseSt, ".none")
                else (s!"({baseSt}).setPred 0 (some {s.activeMask})", "(.pos 0)")
              let (allIns, finalOp) :=
                if useShifted then
                  (insList ++ [s!".binOp .add {nextR} {addrOp} (.reg 0)"], s!"(.reg {nextR})")
                else
                  (insList, addrOp)
              (stE, allIns ++ [s!".smemMem {wCtor} {kindCtor} {gStr} {finalOp} 0"])
          | none =>
              let valCtor := if useShifted then ".shifted" else ".exact"
              let baseSt := s!"(PtxCertAbsState.init 7).setReg 1 ({valCtor} (fun l => UInt32.ofNat ((#[{arrStr}] : Array Nat)[l.val]!)))"
              let (stE, gStr) :=
                if s.activeMask == fullWarpMask32 then (baseSt, ".none")
                else (s!"({baseSt}).setPred 0 (some {s.activeMask})", "(.pos 0)")
              (stE, [s!".smemMem {wCtor} {kindCtor} {gStr} (.reg 1) 0"])
        lines := lines.push s!"/-- End-to-end AST soundness certificate (`PtxCertInstr` → `AllPtxSitesBcf`) for `{s.opcode}` at pc={s.pc}. -/"
        lines := lines.push s!"def {thmName}_ast_state : PtxCertAbsState :="
        lines := lines.push s!"  {stateExpr}"
        lines := lines.push ""
        lines := lines.push s!"def {thmName}_ast_prog : List PtxCertInstr :="
        lines := lines.push s!"  [ {String.intercalate ", " progList} ]"
        lines := lines.push ""
        lines := lines.push s!"theorem {thmName}_ast_sound{userAssumeBinders} :"
        lines := lines.push s!"    PtxCertAstSound {thmName}_ast_state {thmName}_ast_prog :="
        lines := lines.push s!"  ptx_ast_cert_theorem {thmName}_ast_state {thmName}_ast_prog (by decide) (by decide) (by decide)"
        lines := lines.push ""
        emitted := emitted + 1
      else if s.hasLoopIv && s.ivStrides.length ≥ 3 && s.affineStageStride?.isNone then
        let prod := s.ivStrides.foldl (fun acc st => acc * ptxPeriod128 st) 1
        if prod ≤ 64 && checkAffineList128 kind w s.activeMask baseFn s.ivStrides then
          let stridesLit := "[" ++ String.intercalate ", " (s.ivStrides.map toString) ++ "]"
          lines := lines.push s!"/-- Universally verified (`∀ ks : List Nat`) N-loop NVPTX `{s.opcode}` at pc={s.pc} (strides={s.ivStrides}). -/"
          lines := lines.push s!"theorem {thmName}_nloop_forall{userAssumeBinders} :"
          lines := lines.push s!"    ∀ ks : List Nat, MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + affineDot ks {stridesLit}) :="
          lines := lines.push s!"  maskedBankConflictFree_affineList_of_check {kindCtor} {wCtor} {s.activeMask} {stridesLit} _ (by decide)"
          lines := lines.push ""
          emitted := emitted + 1
      else if s.affineK2Stride?.isSome || s.affineStageStride?.isSome then
        let s1 := s.affineKStride?.getD 0
        let s2 := s.affineK2Stride?.getD 0
        let (nSt, sStage) := match s.affineStageStride? with
          | some (n, ss) => (max 1 n, ss)
          | none => (1, 0)
        if ptxPeriod128 s1 * ptxPeriod128 s2 * nSt ≤ 64 then
          let okMulti :=
            (List.range (ptxPeriod128 s1)).all fun k1 =>
              (List.range (ptxPeriod128 s2)).all fun k2 =>
                (List.range nSt).all fun stg =>
                  (fastMaskedBankStats kind w s.activeMask
                    (fun l => baseFn l + k1 * s1 + k2 * s2 + (stg % nSt) * sStage)).1
          if okMulti then
            lines := lines.push s!"/-- Universally verified (`∀ k1 k2 stage : Nat`) NVPTX `{s.opcode}` at pc={s.pc} (s1={s1}B, s2={s2}B, stage_mod={nSt}). -/"
            lines := lines.push s!"theorem {thmName}_multi_forall{userAssumeBinders} :"
            lines := lines.push s!"    ∀ k1 k2 stage : Nat, MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + k1 * {s1} + k2 * {s2} + (stage % {nSt}) * {sStage}) :="
            lines := lines.push s!"  maskedBankConflictFree_multiAffine_of_check {kindCtor} {wCtor} {s.activeMask} _ {s1} {s2} {sStage} {nSt} (by decide) (by decide)"
            lines := lines.push ""
            emitted := emitted + 1
      else if let some st := s.affineKStride? then
        if st % 4 == 0 then
          let ok32 := (List.range 32).all fun kv =>
            (fastMaskedBankStats kind w s.activeMask (fun l => baseFn l + kv * st)).1
          if ok32 then
            lines := lines.push s!"/-- Universally verified (`∀ k : Nat`) NVPTX `{s.opcode}` at pc={s.pc} (affine stride={st}B). -/"
            lines := lines.push s!"theorem {thmName}_forall_k{userAssumeBinders} :"
            lines := lines.push s!"    ∀ k : Nat, MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + k * {st}) :="
            lines := lines.push s!"  maskedBankConflictFree_affine_forall_k_of_check32 {kindCtor} {wCtor} {s.activeMask} _ {st} (by decide) (by decide)"
            lines := lines.push ""
            emitted := emitted + 1
        else
          let ok128 := (List.range 128).all fun kv =>
            (fastMaskedBankStats kind w s.activeMask (fun l => baseFn l + kv * st)).1
          if ok128 then
            lines := lines.push s!"/-- Universally verified (`∀ k : Nat`) NVPTX `{s.opcode}` at pc={s.pc} (affine stride={st}B). -/"
            lines := lines.push s!"theorem {thmName}_forall_k{userAssumeBinders} :"
            lines := lines.push s!"    ∀ k : Nat, MaskedBankConflictFree {kindCtor} {wCtor} {s.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]! + k * {st}) :="
            lines := lines.push s!"  maskedBankConflictFree_affine_forall_k_of_check128 {kindCtor} {wCtor} {s.activeMask} _ {st} (by decide)"
            lines := lines.push ""
            emitted := emitted + 1
    -- Emit universal known-bits Hopper `wgmma` and Blackwell `tcgen05` `umma` descriptor certificates
    let gArch := gpuArchFromPtxStr k.arch
    let archCtor : String :=
      match gArch with
      | .sm80 => "GpuArch.sm80" | .sm86 => "GpuArch.sm86" | .sm89 => "GpuArch.sm89"
      | .sm90 => "GpuArch.sm90" | .sm100 => "GpuArch.sm100"
      | .sm103 => "GpuArch.sm103" | .sm120 => "GpuArch.sm120"
    let mut descEmitted := 0
    for w in k.wgmmaDescReports do
      if descEmitted ≥ maxCertSites then break
      let kb : KnownBits64 := ⟨w.kbMask, w.kbVal⟩
      if w.ok && checkWgmmaDescKbBool gArch kb then
        let thmName := s!"k{kIdx}_{kTag}_pc{w.pc}_wgmma_{w.operand}_valid"
        lines := lines.push s!"/-- Universally verified Hopper `wgmma` {w.operand} descriptor at pc={w.pc} ({w.swizzleMode}, SBO={w.sboBytes.getD 0}B) over all dynamic SMEM bases. -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    ∀ raw : UInt64, (KnownBits64.mk ({w.kbMask.toNat} : UInt64) ({w.kbVal.toNat} : UInt64)).Matches raw → ValidWgmmaDesc {archCtor} (decodeWgmmaDesc64 raw) :="
        lines := lines.push s!"  checkWgmmaDescKbBool_sound {archCtor} (KnownBits64.mk ({w.kbMask.toNat} : UInt64) ({w.kbVal.toNat} : UInt64)) (by decide)"
        lines := lines.push ""
        descEmitted := descEmitted + 1
      else if w.ok && checkWgmmaDescHiKbBool gArch kb then
        let thmName := s!"k{kIdx}_{kTag}_pc{w.pc}_wgmma_{w.operand}_valid"
        lines := lines.push s!"/-- Universally verified Hopper `wgmma` {w.operand} descriptor at pc={w.pc} ({w.swizzleMode}, SBO={w.sboBytes.getD 0}B, explicit low-word reserved-bit hypothesis). -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    ∀ raw : UInt64, (KnownBits64.mk ({w.kbMask.toNat} : UInt64) ({w.kbVal.toNat} : UInt64)).Matches raw → (raw &&& descLowResMask64) = 0 → ValidWgmmaDesc {archCtor} (decodeWgmmaDesc64 raw) :="
        lines := lines.push s!"  checkWgmmaDescHiKbBool_sound {archCtor} (KnownBits64.mk ({w.kbMask.toNat} : UInt64) ({w.kbVal.toNat} : UInt64)) (by decide)"
        lines := lines.push ""
        descEmitted := descEmitted + 1
    for u in k.ummaDescReports do
      if descEmitted ≥ maxCertSites then break
      let kb : KnownBits64 := ⟨u.kbMask, u.kbVal⟩
      if u.ok && checkUmmaDescKbBool gArch kb then
        let thmName := s!"k{kIdx}_{kTag}_pc{u.pc}_umma_{u.operand}_valid"
        lines := lines.push s!"/-- Universally verified Blackwell `tcgen05` UMMA {u.operand} descriptor at pc={u.pc} ({u.swizzleMode}, v={u.version.getD 1}, SBO={u.sboBytes.getD 0}B) over all dynamic SMEM bases. -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    ∀ raw : UInt64, (KnownBits64.mk ({u.kbMask.toNat} : UInt64) ({u.kbVal.toNat} : UInt64)).Matches raw → ∃ m, ValidUmmaDesc {archCtor} (decodeUmmaDesc64 raw) m :="
        lines := lines.push s!"  checkUmmaDescKbBool_sound {archCtor} (KnownBits64.mk ({u.kbMask.toNat} : UInt64) ({u.kbVal.toNat} : UInt64)) (by decide)"
        lines := lines.push ""
        descEmitted := descEmitted + 1
      else if u.ok && checkUmmaDescHiKbBool gArch kb then
        let thmName := s!"k{kIdx}_{kTag}_pc{u.pc}_umma_{u.operand}_valid"
        lines := lines.push s!"/-- Universally verified Blackwell `tcgen05` UMMA {u.operand} descriptor at pc={u.pc} ({u.swizzleMode}, v={u.version.getD 1}, SBO={u.sboBytes.getD 0}B, explicit low-word reserved-bit hypothesis). -/"
        lines := lines.push s!"theorem {thmName} :"
        lines := lines.push s!"    ∀ raw : UInt64, (KnownBits64.mk ({u.kbMask.toNat} : UInt64) ({u.kbVal.toNat} : UInt64)).Matches raw → (raw &&& descLowResMask64) = 0 → ∃ m, ValidUmmaDesc {archCtor} (decodeUmmaDesc64 raw) m :="
        lines := lines.push s!"  checkUmmaDescHiKbBool_sound {archCtor} (KnownBits64.mk ({u.kbMask.toNat} : UInt64) ({u.kbVal.toNat} : UInt64)) (by decide)"
        lines := lines.push ""
        descEmitted := descEmitted + 1
    -- Emit universal parametric theorems for runtime `ld.param` SMEM sites
    let mut paramEmitted := 0
    for ps in k.parametricSites do
      if paramEmitted ≥ maxCertSites then break
      let pTag := sanitizeIdent ps.paramName
      let pVar := s!"p_{pTag}"
      let pDoc := sanitizeCommentStr ps.paramName
      let preDoc := sanitizeCommentStr ps.precondition
      let thmName := s!"k{kIdx}_{kTag}_pc{ps.pc}_param_{pTag}_bcf"
      let kindCtor := match ps.kind with | .atomic => ".atomic" | .store => ".store" | .load => ".load"
      let wCtor := accessWidthLeanCtor ps.accessWidth
      match ps.affineColBase? with
      | some (base, sc) =>
          if sc > 0 && ps.activeMask == fullWarpMask32 && ps.kind != .atomic then
            match ps.accessWidth with
            | .b32 =>
                lines := lines.push s!"/-- Universally verified runtime parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 8 = 4) :"
                lines := lines.push s!"    BankConflictFree .b32 (fun l : Fin 32 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  (nvidia_col_stride_b32_bcf_iff {base} ({pVar} * {sc}) (by omega) (by omega)).mpr (by omega)"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .b64 =>
                lines := lines.push s!"/-- Universally verified runtime parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 16 = 8) :"
                lines := lines.push s!"    BankConflictFree .b64 (fun l : Fin 32 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  nvidia_col_stride_b64_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | .b128 =>
                lines := lines.push s!"/-- Universally verified runtime parameter `{pDoc}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName} ({pVar} : Nat) (hpre : ({pVar} * {sc}) % 32 = 16) :"
                lines := lines.push s!"    BankConflictFree .b128 (fun l : Fin 32 => {base} + l.val * ({pVar} * {sc})) :="
                lines := lines.push s!"  nvidia_col_stride_b128_bcf {base} ({pVar} * {sc}) hpre"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
            | _ => pure ()
      | none =>
          match ps.sampleGoodAddrs? with
          | some (p0, addrs) =>
              if addrs.size == 32 then
                let arrStr := String.intercalate ", " (addrs.toList.map toString)
                lines := lines.push s!"/-- Verified clean witness `{pDoc} = {p0}` (`{preDoc}`) for `{ps.opcode}` at pc={ps.pc}. -/"
                lines := lines.push s!"theorem {thmName}_witness :"
                lines := lines.push s!"    MaskedBankConflictFree {kindCtor} {wCtor} {ps.activeMask} (fun l => (#[{arrStr}] : Array Nat)[l.val]!) :="
                lines := lines.push s!"  (fastMaskedBankStats_bcf_iff {kindCtor} {wCtor} {ps.activeMask} _).mp (by decide)"
                lines := lines.push ""
                paramEmitted := paramEmitted + 1
          | none => pure ()
    kIdx := kIdx + 1
  lines := lines.push "end TileCert.Cert.Ptx"
  return String.intercalate "\n" lines.toList ++ "\n"

end TileCert.Isa
