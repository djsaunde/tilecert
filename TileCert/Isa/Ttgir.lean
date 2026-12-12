/-
  TileCert.Isa.Ttgir
  ==================
  Native Lean 4 parser, formal GF(2)/Swizzle/TMEM lowering, bank-conflict &
  bounds verifier, JSON serializer, and standalone Lean certificate emitter
  for Triton / Gluon MLIR (`.ttgir`) modules.

  Covers:
  - `#ttg.swizzled_shared<{vec, perPhase, maxPhase, order, ...}>`
  - `#ttg.amd_rotating_shared<{vec, perPhase, maxPhase, order, ...}>`
  - `#ttg.nvmma_shared<{swizzlingByteWidth, transposed, elementBitWidth, ...}>`
  - `#ttg.padded_shared<[interval:+pad, ...] {order, shape}>`
  - `#ttg.linear<...>` / `#ttg.shared_linear<...>`
  - `#ttng.tensor_memory_encoding<blockM, blockN, colStride, ..., twoCTAs>`
  - `ttg.local_alloc`, `ttg.local_load`, `ttg.local_store`
  - `ttng.tmem_alloc`, `ttng.tmem_load`, `ttng.tmem_store`, `ttng.tc_gen5_mma`

  Zero external dependencies (Lean 4 core Init/Std only).
  All core theorems use only standard Lean axioms (zero `sorry`, zero `native_decide`,
  and zero kernel `by decide` on `String` parsers).
-/

import Std.Data.HashMap
import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.AmdLdsModel
import TileCert.Hardware.LinearLayout
import TileCert.Hardware.TmemModel
import TileCert.Isa.Common

namespace TileCert.Isa.Ttgir

open TileCert
open TileCert.Hardware

/-! ### 1. Formal Triton / Gluon Encoding AST & Mathematical Lowerings -/

/-- Parsed Triton/Gluon shared-memory layout encoding attribute. -/
inductive TtgirSharedEnc where
  | swizzledShared (vec perPhase maxPhase : Nat) (order : List Nat) (ctaSplitNum : List Nat)
  | amdRotatingShared (vec perPhase maxPhase : Nat) (order : List Nat) (ctaSplitNum : List Nat)
  | nvmmaShared (swizzlingByteWidth : Nat) (transposed : Bool) (elemBitWidth : Nat)
                (fp4Padded : Bool) (ctaSplitNum : List Nat)
  | paddedShared (interval pad : Nat) (order : List Nat) (ctaSplitNum : List Nat)
  | sharedLinear (inBits outBits : Nat) (bases : List Nat)
  deriving Repr, BEq, DecidableEq

def TtgirSharedEnc.order : TtgirSharedEnc → List Nat
  | .swizzledShared _ _ _ ord _    => ord
  | .amdRotatingShared _ _ _ ord _ => ord
  | .nvmmaShared _ trans _ _ _     => if trans then [0, 1] else [1, 0]
  | .paddedShared _ _ ord _        => ord
  | .sharedLinear _ _ _            => [1, 0]

def TtgirSharedEnc.ctaSplit : TtgirSharedEnc → List Nat
  | .swizzledShared _ _ _ _ sp    => sp
  | .amdRotatingShared _ _ _ _ sp => sp
  | .nvmmaShared _ _ _ _ sp       => sp
  | .paddedShared _ _ _ sp        => sp
  | .sharedLinear _ _ _           => []

/-- Parsed Blackwell Triton `ttng.tensor_memory_encoding` attribute. -/
structure TtgirTmemEnc where
  blockM      : Nat
  blockN      : Nat
  colStride   : Nat := 1
  twoCTAs     : Bool := false
  ctaSplitNum : List Nat := [1, 1]
  deriving Repr, BEq, DecidableEq

/-- Target architecture classification for `.ttgir` verification. -/
inductive TtgirTarget where
  | nvidiaSm80
  | nvidiaSm90
  | nvidiaSm100
  | nvidiaSm120
  | amdCdna3
  | amdCdna4
  deriving Repr, BEq, DecidableEq

def TtgirTarget.toArchString : TtgirTarget → String
  | .nvidiaSm80  => "sm_80"
  | .nvidiaSm90  => "sm_90a"
  | .nvidiaSm100 => "sm_100a"
  | .nvidiaSm120 => "sm_120"
  | .amdCdna3    => "gfx942"
  | .amdCdna4    => "gfx950"

def TtgirTarget.isAmd : TtgirTarget → Bool
  | .amdCdna3 | .amdCdna4 => true
  | _ => false

def TtgirTarget.supportsTmem : TtgirTarget → Bool
  | .nvidiaSm100 => true
  | _ => false

def TtgirTarget.smemLimitBytes : TtgirTarget → Nat
  | .nvidiaSm80  => 164 * 1024
  | .nvidiaSm90  => 228 * 1024
  | .nvidiaSm100 => 228 * 1024
  | .nvidiaSm120 => 100 * 1024
  | .amdCdna3    => 64 * 1024
  | .amdCdna4    => 160 * 1024

/-- Power-of-2 predicate on natural numbers (`n ≥ 1` and `n &&& (n - 1) == 0`). -/
def isPow2Nat (n : Nat) : Bool :=
  n > 0 && (n &&& (n - 1)) == 0

/-- Exact `shapePerCTA` per dimension: `max 1 (dim / max 1 split)`. -/
def computeShapePerCTA (shape ctaSplitNum : List Nat) : List Nat :=
  let rec go : List Nat → List Nat → List Nat
    | [], _ => []
    | d :: ds, [] => d :: go ds []
    | d :: ds, s :: ss => (d / max 1 s) :: go ds ss
  go shape ctaSplitNum

/-- Drop leading pipelining stage dimension(s) when a `memdesc` has higher rank than its 2D
    shared encoding `order` (matches Triton's `dropPipeliningDim` in `LinearLayoutConversions.cpp`). -/
def dropPipeliningDims (shapePerCTA : List Nat) (encRank : Nat) : List Nat :=
  if shapePerCTA.length > encRank && encRank ≥ 1 then
    shapePerCTA.drop (shapePerCTA.length - encRank)
  else
    shapePerCTA

/-- Extract the two fastest `(numRows, numCols)` dimensions from `shapePerCTA` and `order`.
    In Triton, `order[0]` is the contiguous (`col`) dimension and `order[1]` is `row`. -/
def extractRowColDims (shapePerCTA order : List Nat) : Nat × Nat :=
  let effShape :=
    if !order.isEmpty then dropPipeliningDims shapePerCTA order.length
    else dropPipeliningDims shapePerCTA 2
  let rank := effShape.length
  if rank == 0 then (1, 1)
  else if rank == 1 then (1, effShape.headD 1)
  else
    let colDim := order.getD 0 (rank - 1)
    let rowDim := order.getD 1 (rank - 2)
    let numCols := effShape.getD colDim (effShape.getD (rank - 1) 1)
    let numRows := effShape.getD rowDim (effShape.getD (rank - 2) 1)
    (numRows, numCols)

/-- Fast structural log2 with bounded fuel (reduces cleanly inside kernel `by decide` without WF overhead). -/
def fastLog2Aux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n ≤ 1 then 0 else 1 + fastLog2Aux fuel (n / 2)

def fastLog2 (n : Nat) : Nat := fastLog2Aux 32 n

/-- Exact GF(2) LinearLayout lowering of `#ttg.swizzled_shared<{vec, perPhase, maxPhase, order}>`
    matching `SwizzledSharedEncodingAttr::toLinearLayout` (`LinearLayoutConversions.cpp`). -/
def swizzledSharedToGF2 (numRows numCols vec perPhase maxPhase : Nat) : GF2LinearLayout :=
  let cBits := fastLog2 (max 1 numCols)
  let rBits := fastLog2 (max 1 numRows)
  let p := max 1 perPhase
  let mp := max 1 maxPhase
  let colBases := (List.range cBits).map fun i => 1 <<< i
  let rowBases := (List.range rBits).map fun j =>
    let rowPow := 1 <<< j
    let phase := (rowPow / p) % mp
    let colXor := (vec * phase) % max 1 numCols
    (rowPow <<< cBits) ||| colXor
  { inBits := cBits + rBits, outBits := cBits + rBits, bases := colBases ++ rowBases }

/-- Exact GF(2) LinearLayout lowering of `#ttg.amd_rotating_shared<{vec, perPhase, maxPhase, order}>`
    matching `AMDRotatingSharedEncodingAttr::toLinearLayout` (`LinearLayoutConversions.cpp`). -/
def amdRotatingSharedToGF2 (numRows numCols vec perPhase maxPhase : Nat) : GF2LinearLayout :=
  let cBits := fastLog2 (max 1 numCols)
  let rBits := fastLog2 (max 1 numRows)
  let p := max 1 perPhase
  let mp := max 1 maxPhase
  let colBases := (List.range cBits).map fun i => 1 <<< i
  let rowBases := (List.range rBits).map fun j =>
    let rowPow := 1 <<< j
    let phase := (rowPow / p) % mp
    let blockNo := (rowPow / (p * mp)) % mp
    let combinedPhase := phase ^^^ blockNo
    let colXor := (vec * combinedPhase) % max 1 numCols
    (rowPow <<< cBits) ||| colXor
  { inBits := cBits + rBits, outBits := cBits + rBits, bases := colBases ++ rowBases }

/-- Map `#ttg.nvmma_shared` `swizzlingByteWidth` (`0, 32, 64, 128`) to its exact CuTe `Swizzle<B, M, S>`. -/
def nvmmaSharedToSwizzle? (swizByteWidth : Nat) : Option Swizzle :=
  match swizByteWidth with
  | 0   => some ⟨0, 4, 3⟩
  | 32  => some ⟨1, 4, 3⟩
  | 64  => some ⟨2, 4, 3⟩
  | 128 => some ⟨3, 4, 3⟩
  | _   => none

/-- Physical byte offset of logical `(row, col)` under `TtgirSharedEnc` for a `(numRows, numCols)` tile
    with `elemBytes` bytes per element. -/
def evalSharedByteAddr (enc : TtgirSharedEnc) (numRows numCols elemBytes row col : Nat) : Nat :=
  let nc := max 1 numCols
  let nr := max 1 numRows
  match enc with
  | .swizzledShared vec perPhase maxPhase _ _ =>
      let p := max 1 perPhase
      let mp := max 1 maxPhase
      let phase := (row / p) % mp
      let colSwiz := (col % nc) ^^^ ((vec * phase) % nc)
      (row * nc + colSwiz) * elemBytes
  | .amdRotatingShared vec perPhase maxPhase _ _ =>
      let p := max 1 perPhase
      let mp := max 1 maxPhase
      let phase := (row / p) % mp
      let blockNo := (row / (p * mp)) % mp
      let colSwiz := (col % nc) ^^^ ((vec * (phase ^^^ blockNo)) % nc)
      (row * nc + colSwiz) * elemBytes
  | .nvmmaShared swizW _ _ _ _ =>
      let colByte := col * elemBytes
      if swizW > 0 then
        -- Hopper/Blackwell WGMMA & tcgen05 core-matrix tiling: rows are tiled into `swizW`-byte
        -- wide horizontal swizzle tiles, each swizzled by `nvmmaSharedToSwizzle? swizW`.
        let tileCol := colByte / swizW
        let inTileByte := row * swizW + (colByte % swizW)
        let swizzled :=
          match nvmmaSharedToSwizzle? swizW with
          | some sw => sw.applyNat inTileByte
          | none    => inTileByte
        tileCol * (nr * swizW) + swizzled
      else
        (row * nc + col) * elemBytes
  | .paddedShared interval pad _ _ =>
      let flat := row * nc + col
      let phys := if interval == 0 then flat else flat + (flat / interval) * pad
      phys * elemBytes
  | .sharedLinear _ _ bases =>
      let ll : GF2LinearLayout := { inBits := bases.length, outBits := bases.length, bases := bases }
      let flat := row * nc + col
      ll.apply flat * elemBytes

/-! ### 2. Formal Soundness Predicates & Kernel-Checked Theorems -/

/-- Structural and bijectivity soundness invariant for a Triton shared-memory encoding. -/
def ttgirSharedEncValid (enc : TtgirSharedEnc) (numRows numCols elemBytes : Nat) : Prop :=
  numRows ≥ 1 ∧ numCols ≥ 1 ∧ elemBytes ≥ 1 ∧
  match enc with
  | .swizzledShared vec perPhase maxPhase _ _ =>
      isPow2Nat numRows = true ∧ isPow2Nat numCols = true ∧
      vec ≥ 1 ∧ perPhase ≥ 1 ∧ maxPhase ≥ 1 ∧
      isPow2Nat vec = true ∧ isPow2Nat perPhase = true ∧ isPow2Nat maxPhase = true ∧
      (swizzledSharedToGF2 numRows numCols vec perPhase maxPhase).isBijective = true
  | .amdRotatingShared vec perPhase maxPhase _ _ =>
      isPow2Nat numRows = true ∧ isPow2Nat numCols = true ∧
      vec ≥ 1 ∧ perPhase ≥ 1 ∧ maxPhase ≥ 1 ∧
      isPow2Nat vec = true ∧ isPow2Nat perPhase = true ∧ isPow2Nat maxPhase = true ∧
      (amdRotatingSharedToGF2 numRows numCols vec perPhase maxPhase).isBijective = true
  | .nvmmaShared swizW _ elemBits _ _ =>
      (swizW = 0 ∨ swizW = 32 ∨ swizW = 64 ∨ swizW = 128) ∧
      elemBits ≥ 4 ∧
      (numRows = 1 ∨ (numCols * elemBytes) % max 16 swizW = 0)
  | .paddedShared interval _ _ _ =>
      interval ≥ 1
  | .sharedLinear inBits outBits bases =>
      let ll : GF2LinearLayout := { inBits := inBits, outBits := outBits, bases := bases }
      ll.isBijective = true

/-- Executable checker for `ttgirSharedEncValid`. -/
def checkTtgirSharedEncValid (enc : TtgirSharedEnc) (numRows numCols elemBytes : Nat) : Bool :=
  decide (numRows ≥ 1) && decide (numCols ≥ 1) && decide (elemBytes ≥ 1) &&
  match enc with
  | .swizzledShared vec perPhase maxPhase _ _ =>
      isPow2Nat numRows && isPow2Nat numCols &&
      decide (vec ≥ 1) && decide (perPhase ≥ 1) && decide (maxPhase ≥ 1) &&
      isPow2Nat vec && isPow2Nat perPhase && isPow2Nat maxPhase &&
      (swizzledSharedToGF2 numRows numCols vec perPhase maxPhase).isBijective
  | .amdRotatingShared vec perPhase maxPhase _ _ =>
      isPow2Nat numRows && isPow2Nat numCols &&
      decide (vec ≥ 1) && decide (perPhase ≥ 1) && decide (maxPhase ≥ 1) &&
      isPow2Nat vec && isPow2Nat perPhase && isPow2Nat maxPhase &&
      (amdRotatingSharedToGF2 numRows numCols vec perPhase maxPhase).isBijective
  | .nvmmaShared swizW _ elemBits _ _ =>
      decide (swizW = 0 ∨ swizW = 32 ∨ swizW = 64 ∨ swizW = 128) &&
      decide (elemBits ≥ 4) &&
      decide (numRows = 1 ∨ (numCols * elemBytes) % max 16 swizW = 0)
  | .paddedShared interval _ _ _ =>
      decide (interval ≥ 1)
  | .sharedLinear inBits outBits bases =>
      let ll : GF2LinearLayout := { inBits := inBits, outBits := outBits, bases := bases }
      ll.isBijective

/-- **Soundness Theorem (`checkTtgirSharedEncValid_sound`):**
    Passing `checkTtgirSharedEncValid` guarantees `ttgirSharedEncValid` (including GF(2) bijectivity). -/
theorem checkTtgirSharedEncValid_sound (enc : TtgirSharedEnc) (numRows numCols elemBytes : Nat)
    (h : checkTtgirSharedEncValid enc numRows numCols elemBytes = true) :
    ttgirSharedEncValid enc numRows numCols elemBytes := by
  unfold checkTtgirSharedEncValid at h
  unfold ttgirSharedEncValid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨h1, h2⟩, h3⟩, hm⟩
  refine ⟨h1, h2, h3, ?_⟩
  cases enc with
  | swizzledShared vec perPhase maxPhase order split =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
      exact ⟨hm.1.1.1.1.1.1.1.1, hm.1.1.1.1.1.1.1.2, hm.1.1.1.1.1.1.2,
             hm.1.1.1.1.1.2, hm.1.1.1.1.2, hm.1.1.1.2, hm.1.1.2, hm.1.2, hm.2⟩
  | amdRotatingShared vec perPhase maxPhase order split =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
      exact ⟨hm.1.1.1.1.1.1.1.1, hm.1.1.1.1.1.1.1.2, hm.1.1.1.1.1.1.2,
             hm.1.1.1.1.1.2, hm.1.1.1.1.2, hm.1.1.1.2, hm.1.1.2, hm.1.2, hm.2⟩
  | nvmmaShared swizW trans elemBits fp4 split =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
      exact ⟨hm.1.1, hm.1.2, hm.2⟩
  | paddedShared interval pad order split =>
      simp only [decide_eq_true_eq] at hm
      exact hm
  | sharedLinear inBits outBits bases =>
      exact hm

/-- Number of 32-bit Blackwell TMEM columns occupied by a `ttng.tmem_alloc` of shape `(rows, cols)`
    under `TtgirTmemEnc` and `elemBits` bits per element. -/
def ttgirTmemRequiredCols (enc : TtgirTmemEnc) (allocRows allocCols elemBits : Nat) : Nat :=
  let ctaGrp := if enc.twoCTAs then TmemCtaGroup.ctaGroup2 else TmemCtaGroup.ctaGroup1
  let maxRows := ctaGrp.logicalRows
  let repM := if maxRows == 0 then 1 else max 1 ((allocRows + maxRows - 1) / maxRows)
  let colsPerRow :=
    if enc.colStride == 1 then
      max 1 ((allocCols * elemBits + 31) / 32)
    else
      allocCols * (enc.colStride * elemBits / 32)
  repM * max 1 colsPerRow

/-- Blackwell TMEM encoding validity invariant (tied directly to `TmemModel.lean`). -/
def ttgirTmemEncValid (target : TtgirTarget) (enc : TtgirTmemEnc)
    (allocRows allocCols elemBits : Nat) : Prop :=
  target.supportsTmem = true ∧
  (enc.blockM = 64 ∨ enc.blockM = 128 ∨ (enc.twoCTAs = true ∧ enc.blockM = 256)) ∧
  enc.blockN ≥ 1 ∧ enc.blockN ≤ SM100_MAX_TMEM_COLS ∧
  (enc.colStride = 1 ∨ enc.colStride = 2 ∨ enc.colStride = 4) ∧
  ttgirTmemRequiredCols enc allocRows allocCols elemBits ≤ SM100_MAX_TMEM_COLS

/-- Executable checker for `ttgirTmemEncValid`. -/
def checkTtgirTmemEncValid (target : TtgirTarget) (enc : TtgirTmemEnc)
    (allocRows allocCols elemBits : Nat) : Bool :=
  target.supportsTmem &&
  decide (enc.blockM = 64 ∨ enc.blockM = 128 ∨ (enc.twoCTAs = true ∧ enc.blockM = 256)) &&
  decide (enc.blockN ≥ 1) &&
  decide (enc.blockN ≤ SM100_MAX_TMEM_COLS) &&
  decide (enc.colStride = 1 ∨ enc.colStride = 2 ∨ enc.colStride = 4) &&
  decide (ttgirTmemRequiredCols enc allocRows allocCols elemBits ≤ SM100_MAX_TMEM_COLS)

theorem checkTtgirTmemEncValid_sound (target : TtgirTarget) (enc : TtgirTmemEnc)
    (allocRows allocCols elemBits : Nat)
    (h : checkTtgirTmemEncValid target enc allocRows allocCols elemBits = true) :
    ttgirTmemEncValid target enc allocRows allocCols elemBits := by
  unfold checkTtgirTmemEncValid at h
  unfold ttgirTmemEncValid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-- Row-major / column-strided 128-bit vector access bank-conflict check for a Triton shared encoding
    on `target` (NVIDIA 32-bank SMEM or AMD CDNA3/CDNA4 LDS).
    Tests column-0 strided across rows (`lane ↦ row = lane % numRows, col = 0`), which is the
    canonical transpose/MMA/MFMA load conflict stress pattern (`Swizzle<3,4,3>` vs `<4,4,4>` vs rotating). -/
def evalTtgirColReadConflict (target : TtgirTarget) (enc : TtgirSharedEnc)
    (numRows numCols elemBytes : Nat) : Bool × Nat :=
  if target.isAmd then
    let arch : AmdGpuArch := match target with | .amdCdna4 => .cdna4 | _ => .cdna3
    let addrFn : Fin 64 → Nat := fun l =>
      let row := l.val % max 1 numRows
      evalSharedByteAddr enc numRows numCols elemBytes row 0
    let (bcf, _, stalls) := fastMaskedAmdLdsStats arch .load .b128 fullWaveMask64 addrFn
    (bcf, stalls)
  else
    let addrFn : Fin 32 → Nat := fun l =>
      let row := l.val % max 1 numRows
      evalSharedByteAddr enc numRows numCols elemBytes row 0
    let (bcf, maxWay, _) := fastMaskedBankStats .load .b128 fullWarpMask32 addrFn
    (bcf, if maxWay > 0 then maxWay - 1 else 0)

/-- **Soundness Theorem (`evalTtgirColReadConflict_nvidia_sound`):**
    When `evalTtgirColReadConflict` returns `true` on an NVIDIA target, the canonical
    column-strided `b128` shared load is provably `MaskedBankConflictFree`. -/
theorem evalTtgirColReadConflict_nvidia_sound (target : TtgirTarget) (hNv : target.isAmd = false)
    (enc : TtgirSharedEnc) (numRows numCols elemBytes : Nat)
    (h : (evalTtgirColReadConflict target enc numRows numCols elemBytes).1 = true) :
    MaskedBankConflictFree .load .b128 fullWarpMask32
      (fun l : Fin 32 => evalSharedByteAddr enc numRows numCols elemBytes (l.val % max 1 numRows) 0) := by
  unfold evalTtgirColReadConflict at h
  simp only [hNv, Bool.false_eq_true, ite_false] at h
  exact (fastMaskedBankStats_bcf_iff .load .b128 fullWarpMask32 _).mp h

/-- **Soundness Theorem (`evalTtgirColReadConflict_amd_sound`):**
    When `evalTtgirColReadConflict` returns `true` on AMD CDNA3 or CDNA4, the canonical
    column-strided `ds_read_b128` LDS load is provably `MaskedAmdLdsConflictFree`. -/
theorem evalTtgirColReadConflict_amd_sound (enc : TtgirSharedEnc) (numRows numCols elemBytes : Nat)
    (isCdna4 : Bool)
    (h : (evalTtgirColReadConflict (if isCdna4 then .amdCdna4 else .amdCdna3)
            enc numRows numCols elemBytes).1 = true) :
    MaskedAmdLdsConflictFree (if isCdna4 then .cdna4 else .cdna3) .load .b128 fullWaveMask64
      (fun l : Fin 64 => evalSharedByteAddr enc numRows numCols elemBytes (l.val % max 1 numRows) 0) := by
  cases isCdna4
  · simp only [Bool.false_eq_true, ite_false] at h ⊢
    unfold evalTtgirColReadConflict at h
    simp only [TtgirTarget.isAmd, ite_true] at h
    exact (fastMaskedAmdLdsStats_bcf_iff .cdna3 .load .b128 fullWaveMask64 _).mp h
  · simp only [ite_true] at h ⊢
    unfold evalTtgirColReadConflict at h
    simp only [TtgirTarget.isAmd, ite_true] at h
    exact (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b128 fullWaveMask64 _).mp h

set_option maxRecDepth 4096 in
/-- **Kernel-Checked Triton `.ttgir` Theorem 1 (`#ttg.nvmma_shared`):**
    `#ttg.nvmma_shared<{swizzlingByteWidth=128}>` on `64×64 bf16` (`128B` row) is 0-conflict on
    H100 (`sm_90a`), B200 (`sm_100a`), and MI300X (`gfx942`), but **regresses to 4 stall cycles on MI350X (`gfx950`)**! -/
theorem ttgir_nvmma128_cdna4_regression :
    let nvmma128 := TtgirSharedEnc.nvmmaShared 128 false 16 false [1, 1]
    checkTtgirSharedEncValid nvmma128 64 64 2 = true ∧
    evalTtgirColReadConflict .nvidiaSm90 nvmma128 64 64 2 = (true, 0) ∧
    evalTtgirColReadConflict .nvidiaSm100 nvmma128 64 64 2 = (true, 0) ∧
    evalTtgirColReadConflict .amdCdna3 nvmma128 64 64 2 = (true, 0) ∧
    evalTtgirColReadConflict .amdCdna4 nvmma128 64 64 2 = (false, 4) := by
  decide

set_option maxRecDepth 4096 in
/-- **Kernel-Checked Triton `.ttgir` Theorem 2 (`#ttg.amd_rotating_shared` & `#ttg.swizzled_shared`):**
    `#ttg.amd_rotating_shared<{vec=8, perPhase=1, maxPhase=8}>` on `64×64 bf16` is bijective and
    **0-conflict on BOTH MI300X (`gfx942`) and MI350X (`gfx950`)**, whereas
    `#ttg.swizzled_shared<{vec=8, perPhase=1, maxPhase=8}>` is 0-conflict on H100 but regresses
    to 4 stall cycles on MI350X (`gfx950`). -/
theorem ttgir_amd_rotating_valid_and_bcf :
    let amdRot := TtgirSharedEnc.amdRotatingShared 8 1 8 [1, 0] [1, 1]
    checkTtgirSharedEncValid amdRot 64 64 2 = true ∧
    evalTtgirColReadConflict .amdCdna3 amdRot 64 64 2 = (true, 0) ∧
    evalTtgirColReadConflict .amdCdna4 amdRot 64 64 2 = (true, 0) := by
  decide

set_option maxRecDepth 4096 in
theorem ttgir_swizzled_shared_h100_vs_cdna4 :
    let swiz128 := TtgirSharedEnc.swizzledShared 8 1 8 [1, 0] [1, 1]
    checkTtgirSharedEncValid swiz128 64 64 2 = true ∧
    evalTtgirColReadConflict .nvidiaSm90 swiz128 64 64 2 = (true, 0) ∧
    evalTtgirColReadConflict .amdCdna4 swiz128 64 64 2 = (false, 4) := by
  decide

/-- **Kernel-Checked Triton `.ttgir` Theorem 3 (`#ttng.tensor_memory_encoding`):**
    `blockM=128, blockN=128, colStride=2, twoCTAs=true` is valid on `sm_100a` (`128 ≤ 512` cols),
    rejected on GeForce Blackwell `sm_120`, and `256×512 bf16` with `colStride=2, twoCTAs=false`
    requires `1024 > 512` columns and is rejected. -/
theorem ttgir_tmem_bounds_verified :
    let tmemOk  : TtgirTmemEnc := { blockM := 128, blockN := 128, colStride := 2, twoCTAs := true }
    let tmemOob : TtgirTmemEnc := { blockM := 128, blockN := 512, colStride := 2, twoCTAs := false }
    checkTtgirTmemEncValid .nvidiaSm100 tmemOk 256 128 16 = true ∧
    checkTtgirTmemEncValid .nvidiaSm120 tmemOk 256 128 16 = false ∧
    checkTtgirTmemEncValid .nvidiaSm100 tmemOob 256 512 16 = false := by
  decide

/-- Exact physical shared-memory allocation size in bytes matching Triton's
    `allocateSharedMemory` pass (accounts for `#ttg.padded_shared` padding overhead:
    `(elems + ((elems - 1) / interval) * pad) * elemBytes` across the flattened CTA buffer). -/
def ttgirSharedAllocBytes (enc : TtgirSharedEnc) (shapePerCTA : List Nat) (elemBytes : Nat) : Nat :=
  let elems := shapePerCTA.foldl (· * ·) 1
  let physElems :=
    match enc with
    | .paddedShared interval pad _ _ =>
        if interval == 0 || elems == 0 then elems
        else elems + ((elems - 1) / interval) * pad
    | _ => elems
  physElems * elemBytes

/-- Physical shared-memory allocation size is always at least the unpadded element footprint. -/
theorem ttgirSharedAllocBytes_ge_unpadded (enc : TtgirSharedEnc) (shapePerCTA : List Nat)
    (elemBytes : Nat) :
    shapePerCTA.foldl (· * ·) 1 * elemBytes ≤ ttgirSharedAllocBytes enc shapePerCTA elemBytes := by
  unfold ttgirSharedAllocBytes
  cases enc with
  | paddedShared iv pad _ _ =>
      dsimp only
      split
      · exact Nat.le_refl _
      · exact Nat.mul_le_mul_right elemBytes (Nat.le_add_right _ _)
  | _ => exact Nat.le_refl _

/-- **Regression Theorem (Cross-Checked vs Upstream Triton 3.9.0 `allocateSharedMemory`):**
    `#ttg.padded_shared` adds `((elems - 1) / interval) * pad` elements across both 2D and 3D
    pipelined `memdesc` buffers (`16×64 f16 [32:+4] = 2296B`, `3×16×64 f16 [64:+8] = 6896B`,
    `3×64×64 bf16 [64:+4] = 26104B`). -/
theorem ttgir_padded_shared_alloc_bytes_triton39 :
    ttgirSharedAllocBytes (.paddedShared 32 4 [1, 0] []) [16, 64] 2 = 2296 ∧
    ttgirSharedAllocBytes (.paddedShared 64 8 [1, 0] []) [3, 16, 64] 2 = 6896 ∧
    ttgirSharedAllocBytes (.paddedShared 64 4 [1, 0] []) [3, 64, 64] 2 = 26104 := by
  decide

/-! ### 3. Native Lean 4 `.ttgir` MLIR Text Parser -/

private def hasSubStr (s sub : String) : Bool :=
  (s.splitOn sub).length > 1

/-- Parse a target architecture string (`sm_90a`, `sm_100a`, `sm_120`, `gfx942`, `gfx950`,
    `cuda:100`, `hip:gfx950`, `cdna3`, `cdna4`, etc.). -/
def parseTtgirTarget? (s : String) : Option TtgirTarget :=
  let low := s.toLower
  if hasSubStr low "gfx950" || hasSubStr low "cdna4" || hasSubStr low "mi350" || hasSubStr low "mi355" then some .amdCdna4
  else if hasSubStr low "gfx942" || hasSubStr low "gfx940" || hasSubStr low "gfx941" || hasSubStr low "gfx90a" ||
          hasSubStr low "cdna3" || hasSubStr low "mi300" || low == "hip" || low.startsWith "hip:" then some .amdCdna3
  else if hasSubStr low "sm_120" || hasSubStr low "sm120" || hasSubStr low "cuda:120" ||
          hasSubStr low "sm_121" || hasSubStr low "sm121" || hasSubStr low "cuda:121" ||
          hasSubStr low "rtx5090" || hasSubStr low "gb10" then some .nvidiaSm120
  else if hasSubStr low "sm_100" || hasSubStr low "sm100" || hasSubStr low "cuda:100" ||
          hasSubStr low "sm_103" || hasSubStr low "sm103" || hasSubStr low "cuda:103" ||
          hasSubStr low "b200" || hasSubStr low "b300" || hasSubStr low "blackwell" then some .nvidiaSm100
  else if hasSubStr low "sm_90" || hasSubStr low "sm90" || hasSubStr low "cuda:90" ||
          hasSubStr low "h100" || hasSubStr low "h200" || hasSubStr low "hopper" then some .nvidiaSm90
  else if hasSubStr low "sm_80" || hasSubStr low "sm80" || hasSubStr low "cuda:80" ||
          hasSubStr low "sm_86" || hasSubStr low "sm86" || hasSubStr low "cuda:86" ||
          hasSubStr low "sm_89" || hasSubStr low "sm89" || hasSubStr low "cuda:89" ||
          hasSubStr low "a100" || hasSubStr low "ampere" || hasSubStr low "ada" ||
          low == "cuda" || low.startsWith "cuda:" then some .nvidiaSm80
  else none

/-- Extract the integer value immediately following `key` (e.g. `vec = 8` or `blockM = 128`). -/
private def extractKeyNat? (text key : String) : Option Nat := Id.run do
  let parts := text.splitOn key
  if parts.length < 2 then return none
  for tail in parts.tail! do
    let t := trimStr tail
    let t1 := if t.startsWith "=" then trimStr (t.drop 1).toString else t
    let digits := t1.toList.takeWhile Char.isDigit
    if !digits.isEmpty then
      if let some n := (String.ofList digits).toNat? then
        return some n
  return none

/-- Extract a boolean value immediately following `key` (e.g. `transposed = true`, `twoCTAs = true`). -/
private def extractKeyBool? (text key : String) : Option Bool := Id.run do
  let parts := text.splitOn key
  if parts.length < 2 then return none
  for tail in parts.tail! do
    let t := trimStr tail
    let t1 := if t.startsWith "=" then trimStr (t.drop 1).toString else t
    if t1.startsWith "true" then return some true
    if t1.startsWith "false" then return some false
  return none

/-- Extract a bracketed integer list following `key` (e.g. `order = [1, 0]` or `CTASplitNum = [2, 1]`). -/
private def extractKeyNatList (text key : String) : List Nat := Id.run do
  let parts := text.splitOn key
  if parts.length < 2 then return []
  for rawTail in parts.tail! do
    let tail := trimStr rawTail
    let t1 := if tail.startsWith "=" then trimStr (tail.drop 1).toString else tail
    if t1.startsWith "[" then
      let inside := ((t1.drop 1).toString.splitOn "]").headD ""
      let mut out : Array Nat := #[]
      for tok in inside.splitOn "," do
        let d := (trimStr tok).toList.takeWhile Char.isDigit
        if !d.isEmpty then
          if let some n := (String.ofList d).toNat? then
            out := out.push n
      if !out.isEmpty then return out.toList
  return []

/-- Extract all integers inside nested brackets `[[1, 0], [0, 1], ...]` for `#ttg.shared_linear` / `#ttg.linear`. -/
private def extractLinearBases (text : String) : List Nat := Id.run do
  -- Parse `offset = [[b0, b1], ...]` or `bases = [...]` into packed flat basis bitmasks
  let secStr :=
    match (text.splitOn "offset").tail? with
    | some (t :: _) => t
    | _ =>
        match (text.splitOn "bases").tail? with
        | some (t :: _) => t
        | _ => text
  let mut out : Array Nat := #[]
  let mut i := 0
  let cs := secStr.toList.toArray
  -- Look for inner `[n0, n1]` pairs or flat numbers inside `[...]`
  let mut depth := 0
  let mut curNums : Array Nat := #[]
  let mut curDigits : Array Char := #[]
  let flushNum := fun (ds : Array Char) (ns : Array Nat) =>
    if ds.isEmpty then ns
    else match (String.ofList ds.toList).toNat? with
         | some n => ns.push n
         | none => ns
  while i < cs.size do
    let c := cs[i]!
    if c == '[' then
      depth := depth + 1
      if depth == 2 then curNums := #[]
      curDigits := #[]
    else if c == ']' then
      curNums := flushNum curDigits curNums
      curDigits := #[]
      if depth == 2 then
        -- Combine 2D/1D basis vector into Nat bitmask (if 1D, just val; if 2D `[r, c]`, pack `r ||| c`)
        let v := curNums.foldl (fun acc x => acc ||| x) 0
        out := out.push v
        curNums := #[]
      else if depth == 1 && !curNums.isEmpty && out.isEmpty then
        out := curNums
        curNums := #[]
      if depth > 0 then depth := depth - 1
      if depth == 0 && !out.isEmpty then break
    else if c.isDigit then
      curDigits := curDigits.push c
    else
      curNums := flushNum curDigits curNums
      curDigits := #[]
    i := i + 1
  return out.toList

/-- Parse an element type string (`f16`, `bf16`, `f32`, `f8E4M3FN`, `i8`, `i32`, `i4`, etc.)
    into its bitwidth. -/
def parseElemBitWidth (ty : String) : Nat :=
  let t := trimStr ty
  if t == "f32" || t == "i32" || t == "si32" || t == "ui32" then 32
  else if t == "f64" || t == "i64" then 64
  else if t == "f16" || t == "bf16" || t == "i16" then 16
  else if t.startsWith "f8" || t == "i8" || t == "ui8" || t == "si8" then 8
  else if t.startsWith "f4" || t == "i4" then 4
  else if t == "i1" then 1
  else 16

/-- Parse a Triton encoding attribute body (`#ttg.swizzled_shared<...>`, `#ttg.amd_rotating_shared<...>`,
    `#ttg.nvmma_shared<...>`, `#ttg.padded_shared<...>`, `#ttg.shared_linear<...>`,
    `#ttng.tensor_memory_encoding<...>`). -/
inductive ParsedTtgirAttr where
  | shared (enc : TtgirSharedEnc)
  | tmem (enc : TtgirTmemEnc)
  deriving Repr, BEq

def parseTtgirAttr? (raw : String) : Option ParsedTtgirAttr :=
  let s := trimStr raw
  let ctaSplit :=
    let l1 := extractKeyNatList s "CTASplitNum"
    if !l1.isEmpty then l1 else extractKeyNatList s "ctaSplitNum"
  if hasSubStr s "amd_rotating_shared" then
    let vec := (extractKeyNat? s "vec").getD 1
    let perPhase := (extractKeyNat? s "perPhase").getD 1
    let maxPhase := (extractKeyNat? s "maxPhase").getD 1
    let order := extractKeyNatList s "order"
    some (.shared (.amdRotatingShared vec perPhase maxPhase order ctaSplit))
  else if hasSubStr s "swizzled_shared" then
    let vec := (extractKeyNat? s "vec").getD 1
    let perPhase := (extractKeyNat? s "perPhase").getD 1
    let maxPhase := (extractKeyNat? s "maxPhase").getD 1
    let order := extractKeyNatList s "order"
    some (.shared (.swizzledShared vec perPhase maxPhase order ctaSplit))
  else if hasSubStr s "nvmma_shared" then
    let swizW := (extractKeyNat? s "swizzlingByteWidth").getD 0
    let trans := (extractKeyBool? s "transposed").getD false
    let elemW := (extractKeyNat? s "elementBitWidth").getD 16
    let fp4 :=
      match extractKeyBool? s "fp4Padded" with
      | some b => b
      | none   => hasSubStr s "fp4Padded"
    some (.shared (.nvmmaShared swizW trans elemW fp4 ctaSplit))
  else if hasSubStr s "padded_shared" then
    -- Syntax: `#ttg.padded_shared<[32:+4] {order = [1, 0], shape = [64, 64]}>`
    let (interval, pad) :=
      match (s.splitOn ":+").tail? with
      | some (after :: _) =>
          let before := (s.splitOn ":+").headD ""
          let intDigits := (before.toList.reverse.takeWhile Char.isDigit).reverse
          let padDigits := after.toList.takeWhile Char.isDigit
          ((String.ofList intDigits).toNat?.getD 32, (String.ofList padDigits).toNat?.getD 0)
      | _ => (32, 0)
    let order := extractKeyNatList s "order"
    some (.shared (.paddedShared interval pad order ctaSplit))
  else if hasSubStr s "shared_linear" || (hasSubStr s "#ttg.linear<" && hasSubStr s "offset") then
    let bases := extractLinearBases s
    some (.shared (.sharedLinear bases.length bases.length bases))
  else if hasSubStr s "tensor_memory_encoding" then
    let bm := (extractKeyNat? s "blockM").getD 128
    let bn := (extractKeyNat? s "blockN").getD 128
    let cs := (extractKeyNat? s "colStride").getD 1
    let twoCtas :=
      (extractKeyBool? s "twoCTAs").getD
        ((extractKeyBool? s "two_ctas").getD (hasSubStr s "twoCTAs = true" || hasSubStr s "cta_group = 2"))
    some (.tmem { blockM := bm, blockN := bn, colStride := cs, twoCTAs := twoCtas, ctaSplitNum := ctaSplit })
  else
    none

/-- Parse `!ttg.memdesc<RxCxElemTy, #enc, #space>` from an MLIR line, returning
    `(shape, elemBitWidth, encRef, isTmemSpace)`. -/
private def extractMemDesc? (line : String) : Option (List Nat × Nat × String × Bool) := Id.run do
  let parts := line.splitOn "memdesc<"
  if parts.length < 2 then return none
  let tail := parts[1]!
  -- Extract balanced `<...>` body
  let cs := tail.toList.toArray
  let mut depth : Nat := 1
  let mut i : Nat := 0
  let mut bodyChars : Array Char := #[]
  while i < cs.size && depth > 0 do
    let c := cs[i]!
    if c == '<' then depth := depth + 1
    else if c == '>' then depth := depth - 1
    if depth > 0 then bodyChars := bodyChars.push c
    i := i + 1
  let body := trimStr (String.ofList bodyChars.toList)
  -- Split top-level commas (outside `<...>` and `{...}` and `[...]`)
  let mut segs : Array String := #[]
  let mut cur : Array Char := #[]
  let mut ang := 0
  let mut curB := 0
  let mut sq := 0
  for c in body.toList do
    if c == '<' then ang := ang + 1
    else if c == '>' && ang > 0 then ang := ang - 1
    else if c == '{' then curB := curB + 1
    else if c == '}' && curB > 0 then curB := curB - 1
    else if c == '[' then sq := sq + 1
    else if c == ']' && sq > 0 then sq := sq - 1
    if c == ',' && ang == 0 && curB == 0 && sq == 0 then
      segs := segs.push (trimStr (String.ofList cur.toList))
      cur := #[]
    else
      cur := cur.push c
  if !cur.isEmpty then segs := segs.push (trimStr (String.ofList cur.toList))
  if segs.size < 2 then return none
  let shapeTy := segs[0]!
  let encTok := segs[1]!
  let spaceTok := segs.getD 2 ""
  -- Parse `64x128xbf16`
  let xParts := shapeTy.splitOn "x"
  if xParts.length < 2 then return none
  let elemTy := xParts.getLast!
  let elemBits := parseElemBitWidth elemTy
  let mut dims : Array Nat := #[]
  for dTok in xParts.dropLast do
    if let some d := (trimStr dTok).toNat? then
      dims := dims.push d
  if dims.isEmpty then return none
  let isTmem := hasSubStr spaceTok "tensor_memory" || hasSubStr spaceTok "tmem" ||
                hasSubStr encTok "tensor_memory_encoding"
  return some (dims.toList, elemBits, encTok, isTmem)

/-- Parsed shared-memory allocation site from `.ttgir`. -/
structure TtgirSharedAllocSite where
  lineNo       : Nat
  kernelName   : String
  encName      : String
  enc          : TtgirSharedEnc
  shape        : List Nat
  shapePerCTA  : List Nat
  numRows      : Nat
  numCols      : Nat
  elemBits     : Nat
  totalBytes   : Nat
  valid        : Bool
  bcf          : Bool
  stallMetric  : Nat
  errors       : Array String
  deriving Repr

/-- Parsed Blackwell TMEM allocation site from `.ttgir`. -/
structure TtgirTmemAllocSite where
  lineNo       : Nat
  kernelName   : String
  encName      : String
  enc          : TtgirTmemEnc
  shape        : List Nat
  elemBits     : Nat
  requiredCols : Nat
  valid        : Bool
  errors       : Array String
  deriving Repr

/-- Complete `.ttgir` module audit result. -/
structure TtgirModuleResult where
  arch            : String
  target          : TtgirTarget
  kernels         : Array String
  sharedAllocs    : Array TtgirSharedAllocSite
  tmemAllocs      : Array TtgirTmemAllocSite
  localLoadOps    : Nat
  localStoreOps   : Nat
  tmemLoadOps     : Nat
  tmemStoreOps    : Nat
  tcgen5MmaOps    : Nat
  totalSmemBytes  : Nat
  totalTmemCols   : Nat
  errors          : Array String
  warnings        : Array String
  deriving Repr

/-- Extract kernel name from `tt.func ... @name(`. -/
private def parseFuncName? (line : String) : Option String :=
  if !(hasSubStr line "tt.func") then none
  else
    match (line.splitOn "@").tail? with
    | some (after :: _) =>
        let nm := (after.splitOn "(").headD ""
        let nm' := trimStr nm
        if nm'.isEmpty then none else some nm'
    | _ => none

/-- Extract module target string from `ttg.target = "..."` / `"ttg.target" = "..."`
    or `ttg.compute-capability = N`. -/
private def detectModuleTarget? (text : String) : Option TtgirTarget :=
  match (text.splitOn "ttg.target").tail? with
  | some (after :: _) =>
      let rhs := match (after.splitOn "=").tail? with
        | some (r :: _) => r
        | _ => after
      match (rhs.splitOn "\"").tail? with
      | some (tStr :: _) => parseTtgirTarget? tStr
      | _ => none
  | _ =>
      match extractKeyNat? text "ttg.compute-capability" with
      | some cc =>
          if cc >= 120 then some .nvidiaSm120
          else if cc >= 100 then some .nvidiaSm100
          else if cc >= 90 then some .nvidiaSm90
          else some .nvidiaSm80
      | none => none

private def extractSsaDef? (ln : String) : Option String :=
  let s := trimStr ln
  if s.startsWith "%" && hasSubStr s "=" then
    let lhs := trimStr (s.splitOn "=" |>.headD "")
    let tok := trimStr (lhs.splitOn " " |>.headD "")
    if tok.startsWith "%" then some tok else none
  else none

private def extractLocalDeallocArg? (ln : String) : Option String :=
  if !hasSubStr ln "ttg.local_dealloc" then none
  else
    let parts := ln.splitOn "ttg.local_dealloc"
    if parts.length < 2 then none
    else
      let after := trimStr (String.intercalate "ttg.local_dealloc" parts.tail!)
      let tok := ((after.splitOn " " |>.headD "").splitOn ":" |>.headD "").splitOn "," |>.headD ""
      let tok := trimStr tok
      if tok.startsWith "%" then some tok else none

/-- Audit an entire Triton / Gluon `.ttgir` MLIR file natively in Lean 4 (zero Python). -/
def auditTtgirText (ttgir : String) (archOpt : String := "auto") : TtgirModuleResult := Id.run do
  let target : TtgirTarget :=
    if archOpt.isEmpty || archOpt.toLower == "auto" then
      (detectModuleTarget? ttgir).getD .nvidiaSm100
    else
      (parseTtgirTarget? archOpt).getD .nvidiaSm100

  let lines := (ttgir.splitOn "\n").toArray
  let mut aliasMap : Std.HashMap String ParsedTtgirAttr := {}
  let mut kernels : Array String := #[]
  let mut curKernel := "<module>"
  let mut sharedAllocs : Array TtgirSharedAllocSite := #[]
  let mut tmemAllocs : Array TtgirTmemAllocSite := #[]
  let mut localLoads := 0
  let mut localStores := 0
  let mut tmemLoads := 0
  let mut tmemStores := 0
  let mut tcgen5Mmas := 0
  let mut totalSmemBytes := 0
  let mut curFuncSmemBytes := 0
  let mut curFuncPeakSmemBytes := 0
  let mut maxFuncSmemBytes := 0
  let mut liveAllocBytes : Std.HashMap String Nat := {}
  let mut totalTmemCols := 0
  let mut curFuncTmemCols := 0
  let mut maxFuncTmemCols := 0
  let mut errors : Array String := #[]
  let mut warnings : Array String := #[]
  let mut tmemAllocTwoCtas : Array Bool := #[]
  let mut mmaTwoCtas : Array Bool := #[]

  -- Pass 1: collect top-level `#alias = #ttg.*` / `#ttng.*` attribute definitions
  for raw in lines do
    let ln := trimStr raw
    if ln.startsWith "#" && hasSubStr ln "=" then
      let eqParts := ln.splitOn "="
      if eqParts.length ≥ 2 then
        let aliasName := trimStr eqParts[0]!
        let rhs := trimStr (String.intercalate "=" eqParts.tail!)
        if let some attr := parseTtgirAttr? rhs then
          aliasMap := aliasMap.insert aliasName attr

  -- Pass 2: walk ops, resolve memdesc encodings, and verify layouts / bank conflicts / TMEM bounds
  let mut lineIdx := 0
  for raw in lines do
    lineIdx := lineIdx + 1
    let ln := trimStr raw
    if ln.isEmpty || ln.startsWith "//" then continue
    if let some kn := parseFuncName? ln then
      if curFuncPeakSmemBytes > target.smemLimitBytes then
        errors := errors.push s!"({curKernel}): static local_alloc SMEM {curFuncPeakSmemBytes}B exceeds {target.toArchString} capacity {target.smemLimitBytes}B"
      if curFuncTmemCols > SM100_MAX_TMEM_COLS then
        errors := errors.push s!"({curKernel}): TMEM allocations require {curFuncTmemCols} cols > SM100 hardware limit 512"
      curKernel := kn
      curFuncSmemBytes := 0
      curFuncPeakSmemBytes := 0
      liveAllocBytes := {}
      curFuncTmemCols := 0
      if !kernels.contains kn then kernels := kernels.push kn
    if let some deallocVar := extractLocalDeallocArg? ln then
      if let some sz := liveAllocBytes[deallocVar]? then
        curFuncSmemBytes := curFuncSmemBytes - sz
        liveAllocBytes := liveAllocBytes.erase deallocVar
    if hasSubStr ln "ttg.local_load" then localLoads := localLoads + 1
    if hasSubStr ln "ttg.local_store" then localStores := localStores + 1
    if hasSubStr ln "ttng.tmem_load" then tmemLoads := tmemLoads + 1
    if hasSubStr ln "ttng.tmem_store" then tmemStores := tmemStores + 1
    if hasSubStr ln "ttng.tc_gen5_mma" then
      tcgen5Mmas := tcgen5Mmas + 1
      if !target.supportsTmem then
        errors := errors.push s!"line {lineIdx}: ttng.tc_gen5_mma unsupported on target {target.toArchString} (requires sm_100a)"
      if let some tc := extractKeyBool? ln "two_ctas" then
        mmaTwoCtas := mmaTwoCtas.push tc
      else if hasSubStr ln "two_ctas" then
        mmaTwoCtas := mmaTwoCtas.push true

    let isLocalAlloc := hasSubStr ln "ttg.local_alloc"
    let isTmemAlloc := hasSubStr ln "ttng.tmem_alloc"
    if isLocalAlloc || isTmemAlloc then
      if let some (shape, elemBits, encTok, isTmemSpace) := extractMemDesc? ln then
        let resolved? : Option ParsedTtgirAttr :=
          match aliasMap[encTok]? with
          | some a => some a
          | none => parseTtgirAttr? encTok
        match resolved? with
        | some (.shared enc) =>
            let spCta := computeShapePerCTA shape enc.ctaSplit
            let (numRows, numCols) := extractRowColDims spCta enc.order
            let elemBytes := max 1 (elemBits / 8)
            let bytes := ttgirSharedAllocBytes enc spCta elemBytes
            curFuncSmemBytes := curFuncSmemBytes + bytes
            if let some defVar := extractSsaDef? ln then
              liveAllocBytes := liveAllocBytes.insert defVar bytes
            curFuncPeakSmemBytes := max curFuncPeakSmemBytes curFuncSmemBytes
            maxFuncSmemBytes := max maxFuncSmemBytes curFuncPeakSmemBytes
            totalSmemBytes := maxFuncSmemBytes
            let valid := checkTtgirSharedEncValid enc numRows numCols elemBytes
            let (bcf, stallMetric) := evalTtgirColReadConflict target enc numRows numCols elemBytes
            let mut siteErrs : Array String := #[]
            if !valid then
              let msg := s!"line {lineIdx} ({curKernel}): invalid shared encoding {encTok} for shapePerCTA={spCta} (elemBits={elemBits})"
              siteErrs := siteErrs.push msg
              errors := errors.push msg
            if !bcf then
              let msg :=
                if target.isAmd then
                  s!"line {lineIdx} ({curKernel}): {encTok} has {stallMetric} LDS stall cycle(s) on {target.toArchString} (shapePerCTA={spCta})"
                else
                  s!"line {lineIdx} ({curKernel}): {encTok} has {stallMetric + 1}-way SMEM bank conflict on {target.toArchString} (shapePerCTA={spCta})"
              warnings := warnings.push msg
            sharedAllocs := sharedAllocs.push {
              lineNo := lineIdx, kernelName := curKernel, encName := encTok, enc := enc,
              shape := shape, shapePerCTA := spCta, numRows := numRows, numCols := numCols,
              elemBits := elemBits, totalBytes := bytes, valid := valid, bcf := bcf,
              stallMetric := stallMetric, errors := siteErrs
            }
        | some (.tmem enc) =>
            let spCta := computeShapePerCTA shape enc.ctaSplitNum
            let allocRows := spCta.getD 0 128
            let allocCols := spCta.getD 1 128
            let reqCols := ttgirTmemRequiredCols enc allocRows allocCols elemBits
            curFuncTmemCols := curFuncTmemCols + reqCols
            maxFuncTmemCols := max maxFuncTmemCols curFuncTmemCols
            totalTmemCols := maxFuncTmemCols
            tmemAllocTwoCtas := tmemAllocTwoCtas.push enc.twoCTAs
            let valid := checkTtgirTmemEncValid target enc allocRows allocCols elemBits
            let mut siteErrs : Array String := #[]
            if !target.supportsTmem then
              let msg := s!"line {lineIdx} ({curKernel}): ttng.tmem_alloc unsupported on {target.toArchString} (requires sm_100a)"
              siteErrs := siteErrs.push msg
              errors := errors.push msg
            else if !valid then
              let msg := s!"line {lineIdx} ({curKernel}): invalid TMEM encoding {encTok} (blockM={enc.blockM}, blockN={enc.blockN}, colStride={enc.colStride}, reqCols={reqCols}, limit=512)"
              siteErrs := siteErrs.push msg
              errors := errors.push msg
            tmemAllocs := tmemAllocs.push {
              lineNo := lineIdx, kernelName := curKernel, encName := encTok, enc := enc,
              shape := shape, elemBits := elemBits, requiredCols := reqCols,
              valid := valid, errors := siteErrs
            }
        | none =>
            if isTmemAlloc || isTmemSpace then
              if !target.supportsTmem then
                errors := errors.push s!"line {lineIdx} ({curKernel}): ttng.tmem_alloc unsupported on {target.toArchString} (requires sm_100a)"

  -- Final function capacity & 2-CTA consistency checks
  if curFuncPeakSmemBytes > target.smemLimitBytes then
    errors := errors.push s!"({curKernel}): static local_alloc SMEM {curFuncPeakSmemBytes}B exceeds {target.toArchString} capacity {target.smemLimitBytes}B"
  if curFuncTmemCols > SM100_MAX_TMEM_COLS then
    errors := errors.push s!"({curKernel}): TMEM allocations require {curFuncTmemCols} cols > SM100 hardware limit 512"
  if !tmemAllocTwoCtas.isEmpty && !mmaTwoCtas.isEmpty then
    for mtc in mmaTwoCtas do
      if !tmemAllocTwoCtas.contains mtc then
        errors := errors.push s!"ttng.tc_gen5_mma two_ctas={mtc} has no matching ttng.tmem_alloc with twoCTAs={mtc}"

  return {
    arch := target.toArchString, target := target, kernels := kernels,
    sharedAllocs := sharedAllocs, tmemAllocs := tmemAllocs,
    localLoadOps := localLoads, localStoreOps := localStores,
    tmemLoadOps := tmemLoads, tmemStoreOps := tmemStores, tcgen5MmaOps := tcgen5Mmas,
    totalSmemBytes := totalSmemBytes, totalTmemCols := totalTmemCols,
    errors := errors, warnings := warnings
  }

/-- Format a `List Nat` in Python/Gluon list syntax `[1, 0]`. -/
private def fmtPyNatList (xs : List Nat) : String :=
  "[" ++ String.intercalate ", " (xs.map toString) ++ "]"

/-- Search for a verified 0-conflict Triton/Gluon `PaddedSharedLayout` candidate for `(numRows, numCols)`. -/
private def findVerifiedPaddedFix (target : TtgirTarget) (r c eb : Nat)
    (order ctaSplit : List Nat) : Option String := Id.run do
  let rawIntervals : List Nat := [c, 128 / eb, 64 / eb, 32 / eb, 16 / eb]
  let rawPads : List Nat := [16 / eb, 8 / eb, 4 / eb, 32 / eb, 1, 2, 4, 8]
  for iv in rawIntervals do
    if iv == 0 then continue
    for pad in rawPads do
      if pad == 0 then continue
      let cand := TtgirSharedEnc.paddedShared iv pad order ctaSplit
      if checkTtgirSharedEncValid cand r c eb then
        let (ok, _) := evalTtgirColReadConflict target cand r c eb
        if ok then
          return some s!"PaddedSharedLayout(interval_padding_pairs=[[{iv}, {pad}]], order={fmtPyNatList order})"
  return none

/-- Search for a verified 0-conflict Triton/Gluon `SwizzledSharedLayout` / `AMDRotatingSharedLayout`
    candidate for `(numRows, numCols)` (backed by `checkTtgirSharedEncValid` and
    `evalTtgirColReadConflict`). -/
private def findVerifiedSwizzledFix (target : TtgirTarget) (r c eb : Nat)
    (order ctaSplit : List Nat) : Option String := Id.run do
  let vecs : List Nat := [max 1 (16 / eb), max 1 (8 / eb), max 1 (4 / eb)]
  let phases : List (Nat × Nat) := [(1, 8), (1, 4), (2, 4), (1, 16), (2, 8), (4, 4), (4, 2), (1, 2)]
  if target.isAmd then
    for vec in vecs do
      for (p, mp) in phases do
        let cand := TtgirSharedEnc.amdRotatingShared vec p mp order ctaSplit
        if checkTtgirSharedEncValid cand r c eb then
          let (ok, _) := evalTtgirColReadConflict target cand r c eb
          if ok then
            return some s!"AMDRotatingSharedLayout(vec={vec}, per_phase={p}, max_phase={mp}, order={fmtPyNatList order})"
  for vec in vecs do
    for (p, mp) in phases do
      let cand := TtgirSharedEnc.swizzledShared vec p mp order ctaSplit
      if checkTtgirSharedEncValid cand r c eb then
        let (ok, _) := evalTtgirColReadConflict target cand r c eb
        if ok then
          return some s!"SwizzledSharedLayout(vec={vec}, per_phase={p}, max_phase={mp}, order={fmtPyNatList order})"
  return none

/-- Suggest a verified 0-conflict Triton/Gluon shared-memory layout fix for a conflicting
    `TtgirSharedAllocSite`. Uses `s.numRows`/`s.numCols` (handling 2D and 3D+ pipelined
    `memdesc`s alike) and emits Gluon-native `PaddedSharedLayout`, `SwizzledSharedLayout`,
    `AMDRotatingSharedLayout`, or `NVMMASharedLayout` parameters verified by
    `checkTtgirSharedEncValid` and `evalTtgirColReadConflict`. -/
def suggestTtgirGluonFix (target : TtgirTarget) (s : TtgirSharedAllocSite) : Option String :=
  if s.bcf then none
  else
    let r := s.numRows
    let c := s.numCols
    let eb := max 1 (s.elemBits / 8)
    let order := s.enc.order
    let ctaSplit := s.enc.ctaSplit
    match s.enc with
    | .paddedShared _ _ _ _ =>
        match findVerifiedPaddedFix target r c eb order ctaSplit with
        | some pf => some pf
        | none => findVerifiedSwizzledFix target r c eb order ctaSplit
    | .nvmmaShared _ trans elemBits fp4 _ =>
        if !target.isAmd then
          let nvmmaHit := ([128, 64, 32] : List Nat).findSome? fun sw =>
            let cand := TtgirSharedEnc.nvmmaShared sw trans elemBits fp4 ctaSplit
            if checkTtgirSharedEncValid cand r c eb && (evalTtgirColReadConflict target cand r c eb).1 then
              some s!"NVMMASharedLayout(swizzling_byte_width={sw}, transposed={if trans then "True" else "False"}, element_bitwidth={elemBits})"
            else none
          match nvmmaHit with
          | some f => some f
          | none =>
              match findVerifiedSwizzledFix target r c eb order ctaSplit with
              | some sf => some sf
              | none => findVerifiedPaddedFix target r c eb order ctaSplit
        else
          match findVerifiedSwizzledFix target r c eb order ctaSplit with
          | some sf => some sf
          | none => findVerifiedPaddedFix target r c eb order ctaSplit
    | _ =>
        match findVerifiedSwizzledFix target r c eb order ctaSplit with
        | some sf => some sf
        | none => findVerifiedPaddedFix target r c eb order ctaSplit

/-! ### 4. JSON Serializer & Standalone Lean 4 Certificate Emitter -/

private abbrev ttgJsonStr := TileCert.Isa.jsonStr

private def natListJson (xs : List Nat) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def sharedAllocToJson (s : TtgirSharedAllocSite) : String :=
  let kindStr := match s.enc with
    | .swizzledShared _ _ _ _ _    => "swizzled_shared"
    | .amdRotatingShared _ _ _ _ _ => "amd_rotating_shared"
    | .nvmmaShared _ _ _ _ _       => "nvmma_shared"
    | .paddedShared _ _ _ _        => "padded_shared"
    | .sharedLinear _ _ _          => "shared_linear"
  let errsJson := "[" ++ String.intercalate "," (s.errors.toList.map ttgJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"line\":{s.lineNo}",
    s!"\"kernel\":{ttgJsonStr s.kernelName}",
    s!"\"encoding_name\":{ttgJsonStr s.encName}",
    s!"\"encoding_kind\":{ttgJsonStr kindStr}",
    s!"\"shape\":{natListJson s.shape}",
    s!"\"shape_per_cta\":{natListJson s.shapePerCTA}",
    s!"\"num_rows\":{s.numRows}",
    s!"\"num_cols\":{s.numCols}",
    s!"\"elem_bits\":{s.elemBits}",
    s!"\"total_bytes\":{s.totalBytes}",
    s!"\"valid\":{s.valid}",
    s!"\"bank_conflict_free\":{s.bcf}",
    s!"\"stall_metric\":{s.stallMetric}",
    s!"\"errors\":{errsJson}"
  ] ++ "}"

private def tmemAllocToJson (t : TtgirTmemAllocSite) : String :=
  let errsJson := "[" ++ String.intercalate "," (t.errors.toList.map ttgJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"line\":{t.lineNo}",
    s!"\"kernel\":{ttgJsonStr t.kernelName}",
    s!"\"encoding_name\":{ttgJsonStr t.encName}",
    s!"\"shape\":{natListJson t.shape}",
    s!"\"elem_bits\":{t.elemBits}",
    s!"\"block_m\":{t.enc.blockM}",
    s!"\"block_n\":{t.enc.blockN}",
    s!"\"col_stride\":{t.enc.colStride}",
    s!"\"two_ctas\":{t.enc.twoCTAs}",
    s!"\"required_cols\":{t.requiredCols}",
    s!"\"valid\":{t.valid}",
    s!"\"errors\":{errsJson}"
  ] ++ "}"

def ttgirModuleResultToJson (r : TtgirModuleResult) (sourceName : String := "") : String :=
  let ksJson := "[" ++ String.intercalate "," (r.kernels.toList.map ttgJsonStr) ++ "]"
  let shJson := "[" ++ String.intercalate "," (r.sharedAllocs.toList.map sharedAllocToJson) ++ "]"
  let tmJson := "[" ++ String.intercalate "," (r.tmemAllocs.toList.map tmemAllocToJson) ++ "]"
  let errsJson := "[" ++ String.intercalate "," (r.errors.toList.map ttgJsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (r.warnings.toList.map ttgJsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    "\"verifier\":\"tilecert-lean\"",
    "\"isa\":\"ttgir\"",
    s!"\"source\":{ttgJsonStr sourceName}",
    s!"\"arch\":{ttgJsonStr r.arch}",
    s!"\"ok\":{r.errors.isEmpty}",
    s!"\"kernels\":{ksJson}",
    s!"\"shared_allocs\":{shJson}",
    s!"\"tmem_allocs\":{tmJson}",
    s!"\"local_load_ops\":{r.localLoadOps}",
    s!"\"local_store_ops\":{r.localStoreOps}",
    s!"\"tmem_load_ops\":{r.tmemLoadOps}",
    s!"\"tmem_store_ops\":{r.tmemStoreOps}",
    s!"\"tcgen5_mma_ops\":{r.tcgen5MmaOps}",
    s!"\"total_smem_bytes\":{r.totalSmemBytes}",
    s!"\"total_tmem_cols\":{r.totalTmemCols}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

private def sharedEncToLeanExpr : TtgirSharedEnc → String
  | .swizzledShared v p m ord sp =>
      s!"TtgirSharedEnc.swizzledShared {v} {p} {m} {repr ord} {repr sp}"
  | .amdRotatingShared v p m ord sp =>
      s!"TtgirSharedEnc.amdRotatingShared {v} {p} {m} {repr ord} {repr sp}"
  | .nvmmaShared w tr eb fp4 sp =>
      s!"TtgirSharedEnc.nvmmaShared {w} {tr} {eb} {fp4} {repr sp}"
  | .paddedShared iv pad ord sp =>
      s!"TtgirSharedEnc.paddedShared {iv} {pad} {repr ord} {repr sp}"
  | .sharedLinear ib ob bs =>
      s!"TtgirSharedEnc.sharedLinear {ib} {ob} {repr bs}"

private def targetToLeanExpr : TtgirTarget → String
  | .nvidiaSm80  => "TtgirTarget.nvidiaSm80"
  | .nvidiaSm90  => "TtgirTarget.nvidiaSm90"
  | .nvidiaSm100 => "TtgirTarget.nvidiaSm100"
  | .nvidiaSm120 => "TtgirTarget.nvidiaSm120"
  | .amdCdna3    => "TtgirTarget.amdCdna3"
  | .amdCdna4    => "TtgirTarget.amdCdna4"

/-- Emit a standalone Lean 4 proof certificate for every verified shared-memory and TMEM layout
    in a `.ttgir` module (zero `String` evaluation in `by decide`; checkable with `lake env lean`). -/
def emitTtgirCertLean (r : TtgirModuleResult) (sourceName : String := "module.ttgir") : String := Id.run do
  let mut lines : Array String := #[
    "/-",
    s!"  TileCert Standalone Triton TTGIR Certificate ({sanitizeCommentStr sourceName})",
    s!"  Target: {r.arch} | Shared Allocs: {r.sharedAllocs.size} | TMEM Allocs: {r.tmemAllocs.size}",
    "  Check independently via: lake env lean <this_file.lean>",
    "-/",
    "import TileCert.Isa.Ttgir",
    "",
    "open TileCert.Isa.Ttgir",
    "open TileCert.Hardware",
    "",
    "set_option maxRecDepth 4096",
    ""
  ]
  let mut idx := 0
  for s in r.sharedAllocs do
    idx := idx + 1
    let encExpr := sharedEncToLeanExpr s.enc
    let elemBytes := max 1 (s.elemBits / 8)
    if s.valid then
      lines := lines.push s!"theorem ttgir_shared_valid_{idx} :"
      lines := lines.push s!"    ttgirSharedEncValid ({encExpr}) {s.numRows} {s.numCols} {elemBytes} :="
      lines := lines.push s!"  checkTtgirSharedEncValid_sound ({encExpr}) {s.numRows} {s.numCols} {elemBytes} (by decide)"
      lines := lines.push ""
    if s.bcf then
      if r.target.isAmd then
        let isC4 := r.target == .amdCdna4
        let archStr := if isC4 then "AmdGpuArch.cdna4" else "AmdGpuArch.cdna3"
        lines := lines.push s!"theorem ttgir_shared_bcf_{idx} :"
        lines := lines.push s!"    MaskedAmdLdsConflictFree {archStr} .load .b128 fullWaveMask64"
        lines := lines.push s!"      (fun l : Fin 64 => evalSharedByteAddr ({encExpr}) {s.numRows} {s.numCols} {elemBytes} (l.val % max 1 {s.numRows}) 0) :="
        lines := lines.push s!"  evalTtgirColReadConflict_amd_sound ({encExpr}) {s.numRows} {s.numCols} {elemBytes} {isC4} (by decide)"
        lines := lines.push ""
      else
        lines := lines.push s!"theorem ttgir_shared_bcf_{idx} :"
        lines := lines.push s!"    MaskedBankConflictFree .load .b128 fullWarpMask32"
        lines := lines.push s!"      (fun l : Fin 32 => evalSharedByteAddr ({encExpr}) {s.numRows} {s.numCols} {elemBytes} (l.val % max 1 {s.numRows}) 0) :="
        lines := lines.push s!"  evalTtgirColReadConflict_nvidia_sound {targetToLeanExpr r.target} rfl ({encExpr}) {s.numRows} {s.numCols} {elemBytes} (by decide)"
        lines := lines.push ""

  let mut tidx := 0
  for t in r.tmemAllocs do
    tidx := tidx + 1
    if t.valid then
      let spCta := computeShapePerCTA t.shape t.enc.ctaSplitNum
      let allocRows := spCta.getD 0 128
      let allocCols := spCta.getD 1 128
      let encExpr := s!"\{ blockM := {t.enc.blockM}, blockN := {t.enc.blockN}, colStride := {t.enc.colStride}, twoCTAs := {t.enc.twoCTAs}, ctaSplitNum := {repr t.enc.ctaSplitNum} }"
      lines := lines.push s!"theorem ttgir_tmem_valid_{tidx} :"
      lines := lines.push s!"    ttgirTmemEncValid {targetToLeanExpr r.target} {encExpr} {allocRows} {allocCols} {t.elemBits} :="
      lines := lines.push s!"  checkTtgirTmemEncValid_sound {targetToLeanExpr r.target} {encExpr} {allocRows} {allocCols} {t.elemBits} (by decide)"
      lines := lines.push ""

  return String.intercalate "\n" lines.toList

end TileCert.Isa.Ttgir
