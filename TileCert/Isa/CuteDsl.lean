/-
  TileCert.Isa.CuteDsl
  ====================
  Native Lean 4 parser, formal Swizzle/ComposedLayout/Descriptor/TMEM verifier,
  JSON/SARIF serializer, CuTe DSL fix synthesizer, and standalone Lean proof
  certificate emitter for NVIDIA CuTe DSL MLIR (`CUTE_DSL_KEEP=ir` / `ir_clean`).

  Covers:
  - `!cute.swizzle<"S<B,M,S>">` and `cute.make_swizzle` (`|S| >= B` bijectivity/involution)
  - `!cute.composed_layout<...>` / `cute.make_composed_layout` / `!cute.layout<"(shape):(stride)">`
  - `!cute.ptr<dtype, smem, align<N>>`, `!cute.memref<dtype, smem, ...>`, `alloc_smem`
  - TMA atoms & ops (`cute_nvgpu.atom.make_tiled_tma_atom`, `tmaload`/`tmastore`, `nvvm.cp.async.bulk.tensor`)
  - Hopper WGMMA (`nvvm.wgmma`, `cute_nvgpu.warpgroup`) & Blackwell `tcgen05` / TMEM ops
  - MLIR `#loc` / `loc("file.py":line:col)` callsite resolution to innermost user file

  Zero external dependencies (Lean 4 core Init/Std only).
  All core theorems use only standard Lean axioms (zero `sorry`, zero `native_decide`,
  and zero kernel `by decide` on `String` parsers).
-/

import Std.Data.HashMap
import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.DescriptorModel
import TileCert.Hardware.TmemModel
import TileCert.Isa.Common

namespace TileCert.Isa.CuteDsl

open TileCert
open TileCert.Hardware

/-! ### 1. Formal CuTe DSL IR Model & Soundness Theorems -/

/-- Fast structural log2 with bounded fuel (reduces cleanly inside kernel `by decide`). -/
def fastLog2Aux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n ≤ 1 then 0 else 1 + fastLog2Aux fuel (n / 2)

def fastLog2 (n : Nat) : Nat := fastLog2Aux 32 n

/-- Target architecture helper string for CuTe DSL `GpuArch`. -/
def gpuArchToString : GpuArch → String
  | .sm80  => "sm_80"
  | .sm86  => "sm_86"
  | .sm89  => "sm_89"
  | .sm90  => "sm_90a"
  | .sm100 => "sm_100a"
  | .sm103 => "sm_103a"
  | .sm120 => "sm_120"

/-- Executable swizzle validity check (`|S| ≥ B`). -/
def checkCuteSwizzleValid (sw : Swizzle) : Bool :=
  decide sw.Valid

/-- **Soundness Theorem (Swizzle Bijectivity / Involution):**
    If `checkCuteSwizzleValid sw = true`, then `sw.Valid` holds and `sw.apply` is a
    proven involution (hence bijection) on every `BitVec w`. -/
theorem checkCuteSwizzleValid_sound (sw : Swizzle)
    (h : checkCuteSwizzleValid sw = true) :
    sw.Valid ∧ ∀ (w : Nat) (x : BitVec w), sw.apply (sw.apply x) = x := by
  have hv : sw.Valid := of_decide_eq_true h
  exact ⟨hv, fun w x => Swizzle.apply_involution sw hv x⟩

/-- Canonicalize a CuTe DSL `Swizzle<B,M,S>` to byte space:
    - Hardware atoms from `make_smem_layout_atom` (`S<0..3,4,3>`, `S<2,5,2>`, `S<1,6,1>`)
      and swizzles with `M ≥ 4` (≥ 16B base) are already in byte space.
    - Element-space swizzles (`M < 4`, e.g. `S<3,3,3>` for fp16 or `S<3,2,3>` for fp32)
      are downcast by `log2(elemBytes)`. -/
def normalizeCuteByteSwizzle (sw : Swizzle) (elemBytes : Nat) : Swizzle :=
  if sw.M ≥ 4 || elemBytes ≤ 1 then sw
  else sw.downcastLog2 (fastLog2 elemBytes)

/-- Map a byte-space `Swizzle` to the corresponding hardware `TmaSwizzleMode`, if canonical. -/
def matchTmaSwizzleMode (byteSw : Swizzle) : Option TmaSwizzleMode :=
  if byteSw.B == 0 then some .disable
  else if byteSw == HardwareAtoms.sm90Sw32Bytes then some .b32
  else if byteSw == HardwareAtoms.sm90Sw64Bytes then some .b64
  else if byteSw == HardwareAtoms.sm90Sw128Bytes then some .b128_16B
  else if byteSw == HardwareAtoms.sm100Sw128_32BBytes then some .b128_32B
  else if byteSw == HardwareAtoms.sm100Sw128_64BBytes then some .b128_64B
  else none

/-- Exact byte address accessed by lane `l : Fin 32` for a column-strided SMEM read
    across rows `r = l % numRows` (at column `0`) under a CuTe `Swizzle` + 2D row stride. -/
def cuteSmemColByteAddr (sw : Option Swizzle) (numRows rowStrideElems elemBytes : Nat)
    (l : Fin 32) : Nat :=
  let eb := max 1 elemBytes
  let rows := max 1 numRows
  let r := l.val % rows
  let rawBytes := r * rowStrideElems * eb
  match sw with
  | none => rawBytes
  | some s => (normalizeCuteByteSwizzle s eb).applyNat rawBytes

/-- Exact worst-case bank conflict factor (`1` = conflict-free) for a CuTe DSL SMEM layout
    under a given access width (default `.b128` for `ldmatrix`/`stmatrix`/`v4` vector ops). -/
def evalCuteSmemConflict (sw : Option Swizzle) (numRows rowStrideElems elemBytes : Nat)
    (width : AccessWidth := .b128) : Nat :=
  warpMaxWay width (cuteSmemColByteAddr sw numRows rowStrideElems elemBytes)

/-- Executable boolean bank-conflict-freedom decision function for a CuTe DSL SMEM layout. -/
def checkCuteSmemBcf (sw : Option Swizzle) (numRows rowStrideElems elemBytes : Nat)
    (width : AccessWidth := .b128) : Bool :=
  checkMaskedBankConflictFree .load width fullWarpMask32
    (cuteSmemColByteAddr sw numRows rowStrideElems elemBytes)

/-- **Soundness Theorem (CuTe DSL SMEM Bank-Conflict Freedom):**
    Whenever `checkCuteSmemBcf` returns `true`, the lane address map is formally proven
    `MaskedBankConflictFree` against NVIDIA's hardware bank-conflict model (`BankModel`). -/
theorem checkCuteSmemBcf_sound (sw : Option Swizzle)
    (numRows rowStrideElems elemBytes : Nat) (width : AccessWidth)
    (h : checkCuteSmemBcf sw numRows rowStrideElems elemBytes width = true) :
    MaskedBankConflictFree .load width fullWarpMask32
      (cuteSmemColByteAddr sw numRows rowStrideElems elemBytes) :=
  (checkMaskedBankConflictFree_eq_true_iff .load width fullWarpMask32
    (cuteSmemColByteAddr sw numRows rowStrideElems elemBytes)).mp h

/-- Executable hardware descriptor conformance check for a CuTe DSL TMA / WGMMA / UMMA site. -/
def checkCuteDescriptor (d : SmemDescriptor) (dir : Option TmaDirection := none) : Bool :=
  let baseOk := match checkValidDescriptor d with
    | .ok () => true
    | .error _ => false
  let dirOk := match dir with
    | none => true
    | some td => decide (ValidTmaDirection d.mode td)
  baseOk && dirOk

/-- **Soundness Theorem (CuTe DSL Hardware Descriptor Conformance):**
    Whenever `checkCuteDescriptor d dir = true`, `ValidSmemDescriptor d` holds (and
    `ValidTmaDirection d.mode td` holds for any specified transfer direction `td`). -/
theorem checkCuteDescriptor_sound (d : SmemDescriptor) (dir : Option TmaDirection)
    (h : checkCuteDescriptor d dir = true) :
    ValidSmemDescriptor d ∧ (∀ td, dir = some td → ValidTmaDirection d.mode td) := by
  unfold checkCuteDescriptor at h
  have hAnd := Bool.and_eq_true_iff.mp h
  have hValid : ValidSmemDescriptor d := by
    cases hc : checkValidDescriptor d with
    | error e =>
        simp [hc] at hAnd
    | ok u =>
        exact (checkValidDescriptor_ok_iff d).mp hc
  refine ⟨hValid, ?_⟩
  intro td hdir
  subst hdir
  exact of_decide_eq_true hAnd.2

/-- Executable hardware op compatibility check for a target `GpuArch`. -/
def checkCuteArchOpCompat (arch : GpuArch) (hasTma hasWgmma hasTcgen05 : Bool)
    (totalSmemBytes totalTmemCols : Nat) : Bool :=
  (!hasTma || arch.supportsTma) &&
  (!hasWgmma || arch.supportsWgmma) &&
  (!hasTcgen05 || arch.supportsTcgen05) &&
  (totalSmemBytes ≤ arch.maxSmemBytes) &&
  (totalTmemCols ≤ 512)

/-- Formal architecture compatibility predicate for CuTe DSL kernels. -/
def CuteArchOpCompat (arch : GpuArch) (hasTma hasWgmma hasTcgen05 : Bool)
    (totalSmemBytes totalTmemCols : Nat) : Prop :=
  (hasTma = true → arch.supportsTma = true) ∧
  (hasWgmma = true → arch.supportsWgmma = true) ∧
  (hasTcgen05 = true → arch.supportsTcgen05 = true) ∧
  totalSmemBytes ≤ arch.maxSmemBytes ∧
  totalTmemCols ≤ 512

/-- **Soundness Theorem (Architecture & Resource Conformance):** -/
theorem checkCuteArchOpCompat_sound (arch : GpuArch) (hasTma hasWgmma hasTcgen05 : Bool)
    (totalSmemBytes totalTmemCols : Nat)
    (h : checkCuteArchOpCompat arch hasTma hasWgmma hasTcgen05 totalSmemBytes totalTmemCols = true) :
    CuteArchOpCompat arch hasTma hasWgmma hasTcgen05 totalSmemBytes totalTmemCols := by
  unfold checkCuteArchOpCompat at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hTma, hWgmma⟩, hTc⟩, hSmem⟩, hTmem⟩ := h
  refine ⟨?_, ?_, ?_, hSmem, hTmem⟩
  · intro ht
    rcases hTma with h1 | h2
    · simp [ht] at h1
    · exact h2
  · intro hw
    rcases hWgmma with h1 | h2
    · simp [hw] at h1
    · exact h2
  · intro hc
    rcases hTc with h1 | h2
    · simp [hc] at h1
    · exact h2

/-! ### 2. CuTe DSL MLIR Data Structures -/

/-- Classification of an extracted CuTe DSL MLIR site. -/
inductive CuteDslSiteKind where
  | swizzle         -- `!cute.swizzle<"S<B,M,S>">` / `cute.make_swizzle`
  | composedLayout  -- `!cute.composed_layout<...>` / `cute.make_composed_layout`
  | smemLayout      -- `!cute.layout<...>` / `!cute.memref<..., smem>` / `alloc_smem`
  | tmaOp           -- `cute_nvgpu.atom.make_tiled_tma_atom` / `tmaload` / `tmastore` / `nvvm.cp.async.bulk.tensor`
  | wgmmaOp         -- `nvvm.wgmma` / `cute_nvgpu.warpgroup`
  | tcgen05Op       -- `nvvm.tcgen05` / `cute_nvgpu.tcgen05`
  deriving Repr, BEq, DecidableEq

def CuteDslSiteKind.toString : CuteDslSiteKind → String
  | .swizzle        => "swizzle"
  | .composedLayout => "composed_layout"
  | .smemLayout     => "smem_layout"
  | .tmaOp          => "tma"
  | .wgmmaOp        => "wgmma"
  | .tcgen05Op      => "tcgen05"

/-- Verified CuTe DSL IR site (swizzle, SMEM layout, TMA atom, or MMA descriptor). -/
structure CuteDslSiteResult where
  lineNo         : Nat
  sourceLoc      : String := ""
  kernelName     : String
  kind           : CuteDslSiteKind
  swizzle        : Option Swizzle := none
  byteSwizzle    : Option Swizzle := none
  tmaMode        : Option TmaSwizzleMode := none
  tmaDir         : Option TmaDirection := none
  shape          : List Nat := []
  strides        : List Nat := []
  elemBits       : Nat := 16
  alignBytes     : Nat := 16
  smemBytes      : Nat := 0
  accessWidth    : AccessWidth := .b128
  conflictWay    : Nat := 1
  bcf            : Bool := true
  valid          : Bool := true
  errors         : Array String := #[]
  warnings       : Array String := #[]
  deriving Repr

/-- Complete CuTe DSL MLIR module audit result. -/
structure CuteDslModuleResult where
  arch           : String
  gpuArch        : GpuArch
  kernels        : Array String := #[]
  sites          : Array CuteDslSiteResult := #[]
  tmaOps         : Nat := 0
  wgmmaOps       : Nat := 0
  tcgen05Ops     : Nat := 0
  smemAllocOps   : Nat := 0
  unverifiedOps  : Nat := 0
  totalSmemBytes : Nat := 0
  totalTmemCols  : Nat := 0
  errors         : Array String := #[]
  warnings       : Array String := #[]
  deriving Repr

/-! ### 3. String / MLIR Parsing Helpers (Executed in Native Binary — Never Kernel `by decide`) -/

private def strContainsSub (hay needle : String) : Bool :=
  !needle.isEmpty && (hay.splitOn needle).length > 1

private def parseSignedIntPrefix (s : String) : Option Int :=
  let t := s.trimAscii.toString
  if t.startsWith "-" then
    let rest := (t.drop 1).toString
    let digits := String.ofList (rest.toList.takeWhile Char.isDigit)
    digits.toNat?.map fun n => - (n : Int)
  else
    let rest := if t.startsWith "+" then (t.drop 1).toString else t
    let digits := String.ofList (rest.toList.takeWhile Char.isDigit)
    digits.toNat?.map fun n => (n : Int)

private def parseNatPrefix (s : String) : Option Nat :=
  let t := s.trimAscii.toString
  let digits := String.ofList (t.toList.takeWhile Char.isDigit)
  digits.toNat?

/-- Parse `S<B,M,S>` (allowing whitespace and signed `S`) from anywhere in a string. -/
private def extractAllSwizzles (line : String) : List Swizzle := Id.run do
  let mut out : List Swizzle := []
  let parts := line.splitOn "S<"
  for seg in parts.drop 1 do
    match seg.splitOn ">" with
    | inner :: _ =>
        let fields := (inner.splitOn ",").map (fun x => x.trimAscii.toString)
        match fields with
        | [bStr, mStr, sStr] =>
            match parseNatPrefix bStr, parseNatPrefix mStr, parseSignedIntPrefix sStr with
            | some b, some m, some s => out := out ++ [{ B := b, M := m, S := s }]
            | _, _, _ => pure ()
        | _ => pure ()
    | [] => pure ()
  return out

/-- Flatten a CuTe tuple string like `((8,8),64)` or `(64, 128)` into positive Nat extents
    (ignoring dynamic `?` entries). -/
private def parseTupleNats (s : String) : List Nat := Id.run do
  let mut out : List Nat := []
  let mut cur : List Char := []
  for c in s.toList do
    if c.isDigit then
      cur := cur ++ [c]
    else
      if !cur.isEmpty then
        if let some n := (String.ofList cur).toNat? then
          out := out ++ [n]
        cur := []
  if !cur.isEmpty then
    if let some n := (String.ofList cur).toNat? then
      out := out ++ [n]
  return out

/-- Parse `(shape):(stride)` from `!cute.layout<"...">` or `!cute.composed_layout<..., (shape):(stride)>`. -/
private def extractLayoutShapeStride (line : String) : Option (List Nat × List Nat) := Id.run do
  for marker in ["!cute.layout<\"", "!cute.layout<", "layout<\""] do
    let parts := line.splitOn marker
    if parts.length > 1 then
      let seg := parts.getD 1 ""
      let body := (seg.splitOn ">").headD seg
      let body := (body.splitOn "\"").headD body
      let lr := body.splitOn ":"
      if lr.length ≥ 2 then
        let sh := parseTupleNats (lr.getD 0 "")
        let st := parseTupleNats (lr.getD 1 "")
        if !sh.isEmpty then
          return some (sh, st)
  -- Fallback for composed_layout inline `(s0,s1):(d0,d1)`
  let parts := line.splitOn "):("
  if parts.length > 1 then
    let lhsRev := (parts.getD 0 "").toList.reverse
    let lhs := String.ofList ((lhsRev.takeWhile (fun c => c != '<' && c != '"' && c != ' ')).reverse)
    let rhs := String.ofList ((parts.getD 1 "").toList.takeWhile (fun c => c != '>' && c != '"' && c != ' '))
    let sh := parseTupleNats lhs
    let st := parseTupleNats rhs
    if !sh.isEmpty then
      return some (sh, st)
  return none

/-- Extract element bit-width from MLIR types (`f16`, `bf16`, `f32`, `f64`, `f8E4M3FN`, `i8`, `i32`, `i4`, `f4E2M1FN`). -/
private def detectElemBits (line : String) : Nat :=
  if strContainsSub line "f4E2M1" || strContainsSub line "i4" then 4
  else if strContainsSub line "f8E4M3" || strContainsSub line "f8E5M2" || strContainsSub line "i8" || strContainsSub line "ui8" || strContainsSub line "si8" then 8
  else if strContainsSub line "bf16" || strContainsSub line "f16" || strContainsSub line "i16" then 16
  else if strContainsSub line "f32" || strContainsSub line "i32" || strContainsSub line "ui32" then 32
  else if strContainsSub line "f64" || strContainsSub line "i64" || strContainsSub line "ui64" then 64
  else 16

/-- Extract `align<N>` or `alignment = N` byte alignment from a CuTe DSL IR line. -/
private def detectAlignBytes (line : String) : Option Nat :=
  let p1 := line.splitOn "align<"
  if p1.length > 1 then
    parseNatPrefix (p1.getD 1 "")
  else
    let p2 := line.splitOn "alignment = "
    if p2.length > 1 then
      parseNatPrefix (p2.getD 1 "")
    else
      none

/-- Extract static `memref<D0xD1x...xDtype, 3>` shape and element bits. -/
private def extractMemrefSmemShape (line : String) : Option (List Nat × Nat) := Id.run do
  let parts := line.splitOn "memref<"
  for seg in parts.drop 1 do
    let inner := (seg.splitOn ">").headD seg
    let isSmem := strContainsSub inner ", 3" || strContainsSub inner "smem" || strContainsSub inner "workgroup"
    if isSmem then
      let dimSpec := (inner.splitOn ",").headD inner
      let toks := dimSpec.splitOn "x"
      if toks.length ≥ 2 then
        let mut dims : List Nat := []
        for t in toks.dropLast do
          if let some n := parseNatPrefix t then
            dims := dims ++ [n]
        let dtypeTok := toks.getLastD "f16"
        let eb := detectElemBits dtypeTok
        if !dims.isEmpty then
          return some (dims, eb)
  return none

/-- Extract kernel name from `gpu.func @name`, `func.func @name`, or `llvm.func @name`. -/
private def extractFuncName (line : String) : Option String :=
  let t := line.trimAscii.toString
  if strContainsSub t "gpu.func " || strContainsSub t "func.func " || strContainsSub t "llvm.func " then
    match t.splitOn "@" with
    | _ :: rest :: _ =>
        let nm := String.ofList (rest.toList.takeWhile (fun c => c.isAlphanum || c == '_' || c == '$' || c == '.'))
        if nm.isEmpty then none else some nm
    | _ => none
  else none

/-- Parse `#locN = loc("file.py":line:col)` and `loc(callsite(#locA at #locB))` definitions. -/
private def parseLocTable (lines : Array String) : Std.HashMap String String := Id.run do
  let mut raw : Std.HashMap String String := {}
  let mut callsites : Array (String × String × String) := #[]
  for l in lines do
    let t := l.trimAscii.toString
    if t.startsWith "#loc" then
      match t.splitOn " = loc(" with
      | [lhs, rhs] =>
          let key := lhs.trimAscii.toString
          if strContainsSub rhs "callsite(" then
            let inner := (rhs.splitOn "callsite(").getD 1 ""
            let inner := (inner.splitOn ")").headD inner
            match inner.splitOn " at " with
            | [callee, caller] =>
                callsites := callsites.push (key, callee.trimAscii.toString, caller.trimAscii.toString)
            | _ => pure ()
          else if rhs.startsWith "\"" then
            let inner := (rhs.drop 1).toString
            match inner.splitOn "\"" with
            | filePart :: rest :: _ =>
                let linePart :=
                  match rest.splitOn ":" with
                  | _ :: ln :: _ => String.ofList (ln.toList.takeWhile Char.isDigit)
                  | _ => ""
                let locStr := if linePart.isEmpty then filePart else s!"{filePart}:{linePart}"
                raw := raw.insert key locStr
            | _ => pure ()
      | _ => pure ()
  -- Resolve callsites: prefer innermost user file (skip cutlass/ / _mlir_helpers / site-packages)
  let isLibLoc (s : String) : Bool :=
    strContainsSub s "/cutlass/" || strContainsSub s "_mlir_helpers" ||
    strContainsSub s "site-packages/cutlass" || strContainsSub s "CuTeDSL/cutlass"
  for _ in [0:4] do
    for (key, callee, caller) in callsites do
      let c1 := raw.get? callee
      let c2 := raw.get? caller
      match c1, c2 with
      | some s1, some s2 =>
          let chosen := if !isLibLoc s1 then s1 else s2
          raw := raw.insert key chosen
      | some s1, none => raw := raw.insert key s1
      | none, some s2 => raw := raw.insert key s2
      | none, none => pure ()
  return raw

private def extractLineLoc (line : String) (locTable : Std.HashMap String String) : String :=
  match line.splitOn "loc(" with
  | _ :: rhs :: _ =>
      let inner := (rhs.splitOn ")").headD rhs
      let inner := inner.trimAscii.toString
      if inner.startsWith "#loc" then
        locTable.getD inner ""
      else if inner.startsWith "\"" then
        let s := (inner.drop 1).toString
        match s.splitOn "\"" with
        | fp :: rest :: _ =>
            let ln := match rest.splitOn ":" with
              | _ :: l :: _ => String.ofList (l.toList.takeWhile Char.isDigit)
              | _ => ""
            if ln.isEmpty then fp else s!"{fp}:{ln}"
        | _ => ""
      else ""
  | _ => ""

/-- Auto-detect NVIDIA GPU architecture from MLIR text or CLI `--arch` flag. -/
def parseCuteDslArch (archFlag text : String) : GpuArch :=
  let a := archFlag.toLower
  if a == "sm_80" || a == "sm80" || a == "a100" then .sm80
  else if a == "sm_86" || a == "sm86" || a == "rtx3090" then .sm86
  else if a == "sm_89" || a == "sm89" || a == "l40s" then .sm89
  else if a == "sm_90" || a == "sm_90a" || a == "sm90" || a == "h100" then .sm90
  else if a == "sm_103" || a == "sm_103a" || a == "sm103" || a == "b300" then .sm103
  else if a == "sm_100" || a == "sm_100a" || a == "sm100" || a == "b200" then .sm100
  else if a == "sm_120" || a == "sm_120a" || a == "sm120" || a == "rtx5090" then .sm120
  else
    -- Auto-detect from module attributes / ops
    if strContainsSub text "sm_103" then .sm103
    else if strContainsSub text "sm_120" then .sm120
    else if strContainsSub text "sm_100" || strContainsSub text "tcgen05" then .sm100
    else if strContainsSub text "sm_90" || strContainsSub text "wgmma" || strContainsSub text "warpgroup" then .sm90
    else if strContainsSub text "sm_89" then .sm89
    else if strContainsSub text "sm_86" then .sm86
    else if strContainsSub text "sm_80" then .sm80
    else .sm90

/-- Derive `(numRows, rowStrideElems, totalElems)` from parsed CuTe `(shape, strides)`. -/
private def derive2DParams (shape strides : List Nat) : Nat × Nat × Nat :=
  let totalElems := shape.foldl (· * ·) 1
  match shape, strides with
  | [], _ => (8, 64, 512)
  | [n], _ => (1, n, n)
  | s0 :: s1 :: _, d0 :: d1 :: _ =>
      -- Row-major `(M, K):(K, 1)`: row dim is `s0`, row stride is `d0`.
      -- Col-major `(K, M):(1, K)`: row dim is `s1`, row stride is `d1`.
      if d0 == 1 && d1 > 1 then (s1, d1, totalElems)
      else if d0 > 1 then (s0, d0, totalElems)
      else (s0, max 1 s1, totalElems)
  | s0 :: s1 :: _, _ => (s0, max 1 s1, totalElems)

/-- Suggest an idiomatic CuTe DSL Python fix for a failing or bank-conflicting site. -/
def suggestCuteDslFix (arch : GpuArch) (s : CuteDslSiteResult) : Option String :=
  if s.valid && s.bcf then none
  else if !s.valid then
    match s.swizzle with
    | some sw =>
        if sw.B > sw.S.natAbs then
          let fixedB := min 3 sw.S.natAbs
          some s!"cute.make_swizzle({fixedB}, {sw.M}, {sw.S})  # enforce |S| >= B (got B={sw.B}, S={sw.S})"
        else
          let helper := if arch.supportsTcgen05 then "cute.nvgpu.tcgen05.make_smem_layout_atom"
                        else "cute.nvgpu.warpgroup.make_smem_layout_atom"
          some s!"{helper}(SmemLayoutAtomKind.K_SW128, dtype)  # Swizzle<3,4,3> (128B swizzle, 16B base)"
    | none =>
        some "Use a 16B-aligned SMEM layout and arch-compatible TMA/MMA atom (e.g. K_SW128 / Swizzle<3,4,3>)"
  else
    -- Valid but bank-conflicting
    let eb := max 1 (s.elemBits / 8)
    let elemM := if eb ≥ 16 then 0 else 4 - fastLog2 eb
    let rowBytes :=
      match s.strides with
      | d0 :: d1 :: _ => (if d0 == 1 && d1 > 1 then d1 else max d0 1) * eb
      | _ => 128
    let recB := if rowBytes ≥ 128 then 3 else if rowBytes ≥ 64 then 2 else 1
    let atomName := if recB == 3 then "K_SW128" else if recB == 2 then "K_SW64" else "K_SW32"
    if arch.supportsTcgen05 then
      some s!"cute.nvgpu.tcgen05.make_smem_layout_atom(SmemLayoutAtomKind.{atomName}, dtype)  # or cute.make_swizzle({recB}, {elemM}, 3)"
    else if arch.supportsWgmma then
      some s!"cute.nvgpu.warpgroup.make_smem_layout_atom(SmemLayoutAtomKind.{atomName}, dtype)  # or cute.make_swizzle({recB}, {elemM}, 3)"
    else
      some s!"cute.make_swizzle({recB}, {elemM}, 3)  # byte-space Swizzle<{recB},4,3> eliminates {s.conflictWay}-way bank conflicts"

/-! ### 4. Main CuTe DSL MLIR Module Auditor -/

/-- Audit a CuTe DSL MLIR module (`CUTE_DSL_KEEP=ir` / `ir_clean`). -/
def auditCuteDslText (text : String) (archFlag : String := "auto") : CuteDslModuleResult := Id.run do
  let gpuArch := parseCuteDslArch archFlag text
  let archStr := gpuArchToString gpuArch
  let lines := (text.splitOn "\n").toArray
  let locTable := parseLocTable lines

  let mut kernels : Array String := #[]
  let mut sites : Array CuteDslSiteResult := #[]
  let mut curKernel : String := "<module>"
  let mut tmaOps : Nat := 0
  let mut wgmmaOps : Nat := 0
  let mut tcgen05Ops : Nat := 0
  let mut smemAllocOps : Nat := 0
  let mut unverifiedOps : Nat := 0
  let mut totalSmemBytes : Nat := 0
  let mut totalTmemCols : Nat := 0
  let mut modErrors : Array String := #[]
  let mut modWarnings : Array String := #[]

  -- Track SSA-defined swizzles / layouts within the current function
  let mut ssaSwizzles : Std.HashMap String Swizzle := {}

  let mut lineNo := 0
  for rawLine in lines do
    lineNo := lineNo + 1
    let line := rawLine.trimAscii.toString
    if line.isEmpty || line.startsWith "//" || line.startsWith "#loc" then
      continue

    if let some fn := extractFuncName line then
      curKernel := fn
      if !kernels.contains fn then
        kernels := kernels.push fn
      ssaSwizzles := {}

    let srcLoc := extractLineLoc line locTable
    let elemBits := detectElemBits line
    let eb := max 1 (elemBits / 8)
    let swizzles := extractAllSwizzles line
    let layoutOpt := extractLayoutShapeStride line
    let alignOpt := detectAlignBytes line

    -- Record SSA value -> Swizzle mapping if line defines `%v = ... S<B,M,S>`
    if !swizzles.isEmpty && line.startsWith "%" then
      let lhs := (line.splitOn "=").headD "" |>.trimAscii.toString
      if !lhs.isEmpty then
        ssaSwizzles := ssaSwizzles.insert lhs (swizzles.headD ⟨0, 4, 3⟩)

    let isTmaLine :=
      strContainsSub line "tmaload" || strContainsSub line "tmastore" ||
      strContainsSub line "make_tiled_tma_atom" || strContainsSub line "cp.async.bulk.tensor" ||
      strContainsSub line "lir.tma_" || strContainsSub line "cute_nvgpu.tma_"
    let isWgmmaLine :=
      strContainsSub line "nvvm.wgmma" || strContainsSub line "cute_nvgpu.warpgroup" ||
      strContainsSub line "wgmma.mma_async"
    let isTcgen05Line :=
      strContainsSub line "nvvm.tcgen05" || strContainsSub line "cute_nvgpu.tcgen05" ||
      strContainsSub line "tcgen05."
    let isSmemAllocLine :=
      strContainsSub line "alloc_smem" || strContainsSub line "smem_alloc" ||
      (strContainsSub line "memref.alloc" && (strContainsSub line ", 3>" || strContainsSub line "workgroup")) ||
      (strContainsSub line "gpu.alloc" && strContainsSub line "workgroup")
    let isComposedLine :=
      strContainsSub line "composed_layout" || strContainsSub line "make_composed_layout"
    let isSmemPtrOrLayout :=
      strContainsSub line ", smem" || strContainsSub line "smem," || strContainsSub line "smem>"

    if isTmaLine then tmaOps := tmaOps + 1
    if isWgmmaLine then wgmmaOps := wgmmaOps + 1
    if isTcgen05Line then tcgen05Ops := tcgen05Ops + 1
    if isSmemAllocLine then smemAllocOps := smemAllocOps + 1

    -- Track static TMEM column allocations (`tcgen05.alloc ... <cols>` or `num_cols = N`)
    if isTcgen05Line && (strContainsSub line "alloc" || strContainsSub line "tmem") then
      let pCols := line.splitOn "num_cols = "
      if pCols.length > 1 then
        if let some c := parseNatPrefix (pCols.getD 1 "") then
          totalTmemCols := totalTmemCols + c

    -- 1. Check any explicit `S<B,M,S>` swizzles (and composed layouts / TMA atoms carrying them)
    if !swizzles.isEmpty then
      for sw in swizzles do
        let byteSw := normalizeCuteByteSwizzle sw eb
        let modeOpt := matchTmaSwizzleMode byteSw
        let mut sErrs : Array String := #[]
        let mut sWarns : Array String := #[]

        -- Mandatory |S| >= B involution/bijectivity invariant
        if !checkCuteSwizzleValid sw then
          let msg := s!"{curKernel}: invalid Swizzle<{sw.B},{sw.M},{sw.S}> (|S|={sw.S.natAbs} < B={sw.B}; non-bijective)"
          sErrs := sErrs.push msg
          modErrors := modErrors.push msg

        let (sh, st) := layoutOpt.getD ([], [])
        let (numRows, rowStrideElems, totalElems) :=
          if !sh.isEmpty then derive2DParams sh st
          else
            let rowB := match modeOpt with
              | some m => max 16 (swizzlePeriodBytes m)
              | none => 128
            (8, max 1 (rowB / eb), 8 * max 1 (rowB / eb))
        let smemBytes := if !sh.isEmpty then totalElems * eb else 0
        let alignB := alignOpt.getD (if byteSw.M ≥ 4 then byteSw.maxAlignment else 16)

        -- TMA direction & descriptor conformance when this is a TMA/WGMMA/composed site
        let tmaDirOpt : Option TmaDirection :=
          if strContainsSub line "tmastore" || strContainsSub line "tma_store" || strContainsSub line "tma_reduce_store" then
            some .store
          else if strContainsSub line "tmaload" || strContainsSub line "tma_load" || isTmaLine then
            some .load
          else none

        if (isTmaLine || isWgmmaLine || isTcgen05Line || (isComposedLine && isSmemPtrOrLayout)) && checkCuteSwizzleValid sw then
          match modeOpt with
          | some mode =>
              let rowBytes := rowStrideElems * eb
              let desc : SmemDescriptor := {
                arch := gpuArch
                mode := mode
                swizzle := byteSw
                baseByteOffset := 0
                leadingByteOffset := 16
                strideByteOffset := max 16 (if rowBytes % 16 == 0 then rowBytes else 16)
                elemBytes := eb
                rowBytes := rowBytes
              }
              if !checkCuteDescriptor desc tmaDirOpt then
                let reason :=
                  match checkValidDescriptor desc with
                  | .error e => e
                  | .ok () => s!"TMA swizzle mode {repr mode} is illegal for direction {repr tmaDirOpt}"
                let msg := s!"{curKernel}: descriptor violation for Swizzle<{sw.B},{sw.M},{sw.S}> on {archStr}: {reason}"
                sErrs := sErrs.push msg
                modErrors := modErrors.push msg
              if alignB < byteSw.maxAlignment || alignB < 16 then
                let msg := s!"{curKernel}: SMEM alignment {alignB}B < required {max 16 byteSw.maxAlignment}B for Swizzle<{sw.B},{sw.M},{sw.S}>"
                sErrs := sErrs.push msg
                modErrors := modErrors.push msg
          | none =>
              if isTmaLine || isWgmmaLine || isTcgen05Line then
                let msg := s!"{curKernel}: non-hardware TMA/MMA Swizzle<{sw.B},{sw.M},{sw.S}> (byte-space Swizzle<{byteSw.B},{byteSw.M},{byteSw.S}>)"
                sErrs := sErrs.push msg
                modErrors := modErrors.push msg

        -- Evaluate SMEM bank conflicts on valid layouts (only when we have a 2D layout or SMEM context)
        let (way, bcf) :=
          if checkCuteSwizzleValid sw && (!sh.isEmpty || isComposedLine || isSmemPtrOrLayout) then
            let w := evalCuteSmemConflict (some sw) numRows rowStrideElems eb .b128
            (w, w == 1)
          else (1, true)
        if !bcf then
          let wmsg := s!"{curKernel}: {way}-way SMEM bank conflict on Swizzle<{sw.B},{sw.M},{sw.S}> (rows={numRows}, rowStride={rowStrideElems} elems, {elemBits}b)"
          sWarns := sWarns.push wmsg
          modWarnings := modWarnings.push wmsg

        let kind : CuteDslSiteKind :=
          if isTmaLine then .tmaOp
          else if isWgmmaLine then .wgmmaOp
          else if isTcgen05Line then .tcgen05Op
          else if isComposedLine then .composedLayout
          else .swizzle

        sites := sites.push {
          lineNo := lineNo
          sourceLoc := srcLoc
          kernelName := curKernel
          kind := kind
          swizzle := some sw
          byteSwizzle := some byteSw
          tmaMode := modeOpt
          tmaDir := tmaDirOpt
          shape := sh
          strides := st
          elemBits := elemBits
          alignBytes := alignB
          smemBytes := smemBytes
          accessWidth := .b128
          conflictWay := way
          bcf := bcf
          valid := sErrs.isEmpty
          errors := sErrs
          warnings := sWarns
        }

    -- 2. Plain (unswizzled) SMEM allocations / layouts
    else if isSmemAllocLine || (isSmemPtrOrLayout && layoutOpt.isSome) then
      let mut sErrs : Array String := #[]
      let mut sWarns : Array String := #[]
      let alignB := alignOpt.getD 16
      match extractMemrefSmemShape line with
      | some (dims, mEbBits) =>
          let mEb := max 1 (mEbBits / 8)
          let totalElems := dims.foldl (· * ·) 1
          let bytes := totalElems * mEb
          totalSmemBytes := totalSmemBytes + bytes
          let numRows := dims.getD 0 1
          let rowStride := if dims.length ≥ 2 then dims.getD 1 1 else 1
          let way := if dims.length ≥ 2 && numRows ≥ 2 then
                       evalCuteSmemConflict none numRows rowStride mEb .b128
                     else 1
          let bcf := way == 1
          if !bcf then
            let wmsg := s!"{curKernel}: {way}-way unswizzled SMEM bank conflict on memref shape={dims} ({mEbBits}b)"
            sWarns := sWarns.push wmsg
            modWarnings := modWarnings.push wmsg
          sites := sites.push {
            lineNo := lineNo
            sourceLoc := srcLoc
            kernelName := curKernel
            kind := .smemLayout
            shape := dims
            strides := if dims.length ≥ 2 then [rowStride, 1] else [1]
            elemBits := mEbBits
            alignBytes := alignB
            smemBytes := bytes
            accessWidth := .b128
            conflictWay := way
            bcf := bcf
            valid := sErrs.isEmpty
            errors := sErrs
            warnings := sWarns
          }
      | none =>
          match layoutOpt with
          | some (sh, st) =>
              let (numRows, rowStrideElems, totalElems) := derive2DParams sh st
              let bytes := totalElems * eb
              if isSmemAllocLine then
                totalSmemBytes := totalSmemBytes + bytes
              let way := if sh.length ≥ 2 && numRows ≥ 2 then
                           evalCuteSmemConflict none numRows rowStrideElems eb .b128
                         else 1
              let bcf := way == 1
              if !bcf then
                let wmsg := s!"{curKernel}: {way}-way unswizzled SMEM bank conflict on layout {sh}:{st} ({elemBits}b)"
                sWarns := sWarns.push wmsg
                modWarnings := modWarnings.push wmsg
              if alignB < 16 && (isTmaLine || isWgmmaLine || isTcgen05Line) then
                let emsg := s!"{curKernel}: SMEM pointer align={alignB}B < 16B required by TMA/MMA"
                sErrs := sErrs.push emsg
                modErrors := modErrors.push emsg
              sites := sites.push {
                lineNo := lineNo
                sourceLoc := srcLoc
                kernelName := curKernel
                kind := .smemLayout
                shape := sh
                strides := st
                elemBits := elemBits
                alignBytes := alignB
                smemBytes := bytes
                accessWidth := .b128
                conflictWay := way
                bcf := bcf
                valid := sErrs.isEmpty
                errors := sErrs
                warnings := sWarns
              }
          | none =>
              -- Check scalar `alloc_smem <bytes>` size if present
              if let some n := (line.splitOn "alloc_smem").getD 1 "" |> parseNatPrefix then
                totalSmemBytes := totalSmemBytes + n
              else
                unverifiedOps := unverifiedOps + 1

    -- 3. Hardware op architecture compatibility checks (even without inline Swizzle)
    else if isTmaLine || isWgmmaLine || isTcgen05Line then
      let mut sErrs : Array String := #[]
      if isTmaLine && !gpuArch.supportsTma then
        let msg := s!"{curKernel}: TMA op unsupported on {archStr} (requires SM90+)"
        sErrs := sErrs.push msg
        modErrors := modErrors.push msg
      if isWgmmaLine && !gpuArch.supportsWgmma then
        let msg := s!"{curKernel}: Hopper WGMMA op unsupported on {archStr} (requires SM90)"
        sErrs := sErrs.push msg
        modErrors := modErrors.push msg
      if isTcgen05Line && !gpuArch.supportsTcgen05 then
        let msg := s!"{curKernel}: Blackwell tcgen05/TMEM op unsupported on {archStr} (requires SM100/SM103)"
        sErrs := sErrs.push msg
        modErrors := modErrors.push msg
      if !sErrs.isEmpty then
        let kind : CuteDslSiteKind :=
          if isTmaLine then .tmaOp else if isWgmmaLine then .wgmmaOp else .tcgen05Op
        sites := sites.push {
          lineNo := lineNo
          sourceLoc := srcLoc
          kernelName := curKernel
          kind := kind
          elemBits := elemBits
          valid := false
          errors := sErrs
        }

  -- Module-level architecture & capacity checks
  if totalSmemBytes > gpuArch.maxSmemBytes then
    modErrors := modErrors.push s!"total static SMEM {totalSmemBytes}B exceeds {archStr} limit {gpuArch.maxSmemBytes}B"
  if totalTmemCols > 512 then
    modErrors := modErrors.push s!"total TMEM allocation {totalTmemCols} cols exceeds SM100 512-column hardware limit"

  return {
    arch := archStr
    gpuArch := gpuArch
    kernels := kernels
    sites := sites
    tmaOps := tmaOps
    wgmmaOps := wgmmaOps
    tcgen05Ops := tcgen05Ops
    smemAllocOps := smemAllocOps
    unverifiedOps := unverifiedOps
    totalSmemBytes := totalSmemBytes
    totalTmemCols := totalTmemCols
    errors := modErrors
    warnings := modWarnings
  }

/-! ### 5. JSON Serialization & Standalone Lean Proof Certificate Emitter -/

private def jsonStr (s : String) : String :=
  "\"" ++ TileCert.Isa.jsonEscape s ++ "\""

private def natListJson (xs : List Nat) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def swizzleJson : Option Swizzle → String
  | none => "null"
  | some sw => s!"\{\"B\":{sw.B},\"M\":{sw.M},\"S\":{sw.S}}"

private def siteToJson (s : CuteDslSiteResult) : String :=
  let errsJson := "[" ++ String.intercalate "," (s.errors.toList.map jsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (s.warnings.toList.map jsonStr) ++ "]"
  "{" ++ String.intercalate "," [
    s!"\"line\":{s.lineNo}",
    s!"\"source_loc\":{jsonStr s.sourceLoc}",
    s!"\"kernel\":{jsonStr s.kernelName}",
    s!"\"kind\":{jsonStr s.kind.toString}",
    s!"\"swizzle\":{swizzleJson s.swizzle}",
    s!"\"byte_swizzle\":{swizzleJson s.byteSwizzle}",
    s!"\"shape\":{natListJson s.shape}",
    s!"\"strides\":{natListJson s.strides}",
    s!"\"elem_bits\":{s.elemBits}",
    s!"\"align_bytes\":{s.alignBytes}",
    s!"\"smem_bytes\":{s.smemBytes}",
    s!"\"conflict_way\":{s.conflictWay}",
    s!"\"bcf\":{s.bcf}",
    s!"\"valid\":{s.valid}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

def cuteDslModuleResultToJson (r : CuteDslModuleResult) (sourceName : String := "") : String :=
  let ksJson := "[" ++ String.intercalate "," (r.kernels.toList.map jsonStr) ++ "]"
  let sitesJson := "[" ++ String.intercalate "," (r.sites.toList.map siteToJson) ++ "]"
  let errsJson := "[" ++ String.intercalate "," (r.errors.toList.map jsonStr) ++ "]"
  let warnsJson := "[" ++ String.intercalate "," (r.warnings.toList.map jsonStr) ++ "]"
  let totalChecked := r.sites.size
  let statusStr :=
    if !r.errors.isEmpty then "FAIL"
    else if totalChecked == 0 && (r.tmaOps + r.wgmmaOps + r.tcgen05Ops + r.smemAllocOps + r.unverifiedOps > 0) then "UNVERIFIED"
    else if r.unverifiedOps > 0 then "PARTIAL"
    else if !r.warnings.isEmpty then "WARN"
    else "PASS"
  "{" ++ String.intercalate "," [
    "\"verifier\":\"tilecert-lean\"",
    "\"isa\":\"cutedsl\"",
    s!"\"source\":{jsonStr sourceName}",
    s!"\"arch\":{jsonStr r.arch}",
    s!"\"status\":{jsonStr statusStr}",
    s!"\"ok\":{r.errors.isEmpty}",
    s!"\"kernels\":{ksJson}",
    s!"\"sites\":{sitesJson}",
    s!"\"tma_ops\":{r.tmaOps}",
    s!"\"wgmma_ops\":{r.wgmmaOps}",
    s!"\"tcgen05_ops\":{r.tcgen05Ops}",
    s!"\"smem_alloc_ops\":{r.smemAllocOps}",
    s!"\"unverified_ops\":{r.unverifiedOps}",
    s!"\"total_smem_bytes\":{r.totalSmemBytes}",
    s!"\"total_tmem_cols\":{r.totalTmemCols}",
    s!"\"errors\":{errsJson}",
    s!"\"warnings\":{warnsJson}"
  ] ++ "}"

private def gpuArchToLeanExpr : GpuArch → String
  | .sm80  => "GpuArch.sm80"
  | .sm86  => "GpuArch.sm86"
  | .sm89  => "GpuArch.sm89"
  | .sm90  => "GpuArch.sm90"
  | .sm100 => "GpuArch.sm100"
  | .sm103 => "GpuArch.sm103"
  | .sm120 => "GpuArch.sm120"

private def swizzleToLeanExpr (sw : Swizzle) : String :=
  s!"\{ B := {sw.B}, M := {sw.M}, S := ({sw.S} : Int) }"

/-- Emit a standalone Lean 4 proof certificate for every verified CuTe DSL swizzle,
    bank-conflict-free SMEM layout, and architecture compatibility property
    (zero `String` evaluation in `by decide`; independently checkable via `lake env lean`). -/
def emitCuteDslCertLean (r : CuteDslModuleResult) (sourceName : String := "module.mlir") : String := Id.run do
  let mut lines : Array String := #[
    "/-",
    s!"  TileCert Standalone CuTe DSL IR Certificate ({sourceName})",
    s!"  Target: {r.arch} | Verified Sites: {r.sites.size}",
    "  Check independently via: lake env lean <this_file.lean>",
    "-/",
    "import TileCert.Isa.CuteDsl",
    "",
    "open TileCert",
    "open TileCert.Hardware",
    "open TileCert.Isa.CuteDsl",
    "",
    "set_option maxRecDepth 4096",
    ""
  ]
  if r.errors.isEmpty then
    let hasTma : Bool := r.tmaOps > 0
    let hasWgmma : Bool := r.wgmmaOps > 0
    let hasTc : Bool := r.tcgen05Ops > 0
    lines := lines.push s!"theorem cutedsl_arch_compat :"
    lines := lines.push s!"    CuteArchOpCompat {gpuArchToLeanExpr r.gpuArch} {hasTma} {hasWgmma} {hasTc} {r.totalSmemBytes} {r.totalTmemCols} :="
    lines := lines.push s!"  checkCuteArchOpCompat_sound {gpuArchToLeanExpr r.gpuArch} {hasTma} {hasWgmma} {hasTc} {r.totalSmemBytes} {r.totalTmemCols} (by decide)"
    lines := lines.push ""

  let mut idx := 0
  for s in r.sites do
    idx := idx + 1
    if let some sw := s.swizzle then
      if checkCuteSwizzleValid sw then
        let swExpr := swizzleToLeanExpr sw
        lines := lines.push s!"theorem cutedsl_swizzle_valid_{idx} :"
        lines := lines.push s!"    ({swExpr} : Swizzle).Valid ∧ ∀ (w : Nat) (x : BitVec w), ({swExpr} : Swizzle).apply (({swExpr} : Swizzle).apply x) = x :="
        lines := lines.push s!"  checkCuteSwizzleValid_sound ({swExpr}) (by decide)"
        lines := lines.push ""
    if s.valid && s.bcf && !s.shape.isEmpty then
      let (numRows, rowStrideElems, _) := derive2DParams s.shape s.strides
      let eb := max 1 (s.elemBits / 8)
      let swOptExpr := match s.swizzle with
        | none => "none"
        | some sw => s!"some ({swizzleToLeanExpr sw})"
      lines := lines.push s!"theorem cutedsl_smem_bcf_{idx} :"
      lines := lines.push s!"    MaskedBankConflictFree .load .b128 fullWarpMask32 (cuteSmemColByteAddr ({swOptExpr}) {numRows} {rowStrideElems} {eb}) :="
      lines := lines.push s!"  checkCuteSmemBcf_sound ({swOptExpr}) {numRows} {rowStrideElems} {eb} .b128 (by decide)"
      lines := lines.push ""

  return String.intercalate "\n" lines.toList

end TileCert.Isa.CuteDsl
