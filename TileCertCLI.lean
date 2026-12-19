import TileCert.Core
import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.CoalesceModel
import TileCert.Hardware.DescriptorModel
import TileCert.Hardware.BlockScaledModel
import TileCert.Hardware.OptimizerModel
import TileCert.Hardware.Parametric
import TileCert.Hardware.BoundsModel
import TileCert.Hardware.ConsistencyModel
import TileCert.Bridge.Ast
import TileCert.Bridge.Parser
import TileCert.Bridge.CppExporter
import TileCert.Isa.AmdIsa
import TileCert.Isa.PtxIsa
import TileCert.Isa.SassIsa
import TileCert.Isa.Ttgir

/-!
  `tilecert-lean` — Verified GPU Memory-Layout Auditor, Optimizer & C++20 Exporter CLI
  ====================================================================================
  Supports CuTe/CUTLASS layout checking & export, TMA/TMEM/block-scaled checks,
  PTX/SASS/AMDGPU/Triton TTGIR kernel auditing, parametric grid verification & synthesis,
  and proof-carrying Lean 4 certificate emission.
-/

open TileCert TileCert.HTuple TileCert.Hardware TileCert.Bridge TileCert.Isa TileCert.Isa.Ttgir

private def parseArchOpt (s : String) : Option GpuArch :=
  match s.toLower with
  | "sm80" | "sm_80" | "a100" | "ampere" => some .sm80
  | "sm86" | "sm_86" | "sm87" | "sm_87" => some .sm86
  | "sm89" | "sm_89" | "l40s" | "ada" => some .sm89
  | "sm90" | "sm90a" | "sm_90" | "sm_90a" | "h100" | "h200" | "hopper" => some .sm90
  | "sm100" | "sm100a" | "sm_100" | "sm_100a" | "b200" | "blackwell" => some .sm100
  | "sm103" | "sm103a" | "sm_103" | "sm_103a" | "b300" | "blackwell-ultra" => some .sm103
  | "sm120" | "sm120a" | "sm_120" | "sm_120a" | "sm121" | "sm121a" | "sm_121" | "sm_121a" | "rtx5090" | "gb10" | "geforce-blackwell" => some .sm120
  | _ => none

private def archName : GpuArch → String
  | .sm80  => "SM80"
  | .sm86  => "SM86"
  | .sm89  => "SM89"
  | .sm90  => "SM90"
  | .sm100 => "SM100"
  | .sm103 => "SM103"
  | .sm120 => "SM120"

private def parseWidthOpt (s : String) : Option AccessWidth :=
  match s.toLower with
  | "b8"          => some .b8
  | "b16"         => some .b16
  | "b32"         => some .b32
  | "b64"         => some .b64
  | "b128"        => some .b128
  | "b256"        => some .b256
  | "ldmatrix_x1" => some .ldmatrix_x1
  | "ldmatrix_x2" => some .ldmatrix_x2
  | "ldmatrix_x4" => some .ldmatrix_x4
  | _             => none

private def widthName : AccessWidth → String
  | .b8          => "b8"
  | .b16         => "b16"
  | .b32         => "b32"
  | .b64         => "b64"
  | .b128        => "b128"
  | .b256        => "b256"
  | .ldmatrix_x1 => "ldmatrix_x1"
  | .ldmatrix_x2 => "ldmatrix_x2"
  | .ldmatrix_x4 => "ldmatrix_x4"

/-- Identify canonical SM90/SM100 hardware TMA swizzle mode from a byte-space `Swizzle`. -/
private def inferTmaMode (sw : Swizzle) : Option TmaSwizzleMode :=
  if sw == HardwareAtoms.sm90InterBytes then some .disable
  else if sw == HardwareAtoms.sm90Sw32Bytes then some .b32
  else if sw == HardwareAtoms.sm90Sw64Bytes then some .b64
  else if sw == HardwareAtoms.sm90Sw128Bytes then some .b128_16B
  else if sw == HardwareAtoms.sm100Sw128_32BBytes then some .b128_32B
  else if sw == HardwareAtoms.sm100Sw128_64BBytes then some .b128_64B
  else none

private def tmaModeName : TmaSwizzleMode → String
  | .disable  => "DISABLE"
  | .b32      => "SW32"
  | .b64      => "SW64"
  | .b128_16B => "SW128"
  | .b128_32B => "SW128_32B"
  | .b128_64B => "SW128_64B"

private def formatShape : Shape → String
  | .atom n => toString n
  | .tuple xs => "(" ++ String.intercalate "," (xs.map formatShape) ++ ")"

private def formatStride : Stride → String
  | .atom d => toString d
  | .tuple xs => "(" ++ String.intercalate "," (xs.map formatStride) ++ ")"

private def formatSwizzle (sw : Swizzle) : String :=
  s!"Swizzle<{sw.B},{sw.M},{sw.S}>"

private structure VerifySummary where
  passed : Bool
  swizzleValid : Bool
  archCompatible : Bool
  bankConflictFree : Bool
  swizzle : Swizzle
  byteSwizzle : Swizzle
  tmaMode : Option TmaSwizzleMode
  maxWay : Nat
  diagnostic : String

/-- Compute byte-space swizzle from parsed swizzle + optional element width in bytes.
    If `elemBytesOpt` is `none`, treats the swizzle as already in byte space when `M ≥ 4`,
    else uses `elemBytes = 1` (identity). -/
private def toByteSwizzle (sw : Swizzle) (elemBytesOpt : Option Nat) : Except String Swizzle :=
  match elemBytesOpt with
  | none => .ok sw
  | some eb =>
      match exactLog2? eb with
      | some k => .ok (sw.downcastLog2 k)
      | none => .error s!"--elem-bytes must be a positive power of 2, got {eb}"

/-- Build a 32-lane warp byte-address function for a `SwizzledLayout` in linear or column mode. -/
private def buildWarpAddr (L : SwizzledLayout) (elemBytes : Nat) (accessMode : String) :
    Fin 32 → Nat :=
  let total := L.inner.shape.size
  if total == 0 then
    fun _ => 0
  else if accessMode == "col" then
    match L.inner.shape with
    | .tuple [.atom rows, .atom cols] =>
        let r := if rows == 0 then 1 else rows
        let c := if cols == 0 then 1 else cols
        fun l =>
          let row := l.val % r
          let col := (l.val / r) % c
          -- Colexicographical linear index for 2D shape (rows, cols): row + col * rows
          let idx := row + col * r
          L.evalNat idx * elemBytes
    | _ =>
        fun l => L.evalNat (l.val % total) * elemBytes
  else
    fun l => L.evalNat (l.val % total) * elemBytes

/-- Verify a parsed `LayoutExpr` against target `arch`, optional `elemBytes`, `width`,
    and `accessMode`. -/
private def verifyExpr (expr : LayoutExpr) (arch : GpuArch) (elemBytesOpt : Option Nat)
    (widthOpt : Option AccessWidth) (accessMode : String) : Except String VerifySummary := do
  let sw := (expr.swizzlePortion).getD identitySwizzle
  if sw.B > 64 || sw.M > 64 || sw.S.natAbs > 64 then
    throw s!"swizzle parameters out of supported range (B={sw.B}, M={sw.M}, S={sw.S}; max 64)"
  let swValid : Bool := decide sw.Valid
  let byteSw ← toByteSwizzle sw elemBytesOpt
  let tma := inferTmaMode byteSw
  let archOk : Bool :=
    match tma with
    | some mode =>
        -- Plain/Hopper swizzles (`DISABLE`, `SW32`, `SW64`, `SW128`) are valid SMEM layouts on
        -- Ampere/Ada (`sm80`/`sm86`/`sm89`) as well; only Blackwell-only TMA modes (`SW128_32B`,
        -- `SW128_64B`) require SM100+ here (TMA descriptor legality is checked in `check-tma`).
        if mode == .b128_32B || mode == .b128_64B then decide (ValidTmaModeForArch arch mode)
        else true
    | none => true
  if !swValid then
    return {
      passed := false, swizzleValid := false, archCompatible := archOk,
      bankConflictFree := false, swizzle := sw, byteSwizzle := byteSw,
      tmaMode := tma, maxWay := 0,
      diagnostic := s!"invalid swizzle {formatSwizzle sw}: requires |S| >= B (|S|={sw.S.natAbs}, B={sw.B})"
    }
  if !archOk then
    let mName := match tma with | some m => tmaModeName m | none => "custom"
    return {
      passed := false, swizzleValid := true, archCompatible := false,
      bankConflictFree := false, swizzle := sw, byteSwizzle := byteSw,
      tmaMode := tma, maxWay := 0,
      diagnostic := s!"incompatible arch {archName arch}: TMA swizzle mode {mName} ({formatSwizzle byteSw}) requires SM100+ (Blackwell)"
    }
  match expr.toSwizzledLayout?, widthOpt with
  | some L, some w =>
      let eb := elemBytesOpt.getD 1
      let addr := buildWarpAddr L eb accessMode
      let bcf := checkBankConflictFree w addr
      let mw := warpMaxWay w addr
      let diag :=
        match findFirstConflict w addr with
        | none => s!"bank-conflict-free ({widthName w}, maxWay={mw})"
        | some wit => s!"bank conflict ({widthName w}, maxWay={mw}): {wit}"
      return {
        passed := bcf, swizzleValid := true, archCompatible := true,
        bankConflictFree := bcf, swizzle := sw, byteSwizzle := byteSw,
        tmaMode := tma, maxWay := mw, diagnostic := diag
      }
  | _, _ =>
      let tmaStr := match tma with | some m => tmaModeName m | none => "custom"
      return {
        passed := true, swizzleValid := true, archCompatible := true,
        bankConflictFree := true, swizzle := sw, byteSwizzle := byteSw,
        tmaMode := tma, maxWay := 1,
        diagnostic := s!"valid {formatSwizzle sw} (arch={archName arch}, tma={tmaStr}, align={byteSw.maxAlignment}B)"
      }

private def tilecertVersion : String := "0.5.1"

private def printUsage : IO Unit := do
  IO.println s!"tilecert-lean {tilecertVersion} — Verified GPU Memory-Layout Auditor & Optimizer"
  IO.println "Usage:"
  IO.println "  tilecert-lean --version | -V"
  IO.println "  tilecert-lean --help | -h"
  IO.println "  tilecert-lean parse  --layout \"<expr>\""
  IO.println "  tilecert-lean check  [--arch sm80..sm121a] [--width <w>] [--elem-bytes N] [--access-mode linear|col] [--eval-idx I] --layout \"<expr>\""
  IO.println "  tilecert-lean scan   <file> [--arch sm80..sm121a] [--format sarif]"
  IO.println "  tilecert-lean export --name <Name> [--arch sm80..sm121a] [--width <w>] [--tma <mode>] [--elem-bytes N] [--allow-unverified] --layout \"<expr>\" [-o <out.hpp>]"
  IO.println "  tilecert-lean check-2d --kind <fi128|tl-cdna|swizzle> --rows R --cols C [--limit L] [--vec V] [--per-phase P] [--max-phase M] [--swizzle B,M,S]"
  IO.println "  tilecert-lean check-tma --arch sm80..sm121a --mode <DISABLE|SW32|SW64|SW128|SW128_32B|SW128_64B> --base <bytes>"
  IO.println "  tilecert-lean check-ptx-expr --expr \"<sexpr>\" [--read-expr \"<sexpr>\"] [--rows R --cols C --limit L] [--width <w>] [--iv-bound N]"
  IO.println "  tilecert-lean check-sf --fmt <nvfp4|mxfp4|mxfp8> --mn M --k K [--batches L] [--stride-sfk N] [--buf-bytes B]"
  IO.println "  tilecert-lean optimize [--layout \"<expr>\" | --rows R --cols C --elem-bytes E | --expr \"<sexpr>\" | --ptx-expr \"<sexpr>\"] [--arch sm80..sm121a|cdna3|cdna4|cdna3And4] [--width <w>] [--access-mode linear|col] [--name N] [--out-hpp F] [--out-lean F]"
  IO.println "  tilecert-lean check-parametric [--preset quack-uncapped|quack-capped | --swizzle-grid [--b-cap B --m-base M --s-min S --min-log-row L0 --max-log-row L1] | --grid-file F.json | --stride-param <name> [--elem-bytes E --align A]] [--arch sm90|sm100|cdna3|cdna4|cdna3And4] [--width <w>] [--access-pattern col|ldmatrix|transpose] [--name N] [--json] [--emit-cert F]"
  IO.println "  tilecert-lean optimize-parametric --kind <pad|swizzle|gf2> [--arch sm90|sm100|cdna3|cdna4|cdna3And4] [--width <w>] [--access-pattern col|ldmatrix|transpose] [--elem-bytes E] [--min-log-row L0] [--max-log-row L1] [--name N] [--emit-cert F] [--out-hpp F] [--json]"
  IO.println "  tilecert-lean audit-amdgpu <file.s> [--arch cdna3|cdna4|gfx942|gfx950] [--assume spec] [--json|--format json|sarif] [--baseline F.json] [--hot-only] [--first-party-only] [--check-global] [--strict] [--suggest-fix] [--emit-cert Out.lean] [--max-cert-sites N]"
  IO.println "  tilecert-lean audit-ptx <file.ptx> [--arch sm_80|sm_86|sm_89|sm_90a|sm_100a|sm_103a|sm_120|sm_120a|sm_121a] [--max-sites N] [--assume spec] [--align-arg name:bytes] [--json|--format json|sarif] [--baseline F.json] [--hot-only] [--first-party-only] [--check-global] [--strict] [--suggest-fix] [--emit-cert Out.lean] [--max-cert-sites N]"
  IO.println "  tilecert-lean audit-sass <file.sass> [--arch auto|sm_80|sm_86|sm_89|sm_90a|sm_100a|sm_103a|sm_120|sm_120a|sm_121a] [--baseline F.json] [--hot-only] [--first-party-only] [--check-global] [--strict] [--suggest-fix] [--json|--format json|sarif] [--emit-cert Out.lean] [--max-cert-sites N]"
  IO.println "  tilecert-lean audit-ttgir <file.ttgir> [--arch auto|sm_80|sm_90a|sm_100a|sm_120|gfx942|gfx950] [--json|--format json|sarif] [--suggest-fix] [--emit-cert Out.lean]"

private def readTextFileSafe (path : String) : IO (Except String String) := do
  try
    let bytes ← IO.FS.readBinFile path
    match String.fromUTF8? bytes with
    | some s => return .ok s
    | none =>
        return .error s!"'{path}' is not valid UTF-8 text (binary file? Use cuobjdump/llvm-objdump or `tilecert audit` for .cubin/.o/.so/.hsaco)"
  catch e =>
    return .error s!"failed to read '{path}': {e}"

private def readStdinSafe : IO (Except String String) := do
  try
    let stdin ← IO.getStdin
    let mut chunks : ByteArray := ByteArray.empty
    let mut done := false
    while !done do
      let chunk ← stdin.read 65536
      if chunk.isEmpty then done := true
      else chunks := chunks ++ chunk
    match String.fromUTF8? chunks with
    | some s => return .ok s
    | none => return .error "<stdin> contains non-UTF-8 binary data"
  catch e =>
    return .error s!"failed to read <stdin>: {e}"

private def writeFileSafe (path : String) (content : String) : IO (Except String Unit) := do
  try
    IO.FS.writeFile path content
    return .ok ()
  catch e =>
    return .error s!"failed to write '{path}': {e}"

private def fastFindCollision2D (f : Nat → Nat → Nat) (rows cols : Nat) :
    Option (Nat × Nat × Nat × Nat × Nat) := Id.run do
  let mut seen : Std.HashMap Nat (Nat × Nat) := {}
  for r in [0:rows] do
    for c in [0:cols] do
      let off := f r c
      match seen[off]? with
      | some (r0, c0) => return some (r0, c0, r, c, off)
      | none => seen := seen.insert off (r, c)
  return none

private structure CliOpts where
  layout : Option String := none
  name : Option String := none
  outFile : Option String := none
  arch : GpuArch := .sm90
  width : Option AccessWidth := none
  elemBytes : Option Nat := none
  accessMode : String := "linear"
  tmaOverride : Option String := none
  format : Option String := none
  evalIdx : Option Nat := none
  allowUnverified : Bool := false
  kind : Option String := none
  rows : Option Nat := none
  cols : Option Nat := none
  limit : Option Nat := none
  vecSize : Nat := 8
  perPhase : Nat := 1
  maxPhase : Nat := 8
  swizzleSpec : Option String := none
  mode : Option String := none
  baseAddr : Nat := 0
  ptxExpr : Option String := none
  readExpr : Option String := none
  ivBound : Nat := 1
  sfFmt : Option String := none
  sfMN : Option Nat := none
  sfK : Option Nat := none
  sfBatches : Nat := 1
  sfStrideK : Option Nat := none
  sfBufBytes : Option Nat := none
  outHpp : Option String := none
  outLean : Option String := none
  amdTarget : Option AmdOptTarget := none
  positional : List String := []

private def parseAmdOptTarget? (s : String) : Option AmdOptTarget :=
  match s.toLower with
  | "cdna3" | "gfx942" | "gfx940" | "gfx941" | "mi300" | "mi300x" => some .cdna3
  | "cdna4" | "gfx950" | "mi350" | "mi350x" | "mi355" | "mi355x" => some .cdna4
  | "cdna34" | "cdna3and4" | "cdna3_and_4" | "cdna3+4" | "cdna" => some .cdna3And4
  | _ => none

private partial def parseFlags (args : List String) (opts : CliOpts := {}) :
    Except String CliOpts :=
  match args with
  | [] => .ok opts
  | "--layout" :: v :: rest => parseFlags rest { opts with layout := some v }
  | "--name" :: v :: rest => parseFlags rest { opts with name := some v }
  | "-o" :: v :: rest => parseFlags rest { opts with outFile := some v }
  | "--output" :: v :: rest => parseFlags rest { opts with outFile := some v }
  | "--arch" :: v :: rest =>
      match parseArchOpt v with
      | some a => parseFlags rest { opts with arch := a, amdTarget := none }
      | none =>
          match parseAmdOptTarget? v with
          | some t => parseFlags rest { opts with amdTarget := some t }
          | none => .error s!"unknown --arch '{v}' (expected sm80..sm121a or cdna3|cdna4|cdna34|gfx942|gfx950)"
  | "--width" :: v :: rest =>
      match parseWidthOpt v with
      | some w => parseFlags rest { opts with width := some w }
      | none => .error s!"unknown --width '{v}'"
  | "--elem-bytes" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with elemBytes := some n }
      | none => .error s!"invalid --elem-bytes '{v}'"
  | "--access-mode" :: v :: rest =>
      let low := v.toLower
      if low == "linear" || low == "col" then parseFlags rest { opts with accessMode := low }
      else .error s!"unknown --access-mode '{v}' (expected linear|col)"
  | "--tma" :: v :: rest => parseFlags rest { opts with tmaOverride := some v }
  | "--eval-idx" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with evalIdx := some n }
      | none => .error s!"invalid --eval-idx '{v}'"
  | "--allow-unverified" :: rest => parseFlags rest { opts with allowUnverified := true }
  | "--kind" :: v :: rest => parseFlags rest { opts with kind := some v }
  | "--rows" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with rows := some n }
      | none => .error s!"invalid --rows '{v}'"
  | "--cols" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with cols := some n }
      | none => .error s!"invalid --cols '{v}'"
  | "--limit" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with limit := some n }
      | none => .error s!"invalid --limit '{v}'"
  | "--vec" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with vecSize := n }
      | none => .error s!"invalid --vec '{v}'"
  | "--per-phase" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with perPhase := n }
      | none => .error s!"invalid --per-phase '{v}'"
  | "--max-phase" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with maxPhase := n }
      | none => .error s!"invalid --max-phase '{v}'"
  | "--swizzle" :: v :: rest => parseFlags rest { opts with swizzleSpec := some v }
  | "--mode" :: v :: rest => parseFlags rest { opts with mode := some v }
  | "--base" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with baseAddr := n }
      | none => .error s!"invalid --base '{v}'"
  | "--expr" :: v :: rest => parseFlags rest { opts with ptxExpr := some v }
  | "--ptx-expr" :: v :: rest => parseFlags rest { opts with ptxExpr := some v }
  | "--read-expr" :: v :: rest => parseFlags rest { opts with readExpr := some v }
  | "--iv-bound" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with ivBound := max 1 n }
      | none => .error s!"invalid --iv-bound '{v}'"
  | "--fmt" :: v :: rest => parseFlags rest { opts with sfFmt := some v }
  | "--mn" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with sfMN := some n }
      | none => .error s!"invalid --mn '{v}'"
  | "--k" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with sfK := some n }
      | none => .error s!"invalid --k '{v}'"
  | "--batches" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with sfBatches := n }
      | none => .error s!"invalid --batches '{v}'"
  | "--stride-sfk" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with sfStrideK := some n }
      | none => .error s!"invalid --stride-sfk '{v}'"
  | "--buf-bytes" :: v :: rest =>
      match v.toNat? with
      | some n => parseFlags rest { opts with sfBufBytes := some n }
      | none => .error s!"invalid --buf-bytes '{v}'"
  | "--out-hpp" :: v :: rest => parseFlags rest { opts with outHpp := some v }
  | "--out-lean" :: v :: rest => parseFlags rest { opts with outLean := some v }
  | "--format" :: v :: rest => parseFlags rest { opts with format := some v }
  | [flag] =>
      if flag == "--layout" || flag == "--name" || flag == "-o" || flag == "--output" ||
         flag == "--arch" || flag == "--width" || flag == "--elem-bytes" || flag == "--access-mode" ||
         flag == "--tma" || flag == "--eval-idx" || flag == "--kind" || flag == "--rows" ||
         flag == "--cols" || flag == "--limit" || flag == "--vec" || flag == "--per-phase" ||
         flag == "--max-phase" || flag == "--swizzle" || flag == "--mode" || flag == "--base" ||
         flag == "--expr" || flag == "--ptx-expr" || flag == "--read-expr" || flag == "--iv-bound" ||
         flag == "--fmt" || flag == "--mn" || flag == "--k" || flag == "--batches" ||
         flag == "--stride-sfk" || flag == "--buf-bytes" || flag == "--out-hpp" ||
         flag == "--out-lean" || flag == "--format" then
        .error s!"missing argument for '{flag}'"
      else if flag.startsWith "-" then .error s!"unknown flag '{flag}'"
      else .ok { opts with positional := opts.positional ++ [flag] }
  | flag :: rest =>
      if flag.startsWith "-" then .error s!"unknown flag '{flag}'"
      else parseFlags rest { opts with positional := opts.positional ++ [flag] }

private def cmdParse (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some raw := opts.layout | do IO.eprintln "ERROR: missing --layout"; return 2
      match parseLayoutExpr raw with
      | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
      | .ok expr =>
          IO.println "STATUS=OK"
          match expr.swizzlePortion with
          | some sw => IO.println s!"SWIZZLE={formatSwizzle sw}"
          | none => IO.println "SWIZZLE=NONE"
          match expr.toSwizzledLayout? with
          | some L =>
              IO.println s!"NORMALIZED_SWIZZLE={formatSwizzle L.swizzle}"
              IO.println s!"OFFSET={L.offset}"
              IO.println s!"SHAPE={formatShape L.inner.shape}"
              IO.println s!"STRIDE={formatStride L.inner.stride}"
              IO.println s!"SIZE={L.inner.shape.size}"
          | none =>
              IO.println "NORMALIZED=BARE_SWIZZLE"
          return 0

private def cmdCheck (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some raw := opts.layout | do IO.eprintln "ERROR: missing --layout"; return 2
      match parseLayoutExpr raw with
      | .error e => IO.eprintln s!"FAIL: parse error: {e}"; return 1
      | .ok expr =>
          match verifyExpr expr opts.arch opts.elemBytes opts.width opts.accessMode with
          | .error e => IO.eprintln s!"FAIL: {e}"; return 1
          | .ok res =>
              let statusStr := if res.passed then "PASS" else "FAIL"
              IO.println s!"{statusStr}: {res.diagnostic}"
              IO.println s!"SWIZZLE={formatSwizzle res.swizzle}"
              IO.println s!"BYTE_SWIZZLE={formatSwizzle res.byteSwizzle}"
              IO.println s!"ARCH={archName opts.arch}"
              match res.tmaMode with
              | some m => IO.println s!"TMA_MODE={tmaModeName m}"
              | none => IO.println "TMA_MODE=CUSTOM"
              match opts.evalIdx, expr.toSwizzledLayout? with
              | some idx, some L =>
                  IO.println s!"EVAL_NAT={L.evalNat idx}"
              | _, _ => pure ()
              return (if res.passed then 0 else 1)

private structure SarifFinding where
  ruleId  : String
  level   : String  -- "error" | "warning" | "note"
  message : String
  uri     : String
  line    : Nat := 1

private def emitSarifJson (findings : List SarifFinding) : String :=
  let resultsJson := findings.map fun f =>
    "{\"ruleId\":\"" ++ jsonEscape f.ruleId ++
    "\",\"level\":\"" ++ jsonEscape f.level ++
    "\",\"message\":{\"text\":\"" ++ jsonEscape f.message ++
    "\"},\"locations\":[{\"physicalLocation\":{\"artifactLocation\":{\"uri\":\"" ++ jsonEscape f.uri ++
    "\"},\"region\":{\"startLine\":" ++ toString (max 1 f.line) ++ "}}}]}"
  "{\"$schema\":\"https://json.schemastore.org/sarif-2.1.0.json\",\"version\":\"2.1.0\",\"runs\":[{\"tool\":{\"driver\":{\"name\":\"TileCert\",\"version\":\"" ++ tilecertVersion ++ "\",\"informationUri\":\"https://github.com/djsaunde/tilecert\",\"rules\":[" ++
  "{\"id\":\"tilecert/bank-conflict\",\"shortDescription\":{\"text\":\"Shared-memory / LDS bank conflict\"}}," ++
  "{\"id\":\"tilecert/parametric-bank-conflict\",\"shortDescription\":{\"text\":\"Parametric shared-memory / LDS bank conflict across runtime parameter values\"}}," ++
  "{\"id\":\"tilecert/parametric-precondition\",\"shortDescription\":{\"text\":\"Conditional parametric shared-memory bank-conflict precondition\"}}," ++
  "{\"id\":\"tilecert/bounds-violation\",\"shortDescription\":{\"text\":\"Shared-memory / LDS out-of-bounds access\"}}," ++
  "{\"id\":\"tilecert/uninit-read\",\"shortDescription\":{\"text\":\"Read of uninitialized shared memory / LDS\"}}," ++
  "{\"id\":\"tilecert/alignment-trap\",\"shortDescription\":{\"text\":\"Misaligned shared-memory / LDS access\"}}," ++
  "{\"id\":\"tilecert/write-race\",\"shortDescription\":{\"text\":\"Concurrent write collision in shared memory / LDS\"}}," ++
  "{\"id\":\"tilecert/tmem-error\",\"shortDescription\":{\"text\":\"Blackwell TMEM allocation, packing, or sync error\"}}," ++
  "{\"id\":\"tilecert/descriptor-error\",\"shortDescription\":{\"text\":\"Invalid 64-bit Hopper WGMMA or Blackwell UMMA matrix descriptor\"}}," ++
  "{\"id\":\"tilecert/invalid-swizzle\",\"shortDescription\":{\"text\":\"Invalid CuTe Swizzle parameter invariant\"}}," ++
  "{\"id\":\"tilecert/hot-loop-spills\",\"shortDescription\":{\"text\":\"Hot-loop local/scratch register spills (static ISA guardrail)\"}}," ++
  "{\"id\":\"tilecert/global-devectorization\",\"shortDescription\":{\"text\":\"Contiguous narrow global load/store burst (static ISA guardrail)\"}}," ++
  "{\"id\":\"tilecert/sass-pattern\",\"shortDescription\":{\"text\":\"SASS lowering or performance guardrail warning\"}}" ++
  "]}},\"results\":[" ++ String.intercalate "," resultsJson ++ "]}]}"

private def formatGf2XorExpr (g : AmdGf2Xor) : String :=
  let term1 := if g.mask1 == 0 then "" else s!"(row & {g.mask1})"
  let term2 := if g.mask2 == 0 then "" else
    if g.shift2 == 0 then s!"(row & {g.mask2})" else s!"((row >> {g.shift2}) & {g.mask2})"
  let core :=
    if term1.isEmpty then term2
    else if term2.isEmpty then term1
    else s!"({term1} ^ {term2})"
  let shifted := if g.outShift == 0 then core else s!"({core} << {g.outShift})"
  s!"off ^ ((({shifted}) & {g.colMask}) << {g.vecShift})  /* row = off >> {g.rowShift} */"

private def detectAffineStride? {n : Nat} (hn : 2 ≤ n := by decide) (addrs : Fin n → Nat) : Option (Nat × Nat) := Id.run do
  let a0 := addrs ⟨0, by omega⟩
  let a1 := addrs ⟨1, by omega⟩
  if a1 ≤ a0 then return none
  let stride := a1 - a0
  for i in [2:n] do
    if h : i < n then
      if addrs ⟨i, h⟩ != a0 + i * stride then return none
  return some (a0, stride)

private def suggestAmdPadStride? (arch : AmdGpuArch) (w : AmdLdsWidth) (addrs : Fin 64 → Nat) : Option (Nat × Nat × Nat) := Id.run do
  if let some (a0, stride) := detectAffineStride? (by decide) addrs then
    for pad in [4, 8, 16] do
      let newAddr : Fin 64 → Nat := fun l => a0 + l.val * (stride + pad)
      if checkAmdLdsConflictFree arch w newAddr then
        return some (a0, stride, pad)
  return none

private def suggestAmdFixStr (arch : AmdGpuArch) (w : AmdLdsWidth) (sampleAddrs : Array Nat) (bufBytes : Nat) : Option String :=
  if sampleAddrs.size < 64 then none
  else
    let addrs : Fin 64 → Nat := fun l => sampleAddrs[l.val]?.getD 0
    let target : AmdOptTarget := match arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
    match optimizeAmdWave target w addrs bufBytes with
    | some res =>
        match res.rewrite with
        | .identity => none
        | .swizzle sw => some s!"Swizzle<{sw.B},{sw.M},{sw.S}> (stalls CDNA3:{res.beforeStallsCdna3}->{res.afterStallsCdna3}, CDNA4:{res.beforeStallsCdna4}->{res.afterStallsCdna4})"
        | .gf2Xor g => some s!"GF2_XOR {formatGf2XorExpr g} (stalls CDNA3:{res.beforeStallsCdna3}->{res.afterStallsCdna3}, CDNA4:{res.beforeStallsCdna4}->{res.afterStallsCdna4})"
        | .rotating p v => some s!"ROTATING(period={p}, vecBytes={v})"
        | .pad p => some s!"PAD_BYTES(+{p}B)"
    | none =>
        match suggestAmdPadStride? arch w addrs with
        | some (_, stride, pad) => some s!"PAD_ROW_STRIDE(+{pad}B: stride {stride}B->{stride + pad}B, stalls->0)"
        | none => none

private inductive SuggestedPtxFix where
  | swizzle (sw : Swizzle) (origMaxWay newMaxWay origExcess newExcess : Nat)
  | padRowStride (base stride pad origMaxWay : Nat)

private def suggestPtxFix? (archStr : String) (w : AccessWidth) (sampleAddrs : Array Nat) : Option SuggestedPtxFix := Id.run do
  if sampleAddrs.size < 32 then return none
  let addrs : Fin 32 → Nat := fun l => sampleAddrs[l.val]?.getD 0
  let arch : GpuArch :=
    if archStr.startsWith "sm_10" || archStr.startsWith "sm_12" then .sm100
    else if archStr.startsWith "sm_9" then .sm90
    else .sm80
  let rep := optimizeWarpSwizzle arch w addrs none
  if rep.verifiedBcf then
    match rep.strategy with
    | .swizzle sw _ => return some (.swizzle sw rep.origMaxWay rep.newMaxWay rep.origExcess rep.newExcess)
    | _ => pure ()
  if let some (a0, stride) := detectAffineStride? (by decide) addrs then
    let origMw := warpMaxWay w addrs
    let minAlign := max 4 w.bytesPerAccess
    for pad in [4, 8, 16] do
      if pad % minAlign == 0 then
        let newAddr : Fin 32 → Nat := fun l => a0 + l.val * (stride + pad)
        if checkBankConflictFree w newAddr then
          return some (.padRowStride a0 stride pad origMw)
  return none

private def formatSuggestedPtxFix : SuggestedPtxFix → String
  | .swizzle sw om nm oe ne =>
      s!"Swizzle<{sw.B},{sw.M},{sw.S}> (maxWay {om}->{nm}, excess {oe}->{ne})"
  | .padRowStride _ stride pad om =>
      s!"PAD_ROW_STRIDE(+{pad}B: stride {stride}B->{stride + pad}B, maxWay {om}->1)"

private def suggestPtxFixStr (archStr : String) (w : AccessWidth) (sampleAddrs : Array Nat) : Option String :=
  (suggestPtxFix? archStr w sampleAddrs).map formatSuggestedPtxFix

private def injectJsonFixes (baseJson : String) (fixes : List (String × Nat × String × String)) : String :=
  let fixObjs := fixes.map fun (kn, pc, op, fx) =>
    s!"\{\"kernel\":\"{jsonEscape kn}\",\"pc\":{pc},\"opcode\":\"{jsonEscape op}\",\"fix\":\"{jsonEscape fx}\"}"
  let arr := "[" ++ String.intercalate "," fixObjs ++ "]"
  if baseJson.endsWith "}" then
    (baseJson.dropEnd 1).toString ++ s!",\"suggested_fixes\":{arr}}"
  else baseJson

private def appendNvidiaSuggestedFixCerts (certTxt : String) (endMarker label : String)
    (items : Array (Nat × String × String × Nat × String × AccessWidth × Array Nat)) : String := Id.run do
  let mut thms : Array String := #[]
  for (kIdx, kName, arch, pc, opcode, effW, sampleAddrs) in items do
    if let some fx := suggestPtxFix? arch effW sampleAddrs then
      let wStr := widthName effW
      let kDoc := sanitizeCommentStr kName
      let opDoc := sanitizeCommentStr opcode
      match fx with
      | .swizzle sw _ _ _ _ =>
          let addrList := (List.finRange 32).map (fun l => toString (sampleAddrs[l.val]?.getD 0))
          let arrStr := "#[" ++ String.intercalate ", " addrList ++ "]"
          let nm := s!"k{kIdx}_pc{pc}_suggested_swizzle"
          thms := thms.push s!"/-- Verified suggested {label}fix for `{kDoc}` pc={pc} (`{opDoc}`): `Swizzle<{sw.B},{sw.M},{sw.S}>`. -/"
          thms := thms.push s!"theorem {nm}_valid : (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).Valid := by decide"
          thms := thms.push s!"theorem {nm}_bcf :"
          thms := thms.push s!"    BankConflictFree .{wStr} (fun l : Fin 32 => (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!)) := by"
          thms := thms.push "  decide"
          thms := thms.push ""
      | .padRowStride base stride pad _ =>
          let nm := s!"k{kIdx}_pc{pc}_suggested_pad"
          thms := thms.push s!"/-- Verified suggested {label}row-stride padding fix for `{kDoc}` pc={pc} (`{opDoc}`): +{pad}B. -/"
          thms := thms.push s!"theorem {nm}_bcf :"
          thms := thms.push s!"    BankConflictFree .{wStr} (fun l : Fin 32 => {base} + l.val * {stride + pad}) := by"
          thms := thms.push "  decide"
          thms := thms.push ""
  if thms.isEmpty then return certTxt
  let withImport := certTxt.replace "import TileCert.Hardware.BankModel\n" "import TileCert.Hardware.BankModel\nimport TileCert.Hardware.OptimizerModel\n"
  let body := String.intercalate "\n" thms.toList
  withImport.replace endMarker (body ++ endMarker)

private def appendPtxSuggestedFixCerts (certTxt : String) (kernels : Array PtxKernelResult) (hotOnly : Bool) : String := Id.run do
  let mut items : Array (Nat × String × String × Nat × String × AccessWidth × Array Nat) := #[]
  let mut kIdx := 0
  for k in kernels do
    for s in k.sites do
      if !s.bankConflictFree && s.kind != .atomic && s.impactTier != "likely-ptxas-fused" && (!hotOnly || s.inLoop) then
        items := items.push (kIdx, k.name, k.arch, s.pc, s.opcode, s.effectiveWidth, s.sampleAddrs)
    kIdx := kIdx + 1
  appendNvidiaSuggestedFixCerts certTxt "end TileCert.Cert.Ptx" "" items

private def appendAmdSuggestedFixCerts (certTxt : String) (kernels : Array AmdKernelResult) (hotOnly : Bool) : String := Id.run do
  let mut thms : Array String := #[]
  let mut kIdx := 0
  for k in kernels do
    let archStr := match k.arch with | .cdna3 => ".cdna3" | .cdna4 => ".cdna4"
    let target : AmdOptTarget := match k.arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
    for s in k.sites do
      if !s.bankConflictFree && s.kind != .atomic && (!hotOnly || s.inLoop) && s.sampleAddrs.size ≥ 64 then
        let kDoc := sanitizeCommentStr k.name
        let addrs : Fin 64 → Nat := fun l => s.sampleAddrs[l.val]?.getD 0
        if let some res := optimizeAmdWave target s.width addrs k.staticLdsBytes then
          let wStr := match s.width with
            | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
            | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"
          let addrList := (List.finRange 64).map (fun l => toString (addrs l))
          let arrStr := "#[" ++ String.intercalate ", " addrList ++ "]"
          let nm := s!"k{kIdx}_pc{s.pc}_suggested_fix"
          match res.rewrite with
          | .swizzle sw =>
              thms := thms.push s!"/-- Verified suggested AMD LDS fix for `{kDoc}` pc={s.pc} (`{s.opcode}`): `Swizzle<{sw.B},{sw.M},{sw.S}>`. -/"
              thms := thms.push s!"theorem {nm}_valid : (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).Valid := by decide"
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    AmdLdsConflictFree {archStr} {wStr} (fun l : Fin 64 => (⟨{sw.B}, {sw.M}, {sw.S}⟩ : TileCert.Swizzle).applyNat ({arrStr}[l.val]!)) := by"
              thms := thms.push "  decide"
              thms := thms.push ""
          | .gf2Xor g =>
              let gExpr := s!"(\{ rowShift := {g.rowShift}, vecShift := {g.vecShift}, mask1 := {g.mask1}, shift2 := {g.shift2}, mask2 := {g.mask2}, outShift := {g.outShift} } : AmdGf2Xor)"
              thms := thms.push s!"/-- Verified suggested AMD GF(2) XOR LDS fix for `{kDoc}` pc={s.pc} (`{s.opcode}`). -/"
              thms := thms.push s!"theorem {nm}_valid : {gExpr}.Valid := by decide"
              thms := thms.push s!"theorem {nm}_bcf :"
              thms := thms.push s!"    AmdLdsConflictFree {archStr} {wStr} (fun l : Fin 64 => {gExpr}.apply ({arrStr}[l.val]!)) := by"
              thms := thms.push "  decide"
              thms := thms.push ""
          | _ => pure ()
        else if let some (a0, stride, pad) := suggestAmdPadStride? k.arch s.width addrs then
          let wStr := match s.width with
            | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32"
            | .b64 => ".b64" | .b96 => ".b96" | .b128 => ".b128"
          let nm := s!"k{kIdx}_pc{s.pc}_suggested_fix"
          thms := thms.push s!"/-- Verified suggested AMD LDS row-stride padding fix for `{kDoc}` pc={s.pc} (`{s.opcode}`): +{pad}B. -/"
          thms := thms.push s!"theorem {nm}_bcf :"
          thms := thms.push s!"    AmdLdsConflictFree {archStr} {wStr} (fun l : Fin 64 => {a0} + l.val * {stride + pad}) := by"
          thms := thms.push "  decide"
          thms := thms.push ""
    kIdx := kIdx + 1
  if thms.isEmpty then return certTxt
  let withImport := certTxt.replace "import TileCert.Hardware.AmdLdsModel\n" "import TileCert.Hardware.AmdLdsModel\nimport TileCert.Hardware.OptimizerModel\n"
  let body := String.intercalate "\n" thms.toList
  withImport.replace "end TileCert.Cert.AmdGpu" (body ++ "end TileCert.Cert.AmdGpu")

private def cmdScan (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some filePath := opts.positional.head? | do
        IO.eprintln "ERROR: missing <file> path for scan"; return 2
      let sarifMode ← match opts.format with
        | none | some "text" => pure false
        | some "sarif" => pure true
        | some f => IO.eprintln s!"ERROR: unknown --format '{f}' for scan (expected text|sarif)"; return 2
      let content ← match ← readTextFileSafe filePath with
        | .ok s => pure s
        | .error e => IO.eprintln s!"ERROR: {e}"; return 2
      let decls := scanSource content
      let mut passedCount : Nat := 0
      let mut failedCount : Nat := 0
      let mut sarifFindings : List SarifFinding := []
      if !sarifMode then
        IO.println s!"SCAN_FILE={filePath}"
        IO.println s!"ARCH={archName opts.arch}"
        IO.println s!"FOUND={decls.length}"
      for d in decls do
        match verifyExpr d.expr opts.arch opts.elemBytes opts.width opts.accessMode with
        | .ok res =>
            if res.passed then
              passedCount := passedCount + 1
              if !sarifMode then
                IO.println s!"  [PASS] line {d.line} ({d.sourceKind}) {d.name}: {res.diagnostic}"
            else
              failedCount := failedCount + 1
              let rid := if !res.swizzleValid then "tilecert/invalid-swizzle" else "tilecert/bank-conflict"
              sarifFindings := sarifFindings ++ [{ ruleId := rid, level := "error", message := s!"({d.sourceKind}) {d.name}: {res.diagnostic}", uri := filePath, line := d.line }]
              if !sarifMode then
                IO.println s!"  [FAIL] line {d.line} ({d.sourceKind}) {d.name}: {res.diagnostic}"
        | .error e =>
            failedCount := failedCount + 1
            sarifFindings := sarifFindings ++ [{ ruleId := "tilecert/invalid-swizzle", level := "error", message := s!"({d.sourceKind}) {d.name}: {e}", uri := filePath, line := d.line }]
            if !sarifMode then
              IO.println s!"  [FAIL] line {d.line} ({d.sourceKind}) {d.name}: {e}"
      if sarifMode then
        IO.println (emitSarifJson sarifFindings)
      else
        IO.println s!"SUMMARY: passed={passedCount} failed={failedCount} total={decls.length}"
      return (if failedCount == 0 then 0 else 1)

private def cmdExport (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some name := opts.name | do IO.eprintln "ERROR: missing --name"; return 2
      let some raw := opts.layout | do IO.eprintln "ERROR: missing --layout"; return 2
      match parseLayoutExpr raw with
      | .error e => IO.eprintln s!"FAIL: parse error: {e}"; return 1
      | .ok expr =>
          let some L := expr.toSwizzledLayout? | do
            IO.eprintln "FAIL: export requires a full Layout or ComposedLayout (not a bare Swizzle)"
            return 1
          match verifyExpr expr opts.arch opts.elemBytes opts.width opts.accessMode with
          | .error e => IO.eprintln s!"FAIL: {e}"; return 1
          | .ok res =>
              if !res.passed && !opts.allowUnverified then
                IO.eprintln s!"REFUSED EXPORT: {res.diagnostic}"
                return 1
              let tmaStr := opts.tmaOverride.getD
                (match res.tmaMode with | some m => tmaModeName m | none => "CUSTOM")
              let wStr := match opts.width with | some w => widthName w | none => "static"
              let cert : ExportCert := {
                arch              := archName opts.arch
                swizzleValid      := res.swizzleValid && res.archCompatible
                bankConflictFree  := res.bankConflictFree
                accessWidth       := wStr
                tmaMode           := tmaStr
                maxAlignmentBytes := res.byteSwizzle.maxAlignment
              }
              let safeName := sanitizeIdent name "ExportedLayout"
              let header := exportHeader safeName L cert
              match opts.outFile with
              | some path =>
                  match ← writeFileSafe path header with
                  | .ok () =>
                      IO.println s!"EXPORTED={path}"
                      return 0
                  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
              | none =>
                  IO.print header
                  return 0

/-! ### TileCert v2 S-Expression PTX Parser & Subcommands -/

private def tokenizeSexpr (s : String) : List String :=
  let rec go (cs : List Char) (cur : List Char) (acc : List String) : List String :=
    let flush (cur : List Char) (acc : List String) :=
      if cur.isEmpty then acc else (String.ofList cur.reverse) :: acc
    match cs with
    | [] => (flush cur acc).reverse
    | '(' :: rest => go rest [] ("(" :: flush cur acc)
    | ')' :: rest => go rest [] (")" :: flush cur acc)
    | c :: rest =>
        if c.isWhitespace then go rest [] (flush cur acc)
        else go rest (c :: cur) acc
  go s.toList [] []

private partial def parseSexprTokens : List String → Except String (PtxExpr × List String)
  | [] => .error "unexpected end of PTX S-expression"
  | "(" :: op :: rest => do
      let parseBin (ctor : PtxExpr → PtxExpr → PtxExpr) (ts : List String) := do
        let (a, ts1) ← parseSexprTokens ts
        let (b, ts2) ← parseSexprTokens ts1
        match ts2 with
        | ")" :: ts3 => .ok (ctor a b, ts3)
        | _ => .error s!"expected ')' after binary op '{op}'"
      match op with
      | "add"  => parseBin PtxExpr.add rest
      | "sub"  => parseBin PtxExpr.sub rest
      | "mul"  => parseBin PtxExpr.mul rest
      | "div"  => parseBin PtxExpr.div rest
      | "rem"  => parseBin PtxExpr.rem rest
      | "shl"  => parseBin PtxExpr.shl rest
      | "shr"  => parseBin PtxExpr.shr rest
      | "and" | "band" => parseBin PtxExpr.band rest
      | "or"  | "bor"  => parseBin PtxExpr.bor rest
      | "xor" | "bxor" => parseBin PtxExpr.bxor rest
      | "lop3" =>
          let (a, t1) ← parseSexprTokens rest
          let (b, t2) ← parseSexprTokens t1
          let (c, t3) ← parseSexprTokens t2
          match t3 with
          | immStr :: ")" :: t4 =>
              match immStr.toNat? with
              | some imm => .ok (.lop3 a b c imm, t4)
              | none => .error s!"invalid lop3 imm '{immStr}'"
          | _ => .error "expected '<imm> )' in lop3"
      | _ => .error s!"unknown PTX S-expr op '{op}'"
  | ")" :: _ => .error "unexpected ')'"
  | tok :: rest =>
      match tok.toNat? with
      | some n => .ok (.const n, rest)
      | none => .ok (.var tok, rest)

private def parsePtxSexpr (s : String) : Except String PtxExpr := do
  let toks := tokenizeSexpr s
  let (e, rem) ← parseSexprTokens toks
  if !rem.isEmpty then .error s!"trailing tokens in PTX S-expr: {rem}"
  return e

private def parseSwizzleTriple (s : String) : Except String Swizzle := do
  let parts := s.splitOn ","
  match parts with
  | [bS, mS, sS] =>
      match bS.trimAscii.toString.toNat?, mS.trimAscii.toString.toNat?, sS.trimAscii.toString.toInt? with
      | some b, some m, some sh => .ok { B := b, M := m, S := sh }
      | _, _, _ => .error s!"invalid --swizzle '{s}' (expected B,M,S)"
  | _ => .error s!"invalid --swizzle '{s}' (expected B,M,S)"

private def cmdCheck2D (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some kind := opts.kind | do IO.eprintln "ERROR: missing --kind"; return 2
      let some rows := opts.rows | do IO.eprintln "ERROR: missing --rows"; return 2
      let some cols := opts.cols | do IO.eprintln "ERROR: missing --cols"; return 2
      if rows * cols > 65536 then
        IO.eprintln s!"ERROR: --rows * --cols ({rows * cols}) exceeds maximum 65536"
        return 2
      let lim := opts.limit.getD (rows * cols)
      let layoutFn : Except String (Nat → Nat → Nat) :=
        match kind with
        | "fi128" => .ok (fiPermutedOffset128B cols)
        | "tl-cdna" => .ok (tlCdnaSwizzleLinear cols opts.vecSize opts.perPhase opts.maxPhase)
        | "swizzle" =>
            match opts.swizzleSpec with
            | none => .error "missing --swizzle B,M,S for --kind swizzle"
            | some spec =>
                match parseSwizzleTriple spec with
                | .error e => .error e
                | .ok sw =>
                    if sw.B > 64 || sw.M > 64 || sw.S.natAbs > 64 then
                      .error s!"swizzle parameters out of supported range (max 64)"
                    else .ok (fun r c => sw.applyNat (r * cols + c))
        | _ => .error s!"unknown --kind '{kind}' (expected fi128, tl-cdna, or swizzle)"
      match layoutFn with
      | .error e => IO.eprintln s!"ERROR: {e}"; return 2
      | .ok f =>
          let oob := findOob2D f rows cols lim
          let col := fastFindCollision2D f rows cols
          let stepBad :=
            if kind == "fi128" && rows > 4 then
              findStepMismatch2D f (fiAdvanceRow4_128B cols) 4 0 (rows - 4) cols
            else none
          let ok := oob.isNone && col.isNone && stepBad.isNone
          IO.println s!"{if ok then "PASS" else "FAIL"}: kind={kind} rows={rows} cols={cols} limit={lim}"
          match oob with
          | some (r, c, off) => IO.println s!"  OOB=({r},{c})->{off} >= {lim}"
          | none => IO.println "  OOB=NONE"
          match col with
          | some (r1, c1, r2, c2, off) => IO.println s!"  COLLISION=({r1},{c1})==({r2},{c2})->{off}"
          | none => IO.println "  COLLISION=NONE"
          match stepBad with
          | some (r, c, st, ex) => IO.println s!"  STEP_DRIFT=({r},{c}) stepped={st} != exact={ex}"
          | none => if kind == "fi128" then IO.println "  STEP_SOUND=OK" else pure ()
          return (if ok then 0 else 1)

private def cmdCheckTma (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some modeStr := opts.mode | do IO.eprintln "ERROR: missing --mode"; return 2
      let parsed : Option (TmaSwizzleMode × Nat) :=
        match modeStr.toUpper with
        | "DISABLE"   => some (.disable, 2)
        | "SW32"      => some (.b32, 32)
        | "SW64"      => some (.b64, 64)
        | "SW128"     => some (.b128_16B, 128)
        | "SW128_32B" => some (.b128_32B, 128)
        | "SW128_64B" => some (.b128_64B, 128)
        | _           => none
      match parsed with
      | none => IO.eprintln s!"ERROR: unknown --mode '{modeStr}'"; return 2
      | some (mode, _) =>
          let archOk : Bool := decide (ValidTmaModeForArch opts.arch mode)
          let sw := tmaSwizzleOfMode mode
          let reqAlign := if mode == .disable then 16 else 1 <<< (sw.M + sw.B + sw.S.natAbs)
          let alignOk : Bool := opts.baseAddr % reqAlign == 0
          let ok := archOk && alignOk
          IO.println s!"{if ok then "PASS" else "FAIL"}: arch={archName opts.arch} mode={tmaModeName mode} base={opts.baseAddr} req_align={reqAlign}"
          if !archOk then
            let reqArch := if mode == .b128_32B || mode == .b128_64B then "SM100+ (Blackwell)" else "SM90+ (Hopper/Blackwell)"
            IO.println s!"  ARCH_ERROR={tmaModeName mode} requires {reqArch}"
          if !alignOk then IO.println s!"  ALIGN_ERROR={opts.baseAddr} % {reqAlign} = {opts.baseAddr % reqAlign} != 0"
          return (if ok then 0 else 1)

private def cmdCheckPtxExpr (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some exprStr := opts.ptxExpr | do IO.eprintln "ERROR: missing --expr"; return 2
      if opts.ivBound > 65536 then
        IO.eprintln s!"ERROR: --iv-bound ({opts.ivBound}) exceeds maximum 65536"
        return 2
      match parsePtxSexpr exprStr with
      | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
      | .ok writeE =>
          let mut allOk := true
          -- 1. Optional 2D bounds, injectivity, and producer-consumer consistency
          match opts.rows, opts.cols with
          | some rows, some cols =>
              if rows * cols > 65536 then
                IO.eprintln s!"ERROR: --rows * --cols ({rows * cols}) exceeds maximum 65536"
                return 2
              let f := fun r c => writeE.eval (fun v => if v == "r" then r else if v == "c" then c else 0)
              let lim := opts.limit.getD (rows * cols)
              match findOob2D f rows cols lim with
              | some (r, c, off) =>
                  allOk := false
                  IO.println s!"  [FAIL] OOB at ({r},{c}) -> {off} >= {lim}"
              | none =>
                  IO.println s!"  [PASS] InBounds2D ({rows}x{cols} < {lim})"
              match fastFindCollision2D f rows cols with
              | some (r1, c1, r2, c2, off) =>
                  allOk := false
                  IO.println s!"  [FAIL] Collision: ({r1},{c1}) and ({r2},{c2}) -> {off}"
              | none =>
                  IO.println s!"  [PASS] Injective2D ({rows}x{cols})"
              match opts.readExpr with
              | some rStr =>
                  match parsePtxSexpr rStr with
                  | .error e => IO.eprintln s!"PARSE_ERROR (--read-expr): {e}"; return 1
                  | .ok readE =>
                      let rf := fun r c => readE.eval (fun v => if v == "r" then r else if v == "c" then c else 0)
                      match findMismatch2D f rf rows cols with
                      | some (r, c, wo, ro) =>
                          allOk := false
                          IO.println s!"  [FAIL] Producer!=Consumer at ({r},{c}): write={wo} read={ro}"
                      | none =>
                          IO.println s!"  [PASS] ProducerConsumerConsistent ({rows}x{cols})"
              | none => pure ()
          | _, _ => pure ()
          -- 2. Optional 32-lane warp bank-conflict check (optionally across loop IV `k ∈ [0, ivBound)`)
          match opts.width with
          | some w =>
              let mut worstWay : Nat := 1
              let mut firstBad : Option (Nat × Nat × String) := none
              for k in List.range opts.ivBound do
                let addr : Fin 32 → Nat := fun l =>
                  writeE.eval (fun v =>
                    if v == "l" || v == "tid" then l.val
                    else if v == "k" then k
                    else 0)
                let mw := warpMaxWay w addr
                if mw > worstWay then worstWay := mw
                if !(checkBankConflictFree w addr) && firstBad.isNone then
                  let witStr := match findFirstConflict w addr with | some wt => s!"{wt}" | none => ""
                  firstBad := some (k, mw, witStr)
              match firstBad with
              | none =>
                  if opts.ivBound > 1 then
                    IO.println s!"  [PASS] BankConflictFree ({widthName w}, maxWay={worstWay}, iv_iters={opts.ivBound})"
                  else
                    IO.println s!"  [PASS] BankConflictFree ({widthName w}, maxWay={worstWay})"
              | some (badK, badMw, witStr) =>
                  allOk := false
                  if opts.ivBound > 1 then
                    IO.println s!"  [FAIL] BankConflict ({widthName w}, k={badK}, maxWay={badMw}): {witStr}"
                  else
                    IO.println s!"  [FAIL] BankConflict ({widthName w}, maxWay={badMw}): {witStr}"
          | none => pure ()
          IO.println s!"STATUS={if allOk then "PASS" else "FAIL"}"
          return (if allOk then 0 else 1)

private def cmdCheckSf (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let some fmtStr := opts.sfFmt | do IO.eprintln "ERROR: missing --fmt (nvfp4|mxfp4|mxfp8)"; return 2
      let some mn := opts.sfMN | do IO.eprintln "ERROR: missing --mn"; return 2
      let some k := opts.sfK | do IO.eprintln "ERROR: missing --k"; return 2
      let fmtOpt : Option BlkScaledFormat :=
        match fmtStr.toLower with
        | "nvfp4" => some .nvfp4
        | "mxfp4" => some .mxfp4
        | "mxfp8" => some .mxfp8
        | _ => none
      match fmtOpt with
      | none => IO.eprintln s!"ERROR: unknown --fmt '{fmtStr}' (expected nvfp4, mxfp4, or mxfp8)"; return 2
      | some fmt =>
          let spec : BlkScaledSpec := {
            fmt := fmt, mn := mn, k := k, batches := opts.sfBatches,
            strideSfK := opts.sfStrideK, bufBytes := opts.sfBufBytes
          }
          match checkBlkScaledSpec spec with
          | .ok msg =>
              IO.println s!"PASS: {msg}"
              return 0
          | .error msg =>
              IO.println s!"FAIL: {msg}"
              return 1

private def emitOptimizeSummary (rep : OptimizeReport) (arch : GpuArch) (w : AccessWidth) : IO Unit := do
  let status := if rep.verifiedBcf then "OPTIMIZED" else "UNRESOLVED"
  IO.println s!"STATUS={status}"
  IO.println s!"ARCH={archName arch}"
  IO.println s!"WIDTH={widthName w}"
  IO.println s!"ORIG_MAX_WAY={rep.origMaxWay}"
  IO.println s!"ORIG_EXCESS={rep.origExcess}"
  IO.println s!"NEW_MAX_WAY={rep.newMaxWay}"
  IO.println s!"NEW_EXCESS={rep.newExcess}"
  match rep.strategy with
  | .keepOriginal =>
      IO.println "STRATEGY=KEEP_ORIGINAL"
  | .swizzle sw modeOpt =>
      IO.println s!"STRATEGY=SWIZZLE"
      IO.println s!"SWIZZLE={formatSwizzle sw}"
      match modeOpt with
      | some m => IO.println s!"TMA_MODE={tmaModeName m}"
      | none   => IO.println "TMA_MODE=CUSTOM"
  | .padStride pad newRowB =>
      IO.println "STRATEGY=PAD_STRIDE"
      IO.println s!"PAD_ELEMS={pad}"
      IO.println s!"NEW_ROW_BYTES={newRowB}"
  IO.println s!"DIAGNOSTIC={rep.diagnostic}"

private def emitAmdOptimizeSummary (res : AmdOptResult) (w : AmdLdsWidth) : IO Unit := do
  let tgtStr := match res.target with
    | .cdna3 => "cdna3" | .cdna4 => "cdna4" | .cdna3And4 => "cdna3+cdna4"
  let wStr := match w with
    | .b8 => "b8" | .b16 => "b16" | .b32 => "b32" | .b64 => "b64" | .b96 => "b96" | .b128 => "b128"
  IO.println s!"ARCH={tgtStr}"
  IO.println s!"WIDTH={wStr}"
  IO.println s!"BEFORE_STALLS_CDNA3={res.beforeStallsCdna3}"
  IO.println s!"BEFORE_STALLS_CDNA4={res.beforeStallsCdna4}"
  IO.println s!"AFTER_STALLS_CDNA3={res.afterStallsCdna3}"
  IO.println s!"AFTER_STALLS_CDNA4={res.afterStallsCdna4}"
  IO.println "VERIFIED_BCF=true"
  match res.rewrite with
  | .identity => IO.println "STRATEGY=IDENTITY"
  | .swizzle sw =>
      IO.println "STRATEGY=SWIZZLE"
      IO.println s!"SWIZZLE={formatSwizzle sw}"
  | .gf2Xor g =>
      IO.println "STRATEGY=GF2_XOR"
      IO.println s!"GF2_XOR={formatGf2XorExpr g}"
      IO.println s!"ROW_BYTES={g.rowBytes}"
      IO.println s!"VEC_BYTES={g.vecBytes}"
  | .rotating period vecBytes =>
      IO.println "STRATEGY=ROTATING"
      IO.println s!"PERIOD={period}"
      IO.println s!"VEC_BYTES={vecBytes}"
  | .pad padBytes =>
      IO.println "STRATEGY=PAD_BYTES"
      IO.println s!"PAD_BYTES={padBytes}"

private def cmdOptimize (args : List String) : IO UInt32 := do
  match parseFlags args with
  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  | .ok opts =>
      let w := opts.width.getD .ldmatrix_x4
      let certName := sanitizeIdent (opts.name.getD "OptimizedLayout") "OptimizedLayout"
      if let some amdTarget := opts.amdTarget then
        let wAmd := accessWidthToAmd w
        let finishAmdOpt (res? : Option AmdOptResult) (origAddrs : Fin 64 → Nat) (rowBytes : Nat)
            (hppDims? : Option (Nat × Nat × Nat)) : IO UInt32 := do
          match res? with
          | some res =>
              emitAmdOptimizeSummary res wAmd
              if let (some hppPath, some (r, c, eb)) := (opts.outHpp, hppDims?) then
                match ← writeFileSafe hppPath (emitAmdOptimizedHipHeader certName r c eb res) with
                | .ok () => IO.println s!"EXPORTED_HPP={hppPath}"
                | .error e => IO.eprintln s!"ERROR: {e}"; return 2
              if let some leanPath := opts.outLean then
                match ← writeFileSafe leanPath (emitAmdOptimizedLeanCert certName amdTarget wAmd origAddrs res rowBytes) with
                | .ok () => IO.println s!"EXPORTED_LEAN={leanPath}"
                | .error e => IO.eprintln s!"ERROR: {e}"; return 2
              return 0
          | none =>
              IO.println "VERIFIED_BCF=false"
              IO.println "STRATEGY=UNSOLVED"
              return 1
        match opts.rows, opts.cols, opts.layout, opts.ptxExpr with
        | some rows, some cols, _, _ =>
            let eb := opts.elemBytes.getD 2
            let rowBytes := cols * eb
            let origAddrs : Fin 64 → Nat := fun l => (l.val % max 1 rows) * rowBytes
            return ← finishAmdOpt (optimizeAmdTile2D amdTarget rows cols eb wAmd) origAddrs rowBytes (some (rows, cols, eb))
        | none, none, some rawLayout, _ =>
            match parseLayoutExpr rawLayout with
            | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
            | .ok expr =>
                let some L := expr.toSwizzledLayout? | do
                  IO.eprintln "ERROR: optimize --layout requires a full Layout or ComposedLayout"
                  return 1
                let eb := opts.elemBytes.getD 1
                let totalElems := max 1 L.inner.shape.size
                let bufB := totalElems * eb
                let (rows, cols) :=
                  match L.inner.shape with
                  | .tuple [.atom r, .atom c] => (r, c)
                  | _ => (64, max 1 (totalElems / 64))
                let origAddrs : Fin 64 → Nat := fun l =>
                  let idx := if opts.accessMode == "linear" then l.val else (l.val % max 1 rows) * cols
                  let off := L.inner.evalIdx (idx % totalElems)
                  (if off < 0 then 0 else off.toNat) * eb
                return ← finishAmdOpt (optimizeAmdWave amdTarget wAmd origAddrs bufB) origAddrs (cols * eb) (some (rows, cols, eb))
        | none, none, none, some ptxStr =>
            match parsePtxSexpr ptxStr with
            | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
            | .ok e =>
                let origAddrs : Fin 64 → Nat := fun l =>
                  e.eval (fun v => if v == "l" || v == "tid" then l.val else 0)
                let maxA := (List.finRange 64).foldl (fun acc l => max acc (origAddrs l)) 0 + wAmd.bytesPerAccess
                let bufB := max 4096 (((maxA + 4095) / 4096) * 4096)
                return ← finishAmdOpt (optimizeAmdWave amdTarget wAmd origAddrs bufB) origAddrs 0 none
        | _, _, _, _ =>
            IO.eprintln "ERROR: optimize requires --rows R --cols C, --layout, or --expr/--ptx-expr"
            return 2
      match opts.layout, opts.ptxExpr, opts.rows, opts.cols with
      | some rawLayout, _, _, _ =>
          match parseLayoutExpr rawLayout with
          | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
          | .ok expr =>
              let some L := expr.toSwizzledLayout? | do
                IO.eprintln "ERROR: optimize --layout requires a full Layout or ComposedLayout"
                return 1
              let eb := opts.elemBytes.getD 1
              let origSw? : Option Swizzle :=
                if L.swizzle == identitySwizzle then none
                else match toByteSwizzle L.swizzle opts.elemBytes with
                     | .ok bsw => some bsw
                     | .error _ => some L.swizzle
              let unswL : SwizzledLayout := { L with swizzle := identitySwizzle }
              let origAddr := buildWarpAddr unswL eb opts.accessMode
              let rep := optimizeWarpSwizzle opts.arch w origAddr origSw?
              emitOptimizeSummary rep opts.arch w
              match rep.strategy with
              | .swizzle newSw modeOpt =>
                  let newL : SwizzledLayout := { L with swizzle := newSw }
                  match opts.outHpp with
                  | some hppPath =>
                      let tmaStr := match modeOpt with | some m => tmaModeName m | none => "CUSTOM"
                      let cert : ExportCert := {
                        arch := archName opts.arch, swizzleValid := true,
                        bankConflictFree := rep.verifiedBcf, accessWidth := widthName w,
                        tmaMode := tmaStr, maxAlignmentBytes := newSw.maxAlignment
                      }
                      match ← writeFileSafe hppPath (exportHeader certName newL cert) with
                      | .ok () => IO.println s!"EXPORTED_HPP={hppPath}"
                      | .error e => IO.eprintln s!"ERROR: {e}"; return 2
                  | none => pure ()
                  match opts.outLean with
                  | some leanPath =>
                      let bufB := max newSw.spanSize (L.inner.shape.size * eb)
                      let bufAligned := ((bufB + newSw.spanSize - 1) / newSw.spanSize) * newSw.spanSize
                      let addrList := (List.finRange 32).map (fun l => toString (origAddr l))
                      let addrExpr := s!"(fun l => #[{String.intercalate ", " addrList}][l.val]!)"
                      match ← writeFileSafe leanPath (emitOptimizedSwizzleLeanCert certName newSw w (widthName w) addrExpr bufAligned) with
                      | .ok () => IO.println s!"EXPORTED_LEAN={leanPath}"
                      | .error e => IO.eprintln s!"ERROR: {e}"; return 2
                  | none => pure ()
              | _ => pure ()
              return (if rep.verifiedBcf then 0 else 1)
      | none, some ptxStr, _, _ =>
          match parsePtxSexpr ptxStr with
          | .error e => IO.eprintln s!"PARSE_ERROR: {e}"; return 1
          | .ok e =>
              let origAddr : Fin 32 → Nat := fun l => e.eval (fun v => if v == "l" || v == "tid" then l.val else 0)
              let rep := optimizeWarpSwizzle opts.arch w origAddr none
              emitOptimizeSummary rep opts.arch w
              match rep.strategy, opts.outLean with
              | .swizzle newSw _, some leanPath =>
                  let maxA := (List.finRange 32).foldl (fun acc l => max acc (origAddr l)) 0 + w.bytesPerAccess
                  let bufAligned := max newSw.spanSize (((maxA + newSw.spanSize - 1) / newSw.spanSize) * newSw.spanSize)
                  let addrList := (List.finRange 32).map (fun l => toString (origAddr l))
                  let addrExpr := s!"(fun l => #[{String.intercalate ", " addrList}][l.val]!)"
                  match ← writeFileSafe leanPath (emitOptimizedSwizzleLeanCert certName newSw w (widthName w) addrExpr bufAligned) with
                  | .ok () => IO.println s!"EXPORTED_LEAN={leanPath}"
                  | .error e => IO.eprintln s!"ERROR: {e}"; return 2
              | _, _ => pure ()
              return (if rep.verifiedBcf then 0 else 1)
      | none, none, some rows, some cols =>
          let eb := opts.elemBytes.getD 4
          let rep := optimizeTile2DColumn opts.arch w rows cols eb
          emitOptimizeSummary rep opts.arch w
          match rep.strategy, opts.outLean with
          | .swizzle newSw _, some leanPath =>
              let rowBytes := cols * eb
              let bufB := max newSw.spanSize (rows * rowBytes)
              let bufAligned := ((bufB + newSw.spanSize - 1) / newSw.spanSize) * newSw.spanSize
              let addrExpr := s!"(fun l => (l.val % {max 1 rows}) * {rowBytes})"
              match ← writeFileSafe leanPath (emitOptimizedSwizzleLeanCert certName newSw w (widthName w) addrExpr bufAligned) with
              | .ok () => IO.println s!"EXPORTED_LEAN={leanPath}"
              | .error e => IO.eprintln s!"ERROR: {e}"; return 2
          | _, _ => pure ()
          return (if rep.verifiedBcf then 0 else 1)
      | _, _, _, _ =>
          IO.eprintln "ERROR: optimize requires --layout, --expr/--ptx-expr, or --rows R --cols C"
          return 2

private def parseJsonNatAfter (chunk key : String) : Option Nat :=
  match chunk.splitOn ("\"" ++ key ++ "\":") with
  | _ :: rest :: _ =>
      let trimmed := rest.trimAsciiStart.toString
      let digits := String.ofList (trimmed.toList.takeWhile Char.isDigit)
      digits.toNat?
  | _ => none

private def hasJsonBoolAfter (chunk key : String) (expected : Bool) : Bool :=
  let vStr := if expected then "true" else "false"
  fastHasSub chunk ("\"" ++ key ++ "\": " ++ vStr) ||
  fastHasSub chunk ("\"" ++ key ++ "\":" ++ vStr)

private def extractBaselineKeysFromJson (txt : String) : Std.HashSet String := Id.run do
  let mut keys : Std.HashSet String := {}
  -- Split by kernel name occurrence (handles both compact single-line and pretty JSON)
  let kernelChunks :=
    let p1 := txt.splitOn "\"name\":\""
    if p1.length > 1 then p1.drop 1
    else (txt.splitOn "\"name\": \"").drop 1
  for kc in kernelChunks do
    let curKernel := match kc.splitOn "\"" with | h :: _ => h | [] => ""
    -- Split site chunks inside this kernel
    let siteChunks :=
      let s1 := kc.splitOn "\"opcode\":\""
      if s1.length > 1 then s1.drop 1
      else (kc.splitOn "\"opcode\": \"").drop 1
    for sc in siteChunks do
      let op := match sc.splitOn "\"" with | h :: _ => h | [] => ""
      let siteObj := match sc.splitOn "}" with | h :: _ => h | [] => sc
      if !op.isEmpty then
        if (parseJsonNatAfter siteObj "max_way").getD 1 > 1 ||
           (parseJsonNatAfter siteObj "excess_stall_cycles").getD 0 > 0 ||
           (parseJsonNatAfter siteObj "excess_wavefronts").getD 0 > 0 then
          keys := keys.insert s!"{curKernel}|bank_conflict|{op}"
        if hasJsonBoolAfter siteObj "bounds_ok" false then
          keys := keys.insert s!"{curKernel}|bounds_violation|{op}"
        if hasJsonBoolAfter siteObj "uninit_read" true then
          keys := keys.insert s!"{curKernel}|uninit_read|{op}"
        if hasJsonBoolAfter siteObj "misaligned" true || hasJsonBoolAfter siteObj "aligned" false then
          keys := keys.insert s!"{curKernel}|alignment_trap|{op}"
        if hasJsonBoolAfter siteObj "write_race" true || hasJsonBoolAfter siteObj "write_collision" true then
          keys := keys.insert s!"{curKernel}|write_race|{op}"
        if (fastHasSub siteObj "\"verdict\":\"ALWAYS_CONFLICT\"" ||
            fastHasSub siteObj "\"verdict\": \"ALWAYS_CONFLICT\"") &&
           hasJsonBoolAfter siteObj "periodicity_proved" true &&
           !(fastHasSub siteObj "\"kind\":\"atomic\"" || fastHasSub siteObj "\"kind\": \"atomic\"") then
          keys := keys.insert s!"{curKernel}|parametric_always_conflict|{op}"
    -- Extract kernel-level error strings
    let errRest? :=
      match kc.splitOn "\"errors\":[" with
      | _ :: r :: _ => some r
      | _ =>
          match kc.splitOn "\"errors\": [" with
          | _ :: r :: _ => some r
          | _ => none
    if let some r := errRest? then
      let inner := match r.splitOn "]" with | h :: _ => h | [] => r
      if !inner.trimAscii.toString.isEmpty then
        for part in inner.splitOn "\"," do
          let clean := part.trimAscii.toString.replace "\"" ""
          if !clean.isEmpty then
            keys := keys.insert s!"{curKernel}|error|{clean}"
  return keys

private def ptxCurrentFindingKeys (kernels : Array PtxKernelResult) : List String := Id.run do
  let mut keys : List String := []
  for k in kernels do
    for s in k.sites do
      if s.maxWay > 1 || s.excessWavefronts > 0 then
        keys := keys ++ [s!"{k.name}|bank_conflict|{s.opcode}"]
      if !s.boundsOk then
        keys := keys ++ [s!"{k.name}|bounds_violation|{s.opcode}"]
      if s.uninitRead then
        keys := keys ++ [s!"{k.name}|uninit_read|{s.opcode}"]
      if s.misaligned then
        keys := keys ++ [s!"{k.name}|alignment_trap|{s.opcode}"]
      if s.writeRace then
        keys := keys ++ [s!"{k.name}|write_race|{s.opcode}"]
    for ps in k.parametricSites do
      if ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic then
        keys := keys ++ [s!"{k.name}|parametric_always_conflict|{ps.opcode}"]
    for e in k.errors do
      keys := keys ++ [s!"{k.name}|error|{e}"]
  return keys

private def amdCurrentFindingKeys (kernels : Array AmdKernelResult) : List String := Id.run do
  let mut keys : List String := []
  for k in kernels do
    for s in k.sites do
      if s.maxWay > 1 || s.excessWavefronts > 0 then
        keys := keys ++ [s!"{k.name}|bank_conflict|{s.opcode}"]
      if !s.boundsOk then
        keys := keys ++ [s!"{k.name}|bounds_violation|{s.opcode}"]
      if s.uninitRead then
        keys := keys ++ [s!"{k.name}|uninit_read|{s.opcode}"]
      if !s.aligned then
        keys := keys ++ [s!"{k.name}|alignment_trap|{s.opcode}"]
      if s.writeCollision then
        keys := keys ++ [s!"{k.name}|write_race|{s.opcode}"]
    for ps in k.parametricSites do
      if ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic then
        keys := keys ++ [s!"{k.name}|parametric_always_conflict|{ps.opcode}"]
    for e in k.errors do
      keys := keys ++ [s!"{k.name}|error|{e}"]
  return keys

private def parseAmdArchFlag? (s : String) : Option AmdGpuArch :=
  let a := s.toLower
  if a == "cdna4" || a == "gfx950" || a == "mi350" || a == "mi350x" || a == "mi355" || a == "mi355x" then some .cdna4
  else if a == "cdna3" || a == "gfx942" || a == "gfx940" || a == "gfx941" || a == "gfx90a" || a == "mi300" || a == "mi300x" then some .cdna3
  else none

private inductive CliAssume where
  | constVal (name : String) (val : Nat)
  | aligned (name : String) (modBytes : Nat)

private def parseAssumeFlag? (spec : String) : Option CliAssume :=
  match spec.splitOn "=" with
  | [lhsRaw, rhsRaw] =>
      let lhs := lhsRaw.trimAscii.toString
      let rhs := rhsRaw.trimAscii.toString
      match rhs.toNat? with
      | none => none
      | some rv =>
          match lhs.splitOn "%" with
          | [nmRaw] =>
              let nm := nmRaw.trimAscii.toString
              if nm.isEmpty then none else some (.constVal nm rv)
          | [nmRaw, modRaw] =>
              let nm := nmRaw.trimAscii.toString
              let md := modRaw.trimAscii.toString
              if nm.isEmpty || rv != 0 then none
              else match md.toNat? with
                | some m => if m > 0 then some (.aligned nm m) else none
                | none => none
          | _ => none
  | _ => none

private structure AuditOpts where
  filePath       : Option String := none
  archRaw        : Option String := none
  maxSites       : Nat := 256
  jsonMode       : Bool := false
  sarifMode      : Bool := false
  hotOnly        : Bool := false
  firstPartyOnly : Bool := false
  checkGlobal    : Bool := false
  strictMode     : Bool := false
  suggestFix     : Bool := false
  certOut        : Option String := none
  maxCertSites   : Nat := 32
  baselinePath   : Option String := none
  constArgs      : List (String × Nat) := []
  alignedArgs    : List (String × Nat) := []

private def parseAuditOpts (args : List String) (allowPtxFlags : Bool) : Except String AuditOpts := Id.run do
  let mut o : AuditOpts := {}
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--arch" :: v :: tl => o := { o with archRaw := some v }; rest := tl
    | "--assume" :: v :: tl =>
        match parseAssumeFlag? v with
        | some (.constVal nm val) => o := { o with constArgs := o.constArgs ++ [(nm, val)] }; rest := tl
        | some (.aligned nm modB) => o := { o with alignedArgs := o.alignedArgs ++ [(nm, modB)] }; rest := tl
        | none => return .error s!"invalid --assume '{v}' (expected name=val or name%mod=0)"
    | "--json" :: tl => o := { o with jsonMode := true }; rest := tl
    | "--format" :: "sarif" :: tl => o := { o with sarifMode := true }; rest := tl
    | "--format" :: "json" :: tl => o := { o with jsonMode := true }; rest := tl
    | "--format" :: v :: _ => return .error s!"unknown --format '{v}' (expected json|sarif)"
    | "--hot-only" :: tl => o := { o with hotOnly := true }; rest := tl
    | "--first-party-only" :: tl => o := { o with firstPartyOnly := true }; rest := tl
    | "--check-global" :: tl => o := { o with checkGlobal := true }; rest := tl
    | "--strict" :: tl => o := { o with strictMode := true }; rest := tl
    | "--suggest-fix" :: tl => o := { o with suggestFix := true }; rest := tl
    | "--emit-cert" :: v :: tl => o := { o with certOut := some v }; rest := tl
    | "--baseline" :: v :: tl => o := { o with baselinePath := some v }; rest := tl
    | "--max-cert-sites" :: v :: tl =>
        match v.toNat? with
        | some n => o := { o with maxCertSites := n }; rest := tl
        | none => return .error s!"invalid --max-cert-sites '{v}'"
    | "--max-sites" :: v :: tl =>
        if !allowPtxFlags then return .error "unknown flag '--max-sites'"
        match v.toNat? with
        | some n => o := { o with maxSites := n }; rest := tl
        | none => return .error s!"invalid --max-sites '{v}'"
    | "--align-arg" :: v :: tl =>
        if !allowPtxFlags then return .error "unknown flag '--align-arg'"
        match v.splitOn ":" with
        | [nm, alStr] =>
            match alStr.toNat? with
            | some n =>
                if n > 0 then o := { o with alignedArgs := o.alignedArgs ++ [(nm, n)] }; rest := tl
                else return .error s!"invalid --align-arg '{v}' (alignment bytes must be > 0)"
            | none => return .error s!"invalid --align-arg '{v}' (expected name:bytes)"
        | _ => return .error s!"invalid --align-arg '{v}' (expected name:bytes)"
    | [tok] =>
        if tok == "--arch" || tok == "--assume" || tok == "--format" ||
           tok == "--emit-cert" || tok == "--baseline" || tok == "--max-cert-sites" ||
           (allowPtxFlags && (tok == "--max-sites" || tok == "--align-arg")) then
          return .error s!"missing argument for '{tok}'"
        else if tok != "-" && tok.startsWith "-" then
          return .error s!"unknown flag '{tok}'"
        else
          o := { o with filePath := some tok }; rest := []
    | tok :: tl =>
        if tok != "-" && tok.startsWith "-" then return .error s!"unknown flag '{tok}'"
        else o := { o with filePath := some tok }; rest := tl
    | [] => break
  return .ok o

private def readAuditInputSafe (filePath : Option String) : IO (Except String (String × String)) :=
  match filePath with
  | some "-" | none => do
      match ← readStdinSafe with
      | .ok s => return .ok ("<stdin>", s)
      | .error e => return .error e
  | some p => do
      match ← readTextFileSafe p with
      | .ok s => return .ok (p, s)
      | .error e => return .error e

private def preloadBaselineSafe (o : AuditOpts) : IO (Except String (Option (Std.HashSet String))) := do
  if let some bp := o.baselinePath then
    match ← readTextFileSafe bp with
    | .ok txt => return .ok (some (extractBaselineKeysFromJson txt))
    | .error e => return .error s!"--baseline: {e}"
  else
    return .ok none

private def finishAuditExit (o : AuditOpts) (baseKeys? : Option (Std.HashSet String))
    (curKeys : List String) (anyErr : Bool) : IO UInt32 := do
  if let some baseKeys := baseKeys? then
    let newKeys := curKeys.filter (fun key => !baseKeys.contains key)
    if !o.jsonMode && !o.sarifMode then
      IO.println s!"BASELINE_DIFF: new={newKeys.length} total={curKeys.length}"
    return (if newKeys.isEmpty then 0 else 1)
  return (if anyErr then 1 else 0)

private def auditStatusTag (hasErrors : Bool) (shownConf sliced total unmodeled : Nat)
    (paramCount : Nat := 0) (paramAlwaysConf : Nat := 0) : String :=
  if hasErrors then "FAIL"
  else if shownConf > 0 || paramAlwaysConf > 0 then "WARN"
  else if (total > 0 || unmodeled > 0) && sliced == 0 && paramCount == 0 then "UNVERIFIED"
  else if sliced + paramCount < total then "PARTIAL"
  else if paramCount > 0 then "PARAM"
  else "PASS"

private def fmtFixLoc (f? : Option String) (l? : Option Nat) : String :=
  match f?, l? with
  | some f, some l => s!"{f}:{l} "
  | some f, none => s!"{f} "
  | none, some l => s!"line {l} "
  | none, none => ""

private def printGroupedFixes
    (entries : Array (Option String × Option Nat × Nat × String × String)) : IO Unit := do
  let mut order : Array (Option String × Option Nat × String) := #[]
  let mut counts : Std.HashMap (Option String × Option Nat × String) (Nat × Nat × String) := {}
  for (f?, l?, pc, op, fix) in entries do
    let key := (f?, l?, fix)
    match counts[key]? with
    | some (n, firstPc, firstOp) =>
        counts := counts.insert key (n + 1, firstPc, firstOp)
    | none =>
        order := order.push key
        counts := counts.insert key (1, pc, op)
  for key in order do
    let (f?, l?, fix) := key
    let (n, firstPc, firstOp) := counts.getD key (1, 0, "")
    let loc := fmtFixLoc f? l?
    if n == 1 then
      IO.println s!"  FIX {loc}pc={firstPc} ({firstOp}): {fix}"
    else
      IO.println s!"  FIX {loc}(x{n} sites, e.g. pc={firstPc} {firstOp}): {fix}"

private def printDedupSiteSummary
    (entries : Array (String × Option String × Option Nat × String × Nat × Bool × Bool)) : IO Unit := do
  -- (kernelName, sourceFile?, sourceLine?, opcode, maxWay, inLoop, isAtomic)
  if entries.isEmpty then return
  let mut order : Array (Option String × Option Nat × String × Nat × Bool) := #[]
  let mut counts : Std.HashMap (Option String × Option Nat × String × Nat × Bool) (Nat × String × Bool) := {}
  for (kname, f?, l?, op, mw, inLp, isAtom) in entries do
    let key := (f?, l?, op, mw, isAtom)
    match counts[key]? with
    | some (n, firstK, anyHot) =>
        counts := counts.insert key (n + 1, firstK, anyHot || inLp)
    | none =>
        order := order.push key
        counts := counts.insert key (1, kname, inLp)
  if order.size < entries.size then
    IO.println s!"DEDUP_SITES: {order.size} unique conflicting site(s) across {entries.size} total occurrence(s)"
    for key in order do
      let (f?, l?, op, mw, isAtom) := key
      let (n, firstK, anyHot) := counts.getD key (1, "", false)
      let tag := if isAtom then "ATOMIC" else if anyHot then "HOT" else "CONFLICT"
      let loc := fmtFixLoc f? l?
      let extra := if n > 1 then s!" (+{n - 1} other instantiation(s))" else ""
      IO.println s!"  [{tag}] {loc}{op} {mw}-way ({firstK}){extra}"

private def applyStrictAuditErrors (spaceLabel : String) (sitesTotal sitesSliced : Nat)
    (provedBcfParam condOrConfParam unprovedParam : Nat) (extraMsg? : Option String)
    (errs : Array String) : Array String := Id.run do
  let mut out := errs
  let covered := min sitesTotal (sitesSliced + provedBcfParam + condOrConfParam + unprovedParam)
  if sitesTotal > covered then
    out := out.push s!"strict mode: {sitesTotal - covered} of {sitesTotal} {spaceLabel} site(s) could not be sliced/modeled"
  if condOrConfParam > 0 then
    out := out.push s!"strict mode: {condOrConfParam} parametric {spaceLabel} site(s) have unconstrained parameter preconditions (supply --assume or fix layout)"
  if unprovedParam > 0 then
    out := out.push s!"strict mode: {unprovedParam} parametric {spaceLabel} site(s) used bounded sampling (non-periodic op on param — use --emit-cert for BitVec 32 bv_decide proof)"
  if let some msg := extraMsg? then
    out := out.push msg
  return out

private def cmdAuditAmdGpu (args : List String) : IO UInt32 := do
  let o ← match parseAuditOpts args false with
    | .ok o => pure o
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let archOpt ← match o.archRaw with
    | none => pure none
    | some v =>
        match parseAmdArchFlag? v with
        | some a => pure (some a)
        | none => IO.eprintln s!"ERROR: unknown AMD --arch '{v}' (expected cdna3|cdna4|gfx942|gfx950)"; return 2
  let baseKeys? ← match ← preloadBaselineSafe o with
    | .ok bk => pure bk
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let (defaultUri, text) ← match ← readAuditInputSafe o.filePath with
    | .ok pair => pure pair
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let (rawKernels, omittedVendor) := auditAmdAsmTextFiltered text archOpt o.constArgs o.alignedArgs o.firstPartyOnly
  let kernels :=
    if !o.strictMode then rawKernels
    else rawKernels.map fun (k : AmdKernelResult) =>
      let provedBcfParam := (k.parametricSites.filter fun ps => ps.periodicityProved && ps.verdict == .alwaysBcf).size
      let condOrConfParam := (k.parametricSites.filter fun ps => ps.periodicityProved && ps.verdict != .alwaysBcf).size
      let unprovedParam := (k.parametricSites.filter fun ps => !ps.periodicityProved).size
      let extra? := if k.unmodeledLdsOps > 0 then some s!"strict mode: {k.unmodeledLdsOps} unmodeled ds_*/flat_* op(s) could touch LDS" else none
      { k with errors := applyStrictAuditErrors "LDS" k.ldsSitesTotal k.ldsSitesSliced provedBcfParam condOrConfParam unprovedParam extra? k.errors }
  if let some cp := o.certOut then
    let baseCert := emitAmdLeanCert kernels o.maxCertSites
    let finalCert := if o.suggestFix then appendAmdSuggestedFixCerts baseCert kernels o.hotOnly else baseCert
    if let .error e := ← writeFileSafe cp finalCert then
      IO.eprintln s!"ERROR: {e}"; return 2
  if o.sarifMode then
    let mut findings : List SarifFinding := []
    for k in kernels do
      for s in k.sites do
        let uri := s.sourceFile.getD defaultUri
        let ln := s.sourceLine.getD 1
        if !s.boundsOk then
          findings := findings ++ [{ ruleId := "tilecert/bounds-violation", level := "error", message := s!"{k.name}: {s.opcode} LDS out-of-bounds access", uri := uri, line := ln }]
        if s.uninitRead then
          findings := findings ++ [{ ruleId := "tilecert/uninit-read", level := "error", message := s!"{k.name}: {s.opcode} reads uninitialized LDS", uri := uri, line := ln }]
        if !s.aligned then
          findings := findings ++ [{ ruleId := "tilecert/alignment-trap", level := "error", message := s!"{k.name}: {s.opcode} misaligned LDS access", uri := uri, line := ln }]
        if s.writeCollision then
          findings := findings ++ [{ ruleId := "tilecert/write-race", level := "error", message := s!"{k.name}: {s.opcode} concurrent LDS write collision", uri := uri, line := ln }]
        if !s.bankConflictFree && (!o.hotOnly || s.inLoop) then
          let fixSuffix :=
            if o.suggestFix && s.kind != .atomic then
              match suggestAmdFixStr k.arch s.width s.sampleAddrs k.staticLdsBytes with
              | some f => s!" | suggested fix: {f}"
              | none => ""
            else ""
          findings := findings ++ [{ ruleId := "tilecert/bank-conflict", level := "warning", message := s!"{k.name}: {s.opcode} LDS bank conflict (maxWay={s.maxWay}, stalls={s.excessWavefronts}){fixSuffix}", uri := uri, line := ln }]
      for ps in k.parametricSites do
        if ps.verdict != .alwaysBcf then
          let uri := ps.sourceFile.getD defaultUri
          let ln := ps.sourceLine.getD 1
          let lvl := if ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic then "warning" else "note"
          let pArch : ParamArch := match k.arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
          let pW : AccessWidth := match ps.width with
            | .b8 => .b8 | .b16 => .b16 | .b32 => .b32 | .b64 => .b64 | .b96 | .b128 => .b128
          let fixSfx :=
            if o.suggestFix then
              match synthesizeParametricPad pArch pW (max 1 (min 4 ps.alignStep)) with
              | some r => s!" | parametric fix: pad +{r.padBytes}B when stride%{r.periodBytes} ∈ {r.badResidues}"
              | none => ""
            else ""
          findings := findings ++ [{ ruleId := "tilecert/parametric-bank-conflict", level := lvl, message := s!"{k.name}: {ps.opcode} runtime param `{ps.paramName}` ({ps.verdict.toStr}, precondition: {ps.precondition}, worst={ps.worstWay}-way){fixSfx}", uri := uri, line := ln }]
      for e in k.errors do
        findings := findings ++ [{ ruleId := "tilecert/bounds-violation", level := "error", message := s!"{k.name}: {e}", uri := defaultUri, line := 1 }]
      if k.scratchHotOps > 0 then
        findings := findings ++ [{ ruleId := "tilecert/hot-loop-spills", level := "warning", message := s!"{k.name}: {k.scratchHotOps} hot-loop scratch/spill op(s) ({k.scratchLoadOps} loads, {k.scratchStoreOps} stores, {k.scratchBytes}B private segment)", uri := defaultUri, line := 1 }]
      for w in k.warnings do
        let rule? : Option String :=
          if w.startsWith "GLOBAL-DEVEC" then some "tilecert/global-devectorization"
          else if w.startsWith "NUMERIC-SLOWPATH" then some "tilecert/numeric-slowpath"
          else if w.startsWith "ACCIDENTAL-FP64" then some "tilecert/accidental-fp64"
          else if w.startsWith "HOT-INT-DIV" then some "tilecert/hot-int-div"
          else if w.startsWith "FP16-DEVEC" then some "tilecert/fp16-devectorization"
          else none
        if let some rid := rule? then
          findings := findings ++ [{ ruleId := rid, level := "warning", message := s!"{k.name}: {w}", uri := defaultUri, line := 1 }]
    IO.println (emitSarifJson findings)
  else if o.jsonMode then
    let baseJson := auditAmdResultsToJson kernels
    if o.suggestFix then
      let mut fixes : List (String × Nat × String × String) := []
      for k in kernels do
        for s in k.sites do
          if !s.bankConflictFree && s.kind != .atomic && (!o.hotOnly || s.inLoop) then
            if let some f := suggestAmdFixStr k.arch s.width s.sampleAddrs k.staticLdsBytes then
              fixes := fixes ++ [(k.name, s.pc, s.opcode, f)]
      IO.println (injectJsonFixes baseJson fixes)
    else
      IO.println baseJson
  else
    let mut totSites := 0
    let mut totTotal := 0
    let mut totConf := 0
    let mut totHot := 0
    let mut totHotSpills := 0
    let mut totErr := 0
    let mut totGlobalUncoal := 0
    let mut totParamBcf := 0
    let mut totParamCond := 0
    let mut totParamConf := 0
    let mut dedupEntries : Array (String × Option String × Option Nat × String × Nat × Bool × Bool) := #[]
    for k in kernels do
      totSites := totSites + k.ldsSitesSliced
      totTotal := totTotal + k.ldsSitesTotal
      let paramAlwaysConf := (k.parametricSites.filter fun ps => ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic).size
      for ps in k.parametricSites do
        if ps.verdict == .alwaysBcf then totParamBcf := totParamBcf + 1
        else if ps.verdict == .conditionalBcf then totParamCond := totParamCond + 1
        else if ps.verdict == .alwaysConflict then totParamConf := totParamConf + 1
      totConf := totConf + k.ldsSitesConf + paramAlwaysConf
      totHot := totHot + k.ldsSitesHotConf
      totHotSpills := totHotSpills + k.scratchHotOps
      totErr := totErr + k.errors.size
      let shownConf := if o.hotOnly then k.ldsSitesHotConf else k.ldsSitesConf
      let tag := auditStatusTag (!k.errors.isEmpty) shownConf k.ldsSitesSliced k.ldsSitesTotal k.unmodeledLdsOps k.parametricSites.size paramAlwaysConf
      let spillNote :=
        if k.scratchOps > 0 || k.scratchBytes > 0 then
          s!" spills={k.scratchOps} hot_spills={k.scratchHotOps}"
        else ""
      IO.println s!"[{tag}] {k.name} ({amdArchStr k.arch}): lds={k.staticLdsBytes}B mfma={k.mfmaOps} sites={k.ldsSitesSliced}/{k.ldsSitesTotal} bcf={k.ldsSitesBcf} conf={k.ldsSitesConf} hot_conf={k.ldsSitesHotConf} bounds_err={k.ldsBoundsViolations} uninit={k.ldsUninitReads} direct_lds={k.directLdsSitesSliced}/{k.directLdsSitesTotal} masked={k.maskedSites}{spillNote}"
      for s in k.sites do
        if !s.bankConflictFree && (!o.hotOnly || s.inLoop) then
          dedupEntries := dedupEntries.push (k.name, s.sourceFile, s.sourceLine, s.opcode, s.maxWay, s.inLoop, s.kind == .atomic)
      if o.suggestFix then
        let mut fixEntries : Array (Option String × Option Nat × Nat × String × String) := #[]
        for s in k.sites do
          if !s.bankConflictFree && s.kind != .atomic && (!o.hotOnly || s.inLoop) then
            match suggestAmdFixStr k.arch s.width s.sampleAddrs k.staticLdsBytes with
            | some f => fixEntries := fixEntries.push (s.sourceFile, s.sourceLine, s.pc, s.opcode, f)
            | none => pure ()
        printGroupedFixes fixEntries
      if o.checkGlobal then
        for g in k.globalSites do
          if !g.coalesced then
            totGlobalUncoal := totGlobalUncoal + 1
            IO.println s!"  [GLOBAL] pc={g.pc} `{g.opcode}` ({g.accessBytes}B/lane): {g.distinctCacheLines64} cache lines (ideal {g.idealCacheLines64})"
      for ps in k.parametricSites do
        let witStr := match ps.worstWitness with | some wv => s!" (worst={ps.worstWay}-way @ {ps.paramName}={wv})" | none => ""
        let p2Str := match ps.param2Name with | some s => s!",{s}" | none => ""
        IO.println s!"  [PARAM] pc={ps.pc} `{ps.opcode}` param={ps.paramName}{p2Str} verdict={ps.verdict.toStr} [proof={ps.proofMethod}] precondition: {ps.precondition}{witStr}"
        if o.suggestFix && ps.verdict != .alwaysBcf then
          let pArch : ParamArch := match k.arch with | .cdna3 => .cdna3 | .cdna4 => .cdna4
          let pW : AccessWidth := match ps.width with
            | .b8 => .b8 | .b16 => .b16 | .b32 => .b32 | .b64 => .b64 | .b96 | .b128 => .b128
          if let some r := synthesizeParametricPad pArch pW (max 1 (min 4 ps.alignStep)) then
            IO.println s!"    PARAM_FIX: pad +{r.padElems} elems (+{r.padBytes}B) when stride%{r.periodBytes} ∈ {r.badResidues} (run `tilecert optimize-parametric --kind pad --arch {pArch.toName} --width {widthName pW}`)"
      for e in k.errors do
        IO.println s!"  ERROR: {e}"
    if kernels.size > 1 then
      printDedupSiteSummary dedupEntries
    let vendorNote := if omittedVendor > 0 then s!" omitted_vendor={omittedVendor}" else ""
    let globalNote := if o.checkGlobal then s!" global_uncoalesced={totGlobalUncoal}" else ""
    let paramNote :=
      if totParamBcf + totParamCond + totParamConf > 0 then
        s!" param_bcf={totParamBcf} param_cond={totParamCond} param_conf={totParamConf}"
      else ""
    let spillSummary := if totHotSpills > 0 then s!" hot_spills={totHotSpills}" else ""
    IO.println s!"SUMMARY: kernels={kernels.size} sites={totSites}/{totTotal} conf={totConf} hot_conf={totHot} errors={totErr}{spillSummary}{paramNote}{vendorNote}{globalNote}"
    if let some cp := o.certOut then
      IO.println s!"EMITTED_CERT={cp}"
  finishAuditExit o baseKeys? (amdCurrentFindingKeys kernels) (kernels.any (fun k => !k.errors.isEmpty))

private def ptxArchToParamArch (arch : String) : ParamArch :=
  let low := arch.toLower
  if fastHasSub low "100" || fastHasSub low "103" || fastHasSub low "120" || fastHasSub low "121" ||
     fastHasSub low "blackwell" || fastHasSub low "b200" || fastHasSub low "b300" ||
     fastHasSub low "rtx5090" || fastHasSub low "gb10" then .sm100
  else .sm90

private def cmdAuditPtx (args : List String) : IO UInt32 := do
  let o ← match parseAuditOpts args true with
    | .ok o => pure o
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let arch ← match o.archRaw with
    | none => pure "sm_100a"
    | some v =>
        if v.toLower == "auto" then pure "sm_100a"
        else match parseArchOpt v with
          | some _ => pure v
          | none => IO.eprintln s!"ERROR: unknown PTX --arch '{v}' (expected sm_80|sm_86|sm_89|sm_90a|sm_100a|sm_103a|sm_120|sm_120a|sm_121a)"; return 2
  let baseKeys? ← match ← preloadBaselineSafe o with
    | .ok bk => pure bk
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let (defaultUri, text) ← match ← readAuditInputSafe o.filePath with
    | .ok pair => pure pair
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let (rawKernels, omittedVendor) := auditPtxTextFiltered text arch o.maxSites o.alignedArgs o.constArgs o.firstPartyOnly
  let kernels :=
    if !o.strictMode then rawKernels
    else rawKernels.map fun (k : PtxKernelResult) =>
      let provedBcfParam := (k.parametricSites.filter fun ps => ps.periodicityProved && ps.verdict == .alwaysBcf).size
      let condOrConfParam := (k.parametricSites.filter fun ps => ps.periodicityProved && ps.verdict != .alwaysBcf).size
      let unprovedParam := (k.parametricSites.filter fun ps => !ps.periodicityProved).size
      let extra? := if k.unresolvedGenericMemOps > 0 then some s!"strict mode: {k.unresolvedGenericMemOps} unresolved generic ld/st/atom/red op(s) could alias SMEM" else none
      { k with errors := applyStrictAuditErrors "SMEM" k.smemSitesTotal k.smemSitesSliced provedBcfParam condOrConfParam unprovedParam extra? k.errors }
  if let some cp := o.certOut then
    let baseCert := emitPtxLeanCert kernels o.maxCertSites
    let finalCert := if o.suggestFix then appendPtxSuggestedFixCerts baseCert kernels o.hotOnly else baseCert
    if let .error e := ← writeFileSafe cp finalCert then
      IO.eprintln s!"ERROR: {e}"; return 2
  if o.sarifMode then
    let mut findings : List SarifFinding := []
    for k in kernels do
      for s in k.sites do
        let uri := s.sourceFile.getD defaultUri
        let ln := s.sourceLine.getD 1
        if !s.boundsOk then
          findings := findings ++ [{ ruleId := "tilecert/bounds-violation", level := "error", message := s!"{k.name}: {s.opcode} shared-memory out-of-bounds access", uri := uri, line := ln }]
        if s.uninitRead then
          findings := findings ++ [{ ruleId := "tilecert/uninit-read", level := "error", message := s!"{k.name}: {s.opcode} reads uninitialized shared memory", uri := uri, line := ln }]
        if s.misaligned then
          findings := findings ++ [{ ruleId := "tilecert/alignment-trap", level := "error", message := s!"{k.name}: {s.opcode} misaligned shared-memory access", uri := uri, line := ln }]
        if s.writeRace then
          findings := findings ++ [{ ruleId := "tilecert/write-race", level := "error", message := s!"{k.name}: {s.opcode} concurrent shared-memory write race", uri := uri, line := ln }]
        if !s.bankConflictFree && s.impactTier != "likely-ptxas-fused" && (!o.hotOnly || s.inLoop) then
          let fixSuffix :=
            if o.suggestFix then
              match suggestPtxFixStr k.arch s.effectiveWidth s.sampleAddrs with
              | some f => s!" | suggested fix: {f}"
              | none => ""
            else ""
          findings := findings ++ [{ ruleId := "tilecert/bank-conflict", level := "warning", message := s!"{k.name}: {s.opcode} bank conflict (maxWay={s.maxWay}, excess={s.excessWavefronts}){fixSuffix}", uri := uri, line := ln }]
      for ps in k.parametricSites do
        if ps.verdict != .alwaysBcf then
          let uri := ps.sourceFile.getD defaultUri
          let ln := ps.sourceLine.getD 1
          let lvl := if ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic then "warning" else "note"
          let pArch : ParamArch := ptxArchToParamArch k.arch
          let fixSfx :=
            if o.suggestFix then
              match synthesizeParametricPad pArch ps.accessWidth (max 1 (min 4 ps.alignStep)) with
              | some r => s!" | parametric fix: pad +{r.padBytes}B when stride%{r.periodBytes} ∈ {r.badResidues}"
              | none => ""
            else ""
          findings := findings ++ [{ ruleId := "tilecert/parametric-bank-conflict", level := lvl, message := s!"{k.name}: {ps.opcode} runtime param `{ps.paramName}` ({ps.verdict.toStr}, precondition: {ps.precondition}, worst={ps.worstWay}-way){fixSfx}", uri := uri, line := ln }]
      for e in k.errors do
        let rid := if (e.splitOn "TMEM").length > 1 || (e.splitOn "tmem").length > 1 || (e.splitOn "cta_group").length > 1 then "tilecert/tmem-error" else "tilecert/bounds-violation"
        findings := findings ++ [{ ruleId := rid, level := "error", message := s!"{k.name}: {e}", uri := defaultUri, line := 1 }]
      for w in k.warnings do
        let rule? : Option String :=
          if w.startsWith "ACCIDENTAL-FP64" then some "tilecert/accidental-fp64"
          else if w.startsWith "HOT-INT-DIV" then some "tilecert/hot-int-div"
          else if w.startsWith "FP16-DEVEC" then some "tilecert/fp16-devectorization"
          else none
        if let some rid := rule? then
          findings := findings ++ [{ ruleId := rid, level := "warning", message := s!"{k.name}: {w}", uri := defaultUri, line := 1 }]
    IO.println (emitSarifJson findings)
  else if o.jsonMode then
    let baseJson := auditPtxResultsToJson kernels
    if o.suggestFix then
      let mut fixes : List (String × Nat × String × String) := []
      for k in kernels do
        for s in k.sites do
          if !s.bankConflictFree && s.kind != .atomic && s.impactTier != "likely-ptxas-fused" && (!o.hotOnly || s.inLoop) then
            if let some f := suggestPtxFixStr k.arch s.effectiveWidth s.sampleAddrs then
              fixes := fixes ++ [(k.name, s.pc, s.opcode, f)]
      IO.println (injectJsonFixes baseJson fixes)
    else
      IO.println baseJson
  else
    let mut totSites := 0
    let mut totTotal := 0
    let mut totConf := 0
    let mut totHot := 0
    let mut totErr := 0
    let mut totGlobalUncoal := 0
    let mut totParamBcf := 0
    let mut totParamCond := 0
    let mut totParamConf := 0
    let mut dedupEntries : Array (String × Option String × Option Nat × String × Nat × Bool × Bool) := #[]
    for k in kernels do
      totSites := totSites + k.smemSitesSliced
      totTotal := totTotal + k.smemSitesTotal
      let paramAlwaysConf := (k.parametricSites.filter fun ps => ps.verdict == .alwaysConflict && ps.periodicityProved && ps.kind != .atomic).size
      for ps in k.parametricSites do
        if ps.verdict == .alwaysBcf then totParamBcf := totParamBcf + 1
        else if ps.verdict == .conditionalBcf then totParamCond := totParamCond + 1
        else if ps.verdict == .alwaysConflict then totParamConf := totParamConf + 1
      totConf := totConf + k.smemSitesConf + paramAlwaysConf
      totHot := totHot + k.smemSitesHotConf
      totErr := totErr + k.errors.size
      let shownConf := if o.hotOnly then k.smemSitesHotConf else k.smemSitesConf
      let tag := auditStatusTag (!k.errors.isEmpty) shownConf k.smemSitesSliced k.smemSitesTotal 0 k.parametricSites.size paramAlwaysConf
      let fusedNote := if k.ptxasFusedGroups > 0 then s!" ptxas_fused={k.ptxasFusedGroups}" else ""
      IO.println s!"[{tag}] {k.name} ({k.arch}): smem={k.staticSmemBytes}B tma={k.tmaOps} wgmma={k.wgmmaOps}(descs={k.wgmmaDescsChecked}) tcgen05={k.tcgen05MmaOps}(descs={k.ummaDescsChecked}) sites={k.smemSitesSliced}/{k.smemSitesTotal} bcf={k.smemSitesBcf} conf={k.smemSitesConf} hot_conf={k.smemSitesHotConf} atomic_cont={k.smemAtomicContention} bounds_err={k.smemBoundsViolations} uninit={k.smemUninitReads} masked={k.maskedSites} wf={k.totalSmemWavefronts}{fusedNote}"
      for s in k.sites do
        if !s.bankConflictFree && s.impactTier != "likely-ptxas-fused" && (!o.hotOnly || s.inLoop) then
          dedupEntries := dedupEntries.push (k.name, s.sourceFile, s.sourceLine, s.opcode, s.maxWay, s.inLoop, s.kind == .atomic)
      if o.suggestFix then
        let mut fixEntries : Array (Option String × Option Nat × Nat × String × String) := #[]
        for s in k.sites do
          if !s.bankConflictFree && s.kind != .atomic && s.impactTier != "likely-ptxas-fused" && (!o.hotOnly || s.inLoop) then
            match suggestPtxFixStr k.arch s.effectiveWidth s.sampleAddrs with
            | some f => fixEntries := fixEntries.push (s.sourceFile, s.sourceLine, s.pc, s.opcode, f)
            | none => pure ()
        printGroupedFixes fixEntries
      if o.checkGlobal then
        for g in k.globalSites do
          if !g.coalesced then
            totGlobalUncoal := totGlobalUncoal + 1
            let loc := fmtFixLoc g.sourceFile g.sourceLine
            IO.println s!"  [GLOBAL] {loc}pc={g.pc} `{g.opcode}` ({g.accessBytes}B/lane): {g.distinctSectors32} 32B sectors (ideal {g.idealSectors32})"
      for ps in k.parametricSites do
        let loc := fmtFixLoc ps.sourceFile ps.sourceLine
        let witStr := match ps.worstWitness with | some wv => s!" (worst={ps.worstWay}-way @ {ps.paramName}={wv})" | none => ""
        let p2Str := match ps.param2Name with | some s => s!",{s}" | none => ""
        IO.println s!"  [PARAM] {loc}pc={ps.pc} `{ps.opcode}` param={ps.paramName}{p2Str} verdict={ps.verdict.toStr} [proof={ps.proofMethod}] precondition: {ps.precondition}{witStr}"
        if o.suggestFix && ps.verdict != .alwaysBcf then
          let pArch : ParamArch := ptxArchToParamArch k.arch
          if let some r := synthesizeParametricPad pArch ps.accessWidth (max 1 (min 4 ps.alignStep)) then
            IO.println s!"    PARAM_FIX: pad +{r.padElems} elems (+{r.padBytes}B) when stride%{r.periodBytes} ∈ {r.badResidues} (run `tilecert optimize-parametric --kind pad --arch {pArch.toName} --width {widthName ps.accessWidth}`)"
      for e in k.errors do
        IO.println s!"  ERROR: {e}"
    if kernels.size > 1 then
      printDedupSiteSummary dedupEntries
    let vendorNote := if omittedVendor > 0 then s!" omitted_vendor={omittedVendor}" else ""
    let globalNote := if o.checkGlobal then s!" global_uncoalesced={totGlobalUncoal}" else ""
    let paramNote :=
      if totParamBcf + totParamCond + totParamConf > 0 then
        s!" param_bcf={totParamBcf} param_cond={totParamCond} param_conf={totParamConf}"
      else ""
    IO.println s!"SUMMARY: kernels={kernels.size} sites={totSites}/{totTotal} conf={totConf} hot_conf={totHot} errors={totErr}{paramNote}{vendorNote}{globalNote}"
    if let some cp := o.certOut then
      IO.println s!"EMITTED_CERT={cp}"
  finishAuditExit o baseKeys? (ptxCurrentFindingKeys kernels) (kernels.any (fun k => !k.errors.isEmpty))

private def appendSassSuggestedFixCerts (certTxt : String) (kernels : Array SassKernelResult) : String := Id.run do
  let mut items : Array (Nat × String × String × Nat × String × AccessWidth × Array Nat) := #[]
  let mut kIdx := 0
  for k in kernels do
    for s in k.sites do
      if s.resolved && !s.bankConflictFree && s.kind != .atomic && s.sampleAddrs.size == 32 then
        items := items.push (kIdx, k.name, k.arch, s.pc, s.opcode, s.accessWidth, s.sampleAddrs)
    kIdx := kIdx + 1
  appendNvidiaSuggestedFixCerts certTxt "end TileCert.Cert.Sass" "SASS " items

private def sassCurrentFindingKeys (kernels : Array SassKernelResult) (hotOnly : Bool := false) : List String := Id.run do
  let mut keys : List String := []
  for k in kernels do
    for s in k.sites do
      if hotOnly && !s.inLoop then continue
      if s.resolved && (s.maxWay > 1 || s.excessWavefronts > 0) then
        keys := keys ++ [s!"{k.name}|bank_conflict|{s.opcode}"]
      if s.misaligned then
        keys := keys ++ [s!"{k.name}|alignment_trap|{s.opcode}"]
      if s.writeRace then
        keys := keys ++ [s!"{k.name}|write_race|{s.opcode}"]
    for ps in k.parametricSites do
      if hotOnly && !ps.inLoop then continue
      if ps.verdict == .alwaysConflict then
        keys := keys ++ [s!"{k.name}|bank_conflict|{ps.opcode}"]
    for t in k.tmaSites do
      if !t.ok then
        keys := keys ++ [s!"{k.name}|tma_error|{t.opcode}"]
    for d in k.descSites do
      if !d.ok then
        keys := keys ++ [s!"{k.name}|descriptor_error|{d.opcode}"]
    for tm in k.tmemSites do
      if !tm.ok then
        keys := keys ++ [s!"{k.name}|tmem_error|{tm.opcode}"]
  return keys

private def cmdAuditSass (args : List String) : IO UInt32 := do
  let o ← match parseAuditOpts args false with
    | .ok o => pure o
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let archOverride : Option String :=
    match o.archRaw with
    | some v => if v.toLower == "auto" then none else some v
    | none => none
  let baseKeys? ← match ← preloadBaselineSafe o with
    | .ok bk => pure bk
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let (srcName, text) ← match ← readAuditInputSafe o.filePath with
    | .ok pair => pure pair
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let rawKernels := auditSassText text archOverride o.checkGlobal
  let kernels :=
    if o.firstPartyOnly then rawKernels.filter (fun k => !isVendorMangledKernel k.name)
    else rawKernels
  if let some cp := o.certOut then
    let baseCert := emitSassLeanCert kernels o.maxCertSites
    let certTxt := if o.suggestFix then appendSassSuggestedFixCerts baseCert kernels else baseCert
    if let .error e := ← writeFileSafe cp certTxt then
      IO.eprintln s!"ERROR: {e}"; return 2
  let hasErrors := kernels.any fun k =>
    k.errorSites > 0 ||
    (o.strictMode && (k.unresolvedSites > 0 || k.parametricSites.any (fun ps => ps.verdict != .alwaysBcf)))
  if o.sarifMode then
    let mut findings : List SarifFinding := []
    for k in kernels do
      for s in k.sites do
        if o.hotOnly && !s.inLoop then continue
        let fUri := s.sourceFile.getD srcName
        let fLine := s.sourceLine.getD 1
        if s.misaligned then
          findings := findings ++ [{ ruleId := "tilecert/alignment-trap", level := "error", message := s!"{k.name}: SASS {s.opcode} pc=0x{Nat.toDigits 16 s.pc |> String.ofList} misaligned shared-memory access", uri := fUri, line := fLine }]
        if s.writeRace then
          findings := findings ++ [{ ruleId := "tilecert/write-race", level := "error", message := s!"{k.name}: SASS {s.opcode} pc=0x{Nat.toDigits 16 s.pc |> String.ofList} concurrent shared-memory write race", uri := fUri, line := fLine }]
        if s.resolved && !s.bankConflictFree then
          let fixSuffix :=
            if o.suggestFix then
              match suggestPtxFixStr k.arch s.accessWidth s.sampleAddrs with
              | some f => s!" | suggested fix: {f}"
              | none => ""
            else ""
          findings := findings ++ [{ ruleId := "tilecert/bank-conflict", level := "warning", message := s!"{k.name}: SASS {s.opcode} pc=0x{Nat.toDigits 16 s.pc |> String.ofList} bank conflict (maxWay={s.maxWay}, excess={s.excessWavefronts}){fixSuffix}", uri := fUri, line := fLine }]
      for ps in k.parametricSites do
        if o.hotOnly && !ps.inLoop then continue
        let fUri := ps.sourceFile.getD srcName
        let fLine := ps.sourceLine.getD 1
        if ps.verdict == .alwaysConflict then
          findings := findings ++ [{ ruleId := "tilecert/bank-conflict", level := "warning", message := s!"{k.name}: SASS {ps.opcode} pc=0x{Nat.toDigits 16 ps.pc |> String.ofList} unconditional parametric conflict over {ps.paramName} (worstWay={ps.worstWay})", uri := fUri, line := fLine }]
        else if ps.verdict == .conditionalBcf then
          findings := findings ++ [{ ruleId := "tilecert/parametric-precondition", level := "note", message := s!"{k.name}: SASS {ps.opcode} pc=0x{Nat.toDigits 16 ps.pc |> String.ofList} conditional BCF: {ps.precondition} (worstWay={ps.worstWay})", uri := fUri, line := fLine }]
      for t in k.tmaSites do
        if !t.ok then
          let fUri := t.sourceFile.getD srcName
          let fLine := t.sourceLine.getD 1
          let msg := String.intercalate "; " t.errors.toList
          findings := findings ++ [{ ruleId := "tilecert/alignment-trap", level := "error", message := s!"{k.name}: SASS {t.opcode} pc=0x{Nat.toDigits 16 t.pc |> String.ofList} {msg}", uri := fUri, line := fLine }]
      for d in k.descSites do
        if !d.ok then
          let fUri := d.sourceFile.getD srcName
          let fLine := d.sourceLine.getD 1
          let msg := String.intercalate "; " d.errors.toList
          findings := findings ++ [{ ruleId := "tilecert/descriptor-error", level := "error", message := s!"{k.name}: SASS {d.opcode} ({d.regName}) pc=0x{Nat.toDigits 16 d.pc |> String.ofList} {msg}", uri := fUri, line := fLine }]
      for tm in k.tmemSites do
        if !tm.ok then
          let fUri := tm.sourceFile.getD srcName
          let fLine := tm.sourceLine.getD 1
          let msg := String.intercalate "; " tm.errors.toList
          findings := findings ++ [{ ruleId := "tilecert/tmem-error", level := "error", message := s!"{k.name}: SASS {tm.opcode} pc=0x{Nat.toDigits 16 tm.pc |> String.ofList} {msg}", uri := fUri, line := fLine }]
      for w in k.warnings do
        let (ruleId, lvl) :=
          if w.startsWith "GLOBAL-DEVEC" then ("tilecert/global-devectorization", "warning")
          else if w.startsWith "PATTERN-09" then ("tilecert/hot-loop-spills", "warning")
          else if w.startsWith "NUMERIC-SLOWPATH" then ("tilecert/numeric-slowpath", "warning")
          else if w.startsWith "ACCIDENTAL-FP64" then ("tilecert/accidental-fp64", "warning")
          else if w.startsWith "HOT-INT-DIV" then ("tilecert/hot-int-div", "warning")
          else if w.startsWith "FP16-DEVEC" then ("tilecert/fp16-devectorization", "warning")
          else ("tilecert/sass-pattern", "note")
        findings := findings ++ [{ ruleId, level := lvl, message := s!"{k.name}: {w}", uri := srcName, line := 1 }]
    IO.println (emitSarifJson findings)
  else if o.jsonMode then
    let kJsons := kernels.toList.map sassKernelToJson
    IO.println ("{" ++ s!"\"file\":\"{jsonEscape srcName}\",\"kernels\":[{String.intercalate "," kJsons}]" ++ "}")
  else
    let fmtLoc (sf : Option String) (sl : Option Nat) : String :=
      match sf, sl with
      | some f, some l => s!" @ {f}:{l}"
      | some f, none   => s!" @ {f}"
      | _, _           => ""
    for k in kernels do
      let paramConf := k.parametricSites.foldl (fun acc ps => if ps.verdict == .alwaysConflict then acc + 1 else acc) 0
      let tag := if k.errorSites > 0 then "FAIL" else if k.conflictSites + paramConf > 0 || !k.warnings.isEmpty then "WARN" else "PASS"
      let totalSites := k.sites.size + k.parametricSites.size
      let resolvedCnt := (k.sites.size - k.unresolvedSites) + k.parametricSites.size
      let paramSuffix := if k.parametricSites.isEmpty then "" else s!" param={k.parametricSites.size}"
      IO.println s!"[{tag}] {srcName} :: {k.name} ({k.arch}) instrs={k.totalInstrs} sites={resolvedCnt}/{totalSites}{paramSuffix} conflicts={k.conflictSites + paramConf} errors={k.errorSites}"
      let st := k.stats
      IO.println s!"  SASS SMEM: LDS.32={st.lds32} LDS.64={st.lds64} LDS.128={st.lds128} STS.32={st.sts32} STS.64={st.sts64} STS.128={st.sts128} LDSM={st.ldsm} STSM={st.stsm} LDGSTS={st.ldgsts} ATOMS={st.atoms} | SPILLS(LDL/STL)={st.ldlSpills}/{st.stlSpills}"
      for s in k.sites do
        if o.hotOnly && !s.inLoop then continue
        let pcHex := String.ofList (Nat.toDigits 16 s.pc)
        let loc := fmtLoc s.sourceFile s.sourceLine
        if !s.resolved then
          IO.println s!"  [UNRESOLVED] pc=0x{pcHex} {s.opcode} (active={s.activeLanes}){loc}"
        else if s.misaligned || s.writeRace then
          IO.println s!"  [ERR] pc=0x{pcHex} {s.opcode} misaligned={s.misaligned} writeRace={s.writeRace} maxWay={s.maxWay}{loc}"
        else if !s.bankConflictFree then
          let fixSuffix :=
            if o.suggestFix then
              match suggestPtxFixStr k.arch s.accessWidth s.sampleAddrs with
              | some f => s!" -> FIX: {f}"
              | none => ""
            else ""
          IO.println s!"  [CONFLICT] pc=0x{pcHex} {s.opcode} maxWay={s.maxWay} excess={s.excessWavefronts} active={s.activeLanes}{loc}{fixSuffix}"
        else
          IO.println s!"  [BCF] pc=0x{pcHex} {s.opcode} ({reprStr s.accessWidth}, active={s.activeLanes}){loc}"
      for ps in k.parametricSites do
        if o.hotOnly && !ps.inLoop then continue
        let pcHex := String.ofList (Nat.toDigits 16 ps.pc)
        let loc := fmtLoc ps.sourceFile ps.sourceLine
        IO.println s!"  [PARAM:{ps.verdict.toStr}] pc=0x{pcHex} {ps.opcode} ({ps.paramName}, worstWay={ps.worstWay}) {ps.precondition}{loc}"
      for g in k.globalSites do
        let pcHex := String.ofList (Nat.toDigits 16 g.pc)
        let loc := fmtLoc g.sourceFile g.sourceLine
        if g.resolved then
          let gtag := if g.coalesced then "COALESCED" else "UNCOALESCED"
          IO.println s!"  [GLOBAL:{gtag}] pc=0x{pcHex} {g.opcode} sectors={g.distinctSectors}/{g.optimalSectors}{loc}"
      for t in k.tmaSites do
        let pcHex := String.ofList (Nat.toDigits 16 t.pc)
        let loc := fmtLoc t.sourceFile t.sourceLine
        let ttag := if t.ok then "OK" else "ERR"
        let errTxt := if t.errors.isEmpty then "" else " " ++ String.intercalate "; " t.errors.toList
        IO.println s!"  [TMA:{ttag}] pc=0x{pcHex} {t.opcode} ({t.direction}, aligned16={t.aligned16}){errTxt}{loc}"
      for d in k.descSites do
        let pcHex := String.ofList (Nat.toDigits 16 d.pc)
        let loc := fmtLoc d.sourceFile d.sourceLine
        let dtag := if d.ok then d.status.toUpper else "ERR"
        let errTxt := if d.errors.isEmpty then "" else " " ++ String.intercalate "; " d.errors.toList
        IO.println s!"  [DESC:{dtag}] pc=0x{pcHex} {d.opcode} ({d.kind} {d.regName}, swizzle={d.swizzleMode}, sbo={d.sboBytes}){errTxt}{loc}"
      for tm in k.tmemSites do
        let pcHex := String.ofList (Nat.toDigits 16 tm.pc)
        let loc := fmtLoc tm.sourceFile tm.sourceLine
        let tmtag := if tm.ok then "OK" else "ERR"
        let errTxt := if tm.errors.isEmpty then "" else " " ++ String.intercalate "; " tm.errors.toList
        IO.println s!"  [TMEM:{tmtag}] pc=0x{pcHex} {tm.opcode} ({tm.kind}, row={tm.row}, col={tm.col}, cols={tm.cols}, hazard={tm.waitHazard}){errTxt}{loc}"
      for w in k.warnings do
        IO.println s!"  [WARN] {w}"
    if let some cp := o.certOut then
      IO.println s!"EMITTED_CERT={cp}"
  finishAuditExit o baseKeys? (sassCurrentFindingKeys kernels o.hotOnly) hasErrors

private def cmdAuditTtgir (args : List String) : IO UInt32 := do
  let mut filePath : Option String := none
  let mut arch : String := "auto"
  let mut jsonMode := false
  let mut sarifMode := false
  let mut suggestFix := false
  let mut certOut : Option String := none
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--arch" :: v :: tl =>
        if v.toLower != "auto" && (parseTtgirTarget? v).isNone then
          IO.eprintln s!"ERROR: unknown TTGIR --arch '{v}' (expected auto|sm_80|sm_90a|sm_100a|sm_120|gfx942|gfx950)"
          return 2
        arch := v; rest := tl
    | "--json" :: tl => jsonMode := true; rest := tl
    | "--format" :: "sarif" :: tl => sarifMode := true; rest := tl
    | "--format" :: "json" :: tl => jsonMode := true; rest := tl
    | "--format" :: v :: _ => IO.eprintln s!"ERROR: unknown --format '{v}' (expected json|sarif)"; return 2
    | "--suggest-fix" :: tl => suggestFix := true; rest := tl
    | "--emit-cert" :: v :: tl => certOut := some v; rest := tl
    | [tok] =>
        if tok == "--arch" || tok == "--format" || tok == "--emit-cert" then
          IO.eprintln s!"ERROR: missing argument for '{tok}'"; return 2
        else if tok != "-" && tok.startsWith "-" then
          IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
        else
          filePath := some tok; rest := []
    | tok :: tl =>
        if tok != "-" && tok.startsWith "-" then
          IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
        else
          filePath := some tok; rest := tl
    | [] => break
  let (srcName, text) ← match ← readAuditInputSafe filePath with
    | .ok pair => pure pair
    | .error e => IO.eprintln s!"ERROR: {e}"; return 2
  let res := auditTtgirText text arch
  if let some cp := certOut then
    if let .error e := ← writeFileSafe cp (emitTtgirCertLean res srcName) then
      IO.eprintln s!"ERROR: {e}"; return 2
  let ttgirSuggest (s : TtgirSharedAllocSite) : Option String :=
    if !suggestFix || s.bcf then none
    else suggestTtgirGluonFix res.target s
  if sarifMode then
    let mut findings : List SarifFinding := []
    for s in res.sharedAllocs do
      if !s.valid then
        findings := findings ++ [{ ruleId := "tilecert/invalid-swizzle", level := "error", message := s!"{s.kernelName}: invalid shared encoding {s.encName} shape={s.shapePerCTA}", uri := srcName, line := s.lineNo }]
      else if !s.bcf then
        let fixSuffix := match ttgirSuggest s with | some f => s!" | suggested fix: {f}" | none => ""
        findings := findings ++ [{ ruleId := "tilecert/bank-conflict", level := "warning", message := s!"{s.kernelName}: {s.encName} shape={s.shapePerCTA} stall={s.stallMetric}{fixSuffix}", uri := srcName, line := s.lineNo }]
    for t in res.tmemAllocs do
      if !t.valid then
        findings := findings ++ [{ ruleId := "tilecert/tmem-error", level := "error", message := s!"{t.kernelName}: invalid TMEM alloc {t.encName} shape={t.shape} cols={t.requiredCols}", uri := srcName, line := t.lineNo }]
    for e in res.errors do
      let rid := if (e.splitOn "TMEM").length > 1 then "tilecert/tmem-error" else "tilecert/bounds-violation"
      findings := findings ++ [{ ruleId := rid, level := "error", message := e, uri := srcName, line := 1 }]
    IO.println (emitSarifJson findings)
  else if jsonMode then
    let baseJson := ttgirModuleResultToJson res srcName
    if suggestFix then
      let mut fixes : List (String × Nat × String × String) := []
      for s in res.sharedAllocs do
        if let some f := ttgirSuggest s then
          fixes := fixes ++ [(s.kernelName, s.lineNo, s.encName, f)]
      IO.println (injectJsonFixes baseJson fixes)
    else
      IO.println baseJson
  else
    let tag := if !res.errors.isEmpty then "FAIL" else if !res.warnings.isEmpty then "WARN" else "PASS"
    IO.println s!"[{tag}] {srcName} ({res.arch}): kernels={res.kernels.size} shared_allocs={res.sharedAllocs.size} tmem_allocs={res.tmemAllocs.size} smem={res.totalSmemBytes}B tmem_cols={res.totalTmemCols} errors={res.errors.size} warnings={res.warnings.size}"
    for s in res.sharedAllocs do
      let stag := if !s.valid then "ERR" else if !s.bcf then "CONF" else "BCF"
      IO.println s!"  [{stag}] line {s.lineNo} ({s.kernelName}): {s.encName} shapePerCTA={s.shapePerCTA} bytes={s.totalBytes}B stall={s.stallMetric}"
      if let some f := ttgirSuggest s then
        IO.println s!"    FIX: {f}"
    for t in res.tmemAllocs do
      let ttag := if t.valid then "OK" else "ERR"
      IO.println s!"  [TMEM:{ttag}] line {t.lineNo} ({t.kernelName}): {t.encName} shape={t.shape} blockM={t.enc.blockM} blockN={t.enc.blockN} colStride={t.enc.colStride} twoCTAs={t.enc.twoCTAs} cols={t.requiredCols}"
    for e in res.errors do
      IO.println s!"  ERROR: {e}"
    for w in res.warnings do
      IO.println s!"  WARN: {w}"
    if let some cp := certOut then
      IO.println s!"EMITTED_CERT={cp}"
  return (if res.errors.isEmpty then 0 else 1)

private def parseParamArchOpt (s : String) : Option ParamArch :=
  match s.toLower with
  | "sm80" | "sm_80" | "sm86" | "sm_86" | "sm89" | "sm_89"
  | "sm90" | "sm90a" | "sm_90" | "sm_90a" | "h100" | "h200" | "hopper" => some .sm90
  | "sm100" | "sm100a" | "sm_100" | "sm_100a" | "sm103" | "sm_103a" | "sm120" | "b200" | "blackwell" => some .sm100
  | "cdna3" | "gfx942" | "mi300" | "mi300x" => some .cdna3
  | "cdna4" | "gfx950" | "mi350" | "mi355" => some .cdna4
  | "cdna34" | "cdna3and4" | "cdna3+4" | "cdna" => some .cdna3And4
  | _ => none

private def paramFailReasonName : ParamFailureKind → String
  | .nonBijectiveSwizzle => "non_bijective_swizzle"
  | .vectorAlignmentBroken => "vector_alignment_broken"
  | .bufferSpanMismatch => "buffer_span_mismatch"
  | .loadBankConflict w => s!"load_bank_conflict_{w}_way"
  | .storeBankConflict w => s!"store_bank_conflict_{w}_way"

private def parseJsonIntAfter (chunk key : String) : Option Int :=
  match chunk.splitOn ("\"" ++ key ++ "\":") with
  | _ :: rest :: _ =>
      let trimmed := rest.trimAsciiStart.toString
      let chars := trimmed.toList
      match chars with
      | '-' :: ds =>
          let numStr := String.ofList (ds.takeWhile Char.isDigit)
          numStr.toNat?.map fun n => -(Int.ofNat n)
      | _ =>
          let numStr := String.ofList (chars.takeWhile Char.isDigit)
          numStr.toNat?.map Int.ofNat
  | _ => none

private def parseJsonStrAfter (chunk key : String) : Option String :=
  match chunk.splitOn ("\"" ++ key ++ "\":") with
  | _ :: rest :: _ =>
      let trimmed := rest.trimAsciiStart.toString
      if trimmed.startsWith "\"" then
        let inner := (trimmed.drop 1).toString
        match inner.splitOn "\"" with
        | h :: _ => some h
        | [] => none
      else none
  | _ => none

/-- Parse a user-supplied JSON parameter grid file (either `[{...}, ...]` or
    `{"arch": "sm90", "width": "b128", "points": [{...}, ...]}`) into `(arch?, width?, points)`. -/
private def parseParamGridJson (txt : String) (defaultPat : ParamAccessPattern) :
    Except String (Option ParamArch × Option AccessWidth × List ParamSwizzlePoint) := do
  let arch? := (parseJsonStrAfter txt "arch").bind parseParamArchOpt
  let width? := (parseJsonStrAfter txt "width").bind parseWidthOpt
  let body :=
    match txt.splitOn "\"points\"" with
    | _ :: rest :: _ => rest
    | _ => txt
  -- Extract `{ ... }` object blocks
  let rawObjs := (body.splitOn "{").drop 1
  let mut pts : List ParamSwizzlePoint := []
  for raw in rawObjs do
    let obj := match raw.splitOn "}" with | h :: _ => h | [] => raw
    let b? := parseJsonNatAfter obj "B"
    let m? := parseJsonNatAfter obj "M"
    let s? := parseJsonIntAfter obj "S"
    let rowB? := parseJsonNatAfter obj "row_bytes"
    match b?, m?, s?, rowB? with
    | some b, some m, some s, some rowB =>
        let sw : Swizzle := { B := b, M := m, S := s }
        let vecB := (parseJsonNatAfter obj "vec_bytes").getD (1 <<< m)
        let paramN := (parseJsonNatAfter obj "param_n").getD rowB
        let paramSub := (parseJsonNatAfter obj "param_sub").getD 0
        let defBuf :=
          let rawBuf := max (rowB * 32) sw.spanSize
          ((rawBuf + sw.spanSize - 1) / sw.spanSize) * sw.spanSize
        let bufB := (parseJsonNatAfter obj "buf_bytes").getD defBuf
        let pat := ((parseJsonStrAfter obj "access_pattern").bind ParamAccessPattern.ofString?).getD defaultPat
        pts := pts ++ [{
          paramN := paramN, paramSub := paramSub, swizzle := sw,
          vecBytes := vecB, rowBytes := rowB, bufBytes := bufB, accessPattern := pat
        }]
    | _, _, _, _ => pure ()
  if pts.isEmpty then
    .error "no valid swizzle grid points found (each point requires B, M, S, row_bytes)"
  else
    .ok (arch?, width?, pts)

private def cmdCheckParametric (args : List String) : IO UInt32 := do
  let mut preset? : Option String := none
  let mut swizzleGrid := false
  let mut gridFile? : Option String := none
  let mut strideParam? : Option String := none
  let mut arch : ParamArch := .sm90
  let mut width : AccessWidth := .b128
  let mut accessPat : ParamAccessPattern := .col
  let mut bCap : Nat := 3
  let mut mBase : Nat := 4
  let mut sMin : Nat := 3
  let mut minLogRow : Nat := 7
  let mut maxLogRow : Nat := 11
  let mut elemBytes : Nat := 1
  let mut alignOverride? : Option Nat := none
  let mut jsonMode := false
  let mut certOut? : Option String := none
  let mut thmName : String := "tilecert_param"
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--preset" :: v :: tl => preset? := some v; rest := tl
    | "--swizzle-grid" :: tl => swizzleGrid := true; rest := tl
    | "--grid-file" :: v :: tl => gridFile? := some v; rest := tl
    | "--stride-param" :: v :: tl => strideParam? := some v; rest := tl
    | "--arch" :: v :: tl =>
        match parseParamArchOpt v with
        | some a => arch := a; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --arch '{v}'"; return 2
    | "--width" :: v :: tl =>
        match parseWidthOpt v with
        | some w => width := w; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --width '{v}'"; return 2
    | "--access-pattern" :: v :: tl =>
        match ParamAccessPattern.ofString? v with
        | some p => accessPat := p; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --access-pattern '{v}' (expected col|ldmatrix|transpose)"; return 2
    | "--b-cap" :: v :: tl =>
        match v.toNat? with | some n => bCap := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --b-cap '{v}'"; return 2
    | "--m-base" :: v :: tl =>
        match v.toNat? with | some n => mBase := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --m-base '{v}'"; return 2
    | "--s-min" :: v :: tl =>
        match v.toNat? with | some n => sMin := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --s-min '{v}'"; return 2
    | "--min-log-row" :: v :: tl =>
        match v.toNat? with | some n => minLogRow := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --min-log-row '{v}'"; return 2
    | "--max-log-row" :: v :: tl =>
        match v.toNat? with | some n => maxLogRow := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --max-log-row '{v}'"; return 2
    | "--elem-bytes" :: v :: tl =>
        match v.toNat? with | some n => elemBytes := max 1 n; rest := tl | none => IO.eprintln s!"ERROR: invalid --elem-bytes '{v}'"; return 2
    | "--align" :: v :: tl =>
        match v.toNat? with | some n => alignOverride? := some (max 1 n); rest := tl | none => IO.eprintln s!"ERROR: invalid --align '{v}'"; return 2
    | "--name" :: v :: tl => thmName := sanitizeIdent v "tilecert_param"; rest := tl
    | "--emit-cert" :: v :: tl | "--out-lean" :: v :: tl => certOut? := some v; rest := tl
    | "--json" :: tl => jsonMode := true; rest := tl
    | "--help" :: _ | "-h" :: _ =>
        IO.println "Usage: tilecert-lean check-parametric [--preset quack-uncapped|quack-capped | --swizzle-grid ... | --grid-file F.json | --stride-param <name> ...] [--arch sm90|sm100|cdna3|cdna4|cdna3And4] [--width b32|b64|b128] [--access-pattern col|ldmatrix|transpose] [--json] [--emit-cert F]"
        return 0
    | [tok] =>
        if tok == "--preset" || tok == "--grid-file" || tok == "--stride-param" ||
           tok == "--arch" || tok == "--width" || tok == "--access-pattern" ||
           tok == "--b-cap" || tok == "--m-base" || tok == "--s-min" ||
           tok == "--min-log-row" || tok == "--max-log-row" || tok == "--elem-bytes" ||
           tok == "--align" || tok == "--name" || tok == "--emit-cert" || tok == "--out-lean" then
          IO.eprintln s!"ERROR: missing argument for '{tok}'"; return 2
        else
          IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
    | tok :: _ => IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
    | [] => break

  if let some pName := strideParam? then
    let alignReq := max 1 width.bytesPerAccess
    let step := match alignOverride? with
      | some s => s
      | none =>
          (([1, 2, 4, 8, 16] : List Nat).find? (fun s => (s * elemBytes) % alignReq == 0)).getD alignReq
    let analysis : SymbolicParamAnalysis :=
      match arch with
      | .sm90 | .sm100 =>
          analyzeNvidiaSymbolicParam pName .load width fullWarpMask32
            (fun pVal l => l.val * (pVal * elemBytes)) step
      | .cdna3 =>
          let aw := accessWidthToAmd width
          analyzeAmdSymbolicParam pName .cdna3 .load aw fullWaveMask64
            (fun pVal l => l.val * (pVal * elemBytes)) step
      | .cdna4 | .cdna3And4 =>
          let aw := accessWidthToAmd width
          analyzeAmdSymbolicParam pName .cdna4 .load aw fullWaveMask64
            (fun pVal l => l.val * (pVal * elemBytes)) step
    if jsonMode then
      IO.println ("{" ++ String.intercalate "," [
        "\"mode\":\"stride_param\"",
        s!"\"arch\":{jsonStr arch.toName}",
        s!"\"width\":{jsonStr (widthName width)}",
        s!"\"param_name\":{jsonStr analysis.paramName}",
        s!"\"elem_bytes\":{elemBytes}",
        s!"\"modulus\":{analysis.modulus}",
        s!"\"align_step\":{analysis.alignStep}",
        s!"\"verdict\":{jsonStr analysis.verdict.toStr}",
        s!"\"precondition\":{jsonStr analysis.precondition}",
        s!"\"good_residues\":{jsonNatList analysis.goodResidues}",
        s!"\"bad_residues\":{jsonNatList analysis.badResidues}",
        s!"\"worst_way\":{analysis.worstWay}",
        s!"\"worst_witness\":{jsonOptNat analysis.worstWitness}"
      ] ++ "}")
    else
      IO.println s!"MODE=stride_param ARCH={arch.toName} WIDTH={widthName width} PARAM={analysis.paramName}"
      IO.println s!"VERDICT={analysis.verdict.toStr}"
      IO.println s!"PRECONDITION={analysis.precondition}"
      IO.println s!"MODULUS={analysis.modulus} STEP={analysis.alignStep} GOOD={analysis.goodResidues.length} BAD={analysis.badResidues.length}"
      if let some wv := analysis.worstWitness then
        IO.println s!"WORST_WITNESS={analysis.paramName}={wv} ({analysis.worstWay}-way)"
    return (if analysis.verdict == .alwaysConflict then 1 else 0)

  let mut gridArch := arch
  let mut gridW := width
  let mut gridPts : List ParamSwizzlePoint := []
  let mut ruleOpt? : Option ParamSwizzleRule := none
  if let some gf := gridFile? then
    let txt ← match ← readTextFileSafe gf with
      | .ok s => pure s
      | .error e => IO.eprintln s!"ERROR: {e}"; return 2
    match parseParamGridJson txt accessPat with
    | .error e => IO.eprintln s!"ERROR: {gf}: {e}"; return 2
    | .ok (fa?, fw?, fpts) =>
        if let some fa := fa? then gridArch := fa
        if let some fw := fw? then gridW := fw
        gridPts := fpts
  else
    match preset? with
    | some "quack-uncapped" =>
        gridArch := .sm90; gridW := .b128; gridPts := quackHadamardGrid false
    | some "quack-capped" =>
        gridArch := .sm90; gridW := .b128; gridPts := quackHadamardGrid true
    | some p =>
        IO.eprintln s!"ERROR: unknown --preset '{p}' (expected quack-uncapped|quack-capped)"
        return 2
    | none =>
        if !swizzleGrid then
          IO.eprintln "ERROR: check-parametric requires --preset <quack-uncapped|quack-capped>, --swizzle-grid, --grid-file <F.json>, or --stride-param <name>"
          return 2
        if minLogRow > maxLogRow then
          IO.eprintln s!"ERROR: --min-log-row ({minLogRow}) must be <= --max-log-row ({maxLogRow})"
          return 2
        if maxLogRow > 32 || bCap > 32 || mBase > 32 || sMin > 32 then
          IO.eprintln s!"ERROR: swizzle-grid parameters out of range (max 32 for b-cap/m-base/s-min/max-log-row)"
          return 2
        let r : ParamSwizzleRule := {
          arch := arch, width := width, vecBytes := width.bytesPerAccess,
          mBase := mBase, bCap := bCap, sMin := sMin,
          minLogRowB := minLogRow, maxLogRowB := maxLogRow,
          verifiedPts := maxLogRow - minLogRow + 1,
          accessPattern := accessPat
        }
        gridArch := arch; gridW := width; gridPts := r.instantiateGrid; ruleOpt? := some r

  let res := checkParamSwizzleGrid gridArch gridW gridPts
  match res with
  | .verified n =>
      if let some cp := certOut? then
        let certStr ← match ruleOpt? with
          | some r => pure (emitParametricSwizzleLeanCert thmName { r with verifiedPts := n })
          | none =>
              if gridFile?.isSome then
                let archCtor := "." ++ gridArch.toName
                let wCtor := "." ++ widthName gridW
                let ptStrs := gridPts.map fun pt =>
                  let pc := "." ++ pt.accessPattern.toStr
                  "  { paramN := " ++ toString pt.paramN ++ ", paramSub := " ++ toString pt.paramSub ++
                  ", swizzle := { B := " ++ toString pt.swizzle.B ++ ", M := " ++ toString pt.swizzle.M ++
                  ", S := " ++ toString pt.swizzle.S ++ " }, vecBytes := " ++ toString pt.vecBytes ++
                  ", rowBytes := " ++ toString pt.rowBytes ++ ", bufBytes := " ++ toString pt.bufBytes ++
                  ", accessPattern := " ++ pc ++ " }"
                pure (String.intercalate "\n" ([
                  "/- Auto-generated by TileCert Parametric Grid-File Verifier (kernel-checked, zero sorry). -/",
                  "import TileCert.Hardware.Parametric",
                  "",
                  "open TileCert TileCert.Hardware",
                  "",
                  s!"def {thmName}_grid : List ParamSwizzlePoint := ["
                ] ++ [String.intercalate ",\n" ptStrs] ++ [
                  "]",
                  "",
                  "set_option maxRecDepth 65536 in",
                  s!"theorem {thmName}_grid_valid :",
                  s!"    ∀ pt ∈ {thmName}_grid, ParamSwizzlePointValid {archCtor} {wCtor} pt :=",
                  s!"  checkParamSwizzleGrid_sound {archCtor} {wCtor} {thmName}_grid {n} (by decide)",
                  ""
                ]))
              else
                let isCapped := preset? == some "quack-capped"
                pure (String.intercalate "\n" [
                  "/- Auto-generated by TileCert Parametric Swizzle Grid Verifier (kernel-checked, zero sorry). -/",
                  "import TileCert.Hardware.Parametric",
                  "",
                  "open TileCert.Hardware",
                  "",
                  "set_option maxRecDepth 65536 in",
                  s!"theorem {thmName}_quack_grid_valid :",
                  s!"    ∀ pt ∈ quackHadamardGrid {isCapped}, ParamSwizzlePointValid .sm90 .b128 pt :=",
                  s!"  checkParamSwizzleGrid_sound .sm90 .b128 (quackHadamardGrid {isCapped}) {n} (by decide)",
                  ""
                ])
        if let .error e := ← writeFileSafe cp certStr then
          IO.eprintln s!"ERROR: {e}"; return 2
      if jsonMode then
        IO.println ("{" ++ String.intercalate "," [
          "\"mode\":\"swizzle_grid\"",
          s!"\"arch\":{jsonStr gridArch.toName}",
          s!"\"width\":{jsonStr (widthName gridW)}",
          "\"verified\":true",
          s!"\"points_checked\":{n}",
          "\"counterexample\":null"
        ] ++ "}")
      else
        IO.println s!"[VERIFIED] {gridArch.toName} {widthName gridW}: all {n} parametric grid points verified (bijective, alignment-safe, 0-conflict RD+WR)"
        if let some cp := certOut? then IO.println s!"EMITTED_CERT={cp}"
      return 0
  | .counterexample _ cex =>
      let pt := cex.point
      let swStr := s!"Swizzle<{pt.swizzle.B},{pt.swizzle.M},{pt.swizzle.S}>"
      let rStr := paramFailReasonName cex.reason
      if jsonMode then
        let ceJson := "{" ++ String.intercalate "," [
          s!"\"param_n\":{pt.paramN}",
          s!"\"param_sub\":{pt.paramSub}",
          s!"\"swizzle\":{jsonStr swStr}",
          s!"\"row_bytes\":{pt.rowBytes}",
          s!"\"reason\":{jsonStr rStr}"
        ] ++ "}"
        IO.println ("{" ++ String.intercalate "," [
          "\"mode\":\"swizzle_grid\"",
          s!"\"arch\":{jsonStr gridArch.toName}",
          s!"\"width\":{jsonStr (widthName gridW)}",
          "\"verified\":false",
          s!"\"points_checked\":{gridPts.length}",
          s!"\"counterexample\":{ceJson}"
        ] ++ "}")
      else
        IO.println s!"[COUNTEREXAMPLE] {gridArch.toName} {widthName gridW}: failed at param_n={pt.paramN} (sub={pt.paramSub}, {swStr}, row={pt.rowBytes}B): {rStr}"
      return 1

private def cmdOptimizeParametric (args : List String) : IO UInt32 := do
  let mut kind : String := "pad"
  let mut arch : ParamArch := .sm90
  let mut width : AccessWidth := .b128
  let mut accessPat : ParamAccessPattern := .col
  let mut elemBytes : Nat := 4
  let mut minLogRow : Nat := 7
  let mut maxLogRow : Nat := 11
  let mut name : String := "tilecert_param"
  let mut certOut? : Option String := none
  let mut hppOut? : Option String := none
  let mut jsonMode := false
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--kind" :: v :: tl => kind := v.toLower; rest := tl
    | "--arch" :: v :: tl =>
        match parseParamArchOpt v with
        | some a => arch := a; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --arch '{v}'"; return 2
    | "--width" :: v :: tl =>
        match parseWidthOpt v with
        | some w => width := w; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --width '{v}'"; return 2
    | "--access-pattern" :: v :: tl =>
        match ParamAccessPattern.ofString? v with
        | some p => accessPat := p; rest := tl
        | none => IO.eprintln s!"ERROR: unknown --access-pattern '{v}' (expected col|ldmatrix|transpose)"; return 2
    | "--elem-bytes" :: v :: tl =>
        match v.toNat? with | some n => elemBytes := max 1 n; rest := tl | none => IO.eprintln s!"ERROR: invalid --elem-bytes '{v}'"; return 2
    | "--min-log-row" :: v :: tl =>
        match v.toNat? with | some n => minLogRow := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --min-log-row '{v}'"; return 2
    | "--max-log-row" :: v :: tl =>
        match v.toNat? with | some n => maxLogRow := n; rest := tl | none => IO.eprintln s!"ERROR: invalid --max-log-row '{v}'"; return 2
    | "--name" :: v :: tl => name := sanitizeIdent v "tilecert_param"; rest := tl
    | "--emit-cert" :: v :: tl | "--out-lean" :: v :: tl => certOut? := some v; rest := tl
    | "--out-hpp" :: v :: tl => hppOut? := some v; rest := tl
    | "--json" :: tl => jsonMode := true; rest := tl
    | "--help" :: _ | "-h" :: _ =>
        IO.println "Usage: tilecert-lean optimize-parametric --kind <pad|swizzle|gf2> [--arch sm90|sm100|cdna3|cdna4|cdna3And4] [--width b32|b64|b128] [--access-pattern col|ldmatrix|transpose] [--elem-bytes E] [--min-log-row L0] [--max-log-row L1] [--name N] [--emit-cert F] [--out-hpp F] [--json]"
        return 0
    | [tok] =>
        if tok == "--kind" || tok == "--arch" || tok == "--width" || tok == "--access-pattern" ||
           tok == "--elem-bytes" || tok == "--min-log-row" || tok == "--max-log-row" ||
           tok == "--name" || tok == "--emit-cert" || tok == "--out-lean" || tok == "--out-hpp" then
          IO.eprintln s!"ERROR: missing argument for '{tok}'"; return 2
        else
          IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
    | tok :: _ => IO.eprintln s!"ERROR: unknown flag '{tok}'"; return 2
    | [] => break

  if (kind == "swizzle" || kind == "gf2") && (minLogRow > maxLogRow || maxLogRow > 32) then
    IO.eprintln s!"ERROR: invalid log-row bounds ({minLogRow}..{maxLogRow}; require min <= max <= 32)"
    return 2

  match kind with
  | "pad" =>
      match synthesizeParametricPad arch width elemBytes with
      | none =>
          if jsonMode then
            IO.println ("{\"kind\":\"pad\",\"arch\":" ++ jsonStr arch.toName ++ ",\"synthesized\":false}")
          else
            IO.println s!"[UNSOLVED] no universal vector-aligned padding rule found for {arch.toName} {widthName width} elemBytes={elemBytes}"
          return 1
      | some rule =>
          if let some cp := certOut? then
            if let .error e := ← writeFileSafe cp (emitParametricPadLeanCert name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if let some hp := hppOut? then
            if let .error e := ← writeFileSafe hp (emitParametricPadCpp name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if jsonMode then
            IO.println ("{" ++ String.intercalate "," [
              "\"kind\":\"pad\"",
              s!"\"arch\":{jsonStr arch.toName}",
              s!"\"width\":{jsonStr (widthName width)}",
              "\"synthesized\":true",
              s!"\"elem_bytes\":{rule.elemBytes}",
              s!"\"period_bytes\":{rule.periodBytes}",
              s!"\"pad_elems\":{rule.padElems}",
              s!"\"pad_bytes\":{rule.padBytes}",
              s!"\"bad_residues\":{jsonNatList rule.badResidues}",
              s!"\"all_clean\":{rule.allClean}"
            ] ++ "}")
          else
            IO.println s!"[SYNTHESIZED] parametric padding for {arch.toName} {widthName width} (elemBytes={rule.elemBytes}): +{rule.padElems} elems (+{rule.padBytes}B) when (cols*{rule.elemBytes})%{rule.periodBytes} ∈ {rule.badResidues}"
            if let some cp := certOut? then IO.println s!"EMITTED_CERT={cp}"
            if let some hp := hppOut? then IO.println s!"EMITTED_HPP={hp}"
          return 0
  | "swizzle" =>
      match synthesizeParametricSwizzle arch width minLogRow maxLogRow accessPat with
      | none =>
          if jsonMode then
            IO.println ("{\"kind\":\"swizzle\",\"arch\":" ++ jsonStr arch.toName ++ ",\"synthesized\":false}")
          else
            IO.println s!"[UNSOLVED] no parametric swizzle family found for {arch.toName} {widthName width} ({accessPat.toStr}) logRow={minLogRow}..{maxLogRow}"
          return 1
      | some rule =>
          if let some cp := certOut? then
            if let .error e := ← writeFileSafe cp (emitParametricSwizzleLeanCert name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if let some hp := hppOut? then
            if let .error e := ← writeFileSafe hp (emitParametricSwizzleCpp name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if jsonMode then
            IO.println ("{" ++ String.intercalate "," [
              "\"kind\":\"swizzle\"",
              s!"\"arch\":{jsonStr arch.toName}",
              s!"\"width\":{jsonStr (widthName width)}",
              s!"\"access_pattern\":{jsonStr rule.accessPattern.toStr}",
              "\"synthesized\":true",
              s!"\"b_cap\":{rule.bCap}",
              s!"\"m_base\":{rule.mBase}",
              s!"\"s_min\":{rule.sMin}",
              s!"\"min_log_row_bytes\":{rule.minLogRowB}",
              s!"\"max_log_row_bytes\":{rule.maxLogRowB}",
              s!"\"verified_points\":{rule.verifiedPts}"
            ] ++ "}")
          else
            IO.println s!"[SYNTHESIZED] parametric swizzle for {arch.toName} {widthName width} ({rule.accessPattern.toStr}): Swizzle<{rule.bCap},{rule.mBase},max({rule.sMin},logRowB-{rule.mBase})> verified across {rule.verifiedPts} row widths (2^{rule.minLogRowB}..2^{rule.maxLogRowB}B)"
            if let some cp := certOut? then IO.println s!"EMITTED_CERT={cp}"
            if let some hp := hppOut? then IO.println s!"EMITTED_HPP={hp}"
          return 0
  | "gf2" =>
      match synthesizeParametricGf2 arch width minLogRow maxLogRow accessPat with
      | none =>
          if jsonMode then
            IO.println ("{\"kind\":\"gf2\",\"arch\":" ++ jsonStr arch.toName ++ ",\"synthesized\":false}")
          else
            IO.println s!"[UNSOLVED] no parametric GF(2) XOR family found for {arch.toName} {widthName width} ({accessPat.toStr}) logRow={minLogRow}..{maxLogRow}"
          return 1
      | some rule =>
          if let some cp := certOut? then
            if let .error e := ← writeFileSafe cp (emitParametricGf2LeanCert name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if let some hp := hppOut? then
            if let .error e := ← writeFileSafe hp (emitParametricGf2Cpp name rule) then
              IO.eprintln s!"ERROR: {e}"; return 2
          if jsonMode then
            IO.println ("{" ++ String.intercalate "," [
              "\"kind\":\"gf2\"",
              s!"\"arch\":{jsonStr arch.toName}",
              s!"\"width\":{jsonStr (widthName width)}",
              s!"\"access_pattern\":{jsonStr rule.accessPattern.toStr}",
              "\"synthesized\":true",
              s!"\"vec_shift\":{rule.vecShift}",
              s!"\"mask1\":{rule.mask1}",
              s!"\"shift2\":{rule.shift2}",
              s!"\"mask2\":{rule.mask2}",
              s!"\"out_shift\":{rule.outShift}",
              s!"\"min_log_row_bytes\":{rule.minLogRowB}",
              s!"\"max_log_row_bytes\":{rule.maxLogRowB}",
              s!"\"verified_points\":{rule.verifiedPts}"
            ] ++ "}")
          else
            IO.println s!"[SYNTHESIZED] parametric GF(2) XOR for {arch.toName} {widthName width} ({rule.accessPattern.toStr}): mask1={rule.mask1} shift2={rule.shift2} mask2={rule.mask2} verified across {rule.verifiedPts} row widths (2^{rule.minLogRowB}..2^{rule.maxLogRowB}B)"
            if let some cp := certOut? then IO.println s!"EMITTED_CERT={cp}"
            if let some hp := hppOut? then IO.println s!"EMITTED_HPP={hp}"
          return 0
  | other =>
      IO.eprintln s!"ERROR: unknown --kind '{other}' (expected pad|swizzle|gf2)"
      return 2

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--version"] | ["-V"] => IO.println s!"tilecert-lean {tilecertVersion}"; return 0
  | ["--help"] | ["-h"] | [] => printUsage; return 0
  | "check-parametric" :: rest      => cmdCheckParametric rest
  | "optimize-parametric" :: rest   => cmdOptimizeParametric rest
  | cmd :: rest =>
      if rest.any (fun a => a == "--help" || a == "-h") then
        printUsage; return 0
      match cmd with
      | "parse"          => cmdParse rest
      | "check"          => cmdCheck rest
      | "scan"           => cmdScan rest
      | "export"         => cmdExport rest
      | "optimize"       => cmdOptimize rest
      | "check-2d"       => cmdCheck2D rest
      | "check-tma"      => cmdCheckTma rest
      | "check-ptx-expr" => cmdCheckPtxExpr rest
      | "check-sf"       => cmdCheckSf rest
      | "audit-amdgpu"   => cmdAuditAmdGpu rest
      | "audit-ptx"      => cmdAuditPtx rest
      | "audit-sass"     => cmdAuditSass rest
      | "audit-ttgir"    => cmdAuditTtgir rest
      | _ =>
          IO.eprintln s!"ERROR: unknown subcommand '{cmd}'"
          printUsage
          return 2

-- ci cache verification probe
