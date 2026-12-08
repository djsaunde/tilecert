import TileCert.Core
import TileCert.Swizzle
import TileCert.F2
import TileCert.F2Algebra
import TileCert.Hardware.BankModel
import TileCert.Hardware.CoalesceModel
import TileCert.Hardware.DescriptorModel
import TileCert.Hardware.BlockScaledModel
import TileCert.Hardware.AmdLdsModel
import TileCert.Hardware.LinearLayout
import TileCert.Isa.Ttgir

/-!
  CLI Oracle Bridge (`tilecert-oracle`)
  --------------------------------------
  Evaluates `idx2crd`, `crd2idx`, `eval` (`Layout`), `swizzle` (`Swizzle<B,M,S>`
  over both `Nat` and `BitVec 64`), `composed` (`ComposedLayout`), and `bankcheck`
  (`BankModel`: conflict-freedom, `warpMaxWay`, `totalExcessWavefronts`) so Python
  oracles can differentially fuzz Lean against NVIDIA PyCuTe and an independent
  32-bank GPU shared-memory simulator.
-/

open TileCert TileCert.HTuple TileCert.Hardware

private def formatNatTuple : HTuple Nat → String
  | .atom n => toString n
  | .tuple xs => "(" ++ String.intercalate "," (xs.map formatNatTuple) ++ ")"

private partial def parseNatTupleAux (chars : List Char) : Option (HTuple Nat × List Char) :=
  let chars := chars.dropWhile (·.isWhitespace)
  match chars with
  | '(' :: rest =>
      let rec parseElems (cs : List Char) (acc : List (HTuple Nat)) :
          Option (List (HTuple Nat) × List Char) :=
        let cs := cs.dropWhile (·.isWhitespace)
        match cs with
        | ')' :: tail => some (acc.reverse, tail)
        | _ =>
          match parseNatTupleAux cs with
          | none => none
          | some (elem, cs') =>
            let cs' := cs'.dropWhile (·.isWhitespace)
            match cs' with
            | ',' :: tail => parseElems tail (elem :: acc)
            | ')' :: tail => some ((elem :: acc).reverse, tail)
            | _ => none
      match parseElems rest [] with
      | some (elems, tail) => some (.tuple elems, tail)
      | none => none
  | _ =>
      let digits := chars.takeWhile (·.isDigit)
      if digits.isEmpty then none
      else
        match (String.ofList digits).toNat? with
        | some n => some (.atom n, chars.drop digits.length)
        | none => none

private partial def parseIntTupleAux (chars : List Char) : Option (HTuple Int × List Char) :=
  let chars := chars.dropWhile (·.isWhitespace)
  match chars with
  | '(' :: rest =>
      let rec parseElems (cs : List Char) (acc : List (HTuple Int)) :
          Option (List (HTuple Int) × List Char) :=
        let cs := cs.dropWhile (·.isWhitespace)
        match cs with
        | ')' :: tail => some (acc.reverse, tail)
        | _ =>
          match parseIntTupleAux cs with
          | none => none
          | some (elem, cs') =>
            let cs' := cs'.dropWhile (·.isWhitespace)
            match cs' with
            | ',' :: tail => parseElems tail (elem :: acc)
            | ')' :: tail => some ((elem :: acc).reverse, tail)
            | _ => none
      match parseElems rest [] with
      | some (elems, tail) => some (.tuple elems, tail)
      | none => none
  | '-' :: rest =>
      let digits := rest.takeWhile (·.isDigit)
      if digits.isEmpty then none
      else
        match (String.ofList digits).toNat? with
        | some n => some (.atom (-(Int.ofNat n)), rest.drop digits.length)
        | none => none
  | _ =>
      let digits := chars.takeWhile (·.isDigit)
      if digits.isEmpty then none
      else
        match (String.ofList digits).toNat? with
        | some n => some (.atom (Int.ofNat n), chars.drop digits.length)
        | none => none

private def parseNatTuple (s : String) : Option (HTuple Nat) :=
  match parseNatTupleAux s.toList with
  | some (t, rest) => if (rest.dropWhile (·.isWhitespace)).isEmpty then some t else none
  | none => none

private def parseIntTuple (s : String) : Option (HTuple Int) :=
  match parseIntTupleAux s.toList with
  | some (t, rest) => if (rest.dropWhile (·.isWhitespace)).isEmpty then some t else none
  | none => none

private def parseIntStr (s : String) : Option Int :=
  match s.toList with
  | '-' :: rest => (String.ofList rest).toNat?.map (fun n => -(Int.ofNat n))
  | _ => s.toNat?.map Int.ofNat

private def parseAccessWidth : String → Option AccessWidth
  | "b8" => some .b8
  | "b16" => some .b16
  | "b32" => some .b32
  | "b64" => some .b64
  | "b128" => some .b128
  | "b256" => some .b256
  | "ldmatrix_x1" => some .ldmatrix_x1
  | "ldmatrix_x2" => some .ldmatrix_x2
  | "ldmatrix_x4" => some .ldmatrix_x4
  | _ => none

private def parseAddrList (s : String) : Option (Array Nat) := do
  let parts := s.splitOn ","
  if parts.length != 32 then none
  let mut arr : Array Nat := #[]
  for p in parts do
    let n ← p.trimAscii.toString.toNat?
    arr := arr.push n
  return arr

private def parseGpuArch : String → Option GpuArch
  | "sm80"  => some .sm80
  | "sm86"  => some .sm86
  | "sm89"  => some .sm89
  | "sm90"  => some .sm90
  | "sm100" => some .sm100
  | "sm103" => some .sm103
  | "sm120" => some .sm120
  | _       => none

private def parseTmaMode : String → Option TmaSwizzleMode
  | "disable"  => some .disable
  | "b32"      => some .b32
  | "b64"      => some .b64
  | "b128_16B" => some .b128_16B
  | "b128_32B" => some .b128_32B
  | "b128_64B" => some .b128_64B
  | _          => none

private def formatF2Tuple : HTuple F2 → String
  | .atom x => toString x.val
  | .tuple xs => "(" ++ String.intercalate "," (xs.map formatF2Tuple) ++ ")"

private def natTupleToF2 : HTuple Nat → HTuple F2
  | .atom n => .atom ⟨n⟩
  | .tuple xs => .tuple (xs.map natTupleToF2)

private def parseFlatF2 (s : String) : Option FlatF2Layout := do
  if s.isEmpty then return []
  let pairs := s.splitOn ";"
  let mut out : FlatF2Layout := []
  for p in pairs do
    let kv := p.splitOn ":"
    match kv with
    | [shS, stS] =>
        let sh ← shS.trimAscii.toString.toNat?
        let st ← stS.trimAscii.toString.toNat?
        out := out ++ [(sh, ⟨st⟩)]
    | _ => none
  return out

private def formatFlatF2 (ms : FlatF2Layout) : String :=
  String.intercalate ";" (ms.map fun (s, d) => s!"{s}:{d.val}")

private def evalCommand (parts : List String) : Except String String :=
  match parts with
  | ["f2coalesce", msStr] =>
      match parseFlatF2 msStr with
      | some ms => .ok (formatFlatF2 (coalesceFlatF2 ms))
      | none => .error s!"parse error: f2coalesce {msStr}"
  | ["f2compose", aStr, bStr] =>
      match parseFlatF2 aStr, parseFlatF2 bStr with
      | some a, some b => .ok (formatFlatF2 (composePow2F2 a b))
      | _, _ => .error s!"parse error: f2compose {aStr} {bStr}"
  | ["f2rinv", aStr] =>
      match parseFlatF2 aStr with
      | some a => .ok (formatFlatF2 (rightInverseFlatF2 a))
      | none => .error s!"parse error: f2rinv {aStr}"
  | ["f2add", aStr, bStr] =>
      match aStr.toNat?, bStr.toNat? with
      | some a, some b => .ok (toString ((F2.mk a) + (F2.mk b)).val)
      | _, _ => .error s!"parse error: f2add {aStr} {bStr}"
  | ["f2mul", aStr, bStr] =>
      match aStr.toNat?, bStr.toNat? with
      | some a, some b => .ok (toString ((F2.mk a) * (F2.mk b)).val)
      | _, _ => .error s!"parse error: f2mul {aStr} {bStr}"
  | ["f2divmod", aStr, dStr] =>
      match aStr.toNat?, dStr.toNat? with
      | some a, some d =>
          let (q, r) := F2.divmod ⟨a⟩ ⟨d⟩
          .ok s!"{q.val},{r.val}"
      | _, _ => .error s!"parse error: f2divmod {aStr} {dStr}"
  | ["f2idx2crd", idxStr, shapeStr] =>
      match idxStr.toNat?, parseNatTuple shapeStr with
      | some idx, some sh =>
          match idx2crdF2 ⟨idx⟩ sh with
          | none => .ok "NONE"
          | some c => .ok (formatF2Tuple c)
      | _, _ => .error s!"parse error: f2idx2crd {idxStr} {shapeStr}"
  | ["f2eval", idxStr, shapeStr, strideStr] =>
      match idxStr.toNat?, parseNatTuple shapeStr, parseNatTuple strideStr with
      | some idx, some sh, some st =>
          let L : F2Layout := ⟨sh, natTupleToF2 st⟩
          .ok (toString (L.evalNat idx))
      | _, _, _ => .error s!"parse error: f2eval {idxStr} {shapeStr} {strideStr}"
  | ["f2evalf2", idxStr, shapeStr, strideStr] =>
      match idxStr.toNat?, parseNatTuple shapeStr, parseNatTuple strideStr with
      | some idx, some sh, some st =>
          let L : F2Layout := ⟨sh, natTupleToF2 st⟩
          match L.evalF2 ⟨idx⟩ with
          | none => .ok "NONE"
          | some v => .ok (toString v.val)
      | _, _, _ => .error s!"parse error: f2evalf2 {idxStr} {shapeStr} {strideStr}"
  | ["coalescecheck", wStr, addrsStr] =>
      match wStr.toNat?, parseAddrList addrsStr with
      | some w, some arr =>
          if hsz : arr.size = 32 then
            let addr : Fin 32 → Nat := fun l => arr[l.val]'(by omega)
            let n := distinctSectors w addr
            .ok (toString n)
          else
            .error "internal size error"
      | _, _ => .error s!"parse error: coalescecheck {wStr}"
  | ["desccheck", archStr, modeStr, bStr, mStr, sStr, baseStr, lboStr, sboStr, elemStr, rowStr] =>
      match parseGpuArch archStr, parseTmaMode modeStr,
            bStr.toNat?, mStr.toNat?, parseIntStr sStr,
            baseStr.toNat?, lboStr.toNat?, sboStr.toNat?, elemStr.toNat?, rowStr.toNat? with
      | some arch, some mode, some b, some m, some s, some base, some lbo, some sbo, some elem, some row =>
          let d : SmemDescriptor := {
            arch := arch, mode := mode, swizzle := ⟨b, m, s⟩,
            baseByteOffset := base, leadingByteOffset := lbo,
            strideByteOffset := sbo, elemBytes := elem, rowBytes := row
          }
          let ok := match checkValidDescriptor d with | .ok () => true | .error _ => false
          .ok (if ok then "1" else "0")
      | _, _, _, _, _, _, _, _, _, _ => .error s!"parse error: desccheck {parts}"
  | ["bankcheck", widthStr, addrsStr] =>
      match parseAccessWidth widthStr, parseAddrList addrsStr with
      | some w, some arr =>
          if hsz : arr.size = 32 then
            let addr : Fin 32 → Nat := fun l => arr[l.val]'(by omega)
            let (bcf, maxWay, excess) := fastBankStats w addr
            .ok s!"{if bcf then 1 else 0},{maxWay},{excess}"
          else
            .error "internal size error"
      | _, _ => .error s!"parse error: bankcheck {widthStr}"
  | ["bankcheck_masked", widthStr, kindStr, maskStr, addrsStr] =>
      let kindOpt : Option AccessKind :=
        match kindStr with | "load" => some .load | "store" => some .store | _ => none
      match parseAccessWidth widthStr, kindOpt, maskStr.toNat?, parseAddrList addrsStr with
      | some w, some kind, some mask, some arr =>
          if hsz : arr.size = 32 then
            let addr : Fin 32 → Nat := fun l => arr[l.val]'(by omega)
            let (bcf, maxWay, excess) := fastMaskedBankStats kind w mask addr
            .ok s!"{if bcf then 1 else 0},{maxWay},{excess}"
          else
            .error "internal size error"
      | _, _, _, _ => .error s!"parse error: bankcheck_masked {widthStr} {kindStr}"
  | ["idx2crd", idxStr, shapeStr] =>
      match idxStr.toNat?, parseNatTuple shapeStr with
      | some idx, some s => .ok (formatNatTuple (idx2crd idx s))
      | _, _ => .error s!"parse error: idx2crd {idxStr} {shapeStr}"
  | ["crd2idx", crdStr, shapeStr] =>
      match parseNatTuple crdStr, parseNatTuple shapeStr with
      | some c, some s => .ok (toString (crd2idx c s))
      | _, _ => .error s!"parse error: crd2idx {crdStr} {shapeStr}"
  | ["eval", idxStr, shapeStr, strideStr] =>
      match idxStr.toNat?, parseNatTuple shapeStr, parseIntTuple strideStr with
      | some idx, some s, some d =>
          let L : Layout := ⟨s, d⟩
          .ok (toString (L.evalIdx idx))
      | _, _, _ => .error s!"parse error: eval {idxStr} {shapeStr} {strideStr}"
  | ["swizzle", bStr, mStr, sStr, xStr] =>
      match bStr.toNat?, mStr.toNat?, parseIntStr sStr, xStr.toNat? with
      | some b, some m, some s, some x =>
          let sw : Swizzle := ⟨b, m, s⟩
          let rNat := sw.applyNat x
          let rBV := (sw.apply (BitVec.ofNat 64 x)).toNat
          if rNat == rBV then
            .ok (toString rNat)
          else
            .error s!"internal mismatch: applyNat={rNat} vs BitVec64={rBV} for Swizzle<{b},{m},{s}>({x})"
      | _, _, _, _ => .error s!"parse error: swizzle {bStr} {mStr} {sStr} {xStr}"
  | ["composed", bStr, mStr, sStr, offStr, idxStr, shapeStr, strideStr] =>
      match bStr.toNat?, mStr.toNat?, parseIntStr sStr, parseIntStr offStr,
            idxStr.toNat?, parseNatTuple shapeStr, parseIntTuple strideStr with
      | some b, some m, some s, some off, some idx, some sh, some st =>
          let L : SwizzledLayout := ⟨⟨b, m, s⟩, off, ⟨sh, st⟩⟩
          let rNat := L.evalNat idx
          let rBV := (L.evalBV (w := 64) idx).toNat
          if rNat == rBV then
            .ok (toString rNat)
          else
            .error s!"internal mismatch: evalNat={rNat} vs evalBV64={rBV}"
      | _, _, _, _, _, _, _ => .error s!"parse error: composed {parts}"
  | ["sf_offset", sfvStr, mnStr, kStr, lStr, mStr, kIdxStr, bStr] =>
      match sfvStr.toNat?, mnStr.toNat?, kStr.toNat?, lStr.toNat?, mStr.toNat?, kIdxStr.toNat?, bStr.toNat? with
      | some sfv, some mn, some k, some l, some m, some kIdx, some b =>
          let off := sfOffsetKMajor mn k sfv m kIdx b
          let tot := paddedSfTotalBytes mn k l sfv
          let pmn := paddedSfMN mn
          let psk := paddedSfKCols k sfv
          .ok s!"{off},{tot},{pmn},{psk}"
      | _, _, _, _, _, _, _ => .error s!"parse error: sf_offset {parts}"
  | ["amd_lds", archStr, widthStr, addrsStr] =>
      let archOpt : Option AmdGpuArch :=
        match archStr with | "cdna3" => some .cdna3 | "cdna4" => some .cdna4 | _ => none
      let wOpt : Option AmdLdsWidth :=
        match widthStr with
        | "b8" => some .b8 | "b16" => some .b16 | "b32" => some .b32
        | "b64" => some .b64 | "b96" => some .b96 | "b128" => some .b128
        | _ => none
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match archOpt, wOpt, parseArr64 addrsStr with
      | some arch, some w, some arr =>
          if hsz : arr.size = 64 then
            let addr : Fin 64 → Nat := fun l => arr[l.val]'(by omega)
            let (bcf, mw, ex) := fastAmdLdsStats arch w addr
            .ok s!"{if bcf then 1 else 0},{mw},{ex}"
          else .error "internal size error"
      | _, _, _ => .error s!"parse error: amd_lds {archStr} {widthStr}"
  | ["amd_lds_masked", archStr, widthStr, kindStr, maskStr, addrsStr] =>
      let archOpt : Option AmdGpuArch :=
        match archStr with | "cdna3" => some .cdna3 | "cdna4" => some .cdna4 | _ => none
      let wOpt : Option AmdLdsWidth :=
        match widthStr with
        | "b8" => some .b8 | "b16" => some .b16 | "b32" => some .b32
        | "b64" => some .b64 | "b96" => some .b96 | "b128" => some .b128
        | _ => none
      let kindOpt : Option AccessKind :=
        match kindStr with | "load" => some .load | "store" => some .store | _ => none
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match archOpt, wOpt, kindOpt, maskStr.toNat?, parseArr64 addrsStr with
      | some arch, some w, some kind, some mask, some arr =>
          if hsz : arr.size = 64 then
            let addr : Fin 64 → Nat := fun l => arr[l.val]'(by omega)
            let (bcf, mw, ex) := fastMaskedAmdLdsStats arch kind w mask addr
            .ok s!"{if bcf then 1 else 0},{mw},{ex}"
          else .error "internal size error"
      | _, _, _, _, _ => .error s!"parse error: amd_lds_masked {archStr} {widthStr} {kindStr}"
  | ["amd_lds_write_collision", widthStr, maskStr, addrsStr] =>
      let wOpt : Option AmdLdsWidth :=
        match widthStr with
        | "b8" => some .b8 | "b16" => some .b16 | "b32" => some .b32
        | "b64" => some .b64 | "b96" => some .b96 | "b128" => some .b128
        | _ => none
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match wOpt, maskStr.toNat?, parseArr64 addrsStr with
      | some w, some mask, some arr =>
          if hsz : arr.size = 64 then
            let addr : Fin 64 → Nat := fun l => arr[l.val]'(by omega)
            let (cf, maxW, colW) := fastMaskedAmdLdsWriteCollisionStats w mask addr
            .ok s!"{if cf then 1 else 0},{maxW},{colW}"
          else .error "internal size error"
      | _, _, _ => .error s!"parse error: amd_lds_write_collision {widthStr}"
  | ["amd_lds_dual_masked", archStr, widthStr, kindStr, maskStr, addrs0Str, addrs1Str] =>
      let archOpt : Option AmdGpuArch :=
        match archStr with | "cdna3" => some .cdna3 | "cdna4" => some .cdna4 | _ => none
      let wOpt : Option AmdLdsWidth :=
        match widthStr with
        | "b8" => some .b8 | "b16" => some .b16 | "b32" => some .b32
        | "b64" => some .b64 | "b96" => some .b96 | "b128" => some .b128
        | _ => none
      let kindOpt : Option AccessKind :=
        match kindStr with | "load" => some .load | "store" => some .store | _ => none
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match archOpt, wOpt, kindOpt, maskStr.toNat?, parseArr64 addrs0Str, parseArr64 addrs1Str with
      | some arch, some w, some kind, some mask, some arr0, some arr1 =>
          if hsz : arr0.size = 64 ∧ arr1.size = 64 then
            let addr0 : Fin 64 → Nat := fun l => arr0[l.val]'(by omega)
            let addr1 : Fin 64 → Nat := fun l => arr1[l.val]'(by omega)
            let (bcf, mw, ex) := fastMaskedAmdDualLdsStats arch kind w mask addr0 addr1
            .ok s!"{if bcf then 1 else 0},{mw},{ex}"
          else .error "internal size error"
      | _, _, _, _, _, _ => .error s!"parse error: amd_lds_dual_masked {archStr} {widthStr} {kindStr}"
  | ["amd_coalesce", bplStr, addrsStr] =>
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match bplStr.toNat?, parseArr64 addrsStr with
      | some bpl, some arr =>
          if hsz : arr.size = 64 then
            let addr : Fin 64 → Nat := fun l => arr[l.val]'(by omega)
            .ok (toString (amdDistinctCacheLines64 bpl addr))
          else .error "internal size error"
      | _, _ => .error s!"parse error: amd_coalesce {bplStr}"
  | ["amd_coalesce_arch", archStr, bplStr, addrsStr] =>
      let archOpt : Option AmdGpuArch :=
        match archStr with | "cdna3" => some .cdna3 | "cdna4" => some .cdna4 | _ => none
      let parseArr64 (s : String) : Option (Array Nat) := do
        let ps := s.splitOn ","
        if ps.length != 64 then none
        let mut arr : Array Nat := #[]
        for p in ps do
          let n ← p.trimAscii.toString.toNat?
          arr := arr.push n
        return arr
      match archOpt, bplStr.toNat?, parseArr64 addrsStr with
      | some arch, some bpl, some arr =>
          if hsz : arr.size = 64 then
            let addr : Fin 64 → Nat := fun l => arr[l.val]'(by omega)
            .ok (toString (amdDistinctCacheLines arch bpl addr))
          else .error "internal size error"
      | _, _, _ => .error s!"parse error: amd_coalesce_arch {archStr} {bplStr}"
  | ["gf2_ll", inStr, outStr, basesStr, xStr] =>
      let parseBases (s : String) : Option (List Nat) :=
        if s.isEmpty then some []
        else (s.splitOn ",").mapM (fun t => t.trimAscii.toString.toNat?)
      match inStr.toNat?, outStr.toNat?, parseBases basesStr, xStr.toNat? with
      | some nbIn, some nbOut, some bs, some x =>
          let L : GF2LinearLayout := { inBits := nbIn, outBits := nbOut, bases := bs }
          let y := L.apply x
          let rk := L.rank
          let bij := if L.isBijective then 1 else 0
          .ok s!"{y},{rk},{bij}"
      | _, _, _, _ => .error s!"parse error: gf2_ll {parts}"
  | ["ttgir_swizzled", nrStr, ncStr, vecStr, ppStr, mpStr, ebStr, rowStr, colStr] =>
      match nrStr.toNat?, ncStr.toNat?, vecStr.toNat?, ppStr.toNat?, mpStr.toNat?,
            ebStr.toNat?, rowStr.toNat?, colStr.toNat? with
      | some nr, some nc, some vec, some pp, some mp, some eb, some row, some col =>
          let enc := TileCert.Isa.Ttgir.TtgirSharedEnc.swizzledShared vec pp mp [1, 0] []
          let byteAddr := TileCert.Isa.Ttgir.evalSharedByteAddr enc nr nc eb row col
          let ll := TileCert.Isa.Ttgir.swizzledSharedToGF2 nr nc vec pp mp
          let gf2ByteAddr := ll.apply (row * nc + col) * eb
          let bij := if ll.isBijective then 1 else 0
          .ok s!"{byteAddr},{gf2ByteAddr},{bij}"
      | _, _, _, _, _, _, _, _ => .error s!"parse error: ttgir_swizzled {parts}"
  | ["ttgir_amd_rot", nrStr, ncStr, vecStr, ppStr, mpStr, ebStr, rowStr, colStr] =>
      match nrStr.toNat?, ncStr.toNat?, vecStr.toNat?, ppStr.toNat?, mpStr.toNat?,
            ebStr.toNat?, rowStr.toNat?, colStr.toNat? with
      | some nr, some nc, some vec, some pp, some mp, some eb, some row, some col =>
          let enc := TileCert.Isa.Ttgir.TtgirSharedEnc.amdRotatingShared vec pp mp [1, 0] []
          let byteAddr := TileCert.Isa.Ttgir.evalSharedByteAddr enc nr nc eb row col
          let ll := TileCert.Isa.Ttgir.amdRotatingSharedToGF2 nr nc vec pp mp
          let gf2ByteAddr := ll.apply (row * nc + col) * eb
          let bij := if ll.isBijective then 1 else 0
          .ok s!"{byteAddr},{gf2ByteAddr},{bij}"
      | _, _, _, _, _, _, _, _ => .error s!"parse error: ttgir_amd_rot {parts}"
  | ["ttgir_nvmma", nrStr, ncStr, swStr, trStr, ebStr, rowStr, colStr] =>
      match nrStr.toNat?, ncStr.toNat?, swStr.toNat?, trStr.toNat?,
            ebStr.toNat?, rowStr.toNat?, colStr.toNat? with
      | some nr, some nc, some sw, some tr, some eb, some row, some col =>
          let enc := TileCert.Isa.Ttgir.TtgirSharedEnc.nvmmaShared sw (tr != 0) (eb * 8) false []
          let byteAddr := TileCert.Isa.Ttgir.evalSharedByteAddr enc nr nc eb row col
          .ok (toString byteAddr)
      | _, _, _, _, _, _, _ => .error s!"parse error: ttgir_nvmma {parts}"
  | ["ttgir_padded", nrStr, ncStr, ivStr, padStr, ebStr, rowStr, colStr] =>
      match nrStr.toNat?, ncStr.toNat?, ivStr.toNat?, padStr.toNat?,
            ebStr.toNat?, rowStr.toNat?, colStr.toNat? with
      | some nr, some nc, some iv, some pad, some eb, some row, some col =>
          let enc := TileCert.Isa.Ttgir.TtgirSharedEnc.paddedShared iv pad [1, 0] []
          let byteAddr := TileCert.Isa.Ttgir.evalSharedByteAddr enc nr nc eb row col
          let allocBytes := TileCert.Isa.Ttgir.ttgirSharedAllocBytes enc [nr, nc] eb
          .ok s!"{byteAddr},{allocBytes}"
      | _, _, _, _, _, _, _ => .error s!"parse error: ttgir_padded {parts}"
  | ["ttgir_padded_bytes", shpStr, ivStr, padStr, ebStr] =>
      let parseShape (s : String) : Option (List Nat) :=
        if s.isEmpty then some []
        else (s.splitOn ",").mapM (fun t => t.trimAscii.toString.toNat?)
      match parseShape shpStr, ivStr.toNat?, padStr.toNat?, ebStr.toNat? with
      | some shp, some iv, some pad, some eb =>
          let enc := TileCert.Isa.Ttgir.TtgirSharedEnc.paddedShared iv pad [1, 0] []
          .ok (toString (TileCert.Isa.Ttgir.ttgirSharedAllocBytes enc shp eb))
      | _, _, _, _ => .error s!"parse error: ttgir_padded_bytes {parts}"
  | _ => .error s!"unknown command: {parts}"

def main (args : List String) : IO UInt32 := do
  match args with
  | ["batch"] =>
      let stdin ← IO.getStdin
      let content ← stdin.readToEnd
      for line in content.splitOn "\n" do
        let line := line.trimAscii.toString
        if line.isEmpty then continue
        match evalCommand (line.splitOn "\t") with
        | .ok out => IO.println out
        | .error err =>
            IO.eprintln err
            return 1
      return 0
  | _ =>
      match evalCommand args with
      | .ok out =>
          IO.println out
          return 0
      | .error err =>
          IO.eprintln err
          return 1
