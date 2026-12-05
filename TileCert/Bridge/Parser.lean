/-
  TileCert.Bridge.Parser
  ======================
  Pure Lean 4 recursive-descent parser and source-file scanner for BOTH:
  - **NVIDIA CUTLASS C++20** layout declarations (`Shape<...>`, `Stride<...>`,
    `Layout<...>`, `Swizzle<B, M, S>`, `ComposedLayout<...>`, `composition(...)`,
    `upcast<N>(...)`, `downcast<N>(...)`, `decltype(...)`, `_8`/`Int<64>`/`C<32>`/`smem_ptr_flag`).
  - **Python CuTe DSL** (`cute.make_layout`, `Layout`, `cute.make_swizzle`, `Swizzle`,
    `cute.make_composed_layout`, `cute.composition`, `ComposedLayout`, `upcast`/`downcast`).

  All functions are total (structurally terminating / fuel-bounded) so kernel-checked
  `decide` proofs execute directly with zero `sorry` and zero `native_decide`.
-/

import TileCert.Bridge.Ast

namespace TileCert.Bridge

open TileCert

/-! ### Lexer -/

/-- Lexical tokens shared across CUTLASS C++20 and Python CuTe DSL syntax. -/
inductive Token where
  | ident (s : String)
  | nat (n : Nat)
  | lParen
  | rParen
  | lAngle
  | rAngle
  | lBrace
  | rBrace
  | comma
  | eq
  | minus
  | dot
  | colonColon
  | semi
  deriving Repr, BEq, DecidableEq

private def isIdentStart (c : Char) : Bool :=
  c.isAlpha || c == '_'

private def isIdentCont (c : Char) : Bool :=
  c.isAlphanum || c == '_'

private def takeNatAux : List Char → Nat → Nat × List Char
  | c :: cs, acc =>
      if c.isDigit then
        takeNatAux cs (acc * 10 + (c.toNat - '0'.toNat))
      else
        (acc, c :: cs)
  | [], acc => (acc, [])

private def takeIdentAux : List Char → List Char → List Char × List Char
  | c :: cs, acc =>
      if isIdentCont c then takeIdentAux cs (c :: acc)
      else (acc.reverse, c :: cs)
  | [], acc => (acc.reverse, [])

private def skipToNewline : List Char → List Char
  | [] => []
  | '\n' :: cs => cs
  | _ :: cs => skipToNewline cs

private def skipBlockComment : List Char → List Char
  | [] => []
  | '*' :: '/' :: cs => cs
  | _ :: cs => skipBlockComment cs

private def tokenizeAux : Nat → List Char → List Token → Except String (List Token)
  | 0, _, _ => .error "lexer fuel exhausted"
  | _ + 1, [], acc => .ok acc.reverse
  | fuel + 1, c :: cs, acc =>
      if c.isWhitespace then
        tokenizeAux fuel cs acc
      else if c == '/' then
        match cs with
        | '/' :: rest => tokenizeAux fuel (skipToNewline rest) acc
        | '*' :: rest => tokenizeAux fuel (skipBlockComment rest) acc
        | _ => .error "unexpected '/'"
      else if c == '#' then
        tokenizeAux fuel (skipToNewline cs) acc
      else if c == '(' then tokenizeAux fuel cs (.lParen :: acc)
      else if c == ')' then tokenizeAux fuel cs (.rParen :: acc)
      else if c == '<' then tokenizeAux fuel cs (.lAngle :: acc)
      else if c == '>' then tokenizeAux fuel cs (.rAngle :: acc)
      else if c == '{' then tokenizeAux fuel cs (.lBrace :: acc)
      else if c == '}' then tokenizeAux fuel cs (.rBrace :: acc)
      else if c == ',' then tokenizeAux fuel cs (.comma :: acc)
      else if c == '=' then tokenizeAux fuel cs (.eq :: acc)
      else if c == '-' then tokenizeAux fuel cs (.minus :: acc)
      else if c == '.' then tokenizeAux fuel cs (.dot :: acc)
      else if c == ';' then tokenizeAux fuel cs (.semi :: acc)
      else if c == ':' then
        match cs with
        | ':' :: rest => tokenizeAux fuel rest (.colonColon :: acc)
        | _ => .error "unexpected ':' (expected '::')"
      else if c.isDigit then
        let (n, rest) := takeNatAux (c :: cs) 0
        tokenizeAux fuel rest (.nat n :: acc)
      else if isIdentStart c then
        let (chars, rest) := takeIdentAux (c :: cs) []
        tokenizeAux fuel rest (.ident (String.ofList chars) :: acc)
      else
        .error s!"unexpected character '{c}'"

/-- Tokenize a CUTLASS C++20 or Python CuTe DSL expression string. -/
def tokenize (s : String) : Except String (List Token) :=
  let cs := s.toList
  tokenizeAux (cs.length + 1) cs []

/-! ### Recursive-Descent Parser -/

instance {ε α : Type} [DecidableEq ε] [DecidableEq α] : DecidableEq (Except ε α) := fun a b =>
  match a, b with
  | .ok x, .ok y =>
      match decEq x y with
      | isTrue h => isTrue (by rw [h])
      | isFalse h => isFalse (by intro heq; cases heq; exact h rfl)
  | .error e1, .error e2 =>
      match decEq e1 e2 with
      | isTrue h => isTrue (by rw [h])
      | isFalse h => isFalse (by intro heq; cases heq; exact h rfl)
  | .ok _, .error _ => isFalse (by intro h; cases h)
  | .error _, .ok _ => isFalse (by intro h; cases h)

abbrev ParseResult (α : Type) := Except String (α × List Token)

private def skipOptionalBraces : List Token → List Token
  | .lBrace :: .rBrace :: rest => rest
  | toks => toks

private def parseQualifiedNameAux : Nat → List String → List Token → List String × List Token
  | 0, acc, toks => (acc.reverse, toks)
  | fuel + 1, acc, .colonColon :: .ident s :: rest =>
      parseQualifiedNameAux fuel (s :: acc) rest
  | fuel + 1, acc, .dot :: .ident s :: rest =>
      parseQualifiedNameAux fuel (s :: acc) rest
  | _ + 1, acc, toks => (acc.reverse, toks)

private def parseQualifiedName : List Token → Option (List String × List Token)
  | .ident s :: rest => some (parseQualifiedNameAux (rest.length + 1) [s] rest)
  | _ => none

private def parseDigitsNat? (cs : List Char) : Option Nat :=
  if cs.isEmpty then none
  else
    let rec go : List Char → Nat → Option Nat
      | [], acc => some acc
      | c :: rest, acc =>
          if c.isDigit then go rest (acc * 10 + (c.toNat - '0'.toNat))
          else none
    go cs 0

/-- Parse CUTLASS static integer literal identifier such as `_8`, `_128`, `_1024`, `_0`. -/
private def parseUnderscoreNat? (s : String) : Option Nat :=
  match s.toList with
  | '_' :: digits => parseDigitsNat? digits
  | _ => none

/-- Skip balanced `< ... >` angle-bracket arguments (used for `smem_ptr_flag_bits<...>`). -/
private def skipBalancedAngles : Nat → Nat → List Token → Option (List Token)
  | 0, _, _ => none
  | _ + 1, 0, toks => some toks
  | fuel + 1, depth, .lAngle :: rest => skipBalancedAngles fuel (depth + 1) rest
  | fuel + 1, depth, .rAngle :: rest => skipBalancedAngles fuel (depth - 1) rest
  | fuel + 1, depth, _ :: rest => skipBalancedAngles fuel depth rest
  | _ + 1, _ + 1, [] => none

/-- Parse a signed integer constant in CUTLASS C++20 or Python syntax:
    plain ints (`0`, `-3`, `64`), `_8`, `-_1`, `Int<64>`, `C<32>`, `cute::Int<-3>`,
    `smem_ptr_flag`, `smem_ptr_flag_bits<...>`. -/
private def parseIntAtomAux : Nat → List Token → ParseResult Int
  | 0, _ => .error "parser fuel exhausted in integer atom"
  | _ + 1, .nat n :: rest => .ok (Int.ofNat n, rest)
  | fuel + 1, .minus :: rest =>
      match parseIntAtomAux fuel rest with
      | .ok (v, rest') => .ok (-v, rest')
      | .error e => .error e
  | fuel + 1, toks =>
      match parseQualifiedName toks with
      | none => .error "expected integer constant"
      | some (segs, rest) =>
          let base := segs.getLastD ""
          if let some n := parseUnderscoreNat? base then
            .ok (Int.ofNat n, skipOptionalBraces rest)
          else if base == "Int" || base == "C" then
            match rest with
            | .lAngle :: rest1 =>
                match parseIntAtomAux fuel rest1 with
                | .ok (v, .rAngle :: rest2) => .ok (v, skipOptionalBraces rest2)
                | .ok (_, _) => .error s!"expected '>' closing '{base}<...>'"
                | .error e => .error e
            | _ => .error s!"expected '<' after '{base}'"
          else if base == "smem_ptr_flag" then
            .ok (0, skipOptionalBraces rest)
          else if base == "smem_ptr_flag_bits" then
            match rest with
            | .lAngle :: rest1 =>
                match skipBalancedAngles (rest1.length + 1) 1 rest1 with
                | some rest2 => .ok (0, skipOptionalBraces rest2)
                | none => .error "unclosed '<' in smem_ptr_flag_bits"
            | _ => .ok (0, skipOptionalBraces rest)
          else
            .error s!"unexpected identifier '{base}' where integer constant was expected"

private def parseNatAtomAux (fuel : Nat) (toks : List Token) : ParseResult Nat :=
  match parseIntAtomAux fuel toks with
  | .ok (v, rest) =>
      if 0 ≤ v then .ok (v.toNat, rest)
      else .error s!"expected non-negative integer, got {v}"
  | .error e => .error e

private def parseShapeListAux (parseOne : List Token → ParseResult Shape) :
    Nat → Token → List Token → List Shape → ParseResult (List Shape × Bool)
  | 0, _, _, _ => .error "parser fuel exhausted in shape list"
  | fuel + 1, closeTok, toks, acc =>
      match toks with
      | tok :: rest =>
          if tok == closeTok then .ok ((acc.reverse, false), rest)
          else
            match parseOne toks with
            | .error e => .error e
            | .ok (elem, rest1) =>
                match rest1 with
                | .comma :: rest2 =>
                    match rest2 with
                    | t2 :: rest3 =>
                        if t2 == closeTok then
                          .ok (((elem :: acc).reverse, true), rest3)
                        else
                          parseShapeListAux parseOne fuel closeTok rest2 (elem :: acc)
                    | [] => .error "unexpected end of input after ','"
                | t2 :: rest2 =>
                    if t2 == closeTok then
                      .ok (((elem :: acc).reverse, acc.length > 0), rest2)
                    else
                      .error "expected ',' or closing delimiter in Shape"
                | [] => .error "unexpected end of input in Shape"
      | [] => .error "unexpected end of input in Shape"

private def parseStrideListAux (parseOne : List Token → ParseResult Stride) :
    Nat → Token → List Token → List Stride → ParseResult (List Stride × Bool)
  | 0, _, _, _ => .error "parser fuel exhausted in stride list"
  | fuel + 1, closeTok, toks, acc =>
      match toks with
      | tok :: rest =>
          if tok == closeTok then .ok ((acc.reverse, false), rest)
          else
            match parseOne toks with
            | .error e => .error e
            | .ok (elem, rest1) =>
                match rest1 with
                | .comma :: rest2 =>
                    match rest2 with
                    | t2 :: rest3 =>
                        if t2 == closeTok then
                          .ok (((elem :: acc).reverse, true), rest3)
                        else
                          parseStrideListAux parseOne fuel closeTok rest2 (elem :: acc)
                    | [] => .error "unexpected end of input after ','"
                | t2 :: rest2 =>
                    if t2 == closeTok then
                      .ok (((elem :: acc).reverse, acc.length > 0), rest2)
                    else
                      .error "expected ',' or closing delimiter in Stride"
                | [] => .error "unexpected end of input in Stride"
      | [] => .error "unexpected end of input in Stride"

/-- Parse a hierarchical `Shape` in either Python tuple syntax `(8, (2, 32))` or
    CUTLASS C++20 `Shape<_8, _64>` / `Shape<Shape<_2, _4>, _64>` syntax. -/
private def parseShapeAux : Nat → List Token → ParseResult Shape
  | 0, _ => .error "parser fuel exhausted in Shape"
  | fuel + 1, .lParen :: rest =>
      match parseShapeListAux (parseShapeAux fuel) (fuel + 1) .rParen rest [] with
      | .ok (([single], false), rest') => .ok (single, rest')
      | .ok ((elems, _), rest') => .ok (.tuple elems, rest')
      | .error e => .error e
  | fuel + 1, toks =>
      match parseQualifiedName toks with
      | some (segs, rest) =>
          let base := segs.getLastD ""
          if base == "Shape" || base == "Tuple" || base == "make_shape" then
            match rest with
            | .lAngle :: rest1 =>
                match parseShapeListAux (parseShapeAux fuel) (fuel + 1) .rAngle rest1 [] with
                | .ok ((elems, _), rest2) => .ok (.tuple elems, skipOptionalBraces rest2)
                | .error e => .error e
            | .lParen :: rest1 =>
                match parseShapeListAux (parseShapeAux fuel) (fuel + 1) .rParen rest1 [] with
                | .ok ((elems, _), rest2) => .ok (.tuple elems, rest2)
                | .error e => .error e
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else
            match parseNatAtomAux fuel toks with
            | .ok (n, rest') => .ok (.atom n, rest')
            | .error e => .error e
      | none =>
          match parseNatAtomAux fuel toks with
          | .ok (n, rest') => .ok (.atom n, rest')
          | .error e => .error e

/-- Parse a hierarchical `Stride` in either Python tuple syntax `(64, (1, 2))` or
    CUTLASS C++20 `Stride<_64, _1>` / `Stride<Stride<_1, _2>, _64>` syntax. -/
private def parseStrideAux : Nat → List Token → ParseResult Stride
  | 0, _ => .error "parser fuel exhausted in Stride"
  | fuel + 1, .lParen :: rest =>
      match parseStrideListAux (parseStrideAux fuel) (fuel + 1) .rParen rest [] with
      | .ok (([single], false), rest') => .ok (single, rest')
      | .ok ((elems, _), rest') => .ok (.tuple elems, rest')
      | .error e => .error e
  | fuel + 1, toks =>
      match parseQualifiedName toks with
      | some (segs, rest) =>
          let base := segs.getLastD ""
          if base == "Stride" || base == "Tuple" || base == "make_stride" then
            match rest with
            | .lAngle :: rest1 =>
                match parseStrideListAux (parseStrideAux fuel) (fuel + 1) .rAngle rest1 [] with
                | .ok ((elems, _), rest2) => .ok (.tuple elems, skipOptionalBraces rest2)
                | .error e => .error e
            | .lParen :: rest1 =>
                match parseStrideListAux (parseStrideAux fuel) (fuel + 1) .rParen rest1 [] with
                | .ok ((elems, _), rest2) => .ok (.tuple elems, rest2)
                | .error e => .error e
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else
            match parseIntAtomAux fuel toks with
            | .ok (d, rest') => .ok (.atom d, rest')
            | .error e => .error e
      | none =>
          match parseIntAtomAux fuel toks with
          | .ok (d, rest') => .ok (.atom d, rest')
          | .error e => .error e

private def defaultCompactStride (s : Shape) : Stride :=
  HTuple.toStride (HTuple.prefixProduct 1 s)

private def skipOptionalComma : List Token → List Token
  | .comma :: rest => rest
  | toks => toks

private def parseSwizzleArgs (fuel : Nat) (closeTok : Token) (toks : List Token) :
    Except String (Swizzle × List Token) := do
  let (b, rest1) ← parseNatAtomAux fuel toks
  match rest1 with
  | .comma :: rest2 =>
      let (m, rest3) ← parseNatAtomAux fuel rest2
      match rest3 with
      | .comma :: rest4 =>
          let (s, rest5) ← parseIntAtomAux fuel rest4
          match skipOptionalComma rest5 with
          | tok :: rest6 =>
              if tok == closeTok then .ok (⟨b, m, s⟩, rest6)
              else .error "expected closing delimiter for Swizzle"
          | [] => .error "unexpected end of input in Swizzle"
      | tok :: rest4 =>
          if tok == closeTok then .ok (⟨b, m, Int.ofNat b⟩, rest4)
          else .error "expected ',' or closing delimiter in Swizzle"
      | [] => .error "unexpected end of input in Swizzle"
  | _ => .error "expected ',' after B parameter in Swizzle"

private def stripOptionalKeyword (kw : String) : List Token → List Token
  | .ident s :: .eq :: rest => if s == kw then rest else .ident s :: .eq :: rest
  | toks => toks

private def parseLayoutCallArgs (fuel : Nat) (closeTok : Token) (toks : List Token) :
    Except String (HTuple.Layout × List Token) := do
  let toks1 := stripOptionalKeyword "shape" toks
  let (sh, rest1) ← parseShapeAux fuel toks1
  match rest1 with
  | .comma :: rest2 =>
      match rest2 with
      | tok :: rest3 =>
          if tok == closeTok then
            .ok (⟨sh, defaultCompactStride sh⟩, rest3)
          else
            let rest2' := stripOptionalKeyword "stride" rest2
            let (st, rest4) ← parseStrideAux fuel rest2'
            match skipOptionalComma rest4 with
            | tClose :: rest5 =>
                if tClose == closeTok then .ok (⟨sh, st⟩, rest5)
                else .error "expected closing delimiter for Layout"
            | [] => .error "unexpected end of input in Layout"
      | [] => .error "unexpected end of input after ',' in Layout"
  | tok :: rest2 =>
      if tok == closeTok then
        .ok (⟨sh, defaultCompactStride sh⟩, rest2)
      else
        .error "expected ',' or closing delimiter in Layout"
  | [] => .error "unexpected end of input in Layout"

private def expectSwizzle : LayoutExpr → Except String Swizzle
  | .swizzle sw => .ok sw
  | _ => .error "expected Swizzle expression as outer argument"

private def expectPlainLayout : LayoutExpr → Except String HTuple.Layout
  | .plain L => .ok L
  | e =>
      match e.toSwizzledLayout? with
      | some sl =>
          if sl.swizzle.B == 0 && sl.offset == 0 then .ok sl.inner
          else .error "expected plain Layout as inner argument of ComposedLayout"
      | none => .error "expected Layout expression as inner argument"

/-- Main recursive-descent expression parser handling both CUTLASS C++20 and Python CuTe DSL. -/
private def parseExprAux : Nat → List Token → ParseResult LayoutExpr
  | 0, _ => .error "parser fuel exhausted"
  | fuel + 1, toks =>
      match parseQualifiedName toks with
      | none => .error "expected layout expression (Layout, Swizzle, ComposedLayout, composition, ...)"
      | some (segs, rest) =>
          let base := segs.getLastD ""
          if base == "decltype" then
            match rest with
            | .lParen :: rest1 =>
                match parseExprAux fuel rest1 with
                | .ok (e, .rParen :: rest2) => .ok (e, skipOptionalBraces rest2)
                | .ok (_, _) => .error "expected ')' closing decltype(...)"
                | .error e => .error e
            | _ => .error "expected '(' after decltype"
          else if base == "upcast" || base == "downcast" then
            let mkNode (n : Nat) (inner : LayoutExpr) : LayoutExpr :=
              if base == "upcast" then .upcast n inner else .downcast n inner
            match rest with
            | .lAngle :: rest1 =>
                match parseNatAtomAux fuel rest1 with
                | .ok (n, .rAngle :: .lParen :: rest2) =>
                    match parseExprAux fuel rest2 with
                    | .ok (inner, .rParen :: rest3) =>
                        .ok (mkNode n inner, skipOptionalBraces rest3)
                    | .ok (_, _) => .error s!"expected ')' closing {base}<N>(...)"
                    | .error e => .error e
                | .ok (_, _) => .error s!"expected '>(' in {base}<N>(...)"
                | .error e => .error e
            | .lParen :: rest1 =>
                match parseNatAtomAux fuel rest1 with
                | .ok (n, .comma :: rest2) =>
                    match parseExprAux fuel rest2 with
                    | .ok (inner, rest3) =>
                        match skipOptionalComma rest3 with
                        | .rParen :: rest4 => .ok (mkNode n inner, rest4)
                        | _ => .error s!"expected ')' closing {base}(N, ...)"
                    | .error e => .error e
                | .ok (_, _) => .error s!"expected ',' in {base}(N, ...)"
                | .error e => .error e
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else if base == "Swizzle" || base == "make_swizzle" then
            match rest with
            | .lAngle :: rest1 =>
                match parseSwizzleArgs fuel .rAngle rest1 with
                | .ok (sw, rest2) => .ok (.swizzle sw, skipOptionalBraces rest2)
                | .error e => .error e
            | .lParen :: rest1 =>
                match parseSwizzleArgs fuel .rParen rest1 with
                | .ok (sw, rest2) => .ok (.swizzle sw, rest2)
                | .error e => .error e
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else if base == "Layout" || base == "make_layout" then
            match rest with
            | .lAngle :: rest1 =>
                match parseLayoutCallArgs fuel .rAngle rest1 with
                | .ok (L, rest2) => .ok (.plain L, skipOptionalBraces rest2)
                | .error e => .error e
            | .lParen :: rest1 =>
                match parseLayoutCallArgs fuel .rParen rest1 with
                | .ok (L, rest2) => .ok (.plain L, rest2)
                | .error e => .error e
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else if base == "ComposedLayout" || base == "make_composed_layout" then
            let parseComposed (closeTok : Token) (ts : List Token) :
                Except String (LayoutExpr × List Token) := do
              let (outerExpr, r1) ← parseExprAux fuel ts
              let sw ← expectSwizzle outerExpr
              match r1 with
              | .comma :: r2 =>
                  let (off, r3) ← parseIntAtomAux fuel r2
                  match r3 with
                  | .comma :: r4 =>
                      let (innerExpr, r5) ← parseExprAux fuel r4
                      let inner ← expectPlainLayout innerExpr
                      match skipOptionalComma r5 with
                      | tClose :: r6 =>
                          if tClose == closeTok then
                            .ok (.composed { swizzle := sw, offset := off, inner := inner }, r6)
                          else
                            .error s!"expected closing delimiter for {base}"
                      | [] => .error s!"unexpected end of input in {base}"
                  | _ => .error s!"expected ',' after offset in {base}"
              | _ => .error s!"expected ',' after outer Swizzle in {base}"
            match rest with
            | .lAngle :: rest1 =>
                match parseComposed .rAngle rest1 with
                | .ok (e, rest2) => .ok (e, skipOptionalBraces rest2)
                | .error e => .error e
            | .lParen :: rest1 =>
                parseComposed .rParen rest1
            | _ => .error s!"expected '<' or '(' after '{base}'"
          else if base == "composition" then
            match rest with
            | .lParen :: rest1 =>
                match parseExprAux fuel rest1 with
                | .error e => .error e
                | .ok (outerExpr, .comma :: rest2) =>
                    match expectSwizzle outerExpr with
                    | .error e => .error e
                    | .ok sw =>
                        -- Try 2-arg form `composition(sw, layout)` first, then 3-arg `composition(sw, off, layout)`
                        match parseExprAux fuel rest2 with
                        | .ok (innerExpr, rest3) =>
                            match expectPlainLayout innerExpr, skipOptionalComma rest3 with
                            | .ok inner, .rParen :: rest4 =>
                                .ok (.composed { swizzle := sw, offset := 0, inner := inner }, rest4)
                            | _, _ =>
                                .error "expected Layout and ')' in 2-argument composition(...)"
                        | .error _ =>
                            match parseIntAtomAux fuel rest2 with
                            | .ok (off, .comma :: rest3) =>
                                match parseExprAux fuel rest3 with
                                | .ok (innerExpr, rest4) =>
                                    match expectPlainLayout innerExpr, skipOptionalComma rest4 with
                                    | .ok inner, .rParen :: rest5 =>
                                        .ok (.composed { swizzle := sw, offset := off, inner := inner }, rest5)
                                    | _, _ =>
                                        .error "expected Layout and ')' in 3-argument composition(...)"
                                | .error e => .error e
                            | .ok (_, _) => .error "expected ',' after offset in composition(...)"
                            | .error e => .error e
                | .ok (_, _) => .error "expected ',' after first argument of composition(...)"
            | _ => .error "expected '(' after 'composition'"
          else
            .error s!"unrecognized layout constructor '{base}'"

private def stripTrailingSemi : List Token → List Token
  | [.semi] => []
  | toks => toks

/-- Parse a single CUTLASS C++20 or Python CuTe DSL layout expression into `LayoutExpr`. -/
def parseLayoutExpr (input : String) : Except String LayoutExpr := do
  let toks ← tokenize input
  if toks.isEmpty then .error "empty input"
  let fuel := toks.length * 4 + 16
  let (expr, rest) ← parseExprAux fuel toks
  match stripTrailingSemi rest with
  | [] => .ok expr
  | _ => .error "unexpected trailing tokens after layout expression"

/-! ### Source File Scanner (`scanSource`) -/

/-- Strip `//` and `#` single-line comments from a line. -/
private def stripLineComment (line : String) : String :=
  let rec go : List Char → List Char → List Char
    | [], acc => acc.reverse
    | '/' :: '/' :: _, acc => acc.reverse
    | '#' :: _, acc => acc.reverse
    | c :: cs, acc => go cs (c :: acc)
  String.ofList (go line.toList [])

private def trimChars (cs : List Char) : List Char :=
  (cs.dropWhile (·.isWhitespace)).reverse.dropWhile (·.isWhitespace) |>.reverse

private def trimStr (s : String) : String :=
  String.ofList (trimChars s.toList)

/-- Compute net bracket deltas `(parenDelta, angleDelta)` on a line fragment. -/
private def bracketDelta (s : String) : Int × Int :=
  s.toList.foldl (fun (p, a) c =>
    if c == '(' then (p + 1, a)
    else if c == ')' then (p - 1, a)
    else if c == '<' then (p, a + 1)
    else if c == '>' then (p, a - 1)
    else (p, a)) (0, 0)

private def isValidIdentStr (s : String) : Bool :=
  match s.toList with
  | [] => false
  | c :: cs => isIdentStart c && cs.all isIdentCont

private def isValidDottedIdentStr (s : String) : Bool :=
  let parts := s.splitOn "."
  !parts.isEmpty && parts.all isValidIdentStr

private def parseInlineInt : List Token → Option (Int × List Token)
  | .nat n :: rest => some (Int.ofNat n, rest)
  | .minus :: .nat n :: rest => some (-(Int.ofNat n), rest)
  | _ => none

/-- Extract concrete inline `Swizzle<B, M, S>` (C++) and `make_swizzle(B, M, S)` (Python)
    literals from a single source line when a full declaration wasn't already matched. -/
private def extractInlineSwizzlesFromToks (lineNum : Nat) : Nat → List Token → List NamedLayout
  | 0, _ => []
  | _, [] => []
  | fuel + 1, .ident "Swizzle" :: .lAngle :: rest =>
      match parseInlineInt rest with
      | some (bInt, .comma :: r1) =>
          match parseInlineInt r1 with
          | some (mInt, .comma :: r2) =>
              match parseInlineInt r2 with
              | some (sInt, .rAngle :: tail) =>
                  if 0 ≤ bInt && 0 ≤ mInt then
                    let sw : Swizzle := ⟨bInt.toNat, mInt.toNat, sInt⟩
                    { name := s!"inline_Swizzle_{bInt}_{mInt}_{sInt}",
                      sourceKind := "cpp", expr := .swizzle sw, line := lineNum } ::
                      extractInlineSwizzlesFromToks lineNum fuel tail
                  else
                    extractInlineSwizzlesFromToks lineNum fuel tail
              | _ => extractInlineSwizzlesFromToks lineNum fuel rest
          | _ => extractInlineSwizzlesFromToks lineNum fuel rest
      | _ => extractInlineSwizzlesFromToks lineNum fuel rest
  | fuel + 1, .ident "make_swizzle" :: .lParen :: rest =>
      match parseInlineInt rest with
      | some (bInt, .comma :: r1) =>
          match parseInlineInt r1 with
          | some (mInt, .comma :: r2) =>
              match parseInlineInt r2 with
              | some (sInt, .rParen :: tail) =>
                  if 0 ≤ bInt && 0 ≤ mInt then
                    let sw : Swizzle := ⟨bInt.toNat, mInt.toNat, sInt⟩
                    { name := s!"inline_make_swizzle_{bInt}_{mInt}_{sInt}",
                      sourceKind := "python", expr := .swizzle sw, line := lineNum } ::
                      extractInlineSwizzlesFromToks lineNum fuel tail
                  else
                    extractInlineSwizzlesFromToks lineNum fuel tail
              | _ => extractInlineSwizzlesFromToks lineNum fuel rest
          | _ => extractInlineSwizzlesFromToks lineNum fuel rest
      | _ => extractInlineSwizzlesFromToks lineNum fuel rest
  | fuel + 1, _ :: rest => extractInlineSwizzlesFromToks lineNum fuel rest

private def extractInlineSwizzles (lineNum : Nat) (clean : String) : List NamedLayout :=
  match tokenize clean with
  | .ok toks => extractInlineSwizzlesFromToks lineNum toks.length toks
  | .error _ => []

/-- Split `lhs = rhs` at the first single `=` (not `==`, `!=`, `<=`, `>=`). -/
private def splitFirstAssign (s : String) : Option (String × String) :=
  let rec go : List Char → List Char → Option (String × String)
    | [], _ => none
    | '!' :: '=' :: cs, acc => go cs ('=' :: '!' :: acc)
    | '<' :: '=' :: cs, acc => go cs ('=' :: '<' :: acc)
    | '>' :: '=' :: cs, acc => go cs ('=' :: '>' :: acc)
    | '=' :: '=' :: cs, acc => go cs ('=' :: '=' :: acc)
    | '=' :: cs, acc =>
        some (trimStr (String.ofList acc.reverse), trimStr (String.ofList cs))
    | c :: cs, acc => go cs (c :: acc)
  go s.toList []

private def splitWords (s : String) : List String :=
  let rec go : List Char → List Char → List String → List String
    | [], [], acc => acc.reverse
    | [], cur, acc => (String.ofList cur.reverse :: acc).reverse
    | c :: cs, cur, acc =>
        if c.isWhitespace then
          if cur.isEmpty then go cs [] acc
          else go cs [] (String.ofList cur.reverse :: acc)
        else
          go cs (c :: cur) acc
  go s.toList [] []

/-- Classify the LHS of an assignment/type-alias line as `(sourceKind, declaredName)`. -/
private def classifyLhs (lhs : String) : Option (String × String) :=
  let words := splitWords lhs
  match words with
  | ["using", name] =>
      if isValidIdentStr name then some ("cpp", name) else none
  | ["constexpr", "auto", name] =>
      if isValidIdentStr name then some ("cpp", name) else none
  | ["auto", name] =>
      if isValidIdentStr name then some ("cpp", name) else none
  | [name] =>
      if isValidDottedIdentStr name then some ("python", name) else none
  | _ => none

private def looksLikeLayoutStart (rhs : String) : Bool :=
  match tokenize rhs with
  | .ok toks =>
      match parseQualifiedName toks with
      | some (segs, _) =>
          let base := segs.getLastD ""
          base == "Layout" || base == "make_layout" ||
          base == "Swizzle" || base == "make_swizzle" ||
          base == "ComposedLayout" || base == "make_composed_layout" ||
          base == "composition" || base == "upcast" || base == "downcast" ||
          base == "decltype"
      | none => false
  | .error _ => false

private structure PendingDecl where
  startLine : Nat
  sourceKind : String
  name : String
  buf : String
  parenDepth : Int
  angleDepth : Int
  linesLeft : Nat

private def endsWithChar (s : String) (ch : Char) : Bool :=
  match s.toList.reverse with
  | c :: _ => c == ch
  | [] => false

private def splitLines (s : String) : List String :=
  let rec go : List Char → List Char → List String → List String
    | [], cur, acc => (String.ofList cur.reverse :: acc).reverse
    | '\n' :: cs, cur, acc => go cs [] (String.ofList cur.reverse :: acc)
    | c :: cs, cur, acc => go cs (c :: cur) acc
  go s.toList [] []

private def scanLinesAux :
    Nat → List String → Option PendingDecl → List NamedLayout → List NamedLayout
  | _, [], some p, acc =>
      match parseLayoutExpr p.buf with
      | .ok e => ({ name := p.name, sourceKind := p.sourceKind, expr := e, line := p.startLine } :: acc).reverse
      | .error _ => acc.reverse
  | _, [], none, acc => acc.reverse
  | lineNum, rawLine :: rest, some p, acc =>
      let clean := trimStr (stripLineComment rawLine)
      let buf' := p.buf ++ " " ++ clean
      let (dp, da) := bracketDelta clean
      let pDepth' := p.parenDepth + dp
      let aDepth' := p.angleDepth + da
      let done := (pDepth' ≤ 0 && aDepth' ≤ 0) || endsWithChar clean ';' || p.linesLeft == 0
      if done then
        let acc' :=
          match parseLayoutExpr buf' with
          | .ok e => { name := p.name, sourceKind := p.sourceKind, expr := e, line := p.startLine } :: acc
          | .error _ => acc
        scanLinesAux (lineNum + 1) rest none acc'
      else
        let p' : PendingDecl := {
          p with
          buf := buf'
          parenDepth := pDepth'
          angleDepth := aDepth'
          linesLeft := p.linesLeft - 1
        }
        scanLinesAux (lineNum + 1) rest (some p') acc
  | lineNum, rawLine :: rest, none, acc =>
      let clean := trimStr (stripLineComment rawLine)
      if clean.isEmpty then
        scanLinesAux (lineNum + 1) rest none acc
      else
        match splitFirstAssign clean with
        | none =>
            let inlines := extractInlineSwizzles lineNum clean
            scanLinesAux (lineNum + 1) rest none (inlines.reverse ++ acc)
        | some (lhs, rhs) =>
            match classifyLhs lhs with
            | none =>
                let inlines := extractInlineSwizzles lineNum clean
                scanLinesAux (lineNum + 1) rest none (inlines.reverse ++ acc)
            | some (kind, name) =>
                if rhs.isEmpty then
                  scanLinesAux (lineNum + 1) rest none acc
                else
                  let (dp, da) := bracketDelta rhs
                  if dp ≤ 0 && da ≤ 0 then
                    let acc' :=
                      match parseLayoutExpr rhs with
                      | .ok e => { name := name, sourceKind := kind, expr := e, line := lineNum } :: acc
                      | .error _ => (extractInlineSwizzles lineNum clean).reverse ++ acc
                    scanLinesAux (lineNum + 1) rest none acc'
                  else if looksLikeLayoutStart rhs then
                    let p : PendingDecl := {
                      startLine := lineNum
                      sourceKind := kind
                      name := name
                      buf := rhs
                      parenDepth := dp
                      angleDepth := da
                      linesLeft := 16
                    }
                    scanLinesAux (lineNum + 1) rest (some p) acc
                  else
                    let inlines := extractInlineSwizzles lineNum clean
                    scanLinesAux (lineNum + 1) rest none (inlines.reverse ++ acc)

/-- Scan a CUTLASS C++20 (`.hpp`/`.cu`) or Python CuTe DSL (`.py`) source file
    and extract all named layout declarations (`using Name = ...;` and `name = cute.make_...`). -/
def scanSource (src : String) : List NamedLayout :=
  scanLinesAux 1 (splitLines src) none []

end TileCert.Bridge
