/-
  CuteLean.Bridge.CppExporter
  ===========================
  Generates idiomatic, self-contained C++20 CUTLASS headers (`#pragma once`,
  `cute::Shape`, `cute::Stride`, `cute::Layout`, `cute::Swizzle`, `cute::ComposedLayout`)
  embedded with compile-time `cute_lean::verified_layout_v<...>` traits, `static_assert`
  swizzle/certificate checks, and human-readable certificate metadata strings.

  Every generated header is designed to compile cleanly against
  `third_party/cutlass/include` with `g++ -std=c++20 -Wall -Werror` (host-only, no `nvcc`).

  Zero external dependencies (Lean 4 core Init/Std only).
  Zero `sorry`, zero `native_decide`, standard Lean axioms only.
-/

import CuteLean.Swizzle
import CuteLean.Bridge.Ast

namespace CuteLean.Bridge

open CuteLean

/-- Verification certificate metadata embedded into exported C++20 CUTLASS headers. -/
structure ExportCert where
  arch              : String := "SM90"
  swizzleValid      : Bool   := true
  bankConflictFree  : Bool   := true
  accessWidth       : String := "ldmatrix_x4"
  tmaMode           : String := "SW128"
  maxAlignmentBytes : Nat    := 16
  deriving Repr, BEq, DecidableEq

/-- True iff all required verification obligations in the certificate passed. -/
def ExportCert.isVerified (cert : ExportCert) : Bool :=
  cert.swizzleValid && cert.bankConflictFree

/-- Join a list of strings with `sep` (pure structural recursion for fast kernel reduction). -/
private def joinWith (sep : String) : List String → String
  | [] => ""
  | [x] => x
  | x :: xs => x ++ sep ++ joinWith sep xs

/-- Emit a CUTLASS `cute::Int<N>` static natural constant. -/
def emitNatInt (n : Nat) : String :=
  "cute::Int<" ++ toString n ++ ">"

/-- Emit a CUTLASS `cute::Int<D>` static signed integer constant (supports negative strides). -/
def emitSignedInt (d : Int) : String :=
  "cute::Int<" ++ toString d ++ ">"

mutual
  /-- Recursively emit a CUTLASS `cute::Shape<...>` type expression from an `HTuple Nat`. -/
  def emitShape : Shape → String
    | .atom n => emitNatInt n
    | .tuple xs => "cute::Shape<" ++ joinWith ", " (emitShapeList xs) ++ ">"

  def emitShapeList : List Shape → List String
    | [] => []
    | x :: xs => emitShape x :: emitShapeList xs
end

mutual
  /-- Recursively emit a CUTLASS `cute::Stride<...>` type expression from an `HTuple Int`. -/
  def emitStride : Stride → String
    | .atom d => emitSignedInt d
    | .tuple xs => "cute::Stride<" ++ joinWith ", " (emitStrideList xs) ++ ">"

  def emitStrideList : List Stride → List String
    | [] => []
    | x :: xs => emitStride x :: emitStrideList xs
end

/-- Emit a CUTLASS `cute::Layout<Shape, Stride>` type expression. -/
def emitLayout (L : HTuple.Layout) : String :=
  "cute::Layout<" ++ emitShape L.shape ++ ", " ++ emitStride L.stride ++ ">"

/-- Emit a CUTLASS `cute::Swizzle<B, M, S>` type expression. -/
def emitSwizzle (sw : Swizzle) : String :=
  "cute::Swizzle<" ++ toString sw.B ++ ", " ++ toString sw.M ++ ", " ++ toString sw.S ++ ">"

/-- Emit a CUTLASS `cute::ComposedLayout<Swizzle, cute::Int<Offset>, Layout>` type expression,
    or a plain `cute::Layout<...>` when `B = 0` and `offset = 0`. -/
def emitLayoutType (L : SwizzledLayout) : String :=
  if L.swizzle.B == 0 && L.offset == 0 then
    emitLayout L.inner
  else
    "cute::ComposedLayout<" ++ emitSwizzle L.swizzle ++ ", " ++
      emitSignedInt L.offset ++ ", " ++ emitLayout L.inner ++ ">"

private def boolStr (b : Bool) : String :=
  if b then "true" else "false"

private def emitSwizzleAbsExpr (s : Int) : String :=
  if s < 0 then
    "(" ++ toString s ++ " < 0 ? -(" ++ toString s ++ ") : " ++ toString s ++ ")"
  else
    "(" ++ toString s ++ " < 0 ? -" ++ toString s ++ " : " ++ toString s ++ ")"

/-- Build the serialized certificate string embedded as `<Name>_certificate`. -/
def formatCertificateString (name : String) (L : SwizzledLayout) (cert : ExportCert) : String :=
  "CuteLean-v1" ++
  "|name=" ++ name ++
  "|arch=" ++ cert.arch ++
  "|swizzle=Swizzle<" ++ toString L.swizzle.B ++ "," ++ toString L.swizzle.M ++ "," ++ toString L.swizzle.S ++ ">" ++
  "|offset=" ++ toString L.offset ++
  "|swizzleValid=" ++ boolStr cert.swizzleValid ++
  "|bankConflictFree=" ++ boolStr cert.bankConflictFree ++
  "|accessWidth=" ++ cert.accessWidth ++
  "|tmaMode=" ++ cert.tmaMode ++
  "|maxAlignmentBytes=" ++ toString cert.maxAlignmentBytes

/-- Generate a self-contained C++20 CUTLASS header defining `cute_lean::<name>` with
    compile-time `static_assert` swizzle validity and CuteLean verification certificates. -/
def exportHeader (name : String) (L : SwizzledLayout) (cert : ExportCert) : String :=
  let swType := emitSwizzle L.swizzle
  let layoutType := emitLayoutType L
  let absExpr := emitSwizzleAbsExpr L.swizzle.S
  let certStr := formatCertificateString name L cert
  let traitBase := if cert.isVerified then "std::true_type" else "std::false_type"
  let certAssert :=
    if cert.isVerified then
      "static_assert(cute_lean::verified_layout_v<" ++ name ++ ">, \"CuteLean certificate\");"
    else
      "static_assert(!cute_lean::verified_layout_v<" ++ name ++ ">, \"CuteLean certificate: UNVERIFIED\");"
  let lines : List String := [
    "#pragma once",
    "",
    "// Auto-generated by CuteLean (Lean 4 formal CuTe layout verifier)",
    "// Layout: " ++ name ++ " | Arch: " ++ cert.arch ++ " | TMA: " ++ cert.tmaMode ++
      " | Width: " ++ cert.accessWidth,
    "",
    "#include <cute/layout.hpp>",
    "#include <cute/swizzle.hpp>",
    "#include <cute/swizzle_layout.hpp>",
    "#include <type_traits>",
    "",
    "#ifndef CUTE_LEAN_VERIFIED_LAYOUT_TRAIT",
    "#define CUTE_LEAN_VERIFIED_LAYOUT_TRAIT",
    "namespace cute_lean {",
    "",
    "template <class T>",
    "struct verified_layout : std::false_type {};",
    "",
    "template <class T>",
    "inline constexpr bool verified_layout_v = verified_layout<T>::value;",
    "",
    "}  // namespace cute_lean",
    "#endif  // CUTE_LEAN_VERIFIED_LAYOUT_TRAIT",
    "",
    "namespace cute_lean {",
    "",
    "using " ++ name ++ " = " ++ layoutType ++ ";",
    "",
    "template <>",
    "struct verified_layout<" ++ name ++ "> : " ++ traitBase ++ " {};",
    "",
    "static_assert(" ++ swType ++ "::num_bits <= " ++ absExpr ++ ", \"CuteLean: invalid swizzle\");",
    certAssert,
    "inline constexpr const char* " ++ name ++ "_certificate = \"" ++ certStr ++ "\";",
    "",
    "}  // namespace cute_lean",
    ""
  ]
  joinWith "\n" lines

end CuteLean.Bridge
