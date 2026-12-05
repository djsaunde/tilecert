/-
  TileCert.Bridge.Ast
  ===================
  Abstract syntax tree (AST) for parsed GPU layout expressions from both
  NVIDIA CUTLASS C++20 and Python CuTe DSL (`pycute` / `cute.*`), together with
  exact normalization to `SwizzledLayout` (resolving identity swizzles and
  power-of-two `upcast` / `downcast` bit/element scaling matching
  `third_party/cutlass/include/cute/layout.hpp` and `swizzle_layout.hpp`).

  Zero external dependencies (Lean 4 core Init/Std only).
  Zero `sorry`, zero `native_decide`, standard Lean axioms only.
-/

import TileCert.Swizzle

namespace TileCert.Bridge

open TileCert

mutual
  /-- Structural decidable equality for `HTuple α`. -/
  def htupleDecEq {α : Type} [DecidableEq α] : (a b : HTuple α) → Decidable (a = b)
    | .atom x, .atom y =>
        match decEq x y with
        | isTrue h => isTrue (by rw [h])
        | isFalse h => isFalse (by intro heq; cases heq; exact h rfl)
    | .tuple xs, .tuple ys =>
        match htupleListDecEq xs ys with
        | isTrue h => isTrue (by rw [h])
        | isFalse h => isFalse (by intro heq; cases heq; exact h rfl)
    | .atom _, .tuple _ => isFalse (by intro h; cases h)
    | .tuple _, .atom _ => isFalse (by intro h; cases h)

  def htupleListDecEq {α : Type} [DecidableEq α] :
      (xs ys : List (HTuple α)) → Decidable (xs = ys)
    | [], [] => isTrue rfl
    | [], _ :: _ => isFalse (by intro h; cases h)
    | _ :: _, [] => isFalse (by intro h; cases h)
    | x :: xs, y :: ys =>
        match htupleDecEq x y, htupleListDecEq xs ys with
        | isTrue hx, isTrue hxs => isTrue (by rw [hx, hxs])
        | isFalse hx, _ => isFalse (by intro h; cases h; exact hx rfl)
        | _, isFalse hxs => isFalse (by intro h; cases h; exact hxs rfl)
end

instance {α : Type} [DecidableEq α] : DecidableEq (HTuple α) := htupleDecEq

instance : DecidableEq HTuple.Layout := fun a b =>
  match a, b with
  | ⟨s1, d1⟩, ⟨s2, d2⟩ =>
      match decEq s1 s2, decEq d1 d2 with
      | isTrue hs, isTrue hd => isTrue (by rw [hs, hd])
      | isFalse hs, _ => isFalse (by intro h; cases h; exact hs rfl)
      | _, isFalse hd => isFalse (by intro h; cases h; exact hd rfl)

instance : DecidableEq SwizzledLayout := fun a b =>
  match a, b with
  | ⟨sw1, o1, i1⟩, ⟨sw2, o2, i2⟩ =>
      match decEq sw1 sw2, decEq o1 o2, decEq i1 i2 with
      | isTrue h1, isTrue h2, isTrue h3 => isTrue (by rw [h1, h2, h3])
      | isFalse h1, _, _ => isFalse (by intro h; cases h; exact h1 rfl)
      | _, isFalse h2, _ => isFalse (by intro h; cases h; exact h2 rfl)
      | _, _, isFalse h3 => isFalse (by intro h; cases h; exact h3 rfl)

/-- AST of parsed CuTe / CUTLASS layout expressions. -/
inductive LayoutExpr where
  | plain (L : HTuple.Layout)
  | swizzle (sw : Swizzle)
  | composed (L : SwizzledLayout)
  | upcast (bits : Nat) (inner : LayoutExpr)
  | downcast (bits : Nat) (inner : LayoutExpr)
  deriving Repr, BEq, DecidableEq

/-- A named layout declaration extracted from a C++20 CUTLASS or Python CuTe DSL source file. -/
structure NamedLayout where
  name : String
  sourceKind : String
  expr : LayoutExpr
  line : Nat := 0
  deriving Repr, BEq, DecidableEq

/-- Identity byte-space swizzle (`Swizzle<0, 4, 3>`, SM90/SM100 `INTERLEAVE`). -/
def identitySwizzle : Swizzle := ⟨0, 4, 3⟩

/-- Compute `log2 n` when `n` is a strictly positive power of two (`1, 2, 4, 8, ...`),
    returning `none` otherwise. Structurally terminating over `fuel`. -/
def exactLog2Aux : Nat → Nat → Nat → Option Nat
  | 0, _, _ => none
  | _ + 1, 1, acc => some acc
  | fuel + 1, n, acc =>
      if n == 0 || n % 2 != 0 then none
      else exactLog2Aux fuel (n / 2) (acc + 1)

/-- Return `some k` iff `n = 2 ^ k` (for `n > 0`), else `none`. -/
def exactLog2? (n : Nat) : Option Nat :=
  if n == 0 then none
  else exactLog2Aux (n + 1) n 0

/-- Ceiling division `⌈a / b⌉` for `b > 0` (matches `cute::ceil_div`). -/
def ceilDiv (a b : Nat) : Nat :=
  if b == 0 then 0 else (a + b - 1) / b

mutual
  /-- Exact CUTLASS `upcast<N>(shape, stride)` (`include/cute/layout.hpp` lines 1849–1866):
      coalesces `N` contiguous fine-grained elements (e.g., bits or bytes) into 1 coarse element. -/
  def upcastShapeStride (factor : Nat) : Shape → Stride → Option (Shape × Stride)
    | .atom s, .atom d =>
        if factor == 0 then none
        else if d == 0 then
          some (.atom s, .atom 0)
        else
          let ad := d.natAbs
          if ad % factor == 0 || factor % ad == 0 then
            let shapeScale := ceilDiv factor ad
            let s' := ceilDiv s shapeScale
            let dAbs' := ceilDiv ad factor
            let d' : Int := if d < 0 then -(Int.ofNat dAbs') else Int.ofNat dAbs'
            some (.atom s', .atom d')
          else
            none
    | .tuple ss, .tuple ds =>
        match upcastShapeStrideList factor ss ds with
        | some (ss', ds') => some (.tuple ss', .tuple ds')
        | none => none
    | _, _ => none

  def upcastShapeStrideList (factor : Nat) :
      List Shape → List Stride → Option (List Shape × List Stride)
    | [], [] => some ([], [])
    | s :: ss, d :: ds =>
        match upcastShapeStride factor s d, upcastShapeStrideList factor ss ds with
        | some (s', d'), some (ss', ds') => some (s' :: ss', d' :: ds')
        | _, _ => none
    | _, _ => none
end

mutual
  /-- Exact CUTLASS `downcast<N>(shape, stride)` (`include/cute/layout.hpp` lines 1884–1895):
      splits each unit-stride element into `N` finer-grained elements (multiplying unit-stride
      shapes by `N` and all other strides by `N`). -/
  def downcastShapeStride (factor : Nat) : Shape → Stride → Option (Shape × Stride)
    | .atom s, .atom d =>
        if factor == 0 then none
        else if d == 1 || d == -1 then
          some (.atom (s * factor), .atom d)
        else
          some (.atom s, .atom (d * Int.ofNat factor))
    | .tuple ss, .tuple ds =>
        match downcastShapeStrideList factor ss ds with
        | some (ss', ds') => some (.tuple ss', .tuple ds')
        | none => none
    | _, _ => none

  def downcastShapeStrideList (factor : Nat) :
      List Shape → List Stride → Option (List Shape × List Stride)
    | [], [] => some ([], [])
    | s :: ss, d :: ds =>
        match downcastShapeStride factor s d, downcastShapeStrideList factor ss ds with
        | some (s', d'), some (ss', ds') => some (s' :: ss', d' :: ds')
        | _, _ => none
    | _, _ => none
end

/-- Apply CUTLASS `upcast<factor>` to a `SwizzledLayout` when `factor` is a power of two,
    the offset is divisible by `factor`, and all static strides satisfy the divisibility condition. -/
def upcastSwizzledLayout (factor : Nat) (L : SwizzledLayout) : Option SwizzledLayout := do
  let k ← exactLog2? factor
  let fInt := Int.ofNat factor
  if L.offset % fInt != 0 then none
  let (s', d') ← upcastShapeStride factor L.inner.shape L.inner.stride
  some {
    swizzle := L.swizzle.upcastLog2 k
    offset  := L.offset / fInt
    inner   := ⟨s', d'⟩
  }

/-- Apply CUTLASS `downcast<factor>` to a `SwizzledLayout` when `factor` is a power of two. -/
def downcastSwizzledLayout (factor : Nat) (L : SwizzledLayout) : Option SwizzledLayout := do
  let k ← exactLog2? factor
  let (s', d') ← downcastShapeStride factor L.inner.shape L.inner.stride
  some {
    swizzle := L.swizzle.downcastLog2 k
    offset  := L.offset * Int.ofNat factor
    inner   := ⟨s', d'⟩
  }

namespace LayoutExpr

/-- Normalize a `LayoutExpr` into a `SwizzledLayout`:
    - `plain L` uses the identity swizzle `⟨0, 4, 3⟩` with offset `0`.
    - `composed L` returns `some L`.
    - `swizzle _` has no inner layout and returns `none`.
    - `upcast factor inner` / `downcast factor inner` resolve power-of-two bit/byte/element
      scaling factors on both the swizzle functor and the inner layout. -/
def toSwizzledLayout? : LayoutExpr → Option SwizzledLayout
  | .plain L => some { swizzle := identitySwizzle, offset := 0, inner := L }
  | .swizzle _ => none
  | .composed L => some L
  | .upcast factor inner => do
      let L ← inner.toSwizzledLayout?
      upcastSwizzledLayout factor L
  | .downcast factor inner => do
      let L ← inner.toSwizzledLayout?
      downcastSwizzledLayout factor L

/-- Extract the swizzle functor of a `LayoutExpr`, resolving any enclosing `upcast` / `downcast`
    power-of-two scaling factors. Returns `none` for plain unswizzled layouts. -/
def swizzlePortion : LayoutExpr → Option Swizzle
  | .plain _ => none
  | .swizzle sw => some sw
  | .composed L => some L.swizzle
  | .upcast factor inner => do
      let k ← exactLog2? factor
      let sw ← inner.swizzlePortion
      some (sw.upcastLog2 k)
  | .downcast factor inner => do
      let k ← exactLog2? factor
      let sw ← inner.swizzlePortion
      some (sw.downcastLog2 k)

/-- Extract the effective `Shape` of a `LayoutExpr` (resolving `upcast` / `downcast`). -/
def shape? : LayoutExpr → Option Shape
  | .plain L => some L.shape
  | .swizzle _ => none
  | .composed L => some L.inner.shape
  | e@(.upcast _ _) => (e.toSwizzledLayout?).map (fun L => L.inner.shape)
  | e@(.downcast _ _) => (e.toSwizzledLayout?).map (fun L => L.inner.shape)

end LayoutExpr

/-! ### Verified Kernel-Checked Sanity Theorems (`decide`, Zero `sorry`) -/

/-- Byte-space SM90 `K_SW128` (`Swizzle<3,4,3> ∘ 0 ∘ (8, 128):(128, 1)`) upcasted by 2 bytes/elem
    normalizes to the exact FP16 hardware atom `HardwareAtoms.layout_K_SW128_f16`. -/
theorem upcast_sm90_k_sw128_bytes_to_f16 :
    let byteAtom : SwizzledLayout := {
      swizzle := HardwareAtoms.sm90Sw128Bytes
      offset  := 0
      inner   := ⟨.tuple [.atom 8, .atom 128], .tuple [.atom 128, .atom 1]⟩
    }
    (LayoutExpr.upcast 2 (.composed byteAtom)).toSwizzledLayout? =
      some HardwareAtoms.layout_K_SW128_f16 := by
  decide

/-- Downcasting `HardwareAtoms.layout_K_SW128_f16` by 2 bytes/elem recovers the byte-space SM90
    `K_SW128` layout exactly. -/
theorem downcast_sm90_k_sw128_f16_to_bytes :
    let byteAtom : SwizzledLayout := {
      swizzle := HardwareAtoms.sm90Sw128Bytes
      offset  := 0
      inner   := ⟨.tuple [.atom 8, .atom 128], .tuple [.atom 128, .atom 1]⟩
    }
    (LayoutExpr.downcast 2 (.composed HardwareAtoms.layout_K_SW128_f16)).toSwizzledLayout? =
      some byteAtom := by
  decide

/-- Plain layouts normalize with the identity swizzle `⟨0, 4, 3⟩` and zero offset. -/
theorem plain_toSwizzledLayout_identity :
    let L : HTuple.Layout := ⟨.tuple [.atom 8, .atom 64], .tuple [.atom 64, .atom 1]⟩
    (LayoutExpr.plain L).toSwizzledLayout? = some ⟨⟨0, 4, 3⟩, 0, L⟩ ∧
    (LayoutExpr.plain L).swizzlePortion = none ∧
    (LayoutExpr.plain L).shape? = some L.shape := by
  decide

/-- Non-power-of-two upcast factors are rejected cleanly (`none`). -/
theorem upcast_non_pow2_rejected :
    (LayoutExpr.upcast 3 (.swizzle HardwareAtoms.sm90Sw128Bytes)).swizzlePortion = none := by
  decide

end TileCert.Bridge
