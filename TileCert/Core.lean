/-
  TileCert.Core
  =============
  Core hierarchical tuple (HTuple), Shape, Stride, congruence,
  colexicographical coordinate bijections (`idx2crd` / `crd2idx`),
  and layout offset evaluation (`crd2offset`), following
  Cris Cecka, "CuTe Layout Representation and Algebra" (arXiv:2603.02298v2)
  and NVIDIA CUTLASS PyCuTe (`python/pycute/int_tuple.py`).

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry` and only standard axioms.
-/

namespace TileCert

/-- Hierarchical tuple tree: either a terminal atom or a list of nested `HTuple`s. -/
inductive HTuple (α : Type) where
  | atom : α → HTuple α
  | tuple : List (HTuple α) → HTuple α
  deriving Repr, BEq

/-- A CuTe shape tree over natural numbers (valid shapes have strictly positive atoms). -/
abbrev Shape := HTuple Nat

/-- A CuTe stride tree over integers (allows 0 broadcast strides and negative strides). -/
abbrev Stride := HTuple Int

/-- A CuTe natural coordinate tree. -/
abbrev Coord := HTuple Nat

namespace HTuple

/-- Outer rank of an `HTuple`: `1` for an atom, length of outer list for a tuple. -/
def rank {α : Type} : HTuple α → Nat
  | .atom _ => 1
  | .tuple xs => xs.length

mutual
  /-- Nesting depth of an `HTuple`: `0` for an atom, `1 + max depth` for a tuple. -/
  def depth {α : Type} : HTuple α → Nat
    | .atom _ => 0
    | .tuple xs => 1 + depthList xs

  def depthList {α : Type} : List (HTuple α) → Nat
    | [] => 0
    | x :: xs => max (depth x) (depthList xs)
end

mutual
  /-- Flatten an `HTuple` into a left-to-right list of its terminal atoms. -/
  def flatten {α : Type} : HTuple α → List α
    | .atom a => [a]
    | .tuple xs => flattenList xs

  def flattenList {α : Type} : List (HTuple α) → List α
    | [] => []
    | x :: xs => flatten x ++ flattenList xs
end

mutual
  /-- Total size (product of all terminal atoms) of a `Shape`. -/
  def size : Shape → Nat
    | .atom n => n
    | .tuple xs => sizeList xs

  def sizeList : List Shape → Nat
    | [] => 1
    | x :: xs => size x * sizeList xs
end

mutual
  /-- Predicate stating that every terminal atom in a `Shape` is strictly positive (`> 0`). -/
  def ValidShape : Shape → Prop
    | .atom n => 0 < n
    | .tuple xs => ValidShapeList xs

  def ValidShapeList : List Shape → Prop
    | [] => True
    | x :: xs => ValidShape x ∧ ValidShapeList xs
end

mutual
  /-- Structural tree congruence (`~`): identical tree branching structure down to atoms. -/
  def Congruent {α β : Type} : HTuple α → HTuple β → Prop
    | .atom _, .atom _ => True
    | .tuple xs, .tuple ys => CongruentList xs ys
    | _, _ => False

  def CongruentList {α β : Type} : List (HTuple α) → List (HTuple β) → Prop
    | [], [] => True
    | x :: xs, y :: ys => Congruent x y ∧ CongruentList xs ys
    | _, _ => False
end

mutual
  /-- Weak congruence (`≲`, arXiv:2603.02298v2 Def. 2.4): `a ≲ b` if `a` is an atom,
      or both are tuples of equal length with componentwise weak congruence. -/
  def WeakCongruent {α β : Type} : HTuple α → HTuple β → Prop
    | .atom _, _ => True
    | .tuple xs, .tuple ys => WeakCongruentList xs ys
    | .tuple _, .atom _ => False

  def WeakCongruentList {α β : Type} : List (HTuple α) → List (HTuple β) → Prop
    | [], [] => True
    | x :: xs, y :: ys => WeakCongruent x y ∧ WeakCongruentList xs ys
    | _, _ => False
end

mutual
  /-- Predicate stating that `c` is a congruent, in-bounds natural coordinate for shape `s`. -/
  def InBoundsCoord : Coord → Shape → Prop
    | .atom c, .atom n => c < n
    | .tuple cs, .tuple ss => InBoundsCoordList cs ss
    | _, _ => False

  def InBoundsCoordList : List Coord → List Shape → Prop
    | [], [] => True
    | c :: cs, s :: ss => InBoundsCoord c s ∧ InBoundsCoordList cs ss
    | _, _ => False
end

/-! ### Basic Structural Theorems -/

mutual
  theorem size_pos : ∀ {s : Shape}, ValidShape s → 0 < size s
    | .atom _, h => h
    | .tuple _, h => sizeList_pos h

  theorem sizeList_pos : ∀ {xs : List Shape}, ValidShapeList xs → 0 < sizeList xs
    | [], _ => by simp [sizeList]
    | _ :: _, ⟨hx, hxs⟩ => Nat.mul_pos (size_pos hx) (sizeList_pos hxs)
end

mutual
  theorem size_eq_flatten_prod : ∀ (s : Shape), size s = (flatten s).foldl (· * ·) 1
    | .atom n => by simp [size, flatten]
    | .tuple xs => sizeList_eq_flatten_prod xs

  theorem sizeList_eq_flatten_prod : ∀ (xs : List Shape), sizeList xs = (flattenList xs).foldl (· * ·) 1
    | [] => by simp [sizeList, flattenList]
    | x :: xs => by
      simp only [sizeList, flattenList, List.foldl_append]
      rw [← size_eq_flatten_prod x, sizeList_eq_flatten_prod xs]
      have hfold : ∀ (l : List Nat) (acc : Nat), l.foldl (· * ·) acc = acc * l.foldl (· * ·) 1 := by
        intro l
        induction l with
        | nil => intro acc; simp
        | cons a as ih =>
          intro acc
          simp only [List.foldl_cons, Nat.one_mul]
          rw [ih (acc * a), ih a, Nat.mul_assoc]
      rw [hfold (flattenList xs) (size x)]
end

mutual
  theorem congruent_refl {α : Type} : ∀ (t : HTuple α), Congruent t t
    | .atom _ => trivial
    | .tuple xs => congruentList_refl xs

  theorem congruentList_refl {α : Type} : ∀ (xs : List (HTuple α)), CongruentList xs xs
    | [] => trivial
    | x :: xs => ⟨congruent_refl x, congruentList_refl xs⟩
end

mutual
  theorem congruent_symm {α β : Type} : ∀ {a : HTuple α} {b : HTuple β}, Congruent a b → Congruent b a
    | .atom _, .atom _, _ => trivial
    | .tuple _, .tuple _, h => congruentList_symm h

  theorem congruentList_symm {α β : Type} : ∀ {xs : List (HTuple α)} {ys : List (HTuple β)},
      CongruentList xs ys → CongruentList ys xs
    | [], [], _ => trivial
    | _ :: _, _ :: _, ⟨h1, h2⟩ => ⟨congruent_symm h1, congruentList_symm h2⟩
end

mutual
  theorem congruent_trans {α β γ : Type} : ∀ {a : HTuple α} {b : HTuple β} {c : HTuple γ},
      Congruent a b → Congruent b c → Congruent a c
    | .atom _, .atom _, .atom _, _, _ => trivial
    | .tuple _, .tuple _, .tuple _, h1, h2 => congruentList_trans h1 h2

  theorem congruentList_trans {α β γ : Type} : ∀ {xs : List (HTuple α)} {ys : List (HTuple β)} {zs : List (HTuple γ)},
      CongruentList xs ys → CongruentList ys zs → CongruentList xs zs
    | [], [], [], _, _ => trivial
    | _ :: _, _ :: _, _ :: _, ⟨hx1, hxs1⟩, ⟨hx2, hxs2⟩ =>
        ⟨congruent_trans hx1 hx2, congruentList_trans hxs1 hxs2⟩
end

mutual
  theorem congruent_implies_weak {α β : Type} : ∀ {a : HTuple α} {b : HTuple β},
      Congruent a b → WeakCongruent a b
    | .atom _, .atom _, _ => trivial
    | .tuple _, .tuple _, h => congruentList_implies_weak h

  theorem congruentList_implies_weak {α β : Type} : ∀ {xs : List (HTuple α)} {ys : List (HTuple β)},
      CongruentList xs ys → WeakCongruentList xs ys
    | [], [], _ => trivial
    | _ :: _, _ :: _, ⟨h1, h2⟩ => ⟨congruent_implies_weak h1, congruentList_implies_weak h2⟩
end

/-! ### Colexicographical Coordinate Bijection (`idx2crd` / `crd2idx`) -/

mutual
  /-- Map a 1D linear index to a hierarchical coordinate in colexicographical (column-major,
      innermost-first) order, matching `pycute.idx2crd` and `arXiv:2603.02298v2` §2.2.2. -/
  def idx2crd (i : Nat) : Shape → Coord
    | .atom n => .atom (i % n)
    | .tuple ss => .tuple (idx2crdList i ss)

  def idx2crdList (i : Nat) : List Shape → List Coord
    | [] => []
    | s :: ss => idx2crd (i % size s) s :: idx2crdList (i / size s) ss
end

mutual
  /-- Map a hierarchical natural coordinate to a 1D linear index in colexicographical order,
      matching `pycute.crd2idx` (with default `prefix_product` compact stride). -/
  def crd2idx : Coord → Shape → Nat
    | .atom c, .atom _ => c
    | .tuple cs, .tuple ss => crd2idxList cs ss
    | _, _ => 0

  def crd2idxList : List Coord → List Shape → Nat
    | [], [] => 0
    | c :: cs, s :: ss => crd2idx c s + size s * crd2idxList cs ss
    | _, _ => 0
end

mutual
  /-- Exclusive prefix product of a `Shape` (compact colexicographical strides). -/
  def prefixProduct (init : Nat := 1) : Shape → HTuple Nat
    | .atom _ => .atom init
    | .tuple ss => .tuple (prefixProductList init ss)

  def prefixProductList (init : Nat) : List Shape → List (HTuple Nat)
    | [] => []
    | s :: ss => prefixProduct init s :: prefixProductList (init * size s) ss
end

mutual
  /-- Evaluate a hierarchical coordinate against an arbitrary integer `Stride` tree. -/
  def crd2offset : Coord → Stride → Int
    | .atom c, .atom d => Int.ofNat c * d
    | .tuple cs, .tuple ds => crd2offsetList cs ds
    | _, _ => 0

  def crd2offsetList : List Coord → List Stride → Int
    | [], [] => 0
    | c :: cs, d :: ds => crd2offset c d + crd2offsetList cs ds
    | _, _ => 0
end

/-! ### Bijection Proofs -/

mutual
  /-- `idx2crd` always produces an in-bounds, congruent coordinate for any valid shape. -/
  theorem idx2crd_inBounds : ∀ (i : Nat) {s : Shape}, ValidShape s → InBoundsCoord (idx2crd i s) s
    | i, .atom _, hn => Nat.mod_lt i hn
    | i, .tuple _, hss => idx2crdList_inBounds i hss

  theorem idx2crdList_inBounds : ∀ (i : Nat) {ss : List Shape}, ValidShapeList ss →
      InBoundsCoordList (idx2crdList i ss) ss
    | _, [], _ => trivial
    | i, s :: _, ⟨hs, hss⟩ => ⟨idx2crd_inBounds (i % size s) hs, idx2crdList_inBounds (i / size s) hss⟩
end

mutual
  /-- Any in-bounds coordinate maps via `crd2idx` into `[0, size s)`. -/
  theorem crd2idx_lt_size : ∀ {c : Coord} {s : Shape}, InBoundsCoord c s → crd2idx c s < size s
    | .atom _, .atom _, hc => hc
    | .tuple _, .tuple _, hcs => crd2idxList_lt_size hcs

  theorem crd2idxList_lt_size : ∀ {cs : List Coord} {ss : List Shape},
      InBoundsCoordList cs ss → crd2idxList cs ss < sizeList ss
    | [], [], _ => by simp [crd2idxList, sizeList]
    | c :: cs, s :: ss, ⟨hc, hcs⟩ => by
      simp only [crd2idxList, sizeList]
      have h1 : crd2idx c s < size s := crd2idx_lt_size hc
      have h2 : crd2idxList cs ss < sizeList ss := crd2idxList_lt_size hcs
      have h3 : size s * crd2idxList cs ss + size s ≤ size s * sizeList ss := by
        simpa [Nat.mul_add] using Nat.mul_le_mul_left (size s) h2
      omega
end

mutual
  /-- Fundamental round-trip identity (index → coordinate → index):
      for any valid shape `S` and any `i < size S`, `crd2idx (idx2crd i S) S = i`. -/
  theorem crd2idx_idx2crd : ∀ (i : Nat) {s : Shape}, ValidShape s → i < size s →
      crd2idx (idx2crd i s) s = i
    | i, .atom _, _, hi => by
      simp only [idx2crd, crd2idx]
      exact Nat.mod_eq_of_lt hi
    | i, .tuple _, hss, hi => crd2idxList_idx2crdList i hss hi

  theorem crd2idxList_idx2crdList : ∀ (i : Nat) {ss : List Shape}, ValidShapeList ss → i < sizeList ss →
      crd2idxList (idx2crdList i ss) ss = i
    | i, [], _, hi => by
      simp only [sizeList] at hi
      simp only [idx2crdList, crd2idxList]
      omega
    | i, s :: ss, ⟨hs, hss⟩, hi => by
      simp only [sizeList] at hi
      simp only [idx2crdList, crd2idxList]
      have hpos : 0 < size s := size_pos hs
      have hmod : i % size s < size s := Nat.mod_lt i hpos
      have hdiv : i / size s < sizeList ss := Nat.div_lt_of_lt_mul hi
      rw [crd2idx_idx2crd (i % size s) hs hmod]
      rw [crd2idxList_idx2crdList (i / size s) hss hdiv]
      rw [Nat.add_comm]
      exact Nat.div_add_mod i (size s)
end

mutual
  /-- Inverse round-trip identity (coordinate → index → coordinate):
      for any in-bounds coordinate `c` of shape `S`, `idx2crd (crd2idx c S) S = c`. -/
  theorem idx2crd_crd2idx : ∀ {c : Coord} {s : Shape}, InBoundsCoord c s →
      idx2crd (crd2idx c s) s = c
    | .atom _, .atom _, hx => by
      simp only [crd2idx, idx2crd]
      congr 1
      exact Nat.mod_eq_of_lt hx
    | .tuple _, .tuple _, hcs => by
      simp only [crd2idx, idx2crd]
      congr 1
      exact idx2crdList_crd2idxList hcs

  theorem idx2crdList_crd2idxList : ∀ {cs : List Coord} {ss : List Shape},
      InBoundsCoordList cs ss → idx2crdList (crd2idxList cs ss) ss = cs
    | [], [], _ => rfl
    | c :: cs, s :: ss, ⟨hc, hcs⟩ => by
      simp only [crd2idxList, idx2crdList]
      have hlt : crd2idx c s < size s := crd2idx_lt_size hc
      have hpos : 0 < size s := Nat.lt_of_le_of_lt (Nat.zero_le _) hlt
      have hmod : (crd2idx c s + size s * crd2idxList cs ss) % size s = crd2idx c s := by
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlt]
      have hdiv : (crd2idx c s + size s * crd2idxList cs ss) / size s = crd2idxList cs ss := by
        rw [Nat.add_mul_div_left _ _ hpos, Nat.div_eq_of_lt hlt, Nat.zero_add]
      rw [hmod, hdiv, idx2crd_crd2idx hc, idx2crdList_crd2idxList hcs]
end

/-- A CuTe `Layout` pairs a `Shape` and a `Stride`. -/
structure Layout where
  shape : Shape
  stride : Stride
  deriving Repr, BEq

/-- Well-formedness of a `Layout`: valid positive shape congruent with its stride tree. -/
def Layout.Valid (L : Layout) : Prop :=
  ValidShape L.shape ∧ Congruent L.shape L.stride

/-- Evaluate a `Layout` at a 1D linear index `i` (colexicographical coordinate mapping + stride dot product). -/
def Layout.evalIdx (L : Layout) (i : Nat) : Int :=
  crd2offset (idx2crd i L.shape) L.stride

mutual
  /-- Convert an `HTuple Nat` to a `Stride` (`HTuple Int`). -/
  def toStride : HTuple Nat → Stride
    | .atom n => .atom (Int.ofNat n)
    | .tuple xs => .tuple (toStrideList xs)

  def toStrideList : List (HTuple Nat) → List Stride
    | [] => []
    | x :: xs => toStride x :: toStrideList xs
end

mutual
  /-- Compact colexicographical `Layout` with `prefixProduct` strides evaluates identically to `crd2idx`. -/
  theorem crd2offset_prefixProduct : ∀ (init : Nat) {c : Coord} {s : Shape},
      InBoundsCoord c s →
      crd2offset c (toStride (prefixProduct init s)) = Int.ofNat (init * crd2idx c s)
    | init, .atom x, .atom _, _ => by
      simp only [prefixProduct, toStride, crd2offset, crd2idx, Int.ofNat_eq_natCast]
      rw [← Int.natCast_mul, Nat.mul_comm]
    | init, .tuple _, .tuple _, hcs =>
      crd2offsetList_prefixProductList init hcs

  theorem crd2offsetList_prefixProductList : ∀ (init : Nat) {cs : List Coord} {ss : List Shape},
      InBoundsCoordList cs ss →
      crd2offsetList cs (toStrideList (prefixProductList init ss)) = Int.ofNat (init * crd2idxList cs ss)
    | _, [], [], _ => by
      simp [prefixProductList, toStrideList, crd2offsetList, crd2idxList]
    | init, c :: cs, s :: ss, ⟨hc, hcs⟩ => by
      simp only [prefixProductList, toStrideList, crd2offsetList, crd2idxList]
      rw [crd2offset_prefixProduct init hc, crd2offsetList_prefixProductList (init * size s) hcs]
      simp only [Int.ofNat_eq_natCast]
      rw [← Int.natCast_add, Nat.mul_add, Nat.mul_assoc]
end

/-- For any valid shape `S` and `i < size S`, evaluating the compact layout `(S, prefixProduct S)`
    at index `i` yields `Int.ofNat i`. -/
theorem compact_layout_evalIdx (s : Shape) (hs : ValidShape s) (i : Nat) (hi : i < size s) :
    (Layout.mk s (toStride (prefixProduct 1 s))).evalIdx i = Int.ofNat i := by
  simp only [Layout.evalIdx]
  rw [crd2offset_prefixProduct 1 (idx2crd_inBounds i hs)]
  rw [Nat.one_mul, crd2idx_idx2crd i hs hi]

end HTuple
end TileCert
