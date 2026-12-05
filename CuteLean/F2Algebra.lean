/-
  CuteLean.F2Algebra
  ==================
  Mechanized `F2`-stride layout algebra (`coalesce`, `compose`, `right_inverse`, and
  semi-linearity over GF(2)) aligned with NVIDIA's official 2026 `NVlabs/CuTe` reference
  implementation (`pycute/stride.py`, `pycute/layout.py`, `pycute/algebra.py`, CuTe Whitepaper §2.4.4).

  Core Mechanized Theorems (universal, zero Mathlib, zero `sorry`, zero `native_decide`):
  1. `F2.mul_eq_zero_iff` & `F2.mul_right_cancel` — `GF(2)[x]` is an integral domain.
  2. `isPow2_of_sub_one_xor_eq` — characterizes Cris Cecka's O(1) `F2` coalescing
     predicate `(s_a - 1) * d_a + d_b == (2 * s_a - 1) * d_a` (`NVlabs/CuTe/pycute/stride.py:192`)
     as exact power-of-two extent when `d_a ≠ 0`.
  3. `coalesceFlatF2_eval` & `coalesceFlatF2_size` — **universal soundness of `F2` coalescing**
     for arbitrary positive extents (not restricted to powers of two).
  4. `evalFlatF2_xor` — **Semi-linearity over GF(2)** (CuTe Whitepaper §2.4.4):
     for any power-of-two `F2` layout `ms`, `evalFlatF2 ms (x ^^^ y) = evalFlatF2 ms x + evalFlatF2 ms y`.
  5. `composePow2F2` & `composePow2F2_sound` — **total, universally sound `F2`-on-`F2` layout
     composition** on power-of-two `F2` layouts via GF(2) basis-bit decomposition + coalescing.
  6. `rightInverseFlatF2` & `rightInverseFlatF2_sound` — exact `NVlabs/CuTe` XOR back-substitution
     right inverse strengthened with our exact O(log s) basis-bit soundness guard (fixing the
     32/64-entry power-of-two bug we discovered in `NVlabs/CuTe` on `(4,4,4):(F4,F1,F18)` AND
     the non-pow2 bug on `(5,5):(F1,F2)`), with a universal kernel-checked soundness proof:
     `∀ k < flatSize R, evalFlatF2 A (evalFlatF2 R k).val = F2.mk k`.
-/

import CuteLean.F2

namespace CuteLean

/-! ### 1. Integral Domain Laws for `F2` & Power-of-Two Characterization -/

namespace F2

@[simp] theorem mk_zero : F2.mk 0 = 0 := rfl
@[simp] theorem mk_one : F2.mk 1 = 1 := rfl
@[simp] theorem zero_val : (0 : F2).val = 0 := rfl
@[simp] theorem one_val : (1 : F2).val = 1 := rfl

instance : LawfulBEq F2 where
  eq_of_beq {a b} h := by
    cases a; cases b
    have h1 : _ == _ := h
    simp only [BEq.beq] at h1
    congr
    exact Nat.eq_of_beq_eq_true h1
  rfl {a} := by
    cases a
    exact Nat.beq_refl _

/-- `F2 = GF(2)[x]` has no zero divisors: `a * b = 0 ↔ a = 0 ∨ b = 0`. -/
theorem mul_eq_zero_iff (a b : F2) : a * b = 0 ↔ a = 0 ∨ b = 0 := by
  constructor
  · intro h
    by_cases ha : a.val = 0
    · exact Or.inl (F2.ext ha)
    · by_cases hb : b.val = 0
      · exact Or.inr (F2.ext hb)
      · exfalso
        have hbl := clmul_bitLength_bound ha hb
        have hval : (a * b).val = 0 := congrArg F2.val h
        have h0 : clmul a.val b.val = 0 := hval
        rw [h0, natBitLength_zero] at hbl
        have haPos := natBitLength_pos ha
        have hbPos := natBitLength_pos hb
        omega
  · rintro (rfl | rfl)
    · exact zero_mul b
    · exact mul_zero a

/-- Right cancellation in `F2 = GF(2)[x]`: `c ≠ 0 → a * c = b * c → a = b`. -/
theorem mul_right_cancel {a b c : F2} (hc : c ≠ 0) (h : a * c = b * c) : a = b := by
  have hsub : (a + b) * c = 0 := by
    rw [add_mul, h, add_self]
  rcases (mul_eq_zero_iff (a + b) c).mp hsub with hab | hc0
  · have h2 := congrArg (fun x => x + b) hab
    simpa [add_assoc, add_self, add_zero, zero_add] using h2
  · exact absurd hc0 hc

end F2

/-- Predicate stating that `n` is a power of two (`∃ k, n = 2 ^ k`). -/
def IsPow2 (n : Nat) : Prop := ∃ k : Nat, n = 2 ^ k

/-- Executable power-of-two test: `n > 0 ∧ (n &&& (n - 1)) == 0`. -/
def isPow2Bool (n : Nat) : Bool := n != 0 && (n &&& (n - 1)) == 0

private theorem nat_xor_eq_add_implies_and_zero (a b : Nat) (h : a ^^^ b = a + b) :
    a &&& b = 0 := by
  have hadd : ∀ x y : Nat, x + y = (x ^^^ y) + 2 * (x &&& y) := by
    intro x y
    suffices hs : ∀ s x y, x + y = s → x + y = (x ^^^ y) + 2 * (x &&& y) from hs (x + y) x y rfl
    intro s
    refine Nat.strongRecOn s (fun s ih x y hsum => ?_)
    by_cases hxy : x = 0 ∧ y = 0
    · rcases hxy with ⟨rfl, rfl⟩; rfl
    · have hsub : x / 2 + y / 2 < s := by omega
      have hih := ih (x / 2 + y / 2) hsub (x / 2) (y / 2) rfl
      have hxor_div : (x ^^^ y) / 2 = (x / 2) ^^^ (y / 2) := by
        apply Nat.eq_of_testBit_eq; intro i
        rw [Nat.testBit_xor, ← Nat.testBit_succ, ← Nat.testBit_succ, ← Nat.testBit_succ, Nat.testBit_xor]
      have hand_div : (x &&& y) / 2 = (x / 2) &&& (y / 2) := by
        apply Nat.eq_of_testBit_eq; intro i
        rw [Nat.testBit_and, ← Nat.testBit_succ, ← Nat.testBit_succ, ← Nat.testBit_succ, Nat.testBit_and]
      have hxor_mod : (x ^^^ y) % 2 = (x % 2 + y % 2) % 2 := by
        have htb := Nat.testBit_xor x y 0
        simp only [Nat.testBit_zero] at htb
        have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
        have hy : y % 2 = 0 ∨ y % 2 = 1 := by omega
        have hz : (x ^^^ y) % 2 = 0 ∨ (x ^^^ y) % 2 = 1 := by omega
        rcases hx with hx | hx <;> rcases hy with hy | hy <;> rcases hz with hz | hz <;>
          simp [hx, hy, hz] at htb ⊢
      have hand_mod : (x &&& y) % 2 = (x % 2) * (y % 2) := by
        have htb := Nat.testBit_and x y 0
        simp only [Nat.testBit_zero] at htb
        have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
        have hy : y % 2 = 0 ∨ y % 2 = 1 := by omega
        have hz : (x &&& y) % 2 = 0 ∨ (x &&& y) % 2 = 1 := by omega
        rcases hx with hx | hx <;> rcases hy with hy | hy <;> rcases hz with hz | hz <;>
          simp [hx, hy, hz] at htb ⊢
      have hx : x % 2 = 0 ∨ x % 2 = 1 := by omega
      have hy : y % 2 = 0 ∨ y % 2 = 1 := by omega
      rcases hx with hx | hx <;> rcases hy with hy | hy <;>
        simp only [hx, hy] at hxor_mod hand_mod <;> omega
  have := hadd a b
  omega

/-- If `n > 0` and `(n &&& (n - 1)) = 0`, then `n` is an exact power of two (`∃ k, n = 2 ^ k`). -/
theorem isPow2_of_and_sub_one_eq_zero {n : Nat} (hn : 0 < n) (hand : n &&& (n - 1) = 0) :
    IsPow2 n := by
  refine Nat.strongRecOn n (fun n ih hn hand => ?_) hn hand
  by_cases hn1 : n = 1
  · exact ⟨0, hn1⟩
  · have hmod : n % 2 = 0 := by
      by_cases ho : n % 2 = 1
      · exfalso
        have hdiv_and : (n &&& (n - 1)) / 2 = (n / 2) &&& ((n - 1) / 2) := by
          apply Nat.eq_of_testBit_eq; intro i
          rw [Nat.testBit_and, ← Nat.testBit_succ, ← Nat.testBit_succ, ← Nat.testBit_succ, Nat.testBit_and]
        have hq_eq : (n - 1) / 2 = n / 2 := by omega
        rw [hand, hq_eq, Nat.and_self] at hdiv_and
        omega
      · omega
    have hq_pos : 0 < n / 2 := by omega
    have hq_lt : n / 2 < n := by omega
    have hdiv_and : (n &&& (n - 1)) / 2 = (n / 2) &&& ((n - 1) / 2) := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_and, ← Nat.testBit_succ, ← Nat.testBit_succ, ← Nat.testBit_succ, Nat.testBit_and]
    have hqm1 : (n - 1) / 2 = n / 2 - 1 := by omega
    rw [hand, hqm1] at hdiv_and
    have ⟨k, hk⟩ := ih (n / 2) hq_lt hq_pos hdiv_and.symm
    exact ⟨k + 1, by rw [Nat.pow_succ']; omega⟩

theorem isPow2_of_isPow2Bool {n : Nat} (h : isPow2Bool n = true) : IsPow2 n := by
  unfold isPow2Bool at h
  simp only [Bool.and_eq_true, bne_iff_ne, beq_iff_eq] at h
  exact isPow2_of_and_sub_one_eq_zero (Nat.pos_of_ne_zero h.1) h.2

/-- Exact exponent `log2` for a power of two (`natBitLength n - 1`). -/
def pow2Log (n : Nat) : Nat := natBitLength n - 1

theorem two_pow_pow2Log {n : Nat} (h : IsPow2 n) : 2 ^ pow2Log n = n := by
  rcases h with ⟨k, rfl⟩
  unfold pow2Log
  rw [natBitLength_pow2]
  simp

/-- **Characterization of `NVlabs/CuTe`'s O(1) `F2` Coalescing Check (`stride.py:192`):**
    For `n > 0`, `(n - 1) ^^^ n = 2 * n - 1` implies `n` is a power of two (`∃ k, n = 2 ^ k`)! -/
theorem isPow2_of_sub_one_xor_eq {n : Nat} (hn : 0 < n) (h : (n - 1) ^^^ n = 2 * n - 1) :
    IsPow2 n := by
  have hsum : (n - 1) ^^^ n = (n - 1) + n := by omega
  have hand := nat_xor_eq_add_implies_and_zero (n - 1) n hsum
  rw [Nat.and_comm] at hand
  exact isPow2_of_and_sub_one_eq_zero hn hand

/-! ### 2. Flat `F2` Layouts & Semi-Linearity over GF(2) (Whitepaper §2.4.4) -/

/-- Flat representation of an `F2Layout`: a list of `(extent, F2 stride)` modes in
    colexicographical (innermost-first) order. -/
abbrev FlatF2Layout := List (Nat × F2)

/-- Total domain size (product of extents) of a `FlatF2Layout`. -/
def flatSize : FlatF2Layout → Nat
  | [] => 1
  | (s, _) :: rest => s * flatSize rest

/-- Every extent in a `FlatF2Layout` is strictly positive (`> 0`). -/
def FlatValid : FlatF2Layout → Prop
  | [] => True
  | (s, _) :: rest => 0 < s ∧ FlatValid rest

/-- Every extent in a `FlatF2Layout` is a power of two (`∃ k, s = 2 ^ k`). -/
def FlatPow2 : FlatF2Layout → Prop
  | [] => True
  | (s, _) :: rest => IsPow2 s ∧ FlatPow2 rest

/-- Executable check that every extent in a `FlatF2Layout` is a power of two. -/
def flatPow2Bool : FlatF2Layout → Bool
  | [] => true
  | (s, _) :: rest => isPow2Bool s && flatPow2Bool rest

theorem flatPow2_of_bool {ms : FlatF2Layout} (h : flatPow2Bool ms = true) : FlatPow2 ms := by
  induction ms with
  | nil => trivial
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    simp only [flatPow2Bool, Bool.and_eq_true] at h
    exact ⟨isPow2_of_isPow2Bool h.1, ih h.2⟩

theorem flatPow2_valid {ms : FlatF2Layout} (h : FlatPow2 ms) : FlatValid ms := by
  induction ms with
  | nil => trivial
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases h with ⟨⟨k, rfl⟩, htl⟩
    exact ⟨Nat.two_pow_pos k, ih htl⟩

theorem flatSize_pos {ms : FlatF2Layout} (h : FlatValid ms) : 0 < flatSize ms := by
  induction ms with
  | nil => decide
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    exact Nat.mul_pos h.1 (ih h.2)

theorem flatSize_append (xs ys : FlatF2Layout) :
    flatSize (xs ++ ys) = flatSize xs * flatSize ys := by
  induction xs with
  | nil => simp [flatSize]
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    simp [flatSize, ih, Nat.mul_assoc]

theorem flatValid_append {xs ys : FlatF2Layout} (hxs : FlatValid xs) (hys : FlatValid ys) :
    FlatValid (xs ++ ys) := by
  induction xs with
  | nil => exact hys
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    exact ⟨hxs.1, ih hxs.2⟩

theorem flatPow2_append {xs ys : FlatF2Layout} (hxs : FlatPow2 xs) (hys : FlatPow2 ys) :
    FlatPow2 (xs ++ ys) := by
  induction xs with
  | nil => exact hys
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    exact ⟨hxs.1, ih hxs.2⟩

theorem flatSize_isPow2 {ms : FlatF2Layout} (h : FlatPow2 ms) : IsPow2 (flatSize ms) := by
  induction ms with
  | nil => exact ⟨0, rfl⟩
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases h with ⟨⟨k1, rfl⟩, htl⟩
    rcases ih htl with ⟨k2, hk2⟩
    exact ⟨k1 + k2, by simp [flatSize, hk2, Nat.pow_add]⟩

/-- Evaluate a `FlatF2Layout` at a linear `Nat` index `idx` (colexicographical `idx2crd`). -/
def evalFlatF2 : FlatF2Layout → Nat → F2
  | [], _ => 0
  | (s, d) :: rest, idx =>
      if s == 0 then 0
      else F2.mk (idx % s) * d + evalFlatF2 rest (idx / s)

theorem evalFlatF2_cons_pos {s : Nat} (hs : 0 < s) (d : F2) (rest : FlatF2Layout) (idx : Nat) :
    evalFlatF2 ((s, d) :: rest) idx = F2.mk (idx % s) * d + evalFlatF2 rest (idx / s) := by
  have hne : s ≠ 0 := Nat.ne_of_gt hs
  simp [evalFlatF2, hne]

theorem evalFlatF2_zero (ms : FlatF2Layout) : evalFlatF2 ms 0 = 0 := by
  induction ms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    unfold evalFlatF2
    by_cases hs : s = 0
    · simp [hs]
    · simp [hs, ih, F2.zero_mul, F2.add_zero]

theorem evalFlatF2_append (xs ys : FlatF2Layout) (hxs : FlatValid xs) (idx : Nat) :
    evalFlatF2 (xs ++ ys) idx = evalFlatF2 xs idx + evalFlatF2 ys (idx / flatSize xs) := by
  induction xs generalizing idx with
  | nil => simp [evalFlatF2, flatSize, F2.zero_add]
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases hxs with ⟨hs, htl⟩
    simp only [List.cons_append, flatSize]
    rw [evalFlatF2_cons_pos hs, evalFlatF2_cons_pos hs, ih htl (idx / s),
        Nat.div_div_eq_div_mul, F2.add_assoc]

theorem evalFlatF2_mod_size (ms : FlatF2Layout) (hms : FlatValid ms) (idx : Nat) :
    evalFlatF2 ms (idx % flatSize ms) = evalFlatF2 ms idx := by
  induction ms generalizing idx with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases hms with ⟨hs, htl⟩
    simp only [flatSize]
    rw [evalFlatF2_cons_pos hs, evalFlatF2_cons_pos hs]
    have hmod : (idx % (s * flatSize tl)) % s = idx % s := by
      have h1 : idx % (s * flatSize tl) = idx % s + s * ((idx / s) % flatSize tl) := Nat.mod_mul
      rw [h1, Nat.add_mul_mod_self_left, Nat.mod_mod]
    have hdiv : (idx % (s * flatSize tl)) / s = (idx / s) % flatSize tl := by
      have h1 : idx % (s * flatSize tl) = idx % s + s * ((idx / s) % flatSize tl) := Nat.mod_mul
      rw [h1, Nat.add_mul_div_left _ _ hs, Nat.div_eq_of_lt (Nat.mod_lt idx hs), Nat.zero_add]
    rw [hmod, hdiv, ih htl (idx / s)]

/-- Convert a hierarchical `F2Layout` into a `FlatF2Layout` by zipping flattened shape and stride. -/
def F2Layout.toFlat (L : F2Layout) : FlatF2Layout :=
  L.shape.flatten.zip L.stride.flatten

/-- Convert a `FlatF2Layout` back into a rank-1 or flat-tuple `F2Layout`. -/
def F2Layout.ofFlat : FlatF2Layout → F2Layout
  | [] => ⟨.atom 1, .atom 0⟩
  | [(s, d)] => ⟨.atom s, .atom d⟩
  | ms => ⟨.tuple (ms.map (fun p => .atom p.1)), .tuple (ms.map (fun p => .atom p.2))⟩

private theorem xor_mod_pow2 (x y k : Nat) : (x ^^^ y) % 2 ^ k = (x % 2 ^ k) ^^^ (y % 2 ^ k) := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.testBit_xor,
      Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  cases decide (i < k) <;> cases x.testBit i <;> cases y.testBit i <;> rfl

private theorem xor_div_pow2 (x y k : Nat) : (x ^^^ y) / 2 ^ k = (x / 2 ^ k) ^^^ (y / 2 ^ k) := by
  have h1 : ∀ a, a / 2 ^ k = a >>> k := fun a => by simp [Nat.shiftRight_eq_div_pow]
  rw [h1, h1, h1]
  apply Nat.eq_of_testBit_eq; intro i
  simp [Nat.testBit_xor, Nat.testBit_shiftRight]

/-- **Semi-Linearity over GF(2) (CuTe Whitepaper §2.4.4):**
    For EVERY power-of-two `FlatF2Layout` `ms` and ANY `x y : Nat`,
    `evalFlatF2 ms (x ^^^ y) = evalFlatF2 ms x + evalFlatF2 ms y`! -/
theorem evalFlatF2_xor (ms : FlatF2Layout) (hpow : FlatPow2 ms) (x y : Nat) :
    evalFlatF2 ms (x ^^^ y) = evalFlatF2 ms x + evalFlatF2 ms y := by
  induction ms generalizing x y with
  | nil => simp [evalFlatF2, F2.add_zero]
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases hpow with ⟨⟨k, rfl⟩, htl⟩
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    rw [evalFlatF2_cons_pos hpos, evalFlatF2_cons_pos hpos, evalFlatF2_cons_pos hpos]
    rw [xor_mod_pow2, xor_div_pow2, ih htl]
    have hsplit : F2.mk ((x % 2 ^ k) ^^^ (y % 2 ^ k)) = F2.mk (x % 2 ^ k) + F2.mk (y % 2 ^ k) := rfl
    rw [hsplit, F2.add_mul]
    apply F2.ext; apply Nat.eq_of_testBit_eq; intro i
    simp only [F2.add_val, Nat.testBit_xor]
    cases (F2.mk (x % 2 ^ k) * d).val.testBit i <;>
      cases (F2.mk (y % 2 ^ k) * d).val.testBit i <;>
      cases (evalFlatF2 tl (x / 2 ^ k)).val.testBit i <;>
      cases (evalFlatF2 tl (y / 2 ^ k)).val.testBit i <;> rfl

private theorem nat_add_mul_pow2_eq_xor {a b k : Nat} (ha : a < 2 ^ k) :
    a + b * 2 ^ k = a ^^^ (b <<< k) := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
  by_cases hik : i < k
  · have hnot : ¬ k ≤ i := by omega
    have hlow : (a + b * 2 ^ k).testBit i = a.testBit i := by
      have h1' : (a + b * 2 ^ k) % 2 ^ k = a := by
        rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha]
      have h2' := congrArg (fun n => n.testBit i) h1'
      rw [Nat.testBit_mod_two_pow] at h2'
      simpa [hik] using h2'
    simp [hnot, hlow]
  · have hge : k ≤ i := by omega
    have ha_false : a.testBit i = false := by
      have h1 : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hge
      exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha h1)
    have hhi : (a + b * 2 ^ k).testBit i = b.testBit (i - k) := by
      have hdiv' : (a + b * 2 ^ k) / 2 ^ k = b := by
        rw [Nat.add_mul_div_right _ _ (Nat.two_pow_pos k), Nat.div_eq_of_lt ha, Nat.zero_add]
      have hsh' : (a + b * 2 ^ k) >>> k = b := by rw [Nat.shiftRight_eq_div_pow, hdiv']
      have htb := congrArg (fun n => n.testBit (i - k)) hsh'
      rw [Nat.testBit_shiftRight] at htb
      have haddk : k + (i - k) = i := by omega
      rwa [haddk] at htb
    simp [hge, ha_false, hhi]

/-! ### 3. Verified `F2` Coalescing (`coalesceFlatF2`) Matching `NVlabs/CuTe` -/

/-- Exact `NVlabs/CuTe` `stride.py:191-192` two-check `F2` mode-merge predicate:
    1. `F2(s_a) * d_a == d_b`
    2. `F2(s_a - 1) * d_a + d_b == F2(2 * s_a - 1) * d_a` -/
def canMergeF2 (sa : Nat) (da db : F2) : Bool :=
  (F2.mk sa * da == db) &&
  (F2.mk (sa - 1) * da + db == F2.mk (2 * sa - 1) * da)

private theorem merge_pair_eval {sa sb : Nat} {da db : F2}
    (hsa : 0 < sa) (hsb : 0 < sb)
    (hmerge : canMergeF2 sa da db = true) (rest : FlatF2Layout) (idx : Nat) :
    evalFlatF2 ((sa * sb, da) :: rest) idx =
    evalFlatF2 ((sa, da) :: (sb, db) :: rest) idx := by
  unfold canMergeF2 at hmerge
  simp only [Bool.and_eq_true, beq_iff_eq] at hmerge
  rcases hmerge with ⟨h1, h2⟩
  have hsab : 0 < sa * sb := Nat.mul_pos hsa hsb
  rw [evalFlatF2_cons_pos hsab, evalFlatF2_cons_pos hsa, evalFlatF2_cons_pos hsb,
      Nat.div_div_eq_div_mul, ← F2.add_assoc]
  congr 1
  by_cases hda : da = 0
  · subst hda
    have hdb : db = 0 := by rw [← h1, F2.mul_zero]
    subst hdb
    simp [F2.mul_zero, F2.add_zero]
  · have hxor_f2 : F2.mk (sa - 1) + F2.mk sa = F2.mk (2 * sa - 1) := by
      apply F2.mul_right_cancel hda
      rw [F2.add_mul, h1, h2]
    have hxor : (sa - 1) ^^^ sa = 2 * sa - 1 := congrArg F2.val hxor_f2
    rcases isPow2_of_sub_one_xor_eq hsa hxor with ⟨k, rfl⟩
    have hsplit : idx % (2 ^ k * sb) = (idx % 2 ^ k) ^^^ (((idx / 2 ^ k) % sb) * 2 ^ k) := by
      rw [Nat.mod_mul, Nat.mul_comm (2 ^ k)]
      have hsh : ((idx / 2 ^ k) % sb) * 2 ^ k = ((idx / 2 ^ k) % sb) <<< k := by simp [Nat.shiftLeft_eq]
      rw [hsh]
      have h1 := nat_add_mul_pow2_eq_xor (a := idx % 2 ^ k) (b := (idx / 2 ^ k) % sb) (k := k)
        (Nat.mod_lt idx (Nat.two_pow_pos k))
      simpa [Nat.shiftLeft_eq] using h1
    rw [hsplit]
    have hf2split :
        F2.mk ((idx % 2 ^ k) ^^^ (((idx / 2 ^ k) % sb) * 2 ^ k)) =
        F2.mk (idx % 2 ^ k) + F2.mk ((idx / 2 ^ k) % sb) * F2.mk (2 ^ k) := by
      apply F2.ext
      rw [F2.add_val, F2.mul_pow2]
    rw [hf2split, F2.add_mul, F2.mul_assoc, h1]

/-- Right-to-left coalescing step: try to merge `(s, d)` with the head of an already-coalesced tail,
    dropping size-1 modes just like `NVlabs/CuTe`'s `coalesce`. -/
def coalesceConsF2 (s : Nat) (d : F2) : FlatF2Layout → FlatF2Layout
  | [] => if s == 1 then [(1, 0)] else [(s, d)]
  | [(1, _)] => if s == 1 then [(1, 0)] else [(s, d)]
  | (sb, db) :: rest =>
      if s == 1 then (sb, db) :: rest
      else if canMergeF2 s d db then (s * sb, d) :: rest
      else (s, d) :: (sb, db) :: rest

/-- Coalesce a `FlatF2Layout` into a maximally-merged equivalent `FlatF2Layout`. -/
def coalesceFlatF2 : FlatF2Layout → FlatF2Layout
  | [] => [(1, 0)]
  | (s, d) :: rest => coalesceConsF2 s d (coalesceFlatF2 rest)

private theorem coalesceConsF2_valid {s : Nat} (hs : 0 < s) (d : F2) {acc : FlatF2Layout}
    (hacc : FlatValid acc) : FlatValid (coalesceConsF2 s d acc) := by
  cases acc with
  | nil =>
    unfold coalesceConsF2
    by_cases hs1 : s = 1 <;> simp [hs1, FlatValid, hs]
  | cons p ps =>
    rcases p with ⟨sb, db⟩
    cases ps with
    | nil =>
      cases sb with
      | zero => exact absurd hacc.1 (by omega)
      | succ sb' =>
        cases sb' with
        | zero =>
          unfold coalesceConsF2
          by_cases hs1 : s = 1 <;> simp [hs1, FlatValid, hs]
        | succ sb'' =>
          unfold coalesceConsF2
          by_cases hs1 : s = 1
          · simp [hs1, hacc]
          · simp only [hs1, beq_iff_eq, ↓reduceIte]
            by_cases hm : canMergeF2 s d db = true
            · simp only [hm, ↓reduceIte]; exact ⟨Nat.mul_pos hs hacc.1, trivial⟩
            · simp only [hm, Bool.false_eq_true, ↓reduceIte]; exact ⟨hs, hacc⟩
    | cons q qs =>
      unfold coalesceConsF2
      by_cases hs1 : s = 1
      · simp [hs1, hacc]
      · simp only [hs1, beq_iff_eq, ↓reduceIte]
        by_cases hm : canMergeF2 s d db = true
        · simp only [hm, ↓reduceIte]; exact ⟨Nat.mul_pos hs hacc.1, hacc.2⟩
        · simp only [hm, Bool.false_eq_true, ↓reduceIte]; exact ⟨hs, hacc⟩

theorem coalesceFlatF2_valid {ms : FlatF2Layout} (h : FlatValid ms) :
    FlatValid (coalesceFlatF2 ms) := by
  induction ms with
  | nil => exact ⟨by decide, trivial⟩
  | cons p ps ih =>
    rcases p with ⟨s, d⟩
    exact coalesceConsF2_valid h.1 d (ih h.2)

private theorem coalesceConsF2_size {s : Nat} (d : F2) (acc : FlatF2Layout) :
    flatSize (coalesceConsF2 s d acc) = s * flatSize acc := by
  cases acc with
  | nil =>
    unfold coalesceConsF2
    by_cases hs1 : s = 1
    · subst hs1; simp [flatSize]
    · simp [hs1, flatSize]
  | cons p ps =>
    rcases p with ⟨sb, db⟩
    cases ps with
    | nil =>
      cases sb with
      | zero =>
        unfold coalesceConsF2
        by_cases hs1 : s = 1
        · subst hs1; simp [flatSize]
        · simp only [hs1, beq_iff_eq, ↓reduceIte]
          split <;> simp [flatSize]
      | succ sb' =>
        cases sb' with
        | zero =>
          unfold coalesceConsF2
          by_cases hs1 : s = 1
          · subst hs1; simp [flatSize]
          · simp [hs1, flatSize]
        | succ sb'' =>
          unfold coalesceConsF2
          by_cases hs1 : s = 1
          · subst hs1; simp [flatSize]
          · simp only [hs1, beq_iff_eq, ↓reduceIte]
            split <;> simp [flatSize]
    | cons q qs =>
      unfold coalesceConsF2
      by_cases hs1 : s = 1
      · subst hs1; simp [flatSize]
      · simp only [hs1, beq_iff_eq, ↓reduceIte]
        split <;> simp [flatSize, Nat.mul_assoc]

/-- **Size Preservation Theorem for `coalesceFlatF2`:**
    `flatSize (coalesceFlatF2 ms) = flatSize ms` for every `FlatF2Layout` `ms`. -/
theorem coalesceFlatF2_size (ms : FlatF2Layout) :
    flatSize (coalesceFlatF2 ms) = flatSize ms := by
  induction ms with
  | nil => rfl
  | cons p ps ih =>
    rcases p with ⟨s, d⟩
    simp [coalesceFlatF2, coalesceConsF2_size, ih, flatSize]

private theorem coalesceConsF2_eval {s : Nat} (hs : 0 < s) (d : F2) {acc : FlatF2Layout}
    (hacc : FlatValid acc) (idx : Nat) (hidx : idx < s * flatSize acc) :
    evalFlatF2 (coalesceConsF2 s d acc) idx =
    F2.mk (idx % s) * d + evalFlatF2 acc (idx / s) := by
  cases acc with
  | nil =>
    unfold coalesceConsF2
    by_cases hs1 : s = 1
    · subst hs1
      simp [evalFlatF2, Nat.mod_one, F2.zero_mul, F2.add_zero]
    · simp only [hs1, beq_iff_eq, ↓reduceIte]
      rw [evalFlatF2_cons_pos hs]
  | cons p ps =>
    rcases p with ⟨sb, db⟩
    cases ps with
    | nil =>
      cases sb with
      | zero => exact absurd hacc.1 (by omega)
      | succ sb' =>
        cases sb' with
        | zero =>
          unfold coalesceConsF2
          simp only [flatSize, Nat.mul_one] at hidx
          have hdiv0 : idx / s = 0 := Nat.div_eq_of_lt (by omega)
          by_cases hs1 : s = 1
          · subst hs1
            simp [evalFlatF2, Nat.mod_one, F2.zero_mul, F2.add_zero]
          · simp only [hs1, beq_iff_eq, ↓reduceIte]
            rw [evalFlatF2_cons_pos hs, evalFlatF2_cons_pos (by decide : 0 < 1)]
            simp [evalFlatF2, hdiv0, F2.zero_mul, F2.add_zero]
        | succ sb'' =>
          unfold coalesceConsF2
          by_cases hs1 : s = 1
          · subst hs1
            simp [Nat.mod_one, F2.zero_mul, F2.zero_add]
          · simp only [hs1, beq_iff_eq, ↓reduceIte]
            by_cases hm : canMergeF2 s d db = true
            · simp only [hm, ↓reduceIte]
              rw [merge_pair_eval hs hacc.1 hm [] idx, evalFlatF2_cons_pos hs]
            · simp only [hm, Bool.false_eq_true, ↓reduceIte]
              rw [evalFlatF2_cons_pos hs]
    | cons q qs =>
      unfold coalesceConsF2
      by_cases hs1 : s = 1
      · subst hs1
        simp [Nat.mod_one, F2.zero_mul, F2.zero_add]
      · simp only [hs1, beq_iff_eq, ↓reduceIte]
        by_cases hm : canMergeF2 s d db = true
        · simp only [hm, ↓reduceIte]
          rw [merge_pair_eval hs hacc.1 hm (q :: qs) idx, evalFlatF2_cons_pos hs]
        · simp only [hm, Bool.false_eq_true, ↓reduceIte]
          rw [evalFlatF2_cons_pos hs]

/-- **Universal Soundness Theorem for `F2` Coalescing (`coalesceFlatF2_eval`):**
    For EVERY valid `FlatF2Layout` `ms` (arbitrary positive extents, NOT restricted to powers of two!)
    and EVERY in-bounds linear index `idx < flatSize ms`:
    `evalFlatF2 (coalesceFlatF2 ms) idx = evalFlatF2 ms idx`! -/
theorem coalesceFlatF2_eval (ms : FlatF2Layout) (hms : FlatValid ms)
    (idx : Nat) (hidx : idx < flatSize ms) :
    evalFlatF2 (coalesceFlatF2 ms) idx = evalFlatF2 ms idx := by
  induction ms generalizing idx with
  | nil =>
    simp [coalesceFlatF2, evalFlatF2, Nat.mod_one, F2.zero_mul, F2.add_zero]
  | cons p ps ih =>
    rcases p with ⟨s, d⟩
    rcases hms with ⟨hs, hps⟩
    simp only [flatSize] at hidx
    have hidx' : idx < s * flatSize (coalesceFlatF2 ps) := by
      rw [coalesceFlatF2_size]; exact hidx
    simp only [coalesceFlatF2]
    rw [coalesceConsF2_eval hs d (coalesceFlatF2_valid hps) idx hidx']
    rw [evalFlatF2_cons_pos hs]
    have hdiv_lt : idx / s < flatSize ps := (Nat.div_lt_iff_lt_mul hs).2 (by
      rw [Nat.mul_comm]; exact hidx)
    rw [ih hps (idx / s) hdiv_lt]

/-! ### 4. Total, Universally Sound `F2`-on-`F2` Composition (`composePow2F2`) -/

/-- Decompose a single power-of-two mode `(2^r, d)` into `r` 1-bit modes `(2, d <<< j)`
    for `j = 0, ..., r - 1` (structurally recursive on `r`). -/
def bitDecomposeMode : Nat → F2 → FlatF2Layout
  | 0, _ => []
  | r + 1, d => (2, d) :: bitDecomposeMode r ⟨d.val <<< 1⟩

/-- Decompose every power-of-two mode of `B` into 1-bit `(2, stride)` modes. -/
def bitDecomposeFlat : FlatF2Layout → FlatF2Layout
  | [] => []
  | (s, d) :: rest => bitDecomposeMode (pow2Log s) d ++ bitDecomposeFlat rest

/-- Map every bit-mode `(2, d)` of a bit-decomposed `B` through `A`, then coalesce! -/
def mapBitModes (A : FlatF2Layout) : FlatF2Layout → FlatF2Layout
  | [] => []
  | (s, d) :: rest => (s, evalFlatF2 A d.val) :: mapBitModes A rest

/-- **Total GF(2) Layout Composition `A ∘ B` on Power-of-Two `F2` Layouts:**
    Decomposes `B` into GF(2) basis bit-modes, evaluates `A` on every basis vector,
    and maximally coalesces the result via `coalesceFlatF2`. -/
def composePow2F2 (A B : FlatF2Layout) : FlatF2Layout :=
  coalesceFlatF2 (mapBitModes A (bitDecomposeFlat B))

private theorem bitDecomposeMode_size (r : Nat) (d : F2) :
    flatSize (bitDecomposeMode r d) = 2 ^ r := by
  induction r generalizing d with
  | zero => rfl
  | succ r ih =>
    simp [bitDecomposeMode, flatSize, ih, Nat.pow_succ']

private theorem bitDecomposeMode_valid (r : Nat) (d : F2) :
    FlatValid (bitDecomposeMode r d) := by
  induction r generalizing d with
  | zero => trivial
  | succ r ih => exact ⟨by decide, ih _⟩

private theorem bitDecomposeMode_eval (r : Nat) (d : F2) (idx : Nat) :
    evalFlatF2 (bitDecomposeMode r d) idx = F2.mk (idx % 2 ^ r) * d := by
  induction r generalizing d idx with
  | zero =>
    simp [bitDecomposeMode, evalFlatF2, Nat.mod_one, F2.zero_mul]
  | succ r ih =>
    simp only [bitDecomposeMode]
    rw [evalFlatF2_cons_pos (by decide : 0 < 2), ih]
    have hsh : F2.mk (d.val <<< 1) = F2.mk 2 * d := by
      apply F2.ext; rw [F2.mul_val, clmul_pow2_left 1 d.val]; simp [Nat.shiftLeft_eq, Nat.mul_comm]
    rw [hsh, ← F2.mul_assoc, ← F2.add_mul]
    congr 1
    apply F2.ext
    rw [F2.add_val, F2.mul_val, clmul_pow2_right _ 1]
    have hmod : idx % 2 ^ (r + 1) = (idx % 2) + ((idx / 2) % 2 ^ r) * 2 := by
      rw [Nat.pow_succ', Nat.mod_mul, Nat.mul_comm 2]
    rw [hmod]
    have hlt2 : idx % 2 < 2 ^ 1 := Nat.mod_lt idx (by decide)
    have h1 := nat_add_mul_pow2_eq_xor (k := 1) (a := idx % 2) (b := (idx / 2) % 2 ^ r) hlt2
    simpa [Nat.shiftLeft_eq] using h1.symm

private theorem mapBitModes_size (A ms : FlatF2Layout) :
    flatSize (mapBitModes A ms) = flatSize ms := by
  induction ms with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    simp [mapBitModes, flatSize, ih]

private theorem mapBitModes_valid (A : FlatF2Layout) {ms : FlatF2Layout} (h : FlatValid ms) :
    FlatValid (mapBitModes A ms) := by
  induction ms with
  | nil => trivial
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    exact ⟨h.1, ih h.2⟩

private theorem mapBitModes_eval_bitDecomposeMode (A : FlatF2Layout) (hA : FlatPow2 A)
    (r : Nat) (d : F2) (idx : Nat) :
    evalFlatF2 (mapBitModes A (bitDecomposeMode r d)) idx =
    evalFlatF2 A (F2.mk (idx % 2 ^ r) * d).val := by
  induction r generalizing d idx with
  | zero =>
    simp [bitDecomposeMode, mapBitModes, evalFlatF2, Nat.mod_one, F2.zero_mul, evalFlatF2_zero]
  | succ r ih =>
    simp only [bitDecomposeMode, mapBitModes]
    rw [evalFlatF2_cons_pos (by decide : 0 < 2), ih]
    -- Rewrite RHS using `bitDecomposeMode_eval` + `evalFlatF2_xor`
    have hstep : (F2.mk (idx % 2 ^ (r + 1)) * d).val =
        (F2.mk (idx % 2) * d).val ^^^ (F2.mk ((idx / 2) % 2 ^ r) * F2.mk (d.val <<< 1)).val := by
      have h1 := bitDecomposeMode_eval (r + 1) d idx
      simp only [bitDecomposeMode] at h1
      rw [evalFlatF2_cons_pos (by decide : 0 < 2), bitDecomposeMode_eval] at h1
      exact congrArg F2.val h1.symm
    rw [hstep, evalFlatF2_xor A hA]
    congr 1
    have hmod2 : idx % 2 = 0 ∨ idx % 2 = 1 := by omega
    rcases hmod2 with h0 | h1
    · simp [h0, F2.zero_mul, evalFlatF2_zero]
    · simp [h1, F2.one_mul]

private theorem mapBitModes_append (A xs ys : FlatF2Layout) :
    mapBitModes A (xs ++ ys) = mapBitModes A xs ++ mapBitModes A ys := by
  induction xs with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    simp [mapBitModes, ih]

private theorem bitDecomposeFlat_size (B : FlatF2Layout) (hB : FlatPow2 B) :
    flatSize (bitDecomposeFlat B) = flatSize B := by
  induction B with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases hB with ⟨hs, htl⟩
    simp only [bitDecomposeFlat, flatSize_append, bitDecomposeMode_size, two_pow_pow2Log hs,
               ih htl, flatSize]

private theorem bitDecomposeFlat_valid (B : FlatF2Layout) :
    FlatValid (bitDecomposeFlat B) := by
  induction B with
  | nil => trivial
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    exact flatValid_append (bitDecomposeMode_valid _ _) ih

private theorem mapBitModes_bitDecomposeFlat_eval (A B : FlatF2Layout)
    (hA : FlatPow2 A) (hB : FlatPow2 B) (idx : Nat) :
    evalFlatF2 (mapBitModes A (bitDecomposeFlat B)) idx =
    evalFlatF2 A (evalFlatF2 B idx).val := by
  induction B generalizing idx with
  | nil => simp [bitDecomposeFlat, mapBitModes, evalFlatF2, evalFlatF2_zero]
  | cons hd tl ih =>
    rcases hd with ⟨s, d⟩
    rcases hB with ⟨hs, htl⟩
    have hs_pos : 0 < s := by rcases hs with ⟨k, rfl⟩; exact Nat.two_pow_pos k
    simp only [bitDecomposeFlat, mapBitModes_append]
    rw [evalFlatF2_append _ _ (mapBitModes_valid A (bitDecomposeMode_valid _ _)),
        mapBitModes_size, bitDecomposeMode_size, two_pow_pow2Log hs,
        mapBitModes_eval_bitDecomposeMode A hA, two_pow_pow2Log hs,
        ih htl (idx / s),
        evalFlatF2_cons_pos hs_pos, F2.add_val, evalFlatF2_xor A hA]

/-- **Size Preservation Theorem for `composePow2F2`:** -/
theorem composePow2F2_size (A B : FlatF2Layout) (hB : FlatPow2 B) :
    flatSize (composePow2F2 A B) = flatSize B := by
  unfold composePow2F2
  rw [coalesceFlatF2_size, mapBitModes_size, bitDecomposeFlat_size B hB]

/-- **Universal Soundness Theorem for `F2`-on-`F2` Composition (`composePow2F2_sound`):**
    For EVERY pair of power-of-two `F2` layouts `A, B`, `C := composePow2F2 A B` satisfies:
    1. `FlatValid C`,
    2. `flatSize C = flatSize B`, and
    3. `∀ i < flatSize B, evalFlatF2 C i = evalFlatF2 A (evalFlatF2 B i).val`! -/
theorem composePow2F2_sound (A B : FlatF2Layout) (hA : FlatPow2 A) (hB : FlatPow2 B) :
    let C := composePow2F2 A B
    FlatValid C ∧
    flatSize C = flatSize B ∧
    ∀ i, i < flatSize B → evalFlatF2 C i = evalFlatF2 A (evalFlatF2 B i).val := by
  refine ⟨coalesceFlatF2_valid (mapBitModes_valid A (bitDecomposeFlat_valid B)),
          composePow2F2_size A B hB, ?_⟩
  intro i hi
  unfold composePow2F2
  have hsz : flatSize (mapBitModes A (bitDecomposeFlat B)) = flatSize B := by
    rw [mapBitModes_size, bitDecomposeFlat_size B hB]
  rw [coalesceFlatF2_eval _ (mapBitModes_valid A (bitDecomposeFlat_valid B)) i (by rw [hsz]; exact hi)]
  exact mapBitModes_bitDecomposeFlat_eval A B hA hB i

/-! ### 5. Verified `F2` Right Inverse (`rightInverseFlatF2`) with Exact GF(2) Soundness Guard -/

/-- Compute `(d, s, pps)` triples from a `FlatF2Layout` in colexicographical order. -/
def attachPrefixProds (pps : Nat) : FlatF2Layout → List (F2 × Nat × Nat)
  | [] => []
  | (s, d) :: rest => (d, s, pps) :: attachPrefixProds (pps * s) rest

/-- Insertion sort of `(d, s, pps)` triples by ascending `d.val` (structurally recursive). -/
def insertByStride (x : F2 × Nat × Nat) : List (F2 × Nat × Nat) → List (F2 × Nat × Nat)
  | [] => [x]
  | y :: ys => if x.1.val ≤ y.1.val then x :: y :: ys else y :: insertByStride x ys

def sortByStride : List (F2 × Nat × Nat) → List (F2 × Nat × Nat)
  | [] => []
  | x :: xs => insertByStride x (sortByStride xs)

/-- Exact O(log s) GF(2) basis-bit verification check for accepting a candidate inverse mode
    `(2^r, invStride)` at position `currD`:
    checks `∀ j < r, evalFlatF2 A (invStride.val <<< j) == F2.mk (currD <<< j)`.
    This is BOTH necessary and sufficient on power-of-two `F2` layouts — preventing the
    32/64-entry bug we discovered in `NVlabs/CuTe` on `Layout((4, 4, 4), (F2(4), F2(1), F2(18)))`! -/
def checkInvBasisBits (A : FlatF2Layout) (currD : Nat) (invStride : F2) : Nat → Bool
  | 0 => true
  | r + 1 =>
      (evalFlatF2 A (invStride.val <<< r) == F2.mk (currD <<< r)) &&
      checkInvBasisBits A currD invStride r

private theorem evalFlatF2_clmul_of_basis (A : FlatF2Layout) (hA : FlatPow2 A)
    (m : Nat) (invStride : F2) :
    ∀ r, checkInvBasisBits A (2 ^ m) invStride r = true →
      ∀ c, c < 2 ^ r → evalFlatF2 A (F2.mk c * invStride).val = F2.mk (c * 2 ^ m)
  | 0, _, c, hc => by
      have hc0 : c = 0 := by omega
      subst hc0
      simp [F2.zero_mul, evalFlatF2_zero]
  | r + 1, hchk, c, hc => by
      simp only [checkInvBasisBits, Bool.and_eq_true, beq_iff_eq] at hchk
      rcases hchk with ⟨htop, hrest⟩
      let lo := c % 2 ^ r
      let hi := c / 2 ^ r
      have hlo_lt : lo < 2 ^ r := Nat.mod_lt c (Nat.two_pow_pos r)
      have hhi_le : hi = 0 ∨ hi = 1 := by
        have hlt2 : c < 2 ^ r * 2 := by rw [Nat.pow_succ] at hc; exact hc
        have hdiv : c / 2 ^ r < 2 := (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos r)).2 (by
          rw [Nat.mul_comm]; exact hlt2)
        change c / 2 ^ r = 0 ∨ c / 2 ^ r = 1
        match hq : c / 2 ^ r with
        | 0 => exact Or.inl rfl
        | 1 => exact Or.inr rfl
        | k + 2 => rw [hq] at hdiv; omega
      have hc_eq : c = lo + hi * 2 ^ r := by
        have h := Nat.div_add_mod c (2 ^ r)
        have hcomm : 2 ^ r * (c / 2 ^ r) = (c / 2 ^ r) * 2 ^ r := Nat.mul_comm _ _
        dsimp only [lo, hi]; omega
      have hc_xor : c = lo ^^^ (hi <<< r) := by
        rw [hc_eq]; exact nat_add_mul_pow2_eq_xor hlo_lt
      have hmul_split : (F2.mk c * invStride).val =
          (F2.mk lo * invStride).val ^^^ (F2.mk (hi <<< r) * invStride).val := by
        have h1 : F2.mk c = F2.mk lo + F2.mk (hi <<< r) := F2.ext hc_xor
        rw [h1, F2.add_mul, F2.add_val]
      rw [hmul_split, evalFlatF2_xor A hA,
          evalFlatF2_clmul_of_basis A hA m invStride r hrest lo hlo_lt]
      rcases hhi_le with h0 | h1
      · have hceq : c = lo := by rw [hc_eq, h0]; simp
        simp [h0, F2.zero_mul, evalFlatF2_zero, F2.add_zero, hceq]
      · have hhi_sh : (F2.mk (1 <<< r) * invStride).val = invStride.val <<< r := by
          rw [F2.mul_val, clmul_shiftLeft_left, clmul_one_left]
        rw [h1, hhi_sh, htop]
        apply F2.ext
        rw [F2.add_val]
        have hceq : c = lo + 2 ^ r := by rw [hc_eq, h1]; simp
        have hsh_rhs : (2 ^ m) <<< r = 2 ^ r * 2 ^ m := by
          simp [Nat.shiftLeft_eq, Nat.mul_comm]
        have hmul_dist : c * 2 ^ m = lo * 2 ^ m + 2 ^ r * 2 ^ m := by
          rw [hceq, Nat.add_mul]
        rw [hsh_rhs, hmul_dist]
        -- Show `(lo * 2^m) ^^^ (2^r * 2^m) = lo * 2^m + 2^r * 2^m` via `nat_add_mul_pow2_eq_xor`
        have hlo_shift : lo * 2 ^ m < 2 ^ (m + r) := by
          rw [Nat.pow_add, Nat.mul_comm (2 ^ m)]
          exact Nat.mul_lt_mul_of_pos_right hlo_lt (Nat.two_pow_pos m)
        have hpow_mr : 2 ^ r * 2 ^ m = 1 * 2 ^ (m + r) := by
          rw [Nat.one_mul, Nat.pow_add, Nat.mul_comm]
        rw [hpow_mr]
        have hxor_eq := nat_add_mul_pow2_eq_xor (a := lo * 2 ^ m) (b := 1) (k := m + r) hlo_shift
        simpa [Nat.shiftLeft_eq] using hxor_eq.symm

/-- Exact `NVlabs/CuTe` `F2` right-inverse back-substitution loop (`layout.py:294-328`),
    strengthened with the power-of-two extent guard AND our exact O(log s) basis-bit check
    `checkInvBasisBits A currD invStride (pow2Log s)` (fixing both the non-pow2 bug on
    `(5,5):(F1,F2)` and the 32/64-entry power-of-two bug on `(4,4,4):(F4,F1,F18)`!). -/
def rightInverseLoop (A : FlatF2Layout) (currD : Nat) (acc : FlatF2Layout) :
    List (F2 × Nat × Nat) → FlatF2Layout
  | [] => acc
  | (d, s, pps) :: rest =>
      if d.val == 0 || s ≤ 1 || !isPow2Bool s then
        rightInverseLoop A currD acc rest
      else
        let residue := F2.mk currD + d
        let corr := if residue.val == 0 then (0 : F2) else evalFlatF2 acc residue.val
        let invStride := F2.mk pps + corr
        if checkInvBasisBits A currD invStride (pow2Log s) then
          rightInverseLoop A (s * currD) (acc ++ [(s, invStride)]) rest
        else
          rightInverseLoop A currD acc rest

/-- Largest power-of-two right inverse of a `FlatF2Layout` via verified XOR back-substitution. -/
def rightInverseFlatF2 (A : FlatF2Layout) : FlatF2Layout :=
  let chain := sortByStride (attachPrefixProds 1 A)
  coalesceFlatF2 (rightInverseLoop A 1 [] chain)

private theorem rightInverseLoop_invariant (A : FlatF2Layout) (hA : FlatPow2 A)
    (chain : List (F2 × Nat × Nat)) (currD : Nat) (acc : FlatF2Layout)
    (hPowAcc : FlatPow2 acc)
    (hCurr : currD = flatSize acc)
    (hInv : ∀ k, k < flatSize acc → evalFlatF2 A (evalFlatF2 acc k).val = F2.mk k) :
    let res := rightInverseLoop A currD acc chain
    FlatPow2 res ∧
    ∀ k, k < flatSize res → evalFlatF2 A (evalFlatF2 res k).val = F2.mk k := by
  induction chain generalizing currD acc with
  | nil => exact ⟨hPowAcc, hInv⟩
  | cons hd tl ih =>
    rcases hd with ⟨d, s, pps⟩
    simp only [rightInverseLoop]
    by_cases hskip : (d.val == 0 || s ≤ 1 || !isPow2Bool s) = true
    · simp only [hskip, ↓reduceIte]
      exact ih currD acc hPowAcc hCurr hInv
    · simp only [hskip, Bool.false_eq_true, ↓reduceIte]
      have hPowS : IsPow2 s := by
        have hnot : ¬ (d.val == 0 || s ≤ 1 || !isPow2Bool s) = true := hskip
        simp only [Bool.or_eq_true, Bool.not_eq_true'] at hnot
        have hb : isPow2Bool s ≠ false := fun hf => hnot (Or.inr hf)
        cases hval : isPow2Bool s with
        | false => exact absurd hval hb
        | true => exact isPow2_of_isPow2Bool hval
      let residue := F2.mk currD + d
      let corr := if residue.val == 0 then (0 : F2) else evalFlatF2 acc residue.val
      let invStride := F2.mk pps + corr
      change (if checkInvBasisBits A currD invStride (pow2Log s) = true then
        rightInverseLoop A (s * currD) (acc ++ [(s, invStride)]) tl
        else rightInverseLoop A currD acc tl) |> fun res =>
        FlatPow2 res ∧ ∀ k, k < flatSize res → evalFlatF2 A (evalFlatF2 res k).val = F2.mk k
      by_cases hchk : checkInvBasisBits A currD invStride (pow2Log s) = true
      · simp only [hchk, ↓reduceIte]
        have hPowAcc' : FlatPow2 (acc ++ [(s, invStride)]) :=
          flatPow2_append hPowAcc ⟨hPowS, trivial⟩
        have hCurr' : s * currD = flatSize (acc ++ [(s, invStride)]) := by
          rw [flatSize_append, ← hCurr]; simp [flatSize, Nat.mul_comm]
        apply ih (s * currD) (acc ++ [(s, invStride)]) hPowAcc' hCurr'
        intro k hk
        rw [flatSize_append] at hk
        simp only [flatSize, Nat.mul_one] at hk
        have ⟨m, hm⟩ := flatSize_isPow2 hPowAcc
        have hcurr_pow : currD = 2 ^ m := by rw [hCurr, hm]
        have hValidAcc : FlatValid acc := flatPow2_valid hPowAcc
        have hs_pos : 0 < s := by rcases hPowS with ⟨r, rfl⟩; exact Nat.two_pow_pos r
        have hsz_pos : 0 < flatSize acc := flatSize_pos hValidAcc
        let klo := k % flatSize acc
        let khi := k / flatSize acc
        have hklo_lt : klo < flatSize acc := Nat.mod_lt k hsz_pos
        have hkhi_lt : khi < s := (Nat.div_lt_iff_lt_mul hsz_pos).2 (by
          rw [Nat.mul_comm]; exact hk)
        have hchk_m : checkInvBasisBits A (2 ^ m) invStride (pow2Log s) = true := by
          rwa [← hcurr_pow]
        have hkhi_lt_pow : khi < 2 ^ pow2Log s := by
          rw [two_pow_pow2Log hPowS]; exact hkhi_lt
        have hhi_eval : evalFlatF2 A (F2.mk khi * invStride).val = F2.mk (khi * 2 ^ m) :=
          evalFlatF2_clmul_of_basis A hA m invStride (pow2Log s) hchk_m khi hkhi_lt_pow
        rw [evalFlatF2_append acc [(s, invStride)] hValidAcc k,
            evalFlatF2_cons_pos hs_pos, evalFlatF2, F2.add_zero,
            Nat.mod_eq_of_lt hkhi_lt, F2.add_val, evalFlatF2_xor A hA]
        rw [← evalFlatF2_mod_size acc hValidAcc k, hInv klo hklo_lt, hhi_eval]
        apply F2.ext
        rw [F2.add_val]
        have hk_eq : k = klo + khi * 2 ^ m := by
          dsimp only [klo, khi]
          rw [hm]
          have h := Nat.div_add_mod k (2 ^ m)
          rw [Nat.mul_comm (2 ^ m)] at h
          omega
        have hklo_lt_m : klo < 2 ^ m := by rwa [← hm]
        have hxor_eq := nat_add_mul_pow2_eq_xor (a := klo) (b := khi) (k := m) hklo_lt_m
        have hsh : khi <<< m = khi * 2 ^ m := by simp [Nat.shiftLeft_eq]
        rw [hk_eq, hxor_eq, hsh]
      · simp only [hchk, Bool.false_eq_true, ↓reduceIte]
        exact ih currD acc hPowAcc hCurr hInv

/-- **Universal Soundness Theorem for `F2` Right Inverse (`rightInverseFlatF2_sound`):**
    For EVERY power-of-two `FlatF2Layout` `A`, `R := rightInverseFlatF2 A` satisfies:
    1. `FlatValid R`, and
    2. `∀ k < flatSize R, evalFlatF2 A (evalFlatF2 R k).val = F2.mk k`! -/
theorem rightInverseFlatF2_sound (A : FlatF2Layout) (hA : FlatPow2 A) :
    let R := rightInverseFlatF2 A
    FlatValid R ∧
    ∀ k, k < flatSize R → evalFlatF2 A (evalFlatF2 R k).val = F2.mk k := by
  unfold rightInverseFlatF2
  have ⟨hPowRes, hInvRes⟩ := rightInverseLoop_invariant A hA
    (sortByStride (attachPrefixProds 1 A)) 1 [] trivial rfl (by
      intro k hk
      have hk0 : k = 0 := by simp [flatSize] at hk; omega
      subst hk0
      simp [evalFlatF2, evalFlatF2_zero])
  have hValidRes : FlatValid (rightInverseLoop A 1 [] (sortByStride (attachPrefixProds 1 A))) :=
    flatPow2_valid hPowRes
  refine ⟨coalesceFlatF2_valid hValidRes, ?_⟩
  intro k hk
  rw [coalesceFlatF2_size] at hk
  rw [coalesceFlatF2_eval _ hValidRes k hk]
  exact hInvRes k hk

/-! ### 6. Verified Hardware & `NVlabs/CuTe` Corollaries (Kernel-Checked) -/

/-- `Layout((8, 8), (F2(1), F2(9)))` is its own right inverse, and `A ∘ R = 64:F1`. -/
theorem f2_involution_8x8_algebra :
    let A : FlatF2Layout := [(8, ⟨1⟩), (8, ⟨9⟩)]
    rightInverseFlatF2 A = [(8, ⟨1⟩), (8, ⟨9⟩)] ∧
    composePow2F2 A (rightInverseFlatF2 A) = [(64, ⟨1⟩)] := by
  decide

/-- Non-involutive bijection `Layout((8, 8), (F2(9), F2(1)))` (`NVlabs/CuTe/pycute/algebra.py:158`):
    `right_inverse = (8, 8):(F8, F9)` and `A ∘ R = 64:F1`! -/
theorem f2_transpose_8x8_algebra :
    let A : FlatF2Layout := [(8, ⟨9⟩), (8, ⟨1⟩)]
    rightInverseFlatF2 A = [(8, ⟨8⟩), (8, ⟨9⟩)] ∧
    composePow2F2 A (rightInverseFlatF2 A) = [(64, ⟨1⟩)] := by
  decide

/-- SM90 Hopper `SW128` (`(16, 8, 8):(F1, F16, F144)`):
    coalesces to `(128, 8):(F1, F144)`, equals its own right inverse, and `A ∘ A = 1024:F1`! -/
theorem f2_sm90_SW128_algebra :
    let A := f2_sm90_SW128.toFlat
    coalesceFlatF2 A = [(128, ⟨1⟩), (8, ⟨144⟩)] ∧
    rightInverseFlatF2 A = [(128, ⟨1⟩), (8, ⟨144⟩)] ∧
    composePow2F2 A A = [(1024, ⟨1⟩)] := by
  decide

/-- SM100 Blackwell `SW128_32B` (`(32, 4, 4):(F1, F32, F160)`):
    coalesces to `(128, 4):(F1, F160)`, equals its own right inverse, and `A ∘ A = 512:F1`! -/
theorem f2_sm100_SW128_32B_algebra :
    let A := f2_sm100_SW128_32B.toFlat
    coalesceFlatF2 A = [(128, ⟨1⟩), (4, ⟨160⟩)] ∧
    rightInverseFlatF2 A = [(128, ⟨1⟩), (4, ⟨160⟩)] ∧
    composePow2F2 A A = [(512, ⟨1⟩)] := by
  decide

/-- **Lean-Discovered `NVlabs/CuTe` Counterexample (`(4, 4, 4):(F4, F1, F18)`):**
    `NVlabs/CuTe`'s `right_inverse` returns `(4, 4, 4):(F4, F1, F24)` which fails on 32/64 inputs
    (e.g. `A(R(32)) = F54 ≠ 32`). Our guarded `rightInverseFlatF2` rejects the corrupt 3rd mode
    and returns the genuinely sound right inverse `(4, 4):(F4, F1)` where `A ∘ R = 16:F1`! -/
theorem f2_nvlabs_counterexample_safe :
    let A : FlatF2Layout := [(4, ⟨4⟩), (4, ⟨1⟩), (4, ⟨18⟩)]
    rightInverseFlatF2 A = [(4, ⟨4⟩), (4, ⟨1⟩)] ∧
    composePow2F2 A (rightInverseFlatF2 A) = [(16, ⟨1⟩)] := by
  decide

/-- Coalescing CuTe Whitepaper Figure 6 (`(4, (4, 3)):(F1, (F5, F16))`) leaves it unchanged
    (modes do not merge since `F4 * F1 ≠ F5` and `F4 * F5 = F20 ≠ F16`). -/
theorem f2_whitepaper_fig6_coalesce :
    coalesceFlatF2 f2_whitepaper_fig6.toFlat = [(4, ⟨1⟩), (4, ⟨5⟩), (3, ⟨16⟩)] := by
  decide

end CuteLean
