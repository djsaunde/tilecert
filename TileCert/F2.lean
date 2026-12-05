/-
  TileCert.F2
  ===========
  Formalization of NVIDIA CuTe's 2026 `F2` binary-field stride algebra
  (`NVlabs/CuTe/pycute/swizzle.py`, CuTe Whitepaper §2.3.1 "Field F_2", §2.4.4 "Semi-Linearity",
  and Figure 6 "Binary Swizzle").

  Provides:
  1. `F2` — polynomial arithmetic over GF(2)[x] (structurally recursive for fast kernel `decide`):
       - `+` (`F2.add`) = bitwise XOR (`a ^^^ b`)
       - `*` (`F2.mul`) = carry-less polynomial multiplication (`clmul`)
       - `F2.divmod`    = carry-less Euclidean polynomial division in GF(2)[x]
  2. Full mechanized ring & Euclidean division theorems (universal, zero Mathlib):
       - Characteristic-2 commutative ring laws (`add_comm`, `add_assoc`, `add_self`,
         `mul_comm`, `mul_assoc`, `mul_add`, `add_mul`, `mul_one`, `mul_zero`)
       - Power-of-two agreement with ordinary `Nat` multiplication (`mul_pow2`)
       - Exact Euclidean division specification (`divmod_spec`, `divmod_unique`, `divmod_pow2`)
  3. Carry-free `F2` coordinate decomposition (`carryFreeShape`, `idx2crdF2`, `crd2idxF2`)
     and `F2Layout` matching `NVlabs/CuTe`.
  4. **Universal `Swizzle` ↔ `F2Layout` Equivalence Theorem (`swizzle_eq_f2Layout`)**:
     proving that EVERY right-shifting `Swizzle<B, M, S>` (`B ≤ S`, covering all SM90 Hopper
     and SM100 Blackwell hardware TMA/WGMMA/UMMA swizzle atoms) evaluates identically to a
     rank-3 `F2`-strided `Layout` `(2^M, 2^S, 2^B) : (F2(1), F2(2^M), F2(2^(M+S) ⊕ 2^M))`.
  5. Direct bank-conflict-free verification of `F2Layout`s (including SM90 `SW128`,
     SM100 `SW128_32B`, and CuTe Whitepaper Figure 6) via `prove_bank_conflict_free`.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Core
import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Tactics.BankConflict

namespace TileCert

/-! ### 1. Structurally-Recursive Bit-Length & Bitwise Helpers over `Nat` -/

/-- Structurally-recursive binary bit-length helper (`fuel ≥ n` always suffices). -/
def natBitLengthAux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n == 0 then 0 else 1 + natBitLengthAux fuel (n / 2)

/-- Exact binary bit-length of a natural number (`natBitLength 0 = 0`,
    `natBitLength n = 1 + natBitLength (n / 2)` for `n > 0`), matching Python `int.bit_length()`. -/
def natBitLength (n : Nat) : Nat := natBitLengthAux n n

private theorem natBitLengthAux_zero (fuel : Nat) : natBitLengthAux fuel 0 = 0 := by
  cases fuel <;> rfl

private theorem natBitLengthAux_eq_of_ge :
    ∀ fuel n, n ≤ fuel → natBitLengthAux fuel n = natBitLength n
  | 0, n, hle => by
      have hn : n = 0 := by omega
      subst hn; rfl
  | fuel + 1, 0, _ => rfl
  | fuel + 1, n + 1, hle => by
      unfold natBitLength
      simp only [natBitLengthAux, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false,
                 beq_iff_eq, ↓reduceIte]
      have hdiv_le_n : (n + 1) / 2 ≤ n := by omega
      have hdiv_le_f : (n + 1) / 2 ≤ fuel := by omega
      rw [natBitLengthAux_eq_of_ge fuel ((n + 1) / 2) hdiv_le_f]
      cases hn : n with
      | zero =>
        have h0 : (0 + 1) / 2 = 0 := by decide
        rw [h0, natBitLengthAux_zero]; rfl
      | succ n' =>
        have hdiv_le_n' : (n' + 1 + 1) / 2 ≤ n' + 1 := by omega
        have h1 := natBitLengthAux_eq_of_ge (n' + 1) ((n' + 1 + 1) / 2) hdiv_le_n'
        -- note `natBitLengthAux (n' + 1) ((n' + 1 + 1) / 2) = natBitLength ((n' + 1 + 1) / 2)`
        rw [h1]

theorem natBitLength_zero : natBitLength 0 = 0 := rfl

theorem natBitLength_pos_eq {n : Nat} (h : n ≠ 0) :
    natBitLength n = 1 + natBitLength (n / 2) := by
  cases n with
  | zero => exact absurd rfl h
  | succ k =>
    unfold natBitLength
    simp only [natBitLengthAux, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false,
               beq_iff_eq, ↓reduceIte]
    have hdiv_le : (k + 1) / 2 ≤ k := by omega
    rw [natBitLengthAux_eq_of_ge k ((k + 1) / 2) hdiv_le]
    rfl

theorem natBitLength_pos {n : Nat} (h : n ≠ 0) : 0 < natBitLength n := by
  rw [natBitLength_pos_eq h]; omega

theorem natBitLength_eq_zero_iff (n : Nat) : natBitLength n = 0 ↔ n = 0 := by
  constructor
  · intro h
    by_cases hn : n = 0
    · exact hn
    · have := natBitLength_pos hn; omega
  · rintro rfl; exact natBitLength_zero

theorem lt_two_pow_natBitLength (n : Nat) : n < 2 ^ natBitLength n := by
  refine Nat.strongRecOn n (fun n ih => ?_)
  by_cases hn : n = 0
  · subst hn; simp [natBitLength_zero]
  · rw [natBitLength_pos_eq hn, Nat.pow_add, Nat.pow_one]
    have hsub : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
    have hih := ih (n / 2) hsub
    omega

theorem two_pow_natBitLength_sub_one_le {n : Nat} (hn : n ≠ 0) :
    2 ^ (natBitLength n - 1) ≤ n := by
  refine Nat.strongRecOn n (fun n ih hn => ?_) hn
  rw [natBitLength_pos_eq hn]
  have hsimp : 1 + natBitLength (n / 2) - 1 = natBitLength (n / 2) := by omega
  rw [hsimp]
  by_cases hdiv : n / 2 = 0
  · rw [hdiv, natBitLength_zero]; simp; omega
  · have hsub : n / 2 < n := Nat.div_lt_self (Nat.pos_of_ne_zero hn) (by decide)
    have hih := ih (n / 2) hsub hdiv
    have hpos : 0 < natBitLength (n / 2) := natBitLength_pos hdiv
    have hpow : 2 ^ natBitLength (n / 2) = 2 * 2 ^ (natBitLength (n / 2) - 1) := by
      cases hbl : natBitLength (n / 2) with
      | zero => omega
      | succ k => simp [Nat.pow_succ']
    omega

theorem natBitLength_le_of_lt_two_pow {n k : Nat} (h : n < 2 ^ k) :
    natBitLength n ≤ k := by
  induction k generalizing n with
  | zero =>
    have hn0 : n = 0 := by simp at h; omega
    subst hn0; simp [natBitLength_zero]
  | succ k ih =>
    by_cases hn : n = 0
    · subst hn; simp [natBitLength_zero]
    · rw [natBitLength_pos_eq hn]
      rw [Nat.pow_succ'] at h
      have hdiv : n / 2 < 2 ^ k := by omega
      have := ih hdiv
      omega

theorem natBitLength_pow2 (k : Nat) : natBitLength (2 ^ k) = k + 1 := by
  induction k with
  | zero => decide
  | succ k ih =>
    have hne : 2 ^ (k + 1) ≠ 0 := Nat.ne_of_gt (Nat.two_pow_pos (k + 1))
    rw [natBitLength_pos_eq hne]
    have hdiv : 2 ^ (k + 1) / 2 = 2 ^ k := by
      rw [Nat.pow_succ]; exact Nat.mul_div_cancel _ (by decide)
    rw [hdiv, ih]
    omega

private theorem nat_testBit_eq_false_of_lt_two_pow {n k i : Nat}
    (hn : n < 2 ^ k) (hi : k ≤ i) : n.testBit i = false := by
  have h1 : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) hi
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hn h1)

private theorem nat_lt_two_pow_of_testBit_false {n k : Nat}
    (h : ∀ i, k ≤ i → n.testBit i = false) : n < 2 ^ k := by
  by_cases hlt : n < 2 ^ k
  · exact hlt
  · exfalso
    have hle : 2 ^ k ≤ n := Nat.le_of_not_lt hlt
    have hne : n ≠ 0 := by
      have := Nat.two_pow_pos k; omega
    have hbl_gt : k < natBitLength n := by
      by_cases hlt2 : k < natBitLength n
      · exact hlt2
      · exfalso
        have hbl_le : natBitLength n ≤ k := Nat.le_of_not_lt hlt2
        have h1 : n < 2 ^ natBitLength n := lt_two_pow_natBitLength n
        have h2 : 2 ^ natBitLength n ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hbl_le
        omega
    let top := natBitLength n - 1
    have htop_ge : k ≤ top := by omega
    have htop_lo : 2 ^ top ≤ n := two_pow_natBitLength_sub_one_le hne
    have htop_hi : n < 2 ^ (top + 1) := by
      have h1 : top + 1 = natBitLength n := by
        have := natBitLength_pos hne; omega
      rw [h1]; exact lt_two_pow_natBitLength n
    have hdiv_eq : n / 2 ^ top = 1 := by
      have hpos : 0 < 2 ^ top := Nat.two_pow_pos top
      have h1 : 1 ≤ n / 2 ^ top := (Nat.le_div_iff_mul_le hpos).2 (by simpa using htop_lo)
      have h2 : n / 2 ^ top < 2 := (Nat.div_lt_iff_lt_mul hpos).2 (by
        rw [Nat.pow_succ'] at htop_hi; omega)
      omega
    have htb : n.testBit top = true := by
      rw [Nat.testBit_eq_decide_div_mod_eq, hdiv_eq]; decide
    have htb_false := h top htop_ge
    rw [htb] at htb_false
    cases htb_false

private theorem nat_testBit_top {n : Nat} (hn : n ≠ 0) :
    n.testBit (natBitLength n - 1) = true := by
  let top := natBitLength n - 1
  have htop_lo : 2 ^ top ≤ n := two_pow_natBitLength_sub_one_le hn
  have htop_hi : n < 2 ^ (top + 1) := by
    have h1 : top + 1 = natBitLength n := by
      have := natBitLength_pos hn; omega
    rw [h1]; exact lt_two_pow_natBitLength n
  have hdiv_eq : n / 2 ^ top = 1 := by
    have hpos : 0 < 2 ^ top := Nat.two_pow_pos top
    have h1 : 1 ≤ n / 2 ^ top := (Nat.le_div_iff_mul_le hpos).2 (by simpa using htop_lo)
    have h2 : n / 2 ^ top < 2 := (Nat.div_lt_iff_lt_mul hpos).2 (by
      rw [Nat.pow_succ'] at htop_hi; omega)
    omega
  rw [Nat.testBit_eq_decide_div_mod_eq, hdiv_eq]; decide

private theorem xor_shift_lt_self {r d : Nat} (hd : d ≠ 0)
    (hgt : natBitLength d - 1 < natBitLength r) :
    r ^^^ (d <<< (natBitLength r - 1 - (natBitLength d - 1))) < r := by
  have hr_ne : r ≠ 0 := by
    intro h0; subst h0; rw [natBitLength_zero] at hgt; omega
  let top := natBitLength r - 1
  let degD := natBitLength d - 1
  let shift := top - degD
  have hlt_pow : r ^^^ (d <<< shift) < 2 ^ top := by
    apply nat_lt_two_pow_of_testBit_false
    intro i hi
    rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
    by_cases hieq : i = top
    · subst hieq
      have htr : r.testBit top = true := nat_testBit_top hr_ne
      have hge : shift ≤ top := Nat.sub_le _ _
      have hsub : top - shift = degD := by omega
      have htd : d.testBit degD = true := nat_testBit_top hd
      simp [htr, hge, hsub, htd]
    · have higt : top < i := by omega
      have hbr_le : natBitLength r ≤ i := by
        have := natBitLength_pos hr_ne; omega
      have htr : r.testBit i = false :=
        nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength r) hbr_le
      have htd : (decide (shift ≤ i) && d.testBit (i - shift)) = false := by
        by_cases hsi : shift ≤ i
        · have hbd_le : natBitLength d ≤ i - shift := by
            have := natBitLength_pos hd; omega
          have h1 : d.testBit (i - shift) = false :=
            nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength d) hbd_le
          simp [hsi, h1]
        · simp [hsi]
      simp [htr, htd]
  exact Nat.lt_of_lt_of_le hlt_pow (two_pow_natBitLength_sub_one_le hr_ne)

/-! ### 2. Structurally-Recursive Carry-Less Multiplication (`clmul`) over `Nat` -/

/-- Structurally-recursive carry-less polynomial multiplication helper (`fuel ≥ b` suffices). -/
def clmulAux : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | fuel + 1, a, b =>
      if b == 0 then 0
      else (if b % 2 == 1 then a else 0) ^^^ ((clmulAux fuel a (b / 2)) <<< 1)

/-- Carry-less polynomial multiplication over GF(2)[x] encoded on `Nat`.
    Matches `NVlabs/CuTe`'s `F2.__mul__` bit-for-bit and reduces directly in Lean's kernel. -/
def clmul (a b : Nat) : Nat := clmulAux b a b

private theorem clmulAux_zero (fuel a : Nat) : clmulAux fuel a 0 = 0 := by
  cases fuel <;> rfl

private theorem clmulAux_eq_of_ge :
    ∀ fuel a b, b ≤ fuel → clmulAux fuel a b = clmul a b
  | 0, a, b, hle => by
      have hb : b = 0 := by omega
      subst hb; rfl
  | fuel + 1, a, 0, _ => rfl
  | fuel + 1, a, b + 1, hle => by
      unfold clmul
      simp only [clmulAux, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false,
                 beq_iff_eq, ↓reduceIte]
      have hdiv_le_f : (b + 1) / 2 ≤ fuel := by omega
      rw [clmulAux_eq_of_ge fuel a ((b + 1) / 2) hdiv_le_f]
      cases hb : b with
      | zero =>
        have h0 : (0 + 1) / 2 = 0 := by decide
        rw [h0, clmulAux_zero]; rfl
      | succ b' =>
        have hdiv_le_b' : (b' + 1 + 1) / 2 ≤ b' + 1 := by omega
        rw [clmulAux_eq_of_ge (b' + 1) a ((b' + 1 + 1) / 2) hdiv_le_b']

theorem clmul_zero_right (a : Nat) : clmul a 0 = 0 := rfl

theorem clmul_eq (a b : Nat) :
    clmul a b = if b = 0 then 0
                else (if b % 2 = 1 then a else 0) ^^^ ((clmul a (b / 2)) <<< 1) := by
  cases b with
  | zero => rfl
  | succ k =>
    unfold clmul
    simp only [clmulAux, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false,
               beq_iff_eq, ↓reduceIte]
    have hdiv_le : (k + 1) / 2 ≤ k := by omega
    rw [clmulAux_eq_of_ge k a ((k + 1) / 2) hdiv_le]
    rfl

theorem clmul_zero_left (b : Nat) : clmul 0 b = 0 := by
  refine Nat.strongRecOn b (fun b ih => ?_)
  rw [clmul_eq]
  by_cases hb : b = 0
  · simp [hb]
  · have hsub : b / 2 < b := Nat.div_lt_self (Nat.pos_of_ne_zero hb) (by decide)
    simp [hb, ih (b / 2) hsub]

theorem clmul_one_right (a : Nat) : clmul a 1 = a := by
  rw [clmul_eq]
  simp [clmul_zero_right]

private theorem nat_xor_shiftLeft_one (x y : Nat) :
    (x ^^^ y) <<< 1 = (x <<< 1) ^^^ (y <<< 1) := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_xor, Nat.testBit_shiftLeft]
  cases decide (1 ≤ i) <;> cases x.testBit (i - 1) <;> cases y.testBit (i - 1) <;> rfl

private theorem nat_shiftLeft_one_eq_mul_two (x : Nat) : x <<< 1 = x * 2 := by
  rw [Nat.shiftLeft_eq]

theorem clmul_one_left (b : Nat) : clmul 1 b = b := by
  refine Nat.strongRecOn b (fun b ih => ?_)
  rw [clmul_eq]
  by_cases hb : b = 0
  · simp [hb]
  · have hsub : b / 2 < b := Nat.div_lt_self (Nat.pos_of_ne_zero hb) (by decide)
    simp only [hb, ↓reduceIte]
    rw [ih (b / 2) hsub]
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
    cases i with
    | zero =>
      simp [Nat.testBit_zero]
      by_cases hmod : b % 2 = 1
      · simp [hmod]
      · have h0 : b % 2 = 0 := by omega
        simp [h0]
    | succ k =>
      have hlt : (if b % 2 = 1 then (1 : Nat) else 0).testBit (k + 1) = false := by
        split <;> exact Nat.testBit_lt_two_pow (by
          have : 2 ≤ 2 ^ (k + 1) := by
            rw [Nat.pow_succ']; have := Nat.two_pow_pos k; omega
          omega)
      rw [hlt, Bool.false_xor]
      simp [Nat.testBit_succ]

theorem clmul_shiftLeft_one_left (a b : Nat) :
    clmul (a <<< 1) b = (clmul a b) <<< 1 := by
  refine Nat.strongRecOn b (fun b ih => ?_)
  rw [clmul_eq (a <<< 1) b, clmul_eq a b]
  by_cases hb : b = 0
  · simp [hb]
  · have hsub : b / 2 < b := Nat.div_lt_self (Nat.pos_of_ne_zero hb) (by decide)
    simp only [hb, ↓reduceIte]
    rw [ih (b / 2) hsub, nat_xor_shiftLeft_one]
    split <;> simp

theorem clmul_shiftLeft_one_right (a b : Nat) :
    clmul a (b <<< 1) = (clmul a b) <<< 1 := by
  by_cases hb : b = 0
  · subst hb; simp [clmul_zero_right]
  · have hne : b <<< 1 ≠ 0 := by
      rw [nat_shiftLeft_one_eq_mul_two]; omega
    rw [clmul_eq a (b <<< 1)]
    simp only [hne, ↓reduceIte]
    have hmod : (b <<< 1) % 2 = 0 := by rw [nat_shiftLeft_one_eq_mul_two]; omega
    have hdiv : (b <<< 1) / 2 = b := by rw [nat_shiftLeft_one_eq_mul_two]; omega
    simp [hmod, hdiv]

theorem clmul_shiftLeft_left (a b k : Nat) :
    clmul (a <<< k) b = (clmul a b) <<< k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h1 : a <<< (k + 1) = (a <<< k) <<< 1 := by
      simp [Nat.shiftLeft_eq, Nat.pow_succ, Nat.mul_assoc]
    have h2 : (clmul a b) <<< (k + 1) = ((clmul a b) <<< k) <<< 1 := by
      simp [Nat.shiftLeft_eq, Nat.pow_succ, Nat.mul_assoc]
    rw [h1, clmul_shiftLeft_one_left, ih, h2]

theorem clmul_shiftLeft_right (a b k : Nat) :
    clmul a (b <<< k) = (clmul a b) <<< k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h1 : b <<< (k + 1) = (b <<< k) <<< 1 := by
      simp [Nat.shiftLeft_eq, Nat.pow_succ, Nat.mul_assoc]
    have h2 : (clmul a b) <<< (k + 1) = ((clmul a b) <<< k) <<< 1 := by
      simp [Nat.shiftLeft_eq, Nat.pow_succ, Nat.mul_assoc]
    rw [h1, clmul_shiftLeft_one_right, ih, h2]

theorem clmul_pow2_right (a k : Nat) : clmul a (2 ^ k) = a * 2 ^ k := by
  have h1 : 2 ^ k = 1 <<< k := by simp [Nat.shiftLeft_eq]
  calc clmul a (2 ^ k) = clmul a (1 <<< k) := by rw [h1]
    _ = (clmul a 1) <<< k := clmul_shiftLeft_right a 1 k
    _ = a <<< k := by rw [clmul_one_right]
    _ = a * 2 ^ k := by simp [Nat.shiftLeft_eq]

theorem clmul_pow2_left (k b : Nat) : clmul (2 ^ k) b = 2 ^ k * b := by
  have h1 : 2 ^ k = 1 <<< k := by simp [Nat.shiftLeft_eq]
  calc clmul (2 ^ k) b = clmul (1 <<< k) b := by rw [h1]
    _ = (clmul 1 b) <<< k := clmul_shiftLeft_left 1 b k
    _ = b <<< k := by rw [clmul_one_left]
    _ = 2 ^ k * b := by simp [Nat.shiftLeft_eq, Nat.mul_comm]

theorem clmul_xor_left (a b c : Nat) :
    clmul (a ^^^ b) c = clmul a c ^^^ clmul b c := by
  refine Nat.strongRecOn c (fun c ih => ?_)
  by_cases hc : c = 0
  · subst hc; simp [clmul_zero_right]
  · have hsub : c / 2 < c := Nat.div_lt_self (Nat.pos_of_ne_zero hc) (by decide)
    rw [clmul_eq (a ^^^ b) c, clmul_eq a c, clmul_eq b c]
    simp only [hc, ↓reduceIte]
    rw [ih (c / 2) hsub, nat_xor_shiftLeft_one]
    by_cases hmod : c % 2 = 1
    · simp only [hmod, ↓reduceIte]
      apply Nat.eq_of_testBit_eq
      intro i
      simp only [Nat.testBit_xor]
      cases a.testBit i <;> cases b.testBit i <;>
        cases (clmul a (c / 2) <<< 1).testBit i <;> cases (clmul b (c / 2) <<< 1).testBit i <;> rfl
    · simp [hmod]

private theorem xor_mod_two (b c : Nat) :
    ((b ^^^ c) % 2 = 1) ↔ ((b % 2 = 1) ≠ (c % 2 = 1)) := by
  have htb : (b ^^^ c).testBit 0 = xor (b.testBit 0) (c.testBit 0) := Nat.testBit_xor b c 0
  simp only [Nat.testBit_zero] at htb
  have hb : b % 2 = 0 ∨ b % 2 = 1 := by omega
  have hc : c % 2 = 0 ∨ c % 2 = 1 := by omega
  rcases hb with hb | hb <;> rcases hc with hc | hc <;> simp [hb, hc] at htb ⊢ <;> omega

private theorem xor_div_two (b c : Nat) : (b ^^^ c) / 2 = (b / 2) ^^^ (c / 2) := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, ← Nat.testBit_succ, ← Nat.testBit_succ, ← Nat.testBit_succ, Nat.testBit_xor]

theorem clmul_xor_right (a b c : Nat) :
    clmul a (b ^^^ c) = clmul a b ^^^ clmul a c := by
  suffices h : ∀ s b c, b + c = s → clmul a (b ^^^ c) = clmul a b ^^^ clmul a c from
    h (b + c) b c rfl
  intro s
  refine Nat.strongRecOn s (fun s ih b c hsum => ?_)
  by_cases hb : b = 0
  · subst hb; simp [clmul_zero_right]
  · by_cases hc : c = 0
    · subst hc; simp [clmul_zero_right]
    · have hsub : b / 2 + c / 2 < s := by omega
      have hih := ih (b / 2 + c / 2) hsub (b / 2) (c / 2) rfl
      have hStep : ∀ x, clmul a x = (if x % 2 = 1 then a else 0) ^^^ ((clmul a (x / 2)) <<< 1) := by
        intro x
        rw [clmul_eq a x]
        by_cases hx : x = 0
        · subst hx; simp [clmul_zero_right]
        · simp [hx]
      rw [hStep (b ^^^ c), hStep b, hStep c, xor_div_two, hih, nat_xor_shiftLeft_one]
      have hmod := xor_mod_two b c
      by_cases hbm : b % 2 = 1 <;> by_cases hcm : c % 2 = 1
      · have hnot : ¬ ((b ^^^ c) % 2 = 1) := by rw [hmod]; simp [hbm, hcm]
        simp only [hbm, hcm, hnot, ↓reduceIte, Nat.zero_xor]
        apply Nat.eq_of_testBit_eq; intro i
        simp only [Nat.testBit_xor]
        cases a.testBit i <;> cases (clmul a (b / 2) <<< 1).testBit i <;>
          cases (clmul a (c / 2) <<< 1).testBit i <;> rfl
      · have hyes : (b ^^^ c) % 2 = 1 := by rw [hmod]; simp [hbm, hcm]
        simp only [hbm, hcm, hyes, ↓reduceIte, Nat.zero_xor]
        apply Nat.eq_of_testBit_eq; intro i
        simp only [Nat.testBit_xor]
        cases a.testBit i <;> cases (clmul a (b / 2) <<< 1).testBit i <;>
          cases (clmul a (c / 2) <<< 1).testBit i <;> rfl
      · have hyes : (b ^^^ c) % 2 = 1 := by rw [hmod]; simp [hbm, hcm]
        simp only [hbm, hcm, hyes, ↓reduceIte, Nat.zero_xor]
        apply Nat.eq_of_testBit_eq; intro i
        simp only [Nat.testBit_xor]
        cases a.testBit i <;> cases (clmul a (b / 2) <<< 1).testBit i <;>
          cases (clmul a (c / 2) <<< 1).testBit i <;> rfl
      · have hnot : ¬ ((b ^^^ c) % 2 = 1) := by rw [hmod]; simp [hbm, hcm]
        simp [hbm, hcm, hnot]

theorem clmul_comm (a b : Nat) : clmul a b = clmul b a := by
  refine Nat.strongRecOn b (fun b ih a => ?_) a
  by_cases hb : b = 0
  · subst hb; simp [clmul_zero_right, clmul_zero_left]
  · have hsub : b / 2 < b := Nat.div_lt_self (Nat.pos_of_ne_zero hb) (by decide)
    rw [clmul_eq a b]
    simp only [hb, ↓reduceIte]
    rw [ih (b / 2) hsub a, ← clmul_shiftLeft_one_left]
    have hb_eq : b = (if b % 2 = 1 then 1 else 0) ^^^ ((b / 2) <<< 1) := by
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
      cases i with
      | zero =>
        simp [Nat.testBit_zero]
        by_cases hmod : b % 2 = 1
        · simp [hmod]
        · have h0 : b % 2 = 0 := by omega
          simp [h0]
      | succ k =>
        have hlt : (if b % 2 = 1 then (1 : Nat) else 0).testBit (k + 1) = false := by
          split <;> exact Nat.testBit_lt_two_pow (by
            have : 2 ≤ 2 ^ (k + 1) := by
              rw [Nat.pow_succ']; have := Nat.two_pow_pos k; omega
            omega)
        rw [hlt, Bool.false_xor]
        simp [Nat.testBit_succ]
    conv => rhs; rw [hb_eq]
    rw [clmul_xor_left]
    by_cases hmod : b % 2 = 1
    · simp [hmod, clmul_one_left]
    · simp [hmod, clmul_zero_left]

theorem clmul_assoc (a b c : Nat) : clmul (clmul a b) c = clmul a (clmul b c) := by
  refine Nat.strongRecOn c (fun c ih => ?_)
  by_cases hc : c = 0
  · subst hc; simp [clmul_zero_right]
  · have hsub : c / 2 < c := Nat.div_lt_self (Nat.pos_of_ne_zero hc) (by decide)
    rw [clmul_eq (clmul a b) c, clmul_eq b c]
    simp only [hc, ↓reduceIte]
    rw [clmul_xor_right, clmul_shiftLeft_one_right, ← ih (c / 2) hsub]
    by_cases hmod : c % 2 = 1
    · simp [hmod]
    · simp [hmod, clmul_zero_right]

theorem clmul_bitLength_bound {a b : Nat} (ha : a ≠ 0) (hb : b ≠ 0) :
    natBitLength (clmul a b) = natBitLength a + natBitLength b - 1 := by
  refine Nat.strongRecOn b (fun b ih hb => ?_) hb
  rw [clmul_eq a b]
  simp only [hb, ↓reduceIte]
  by_cases hdiv : b / 2 = 0
  · have hb1 : b = 1 := by omega
    subst hb1
    simp [clmul_zero_right, natBitLength_pos_eq (by decide : (1 : Nat) ≠ 0), natBitLength_zero]
  · have hsub : b / 2 < b := Nat.div_lt_self (Nat.pos_of_ne_zero hb) (by decide)
    have hih := ih (b / 2) hsub hdiv
    have hbl_b : natBitLength b = 1 + natBitLength (b / 2) := natBitLength_pos_eq hb
    have hposA : 0 < natBitLength a := natBitLength_pos ha
    have hposDiv : 0 < natBitLength (b / 2) := natBitLength_pos hdiv
    let p := clmul a (b / 2)
    have hp_bl : natBitLength p = natBitLength a + natBitLength (b / 2) - 1 := hih
    have hp_ne : p ≠ 0 := by
      intro h0; rw [h0, natBitLength_zero] at hp_bl; omega
    let target := natBitLength a + natBitLength b - 1
    have htarget_eq : target = natBitLength p + 1 := by dsimp only [target]; omega
    have hlt : ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1)) < 2 ^ target := by
      apply nat_lt_two_pow_of_testBit_false
      intro i hi
      rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
      have ha_false : (if b % 2 = 1 then a else 0).testBit i = false := by
        split
        · exact nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength a) (by omega)
        · simp
      have hp_false : (decide (1 ≤ i) && p.testBit (i - 1)) = false := by
        by_cases h1 : 1 ≤ i
        · have h2 : p.testBit (i - 1) = false :=
            nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength p) (by omega)
          simp [h1, h2]
        · simp [h1]
      simp [ha_false, hp_false]
    have hge_top : ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1)).testBit (target - 1) = true := by
      rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
      have ha_false : (if b % 2 = 1 then a else 0).testBit (target - 1) = false := by
        split
        · exact nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength a) (by omega)
        · simp
      have h1 : 1 ≤ target - 1 := by omega
      have hsub2 : target - 1 - 1 = natBitLength p - 1 := by omega
      have hp_true : p.testBit (natBitLength p - 1) = true := nat_testBit_top hp_ne
      simp [ha_false, h1, hsub2, hp_true]
    have hle1 : natBitLength ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1)) ≤ target :=
      natBitLength_le_of_lt_two_pow hlt
    have hge1 : target ≤ natBitLength ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1)) := by
      by_cases hge2 : target ≤ natBitLength ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1))
      · exact hge2
      · exfalso
        have hle2 : natBitLength ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1)) ≤ target - 1 := by omega
        have hfalse := nat_testBit_eq_false_of_lt_two_pow
          (lt_two_pow_natBitLength ((if b % 2 = 1 then a else 0) ^^^ (p <<< 1))) hle2
        rw [hge_top] at hfalse
        cases hfalse
    dsimp only [target, p] at hle1 hge1
    omega

/-! ### 3. The `F2` Stride Scalar Structure & Algebraic Ring Laws -/

/-- Element of the binary polynomial stride ring `F2 = GF(2)[x]` (`+` = XOR, `*` = carry-less),
    matching `NVlabs/CuTe/pycute/swizzle.py::F2`. -/
structure F2 where
  val : Nat
  deriving Repr, BEq, DecidableEq, Ord

namespace F2

def zero : F2 := ⟨0⟩
def one : F2 := ⟨1⟩

def add (a b : F2) : F2 := ⟨a.val ^^^ b.val⟩
def mul (a b : F2) : F2 := ⟨clmul a.val b.val⟩
def bitLength (a : F2) : Nat := natBitLength a.val

instance : OfNat F2 n := ⟨⟨n⟩⟩
instance : Add F2 := ⟨F2.add⟩
instance : Sub F2 := ⟨F2.add⟩
instance : Neg F2 := ⟨id⟩
instance : Mul F2 := ⟨F2.mul⟩
instance : LT F2 := ⟨fun a b => a.val < b.val⟩
instance : LE F2 := ⟨fun a b => a.val ≤ b.val⟩

@[ext] theorem ext {a b : F2} (h : a.val = b.val) : a = b := by
  cases a; cases b; simp only [mk.injEq]; exact h

theorem add_val (a b : F2) : (a + b).val = a.val ^^^ b.val := rfl
theorem mul_val (a b : F2) : (a * b).val = clmul a.val b.val := rfl

theorem add_comm (a b : F2) : a + b = b + a :=
  F2.ext (Nat.xor_comm a.val b.val)

theorem add_assoc (a b c : F2) : (a + b) + c = a + (b + c) :=
  F2.ext (Nat.xor_assoc a.val b.val c.val)

theorem add_zero (a : F2) : a + 0 = a :=
  F2.ext (Nat.xor_zero a.val)

theorem zero_add (a : F2) : 0 + a = a :=
  F2.ext (Nat.zero_xor a.val)

theorem add_self (a : F2) : a + a = 0 :=
  F2.ext (Nat.xor_self a.val)

theorem add_cancel_left (a b : F2) : a + (a + b) = b := by
  rw [← add_assoc, add_self, zero_add]

theorem mul_zero (a : F2) : a * 0 = 0 :=
  F2.ext (clmul_zero_right a.val)

theorem zero_mul (a : F2) : 0 * a = 0 :=
  F2.ext (clmul_zero_left a.val)

theorem mul_one (a : F2) : a * 1 = a :=
  F2.ext (clmul_one_right a.val)

theorem one_mul (a : F2) : 1 * a = a :=
  F2.ext (clmul_one_left a.val)

theorem mul_comm (a b : F2) : a * b = b * a :=
  F2.ext (clmul_comm a.val b.val)

theorem mul_assoc (a b c : F2) : (a * b) * c = a * (b * c) :=
  F2.ext (clmul_assoc a.val b.val c.val)

theorem mul_add (a b c : F2) : a * (b + c) = a * b + a * c :=
  F2.ext (clmul_xor_right a.val b.val c.val)

theorem add_mul (a b c : F2) : (a + b) * c = a * c + b * c :=
  F2.ext (clmul_xor_left a.val b.val c.val)

/-- Power-of-two scaling in `F2` coincides exactly with ordinary `Nat` multiplication! -/
theorem mul_pow2 (a : F2) (k : Nat) : a * ⟨2 ^ k⟩ = ⟨a.val * 2 ^ k⟩ :=
  F2.ext (clmul_pow2_right a.val k)

theorem pow2_mul (k : Nat) (b : F2) : (⟨2 ^ k⟩ : F2) * b = ⟨2 ^ k * b.val⟩ :=
  F2.ext (clmul_pow2_left k b.val)

/-! ### 4. Structurally-Recursive Carry-Less Euclidean Division (`F2.divmod`) -/

/-- Structurally-recursive carry-less Euclidean division helper (`fuel ≥ r` always suffices). -/
def divmodAux : Nat → Nat → Nat → Nat → Nat → Nat × Nat
  | 0, _, _, q, r => (q, r)
  | fuel + 1, d, degD, q, r =>
      let br := natBitLength r
      if degD < br then
        let shift := br - 1 - degD
        divmodAux fuel d degD (q ^^^ (1 <<< shift)) (r ^^^ (d <<< shift))
      else
        (q, r)

/-- Carry-less Euclidean division `divmod(a, d)` in `GF(2)[x]`, matching `NVlabs/CuTe`'s
    `F2.__divmod__`: returns `(q, r)` with `a = q * d + r` and `r.bitLength < d.bitLength`.
    For `d = 0`, returns `(0, a)`. -/
def divmod (a d : F2) : F2 × F2 :=
  if d.val == 0 then (0, a)
  else
    let (q, r) := divmodAux a.val d.val (natBitLength d.val - 1) 0 a.val
    (⟨q⟩, ⟨r⟩)

private theorem divmodAux_spec (d : Nat) (hd : d ≠ 0) :
    ∀ fuel q r, r ≤ fuel →
      let res := divmodAux fuel d (natBitLength d - 1) q r
      clmul res.1 d ^^^ res.2 = clmul q d ^^^ r ∧
      natBitLength res.2 < natBitLength d
  | 0, q, r, hle => by
      have hr : r = 0 := by omega
      subst hr
      simp [divmodAux, natBitLength_zero, natBitLength_pos hd]
  | fuel + 1, q, r, hle => by
      simp only [divmodAux]
      by_cases hgt : natBitLength d - 1 < natBitLength r
      · simp only [hgt, ↓reduceIte]
        let degD := natBitLength d - 1
        let shift := natBitLength r - 1 - degD
        have hdec : r ^^^ (d <<< shift) < r := xor_shift_lt_self hd hgt
        have hle' : r ^^^ (d <<< shift) ≤ fuel := by omega
        have ⟨hinv, hdeg⟩ := divmodAux_spec d hd fuel (q ^^^ (1 <<< shift)) (r ^^^ (d <<< shift)) hle'
        refine ⟨?_, hdeg⟩
        rw [hinv, clmul_xor_left, clmul_shiftLeft_left, clmul_one_left]
        apply Nat.eq_of_testBit_eq; intro i
        simp only [Nat.testBit_xor]
        cases (clmul q d).testBit i <;> cases (d <<< shift).testBit i <;> cases r.testBit i <;> rfl
      · simp only [hgt, ↓reduceIte]
        have hposD : 0 < natBitLength d := natBitLength_pos hd
        exact ⟨trivial, by omega⟩

/-- **Euclidean Division Theorem in `F2 = GF(2)[x]`:**
    For every `a d : F2` with `d ≠ 0`, `let (q, r) := F2.divmod a d` satisfies:
    1. `a = q * d + r` (carry-less division identity),
    2. `r.bitLength < d.bitLength` (`deg(r) < deg(d)`), and
    3. `r.val < d.val` (remainder is always an in-bounds coordinate of extent `d`). -/
theorem divmod_spec (a d : F2) (hd : d.val ≠ 0) :
    let qr := F2.divmod a d
    a = qr.1 * d + qr.2 ∧
    qr.2.bitLength < d.bitLength ∧
    qr.2.val < d.val := by
  unfold F2.divmod
  simp only [hd, beq_iff_eq, ↓reduceIte]
  have ⟨hinv, hdeg⟩ := divmodAux_spec d.val hd a.val 0 a.val (Nat.le_refl a.val)
  rw [clmul_zero_left, Nat.zero_xor] at hinv
  refine ⟨F2.ext hinv.symm, hdeg, ?_⟩
  have h1 : (divmodAux a.val d.val (natBitLength d.val - 1) 0 a.val).2 <
      2 ^ natBitLength (divmodAux a.val d.val (natBitLength d.val - 1) 0 a.val).2 :=
    lt_two_pow_natBitLength _
  have h2 : 2 ^ natBitLength (divmodAux a.val d.val (natBitLength d.val - 1) 0 a.val).2 ≤
      2 ^ (natBitLength d.val - 1) :=
    Nat.pow_le_pow_right (by decide) (by omega)
  have h3 : 2 ^ (natBitLength d.val - 1) ≤ d.val := two_pow_natBitLength_sub_one_le hd
  omega

/-- **Uniqueness of Euclidean Division in `F2 = GF(2)[x]`:**
    If `a = q' * d + r'` with `r'.bitLength < d.bitLength`, then `(q', r') = F2.divmod a d`. -/
theorem divmod_unique (a d q' r' : F2) (hd : d.val ≠ 0)
    (heq : a = q' * d + r') (hdeg : r'.bitLength < d.bitLength) :
    (q', r') = F2.divmod a d := by
  have ⟨hspecEq, hspecDeg, _⟩ := divmod_spec a d hd
  let q := (F2.divmod a d).1
  let r := (F2.divmod a d).2
  have hdiff : (q' + q) * d = r' + r := by
    rw [add_mul]
    have h0 : q' * d + r' = q * d + r := by rw [← heq, ← hspecEq]
    have h1 : q' * d + q * d = (q' * d + r') + (q * d + r) + (r' + r) := by
      apply F2.ext; apply Nat.eq_of_testBit_eq; intro i
      simp only [add_val, Nat.testBit_xor]
      cases (q' * d).val.testBit i <;> cases (q * d).val.testBit i <;>
        cases r'.val.testBit i <;> cases r.val.testBit i <;> rfl
    rw [h0, add_self, zero_add] at h1
    exact h1
  have hq_eq : q' = q := by
    by_cases hqe : q' = q
    · exact hqe
    · exfalso
      have hqne : (q' + q).val ≠ 0 := by
        intro h0
        apply hqe
        have h1 : q' + q = 0 := F2.ext h0
        have h2 := congrArg (fun x => x + q) h1
        simpa [add_assoc, add_self, add_zero, zero_add] using h2
      have hbl_lhs : natBitLength ((q' + q) * d).val =
          natBitLength (q' + q).val + natBitLength d.val - 1 :=
        clmul_bitLength_bound hqne hd
      have hposQ : 0 < natBitLength (q' + q).val := natBitLength_pos hqne
      have hbl_rhs_lt : natBitLength (r' + r).val < natBitLength d.val := by
        have hlt : (r' + r).val < 2 ^ (natBitLength d.val - 1) := by
          apply nat_lt_two_pow_of_testBit_false
          intro i hi
          rw [add_val, Nat.testBit_xor]
          have hr1 : r'.val.testBit i = false :=
            nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength r'.val) (by
              have hdeg' : natBitLength r'.val < natBitLength d.val := hdeg; omega)
          have hr2 : r.val.testBit i = false :=
            nat_testBit_eq_false_of_lt_two_pow (lt_two_pow_natBitLength r.val) (by
              have hspecDeg' : natBitLength r.val < natBitLength d.val := hspecDeg; omega)
          simp [hr1, hr2]
        have hle := natBitLength_le_of_lt_two_pow hlt
        have hposD := natBitLength_pos hd
        omega
      rw [hdiff] at hbl_lhs
      omega
  have hr_eq : r' = r := by
    rw [hq_eq] at heq
    have h1 : q * d + r' = q * d + r := by rw [← heq, ← hspecEq]
    have h2 := congrArg (fun x => q * d + x) h1
    simpa [add_cancel_left] using h2
  exact Prod.ext hq_eq hr_eq

/-- For a power-of-two divisor `2^k`, carry-less `F2.divmod` is an exact bit-field split:
    `(a >>> k, a &&& (2^k - 1))`. -/
theorem divmod_pow2 (a : F2) (k : Nat) :
    F2.divmod a ⟨2 ^ k⟩ = (⟨a.val >>> k⟩, ⟨a.val &&& (2 ^ k - 1)⟩) := by
  symm
  apply divmod_unique
  · exact Nat.ne_of_gt (Nat.two_pow_pos k)
  · apply F2.ext
    rw [add_val, mul_pow2]
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_xor, Nat.and_two_pow_sub_one_eq_mod, Nat.testBit_mod_two_pow]
    have hmul : (a.val >>> k) * 2 ^ k = (a.val >>> k) <<< k := by simp [Nat.shiftLeft_eq]
    rw [hmul, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
    by_cases hlt : i < k
    · have hnge : ¬ k ≤ i := by omega
      simp [hlt, hnge]
    · have hge : k ≤ i := by omega
      have hadd : k + (i - k) = i := by omega
      simp [hlt, hge, hadd]
  · simp only [bitLength]
    rw [natBitLength_pow2]
    have hlt : (a.val &&& (2 ^ k - 1)) < 2 ^ k := by
      rw [Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_lt _ (Nat.two_pow_pos k)
    have hle := natBitLength_le_of_lt_two_pow hlt
    omega

end F2

/-! ### 5. Carry-Free `F2` Coordinates (`idx2crdF2`, `crd2idxF2`) & `F2Layout` -/

/-- Check `NVlabs/CuTe`'s exact carry-free prefix-product admissibility condition for `idx2crd(F2, shape)`:
    every prefix product `pps` across `flatten(shape)[:-1]` multiplies the next extent without carries
    (`clmul pps s == pps * s`), and every divisor extent is nonzero. -/
def carryFreeShapeList : Nat → List Nat → Bool
  | _, [] => true
  | _, [_] => true
  | pps, s :: rest =>
      s != 0 && (clmul pps s == pps * s) && carryFreeShapeList (pps * s) rest

def carryFreeShape (s : Shape) : Bool :=
  carryFreeShapeList 1 s.flatten

private def divmodChainF2 : F2 → List Nat → Option (List F2)
  | idx, [] => some [idx]
  | idx, [_] => some [idx]
  | idx, s :: rest =>
      if s == 0 then none
      else
        let (q, r) := F2.divmod idx ⟨s⟩
        match divmodChainF2 q rest with
        | some rs => some (r :: rs)
        | none => none

private def unflattenF2Aux : Shape → List F2 → Option (HTuple F2 × List F2)
  | .atom _, v :: rest => some (.atom v, rest)
  | .atom _, [] => none
  | .tuple ss, vs =>
      let rec go : List Shape → List F2 → Option (List (HTuple F2) × List F2)
        | [], rem => some ([], rem)
        | s :: tail, rem => do
            let (c, rem1) ← unflattenF2Aux s rem
            let (cs, rem2) ← go tail rem1
            some (c :: cs, rem2)
      (go ss vs).map fun (cs, rem) => (.tuple cs, rem)

/-- Colexicographical `idx2crd` over `F2` coordinates, matching `NVlabs/CuTe/pycute/swizzle.py::F2._idx2crd`:
    returns `none` on shapes whose prefix products carry (e.g. `(3, 3, 3)`). -/
def idx2crdF2 (idx : F2) (s : Shape) : Option (HTuple F2) :=
  match s with
  | .atom _ => some (.atom idx)
  | .tuple _ =>
      if !carryFreeShape s then none
      else
        match divmodChainF2 idx s.flatten with
        | none => none
        | some leaves =>
            match unflattenF2Aux s leaves with
            | some (c, []) => some c
            | _ => none

mutual
  /-- Colexicographical `crd2idx` recomposing an `HTuple F2` coordinate under `Shape`. -/
  def crd2idxF2 : HTuple F2 → Shape → F2
    | .atom c, .atom _ => c
    | .tuple cs, .tuple ss => crd2idxF2List 1 cs ss
    | _, _ => 0

  def crd2idxF2List (pps : Nat) : List (HTuple F2) → List Shape → F2
    | [], _ => 0
    | _, [] => 0
    | c :: cs', s :: ss' =>
        crd2idxF2 c s * ⟨pps⟩ + crd2idxF2List (pps * s.size) cs' ss'
end

mutual
  /-- Inner product of an `F2` coordinate tuple and an `F2` stride tuple (`+` = XOR, `*` = carry-less). -/
  def innerProductF2 : HTuple F2 → HTuple F2 → F2
    | .atom c, .atom d => c * d
    | .tuple cs, .tuple ds => innerProductF2List cs ds
    | _, _ => 0

  def innerProductF2List : List (HTuple F2) → List (HTuple F2) → F2
    | [], _ => 0
    | _, [] => 0
    | c :: cs', d :: ds' => innerProductF2 c d + innerProductF2List cs' ds'
end

mutual
  /-- Lift an integer `HTuple Nat` coordinate into `HTuple F2` (structurally recursive for kernel `decide`). -/
  def htupleNatToF2 : HTuple Nat → HTuple F2
    | .atom n => .atom ⟨n⟩
    | .tuple cs => .tuple (htupleNatToF2List cs)

  def htupleNatToF2List : List (HTuple Nat) → List (HTuple F2)
    | [] => []
    | c :: cs => htupleNatToF2 c :: htupleNatToF2List cs
end

/-- A CuTe `Layout` whose strides live in `F2 = GF(2)[x]` (`NVlabs/CuTe` 2026). -/
structure F2Layout where
  shape  : Shape
  stride : HTuple F2
  deriving Repr, BEq

namespace F2Layout

/-- Evaluate an `F2Layout` at an explicit `HTuple F2` coordinate. -/
def evalCoord (L : F2Layout) (c : HTuple F2) : F2 :=
  innerProductF2 c L.stride

/-- Evaluate an `F2Layout` at a linear `Nat` index `idx` (colexicographical `idx2crd`). -/
def evalNat (L : F2Layout) (idx : Nat) : Nat :=
  (L.evalCoord (htupleNatToF2 (HTuple.idx2crd idx L.shape))).val

/-- Evaluate an `F2Layout` at an `F2` value (decomposing via `idx2crdF2`). -/
def evalF2 (L : F2Layout) (idx : F2) : Option F2 :=
  (idx2crdF2 idx L.shape).map L.evalCoord

end F2Layout

/-! ### 6. Universal `Swizzle<B, M, S>` ↔ `F2Layout` Equivalence Theorem -/

/-- Canonical rank-3 `F2Layout` encoding ANY right-shifting CuTe `Swizzle<B, M, S>` (`B ≤ S`):
    - Shape:   `(2^M, 2^S, 2^B)` (total span `2^(M + S + B) = sw.spanSize`)
    - Strides: `(F2(1), F2(2^M), F2(2^(M + S) ⊕ 2^M))` -/
def f2LayoutOfSwizzle (B M S : Nat) : F2Layout :=
  { shape  := .tuple [.atom (2 ^ M), .atom (2 ^ S), .atom (2 ^ B)]
    stride := .tuple [.atom ⟨1⟩, .atom ⟨2 ^ M⟩, .atom ⟨(2 ^ (M + S)) ^^^ (2 ^ M)⟩] }

/-- **Universal `Swizzle` ↔ `F2Layout` Equivalence Theorem:**
    For EVERY `B M S : Nat` with `B ≤ S` (covering all Hopper SM90 and Blackwell SM100
    hardware TMA/WGMMA/UMMA swizzle atoms) and EVERY offset `x < 2^(M + S + B)`,
    evaluating the canonical `F2Layout` `(2^M, 2^S, 2^B) : (F2(1), F2(2^M), F2(2^(M+S) ⊕ 2^M))`
    at `x` produces the EXACT same offset as `Swizzle<B, M, S>.applyNat x`! -/
theorem swizzle_eq_f2Layout (B M S : Nat) (hValid : B ≤ S) (x : Nat)
    (hx : x < 2 ^ (M + S + B)) :
    (f2LayoutOfSwizzle B M S).evalNat x = (Swizzle.mk B M (Int.ofNat S)).applyNat x := by
  have hLhs : (f2LayoutOfSwizzle B M S).evalNat x =
      (x % 2 ^ M) ^^^
      (((x / 2 ^ M) % 2 ^ S) * 2 ^ M) ^^^
      (((x / (2 ^ M * 2 ^ S)) % 2 ^ B) * 2 ^ (M + S) ^^^
       ((x / (2 ^ M * 2 ^ S)) % 2 ^ B) * 2 ^ M) := by
    simp only [f2LayoutOfSwizzle, F2Layout.evalNat, F2Layout.evalCoord,
               HTuple.idx2crd, HTuple.idx2crdList, HTuple.size,
               htupleNatToF2, htupleNatToF2List,
               innerProductF2, innerProductF2List,
               F2.add_zero, F2.add_val, F2.mul_val,
               clmul_one_right, clmul_pow2_right, clmul_xor_right, Nat.div_div_eq_div_mul]
    simp [Nat.xor_assoc]
  rw [hLhs]
  unfold Swizzle.applyNat Swizzle.yyyMskNat Swizzle.yShift Swizzle.shiftrNat
  have hSge : (0 : Int) ≤ Int.ofNat S := Int.natCast_nonneg S
  have hToNat : (Int.ofNat S).toNat = S := rfl
  simp only [hSge, ↓reduceIte, hToNat]
  apply Nat.eq_of_testBit_eq
  intro i
  have hmulPow : 2 ^ M * 2 ^ S = 2 ^ (M + S) := (Nat.pow_add 2 M S).symm
  have hmod2 : (x / 2 ^ (M + S)) % 2 ^ B = x / 2 ^ (M + S) := by
    apply Nat.mod_eq_of_lt
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos (M + S))]
    rw [← Nat.pow_add, Nat.add_comm B (M + S)]
    exact hx
  rw [hmulPow, hmod2]
  have hbm : (1 <<< B) - 1 = 2 ^ B - 1 := by simp [Nat.shiftLeft_eq]
  rw [hbm]
  have hsh0 : ∀ a k, a * 2 ^ k = a <<< k := fun a k => by simp [Nat.shiftLeft_eq]
  have hdiv : ∀ a k, a / 2 ^ k = a >>> k := fun a k => by simp [Nat.shiftRight_eq_div_pow]
  rw [hsh0, hsh0, hsh0, hdiv, hdiv]
  simp only [Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_shiftRight,
             Nat.testBit_mod_two_pow, Nat.testBit_and]
  by_cases hiM : i < M
  · have hnotM : ¬ M ≤ i := by omega
    have hnotMS : ¬ M + S ≤ i := by omega
    have hnotS : ¬ M + S ≤ S + i := by omega
    simp [hiM, hnotM, hnotMS, hnotS]
  · have hgeM : M ≤ i := by omega
    by_cases hiMB : i < M + B
    · have hiMS : i - M < S := by omega
      have hnotMS : ¬ M + S ≤ i := by omega
      have hgeMS_shift : M + S ≤ S + i := by omega
      have hsub1 : S + i - (M + S) = i - M := by omega
      have hltB : i - M < B := by omega
      have hadd1 : M + (i - M) = i := by omega
      have hadd2 : M + S + (i - M) = S + i := by omega
      have hmask : (2 ^ B - 1).testBit (i - M) = true := by
        rw [Nat.testBit_two_pow_sub_one]; exact decide_eq_true hltB
      simp [hiM, hgeM, hiMS, hnotMS, hgeMS_shift, hsub1, hadd1, hadd2, hmask]
    · by_cases hiMS : i < M + S
      · have hltS : i - M < S := by omega
        have hnotMS : ¬ M + S ≤ i := by omega
        have hgeMS_shift : M + S ≤ S + i := by omega
        have hsub1 : S + i - (M + S) = i - M := by omega
        have hnotB : ¬ i - M < B := by omega
        have hadd1 : M + (i - M) = i := by omega
        have hadd2 : M + S + (i - M) = S + i := by omega
        have hhi_x : x.testBit (S + i) = false := by
          have : M + S + B ≤ S + i := by omega
          exact nat_testBit_eq_false_of_lt_two_pow hx this
        have hmask : (2 ^ B - 1).testBit (i - M) = false := by
          rw [Nat.testBit_two_pow_sub_one]; exact decide_eq_false hnotB
        simp [hiM, hgeM, hltS, hnotMS, hgeMS_shift, hsub1, hadd1, hadd2, hhi_x, hmask]
      · have hgeMS : M + S ≤ i := by omega
        have hnotS : ¬ i - M < S := by omega
        have hgeMS_shift : M + S ≤ S + i := by omega
        have hsub1 : S + i - (M + S) = i - M := by omega
        have hnotB : ¬ i - M < B := by omega
        have hadd1 : M + S + (i - (M + S)) = i := by omega
        have hadd2 : M + S + (i - M) = S + i := by omega
        have hhi_x : x.testBit (S + i) = false := by
          have : M + S + B ≤ S + i := by omega
          exact nat_testBit_eq_false_of_lt_two_pow hx this
        have hmask : (2 ^ B - 1).testBit (i - M) = false := by
          rw [Nat.testBit_two_pow_sub_one]; exact decide_eq_false hnotB
        simp [hiM, hgeM, hgeMS, hnotS, hgeMS_shift, hsub1, hadd1, hadd2, hhi_x, hmask]

/-! ### 7. Concrete Hardware `F2Layout` Corollaries & Bank-Conflict Verification -/

/-- SM90 Hopper `SW128` (`Swizzle<3,4,3>`) expressed purely as an `F2Layout`
    `(16, 8, 8) : (F2(1), F2(16), F2(144))` (`144 = 128 ⊕ 16`). -/
def f2_sm90_SW128 : F2Layout := f2LayoutOfSwizzle 3 4 3

/-- SM100 Blackwell `SW128_32B` (`Swizzle<2,5,2>`) expressed purely as an `F2Layout`
    `(32, 4, 4) : (F2(1), F2(32), F2(160))` (`160 = 128 ⊕ 32`). -/
def f2_sm100_SW128_32B : F2Layout := f2LayoutOfSwizzle 2 5 2

/-- CuTe Whitepaper Figure 6 ("Binary Swizzle", `NVlabs/CuTe/docs/06_swizzle.md`):
    `Layout((4, (4, 3)), (F2(1), (F2(5), F2(16))))`. -/
def f2_whitepaper_fig6 : F2Layout :=
  { shape  := .tuple [.atom 4, .tuple [.atom 4, .atom 3]]
    stride := .tuple [.atom ⟨1⟩, .tuple [.atom ⟨5⟩, .atom ⟨16⟩]] }

/-- `NVlabs/CuTe` `test_swizzle.py` involution layout: `Layout((8, 8), (F2(1), F2(9)))`. -/
def f2_involution_8x8 : F2Layout :=
  { shape  := .tuple [.atom 8, .atom 8]
    stride := .tuple [.atom ⟨1⟩, .atom ⟨9⟩] }

/-- Exact equivalence of `f2_sm90_SW128` and `HardwareAtoms.sm90Sw128Bytes` on all 1024 byte offsets. -/
theorem f2_sm90_SW128_equiv (x : Nat) (hx : x < 1024) :
    f2_sm90_SW128.evalNat x = HardwareAtoms.sm90Sw128Bytes.applyNat x :=
  swizzle_eq_f2Layout 3 4 3 (by decide) x hx

/-- Exact equivalence of `f2_sm100_SW128_32B` and `HardwareAtoms.sm100Sw128_32BBytes` on all 512 byte offsets. -/
theorem f2_sm100_SW128_32B_equiv (x : Nat) (hx : x < 512) :
    f2_sm100_SW128_32B.evalNat x = HardwareAtoms.sm100Sw128_32BBytes.applyNat x :=
  swizzle_eq_f2Layout 2 5 2 (by decide) x hx

/-- `Layout((8, 8), (F2(1), F2(9)))` is an involution over all 64 indices (`L(L(i)) = i`). -/
theorem f2_involution_8x8_involutive :
    ∀ i : Fin 64, f2_involution_8x8.evalNat (f2_involution_8x8.evalNat i.val) = i.val := by
  decide

/-- Carrying shape `(3, 3, 3)` is rejected by `idx2crdF2` (`none`), matching `NVlabs/CuTe`. -/
theorem carryFreeShape_3_3_3_rejected :
    idx2crdF2 ⟨4⟩ (.tuple [.atom 3, .atom 3, .atom 3]) = none := by
  decide

/-- Carry-free non-power-of-two shape `(3, 4, 3)` round-trips `crd2idxF2 (idx2crdF2 i S) = i`. -/
theorem idx2crdF2_roundtrip_3_4_3 :
    (List.finRange 36).all (fun i =>
      match idx2crdF2 ⟨i.val⟩ (.tuple [.atom 3, .atom 4, .atom 3]) with
      | some c => crd2idxF2 c (.tuple [.atom 3, .atom 4, .atom 3]) == ⟨i.val⟩
      | none => false) = true := by
  decide

/-- Direct bank-conflict-free proof on SM90 `SW128` expressed purely as an `F2Layout`
    under `ldmatrix_x4` (16B warp column access across all 8 column indices)! -/
theorem f2_sm90_SW128_ldmatrix_x4_bcf (col : Fin 8) :
    Hardware.BankConflictFree .ldmatrix_x4
      (fun l => f2_sm90_SW128.evalNat ((l.val % 8) * 128 + col.val * 16)) := by
  have heq : (fun l : Fin 32 => f2_sm90_SW128.evalNat ((l.val % 8) * 128 + col.val * 16)) =
      (fun l : Fin 32 => HardwareAtoms.sm90Sw128Bytes.applyNat ((l.val % 8) * 128 + col.val * 16)) := by
    funext l
    exact f2_sm90_SW128_equiv _ (by omega)
  rw [heq]
  clear heq
  prove_bank_conflict_free

/-- Direct bank-conflict-free proof on SM100 `SW128_32B` expressed purely as an `F2Layout`
    under `b128` across all 4 32B-atom column groups! -/
theorem f2_sm100_SW128_32B_b128_bcf (col : Fin 4) :
    Hardware.BankConflictFree .b128
      (fun l => f2_sm100_SW128_32B.evalNat (((l.val % 8) / 2) * 128 + col.val * 32 + (l.val % 2) * 16)) := by
  have heq : (fun l : Fin 32 =>
      f2_sm100_SW128_32B.evalNat (((l.val % 8) / 2) * 128 + col.val * 32 + (l.val % 2) * 16)) =
      (fun l : Fin 32 => HardwareAtoms.sm100Sw128_32BBytes.applyNat
        (((l.val % 8) / 2) * 128 + col.val * 32 + (l.val % 2) * 16)) := by
    funext l
    exact f2_sm100_SW128_32B_equiv _ (by omega)
  rw [heq]
  clear heq
  prove_bank_conflict_free

/-- CuTe Whitepaper Figure 6 (`Layout((4, (4, 3)), (F2(1), (F2(5), F2(16))))`) is 100%
    bank-conflict-free for 32-bit word (`b32`) warp accesses over its first 32 elements! -/
theorem f2_whitepaper_fig6_b32_bcf :
    Hardware.BankConflictFree .b32
      (fun l => f2_whitepaper_fig6.evalNat l.val * 4) := by
  prove_bank_conflict_free

end TileCert
