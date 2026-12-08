/-
  TileCert.Isa.Soundness
  ======================
  End-to-end mechanized soundness theory from parsed NVPTX (`PtxInstr`) and AMDGPU
  CDNA3/CDNA4 (`AmdInstr`) ASTs through uniform-base-shifted abstract interpretation and
  GCD-reduced affine-loop periodicity directly to `MaskedBankConflictFree` and
  `MaskedAmdLdsConflictFree` / `MaskedAmdDualLdsConflictFree`, plus string-free indexed
  certificate ASTs (`PtxCertInstr`, `AmdCertInstr`) for fast kernel `by decide` proof
  certificates (`--emit-cert`).

  Design highlights (zero `sorry`, zero `admit`, zero custom `axiom`, zero `native_decide`):
  1. Exact bank-congruence & uniform-shift invariance:
     - Formal counterexample (`naive_mod128_congruence_unsound`) proving why naive lane-wise
       `a l % 128 = b l % 128` is UNSOUND for `MaskedBankConflictFree` (it confuses distinct
       32-bit words with hardware word-level broadcasts).
     - Exact lane-uniform shift invariance (`maskedBankConflictFree_add_aligned128` for 128B
       NVIDIA SMEM; `maskedAmdLdsConflictFree_add_const_mul_256` and
       `maskedAmdDualLdsConflictFree_add_const_mul_256` for 256B AMD CDNA3+CDNA4 LDS).
     - Exact `UInt32` bitwise commutation under `2^k`-aligned base shifts
       (`uint32_and_add_aligned`, `uint32_xor_add_aligned`, `uint32_or_add_aligned`).
  2. Concrete + uniform-base-shifted abstract interpreters:
     - `AbsPtxState`, `stepAbsPtxInstr`, `stepAbsPtxInstr_sound`, `checkPtxAstBcf_sound`.
     - `AbsAmdState`, `stepAbsAmdInstr`, `stepAbsAmdInstr_sound`, `checkAmdAstBcf_sound`.
  3. Sharp GCD-reduced affine-loop lifting (`∀ k : Nat`):
     - Period `128 / Nat.gcd 128 stride` for NVIDIA SMEM (`checkPtxAffineLoopAstBcf_sound`).
     - Period `256 / Nat.gcd 256 stride` for AMD CDNA3+CDNA4 LDS (`checkAmdAffineLoopAstBcf_sound`).
  4. String-free indexed certificate ASTs (`PtxCertInstr`, `AmdCertInstr`):
     - Zero `String` comparisons inside Lean's kernel (`by decide`), paired with faithful
       translation theorems directly into `AllPtxSitesBcf` / `AllSlicedSitesBcf`
       (`ptx_ast_cert_theorem`, `amd_ast_cert_theorem`).
-/

import TileCert.Isa.PtxIsa
import TileCert.Isa.AmdIsa

namespace TileCert.Isa

open TileCert.Hardware

/-! ### 1. Bitwise, `UInt32`, and Exact Bank-Congruence Foundations -/

private theorem nat_testBit_false_of_lt {n i : Nat} (h : n < 2 ^ i) : n.testBit i = false := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.div_eq_of_lt h]
  decide

private theorem nat_testBit_add_pow2_aligned (base a k i : Nat)
    (halign : base % 2 ^ k = 0) (ha : a < 2 ^ k) :
    (base + a).testBit i = if i < k then a.testBit i else base.testBit i := by
  obtain ⟨q, rfl⟩ : ∃ q, base = q * 2 ^ k := ⟨base / 2 ^ k, by
    have := Nat.div_add_mod base (2 ^ k)
    rw [halign, Nat.add_zero, Nat.mul_comm] at this
    exact this.symm⟩
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq,
      Nat.testBit_eq_decide_div_mod_eq]
  by_cases hi : i < k
  · simp only [hi, ↓reduceIte]
    obtain ⟨d, rfl⟩ : ∃ d, k = i + 1 + d := ⟨k - i - 1, by omega⟩
    have hpow : 2 ^ (i + 1 + d) = (2 * 2 ^ d) * 2 ^ i := by
      rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
      ac_rfl
    have hdiv : (q * 2 ^ (i + 1 + d) + a) / 2 ^ i = q * (2 * 2 ^ d) + a / 2 ^ i := by
      rw [hpow, ← Nat.mul_assoc, Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos i),
          Nat.add_comm]
    have heven : (q * (2 * 2 ^ d)) % 2 = 0 := by
      have : q * (2 * 2 ^ d) = 2 * (q * 2 ^ d) := by ac_rfl
      rw [this]
      omega
    rw [hdiv]
    congr 2
    omega
  · simp only [hi, ↓reduceIte]
    obtain ⟨d, rfl⟩ : ∃ d, i = k + d := ⟨i - k, by omega⟩
    have hdiv1 : (q * 2 ^ k + a) / 2 ^ k = q := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos k), Nat.div_eq_of_lt ha,
          Nat.zero_add]
    have hdiv2 : (q * 2 ^ k) / 2 ^ k = q := Nat.mul_div_cancel q (Nat.two_pow_pos k)
    rw [Nat.pow_add, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul, hdiv1, hdiv2]

private theorem nat_xor_lt_pow2 {a b k : Nat} (ha : a < 2 ^ k) (hb : b < 2 ^ k) :
    (a ^^^ b) < 2 ^ k := by
  have heq : (a ^^^ b) = (a ^^^ b) % 2 ^ k := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow]
    by_cases hi : i < k
    · simp [hi]
    · have hle : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
      have ha' : a.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le ha hle)
      have hb' : b.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le hb hle)
      simp [hi, Nat.testBit_xor, ha', hb']
  rw [heq]
  exact Nat.mod_lt _ (Nat.two_pow_pos k)

private theorem nat_or_lt_pow2 {a b k : Nat} (ha : a < 2 ^ k) (hb : b < 2 ^ k) :
    (a ||| b) < 2 ^ k := by
  have heq : (a ||| b) = (a ||| b) % 2 ^ k := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow]
    by_cases hi : i < k
    · simp [hi]
    · have hle : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
      have ha' : a.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le ha hle)
      have hb' : b.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le hb hle)
      simp [hi, Nat.testBit_or, ha', hb']
  rw [heq]
  exact Nat.mod_lt _ (Nat.two_pow_pos k)

private theorem pow2_dvd_pow2 {k m : Nat} (h : k ≤ m) : 2 ^ k ∣ 2 ^ m := by
  have hpow : 2 ^ m = 2 ^ k * 2 ^ (m - k) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  rw [hpow]
  exact Nat.dvd_mul_right (2 ^ k) (2 ^ (m - k))

private theorem nat_mod_mod_of_dvd (x a b : Nat) (h : b ∣ a) : (x % a) % b = x % b := by
  rcases h with ⟨c, rfl⟩
  have hdiv := Nat.div_add_mod x (b * c)
  have h1 : x = x % (b * c) + b * (c * (x / (b * c))) := by
    calc x = b * c * (x / (b * c)) + x % (b * c) := hdiv.symm
      _ = x % (b * c) + b * c * (x / (b * c)) := Nat.add_comm _ _
      _ = x % (b * c) + b * (c * (x / (b * c))) := by rw [Nat.mul_assoc]
  calc x % (b * c) % b
      = (x % (b * c) + b * (c * (x / (b * c)))) % b := (Nat.add_mul_mod_self_left _ _ _).symm
    _ = x % b := by rw [← h1]

private theorem aligned_add_lt_2pow32 {base a k : Nat}
    (hbase : base < 2 ^ 32) (halign : base % 2 ^ k = 0) (hk : k ≤ 32) (ha : a < 2 ^ k) :
    base + a < 2 ^ 32 := by
  obtain ⟨q, hq⟩ : ∃ q, base = 2 ^ k * q := Nat.dvd_of_mod_eq_zero halign
  obtain ⟨m, hm⟩ : ∃ m, 2 ^ 32 = 2 ^ k * m := pow2_dvd_pow2 hk
  have hqlt : q < m := by
    by_cases hlt : q < m
    · exact hlt
    · have h1 : m ≤ q := Nat.le_of_not_lt hlt
      have h2 : 2 ^ k * m ≤ 2 ^ k * q := Nat.mul_le_mul_left (2 ^ k) h1
      omega
  have hq1 : 2 ^ k * (q + 1) ≤ 2 ^ k * m := Nat.mul_le_mul_left (2 ^ k) hqlt
  rw [Nat.mul_add, Nat.mul_one] at hq1
  omega

private theorem mod_pow2_of_ge {x lo hi : Nat} (hle : lo ≤ hi) (h : x % 2 ^ hi = 0) :
    x % 2 ^ lo = 0 :=
  Nat.mod_eq_zero_of_dvd (Nat.dvd_trans (pow2_dvd_pow2 hle) (Nat.dvd_of_mod_eq_zero h))

private theorem uint32_add_assoc (a b c : UInt32) : (a + b) + c = a + (b + c) := by
  apply UInt32.toNat.inj
  simp only [UInt32.toNat_add]
  omega

private theorem uint32_add_comm (a b : UInt32) : a + b = b + a := by
  apply UInt32.toNat.inj
  simp only [UInt32.toNat_add]
  omega

private theorem uint32_add_sub_comm (a b c : UInt32) : (a + c) - b = (a - b) + c := by
  apply UInt32.toNat.inj
  have ha : a.toNat < 2 ^ 32 := a.toNat_lt_size
  have hb : b.toNat < 2 ^ 32 := b.toNat_lt_size
  have hc : c.toNat < 2 ^ 32 := c.toNat_lt_size
  rw [UInt32.toNat_sub, UInt32.toNat_add, UInt32.toNat_add, UInt32.toNat_sub]
  omega

private theorem uint32_add_sub_add_right (a b c : UInt32) : (a + c) - (b + c) = a - b := by
  apply UInt32.toNat.inj
  have ha : a.toNat < 2 ^ 32 := a.toNat_lt_size
  have hb : b.toNat < 2 ^ 32 := b.toNat_lt_size
  have hc : c.toNat < 2 ^ 32 := c.toNat_lt_size
  rw [UInt32.toNat_sub, UInt32.toNat_add, UInt32.toNat_add, UInt32.toNat_sub]
  omega

private theorem uint32_and_comm (a b : UInt32) : a &&& b = b &&& a := by
  apply UInt32.toNat.inj
  rw [UInt32.toNat_and, UInt32.toNat_and]
  apply Nat.eq_of_testBit_eq
  intro i; rw [Nat.testBit_and, Nat.testBit_and, Bool.and_comm]

private theorem uint32_xor_comm (a b : UInt32) : a ^^^ b = b ^^^ a := by
  apply UInt32.toNat.inj
  rw [UInt32.toNat_xor, UInt32.toNat_xor]
  apply Nat.eq_of_testBit_eq
  intro i; rw [Nat.testBit_xor, Nat.testBit_xor, Bool.xor_comm]

private theorem uint32_or_comm (a b : UInt32) : a ||| b = b ||| a := by
  apply UInt32.toNat.inj
  rw [UInt32.toNat_or, UInt32.toNat_or]
  apply Nat.eq_of_testBit_eq
  intro i; rw [Nat.testBit_or, Nat.testBit_or, Bool.or_comm]

/-- Masking a `2^k`-aligned base-shifted `UInt32` by any mask `< 2^k` drops the base shift
    completely (`(a + base) &&& m = a &&& m`). -/
theorem uint32_and_add_aligned (a m base : UInt32) (k : Nat)
    (hk : k ≤ 32) (halign : base.toNat % 2 ^ k = 0)
    (hm : m.toNat < 2 ^ k) :
    (a + base) &&& m = a &&& m := by
  apply UInt32.toNat.inj
  rw [UInt32.toNat_and, UInt32.toNat_and, UInt32.toNat_add]
  have hmod : ((a.toNat + base.toNat) % 2 ^ 32) % 2 ^ k = a.toNat % 2 ^ k := by
    rw [nat_mod_mod_of_dvd _ _ _ (pow2_dvd_pow2 hk), Nat.add_mod, halign, Nat.add_zero, Nat.mod_mod]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and, Nat.testBit_and]
  by_cases hi : i < k
  · have h1 : (((a.toNat + base.toNat) % 2 ^ 32) % 2 ^ k).testBit i =
              ((a.toNat + base.toNat) % 2 ^ 32).testBit i := by
      rw [Nat.testBit_mod_two_pow]; simp [hi]
    have h2 : (a.toNat % 2 ^ k).testBit i = a.toNat.testBit i := by
      rw [Nat.testBit_mod_two_pow]; simp [hi]
    rw [← h1, hmod, h2]
  · have hle : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    have hm0 : m.toNat.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le hm hle)
    simp [hm0]

/-- XORing a `2^k`-aligned base-shifted `UInt32` (with low offset `< 2^k`) with a swizzle mask
    `< 2^k` commutes cleanly with the base shift (`(a + base) ^^^ b = (a ^^^ b) + base`). -/
theorem uint32_xor_add_aligned (a b base : UInt32) (k : Nat)
    (hk : k ≤ 32) (halign : base.toNat % 2 ^ k = 0)
    (ha : a.toNat < 2 ^ k) (hb : b.toNat < 2 ^ k) :
    (a + base) ^^^ b = (a ^^^ b) + base := by
  apply UInt32.toNat.inj
  have hbaseLt : base.toNat < 2 ^ 32 := base.toBitVec.isLt
  have haddA : a.toNat + base.toNat < 2 ^ 32 := by
    have := aligned_add_lt_2pow32 hbaseLt halign hk ha; omega
  have hxorLt : (a.toNat ^^^ b.toNat) < 2 ^ k := nat_xor_lt_pow2 ha hb
  have haddX : (a.toNat ^^^ b.toNat) + base.toNat < 2 ^ 32 := by
    have := aligned_add_lt_2pow32 hbaseLt halign hk hxorLt; omega
  rw [UInt32.toNat_xor, UInt32.toNat_add, UInt32.toNat_add, UInt32.toNat_xor,
      Nat.mod_eq_of_lt haddA, Nat.mod_eq_of_lt haddX,
      Nat.add_comm a.toNat base.toNat, Nat.add_comm (a.toNat ^^^ b.toNat) base.toNat]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, nat_testBit_add_pow2_aligned base.toNat a.toNat k i halign ha,
      nat_testBit_add_pow2_aligned base.toNat (a.toNat ^^^ b.toNat) k i halign hxorLt]
  by_cases hi : i < k
  · simp [hi, Nat.testBit_xor]
  · have hle : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    have hb0 : b.toNat.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le hb hle)
    simp [hi, hb0]

/-- Bitwise OR with a low operand `< 2^k` commutes with a `2^k`-aligned base shift when the
    low offset is also `< 2^k` (`(a + base) ||| b = (a ||| b) + base`). -/
theorem uint32_or_add_aligned (a b base : UInt32) (k : Nat)
    (hk : k ≤ 32) (halign : base.toNat % 2 ^ k = 0)
    (ha : a.toNat < 2 ^ k) (hb : b.toNat < 2 ^ k) :
    (a + base) ||| b = (a ||| b) + base := by
  apply UInt32.toNat.inj
  have hbaseLt : base.toNat < 2 ^ 32 := base.toBitVec.isLt
  have haddA : a.toNat + base.toNat < 2 ^ 32 := by
    have := aligned_add_lt_2pow32 hbaseLt halign hk ha; omega
  have horLt : (a.toNat ||| b.toNat) < 2 ^ k := nat_or_lt_pow2 ha hb
  have haddO : (a.toNat ||| b.toNat) + base.toNat < 2 ^ 32 := by
    have := aligned_add_lt_2pow32 hbaseLt halign hk horLt; omega
  rw [UInt32.toNat_or, UInt32.toNat_add, UInt32.toNat_add, UInt32.toNat_or,
      Nat.mod_eq_of_lt haddA, Nat.mod_eq_of_lt haddO,
      Nat.add_comm a.toNat base.toNat, Nat.add_comm (a.toNat ||| b.toNat) base.toNat]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, nat_testBit_add_pow2_aligned base.toNat a.toNat k i halign ha,
      nat_testBit_add_pow2_aligned base.toNat (a.toNat ||| b.toNat) k i halign horLt]
  by_cases hi : i < k
  · simp [hi, Nat.testBit_or]
  · have hle : 2 ^ k ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    have hb0 : b.toNat.testBit i = false := nat_testBit_false_of_lt (Nat.lt_of_lt_of_le hb hle)
    simp [hi, hb0]

/-! #### Exact Bank-Congruence vs. Naive Modulo-128 Counterexample -/

/-- **Counterexample to Naive `mod 128` Bank Congruence:**
    Per-lane congruence `∀ l, a l % 128 = b l % 128` does NOT preserve `MaskedBankConflictFree`,
    because hardware word-level broadcasts compare exact 32-bit word addresses (`addr / 4`),
    not addresses modulo 128. Here `b l = 0` is a conflict-free 32-lane broadcast, whereas
    `a = [0, 128, 128, ...]` has a 2-way conflict on bank 0 (word 0 vs. word 32).
    Sound modular lifting therefore requires a **lane-uniform** multiple of 128B (NVIDIA) or
    256B (AMD CDNA3+CDNA4). -/
theorem naive_mod128_congruence_unsound :
    ∃ (a b : Fin 32 → Nat),
      (∀ l, a l % 128 = b l % 128) ∧
      MaskedBankConflictFree .load .b32 fullWarpMask32 b ∧
      ¬ MaskedBankConflictFree .load .b32 fullWarpMask32 a := by
  refine ⟨fun l => if l.val == 0 then 0 else 128, fun _ => 0, ?_, ?_, ?_⟩
  · intro l
    by_cases h0 : l.val = 0
    · simp [h0]
    · simp [h0]
  · exact (checkMaskedBankConflictFree_eq_true_iff .load .b32 fullWarpMask32 _).mp (by decide)
  · intro h
    have hc := (checkMaskedBankConflictFree_eq_true_iff .load .b32 fullWarpMask32 _).mpr h
    exact absurd hc (by decide)

/-- Lane-uniform 128B-aligned shift invariance for NVIDIA SMEM (`MaskedBankConflictFree`). -/
theorem maskedBankConflictFree_add_aligned128 (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (addr : Fin 32 → Nat) (baseOff : Nat)
    (halign : baseOff % 128 = 0) :
    MaskedBankConflictFree kind w mask (fun l => addr l + baseOff) ↔
      MaskedBankConflictFree kind w mask addr := by
  have hbase : baseOff = 128 * (baseOff / 128) := by omega
  have hfun : (fun l => addr l + baseOff) = (fun l => addr l + 128 * (baseOff / 128)) := by
    funext l; omega
  rw [hfun]
  exact maskedBankConflictFree_add_const_mul_128 kind w mask addr (baseOff / 128)

/-- 32-bit wrapped 128B-aligned shift invariance under non-overflow (`addr l + shift < 2^32`). -/
theorem maskedBankConflictFree_add_mod32_aligned128 (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (addr : Fin 32 → Nat) (shift : Nat)
    (halign : shift % 128 = 0)
    (hnowrap : ∀ l, addr l + shift < 2 ^ 32) :
    MaskedBankConflictFree kind w mask (fun l => (addr l + shift) % 2 ^ 32) ↔
      MaskedBankConflictFree kind w mask addr := by
  have hfun : (fun l => (addr l + shift) % 2 ^ 32) = (fun l => addr l + shift) := by
    funext l; exact Nat.mod_eq_of_lt (hnowrap l)
  rw [hfun]
  exact maskedBankConflictFree_add_aligned128 kind w mask addr shift halign

/-- Unconditional 32-bit wrap-safe 128B-aligned shift invariance for single-word widths
    (`b8`, `b16`, `b32`, where `w.wordsPerLane = 1`). -/
theorem maskedBankConflictFree_add_mod32_singleWord (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (addr : Fin 32 → Nat) (shift : Nat)
    (hw : w.wordsPerLane = 1)
    (halign : shift % 128 = 0)
    (hlt : ∀ l, addr l < 2 ^ 32) :
    MaskedBankConflictFree kind w mask (fun l => (addr l + shift) % 2 ^ 32) ↔
      MaskedBankConflictFree kind w mask addr := by
  have hbank : ∀ a, bankOf ((a + shift) % 2 ^ 32) 0 = bankOf a 0 := by
    intro a
    unfold bankOf wordAddr numBanks bankWidthBytes
    omega
  have hword : ∀ a1 a2, a1 < 2 ^ 32 → a2 < 2 ^ 32 →
      (wordAddr ((a1 + shift) % 2 ^ 32) 0 = wordAddr ((a2 + shift) % 2 ^ 32) 0 ↔
       wordAddr a1 0 = wordAddr a2 0) := by
    intro a1 a2 h1 h2
    unfold wordAddr bankWidthBytes
    omega
  cases kind with
  | load | store =>
      constructor
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        have hj1 : j1.val = 0 := by have := j1.isLt; omega
        have hj2 : j2.val = 0 := by have := j2.isLt; omega
        rw [hj1, hj2] at hb ⊢
        have hb' : bankOf ((addr (w.phaseLane p k1) + shift) % 2 ^ 32) 0 =
                   bankOf ((addr (w.phaseLane p k2) + shift) % 2 ^ 32) 0 := by
          rw [hbank, hbank]; exact hb
        have hw' := h p k1 k2 j1 j2 ha1 ha2 (by simpa [hj1, hj2] using hb')
        rw [hj1, hj2] at hw'
        exact (hword _ _ (hlt _) (hlt _)).mp hw'
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        have hj1 : j1.val = 0 := by have := j1.isLt; omega
        have hj2 : j2.val = 0 := by have := j2.isLt; omega
        rw [hj1, hj2] at hb ⊢
        rw [hbank, hbank] at hb
        have hw' := h p k1 k2 j1 j2 ha1 ha2 (by simpa [hj1, hj2] using hb)
        rw [hj1, hj2] at hw'
        exact (hword _ _ (hlt _) (hlt _)).mpr hw'
  | atomic =>
      constructor
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        have hj1 : j1.val = 0 := by have := j1.isLt; omega
        have hj2 : j2.val = 0 := by have := j2.isLt; omega
        rw [hj1, hj2] at hb
        have hb' : bankOf ((addr (w.phaseLane p k1) + shift) % 2 ^ 32) 0 =
                   bankOf ((addr (w.phaseLane p k2) + shift) % 2 ^ 32) 0 := by
          rw [hbank, hbank]; exact hb
        exact h p k1 k2 j1 j2 ha1 ha2 (by simpa [hj1, hj2] using hb')
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        have hj1 : j1.val = 0 := by have := j1.isLt; omega
        have hj2 : j2.val = 0 := by have := j2.isLt; omega
        rw [hj1, hj2] at hb
        rw [hbank, hbank] at hb
        exact h p k1 k2 j1 j2 ha1 ha2 (by simpa [hj1, hj2] using hb)

theorem ptxSiteAddrFn_add_shift (v : LaneVec32) (base : UInt32) (off : Int) (l : Fin 32) :
    ptxSiteAddrFn (fun i => v i + base) off l = (ptxSiteAddrFn v off l + base.toNat) % 2 ^ 32 := by
  unfold ptxSiteAddrFn
  dsimp only
  rw [UInt32.toNat_add]
  generalize (off % (0x100000000 : Int)).toNat = offU
  omega

theorem maskedBankConflictFree_ptxSite_shifted (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (v : LaneVec32) (off : Int) (base : UInt32)
    (halign : base.toNat % 128 = 0)
    (hbase : base.toNat < 2 ^ 31)
    (hsite : ∀ l, ptxSiteAddrFn v off l < 2 ^ 31) :
    MaskedBankConflictFree kind w mask (ptxSiteAddrFn (fun l => v l + base) off) ↔
      MaskedBankConflictFree kind w mask (ptxSiteAddrFn v off) := by
  have hfun : ptxSiteAddrFn (fun l => v l + base) off =
      fun l => (ptxSiteAddrFn v off l + base.toNat) % 2 ^ 32 := by
    funext l; exact ptxSiteAddrFn_add_shift v base off l
  rw [hfun]
  exact maskedBankConflictFree_add_mod32_aligned128 kind w mask (ptxSiteAddrFn v off) base.toNat
    halign (fun l => by have := hsite l; omega)

/-! #### AMD CDNA3 + CDNA4 Unified 256B Shift & Dual-Offset Invariance -/

/-- Unified 256B shift invariance for AMD LDS (`MaskedAmdLdsConflictFree`):
    adding any lane-uniform multiple of 256 bytes preserves bank-conflict-freedom on BOTH
    CDNA3 (32 banks × 4B = 128B cycle, dividing 256B) AND CDNA4 (64 banks × 4B = 256B cycle)
    for every `AmdLdsWidth` (`b8`..`b128`). -/
theorem maskedAmdLdsConflictFree_add_const_mul_256 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (c : Nat) :
    MaskedAmdLdsConflictFree arch kind w mask (fun l => addr l + 256 * c) ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  cases arch with
  | cdna3 =>
      have hfun : (fun l => addr l + 256 * c) =
          (fun l => addr l + AmdGpuArch.cdna3.bankCycleBytes * (2 * c)) := by
        funext l
        dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks]
        omega
      rw [hfun]
      exact maskedAmdLdsConflictFree_add_const_mul_cycle .cdna3 kind w mask addr (2 * c)
  | cdna4 =>
      have hfun : (fun l => addr l + 256 * c) =
          (fun l => addr l + AmdGpuArch.cdna4.bankCycleBytes * c) := by
        funext l
        dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks]
      rw [hfun]
      exact maskedAmdLdsConflictFree_add_const_mul_cycle .cdna4 kind w mask addr c

theorem maskedAmdLdsConflictFree_add_aligned256 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (baseOff : Nat)
    (halign : baseOff % 256 = 0) :
    MaskedAmdLdsConflictFree arch kind w mask (fun l => addr l + baseOff) ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  have hfun : (fun l => addr l + baseOff) = (fun l => addr l + 256 * (baseOff / 256)) := by
    funext l; omega
  rw [hfun]
  exact maskedAmdLdsConflictFree_add_const_mul_256 arch kind w mask addr (baseOff / 256)

/-- Mask monotonicity for dual-offset AMDGPU `ds_read2*`/`ds_write2*`. -/
theorem maskedAmdDualLdsConflictFree_mono (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (m1 m2 : Nat) (addr0 addr1 : Fin 64 → Nat)
    (hsub : ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true)
    (h : MaskedAmdDualLdsConflictFree arch kind w m2 addr0 addr1) :
    MaskedAmdDualLdsConflictFree arch kind w m1 addr0 addr1 := by
  have hjoint :
      (∀ p : Fin (w.dualWidth.numPhases arch),
        MaskedAmdDualPhaseConflictFree arch kind w m2 addr0 addr1 p) →
      ∀ p : Fin (w.dualWidth.numPhases arch),
        MaskedAmdDualPhaseConflictFree arch kind w m1 addr0 addr1 p := by
    intro hj p
    have hp := hj p
    unfold MaskedAmdDualPhaseConflictFree at hp ⊢
    by_cases hbc : w.dualWidth.baselineCycles arch = 1
    · simp only [hbc, ite_true] at hp ⊢
      intro k1 k2 s1 s2 j1 j2 ha1 ha2 hb
      exact hp k1 k2 s1 s2 j1 j2 (hsub _ ha1) (hsub _ ha2) hb
    · simp only [hbc, ite_false] at hp ⊢
      intro k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
      exact hp k1 k2 k3 s1 s2 s3 j1 j2 j3 (hsub _ ha1) (hsub _ ha2) (hsub _ ha3) hb12 hb23
  cases arch <;> cases w <;>
    unfold MaskedAmdDualLdsConflictFree at h ⊢
  all_goals first
    | exact ⟨maskedAmdLdsConflictFree_mono .cdna4 kind _ m1 m2 addr0 hsub h.1,
             maskedAmdLdsConflictFree_mono .cdna4 kind _ m1 m2 addr1 hsub h.2⟩
    | exact hjoint h

/-- Empty `EXEC` (`mask = 0`) is always conflict-free for dual-offset `ds_read2*`/`ds_write2*`. -/
theorem maskedAmdDualLdsConflictFree_empty (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (addr0 addr1 : Fin 64 → Nat) :
    MaskedAmdDualLdsConflictFree arch kind w 0 addr0 addr1 := by
  have hjoint : ∀ p : Fin (w.dualWidth.numPhases arch),
      MaskedAmdDualPhaseConflictFree arch kind w 0 addr0 addr1 p := by
    intro p
    unfold MaskedAmdDualPhaseConflictFree
    split
    · intro k1 _ _ _ _ _ ha1; simp [laneActive64] at ha1
    · intro k1 _ _ _ _ _ _ _ _ ha1; simp [laneActive64] at ha1
  cases arch <;> cases w <;> unfold MaskedAmdDualLdsConflictFree
  all_goals first
    | exact ⟨maskedAmdLdsConflictFree_empty .cdna4 kind _ addr0,
             maskedAmdLdsConflictFree_empty .cdna4 kind _ addr1⟩
    | exact hjoint

/-- Unified 256B shift invariance for dual-offset `ds_read2*`/`ds_write2*` on CDNA3 & CDNA4. -/
theorem maskedAmdDualLdsConflictFree_add_const_mul_256 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) (c : Nat) :
    MaskedAmdDualLdsConflictFree arch kind w mask
      (fun l => addr0 l + 256 * c) (fun l => addr1 l + 256 * c) ↔
      MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1 := by
  have hdualShift : ∀ s l,
      amdDualAddr (fun i => addr0 i + 256 * c) (fun i => addr1 i + 256 * c) s l =
        amdDualAddr addr0 addr1 s l + 256 * c := by
    intro s l; cases s <;> rfl
  have hbankEq : ∀ a j,
      amdBankOfW arch w.dualWidth (a + 256 * c) j = amdBankOfW arch w.dualWidth a j := by
    intro a j
    unfold amdBankOfW amdWordAddr
    cases arch <;> cases w <;>
      dsimp [AmdLdsWidth.dualWidth, AmdLdsWidth.effectiveBanks] <;> omega
  have hwordEq : ∀ a1 a2 j1 j2,
      amdWordAddr (a1 + 256 * c) j1 = amdWordAddr (a2 + 256 * c) j2 ↔
        amdWordAddr a1 j1 = amdWordAddr a2 j2 := by
    intro a1 a2 j1 j2
    unfold amdWordAddr
    omega
  have hphase : ∀ p : Fin (w.dualWidth.numPhases arch),
      MaskedAmdDualPhaseConflictFree arch kind w mask
        (fun l => addr0 l + 256 * c) (fun l => addr1 l + 256 * c) p ↔
      MaskedAmdDualPhaseConflictFree arch kind w mask addr0 addr1 p := by
    intro p
    unfold MaskedAmdDualPhaseConflictFree
    by_cases hbc : w.dualWidth.baselineCycles arch = 1
    · simp only [hbc, ite_true]
      constructor
      · intro h k1 k2 s1 s2 j1 j2 ha1 ha2 hb
        have hb' := hb
        rw [← hbankEq _ j1.val, ← hbankEq _ j2.val, ← hdualShift, ← hdualShift] at hb'
        have hw := h k1 k2 s1 s2 j1 j2 ha1 ha2 hb'
        rw [hdualShift, hdualShift] at hw
        exact (hwordEq _ _ _ _).mp hw
      · intro h k1 k2 s1 s2 j1 j2 ha1 ha2 hb
        rw [hdualShift, hdualShift, hbankEq, hbankEq] at hb
        rw [hdualShift, hdualShift]
        exact (hwordEq _ _ _ _).mpr (h k1 k2 s1 s2 j1 j2 ha1 ha2 hb)
    · simp only [hbc, ite_false]
      constructor
      · intro h k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
        have hb12' := hb12
        have hb23' := hb23
        rw [← hbankEq _ j1.val, ← hbankEq _ j2.val, ← hdualShift, ← hdualShift] at hb12'
        rw [← hbankEq _ j2.val, ← hbankEq _ j3.val, ← hdualShift, ← hdualShift] at hb23'
        rcases h k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12' hb23' with h12 | h13 | h23
        · rw [hdualShift, hdualShift] at h12; exact Or.inl ((hwordEq _ _ _ _).mp h12)
        · rw [hdualShift, hdualShift] at h13; exact Or.inr (Or.inl ((hwordEq _ _ _ _).mp h13))
        · rw [hdualShift, hdualShift] at h23; exact Or.inr (Or.inr ((hwordEq _ _ _ _).mp h23))
      · intro h k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
        rw [hdualShift, hdualShift, hbankEq, hbankEq] at hb12 hb23
        rw [hdualShift, hdualShift, hdualShift]
        rcases h k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23 with h12 | h13 | h23
        · exact Or.inl ((hwordEq _ _ _ _).mpr h12)
        · exact Or.inr (Or.inl ((hwordEq _ _ _ _).mpr h13))
        · exact Or.inr (Or.inr ((hwordEq _ _ _ _).mpr h23))
  cases arch <;> cases w <;> unfold MaskedAmdDualLdsConflictFree <;> dsimp only
  all_goals first
    | (rw [maskedAmdLdsConflictFree_add_const_mul_256, maskedAmdLdsConflictFree_add_const_mul_256])
    | (exact forall_congr' hphase)

theorem maskedAmdDualLdsConflictFree_add_aligned256 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) (baseOff : Nat)
    (halign : baseOff % 256 = 0) :
    MaskedAmdDualLdsConflictFree arch kind w mask
      (fun l => addr0 l + baseOff) (fun l => addr1 l + baseOff) ↔
      MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1 := by
  have hfun0 : (fun l => addr0 l + baseOff) = (fun l => addr0 l + 256 * (baseOff / 256)) := by
    funext l; omega
  have hfun1 : (fun l => addr1 l + baseOff) = (fun l => addr1 l + 256 * (baseOff / 256)) := by
    funext l; omega
  rw [hfun0, hfun1]
  exact maskedAmdDualLdsConflictFree_add_const_mul_256 arch kind w mask addr0 addr1 (baseOff / 256)

theorem amdSiteAddrFn_add_shift (v : LaneVec64) (base : UInt32) (off : Nat) (l : Fin 64) :
    amdSiteAddrFn (fun i => v i + base) off l = (amdSiteAddrFn v off l + base.toNat) % 2 ^ 32 := by
  unfold amdSiteAddrFn
  dsimp only
  rw [UInt32.toNat_add]
  omega

theorem maskedAmdLdsConflictFree_amdSite_shifted (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (v : LaneVec64) (off : Nat) (base : UInt32)
    (halign : base.toNat % 256 = 0)
    (hbase : base.toNat < 2 ^ 31)
    (hsite : ∀ l, amdSiteAddrFn v off l < 2 ^ 31) :
    MaskedAmdLdsConflictFree arch kind w mask (amdSiteAddrFn (fun l => v l + base) off) ↔
      MaskedAmdLdsConflictFree arch kind w mask (amdSiteAddrFn v off) := by
  have hfun : amdSiteAddrFn (fun l => v l + base) off =
      fun l => amdSiteAddrFn v off l + base.toNat := by
    funext l
    rw [amdSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hsite l; omega)]
  rw [hfun]
  exact maskedAmdLdsConflictFree_add_aligned256 arch kind w mask (amdSiteAddrFn v off) base.toNat halign

theorem maskedAmdDualLdsConflictFree_amdSite_shifted (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (v : LaneVec64) (o0 o1 : Nat) (base : UInt32)
    (halign : base.toNat % 256 = 0)
    (hbase : base.toNat < 2 ^ 31)
    (hsite0 : ∀ l, amdSiteAddrFn v o0 l < 2 ^ 31)
    (hsite1 : ∀ l, amdSiteAddrFn v o1 l < 2 ^ 31) :
    MaskedAmdDualLdsConflictFree arch kind w mask
      (amdSiteAddrFn (fun l => v l + base) o0) (amdSiteAddrFn (fun l => v l + base) o1) ↔
      MaskedAmdDualLdsConflictFree arch kind w mask
        (amdSiteAddrFn v o0) (amdSiteAddrFn v o1) := by
  have hfun0 : amdSiteAddrFn (fun l => v l + base) o0 =
      fun l => amdSiteAddrFn v o0 l + base.toNat := by
    funext l
    rw [amdSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hsite0 l; omega)]
  have hfun1 : amdSiteAddrFn (fun l => v l + base) o1 =
      fun l => amdSiteAddrFn v o1 l + base.toNat := by
    funext l
    rw [amdSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hsite1 l; omega)]
  rw [hfun0, hfun1]
  exact maskedAmdDualLdsConflictFree_add_aligned256 arch kind w mask
    (amdSiteAddrFn v o0) (amdSiteAddrFn v o1) base.toNat halign

/-! ### 2. Abstract Value Domain & Single-Lane Mask Predicates -/

/-- Abstract lane-vector domain tracking exact concrete values, lane-uniform `base`-shifted
    values (`v l + base`), or `top` (unknown). -/
inductive AbsLaneVal (n : Nat) where
  | exact (v : Fin n → UInt32)
  | shifted (v : Fin n → UInt32)
  | top

/-- Concretization of an abstract lane vector against an arbitrary runtime base `base : UInt32`. -/
def AbsLaneVal.Concretizes {n : Nat} (base : UInt32) :
    AbsLaneVal n → Option (Fin n → UInt32) → Prop
  | .exact v,   some d => ∀ l : Fin n, d l = v l
  | .shifted v, some d => ∀ l : Fin n, d l = v l + base
  | .top,       _      => True
  | _,          none   => False

private theorem AbsLaneVal.concretizes_exact_indep {n : Nat} (b1 b2 : UInt32)
    (v : Fin n → UInt32) (d : Option (Fin n → UInt32)) :
    (AbsLaneVal.exact v).Concretizes b1 d → (AbsLaneVal.exact v).Concretizes b2 d := by
  cases d <;> exact id

/-- Check whether every lane of `v` is strictly less than `2 ^ k`. -/
def allLtPow2 {n : Nat} (k : Nat) (v : Fin n → UInt32) : Bool :=
  (List.finRange n).all fun l => decide ((v l).toNat < 2 ^ k)

theorem allLtPow2_eq_true_iff {n : Nat} (k : Nat) (v : Fin n → UInt32) :
    allLtPow2 k v = true ↔ ∀ l : Fin n, (v l).toNat < 2 ^ k := by
  unfold allLtPow2
  simp [List.all_eq_true, List.mem_finRange]

/-- Fast `O(32)` check that a 32-bit predicate mask activates at most one warp lane (`0` or `1 <<< c`). -/
def isAtMostOneLane32 (mask : Nat) : Bool :=
  let m := mask &&& fullWarpMask32
  m == 0 || (List.finRange 32).any (fun c => m == (1 <<< c.val))

theorem laneActive32_and_full (mask : Nat) (l : Fin 32) :
    laneActive32 (mask &&& fullWarpMask32) l = laneActive32 mask l := by
  unfold laneActive32
  rw [Nat.testBit_and]
  have hf : fullWarpMask32.testBit l.val = true := laneActive32_full l
  simp [hf]

theorem maskedBankConflictFree_of_isAtMostOneLane32 (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (addr : Fin 32 → Nat) (h : isAtMostOneLane32 mask = true) :
    MaskedBankConflictFree kind w mask addr := by
  have hmono : MaskedBankConflictFree kind w (mask &&& fullWarpMask32) addr →
      MaskedBankConflictFree kind w mask addr :=
    maskedBankConflictFree_mono kind w mask (mask &&& fullWarpMask32) addr
      (fun l hl => by rw [laneActive32_and_full]; exact hl)
  apply hmono
  unfold isAtMostOneLane32 at h
  simp only [Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_finRange, true_and] at h
  rcases h with hz | ⟨c, hc⟩
  · rw [hz]; exact maskedBankConflictFree_empty kind w addr
  · rw [hc]; exact maskedBankConflictFree_single_lane kind w c addr

/-- Fast `O(64)` check that a 64-bit `EXEC` mask activates at most one wavefront lane. -/
def isAtMostOneLane64 (mask : Nat) : Bool :=
  let m := mask &&& fullWaveMask64
  m == 0 || (List.finRange 64).any (fun c => m == (1 <<< c.val))

theorem laneActive64_and_full (mask : Nat) (l : Fin 64) :
    laneActive64 (mask &&& fullWaveMask64) l = laneActive64 mask l := by
  unfold laneActive64
  rw [Nat.testBit_and]
  have hf : fullWaveMask64.testBit l.val = true := laneActive64_full l
  simp [hf]

theorem maskedAmdLdsConflictFree_of_isAtMostOneLane64 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (h : isAtMostOneLane64 mask = true) :
    MaskedAmdLdsConflictFree arch kind w mask addr := by
  have hmono : MaskedAmdLdsConflictFree arch kind w (mask &&& fullWaveMask64) addr →
      MaskedAmdLdsConflictFree arch kind w mask addr :=
    maskedAmdLdsConflictFree_mono arch kind w mask (mask &&& fullWaveMask64) addr
      (fun l hl => by rw [laneActive64_and_full]; exact hl)
  apply hmono
  unfold isAtMostOneLane64 at h
  simp only [Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_finRange, true_and] at h
  rcases h with hz | ⟨c, hc⟩
  · rw [hz]; exact maskedAmdLdsConflictFree_empty arch kind w addr
  · rw [hc]; exact maskedAmdLdsConflictFree_single_lane arch kind w c addr

theorem maskedAmdDualLdsConflictFree_of_emptyMask64 (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat)
    (h : ((mask &&& fullWaveMask64) == 0) = true) :
    MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1 := by
  have hz : mask &&& fullWaveMask64 = 0 := beq_iff_eq.mp h
  apply maskedAmdDualLdsConflictFree_mono arch kind w mask (mask &&& fullWaveMask64) addr0 addr1
    (fun l hl => by rw [laneActive64_and_full]; exact hl)
  rw [hz]
  exact maskedAmdDualLdsConflictFree_empty arch kind w addr0 addr1

private theorem abs_exact_eq {n : Nat} {v : Fin n → UInt32} {d : Option (Fin n → UInt32)} {base : UInt32}
    (h : (AbsLaneVal.exact v).Concretizes base d) : d = some v := by
  cases d with
  | none => exact False.elim h
  | some dv => exact congrArg some (funext h)

private theorem abs_shifted_eq {n : Nat} {v : Fin n → UInt32} {d : Option (Fin n → UInt32)} {base : UInt32}
    (h : (AbsLaneVal.shifted v).Concretizes base d) : d = some (fun l => v l + base) := by
  cases d with
  | none => exact False.elim h
  | some dv => exact congrArg some (funext h)

private theorem abs_band_shifted_exact {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits vb then AbsLaneVal.exact (fun l => va l &&& vb l) else .top).Concretizes base
      (some (fun l => (va l + base) &&& vb l)) := by
  by_cases hm : allLtPow2 alignBits vb = true
  · simp only [hm, ite_true]
    have hlt := (allLtPow2_eq_true_iff alignBits vb).mp hm
    exact fun l => uint32_and_add_aligned (va l) (vb l) base alignBits hbits halign (hlt l)
  · simp [hm, AbsLaneVal.Concretizes]

private theorem abs_band_exact_shifted {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits va then AbsLaneVal.exact (fun l => va l &&& vb l) else .top).Concretizes base
      (some (fun l => va l &&& (vb l + base))) := by
  have h := abs_band_shifted_exact alignBits vb va base hbits halign
  by_cases hm : allLtPow2 alignBits va = true
  · simp only [hm, ite_true] at h ⊢
    intro l; dsimp only [AbsLaneVal.Concretizes] at h ⊢
    rw [uint32_and_comm (va l), uint32_and_comm (va l) (vb l)]; exact h l
  · simp [hm, AbsLaneVal.Concretizes]

private theorem abs_bxor_shifted_exact {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits va && allLtPow2 alignBits vb then AbsLaneVal.shifted (fun l => va l ^^^ vb l) else .top).Concretizes base
      (some (fun l => (va l + base) ^^^ vb l)) := by
  by_cases hm : (allLtPow2 alignBits va && allLtPow2 alignBits vb) = true
  · simp only [hm, ite_true]; rw [Bool.and_eq_true] at hm
    exact fun l => uint32_xor_add_aligned (va l) (vb l) base alignBits hbits halign
      ((allLtPow2_eq_true_iff alignBits va).mp hm.1 l) ((allLtPow2_eq_true_iff alignBits vb).mp hm.2 l)
  · simp [hm, AbsLaneVal.Concretizes]

private theorem abs_bxor_exact_shifted {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits va && allLtPow2 alignBits vb then AbsLaneVal.shifted (fun l => va l ^^^ vb l) else .top).Concretizes base
      (some (fun l => va l ^^^ (vb l + base))) := by
  by_cases hm : (allLtPow2 alignBits va && allLtPow2 alignBits vb) = true
  · simp only [hm, ite_true]; rw [Bool.and_eq_true] at hm
    intro l; dsimp only [AbsLaneVal.Concretizes]
    rw [uint32_xor_comm (va l), uint32_xor_comm (va l) (vb l)]
    exact uint32_xor_add_aligned (vb l) (va l) base alignBits hbits halign
      ((allLtPow2_eq_true_iff alignBits vb).mp hm.2 l) ((allLtPow2_eq_true_iff alignBits va).mp hm.1 l)
  · simp [hm, AbsLaneVal.Concretizes]

private theorem abs_bor_shifted_exact {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits va && allLtPow2 alignBits vb then AbsLaneVal.shifted (fun l => va l ||| vb l) else .top).Concretizes base
      (some (fun l => (va l + base) ||| vb l)) := by
  by_cases hm : (allLtPow2 alignBits va && allLtPow2 alignBits vb) = true
  · simp only [hm, ite_true]; rw [Bool.and_eq_true] at hm
    exact fun l => uint32_or_add_aligned (va l) (vb l) base alignBits hbits halign
      ((allLtPow2_eq_true_iff alignBits va).mp hm.1 l) ((allLtPow2_eq_true_iff alignBits vb).mp hm.2 l)
  · simp [hm, AbsLaneVal.Concretizes]

private theorem abs_bor_exact_shifted {n : Nat} (alignBits : Nat) (va vb : Fin n → UInt32) (base : UInt32)
    (hbits : alignBits ≤ 32) (halign : base.toNat % 2 ^ alignBits = 0) :
    (if allLtPow2 alignBits va && allLtPow2 alignBits vb then AbsLaneVal.shifted (fun l => va l ||| vb l) else .top).Concretizes base
      (some (fun l => va l ||| (vb l + base))) := by
  by_cases hm : (allLtPow2 alignBits va && allLtPow2 alignBits vb) = true
  · simp only [hm, ite_true]; rw [Bool.and_eq_true] at hm
    intro l; dsimp only [AbsLaneVal.Concretizes]
    rw [uint32_or_comm (va l), uint32_or_comm (va l) (vb l)]
    exact uint32_or_add_aligned (vb l) (va l) base alignBits hbits halign
      ((allLtPow2_eq_true_iff alignBits vb).mp hm.2 l) ((allLtPow2_eq_true_iff alignBits va).mp hm.1 l)
  · simp [hm, AbsLaneVal.Concretizes]

/-! ### 3. Abstract Interpreter & End-to-End Soundness for `PtxInstr` -/

/-- Concretization for abstract PTX predicates (`none` over-approximates any predicate mask). -/
def AbsPredConcretizes : Option Nat → Option Nat → Prop
  | some m, some m' => m' = m
  | some _, none    => False
  | none,   _       => True

private theorem abs_pred_some_eq {m : Nat} {dm : Option Nat}
    (h : AbsPredConcretizes (some m) dm) : dm = some m := by
  cases dm with
  | none => exact False.elim h
  | some m' => exact congrArg some h

/-- Abstract transfer function for binary NVPTX ALU instructions over `AbsLaneVal 32`. -/
def evalAbsPtxBinOp (alignBits : Nat) (op : PtxBinOp) (a b : AbsLaneVal 32) : AbsLaneVal 32 :=
  match a, b with
  | .exact va, .exact vb => .exact (fun l => evalPtxBinOp op (va l) (vb l))
  | .shifted va, .exact vb =>
      match op with
      | .add => .shifted (fun l => va l + vb l)
      | .sub => .shifted (fun l => va l - vb l)
      | .band => if allLtPow2 alignBits vb then .exact (fun l => va l &&& vb l) else .top
      | .bxor => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ^^^ vb l) else .top
      | .bor  => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ||| vb l) else .top
      | _ => .top
  | .exact va, .shifted vb =>
      match op with
      | .add => .shifted (fun l => va l + vb l)
      | .band => if allLtPow2 alignBits va then .exact (fun l => va l &&& vb l) else .top
      | .bxor => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ^^^ vb l) else .top
      | .bor  => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ||| vb l) else .top
      | _ => .top
  | .shifted va, .shifted vb =>
      match op with
      | .sub => .exact (fun l => va l - vb l)
      | _ => .top
  | _, _ => .top

theorem evalAbsPtxBinOp_sound (alignBits : Nat) (op : PtxBinOp)
    (a b : AbsLaneVal 32) (da db : Option LaneVec32) (base : UInt32)
    (hbits : alignBits ≤ 32)
    (halign : base.toNat % 2 ^ alignBits = 0)
    (ha : a.Concretizes base da) (hb : b.Concretizes base db) :
    (evalAbsPtxBinOp alignBits op a b).Concretizes base
      (match da, db with
       | some va, some vb => some (fun l => evalPtxBinOp op (va l) (vb l))
       | _, _ => none) := by
  cases a with
  | top => cases b <;> simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]
  | exact va =>
      rcases abs_exact_eq ha with rfl
      cases b with
      | top => simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]
      | exact vb => rcases abs_exact_eq hb with rfl; exact fun _ => rfl
      | shifted vb =>
          rcases abs_shifted_eq hb with rfl
          cases op with
          | add => exact fun l => (uint32_add_assoc (va l) (vb l) base).symm
          | band => exact abs_band_exact_shifted alignBits va vb base hbits halign
          | bxor => exact abs_bxor_exact_shifted alignBits va vb base hbits halign
          | bor => exact abs_bor_exact_shifted alignBits va vb base hbits halign
          | _ => simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]
  | shifted va =>
      rcases abs_shifted_eq ha with rfl
      cases b with
      | top => simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]
      | exact vb =>
          rcases abs_exact_eq hb with rfl
          cases op with
          | add => exact fun l => by dsimp only [evalAbsPtxBinOp, evalPtxBinOp]; rw [uint32_add_assoc, uint32_add_comm base (vb l), ← uint32_add_assoc]
          | sub => exact fun l => uint32_add_sub_comm (va l) (vb l) base
          | band => exact abs_band_shifted_exact alignBits va vb base hbits halign
          | bxor => exact abs_bxor_shifted_exact alignBits va vb base hbits halign
          | bor => exact abs_bor_shifted_exact alignBits va vb base hbits halign
          | _ => simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]
      | shifted vb =>
          rcases abs_shifted_eq hb with rfl
          cases op with
          | sub => exact fun l => uint32_add_sub_add_right (va l) (vb l) base
          | _ => simp [evalAbsPtxBinOp, AbsLaneVal.Concretizes]

/-- Abstract 32-lane NVPTX warp state parameterized by alignment `2 ^ alignBits` (default `7` = 128B). -/
structure AbsPtxState where
  alignBits : Nat := 7
  regs      : String → AbsLaneVal 32
  preds     : String → Option Nat

def AbsPtxState.init (alignBits : Nat := 7) : AbsPtxState := {
  alignBits := alignBits
  regs      := fun _ => .top
  preds     := fun _ => none
}

@[inline] def AbsPtxState.setReg (st : AbsPtxState) (r : String) (v : AbsLaneVal 32) : AbsPtxState :=
  { st with regs := fun k => if k == r then v else st.regs k }

@[inline] def AbsPtxState.setPred (st : AbsPtxState) (p : String) (m : Option Nat) : AbsPtxState :=
  { st with preds := fun k => if k == p then m else st.preds k }

/-- Initialize a symbolic `2^alignBits`-aligned shared-memory base register (`0 + base`). -/
@[inline] def AbsPtxState.withBaseReg (st : AbsPtxState) (r : String) : AbsPtxState :=
  st.setReg r (.shifted (laneVec32Const 0))

@[inline] def AbsPtxState.evalOperand (st : AbsPtxState) : PtxOperand → AbsLaneVal 32
  | .reg r   => st.regs r
  | .lit v   => .exact (laneVec32Const v)
  | .laneId  => .exact laneVec32Id
  | .zero    => .exact (laneVec32Const 0)
  | .unknown => .top

@[inline] def AbsPtxState.evalGuardMask (st : AbsPtxState) : PtxPredGuard → Nat
  | .none => fullWarpMask32
  | .pos p => (st.preds p).getD fullWarpMask32
  | .neg p =>
      match st.preds p with
      | some m => fullWarpMask32 ^^^ (m &&& fullWarpMask32)
      | none   => fullWarpMask32

/-- Concretization relation linking `AbsPtxState` to exact dynamic `PtxWarpState`. -/
def AbsPtxState.Concretizes (base : UInt32) (abs : AbsPtxState) (dyn : PtxWarpState) : Prop :=
  (∀ r : String, (abs.regs r).Concretizes base (dyn.regs r)) ∧
  (∀ p : String, AbsPredConcretizes (abs.preds p) (dyn.preds p))

theorem AbsPtxState.evalOperand_sound (abs : AbsPtxState) (dyn : PtxWarpState)
    (base : UInt32) (op : PtxOperand) (h : abs.Concretizes base dyn) :
    (abs.evalOperand op).Concretizes base (dyn.evalOperand op) := by
  cases op with
  | reg r => exact h.1 r
  | lit _ => intro _; rfl
  | laneId => intro _; rfl
  | zero => intro _; rfl
  | unknown => trivial

theorem AbsPtxState.evalGuardMask_mono (abs : AbsPtxState) (dyn : PtxWarpState)
    (base : UInt32) (guard : PtxPredGuard) (h : abs.Concretizes base dyn) :
    ∀ l : Fin 32, laneActive32 (dyn.evalGuardMask guard) l = true →
      laneActive32 (abs.evalGuardMask guard) l = true := by
  intro l hl
  cases guard with
  | none => exact hl
  | pos p =>
      have hp := h.2 p
      dsimp only [AbsPtxState.evalGuardMask]
      dsimp only [PtxWarpState.evalGuardMask] at hl
      cases ha : abs.preds p with
      | none =>
          simp only [Option.getD_none]
          exact laneActive32_full l
      | some m =>
          rw [ha] at hp
          cases hd : dyn.preds p with
          | none => rw [hd] at hp; exact False.elim hp
          | some m' =>
              rw [hd] at hp hl
              subst hp
              exact hl
  | neg p =>
      have hp := h.2 p
      dsimp only [AbsPtxState.evalGuardMask]
      dsimp only [PtxWarpState.evalGuardMask] at hl
      cases ha : abs.preds p with
      | none => exact laneActive32_full l
      | some m =>
          rw [ha] at hp
          cases hd : dyn.preds p with
          | none => rw [hd] at hp; exact False.elim hp
          | some m' =>
              rw [hd] at hp hl
              subst hp
              exact hl

private theorem AbsPtxState.concretizes_setReg {base : UInt32} {abs : AbsPtxState} {dyn : PtxWarpState}
    (h : abs.Concretizes base dyn) (r : String) (v : AbsLaneVal 32) (dv : Option LaneVec32)
    (hv : v.Concretizes base dv) :
    (abs.setReg r v).Concretizes base (dyn.setReg r dv) := by
  refine ⟨fun k => ?_, h.2⟩
  unfold AbsPtxState.setReg PtxWarpState.setReg
  dsimp only
  by_cases hkr : (k == r) = true
  · simp [hkr, hv]
  · simp [hkr, h.1 k]

private theorem AbsPtxState.concretizes_setPred {base : UInt32} {abs : AbsPtxState} {dyn : PtxWarpState}
    (h : abs.Concretizes base dyn) (p : String) (m dm : Option Nat)
    (hm : AbsPredConcretizes m dm) :
    (abs.setPred p m).Concretizes base (dyn.setPred p dm) := by
  refine ⟨h.1, fun k => ?_⟩
  unfold AbsPtxState.setPred PtxWarpState.setPred
  dsimp only
  by_cases hkp : (k == p) = true
  · simp [hkp, hm]
  · simp [hkp, h.2 k]

/-- Single-step abstract operational semantics for `PtxInstr`. -/
def stepAbsPtxInstr (st : AbsPtxState) (ins : PtxInstr) : AbsPtxState :=
  match ins with
  | .label _ | .nop | .smemMem _ _ _ _ _ _ => st
  | .invalidate dst => st.setReg dst .top
  | .mov dst src => st.setReg dst (st.evalOperand src)
  | .binOp op dst a b =>
      st.setReg dst (evalAbsPtxBinOp st.alignBits op (st.evalOperand a) (st.evalOperand b))
  | .mad dst a b c =>
      let res := match st.evalOperand a, st.evalOperand b, st.evalOperand c with
        | .exact va, .exact vb, .exact vc   => .exact (fun l => va l * vb l + vc l)
        | .exact va, .exact vb, .shifted vc => .shifted (fun l => va l * vb l + vc l)
        | _, _, _ => .top
      st.setReg dst res
  | .lop3 dst a b c imm =>
      let res := match st.evalOperand a, st.evalOperand b, st.evalOperand c with
        | .exact va, .exact vb, .exact vc => .exact (fun l => evalPtxLop3U32 (va l) (vb l) (vc l) imm)
        | _, _, _ => .top
      st.setReg dst res
  | .electSync dstPred =>
      st.setPred dstPred (some 1)
  | .movPred dst src =>
      if src == "1" || src == "true" then st.setPred dst (some fullWarpMask32)
      else if src == "0" || src == "false" then st.setPred dst (some 0)
      else st.setPred dst (st.preds src)
  | .notPred dst src =>
      match st.preds src with
      | some m => st.setPred dst (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
      | none   => st.setPred dst none
  | .predBinOp op dst a b =>
      match st.preds a, st.preds b with
      | some ma, some mb =>
          let res := match op with
            | .band => (ma &&& mb) &&& fullWarpMask32
            | .bor  => (ma ||| mb) &&& fullWarpMask32
            | .bxor => (ma ^^^ mb) &&& fullWarpMask32
          st.setPred dst (some res)
      | _, _ => st.setPred dst none
  | .setp op signed dst dstNeg? a b =>
      match st.evalOperand a, st.evalOperand b with
      | .exact va, .exact vb =>
          let m := evalPtxCmpMask32 op signed va vb
          let st1 := st.setPred dst (some m)
          match dstNeg? with
          | some dn => st1.setPred dn (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
          | none    => st1
      | _, _ =>
          let st1 := st.setPred dst none
          match dstNeg? with
          | some dn => st1.setPred dn none
          | none    => st1

theorem stepAbsPtxInstr_alignBits (st : AbsPtxState) (ins : PtxInstr) :
    (stepAbsPtxInstr st ins).alignBits = st.alignBits := by
  cases ins <;> dsimp [stepAbsPtxInstr]
  all_goals first
    | rfl
    | (split <;> rfl)
    | (split <;> first | rfl | (split <;> rfl))

/-- **Single-Step Abstract Soundness Theorem (NVPTX):**
    `stepAbsPtxInstr` soundly over-approximates exact 32-lane `stepPtxInstr` for every
    `2^alignBits`-aligned runtime base offset. -/
theorem stepAbsPtxInstr_sound (abs : AbsPtxState) (dyn : PtxWarpState)
    (base : UInt32) (ins : PtxInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (stepAbsPtxInstr abs ins).Concretizes base (stepPtxInstr dyn ins) := by
  cases ins with
  | label _ | nop | smemMem _ _ _ _ _ _ => exact hrel
  | invalidate dst =>
      exact AbsPtxState.concretizes_setReg hrel dst .top none trivial
  | mov dst src =>
      exact AbsPtxState.concretizes_setReg hrel dst _ _ (abs.evalOperand_sound dyn base src hrel)
  | binOp op dst a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      cases hda : dyn.evalOperand a <;> cases hdb : dyn.evalOperand b <;>
      (rw [hda] at ha; rw [hdb] at hb;
       exact AbsPtxState.concretizes_setReg hrel dst _ _
         (evalAbsPtxBinOp_sound abs.alignBits op _ _ _ _ base hbits halign ha hb))
  | mad dst a b c =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hc := abs.evalOperand_sound dyn base c hrel
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b <;> cases hec : abs.evalOperand c
      all_goals try (cases dyn.evalOperand a <;> cases dyn.evalOperand b <;> cases dyn.evalOperand c <;>
        exact AbsPtxState.concretizes_setReg hrel dst .top _ trivial)
      · rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
        rw [abs_exact_eq ha, abs_exact_eq hb, abs_exact_eq hc]
        exact AbsPtxState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      · rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
        rw [abs_exact_eq ha, abs_exact_eq hb, abs_shifted_eq hc]
        exact AbsPtxState.concretizes_setReg hrel dst _ _ (fun l => (uint32_add_assoc _ _ base).symm)
  | lop3 dst a b c imm =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hc := abs.evalOperand_sound dyn base c hrel
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b <;> cases hec : abs.evalOperand c
      all_goals try (cases dyn.evalOperand a <;> cases dyn.evalOperand b <;> cases dyn.evalOperand c <;>
        exact AbsPtxState.concretizes_setReg hrel dst .top _ trivial)
      rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
      rw [abs_exact_eq ha, abs_exact_eq hb, abs_exact_eq hc]
      exact AbsPtxState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | electSync dstPred =>
      exact AbsPtxState.concretizes_setPred hrel dstPred (some 1) (some 1) rfl
  | movPred dst src =>
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      by_cases h1 : (src == "1" || src == "true") = true
      · simp only [h1, ite_true]
        exact AbsPtxState.concretizes_setPred hrel dst _ _ rfl
      · simp only [h1, Bool.false_eq_true, ite_false]
        by_cases h0 : (src == "0" || src == "false") = true
        · simp only [h0, ite_true]
          exact AbsPtxState.concretizes_setPred hrel dst _ _ rfl
        · simp only [h0, Bool.false_eq_true, ite_false]
          exact AbsPtxState.concretizes_setPred hrel dst _ _ (hrel.2 src)
  | notPred dst src =>
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      have hs := hrel.2 src
      cases ha : abs.preds src with
      | none => cases dyn.preds src <;> exact AbsPtxState.concretizes_setPred hrel dst none _ trivial
      | some m => rw [ha] at hs; rw [abs_pred_some_eq hs]; exact AbsPtxState.concretizes_setPred hrel dst _ _ rfl
  | predBinOp op dst a b =>
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      have ha := hrel.2 a; have hb := hrel.2 b
      cases hpa : abs.preds a <;> cases hpb : abs.preds b
      all_goals try (cases dyn.preds a <;> cases dyn.preds b <;> exact AbsPtxState.concretizes_setPred hrel dst none _ trivial)
      rw [hpa] at ha; rw [hpb] at hb; rw [abs_pred_some_eq ha, abs_pred_some_eq hb]
      exact AbsPtxState.concretizes_setPred hrel dst _ _ rfl
  | setp op signed dst dstNeg? a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      dsimp only [stepAbsPtxInstr, stepPtxInstr]
      have hdrop : ∀ (da db : Option LaneVec32),
          (match dstNeg? with | some dn => (abs.setPred dst none).setPred dn none | none => abs.setPred dst none).Concretizes base
            (match da, db with
             | some va, some vb =>
                 let m := evalPtxCmpMask32 op signed va vb
                 let st1 := dyn.setPred dst (some m)
                 match dstNeg? with | some dn => st1.setPred dn (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32))) | none => st1
             | _, _ =>
                 let st1 := dyn.setPred dst none
                 match dstNeg? with | some dn => st1.setPred dn none | none => st1) := by
        intro da db
        cases da with
        | none =>
            have h1 := AbsPtxState.concretizes_setPred hrel dst none none trivial
            cases dstNeg? with
            | none => exact h1
            | some dn => exact AbsPtxState.concretizes_setPred h1 dn none none trivial
        | some va =>
            cases db with
            | none =>
                have h1 := AbsPtxState.concretizes_setPred hrel dst none none trivial
                cases dstNeg? with
                | none => exact h1
                | some dn => exact AbsPtxState.concretizes_setPred h1 dn none none trivial
            | some vb =>
                let m := evalPtxCmpMask32 op signed va vb
                have h1 := AbsPtxState.concretizes_setPred hrel dst none (some m) trivial
                cases dstNeg? with
                | none => exact h1
                | some dn => exact AbsPtxState.concretizes_setPred h1 dn none (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32))) trivial
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b
      all_goals try exact hdrop _ _
      rename_i va vb
      rw [hea] at ha; rw [heb] at hb; rw [abs_exact_eq ha, abs_exact_eq hb]
      let m := evalPtxCmpMask32 op signed va vb
      have h1 := AbsPtxState.concretizes_setPred hrel dst (some m) (some m) rfl
      cases dstNeg? with
      | none => exact h1
      | some dn => exact AbsPtxState.concretizes_setPred h1 dn (some _) (some _) rfl

/-- Fail-closed executable abstract verifier for parsed NVPTX ASTs (`List PtxInstr`). -/
def checkPtxAstBcf : AbsPtxState → List PtxInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .smemMem _ w kind guard addrOp off =>
            let mask := st.evalGuardMask guard
            if isAtMostOneLane32 mask then true
            else
              match st.evalOperand addrOp with
              | .exact va => (fastMaskedBankStats kind w mask (ptxSiteAddrFn va off)).1
              | .shifted va =>
                  (fastMaskedBankStats kind w mask (ptxSiteAddrFn va off)).1 &&
                  (List.finRange 32).all (fun l => decide (ptxSiteAddrFn va off l < 2 ^ 31))
              | .top => false
        | _ => true
      okHere && checkPtxAstBcf (stepAbsPtxInstr st ins) rest

private def checkPtxSiteOk (kind : AccessKind) (w : AccessWidth) (off : Int)
    (absMask : Nat) (absAddr : AbsLaneVal 32) : Bool :=
  if isAtMostOneLane32 absMask then true
  else match absAddr with
    | .exact va => (fastMaskedBankStats kind w absMask (ptxSiteAddrFn va off)).1
    | .shifted va =>
        (fastMaskedBankStats kind w absMask (ptxSiteAddrFn va off)).1 &&
        (List.finRange 32).all (fun l => decide (ptxSiteAddrFn va off l < 2 ^ 31))
    | .top => false

private def ptxSiteGoal (kind : AccessKind) (w : AccessWidth) (off : Int)
    (dynMask : Nat) : Option LaneVec32 → Prop
  | some v => MaskedBankConflictFree kind w dynMask (ptxSiteAddrFn v off)
  | none => True

private theorem checkPtxSiteBcf_sound (kind : AccessKind) (w : AccessWidth) (off : Int)
    (dynMask absMask : Nat) (absAddr : AbsLaneVal 32) (dynAddr : Option LaneVec32) (base : UInt32)
    (h128 : base.toNat % 128 = 0) (hbase : base.toNat < 2 ^ 31)
    (hmaskMono : ∀ l, laneActive32 dynMask l = true → laneActive32 absMask l = true)
    (hop : absAddr.Concretizes base dynAddr)
    (hhere : checkPtxSiteOk kind w off absMask absAddr = true) :
    ptxSiteGoal kind w off dynMask dynAddr := by
  unfold checkPtxSiteOk at hhere
  unfold ptxSiteGoal
  cases dynAddr with
  | none => trivial
  | some d =>
      apply maskedBankConflictFree_mono kind w dynMask absMask _ hmaskMono
      by_cases hone : isAtMostOneLane32 absMask = true
      · exact maskedBankConflictFree_of_isAtMostOneLane32 kind w _ _ hone
      · simp only [hone, Bool.false_eq_true, ite_false] at hhere
        cases absAddr with
        | top => cases hhere
        | exact va =>
            rw [funext hop]
            exact (fastMaskedBankStats_bcf_iff kind w _ _).mp hhere
        | shifted va =>
            rw [Bool.and_eq_true] at hhere
            have hbcf := (fastMaskedBankStats_bcf_iff kind w _ _).mp hhere.1
            have hlt : ∀ l, ptxSiteAddrFn va off l < 2 ^ 31 := by
              have h' := hhere.2
              simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, forall_const] at h'
              exact h'
            rw [funext hop]
            exact (maskedBankConflictFree_ptxSite_shifted kind w _ va off base h128 hbase hlt).mpr hbcf

/-- **End-to-End Soundness Theorem for Parsed NVPTX ASTs (`checkPtxAstBcf_sound`):**
    If `checkPtxAstBcf abs prog = true` (with `7 ≤ abs.alignBits ≤ 31`, e.g., 128B alignment
    `alignBits = 7` or 1024B SW128 alignment `alignBits = 10`), then for EVERY
    `2^alignBits`-aligned runtime base offset `base : UInt32` (`< 2 GiB`) and EVERY dynamic
    warp state `dyn` concretizing `abs`, EVERY `smemMem` instruction reached during exact
    32-lane NVPTX execution provably satisfies `MaskedBankConflictFree`. -/
theorem checkPtxAstBcf_sound (abs : AbsPtxState) (prog : List PtxInstr)
    (hlo : 7 ≤ abs.alignBits) (hhi : abs.alignBits ≤ 31)
    (hchk : checkPtxAstBcf abs prog = true) :
    ∀ (base : UInt32), base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (dyn : PtxWarpState), abs.Concretizes base dyn →
      AllPtxSitesBcf dyn prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase dyn hrel
      simp only [checkPtxAstBcf, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      unfold AllPtxSitesBcf
      constructor
      · cases ins with
        | smemMem _ w kind guard addrOp off =>
            exact checkPtxSiteBcf_sound kind w off _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase
              (abs.evalGuardMask_mono dyn base guard hrel)
              (abs.evalOperand_sound dyn base addrOp hrel) hhere
        | _ => trivial
      · have hbits' : (stepAbsPtxInstr abs ins).alignBits = abs.alignBits :=
          stepAbsPtxInstr_alignBits abs ins
        exact ih (stepAbsPtxInstr abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase (stepPtxInstr dyn ins)
          (stepAbsPtxInstr_sound abs dyn base ins (by omega) halign hrel)

/-! ### 4. Abstract Interpreter & End-to-End Soundness for `AmdInstr` (CDNA3 & CDNA4) -/

/-- Abstract transfer function for binary AMDGPU VALU/SALU instructions over `AbsLaneVal 64`. -/
def evalAbsAmdBinOp (alignBits : Nat) (op : AmdBinOp) (a b : AbsLaneVal 64) : AbsLaneVal 64 :=
  match a, b with
  | .exact va, .exact vb => .exact (fun l => evalAmdBinOp op (va l) (vb l))
  | .shifted va, .exact vb =>
      match op with
      | .add => .shifted (fun l => va l + vb l)
      | .sub => .shifted (fun l => va l - vb l)
      | .band => if allLtPow2 alignBits vb then .exact (fun l => va l &&& vb l) else .top
      | .bxor => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ^^^ vb l) else .top
      | .bor  => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ||| vb l) else .top
      | _ => .top
  | .exact va, .shifted vb =>
      match op with
      | .add => .shifted (fun l => va l + vb l)
      | .subrev => .shifted (fun l => vb l - va l)
      | .band => if allLtPow2 alignBits va then .exact (fun l => va l &&& vb l) else .top
      | .bxor => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ^^^ vb l) else .top
      | .bor  => if allLtPow2 alignBits va && allLtPow2 alignBits vb
                 then .shifted (fun l => va l ||| vb l) else .top
      | _ => .top
  | .shifted va, .shifted vb =>
      match op with
      | .sub    => .exact (fun l => va l - vb l)
      | .subrev => .exact (fun l => vb l - va l)
      | _ => .top
  | _, _ => .top

/-- Abstract transfer function for ternary AMDGPU instructions (`v_lshl_add_u32`, `v_add3_u32`,
    `v_mad_u32_u24`, etc.) over `AbsLaneVal 64`. -/
def evalAbsAmdTriOp (op : AmdTriOp) (a b c : AbsLaneVal 64) : AbsLaneVal 64 :=
  match a, b, c with
  | .exact va, .exact vb, .exact vc => .exact (fun l => evalAmdTriOp op (va l) (vb l) (vc l))
  | .exact va, .exact vb, .shifted vc =>
      match op with
      | .lshlAdd => .shifted (fun l => (va l <<< (vb l &&& 31)) + vc l)
      | .add3    => .shifted (fun l => va l + vb l + vc l)
      | .mad     => .shifted (fun l => va l * vb l + vc l)
      | _ => .top
  | .shifted va, .exact vb, .exact vc =>
      match op with
      | .add3 => .shifted (fun l => va l + vb l + vc l)
      | _ => .top
  | .exact va, .shifted vb, .exact vc =>
      match op with
      | .add3 => .shifted (fun l => va l + vb l + vc l)
      | _ => .top
  | _, _, _ => .top

theorem evalAbsAmdBinOp_sound (alignBits : Nat) (op : AmdBinOp)
    (a b : AbsLaneVal 64) (da db : Option LaneVec64) (base : UInt32)
    (hbits : alignBits ≤ 32)
    (halign : base.toNat % 2 ^ alignBits = 0)
    (ha : a.Concretizes base da) (hb : b.Concretizes base db) :
    (evalAbsAmdBinOp alignBits op a b).Concretizes base
      (match da, db with
       | some va, some vb => some (fun l => evalAmdBinOp op (va l) (vb l))
       | _, _ => none) := by
  cases a with
  | top => cases b <;> simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]
  | exact va =>
      rcases abs_exact_eq ha with rfl
      cases b with
      | top => simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]
      | exact vb => rcases abs_exact_eq hb with rfl; exact fun _ => rfl
      | shifted vb =>
          rcases abs_shifted_eq hb with rfl
          cases op with
          | add => exact fun l => (uint32_add_assoc (va l) (vb l) base).symm
          | subrev => exact fun l => uint32_add_sub_comm (vb l) (va l) base
          | band => exact abs_band_exact_shifted alignBits va vb base hbits halign
          | bxor => exact abs_bxor_exact_shifted alignBits va vb base hbits halign
          | bor => exact abs_bor_exact_shifted alignBits va vb base hbits halign
          | _ => simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]
  | shifted va =>
      rcases abs_shifted_eq ha with rfl
      cases b with
      | top => simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]
      | exact vb =>
          rcases abs_exact_eq hb with rfl
          cases op with
          | add => exact fun l => by dsimp only [evalAbsAmdBinOp, evalAmdBinOp]; rw [uint32_add_assoc, uint32_add_comm base (vb l), ← uint32_add_assoc]
          | sub => exact fun l => uint32_add_sub_comm (va l) (vb l) base
          | band => exact abs_band_shifted_exact alignBits va vb base hbits halign
          | bxor => exact abs_bxor_shifted_exact alignBits va vb base hbits halign
          | bor => exact abs_bor_shifted_exact alignBits va vb base hbits halign
          | _ => simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]
      | shifted vb =>
          rcases abs_shifted_eq hb with rfl
          cases op with
          | sub | subrev => exact fun l => uint32_add_sub_add_right _ _ base
          | _ => simp [evalAbsAmdBinOp, AbsLaneVal.Concretizes]

theorem evalAbsAmdTriOp_sound (op : AmdTriOp)
    (a b c : AbsLaneVal 64) (da db dc : Option LaneVec64) (base : UInt32)
    (ha : a.Concretizes base da) (hb : b.Concretizes base db) (hc : c.Concretizes base dc) :
    (evalAbsAmdTriOp op a b c).Concretizes base
      (match da, db, dc with
       | some va, some vb, some vc => some (fun l => evalAmdTriOp op (va l) (vb l) (vc l))
       | _, _, _ => none) := by
  cases a <;> cases b <;> cases c
  all_goals try (simp [evalAbsAmdTriOp, AbsLaneVal.Concretizes])
  · rcases abs_exact_eq ha with rfl; rcases abs_exact_eq hb with rfl; rcases abs_exact_eq hc with rfl
    exact fun _ => rfl
  · rcases abs_exact_eq ha with rfl; rcases abs_exact_eq hb with rfl; rcases abs_shifted_eq hc with rfl
    cases op with
    | lshlAdd | mad | add3 => exact fun l => (uint32_add_assoc _ _ base).symm
    | _ => trivial
  · rcases abs_exact_eq ha with rfl; rcases abs_shifted_eq hb with rfl; rcases abs_exact_eq hc with rfl
    cases op with
    | add3 =>
        exact fun l => by
          dsimp only [evalAbsAmdTriOp, evalAmdTriOp]
          rw [← uint32_add_assoc, uint32_add_assoc, uint32_add_comm base, ← uint32_add_assoc]
    | _ => trivial
  · rcases abs_shifted_eq ha with rfl; rcases abs_exact_eq hb with rfl; rcases abs_exact_eq hc with rfl
    cases op with
    | add3 =>
        exact fun l => by
          dsimp only [evalAbsAmdTriOp, evalAmdTriOp]
          rw [uint32_add_assoc _ base, uint32_add_comm base, ← uint32_add_assoc,
              uint32_add_assoc _ base, uint32_add_comm base, ← uint32_add_assoc]
    | _ => trivial

/-- Exact tracked `EXEC` / SGPR-mask machine state for `AbsAmdState`. -/
structure AbsAmdMaskState where
  execMask  : Nat
  savedExec : List (String × Nat)
  sgprMasks : List (String × Nat)

def AbsAmdMaskState.init : AbsAmdMaskState := {
  execMask  := fullWaveMask64
  savedExec := []
  sgprMasks := []
}

private def AbsAmdMaskState.toDummyWave (ms : AbsAmdMaskState) : AmdWaveState := {
  vregs     := fun _ => none
  sregs     := fun _ => none
  execMask  := ms.execMask
  savedExec := ms.savedExec
  sgprMasks := ms.sgprMasks
}

private def AbsAmdMaskState.ofWave (st : AmdWaveState) : AbsAmdMaskState := {
  execMask  := st.execMask
  savedExec := st.savedExec
  sgprMasks := st.sgprMasks
}

private theorem amd_lookupMask64_indep_regs (v1 s1 v2 s2 : Nat → Option LaneVec64)
    (e : Nat) (se sg : List (String × Nat)) (tok : String) :
    AmdWaveState.lookupMask64 { vregs := v1, sregs := s1, execMask := e, savedExec := se, sgprMasks := sg } tok =
    AmdWaveState.lookupMask64 { vregs := v2, sregs := s2, execMask := e, savedExec := se, sgprMasks := sg } tok :=
  rfl

private theorem stepAmdInstr_masks_indep_regs (v1 s1 v2 s2 : Nat → Option LaneVec64)
    (e : Nat) (se sg : List (String × Nat)) (ins : AmdInstr)
    (hmask : match ins with
      | .movMask64 _ _ | .movExecHalf _ _ | .saveExecAnd _ _ | .notMask64 _ _ | .maskBinOp _ _ _ _ => True
      | _ => False) :
    let st1 := stepAmdInstr { vregs := v1, sregs := s1, execMask := e, savedExec := se, sgprMasks := sg } ins
    let st2 := stepAmdInstr { vregs := v2, sregs := s2, execMask := e, savedExec := se, sgprMasks := sg } ins
    st1.vregs = v1 ∧ st1.sregs = s1 ∧
    st1.execMask = st2.execMask ∧ st1.savedExec = st2.savedExec ∧ st1.sgprMasks = st2.sgprMasks := by
  cases ins with
  | movMask64 dst src =>
      dsimp only [stepAmdInstr]
      rw [amd_lookupMask64_indep_regs v1 s1 v2 s2 e se sg src.trimAscii.toString]
      generalize AmdWaveState.lookupMask64 _ src.trimAscii.toString = lk?
      by_cases hs : src.trimAscii.copy = "exec"
      · simp [hs]
      · by_cases hd : dst.trimAscii.copy = "exec"
        · simp [hs, hd]
        · cases lk? <;> simp [hs, hd]
  | movExecHalf isHi val =>
      dsimp only [stepAmdInstr]
      exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  | saveExecAnd saveDst predSrc =>
      dsimp only [stepAmdInstr]
      rw [amd_lookupMask64_indep_regs v1 s1 v2 s2 e _ _ predSrc]
      generalize AmdWaveState.lookupMask64 _ predSrc = lk?
      cases lk? <;> exact ⟨rfl, rfl, rfl, rfl, rfl⟩
  | notMask64 dst src =>
      dsimp only [stepAmdInstr]
      rw [amd_lookupMask64_indep_regs v1 s1 v2 s2 e se sg src]
      generalize AmdWaveState.lookupMask64 _ src = lk?
      cases lk? with
      | none =>
          by_cases hd : dst.trimAscii.copy = "exec" <;> simp [hd]
      | some _ =>
          by_cases hd : dst.trimAscii.copy = "exec" <;> simp [hd]
  | maskBinOp op dst a b =>
      dsimp only [stepAmdInstr]
      rw [amd_lookupMask64_indep_regs v1 s1 v2 s2 e se sg a,
          amd_lookupMask64_indep_regs v1 s1 v2 s2 e se sg b]
      generalize AmdWaveState.lookupMask64 _ a = lka?
      generalize AmdWaveState.lookupMask64 _ b = lkb?
      cases lka? with
      | none =>
          cases lkb? <;> (
            by_cases hd : dst.trimAscii.copy = "exec"
            · by_cases hop : (op == .bor) = true <;> simp [hd, hop]
            · simp [hd])
      | some _ =>
          cases lkb? with
          | none =>
              by_cases hd : dst.trimAscii.copy = "exec"
              · by_cases hop : (op == .bor) = true <;> simp [hd, hop]
              · simp [hd]
          | some _ =>
              by_cases hd : dst.trimAscii.copy = "exec" <;> simp [hd]
  | _ => exact False.elim hmask

/-- Abstract 64-lane AMDGPU wavefront state parameterized by alignment `2 ^ alignBits`
    (default `8` = 256B covering both CDNA3 128B and CDNA4 256B bank cycles). -/
structure AbsAmdState where
  alignBits : Nat := 8
  vregs     : Nat → AbsLaneVal 64
  sregs     : Nat → AbsLaneVal 64
  masks     : Option AbsAmdMaskState

def AbsAmdState.init (alignBits : Nat := 8) : AbsAmdState := {
  alignBits := alignBits
  vregs     := fun i =>
    if i == 0 then .exact laneVecId
    else if i == 1 || i == 2 then .exact (laneVecConst 0)
    else .top
  sregs     := fun _ => .top
  masks     := some AbsAmdMaskState.init
}

@[inline] def AbsAmdState.getReg (st : AbsAmdState) (r : AmdReg) : AbsLaneVal 64 :=
  match r.kind with
  | .vgpr => st.vregs r.idx
  | .sgpr => st.sregs r.idx

@[inline] def AbsAmdState.setReg (st : AbsAmdState) (r : AmdReg) (v : AbsLaneVal 64) : AbsAmdState :=
  match r.kind with
  | .vgpr => { st with vregs := fun i => if i == r.idx then v else st.vregs i }
  | .sgpr => { st with sregs := fun i => if i == r.idx then v else st.sregs i }

@[inline] def AbsAmdState.invRange (st : AbsAmdState) (rng : AmdRegRange) : AbsAmdState :=
  match rng.kind with
  | .vgpr => { st with vregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then .top else st.vregs i }
  | .sgpr => { st with sregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then .top else st.sregs i }

/-- Initialize a symbolic `2^alignBits`-aligned LDS base register (`0 + base`). -/
@[inline] def AbsAmdState.withBaseReg (st : AbsAmdState) (r : AmdReg) : AbsAmdState :=
  st.setReg r (.shifted (laneVecConst 0))

@[inline] def AbsAmdState.evalOperand (st : AbsAmdState) : AmdOperand → AbsLaneVal 64
  | .reg r    => st.getReg r
  | .lit v    => .exact (laneVecConst v)
  | .execHalf => .exact (laneVecConst 0xFFFFFFFF)
  | .unknown  => .top

@[inline] def AbsAmdState.effExecMask (st : AbsAmdState) : Nat :=
  match st.masks with
  | some ms => ms.execMask
  | none    => fullWaveMask64

def AbsAmdMaskConcretizes : Option AbsAmdMaskState → AmdWaveState → Prop
  | some ms, dyn =>
      dyn.execMask = ms.execMask ∧ dyn.savedExec = ms.savedExec ∧ dyn.sgprMasks = ms.sgprMasks
  | none, _ => True

def AbsAmdState.Concretizes (base : UInt32) (abs : AbsAmdState) (dyn : AmdWaveState) : Prop :=
  (∀ i : Nat, (abs.vregs i).Concretizes base (dyn.vregs i)) ∧
  (∀ i : Nat, (abs.sregs i).Concretizes base (dyn.sregs i)) ∧
  AbsAmdMaskConcretizes abs.masks dyn

theorem AbsAmdState.evalOperand_sound (abs : AbsAmdState) (dyn : AmdWaveState)
    (base : UInt32) (op : AmdOperand) (h : abs.Concretizes base dyn) :
    (abs.evalOperand op).Concretizes base (dyn.evalOperand op) := by
  cases op with
  | reg r =>
      cases r with
      | mk kind idx =>
          cases kind with
          | vgpr => exact h.1 idx
          | sgpr => exact h.2.1 idx
  | lit _ => intro _; rfl
  | execHalf => intro _; rfl
  | unknown => trivial

theorem AbsAmdState.effExecMask_mono (abs : AbsAmdState) (dyn : AmdWaveState)
    (base : UInt32) (h : abs.Concretizes base dyn) :
    ∀ l : Fin 64, laneActive64 dyn.execMask l = true →
      laneActive64 abs.effExecMask l = true := by
  intro l hl
  have hm := h.2.2
  unfold AbsAmdState.effExecMask
  cases hms : abs.masks with
  | none => exact laneActive64_full l
  | some ms =>
      rw [hms] at hm
      rw [hm.1] at hl
      exact hl

private theorem AbsAmdState.concretizes_setReg {base : UInt32} {abs : AbsAmdState} {dyn : AmdWaveState}
    (h : abs.Concretizes base dyn) (r : AmdReg) (v : AbsLaneVal 64) (dv : Option LaneVec64)
    (hv : v.Concretizes base dv) :
    (abs.setReg r v).Concretizes base (dyn.setReg r dv) := by
  cases r with
  | mk kind idx =>
      cases kind with
      | vgpr =>
          refine ⟨fun i => ?_, h.2.1, ?_⟩
          · dsimp only [AbsAmdState.setReg, AmdWaveState.setReg]
            by_cases hi : (i == idx) = true
            · simp [hi, hv]
            · simp [hi, h.1 i]
          · have hm := h.2.2
            cases hms : abs.masks with
            | none => simp [AbsAmdState.setReg, AbsAmdMaskConcretizes, hms]
            | some ms =>
                rw [hms] at hm
                simpa [AbsAmdState.setReg, AmdWaveState.setReg, AbsAmdMaskConcretizes, hms] using hm
      | sgpr =>
          refine ⟨h.1, fun i => ?_, ?_⟩
          · dsimp only [AbsAmdState.setReg, AmdWaveState.setReg]
            by_cases hi : (i == idx) = true
            · simp [hi, hv]
            · simp [hi, h.2.1 i]
          · have hm := h.2.2
            cases hms : abs.masks with
            | none => simp [AbsAmdState.setReg, AbsAmdMaskConcretizes, hms]
            | some ms =>
                rw [hms] at hm
                simpa [AbsAmdState.setReg, AmdWaveState.setReg, AbsAmdMaskConcretizes, hms] using hm

private theorem AbsAmdState.concretizes_invRange {base : UInt32} {abs : AbsAmdState} {dyn : AmdWaveState}
    (h : abs.Concretizes base dyn) (rng : AmdRegRange) :
    (abs.invRange rng).Concretizes base (dyn.invRange rng) := by
  cases rng with
  | mk kind lo hi =>
      cases kind with
      | vgpr =>
          refine ⟨fun i => ?_, h.2.1, ?_⟩
          · dsimp only [AbsAmdState.invRange, AmdWaveState.invRange]
            by_cases hr : (lo ≤ i && i ≤ hi) = true
            · simp [hr, AbsLaneVal.Concretizes]
            · simp [hr, h.1 i]
          · have hm := h.2.2
            cases hms : abs.masks with
            | none => simp [AbsAmdState.invRange, AbsAmdMaskConcretizes, hms]
            | some ms =>
                rw [hms] at hm
                simpa [AbsAmdState.invRange, AmdWaveState.invRange, AbsAmdMaskConcretizes, hms] using hm
      | sgpr =>
          refine ⟨h.1, fun i => ?_, ?_⟩
          · dsimp only [AbsAmdState.invRange, AmdWaveState.invRange]
            by_cases hr : (lo ≤ i && i ≤ hi) = true
            · simp [hr, AbsLaneVal.Concretizes]
            · simp [hr, h.2.1 i]
          · have hm := h.2.2
            cases hms : abs.masks with
            | none => simp [AbsAmdState.invRange, AbsAmdMaskConcretizes, hms]
            | some ms =>
                rw [hms] at hm
                simpa [AbsAmdState.invRange, AmdWaveState.invRange, AbsAmdMaskConcretizes, hms] using hm

/-- Single-step abstract operational semantics for `AmdInstr`. -/
def stepAbsAmdInstr (st : AbsAmdState) (ins : AmdInstr) : AbsAmdState :=
  match ins with
  | .label _ | .branch _ | .mfma | .bufferLoadLds | .nop => st
  | .scratch isLoad dstInv? =>
      if isLoad then match dstInv? with | some rng => st.invRange rng | none => st
      else st
  | .mbcntLo dst =>
      st.setReg dst (.exact fun l => UInt32.ofNat (min l.val 32))
  | .mbcntHi dst src2 =>
      match st.evalOperand src2 with
      | .exact v2   => st.setReg dst (.exact fun l => v2 l + UInt32.ofNat (l.val - 32))
      | .shifted v2 => st.setReg dst (.shifted fun l => v2 l + UInt32.ofNat (l.val - 32))
      | .top        => st.setReg dst .top
  | .mov dst src =>
      st.setReg dst (st.evalOperand src)
  | .readfirstlane dst src =>
      match st.evalOperand src with
      | .exact v   => st.setReg dst (.exact (laneVecConst (v ⟨0, by decide⟩)))
      | .shifted v => st.setReg dst (.shifted (laneVecConst (v ⟨0, by decide⟩)))
      | .top       => st.setReg dst .top
  | .binOp op dst a b =>
      st.setReg dst (evalAbsAmdBinOp st.alignBits op (st.evalOperand a) (st.evalOperand b))
  | .triOp op dst a b c =>
      st.setReg dst (evalAbsAmdTriOp op (st.evalOperand a) (st.evalOperand b) (st.evalOperand c))
  | .cmp isCmpx op signed dstMask a b =>
      match st.masks, st.evalOperand a, st.evalOperand b with
      | some ms, .exact va, .exact vb =>
          let dummy : AmdWaveState := { ms.toDummyWave with
            vregs := fun i => if i == 0 then some va else if i == 1 then some vb else none }
          let st' := stepAmdInstr dummy (.cmp isCmpx op signed dstMask (.reg ⟨.vgpr, 0⟩) (.reg ⟨.vgpr, 1⟩))
          { st with masks := some (AbsAmdMaskState.ofWave st') }
      | _, _, _ => { st with masks := none }
  | .movMask64 dst src =>
      match st.masks with
      | some ms => { st with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave (.movMask64 dst src))) }
      | none    => st
  | .movExecHalf isHi val =>
      match st.masks with
      | some ms => { st with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave (.movExecHalf isHi val))) }
      | none    => st
  | .saveExecAnd saveDst predSrc =>
      match st.masks with
      | some ms => { st with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave (.saveExecAnd saveDst predSrc))) }
      | none    => st
  | .notMask64 dst src =>
      match st.masks with
      | some ms => { st with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave (.notMask64 dst src))) }
      | none    => st
  | .maskBinOp op dst a b =>
      match st.masks with
      | some ms => { st with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave (.maskBinOp op dst a b))) }
      | none    => st
  | .dsMem _ _ kind _ _ dstInv? =>
      match kind, dstInv? with
      | .load, some rng | .atomic, some rng => st.invRange rng
      | _, _ => st
  | .globalMem _ _ isStore _ _ dstInv? =>
      if !isStore then match dstInv? with | some rng => st.invRange rng | none => st
      else st
  | .laneShuffle op dst src idx idx2 =>
      let res : AbsLaneVal 64 :=
        match st.evalOperand src with
        | .exact vs =>
            let vi?  := match st.evalOperand idx  with | .exact v => some v | _ => none
            let vi2? := match st.evalOperand idx2 with | .exact v => some v | _ => none
            match evalAmdShuffle op vs vi? vi2? with
            | some r => .exact r
            | none   => .top
        | _ => .top
      st.setReg dst res
  | .permlaneSwap is32 dst src =>
      match st.evalOperand (.reg dst), st.evalOperand (.reg src) with
      | .exact vd, .exact vs =>
          let (vd', vs') := evalPermlaneSwap is32 vd vs
          (st.setReg dst (.exact vd')).setReg src (.exact vs')
      | _, _ => (st.setReg dst .top).setReg src .top
  | .invalidate rng => st.invRange rng

private theorem AbsAmdState.setReg_alignBits (st : AbsAmdState) (r : AmdReg) (v : AbsLaneVal 64) :
    (st.setReg r v).alignBits = st.alignBits := by
  cases r with
  | mk kind _ => cases kind <;> rfl

private theorem AbsAmdState.invRange_alignBits (st : AbsAmdState) (rng : AmdRegRange) :
    (st.invRange rng).alignBits = st.alignBits := by
  cases rng with
  | mk kind _ _ => cases kind <;> rfl

theorem stepAbsAmdInstr_alignBits (st : AbsAmdState) (ins : AmdInstr) :
    (stepAbsAmdInstr st ins).alignBits = st.alignBits := by
  cases ins <;> dsimp only [stepAbsAmdInstr]
  all_goals repeat split
  all_goals first
    | rfl
    | exact AbsAmdState.setReg_alignBits _ _ _
    | exact AbsAmdState.invRange_alignBits _ _
    | simp [AbsAmdState.setReg_alignBits]

/-- **Single-Step Abstract Soundness Theorem (AMDGPU CDNA3 & CDNA4):**
    `stepAbsAmdInstr` soundly over-approximates exact 64-lane `stepAmdInstr` for every
    `2^alignBits`-aligned runtime base offset. -/
theorem stepAbsAmdInstr_sound (abs : AbsAmdState) (dyn : AmdWaveState)
    (base : UInt32) (ins : AmdInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (stepAbsAmdInstr abs ins).Concretizes base (stepAmdInstr dyn ins) := by
  have hmaskStep :
      ∀ (insM : AmdInstr),
      (match insM with
       | .movMask64 _ _ | .movExecHalf _ _ | .saveExecAnd _ _ | .notMask64 _ _ | .maskBinOp _ _ _ _ => True
       | _ => False) →
      (match abs.masks with
       | some ms => { abs with masks := some (AbsAmdMaskState.ofWave (stepAmdInstr ms.toDummyWave insM)) }
       | none => abs).Concretizes base (stepAmdInstr dyn insM) := by
    intro insM hM
    have hm := hrel.2.2
    cases hms : abs.masks with
    | none =>
        cases dyn with
        | mk dv ds de dse dsg =>
            have h := stepAmdInstr_masks_indep_regs dv ds dv ds de dse dsg insM hM
            refine ⟨fun i => ?_, fun i => ?_, ?_⟩
            · rw [h.1]; exact hrel.1 i
            · rw [h.2.1]; exact hrel.2.1 i
            · dsimp only [AbsAmdMaskConcretizes]; rw [hms]; trivial
    | some ms =>
        rw [hms] at hm
        cases dyn with
        | mk dv ds de dse dsg =>
            dsimp only [AbsAmdMaskConcretizes] at hm
            rcases hm with ⟨rfl, rfl, rfl⟩
            have h := stepAmdInstr_masks_indep_regs dv ds (fun _ => none) (fun _ => none)
              ms.execMask ms.savedExec ms.sgprMasks insM hM
            refine ⟨fun i => ?_, fun i => ?_, ?_⟩
            · rw [h.1]; exact hrel.1 i
            · rw [h.2.1]; exact hrel.2.1 i
            · exact ⟨h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩
  cases ins with
  | label _ | branch _ | mfma | bufferLoadLds | nop => exact hrel
  | scratch isLoad dstInv? =>
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      by_cases hld : isLoad = true
      · simp only [hld, ite_true]
        cases dstInv? with
        | none => exact hrel
        | some rng => exact AbsAmdState.concretizes_invRange hrel rng
      · simp only [hld, Bool.false_eq_true, ite_false]; exact hrel
  | mbcntLo dst =>
      exact AbsAmdState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | mbcntHi dst src2 =>
      have hs := abs.evalOperand_sound dyn base src2 hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases hea : abs.evalOperand src2 with
      | top => cases dyn.evalOperand src2 <;> exact AbsAmdState.concretizes_setReg hrel dst .top _ trivial
      | exact v2 => rw [hea] at hs; rw [abs_exact_eq hs]; exact AbsAmdState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      | shifted v2 =>
          rw [hea] at hs; rw [abs_shifted_eq hs]
          exact AbsAmdState.concretizes_setReg hrel dst _ _ (fun l => by dsimp only; rw [uint32_add_assoc, uint32_add_comm base, ← uint32_add_assoc])
  | mov dst src =>
      exact AbsAmdState.concretizes_setReg hrel dst _ _ (abs.evalOperand_sound dyn base src hrel)
  | readfirstlane dst src =>
      have hs := abs.evalOperand_sound dyn base src hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases hea : abs.evalOperand src with
      | top => cases dyn.evalOperand src <;> exact AbsAmdState.concretizes_setReg hrel dst .top _ trivial
      | exact v => rw [hea] at hs; rw [abs_exact_eq hs]; exact AbsAmdState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      | shifted v => rw [hea] at hs; rw [abs_shifted_eq hs]; exact AbsAmdState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | binOp op dst a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases hda : dyn.evalOperand a <;> cases hdb : dyn.evalOperand b <;>
      (rw [hda] at ha; rw [hdb] at hb;
       exact AbsAmdState.concretizes_setReg hrel dst _ _
         (evalAbsAmdBinOp_sound abs.alignBits op _ _ _ _ base hbits halign ha hb))
  | triOp op dst a b c =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hc := abs.evalOperand_sound dyn base c hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases hda : dyn.evalOperand a <;> cases hdb : dyn.evalOperand b <;> cases hdc : dyn.evalOperand c <;>
      (rw [hda] at ha; rw [hdb] at hb; rw [hdc] at hc;
       exact AbsAmdState.concretizes_setReg hrel dst _ _
         (evalAbsAmdTriOp_sound op _ _ _ _ _ _ base ha hb hc))
  | cmp isCmpx op signed dstMask a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hm := hrel.2.2
      have hcmpNone : ({ abs with masks := none }).Concretizes base
          (stepAmdInstr dyn (.cmp isCmpx op signed dstMask a b)) := by
        dsimp only [stepAmdInstr]
        cases dyn.evalOperand a <;> cases dyn.evalOperand b
        all_goals first
          | (by_cases hne : (dstMask != "exec") = true
             · simp only [hne, ite_true]; exact ⟨hrel.1, hrel.2.1, trivial⟩
             · simp only [hne, Bool.false_eq_true, ite_false]; exact ⟨hrel.1, hrel.2.1, trivial⟩)
          | (cases isCmpx with
             | false => exact ⟨hrel.1, hrel.2.1, trivial⟩
             | true =>
                 by_cases hne : (dstMask != "exec") = true
                 · simp only [hne, ite_true]; exact ⟨hrel.1, hrel.2.1, trivial⟩
                 · simp only [hne, Bool.false_eq_true, ite_false]; exact ⟨hrel.1, hrel.2.1, trivial⟩)
      dsimp only [stepAbsAmdInstr]
      cases hms : abs.masks with
      | none => exact hcmpNone
      | some ms =>
          rw [hms] at hm
          rcases hm with ⟨he, hs, hg⟩
          cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b
          all_goals try exact hcmpNone
          rw [hea] at ha; rw [heb] at hb
          dsimp only [stepAmdInstr]
          rw [abs_exact_eq ha, abs_exact_eq hb]
          dsimp only [AbsAmdMaskState.ofWave, AbsAmdMaskState.toDummyWave,
                      AmdWaveState.evalOperand, AmdWaveState.getReg]
          cases isCmpx with
          | false => exact ⟨hrel.1, hrel.2.1, by simp [AbsAmdMaskConcretizes, he, hs, hg]⟩
          | true =>
              by_cases hne : (dstMask != "exec") = true <;>
              simp only [hne, Bool.false_eq_true, ite_true, ite_false] <;>
              exact ⟨hrel.1, hrel.2.1, by simp [AbsAmdMaskConcretizes, he, hs, hg]⟩
  | movMask64 dst src => exact hmaskStep (.movMask64 dst src) trivial
  | movExecHalf isHi val => exact hmaskStep (.movExecHalf isHi val) trivial
  | saveExecAnd saveDst predSrc => exact hmaskStep (.saveExecAnd saveDst predSrc) trivial
  | notMask64 dst src => exact hmaskStep (.notMask64 dst src) trivial
  | maskBinOp op dst a b => exact hmaskStep (.maskBinOp op dst a b) trivial
  | dsMem _ _ kind _ _ dstInv? =>
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases kind with
      | store => exact hrel
      | load | atomic =>
          cases dstInv? with
          | none => exact hrel
          | some rng => exact AbsAmdState.concretizes_invRange hrel rng
  | globalMem _ _ isStore _ _ dstInv? =>
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      by_cases hld : (!isStore) = true
      · simp only [hld, ite_true]
        cases dstInv? with
        | none => exact hrel
        | some rng => exact AbsAmdState.concretizes_invRange hrel rng
      · simp only [hld, Bool.false_eq_true, ite_false]; exact hrel
  | laneShuffle op dst src idx idx2 =>
      have hs := abs.evalOperand_sound dyn base src hrel
      have hi := abs.evalOperand_sound dyn base idx hrel
      have hi2 := abs.evalOperand_sound dyn base idx2 hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases hds : dyn.evalOperand src with
      | none =>
          rw [hds] at hs
          apply AbsAmdState.concretizes_setReg hrel dst
          cases has : abs.evalOperand src with
          | exact _ => rw [has] at hs; simp [AbsLaneVal.Concretizes] at hs
          | shifted _ => simp [AbsLaneVal.Concretizes]
          | top => simp [AbsLaneVal.Concretizes]
      | some ds =>
          rw [hds] at hs
          apply AbsAmdState.concretizes_setReg hrel dst
          cases has : abs.evalOperand src with
          | top => simp [AbsLaneVal.Concretizes]
          | shifted _ => simp [AbsLaneVal.Concretizes]
          | exact vs =>
              rw [has] at hs
              simp only [AbsLaneVal.Concretizes] at hs
              have hseq : ds = vs := funext hs
              subst hseq
              cases hai : abs.evalOperand idx with
              | exact vi =>
                  rw [hai] at hi
                  cases hdi : dyn.evalOperand idx with
                  | none => rw [hdi] at hi; simp [AbsLaneVal.Concretizes] at hi
                  | some di =>
                      rw [hdi] at hi
                      simp only [AbsLaneVal.Concretizes] at hi
                      have hieq : di = vi := funext hi
                      subst hieq
                      cases hai2 : abs.evalOperand idx2 with
                      | exact vi2 =>
                          rw [hai2] at hi2
                          cases hdi2 : dyn.evalOperand idx2 with
                          | none => rw [hdi2] at hi2; simp [AbsLaneVal.Concretizes] at hi2
                          | some di2 =>
                              rw [hdi2] at hi2
                              simp only [AbsLaneVal.Concretizes] at hi2
                              have hi2eq : di2 = vi2 := funext hi2
                              subst hi2eq
                              dsimp only
                              cases hres : evalAmdShuffle op ds (some di) (some di2) with
                              | none => simp [AbsLaneVal.Concretizes]
                              | some res => intro l; rfl
                      | shifted _ | top =>
                          cases op <;> simp [evalAmdShuffle, AbsLaneVal.Concretizes]
                          · rename_i li?; cases li? <;> simp
              | shifted _ | top =>
                  cases hai2 : abs.evalOperand idx2 with
                  | exact vi2 =>
                      cases op <;> simp [evalAmdShuffle, AbsLaneVal.Concretizes]
                      · rename_i li?; cases li? <;> simp
                  | shifted _ | top =>
                      cases op <;> simp [evalAmdShuffle, AbsLaneVal.Concretizes]
                      · rename_i li?; cases li? <;> simp
  | permlaneSwap is32 dst src =>
      have hd := abs.evalOperand_sound dyn base (.reg dst) hrel
      have hs := abs.evalOperand_sound dyn base (.reg src) hrel
      dsimp only [stepAbsAmdInstr, stepAmdInstr]
      cases had : abs.evalOperand (.reg dst) with
      | exact vd =>
          cases has : abs.evalOperand (.reg src) with
          | exact vs =>
              rw [had] at hd; rw [has] at hs
              cases hdd : dyn.evalOperand (.reg dst) with
              | none => rw [hdd] at hd; simp [AbsLaneVal.Concretizes] at hd
              | some dd =>
                  cases hds : dyn.evalOperand (.reg src) with
                  | none => rw [hds] at hs; simp [AbsLaneVal.Concretizes] at hs
                  | some ds =>
                      rw [hdd] at hd; rw [hds] at hs
                      simp only [AbsLaneVal.Concretizes] at hd hs
                      have hdeq : dd = vd := funext hd
                      have hseq : ds = vs := funext hs
                      subst hdeq; subst hseq
                      refine AbsAmdState.concretizes_setReg
                        (AbsAmdState.concretizes_setReg hrel dst _ _ (by simp [AbsLaneVal.Concretizes]))
                        src _ _ (by simp [AbsLaneVal.Concretizes])
          | shifted _ | top =>
              cases dyn.evalOperand (.reg dst) <;> cases dyn.evalOperand (.reg src) <;>
                exact AbsAmdState.concretizes_setReg
                  (AbsAmdState.concretizes_setReg hrel dst _ _ (by simp [AbsLaneVal.Concretizes]))
                  src _ _ (by simp [AbsLaneVal.Concretizes])
      | shifted _ | top =>
          cases dyn.evalOperand (.reg dst) <;> cases dyn.evalOperand (.reg src) <;>
            exact AbsAmdState.concretizes_setReg
              (AbsAmdState.concretizes_setReg hrel dst _ _ (by simp [AbsLaneVal.Concretizes]))
              src _ _ (by simp [AbsLaneVal.Concretizes])
  | invalidate rng =>
      exact AbsAmdState.concretizes_invRange hrel rng

/-- Fail-closed executable abstract verifier for parsed AMDGPU ASTs (`List AmdInstr`). -/
def checkAmdAstBcf (arch : AmdGpuArch) : AbsAmdState → List AmdInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .dsMem _ w kind addrOp offs _ =>
            let mask := st.effExecMask
            match offs with
            | [o0, o1] =>
                if (mask &&& fullWaveMask64) == 0 then true
                else
                  match st.evalOperand addrOp with
                  | .exact va =>
                      (fastMaskedAmdDualLdsStats arch kind w mask
                        (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1
                  | .shifted va =>
                      (fastMaskedAmdDualLdsStats arch kind w mask
                        (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1 &&
                      (List.finRange 64).all (fun l =>
                        decide (amdSiteAddrFn va o0 l < 2 ^ 31) &&
                        decide (amdSiteAddrFn va o1 l < 2 ^ 31))
                  | .top => false
            | _ =>
                if isAtMostOneLane64 mask then true
                else
                  match st.evalOperand addrOp with
                  | .exact va =>
                      offs.all fun off =>
                        (fastMaskedAmdLdsStats arch kind w mask (amdSiteAddrFn va off)).1
                  | .shifted va =>
                      offs.all fun off =>
                        (fastMaskedAmdLdsStats arch kind w mask (amdSiteAddrFn va off)).1 &&
                        (List.finRange 64).all (fun l => decide (amdSiteAddrFn va off l < 2 ^ 31))
                  | .top => false
        | _ => true
      okHere && checkAmdAstBcf arch (stepAbsAmdInstr st ins) rest

private def checkAmdSingleOffsOk (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (offsL : List Nat) (absMask : Nat) (absAddr : AbsLaneVal 64) : Bool :=
  if isAtMostOneLane64 absMask then true
  else match absAddr with
    | .exact va => offsL.all fun off => (fastMaskedAmdLdsStats arch kind w absMask (amdSiteAddrFn va off)).1
    | .shifted va => offsL.all fun off =>
        (fastMaskedAmdLdsStats arch kind w absMask (amdSiteAddrFn va off)).1 &&
        (List.finRange 64).all (fun l => decide (amdSiteAddrFn va off l < 2 ^ 31))
    | .top => false

private def checkAmdDsSiteOk (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (offs : List Nat) (absMask : Nat) (absAddr : AbsLaneVal 64) : Bool :=
  match offs with
  | [o0, o1] =>
      if (absMask &&& fullWaveMask64) == 0 then true
      else match absAddr with
        | .exact va => (fastMaskedAmdDualLdsStats arch kind w absMask (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1
        | .shifted va =>
            (fastMaskedAmdDualLdsStats arch kind w absMask (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1 &&
            (List.finRange 64).all (fun l => decide (amdSiteAddrFn va o0 l < 2 ^ 31) && decide (amdSiteAddrFn va o1 l < 2 ^ 31))
        | .top => false
  | _ => checkAmdSingleOffsOk arch kind w offs absMask absAddr

private def amdDsSiteGoal (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (offs : List Nat) (dynMask : Nat) : Option LaneVec64 → Prop
  | some d =>
      match offs with
      | [o0, o1] => MaskedAmdDualLdsConflictFree arch kind w dynMask (amdSiteAddrFn d o0) (amdSiteAddrFn d o1)
      | _ => ∀ off ∈ offs, MaskedAmdLdsConflictFree arch kind w dynMask (amdSiteAddrFn d off)
  | none => True

private theorem checkAmdDsSiteBcf_sound (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (offs : List Nat) (dynMask absMask : Nat) (absAddr : AbsLaneVal 64)
    (dynAddr : Option LaneVec64) (base : UInt32)
    (h256 : base.toNat % 256 = 0) (hbase : base.toNat < 2 ^ 31)
    (hmaskMono : ∀ l, laneActive64 dynMask l = true → laneActive64 absMask l = true)
    (hhere : checkAmdDsSiteOk arch kind w offs absMask absAddr = true)
    (hop : absAddr.Concretizes base dynAddr) :
    amdDsSiteGoal arch kind w offs dynMask dynAddr := by
  unfold checkAmdDsSiteOk at hhere
  unfold amdDsSiteGoal
  cases dynAddr with
  | none => trivial
  | some d =>
      have hsingleList : ∀ (offsL : List Nat),
          checkAmdSingleOffsOk arch kind w offsL absMask absAddr = true →
          ∀ off ∈ offsL, MaskedAmdLdsConflictFree arch kind w dynMask (amdSiteAddrFn d off) := by
        intro offsL hok off hoff
        unfold checkAmdSingleOffsOk at hok
        apply maskedAmdLdsConflictFree_mono arch kind w dynMask absMask _ hmaskMono
        by_cases hone : isAtMostOneLane64 absMask = true
        · exact maskedAmdLdsConflictFree_of_isAtMostOneLane64 arch kind w _ _ hone
        · simp only [hone, Bool.false_eq_true, ite_false] at hok
          cases absAddr with
          | top => cases hok
          | exact va =>
              rw [List.all_eq_true] at hok; rw [funext hop]
              exact (fastMaskedAmdLdsStats_bcf_iff arch kind w _ _).mp (hok off hoff)
          | shifted va =>
              rw [List.all_eq_true] at hok
              have hpair := hok off hoff
              rw [Bool.and_eq_true] at hpair
              have hlt : ∀ l, amdSiteAddrFn va off l < 2 ^ 31 := by
                have h' := hpair.2
                simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, forall_const] at h'
                exact h'
              rw [funext hop]
              exact (maskedAmdLdsConflictFree_amdSite_shifted arch kind w _ va off base h256 hbase hlt).mpr
                ((fastMaskedAmdLdsStats_bcf_iff arch kind w _ _).mp hpair.1)
      cases offs with
      | nil => intro _ h; cases h
      | cons o0 tl =>
          cases tl with
          | nil => exact hsingleList [o0] hhere
          | cons o1 tl2 =>
              cases tl2 with
              | nil =>
                  dsimp only at hhere ⊢
                  apply maskedAmdDualLdsConflictFree_mono arch kind w dynMask absMask _ _ hmaskMono
                  by_cases hemp : ((absMask &&& fullWaveMask64) == 0) = true
                  · exact maskedAmdDualLdsConflictFree_of_emptyMask64 arch kind w _ _ _ hemp
                  · simp only [hemp, Bool.false_eq_true, ite_false] at hhere
                    cases absAddr with
                    | top => cases hhere
                    | exact va =>
                        rw [funext hop]
                        exact (fastMaskedAmdDualLdsStats_bcf_iff arch kind w _ _ _).mp hhere
                    | shifted va =>
                        rw [Bool.and_eq_true] at hhere
                        have hlt : ∀ l, amdSiteAddrFn va o0 l < 2 ^ 31 ∧ amdSiteAddrFn va o1 l < 2 ^ 31 := by
                          have h' := hhere.2
                          simp only [List.all_eq_true, List.mem_finRange, Bool.and_eq_true,
                                     decide_eq_true_eq, forall_const] at h'
                          exact h'
                        rw [funext hop]
                        exact (maskedAmdDualLdsConflictFree_amdSite_shifted arch kind w _ va o0 o1
                          base h256 hbase (fun l => (hlt l).1) (fun l => (hlt l).2)).mpr
                          ((fastMaskedAmdDualLdsStats_bcf_iff arch kind w _ _ _).mp hhere.1)
              | cons o2 tail => exact hsingleList (o0 :: o1 :: o2 :: tail) hhere

/-- **End-to-End Soundness Theorem for Parsed AMDGPU ASTs (`checkAmdAstBcf_sound`):**
    If `checkAmdAstBcf arch abs prog = true` (with `8 ≤ abs.alignBits ≤ 31`, e.g., 256B alignment
    covering both CDNA3 and CDNA4), then for EVERY `2^alignBits`-aligned runtime base offset
    `base : UInt32` (`< 2 GiB`) and EVERY dynamic wavefront state `dyn` concretizing `abs`,
    EVERY `dsMem` instruction reached during exact 64-lane AMDGPU execution provably satisfies
    `MaskedAmdLdsConflictFree` (or `MaskedAmdDualLdsConflictFree` for dual-offset ops). -/
theorem checkAmdAstBcf_sound (arch : AmdGpuArch) (abs : AbsAmdState) (prog : List AmdInstr)
    (hlo : 8 ≤ abs.alignBits) (hhi : abs.alignBits ≤ 31)
    (hchk : checkAmdAstBcf arch abs prog = true) :
    ∀ (base : UInt32), base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (dyn : AmdWaveState), abs.Concretizes base dyn →
      AllSlicedSitesBcf arch dyn prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase dyn hrel
      simp only [checkAmdAstBcf, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      unfold AllSlicedSitesBcf
      constructor
      · cases ins with
        | dsMem _ w kind addrOp offs _ =>
            exact checkAmdDsSiteBcf_sound arch kind w offs _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase
              (abs.effExecMask_mono dyn base hrel) hhere
              (abs.evalOperand_sound dyn base addrOp hrel)
        | _ => trivial
      · have hbits' : (stepAbsAmdInstr abs ins).alignBits = abs.alignBits :=
          stepAbsAmdInstr_alignBits abs ins
        exact ih (stepAbsAmdInstr abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase (stepAmdInstr dyn ins)
          (stepAbsAmdInstr_sound abs dyn base ins (by omega) halign hrel)

/-! ### 5. Sharp GCD-Reduced Affine-Loop Lifting Theorems (`∀ k : Nat`) -/

/-- Exact minimal affine loop period modulo 128B for NVIDIA SMEM (`128 / gcd(128, stride)`). -/
def ptxAffinePeriod (stride : Nat) : Nat :=
  128 / Nat.gcd 128 stride

/-- Exact minimal affine loop period modulo 256B for AMD CDNA3+CDNA4 LDS (`256 / gcd(256, stride)`). -/
def amdAffinePeriod (stride : Nat) : Nat :=
  256 / Nat.gcd 256 stride

private theorem period_pos (M stride : Nat) (hM : 0 < M) : 0 < M / Nat.gcd M stride :=
  Nat.div_gcd_pos_of_pos_left stride hM

private theorem period_mul_stride (M stride : Nat) :
    (M / Nat.gcd M stride) * stride = M * (stride / Nat.gcd M stride) := by
  have h1 : Nat.gcd M stride * (M / Nat.gcd M stride) = M :=
    Nat.mul_div_cancel' (Nat.gcd_dvd_left M stride)
  have h2 : Nat.gcd M stride * (stride / Nat.gcd M stride) = stride :=
    Nat.mul_div_cancel' (Nat.gcd_dvd_right M stride)
  calc (M / Nat.gcd M stride) * stride
      = (M / Nat.gcd M stride) * (Nat.gcd M stride * (stride / Nat.gcd M stride)) :=
          congrArg ((M / Nat.gcd M stride) * ·) h2.symm
    _ = (Nat.gcd M stride * (M / Nat.gcd M stride)) * (stride / Nat.gcd M stride) := by ac_rfl
    _ = M * (stride / Nat.gcd M stride) := by rw [h1]

private theorem affine_period_decomp {n : Nat} (M stride k : Nat) (base : Fin n → Nat) :
    (fun l => base l + k * stride) =
      (fun l => (base l + (k % (M / Nat.gcd M stride)) * stride) +
        M * ((k / (M / Nat.gcd M stride)) * (stride / Nat.gcd M stride))) := by
  let P := M / Nat.gcd M stride
  have hk : k = k % P + P * (k / P) := by have := Nat.div_add_mod k P; omega
  have hPs : P * stride = M * (stride / Nat.gcd M stride) := period_mul_stride M stride
  funext l
  calc base l + k * stride
      = base l + (k % P + P * (k / P)) * stride := by rw [← hk]
    _ = base l + ((k % P) * stride + (P * (k / P)) * stride) := by rw [Nat.add_mul]
    _ = (base l + (k % P) * stride) + (k / P) * (P * stride) := by rw [Nat.add_assoc]; congr 1; ac_rfl
    _ = (base l + (k % P) * stride) + M * ((k / P) * (stride / Nat.gcd M stride)) := by rw [hPs]; congr 1; ac_rfl

/-- **Sharp GCD Affine-Loop Periodicity (NVIDIA SMEM):**
    Checking `k < 128 / Nat.gcd 128 stride` proves `MaskedBankConflictFree` for **ALL `k : Nat`**. -/
theorem maskedBankConflictFree_affine_forall_k_gcd (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (base : Fin 32 → Nat) (stride : Nat)
    (hper : ∀ k < ptxAffinePeriod stride,
      MaskedBankConflictFree kind w mask (fun l => base l + k * stride)) :
    ∀ k : Nat, MaskedBankConflictFree kind w mask (fun l => base l + k * stride) := by
  intro k
  rw [affine_period_decomp 128 stride k base, maskedBankConflictFree_add_const_mul_128]
  exact hper (k % ptxAffinePeriod stride) (Nat.mod_lt k (period_pos 128 stride (by decide)))

/-- Executable GCD-period certificate helper for NVIDIA SMEM (`k ∈ [0, 128 / gcd(128, stride))`). -/
theorem maskedBankConflictFree_affine_forall_k_of_checkGcd (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (base : Fin 32 → Nat) (stride : Nat)
    (hchk : (List.range (ptxAffinePeriod stride)).all
      (fun k => (fastMaskedBankStats kind w mask (fun l => base l + k * stride)).1) = true) :
    ∀ k : Nat, MaskedBankConflictFree kind w mask (fun l => base l + k * stride) := by
  apply maskedBankConflictFree_affine_forall_k_gcd kind w mask base stride
  intro k hk
  rw [List.all_eq_true] at hchk
  exact (fastMaskedBankStats_bcf_iff kind w mask _).mp (hchk k (List.mem_range.mpr hk))

/-- **Sharp GCD Affine-Loop Periodicity (AMD CDNA3 + CDNA4 LDS):**
    Checking `k < 256 / Nat.gcd 256 stride` proves `MaskedAmdLdsConflictFree` for **ALL `k : Nat`**
    on BOTH `cdna3` and `cdna4`. -/
theorem maskedAmdLdsConflictFree_affine_forall_k_gcd (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (base : Fin 64 → Nat) (stride : Nat)
    (hper : ∀ k < amdAffinePeriod stride,
      MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride)) :
    ∀ k : Nat, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride) := by
  intro k
  rw [affine_period_decomp 256 stride k base, maskedAmdLdsConflictFree_add_const_mul_256]
  exact hper (k % amdAffinePeriod stride) (Nat.mod_lt k (period_pos 256 stride (by decide)))

/-- Executable GCD-period certificate helper for AMD CDNA3+CDNA4 LDS. -/
theorem maskedAmdLdsConflictFree_affine_forall_k_of_checkGcd (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (base : Fin 64 → Nat) (stride : Nat)
    (hchk : (List.range (amdAffinePeriod stride)).all
      (fun k => (fastMaskedAmdLdsStats arch kind w mask (fun l => base l + k * stride)).1) = true) :
    ∀ k : Nat, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride) := by
  apply maskedAmdLdsConflictFree_affine_forall_k_gcd arch kind w mask base stride
  intro k hk
  rw [List.all_eq_true] at hchk
  exact (fastMaskedAmdLdsStats_bcf_iff arch kind w mask _).mp (hchk k (List.mem_range.mpr hk))

/-- **Sharp GCD Affine-Loop Periodicity (AMD Dual-Offset `ds_read2*`/`ds_write2*`):** -/
theorem maskedAmdDualLdsConflictFree_affine_forall_k_gcd (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (base0 base1 : Fin 64 → Nat) (stride : Nat)
    (hper : ∀ k < amdAffinePeriod stride,
      MaskedAmdDualLdsConflictFree arch kind w mask
        (fun l => base0 l + k * stride) (fun l => base1 l + k * stride)) :
    ∀ k : Nat, MaskedAmdDualLdsConflictFree arch kind w mask
      (fun l => base0 l + k * stride) (fun l => base1 l + k * stride) := by
  intro k
  rw [affine_period_decomp 256 stride k base0, affine_period_decomp 256 stride k base1,
      maskedAmdDualLdsConflictFree_add_const_mul_256]
  exact hper (k % amdAffinePeriod stride) (Nat.mod_lt k (period_pos 256 stride (by decide)))

/-! #### AST-Level Affine-Loop Soundness (`∀ k : Nat` over Parsed Loop Bodies) -/

/-- Executable checker for a parsed NVPTX loop body with induction register `ivReg` carrying
    `base + k * stride`: checks `r ∈ [0, 128 / Nat.gcd 128 stride)` once. -/
def checkPtxAffineLoopAstBcf (absInit : AbsPtxState) (ivReg : String)
    (stride : Nat) (body : List PtxInstr) : Bool :=
  (List.range (ptxAffinePeriod stride)).all fun r =>
    let stR := { absInit.setReg ivReg (.shifted (laneVec32Const (UInt32.ofNat (r * stride))))
                 with alignBits := 7 }
    checkPtxAstBcf stR body

/-- Predicate asserting an abstract PTX state contains no `base`-dependent (`shifted`) values
    outside `ivReg` (e.g., `AbsPtxState.init` or any exact initial register map). -/
def AbsPtxState.BaseIndependentExcept (abs : AbsPtxState) (ivReg : String) : Prop :=
  ∀ r : String, r ≠ ivReg →
    match abs.regs r with
    | .shifted _ => False
    | _ => True

/-- **AST-Level Affine-Loop Soundness Theorem (NVPTX):**
    Checking `checkPtxAffineLoopAstBcf absInit ivReg stride body = true` over the finite GCD
    period `r ∈ [0, 128 / Nat.gcd 128 stride)` proves `AllPtxSitesBcf` for **ALL loop iterations
    `k : Nat`** and **ALL 128B-aligned runtime bases `base : UInt32`** (`base + k * stride < 2^31`). -/
theorem checkPtxAffineLoopAstBcf_sound (absInit : AbsPtxState) (ivReg : String)
    (stride : Nat) (body : List PtxInstr)
    (hindep : absInit.BaseIndependentExcept ivReg)
    (hchk : checkPtxAffineLoopAstBcf absInit ivReg stride body = true) :
    ∀ (k : Nat) (base : UInt32),
      base.toNat % 128 = 0 →
      base.toNat + k * stride < 2 ^ 31 →
      ∀ (dyn0 : PtxWarpState),
        absInit.Concretizes base dyn0 →
        AllPtxSitesBcf (dyn0.setReg ivReg (some (laneVec32Const (base + UInt32.ofNat (k * stride))))) body := by
  intro k base halign hbound dyn0 hrel0
  let P := ptxAffinePeriod stride
  let r := k % P
  let q := k / P
  have hPpos : 0 < P := period_pos 128 stride (by decide)
  have hrLt : r < P := Nat.mod_lt k hPpos
  have hkEq : k = r + P * q := by
    dsimp only [r, q]
    have := Nat.div_add_mod k P
    omega
  have hPs : P * stride = 128 * (stride / Nat.gcd 128 stride) := period_mul_stride 128 stride
  have hPqStride : (P * q) * stride = 128 * (q * (stride / Nat.gcd 128 stride)) := by
    calc (P * q) * stride = q * (P * stride) := by ac_rfl
      _ = q * (128 * (stride / Nat.gcd 128 stride)) := by rw [hPs]
      _ = 128 * (q * (stride / Nat.gcd 128 stride)) := by ac_rfl
  have hkStride : k * stride = r * stride + (P * q) * stride := by
    calc k * stride = (r + P * q) * stride := by rw [← hkEq]
      _ = r * stride + (P * q) * stride := Nat.add_mul r (P * q) stride
  let base' : UInt32 := base + UInt32.ofNat ((P * q) * stride)
  have hPqLt : (P * q) * stride < 2 ^ 32 := by omega
  have hbase'ToNat : base'.toNat = base.toNat + (P * q) * stride := by
    dsimp only [base']
    rw [UInt32.toNat_add, UInt32.toNat_ofNat', Nat.mod_eq_of_lt hPqLt]
    exact Nat.mod_eq_of_lt (by omega)
  have hbase'Lt : base'.toNat < 2 ^ 31 := by omega
  have hbase'Align : base'.toNat % 2 ^ 7 = 0 := by
    rw [hbase'ToNat, hPqStride]
    have : (2 : Nat) ^ 7 = 128 := by decide
    rw [this]
    omega
  have hivEq : UInt32.ofNat (r * stride) + base' = base + UInt32.ofNat (k * stride) := by
    apply UInt32.toNat.inj
    have hrLt32 : r * stride < 2 ^ 32 := by omega
    have hkLt32 : k * stride < 2 ^ 32 := by omega
    rw [UInt32.toNat_add, hbase'ToNat, UInt32.toNat_add, UInt32.toNat_ofNat', UInt32.toNat_ofNat',
        Nat.mod_eq_of_lt hrLt32, Nat.mod_eq_of_lt hkLt32,
        Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    omega
  let stR : AbsPtxState :=
    { absInit.setReg ivReg (.shifted (laneVec32Const (UInt32.ofNat (r * stride)))) with alignBits := 7 }
  have hchkR : checkPtxAstBcf stR body = true := by
    unfold checkPtxAffineLoopAstBcf at hchk
    rw [List.all_eq_true] at hchk
    exact hchk r (List.mem_range.mpr hrLt)
  have hrelR : stR.Concretizes base'
      (dyn0.setReg ivReg (some (laneVec32Const (base + UInt32.ofNat (k * stride))))) := by
    refine ⟨fun reg => ?_, hrel0.2⟩
    dsimp only [stR, AbsPtxState.setReg, PtxWarpState.setReg]
    by_cases heq : (reg == ivReg) = true
    · simp only [heq, ite_true]
      intro _
      exact hivEq.symm
    · simp only [heq, Bool.false_eq_true, ite_false]
      have hne : reg ≠ ivReg := fun h => heq (beq_iff_eq.mpr h)
      have hind := hindep reg hne
      have hreg := hrel0.1 reg
      cases hab : absInit.regs reg with
      | top => trivial
      | exact v =>
          rw [hab] at hreg
          exact AbsLaneVal.concretizes_exact_indep base base' v _ hreg
      | shifted v => rw [hab] at hind; exact False.elim hind
  exact checkPtxAstBcf_sound stR body (Nat.le_refl 7) (by decide : 7 ≤ 31) hchkR base' hbase'Align hbase'Lt _ hrelR

/-- Executable checker for a parsed AMDGPU loop body with induction register `ivReg` carrying
    `base + k * stride`: checks `r ∈ [0, 256 / Nat.gcd 256 stride)` once (covers BOTH CDNA3 & CDNA4). -/
def checkAmdAffineLoopAstBcf (arch : AmdGpuArch) (absInit : AbsAmdState) (ivReg : AmdReg)
    (stride : Nat) (body : List AmdInstr) : Bool :=
  (List.range (amdAffinePeriod stride)).all fun r =>
    let stR := { absInit.setReg ivReg (.shifted (laneVecConst (UInt32.ofNat (r * stride))))
                 with alignBits := 8 }
    checkAmdAstBcf arch stR body

/-- Predicate asserting an abstract AMDGPU state contains no `base`-dependent (`shifted`) values
    outside `ivReg`. -/
def AbsAmdState.BaseIndependentExcept (abs : AbsAmdState) (ivReg : AmdReg) : Prop :=
  (∀ i : Nat, (ivReg.kind = .vgpr → i ≠ ivReg.idx) →
    match abs.vregs i with | .shifted _ => False | _ => True) ∧
  (∀ i : Nat, (ivReg.kind = .sgpr → i ≠ ivReg.idx) →
    match abs.sregs i with | .shifted _ => False | _ => True)

/-- **AST-Level Affine-Loop Soundness Theorem (AMDGPU CDNA3 & CDNA4):**
    Checking `checkAmdAffineLoopAstBcf arch absInit ivReg stride body = true` over the finite GCD
    period `r ∈ [0, 256 / Nat.gcd 256 stride)` proves `AllSlicedSitesBcf` for **ALL loop iterations
    `k : Nat`** and **ALL 256B-aligned runtime bases `base : UInt32`** (`base + k * stride < 2^31`). -/
theorem checkAmdAffineLoopAstBcf_sound (arch : AmdGpuArch) (absInit : AbsAmdState) (ivReg : AmdReg)
    (stride : Nat) (body : List AmdInstr)
    (hindep : absInit.BaseIndependentExcept ivReg)
    (hchk : checkAmdAffineLoopAstBcf arch absInit ivReg stride body = true) :
    ∀ (k : Nat) (base : UInt32),
      base.toNat % 256 = 0 →
      base.toNat + k * stride < 2 ^ 31 →
      ∀ (dyn0 : AmdWaveState),
        absInit.Concretizes base dyn0 →
        AllSlicedSitesBcf arch
          (dyn0.setReg ivReg (some (laneVecConst (base + UInt32.ofNat (k * stride))))) body := by
  intro k base halign hbound dyn0 hrel0
  let P := amdAffinePeriod stride
  let r := k % P
  let q := k / P
  have hPpos : 0 < P := period_pos 256 stride (by decide)
  have hrLt : r < P := Nat.mod_lt k hPpos
  have hkEq : k = r + P * q := by
    dsimp only [r, q]
    have := Nat.div_add_mod k P
    omega
  have hPs : P * stride = 256 * (stride / Nat.gcd 256 stride) := period_mul_stride 256 stride
  have hPqStride : (P * q) * stride = 256 * (q * (stride / Nat.gcd 256 stride)) := by
    calc (P * q) * stride = q * (P * stride) := by ac_rfl
      _ = q * (256 * (stride / Nat.gcd 256 stride)) := by rw [hPs]
      _ = 256 * (q * (stride / Nat.gcd 256 stride)) := by ac_rfl
  have hkStride : k * stride = r * stride + (P * q) * stride := by
    calc k * stride = (r + P * q) * stride := by rw [← hkEq]
      _ = r * stride + (P * q) * stride := Nat.add_mul r (P * q) stride
  let base' : UInt32 := base + UInt32.ofNat ((P * q) * stride)
  have hPqLt : (P * q) * stride < 2 ^ 32 := by omega
  have hbase'ToNat : base'.toNat = base.toNat + (P * q) * stride := by
    dsimp only [base']
    rw [UInt32.toNat_add, UInt32.toNat_ofNat', Nat.mod_eq_of_lt hPqLt]
    exact Nat.mod_eq_of_lt (by omega)
  have hbase'Lt : base'.toNat < 2 ^ 31 := by omega
  have hbase'Align : base'.toNat % 2 ^ 8 = 0 := by
    rw [hbase'ToNat, hPqStride]
    have : (2 : Nat) ^ 8 = 256 := by decide
    rw [this]
    omega
  have hivEq : UInt32.ofNat (r * stride) + base' = base + UInt32.ofNat (k * stride) := by
    apply UInt32.toNat.inj
    have hrLt32 : r * stride < 2 ^ 32 := by omega
    have hkLt32 : k * stride < 2 ^ 32 := by omega
    rw [UInt32.toNat_add, hbase'ToNat, UInt32.toNat_add, UInt32.toNat_ofNat', UInt32.toNat_ofNat',
        Nat.mod_eq_of_lt hrLt32, Nat.mod_eq_of_lt hkLt32,
        Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    omega
  let stR : AbsAmdState :=
    { absInit.setReg ivReg (.shifted (laneVecConst (UInt32.ofNat (r * stride)))) with alignBits := 8 }
  have hchkR : checkAmdAstBcf arch stR body = true := by
    unfold checkAmdAffineLoopAstBcf at hchk
    rw [List.all_eq_true] at hchk
    exact hchk r (List.mem_range.mpr hrLt)
  have hrelR : stR.Concretizes base'
      (dyn0.setReg ivReg (some (laneVecConst (base + UInt32.ofNat (k * stride))))) := by
    cases ivReg with
    | mk kind idx =>
        cases kind with
        | vgpr =>
            refine ⟨fun i => ?_, fun i => ?_, ?_⟩
            · dsimp only [stR, AbsAmdState.setReg, AmdWaveState.setReg]
              by_cases heq : (i == idx) = true
              · simp only [heq, ite_true]
                intro _; exact hivEq.symm
              · simp only [heq, Bool.false_eq_true, ite_false]
                have hne : i ≠ idx := fun h => heq (beq_iff_eq.mpr h)
                have hind := hindep.1 i (fun _ => hne)
                have hreg := hrel0.1 i
                cases hab : absInit.vregs i with
                | top => trivial
                | exact v =>
                    rw [hab] at hreg
                    exact AbsLaneVal.concretizes_exact_indep base base' v _ hreg
                | shifted v => rw [hab] at hind; exact False.elim hind
            · dsimp only [stR, AbsAmdState.setReg, AmdWaveState.setReg]
              have hind := hindep.2 i (fun h => by cases h)
              have hreg := hrel0.2.1 i
              cases hab : absInit.sregs i with
              | top => trivial
              | exact v =>
                  rw [hab] at hreg
                  exact AbsLaneVal.concretizes_exact_indep base base' v _ hreg
              | shifted v => rw [hab] at hind; exact False.elim hind
            · have hm := hrel0.2.2
              cases hms : absInit.masks with
              | none => simp [stR, AbsAmdState.setReg, AbsAmdMaskConcretizes, hms]
              | some ms =>
                  rw [hms] at hm
                  simpa [stR, AbsAmdState.setReg, AmdWaveState.setReg, AbsAmdMaskConcretizes, hms] using hm
        | sgpr =>
            refine ⟨fun i => ?_, fun i => ?_, ?_⟩
            · dsimp only [stR, AbsAmdState.setReg, AmdWaveState.setReg]
              have hind := hindep.1 i (fun h => by cases h)
              have hreg := hrel0.1 i
              cases hab : absInit.vregs i with
              | top => trivial
              | exact v =>
                  rw [hab] at hreg
                  exact AbsLaneVal.concretizes_exact_indep base base' v _ hreg
              | shifted v => rw [hab] at hind; exact False.elim hind
            · dsimp only [stR, AbsAmdState.setReg, AmdWaveState.setReg]
              by_cases heq : (i == idx) = true
              · simp only [heq, ite_true]
                intro _; exact hivEq.symm
              · simp only [heq, Bool.false_eq_true, ite_false]
                have hne : i ≠ idx := fun h => heq (beq_iff_eq.mpr h)
                have hind := hindep.2 i (fun _ => hne)
                have hreg := hrel0.2.1 i
                cases hab : absInit.sregs i with
                | top => trivial
                | exact v =>
                    rw [hab] at hreg
                    exact AbsLaneVal.concretizes_exact_indep base base' v _ hreg
                | shifted v => rw [hab] at hind; exact False.elim hind
            · have hm := hrel0.2.2
              cases hms : absInit.masks with
              | none => simp [stR, AbsAmdState.setReg, AbsAmdMaskConcretizes, hms]
              | some ms =>
                  rw [hms] at hm
                  simpa [stR, AbsAmdState.setReg, AmdWaveState.setReg, AbsAmdMaskConcretizes, hms] using hm
  exact checkAmdAstBcf_sound arch stR body (Nat.le_refl 8) (by decide : 8 ≤ 31) hchkR base' hbase'Align hbase'Lt _ hrelR

/-! ### 6. String-Free Indexed Certificate ASTs (`PtxCertInstr`, `AmdCertInstr`) for Fast Kernel `by decide` -/

/-! #### 6A. NVPTX String-Free Certificate AST (`Nat` Register & Predicate IDs) -/

/-- String-free NVPTX operand using `Nat` register IDs (zero `String` evaluation in `by decide`). -/
inductive PtxCertOperand where
  | reg (id : Nat)
  | lit (val : UInt32)
  | laneId
  | zero
  | unknown
  deriving Repr, BEq, DecidableEq

/-- String-free NVPTX predicate guard using `Nat` predicate IDs. -/
inductive PtxCertPredGuard where
  | none
  | pos (pid : Nat)
  | neg (pid : Nat)
  deriving Repr, BEq, DecidableEq

/-- String-free NVPTX certificate instruction AST for standalone `--emit-cert` proofs. -/
inductive PtxCertInstr where
  | mov (dst : Nat) (src : PtxCertOperand)
  | binOp (op : PtxBinOp) (dst : Nat) (a b : PtxCertOperand)
  | mad (dst : Nat) (a b c : PtxCertOperand)
  | lop3 (dst : Nat) (a b c : PtxCertOperand) (imm : Nat)
  | electSync (dstPred : Nat)
  | movPred (dst : Nat) (src : Nat)
  | movPredConst (dst : Nat) (val : Bool)
  | notPred (dst : Nat) (src : Nat)
  | predBinOp (op : PtxPredBinOp) (dst a b : Nat)
  | setp (op : PtxCmpOp) (signed : Bool) (dst : Nat) (dstNeg? : Option Nat) (a b : PtxCertOperand)
  | smemMem (width : AccessWidth) (kind : AccessKind) (guard : PtxCertPredGuard)
            (addr : PtxCertOperand) (offset : Int)
  | invalidate (dst : Nat)
  | nop
  deriving Repr, BEq, Inhabited

/-- Any injective mapping from `Nat` register/predicate IDs to NVPTX `String` names. -/
structure PtxNameMap where
  regName    : Nat → String
  predName   : Nat → String
  regInj     : ∀ i j, regName i = regName j → i = j
  predInj    : ∀ i j, predName i = predName j → i = j
  predNotLit : ∀ i, predName i ≠ "1" ∧ predName i ≠ "true" ∧ predName i ≠ "0" ∧ predName i ≠ "false"

def PtxCertOperand.toPtxOperand (nm : PtxNameMap) : PtxCertOperand → PtxOperand
  | .reg id  => .reg (nm.regName id)
  | .lit v   => .lit v
  | .laneId  => .laneId
  | .zero    => .zero
  | .unknown => .unknown

def PtxCertPredGuard.toPtxPredGuard (nm : PtxNameMap) : PtxCertPredGuard → PtxPredGuard
  | .none    => .none
  | .pos pid => .pos (nm.predName pid)
  | .neg pid => .neg (nm.predName pid)

/-- Faithful embedding of a string-free `PtxCertInstr` into the full `PtxInstr` AST. -/
def PtxCertInstr.toPtxInstr (nm : PtxNameMap) : PtxCertInstr → PtxInstr
  | .mov dst src => .mov (nm.regName dst) (src.toPtxOperand nm)
  | .binOp op dst a b => .binOp op (nm.regName dst) (a.toPtxOperand nm) (b.toPtxOperand nm)
  | .mad dst a b c => .mad (nm.regName dst) (a.toPtxOperand nm) (b.toPtxOperand nm) (c.toPtxOperand nm)
  | .lop3 dst a b c imm => .lop3 (nm.regName dst) (a.toPtxOperand nm) (b.toPtxOperand nm) (c.toPtxOperand nm) imm
  | .electSync dp => .electSync (nm.predName dp)
  | .movPred dst src => .movPred (nm.predName dst) (nm.predName src)
  | .movPredConst dst val => .movPred (nm.predName dst) (if val then "1" else "0")
  | .notPred dst src => .notPred (nm.predName dst) (nm.predName src)
  | .predBinOp op dst a b => .predBinOp op (nm.predName dst) (nm.predName a) (nm.predName b)
  | .setp op sg dst dn? a b =>
      .setp op sg (nm.predName dst) (dn?.map nm.predName) (a.toPtxOperand nm) (b.toPtxOperand nm)
  | .smemMem w k g a off =>
      .smemMem "" w k (g.toPtxPredGuard nm) (a.toPtxOperand nm) off
  | .invalidate dst => .invalidate (nm.regName dst)
  | .nop => .nop

/-- String-free abstract NVPTX state (`Nat`-indexed registers and predicates). -/
structure PtxCertAbsState where
  alignBits : Nat := 7
  regs      : Nat → AbsLaneVal 32
  preds     : Nat → Option Nat

def PtxCertAbsState.init (alignBits : Nat := 7) : PtxCertAbsState := {
  alignBits := alignBits
  regs      := fun _ => .top
  preds     := fun _ => none
}

@[inline] def PtxCertAbsState.setReg (st : PtxCertAbsState) (r : Nat) (v : AbsLaneVal 32) : PtxCertAbsState :=
  { st with regs := fun k => if k == r then v else st.regs k }

@[inline] def PtxCertAbsState.setPred (st : PtxCertAbsState) (p : Nat) (m : Option Nat) : PtxCertAbsState :=
  { st with preds := fun k => if k == p then m else st.preds k }

@[inline] def PtxCertAbsState.withBaseReg (st : PtxCertAbsState) (r : Nat) : PtxCertAbsState :=
  st.setReg r (.shifted (laneVec32Const 0))

@[inline] def PtxCertAbsState.evalOperand (st : PtxCertAbsState) : PtxCertOperand → AbsLaneVal 32
  | .reg id  => st.regs id
  | .lit v   => .exact (laneVec32Const v)
  | .laneId  => .exact laneVec32Id
  | .zero    => .exact (laneVec32Const 0)
  | .unknown => .top

@[inline] def PtxCertAbsState.evalGuardMask (st : PtxCertAbsState) : PtxCertPredGuard → Nat
  | .none => fullWarpMask32
  | .pos p => (st.preds p).getD fullWarpMask32
  | .neg p =>
      match st.preds p with
      | some m => fullWarpMask32 ^^^ (m &&& fullWarpMask32)
      | none   => fullWarpMask32

def PtxCertAbsState.Concretizes (nm : PtxNameMap) (base : UInt32)
    (abs : PtxCertAbsState) (dyn : PtxWarpState) : Prop :=
  (∀ r : Nat, (abs.regs r).Concretizes base (dyn.regs (nm.regName r))) ∧
  (∀ p : Nat, AbsPredConcretizes (abs.preds p) (dyn.preds (nm.predName p)))

def stepPtxCertAbs (st : PtxCertAbsState) (ins : PtxCertInstr) : PtxCertAbsState :=
  match ins with
  | .nop | .smemMem _ _ _ _ _ => st
  | .invalidate dst => st.setReg dst .top
  | .mov dst src => st.setReg dst (st.evalOperand src)
  | .binOp op dst a b =>
      st.setReg dst (evalAbsPtxBinOp st.alignBits op (st.evalOperand a) (st.evalOperand b))
  | .mad dst a b c =>
      let res := match st.evalOperand a, st.evalOperand b, st.evalOperand c with
        | .exact va, .exact vb, .exact vc   => .exact (fun l => va l * vb l + vc l)
        | .exact va, .exact vb, .shifted vc => .shifted (fun l => va l * vb l + vc l)
        | _, _, _ => .top
      st.setReg dst res
  | .lop3 dst a b c imm =>
      let res := match st.evalOperand a, st.evalOperand b, st.evalOperand c with
        | .exact va, .exact vb, .exact vc => .exact (fun l => evalPtxLop3U32 (va l) (vb l) (vc l) imm)
        | _, _, _ => .top
      st.setReg dst res
  | .electSync dp => st.setPred dp (some 1)
  | .movPred dst src => st.setPred dst (st.preds src)
  | .movPredConst dst val => st.setPred dst (some (if val then fullWarpMask32 else 0))
  | .notPred dst src =>
      match st.preds src with
      | some m => st.setPred dst (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
      | none   => st.setPred dst none
  | .predBinOp op dst a b =>
      match st.preds a, st.preds b with
      | some ma, some mb =>
          let res := match op with
            | .band => (ma &&& mb) &&& fullWarpMask32
            | .bor  => (ma ||| mb) &&& fullWarpMask32
            | .bxor => (ma ^^^ mb) &&& fullWarpMask32
          st.setPred dst (some res)
      | _, _ => st.setPred dst none
  | .setp op signed dst dstNeg? a b =>
      match st.evalOperand a, st.evalOperand b with
      | .exact va, .exact vb =>
          let m := evalPtxCmpMask32 op signed va vb
          let st1 := st.setPred dst (some m)
          match dstNeg? with
          | some dn => st1.setPred dn (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32)))
          | none    => st1
      | _, _ =>
          let st1 := st.setPred dst none
          match dstNeg? with
          | some dn => st1.setPred dn none
          | none    => st1

/-- Fast string-free executable verifier for `List PtxCertInstr` (zero `String` ops in `by decide`). -/
def checkPtxCertAstBcf : PtxCertAbsState → List PtxCertInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .smemMem w kind guard addrOp off =>
            let mask := st.evalGuardMask guard
            if isAtMostOneLane32 mask then true
            else
              match st.evalOperand addrOp with
              | .exact va => (fastMaskedBankStats kind w mask (ptxSiteAddrFn va off)).1
              | .shifted va =>
                  (fastMaskedBankStats kind w mask (ptxSiteAddrFn va off)).1 &&
                  (List.finRange 32).all (fun l => decide (ptxSiteAddrFn va off l < 2 ^ 31))
              | .top => false
        | _ => true
      okHere && checkPtxCertAstBcf (stepPtxCertAbs st ins) rest

private theorem PtxCertAbsState.concretizes_setReg {nm : PtxNameMap} {base : UInt32}
    {abs : PtxCertAbsState} {dyn : PtxWarpState}
    (h : abs.Concretizes nm base dyn) (r : Nat) (v : AbsLaneVal 32) (dv : Option LaneVec32)
    (hv : v.Concretizes base dv) :
    (abs.setReg r v).Concretizes nm base (dyn.setReg (nm.regName r) dv) := by
  refine ⟨fun k => ?_, h.2⟩
  unfold PtxCertAbsState.setReg PtxWarpState.setReg
  dsimp only
  by_cases hkr : k = r
  · subst hkr; simp [hv]
  · have hne : nm.regName k ≠ nm.regName r := fun heq => hkr (nm.regInj k r heq)
    have hb1 : (k == r) = false := beq_eq_false_iff_ne.mpr hkr
    have hb2 : (nm.regName k == nm.regName r) = false := beq_eq_false_iff_ne.mpr hne
    simp [hb1, hb2, h.1 k]

private theorem PtxCertAbsState.concretizes_setPred {nm : PtxNameMap} {base : UInt32}
    {abs : PtxCertAbsState} {dyn : PtxWarpState}
    (h : abs.Concretizes nm base dyn) (p : Nat) (m dm : Option Nat)
    (hm : AbsPredConcretizes m dm) :
    (abs.setPred p m).Concretizes nm base (dyn.setPred (nm.predName p) dm) := by
  refine ⟨h.1, fun k => ?_⟩
  unfold PtxCertAbsState.setPred PtxWarpState.setPred
  dsimp only
  by_cases hkp : k = p
  · subst hkp; simp [hm]
  · have hne : nm.predName k ≠ nm.predName p := fun heq => hkp (nm.predInj k p heq)
    have hb1 : (k == p) = false := beq_eq_false_iff_ne.mpr hkp
    have hb2 : (nm.predName k == nm.predName p) = false := beq_eq_false_iff_ne.mpr hne
    simp [hb1, hb2, h.2 k]

private theorem PtxCertAbsState.evalOperand_sound (nm : PtxNameMap) (abs : PtxCertAbsState)
    (dyn : PtxWarpState) (base : UInt32) (op : PtxCertOperand)
    (h : abs.Concretizes nm base dyn) :
    (abs.evalOperand op).Concretizes base (dyn.evalOperand (op.toPtxOperand nm)) := by
  cases op with
  | reg id => exact h.1 id
  | lit _ => intro _; rfl
  | laneId => intro _; rfl
  | zero => intro _; rfl
  | unknown => trivial

private theorem PtxCertAbsState.evalGuardMask_mono (nm : PtxNameMap) (abs : PtxCertAbsState)
    (dyn : PtxWarpState) (base : UInt32) (guard : PtxCertPredGuard)
    (h : abs.Concretizes nm base dyn) :
    ∀ l : Fin 32, laneActive32 (dyn.evalGuardMask (guard.toPtxPredGuard nm)) l = true →
      laneActive32 (abs.evalGuardMask guard) l = true := by
  intro l hl
  cases guard with
  | none => exact hl
  | pos p =>
      have hp := h.2 p
      dsimp only [PtxCertAbsState.evalGuardMask]
      dsimp only [PtxCertPredGuard.toPtxPredGuard, PtxWarpState.evalGuardMask] at hl
      cases ha : abs.preds p with
      | none => simp only [Option.getD_none]; exact laneActive32_full l
      | some m =>
          rw [ha] at hp
          cases hd : dyn.preds (nm.predName p) with
          | none => rw [hd] at hp; exact False.elim hp
          | some m' => rw [hd] at hp hl; subst hp; exact hl
  | neg p =>
      have hp := h.2 p
      dsimp only [PtxCertAbsState.evalGuardMask]
      dsimp only [PtxCertPredGuard.toPtxPredGuard, PtxWarpState.evalGuardMask] at hl
      cases ha : abs.preds p with
      | none => exact laneActive32_full l
      | some m =>
          rw [ha] at hp
          cases hd : dyn.preds (nm.predName p) with
          | none => rw [hd] at hp; exact False.elim hp
          | some m' => rw [hd] at hp hl; subst hp; exact hl

private theorem stepPtxCertAbs_alignBits (st : PtxCertAbsState) (ins : PtxCertInstr) :
    (stepPtxCertAbs st ins).alignBits = st.alignBits := by
  cases ins <;> dsimp [stepPtxCertAbs]
  all_goals first
    | rfl
    | (split <;> rfl)
    | (split <;> first | rfl | (split <;> rfl))

theorem stepPtxCertAbs_sound (nm : PtxNameMap) (abs : PtxCertAbsState) (dyn : PtxWarpState)
    (base : UInt32) (ins : PtxCertInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes nm base dyn) :
    (stepPtxCertAbs abs ins).Concretizes nm base (stepPtxInstr dyn (ins.toPtxInstr nm)) := by
  cases ins with
  | nop | smemMem _ _ _ _ _ => exact hrel
  | invalidate dst =>
      exact PtxCertAbsState.concretizes_setReg hrel dst .top none trivial
  | mov dst src =>
      exact PtxCertAbsState.concretizes_setReg hrel dst _ _
        (abs.evalOperand_sound nm dyn base src hrel)
  | binOp op dst a b =>
      have ha := abs.evalOperand_sound nm dyn base a hrel
      have hb := abs.evalOperand_sound nm dyn base b hrel
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      cases hda : dyn.evalOperand (a.toPtxOperand nm) <;>
      cases hdb : dyn.evalOperand (b.toPtxOperand nm) <;>
      (rw [hda] at ha; rw [hdb] at hb;
       exact PtxCertAbsState.concretizes_setReg hrel dst _ _
         (evalAbsPtxBinOp_sound abs.alignBits op _ _ _ _ base hbits halign ha hb))
  | mad dst a b c =>
      have ha := abs.evalOperand_sound nm dyn base a hrel
      have hb := abs.evalOperand_sound nm dyn base b hrel
      have hc := abs.evalOperand_sound nm dyn base c hrel
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b <;> cases hec : abs.evalOperand c
      all_goals try (cases dyn.evalOperand (a.toPtxOperand nm) <;> cases dyn.evalOperand (b.toPtxOperand nm) <;> cases dyn.evalOperand (c.toPtxOperand nm) <;>
        exact PtxCertAbsState.concretizes_setReg hrel dst .top _ trivial)
      · rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
        rw [abs_exact_eq ha, abs_exact_eq hb, abs_exact_eq hc]
        exact PtxCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      · rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
        rw [abs_exact_eq ha, abs_exact_eq hb, abs_shifted_eq hc]
        exact PtxCertAbsState.concretizes_setReg hrel dst _ _ (fun l => (uint32_add_assoc _ _ base).symm)
  | lop3 dst a b c imm =>
      have ha := abs.evalOperand_sound nm dyn base a hrel
      have hb := abs.evalOperand_sound nm dyn base b hrel
      have hc := abs.evalOperand_sound nm dyn base c hrel
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b <;> cases hec : abs.evalOperand c
      all_goals try (cases dyn.evalOperand (a.toPtxOperand nm) <;> cases dyn.evalOperand (b.toPtxOperand nm) <;> cases dyn.evalOperand (c.toPtxOperand nm) <;>
        exact PtxCertAbsState.concretizes_setReg hrel dst .top _ trivial)
      rw [hea] at ha; rw [heb] at hb; rw [hec] at hc
      rw [abs_exact_eq ha, abs_exact_eq hb, abs_exact_eq hc]
      exact PtxCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | electSync dp =>
      exact PtxCertAbsState.concretizes_setPred hrel dp (some 1) (some 1) rfl
  | movPred dst src =>
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      rcases nm.predNotLit src with ⟨hn1, hnt, hn0, hnf⟩
      have hb1 : (nm.predName src == "1") = false := beq_eq_false_iff_ne.mpr hn1
      have hbt : (nm.predName src == "true") = false := beq_eq_false_iff_ne.mpr hnt
      have hb0 : (nm.predName src == "0") = false := beq_eq_false_iff_ne.mpr hn0
      have hbf : (nm.predName src == "false") = false := beq_eq_false_iff_ne.mpr hnf
      simp only [hb1, hbt, hb0, hbf, Bool.or_false, Bool.false_eq_true, ite_false]
      exact PtxCertAbsState.concretizes_setPred hrel dst _ _ (hrel.2 src)
  | movPredConst dst val =>
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      cases val <;> exact PtxCertAbsState.concretizes_setPred hrel dst _ _ rfl
  | notPred dst src =>
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      have hs := hrel.2 src
      cases ha : abs.preds src with
      | none => cases dyn.preds (nm.predName src) <;> exact PtxCertAbsState.concretizes_setPred hrel dst none _ trivial
      | some m => rw [ha] at hs; rw [abs_pred_some_eq hs]; exact PtxCertAbsState.concretizes_setPred hrel dst _ _ rfl
  | predBinOp op dst a b =>
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      have ha := hrel.2 a; have hb := hrel.2 b
      cases hpa : abs.preds a <;> cases hpb : abs.preds b
      all_goals try (cases dyn.preds (nm.predName a) <;> cases dyn.preds (nm.predName b) <;>
        exact PtxCertAbsState.concretizes_setPred hrel dst none _ trivial)
      rw [hpa] at ha; rw [hpb] at hb; rw [abs_pred_some_eq ha, abs_pred_some_eq hb]
      exact PtxCertAbsState.concretizes_setPred hrel dst _ _ rfl
  | setp op signed dst dstNeg? a b =>
      have ha := abs.evalOperand_sound nm dyn base a hrel
      have hb := abs.evalOperand_sound nm dyn base b hrel
      dsimp only [stepPtxCertAbs, PtxCertInstr.toPtxInstr, stepPtxInstr]
      have hdrop : ∀ (da db : Option LaneVec32),
          (match dstNeg? with | some dn => (abs.setPred dst none).setPred dn none | none => abs.setPred dst none).Concretizes nm base
            (match da, db with
             | some va, some vb =>
                 let m := evalPtxCmpMask32 op signed va vb
                 let st1 := dyn.setPred (nm.predName dst) (some m)
                 match dstNeg?.map nm.predName with | some dn => st1.setPred dn (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32))) | none => st1
             | _, _ =>
                 let st1 := dyn.setPred (nm.predName dst) none
                 match dstNeg?.map nm.predName with | some dn => st1.setPred dn none | none => st1) := by
        intro da db
        cases da with
        | none =>
            have h1 := PtxCertAbsState.concretizes_setPred hrel dst none none trivial
            cases dstNeg? with
            | none => exact h1
            | some dn => exact PtxCertAbsState.concretizes_setPred h1 dn none none trivial
        | some va =>
            cases db with
            | none =>
                have h1 := PtxCertAbsState.concretizes_setPred hrel dst none none trivial
                cases dstNeg? with
                | none => exact h1
                | some dn => exact PtxCertAbsState.concretizes_setPred h1 dn none none trivial
            | some vb =>
                let m := evalPtxCmpMask32 op signed va vb
                have h1 := PtxCertAbsState.concretizes_setPred hrel dst none (some m) trivial
                cases dstNeg? with
                | none => exact h1
                | some dn => exact PtxCertAbsState.concretizes_setPred h1 dn none (some (fullWarpMask32 ^^^ (m &&& fullWarpMask32))) trivial
      cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b
      all_goals try exact hdrop _ _
      rename_i va vb
      rw [hea] at ha; rw [heb] at hb; rw [abs_exact_eq ha, abs_exact_eq hb]
      let m := evalPtxCmpMask32 op signed va vb
      have h1 := PtxCertAbsState.concretizes_setPred hrel dst (some m) (some m) rfl
      cases dstNeg? with
      | none => exact h1
      | some dn => exact PtxCertAbsState.concretizes_setPred h1 dn (some _) (some _) rfl

/-- End-to-end semantic soundness specification for a string-free NVPTX certificate AST:
    for EVERY injective register/predicate naming `nm`, EVERY `2^alignBits`-aligned runtime
    base offset `base < 2^31`, and EVERY concretizing `PtxWarpState`, EVERY `smemMem` site
    reached during exact 32-lane NVPTX execution satisfies `MaskedBankConflictFree`. -/
def PtxCertAstSound (abs : PtxCertAbsState) (prog : List PtxCertInstr) : Prop :=
  ∀ (nm : PtxNameMap) (base : UInt32),
    base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (dyn : PtxWarpState), abs.Concretizes nm base dyn →
      AllPtxSitesBcf dyn (prog.map (PtxCertInstr.toPtxInstr nm))

/-- **One-Line Certificate Theorem Wrapper (`ptx_ast_cert_theorem`, for `--emit-cert`):**
    Proves `PtxCertAstSound abs prog` via kernel-checked `by decide` with ZERO `String` ops. -/
theorem ptx_ast_cert_theorem (abs : PtxCertAbsState) (prog : List PtxCertInstr)
    (hlo : 7 ≤ abs.alignBits := by decide) (hhi : abs.alignBits ≤ 31 := by decide)
    (hchk : checkPtxCertAstBcf abs prog = true) :
    PtxCertAstSound abs prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro nm base halign hbase dyn hrel
      simp only [checkPtxCertAstBcf, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      simp only [List.map_cons]
      unfold AllPtxSitesBcf
      constructor
      · cases ins with
        | smemMem w kind guard addrOp off =>
            exact checkPtxSiteBcf_sound kind w off _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase
              (abs.evalGuardMask_mono nm dyn base guard hrel)
              (abs.evalOperand_sound nm dyn base addrOp hrel) hhere
        | _ => trivial
      · have hbits' : (stepPtxCertAbs abs ins).alignBits = abs.alignBits :=
          stepPtxCertAbs_alignBits abs ins
        exact ih (stepPtxCertAbs abs ins) (by omega) (by omega) hrest nm base
          (by rw [hbits']; exact halign) hbase (stepPtxInstr dyn (ins.toPtxInstr nm))
          (stepPtxCertAbs_sound nm abs dyn base ins (by omega) halign hrel)

/-! #### 6B. AMDGPU String-Free Certificate AST (CDNA3 & CDNA4) -/

/-- String-free AMDGPU certificate instruction AST (zero `String` fields or ops in `by decide`). -/
inductive AmdCertInstr where
  | mbcntLo (dst : AmdReg)
  | mbcntHi (dst : AmdReg) (src2 : AmdOperand)
  | mov (dst : AmdReg) (src : AmdOperand)
  | readfirstlane (dst : AmdReg) (src : AmdOperand)
  | binOp (op : AmdBinOp) (dst : AmdReg) (a b : AmdOperand)
  | triOp (op : AmdTriOp) (dst : AmdReg) (a b c : AmdOperand)
  | cmpxExec (op : AmdCmpOp) (signed : Bool) (a b : AmdOperand)
  | movExecHalf (isHi : Bool) (val : UInt32)
  | dsMem (width : AmdLdsWidth) (kind : AccessKind)
          (addr : AmdOperand) (offsets : List Nat) (dstInv? : Option AmdRegRange)
  | invalidate (rng : AmdRegRange)
  | nop
  deriving Repr, BEq, Inhabited

/-- Faithful embedding of `AmdCertInstr` into the full `AmdInstr` AST. -/
def AmdCertInstr.toAmdInstr : AmdCertInstr → AmdInstr
  | .mbcntLo dst              => .mbcntLo dst
  | .mbcntHi dst src2         => .mbcntHi dst src2
  | .mov dst src              => .mov dst src
  | .readfirstlane dst src    => .readfirstlane dst src
  | .binOp op dst a b         => .binOp op dst a b
  | .triOp op dst a b c       => .triOp op dst a b c
  | .cmpxExec op sg a b       => .cmp true op sg "exec" a b
  | .movExecHalf isHi val     => .movExecHalf isHi val
  | .dsMem w k a offs inv?    => .dsMem "" w k a offs inv?
  | .invalidate rng           => .invalidate rng
  | .nop                      => .nop

/-- String-free abstract 64-lane AMDGPU state (`Nat`-indexed VGPRs/SGPRs + `Option Nat` `EXEC`). -/
structure AmdCertAbsState where
  alignBits : Nat := 8
  vregs     : Nat → AbsLaneVal 64
  sregs     : Nat → AbsLaneVal 64
  execMask  : Option Nat

def AmdCertAbsState.init (alignBits : Nat := 8) : AmdCertAbsState := {
  alignBits := alignBits
  vregs     := fun i =>
    if i == 0 then .exact laneVecId
    else if i == 1 || i == 2 then .exact (laneVecConst 0)
    else .top
  sregs     := fun _ => .top
  execMask  := some fullWaveMask64
}

@[inline] def AmdCertAbsState.getReg (st : AmdCertAbsState) (r : AmdReg) : AbsLaneVal 64 :=
  match r.kind with
  | .vgpr => st.vregs r.idx
  | .sgpr => st.sregs r.idx

@[inline] def AmdCertAbsState.setReg (st : AmdCertAbsState) (r : AmdReg) (v : AbsLaneVal 64) : AmdCertAbsState :=
  match r.kind with
  | .vgpr => { st with vregs := fun i => if i == r.idx then v else st.vregs i }
  | .sgpr => { st with sregs := fun i => if i == r.idx then v else st.sregs i }

@[inline] def AmdCertAbsState.invRange (st : AmdCertAbsState) (rng : AmdRegRange) : AmdCertAbsState :=
  match rng.kind with
  | .vgpr => { st with vregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then .top else st.vregs i }
  | .sgpr => { st with sregs := fun i => if rng.lo ≤ i && i ≤ rng.hi then .top else st.sregs i }

@[inline] def AmdCertAbsState.withBaseReg (st : AmdCertAbsState) (r : AmdReg) : AmdCertAbsState :=
  st.setReg r (.shifted (laneVecConst 0))

@[inline] def AmdCertAbsState.evalOperand (st : AmdCertAbsState) : AmdOperand → AbsLaneVal 64
  | .reg r    => st.getReg r
  | .lit v    => .exact (laneVecConst v)
  | .execHalf => .exact (laneVecConst 0xFFFFFFFF)
  | .unknown  => .top

@[inline] def AmdCertAbsState.effExecMask (st : AmdCertAbsState) : Nat :=
  st.execMask.getD fullWaveMask64

def AmdCertAbsState.Concretizes (base : UInt32) (abs : AmdCertAbsState) (dyn : AmdWaveState) : Prop :=
  (∀ i : Nat, (abs.vregs i).Concretizes base (dyn.vregs i)) ∧
  (∀ i : Nat, (abs.sregs i).Concretizes base (dyn.sregs i)) ∧
  (match abs.execMask with
   | some m => ∀ l : Fin 64, laneActive64 dyn.execMask l = true → laneActive64 m l = true
   | none   => True)

def stepAmdCertAbs (st : AmdCertAbsState) (ins : AmdCertInstr) : AmdCertAbsState :=
  match ins with
  | .nop => st
  | .mbcntLo dst =>
      st.setReg dst (.exact fun l => UInt32.ofNat (min l.val 32))
  | .mbcntHi dst src2 =>
      match st.evalOperand src2 with
      | .exact v2   => st.setReg dst (.exact fun l => v2 l + UInt32.ofNat (l.val - 32))
      | .shifted v2 => st.setReg dst (.shifted fun l => v2 l + UInt32.ofNat (l.val - 32))
      | .top        => st.setReg dst .top
  | .mov dst src => st.setReg dst (st.evalOperand src)
  | .readfirstlane dst src =>
      match st.evalOperand src with
      | .exact v   => st.setReg dst (.exact (laneVecConst (v ⟨0, by decide⟩)))
      | .shifted v => st.setReg dst (.shifted (laneVecConst (v ⟨0, by decide⟩)))
      | .top       => st.setReg dst .top
  | .binOp op dst a b =>
      st.setReg dst (evalAbsAmdBinOp st.alignBits op (st.evalOperand a) (st.evalOperand b))
  | .triOp op dst a b c =>
      st.setReg dst (evalAbsAmdTriOp op (st.evalOperand a) (st.evalOperand b) (st.evalOperand c))
  | .cmpxExec op signed a b =>
      match st.execMask, st.evalOperand a, st.evalOperand b with
      | some em, .exact va, .exact vb =>
          { st with execMask := some (em &&& evalCmpMask64 op signed va vb) }
      | _, _, _ => { st with execMask := none }
  | .movExecHalf isHi val =>
      match st.execMask with
      | some em =>
          let lo32 := em &&& 0xFFFFFFFF
          let hi32 := (em >>> 32) &&& 0xFFFFFFFF
          let newE := if isHi then lo32 ||| (val.toNat <<< 32) else val.toNat ||| (hi32 <<< 32)
          { st with execMask := some newE }
      | none => st
  | .dsMem _ kind _ _ dstInv? =>
      match kind, dstInv? with
      | .load, some rng | .atomic, some rng => st.invRange rng
      | _, _ => st
  | .invalidate rng => st.invRange rng

/-- Fast string-free executable verifier for `List AmdCertInstr` (zero `String` ops in `by decide`). -/
def checkAmdCertAstBcf (arch : AmdGpuArch) : AmdCertAbsState → List AmdCertInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .dsMem w kind addrOp offs _ =>
            let mask := st.effExecMask
            match offs with
            | [o0, o1] =>
                if (mask &&& fullWaveMask64) == 0 then true
                else
                  match st.evalOperand addrOp with
                  | .exact va =>
                      (fastMaskedAmdDualLdsStats arch kind w mask
                        (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1
                  | .shifted va =>
                      (fastMaskedAmdDualLdsStats arch kind w mask
                        (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)).1 &&
                      (List.finRange 64).all (fun l =>
                        decide (amdSiteAddrFn va o0 l < 2 ^ 31) &&
                        decide (amdSiteAddrFn va o1 l < 2 ^ 31))
                  | .top => false
            | _ =>
                if isAtMostOneLane64 mask then true
                else
                  match st.evalOperand addrOp with
                  | .exact va =>
                      offs.all fun off =>
                        (fastMaskedAmdLdsStats arch kind w mask (amdSiteAddrFn va off)).1
                  | .shifted va =>
                      offs.all fun off =>
                        (fastMaskedAmdLdsStats arch kind w mask (amdSiteAddrFn va off)).1 &&
                        (List.finRange 64).all (fun l => decide (amdSiteAddrFn va off l < 2 ^ 31))
                  | .top => false
        | _ => true
      okHere && checkAmdCertAstBcf arch (stepAmdCertAbs st ins) rest

private theorem AmdCertAbsState.evalOperand_sound (abs : AmdCertAbsState) (dyn : AmdWaveState)
    (base : UInt32) (op : AmdOperand) (h : abs.Concretizes base dyn) :
    (abs.evalOperand op).Concretizes base (dyn.evalOperand op) := by
  cases op with
  | reg r =>
      cases r with
      | mk kind idx =>
          cases kind with
          | vgpr => exact h.1 idx
          | sgpr => exact h.2.1 idx
  | lit _ => intro _; rfl
  | execHalf => intro _; rfl
  | unknown => trivial

private theorem AmdCertAbsState.effExecMask_mono (abs : AmdCertAbsState) (dyn : AmdWaveState)
    (base : UInt32) (h : abs.Concretizes base dyn) :
    ∀ l : Fin 64, laneActive64 dyn.execMask l = true →
      laneActive64 abs.effExecMask l = true := by
  intro l hl
  have hm := h.2.2
  unfold AmdCertAbsState.effExecMask
  cases hem : abs.execMask with
  | none => simp only [Option.getD_none]; exact laneActive64_full l
  | some m => rw [hem] at hm; exact hm l hl

private theorem AmdCertAbsState.concretizes_setReg {base : UInt32} {abs : AmdCertAbsState}
    {dyn : AmdWaveState} (h : abs.Concretizes base dyn) (r : AmdReg)
    (v : AbsLaneVal 64) (dv : Option LaneVec64) (hv : v.Concretizes base dv) :
    (abs.setReg r v).Concretizes base (dyn.setReg r dv) := by
  cases r with
  | mk kind idx =>
      cases kind with
      | vgpr =>
          refine ⟨fun i => ?_, h.2.1, h.2.2⟩
          dsimp only [AmdCertAbsState.setReg, AmdWaveState.setReg]
          by_cases hi : (i == idx) = true
          · simp [hi, hv]
          · simp [hi, h.1 i]
      | sgpr =>
          refine ⟨h.1, fun i => ?_, h.2.2⟩
          dsimp only [AmdCertAbsState.setReg, AmdWaveState.setReg]
          by_cases hi : (i == idx) = true
          · simp [hi, hv]
          · simp [hi, h.2.1 i]

private theorem AmdCertAbsState.concretizes_invRange {base : UInt32} {abs : AmdCertAbsState}
    {dyn : AmdWaveState} (h : abs.Concretizes base dyn) (rng : AmdRegRange) :
    (abs.invRange rng).Concretizes base (dyn.invRange rng) := by
  cases rng with
  | mk kind lo hi =>
      cases kind with
      | vgpr =>
          refine ⟨fun i => ?_, h.2.1, h.2.2⟩
          dsimp only [AmdCertAbsState.invRange, AmdWaveState.invRange]
          by_cases hr : (lo ≤ i && i ≤ hi) = true
          · simp [hr, AbsLaneVal.Concretizes]
          · simp [hr, h.1 i]
      | sgpr =>
          refine ⟨h.1, fun i => ?_, h.2.2⟩
          dsimp only [AmdCertAbsState.invRange, AmdWaveState.invRange]
          by_cases hr : (lo ≤ i && i ≤ hi) = true
          · simp [hr, AbsLaneVal.Concretizes]
          · simp [hr, h.2.1 i]

private theorem AmdCertAbsState.setReg_alignBits (st : AmdCertAbsState) (r : AmdReg)
    (v : AbsLaneVal 64) : (st.setReg r v).alignBits = st.alignBits := by
  cases r with
  | mk kind _ => cases kind <;> rfl

private theorem AmdCertAbsState.invRange_alignBits (st : AmdCertAbsState) (rng : AmdRegRange) :
    (st.invRange rng).alignBits = st.alignBits := by
  cases rng with
  | mk kind _ _ => cases kind <;> rfl

private theorem stepAmdCertAbs_alignBits (st : AmdCertAbsState) (ins : AmdCertInstr) :
    (stepAmdCertAbs st ins).alignBits = st.alignBits := by
  cases ins <;> dsimp only [stepAmdCertAbs]
  all_goals repeat split
  all_goals first
    | rfl
    | exact AmdCertAbsState.setReg_alignBits _ _ _
    | exact AmdCertAbsState.invRange_alignBits _ _

theorem stepAmdCertAbs_sound (abs : AmdCertAbsState) (dyn : AmdWaveState)
    (base : UInt32) (ins : AmdCertInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (stepAmdCertAbs abs ins).Concretizes base (stepAmdInstr dyn ins.toAmdInstr) := by
  cases ins with
  | nop => exact hrel
  | mbcntLo dst =>
      exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | mbcntHi dst src2 =>
      have hs := abs.evalOperand_sound dyn base src2 hrel
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases hea : abs.evalOperand src2 with
      | top => cases dyn.evalOperand src2 <;> exact AmdCertAbsState.concretizes_setReg hrel dst .top _ trivial
      | exact v2 => rw [hea] at hs; rw [abs_exact_eq hs]; exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      | shifted v2 =>
          rw [hea] at hs; rw [abs_shifted_eq hs]
          exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (fun l => by dsimp only; rw [uint32_add_assoc, uint32_add_comm base, ← uint32_add_assoc])
  | mov dst src =>
      exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (abs.evalOperand_sound dyn base src hrel)
  | readfirstlane dst src =>
      have hs := abs.evalOperand_sound dyn base src hrel
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases hea : abs.evalOperand src with
      | top => cases dyn.evalOperand src <;> exact AmdCertAbsState.concretizes_setReg hrel dst .top _ trivial
      | exact v => rw [hea] at hs; rw [abs_exact_eq hs]; exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
      | shifted v => rw [hea] at hs; rw [abs_shifted_eq hs]; exact AmdCertAbsState.concretizes_setReg hrel dst _ _ (fun _ => rfl)
  | binOp op dst a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases hda : dyn.evalOperand a <;> cases hdb : dyn.evalOperand b <;>
      (rw [hda] at ha; rw [hdb] at hb;
       exact AmdCertAbsState.concretizes_setReg hrel dst _ _
         (evalAbsAmdBinOp_sound abs.alignBits op _ _ _ _ base hbits halign ha hb))
  | triOp op dst a b c =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hc := abs.evalOperand_sound dyn base c hrel
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases hda : dyn.evalOperand a <;> cases hdb : dyn.evalOperand b <;> cases hdc : dyn.evalOperand c <;>
      (rw [hda] at ha; rw [hdb] at hb; rw [hdc] at hc;
       exact AmdCertAbsState.concretizes_setReg hrel dst _ _
         (evalAbsAmdTriOp_sound op _ _ _ _ _ _ base ha hb hc))
  | cmpxExec op signed a b =>
      have ha := abs.evalOperand_sound dyn base a hrel
      have hb := abs.evalOperand_sound dyn base b hrel
      have hm := hrel.2.2
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      have hne : (("exec" : String) != "exec") = false := by decide
      simp only [hne, Bool.false_eq_true, ite_true, ite_false]
      cases hem : abs.execMask with
      | none =>
          cases dyn.evalOperand a <;> cases dyn.evalOperand b <;>
          exact ⟨hrel.1, hrel.2.1, trivial⟩
      | some em =>
          rw [hem] at hm
          cases hea : abs.evalOperand a <;> cases heb : abs.evalOperand b
          all_goals try (cases dyn.evalOperand a <;> cases dyn.evalOperand b <;> exact ⟨hrel.1, hrel.2.1, trivial⟩)
          rw [hea] at ha; rw [heb] at hb; rw [abs_exact_eq ha, abs_exact_eq hb]
          refine ⟨hrel.1, hrel.2.1, ?_⟩
          intro l hl
          unfold laneActive64 at hl ⊢
          rw [Nat.testBit_and, Bool.and_eq_true] at hl ⊢
          exact ⟨hm l hl.1, hl.2⟩
  | movExecHalf isHi val =>
      have hm := hrel.2.2
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases hem : abs.execMask with
      | none =>
          refine ⟨hrel.1, hrel.2.1, ?_⟩
          dsimp only; rw [hem]; trivial
      | some em =>
          rw [hem] at hm
          refine ⟨hrel.1, hrel.2.1, ?_⟩
          intro l hl
          cases isHi with
          | true =>
              simp only [ite_true] at hl ⊢
              unfold laneActive64 at hl ⊢
              rw [Nat.testBit_or, Bool.or_eq_true] at hl ⊢
              rcases hl with hlo | hhi
              · left
                rw [Nat.testBit_and, Bool.and_eq_true] at hlo ⊢
                exact ⟨hm l hlo.1, hlo.2⟩
              · right; exact hhi
          | false =>
              simp only [Bool.false_eq_true, ite_false] at hl ⊢
              unfold laneActive64 at hl ⊢
              rw [Nat.testBit_or, Bool.or_eq_true] at hl ⊢
              rcases hl with hlo | hhi
              · left; exact hlo
              · right
                rw [Nat.testBit_shiftLeft, Bool.and_eq_true] at hhi ⊢
                refine ⟨hhi.1, ?_⟩
                rw [Nat.testBit_and, Bool.and_eq_true] at hhi ⊢
                refine ⟨?_, hhi.2.2⟩
                rw [Nat.testBit_shiftRight] at hhi ⊢
                have hge : 32 ≤ l.val := decide_eq_true_eq.mp hhi.1
                have heq : 32 + (l.val - 32) = l.val := by omega
                rw [heq] at hhi ⊢
                exact hm l hhi.2.1
  | dsMem _ kind _ _ dstInv? =>
      dsimp only [stepAmdCertAbs, AmdCertInstr.toAmdInstr, stepAmdInstr]
      cases kind with
      | store => exact hrel
      | load | atomic =>
          cases dstInv? with
          | none => exact hrel
          | some rng => exact AmdCertAbsState.concretizes_invRange hrel rng
  | invalidate rng =>
      exact AmdCertAbsState.concretizes_invRange hrel rng

/-- End-to-end semantic soundness specification for a string-free AMDGPU certificate AST. -/
def AmdCertAstSound (arch : AmdGpuArch) (abs : AmdCertAbsState) (prog : List AmdCertInstr) : Prop :=
  ∀ (base : UInt32),
    base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (dyn : AmdWaveState), abs.Concretizes base dyn →
      AllSlicedSitesBcf arch dyn (prog.map AmdCertInstr.toAmdInstr)

/-- **One-Line Certificate Theorem Wrapper (`amd_ast_cert_theorem`, for `--emit-cert`):**
    Proves `AmdCertAstSound arch abs prog` via kernel-checked `by decide` with ZERO `String` ops. -/
theorem amd_ast_cert_theorem (arch : AmdGpuArch) (abs : AmdCertAbsState) (prog : List AmdCertInstr)
    (hlo : 8 ≤ abs.alignBits := by decide) (hhi : abs.alignBits ≤ 31 := by decide)
    (hchk : checkAmdCertAstBcf arch abs prog = true) :
    AmdCertAstSound arch abs prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase dyn hrel
      simp only [checkAmdCertAstBcf, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      simp only [List.map_cons]
      unfold AllSlicedSitesBcf
      constructor
      · cases ins with
        | dsMem w kind addrOp offs _ =>
            exact checkAmdDsSiteBcf_sound arch kind w offs _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase
              (abs.effExecMask_mono dyn base hrel) hhere
              (abs.evalOperand_sound dyn base addrOp hrel)
        | _ => trivial
      · have hbits' : (stepAmdCertAbs abs ins).alignBits = abs.alignBits :=
          stepAmdCertAbs_alignBits abs ins
        exact ih (stepAmdCertAbs abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase (stepAmdInstr dyn ins.toAmdInstr)
          (stepAmdCertAbs_sound abs dyn base ins (by omega) halign hrel)

/-! ### 7. Kernel-Checked End-to-End Certificate Smoke Theorems (Zero `String`s) -/

/-- Sample string-free NVPTX certificate AST:
    Computes `addr = base + (lane * 16)` (via `mad` with symbolic 128B-aligned `base` in `r0`),
    issues `ld.shared.b128 [addr]`, and also exercises an `elect.sync`-guarded unknown-address
    store (`st.shared.b32 [r99]`). -/
def samplePtxCertProg : List PtxCertInstr :=
  [ .mad 1 .laneId (.lit 16) (.reg 0)
  , .smemMem .b128 .load .none (.reg 1) 0
  , .electSync 0
  , .smemMem .b32 .store (.pos 0) (.reg 99) 0 ]

set_option maxRecDepth 8192 in
/-- End-to-end kernel-checked NVPTX AST soundness proof (zero `String`s, standard axioms only). -/
theorem samplePtxCertProg_sound :
    PtxCertAstSound ((PtxCertAbsState.init 7).withBaseReg 0) samplePtxCertProg :=
  ptx_ast_cert_theorem ((PtxCertAbsState.init 7).withBaseReg 0) samplePtxCertProg
    (by decide) (by decide) (by decide)

/-- Sample string-free AMDGPU certificate AST:
    Computes `v3 = (v0 << 4) + v10` (symbolic 256B-aligned LDS base in `v10`) and issues
    `ds_read_b128 v[4:7], v3`. -/
def sampleAmdCertProg : List AmdCertInstr :=
  [ .triOp .lshlAdd ⟨.vgpr, 3⟩ (.reg ⟨.vgpr, 0⟩) (.lit 4) (.reg ⟨.vgpr, 10⟩)
  , .dsMem .b128 .load (.reg ⟨.vgpr, 3⟩) [0] (some ⟨.vgpr, 4, 7⟩) ]

set_option maxRecDepth 8192 in
/-- End-to-end kernel-checked AMDGPU CDNA3 & CDNA4 AST soundness proofs (zero `String`s). -/
theorem sampleAmdCertProg_sound_cdna3_cdna4 :
    AmdCertAstSound .cdna3 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdCertProg ∧
    AmdCertAstSound .cdna4 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdCertProg :=
  ⟨amd_ast_cert_theorem .cdna3 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdCertProg
     (by decide) (by decide) (by decide),
   amd_ast_cert_theorem .cdna4 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdCertProg
     (by decide) (by decide) (by decide)⟩

/-! ### 8. Abstract Domain Partial Orders & Verified Multi-Block CFG Witness Checkers -/

/-! #### 8A. Partial Orders (`AbsLaneVal.Leq`, Predicate & `EXEC` Mask Refinement) -/

/-- Semantic partial order on `AbsLaneVal n`: `a.Leq b` means `b` soundly over-approximates `a`. -/
def AbsLaneVal.Leq {n : Nat} : AbsLaneVal n → AbsLaneVal n → Prop
  | _,           .top        => True
  | .exact v1,   .exact v2   => ∀ l : Fin n, v1 l = v2 l
  | .shifted v1, .shifted v2 => ∀ l : Fin n, v1 l = v2 l
  | _,           _           => False

/-- Executable partial-order check on `AbsLaneVal n`. -/
def AbsLaneVal.leq {n : Nat} : AbsLaneVal n → AbsLaneVal n → Bool
  | _,           .top        => true
  | .exact v1,   .exact v2   => (List.finRange n).all fun l => v1 l == v2 l
  | .shifted v1, .shifted v2 => (List.finRange n).all fun l => v1 l == v2 l
  | _,           _           => false

theorem AbsLaneVal.leq_eq_true_iff {n : Nat} (a b : AbsLaneVal n) :
    a.leq b = true ↔ a.Leq b := by
  cases a <;> cases b <;>
    simp [AbsLaneVal.leq, AbsLaneVal.Leq, List.all_eq_true, List.mem_finRange]

theorem AbsLaneVal.Leq_sound {n : Nat} (a b : AbsLaneVal n) (base : UInt32)
    (d : Option (Fin n → UInt32)) (hle : a.Leq b) (hc : a.Concretizes base d) :
    b.Concretizes base d := by
  cases a <;> cases b <;> cases d
  all_goals try exact False.elim hle
  all_goals try exact False.elim hc
  all_goals try trivial
  · intro l; rw [hc l, hle l]
  · intro l; rw [hc l, hle l]

theorem AbsLaneVal.leq_sound {n : Nat} (a b : AbsLaneVal n) (base : UInt32)
    (d : Option (Fin n → UInt32)) (hle : a.leq b = true) (hc : a.Concretizes base d) :
    b.Concretizes base d :=
  AbsLaneVal.Leq_sound a b base d ((AbsLaneVal.leq_eq_true_iff a b).mp hle) hc

/-- Partial order on abstract NVPTX predicate masks (`none` = unknown/top). -/
def AbsPredLeq : Option Nat → Option Nat → Prop
  | _,       none    => True
  | some m1, some m2 => m1 = m2
  | none,    some _  => False

/-- Executable predicate mask compatibility check (`absPredLeq`). -/
def absPredLeq : Option Nat → Option Nat → Bool
  | _,       none    => true
  | some m1, some m2 => m1 == m2
  | none,    some _  => false

theorem absPredLeq_eq_true_iff (a b : Option Nat) :
    absPredLeq a b = true ↔ AbsPredLeq a b := by
  cases a <;> cases b <;> simp [absPredLeq, AbsPredLeq]

theorem AbsPredLeq_sound (a b d : Option Nat) (hle : AbsPredLeq a b)
    (hc : AbsPredConcretizes a d) : AbsPredConcretizes b d := by
  cases a <;> cases b <;> cases d
  all_goals try exact False.elim hle
  all_goals try exact False.elim hc
  all_goals try trivial
  exact hc.trans hle

theorem absPredLeq_sound (a b d : Option Nat) (hle : absPredLeq a b = true)
    (hc : AbsPredConcretizes a d) : AbsPredConcretizes b d :=
  AbsPredLeq_sound a b d ((absPredLeq_eq_true_iff a b).mp hle) hc

/-- Partial order on tracked full AMDGPU `EXEC`/SGPR mask state (`none` = unknown/top). -/
def AbsAmdMaskLeq : Option AbsAmdMaskState → Option AbsAmdMaskState → Prop
  | _,       none    => True
  | some m1, some m2 =>
      m1.execMask = m2.execMask ∧ m1.savedExec = m2.savedExec ∧ m1.sgprMasks = m2.sgprMasks
  | none,    some _  => False

def absAmdMaskLeq : Option AbsAmdMaskState → Option AbsAmdMaskState → Bool
  | _,       none    => true
  | some m1, some m2 =>
      (m1.execMask == m2.execMask) && (m1.savedExec == m2.savedExec) && (m1.sgprMasks == m2.sgprMasks)
  | none,    some _  => false

theorem absAmdMaskLeq_eq_true_iff (a b : Option AbsAmdMaskState) :
    absAmdMaskLeq a b = true ↔ AbsAmdMaskLeq a b := by
  cases a <;> cases b <;>
    simp [absAmdMaskLeq, AbsAmdMaskLeq, Bool.and_eq_true, and_assoc]

theorem AbsAmdMaskLeq_sound (a b : Option AbsAmdMaskState) (dyn : AmdWaveState)
    (hle : AbsAmdMaskLeq a b) (hc : AbsAmdMaskConcretizes a dyn) :
    AbsAmdMaskConcretizes b dyn := by
  cases a <;> cases b
  all_goals try exact False.elim hle
  all_goals try trivial
  exact ⟨hc.1.trans hle.1, hc.2.1.trans hle.2.1, hc.2.2.trans hle.2.2⟩

theorem absAmdMaskLeq_sound (a b : Option AbsAmdMaskState) (dyn : AmdWaveState)
    (hle : absAmdMaskLeq a b = true) (hc : AbsAmdMaskConcretizes a dyn) :
    AbsAmdMaskConcretizes b dyn :=
  AbsAmdMaskLeq_sound a b dyn ((absAmdMaskLeq_eq_true_iff a b).mp hle) hc

/-- O(1) bitwise 64-lane `EXEC` subset check (`m1 ⊆ m2` on lanes `0..63`). -/
def maskSub64 (m1 m2 : Nat) : Bool :=
  ((m1 &&& fullWaveMask64) &&& (m2 &&& fullWaveMask64)) == (m1 &&& fullWaveMask64)

theorem maskSub64_sound {m1 m2 : Nat} (h : maskSub64 m1 m2 = true) :
    ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true := by
  intro l hl
  have heq : (m1 &&& fullWaveMask64) &&& (m2 &&& fullWaveMask64) = m1 &&& fullWaveMask64 :=
    beq_iff_eq.mp h
  have htb := congrArg (fun x => x.testBit l.val) heq
  rw [Nat.testBit_and] at htb
  have h1 : (m1 &&& fullWaveMask64).testBit l.val = true := by
    simpa [laneActive64] using (laneActive64_and_full m1 l).trans hl
  rw [h1, Bool.true_and] at htb
  have h2 : laneActive64 (m2 &&& fullWaveMask64) l = true := htb
  rwa [laneActive64_and_full] at h2

/-- Bitwise-subset partial order on 64-lane `EXEC` mask upper bounds (`AmdCertAbsState`). -/
def AmdExecMaskLeq : Option Nat → Option Nat → Prop
  | _,       none    => True
  | some m1, some m2 => ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true
  | none,    some m2 => ∀ l : Fin 64, laneActive64 m2 l = true

def amdExecMaskLeq : Option Nat → Option Nat → Bool
  | _, none    => true
  | a, some m2 => maskSub64 (a.getD fullWaveMask64) m2

def AmdExecMaskConcretizes (a : Option Nat) (dynMask : Nat) : Prop :=
  match a with
  | some m => ∀ l : Fin 64, laneActive64 dynMask l = true → laneActive64 m l = true
  | none   => True

theorem amdExecMaskLeq_sound (a b : Option Nat) (dynMask : Nat)
    (hle : amdExecMaskLeq a b = true)
    (hc : AmdExecMaskConcretizes a dynMask) :
    AmdExecMaskConcretizes b dynMask := by
  cases b with
  | none => trivial
  | some m2 =>
      intro l hl
      cases a with
      | none =>
          exact maskSub64_sound hle l (laneActive64_full l)
      | some m1 =>
          exact maskSub64_sound hle l (hc l hl)

/-! #### 8B. List Indexing & Finite-Support Witness Helpers -/

private def listAllIdxAux {α : Type} (f : Nat → α → Bool) : Nat → List α → Bool
  | _, []      => true
  | i, x :: xs => f i x && listAllIdxAux f (i + 1) xs

private theorem listAllIdxAux_eq_true_iff {α : Type} (f : Nat → α → Bool)
    (k : Nat) (xs : List α) :
    listAllIdxAux f k xs = true ↔
      ∀ (j : Nat) (x : α), xs[j]? = some x → f (k + j) x = true := by
  induction xs generalizing k with
  | nil => simp [listAllIdxAux]
  | cons x xs ih =>
      simp only [listAllIdxAux, Bool.and_eq_true, ih (k + 1)]
      constructor
      · intro ⟨h0, hrest⟩ j y hj
        cases j with
        | zero =>
            simp only [List.getElem?_cons_zero, Option.some.injEq] at hj
            subst hj; simpa using h0
        | succ j' =>
            simp only [List.getElem?_cons_succ] at hj
            have h := hrest j' y hj
            rwa [show k + 1 + j' = k + (j' + 1) by omega] at h
      · intro hall
        refine ⟨by simpa using hall 0 x (by simp), fun j' y hj => ?_⟩
        have h := hall (j' + 1) y (by simpa using hj)
        rwa [show k + (j' + 1) = k + 1 + j' by omega] at h

private def assocLookup {κ α : Type} [BEq κ] : List (κ × α) → κ → Option α
  | [],            _ => none
  | (k, v) :: rest, q => if q == k then some v else assocLookup rest q

private theorem assocLookup_mem {κ α : Type} [BEq κ] [LawfulBEq κ]
    (xs : List (κ × α)) (q : κ) (v : α) (h : assocLookup xs q = some v) :
    (q, v) ∈ xs := by
  induction xs with
  | nil => cases h
  | cons hd tl ih =>
      rcases hd with ⟨k, w⟩
      unfold assocLookup at h
      by_cases hqk : (q == k) = true
      · simp only [hqk, ite_true, Option.some.injEq] at h
        have hqeq : q = k := beq_iff_eq.mp hqk
        subst hqeq; subst h
        exact List.Mem.head tl
      · simp only [hqk, Bool.false_eq_true, ite_false] at h
        exact List.Mem.tail (k, w) (ih h)

/-! #### 8C. Verified Multi-Block CFG Witness Checker for NVPTX (`PtxInstr`) -/

/-- Semantic partial order on `AbsPtxState`. -/
def AbsPtxState.Leq (a b : AbsPtxState) : Prop :=
  (∀ r : String, (a.regs r).Leq (b.regs r)) ∧
  (∀ p : String, AbsPredLeq (a.preds p) (b.preds p))

theorem AbsPtxState.Leq_sound (a b : AbsPtxState) (base : UInt32) (dyn : PtxWarpState)
    (hle : a.Leq b) (hc : a.Concretizes base dyn) : b.Concretizes base dyn :=
  ⟨fun r => AbsLaneVal.Leq_sound _ _ base _ (hle.1 r) (hc.1 r),
   fun p => AbsPredLeq_sound _ _ _ (hle.2 p) (hc.2 p)⟩

/-- Finite-support NVPTX block invariant witness (every omitted register defaults to `.top`,
    every omitted predicate defaults to `none`). -/
structure PtxWitnessState where
  alignBits : Nat := 7
  regs      : List (String × AbsLaneVal 32) := []
  preds     : List (String × Nat) := []

def PtxWitnessState.toAbsState (w : PtxWitnessState) : AbsPtxState := {
  alignBits := w.alignBits
  regs      := fun r => (assocLookup w.regs r).getD .top
  preds     := fun p => assocLookup w.preds p
}

/-- Executable refinement check `a ≤ w`: verifies `a` refines every constrained register and
    predicate in the finite-support witness `w`. -/
def AbsPtxState.leq (a : AbsPtxState) (w : PtxWitnessState) : Bool :=
  w.regs.all (fun kv => (a.regs kv.1).leq kv.2) &&
  w.preds.all (fun kv => absPredLeq (a.preds kv.1) (some kv.2))

theorem AbsPtxState.leq_implies_Leq (a : AbsPtxState) (w : PtxWitnessState)
    (hle : a.leq w = true) : a.Leq w.toAbsState := by
  unfold AbsPtxState.leq at hle
  rw [Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at hle
  refine ⟨fun r => ?_, fun p => ?_⟩
  · dsimp only [PtxWitnessState.toAbsState]
    cases hlk : assocLookup w.regs r with
    | none => simp [AbsLaneVal.Leq]
    | some v =>
        simp only [Option.getD_some]
        exact (AbsLaneVal.leq_eq_true_iff _ _).mp (hle.1 (r, v) (assocLookup_mem w.regs r v hlk))
  · dsimp only [PtxWitnessState.toAbsState]
    cases hlk : assocLookup w.preds p with
    | none => trivial
    | some m =>
        exact (absPredLeq_eq_true_iff _ _).mp (hle.2 (p, m) (assocLookup_mem w.preds p m hlk))

theorem AbsPtxState.leq_sound (a : AbsPtxState) (w : PtxWitnessState)
    (base : UInt32) (dyn : PtxWarpState)
    (hle : a.leq w = true) (hc : a.Concretizes base dyn) :
    w.toAbsState.Concretizes base dyn :=
  AbsPtxState.Leq_sound a w.toAbsState base dyn (AbsPtxState.leq_implies_Leq a w hle) hc

/-- Basic block in a multi-block NVPTX CFG (supports arbitrary diamonds, merges, and loops). -/
structure PtxCfgBlock where
  instrs : List PtxInstr
  succs  : List Nat

/-- Exact concrete execution of a basic block's instruction list. -/
def runPtxBlock (st : PtxWarpState) (instrs : List PtxInstr) : PtxWarpState :=
  instrs.foldl stepPtxInstr st

/-- Abstract execution of a basic block's instruction list. -/
def runAbsPtxBlock (st : AbsPtxState) (instrs : List PtxInstr) : AbsPtxState :=
  instrs.foldl stepAbsPtxInstr st

theorem runAbsPtxBlock_alignBits (st : AbsPtxState) (instrs : List PtxInstr) :
    (runAbsPtxBlock st instrs).alignBits = st.alignBits := by
  induction instrs generalizing st with
  | nil => rfl
  | cons ins rest ih =>
      unfold runAbsPtxBlock at ih ⊢
      simp only [List.foldl_cons]
      rw [ih (stepAbsPtxInstr st ins), stepAbsPtxInstr_alignBits]

theorem runAbsPtxBlock_sound (abs : AbsPtxState) (dyn : PtxWarpState)
    (base : UInt32) (instrs : List PtxInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (runAbsPtxBlock abs instrs).Concretizes base (runPtxBlock dyn instrs) := by
  induction instrs generalizing abs dyn with
  | nil => exact hrel
  | cons ins rest ih =>
      unfold runAbsPtxBlock runPtxBlock at ih ⊢
      simp only [List.foldl_cons]
      have hbits' : (stepAbsPtxInstr abs ins).alignBits = abs.alignBits :=
        stepAbsPtxInstr_alignBits abs ins
      exact ih (stepAbsPtxInstr abs ins) (stepPtxInstr dyn ins)
        (by rw [hbits']; exact hbits) (by rw [hbits']; exact halign)
        (stepAbsPtxInstr_sound abs dyn base ins hbits halign hrel)

/-- Dynamic multi-block CFG reachability indexed by step count `n : Nat` (handles arbitrary
    branches, diamonds, and loops). -/
inductive PtxCfgReachable (cfg : List PtxCfgBlock) (initDyn : PtxWarpState) :
    Nat → Nat → PtxWarpState → Prop where
  | entry : PtxCfgReachable cfg initDyn 0 0 initDyn
  | step {n pc pc' : Nat} {dyn : PtxWarpState} {blk : PtxCfgBlock} :
      PtxCfgReachable cfg initDyn n pc dyn →
      cfg[pc]? = some blk →
      pc' ∈ blk.succs →
      PtxCfgReachable cfg initDyn (n + 1) pc' (runPtxBlock dyn blk.instrs)

/-- Executable multi-block NVPTX CFG witness checker:
    1. Entry witness `witnesses[0]` covers `init`,
    2. Every block `i` passes `checkPtxAstBcf` starting from `witnesses[i]`,
    3. Every CFG edge `i → j ∈ cfg[i].succs` satisfies `post(witnesses[i]) ≤ witnesses[j]`. -/
def checkPtxCfgBcf (init : AbsPtxState) (cfg : List PtxCfgBlock)
    (witnesses : List PtxWitnessState) : Bool :=
  decide (7 ≤ init.alignBits ∧ init.alignBits ≤ 31) &&
  decide (cfg.length > 0) &&
  (witnesses.length == cfg.length) &&
  (match witnesses[0]? with
   | some w0 => init.leq w0
   | none    => false) &&
  listAllIdxAux (fun i blk =>
    match witnesses[i]? with
    | none => false
    | some wi =>
        (wi.alignBits == init.alignBits) &&
        checkPtxAstBcf wi.toAbsState blk.instrs &&
        let post := runAbsPtxBlock wi.toAbsState blk.instrs
        blk.succs.all fun j =>
          match witnesses[j]? with
          | some wj => post.leq wj
          | none    => false
  ) 0 cfg

/-- **Multi-Block CFG Soundness Theorem (NVPTX, `checkPtxCfgBcf_sound`):**
    By induction on dynamic execution step count `n : Nat`, EVERY reachable block `pc` along ANY
    dynamic execution path (arbitrary diamonds and loops) has its concrete state concretized by
    `witnesses[pc]`, and EVERY SMEM access executed in that block is provably
    `MaskedBankConflictFree`. -/
theorem checkPtxCfgBcf_sound (init : AbsPtxState) (cfg : List PtxCfgBlock)
    (witnesses : List PtxWitnessState)
    (hchk : checkPtxCfgBcf init cfg witnesses = true) :
    ∀ (base : UInt32), base.toNat % 2 ^ init.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (initDyn : PtxWarpState), init.Concretizes base initDyn →
    ∀ (n pc : Nat) (dyn : PtxWarpState),
      PtxCfgReachable cfg initDyn n pc dyn →
      (∃ w, witnesses[pc]? = some w ∧ w.toAbsState.Concretizes base dyn) ∧
      (∀ blk, cfg[pc]? = some blk → AllPtxSitesBcf dyn blk.instrs) := by
  unfold checkPtxCfgBcf at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨hlo, hhi⟩, hpos⟩, hlen⟩, hentry⟩, hblks⟩
  have hblks' := (listAllIdxAux_eq_true_iff _ 0 cfg).mp hblks
  intro base halign hbase initDyn hinit
  have hinv : ∀ (n pc : Nat) (dyn : PtxWarpState),
      PtxCfgReachable cfg initDyn n pc dyn →
      ∃ w, witnesses[pc]? = some w ∧ w.alignBits = init.alignBits ∧ w.toAbsState.Concretizes base dyn := by
    intro n pc dyn hreach
    induction hreach with
    | entry =>
        have h0lt : 0 < witnesses.length := by omega
        obtain ⟨w0, hw0⟩ : ∃ w0, witnesses[0]? = some w0 :=
          ⟨witnesses[0], List.getElem?_eq_getElem h0lt⟩
        rw [hw0] at hentry
        obtain ⟨b0, hb0⟩ : ∃ b0, cfg[0]? = some b0 :=
          ⟨cfg[0], List.getElem?_eq_getElem hpos⟩
        have hb0chk := hblks' 0 b0 hb0
        simp only [Nat.zero_add, hw0, Bool.and_eq_true, beq_iff_eq] at hb0chk
        exact ⟨w0, hw0, hb0chk.1.1, AbsPtxState.leq_sound init w0 base initDyn hentry hinit⟩
    | @step n' pc0 pc1 dyn0 blk _ hblk hsucc ih =>
        rcases ih with ⟨wi, hwi, hwiAlign, hwiConc⟩
        have hbi := hblks' pc0 blk hblk
        simp only [Nat.zero_add, hwi, Bool.and_eq_true, beq_iff_eq] at hbi
        have hpostConc : (runAbsPtxBlock wi.toAbsState blk.instrs).Concretizes base
            (runPtxBlock dyn0 blk.instrs) := by
          apply runAbsPtxBlock_sound wi.toAbsState dyn0 base blk.instrs
          · dsimp [PtxWitnessState.toAbsState]; omega
          · dsimp [PtxWitnessState.toAbsState]; rw [hwiAlign]; exact halign
          · exact hwiConc
        have hedge := (List.all_eq_true.mp hbi.2) pc1 hsucc
        cases hwj : witnesses[pc1]? with
        | none => rw [hwj] at hedge; cases hedge
        | some wj =>
            rw [hwj] at hedge
            have hpc1Lt : pc1 < cfg.length := by
              have hltW : pc1 < witnesses.length := (List.getElem?_eq_some_iff.mp hwj).1
              omega
            obtain ⟨blk1, hblk1⟩ : ∃ blk1, cfg[pc1]? = some blk1 :=
              ⟨cfg[pc1], List.getElem?_eq_getElem hpc1Lt⟩
            have hb1 := hblks' pc1 blk1 hblk1
            simp only [Nat.zero_add, hwj, Bool.and_eq_true, beq_iff_eq] at hb1
            exact ⟨wj, rfl, hb1.1.1, AbsPtxState.leq_sound _ wj base _ hedge hpostConc⟩
  intro n pc dyn hreach
  rcases hinv n pc dyn hreach with ⟨w, hw, hwAlign, hwConc⟩
  refine ⟨⟨w, hw, hwConc⟩, fun blk hblk => ?_⟩
  have hbi := hblks' pc blk hblk
  simp only [Nat.zero_add, hw, Bool.and_eq_true, beq_iff_eq] at hbi
  exact checkPtxAstBcf_sound w.toAbsState blk.instrs
    (by dsimp [PtxWitnessState.toAbsState]; omega)
    (by dsimp [PtxWitnessState.toAbsState]; omega)
    hbi.1.2 base (by dsimp [PtxWitnessState.toAbsState]; rw [hwAlign]; exact halign) hbase dyn hwConc

/-! #### 8D. Verified Multi-Block CFG Witness Checker for AMDGPU CDNA3 & CDNA4 (`AmdInstr`) -/

/-- Semantic partial order on `AbsAmdState`. -/
def AbsAmdState.Leq (a b : AbsAmdState) : Prop :=
  (∀ i : Nat, (a.vregs i).Leq (b.vregs i)) ∧
  (∀ i : Nat, (a.sregs i).Leq (b.sregs i)) ∧
  AbsAmdMaskLeq a.masks b.masks

theorem AbsAmdState.Leq_sound (a b : AbsAmdState) (base : UInt32) (dyn : AmdWaveState)
    (hle : a.Leq b) (hc : a.Concretizes base dyn) : b.Concretizes base dyn :=
  ⟨fun i => AbsLaneVal.Leq_sound _ _ base _ (hle.1 i) (hc.1 i),
   fun i => AbsLaneVal.Leq_sound _ _ base _ (hle.2.1 i) (hc.2.1 i),
   AbsAmdMaskLeq_sound _ _ dyn hle.2.2 hc.2.2⟩

/-- Finite-support AMDGPU block invariant witness (omitted VGPRs/SGPRs default to `.top`,
    `masks = none` defaults to full 64-lane `EXEC`). -/
structure AmdWitnessState where
  alignBits : Nat := 8
  vregs     : List (Nat × AbsLaneVal 64) := []
  sregs     : List (Nat × AbsLaneVal 64) := []
  masks     : Option AbsAmdMaskState := none

def AmdWitnessState.toAbsState (w : AmdWitnessState) : AbsAmdState := {
  alignBits := w.alignBits
  vregs     := fun i => (assocLookup w.vregs i).getD .top
  sregs     := fun i => (assocLookup w.sregs i).getD .top
  masks     := w.masks
}

def AbsAmdState.leq (a : AbsAmdState) (w : AmdWitnessState) : Bool :=
  w.vregs.all (fun kv => (a.vregs kv.1).leq kv.2) &&
  w.sregs.all (fun kv => (a.sregs kv.1).leq kv.2) &&
  absAmdMaskLeq a.masks w.masks

theorem AbsAmdState.leq_implies_Leq (a : AbsAmdState) (w : AmdWitnessState)
    (hle : a.leq w = true) : a.Leq w.toAbsState := by
  unfold AbsAmdState.leq at hle
  rw [Bool.and_eq_true, Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at hle
  refine ⟨fun i => ?_, fun i => ?_, (absAmdMaskLeq_eq_true_iff _ _).mp hle.2⟩
  · dsimp only [AmdWitnessState.toAbsState]
    cases hlk : assocLookup w.vregs i with
    | none => simp [AbsLaneVal.Leq]
    | some v =>
        simp only [Option.getD_some]
        exact (AbsLaneVal.leq_eq_true_iff _ _).mp (hle.1.1 (i, v) (assocLookup_mem w.vregs i v hlk))
  · dsimp only [AmdWitnessState.toAbsState]
    cases hlk : assocLookup w.sregs i with
    | none => simp [AbsLaneVal.Leq]
    | some v =>
        simp only [Option.getD_some]
        exact (AbsLaneVal.leq_eq_true_iff _ _).mp (hle.1.2 (i, v) (assocLookup_mem w.sregs i v hlk))

theorem AbsAmdState.leq_sound (a : AbsAmdState) (w : AmdWitnessState)
    (base : UInt32) (dyn : AmdWaveState)
    (hle : a.leq w = true) (hc : a.Concretizes base dyn) :
    w.toAbsState.Concretizes base dyn :=
  AbsAmdState.Leq_sound a w.toAbsState base dyn (AbsAmdState.leq_implies_Leq a w hle) hc

/-- Basic block in a multi-block AMDGPU CFG (CDNA3 / CDNA4). -/
structure AmdCfgBlock where
  instrs : List AmdInstr
  succs  : List Nat

def runAmdBlock (st : AmdWaveState) (instrs : List AmdInstr) : AmdWaveState :=
  instrs.foldl stepAmdInstr st

def runAbsAmdBlock (st : AbsAmdState) (instrs : List AmdInstr) : AbsAmdState :=
  instrs.foldl stepAbsAmdInstr st

theorem runAbsAmdBlock_alignBits (st : AbsAmdState) (instrs : List AmdInstr) :
    (runAbsAmdBlock st instrs).alignBits = st.alignBits := by
  induction instrs generalizing st with
  | nil => rfl
  | cons ins rest ih =>
      unfold runAbsAmdBlock at ih ⊢
      simp only [List.foldl_cons]
      rw [ih (stepAbsAmdInstr st ins), stepAbsAmdInstr_alignBits]

theorem runAbsAmdBlock_sound (abs : AbsAmdState) (dyn : AmdWaveState)
    (base : UInt32) (instrs : List AmdInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (runAbsAmdBlock abs instrs).Concretizes base (runAmdBlock dyn instrs) := by
  induction instrs generalizing abs dyn with
  | nil => exact hrel
  | cons ins rest ih =>
      unfold runAbsAmdBlock runAmdBlock at ih ⊢
      simp only [List.foldl_cons]
      have hbits' : (stepAbsAmdInstr abs ins).alignBits = abs.alignBits :=
        stepAbsAmdInstr_alignBits abs ins
      exact ih (stepAbsAmdInstr abs ins) (stepAmdInstr dyn ins)
        (by rw [hbits']; exact hbits) (by rw [hbits']; exact halign)
        (stepAbsAmdInstr_sound abs dyn base ins hbits halign hrel)

inductive AmdCfgReachable (cfg : List AmdCfgBlock) (initDyn : AmdWaveState) :
    Nat → Nat → AmdWaveState → Prop where
  | entry : AmdCfgReachable cfg initDyn 0 0 initDyn
  | step {n pc pc' : Nat} {dyn : AmdWaveState} {blk : AmdCfgBlock} :
      AmdCfgReachable cfg initDyn n pc dyn →
      cfg[pc]? = some blk →
      pc' ∈ blk.succs →
      AmdCfgReachable cfg initDyn (n + 1) pc' (runAmdBlock dyn blk.instrs)

def checkAmdCfgBcf (arch : AmdGpuArch) (init : AbsAmdState) (cfg : List AmdCfgBlock)
    (witnesses : List AmdWitnessState) : Bool :=
  decide (8 ≤ init.alignBits ∧ init.alignBits ≤ 31) &&
  decide (cfg.length > 0) &&
  (witnesses.length == cfg.length) &&
  (match witnesses[0]? with
   | some w0 => init.leq w0
   | none    => false) &&
  listAllIdxAux (fun i blk =>
    match witnesses[i]? with
    | none => false
    | some wi =>
        (wi.alignBits == init.alignBits) &&
        checkAmdAstBcf arch wi.toAbsState blk.instrs &&
        let post := runAbsAmdBlock wi.toAbsState blk.instrs
        blk.succs.all fun j =>
          match witnesses[j]? with
          | some wj => post.leq wj
          | none    => false
  ) 0 cfg

/-- **Multi-Block CFG Soundness Theorem (AMDGPU CDNA3 & CDNA4, `checkAmdCfgBcf_sound`):**
    By induction on dynamic step count `n : Nat`, EVERY reachable block `pc` along ANY path
    (including diamonds and loops) has its wavefront state concretized by `witnesses[pc]`, and
    EVERY `dsMem` instruction executed in that block is provably `MaskedAmdLdsConflictFree` /
    `MaskedAmdDualLdsConflictFree`. -/
theorem checkAmdCfgBcf_sound (arch : AmdGpuArch) (init : AbsAmdState) (cfg : List AmdCfgBlock)
    (witnesses : List AmdWitnessState)
    (hchk : checkAmdCfgBcf arch init cfg witnesses = true) :
    ∀ (base : UInt32), base.toNat % 2 ^ init.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (initDyn : AmdWaveState), init.Concretizes base initDyn →
    ∀ (n pc : Nat) (dyn : AmdWaveState),
      AmdCfgReachable cfg initDyn n pc dyn →
      (∃ w, witnesses[pc]? = some w ∧ w.toAbsState.Concretizes base dyn) ∧
      (∀ blk, cfg[pc]? = some blk → AllSlicedSitesBcf arch dyn blk.instrs) := by
  unfold checkAmdCfgBcf at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨hlo, hhi⟩, hpos⟩, hlen⟩, hentry⟩, hblks⟩
  have hblks' := (listAllIdxAux_eq_true_iff _ 0 cfg).mp hblks
  intro base halign hbase initDyn hinit
  have hinv : ∀ (n pc : Nat) (dyn : AmdWaveState),
      AmdCfgReachable cfg initDyn n pc dyn →
      ∃ w, witnesses[pc]? = some w ∧ w.alignBits = init.alignBits ∧ w.toAbsState.Concretizes base dyn := by
    intro n pc dyn hreach
    induction hreach with
    | entry =>
        have h0lt : 0 < witnesses.length := by omega
        obtain ⟨w0, hw0⟩ : ∃ w0, witnesses[0]? = some w0 :=
          ⟨witnesses[0], List.getElem?_eq_getElem h0lt⟩
        rw [hw0] at hentry
        obtain ⟨b0, hb0⟩ : ∃ b0, cfg[0]? = some b0 :=
          ⟨cfg[0], List.getElem?_eq_getElem hpos⟩
        have hb0chk := hblks' 0 b0 hb0
        simp only [Nat.zero_add, hw0, Bool.and_eq_true, beq_iff_eq] at hb0chk
        exact ⟨w0, hw0, hb0chk.1.1, AbsAmdState.leq_sound init w0 base initDyn hentry hinit⟩
    | @step n' pc0 pc1 dyn0 blk _ hblk hsucc ih =>
        rcases ih with ⟨wi, hwi, hwiAlign, hwiConc⟩
        have hbi := hblks' pc0 blk hblk
        simp only [Nat.zero_add, hwi, Bool.and_eq_true, beq_iff_eq] at hbi
        have hpostConc : (runAbsAmdBlock wi.toAbsState blk.instrs).Concretizes base
            (runAmdBlock dyn0 blk.instrs) := by
          apply runAbsAmdBlock_sound wi.toAbsState dyn0 base blk.instrs
          · dsimp [AmdWitnessState.toAbsState]; omega
          · dsimp [AmdWitnessState.toAbsState]; rw [hwiAlign]; exact halign
          · exact hwiConc
        have hedge := (List.all_eq_true.mp hbi.2) pc1 hsucc
        cases hwj : witnesses[pc1]? with
        | none => rw [hwj] at hedge; cases hedge
        | some wj =>
            rw [hwj] at hedge
            have hpc1Lt : pc1 < cfg.length := by
              have hltW : pc1 < witnesses.length := (List.getElem?_eq_some_iff.mp hwj).1
              omega
            obtain ⟨blk1, hblk1⟩ : ∃ blk1, cfg[pc1]? = some blk1 :=
              ⟨cfg[pc1], List.getElem?_eq_getElem hpc1Lt⟩
            have hb1 := hblks' pc1 blk1 hblk1
            simp only [Nat.zero_add, hwj, Bool.and_eq_true, beq_iff_eq] at hb1
            exact ⟨wj, rfl, hb1.1.1, AbsAmdState.leq_sound _ wj base _ hedge hpostConc⟩
  intro n pc dyn hreach
  rcases hinv n pc dyn hreach with ⟨w, hw, hwAlign, hwConc⟩
  refine ⟨⟨w, hw, hwConc⟩, fun blk hblk => ?_⟩
  have hbi := hblks' pc blk hblk
  simp only [Nat.zero_add, hw, Bool.and_eq_true, beq_iff_eq] at hbi
  exact checkAmdAstBcf_sound arch w.toAbsState blk.instrs
    (by dsimp [AmdWitnessState.toAbsState]; omega)
    (by dsimp [AmdWitnessState.toAbsState]; omega)
    hbi.1.2 base (by dsimp [AmdWitnessState.toAbsState]; rw [hwAlign]; exact halign) hbase dyn hwConc

/-! #### 8E. String-Free Certificate CFG Witness Checkers & Kernel-Checked Examples -/

/-- Finite-support string-free NVPTX CFG witness (`Nat` register/predicate IDs). -/
structure PtxCertWitnessState where
  alignBits : Nat := 7
  regs      : List (Nat × AbsLaneVal 32) := []
  preds     : List (Nat × Nat) := []

def PtxCertWitnessState.toAbsState (w : PtxCertWitnessState) : PtxCertAbsState := {
  alignBits := w.alignBits
  regs      := fun r => (assocLookup w.regs r).getD .top
  preds     := fun p => assocLookup w.preds p
}

def PtxCertAbsState.leq (a : PtxCertAbsState) (w : PtxCertWitnessState) : Bool :=
  w.regs.all (fun kv => (a.regs kv.1).leq kv.2) &&
  w.preds.all (fun kv => absPredLeq (a.preds kv.1) (some kv.2))

theorem PtxCertAbsState.leq_sound (nm : PtxNameMap) (a : PtxCertAbsState)
    (w : PtxCertWitnessState) (base : UInt32) (dyn : PtxWarpState)
    (hle : a.leq w = true) (hc : a.Concretizes nm base dyn) :
    w.toAbsState.Concretizes nm base dyn := by
  unfold PtxCertAbsState.leq at hle
  rw [Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at hle
  refine ⟨fun r => ?_, fun p => ?_⟩
  · dsimp only [PtxCertWitnessState.toAbsState]
    cases hlk : assocLookup w.regs r with
    | none => trivial
    | some v =>
        simp only [Option.getD_some]
        exact AbsLaneVal.leq_sound _ _ base _
          (hle.1 (r, v) (assocLookup_mem w.regs r v hlk)) (hc.1 r)
  · dsimp only [PtxCertWitnessState.toAbsState]
    cases hlk : assocLookup w.preds p with
    | none => trivial
    | some m =>
        exact absPredLeq_sound _ _ _
          (hle.2 (p, m) (assocLookup_mem w.preds p m hlk)) (hc.2 p)

structure PtxCertCfgBlock where
  instrs : List PtxCertInstr
  succs  : List Nat

def PtxCertCfgBlock.toPtxCfgBlock (nm : PtxNameMap) (b : PtxCertCfgBlock) : PtxCfgBlock :=
  { instrs := b.instrs.map (PtxCertInstr.toPtxInstr nm), succs := b.succs }

def runPtxCertAbsBlock (st : PtxCertAbsState) (instrs : List PtxCertInstr) : PtxCertAbsState :=
  instrs.foldl stepPtxCertAbs st

private theorem runPtxCertAbsBlock_alignBits (st : PtxCertAbsState) (instrs : List PtxCertInstr) :
    (runPtxCertAbsBlock st instrs).alignBits = st.alignBits := by
  induction instrs generalizing st with
  | nil => rfl
  | cons ins rest ih =>
      unfold runPtxCertAbsBlock at ih ⊢
      simp only [List.foldl_cons]
      rw [ih (stepPtxCertAbs st ins), stepPtxCertAbs_alignBits]

private theorem runPtxCertAbsBlock_sound (nm : PtxNameMap) (abs : PtxCertAbsState)
    (dyn : PtxWarpState) (base : UInt32) (instrs : List PtxCertInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes nm base dyn) :
    (runPtxCertAbsBlock abs instrs).Concretizes nm base
      (runPtxBlock dyn (instrs.map (PtxCertInstr.toPtxInstr nm))) := by
  induction instrs generalizing abs dyn with
  | nil => exact hrel
  | cons ins rest ih =>
      unfold runPtxCertAbsBlock runPtxBlock at ih ⊢
      simp only [List.map_cons, List.foldl_cons]
      have hbits' : (stepPtxCertAbs abs ins).alignBits = abs.alignBits :=
        stepPtxCertAbs_alignBits abs ins
      exact ih (stepPtxCertAbs abs ins) (stepPtxInstr dyn (ins.toPtxInstr nm))
        (by rw [hbits']; exact hbits) (by rw [hbits']; exact halign)
        (stepPtxCertAbs_sound nm abs dyn base ins hbits halign hrel)

/-- Fast string-free NVPTX multi-block CFG witness checker (zero `String` ops in `by decide`). -/
def checkPtxCertCfgBcf (init : PtxCertAbsState) (cfg : List PtxCertCfgBlock)
    (witnesses : List PtxCertWitnessState) : Bool :=
  decide (7 ≤ init.alignBits ∧ init.alignBits ≤ 31) &&
  decide (cfg.length > 0) &&
  (witnesses.length == cfg.length) &&
  (match witnesses[0]? with
   | some w0 => init.leq w0
   | none    => false) &&
  listAllIdxAux (fun i blk =>
    match witnesses[i]? with
    | none => false
    | some wi =>
        (wi.alignBits == init.alignBits) &&
        checkPtxCertAstBcf wi.toAbsState blk.instrs &&
        let post := runPtxCertAbsBlock wi.toAbsState blk.instrs
        blk.succs.all fun j =>
          match witnesses[j]? with
          | some wj => post.leq wj
          | none    => false
  ) 0 cfg

/-- End-to-end semantic soundness spec for a multi-block string-free NVPTX CFG certificate. -/
def PtxCertCfgSound (init : PtxCertAbsState) (cfg : List PtxCertCfgBlock)
    (witnesses : List PtxCertWitnessState) : Prop :=
  ∀ (nm : PtxNameMap) (base : UInt32),
    base.toNat % 2 ^ init.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (initDyn : PtxWarpState), init.Concretizes nm base initDyn →
    ∀ (n pc : Nat) (dyn : PtxWarpState),
      PtxCfgReachable (cfg.map (PtxCertCfgBlock.toPtxCfgBlock nm)) initDyn n pc dyn →
      (∃ w, witnesses[pc]? = some w ∧ w.toAbsState.Concretizes nm base dyn) ∧
      (∀ blk, cfg[pc]? = some blk →
        AllPtxSitesBcf dyn (blk.instrs.map (PtxCertInstr.toPtxInstr nm)))

/-- **String-Free Multi-Block NVPTX CFG Certificate Theorem (`ptx_cfg_cert_theorem`):** -/
theorem ptx_cfg_cert_theorem (init : PtxCertAbsState) (cfg : List PtxCertCfgBlock)
    (witnesses : List PtxCertWitnessState)
    (hchk : checkPtxCertCfgBcf init cfg witnesses = true) :
    PtxCertCfgSound init cfg witnesses := by
  unfold checkPtxCertCfgBcf at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨hlo, hhi⟩, hpos⟩, hlen⟩, hentry⟩, hblks⟩
  have hblks' := (listAllIdxAux_eq_true_iff _ 0 cfg).mp hblks
  intro nm base halign hbase initDyn hinit
  have hinv : ∀ (n pc : Nat) (dyn : PtxWarpState),
      PtxCfgReachable (cfg.map (PtxCertCfgBlock.toPtxCfgBlock nm)) initDyn n pc dyn →
      ∃ w, witnesses[pc]? = some w ∧ w.alignBits = init.alignBits ∧ w.toAbsState.Concretizes nm base dyn := by
    intro n pc dyn hreach
    induction hreach with
    | entry =>
        have h0lt : 0 < witnesses.length := by omega
        obtain ⟨w0, hw0⟩ : ∃ w0, witnesses[0]? = some w0 :=
          ⟨witnesses[0], List.getElem?_eq_getElem h0lt⟩
        rw [hw0] at hentry
        obtain ⟨b0, hb0⟩ : ∃ b0, cfg[0]? = some b0 :=
          ⟨cfg[0], List.getElem?_eq_getElem hpos⟩
        have hb0chk := hblks' 0 b0 hb0
        simp only [Nat.zero_add, hw0, Bool.and_eq_true, beq_iff_eq] at hb0chk
        exact ⟨w0, hw0, hb0chk.1.1, PtxCertAbsState.leq_sound nm init w0 base initDyn hentry hinit⟩
    | @step n' pc0 pc1 dyn0 blk _ hblk hsucc ih =>
        rcases ih with ⟨wi, hwi, hwiAlign, hwiConc⟩
        rw [List.getElem?_map] at hblk
        cases hc0 : cfg[pc0]? with
        | none => rw [hc0] at hblk; cases hblk
        | some cblk =>
            rw [hc0, Option.map_some, Option.some.injEq] at hblk
            subst hblk
            have hbi := hblks' pc0 cblk hc0
            simp only [Nat.zero_add, hwi, Bool.and_eq_true, beq_iff_eq] at hbi
            have hpostConc : (runPtxCertAbsBlock wi.toAbsState cblk.instrs).Concretizes nm base
                (runPtxBlock dyn0 (cblk.toPtxCfgBlock nm).instrs) := by
              apply runPtxCertAbsBlock_sound nm wi.toAbsState dyn0 base cblk.instrs
              · dsimp [PtxCertWitnessState.toAbsState]; omega
              · dsimp [PtxCertWitnessState.toAbsState]; rw [hwiAlign]; exact halign
              · exact hwiConc
            have hedge := (List.all_eq_true.mp hbi.2) pc1 hsucc
            cases hwj : witnesses[pc1]? with
            | none => rw [hwj] at hedge; cases hedge
            | some wj =>
                rw [hwj] at hedge
                have hpc1Lt : pc1 < cfg.length := by
                  have hltW : pc1 < witnesses.length := (List.getElem?_eq_some_iff.mp hwj).1
                  omega
                obtain ⟨blk1, hblk1⟩ : ∃ blk1, cfg[pc1]? = some blk1 :=
                  ⟨cfg[pc1], List.getElem?_eq_getElem hpc1Lt⟩
                have hb1 := hblks' pc1 blk1 hblk1
                simp only [Nat.zero_add, hwj, Bool.and_eq_true, beq_iff_eq] at hb1
                exact ⟨wj, rfl, hb1.1.1, PtxCertAbsState.leq_sound nm _ wj base _ hedge hpostConc⟩
  intro n pc dyn hreach
  rcases hinv n pc dyn hreach with ⟨w, hw, hwAlign, hwConc⟩
  refine ⟨⟨w, hw, hwConc⟩, fun blk hblk => ?_⟩
  have hbi := hblks' pc blk hblk
  simp only [Nat.zero_add, hw, Bool.and_eq_true, beq_iff_eq] at hbi
  exact ptx_ast_cert_theorem w.toAbsState blk.instrs
    (by dsimp [PtxCertWitnessState.toAbsState]; omega)
    (by dsimp [PtxCertWitnessState.toAbsState]; omega)
    hbi.1.2 nm base (by dsimp [PtxCertWitnessState.toAbsState]; rw [hwAlign]; exact halign) hbase dyn hwConc

/-- Finite-support string-free AMDGPU CFG witness with true bitwise-subset `EXEC` mask
    refinement (`amdExecMaskLeq`). -/
structure AmdCertWitnessState where
  alignBits : Nat := 8
  vregs     : List (Nat × AbsLaneVal 64) := []
  sregs     : List (Nat × AbsLaneVal 64) := []
  execMask  : Option Nat := none

def AmdCertWitnessState.toAbsState (w : AmdCertWitnessState) : AmdCertAbsState := {
  alignBits := w.alignBits
  vregs     := fun i => (assocLookup w.vregs i).getD .top
  sregs     := fun i => (assocLookup w.sregs i).getD .top
  execMask  := w.execMask
}

def AmdCertAbsState.leq (a : AmdCertAbsState) (w : AmdCertWitnessState) : Bool :=
  w.vregs.all (fun kv => (a.vregs kv.1).leq kv.2) &&
  w.sregs.all (fun kv => (a.sregs kv.1).leq kv.2) &&
  amdExecMaskLeq a.execMask w.execMask

theorem AmdCertAbsState.leq_sound (a : AmdCertAbsState) (w : AmdCertWitnessState)
    (base : UInt32) (dyn : AmdWaveState)
    (hle : a.leq w = true) (hc : a.Concretizes base dyn) :
    w.toAbsState.Concretizes base dyn := by
  unfold AmdCertAbsState.leq at hle
  rw [Bool.and_eq_true, Bool.and_eq_true, List.all_eq_true, List.all_eq_true] at hle
  refine ⟨fun i => ?_, fun i => ?_, amdExecMaskLeq_sound a.execMask w.execMask dyn.execMask hle.2 hc.2.2⟩
  · dsimp only [AmdCertWitnessState.toAbsState]
    cases hlk : assocLookup w.vregs i with
    | none => trivial
    | some v =>
        simp only [Option.getD_some]
        exact AbsLaneVal.leq_sound _ _ base _
          (hle.1.1 (i, v) (assocLookup_mem w.vregs i v hlk)) (hc.1 i)
  · dsimp only [AmdCertWitnessState.toAbsState]
    cases hlk : assocLookup w.sregs i with
    | none => trivial
    | some v =>
        simp only [Option.getD_some]
        exact AbsLaneVal.leq_sound _ _ base _
          (hle.1.2 (i, v) (assocLookup_mem w.sregs i v hlk)) (hc.2.1 i)

structure AmdCertCfgBlock where
  instrs : List AmdCertInstr
  succs  : List Nat

def AmdCertCfgBlock.toAmdCfgBlock (b : AmdCertCfgBlock) : AmdCfgBlock :=
  { instrs := b.instrs.map AmdCertInstr.toAmdInstr, succs := b.succs }

def runAmdCertAbsBlock (st : AmdCertAbsState) (instrs : List AmdCertInstr) : AmdCertAbsState :=
  instrs.foldl stepAmdCertAbs st

private theorem runAmdCertAbsBlock_alignBits (st : AmdCertAbsState) (instrs : List AmdCertInstr) :
    (runAmdCertAbsBlock st instrs).alignBits = st.alignBits := by
  induction instrs generalizing st with
  | nil => rfl
  | cons ins rest ih =>
      unfold runAmdCertAbsBlock at ih ⊢
      simp only [List.foldl_cons]
      rw [ih (stepAmdCertAbs st ins), stepAmdCertAbs_alignBits]

private theorem runAmdCertAbsBlock_sound (abs : AmdCertAbsState)
    (dyn : AmdWaveState) (base : UInt32) (instrs : List AmdCertInstr)
    (hbits : abs.alignBits ≤ 32)
    (halign : base.toNat % 2 ^ abs.alignBits = 0)
    (hrel : abs.Concretizes base dyn) :
    (runAmdCertAbsBlock abs instrs).Concretizes base
      (runAmdBlock dyn (instrs.map AmdCertInstr.toAmdInstr)) := by
  induction instrs generalizing abs dyn with
  | nil => exact hrel
  | cons ins rest ih =>
      unfold runAmdCertAbsBlock runAmdBlock at ih ⊢
      simp only [List.map_cons, List.foldl_cons]
      have hbits' : (stepAmdCertAbs abs ins).alignBits = abs.alignBits :=
        stepAmdCertAbs_alignBits abs ins
      exact ih (stepAmdCertAbs abs ins) (stepAmdInstr dyn ins.toAmdInstr)
        (by rw [hbits']; exact hbits) (by rw [hbits']; exact halign)
        (stepAmdCertAbs_sound abs dyn base ins hbits halign hrel)

/-- Fast string-free AMDGPU multi-block CFG witness checker (zero `String` ops in `by decide`). -/
def checkAmdCertCfgBcf (arch : AmdGpuArch) (init : AmdCertAbsState)
    (cfg : List AmdCertCfgBlock) (witnesses : List AmdCertWitnessState) : Bool :=
  decide (8 ≤ init.alignBits ∧ init.alignBits ≤ 31) &&
  decide (cfg.length > 0) &&
  (witnesses.length == cfg.length) &&
  (match witnesses[0]? with
   | some w0 => init.leq w0
   | none    => false) &&
  listAllIdxAux (fun i blk =>
    match witnesses[i]? with
    | none => false
    | some wi =>
        (wi.alignBits == init.alignBits) &&
        checkAmdCertAstBcf arch wi.toAbsState blk.instrs &&
        let post := runAmdCertAbsBlock wi.toAbsState blk.instrs
        blk.succs.all fun j =>
          match witnesses[j]? with
          | some wj => post.leq wj
          | none    => false
  ) 0 cfg

/-- End-to-end semantic soundness spec for a multi-block string-free AMDGPU CFG certificate. -/
def AmdCertCfgSound (arch : AmdGpuArch) (init : AmdCertAbsState)
    (cfg : List AmdCertCfgBlock) (witnesses : List AmdCertWitnessState) : Prop :=
  ∀ (base : UInt32),
    base.toNat % 2 ^ init.alignBits = 0 → base.toNat < 2 ^ 31 →
    ∀ (initDyn : AmdWaveState), init.Concretizes base initDyn →
    ∀ (n pc : Nat) (dyn : AmdWaveState),
      AmdCfgReachable (cfg.map AmdCertCfgBlock.toAmdCfgBlock) initDyn n pc dyn →
      (∃ w, witnesses[pc]? = some w ∧ w.toAbsState.Concretizes base dyn) ∧
      (∀ blk, cfg[pc]? = some blk →
        AllSlicedSitesBcf arch dyn (blk.instrs.map AmdCertInstr.toAmdInstr))

/-- **String-Free Multi-Block AMDGPU CFG Certificate Theorem (`amd_cfg_cert_theorem`):** -/
theorem amd_cfg_cert_theorem (arch : AmdGpuArch) (init : AmdCertAbsState)
    (cfg : List AmdCertCfgBlock) (witnesses : List AmdCertWitnessState)
    (hchk : checkAmdCertCfgBcf arch init cfg witnesses = true) :
    AmdCertCfgSound arch init cfg witnesses := by
  unfold checkAmdCertCfgBcf at hchk
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hchk
  rcases hchk with ⟨⟨⟨⟨⟨hlo, hhi⟩, hpos⟩, hlen⟩, hentry⟩, hblks⟩
  have hblks' := (listAllIdxAux_eq_true_iff _ 0 cfg).mp hblks
  intro base halign hbase initDyn hinit
  have hinv : ∀ (n pc : Nat) (dyn : AmdWaveState),
      AmdCfgReachable (cfg.map AmdCertCfgBlock.toAmdCfgBlock) initDyn n pc dyn →
      ∃ w, witnesses[pc]? = some w ∧ w.alignBits = init.alignBits ∧ w.toAbsState.Concretizes base dyn := by
    intro n pc dyn hreach
    induction hreach with
    | entry =>
        have h0lt : 0 < witnesses.length := by omega
        obtain ⟨w0, hw0⟩ : ∃ w0, witnesses[0]? = some w0 :=
          ⟨witnesses[0], List.getElem?_eq_getElem h0lt⟩
        rw [hw0] at hentry
        obtain ⟨b0, hb0⟩ : ∃ b0, cfg[0]? = some b0 :=
          ⟨cfg[0], List.getElem?_eq_getElem hpos⟩
        have hb0chk := hblks' 0 b0 hb0
        simp only [Nat.zero_add, hw0, Bool.and_eq_true, beq_iff_eq] at hb0chk
        exact ⟨w0, hw0, hb0chk.1.1, AmdCertAbsState.leq_sound init w0 base initDyn hentry hinit⟩
    | @step n' pc0 pc1 dyn0 blk _ hblk hsucc ih =>
        rcases ih with ⟨wi, hwi, hwiAlign, hwiConc⟩
        rw [List.getElem?_map] at hblk
        cases hc0 : cfg[pc0]? with
        | none => rw [hc0] at hblk; cases hblk
        | some cblk =>
            rw [hc0, Option.map_some, Option.some.injEq] at hblk
            subst hblk
            have hbi := hblks' pc0 cblk hc0
            simp only [Nat.zero_add, hwi, Bool.and_eq_true, beq_iff_eq] at hbi
            have hpostConc : (runAmdCertAbsBlock wi.toAbsState cblk.instrs).Concretizes base
                (runAmdBlock dyn0 cblk.toAmdCfgBlock.instrs) := by
              apply runAmdCertAbsBlock_sound wi.toAbsState dyn0 base cblk.instrs
              · dsimp [AmdCertWitnessState.toAbsState]; omega
              · dsimp [AmdCertWitnessState.toAbsState]; rw [hwiAlign]; exact halign
              · exact hwiConc
            have hedge := (List.all_eq_true.mp hbi.2) pc1 hsucc
            cases hwj : witnesses[pc1]? with
            | none => rw [hwj] at hedge; cases hedge
            | some wj =>
                rw [hwj] at hedge
                have hpc1Lt : pc1 < cfg.length := by
                  have hltW : pc1 < witnesses.length := (List.getElem?_eq_some_iff.mp hwj).1
                  omega
                obtain ⟨blk1, hblk1⟩ : ∃ blk1, cfg[pc1]? = some blk1 :=
                  ⟨cfg[pc1], List.getElem?_eq_getElem hpc1Lt⟩
                have hb1 := hblks' pc1 blk1 hblk1
                simp only [Nat.zero_add, hwj, Bool.and_eq_true, beq_iff_eq] at hb1
                exact ⟨wj, rfl, hb1.1.1, AmdCertAbsState.leq_sound _ wj base _ hedge hpostConc⟩
  intro n pc dyn hreach
  rcases hinv n pc dyn hreach with ⟨w, hw, hwAlign, hwConc⟩
  refine ⟨⟨w, hw, hwConc⟩, fun blk hblk => ?_⟩
  have hbi := hblks' pc blk hblk
  simp only [Nat.zero_add, hw, Bool.and_eq_true, beq_iff_eq] at hbi
  exact amd_ast_cert_theorem arch w.toAbsState blk.instrs
    (by dsimp [AmdCertWitnessState.toAbsState]; omega)
    (by dsimp [AmdCertWitnessState.toAbsState]; omega)
    hbi.1.2 base (by dsimp [AmdCertWitnessState.toAbsState]; rw [hwAlign]; exact halign) hbase dyn hwConc

/-! #### 8F. Kernel-Checked Multi-Block CFG Example Theorems (Zero `String`s) -/

/-- Sample 5-block NVPTX diamond + loop CFG:
    - Block 0 (entry): computes `r1 = base + lane * 16`, branches to Block 1 or Block 2.
    - Block 1 (then-branch): sets scratch `r5 = 1`, executes `ld.shared.b128 [r1]`, jumps to Block 3.
    - Block 2 (else-branch): sets scratch `r5 = 2`, `elect.sync p0`, `@p0 st.shared.b32 [r5]`, jumps to Block 3.
    - Block 3 (loop header): diamond join widens `r5 → .top` and `p0 → none` while preserving
      `r1 = base + lane * 16`, executes `ld.shared.b128 [r1]`, invalidates `r5`, loops `3 → 3` or exits `3 → 4`.
    - Block 4 (epilogue): executes `st.shared.b128 [r1]`. -/
def samplePtxDiamondLoopCfg : List PtxCertCfgBlock :=
  [ { instrs := [ .mad 1 .laneId (.lit 16) (.reg 0) ]
    , succs  := [1, 2] }
  , { instrs := [ .mov 5 (.lit 1)
                , .smemMem .b128 .load .none (.reg 1) 0 ]
    , succs  := [3] }
  , { instrs := [ .mov 5 (.lit 2)
                , .electSync 0
                , .smemMem .b32 .store (.pos 0) (.reg 5) 0 ]
    , succs  := [3] }
  , { instrs := [ .smemMem .b128 .load .none (.reg 1) 0
                , .invalidate 5 ]
    , succs  := [3, 4] }
  , { instrs := [ .smemMem .b128 .store .none (.reg 1) 0 ]
    , succs  := [] } ]

def samplePtxDiamondLoopWitnesses : List PtxCertWitnessState :=
  let shLane16 : AbsLaneVal 32 := .shifted (fun l => UInt32.ofNat (l.val * 16))
  [ { alignBits := 7, regs := [(0, .shifted (laneVec32Const 0))] }
  , { alignBits := 7, regs := [(1, shLane16)] }
  , { alignBits := 7, regs := [(1, shLane16)] }
  , { alignBits := 7, regs := [(1, shLane16)] }
  , { alignBits := 7, regs := [(1, shLane16)] } ]

set_option maxRecDepth 8192 in
/-- **Kernel-Checked Multi-Block NVPTX Diamond + Loop CFG Proof:**
    Proves `AllPtxSitesBcf` at EVERY reachable block along ANY dynamic path (arbitrary loop trip
    counts & diamond choices) for EVERY 128B-aligned runtime base `< 2 GiB`. -/
theorem samplePtxDiamondLoopCfg_sound :
    PtxCertCfgSound ((PtxCertAbsState.init 7).withBaseReg 0)
      samplePtxDiamondLoopCfg samplePtxDiamondLoopWitnesses :=
  ptx_cfg_cert_theorem ((PtxCertAbsState.init 7).withBaseReg 0)
    samplePtxDiamondLoopCfg samplePtxDiamondLoopWitnesses (by decide)

/-- Sample 5-block AMDGPU CDNA4 (`gfx950`, 64-bank LDS) diamond + loop CFG exercising
    non-trivial `EXEC` subset joins (`0xFFFF ⊂ 0xFFFFFFFF ⊂ fullWaveMask64`):
    - Block 0 (entry): computes `v3 = (v0 << 4) + v10` (`base + lane * 16`), splits to `[1, 2]`.
    - Block 1 (16-lane branch): `v_cmpx_lt_u32 exec, v0, 16` (`EXEC = 0xFFFF`), `ds_read_b128 v[4:7], v3`, jumps to `3`.
    - Block 2 (32-lane branch): `v_cmpx_lt_u32 exec, v0, 32` (`EXEC = 0xFFFFFFFF`), `ds_read_b128 v[4:7], v3`, jumps to `3`.
    - Block 3 (loop header): joins with `EXEC ⊆ 0xFFFFFFFF` (`maskSub64 0xFFFF 0xFFFFFFFF = true`),
      executes `ds_read_b128 v[4:7], v3`, loops `3 → 3` or exits `3 → 4`.
    - Block 4 (epilogue): executes `ds_write_b128 v3, v[4:7]`. -/
def sampleAmdCdna4LoopCfg : List AmdCertCfgBlock :=
  [ { instrs := [ .triOp .lshlAdd ⟨.vgpr, 3⟩ (.reg ⟨.vgpr, 0⟩) (.lit 4) (.reg ⟨.vgpr, 10⟩) ]
    , succs  := [1, 2] }
  , { instrs := [ .cmpxExec .lt false (.reg ⟨.vgpr, 0⟩) (.lit 16)
                , .dsMem .b128 .load (.reg ⟨.vgpr, 3⟩) [0] (some ⟨.vgpr, 4, 7⟩) ]
    , succs  := [3] }
  , { instrs := [ .cmpxExec .lt false (.reg ⟨.vgpr, 0⟩) (.lit 32)
                , .dsMem .b128 .load (.reg ⟨.vgpr, 3⟩) [0] (some ⟨.vgpr, 4, 7⟩) ]
    , succs  := [3] }
  , { instrs := [ .dsMem .b128 .load (.reg ⟨.vgpr, 3⟩) [0] (some ⟨.vgpr, 4, 7⟩) ]
    , succs  := [3, 4] }
  , { instrs := [ .dsMem .b128 .store (.reg ⟨.vgpr, 3⟩) [0] none ]
    , succs  := [] } ]

def sampleAmdCdna4LoopWitnesses : List AmdCertWitnessState :=
  let shLane16 : AbsLaneVal 64 := .shifted (fun l => UInt32.ofNat (l.val * 16))
  [ { alignBits := 8
    , vregs     := [(0, .exact laneVecId), (10, .shifted (laneVecConst 0))]
    , execMask  := some fullWaveMask64 }
  , { alignBits := 8
    , vregs     := [(0, .exact laneVecId), (3, shLane16)]
    , execMask  := some fullWaveMask64 }
  , { alignBits := 8
    , vregs     := [(0, .exact laneVecId), (3, shLane16)]
    , execMask  := some fullWaveMask64 }
  , { alignBits := 8
    , vregs     := [(3, shLane16)]
    , execMask  := some 0xFFFFFFFF }
  , { alignBits := 8
    , vregs     := [(3, shLane16)]
    , execMask  := some 0xFFFFFFFF } ]

set_option maxRecDepth 8192 in
/-- **Kernel-Checked Multi-Block AMDGPU CDNA4 Loop CFG Proof:**
    Proves `AllSlicedSitesBcf .cdna4` along EVERY dynamic execution path (arbitrary loop trip
    counts & `EXEC` subset merges) for EVERY 256B-aligned runtime LDS base `< 2 GiB`. -/
theorem sampleAmdCdna4LoopCfg_sound :
    AmdCertCfgSound .cdna4 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩)
      sampleAmdCdna4LoopCfg sampleAmdCdna4LoopWitnesses :=
  amd_cfg_cert_theorem .cdna4 ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩)
    sampleAmdCdna4LoopCfg sampleAmdCdna4LoopWitnesses (by decide)

/-! ### 9. Lifted Bounds Safety & Intra-Warp / Wavefront Write-Race Freedom (`checkPtxAstSafe`, `checkAmdAstSafe`) -/

/-! #### 9A. NVPTX Static SMEM Bounds Safety & Byte Write-Race Freedom -/

/-- Exact masked shared-memory bounds safety for a 32-lane NVPTX warp access:
    every active lane's byte interval `[addr l, addr l + w.bytesPerAccess)` stays within
    `smemLimitBytes`. -/
def MaskedPtxSmemInBounds (w : AccessWidth) (mask : Nat) (smemLimitBytes : Nat)
    (addr : Fin 32 → Nat) : Prop :=
  ∀ l : Fin 32, laneActive32 mask l = true → addr l + w.bytesPerAccess ≤ smemLimitBytes

/-- Executable checker for `MaskedPtxSmemInBounds`. -/
def checkMaskedPtxSmemInBounds (w : AccessWidth) (mask : Nat) (smemLimitBytes : Nat)
    (addr : Fin 32 → Nat) : Bool :=
  (List.finRange 32).all fun l =>
    if laneActive32 mask l then decide (addr l + w.bytesPerAccess ≤ smemLimitBytes) else true

theorem checkMaskedPtxSmemInBounds_eq_true_iff (w : AccessWidth) (mask : Nat)
    (smemLimitBytes : Nat) (addr : Fin 32 → Nat) :
    checkMaskedPtxSmemInBounds w mask smemLimitBytes addr = true ↔
      MaskedPtxSmemInBounds w mask smemLimitBytes addr := by
  unfold checkMaskedPtxSmemInBounds MaskedPtxSmemInBounds
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h l hl
    have hstep := h l
    simp only [hl, ite_true, decide_eq_true_eq] at hstep
    exact hstep
  · intro h l
    by_cases hl : laneActive32 mask l = true
    · simp only [hl, ite_true, decide_eq_true_eq]
      exact h l hl
    · simp [hl]

theorem maskedPtxSmemInBounds_mono (w : AccessWidth) (m1 m2 : Nat) (smemLimitBytes : Nat)
    (addr : Fin 32 → Nat)
    (hsub : ∀ l : Fin 32, laneActive32 m1 l = true → laneActive32 m2 l = true)
    (h : MaskedPtxSmemInBounds w m2 smemLimitBytes addr) :
    MaskedPtxSmemInBounds w m1 smemLimitBytes addr :=
  fun l hl => h l (hsub l hl)

theorem maskedPtxSmemInBounds_of_emptyMask32 (w : AccessWidth) (mask : Nat)
    (smemLimitBytes : Nat) (addr : Fin 32 → Nat)
    (h : ((mask &&& fullWarpMask32) == 0) = true) :
    MaskedPtxSmemInBounds w mask smemLimitBytes addr := by
  intro l hl
  have hz : mask &&& fullWarpMask32 = 0 := beq_iff_eq.mp h
  have h1 : laneActive32 (mask &&& fullWarpMask32) l = true := by
    rwa [laneActive32_and_full]
  rw [hz] at h1
  simp [laneActive32] at h1

theorem maskedWarpByteWriteRaceFree_mono (w : AccessWidth) (m1 m2 : Nat)
    (addr : Fin 32 → Nat)
    (hsub : ∀ l : Fin 32, laneActive32 m1 l = true → laneActive32 m2 l = true)
    (h : MaskedWarpByteWriteRaceFree w m2 addr) :
    MaskedWarpByteWriteRaceFree w m1 addr :=
  fun l1 l2 ha1 ha2 hne => h l1 l2 (hsub l1 ha1) (hsub l2 ha2) hne

theorem maskedWarpByteWriteRaceFree_of_isAtMostOneLane32 (w : AccessWidth) (mask : Nat)
    (addr : Fin 32 → Nat) (h : isAtMostOneLane32 mask = true) :
    MaskedWarpByteWriteRaceFree w mask addr := by
  intro l1 l2 ha1 ha2 hne
  have ha1' : laneActive32 (mask &&& fullWarpMask32) l1 = true := by
    rwa [laneActive32_and_full]
  have ha2' : laneActive32 (mask &&& fullWarpMask32) l2 = true := by
    rwa [laneActive32_and_full]
  unfold isAtMostOneLane32 at h
  simp only [Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_finRange, true_and] at h
  rcases h with hz | ⟨c, hc⟩
  · rw [hz] at ha1'; simp [laneActive32] at ha1'
  · rw [hc] at ha1' ha2'
    unfold laneActive32 at ha1' ha2'
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow, decide_eq_true_eq] at ha1' ha2'
    exact absurd (Fin.ext (by omega)) hne

theorem maskedWarpByteWriteRaceFree_ptxSite_shifted (w : AccessWidth) (mask : Nat)
    (v : LaneVec32) (off : Int) (base : UInt32)
    (hbase : base.toNat < 2 ^ 31)
    (hsite : ∀ l, ptxSiteAddrFn v off l < 2 ^ 31) :
    MaskedWarpByteWriteRaceFree w mask (ptxSiteAddrFn (fun l => v l + base) off) ↔
      MaskedWarpByteWriteRaceFree w mask (ptxSiteAddrFn v off) := by
  have hfun : ∀ l, ptxSiteAddrFn (fun i => v i + base) off l =
      ptxSiteAddrFn v off l + base.toNat := by
    intro l
    rw [ptxSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hsite l; omega)]
  unfold MaskedWarpByteWriteRaceFree
  constructor
  · intro h l1 l2 ha1 ha2 hne
    have h' := h l1 l2 ha1 ha2 hne
    rw [hfun l1, hfun l2] at h'
    omega
  · intro h l1 l2 ha1 ha2 hne
    have h' := h l1 l2 ha1 ha2 hne
    rw [hfun l1, hfun l2]
    omega

/-- **Whole-Program NVPTX Safety Spec (`AllPtxSitesSafe`):**
    Asserts that every `smemMem` instruction reached during exact 32-lane NVPTX execution
    simultaneously satisfies:
    1. `MaskedBankConflictFree` (hardware bank-conflict freedom),
    2. `MaskedPtxSmemInBounds` (every active lane's byte span within `smemLimitBytes`), and
    3. `MaskedWarpByteWriteRaceFree` (for all `.store` sites, zero intra-warp byte write races). -/
def AllPtxSitesSafe (smemLimitBytes : Nat) : PtxWarpState → List PtxInstr → Prop
  | _, [] => True
  | st, ins :: rest =>
      (match ins with
       | .smemMem _ w kind guard addrOp off =>
           match st.evalOperand addrOp with
           | some va =>
               let mask := st.evalGuardMask guard
               let addr := ptxSiteAddrFn va off
               MaskedBankConflictFree kind w mask addr ∧
               MaskedPtxSmemInBounds w mask smemLimitBytes addr ∧
               (kind = .store → MaskedWarpByteWriteRaceFree w mask addr)
           | none => True
       | _ => True) ∧
      AllPtxSitesSafe smemLimitBytes (stepPtxInstr st ins) rest

private def checkPtxSiteSafe (smemLimitBytes maxBaseBytes : Nat) (kind : AccessKind)
    (w : AccessWidth) (off : Int) (absMask : Nat) (absAddr : AbsLaneVal 32) : Bool :=
  if (absMask &&& fullWarpMask32) == 0 then true
  else
    match absAddr with
    | .exact va =>
        let addr := ptxSiteAddrFn va off
        let bcfOk := isAtMostOneLane32 absMask || (fastMaskedBankStats kind w absMask addr).1
        let bndOk := checkMaskedPtxSmemInBounds w absMask smemLimitBytes addr
        let raceOk :=
          if kind == .store then
            isAtMostOneLane32 absMask || checkMaskedWarpByteWriteRaceFree w absMask addr
          else true
        bcfOk && bndOk && raceOk
    | .shifted va =>
        let addr := ptxSiteAddrFn va off
        let noWrap := (List.finRange 32).all fun l => decide (addr l < 2 ^ 31)
        let bcfOk := isAtMostOneLane32 absMask || (fastMaskedBankStats kind w absMask addr).1
        let bndOk :=
          decide (maxBaseBytes < 2 ^ 31) &&
          (List.finRange 32).all fun l =>
            if laneActive32 absMask l then
              decide (addr l + maxBaseBytes + w.bytesPerAccess ≤ smemLimitBytes)
            else true
        let raceOk :=
          if kind == .store then
            isAtMostOneLane32 absMask || checkMaskedWarpByteWriteRaceFree w absMask addr
          else true
        noWrap && bcfOk && bndOk && raceOk
    | .top => false

private def ptxSiteSafeGoal (smemLimitBytes : Nat) (kind : AccessKind) (w : AccessWidth)
    (off : Int) (dynMask : Nat) : Option LaneVec32 → Prop
  | some va =>
      let addr := ptxSiteAddrFn va off
      MaskedBankConflictFree kind w dynMask addr ∧
      MaskedPtxSmemInBounds w dynMask smemLimitBytes addr ∧
      (kind = .store → MaskedWarpByteWriteRaceFree w dynMask addr)
  | none => True

private theorem checkPtxSiteSafe_sound (smemLimitBytes maxBaseBytes : Nat) (kind : AccessKind)
    (w : AccessWidth) (off : Int) (dynMask absMask : Nat) (absAddr : AbsLaneVal 32)
    (dynAddr : Option LaneVec32) (base : UInt32)
    (h128 : base.toNat % 128 = 0) (hbase : base.toNat < 2 ^ 31)
    (hbaseMax : base.toNat ≤ maxBaseBytes)
    (hmaskMono : ∀ l, laneActive32 dynMask l = true → laneActive32 absMask l = true)
    (hop : absAddr.Concretizes base dynAddr)
    (hhere : checkPtxSiteSafe smemLimitBytes maxBaseBytes kind w off absMask absAddr = true) :
    ptxSiteSafeGoal smemLimitBytes kind w off dynMask dynAddr := by
  unfold checkPtxSiteSafe at hhere
  unfold ptxSiteSafeGoal
  cases dynAddr with
  | none => trivial
  | some d =>
      by_cases hemp : ((absMask &&& fullWarpMask32) == 0) = true
      · have hone : isAtMostOneLane32 absMask = true := by
          unfold isAtMostOneLane32; simp [hemp]
        refine ⟨maskedBankConflictFree_mono kind w dynMask absMask _ hmaskMono
                  (maskedBankConflictFree_of_isAtMostOneLane32 kind w absMask _ hone),
                maskedPtxSmemInBounds_mono w dynMask absMask smemLimitBytes _ hmaskMono
                  (maskedPtxSmemInBounds_of_emptyMask32 w absMask smemLimitBytes _ hemp),
                fun _ => maskedWarpByteWriteRaceFree_mono w dynMask absMask _ hmaskMono
                  (maskedWarpByteWriteRaceFree_of_isAtMostOneLane32 w absMask _ hone)⟩
      · simp only [hemp, Bool.false_eq_true, ite_false] at hhere
        cases absAddr with
        | top => cases hhere
        | exact va =>
            rw [funext hop]
            simp only [Bool.and_eq_true] at hhere
            rcases hhere with ⟨⟨hbcf, hbnd⟩, hrace⟩
            refine ⟨?_, ?_, ?_⟩
            · apply maskedBankConflictFree_mono kind w dynMask absMask _ hmaskMono
              rw [Bool.or_eq_true] at hbcf
              rcases hbcf with hone | hfast
              · exact maskedBankConflictFree_of_isAtMostOneLane32 kind w absMask _ hone
              · exact (fastMaskedBankStats_bcf_iff kind w absMask _).mp hfast
            · apply maskedPtxSmemInBounds_mono w dynMask absMask smemLimitBytes _ hmaskMono
              exact (checkMaskedPtxSmemInBounds_eq_true_iff w absMask smemLimitBytes _).mp hbnd
            · intro hst
              subst hst
              have hstEq : (AccessKind.store == AccessKind.store) = true := rfl
              simp only [hstEq, ite_true, Bool.or_eq_true] at hrace
              apply maskedWarpByteWriteRaceFree_mono w dynMask absMask _ hmaskMono
              rcases hrace with hone | hr
              · exact maskedWarpByteWriteRaceFree_of_isAtMostOneLane32 w absMask _ hone
              · exact (checkMaskedWarpByteWriteRaceFree_eq_true_iff w absMask _).mp hr
        | shifted va =>
            rw [funext hop]
            simp only [Bool.and_eq_true] at hhere
            rcases hhere with ⟨⟨⟨hnowrap, hbcf⟩, hbnd⟩, hrace⟩
            have hlt : ∀ l, ptxSiteAddrFn va off l < 2 ^ 31 := by
              simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, forall_const] at hnowrap
              exact hnowrap
            refine ⟨?_, ?_, ?_⟩
            · apply maskedBankConflictFree_mono kind w dynMask absMask _ hmaskMono
              rw [Bool.or_eq_true] at hbcf
              rcases hbcf with hone | hfast
              · exact maskedBankConflictFree_of_isAtMostOneLane32 kind w absMask _ hone
              · exact (maskedBankConflictFree_ptxSite_shifted kind w absMask va off base h128 hbase hlt).mpr
                  ((fastMaskedBankStats_bcf_iff kind w absMask _).mp hfast)
            · intro l hl
              have hlAbs := hmaskMono l hl
              have hball := (List.all_eq_true.mp hbnd.2) l (List.mem_finRange l)
              simp only [hlAbs, ite_true, decide_eq_true_eq] at hball
              rw [ptxSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hlt l; omega)]
              omega
            · intro hst
              subst hst
              have hstEq : (AccessKind.store == AccessKind.store) = true := rfl
              simp only [hstEq, ite_true, Bool.or_eq_true] at hrace
              apply maskedWarpByteWriteRaceFree_mono w dynMask absMask _ hmaskMono
              rcases hrace with hone | hr
              · exact maskedWarpByteWriteRaceFree_of_isAtMostOneLane32 w absMask _ hone
              · exact (maskedWarpByteWriteRaceFree_ptxSite_shifted w absMask va off base hbase hlt).mpr
                  ((checkMaskedWarpByteWriteRaceFree_eq_true_iff w absMask _).mp hr)

/-- Fail-closed executable safety verifier for parsed NVPTX ASTs (`List PtxInstr`):
    verifies bank-conflict freedom + static SMEM bounds (`smemLimitBytes`) + intra-warp byte
    write-race freedom for every SMEM access. Defaults `maxBaseBytes := 0` (static SMEM `base = 0`),
    or pass any upper bound `maxBaseBytes` on the symbolic aligned base register. -/
def checkPtxAstSafe (smemLimitBytes : Nat) (maxBaseBytes : Nat := 0) :
    AbsPtxState → List PtxInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .smemMem _ w kind guard addrOp off =>
            checkPtxSiteSafe smemLimitBytes maxBaseBytes kind w off
              (st.evalGuardMask guard) (st.evalOperand addrOp)
        | _ => true
      okHere && checkPtxAstSafe smemLimitBytes maxBaseBytes (stepAbsPtxInstr st ins) rest

/-- **End-to-End NVPTX AST Safety Theorem (`checkPtxAstSafe_sound`):**
    If `checkPtxAstSafe smemLimitBytes maxBaseBytes abs prog = true` (with `7 ≤ abs.alignBits ≤ 31`),
    then for EVERY `2^alignBits`-aligned base `base : UInt32` (`base.toNat < 2^31`,
    `base.toNat ≤ maxBaseBytes`) and EVERY concretizing warp state `dyn`, EVERY SMEM instruction
    reached during execution simultaneously satisfies `MaskedBankConflictFree`,
    `MaskedPtxSmemInBounds`, and (for stores) `MaskedWarpByteWriteRaceFree`. -/
theorem checkPtxAstSafe_sound (smemLimitBytes : Nat) (maxBaseBytes : Nat := 0)
    (abs : AbsPtxState) (prog : List PtxInstr)
    (hlo : 7 ≤ abs.alignBits) (hhi : abs.alignBits ≤ 31)
    (hchk : checkPtxAstSafe smemLimitBytes maxBaseBytes abs prog = true) :
    ∀ (base : UInt32),
      base.toNat % 2 ^ abs.alignBits = 0 →
      base.toNat < 2 ^ 31 →
      base.toNat ≤ maxBaseBytes →
    ∀ (dyn : PtxWarpState), abs.Concretizes base dyn →
      AllPtxSitesSafe smemLimitBytes dyn prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase hbaseMax dyn hrel
      simp only [checkPtxAstSafe, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      unfold AllPtxSitesSafe
      constructor
      · cases ins with
        | smemMem _ w kind guard addrOp off =>
            exact checkPtxSiteSafe_sound smemLimitBytes maxBaseBytes kind w off _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase hbaseMax
              (abs.evalGuardMask_mono dyn base guard hrel)
              (abs.evalOperand_sound dyn base addrOp hrel) hhere
        | _ => trivial
      · have hbits' : (stepAbsPtxInstr abs ins).alignBits = abs.alignBits :=
          stepAbsPtxInstr_alignBits abs ins
        exact ih (stepAbsPtxInstr abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase hbaseMax (stepPtxInstr dyn ins)
          (stepAbsPtxInstr_sound abs dyn base ins (by omega) halign hrel)

/-! #### 9B. AMDGPU CDNA3 & CDNA4 Static LDS Bounds Safety & Write-Collision Freedom -/

/-- Alias matching `AmdLdsModel.lean`'s `MaskedAmdLdsWriteCollisionFree`. -/
abbrev MaskedAmdWriteCollisionFree := MaskedAmdLdsWriteCollisionFree
abbrev checkMaskedAmdWriteCollisionFree := checkMaskedAmdLdsWriteCollisionFree

/-- Exact masked LDS bounds safety for a 64-lane AMDGPU wavefront access:
    every active lane's byte interval `[addr l, addr l + w.bytesPerAccess)` stays within
    `ldsLimitBytes`. -/
def MaskedAmdLdsInBounds (w : AmdLdsWidth) (mask : Nat) (ldsLimitBytes : Nat)
    (addr : Fin 64 → Nat) : Prop :=
  ∀ l : Fin 64, laneActive64 mask l = true → addr l + w.bytesPerAccess ≤ ldsLimitBytes

/-- Executable checker for `MaskedAmdLdsInBounds`. -/
def checkMaskedAmdLdsInBounds (w : AmdLdsWidth) (mask : Nat) (ldsLimitBytes : Nat)
    (addr : Fin 64 → Nat) : Bool :=
  (List.finRange 64).all fun l =>
    if laneActive64 mask l then decide (addr l + w.bytesPerAccess ≤ ldsLimitBytes) else true

theorem checkMaskedAmdLdsInBounds_eq_true_iff (w : AmdLdsWidth) (mask : Nat)
    (ldsLimitBytes : Nat) (addr : Fin 64 → Nat) :
    checkMaskedAmdLdsInBounds w mask ldsLimitBytes addr = true ↔
      MaskedAmdLdsInBounds w mask ldsLimitBytes addr := by
  unfold checkMaskedAmdLdsInBounds MaskedAmdLdsInBounds
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h l hl
    have hstep := h l
    simp only [hl, ite_true, decide_eq_true_eq] at hstep
    exact hstep
  · intro h l
    by_cases hl : laneActive64 mask l = true
    · simp only [hl, ite_true, decide_eq_true_eq]
      exact h l hl
    · simp [hl]

theorem maskedAmdLdsInBounds_mono (w : AmdLdsWidth) (m1 m2 : Nat) (ldsLimitBytes : Nat)
    (addr : Fin 64 → Nat)
    (hsub : ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true)
    (h : MaskedAmdLdsInBounds w m2 ldsLimitBytes addr) :
    MaskedAmdLdsInBounds w m1 ldsLimitBytes addr :=
  fun l hl => h l (hsub l hl)

theorem maskedAmdLdsInBounds_of_emptyMask64 (w : AmdLdsWidth) (mask : Nat)
    (ldsLimitBytes : Nat) (addr : Fin 64 → Nat)
    (h : ((mask &&& fullWaveMask64) == 0) = true) :
    MaskedAmdLdsInBounds w mask ldsLimitBytes addr := by
  intro l hl
  have hz : mask &&& fullWaveMask64 = 0 := beq_iff_eq.mp h
  have h1 : laneActive64 (mask &&& fullWaveMask64) l = true := by
    rwa [laneActive64_and_full]
  rw [hz] at h1
  simp [laneActive64] at h1

theorem maskedAmdLdsWriteCollisionFree_mono (w : AmdLdsWidth) (m1 m2 : Nat)
    (addr : Fin 64 → Nat)
    (hsub : ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true)
    (h : MaskedAmdLdsWriteCollisionFree w m2 addr) :
    MaskedAmdLdsWriteCollisionFree w m1 addr :=
  fun l1 l2 j1 j2 ha1 ha2 hw => h l1 l2 j1 j2 (hsub l1 ha1) (hsub l2 ha2) hw

theorem maskedAmdLdsWriteCollisionFree_empty (w : AmdLdsWidth) (addr : Fin 64 → Nat) :
    MaskedAmdLdsWriteCollisionFree w 0 addr := by
  intro l1 _ _ _ ha1
  simp [laneActive64] at ha1

theorem maskedAmdLdsWriteCollisionFree_of_isAtMostOneLane64 (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) (h : isAtMostOneLane64 mask = true) :
    MaskedAmdLdsWriteCollisionFree w mask addr := by
  apply maskedAmdLdsWriteCollisionFree_mono w mask (mask &&& fullWaveMask64) addr
    (fun l hl => by rw [laneActive64_and_full]; exact hl)
  unfold isAtMostOneLane64 at h
  simp only [Bool.or_eq_true, beq_iff_eq, List.any_eq_true, List.mem_finRange, true_and] at h
  rcases h with hz | ⟨c, hc⟩
  · rw [hz]; exact maskedAmdLdsWriteCollisionFree_empty w addr
  · rw [hc]; exact maskedAmdLdsWriteCollisionFree_single_lane w c addr

theorem maskedAmdLdsWriteCollisionFree_amdSite_shifted (w : AmdLdsWidth) (mask : Nat)
    (v : LaneVec64) (off : Nat) (base : UInt32)
    (h256 : base.toNat % 256 = 0) (hbase : base.toNat < 2 ^ 31)
    (hsite : ∀ l, amdSiteAddrFn v off l < 2 ^ 31) :
    MaskedAmdLdsWriteCollisionFree w mask (amdSiteAddrFn (fun l => v l + base) off) ↔
      MaskedAmdLdsWriteCollisionFree w mask (amdSiteAddrFn v off) := by
  have hfun : ∀ l, amdSiteAddrFn (fun i => v i + base) off l =
      amdSiteAddrFn v off l + base.toNat := by
    intro l
    rw [amdSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hsite l; omega)]
  have hword : ∀ a1 a2 j1 j2,
      amdWordAddr (a1 + base.toNat) j1 = amdWordAddr (a2 + base.toNat) j2 ↔
        amdWordAddr a1 j1 = amdWordAddr a2 j2 := by
    intro a1 a2 j1 j2
    unfold amdWordAddr
    omega
  unfold MaskedAmdLdsWriteCollisionFree
  constructor
  · intro h l1 l2 j1 j2 ha1 ha2 hw
    exact h l1 l2 j1 j2 ha1 ha2 (by rw [hfun l1, hfun l2]; exact (hword _ _ _ _).mpr hw)
  · intro h l1 l2 j1 j2 ha1 ha2 hw
    rw [hfun l1, hfun l2] at hw
    exact h l1 l2 j1 j2 ha1 ha2 ((hword _ _ _ _).mp hw)

/-- **Whole-Program AMDGPU Safety Spec (`AllAmdSitesSafe`):**
    Asserts that every `dsMem` instruction reached during exact 64-lane AMDGPU execution
    simultaneously satisfies:
    1. `MaskedAmdLdsConflictFree` / `MaskedAmdDualLdsConflictFree` (bank-conflict freedom),
    2. `MaskedAmdLdsInBounds` (every active lane's byte span within `ldsLimitBytes`), and
    3. `MaskedAmdLdsWriteCollisionFree` (for all `.store` sites, zero intra-wavefront dword
       write-write collisions). -/
def AllAmdSitesSafe (arch : AmdGpuArch) (ldsLimitBytes : Nat) : AmdWaveState → List AmdInstr → Prop
  | _, [] => True
  | st, ins :: rest =>
      (match ins with
       | .dsMem _ w kind addrOp offs _ =>
           match st.evalOperand addrOp with
           | some va =>
               (match offs with
                | [o0, o1] =>
                    MaskedAmdDualLdsConflictFree arch kind w st.execMask
                      (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)
                | _ =>
                    ∀ off ∈ offs, MaskedAmdLdsConflictFree arch kind w st.execMask
                      (amdSiteAddrFn va off)) ∧
               (∀ off ∈ offs, MaskedAmdLdsInBounds w st.execMask ldsLimitBytes
                 (amdSiteAddrFn va off)) ∧
               (kind = .store →
                 ∀ off ∈ offs, MaskedAmdLdsWriteCollisionFree w st.execMask
                   (amdSiteAddrFn va off))
           | none => True
       | _ => True) ∧
      AllAmdSitesSafe arch ldsLimitBytes (stepAmdInstr st ins) rest

private def checkAmdDsSiteSafe (arch : AmdGpuArch) (ldsLimitBytes maxBaseBytes : Nat)
    (kind : AccessKind) (w : AmdLdsWidth) (offs : List Nat)
    (absMask : Nat) (absAddr : AbsLaneVal 64) : Bool :=
  if (absMask &&& fullWaveMask64) == 0 then true
  else
    let bcfOk := checkAmdDsSiteOk arch kind w offs absMask absAddr
    let bndAndRaceOk :=
      match absAddr with
      | .exact va =>
          offs.all fun off =>
            let addr := amdSiteAddrFn va off
            let bndOk := checkMaskedAmdLdsInBounds w absMask ldsLimitBytes addr
            let raceOk :=
              if kind == .store then
                isAtMostOneLane64 absMask || checkMaskedAmdLdsWriteCollisionFree w absMask addr
              else true
            bndOk && raceOk
      | .shifted va =>
          decide (maxBaseBytes < 2 ^ 31) &&
          offs.all fun off =>
            let addr := amdSiteAddrFn va off
            let noWrap := (List.finRange 64).all fun l => decide (addr l < 2 ^ 31)
            let bndOk := (List.finRange 64).all fun l =>
              if laneActive64 absMask l then
                decide (addr l + maxBaseBytes + w.bytesPerAccess ≤ ldsLimitBytes)
              else true
            let raceOk :=
              if kind == .store then
                isAtMostOneLane64 absMask || checkMaskedAmdLdsWriteCollisionFree w absMask addr
              else true
            noWrap && bndOk && raceOk
      | .top => false
    bcfOk && bndAndRaceOk

private def amdDsSiteSafeGoal (arch : AmdGpuArch) (ldsLimitBytes : Nat) (kind : AccessKind)
    (w : AmdLdsWidth) (offs : List Nat) (dynMask : Nat) : Option LaneVec64 → Prop
  | some va =>
      (match offs with
       | [o0, o1] =>
           MaskedAmdDualLdsConflictFree arch kind w dynMask
             (amdSiteAddrFn va o0) (amdSiteAddrFn va o1)
       | _ =>
           ∀ off ∈ offs, MaskedAmdLdsConflictFree arch kind w dynMask
             (amdSiteAddrFn va off)) ∧
      (∀ off ∈ offs, MaskedAmdLdsInBounds w dynMask ldsLimitBytes
        (amdSiteAddrFn va off)) ∧
      (kind = .store →
        ∀ off ∈ offs, MaskedAmdLdsWriteCollisionFree w dynMask
          (amdSiteAddrFn va off))
  | none => True

private theorem checkAmdDsSiteSafe_sound (arch : AmdGpuArch) (ldsLimitBytes maxBaseBytes : Nat)
    (kind : AccessKind) (w : AmdLdsWidth) (offs : List Nat)
    (dynMask absMask : Nat) (absAddr : AbsLaneVal 64) (dynAddr : Option LaneVec64) (base : UInt32)
    (h256 : base.toNat % 256 = 0) (hbase : base.toNat < 2 ^ 31)
    (hbaseMax : base.toNat ≤ maxBaseBytes)
    (hmaskMono : ∀ l, laneActive64 dynMask l = true → laneActive64 absMask l = true)
    (hhere : checkAmdDsSiteSafe arch ldsLimitBytes maxBaseBytes kind w offs absMask absAddr = true)
    (hop : absAddr.Concretizes base dynAddr) :
    amdDsSiteSafeGoal arch ldsLimitBytes kind w offs dynMask dynAddr := by
  unfold checkAmdDsSiteSafe at hhere
  unfold amdDsSiteSafeGoal
  cases dynAddr with
  | none => trivial
  | some d =>
      by_cases hemp : ((absMask &&& fullWaveMask64) == 0) = true
      · have hone : isAtMostOneLane64 absMask = true := by
          unfold isAtMostOneLane64; simp [hemp]
        refine ⟨?_, fun off _ => maskedAmdLdsInBounds_mono w dynMask absMask ldsLimitBytes _ hmaskMono
                      (maskedAmdLdsInBounds_of_emptyMask64 w absMask ldsLimitBytes _ hemp),
                fun _ off _ => maskedAmdLdsWriteCollisionFree_mono w dynMask absMask _ hmaskMono
                      (maskedAmdLdsWriteCollisionFree_of_isAtMostOneLane64 w absMask _ hone)⟩
        cases offs with
        | nil => intro _ h; cases h
        | cons o0 tl =>
            cases tl with
            | nil =>
                intro off _
                exact maskedAmdLdsConflictFree_mono arch kind w dynMask absMask _ hmaskMono
                  (maskedAmdLdsConflictFree_of_isAtMostOneLane64 arch kind w absMask _ hone)
            | cons o1 tl2 =>
                cases tl2 with
                | nil =>
                    exact maskedAmdDualLdsConflictFree_mono arch kind w dynMask absMask _ _ hmaskMono
                      (maskedAmdDualLdsConflictFree_of_emptyMask64 arch kind w absMask _ _ hemp)
                | cons o2 tail =>
                    intro off _
                    exact maskedAmdLdsConflictFree_mono arch kind w dynMask absMask _ hmaskMono
                      (maskedAmdLdsConflictFree_of_isAtMostOneLane64 arch kind w absMask _ hone)
      · simp only [hemp, Bool.false_eq_true, ite_false, Bool.and_eq_true] at hhere
        rcases hhere with ⟨hbcf, hbr⟩
        have hbcfGoal := checkAmdDsSiteBcf_sound arch kind w offs dynMask absMask absAddr
          (some d) base h256 hbase hmaskMono hbcf hop
        refine ⟨hbcfGoal, ?_, ?_⟩
        · cases absAddr with
          | top => cases hbr
          | exact va =>
              intro off hoff
              rw [funext hop]
              have hitem := (List.all_eq_true.mp hbr) off hoff
              rw [Bool.and_eq_true] at hitem
              exact maskedAmdLdsInBounds_mono w dynMask absMask ldsLimitBytes _ hmaskMono
                ((checkMaskedAmdLdsInBounds_eq_true_iff w absMask ldsLimitBytes _).mp hitem.1)
          | shifted va =>
              intro off hoff l hl
              rw [funext hop]
              rw [Bool.and_eq_true] at hbr
              have hitem := (List.all_eq_true.mp hbr.2) off hoff
              simp only [Bool.and_eq_true] at hitem
              have hlt : ∀ i, amdSiteAddrFn va off i < 2 ^ 31 := by
                have h' := hitem.1.1
                simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, forall_const] at h'
                exact h'
              have hlAbs := hmaskMono l hl
              have hball := (List.all_eq_true.mp hitem.1.2) l (List.mem_finRange l)
              simp only [hlAbs, ite_true, decide_eq_true_eq] at hball
              rw [amdSiteAddrFn_add_shift, Nat.mod_eq_of_lt (by have := hlt l; omega)]
              omega
        · intro hst off hoff
          subst hst
          cases absAddr with
          | top => cases hbr
          | exact va =>
              rw [funext hop]
              have hitem := (List.all_eq_true.mp hbr) off hoff
              have hstEq : (AccessKind.store == AccessKind.store) = true := rfl
              simp only [Bool.and_eq_true, hstEq, ite_true, Bool.or_eq_true] at hitem
              apply maskedAmdLdsWriteCollisionFree_mono w dynMask absMask _ hmaskMono
              rcases hitem.2 with hone | hr
              · exact maskedAmdLdsWriteCollisionFree_of_isAtMostOneLane64 w absMask _ hone
              · exact (checkMaskedAmdLdsWriteCollisionFree_eq_true_iff w absMask _).mp hr
          | shifted va =>
              rw [funext hop]
              rw [Bool.and_eq_true] at hbr
              have hitem := (List.all_eq_true.mp hbr.2) off hoff
              have hstEq : (AccessKind.store == AccessKind.store) = true := rfl
              simp only [Bool.and_eq_true, hstEq, ite_true, Bool.or_eq_true] at hitem
              have hlt : ∀ i, amdSiteAddrFn va off i < 2 ^ 31 := by
                have h' := hitem.1.1
                simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, forall_const] at h'
                exact h'
              apply maskedAmdLdsWriteCollisionFree_mono w dynMask absMask _ hmaskMono
              rcases hitem.2 with hone | hr
              · exact maskedAmdLdsWriteCollisionFree_of_isAtMostOneLane64 w absMask _ hone
              · exact (maskedAmdLdsWriteCollisionFree_amdSite_shifted w absMask va off base h256 hbase hlt).mpr
                  ((checkMaskedAmdLdsWriteCollisionFree_eq_true_iff w absMask _).mp hr)

/-- Fail-closed executable safety verifier for parsed AMDGPU ASTs (`List AmdInstr`):
    verifies bank-conflict freedom + static LDS bounds (`ldsLimitBytes`) + intra-wavefront
    dword write-collision freedom for every `dsMem` instruction. -/
def checkAmdAstSafe (arch : AmdGpuArch) (ldsLimitBytes : Nat) (maxBaseBytes : Nat := 0) :
    AbsAmdState → List AmdInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .dsMem _ w kind addrOp offs _ =>
            checkAmdDsSiteSafe arch ldsLimitBytes maxBaseBytes kind w offs
              st.effExecMask (st.evalOperand addrOp)
        | _ => true
      okHere && checkAmdAstSafe arch ldsLimitBytes maxBaseBytes (stepAbsAmdInstr st ins) rest

/-- **End-to-End AMDGPU AST Safety Theorem (`checkAmdAstSafe_sound`):**
    If `checkAmdAstSafe arch ldsLimitBytes maxBaseBytes abs prog = true` (with
    `8 ≤ abs.alignBits ≤ 31`), then for EVERY `2^alignBits`-aligned base `base : UInt32`
    (`base.toNat < 2^31`, `base.toNat ≤ maxBaseBytes`) and EVERY concretizing wavefront state
    `dyn`, EVERY `dsMem` instruction reached during execution simultaneously satisfies
    `MaskedAmdLdsConflictFree` / `MaskedAmdDualLdsConflictFree`, `MaskedAmdLdsInBounds`, and
    (for stores) `MaskedAmdLdsWriteCollisionFree`. -/
theorem checkAmdAstSafe_sound (arch : AmdGpuArch) (ldsLimitBytes : Nat) (maxBaseBytes : Nat := 0)
    (abs : AbsAmdState) (prog : List AmdInstr)
    (hlo : 8 ≤ abs.alignBits) (hhi : abs.alignBits ≤ 31)
    (hchk : checkAmdAstSafe arch ldsLimitBytes maxBaseBytes abs prog = true) :
    ∀ (base : UInt32),
      base.toNat % 2 ^ abs.alignBits = 0 →
      base.toNat < 2 ^ 31 →
      base.toNat ≤ maxBaseBytes →
    ∀ (dyn : AmdWaveState), abs.Concretizes base dyn →
      AllAmdSitesSafe arch ldsLimitBytes dyn prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase hbaseMax dyn hrel
      simp only [checkAmdAstSafe, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      unfold AllAmdSitesSafe
      constructor
      · cases ins with
        | dsMem _ w kind addrOp offs _ =>
            exact checkAmdDsSiteSafe_sound arch ldsLimitBytes maxBaseBytes kind w offs _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase hbaseMax
              (abs.effExecMask_mono dyn base hrel) hhere
              (abs.evalOperand_sound dyn base addrOp hrel)
        | _ => trivial
      · have hbits' : (stepAbsAmdInstr abs ins).alignBits = abs.alignBits :=
          stepAbsAmdInstr_alignBits abs ins
        exact ih (stepAbsAmdInstr abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase hbaseMax (stepAmdInstr dyn ins)
          (stepAbsAmdInstr_sound abs dyn base ins (by omega) halign hrel)

/-! #### 9C. String-Free Certificate Safety Checkers & Kernel-Checked Smoke Theorems -/

def checkPtxCertAstSafe (smemLimitBytes : Nat) (maxBaseBytes : Nat := 0) :
    PtxCertAbsState → List PtxCertInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .smemMem w kind guard addrOp off =>
            checkPtxSiteSafe smemLimitBytes maxBaseBytes kind w off
              (st.evalGuardMask guard) (st.evalOperand addrOp)
        | _ => true
      okHere && checkPtxCertAstSafe smemLimitBytes maxBaseBytes (stepPtxCertAbs st ins) rest

def PtxCertAstSafeSound (smemLimitBytes maxBaseBytes : Nat) (abs : PtxCertAbsState)
    (prog : List PtxCertInstr) : Prop :=
  ∀ (nm : PtxNameMap) (base : UInt32),
    base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 → base.toNat ≤ maxBaseBytes →
    ∀ (dyn : PtxWarpState), abs.Concretizes nm base dyn →
      AllPtxSitesSafe smemLimitBytes dyn (prog.map (PtxCertInstr.toPtxInstr nm))

theorem ptx_ast_safe_cert_theorem (smemLimitBytes maxBaseBytes : Nat)
    (abs : PtxCertAbsState) (prog : List PtxCertInstr)
    (hlo : 7 ≤ abs.alignBits := by decide) (hhi : abs.alignBits ≤ 31 := by decide)
    (hchk : checkPtxCertAstSafe smemLimitBytes maxBaseBytes abs prog = true) :
    PtxCertAstSafeSound smemLimitBytes maxBaseBytes abs prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro nm base halign hbase hbaseMax dyn hrel
      simp only [checkPtxCertAstSafe, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      simp only [List.map_cons]
      unfold AllPtxSitesSafe
      constructor
      · cases ins with
        | smemMem w kind guard addrOp off =>
            exact checkPtxSiteSafe_sound smemLimitBytes maxBaseBytes kind w off _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase hbaseMax
              (abs.evalGuardMask_mono nm dyn base guard hrel)
              (abs.evalOperand_sound nm dyn base addrOp hrel) hhere
        | _ => trivial
      · have hbits' : (stepPtxCertAbs abs ins).alignBits = abs.alignBits :=
          stepPtxCertAbs_alignBits abs ins
        exact ih (stepPtxCertAbs abs ins) (by omega) (by omega) hrest nm base
          (by rw [hbits']; exact halign) hbase hbaseMax (stepPtxInstr dyn (ins.toPtxInstr nm))
          (stepPtxCertAbs_sound nm abs dyn base ins (by omega) halign hrel)

def checkAmdCertAstSafe (arch : AmdGpuArch) (ldsLimitBytes : Nat) (maxBaseBytes : Nat := 0) :
    AmdCertAbsState → List AmdCertInstr → Bool
  | _, [] => true
  | st, ins :: rest =>
      let okHere :=
        match ins with
        | .dsMem w kind addrOp offs _ =>
            checkAmdDsSiteSafe arch ldsLimitBytes maxBaseBytes kind w offs
              st.effExecMask (st.evalOperand addrOp)
        | _ => true
      okHere && checkAmdCertAstSafe arch ldsLimitBytes maxBaseBytes (stepAmdCertAbs st ins) rest

def AmdCertAstSafeSound (arch : AmdGpuArch) (ldsLimitBytes maxBaseBytes : Nat)
    (abs : AmdCertAbsState) (prog : List AmdCertInstr) : Prop :=
  ∀ (base : UInt32),
    base.toNat % 2 ^ abs.alignBits = 0 → base.toNat < 2 ^ 31 → base.toNat ≤ maxBaseBytes →
    ∀ (dyn : AmdWaveState), abs.Concretizes base dyn →
      AllAmdSitesSafe arch ldsLimitBytes dyn (prog.map AmdCertInstr.toAmdInstr)

theorem amd_ast_safe_cert_theorem (arch : AmdGpuArch) (ldsLimitBytes maxBaseBytes : Nat)
    (abs : AmdCertAbsState) (prog : List AmdCertInstr)
    (hlo : 8 ≤ abs.alignBits := by decide) (hhi : abs.alignBits ≤ 31 := by decide)
    (hchk : checkAmdCertAstSafe arch ldsLimitBytes maxBaseBytes abs prog = true) :
    AmdCertAstSafeSound arch ldsLimitBytes maxBaseBytes abs prog := by
  induction prog generalizing abs with
  | nil => intro _ _ _ _ _ _; trivial
  | cons ins rest ih =>
      intro base halign hbase hbaseMax dyn hrel
      simp only [checkAmdCertAstSafe, Bool.and_eq_true] at hchk
      rcases hchk with ⟨hhere, hrest⟩
      simp only [List.map_cons]
      unfold AllAmdSitesSafe
      constructor
      · cases ins with
        | dsMem w kind addrOp offs _ =>
            exact checkAmdDsSiteSafe_sound arch ldsLimitBytes maxBaseBytes kind w offs _ _ _ _ base
              (by simpa using mod_pow2_of_ge hlo halign) hbase hbaseMax
              (abs.effExecMask_mono dyn base hrel) hhere
              (abs.evalOperand_sound dyn base addrOp hrel)
        | _ => trivial
      · have hbits' : (stepAmdCertAbs abs ins).alignBits = abs.alignBits :=
          stepAmdCertAbs_alignBits abs ins
        exact ih (stepAmdCertAbs abs ins) (by omega) (by omega) hrest base
          (by rw [hbits']; exact halign) hbase hbaseMax (stepAmdInstr dyn ins.toAmdInstr)
          (stepAmdCertAbs_sound abs dyn base ins (by omega) halign hrel)

/-- Sample NVPTX store + load program verified simultaneously for bank-conflict freedom,
    48 KiB SMEM bounds safety (`base ≤ 16384`), and intra-warp byte write-race freedom. -/
def samplePtxSafeProg : List PtxCertInstr :=
  [ .mad 1 .laneId (.lit 16) (.reg 0)
  , .smemMem .b128 .store .none (.reg 1) 0
  , .smemMem .b128 .load .none (.reg 1) 0 ]

set_option maxRecDepth 8192 in
theorem samplePtxSafeProg_sound :
    PtxCertAstSafeSound 49152 16384 ((PtxCertAbsState.init 7).withBaseReg 0) samplePtxSafeProg :=
  ptx_ast_safe_cert_theorem 49152 16384 ((PtxCertAbsState.init 7).withBaseReg 0) samplePtxSafeProg
    (by decide) (by decide) (by decide)

/-- Sample AMDGPU CDNA4 store + load program verified simultaneously for 64-bank conflict freedom,
    160 KiB LDS bounds safety (`base ≤ 65536`), and intra-wavefront write-collision freedom. -/
def sampleAmdSafeProg : List AmdCertInstr :=
  [ .triOp .lshlAdd ⟨.vgpr, 3⟩ (.reg ⟨.vgpr, 0⟩) (.lit 4) (.reg ⟨.vgpr, 10⟩)
  , .dsMem .b128 .store (.reg ⟨.vgpr, 3⟩) [0] none
  , .dsMem .b128 .load (.reg ⟨.vgpr, 3⟩) [0] (some ⟨.vgpr, 4, 7⟩) ]

set_option maxRecDepth 8192 in
theorem sampleAmdSafeProg_cdna4_sound :
    AmdCertAstSafeSound .cdna4 (160 * 1024) 65536
      ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdSafeProg :=
  amd_ast_safe_cert_theorem .cdna4 (160 * 1024) 65536
    ((AmdCertAbsState.init 8).withBaseReg ⟨.vgpr, 10⟩) sampleAmdSafeProg
    (by decide) (by decide) (by decide)

end TileCert.Isa
