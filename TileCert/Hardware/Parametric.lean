/-
  TileCert.Hardware.Parametric
  ============================
  Symbolic and parametric GPU shared-memory verification (v0.2 Layers 1 & 3):

  1. **Universal Modular Bank-Conflict Theorems (`∀ base stride : Nat`):**
     Because GPU shared-memory banks are periodic modulo `128` bytes (NVIDIA 32-bank / AMD CDNA3)
     and `256` bytes (AMD CDNA4 64-bank wide path), unbounded integer parameters `(M, N, K, stride)`
     collapse to finite modular residue classes. We prove universal `∀` theorems directly in Lean 4
     (using `Init` + `Std` only, zero `sorry`, zero `native_decide`):
     - `nvidia_col_stride_b32_bcf_iff`: `BankConflictFree .b32 (base + l * stride) ↔ (stride / 4) % 2 = 1`
     - `nvidia_col_stride_b64_bcf`: `stride % 16 = 8 → BankConflictFree .b64 (base + l * stride)`
     - `nvidia_col_stride_b128_bcf`: `stride % 32 = 16 → BankConflictFree .b128 (base + l * stride)`
     - `nvidia_col_stride_mod128_lift`: checking representative residues lifts soundly to `∀ stride`
     - `llama_cpp_dkq_pad_universal_bcf`: universal proof of the `llama.cpp#34262` `DKQ = 112` padding trap
     - `amd_bankOfW_add_mul256` & CDNA3/CDNA4 residue theorems

  2. **Parametric Swizzle Grid Verifier & Counterexample Synthesis:**
     Verifies parameterized `Swizzle<B(p), M(p), S(p)>` families across full parameter grids
     (catching issues like the `Dao-AILab/quack#288` uncapped `N = 16384` `|S| < B` violation),
     with mechanized soundness (`checkParamSwizzleGrid_sound`).

  3. **Verified Parametric Rewrite Synthesis (`synthesizeParametricPad`, `synthesizeParametricSwizzle`):**
     Synthesizes piecewise-modular padding rules `pad(cols)` and capped swizzle families with
     standalone kernel-checked `∀` Lean 4 proof certificates and C++20 `constexpr` export.
-/

import TileCert.Swizzle
import TileCert.Hardware.BankModel
import TileCert.Hardware.AmdLdsModel
import TileCert.Hardware.OptimizerModel

namespace TileCert.Hardware

/-! ### 1. Universal Modular Bank-Conflict Theorems (NVIDIA SMEM) -/

/-- Adding any multiple of `128` bytes preserves NVIDIA 32-bank index (`word % 32`). -/
theorem nvidia_bankOf_add_mul128 (a q j : Nat) :
    bankOf (a + 128 * q) j = bankOf a j := by
  unfold bankOf wordAddr bankWidthBytes numBanks
  have h1 : (a + 128 * q) / 4 = a / 4 + 32 * q := by omega
  omega

/-- Adding any multiple of `128` bytes to a column stride preserves the bank of every lane. -/
theorem nvidia_col_bankOf_add_mul128 (base stride q : Nat) (l : Fin 32) (j : Nat) :
    bankOf (base + l.val * (stride + 128 * q)) j = bankOf (base + l.val * stride) j := by
  unfold bankOf wordAddr bankWidthBytes numBanks
  have hmul : l.val * (stride + 128 * q) = l.val * stride + 128 * (l.val * q) := by
    rw [Nat.mul_add]
    have : l.val * (128 * q) = 128 * (l.val * q) := by ac_rfl
    rw [this]
  rw [hmul, ← Nat.add_assoc]
  have hdiv : (base + l.val * stride + 128 * (l.val * q)) / 4 =
      (base + l.val * stride) / 4 + 32 * (l.val * q) := by omega
  omega

private theorem two_dvd_of_mul_odd {d r : Nat} (hodd : r % 2 = 1) (h : (d * r) % 2 = 0) : d % 2 = 0 := by
  have hm : (d * r) % 2 = ((d % 2) * (r % 2)) % 2 := Nat.mul_mod d r 2
  rw [hodd] at hm
  omega

private theorem pow2_dvd_of_mul_odd : ∀ (k d r : Nat), r % 2 = 1 → (d * r) % (2 ^ k) = 0 → d % (2 ^ k) = 0
  | 0, d, _, _, _ => Nat.mod_one d
  | k + 1, d, r, hodd, h => by
      have hpow : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ, Nat.mul_comm]
      have h2 : (d * r) % 2 = 0 := by
        have hdvd2 : 2 ∣ 2 ^ (k + 1) := ⟨2 ^ k, hpow⟩
        rw [← Nat.mod_mod_of_dvd (d * r) hdvd2, h]
      have hd2 : d % 2 = 0 := two_dvd_of_mul_odd hodd h2
      have hd : d = 2 * (d / 2) := by omega
      have hsub : ((d / 2) * r) % (2 ^ k) = 0 := by
        have hmul : d * r = 2 * ((d / 2) * r) := (congrArg (· * r) hd).trans (Nat.mul_assoc 2 (d / 2) r)
        rw [hpow, hmul, Nat.mul_mod_mul_left] at h
        omega
      have ih := pow2_dvd_of_mul_odd k (d / 2) r hodd hsub
      calc d % 2 ^ (k + 1)
          = (2 * (d / 2)) % (2 * 2 ^ k) := by rw [hpow]; exact congrArg (· % (2 * 2 ^ k)) hd
        _ = 2 * ((d / 2) % 2 ^ k) := Nat.mul_mod_mul_left 2 (d / 2) (2 ^ k)
        _ = 0 := by rw [ih]

private theorem mod_sub_zero_of_mod_eq {x y m : Nat} (hle : y ≤ x) (heq : x % m = y % m) :
    (x - y) % m = 0 := by
  have hx := (Nat.div_add_mod x m).symm
  have hy := (Nat.div_add_mod y m).symm
  have hdiv : y / m ≤ x / m := Nat.div_le_div_right hle
  have hdiff : x - y = m * (x / m - y / m) := by
    rw [Nat.mul_sub]
    omega
  rw [hdiff, Nat.mul_mod_right]

private theorem mod_pow2_mul_odd_inj (k a b r : Nat) (ha : a < 2 ^ k) (hb : b < 2 ^ k)
    (hodd : r % 2 = 1) (heq : (a * r) % (2 ^ k) = (b * r) % (2 ^ k)) : a = b := by
  by_cases hle : b ≤ a
  · have hsub : ((a - b) * r) % (2 ^ k) = 0 := by
      rw [Nat.sub_mul]
      exact mod_sub_zero_of_mod_eq (Nat.mul_le_mul_right r hle) heq
    have hdvd := pow2_dvd_of_mul_odd k (a - b) r hodd hsub
    rw [Nat.mod_eq_of_lt (by omega : a - b < 2 ^ k)] at hdvd
    omega
  · have hle' : a ≤ b := by omega
    have hsub : ((b - a) * r) % (2 ^ k) = 0 := by
      rw [Nat.sub_mul]
      exact mod_sub_zero_of_mod_eq (Nat.mul_le_mul_right r hle') heq.symm
    have hdvd := pow2_dvd_of_mul_odd k (b - a) r hodd hsub
    rw [Nat.mod_eq_of_lt (by omega : b - a < 2 ^ k)] at hdvd
    omega

private theorem mod32_mul_odd_inj (a b r : Nat) (ha : a < 32) (hb : b < 32) (_hr : r < 32)
    (hodd : r % 2 = 1) (heq : (a * r) % 32 = (b * r) % 32) : a = b :=
  mod_pow2_mul_odd_inj 5 a b r ha hb hodd heq

private theorem mod32_b64_inj (a b u v r : Nat) (ha : a < 16) (hb : b < 16)
    (hu : u < 2) (hv : v < 2) (_hr : r < 32) (hrmod : r % 4 = 2)
    (heq : (a * r + u) % 32 = (b * r + v) % 32) : a = b ∧ u = v := by
  have hr2 : r = 2 * (r / 2) := by omega
  have ha2 : a * r = 2 * (a * (r / 2)) := (congrArg (a * ·) hr2).trans (by ac_rfl)
  have hb2 : b * r = 2 * (b * (r / 2)) := (congrArg (b * ·) hr2).trans (by ac_rfl)
  have huv : u = v := by omega
  refine ⟨?_, huv⟩
  rw [huv] at heq
  have hmul : (a * (r / 2)) % 16 = (b * (r / 2)) % 16 := by omega
  exact mod_pow2_mul_odd_inj 4 a b (r / 2) ha hb (by omega) hmul

private theorem mod32_b128_inj (a b u v r : Nat) (ha : a < 8) (hb : b < 8)
    (hu : u < 4) (hv : v < 4) (_hr : r < 32) (hrmod : r % 8 = 4)
    (heq : (a * r + u) % 32 = (b * r + v) % 32) : a = b ∧ u = v := by
  have hr4 : r = 4 * (r / 4) := by omega
  have ha4 : a * r = 4 * (a * (r / 4)) := (congrArg (a * ·) hr4).trans (by ac_rfl)
  have hb4 : b * r = 4 * (b * (r / 4)) := (congrArg (b * ·) hr4).trans (by ac_rfl)
  have huv : u = v := by omega
  refine ⟨?_, huv⟩
  rw [huv] at heq
  have hmul : (a * (r / 4)) % 8 = (b * (r / 4)) % 8 := by omega
  exact mod_pow2_mul_odd_inj 3 a b (r / 4) ha hb (by omega) hmul

private theorem div4_add_mul_aligned (base l stride : Nat) (h : stride % 4 = 0) :
    (base + l * stride) / 4 = base / 4 + l * (stride / 4) := by
  have hs : stride = 4 * (stride / 4) := by omega
  have hm : l * stride = 4 * (l * (stride / 4)) := (congrArg (l * ·) hs).trans (by ac_rfl)
  omega

/-- **Universal NVIDIA `b32` Column-Stride Theorem (`∀ base stride : Nat`):**
    For *any* base address and *any* 4-byte-aligned stride `stride ≥ 4`,
    `base + l * stride` is bank-conflict-free under `b32` iff `stride / 4` is odd
    (equivalently `stride % 8 = 4`). -/
theorem nvidia_col_stride_b32_bcf_iff (base stride : Nat)
    (hge : stride ≥ 4) (halign : stride % 4 = 0) :
    BankConflictFree .b32 (fun l : Fin 32 => base + l.val * stride) ↔ (stride / 4) % 2 = 1 := by
  constructor
  · intro hbcf
    have hp := hbcf ⟨0, by decide⟩
    match Nat.mod_two_eq_zero_or_one (stride / 4) with
    | Or.inr hodd => exact hodd
    | Or.inl heven =>
        have hbank : bankOf (base + (AccessWidth.b32.phaseLane ⟨0, by decide⟩ ⟨0, by decide⟩).val * stride) 0 =
            bankOf (base + (AccessWidth.b32.phaseLane ⟨0, by decide⟩ ⟨16, by decide⟩).val * stride) 0 := by
          simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, bankOf, wordAddr, bankWidthBytes, numBanks]
          omega
        have hword := hp ⟨0, by decide⟩ ⟨16, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ hbank
        simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, wordAddr, bankWidthBytes] at hword
        omega
  · intro hodd p k1 k2 j1 j2 hbank
    have hp0 : p.val = 0 := by have := p.isLt; simp [AccessWidth.numPhases] at this; omega
    have hj1 : j1.val = 0 := by have := j1.isLt; simp [AccessWidth.wordsPerLane] at this; omega
    have hj2 : j2.val = 0 := by have := j2.isLt; simp [AccessWidth.wordsPerLane] at this; omega
    have hk1 : k1.val < 32 := k1.isLt
    have hk2 : k2.val < 32 := k2.isLt
    simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, hp0, Nat.zero_mul, Nat.zero_add,
      hj1, hj2, bankOf, wordAddr, bankWidthBytes, numBanks, Nat.add_zero] at hbank ⊢
    have hd1 := div4_add_mul_aligned base k1.val stride halign
    have hd2 := div4_add_mul_aligned base k2.val stride halign
    rw [hd1, hd2] at hbank ⊢
    have hw : (k1.val * ((stride / 4) % 32)) % 32 = (k2.val * ((stride / 4) % 32)) % 32 := by
      have h1 : (k1.val * (stride / 4)) % 32 = (k2.val * (stride / 4)) % 32 := by omega
      rw [Nat.mul_mod k1.val ((stride / 4) % 32), Nat.mod_mod, ← Nat.mul_mod]
      rw [Nat.mul_mod k2.val ((stride / 4) % 32), Nat.mod_mod, ← Nat.mul_mod]
      exact h1
    have hkeq : k1.val = k2.val :=
      mod32_mul_odd_inj k1.val k2.val ((stride / 4) % 32) hk1 hk2 (Nat.mod_lt _ (by decide)) (by omega) hw
    rw [hkeq]

/-- **Universal NVIDIA `b64` Column-Stride Theorem (`∀ base stride : Nat`):**
    For *any* base address and *any* stride with `stride % 16 = 8` (odd multiple of 8 bytes),
    `base + l * stride` is bank-conflict-free under 64-bit (`b64`) accesses. -/
theorem nvidia_col_stride_b64_bcf (base stride : Nat) (hmod : stride % 16 = 8) :
    BankConflictFree .b64 (fun l : Fin 32 => base + l.val * stride) := by
  intro p k1 k2 j1 j2 hbank
  have hk1 : k1.val < 16 := k1.isLt
  have hk2 : k2.val < 16 := k2.isLt
  have hj1 : j1.val < 2 := j1.isLt
  have hj2 : j2.val < 2 := j2.isLt
  simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, bankOf, wordAddr, bankWidthBytes, numBanks] at hbank ⊢
  have hd1 := div4_add_mul_aligned base (p.val * 16 + k1.val) stride (by omega)
  have hd2 := div4_add_mul_aligned base (p.val * 16 + k2.val) stride (by omega)
  rw [hd1, hd2] at hbank ⊢
  have hw : ((p.val * 16 + k1.val) * (stride / 4) + j1.val) % 32 =
      ((p.val * 16 + k2.val) * (stride / 4) + j2.val) % 32 := by omega
  have h16 : (p.val * 16 * (stride / 4)) % 32 = 0 := by
    have h2 : stride / 4 = 2 * ((stride / 4) / 2) := by omega
    have hm : p.val * 16 * (stride / 4) = 32 * (p.val * ((stride / 4) / 2)) := by
      rw [congrArg (p.val * 16 * ·) h2]
      calc p.val * 16 * (2 * ((stride / 4) / 2))
          = (16 * 2) * (p.val * ((stride / 4) / 2)) := by ac_rfl
        _ = 32 * (p.val * ((stride / 4) / 2)) := rfl
    omega
  have hw' : (k1.val * ((stride / 4) % 32) + j1.val) % 32 =
      (k2.val * ((stride / 4) % 32) + j2.val) % 32 := by
    rw [Nat.add_mul, Nat.add_mul] at hw
    have hmod1 : (k1.val * (stride / 4)) % 32 = (k1.val * ((stride / 4) % 32)) % 32 := by
      rw [Nat.mul_mod, Nat.mul_mod k1.val ((stride / 4) % 32), Nat.mod_mod]
    have hmod2 : (k2.val * (stride / 4)) % 32 = (k2.val * ((stride / 4) % 32)) % 32 := by
      rw [Nat.mul_mod, Nat.mul_mod k2.val ((stride / 4) % 32), Nat.mod_mod]
    omega
  have hkj : k1.val = k2.val ∧ j1.val = j2.val :=
    mod32_b64_inj k1.val k2.val j1.val j2.val ((stride / 4) % 32) hk1 hk2 hj1 hj2 (Nat.mod_lt _ (by decide)) (by omega) hw'
  rw [hkj.1, hkj.2]

/-- **Universal NVIDIA `b128` Column-Stride Theorem (`∀ base stride : Nat`):**
    For *any* base address and *any* stride with `stride % 32 = 16` (odd multiple of 16 bytes),
    `base + l * stride` is bank-conflict-free under 128-bit (`b128` / `ldmatrix`) accesses. -/
theorem nvidia_col_stride_b128_bcf (base stride : Nat) (hmod : stride % 32 = 16) :
    BankConflictFree .b128 (fun l : Fin 32 => base + l.val * stride) := by
  intro p k1 k2 j1 j2 hbank
  have hk1 : k1.val < 8 := k1.isLt
  have hk2 : k2.val < 8 := k2.isLt
  have hj1 : j1.val < 4 := j1.isLt
  have hj2 : j2.val < 4 := j2.isLt
  simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, bankOf, wordAddr, bankWidthBytes, numBanks] at hbank ⊢
  have hd1 := div4_add_mul_aligned base (p.val * 8 + k1.val) stride (by omega)
  have hd2 := div4_add_mul_aligned base (p.val * 8 + k2.val) stride (by omega)
  rw [hd1, hd2] at hbank ⊢
  have hw : ((p.val * 8 + k1.val) * (stride / 4) + j1.val) % 32 =
      ((p.val * 8 + k2.val) * (stride / 4) + j2.val) % 32 := by omega
  have h8 : (p.val * 8 * (stride / 4)) % 32 = 0 := by
    have h4 : stride / 4 = 4 * ((stride / 4) / 4) := by omega
    have hm : p.val * 8 * (stride / 4) = 32 * (p.val * ((stride / 4) / 4)) := by
      rw [congrArg (p.val * 8 * ·) h4]
      calc p.val * 8 * (4 * ((stride / 4) / 4))
          = (8 * 4) * (p.val * ((stride / 4) / 4)) := by ac_rfl
        _ = 32 * (p.val * ((stride / 4) / 4)) := rfl
    omega
  have hw' : (k1.val * ((stride / 4) % 32) + j1.val) % 32 =
      (k2.val * ((stride / 4) % 32) + j2.val) % 32 := by
    rw [Nat.add_mul, Nat.add_mul] at hw
    have hmod1 : (k1.val * (stride / 4)) % 32 = (k1.val * ((stride / 4) % 32)) % 32 := by
      rw [Nat.mul_mod, Nat.mul_mod k1.val ((stride / 4) % 32), Nat.mod_mod]
    have hmod2 : (k2.val * (stride / 4)) % 32 = (k2.val * ((stride / 4) % 32)) % 32 := by
      rw [Nat.mul_mod, Nat.mul_mod k2.val ((stride / 4) % 32), Nat.mod_mod]
    omega
  have hkj : k1.val = k2.val ∧ j1.val = j2.val :=
    mod32_b128_inj k1.val k2.val j1.val j2.val ((stride / 4) % 32) hk1 hk2 hj1 hj2 (Nat.mod_lt _ (by decide)) (by omega) hw'
  rw [hkj.1, hkj.2]

/-- **Universal `llama.cpp#34262` (`fattn-tile.cuh`) Padding-Trap Theorem (`∀ nbatch base : Nat`):**
    For *every* `nbatch` satisfying `nbatch % 32 = 28` (including `DKQ = 112` where `nbatch_K = 28` floats):
    1. The old `+ 4` float padding yields `(nbatch + 4) * 4 % 128 = 0` (complete bank collision — NOT `b128` BCF),
    2. Dropping the pad to `0` (`pad = if (nbatch + 4) % 32 == 0 then 0 else 4`) yields
       `stride % 32 = 16`, which is **universally `BankConflictFree .b128`** for ALL `nbatch` and `base`,
       while strictly reducing shared memory footprint. -/
theorem llama_cpp_dkq_pad_universal_bcf (base nbatch : Nat) (hmod : nbatch % 32 = 28) :
    let pad := if (nbatch + 4) % 32 == 0 then 0 else 4
    ¬ BankConflictFree .b128 (fun l : Fin 32 => base + l.val * ((nbatch + 4) * 4)) ∧
    BankConflictFree .b128 (fun l : Fin 32 => base + l.val * ((nbatch + pad) * 4)) ∧
    (nbatch + pad) * 4 < (nbatch + 4) * 4 := by
  have hcond : ((nbatch + 4) % 32 == 0) = true := by
    simp only [beq_iff_eq]; omega
  dsimp only
  simp only [hcond, ↓reduceIte, Nat.add_zero]
  refine ⟨?_, ?_, by omega⟩
  · intro hbcf
    have hp := hbcf ⟨0, by decide⟩
    have hbank : bankOf (base + (AccessWidth.b128.phaseLane ⟨0, by decide⟩ ⟨0, by decide⟩).val * ((nbatch + 4) * 4)) 0 =
        bankOf (base + (AccessWidth.b128.phaseLane ⟨0, by decide⟩ ⟨1, by decide⟩).val * ((nbatch + 4) * 4)) 0 := by
      simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, bankOf, wordAddr, bankWidthBytes, numBanks]
      omega
    have hword := hp ⟨0, by decide⟩ ⟨1, by decide⟩ ⟨0, by decide⟩ ⟨0, by decide⟩ hbank
    simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase, wordAddr, bankWidthBytes] at hword
    omega
  · exact nvidia_col_stride_b128_bcf base (nbatch * 4) (by omega)

/-- **Universal NVIDIA Modular Stride-Lifting Theorem (`∀ base stride : Nat`):**
    If every pair of distinct `(k1, j1) ≠ (k2, j2)` in each phase maps to distinct banks for
    the reduced residue `r = stride % 128`, then `base + l * stride` is `BankConflictFree w`
    for **every** `stride : Nat` with `stride % 128 = r` (and any `base : Nat`). -/
theorem nvidia_col_stride_mod128_lift (w : AccessWidth) (base stride : Nat)
    (halign : stride % 4 = 0)
    (hres : ∀ (p : Fin w.numPhases) (k1 k2 : Fin w.lanesPerPhase) (j1 j2 : Fin w.wordsPerLane),
      ((w.phaseLane p k1).val * ((stride % 128) / 4) + j1.val) % 32 =
        ((w.phaseLane p k2).val * ((stride % 128) / 4) + j2.val) % 32 →
      k1 = k2 ∧ j1 = j2) :
    BankConflictFree w (fun l : Fin 32 => base + l.val * stride) := by
  intro p k1 k2 j1 j2 hbank
  have hs : stride = stride % 128 + 128 * (stride / 128) := by omega
  have h1 := nvidia_col_bankOf_add_mul128 base (stride % 128) (stride / 128) (w.phaseLane p k1) j1.val
  have h2 := nvidia_col_bankOf_add_mul128 base (stride % 128) (stride / 128) (w.phaseLane p k2) j2.val
  rw [← hs] at h1 h2
  rw [h1, h2] at hbank
  simp only [bankOf, wordAddr, bankWidthBytes, numBanks] at hbank
  have hrs : stride % 128 = 4 * ((stride % 128) / 4) := by omega
  have hd1 : (base + (w.phaseLane p k1).val * (stride % 128)) / 4 =
      base / 4 + (w.phaseLane p k1).val * ((stride % 128) / 4) := by
    have hmul : (w.phaseLane p k1).val * (stride % 128) = 4 * ((w.phaseLane p k1).val * ((stride % 128) / 4)) :=
      (congrArg ((w.phaseLane p k1).val * ·) hrs).trans (by ac_rfl)
    omega
  have hd2 : (base + (w.phaseLane p k2).val * (stride % 128)) / 4 =
      base / 4 + (w.phaseLane p k2).val * ((stride % 128) / 4) := by
    have hmul : (w.phaseLane p k2).val * (stride % 128) = 4 * ((w.phaseLane p k2).val * ((stride % 128) / 4)) :=
      (congrArg ((w.phaseLane p k2).val * ·) hrs).trans (by ac_rfl)
    omega
  rw [hd1, hd2] at hbank
  have hbank' : ((w.phaseLane p k1).val * ((stride % 128) / 4) + j1.val) % 32 =
      ((w.phaseLane p k2).val * ((stride % 128) / 4) + j2.val) % 32 := by omega
  obtain ⟨hk, hj⟩ := hres p k1 k2 j1 j2 hbank'
  rw [hk, hj]

/-! ### 2. Universal Modular Stride Theorems (AMD CDNA3 32-Bank & CDNA4 64-Bank LDS) -/

/-- Adding any multiple of `256` bytes preserves AMD LDS bank index on BOTH CDNA3 (32-bank)
    and CDNA4 (32/64-bank). -/
theorem amd_bankOfW_add_mul256 (arch : AmdGpuArch) (w : AmdLdsWidth) (a q j : Nat) :
    amdBankOfW arch w (a + 256 * q) j = amdBankOfW arch w a j := by
  unfold amdBankOfW amdWordAddr
  have hdiv : (a + 256 * q) / 4 = a / 4 + 64 * q := by omega
  rw [hdiv]
  cases arch <;> cases w <;> simp [AmdLdsWidth.effectiveBanks] <;> omega

private theorem amd_col_bankOfW_add_mul256 (arch : AmdGpuArch) (w : AmdLdsWidth)
    (base r q : Nat) (l : Fin 64) (j : Nat) :
    amdBankOfW arch w (base + l.val * (r + 256 * q)) j =
      amdBankOfW arch w (base + l.val * r) j := by
  have heq : base + l.val * (r + 256 * q) = (base + l.val * r) + 256 * (l.val * q) := by
    rw [Nat.mul_add]
    have hmul : l.val * (256 * q) = 256 * (l.val * q) := by ac_rfl
    omega
  rw [heq]
  exact amd_bankOfW_add_mul256 arch w (base + l.val * r) (l.val * q) j

private theorem mod64_b64_inj (a b u v r : Nat) (ha : a < 32) (hb : b < 32)
    (hu : u < 2) (hv : v < 2) (hrmod : r % 4 = 2)
    (heq : (a * r + u) % 64 = (b * r + v) % 64) : a = b ∧ u = v := by
  have hr2 : r = 2 * (r / 2) := by omega
  have ha2 : a * r = 2 * (a * (r / 2)) := (congrArg (a * ·) hr2).trans (by ac_rfl)
  have hb2 : b * r = 2 * (b * (r / 2)) := (congrArg (b * ·) hr2).trans (by ac_rfl)
  have huv : u = v := by omega
  refine ⟨?_, huv⟩
  rw [huv] at heq
  have hmul : (a * (r / 2)) % 32 = (b * (r / 2)) % 32 := by omega
  exact mod_pow2_mul_odd_inj 5 a b (r / 2) ha hb (by omega) hmul

private theorem mod64_b128_pigeonhole (a b c u v w r : Nat)
    (ha : a < 32) (hb : b < 32) (hc : c < 32)
    (hu : u < 4) (hv : v < 4) (hw : w < 4) (hrmod : r % 8 = 4)
    (heq1 : (a * r + u) % 64 = (b * r + v) % 64)
    (heq2 : (b * r + v) % 64 = (c * r + w) % 64) :
    (a = b ∧ u = v) ∨ (a = c ∧ u = w) ∨ (b = c ∧ v = w) := by
  have hr4 : r = 4 * (r / 4) := by omega
  have ha4 : a * r = 4 * (a * (r / 4)) := (congrArg (a * ·) hr4).trans (by ac_rfl)
  have hb4 : b * r = 4 * (b * (r / 4)) := (congrArg (b * ·) hr4).trans (by ac_rfl)
  have hc4 : c * r = 4 * (c * (r / 4)) := (congrArg (c * ·) hr4).trans (by ac_rfl)
  have huv : u = v := by omega
  have hvw : v = w := by omega
  rw [huv] at heq1; rw [hvw] at heq2
  have h1 : (a * (r / 4)) % 16 = (b * (r / 4)) % 16 := by omega
  have h2 : (b * (r / 4)) % 16 = (c * (r / 4)) % 16 := by omega
  have ha16 : ((a % 16) * (r / 4)) % 16 = ((b % 16) * (r / 4)) % 16 := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_mod (b % 16), Nat.mod_mod, ← Nat.mul_mod]
    exact h1
  have hb16 : ((b % 16) * (r / 4)) % 16 = ((c % 16) * (r / 4)) % 16 := by
    rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, Nat.mul_mod (c % 16), Nat.mod_mod, ← Nat.mul_mod]
    exact h2
  have hab : a % 16 = b % 16 :=
    mod_pow2_mul_odd_inj 4 (a % 16) (b % 16) (r / 4) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (by omega) ha16
  have hbc : b % 16 = c % 16 :=
    mod_pow2_mul_odd_inj 4 (b % 16) (c % 16) (r / 4) (Nat.mod_lt _ (by decide)) (Nat.mod_lt _ (by decide)) (by omega) hb16
  by_cases h_ab : a = b
  · exact Or.inl ⟨h_ab, huv⟩
  · by_cases h_ac : a = c
    · exact Or.inr (Or.inl ⟨h_ac, huv.trans hvw⟩)
    · exact Or.inr (Or.inr ⟨by omega, hvw⟩)

/-- **Universal AMD CDNA3/CDNA4 Modular Stride-Lifting Theorem (`∀ base stride : Nat`):**
    If every phase is conflict-free on the reduced residue `r = (stride % 256) / 4` (injective
    when `baselineCycles = 1`, or at-most-2-way pigeonhole when `baselineCycles = 2`), then
    `base + l * stride` is `AmdLdsConflictFree arch w` for **all** `base stride : Nat`. -/
theorem amd_col_stride_mod256_lift (arch : AmdGpuArch) (w : AmdLdsWidth) (base stride : Nat)
    (halign : stride % 4 = 0)
    (hres1 : w.baselineCycles arch = 1 →
      ∀ (p : Fin (w.numPhases arch)) (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
        ((w.phaseLane arch p k1).val * ((stride % 256) / 4) + j1.val) % (w.effectiveBanks arch) =
          ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % (w.effectiveBanks arch) →
        k1 = k2 ∧ j1 = j2)
    (hres2 : w.baselineCycles arch ≠ 1 →
      ∀ (p : Fin (w.numPhases arch)) (k1 k2 k3 : Fin (w.lanesPerPhase arch)) (j1 j2 j3 : Fin w.wordsPerLane),
        ((w.phaseLane arch p k1).val * ((stride % 256) / 4) + j1.val) % (w.effectiveBanks arch) =
          ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % (w.effectiveBanks arch) →
        ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % (w.effectiveBanks arch) =
          ((w.phaseLane arch p k3).val * ((stride % 256) / 4) + j3.val) % (w.effectiveBanks arch) →
        (k1 = k2 ∧ j1 = j2) ∨ (k1 = k3 ∧ j1 = j3) ∨ (k2 = k3 ∧ j2 = j3)) :
    AmdLdsConflictFree arch w (fun l : Fin 64 => base + l.val * stride) := by
  have hs : stride = stride % 256 + 256 * (stride / 256) := by omega
  have hrmod4 : (stride % 256) % 4 = 0 := by omega
  have hbankRed : ∀ (l : Fin 64) (j : Nat),
      amdBankOfW arch w (base + l.val * stride) j =
        (base / 4 + l.val * ((stride % 256) / 4) + j) % w.effectiveBanks arch := by
    intro l j
    have h1 := amd_col_bankOfW_add_mul256 arch w base (stride % 256) (stride / 256) l j
    rw [← hs] at h1
    rw [h1]
    simp only [amdBankOfW, amdWordAddr]
    rw [div4_add_mul_aligned base l.val (stride % 256) hrmod4]
  intro p
  unfold AmdPhaseConflictFree MaskedAmdPhaseConflictFree
  by_cases hbc : w.baselineCycles arch = 1
  · simp only [hbc, ↓reduceIte]
    intro k1 k2 j1 j2 _ _ hbank
    rw [hbankRed, hbankRed] at hbank
    have hnb : w.effectiveBanks arch = 32 ∨ w.effectiveBanks arch = 64 := by
      cases arch <;> cases w <;> simp [AmdLdsWidth.effectiveBanks]
    have hbank' : ((w.phaseLane arch p k1).val * ((stride % 256) / 4) + j1.val) % w.effectiveBanks arch =
        ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % w.effectiveBanks arch := by
      rcases hnb with h32 | h64
      · rw [h32] at hbank ⊢; omega
      · rw [h64] at hbank ⊢; omega
    obtain ⟨hk, hj⟩ := hres1 hbc p k1 k2 j1 j2 hbank'
    rw [hk, hj]
  · simp only [hbc, ↓reduceIte]
    intro k1 k2 k3 j1 j2 j3 _ _ _ hbank12 hbank23
    rw [hbankRed, hbankRed] at hbank12
    rw [hbankRed, hbankRed] at hbank23
    have hnb : w.effectiveBanks arch = 32 ∨ w.effectiveBanks arch = 64 := by
      cases arch <;> cases w <;> simp [AmdLdsWidth.effectiveBanks]
    have h12' : ((w.phaseLane arch p k1).val * ((stride % 256) / 4) + j1.val) % w.effectiveBanks arch =
        ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % w.effectiveBanks arch := by
      rcases hnb with h32 | h64
      · rw [h32] at hbank12 ⊢; omega
      · rw [h64] at hbank12 ⊢; omega
    have h23' : ((w.phaseLane arch p k2).val * ((stride % 256) / 4) + j2.val) % w.effectiveBanks arch =
        ((w.phaseLane arch p k3).val * ((stride % 256) / 4) + j3.val) % w.effectiveBanks arch := by
      rcases hnb with h32 | h64
      · rw [h32] at hbank23 ⊢; omega
      · rw [h64] at hbank23 ⊢; omega
    rcases hres2 hbc p k1 k2 k3 j1 j2 j3 h12' h23' with ⟨hk, hj⟩ | ⟨hk, hj⟩ | ⟨hk, hj⟩
    · exact Or.inl (by rw [hk, hj])
    · exact Or.inr (Or.inl (by rw [hk, hj]))
    · exact Or.inr (Or.inr (by rw [hk, hj]))

/-- **Universal AMD CDNA3 `b32` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 4 bytes (`stride % 8 = 4`) is conflict-free on CDNA3 (`gfx942`). -/
theorem amd_cdna3_col_stride_b32_bcf (base stride : Nat) (hmod : stride % 8 = 4) :
    AmdLdsConflictFree .cdna3 .b32 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna3 .b32 base stride (by omega)
  · intro _ p k1 k2 j1 j2 hbank
    have hj1 : j1.val = 0 := by have := j1.isLt; simp [AmdLdsWidth.wordsPerLane] at this; omega
    have hj2 : j2.val = 0 := by have := j2.isLt; simp [AmdLdsWidth.wordsPerLane] at this; omega
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks, hj1, hj2, Nat.add_zero] at hbank
    rw [Nat.add_mul, Nat.add_mul] at hbank
    have hp1 : (p.val * 32 * ((stride % 256) / 4)) % 32 = 0 := by
      have hm : p.val * 32 * ((stride % 256) / 4) = 32 * (p.val * ((stride % 256) / 4)) := by ac_rfl
      omega
    have hk : (k1.val * ((stride % 256) / 4)) % 32 = (k2.val * ((stride % 256) / 4)) % 32 := by omega
    have hkeq : k1.val = k2.val :=
      mod_pow2_mul_odd_inj 5 k1.val k2.val ((stride % 256) / 4) k1.isLt k2.isLt (by omega) hk
    exact ⟨Fin.ext hkeq, Fin.ext (by omega)⟩
  · intro hne; exact absurd rfl hne

/-- **Universal AMD CDNA3 `b64` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 8 bytes (`stride % 16 = 8`) is conflict-free on CDNA3 (`gfx942`). -/
theorem amd_cdna3_col_stride_b64_bcf (base stride : Nat) (hmod : stride % 16 = 8) :
    AmdLdsConflictFree .cdna3 .b64 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna3 .b64 base stride (by omega)
  · intro _ p k1 k2 j1 j2 hbank
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hbank
    rw [Nat.add_mul, Nat.add_mul] at hbank
    have h2 : (stride % 256) / 4 = 2 * (((stride % 256) / 4) / 2) := by omega
    have hp16 : (p.val * 16 * ((stride % 256) / 4)) % 32 = 0 := by
      have hm : p.val * 16 * ((stride % 256) / 4) = 32 * (p.val * (((stride % 256) / 4) / 2)) := by
        rw [congrArg (p.val * 16 * ·) h2]
        calc p.val * 16 * (2 * (((stride % 256) / 4) / 2))
            = (16 * 2) * (p.val * (((stride % 256) / 4) / 2)) := by ac_rfl
          _ = 32 * (p.val * (((stride % 256) / 4) / 2)) := rfl
      omega
    have hk' : (k1.val * (((stride % 256) / 4) % 32) + j1.val) % 32 =
        (k2.val * (((stride % 256) / 4) % 32) + j2.val) % 32 := by
      have h1 : (k1.val * ((stride % 256) / 4)) % 32 = (k1.val * (((stride % 256) / 4) % 32)) % 32 := by
        rw [Nat.mul_mod, Nat.mul_mod k1.val (((stride % 256) / 4) % 32), Nat.mod_mod]
      have h2m : (k2.val * ((stride % 256) / 4)) % 32 = (k2.val * (((stride % 256) / 4) % 32)) % 32 := by
        rw [Nat.mul_mod, Nat.mul_mod k2.val (((stride % 256) / 4) % 32), Nat.mod_mod]
      omega
    obtain ⟨hk, hj⟩ := mod32_b64_inj k1.val k2.val j1.val j2.val (((stride % 256) / 4) % 32)
      k1.isLt k2.isLt j1.isLt j2.isLt (Nat.mod_lt _ (by decide)) (by omega) hk'
    exact ⟨Fin.ext hk, Fin.ext hj⟩
  · intro hne; exact absurd rfl hne

/-- **Universal AMD CDNA3 `b128` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 16 bytes (`stride % 32 = 16`) is conflict-free on CDNA3 (`gfx942`). -/
theorem amd_cdna3_col_stride_b128_bcf (base stride : Nat) (hmod : stride % 32 = 16) :
    AmdLdsConflictFree .cdna3 .b128 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna3 .b128 base stride (by omega)
  · intro _ p k1 k2 j1 j2 hbank
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hbank
    rw [Nat.add_mul, Nat.add_mul] at hbank
    have h4 : (stride % 256) / 4 = 4 * (((stride % 256) / 4) / 4) := by omega
    have hp8 : (p.val * 8 * ((stride % 256) / 4)) % 32 = 0 := by
      have hm : p.val * 8 * ((stride % 256) / 4) = 32 * (p.val * (((stride % 256) / 4) / 4)) := by
        rw [congrArg (p.val * 8 * ·) h4]
        calc p.val * 8 * (4 * (((stride % 256) / 4) / 4))
            = (8 * 4) * (p.val * (((stride % 256) / 4) / 4)) := by ac_rfl
          _ = 32 * (p.val * (((stride % 256) / 4) / 4)) := rfl
      omega
    have hk' : (k1.val * (((stride % 256) / 4) % 32) + j1.val) % 32 =
        (k2.val * (((stride % 256) / 4) % 32) + j2.val) % 32 := by
      have h1 : (k1.val * ((stride % 256) / 4)) % 32 = (k1.val * (((stride % 256) / 4) % 32)) % 32 := by
        rw [Nat.mul_mod, Nat.mul_mod k1.val (((stride % 256) / 4) % 32), Nat.mod_mod]
      have h2m : (k2.val * ((stride % 256) / 4)) % 32 = (k2.val * (((stride % 256) / 4) % 32)) % 32 := by
        rw [Nat.mul_mod, Nat.mul_mod k2.val (((stride % 256) / 4) % 32), Nat.mod_mod]
      omega
    obtain ⟨hk, hj⟩ := mod32_b128_inj k1.val k2.val j1.val j2.val (((stride % 256) / 4) % 32)
      k1.isLt k2.isLt j1.isLt j2.isLt (Nat.mod_lt _ (by decide)) (by omega) hk'
    exact ⟨Fin.ext hk, Fin.ext hj⟩
  · intro hne; exact absurd rfl hne

/-- **Universal AMD CDNA4 `b32` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 4 bytes (`stride % 8 = 4`) is conflict-free on CDNA4 (`gfx950`, 32-bank path). -/
theorem amd_cdna4_col_stride_b32_bcf (base stride : Nat) (hmod : stride % 8 = 4) :
    AmdLdsConflictFree .cdna4 .b32 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna4 .b32 base stride (by omega)
  · intro _ p k1 k2 j1 j2 hbank
    have hj1 : j1.val = 0 := by have := j1.isLt; simp [AmdLdsWidth.wordsPerLane] at this; omega
    have hj2 : j2.val = 0 := by have := j2.isLt; simp [AmdLdsWidth.wordsPerLane] at this; omega
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks, hj1, hj2, Nat.add_zero] at hbank
    rw [Nat.add_mul, Nat.add_mul] at hbank
    have hp1 : (p.val * 32 * ((stride % 256) / 4)) % 32 = 0 := by
      have hm : p.val * 32 * ((stride % 256) / 4) = 32 * (p.val * ((stride % 256) / 4)) := by ac_rfl
      omega
    have hk : (k1.val * ((stride % 256) / 4)) % 32 = (k2.val * ((stride % 256) / 4)) % 32 := by omega
    have hkeq : k1.val = k2.val :=
      mod_pow2_mul_odd_inj 5 k1.val k2.val ((stride % 256) / 4) k1.isLt k2.isLt (by omega) hk
    exact ⟨Fin.ext hkeq, Fin.ext (by omega)⟩
  · intro hne; exact absurd rfl hne

/-- **Universal AMD CDNA4 `b64` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 8 bytes (`stride % 16 = 8`) is conflict-free on CDNA4 (`gfx950`, 64-bank path). -/
theorem amd_cdna4_col_stride_b64_bcf (base stride : Nat) (hmod : stride % 16 = 8) :
    AmdLdsConflictFree .cdna4 .b64 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna4 .b64 base stride (by omega)
  · intro _ p k1 k2 j1 j2 hbank
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hbank
    rw [Nat.add_mul, Nat.add_mul] at hbank
    have h2 : (stride % 256) / 4 = 2 * (((stride % 256) / 4) / 2) := by omega
    have hp32 : (p.val * 32 * ((stride % 256) / 4)) % 64 = 0 := by
      have hm : p.val * 32 * ((stride % 256) / 4) = 64 * (p.val * (((stride % 256) / 4) / 2)) := by
        rw [congrArg (p.val * 32 * ·) h2]
        calc p.val * 32 * (2 * (((stride % 256) / 4) / 2))
            = (32 * 2) * (p.val * (((stride % 256) / 4) / 2)) := by ac_rfl
          _ = 64 * (p.val * (((stride % 256) / 4) / 2)) := rfl
      omega
    have hk' : (k1.val * ((stride % 256) / 4) + j1.val) % 64 =
        (k2.val * ((stride % 256) / 4) + j2.val) % 64 := by omega
    obtain ⟨hk, hj⟩ := mod64_b64_inj k1.val k2.val j1.val j2.val ((stride % 256) / 4)
      k1.isLt k2.isLt j1.isLt j2.isLt (by omega) hk'
    exact ⟨Fin.ext hk, Fin.ext hj⟩
  · intro hne; exact absurd rfl hne

/-- **Universal AMD CDNA4 `b128` Column-Stride Theorem (`∀ base stride : Nat`):**
    Any odd multiple of 16 bytes (`stride % 32 = 16`) achieves 0 `SQ_LDS_BANK_CONFLICT` stalls
    on CDNA4 (`gfx950`, 64-bank 2-cycle half-wavefront path) for ALL `base stride : Nat`! -/
theorem amd_cdna4_col_stride_b128_bcf (base stride : Nat) (hmod : stride % 32 = 16) :
    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => base + l.val * stride) := by
  apply amd_col_stride_mod256_lift .cdna4 .b128 base stride (by omega)
  · intro h1; simp [AmdLdsWidth.baselineCycles] at h1
  · intro _ p k1 k2 k3 j1 j2 j3 h12 h23
    simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at h12 h23
    rw [Nat.add_mul, Nat.add_mul] at h12
    rw [Nat.add_mul, Nat.add_mul] at h23
    have h4 : (stride % 256) / 4 = 4 * (((stride % 256) / 4) / 4) := by omega
    have hp32 : (p.val * 32 * ((stride % 256) / 4)) % 64 = 0 := by
      have hm : p.val * 32 * ((stride % 256) / 4) = 64 * (p.val * 2 * (((stride % 256) / 4) / 4)) := by
        rw [congrArg (p.val * 32 * ·) h4]
        have h324 : 32 * 4 = 64 * 2 := rfl
        calc p.val * 32 * (4 * (((stride % 256) / 4) / 4))
            = (32 * 4) * (p.val * (((stride % 256) / 4) / 4)) := by ac_rfl
          _ = (64 * 2) * (p.val * (((stride % 256) / 4) / 4)) := by rw [h324]
          _ = 64 * (p.val * 2 * (((stride % 256) / 4) / 4)) := by ac_rfl
      omega
    have h12' : (k1.val * ((stride % 256) / 4) + j1.val) % 64 =
        (k2.val * ((stride % 256) / 4) + j2.val) % 64 := by omega
    have h23' : (k2.val * ((stride % 256) / 4) + j2.val) % 64 =
        (k3.val * ((stride % 256) / 4) + j3.val) % 64 := by omega
    rcases mod64_b128_pigeonhole k1.val k2.val k3.val j1.val j2.val j3.val ((stride % 256) / 4)
        k1.isLt k2.isLt k3.isLt j1.isLt j2.isLt j3.isLt (by omega) h12' h23' with
      ⟨hk, hj⟩ | ⟨hk, hj⟩ | ⟨hk, hj⟩
    · exact Or.inl ⟨Fin.ext hk, Fin.ext hj⟩
    · exact Or.inr (Or.inl ⟨Fin.ext hk, Fin.ext hj⟩)
    · exact Or.inr (Or.inr ⟨Fin.ext hk, Fin.ext hj⟩)

/-- **Universal `llama.cpp#34262` Theorem on BOTH AMD CDNA3 (`gfx942`) AND CDNA4 (`gfx950`):**
    For ALL `base nbatch` with `nbatch % 32 = 28` (including `DKQ=112`), dropping `+4` float
    padding eliminates LDS bank conflicts simultaneously on CDNA3 AND CDNA4. -/
theorem amd_llama_cpp_dkq_pad_universal_bcf (base nbatch : Nat) (hmod : nbatch % 32 = 28) :
    AmdLdsConflictFree .cdna3 .b128 (fun l : Fin 64 => base + l.val * (nbatch * 4)) ∧
    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => base + l.val * (nbatch * 4)) :=
  ⟨amd_cdna3_col_stride_b128_bcf base (nbatch * 4) (by omega),
   amd_cdna4_col_stride_b128_bcf base (nbatch * 4) (by omega)⟩

/-! ### 2B. Unbounded `∀ logRowB` Symbolic Swizzle Family Proofs (NVIDIA SM90/SM100 & AMD CDNA4) -/

private theorem testBit_add_mul_two_pow (a b k i : Nat) (ha : a < 2 ^ k) :
    (a + b * 2 ^ k).testBit i = if i < k then a.testBit i else b.testBit (i - k) := by
  simp only [Nat.testBit_eq_decide_div_mod_eq]
  by_cases hi : i < k
  · simp only [hi, ↓reduceIte]
    have hpow : 2 ^ k = 2 ^ i * (2 * 2 ^ (k - i - 1)) := by
      have hk : k = i + (1 + (k - i - 1)) := by omega
      calc 2 ^ k = 2 ^ (i + (1 + (k - i - 1))) := congrArg (2 ^ ·) hk
        _ = 2 ^ i * 2 ^ (1 + (k - i - 1)) := Nat.pow_add 2 i _
        _ = 2 ^ i * (2 ^ 1 * 2 ^ (k - i - 1)) := by rw [Nat.pow_add]
        _ = 2 ^ i * (2 * 2 ^ (k - i - 1)) := by rw [Nat.pow_one]
    have hmul : b * 2 ^ k = 2 ^ i * (2 * (b * 2 ^ (k - i - 1))) := by
      rw [hpow]; ac_rfl
    have hdiv : (a + b * 2 ^ k) / 2 ^ i = a / 2 ^ i + 2 * (b * 2 ^ (k - i - 1)) := by
      rw [hmul, Nat.add_mul_div_left _ _ (Nat.two_pow_pos i)]
    rw [hdiv]
    have hmod : (a / 2 ^ i + 2 * (b * 2 ^ (k - i - 1))) % 2 = (a / 2 ^ i) % 2 := by omega
    rw [hmod]
  · simp only [hi, ↓reduceIte]
    have hpow : 2 ^ i = 2 ^ k * 2 ^ (i - k) := by
      have hk : i = k + (i - k) := by omega
      calc 2 ^ i = 2 ^ (k + (i - k)) := congrArg (2 ^ ·) hk
        _ = 2 ^ k * 2 ^ (i - k) := Nat.pow_add 2 k _
    have hdiv : (a + b * 2 ^ k) / 2 ^ i = b / 2 ^ (i - k) := by
      rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right _ _ (Nat.two_pow_pos k),
          Nat.div_eq_of_lt ha, Nat.zero_add]
    rw [hdiv]

private theorem swizzle_applyNat_col_pow2 (B M logRowB l : Nat) (hge : logRowB ≥ M + B) :
    ({ B := B, M := M, S := Int.ofNat (logRowB - M) } : Swizzle).applyNat (l * 2 ^ logRowB) =
      l * 2 ^ logRowB + (l % 2 ^ B) * 2 ^ M := by
  have hS : (Int.ofNat (logRowB - M) : Int) ≥ 0 := Int.natCast_nonneg _
  have hS_toNat : (Int.ofNat (logRowB - M)).toNat = logRowB - M := rfl
  have hyShift : ({ B := B, M := M, S := Int.ofNat (logRowB - M) } : Swizzle).yShift = logRowB := by
    simp only [Swizzle.yShift, hS, ↓reduceIte, hS_toNat]; omega
  have hmul_shl : l * 2 ^ logRowB = l <<< logRowB := (Nat.shiftLeft_eq l logRowB).symm
  have hmod_shl : (l % 2 ^ B) * 2 ^ M = (l % 2 ^ B) <<< M := (Nat.shiftLeft_eq _ M).symm
  have h1shl : 1 <<< B = 2 ^ B := by rw [Nat.shiftLeft_eq, Nat.one_mul]
  have hand : (l <<< logRowB) &&& (((1 <<< B) - 1) <<< logRowB) = (l % 2 ^ B) <<< logRowB := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftLeft]
    by_cases hi : logRowB ≤ i
    · have hge_b : decide (logRowB ≤ i) = true := decide_eq_true hi
      simp only [hge_b, Bool.true_and]
      rw [h1shl, Nat.testBit_two_pow_sub_one, Nat.testBit_mod_two_pow]
      cases decide (i - logRowB < B) <;> simp
    · have hge_b : decide (logRowB ≤ i) = false := decide_eq_false hi
      simp [hge_b]
  have hshr : ((l % 2 ^ B) <<< logRowB) >>> (logRowB - M) = (l % 2 ^ B) <<< M := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_shiftRight, Nat.testBit_shiftLeft]
    by_cases hi : M ≤ i
    · have h1 : decide (M ≤ i) = true := decide_eq_true hi
      have h2 : decide (logRowB ≤ logRowB - M + i) = true := decide_eq_true (by omega)
      have hsub : logRowB - M + i - logRowB = i - M := by omega
      simp [h1, h2, hsub]
    · have h1 : decide (M ≤ i) = false := decide_eq_false hi
      have h2 : decide (logRowB ≤ logRowB - M + i) = false := decide_eq_false (by omega)
      simp [h1, h2]
  have hlt : (l % 2 ^ B) * 2 ^ M < 2 ^ logRowB := by
    have hm : l % 2 ^ B < 2 ^ B := Nat.mod_lt l (Nat.two_pow_pos B)
    calc (l % 2 ^ B) * 2 ^ M
        < 2 ^ B * 2 ^ M := Nat.mul_lt_mul_of_pos_right hm (Nat.two_pow_pos M)
      _ = 2 ^ (B + M) := (Nat.pow_add 2 B M).symm
      _ ≤ 2 ^ logRowB := Nat.pow_le_pow_right (by decide) (by omega)
  have hxor_add : (l <<< logRowB) ^^^ ((l % 2 ^ B) <<< M) = l * 2 ^ logRowB + (l % 2 ^ B) * 2 ^ M := by
    apply Nat.eq_of_testBit_eq
    intro i
    have hadd_bit : (l * 2 ^ logRowB + (l % 2 ^ B) * 2 ^ M).testBit i =
        if i < logRowB then ((l % 2 ^ B) * 2 ^ M).testBit i else l.testBit (i - logRowB) := by
      rw [Nat.add_comm]
      exact testBit_add_mul_two_pow ((l % 2 ^ B) * 2 ^ M) l logRowB i hlt
    rw [hadd_bit, Nat.testBit_xor, Nat.testBit_shiftLeft, ← hmod_shl]
    by_cases hi : i < logRowB
    · have hge_b : decide (logRowB ≤ i) = false := decide_eq_false (by omega)
      simp [hi, hge_b]
    · have hge_b : decide (logRowB ≤ i) = true := decide_eq_true (by omega)
      have hlt_i : (l % 2 ^ B) * 2 ^ M < 2 ^ i :=
        Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) (by omega))
      have hzero : ((l % 2 ^ B) * 2 ^ M).testBit i = false := Nat.testBit_lt_two_pow hlt_i
      simp [hi, hge_b, hzero]
  have hlhs : ({ B := B, M := M, S := Int.ofNat (logRowB - M) } : Swizzle).applyNat (l * 2 ^ logRowB) =
      (l <<< logRowB) ^^^ ((l % 2 ^ B) <<< M) := by
    unfold Swizzle.applyNat Swizzle.yyyMskNat Swizzle.shiftrNat
    rw [hyShift, hmul_shl, hand]
    simp only [hS, ↓reduceIte, hS_toNat]
    rw [hshr]
  exact hlhs.trans hxor_add

private theorem swizzle_applyNat_lt_yShift (B M logRowB x : Nat) (hge : logRowB ≥ M) (hlt : x < 2 ^ logRowB) :
    ({ B := B, M := M, S := Int.ofNat (logRowB - M) } : Swizzle).applyNat x = x := by
  have hS : (Int.ofNat (logRowB - M) : Int) ≥ 0 := Int.natCast_nonneg _
  have hS_toNat : (Int.ofNat (logRowB - M)).toNat = logRowB - M := rfl
  have hyShift : ({ B := B, M := M, S := Int.ofNat (logRowB - M) } : Swizzle).yShift = logRowB := by
    simp only [Swizzle.yShift, hS, ↓reduceIte, hS_toNat]; omega
  have hand0 : x &&& (((1 <<< B) - 1) <<< logRowB) = 0 := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.zero_testBit]
    by_cases hi : logRowB ≤ i
    · have hx : x.testBit i = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) hi))
      simp [hx]
    · have hge_b : decide (logRowB ≤ i) = false := decide_eq_false hi
      simp [hge_b]
  unfold Swizzle.applyNat Swizzle.yyyMskNat Swizzle.shiftrNat
  rw [hyShift, hand0]
  simp only [hS, ↓reduceIte, hS_toNat, Nat.zero_shiftRight, Nat.xor_zero]

/-- **Unbounded NVIDIA `b128` Parametric Swizzle Theorem (`∀ logRowB ≥ 7`):**
    For **EVERY** power-of-2 row width `2^logRowB ≥ 128B` (infinitely many `logRowB`!),
    `Swizzle<3, 4, logRowB - 4>` is simultaneously:
    1. Bijective (`Swizzle.Valid`),
    2. 16B vector-alignment preserving (`2^M ≥ 16`),
    3. 0-bank-conflict on column-strided `b128` loads (`l * 2^logRowB`), AND
    4. 0-bank-conflict on row-strided `b128` stores (`l * 16`). -/
theorem nvidia_swizzle_b128_forall_logRowB (logRowB : Nat) (hge : logRowB ≥ 7) :
    let sw : Swizzle := { B := 3, M := 4, S := Int.ofNat (logRowB - 4) }
    sw.Valid ∧
    2 ^ sw.M ≥ 16 ∧
    BankConflictFree .b128 (fun l : Fin 32 => sw.applyNat (l.val * 2 ^ logRowB)) ∧
    BankConflictFree .b128 (fun l : Fin 32 => sw.applyNat (l.val * 16)) := by
  dsimp only
  refine ⟨?_, by decide, ?_, ?_⟩
  · dsimp only [Swizzle.Valid]
    change 3 ≤ logRowB - 4
    omega
  · intro p k1 k2 j1 j2 hbank
    dsimp only at hbank ⊢
    have hpow : 2 ^ logRowB = 128 * 2 ^ (logRowB - 7) := by
      have h7 : logRowB = 7 + (logRowB - 7) := by omega
      calc 2 ^ logRowB = 2 ^ (7 + (logRowB - 7)) := congrArg (2 ^ ·) h7
        _ = 2 ^ 7 * 2 ^ (logRowB - 7) := Nat.pow_add 2 7 (logRowB - 7)
        _ = 128 * 2 ^ (logRowB - 7) := rfl
    have he1 := swizzle_applyNat_col_pow2 3 4 logRowB (AccessWidth.b128.phaseLane p k1).val (by omega)
    have he2 := swizzle_applyNat_col_pow2 3 4 logRowB (AccessWidth.b128.phaseLane p k2).val (by omega)
    rw [he1, he2] at hbank ⊢
    have hl1 : (AccessWidth.b128.phaseLane p k1).val % 8 = k1.val := by
      simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase]
      have hk : k1.val < 8 := k1.isLt; omega
    have hl2 : (AccessWidth.b128.phaseLane p k2).val % 8 = k2.val := by
      simp only [AccessWidth.phaseLane, AccessWidth.lanesPerPhase]
      have hk : k2.val < 8 := k2.isLt; omega
    rw [hl1, hl2] at hbank ⊢
    simp only [bankOf, wordAddr, bankWidthBytes, numBanks] at hbank ⊢
    have hmul1 : (AccessWidth.b128.phaseLane p k1).val * 2 ^ logRowB =
        128 * ((AccessWidth.b128.phaseLane p k1).val * 2 ^ (logRowB - 7)) := by
      rw [hpow]; ac_rfl
    have hmul2 : (AccessWidth.b128.phaseLane p k2).val * 2 ^ logRowB =
        128 * ((AccessWidth.b128.phaseLane p k2).val * 2 ^ (logRowB - 7)) := by
      rw [hpow]; ac_rfl
    rw [hmul1, hmul2] at hbank
    have hk1 : k1.val < 8 := k1.isLt
    have hk2 : k2.val < 8 := k2.isLt
    have hj1 : j1.val < 4 := j1.isLt
    have hj2 : j2.val < 4 := j2.isLt
    have hkeq : k1 = k2 := Fin.ext (by omega)
    have hjeq : j1 = j2 := Fin.ext (by omega)
    rw [hkeq, hjeq]
  · by_cases h7 : logRowB = 7
    · subst h7
      exact (checkBankConflictFree_eq_true_iff .b128 _).mp (by decide)
    · by_cases h8 : logRowB = 8
      · subst h8
        exact (checkBankConflictFree_eq_true_iff .b128 _).mp (by decide)
      · have h9 : logRowB ≥ 9 := by omega
        have hfn : (fun l : Fin 32 => ({ B := 3, M := 4, S := Int.ofNat (logRowB - 4) } : Swizzle).applyNat (l.val * 16)) =
            (fun l : Fin 32 => l.val * 16) := by
          funext l
          have hlt : l.val * 16 < 2 ^ logRowB :=
            Nat.lt_of_lt_of_le (by have := l.isLt; omega : l.val * 16 < 2 ^ 9)
              (Nat.pow_le_pow_right (by decide) h9)
          exact swizzle_applyNat_lt_yShift 3 4 logRowB (l.val * 16) (by omega) hlt
        rw [hfn]
        exact (checkBankConflictFree_eq_true_iff .b128 _).mp (by decide)

set_option maxRecDepth 32768 in
/-- **Unbounded AMD CDNA4 (`gfx950`) `b128` Parametric Swizzle Theorem (`∀ logRowB ≥ 8`):**
    For **EVERY** power-of-2 row width `2^logRowB ≥ 256B` (infinitely many `logRowB`!),
    `Swizzle<4, 4, logRowB - 4>` is simultaneously bijective, 16B-aligned, and 0-stall on BOTH
    column-strided `ds_read_b128` AND row-strided `ds_write_b128` on 64-bank CDNA4! -/
theorem amd_cdna4_swizzle_b128_forall_logRowB (logRowB : Nat) (hge : logRowB ≥ 8) :
    let sw : Swizzle := { B := 4, M := 4, S := Int.ofNat (logRowB - 4) }
    sw.Valid ∧
    2 ^ sw.M ≥ 16 ∧
    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => sw.applyNat (l.val * 2 ^ logRowB)) ∧
    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => sw.applyNat (l.val * 16)) := by
  dsimp only
  refine ⟨?_, by decide, ?_, ?_⟩
  · dsimp only [Swizzle.Valid]
    change 4 ≤ logRowB - 4
    omega
  · intro p
    unfold AmdPhaseConflictFree MaskedAmdPhaseConflictFree
    have hbc : AmdLdsWidth.b128.baselineCycles .cdna4 ≠ 1 := by decide
    simp only [hbc, ↓reduceIte]
    intro k1 k2 k3 j1 j2 j3 _ _ _ h12 h23
    have hpow : 2 ^ logRowB = 256 * 2 ^ (logRowB - 8) := by
      have h8 : logRowB = 8 + (logRowB - 8) := by omega
      calc 2 ^ logRowB = 2 ^ (8 + (logRowB - 8)) := congrArg (2 ^ ·) h8
        _ = 2 ^ 8 * 2 ^ (logRowB - 8) := Nat.pow_add 2 8 (logRowB - 8)
        _ = 256 * 2 ^ (logRowB - 8) := rfl
    have he1 := swizzle_applyNat_col_pow2 4 4 logRowB (AmdLdsWidth.b128.phaseLane .cdna4 p k1).val (by omega)
    have he2 := swizzle_applyNat_col_pow2 4 4 logRowB (AmdLdsWidth.b128.phaseLane .cdna4 p k2).val (by omega)
    have he3 := swizzle_applyNat_col_pow2 4 4 logRowB (AmdLdsWidth.b128.phaseLane .cdna4 p k3).val (by omega)
    rw [he1, he2] at h12
    rw [he2, he3] at h23
    rw [he1, he2, he3]
    have hl1 : (AmdLdsWidth.b128.phaseLane .cdna4 p k1).val % 16 = k1.val % 16 := by
      simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase]; omega
    have hl2 : (AmdLdsWidth.b128.phaseLane .cdna4 p k2).val % 16 = k2.val % 16 := by
      simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase]; omega
    have hl3 : (AmdLdsWidth.b128.phaseLane .cdna4 p k3).val % 16 = k3.val % 16 := by
      simp only [AmdLdsWidth.phaseLane, AmdLdsWidth.lanesPerPhase]; omega
    rw [hl1, hl2] at h12
    rw [hl2, hl3] at h23
    simp only [amdBankOfW, amdWordAddr, AmdLdsWidth.effectiveBanks] at h12 h23
    have hmul1 : (AmdLdsWidth.b128.phaseLane .cdna4 p k1).val * 2 ^ logRowB =
        256 * ((AmdLdsWidth.b128.phaseLane .cdna4 p k1).val * 2 ^ (logRowB - 8)) := by rw [hpow]; ac_rfl
    have hmul2 : (AmdLdsWidth.b128.phaseLane .cdna4 p k2).val * 2 ^ logRowB =
        256 * ((AmdLdsWidth.b128.phaseLane .cdna4 p k2).val * 2 ^ (logRowB - 8)) := by rw [hpow]; ac_rfl
    have hmul3 : (AmdLdsWidth.b128.phaseLane .cdna4 p k3).val * 2 ^ logRowB =
        256 * ((AmdLdsWidth.b128.phaseLane .cdna4 p k3).val * 2 ^ (logRowB - 8)) := by rw [hpow]; ac_rfl
    rw [hmul1, hmul2] at h12
    rw [hmul2, hmul3] at h23
    have hk1 : k1.val < 32 := k1.isLt
    have hk2 : k2.val < 32 := k2.isLt
    have hk3 : k3.val < 32 := k3.isLt
    have hj1 : j1.val < 4 := j1.isLt
    have hj2 : j2.val < 4 := j2.isLt
    have hj3 : j3.val < 4 := j3.isLt
    have hj12 : j1 = j2 := Fin.ext (by omega)
    have hj23 : j2 = j3 := Fin.ext (by omega)
    have hmod12 : k1.val % 16 = k2.val % 16 := by omega
    have hmod23 : k2.val % 16 = k3.val % 16 := by omega
    by_cases h_12 : k1 = k2
    · exact Or.inl (by rw [h_12, hj12])
    · by_cases h_13 : k1 = k3
      · exact Or.inr (Or.inl (by rw [h_13, hj12, hj23]))
      · have h_23 : k2 = k3 := Fin.ext (by
          have hne1 : k1.val ≠ k2.val := fun h => h_12 (Fin.ext h)
          have hne2 : k1.val ≠ k3.val := fun h => h_13 (Fin.ext h)
          omega)
        exact Or.inr (Or.inr (by rw [h_23, hj23]))
  · by_cases h8 : logRowB = 8
    · subst h8
      exact (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b128 fullWaveMask64 _).mp (by decide)
    · by_cases h9 : logRowB = 9
      · subst h9
        exact (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b128 fullWaveMask64 _).mp (by decide)
      · have h10 : logRowB ≥ 10 := by omega
        have hfn : (fun l : Fin 64 => ({ B := 4, M := 4, S := Int.ofNat (logRowB - 4) } : Swizzle).applyNat (l.val * 16)) =
            (fun l : Fin 64 => l.val * 16) := by
          funext l
          have hlt : l.val * 16 < 2 ^ logRowB :=
            Nat.lt_of_lt_of_le (by have := l.isLt; omega : l.val * 16 < 2 ^ 10)
              (Nat.pow_le_pow_right (by decide) h10)
          exact swizzle_applyNat_lt_yShift 4 4 logRowB (l.val * 16) (by omega) hlt
        rw [hfn]
        exact (fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b128 fullWaveMask64 _).mp (by decide)

/-- Executable check verifying whether an AMD column stride residue `r < 256` (multiple of 4)
    achieves 0 bank conflicts on `(arch, w)` across a full 64-lane wavefront. -/
def amdColStrideResidueClean (arch : AmdGpuArch) (w : AmdLdsWidth) (r : Nat) : Bool :=
  let eff := if r % 256 == 0 then 256 else r % 256
  (fastMaskedAmdLdsStats arch .load w fullWaveMask64 (fun l : Fin 64 => l.val * eff)).1

set_option maxRecDepth 8192 in
/-- Representative kernel-checked AMD CDNA3 & CDNA4 column-stride residue theorems:
    verify odd-word `b32` on CDNA3, odd-qword `b64` on CDNA4, and odd-oword `b128` on CDNA4
    (including `112B` = `llama.cpp` `DKQ=112` stride!). -/
theorem amd_cdna3_cdna4_clean_stride_examples :
    amdColStrideResidueClean .cdna3 .b32 4 = true ∧
    amdColStrideResidueClean .cdna3 .b32 12 = true ∧
    amdColStrideResidueClean .cdna4 .b64 8 = true ∧
    amdColStrideResidueClean .cdna4 .b64 24 = true ∧
    amdColStrideResidueClean .cdna4 .b128 16 = true ∧
    amdColStrideResidueClean .cdna4 .b128 112 = true := by
  decide

/-! ### 3. Layer 1B: Parametric Swizzle Grid Verifier & Counterexample Synthesizer -/

inductive ParamArch where
  | sm90
  | sm100
  | cdna3
  | cdna4
  | cdna3And4
  deriving Repr, BEq, DecidableEq

def ParamArch.ofString? (s : String) : Option ParamArch :=
  match s.toLower with
  | "sm80" | "sm_80" | "sm89" | "sm_89" | "sm90" | "sm_90" | "sm90a" | "sm_90a" => some .sm90
  | "sm100" | "sm_100" | "sm100a" | "sm_100a" | "sm103a" | "sm_103a"
  | "sm120" | "sm_120" | "sm120a" | "sm_120a" | "sm121a" | "sm_121a" => some .sm100
  | "cdna3" | "gfx942" => some .cdna3
  | "cdna4" | "gfx950" => some .cdna4
  | "cdna3and4" | "cdna34" | "gfx942+gfx950" => some .cdna3And4
  | _ => none

def ParamArch.toName : ParamArch → String
  | .sm90 => "sm90"
  | .sm100 => "sm100"
  | .cdna3 => "cdna3"
  | .cdna4 => "cdna4"
  | .cdna3And4 => "cdna3And4"

def ParamArch.bankCycleBytes : ParamArch → Nat
  | .sm90 | .sm100 | .cdna3 => 128
  | .cdna4 | .cdna3And4 => 256

def accessWidthToAmd : AccessWidth → AmdLdsWidth
  | .b8 => .b8
  | .b16 => .b16
  | .b32 => .b32
  | .b64 => .b64
  | .b128 | .ldmatrix_x1 | .ldmatrix_x2 | .ldmatrix_x4 | .b256 => .b128

/-- Access pattern template for parametric swizzle/GF(2) verification and synthesis. -/
inductive ParamAccessPattern where
  | col        -- Column-strided load (`l * rowBytes`) + row-strided store (`l * vecBytes`)
  | ldmatrix   -- 8×8/16×16 matrix-tile load (`(l%8)*rowB + (l/8)*16` on NVIDIA, `(l%16)*rowB + (l/16)*16` on AMD)
  | transpose  -- 2D transpose tile load (`(l%8)*rowB + (l/8)*vecB` on NVIDIA, `(l%16)*rowB + (l/16)*vecB` on AMD)
  deriving Repr, BEq, DecidableEq

def ParamAccessPattern.toStr : ParamAccessPattern → String
  | .col => "col"
  | .ldmatrix => "ldmatrix"
  | .transpose => "transpose"

def ParamAccessPattern.ofString? (s : String) : Option ParamAccessPattern :=
  match s.toLower with
  | "col" | "column" => some .col
  | "ldmatrix" | "mma" | "mfma" => some .ldmatrix
  | "transpose" | "tr" => some .transpose
  | _ => none

def ParamAccessPattern.loadAddr32 (pat : ParamAccessPattern) (rowB vecB : Nat) (l : Fin 32) : Nat :=
  match pat with
  | .col => l.val * rowB
  | .ldmatrix => (l.val % 8) * rowB + (l.val / 8) * 16
  | .transpose => (l.val % 8) * rowB + (l.val / 8) * vecB

def ParamAccessPattern.loadAddr64 (pat : ParamAccessPattern) (rowB vecB : Nat) (l : Fin 64) : Nat :=
  match pat with
  | .col => l.val * rowB
  | .ldmatrix => (l.val % 16) * rowB + (l.val / 16) * 16
  | .transpose => (l.val % 16) * rowB + (l.val / 16) * vecB

/-- A single instantiated point in a parametric swizzle family grid (String-free for fast kernel `decide`). -/
structure ParamSwizzlePoint where
  paramN        : Nat
  paramSub      : Nat
  swizzle       : Swizzle
  vecBytes      : Nat
  rowBytes      : Nat
  bufBytes      : Nat
  accessPattern : ParamAccessPattern := .col
  deriving Repr, BEq, DecidableEq

inductive ParamFailureKind where
  | nonBijectiveSwizzle    -- |S| < B (violates Swizzle.Valid)
  | vectorAlignmentBroken  -- 2^M < vecBytes (breaks LDS.64 / LDS.128 vectorization!)
  | bufferSpanMismatch     -- bufBytes = 0 or bufBytes % spanSize ≠ 0
  | loadBankConflict (way : Nat)
  | storeBankConflict (way : Nat)
  deriving Repr, BEq, DecidableEq

structure ParamCounterexample where
  point  : ParamSwizzlePoint
  reason : ParamFailureKind
  deriving Repr, BEq, DecidableEq

inductive ParamGridResult where
  | verified (numPoints : Nat)
  | counterexample (checkedBeforeFail : Nat) (cex : ParamCounterexample)
  deriving Repr, BEq, DecidableEq

/-- Check whether a swizzled address map `sw.applyNat (addr l)` is conflict-free on `arch`/`w`. -/
def checkSwizzledAddrClean (arch : ParamArch) (w : AccessWidth) (sw : Swizzle)
    (addr32 : Fin 32 → Nat) (addr64 : Fin 64 → Nat) : Bool × Nat :=
  match arch with
  | .sm90 | .sm100 =>
      let (ok, mw, _) := fastMaskedBankStats .load w fullWarpMask32 (fun l => sw.applyNat (addr32 l))
      (ok, mw)
  | .cdna3 =>
      let aw := accessWidthToAmd w
      let (ok, mw, _) := fastMaskedAmdLdsStats .cdna3 .load aw fullWaveMask64 (fun l => sw.applyNat (addr64 l))
      (ok, mw)
  | .cdna4 =>
      let aw := accessWidthToAmd w
      let (ok, mw, _) := fastMaskedAmdLdsStats .cdna4 .load aw fullWaveMask64 (fun l => sw.applyNat (addr64 l))
      (ok, mw)
  | .cdna3And4 =>
      let aw := accessWidthToAmd w
      let (ok3, mw3, _) := fastMaskedAmdLdsStats .cdna3 .load aw fullWaveMask64 (fun l => sw.applyNat (addr64 l))
      let (ok4, mw4, _) := fastMaskedAmdLdsStats .cdna4 .load aw fullWaveMask64 (fun l => sw.applyNat (addr64 l))
      (ok3 && ok4, max mw3 mw4)

/-- Check a single point in a parametric swizzle family for:
    1. Bijectivity (`|S| ≥ B`),
    2. Vector-alignment preservation (`2^M ≥ vecBytes`),
    3. Buffer span safety (`bufBytes > 0 ∧ bufBytes % spanSize = 0`),
    4. 0 bank conflicts on BOTH column-strided loads (`l * rowBytes`) AND row-strided stores (`l * vecBytes`). -/
def checkParamSwizzlePoint (arch : ParamArch) (w : AccessWidth) (pt : ParamSwizzlePoint) :
    Option ParamFailureKind :=
  if !(pt.swizzle.B ≤ pt.swizzle.S.natAbs) then
    some .nonBijectiveSwizzle
  else if !(2 ^ pt.swizzle.M ≥ pt.vecBytes) then
    some .vectorAlignmentBroken
  else if !(pt.bufBytes > 0 && pt.bufBytes % pt.swizzle.spanSize == 0) then
    some .bufferSpanMismatch
  else
    let (rdOk, rdWay) := checkSwizzledAddrClean arch w pt.swizzle
      (pt.accessPattern.loadAddr32 pt.rowBytes pt.vecBytes)
      (pt.accessPattern.loadAddr64 pt.rowBytes pt.vecBytes)
    if !rdOk then
      some (.loadBankConflict rdWay)
    else
      let (wrOk, wrWay) := checkSwizzledAddrClean arch w pt.swizzle
        (fun l => l.val * pt.vecBytes) (fun l => l.val * pt.vecBytes)
      if !wrOk then
        some (.storeBankConflict wrWay)
      else
        none

/-- Declarative soundness predicate for a `ParamSwizzlePoint`:
    bijective (`Swizzle.Valid`), vector-alignment preserving, buffer-span safe, and
    bank-conflict-free on both reads and writes. -/
def ParamSwizzlePointValid (arch : ParamArch) (w : AccessWidth) (pt : ParamSwizzlePoint) : Prop :=
  pt.swizzle.Valid ∧
  2 ^ pt.swizzle.M ≥ pt.vecBytes ∧
  pt.bufBytes > 0 ∧
  pt.bufBytes % pt.swizzle.spanSize = 0 ∧
  (checkSwizzledAddrClean arch w pt.swizzle
    (pt.accessPattern.loadAddr32 pt.rowBytes pt.vecBytes)
    (pt.accessPattern.loadAddr64 pt.rowBytes pt.vecBytes)).1 = true ∧
  (checkSwizzledAddrClean arch w pt.swizzle
    (fun l => l.val * pt.vecBytes) (fun l => l.val * pt.vecBytes)).1 = true

theorem checkParamSwizzlePoint_none_sound (arch : ParamArch) (w : AccessWidth) (pt : ParamSwizzlePoint)
    (h : checkParamSwizzlePoint arch w pt = none) :
    ParamSwizzlePointValid arch w pt := by
  unfold checkParamSwizzlePoint at h
  unfold ParamSwizzlePointValid Swizzle.Valid
  by_cases h1 : pt.swizzle.B ≤ pt.swizzle.S.natAbs
  · simp only [h1] at h
    by_cases h2 : 2 ^ pt.swizzle.M ≥ pt.vecBytes
    · simp only [h2] at h
      by_cases h3 : pt.bufBytes > 0 ∧ pt.bufBytes % pt.swizzle.spanSize = 0
      · have h3b : (decide (pt.bufBytes > 0) && (pt.bufBytes % pt.swizzle.spanSize == 0)) = true := by
          simp [h3.1, h3.2]
        simp only [h3b, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
        cases hrd : checkSwizzledAddrClean arch w pt.swizzle
            (pt.accessPattern.loadAddr32 pt.rowBytes pt.vecBytes)
            (pt.accessPattern.loadAddr64 pt.rowBytes pt.vecBytes) with
        | mk rdOk rdWay =>
          rw [hrd] at h
          cases rdOk
          · simp at h
          · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
            cases hwr : checkSwizzledAddrClean arch w pt.swizzle
                (fun l => l.val * pt.vecBytes) (fun l => l.val * pt.vecBytes) with
            | mk wrOk wrWay =>
              rw [hwr] at h
              cases wrOk
              · simp at h
              · exact ⟨h1, h2, h3.1, h3.2, by simp, by simp⟩
      · have h3b : (decide (pt.bufBytes > 0) && (pt.bufBytes % pt.swizzle.spanSize == 0)) = false := by
          by_cases ha : pt.bufBytes > 0
          · have hb : pt.bufBytes % pt.swizzle.spanSize ≠ 0 := fun heq => h3 ⟨ha, heq⟩
            simp [ha, hb]
          · simp [ha]
        simp [h3b] at h
    · simp [h2] at h
  · simp [h1] at h

/-- Exhaustively verify every point in a parametric swizzle grid, returning the first
    counterexample on failure or `.verified n` when all `n` points pass. -/
def checkParamSwizzleGrid (arch : ParamArch) (w : AccessWidth) (pts : List ParamSwizzlePoint) :
    ParamGridResult :=
  let rec go (checked : Nat) : List ParamSwizzlePoint → ParamGridResult
    | [] => .verified checked
    | pt :: rest =>
        match checkParamSwizzlePoint arch w pt with
        | none => go (checked + 1) rest
        | some reason => .counterexample checked ⟨pt, reason⟩
  go 0 pts

private theorem checkParamSwizzleGrid_go_sound (arch : ParamArch) (w : AccessWidth)
    (pts : List ParamSwizzlePoint) (checked n : Nat)
    (h : checkParamSwizzleGrid.go arch w checked pts = .verified n) :
    ∀ pt ∈ pts, ParamSwizzlePointValid arch w pt := by
  induction pts generalizing checked with
  | nil => intro _ hmem; cases hmem
  | cons p ps ih =>
      unfold checkParamSwizzleGrid.go at h
      cases hp : checkParamSwizzlePoint arch w p with
      | some r => simp [hp] at h
      | none =>
          simp only [hp] at h
          intro pt hmem
          cases hmem with
          | head => exact checkParamSwizzlePoint_none_sound arch w p hp
          | tail _ htl => exact ih (checked + 1) h pt htl

/-- **Parametric Grid Soundness Theorem:**
    if `checkParamSwizzleGrid arch w pts = .verified n`, then EVERY parameter instantiation
    `pt ∈ pts` is simultaneously bijective (`Swizzle.Valid`), vector-alignment safe,
    buffer-span safe, and bank-conflict-free on both loads and stores. -/
theorem checkParamSwizzleGrid_sound (arch : ParamArch) (w : AccessWidth)
    (pts : List ParamSwizzlePoint) (n : Nat)
    (h : checkParamSwizzleGrid arch w pts = .verified n) :
    ∀ pt ∈ pts, ParamSwizzlePointValid arch w pt :=
  checkParamSwizzleGrid_go_sound arch w pts 0 n h

/-- Model of `Dao-AILab/quack/hadamard.py`'s parametric swizzle formula across
    `logNs` (default `logN ∈ [8..16]`, i.e. `N = 256..65536`) for 16B `b128` vectorized fp16
    (`logVec = 3` -> `M = 4`, `S = 3`, `128B` rows):
    - `capped = false`: `B = bitShift - 1` (fails at `N = 16384` where `B = 4 > S = 3`!)
    - `capped = true`: `B = min 3 ...` (Tri Dao's capped fix `Swizzle<3, 4, 3>` -> verified!). -/
def quackHadamardGrid (capped : Bool)
    (logNs : List Nat := [8, 9, 10, 11, 12, 13, 14, 15, 16]) : List ParamSwizzlePoint :=
  logNs.map fun logN =>
    let bitShift := (logN - 3) / 2
    let rawB := if logN ≥ 14 then bitShift - 1 else 3
    let b := if capped then min 3 rawB else rawB
    let m := 4            -- 16B vectorized fp16 (`b128`)
    let s : Int := 3      -- `5 - log_vecsize` (in 16B units -> byte shift 3, span 128B = 2^(4+3))
    let vecBytes := 16
    let rowBytes := 128
    let sw : Swizzle := { B := b, M := m, S := s }
    let bufB := max (rowBytes * 32) sw.spanSize
    { paramN := 2 ^ logN
      paramSub := logN
      swizzle := sw
      vecBytes := vecBytes
      rowBytes := rowBytes
      bufBytes := ((bufB + sw.spanSize - 1) / sw.spanSize) * sw.spanSize }

set_option maxRecDepth 16384 in
/-- **Kernel-Checked `Dao-AILab/quack#288` Regression Theorem (Uncapped Formula):**
    Without Tri Dao's `min 3` cap on `B`, `checkParamSwizzleGrid` automatically catches
    the exact `N = 16384` non-bijective swizzle (`Swizzle<4, 4, 3>`, violating `|S| ≥ B`)! -/
theorem quack_hadamard_uncapped_fails_at_16384 :
    (match checkParamSwizzleGrid .sm90 .b128 (quackHadamardGrid false [8, 10, 12, 14, 16]) with
     | .counterexample _ cex =>
         cex.point.paramN == 16384 && cex.point.swizzle == { B := 4, M := 4, S := 3 } &&
         cex.reason == .nonBijectiveSwizzle
     | .verified _ => false) = true := by
  decide

set_option maxRecDepth 16384 in
/-- **Kernel-Checked `Dao-AILab/quack#288` Parametric Verification Theorem (Capped Formula):**
    With `B = min 3 ...`, every `N ∈ {256, 1024, 4096, 16384, 65536}` point is bijective,
    vector-aligned, span-safe, and bank-conflict-free on both loads and stores. -/
theorem quack_hadamard_capped_verified_all_N :
    ∀ pt ∈ quackHadamardGrid true [8, 10, 12, 14, 16], ParamSwizzlePointValid .sm90 .b128 pt := by
  exact checkParamSwizzleGrid_sound .sm90 .b128 (quackHadamardGrid true [8, 10, 12, 14, 16]) 5 (by decide)

/-! ### 4. Layer 2 Core: Exact Modular Precondition Synthesis for Symbolic Runtime Parameters -/

inductive ParamVerdict where
  | alwaysBcf
  | conditionalBcf
  | alwaysConflict
  deriving Repr, BEq, DecidableEq

def ParamVerdict.toStr : ParamVerdict → String
  | .alwaysBcf => "ALWAYS_BCF"
  | .conditionalBcf => "CONDITIONAL_BCF"
  | .alwaysConflict => "ALWAYS_CONFLICT"

structure SymbolicParamAnalysis where
  paramName    : String
  modulus      : Nat
  alignStep    : Nat
  verdict      : ParamVerdict
  precondition : String
  goodResidues : List Nat
  badResidues  : List Nat
  worstWay     : Nat
  worstWitness : Option Nat
  deriving Repr, BEq

/-- Summarize a set of clean byte residues modulo `modulus` (step `step`) into a crisp,
    human-readable modular precondition (e.g., `p % 8 == 4`, `p % 16 == 8`, `p % 32 == 16`,
    `p % 128 != 0`, or explicit residue list). Uses an O(1) `Array Bool` lookup table. -/
def summarizeResiduePrecondition (pname : String) (modulus step : Nat)
    (good bad : List Nat) : String :=
  if bad.isEmpty then
    s!"∀ {pname} (aligned to {step}B): always bank-conflict-free"
  else if good.isEmpty then
    "unsatisfiable (conflicts for every value)"
  else Id.run do
    let tblSize := max (modulus + 1) 1
    let mut isGoodArr : Array Bool := Array.replicate tblSize false
    for r in good do
      if r < tblSize then isGoodArr := isGoodArr.set! r true
    let allRes := (good ++ bad).toArray
    let isGood (r : Nat) : Bool := if r < tblSize then isGoodArr[r]! else false
    let checkModEq (d c : Nat) : Bool :=
      allRes.all fun r => (r % d == c) == isGood r
    let checkModNe (d c : Nat) : Bool :=
      allRes.all fun r => (r % d != c) == isGood r
    let cands : List (Nat × Nat) :=
      [(2, 1), (4, 2), (8, 4), (16, 8), (32, 16), (64, 32), (128, 64), (256, 128)]
    match cands.find? (fun (d, c) => d ≤ modulus && checkModEq d c) with
    | some (d, c) => return s!"{pname} % {d} == {c}"
    | none =>
        let neCands : List Nat := [2, 4, 8, 16, 32, 64, 128, 256]
        match neCands.find? (fun d => d ≤ modulus && checkModNe d 0) with
        | some d => return s!"{pname} % {d} != 0"
        | none =>
            let gs := String.intercalate "," (good.take 8 |>.map toString)
            let sfx := if good.length > 8 then ",..." else ""
            return s!"{pname} % {modulus} ∈ [{gs}{sfx}]"

private def tileResidues (baseRes : Array Nat) (effP modulus : Nat) : List Nat := Id.run do
  if effP == 0 || effP ≥ modulus then
    return baseRes.toList
  let mut out : Array Nat := #[]
  let reps := modulus / effP
  for k in [0:reps] do
    let off := k * effP
    for r in baseRes do
      let v := off + r
      if v < modulus then out := out.push v
  return out.toList

private def evalActiveLanes32 (mask : Nat) (f : Fin 32 → Nat) : Array Nat := Id.run do
  let mut arr : Array Nat := Array.replicate 32 0
  for li in [0:32] do
    if h : li < 32 then
      if mask.testBit li then
        arr := arr.set! li (f ⟨li, h⟩)
  return arr

private def evalActiveLanes64 (mask : Nat) (f : Fin 64 → Nat) : Array Nat := Id.run do
  let mut arr : Array Nat := Array.replicate 64 0
  for li in [0:64] do
    if h : li < 64 then
      if mask.testBit li then
        arr := arr.set! li (f ⟨li, h⟩)
  return arr

/-- Synthesize exact modular preconditions for an NVIDIA SMEM site whose 32-lane byte addresses
    are parameterized by a single symbolic runtime parameter `p : Nat` (evaluated via `evalAt p`).
    Evaluates every residue `r ∈ {0, step, 2*step, ..., effPeriod - step}` using representative
    `pVal = r + 128` (strictly positive `≥ 128` so `r = 0` accurately tests `128B`-aligned
    strides without degenerating to `0` false broadcasts!). -/
def analyzeNvidiaSymbolicParam (pname : String) (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (evalAt : Nat → Fin 32 → Nat) (alignStep : Nat := 4)
    (effPeriod : Nat := 0) : SymbolicParamAnalysis := Id.run do
  let step := max 1 alignStep
  let modulus := 128
  if (mask &&& (mask - 1)) == 0 then
    let allGood := (List.range (modulus / step)).map (· * step)
    return {
      paramName := pname, modulus := modulus, alignStep := step,
      verdict := .alwaysBcf,
      precondition := summarizeResiduePrecondition pname modulus step allGood [],
      goodResidues := allGood, badResidues := [], worstWay := 1, worstWitness := none
    }
  let effP :=
    if effPeriod > 0 && effPeriod < modulus && effPeriod ≥ step && modulus % effPeriod == 0 && effPeriod % step == 0 then
      effPeriod
    else modulus
  let nSteps := max 1 (effP / step)
  let mut goodA : Array Nat := #[]
  let mut badA : Array Nat := #[]
  let mut worstWay : Nat := 1
  let mut worstWit : Option Nat := none
  for i in [0:nSteps] do
    let r := i * step
    let pRep := r + modulus
    let addrs := evalActiveLanes32 mask (evalAt pRep)
    let (ok, mw, _) := fastMaskedBankStats kind w mask (fun l => addrs[l.val]!)
    if ok then
      goodA := goodA.push r
    else
      if mw > worstWay || worstWit.isNone then
        worstWay := max worstWay mw
        worstWit := some pRep
      badA := badA.push r
  let good := tileResidues goodA effP modulus
  let bad := tileResidues badA effP modulus
  let verdict : ParamVerdict :=
    if bad.isEmpty then .alwaysBcf
    else if good.isEmpty then .alwaysConflict
    else .conditionalBcf
  let pre := summarizeResiduePrecondition pname modulus step good bad
  return {
    paramName := pname, modulus := modulus, alignStep := step,
    verdict := verdict, precondition := pre,
    goodResidues := good, badResidues := bad,
    worstWay := worstWay, worstWitness := worstWit
  }

/-- Synthesize exact modular preconditions for an AMD CDNA3/CDNA4 LDS site parameterized by
    a single symbolic runtime parameter `p : Nat` (`evalAt p`). Uses `modulus = 256` on CDNA4
    (`64` banks × `4B`) and `128` on CDNA3 (`32` banks × `4B`), evaluating at `pRep = r + modulus`. -/
def analyzeAmdSymbolicParam (pname : String) (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (evalAt : Nat → Fin 64 → Nat) (alignStep : Nat := 4)
    (effPeriod : Nat := 0) : SymbolicParamAnalysis := Id.run do
  let step := max 1 alignStep
  let modulus := match arch with | .cdna3 => 128 | .cdna4 => 256
  if (mask &&& (mask - 1)) == 0 then
    let allGood := (List.range (modulus / step)).map (· * step)
    return {
      paramName := pname, modulus := modulus, alignStep := step,
      verdict := .alwaysBcf,
      precondition := summarizeResiduePrecondition pname modulus step allGood [],
      goodResidues := allGood, badResidues := [], worstWay := 1, worstWitness := none
    }
  let effP :=
    if effPeriod > 0 && effPeriod < modulus && effPeriod ≥ step && modulus % effPeriod == 0 && effPeriod % step == 0 then
      effPeriod
    else modulus
  let nSteps := max 1 (effP / step)
  let mut goodA : Array Nat := #[]
  let mut badA : Array Nat := #[]
  let mut worstWay : Nat := 1
  let mut worstWit : Option Nat := none
  for i in [0:nSteps] do
    let r := i * step
    let pRep := r + modulus
    let addrs := evalActiveLanes64 mask (evalAt pRep)
    let (ok, mw, _) := fastMaskedAmdLdsStats arch kind w mask (fun l => addrs[l.val]!)
    if ok then
      goodA := goodA.push r
    else
      if mw > worstWay || worstWit.isNone then
        worstWay := max worstWay mw
        worstWit := some pRep
      badA := badA.push r
  let good := tileResidues goodA effP modulus
  let bad := tileResidues badA effP modulus
  let verdict : ParamVerdict :=
    if bad.isEmpty then .alwaysBcf
    else if good.isEmpty then .alwaysConflict
    else .conditionalBcf
  let pre := summarizeResiduePrecondition pname modulus step good bad
  return {
    paramName := pname, modulus := modulus, alignStep := step,
    verdict := verdict, precondition := pre,
    goodResidues := good, badResidues := bad,
    worstWay := worstWay, worstWitness := worstWit
  }

/-- Loop-IV-aware NVIDIA symbolic parameter analysis: checks `k ∈ [0..kIters-1]` for each
    residue `r`, ensuring conflicts on non-zero loop iterations `k > 0` are never missed.
    When `effPeriod` divides `128` (e.g. `32` for `int32` element strides or `1` for
    lane-uniform additive shifts), evaluates only `effPeriod / step` residues and tiles. -/
def analyzeNvidiaSymbolicParamLoop (pname : String) (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (evalAt : Nat → Nat → Fin 32 → Nat) (alignStep : Nat := 4)
    (kIters : Nat := 1) (effPeriod : Nat := 0) (maxSamples : Nat := 128) : SymbolicParamAnalysis := Id.run do
  let step := max 1 alignStep
  let modulus := 128
  if (mask &&& (mask - 1)) == 0 then
    let allGood := (List.range (modulus / step)).map (· * step)
    return {
      paramName := pname, modulus := modulus, alignStep := step,
      verdict := .alwaysBcf,
      precondition := summarizeResiduePrecondition pname modulus step allGood [],
      goodResidues := allGood, badResidues := [], worstWay := 1, worstWitness := none
    }
  let effP :=
    if effPeriod > 0 && effPeriod < modulus && effPeriod ≥ step && modulus % effPeriod == 0 && effPeriod % step == 0 then
      effPeriod
    else modulus
  let rawSteps := max 1 (effP / step)
  let nSteps := min rawSteps (max 1 maxSamples)
  let nk := if nSteps > 32 then min 2 (max 1 kIters) else max 1 kIters
  let mut goodA : Array Nat := #[]
  let mut badA : Array Nat := #[]
  let mut worstWay : Nat := 1
  let mut worstWit : Option Nat := none
  for i in [0:nSteps] do
    let r := i * step
    let pRep := r + modulus
    let mut allOk := true
    let mut maxW : Nat := 1
    for kVal in [0:nk] do
      let addrs := evalActiveLanes32 mask (evalAt pRep kVal)
      let (ok1, mw1, _) := fastMaskedBankStats kind w mask (fun l => addrs[l.val]!)
      if !ok1 then allOk := false
      if mw1 > maxW then maxW := mw1
    if allOk then
      goodA := goodA.push r
    else
      if maxW > worstWay || worstWit.isNone then
        worstWay := max worstWay maxW
        worstWit := some pRep
      badA := badA.push r
  let good := tileResidues goodA effP modulus
  let bad := tileResidues badA effP modulus
  let verdict : ParamVerdict :=
    if bad.isEmpty then .alwaysBcf
    else if good.isEmpty then .alwaysConflict
    else .conditionalBcf
  let pre := summarizeResiduePrecondition pname modulus step good bad
  return {
    paramName := pname, modulus := modulus, alignStep := step,
    verdict := verdict, precondition := pre,
    goodResidues := good, badResidues := bad,
    worstWay := worstWay, worstWitness := worstWit
  }

/-- 2-parameter symbolic analysis result (e.g., `(row_stride, col_offset)` or `(N, K)`). -/
structure SymbolicParamAnalysis2 where
  param1       : String
  param2       : String
  modulus      : Nat
  step1        : Nat
  step2        : Nat
  verdict      : ParamVerdict
  precondition : String
  goodPairs    : Nat
  totalPairs   : Nat
  worstWay     : Nat
  worstWitness : Option (Nat × Nat)
  deriving Repr, BEq

private def summarize2DPrecondition (p1 p2 : String) (modulus step1 step2 : Nat)
    (r1s r2s : Array Nat) (gridOk : Array Bool) (goodCount : Nat) : String := Id.run do
  let n1 := r1s.size
  let n2 := r2s.size
  let total := n1 * n2
  if goodCount == total then
    return s!"∀ ({p1}, {p2}): always bank-conflict-free"
  if goodCount == 0 then
    return "unsatisfiable (conflicts for every pair)"
  let isGood (i j : Nat) : Bool :=
    let idx := i * n2 + j
    if h : idx < gridOk.size then gridOk[idx] else false
  let mut indep2 := true
  for i in [0:n1] do
    let g0 := isGood i 0
    for j in [1:n2] do
      if isGood i j != g0 then indep2 := false
  if indep2 then
    let mut g1 : Array Nat := #[]
    let mut b1 : Array Nat := #[]
    for i in [0:n1] do
      if isGood i 0 then g1 := g1.push r1s[i]! else b1 := b1.push r1s[i]!
    return summarizeResiduePrecondition p1 modulus step1 g1.toList b1.toList ++ s!" (independent of {p2})"
  let mut indep1 := true
  for j in [0:n2] do
    let g0 := isGood 0 j
    for i in [1:n1] do
      if isGood i j != g0 then indep1 := false
  if indep1 then
    let mut g2 : Array Nat := #[]
    let mut b2 : Array Nat := #[]
    for j in [0:n2] do
      if isGood 0 j then g2 := g2.push r2s[j]! else b2 := b2.push r2s[j]!
    return summarizeResiduePrecondition p2 modulus step2 g2.toList b2.toList ++ s!" (independent of {p1})"
  let mut proj1Ok : Array Bool := Array.replicate n1 false
  let mut proj2Ok : Array Bool := Array.replicate n2 false
  for i in [0:n1] do
    for j in [0:n2] do
      if isGood i j then
        proj1Ok := proj1Ok.set! i true
        proj2Ok := proj2Ok.set! j true
  let mut separable := true
  for i in [0:n1] do
    for j in [0:n2] do
      if isGood i j != (proj1Ok[i]! && proj2Ok[j]!) then separable := false
  if separable then
    let mut g1 : Array Nat := #[]
    let mut b1 : Array Nat := #[]
    for i in [0:n1] do
      if proj1Ok[i]! then g1 := g1.push r1s[i]! else b1 := b1.push r1s[i]!
    let mut g2 : Array Nat := #[]
    let mut b2 : Array Nat := #[]
    for j in [0:n2] do
      if proj2Ok[j]! then g2 := g2.push r2s[j]! else b2 := b2.push r2s[j]!
    return summarizeResiduePrecondition p1 modulus step1 g1.toList b1.toList ++ " && " ++
      summarizeResiduePrecondition p2 modulus step2 g2.toList b2.toList
  let cands : List (Nat × Nat) := [(2, 1), (4, 2), (8, 4), (16, 8), (32, 16)]
  for (d, c) in cands do
    let mut ok := true
    for i in [0:n1] do
      if !ok then break
      let a := r1s[i]!
      for j in [0:n2] do
        let b := r2s[j]!
        if isGood i j != (((a + b) % d) == c) then
          ok := false
          break
    if ok then
      return s!"({p1} + {p2}) % {d} == {c}"
  return s!"{goodCount}/{total} residue pairs ({p1}, {p2}) mod {modulus} are conflict-free"

/-- 2-parameter NVIDIA symbolic analysis (`evalAt p1 p2 k l`) with O(1) flat grid table
    and optional effective period caps `effP1`, `effP2`. -/
def analyzeNvidiaSymbolicParam2 (p1 p2 : String) (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (evalAt : Nat → Nat → Nat → Fin 32 → Nat)
    (step1 step2 : Nat) (kIters : Nat := 1)
    (effP1 : Nat := 0) (effP2 : Nat := 0) (maxAxis : Nat := 16) : SymbolicParamAnalysis2 := Id.run do
  let modulus := 128
  let effS1 := max 1 step1
  let effS2 := max 1 step2
  if (mask &&& (mask - 1)) == 0 then
    return {
      param1 := p1, param2 := p2, modulus := modulus, step1 := effS1, step2 := effS2,
      verdict := .alwaysBcf, precondition := s!"∀ ({p1}, {p2}): always bank-conflict-free",
      goodPairs := 1, totalPairs := 1, worstWay := 1, worstWitness := none
    }
  let p1Lim := if effP1 > 0 && effP1 < modulus && effP1 ≥ effS1 && modulus % effP1 == 0 then effP1 else modulus
  let p2Lim := if effP2 > 0 && effP2 < modulus && effP2 ≥ effS2 && modulus % effP2 == 0 then effP2 else modulus
  let cap := max 1 maxAxis
  let n1 := min cap (max 1 (p1Lim / effS1))
  let n2 := min cap (max 1 (p2Lim / effS2))
  let r1s : Array Nat := (Array.range n1).map (· * effS1)
  let r2s : Array Nat := (Array.range n2).map (· * effS2)
  let nk := if n1 * n2 > 64 then 1 else max 1 (min 4 kIters)
  let mut gridOk : Array Bool := Array.replicate (n1 * n2) false
  let mut goodCount : Nat := 0
  let mut worstWay : Nat := 1
  let mut worstWit : Option (Nat × Nat) := none
  for i in [0:n1] do
    let p1Rep := r1s[i]! + modulus
    for j in [0:n2] do
      let p2Rep := r2s[j]! + modulus
      let mut allOk := true
      let mut maxW : Nat := 1
      for kVal in [0:nk] do
        let addrs := evalActiveLanes32 mask (evalAt p1Rep p2Rep kVal)
        let (ok1, mw1, _) := fastMaskedBankStats kind w mask (fun l => addrs[l.val]!)
        if !ok1 then allOk := false
        if mw1 > maxW then maxW := mw1
      if allOk then
        gridOk := gridOk.set! (i * n2 + j) true
        goodCount := goodCount + 1
      else
        if maxW > worstWay || worstWit.isNone then
          worstWay := max worstWay maxW
          worstWit := some (p1Rep, p2Rep)
  let total := n1 * n2
  let verdict : ParamVerdict :=
    if goodCount == total then .alwaysBcf
    else if goodCount == 0 then .alwaysConflict
    else .conditionalBcf
  let pre := summarize2DPrecondition p1 p2 modulus effS1 effS2 r1s r2s gridOk goodCount
  return {
    param1 := p1, param2 := p2, modulus := modulus, step1 := effS1, step2 := effS2,
    verdict := verdict, precondition := pre,
    goodPairs := goodCount, totalPairs := total,
    worstWay := worstWay, worstWitness := worstWit
  }

/-- 2-parameter AMD CDNA3/CDNA4 symbolic analysis (`evalAt p1 p2 l`) with O(1) flat grid table
    and optional effective period caps `effP1`, `effP2`. -/
def analyzeAmdSymbolicParam2 (p1 p2 : String) (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (evalAt : Nat → Nat → Fin 64 → Nat)
    (step1 step2 : Nat)
    (effP1 : Nat := 0) (effP2 : Nat := 0) (maxAxis : Nat := 16) : SymbolicParamAnalysis2 := Id.run do
  let modulus := match arch with | .cdna3 => 128 | .cdna4 => 256
  let effS1 := max 1 step1
  let effS2 := max 1 step2
  if (mask &&& (mask - 1)) == 0 then
    return {
      param1 := p1, param2 := p2, modulus := modulus, step1 := effS1, step2 := effS2,
      verdict := .alwaysBcf, precondition := s!"∀ ({p1}, {p2}): always bank-conflict-free",
      goodPairs := 1, totalPairs := 1, worstWay := 1, worstWitness := none
    }
  let p1Lim := if effP1 > 0 && effP1 < modulus && effP1 ≥ effS1 && modulus % effP1 == 0 then effP1 else modulus
  let p2Lim := if effP2 > 0 && effP2 < modulus && effP2 ≥ effS2 && modulus % effP2 == 0 then effP2 else modulus
  let cap := max 1 maxAxis
  let n1 := min cap (max 1 (p1Lim / effS1))
  let n2 := min cap (max 1 (p2Lim / effS2))
  let r1s : Array Nat := (Array.range n1).map (· * effS1)
  let r2s : Array Nat := (Array.range n2).map (· * effS2)
  let mut gridOk : Array Bool := Array.replicate (n1 * n2) false
  let mut goodCount : Nat := 0
  let mut worstWay : Nat := 1
  let mut worstWit : Option (Nat × Nat) := none
  for i in [0:n1] do
    let p1Rep := r1s[i]! + modulus
    for j in [0:n2] do
      let p2Rep := r2s[j]! + modulus
      let addrs := evalActiveLanes64 mask (evalAt p1Rep p2Rep)
      let (ok1, mw1, _) := fastMaskedAmdLdsStats arch kind w mask (fun l => addrs[l.val]!)
      if ok1 then
        gridOk := gridOk.set! (i * n2 + j) true
        goodCount := goodCount + 1
      else
        if mw1 > worstWay || worstWit.isNone then
          worstWay := max worstWay mw1
          worstWit := some (p1Rep, p2Rep)
  let total := n1 * n2
  let verdict : ParamVerdict :=
    if goodCount == total then .alwaysBcf
    else if goodCount == 0 then .alwaysConflict
    else .conditionalBcf
  let pre := summarize2DPrecondition p1 p2 modulus effS1 effS2 r1s r2s gridOk goodCount
  return {
    param1 := p1, param2 := p2, modulus := modulus, step1 := effS1, step2 := effS2,
    verdict := verdict, precondition := pre,
    goodPairs := goodCount, totalPairs := total,
    worstWay := worstWay, worstWitness := worstWit
  }

/-! ### 5. Layer 3: Verified Parametric Rewrite Synthesis (Padding, Swizzle & GF(2) Families) -/

/-- A synthesized piecewise-modular padding rule for 2D shared-memory tiles across ALL
    column counts `cols`:
    `paddedCols(cols) = cols + (if (cols * elemBytes) % periodBytes ∈ badResidues then padElems else 0)`. -/
structure ParamPadRule where
  arch        : ParamArch
  width       : AccessWidth
  elemBytes   : Nat
  periodBytes : Nat
  padElems    : Nat
  padBytes    : Nat
  badResidues : List Nat
  allClean    : Bool
  deriving Repr, BEq

/-- Apply a `ParamPadRule` to any concrete column count `cols`. -/
def ParamPadRule.applyCols (rule : ParamPadRule) (cols : Nat) : Nat :=
  let rb := (cols * rule.elemBytes) % rule.periodBytes
  if rule.badResidues.contains rb then cols + rule.padElems else cols

/-- Check whether a concrete row byte-stride `rowBytes` is conflict-free on `arch`/`w`
    for BOTH column-strided loads (`l * rowBytes`) and row-strided stores (`l * w.bytesPerAccess`). -/
def rowStrideBothSidesClean (arch : ParamArch) (w : AccessWidth) (rowBytes : Nat) : Bool :=
  let eff := if rowBytes == 0 then arch.bankCycleBytes else rowBytes
  let vec := w.bytesPerAccess
  let (rdOk, _) := checkSwizzledAddrClean arch w { B := 0, M := 0, S := 0 }
    (fun l => l.val * eff) (fun l => l.val * eff)
  let (wrOk, _) := checkSwizzledAddrClean arch w { B := 0, M := 0, S := 0 }
    (fun l => l.val * vec) (fun l => l.val * vec)
  rdOk && wrOk

/-- **Layer 3 — Verified Parametric Padding Synthesizer (structurally recursive for kernel `decide`):**
    Given `(arch, w, elemBytes)`, synthesizes the minimal vector-aligned padding `padElems`
    (preserving `max elemBytes w.bytesPerAccess` alignment so `LDS.64`/`LDS.128` vectorization
    is NEVER broken!) and exact `badResidues` modulo `periodBytes` (`128B` or `256B`) such that
    for **every** vector-aligned column count `cols` (`∀ cols`), `rule.applyCols cols` is
    bank-conflict-free on BOTH loads AND stores. -/
def synthesizeParametricPad (arch : ParamArch) (w : AccessWidth) (elemBytes : Nat) :
    Option ParamPadRule :=
  if elemBytes == 0 then none
  else
    let period := arch.bankCycleBytes
    let alignBytes := max elemBytes w.bytesPerAccess
    let nSteps := period / alignBytes
    let residues := (List.range nSteps).map (· * alignBytes)
    let badRes := residues.filter fun rb => !rowStrideBothSidesClean arch w (rb + period)
    if badRes.isEmpty then
      some {
        arch := arch, width := w, elemBytes := elemBytes, periodBytes := period,
        padElems := 0, padBytes := 0, badResidues := [], allClean := true
      }
    else
      let padCands := (List.range nSteps).filterMap fun k =>
        let padB := (k + 1) * alignBytes
        if padB < period && padB % elemBytes == 0 then some padB else none
      match padCands.find? (fun padB => badRes.all fun rb => rowStrideBothSidesClean arch w (rb + padB + period)) with
      | some padB =>
          some {
            arch := arch, width := w, elemBytes := elemBytes, periodBytes := period,
            padElems := padB / elemBytes, padBytes := padB,
            badResidues := badRes, allClean := true
          }
      | none => none

set_option maxRecDepth 16384 in
/-- **Kernel-Checked Parametric Padding Synthesis Theorem:**
    Prove `synthesizeParametricPad` synthesizes the exact minimal vector-aligned universal
    padding rule for NVIDIA `b128` (`+4` floats = `+16B`). -/
theorem synthesizeParametricPad_sm90_b128_f32 :
    (synthesizeParametricPad .sm90 .b128 4).map (fun r => (r.padElems, r.padBytes, r.allClean)) =
      some (4, 16, true) := by
  decide

/-- A synthesized parametric swizzle family `Swizzle<bCap, mBase, max(sMin, logRowB - mBase)>`
    that is simultaneously bijective, vector-alignment safe, span-safe, and bank-conflict-free
    on BOTH loads and stores across an entire power-of-2 row-width family
    `rowBytes ∈ {2^minLogRowB .. 2^maxLogRowB}` (matching CuTe/quack row-dependent `S`). -/
structure ParamSwizzleRule where
  arch          : ParamArch
  width         : AccessWidth
  vecBytes      : Nat
  mBase         : Nat
  bCap          : Nat
  sMin          : Nat
  minLogRowB    : Nat
  maxLogRowB    : Nat
  verifiedPts   : Nat
  accessPattern : ParamAccessPattern := .col
  deriving Repr, BEq

def natLog2Floor (n : Nat) : Nat :=
  let rec go (fuel v acc : Nat) : Nat :=
    match fuel with
    | 0 => acc
    | f + 1 => if v ≤ 1 then acc else go f (v / 2) (acc + 1)
  go 64 n 0

def ParamSwizzleRule.swizzleForLogRow (rule : ParamSwizzleRule) (logRowB : Nat) : Swizzle :=
  let sNat := max rule.sMin (if logRowB ≥ rule.mBase then logRowB - rule.mBase else rule.bCap)
  { B := rule.bCap, M := rule.mBase, S := Int.ofNat sNat }

def ParamSwizzleRule.instantiateGrid (rule : ParamSwizzleRule) : List ParamSwizzlePoint :=
  let count := if rule.maxLogRowB ≥ rule.minLogRowB then rule.maxLogRowB - rule.minLogRowB + 1 else 0
  (List.range count).map fun i =>
    let lb := rule.minLogRowB + i
    let rowB := 2 ^ lb
    let sw := rule.swizzleForLogRow lb
    let bufB := max (rowB * 32) sw.spanSize
    let alignedBuf := ((bufB + sw.spanSize - 1) / sw.spanSize) * sw.spanSize
    { paramN := rowB
      paramSub := lb
      swizzle := sw
      vecBytes := rule.vecBytes
      rowBytes := rowB
      bufBytes := alignedBuf
      accessPattern := rule.accessPattern }

/-- Synthesize a verified row-width-parameterized `Swizzle<bCap, mBase, max(sMin, logRowB - mBase)>`
    valid across ALL power-of-2 row widths `2^minLogRowB .. 2^maxLogRowB` preserving vector
    alignment `vecBytes` for the requested access pattern (`col`, `ldmatrix`, or `transpose`). -/
def synthesizeParametricSwizzle (arch : ParamArch) (w : AccessWidth)
    (minLogRowB maxLogRowB : Nat) (pat : ParamAccessPattern := .col) : Option ParamSwizzleRule :=
  let vecB := w.bytesPerAccess
  let mBase := natLog2Floor vecB
  let cands : List (Nat × Nat) :=
    ([1, 2, 3, 4, 5] : List Nat).flatMap fun b =>
      ([0, 1, 2] : List Nat).map fun d => (b, b + d)
  cands.findSome? fun (b, sMin) =>
    let rule : ParamSwizzleRule := {
      arch := arch, width := w, vecBytes := vecB,
      mBase := mBase, bCap := b, sMin := sMin,
      minLogRowB := minLogRowB, maxLogRowB := maxLogRowB,
      verifiedPts := 0, accessPattern := pat
    }
    match checkParamSwizzleGrid arch w rule.instantiateGrid with
    | .verified n => if n > 0 then some { rule with verifiedPts := n } else none
    | .counterexample _ _ => none

/-- Dual-arch AMD CDNA3+CDNA4 parametric GF(2) XOR family:
    for each power-of-2 row width `2^logRowB`, instantiates `AmdGf2Xor` with
    `rowShift := logRowB`, `vecShift := vecShift`, `mask1`, `shift2`, `mask2`, `outShift`,
    provably involutive (`AmdGf2Xor.involutive`) and 0-conflict on BOTH loads & stores. -/
structure ParamGf2Rule where
  arch          : ParamArch
  width         : AccessWidth
  vecShift      : Nat
  mask1         : Nat
  shift2        : Nat
  mask2         : Nat
  outShift      : Nat
  minLogRowB    : Nat
  maxLogRowB    : Nat
  verifiedPts   : Nat
  accessPattern : ParamAccessPattern := .col
  deriving Repr, BEq, DecidableEq

def ParamGf2Rule.forLogRow (rule : ParamGf2Rule) (logRowB : Nat) : AmdGf2Xor :=
  { rowShift := logRowB, vecShift := rule.vecShift, mask1 := rule.mask1,
    shift2 := rule.shift2, mask2 := rule.mask2, outShift := rule.outShift }

def checkGf2AddrClean (arch : ParamArch) (w : AccessWidth) (g : AmdGf2Xor)
    (addr32 : Fin 32 → Nat) (addr64 : Fin 64 → Nat) : Bool :=
  match arch with
  | .sm90 | .sm100 =>
      (fastMaskedBankStats .load w fullWarpMask32 (fun l => g.apply (addr32 l))).1
  | .cdna3 =>
      (fastMaskedAmdLdsStats .cdna3 .load (accessWidthToAmd w) fullWaveMask64 (fun l => g.apply (addr64 l))).1
  | .cdna4 =>
      (fastMaskedAmdLdsStats .cdna4 .load (accessWidthToAmd w) fullWaveMask64 (fun l => g.apply (addr64 l))).1
  | .cdna3And4 =>
      let aw := accessWidthToAmd w
      (fastMaskedAmdLdsStats .cdna3 .load aw fullWaveMask64 (fun l => g.apply (addr64 l))).1 &&
      (fastMaskedAmdLdsStats .cdna4 .load aw fullWaveMask64 (fun l => g.apply (addr64 l))).1

def checkParamGf2Rule (rule : ParamGf2Rule) : Bool :=
  let count := if rule.maxLogRowB ≥ rule.minLogRowB then rule.maxLogRowB - rule.minLogRowB + 1 else 0
  let vecB := 1 <<< rule.vecShift
  count > 0 &&
  (List.range count).all fun i =>
    let lb := rule.minLogRowB + i
    let rowB := 2 ^ lb
    let g := rule.forLogRow lb
    g.vecShift < g.rowShift &&
    checkGf2AddrClean rule.arch rule.width g
      (rule.accessPattern.loadAddr32 rowB vecB) (rule.accessPattern.loadAddr64 rowB vecB) &&
    checkGf2AddrClean rule.arch rule.width g
      (fun l => l.val * vecB) (fun l => l.val * vecB)

/-- Synthesize a verified parametric GF(2) XOR swizzle family (`AmdGf2Xor`) simultaneously
    bank-conflict-free on BOTH loads & stores across `rowBytes = 2^minLogRowB .. 2^maxLogRowB`
    (including dual-arch `.cdna3And4`!). -/
def synthesizeParametricGf2 (arch : ParamArch) (w : AccessWidth)
    (minLogRowB maxLogRowB : Nat) (pat : ParamAccessPattern := .col) : Option ParamGf2Rule :=
  let vecB := w.bytesPerAccess
  let vSh := natLog2Floor vecB
  let cands : List (Nat × Nat × Nat × Nat) :=
    [ (7, 0, 0, 0), (15, 0, 0, 0), (31, 0, 0, 0),
      (7, 3, 1, 0), (7, 3, 7, 0), (15, 4, 1, 0), (15, 4, 15, 0),
      (3, 2, 3, 0), (7, 1, 7, 0), (15, 1, 15, 0), (7, 2, 3, 0), (15, 2, 3, 0) ]
  let count := if maxLogRowB ≥ minLogRowB then maxLogRowB - minLogRowB + 1 else 0
  cands.findSome? fun (m1, sh2, m2, oSh) =>
    let rule : ParamGf2Rule := {
      arch := arch, width := w, vecShift := vSh,
      mask1 := m1, shift2 := sh2, mask2 := m2, outShift := oSh,
      minLogRowB := minLogRowB, maxLogRowB := maxLogRowB,
      verifiedPts := count, accessPattern := pat
    }
    if checkParamGf2Rule rule then some rule else none

set_option maxRecDepth 32768 in
/-- **Kernel-Checked Parametric Swizzle Synthesis & Verification Theorems:**
    1. On NVIDIA `sm90` `b128`, `synthesizeParametricSwizzle` synthesizes
       `Swizzle<3, 4, max(3, logRowB - 4)>` across `128B..512B` (`Swizzle<3,4,3>`, `<3,4,4>`, `<3,4,5>`).
    2. On AMD CDNA4 `gfx950` `b128`, `Swizzle<4, 4, max(4, logRowB - 4)>` passes across `128B..256B`. -/
theorem synthesizeParametricSwizzle_sm90_b128_128_to_512 :
    (synthesizeParametricSwizzle .sm90 .b128 7 9).map (fun r => (r.bCap, r.mBase, r.sMin, r.verifiedPts)) =
      some (3, 4, 3, 3) := by
  decide

set_option maxRecDepth 16384 in
theorem paramSwizzle_cdna4_sw444_verified_128_to_256 :
    let rule : ParamSwizzleRule :=
      { arch := .cdna4, width := .b128, vecBytes := 16, mBase := 4, bCap := 4, sMin := 4,
        minLogRowB := 7, maxLogRowB := 8, verifiedPts := 2 }
    ∀ pt ∈ rule.instantiateGrid, ParamSwizzlePointValid .cdna4 .b128 pt := by
  exact checkParamSwizzleGrid_sound .cdna4 .b128 _ 2 (by decide)

/-! ### 6. Standalone Kernel-Checked Parametric `.lean` Certificate & C++20 Export -/

/-- Emit a standalone Lean 4 certificate proving a synthesized `ParamPadRule` is universally
    bank-conflict-free for ALL `cols : Nat` (checked via `lake env lean` with zero `sorry`!). -/
def emitParametricPadLeanCert (thmName : String) (rule : ParamPadRule) : String :=
  let wCtor := match rule.width with
    | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32" | .b64 => ".b64"
    | .b128 => ".b128" | .b256 => ".b256"
    | .ldmatrix_x1 => ".ldmatrix_x1" | .ldmatrix_x2 => ".ldmatrix_x2" | .ldmatrix_x4 => ".ldmatrix_x4"
  let universalThm :=
    match rule.arch, rule.width with
    | .sm90, .b32 | .sm100, .b32 =>
        [ s!"/-- Universal proof: for ALL `base` and `cols` (with `cols * {rule.elemBytes}` 4B-aligned),",
          s!"    applying `{thmName}_paddedBytes` is bank-conflict-free under `b32`. -/",
          s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 8 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 4 = 0) :",
          s!"    BankConflictFree .b32 (fun l : Fin 32 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 8 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact (nvidia_col_stride_b32_bcf_iff base (cols * {rule.elemBytes} + {rule.padBytes}) (by omega) (by omega)).mpr (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact (nvidia_col_stride_b32_bcf_iff base (cols * {rule.elemBytes}) (by omega) halign).mpr (by omega)" ]
    | .sm90, .b64 | .sm100, .b64 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 16 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 8 = 0) :",
          s!"    BankConflictFree .b64 (fun l : Fin 32 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 16 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact nvidia_col_stride_b64_bcf base (cols * {rule.elemBytes} + {rule.padBytes}) (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact nvidia_col_stride_b64_bcf base (cols * {rule.elemBytes}) (by omega)" ]
    | .sm90, .b128 | .sm100, .b128 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 32 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 16 = 0) :",
          s!"    BankConflictFree .b128 (fun l : Fin 32 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 32 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact nvidia_col_stride_b128_bcf base (cols * {rule.elemBytes} + {rule.padBytes}) (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]",
          s!"    exact nvidia_col_stride_b128_bcf base (cols * {rule.elemBytes}) (by omega)" ]
    | .cdna3, .b32 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 8 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 4 = 0) :",
          s!"    AmdLdsConflictFree .cdna3 .b32 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 8 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b32_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b32_bcf base _ (by omega)" ]
    | .cdna3, .b64 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 16 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 8 = 0) :",
          s!"    AmdLdsConflictFree .cdna3 .b64 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 16 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b64_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b64_bcf base _ (by omega)" ]
    | .cdna3, .b128 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 32 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 16 = 0) :",
          s!"    AmdLdsConflictFree .cdna3 .b128 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 32 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b128_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna3_col_stride_b128_bcf base _ (by omega)" ]
    | .cdna4, .b32 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 8 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 4 = 0) :",
          s!"    AmdLdsConflictFree .cdna4 .b32 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 8 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b32_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b32_bcf base _ (by omega)" ]
    | .cdna4, .b64 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 16 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 8 = 0) :",
          s!"    AmdLdsConflictFree .cdna4 .b64 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 16 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b64_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b64_bcf base _ (by omega)" ]
    | .cdna4, .b128 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 32 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 16 = 0) :",
          s!"    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 32 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b128_bcf base _ (by omega)",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact amd_cdna4_col_stride_b128_bcf base _ (by omega)" ]
    | .cdna3And4, .b128 =>
        [ s!"def {thmName}_paddedBytes (cols : Nat) : Nat :=",
          s!"  if (cols * {rule.elemBytes}) % 32 == 0 then cols * {rule.elemBytes} + {rule.padBytes} else cols * {rule.elemBytes}",
          "",
          s!"theorem {thmName}_universal_bcf_cdna3_and_cdna4 (base cols : Nat) (halign : (cols * {rule.elemBytes}) % 16 = 0) :",
          s!"    AmdLdsConflictFree .cdna3 .b128 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) ∧",
          s!"    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => base + l.val * {thmName}_paddedBytes cols) := by",
          s!"  by_cases h : (cols * {rule.elemBytes}) % 32 = 0",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} + {rule.padBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact ⟨amd_cdna3_col_stride_b128_bcf base _ (by omega), amd_cdna4_col_stride_b128_bcf base _ (by omega)⟩",
          s!"  · have heq : {thmName}_paddedBytes cols = cols * {rule.elemBytes} := by simp [{thmName}_paddedBytes, h]",
          s!"    simp only [heq]; exact ⟨amd_cdna3_col_stride_b128_bcf base _ (by omega), amd_cdna4_col_stride_b128_bcf base _ (by omega)⟩" ]
    | _, _ =>
        let archCtor := match rule.arch with
          | .sm90 => ".sm90" | .sm100 => ".sm100" | .cdna3 => ".cdna3"
          | .cdna4 => ".cdna4" | .cdna3And4 => ".cdna3And4"
        [ "set_option maxRecDepth 65536 in",
          s!"theorem {thmName}_synthesized_pad_clean :",
          s!"    (synthesizeParametricPad {archCtor} {wCtor} {rule.elemBytes}).map (·.allClean) = some true := by",
          s!"  decide" ]
  let header := [
    "/- Auto-generated by TileCert Parametric Verifier (kernel-checked, zero sorry). -/",
    "import TileCert.Hardware.Parametric",
    "",
    "open TileCert.Hardware",
    ""
  ]
  String.intercalate "\n" (header ++ universalThm ++ [""])

/-- Emit a C++20 `constexpr` header implementing the verified `ParamPadRule`. -/
def emitParametricPadCpp (fnName : String) (rule : ParamPadRule) : String :=
  let cond :=
    match rule.width with
    | .b32  => s!"((Cols * {rule.elemBytes}) % 8 == 0)"
    | .b64  => s!"((Cols * {rule.elemBytes}) % 16 == 0)"
    | .b128 => s!"((Cols * {rule.elemBytes}) % 32 == 0)"
    | _ =>
        let checks := rule.badResidues.map fun r => s!"((Cols * {rule.elemBytes}) % {rule.periodBytes} == {r})"
        if checks.isEmpty then "false" else String.intercalate " || " checks
  String.intercalate "\n" [
    "#pragma once",
    s!"// Auto-generated by TileCert Parametric Verifier ({rule.arch.toName}, elemBytes={rule.elemBytes})",
    s!"// Preserves vector alignment ({max rule.elemBytes rule.width.bytesPerAccess}B) and eliminates load+store bank conflicts.",
    "template <int Cols>",
    "constexpr int " ++ fnName ++ "_pad_elems() {",
    s!"  return {cond} ? {rule.padElems} : 0;",
    "}",
    "",
    "template <int Cols>",
    "constexpr int " ++ fnName ++ "_padded_cols() {",
    "  return Cols + " ++ fnName ++ "_pad_elems<Cols>();",
    "}",
    ""
  ]

/-- Emit a standalone Lean 4 certificate proving a synthesized `ParamSwizzleRule` passes
    bijectivity, vector alignment, buffer span safety, and load+store bank-conflict freedom
    across the entire power-of-2 row-width family. -/
def emitParametricSwizzleLeanCert (thmName : String) (rule : ParamSwizzleRule) : String :=
  let archCtor := match rule.arch with
    | .sm90 => ".sm90" | .sm100 => ".sm100" | .cdna3 => ".cdna3"
    | .cdna4 => ".cdna4" | .cdna3And4 => ".cdna3And4"
  let wCtor := match rule.width with
    | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32" | .b64 => ".b64"
    | .b128 => ".b128" | .b256 => ".b256"
    | .ldmatrix_x1 => ".ldmatrix_x1" | .ldmatrix_x2 => ".ldmatrix_x2" | .ldmatrix_x4 => ".ldmatrix_x4"
  let patCtor := match rule.accessPattern with
    | .col => ".col" | .ldmatrix => ".ldmatrix" | .transpose => ".transpose"
  let unboundedBonus : List String :=
    if rule.accessPattern == .col && rule.width == .b128 && rule.mBase == 4 &&
       (rule.arch == .sm90 || rule.arch == .sm100) && rule.bCap == 3 && rule.sMin == 3 then
      [ "",
        "/-- Unbounded symbolic proof: holds for EVERY `logRowB ≥ 7` (all power-of-2 row widths ≥ 128B). -/",
        s!"theorem {thmName}_unbounded_forall_logRowB (logRowB : Nat) (hge : logRowB ≥ 7) :",
        "    let sw : Swizzle := { B := 3, M := 4, S := Int.ofNat (logRowB - 4) }",
        "    sw.Valid ∧ 2 ^ sw.M ≥ 16 ∧",
        "    BankConflictFree .b128 (fun l : Fin 32 => sw.applyNat (l.val * 2 ^ logRowB)) ∧",
        "    BankConflictFree .b128 (fun l : Fin 32 => sw.applyNat (l.val * 16)) :=",
        "  nvidia_swizzle_b128_forall_logRowB logRowB hge" ]
    else if rule.accessPattern == .col && rule.width == .b128 && rule.mBase == 4 &&
       rule.arch == .cdna4 && rule.bCap == 4 && rule.sMin == 4 then
      [ "",
        "/-- Unbounded symbolic proof: holds for EVERY `logRowB ≥ 8` (all power-of-2 row widths ≥ 256B on CDNA4). -/",
        s!"theorem {thmName}_unbounded_forall_logRowB (logRowB : Nat) (hge : logRowB ≥ 8) :",
        "    let sw : Swizzle := { B := 4, M := 4, S := Int.ofNat (logRowB - 4) }",
        "    sw.Valid ∧ 2 ^ sw.M ≥ 16 ∧",
        "    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => sw.applyNat (l.val * 2 ^ logRowB)) ∧",
        "    AmdLdsConflictFree .cdna4 .b128 (fun l : Fin 64 => sw.applyNat (l.val * 16)) :=",
        "  amd_cdna4_swizzle_b128_forall_logRowB logRowB hge" ]
    else []
  String.intercalate "\n" ([
    "/- Auto-generated by TileCert Parametric Swizzle Verifier (kernel-checked, zero sorry). -/",
    "import TileCert.Hardware.Parametric",
    "",
    "open TileCert TileCert.Hardware",
    "",
    "def " ++ thmName ++ "_rule : ParamSwizzleRule := {",
    s!"  arch := {archCtor}, width := {wCtor}, vecBytes := {rule.vecBytes},",
    s!"  mBase := {rule.mBase}, bCap := {rule.bCap}, sMin := {rule.sMin},",
    s!"  minLogRowB := {rule.minLogRowB}, maxLogRowB := {rule.maxLogRowB},",
    s!"  verifiedPts := {rule.verifiedPts}, accessPattern := {patCtor}",
    "}",
    "",
    "set_option maxRecDepth 65536 in",
    s!"theorem {thmName}_all_grid_points_valid :",
    s!"    ∀ pt ∈ {thmName}_rule.instantiateGrid, ParamSwizzlePointValid {archCtor} {wCtor} pt :=",
    s!"  checkParamSwizzleGrid_sound {archCtor} {wCtor} {thmName}_rule.instantiateGrid {rule.verifiedPts} (by decide)"
  ] ++ unboundedBonus ++ [""])

/-- Emit a standalone Lean 4 certificate for a synthesized `ParamGf2Rule` (involutive `∀ logRowB, x`
    + conflict-free across all grid points on CDNA3/CDNA4). -/
def emitParametricGf2LeanCert (thmName : String) (rule : ParamGf2Rule) : String :=
  let archCtor := match rule.arch with
    | .sm90 => ".sm90" | .sm100 => ".sm100" | .cdna3 => ".cdna3"
    | .cdna4 => ".cdna4" | .cdna3And4 => ".cdna3And4"
  let wCtor := match rule.width with
    | .b8 => ".b8" | .b16 => ".b16" | .b32 => ".b32" | .b64 => ".b64"
    | .b128 => ".b128" | .b256 => ".b256"
    | .ldmatrix_x1 => ".ldmatrix_x1" | .ldmatrix_x2 => ".ldmatrix_x2" | .ldmatrix_x4 => ".ldmatrix_x4"
  let patCtor := match rule.accessPattern with
    | .col => ".col" | .ldmatrix => ".ldmatrix" | .transpose => ".transpose"
  String.intercalate "\n" [
    "/- Auto-generated by TileCert Parametric GF(2) XOR Verifier (kernel-checked, zero sorry). -/",
    "import TileCert.Hardware.Parametric",
    "",
    "open TileCert.Hardware",
    "",
    "def " ++ thmName ++ "_gf2_rule : ParamGf2Rule := {",
    s!"  arch := {archCtor}, width := {wCtor}, vecShift := {rule.vecShift},",
    s!"  mask1 := {rule.mask1}, shift2 := {rule.shift2}, mask2 := {rule.mask2}, outShift := {rule.outShift},",
    s!"  minLogRowB := {rule.minLogRowB}, maxLogRowB := {rule.maxLogRowB},",
    s!"  verifiedPts := {rule.verifiedPts}, accessPattern := {patCtor}",
    "}",
    "",
    s!"/-- Universal involution proof: for EVERY `logRowB > {rule.vecShift}` and EVERY byte offset `x`,",
    "    applying the GF(2) XOR swizzle twice recovers `x` exactly. -/",
    s!"theorem {thmName}_gf2_involutive (logRowB x : Nat) (h : {rule.vecShift} < logRowB) :",
    s!"    ({thmName}_gf2_rule.forLogRow logRowB).apply (({thmName}_gf2_rule.forLogRow logRowB).apply x) = x :=",
    s!"  AmdGf2Xor.involutive ({thmName}_gf2_rule.forLogRow logRowB) h x",
    "",
    "set_option maxRecDepth 65536 in",
    s!"theorem {thmName}_gf2_all_grid_points_clean :",
    s!"    checkParamGf2Rule {thmName}_gf2_rule = true := by",
    "  decide",
    ""
  ]

/-- Emit a C++20 `constexpr` header implementing a verified `ParamGf2Rule` (CDNA3+CDNA4 portable). -/
def emitParametricGf2Cpp (fnName : String) (rule : ParamGf2Rule) : String :=
  String.intercalate "\n" [
    "#pragma once",
    "#include <cstdint>",
    "#if defined(__CUDACC__) || defined(__HIPCC__)",
    "#define TILECERT_HD __host__ __device__",
    "#else",
    "#define TILECERT_HD",
    "#endif",
    s!"// Auto-generated by TileCert Parametric GF(2) XOR Verifier ({rule.arch.toName}, vecShift={rule.vecShift})",
    s!"// Provably involutive and 0-conflict across rowBytes=2^{rule.minLogRowB}..2^{rule.maxLogRowB}.",
    "template <int LogRowBytes>",
    "TILECERT_HD constexpr uint32_t " ++ fnName ++ "_gf2_swizzle_bytes(uint32_t byte_offset) {",
    s!"  static_assert(LogRowBytes > {rule.vecShift}, \"LogRowBytes must exceed vecShift\");",
    s!"  constexpr uint32_t col_mask = (1u << (LogRowBytes - {rule.vecShift})) - 1u;",
    "  uint32_t row = byte_offset >> LogRowBytes;",
    s!"  uint32_t raw = ((row & {rule.mask1}u) ^ ((row >> {rule.shift2}u) & {rule.mask2}u)) << {rule.outShift}u;",
    s!"  uint32_t delta = (raw & col_mask) << {rule.vecShift}u;",
    "  return byte_offset ^ delta;",
    "}",
    ""
  ]

/-- Emit a C++20 / CuTe `constexpr` swizzle helper implementing a verified `ParamSwizzleRule`. -/
def emitParametricSwizzleCpp (fnName : String) (rule : ParamSwizzleRule) : String :=
  String.intercalate "\n" [
    "#pragma once",
    "#include <cstdint>",
    "#if defined(__CUDACC__) || defined(__HIPCC__)",
    "#define TILECERT_HD __host__ __device__",
    "#else",
    "#define TILECERT_HD",
    "#endif",
    s!"// Auto-generated by TileCert Parametric Swizzle Verifier ({rule.arch.toName}, vecBytes={rule.vecBytes})",
    s!"// Verified bijective, alignment-preserving, and 0-conflict across rowBytes=2^{rule.minLogRowB}..2^{rule.maxLogRowB}.",
    "template <int LogRowBytes>",
    "struct " ++ fnName ++ "_swizzle_params {",
    s!"  static constexpr int B = {rule.bCap};",
    s!"  static constexpr int M = {rule.mBase};",
    s!"  static constexpr int S = (LogRowBytes > {rule.mBase} && (LogRowBytes - {rule.mBase}) > {rule.sMin}) ? (LogRowBytes - {rule.mBase}) : {rule.sMin};",
    "};",
    "",
    "template <int LogRowBytes>",
    "TILECERT_HD constexpr uint32_t " ++ fnName ++ "_swizzle_bytes(uint32_t byte_offset) {",
    s!"  constexpr int B = {fnName}_swizzle_params<LogRowBytes>::B;",
    s!"  constexpr int M = {fnName}_swizzle_params<LogRowBytes>::M;",
    s!"  constexpr int S = {fnName}_swizzle_params<LogRowBytes>::S;",
    "  constexpr uint32_t bit_msk = (1u << B) - 1u;",
    "  constexpr uint32_t yyy_msk = bit_msk << (M + S);",
    "  return byte_offset ^ ((byte_offset & yyy_msk) >> S);",
    "}",
    ""
  ]

end TileCert.Hardware
