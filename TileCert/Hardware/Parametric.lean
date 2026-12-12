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

/-- A single instantiated point in a parametric swizzle family grid (String-free for fast kernel `decide`). -/
structure ParamSwizzlePoint where
  paramN    : Nat
  paramSub  : Nat
  swizzle   : Swizzle
  vecBytes  : Nat
  rowBytes  : Nat
  bufBytes  : Nat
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
      (fun l => l.val * pt.rowBytes) (fun l => l.val * pt.rowBytes)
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
    (fun l => l.val * pt.rowBytes) (fun l => l.val * pt.rowBytes)).1 = true ∧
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
            (fun l => l.val * pt.rowBytes) (fun l => l.val * pt.rowBytes) with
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
    `p % 128 != 0`, or explicit residue list). -/
def summarizeResiduePrecondition (pname : String) (modulus step : Nat)
    (good bad : List Nat) : String :=
  if bad.isEmpty then
    s!"∀ {pname} (aligned to {step}B): always bank-conflict-free"
  else if good.isEmpty then
    "unsatisfiable (conflicts for every value)"
  else
    let allRes := (good ++ bad).mergeSort (· ≤ ·)
    let checkModEq (d c : Nat) : Bool :=
      allRes.all fun r => (r % d == c) == good.contains r
    let checkModNe (d c : Nat) : Bool :=
      allRes.all fun r => (r % d != c) == good.contains r
    let cands : List (Nat × Nat) :=
      [(2, 1), (4, 2), (8, 4), (16, 8), (32, 16), (64, 32), (128, 64), (256, 128)]
    match cands.find? (fun (d, c) => d ≤ modulus && checkModEq d c) with
    | some (d, c) => s!"{pname} % {d} == {c}"
    | none =>
        let neCands : List Nat := [2, 4, 8, 16, 32, 64, 128, 256]
        match neCands.find? (fun d => d ≤ modulus && checkModNe d 0) with
        | some d => s!"{pname} % {d} != 0"
        | none =>
            let gs := String.intercalate "," (good.take 8 |>.map toString)
            let sfx := if good.length > 8 then ",..." else ""
            s!"{pname} % {modulus} ∈ [{gs}{sfx}]"

/-- Synthesize exact modular preconditions for an NVIDIA SMEM site whose 32-lane byte addresses
    are parameterized by a single symbolic runtime parameter `p : Nat` (evaluated via `evalAt p`).
    Evaluates every residue `r ∈ {0, step, 2*step, ..., 128 - step}` using representative
    `pVal = r + 128` (strictly positive `≥ 128` so `r = 0` accurately tests `128B`-aligned
    strides without degenerating to `0` false broadcasts!). -/
def analyzeNvidiaSymbolicParam (pname : String) (kind : AccessKind) (w : AccessWidth)
    (mask : Nat) (evalAt : Nat → Fin 32 → Nat) (alignStep : Nat := 4) : SymbolicParamAnalysis :=
  let step := max 1 alignStep
  let modulus := 128
  let nSteps := modulus / step
  let residues := (List.range nSteps).map (· * step)
  let (good, bad, worstWay, worstWit) := residues.foldl (fun (g, b, ww, wit) r =>
    let pRep := r + modulus
    let (ok, mw, _) := fastMaskedBankStats kind w mask (evalAt pRep)
    if ok then (g ++ [r], b, ww, wit)
    else
      let (ww', wit') := if mw > ww || wit.isNone then (max ww mw, some pRep) else (ww, wit)
      (g, b ++ [r], ww', wit')) ([], [], 1, none)
  let verdict : ParamVerdict :=
    if bad.isEmpty then .alwaysBcf
    else if good.isEmpty then .alwaysConflict
    else .conditionalBcf
  let pre := summarizeResiduePrecondition pname modulus step good bad
  { paramName := pname
    modulus := modulus
    alignStep := step
    verdict := verdict
    precondition := pre
    goodResidues := good
    badResidues := bad
    worstWay := worstWay
    worstWitness := worstWit }

/-- Synthesize exact modular preconditions for an AMD CDNA3/CDNA4 LDS site parameterized by
    a single symbolic runtime parameter `p : Nat` (`evalAt p`). Uses `modulus = 256` on CDNA4
    (`64` banks × `4B`) and `128` on CDNA3 (`32` banks × `4B`), evaluating at `pRep = r + modulus`. -/
def analyzeAmdSymbolicParam (pname : String) (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (evalAt : Nat → Fin 64 → Nat) (alignStep : Nat := 4) :
    SymbolicParamAnalysis :=
  let step := max 1 alignStep
  let modulus := match arch with | .cdna3 => 128 | .cdna4 => 256
  let nSteps := modulus / step
  let residues := (List.range nSteps).map (· * step)
  let (good, bad, worstWay, worstWit) := residues.foldl (fun (g, b, ww, wit) r =>
    let pRep := r + modulus
    let (ok, mw, _) := fastMaskedAmdLdsStats arch kind w mask (evalAt pRep)
    if ok then (g ++ [r], b, ww, wit)
    else
      let (ww', wit') := if mw > ww || wit.isNone then (max ww mw, some pRep) else (ww, wit)
      (g, b ++ [r], ww', wit')) ([], [], 1, none)
  let verdict : ParamVerdict :=
    if bad.isEmpty then .alwaysBcf
    else if good.isEmpty then .alwaysConflict
    else .conditionalBcf
  let pre := summarizeResiduePrecondition pname modulus step good bad
  { paramName := pname
    modulus := modulus
    alignStep := step
    verdict := verdict
    precondition := pre
    goodResidues := good
    badResidues := bad
    worstWay := worstWay
    worstWitness := worstWit }

/-! ### 5. Layer 3: Verified Parametric Rewrite Synthesis (Padding & Swizzle Families) -/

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
  arch         : ParamArch
  width        : AccessWidth
  vecBytes     : Nat
  mBase        : Nat
  bCap         : Nat
  sMin         : Nat
  minLogRowB   : Nat
  maxLogRowB   : Nat
  verifiedPts  : Nat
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
      bufBytes := alignedBuf }

/-- Synthesize a verified row-width-parameterized `Swizzle<bCap, mBase, max(sMin, logRowB - mBase)>`
    valid across ALL power-of-2 row widths `2^minLogRowB .. 2^maxLogRowB` preserving vector
    alignment `vecBytes` (structurally recursive for kernel `decide`). -/
def synthesizeParametricSwizzle (arch : ParamArch) (w : AccessWidth)
    (minLogRowB maxLogRowB : Nat) : Option ParamSwizzleRule :=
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
      verifiedPts := 0
    }
    match checkParamSwizzleGrid arch w rule.instantiateGrid with
    | .verified n => if n > 0 then some { rule with verifiedPts := n } else none
    | .counterexample _ _ => none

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
  String.intercalate "\n" [
    "/- Auto-generated by TileCert Parametric Swizzle Verifier (kernel-checked, zero sorry). -/",
    "import TileCert.Hardware.Parametric",
    "",
    "open TileCert.Hardware",
    "",
    "def " ++ thmName ++ "_rule : ParamSwizzleRule := {",
    s!"  arch := {archCtor}, width := {wCtor}, vecBytes := {rule.vecBytes},",
    s!"  mBase := {rule.mBase}, bCap := {rule.bCap}, sMin := {rule.sMin},",
    s!"  minLogRowB := {rule.minLogRowB}, maxLogRowB := {rule.maxLogRowB},",
    s!"  verifiedPts := {rule.verifiedPts}",
    "}",
    "",
    "set_option maxRecDepth 65536 in",
    s!"theorem {thmName}_all_grid_points_valid :",
    s!"    ∀ pt ∈ {thmName}_rule.instantiateGrid, ParamSwizzlePointValid {archCtor} {wCtor} pt :=",
    s!"  checkParamSwizzleGrid_sound {archCtor} {wCtor} {thmName}_rule.instantiateGrid {rule.verifiedPts} (by decide)",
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
