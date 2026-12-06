/-
  TileCert.Hardware.AmdLdsModel
  =============================
  Hardware-faithful AMD CDNA3 (`gfx942` / MI300X) and CDNA4 (`gfx950` / MI350X)
  Local Data Share (LDS) bank-conflict model and 64-byte global cache-line coalescing model.

  Models:
  - 64-lane wavefronts (`Fin 64`), 4-byte (32-bit dword) bank interleaving.
  - CDNA3 (`gfx942` / MI300X): 32 physical LDS banks (128B cycle, 64 KiB LDS/CU):
      * `b8`/`b16`/`b32`: 2 phases × 32 lanes × 1 bank/lane
      * `b64`:            4 phases × 16 lanes × 2 banks/lane
      * `b96`:            8 phases ×  8 lanes × 3 banks/lane
      * `b128`:           8 phases ×  8 lanes × 4 banks/lane
  - CDNA4 (`gfx950` / MI350X): 64 physical LDS banks (256B cycle, 160 KiB LDS/CU):
      * `b8`/`b16`/`b32`: 1 phase  × 64 lanes × 1 bank/lane
      * `b64`:            2 phases × 32 lanes × 2 banks/lane
      * `b96`:            4 phases × 16 lanes × 3 banks/lane
      * `b128`:           4 phases × 16 lanes × 4 banks/lane
  - Silicon-validated MI300X (`gfx942` `rocprofv3`) LDS bank-conflict semantics:
      * Hardware bank-conflict stalls (`SQ_LDS_BANK_CONFLICT`): distinct 32-bit dwords hitting the
        same bank conflict for BOTH loads (`ds_read_*`) and stores (`ds_write_*`); same-dword
        writes coalesce in 1 cycle (`SQ_LDS_BANK_CONFLICT = 0`).
      * Intra-wavefront write-write collisions (`MaskedAmdLdsWriteCollisionFree`) and strict
        no-broadcast bank-injection (`MaskedAmdLdsStrictStoreFree`) are modeled separately from
        hardware bank-conflict stalls, with a mechanized exact decomposition theorem.
  - 64-byte global L1/L2 cache-line coalescing across 64-lane wavefronts.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Hardware.BankModel

namespace TileCert.Hardware

/-- Target AMD CDNA GPU architecture generation. -/
inductive AmdGpuArch where
  | cdna3  -- `gfx942` (MI300X / MI325X): 32 LDS banks × 4B, 64 KiB LDS/CU
  | cdna4  -- `gfx950` (MI350X / MI355X): 64 LDS banks × 4B, 160 KiB LDS/CU
  deriving Repr, BEq, DecidableEq

namespace AmdGpuArch

/-- Number of physical 32-bit LDS banks per Compute Unit. -/
def numBanks : AmdGpuArch → Nat
  | .cdna3 => 32
  | .cdna4 => 64

/-- One full LDS bank cycle in bytes (`numBanks * 4`). -/
def bankCycleBytes (arch : AmdGpuArch) : Nat :=
  arch.numBanks * 4

/-- Maximum Local Data Share (LDS) capacity per Compute Unit in bytes. -/
def maxLdsBytes : AmdGpuArch → Nat
  | .cdna3 => 64 * 1024
  | .cdna4 => 160 * 1024

theorem numBanks_pos (arch : AmdGpuArch) : 0 < arch.numBanks := by
  cases arch <;> decide

end AmdGpuArch

/-- AMD LDS instruction access width (`ds_read_*` / `ds_write_*`). -/
inductive AmdLdsWidth where
  | b8
  | b16
  | b32
  | b64
  | b96
  | b128
  deriving Repr, BEq, DecidableEq

namespace AmdLdsWidth

/-- Number of sub-wavefront LDS transaction phases for one 64-lane wavefront instruction. -/
def numPhases (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => match arch with | .cdna3 => 2 | .cdna4 => 1
  | .b64              => match arch with | .cdna3 => 4 | .cdna4 => 2
  | .b96 | .b128      => match arch with | .cdna3 => 8 | .cdna4 => 4

/-- Number of wavefront lanes participating simultaneously in each LDS transaction phase. -/
def lanesPerPhase (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => match arch with | .cdna3 => 32 | .cdna4 => 64
  | .b64              => match arch with | .cdna3 => 16 | .cdna4 => 32
  | .b96 | .b128      => match arch with | .cdna3 =>  8 | .cdna4 => 16

/-- Number of consecutive 32-bit dwords (banks) touched per lane per phase. -/
def wordsPerLane : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => 1
  | .b64              => 2
  | .b96              => 3
  | .b128             => 4

/-- Access size in bytes per lane. -/
def bytesPerAccess : AmdLdsWidth → Nat
  | .b8   => 1
  | .b16  => 2
  | .b32  => 4
  | .b64  => 8
  | .b96  => 12
  | .b128 => 16

theorem phases_mul_lanes_eq_64 (arch : AmdGpuArch) (w : AmdLdsWidth) :
    w.numPhases arch * w.lanesPerPhase arch = 64 := by
  cases arch <;> cases w <;> decide

/-- Map `(phase, slot-in-phase)` to its 64-lane wavefront index `∈ Fin 64`. -/
def phaseLane (arch : AmdGpuArch) (w : AmdLdsWidth)
    (p : Fin (w.numPhases arch)) (k : Fin (w.lanesPerPhase arch)) : Fin 64 :=
  ⟨p.val * w.lanesPerPhase arch + k.val, by
    have h1 : p.val + 1 ≤ w.numPhases arch := p.isLt
    have h2 : p.val * w.lanesPerPhase arch + w.lanesPerPhase arch ≤
        w.numPhases arch * w.lanesPerPhase arch := by
      simpa [Nat.add_mul, Nat.one_mul] using Nat.mul_le_mul_right (w.lanesPerPhase arch) h1
    have h3 : w.numPhases arch * w.lanesPerPhase arch = 64 := phases_mul_lanes_eq_64 arch w
    omega⟩

/-- Effective joint access width governing sub-wavefront phasing for dual-offset
    `ds_read2_*` / `ds_write2_*` (and `st64`) instructions:
    - `ds_read2_b32` / `ds_write2_b32`: 2 × 4B = 8B/lane → `.b64` phasing (`4×16` on CDNA3, `2×32` on CDNA4)
    - `ds_read2_b64` / `ds_write2_b64`: 2 × 8B = 16B/lane → `.b128` phasing (`8×8` on CDNA3, `4×16` on CDNA4) -/
def dualWidth : AmdLdsWidth → AmdLdsWidth
  | .b8 | .b16 | .b32 => .b64
  | .b64 | .b96 | .b128 => .b128

end AmdLdsWidth

/-- 32-bit dword address of the `j`-th word accessed starting at `byteAddr`. -/
@[inline] def amdWordAddr (byteAddr : Nat) (j : Nat) : Nat :=
  byteAddr / 4 + j

/-- LDS bank index (`0..31` on CDNA3, `0..63` on CDNA4). -/
@[inline] def amdBankOf (arch : AmdGpuArch) (byteAddr : Nat) (j : Nat) : Nat :=
  amdWordAddr byteAddr j % arch.numBanks

/-! ### Declarative AMD LDS Bank-Conflict-Free Specifications (`Prop`) -/

/-- Hardware LDS phase bank-conflict freedom (CDNA3/CDNA4 `SQ_LDS_BANK_CONFLICT = 0`):
    same bank implies identical 32-bit dword (applies to both `ds_read_*` broadcast and
    `ds_write_*` same-dword write coalescing, validated on MI300X silicon). -/
def AmdPhaseConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val

def AmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), AmdPhaseConflictFree arch w addr p

/-- Strict phase bank-injection (both bank-conflict-free AND intra-phase write-write
    collision-free): distinct lane/word pairs never map to the same bank. -/
def AmdPhaseStoreConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    k1 = k2 ∧ j1 = j2

def AmdLdsStoreConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), AmdPhaseStoreConflictFree arch w addr p

/-! ### Quantitative Conflict Degree & Fast Executable Checker -/

private def insertUniqueAmd (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x == y then y :: ys else y :: insertUniqueAmd x ys

def amdDistinctWordsInBank (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat)
    (p : Fin (w.numPhases arch)) (b : Nat) : Nat :=
  let rec loopLane (k : Nat) (acc : List Nat) : List Nat :=
    match k with
    | 0 => acc
    | k' + 1 =>
      if hk : k' < w.lanesPerPhase arch then
        let l := w.phaseLane arch p ⟨k', hk⟩
        let a := addr l
        let rec loopWord (j : Nat) (wAcc : List Nat) : List Nat :=
          match j with
          | 0 => wAcc
          | j' + 1 =>
            let wa := amdWordAddr a j'
            let wAcc' := if wa % arch.numBanks == b then insertUniqueAmd wa wAcc else wAcc
            loopWord j' wAcc'
        loopLane k' (loopWord w.wordsPerLane acc)
      else acc
  (loopLane (w.lanesPerPhase arch) []).length

def amdPhaseMaxWay (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat)
    (p : Fin (w.numPhases arch)) : Nat :=
  let rec loopBank (b : Nat) (best : Nat) : Nat :=
    match b with
    | 0 => best
    | b' + 1 => loopBank b' (max best (amdDistinctWordsInBank arch w addr p b'))
  max 1 (loopBank arch.numBanks 0)

def amdLdsMaxWay (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Nat :=
  let rec loopPhase (p : Nat) (best : Nat) : Nat :=
    match p with
    | 0 => best
    | p' + 1 =>
      if hp : p' < w.numPhases arch then
        loopPhase p' (max best (amdPhaseMaxWay arch w addr ⟨p', hp⟩))
      else best
  loopPhase (w.numPhases arch) 1

def amdLdsExcessWavefronts (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Nat :=
  let rec loopPhase (p : Nat) (acc : Nat) : Nat :=
    match p with
    | 0 => acc
    | p' + 1 =>
      if hp : p' < w.numPhases arch then
        loopPhase p' (acc + (amdPhaseMaxWay arch w addr ⟨p', hp⟩ - 1))
      else acc
  loopPhase (w.numPhases arch) 0

def checkAmdPhaseConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Bool :=
  (List.finRange (w.lanesPerPhase arch)).all fun k1 =>
    (List.finRange (w.lanesPerPhase arch)).all fun k2 =>
      (List.finRange w.wordsPerLane).all fun j1 =>
        (List.finRange w.wordsPerLane).all fun j2 =>
          let l1 := w.phaseLane arch p k1
          let l2 := w.phaseLane arch p k2
          !(amdBankOf arch (addr l1) j1.val == amdBankOf arch (addr l2) j2.val) ||
            (amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val)

def checkAmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Bool :=
  (List.finRange (w.numPhases arch)).all fun p => checkAmdPhaseConflictFree arch w addr p

def findFirstAmdLdsConflict (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) : Option BankConflictWitness :=
  (List.finRange (w.numPhases arch)).findSome? fun p =>
    (List.finRange (w.lanesPerPhase arch)).findSome? fun k1 =>
      (List.finRange (w.lanesPerPhase arch)).findSome? fun k2 =>
        (List.finRange w.wordsPerLane).findSome? fun j1 =>
          (List.finRange w.wordsPerLane).findSome? fun j2 =>
            let l1 := w.phaseLane arch p k1
            let l2 := w.phaseLane arch p k2
            let b1 := amdBankOf arch (addr l1) j1.val
            let b2 := amdBankOf arch (addr l2) j2.val
            let w1 := amdWordAddr (addr l1) j1.val
            let w2 := amdWordAddr (addr l2) j2.val
            if b1 == b2 && !(w1 == w2) then
              some {
                phase := p.val, lane1 := l1.val, lane2 := l2.val,
                wordOff1 := j1.val, wordOff2 := j2.val, bank := b1,
                byteAddr1 := addr l1, byteAddr2 := addr l2,
                wordAddr1 := w1, wordAddr2 := w2,
                phaseWay := amdPhaseMaxWay arch w addr p
              }
            else none

/-! ### Mechanized Soundness, Completeness & Modular Lifting Theorems -/

theorem checkAmdPhaseConflictFree_eq_true_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) :
    checkAmdPhaseConflictFree arch w addr p = true ↔ AmdPhaseConflictFree arch w addr p := by
  unfold checkAmdPhaseConflictFree AmdPhaseConflictFree
  simp only [List.all_eq_true, List.mem_finRange, forall_const, Bool.or_eq_true,
             Bool.not_eq_true', beq_eq_false_iff_ne, beq_iff_eq]
  constructor
  · intro h k1 k2 j1 j2 hbank
    rcases h k1 k2 j1 j2 with hne | heq
    · exact absurd hbank hne
    · exact heq
  · intro h k1 k2 j1 j2
    by_cases hbank : amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
        amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val
    · exact Or.inr (h k1 k2 j1 j2 hbank)
    · exact Or.inl hbank

theorem checkAmdLdsConflictFree_eq_true_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    checkAmdLdsConflictFree arch w addr = true ↔ AmdLdsConflictFree arch w addr := by
  unfold checkAmdLdsConflictFree AmdLdsConflictFree
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h p; exact (checkAmdPhaseConflictFree_eq_true_iff arch w addr p).mp (h p)
  · intro h p; exact (checkAmdPhaseConflictFree_eq_true_iff arch w addr p).mpr (h p)

instance instDecidableAmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) : Decidable (AmdLdsConflictFree arch w addr) :=
  decidable_of_iff (checkAmdLdsConflictFree arch w addr = true)
    (checkAmdLdsConflictFree_eq_true_iff arch w addr)

theorem findFirstAmdLdsConflict_none_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    findFirstAmdLdsConflict arch w addr = none ↔ AmdLdsConflictFree arch w addr := by
  unfold findFirstAmdLdsConflict AmdLdsConflictFree AmdPhaseConflictFree
  simp only [List.findSome?_eq_none_iff, List.mem_finRange, forall_const]
  constructor
  · intro h p k1 k2 j1 j2 hbank
    have hnone := h p k1 k2 j1 j2
    by_cases hweq : amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
        amdWordAddr (addr (w.phaseLane arch p k2)) j2.val
    · exact hweq
    · simp [hbank, hweq] at hnone
  · intro h p k1 k2 j1 j2
    by_cases hbank : amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
        amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val
    · have hweq := h p k1 k2 j1 j2 hbank
      simp [hbank, hweq]
    · simp [hbank]

/-- **Modular Bank-Cycle Lifting Theorem for AMD CDNA3/CDNA4:**
    Adding any symbolic outer base offset aligned to `arch.bankCycleBytes` (128B on CDNA3,
    256B on CDNA4) preserves exact LDS bank-conflict freedom. -/
theorem amdLdsConflictFree_add_aligned (arch : AmdGpuArch) (w : AmdLdsWidth)
    (base : Nat) (addr : Fin 64 → Nat)
    (halign : base % arch.bankCycleBytes = 0) :
    AmdLdsConflictFree arch w (fun l => base + addr l) ↔ AmdLdsConflictFree arch w addr := by
  have hbase4 : base % 4 = 0 := by
    cases arch <;> simp only [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks] at halign <;> omega
  have hdiv_mod : (base / 4) % arch.numBanks = 0 := by
    cases arch <;> simp only [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks] at halign ⊢ <;> omega
  have hwa : ∀ a j, amdWordAddr (base + a) j = base / 4 + amdWordAddr a j := by
    intro a j; unfold amdWordAddr; omega
  have hbk : ∀ a j, amdBankOf arch (base + a) j = amdBankOf arch a j := by
    intro a j; unfold amdBankOf
    rw [hwa, Nat.add_mod, hdiv_mod, Nat.zero_add, Nat.mod_mod]
  unfold AmdLdsConflictFree AmdPhaseConflictFree
  constructor
  · intro h p k1 k2 j1 j2 hbank
    have h1 := h p k1 k2 j1 j2 (by rw [hbk, hbk]; exact hbank)
    rw [hwa, hwa] at h1
    omega
  · intro h p k1 k2 j1 j2 hbank
    rw [hbk, hbk] at hbank
    have h1 := h p k1 k2 j1 j2 hbank
    rw [hwa, hwa, h1]

/-- **CDNA3 vs. CDNA4 Architecture Separation Theorem:**
    A 2-dword (8B) strided `ds_read_b32` (`addr l = l * 8`) has 2-way bank conflicts on
    32-bank CDNA3 (`gfx942`), because lanes `0` and `16` both hit bank `0` (bytes `0` and `128`),
    yet is 100% conflict-free on 64-bank CDNA4 (`gfx950`) across the lower 32 lanes (and 2-way
    only at lane 32 = byte 256); while contiguous `ds_read_b128` (`addr l = l * 16`) is
    conflict-free on BOTH `cdna3` (8 lanes × 4 banks = 32 banks) and `cdna4` (16 lanes × 4 banks = 64 banks)! -/
theorem amd_cdna3_vs_cdna4_separation :
    AmdLdsConflictFree .cdna3 .b128 (fun l => l.val * 16) ∧
    AmdLdsConflictFree .cdna4 .b128 (fun l => l.val * 16) ∧
    (¬ AmdLdsConflictFree .cdna3 .b32 (fun l => (l.val % 32) * 8)) ∧
    AmdLdsConflictFree .cdna4 .b32 (fun l => (l.val % 32) * 8) := by
  decide

/-! ### AMD 64-Byte Global Cache-Line Coalescing Model (`Fin 64`) -/

/-- AMD GCN/CDNA global L1/L2 cache-line size in bytes. -/
abbrev amdCacheLineBytes : Nat := 64

/-- List of distinct 64-byte global cache lines touched by a 64-lane wavefront.
    For each lane `[a, a + bytesPerLane)`, enumerates cache lines `s0 = a / 64` through
    `s1 = (a + bytesPerLane - 1) / 64`. -/
def amdTouchedCacheLines (bytesPerLane : Nat) (addr : Fin 64 → Nat) : List Nat :=
  if bytesPerLane == 0 then []
  else
    let rec loopLane (k : Nat) (acc : List Nat) : List Nat :=
      match k with
      | 0 => acc
      | k' + 1 =>
        if hk : k' < 64 then
          let a := addr ⟨k', hk⟩
          let s0 := a / amdCacheLineBytes
          let s1 := (a + bytesPerLane - 1) / amdCacheLineBytes
          let span := s1 - s0 + 1
          let rec loopLine (i : Nat) (lAcc : List Nat) : List Nat :=
            match i with
            | 0 => lAcc
            | i' + 1 => loopLine i' (insertUniqueAmd (s0 + i') lAcc)
          loopLane k' (loopLine span acc)
        else acc
    loopLane 64 []

/-- Exact count of distinct 64-byte global cache lines touched by a 64-lane wavefront. -/
def amdDistinctCacheLines64 (bytesPerLane : Nat) (addr : Fin 64 → Nat) : Nat :=
  (amdTouchedCacheLines bytesPerLane addr).length

/-- Optimal lower bound on 64B cache lines for a contiguous 64-lane access of `bytesPerLane`. -/
def amdOptimalCacheLines64 (bytesPerLane : Nat) : Nat :=
  (64 * bytesPerLane + amdCacheLineBytes - 1) / amdCacheLineBytes

/-- Declarative coalescing predicate: wavefront touches at most `maxLines` 64-byte cache lines. -/
def AmdCoalesced64 (bytesPerLane maxLines : Nat) (addr : Fin 64 → Nat) : Prop :=
  amdDistinctCacheLines64 bytesPerLane addr ≤ maxLines

instance instDecidableAmdCoalesced64 (bytesPerLane maxLines : Nat) (addr : Fin 64 → Nat) :
    Decidable (AmdCoalesced64 bytesPerLane maxLines addr) :=
  inferInstanceAs (Decidable (amdDistinctCacheLines64 bytesPerLane addr ≤ maxLines))

/-- Contiguous 64-lane `global_load_dword` (`4B`) touches exactly `4` 64B cache lines;
    contiguous `global_load_dwordx4` (`16B`) touches exactly `16` 64B cache lines;
    stride-2 `dword` (`addr l = l * 8`) doubles traffic to `8` cache lines. -/
theorem amd_coalesce64_benchmarks :
    amdDistinctCacheLines64 4 (fun l => l.val * 4) = 4 ∧
    amdDistinctCacheLines64 16 (fun l => l.val * 16) = 16 ∧
    amdDistinctCacheLines64 4 (fun l => l.val * 8) = 8 := by
  decide

/-- Single-pass `O(lanesPerPhase * wordsPerLane)` runtime evaluator for AMD CDNA3/CDNA4 LDS
    bank conflicts, returning `(isConflictFree, maxWay, excessWavefronts)` with exact parity
    against `checkAmdLdsConflictFree`, `amdLdsMaxWay`, and `amdLdsExcessWavefronts`. -/
def fastAmdLdsStats (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) :
    Bool × Nat × Nat := Id.run do
  let nBanks := arch.numBanks
  let nPhases := w.numPhases arch
  let lpp := w.lanesPerPhase arch
  let wpl := w.wordsPerLane
  let mut maxWay : Nat := 1
  let mut excess : Nat := 0
  for p in [0:nPhases] do
    let mut buckets : Array (List Nat) := Array.replicate nBanks []
    let mut phaseMax : Nat := 1
    let laneBase := p * lpp
    for k in [0:lpp] do
      let lane := laneBase + k
      if h : lane < 64 then
        let a := addr ⟨lane, h⟩
        for j in [0:wpl] do
          let wa := (a + 4 * j) / 4
          let bk := wa % nBanks
          let cur := buckets[bk]!
          let cur' := insertUniqueAmd wa cur
          buckets := buckets.set! bk cur'
          let len := cur'.length
          if len > phaseMax then
            phaseMax := len
    if phaseMax > maxWay then
      maxWay := phaseMax
    excess := excess + (phaseMax - 1)
  return (maxWay == 1, maxWay, excess)

/-! ### Masked / Predicated 64-Lane Wavefront `EXEC` Model (CDNA3 / CDNA4) -/

/-- Full 64-lane active wavefront `EXEC` mask (`0xFFFFFFFFFFFFFFFF`). -/
abbrev fullWaveMask64 : Nat := 2 ^ 64 - 1

/-- Lane `l ∈ Fin 64` is active under 64-bit AMDGPU `EXEC` mask `mask`. -/
@[inline] def laneActive64 (mask : Nat) (l : Fin 64) : Bool :=
  mask.testBit l.val

/-- Predicated CDNA3/CDNA4 LDS hardware bank-conflict freedom under `(arch, kind, w, mask)`:
    - Only active lanes (`laneActive64 mask l = true`) participate.
    - Validated on real AMD MI300X (`gfx942`) silicon (`rocprofv3 --pmc SQ_LDS_BANK_CONFLICT`):
      for BOTH `.load` (`ds_read_*`) and `.store` (`ds_write_*`), same-bank accesses stall iff
      they target distinct 32-bit dwords (`amdWordAddr1 ≠ amdWordAddr2`). Same-dword writes
      coalesce in 1 cycle with `SQ_LDS_BANK_CONFLICT = 0`, while intra-wavefront write-write
      races are modeled separately by `MaskedAmdLdsWriteCollisionFree`. -/
def MaskedAmdPhaseConflictFree (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask (w.phaseLane arch p k1) = true →
    laneActive64 mask (w.phaseLane arch p k2) = true →
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val

/-- Predicated 64-lane AMD LDS hardware bank-conflict freedom across all transaction phases. -/
def MaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseConflictFree arch kind w mask addr p

def checkMaskedAmdPhaseConflictFree (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Bool :=
  (List.finRange (w.lanesPerPhase arch)).all fun k1 =>
    (List.finRange (w.lanesPerPhase arch)).all fun k2 =>
      (List.finRange w.wordsPerLane).all fun j1 =>
        (List.finRange w.wordsPerLane).all fun j2 =>
          let l1 := w.phaseLane arch p k1
          let l2 := w.phaseLane arch p k2
          if laneActive64 mask l1 && laneActive64 mask l2 &&
              (amdBankOf arch (addr l1) j1.val == amdBankOf arch (addr l2) j2.val) then
            amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val
          else true

def checkMaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool :=
  (List.finRange (w.numPhases arch)).all fun p =>
    checkMaskedAmdPhaseConflictFree arch kind w mask addr p

theorem checkMaskedAmdPhaseConflictFree_eq_true_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) :
    checkMaskedAmdPhaseConflictFree arch kind w mask addr p = true ↔
      MaskedAmdPhaseConflictFree arch kind w mask addr p := by
  unfold checkMaskedAmdPhaseConflictFree MaskedAmdPhaseConflictFree
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h k1 k2 j1 j2 ha1 ha2 hbank
    have hstep := h k1 k2 j1 j2
    have hcond : (laneActive64 mask (w.phaseLane arch p k1) &&
        laneActive64 mask (w.phaseLane arch p k2) &&
        (amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val ==
          amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val)) = true := by
      simp [ha1, ha2, hbank]
    rw [hcond] at hstep
    simpa using hstep
  · intro h k1 k2 j1 j2
    by_cases hcond : (laneActive64 mask (w.phaseLane arch p k1) &&
        laneActive64 mask (w.phaseLane arch p k2) &&
        (amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val ==
          amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val)) = true
    · simp only [hcond, ite_true]
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      simpa using h k1 k2 j1 j2 hcond.1.1 hcond.1.2 hcond.2
    · simp [hcond]

theorem checkMaskedAmdLdsConflictFree_eq_true_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) :
    checkMaskedAmdLdsConflictFree arch kind w mask addr = true ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  unfold checkMaskedAmdLdsConflictFree MaskedAmdLdsConflictFree
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h p; exact (checkMaskedAmdPhaseConflictFree_eq_true_iff arch kind w mask addr p).mp (h p)
  · intro h p; exact (checkMaskedAmdPhaseConflictFree_eq_true_iff arch kind w mask addr p).mpr (h p)

instance instDecidableMaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) :
    Decidable (MaskedAmdLdsConflictFree arch kind w mask addr) :=
  decidable_of_iff (checkMaskedAmdLdsConflictFree arch kind w mask addr = true)
    (checkMaskedAmdLdsConflictFree_eq_true_iff arch kind w mask addr)

theorem laneActive64_full (l : Fin 64) : laneActive64 fullWaveMask64 l = true := by
  have hl : l.val < 64 := l.isLt
  unfold laneActive64 fullWaveMask64
  have hpow : (2 ^ 64 - 1).testBit l.val = decide (l.val < 64) := by
    rw [Nat.testBit_two_pow_sub_one]
  rw [hpow]
  exact decide_eq_true hl

/-- Silicon-validated CDNA3/CDNA4 equivalence: hardware LDS bank-conflict freedom (`SQ_LDS_BANK_CONFLICT = 0`)
    depends on distinct 32-bit dwords per bank identically for loads and stores. -/
theorem maskedAmdLdsConflictFree_load_iff_store (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .load w mask addr ↔
      MaskedAmdLdsConflictFree arch .store w mask addr :=
  Iff.rfl

/-- Full-mask equivalence for loads (`EXEC = 0xFFFFFFFFFFFFFFFF`). -/
theorem maskedAmdLdsConflictFree_full_load_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .load w fullWaveMask64 addr ↔ AmdLdsConflictFree arch w addr := by
  constructor
  · intro h p k1 k2 j1 j2 hbank
    exact h p k1 k2 j1 j2 (laneActive64_full _) (laneActive64_full _) hbank
  · intro h p k1 k2 j1 j2 _ _ hbank
    exact h p k1 k2 j1 j2 hbank

/-- Full-mask equivalence for stores (`EXEC = 0xFFFFFFFFFFFFFFFF`): matches MI300X silicon
    where same-dword `ds_write_*` coalesces in 1 cycle (`SQ_LDS_BANK_CONFLICT = 0`). -/
theorem maskedAmdLdsConflictFree_full_store_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .store w fullWaveMask64 addr ↔ AmdLdsConflictFree arch w addr :=
  maskedAmdLdsConflictFree_full_load_iff arch w addr

/-- Empty `EXEC` mask (`mask = 0`) never has LDS bank conflicts. -/
theorem maskedAmdLdsConflictFree_empty (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) : MaskedAmdLdsConflictFree arch kind w 0 addr := by
  intro p k1 _ _ _ ha1
  simp [laneActive64] at ha1

/-- `EXEC` mask monotonicity: restricting active lanes preserves LDS conflict-freedom. -/
theorem maskedAmdLdsConflictFree_mono (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (m1 m2 : Nat) (addr : Fin 64 → Nat)
    (hsub : ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true)
    (h : MaskedAmdLdsConflictFree arch kind w m2 addr) :
    MaskedAmdLdsConflictFree arch kind w m1 addr := by
  intro p k1 k2 j1 j2 ha1 ha2 hbank
  exact h p k1 k2 j1 j2 (hsub _ ha1) (hsub _ ha2) hbank

/-- Store LDS conflict-freedom implies load LDS conflict-freedom for any `EXEC` mask. -/
theorem maskedAmdLdsConflictFree_store_imp_load (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat)
    (h : MaskedAmdLdsConflictFree arch .store w mask addr) :
    MaskedAmdLdsConflictFree arch .load w mask addr :=
  h

/-- Single-lane `EXEC` theorem (`if (lane == c)`): any single active lane `1 <<< c` is ALWAYS
    LDS bank-conflict-free for both loads and stores on CDNA3 and CDNA4. -/
theorem maskedAmdLdsConflictFree_single_lane (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (c : Fin 64) (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch kind w (1 <<< c.val) addr := by
  intro p k1 k2 j1 j2 ha1 ha2 hbank
  have h1 : (w.phaseLane arch p k1).val = c.val := by
    unfold laneActive64 at ha1
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow] at ha1
    exact (decide_eq_true_eq.mp ha1).symm
  have h2 : (w.phaseLane arch p k2).val = c.val := by
    unfold laneActive64 at ha2
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow] at ha2
    exact (decide_eq_true_eq.mp ha2).symm
  have hk : k1 = k2 := by
    apply Fin.ext
    simp only [AmdLdsWidth.phaseLane] at h1 h2
    omega
  subst hk
  have hwle : w.wordsPerLane ≤ arch.numBanks := by cases arch <;> cases w <;> decide
  have hj : j1 = j2 := by
    apply Fin.ext
    unfold amdBankOf amdWordAddr at hbank
    have hj1 : j1.val < arch.numBanks := Nat.lt_of_lt_of_le j1.isLt hwle
    have hj2 : j2.val < arch.numBanks := Nat.lt_of_lt_of_le j2.isLt hwle
    have hnb : arch.numBanks = 32 ∨ arch.numBanks = 64 := by
      cases arch
      · exact Or.inl rfl
      · exact Or.inr rfl
    rcases hnb with h32 | h64
    · rw [h32] at hbank hj1 hj2; omega
    · rw [h64] at hbank hj1 hj2; omega
  subst hj
  rfl

/-! ### Intra-Wavefront Write-Write Collision Freedom & Strict Store Decomposition -/

/-- Intra-phase write-write collision freedom: no two distinct active `(lane, word)` accesses
    in phase `p` write the same 32-bit dword (correctness / data-race property, separate from
    hardware `SQ_LDS_BANK_CONFLICT` stalls). -/
def MaskedAmdPhaseWriteCollisionFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask (w.phaseLane arch p k1) = true →
    laneActive64 mask (w.phaseLane arch p k2) = true →
    amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val →
    k1 = k2 ∧ j1 = j2

/-- Full-wavefront intra-wavefront write-write collision freedom across all 64 lanes:
    no two distinct active `(lane, word)` accesses in the wavefront target the same 32-bit dword.
    Independent of bank count (detects both intra-phase and cross-phase same-dword store races). -/
def MaskedAmdLdsWriteCollisionFree (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) : Prop :=
  ∀ (l1 l2 : Fin 64) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask l1 = true →
    laneActive64 mask l2 = true →
    amdWordAddr (addr l1) j1.val = amdWordAddr (addr l2) j2.val →
    l1 = l2 ∧ j1 = j2

def checkMaskedAmdLdsWriteCollisionFree (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) : Bool :=
  (List.finRange 64).all fun l1 =>
    (List.finRange 64).all fun l2 =>
      (List.finRange w.wordsPerLane).all fun j1 =>
        (List.finRange w.wordsPerLane).all fun j2 =>
          if laneActive64 mask l1 && laneActive64 mask l2 &&
              (amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val) then
            l1 == l2 && j1 == j2
          else true

theorem checkMaskedAmdLdsWriteCollisionFree_eq_true_iff (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) :
    checkMaskedAmdLdsWriteCollisionFree w mask addr = true ↔
      MaskedAmdLdsWriteCollisionFree w mask addr := by
  unfold checkMaskedAmdLdsWriteCollisionFree MaskedAmdLdsWriteCollisionFree
  simp only [List.all_eq_true, List.mem_finRange, forall_const]
  constructor
  · intro h l1 l2 j1 j2 ha1 ha2 hword
    have hstep := h l1 l2 j1 j2
    have hcond : (laneActive64 mask l1 && laneActive64 mask l2 &&
        (amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val)) = true := by
      simp [ha1, ha2, hword]
    rw [hcond] at hstep
    simpa using hstep
  · intro h l1 l2 j1 j2
    by_cases hcond : (laneActive64 mask l1 && laneActive64 mask l2 &&
        (amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val)) = true
    · simp only [hcond, ite_true]
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      simpa using h l1 l2 j1 j2 hcond.1.1 hcond.1.2 hcond.2
    · simp [hcond]

instance instDecidableMaskedAmdLdsWriteCollisionFree (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) : Decidable (MaskedAmdLdsWriteCollisionFree w mask addr) :=
  decidable_of_iff (checkMaskedAmdLdsWriteCollisionFree w mask addr = true)
    (checkMaskedAmdLdsWriteCollisionFree_eq_true_iff w mask addr)

/-- Full-wavefront write-write collision freedom implies per-phase write-write collision freedom. -/
theorem maskedAmdLdsWriteCollisionFree_imp_phase (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat)
    (h : MaskedAmdLdsWriteCollisionFree w mask addr) :
    ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseWriteCollisionFree arch w mask addr p := by
  intro p k1 k2 j1 j2 ha1 ha2 hword
  rcases h (w.phaseLane arch p k1) (w.phaseLane arch p k2) j1 j2 ha1 ha2 hword with ⟨hl, hj⟩
  refine ⟨?_, hj⟩
  apply Fin.ext
  have hval := congrArg Fin.val hl
  simp only [AmdLdsWidth.phaseLane] at hval
  omega

/-- Single-lane `EXEC` theorem for write-write collisions: any single active lane `1 <<< c`
    never exhibits an intra-wavefront write-write collision. -/
theorem maskedAmdLdsWriteCollisionFree_single_lane (w : AmdLdsWidth) (c : Fin 64)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsWriteCollisionFree w (1 <<< c.val) addr := by
  intro l1 l2 j1 j2 ha1 ha2 hword
  have h1 : l1.val = c.val := by
    unfold laneActive64 at ha1
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow] at ha1
    exact (decide_eq_true_eq.mp ha1).symm
  have h2 : l2.val = c.val := by
    unfold laneActive64 at ha2
    rw [Nat.shiftLeft_eq, Nat.one_mul, Nat.testBit_two_pow] at ha2
    exact (decide_eq_true_eq.mp ha2).symm
  have hl : l1 = l2 := Fin.ext (by omega)
  subst hl
  refine ⟨rfl, Fin.ext ?_⟩
  unfold amdWordAddr at hword
  omega

/-- Predicated strict bank-injection for stores (no two distinct active `(lane, word)` accesses
    in a phase hit the same bank — neither distinct words nor same word). -/
def MaskedAmdPhaseStrictStoreFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask (w.phaseLane arch p k1) = true →
    laneActive64 mask (w.phaseLane arch p k2) = true →
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    k1 = k2 ∧ j1 = j2

def MaskedAmdLdsStrictStoreFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseStrictStoreFree arch w mask addr p

theorem maskedAmdLdsStrictStoreFree_full_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsStrictStoreFree arch w fullWaveMask64 addr ↔ AmdLdsStoreConflictFree arch w addr := by
  constructor
  · intro h p k1 k2 j1 j2 hbank
    exact h p k1 k2 j1 j2 (laneActive64_full _) (laneActive64_full _) hbank
  · intro h p k1 k2 j1 j2 _ _ hbank
    exact h p k1 k2 j1 j2 hbank

/-- **Exact Decomposition Theorem (Bank Stalls vs. Write-Write Collisions):**
    Strict store bank-injection (`MaskedAmdLdsStrictStoreFree`) holds if and only if
    (1) hardware LDS bank-conflict freedom (`MaskedAmdLdsConflictFree`, i.e., `SQ_LDS_BANK_CONFLICT = 0`)
    holds AND (2) intra-phase write-write collision freedom (`MaskedAmdPhaseWriteCollisionFree`) holds. -/
theorem maskedAmdLdsStrictStoreFree_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    MaskedAmdLdsStrictStoreFree arch w mask addr ↔
      MaskedAmdLdsConflictFree arch .store w mask addr ∧
        ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseWriteCollisionFree arch w mask addr p := by
  constructor
  · intro h
    refine ⟨?_, ?_⟩
    · intro p k1 k2 j1 j2 ha1 ha2 hbank
      rcases h p k1 k2 j1 j2 ha1 ha2 hbank with ⟨rfl, rfl⟩
      rfl
    · intro p k1 k2 j1 j2 ha1 ha2 hword
      apply h p k1 k2 j1 j2 ha1 ha2
      unfold amdBankOf
      rw [hword]
  · rintro ⟨hbcf, hwc⟩ p k1 k2 j1 j2 ha1 ha2 hbank
    have hword := hbcf p k1 k2 j1 j2 ha1 ha2 hbank
    exact hwc p k1 k2 j1 j2 ha1 ha2 hword

/-- Fast executable write-write collision detector across all 64 active lanes:
    returns `(isCollisionFree, maxWritersPerWord, collidingWordCount)`. -/
def fastMaskedAmdLdsWriteCollisionStats (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) :
    Bool × Nat × Nat := Id.run do
  let mut counts : List (Nat × Nat) := []
  let wpl := w.wordsPerLane
  for i in [0:64] do
    if h : i < 64 then
      let l : Fin 64 := ⟨i, h⟩
      if laneActive64 mask l then
        let a := addr l
        for j in [0:wpl] do
          let wa := amdWordAddr a j
          let rec inc (xs : List (Nat × Nat)) : List (Nat × Nat) :=
            match xs with
            | [] => [(wa, 1)]
            | (k, c) :: tl => if k == wa then (k, c + 1) :: tl else (k, c) :: inc tl
          counts := inc counts
  let mut maxW : Nat := 1
  let mut colWords : Nat := 0
  for (_, c) in counts do
    if c > maxW then maxW := c
    if c > 1 then colWords := colWords + 1
  return (maxW == 1, maxW, colWords)

/-! ### Shift-Invariance & Universal Loop-IV Periodicity Theorems (AMD CDNA3/CDNA4) -/

/-- Shifting every lane's byte address by any multiple of `arch.bankCycleBytes` (128B on CDNA3,
    256B on CDNA4) preserves LDS bank-conflict-freedom identically for both loads and stores. -/
theorem maskedAmdLdsConflictFree_add_const_mul_cycle (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (c : Nat) :
    MaskedAmdLdsConflictFree arch kind w mask (fun l => addr l + arch.bankCycleBytes * c) ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  have hbankEq : ∀ a j, amdBankOf arch (a + arch.bankCycleBytes * c) j = amdBankOf arch a j := by
    intro a j
    unfold amdBankOf amdWordAddr
    cases arch <;> dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks] <;> omega
  have hwordEq : ∀ a1 a2 j1 j2,
      amdWordAddr (a1 + arch.bankCycleBytes * c) j1 = amdWordAddr (a2 + arch.bankCycleBytes * c) j2 ↔
        amdWordAddr a1 j1 = amdWordAddr a2 j2 := by
    intro a1 a2 j1 j2
    unfold amdWordAddr
    cases arch <;> dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks] <;> omega
  constructor
  · intro h p k1 k2 j1 j2 ha1 ha2 hb
    have hb' : amdBankOf arch (addr (w.phaseLane arch p k1) + arch.bankCycleBytes * c) j1.val =
               amdBankOf arch (addr (w.phaseLane arch p k2) + arch.bankCycleBytes * c) j2.val := by
      rw [hbankEq, hbankEq]; exact hb
    exact (hwordEq _ _ _ _).mp (h p k1 k2 j1 j2 ha1 ha2 hb')
  · intro h p k1 k2 j1 j2 ha1 ha2 hb
    rw [hbankEq, hbankEq] at hb
    exact (hwordEq _ _ _ _).mpr (h p k1 k2 j1 j2 ha1 ha2 hb)

/-- **Universal Loop-IV Periodicity Theorem (AMD CDNA3/CDNA4, General Stride):**
    Checking `k < arch.bankCycleBytes` (128 on CDNA3, 256 on CDNA4) proves `MaskedAmdLdsConflictFree`
    for **ALL `k : Nat`**. -/
theorem maskedAmdLdsConflictFree_affine_forall_k (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (base : Fin 64 → Nat) (stride : Nat)
    (hcyc : ∀ k < arch.bankCycleBytes, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride)) :
    ∀ k : Nat, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride) := by
  intro k
  have hpos : arch.bankCycleBytes > 0 := by cases arch <;> decide
  have hk : k = k % arch.bankCycleBytes + arch.bankCycleBytes * (k / arch.bankCycleBytes) := by
    have := Nat.div_add_mod k arch.bankCycleBytes
    omega
  have hfun : (fun l => base l + k * stride) =
      (fun l => (base l + (k % arch.bankCycleBytes) * stride) + arch.bankCycleBytes * ((k / arch.bankCycleBytes) * stride)) := by
    funext l
    calc base l + k * stride
        = base l + (k % arch.bankCycleBytes + arch.bankCycleBytes * (k / arch.bankCycleBytes)) * stride := by rw [← hk]
      _ = base l + ((k % arch.bankCycleBytes) * stride + arch.bankCycleBytes * ((k / arch.bankCycleBytes) * stride)) := by
            rw [Nat.add_mul, Nat.mul_assoc]
      _ = (base l + (k % arch.bankCycleBytes) * stride) + arch.bankCycleBytes * ((k / arch.bankCycleBytes) * stride) := by
            rw [Nat.add_assoc]
  rw [hfun, maskedAmdLdsConflictFree_add_const_mul_cycle]
  exact hcyc (k % arch.bankCycleBytes) (Nat.mod_lt k hpos)

/-- **Universal Loop-IV Periodicity Theorem (AMD CDNA3/CDNA4, 4B-Aligned Stride):**
    Whenever `stride % 4 = 0`, checking `k < arch.numBanks` (32 on CDNA3, 64 on CDNA4) proves
    `MaskedAmdLdsConflictFree` for **ALL `k : Nat`**. -/
theorem maskedAmdLdsConflictFree_affine_forall_k_aligned (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (base : Fin 64 → Nat) (stride : Nat)
    (halign : stride % 4 = 0)
    (hnb : ∀ k < arch.numBanks, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride)) :
    ∀ k : Nat, MaskedAmdLdsConflictFree arch kind w mask (fun l => base l + k * stride) := by
  intro k
  have hpos : arch.numBanks > 0 := by cases arch <;> decide
  have hst : stride = 4 * (stride / 4) := by omega
  have hk : k = k % arch.numBanks + arch.numBanks * (k / arch.numBanks) := by
    have := Nat.div_add_mod k arch.numBanks
    omega
  have hfun : (fun l => base l + k * stride) =
      (fun l => (base l + (k % arch.numBanks) * stride) + arch.bankCycleBytes * ((k / arch.numBanks) * (stride / 4))) := by
    funext l
    have hmul : (arch.numBanks * (k / arch.numBanks)) * stride =
                arch.bankCycleBytes * ((k / arch.numBanks) * (stride / 4)) := by
      have h1 : (arch.numBanks * (k / arch.numBanks)) * stride =
                (arch.numBanks * (k / arch.numBanks)) * (4 * (stride / 4)) := by rw [← hst]
      rw [h1]
      have hcyc : arch.numBanks * 4 = arch.bankCycleBytes := by cases arch <;> rfl
      calc (arch.numBanks * (k / arch.numBanks)) * (4 * (stride / 4))
          = arch.numBanks * ((k / arch.numBanks) * (4 * (stride / 4))) := by rw [Nat.mul_assoc]
        _ = arch.numBanks * (4 * ((k / arch.numBanks) * (stride / 4))) := by rw [Nat.mul_left_comm (k / arch.numBanks) 4 (stride / 4)]
        _ = (arch.numBanks * 4) * ((k / arch.numBanks) * (stride / 4)) := by rw [← Nat.mul_assoc]
        _ = arch.bankCycleBytes * ((k / arch.numBanks) * (stride / 4)) := by rw [hcyc]
    calc base l + k * stride
        = base l + (k % arch.numBanks + arch.numBanks * (k / arch.numBanks)) * stride := by rw [← hk]
      _ = base l + ((k % arch.numBanks) * stride + (arch.numBanks * (k / arch.numBanks)) * stride) := by rw [Nat.add_mul]
      _ = (base l + (k % arch.numBanks) * stride) + (arch.numBanks * (k / arch.numBanks)) * stride := by rw [Nat.add_assoc]
      _ = (base l + (k % arch.numBanks) * stride) + arch.bankCycleBytes * ((k / arch.numBanks) * (stride / 4)) := by rw [hmul]
  rw [hfun, maskedAmdLdsConflictFree_add_const_mul_cycle]
  exact hnb (k % arch.numBanks) (Nat.mod_lt k hpos)

/-! ### Verified Single-Pass `O(lanes × words)` AMD Runtime Evaluator & Soundness Equivalence -/

private theorem amdNumBanks_pos (arch : AmdGpuArch) : arch.numBanks > 0 := by
  cases arch <;> decide

/-- Active `(bank, wordAddr)` pairs for phase `p` of an AMD 64-lane wavefront LDS access. -/
def amdPhaseEntries (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat)
    (p : Fin (w.numPhases arch)) : List (Fin arch.numBanks × Nat) :=
  (List.finRange (w.lanesPerPhase arch)).flatMap fun k =>
    let l := w.phaseLane arch p k
    if laneActive64 mask l then
      (List.finRange w.wordsPerLane).map fun j =>
        let wa := amdWordAddr (addr l) j.val
        (⟨wa % arch.numBanks, Nat.mod_lt _ (amdNumBanks_pos arch)⟩, wa)
    else []

/-- Single-pass `O(lanesPerPhase * wordsPerLane)` verified masked runtime evaluator for
    AMD CDNA3/CDNA4 hardware LDS bank-conflict stalls (`SQ_LDS_BANK_CONFLICT`):
    counts distinct 32-bit dwords per bank for both `.load` and `.store`, matching MI300X silicon. -/
def fastMaskedAmdLdsStats (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool × Nat × Nat :=
  let (mw, ex) :=
    (List.finRange (w.numPhases arch)).foldl (fun (accMw, accEx) p =>
      let entries := amdPhaseEntries arch w mask addr p
      let pm := phaseLoadMaxWay arch.numBanks entries
      (max accMw pm, accEx + (pm - 1))) (1, 0)
  (mw == 1, mw, ex)

/-- Single-pass `O(lanesPerPhase * wordsPerLane)` verified evaluator for strict store bank-injection
    (no two distinct active `(lane, word)` accesses hit the same bank in a phase). -/
def fastMaskedAmdLdsStrictStoreStats (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool × Nat × Nat :=
  let (mw, ex) :=
    (List.finRange (w.numPhases arch)).foldl (fun (accMw, accEx) p =>
      let entries := amdPhaseEntries arch w mask addr p
      let pm := phaseStoreMaxWay arch.numBanks (entries.map Prod.fst)
      (max accMw pm, accEx + (pm - 1))) (1, 0)
  (mw == 1, mw, ex)

private theorem amdPhaseEntries_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) (e : Fin arch.numBanks × Nat) :
    e ∈ amdPhaseEntries arch w mask addr p ↔
      ∃ (k : Fin (w.lanesPerPhase arch)) (j : Fin w.wordsPerLane),
        laneActive64 mask (w.phaseLane arch p k) = true ∧
        e.1.val = amdBankOf arch (addr (w.phaseLane arch p k)) j.val ∧
        e.2 = amdWordAddr (addr (w.phaseLane arch p k)) j.val := by
  unfold amdPhaseEntries
  simp only [List.mem_flatMap, List.mem_finRange, true_and]
  constructor
  · rintro ⟨k, hk⟩
    by_cases ha : laneActive64 mask (w.phaseLane arch p k) = true
    · simp only [ha, ite_true, List.mem_map, List.mem_finRange, true_and] at hk
      rcases hk with ⟨j, rfl⟩
      exact ⟨k, j, ha, rfl, rfl⟩
    · simp [ha] at hk
  · rintro ⟨k, j, ha, hb, hw⟩
    refine ⟨k, ?_⟩
    simp only [ha, ite_true, List.mem_map, List.mem_finRange, true_and]
    refine ⟨j, ?_⟩
    apply Prod.ext
    · apply Fin.ext; exact hb.symm
    · exact hw.symm

private def amdActivePairs (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch)) : List (Fin (w.lanesPerPhase arch) × Fin w.wordsPerLane) :=
  ((List.finRange (w.lanesPerPhase arch)).filter (fun k => laneActive64 mask (w.phaseLane arch p k))).flatMap
    fun k => (List.finRange w.wordsPerLane).map (fun j => (k, j))

private theorem amdActivePairs_nodup (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch)) : (amdActivePairs arch w mask p).Nodup :=
  nodup_flatMap_pairs _ _ ((List.nodup_finRange _).filter _) (List.nodup_finRange _)

private theorem amdActivePairs_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch)) (kj : Fin (w.lanesPerPhase arch) × Fin w.wordsPerLane) :
    kj ∈ amdActivePairs arch w mask p ↔ laneActive64 mask (w.phaseLane arch p kj.1) = true := by
  unfold amdActivePairs
  simp only [List.mem_flatMap, List.mem_filter, List.mem_finRange, true_and, List.mem_map]
  constructor
  · rintro ⟨k, ha, j, heq⟩
    cases heq; exact ha
  · intro ha
    exact ⟨kj.1, ha, kj.2, rfl⟩

private theorem amdPhaseBanks_eq_map (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) :
    (amdPhaseEntries arch w mask addr p).map Prod.fst =
      (amdActivePairs arch w mask p).map (fun kj =>
        (⟨amdBankOf arch (addr (w.phaseLane arch p kj.1)) kj.2.val,
          Nat.mod_lt _ (amdNumBanks_pos arch)⟩ : Fin arch.numBanks)) := by
  unfold amdPhaseEntries amdActivePairs
  rw [List.map_flatMap, List.map_flatMap]
  have haux : ∀ (xs : List (Fin (w.lanesPerPhase arch))),
      (xs.flatMap fun k =>
        (if laneActive64 mask (w.phaseLane arch p k) = true then
          (List.finRange w.wordsPerLane).map fun j =>
            ((⟨amdWordAddr (addr (w.phaseLane arch p k)) j.val % arch.numBanks,
              Nat.mod_lt _ (amdNumBanks_pos arch)⟩ : Fin arch.numBanks),
             amdWordAddr (addr (w.phaseLane arch p k)) j.val)
        else []).map Prod.fst) =
      ((xs.filter fun k => laneActive64 mask (w.phaseLane arch p k)).flatMap fun k =>
        ((List.finRange w.wordsPerLane).map fun j => (k, j)).map fun kj =>
          (⟨amdBankOf arch (addr (w.phaseLane arch p kj.1)) kj.2.val,
           Nat.mod_lt _ (amdNumBanks_pos arch)⟩ : Fin arch.numBanks)) := by
    intro xs
    induction xs with
    | nil => rfl
    | cons k tl ih =>
        rw [List.flatMap_cons, List.filter_cons]
        by_cases ha : laneActive64 mask (w.phaseLane arch p k) = true
        · simp only [ha, ite_true, List.flatMap_cons]
          rw [ih]
          congr 1
          rw [List.map_map, List.map_map]
          rfl
        · simp only [ha, Bool.false_eq_true, ite_false, List.map_nil, List.nil_append]
          exact ih
  exact haux (List.finRange (w.lanesPerPhase arch))

/-- **End-to-End Fast-Checker Refinement Theorem (AMD CDNA3/CDNA4 LDS):**
    The `O(lanes × words)` runtime evaluator `fastMaskedAmdLdsStats` returns `isConflictFree = true`
    if and only if the formal specification `MaskedAmdLdsConflictFree` holds. -/
theorem fastMaskedAmdLdsStats_bcf_iff (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    (fastMaskedAmdLdsStats arch kind w mask addr).1 = true ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  unfold fastMaskedAmdLdsStats
  dsimp only
  rw [beq_iff_eq]
  let f : Fin (w.numPhases arch) → Nat := fun p =>
    phaseLoadMaxWay arch.numBanks (amdPhaseEntries arch w mask addr p)
  have hfge : ∀ p ∈ List.finRange (w.numPhases arch), f p ≥ 1 := fun p _ =>
    phaseLoadMaxWay_ge_one arch.numBanks _
  have hfold := foldl_max_ge_one f (List.finRange (w.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
  change ((List.finRange (w.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
  rw [hfold.2]
  simp only [true_and, List.mem_finRange, forall_const]
  unfold MaskedAmdLdsConflictFree MaskedAmdPhaseConflictFree
  constructor
  · intro h p k1 k2 j1 j2 ha1 ha2 hbank
    have hp1 := h p
    dsimp only [f] at hp1
    rw [phaseLoadMaxWay_eq_one_iff] at hp1
    have he1 : (⟨amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val,
                 Nat.mod_lt _ (amdNumBanks_pos arch)⟩,
                amdWordAddr (addr (w.phaseLane arch p k1)) j1.val) ∈
                amdPhaseEntries arch w mask addr p :=
      (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k1, j1, ha1, rfl, rfl⟩
    have he2 : (⟨amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val,
                 Nat.mod_lt _ (amdNumBanks_pos arch)⟩,
                amdWordAddr (addr (w.phaseLane arch p k2)) j2.val) ∈
                amdPhaseEntries arch w mask addr p :=
      (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k2, j2, ha2, rfl, rfl⟩
    exact hp1 _ he1 _ he2 (Fin.ext hbank)
  · intro h p
    dsimp only [f]
    rw [phaseLoadMaxWay_eq_one_iff]
    intro e1 he1 e2 he2 hbk
    rcases (amdPhaseEntries_mem arch w mask addr p e1).mp he1 with ⟨k1, j1, ha1, hb1, hw1⟩
    rcases (amdPhaseEntries_mem arch w mask addr p e2).mp he2 with ⟨k2, j2, ha2, hb2, hw2⟩
    rw [hw1, hw2]
    exact h p k1 k2 j1 j2 ha1 ha2 (by rw [← hb1, ← hb2, hbk])

/-- **End-to-End Strict Store Bank-Injection Refinement Theorem (AMD CDNA3/CDNA4):**
    `fastMaskedAmdLdsStrictStoreStats` returns `true` iff `MaskedAmdLdsStrictStoreFree` holds
    (i.e. both hardware bank-conflict-free AND intra-phase write-write collision-free). -/
theorem fastMaskedAmdLdsStrictStoreStats_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    (fastMaskedAmdLdsStrictStoreStats arch w mask addr).1 = true ↔
      MaskedAmdLdsStrictStoreFree arch w mask addr := by
  unfold fastMaskedAmdLdsStrictStoreStats
  dsimp only
  rw [beq_iff_eq]
  let f : Fin (w.numPhases arch) → Nat := fun p =>
    phaseStoreMaxWay arch.numBanks ((amdPhaseEntries arch w mask addr p).map Prod.fst)
  have hfge : ∀ p ∈ List.finRange (w.numPhases arch), f p ≥ 1 := fun p _ =>
    phaseStoreMaxWay_ge_one arch.numBanks _
  have hfold := foldl_max_ge_one f (List.finRange (w.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
  change ((List.finRange (w.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
  rw [hfold.2]
  simp only [true_and, List.mem_finRange, forall_const]
  unfold MaskedAmdLdsStrictStoreFree MaskedAmdPhaseStrictStoreFree
  constructor
  · intro h p k1 k2 j1 j2 ha1 ha2 hbank
    have hp1 := h p
    dsimp only [f] at hp1
    rw [phaseStoreMaxWay_eq_one_iff, amdPhaseBanks_eq_map,
        nodup_map_of_inj (amdActivePairs_nodup arch w mask p)] at hp1
    have h1 : (k1, j1) ∈ amdActivePairs arch w mask p := (amdActivePairs_mem arch w mask p _).mpr ha1
    have h2 : (k2, j2) ∈ amdActivePairs arch w mask p := (amdActivePairs_mem arch w mask p _).mpr ha2
    have heq := hp1 (k1, j1) h1 (k2, j2) h2 (Fin.ext hbank)
    cases heq
    exact ⟨rfl, rfl⟩
  · intro h p
    dsimp only [f]
    rw [phaseStoreMaxWay_eq_one_iff, amdPhaseBanks_eq_map,
        nodup_map_of_inj (amdActivePairs_nodup arch w mask p)]
    intro kj1 h1 kj2 h2 hbk
    have ha1 := (amdActivePairs_mem arch w mask p kj1).mp h1
    have ha2 := (amdActivePairs_mem arch w mask p kj2).mp h2
    have hbVal : amdBankOf arch (addr (w.phaseLane arch p kj1.1)) kj1.2.val =
                 amdBankOf arch (addr (w.phaseLane arch p kj2.1)) kj2.2.val := congrArg Fin.val hbk
    rcases h p kj1.1 kj2.1 kj1.2 kj2.2 ha1 ha2 hbVal with ⟨hk, hj⟩
    exact Prod.ext hk hj

/-! ### Joint Dual-Offset `ds_read2_*` / `ds_write2_*` Model & Soundness Theorem -/

/-- Select offset-0 (`false`) or offset-1 (`true`) byte address for a dual-offset LDS instruction. -/
@[inline] def amdDualAddr (addr0 addr1 : Fin 64 → Nat) (side : Bool) (l : Fin 64) : Nat :=
  if side then addr1 l else addr0 l

/-- Joint phase bank-conflict freedom for dual-offset AMDGPU `ds_read2_*` / `ds_write2_*`
    (and `st64` variants): each active lane in phase `p` issues BOTH `addr0` and `addr1`
    in the SAME sub-wavefront phase (`w.dualWidth`: `4×16` on CDNA3 / `2×32` on CDNA4 for `b32`,
    `8×8` on CDNA3 / `4×16` on CDNA4 for `b64`). Cross-offset same-bank accesses to distinct
    32-bit dwords conflict. -/
def MaskedAmdDualPhaseConflictFree (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.dualWidth.lanesPerPhase arch)) (s1 s2 : Bool) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask (w.dualWidth.phaseLane arch p k1) = true →
    laneActive64 mask (w.dualWidth.phaseLane arch p k2) = true →
    amdBankOf arch (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
      amdBankOf arch (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val →
    amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
      amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val

def MaskedAmdDualLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.dualWidth.numPhases arch),
    MaskedAmdDualPhaseConflictFree arch kind w mask addr0 addr1 p

/-- Active `(bank, wordAddr)` pairs for phase `p` of a dual-offset `ds_read2*`/`ds_write2*` instruction. -/
def amdDualPhaseEntries (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch)) :
    List (Fin arch.numBanks × Nat) :=
  (List.finRange (w.dualWidth.lanesPerPhase arch)).flatMap fun k =>
    let l := w.dualWidth.phaseLane arch p k
    if laneActive64 mask l then
      ([false, true] : List Bool).flatMap fun s =>
        (List.finRange w.wordsPerLane).map fun j =>
          let wa := amdWordAddr (amdDualAddr addr0 addr1 s l) j.val
          (⟨wa % arch.numBanks, Nat.mod_lt _ (amdNumBanks_pos arch)⟩, wa)
    else []

/-- Single-pass `O(lanes × 2 × words)` verified evaluator for dual-offset `ds_read2*`/`ds_write2*`. -/
def fastMaskedAmdDualLdsStats (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) : Bool × Nat × Nat :=
  let (mw, ex) :=
    (List.finRange (w.dualWidth.numPhases arch)).foldl (fun (accMw, accEx) p =>
      let entries := amdDualPhaseEntries arch w mask addr0 addr1 p
      let pm := phaseLoadMaxWay arch.numBanks entries
      (max accMw pm, accEx + (pm - 1))) (1, 0)
  (mw == 1, mw, ex)

private theorem amdDualPhaseEntries_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch))
    (e : Fin arch.numBanks × Nat) :
    e ∈ amdDualPhaseEntries arch w mask addr0 addr1 p ↔
      ∃ (k : Fin (w.dualWidth.lanesPerPhase arch)) (s : Bool) (j : Fin w.wordsPerLane),
        laneActive64 mask (w.dualWidth.phaseLane arch p k) = true ∧
        e.1.val = amdBankOf arch (amdDualAddr addr0 addr1 s (w.dualWidth.phaseLane arch p k)) j.val ∧
        e.2 = amdWordAddr (amdDualAddr addr0 addr1 s (w.dualWidth.phaseLane arch p k)) j.val := by
  unfold amdDualPhaseEntries
  simp only [List.mem_flatMap, List.mem_finRange, true_and]
  constructor
  · rintro ⟨k, hk⟩
    by_cases ha : laneActive64 mask (w.dualWidth.phaseLane arch p k) = true
    · simp only [ha, ite_true, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and] at hk
      rcases hk with ⟨s, _, j, rfl⟩
      exact ⟨k, s, j, ha, rfl, rfl⟩
    · simp [ha] at hk
  · rintro ⟨k, s, j, ha, hb, hw⟩
    refine ⟨k, ?_⟩
    simp only [ha, ite_true, List.mem_flatMap, List.mem_map, List.mem_finRange, true_and]
    refine ⟨s, by cases s <;> simp, j, ?_⟩
    apply Prod.ext
    · apply Fin.ext; exact hb.symm
    · exact hw.symm

/-- **End-to-End Fast-Checker Refinement Theorem (Dual-Offset `ds_read2*`/`ds_write2*`):**
    `fastMaskedAmdDualLdsStats` returns `isConflictFree = true` iff `MaskedAmdDualLdsConflictFree` holds. -/
theorem fastMaskedAmdDualLdsStats_bcf_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) :
    (fastMaskedAmdDualLdsStats arch kind w mask addr0 addr1).1 = true ↔
      MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1 := by
  unfold fastMaskedAmdDualLdsStats
  dsimp only
  rw [beq_iff_eq]
  let f : Fin (w.dualWidth.numPhases arch) → Nat := fun p =>
    phaseLoadMaxWay arch.numBanks (amdDualPhaseEntries arch w mask addr0 addr1 p)
  have hfge : ∀ p ∈ List.finRange (w.dualWidth.numPhases arch), f p ≥ 1 := fun p _ =>
    phaseLoadMaxWay_ge_one arch.numBanks _
  have hfold := foldl_max_ge_one f (List.finRange (w.dualWidth.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
  change ((List.finRange (w.dualWidth.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
  rw [hfold.2]
  simp only [true_and, List.mem_finRange, forall_const]
  unfold MaskedAmdDualLdsConflictFree MaskedAmdDualPhaseConflictFree
  constructor
  · intro h p k1 k2 s1 s2 j1 j2 ha1 ha2 hbank
    have hp1 := h p
    dsimp only [f] at hp1
    rw [phaseLoadMaxWay_eq_one_iff] at hp1
    have he1 : (⟨amdBankOf arch (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val,
                 Nat.mod_lt _ (amdNumBanks_pos arch)⟩,
                amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val) ∈
                amdDualPhaseEntries arch w mask addr0 addr1 p :=
      (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k1, s1, j1, ha1, rfl, rfl⟩
    have he2 : (⟨amdBankOf arch (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val,
                 Nat.mod_lt _ (amdNumBanks_pos arch)⟩,
                amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val) ∈
                amdDualPhaseEntries arch w mask addr0 addr1 p :=
      (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k2, s2, j2, ha2, rfl, rfl⟩
    exact hp1 _ he1 _ he2 (Fin.ext hbank)
  · intro h p
    dsimp only [f]
    rw [phaseLoadMaxWay_eq_one_iff]
    intro e1 he1 e2 he2 hbk
    rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e1).mp he1 with ⟨k1, s1, j1, ha1, hb1, hw1⟩
    rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e2).mp he2 with ⟨k2, s2, j2, ha2, hb2, hw2⟩
    rw [hw1, hw2]
    exact h p k1 k2 s1 s2 j1 j2 ha1 ha2 (by rw [← hb1, ← hb2, hbk])

instance instDecidableMaskedAmdDualLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) :
    Decidable (MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1) :=
  decidable_of_iff ((fastMaskedAmdDualLdsStats arch kind w mask addr0 addr1).1 = true)
    (fastMaskedAmdDualLdsStats_bcf_iff arch kind w mask addr0 addr1)

end TileCert.Hardware
