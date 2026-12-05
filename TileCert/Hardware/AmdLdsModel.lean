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
  - Load word-broadcast exemption vs. store serialization (`AccessKind`).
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

end AmdLdsWidth

/-- 32-bit dword address of the `j`-th word accessed starting at `byteAddr`. -/
@[inline] def amdWordAddr (byteAddr : Nat) (j : Nat) : Nat :=
  byteAddr / 4 + j

/-- LDS bank index (`0..31` on CDNA3, `0..63` on CDNA4). -/
@[inline] def amdBankOf (arch : AmdGpuArch) (byteAddr : Nat) (j : Nat) : Nat :=
  amdWordAddr byteAddr j % arch.numBanks

/-! ### Declarative AMD LDS Bank-Conflict-Free Specifications (`Prop`) -/

/-- Load phase conflict-freedom: same bank implies identical 32-bit word (hardware broadcast). -/
def AmdPhaseConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val

def AmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), AmdPhaseConflictFree arch w addr p

/-- Store phase conflict-freedom: no write broadcast; distinct lane/word pairs on the same bank conflict. -/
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

/-- Predicated CDNA3/CDNA4 LDS phase conflict-freedom under `(arch, kind, w, mask)`:
    - Only active lanes (`laneActive64 mask l = true`) participate.
    - For `.load`, same bank requires same 32-bit dword (hardware broadcast).
    - For `.store`, distinct active lane/word accesses to the same bank conflict. -/
def MaskedAmdPhaseConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    laneActive64 mask (w.phaseLane arch p k1) = true →
    laneActive64 mask (w.phaseLane arch p k2) = true →
    amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val →
    match kind with
    | .load  => amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
                  amdWordAddr (addr (w.phaseLane arch p k2)) j2.val
    | .store => k1 = k2 ∧ j1 = j2

/-- Predicated 64-lane AMD LDS bank-conflict-freedom across all transaction phases. -/
def MaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseConflictFree arch kind w mask addr p

def checkMaskedAmdPhaseConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Bool :=
  (List.finRange (w.lanesPerPhase arch)).all fun k1 =>
    (List.finRange (w.lanesPerPhase arch)).all fun k2 =>
      (List.finRange w.wordsPerLane).all fun j1 =>
        (List.finRange w.wordsPerLane).all fun j2 =>
          let l1 := w.phaseLane arch p k1
          let l2 := w.phaseLane arch p k2
          if laneActive64 mask l1 && laneActive64 mask l2 &&
              (amdBankOf arch (addr l1) j1.val == amdBankOf arch (addr l2) j2.val) then
            match kind with
            | .load  => amdWordAddr (addr l1) j1.val == amdWordAddr (addr l2) j2.val
            | .store => k1 == k2 && j1 == j2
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
    cases kind <;> simpa using hstep
  · intro h k1 k2 j1 j2
    by_cases hcond : (laneActive64 mask (w.phaseLane arch p k1) &&
        laneActive64 mask (w.phaseLane arch p k2) &&
        (amdBankOf arch (addr (w.phaseLane arch p k1)) j1.val ==
          amdBankOf arch (addr (w.phaseLane arch p k2)) j2.val)) = true
    · simp only [hcond, ite_true]
      simp only [Bool.and_eq_true, beq_iff_eq] at hcond
      have hres := h k1 k2 j1 j2 hcond.1.1 hcond.1.2 hcond.2
      cases kind <;> simpa using hres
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

/-- Full-mask equivalence for loads (`EXEC = 0xFFFFFFFFFFFFFFFF`). -/
theorem maskedAmdLdsConflictFree_full_load_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .load w fullWaveMask64 addr ↔ AmdLdsConflictFree arch w addr := by
  constructor
  · intro h p k1 k2 j1 j2 hbank
    exact h p k1 k2 j1 j2 (laneActive64_full _) (laneActive64_full _) hbank
  · intro h p k1 k2 j1 j2 _ _ hbank
    exact h p k1 k2 j1 j2 hbank

/-- Full-mask equivalence for stores (`EXEC = 0xFFFFFFFFFFFFFFFF`). -/
theorem maskedAmdLdsConflictFree_full_store_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .store w fullWaveMask64 addr ↔ AmdLdsStoreConflictFree arch w addr := by
  constructor
  · intro h p k1 k2 j1 j2 hbank
    exact h p k1 k2 j1 j2 (laneActive64_full _) (laneActive64_full _) hbank
  · intro h p k1 k2 j1 j2 _ _ hbank
    exact h p k1 k2 j1 j2 hbank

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
    MaskedAmdLdsConflictFree arch .load w mask addr := by
  intro p k1 k2 j1 j2 ha1 ha2 hbank
  rcases h p k1 k2 j1 j2 ha1 ha2 hbank with ⟨rfl, rfl⟩
  rfl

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
  cases kind
  · rfl
  · exact ⟨rfl, rfl⟩

/-- Single-pass `O(lanesPerPhase * wordsPerLane)` masked & direction-aware runtime evaluator
    for AMD CDNA3/CDNA4 LDS bank conflicts. -/
def fastMaskedAmdLdsStats (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool × Nat × Nat := Id.run do
  let nBanks := arch.numBanks
  let nPhases := w.numPhases arch
  let lpp := w.lanesPerPhase arch
  let wpl := w.wordsPerLane
  let mut maxWay : Nat := 1
  let mut excess : Nat := 0
  for p in [0:nPhases] do
    let mut phaseMax : Nat := 1
    let laneBase := p * lpp
    match kind with
    | .load =>
        let mut buckets : Array (List Nat) := Array.replicate nBanks []
        for k in [0:lpp] do
          let lane := laneBase + k
          if h : lane < 64 then
            let l : Fin 64 := ⟨lane, h⟩
            if laneActive64 mask l then
              let a := addr l
              for j in [0:wpl] do
                let wa := (a + 4 * j) / 4
                let bk := wa % nBanks
                let cur := buckets[bk]!
                let cur' := insertUniqueAmd wa cur
                buckets := buckets.set! bk cur'
                let len := cur'.length
                if len > phaseMax then
                  phaseMax := len
    | .store =>
        let mut counts : Array Nat := Array.replicate nBanks 0
        for k in [0:lpp] do
          let lane := laneBase + k
          if h : lane < 64 then
            let l : Fin 64 := ⟨lane, h⟩
            if laneActive64 mask l then
              let a := addr l
              for j in [0:wpl] do
                let bk := ((a + 4 * j) / 4) % nBanks
                let c := counts[bk]! + 1
                counts := counts.set! bk c
                if c > phaseMax then
                  phaseMax := c
    if phaseMax > maxWay then
      maxWay := phaseMax
    excess := excess + (phaseMax - 1)
  return (maxWay == 1, maxWay, excess)

end TileCert.Hardware
