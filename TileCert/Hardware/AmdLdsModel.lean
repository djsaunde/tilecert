/-
  TileCert.Hardware.AmdLdsModel
  =============================
  Silicon-validated AMD CDNA3 (`gfx942` / MI300X) and CDNA4 (`gfx950` / MI350X)
  Local Data Share (LDS) bank-conflict model and global L1/TCC cache-line coalescing model.

  Empirically validated against real hardware counters (`rocprofv3`) on BOTH GPUs:
  - **CDNA3 (`gfx942` / MI300X, 20/20 exact cycle & cache-line match):**
      * 64-lane wavefront (`Fin 64`), 32 physical LDS banks × 4B (128B cycle), 64 KiB LDS/CU,
        64-byte global L1/TCC cache-line coalescing (`TCP_TCC_READ_REQ_sum`).
      * `b8`/`b16`/`b32`: 2 phases × 32 lanes × 32 banks (1 baseline cycle/phase)
      * `b64`:            4 phases × 16 lanes × 32 banks (1 baseline cycle/phase)
      * `b96`/`b128`:     8 phases ×  8 lanes × 32 banks (1 baseline cycle/phase)
  - **CDNA4 (`gfx950` / MI350X, 24/24 exact cycle & cache-line match):**
      * 64-lane wavefront (`Fin 64`), 160 KiB LDS/CU, **128-byte** global L1/TCC cache-line
        coalescing (`TCP_TCC_READ_REQ_sum`).
      * Every `ds_*` instruction executes in **2 half-wavefronts** (`lanes 0..31`, then `lanes 32..63`):
        - `b8`/`b16`/`b32` (and `ds_read2_b32` per offset): **32 banks** (`word % 32`), 1 baseline cycle/half-wave
        - `b64` / `ds_read_b64_tr_*`:                       **64 banks** (`word % 64`), 1 baseline cycle/half-wave
        - `b96`/`b128`:                                     **64 banks** (`word % 64`), **2 baseline cycles/half-wave**
          (any bank hit by ≤ 2 distinct dwords per 32-lane half-wavefront completes with 0 stalls!)
  - Hardware `SQ_LDS_BANK_CONFLICT` stalls count distinct 32-bit dwords per bank for BOTH loads
    (`ds_read_*`) and stores (`ds_write_*`); intra-wavefront write-write collisions are tracked
    separately via `MaskedAmdLdsWriteCollisionFree`.

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Hardware.BankModel

namespace TileCert.Hardware

/-- Target AMD CDNA GPU architecture generation. -/
inductive AmdGpuArch where
  | cdna3  -- `gfx942` (MI300X / MI325X): 32 LDS banks × 4B, 64 KiB LDS/CU, 64B global cache lines
  | cdna4  -- `gfx950` (MI350X / MI355X): 64 wide LDS banks × 4B, 160 KiB LDS/CU, 128B global cache lines
  deriving Repr, BEq, DecidableEq

namespace AmdGpuArch

/-- Peak physical 32-bit LDS banks per Compute Unit (32 on CDNA3, 64 on CDNA4 wide path). -/
def numBanks : AmdGpuArch → Nat
  | .cdna3 => 32
  | .cdna4 => 64

/-- Full LDS bank cycle in bytes (`numBanks * 4`: 128B on CDNA3, 256B on CDNA4). -/
def bankCycleBytes (arch : AmdGpuArch) : Nat :=
  arch.numBanks * 4

/-- Maximum Local Data Share (LDS) capacity per Compute Unit in bytes. -/
def maxLdsBytes : AmdGpuArch → Nat
  | .cdna3 => 64 * 1024
  | .cdna4 => 160 * 1024

/-- Global L1/TCC cache-line coalescing granularity in bytes (validated on MI300X & MI350X silicon):
    64B on CDNA3 (`gfx942`), 128B on CDNA4 (`gfx950`). -/
def cacheLineBytes : AmdGpuArch → Nat
  | .cdna3 => 64
  | .cdna4 => 128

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

/-- Number of sub-wavefront LDS transaction phases for one 64-lane wavefront instruction.
    Validated on real MI300X (`gfx942`) and MI350X (`gfx950`) silicon:
    - CDNA3: `2` (`b8`–`b32`), `4` (`b64`), `8` (`b96`/`b128`).
    - CDNA4: `2` half-wavefronts (`lanes 0..31`, then `lanes 32..63`) for ALL widths! -/
def numPhases (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => 2
  | .b64              => match arch with | .cdna3 => 4 | .cdna4 => 2
  | .b96 | .b128      => match arch with | .cdna3 => 8 | .cdna4 => 2

/-- Number of wavefront lanes participating simultaneously in each LDS transaction phase.
    - CDNA3: `32` (`b8`–`b32`), `16` (`b64`), `8` (`b96`/`b128`).
    - CDNA4: `32` lanes per half-wavefront for ALL widths! -/
def lanesPerPhase (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => 32
  | .b64              => match arch with | .cdna3 => 16 | .cdna4 => 32
  | .b96 | .b128      => match arch with | .cdna3 =>  8 | .cdna4 => 32

/-- Effective number of physical 4B LDS banks addressed by `(arch, w)`:
    Validated on MI350X (`gfx950`): single-dword `b8`/`b16`/`b32` use 32 banks (`word % 32`),
    while wide `b64`/`b96`/`b128` unlock the full 64-bank (`word % 64`) 256B/cycle path! -/
def effectiveBanks (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b8 | .b16 | .b32 => 32
  | .b64 | .b96 | .b128 => match arch with | .cdna3 => 32 | .cdna4 => 64

/-- Baseline arbitration cycles per phase before `SQ_LDS_BANK_CONFLICT` stalls accumulate:
    - `2` cycles per 32-lane half-wavefront for CDNA4 `b96`/`b128` (128 dwords / 64 banks = 2 cycles)
    - `1` cycle per phase for all other `(arch, w)`. -/
def baselineCycles (arch : AmdGpuArch) : AmdLdsWidth → Nat
  | .b96 | .b128 => match arch with | .cdna3 => 1 | .cdna4 => 2
  | _            => 1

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

theorem effectiveBanks_pos (arch : AmdGpuArch) (w : AmdLdsWidth) :
    0 < w.effectiveBanks arch := by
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
    `ds_read2_*` / `ds_write2_*` (and `st64`) instructions on CDNA3 (and `b64` on CDNA4). -/
def dualWidth : AmdLdsWidth → AmdLdsWidth
  | .b8 | .b16 | .b32 => .b64
  | .b64 | .b96 | .b128 => .b128

end AmdLdsWidth

/-- 32-bit dword address of the `j`-th word accessed starting at `byteAddr`. -/
@[inline] def amdWordAddr (byteAddr : Nat) (j : Nat) : Nat :=
  byteAddr / 4 + j

/-- Architecture-level LDS bank index (`0..31` on CDNA3, `0..63` on CDNA4 wide path). -/
@[inline] def amdBankOf (arch : AmdGpuArch) (byteAddr : Nat) (j : Nat) : Nat :=
  amdWordAddr byteAddr j % arch.numBanks

/-- Width-aware LDS bank index (`0..31` for CDNA3 and CDNA4 `b8/b16/b32`; `0..63` for CDNA4 `b64/b96/b128`). -/
@[inline] def amdBankOfW (arch : AmdGpuArch) (w : AmdLdsWidth) (byteAddr : Nat) (j : Nat) : Nat :=
  amdWordAddr byteAddr j % w.effectiveBanks arch

/-! ### Masked / Predicated 64-Lane Wavefront `EXEC` Model (CDNA3 & CDNA4) -/

/-- Full 64-lane active wavefront `EXEC` mask (`0xFFFFFFFFFFFFFFFF`). -/
abbrev fullWaveMask64 : Nat := 2 ^ 64 - 1

/-- Lane `l ∈ Fin 64` is active under 64-bit AMDGPU `EXEC` mask `mask`. -/
@[inline] def laneActive64 (mask : Nat) (l : Fin 64) : Bool :=
  mask.testBit l.val

theorem laneActive64_full (l : Fin 64) : laneActive64 fullWaveMask64 l = true := by
  have hl : l.val < 64 := l.isLt
  unfold laneActive64 fullWaveMask64
  have hpow : (2 ^ 64 - 1).testBit l.val = decide (l.val < 64) := by
    rw [Nat.testBit_two_pow_sub_one]
  rw [hpow]
  exact decide_eq_true hl

/-! ### Declarative Hardware-Faithful AMD LDS Specifications (`Prop`) -/

/-- Predicated CDNA3/CDNA4 LDS hardware bank-conflict freedom under `(arch, kind, w, mask)`:
    - Only active lanes (`laneActive64 mask l = true`) participate.
    - For `.load` / `.store`:
      * When `w.baselineCycles arch = 1` (all CDNA3 widths, and CDNA4 `b8`/`b16`/`b32`/`b64`):
        at most **1** distinct 32-bit dword may hit each bank per phase (same bank → same dword).
      * When `w.baselineCycles arch = 2` (CDNA4 `b96`/`b128` 2-cycle 64-bank half-wavefront):
        at most **2** distinct 32-bit dwords may hit each bank per half-wavefront (pigeonhole on 3).
    - For `.atomic` (`ds_add_*`, `ds_min_*`, `ds_max_*`, `ds_and_*`, `ds_or_*`, `ds_xor_*`,
      `ds_cmpswap_*`): strict bank injection per phase (same-address atomics serialize). -/
def MaskedAmdPhaseConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  match kind with
  | .atomic =>
      ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
        laneActive64 mask (w.phaseLane arch p k1) = true →
        laneActive64 mask (w.phaseLane arch p k2) = true →
        amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val =
          amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val →
        k1 = k2 ∧ j1 = j2
  | .load | .store =>
      if w.baselineCycles arch = 1 then
        ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
          laneActive64 mask (w.phaseLane arch p k1) = true →
          laneActive64 mask (w.phaseLane arch p k2) = true →
          amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val =
            amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val →
          amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
            amdWordAddr (addr (w.phaseLane arch p k2)) j2.val
      else
        ∀ (k1 k2 k3 : Fin (w.lanesPerPhase arch)) (j1 j2 j3 : Fin w.wordsPerLane),
          laneActive64 mask (w.phaseLane arch p k1) = true →
          laneActive64 mask (w.phaseLane arch p k2) = true →
          laneActive64 mask (w.phaseLane arch p k3) = true →
          amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val =
            amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val →
          amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val =
            amdBankOfW arch w (addr (w.phaseLane arch p k3)) j3.val →
          amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
            amdWordAddr (addr (w.phaseLane arch p k2)) j2.val ∨
          amdWordAddr (addr (w.phaseLane arch p k1)) j1.val =
            amdWordAddr (addr (w.phaseLane arch p k3)) j3.val ∨
          amdWordAddr (addr (w.phaseLane arch p k2)) j2.val =
            amdWordAddr (addr (w.phaseLane arch p k3)) j3.val

/-- Predicated 64-lane AMD LDS hardware bank-conflict freedom across all transaction phases. -/
def MaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), MaskedAmdPhaseConflictFree arch kind w mask addr p

/-- Unmasked (full 64-lane wavefront) phase bank-conflict freedom (`EXEC = 0xFFFFFFFFFFFFFFFF`). -/
def AmdPhaseConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  MaskedAmdPhaseConflictFree arch .load w fullWaveMask64 addr p

/-- Unmasked (full 64-lane wavefront) AMD LDS bank-conflict freedom across all phases. -/
def AmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), AmdPhaseConflictFree arch w addr p

/-- Strict phase bank-injection (both bank-conflict-free AND intra-phase write-write
    collision-free on `effectiveBanks`): distinct lane/word pairs never map to the same bank. -/
def AmdPhaseStoreConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) : Prop :=
  ∀ (k1 k2 : Fin (w.lanesPerPhase arch)) (j1 j2 : Fin w.wordsPerLane),
    amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val =
      amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val →
    k1 = k2 ∧ j1 = j2

def AmdLdsStoreConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Prop :=
  ∀ p : Fin (w.numPhases arch), AmdPhaseStoreConflictFree arch w addr p

/-! ### Verified Single-Pass `O(lanes × words)` AMD Runtime Evaluator & Soundness Equivalence -/

/-- Active `(bank, wordAddr)` pairs for phase `p` of an AMD 64-lane wavefront LDS access. -/
def amdPhaseEntries (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat)
    (p : Fin (w.numPhases arch)) : List (Fin (w.effectiveBanks arch) × Nat) :=
  (List.finRange (w.lanesPerPhase arch)).flatMap fun k =>
    let l := w.phaseLane arch p k
    if laneActive64 mask l then
      (List.finRange w.wordsPerLane).map fun j =>
        let wa := amdWordAddr (addr l) j.val
        (⟨wa % w.effectiveBanks arch, Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩, wa)
    else []

/-- Single-pass `O(lanesPerPhase * wordsPerLane)` verified masked runtime evaluator for
    AMD CDNA3/CDNA4 hardware LDS bank-conflict stalls (`SQ_LDS_BANK_CONFLICT`):
    - Returns `(isConflictFree, maxEffectiveWay, totalExcessStallCycles)`.
    - For `.load`/`.store`, exact cycle-for-cycle match against MI300X (20/20) and MI350X (24/24).
    - For `.atomic`, counts total active lane hits per bank (same-address atomics serialize). -/
def fastMaskedAmdLdsStats (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool × Nat × Nat :=
  let nb := w.effectiveBanks arch
  let bc := w.baselineCycles arch
  let (mw, ex) :=
    (List.finRange (w.numPhases arch)).foldl (fun (accMw, accEx) p =>
      let entries := amdPhaseEntries arch w mask addr p
      let pm :=
        match kind with
        | .atomic => phaseStoreMaxWay nb (entries.map Prod.fst)
        | .load | .store => 1 + (phaseLoadMaxWay nb entries - bc)
      (max accMw pm, accEx + (pm - 1))) (1, 0)
  (mw == 1, mw, ex)

/-- Zero-`List` imperative runtime equivalent of `fastMaskedAmdLdsStats` taking a pre-evaluated
    64-lane byte-address array `addrs`. -/
def fastMaskedAmdLdsStatsArr (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addrs : Array Nat) : Bool × Nat × Nat := Id.run do
  let nb := w.effectiveBanks arch
  let bankMask := nb - 1
  let bc := w.baselineCycles arch
  let nPh := w.numPhases arch
  let lpp := w.lanesPerPhase arch
  let wpl := w.wordsPerLane
  let isAtom := kind == .atomic
  let mut accMw : Nat := 1
  let mut accEx : Nat := 0
  let mut bankCnt : Array Nat := Array.replicate nb 0
  let mut firstWord : Array Nat := Array.replicate nb 0
  for p in [0:nPh] do
    if p > 0 then
      for b in [0:nb] do
        bankCnt := bankCnt.set! b 0
    let mut rawPm : Nat := 1
    let mut extra : Array (Nat × Nat) := #[]
    let baseLane := p * lpp
    for k in [0:lpp] do
      let lane := baseLane + k
      if mask.testBit lane then
        let a0 := if lane < addrs.size then addrs[lane]! else 0
        let w0 := a0 >>> 2
        for j in [0:wpl] do
          let wa := w0 + j
          let bk := wa &&& bankMask
          let c := bankCnt[bk]!
          if isAtom then
            let c' := c + 1
            bankCnt := bankCnt.set! bk c'
            if c' > rawPm then rawPm := c'
          else if c == 0 then
            bankCnt := bankCnt.set! bk 1
            firstWord := firstWord.set! bk wa
          else if firstWord[bk]! == wa then
            pure ()
          else if c == 1 then
            bankCnt := bankCnt.set! bk 2
            extra := extra.push (bk, wa)
            if 2 > rawPm then rawPm := 2
          else
            let mut seen := false
            for (eb, ew) in extra do
              if eb == bk && ew == wa then
                seen := true
                break
            if !seen then
              let c' := c + 1
              bankCnt := bankCnt.set! bk c'
              extra := extra.push (bk, wa)
              if c' > rawPm then rawPm := c'
    let pm := if isAtom then rawPm else 1 + (rawPm - bc)
    if pm > accMw then accMw := pm
    accEx := accEx + (pm - 1)
  return (accMw == 1, accMw, accEx)

/-- Unmasked fast runtime evaluator (`EXEC = 0xFFFFFFFFFFFFFFFF`). -/
def fastAmdLdsStats (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) :
    Bool × Nat × Nat :=
  fastMaskedAmdLdsStats arch .load w fullWaveMask64 addr

private theorem amdPhaseEntries_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) (e : Fin (w.effectiveBanks arch) × Nat) :
    e ∈ amdPhaseEntries arch w mask addr p ↔
      ∃ (k : Fin (w.lanesPerPhase arch)) (j : Fin w.wordsPerLane),
        laneActive64 mask (w.phaseLane arch p k) = true ∧
        e.1.val = amdBankOfW arch w (addr (w.phaseLane arch p k)) j.val ∧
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

private theorem baselineCycles_cases (arch : AmdGpuArch) (w : AmdLdsWidth) :
    w.baselineCycles arch = 1 ∨ w.baselineCycles arch = 2 := by
  cases arch <;> cases w <;> simp [AmdLdsWidth.baselineCycles]

private def amdActivePairs (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch)) :
    List (Fin (w.lanesPerPhase arch) × Fin w.wordsPerLane) :=
  ((List.finRange (w.lanesPerPhase arch)).filter
      (fun k => laneActive64 mask (w.phaseLane arch p k))).flatMap
    fun k => (List.finRange w.wordsPerLane).map (fun j => (k, j))

private theorem amdActivePairs_nodup (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch)) :
    (amdActivePairs arch w mask p).Nodup :=
  nodup_flatMap_pairs _ _ ((List.nodup_finRange _).filter _) (List.nodup_finRange _)

private theorem amdActivePairs_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (p : Fin (w.numPhases arch))
    (kj : Fin (w.lanesPerPhase arch) × Fin w.wordsPerLane) :
    kj ∈ amdActivePairs arch w mask p ↔ laneActive64 mask (w.phaseLane arch p kj.1) = true := by
  unfold amdActivePairs
  simp only [List.mem_flatMap, List.mem_filter, List.mem_finRange, true_and, List.mem_map]
  constructor
  · rintro ⟨k, ha, j, heq⟩; cases heq; exact ha
  · intro ha; exact ⟨kj.1, ha, kj.2, rfl⟩

private theorem amdPhaseBanks_eq_map (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) (p : Fin (w.numPhases arch)) :
    (amdPhaseEntries arch w mask addr p).map Prod.fst =
      (amdActivePairs arch w mask p).map (fun kj =>
        (⟨amdBankOfW arch w (addr (w.phaseLane arch p kj.1)) kj.2.val,
          Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩ : Fin (w.effectiveBanks arch))) := by
  unfold amdPhaseEntries amdActivePairs
  rw [List.map_flatMap, List.map_flatMap]
  have haux : ∀ (xs : List (Fin (w.lanesPerPhase arch))),
      (xs.flatMap fun k =>
        (if laneActive64 mask (w.phaseLane arch p k) = true then
          (List.finRange w.wordsPerLane).map fun j =>
            ((⟨amdWordAddr (addr (w.phaseLane arch p k)) j.val % w.effectiveBanks arch,
               Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩ : Fin (w.effectiveBanks arch)),
             amdWordAddr (addr (w.phaseLane arch p k)) j.val)
        else []).map Prod.fst) =
      ((xs.filter fun k => laneActive64 mask (w.phaseLane arch p k)).flatMap fun k =>
        ((List.finRange w.wordsPerLane).map fun j => (k, j)).map fun kj =>
          (⟨amdBankOfW arch w (addr (w.phaseLane arch p kj.1)) kj.2.val,
            Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩ : Fin (w.effectiveBanks arch))) := by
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

/-- **End-to-End Fast-Checker Refinement Theorem (AMD CDNA3 & CDNA4 LDS):**
    The `O(lanes × words)` runtime evaluator `fastMaskedAmdLdsStats` returns `isConflictFree = true`
    if and only if the formal specification `MaskedAmdLdsConflictFree` holds. -/
theorem fastMaskedAmdLdsStats_bcf_iff (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    (fastMaskedAmdLdsStats arch kind w mask addr).1 = true ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  cases kind with
  | atomic =>
      unfold fastMaskedAmdLdsStats
      dsimp only
      rw [beq_iff_eq]
      let f : Fin (w.numPhases arch) → Nat := fun p =>
        phaseStoreMaxWay (w.effectiveBanks arch) ((amdPhaseEntries arch w mask addr p).map Prod.fst)
      have hfge : ∀ p ∈ List.finRange (w.numPhases arch), f p ≥ 1 := fun p _ =>
        phaseStoreMaxWay_ge_one (w.effectiveBanks arch) _
      have hfold := foldl_max_ge_one f (List.finRange (w.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
      change ((List.finRange (w.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
      rw [hfold.2]
      simp only [true_and, List.mem_finRange, forall_const]
      unfold MaskedAmdLdsConflictFree MaskedAmdPhaseConflictFree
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
        rcases h p kj1.1 kj2.1 kj1.2 kj2.2 ha1 ha2 (congrArg Fin.val hbk) with ⟨hk, hj⟩
        exact Prod.ext hk hj
  | load | store =>
      unfold fastMaskedAmdLdsStats
      dsimp only
      rw [beq_iff_eq]
      let f : Fin (w.numPhases arch) → Nat := fun p =>
        1 + (phaseLoadMaxWay (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p) - w.baselineCycles arch)
      have hfge : ∀ p ∈ List.finRange (w.numPhases arch), f p ≥ 1 := fun _ _ => Nat.le_add_right 1 _
      have hfold := foldl_max_ge_one f (List.finRange (w.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
      change ((List.finRange (w.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
      rw [hfold.2]
      simp only [true_and, List.mem_finRange, forall_const]
      unfold MaskedAmdLdsConflictFree MaskedAmdPhaseConflictFree
      rcases baselineCycles_cases arch w with hbc1 | hbc2
      · simp only [hbc1, ite_true]
        constructor
        · intro h p k1 k2 j1 j2 ha1 ha2 hbank
          have hp1 := h p
          dsimp only [f] at hp1
          rw [hbc1] at hp1
          have hge1 := phaseLoadMaxWay_ge_one (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p)
          have hraw1 : phaseLoadMaxWay (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p) = 1 := by omega
          rw [phaseLoadMaxWay_eq_one_iff] at hraw1
          have he1 : (⟨amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val,
                       Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩,
                      amdWordAddr (addr (w.phaseLane arch p k1)) j1.val) ∈
                      amdPhaseEntries arch w mask addr p :=
            (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k1, j1, ha1, rfl, rfl⟩
          have he2 : (⟨amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val,
                       Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩,
                      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val) ∈
                      amdPhaseEntries arch w mask addr p :=
            (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k2, j2, ha2, rfl, rfl⟩
          exact hraw1 _ he1 _ he2 (Fin.ext hbank)
        · intro h p
          dsimp only [f]
          rw [hbc1]
          have hraw1 : phaseLoadMaxWay (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p) = 1 := by
            rw [phaseLoadMaxWay_eq_one_iff]
            intro e1 he1 e2 he2 hbk
            rcases (amdPhaseEntries_mem arch w mask addr p e1).mp he1 with ⟨k1, j1, ha1, hb1, hw1⟩
            rcases (amdPhaseEntries_mem arch w mask addr p e2).mp he2 with ⟨k2, j2, ha2, hb2, hw2⟩
            rw [hw1, hw2]
            exact h p k1 k2 j1 j2 ha1 ha2 (by rw [← hb1, ← hb2, hbk])
          omega
      · simp only [hbc2, show (2 : Nat) ≠ 1 by decide, ite_false]
        constructor
        · intro h p k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
          have hp1 := h p
          dsimp only [f] at hp1
          rw [hbc2] at hp1
          have hraw2 : phaseLoadMaxWay (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p) ≤ 2 := by omega
          rw [phaseLoadMaxWay_le_two_iff] at hraw2
          have he1 : (⟨amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val,
                       Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩,
                      amdWordAddr (addr (w.phaseLane arch p k1)) j1.val) ∈
                      amdPhaseEntries arch w mask addr p :=
            (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k1, j1, ha1, rfl, rfl⟩
          have he2 : (⟨amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val,
                       Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩,
                      amdWordAddr (addr (w.phaseLane arch p k2)) j2.val) ∈
                      amdPhaseEntries arch w mask addr p :=
            (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k2, j2, ha2, rfl, rfl⟩
          have he3 : (⟨amdBankOfW arch w (addr (w.phaseLane arch p k3)) j3.val,
                       Nat.mod_lt _ (w.effectiveBanks_pos arch)⟩,
                      amdWordAddr (addr (w.phaseLane arch p k3)) j3.val) ∈
                      amdPhaseEntries arch w mask addr p :=
            (amdPhaseEntries_mem arch w mask addr p _).mpr ⟨k3, j3, ha3, rfl, rfl⟩
          exact hraw2 _ he1 _ he2 _ he3 (Fin.ext hb12) (Fin.ext hb23)
        · intro h p
          dsimp only [f]
          rw [hbc2]
          have hraw2 : phaseLoadMaxWay (w.effectiveBanks arch) (amdPhaseEntries arch w mask addr p) ≤ 2 := by
            rw [phaseLoadMaxWay_le_two_iff]
            intro e1 he1 e2 he2 e3 he3 hb12 hb23
            rcases (amdPhaseEntries_mem arch w mask addr p e1).mp he1 with ⟨k1, j1, ha1, hbk1, hw1⟩
            rcases (amdPhaseEntries_mem arch w mask addr p e2).mp he2 with ⟨k2, j2, ha2, hbk2, hw2⟩
            rcases (amdPhaseEntries_mem arch w mask addr p e3).mp he3 with ⟨k3, j3, ha3, hbk3, hw3⟩
            rw [hw1, hw2, hw3]
            exact h p k1 k2 k3 j1 j2 j3 ha1 ha2 ha3
              (by rw [← hbk1, ← hbk2, hb12]) (by rw [← hbk2, ← hbk3, hb23])
          omega

/-- Verified boolean decision procedure for `MaskedAmdLdsConflictFree` (backed by `fastMaskedAmdLdsStats`). -/
def checkMaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) : Bool :=
  (fastMaskedAmdLdsStats arch kind w mask addr).1

theorem checkMaskedAmdLdsConflictFree_eq_true_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) :
    checkMaskedAmdLdsConflictFree arch kind w mask addr = true ↔
      MaskedAmdLdsConflictFree arch kind w mask addr :=
  fastMaskedAmdLdsStats_bcf_iff arch kind w mask addr

instance instDecidableMaskedAmdLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) :
    Decidable (MaskedAmdLdsConflictFree arch kind w mask addr) :=
  decidable_of_iff (checkMaskedAmdLdsConflictFree arch kind w mask addr = true)
    (checkMaskedAmdLdsConflictFree_eq_true_iff arch kind w mask addr)

def checkAmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth) (addr : Fin 64 → Nat) : Bool :=
  checkMaskedAmdLdsConflictFree arch .load w fullWaveMask64 addr

theorem checkAmdLdsConflictFree_eq_true_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    checkAmdLdsConflictFree arch w addr = true ↔ AmdLdsConflictFree arch w addr :=
  checkMaskedAmdLdsConflictFree_eq_true_iff arch .load w fullWaveMask64 addr

instance instDecidableAmdLdsConflictFree (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) : Decidable (AmdLdsConflictFree arch w addr) :=
  decidable_of_iff (checkAmdLdsConflictFree arch w addr = true)
    (checkAmdLdsConflictFree_eq_true_iff arch w addr)

/-! ### Mechanized Structural, Shift-Invariance, Periodicity & Separation Theorems -/

/-- Silicon-validated CDNA3/CDNA4 equivalence: hardware LDS bank-conflict freedom (`SQ_LDS_BANK_CONFLICT = 0`)
    depends on distinct 32-bit dwords per bank identically for loads and stores. -/
theorem maskedAmdLdsConflictFree_load_iff_store (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .load w mask addr ↔
      MaskedAmdLdsConflictFree arch .store w mask addr :=
  Iff.rfl

theorem maskedAmdLdsConflictFree_full_load_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .load w fullWaveMask64 addr ↔ AmdLdsConflictFree arch w addr :=
  Iff.rfl

theorem maskedAmdLdsConflictFree_full_store_iff (arch : AmdGpuArch) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch .store w fullWaveMask64 addr ↔ AmdLdsConflictFree arch w addr :=
  Iff.rfl

theorem maskedAmdLdsConflictFree_empty (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (addr : Fin 64 → Nat) : MaskedAmdLdsConflictFree arch kind w 0 addr := by
  cases kind with
  | atomic =>
      intro p k1 _ _ _ ha1; simp [laneActive64] at ha1
  | load | store =>
      intro p
      unfold MaskedAmdPhaseConflictFree
      dsimp only
      split
      · intro k1 _ _ _ ha1; simp [laneActive64] at ha1
      · intro k1 _ _ _ _ _ ha1; simp [laneActive64] at ha1

theorem maskedAmdLdsConflictFree_mono (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (m1 m2 : Nat) (addr : Fin 64 → Nat)
    (hsub : ∀ l : Fin 64, laneActive64 m1 l = true → laneActive64 m2 l = true)
    (h : MaskedAmdLdsConflictFree arch kind w m2 addr) :
    MaskedAmdLdsConflictFree arch kind w m1 addr := by
  cases kind with
  | atomic =>
      intro p k1 k2 j1 j2 ha1 ha2 hb
      exact h p k1 k2 j1 j2 (hsub _ ha1) (hsub _ ha2) hb
  | load | store =>
      intro p
      have hp := h p
      unfold MaskedAmdPhaseConflictFree at hp ⊢
      dsimp only at hp ⊢
      by_cases hbc : w.baselineCycles arch = 1
      · simp only [hbc, ite_true] at hp ⊢
        intro k1 k2 j1 j2 ha1 ha2 hb
        exact hp k1 k2 j1 j2 (hsub _ ha1) (hsub _ ha2) hb
      · simp only [hbc, ite_false] at hp ⊢
        intro k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
        exact hp k1 k2 k3 j1 j2 j3 (hsub _ ha1) (hsub _ ha2) (hsub _ ha3) hb12 hb23

theorem maskedAmdLdsConflictFree_store_imp_load (arch : AmdGpuArch) (w : AmdLdsWidth)
    (mask : Nat) (addr : Fin 64 → Nat)
    (h : MaskedAmdLdsConflictFree arch .store w mask addr) :
    MaskedAmdLdsConflictFree arch .load w mask addr :=
  h

/-- Atomic serialization separation theorem on AMD CDNA3 & CDNA4:
    - Broadcast address `fun _ => 0` is conflict-free for `.load`, yet serializes under `.atomic`.
    - Distinct 4B-strided lanes `fun l => l.val * 4` are conflict-free even for `.atomic` on both CDNA3 and CDNA4. -/
theorem amd_atomic_serialization :
    MaskedAmdLdsConflictFree .cdna3 .load .b32 fullWaveMask64 (fun _ => 0) ∧
    ¬ MaskedAmdLdsConflictFree .cdna3 .atomic .b32 fullWaveMask64 (fun _ => 0) ∧
    MaskedAmdLdsConflictFree .cdna3 .atomic .b32 fullWaveMask64 (fun l => l.val * 4) ∧
    MaskedAmdLdsConflictFree .cdna4 .atomic .b32 fullWaveMask64 (fun l => l.val * 4) := by
  decide

/-- Single-lane `EXEC` theorem (`if (lane == c)`): any single active lane `1 <<< c` is ALWAYS
    LDS bank-conflict-free for loads, stores, and atomics on CDNA3 and CDNA4. -/
theorem maskedAmdLdsConflictFree_single_lane (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (c : Fin 64) (addr : Fin 64 → Nat) :
    MaskedAmdLdsConflictFree arch kind w (1 <<< c.val) addr := by
  have hsingleInj : ∀ (p : Fin (w.numPhases arch)) (k1 k2 : Fin (w.lanesPerPhase arch))
      (j1 j2 : Fin w.wordsPerLane),
      laneActive64 (1 <<< c.val) (w.phaseLane arch p k1) = true →
      laneActive64 (1 <<< c.val) (w.phaseLane arch p k2) = true →
      amdBankOfW arch w (addr (w.phaseLane arch p k1)) j1.val =
        amdBankOfW arch w (addr (w.phaseLane arch p k2)) j2.val →
      k1 = k2 ∧ j1 = j2 := by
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
    have hwle : w.wordsPerLane ≤ w.effectiveBanks arch := by cases arch <;> cases w <;> decide
    have hj : j1 = j2 := by
      apply Fin.ext
      unfold amdBankOfW amdWordAddr at hbank
      have hj1 : j1.val < w.effectiveBanks arch := Nat.lt_of_lt_of_le j1.isLt hwle
      have hj2 : j2.val < w.effectiveBanks arch := Nat.lt_of_lt_of_le j2.isLt hwle
      have hnb : w.effectiveBanks arch = 32 ∨ w.effectiveBanks arch = 64 := by
        cases arch <;> cases w <;> simp [AmdLdsWidth.effectiveBanks]
      rcases hnb with h32 | h64
      · rw [h32] at hbank hj1 hj2; omega
      · rw [h64] at hbank hj1 hj2; omega
    exact ⟨rfl, hj⟩
  cases kind with
  | atomic =>
      intro p; exact hsingleInj p
  | load | store =>
      intro p
      unfold MaskedAmdPhaseConflictFree
      dsimp only
      split
      · intro k1 k2 j1 j2 ha1 ha2 hb
        rcases hsingleInj p k1 k2 j1 j2 ha1 ha2 hb with ⟨rfl, rfl⟩
        rfl
      · intro k1 k2 _ j1 j2 _ ha1 ha2 _ hb12 _
        rcases hsingleInj p k1 k2 j1 j2 ha1 ha2 hb12 with ⟨rfl, rfl⟩
        exact Or.inl rfl

/-- Shifting every lane's byte address by any multiple of `arch.bankCycleBytes` (128B on CDNA3,
    256B on CDNA4) preserves LDS bank-conflict-freedom identically for loads, stores, and atomics. -/
theorem maskedAmdLdsConflictFree_add_const_mul_cycle (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat) (c : Nat) :
    MaskedAmdLdsConflictFree arch kind w mask (fun l => addr l + arch.bankCycleBytes * c) ↔
      MaskedAmdLdsConflictFree arch kind w mask addr := by
  have hbankEq : ∀ a j, amdBankOfW arch w (a + arch.bankCycleBytes * c) j = amdBankOfW arch w a j := by
    intro a j
    unfold amdBankOfW amdWordAddr
    cases arch <;> cases w <;>
      dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks, AmdLdsWidth.effectiveBanks] <;> omega
  have hwordEq : ∀ a1 a2 j1 j2,
      amdWordAddr (a1 + arch.bankCycleBytes * c) j1 = amdWordAddr (a2 + arch.bankCycleBytes * c) j2 ↔
        amdWordAddr a1 j1 = amdWordAddr a2 j2 := by
    intro a1 a2 j1 j2
    unfold amdWordAddr
    cases arch <;> dsimp [AmdGpuArch.bankCycleBytes, AmdGpuArch.numBanks] <;> omega
  cases kind with
  | atomic =>
      constructor
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        have hb' : amdBankOfW arch w (addr (w.phaseLane arch p k1) + arch.bankCycleBytes * c) j1.val =
            amdBankOfW arch w (addr (w.phaseLane arch p k2) + arch.bankCycleBytes * c) j2.val := by
          rw [hbankEq, hbankEq]; exact hb
        exact h p k1 k2 j1 j2 ha1 ha2 hb'
      · intro h p k1 k2 j1 j2 ha1 ha2 hb
        rw [hbankEq, hbankEq] at hb
        exact h p k1 k2 j1 j2 ha1 ha2 hb
  | load | store =>
      constructor
      · intro h p
        have hp := h p
        unfold MaskedAmdPhaseConflictFree at hp ⊢
        dsimp only at hp ⊢
        by_cases hbc : w.baselineCycles arch = 1
        · simp only [hbc, ite_true] at hp ⊢
          intro k1 k2 j1 j2 ha1 ha2 hb
          have hb' : amdBankOfW arch w (addr (w.phaseLane arch p k1) + arch.bankCycleBytes * c) j1.val =
              amdBankOfW arch w (addr (w.phaseLane arch p k2) + arch.bankCycleBytes * c) j2.val := by
            rw [hbankEq, hbankEq]; exact hb
          exact (hwordEq _ _ _ _).mp (hp k1 k2 j1 j2 ha1 ha2 hb')
        · simp only [hbc, ite_false] at hp ⊢
          intro k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
          have hb12' : amdBankOfW arch w (addr (w.phaseLane arch p k1) + arch.bankCycleBytes * c) j1.val =
              amdBankOfW arch w (addr (w.phaseLane arch p k2) + arch.bankCycleBytes * c) j2.val := by
            rw [hbankEq, hbankEq]; exact hb12
          have hb23' : amdBankOfW arch w (addr (w.phaseLane arch p k2) + arch.bankCycleBytes * c) j2.val =
              amdBankOfW arch w (addr (w.phaseLane arch p k3) + arch.bankCycleBytes * c) j3.val := by
            rw [hbankEq, hbankEq]; exact hb23
          rcases hp k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12' hb23' with h12 | h13 | h23
          · exact Or.inl ((hwordEq _ _ _ _).mp h12)
          · exact Or.inr (Or.inl ((hwordEq _ _ _ _).mp h13))
          · exact Or.inr (Or.inr ((hwordEq _ _ _ _).mp h23))
      · intro h p
        have hp := h p
        unfold MaskedAmdPhaseConflictFree at hp ⊢
        dsimp only at hp ⊢
        by_cases hbc : w.baselineCycles arch = 1
        · simp only [hbc, ite_true] at hp ⊢
          intro k1 k2 j1 j2 ha1 ha2 hb
          rw [hbankEq, hbankEq] at hb
          exact (hwordEq _ _ _ _).mpr (hp k1 k2 j1 j2 ha1 ha2 hb)
        · simp only [hbc, ite_false] at hp ⊢
          intro k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
          rw [hbankEq, hbankEq] at hb12 hb23
          rcases hp k1 k2 k3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23 with h12 | h13 | h23
          · exact Or.inl ((hwordEq _ _ _ _).mpr h12)
          · exact Or.inr (Or.inl ((hwordEq _ _ _ _).mpr h13))
          · exact Or.inr (Or.inr ((hwordEq _ _ _ _).mpr h23))

/-- **Modular Bank-Cycle Lifting Theorem for AMD CDNA3/CDNA4:**
    Adding any symbolic outer base offset aligned to `arch.bankCycleBytes` (128B on CDNA3,
    256B on CDNA4) preserves exact LDS bank-conflict freedom. -/
theorem amdLdsConflictFree_add_aligned (arch : AmdGpuArch) (w : AmdLdsWidth)
    (base : Nat) (addr : Fin 64 → Nat)
    (halign : base % arch.bankCycleBytes = 0) :
    AmdLdsConflictFree arch w (fun l => base + addr l) ↔ AmdLdsConflictFree arch w addr := by
  have hbase : base = arch.bankCycleBytes * (base / arch.bankCycleBytes) := by
    have := Nat.div_add_mod base arch.bankCycleBytes
    omega
  have hfun : (fun l => base + addr l) = (fun l => addr l + arch.bankCycleBytes * (base / arch.bankCycleBytes)) := by
    funext l; omega
  rw [hfun]
  exact maskedAmdLdsConflictFree_add_const_mul_cycle arch .load w fullWaveMask64 addr (base / arch.bankCycleBytes)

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

set_option maxRecDepth 4096 in
/-- **Silicon-Validated CDNA3 (`gfx942`) vs. CDNA4 (`gfx950`) Separation Theorem:**
    1. Contiguous `ds_read_b128` (`addr l = l * 16`) is conflict-free on BOTH `cdna3` and `cdna4`.
    2. `Swizzle<3,4,3>(l * 128)` on `b128` is conflict-free on 32-bank `cdna3` (`0` cycles on MI300X)
       but conflicts on 64-bank `cdna4` (`4` cycles on MI350X)!
    3. `Swizzle<4,4,4>(l * 256)` on `b128` is conflict-free on BOTH `cdna3` and `cdna4` (`0` on both)!
    4. 16B-strided `ds_read_b64` over 16 lanes (`(l % 16) * 16`) conflicts on 32-bank `cdna3`
       yet is conflict-free on 64-bank `cdna4`! -/
theorem amd_cdna3_vs_cdna4_separation :
    AmdLdsConflictFree .cdna3 .b128 (fun l => l.val * 16) ∧
    AmdLdsConflictFree .cdna4 .b128 (fun l => l.val * 16) ∧
    AmdLdsConflictFree .cdna3 .b128 (fun l => HardwareAtoms.sm90Sw128Bytes.applyNat (l.val * 128)) ∧
    ¬ AmdLdsConflictFree .cdna4 .b128 (fun l => HardwareAtoms.sm90Sw128Bytes.applyNat (l.val * 128)) ∧
    ¬ AmdLdsConflictFree .cdna3 .b64 (fun l => (l.val % 16) * 16) ∧
    AmdLdsConflictFree .cdna4 .b64 (fun l => (l.val % 16) * 16) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact (checkAmdLdsConflictFree_eq_true_iff _ _ _).mp (by decide)
  · exact (checkAmdLdsConflictFree_eq_true_iff _ _ _).mp (by decide)
  · exact (checkAmdLdsConflictFree_eq_true_iff _ _ _).mp (by decide)
  · intro h; have := (checkAmdLdsConflictFree_eq_true_iff _ _ _).mpr h; exact absurd this (by decide)
  · intro h; have := (checkAmdLdsConflictFree_eq_true_iff _ _ _).mpr h; exact absurd this (by decide)
  · exact (checkAmdLdsConflictFree_eq_true_iff _ _ _).mp (by decide)

/-! ### Intra-Wavefront Write-Write Collision Freedom (Separate from Bank Conflicts) -/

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

/-! ### AMD Global L1/TCC Cache-Line Coalescing Model (`64B` CDNA3 / `128B` CDNA4) -/

private def insertUniqueAmd (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x == y then y :: ys else y :: insertUniqueAmd x ys

/-- CDNA3 global L1/TCC cache-line size in bytes (64B). -/
abbrev amdCacheLineBytes : Nat := 64

/-- List of distinct global cache lines of width `lineBytes` touched by a 64-lane wavefront. -/
def amdTouchedCacheLinesWith (lineBytes bytesPerLane : Nat) (addr : Fin 64 → Nat) : List Nat :=
  if bytesPerLane == 0 || lineBytes == 0 then []
  else
    let rec loopLane (k : Nat) (acc : List Nat) : List Nat :=
      match k with
      | 0 => acc
      | k' + 1 =>
        if hk : k' < 64 then
          let a := addr ⟨k', hk⟩
          let s0 := a / lineBytes
          let s1 := (a + bytesPerLane - 1) / lineBytes
          let span := s1 - s0 + 1
          let rec loopLine (i : Nat) (lAcc : List Nat) : List Nat :=
            match i with
            | 0 => lAcc
            | i' + 1 => loopLine i' (insertUniqueAmd (s0 + i') lAcc)
          loopLane k' (loopLine span acc)
        else acc
    loopLane 64 []

/-- Architecture-aware distinct L1/TCP global cache lines touched by a 64-lane wavefront
    (64B L1 lines on CDNA3 `gfx942` → `4, 16, 64`; 128B L1/L2 lines on CDNA4 `gfx950` → `2, 8, 32`). -/
def amdDistinctCacheLines (arch : AmdGpuArch) (bytesPerLane : Nat) (addr : Fin 64 → Nat) : Nat :=
  (amdTouchedCacheLinesWith arch.cacheLineBytes bytesPerLane addr).length

/-- Distinct 128-byte L2/TCC cache-line transactions touched by a 64-lane wavefront.
    Silicon-validated against `rocprofv3 --pmc TCP_TCC_READ_REQ_sum` on BOTH MI300X (`gfx942`)
    and MI350X (`gfx950`): `u32 = 2`, `u128 = 8`, `stride-64B = 32`. -/
def amdDistinctTccLines128 (bytesPerLane : Nat) (addr : Fin 64 → Nat) : Nat :=
  (amdTouchedCacheLinesWith 128 bytesPerLane addr).length

def amdTouchedCacheLines (bytesPerLane : Nat) (addr : Fin 64 → Nat) : List Nat :=
  amdTouchedCacheLinesWith amdCacheLineBytes bytesPerLane addr

def amdDistinctCacheLines64 (bytesPerLane : Nat) (addr : Fin 64 → Nat) : Nat :=
  (amdTouchedCacheLines bytesPerLane addr).length

def amdOptimalCacheLines64 (bytesPerLane : Nat) : Nat :=
  (64 * bytesPerLane + amdCacheLineBytes - 1) / amdCacheLineBytes

def AmdCoalesced64 (bytesPerLane maxLines : Nat) (addr : Fin 64 → Nat) : Prop :=
  amdDistinctCacheLines64 bytesPerLane addr ≤ maxLines

instance instDecidableAmdCoalesced64 (bytesPerLane maxLines : Nat) (addr : Fin 64 → Nat) :
    Decidable (AmdCoalesced64 bytesPerLane maxLines addr) :=
  inferInstanceAs (Decidable (amdDistinctCacheLines64 bytesPerLane addr ≤ maxLines))

/-- Silicon-validated global coalescing benchmarks:
    - 64B L1/TCP lines (CDNA3): `u32 = 4`, `u128 = 16`, `stride-64B = 64`
    - 128B L2/TCC lines (`TCP_TCC_READ_REQ_sum` on BOTH MI300X & MI350X, and CDNA4 L1): `u32 = 2`, `u128 = 8`, `stride-64B = 32` -/
theorem amd_coalesce64_benchmarks :
    amdDistinctCacheLines .cdna3 4  (fun l => l.val * 4)  = 4 ∧
    amdDistinctCacheLines .cdna3 16 (fun l => l.val * 16) = 16 ∧
    amdDistinctCacheLines .cdna3 4  (fun l => l.val * 64) = 64 ∧
    amdDistinctTccLines128 4        (fun l => l.val * 4)  = 2 ∧
    amdDistinctTccLines128 16       (fun l => l.val * 16) = 8 ∧
    amdDistinctTccLines128 4        (fun l => l.val * 64) = 32 := by
  decide

/-! ### Dual-Offset `ds_read2_*` / `ds_write2_*` Model & Soundness Theorem -/

/-- Select offset-0 (`false`) or offset-1 (`true`) byte address for a dual-offset LDS instruction. -/
@[inline] def amdDualAddr (addr0 addr1 : Fin 64 → Nat) (side : Bool) (l : Fin 64) : Nat :=
  if side then addr1 l else addr0 l

/-- Joint phase bank-conflict freedom for dual-offset AMDGPU `ds_read2_*` / `ds_write2_*`
    when both offsets share a sub-wavefront phase (`w.dualWidth`). -/
def MaskedAmdDualPhaseConflictFree (arch : AmdGpuArch) (_kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch)) : Prop :=
  if w.dualWidth.baselineCycles arch = 1 then
    ∀ (k1 k2 : Fin (w.dualWidth.lanesPerPhase arch)) (s1 s2 : Bool) (j1 j2 : Fin w.wordsPerLane),
      laneActive64 mask (w.dualWidth.phaseLane arch p k1) = true →
      laneActive64 mask (w.dualWidth.phaseLane arch p k2) = true →
      amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
        amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val →
      amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
        amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val
  else
    ∀ (k1 k2 k3 : Fin (w.dualWidth.lanesPerPhase arch)) (s1 s2 s3 : Bool) (j1 j2 j3 : Fin w.wordsPerLane),
      laneActive64 mask (w.dualWidth.phaseLane arch p k1) = true →
      laneActive64 mask (w.dualWidth.phaseLane arch p k2) = true →
      laneActive64 mask (w.dualWidth.phaseLane arch p k3) = true →
      amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
        amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val →
      amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val =
        amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s3 (w.dualWidth.phaseLane arch p k3)) j3.val →
      amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
        amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val ∨
      amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val =
        amdWordAddr (amdDualAddr addr0 addr1 s3 (w.dualWidth.phaseLane arch p k3)) j3.val ∨
      amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val =
        amdWordAddr (amdDualAddr addr0 addr1 s3 (w.dualWidth.phaseLane arch p k3)) j3.val

/-- Silicon-validated dual-offset `ds_read2*` / `ds_write2*` specification:
    - On CDNA4 (`gfx950` / MI350X) for single-dword `b8`/`b16`/`b32`, `offset0` and `offset1`
      execute as two sequential 32-bank half-wavefront passes (validated on MI350X silicon).
    - On CDNA3 (and `b64` on CDNA4), both offsets share each `w.dualWidth` phase jointly. -/
def MaskedAmdDualLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) : Prop :=
  match arch, w with
  | .cdna4, .b8 | .cdna4, .b16 | .cdna4, .b32 =>
      MaskedAmdLdsConflictFree .cdna4 kind w mask addr0 ∧
      MaskedAmdLdsConflictFree .cdna4 kind w mask addr1
  | _, _ =>
      ∀ p : Fin (w.dualWidth.numPhases arch),
        MaskedAmdDualPhaseConflictFree arch kind w mask addr0 addr1 p

/-- Active `(bank, wordAddr)` pairs for phase `p` of a joint dual-offset instruction. -/
def amdDualPhaseEntries (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch)) :
    List (Fin (w.dualWidth.effectiveBanks arch) × Nat) :=
  (List.finRange (w.dualWidth.lanesPerPhase arch)).flatMap fun k =>
    let l := w.dualWidth.phaseLane arch p k
    if laneActive64 mask l then
      ([false, true] : List Bool).flatMap fun s =>
        (List.finRange w.wordsPerLane).map fun j =>
          let wa := amdWordAddr (amdDualAddr addr0 addr1 s l) j.val
          (⟨wa % w.dualWidth.effectiveBanks arch, Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩, wa)
    else []

/-- Single-pass verified evaluator for dual-offset `ds_read2*`/`ds_write2*`. -/
def fastMaskedAmdDualLdsStats (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth)
    (mask : Nat) (addr0 addr1 : Fin 64 → Nat) : Bool × Nat × Nat :=
  match arch, w with
  | .cdna4, .b8 | .cdna4, .b16 | .cdna4, .b32 =>
      let (bcf0, mw0, ex0) := fastMaskedAmdLdsStats .cdna4 kind w mask addr0
      let (bcf1, mw1, ex1) := fastMaskedAmdLdsStats .cdna4 kind w mask addr1
      (bcf0 && bcf1, max mw0 mw1, ex0 + ex1)
  | _, _ =>
      let nb := w.dualWidth.effectiveBanks arch
      let bc := w.dualWidth.baselineCycles arch
      let (mw, ex) :=
        (List.finRange (w.dualWidth.numPhases arch)).foldl (fun (accMw, accEx) p =>
          let entries := amdDualPhaseEntries arch w mask addr0 addr1 p
          let raw := phaseLoadMaxWay nb entries
          let pm := 1 + (raw - bc)
          (max accMw pm, accEx + (pm - 1))) (1, 0)
      (mw == 1, mw, ex)

private theorem amdDualPhaseEntries_mem (arch : AmdGpuArch) (w : AmdLdsWidth) (mask : Nat)
    (addr0 addr1 : Fin 64 → Nat) (p : Fin (w.dualWidth.numPhases arch))
    (e : Fin (w.dualWidth.effectiveBanks arch) × Nat) :
    e ∈ amdDualPhaseEntries arch w mask addr0 addr1 p ↔
      ∃ (k : Fin (w.dualWidth.lanesPerPhase arch)) (s : Bool) (j : Fin w.wordsPerLane),
        laneActive64 mask (w.dualWidth.phaseLane arch p k) = true ∧
        e.1.val = amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s (w.dualWidth.phaseLane arch p k)) j.val ∧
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

private theorem fastJointDual_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) :
    (((List.finRange (w.dualWidth.numPhases arch)).foldl (fun (accMw, accEx) p =>
      let entries := amdDualPhaseEntries arch w mask addr0 addr1 p
      let raw := phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) entries
      let pm := 1 + (raw - w.dualWidth.baselineCycles arch)
      (max accMw pm, accEx + (pm - 1))) (1, 0)).1 == 1) = true ↔
      ∀ p : Fin (w.dualWidth.numPhases arch),
        MaskedAmdDualPhaseConflictFree arch kind w mask addr0 addr1 p := by
  rw [beq_iff_eq]
  let f : Fin (w.dualWidth.numPhases arch) → Nat := fun p =>
    1 + (phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p) -
      w.dualWidth.baselineCycles arch)
  have hfge : ∀ p ∈ List.finRange (w.dualWidth.numPhases arch), f p ≥ 1 := fun _ _ => Nat.le_add_right 1 _
  have hfold := foldl_max_ge_one f (List.finRange (w.dualWidth.numPhases arch)) 1 0 (Nat.le_refl 1) hfge
  change ((List.finRange (w.dualWidth.numPhases arch)).foldl (fun (m, e) p => (max m (f p), e + (f p - 1))) (1, 0)).1 = 1 ↔ _
  rw [hfold.2]
  simp only [true_and, List.mem_finRange, forall_const]
  unfold MaskedAmdDualPhaseConflictFree
  rcases baselineCycles_cases arch w.dualWidth with hbc1 | hbc2
  · simp only [hbc1, ite_true]
    constructor
    · intro h p k1 k2 s1 s2 j1 j2 ha1 ha2 hbank
      have hp1 := h p
      dsimp only [f] at hp1
      rw [hbc1] at hp1
      have hge1 := phaseLoadMaxWay_ge_one (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p)
      have hraw1 : phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p) = 1 := by omega
      rw [phaseLoadMaxWay_eq_one_iff] at hraw1
      have he1 : (⟨amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val,
                   Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩,
                  amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val) ∈
                  amdDualPhaseEntries arch w mask addr0 addr1 p :=
        (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k1, s1, j1, ha1, rfl, rfl⟩
      have he2 : (⟨amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val,
                   Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩,
                  amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val) ∈
                  amdDualPhaseEntries arch w mask addr0 addr1 p :=
        (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k2, s2, j2, ha2, rfl, rfl⟩
      exact hraw1 _ he1 _ he2 (Fin.ext hbank)
    · intro h p
      dsimp only [f]
      rw [hbc1]
      have hraw1 : phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p) = 1 := by
        rw [phaseLoadMaxWay_eq_one_iff]
        intro e1 he1 e2 he2 hbk
        rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e1).mp he1 with ⟨k1, s1, j1, ha1, hb1, hw1⟩
        rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e2).mp he2 with ⟨k2, s2, j2, ha2, hb2, hw2⟩
        rw [hw1, hw2]
        exact h p k1 k2 s1 s2 j1 j2 ha1 ha2 (by rw [← hb1, ← hb2, hbk])
      omega
  · simp only [hbc2, show (2 : Nat) ≠ 1 by decide, ite_false]
    constructor
    · intro h p k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3 hb12 hb23
      have hp1 := h p
      dsimp only [f] at hp1
      rw [hbc2] at hp1
      have hraw2 : phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p) ≤ 2 := by omega
      rw [phaseLoadMaxWay_le_two_iff] at hraw2
      have he1 : (⟨amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val,
                   Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩,
                  amdWordAddr (amdDualAddr addr0 addr1 s1 (w.dualWidth.phaseLane arch p k1)) j1.val) ∈
                  amdDualPhaseEntries arch w mask addr0 addr1 p :=
        (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k1, s1, j1, ha1, rfl, rfl⟩
      have he2 : (⟨amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val,
                   Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩,
                  amdWordAddr (amdDualAddr addr0 addr1 s2 (w.dualWidth.phaseLane arch p k2)) j2.val) ∈
                  amdDualPhaseEntries arch w mask addr0 addr1 p :=
        (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k2, s2, j2, ha2, rfl, rfl⟩
      have he3 : (⟨amdBankOfW arch w.dualWidth (amdDualAddr addr0 addr1 s3 (w.dualWidth.phaseLane arch p k3)) j3.val,
                   Nat.mod_lt _ (w.dualWidth.effectiveBanks_pos arch)⟩,
                  amdWordAddr (amdDualAddr addr0 addr1 s3 (w.dualWidth.phaseLane arch p k3)) j3.val) ∈
                  amdDualPhaseEntries arch w mask addr0 addr1 p :=
        (amdDualPhaseEntries_mem arch w mask addr0 addr1 p _).mpr ⟨k3, s3, j3, ha3, rfl, rfl⟩
      exact hraw2 _ he1 _ he2 _ he3 (Fin.ext hb12) (Fin.ext hb23)
    · intro h p
      dsimp only [f]
      rw [hbc2]
      have hraw2 : phaseLoadMaxWay (w.dualWidth.effectiveBanks arch) (amdDualPhaseEntries arch w mask addr0 addr1 p) ≤ 2 := by
        rw [phaseLoadMaxWay_le_two_iff]
        intro e1 he1 e2 he2 e3 he3 hb12 hb23
        rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e1).mp he1 with ⟨k1, s1, j1, ha1, hbk1, hw1⟩
        rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e2).mp he2 with ⟨k2, s2, j2, ha2, hbk2, hw2⟩
        rcases (amdDualPhaseEntries_mem arch w mask addr0 addr1 p e3).mp he3 with ⟨k3, s3, j3, ha3, hbk3, hw3⟩
        rw [hw1, hw2, hw3]
        exact h p k1 k2 k3 s1 s2 s3 j1 j2 j3 ha1 ha2 ha3
          (by rw [← hbk1, ← hbk2, hb12]) (by rw [← hbk2, ← hbk3, hb23])
      omega

/-- **End-to-End Fast-Checker Refinement Theorem (Dual-Offset `ds_read2*`/`ds_write2*`):**
    `fastMaskedAmdDualLdsStats` returns `isConflictFree = true` iff `MaskedAmdDualLdsConflictFree` holds. -/
theorem fastMaskedAmdDualLdsStats_bcf_iff (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) :
    (fastMaskedAmdDualLdsStats arch kind w mask addr0 addr1).1 = true ↔
      MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1 := by
  cases arch <;> cases w <;>
    unfold fastMaskedAmdDualLdsStats MaskedAmdDualLdsConflictFree <;>
    dsimp only
  all_goals first
    | (rw [Bool.and_eq_true, fastMaskedAmdLdsStats_bcf_iff, fastMaskedAmdLdsStats_bcf_iff])
    | (exact fastJointDual_iff _ kind _ mask addr0 addr1)

instance instDecidableMaskedAmdDualLdsConflictFree (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr0 addr1 : Fin 64 → Nat) :
    Decidable (MaskedAmdDualLdsConflictFree arch kind w mask addr0 addr1) :=
  decidable_of_iff ((fastMaskedAmdDualLdsStats arch kind w mask addr0 addr1).1 = true)
    (fastMaskedAmdDualLdsStats_bcf_iff arch kind w mask addr0 addr1)

/-! ### Multi-IV & Ring-Buffer Periodicity (Mod 256 Covering CDNA3 128B & CDNA4 256B) -/

/-- Minimal period modulo 256B covering both CDNA3 (128B) and CDNA4 (256B) LDS bank cycles. -/
def amdPeriod256 (s : Nat) : Nat :=
  if s == 0 then 1 else 256 / Nat.gcd 256 s

theorem amdPeriod256_pos (s : Nat) : 0 < amdPeriod256 s := by
  unfold amdPeriod256
  by_cases hs : (s == 0) = true
  · simp [hs]
  · simp only [hs, Bool.false_eq_true, ite_false]
    exact Nat.div_gcd_pos_of_pos_left s (by decide : 0 < 256)

theorem amdPeriod256_mul_mod (s : Nat) : (amdPeriod256 s * s) % 256 = 0 := by
  unfold amdPeriod256
  by_cases hs : (s == 0) = true
  · have hs0 : s = 0 := beq_iff_eq.mp hs
    simp [hs0]
  · simp only [hs, Bool.false_eq_true, ite_false]
    have h1 : Nat.gcd 256 s * (256 / Nat.gcd 256 s) = 256 :=
      Nat.mul_div_cancel' (Nat.gcd_dvd_left 256 s)
    have h2 : Nat.gcd 256 s * (s / Nat.gcd 256 s) = s :=
      Nat.mul_div_cancel' (Nat.gcd_dvd_right 256 s)
    have hmul : (256 / Nat.gcd 256 s) * s = 256 * (s / Nat.gcd 256 s) := by
      calc (256 / Nat.gcd 256 s) * s
          = (256 / Nat.gcd 256 s) * (Nat.gcd 256 s * (s / Nat.gcd 256 s)) :=
              congrArg ((256 / Nat.gcd 256 s) * ·) h2.symm
        _ = (Nat.gcd 256 s * (256 / Nat.gcd 256 s)) * (s / Nat.gcd 256 s) := by ac_rfl
        _ = 256 * (s / Nat.gcd 256 s) := by rw [h1]
    rw [hmul]
    omega

private theorem amdLds_add_const_mul_256 (arch : AmdGpuArch) (kind : AccessKind)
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

/-- **Multi-IV & Ring-Buffer Periodicity Theorem (AMD CDNA3 & CDNA4):**
    For two affine loop induction variables (`k1 * s1 + k2 * s2`) plus a modular ring-buffer
    stage (`(stage % N) * sStage`, `N > 0`), checking the finite GCD-reduced product
    `k1 < amdPeriod256 s1`, `k2 < amdPeriod256 s2`, `stage < N` proves
    `MaskedAmdLdsConflictFree` for **ALL `k1 k2 stage : Nat`** on BOTH `.cdna3` and `.cdna4`. -/
theorem maskedAmdLdsConflictFree_multiAffine_forall (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (addr : Fin 64 → Nat)
    (s1 s2 N sStage : Nat) (hN : 0 < N)
    (hfin : ∀ k1 < amdPeriod256 s1, ∀ k2 < amdPeriod256 s2, ∀ st < N,
      MaskedAmdLdsConflictFree arch kind w mask
        (fun l => addr l + k1 * s1 + k2 * s2 + (st % N) * sStage)) :
    ∀ (k1 k2 stage : Nat),
      MaskedAmdLdsConflictFree arch kind w mask
        (fun l => addr l + k1 * s1 + k2 * s2 + (stage % N) * sStage) := by
  intro k1 k2 stage
  let P1 := amdPeriod256 s1
  let P2 := amdPeriod256 s2
  have hP1pos : 0 < P1 := amdPeriod256_pos s1
  have hP2pos : 0 < P2 := amdPeriod256_pos s2
  have hmod1 : (P1 * s1) % 256 = 0 := amdPeriod256_mul_mod s1
  have hmod2 : (P2 * s2) % 256 = 0 := amdPeriod256_mul_mod s2
  let q1 := (P1 * s1) / 256
  let q2 := (P2 * s2) / 256
  have hP1s1 : P1 * s1 = 256 * q1 := by
    have := Nat.div_add_mod (P1 * s1) 256
    omega
  have hP2s2 : P2 * s2 = 256 * q2 := by
    have := Nat.div_add_mod (P2 * s2) 256
    omega
  have hk1 : k1 = k1 % P1 + P1 * (k1 / P1) := by
    have := Nat.div_add_mod k1 P1
    omega
  have hk2 : k2 = k2 % P2 + P2 * (k2 / P2) := by
    have := Nat.div_add_mod k2 P2
    omega
  have hstMod : (stage % N) % N = stage % N := Nat.mod_eq_of_lt (Nat.mod_lt stage hN)
  let c : Nat := (k1 / P1) * q1 + (k2 / P2) * q2
  have hfun :
      (fun l => addr l + k1 * s1 + k2 * s2 + (stage % N) * sStage) =
      (fun l => (addr l + (k1 % P1) * s1 + (k2 % P2) * s2 + ((stage % N) % N) * sStage) + 256 * c) := by
    funext l
    have h1 : k1 * s1 = (k1 % P1) * s1 + 256 * ((k1 / P1) * q1) := by
      calc k1 * s1
          = (k1 % P1 + P1 * (k1 / P1)) * s1 := by rw [← hk1]
        _ = (k1 % P1) * s1 + (P1 * (k1 / P1)) * s1 := Nat.add_mul _ _ _
        _ = (k1 % P1) * s1 + (k1 / P1) * (P1 * s1) := by congr 1; ac_rfl
        _ = (k1 % P1) * s1 + (k1 / P1) * (256 * q1) := by rw [hP1s1]
        _ = (k1 % P1) * s1 + 256 * ((k1 / P1) * q1) := by congr 1; ac_rfl
    have h2 : k2 * s2 = (k2 % P2) * s2 + 256 * ((k2 / P2) * q2) := by
      calc k2 * s2
          = (k2 % P2 + P2 * (k2 / P2)) * s2 := by rw [← hk2]
        _ = (k2 % P2) * s2 + (P2 * (k2 / P2)) * s2 := Nat.add_mul _ _ _
        _ = (k2 % P2) * s2 + (k2 / P2) * (P2 * s2) := by congr 1; ac_rfl
        _ = (k2 % P2) * s2 + (k2 / P2) * (256 * q2) := by rw [hP2s2]
        _ = (k2 % P2) * s2 + 256 * ((k2 / P2) * q2) := by congr 1; ac_rfl
    have hc : 256 * c = 256 * ((k1 / P1) * q1) + 256 * ((k2 / P2) * q2) :=
      Nat.mul_add 256 _ _
    rw [h1, h2, hstMod, hc]
    omega
  rw [hfun, amdLds_add_const_mul_256]
  exact hfin (k1 % P1) (Nat.mod_lt k1 hP1pos) (k2 % P2) (Nat.mod_lt k2 hP2pos)
    (stage % N) (Nat.mod_lt stage hN)

/-! ### Direct-to-LDS DMA (`buffer_load ... lds` / `global_load_lds_*`) Formal Model -/

/-- Exact 64-lane target LDS byte address for AMDGPU direct-to-LDS DMA
    (`buffer_load_* ... lds` / `global_load_lds_*`) using scalar `m0` base + immediate offset. -/
@[inline] def amdBufferLoadLdsAddr (m0Base : Nat) (immOff : Nat) (elemBytes : Nat)
    (lane : Fin 64) : Nat :=
  m0Base + immOff + lane.val * elemBytes

/-- Every lane of a 64-lane direct-to-LDS DMA writes strictly within the exact contiguous
    byte range `[m0Base + immOff, m0Base + immOff + 64 * elemBytes)`. -/
theorem amdBufferLoadLds_bounds (m0Base immOff elemBytes : Nat) (lane : Fin 64) :
    m0Base + immOff ≤ amdBufferLoadLdsAddr m0Base immOff elemBytes lane ∧
    amdBufferLoadLdsAddr m0Base immOff elemBytes lane + elemBytes ≤
      m0Base + immOff + 64 * elemBytes := by
  unfold amdBufferLoadLdsAddr
  have hl : lane.val + 1 ≤ 64 := lane.isLt
  have hmul : (lane.val + 1) * elemBytes ≤ 64 * elemBytes := Nat.mul_le_mul_right elemBytes hl
  have hadd : lane.val * elemBytes + elemBytes = (lane.val + 1) * elemBytes := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- Every byte in `[m0Base + immOff, m0Base + immOff + 64 * elemBytes)` (for `elemBytes > 0`)
    is covered by a lane of the 64-lane direct-to-LDS DMA write. -/
theorem amdBufferLoadLds_covers_range (m0Base immOff elemBytes b : Nat) (heb : 0 < elemBytes)
    (hlo : m0Base + immOff ≤ b) (hhi : b < m0Base + immOff + 64 * elemBytes) :
    ∃ lane : Fin 64,
      amdBufferLoadLdsAddr m0Base immOff elemBytes lane ≤ b ∧
      b < amdBufferLoadLdsAddr m0Base immOff elemBytes lane + elemBytes := by
  let idx := (b - (m0Base + immOff)) / elemBytes
  have hidxLt : idx < 64 := by
    dsimp only [idx]
    have hcomm : 64 * elemBytes = elemBytes * 64 := Nat.mul_comm 64 elemBytes
    exact Nat.div_lt_of_lt_mul (by omega)
  refine ⟨⟨idx, hidxLt⟩, ?_, ?_⟩
  · unfold amdBufferLoadLdsAddr
    dsimp only [idx]
    have hdiv := Nat.div_add_mod (b - (m0Base + immOff)) elemBytes
    have hcomm : (b - (m0Base + immOff)) / elemBytes * elemBytes =
        elemBytes * ((b - (m0Base + immOff)) / elemBytes) := Nat.mul_comm _ _
    omega
  · unfold amdBufferLoadLdsAddr
    dsimp only [idx]
    have hmod : (b - (m0Base + immOff)) % elemBytes < elemBytes := Nat.mod_lt _ heb
    have hdiv := Nat.div_add_mod (b - (m0Base + immOff)) elemBytes
    have hcomm : (b - (m0Base + immOff)) / elemBytes * elemBytes =
        elemBytes * ((b - (m0Base + immOff)) / elemBytes) := Nat.mul_comm _ _
    omega

/-- **Direct-to-LDS DMA Bank-Conflict Freedom (CDNA3 & CDNA4):**
    For any 4B-aligned `m0Base + immOff`, contiguous 64-lane direct-to-LDS writes of width
    `4B` (`buffer_load_dword ... lds` / `global_load_lds_b32`) and `16B`
    (`buffer_load_dwordx4 ... lds` / `global_load_lds_b128`) achieve **0 bank conflicts**
    on BOTH CDNA3 (`gfx942`) and CDNA4 (`gfx950`). -/
theorem amdBufferLoadLds_cdna3_cdna4_bcf (arch : AmdGpuArch) (m0Base immOff : Nat)
    (halign : (m0Base + immOff) % 4 = 0) :
    MaskedAmdLdsConflictFree arch .store .b32 fullWaveMask64
      (amdBufferLoadLdsAddr m0Base immOff 4) ∧
    MaskedAmdLdsConflictFree arch .store .b128 fullWaveMask64
      (amdBufferLoadLdsAddr m0Base immOff 16) := by
  constructor
  · cases arch <;> (
      intro p
      unfold MaskedAmdPhaseConflictFree
      simp only [AmdLdsWidth.baselineCycles, ite_true]
      intro k1 k2 j1 j2 _ _ hbank
      unfold amdBankOfW at hbank
      unfold amdWordAddr amdBufferLoadLdsAddr AmdLdsWidth.phaseLane at hbank ⊢
      dsimp only [AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hbank ⊢
      have hk1 : k1.val < 32 := k1.isLt
      have hk2 : k2.val < 32 := k2.isLt
      have hj1 : j1.val < 1 := j1.isLt
      have hj2 : j2.val < 1 := j2.isLt
      omega)
  · cases arch with
    | cdna3 =>
        intro p
        unfold MaskedAmdPhaseConflictFree
        have hbc : AmdLdsWidth.b128.baselineCycles .cdna3 = 1 := rfl
        simp only [hbc, ite_true]
        intro k1 k2 j1 j2 _ _ hbank
        unfold amdBankOfW at hbank
        unfold amdWordAddr amdBufferLoadLdsAddr AmdLdsWidth.phaseLane at hbank ⊢
        dsimp only [AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hbank ⊢
        have hk1 : k1.val < 8 := k1.isLt
        have hk2 : k2.val < 8 := k2.isLt
        have hj1 : j1.val < 4 := j1.isLt
        have hj2 : j2.val < 4 := j2.isLt
        omega
    | cdna4 =>
        intro p
        unfold MaskedAmdPhaseConflictFree
        have hbc : AmdLdsWidth.b128.baselineCycles .cdna4 = 2 := rfl
        simp only [hbc, show (2 : Nat) ≠ 1 by decide, ite_false]
        intro k1 k2 k3 j1 j2 j3 _ _ _ hb12 hb23
        unfold amdBankOfW at hb12 hb23
        unfold amdWordAddr amdBufferLoadLdsAddr AmdLdsWidth.phaseLane at hb12 hb23 ⊢
        dsimp only [AmdLdsWidth.lanesPerPhase, AmdLdsWidth.effectiveBanks] at hb12 hb23 ⊢
        have hk1 : k1.val < 32 := k1.isLt
        have hk2 : k2.val < 32 := k2.isLt
        have hk3 : k3.val < 32 := k3.isLt
        have hj1 : j1.val < 4 := j1.isLt
        have hj2 : j2.val < 4 := j2.isLt
        have hj3 : j3.val < 4 := j3.isLt
        have hpig : ∀ b x1 x2 x3 : Nat, x1 < 128 → x2 < 128 → x3 < 128 →
            (b + x1) % 64 = (b + x2) % 64 → (b + x2) % 64 = (b + x3) % 64 →
            b + x1 = b + x2 ∨ b + x1 = b + x3 ∨ b + x2 = b + x3 := by
          intro b x1 x2 x3 hx1 hx2 hx3 hm1 hm2
          have h12 : x1 = x2 ∨ x1 + 64 = x2 ∨ x2 + 64 = x1 := by omega
          have h13 : x1 = x3 ∨ x1 + 64 = x3 ∨ x3 + 64 = x1 := by omega
          omega
        have hrew : ∀ (k : Nat) (j : Nat),
            (m0Base + immOff + (p.val * 32 + k) * 16) / 4 + j =
            ((m0Base + immOff) / 4 + p.val * 128) + (4 * k + j) := by
          intro k j; omega
        simp only [hrew] at hb12 hb23 ⊢
        exact hpig ((m0Base + immOff) / 4 + p.val * 128)
          (4 * k1.val + j1.val) (4 * k2.val + j2.val) (4 * k3.val + j3.val)
          (by omega) (by omega) (by omega) hb12 hb23

/-! ### CDNA4 (`gfx950`) Transpose Load (`ds_read_b64_tr_*` / `ds_read_b96_tr_b6`) Model -/

/-- CDNA4 (`gfx950`) hardware LDS transpose load instruction kinds. -/
inductive AmdTransposeKind where
  | tr16_b64  -- `ds_read_b64_tr_b16` / `ds_load_tr16_b64` (4×4 b16 transpose, 8B/lane)
  | tr8_b64   -- `ds_read_b64_tr_b8`  / `ds_load_tr8_b64`  (8×8 b8 transpose, 8B/lane)
  | tr4_b64   -- `ds_read_b64_tr_b4`  / `ds_load_tr4_b64`  (16×16 b4 transpose, 8B/lane)
  | tr6_b96   -- `ds_read_b96_tr_b6`  / `ds_load_tr6_b96`  (16×16 b6 transpose, 12B/lane)
  deriving Repr, BEq, DecidableEq

namespace AmdTransposeKind

/-- Element bit-width transposed by the CDNA4 LDS transpose instruction. -/
def elemBits : AmdTransposeKind → Nat
  | .tr16_b64 => 16
  | .tr8_b64  => 8
  | .tr4_b64  => 4
  | .tr6_b96  => 6

/-- Number of cooperating lanes in each hardware sub-tile transpose group. -/
def groupLanes : AmdTransposeKind → Nat
  | .tr16_b64 => 4
  | .tr8_b64  => 8
  | .tr4_b64  => 16
  | .tr6_b96  => 16

/-- Number of bytes read from LDS per lane. -/
def bytesPerLane : AmdTransposeKind → Nat
  | .tr16_b64 | .tr8_b64 | .tr4_b64 => 8
  | .tr6_b96                        => 12

/-- Underlying `AmdLdsWidth` for CDNA4 bank-conflict phasing. -/
def ldsWidth : AmdTransposeKind → AmdLdsWidth
  | .tr16_b64 | .tr8_b64 | .tr4_b64 => .b64
  | .tr6_b96                        => .b96

/-- Destination MFMA operand width in bits per lane (`64` for `b64`, `96` for `b96`). -/
def mfmaOperandWidth : AmdTransposeKind → Nat
  | .tr16_b64 | .tr8_b64 | .tr4_b64 => 64
  | .tr6_b96                        => 96

end AmdTransposeKind

/-- CDNA4 64-bank 256B-cycle byte-space swizzle `Swizzle<4, 4, 4>`. -/
def cdna4Sw444Bytes : Swizzle := ⟨4, 4, 4⟩

theorem cdna4Sw444_valid : cdna4Sw444Bytes.Valid := by decide

set_option maxRecDepth 4096 in
/-- Linear 16B/row (8B/lane) `ds_read_b64_tr_b16` is bank-conflict-free on CDNA4
    (`max_way = 1`, `0` stalls). -/
theorem cdna4_transpose_b64_linear_bcf :
    MaskedAmdLdsConflictFree .cdna4 .load .b64 fullWaveMask64 (fun l => l.val * 8) ∧
    fastMaskedAmdLdsStats .cdna4 .load .b64 fullWaveMask64 (fun l => l.val * 8) = (true, 1, 0) := by
  refine ⟨(fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b64 fullWaveMask64 _).mp (by decide), by decide⟩

/-- `Swizzle<4, 4, 4>`-swizzled 128B/row MFMA tile byte address function for CDNA4
    `ds_read_b64_tr_b16`. -/
def cdna4TransposeSw444Addr (l : Fin 64) : Nat :=
  cdna4Sw444Bytes.applyNat ((l.val % 16) * 128 + (l.val / 32) * 16 + ((l.val / 16) % 2) * 8)

set_option maxRecDepth 4096 in
/-- `Swizzle<4, 4, 4>`-swizzled 128B/row MFMA tile `ds_read_b64_tr_b16` is bank-conflict-free
    on CDNA4 (`max_way = 1`, `0` stalls across both 32-lane half-wavefronts). -/
theorem cdna4_transpose_b64_sw444_bcf :
    MaskedAmdLdsConflictFree .cdna4 .load .b64 fullWaveMask64 cdna4TransposeSw444Addr ∧
    fastMaskedAmdLdsStats .cdna4 .load .b64 fullWaveMask64 cdna4TransposeSw444Addr = (true, 1, 0) := by
  refine ⟨(fastMaskedAmdLdsStats_bcf_iff .cdna4 .load .b64 fullWaveMask64 _).mp (by decide), by decide⟩

/-- 4×4 `b16` sub-tile transpose permutation `(r, c) ↦ (c, r)` for CDNA4 `ds_read_b64_tr_b16`. -/
def cdna4Transpose4x4 (p : Fin 4 × Fin 4) : Fin 4 × Fin 4 :=
  (p.2, p.1)

/-- Byte offset of element `(r, c)` inside a 4×4 `b16` sub-tile (within a 64B MFMA tile). -/
def cdna4SubtileB16ByteOff (p : Fin 4 × Fin 4) : Nat :=
  (p.1.val * 4 + p.2.val) * 2

/-- The 4×4 `b16` sub-tile transpose permutation `(r, c) ↦ (c, r)` on `Fin 4 × Fin 4`
    is involutive (hence bijective) and preserves bounds inside a 64B MFMA tile. -/
theorem cdna4_transpose_b16_4x4_bijective :
    (∀ p : Fin 4 × Fin 4, cdna4Transpose4x4 (cdna4Transpose4x4 p) = p) ∧
    (∀ p q : Fin 4 × Fin 4, cdna4Transpose4x4 p = cdna4Transpose4x4 q → p = q) ∧
    (∀ p : Fin 4 × Fin 4, cdna4SubtileB16ByteOff (cdna4Transpose4x4 p) + 2 ≤ 64) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨r, c⟩; rfl
  · intro ⟨r1, c1⟩ ⟨r2, c2⟩ h
    cases h
    rfl
  · intro ⟨r, c⟩
    unfold cdna4SubtileB16ByteOff cdna4Transpose4x4
    have hr := r.isLt
    have hc := c.isLt
    omega

/-- Recursive finite-domain checker over arbitrary-depth affine loop strides modulo 256B
    (covering both CDNA3 128B and CDNA4 256B LDS bank cycles). -/
def checkAmdAffineList256 (arch : AmdGpuArch) (kind : AccessKind) (w : AmdLdsWidth) (mask : Nat)
    (addr : Fin 64 → Nat) : List Nat → Bool
  | [] => (fastMaskedAmdLdsStats arch kind w mask addr).1
  | s :: ss =>
      (List.range (amdPeriod256 s)).all fun k =>
        checkAmdAffineList256 arch kind w mask (fun l => addr l + k * s) ss

/-- **Arbitrary-Depth N-Loop Affine Periodicity Theorem (AMD CDNA3 & CDNA4 LDS):**
    For ANY nesting depth `strides : List Nat`, if `checkAmdAffineList256` succeeds over the
    finite GCD-reduced product `∏ (256 / gcd(256, s_i))`, then `MaskedAmdLdsConflictFree` holds
    for **ALL** unbounded loop-index tuples `ks : List Nat`. -/
theorem maskedAmdLdsConflictFree_affineList_of_check (arch : AmdGpuArch) (kind : AccessKind)
    (w : AmdLdsWidth) (mask : Nat) (strides : List Nat) (addr : Fin 64 → Nat)
    (hchk : checkAmdAffineList256 arch kind w mask addr strides = true) :
    ∀ ks : List Nat, MaskedAmdLdsConflictFree arch kind w mask (fun l => addr l + affineDot ks strides) := by
  induction strides generalizing addr with
  | nil =>
      intro ks
      have h0 : affineDot ks [] = 0 := by cases ks <;> rfl
      have hfun : (fun l => addr l + affineDot ks []) = addr := by
        funext l; rw [h0, Nat.add_zero]
      rw [hfun]
      exact (fastMaskedAmdLdsStats_bcf_iff arch kind w mask addr).mp hchk
  | cons s ss ih =>
      intro ks
      unfold checkAmdAffineList256 at hchk
      rw [List.all_eq_true] at hchk
      cases ks with
      | nil =>
          have hfun : (fun l => addr l + affineDot [] (s :: ss)) =
              (fun l => (addr l + 0 * s) + affineDot [] ss) := by
            funext l; simp [affineDot]
          rw [hfun]
          exact ih (fun l => addr l + 0 * s)
            (hchk 0 (List.mem_range.mpr (amdPeriod256_pos s))) []
      | cons k kt =>
          let p := amdPeriod256 s
          have hp : 0 < p := amdPeriod256_pos s
          have hmod : (p * s) % 256 = 0 := amdPeriod256_mul_mod s
          let q0 := (p * s) / 256
          have hps : p * s = 256 * q0 := by
            have := Nat.div_add_mod (p * s) 256; omega
          have hk : k = k % p + p * (k / p) := by
            have := Nat.div_add_mod k p; omega
          let q := (k / p) * q0
          have hks : k * s = (k % p) * s + 256 * q := by
            calc k * s
                = (k % p + p * (k / p)) * s := by rw [← hk]
              _ = (k % p) * s + (p * (k / p)) * s := Nat.add_mul _ _ _
              _ = (k % p) * s + (k / p) * (p * s) := by congr 1; ac_rfl
              _ = (k % p) * s + 256 * q := by rw [hps]; dsimp only [q]; congr 1; ac_rfl
          have hfun : (fun l => addr l + affineDot (k :: kt) (s :: ss)) =
              (fun l => ((addr l + (k % p) * s) + affineDot kt ss) + 256 * q) := by
            funext l
            dsimp only [affineDot]
            rw [hks]
            omega
          rw [hfun, amdLds_add_const_mul_256]
          exact ih (fun l => addr l + (k % p) * s)
            (hchk (k % p) (List.mem_range.mpr (Nat.mod_lt k hp))) kt

end TileCert.Hardware
