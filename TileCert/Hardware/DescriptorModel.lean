/-
  TileCert.Hardware.DescriptorModel
  =================================
  Hardware-faithful NVIDIA Hopper (SM90 `wgmma`/TMA) and Blackwell (SM100 `tcgen05`/TMA)
  shared-memory descriptor & TMA swizzle conformance model.

  Primary sources:
  - `third_party/cutlass/include/cute/atom/copy_traits_sm90_tma_swizzle.hpp`
  - `third_party/cutlass/include/cute/arch/copy_sm90_desc.hpp`
  - `third_party/cutlass/include/cute/atom/mma_traits_sm90_gmma.hpp`
  - `third_party/cutlass/include/cute/atom/mma_traits_sm100.hpp`
  - `third_party/cutlass/include/cute/arch/mma_sm100_desc.hpp`

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

import TileCert.Swizzle

namespace TileCert.Hardware

/-- Target NVIDIA GPU tensor-core / TMA architecture generation. -/
inductive GpuArch where
  | sm90   -- Hopper (`wgmma` + SM90 TMA 16B-base swizzles)
  | sm100  -- Blackwell (`tcgen05` / UMMA + SM100 TMA 16B/32B/64B-base swizzles)
  deriving Repr, BEq, DecidableEq

/-- Hardware TMA / WGMMA / UMMA shared-memory swizzle mode. -/
inductive TmaSwizzleMode where
  | disable   -- `DISABLE` / `INTERLEAVE` / `SWIZZLE_NONE`: `Swizzle<0, 4, 3>` (16B base)
  | b32       -- `B32` / `SWIZZLE_32B`:                     `Swizzle<1, 4, 3>` (16B base, 32B period)
  | b64       -- `B64` / `SWIZZLE_64B`:                     `Swizzle<2, 4, 3>` (16B base, 64B period)
  | b128_16B  -- `B128` (`SWIZZLE_BASE_16B`):               `Swizzle<3, 4, 3>` (16B base, 128B period)
  | b128_32B  -- `B128_ATOM_32B` (`SWIZZLE_BASE_32B`):      `Swizzle<2, 5, 2>` (32B base, 128B period, SM100)
  | b128_64B  -- `B128_ATOM_64B` (`SWIZZLE_BASE_64B`):      `Swizzle<2, 6, 2>` (64B base, 128B period, SM100)
  deriving Repr, BEq, DecidableEq

/-- Exact CUTLASS byte-space `Swizzle<B, M, S>` corresponding to each hardware TMA swizzle mode
    (`copy_traits_sm90_tma_swizzle.hpp`, `mma_traits_sm90_gmma.hpp`, `mma_traits_sm100.hpp`). -/
def tmaSwizzleOfMode : TmaSwizzleMode → Swizzle
  | .disable  => HardwareAtoms.sm90InterBytes       -- ⟨0, 4, 3⟩
  | .b32      => HardwareAtoms.sm90Sw32Bytes        -- ⟨1, 4, 3⟩
  | .b64      => HardwareAtoms.sm90Sw64Bytes        -- ⟨2, 4, 3⟩
  | .b128_16B => HardwareAtoms.sm90Sw128Bytes       -- ⟨3, 4, 3⟩
  | .b128_32B => HardwareAtoms.sm100Sw128_32BBytes  -- ⟨2, 5, 2⟩
  | .b128_64B => HardwareAtoms.sm100Sw128_64BBytes  -- ⟨2, 6, 2⟩

/-- Swizzle repeating period in bytes along the contiguous tile dimension.
    Row sizes must be multiples of this period so neighboring rows/tiles never alias across
    swizzle boundaries. -/
def swizzlePeriodBytes : TmaSwizzleMode → Nat
  | .disable  => 16
  | .b32      => 32
  | .b64      => 64
  | .b128_16B => 128
  | .b128_32B => 128
  | .b128_64B => 128

/-- Architecture compatibility predicate: SM90 Hopper supports 16B-base modes
    (`disable`, `b32`, `b64`, `b128_16B`); SM100 Blackwell additionally supports
    `b128_32B` and `b128_64B`. -/
def ValidTmaModeForArch (arch : GpuArch) (mode : TmaSwizzleMode) : Prop :=
  match arch, mode with
  | .sm90, .b128_32B => False
  | .sm90, .b128_64B => False
  | _, _ => True

instance instDecidableValidTmaModeForArch (arch : GpuArch) (mode : TmaSwizzleMode) :
    Decidable (ValidTmaModeForArch arch mode) := by
  cases arch <;> cases mode <;> unfold ValidTmaModeForArch <;> infer_instance

/-- Every canonical TMA swizzle mode yields a valid involutive `Swizzle` (`|S| ≥ B`). -/
theorem tmaSwizzleOfMode_valid (mode : TmaSwizzleMode) : (tmaSwizzleOfMode mode).Valid := by
  cases mode <;> decide

/-- Every canonical TMA swizzle mode has base alignment (`2^M ∈ {16, 32, 64}`) divisible by 16B. -/
theorem tmaSwizzleOfMode_maxAlignment_dvd16 (mode : TmaSwizzleMode) :
    16 ∣ (tmaSwizzleOfMode mode).maxAlignment := by
  cases mode <;> decide

/-- Shared-memory tile descriptor for SM90 `wgmma`/TMA and SM100 `tcgen05`/TMA conformance checks. -/
structure SmemDescriptor where
  arch              : GpuArch
  mode              : TmaSwizzleMode
  swizzle           : Swizzle
  baseByteOffset    : Nat
  leadingByteOffset : Nat
  strideByteOffset  : Nat
  elemBytes         : Nat
  rowBytes          : Nat
  deriving Repr, BEq, DecidableEq

/-- Hardware conformance specification for a shared-memory WGMMA/UMMA/TMA descriptor:
    1. `d.swizzle.Valid` (`|S| ≥ B`)
    2. `ValidTmaModeForArch d.arch d.mode` (SM100 required for 32B/64B-base swizzles)
    3. `d.swizzle = tmaSwizzleOfMode d.mode` (byte-space swizzle matches hardware mode)
    4. `d.baseByteOffset % d.swizzle.maxAlignment = 0 ∧ d.baseByteOffset % 16 = 0`
    5. `d.leadingByteOffset % 16 = 0 ∧ d.strideByteOffset % 16 = 0 ∧ 0 < d.strideByteOffset`
    6. `d.rowBytes % d.swizzle.maxAlignment = 0 ∧ 0 < d.rowBytes`
    7. `d.rowBytes % swizzlePeriodBytes d.mode = 0` (no cross-boundary swizzle aliasing) -/
def ValidSmemDescriptor (d : SmemDescriptor) : Prop :=
  d.swizzle.Valid ∧
  ValidTmaModeForArch d.arch d.mode ∧
  d.swizzle = tmaSwizzleOfMode d.mode ∧
  d.baseByteOffset % d.swizzle.maxAlignment = 0 ∧
  d.baseByteOffset % 16 = 0 ∧
  d.leadingByteOffset % 16 = 0 ∧
  d.strideByteOffset % 16 = 0 ∧
  0 < d.strideByteOffset ∧
  d.rowBytes % d.swizzle.maxAlignment = 0 ∧
  0 < d.rowBytes ∧
  d.rowBytes % swizzlePeriodBytes d.mode = 0

instance instDecidableValidSmemDescriptor (d : SmemDescriptor) :
    Decidable (ValidSmemDescriptor d) := by
  unfold ValidSmemDescriptor
  infer_instance

/-- Executable hardware descriptor validator returning a pinpointed diagnostic string
    explaining which SM90/SM100 hardware constraint was violated. -/
def checkValidDescriptor (d : SmemDescriptor) : Except String Unit :=
  if ¬ d.swizzle.Valid then
    .error s!"invalid swizzle {repr d.swizzle}: requires |S| >= B (got |S|={d.swizzle.S.natAbs}, B={d.swizzle.B})"
  else if ¬ ValidTmaModeForArch d.arch d.mode then
    .error s!"unsupported TMA swizzle mode {repr d.mode} on architecture {repr d.arch} (32B/64B-base swizzles require Blackwell SM100)"
  else if d.swizzle ≠ tmaSwizzleOfMode d.mode then
    .error s!"swizzle mismatch for TMA mode {repr d.mode}: expected {repr (tmaSwizzleOfMode d.mode)}, got {repr d.swizzle}"
  else if d.baseByteOffset % d.swizzle.maxAlignment ≠ 0 then
    .error s!"misaligned baseByteOffset={d.baseByteOffset}: must be divisible by swizzle base alignment {d.swizzle.maxAlignment}B"
  else if d.baseByteOffset % 16 ≠ 0 then
    .error s!"misaligned baseByteOffset={d.baseByteOffset}: WGMMA/UMMA descriptor start_address requires 16B alignment"
  else if d.leadingByteOffset % 16 ≠ 0 then
    .error s!"misaligned leadingByteOffset={d.leadingByteOffset}: WGMMA/UMMA descriptor requires 16B granularity"
  else if d.strideByteOffset % 16 ≠ 0 then
    .error s!"misaligned strideByteOffset={d.strideByteOffset}: WGMMA/UMMA descriptor requires 16B granularity"
  else if ¬ (0 < d.strideByteOffset) then
    .error "invalid strideByteOffset=0: WGMMA/UMMA descriptor requires positive strideByteOffset"
  else if d.rowBytes % d.swizzle.maxAlignment ≠ 0 then
    .error s!"misaligned rowBytes={d.rowBytes}: must be divisible by swizzle base alignment {d.swizzle.maxAlignment}B"
  else if ¬ (0 < d.rowBytes) then
    .error "invalid rowBytes=0: tile row size must be strictly positive"
  else if d.rowBytes % swizzlePeriodBytes d.mode ≠ 0 then
    .error s!"misaligned rowBytes={d.rowBytes} for TMA mode {repr d.mode}: must be divisible by swizzle period {swizzlePeriodBytes d.mode}B"
  else
    .ok ()

private theorem ite_error_eq_ok {P : Prop} [Decidable P] {msg : String}
    {rest : Except String Unit} :
    ((if ¬ P then Except.error msg else rest) = Except.ok ()) ↔ (P ∧ rest = Except.ok ()) := by
  by_cases h : P <;> simp [h]

/-- **Soundness & Completeness Theorem:**
    `checkValidDescriptor d = .ok ()` if and only if `ValidSmemDescriptor d` holds. -/
theorem checkValidDescriptor_ok_iff (d : SmemDescriptor) :
    checkValidDescriptor d = .ok () ↔ ValidSmemDescriptor d := by
  unfold checkValidDescriptor ValidSmemDescriptor
  simp only [ne_eq, ite_error_eq_ok, and_true]

/-- **Modular Base-Offset Lifting Theorem:**
    Separates symbolic base-offset alignment (e.g., `baseByteOffset := stage * 1024`) from
    the static architectural/swizzle/stride/row invariants (`{ d with baseByteOffset := 0 }`).
    Because every canonical TMA swizzle has `16 ∣ maxAlignment`, checking
    `d.baseByteOffset % d.swizzle.maxAlignment = 0` automatically guarantees 16B descriptor alignment. -/
theorem validSmemDescriptor_iff_zero_base (d : SmemDescriptor) :
    ValidSmemDescriptor d ↔
    (ValidSmemDescriptor { d with baseByteOffset := 0 } ∧
     d.baseByteOffset % d.swizzle.maxAlignment = 0) := by
  unfold ValidSmemDescriptor
  constructor
  · rintro ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩
    exact ⟨⟨h1, h2, h3, Nat.zero_mod _, Nat.zero_mod _, h6, h7, h8, h9, h10, h11⟩, h4⟩
  · rintro ⟨⟨h1, h2, h3, _, _, h6, h7, h8, h9, h10, h11⟩, hbase⟩
    have h16 : d.baseByteOffset % 16 = 0 := by
      have hdvd16 : 16 ∣ d.swizzle.maxAlignment := by
        rw [h3]
        exact tmaSwizzleOfMode_maxAlignment_dvd16 d.mode
      exact Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hdvd16 (Nat.dvd_of_mod_eq_zero hbase))
    exact ⟨h1, h2, h3, hbase, h16, h6, h7, h8, h9, h10, h11⟩

end TileCert.Hardware
