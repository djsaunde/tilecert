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

/-- Target NVIDIA GPU architecture generation (SM80–SM120). -/
inductive GpuArch where
  | sm80   -- Ampere A100 (164 KiB SMEM, no TMA/WGMMA/TMEM)
  | sm86   -- Ampere GA102/GA104 RTX 3090 / Orin (100 KiB SMEM, no TMA/WGMMA/TMEM)
  | sm89   -- Ada L40S/RTX 4090 (100 KiB SMEM, no TMA/WGMMA/TMEM)
  | sm90   -- Hopper H100/H200 (228 KiB SMEM, `wgmma` + SM90 TMA 16B-base swizzles)
  | sm100  -- Datacenter Blackwell B200/GB200 (228 KiB SMEM, `tcgen05`/TMEM + Blackwell TMA + 256-bit global load/store)
  | sm103  -- Blackwell Ultra B300 SXM6 AC (`cc 10.3`, 228 KiB SMEM, `tcgen05`/TMEM + Blackwell TMA + 256-bit global load/store)
  | sm120  -- GeForce Blackwell RTX 5090 (100 KiB SMEM, Blackwell TMA + 256-bit global load/store, no `tcgen05` / TMEM / `wgmma`)
  deriving Repr, BEq, DecidableEq

/-- Per-SM maximum configurable shared-memory capacity in bytes. -/
def GpuArch.maxSmemBytes : GpuArch → Nat
  | .sm80  => 164 * 1024
  | .sm86  => 100 * 1024
  | .sm89  => 100 * 1024
  | .sm90  => 228 * 1024
  | .sm100 => 228 * 1024
  | .sm103 => 228 * 1024
  | .sm120 => 100 * 1024

/-- Whether the target architecture supports hardware TMA (`cp.async.bulk.tensor`). -/
def GpuArch.supportsTma : GpuArch → Bool
  | .sm80 | .sm86 | .sm89 => false
  | .sm90 | .sm100 | .sm103 | .sm120 => true

/-- Whether the target architecture supports Hopper `wgmma.mma_async`. -/
def GpuArch.supportsWgmma : GpuArch → Bool
  | .sm90 => true
  | _ => false

/-- Whether the target architecture supports Datacenter Blackwell `tcgen05` / TMEM. -/
def GpuArch.supportsTcgen05 : GpuArch → Bool
  | .sm100 | .sm103 => true
  | _ => false

/-- Whether the target architecture supports PTX 8.8 256-bit **global** vector loads/stores
    (`ld/st.global.v8.u32`, `ld/st.global.v4.b64`; silicon-verified on B200, B300, RTX 5090). -/
def GpuArch.supportsB256Global : GpuArch → Bool
  | .sm100 | .sm103 | .sm120 => true
  | _ => false

/-- Whether the target architecture supports 256-bit **shared-memory** vector loads/stores
    (`ld/st.shared.v8.u32` / `.v4.b64`). Silicon-verified via `ptxas` CUDA 12.9.1 on A100, A10G,
    L40S, B200 (`sm_100a`), B300 (`sm_103a`), and RTX 5090 (`sm_120`): PTX 8.8 restricts 256-bit
    wide load/store strictly to `.global` state space (`false` on all SM80–SM120). -/
def GpuArch.supportsB256Smem : GpuArch → Bool
  | _ => false

/-- Hardware TMA / WGMMA / UMMA shared-memory swizzle mode. -/
inductive TmaSwizzleMode where
  | disable   -- `DISABLE` / `INTERLEAVE` / `SWIZZLE_NONE`: `Swizzle<0, 4, 3>` (16B base)
  | b32       -- `B32` / `SWIZZLE_32B`:                     `Swizzle<1, 4, 3>` (16B base, 32B period)
  | b64       -- `B64` / `SWIZZLE_64B`:                     `Swizzle<2, 4, 3>` (16B base, 64B period)
  | b128_16B  -- `B128` (`SWIZZLE_BASE_16B`):               `Swizzle<3, 4, 3>` (16B base, 128B period)
  | b128_32B  -- `B128_ATOM_32B` (`SWIZZLE_BASE_32B`):      `Swizzle<2, 5, 2>` (32B base, 128B period, SM100 & SM120, Load & Store)
  | b128_64B  -- `B128_ATOM_64B` (`SWIZZLE_BASE_64B`):      `Swizzle<1, 6, 1>` (64B base, 128B period, SM100 & SM120, Store-only)
  deriving Repr, BEq, DecidableEq

/-- Exact CUTLASS byte-space `Swizzle<B, M, S>` corresponding to each hardware TMA swizzle mode
    (`copy_traits_sm90_tma_swizzle.hpp`, `mma_traits_sm90_gmma.hpp`, `mma_traits_sm100.hpp`). -/
def tmaSwizzleOfMode : TmaSwizzleMode → Swizzle
  | .disable  => HardwareAtoms.sm90InterBytes       -- ⟨0, 4, 3⟩
  | .b32      => HardwareAtoms.sm90Sw32Bytes        -- ⟨1, 4, 3⟩
  | .b64      => HardwareAtoms.sm90Sw64Bytes        -- ⟨2, 4, 3⟩
  | .b128_16B => HardwareAtoms.sm90Sw128Bytes       -- ⟨3, 4, 3⟩
  | .b128_32B => HardwareAtoms.sm100Sw128_32BBytes  -- ⟨2, 5, 2⟩
  | .b128_64B => HardwareAtoms.sm100Sw128_64BBytes  -- ⟨1, 6, 1⟩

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

/-- TMA transfer direction (`global → shared::cta` load vs `shared::cta → global` store). -/
inductive TmaDirection where
  | load
  | store
  deriving Repr, BEq, DecidableEq

/-- All 7 CUDA Driver API `CUtensorMapSwizzle` hardware enum values (`0..6`),
    including the composite `128B_ATOM_32B_FLIP_8B` (`Swizzle<2,5,2>(x) ^ (((x >> 7) & 1) << 3)`). -/
inductive TmaHwSwizzle where
  | none             -- enum 0: Load & Store
  | b32              -- enum 1: Load & Store
  | b64              -- enum 2: Load & Store
  | b128             -- enum 3: Load & Store
  | b128_atom_32B    -- enum 4: Load & Store (Blackwell SM100/SM103/SM120)
  | b128_atom_32B_flip_8B -- enum 5: Load-only (Store traps `cudaErrorIllegalInstruction` on B200/B300!)
  | b128_atom_64B    -- enum 6: Store-only (`Swizzle<1,6,1>`; Load traps `cudaErrorIllegalInstruction` on B200/B300/RTX 5090!)
  deriving Repr, BEq, DecidableEq

/-- Exact Blackwell TMA direction matrix verified on physical B200 (`sm_100a`), B300 (`sm_103a`),
    and RTX 5090 (`sm_120`): `128B_ATOM_32B_FLIP_8B` is Load-only and `128B_ATOM_64B` is Store-only. -/
def ValidTmaHwDirection (m : TmaHwSwizzle) (dir : TmaDirection) : Prop :=
  match m, dir with
  | .b128_atom_32B_flip_8B, .store => False
  | .b128_atom_64B, .load => False
  | _, _ => True

instance instDecidableValidTmaHwDirection (m : TmaHwSwizzle) (dir : TmaDirection) :
    Decidable (ValidTmaHwDirection m dir) := by
  cases m <;> cases dir <;> unfold ValidTmaHwDirection <;> infer_instance

/-- Direction compatibility for CuTe `TmaSwizzleMode` (CUDA Driver API & B200/B300/RTX 5090 silicon-verified):
    `b128_64B` (`CU_TENSOR_MAP_SWIZZLE_128B_ATOM_64B`) is **Store-only** on Blackwell
    (executing TMA Load traps with `CUDA_ERROR_ILLEGAL_INSTRUCTION`). All other modes support Load & Store. -/
def ValidTmaDirection (mode : TmaSwizzleMode) (dir : TmaDirection) : Prop :=
  match mode, dir with
  | .b128_64B, .load => False
  | _, _ => True

instance instDecidableValidTmaDirection (mode : TmaSwizzleMode) (dir : TmaDirection) :
    Decidable (ValidTmaDirection mode dir) := by
  cases mode <;> cases dir <;> unfold ValidTmaDirection <;> infer_instance

/-- Architecture compatibility predicate (silicon-verified on H100 `sm_90a`, B200 `sm_100a`, and RTX 5090 `sm_120`):
    - SM80 / SM86 / SM89 (Ampere / Ada): no hardware TMA descriptors (`False`).
    - SM90 (Hopper): 16B-base modes (`disable`, `b32`, `b64`, `b128_16B`).
    - SM100 (Datacenter Blackwell) & SM120 (GeForce Blackwell): all 6 modes (`b128_64B` is Store-only via `ValidTmaDirection`). -/
def ValidTmaModeForArch (arch : GpuArch) (mode : TmaSwizzleMode) : Prop :=
  match arch, mode with
  | .sm80, _ => False
  | .sm86, _ => False
  | .sm89, _ => False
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
    .error (match d.arch with
      | .sm80 | .sm86 | .sm89 =>
          s!"unsupported TMA swizzle mode {repr d.mode} on architecture {repr d.arch} (TMA descriptors require Hopper SM90 or newer)"
      | _ =>
          s!"unsupported TMA swizzle mode {repr d.mode} on architecture {repr d.arch} (32B/64B-base swizzles require Blackwell SM100)")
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

/-- SM80 and SM89 reject all TMA descriptor modes. -/
theorem sm80_no_tma (mode : TmaSwizzleMode) : ¬ ValidTmaModeForArch .sm80 mode := by
  cases mode <;> decide

theorem sm89_no_tma (mode : TmaSwizzleMode) : ¬ ValidTmaModeForArch .sm89 mode := by
  cases mode <;> decide

/-- SM120 (GeForce Blackwell) supports 16B-base TMA swizzles, has 100 KiB SMEM, and has no `tcgen05`. -/
theorem sm86_arch_invariants :
    GpuArch.sm86.maxSmemBytes = 100 * 1024 ∧
    GpuArch.sm86.supportsTma = false ∧
    GpuArch.sm86.supportsB256Smem = false ∧
    (∀ mode : TmaSwizzleMode, ¬ ValidTmaModeForArch .sm86 mode) := by
  refine ⟨rfl, rfl, rfl, ?_⟩
  intro mode; cases mode <;> simp [ValidTmaModeForArch]

/-- SM103 (Blackwell Ultra B300 SXM6 AC, `cc 10.3`) silicon-verified invariants:
    228 KiB SMEM, `tcgen05`/TMEM, full Blackwell TMA swizzles, 256-bit global (not shared) loads/stores. -/
theorem sm103_arch_invariants :
    GpuArch.sm103.maxSmemBytes = 228 * 1024 ∧
    GpuArch.sm103.supportsTma = true ∧
    GpuArch.sm103.supportsWgmma = false ∧
    GpuArch.sm103.supportsTcgen05 = true ∧
    GpuArch.sm103.supportsB256Global = true ∧
    GpuArch.sm103.supportsB256Smem = false ∧
    ValidTmaModeForArch .sm103 .b128_32B ∧
    ValidTmaModeForArch .sm103 .b128_64B ∧
    (ValidTmaHwDirection .b128_atom_32B_flip_8B .load ∧ ¬ ValidTmaHwDirection .b128_atom_32B_flip_8B .store) ∧
    (¬ ValidTmaHwDirection .b128_atom_64B .load ∧ ValidTmaHwDirection .b128_atom_64B .store) := by
  decide

/-- SM120 (GeForce Blackwell RTX 5090) silicon-verified invariants:
    100 KiB SMEM, supports all Blackwell TMA swizzle modes (`b128_32B` = `Swizzle<2,5,2>`,
    `b128_64B` = `Swizzle<1,6,1>` store-only), 256-bit global (not shared) loads/stores, and has no `wgmma` or `tcgen05`/TMEM. -/
theorem sm120_arch_invariants :
    GpuArch.sm120.maxSmemBytes = 100 * 1024 ∧
    GpuArch.sm120.supportsTma = true ∧
    GpuArch.sm120.supportsWgmma = false ∧
    GpuArch.sm120.supportsTcgen05 = false ∧
    GpuArch.sm120.supportsB256Global = true ∧
    GpuArch.sm120.supportsB256Smem = false ∧
    GpuArch.sm100.supportsB256Global = true ∧
    GpuArch.sm100.supportsB256Smem = false ∧
    GpuArch.sm90.supportsB256Global = false ∧
    ValidTmaModeForArch .sm120 .b128_16B ∧
    ValidTmaModeForArch .sm120 .b128_32B ∧
    ValidTmaModeForArch .sm120 .b128_64B ∧
    ¬ ValidTmaDirection .b128_64B .load ∧
    ValidTmaDirection .b128_64B .store := by
  decide

end TileCert.Hardware
