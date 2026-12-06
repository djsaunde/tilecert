/-
  TileCert.Examples.HardwareSuiteExamples
  =======================================
  End-to-end verification suite exercising `prove_coalesced`, `prove_valid_descriptor`,
  and `prove_in_bounds` across real NVIDIA Hopper (SM90), Blackwell (SM100), and
  FlashAttention-3/4 workloads, plus `#guard_msgs` negative counterexample checks.

  Every theorem is kernel-checked with ZERO `sorry`, ZERO `native_decide`,
  and strictly standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`).
-/

import TileCert.Tactics.HardwareTactics

namespace TileCert.Examples

open TileCert TileCert.Hardware TileCert.HardwareAtoms

/-! ### 1. Global Memory 32B-Sector Coalescing (`prove_coalesced`) -/

/-- Contiguous `ld.global.b32` (4B/lane → 4 × 32B sectors = 100% optimal) with arbitrary
    32B-aligned symbolic base pointer `base`. -/
theorem global_coalesced_b32_symbolic (base : Nat) (halign : base % 32 = 0) :
    OptimalCoalesced 4 (fun l => base + l.val * 4) := by
  prove_coalesced

/-- Contiguous `ld.global.b64` (8B/lane → 8 × 32B sectors = 100% optimal). -/
theorem global_coalesced_b64_symbolic (base : Nat) (halign : base % 32 = 0) :
    OptimalCoalesced 8 (fun l => base + l.val * 8) := by
  prove_coalesced

/-- Contiguous `ld.global.b128` (`v4.u32`, 16B/lane → 16 × 32B sectors over a 512B span!).
    Notice `max - min = 496 ≥ 128`: a naive `< CacheLineBytes` check would falsely reject this,
    while our 32B-sector model certifies 100% optimal coalescing! -/
theorem global_coalesced_b128_symbolic (tile : Nat) :
    OptimalCoalesced 16 (fun l => tile * 512 + l.val * 16) := by
  prove_coalesced

/-- Uniform global broadcast (`b32`): all 32 lanes hit 1 single 32B sector (≤ 4 sectors). -/
theorem global_broadcast_coalesced (base : Nat) (halign : base % 32 = 0) :
    Coalesced 4 1 (fun _ => base + 8) := by
  prove_coalesced

-- Negative control 1: Misaligned by 16B under `b32` spans 5 × 32B sectors instead of optimal 4!
/--
error: prove_coalesced failed: global memory transaction is not coalesced!
  touched 5 distinct 32B sectors (allowed <= 4, efficiency 80%): sectors=[0, 1, 2, 3, 4]
-/
#guard_msgs in
example : OptimalCoalesced 4 (fun l => 16 + l.val * 4) := by
  prove_coalesced

-- Negative control 2: Strided column access (`stride = 64B`) fragments into 32 separate 32B sectors!
/--
error: prove_coalesced failed: global memory transaction is not coalesced!
  touched 32 distinct 32B sectors (allowed <= 4, efficiency 12%): sectors=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62]
-/
#guard_msgs in
example : OptimalCoalesced 4 (fun l => l.val * 64) := by
  prove_coalesced

/-! ### 2. SM90 `wgmma`/TMA & SM100 `tcgen05`/TMA Descriptor Conformance (`prove_valid_descriptor`) -/

/-- Valid Hopper SM90 `SW128` (`Swizzle<3, 4, 3>`) FP16 descriptor with symbolic pipeline `stage`. -/
theorem sm90_sw128_descriptor_valid (stage : Nat) :
    ValidSmemDescriptor {
      arch              := .sm90
      mode              := .b128_16B
      swizzle           := sm90Sw128Bytes
      baseByteOffset    := stage * 1024
      leadingByteOffset := 128
      strideByteOffset  := 1024
      elemBytes         := 2
      rowBytes          := 128
    } := by
  prove_valid_descriptor

/-- Valid Hopper SM90 `SW64` (`Swizzle<2, 4, 3>`) and `SW32` (`Swizzle<1, 4, 3>`) descriptors. -/
theorem sm90_sw64_descriptor_valid (stage : Nat) :
    ValidSmemDescriptor {
      arch              := .sm90
      mode              := .b64
      swizzle           := sm90Sw64Bytes
      baseByteOffset    := stage * 512
      leadingByteOffset := 64
      strideByteOffset  := 512
      elemBytes         := 2
      rowBytes          := 64
    } := by
  prove_valid_descriptor

/-- Valid Blackwell SM100 `SW128_32B` (`Swizzle<2, 5, 2>`, 32B base atom for `tcgen05`). -/
theorem sm100_sw128_32B_descriptor_valid (stage : Nat) :
    ValidSmemDescriptor {
      arch              := .sm100
      mode              := .b128_32B
      swizzle           := sm100Sw128_32BBytes
      baseByteOffset    := stage * 512
      leadingByteOffset := 128
      strideByteOffset  := 512
      elemBytes         := 2
      rowBytes          := 128
    } := by
  prove_valid_descriptor

/-- Valid FlashAttention-3/4 head dim `192` (`192 × 2B = 384B = 3 × 128B`) under SM90 `SW128`. -/
theorem flashattn_headdim192_descriptor_valid (stage : Nat) :
    ValidSmemDescriptor {
      arch              := .sm90
      mode              := .b128_16B
      swizzle           := sm90Sw128Bytes
      baseByteOffset    := stage * 3072
      leadingByteOffset := 128
      strideByteOffset  := 1024
      elemBytes         := 2
      rowBytes          := 384
    } := by
  prove_valid_descriptor

-- Negative control 3: Blackwell `SW128_32B` rejected on Hopper SM90 with clear diagnostic!
/--
error: prove_valid_descriptor failed: unsupported TMA swizzle mode TileCert.Hardware.TmaSwizzleMode.b128_32B on architecture TileCert.Hardware.GpuArch.sm90 (32B/64B-base swizzles require Blackwell SM100)
-/
#guard_msgs in
example : ValidSmemDescriptor {
    arch              := .sm90
    mode              := .b128_32B
    swizzle           := sm100Sw128_32BBytes
    baseByteOffset    := 0
    leadingByteOffset := 128
    strideByteOffset  := 512
    elemBytes         := 2
    rowBytes          := 128
  } := by
  prove_valid_descriptor

/-- Silicon-verified GeForce Blackwell RTX 5090 (`sm120`) accepts `SW128_32B` (`Swizzle<2, 5, 2>`). -/
theorem sm120_sw128_32B_descriptor_valid (stage : Nat) :
    ValidSmemDescriptor {
      arch              := .sm120
      mode              := .b128_32B
      swizzle           := sm100Sw128_32BBytes
      baseByteOffset    := stage * 512
      leadingByteOffset := 128
      strideByteOffset  := 512
      elemBytes         := 2
      rowBytes          := 128
    } := by
  prove_valid_descriptor

-- Negative control 3b: `SW128_64B` rejected on GeForce Blackwell SM120 (hardware trap rc=715 on RTX 5090!)
/--
error: prove_valid_descriptor failed: unsupported TMA swizzle mode TileCert.Hardware.TmaSwizzleMode.b128_64B on architecture TileCert.Hardware.GpuArch.sm120 (64B-base TMA swizzle requires Datacenter Blackwell SM100; traps on GeForce SM120 with CUDA_ERROR_ILLEGAL_INSTRUCTION)
-/
#guard_msgs in
example : ValidSmemDescriptor {
    arch              := .sm120
    mode              := .b128_64B
    swizzle           := sm100Sw128_64BBytes
    baseByteOffset    := 0
    leadingByteOffset := 128
    strideByteOffset  := 1024
    elemBytes         := 2
    rowBytes          := 128
  } := by
  prove_valid_descriptor

-- Negative control 4: Non-multiple `rowBytes = 96` under `SW128` (128B period) rejected!
/--
error: prove_valid_descriptor failed: misaligned rowBytes=96 for TMA mode TileCert.Hardware.TmaSwizzleMode.b128_16B: must be divisible by swizzle period 128B
-/
#guard_msgs in
example : ValidSmemDescriptor {
    arch              := .sm90
    mode              := .b128_16B
    swizzle           := sm90Sw128Bytes
    baseByteOffset    := 0
    leadingByteOffset := 128
    strideByteOffset  := 1024
    elemBytes         := 2
    rowBytes          := 96
  } := by
  prove_valid_descriptor

/-! ### 3. Symbolic Bounds & 32-Bit Overflow Safety (`prove_in_bounds`) -/

/-- Swizzled SM90 `SW128` 16B (`b128`) warp access stays strictly within a multi-stage shared-memory
    buffer `numStages * 1024` for ANY symbolic `stage < numStages` and ANY `col : Fin 8`! -/
theorem sm90_sw128_warp_in_bounds_symbolic (numStages stage : Nat) (hstage : stage < numStages)
    (col : Fin 8) :
    WarpInBounds (numStages * 1024) 16
      (fun l => sm90Sw128Bytes.applyNat (stage * 1024 + (l.val % 8) * 128 + col.val * 16)) := by
  prove_in_bounds

/-- Swizzled SM100 `SW128_32B` 16B warp access stays strictly within `numStages * 512`! -/
theorem sm100_sw128_32B_warp_in_bounds_symbolic (numStages stage : Nat) (hstage : stage < numStages)
    (col : Fin 4) :
    WarpInBounds (numStages * 512) 16
      (fun l => sm100Sw128_32BBytes.applyNat
        (stage * 512 + ((l.val % 8) / 2) * 128 + col.val * 32 + (l.val % 2) * 16)) := by
  prove_in_bounds

/-- Swizzled SM90 `SW128` addressing never overflows signed 32-bit integers (`< 2^31`) for up to
    `1,048,576` stages (`1 GiB` of swizzled space). -/
theorem sm90_sw128_no_overflow_i32 (stage : Nat) (hstage : stage < 1048576) (col : Fin 8) :
    WarpNoOverflowI32
      (fun l => sm90Sw128Bytes.applyNat (stage * 1024 + (l.val % 8) * 128 + col.val * 16)) := by
  prove_in_bounds

/-- Dynamic 2D matrix tile access `(row * N + col) * 2` is strictly in-bounds of `M * N * 2`
    and overflow-free under `i32` for any dynamic `M, N ≤ 16384`. -/
theorem dynamic_2d_fp16_in_bounds_and_no_overflow (M N row col : Nat)
    (hrow : row < M) (hcol : col < N) (hM : M ≤ 16384) (hN : N ≤ 16384) :
    InBounds (M * N * 2) ((row * N + col) * 2) 2 ∧ NoOverflowI32 ((row * N + col) * 2) := by
  have h1 := linearIdx2D_inBounds (elem := 2) hrow hcol
  have h2 : (row * N + col) * 2 < M * N * 2 := by
    have := linearIdx2D_lt hrow hcol
    omega
  have h3 : M * N ≤ 16384 * 16384 := mul_le_mul_of_le hM hN
  refine ⟨h1, ?_⟩
  unfold NoOverflowI32
  omega

end TileCert.Examples
