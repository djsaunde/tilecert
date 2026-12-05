# TileCert v2 — Implementation & Validation Report

**Engine:** `TileCert v2` (`CuteLean`, Lean `v4.36.0`, zero Mathlib, zero `sorry`/`admit`/`axiom`/`native_decide`)  
**Target:** End-to-end NVPTX → CTA Simulation → Lean 4 Kernel Certificates across real unmodified upstream CUDA headers (100% CPU-executable, zero GPU required).

---

## 1. Completed Milestones

### Milestone 1 — Full NVPTX CFG/Loop/Predicate Engine & Real-Header Compiler Driver
- **[scripts/tilecert_ptx.py](file:///home/dan/Documents/code/verify/scripts/tilecert_ptx.py):**
  - Full PTX parser supporting `.entry`/`.func`, static `.shared` (exact byte footprint) & `.extern .shared`, module-level `.global`/`.const` initialized lookup tables, inline PTX (`asm volatile` with nested `{}` blocks and multi-statement lines), `::` qualifiers (`shared::cta`, `shared::cluster`), labels, `@%p`/`@!%p` predicates, vector operands (`{r0, r1, ...}`).
  - Multi-thread CTA/warp CFG executor (`PtxCtaExecutor`) supporting loops (`bra`), conditionals (`setp.*`, `selp`), `bar.sync`/`bar.warp.sync`, `shfl.sync`, `ldmatrix`/`stmatrix` (`x1/x2/x4`, `.trans`), `cp.async`, `ld/st.shared`, `ld/st.global`, per-thread `.local` stack (`ld/st.local`, `cvta.local`), and full integer/bitwise/float PTX ISA (`mul.{lo,hi,wide}`, `mad`, `shf`, `lop3.b32`, `bfe`, `bfi`, `prmt`, signed/unsigned `div`/`rem`/`shr`/`cvt`).
  - Automatic dynamic verification per CTA trace:
    - Predicated shared- & global-memory bounds (`OobEvent`)
    - Cross-thread **and** same-thread multi-iteration write–write collisions (`CollisionEvent`)
    - Multi-thread producer–consumer round-trip consistency (e.g. 128-thread `warpgroup::load` → 32-thread `warp::load`)
    - Same-epoch shared-memory RAW/WAR race detection (missing `bar.sync`) (`RaceEvent`)
    - Divergent-barrier deadlock detection (`BarrierDeadlockEvent`)
    - Register-to-local spill tracking (`local_spill_events`)
    - Hardware-faithful shared-memory bank conflicts (`b8/b16/b32/b64/b128`, `ldmatrix`, `stmatrix`, active lane masks, sub-warp phases, word broadcasts)
    - Hardware-faithful global 32B-sector coalescing (`CoalesceEvent`)
    - Host-side TMA descriptor conformance (`TmaDescriptorConfig`)
  - Symbolic bitvector slice extractor (`extract_sym_expr`) with algebraic simplification, unsigned 32-bit immediate normalization, S-expression serialization (`to_sexpr()`), and Lean 4 `Nat` codegen (`to_lean_nat()`).
- **[scripts/tilecert_driver.py](file:///home/dan/Documents/code/verify/scripts/tilecert_driver.py):**
  - Builds a cached synthetic CUDA 12.9 toolkit root from `.venv`'s bundled `nvidia-cuda-runtime`, `nvidia-cuda-nvcc` (including real `ptxas 12.9.86` and real `libdevice.10.bc`), and `nvidia-cuda-cccl`, enabling `clang++ 18.1.3 --cuda-device-only -S -O2` to compile **real unmodified upstream headers** (`CUTLASS`, `FlashInfer`, `ThunderKittens`, `vLLM`) directly to validated `-O2` NVPTX on CPU.

### Milestone 2 — Lean 4 Consistency Tactics, Native CLI Subcommands & PTX → Lean Certificates
- **[CuteLean/Hardware/ConsistencyModel.lean](file:///home/dan/Documents/code/verify/CuteLean/Hardware/ConsistencyModel.lean):**
  - Added `ptxLop3`, `PtxExpr` AST + evaluator, `findCollision2D`, kernel-reducible `checkAll2D` + soundness bridges (`inBounds2D_of_check`, `consistent2D_of_check`, `stepSound_of_check`), and an `O(R·C·log N)` kernel-sound bijectivity bridge (`injective2D_of_left_inverse` + balanced LSB-radix `InvTree` + stride-normalized `buildCompactInverse2D`).
- **[CuteLean/Tactics/HardwareTactics.lean](file:///home/dan/Documents/code/verify/CuteLean/Tactics/HardwareTactics.lean):**
  - Added 5 automated tactics: `prove_in_bounds_2d`, `prove_injective_2d`, `prove_producer_consumer_consistent`, `prove_step_sound`, `prove_tma_base_aligned` (fast `<5 ms` counterexample check on failure; pure kernel-checked proof on success).
- **[CuteVerifyCLI.lean](file:///home/dan/Documents/code/verify/CuteVerifyCLI.lean):**
  - Added `cute-verify check-2d`, `cute-verify check-tma`, and `cute-verify check-ptx-expr` (with native S-expression PTX parser).
- **[scripts/emit_ptx_certs.py](file:///home/dan/Documents/code/verify/scripts/emit_ptx_certs.py) → [CuteLean/Examples/PtxCertificates.lean](file:///home/dan/Documents/code/verify/CuteLean/Examples/PtxCertificates.lean):**
  - End-to-end automated pipeline compiling real `CUTLASS`, `FlashInfer`, and `ThunderKittens` headers to `-O2` PTX, cross-checking via `cute-verify check-ptx-expr`, and emitting **15 kernel-checked Lean 4 certificates/disproofs** (`61/61` `lake build` jobs, `0` errors, `0` warnings; `#print axioms` strictly `{propext, Classical.choice, Quot.sound}` or empty).

### Milestone 3 — 106-Case Automated Template-Matrix PTX Sweep Across 4 Upstream Repos
Run via [scripts/sweep_ptx_v2.py](file:///home/dan/Documents/code/verify/scripts/sweep_ptx_v2.py) (full JSON log in [tests/ptx_v2_sweep_results.json](file:///home/dan/Documents/code/verify/tests/ptx_v2_sweep_results.json)):

| Repository | Subsystem Swept (Real Upstream Headers) | Cases | Pass | Findings (0 False Positives) |
|---|---|---|---|---|
| `HazyResearch/ThunderKittens` | `tile/shared_to_register`, `tile/global_to_shared`, `tile/global_to_register`, `tile/load_async`, `vec/{s2r,g2s,g2r}`, `st_subtile` | 83 | 67 | Caught all known silent-corruption/OOB bugs (`fl_16x16_row_nosw` 192/256, `fl_16x16_row_sw32` 128/256, `fl_16x32_row_nosw` 448/512, `wg_fl_16x16` & `wg_bf_16x32` 64 vectorized OOBs, `wg_load_async` 64 OOBs, `st_subtile` 240/256 & clobber) + expected non-swizzled/col-float bank conflicts. All **44** newly swept `vec/*` + `tile/global_to_register` + `bf16` col-major `ldmatrix.trans` cases verified clean. |
| `flashinfer-ai/flashinfer` | `permuted_smem.cuh` (`k128B` strides `4..24`, `k64B`, `advance_offset_by_row<4>`) | 11 | 7 | Caught all `stride % 8 != 0` OOB + collision + step-drift bugs (`s4, s12, s20`, `step_r4_s12`); verified all `stride % 8 == 0` (`s8, s16, s24`) and `k64B` clean. |
| `NVIDIA/cutlass` | `cute/swizzle.hpp` SM80/SM90/SM100 atoms | 8 | 5 | Verified all 5 canonical SM90/SM100 atoms (`SW128`, `SW64`, `SW32`, `SW128_32B`, `SW128_64B`) conflict-free (`way=1, excess=0`); caught buggy `Sw<3,4,4>`, `Sw<2,2,2>`, `Sw<4,4,4>`. |
| `vllm-project/vllm` | `quantization/marlin/{awq,gptq}_marlin_repack.cu` (256-thread CTA, 8-stage `cp.async` pipeline) | 4 | 2 | Verified `gptq_marlin_repack_kernel` (4b & 8b) 100% clean (`0` OOB, `0` collisions, `0` races, `way=1` over 2,176 smem events). Confirmed real **2-way (4b)** and **4-way (8b)** `ld.shared.u32` bank conflicts in startup kernel `awq_marlin_repack_kernel` (`sh_stride = 8/16` ints with `tc_row = 2*(th_id % 4)`). |
| **Total** | **4 real upstream repositories** | **106** | **81** | **25 confirmed non-pass (0 false positives), ~12s total on 4-core CPU** |

---

## 2. Hard Verification Gate Results

| Gate | Command | Result |
|---|---|---|
| Lean 4 Compiler Gate | `LEAN_NUM_THREADS=2 lake build` | **PASS** (61/61 jobs, 0 errors, 0 warnings) |
| Axiom / Zero-Cheat Audit | `#print axioms` + `grep sorry/admit/axiom/native_decide CuteLean/` | **PASS** (strictly `{propext, Classical.choice, Quot.sound}` or empty) |
| Differential Oracles | `oracle_pycute.py` + `oracle_bank_model.py` + `oracle_hardware_models.py` + `oracle_f2_algebra.py` | **PASS** (21,117/21,117 checks matched 100%) |
| Regression Test Suite | `.venv/bin/pytest -v tests/test_ptx_v2.py tests/test_bridge.py` | **PASS** (22/22 tests in 4.76s) |
| PTX Self-Tests & Driver | `scripts/tilecert_ptx.py` + `scripts/tilecert_driver.py` + `scripts/ptx_layout_probe.py` | **PASS** (all checks + `ptxas 12.9.86` clean) |
| Hopper/Blackwell `nvcc 12.8 -ptx` Sweep | `scripts/sweep_{hopper,tk_blackwell,vllm_sglang,flashinfer_hopper_blackwell}_nvcc.py` | **60 SM90/SM100/SM120 cases across 4 repos (`sm_90a`, `sm_100a`, `sm_120a`, CPU-only Modal); 17 new confirmed upstream bugs + 36 clean verifications** |
