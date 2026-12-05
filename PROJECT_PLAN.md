# Project Execution Plan: Verified CuTe Layout Algebra in Lean 4 (`cute-verify`)

> **Workspace:** `/home/dan/Documents/code/verify`
> **Machine Profile:** Ubuntu 24.04 • Intel Core i5-1135G7 (4C/8T) • 15 GiB RAM • 276 GB free NVMe • CPU-only (remote GPU only for Phase 4.3 Nsight Compute validation)
> **Companion Audit:** See [RESEARCH_INVESTIGATION.md](file:///home/dan/Documents/code/verify/RESEARCH_INVESTIGATION.md) for literature verification and the 6 technical specification corrections incorporated into this plan.

---

## 1. Local Environment & Toolchain Strategy

### 1.1 Architectural Decisions Tailored to This Machine
1. **Lean 4.36.0 (`Init` + `Std` only — NO Mathlib):**
   - Lean 4.36.0 ships with native `BitVec`, `omega`, `grind`, and `bv_decide` (with bundled CaDiCaL + binary LRAT checker) in core `Init`/`Std`.
   - Avoiding `mathlib4` keeps RAM usage under ~2.5 GiB (safe on 15 GiB RAM), eliminates multi-GB `.olean` cache fetches, and keeps incremental `lake build` times under ~10–20 seconds on 4 cores.
   - Pin toolchain in `lean-toolchain` to `leanprover/lean4:v4.36.0` (upgrade only intentionally at phase boundaries).
   - Cap parallel Lake jobs with `LEAN_NUM_THREADS=4 lake build` (or `LEAN_NUM_THREADS=4`) to prevent memory spikes during heavy `bv_decide` elaboration.
2. **CPU-Only Dual Differential Oracle (PyCuTe + Real CUTLASS C++20):**
   - Shallow-clone `NVIDIA/cutlass` into `third_party/cutlass` (git-ignored or pinned submodule).
   - **Oracle A (Python):** `third_party/cutlass/python/pycute` (pure Python 3.12, zero CUDA dependencies) driven by `pytest` + `hypothesis` in a `uv`-managed `.venv`.
   - **Oracle B (C++20):** `third_party/cutlass/include/cute/` compiled directly on CPU using already-installed `g++ 13.3.0` / `clang++ 18.1.3` with `-std=c++20 -Ithird_party/cutlass/include` (verified: `cute/config.hpp` expands `CUTE_HOST_DEVICE` to `inline` when `__CUDACC__` is undefined — zero CUDA toolkit needed!).
3. **Remote GPU Scope Isolation:**
   - **Weeks 1–14:** 100% local on `dan-Galago-Pro`.
   - **Weeks 14–15 (Phase 4.3 only):** Rent ~4–8 GPU-hours total (e.g., Modal, Lambda, or RunPod) on 1× H100 (SM90) and 1× B200 (SM100) strictly to run the automated Nsight Compute (`ncu`) cross-validation harness on positive + systematically mutated kernels.

### 1.2 Day-1 Bootstrap Commands (Run Once to Initialize Machine)
```bash
# 1. Install elan & Lean 4.36.0
curl -sSf https://elan.lean-lang.org/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.36.0
source ~/.profile
lean --version && lake --version

# 2. Initialize git repo & Lake workspace in /home/dan/Documents/code/verify
cd /home/dan/Documents/code/verify
git init
lake init CuteVerify lib.lean   # then configure lean-toolchain + lakefile.toml

# 3. Fetch CUTLASS reference headers + PyCuTe (shallow, ~150 MB)
git clone --depth 1 https://github.com/NVIDIA/cutlass.git third_party/cutlass

# 4. Create Python environment via uv for differential fuzzing & CuTe DSL tests
uv venv .venv
uv pip install --python .venv/bin/python pytest hypothesis
# Optional (for CuTe DSL importer syntax validation):
# uv pip install --python .venv/bin/python nvidia-cutlass-dsl

# 5. Smoke-test host-only CUTLASS C++20 compilation on this laptop (no nvcc!)
g++ -std=c++20 -O2 -Ithird_party/cutlass/include -x c++ - -o /tmp/cute_smoke << 'EOF'
#include <cute/layout.hpp>
#include <cute/swizzle.hpp>
#include <cute/swizzle_layout.hpp>
#include <iostream>
int main() {
  using namespace cute;
  auto L = composition(Swizzle<3,3,3>{}, make_layout(Shape<_8,_64>{}, Stride<_64,_1>{}));
  std::cout << "L(3, 5) = " << L(3, 5) << "\n";
}
EOF
/tmp/cute_smoke && rm /tmp/cute_smoke
```

---

## 2. Repository & Lean 4 Module Architecture

```text
/home/dan/Documents/code/verify/
├── lean-toolchain                  # leanprover/lean4:v4.36.0
├── lakefile.toml                   # Zero-Mathlib Lake config (lib CuteVerify + exe cute-verify)
├── RESEARCH_INVESTIGATION.md       # Proposal audit & literature findings
├── PROJECT_PLAN.md                 # This execution plan
├── CuteVerify/
│   ├── Core/
│   │   ├── HTuple.lean             # Non-empty HTuple α, rank, depth, size, flatten, congruence (~), weak congruence (≲)
│   │   ├── Shape.lean              # Shape = HTuple PosNat, compatibility (⪯), colex idx2crd / crd2idx + bijection proofs
│   │   ├── Semimodule.lean         # IntSemimodule typeclass (Int, ScaledBasis E<i>, BitVec XOR)
│   │   ├── Layout.lean             # Layout (S : Shape) (D : Stride), eval, cosize, completeness, semi-linearity
│   │   └── Slice.lean              # Coordinate slicing, slice_and_offset, sub-layout extraction
│   ├── Algebra/
│   │   ├── Coalesce.lean           # coalesce + functional equivalence theorem
│   │   ├── Compose.lean            # Composable predicate (divisibility eqs 20–21), compose + soundness theorem
│   │   ├── Complement.lean         # complement (tractable/non-negative strides) + disjointness & tiling coverage proofs
│   │   ├── Inverse.lean            # right_inverse, left_inverse + section/retraction identities
│   │   ├── Divide.lean             # logical_divide, zipped_divide, tiled_divide + lossless factorization theorems
│   │   └── Product.lean            # logical_product, zipped_product, tiled_product
│   ├── Swizzle/
│   │   ├── Swizzle.lean            # Exact CUTLASS Swizzle(B, M, S : Int) with |S| ≥ B, involution & bijection proofs
│   │   ├── ComposedLayout.lean     # ComposedLayout (Outer, Offset, Inner), upcast / downcast (bits <-> elements)
│   │   └── HardwareAtoms.lean      # SM90 GMMA/TMA (INTER, SW32, SW64, SW128) & SM100 UMMA/TMA (SW128_32B, SW128_64B)
│   ├── Hardware/
│   │   ├── BankModel.lean          # Multi-width (1B/2B/4B/8B/16B), multi-phase (32/16/8 lanes), ldmatrix/stmatrix, word broadcast, k-way conflict degree
│   │   ├── CoalesceModel.lean      # 32B-sector & 128B-line global memory transaction count model
│   │   ├── BoundsModel.lean        # In-bounds + i32/u32/i64 no-overflow safety model
│   │   └── DescriptorModel.lean    # SM90 wgmma/TMA & SM100 tcgen05/TMA SMem descriptor conformance predicates
│   ├── Tactics/
│   │   ├── Normalize.lean          # Canonical normal form & modular swizzle-window reduction (BitVec 7–10)
│   │   ├── Counterexample.lean     # Fast (<5ms) executable conflict finder (phase, lane1, lane2, bank, offsets)
│   │   ├── BankConflict.lean       # `prove_bank_conflict_free` (modular lift + bv_decide)
│   │   ├── Coalesced.lean          # `prove_coalesced` (32B-sector bound via omega/grind)
│   │   ├── InBounds.lean           # `prove_in_bounds` (dynamic M,N,K bounds & overflow via omega/grind)
│   │   └── Descriptor.lean         # `prove_valid_descriptor` (SM90/SM100 TMA/WGMMA/UMMA alignment & atom checks)
│   ├── Bridge/
│   │   ├── CppExporter.lean        # Verified C++20 CUTLASS header emitter + static_assert certificates
│   │   ├── CuteDslParser.lean      # Parser for CuTe DSL (Python) & CUTLASS C++ layout expressions -> Lean AST
│   │   └── CLI.lean                # `cute-verify` CLI (`--arch sm90|sm100`, `--check bank|coalesce|bounds|descriptor`)
│   └── Benchmarks/
│       ├── CutlassSM90.lean        # Hopper wgmma FP16/BF16/FP8 GEMM layouts
│       ├── CutlassSM100.lean       # Blackwell tcgen05 GEMM & SW128_32B layouts
│       ├── FlashAttn.lean          # FlashAttention-3 & -4 Q/K/V layouts (head dims 64, 128, 192)
│       └── TransposeReduce.lean    # Warp-lane transpose & reduction tiles
├── tests/
│   ├── diff_pycute/                # Hypothesis + pytest differential fuzzer (Lean CLI <-> PyCuTe)
│   ├── diff_cutlass_cpp/           # Host C++20 differential harness (Lean CLI <-> CUTLASS C++ headers)
│   ├── exported_headers/           # Compile-checked generated C++20 headers (g++ 13 & clang++ 18)
│   └── gpu_validation/             # CUDA kernels + Nsight Compute (`ncu`) mutation harness for remote H100/B200
└── third_party/
    └── cutlass/                    # Shallow clone of NVIDIA/cutlass (git-ignored)
```

---

## 3. 16-Week Phased Roadmap, Deliverables & Verification Gates

### Phase 1 (Weeks 1–4): Core Layout Algebra & Differential Fuzzing Foundation
**Goal:** Machine-checked core CuTe representation (`arXiv:2603.02298v2` §§2–3.3) with zero `sorry` and automated differential testing against PyCuTe and host C++20 CUTLASS from Week 2 onward.

| Week | Concrete Tasks | Key Theorems / Artifacts | Exit Verification Gate |
| :--- | :--- | :--- | :--- |
| **W1** | Bootstrap `elan`/Lean 4.36.0, Lake workspace, `third_party/cutlass`, `uv` venv. Implement `HTuple`, `Shape` (`PosNat`), `rank`, `depth`, `size`, `flatten`, congruence (`~`), weak congruence (`≲`), compatibility (`⪯`). | `size_flatten`, `congruence_equiv`, `weak_congruence_preorder`, `compat_preorder`. | `LEAN_NUM_THREADS=4 lake build` passes; host C++20 CuTe smoke test passes. |
| **W2** | Implement **colexicographical** `idx2crd` & `crd2idx`, `IntSemimodule` (`Int`, `ScaledBasis`), `Layout`, `eval`, `cosize`, and `Slice`. Build JSON/CLI evaluator bridge + first **PyCuTe differential test suite**. | `crd2idx_idx2crd` (`∀ i < size S, crd2idx (idx2crd i S) S = i`), `idx2crd_crd2idx`, `eval_flatten_eq`, `slice_offset_sound`. | 0 `sorry`; 1,000+ randomized Hypothesis differential cases match PyCuTe 100%. |
| **W3** | Implement `coalesce` (flat + mode-wise profile) and **host C++20 CUTLASS differential harness** (matching `test/unit/cute/core/coalesce.cpp`). | `coalesce_size`, `coalesce_eval` (`∀ i < size L, (coalesce L).eval i = L.eval i`), `coalesce_idempotent`. | 0 `sorry`; 100% agreement with both PyCuTe and CUTLASS `coalesce.cpp` test vectors. |
| **W4** | Implement decidable `Composable A B` (stride divisibility Eq. 20 & shape divisibility Eq. 21 from `arXiv:2603.02298v2`) and `compose : Layout → Layout → Option Layout` (by-mode & tiler support). | `compose_sound`: `Composable A B → compose A B = some R → ∀ i < size B, R.eval i = A.eval (B.eval i)`; `compose_assoc` (when composable). | 0 `sorry`; 5,000+ differential fuzz tests vs PyCuTe & CUTLASS `composition.cpp`; Phase 1 tagged release. |

---

### Phase 2 (Weeks 5–8): Extended Algebra, Exact `Swizzle<B,M,S>`, `ComposedLayout`, & SM90/SM100 Atoms
**Goal:** Complete the full CuTe algebraic operator suite + bit-exact CUTLASS swizzle & hardware atom formalization.

| Week | Concrete Tasks | Key Theorems / Artifacts | Exit Verification Gate |
| :--- | :--- | :--- | :--- |
| **W5** | Implement `complement` (explicit tractability / non-negative stride preconditions) and `right_inverse` / `left_inverse`. | `complement_disjoint`, `complement_cosize_bound`, `right_inverse_spec` (`L (L⁻¹_R i) = i` on contiguous domain), `left_inverse_spec` (`L⁻¹_L (L i) = i` for injective `L`). | 0 `sorry`; differential tests pass against CUTLASS `complement.cpp`, `inverse_right.cpp`, `inverse_left.cpp`. |
| **W6** | Implement `logical_divide`, `zipped_divide`, `tiled_divide`, `logical_product`, `zipped_product`, `tiled_product`. | `logical_divide_tiling_bijection` (lossless factorization into `(intra_tile, tile_idx)`), `logical_product_eval`, `zipped_divide_equiv`. | 0 `sorry`; differential tests pass against CUTLASS `logical_divide.cpp` and `logical_product.cpp`. |
| **W7** | Implement **exact CUTLASS `Swizzle (B M : Nat) (S : Int)`** (`|S| ≥ B`) over `BitVec 32` & `BitVec 64`, plus `ComposedLayout (Outer, Offset, Inner)` and `upcast`/`downcast` (bits ↔ elements). | `swizzle_involution` (`|S| ≥ B → sw (sw x) = x`), `swizzle_bijective`, `swizzle_window_mod` (bits `≥ M+B+|S|` untouched; only bits `[M..M+B+|S|)` interact), `upcast_swizzle_sound`. | 0 `sorry`; `bv_decide` proves involution & bijectivity for all hardware parameter tuples; 100% match vs `pycute/swizzle.py` and `swizzle_layout.cpp`. |
| **W8** | Formalize SM90 Hopper (`GMMA::Layout_{MN,K}_{INTER,SW32,SW64,SW128}_Atom`) and SM100 Blackwell (`UMMA::Layout_*_SW128_32B_Atom`, `SW128_64B`) + TMA swizzle descriptor mappings (`copy_traits_sm90_tma_swizzle.hpp`). | Hardware atom bijection & alignment theorems (`max_alignment`, 16B/32B/64B base preservation, TMA mode mapping soundness). | 0 `sorry`; all SM90/SM100 atom offset tables match CUTLASS C++ headers bit-for-bit; Phase 2 tagged release. |

---

### Phase 3 (Weeks 9–12): Hardware Memory Models & Automated Proof Tactics
**Goal:** Achieve `> 90%` full-automation discharge rate and `< 2.0s` mean verification latency per tile layout on this 4-core laptop, with concrete counterexamples on failure.

| Week | Concrete Tasks | Key Theorems / Artifacts | Exit Verification Gate |
| :--- | :--- | :--- | :--- |
| **W9** | Implement `Hardware/BankModel.lean`: parameterized by `AccessWidth` (`b8/b16/b32/b64/b128`, `ldmatrix.x1/x2/x4`), sub-warp phases (32/16/8 lanes), multi-bank lane footprints, word-level (`addr/4`) broadcasts, and exact `k`-way conflict degree. Implement `CoalesceModel.lean` (32B sectors), `BoundsModel.lean`, `DescriptorModel.lean`. | Equivalence lemmas between `k`-way conflict degree = 1 and `BankConflictFree`; modular reduction theorem lifting `BitVec W` (`W ≤ 10`) bank-conflict freedom to arbitrary aligned outer/symbolic offsets. | 0 `sorry`; unit tests verify known conflict-free vs 2/4/8/16/32-way conflicting patterns across 32b/64b/128b widths. |
| **W10** | Implement `Tactics/Normalize.lean` (canonical polynomial normal form + `mod 2^W` reduction), `Tactics/Counterexample.lean` (`< 5ms` executable conflict finder), and `Tactics/BankConflict.lean` (`prove_bank_conflict_free`). | Tactic discharges concrete & semi-symbolic layouts via `omega`/`grind` outer reduction + `bv_decide` on `BitVec W` (`W ≤ 10`); emits `(phase, lane1, lane2, bank, addr1, addr2)` on failure. | Latency benchmark on `dan-Galago-Pro`: `< 1.0s` median / `< 2.0s` mean on SM90/SM100 swizzled tiles; 0 false positives on 128-bit vectorized loads. |
| **W11** | Implement `prove_coalesced` (32B-sector optimality via `omega`/`grind`), `prove_in_bounds` (dynamic symbolic `M, N, K` bounds + `i32`/`u32` no-overflow via `omega`/`grind`), and `prove_valid_descriptor` (SM90 `wgmma`/TMA & SM100 `tcgen05`/TMA conformance). | Automated tactics handling symbolic batch/tile sizes + alignment hypotheses (`base % 128 = 0`, `K % 64 = 0`). | All 4 tactics discharge unit + regression suite without manual lemmas; counterexamples tested on injected overflow/misalignment bugs. |
| **W12** | Stress-test tactics across 128-thread warpgroup TV layouts, non-power-of-two head dims (`D = 192`, `96`), multi-stage pipelines, and negative-stride edge cases. Profile & optimize tactic compilation/memory on this laptop. | Latency & automation scorecard on local CPU (`> 90%` auto-discharge, `< 2.0s` mean latency, `< 3 GiB` peak RSS). | Regression CI passes cleanly with `LEAN_NUM_THREADS=4 lake build`; Phase 3 tagged release. |

---

### Phase 4 (Weeks 13–16): C++/CuTe DSL Bridge, Production Benchmarks, Remote GPU Validation & Paper
**Goal:** Production-usable CLI + C++20 exporter + CuTe DSL importer, full benchmark evaluation, physical H100/B200 Nsight Compute cross-validation, and publication-ready artifact.

| Week | Concrete Tasks | Deliverables | Exit Verification Gate |
| :--- | :--- | :--- | :--- |
| **W13** | Build `CppExporter.lean` (generates idiomatic `cute::Layout`/`cute::Swizzle`/`cute::ComposedLayout` C++20 headers with `static_assert` verification certificates) and `CuteDslParser.lean` + `cute-verify` CLI (parses Python CuTe DSL & CUTLASS C++ layout expressions). | Working `cute-verify --arch sm90|sm100 --layout ...` CLI + C++ header generator. | Every exported C++20 header compiles cleanly against `third_party/cutlass` under both `g++ 13.3` and `clang++ 18.1` (`-std=c++20 -Wall -Werror`). |
| **W14** | Encode & verify full production benchmark suite in `CuteVerify/Benchmarks/`: CUTLASS 3.x/4.x SM90 `wgmma` (FP16/BF16/FP8) & SM100 `tcgen05` GEMMs, FlashAttention-3 & -4 Q/K/V layouts (`D = 64, 128, 192`), and warp transpose/reduction tiles. Generate systematic **mutation suite** (stride tweaks, swapped/wrong swizzle bits, bad padding, unaligned offsets). | Automated benchmark runner outputting automation rate, mean/p95 latency, and mutation detection matrix. | `> 90%` auto-discharge rate and `< 2.0s` mean latency locally on `dan-Galago-Pro`; 100% of injected bank-conflict/bounds mutations caught with exact counterexamples. |
| **W15** | **Remote GPU Cross-Validation (~4–8 GPU-hours on 1× H100 + 1× B200):** Run minimal CUDA micro-kernels instantiating each verified & mutated layout through `ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,...`. Compare Lean static verdicts (and predicted `k`-way conflict degree) against hardware counters. | Hardware cross-validation report & CSV logs proving **0% false positives / 0% false negatives** vs Nsight Compute. | 100% verdict concordance between Lean 4 static proofs and H100/B200 Nsight Compute counters across all positive and mutated layouts. |
| **W16** | Polish documentation, package reproducible artifact (Dockerfile/devcontainer + Lake manifest + benchmark scripts), finalize paper draft (with corrected citations vs `arXiv:2603.02298v2`, `mdspan-cute`, `TensorLean`, and `lean_kernel_verify`). | Open-source Lean 4 package, CLI binary, reproducible artifact bundle, and camera-ready paper draft. | Clean end-to-end reproduction (`lake build`, `pytest`, C++ header compile, benchmark tables) passes from scratch on a clean checkout. |

---

## 4. Hardware Cross-Validation Protocol (Remote H100 / B200)

Since `dan-Galago-Pro` has no NVIDIA GPU, isolate all GPU execution into `tests/gpu_validation/`:
1. **Local preparation (Weeks 13–14, CPU-only):**
   - Generate standalone `.cu` micro-benchmark harnesses from the Lean-exported C++20 headers (`#include "verified_layouts.hpp"`), instantiating:
     - Positive (Lean-verified) layouts across SM90 (`wgmma`, `ldmatrix`, `ld.shared.b32/b64/b128`, TMA) and SM100 (`tcgen05`, `SW128_32B`).
     - Systematic mutations (e.g., `Swizzle<3,3,3>` → `Swizzle<2,3,3>` or `Swizzle<0,3,3>`, stride +1/-1, base offset +4B/+8B, head dim 192 unpadded vs padded).
2. **Remote execution (Week 15, ~2–4 hrs H100 + ~2–4 hrs B200):**
   - Compile with `nvcc -std=c++20 -arch=sm_90a` (H100) and `-arch=sm_100a` (B200).
   - Profile via:
     ```bash
     ncu --csv --metrics \
       l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,\
       l1tex__data_pipe_lsu_wavefronts_mem_shared.sum,\
       l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
       l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum \
       ./layout_bench
     ```
   - Assert automated concordance:
     - Lean `PASS` (`BankConflictFree`) ⇔ `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum == 0`.
     - Lean `FAIL` (with predicted `k`-way conflict) ⇔ non-zero hardware bank conflicts matching predicted phase/way scaling.
     - Estimated cloud cost: **~$25–$60 total** at on-demand H100/B200 rates.

---

## 5. Updated Risk Register & Mitigations

| Risk | Severity | Concrete Mitigation |
| :--- | :--- | :--- |
| **`Swizzle` / `ComposedLayout` divergence from CUTLASS C++** | High | Fixed upfront via primary-source spec (`B=BBits`, `M=MBase`, signed `S` with `\|S\|≥B`, `ComposedLayout`, `upcast`/`downcast`); enforced continuously via Week 2+ PyCuTe & host C++20 differential fuzzing. |
| **False positives vs Nsight Compute on vectorized loads / `wgmma`** | High | Model access width (`b8..b128`, `ldmatrix`), sub-warp phases (32/16/8 lanes), word broadcasts (`addr/4`), and separate descriptor-conformance checks for TMA/`wgmma`/`tcgen05`. |
| **`bv_decide` timeout or RAM spike on 15 GiB laptop** | Medium | Zero-Mathlib build; `LEAN_NUM_THREADS=4 lake build`; fast `<5ms` executable counterexample pre-check; modular reduction to `BitVec 7..10` swizzle window + `omega`/`grind` outer symbolic lifting. |
| **Partial `compose` & `complement` edge cases (0/negative strides)** | Medium | Explicit `Composable` / `Tractable` decidable predicates + `Option Layout` return types + `ComposedLayout` fallback matching `arXiv:2603.02298v2` §3.3. |
| **Overlap with Meta `lean_kernel_verify` / `TensorLean` in peer review** | Medium | Emphasize symbolic parametric proofs (all `M,N,K`), performance-critical layout properties (bank conflicts, coalescing, swizzle descriptors), and zero-`native_decide` kernel-checked proofs. |

---

## 6. Immediate Next Action Checklist (Ready to Start Now)

When you are ready to begin implementation on this machine:
1. Run the **Day-1 Bootstrap Commands** in Section 1.2 (install `elan` + Lean 4.36.0, clone `third_party/cutlass`, create `.venv`, run the host C++20 CuTe smoke test).
2. Review and confirm any preferred project name / repo license (e.g., Apache-2.0 or BSD-3-Clause to match CUTLASS) and target paper venue.
3. Kick off **Phase 1, Week 1**: `CuteVerify/Core/HTuple.lean` and `CuteVerify/Core/Shape.lean` with colexicographical `idx2crd`/`crd2idx` bijection proofs.
