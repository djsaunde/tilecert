# Research Investigation: Verified CuTe Layout Algebra & Bank-Conflict Proofs in Lean 4

> **Source Proposal:** [Google Doc — *Research Proposal: Verified CuTe Layout Algebra and Bank-Conflict Proofs in Lean 4*](https://docs.google.com/document/d/1eOhVd4hj4BRqoXYJQifk39l2WtAsThsVD6gKdkbs9PI/edit)
> **Audit Date:** 2026-12-04
> **Target Workstation:** `dan-Galago-Pro` (Ubuntu 24.04, Intel i5-1135G7 4C/8T, 15 GiB RAM, 276 GB free NVMe, CPU-only / no local NVIDIA GPU)

---

## 1. Executive Verdict

**The research proposal is strong, timely, and well-scoped — with high publication and practical impact potential — and is ~95% executable on this local CPU-only laptop.**

However, primary-source verification against Cris Cecka's CuTe paper (`arXiv:2603.02298v2`), NVIDIA CUTLASS source headers (`include/cute/*.hpp`), PyCuTe (`python/pycute/*.py`), Meta's `lean_kernel_verify`, and `TensorLean` (`arXiv:2612.05654`) uncovered **six substantive technical bugs/gaps in the proposal's specification** and **several factual/positioning adjustments** that must be corrected before writing Lean 4 code. Fixing these upfront avoids weeks of chasing unprovable theorems or building a bank-conflict model that produces false positives against Nsight Compute.

### Top Takeaways
1. **Strong strategic niche confirmed:** Neither `TensorLean` (post-hoc PTX functional correctness) nor Meta's `lean_kernel_verify` (concrete case-file PTX safety via `native_decide`) verifies **symbolic CuTe layout algebra**, **shared-memory bank-conflict freedom**, **global memory coalescing**, or **TMA/WGMMA/UMMA swizzle-atom conformance**.
2. **Six spec issues must be fixed before coding:**
   - The proposal's `swizzle_op` swaps `B` and `M` relative to CUTLASS's `cute::Swizzle<B, M, S>`, omits negative `S`, and omits the required `|S| >= B` precondition (without which involution is **false**).
   - Unconditional layout composition `(L1 ∘ L2)(c) = L1(L2(c))` is **mathematically false** without CuTe's stride/shape divisibility conditions — `ComposedLayout<Outer, Offset, Inner>` must be a first-class type.
   - The bank-conflict equation `(L_TV(l1, v) / 4) mod 32 = (L_TV(l2, v) / 4) mod 32` over all 32 lanes ignores **access width** (64-bit half-warp / 128-bit quarter-warp multi-phase transactions and multi-bank footprints), **word-level broadcasts**, and **hardware descriptor-driven reads** (`wgmma`, `tcgen05`, TMA).
   - CuTe coordinates are **colexicographical** (column-major / innermost-first), not lexicographical, and strides generalize to **integer-semimodules** (`arXiv:2603.02298v2` §2.3.1).
   - Global coalescing `max - min < CacheLineBytes` both rejects valid 128-bit vectorized loads (`512B` span = 100% coalesced) and misses unaligned cache-line crossings; it must be formulated over **distinct 32-byte sectors**.
   - Direct `BitVec 32` bit-blasting across 496 lane pairs risks exceeding the `< 2.0s` latency budget unless reduced to the swizzle window (`BitVec 7`–`BitVec 10`) with a reusable modular lifting lemma.
3. **Excellent fit for this laptop:** Lean 4.36.0 (`Init` + `Std` with built-in `BitVec`, `omega`, `grind`, and `bv_decide`/CaDiCaL — **without Mathlib**), PyCuTe, and host-compiled CUTLASS C++20 CuTe headers (`g++ 13.3` / `clang++ 18.1`, no CUDA toolkit required) all run natively on CPU within 15 GiB RAM. Only final Nsight Compute hardware counter validation requires ~4–8 hours of remote H100/B200 GPU time.

---

## 2. Primary-Source Literature & Competitive Verification

Every citation and competitive claim in the proposal was checked directly against primary sources (arXiv PDFs/abstracts, GitHub repositories, and CUTLASS headers):

| Work | Proposal Claim | Primary-Source Verification | Corrections / Strategic Implications |
| :--- | :--- | :--- | :--- |
| **CuTe Layout Representation and Algebra** (Cris Cecka, [`arXiv:2603.02298v2`](https://arxiv.org/abs/2603.02298v2), Mar 2 / rev. Jul 29, 2026, 35 pp.) | Formalizes hierarchical shapes, strides, composition, complement, logical division, and XOR swizzle; manual paper proofs + PyCuTe. | **Confirmed**, with an important bonus for our novelty: v2 covers `HTuple`, `Shape` (colex coordinates, compatibility, out-of-bounds), `Stride` (integer-semimodules), `Layout`, `Tensor`/slicing, `Concatenate`, `Coalesce`, `Composition` (with divisibility conditions), `Right/Left-Inverse`, `Complement`, `Logical Product`, `Logical Divide`. | **Important:** v2 does **not** formalize `Swizzle<B,M,S>`, `ComposedLayout`, `upcast`/`downcast`, or SM90/SM100 TMA/WGMMA/UMMA atoms (only briefly showing XOR semimodules in Fig. 4c). Formalizing these in Lean 4 extends beyond the paper itself. |
| **mdspan-cute** (Weyl AI, [weyl-website.vercel.app/plan/mdspan-cute](https://weyl-website.vercel.app/plan/mdspan-cute/), Jan 23, 2026) | Partial Lean 4 prototype (26 theorems on flat/shallow layouts) targeting C++23 `std::mdspan` + RapidCheck. | **Confirmed.** `VillaStraylight.lean` contains 26 theorems with 0 `sorry` bridging CuTe layouts to `std::mdspan` with RapidCheck property extraction. | Scope gap holds: no complete hierarchical layout algebra, no automated `bv_decide` bank-conflict tactics, no SM90/SM100 hardware atom verification. |
| **TensorLean** (Qiang, Yang, Rong, Gu — Columbia / CertiK, [`arXiv:2612.05654`](https://arxiv.org/abs/2612.05654), Dec 3, 2026) | Post-hoc PTX verification (SM70–SM90); discovered 72 bugs across production CUDA libraries. | **Confirmed real**, but **two factual errors** in proposal: (1) uncovered **66 unique bugs** (across 888 of 2,078 instances in 143 kernels), not 72; (2) covers **FlashAttention-4 (Blackwell SM100)** as well as FA-2/3, DeepGEMM, and Liger Kernel. | Completely complementary: TensorLean verifies functional correctness, data-race freedom, termination, and FP round-off bounds of compiled PTX — **not** symbolic layout algebra, bank conflicts, or coalescing. Fix the "66 bugs" and "SM70–SM100" details in any paper/proposal revision. |
| **lean_kernel_verify (LKV)** (Meta, [`facebookresearch/lean_kernel_verify`](https://github.com/facebookresearch/lean_kernel_verify), Nov 2026, Lean 4.34.0) | Lowers Triton/TLX & CuTe DSL IR into Lean 4 for safety properties (bounds, hangs, races, barriers). | **Confirmed.** Translates compiled PTX to KIR and checks 9 safety specs (`P0-1`..`P0-7`, `P1-1`..`P1-2`) on **concrete case-file inputs** using `native_decide`. README explicitly states: *"Verdicts cover the inputs of the case file, not every shape. LKV does not check numerics, performance, or race and deadlock freedom in general."* | **Crucial differentiation:** LKV's `P0-1` already checks concrete global bounds & `i32`/`i64` wrap on Blackwell CuTe DSL kernels. Our paper must emphasize **3 unique advantages over LKV**: (1) **symbolic/universal** quantification over dynamic shapes `M, N, K`, (2) **performance-critical memory layout guarantees** (bank-conflict freedom, coalescing, swizzle-atom conformance) that LKV omits, and (3) **kernel-checked proofs** (`bv_decide` LRAT + `omega`/`grind`) without `native_decide`'s compiler-trust assumption. |

### 2.1 Critical Prior Art Missing from the Proposal (Deep-Dive Findings)

A broader sweep across GitHub, arXiv, and 2025–2026 PL/architecture venues uncovered **nine additional directly relevant works** omitted from the proposal — including **two existing Lean 4 CuTe formalizations** and a **POPL 2026 mechanized bank-conflict analyzer**:

| Work | Venue / Repo / Date | What Is Already Done | What Is Still Missing (Our Unclaimed Gap) |
| :--- | :--- | :--- | :--- |
| **Layouts and Carries** (Auden Venn) | [`audenvenn/layouts-and-carries`](https://github.com/audenvenn/layouts-and-carries) (Nov 20, 2026) | **~1,500-line Lean 4 + Mathlib formalization (`0 sorry`)** of **flat** CuTe layouts: carry identity, `coalesce` normal form, exact composition formula + carry-defect criterion, single-field right-shift `swizzle_involutive`/`swizzle_xor`; differential tests vs PyCuTe, NVlabs/CuTe, and host-compiled C++ CuTe (using redistributable CUDA `cccl`/`cuda_crt`/`cuda_cudart` headers). | **No** hierarchical `HTuple`, **no** mechanized `complement`/`logical_divide`/`inverse`, **no** `ComposedLayout`/`upcast`/`downcast`, **no** negative-shift swizzles, **zero** GPU bank-conflict / coalescing / TMA / `wgmma` / `tcgen05` models or `bv_decide` tactics; requires multi-GB Mathlib. |
| **formal-CuTe** | [`for-all-dev/formal-CuTe`](https://github.com/for-all-dev/formal-CuTe) (Apr 2026) | Lean 4 formalization of Colfax's `Tuple`/`Nest` categories + `Cuda2Lean` FLOPs attestation (still has `sorry`s in `Operations.lean` & `Encode.lean`). | Incomplete proofs (`sorry`s); **no** swizzles, **no** bank conflicts, **no** coalescing, **no** hardware descriptors or automated tactics. |
| **Amanda Liu PhD Thesis** (MIT, Chlipala/Ragan-Kelley) | *A Verified Approach to High-Performance Tensor-Program Optimization* (2026, Rocq/Coq) | Formalizes a CuTe fragment (`concatenation`, `coalesce`, `composition`) in Rocq (Venn notes missing interference condition in §6.4.3). | Rocq-only, partial algebra, **no** swizzles, **no** bank conflicts or SM90/SM100 hardware models. |
| **Categorical Foundations for CuTe Layouts** (Carlisle, Shah, Stern, VanKoughnett — Colfax) | [`arXiv:2601.05972`](https://arxiv.org/abs/2601.05972) + [`ColfaxResearch/layout-categories`](https://github.com/ColfaxResearch/layout-categories) (Jan 2026) | Rigorous category-theoretic (`Tuple`, `Nest`) paper + Python library for tractable non-negative layouts. | No mechanized proofs, no swizzles, no GPU bank-conflict/coalescing verification. |
| **Pico** (Blike, Zicarelli, Sathiyamoorthy, Lange, Cogumbreiro) | **POPL 2026** (*A Modular Static Cost Analysis for GPU Warp-Level Parallelism*, mechanized in Rocq) | Static relational-cost analysis for warp-level CUDA loops (parametric over **bank conflicts** & **uncoalesced accesses**, handles thread divergence; outperforms **RaCUDA** [POPL 2021]). | Targets classical affine/divergent CUDA loops — **not** CuTe layouts, **not** bitwise XOR `Swizzle<B,M,S>` / `ComposedLayout`, **not** multi-width `b64`/`b128`/`ldmatrix` phases, and **not** SM90 `wgmma`/TMA or SM100 `tcgen05`/TMA descriptors. |
| **TxVerify** (MLC-AI) | GitHub / MLC-AI (2026, Lean 4) | PTX-level Lean 4 verification (Core/Assumption split) for safety (data races), progress, termination, and functional correctness on FlashAttention-4 / FlashMLA / Blackwell GEMMs. | Functional/concurrency safety only — **no** bank-conflict, coalescing, or CuTe layout-algebra verification. |
| **Linear Layouts** (Zhou et al. — OpenAI/AMD Triton) | **ASPLOS 2026** ([`arXiv:2505.23819`](https://arxiv.org/abs/2505.23819)) | Unifies power-of-two GPU layouts & XOR swizzles as $\mathbb{F}_2$ binary matrices inside the Triton compiler. | Compiler IR (power-of-two only), not mechanized in a theorem prover, no formal proof certificates for CuTe/CUTLASS. |
| **ISL Layout Modeling** (Bhaskaracharya, Acharya, Hagedorn, Grover — NVIDIA) | [`arXiv:2511.10374`](https://arxiv.org/abs/2511.10374) (Nov 2025) | Encodes CuTe and Triton Linear Layouts into the Integer Set Library (ISL) for compiler transformations. | Unverified C/ISL compiler analysis — no machine-checked proofs or bank-conflict tactic suite. |
| **LEGO** / **Axe (TIRx)** | `arXiv:2505.08091` (2025) / `arXiv:2601.19092` (2026) | Layout DSLs for GPU code generation. | Codegen languages, not formal verification frameworks. |

### 2.2 Strategic Pivot Recommendation (Avoid Redundancy!)
Because **`audenvenn/layouts-and-carries` (Nov 20, 2026)** already mechanized core flat CuTe algebra (`coalesce`, carry-defect `compose`, basic `swizzle_involutive`) in Lean 4, and **LKV / TensorLean / TxVerify** already own PTX safety/functional verification:
- **Do NOT spend months re-proving pure flat CuTe layout algebra as the headline contribution.** Keep the algebraic core lean, fast, zero-Mathlib, and focused on what real kernels actually need (including `complement`, `logical_divide`, `ComposedLayout`, `upcast`/`downcast`, and exact `Swizzle<B,M,S>` with signed `S` and `|S| ≥ B`).
- **Make the headline contribution the completely unclaimed space:** **Automated, kernel-checked Lean 4 verification of GPU memory-layout *performance & hardware conformance* for swizzled CuTe / Hopper (`wgmma`/TMA) & Blackwell (`tcgen05`/TMA) kernels** — covering multi-width/multi-phase shared-memory bank conflicts (`b8`–`b128`, `ldmatrix`), 32B-sector global coalescing, descriptor legality, `<2s` `bv_decide`+`omega` tactics with counterexamples, CUTLASS C++20/CuTe DSL bridging, and empirical H100/B200 Nsight Compute cross-validation.
- **Bonus engineering takeaway from `layouts-and-carries`:** We can compile real CUTLASS C++20 CuTe headers host-only on this laptop (zero GPU required) using NVIDIA's redistributable header-only archives (`cccl`, `cuda_crt`, `cuda_cudart`)!

---

## 3. Technical & Mathematical Deep-Dive: 6 Bugs & Gaps to Fix

### Finding 1 (Critical): `Swizzle<B, M, S>` Parameter Swap, Signed Shift, and Missing Involution Precondition
**Proposal (Section 4.1):**
```lean
-- Proposal's definition (INCORRECT vs CUTLASS):
-- B = Base bits, M = Mask bits, S : Nat
def swizzle_op (B M S : Nat) (addr : BitVec 32) : BitVec 32 :=
  let mask := ((1 <<< M) - 1) <<< (B + S)
  let msk_bits := (addr &&& mask) >>> S
  addr ^^^ msk_bits
```
**Ground Truth (`NVIDIA/cutlass/include/cute/swizzle.hpp` & `python/pycute/swizzle.py`):**
- `B` (`BBits`, `B ≥ 0`) = **number of bits in the XOR mask**, NOT base bits.
- `M` (`MBase`, `M ≥ 0`) = **number of least-significant untouched base bits**, NOT mask bits.
- `S` (`SShift`, `S : Int`) = **signed shift distance** (`S > 0` shifts right; `S < 0` shifts left), with mandatory precondition **`|S| ≥ B`**.
- Exact CUTLASS formula:
  - `bit_msk = (1 <<< B) - 1`
  - `yyy_msk = bit_msk <<< (M + max 0 S)`
  - `zzz_msk = bit_msk <<< (M - min 0 S)`
  - `apply(offset) = offset ^^^ shiftr (offset &&& yyy_msk) S`

**Why this matters:**
1. Swapping `B` and `M` silently mis-verifies every asymmetric swizzle atom — including Hopper/Blackwell `Swizzle<1,4,3>` (32B), `Swizzle<2,4,3>` (64B), `Swizzle<3,4,3>` (128B), and Blackwell `Swizzle<2,5,2>` (128B w/ 32B base)!
2. Without `|S| ≥ B`, `yyy_msk` and `zzz_msk` **overlap**, so `swizzle_op` is **not an involution** (e.g., for `B=2, M=0, S=1`, `yyy_msk = 0b110`, `zzz_msk = 0b011`, and `swizzle(swizzle(0b100)) = 0b111 ≠ 0b100`).
3. **Byte-space vs element-space swizzling (`upcast`/`downcast`):** In `include/cute/atom/mma_traits_sm90_gmma.hpp` and `mma_traits_sm100.hpp`, hardware atoms are defined in **bits** (e.g., `Swizzle<3,4,3>` with `smem_ptr_flag`, or `Swizzle<2,5,2>` for Blackwell `SW128_32B`) and converted to element indices via `upcast<sizeof_bits<T>>` (yielding e.g. `Swizzle<3,3,3>` for FP16/BF16 and `Swizzle<3,2,3>` for FP32). Formalizing `upcast`/`downcast` and byte-offset normalization is essential to match real CUTLASS headers!

**Verified CUTLASS Hardware TMA/WGMMA/UMMA Swizzle Table (`copy_traits_sm90_tma_swizzle.hpp`, `mma_traits_sm90_gmma.hpp`, `mma_traits_sm100.hpp`):**
| Hardware Mode | Arch | Byte-Space `Swizzle<B,M,S>` | Base Atom | Swizzle Span |
| :--- | :--- | :--- | :--- | :--- |
| `INTERLEAVE` / `DISABLE` | SM90, SM100 | `Swizzle<0, 4, 3>` | 16 B (`2^4`) | 16 B |
| `SW32` / `B32` | SM90, SM100 | `Swizzle<1, 4, 3>` | 16 B | 32 B |
| `SW64` / `B64` | SM90, SM100 | `Swizzle<2, 4, 3>` | 16 B | 64 B |
| `SW128` / `B128` (16B base) | SM90, SM100 | `Swizzle<3, 4, 3>` | 16 B | 128 B |
| `SW128_32B` (`B128`, 32B base) | SM100 (`tcgen05`) | `Swizzle<2, 5, 2>` | 32 B (`2^5`) | 128 B |
| `SW128_64B` (`B128`, 64B base) | SM100 | `Swizzle<2, 6, ...>` | 64 B (`2^6`) | 256 B |

---

### Finding 2 (Critical): Unconditional Composition Identity is False; `ComposedLayout` is Missing
**Proposal (Section 4.1):** Claims we formalize `L1 compose L2` such that `(L1 compose L2)(c) = L1(L2(c))` for arbitrary `L1, L2`.

**Ground Truth (`arXiv:2603.02298v2` §3.3.2–3.3.3 & `include/cute/layout_composed.hpp`):**
- Plain layout composition `A ∘ B` is **partial**: a single `Layout` representing `A(B(·))` exists only when `A` and `B` satisfy the **stride divisibility condition** (Eq. 20) and **shape divisibility condition** (Eq. 21) (e.g., `(4,2):(1,4) ∘ 2:3` and `(4,2):(1,4) ∘ 6:1` fail divisibility and have **no** equivalent plain `Layout`).
- When divisibility fails — or when composing a non-affine `Swizzle<B,M,S>` with an affine `Layout` — CUTLASS uses **`ComposedLayout<LayoutA, Offset, LayoutB>`** with semantics `(A ∘ offset ∘ B)(c) = A(offset + B(c))`.
- The explicit `Offset` field is **critical** for slicing/tiling swizzled shared memory tensors (keeping the swizzle aligned to the base pointer while shifting the sub-tile coordinate).

**Fix:**
1. Model `compose : Layout → Layout → Option Layout` (plus an explicit decidable `Composable A B` predicate), proving:
   `Composable A B → (compose A B = some R) → ∀ c, R.eval c = A.eval (B.eval c)`.
2. Make `ComposedLayout` (combining `Swizzle` or `Layout`, an `Int` offset, and an inner `Layout`) a first-class type in Phase 2, with verified slicing (`slice_and_offset`) and tiling laws.

---

### Finding 3 (Critical): Shared-Memory Bank-Conflict Model Must Account for Access Width, Sub-Warp Phases, Broadcasts, and Hardware Descriptors
**Proposal (Section 4.2):**
```
(L_TV(l1, v) / 4) mod 32 = (L_TV(l2, v) / 4) mod 32  and  L_TV(l1, v) ≠ L_TV(l2, v)
for all l1 ≠ l2 in [0, 31]
```
**Why this will cause false positives / false negatives vs Nsight Compute:**
1. **Multi-word access widths split warps into sub-warp transaction phases** on NVIDIA GPUs (SM70–SM120):
   - **1B / 2B / 4B (`ld.shared.b8/b16/b32`)**: 1 phase of **32 lanes** (`0..31`); each lane touches 1 bank (`(addr / 4) mod 32`).
   - **8B (`ld.shared.b64`)**: **2 phases of 16 lanes** (`0..15`, `16..31`); each aligned lane touches **2 consecutive banks** (`b, (b+1) mod 32`).
   - **16B (`ld.shared.b128` / `v4.u32`)**: **4 phases of 8 lanes** (`0..7`, `8..15`, `16..23`, `24..31`); each aligned lane touches **4 consecutive banks** (`b, b+1, b+2, b+3 mod 32`).
   - **`ldmatrix` / `stmatrix` (`.x1/.x2/.x4`)**: Lanes provide 16-byte row base addresses executed in hardware phases of 8 addresses (= 8 × 4 = 32 banks/cycle).
   - **Word-level broadcast rule**: Two lanes accessing the **same 4-byte word** (`addr1 / 4 = addr2 / 4`) incur **zero** bank conflicts even if their byte offsets differ (e.g., two lanes reading adjacent `fp16` elements inside the same 32-bit word). The proposal's `L_TV(l1, v) ≠ L_TV(l2, v)` would falsely flag sub-word broadcasts!
   - **Exact conflict degree (`way` count)**: Beyond binary conflict-free/conflicting, modeling the exact `k`-way conflict multiplicity per phase enables 1-to-1 quantitative comparison with Nsight Compute's `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` counter!
2. **`wgmma` (SM90) & `tcgen05` (SM100) SMem operands and TMA copies are NOT per-lane `ld.shared`:**
   - The Tensor Core / TMA hardware units consume **SMem Matrix Descriptors** (`SBO`, `LBO`, base address alignment, swizzle mode `INTER/SW32/SW64/SW128/SW128_32B`).
   - Therefore, our tactic suite should cleanly distinguish **two hardware verification predicates**:
     - `BankConflictFree (width : AccessWidth) (L_TV)` — for warp/warpgroup `ld.shared`/`st.shared`/`ldmatrix`/`stmatrix` loads & stores.
     - `ValidSmemDescriptor (arch : Arch) (swizzleMode) (L_smem)` — for SM90 `wgmma`/TMA and SM100 `tcgen05`/TMA descriptor conformance (checking atom divisibility, leading/stride byte offsets, 16B/32B/128B alignment, and bijectivity).

---

### Finding 4 (Moderate): Colexicographical Ordering, `HTuple` Well-Formedness, and Integer-Semimodule Strides
- **Colexicographical vs lexicographical:** Proposal Week 1–4 says *"lexicographical coordinates"*. `arXiv:2603.02298v2` §2.2.2 explicitly defines CuTe's canonical bijection `idx2crd`/`crd2idx` using **colexicographical** (column-major, leftmost/innermost-fastest) ordering.
- **`HTuple` invariants:** Using `tuple : List (HTuple α)` allows `tuple []` (empty tuple, problematic for `depth`/`rank`/empty products) and unnormalized singletons `tuple [atom n]` vs `atom n`. Define either a non-empty invariant (or explicit normalization/congruence rules matching `pycute/int_tuple.py` and `arXiv:2603.02298v2` §2.1).
- **Integer-semimodule strides & negative strides:** `arXiv:2603.02298v2` §2.3.1 parameterizes strides over an **integer-semimodule** `(M, +, ·)` (covering `Int`, coordinate `ScaledBasis` `E<i>`, and binary-XOR `BitVec`). Parametrizing `Layout` via a lightweight Lean 4 `class IntSemimodule (M : Type)` (with `Int` as the primary instance) stays faithful to the paper with negligible extra complexity. Also note that `complement`, `cosize`, and `0 ≤ layout(c)` require careful handling when strides are `0` (broadcast) or negative (reversed tiles).

---

### Finding 5 (Moderate): Global Memory Coalescing Condition Is Inaccurate for Vectorized & Unaligned Loads
**Proposal (Section 4.2):** Proves `max(L_global) - min(L_global) < CacheLineBytes`.
- **False negative:** A warp issuing `ld.global.v4.u32` (16B/lane, contiguous) spans `512B` (`max - min = 496 ≥ 128`), yet achieves **100% bus utilization** (16 contiguous 32B sectors = optimal!).
- **False positive:** A warp issuing `ld.global.u32` (4B/lane) starting at byte offset `16` has `max - min = 124 < 128`, yet touches **5** 32B sectors instead of the optimal 4 (80% efficiency)!
- **Fix:** Formalize coalescing over **distinct 32-byte memory sectors** (the actual L2/DRAM transaction granularity on Hopper/Blackwell):
  - `sectors(L_global, width) = |{ (L_global(l) + b) / 32 | l ∈ [0, 31], b ∈ [0, width) }|`
  - Optimal coalescing: `sectors(L_global, width) ≤ ⌈(unique_bytes) / 32⌉` (with alignment-aware `omega` proofs for symbolic base pointer `base % align = 0` and symbolic stride `stride % align = 0`).

---

### Finding 6 (Moderate): Proof Latency & Bit-Blasting Architecture on a 4-Core / 15 GiB Machine
**Proposal Target:** `< 2.0 seconds` mean verification latency per tile layout via `bv_decide`.
- Unrolling all `32 × 31 / 2 = 496` pairs of `BitVec 32` terms into a single `bv_decide` SAT problem can easily exceed 2 seconds on a 4-core laptop (and fail completely when symbolic dynamic dimensions `M, N, K` appear).
- **Two-stage compositional proof architecture (guarantees `< 200 ms` typical latency):**
  1. **Fast executable counterexample pre-check (`< 5 ms`):** Before invoking SAT/SMT, evaluate the concrete warp-phase bank map directly in Lean 4; if a conflict exists, immediately report the exact `(phase, lane1, lane2, bank, addr1, addr2)` counterexample without wasting SAT solver time.
  2. **Modular window reduction + `bv_decide` on narrow `BitVec` (`BitVec 7`–`BitVec 10`) + `omega`/`grind` lifting:**
     - Prove **once** a general library theorem: any `Swizzle<B, M, S>` only depends on and modifies bits below `W = M + B + |S|` (for 128B swizzle `Swizzle<3,4,3>`, `W = 10`, i.e., `1024B`; bank index only reads bits `[2..6]`, i.e., `128B`!).
     - Use `omega` / `grind` to strip symbolic outer coordinates (`M, N, K`, stage offsets, aligned base pointers) modulo `2^W` (proving they are multiples of `128B` or `2^W`).
     - Invoke `bv_decide` (using Lean 4.36's bundled CaDiCaL + binary LRAT checker) strictly on the reduced `BitVec W` (`W ≤ 10`) inner-tile problem!

---

## 4. Machine & Toolchain Feasibility Audit (`dan-Galago-Pro`)

| Resource / Tool | Current State on This Machine | Suitability for Project |
| :--- | :--- | :--- |
| **CPU** | Intel Core i5-1135G7 (4 cores / 8 threads, up to 4.2 GHz, AVX-512) | **Good.** More than sufficient for pure Lean 4 + CaDiCaL (`bv_decide`), `g++` C++20 builds, and Python fuzzing. |
| **RAM** | 15 GiB total (~10 GiB available) + 4 GiB swap | **Sufficient IF Mathlib-free.** Pure Lean 4.36 (`Init` + `Std`) uses ~1–2.5 GiB peak RAM. Pulling full `mathlib4` would risk OOM/swapping and slow builds — **do not depend on Mathlib**. |
| **Disk** | 276 GB free on NVMe (`/dev/nvme0n1p2`) | **Ample.** Lean toolchain (~1 GB) + shallow CUTLASS clone (~150 MB) + Python venv (~200 MB) < 2 GB total. |
| **GPU** | Intel TigerLake Iris Xe only (**no NVIDIA GPU**) | **CPU covers Weeks 1–14 (~95% of work).** Phase 4.3 H100/B200 Nsight Compute validation requires ~4–8 hours of remote cloud GPU (Modal / Lambda / RunPod / SSH). |
| **Lean 4 (`elan`/`lake`)** | **Not installed yet** | Install `elan` + `leanprover/lean4:v4.36.0` (latest stable as of Nov 2026; ships with `BitVec`, `omega`, `grind`, and `bv_decide` + bundled CaDiCaL). |
| **C++ Compilers** | `g++ 13.3.0`, `clang++ 18.1.3`, `cmake 3.28.3`, `make 4.3` | **Ready!** Verified `NVIDIA/cutlass/include/cute/config.hpp` defines `CUTE_HOST_DEVICE` as `inline` without `__CUDACC__` — CUTLASS CuTe headers and unit tests compile natively on CPU with `-std=c++20`! |
| **Python / Fuzzing** | `python3 3.12.3`, `uv 0.12.6`, `pip 25.2` (`pytest`/`hypothesis` not yet installed) | **Ready!** Use `uv venv` for `pytest` + `hypothesis` + PyCuTe (`NVIDIA/cutlass/python/pycute`, pure Python, zero CUDA needed). |
| **Other Tools** | `git 2.43.0`, `gh 2.45.0`, `rustc 1.96.0`, `npm`/`npx`, `gws 0.22.5` (authenticated) | **Ready!** |

---

## 5. Strategic & Publication Recommendations

1. **Refine the thesis & positioning before writing code:**
   - Lead with **constructive, symbolic, performance-critical layout verification** (bank-conflict freedom across widths/phases, TMA/WGMMA/UMMA descriptor conformance, 32B-sector coalescing, and algebraic equivalence of hierarchical CuTe transformations).
   - Position cleanly alongside `TensorLean` (post-hoc PTX functional correctness, 66 bugs) and Meta's `lean_kernel_verify` (concrete case-file PTX safety via `native_decide`): our work verifies **symbolic, parametric CuTe layouts at design/compile time** with **kernel-checked proofs** (zero `native_decide` trust gap).
2. **Keep the Lean core zero-dependency (No Mathlib):**
   - Everything needed (`Nat`, `Int`, `BitVec`, `List`, `Array`, `omega`, `grind`, `bv_decide`, `Lean.Meta` / `Lean.Elab`) is built into Lean 4.36.0. Zero-Mathlib keeps CI fast, builds reproducible on a 15 GiB laptop, and dramatically lowers adoption friction for systems/GPU researchers (matching Meta's `lean_kernel_verify`, which also uses Lean stdlib only!).
3. **Treat differential testing against PyCuTe & host-compiled CUTLASS C++20 as a Day-1 invariant:**
   - Run automated Hypothesis-driven differential fuzzing from Week 2 onward so semantic divergence from CUTLASS C++ is caught immediately on every algebraic operator (`coalesce`, `compose`, `complement`, `logical_divide`, `right_inverse`, `left_inverse`, `Swizzle`, `ComposedLayout`, `upcast`/`downcast`).
4. **Target venue timeline:**
   - With 16 weeks starting Dec 2026 (finishing late Mar / Apr 2027), the natural primary submission targets are **OOPSLA 2027 (Spring cycle)**, **CGO 2028**, **POPL 2028**, or **PLDI 2027/2028** (depending on exact deadline cycle), with an open-source Lean 4 Lake package + CLI + artifact release immediately upon Week 16 completion.
