# Scope, Non-Goals & Related Verification Tools

TileCert is intentionally focused on **static memory-layout correctness, silicon-calibrated memory-hierarchy performance, hardware descriptor legality, and verified rewrite synthesis** across NVIDIA (`sm_80`–`sm_121a`), AMD CDNA3/CDNA4 (`gfx942`/`gfx950`), and Triton `.ttgir`.

It does **not** try to duplicate full functional-equivalence provers or concurrent GPU memory-model verifiers—several dedicated Lean 4 and static-analysis tools already own those layers. This document draws the exact boundary so users know what TileCert guarantees and which complementary tools cover the rest.

---

## What Is In Scope (What TileCert Verifies)

- **Layout & swizzle algebra:** Colexicographical CuTe `Layout` / `ComposedLayout` / `Swizzle<B,M,S>` invariants (`|S| >= B`), partial composition divisibility, GF(2) linear-layout rank & bijectivity (including Triton rotating layouts), and 32-bit index overflow / static buffer bounds.
- **Silicon-calibrated memory-hierarchy performance:** Exact warp/wavefront shared-memory & LDS bank-conflict counts and replay wavefronts (`b8`–`b256`, `ldmatrix`/`stmatrix`, `cp.async`, `atom.shared`/`red.shared`, CDNA3/CDNA4 width-dependent 32/64-bank crossbars, `ds_read2`/`ds_write2`, `ds_read_b64_tr_b*`, direct-to-LDS), plus global coalescing (32B NVIDIA sectors, 64B/128B AMD L1/L2 requests).
- **Warp/wavefront memory safety:** Static SMEM/LDS out-of-bounds accesses, natural vector alignment traps (`cudaErrorMisalignedAddress`), straight-line uninitialized reads, and intra-warp / intra-wavefront overlapping write collisions.
- **Hardware descriptor & TMEM conformance:** SM90/SM100 TMA/`wgmma` swizzle & base/LBO/SBO alignment rules, per-arch SMEM/LDS limits, Blackwell `tcgen05` TMEM 2D `(row, col)` bounds (`128×512`), 4-warp ownership, `.packed`/`.sparse16b` matching, `cta_group::{1,2}` lifecycle consistency, `wait::st` hazards, and MXFP8/MXFP4/NVFP4 scale-factor layouts.
- **Verified layout rewrite synthesis:** Automatic synthesis of conflict-free swizzles, GF(2) XORs, or row padding (`optimize`, `--suggest-fix`) with standalone Lean 4 certificates (`--emit-cert`) checked by Lean's kernel with **zero `sorry`, zero `native_decide`, and standard Lean axioms only**.

---

## Explicitly Out of Scope (and What Covers It)

| Verification Area | Status in TileCert | Covered By |
|---|---|---|
| **Full functional correctness & floating-point round-off bounds** (proving a GEMM/attention kernel computes the right tensor output) | Out of scope | [**TensorLean**](https://arxiv.org/abs/2612.05654) (Columbia/CertiK), [**Koska et al.**](https://arxiv.org/html/2611.04447v1), [**Tacit Research**](https://tacitresearch.com/blog/proved-faster-machine-code/) |
| **Inter-warp / CTA weak-memory-model data-race freedom** (`po`/`rf`/`co`/`sw`, relaxed/acquire-release atomics across arbitrary schedules) | Out of scope *(TileCert checks intra-warp/wavefront write collisions only)* | [**Koska et al.**](https://arxiv.org/html/2611.04447v1), [**TensorLean**](https://arxiv.org/abs/2612.05654), [**Meta `lean_kernel_verify`**](https://github.com/facebookresearch/lean_kernel_verify) |
| **NVIDIA PTX async-proxy & barrier protocols** (`mbarrier` phases, `fence.proxy.async`, `wgmma.fence`/`commit_group`/`wait_group`, barrier divergence & deadlocks) | Out of scope *(TileCert checks `tcgen05` TMEM lifecycle/wait hazards and straight-line uninit reads only)* | [**Koska et al.**](https://arxiv.org/html/2611.04447v1), [**TensorLean**](https://arxiv.org/abs/2612.05654), [**Meta `lean_kernel_verify`**](https://github.com/facebookresearch/lean_kernel_verify) |
| **General parametric symbolic cost formulas** for arbitrary data-dependent indexing (e.g., symbolic cost in runtime `N`/`K` under indirect gathers/scatters) | Out of scope *(TileCert handles arbitrary-depth affine loops via GCD periodicity + symbolic aligned bases + `--assume` preconditions, and fails closed otherwise)* | [**Pico (POPL 2026)**](https://doi.org/10.1145/3776693) |
| **NVIDIA `ptxas` PTX → SASS lowering & local-memory (`LDL`/`STL`) spills** | Trusted in `v0.1.0`; phased `nvdisasm` spill/width audit tracked for `v0.2+` in [#18](https://github.com/djsaunde/tilecert/issues/18) | `nvdisasm`, `cuobjdump`, `ncu` *(and `audit-amdgpu` already covers machine ISA directly on AMD)* |
| **End-to-end wall-clock throughput, occupancy, register pressure & L2/HBM scheduling** | Out of scope *(eliminating bank conflicts can still regress runtime if a rewrite adds ALU/loop overhead—always benchmark on silicon)* | `ncu`, `rocprofv3`, microbenchmarking |

---

## Landscape Comparison

| Tool / Paper | Core Focus | Proof Engine & TCB Style | Hardware Memory Fidelity | Vendors / Frontends |
|---|---|---|---|---|
| **Cecka (`arXiv:2603.02298v2`)** | Mathematical specification of CuTe layout algebra | Pen-and-paper spec | Abstract layout algebra | NVIDIA CuTe |
| **Koska et al. (`arXiv:2611.04447v1`)** | Functional correctness + PTX axiomatic memory model, proxies, TMA, `mbarrier`, `wgmma` | Lean 4 (zero `sorry`) | Axiomatic consistency & async semantics; no bank-conflict/coalescing models | NVIDIA PTX |
| **TensorLean (`arXiv:2612.05654`)** | Functional correctness, DRF, termination, `mbarrier`/TMA/WGMMA, FP round-off bounds | Lean 4 + SMT | Symbolic happens-before graphs; no bank-conflict/coalescing models | NVIDIA PTX |
| **Meta `lean_kernel_verify`** | Barrier protocols, deadlocks, data races, TMA & proxy-fence safety | Lean 4 (`native_decide` on Kernel IR) | Concurrency & proxy safety; no bank-conflict or AMD models | NVIDIA PTX |
| **Tacit Research** | Translation validation / equivalence proofs for optimized machine code | Kernel-checked equivalence proofs | Machine-code semantic equivalence | Low-level machine ISA |
| **Pico (POPL 2026)** | Modular parametric static cost analysis (warp bank conflicts & coalescing under divergence) | Rocq soundness proofs + static analyzer | Symbolic warp cost bounds; no TMA/TMEM, CDNA4, or rewrite synthesis | CUDA / warp-level |
| **TileCert** | Push-button memory-layout safety, silicon-exact bank/coalescing verification, TMA/TMEM/CDNA4 rules, verified rewrite synthesis | Lean 4 (**zero `sorry` / `native_decide`**, standalone `--emit-cert` proofs) | **170/170 `ncu`/`rocprofv3` exact matches across 11 GPUs** | **NVIDIA SM80–SM121a + AMD CDNA3/CDNA4 + Triton `.ttgir` + CuTe** |

---

## Trusted Computing Base (TCB) Summary

- **Kernel-checked in Lean 4 (474 theorems, standard axioms only: `propext`, `Classical.choice`, `Quot.sound`):** CuTe layout/swizzle algebra, GF(2) linear-layout bijectivity, NVIDIA/AMD warp & wavefront bank-conflict and coalescing models, alignment/bounds/write-race checks, TMA/TMEM descriptor conformance, GCD affine-loop periodicity, and abstract-interpreter soundness (`TileCert/Isa/Soundness.lean`) from parsed ASTs onward.
- **Trusted (outside Lean's kernel proofs):** The Lean text parsers and CFG slicers (`PtxIsa.lean`, `AmdIsa.lean`, `Ttgir.lean`), `ptxas` PTX→SASS lowering on NVIDIA, the C++20 header text printer (`CppExporter.lean`, differential-tested by compiling against CUTLASS), and optional Python CLI orchestration (`clang`/`nvcc`/`hipcc`/`cuobjdump`/`llvm-objdump`). Use `--strict` to fail closed on any unsliced SMEM/LDS site or unresolved generic/flat/unmodeled memory op.

---

## How These Tools Compose in Practice

1. **Every PR / CPU-only CI (`TileCert`):** Run `tilecert audit` on `.cu`, `.hip`, `.ptx`, `.s`, and `.ttgir` to catch invalid swizzles, OOB/alignment traps, TMEM/TMA descriptor bugs, and bank conflicts across NVIDIA + AMD—with `--suggest-fix` and kernel-checked `--emit-cert` proofs.
2. **Mission-critical concurrency & math proofs (`TensorLean` / `Koska et al.` / `lean_kernel_verify`):** Verify full CTA memory-model DRF, `mbarrier`/proxy protocols, and numerical equivalence for core GEMM/attention kernels.
3. **Final silicon validation (`ncu` / `rocprofv3`):** Confirm end-to-end wall-clock speedup, occupancy, and register/spill behavior on target hardware.
