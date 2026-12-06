# TileCert

A Lean 4 verifier and static analyzer for GPU memory layouts, swizzles, descriptors, Triton `.ttgir`, and compiled PTX / AMDGPU kernels.

TileCert is written in Lean 4 (`v4.36.0`, `Init` + `Std` only, no Mathlib) with zero `sorry`, custom axioms, or `native_decide`. The native `tilecert-lean` binary audits `.ptx`, `.s`, and `.ttgir` files directly in Lean without Python in the trusted computing base and emits standalone `.lean` proof certificates (`--emit-cert`).

## What it checks

- **Swizzle & layout correctness** ([TileCert/](TileCert.lean), [BoundsModel.lean](TileCert/Hardware/BoundsModel.lean), [ConsistencyModel.lean](TileCert/Hardware/ConsistencyModel.lean), [LinearLayout.lean](TileCert/Hardware/LinearLayout.lean)): non-injective swizzles (silent data collisions), out-of-bounds offsets, 32-bit index overflow, producer-consumer layout mismatches, GF(2) linear-layout rank/bijectivity (including Triton rotating layouts), and CuTe algebra preconditions (`|S| >= B`, partial composition divisibility).
- **Shared-memory & LDS bank conflicts** ([BankModel.lean](TileCert/Hardware/BankModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean)): exact conflict counts and replay wavefronts/stall cycles for NVIDIA `sm_80`–`sm_121a` (`b8`–`b256`, `ldmatrix`/`stmatrix`, `cp.async`, `atom.shared`/`red.shared` serialization, `cvta.shared` generic pointers, warp `shfl.sync`) and AMD CDNA3 (`gfx942`) / CDNA4 (`gfx950`, width-dependent 32/64-bank half-wavefront crossbar, `ds_read2`/`ds_write2`, `ds_read_b64_tr_b*`, `ds_*` atomics, `ds_swizzle`/`ds_bpermute`, diamond CFG merges, and arbitrary-depth nested affine loops).
- **Alignment & write-race traps** ([PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean)): 8B/16B/32B natural vector alignment violations (`cudaErrorMisalignedAddress`) and intra-warp / intra-wavefront overlapping-byte write-write data races.
- **TMA, `wgmma`, and Blackwell `tcgen05` TMEM** ([DescriptorModel.lean](TileCert/Hardware/DescriptorModel.lean), [TmemModel.lean](TileCert/Hardware/TmemModel.lean), [BlockScaledModel.lean](TileCert/Hardware/BlockScaledModel.lean)): TMA/`wgmma` base/LBO/SBO alignment and swizzle modes (`SW32`–`SW128_32B`), per-arch SMEM/LDS limits, `tcgen05` `.packed` vs. `.sparse16b` mismatches, 2D `(row, col)` TMEM bounds (`128×512`), 4-warp ownership, `cta_group::{1,2}` lifecycle consistency, `wait::st` hazards, and MXFP8/MXFP4/NVFP4 scale-factor layouts.
- **Triton / Gluon `.ttgir` frontend** ([Ttgir.lean](TileCert/Isa/Ttgir.lean)): native Lean 4 MLIR parser and verifier for `#ttg.swizzled_shared`, `#ttg.amd_rotating_shared`, `#ttg.nvmma_shared`, `#ttg.padded_shared`, `#ttg.shared_linear`, and `#ttng.tensor_memory_encoding` / `ttng.tc_gen5_mma` (checking GF(2) bijectivity, `shapePerCTA` bounds, NVIDIA/CDNA3/CDNA4 bank conflicts, and Blackwell TMEM/2-CTA rules before codegen).
- **Global memory coalescing** ([CoalesceModel.lean](TileCert/Hardware/CoalesceModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean)): exact 32-byte NVIDIA sectors and AMD 64-byte L1 / 128-byte L2-TCC cache-line requests.
- **Verified rewrite synthesis & export** ([OptimizerModel.lean](TileCert/Hardware/OptimizerModel.lean), [CppExporter.lean](TileCert/Bridge/CppExporter.lean)): synthesizes conflict-free swizzles or row padding with a Lean 4 proof and exports C++20 CuTe headers.

## Scope & Trusted Computing Base

- **Proved in Lean 4:** CuTe layout/swizzle algebra, GF(2) bijectivity, warp/wavefront bank-conflict freedom, vector alignment, static bounds/overflow, intra-warp write-race freedom, TMA/TMEM descriptor rules, and abstract-interpreter soundness (`Soundness.lean`) over extracted straight-line/predicated instruction slices. Emitted `.lean` certificates typecheck independently with standard Lean axioms only (`propext`, `Classical.choice`, `Quot.sound`).
- **Trusted (in the TCB):** The Lean text parsers and CFG slicers (`PtxIsa.lean`, `AmdIsa.lean`, `Ttgir.lean`), `ptxas` lowering from PTX to SASS, the C++20 text printer (`CppExporter.lean`, differential-tested by compiling and running against CUTLASS), and optional Python wrappers (`cuobjdump`/`llvm-objdump` for `.cubin`/`.hsaco`). Pass `--strict` to `audit-ptx` / `audit-amdgpu` to fail closed on any unsliced SMEM/LDS site or unresolved generic/flat/unmodeled `ds_*` memory op, and `--assume name=val` / `--assume name%128=0` to supply dynamic argument preconditions (which are emitted explicitly as Lean hypotheses in `--emit-cert`).
- **Out of scope:** Full functional kernel equivalence, inter-warp/CTA weak-memory-model data-race freedom, NVIDIA PTX `mbarrier`/proxy-fence protocols, and general barrier/deadlock verification—see [docs/SCOPE_AND_LANDSCAPE.md](docs/SCOPE_AND_LANDSCAPE.md) for the exact scope boundary and how TileCert complements TensorLean, Koska et al., Meta `lean_kernel_verify`, Tacit Research, and Pico.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .

# One-command audit for CUDA (.cu), HIP (.hip), PTX, AMDGPU (.s), and Triton (.ttgir)
# Auto-compiles with DWARF line info, maps SARIF to source lines, and synthesizes verified fixes
.venv/bin/tilecert audit kernels/*.cu kernels/*.hip --sarif report.sarif --emit-cert certs/
.venv/bin/tilecert audit-triton -- python my_triton_kernel.py

# Audit compiled PTX, AMDGPU assembly, or Triton TTGIR directly (zero Python) and check emitted proofs
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_100a --suggest-fix --emit-cert PtxCert.lean --json
.lake/build/bin/tilecert-lean audit-amdgpu kernel.s --arch gfx950 --suggest-fix --emit-cert AmdCert.lean --json
.lake/build/bin/tilecert-lean audit-ttgir kernel.ttgir --suggest-fix --emit-cert TtgirCert.lean --json
lake env lean PtxCert.lean && lake env lean AmdCert.lean && lake env lean TtgirCert.lean

# Drop-in compiler wrappers & GitHub Action (action.yml)
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake ..
CMAKE_HIP_COMPILER=$PWD/scripts/tilecert-hipcc cmake ..

# Check layouts, 2D swizzles, TMA descriptors, and binaries (optional Python wrapper for .cubin/.so/.hsaco/SARIF)
.venv/bin/tilecert check kernel.ptx --sarif report.sarif
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert check --tma SW128_32B --base 1024 --arch sm100
.venv/bin/tilecert check --2d fi128 --rows 64 --cols 12
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp --out-lean OptCert.lean
```

## Validation

- **Silicon validation:** 170/170 exact counter matches against `ncu` and `rocprofv3` across NVIDIA A100 (20/20), A10G (20/20), L40S (20/20), H100 (22/22), B200 (22/22), B300 (22/22), AMD MI300X (20/20), and MI350X (24/24), plus live TMA/ISA/bank calibration on RTX PRO 6000 Blackwell, GeForce RTX 5090 (`sm_120`), and GB10 DGX Spark (`sm_121a`) — 11 physical GPU SKUs total. See [docs/SILICON_HARDWARE_MODELS.md](docs/SILICON_HARDWARE_MODELS.md).
- **Differential oracles & proofs:** 474 Lean 4 theorems (standard axioms only) and 29,185 differential checks against `pycute`, host C++20 CUTLASS, and Python reference models.
- **Upstream fixes:** Bugs and bank-conflict speedups found in CUTLASS, FlashInfer, FlashAttention, ThunderKittens, HipKittens, vLLM, ROCm/aiter, Triton, TileLang, and CuTe are listed in [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

## Tests

```bash
make build
make test
make oracles
```

## References

- Cris Cecka (NVIDIA), [*CuTe Layout Representation and Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298)
- Luk Koska, Tom Koska, and Ben Koska, [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1)
- Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/)
- Gregory Blike, Hannah Zicarelli, Udaya Sathiyamoorthy, Julien Lange, and Tiago Cogumbreiro, [*A Modular Static Cost Analysis for GPU Warp-Level Parallelism* (Pico, POPL 2026)](https://doi.org/10.1145/3776693)
- TensorLean (Columbia University & CertiK), [*TensorLean: Formal Verification of Production GPU Kernels* (`arXiv:2612.05654`)](https://arxiv.org/abs/2612.05654) ([GitHub](https://github.com/TensorLean/TensorLean))
- Meta / Facebook Research, [*Lean Kernel Verify (`lean_kernel_verify`)*](https://github.com/facebookresearch/lean_kernel_verify)
