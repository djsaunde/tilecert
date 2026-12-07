# TileCert

Static analyzer and Lean 4 verifier for GPU memory layouts, swizzles, shared-memory/LDS bank conflicts, and hardware descriptors.

It parses compiled PTX (`.ptx`), AMDGPU assembly (`.s`), and Triton/Gluon `.ttgir` directly in a native Lean 4 binary (`tilecert-lean`) and can emit standalone `.lean` proof certificates (`--emit-cert`). The Lean codebase builds against Lean `v4.36.0` (`Init` + `Std` only, no Mathlib) with no `sorry`, custom axioms, or `native_decide`.

## Install & Usage

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .
```

Audit CUDA/HIP source files (compiles with DWARF line info, maps findings back to source lines, and suggests conflict-free fixes):

```bash
.venv/bin/tilecert audit kernels/*.cu kernels/*.hip --sarif report.sarif --emit-cert certs/
.venv/bin/tilecert audit-triton -- python my_triton_kernel.py
```

Or run the Lean binary directly on PTX, AMDGPU assembly, or TTGIR (no Python involved) and typecheck the emitted proofs:

```bash
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_100a --suggest-fix --emit-cert PtxCert.lean --json
.lake/build/bin/tilecert-lean audit-amdgpu kernel.s --arch gfx950 --suggest-fix --emit-cert AmdCert.lean --json
.lake/build/bin/tilecert-lean audit-ttgir kernel.ttgir --suggest-fix --emit-cert TtgirCert.lean --json
lake env lean PtxCert.lean && lake env lean AmdCert.lean && lake env lean TtgirCert.lean
```

Other entry points:

```bash
# Check standalone CuTe layouts, 2D swizzles, or TMA descriptors
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert check --tma SW128_32B --base 1024 --arch sm100
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp --out-lean OptCert.lean

# Compiler wrappers (CMake) and GitHub Action (action.yml)
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake ..
CMAKE_HIP_COMPILER=$PWD/scripts/tilecert-hipcc cmake ..
```

## What it checks

| Area | Checks | Code |
|---|---|---|
| Layouts & swizzles | Swizzle collisions, out-of-bounds offsets, 32-bit overflow, producer-consumer mismatches, GF(2) linear-layout bijectivity, CuTe preconditions (`\|S\| >= B`, partial composition) | [TileCert.lean](TileCert.lean), [BoundsModel.lean](TileCert/Hardware/BoundsModel.lean), [LinearLayout.lean](TileCert/Hardware/LinearLayout.lean) |
| Bank conflicts | Exact conflict counts and stall cycles on NVIDIA `sm_80`..`sm_121a` (`b8`..`b256`, `ldmatrix`/`stmatrix`, `cp.async`, atomics) and AMD CDNA3/CDNA4 (`gfx942`/`gfx950`, 32/64-bank crossbar, `ds_read2`/`ds_write2`, transposed reads) | [BankModel.lean](TileCert/Hardware/BankModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean) |
| Alignment & races | Vector alignment faults (`cudaErrorMisalignedAddress`) and intra-warp / intra-wavefront overlapping write-write races | [PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean) |
| TMA, `wgmma`, `tcgen05` | TMA/`wgmma` alignment and swizzle modes, SMEM/LDS limits, Blackwell TMEM bounds (`128x512`) and `cta_group::{1,2}` ownership, MXFP8/MXFP4/NVFP4 scale layouts | [DescriptorModel.lean](TileCert/Hardware/DescriptorModel.lean), [TmemModel.lean](TileCert/Hardware/TmemModel.lean), [BlockScaledModel.lean](TileCert/Hardware/BlockScaledModel.lean) |
| Triton / Gluon `.ttgir` | Native Lean parser and verifier for `#ttg.swizzled_shared`, `#ttg.amd_rotating_shared`, `#ttg.nvmma_shared`, `#ttg.padded_shared`, `#ttg.shared_linear`, and `#ttng.tensor_memory_encoding` | [Ttgir.lean](TileCert/Isa/Ttgir.lean) |
| Global coalescing | 32B NVIDIA cache sectors and AMD 64B L1 / 128B L2-TCC requests | [CoalesceModel.lean](TileCert/Hardware/CoalesceModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean) |
| Rewrite synthesis | Synthesizes conflict-free swizzles or row padding with a Lean proof and exports C++20 CuTe headers | [OptimizerModel.lean](TileCert/Hardware/OptimizerModel.lean), [CppExporter.lean](TileCert/Bridge/CppExporter.lean) |

## Trust boundary & scope

The hardware models, layout algebra, and abstract-interpreter soundness over extracted instruction slices (`Soundness.lean`) are proved in Lean 4. Emitted `.lean` certificates typecheck independently using only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

The trusted computing base consists of the Lean text parsers and CFG slicers (`PtxIsa.lean`, `AmdIsa.lean`, `Ttgir.lean`), `ptxas` lowering from PTX to SASS, the C++20 header printer (`CppExporter.lean`), and the optional Python CLI wrappers (`cuobjdump`/`llvm-objdump`). Use `--strict` on `audit-ptx` / `audit-amdgpu` to fail closed on any unsliced or unmodeled memory op, and `--assume name=val` or `--assume name%128=0` to pass runtime argument constraints (emitted as explicit hypotheses in `--emit-cert`).

TileCert does not prove full functional kernel equivalence, cross-warp weak-memory-model race freedom, `mbarrier`/proxy-fence protocols, or barrier deadlock freedom. See [docs/SCOPE_AND_LANDSCAPE.md](docs/SCOPE_AND_LANDSCAPE.md) for how this scope compares with TensorLean, Koska et al., Meta `lean_kernel_verify`, Tacit Research, and Pico.

## Validation

The hardware models match `ncu` and `rocprofv3` counters on 170/170 microbenchmarks across A100, A10G, L40S, H100, B200, B300, MI300X, and MI350X, with additional calibration on RTX PRO 6000, RTX 5090 (`sm_120`), and GB10 (`sm_121a`) ([docs/SILICON_HARDWARE_MODELS.md](docs/SILICON_HARDWARE_MODELS.md)).

The Lean library currently contains 474 proved theorems and 29,185 differential checks against `pycute`, host C++20 CUTLASS, and Python reference models. Real-world bugs and bank-conflict fixes reported upstream (CUTLASS, FlashInfer, FlashAttention, ThunderKittens, HipKittens, vLLM, ROCm/aiter, Triton, TileLang, CuTe) are listed in [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

## Building & Testing

```bash
make build
make test
make oracles
```

## References

- Cris Cecka (NVIDIA), [*CuTe Layout Representation and Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298)
- Luk Koska, Tom Koska, and Ben Koska, [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1)
- Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/)
- Gregory Blike et al., [*A Modular Static Cost Analysis for GPU Warp-Level Parallelism* (Pico, POPL 2026)](https://doi.org/10.1145/3776693)
- TensorLean (Columbia University & CertiK), [*TensorLean: Formal Verification of Production GPU Kernels* (`arXiv:2612.05654`)](https://arxiv.org/abs/2612.05654) ([GitHub](https://github.com/TensorLean/TensorLean))
- Meta / Facebook Research, [*Lean Kernel Verify (`lean_kernel_verify`)*](https://github.com/facebookresearch/lean_kernel_verify)
