# TileCert

Static analyzer and Lean 4 verifier for GPU memory layouts, swizzles, shared-memory/LDS bank conflicts, and hardware descriptors.

A single native Lean 4 binary (`tilecert-lean`, Lean `v4.36.0`, `Init` + `Std` only — no Mathlib, no `sorry`, no `native_decide`) audits compiled PTX (`.ptx`), AMDGPU assembly (`.s`), and Triton/Gluon `.ttgir`, synthesizes conflict-free fixes, and emits independently checkable `.lean` proof certificates.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .
```

```bash
# Audit CUDA/HIP sources, PTX, AMDGPU asm, TTGIR, or fatbins (SARIF + verified fixes + Lean certs)
.venv/bin/tilecert audit kernels/*.cu kernels/*.hip --sarif report.sarif --emit-cert certs/
.venv/bin/tilecert audit-triton -- python my_triton_kernel.py

# Guard against ptxas de-vectorization / wavefront regressions across a patch
.venv/bin/tilecert compare before.ptx after.ptx --arch sm_90a

# Run the Lean binary directly (no Python involved) and typecheck emitted proofs
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_90a --suggest-fix --emit-cert Cert.lean
lake env lean Cert.lean

# Check or synthesize standalone CuTe layouts / TMA descriptors / CMake wrappers
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp
```

## What It Checks

| Area | Scope | Entry Point |
|---|---|---|
| Layouts & swizzles | Bijectivity, `\|S\| >= B`, partial composition, OOB/32-bit overflow, GF(2) `LinearLayout` | [TileCert.lean](TileCert.lean), [LinearLayout.lean](TileCert/Hardware/LinearLayout.lean) |
| Bank conflicts | Exact conflict counts & wavefronts on NVIDIA `sm_80`–`sm_121a` (`b8`–`b256`, `ldmatrix`/`stmatrix`, `ptxas` fusion check) and AMD CDNA3/CDNA4 (`gfx942`/`gfx950`, 32/64-bank crossbar, `ds_read2`/`ds_write2`, transposed reads) | [BankModel.lean](TileCert/Hardware/BankModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean) |
| Descriptors & TMEM | TMA/`wgmma`/`tcgen05` 64-bit descriptors, SMEM/LDS limits, Blackwell TMEM (`128×512`, `cta_group::{1,2}`), MXFP8/MXFP4/NVFP4 scale layouts | [DescriptorModel.lean](TileCert/Hardware/DescriptorModel.lean), [TmemModel.lean](TileCert/Hardware/TmemModel.lean), [BlockScaledModel.lean](TileCert/Hardware/BlockScaledModel.lean) |
| Alignment, races & global | Alignment faults, intra-warp write-write races, 32B NVIDIA / 64B AMD global coalescing | [PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean), [CoalesceModel.lean](TileCert/Hardware/CoalesceModel.lean) |
| Triton / Gluon `.ttgir` | `#ttg.{swizzled,amd_rotating,nvmma,padded,shared_linear}` and `#ttng.tensor_memory_encoding` | [Ttgir.lean](TileCert/Isa/Ttgir.lean) |
| Rewrite synthesis | Proved conflict-free swizzles (preserving vector alignment `MBase`) or row padding + C++20 CuTe export | [OptimizerModel.lean](TileCert/Hardware/OptimizerModel.lean), [CppExporter.lean](TileCert/Bridge/CppExporter.lean) |

## Trust Boundary

The layout algebra, hardware bank/descriptor/TMEM models, and abstract-interpreter soundness ([Soundness.lean](TileCert/Isa/Soundness.lean)) are formally proved in Lean 4 (**535 theorems**, standard axioms `{propext, Classical.choice, Quot.sound}` only). Emitted `.lean` certificates typecheck independently.

The unproved TCB is the text parsers/CFG slicers (`PtxIsa`, `AmdIsa`, `Ttgir`), C++ printer, optional Python wrappers, and — on NVIDIA — **`ptxas` lowering from PTX to SASS** (AMDGPU `.s` is final machine ISA; for NVIDIA, use `tilecert compare`, `audit-binary` SASS histograms, and `ncu` as ground truth). Use `--strict` to fail closed on unsliced ops and `--assume` for runtime constraints. TileCert does not verify functional kernel equivalence, cross-warp memory-model races, or `mbarrier` protocols ([docs/SCOPE_AND_LANDSCAPE.md](docs/SCOPE_AND_LANDSCAPE.md)).

## Validation & Upstream Results

- **Silicon concordance:** 170/170 exact `ncu` / `rocprofv3` counter matches across A100, A10G, L40S, H100, B200, B300, MI300X, and MI350X, plus RTX 5090 (`sm_120`) and GB10 (`sm_121a`) ([docs/SILICON_HARDWARE_MODELS.md](docs/SILICON_HARDWARE_MODELS.md)).
- **Differential oracles:** 31,881 checks matching PyCuTe, host C++20 CUTLASS, and Triton 3.9.0 C++.
- **Upstream fixes:** Real-world correctness bugs and silicon-benchmarked speedups across FlashMLA, llama.cpp, TransformerEngine, vLLM, FBGEMM, ROCm/aiter, CUTLASS, FlashInfer, FlashAttention, Triton, SGLang, ThunderKittens, HipKittens, TileLang, and CuTe ([docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md)).

## Build & Test

```bash
make build && make test && make oracles
```

## References

- Cris Cecka (NVIDIA), [*CuTe Layout Representation and Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298)
- Luk Koska, Tom Koska, and Ben Koska, [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1)
- Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/)
- Gregory Blike et al., [*A Modular Static Cost Analysis for GPU Warp-Level Parallelism* (Pico, POPL 2026)](https://doi.org/10.1145/3776693)
- TensorLean (Columbia & CertiK), [*TensorLean: Formal Verification of Production GPU Kernels* (`arXiv:2612.05654`)](https://arxiv.org/abs/2612.05654) ([GitHub](https://github.com/TensorLean/TensorLean))
- Meta / Facebook Research, [*Lean Kernel Verify (`lean_kernel_verify`)*](https://github.com/facebookresearch/lean_kernel_verify)
