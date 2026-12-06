# TileCert

A Lean 4 verifier and layout auto-rewriter for GPU memory layouts, swizzles, bank conflicts, NVPTX, and AMDGPU kernels.

TileCert mechanizes CuTe layout algebra, GF(2) linear layouts, and NVIDIA/AMD memory-hierarchy models directly in Lean 4 (`v4.36.0`, core `Init` + `Std`), producing kernel-checked proofs, verified zero-conflict rewrites, and static/dynamic binary audits on CPU:
- **Layout & swizzle algebra** ([TileCert/](TileCert.lean)): colexicographical `idx2crd`/`crd2idx`, `coalesce`, partial `compose`, `complement`, `right_inverse`/`left_inverse`, `logical_divide`, `Swizzle<B, M, S>` (`|S| ≥ B`), `ComposedLayout`, `upcast`/`downcast`, $\mathbb{F}_2[x]$ swizzle algebra, and GF(2) `LinearLayout` (Gaussian-elimination rank/bijectivity and Triton `AMDRotatingSharedEncodingAttr`).
- **Hardware memory models & tactics** ([TileCert/Hardware/](TileCert/Hardware/BankModel.lean)):
  - `BankModel` & `AmdLdsModel`: NVIDIA 32-bank SMEM (`b8`–`b256`, `ldmatrix.x1/x2/x4`, `stmatrix.x1/x4`), AMD CDNA3 `gfx942` (64-lane wavefront, 32 banks, 64 KiB LDS) and CDNA4 `gfx950` (2 half-wavefront phases × 32 lanes, width-dependent 32/64-bank crossbar, 2-cycle `b96`/`b128` baseline, 160 KiB LDS), masked active-lane execution (`MaskedBankConflictFree` / `MaskedAmdLdsConflictFree`), separate intra-warp/wavefront write-collision checks, exact $k$-way conflict and replay wavefront counts, and 64B L1 / 128B L2-TCC AMD global cache-line coalescing.
  - `CoalesceModel` & `BoundsModel`: 32-byte NVIDIA global sectors, swizzle bounds preservation, 32-bit overflow freedom, and natural vector alignment traps (8B/16B/32B).
  - `DescriptorModel`, `TmemModel` & `BlockScaledModel`: SM80–SM120 architecture/SMEM limits, Hopper SM90 `wgmma`/TMA descriptors, Blackwell SM100 `tcgen05` TMEM packing (`.packed` vs. `.sparse16b`), `dp16x64b`/`dp16x32bx2`/`dp16x128b`/`dp16x256b`/`dp32x32b`, `tcgen05.cp` scale-factor copies, 128-row 4-warp ownership, `cta_group::2`, and CUTLASS `Sm1xxBlockScaledConfig` (NVFP4/MXFP4/MXFP8 `32×4×4` 512B SF layouts).
  - `ConsistencyModel` & `OptimizerModel`: 2D injectivity, producer-consumer address equality, step-update soundness, and verified layout auto-rewriting (`Swizzle<B,M,S>` and row-stride padding synthesis with kernel-checked Lean 4 equivalence proofs).
- **Verified Lean 4 ISA auditors & proof-carrying certificates (zero Python in the TCB)** ([TileCert/Isa/PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [TileCert/Isa/AmdIsa.lean](TileCert/Isa/AmdIsa.lean)):
  - Native compiled `tilecert-lean audit-ptx` and `tilecert-lean audit-amdgpu` implement the typed NVPTX & AMDGPU ASTs, exact 32/64-lane `UInt32` + predicate/`EXEC` operational semantics, CFG loop detectors, verified algebraic simplifier (`simplifyBin_sound`), 128B-aligned base lifting (`maskedBankConflictFree_add_const_mul_128`), universal `∀ k : Nat` loop-IV periodicity (`maskedBankConflictFree_affine_forall_k_32` / `_128`), `tcgen05` TMEM verifier, and `Vector`-backed runtime bank checkers proved equivalent to the formal specs (`fastMaskedBankStats_bcf_iff`, `fastMaskedAmdLdsStats_bcf_iff`).
  - Passing `--emit-cert Out.lean` emits standalone, independently kernel-checkable Lean 4 certificates (`lake env lean Out.lean`) proving `MaskedBankConflictFree` / `MaskedAmdLdsConflictFree` for every clean site with zero `sorry` and zero `native_decide`.
  - Python ([tilecert/cli.py](tilecert/cli.py)) is strictly an optional thin wrapper for external tool invocation (`cuobjdump`, `llvm-objdump`, `nvcc`), SARIF formatting, and dynamic CTA simulation (`PtxCtaExecutor`); it is **not** load-bearing for verification.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .

# Run native compiled Lean 4 ISA auditors directly (zero Python) + emit kernel-checkable certificates
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_100a --emit-cert PtxCert.lean --json
.lake/build/bin/tilecert-lean audit-amdgpu kernel.s --arch gfx950 --emit-cert AmdCert.lean --json
lake env lean PtxCert.lean && lake env lean AmdCert.lean

# Or via the unified CLI wrapper (supports .ptx/.so/.cubin/.s/.hsaco + SARIF 2.1.0)
.venv/bin/tilecert check kernel.ptx --sarif report.sarif
.venv/bin/tilecert check kernel.co --arch gfx950 --sarif report.sarif
.venv/bin/tilecert check build/libkernels.so --sarif report.sarif
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert check --tma SW128_32B --base 1024 --arch sm100
.venv/bin/tilecert check --2d fi128 --rows 64 --cols 12

# Auto-synthesize & prove a zero-conflict swizzle/padding rewrite (C++20 header + Lean 4 proof)
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp --out-lean OptCert.lean

# Export a verified C++20 CuTe header
.venv/bin/tilecert export --name Sm90Sw128 --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" -o layout.hpp

# Zero-config NVCC build interception
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake -B build
```

## Validation

- **4-GPU Silicon Hardware-Counter Concordance (88/88 exact across all 4 flagship microarchitectures):**
  - **NVIDIA Blackwell B200 (`sm_100a`) & Hopper H100 (`sm_90a`) `ncu`:** **22/22 exact on B200** and **22/22 exact on H100** (plus 19/19 original H100 load suite) across `op_ld`, `op_st`, `ldmatrix.x1/x2/x4`, `stmatrix.x1/x4`, sub-word `st.shared.b8/b16` byte-enable write-combining, same-word store coalescing, `Swizzle<3,4,3>` / `Swizzle<2,5,2>`, and global 32B `t_sectors` ([b200_ncu_concordance.json](tests/gpu_validation/b200_ncu_concordance.json), [h100_v2_ncu_concordance.json](tests/gpu_validation/h100_v2_ncu_concordance.json), [h100_ncu_concordance.json](tests/gpu_validation/h100_ncu_concordance.json), [modal_b200_ncu_concordance.py](tests/gpu_validation/modal_b200_ncu_concordance.py)).
  - **AMD Instinct MI300X (`gfx942` CDNA3) & MI350X (`gfx950` CDNA4) `rocprofv3`:** **20/20 exact on MI300X** and **24/24 exact on MI350X** matching **exact `SQ_LDS_BANK_CONFLICT` stall cycles** (`0, 1, 2, 4, 28, 30, 56, 60, 62`) across loads, stores, `EXEC` masks, dual-offset `ds_read2_b32`, `ds_read_b96`, `ds_read_b64_tr_b16`, `Swizzle<3,4,3>` vs. `Swizzle<4,4,4>` vs. Triton rotating layout, plus **6/6 exact 128B L2/TCC `TCP_TCC_READ_REQ_sum`** (`2, 8, 32`) ([mi300x_concordance.json](tests/gpu_validation/mi300x_concordance.json), [mi350x_concordance.json](tests/gpu_validation/mi350x_concordance.json), [amd_rocprof_concordance.py](tests/gpu_validation/amd_rocprof_concordance.py)).
- **Real-world corpus verification (zero-Python Lean 4 binaries):**
  - **AMDGPU (`tilecert-lean audit-amdgpu`):** 56 real ROCm 7.2.4 `.s` files (`HipKittens` + `ROCm/aiter`, 2,652 kernels, 31,055 LDS sites including 3,173 joint dual-offset `ds_read2`/`ds_write2` instructions) audited natively in **16.1s** (0/56 mismatches vs. independent reference; 11× faster than cross-verified Python).
  - **NVPTX (`tilecert-lean audit-ptx`):** 54 real CUDA 12.9 `.ptx` files (`CUTLASS 70–94`, `FlashMLA`, `DeepGEMM`, `ThunderKittens`, 237 kernels, 13,682 SMEM sites) audited natively in **12.0s** (14.2× faster than Python, with 128B-aligned base lifting and universal `∀ k : Nat` periodicity).
- **Differential oracles:** 28,993 randomized/structured checks matching `NVlabs/CuTe` (`pycute`), C++20 CUTLASS `Sm1xxBlockScaledConfig`, and independent Python NVIDIA/AMD hardware models.
- **Zero-trust-gap proofs:** 330+ Lean 4 theorems verified with `#print axioms` strictly within `{propext, Classical.choice, Quot.sound}` (zero `sorry`, `admit`, custom `axiom`, or `native_decide`).
- **Upstream bug reports:** see [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

## Tests

```bash
LEAN_NUM_THREADS=2 lake build
.venv/bin/pytest -v tests/test_ptx_v2.py tests/test_bridge.py tests/test_amd_cdna.py
.venv/bin/python scripts/oracle_pycute.py
.venv/bin/python scripts/oracle_bank_model.py
.venv/bin/python scripts/oracle_hardware_models.py
.venv/bin/python scripts/oracle_blockscaled.py
.venv/bin/python scripts/oracle_f2_algebra.py
.venv/bin/python scripts/oracle_amd_lds.py
.venv/bin/python scripts/oracle_linear_layout.py
```

## Inspiration & Related Work

- **CuTe Layout Algebra** — Colfax Research, [*Formalizing CuTe Layout Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298).
- **PTX Verification in Lean** — Luk Koska, Tom Koska, and Ben Koska (SF Tensor), [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1).
- **Kernel-Checked Binary Equivalence** — Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/).
