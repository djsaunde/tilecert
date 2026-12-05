# TileCert

A Lean 4 verifier for GPU memory layouts, swizzles, bank conflicts, and compiled NVPTX kernels.

TileCert mechanizes CuTe layout algebra and NVIDIA memory-hierarchy models directly in Lean 4 (`v4.36.0`, core `Init` + `Std`), producing kernel-checked proofs and static/dynamic PTX audits on CPU:
- **Layout & swizzle algebra** ([TileCert/](TileCert.lean)): colexicographical `idx2crd`/`crd2idx`, `coalesce`, partial `compose`, `complement`, `right_inverse`/`left_inverse`, `logical_divide`, `Swizzle<B, M, S>` (`|S| ≥ B`), `ComposedLayout`, `upcast`/`downcast`, and $\mathbb{F}_2[x]$ swizzle algebra.
- **Hardware memory models & tactics** ([TileCert/Hardware/](TileCert/Hardware/BankModel.lean)):
  - `BankModel`: 32-bank shared memory (`b8`–`b256`, `ldmatrix.x1/x2/x4`, load vs. store broadcast rules, exact $k$-way conflict and replay wavefront counts).
  - `CoalesceModel` & `BoundsModel`: 32-byte global sectors, swizzle bounds preservation, 32-bit overflow freedom, and natural vector alignment traps (8B/16B/32B).
  - `DescriptorModel`, `TmemModel` & `BlockScaledModel`: SM80–SM120 architecture/SMEM limits, Hopper SM90 `wgmma`/TMA descriptors, Blackwell SM100 `tcgen05` TMEM packing (`.packed` vs. `.sparse16b`) and column bounds (`≤ 512`), and CUTLASS `Sm1xxBlockScaledConfig` (NVFP4/MXFP4/MXFP8 `32×4×4` 512B SF layouts).
  - `ConsistencyModel`: 2D injectivity, producer-consumer address equality, and step-update soundness.
- **NVPTX frontend & build wrapper** ([tilecert/cli.py](tilecert/cli.py), [scripts/tilecert_ptx.py](scripts/tilecert_ptx.py)): CFG-aware symbolic PTX slicing across loops (`--iv-bound`) and branches, concrete multi-thread CTA execution, `cuobjdump --dump-ptx` binary auditing, and a drop-in `nvcc` wrapper emitting JSON/SARIF 2.1.0 reports.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .

# Verify PTX/binaries, CUDA/headers, CuTe layouts, TMA descriptors, or 2D swizzles
.venv/bin/tilecert check kernel.ptx --lean --sarif report.sarif
.venv/bin/tilecert check build/libkernels.so --sarif report.sarif
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert check --tma SW128_32B --base 1024 --arch sm100
.venv/bin/tilecert check --2d fi128 --rows 64 --cols 12

# Export a verified C++20 CuTe header
.venv/bin/tilecert export --name Sm90Sw128 --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" -o layout.hpp

# Zero-config NVCC build interception
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake -B build
```

## Validation

- **H100 `ncu` concordance:** 19/19 exact match (0 FP, 0 FN) against NVIDIA Nsight Compute `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` and global 32B `t_sectors` ([h100_ncu_concordance.json](tests/gpu_validation/h100_ncu_concordance.json)).
- **Differential oracles:** 21,000+ randomized/structured checks matching `NVlabs/CuTe` (`pycute`) and independent Python hardware models.
- **Upstream bug reports:** see [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

## Tests

```bash
LEAN_NUM_THREADS=2 lake build
.venv/bin/pytest -v tests/test_ptx_v2.py tests/test_bridge.py
.venv/bin/python scripts/oracle_pycute.py
.venv/bin/python scripts/oracle_bank_model.py
.venv/bin/python scripts/oracle_hardware_models.py
.venv/bin/python scripts/oracle_blockscaled.py
.venv/bin/python scripts/oracle_f2_algebra.py
```

## Inspiration & Related Work

- **CuTe Layout Algebra** — Colfax Research, [*Formalizing CuTe Layout Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298).
- **PTX Verification in Lean** — Luk Koska, Tom Koska, and Ben Koska (SF Tensor), [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1).
- **Kernel-Checked Binary Equivalence** — Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/).
