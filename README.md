# TileCert

Formal GPU memory-layout, swizzle, bank-conflict, and NVPTX verifier written in Lean 4 (`v4.36.0`, `Init` + `Std` only — no Mathlib, no `sorry`, no `native_decide`).

TileCert verifies CuTe tile layouts and compiled NVPTX kernels on a CPU without a GPU:
- **Layout & swizzle algebra** ([TileCert/](TileCert.lean)): colexicographical `idx2crd`/`crd2idx`, `coalesce`, partial `compose`, `complement`, `right_inverse`/`left_inverse`, `logical_divide`, `Swizzle<B, M, S>` (`|S| ≥ B`), `ComposedLayout`, `upcast`/`downcast`, and $\mathbb{F}_2[x]$ swizzle algebra.
- **Hardware memory models & tactics** ([TileCert/Hardware/](TileCert/Hardware/BankModel.lean)):
  - `BankModel`: 32-bank shared memory (`b8`–`b256`, `ldmatrix.x1/x2/x4`, load vs. store broadcast rules, exact $k$-way conflict and replay wavefront counts).
  - `CoalesceModel` & `BoundsModel`: 32-byte global sectors, swizzle bounds preservation, 32-bit overflow freedom, and natural vector alignment traps (8B/16B/32B).
  - `DescriptorModel` & `TmemModel`: SM80–SM120 architecture/SMEM limits, Hopper SM90 `wgmma`/TMA descriptors, and Blackwell SM100 `tcgen05` TMEM packing (`.packed` vs. `.sparse16b`) and column bounds (`≤ 512`).
  - `ConsistencyModel`: 2D injectivity, producer-consumer address equality, and step-update soundness.
- **NVPTX frontend & build wrapper** ([tilecert/cli.py](tilecert/cli.py), [scripts/tilecert_ptx.py](scripts/tilecert_ptx.py)): CFG-aware symbolic PTX slicing across loops (`--iv-bound`) and branches, concrete multi-thread CTA execution, `cuobjdump --dump-ptx` binary auditing, and a drop-in `nvcc` wrapper emitting JSON/SARIF 2.1.0 reports.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .

# Verify CuTe layouts, 2D swizzles, TMA descriptors, or compiled PTX/binaries
.venv/bin/tilecert check --arch sm90 --width b128 --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)"
.venv/bin/tilecert check-2d --kind fi128 --rows 64 --cols 12
.venv/bin/tilecert check-tma --arch sm100 --mode SW128_32B --base 1024
.venv/bin/tilecert audit-ptx kernel.ptx --lean --sarif report.sarif
.venv/bin/tilecert audit-binary build/libkernels.so --sarif report.sarif

# Zero-config NVCC build interception
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake -B build
```

## Validation

- **H100 `ncu` concordance:** 19/19 exact match (0 FP, 0 FN) against NVIDIA Nsight Compute `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` and global 32B `t_sectors` ([h100_ncu_concordance.json](tests/gpu_validation/h100_ncu_concordance.json)).
- **Differential oracles:** 21,000+ randomized/structured checks matching `NVlabs/CuTe` (`pycute`) and independent Python hardware models.
- **Upstream bug reports:** 20 open PRs/issues across 9 repos (`NVIDIA/cutlass`, `flashinfer-ai/flashinfer`, `HazyResearch/ThunderKittens`, `vllm-project/vllm`, `sgl-project/sglang`, `Dao-AILab/flash-attention`, `tile-ai/tilelang`, `triton-lang/triton`, `NVlabs/CuTe`) — 14 layout/swizzle/TMEM/OOB fixes and 6 audit-assisted concurrency/scheduler/mask fixes, with H100/B200 reproducers logged in [docs/WILD_KERNEL_AUDIT.md](docs/WILD_KERNEL_AUDIT.md).

## Tests

```bash
LEAN_NUM_THREADS=2 lake build
.venv/bin/pytest -v tests/test_ptx_v2.py tests/test_bridge.py
.venv/bin/python scripts/oracle_pycute.py
.venv/bin/python scripts/oracle_bank_model.py
.venv/bin/python scripts/oracle_hardware_models.py
.venv/bin/python scripts/oracle_f2_algebra.py
```

## Inspiration & Related Work

- **CuTe Layout Algebra** — Colfax Research, [*Formalizing CuTe Layout Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298).
- **PTX Verification in Lean** — Luk Koska, Tom Koska, and Ben Koska (SF Tensor), [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1).
- **Kernel-Checked Binary Equivalence** — Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/).
