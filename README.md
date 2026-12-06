# TileCert

A Lean 4 verifier and static analyzer for GPU shared-memory layouts, swizzles, bank conflicts, and compiled PTX / AMDGPU kernels.

TileCert is written in Lean 4 (`v4.36.0`, `Init` + `Std` only, no Mathlib) with zero `sorry`, custom axioms, or `native_decide`.

## What's included

- **Layout & swizzle algebra** ([TileCert/](TileCert.lean)): CuTe layouts (`idx2crd`, `crd2idx`, `coalesce`, partial `compose`, `complement`, `logical_divide`, inverses), `Swizzle<B, M, S>`, `ComposedLayout`, `upcast`/`downcast`, and GF(2) linear layouts.
- **Hardware memory models** ([TileCert/Hardware/](TileCert/Hardware/BankModel.lean)): NVIDIA 32-bank SMEM (`sm_80`–`sm_120`, `ldmatrix`/`stmatrix`, `wgmma`/TMA, Blackwell `tcgen05` TMEM and block-scaled layouts), AMD CDNA3 (`gfx942`) and CDNA4 (`gfx950`) LDS and cache-line models, and automatic conflict-free swizzle/padding synthesis.
- **Native PTX & AMDGPU auditors** ([PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean)): `tilecert-lean` audits compiled `.ptx` and `.s` files directly in Lean without Python in the trusted computing base, and `--emit-cert` emits standalone `.lean` proof files checked by `lake env lean`.
- **Optional Python CLI** ([tilecert/cli.py](tilecert/cli.py)): wrapper for `.cubin`/`.so`/`.hsaco` disassembly, SARIF output, and C++20 CuTe header export.

## Quickstart

```bash
LEAN_NUM_THREADS=2 lake build
uv pip install --python .venv/bin/python --no-deps -e .

# Audit compiled PTX or AMDGPU assembly directly (zero Python) and check the emitted proof
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_100a --emit-cert PtxCert.lean --json
.lake/build/bin/tilecert-lean audit-amdgpu kernel.s --arch gfx950 --emit-cert AmdCert.lean --json
lake env lean PtxCert.lean && lake env lean AmdCert.lean

# Python wrapper (supports .ptx, .cubin, .so, .s, .hsaco, SARIF)
.venv/bin/tilecert check kernel.ptx --sarif report.sarif
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp --out-lean OptCert.lean
.venv/bin/tilecert export --name Sm90Sw128 --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" -o layout.hpp
```

## Validation

- **Silicon counter checks:** 88/88 exact matches against `ncu` and `rocprofv3` hardware counters across NVIDIA H100 (22/22), B200 (22/22), AMD MI300X (20/20), and MI350X (24/24). See [docs/SILICON_HARDWARE_MODELS.md](docs/SILICON_HARDWARE_MODELS.md).
- **Differential oracles & proofs:** 330+ Lean 4 theorems (standard axioms only) and 28,993 differential checks against `pycute`, host C++20 CUTLASS, and Python reference models.
- **Upstream fixes:** Bugs and bank-conflict speedups found in CUTLASS, FlashInfer, FlashAttention, ThunderKittens, ROCm/aiter, Triton, TileLang, and CuTe are listed in [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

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

## References

- Cris Cecka (NVIDIA), [*CuTe Layout Representation and Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298)
- Luk Koska, Tom Koska, and Ben Koska, [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/html/2611.04447v1)
- Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/)
