# TileCert

Static analyzer and Lean 4 verifier for GPU shared-memory layouts, swizzles, bank conflicts, and hardware descriptors.

A native Lean 4 binary (`tilecert-lean`, built on Lean `v4.36.0` using `Init` and `Std` only, with no Mathlib, `sorry`, or `native_decide`) audits compiled PTX (`.ptx`), AMDGPU assembly (`.s`), and Triton/Gluon `.ttgir`. It can synthesize conflict-free rewrites and emit standalone `.lean` proof certificates.

## Usage

### CLI

Download the prebuilt Linux x86_64 binary from the [v0.2.0 release](https://github.com/djsaunde/tilecert/releases/tag/v0.2.0):

```bash
curl -fsSLO https://github.com/djsaunde/tilecert/releases/download/v0.2.0/tilecert-lean-linux-x86_64.tar.gz
tar -xzf tilecert-lean-linux-x86_64.tar.gz
./tilecert-lean audit-ptx kernel.ptx --arch sm_90a --suggest-fix --emit-cert Cert.lean
```

Or build from source (requires Lean 4 via `elan`) and install the optional Python CLI wrapper:

```bash
LEAN_NUM_THREADS=2 lake build
python3 -m venv .venv && .venv/bin/pip install --no-deps -e .
```

```bash
# Audit CUDA/HIP sources, PTX, AMDGPU asm, TTGIR, or fatbins
.venv/bin/tilecert audit kernels/*.cu kernels/*.hip --sarif report.sarif --emit-cert certs/
.venv/bin/tilecert audit-triton -- python my_triton_kernel.py

# Check before/after PTX, AMDGPU .s, or .ttgir for load/store conflicts, de-vectorization, or spills
.venv/bin/tilecert compare before.ptx after.ptx --arch sm_90a

# Run the Lean binary directly (no Python) and typecheck emitted proofs
.lake/build/bin/tilecert-lean audit-ptx kernel.ptx --arch sm_90a --suggest-fix --emit-cert Cert.lean
lake env lean Cert.lean

# Standalone layout/descriptor checks and rewrite synthesis
.venv/bin/tilecert check --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)" --arch sm90 --width b128
.venv/bin/tilecert optimize --layout "Layout<(8,128),(128,1)>" --arch sm90 --width b128 --out-hpp opt.hpp

# Parametric swizzle grids, symbolic stride preconditions, and ∀-quantified rewrite synthesis
.venv/bin/tilecert check-parametric --grid-file .tilecert-grid.json --emit-cert GridCert.lean
.venv/bin/tilecert check-parametric --stride-param stride --arch sm90 --width b128
.venv/bin/tilecert optimize-parametric --kind pad --arch sm90 --width b128 --elem-bytes 4 --emit-cert PadCert.lean --out-hpp pad.hpp
.venv/bin/tilecert optimize-parametric --kind swizzle --arch sm90 --width b128 --min-log-row 7 --max-log-row 10 --out-hpp sw.hpp
.venv/bin/tilecert optimize-parametric --kind gf2 --arch cdna3And4 --width b128 --min-log-row 8 --max-log-row 10 --out-hpp gf2.hpp
```

During `tilecert audit`, runtime-parameterized sites (`ld.param` in PTX, `s_load_dword*` kernargs in AMDGPU) are analyzed automatically: `CONDITIONAL_BCF` prints the exact conflict-free precondition (e.g. `stride % 8 == 4`), while proved `ALWAYS_CONFLICT` sites count toward conflicts and fail `--fail-on-conflict`. Pass `--assume name=val` or `--assume name%mod=0` to supply known runtime constraints.

```text
[WARN] kernel.ptx :: tile_load (sm_90a) sites=2/2 param=1 conflicts=1 errors=0
  CONFLICT pc=14 ld.shared.v4.b32 (kernel.cu:42) maxWay=8 -> FIX: Swizzle<3, 4, 3> (0 conflicts, proved)
  PARAM pc=28 ld.shared.b32 param=stride verdict=CONDITIONAL_BCF precondition: stride % 32 != 0 (worst=32-way @ stride=0)
```

Any `.tilecert-grid.json` (or `tilecert-grid.json`) in the audited directory is also verified automatically:

```json
{ "mode": "swizzle-grid", "arch": "sm90", "width": "b128", "elem_bytes": 2, "min_log_row": 7, "max_log_row": 11 }
```

### GitHub Action

Drop TileCert into a workflow to audit `.ptx`, AMDGPU `.s`, `.ttgir`, `.cu`/`.hip`, or compiled GPU binaries (`.so`, `.cubin`, `.fatbin`, `.hsaco`) on plain Linux CPU runners without installing Lean:

```yaml
- uses: djsaunde/tilecert@v0
  with:
    files: 'build/**/*.ptx build/**/*.s build/**/*.ttgir'
```

By default, `arch` is `auto` (detects `.target` in PTX, defaults to `gfx950` for `.s`, or pass e.g. `arch: sm_90a` when auditing a single architecture). The action checks first-party code and hot loops, emits inline PR annotations, and writes a job summary table. On existing repos, you can snapshot current findings with `save-baseline: tilecert-baseline.json` (and `fail-on-findings: 'false'`), then pass `baseline: tilecert-baseline.json` so CI only fails on newly introduced issues. Set `upload-sarif: 'true'` if your workflow grants `security-events: write`.

## Modules

| Area | Coverage | Source |
|---|---|---|
| Layouts and swizzles | Bijectivity, `\|S\| >= B`, partial composition, OOB and 32-bit overflow, GF(2) `LinearLayout` | [TileCert.lean](TileCert.lean), [LinearLayout.lean](TileCert/Hardware/LinearLayout.lean) |
| Bank conflicts | Conflict counts and wavefronts on NVIDIA `sm_80`..`sm_121a` (`b8`..`b256`, `ldmatrix`/`stmatrix`, `ptxas` fusion heuristic) and AMD CDNA3/CDNA4 (`gfx942`/`gfx950`, 32/64-bank crossbar, `ds_read2`/`ds_write2`, transposed reads) | [BankModel.lean](TileCert/Hardware/BankModel.lean), [AmdLdsModel.lean](TileCert/Hardware/AmdLdsModel.lean) |
| Descriptors and TMEM | TMA, `wgmma`, and `tcgen05` 64-bit descriptors, SMEM/LDS limits, Blackwell TMEM (`128x512`, `cta_group::{1,2}`), MXFP8/MXFP4/NVFP4 scale layouts | [DescriptorModel.lean](TileCert/Hardware/DescriptorModel.lean), [TmemModel.lean](TileCert/Hardware/TmemModel.lean), [BlockScaledModel.lean](TileCert/Hardware/BlockScaledModel.lean) |
| Alignment, races, global | Alignment faults, intra-warp write-write races, 32B NVIDIA and 64B AMD global coalescing | [PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean), [CoalesceModel.lean](TileCert/Hardware/CoalesceModel.lean) |
| Triton / Gluon `.ttgir` | `#ttg.{swizzled,amd_rotating,nvmma,padded,shared_linear}` and `#ttng.tensor_memory_encoding` | [Ttgir.lean](TileCert/Isa/Ttgir.lean) |
| Rewrite synthesis | Conflict-free swizzles (preserving vector alignment `MBase`), row padding, and dual-arch CDNA3+CDNA4 GF(2) XOR rules, with C++20 export | [OptimizerModel.lean](TileCert/Hardware/OptimizerModel.lean), [Parametric.lean](TileCert/Hardware/Parametric.lean), [CppExporter.lean](TileCert/Bridge/CppExporter.lean) |
| Parametric verification | Universal `∀ base stride` NVIDIA/AMD lifting, unbounded `∀ logRowB` swizzle proofs, runtime-param precondition synthesis (1–2 params, periodicity guard), and JSON parameter grid checks | [Parametric.lean](TileCert/Hardware/Parametric.lean), [PtxIsa.lean](TileCert/Isa/PtxIsa.lean), [AmdIsa.lean](TileCert/Isa/AmdIsa.lean) |

## Trust boundary

The layout algebra, hardware bank/descriptor/TMEM models, and abstract-interpreter soundness ([Soundness.lean](TileCert/Isa/Soundness.lean)) are proved in Lean 4 using only standard axioms (`propext`, `Classical.choice`, `Quot.sound`). Emitted `.lean` certificates typecheck independently.

The unproved TCB consists of the text parsers and CFG slicers (`PtxIsa`, `AmdIsa`, `Ttgir`), C++ printer, optional Python wrappers, and (on NVIDIA) `ptxas` lowering from PTX to SASS. AMDGPU `.s` is final machine ISA; on NVIDIA, use `tilecert compare`, `audit-binary` SASS histograms, and `ncu` to confirm post-`ptxas` behavior. Pass `--strict` to fail closed on unsliced ops, and `--assume` to supply runtime argument constraints. TileCert does not verify full functional equivalence, cross-warp memory-model races, or `mbarrier` protocols; see [docs/SCOPE_AND_LANDSCAPE.md](docs/SCOPE_AND_LANDSCAPE.md).

## Validation

Hardware models are checked against `ncu` and `rocprofv3` counter captures on A100, A10G, L40S, H100, B200, B300, RTX PRO 6000 (`sm_120a`), RTX 5090 (`sm_120`), GB10 (`sm_121a`), MI300X, and MI350X ([docs/SILICON_HARDWARE_MODELS.md](docs/SILICON_HARDWARE_MODELS.md)), and differential-tested against PyCuTe, host C++20 CUTLASS, and Triton C++. Upstream bug reports and fixes are listed in [docs/UPSTREAM_CONTRIBUTIONS.md](docs/UPSTREAM_CONTRIBUTIONS.md).

## Build and test

```bash
make build && make test && make oracles
```

## References

- Cris Cecka (NVIDIA), [*CuTe Layout Representation and Algebra* (`arXiv:2603.02298v2`)](https://arxiv.org/abs/2603.02298)
- Luk Koska, Tom Koska, and Ben Koska, [*Formalizing PTX in Lean to Prove GPU Kernel Correctness* (`arXiv:2611.04447v1`)](https://arxiv.org/abs/2611.04447v1)
- Tacit Research, [*Optimizing beyond the compiler with kernel-checked equivalence proofs*](https://tacitresearch.com/blog/proved-faster-machine-code/)
- Gregory Blike et al., [*A Modular Static Cost Analysis for GPU Warp-Level Parallelism* (Pico, POPL 2026)](https://doi.org/10.1145/3776693)
- TensorLean (Columbia and CertiK), [*TensorLean: Formal Verification of Production GPU Kernels* (`arXiv:2612.05654`)](https://arxiv.org/abs/2612.05654) ([GitHub](https://github.com/TensorLean/TensorLean))
- Meta / Facebook Research, [*Lean Kernel Verify (`lean_kernel_verify`)*](https://github.com/facebookresearch/lean_kernel_verify)
