# TileCert

**Formal GPU tile-layout, swizzle, TMEM/TMA, shared-memory bank-conflict, and NVPTX verifier in Lean 4** (zero Mathlib, zero `sorry`, zero `native_decide`, strictly standard Lean axioms `{propext, Classical.choice, Quot.sound}`).

TileCert occupies a complementary niche alongside post-hoc PTX safety/functional verifiers (`TensorLean`, Meta's `lean_kernel_verify`): instead of general weak-memory-model or concrete case-file PTX verification, TileCert focuses on **symbolic/parametric CuTe layout algebra**, **hardware-faithful memory-hierarchy performance & layout invariants** (integer-exact against Nsight Compute), and **kernel-checked Lean 4 proofs** with zero `native_decide` trust assumptions.

TileCert combines:
1. **Mechanized CuTe & $\mathbb{F}_2[x]$ Layout Algebra in Lean 4** (`leanprover/lean4:v4.36.0`, core `Init` + `Std` only): colexicographical `idx2crd`/`crd2idx`, `coalesce`, partial `compose` with divisibility preconditions, `complement`, `right_inverse`/`left_inverse`, `logical_divide`, exact CUTLASS `Swizzle<B, M, S>` (`|S| ≥ B`), `ComposedLayout`, `upcast`/`downcast`, and SM90/SM100 hardware atoms.
2. **Hardware-Faithful Memory-Hierarchy Models + Automated Tactics:**
   - `prove_bank_conflict_free` (`b8`/`b16`/`b32`/`b64`/`b128`, `ldmatrix.x1/x2/x4`, sub-warp phases, word-level broadcasts)
   - `prove_coalesced` (32-byte global memory sectors)
   - `prove_in_bounds` & `prove_in_bounds_2d` (bounds & 32-bit index overflow safety)
   - `prove_valid_descriptor` & `prove_tma_base_aligned` (SM90 `wgmma`/TMA & SM100 `tcgen05`/TMA conformance)
   - `TmemModel` (`TileCert/Hardware/TmemModel.lean` + `audit_ptx_tmem`): Blackwell SM100 `tcgen05` Tensor Memory packing (`.packed` vs `.sparse16b` / `pack::16b`), column span, and `allocCols ≤ 512` bounds
   - `prove_injective_2d` ($O(R \cdot C \cdot \log N)$ balanced radix-tree left-inverse bijectivity certificate), `prove_producer_consumer_consistent`, and `prove_step_sound`
3. **Zero-GPU NVPTX → Lean 4 Verification & Zero-Config Build Auditing:**
   - **Zero-config build/binary auditing:** `tilecert wrap-nvcc` (drop-in `CMAKE_CUDA_COMPILER` / `NVCC` shim via `scripts/tilecert-nvcc`) and `tilecert audit-binary` (`cuobjdump --dump-ptx` multi-arch fatbin extraction on `.so`/`.cubin`/`.o`/`.ptx`), emitting JSON & SARIF 2.1.0 CI reports.
   - **CFG-aware symbolic PTX → Lean lowering:** backward-slices `ld.shared`/`st.shared`/`ldmatrix`/`stmatrix` across loops (affine induction variables `iv = init + k * stride` verified via `tilecert-lean check-ptx-expr --iv-bound N`) and branches (`selp`/CFG diamonds), plus concrete `PtxCtaExecutor` CTA simulation with abstract TMA & Blackwell `tcgen05` TMEM verification.

---

## Quickstart (`v0.1.0`)

```bash
# 1. Build Lean 4 library & native `tilecert-lean` CLI (strictly sequential on 4-core laptops)
LEAN_NUM_THREADS=2 lake build

# 2. Install unified `tilecert` Python CLI into your venv
uv pip install --python .venv/bin/python --no-deps -e .

# 3. Verify layouts, 2D swizzles, TMA alignment, PTX/binaries, or wrap full CMake/JIT builds (zero GPU needed)
.venv/bin/tilecert check --arch sm90 --width b128 --layout "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)"
.venv/bin/tilecert check-2d --kind fi128 --rows 64 --cols 12     # catches OOB + collision + step drift
.venv/bin/tilecert check-tma --arch sm90 --mode SW128 --base 1024
.venv/bin/tilecert check-ptx path/to/kernel.cu --arch sm_80 --block 32,1,1
.venv/bin/tilecert audit-ptx kernel.ptx --lean --sarif report.sarif
.venv/bin/tilecert audit-binary build/libkernels.so --sarif report.sarif
CMAKE_CUDA_COMPILER=$PWD/scripts/tilecert-nvcc cmake -B build   # zero-config full-repo NVCC audit
.venv/bin/tilecert emit-certs                                   # regenerate PtxCertificates.lean from real headers
```

---

## Empirical Highlights

### 1. NVIDIA H100 80GB HBM3 Nsight Compute (`ncu`) Concordance — **19/19 Exact Match (0% FP, 0% FN)**
Profiled via [tests/gpu_validation/modal_ncu_concordance.py](tests/gpu_validation/modal_ncu_concordance.py) ([h100_ncu_concordance.json](tests/gpu_validation/h100_ncu_concordance.json)):

| Suite | Kernels | Verdict Concordance | Exact Hardware Counter Match |
|---|---:|---:|---:|
| Shared-memory bank conflicts (`b32`/`b64`/`b128`, `ldmatrix.x4`, broadcasts, SM90/SM100 atoms, CUTLASS/FA3 bugs, mutations) | 14 | **14 / 14 (100%)** | **14 / 14 (100%)** (`conflicts` & `wavefronts`) |
| Global-memory 32B-sector coalescing (`u32`/`u128`, `+4B` misaligned, stride-2, stride-8) | 5 | **5 / 5 (100%)** | **5 / 5 (100%)** (`t_sectors`) |

### 2. Local Proof-Latency & Resource Scorecard (4-Core CPU / 15 GiB RAM)
Measured via [scripts/benchmark_scorecard.py](scripts/benchmark_scorecard.py) ([tests/proof_latency_scorecard.json](tests/proof_latency_scorecard.json)):

| Lean Module | Theorems | Tactic Calls | Wall Time (s) | Mean ms / Thm | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| `BankConflictExamples` | 15 | 17 | 20.41 | 1360.7 | 1956.3 |
| `HardwareSuiteExamples` | 12 | 25 | 1.25 | 104.4 | 1541.9 |
| `WildKernelAudit` | 9 | 4 | 23.89 | 2654.0 | 1943.8 |
| `ConsistencyModel` | 23 | 0 | 3.15 | 136.8 | 499.1 |
| `PtxCertificates` *(real `-O2` PTX)* | 15 | 18 | 6.66 | 443.9 | 1594.9 |
| **Total** | **74** | **64** | **55.36** | **748.0** | **1956.3** |

### 3. Upstream Contributions (**20 Open PRs/Issues Across 9 Flagship GPU Repos**)
Full ledger & live H100/B200 GPU reproducers in [docs/WILD_KERNEL_AUDIT.md](docs/WILD_KERNEL_AUDIT.md) and [docs/TILECERT_V2_REPORT.md](docs/TILECERT_V2_REPORT.md).

#### A. TileCert Core — Layout, Swizzle, Bank-Conflict, OOB & Blackwell TMEM Packing Bugs (**14 PRs/Issues**)
- **NVIDIA/cutlass** [#3989](https://github.com/NVIDIA/cutlass/pull/3989) (`hstu_attention.py`: H100 `ncu` bank conflicts `155,662 → 0`, **1.47× speedup** on H100, **1.33×** on A100) & [#3990](https://github.com/NVIDIA/cutlass/pull/3990) (`tensorop_gemm.py` FP8: `273,457 → 3,331`, -98.8% conflicts)
- **flashinfer-ai/flashinfer** [#10418](https://github.com/flashinfer-ai/flashinfer/pull/10418) (live H100 silent corruption + OOB on FA2 prefill 1-byte KV for `(192,128)` / `(64,128)`)
- **HazyResearch/ThunderKittens** [#225](https://github.com/HazyResearch/ThunderKittens/pull/225), [#226](https://github.com/HazyResearch/ThunderKittens/pull/226), [#227](https://github.com/HazyResearch/ThunderKittens/pull/227) (live H100 silent corruption / OOB in `shared_to_register.cuh`, `global_to_shared.cuh`, `st.cuh`, `maps.cuh`), & [#228](https://github.com/HazyResearch/ThunderKittens/pull/228) (live B200 Blackwell `tcgen05` 16-bit TMEM packing/OOB: `3,936/4,096` mismatches + `2,048` OOB sentinel reads → `0/4,096`)
- **vllm-project/vllm** [#72041](https://github.com/vllm-project/vllm/pull/72041) (live B200 GPT-OSS `K=2880` odd `block.x=45` SF pairing race + unpadded `group_k` SF layout) & [#72042](https://github.com/vllm-project/vllm/pull/72042) (live B200 `nvfp4_kv_cache` 4×4 scale swizzle collisions + OOB on `head_size=96`)
- **Dao-AILab/flash-attention** [#3309](https://github.com/Dao-AILab/flash-attention/pull/3309) (live H100 FP8 `cudaErrorMisalignedAddress` XID 13 trap + FP32 `ncu` bank conflicts)
- **tile-ai/tilelang** [#5290](https://github.com/tile-ai/tilelang/pull/5290) (AMD CDNA MFMA swizzle OOB & collisions on non-power-of-two inner dims)
- **triton-lang/triton** [#13128](https://github.com/triton-lang/triton/pull/13128) (`AMDRotatingSharedEncodingAttr::toLinearLayout` `shapePerCTA`)
- **NVlabs/CuTe** [#8](https://github.com/NVlabs/CuTe/pull/8) & [#9](https://github.com/NVlabs/CuTe/issues/9) (`F2` `left_inverse` / `right_inverse` algebraic spec bugs)

#### B. Audit-Assisted Hopper/Blackwell Concurrency, Scheduler & Masking Bugs (**6 PRs**, Verified via `nvcc -ptx` & Live H100/B200)
- **flashinfer-ai/flashinfer** [#10421](https://github.com/flashinfer-ai/flashinfer/pull/10421) (live H100 end-to-end SWA `16,384/16,384` NaNs → `0`, `mla_hopper` `0x11111111` mask, `convert_type`), [#10422](https://github.com/flashinfer-ai/flashinfer/pull/10422) (live 148-SM B200 idle-CTA scheduler `[145,1,1,1] → [1,1,1,1]`, `correction_empty`, `tmem_allocator`), & [#10423](https://github.com/flashinfer-ai/flashinfer/pull/10423) (`sm_120a` NVFP4 causal mask, `store_zero`, MoE acquire barrier)
- **vllm-project/vllm** [#72044](https://github.com/vllm-project/vllm/pull/72044) (live B200 SM100 MLA `smem_exchange` WAR race, `load_page_table` OOB, `dim_k=0` reduction)
- **sgl-project/sglang** [#55537](https://github.com/sgl-project/sglang/pull/55537) (live B200 SM100 MXFP8 group quant `448/508` stale padded SF bytes → `0/508`) & [#55542](https://github.com/sgl-project/sglang/pull/55542) (live H100 `merge_attn_states` `32/32` NaNs → `0`, UE8M0 padding `0xAB → 0x00`)

---

## Running Tests & Oracles

```bash
# Lean 4 build (63 jobs, 0 errors, 0 warnings)
LEAN_NUM_THREADS=2 lake build

# Regression suite (TileCert PTX engine, TMEM auditor, real-header driver, CLI, C++20 exporter)
.venv/bin/pytest -v tests/test_ptx_v2.py tests/test_bridge.py

# Differential oracles (21,117 checks vs NVlabs/CuTe & reference hardware models)
.venv/bin/python scripts/oracle_pycute.py
.venv/bin/python scripts/oracle_bank_model.py
.venv/bin/python scripts/oracle_hardware_models.py
.venv/bin/python scripts/oracle_f2_algebra.py
```
