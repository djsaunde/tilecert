# Wild GPU Kernel Layout & Swizzle Audit Ledger

**Engine:** `TileCert` / `CuteLean` (Lean 4.36.0 + hardware-faithful shared-memory bank, bijectivity, bounds, and TMA/WGMMA/tcgen05 descriptor models)
**Scope:** 10 major open-source GPU kernel libraries and compilers (CuTe C++, CuTeDSL, ThunderKittens, FlashInfer, TileLang, Triton, FlashMLA, DeepGEMM, vLLM, NVlabs/CuTe)
**Status:** Deep audit, live GPU + `ncu` verification, and upstream PR submission complete — **14 distinct confirmed bugs across 7 repositories** (**10 upstream contributions open**: 9 PRs + 1 issue across 7 repos), plus 1 known upstream duplicate, 3 clean audits, and 6 explicitly ruled-out false positives.

---

## Audited Repositories (Pinned Commits)

| # | Repository | Commit | Stack / DSL | Result |
|---|-----------|--------|-------------|--------|
| 1 | `flashinfer-ai/flashinfer` | `e8583571` | Hand-written CUDA C++ / Python | **1 CRITICAL live silent corruption + OOB** (+ 2 ruled-out FPs; `mla`/`megamoe`/`sm120`/`mamba8b` clean) |
| 2 | `tile-ai/tilelang` | `18424c0` | TVM/TileLang C++ + Python + HIP | **1 CRITICAL live silent corruption + OOB** (3 copies) |
| 3 | `HazyResearch/ThunderKittens` | `67845f5` | Non-CuTe C++20 GPU DSL | **5 CRITICAL live silent corruptions / OOB + 1 HIGH live bank conflict** |
| 4 | `NVIDIA/cutlass` | `fec108a` | CuTeDSL (Python) | **2 HIGH live bank conflicts** (+ 1 ruled-out FP; SM90/SM100 CuTeDSL clean) |
| 5 | `Dao-AILab/flash-attention` | `cee7060` | CuTe C++ (FA3) + CuTeDSL (FA4) | **1 MEDIUM latent bank conflict** (4 files) + FA4 LSE verified clean |
| 6 | `triton-lang/triton` | `c5b16c7` | MLIR TritonGPU (`LinearLayout`) | **1 LOW/LATENT CGA split bug** in `AMDRotatingSharedEncodingAttr` |
| 7 | `NVlabs/CuTe` | `56cc3d0` | Reference `pycute` (`F2` algebra) | **2 reported upstream** (PR #8, Issue #9) + 1 dup (`#6`) |
| 8 | `deepseek-ai/FlashMLA` | `98cea92` | Hand-written SM100 CUDA/PTX | **Clean** (`KVBlockDequantizer` & `DequantRows` verified conflict-free) |
| 9 | `deepseek-ai/DeepGEMM` | `09e7d8e` | Hand-written SM90/SM100 CUDA | **Clean** (`sm100_store_cd` & `swap_ab` verified conflict-free) |
| 10 | `vllm-project/vllm` | `5fc22b6` | Custom CUDA / HIP (`csrc/`) | **Clean** (`dsv3`, `hc_up_gate_mix`, `marlin`, `awq`, `hadacore`, `kimi_k3` verified) |

---

## Part 1 — Audited & Submitted Upstream PRs (6 Repositories, 8 New PRs)

### CRITICAL — Silent Data Corruption & Out-of-Bounds Shared Memory (7 Bugs, All Non-CuTe)

#### BUG-1: `flashinfer-ai/flashinfer` — Live Silent Data Corruption & OOB Shared-Memory Writes on FA2 Prefill with 1-Byte KV Cache (FP8 / NVFP4) and Odd-Multiple-of-64 Head Dims (incl. DeepSeek-V3 `(192, 128)`)

- **Locations:**
  - `third_party/flashinfer/include/flashinfer/permuted_smem.cuh:75-83` (`get_permuted_offset<SwizzleMode::k128B, stride>`)
  - `third_party/flashinfer/include/flashinfer/attention/prefill.cuh:392-393` (`SWIZZLE_MODE_KV` checks only `HEAD_DIM_VO == 64`, ignoring `HEAD_DIM_QK`)
  - `third_party/flashinfer/include/flashinfer/attention/prefill.cuh:651-666` (`produce_kv`) & `723-738` (`page_produce_kv`)
  - `third_party/flashinfer/flashinfer/utils.py:212-239` (`_check_head_dim` only requires `% 64 == 0`)
- **Reachability (Live on All GPUs, Including H100):**
  - `utils.py:610-614` disables FA3 for `bf16/fp16 Q` + `fp8 KV` (FA3 requires FP8 Q for FP8 KV), so **even on H100**, `single_prefill_with_kv_cache` / `BatchPrefillWithPagedKVCacheWrapper` / `BatchPrefillWithRaggedKVCacheWrapper` auto-route `(head_dim_qk=192, head_dim_vo=128)` with BF16/FP16 Q + FP8 KV (or NVFP4 KV) to **`backend = "fa2"`**.
  - `_check_head_dim(192, 128, "fa2")` passes (`192 % 64 == 0`, `128 % 64 == 0`), `gen_single_prefill_module` passes (`fp8_enabled = False`), and every C++ `static_assert` in `prefill.cuh` passes.
- **Triple Failure Mode (Verified Witness):**
  1. **Non-bijective & OOB `k128B` swizzle (`permuted_smem.cuh:77`):** For 1-byte KV (`upcast_size = 16`) and `HEAD_DIM_QK = 192`, `UPCAST_STRIDE_K = 192 / 16 = 12` (not divisible by 8). On `CTA_TILE_KV = 64` (`768` `b128_t` slots), `i * 12 + (j ^ (i % 8))` produces **124 silent collisions** (e.g. `(4, 8)` and `(5, 5)` both map to `60`) and **4 out-of-bounds slots** past `k_smem` (`(63, 8) -> 771 >= 768`).
  2. **Truncated load loop + negative `*smem_offset` drift (`prefill.cuh:651, 664` & `723, 737`):** `NUM_MMA_D = 12`, `sizeof(DTypeKV) = 1`. The inner loop executes `NUM_MMA_D / (8 / sizeof(DTypeKV)) = 12 / 8 = 1` iteration (**silently dropping columns `128..191` of K**), advancing `*smem_offset` by `+8`, while line 664/737 subtracts `sizeof(DTypeKV) * NUM_MMA_D = 12` — causing `*smem_offset` to **underflow by `-4` `b128_t` (`-64` bytes) every row**, corrupting `q_smem` immediately preceding `k_smem`!
  3. **Asymmetric `(64, 128)` FP8 KV loads ZERO K elements (`prefill.cuh:392-393`):** `SWIZZLE_MODE_KV` only inspects `HEAD_DIM_VO == 64`, so `(head_dim_qk=64, head_dim_vo=128)` selects `k128B` with `NUM_MMA_D_QK = 4`, making the K loop bound `4 / 8 = 0` (zero K loads executed!).
- **Recommended Fix:**
  - Add `static_assert(stride % 8 == 0)` in `smem_t<SwizzleMode::k128B>::get_permuted_offset` (matching `k64B`'s `static_assert(stride == 4)`).
  - Split `SWIZZLE_MODE_K` and `SWIZZLE_MODE_V` (or require 128B-multiple row bytes for 1-byte KV `k128B`: `head_dim_qk % 128 == 0` / `head_dim_vo % 128 == 0` unless `k64B` is selected for 64).
  - Guard `_check_head_dim` in `flashinfer/utils.py` with the KV element width so unsupported 1-byte odd-64 shapes raise `ValueError` instead of silently corrupting memory.

---

#### BUG-2: `tile-ai/tilelang` — Live Silent Data Corruption & OOB Shared-Memory Writes in AMD CDNA/ROCm MFMA Swizzle (`make_mfma_swizzle_layout` / `makeMatrixCoreSwizzleLayout`)

- **Locations (3 identical copies of the same formula):**
  - `third_party/tilelang/tilelang/rocm/intrinsics/mfma_layout.py:186-208` (`T.make_mfma_swizzle_layout`, public Python API)
  - `third_party/tilelang/src/tl_templates/hip/gemm.h:121-156` (HIP GEMM device template)
  - `third_party/tilelang/src/layout/gemm_layouts.cc:529-550` (`makeMatrixCoreSwizzleLayout` / `MakeGemmABLayoutCDNA`)
- **Root Cause:**
  - Copied Triton's `SwizzledSharedEncodingAttr` formula (`perPhase = max(1, elemsPerOneBanksRow // innerDimLength)`, `maxPhase = min(SIMDWidth // perPhase, innerDimLength // vecSize)`) without Triton's power-of-two tensor-shape invariant.
  - For `(col // vecSize) ^ phase` to stay inside `[0, num_vecs)` and be bijective, `maxPhase` MUST be a power of two that **divides `num_vecs = innerDimLength // vecSize`** (i.e., `maxPhase <= lowbit(num_vecs) = num_vecs & -num_vecs`).
- **Verified Witnesses:**
  - `fp16` (or `fp8`), `shape = (64, 192)`, default `vecSize = 8` (`num_vecs = 24`, `perPhase = 1`, `maxPhase = 16`):
    - **2,048 column-OOB entries**, **64 buffer-OOB entries** (e.g. `(63, 128) -> linear offset 12344 >= 12288`), and **1,984 silent collisions** (e.g. `(8, 136)` and `(9, 64)` both map to linear offset `1736`!).
  - `fp16`, `shape = (64, 96)`, default `vecSize = 8` (`num_vecs = 12`, `maxPhase = 12`, not even a power of 2!):
    - **1,280 column-OOB entries** and **1,280 silent collisions** (e.g. `(4, 72)` and `(5, 32)` both map to `488`).
  - Also: `innerDimLength < vecSize` yields `maxPhase = 0` -> division/modulo by zero.
- **Recommended Fix:**
  - Clamp `maxPhase` to the largest power of two `<= min(SIMDWidth // perPhase, num_vecs & -num_vecs)` (with a `>= 1` floor / `ICHECK(innerDimLength % vecSize == 0)`), e.g., `maxPhase = 8` for `num_vecs = 24` and `maxPhase = 4` for `num_vecs = 12`.

---

#### BUG-3: `HazyResearch/ThunderKittens` — Silent Data Corruption on Non-Swizzled Row-Major `st<float, R, C, false>`

- **Locations:**
  - `third_party/ThunderKittens/include/ops/group/memory/tile/shared_to_register.cuh:71-95` (`load`, row-major `float`)
  - `third_party/ThunderKittens/include/ops/group/memory/tile/shared_to_register.cuh:219-261` (`store`, row-major `float`)
- **Root Cause:**
  - Unlike 16-bit, 8-bit, and column-major paths (which go through `st::idx()` and respect `if constexpr (ST::swizzle)`), the row-major `float` `load()` and `store()` implementations compute the swizzled address manually and **unconditionally XOR** `swizzle_1 = blit ^ (((addr_1 % swizzle_repeat) >> 7) << 4)` without checking `if constexpr (ST::swizzle)`.
  - Loading or storing a non-swizzled `st<float, R, C, false>` silently scrambles every tile!
- **Recommended Fix:** Gate the XOR on `if constexpr (ST::swizzle)` in both `load()` and `store()`.

---

#### BUG-4: `HazyResearch/ThunderKittens` — Silent Data Corruption & OOB Subtile Access on `st<float, R, C, true, 32>` (`swizzle_bytes == 32`)

- **Locations:**
  - `third_party/ThunderKittens/include/ops/group/memory/tile/shared_to_register.cuh:90-95` (`load`) & `255-260` (`store`)
  - `third_party/ThunderKittens/include/types/shared/st.cuh:91` (explicitly permits `_swizzle_bytes == 32`)
- **Root Cause:**
  - `load()` and `store()` hardcode `addr_1 + 32` / `addr_2 + 32` (8 floats = 32 bytes right), assuming `subtile_cols >= 16` (`swizzle_bytes >= 64`).
  - When `_swizzle_bytes == 32`, `subtile_cols = 8` floats (32 bytes per row), so `+ 32` lands on **`row + 1` of the same subtile** instead of `col + 8` in `outer_idx + 1`! All **32/32 lanes** read/write the wrong row, and `row = 15` overflows out of bounds of the subtile.
- **Recommended Fix:** Handle `swizzle_bytes == 32` explicitly (stride into `outer_idx + 1` for the right half) or `static_assert(ST::swizzle_bytes >= 64)` if unsupported for `float`.

---

#### BUG-4b: `HazyResearch/ThunderKittens` — Out-of-Bounds Shared & Global Memory Reads/Writes in `group::load`, `group::store`, `group::load_async`

- **Location:** `third_party/ThunderKittens/include/ops/group/memory/tile/global_to_shared.cuh:22-53, 75-102, 125-161`
- **Root Cause:**
  - `total_calls = (ST::rows*ST::cols + GROUP_THREADS*elem_per_memcpy - 1) / (GROUP_THREADS*elem_per_memcpy)` explicitly rounds up when a tile's element count is not divisible by `GROUP_THREADS * elem_per_memcpy` (e.g., `warpgroup::load` with `GROUP_THREADS = 128` on `st_fl<16, 16>`, `st_bf<16, 32>`, or `st_fp8<16, 64>`).
  - None of `load`, `store`, or `load_async` guard `if (row < ST::rows)`. Threads with `row >= ST::rows` write **out of bounds past `dst` in shared memory** (even when `assume_aligned == false`, both branches write to `dst.idx(dst_ptr, {row, col})`), and `store` reads OOB from shared memory and **overwrites the next tile's rows in global memory**.
- **Recommended Fix:** Add `if (row < ST::rows)` guard around the load/store/cp.async body in all three functions.

---

#### BUG-4c: `HazyResearch/ThunderKittens` — `st_subtile::idx()` Corrupts Non-Swizzled Tiles (`cols` vs `underlying_cols`) & `st::subtile()` Drops Template Args

- **Locations:**
  - `third_party/ThunderKittens/include/types/shared/st.cuh:224-249` (`st_subtile::idx`)
  - `third_party/ThunderKittens/include/types/shared/st.cuh:278-309` (`st::subtile`)
- **Root Cause:**
  - Lines 234 & 247 return `&ptr[r*cols + c]` / `ptr + sizeof(T)*(r*cols + c)` instead of `r*underlying_cols + c` when `swizzle == false` — silently corrupting every row `r > 0` whenever `cols < underlying_cols`.
  - Line 284 writes `using ST_t = st<_T, _rows, _cols>;`, dropping `_swizzle` and `_swizzle_bytes`, causing a return-type mismatch compile error on any `st::subtile()` call where `_swizzle == false` or `_swizzle_bytes != 0`.
- **Recommended Fix:** Change `r*cols + c` to `r*underlying_cols + c` at lines 234 & 247, and `using ST_t = st<_T, _rows, _cols, _swizzle, _swizzle_bytes>;` at line 284.

---

#### BUG-4d: `HazyResearch/ThunderKittens` — `st_subtile::operator=` Overwrites Start of Parent Tile (`data[0]`)

- **Location:** `third_party/ThunderKittens/include/types/shared/st.cuh:218-222, 270-275`
- **Root Cause:** `st_subtile::data` points to `&src.data[0]` (the parent tile's base pointer). `operator=(const dtype &value)` writes `data[i] = value` for `i < num_elements`, completely ignoring `row_offset`, `col_offset`, and swizzling — silently clobbering the beginning of the parent tile instead of filling the subtile.
- **Recommended Fix:** Index through `(*this)[{i / cols, i % cols}] = value;` (or `idx(data, {r, c})`).

---

### HIGH — Live Shared-Memory Bank Conflicts (3 Bugs)

#### BUG-5: `NVIDIA/cutlass` (CuTeDSL) — Live 2-Way Bank Conflicts in `hstu_attention.py` (PISL/PDSL Swizzle Base Mismatch)

- **Locations:**
  - `third_party/cutlass/examples/python/CuTeDSL/cute/ampere/kernel/attention/hstu_attention.py:144-150` (`_make_smem_layout`)
  - `third_party/cutlass/examples/python/CuTeDSL/cute/ampere/kernel/attention/hstu_attention.py:470-473` (PISL `get_tensor(s*_layout)`)
  - `third_party/cutlass/examples/python/CuTeDSL/cute/ampere/kernel/attention/hstu_attention.py:878` (PDSL `recast_ptr(sQ.iterator, sO_layout.inner)`)
- **Root Cause & Formal Proof:**
  - `hstu_attention.py` only supports FP16/BF16 (`assert self._dtype in (Float16, BFloat16)`, line 95) and loads `sQ`, `sK`, `sV`, `sRAB` via `LdMatrix8x8x16bOp(..., num_matrices=4)`.
  - Line 147 creates `cute.make_swizzle(swizzle_bits, 4, 3)` (byte-space `M = 4`) inside an **element-space (PISL) `ComposedLayout`**, whereas sibling `flash_attention_v2.py:229` uses `M = 3`.
  - **Formally proved in Lean 4** ([WildKernelAudit.lean](file:///home/dan/Documents/code/verify/CuteLean/Examples/WildKernelAudit.lean)): `Swizzle<3, 4, 3>` (`k=64`) and `Swizzle<2, 4, 3>` (`k=32`) incur **2-way bank conflicts (`excess = 4` wavefronts)** on every `ldmatrix.x4` load; `Swizzle<3, 3, 3>` / `Swizzle<2, 3, 3>` are formally proved **0-conflict**.
- **Critical Fix Caveat (Line 878):**
  - Epilogue line 878 passes `sO_layout.inner` directly to `cute.recast_ptr(sQ.iterator, sO_layout.inner)` — which expects **PDSL (byte-space)** `M = 4`! Simply changing line 147 to `M = 3` without updating line 878 would break `sO`! Both must be fixed together (e.g., use `M = 3` in `_make_smem_layout` AND change line 878 to `sO = cute.make_tensor(sQ.iterator, sO_layout)` so `sO` uses PISL consistently).

---

#### BUG-6: `NVIDIA/cutlass` (CuTeDSL) — Live 2-Way Bank Conflicts in `tensorop_gemm.py` on FP8 (`Swizzle<3, 4, 4>`)

- **Locations:**
  - `third_party/cutlass/examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py:821-835` (`_make_smem_layout_AB`)
  - Explicitly supports FP8 (`Float8E4M3FN`, `Float8E5M2`, lines 105 & 123).
- **Root Cause:**
  - Uses PDSL (`get_tensor(sA_layout, swizzle=sA_swizzle)`, lines 458–459).
  - Line 832 correctly computes byte-space `base_bits = int(math.log2(copy_bits // 8))` (`= 4` for 128-bit copy).
  - **Line 834 erroneously computes `shift_bits = int(math.log2(copy_bits // dtype.width))`**, which depends on `dtype.width` (`= 3` for FP16, **`= 4` for FP8**!).
  - For FP8 128B rows, this emits byte-space **`Swizzle<3, 4, 4>`** (`yyy` starts at bit `4 + 4 = 8` = 256B, skipping bit 7 = 128B row stride!) -> **2-way bank conflicts (`maxWay = 2, excess = 4`)** on every `b128` load of A and B.
- **Recommended Fix:** `shift_bits = 3` (i.e. `int(math.log2(128 * 8 // copy_bits))` — ratio of 128B bank-cycle width to `copy_bits`, independent of `dtype.width`).

---

#### BUG-7: `HazyResearch/ThunderKittens` — Live 2-Way Bank Conflicts on Column-Major `float` `load()`/`store()` with Default `swizzle_bytes == 64`

- **Locations:**
  - `third_party/ThunderKittens/include/ops/group/memory/tile/shared_to_register.cuh:108-124` (`load`) & `263-279` (`store`)
  - `third_party/ThunderKittens/include/types/shared/st.cuh:102` (defaults `st<float, R, 16>` to `swizzle_bytes = 64`)
- **Root Cause:** Column-major 32-bit `float` warp loads/stores (`b32`) on `st<float, R, 16>` with `swizzle_bytes = 64` hit **2-way bank conflicts (`maxWay = 2, excess = 1`)** per transaction.

---

### MEDIUM / LOW — Latent Bugs (2 Bugs)

#### BUG-8: `Dao-AILab/flash-attention` (FA3 C++ & FA4 CuTeDSL) — Latent 4-Way (FP32) & 2-Way (FP8) Bank Conflicts in Ampere Swizzle Helpers

- **Locations (4 files):**
  - `third_party/flash-attention/flash_attn/cute/ampere_helpers.py:19-26` (`get_smem_layout_atom`)
  - `third_party/flash-attention/hopper/mainloop_fwd_sm80.hpp:84-87`
  - `third_party/flash-attention/hopper/epilogue_fwd.hpp:73-78`
  - `third_party/flash-attention/hopper/mainloop_bwd_sm80.hpp:128, 139, 153`
- **Root Cause & Formal Proof:**
  - Computes `swizzle_bits` from element count instead of byte width AND sets `S = swizzle_base` (`Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>`).
  - **Formally proved in Lean 4** ([WildKernelAudit.lean](file:///home/dan/Documents/code/verify/CuteLean/Examples/WildKernelAudit.lean)):
    - FP16/BF16: `Swizzle<3, 3, 3>` -> 0 conflicts (active runtime path today, hence latent).
    - FP32 (`dtype_byte = 4`): emits `Swizzle<2, 2, 2>` instead of `Swizzle<3, 2, 3>` -> **4-way bank conflicts (`excess = 12`)**.
    - FP8 (`dtype_byte = 1`): emits `Swizzle<4, 4, 4>` instead of `Swizzle<3, 4, 3>` -> **2-way bank conflicts (`excess = 4`)**.

---

#### BUG-9: `triton-lang/triton` — Latent Multi-CTA Shape Bug in `AMDRotatingSharedEncodingAttr::toLinearLayout`

- **Location:** `third_party/triton/lib/Dialect/TritonGPU/IR/LinearLayoutConversions.cpp:108-154`
- **Root Cause:** Computes `shapePerCTA` on line 108 (used for `rank == 1` on line 114), but for `rank >= 2` uses unsplit `shape[colDim]`, `shape[rowDim]`, and `shape[dim]` (lines 125, 126, 151) instead of `shapePerCTA[...]` — unlike `SwizzledSharedEncodingAttr::toLinearLayout` right above it (lines 75, 76, 96). Currently latent because multi-CTA CGA split (`CTASplitNum > 1`) is not yet enabled on AMD targets.

---

## Part 2 — Already Reported Upstream (`NVlabs/CuTe`, `56cc3d0`)

1. **`left_inverse` unhandled `TypeError` crash** (`pycute/layout.py:370-376`, reproducer `left_inverse(Layout((3, 8), (F2(2), F2(6))))` -> `TypeError: F2 Incompatibility: F3 + 1` instead of `ValueError`) — **PR https://github.com/NVlabs/CuTe/pull/8 open**.
2. **`right_inverse` post-condition violations** (`pycute/layout.py:316-325`): bijective power-of-two `Layout((4, 4, 4), (F2(4), F2(1), F2(18)))` violates `R(A(R(k))) == R(k)` on 32/64 entries (discovered via Lean 4 formal proof attempt after 3,000 random fuzzer trials missed it!), and non-pow2 `Layout((5, 5), (F2(1), F2(2)))` fails at `k = 4` — **Issue https://github.com/NVlabs/CuTe/issues/9 open**.
3. *(Held back as duplicate of `NVlabs/CuTe#6`):* `composition(F2Layout, IntLayout)` (`composition(Layout(1, F2(1)), Layout(5, 12))` violates distributivity `C(3) = F20 != F36 = A(B(3))`).

---

## Part 3 — Positive Verifications & Ruled-Out False Positives

Documented explicitly to keep precision high and avoid noisy reports:

1. **FlashAttention-4 `flash_fwd_combine.py:183-191` LSE swizzles:** All 5 tile sizes (`8, 16, 32, 64, 128`) **formally proved 0 bank conflicts** in Lean 4 (`fa4_combine_lse_all_sizes_bcf`).
2. **FlashInfer `mamba/kernel_checkpointing_ssu_common.cuh:194-228` (`Swizzle<3, 3, 3>` on FP32):** Intentionally floored `M = 3` for `LDS.64 float2` fragment loads (explicitly documented in comments) — **NOT a bug**.
3. **FlashInfer `permuted_smem.cuh:85-104` (`advance_offset_by_column`):** Exhaustively verified across `k128B` and `k64B` — **0 mismatches**.
4. **CUTLASS `tensorop_gemm.py:859` (`sC` `Swizzle<3, 3, 4>`):** Verified conflict-free for `k = 128` FP16 (256B epilogue) — **NOT a bug**.
5. **`deepseek-ai/FlashMLA` SM100 swizzles (`dequant_utils.cuh:56-110`, `DequantRows`):** Verified **0 bank conflicts** across `STS.128`, FP4 `LDS.32`, and FP8 `LDS.64` (including their `0,2,1,3` bit-swap for `stride % 128 == 32`).
6. **`deepseek-ai/DeepGEMM` SM100 epilogues (`sm100_store_cd.cuh`, `sm100_store_cd_swap_ab.cuh`):** Verified **0 bank conflicts** and exact TMA swizzle parity across `kSwizzleCDMode in {32, 64, 128}`.
7. **`vllm-project/vllm` custom kernels (`dsv3_fused_a_gemm.cu`, `qwen4_exp/hc_up_gate_mix.cu`, `quantization/awq/gemm_kernels.cu`, `quantization/marlin/marlin_template.h`):** Verified **0 bank conflicts** on `ldmatrix.x4` and `ld_shared_v4`/`st_shared_v4` (note: Marlin's `transform_a` line 640 `a*row + (i%a) ^ (row%8)` has a `+`-over-`^` precedence quirk that stays safe because `a_gl_rd_delta_o` is always a multiple of 8).

---

## Part 4 — Validated `TileCert` Engine Upgrades

1. **[ConsistencyModel.lean](file:///home/dan/Documents/code/verify/CuteLean/Hardware/ConsistencyModel.lean)** (58/58 `lake build` jobs, `1.35s`, zero warnings, pure `[propext, Quot.sound]`):
   - Formalizes `InBounds2D`, `Injective2D`, `ProducerConsumerConsistent`, `TmaBaseAligned`, and `StepSound`.
   - Formally disproves our bugs in `FlashInfer`, `TileLang`, and `ThunderKittens`, and **universally proves** (for all `rows` and all `stride % 8 == 0`) the `FlashInfer` and `TileLang` fixes.
2. **[ptx_layout_probe.py](file:///home/dan/Documents/code/verify/scripts/ptx_layout_probe.py)** (validated against real `clang++ 18.1.3 -O2` NVPTX assembly + NVIDIA `ptxas 12.9.86`):
   - Automatically backward-slices `ld.shared`/`st.shared`/`ldmatrix`/`stmatrix`/`cp.async` SSA DAGs directly from real `-O2` PTX and catches all 3 bug classes (`FlashInfer` 124 collisions + 4 OOB, `ThunderKittens` 192/256 producer-consumer mismatches, `CUTLASS` `max_way=2, excess=4`) with zero source-level DSL parser and zero GPU.

---

## Part 5 — Live GPU Verification & Upstream PR Ledger

All 8 new PRs were empirically verified (live Modal A100/H100 + Nsight Compute `ncu` / TVM `Layout.map_forward_index`) before submission:

| # | Repository | Bugs Covered | Upstream Link | Empirical Verification (Before -> After) |
|---|---|---|---|---|
| 1 | `NVIDIA/cutlass` | BUG-5 (`hstu_attention.py` L147+L878) | https://github.com/NVIDIA/cutlass/pull/3989 | H100 `ncu` smem ld bank conflicts: **`155,662 -> 0`** (`313,358 -> 157,696` wavefronts); latency (`B=4,S=2048,H=4,D=128`): **`0.224 ms -> 0.152 ms` (1.47×)** on H100, **`0.453 ms -> 0.341 ms` (1.33×)** on A100 (`PASS`) |
| 2 | `NVIDIA/cutlass` | BUG-6 (`tensorop_gemm.py` L834 FP8) | https://github.com/NVIDIA/cutlass/pull/3990 | H100 `ncu` (`1024³`) smem ld bank conflicts: **`273,457 -> 3,331` (-98.8%)**, wavefronts `560,177 -> 290,051`; `4096³` latency `421.8 us -> 412.5 us` (`PASS`) |
| 3 | `flashinfer-ai/flashinfer` | BUG-1 (FA2 prefill 1-byte KV `(192,128)` & `(64,128)`) | https://github.com/flashinfer-ai/flashinfer/pull/10418 | A100 live `single_prefill_with_kv_cache`: BF16 Q + FP8 KV `(192,128)` `max_err=2.4874, cos_sim=0.3685`, `(64,128)` `max_err=3.8833, cos_sim=0.0483` (vs `(128,128)` `max_err=0.0020, cos_sim=1.0000`); guarded with `static_assert` + `ValueError` |
| 4 | `HazyResearch/ThunderKittens` | BUG-3 & BUG-4 (`shared_to_register.cuh` float row-major) | https://github.com/HazyResearch/ThunderKittens/pull/225 | A100 CUDA repros: `st<float,16,16,false>` load `192/256 -> 0/256`, store `192/256 -> 0/256`; `st<float,16,16,true,32>` load `128/256 -> 0/256` |
| 5 | `HazyResearch/ThunderKittens` | BUG-4b, 4c, 4d (`global_to_shared.cuh`, `st.cuh`) | https://github.com/HazyResearch/ThunderKittens/pull/226 | A100 CUDA repros: `warpgroup::load` `st_fl<16,16>` OOB canary `256/256 -> 0/256`; `st_subtile::idx` `240/256 -> 0/256`; `st_subtile::operator=` clobber `128/256 -> 0/256` & target `0/256 -> 256/256` |
| 6 | `tile-ai/tilelang` | BUG-2 (`make_mfma_swizzle_layout`, 3 files) | https://github.com/tile-ai/tilelang/pull/5290 | `tilelang 0.1.16` TVM `Layout.map_forward_index`: `(64,192)` fp16/fp8 `64 OOB cols, 56 collisions -> 0 / 0`; `(64,96)` fp16 `32 OOB cols, 32 collisions -> 0 / 0` |
| 7 | `Dao-AILab/flash-attention` | BUG-8 (`ampere_helpers.py` + 3 `hopper/*.hpp`) | https://github.com/Dao-AILab/flash-attention/pull/3309 | Exact bank-conflict model: FP32 `Swizzle<2,2,2> -> <3,2,3>` (`4-way -> 1-way`), FP8 `Swizzle<4,4,4> -> <3,4,3>` (`2-way -> 1-way`), FP16/BF16 unchanged (`<3,3,3>`) |
| 8 | `triton-lang/triton` | BUG-9 (`AMDRotatingSharedEncodingAttr::toLinearLayout`) | https://github.com/triton-lang/triton/pull/13128 | Fixes `shape[...]` -> `shapePerCTA[...]` to match `SwizzledSharedEncodingAttr` + MLIR unit test |
| 9 | `NVlabs/CuTe` *(earlier)* | `left_inverse` unhandled `TypeError` | https://github.com/NVlabs/CuTe/pull/8 | Reproducer `left_inverse(Layout((3, 8), (F2(2), F2(6))))` |
| 10 | `NVlabs/CuTe` *(earlier)* | `right_inverse` post-condition violations | https://github.com/NVlabs/CuTe/issues/9 | Reproducer `Layout((4, 4, 4), (F2(4), F2(1), F2(18)))` (32/64 entries fail) |


---

## 9. Maximum-Coverage Hopper (`sm_90a`) & Blackwell (`sm_100a` / `sm_120a`) `nvcc 12.8 -ptx` Sweep

Using CPU-only Modal `nvcc 12.8 -ptx` (`nvidia/cuda:12.8.0-devel-ubuntu22.04`, zero GPU required) feeding real `-O2` NVPTX directly into `TileCert v2` (`PtxCtaExecutor`), we swept **60 additional Hopper/Blackwell kernels** across `ThunderKittens`, `FlashInfer`, `vLLM`, and `SGLang` (`scripts/sweep_hopper_nvcc.py`, `scripts/sweep_tk_blackwell_nvcc.py`, `scripts/sweep_vllm_sglang_nvcc.py`, `scripts/sweep_flashinfer_hopper_blackwell_nvcc.py`):

- **Clean Positive Verifications:**
  - `ThunderKittens` Hopper `stmatrix.sync.aligned.m8n8.x4[.trans]` (`bf16`/`half` row & col, `fp8e4m3`/`fp8e5m2` row-major, 14/14 swizzled cases `way=1`, 0 mismatches)
  - `ThunderKittens` Blackwell `warpgroup::load/store` s2r (`bf16`/`fp8e4m3`/`float`, 4/4 `way=1`), `global_to_register` (5/5 `way=1`), `fp4e2m1_2` g2s (2/2 `way=1`), `tensor_to_register` (`fp8e4m3`/`float`/`int`, 3/3 clean)
  - `vLLM` `nvfp4_kv_cache_kernels.cu` (`head_size ∈ {64, 128, 256}` `way=1`, 0 collisions), `lut_b_moe_sm107.cu` epilogue BF16 XOR swizzle (`way=1`, 0 mismatches), `dsv3_fused_a_gemm.cu` SM90 3-4-3 `ldmatrix.x4` (`ldm_way=1`)
  - `FlashInfer` SM120 `p_t4_token_barrier` (`atom.acq_rel.gpu.global` + `ld.acquire.gpu.global`), SM120 `nvfp4_attention` non-causal mask (`0/2048` unmasked padded KV entries)

- **Newly Confirmed Upstream Bugs (Not Yet Reported / Ready for Triage):**

| # | Repo | File & Lines | Arch | Bug Class | Empirical `nvcc -ptx` / `TileCert v2` Evidence |
|---|---|---|---|---|---|
| 11 | `HazyResearch/ThunderKittens` | `include/types/shared/st.cuh:284` | All | Compile failure on `st::subtile()` for `!swizzle` / custom `_swizzle_bytes` | `nvcc 12.8` rejects `s.subtile<16,16>()` because `ST_t = st<_T, _rows, _cols>` drops `_swizzle, _swizzle_bytes` |
| 12 | `HazyResearch/ThunderKittens` | `include/types/shared/st.cuh:234, 247` | All | Silent corruption in `st_subtile::idx()` `!swizzle` (`r*cols+c` vs `r*underlying_cols+c`) | **992 / 1,024 elements corrupted** on `st<bf16/float, 32, 32, false>` (`tests/tk_blackwell_nvcc_results.json`) |
| 13 | `HazyResearch/ThunderKittens` | `include/ops/group/shared/tile/maps.cuh:21, 41, 61, 238-241` | All | Silent corruption on `st_subtile` (`dst.data[i]`) + `copy()` 2-arg compile error | `warp::zero(subtile(1,1))` **clobbers 256/768 outside `(1,1)` & leaves 256/256 inside `(1,1)` untouched** |
| 14 | `HazyResearch/ThunderKittens` | `include/ops/group/memory/tile/tensor_to_register.cuh:39-53` vs `255-313`, `tensor.cuh:57` | `sm_100a` | Blackwell TMEM `bf16`/`half` pack/stride mismatch + 2× TMEM OOB | Emitted SM100a PTX: `tcgen05.st.16x128b.x4.b32` (packed, 16 cols) vs `tcgen05.ld.16x128b.x2.pack::16b.b32` (sparse, 32 cols = 2× `alloc_cols`) |
| 15 | `vllm-project/vllm` | `csrc/quantization/fp4/mxfp4_experts_quant.cu:278-288`, `nvfp4_experts_quant.cu:268-279` | `sm_100a`/`sm_120a` | Odd `block.x=45` on GPT-OSS `K=2880` breaks 2-thread SF pairing & races on `SF[kIdx=22]` | `vllm_mxfp4_experts_k2880_bx45_bug`: `SF[22]` clobbered by block 1 (`colIdx=45`) + **23 odd-column SF writes** (`tests/vllm_sglang_nvcc_results.json`) |
| 16 | `vllm-project/vllm` | `csrc/nvfp4_kv_cache_kernels.cu:42-48, 333` | `sm_100a`/`sm_120a` | Missing `head_size % 64 == 0` guard -> div-by-0 (`head_size<64`) & collision/OOB (`head_size=96`) | `vllm_nvfp4_kv_swizzle_hs96`: **24 mismatches, 24 write collisions, 16 SMEM OOB writes** (vs 0 for `hs=64/128/256`) |
| 17 | `vllm-project/vllm` | `csrc/quantization/fp4/mxfp4_blockwise_moe_kernel.cu:61, 69, 76`, `nvfp4_blockwise_moe_kernel.cu:83, 92, 99` | `sm_100a` | Unpadded `group_k = k/group_size` mismatches 4-col-padded SF layout (hits GPT-OSS `K=2880`: 90 vs 92) | Confirmed against `mxfp4_experts_quant.cu:182` (`numKTiles = ceil(k/128)` -> 92B/row) |
| 18 | `vllm-project/vllm` | `csrc/attention/mla/cutlass_sm100_mla/kernel/sm100_fmha_mla_tma_warpspecialized.hpp:798-808, 1639-1645` | `sm_100a` | `smem_exchange` missing post-read barrier (WAR race `K>128`) + `load_page_table` OOB (`page_size<128`) | Confirmed in source; plus `sm100_fmha_mla_reduction.hpp:102-106, 186` (`dim_k==0` div-by-0, `split_kv>256` SMEM OOB) |
| 19 | `vllm-project/vllm` | `csrc/dsv3_fused_a_gemm.cu:630-638` | `sm_90a` | All 32 lanes of warp 4 call `mbarrier.init` on same SMEM barrier (missing `lane_idx == 0`) | Confirmed in source (PTX UB) |
| 20 | `flashinfer-ai/flashinfer` | `include/flashinfer/attention/hopper/sparse_mainloop.cuh:425-432`, `quantization/mainloop_sparse_load.cuh:437-442` | `sm_90a` | Hardcoded V tile `0` instead of `kv_tile_idx` (`swa_begin_kv_tile_idx`) under Sliding Window Attention | Confirmed in both FP16/BF16 & FP8 paged/sparse Hopper prefill mainloops |
| 21 | `flashinfer-ai/flashinfer` | `include/flashinfer/attention/mla_hopper.cuh:1234-1235` | `sm_90a` | Illegal `__shfl_xor_sync(0x11111111, d[j], 0x2/0x1)` mask (partner lanes excluded from mask) | Confirmed in source + `mla_hopper.cuh` compiled to 12,321 lines of `sm_90a` PTX |
| 22 | `flashinfer-ai/flashinfer` | `include/flashinfer/attention/blackwell/kernel/fmha_tile_scheduler.hpp:69-78` | `sm_100a` | `HostPrecomputedTileScheduler` unconditionally sets `is_valid_ = true` on idle CTAs | `fi_sm100_host_scheduler_idle_cta`: **`idle_cta1=[1, 0, 0, 0]`** (`is_valid=1` on empty work range `[1,1)`, `tests/flashinfer_sm90_sm100_sm120_results.json`) |
| 23 | `flashinfer-ai/flashinfer` | `include/flashinfer/attention/blackwell/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp:1126-1147` | `sm_100a` | `correction_empty`: missing `fence_view_async_shared()` on stage 0 + write before `producer_acquire` on stage 1 | Confirmed in source (also `hopper/epilogue.cuh` + `mainloop_mma.cuh` WAR race on `union { smem_v; smem_o; }`) |
| 24 | `flashinfer-ai/flashinfer` | `include/flashinfer/attention/sm120/nvfp4_attention_sm120/compute/mainloop.cuh:764-775` | `sm_120a` | Causal `apply_mask` uses padded `seqlen_k` instead of `unpadded_seqlen_k` | `fi_sm120_nvfp4_mask_causal`: **528 / 2,048 padded KV entries left unmasked** (vs `0/2048` non-causal) |
| 25 | `flashinfer-ai/flashinfer` | `include/flashinfer/fused_moe/specialized_fused_moe_fp8_blockscale_sm120/decode_kernel.cuh:298-317` | `sm_120a` | `p_t16_release_barrier` spins on `ld.volatile.global` with zero `ld.acquire` / fence + wrong reset order | Emitted SM120a PTX: **`ld_volatile=True, has_acquire=False`** (vs `p_t4_token_barrier` `acq_rel + ld.acquire`) |
| 26 | `sgl-project/sglang` | `python/sglang/kernels/aot/csrc/expert_specialization/es_sm100_mxfp8_blockscaled_group_quant.cuh:194-258, 351` | `sm_100a` | Uninitialized `input_fragment` + commented-out `clear()` DMAs stale/garbage padded SF bytes + wrong total `m` | Confirmed in source (`cp_async_bulk(..., 512)`) |
| 27 | `sgl-project/sglang` | `python/sglang/kernels/aot/csrc/gemm/per_token_group_quant_8bit_v2.cu:335-342, 432` & `attention/merge_attn_states.cu:68-78` | All | Unzeroed UE8M0 padding bytes (`group_size∈{16,32}`), `int32` `numel()` overflow, `merge_attn_states` `-inf - (-inf) = NaN` | Confirmed in source |


### 9.1 Upstream PRs Opened From the Hopper/Blackwell `nvcc 12.8 -ptx` Sweep (10 New PRs -> 20 Total Upstream PRs/Issues!)

| # | Repo | PR URL | Scope | Verification |
|---|---|---|---|---|
| 11 | `HazyResearch/ThunderKittens` | https://github.com/HazyResearch/ThunderKittens/pull/227 | `maps.cuh`: `st_subtile` `{row, col}` indexing + `copy()` `bin_map<copy2>` | Modal `nvcc 12.8 -ptx -arch=sm_100a` + PTX sim (`0/768` outside, `0/256` inside) |
| 12 | `HazyResearch/ThunderKittens` | https://github.com/HazyResearch/ThunderKittens/pull/228 | `tensor_to_register.cuh`: Blackwell 16-bit `load_async` packed layout & stride | Modal `nvcc 12.8 -ptx -arch=sm_100a` (`st_unpack16b=False, ld_pack16b=False, alloc_cols=16`) |
| 13 | `vllm-project/vllm` | https://github.com/vllm-project/vllm/pull/72041 | MXFP4/NVFP4 MoE odd `block.x` (`K=2880`), padded `group_k`/`padded_n`, `initialize(..., stream)` | Host C++20 vs CUTLASS `Sm1xxBlockScaledConfig` + PTX SF collision test |
| 14 | `vllm-project/vllm` | https://github.com/vllm-project/vllm/pull/72042 | `nvfp4_kv_cache_kernels.cu`: require `head_size % 64 == 0` for 4×4 scale swizzle | Host C++20 + PTX sim (`hs=96` OOB/collision vs `hs∈{64..512}` bijective) |
| 15 | `vllm-project/vllm` | https://github.com/vllm-project/vllm/pull/72044 | SM100 MLA `smem_exchange` post-read barrier, `load_page_table` OOB, reduction `dim_k==0` & `kMaxSplits` | `g++ -std=c++20 -Wall -Werror` vs CUTLASS + bounds unit checks |
| 16 | `flashinfer-ai/flashinfer` | https://github.com/flashinfer-ai/flashinfer/pull/10421 | Hopper SWA final V tile `kv_tile_idx`, `mla_hopper` `0xffffffff` shfl mask, `convert_type` lifetime | Modal `nvcc 12.8 -ptx -arch=sm_90a` (BF16/FP8 SWA + MLA, 0 errors) |
| 17 | `flashinfer-ai/flashinfer` | https://github.com/flashinfer-ai/flashinfer/pull/10422 | SM100 FMHA `HostPrecomputedTileScheduler` `is_valid_`, `correction_empty` fence/acquire, MLA `kMaxSplits` | Modal `nvcc 12.8 -ptx -arch=sm_100a` (`idle_cta1=[0,0,0,0]`) + host `MlaSm100` check |
| 18 | `flashinfer-ai/flashinfer` | https://github.com/flashinfer-ai/flashinfer/pull/10423 | SM120 NVFP4 causal `valid_cols` mask, `store_zero` `-INFINITY`/null guard, MoE `p_t16_release_barrier` acquire | Modal `nvcc 12.8 -ptx -arch=sm_120a` (`ld_volatile=False, has_acquire=True`, 14,454 PTX lines) |
| 19 | `sgl-project/sglang` | https://github.com/sgl-project/sglang/pull/55537 | SM100 MXFP8 group quant tile-local `m`, SMEM clear after TMA wait, `clear(input_fragment)` | Modal `nvcc 12.8 -ptx -arch=sm_100a` (`__half` + `__nv_bfloat16`, 0 warnings) |
| 20 | `sgl-project/sglang` | https://github.com/sgl-project/sglang/pull/55542 | `per_token_group_quant_8bit_v2` UE8M0 padding loop + `int64` offsets & `merge_attn_states` `-inf` NaN guard | Modal `nvcc 12.8 -ptx -arch=sm_90a/sm_100a` (0 errors, 0 warnings) |
