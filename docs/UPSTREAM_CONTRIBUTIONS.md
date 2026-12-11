# Upstream Contributions

Pull requests and issues filed from TileCert audits across CUDA, HIP, CuTe, and Triton codebases. Status is current as of 2026-12-11.

## Merged

| Repo | PR | Status | What it fixes |
|---|---|---|---|
| `Dao-AILab/quack` | [#288](https://github.com/Dao-AILab/quack/pull/288) | Merged | Fix Hadamard SMEM swizzle shift for `N=256` and `N=512` (1.22x faster at `N=256`, 1.06x at `N=512` on H100) |
| `ROCm/aiter` | [#9332](https://github.com/ROCm/aiter/pull/9332) | Merged | Add XOR LDS swizzle in `mhc_fused_post_pre_gemm_sqrsum_kernel` (1.12x to 1.14x faster on MI300X, 99.7% fewer LDS bank conflicts) |
| `turboderp-org/exllamav3` | [#732](https://github.com/turboderp-org/exllamav3/pull/732) | Merged to `dev` | Use warp-striped `float4` layout for `sh_c` in multi-row `threadblock_reduce` (1.05x to 1.06x faster on H100 MoE prefill, 99.9% fewer conflicts) |

## Approved

| Repo | PR | Status | What it fixes |
|---|---|---|---|
| `ggml-org/llama.cpp` | [#34262](https://github.com/ggml-org/llama.cpp/pull/34262) | Approved | Avoid power-of-2 `KV_tmp` stride for `DKQ=112` in tiled flash attention (1.38x faster on H100, 1.33x on MI350X, uses less SMEM) |
| `vllm-project/vllm` | [#72290](https://github.com/vllm-project/vllm/pull/72290) | Approved | Vectorize BF16/FP16 `load_state4` and `store_state4` to 64-bit `uint2` in GDN decode (1.02x to 1.03x faster on H100 `S=4` MTP decode) |
| `tile-ai/tilelang` | [#5290](https://github.com/tile-ai/tilelang/pull/5290) | Approved | Fix out-of-bounds AMD CDNA MFMA swizzle layout for non-power-of-two inner dimensions |

## Open

| Repo | PR / Issue | Status | What it fixes |
|---|---|---|---|
| `NVIDIA/cuvs` | [#3180](https://github.com/NVIDIA/cuvs/pull/3180) | Open | Fix out-of-bounds SMEM read and shift UB in `compress_to_bits_kernel` and drop unused SMEM staging (1.2x to 7.25x faster on H100) |
| `NVIDIA/cutlass` | [#3989](https://github.com/NVIDIA/cutlass/pull/3989) | Open | Fix 2-way SMEM bank conflicts in Ampere HSTU attention (1.47x faster on H100, 1.33x on A100) |
| `NVIDIA/cutlass` | [#3990](https://github.com/NVIDIA/cutlass/pull/3990) | Open | Fix FP8 SMEM swizzle shift in Ampere `tensorop_gemm.py` (98.8% fewer H100 bank conflicts) |
| `NVIDIA/cutlass` | [#3995](https://github.com/NVIDIA/cutlass/pull/3995) | Open | Validate `b >= 0`, `m >= 0`, `abs(s) >= b` in CuTeDSL `make_swizzle` and `base_dsl.Swizzle` |
| `NVIDIA/cutlass` | [#3996](https://github.com/NVIDIA/cutlass/pull/3996) | Open | Fix `M == 6` (64B-base) TMA swizzle mapping in `copy_traits_sm90_tma_swizzle.hpp` (verified on RTX 5090) |
| `NVIDIA/TransformerEngine` | [#4069](https://github.com/NVIDIA/TransformerEngine/pull/4069) | Open | Eliminate 8-way SMEM bank conflicts in row-scaling swizzle and unswizzle kernels (1.19x to 1.20x faster on H100) |
| `ROCm/aiter` | [#9317](https://github.com/ROCm/aiter/pull/9317) | Open | Eliminate `gfx950` KV LDS bank conflicts in `mla/fp8` (92% to 94% fewer conflicts, +10.2% on streaming path on MI350X) |
| `ROCm/aiter` | [#9318](https://github.com/ROCm/aiter/pull/9318) | Open | Fix `BK=256` uninitialized LDS `NaN`, `K < BK` OOB reads, and LDS bank conflicts in `fused_split_gdr_update.cu` |
| `ROCm/aiter` | [#9333](https://github.com/ROCm/aiter/pull/9333) | Open | Replace padded V LDS layout with Gray-code XOR swizzle in `mha_native/fused` (removes scratch spills, up to 2.1% faster on MI300X) |
| `ROCm/aiter` | [#9579](https://github.com/ROCm/aiter/pull/9579) | Open | Use block-striped `vec_f4` LDS staging in `situv2_and_mul_quant_kernel` (0 LDS bank conflicts, 1.05x to 1.10x faster on MI350X) |
| `pytorch/FBGEMM` | [#6979](https://github.com/pytorch/FBGEMM/pull/6979) | Open | Add pair-preserving XOR swizzle and `float2` loads in `jagged_jagged_bmm_forward.cu` (1.09x faster on H100) |
| `pytorch/FBGEMM` | [#6984](https://github.com/pytorch/FBGEMM/pull/6984) | Open | Add pair-preserving XOR swizzle and `float2` loads in `jagged_dense_bmm_forward.cu` (1.13x faster on H100) |
| `pytorch/FBGEMM` | [#6992](https://github.com/pytorch/FBGEMM/pull/6992) | Open | Use SoA layout with 32-slot XOR swizzle in MoE `index_shuffling_kernel` for `TopK >= 4` (1.02x to 1.26x faster on H100) |
| `pytorch/ao` | [#5212](https://github.com/pytorch/ao/pull/5212) | Open | Eliminate 8-way SMEM store conflicts in `mx_blocked_layout_2d_M_groups_kernel` (1.07x to 1.11x faster on H100) |
| `facebookresearch/faiss` | [#6071](https://github.com/facebookresearch/faiss/pull/6071) | Open | Pad `ckeys` stride in `OptimalKMeansDense` to remove 16-way SMEM store conflicts (1.06x faster on H100, 0 extra SMEM) |
| `vllm-project/vllm` | [#72041](https://github.com/vllm-project/vllm/pull/72041) | Open | Fix odd `block.x` halving, padded scale-factor offsets, and stream handling in FP4 MoE kernels |
| `vllm-project/vllm` | [#72042](https://github.com/vllm-project/vllm/pull/72042) | Open | Enforce `head_size % 64 == 0` in NVFP4 KV cache kernel |
| `vllm-project/vllm` | [#72044](https://github.com/vllm-project/vllm/pull/72044) | Open | Fix SMEM WAR race, page-table OOB, div-by-zero, and `split_kv` bound in SM100 CUTLASS MLA |
| `vllm-project/vllm` | [#72289](https://github.com/vllm-project/vllm/pull/72289) | Open | Pad `tokens_cnts` stride to odd in small-batch MoE align kernel (95.9% fewer conflicts, 1.13x faster on H100) |
| `sgl-project/sglang` | [#55537](https://github.com/sgl-project/sglang/pull/55537) | Open | Fix padding-row scale factor corruption in SM100 MXFP8 group quant |
| `sgl-project/sglang` | [#55542](https://github.com/sgl-project/sglang/pull/55542) | Open | Fix UE8M0 padding, `-inf` LSE `NaN`, and 32-bit offsets in quant v2 and `merge_attn_states` |
| `flashinfer-ai/flashinfer` | [#10418](https://github.com/flashinfer-ai/flashinfer/pull/10418) | Open | Fix silent corruption in FA2 prefill for 1-byte KV with odd-64 head dims |
| `flashinfer-ai/flashinfer` | [#10421](https://github.com/flashinfer-ai/flashinfer/pull/10421) | Open | Fix Hopper SWA final V tile, MLA shuffle mask, and `convert_type` lifetime |
| `flashinfer-ai/flashinfer` | [#10422](https://github.com/flashinfer-ai/flashinfer/pull/10422) | Open | Fix SM100 FMHA idle-CTA scheduler, `correction_empty` sync, and MLA `split_kv` bound |
| `flashinfer-ai/flashinfer` | [#10423](https://github.com/flashinfer-ai/flashinfer/pull/10423) | Open | Fix `sm_120` NVFP4 causal tail mask, `store_zero` LSE guard, and MoE release barrier |
| `flashinfer-ai/flashinfer` | [#10453](https://github.com/flashinfer-ai/flashinfer/pull/10453) | Open | Replace invalid `cute.make_swizzle(4, 3, 3)` calls in `sm_103a` `cake_mxfp4_situ_moe` |
| `ggml-org/llama.cpp` | [#34263](https://github.com/ggml-org/llama.cpp/pull/34263) | Open | Pad `ssm_conv_long_token_f32` SMEM row stride to odd (97.7% fewer load conflicts, 1.18x faster on H100) |
| `deepseek-ai/FlashMLA` | [#263](https://github.com/deepseek-ai/FlashMLA/pull/263) | Open | Fix 2-way SMEM bank conflict in SM100 sparse head64 `o_accum_buf` (1.33x faster on B200, saves 1 KiB SMEM) |
| `Dao-AILab/flash-attention` | [#3309](https://github.com/Dao-AILab/flash-attention/pull/3309) | Open | Fix Ampere SMEM swizzle parameters for FP32 bank conflicts and FP8 misaligned address faults |
| `triton-lang/triton` | [#13128](https://github.com/triton-lang/triton/pull/13128) | Open | Use `shapePerCTA` in `AMDRotatingSharedEncodingAttr::toLinearLayout` |
| `HazyResearch/ThunderKittens` | [#225](https://github.com/HazyResearch/ThunderKittens/pull/225) | Open | Fix float row-major `shared_to_register` load/store for non-swizzled and 32B tiles |
| `HazyResearch/ThunderKittens` | [#226](https://github.com/HazyResearch/ThunderKittens/pull/226) | Open | Fix OOB writes in `group::load`/`store` and indexing bugs in `st_subtile` |
| `HazyResearch/ThunderKittens` | [#227](https://github.com/HazyResearch/ThunderKittens/pull/227) | Open | Fix `st_subtile` indexing and `copy()` in group shared tile maps |
| `HazyResearch/ThunderKittens` | [#228](https://github.com/HazyResearch/ThunderKittens/pull/228) | Open | Fix 16-bit TMEM `load_async` packing and column stride on Blackwell |
| `HazyResearch/ThunderKittens` | [#229](https://github.com/HazyResearch/ThunderKittens/pull/229) | Open | Eliminate SMEM bank conflicts and stack spills in Blackwell `mxfp8` and `nvfp4` quantize kernels (1.20x / 1.10x faster on B200) |
| `HazyResearch/ThunderKittens` | [#230](https://github.com/HazyResearch/ThunderKittens/pull/230) | Open | Swap half-warp atomic order in `based` `accumulate_a0` to eliminate 2-way bank conflicts (1.25x faster on H100) |
| `HazyResearch/HipKittens` | [#103](https://github.com/HazyResearch/HipKittens/pull/103) | Open | Use 2D indexing for `st_subtile` in CDNA3 shared tile maps to prevent sibling subtile clobbers |
| `NVlabs/CuTe` | [#8](https://github.com/NVlabs/CuTe/pull/8) | Open | Reject non-integer `F2` gaps before `_coalesce_z` in `left_inverse` |
| `NVlabs/CuTe` | [#9](https://github.com/NVlabs/CuTe/issues/9) | Open (issue) | Spec edge case in `F2` layout composition and inverse |

## Closed

| Repo | PR | Status | What it was |
|---|---|---|---|
| `NVIDIA/cutlass` | [#3988](https://github.com/NVIDIA/cutlass/pull/3988) | Closed | PyCuTe `shiftr`/`shiftl` infinite recursion when `shift == 0` |
| `NVIDIA/TensorRT-LLM` | [#23689](https://github.com/NVIDIA/TensorRT-LLM/pull/23689) | Closed | Vectorize SMEM reduction store in `dsv3RouterGemm` |
