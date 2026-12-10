# Upstream Contributions

Upstream PRs and issues found by TileCert's Lean 4 layout verifier, PTX CTA engine, Blackwell `tcgen05` TMEM auditor, and differential oracles.

| Repo | PR / Issue | Summary & Empirical Result |
|---|---|---|
| `NVIDIA/cutlass` | [#3989](https://github.com/NVIDIA/cutlass/pull/3989) | `hstu_attention.py`: H100 `ncu` bank conflicts `155,662 → 0` (**1.47×** H100 / **1.33×** A100 speedup) |
| `NVIDIA/cutlass` | [#3990](https://github.com/NVIDIA/cutlass/pull/3990) | `tensorop_gemm.py` FP8: H100 `ncu` bank conflicts `273,457 → 3,331` (-98.8%) |
| `NVIDIA/cutlass` | [#3995](https://github.com/NVIDIA/cutlass/pull/3995) | CuTeDSL `make_swizzle` & `base_dsl.Swizzle`: validate `b >= 0`, `m >= 0`, `abs(s) >= b` (prevents silent identity compilation of invalid `S<4,3,3>`, B200 `4.10×` conflict slowdown) |
| `NVIDIA/cutlass` | [#3996](https://github.com/NVIDIA/cutlass/pull/3996) | `copy_traits_sm90_tma_swizzle.hpp`: fix `M == 6` (`SWIZZLE_BASE_64B`) copy-paste `static_assert(B == 2)` → `B == 1, S == 1` (`Swizzle<1,6,1>`, verified `0/256` mismatches vs `192/256` on RTX 5090 TMA store) |
| `flashinfer-ai/flashinfer` | [#10418](https://github.com/flashinfer-ai/flashinfer/pull/10418) | FA2 prefill 1-byte KV swizzle OOB & silent corruption on `(192,128)` / `(64,128)` (H100) |
| `flashinfer-ai/flashinfer` | [#10453](https://github.com/flashinfer-ai/flashinfer/pull/10453) | `cake_mxfp4_situ_moe` (`sm_103a`): replace 541 invalid `cute.make_swizzle(4,3,3)` (`|S|<B`) calls across 106 kernels |
| `HazyResearch/ThunderKittens` | [#225](https://github.com/HazyResearch/ThunderKittens/pull/225) | `shared_to_register.cuh` / `global_to_shared.cuh` layout mismatches (`192/256`, `256/512` → `0`, H100) |
| `HazyResearch/ThunderKittens` | [#226](https://github.com/HazyResearch/ThunderKittens/pull/226) | `st.cuh` `fp8e4m3` OOB (`1,024B` canary clobbered → `0`) & `st_subtile` mismatches (`992/1024 → 0`, H100) |
| `HazyResearch/ThunderKittens` | [#227](https://github.com/HazyResearch/ThunderKittens/pull/227) | `maps.cuh` `st_subtile` + `copy()`: `256/768` outside clobbered & `256/256` inside unzeroed → `0` (H100) |
| `HazyResearch/ThunderKittens` | [#228](https://github.com/HazyResearch/ThunderKittens/pull/228) | `tensor_to_register.cuh` SM100 16-bit TMEM packing/OOB: `3,936/4,096` mismatches + `2,048` OOB reads → `0` (B200) |
| `HazyResearch/ThunderKittens` | [#229](https://github.com/HazyResearch/ThunderKittens/pull/229) | Blackwell `mxfp8`/`nvfp4` quantize kernels: B200 `ncu` load/store conflicts `-95.2%`/`-92.6%`, `0 B` stack, **1.20×** `mxfp8` / **1.10×** `nvfp4` speedup, 0 bit diffs |
| `HazyResearch/ThunderKittens` | [#230](https://github.com/HazyResearch/ThunderKittens/pull/230) | `based/linear_attn.cu` `accumulate_a0`: zero-layout-change half-warp atomic order swap cuts H100 `ncu` conflicts `242,615 → 0` (-100%), **1.25×** speedup |
| `HazyResearch/HipKittens` | [#103](https://github.com/HazyResearch/HipKittens/pull/103) | CDNA3 warp/group `maps.cuh` `st_subtile`: fixes silent clobber of sibling subtiles (`256/256` clobbered & `256/256` missed → `0/256`, MI350X) |
| `vllm-project/vllm` | [#72289](https://github.com/vllm-project/vllm/pull/72289) | `moe_align_sum_kernels.cu` small-batch MoE align: pad `tokens_cnts` stride `E → E \| 1`, H100 `ncu` conflicts `4,132 → 168` (-95.9%), **1.13×** speedup, bit-exact |
| `vllm-project/vllm` | [#72290](https://github.com/vllm-project/vllm/pull/72290) | `fused_gdn_decode_kernel.cu` BF16/FP16 `load_state4`/`store_state4`: vectorize `2×32b → uint2 64b`, **1.09×** H100 MTP decode speedup, bit-exact |
| `Dao-AILab/flash-attention` | [#3309](https://github.com/Dao-AILab/flash-attention/pull/3309) | FP8 `Swizzle<3,3,3>` triggers H100 `cudaErrorMisalignedAddress` (XID 13) → `Swizzle<3,4,3>` succeeds; FP32 `ncu` conflicts `4 → 0` |
| `ROCm/aiter` | [#9317](https://github.com/ROCm/aiter/pull/9317) | `mla/fp8` (`streaming`/`rotating`/`prefetch`): MI350X `rocprofv3` LDS conflicts `-92.4%` to `-94.3%` (`8.91M → 524K`), **+10.2%** `streaming` speedup, 0 bit diffs |
| `ROCm/aiter` | [#9318](https://github.com/ROCm/aiter/pull/9318) | `fused_split_gdr_update.cu`: fixes `BK=256` uninitialized LDS `NaN` (`→ 0.00012` max err), `K<BK` OOB reads (`21×` err drop), and MI300X LDS conflicts `8.65M → 524K` (-93.9%) |
| `ROCm/aiter` | [#9332](https://github.com/ROCm/aiter/pull/9332) | `mhc_kernels.cu`: GF(2) XOR LDS swizzle cuts `SQ_LDS_BANK_CONFLICT` `-99.7%` (MI300X) / `-99.6%` (MI350X), **1.12×–1.14×** MI300X & **-2.0%** MI350X speedup, 0 bit diffs |
| `ROCm/aiter` | [#9333](https://github.com/ROCm/aiter/pull/9333) | `mha_native/fused`: Gray-code XOR V LDS layout eliminates `12B → 0B` scratch spills, `-75.0%` MI300X / `-25.0%` MI350X conflicts, `-0.9%` to `-2.1%` MI300X causal, 0 bit diffs |
| `tile-ai/tilelang` | [#5290](https://github.com/tile-ai/tilelang/pull/5290) | AMD CDNA MFMA swizzle OOB & collisions on non-power-of-two inner dims |
| `triton-lang/triton` | [#13128](https://github.com/triton-lang/triton/pull/13128) | `AMDRotatingSharedEncodingAttr::toLinearLayout` `shapePerCTA` mapping bug |
| `NVlabs/CuTe` | [#8](https://github.com/NVlabs/CuTe/pull/8) | `F2` `left_inverse` / `right_inverse` algebraic specification fix |
| `NVlabs/CuTe` | [#9](https://github.com/NVlabs/CuTe/issues/9) | `F2` layout composition/inverse edge-case spec issue |
| `deepseek-ai/FlashMLA` | [#263](https://github.com/deepseek-ai/FlashMLA/pull/263) | SM100 sparse head64 `o_accum_buf` stride `520 → 516`: B200 `ncu` conflicts `2.43M → 0` (-100%), wavefronts `2.00×` fewer, **1.33×** speedup (`25.09 → 18.82 μs`), saves 1 KiB SMEM, `max_diff=0` |
| `pytorch/FBGEMM` | [#6979](https://github.com/pytorch/FBGEMM/pull/6979) | `jagged_jagged_bmm_forward.cu` `M=3` pair-preserving XOR swizzle + `float2` loads: H100 `ncu` load conflicts `2.10M → 3.3K` (-99.8%), wavefronts `-20.9%` preserving `LDS.64`, **1.09×** speedup (`89.12 → 81.60 μs`) |
| `ggml-org/llama.cpp` | [#34262](https://github.com/ggml-org/llama.cpp/pull/34262) | `fattn-tile.cuh` `DKQ=112` `KV_tmp` stride `32 → 28`: H100 `ncu` load conflicts `102.76M → 0` & store `3.67M → 0` (-100%), load wavefronts `4.50×` fewer, **1.375×** speedup (`637.31 → 463.58 μs`), saves SMEM, `max_diff=0` |
| `ggml-org/llama.cpp` | [#34263](https://github.com/ggml-org/llama.cpp/pull/34263) | `ssm-conv.cu` odd SMEM row stride `(d_conv - 1 + 32) \| 1`: H100 `ncu` load conflicts `20.23M → 458K` (-97.7%), load wavefronts `4.56×` fewer, **1.18×** speedup (`222.94 → 188.45 μs`), `max_diff=0` |
| `NVIDIA/TransformerEngine` | [#4069](https://github.com/NVIDIA/TransformerEngine/pull/4069) | `swizzle.cu` row-scaling swizzle/unswizzle XOR (`/* TODO rotate i */`): H100 `ncu` conflicts `229,376 → 0` (-100%), wavefronts `8.0×` fewer, **1.19× / 1.20×** speedup, 0 extra SMEM, `0` byte diffs |
| `pytorch/FBGEMM` | [#6984](https://github.com/pytorch/FBGEMM/pull/6984) | `jagged_dense_bmm_forward.cu` `M=3` pair-preserving XOR swizzle + `float2` loads: H100 `ncu` load conflicts `8.44M → 48K` (-99.4%), wavefronts `-25.0%`, **1.13×** speedup (`261.31 → 231.30 μs`), `max_diff=0` |
| `Dao-AILab/quack` | [#288](https://github.com/Dao-AILab/quack/pull/288) | `hadamard.py` 1-line swizzle shift `bit_shift - log_vecsize → 5 - log_vecsize`: H100 `ncu` conflicts `-98.9%/-99.6%` (`N=256`, **1.22×** faster) & `-95.2%/-97.5%` (`N=512`, **1.06×** faster), `max_diff=0` |
