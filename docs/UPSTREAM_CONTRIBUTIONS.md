# Upstream Contributions

Upstream PRs and issues filed across flagship GPU kernel repositories, separated into TileCert core layout/memory-hierarchy findings and audit-assisted concurrency/masking findings.

## A. TileCert Core — Layout, Swizzle, Bank-Conflict, OOB & Blackwell TMEM (14)

| Repo | PR / Issue | Summary & Empirical Result |
|---|---|---|
| `NVIDIA/cutlass` | [#3989](https://github.com/NVIDIA/cutlass/pull/3989) | `hstu_attention.py`: H100 `ncu` bank conflicts `155,662 → 0` (**1.47×** H100 / **1.33×** A100 speedup) |
| `NVIDIA/cutlass` | [#3990](https://github.com/NVIDIA/cutlass/pull/3990) | `tensorop_gemm.py` FP8: H100 `ncu` bank conflicts `273,457 → 3,331` (-98.8%) |
| `flashinfer-ai/flashinfer` | [#10418](https://github.com/flashinfer-ai/flashinfer/pull/10418) | FA2 prefill 1-byte KV swizzle OOB & silent corruption on `(192,128)` / `(64,128)` (H100) |
| `HazyResearch/ThunderKittens` | [#225](https://github.com/HazyResearch/ThunderKittens/pull/225) | `shared_to_register.cuh` / `global_to_shared.cuh` layout mismatches (`192/256`, `256/512` → `0`, H100) |
| `HazyResearch/ThunderKittens` | [#226](https://github.com/HazyResearch/ThunderKittens/pull/226) | `st.cuh` `fp8e4m3` OOB (`1,024B` canary clobbered → `0`) & `st_subtile` mismatches (`992/1024 → 0`, H100) |
| `HazyResearch/ThunderKittens` | [#227](https://github.com/HazyResearch/ThunderKittens/pull/227) | `maps.cuh` `st_subtile` + `copy()`: `256/768` outside clobbered & `256/256` inside unzeroed → `0` (H100) |
| `HazyResearch/ThunderKittens` | [#228](https://github.com/HazyResearch/ThunderKittens/pull/228) | `tensor_to_register.cuh` SM100 16-bit TMEM packing/OOB: `3,936/4,096` mismatches + `2,048` OOB reads → `0` (B200) |
| `vllm-project/vllm` | [#72041](https://github.com/vllm-project/vllm/pull/72041) | MXFP4/NVFP4 MoE odd `block.x=45` (`K=2880`) SF race & unpadded `group_k`: `12/1440` SF / `736/2880` max mismatches → `0` (B200) |
| `vllm-project/vllm` | [#72042](https://github.com/vllm-project/vllm/pull/72042) | `nvfp4_kv_cache_kernels.cu` 4×4 SF swizzle collisions (`24`) + OOB (`8B`) on `head_size=96` (B200) |
| `Dao-AILab/flash-attention` | [#3309](https://github.com/Dao-AILab/flash-attention/pull/3309) | FP8 `Swizzle<3,3,3>` triggers H100 `cudaErrorMisalignedAddress` (XID 13) → `Swizzle<3,4,3>` succeeds; FP32 `ncu` conflicts `4 → 0` |
| `tile-ai/tilelang` | [#5290](https://github.com/tile-ai/tilelang/pull/5290) | AMD CDNA MFMA swizzle OOB & collisions on non-power-of-two inner dims |
| `triton-lang/triton` | [#13128](https://github.com/triton-lang/triton/pull/13128) | `AMDRotatingSharedEncodingAttr::toLinearLayout` `shapePerCTA` mapping bug |
| `NVlabs/CuTe` | [#8](https://github.com/NVlabs/CuTe/pull/8) | `F2` `left_inverse` / `right_inverse` algebraic specification fix |
| `NVlabs/CuTe` | [#9](https://github.com/NVlabs/CuTe/issues/9) | `F2` layout composition/inverse edge-case spec issue |

## B. Audit-Assisted — Concurrency, Scheduler & Masking (6)

| Repo | PR | Summary & Empirical Result |
|---|---|---|
| `flashinfer-ai/flashinfer` | [#10421](https://github.com/flashinfer-ai/flashinfer/pull/10421) | Hopper SWA final V tile (`16,384/16,384` NaNs → `0` e2e on H100), `mla_hopper` warp mask, `convert_type` lifetime |
| `flashinfer-ai/flashinfer` | [#10422](https://github.com/flashinfer-ai/flashinfer/pull/10422) | SM100 FMHA idle-CTA scheduler (`[145,1,1,1] → [1,1,1,1]` on 148-SM B200), `correction_empty` fence, `tmem_allocator` barrier |
| `flashinfer-ai/flashinfer` | [#10423](https://github.com/flashinfer-ai/flashinfer/pull/10423) | `sm_120a` NVFP4 causal/tail KV masking (`528/2048 → 0`), `store_zero` guard, MoE acquire barrier (`nvcc 12.8 -ptx`) |
| `vllm-project/vllm` | [#72044](https://github.com/vllm-project/vllm/pull/72044) | SM100 MLA `smem_exchange` post-read barrier, `load_page_table` OOB (`4/4 → 0`), `dim_k=0` split (`-1 → 0`, B200) |
| `sgl-project/sglang` | [#55537](https://github.com/sgl-project/sglang/pull/55537) | SM100 MXFP8 group quant tile-local `m` & stale padded SF bytes (`448/448 → 0`, B200) |
| `sgl-project/sglang` | [#55542](https://github.com/sgl-project/sglang/pull/55542) | `merge_attn_states` `-inf` NaNs (`32/32 → 0`, H100) & UE8M0 padding (`0xAB → 0x00`) |
