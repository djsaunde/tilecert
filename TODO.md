# TODO

## Upstream Bug Hunting (Post-Silicon Validation)
- [x] **MI350X (`gfx950` CDNA4) corpus scan & benchmark:** scanned 56 ROCm 7.2.4 `.s` files (`HipKittens` + `ROCm/aiter`, 2,652 kernels) and 54 CUDA 12.9 `.ptx` files; benchmarked top candidates on live MI350X (`mhc_post_pre_gfx950` skipped as HBM-bound +0.8%; `mla/fp8` shipped as **`ROCm/aiter#9317`** with -94.1% LDS conflicts & +10.2% speedup).
- [ ] Optional follow-up: profile remaining MI300X (`gfx942`) candidates (`aiter/csrc/kernels/mhc_kernels.cu` 8-way `ds_read_b128`, `fmoe_g1u1_bf16_small_m.cu` dual-offset `ds_read2st64_b32`).

## Open Upstream PR Follow-Up
- [ ] **`flashinfer-ai/flashinfer#10418`:** fill out PR description template sections so `Description check` passes (note: CodeRabbit's `_max_total_num_rows` ordering note at `flashinfer/prefill.py:6204` is pre-existing upstream code, outside PR scope).
- [ ] Monitor maintainer reviews on remaining 11 open PRs/issues (`NVIDIA/cutlass#3989/#3990`, `HazyResearch/ThunderKittens#225–#228`, `Dao-AILab/flash-attention#3309`, `tile-ai/tilelang#5290`, `triton-lang/triton#13128`, `NVlabs/CuTe#8/#9`).

## Repo Cleanup
- [x] Removed 627 MB of local non-project clutter (`google-cloud-cli-linux-x86_64.tar.gz`, `google-cloud-sdk/`) and cleaned `.gitignore`.
- [x] Consolidated `tests/gpu_validation/` to symmetric 4-GPU suites (`nvidia_ncu_concordance.py` + `h100_ncu_concordance.json` + `b200_ncu_concordance.json`, `amd_rocprof_concordance.py` + `mi300x_concordance.json` + `mi350x_concordance.json`) and wired all 88/88 silicon concordance replays into `pytest` / CI.
