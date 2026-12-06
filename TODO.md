# TODO

## Upstream Bug Hunting (Post-Silicon Validation)
- [x] **MI350X (`gfx950` CDNA4) & MI300X (`gfx942` CDNA3) corpus scan & benchmarks:** scanned 56 ROCm 7.2.4 `.s` files (`HipKittens` + `ROCm/aiter`, 2,652 kernels) and 54 CUDA 12.9 `.ptx` files. Benchmarked and shipped **`ROCm/aiter#9317`** (`mla/fp8`, MI350X -94.1% LDS conflicts, +10.2% `streaming` speedup) and **`ROCm/aiter#9318`** (`fused_split_gdr_update.cu`, MI300X `BK=256` `NaN` fix, `K<BK` OOB fix, -93.9% LDS conflicts). Triaged and skipped HBM-bound/non-hot-loop hits (`mhc_post_pre_gfx950` +0.8%, `mha_native` CDNA3-only, `fmoe_g1u1_bf16_small_m` 8-step epilogue, `mhc_kernels.cu` async `buffer_load ... lds`).

## Open Upstream PR Follow-Up
- [x] **`ROCm/aiter#9317` & `#9318`:** both include `@aiter-bot` `PR Self-Review` sections and live silicon verification tables.
- [x] **`flashinfer-ai/flashinfer#10418`:** filled out PR description template sections for `Description check`.
- [ ] Monitor maintainer reviews across all 23 open upstream PRs/issues (15 TileCert tool-found in `docs/UPSTREAM_CONTRIBUTIONS.md` + 8 auditor-agent PRs across `vllm`, `sglang`, `flashinfer`).

## Repo Cleanup
- [x] Removed 627 MB of local non-project clutter (`google-cloud-cli-linux-x86_64.tar.gz`, `google-cloud-sdk/`) and cleaned `.gitignore`.
- [x] Consolidated `tests/gpu_validation/` to symmetric 4-GPU suites (`nvidia_ncu_concordance.py` + `h100_ncu_concordance.json` + `b200_ncu_concordance.json`, `amd_rocprof_concordance.py` + `mi300x_concordance.json` + `mi350x_concordance.json`) and wired all 88/88 silicon concordance replays into `pytest` / CI.
