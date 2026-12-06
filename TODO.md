# TODO

## Upstream Bug Hunting (Post-Silicon Validation)
- [ ] **MI350X (`gfx950` CDNA4) & B200 (`sm_100a`) bug hunt in the wild:** run the silicon-validated `tilecert-lean audit-amdgpu --arch gfx950` and `tilecert-lean audit-ptx --arch sm_100a` across `ROCm/aiter`, `HipKittens`, `vllm`/`sglang` ROCm kernels, and `triton` to catch real CDNA4 regressions (e.g., MI300X `Swizzle<3,4,3>` patterns ported naively to MI350X, which are conflict-free on CDNA3 but stall on CDNA4) and submit upstream PRs.

## Open Upstream PR Follow-Up
- [ ] **`flashinfer-ai/flashinfer#10418`:** fill out PR description template sections so `Description check` passes (note: CodeRabbit's `_max_total_num_rows` ordering note at `flashinfer/prefill.py:6204` is pre-existing upstream code, outside PR scope).
- [ ] Monitor maintainer reviews on remaining 11 open PRs/issues (`NVIDIA/cutlass#3989/#3990`, `HazyResearch/ThunderKittens#225–#228`, `Dao-AILab/flash-attention#3309`, `tile-ai/tilelang#5290`, `triton-lang/triton#13128`, `NVlabs/CuTe#8/#9`).

## Repo Cleanup
- [x] Removed 627 MB of local non-project clutter (`google-cloud-cli-linux-x86_64.tar.gz`, `google-cloud-sdk/`) and cleaned `.gitignore`.
- [x] Consolidated `tests/gpu_validation/` to symmetric 4-GPU suites (`nvidia_ncu_concordance.py` + `h100_ncu_concordance.json` + `b200_ncu_concordance.json`, `amd_rocprof_concordance.py` + `mi300x_concordance.json` + `mi350x_concordance.json`) and wired all 88/88 silicon concordance replays into `pytest` / CI.
