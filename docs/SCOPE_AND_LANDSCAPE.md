# Scope & Related Tools

TileCert is a zero-spec static verifier for **GPU memory layouts, hardware descriptors (TMA/TMEM), parametric swizzle/stride rules, and silicon-calibrated bank conflicts and coalescing** across NVIDIA PTX (`sm_80`–`sm_121a`), AMD CDNA3/CDNA4 machine assembly (`gfx942`/`gfx950`), and Triton `.ttgir`. It also synthesizes conflict-free swizzles, padding, and `∀`-quantified rules with kernel-checked Lean 4 proofs (no `sorry` or `native_decide`).

It does not try to be a full functional-correctness prover or a CTA weak-memory concurrency checker.

## Related Tools & Overlap

| Project | Where it overlaps | How it differs |
|---|---|---|
| [Pico (POPL 2026)](https://doi.org/10.1145/3776693) | Formally verified (Rocq) warp-level bank-conflict and coalescing analysis. | Derives symbolic cost formulas for parametric loops and divergent control flow; TileCert targets production NVIDIA PTX, AMD CDNA3/CDNA4 `.s`, Triton `.ttgir`, TMA/TMEM descriptors, and conflict-free rewrite synthesis. |
| [Meta `lean_kernel_verify`](https://github.com/facebookresearch/lean_kernel_verify) | CPU-only Lean 4 PTX slicing for bounds/wrapping and Blackwell `tcgen05` TMEM/TMA hazards. | Checks inter-warp hangs, `mbarrier` protocols, exact-once writes, and cross-role barrier ordering on concrete per-input traces; does not check bank conflicts, coalescing, AMD, or synthesize layouts. |
| [TensorLean](https://arxiv.org/abs/2612.05654) & [Koska et al.](https://arxiv.org/abs/2611.04447v1) | Lean 4 PTX formalization catching OOB accesses, uninitialized reads, and TMEM wait hazards. | Prove full functional correctness, FP accuracy, and CTA weak-memory concurrency from per-kernel specs; do not do zero-spec linting, bank conflicts, AMD ISA, or layout synthesis. |
| [Cecka / `NVlabs/CuTe`](https://arxiv.org/abs/2603.02298) | CuTe layout representation and algebra (`coalesce`, `compose`, inverses, `F2` swizzles). | Mathematical specification and Python reference (`pycute`); TileCert mechanizes the algebra in Lean 4 and cross-checks against `pycute`. |
| [Tacit Research](https://tacitresearch.com/blog/proved-faster-machine-code/) | Verified low-level performance rewrites backed by Lean 4 proofs. | Targets Arm64 CPU machine code equivalence rather than GPUs. |

## Out of Scope

- **Functional correctness & FP accuracy:** TileCert verifies memory-access properties, not that a GEMM or attention kernel computes the right values.
- **CTA concurrency & synchronization protocols:** TileCert checks intra-warp/wavefront write collisions and basic TMEM wait hazards, not arbitrary multi-warp `mbarrier`, proxy-fence, or deadlock freedom.
- **NVIDIA `ptxas` lowering & wall-clock speed:** PTX-to-SASS lowering is trusted on NVIDIA ([#18](https://github.com/djsaunde/tilecert/issues/18)); use `tilecert compare` and `audit-binary` SASS histograms to catch `ptxas` de-vectorization, and confirm wall-clock speedups with `ncu` or `rocprofv3` since a rewrite can add ALU or register pressure.
