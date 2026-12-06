# Scope & Related Tools

TileCert verifies **GPU memory layouts, warp/wavefront safety, hardware descriptors (TMA/TMEM), and silicon-calibrated bank conflicts/coalescing** across NVIDIA (`sm_80`–`sm_121a`), AMD CDNA3/CDNA4 (`gfx942`/`gfx950`), and Triton `.ttgir`—and synthesizes conflict-free layout rewrites with kernel-checked Lean 4 proofs (zero `sorry` or `native_decide`).

It intentionally does **not** try to replace full functional-equivalence provers or concurrent GPU memory-model checkers.

## Out of Scope (and What Covers It)

| Area | Why it's out of scope | Use instead |
|---|---|---|
| **Functional correctness & FP accuracy** | TileCert proves memory-access properties, not that a GEMM/attention kernel computes the right floats. | [TensorLean](https://arxiv.org/abs/2612.05654), [Koska et al.](https://arxiv.org/html/2611.04447v1), [Tacit Research](https://tacitresearch.com/blog/proved-faster-machine-code/) |
| **Inter-warp / CTA data races & weak memory models** | TileCert checks intra-warp/wavefront write collisions only, not arbitrary CTA/cluster thread interleavings. | [Koska et al.](https://arxiv.org/html/2611.04447v1), [TensorLean](https://arxiv.org/abs/2612.05654), [Meta `lean_kernel_verify`](https://github.com/facebookresearch/lean_kernel_verify) |
| **NVIDIA PTX `mbarrier`, proxy fences, `wgmma` sync & deadlocks** | Already directly modeled by dedicated Lean 4 PTX verifiers (TileCert only checks `tcgen05` TMEM lifecycle/wait hazards and straight-line uninit reads). | [Koska et al.](https://arxiv.org/html/2611.04447v1), [TensorLean](https://arxiv.org/abs/2612.05654), [Meta `lean_kernel_verify`](https://github.com/facebookresearch/lean_kernel_verify) |
| **Symbolic cost formulas for arbitrary data-dependent indexing** | TileCert handles arbitrary-depth affine loops (via GCD periodicity), symbolic aligned bases, and `--assume` preconditions, failing closed otherwise. | [Pico (POPL 2026)](https://doi.org/10.1145/3776693) |
| **NVIDIA `ptxas` PTX → SASS lowering & local spills** | Trusted on NVIDIA in `v0.1.0` (phased `nvdisasm` spill/width check tracked in [#18](https://github.com/djsaunde/tilecert/issues/18)); AMD is already audited at machine ISA. | `nvdisasm`, `cuobjdump`, `ncu` |
| **Wall-clock speed, occupancy & register pressure** | Removing bank conflicts can still slow a kernel down if a rewrite adds ALU or loop overhead—always benchmark on hardware. | `ncu`, `rocprofv3` |

## How They Fit Together

Run **TileCert** in CPU-only CI to catch layout bugs, TMA/TMEM errors, and bank conflicts across NVIDIA and AMD before touching a GPU; use **TensorLean / Koska et al. / `lean_kernel_verify`** when you need full functional or CTA concurrency proofs on NVIDIA PTX; and confirm end-to-end speedups with **`ncu` / `rocprofv3`**.
