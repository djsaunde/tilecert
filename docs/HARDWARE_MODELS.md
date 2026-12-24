# Silicon-Validated GPU Memory Models (13 SKUs: A100, A10G, L40S, RTX 4070 Laptop, H100, H200, B200, B300, RTX PRO 6000, RTX 5090, GB10, MI300X, MI350X)

Formal verification of GPU memory layouts is only as faithful as the hardware model inside the proof assistant. To close the spec-vs-silicon gap, TileCert validates its Lean 4 hardware models ([BankModel.lean](../TileCert/Hardware/BankModel.lean), [CoalesceModel.lean](../TileCert/Hardware/CoalesceModel.lean), [DescriptorModel.lean](../TileCert/Hardware/DescriptorModel.lean), [AmdLdsModel.lean](../TileCert/Hardware/AmdLdsModel.lean)) against real hardware performance counters, `ptxas`, and live TMA execution across **thirteen physical GPU SKUs** spanning every NVIDIA generation from Ampere through Grace-Blackwell GB10 (`sm_121a`) plus AMD CDNA3 and CDNA4:

| GPU | ISA Target | Profiler / Method | Calibration Result | Raw Capture |
|---|---|---|---|---|
| **NVIDIA A100 SXM4** | `sm_80` (Ampere) | `ncu` + `ptxas` + device attrs (`164 KiB` SMEM) | **20 / 20 exact** | [a100.json](../tests/gpu_validation/captures/a100.json) |
| **NVIDIA A10G / A10** | `sm_86` (Ampere) | `ncu` + `ptxas` + device attrs (`100 KiB` SMEM) | **20 / 20 exact** | [a10g.json](../tests/gpu_validation/captures/a10g.json) |
| **NVIDIA L40S** | `sm_89` (Ada) | `ncu` + `ptxas` + device attrs (`100 KiB` SMEM) | **20 / 20 exact** | [l40s.json](../tests/gpu_validation/captures/l40s.json) |
| **NVIDIA GeForce RTX 4070 Laptop** | `sm_89` (Ada) | `ncu` + `ptxas` + device attrs (`36 SMs`, `100 KiB` SMEM) | **20 / 20 exact** | [rtx4070_laptop.json](../tests/gpu_validation/captures/rtx4070_laptop.json) |
| **NVIDIA Hopper H100** | `sm_90a` (Hopper) | `ncu` (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum`, `wavefronts`, `t_sectors`) | **22 / 22 exact** | [h100.json](../tests/gpu_validation/captures/h100.json) |
| **NVIDIA Hopper H200** | `sm_90a` (Hopper) | `ncu` + `ptxas` + device attrs (`132 SMs`, `228 KiB` SMEM) | **22 / 22 exact** | [h200.json](../tests/gpu_validation/captures/h200.json) |
| **NVIDIA Blackwell B200** | `sm_100a` (Blackwell) | `ncu` + all 7 TMA Load/Store modes + `ptxas` CUDA 12.9.1 | **22 / 22 exact + 7/7 TMA** | [b200.json](../tests/gpu_validation/captures/b200.json) |
| **NVIDIA Blackwell Ultra B300** | `sm_103a` (Blackwell Ultra) | `ncu` (CUDA 13.1) + all 7 TMA Load/Store modes + `ptxas` (`148 SMs`, `228 KiB` SMEM) | **22 / 22 exact + 7/7 TMA** | [b300.json](../tests/gpu_validation/captures/b300.json) |
| **NVIDIA RTX PRO 6000 Blackwell** | `sm_120a` (Blackwell Server) | `ncu` + live all 7 TMA Load/Store modes + device attrs (`188 SMs`, `100 KiB` SMEM) | **22 / 22 exact + 7 / 7 TMA + SMEM** | [rtxpro6000.json](../tests/gpu_validation/captures/rtxpro6000.json), [rtxpro6000_ncu.json](../tests/gpu_validation/captures/rtxpro6000_ncu.json) |
| **NVIDIA GeForce RTX 5090** | `sm_120` (GeForce Blackwell) | Driver API + PTX 8.7/8.8 JIT + all 7 TMA modes + volatile `ld.shared` timing (`100 KiB` SMEM) | **7 / 7 TMA + ISA + bank scaling** | [rtx5090.json](../tests/gpu_validation/captures/rtx5090.json) |
| **NVIDIA GB10 (DGX Spark)** | `sm_121a` (Grace-Blackwell ARM64) | Live all 7 TMA Load/Store modes + `ptxas` PTX 9.0 + device attrs (`48 SMs`, `100 KiB` SMEM) | **7 / 7 TMA + ISA + SMEM** | [gb10.json](../tests/gpu_validation/captures/gb10.json) |
| **AMD Instinct MI300X** | `gfx942` (CDNA3) | `rocprofv3` (`SQ_LDS_BANK_CONFLICT`, `TCP_TCC_READ_REQ_sum`) | **20 / 20 exact** | [mi300x.json](../tests/gpu_validation/captures/mi300x.json) |
| **AMD Instinct MI350X** | `gfx950` (CDNA4) | `rocprofv3` (`SQ_LDS_BANK_CONFLICT`, `TCP_TCC_READ_REQ_sum`) | **24 / 24 exact** | [mi350x.json](../tests/gpu_validation/captures/mi350x.json) |

Total hardware counter concordance: **234 / 234 exact integer matches** (`190/190` NVIDIA `ncu` across 7 architectures + `44/44` AMD `rocprofv3` across 2 architectures), replayed automatically in CI via `test_h100_and_b200_silicon_concordance_exact` and `test_mi300x_and_mi350x_silicon_concordance_exact`.

---

## Hardware-Model Calibration Details (Silicon vs. Simplified Models)

Validating the Lean hardware models against live performance counters exposed one major underdocumented architectural behavior on AMD CDNA4, plus three counter- and spec-modeling subtleties that naive static analyzers routinely get wrong.

### Underdocumented Behavior: AMD CDNA4 (`gfx950` / MI350X) LDS Crossbar Is Width-Dependent Half-Wavefront, Not Uniform 64-Bank

High-level CDNA4 summaries state that LDS doubled from 32 to 64 banks (`(addr / 4) % 64`). Real `rocprofv3` counters on MI350X show a more specific width-dependent crossbar behavior:

- **Every `ds_*` instruction executes in 2 half-wavefronts** (`lanes 0..31`, then `lanes 32..63`).
- **`b8` / `b16` / `b32` still map modulo 32 banks (`word % 32`)**, with **1 baseline cycle per half-wavefront**:
  - `addr = lane * 128` (`stride = 32` dwords) stalls **62 cycles** on MI350X (`(32 - 1) × 2`, identical to MI300X, versus **30 cycles** `(16 - 1) × 2` predicted by a uniform 64-bank half-wavefront model where even lanes hit bank `0` and odd lanes hit bank `32`).
  - `addr = lane * 256` stalls **62 cycles** (`32`-way per half-wavefront, not `64`-way).
  - `if (lane < 16)` with byte address `addr = lane * 16` (`lds[lane * 4]`, `b32`) stalls **1 cycle** (`lane 0` at word 0 and `lane 8` at word 32 collide on bank 0 modulo 32, versus **0 cycles** predicted by a uniform 64-bank model).
- **`b64` and CDNA4 transpose loads (`ds_read_b64_tr_b*`) map modulo 64 banks (`word % 64`)**, with **1 baseline cycle per half-wavefront**:
  - `ds_read_b64` at `addr = lane * 128` drops from **60 stall cycles** on MI300X to **30 stall cycles** on MI350X (`2` half-waves × `15` excess).
  - Note on mnemonics: ROCm 7.2.4 spells CDNA4 transpose loads `ds_read_b64_tr_b16` / `ds_read_b64_tr_b8` / `ds_read_b64_tr_b4` / `ds_read_b96_tr_b6` (`ds_read_tr16_b64` is GFX12/RDNA4).
- **`b96` / `b128` map modulo 64 banks (`word % 64`) with a 2-cycle baseline per half-wavefront**:
  - Across 32 lanes issuing 4 dwords each (128 dwords total across 64 banks), the conflict-free baseline is **2 words per bank per half-wavefront** (`excess(h) = max(0, max_bank_words(h) - 2)`).
  - Formalized in Lean via `phaseLoadMaxWay_le_two_iff` ([BankModel.lean](../TileCert/Hardware/BankModel.lean)) and `fastMaskedAmdLdsStats_bcf_iff` ([AmdLdsModel.lean](../TileCert/Hardware/AmdLdsModel.lean)).
  - **Direct porting implication:** NVIDIA/MI300X `Swizzle<3,4,3>` (`lds_b128_swizzle343_clean`) achieves **0 stall cycles on MI300X** (`gfx942`) yet **regresses to 4 stall cycles on MI350X** (`gfx950`, hitting 4 distinct words on a bank per half-wave: `(4 - 2) × 2 = 4`). By contrast, both `Swizzle<4,4,4>` and Triton's `AMDRotatingSharedEncodingAttr` (`max_bank_words = 2 ≤ 2`) achieve **0 stall cycles on both MI300X and MI350X** (`amd_rotating_shared_cdna3_cdna4_bcf` in [LinearLayout.lean](../TileCert/Hardware/LinearLayout.lean)).
- **`ds_read2_b32` / `ds_write2_b32` issue sequentially on CDNA4 vs. jointly on CDNA3**:
  - On CDNA3 (`gfx942`), `offset0` and `offset1` execute together inside one 16-lane sub-wavefront phase (`4 × 16`), so `offset0` and `offset1` from the same lane can collide with each other (a real bug TileCert caught in `ROCm/aiter`'s `fmoe_g1u1_bf16_small_m.cu`).
  - On CDNA4 (`gfx950`), `ds_read2_b32` executes `offset0` and `offset1` as **two sequential 32-bank half-wavefront passes**: `lds_read2_b32_cross_offset_conflict` (`addr0 = l*4`, `addr1 = l*4 + 128`) drops to **0 stall cycles**, while `lds_read2_b32_clean_phase_split` (`(l % 16)*4 + (l / 16)*128`) incurs **4 stall cycles** because lanes `0..15` and `16..31` share a 32-lane half-wavefront.

### Model Calibration: Shared-Memory / LDS Stores Count Distinct 32-Bit Words Per Bank

Online CUDA guides and naive static checkers often claim only loads broadcast while same-word stores serialize. Live `ncu` and `rocprofv3` counters confirm all eight counter-profiled GPUs count hardware bank conflicts strictly as distinct 32-bit words per bank for both loads and stores:

- `st.shared.u32 [0]` (all 32 lanes write word 0): **0 conflicts / 1 wavefront** on H100 & B200; `ds_write_b32 [0]`: **0 stall cycles** on MI300X & MI350X.
- `st.shared.u8 [lane]` (4 lanes write distinct bytes of word 0) and `st.shared.u16 [lane * 2]` (2 lanes write distinct halves of word 0): **0 conflicts / 1 wavefront** on H100 & B200 (hardware byte-enable write-combining).
- `st.shared.u32` where lanes `0` and `1` write word `0` and word `32` (two distinct words on bank 0): **1 conflict / 2 wavefronts** on H100 & B200.

TileCert separates **hardware bank-conflict stalls** (`MaskedBankConflictFree` / `MaskedAmdLdsConflictFree`) from **intra-warp/wavefront write-write data races** (`MaskedWarpByteWriteRaceFree` / `MaskedAmdLdsWriteCollisionFree`), which are correctness hazards rather than bank stalls.

### PTX Spec Calibration: `ldmatrix.x1` / `ldmatrix.x2` and `stmatrix.x1` Active Pointer Lanes

As specified in the PTX ISA manual (and verified on H100 and B200), `ldmatrix.x1` and `stmatrix.x1` read pointer operands only from lanes `0..7` (1 phase), and `ldmatrix.x2` reads only from lanes `0..15` (2 phases). Passing worst-case conflicting addresses in unused lanes `8..31` (or `16..31`) produces **0 bank conflicts and 1 (or 2) wavefronts**, which static 32-lane checkers must respect to avoid false positives.

### Calibration Finding: Blackwell Family (`B200 sm_100a`, `B300 sm_103a`, `RTX PRO 6000 sm_120a`, `RTX 5090 sm_120`, `GB10 sm_121a`) TMA Direction Matrix & PTX 8.8 256-Bit Global-Only Rule

Live execution across all five Blackwell silicon variants (**B200** `cc 10.0` 148 SMs / 228 KiB SMEM, **B300 SXM6 AC** `cc 10.3` 148 SMs / 228 KiB SMEM, **RTX PRO 6000** `cc 12.0` 188 SMs / 100 KiB SMEM, **GeForce RTX 5090** `cc 12.0` 170 SMs / 100 KiB SMEM, and **GB10** `cc 12.1` 48 SMs / 100 KiB SMEM) established three architectural ground truths:

- **Complete 7-mode `CUtensorMapSwizzle` Load vs. Store matrix (identical across all five Blackwell SKUs):**
  - `NONE` (`0`), `32B` (`1`), `64B` (`2`), `128B` (`3`): **Load & Store**, `Swizzle<0..3, 4, 3>` (`0 / 256` word mismatches).
  - `128B_ATOM_32B` (`4`): **Load & Store**, `Swizzle<2, 5, 2>` (`0 / 256` word mismatches).
  - **`128B_ATOM_32B_FLIP_8B` (`5`)**: **Load-only!** TMA Load succeeds with `0 / 256` mismatches (`Swizzle<2, 5, 2>(x) ^ (((x >> 7) & 1) << 3)`), while TMA Store traps with `cudaErrorIllegalInstruction (715)` on B200 and B300.
  - **`128B_ATOM_64B` (`6`)**: **Store-only!** TMA Store succeeds with **`0 / 256` mismatches vs. `Swizzle<1, 6, 1>`** (and `192 / 256` mismatches vs. `Swizzle<2, 6, 2>`, leading to upstream fix [NVIDIA/cutlass#3996](https://github.com/NVIDIA/cutlass/pull/3996)), while TMA Load traps with `cudaErrorIllegalInstruction (715)` on all five Blackwell GPUs.
  - Formalized in `TmaHwSwizzle`, `ValidTmaHwDirection`, `ValidTmaDirection`, `sm100Sw128_64BBytes := ⟨1, 6, 1⟩`, `sm103_arch_invariants`, and `sm120_arch_invariants` ([Swizzle.lean](../TileCert/Swizzle.lean), [DescriptorModel.lean](../TileCert/Hardware/DescriptorModel.lean)).
- **PTX 8.8 256-bit vector load/store (`.v8.u32` / `.v4.b64`) is `.global`-only across all Blackwell targets:**
  - `ptxas` (CUDA 12.9.1) accepts `ld.global.v8.u32` and `ld.global.v4.b64` on `sm_100a`, `sm_103a`, and `sm_120` (and rejects them on `sm_80`, `sm_86`, `sm_89`).
  - `ptxas` **rejects** `ld.shared.v8.u32` and `ld.shared.v4.b64` on **every** architecture including `sm_100a` and `sm_103a` (`global state space expected for feature '256 bit wide load/store'`). Modeled via `GpuArch.supportsB256Global` vs. `GpuArch.supportsB256Smem` in [DescriptorModel.lean](../TileCert/Hardware/DescriptorModel.lean) and enforced in [PtxIsa.lean](../TileCert/Isa/PtxIsa.lean).
- **Ampere (`A100 sm_80`, `A10G sm_86`) & Ada (`L40S sm_89`) `ncu` concordance (`60 / 60` exact):**
  - Same-word `st.shared.u32` (`0 conf / 1 wf`), two-word same-bank `st.shared.u32` (`1 conf / 2 wf`), sub-word `st.shared.u8` / `st.shared.u16` byte-enable write-combining (`0 conf / 1 wf`), and `ldmatrix.x1` / `ldmatrix.x2` inactive-lane masking (`0 conf`) match Hopper and Blackwell identically on all three pre-Hopper architectures.
- **RTX 5090 volatile `ld.shared` bank-conflict latency scaling (cycles/load over 256 loads):**
  - `b32`: broadcast `4.14`, 1-way `4.12`, 4-way `8.12`, 8-way `16.12`, 16-way `32.12`, 32-way `64.12` (exact 2× scaling per doubling).
  - `b64`: broadcast `4.14`, 1-way `4.16`, 2-way `8.14`, 8-way `32.13`, 16-way `64.13` (exact 2-phase × 16-lane × 2-bank scaling).
  - `b128`: broadcast `4.17`, 1-way `8.65`, unswizzled 8-way `64.15`, `Swizzle<3,4,3>` on 128B stride `8.65` (identical to 1-way, 7.4× faster than unswizzled).

### CDNA Hierarchy Calibration: L1 (64B) vs. L2/TCC (128B) Coalescing Granularity

Matching documented CDNA cache hierarchy on both MI300X and MI350X, `TCP_TCC_READ_REQ_sum` counts **128-byte L2/TCC cache-line requests** (`gmem_b32_coalesced = 2`, `gmem_b128_coalesced = 8`, `gmem_b32_stride16_uncoalesced = 32`), modeled separately by `amdDistinctTccLines128` alongside 64-byte L1 sectors (`amdDistinctCacheLines64`).

---

## Reference Silicon Concordance Tables (H100 / B200 / MI300X / MI350X: 88 Kernels)

### NVIDIA Hopper H100 (`sm_90a`) & Blackwell B200 (`sm_100a`): 44 / 44 Exact

| Kernel | Category | Lean Prediction | H100 `ncu` | B200 `ncu` |
|---|---|---|---|---|
| `smem_ld_b32_linear_clean` | `smem_ld` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_ld_b32_broadcast_clean` | `smem_ld` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_ld_b32_stride32_32way` | `smem_ld` | `31 conf / 32 wf` | `31 / 32` | `31 / 32` |
| `smem_ld_b128_sw343_clean` | `smem_ld` | `0 conf / 4 wf` | `0 / 4` | `0 / 4` |
| `smem_ld_b128_sw252_sm100_clean` | `smem_ld` | `0 conf / 4 wf` | `0 / 4` | `0 / 4` |
| `smem_ld_ldmatrix_x1_inactive_garbage` | `smem_ld` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_ld_ldmatrix_x2_inactive_garbage` | `smem_ld` | `0 conf / 2 wf` | `0 / 2` | `0 / 2` |
| `smem_st_b32_linear_clean` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_b32_stride32_32way` | `smem_st` | `31 conf / 32 wf` | `31 / 32` | `31 / 32` |
| `smem_st_b32_same_word` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_b32_two_words_same_bank` | `smem_st` | `1 conf / 2 wf` | `1 / 2` | `1 / 2` |
| `smem_st_b8_same_word_distinct_bytes` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_b16_same_word_distinct_halves` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_b32_pred_lane0_clean` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_stmatrix_x4_sw343_clean` | `smem_st` | `0 conf / 4 wf` | `0 / 4` | `0 / 4` |
| `smem_st_stmatrix_x1_inactive_garbage` | `smem_st` | `0 conf / 1 wf` | `0 / 1` | `0 / 1` |
| `smem_st_b128_sw343_clean` | `smem_st` | `0 conf / 4 wf` | `0 / 4` | `0 / 4` |
| `smem_st_b128_noswizzle_conflict` | `smem_st` | `28 conf / 32 wf` | `28 / 32` | `28 / 32` |
| `gmem_coalesced_u32_4sec` | `gmem` | `4 sectors` | `4` | `4` |
| `gmem_coalesced_u128_16sec` | `gmem` | `16 sectors` | `16` | `16` |
| `gmem_misaligned_plus4_5sec` | `gmem` | `5 sectors` | `5` | `5` |
| `gmem_stride8_u32_32sec` | `gmem` | `32 sectors` | `32` | `32` |

### AMD Instinct MI300X (`gfx942` CDNA3) & MI350X (`gfx950` CDNA4): 44 / 44 Exact

| Kernel | Category | Lean (`cdna3`) | MI300X `rocprofv3` | Lean (`cdna4`) | MI350X `rocprofv3` |
|---|---|---|---|---|---|
| `lds_b32_linear_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_b32_broadcast_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_b32_stride2_2way` | `lds` | `2` | `2` | `2` | `2` |
| `lds_b32_stride32_cdna3_vs_cdna4` | `lds` | `62` | `62` | `62` | `62` |
| `lds_b32_stride64_conflict` | `lds` | `62` | `62` | `62` | `62` |
| `lds_b64_linear_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_b64_stride16_conflict` | `lds` | `60` | `60` | `30` | `30` |
| `lds_b128_linear_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_b128_noswizzle_col_conflict` | `lds` | `56` | `56` | `28` | `28` |
| `lds_b128_swizzle343_clean` | `lds` | `0` | `0` | `4` | `4` |
| `lds_b128_swizzle444_cdna4_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_b128_triton_rotating_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_st_b32_linear_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_st_b32_stride32_conflict` | `lds` | `62` | `62` | `62` | `62` |
| `lds_st_b32_same_addr_coalesced` | `lds` | `0` | `0` | `0` | `0` |
| `lds_st_b32_exec_lane0_clean` | `lds` | `0` | `0` | `0` | `0` |
| `lds_st_b32_exec_lt16_cdna4_only` | `lds` | `1` | `1` | `1` | `1` |
| `lds_read2_b32_clean_phase_split` | `lds_dual` | `0` | *(not in v1 run)* | `4` | `4` |
| `lds_read2_b32_cross_offset_conflict` | `lds_dual` | `4` | *(not in v1 run)* | `0` | `0` |
| `lds_b96_linear_clean` | `lds` | `0` | *(not in v1 run)* | `0` | `0` |
| `lds_tr16_b64_cdna4_clean` | `lds` | *(CDNA4 only)* | - | `0` | `0` |
| `gmem_b32_coalesced` | `gmem` | `2 TCC` | `2` | `2 TCC` | `2` |
| `gmem_b128_coalesced` | `gmem` | `8 TCC` | `8` | `8 TCC` | `8` |
| `gmem_b32_stride16_uncoalesced` | `gmem` | `32 TCC` | `32` | `32 TCC` | `32` |

---

## Reproducing Locally & on Live GPUs

```bash
# Replay all 234 captured silicon kernel checks against compiled Lean 4 `tilecert-oracle` on CPU
.venv/bin/pytest -v -k silicon_concordance_exact

# Re-run live NVIDIA H100 / B200 capture via Modal + Nsight Compute
.venv/bin/modal run tests/gpu_validation/nvidia_ncu_concordance.py --gpu H100
.venv/bin/modal run tests/gpu_validation/nvidia_ncu_concordance.py --gpu B200

# Re-run live AMD MI300X / MI350X capture on a ROCm host
python3 tests/gpu_validation/amd_rocprof_concordance.py --arch gfx942 --out tests/gpu_validation/captures/mi300x.json
python3 tests/gpu_validation/amd_rocprof_concordance.py --arch gfx950 --out tests/gpu_validation/captures/mi350x.json
```
