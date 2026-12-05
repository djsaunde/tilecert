/-
  TileCert.Hardware.TmemModel
  ===========================
  Hardware-faithful NVIDIA Blackwell (SM100 `tcgen05`) Tensor Memory (TMEM)
  layout, packing, and column-bounds verification model.

  Primary sources:
  - NVIDIA PTX ISA 8.7+ (`tcgen05.ld` / `tcgen05.st` / `tcgen05.alloc`)
  - `third_party/cutlass/include/cute/atom/copy_traits_sm100.hpp` (L673–L765)
  - `third_party/cutlass/include/cutlass/epilogue/collective/builders/sm100_builder.inl` (L671–L690)

  Zero external dependencies (Lean 4 core Init/Std only).
  All theorems are kernel-checked with zero `sorry`, zero `native_decide`,
  and only standard Lean axioms.
-/

namespace TileCert.Hardware

/-- Blackwell SM100 Tensor Memory hardware row (datapath) capacity. -/
def SM100_MAX_TMEM_ROWS : Nat := 128

/-- Blackwell SM100 Tensor Memory hardware 32-bit column capacity per CTA. -/
def SM100_MAX_TMEM_COLS : Nat := 512

/-- TMEM element packing convention inside 32-bit TMEM cells.
    - `packed`: `4 / elemBytes` elements packed contiguously per 32-bit TMEM column
      (`tcgen05.ld`/`st` without `.pack::16b`/`.unpack::16b`; used for A-operands and
      register->TMEM `store_async` of `fp8`/`bf16`/`half`/`fp32`).
    - `sparse16b`: 16-bit elements stored sparsely in the low 16 bits of each 32-bit TMEM
      column (`tcgen05.ld.pack::16b` / `tcgen05.st.unpack::16b`; used by UMMA FP16 `D`
      accumulators, occupying 2x as many TMEM columns as `packed`). -/
inductive TmemPacking where
  | packed
  | sparse16b
  deriving Repr, BEq, DecidableEq

/-- Base `tcgen05.ld` / `tcgen05.st` datapath × bitwidth instruction shape. -/
inductive TmemShape where
  | dp16x64b   -- 16 datapaths × 64b  (2 TMEM 32-bit cols per .x1 in packed mode, 4 in sparse16b)
  | dp16x32bx2 -- 16 datapaths × 32b×2 (2 TMEM 32-bit cols per .x1 in packed mode, 4 in sparse16b)
  | dp16x128b  -- 16 datapaths × 128b (4 TMEM 32-bit cols per .x1 in packed mode, 8 in sparse16b)
  | dp16x256b  -- 16 datapaths × 256b (8 TMEM 32-bit cols per .x1 in packed mode, 16 in sparse16b)
  | dp32x32b   -- 32 datapaths × 32b  (1 TMEM 32-bit col  per .x1 in packed mode, 2 in sparse16b)
  deriving Repr, BEq, DecidableEq

/-- Number of TMEM datapath rows spanned by a single warp-level `tcgen05.{ld,st}` shape. -/
def TmemShape.datapathRows : TmemShape → Nat
  | .dp16x64b   => 16
  | .dp16x32bx2 => 16
  | .dp16x128b  => 16
  | .dp16x256b  => 16
  | .dp32x32b   => 32

/-- Exact number of 32-bit TMEM columns spanned by a single `tcgen05.{ld,st}.<shape>.x<mult>`
    instruction, matching CUTLASS `Copy_Traits<SM100_TMEM_LOAD_*>` (`copy_traits_sm100.hpp`). -/
def tmemColsPerInstr (shape : TmemShape) (mult : Nat) (packing : TmemPacking) : Nat :=
  let baseCols := match shape with
    | .dp16x64b   => 2
    | .dp16x32bx2 => 2
    | .dp16x128b  => 4
    | .dp16x256b  => 8
    | .dp32x32b   => 1
  let packFactor := match packing with
    | .packed    => 1
    | .sparse16b => 2
  baseCols * mult * packFactor

/-- Number of 32-bit TMEM columns required to store `tileCols` elements of `elemBytes` bytes
    under `packing`. -/
def tmemColsRequired (elemBytes tileCols : Nat) (packing : TmemPacking) : Nat :=
  match packing with
  | .packed    => tileCols / (4 / elemBytes)
  | .sparse16b => tileCols

/-- Specification of a tiled sequence of `tcgen05.{ld,st}` column operations over a TMEM tile. -/
structure TmemOpSpec where
  shape      : TmemShape
  instrMult  : Nat          -- e.g., 2 for `.x2`, 4 for `.x4`, 8 for `.x8`
  packing    : TmemPacking
  baseCol    : Nat          -- starting TMEM column offset within the allocation
  colStride  : Nat          -- TMEM column increment between loop iterations
  numIters   : Nat          -- number of column loop iterations (`>= 1`)
  deriving Repr, BEq, DecidableEq

/-- Total TMEM column span (exclusive upper bound relative to `baseCol`) touched by `op`. -/
def TmemOpSpec.colSpan (op : TmemOpSpec) : Nat :=
  if op.numIters = 0 then 0
  else (op.numIters - 1) * op.colStride + tmemColsPerInstr op.shape op.instrMult op.packing

/-- Exclusive maximum TMEM column index accessed by `op`. -/
def TmemOpSpec.maxCol (op : TmemOpSpec) : Nat :=
  op.baseCol + op.colSpan

/-- A TMEM operation is strictly in-bounds of both its tile allocation (`allocCols`)
    and Blackwell's 512-column hardware TMEM capacity. -/
def tmemOpInBounds (allocCols : Nat) (op : TmemOpSpec) : Prop :=
  op.numIters ≥ 1 ∧
  op.maxCol ≤ allocCols ∧
  allocCols ≤ SM100_MAX_TMEM_COLS

/-- Producer (`store_async`) and consumer (`load_async`) round-trip consistency specification
    over a Blackwell TMEM allocation of `allocCols` 32-bit columns. -/
structure TmemRoundtripSpec where
  elemBytes : Nat
  tileRows  : Nat
  tileCols  : Nat
  allocCols : Nat
  storeOp   : TmemOpSpec
  loadOp    : TmemOpSpec
  deriving Repr, BEq, DecidableEq

/-- Complete round-trip soundness predicate for a Blackwell TMEM `store_async` -> `load_async` pair:
    1. Packing convention matches (`storeOp.packing = loadOp.packing`) — prevents silent
       odd-element dropping when mixing `.packed` stores with `.pack::16b` loads.
    2. Total accessed TMEM column footprint matches (`storeOp.colSpan = loadOp.colSpan`)
       and covers the required `tmemColsRequired`.
    3. Both store and load stay strictly inside `allocCols ≤ 512` (no adjacent-tile OOB).
    4. Row dimension stays within `SM100_MAX_TMEM_ROWS = 128`. -/
def tmemRoundtripConsistent (rt : TmemRoundtripSpec) : Prop :=
  rt.tileRows ≤ SM100_MAX_TMEM_ROWS ∧
  rt.storeOp.packing = rt.loadOp.packing ∧
  rt.storeOp.colSpan = rt.loadOp.colSpan ∧
  rt.storeOp.colSpan = tmemColsRequired rt.elemBytes rt.tileCols rt.storeOp.packing ∧
  tmemOpInBounds rt.allocCols rt.storeOp ∧
  tmemOpInBounds rt.allocCols rt.loadOp

/-- Fast executable checker corresponding to `tmemRoundtripConsistent`. -/
def checkTmemOpInBounds (allocCols : Nat) (op : TmemOpSpec) : Bool :=
  decide (op.numIters ≥ 1) &&
  decide (op.maxCol ≤ allocCols) &&
  decide (allocCols ≤ SM100_MAX_TMEM_COLS)

def checkTmemRoundtrip (rt : TmemRoundtripSpec) : Bool :=
  decide (rt.tileRows ≤ SM100_MAX_TMEM_ROWS) &&
  decide (rt.storeOp.packing = rt.loadOp.packing) &&
  decide (rt.storeOp.colSpan = rt.loadOp.colSpan) &&
  decide (rt.storeOp.colSpan = tmemColsRequired rt.elemBytes rt.tileCols rt.storeOp.packing) &&
  checkTmemOpInBounds rt.allocCols rt.storeOp &&
  checkTmemOpInBounds rt.allocCols rt.loadOp

theorem checkTmemOpInBounds_sound (allocCols : Nat) (op : TmemOpSpec)
    (h : checkTmemOpInBounds allocCols op = true) :
    tmemOpInBounds allocCols op := by
  unfold checkTmemOpInBounds at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem checkTmemRoundtrip_sound (rt : TmemRoundtripSpec)
    (h : checkTmemRoundtrip rt = true) :
    tmemRoundtripConsistent rt := by
  unfold checkTmemRoundtrip at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2,
         checkTmemOpInBounds_sound rt.allocCols rt.storeOp h.1.2,
         checkTmemOpInBounds_sound rt.allocCols rt.loadOp h.2⟩

/-! ### Universal Symbolic Blackwell TMEM Theorems -/

/-- For any even column count (all 16-bit tiles), `.sparse16b` occupies strictly 2× as many
    32-bit TMEM columns as `.packed`. -/
theorem sparse16b_doubles_tmem_cols (cols : Nat) (hEven : cols % 2 = 0) :
    tmemColsRequired 2 cols .sparse16b = 2 * tmemColsRequired 2 cols .packed := by
  simp only [tmemColsRequired]
  omega

/-- Universal OOB theorem (symbolic over all tile widths `w ≥ 1`):
    If a 16-bit TMEM tile of width `tileCols = 16 * w` is allocated with packed column count
    `allocCols = tmemColsRequired 2 (16 * w) .packed = 8 * w`, then any `.dp16x128b` `.x2`
    `.sparse16b` (`pack::16b`) load looping `w` times with stride 16 accesses `16 * w` columns
    — strictly exceeding `allocCols` by `8 * w` columns (2× out of bounds). -/
theorem packed_alloc_oob_under_sparse16b_load (w : Nat) (hw : 1 ≤ w) :
    let tileCols := 16 * w
    let allocCols := tmemColsRequired 2 tileCols .packed
    let loadOp : TmemOpSpec := {
      shape := .dp16x128b, instrMult := 2, packing := .sparse16b,
      baseCol := 0, colStride := 16, numIters := w
    }
    loadOp.maxCol = 2 * allocCols ∧ ¬ tmemOpInBounds allocCols loadOp := by
  dsimp only
  have hAlloc : tmemColsRequired 2 (16 * w) .packed = 8 * w := by
    simp only [tmemColsRequired]; omega
  have hMax : ({ shape := .dp16x128b, instrMult := 2, packing := .sparse16b,
                 baseCol := 0, colStride := 16, numIters := w } : TmemOpSpec).maxCol = 16 * w := by
    unfold TmemOpSpec.maxCol TmemOpSpec.colSpan tmemColsPerInstr
    have hne : w ≠ 0 := by omega
    simp only [hne, ite_false]
    omega
  constructor
  · omega
  · intro ⟨_, hLe, _⟩
    omega

/-! ### Kernel-Checked Certificates for ThunderKittens PR #228 (`tensor_to_register.cuh`) -/

/-- Upstream `ThunderKittens` before PR #228 (`tt<bf16, 128, 32>`):
    `allocCols = 16`, `store_async` emits packed `16x128b.x4.b32` (1 iter, 16 cols),
    `load_async` emits sparse `16x128b.x2.pack::16b.b32` (2 iters, stride 16 -> 32 cols OOB!). -/
def tkTmemBf16Before : TmemRoundtripSpec := {
  elemBytes := 2, tileRows := 128, tileCols := 32, allocCols := 16,
  storeOp := { shape := .dp16x128b, instrMult := 4, packing := .packed,
               baseCol := 0, colStride := 16, numIters := 1 },
  loadOp  := { shape := .dp16x128b, instrMult := 2, packing := .sparse16b,
               baseCol := 0, colStride := 16, numIters := 2 }
}

/-- Fixed `ThunderKittens` PR #228 (`tt<bf16, 128, 32>` and `tt<half, 128, 32>`):
    `load_async` emits packed `16x128b.x2.b32` (2 iters, stride 8 -> 16 cols, exact match!). -/
def tkTmem16bAfter : TmemRoundtripSpec := {
  elemBytes := 2, tileRows := 128, tileCols := 32, allocCols := 16,
  storeOp := { shape := .dp16x128b, instrMult := 4, packing := .packed,
               baseCol := 0, colStride := 16, numIters := 1 },
  loadOp  := { shape := .dp16x128b, instrMult := 2, packing := .packed,
               baseCol := 0, colStride := 8, numIters := 2 }
}

def tkTmemFp8Spec : TmemRoundtripSpec := {
  elemBytes := 1, tileRows := 128, tileCols := 32, allocCols := 8,
  storeOp := { shape := .dp16x128b, instrMult := 2, packing := .packed,
               baseCol := 0, colStride := 8, numIters := 1 },
  loadOp  := { shape := .dp16x128b, instrMult := 2, packing := .packed,
               baseCol := 0, colStride := 8, numIters := 1 }
}

def tkTmemFp32Spec : TmemRoundtripSpec := {
  elemBytes := 4, tileRows := 128, tileCols := 32, allocCols := 32,
  storeOp := { shape := .dp16x256b, instrMult := 4, packing := .packed,
               baseCol := 0, colStride := 32, numIters := 1 },
  loadOp  := { shape := .dp16x256b, instrMult := 4, packing := .packed,
               baseCol := 0, colStride := 32, numIters := 1 }
}

/-- Kernel-checked refutation of upstream `ThunderKittens` 16-bit TMEM `load_async`:
    fails both packing equality and TMEM column bounds (`32 > 16`). -/
theorem tk_tmem_16b_before_unsound : ¬ tmemRoundtripConsistent tkTmemBf16Before := by
  intro h
  have hPack := h.2.1
  cases hPack

/-- Kernel-checked soundness certificate for ThunderKittens PR #228 (`bf16`/`half` 128×32). -/
theorem tk_tmem_16b_after_sound : tmemRoundtripConsistent tkTmem16bAfter :=
  checkTmemRoundtrip_sound tkTmem16bAfter (by decide)

/-- Kernel-checked soundness certificate for `fp8e4m3`/`fp8e5m2` 128×32 TMEM roundtrip. -/
theorem tk_tmem_fp8_sound : tmemRoundtripConsistent tkTmemFp8Spec :=
  checkTmemRoundtrip_sound tkTmemFp8Spec (by decide)

/-- Kernel-checked soundness certificate for `float`/`int` 128×32 TMEM roundtrip. -/
theorem tk_tmem_fp32_sound : tmemRoundtripConsistent tkTmemFp32Spec :=
  checkTmemRoundtrip_sound tkTmemFp32Spec (by decide)

/-! ### Blackwell SM100 `tcgen05.cp` (SMEM → TMEM Scale-Factor Copies) & 128-Row / `cta_group::2` Ownership -/

/-- Cooperative CTA group mode for Blackwell SM100 `tcgen05.{alloc,cp,mma}`. -/
inductive TmemCtaGroup where
  | ctaGroup1  -- 1-CTA TMEM allocation (128 datapath rows × allocCols)
  | ctaGroup2  -- 2-CTA cluster TMEM allocation (2 × 128 = 256 logical rows across pair)
  deriving Repr, BEq, DecidableEq

/-- `tcgen05.cp` SMEM → TMEM copy shapes (`cute/arch/copy_sm100.hpp`). -/
inductive TmemCpShape where
  | cp128x256b       -- 128 datapaths × 256b (8 TMEM cols, 4096B SMEM)
  | cp128x128b       -- 128 datapaths × 128b (4 TMEM cols, 2048B SMEM)
  | cp4x256b         -- 4 datapaths × 256b   (8 TMEM cols, 128B SMEM)
  | cp32x128bWarpx4  -- 32 datapaths × 128b broadcast ×4 warps (4 TMEM cols, 512B SMEM; MXFP4/NVFP4 SF)
  | cp64x128bWarpx2  -- 64 datapaths × 128b broadcast ×2 warps (4 TMEM cols, 1024B SMEM)
  deriving Repr, BEq, DecidableEq

/-- Number of 32-bit TMEM columns written by a `tcgen05.cp.<shape>` instruction. -/
def TmemCpShape.tmemCols : TmemCpShape → Nat
  | .cp128x256b      => 8
  | .cp128x128b      => 4
  | .cp4x256b        => 8
  | .cp32x128bWarpx4 => 4
  | .cp64x128bWarpx2 => 4

/-- Shared-memory byte footprint read by a single `tcgen05.cp.<shape>` instruction. -/
def TmemCpShape.smemBytes : TmemCpShape → Nat
  | .cp128x256b      => 4096
  | .cp128x128b      => 2048
  | .cp4x256b        => 128
  | .cp32x128bWarpx4 => 512
  | .cp64x128bWarpx2 => 1024

/-- Valid Blackwell `tcgen05.alloc` column count: power of 2 in `[32, 512]`. -/
def validTmemAllocCols (allocCols : Nat) : Bool :=
  allocCols == 32 || allocCols == 64 || allocCols == 128 || allocCols == 256 || allocCols == 512

/-- Decode TMEM datapath row (bits `[31:16]`) and column (bits `[15:0]`) from a 32-bit TMEM address. -/
def tmemAddrRow (taddr : Nat) : Nat := (taddr >>> 16) % 65536
def tmemAddrCol (taddr : Nat) : Nat := taddr % 65536

/-- SM100 4-warp × 32-row TMEM ownership invariant:
    in a 128-row CTA warpgroup, warp `w = warpId % 4` owns strictly rows `[32*w, 32*w + 32)`. -/
def tmemWarpOwnsRowRange (warpId baseRow rowSpan : Nat) : Prop :=
  let w := warpId % 4
  rowSpan ≥ 1 ∧
  32 * w ≤ baseRow ∧
  baseRow + rowSpan ≤ 32 * w + 32

def checkTmemWarpOwnsRowRange (warpId baseRow rowSpan : Nat) : Bool :=
  let w := warpId % 4
  decide (rowSpan ≥ 1) &&
  decide (32 * w ≤ baseRow) &&
  decide (baseRow + rowSpan ≤ 32 * w + 32)

theorem checkTmemWarpOwnsRowRange_sound (warpId baseRow rowSpan : Nat)
    (h : checkTmemWarpOwnsRowRange warpId baseRow rowSpan = true) :
    tmemWarpOwnsRowRange warpId baseRow rowSpan := by
  unfold checkTmemWarpOwnsRowRange at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

/-- Universal disjointness theorem: any two warps with distinct indices `w1 ≠ w2` own
    strictly disjoint 32-row datapath partitions `[32*w, 32*w + 32)`. -/
theorem tmem_warp_row_partitions_disjoint (w1 w2 r : Nat)
    (hne : w1 ≠ w2)
    (h1 : 32 * w1 ≤ r ∧ r < 32 * w1 + 32)
    (h2 : 32 * w2 ≤ r ∧ r < 32 * w2 + 32) : False := by
  omega

/-- Specification of a `tcgen05.cp` SMEM → TMEM transfer (e.g. NVFP4/MXFP8 scale factors). -/
structure TmemCpSpec where
  ctaGroup      : TmemCtaGroup
  shape         : TmemCpShape
  allocCols     : Nat   -- per-CTA allocated TMEM columns (power of 2 in [32, 512])
  dstCol        : Nat   -- destination TMEM column offset
  smemBaseBytes : Nat   -- source SMEM byte offset (must be 16B aligned)
  smemLimitBytes : Nat  -- allocated SMEM buffer size in bytes
  deriving Repr, BEq, DecidableEq

/-- Complete soundness invariant for `tcgen05.cp`:
    1. Valid power-of-2 per-CTA TMEM allocation in `[32, 512]`.
    2. Destination TMEM columns `[dstCol, dstCol + shape.tmemCols)` fit within `allocCols`.
    3. Source SMEM base is 16-byte aligned and `[smemBaseBytes, smemBaseBytes + shape.smemBytes)`
       fits within `smemLimitBytes`. -/
def tmemCpValid (spec : TmemCpSpec) : Prop :=
  validTmemAllocCols spec.allocCols = true ∧
  spec.dstCol + spec.shape.tmemCols ≤ spec.allocCols ∧
  spec.smemBaseBytes % 16 = 0 ∧
  spec.smemBaseBytes + spec.shape.smemBytes ≤ spec.smemLimitBytes

def checkTmemCpValid (spec : TmemCpSpec) : Bool :=
  validTmemAllocCols spec.allocCols &&
  decide (spec.dstCol + spec.shape.tmemCols ≤ spec.allocCols) &&
  decide (spec.smemBaseBytes % 16 = 0) &&
  decide (spec.smemBaseBytes + spec.shape.smemBytes ≤ spec.smemLimitBytes)

theorem checkTmemCpValid_sound (spec : TmemCpSpec)
    (h : checkTmemCpValid spec = true) :
    tmemCpValid spec := by
  unfold checkTmemCpValid at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

/-- Kernel-checked `tcgen05.cp.cta_group::2.32x128b.warpx4` (block-scaled FP4/FP8 SF copy)
    and `dp16x64b` / `dp16x32bx2` column-span verification theorems. -/
theorem sm100_tmem_cp_and_shapes_verified :
    tmemColsPerInstr .dp16x64b 4 .packed = 8 ∧
    tmemColsPerInstr .dp16x64b 4 .sparse16b = 16 ∧
    tmemColsPerInstr .dp16x32bx2 4 .packed = 8 ∧
    tmemColsPerInstr .dp16x32bx2 4 .sparse16b = 16 ∧
    checkTmemCpValid {
      ctaGroup := .ctaGroup2, shape := .cp32x128bWarpx4,
      allocCols := 256, dstCol := 252, smemBaseBytes := 1024, smemLimitBytes := 2048
    } = true ∧
    checkTmemCpValid {
      ctaGroup := .ctaGroup2, shape := .cp32x128bWarpx4,
      allocCols := 256, dstCol := 254, smemBaseBytes := 1024, smemLimitBytes := 2048
    } = false ∧
    checkTmemWarpOwnsRowRange 1 32 16 = true ∧
    checkTmemWarpOwnsRowRange 1 64 16 = false := by
  decide

end TileCert.Hardware
