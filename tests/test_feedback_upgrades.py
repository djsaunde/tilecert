"""Regression tests for cold-start audit feedback upgrades:

1. Honest [UNVERIFIED] / [PARTIAL] verdicts & sites=sliced/total headlines
2. `audit-triton` auditing lowered `.amdgcn`/`.ptx` alongside `.ttgir` (with dedup)
3. Inline DWARF callsite attribution (`@[ ... ]` in AMDGPU & `inlined_at` in PTX)
4. 16-bit signed PTX arithmetic (`cvt.s16.s8`, `shr.s16`, `mul.wide.s16`, vector `mov`, `shf`)
5. `audit-triton --offline` GPU-less compilation helpers & `tt.divisibility=16` hints
6. Triton/Gluon fix vocabulary (`SwizzledSharedLayout`, `AMDRotatingSharedLayout`, `PaddedSharedLayout`)
   including 3D pipelined `#ttg.padded_shared` memdescs
7. Grouped duplicate `FIX` / `CONFLICT` lines in CLI summaries
8. Relocated `python/tilecert/` package (no case-insensitive collision with `TileCert/`)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import tilecert
from tilecert.cli import (
    _collect_triton_artifacts,
    _default_divisible_indices,
    _parse_triton_kv,
    _resolve_triton_target_spec,
    cmd_audit,
    cmd_audit_triton,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"


def _run_lean(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(LEAN_CLI), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def test_package_relocated_under_python_no_case_collision():
    pkg_file = Path(tilecert.__file__).resolve()
    assert pkg_file.parent.parent.name == "python", f"Expected python/tilecert, got {pkg_file}"
    assert not (REPO_ROOT / "tilecert").exists(), "Top-level tilecert/ must not collide with TileCert/"
    assert (REPO_ROOT / "TileCert").is_dir()
    action_text = (REPO_ROOT / "action.yml").read_text(encoding="utf-8")
    assert "${TILECERT_ACTION_PATH}/python" in action_text


def test_honest_unverified_and_partial_verdicts(tmp_path: Path, capsys):
    # 0/2 sliced sites: opaque global load drives SMEM address
    unverified_ptx = tmp_path / "unverified.ptx"
    unverified_ptx.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry opaque_smem(.param .u64 p_idx) {
    .shared .align 128 .b8 buf[4096];
    .reg .u64 %rd<4>;
    .reg .u32 %r<4>;
    ld.param.u64 %rd1, [p_idx];
    ld.global.u32 %r1, [%rd1];
    mov.u32 %r2, buf;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r1;
    ld.shared.u32 %r0, [%r3+4];
    ret;
}
""",
        encoding="utf-8",
    )
    res_lean = _run_lean("audit-ptx", str(unverified_ptx), "--arch", "sm_90a")
    assert res_lean.returncode == 0
    assert "[UNVERIFIED]" in res_lean.stdout
    assert "[PASS]" not in res_lean.stdout
    assert "sites=0/2" in res_lean.stdout

    rc = cmd_audit([str(unverified_ptx), "--arch", "sm_90a"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[UNVERIFIED]" in out
    assert "sites=0/2" in out

    # 1/2 sliced sites -> PARTIAL
    partial_ptx = tmp_path / "partial.ptx"
    partial_ptx.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry partial_smem(.param .u64 p_idx) {
    .shared .align 128 .b8 buf[4096];
    .reg .u64 %rd<4>;
    .reg .u32 %r<6>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, buf;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r0;
    ld.param.u64 %rd1, [p_idx];
    ld.global.u32 %r4, [%rd1];
    add.u32 %r5, %r2, %r4;
    st.shared.u32 [%r5], %r0;
    ret;
}
""",
        encoding="utf-8",
    )
    res_part = _run_lean("audit-ptx", str(partial_ptx), "--arch", "sm_90a")
    assert res_part.returncode == 0
    assert "[PARTIAL]" in res_part.stdout
    assert "sites=1/2" in res_part.stdout


def test_amdgpu_inline_callsite_attribution(tmp_path: Path):
    # Matches real Triton 3.9.0 / LLVM AMDGPU basename-only nested `@[ ... ]` format
    asm_file = tmp_path / "gather_tl_sum.amdgcn"
    asm_file.write_text(
        """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.file\t1 "/workspace/kernels" "kimi_sparse_mla_gluon.py"
\t.file\t2 "/opt/venv/lib/python3.12/site-packages/triton/language" "standard.py"
\t.globl\tgather_sum_kernel
\t.type\tgather_sum_kernel,@function
gather_sum_kernel:
\t.loc\t2 287 12 ; standard.py:287:12 @[ standard.py:314:12 @[ kimi_sparse_mla_gluon.py:446:22 ] ]
\tv_lshlrev_b32_e32 v1, 7, v0
\tds_write_b32 v1, v2
\ts_barrier
\tds_read_b32 v3, v1
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: gather_sum_kernel
    .group_segment_fixed_size: 8192
...
.end_amdgpu_metadata
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-amdgpu", str(asm_file), "--arch", "gfx950", "--json")
    assert res.returncode in (0, 1), res.stderr
    data = json.loads(res.stdout)
    sites = data["kernels"][0]["lds_site_reports"]
    assert len(sites) >= 2
    for s in sites:
        assert s["source_file"] == "/workspace/kernels/kimi_sparse_mla_gluon.py"
        assert s["source_line"] == 446


def test_ptx_inlined_at_user_callsite_attribution(tmp_path: Path):
    ptx_file = tmp_path / "inlined_kernel.ptx"
    ptx_file.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.file 1 "/opt/venv/lib/python3.12/site-packages/triton/language/standard.py"
.file 2 "/workspace/kernels/my_attention.py"
.visible .entry attn_reduce() {
    .shared .align 128 .b8 smem[8192];
    .reg .u32 %r<4>;
    .loc 1 293 12, function_name $L__info_string0, inlined_at 2 446 22
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    st.shared.u32 [%r3], %r0;
    ret;
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    sites = data["kernels"][0]["smem_site_reports"]
    assert len(sites) == 1
    assert sites[0]["source_file"] == "/workspace/kernels/my_attention.py"
    assert sites[0]["source_line"] == 446


def test_ptx_16bit_signed_ops_and_vector_mov_for_hopper_stmatrix(tmp_path: Path):
    # Models CuTeDSL Hopper stmatrix address arithmetic:
    #   %r0 = %tid.x (0..31)
    #   %r1 = %r0 - 16 (-16..15, tests signed 8->16 sign extension & shr.s16!)
    #   cvt.s16.s8 %rs1, %r1 -> -16..15 in s16
    #   shr.s16 %rs2, %rs1, 2 -> -4..3 in s16 (signed arithmetic right shift!)
    #   add.s16 %rs3, %rs2, 4 -> 0..7 in s16
    #   mul.wide.s16 %r2, %rs3, 16 -> 0, 16, ..., 112 (stride 16B per 4 lanes)
    #   and.b32 %r3, %r0, 3 -> 0..3
    #   shl.b32 %r4, %r3, 7 -> 0, 128, 256, 384 (distinct rows)
    #   add.u32 %r5, %r2, %r4 -> conflict-free stmatrix.x4 address
    # Also exercises vector unpack `mov.b32 {%rs10, %rs11}, %r6`.
    ptx_file = tmp_path / "hopper_stmatrix_s16.ptx"
    ptx_file.write_text(
        """\
.version 8.5
.target sm_90a
.address_size 64
.visible .entry cutedsl_stmatrix_s16() {
    .shared .align 128 .b8 smem[512];
    .reg .b16 %rs<16>;
    .reg .b32 %r<16>;
    mov.u32 %r0, %tid.x;
    sub.s32 %r1, %r0, 16;
    cvt.s16.s8 %rs1, %r1;
    shr.s16 %rs2, %rs1, 2;
    add.s16 %rs3, %rs2, 4;
    mov.b16 %rs4, 16;
    mul.wide.s16 %r2, %rs3, %rs4;
    and.b32 %r3, %r0, 3;
    shl.b32 %r4, %r3, 7;
    add.u32 %r5, %r2, %r4;
    mov.u32 %r6, smem;
    add.u32 %r7, %r6, %r5;
    stmatrix.sync.aligned.x4.m8n8.shared.b16 [%r7], {%r0, %r0, %r0, %r0};
    shl.b32 %r8, %r0, 16;
    or.b32 %r9, %r8, %r0;
    mov.b32 {%rs10, %rs11}, %r9;
    cvt.u32.u16 %r10, %rs11;
    shl.b32 %r11, %r10, 2;
    add.u32 %r12, %r6, %r11;
    st.shared.u32 [%r12], %r0;
    shf.r.clamp.b32 %r13, %r9, 0, 16;
    shl.b32 %r14, %r13, 2;
    add.u32 %r15, %r6, %r14;
    ld.shared.u32 %r0, [%r15];
    ret;
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["smem_sites_total"] == 3
    assert k["smem_sites_sliced"] == 3, f"Expected 3/3 sliced sites, got {k}"
    s0 = k["smem_site_reports"][0]
    assert s0["opcode"].startswith("stmatrix")
    # Exact signed 16-bit arithmetic puts all 32 lanes in [0, 496] (+16B <= 512B);
    # unsigned 32-bit shift/multiply would blow past smem[512] and fail bounds_ok!
    assert s0["bounds_ok"] is True
    assert s0["lean_verified"] is True
    s1 = k["smem_site_reports"][1]
    assert s1["bounds_ok"] is True
    assert s1["bank_conflict_free"] is True
    s2 = k["smem_site_reports"][2]
    assert s2["bounds_ok"] is True
    assert s2["bank_conflict_free"] is True


def test_ttgir_gluon_fix_vocabulary_and_padded_shared_3d(tmp_path: Path):
    # 3D pipelined #ttg.padded_shared with conflict (pad=4 elems = 8B causes 2-way conflict on 64-col bf16!)
    ttgir_padded = tmp_path / "dq_padded.ttgir"
    ttgir_padded.write_text(
        """\
#pad = #ttg.padded_shared<[64:+4] {order = [1, 0], shape = [64, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90"} {
  tt.func public @dq_kernel() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<2x64x64xbf16, #pad, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_pad = _run_lean("audit-ttgir", str(ttgir_padded), "--suggest-fix")
    assert res_pad.returncode == 0, res_pad.stderr
    assert "PaddedSharedLayout(interval_padding_pairs=" in res_pad.stdout

    # Conflicting swizzled_shared on AMD gfx950 -> AMDRotatingSharedLayout fix
    ttgir_amd = tmp_path / "amd_swiz.ttgir"
    ttgir_amd.write_text(
        """\
#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @amd_gemm() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_amd = _run_lean("audit-ttgir", str(ttgir_amd), "--suggest-fix")
    assert res_amd.returncode == 0, res_amd.stderr
    assert "AMDRotatingSharedLayout(" in res_amd.stdout

    # Conflicting swizzled_shared on NVIDIA sm_90a -> SwizzledSharedLayout fix
    ttgir_nv = tmp_path / "nv_swiz.ttgir"
    ttgir_nv.write_text(
        """\
#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:90"} {
  tt.func public @nv_gemm() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res_nv = _run_lean("audit-ttgir", str(ttgir_nv), "--suggest-fix", "--json")
    assert res_nv.returncode == 0, res_nv.stderr
    j = json.loads(res_nv.stdout)
    assert j.get("suggested_fixes"), f"Expected suggested_fixes in TTGIR JSON, got {j}"
    assert "SwizzledSharedLayout(" in j["suggested_fixes"][0]["fix"]


def test_grouped_duplicate_fix_lines(tmp_path: Path, capsys):
    # 8 identical conflicting st.shared.u32 sites attributed to the same source line
    stores = "\n".join(f"    st.shared.u32 [%r3+{i * 128}], %r0;" for i in range(8))
    ptx_file = tmp_path / "noisy_dq.ptx"
    ptx_file.write_text(
        f"""\
.version 8.5
.target sm_90a
.address_size 64
.file 1 "/workspace/dq_kernel.cu"
.visible .entry noisy_dq() {{
    .shared .align 128 .b8 smem[8192];
    .reg .u32 %r<4>;
    .loc 1 88 4
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
{stores}
    ret;
}}
""",
        encoding="utf-8",
    )
    res_lean = _run_lean("audit-ptx", str(ptx_file), "--arch", "sm_90a", "--suggest-fix")
    assert res_lean.returncode == 0
    fix_lines = [ln for ln in res_lean.stdout.splitlines() if ln.strip().startswith("FIX ")]
    assert len(fix_lines) == 1, f"Expected 1 grouped FIX line, got {fix_lines}"
    assert "(x8 sites" in fix_lines[0]

    # Python CLI should also group into 1 CONFLICT line while JSON retains all 8 sites
    json_out = tmp_path / "noisy.json"
    rc = cmd_audit([str(ptx_file), "--arch", "sm_90a", "--json", str(json_out)])
    assert rc == 0
    py_out = capsys.readouterr().out
    conf_lines = [ln for ln in py_out.splitlines() if ln.strip().startswith("CONFLICT")]
    assert len(conf_lines) == 1, f"Expected 1 grouped CONFLICT line, got {conf_lines}"
    assert "(x8 sites" in conf_lines[0]
    jdata = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(jdata["files"][0]["kernels"][0]["smem_site_reports"]) == 8


def test_audit_triton_picks_up_lowered_amdgcn_and_deduplicates(tmp_path: Path, capsys):
    # Clean .ttgir (no explicit shared_allocs) + lowered .amdgcn with 32-way conflict
    ttgir_src = """\
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @gather_kernel() {
    tt.return
  }
}
"""
    amdgcn_src = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.file\t1 "/workspace/kimi_sparse_mla_gluon.py"
\t.globl\tgather_kernel
\t.type\tgather_kernel,@function
gather_kernel:
\t.loc\t1 446 22
\tv_lshlrev_b32_e32 v1, 7, v0
\tds_write_b32 v1, v2
\ts_barrier
\tds_read_b32 v3, v1
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: gather_kernel
    .group_segment_fixed_size: 8192
...
.end_amdgpu_metadata
"""
    for sub in ("cache", "dump"):
        d = tmp_path / sub
        d.mkdir()
        (d / "gather_kernel.ttgir").write_text(ttgir_src, encoding="utf-8")
        (d / "gather_kernel.amdgcn").write_text(amdgcn_src, encoding="utf-8")

    arts = _collect_triton_artifacts(str(tmp_path))
    assert len(arts) == 2, f"Expected deduplicated (.ttgir, .amdgcn), got {arts}"
    assert arts[0].endswith(".ttgir")
    assert arts[1].endswith(".amdgcn")

    rc = cmd_audit_triton(["--dir", str(tmp_path), "--arch", "gfx950", "--fail-on-conflict"])
    assert rc == 1, "audit-triton must catch the lowered .amdgcn conflict even when .ttgir passes"
    out = capsys.readouterr().out
    assert "gather_kernel.ttgir" in out
    assert "gather_kernel.amdgcn" in out
    assert "[FAIL]" in out or "[WARN]" in out


def test_audit_triton_offline_helpers_and_divisibility_hints():
    sig = _parse_triton_kv(["x_ptr=*bf16,out_ptr=*bf16,stride_x=i32,N=i32"], parse_literals=False)
    assert sig == {"x_ptr": "*bf16", "out_ptr": "*bf16", "stride_x": "i32", "N": "i32"}

    cexpr = _parse_triton_kv(["BLOCK_M=64,IS_CAUSAL=True"], parse_literals=True)
    assert cexpr == {"BLOCK_M": 64, "IS_CAUSAL": True}

    assert _resolve_triton_target_spec("sm_90a") == ("cuda", 90, 32)
    assert _resolve_triton_target_spec("sm_100a") == ("cuda", 100, 32)
    assert _resolve_triton_target_spec("gfx942") == ("hip", "gfx942", 64)
    assert _resolve_triton_target_spec("gfx950") == ("hip", "gfx950", 64)

    div16 = _default_divisible_indices(["x_ptr", "out_ptr", "stride_x", "N", "BLOCK_M"], sig)
    # Pointers + stride_x automatically get tt.divisibility=16 hints; N and constexpr BLOCK_M do not
    assert div16 == (0, 1, 2)

    # CLI validation when --offline is missing --file/--kernel
    rc = cmd_audit_triton(["--offline"])
    assert rc == 2


def test_audit_triton_offline_missing_triton_clean_error(tmp_path: Path, capsys):
    # Verify `--offline` reports a clear error (exit 2) when source file is missing
    rc = cmd_audit_triton([
        "--offline",
        "--file", str(tmp_path / "does_not_exist.py"),
        "--kernel", "foo",
        "--sig", "x_ptr=*fp32",
    ])
    assert rc == 2
    err = capsys.readouterr().err
    assert "offline Triton compilation failed" in err or sys.modules.get("triton") is None


def test_mi355x_arch_alias_and_cdna4_permlane_swap(tmp_path: Path):
    # Exercises CDNA4 (gfx950 / MI355X) `v_permlane16_swap_b32` and `v_permlane32_swap_b32`:
    #   v1 = v0 * 4          (lane * 4: 0, 4, ..., 252)
    #   v2 = (v0 ^ 16) * 4   (swapped 16-lane halves)
    #   v_permlane16_swap_b32 v1, v2:
    #     lanes 0..15,32..47 keep v1 = lane*4; lanes 16..31,48..63 take v2[lane-16] = lane*4!
    #     -> v1 is STILL bijective lane*4 (0-conflict b32)!
    #   v3 = v0 * 4
    #   v4 = (v0 ^ 32) * 4
    #   v_permlane32_swap_b32 v3, v4:
    #     lanes 0..31 keep v3 = lane*4; lanes 32..63 take v4[lane-32] = lane*4!
    #     -> v3 is STILL bijective lane*4 (0-conflict b32)!
    asm_file = tmp_path / "mi355x_permlane_swap.amdgcn"
    asm_file.write_text(
        """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tmi355x_swap_kernel
\t.type\tmi355x_swap_kernel,@function
mi355x_swap_kernel:
\tv_lshlrev_b32_e32 v1, 2, v0
\tv_xor_b32_e32 v2, 16, v0
\tv_lshlrev_b32_e32 v2, 2, v2
\tv_permlane16_swap_b32 v1, v2
\tds_write_b32 v1, v0
\tv_lshlrev_b32_e32 v3, 2, v0
\tv_xor_b32_e32 v4, 32, v0
\tv_lshlrev_b32_e32 v4, 2, v4
\tv_permlane32_swap_b32 v3, v4
\ts_barrier
\tds_read_b32 v5, v3
\ts_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .name: mi355x_swap_kernel
    .group_segment_fixed_size: 4096
...
.end_amdgpu_metadata
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-amdgpu", str(asm_file), "--arch", "mi355x", "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["arch"] == "cdna4"
    assert k["lds_sites_total"] == 2
    assert k["lds_sites_sliced"] == 2
    assert k["lds_sites_bank_conflicts"] == 0
    assert k["lds_sites_verified_bcf"] == 2


def test_ttgir_padded_shared_alloc_bytes_matches_triton39(tmp_path: Path):
    """Regression test matching upstream Triton 3.9.0 `allocateSharedMemory` byte sizes for
    2D and 3D pipelined `#ttg.padded_shared` buffers."""
    ttgir_file = tmp_path / "padded_alloc.ttgir"
    ttgir_file.write_text(
        """\
#pad2d = #ttg.padded_shared<[32:+4] {order = [1, 0], shape = [16, 64]}>
#pad3d = #ttg.padded_shared<[64:+8] {order = [1, 0], shape = [16, 64]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @padded_2d() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<16x64xf16, #pad2d, #smem, mutable>
    tt.return
  }
  tt.func public @padded_3d() {
    %1 = ttg.local_alloc : () -> !ttg.memdesc<3x16x64xf16, #pad3d, #smem, mutable>
    tt.return
  }
}
""",
        encoding="utf-8",
    )
    res = _run_lean("audit-ttgir", str(ttgir_file), "--json")
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    allocs = data["shared_allocs"]
    assert len(allocs) == 2
    assert allocs[0]["total_bytes"] == 2296
    assert allocs[1]["total_bytes"] == 6896
    assert data["total_smem_bytes"] == 6896


def test_oracle_triton_cpp_script():
    """Run real upstream Triton C++ differential oracle when Triton toolkit is present."""
    triton_py = Path.home() / ".local" / "share" / "tilecert-toolkits" / "pygpu-venv" / "bin" / "python"
    if not triton_py.is_file():
        pytest.skip("Triton toolkit venv not installed")
    res = subprocess.run(
        [str(triton_py), str(REPO_ROOT / "scripts" / "oracle_triton_cpp.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PASS:" in res.stdout
