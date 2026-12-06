#!/usr/bin/env python3
"""
Tests for AMD CDNA3 (gfx942) / CDNA4 (gfx950) stack (#8-#10):
  - AmdLdsModel (Lean 4) & tilecert_amdgpu.py bit-exact parity
  - GF(2) LinearLayout & Triton AMDRotatingShared oracle parity
  - AMDGPU `.s` / `llvm-objdump` `.hsaco` auditing, LDS conflicts, load vs store,
    alignment traps, CDNA3 vs CDNA4 LDS capacity, global 64B coalescing, and SARIF 2.1.0
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEAN_ORACLE = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-oracle")
TILECERT_CMD = [sys.executable, "-m", "tilecert.cli"]

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tilecert.amdgpu import (  # noqa: E402
    amd_distinct_cache_lines_64,
    audit_amdgpu_module,
    check_amd_lds_bank_conflicts,
    check_amd_lds_store_collisions,
)


def test_python_lean_amd_lds_parity():
    assert os.path.isfile(LEAN_ORACLE), "Run `LEAN_NUM_THREADS=2 lake build` first"
    load_cases = [
        ("cdna3", "b32", [i * 4 for i in range(64)]),
        ("cdna4", "b32", [i * 4 for i in range(64)]),
        ("cdna3", "b128", [(i % 8) * 128 + (i // 8) * 16 for i in range(64)]),
        ("cdna4", "b128", [(i % 16) * 256 + (i // 16) * 16 for i in range(64)]),
        ("cdna3", "b32", [0] * 64),   # load broadcast = 1-way
        ("cdna4", "b64", [(i % 32) * 8 + (i // 32) * 256 for i in range(64)]),
    ]
    reqs = "\n".join(
        f"amd_lds\t{arch}\t{width}\t" + ",".join(str(a) for a in addrs)
        for arch, width, addrs in load_cases
    ) + "\n"
    r = subprocess.run([LEAN_ORACLE, "batch"], input=reqs, text=True, capture_output=True, check=True)
    lines = r.stdout.strip().splitlines()
    assert len(lines) == len(load_cases)
    for (arch, width, addrs), ln in zip(load_cases, lines):
        py_mw, py_ex, py_wit = check_amd_lds_bank_conflicts(arch, width, addrs, is_store=False)
        bcf, mw, ex = [int(x) for x in ln.split(",")]
        assert (py_mw == 1 and py_wit is None) == (bcf == 1)
        assert py_mw == mw
        assert py_ex == ex

    # Verify MI300X silicon-validated store semantics:
    #   1) Same-dword stores coalesce in 1 cycle (SQ_LDS_BANK_CONFLICT = 0, max_way = 1)
    #   2) Distinct-dword same-bank stores conflict (l*128 on CDNA3 -> 32-way, 62 excess cycles)
    #   3) Write-write collisions (same 32-bit dword) are tracked separately by check_amd_lds_store_collisions
    mw_s1, ex_s1, wit_s1 = check_amd_lds_bank_conflicts("cdna3", "b32", [0] * 64, is_store=True)
    assert mw_s1 == 1 and ex_s1 == 0 and wit_s1 is None
    mw_s2, ex_s2, wit_s2 = check_amd_lds_bank_conflicts("cdna4", "b8", list(range(64)), is_store=True)
    assert mw_s2 == 1 and ex_s2 == 0 and wit_s2 is None
    mw_s3, ex_s3, wit_s3 = check_amd_lds_bank_conflicts("cdna3", "b32", [l * 128 for l in range(64)], is_store=True)
    assert mw_s3 == 32 and ex_s3 == 62 and wit_s3 is not None

    # Verify separate intra-wavefront write-write collision detector + Lean oracle parity
    cf1, maxw1, colw1, cwit1 = check_amd_lds_store_collisions("b32", [0] * 64)
    assert cf1 is False and maxw1 == 64 and colw1 == 1 and cwit1 == (0, 1, 0)
    cf2, maxw2, colw2, cwit2 = check_amd_lds_store_collisions("b8", list(range(64)))
    assert cf2 is False and maxw2 == 4 and colw2 == 16 and cwit2 == (0, 1, 0)
    cf3, maxw3, colw3, cwit3 = check_amd_lds_store_collisions("b32", [l * 128 for l in range(64)])
    assert cf3 is True and maxw3 == 1 and colw3 == 0 and cwit3 is None

    full64 = (1 << 64) - 1
    st_reqs = "\n".join([
        f"amd_lds_masked\tcdna3\tb32\tstore\t{full64}\t" + ",".join(["0"] * 64),
        f"amd_lds_masked\tcdna3\tb32\tstore\t{full64}\t" + ",".join(str(l * 128) for l in range(64)),
        f"amd_lds_write_collision\tb32\t{full64}\t" + ",".join(["0"] * 64),
        f"amd_lds_write_collision\tb8\t{full64}\t" + ",".join(str(l) for l in range(64)),
        f"amd_lds_write_collision\tb32\t{full64}\t" + ",".join(str(l * 128) for l in range(64)),
    ]) + "\n"
    rs = subprocess.run([LEAN_ORACLE, "batch"], input=st_reqs, text=True, capture_output=True, check=True)
    assert rs.stdout.strip().splitlines() == [
        "1,1,0",
        "0,32,62",
        "0,64,1",
        "0,4,16",
        "1,1,0",
    ]

    # Verify 64B global coalescing parity with Lean oracle
    coal_cases = [
        (4, [i * 4 for i in range(64)]),
        (16, [i * 16 for i in range(64)]),
        (4, [i * 64 for i in range(64)]),
    ]
    c_reqs = "\n".join(
        f"amd_coalesce\t{eb}\t" + ",".join(str(a) for a in addrs)
        for eb, addrs in coal_cases
    ) + "\n"
    rc = subprocess.run([LEAN_ORACLE, "batch"], input=c_reqs, text=True, capture_output=True, check=True)
    for (eb, addrs), ln in zip(coal_cases, rc.stdout.strip().splitlines()):
        assert amd_distinct_cache_lines_64(addrs, eb) == int(ln)


def test_amdgpu_swizzled_b128_and_conflict_detection():
    asm = r"""
    .amdgcn_target "amdgcn-amd-amdhsa--gfx942"
    .text
    .globl swizzled_b128_ok
    .type swizzled_b128_ok,@function
swizzled_b128_ok:
    v_mbcnt_lo_u32_b32 v1, -1, 0
    v_mbcnt_hi_u32_b32 v1, -1, v1
    ; lane in v1 (0..63), row = lane & 7, col_vec = lane >> 3
    ; swizzled byte addr = row * 128 + ((col_vec ^ row) * 16)
    v_and_b32_e32 v2, 7, v1
    v_lshrrev_b32_e32 v3, 3, v1
    v_xor_b32_e32 v4, v3, v2
    v_lshlrev_b32_e32 v5, 4, v4
    v_lshl_add_u32 v6, v2, 7, v5
    ds_read_b128 v[8:11], v6
    v_mfma_f32_16x16x16_bf16 a[0:3], v[8:9], v[10:11], a[0:3]
    s_endpgm
.Lfunc_end0:

    .globl unswizzled_b128_conflict
    .type unswizzled_b128_conflict,@function
unswizzled_b128_conflict:
    ; lane in v0: row = lane & 7, col = 0 -> addr = row * 128 -> 8-way conflict on cdna3!
    v_and_b32_e32 v2, 7, v0
    v_lshlrev_b32_e32 v3, 7, v2
    ds_read_b128 v[4:7], v3
    s_endpgm
.Lfunc_end1:

    .amdhsa_kernel swizzled_b128_ok
        .amdhsa_group_segment_fixed_size 16384
        .amdhsa_private_segment_fixed_size 0
        .amdhsa_next_free_vgpr 16
        .amdhsa_next_free_sgpr 8
    .end_amdhsa_kernel
    .amdhsa_kernel unswizzled_b128_conflict
        .amdhsa_group_segment_fixed_size 16384
        .amdhsa_private_segment_fixed_size 0
    .end_amdhsa_kernel
"""
    audits = audit_amdgpu_module(asm, use_lean=True, lean_oracle_path=LEAN_ORACLE)
    assert len(audits) == 2

    ok_k, bad_k = audits[0], audits[1]
    assert ok_k.name == "swizzled_b128_ok"
    assert ok_k.arch == "cdna3"
    assert ok_k.ok, f"Expected clean swizzled kernel, got errors: {ok_k.errors}"
    assert ok_k.lds_sites_verified_bcf == 1
    assert ok_k.lds_site_reports[0].lean_verified is True
    assert ok_k.mfma_ops == 1

    assert bad_k.name == "unswizzled_b128_conflict"
    assert not bad_k.ok
    assert bad_k.lds_sites_bank_conflicts == 1
    assert bad_k.lds_site_reports[0].max_way == 8
    assert bad_k.lds_site_reports[0].lean_verified is True


def test_amdgpu_cdna3_vs_cdna4_lds_capacity_and_store_and_alignment():
    asm = r"""
    .text
    .globl big_lds_and_store_and_align
    .type big_lds_and_store_and_align,@function
big_lds_and_store_and_align:
    ; Broadcast read at addr 0 -> conflict-free load
    v_mov_b32_e32 v2, 0
    ds_read_b32 v3, v2
    ; Same-dword store at addr 0 -> coalesces in 1 cycle on CDNA3/CDNA4 silicon (0 bank conflicts!)
    ds_write_b32 v2, v3
    ; Distinct-dword same-bank store at addr = lane * 256 -> 32-way (CDNA3) / 64-way (CDNA4) store bank conflict!
    v_lshlrev_b32_e32 v10, 8, v0
    ds_write_b32 v10, v3
    ; Misaligned b128 read at addr = lane * 16 + 4 -> alignment trap!
    v_lshlrev_b32_e32 v4, 4, v0
    ds_read_b128 v[8:11], v4 offset:4
    ; CDNA4 transpose read + direct-to-LDS copy + global strided load
    v_lshlrev_b32_e32 v5, 3, v0
    ds_read_tr16_b64 v[12:13], v5
    buffer_load_dwordx4 v0, s[0:3], 0 offen lds
    v_lshlrev_b32_e32 v6, 6, v0
    global_load_dword v7, v6, s[0:1]
    s_endpgm
.Lfunc_end0:
    .amdhsa_kernel big_lds_and_store_and_align
        .amdhsa_group_segment_fixed_size 98304
        .amdhsa_private_segment_fixed_size 64
    .end_amdhsa_kernel
"""
    a_cdna3 = audit_amdgpu_module(asm, arch="gfx942")[0]
    a_cdna4 = audit_amdgpu_module(asm, arch="gfx950")[0]

    # 96 KiB LDS exceeds CDNA3 64 KiB, fits in CDNA4 160 KiB
    assert any("exceeds cdna3 CU limit" in e for e in a_cdna3.errors)
    assert not any("exceeds cdna4 CU limit" in e for e in a_cdna4.errors)

    # Load broadcast passes, same-dword store coalesces, distinct-dword same-bank store fails, misaligned b128 fails
    # Silicon-validated on MI350X (gfx950): b32 runs as 2 half-wavefronts (32 lanes each) on 32 banks -> 32-way (62 excess cycles)
    assert a_cdna4.lds_site_reports[0].bank_conflict_free is True
    assert a_cdna4.lds_site_reports[1].bank_conflict_free is True
    assert a_cdna4.lds_site_reports[1].is_store is True
    assert a_cdna4.lds_site_reports[2].bank_conflict_free is False
    assert a_cdna4.lds_site_reports[2].is_store is True
    assert a_cdna4.lds_site_reports[2].max_way == 32
    assert a_cdna4.lds_site_reports[2].excess_wavefronts == 62
    assert a_cdna3.lds_site_reports[2].max_way == 32
    assert a_cdna4.lds_site_reports[3].aligned is False
    assert a_cdna4.ds_transpose_ops == 1
    assert a_cdna4.buffer_lds_ops == 1

    # Scratch spill + uncoalesced global load warnings (64B lines on CDNA3 -> 64, 128B lines on CDNA4 -> 32)
    assert any("private scratch" in w for w in a_cdna4.warnings)
    assert any("Uncoalesced global access" in w for w in a_cdna4.warnings)
    assert a_cdna3.global_site_reports[0].distinct_cache_lines_64 == 64
    assert a_cdna4.global_site_reports[0].distinct_cache_lines_64 == 32


def test_tilecert_cli_amdgpu_hsaco_and_sarif(tmp_path):
    # Create a deterministic fake llvm-objdump script that returns AMDGPU disassembly
    fake_objdump = tmp_path / "fake-llvm-objdump"
    fake_objdump.write_text(
        """#!/usr/bin/env bash
cat <<'DISASM'
test.hsaco: file format elf64-amdgpu

Disassembly of section .text:

0000000000001000 <cdna4_clean_gemm>:
    v_lshlrev_b32_e32 v1, 2, v0             // 000000001000: 34020082
    ds_read_b32 v2, v1                      // 000000001004: D8D80000 02000001
    v_lshlrev_b32_e32 v3, 4, v0             // 00000000100C: 34060084
    global_load_dwordx4 v[4:7], v3, s[0:1]  // 000000001010: DC748000 047F0003
    s_endpgm                                // 000000001018: BF810000

0000000000001100 <cdna4_conflict_gemm>:
    v_and_b32_e32 v1, 15, v0                // 000000001100: 2602008F
    v_lshlrev_b32_e32 v2, 8, v1             // 000000001104: 34040288
    ds_read_b128 v[4:7], v2                 // 000000001108: D9FE0000 04000002
    s_endpgm                                // 000000001110: BF810000
DISASM
"""
    )
    fake_objdump.chmod(fake_objdump.stat().st_mode | stat.S_IEXEC)

    dummy_hsaco = tmp_path / "gemm.hsaco"
    dummy_hsaco.write_bytes(b"\x7fELFdummy")
    json_out = tmp_path / "amd.json"
    sarif_out = tmp_path / "amd.sarif"

    env = dict(os.environ)
    env["TILECERT_LLVM_OBJDUMP"] = str(fake_objdump)
    r = subprocess.run(
        TILECERT_CMD + [
            "check",
            str(dummy_hsaco),
            "--arch", "gfx950",
            "--lean",
            "--json", str(json_out),
            "--sarif", str(sarif_out),
        ],
        env=env, text=True, capture_output=True,
    )
    # One clean kernel, one 16-way conflicting kernel -> exit code 1
    assert r.returncode == 1, f"stdout={r.stdout}\nstderr={r.stderr}"

    recs = json.loads(json_out.read_text())
    assert len(recs) == 2
    assert recs[0]["name"] == "cdna4_clean_gemm" and recs[0]["ok"] is True
    assert recs[0]["lds_site_reports"][0]["lean_verified"] is True
    assert recs[0]["global_site_reports"][0]["coalesced"] is True
    assert recs[1]["name"] == "cdna4_conflict_gemm" and recs[1]["ok"] is False
    # CDNA4 b128 half-wavefront has baselineCycles=2: 16 distinct dwords on bank 0 -> 14 excess (15-way effective)
    assert recs[1]["lds_site_reports"][0]["max_way"] == 15
    assert recs[1]["lds_site_reports"][0]["excess_wavefronts"] == 28

    sarif = json.loads(sarif_out.read_text())
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == 1
    assert "15-way load bank conflict on cdna4" in sarif["runs"][0]["results"][0]["message"]["text"]


def test_amdgpu_llvm_ir_auditing(tmp_path):
    ll = tmp_path / "kernel.ll"
    ll.write_text(
        """target triple = "amdgcn-amd-amdhsa"
@lds_buf = internal addrspace(3) global [49152 x half] undef, align 16

define protected amdgpu_kernel void @mfma_ll_kernel(ptr addrspace(1) %out) #0 {
entry:
  %v = load <4 x i32>, ptr addrspace(3) @lds_buf, align 4
  %acc = call <4 x float> @llvm.amdgcn.mfma.f32.16x16x16bf16.1k(<4 x i16> zeroinitializer, <4 x i16> zeroinitializer, <4 x float> zeroinitializer, i32 0, i32 0, i32 0)
  store <4 x float> %acc, ptr addrspace(1) %out, align 16
  ret void
}
attributes #0 = { "target-cpu"="gfx942" }
"""
    )
    audits = audit_amdgpu_module(ll.read_text())
    assert len(audits) == 1
    a = audits[0]
    assert a.name == "mfma_ll_kernel"
    assert a.arch == "cdna3"
    assert a.static_lds_bytes == 98304
    assert a.mfma_ops == 1
    assert any("exceeds cdna3 CU limit" in e for e in a.errors)
    assert any("under-aligned access" in e for e in a.errors)


def test_real_clang_hip_gfx942_compilation_and_tilecert_audit(tmp_path):
    """Compile real HIP C++ kernels with local clang++ --offload-arch=gfx942 -O2 -S and audit via tilecert check --lean."""
    import shutil

    clang = shutil.which("clang++")
    if not clang:
        return

    hip_src = tmp_path / "cdna3_lds_kernels.hip"
    hip_src.write_text(
        r"""
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

typedef float float4 __attribute__((ext_vector_type(4)));

extern "C" __global__ void cdna3_swizzled_b128(float4* out, const float4* in) {
    __shared__ float4 smem[8 * 8];
    unsigned lane = __builtin_amdgcn_workitem_id_x() & 63u;
    unsigned row = lane & 7u;
    unsigned col = lane >> 3u;
    unsigned sw_col = col ^ row;
    smem[row * 8u + sw_col] = in[lane];
    __builtin_amdgcn_s_barrier();
    out[lane] = smem[row * 8u + sw_col];
}

extern "C" __global__ void cdna3_conflicting_b128(float4* out, const float4* in) {
    __shared__ float4 smem[8 * 8];
    unsigned lane = __builtin_amdgcn_workitem_id_x() & 63u;
    unsigned row = lane & 7u;
    unsigned col = lane >> 3u;
    smem[row * 8u + col] = in[lane];
    __builtin_amdgcn_s_barrier();
    out[lane] = smem[row * 8u + col];
}
"""
    )
    asm_out = tmp_path / "cdna3_lds_kernels.s"
    rc = subprocess.run(
        [
            clang,
            "-x", "hip",
            "--offload-arch=gfx942",
            "--cuda-device-only",
            "-nogpulib", "-nogpuinc",
            "-O2", "-S",
            str(hip_src),
            "-o", str(asm_out),
        ],
        text=True, capture_output=True,
    )
    assert rc.returncode == 0, f"clang++ HIP compile failed:\n{rc.stderr}"

    json_out = tmp_path / "clang_hip.json"
    r = subprocess.run(
        TILECERT_CMD + ["check", str(asm_out), "--lean", "--json", str(json_out)],
        text=True, capture_output=True,
    )
    # 1 clean swizzled kernel + 1 8-way conflicting kernel -> exit code 1
    assert r.returncode == 1, f"stdout={r.stdout}\nstderr={r.stderr}"
    recs = {rec["name"]: rec for rec in json.loads(json_out.read_text())}
    assert "cdna3_swizzled_b128" in recs and "cdna3_conflicting_b128" in recs
    assert recs["cdna3_swizzled_b128"]["ok"] is True
    assert recs["cdna3_swizzled_b128"]["lds_sites_verified_bcf"] >= 1
    assert recs["cdna3_conflicting_b128"]["ok"] is False
    assert recs["cdna3_conflicting_b128"]["lds_sites_bank_conflicts"] >= 1


def test_amd_exec_mask_tracking_loop_tagging_and_lean_store_verification():
    """Verify AMDGPU `v_cmp_*` + `s_and_saveexec_b64` EXEC tracking, `in_loop` tagging, and Lean 4 masked store verification."""
    isa = """
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\texec_masked_cdna4
exec_masked_cdna4:
\t; 1. Single-lane guarded write (`if (lane == 0) lds[0] = v1`) -> 1 active lane, conflict-free!
\tv_mov_b32_e32 v2, 0
\tv_cmp_eq_u32_e32 vcc, 0, v0
\ts_and_saveexec_b64 s[0:1], vcc
\ts_cbranch_execz .LBB0_1
\tds_write_b32 v2, v1
.LBB0_1:
\ts_or_b64 exec, exec, s[0:1]
\t; 2. 16-lane guarded b64 write (`if (lane < 16) lds[lane*16] = v[1:2]`) -> 16 active lanes, 1-way on 64-bank CDNA4 b64!
\tv_lshlrev_b32_e32 v3, 4, v0
\tv_cmp_gt_u32_e32 vcc, 16, v0
\ts_and_saveexec_b64 s[2:3], vcc
\ts_cbranch_execz .LBB0_2
\tds_write_b64 v3, v[1:2]
.LBB0_2:
\ts_or_b64 exec, exec, s[2:3]
\t; 3. Hot-loop 16-way conflicting store across all 64 lanes (`addr = lane * 64`, stride 16 banks -> 4 banks hit by 64 lanes = 16-way)
\tv_lshlrev_b32_e32 v4, 6, v0
.LBB0_LOOP:
\tds_write_b32 v4, v1
\ts_cbranch_scc1 .LBB0_LOOP
\ts_endpgm
.Lfunc_end0:
"""
    audits = audit_amdgpu_module(isa, arch="gfx950", use_lean=True)
    assert len(audits) == 1
    a = audits[0]
    assert a.lds_sites_sliced == 3
    s_lane0, s_lt16, s_loop = a.lds_site_reports
    assert s_lane0.active_lanes == 1 and s_lane0.bank_conflict_free and not s_lane0.in_loop and s_lane0.lean_verified
    assert s_lt16.active_lanes == 16 and s_lt16.bank_conflict_free and not s_lt16.in_loop and s_lt16.lean_verified
    assert s_loop.active_lanes == 64 and not s_loop.bank_conflict_free and s_loop.max_way == 16 and s_loop.in_loop and s_loop.lean_verified


def test_native_lean_audit_amdgpu_zero_python_tcb(tmp_path):
    """Exercise compiled native `tilecert-lean audit-amdgpu` directly (zero Python in TCB)."""
    lean_cli = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
    assert os.path.isfile(lean_cli), "Build `tilecert-lean` first with `LEAN_NUM_THREADS=2 lake build`"
    isa_file = tmp_path / "cdna4_masked_and_tr.s"
    isa_file.write_text("""
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tclean_masked
clean_masked:
\tv_mov_b32_e32 v2, 0
\tv_cmp_eq_u32_e32 vcc, 0, v0
\ts_and_saveexec_b64 s[0:1], vcc
\ts_cbranch_execz .LBB0_1
\tds_write_b32 v2, v1
.LBB0_1:
\ts_or_b64 exec, exec, s[0:1]
\tv_lshlrev_b32_e32 v3, 2, v0
\tds_read_b32 v4, v3
\ts_endpgm
.Lfunc_end0:

\t.globl\tbad_hot_loop
bad_hot_loop:
\tv_lshlrev_b32_e32 v4, 6, v0
.LBB1_LOOP:
\tds_write_b32 v4, v1
\ts_cbranch_scc1 .LBB1_LOOP
\ts_endpgm
.Lfunc_end1:
""")
    r = subprocess.run([lean_cli, "audit-amdgpu", str(isa_file), "--json"], capture_output=True, text=True)
    assert r.returncode == 1
    data = json.loads(r.stdout)
    assert data["verifier"] == "tilecert-lean" and data["isa"] == "amdgpu"
    by_name = {k["name"]: k for k in data["kernels"]}
    assert by_name["clean_masked"]["ok"] is True
    assert by_name["clean_masked"]["lds_sites_verified_bcf"] == 2
    assert by_name["clean_masked"]["masked_sites"] == 1
    assert by_name["bad_hot_loop"]["ok"] is False
    assert by_name["bad_hot_loop"]["lds_sites_hot_loop_conflicts"] == 1
    assert by_name["bad_hot_loop"]["lds_site_reports"][0]["in_loop"] is True
    assert by_name["bad_hot_loop"]["lds_site_reports"][0]["max_way"] == 16

    # Proof-carrying audit: emit standalone Lean 4 certificate and kernel-check with `lake env lean`!
    cert_path = tmp_path / "AmdAuditCert.lean"
    r_cert = subprocess.run(
        [lean_cli, "audit-amdgpu", str(isa_file), "--emit-cert", str(cert_path)],
        capture_output=True, text=True,
    )
    assert r_cert.returncode == 1 and cert_path.exists()
    cert_txt = cert_path.read_text()
    assert "MaskedAmdLdsConflictFree" in cert_txt and "sorry" not in cert_txt.replace("Zero `sorry`", "")
    r_lean = subprocess.run(["lake", "env", "lean", str(cert_path)], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r_lean.returncode == 0, f"Emitted AMD cert failed Lean kernel check:\n{r_lean.stdout}\n{r_lean.stderr}"


def test_amd_dual_offset_ds_read2_joint_phasing_and_cert(tmp_path):
    """Verify joint dual-offset `ds_read2_b32` phasing: catches cross-offset conflicts AND
    avoids false positives across 16-lane phase boundaries on CDNA3, with kernel-checked cert."""
    lean_cli = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
    isa_file = tmp_path / "cdna3_dual.s"
    isa_file.write_text("""
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.globl\tdual_clean_phase_split
dual_clean_phase_split:
\t; addr = (lane & 15) * 4 + (lane >> 4) * 128
\t; offset0:0 (0B) -> banks 0..15; offset1:16 (64B) -> banks 16..31 in EVERY 16-lane phase!
\t; Splitting into two b32 (32-lane) checks would FALSELY conflict lanes 0..15 vs 16..31.
\tv_and_b32_e32 v1, 15, v0
\tv_lshlrev_b32_e32 v2, 2, v1
\tv_lshrrev_b32_e32 v3, 4, v0
\tv_lshl_add_u32 v4, v3, 7, v2
\tds_read2_b32 v[6:7], v4 offset0:0 offset1:16
\ts_endpgm
.Lfunc_end0:

\t.globl\tdual_cross_offset_conflict
dual_cross_offset_conflict:
\t; addr = lane * 4: offset0:0 -> banks 0..15, offset1:32 (128B) -> banks 0..15 AGAIN -> 2-way cross-offset conflict!
\t; Checking offset0 and offset1 independently would MISS this conflict (false negative!).
\tv_lshlrev_b32_e32 v1, 2, v0
\tds_read2_b32 v[6:7], v1 offset0:0 offset1:32
\ts_endpgm
.Lfunc_end1:
""")
    # Check native Lean verifier
    r = subprocess.run([lean_cli, "audit-amdgpu", str(isa_file), "--json"], capture_output=True, text=True)
    assert r.returncode == 1
    by_name = {k["name"]: k for k in json.loads(r.stdout)["kernels"]}
    assert by_name["dual_clean_phase_split"]["ok"] is True
    assert by_name["dual_clean_phase_split"]["lds_sites_verified_bcf"] == 1
    assert by_name["dual_cross_offset_conflict"]["ok"] is False
    assert by_name["dual_cross_offset_conflict"]["lds_sites_bank_conflicts"] == 1
    assert by_name["dual_cross_offset_conflict"]["lds_site_reports"][0]["max_way"] == 2

    # Check bit-exact Python + Lean oracle parity
    py_audits = {k.name: k for k in audit_amdgpu_module(isa_file.read_text(), use_lean=True, lean_oracle_path=LEAN_ORACLE)}
    assert py_audits["dual_clean_phase_split"].ok is True
    assert py_audits["dual_clean_phase_split"].lds_site_reports[0].lean_verified is True
    assert py_audits["dual_cross_offset_conflict"].ok is False
    assert py_audits["dual_cross_offset_conflict"].lds_site_reports[0].max_way == 2
    assert py_audits["dual_cross_offset_conflict"].lds_site_reports[0].lean_verified is True

    # Kernel-check emitted MaskedAmdDualLdsConflictFree certificate
    cert_path = tmp_path / "DualAmdCert.lean"
    subprocess.run([lean_cli, "audit-amdgpu", str(isa_file), "--emit-cert", str(cert_path)], capture_output=True, text=True)
    cert_txt = cert_path.read_text()
    assert "MaskedAmdDualLdsConflictFree" in cert_txt
    r_lean = subprocess.run(["lake", "env", "lean", str(cert_path)], cwd=REPO_ROOT, capture_output=True, text=True)
    assert r_lean.returncode == 0, f"Emitted dual-offset cert failed Lean check:\n{r_lean.stdout}\n{r_lean.stderr}"


def test_mi300x_and_mi350x_silicon_concordance_exact():
    """Replay real AMD MI300X (gfx942, 20 kernels) and MI350X (gfx950, 24 kernels) `rocprofv3`
    silicon captures against compiled Lean 4 `tilecert-oracle` and verify 44/44 EXACT match."""
    import importlib.util

    harness_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "amd_rocprof_concordance.py")
    spec = importlib.util.spec_from_file_location("amd_rocprof_concordance", harness_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for json_name, arch_norm, expected_n in [
        ("mi300x_concordance.json", "cdna3", 20),
        ("mi350x_concordance.json", "cdna4", 24),
    ]:
        cap_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", json_name)
        assert os.path.isfile(cap_path), f"Missing silicon capture {cap_path}"
        raw = json.loads(open(cap_path).read())
        preds = mod.query_lean_predictions(arch_norm)
        rows = raw["results"]
        assert len(rows) == expected_n
        for row in rows:
            nm = row["kernel"]
            pr = preds[nm]
            hw = row["hw_counters"]
            if pr["kind"] == "lds":
                assert pr["pred_excess_wf"] == int(round(hw["SQ_LDS_BANK_CONFLICT"])), (
                    f"{arch_norm} {nm}: Lean pred_excess_wf={pr['pred_excess_wf']} "
                    f"!= silicon SQ_LDS_BANK_CONFLICT={hw['SQ_LDS_BANK_CONFLICT']}"
                )
            else:
                assert pr["pred_tcc_lines_128"] == int(round(hw["TCP_TCC_READ_REQ_sum"])), (
                    f"{arch_norm} {nm}: Lean pred_tcc_lines_128={pr['pred_tcc_lines_128']} "
                    f"!= silicon TCP_TCC_READ_REQ_sum={hw['TCP_TCC_READ_REQ_sum']}"
                )





