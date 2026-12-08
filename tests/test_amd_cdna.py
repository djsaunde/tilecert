"""Native Lean 4 AMDGPU CDNA3/CDNA4, HSACO/HIP CLI, Dual-Offset, and Silicon Concordance Tests."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")
TILECERT_CMD = [sys.executable, "-m", "tilecert.cli"]


def test_tilecert_cli_amdgpu_hsaco_and_sarif(tmp_path: Path):
    fake_objdump = tmp_path / "fake-llvm-objdump"
    fake_objdump.write_text(
        """#!/usr/bin/env bash
cat <<'DISASM'
test.hsaco: file format elf64-amdgpu

Disassembly of section .text:

0000000000001000 <cdna4_clean_gemm>:
    v_lshlrev_b32_e32 v1, 2, v0             // 000000001000: 34020082
    ds_read_b32 v2, v1                      // 000000001004: D8D80000 02000001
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

    env = dict(os.environ, TILECERT_LLVM_OBJDUMP=str(fake_objdump))
    r = subprocess.run(
        TILECERT_CMD + ["check", str(dummy_hsaco), "--arch", "gfx950", "--json", str(json_out), "--sarif", str(sarif_out)],
        env=env, text=True, capture_output=True,
    )
    assert r.returncode == 1, f"stdout={r.stdout}\nstderr={r.stderr}"
    recs = json.loads(json_out.read_text())
    assert len(recs) == 2
    assert recs[0]["name"] == "cdna4_clean_gemm" and recs[0]["ok"] is True
    assert recs[1]["name"] == "cdna4_conflict_gemm" and recs[1]["ok"] is False
    assert recs[1]["lds_site_reports"][0]["max_way"] == 15
    assert recs[1]["lds_site_reports"][0]["excess_wavefronts"] == 28

    sarif = json.loads(sarif_out.read_text())
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1


def test_real_clang_hip_gfx942_compilation_and_tilecert_audit(tmp_path: Path):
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
    json_out = tmp_path / "clang_hip.json"
    r = subprocess.run(
        TILECERT_CMD + ["check", str(hip_src), "--arch", "gfx942", "--compiler", "clang", "--json", str(json_out)],
        text=True, capture_output=True,
    )
    assert r.returncode == 1, f"stdout={r.stdout}\nstderr={r.stderr}"
    recs = {rec["name"]: rec for rec in json.loads(json_out.read_text())}
    assert recs["cdna3_swizzled_b128"]["ok"] is True and recs["cdna3_swizzled_b128"]["lds_sites_verified_bcf"] >= 1
    assert recs["cdna3_conflicting_b128"]["ok"] is False and recs["cdna3_conflicting_b128"]["lds_sites_bank_conflicts"] >= 1


def test_native_lean_audit_amdgpu_zero_python_tcb(tmp_path: Path, verify_lean_cert):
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
    r = subprocess.run([LEAN_CLI, "audit-amdgpu", str(isa_file), "--json"], capture_output=True, text=True)
    assert r.returncode == 1
    data = json.loads(r.stdout)
    assert data["verifier"] == "tilecert-lean" and data["isa"] == "amdgpu"
    by_name = {k["name"]: k for k in data["kernels"]}
    assert by_name["clean_masked"]["ok"] is True and by_name["clean_masked"]["lds_sites_verified_bcf"] == 2 and by_name["clean_masked"]["masked_sites"] == 1
    assert by_name["bad_hot_loop"]["ok"] is False and by_name["bad_hot_loop"]["lds_sites_hot_loop_conflicts"] == 1
    assert by_name["bad_hot_loop"]["lds_site_reports"][0]["max_way"] == 16

    cert_path = tmp_path / "AmdAuditCert.lean"
    r_cert = subprocess.run([LEAN_CLI, "audit-amdgpu", str(isa_file), "--emit-cert", str(cert_path)], capture_output=True, text=True)
    assert r_cert.returncode == 1 and cert_path.exists()
    cert_txt = verify_lean_cert(cert_path)
    assert "MaskedAmdLdsConflictFree" in cert_txt


def test_amd_dual_offset_ds_read2_joint_phasing_and_cert(tmp_path: Path, verify_lean_cert):
    isa_file = tmp_path / "cdna3_dual.s"
    isa_file.write_text("""
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.globl\tdual_clean_phase_split
dual_clean_phase_split:
\tv_and_b32_e32 v1, 15, v0
\tv_lshlrev_b32_e32 v2, 2, v1
\tv_lshrrev_b32_e32 v3, 4, v0
\tv_lshl_add_u32 v4, v3, 7, v2
\tds_read2_b32 v[6:7], v4 offset0:0 offset1:16
\ts_endpgm
.Lfunc_end0:

\t.globl\tdual_cross_offset_conflict
dual_cross_offset_conflict:
\tv_lshlrev_b32_e32 v1, 2, v0
\tds_read2_b32 v[6:7], v1 offset0:0 offset1:32
\ts_endpgm
.Lfunc_end1:
""")
    r = subprocess.run([LEAN_CLI, "audit-amdgpu", str(isa_file), "--json"], capture_output=True, text=True)
    assert r.returncode == 1
    by_name = {k["name"]: k for k in json.loads(r.stdout)["kernels"]}
    assert by_name["dual_clean_phase_split"]["ok"] is True and by_name["dual_clean_phase_split"]["lds_sites_verified_bcf"] == 1
    assert by_name["dual_cross_offset_conflict"]["ok"] is False and by_name["dual_cross_offset_conflict"]["lds_site_reports"][0]["max_way"] == 2

    cert_path = tmp_path / "DualAmdCert.lean"
    subprocess.run([LEAN_CLI, "audit-amdgpu", str(isa_file), "--emit-cert", str(cert_path)], capture_output=True, text=True)
    cert_txt = verify_lean_cert(cert_path)
    assert "MaskedAmdDualLdsConflictFree" in cert_txt


def test_mi300x_and_mi350x_silicon_concordance_exact():
    """Replay real AMD MI300X (gfx942, 20 kernels) and MI350X (gfx950, 24 kernels) `rocprofv3` captures."""
    harness_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "amd_rocprof_concordance.py")
    spec = importlib.util.spec_from_file_location("amd_rocprof_concordance", harness_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    for json_name, arch_norm, expected_n in [("mi300x_concordance.json", "cdna3", 20), ("mi350x_concordance.json", "cdna4", 24)]:
        raw = json.loads(open(os.path.join(REPO_ROOT, "tests", "gpu_validation", json_name)).read())
        preds = mod.query_lean_predictions(arch_norm)
        rows = raw["results"]
        assert len(rows) == expected_n
        for row in rows:
            pr = preds[row["kernel"]]
            hw = row["hw_counters"]
            if pr["kind"] == "lds":
                assert pr["pred_excess_wf"] == int(round(hw["SQ_LDS_BANK_CONFLICT"]))
            else:
                assert pr["pred_tcc_lines_128"] == int(round(hw["TCP_TCC_READ_REQ_sum"]))


def test_amdgpu_vgpr_spilled_exec_mask_writelane_readlane(tmp_path: Path):
    """LLVM spills 64-bit SGPR EXEC masks to VGPR lanes via v_writelane_b32/v_readlane_b32."""
    asm = tmp_path / "spilled_exec.s"
    asm.write_text(
        """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl spilled_exec_lds_write
.p2align 8
.type spilled_exec_lds_write,@function
spilled_exec_lds_write:
    .amdhsa_group_segment_fixed_size 128
    v_writelane_b32 v54, s3, 0
    v_and_b32_e32 v6, 31, v0
    v_cmp_eq_u32_e64 s[0:1], 0, v6
    v_writelane_b32 v54, s0, 32
    v_lshrrev_b32_e32 v7, 3, v0
    v_writelane_b32 v54, s1, 33
    v_add_u32_e32 v23, 0, v7
    s_mov_b64 s[12:13], exec
    v_readlane_b32 s6, v54, 32
    v_readlane_b32 s7, v54, 33
    s_and_b64 s[6:7], s[12:13], s[6:7]
    s_mov_b64 exec, s[6:7]
    ds_write_b32 v23, v2
    s_or_b64 exec, exec, s[12:13]
    s_endpgm
.Lfunc_end0:
    .size spilled_exec_lds_write, .Lfunc_end0-spilled_exec_lds_write
"""
    )
    res = subprocess.run(
        [LEAN_CLI, "audit-amdgpu", str(asm), "--arch", "cdna4", "--json"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    k = json.loads(res.stdout)["kernels"][0]
    assert k["ok"] is True
    assert k["lds_sites_misaligned"] == 0
    assert k["errors"] == []
    assert k["lds_site_reports"][0]["active_lanes"] == 2
    assert k["lds_site_reports"][0]["aligned"] is True
