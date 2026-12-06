"""End-to-end verification tests for general-kernel ISA coverage (Slices 1-4):
- Slice 1: Shared-memory atomics (PTX atom/red.shared, AMD ds_add/ds_add_rtn),
  cp.async SMEM destinations, generic-space cvta.shared aliasing, fail-closed --strict.
- Slice 2: General bit/address ops (mul.hi, min/max, brev/clz/popc, prmt, v_alignbit,
  v_perm, v_bcnt) and warp/wave shuffles (shfl.sync.bfly, ds_swizzle_b32, ds_bpermute_b32).
- Slice 3: User --assume preconditions (name=val, name%mod=0, blockDim.x=N) with explicit
  Lean certificate hypotheses verified by `lake env lean` + `#print axioms`.
- Slice 4: Arbitrary-depth 3+ nested affine loop IVs (universal N-loop certificates) and
  sound forward AMDGPU diamond/if-else CFG joins.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LEAN_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def run_cli(*args: str, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(LEAN_BIN), *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )


def verify_lean_cert_and_axioms(cert_path: Path) -> str:
    """Compile an emitted Lean certificate and assert ONLY standard Lean axioms are used."""
    text = cert_path.read_text()
    thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", text, flags=re.MULTILINE)
    assert thms, f"No theorems found in {cert_path}"
    ns_m = re.search(r"^namespace\s+([A-Za-z0-9_.]+)", text, flags=re.MULTILINE)
    ns = ns_m.group(1) if ns_m else ""
    check_file = cert_path.with_name(cert_path.stem + "_axiom_check.lean")
    axiom_lines = [
        f"#print axioms {ns}.{t}" if ns else f"#print axioms {t}" for t in thms
    ]
    check_file.write_text(text + "\n" + "\n".join(axiom_lines) + "\n")
    res = subprocess.run(
        ["lake", "env", "lean", str(check_file)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    assert res.returncode == 0, f"Cert check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "sorry" not in res.stdout.lower() and "sorry" not in res.stderr.lower()
    for t in thms:
        fq = f"{ns}.{t}" if ns else t
        m = re.search(rf"'{re.escape(fq)}' depends on axioms: \[([^\]]*)\]", res.stdout)
        if m:
            used = {a.strip() for a in m.group(1).split(",") if a.strip()}
            assert used <= STD_AXIOMS, f"Non-standard axioms for {fq}: {used}"
        else:
            assert f"'{fq}' does not depend on any axioms" in res.stdout, (
                f"Missing #print axioms output for {fq}:\n{res.stdout}"
            )
    return text


# ---------------------------------------------------------------------------
# Slice 1: Shared-memory atomics, cp.async, cvta.shared generic SMEM, --strict
# ---------------------------------------------------------------------------

def test_ptx_smem_atomics_serialization_and_cert(tmp_path: Path) -> None:
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry hist_atomics()
{
    .shared .align 128 .b8 smem[1024];
    .reg .u32 %r<8>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    // Broadcast atomic: 32-way serialization conflict!
    atom.shared.add.u32 %r4, [%r2], 1;
    // Strided 4B atomic: conflict-free!
    red.shared.add.u32 [%r3], 1;
    ret;
}
"""
    cert = tmp_path / "PtxAtomicCert.lean"
    res = run_cli(
        "audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(cert),
        stdin_text=ptx,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["smem_atomic_ops"] == 2
    assert k["smem_sites_total"] == 2
    assert k["smem_sites_sliced"] == 2
    assert k["smem_sites_bank_conflicts"] == 1
    assert k["smem_sites_verified_bcf"] == 1
    assert [s["access_kind"] for s in k["smem_site_reports"]] == ["atomic", "atomic"]
    assert k["smem_site_reports"][0]["bank_conflict_free"] is False
    assert k["smem_site_reports"][0]["max_way"] == 32
    assert k["smem_site_reports"][1]["bank_conflict_free"] is True
    assert k["errors"] == []
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert ".atomic" in cert_txt


def test_ptx_cp_async_and_cvta_shared_and_strict_generic() -> None:
    ptx_good = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry cp_async_and_generic(.param .u64 gptr)
{
    .shared .align 128 .b8 smem[2048];
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 4;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    ld.param.u64 %rd0, [gptr];
    cp.async.cg.shared.global [%r3], [%rd0], 16;
    cvta.to.shared.u64 %rd1, %rd0;
    shl.b32 %r4, %r0, 2;
    add.u32 %r5, %r2, %r4;
    cvta.shared.u64 %rd2, %r5;
    ld.u32 %r6, [%rd2];
    ret;
}
"""
    res = run_cli("audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", stdin_text=ptx_good)
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["smem_sites_total"] == 2
    assert k["smem_sites_sliced"] == 2
    assert k["smem_sites_verified_bcf"] == 2
    assert k["unresolved_generic_mem_ops"] == 0

    ptx_unresolved_generic = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry unknown_generic_ptr()
{
    .reg .u32 %r<4>;
    .reg .u64 %rd<4>;
    // Generic load from completely unknown register (could alias SMEM)
    ld.u32 %r0, [%rd0];
    ret;
}
"""
    res_strict = run_cli("audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", stdin_text=ptx_unresolved_generic)
    assert res_strict.returncode == 1
    k2 = json.loads(res_strict.stdout)["kernels"][0]
    assert k2["unresolved_generic_mem_ops"] == 1
    assert any("unresolved generic" in e for e in k2["errors"])


def test_amd_lds_atomics_and_strict_flat(tmp_path: Path) -> None:
    asm = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_hist_atomic
amd_hist_atomic:
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    v_mov_b32 v1, 0
    v_lshlrev_b32 v2, 2, v0
    v_mov_b32 v3, 1
    // Broadcast atomic: 32-way serialization conflict per half-wave
    ds_add_u32 v1, v3
    // Strided 4B returning atomic: conflict-free
    ds_add_rtn_u32 v4, v2, v3
    s_endpgm
"""
    cert = tmp_path / "AmdAtomicCert.lean"
    res = run_cli(
        "audit-amdgpu", "-", "--arch", "cdna3", "--json", "--emit-cert", str(cert),
        stdin_text=asm,
    )
    data = json.loads(res.stdout)
    k = data["kernels"][0]
    assert k["ds_atomic_ops"] == 2
    assert k["lds_sites_total"] == 2
    assert k["lds_sites_sliced"] == 2
    assert k["lds_sites_bank_conflicts"] == 1
    assert k["lds_sites_verified_bcf"] == 1
    assert [s["kind"] for s in k["lds_site_reports"]] == ["atomic", "atomic"]
    assert k["lds_site_reports"][0]["bank_conflict_free"] is False
    assert k["lds_site_reports"][0]["max_way"] == 32
    assert k["lds_site_reports"][1]["bank_conflict_free"] is True
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert ".atomic" in cert_txt

    asm_flat = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_flat_unknown
amd_flat_unknown:
    flat_load_dword v0, v[2:3]
    s_endpgm
"""
    res_strict = run_cli("audit-amdgpu", "-", "--arch", "cdna3", "--strict", "--json", stdin_text=asm_flat)
    assert res_strict.returncode == 1
    kf = json.loads(res_strict.stdout)["kernels"][0]
    assert kf["unmodeled_lds_ops"] == 1
    assert any("unmodeled ds_*/flat_*" in e for e in kf["errors"])


# ---------------------------------------------------------------------------
# Slice 2: General bit/address arithmetic & warp/wave shuffles
# ---------------------------------------------------------------------------

def test_ptx_general_bitops_mulhi_prmt_and_shfl() -> None:
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry general_ops_ptx()
{
    .shared .align 128 .b8 smem[4096];
    .reg .u32 %r<20>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, smem;
    // 1) butterfly shuffle: (lane ^ 1) * 4 -> conflict-free
    shfl.sync.bfly.b32 %r2|%p0, %r0, 1, 31, 0xffffffff;
    shl.b32 %r3, %r2, 2;
    add.u32 %r4, %r1, %r3;
    ld.shared.u32 %r5, [%r4];
    // 2) mul.hi.u32 strength-reduced div-by-3: (lane * 0xAAAAAAAB) >> 32 >> 1 -> conflicts (3 lanes/word -> broadcast-free? no, same word!)
    // Actually same word = broadcast (conflict-free)! Verify it slices cleanly.
    mul.hi.u32 %r6, %r0, 0xaaaaaaab;
    shr.u32 %r7, %r6, 1;
    shl.b32 %r8, %r7, 2;
    add.u32 %r9, %r1, %r8;
    ld.shared.u32 %r10, [%r9];
    // 3) brev + shr + min/max + prmt (extract low byte via 0x4440) -> slices cleanly
    brev.b32 %r11, %r0;
    shr.u32 %r12, %r11, 27;
    min.u32 %r13, %r12, 31;
    prmt.b32 %r14, %r13, 0, 0x4440;
    shl.b32 %r15, %r14, 2;
    add.u32 %r16, %r1, %r15;
    ld.shared.u32 %r17, [%r16];
    ret;
}
"""
    res = run_cli("audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", stdin_text=ptx)
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["smem_sites_total"] == 3
    assert k["smem_sites_sliced"] == 3
    assert k["smem_sites_verified_bcf"] == 3


def test_amd_general_bitops_and_wave_shuffles() -> None:
    asm = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_general_ops
amd_general_ops:
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    // 1) ds_swizzle_b32 XOR-1 butterfly (BitMode: xorMask=1 -> 0x041f)
    ds_swizzle_b32 v1, v0 offset:0x041f
    v_lshlrev_b32 v2, 2, v1
    ds_read_b32 v3, v2
    // 2) v_alignbit_b32 + v_min_u32 + v_bcnt_u32_b32
    v_mov_b32 v4, 0
    v_alignbit_b32 v5, v4, v0, 0
    v_min_u32 v6, v5, 63
    v_lshlrev_b32 v7, 2, v6
    ds_read_b32 v8, v7
    // 3) ds_bpermute_b32 reading lane (lane ^ 2)
    v_xor_b32 v9, 2, v0
    v_lshlrev_b32 v10, 2, v9
    ds_bpermute_b32 v11, v10, v0
    v_lshlrev_b32 v12, 2, v11
    ds_read_b32 v13, v12
    s_endpgm
"""
    res = run_cli("audit-amdgpu", "-", "--arch", "cdna3", "--strict", "--json", stdin_text=asm)
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["unmodeled_lds_ops"] == 0
    assert k["lds_sites_total"] == 3
    assert k["lds_sites_sliced"] == 3
    assert k["lds_sites_verified_bcf"] == 3


# ---------------------------------------------------------------------------
# Slice 3: User --assume preconditions & explicit Lean cert hypotheses
# ---------------------------------------------------------------------------

def test_ptx_assume_const_and_aligned_with_cert(tmp_path: Path) -> None:
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry dynamic_stride_ptx(
    .param .u32 base_ptr,
    .param .u32 stride
)
{
    .reg .u32 %r<8>;
    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [base_ptr];
    ld.param.u32 %r2, [stride];
    mul.lo.u32 %r3, %r0, %r2;
    add.u32 %r4, %r1, %r3;
    ld.shared.u32 %r5, [%r4];
    ret;
}
"""
    # Without --assume, --strict rejects because stride & base_ptr are unconstrained
    res_no = run_cli("audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", stdin_text=ptx)
    assert res_no.returncode == 1
    assert json.loads(res_no.stdout)["kernels"][0]["smem_sites_sliced"] == 0

    # With --assume, slices cleanly and emits explicit Lean hypotheses
    cert = tmp_path / "PtxAssumeCert.lean"
    res_yes = run_cli(
        "audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json",
        "--assume", "stride=4", "--assume", "base_ptr%128=0",
        "--emit-cert", str(cert),
        stdin_text=ptx,
    )
    assert res_yes.returncode == 0, res_yes.stderr + res_yes.stdout
    k = json.loads(res_yes.stdout)["kernels"][0]
    assert k["smem_sites_sliced"] == 1
    assert k["smem_sites_verified_bcf"] == 1
    assert "stride=4" in k["assumptions"]
    assert "base_ptr%128=0" in k["assumptions"]
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert "assume_stride = 4" in cert_txt
    assert "assume_base_ptr % 128 = 0" in cert_txt


def test_amd_assume_const_and_aligned_with_cert(tmp_path: Path) -> None:
    asm = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.globl amd_dynamic_stride
amd_dynamic_stride:
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_load_dword s6, s[0:1], 0x8
    s_waitcnt lgkmcnt(0)
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    v_mul_lo_u32 v1, v0, s4
    v_add_u32 v2, v1, s6
    ds_read_b32 v3, v2
    s_endpgm
"""
    # Without --assume, s4 & s6 are invalidated by s_load_dword* -> unsliced
    res_no = run_cli("audit-amdgpu", "-", "--arch", "cdna4", "--strict", "--json", stdin_text=asm)
    assert res_no.returncode == 1
    assert json.loads(res_no.stdout)["kernels"][0]["lds_sites_sliced"] == 0

    # With --assume s4=4 and --assume s6%256=0 -> sliced, verified, load-bearing cert
    cert = tmp_path / "AmdAssumeCert.lean"
    res_yes = run_cli(
        "audit-amdgpu", "-", "--arch", "cdna4", "--strict", "--json",
        "--assume", "s4=4", "--assume", "s6%256=0",
        "--emit-cert", str(cert),
        stdin_text=asm,
    )
    assert res_yes.returncode == 0, res_yes.stderr + res_yes.stdout
    k = json.loads(res_yes.stdout)["kernels"][0]
    assert k["lds_sites_sliced"] == 1
    assert k["lds_sites_verified_bcf"] == 1
    assert "s4=4" in k["assumptions"]
    assert "s6%256=0" in k["assumptions"]
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert "assume_s4 = 4" in cert_txt
    assert "assume_s6 % 256 = 0" in cert_txt


# ---------------------------------------------------------------------------
# Slice 4: Arbitrary-depth 3+ nested affine loops & AMDGPU diamond CFG join
# ---------------------------------------------------------------------------

def test_ptx_three_nested_affine_loops_and_nloop_cert(tmp_path: Path) -> None:
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry triple_loop_ptx()
{
    .shared .align 128 .b8 smem[8192];
    .reg .u32 %r<16>;
    .reg .pred %p<4>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 2;
    mov.u32 %r2, 0;
L_outer:
    mov.u32 %r3, 0;
L_mid:
    mov.u32 %r4, 0;
L_inner:
    add.u32 %r5, %r1, %r2;
    add.u32 %r6, %r5, %r3;
    add.u32 %r7, %r6, %r4;
    mov.u32 %r8, smem;
    add.u32 %r9, %r8, %r7;
    ld.shared.u32 %r10, [%r9];
    add.u32 %r4, %r4, 32;
    setp.lt.u32 %p0, %r4, 128;
    @%p0 bra L_inner;
    add.u32 %r3, %r3, 64;
    setp.lt.u32 %p1, %r3, 256;
    @%p1 bra L_mid;
    add.u32 %r2, %r2, 128;
    setp.lt.u32 %p2, %r2, 512;
    @%p2 bra L_outer;
    ret;
}
"""
    cert = tmp_path / "PtxNLoopCert.lean"
    res = run_cli(
        "audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", "--emit-cert", str(cert),
        stdin_text=ptx,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["smem_sites_sliced"] == 1
    assert k["smem_sites_verified_bcf"] == 1
    s = k["smem_site_reports"][0]
    assert len(s["iv_strides"]) == 3
    assert set(s["iv_strides"]) == {32, 64, 128}
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert "maskedBankConflictFree_affineList_of_check" in cert_txt


def test_amd_diamond_cfg_join_sound_and_precise() -> None:
    asm_preserve = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_diamond_preserve
amd_diamond_preserve:
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    v_lshlrev_b32 v1, 2, v0
    s_cbranch_scc0 .L_else
    // Then-branch sets v2 = v1 + 64
    v_add_u32 v2, 64, v1
    s_branch .L_join
.L_else:
    // Else-branch sets v2 = v1 + 64 (same!)
    v_add_u32 v2, 64, v1
.L_join:
    // Both v1 (untouched) and v2 (identical on both branches) survive the join!
    ds_read_b32 v3, v1
    ds_read_b32 v4, v2
    s_endpgm
"""
    res_ok = run_cli("audit-amdgpu", "-", "--arch", "cdna3", "--strict", "--json", stdin_text=asm_preserve)
    assert res_ok.returncode == 0, res_ok.stderr + res_ok.stdout
    k_ok = json.loads(res_ok.stdout)["kernels"][0]
    assert k_ok["lds_sites_total"] == 2
    assert k_ok["lds_sites_sliced"] == 2
    assert k_ok["lds_sites_verified_bcf"] == 2

    asm_diverge = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_diamond_diverge
amd_diamond_diverge:
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    v_lshlrev_b32 v1, 2, v0
    s_cbranch_scc0 .L_else
    // Then-branch sets v2 = v1 (conflict-free)
    v_mov_b32 v2, v1
    s_branch .L_join
.L_else:
    // Else-branch sets v2 = v0 * 128 (32-way conflict!)
    v_lshlrev_b32 v2, 7, v0
.L_join:
    // v2 diverges across branches -> MUST join to unknown (unsliced), NOT silently take else or then!
    ds_read_b32 v3, v2
    s_endpgm
"""
    res_div = run_cli("audit-amdgpu", "-", "--arch", "cdna3", "--strict", "--json", stdin_text=asm_diverge)
    assert res_div.returncode == 1
    k_div = json.loads(res_div.stdout)["kernels"][0]
    assert k_div["lds_sites_total"] == 1
    assert k_div["lds_sites_sliced"] == 0


def test_amd_three_nested_affine_loops_and_nloop_cert(tmp_path: Path) -> None:
    asm = """
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.globl amd_triple_loop
amd_triple_loop:
    v_mbcnt_lo_u32_b32 v0, -1, 0
    v_mbcnt_hi_u32_b32 v0, -1, v0
    v_lshlrev_b32 v1, 2, v0
    v_mov_b32 v2, 0
.L_outer:
    v_mov_b32 v3, 0
.L_mid:
    v_mov_b32 v4, 0
.L_inner:
    v_add_u32 v5, v1, v2
    v_add_u32 v6, v5, v3
    v_add_u32 v7, v6, v4
    ds_read_b32 v8, v7
    v_add_u32 v4, 64, v4
    s_cbranch_scc1 .L_inner
    v_add_u32 v3, 128, v3
    s_cbranch_scc1 .L_mid
    v_add_u32 v2, 256, v2
    s_cbranch_scc1 .L_outer
    s_endpgm
"""
    cert = tmp_path / "AmdNLoopCert.lean"
    res = run_cli(
        "audit-amdgpu", "-", "--arch", "cdna3", "--strict", "--json", "--emit-cert", str(cert),
        stdin_text=asm,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["lds_sites_sliced"] == 1
    assert k["lds_sites_verified_bcf"] == 1
    s = k["lds_site_reports"][0]
    assert len(s["iv_strides"]) == 3
    assert set(s["iv_strides"]) == {64, 128, 256}
    cert_txt = verify_lean_cert_and_axioms(cert)
    assert "maskedAmdLdsConflictFree_affineList_of_check" in cert_txt


def test_ptx_clang_visible_shared_linkage_declarations() -> None:
    """Regression test for LLVM/clang NVPTX `.visible .shared` module declarations."""
    ptx = """
.version 7.8
.target sm_90
.address_size 64
.visible .shared .align 128 .u32 shared_counter;
.visible .shared .align 128 .b8 ring[512];
.visible .entry clang_visible_shared()
{
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    mov.u64 %rd0, shared_counter;
    atom.shared.add.u32 %r2, [%rd0], 1;
    mul.wide.u32 %rd1, %r1, 4;
    mov.u64 %rd2, ring;
    add.s64 %rd3, %rd2, %rd1;
    ld.shared.u32 %r3, [%rd3];
    ret;
}
"""
    res = run_cli("audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json", stdin_text=ptx)
    assert res.returncode == 0, res.stderr + res.stdout
    k = json.loads(res.stdout)["kernels"][0]
    assert k["smem_sites_total"] == 2
    assert k["smem_sites_sliced"] == 2
    assert k["smem_atomic_ops"] == 1
    assert k["smem_sites_bank_conflicts"] == 1
    assert k["smem_sites_verified_bcf"] == 1
    assert k["smem_site_reports"][0]["max_way"] == 32
    assert k["smem_site_reports"][1]["bank_conflict_free"] is True
