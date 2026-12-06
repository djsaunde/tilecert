"""
End-to-end regression & verification suite for TileCert v0.2 / v2 issues (#11–#17):
  - #11: Static SMEM/LDS bounds & cross-barrier read-before-write checks (PTX & AMDGPU)
  - #12: AST-linked `--emit-cert` certificates compiled & kernel-checked by `lake env lean`
  - #13: Multi-IV nested loops & ring-buffer `stage % N` symbolic analysis
  - #14: AMD `m0` + `buffer_load ... lds` / `global_load_lds_*` & CDNA4 transpose dataflow
  - #15: CDNA4-aware swizzle synthesis (`tilecert optimize --arch gfx950|cdna34`) + g++ & Lean cert
  - #16: DWARF `.file`/`.loc` source mapping & hot-loop impact ranking (JSON & SARIF)
  - #17: Native `tilecert-lean --baseline` and `tilecert check --baseline` diff-only CI gating
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
TILECERT_CMD = [sys.executable, "-m", "tilecert.cli"]


def _run_lean(args, stdin_text=None):
    assert LEAN_CLI.is_file(), f"Build tilecert-lean first: {LEAN_CLI}"
    return subprocess.run(
        [str(LEAN_CLI)] + args,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )


def _check_lean_file(path: Path):
    import re
    txt = path.read_text()
    stripped = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    stripped = "\n".join(ln.split("--")[0] for ln in stripped.splitlines())
    for forbidden in ("sorry", "admit", "native_decide"):
        assert not re.search(rf"\b{forbidden}\b", stripped), f"Forbidden token '{forbidden}' in emitted cert {path}"
    ns_m = re.search(r"^namespace\s+([A-Za-z0-9_.]+)", stripped, flags=re.M)
    ns_prefix = f"{ns_m.group(1)}." if ns_m else ""
    thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.M)
    assert thms, f"No theorems found in emitted cert {path}"
    check_path = path.with_suffix(".axiom_check.lean")
    axiom_cmds = "\n".join(f"#print axioms {ns_prefix}{t}" for t in thms)
    check_path.write_text(txt + "\n" + axiom_cmds + "\n")
    r = subprocess.run(
        ["lake", "env", "lean", str(check_path)],
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )
    assert r.returncode == 0, f"lake env lean failed on {path}:\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for ln in r.stdout.splitlines():
        if "depends on axioms:" in ln:
            axs = {a.strip() for a in ln.split("[", 1)[1].split("]", 1)[0].split(",") if a.strip()}
            assert axs <= allowed, f"Unexpected non-standard axioms in {path}: {axs - allowed}\n{ln}"


# ---------------------------------------------------------------------------
# Issue #11: Static SMEM/LDS bounds & cross-barrier uninitialized reads
# ---------------------------------------------------------------------------


def test_issue11_ptx_smem_oob_write_and_fixed(tmp_path):
    # ThunderKittens#226-style 1 KB OOB shared write past 1024B static buffer
    oob_ptx = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry oob_smem_kernel() {
    .shared .align 16 .b8 smem_tile[1024];
    .reg .u32 %tid, %off, %addr;
    .reg .u32 %r<4>;
    mov.u32 %tid, %tid.x;
    mul.lo.u32 %off, %tid, 16;
    add.u32 %addr, %off, 1024;
    st.shared.v4.u32 [%addr], {%r0, %r1, %r2, %r3};
    ret;
}
"""
    r_oob = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=oob_ptx)
    assert r_oob.returncode == 1, f"expected OOB fail:\n{r_oob.stdout}\n{r_oob.stderr}"
    data = json.loads(r_oob.stdout)
    k = data["kernels"][0]
    assert k["smem_bounds_violations"] >= 1, data
    assert any(not s["bounds_ok"] for s in k["smem_site_reports"]), data

    # Fixed version stays strictly within [0, 512) <= 1024
    ok_ptx = oob_ptx.replace("add.u32 %addr, %off, 1024;", "add.u32 %addr, %off, 0;")
    r_ok = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=ok_ptx)
    assert r_ok.returncode == 0, f"expected clean pass:\n{r_ok.stdout}\n{r_ok.stderr}"
    data_ok = json.loads(r_ok.stdout)
    k_ok = data_ok["kernels"][0]
    assert k_ok["smem_bounds_violations"] == 0, data_ok
    assert all(s["bounds_ok"] for s in k_ok["smem_site_reports"]), data_ok


def test_issue11_ptx_smem_uninit_read_after_bar_sync():
    # Writes [0..127], syncs, reads unwritten [256..383]
    uninit_ptx = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry uninit_smem_kernel() {
    .shared .align 16 .b8 smem_buf[512];
    .reg .u32 %tid, %off, %raddr, %val;
    mov.u32 %tid, %tid.x;
    mul.lo.u32 %off, %tid, 4;
    st.shared.u32 [%off], %val;
    bar.sync 0;
    add.u32 %raddr, %off, 256;
    ld.shared.u32 %val, [%raddr];
    ret;
}
"""
    r_bad = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=uninit_ptx)
    assert r_bad.returncode == 1, f"expected uninit read fail:\n{r_bad.stdout}\n{r_bad.stderr}"
    k_bad = json.loads(r_bad.stdout)["kernels"][0]
    assert k_bad["smem_uninit_reads"] >= 1, k_bad
    assert any(s["uninit_read"] for s in k_bad["smem_site_reports"]), k_bad

    # Fixed version initializes [256..383] before bar.sync
    fixed_ptx = uninit_ptx.replace(
        "bar.sync 0;",
        "add.u32 %raddr, %off, 256;\n    st.shared.u32 [%raddr], %val;\n    bar.sync 0;",
    )
    r_ok = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=fixed_ptx)
    assert r_ok.returncode == 0, f"expected clean pass:\n{r_ok.stdout}\n{r_ok.stderr}"
    k_ok = json.loads(r_ok.stdout)["kernels"][0]
    assert k_ok["smem_uninit_reads"] == 0, k_ok


def test_issue11_amd_lds_uninit_read_aiter_9318_and_oob():
    # Exact ROCm/aiter#9318 BK=256 pattern: writes only smem[0..127] (0..511B),
    # s_barrier, then reads unwritten smem[128..255] (512..767B)
    uninit_asm = """.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text
.globl gdr_bk256_uninit
gdr_bk256_uninit:
    v_lshlrev_b32_e32 v1, 3, v0
    ds_write_b64 v1, v[2:3]
    s_barrier
    v_lshlrev_b32_e32 v4, 2, v0
    ds_read_b32 v5, v4 offset:512
    s_endpgm
.amdhsa_kernel gdr_bk256_uninit
    .amdhsa_group_segment_fixed_size 1024
.end_amdhsa_kernel
"""
    r_bad = _run_lean(["audit-amdgpu", "-", "--arch", "gfx942", "--json"], stdin_text=uninit_asm)
    assert r_bad.returncode == 1, f"expected uninit LDS fail:\n{r_bad.stdout}\n{r_bad.stderr}"
    k_bad = json.loads(r_bad.stdout)["kernels"][0]
    assert k_bad["lds_uninit_reads"] >= 1, k_bad
    assert any(s["uninit_read"] for s in k_bad["lds_site_reports"]), k_bad

    # Fixed version writes upper half [512..1023] before s_barrier
    fixed_asm = uninit_asm.replace(
        "s_barrier",
        "ds_write_b64 v1, v[2:3] offset:512\n    s_barrier",
    )
    r_ok = _run_lean(["audit-amdgpu", "-", "--arch", "gfx942", "--json"], stdin_text=fixed_asm)
    assert r_ok.returncode == 0, f"expected clean pass:\n{r_ok.stdout}\n{r_ok.stderr}"
    k_ok = json.loads(r_ok.stdout)["kernels"][0]
    assert k_ok["lds_uninit_reads"] == 0, k_ok
    assert k_ok["lds_bounds_violations"] == 0, k_ok

    # OOB LDS access past 256B fixed segment
    oob_asm = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl lds_oob_kernel
lds_oob_kernel:
    v_lshlrev_b32_e32 v1, 4, v0
    ds_write_b128 v1, v[4:7]
    s_endpgm
.amdhsa_kernel lds_oob_kernel
    .amdhsa_group_segment_fixed_size 256
.end_amdhsa_kernel
"""
    r_oob = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--json"], stdin_text=oob_asm)
    assert r_oob.returncode == 1, f"expected LDS OOB fail:\n{r_oob.stdout}\n{r_oob.stderr}"
    k_oob = json.loads(r_oob.stdout)["kernels"][0]
    assert k_oob["lds_bounds_violations"] >= 1, k_oob
    assert any(not s["bounds_ok"] for s in k_oob["lds_site_reports"]), k_oob


# ---------------------------------------------------------------------------
# Issue #12: AST-linked `--emit-cert` verified by `lake env lean`
# ---------------------------------------------------------------------------


def test_issue12_ptx_and_amd_emit_cert_compiles_with_lean(tmp_path):
    ptx_src = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry cert_clean_ptx() {
    .shared .align 16 .b8 buf[512];
    .reg .u32 %tid, %addr;
    .reg .u32 %r<4>;
    mov.u32 %tid, %tid.x;
    mul.lo.u32 %addr, %tid, 16;
    ld.shared.v4.u32 {%r0, %r1, %r2, %r3}, [%addr];
    ret;
}
"""
    ptx_cert = tmp_path / "PtxAstCert.lean"
    r_ptx = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--emit-cert", str(ptx_cert)], stdin_text=ptx_src)
    assert r_ptx.returncode == 0, f"{r_ptx.stdout}\n{r_ptx.stderr}"
    ptx_cert_txt = ptx_cert.read_text()
    assert "import TileCert.Isa.Soundness" in ptx_cert_txt
    assert "ptx_ast_cert_theorem" in ptx_cert_txt
    _check_lean_file(ptx_cert)

    amd_src = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl cert_clean_amd
cert_clean_amd:
    v_lshlrev_b32_e32 v1, 4, v0
    ds_read_b128 v[4:7], v1
    s_endpgm
.amdhsa_kernel cert_clean_amd
    .amdhsa_group_segment_fixed_size 2048
.end_amdhsa_kernel
"""
    amd_cert = tmp_path / "AmdAstCert.lean"
    r_amd = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--emit-cert", str(amd_cert)], stdin_text=amd_src)
    assert r_amd.returncode == 0, f"{r_amd.stdout}\n{r_amd.stderr}"
    amd_cert_txt = amd_cert.read_text()
    assert "import TileCert.Isa.Soundness" in amd_cert_txt
    assert "amd_ast_cert_theorem" in amd_cert_txt
    _check_lean_file(amd_cert)

    # Explicit `(base : Nat) (hBase : base % 128 = 0)` hypothesis when a dynamic 128B-aligned base pointer is used
    ptx_base_src = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry cert_aligned_base(.param .u32 smem_base) {
    .shared .align 128 .b8 buf[4096];
    .reg .u32 %tid, %base, %off, %addr;
    .reg .u32 %r<4>;
    mov.u32 %tid, %tid.x;
    ld.param.u32 %base, [smem_base];
    shl.b32 %off, %tid, 4;
    add.u32 %addr, %base, %off;
    ld.shared.v4.u32 {%r0, %r1, %r2, %r3}, [%addr];
    ret;
}
"""
    base_cert = tmp_path / "PtxBaseCert.lean"
    r_base = _run_lean(
        ["audit-ptx", "-", "--arch", "sm_90a", "--align-arg", "smem_base:128", "--strict", "--emit-cert", str(base_cert)],
        stdin_text=ptx_base_src,
    )
    assert r_base.returncode == 0, f"{r_base.stdout}\n{r_base.stderr}"
    base_txt = base_cert.read_text()
    assert "(base : Nat) (hBase : base % 128 = 0)" in base_txt, base_txt
    _check_lean_file(base_cert)

    # `--strict` fails closed when an SMEM site uses an unmodeled/unsliced dynamic address
    ptx_unsliced = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry unsliced_dyn(.param .u64 gptr) {
    .shared .align 128 .b8 buf[4096];
    .reg .u64 %rd0;
    .reg .u32 %idx, %val;
    ld.param.u64 %rd0, [gptr];
    ld.global.u32 %idx, [%rd0];
    ld.shared.u32 %val, [%idx];
    ret;
}
"""
    r_lenient = _run_lean(["audit-ptx", "-", "--arch", "sm_90a"], stdin_text=ptx_unsliced)
    assert r_lenient.returncode == 0
    r_strict = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--strict", "--json"], stdin_text=ptx_unsliced)
    assert r_strict.returncode == 1, f"expected --strict to fail closed:\n{r_strict.stdout}"
    assert "strict mode:" in r_strict.stdout


# ---------------------------------------------------------------------------
# Issue #13: Multi-IV nested loops & ring-buffer `stage % N`
# ---------------------------------------------------------------------------


def test_issue13_ptx_and_amd_nested_loop_ring_buffer():
    ptx_nested = """.version 8.5
.target sm_90a
.address_size 64
.visible .entry ptx_nested_ring() {
    .reg .u32 %tid, %k_out, %k_in, %st, %st_off, %in_off, %out_off, %lane_off, %a1, %a2, %addr, %val;
    .reg .pred %p0, %p1;
    mov.u32 %tid, %tid.x;
    mov.u32 %k_out, 0;
OUTER:
    mov.u32 %k_in, 0;
INNER:
    and.b32 %st, %k_in, 3;
    mul.lo.u32 %st_off, %st, 128;
    mul.lo.u32 %in_off, %k_in, 128;
    mul.lo.u32 %out_off, %k_out, 256;
    mul.lo.u32 %lane_off, %tid, 4;
    add.u32 %a1, %lane_off, %in_off;
    add.u32 %a2, %a1, %out_off;
    add.u32 %addr, %a2, %st_off;
    ld.shared.u32 %val, [%addr];
    add.u32 %k_in, %k_in, 1;
    setp.lt.u32 %p0, %k_in, 8;
    @%p0 bra INNER;
    add.u32 %k_out, %k_out, 1;
    setp.lt.u32 %p1, %k_out, 4;
    @%p1 bra OUTER;
    ret;
}
"""
    r_ptx = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=ptx_nested)
    assert r_ptx.returncode == 0, f"{r_ptx.stdout}\n{r_ptx.stderr}"
    k_ptx = json.loads(r_ptx.stdout)["kernels"][0]
    assert k_ptx["smem_sites_verified_bcf"] >= 1, k_ptx
    site = k_ptx["smem_site_reports"][0]
    assert site["loop_depth"] >= 2, site
    assert site["bank_conflict_free"] is True, site

    amd_nested = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl amd_nested_ring
amd_nested_ring:
    s_mov_b32 s4, 0
.LBB0_OUTER:
    s_mov_b32 s5, 0
.LBB0_INNER:
    s_and_b32 s6, s5, 3
    s_lshl_b32 s7, s6, 8
    v_lshlrev_b32_e32 v1, 2, v0
    v_add_u32 v2, s7, v1
    ds_read_b32 v3, v2
    s_add_u32 s5, s5, 1
    s_cbranch_scc1 .LBB0_INNER
    s_add_u32 s4, s4, 1
    s_cbranch_scc1 .LBB0_OUTER
    s_endpgm
.amdhsa_kernel amd_nested_ring
    .amdhsa_group_segment_fixed_size 4096
.end_amdhsa_kernel
"""
    r_amd = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--json"], stdin_text=amd_nested)
    assert r_amd.returncode == 0, f"{r_amd.stdout}\n{r_amd.stderr}"
    k_amd = json.loads(r_amd.stdout)["kernels"][0]
    assert k_amd["lds_sites_verified_bcf"] >= 1, k_amd
    asite = k_amd["lds_site_reports"][0]
    assert asite["loop_depth"] >= 2, asite
    assert asite["stage_mod"] == 4, asite


# ---------------------------------------------------------------------------
# Issue #14: AMD direct-to-LDS (`m0` + `buffer_load ... lds`) & CDNA4 transpose
# ---------------------------------------------------------------------------


def test_issue14_amd_direct_to_lds_and_cdna4_transpose():
    clean_asm = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.text
.globl cdna4_async_lds_and_tr
cdna4_async_lds_and_tr:
    s_mov_b32 m0, 0
    buffer_load_dwordx4 v0, s[0:3], 0 offen lds
    s_barrier
    v_lshlrev_b32_e32 v1, 3, v0
    ds_read_b64_tr_b16 v[4:5], v1
    s_endpgm
.amdhsa_kernel cdna4_async_lds_and_tr
    .amdhsa_group_segment_fixed_size 2048
.end_amdhsa_kernel
"""
    r = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--json"], stdin_text=clean_asm)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    k = json.loads(r.stdout)["kernels"][0]
    assert k["direct_lds_sites_total"] >= 1, k
    assert k["direct_lds_sites_sliced"] >= 1, k
    assert k["lds_bounds_violations"] == 0, k
    assert k["lds_uninit_reads"] == 0, k
    assert any(s["is_direct_lds"] and s["bank_conflict_free"] for s in k["lds_site_reports"]), k
    assert any(s["is_transpose"] and s["bank_conflict_free"] for s in k["lds_site_reports"]), k

    # Direct-to-LDS OOB when m0 = 1536 and buffer_load_dwordx4 writes 64 * 16 = 1024B -> 2560 > 2048
    oob_direct = clean_asm.replace("s_mov_b32 m0, 0", "s_mov_b32 m0, 1536")
    r_oob = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--json"], stdin_text=oob_direct)
    assert r_oob.returncode == 1, f"expected direct-to-LDS OOB fail:\n{r_oob.stdout}\n{r_oob.stderr}"
    k_oob = json.loads(r_oob.stdout)["kernels"][0]
    assert k_oob["lds_bounds_violations"] >= 1, k_oob


# ---------------------------------------------------------------------------
# Issue #15: CDNA4-aware swizzle synthesis + HIP header & Lean cert check
# ---------------------------------------------------------------------------


def test_issue15_cdna4_optimize_emits_compilable_hip_and_lean(tmp_path):
    hpp_out = tmp_path / "cdna4_tile.hpp"
    lean_out = tmp_path / "Cdna4TileCert.lean"
    r = _run_lean([
        "optimize",
        "--rows", "64",
        "--cols", "64",
        "--elem-bytes", "2",
        "--arch", "gfx950",
        "--width", "b128",
        "--name", "Cdna4Tile",
        "--out-hpp", str(hpp_out),
        "--out-lean", str(lean_out),
    ])
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"
    assert "VERIFIED_BCF=true" in r.stdout
    assert "AFTER_STALLS_CDNA4=0" in r.stdout
    assert "Swizzle<3, 4, 3>" not in r.stdout  # Must NOT emit regressing Swizzle<3,4,3> for CDNA4 b128!
    assert hpp_out.is_file() and lean_out.is_file()

    # Check emitted HIP/C++20 header compiles cleanly with g++ -std=c++20 -Wall -Werror
    gpp = shutil.which("g++")
    if gpp:
        cpp_wrapper = tmp_path / "test_include.cpp"
        cpp_wrapper.write_text(f'#include "{hpp_out.name}"\nint main() {{ return Cdna4Tile_offset(1, 0) == 0 ? 1 : 0; }}\n')
        rc = subprocess.run(
            [gpp, "-std=c++20", "-Wall", "-Werror", "-I", str(tmp_path), "-fsyntax-only", str(cpp_wrapper)],
            text=True, capture_output=True,
        )
        assert rc.returncode == 0, f"g++ failed on {hpp_out}:\n{rc.stderr}"

    # Check emitted Lean 4 proof certificate compiles cleanly under `lake env lean`
    _check_lean_file(lean_out)

    # Also test dual cdna3+cdna4 target on 256B rows
    r_dual = _run_lean([
        "optimize",
        "--rows", "64",
        "--cols", "128",
        "--elem-bytes", "2",
        "--arch", "cdna34",
        "--width", "b128",
    ])
    assert r_dual.returncode == 0, f"{r_dual.stdout}\n{r_dual.stderr}"
    assert "AFTER_STALLS_CDNA3=0" in r_dual.stdout
    assert "AFTER_STALLS_CDNA4=0" in r_dual.stdout


# ---------------------------------------------------------------------------
# Issue #16: DWARF `.file`/`.loc` mapping & hot-loop impact ranking
# ---------------------------------------------------------------------------


def test_issue16_dwarf_loc_and_hot_loop_ranking_ptx_and_amd(tmp_path):
    ptx_dwarf = tmp_path / "dwarf_test.ptx"
    ptx_dwarf.write_text(""".version 8.5
.target sm_90a
.address_size 64
.file 1 "kernels/attn_hot.cu"
.visible .entry dwarf_ranked_ptx() {
    .reg .u32 %tid, %k, %addr, %val;
    .reg .pred %p0;
    mov.u32 %tid, %tid.x;
    mul.lo.u32 %addr, %tid, 128;
    mov.u32 %k, 0;
HOT_LOOP:
    .loc 1 88 4
    ld.shared.u32 %val, [%addr];
    add.u32 %k, %k, 1;
    setp.lt.u32 %p0, %k, 8;
    @%p0 bra HOT_LOOP;
    .loc 1 210 4
    st.shared.u32 [%addr], %val;
    ret;
}
""")
    r_ptx = _run_lean(["audit-ptx", str(ptx_dwarf), "--arch", "sm_90a", "--json"])
    k_ptx = json.loads(r_ptx.stdout)["kernels"][0]
    sites = k_ptx["smem_site_reports"]
    hot_site = next(s for s in sites if s["source_line"] == 88)
    epi_site = next(s for s in sites if s["source_line"] == 210)
    assert hot_site["source_file"] == "kernels/attn_hot.cu"
    assert hot_site["impact_tier"] == "hot-loop", hot_site
    assert epi_site["impact_tier"] == "epilogue/init", epi_site
    assert hot_site["priority_score"] > epi_site["priority_score"]

    # Check SARIF propagates file:line and impactTier
    sarif_path = tmp_path / "dwarf.sarif"
    r_cli = subprocess.run(
        TILECERT_CMD + ["check", str(ptx_dwarf), "--arch", "sm_90a", "--sarif", str(sarif_path), "--quiet"],
        text=True, capture_output=True, cwd=str(REPO_ROOT),
    )
    assert r_cli.returncode in (0, 1)
    sarif = json.loads(sarif_path.read_text())
    results = sarif["runs"][0]["results"]
    assert any(
        res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "kernels/attn_hot.cu"
        and res["locations"][0]["physicalLocation"].get("region", {}).get("startLine") == 88
        for res in results
    ), results

    # AMDGPU: MFMA hot loop vs HBM-bound copy kernel
    amd_dwarf = """.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
.file 2 "csrc/kernels/mla/fp8/streaming.cu"
.text
.globl mla_hot_loop
mla_hot_loop:
    v_lshlrev_b32_e32 v1, 7, v0
.LBB0_HOT_K:
    .loc 2 142 8
    ds_read_b32 v2, v1
    v_mfma_f32_16x16x32_fp8_fp8 v[4:7], v[2:3], v[2:3], v[4:7]
    s_cbranch_scc1 .LBB0_HOT_K
    s_endpgm
.globl hbm_copy_loop
hbm_copy_loop:
    v_lshlrev_b32_e32 v1, 7, v0
.LBB1_COPY_K:
    .loc 2 300 4
    global_load_dwordx4 v[4:7], v1, s[0:1]
    global_load_dwordx4 v[8:11], v1, s[0:1]
    global_load_dwordx4 v[12:15], v1, s[0:1]
    ds_read_b32 v2, v1
    s_cbranch_scc1 .LBB1_COPY_K
    s_endpgm
"""
    r_amd = _run_lean(["audit-amdgpu", "-", "--arch", "gfx950", "--json"], stdin_text=amd_dwarf)
    ks = {k["name"]: k for k in json.loads(r_amd.stdout)["kernels"]}
    hot_s = ks["mla_hot_loop"]["lds_site_reports"][0]
    hbm_s = ks["hbm_copy_loop"]["lds_site_reports"][0]
    assert hot_s["source_file"] == "csrc/kernels/mla/fp8/streaming.cu"
    assert hot_s["source_line"] == 142
    assert hot_s["impact_tier"] == "hot-loop", hot_s
    assert hbm_s["impact_tier"] == "likely-hbm-bound", hbm_s
    assert hot_s["priority_score"] > hbm_s["priority_score"]


# ---------------------------------------------------------------------------
# Issue #17: Native `tilecert-lean --baseline` & `tilecert check --baseline`
# ---------------------------------------------------------------------------


def test_issue17_native_and_python_baseline_gating(tmp_path):
    legacy_ptx = tmp_path / "legacy.ptx"
    legacy_ptx.write_text(""".version 8.5
.target sm_90a
.address_size 64
.visible .entry legacy_k() {
    .reg .u32 %tid, %addr, %val;
    mov.u32 %tid, %tid.x;
    mul.lo.u32 %addr, %tid, 128;
    ld.shared.u32 %val, [%addr];
    ret;
}
""")
    base_json = tmp_path / "baseline.json"
    r_gen = _run_lean(["audit-ptx", str(legacy_ptx), "--arch", "sm_90a", "--json"])
    base_json.write_text(r_gen.stdout)

    # Same file against its own baseline -> 0 new findings -> exit 0!
    r_same_lean = _run_lean(["audit-ptx", str(legacy_ptx), "--arch", "sm_90a", "--baseline", str(base_json)])
    assert r_same_lean.returncode == 0, f"{r_same_lean.stdout}\n{r_same_lean.stderr}"

    sarif_clean = tmp_path / "clean_diff.sarif"
    r_same_py = subprocess.run(
        TILECERT_CMD + ["check", str(legacy_ptx), "--arch", "sm_90a", "--baseline", str(base_json), "--sarif", str(sarif_clean)],
        text=True, capture_output=True, cwd=str(REPO_ROOT),
    )
    assert r_same_py.returncode == 0, f"{r_same_py.stdout}\n{r_same_py.stderr}"
    assert json.loads(sarif_clean.read_text())["runs"][0]["results"] == []

    # Introduce a new bank-conflicting store -> exit 1 in BOTH native Lean and Python CLI!
    regressed_ptx = tmp_path / "regressed.ptx"
    regressed_ptx.write_text(legacy_ptx.read_text().replace("ret;", "st.shared.u32 [%addr], %val;\n    ret;"))

    r_reg_lean = _run_lean(["audit-ptx", str(regressed_ptx), "--arch", "sm_90a", "--baseline", str(base_json)])
    assert r_reg_lean.returncode == 1, f"expected regression fail:\n{r_reg_lean.stdout}\n{r_reg_lean.stderr}"

    sarif_reg = tmp_path / "reg_diff.sarif"
    r_reg_py = subprocess.run(
        TILECERT_CMD + ["check", str(regressed_ptx), "--arch", "sm_90a", "--baseline", str(base_json), "--sarif", str(sarif_reg)],
        text=True, capture_output=True, cwd=str(REPO_ROOT),
    )
    assert r_reg_py.returncode == 1, f"expected regression fail:\n{r_reg_py.stdout}\n{r_reg_py.stderr}"
    reg_results = json.loads(sarif_reg.read_text())["runs"][0]["results"]
    assert len(reg_results) == 1, reg_results
