"""Tests for Layers 1-3 of Symbolic / Parametric GPU Shared-Memory Verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")


def _run_lean(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([LEAN_CLI] + args, cwd=REPO_ROOT, text=True, capture_output=True)


def _run_py_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(REPO_ROOT, "python") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "tilecert.cli"] + args,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        env=env,
    )


def _check_lean_cert(cert_path: Path) -> None:
    r = subprocess.run(
        ["lake", "env", "lean", str(cert_path)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    assert r.returncode == 0, f"Lean cert failed to typecheck:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"


# ---------------------------------------------------------------------------
# Layer 1: Parametric Swizzle Grid Verification & Symbolic Stride Preconditions
# ---------------------------------------------------------------------------


def test_layer1_quack_uncapped_vs_capped_grid(tmp_path: Path):
    # Uncapped quack Hadamard swizzle must fail at N=16384 (Swizzle<6,4,5>, |S| < B)
    r_bad = _run_lean(["check-parametric", "--preset", "quack-uncapped", "--json"])
    assert r_bad.returncode == 1
    doc_bad = json.loads(r_bad.stdout)
    assert doc_bad["verified"] is False
    ce = doc_bad["counterexample"]
    assert ce is not None
    assert ce["param_n"] == 16384
    assert ce["swizzle"] == "Swizzle<4,4,3>"
    assert ce["reason"] == "non_bijective_swizzle"

    # Capped quack swizzle (bit_shift <= 5) passes all 9 grid points N=256..65536 and emits a Lean cert
    cert = tmp_path / "quack_capped_cert.lean"
    r_ok = _run_lean(["check-parametric", "--preset", "quack-capped", "--json", "--emit-cert", str(cert), "--name", "quack_ok"])
    assert r_ok.returncode == 0, r_ok.stderr
    doc_ok = json.loads(r_ok.stdout)
    assert doc_ok["verified"] is True
    assert doc_ok["points_checked"] == 9
    assert doc_ok["counterexample"] is None
    _check_lean_cert(cert)


def test_layer1_stride_param_preconditions_nvidia_and_amd():
    # NVIDIA b32 byte stride -> stride % 8 == 4
    r32 = _run_lean(["check-parametric", "--stride-param", "stride", "--arch", "sm90", "--width", "b32", "--json"])
    assert r32.returncode == 0
    d32 = json.loads(r32.stdout)
    assert d32["verdict"] == "CONDITIONAL_BCF"
    assert d32["precondition"] == "stride % 8 == 4"

    # NVIDIA b64 byte stride -> stride % 16 == 8
    r64 = _run_lean(["check-parametric", "--stride-param", "stride", "--arch", "sm90", "--width", "b64", "--json"])
    assert r64.returncode == 0
    d64 = json.loads(r64.stdout)
    assert d64["verdict"] == "CONDITIONAL_BCF"
    assert d64["precondition"] == "stride % 16 == 8"

    # NVIDIA b128 byte stride -> stride % 32 == 16
    r128 = _run_lean(["check-parametric", "--stride-param", "stride", "--arch", "sm90", "--width", "b128", "--json"])
    assert r128.returncode == 0
    d128 = json.loads(r128.stdout)
    assert d128["verdict"] == "CONDITIONAL_BCF"
    assert d128["precondition"] == "stride % 32 == 16"

    # Float-element stride (elemBytes=4) under b128 (llama.cpp#34262 nbatch_K): nbatch % 8 == 4
    r_llama = _run_lean([
        "check-parametric", "--stride-param", "nbatch", "--arch", "sm90",
        "--width", "b128", "--elem-bytes", "4", "--json",
    ])
    assert r_llama.returncode == 0
    d_llama = json.loads(r_llama.stdout)
    assert d_llama["verdict"] == "CONDITIONAL_BCF"
    assert d_llama["precondition"] == "nbatch % 8 == 4"

    # AMD CDNA4 b128 byte stride (64 banks, modulus 256)
    r_amd = _run_lean(["check-parametric", "--stride-param", "stride", "--arch", "cdna4", "--width", "b128", "--json"])
    assert r_amd.returncode == 0
    d_amd = json.loads(r_amd.stdout)
    assert d_amd["modulus"] == 256
    assert d_amd["verdict"] == "CONDITIONAL_BCF"
    assert d_amd["precondition"] == "stride % 32 == 16"


# ---------------------------------------------------------------------------
# Layer 2: Automatic Symbolic Runtime Parameter Discovery in NVPTX & AMDGPU
# ---------------------------------------------------------------------------


def test_layer2_ptx_runtime_param_discovery_and_forall_cert(tmp_path: Path):
    ptx = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry param_stride_kernel(
    .param .u32 param_stride
) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    .reg .v4 .b32 %v<2>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [param_stride];
    mul.lo.u32 %r3, %r1, %r2;
    ld.shared.u32 %r4, [%r3];
    ld.shared.v4.u32 {%r5, %r6, %r7, %r0}, [%r3];
    ret;
}
"""
    ptx_file = tmp_path / "param_stride.ptx"
    cert_file = tmp_path / "param_stride_cert.lean"
    ptx_file.write_text(ptx)

    r = _run_lean(["audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json", "--emit-cert", str(cert_file)])
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert len(doc["kernels"]) == 1
    k = doc["kernels"][0]
    psites = k["parametric_sites"]
    assert len(psites) == 2

    by_op = {s["opcode"]: s for s in psites}
    s32 = by_op["ld.shared.u32"]
    assert s32["param_name"] == "param_stride"
    assert s32["verdict"] == "CONDITIONAL_BCF"
    assert s32["precondition"] == "param_stride % 8 == 4"
    assert s32["worst_way"] == 32

    s128 = by_op["ld.shared.v4.u32"]
    assert s128["param_name"] == "param_stride"
    assert s128["verdict"] == "CONDITIONAL_BCF"
    assert s128["precondition"] == "param_stride % 32 == 16"
    assert s128["worst_way"] == 8

    # The emitted certificate must contain universal `∀` theorems and typecheck cleanly in Lean 4
    cert_txt = cert_file.read_text()
    assert "nvidia_col_stride_b32_bcf_iff" in cert_txt
    assert "nvidia_col_stride_b128_bcf" in cert_txt
    _check_lean_cert(cert_file)


def test_layer2_ptx_element_stride_discovery(tmp_path: Path):
    # Runtime element stride (`float*` shifted by 2 = *4B) accessed via ld.shared.v4.u32 (b128)
    ptx = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry elem_stride_kernel(
    .param .u32 param_nbatch
) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [param_nbatch];
    mul.lo.u32 %r3, %r1, %r2;
    shl.b32 %r4, %r3, 2;
    ld.shared.v4.u32 {%r5, %r6, %r7, %r0}, [%r4];
    ret;
}
"""
    ptx_file = tmp_path / "elem_stride.ptx"
    ptx_file.write_text(ptx)

    r = _run_lean(["audit-ptx", str(ptx_file), "--arch", "sm_90a", "--json"])
    assert r.returncode == 0, r.stderr
    psites = json.loads(r.stdout)["kernels"][0]["parametric_sites"]
    assert len(psites) == 1
    assert psites[0]["verdict"] == "CONDITIONAL_BCF"
    assert psites[0]["precondition"] == "param_nbatch % 8 == 4"


def test_layer2_amdgpu_kernarg_param_discovery_and_cert(tmp_path: Path):
    asm = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tamd_param_stride
\t.type\tamd_param_stride,@function
amd_param_stride:
\ts_load_dword s2, s[0:1], 0x10
\ts_waitcnt lgkmcnt(0)
\tv_mul_lo_u32 v1, v0, s2
\tds_read_b128 v[4:7], v1
\ts_endpgm
"""
    asm_file = tmp_path / "amd_param.s"
    cert_file = tmp_path / "amd_param_cert.lean"
    asm_file.write_text(asm)

    r = _run_lean(["audit-amdgpu", str(asm_file), "--arch", "gfx950", "--json", "--emit-cert", str(cert_file)])
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert len(doc["kernels"]) == 1
    psites = doc["kernels"][0]["parametric_sites"]
    assert len(psites) == 1
    ps = psites[0]
    assert ps["param_name"] == "kernarg_0x10"
    assert ps["modulus"] == 256
    assert ps["verdict"] == "CONDITIONAL_BCF"
    assert ps["precondition"] == "kernarg_0x10 % 32 == 16"
    _check_lean_cert(cert_file)


# ---------------------------------------------------------------------------
# Layer 3: Verified Parametric Rewrite Synthesis (Lean Certs + C++20 Headers)
# ---------------------------------------------------------------------------


def test_layer3_optimize_parametric_pad_and_swizzle_certs_and_cpp20(tmp_path: Path):
    pad_cert = tmp_path / "pad_sm90_b128.lean"
    pad_hpp = tmp_path / "pad_sm90_b128.hpp"
    r_pad = _run_py_cli([
        "optimize-parametric",
        "--kind", "pad",
        "--arch", "sm90",
        "--width", "b128",
        "--elem-bytes", "4",
        "--name", "sm90_f32_b128",
        "--emit-cert", str(pad_cert),
        "--out-hpp", str(pad_hpp),
        "--json",
    ])
    assert r_pad.returncode == 0, r_pad.stderr
    d_pad = json.loads(r_pad.stdout)
    assert d_pad["synthesized"] is True
    assert d_pad["pad_elems"] == 4
    assert d_pad["pad_bytes"] == 16
    assert d_pad["all_clean"] is True
    _check_lean_cert(pad_cert)

    sw_cert = tmp_path / "swizzle_sm90_b128.lean"
    sw_hpp = tmp_path / "swizzle_sm90_b128.hpp"
    r_sw = _run_py_cli([
        "optimize", "--parametric",
        "--kind", "swizzle",
        "--arch", "sm90",
        "--width", "b128",
        "--min-log-row", "7",
        "--max-log-row", "10",
        "--name", "sm90_sw",
        "--emit-cert", str(sw_cert),
        "--out-hpp", str(sw_hpp),
        "--json",
    ])
    assert r_sw.returncode == 0, r_sw.stderr
    d_sw = json.loads(r_sw.stdout)
    assert d_sw["synthesized"] is True
    assert d_sw["b_cap"] == 3
    assert d_sw["m_base"] == 4
    assert d_sw["s_min"] == 3
    assert d_sw["verified_points"] == 4
    _check_lean_cert(sw_cert)

    # Compile and execute BOTH exported C++20 headers with g++ -std=c++20 -Wall -Werror
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not available")
    driver = tmp_path / "test_param_headers.cpp"
    driver.write_text(f"""
#include "{pad_hpp.name}"
#include "{sw_hpp.name}"
#include <cassert>

static_assert(sm90_f32_b128_pad_elems<28>() == 0, "nbatch=28 (DKQ=112) must NOT be padded");
static_assert(sm90_f32_b128_padded_cols<28>() == 28);
static_assert(sm90_f32_b128_pad_elems<32>() == 4, "nbatch=32 (128B) must be padded by +4 floats");
static_assert(sm90_f32_b128_padded_cols<32>() == 36);

static_assert(sm90_sw_swizzle_params<7>::B == 3 && sm90_sw_swizzle_params<7>::M == 4 && sm90_sw_swizzle_params<7>::S == 3);
static_assert(sm90_sw_swizzle_params<8>::S == 4);
static_assert(sm90_sw_swizzle_params<10>::S == 6);
static_assert(sm90_sw_swizzle_bytes<7>(sm90_sw_swizzle_bytes<7>(0x150u)) == 0x150u, "Swizzle must be an involution");

int main() {{
  for (uint32_t x = 0; x < 4096; x += 16) {{
    assert(sm90_sw_swizzle_bytes<7>(sm90_sw_swizzle_bytes<7>(x)) == x);
    assert(sm90_sw_swizzle_bytes<9>(sm90_sw_swizzle_bytes<9>(x)) == x);
  }}
  return 0;
}}
""")
    bin_path = tmp_path / "test_param_headers"
    rc = subprocess.run(
        [gpp, "-std=c++20", "-Wall", "-Werror", "-I", str(tmp_path), str(driver), "-o", str(bin_path)],
        text=True,
        capture_output=True,
    )
    assert rc.returncode == 0, f"g++ failed:\n{rc.stderr}"
    rx = subprocess.run([str(bin_path)], text=True, capture_output=True)
    assert rx.returncode == 0, rx.stderr


# ---------------------------------------------------------------------------
# Gap-Closing Tests: Grid File, Periodicity Guard, 2-Param, Loop-IV, AMD CFG/∀,
# SARIF + L2->L3 Fixes, Compare Regression, Unbounded ∀ Swizzles, Dual-Arch GF(2)
# ---------------------------------------------------------------------------


def test_layer1_custom_grid_file_verified_and_counterexample(tmp_path: Path):
    good_grid = tmp_path / "good_grid.json"
    good_grid.write_text(json.dumps({
        "arch": "sm90",
        "width": "b128",
        "points": [
            {"param_n": 128, "param_sub": 7, "B": 3, "M": 4, "S": 3, "row_bytes": 128},
            {"param_n": 256, "param_sub": 8, "B": 3, "M": 4, "S": 4, "row_bytes": 256},
            {"param_n": 512, "param_sub": 9, "B": 3, "M": 4, "S": 5, "row_bytes": 512},
        ],
    }))
    cert = tmp_path / "custom_grid_cert.lean"
    r_ok = _run_lean(["check-parametric", "--grid-file", str(good_grid), "--json", "--emit-cert", str(cert), "--name", "custom_ok"])
    assert r_ok.returncode == 0, r_ok.stderr
    d_ok = json.loads(r_ok.stdout)
    assert d_ok["verified"] is True
    assert d_ok["points_checked"] == 3
    _check_lean_cert(cert)

    bad_grid = tmp_path / "bad_grid.json"
    bad_grid.write_text(json.dumps({
        "arch": "sm90",
        "width": "b128",
        "points": [
            {"param_n": 128, "B": 3, "M": 4, "S": 3, "row_bytes": 128},
            {"param_n": 16384, "B": 4, "M": 4, "S": 3, "row_bytes": 16384},
        ],
    }))
    r_bad = _run_lean(["check-parametric", "--grid-file", str(bad_grid), "--json"])
    assert r_bad.returncode == 1
    d_bad = json.loads(r_bad.stdout)
    assert d_bad["verified"] is False
    assert d_bad["counterexample"]["param_n"] == 16384
    assert d_bad["counterexample"]["reason"] == "non_bijective_swizzle"


def test_layer2_ptx_periodicity_guard_2param_and_sarif_fix(tmp_path: Path):
    # 1. Non-periodic op (shr.u32) on param -> periodicity_proved must be False and NO ∀ theorem emitted
    nonper_ptx = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry nonper_k(.param .u32 p_n) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_n];
    shr.u32 %r3, %r2, 4;
    mul.lo.u32 %r4, %r1, %r3;
    shl.b32 %r5, %r4, 2;
    ld.shared.u32 %r6, [%r5];
    ret;
}
"""
    f_np = tmp_path / "nonper.ptx"
    c_np = tmp_path / "nonper_cert.lean"
    f_np.write_text(nonper_ptx)
    r_np = _run_lean(["audit-ptx", str(f_np), "--arch", "sm_90a", "--json", "--emit-cert", str(c_np)])
    assert r_np.returncode == 0, r_np.stderr
    ps_np = json.loads(r_np.stdout)["kernels"][0]["parametric_sites"]
    assert len(ps_np) == 1
    assert ps_np[0]["periodicity_proved"] is False
    assert "bounded sample" in ps_np[0]["precondition"]
    assert "nvidia_col_stride" not in c_np.read_text()

    # 2. Two runtime parameters (stride + uniform base offset) -> independent of base offset!
    two_ptx = """.version 8.7
.target sm_90a
.address_size 64
.visible .entry two_param_k(.param .u32 p_stride, .param .u32 p_off) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<10>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_stride];
    ld.param.u32 %r3, [p_off];
    mul.lo.u32 %r4, %r1, %r2;
    add.u32 %r5, %r4, %r3;
    ld.shared.u32 %r6, [%r5];
    ret;
}
"""
    f_2p = tmp_path / "two_param.ptx"
    f_2p.write_text(two_ptx)
    r_2p = _run_lean(["audit-ptx", str(f_2p), "--arch", "sm_90a", "--json"])
    assert r_2p.returncode == 0, r_2p.stderr
    ps_2p = json.loads(r_2p.stdout)["kernels"][0]["parametric_sites"]
    assert len(ps_2p) == 1
    assert ps_2p[0]["param_name"] == "p_stride"
    assert ps_2p[0]["param2_name"] == "p_off"
    assert ps_2p[0]["periodicity_proved"] is True
    assert "p_stride % 8 == 4" in ps_2p[0]["precondition"]
    assert "independent of p_off" in ps_2p[0]["precondition"]

    # 3. SARIF + --suggest-fix (Layer 2 -> Layer 3 bridge)
    r_sarif = _run_lean(["audit-ptx", str(f_2p), "--arch", "sm_90a", "--format", "sarif", "--suggest-fix"])
    assert r_sarif.returncode == 0, r_sarif.stderr
    sarif = json.loads(r_sarif.stdout)
    results = sarif["runs"][0]["results"]
    assert any(res["ruleId"] == "tilecert/parametric-bank-conflict" and "parametric fix:" in res["message"]["text"] for res in results)


def test_layer2_amdgpu_dwordx4_cfg_join_and_universal_forall_cert(tmp_path: Path):
    asm = """\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tamd_dwordx4_join
\t.type\tamd_dwordx4_join,@function
amd_dwordx4_join:
\ts_load_dwordx4 s[4:7], s[0:1], 0x20
\ts_waitcnt lgkmcnt(0)
\tv_mul_lo_u32 v2, v0, s4
\ts_cbranch_scc0 .Ljoin
\ts_nop 0
.Ljoin:
\tds_read_b128 v[4:7], v2
\ts_endpgm
"""
    asm_file = tmp_path / "amd_dwordx4.s"
    cert_file = tmp_path / "amd_dwordx4_cert.lean"
    asm_file.write_text(asm)

    r = _run_lean(["audit-amdgpu", str(asm_file), "--arch", "gfx950", "--json", "--emit-cert", str(cert_file)])
    assert r.returncode == 0, r.stderr
    ps = json.loads(r.stdout)["kernels"][0]["parametric_sites"]
    assert len(ps) == 1
    assert ps[0]["param_name"] == "kernarg_0x20"
    assert ps[0]["periodicity_proved"] is True
    assert ps[0]["precondition"] == "kernarg_0x20 % 32 == 16"

    # Must emit universal ∀ theorem using amd_cdna4_col_stride_b128_bcf (not just concrete witness!)
    cert_txt = cert_file.read_text()
    assert "amd_cdna4_col_stride_b128_bcf" in cert_txt
    _check_lean_cert(cert_file)


def test_layer3_amd_forall_pad_unbounded_swizzle_and_dual_arch_gf2(tmp_path: Path):
    # 1. AMD dual-arch CDNA3+CDNA4 universal ∀ cols padding cert
    amd_pad_cert = tmp_path / "amd_pad_cdna34.lean"
    r_ap = _run_lean([
        "optimize-parametric", "--kind", "pad", "--arch", "cdna3And4",
        "--width", "b128", "--elem-bytes", "4", "--name", "cdna34_pad",
        "--emit-cert", str(amd_pad_cert), "--json",
    ])
    assert r_ap.returncode == 0, r_ap.stderr
    assert "amd_cdna3_col_stride_b128_bcf" in amd_pad_cert.read_text()
    assert "amd_cdna4_col_stride_b128_bcf" in amd_pad_cert.read_text()
    _check_lean_cert(amd_pad_cert)

    # 2. Unbounded ∀ logRowB swizzle cert on NVIDIA SM90 AND ldmatrix access pattern
    unb_cert = tmp_path / "sw_unbounded.lean"
    r_sw = _run_lean([
        "optimize-parametric", "--kind", "swizzle", "--arch", "sm90",
        "--width", "b128", "--min-log-row", "7", "--max-log-row", "9",
        "--name", "sm90_unb", "--emit-cert", str(unb_cert), "--json",
    ])
    assert r_sw.returncode == 0, r_sw.stderr
    assert "nvidia_swizzle_b128_forall_logRowB" in unb_cert.read_text()
    _check_lean_cert(unb_cert)

    r_ldm = _run_lean([
        "optimize-parametric", "--kind", "swizzle", "--arch", "sm90",
        "--width", "b128", "--access-pattern", "ldmatrix",
        "--min-log-row", "7", "--max-log-row", "9", "--json",
    ])
    assert r_ldm.returncode == 0, r_ldm.stderr
    d_ldm = json.loads(r_ldm.stdout)
    assert d_ldm["synthesized"] is True
    assert d_ldm["access_pattern"] == "ldmatrix"

    # 3. Dual-arch CDNA3+CDNA4 GF(2) XOR parametric synthesis + Lean cert + C++20 header
    gf2_cert = tmp_path / "cdna34_gf2.lean"
    gf2_hpp = tmp_path / "cdna34_gf2.hpp"
    r_gf2 = _run_lean([
        "optimize-parametric", "--kind", "gf2", "--arch", "cdna3And4",
        "--width", "b128", "--min-log-row", "8", "--max-log-row", "10",
        "--name", "cdna34_xor", "--emit-cert", str(gf2_cert), "--out-hpp", str(gf2_hpp), "--json",
    ])
    assert r_gf2.returncode == 0, r_gf2.stderr
    d_gf2 = json.loads(r_gf2.stdout)
    assert d_gf2["synthesized"] is True
    assert d_gf2["verified_points"] == 3
    _check_lean_cert(gf2_cert)

    gpp = shutil.which("g++")
    if gpp is not None:
        drv = tmp_path / "test_gf2.cpp"
        drv.write_text(f"""
#include "{gf2_hpp.name}"
#include <cassert>
static_assert(cdna34_xor_gf2_swizzle_bytes<8>(cdna34_xor_gf2_swizzle_bytes<8>(0x350u)) == 0x350u);
int main() {{
  for (uint32_t x = 0; x < 4096; x += 16)
    assert(cdna34_xor_gf2_swizzle_bytes<9>(cdna34_xor_gf2_swizzle_bytes<9>(x)) == x);
  return 0;
}}
""")
        out_bin = tmp_path / "test_gf2"
        rc = subprocess.run([gpp, "-std=c++20", "-Wall", "-Werror", "-I", str(tmp_path), str(drv), "-o", str(out_bin)], text=True, capture_output=True)
        assert rc.returncode == 0, rc.stderr
        assert subprocess.run([str(out_bin)], text=True, capture_output=True).returncode == 0


def test_compare_flags_parametric_regression(tmp_path: Path):
    good = tmp_path / "before.ptx"
    bad = tmp_path / "after.ptx"
    good.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_param(.param .u32 p_s) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_s];
    mul.lo.u32 %r3, %r1, %r2;
    ld.shared.u32 %r4, [%r3];
    ret;
}
""")
    # Introducing `* 8` makes stride always a multiple of 8B -> ALWAYS_CONFLICT for every p_s
    bad.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_param(.param .u32 p_s) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_s];
    shl.b32 %r5, %r2, 3;
    mul.lo.u32 %r3, %r1, %r5;
    ld.shared.u32 %r4, [%r3];
    ret;
}
""")
    r = _run_py_cli(["compare", str(good), str(bad), "--arch", "sm_90a", "--json"])
    assert r.returncode == 1
    rep = json.loads(r.stdout)
    assert rep["passed"] is False
    assert any("PARAMETRIC REGRESSION" in msg for msg in rep["regressions"])


def test_real_clang_compiled_cuda_and_hip_dynamic_kernels(tmp_path: Path):
    if shutil.which("clang++") is None:
        pytest.skip("clang++ not available")

    cu = tmp_path / "dyn_kernel.cu"
    cu.write_text("""
extern __shared__ float smem[];

__global__ void dyn_col_load_f32(float* out, int stride) {
    int tid = threadIdx.x;
    out[tid] = smem[tid * stride];
}

__global__ void dyn_col_load_f4(float4* out, int stride_f4) {
    int tid = threadIdx.x;
    float4* s4 = reinterpret_cast<float4*>(smem);
    out[tid] = s4[tid * stride_f4];
}

__global__ void dyn_two_param(float* out, int stride, int base_off) {
    int tid = threadIdx.x;
    out[tid] = smem[base_off + tid * stride];
}
""")
    cu_json = tmp_path / "cu_audit.json"
    rc = _run_py_cli(["audit-cuda", str(cu), "--arch", "sm_90a", "--json", str(cu_json)])
    assert rc.returncode == 0, rc.stderr
    cu_doc = json.loads(cu_json.read_text())
    cu_kernels = {k["name"]: k for f in cu_doc.get("files", [cu_doc]) for k in f.get("kernels", [])}
    assert len(cu_kernels) == 3
    for kname, k in cu_kernels.items():
        psites = k.get("parametric_sites") or []
        assert len(psites) >= 1, f"expected >= 1 parametric site in {kname}, got {psites}"
        assert all(ps["periodicity_proved"] is True for ps in psites)
        if "load_f32" in kname:
            assert len(psites) == 1
            assert psites[0]["verdict"] == "CONDITIONAL_BCF"
            assert "% 2 == 1" in psites[0]["precondition"]
        elif "two_param" in kname:
            assert len(psites) == 1
            assert psites[0]["verdict"] == "CONDITIONAL_BCF"
            assert psites[0]["param2_name"] is not None
            assert "independent of" in psites[0]["precondition"]
        else:
            # Depending on clang++ version, float4 load emits 1x ld.shared.v4 (CONDITIONAL_BCF)
            # or 2x ld.shared.u64 (ALWAYS_CONFLICT on 16B stride).
            assert psites[0]["verdict"] in ("CONDITIONAL_BCF", "ALWAYS_CONFLICT")

    hip = tmp_path / "dyn_kernel.hip"
    hip.write_text("""
__shared__ float lds[4096];

__global__ void hip_dyn_col_f32(float* out, int stride) {
    int tid = threadIdx.x;
    out[tid] = lds[tid * stride];
}

__global__ void hip_dyn_col_f4(float4* out, int stride_f4) {
    int tid = threadIdx.x;
    float4* l4 = reinterpret_cast<float4*>(lds);
    out[tid] = l4[tid * stride_f4];
}
""")
    hip_json = tmp_path / "hip_audit.json"
    rh = _run_py_cli(["audit-hip", str(hip), "--arch", "gfx942", "--json", str(hip_json)])
    assert rh.returncode == 0, rh.stderr
    hip_doc = json.loads(hip_json.read_text())
    hip_kernels = {k["name"]: k for f in hip_doc.get("files", [hip_doc]) for k in f.get("kernels", [])}
    assert len(hip_kernels) == 2
    for kname, k in hip_kernels.items():
        psites = k.get("parametric_sites") or []
        assert len(psites) >= 1, f"expected >= 1 parametric site in {kname}, got {psites}"
        assert all(ps["periodicity_proved"] is True for ps in psites)
        if "f32" in kname:
            assert psites[0]["verdict"] == "CONDITIONAL_BCF"
            assert "% 2 == 1" in psites[0]["precondition"]
        else:
            assert psites[0]["verdict"] in ("CONDITIONAL_BCF", "ALWAYS_CONFLICT")


def test_audit_defaults_param_tag_always_conflict_and_grid_autodiscovery(tmp_path: Path):
    # 1. CONDITIONAL_BCF -> [PARAM] (not [UNVERIFIED]), exit 0 even with --fail-on-conflict
    cond_ptx = tmp_path / "cond.ptx"
    cond_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry cond_k(.param .u32 p_s) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_s];
    mul.lo.u32 %r3, %r1, %r2;
    ld.shared.u32 %r4, [%r3];
    ret;
}
""")
    r_cond = _run_py_cli(["audit", str(cond_ptx), "--arch", "sm_90a", "--fail-on-conflict"])
    assert r_cond.returncode == 0, r_cond.stdout + r_cond.stderr
    assert "[PARAM]" in r_cond.stdout
    assert "[UNVERIFIED]" not in r_cond.stdout

    # 2. ALWAYS_CONFLICT (periodicity_proved=True) -> [WARN] and fails --fail-on-conflict
    bad_ptx = tmp_path / "always_bad.ptx"
    bad_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry always_bad_k(.param .u32 p_s) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_s];
    shl.b32 %r5, %r2, 3;
    mul.lo.u32 %r3, %r1, %r5;
    ld.shared.u32 %r4, [%r3];
    ret;
}
""")
    r_bad = _run_py_cli(["audit", str(bad_ptx), "--arch", "sm_90a", "--fail-on-conflict"])
    assert r_bad.returncode == 1, r_bad.stdout + r_bad.stderr
    assert "[WARN]" in r_bad.stdout
    assert "conflicts=1" in r_bad.stdout

    # 3. Auto-discovered .tilecert-grid.json in target directory
    good_dir = tmp_path / "repo_good"
    good_dir.mkdir()
    (good_dir / ".tilecert-grid.json").write_text(json.dumps({
        "arch": "sm90",
        "width": "b128",
        "points": [
            {"param_n": 128, "B": 3, "M": 4, "S": 3, "row_bytes": 128},
            {"param_n": 256, "B": 3, "M": 4, "S": 4, "row_bytes": 256},
        ],
    }))
    r_gok = _run_py_cli(["audit", str(good_dir)])
    assert r_gok.returncode == 0, r_gok.stdout + r_gok.stderr
    assert "[PASS]" in r_gok.stdout and "2 points verified" in r_gok.stdout

    bad_dir = tmp_path / "repo_bad"
    bad_dir.mkdir()
    (bad_dir / ".tilecert-grid.json").write_text(json.dumps({
        "arch": "sm90",
        "width": "b128",
        "points": [
            {"param_n": 16384, "B": 4, "M": 4, "S": 3, "row_bytes": 16384},
        ],
    }))
    sarif_out = tmp_path / "grid.sarif"
    r_gbad = _run_py_cli(["audit", str(bad_dir), "--sarif", str(sarif_out)])
    assert r_gbad.returncode == 1
    assert "[FAIL]" in r_gbad.stdout and "non_bijective_swizzle" in r_gbad.stdout
    sarif = json.loads(sarif_out.read_text())
    assert any(res["ruleId"] == "tilecert/parametric-grid-failure" for res in sarif["runs"][0]["results"])


def test_layer2_realworld_fp_and_soundness_guards(tmp_path: Path):
    """Regression tests for real-world corpus bugs caught against FlashAttention-3 / TensorRT-LLM / AMD."""
    # 1. Indirect register `ld.param [%rd1+16]` must NOT be treated as a uniform kernel param
    indirect_ptx = tmp_path / "indirect_param.ptx"
    indirect_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry indirect_k(.param .u64 p_buf) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [p_buf];
    ld.param.u32 %r2, [%rd1+16];
    mul.lo.u32 %r3, %r1, %r2;
    shl.b32 %r4, %r3, 2;
    ld.shared.u32 %r5, [%r4];
    ret;
}
""")
    r_ind = _run_lean(["audit-ptx", str(indirect_ptx), "--arch", "sm_90a", "--json"])
    assert r_ind.returncode == 0, r_ind.stderr
    assert json.loads(r_ind.stdout)["kernels"][0]["parametric_sites"] == []

    # 2. Distinct struct field offsets `[p_struct+0]` vs `[p_struct+8]` must NOT alias
    struct_ptx = tmp_path / "struct_param.ptx"
    struct_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry struct_k(.param .align 8 .b8 p_struct[16]) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [p_struct+0];
    ld.param.u32 %r3, [p_struct+8];
    mul.lo.u32 %r4, %r1, %r2;
    add.u32 %r5, %r4, %r3;
    ld.shared.u32 %r6, [%r5];
    ret;
}
""")
    r_st = _run_lean(["audit-ptx", str(struct_ptx), "--arch", "sm_90a", "--json"])
    assert r_st.returncode == 0, r_st.stderr
    ps_st = json.loads(r_st.stdout)["kernels"][0]["parametric_sites"]
    assert len(ps_st) == 1
    assert ps_st[0]["param_name"] == "p_struct"
    assert ps_st[0]["param2_name"] == "p_struct+8"

    # 3. Parametric `atom.shared` contention must NOT fail `--fail-on-conflict`
    atom_ptx = tmp_path / "param_atom.ptx"
    atom_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry param_atom_k(.param .u32 p_off) {
    .shared .align 16 .b8 smem[16384];
    .reg .b32 %r<8>;
    ld.param.u32 %r2, [p_off];
    shl.b32 %r3, %r2, 2;
    atom.shared.add.u32 %r4, [%r3], 1;
    ret;
}
""")
    r_at = _run_py_cli(["audit", str(atom_ptx), "--arch", "sm_90a", "--fail-on-conflict"])
    assert r_at.returncode == 0, r_at.stdout + r_at.stderr
    assert "[WARN]" not in r_at.stdout
    r_at_j = _run_lean(["audit-ptx", str(atom_ptx), "--arch", "sm_90a", "--json"])
    ps_at = json.loads(r_at_j.stdout)["kernels"][0]["parametric_sites"]
    assert len(ps_at) == 1 and ps_at[0]["kind"] == "atomic"

    # 4. AMD stale-register overwrite (`ds_read` overwriting a kernarg-derived reg) must clear vSym
    amd_stale = tmp_path / "amd_stale.s"
    amd_stale.write_text("""\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl\tamd_stale_reg
\t.type\tamd_stale_reg,@function
amd_stale_reg:
\ts_load_dword s4, s[0:1], 0x10
\ts_waitcnt lgkmcnt(0)
\tv_mul_lo_u32 v2, v0, s4
\tds_read_b32 v2, v2
\ts_waitcnt lgkmcnt(0)
\tds_read_b32 v5, v2
\ts_endpgm
""")
    r_amd = _run_lean(["audit-amdgpu", str(amd_stale), "--arch", "gfx950", "--json"])
    assert r_amd.returncode == 0, r_amd.stderr
    ps_amd = json.loads(r_amd.stdout)["kernels"][0]["parametric_sites"]
    # First ds_read is parametric (`v0 * kernarg_0x10`); second ds_read uses data loaded into v2 and MUST NOT inherit stale vSym!
    assert len(ps_amd) == 1
    assert ps_amd[0]["kind"] == "load"
