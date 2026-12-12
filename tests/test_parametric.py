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
