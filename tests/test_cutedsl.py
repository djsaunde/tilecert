"""Tests for native CuTe DSL IR (`CUTE_DSL_KEEP=ir` MLIR) front-end (`TileCert.Isa.CuteDsl`)."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
PYTHON_SRC = REPO_ROOT / "python"


def _run_lean(*args: str) -> subprocess.CompletedProcess[str]:
    assert LEAN_CLI.is_file(), f"Missing {LEAN_CLI}; run `LEAN_NUM_THREADS=2 lake build`"
    return subprocess.run(
        [str(LEAN_CLI), *args],
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )


def _run_py_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PYTHON_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.run(
        [sys.executable, "-m", "tilecert.cli", *args],
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        env=env,
    )


HOPPER_VALID_MLIR = """
#loc0 = loc("/home/user/fa4_fwd.py":142:8)
#loc1 = loc("/site-packages/cutlass/cute/nvgpu/warpgroup/helpers.py":59:12)
#loc2 = loc(callsite(#loc1 at #loc0))
module attributes {nvvm.target = "sm_90a"} {
  gpu.func @fa4_fwd_kernel() kernel {
    %sw = cute.static : !cute.swizzle<"S<3,4,3>"> loc(#loc2)
    %smem = cute.make_composed_layout(%sw) : !cute.composed_layout<S<3,4,3>, 0, (8,64):(64,1)> : !cute.ptr<bf16, smem, align<128>> loc(#loc2)
    %tma = cute_nvgpu.atom.make_tiled_tma_atom : !cute.composed_layout<S<3,4,3>, 0, (8,64):(64,1)> tmaload bf16 align<128> loc(#loc0)
    nvvm.wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 loc(#loc0)
    gpu.return
  }
}
"""


def test_cutedsl_valid_hopper_kernel_and_loc_resolution(tmp_path: Path):
    mlir = tmp_path / "fa4_fwd.mlir"
    mlir.write_text(HOPPER_VALID_MLIR)

    r = _run_lean("audit-cutedsl", str(mlir), "--json")
    assert r.returncode == 0, r.stderr + r.stdout
    data = json.loads(r.stdout)
    assert data["isa"] == "cutedsl"
    assert data["arch"] == "sm_90a"
    assert data["status"] == "PASS"
    assert data["ok"] is True
    assert data["kernels"] == ["fa4_fwd_kernel"]
    assert data["tma_ops"] == 1
    assert data["wgmma_ops"] == 1
    assert len(data["sites"]) >= 3
    assert all(s["valid"] and s["bcf"] for s in data["sites"])
    # Callsite loc resolution skips cutlass/ library frame and points to user's fa4_fwd.py:142
    assert any(s["source_loc"] == "/home/user/fa4_fwd.py:142" for s in data["sites"])


def test_cutedsl_invalid_swizzle_bijectivity_and_fix(tmp_path: Path):
    # Reproduces the real FlashInfer cute.make_swizzle(4, 3, 3) non-bijective bug (|S|=3 < B=4)
    mlir = tmp_path / "bad_swizzle.mlir"
    mlir.write_text("""
module attributes {nvvm.target = "sm_100a"} {
  gpu.func @fused_moe_kernel() kernel {
    %sw = cute.static : !cute.swizzle<"S<4,3,3>">
    gpu.return
  }
}
""")
    r = _run_lean("audit-cutedsl", str(mlir), "--json", "--suggest-fix")
    assert r.returncode == 1
    data = json.loads(r.stdout)
    assert data["ok"] is False
    assert data["status"] == "FAIL"
    assert any("non-bijective" in e for e in data["errors"])
    assert any("cute.make_swizzle(3, 3, 3)" in f["fix"] for f in data.get("suggested_fixes", []))


def test_cutedsl_unswizzled_smem_bank_conflict_and_strict(tmp_path: Path):
    mlir = tmp_path / "unswizzled.mlir"
    mlir.write_text("""
module attributes {nvvm.target = "sm_90a"} {
  gpu.func @naive_gemm() kernel {
    %buf = memref.alloc() : memref<64x64xbf16, 3>
    gpu.return
  }
}
""")
    r_warn = _run_lean("audit-cutedsl", str(mlir), "--json", "--suggest-fix")
    assert r_warn.returncode == 0
    data = json.loads(r_warn.stdout)
    assert data["status"] == "WARN"
    assert data["total_smem_bytes"] == 64 * 64 * 2
    assert len(data["sites"]) == 1
    assert data["sites"][0]["bcf"] is False
    assert data["sites"][0]["conflict_way"] == 8
    assert any("K_SW128" in f["fix"] for f in data.get("suggested_fixes", []))

    r_strict = _run_lean("audit-cutedsl", str(mlir), "--strict")
    assert r_strict.returncode == 1


def test_cutedsl_blackwell_descriptor_direction_and_sm120_limits(tmp_path: Path):
    # 1. SW128_64B (S<1,6,1>) is Store-only on Blackwell: tmaload fails, tmastore passes
    load_bad = tmp_path / "sw64b_load.mlir"
    load_bad.write_text("""
module attributes {nvvm.target = "sm_100a"} {
  gpu.func @tma_load_sw64b() kernel {
    %t = cute_nvgpu.tma_load : !cute.composed_layout<S<1,6,1>, 0, (8,64):(64,1)> bf16 align<64>
    gpu.return
  }
}
""")
    r_bad = _run_lean("audit-cutedsl", str(load_bad), "--json")
    assert r_bad.returncode == 1
    assert json.loads(r_bad.stdout)["ok"] is False

    store_ok = tmp_path / "sw64b_store.mlir"
    store_ok.write_text("""
module attributes {nvvm.target = "sm_100a"} {
  gpu.func @tma_store_sw64b() kernel {
    %t = cute_nvgpu.tma_store : !cute.composed_layout<S<1,6,1>, 0, (8,64):(64,1)> bf16 align<64>
    gpu.return
  }
}
""")
    r_ok = _run_lean("audit-cutedsl", str(store_ok), "--json")
    assert r_ok.returncode == 0, r_ok.stdout
    assert json.loads(r_ok.stdout)["ok"] is True

    # 2. tcgen05 + >100 KiB SMEM on GeForce Blackwell sm_120 both fail
    sm120_bad = tmp_path / "sm120_bad.mlir"
    sm120_bad.write_text("""
module attributes {nvvm.target = "sm_120"} {
  gpu.func @bad_sm120() kernel {
    %buf = memref.alloc() : memref<256x256xbf16, 3>
    nvvm.tcgen05.mma.cta_group::1
    gpu.return
  }
}
""")
    r_120 = _run_lean("audit-cutedsl", str(sm120_bad), "--json")
    assert r_120.returncode == 1
    d120 = json.loads(r_120.stdout)
    assert any("tcgen05" in e for e in d120["errors"])
    assert any("exceeds sm_120 limit" in e for e in d120["errors"])


def test_cutedsl_unverified_not_silent_pass(tmp_path: Path):
    mlir = tmp_path / "opaque_smem.mlir"
    mlir.write_text("""
module attributes {nvvm.target = "sm_90a"} {
  gpu.func @opaque_kernel() kernel {
    %p = cute.arch.alloc_smem %dyn_bytes : !cute.ptr<i8, smem>
    gpu.return
  }
}
""")
    r = _run_lean("audit-cutedsl", str(mlir), "--json")
    assert r.returncode == 0
    data = json.loads(r.stdout)
    assert data["status"] == "UNVERIFIED"
    assert data["unverified_ops"] == 1

    r_strict = _run_lean("audit-cutedsl", str(mlir), "--strict")
    assert r_strict.returncode == 1


def test_cutedsl_emit_cert_typechecks_in_lean_kernel(tmp_path: Path):
    mlir = tmp_path / "fa4_cert.mlir"
    mlir.write_text(HOPPER_VALID_MLIR)
    cert = tmp_path / "Fa4Cert.lean"

    r = _run_lean("audit-cutedsl", str(mlir), "--emit-cert", str(cert))
    assert r.returncode == 0, r.stderr + r.stdout
    cert_txt = cert.read_text()
    assert "sorry" not in cert_txt
    assert "native_decide" not in cert_txt
    assert "theorem cutedsl_arch_compat" in cert_txt
    assert "theorem cutedsl_swizzle_valid_1" in cert_txt
    assert "theorem cutedsl_smem_bcf_" in cert_txt

    # Independently kernel-verify the emitted Lean certificate!
    r_lean = subprocess.run(
        ["lake", "env", "lean", str(cert)],
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
    )
    assert r_lean.returncode == 0, r_lean.stderr + r_lean.stdout


def test_python_cli_auto_detects_cutedsl_mlir_and_sarif(tmp_path: Path):
    mlir = tmp_path / "hopper_kernel.mlir"
    mlir.write_text(HOPPER_VALID_MLIR)
    sarif_path = tmp_path / "out.sarif"

    r = _run_py_cli("audit", str(mlir), "--sarif", str(sarif_path))
    assert r.returncode == 0, r.stderr + r.stdout
    assert "[PASS]" in r.stdout
    assert "cutedsl/sm_90a" in r.stdout
    sarif = json.loads(sarif_path.read_text())
    assert sarif["version"] == "2.1.0"
