"""Tests for TileCert developer ergonomics:
- Closed-loop `--suggest-fix` in JSON, SARIF, and kernel-checked `--emit-cert` (PTX & AMDGPU)
- One-command `tilecert audit` on `.cu`, `.hip`, `.ptx`, `.s`, `.ttgir` with DWARF `.loc` SARIF mapping
- `tilecert audit-triton` `.ttgir` capture & audit
- `scripts/tilecert-hipcc` and `action.yml`
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
PY = sys.executable

CONFLICT_PTX = """\
.version 8.0
.target sm_90a
.address_size 64
.file 1 "demo_kernel.cu"
.visible .entry stride128_conflict(
    .param .u64 out
) {
    .shared .align 16 .b8 smem[8192];
    .reg .u32 %r<6>;
    .reg .f32 %f<2>;
    .loc 1 42 5
    mov.u32 %r0, %tid.x;
    mul.lo.u32 %r1, %r0, 128;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    st.shared.f32 [%r3], %f0;
    ld.shared.f32 %f1, [%r3];
    ret;
}
"""

CONFLICT_AMD_S = """\
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
\t.globl\tamd_stride128_conflict
\t.p2align\t8
\t.type\tamd_stride128_conflict,@function
amd_stride128_conflict:
\tv_lshlrev_b32_e32 v1, 7, v0
\tds_write_b32 v1, v3
\ts_waitcnt lgkmcnt(0)
\tds_read_b32 v2, v1
\ts_waitcnt lgkmcnt(0)
\ts_endpgm
.amdhsa_kernel amd_stride128_conflict
  .amdhsa_group_segment_fixed_size 8192
.end_amdhsa_kernel
"""

SAMPLE_TTGIR = """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32, "ttg.target" = "cuda:90"} {
  tt.func public @triton_ok() {
    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>
    tt.return
  }
}
"""


def test_ptx_suggest_fix_json_and_lean_cert(tmp_path: Path) -> None:
    ptx = tmp_path / "conflict.ptx"
    cert = tmp_path / "FixCert.lean"
    ptx.write_text(CONFLICT_PTX)

    res = subprocess.run(
        [str(LEAN_CLI), "audit-ptx", str(ptx), "--arch", "sm_90a", "--suggest-fix", "--json", "--emit-cert", str(cert)],
        text=True, capture_output=True, check=True,
    )
    data = json.loads(res.stdout)
    fixes = data.get("suggested_fixes") or []
    assert len(fixes) == 2, data
    assert "PAD_ROW_STRIDE(+4B" in fixes[0]["fix"]
    assert cert.is_file()
    cert_txt = cert.read_text()
    assert "k0_pc4_suggested_pad_bcf" in cert_txt
    code_lines = [ln for ln in cert_txt.splitlines() if not ln.strip().startswith(("--", "/-", "Zero"))]
    code_blob = "\n".join(code_lines)
    assert "sorry" not in code_blob and "native_decide" not in code_blob

    # Independently kernel-check emitted Lean 4 fix certificate
    chk = subprocess.run(["lake", "env", "lean", str(cert)], cwd=str(REPO_ROOT), text=True, capture_output=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr


def test_amd_suggest_fix_json_and_lean_cert(tmp_path: Path) -> None:
    asm = tmp_path / "conflict.s"
    cert = tmp_path / "AmdFixCert.lean"
    asm.write_text(CONFLICT_AMD_S)

    res = subprocess.run(
        [str(LEAN_CLI), "audit-amdgpu", str(asm), "--arch", "gfx942", "--suggest-fix", "--json", "--emit-cert", str(cert)],
        text=True, capture_output=True,
    )
    assert res.returncode in (0, 1), res.stderr
    data = json.loads(res.stdout)
    fixes = data.get("suggested_fixes") or []
    assert len(fixes) >= 1, data
    assert cert.is_file()
    cert_txt = cert.read_text()
    assert "suggested_fix_bcf" in cert_txt
    code_lines = [ln for ln in cert_txt.splitlines() if not ln.strip().startswith(("--", "/-", "Zero"))]
    code_blob = "\n".join(code_lines)
    assert "sorry" not in code_blob and "native_decide" not in code_blob

    chk = subprocess.run(["lake", "env", "lean", str(cert)], cwd=str(REPO_ROOT), text=True, capture_output=True)
    assert chk.returncode == 0, chk.stdout + chk.stderr


def test_one_command_audit_cu_and_hip_with_dwarf_sarif(tmp_path: Path) -> None:
    clang = shutil.which("clang++") or shutil.which("clang++-18")
    if not clang:
        pytest.skip("clang++ not available")

    cu = tmp_path / "sample_conflict.cu"
    cu.write_text(
        "extern \"C\" __global__ void cu_stride32(float* out) {\n"
        "  __shared__ float sm[32 * 32];\n"
        "  int tid = threadIdx.x;\n"
        "  sm[tid * 32] = (float)tid;\n"
        "  asm volatile(\"bar.sync 0;\" ::: \"memory\");\n"
        "  out[tid] = sm[tid * 32];\n"
        "}\n"
    )
    hip = tmp_path / "sample_conflict.hip"
    hip.write_text(
        "extern \"C\" __global__ void hip_stride32(float* out) {\n"
        "  __shared__ float sm[64 * 32];\n"
        "  int tid = __builtin_amdgcn_workitem_id_x();\n"
        "  sm[tid * 32] = (float)tid;\n"
        "  __builtin_amdgcn_s_barrier();\n"
        "  out[tid] = sm[tid * 32];\n"
        "}\n"
    )
    sarif_out = tmp_path / "merged.sarif"
    json_out = tmp_path / "merged.json"

    res = subprocess.run(
        [
            PY, "-m", "tilecert.cli", "audit",
            str(cu), str(hip),
            "--compiler", "clang",
            "--sarif", str(sarif_out),
            "--json", str(json_out),
        ],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    # audit-amdgpu reports 32-way LDS bank conflicts as errors (exit code 1),
    # while compile_errors must be 0 and both files must produce verified fixes + DWARF SARIF.
    assert "compile_errors=0" in res.stdout, res.stdout + res.stderr
    assert "verified_fixes=4" in res.stdout, res.stdout + res.stderr

    sarif = json.loads(sarif_out.read_text())
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) >= 2, sarif
    uris = {r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in results}
    assert "sample_conflict.cu" in uris
    assert "sample_conflict.hip" in uris
    # Verify DWARF line numbers mapped to real source lines (> 1)
    lines = [r["locations"][0]["physicalLocation"]["region"]["startLine"] for r in results]
    assert any(ln >= 4 for ln in lines), results
    # Verify suggested fixes embedded in SARIF messages
    assert any("suggested fix:" in r["message"]["text"] for r in results), results


def test_clang_cuda_shim_supports_headers_vectors_and_fp16_bf16(tmp_path: Path) -> None:
    clang = shutil.which("clang++") or shutil.which("clang++-18")
    if not clang:
        pytest.skip("clang++ not available")

    cu = tmp_path / "vec_bf16.cu"
    cu.write_text(
        "#include <cuda_runtime.h>\n"
        "#include <cuda_fp16.h>\n"
        "#include <cuda_bf16.h>\n"
        "extern \"C\" __global__ void vec_conflict(const float4* __restrict__ in, float4* __restrict__ out, const __nv_bfloat16* scale) {\n"
        "  __shared__ float4 sm[32 * 8];\n"
        "  int tid = threadIdx.x;\n"
        "  float4 v = __ldg(in + tid);\n"
        "  v.x += (float)(__half(1.0f)) + (float)scale[0];\n"
        "  sm[tid * 2] = v;\n"
        "  __syncthreads();\n"
        "  out[tid] = sm[tid];\n"
        "}\n"
    )
    res = subprocess.run(
        [PY, "-m", "tilecert.cli", "audit", str(cu), "--arch", "sm_90a", "--compiler", "clang", "--suggest-fix"],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert "compile_errors=0" in res.stdout, res.stdout + res.stderr
    assert "conflicts=" in res.stdout and "conflicts=0" not in res.stdout, res.stdout + res.stderr


def test_audit_triton_dir_and_command(tmp_path: Path) -> None:
    dump_dir = tmp_path / "ttgir_dump"
    dump_dir.mkdir()
    (dump_dir / "kern.ttgir").write_text(SAMPLE_TTGIR)
    sarif_out = tmp_path / "triton.sarif"

    # Mode 1: --dir
    r1 = subprocess.run(
        [PY, "-m", "tilecert.cli", "audit-triton", "--dir", str(dump_dir), "--sarif", str(sarif_out)],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "files=1" in r1.stdout and "errors=0" in r1.stdout
    assert sarif_out.is_file()

    # Mode 2: -- <command> writing a .ttgir into TRITON_DUMP_DIR
    writer = tmp_path / "emit_ttgir.py"
    writer.write_text(
        "import os, pathlib\n"
        f"p = pathlib.Path(os.environ['TRITON_DUMP_DIR']) / 'gen.ttgir'\n"
        f"p.write_text({SAMPLE_TTGIR!r})\n"
    )
    r2 = subprocess.run(
        [PY, "-m", "tilecert.cli", "audit-triton", "--", PY, str(writer)],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "files=1" in r2.stdout and "errors=0" in r2.stdout


def test_hipcc_wrapper_and_github_action_exist() -> None:
    hipcc_wrap = REPO_ROOT / "scripts" / "tilecert-hipcc"
    assert hipcc_wrap.is_file() and os.access(hipcc_wrap, os.X_OK)
    action_yml = REPO_ROOT / "action.yml"
    assert action_yml.is_file()
    txt = action_yml.read_text()
    assert "using: 'composite'" in txt
    assert "upload-sarif" in txt
    assert "tilecert-lean-linux-x86_64.tar.gz" in txt
    assert "suggest-fix" in txt
    assert "compile_cu_to_ptx" in txt and "compile_hip_to_asm" in txt
