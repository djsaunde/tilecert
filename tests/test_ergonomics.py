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


def test_ptx_suggest_fix_json_and_lean_cert(tmp_path: Path, verify_lean_cert) -> None:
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
    cert_txt = verify_lean_cert(cert)
    assert "k0_pc4_suggested_pad_bcf" in cert_txt


def test_amd_suggest_fix_json_and_lean_cert(tmp_path: Path, verify_lean_cert) -> None:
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
    cert_txt = verify_lean_cert(cert)
    assert "suggested_fix_bcf" in cert_txt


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


def _run_action_audit_step(tmp_path: Path, env_overrides: dict) -> tuple[subprocess.CompletedProcess, dict]:
    """Extract and run the exact embedded Python audit script from action.yml."""
    import re
    import textwrap
    txt = (REPO_ROOT / "action.yml").read_text()
    m = re.search(r"python3 - <<'PYEOF'\n(.*?)\n\s*PYEOF", txt, flags=re.S)
    assert m, "Could not locate embedded Python block in action.yml"
    script = textwrap.dedent(m.group(1))
    gh_out = tmp_path / f"gh_out_{abs(hash(tuple(sorted(env_overrides.items()))))}.txt"
    gh_out.write_text("")
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(REPO_ROOT),
        "TILECERT_BIN": str(LEAN_CLI),
        "TILECERT_ACTION_PATH": str(REPO_ROOT),
        "INPUT_ARCH": "auto",
        "INPUT_BASELINE": "",
        "INPUT_SARIF_OUTPUT": str(tmp_path / "action.sarif"),
        "INPUT_VERSION": "v0.2.0",
        "INPUT_SUGGEST_FIX": "true",
        "INPUT_STRICT": "false",
        "INPUT_HOT_ONLY": "false",
        "INPUT_EMIT_CERT_DIR": "",
        "GITHUB_OUTPUT": str(gh_out),
    })
    env.update(env_overrides)
    proc = subprocess.run([PY, "-c", script], cwd=str(tmp_path), env=env, text=True, capture_output=True)
    outputs = {}
    for ln in gh_out.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            outputs[k] = v
    return proc, outputs


def test_github_action_all_three_setups_end_to_end(tmp_path: Path) -> None:
    """Verify all 3 documented GitHub Action setups directly against action.yml:
    1) Legacy baseline created via `tilecert audit --json` + new regression with suggested fix in SARIF
    2) Post-build .ptx + .ttgir (CDNA4 conflict caught in Action!) + hot-only filtering
    3) Proof-carrying CI with emit-cert-dir + strict=true"""
    ptx_path = tmp_path / "legacy.ptx"
    ptx_path.write_text(CONFLICT_PTX)
    ttgir_bad = tmp_path / "cdna4_bad.ttgir"
    ttgir_bad.write_text(
        "#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 8, order = [1, 0]}>\n"
        'module attributes {"ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32} {\n'
        "  tt.func public @bad_cdna4_kernel() {\n"
        "    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #ttg.shared_memory, mutable>\n"
        "    tt.return\n"
        "  }\n"
        "}\n"
    )
    clean_ptx = tmp_path / "clean.ptx"
    clean_ptx.write_text(
        ".version 8.0\n.target sm_90a\n.address_size 64\n"
        ".visible .entry clean_k() {\n"
        "  .shared .align 16 .b8 smem[256];\n"
        "  .reg .u32 %r<5>;\n"
        "  mov.u32 %r0, %tid.x;\n"
        "  shl.b32 %r1, %r0, 2;\n"
        "  mov.u32 %r2, smem;\n"
        "  add.u32 %r3, %r2, %r1;\n"
        "  st.shared.u32 [%r3], %r0;\n"
        "  bar.sync 0;\n"
        "  ld.shared.u32 %r4, [%r3];\n"
        "  ret;\n"
        "}\n"
    )

    # Setup 1: Generate baseline via `tilecert audit --json`, confirm unchanged passes,
    # and confirm a new conflict in SARIF includes the verified suggested fix.
    base_json = tmp_path / "baseline.json"
    r_base = subprocess.run(
        [PY, "-m", "tilecert.cli", "audit", str(ptx_path), "--arch", "sm_90a", "--json", str(base_json)],
        cwd=str(tmp_path), text=True, capture_output=True,
    )
    assert r_base.returncode == 0 and base_json.is_file(), r_base.stdout + r_base.stderr

    p1, out1 = _run_action_audit_step(tmp_path, {
        "INPUT_FILES": str(ptx_path),
        "INPUT_ARCH": "sm_90a",
        "INPUT_BASELINE": str(base_json),
        "INPUT_SARIF_OUTPUT": str(tmp_path / "s1.sarif"),
    })
    assert p1.returncode == 0, p1.stdout + p1.stderr
    assert out1["passed"] == "true" and out1["new_findings"] == "0", out1

    p1_no_base, out1_nb = _run_action_audit_step(tmp_path, {
        "INPUT_FILES": str(ptx_path),
        "INPUT_ARCH": "sm_90a",
        "INPUT_SARIF_OUTPUT": str(tmp_path / "s1_nb.sarif"),
    })
    assert p1_no_base.returncode == 0 and out1_nb["passed"] == "false", out1_nb
    sarif1 = json.loads((tmp_path / "s1_nb.sarif").read_text())
    msgs1 = [r["message"]["text"] for r in sarif1["runs"][0]["results"]]
    assert any("suggested fix:" in m for m in msgs1), msgs1

    # Setup 2: Post-build .ttgir CDNA4 bank conflict caught in Action + hot-only skips non-loop PTX conflict.
    p2, out2 = _run_action_audit_step(tmp_path, {
        "INPUT_FILES": str(ttgir_bad),
        "INPUT_ARCH": "gfx950",
        "INPUT_SARIF_OUTPUT": str(tmp_path / "s2_ttgir.sarif"),
    })
    assert p2.returncode == 0 and out2["passed"] == "false" and int(out2["new_findings"]) >= 1, (p2.stdout, out2)
    sarif2 = json.loads((tmp_path / "s2_ttgir.sarif").read_text())
    assert sarif2["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]["startLine"] == 4

    p2_hot, out2_hot = _run_action_audit_step(tmp_path, {
        "INPUT_FILES": str(ptx_path),
        "INPUT_ARCH": "sm_90a",
        "INPUT_HOT_ONLY": "true",
        "INPUT_SARIF_OUTPUT": str(tmp_path / "s2_hot.sarif"),
    })
    assert p2_hot.returncode == 0 and out2_hot["passed"] == "true" and out2_hot["new_findings"] == "0", out2_hot

    # Setup 3: Proof-carrying CI with emit-cert-dir + strict=true emits standalone Lean cert.
    cert_dir = tmp_path / "certs"
    p3, out3 = _run_action_audit_step(tmp_path, {
        "INPUT_FILES": str(clean_ptx),
        "INPUT_ARCH": "sm_90a",
        "INPUT_STRICT": "true",
        "INPUT_EMIT_CERT_DIR": str(cert_dir),
        "INPUT_SARIF_OUTPUT": str(tmp_path / "s3.sarif"),
    })
    assert p3.returncode == 0 and out3["passed"] == "true", (p3.stdout, p3.stderr, out3)
    cert_file = cert_dir / "clean_cert.lean"
    assert cert_file.is_file() and "theorem " in cert_file.read_text()


def test_compiler_discovery_respects_sdk_env_vars(tmp_path: Path, monkeypatch) -> None:
    from tilecert import cli as tc_cli

    fake_cuda = tmp_path / "cuda"
    fake_rocm = tmp_path / "rocm"
    (fake_cuda / "bin").mkdir(parents=True)
    (fake_rocm / "bin").mkdir(parents=True)
    nvcc_bin = fake_cuda / "bin" / "nvcc"
    hipcc_bin = fake_rocm / "bin" / "hipcc"
    nvcc_bin.write_text("#!/bin/sh\n")
    hipcc_bin.write_text("#!/bin/sh\n")
    nvcc_bin.chmod(0o755)
    hipcc_bin.chmod(0o755)

    monkeypatch.setenv("CUDA_HOME", str(fake_cuda))
    monkeypatch.setenv("ROCM_PATH", str(fake_rocm))
    monkeypatch.delenv("TILECERT_REAL_NVCC", raising=False)
    monkeypatch.delenv("TILECERT_REAL_HIPCC", raising=False)
    monkeypatch.setattr(tc_cli.shutil, "which", lambda _name: None)

    assert tc_cli._find_tool("TILECERT_REAL_NVCC", tc_cli._nvcc_candidates()) == str(nvcc_bin)
    assert tc_cli._find_tool("TILECERT_REAL_HIPCC", tc_cli._hipcc_candidates()) == str(hipcc_bin)
