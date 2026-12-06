"""End-to-end tests for TileCert v0.3:
  1. Blackwell SM100 `tcgen05` 2D (row, col) TMEM bounds, `cta_group::{1,2}` lifecycle,
     register-constant alloc/dealloc tracking, and intra-block `wait::st` hazard checks.
  2. Native Lean 4 Triton / Gluon `.ttgir` frontend (`tilecert-lean audit-ttgir`),
     covering `#ttg.swizzled_shared`, `#ttg.amd_rotating_shared`, `#ttg.nvmma_shared`,
     `#ttg.padded_shared`, `#ttng.tensor_memory_encoding`, `ttng.tc_gen5_mma`,
     and standalone Lean 4 certificate verification (`lake env lean`).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TILECERT_BIN = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"


def _run_cli(args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess:
    assert TILECERT_BIN.exists(), f"Missing native binary: {TILECERT_BIN}"
    return subprocess.run(
        [str(TILECERT_BIN)] + args,
        input=stdin_text,
        text=True,
        capture_output=True,
        timeout=60,
    )


# ---------------------------------------------------------------------------
# Slice 1: Blackwell SM100 2D TMEM + cta_group::2 + Sync Tests
# ---------------------------------------------------------------------------

CLEAN_2CTA_PTX = """\
.version 8.7
.target sm_100a
.address_size 64

.visible .entry sm100_2cta_clean() {
    .shared .align 128 .b8 smem[4096];
    .reg .u32 %r<20>;
    .reg .u64 %rd<4>;
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, smem;
    mov.b32 %r2, 512;
    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r1], %r2;
    ld.shared.u32 %r3, [smem];
    shl.b32 %r4, %r0, 16;
    and.b32 %r5, %r4, 6291456;
    add.s32 %r6, %r3, %r5;
    add.s32 %r7, %r6, 496;
    tcgen05.mma.cta_group::2.kind::f16 [%r6], %rd0, %rd1, %r8, {%r9, %r9}, %p0;
    tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%r1], %r10;
    tcgen05.ld.sync.aligned.32x32b.x16.b32{%r10, %r11, %r12, %r13},[%r7];
    tcgen05.wait::ld.sync.aligned;
    mov.b32 %r14, 512;
    tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r3, %r14;
    ret;
}
"""


def test_sm100_2cta_clean_2d_and_reg_alloc():
    res = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=CLEAN_2CTA_PTX)
    assert res.returncode == 0, res.stderr or res.stdout
    data = json.loads(res.stdout)
    assert len(data["kernels"]) == 1
    k = data["kernels"][0]
    assert k["ok"] is True, k["errors"]
    assert k["tmem_alloc_cols"] == 512
    assert k["tmem_cta_groups"] == ["cta_group::2"]
    assert k["tmem_max_row_end"] == 128  # 96 (from 0x600000 >> 16) + 32 (32x32b)
    assert k["tmem_max_col_end"] == 512  # 496 + 16


def test_sm100_cta_group_mismatch_detected():
    bad_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry bad_cta_group() {
    .reg .u32 %r<8>;
    .reg .u64 %rd<4>;
    mov.b32 %r1, 256;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], %r1;
    tcgen05.mma.cta_group::2.kind::f16 [%r2], %rd0, %rd1, %r3, {%r4}, %p0;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, %r1;
    ret;
}
"""
    res = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=bad_ptx)
    assert res.returncode == 1
    k = json.loads(res.stdout)["kernels"][0]
    assert k["ok"] is False
    assert any("cta_group::2 op without matching tcgen05.alloc.cta_group::2" in e for e in k["errors"])


def test_sm100_missing_dealloc_and_col_mismatch_detected():
    leak_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry leak_2cta() {
    .reg .u32 %r<4>;
    mov.b32 %r1, 256;
    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r0], %r1;
    ret;
}
"""
    res = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=leak_ptx)
    assert res.returncode == 1
    k = json.loads(res.stdout)["kernels"][0]
    assert any("without matching tcgen05.dealloc.cta_group::2" in e for e in k["errors"])

    mismatch_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry mismatch_dealloc() {
    .reg .u32 %r<4>;
    mov.b32 %r1, 512;
    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%r0], %r1;
    mov.b32 %r2, 256;
    tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r3, %r2;
    ret;
}
"""
    res2 = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=mismatch_ptx)
    assert res2.returncode == 1
    k2 = json.loads(res2.stdout)["kernels"][0]
    assert any("frees 256 cols not matching alloc" in e for e in k2["errors"])


def test_sm100_tmem_2d_row_oob_and_col_oob_detected():
    # row = 112 (112 << 16 = 7340032), shape = 32x32b -> row_end = 144 > 128
    row_oob_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry row_oob() {
    .reg .u32 %r<8>;
    mov.b32 %r1, 256;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], %r1;
    mov.b32 %r2, 7340032;
    tcgen05.ld.sync.aligned.32x32b.x16.b32{%r3, %r4},[%r2];
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, %r1;
    ret;
}
"""
    res = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=row_oob_ptx)
    assert res.returncode == 1
    k = json.loads(res.stdout)["kernels"][0]
    assert k["tmem_max_row_end"] == 144
    assert any("TMEM 2D row OOB: row_end=144" in e for e in k["errors"])

    # alloc = 128 via register, col offset = 120 + 16 = 136 > 128
    col_oob_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry col_oob() {
    .reg .u32 %r<8>;
    mov.b32 %r1, 128;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], %r1;
    add.s32 %r3, %r2, 120;
    tcgen05.ld.sync.aligned.32x32b.x16.b32{%r4, %r5},[%r3];
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, %r1;
    ret;
}
"""
    res2 = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=col_oob_ptx)
    assert res2.returncode == 1
    k2 = json.loads(res2.stdout)["kernels"][0]
    assert k2["tmem_alloc_cols"] == 128
    assert k2["tmem_max_col_end"] == 136
    assert any("col_end=136 > alloc_cols=128" in e for e in k2["errors"])


def test_sm100_unwaited_st_before_dealloc_detected():
    hazard_ptx = """\
.version 8.7
.target sm_100a
.address_size 64
.visible .entry unwaited_st() {
    .reg .u32 %r<8>;
    mov.b32 %r1, 128;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], %r1;
    tcgen05.st.sync.aligned.32x32b.x16.b32[%r2],{%r3, %r4};
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r2, %r1;
    ret;
}
"""
    res = _run_cli(["audit-ptx", "-", "--arch", "sm_100a", "--json"], stdin_text=hazard_ptx)
    assert res.returncode == 1
    k = json.loads(res.stdout)["kernels"][0]
    assert any("tcgen05.wait::st" in e for e in k["errors"])


# ---------------------------------------------------------------------------
# Slice 2: Native Lean 4 Triton / Gluon `.ttgir` Frontend Tests
# ---------------------------------------------------------------------------

BLACKWELL_TTGIR = """\
#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#tmem = #ttng.tensor_memory_encoding<blockM = 128, blockN = 128, colStride = 2, twoCTAs = true>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "cuda:100"} {
  tt.func public @blackwell_gemm_kernel(%a: !tt.ptr<bf16>) {
    %smem_a = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #smem, mutable>
    %acc, %tok = ttng.tmem_alloc : () -> (!ttg.memdesc<256x128xbf16, #tmem, #ttng.tensor_memory, mutable>, !ttg.async.token)
    %tok2 = ttng.tc_gen5_mma %smem_a, %smem_a, %acc {two_ctas = true} : !ttg.async.token
    %res = ttng.tmem_load %acc : !ttg.memdesc<256x128xbf16, #tmem, #ttng.tensor_memory, mutable> -> tensor<256x128xbf16>
    tt.return
  }
}
"""

AMD_CDNA4_TTGIR = """\
#rot = #ttg.amd_rotating_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#nvmma = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {
  tt.func public @mi350x_gemm_kernel(%a: !tt.ptr<bf16>) {
    %s_rot = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #rot, #smem, mutable>
    %s_bad = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #nvmma, #smem, mutable>
    %v = ttg.local_load %s_rot : !ttg.memdesc<64x64xbf16, #rot, #smem, mutable> -> tensor<64x64xbf16>
    tt.return
  }
}
"""


def test_ttgir_blackwell_clean_and_auto_target():
    res = _run_cli(["audit-ttgir", "-", "--json"], stdin_text=BLACKWELL_TTGIR)
    assert res.returncode == 0, res.stderr or res.stdout
    data = json.loads(res.stdout)
    assert data["verifier"] == "tilecert-lean"
    assert data["isa"] == "ttgir"
    assert data["arch"] == "sm_100a"
    assert data["ok"] is True, data["errors"]
    assert data["kernels"] == ["blackwell_gemm_kernel"]
    assert len(data["shared_allocs"]) == 1
    assert data["shared_allocs"][0]["valid"] is True
    assert data["shared_allocs"][0]["bank_conflict_free"] is True
    assert data["shared_allocs"][0]["stall_metric"] == 0
    assert len(data["tmem_allocs"]) == 1
    assert data["tmem_allocs"][0]["valid"] is True
    assert data["tmem_allocs"][0]["two_ctas"] is True
    assert data["tmem_allocs"][0]["required_cols"] == 128


def test_ttgir_blackwell_tmem_rejected_on_sm120_and_2cta_mismatch():
    res = _run_cli(["audit-ttgir", "-", "--arch", "sm_120", "--json"], stdin_text=BLACKWELL_TTGIR)
    assert res.returncode == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert any("unsupported on sm_120" in e for e in data["errors"])

    mismatch_ttgir = BLACKWELL_TTGIR.replace("two_ctas = true", "two_ctas = false")
    res2 = _run_cli(["audit-ttgir", "-", "--json"], stdin_text=mismatch_ttgir)
    assert res2.returncode == 1
    data2 = json.loads(res2.stdout)
    assert any("no matching ttng.tmem_alloc with twoCTAs=false" in e for e in data2["errors"])


def test_ttgir_cdna4_catches_swizzle343_regression_and_verifies_rotating():
    res = _run_cli(["audit-ttgir", "-", "--json"], stdin_text=AMD_CDNA4_TTGIR)
    assert res.returncode == 0, res.stderr or res.stdout
    data = json.loads(res.stdout)
    assert data["arch"] == "gfx950"
    assert data["ok"] is True
    assert len(data["shared_allocs"]) == 2
    rot_alloc, nvmma_alloc = data["shared_allocs"]
    assert rot_alloc["encoding_kind"] == "amd_rotating_shared"
    assert rot_alloc["valid"] is True
    assert rot_alloc["bank_conflict_free"] is True
    assert rot_alloc["stall_metric"] == 0
    assert nvmma_alloc["encoding_kind"] == "nvmma_shared"
    assert nvmma_alloc["valid"] is True
    assert nvmma_alloc["bank_conflict_free"] is False
    assert nvmma_alloc["stall_metric"] == 4
    assert any("4 LDS stall cycle" in w for w in data["warnings"])


def test_ttgir_invalid_non_pow2_swizzled_shared_and_tmem_oob():
    bad_ttgir = """\
#bad = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
#tmem_oob = #ttng.tensor_memory_encoding<blockM = 128, blockN = 512, colStride = 2, twoCTAs = false>
#smem = #ttg.shared_memory
module attributes {"ttg.target" = "cuda:100"} {
  tt.func public @bad_layouts() {
    %s = ttg.local_alloc : () -> !ttg.memdesc<64x48xbf16, #bad, #smem, mutable>
    %t, %tok = ttng.tmem_alloc : () -> (!ttg.memdesc<256x512xbf16, #tmem_oob, #ttng.tensor_memory, mutable>, !ttg.async.token)
    tt.return
  }
}
"""
    res = _run_cli(["audit-ttgir", "-", "--json"], stdin_text=bad_ttgir)
    assert res.returncode == 1
    data = json.loads(res.stdout)
    assert data["ok"] is False
    assert data["shared_allocs"][0]["valid"] is False
    assert data["tmem_allocs"][0]["valid"] is False
    assert data["total_tmem_cols"] == 1024
    assert any("exceeds" in e or "limit 512" in e for e in data["errors"])


def test_ttgir_emit_cert_typechecks_in_lean(tmp_path: Path):
    cert_path = tmp_path / "TtgirCert.lean"
    res = _run_cli(
        ["audit-ttgir", "-", "--emit-cert", str(cert_path), "--json"],
        stdin_text=BLACKWELL_TTGIR,
    )
    assert res.returncode == 0, res.stderr or res.stdout
    cert_txt = cert_path.read_text(encoding="utf-8")
    assert "sorry" not in cert_txt
    assert "theorem ttgir_shared_valid_1" in cert_txt
    assert "theorem ttgir_shared_bcf_1" in cert_txt
    assert "theorem ttgir_tmem_valid_1" in cert_txt

    # Independently check the emitted certificate with the Lean 4 kernel + standard axioms only
    import re
    thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", cert_txt, flags=re.M)
    assert thms
    ns_m = re.search(r"^namespace\s+([A-Za-z0-9_.]+)", cert_txt, flags=re.M)
    ns_prefix = f"{ns_m.group(1)}." if ns_m else ""
    ax_path = tmp_path / "TtgirCertAxioms.lean"
    ax_path.write_text(cert_txt + "\n" + "\n".join(f"#print axioms {ns_prefix}{t}" for t in thms) + "\n", encoding="utf-8")
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = elan_bin + ":" + env.get("PATH", "")
    chk = subprocess.run(
        ["lake", "env", "lean", str(ax_path)],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert chk.returncode == 0, f"Lean failed to check emitted TTGIR cert:\n{chk.stdout}\n{chk.stderr}"
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for ln in chk.stdout.splitlines():
        if "depends on axioms:" in ln:
            axs = {a.strip() for a in ln.split("[", 1)[1].split("]", 1)[0].split(",") if a.strip()}
            assert axs <= allowed, f"Non-standard axioms in TtgirCert: {axs - allowed}\n{ln}"
