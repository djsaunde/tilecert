"""Native Lean 4 NVPTX, CLI, Optimizer, TMEM, and NVIDIA Silicon Concordance Tests."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")


def _run_lean(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([LEAN_CLI] + args, cwd=REPO_ROOT, text=True, capture_output=True)


def test_cli_check_2d_tma_and_ptx_expr():
    r1 = _run_lean(["check-2d", "--kind", "fi128", "--rows", "64", "--cols", "12"])
    assert r1.returncode == 1 and "FAIL:" in r1.stdout

    r2 = _run_lean(["check-2d", "--kind", "fi128", "--rows", "64", "--cols", "16"])
    assert r2.returncode == 0 and "PASS:" in r2.stdout

    r3 = _run_lean(["check-2d", "--kind", "tl-cdna", "--rows", "16", "--cols", "48", "--vec", "8", "--per-phase", "1", "--max-phase", "8"])
    assert r3.returncode == 1 and "FAIL:" in r3.stdout

    assert _run_lean(["check-tma", "--arch", "sm100", "--mode", "SW128_32B", "--base", "1024"]).returncode == 0
    assert _run_lean(["check-tma", "--arch", "sm90", "--mode", "SW128_32B", "--base", "1024"]).returncode == 1
    assert _run_lean(["check-tma", "--arch", "sm90", "--mode", "SW128", "--base", "512"]).returncode == 1

    assert _run_lean(["check-ptx-expr", "--expr", "(mul l 4)", "--width", "b32"]).returncode == 0
    assert _run_lean(["check-ptx-expr", "--expr", "(mul l 128)", "--width", "b32"]).returncode == 1


def test_cli_audit_ptx_audit_binary_and_wrap_nvcc(tmp_path: Path):
    good_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry clean_k(.param .u32 p0) {
    .reg .b32 %r<4>;
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    st.shared.u32 [%r2], %r1;
    ret;
}
"""
    bad_ptx = """.version 8.7
.target sm_100a
.address_size 64
.visible .entry bad_k(.param .u32 p0) {
    .reg .b32 %r<4>;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r1], 768;
    ret;
}
"""
    ptx_good = tmp_path / "good.ptx"
    ptx_bad = tmp_path / "bad.ptx"
    ptx_good.write_text(good_ptx)
    ptx_bad.write_text(bad_ptx)

    # 1. `tilecert audit` with `--json`, `--sarif`
    json_out = tmp_path / "audit.json"
    sarif_out = tmp_path / "audit.sarif"
    r1 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "audit", str(ptx_good), "--json", str(json_out), "--sarif", str(sarif_out)],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    jdata = json.loads(json_out.read_text())["files"][0]["kernels"]
    assert len(jdata) == 1 and jdata[0]["ok"] and jdata[0]["smem_sites_verified_bcf"] == 1
    assert jdata[0]["smem_site_reports"][0]["evaluator"] == "tilecert_lean_native"
    assert jdata[0]["smem_site_reports"][0]["cert_replayed"] is False
    assert "lean_verified" not in jdata[0]["smem_site_reports"][0]
    sdata = json.loads(sarif_out.read_text())
    assert sdata["version"] == "2.1.0" and sdata["runs"][0]["results"] == []

    # 2. `tilecert audit` on binary via mock `cuobjdump --dump-ptx`
    mock_cuobjdump = tmp_path / "mock_cuobjdump"
    mock_cuobjdump.write_text(
        f"""#!/usr/bin/env bash
echo "Fatbin ptx code:"
echo "================"
cat "{ptx_good}"
echo "Fatbin ptx code:"
echo "================"
cat "{ptx_bad}"
"""
    )
    mock_cuobjdump.chmod(mock_cuobjdump.stat().st_mode | stat.S_IEXEC)
    fake_so = tmp_path / "libkernels.so"
    fake_so.write_bytes(b"ELF_FAKE")
    sarif_bin = tmp_path / "bin.sarif"
    env = dict(os.environ, TILECERT_CUOBJDUMP=str(mock_cuobjdump))
    r2 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "audit", str(fake_so), "--sarif", str(sarif_bin)],
        cwd=REPO_ROOT, env=env, text=True, capture_output=True,
    )
    assert r2.returncode == 1
    assert "clean_k" in r2.stdout and "bad_k" in r2.stdout
    sbin = json.loads(sarif_bin.read_text())
    assert len(sbin["runs"][0]["results"]) >= 1
    assert sbin["runs"][0]["results"][0]["level"] == "error"

    # 3. `tilecert wrap nvcc`
    mock_nvcc = tmp_path / "mock_nvcc"
    mock_nvcc.write_text(
        f"""#!/usr/bin/env bash
out=""
is_ptx=0
src=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -ptx) is_ptx=1; shift ;;
    *.cu) src="$1"; shift ;;
    *) shift ;;
  esac
done
if [[ "$is_ptx" -eq 1 ]]; then
  if [[ "$src" == *bad* ]]; then cat "{ptx_bad}" > "$out"; else cat "{ptx_good}" > "$out"; fi
else
  touch "$out"
fi
"""
    )
    mock_nvcc.chmod(mock_nvcc.stat().st_mode | stat.S_IEXEC)
    rep_dir = tmp_path / "reports"
    good_cu = tmp_path / "good.cu"
    bad_cu = tmp_path / "bad.cu"
    good_cu.write_text("// good\n")
    bad_cu.write_text("// bad\n")

    r_ok = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "wrap", "nvcc", "--real-nvcc", str(mock_nvcc), "--report-dir", str(rep_dir), "--strict", "--", "-c", str(good_cu), "-o", str(tmp_path / "good.o")],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r_ok.returncode == 0, r_ok.stderr
    r_bad = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "wrap", "nvcc", "--real-nvcc", str(mock_nvcc), "--report-dir", str(rep_dir), "--strict", "--", "-c", str(bad_cu), "-o", str(tmp_path / "bad.o")],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r_bad.returncode == 1


def test_unified_tilecert_layout_cli(tmp_path: Path):
    ptx_f = tmp_path / "k.ptx"
    ptx_f.write_text(".version 8.7\n.target sm_100a\n.address_size 64\n.visible .entry ok_k(.param .u32 p0) { ret; }\n")
    hdr_f = tmp_path / "cute_tile.cuh"
    hdr_f.write_text("using Sw = Swizzle<3, 4, 3>;\n")
    hdr_sarif = tmp_path / "hdr.sarif"
    cmds = [
        (["layout", "--layout", "ComposedLayout(Swizzle<3,4,3>, 0, Layout<(8,128),(128,1)>)", "--arch", "sm90", "--width", "b128"], 0),
        (["layout", "--tma", "SW128_32B", "--base", "1024", "--arch", "sm100"], 0),
        (["layout", "--tma", "SW128_32B", "--base", "1024", "--arch", "sm120"], 0),
        (["layout", "--tma", "SW128_64B", "--base", "1024", "--arch", "sm100"], 0),
        (["layout", "--tma", "SW128_64B", "--base", "1024", "--arch", "sm120"], 0),
        (["layout", "--2d", "fi128", "--rows", "64", "--cols", "12"], 1),
        (["layout", "--ptx-expr", "(mul l 32)", "--width", "b256"], 0),
        (["layout", "--sf", "nvfp4", "--mn", "128", "--k", "64"], 0),
        (["layout", "--sf", "nvfp4", "--mn", "128", "--k", "96"], 1),
        (["layout", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "90"], 1),
        (["layout", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "92", "--buf-bytes", "23552"], 0),
        (["layout", "--sf", "mxfp4", "--mn", "256", "--k", "2880", "--stride-sfk", "92", "--buf-bytes", "23040"], 1),
        (["layout", "--parametric", "--stride-param", "stride", "--arch", "sm90", "--width", "b128", "--json"], 0),
        (["layout", str(ptx_f)], 2),
        (["audit", str(hdr_f), "--sarif", str(hdr_sarif)], 0),
    ]
    for args, exp_rc in cmds:
        r = subprocess.run([sys.executable, "-m", "tilecert.cli"] + args, cwd=REPO_ROOT, text=True, capture_output=True)
        assert r.returncode == exp_rc, f"args={args} rc={r.returncode} stdout={r.stdout} stderr={r.stderr}"


def test_tilecert_optimize_end_to_end(tmp_path: Path, verify_lean_cert):
    hpp_out = tmp_path / "opt_sw128.hpp"
    lean_out = tmp_path / "opt_sw128.lean"
    r1 = subprocess.run(
        [
            sys.executable, "-m", "tilecert.cli", "optimize",
            "--layout", "Layout<(8,128),(128,1)>",
            "--arch", "sm90", "--width", "ldmatrix_x4", "--access-mode", "col",
            "--name", "Sm90OptTile",
            "--out-hpp", str(hpp_out), "--out-lean", str(lean_out),
        ],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "STATUS=OPTIMIZED" in r1.stdout and "ORIG_MAX_WAY=8" in r1.stdout and "NEW_MAX_WAY=1" in r1.stdout
    assert "SWIZZLE=Swizzle<3,4,3>" in r1.stdout and hpp_out.exists() and lean_out.exists()

    verify_lean_cert(lean_out)

    r2 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "optimize", "--rows", "32", "--cols", "32", "--elem-bytes", "4", "--arch", "sm80", "--width", "b32"],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r2.returncode == 0 and "ORIG_MAX_WAY=32" in r2.stdout and "NEW_MAX_WAY=1" in r2.stdout

    conf_ptx = tmp_path / "conf.ptx"
    conf_ptx.write_text(""".version 8.7
.target sm_90a
.address_size 64
.visible .entry bad_col_load(.param .u32 p0) {
    .reg .b32 %r<8>;
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 7;
    shl.b32 %r3, %r2, 7;
    ld.shared.v4.u32 {%r4, %r5, %r6, %r7}, [%r3];
    ret;
}
""")
    r3 = subprocess.run(
        [sys.executable, "-m", "tilecert.cli", "audit", str(conf_ptx), "--arch", "sm_90a"],
        cwd=REPO_ROOT, text=True, capture_output=True,
    )
    assert r3.returncode == 0 and "verified_fixes=1" in r3.stdout and "Swizzle<3,4,3>" in r3.stdout


def test_native_lean_audit_ptx_zero_python_tcb(tmp_path: Path, verify_lean_cert):
    ptx_file = tmp_path / "native_ptx_audit.ptx"
    ptx_file.write_text(""".version 8.7
.target sm_100a
.address_size 64
.visible .entry clean_u32_wrap_and_elect(.param .u32 n) {
    .shared .align 128 .b8 smem[4096];
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    elect.sync _|%p1, 0xffffffff;
    @%p1 st.shared.u32 [0], %r0;
    shl.b32 %r1, %r0, 4;
    add.s32 %r2, %r1, 16464;
    mad.lo.s32 %r3, %r0, -14, -16464;
    add.s32 %r4, %r2, %r3;
    ld.shared.u16 %r5, [%r4];
    ret;
}

.visible .entry bad_tmem_and_loop(.param .u32 n) {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 64;
    add.u32 %r1, %r0, 60;
    tcgen05.st.sync.aligned.16x128b.x2.b32 [%r1], {%r2, %r3, %r4, %r5};
    shl.b32 %r6, %r0, 6;
    mov.u32 %r7, 0;
$L_LOOP:
    st.shared.u32 [%r6], %r0;
    add.s32 %r7, %r7, 1;
    setp.lt.u32 %p2, %r7, 8;
    @%p2 bra $L_LOOP;
    ret;
}
""")
    r = _run_lean(["audit-ptx", str(ptx_file), "--arch", "sm_100a", "--json"])
    assert r.returncode == 1
    data = json.loads(r.stdout)
    assert data["verifier"] == "tilecert-lean" and data["isa"] == "ptx"
    by_name = {k["name"]: k for k in data["kernels"]}
    k_ok = by_name["clean_u32_wrap_and_elect"]
    assert k_ok["ok"] is True and k_ok["smem_sites_sliced"] == 2 and k_ok["smem_sites_verified_bcf"] == 2 and k_ok["masked_sites"] == 1
    k_bad = by_name["bad_tmem_and_loop"]
    assert k_bad["ok"] is False and any("TMEM per-instruction OOB" in e for e in k_bad["errors"])
    assert k_bad["smem_sites_hot_loop_conflicts"] == 1 and k_bad["smem_site_reports"][0]["in_loop"] is True

    cert_path = tmp_path / "PtxAuditCert.lean"
    r_cert = _run_lean(["audit-ptx", str(ptx_file), "--arch", "sm_100a", "--emit-cert", str(cert_path)])
    assert r_cert.returncode == 1 and cert_path.exists()
    cert_txt = verify_lean_cert(cert_path)
    assert "MaskedBankConflictFree" in cert_txt


def test_ptx_ldmatrix_x1_x2_inactive_lanes_and_b256_arch_guards(tmp_path: Path):
    ptx_ldm = tmp_path / "ldmatrix_x1_x2.ptx"
    ptx_ldm.write_text(""".version 8.8
.target sm_100a
.address_size 64
.visible .entry ldm_x1_clean(.param .u32 n)
.reqntid 32, 1, 1
{
    .shared .align 128 .b8 smem[4096];
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p1, %r0, 8;
    shl.b32 %r1, %r0, 4;
    shl.b32 %r2, %r0, 7;
    selp.u32 %r3, %r1, %r2, %p1;
    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r4}, [%r3];
    ret;
}

.visible .entry b256_shared_invalid(.param .u32 n) {
    .shared .align 128 .b8 smem[4096];
    .reg .b32 %r<12>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 5;
    ld.shared.v8.b32 {%r2,%r3,%r4,%r5,%r6,%r7,%r8,%r9}, [%r1];
    ret;
}

.visible .entry b256_global_blackwell(.param .u64 ptr) {
    .reg .u64 %rd0;
    .reg .b32 %r<10>;
    ld.param.u64 %rd0, [ptr];
    ld.global.v8.u32 {%r0,%r1,%r2,%r3,%r4,%r5,%r6,%r7}, [%rd0];
    ret;
}
""")
    r90 = _run_lean(["audit-ptx", str(ptx_ldm), "--arch", "sm_90a", "--json"])
    assert r90.returncode == 1
    k90 = {k["name"]: k for k in json.loads(r90.stdout)["kernels"]}
    assert k90["ldm_x1_clean"]["ok"] is True and k90["ldm_x1_clean"]["smem_sites_verified_bcf"] == 1
    assert k90["b256_shared_invalid"]["ok"] is False and any("b256" in e for e in k90["b256_shared_invalid"]["errors"])
    assert k90["b256_global_blackwell"]["ok"] is False and any("256-bit" in e for e in k90["b256_global_blackwell"]["errors"])

    for bw_arch in ("sm_100a", "sm_103a", "sm_120", "sm_121a"):
        rbw = _run_lean(["audit-ptx", str(ptx_ldm), "--arch", bw_arch, "--json"])
        kbw = {k["name"]: k for k in json.loads(rbw.stdout)["kernels"]}
        assert kbw["ldm_x1_clean"]["ok"] is True
        assert kbw["b256_shared_invalid"]["ok"] is False and any("global" in e for e in kbw["b256_shared_invalid"]["errors"])
        assert kbw["b256_global_blackwell"]["ok"] is True


def test_h100_and_b200_silicon_concordance_exact():
    """Replay ALL 190 captured NVIDIA `ncu` kernels across 7 architectures against Lean `tilecert-oracle`."""
    harness_path = os.path.join(REPO_ROOT, "tests", "gpu_validation", "nvidia_ncu_concordance.py")
    spec = importlib.util.spec_from_file_location("nvidia_ncu_concordance", harness_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    preds = mod.query_lean_predictions(include_b256=False)

    captures_dir = os.path.join(REPO_ROOT, "tests", "gpu_validation", "captures")
    for json_name, exp_n in (
        ("h100.json", 22),
        ("b200.json", 22),
        ("a100.json", 20),
        ("a10g.json", 20),
        ("l40s.json", 20),
        ("rtx4070_laptop.json", 20),
        ("b300.json", 22),
        ("h200.json", 22),
        ("rtxpro6000_ncu.json", 22),
    ):
        raw = json.loads(open(os.path.join(captures_dir, json_name)).read())
        rows = raw.get("ncu_rows", raw.get("rows", []))
        assert len(rows) == exp_n
        if "ncu_exact" in raw:
            assert raw["ncu_exact"] == exp_n
        for row in rows:
            pr = preds[row["kernel"]]
            if pr["cat"] == "gmem":
                assert pr["pred_sectors"] == int(round(row["ncu_sectors"]))
            else:
                assert pr["pred_excess_wf"] == int(round(row["ncu_conf"]))
                if "ncu_wf" in row:
                    assert pr["pred_total_wf"] == int(round(row["ncu_wf"]))

    for json_name in ("b200.json", "b300.json", "rtxpro6000.json", "gb10.json"):
        raw = json.loads(open(os.path.join(captures_dir, json_name)).read())
        by_key = {(m["sid"], m["dir"]): m for m in raw["tma_modes"]}
        assert by_key[(4, "load")]["mismatches_S252"] == 0 and by_key[(4, "store")]["mismatches_S252"] == 0
        assert by_key[(5, "load")]["mismatches_flip8b"] == 0 and by_key[(5, "store")]["sync_rc"] == 715
        assert by_key[(6, "store")]["mismatches_S161"] == 0 and by_key[(6, "load")]["sync_rc"] == 715


def test_ptx_trailing_file_table_and_cross_warp_shr_reduction(tmp_path: Path):
    """nvcc emits `.file` tables at the bottom of PTX and computes warp_id via `tid.x >> 5`."""
    ptx = tmp_path / "warp_reduce.ptx"
    ptx.write_text(
        """.version 8.7
.target sm_90a
.address_size 64
.visible .entry warp_reduce() {
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .f32 %f<4>;
    .shared .align 4 .b8 smem_max[128];
    .loc 1 41 5
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    shr.u32 %r3, %r1, 5;
    setp.ne.s32 %p1, %r2, 0;
    @%p1 bra $L_SYNC;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r5, smem_max;
    add.s32 %r6, %r5, %r4;
    st.shared.f32 [%r6], %f1;
$L_SYNC:
    bar.sync 0;
    .loc 1 48 5
    shl.b32 %r7, %r2, 2;
    mov.u32 %r8, smem_max;
    add.s32 %r9, %r8, %r7;
    ld.shared.f32 %f2, [%r9];
    ret;
}
.file 1 "/src/argmax.cu"
"""
    )
    res = _run_lean(["audit-ptx", str(ptx), "--arch", "sm_90a", "--json"])
    assert res.returncode == 0, res.stdout + res.stderr
    k = json.loads(res.stdout)["kernels"][0]
    assert k["ok"] is True
    assert k["smem_uninit_reads"] == 0
    assert k["errors"] == []
    assert all(s["source_file"] == "/src/argmax.cu" for s in k["smem_site_reports"])
    assert [s["source_line"] for s in k["smem_site_reports"]] == [41, 48]


def test_ptx_dominating_branch_guard_across_diamond_and_prologue_tid(tmp_path: Path):
    """Dominating `tid.x <= 7` branch (far from prologue `mov %r1, %tid.x`) guards SMEM bounds."""
    nops = "\n".join(f"    add.s32 %r9, %r9, {i};" for i in range(55))
    guarded = tmp_path / "dom_guarded.ptx"
    guarded.write_text(
        f""".version 8.7
.target sm_90a
.address_size 64
.visible .entry dom_guarded() {{
    .reg .pred %p<6>;
    .reg .b32 %r<20>;
    .shared .align 16 .b8 buf[9360];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 3;
    and.b32 %r3, %r1, 7;
    mul.lo.s32 %r4, %r2, 144;
    shl.b32 %r5, %r3, 4;
    mov.u32 %r6, buf;
    add.s32 %r7, %r6, %r4;
    add.s32 %r8, %r7, %r5;
{nops}
    setp.gt.s32 %p1, %r1, 7;
    @%p1 bra $L_END;
    @%p2 bra $L_INNER;
    mov.u32 %r10, 0;
$L_INNER:
    st.shared.v4.u32 [%r8+9216], {{%r10, %r10, %r10, %r10}};
$L_END:
    ret;
}}
"""
    )
    res = _run_lean(["audit-ptx", str(guarded), "--arch", "sm_90a", "--json"])
    assert res.returncode == 0, res.stdout + res.stderr
    k = json.loads(res.stdout)["kernels"][0]
    assert k["ok"] is True
    assert k["smem_bounds_violations"] == 0
    assert k["smem_site_reports"][0]["active_lanes"] == 8
    assert k["smem_site_reports"][0]["bounds_ok"] is True

    # Removing the dominating guard must still catch the genuine +416B OOB in warp 0.
    unguarded = tmp_path / "dom_unguarded.ptx"
    unguarded.write_text(guarded.read_text().replace("@%p1 bra $L_END;", ""))
    res_bad = _run_lean(["audit-ptx", str(unguarded), "--arch", "sm_90a", "--json"])
    assert res_bad.returncode == 1
    k_bad = json.loads(res_bad.stdout)["kernels"][0]
    assert k_bad["smem_bounds_violations"] == 1
    assert any("max_end=9776B > alloc=9360B" in e for e in k_bad["errors"])


def test_sm100_tmem_nvcc_tid_alignment_mask_not_row_oob(tmp_path: Path):
    """nvcc strength-reduces `(tid.x & ~31) << 16` into `(%tid.x << 16) & 0x03E00000` (mRow=992)."""
    ptx = tmp_path / "tmem_tid_mask.ptx"
    ptx.write_text(
        """.version 8.7
.target sm_100a
.address_size 64
.visible .entry tmem_epilogue() {
    .reg .b32 %r<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 tmem_addr[4];
    tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [tmem_addr], 512;
    ld.shared.u32 %r1, [tmem_addr];
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r2, 16;
    and.b32 %r4, %r3, 65011712;
    add.s32 %r5, %r1, %r4;
    add.s32 %r6, %r5, 1048576;
    tcgen05.ld.sync.aligned.16x256b.x4.b32 {%f0, %f1}, [%r6];
    tcgen05.dealloc.cta_group::2.sync.aligned.b32 %r1, 512;
    ret;
}
"""
    )
    res = _run_lean(["audit-ptx", str(ptx), "--arch", "sm_100a", "--json"])
    assert res.returncode == 0, res.stdout + res.stderr
    k = json.loads(res.stdout)["kernels"][0]
    assert k["ok"] is True
    assert k["tmem_max_row_end"] == 32
    assert k["errors"] == []


def test_hopper_unknown_pred_compaction_soundness(tmp_path: Path):
    """Unresolved runtime predicate @%p1 on contiguous ld.shared.v4.u32 [lane*16] can trigger
    Hopper allQuadsLe2 compaction (e.g. mask=0x11111111 -> 2 conflicts); native audit-ptx must
    conservatively flag it while keeping unpredicated loads and predicated stores clean."""
    pred_ld = tmp_path / "pred_ld_b128.ptx"
    pred_ld.write_text(
        """.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_pred_ld(.param .u32 p_flag) {
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .shared .align 128 .b8 smem[1024];
    ld.param.u32 %r0, [p_flag];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, %r0;
    setp.eq.u32 %p1, %r2, 0;
    shl.b32 %r3, %r1, 4;
    mov.u32 %r4, smem;
    add.u32 %r5, %r4, %r3;
    @%p1 ld.shared.v4.u32 {%r6, %r7, %r8, %r9}, [%r5];
    ret;
}
"""
    )
    r_ld = _run_lean(["audit-ptx", str(pred_ld), "--arch", "sm_90a", "--json"])
    k_ld = json.loads(r_ld.stdout)["kernels"][0]
    assert k_ld["smem_sites_sliced"] == 1, k_ld
    assert k_ld["smem_sites_bank_conflicts"] == 1, k_ld
    assert k_ld["smem_site_reports"][0]["compaction_triggered"] is True, k_ld["smem_site_reports"][0]
    assert k_ld["smem_site_reports"][0]["has_unresolved_guard"] is True, k_ld["smem_site_reports"][0]
    assert any("allQuadsLe2" in w for w in k_ld["warnings"]), k_ld["warnings"]

    # Unpredicated contiguous ld.shared.v4.u32 [lane*16] stays 100% clean:
    unpred_ld = tmp_path / "unpred_ld_b128.ptx"
    unpred_ld.write_text(pred_ld.read_text().replace("@%p1 ld.shared.v4.u32", "ld.shared.v4.u32"))
    r_unpred = _run_lean(["audit-ptx", str(unpred_ld), "--arch", "sm_90a", "--json"])
    k_unpred = json.loads(r_unpred.stdout)["kernels"][0]
    assert k_unpred["smem_sites_sliced"] == 1, k_unpred
    assert k_unpred["smem_sites_bank_conflicts"] == 0, k_unpred

    # Unresolved predicated st.shared.v4.u32 [lane*16] stays clean (stores never compact):
    pred_st = tmp_path / "pred_st_b128.ptx"
    pred_st.write_text(
        pred_ld.read_text().replace(
            "@%p1 ld.shared.v4.u32 {%r6, %r7, %r8, %r9}, [%r5];",
            "@%p1 st.shared.v4.u32 [%r5], {%r0, %r1, %r2, %r3};",
        )
    )
    r_st = _run_lean(["audit-ptx", str(pred_st), "--arch", "sm_90a", "--json"])
    k_st = json.loads(r_st.stdout)["kernels"][0]
    assert k_st["smem_sites_sliced"] == 1, k_st
    assert k_st["smem_sites_bank_conflicts"] == 0, k_st


def test_ptx_whole_cfg_cert_and_certified_rewrite_emission(tmp_path: Path):
    """audit-ptx --emit-cert emits a kernel-checkable ptx_cfg_cert_theorem whole-CFG certificate
    and --suggest-fix --emit-cert emits certified_swizzle_rewrite_sound."""
    cfg_ptx = tmp_path / "multiblock_clean.ptx"
    cfg_ptx.write_text(
        """.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_cfg_clean() {
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .shared .align 128 .b8 smem[1024];
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    st.shared.u32 [%r2], %r1;
    st.shared.u32 [%r2+128], %r1;
    bar.sync 0;
    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra $L_ALT;
    ld.shared.u32 %r3, [%r2];
    bra $L_JOIN;
$L_ALT:
    st.shared.u32 [%r2], %r1;
$L_JOIN:
    ld.shared.u32 %r4, [%r2+128];
    ret;
}
"""
    )
    cert_cfg = tmp_path / "cfg_cert.lean"
    r1 = _run_lean(["audit-ptx", str(cfg_ptx), "--arch", "sm_90a", "--emit-cert", str(cert_cfg)])
    assert r1.returncode == 0, r1.stdout + r1.stderr
    txt1 = cert_cfg.read_text()
    assert "ptx_cfg_cert_theorem" in txt1, txt1
    chk1 = subprocess.run(
        ["lake", "env", "lean", str(cert_cfg)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert chk1.returncode == 0, chk1.stdout + chk1.stderr

    # Conflicting b128 strided load -> --suggest-fix --emit-cert emits certified_swizzle_rewrite_sound
    bad_ptx = tmp_path / "bad_swizzle.ptx"
    bad_ptx.write_text(
        """.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_bad_sw() {
    .reg .b32 %r<8>;
    .shared .align 128 .b8 smem[4096];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 7;
    shl.b32 %r3, %r2, 7;
    ld.shared.v4.u32 {%r4, %r5, %r6, %r7}, [%r3];
    ret;
}
"""
    )
    cert_fix = tmp_path / "fix_cert.lean"
    _run_lean(
        ["audit-ptx", str(bad_ptx), "--arch", "sm_90a", "--suggest-fix", "--emit-cert", str(cert_fix)]
    )
    txt2 = cert_fix.read_text()
    assert "certified_swizzle_rewrite_sound" in txt2, txt2
    chk2 = subprocess.run(
        ["lake", "env", "lean", str(cert_fix)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert chk2.returncode == 0, chk2.stdout + chk2.stderr

    # Fail-closed CFG lowering regression: overwriting an address register via ld.shared must
    # invalidate the register rather than emitting a stale ptx_cfg_cert_theorem.
    stale_ptx = tmp_path / "stale_ld_overwrite.ptx"
    stale_ptx.write_text(
        """.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_stale_ld() {
    .reg .b32 %r<4>;
    .shared .align 128 .b8 smem[1024];
    mov.u32 %r1, %tid.x;
    shl.b32 %r2, %r1, 2;
    ld.shared.u32 %r2, [%r2];
    ld.shared.u32 %r3, [%r2];
    ret;
}
"""
    )
    cert_stale = tmp_path / "stale_cert.lean"
    r_stale = _run_lean(["audit-ptx", str(stale_ptx), "--arch", "sm_90a", "--emit-cert", str(cert_stale)])
    assert r_stale.returncode == 0, r_stale.stdout + r_stale.stderr
    txt_stale = cert_stale.read_text() if cert_stale.exists() else ""
    assert "ptx_cfg_cert_theorem" not in txt_stale, txt_stale

    # Explicitly predicated compactable load under a divergent branch must ALSO widen to
    # CompactedBankConflictFree and refuse to emit a bogus ptx_cfg_cert_theorem on 16*l!
    div_pred_ptx = tmp_path / "div_pred_b128.ptx"
    div_pred_ptx.write_text(
        """.version 8.5
.target sm_90a
.address_size 64
.visible .entry k_div_pred(.param .u32 p_flag) {
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .shared .align 128 .b8 smem[1024];
    ld.param.u32 %r0, [p_flag];
    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, %r0;
    setp.eq.u32 %p1, %r2, 0;
    mov.pred %p2, 1;
    shl.b32 %r5, %r1, 4;
    @!%p1 bra $L_SKIP;
    @%p2 ld.shared.v4.u32 {%r6, %r7, %r8, %r9}, [%r5];
$L_SKIP:
    ret;
}
"""
    )
    cert_div = tmp_path / "div_pred_cert.lean"
    r_div = _run_lean(["audit-ptx", str(div_pred_ptx), "--arch", "sm_90a", "--emit-cert", str(cert_div)])
    assert r_div.returncode == 0, r_div.stdout + r_div.stderr
    txt_div = cert_div.read_text() if cert_div.exists() else ""
    assert "ptx_cfg_cert_theorem" not in txt_div, txt_div
