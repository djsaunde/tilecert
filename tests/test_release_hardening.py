"""Regression tests for pre-v0.2.0 full-repo audit hardening across Lean CLI, Python CLI, baseline/SARIF, and hygiene."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_CLI = REPO_ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
PY = sys.executable


def _run_lean(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(LEAN_CLI), *args], cwd=str(REPO_ROOT), text=True, capture_output=True)


def _run_py_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "python"))
    return subprocess.run([PY, "-m", "tilecert", *args], cwd=str(REPO_ROOT), env=env, text=True, capture_output=True)


# ---------------------------------------------------------------------------
# 1. Version & packaging surface
# ---------------------------------------------------------------------------

def test_versions_match_0_2_0() -> None:
    from tilecert import __version__

    assert __version__ == "0.2.0"
    r_py = _run_py_cli("--version")
    assert r_py.returncode == 0
    assert r_py.stdout.strip() == "tilecert 0.2.0"

    r_lean = _run_lean("--version")
    assert r_lean.returncode == 0
    assert r_lean.stdout.strip() == "tilecert-lean 0.2.0"


# ---------------------------------------------------------------------------
# 2. Lean CLI robustness & edge cases
# ---------------------------------------------------------------------------

def test_lean_cli_rejects_binary_and_missing_files_cleanly(tmp_path: Path) -> None:
    bad_bin = tmp_path / "binary.ptx"
    bad_bin.write_bytes(b"\x7fELF\x02\x01\xff\xfe\x00\x80\x81")
    for sub in ("audit-ptx", "audit-amdgpu", "audit-ttgir"):
        r = _run_lean(sub, str(bad_bin))
        assert r.returncode == 2, f"{sub} on binary: rc={r.returncode} stderr={r.stderr}"
        assert "ERROR:" in r.stderr
        assert "invalid UTF-8" in r.stderr or "UTF-8" in r.stderr

    missing = tmp_path / "does_not_exist.ptx"
    r_miss = _run_lean("audit-ptx", str(missing))
    assert r_miss.returncode == 2
    assert "ERROR:" in r_miss.stderr


def test_lean_cli_missing_baseline_emits_no_stdout(tmp_path: Path) -> None:
    ptx = tmp_path / "k.ptx"
    ptx.write_text(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry k() { ret; }\n")
    r = _run_lean("audit-ptx", str(ptx), "--json", "--baseline", str(tmp_path / "nope.json"))
    assert r.returncode == 2
    assert r.stdout.strip() == ""
    assert "ERROR:" in r.stderr


def test_lean_cli_sm80_layout_check_and_tma_512_alignment() -> None:
    r_sm80 = _run_lean("check", "--arch", "sm80", "--layout", "Layout<(8,8),(8,1)>")
    assert r_sm80.returncode == 0, r_sm80.stderr + r_sm80.stdout

    r_tma = _run_lean("check-tma", "--mode", "SW128_32B", "--base", "512", "--arch", "sm100")
    assert r_tma.returncode == 0, r_tma.stderr + r_tma.stdout

    r_tma_bad = _run_lean("check-tma", "--mode", "SW128_32B", "--base", "256", "--arch", "sm100")
    assert r_tma_bad.returncode == 1


def test_lean_cli_flag_validation_and_aliases() -> None:
    # --ptx-expr alias works in optimize (conflict-free swizzle synthesized for 2D stride-128 access)
    r_opt = _run_lean("optimize", "--ptx-expr", "(add (mul (shr l 2) 128) (mul (and l 3) 16))", "--width", "b128")
    assert r_opt.returncode == 0, r_opt.stderr + r_opt.stdout
    assert "STATUS=OPTIMIZED" in r_opt.stdout or "STATUS=ALREADY_CLEAN" in r_opt.stdout

    # Invalid arch rejected on audit-ptx / audit-ttgir
    assert _run_lean("audit-ptx", "--arch", "bogus_arch").returncode == 2
    assert _run_lean("audit-ttgir", "--arch", "bogus_arch").returncode == 2

    # Invalid access-mode rejected
    assert _run_lean("check", "--layout", "Layout<(8,8),(8,1)>", "--access-mode", "bogus").returncode == 2

    # Inverted min/max log-row rejected
    assert _run_lean("check-parametric", "--swizzle-grid", "--min-log-row", "12", "--max-log-row", "7").returncode == 2

    # Universal --help works across subcommands
    for sub in ("audit-ptx", "audit-amdgpu", "audit-ttgir", "check", "check-tma", "check-parametric", "optimize-parametric"):
        rh = _run_lean(sub, "--help")
        assert rh.returncode == 0, f"{sub} --help failed: {rh.stderr}"


def test_lean_cli_single_line_ptx_entry_and_site_json_fields(tmp_path: Path) -> None:
    ptx_one = tmp_path / "oneline.ptx"
    ptx_one.write_text(
        ".version 8.5\n.target sm_90a\n.address_size 64\n"
        ".visible .entry one_line_k() { ret; }\n"
    )
    r1 = _run_lean("audit-ptx", str(ptx_one), "--arch", "sm_90a", "--json")
    assert r1.returncode == 0, r1.stderr
    doc1 = json.loads(r1.stdout)
    assert len(doc1["kernels"]) == 1
    assert doc1["kernels"][0]["name"] == "one_line_k"

    ptx_site = tmp_path / "site.ptx"
    ptx_site.write_text(
        ".version 8.5\n.target sm_90a\n.address_size 64\n"
        ".visible .entry site_k() {\n"
        "  .shared .align 16 .b8 smem[512];\n"
        "  .reg .b32 %r<5>;\n"
        "  mov.u32 %r0, smem;\n"
        "  mov.u32 %r1, %tid.x;\n"
        "  shl.b32 %r2, %r1, 2;\n"
        "  add.u32 %r3, %r0, %r2;\n"
        "  st.shared.u32 [%r3], %r1;\n"
        "  ld.shared.u32 %r4, [%r3];\n"
        "  ret;\n"
        "}\n"
    )
    r = _run_lean("audit-ptx", str(ptx_site), "--arch", "sm_90a", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    k = doc["kernels"][0]
    assert len(k["smem_site_reports"]) >= 1
    site = k["smem_site_reports"][0]
    assert "misaligned" in site
    assert "write_race" in site


def test_lean_cli_json_escapes_control_chars(tmp_path: Path) -> None:
    ptx = tmp_path / "ctrl.ptx"
    ptx.write_text(
        '.version 8.5\n.target sm_90a\n.address_size 64\n'
        '.file 1 "dir/bad\x07file.cu"\n'
        '.visible .entry k() {\n'
        '  .shared .align 16 .b8 smem[512];\n'
        '  .reg .b32 %r<5>;\n'
        '  .loc 1 10 0\n'
        '  mov.u32 %r0, smem;\n'
        '  mov.u32 %r1, %tid.x;\n'
        '  shl.b32 %r2, %r1, 2;\n'
        '  add.u32 %r3, %r0, %r2;\n'
        '  st.shared.u32 [%r3], %r1;\n'
        '  ld.shared.u32 %r4, [%r3];\n'
        '  ret;\n'
        '}\n'
    )
    r = _run_lean("audit-ptx", str(ptx), "--arch", "sm_90a", "--json")
    assert r.returncode == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["kernels"][0]["smem_site_reports"][0]["source_file"] == "dir/bad\x07file.cu"


def test_lean_cli_ttgir_fp4_padded_false(tmp_path: Path) -> None:
    ttgir = tmp_path / "fp4_false.ttgir"
    ttgir.write_text(
        '#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16, fp4Padded = false}>\n'
        'module attributes {"ttg.target" = "cuda:100"} {\n'
        '  tt.func public @k() {\n'
        '    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem>\n'
        '    tt.return\n'
        '  }\n'
        '}\n'
    )
    r = _run_lean("audit-ttgir", str(ttgir), "--json")
    assert r.returncode == 0, r.stderr + r.stdout
    doc = json.loads(r.stdout)
    assert len(doc["shared_allocs"]) == 1
    assert doc["shared_allocs"][0]["valid"] is True


# ---------------------------------------------------------------------------
# 3. Python baseline.py, SARIF, audit, and compare hardening
# ---------------------------------------------------------------------------

def test_baseline_extracts_parametric_grid_and_skips_ptxas_fused(tmp_path: Path) -> None:
    from tilecert.baseline import extract_findings, findings_to_sarif, main as baseline_main

    report = {
        "files": [
            {
                "source_file": "k.ptx",
                "kernels": [{
                    "name": "my_k",
                    "smem_site_reports": [
                        {
                            "pc": 1, "opcode": "ld.shared.b32", "max_way": 4,
                            "bank_conflict_free": False, "impact_tier": "likely-ptxas-fused",
                        },
                        {
                            "pc": 2, "opcode": "ld.shared.b32", "max_way": 8,
                            "bank_conflict_free": False, "impact_tier": "confirmed",
                            "in_loop": True,
                        },
                    ],
                    "parametric_sites": [
                        {
                            "pc": 3, "opcode": "ld.shared.v4.b32", "param_name": "stride",
                            "verdict": "ALWAYS_CONFLICT", "periodicity_proved": True,
                            "kind": "load", "worst_way": 4, "access_bytes": 16,
                            "precondition": "ALWAYS_CONFLICT",
                        },
                        {
                            "pc": 4, "opcode": "atom.shared.add.u32", "param_name": "stride",
                            "verdict": "ALWAYS_CONFLICT", "periodicity_proved": True,
                            "kind": "atomic", "worst_way": 32,
                        },
                    ],
                }],
            },
            {
                "mode": "swizzle-grid",
                "verified": False,
                "source": ".tilecert-grid.json",
                "counterexample": {"param_n": 16384, "swizzle": "Swizzle<3,4,2>", "row_bytes": 32768, "reason": "abs(S) < B"},
            },
        ]
    }
    findings = extract_findings(report)
    cats = [f["category"] for f in findings]
    assert cats.count("bank_conflict") == 1  # skipped likely-ptxas-fused
    assert cats.count("parametric_bank_conflict") == 1  # skipped atomic
    assert cats.count("parametric_grid_failure") == 1

    sarif = findings_to_sarif(findings)
    assert sarif["runs"][0]["tool"]["driver"]["version"] == "0.2.0"
    rule_ids = {r["id"] for r in sarif["runs"][0]["tool"]["driver"]["rules"]}
    for res in sarif["runs"][0]["results"]:
        assert res["ruleId"] in rule_ids
        uri = res["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        assert "<" not in uri and ">" not in uri
    for r in sarif["runs"][0]["tool"]["driver"]["rules"]:
        assert "defaultConfiguration" in r

    # baseline CLI exits 2 cleanly on missing file
    assert baseline_main(["--current", str(tmp_path / "missing.json")]) == 2


def test_merge_sarif_registers_all_rule_ids() -> None:
    from tilecert.cli import merge_sarif_docs

    merged = merge_sarif_docs(
        [(
            {
                "runs": [{
                    "results": [{
                        "ruleId": "tilecert/parametric-grid-failure",
                        "level": "error",
                        "message": {"text": "grid failed"},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": ".tilecert-grid.json"}}}],
                    }]
                }]
            },
            ".tilecert-grid.json",
        )],
        base_dir=str(REPO_ROOT),
    )
    driver = merged["runs"][0]["tool"]["driver"]
    assert driver["version"] == "0.2.0"
    assert any(r["id"] == "tilecert/parametric-grid-failure" for r in driver["rules"])


def test_python_audit_quiet_ttgir_conflict_and_bad_targets(tmp_path: Path) -> None:
    # Quiet mode must still fail on TTGIR conflict when --fail-on-conflict is passed
    ttgir = tmp_path / "bad_swiz.ttgir"
    ttgir.write_text(
        '#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>\n'
        'module attributes {"ttg.target" = "hip:gfx950"} {\n'
        '  tt.func public @k() {\n'
        '    %0 = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #shared, #smem>\n'
        '    tt.return\n'
        '  }\n'
        '}\n'
    )
    r_q = _run_py_cli("audit", str(ttgir), "-q", "--fail-on-conflict")
    assert r_q.returncode == 1, r_q.stderr + r_q.stdout

    # Missing explicit file returns exit 2
    assert _run_py_cli("audit", str(tmp_path / "missing.ptx")).returncode == 2

    # Unsupported explicit file returns exit 2
    txt = tmp_path / "notes.txt"
    txt.write_text("hello\n")
    assert _run_py_cli("audit", str(txt)).returncode == 2

    # Missing --baseline returns exit 2 cleanly
    ptx = tmp_path / "ok.ptx"
    ptx.write_text(".version 8.5\n.target sm_90a\n.address_size 64\n.visible .entry k() { ret; }\n")
    r_base = _run_py_cli("audit", str(ptx), "--baseline", str(tmp_path / "missing_base.json"))
    assert r_base.returncode == 2
    assert "ERROR:" in r_base.stderr

    # `--layout=...` equals syntax works in `tilecert check`
    r_eq = _run_py_cli("check", "--layout=Layout<(8,8),(8,1)>", "--arch=sm90")
    assert r_eq.returncode == 0, r_eq.stderr + r_eq.stdout


def test_compare_hardening_isa_mismatch_uninit_added_kernel_and_missing_file(tmp_path: Path) -> None:
    from tilecert.cli import compare_ptx_reports

    # Missing file via CLI exits 2 cleanly (no Python traceback)
    r_miss = _run_py_cli("compare", str(tmp_path / "a.ptx"), str(tmp_path / "b.ptx"))
    assert r_miss.returncode == 2
    assert "Traceback" not in r_miss.stderr
    assert "ERROR:" in r_miss.stderr

    # ISA mismatch (PTX vs TTGIR) fails cleanly
    mismatch = compare_ptx_reports({"kernels": []}, {"isa": "ttgir", "shared_allocs": []})
    assert mismatch["passed"] is False
    assert any("ISA MISMATCH" in r for r in mismatch["regressions"])

    # Uninitialized error regression is no longer silently ignored
    uninit = compare_ptx_reports(
        {"kernels": [{"name": "k", "errors": [], "smem_site_reports": []}]},
        {"kernels": [{"name": "k", "errors": ["Uninitialized read at pc=4"], "smem_site_reports": []}]},
    )
    assert uninit["passed"] is False
    assert uninit["kernels"][0]["status"] == "ERROR_REGRESSION"
    assert "parametric_regression" in uninit["kernels"][0]

    # Newly added kernel with bank conflicts fails compare
    added = compare_ptx_reports(
        {"kernels": [{"name": "k1", "errors": [], "smem_site_reports": []}]},
        {"kernels": [
            {"name": "k1", "errors": [], "smem_site_reports": []},
            {"name": "k2", "errors": [], "smem_sites_bank_conflicts": 2, "smem_site_reports": []},
        ]},
    )
    assert added["passed"] is False
    assert any("ADDED KERNEL CONFLICT" in r for r in added["regressions"])


# ---------------------------------------------------------------------------
# 4. Lean hygiene checker hardening
# ---------------------------------------------------------------------------

def test_check_lean_hygiene_nested_comments_private_axiom_and_dotted_theorems(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("check_lean_hygiene", REPO_ROOT / "scripts" / "check_lean_hygiene.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Nested block comments and string literals
    src = 'def s := "sorry -- not a comment /- also not -/"\n/- outer /- inner -/ sorry -/\nprivate axiom bad : True\n'
    stripped = mod.strip_lean_comments(src)
    assert "sorry" not in stripped
    assert "private axiom bad" in stripped

    f = tmp_path / "TileCert" / "Bad.lean"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("namespace Foo\nprivate axiom nope : True\ntheorem Bar.baz : True := trivial\nend Foo\n")
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        bad, thms = mod.check_files(["TileCert/Bad.lean"])
    finally:
        os.chdir(old_cwd)
    assert any("private axiom nope" in h for h in bad)
    assert "Foo.Bar.baz" in thms
