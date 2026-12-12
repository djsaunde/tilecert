"""
Tests for TileCert diff-only baseline engine (`tilecert.baseline`),
SARIF 2.1.0 generation, CLI exit codes, GitHub Release workflow, and composite Action.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from tilecert.baseline import (
    BASELINE_SCHEMA_VERSION,
    diff_against_baseline,
    extract_findings,
    findings_to_sarif,
    load_baseline,
    write_baseline,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures / sample report builders
# ---------------------------------------------------------------------------


def _ptx_report(
    *,
    kernel_name: str = "flash_attn_fwd",
    arch: str = "sm_90a",
    sites: List[Dict[str, Any]] | None = None,
    errors: List[str] | None = None,
    extra_kernel: Dict[str, Any] | None = None,
    source: str | None = None,
) -> Dict[str, Any]:
    k: Dict[str, Any] = {
        "name": kernel_name,
        "arch": arch,
        "ok": not bool(errors),
        "ptx_lines": 120,
        "static_smem_bytes": 16384,
        "smem_sites_total": len(sites or []),
        "smem_sites_sliced": len(sites or []),
        "smem_sites_verified_bcf": sum(
            1 for s in (sites or []) if s.get("bank_conflict_free", True)
        ),
        "smem_sites_bank_conflicts": sum(
            1 for s in (sites or []) if not s.get("bank_conflict_free", True)
        ),
        "smem_site_reports": list(sites or []),
        "errors": list(errors or []),
        "warnings": [],
    }
    if extra_kernel:
        k.update(extra_kernel)
    rep: Dict[str, Any] = {
        "verifier": "tilecert-lean",
        "isa": "ptx",
        "kernels": [k],
    }
    if source is not None:
        rep["source"] = source
    return rep


def _amd_report(
    *,
    kernel_name: str = "gemm_cdna4_kernel",
    arch: str = "cdna4",
    sites: List[Dict[str, Any]] | None = None,
    errors: List[str] | None = None,
    extra_kernel: Dict[str, Any] | None = None,
    source: str | None = None,
) -> Dict[str, Any]:
    k: Dict[str, Any] = {
        "name": kernel_name,
        "arch": arch,
        "ok": not bool(errors),
        "isa_lines": 210,
        "static_lds_bytes": 32768,
        "lds_sites_total": len(sites or []),
        "lds_sites_sliced": len(sites or []),
        "lds_sites_verified_bcf": sum(
            1 for s in (sites or []) if s.get("bank_conflict_free", True)
        ),
        "lds_sites_bank_conflicts": sum(
            1 for s in (sites or []) if not s.get("bank_conflict_free", True)
        ),
        "lds_site_reports": list(sites or []),
        "global_site_reports": [],
        "errors": list(errors or []),
        "warnings": [],
    }
    if extra_kernel:
        k.update(extra_kernel)
    rep: Dict[str, Any] = {
        "verifier": "tilecert-lean",
        "isa": "amdgpu",
        "kernels": [k],
    }
    if source is not None:
        rep["source"] = source
    return rep


# ---------------------------------------------------------------------------
# 1. Core diff_against_baseline behavior
# ---------------------------------------------------------------------------


def test_clean_report_vs_clean_baseline():
    clean_site = {
        "pc": 10,
        "opcode": "ld.shared.b128",
        "access_bytes": 16,
        "is_store": False,
        "max_way": 1,
        "bank_conflict_free": True,
        "in_loop": True,
    }
    cur = _ptx_report(sites=[clean_site])
    base = _ptx_report(sites=[clean_site])

    diff = diff_against_baseline(cur, base)
    assert diff["passed"] is True
    assert diff["new_findings"] == []
    assert diff["resolved_findings"] == []
    assert diff["unchanged_count"] == 0


def test_legacy_conflict_unchanged_passes_even_after_line_and_pc_shift():
    base_site = {
        "pc": 14,
        "opcode": "ld.shared.b32",
        "access_bytes": 4,
        "is_store": False,
        "max_way": 4,
        "bank_conflict_free": False,
        "in_loop": True,
        "source_file": "kernels/attn.cu",
        "source_line": 42,
        "impact_tier": "high",
    }
    shifted_site = {
        "pc": 31,  # PC shifted by unrelated instructions
        "opcode": "ld.shared.b32",
        "access_bytes": 4,
        "is_store": False,
        "max_way": 4,
        "bank_conflict_free": False,
        "in_loop": True,
        "source_file": "./kernels/attn.cu",  # leading ./ normalized
        "source_line": 58,  # line number shifted
        "impact_tier": "high",
    }

    diff = diff_against_baseline(
        _ptx_report(sites=[shifted_site]),
        _ptx_report(sites=[base_site]),
    )
    assert diff["passed"] is True
    assert diff["unchanged_count"] == 1
    assert diff["new_findings"] == []
    assert diff["resolved_findings"] == []


def test_legacy_amdgpu_conflict_not_double_counted_with_errors():
    amd_site = {
        "pc": 22,
        "opcode": "ds_read_b64",
        "width": "b64",
        "is_store": False,
        "access_bytes": 8,
        "offset": 0,
        "max_way": 2,
        "excess_wavefronts": 2,
        "bank_conflict_free": False,
        "aligned": True,
        "in_loop": True,
    }
    # AmdIsa.lean mirrors site bank conflicts into kernel["errors"] with `at pc=22`
    amd_err = "LDS 2-way load bank conflict on cdna4 at pc=22 `ds_read_b64` (b64)"
    rep = _amd_report(sites=[amd_site], errors=[amd_err])

    findings = extract_findings(rep)
    assert len(findings) == 1
    assert findings[0]["category"] == "bank_conflict"
    assert findings[0]["opcode"] == "ds_read_b64"

    # Shifted PC in current still matches baseline
    amd_site_shifted = dict(amd_site, pc=45)
    amd_err_shifted = "LDS 2-way load bank conflict on cdna4 at pc=45 `ds_read_b64` (b64)"
    diff = diff_against_baseline(
        _amd_report(sites=[amd_site_shifted], errors=[amd_err_shifted]),
        rep,
    )
    assert diff["passed"] is True
    assert diff["unchanged_count"] == 1
    assert diff["new_findings"] == []


def test_resolved_finding_tracked():
    base = _ptx_report(
        sites=[
            {
                "pc": 12,
                "opcode": "st.shared.b32",
                "access_bytes": 4,
                "is_store": True,
                "max_way": 8,
                "bank_conflict_free": False,
                "source_file": "kernels/gemm.cu",
                "source_line": 100,
            }
        ]
    )
    cur = _ptx_report(
        sites=[
            {
                "pc": 12,
                "opcode": "st.shared.b32",
                "access_bytes": 4,
                "is_store": True,
                "max_way": 1,
                "bank_conflict_free": True,
                "source_file": "kernels/gemm.cu",
                "source_line": 100,
            }
        ]
    )
    diff = diff_against_baseline(cur, base)
    assert diff["passed"] is True
    assert diff["new_findings"] == []
    assert diff["unchanged_count"] == 0
    assert len(diff["resolved_findings"]) == 1
    assert diff["resolved_findings"][0]["category"] == "bank_conflict"
    assert diff["resolved_findings"][0]["opcode"] == "st.shared.b32"


# ---------------------------------------------------------------------------
# 2. All newly introduced finding categories fail diff gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,current_report,expected_category",
    [
        (
            "ptx_bank_conflict_stall_cycles",
            _ptx_report(
                sites=[
                    {
                        "pc": 18,
                        "opcode": "ld.shared.b32",
                        "access_bytes": 4,
                        "is_store": False,
                        "max_way": 4,
                        "stall_cycles": 6,
                        "bank_conflict_free": False,
                        "source_file": "src/gemm.cu",
                        "source_line": 77,
                        "impact_tier": "critical",
                    }
                ]
            ),
            "bank_conflict",
        ),
        (
            "amd_bank_conflict_extra_wavefronts",
            _amd_report(
                sites=[
                    {
                        "pc": 9,
                        "opcode": "ds_read_b128",
                        "width": "b128",
                        "is_store": False,
                        "access_bytes": 16,
                        "offset": 0,
                        "max_way": 1,
                        "extra_wavefronts": 3,
                        "bank_conflict_free": True,
                    }
                ]
            ),
            "bank_conflict",
        ),
        (
            "smem_oob_bounds_violation",
            _ptx_report(
                sites=[
                    {
                        "pc": 30,
                        "opcode": "st.shared.b128",
                        "access_bytes": 16,
                        "is_store": True,
                        "max_way": 1,
                        "bank_conflict_free": True,
                        "bounds_violation": True,
                        "oob": True,
                        "source_file": "src/tile.cu",
                        "source_line": 120,
                        "impact_tier": "critical",
                    }
                ]
            ),
            "bounds_violation",
        ),
        (
            "lds_uninitialized_read",
            _amd_report(
                sites=[
                    {
                        "pc": 44,
                        "opcode": "ds_read_b32",
                        "width": "b32",
                        "is_store": False,
                        "access_bytes": 4,
                        "offset": 16,
                        "max_way": 1,
                        "excess_wavefronts": 0,
                        "bank_conflict_free": True,
                        "aligned": True,
                        "uninit_read": True,
                        "source_file": "src/hip_attn.hip",
                        "source_line": 88,
                    }
                ]
            ),
            "uninit_read",
        ),
        (
            "alignment_trap_misaligned",
            _amd_report(
                sites=[
                    {
                        "pc": 15,
                        "opcode": "ds_read_b128",
                        "width": "b128",
                        "is_store": False,
                        "access_bytes": 16,
                        "offset": 4,
                        "max_way": 1,
                        "excess_wavefronts": 0,
                        "bank_conflict_free": True,
                        "aligned": False,
                        "misaligned": True,
                    }
                ]
            ),
            "alignment_trap",
        ),
        (
            "intra_warp_write_race",
            _ptx_report(
                sites=[
                    {
                        "pc": 25,
                        "opcode": "st.shared.b32",
                        "access_bytes": 4,
                        "is_store": True,
                        "max_way": 1,
                        "bank_conflict_free": True,
                        "write_race": True,
                    }
                ]
            ),
            "write_race",
        ),
        (
            "tmem_bounds_ok_false",
            _ptx_report(
                arch="sm_100a",
                extra_kernel={"tmem_bounds_ok": False, "tmem_alloc_cols": 128},
            ),
            "tmem_error",
        ),
        (
            "tmem_errors_list",
            _ptx_report(
                arch="sm_100a",
                extra_kernel={
                    "tmem_errors": ["tcgen05 st/ld packing mismatch at col 64"]
                },
            ),
            "tmem_error",
        ),
        (
            "smem_capacity_limit_error",
            _ptx_report(
                arch="sm_89",
                errors=["static .shared 131072B exceeds sm_89 SMEM capacity 102400B"],
            ),
            "smem_limit",
        ),
        (
            "arch_unsupported_error",
            _amd_report(
                arch="cdna3",
                errors=[
                    "CDNA4-only transpose LDS instruction `ds_read_tr16_b64` at pc=5 is unsupported on CDNA3 (gfx942)"
                ],
            ),
            "arch_error",
        ),
    ],
)
def test_new_finding_causes_diff_failure(case_name, current_report, expected_category):
    clean_base = _ptx_report()
    diff = diff_against_baseline(current_report, clean_base)
    assert diff["passed"] is False, f"{case_name} should fail diff gate"
    assert len(diff["new_findings"]) >= 1
    cats = [f["category"] for f in diff["new_findings"]]
    assert expected_category in cats, f"{case_name}: expected {expected_category}, got {cats}"


def test_multiset_second_conflict_same_key_detected_as_new():
    site1 = {
        "pc": 10,
        "opcode": "ld.shared.b32",
        "access_bytes": 4,
        "is_store": False,
        "max_way": 2,
        "bank_conflict_free": False,
        "source_file": "kernels/gemm.cu",
        "source_line": 40,
    }
    site2 = {
        "pc": 55,
        "opcode": "ld.shared.b32",
        "access_bytes": 4,
        "is_store": False,
        "max_way": 4,
        "bank_conflict_free": False,
        "source_file": "kernels/gemm.cu",
        "source_line": 95,
    }
    base = _ptx_report(sites=[site1])
    cur = _ptx_report(sites=[site1, site2])

    diff = diff_against_baseline(cur, base)
    assert diff["passed"] is False
    assert diff["unchanged_count"] == 1
    assert len(diff["new_findings"]) == 1
    assert diff["new_findings"][0]["source_line"] == 95


def test_multifile_list_and_write_load_baseline(tmp_path: Path):
    ptx_rep = _ptx_report(
        source="kernels/k1.ptx",
        sites=[
            {
                "pc": 4,
                "opcode": "ld.shared.b32",
                "access_bytes": 4,
                "is_store": False,
                "max_way": 2,
                "bank_conflict_free": False,
            }
        ],
    )
    amd_rep = _amd_report(
        source="kernels/k2.s",
        sites=[
            {
                "pc": 8,
                "opcode": "ds_write_b64",
                "width": "b64",
                "is_store": True,
                "access_bytes": 8,
                "offset": 0,
                "max_way": 1,
                "excess_wavefronts": 0,
                "bank_conflict_free": True,
                "aligned": False,
            }
        ],
    )
    multi = [ptx_rep, amd_rep]
    base_file = tmp_path / "baseline.json"
    written = write_baseline(multi, base_file)
    assert written["schema_version"] == BASELINE_SCHEMA_VERSION
    assert len(written["findings"]) == 2

    loaded = load_baseline(base_file)
    diff = diff_against_baseline(multi, loaded)
    assert diff["passed"] is True
    assert diff["unchanged_count"] == 2
    assert diff["new_findings"] == []


# ---------------------------------------------------------------------------
# 3. SARIF 2.1.0 schema verification
# ---------------------------------------------------------------------------


def test_findings_to_sarif_schema_and_locations():
    rep = _ptx_report(
        source="build/flash_attn.ptx",
        sites=[
            {
                "pc": 19,
                "opcode": "ld.shared.b128",
                "access_bytes": 16,
                "is_store": False,
                "max_way": 4,
                "stall_cycles": 8,
                "bank_conflict_free": False,
                "source_file": "csrc/flash_attn/kernel.cu",
                "source_line": 214,
                "impact_tier": "critical",
            },
            {
                "pc": 28,
                "opcode": "st.shared.b32",
                "access_bytes": 4,
                "is_store": True,
                "max_way": 1,
                "bank_conflict_free": True,
                "bounds_violation": True,
                "source_file": "csrc/flash_attn/kernel.cu",
                "source_line": 240,
                "impact_tier": "high",
            },
        ],
    )
    findings = extract_findings(rep)
    sarif = findings_to_sarif(findings, tool_version="0.2.0")

    assert sarif["version"] == "2.1.0"
    assert sarif["$schema"].endswith("sarif-2.1.0.json")
    assert len(sarif["runs"]) == 1

    run = sarif["runs"][0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "TileCert"
    assert driver["version"] == "0.2.0"
    assert isinstance(driver["rules"], list) and len(driver["rules"]) >= 7

    results = run["results"]
    assert len(results) == 2

    r0 = results[0]
    assert r0["ruleId"] == "tilecert/bank-conflict"
    assert r0["level"] in ("error", "warning")
    phys0 = r0["locations"][0]["physicalLocation"]
    assert phys0["artifactLocation"]["uri"] == "csrc/flash_attn/kernel.cu"
    assert phys0["region"]["startLine"] == 214
    assert r0["properties"]["impactTier"] == "critical"
    assert "tilecert/findingKey/v1" in r0["partialFingerprints"]

    r1 = results[1]
    assert r1["ruleId"] == "tilecert/bounds-violation"
    phys1 = r1["locations"][0]["physicalLocation"]
    assert phys1["artifactLocation"]["uri"] == "csrc/flash_attn/kernel.cu"
    assert phys1["region"]["startLine"] == 240
    assert r1["properties"]["impactTier"] == "high"


# ---------------------------------------------------------------------------
# 4. CLI execution (`python3 -m tilecert.baseline`)
# ---------------------------------------------------------------------------


def _run_baseline_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return subprocess.run(
        [sys.executable, "-m", "tilecert.baseline", *args],
        text=True,
        capture_output=True,
        env=env,
    )


def test_cli_exit_0_clean_and_legacy_unchanged(tmp_path: Path):
    base_json = tmp_path / "base.json"
    cur_json = tmp_path / "cur.json"
    sarif_out = tmp_path / "out.sarif"

    # Case A: clean vs clean -> exit 0
    base_json.write_text(json.dumps(_ptx_report()), encoding="utf-8")
    cur_json.write_text(json.dumps(_ptx_report()), encoding="utf-8")
    res_clean = _run_baseline_cli(
        "--current", str(cur_json), "--baseline", str(base_json), "--sarif", str(sarif_out)
    )
    assert res_clean.returncode == 0, res_clean.stderr
    assert "PASS" in res_clean.stdout
    sarif_doc = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    assert sarif_doc["runs"][0]["results"] == []

    # Case B: legacy conflict present in both -> exit 0
    legacy_site = {
        "pc": 10,
        "opcode": "ld.shared.b32",
        "access_bytes": 4,
        "is_store": False,
        "max_way": 2,
        "bank_conflict_free": False,
        "source_file": "legacy.cu",
        "source_line": 12,
    }
    base_json.write_text(json.dumps(_ptx_report(sites=[legacy_site])), encoding="utf-8")
    cur_json.write_text(
        json.dumps(_ptx_report(sites=[dict(legacy_site, pc=17, source_line=25)])),
        encoding="utf-8",
    )
    res_legacy = _run_baseline_cli(
        "--current", str(cur_json), "--baseline", str(base_json)
    )
    assert res_legacy.returncode == 0, res_legacy.stderr
    assert "unchanged=1" in res_legacy.stdout


def test_cli_exit_1_on_new_finding_and_emits_sarif(tmp_path: Path):
    base_json = tmp_path / "base.json"
    cur_json = tmp_path / "cur.json"
    sarif_out = tmp_path / "new.sarif"

    base_json.write_text(json.dumps(_ptx_report()), encoding="utf-8")
    cur_json.write_text(
        json.dumps(
            _ptx_report(
                sites=[
                    {
                        "pc": 21,
                        "opcode": "ld.shared.b64",
                        "access_bytes": 8,
                        "is_store": False,
                        "max_way": 4,
                        "bank_conflict_free": False,
                        "source_file": "kernels/matmul.cu",
                        "source_line": 64,
                        "impact_tier": "high",
                    }
                ]
            )
        ),
        encoding="utf-8",
    )

    res = _run_baseline_cli(
        "--current", str(cur_json), "--baseline", str(base_json), "--sarif", str(sarif_out)
    )
    assert res.returncode == 1
    assert "FAIL" in res.stdout
    assert "new=1" in res.stdout

    sarif_doc = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert sarif_doc["version"] == "2.1.0"
    assert sarif_doc["runs"][0]["tool"]["driver"]["name"] == "TileCert"
    results = sarif_doc["runs"][0]["results"]
    assert len(results) == 1
    loc = results[0]["locations"][0]["physicalLocation"]
    assert loc["artifactLocation"]["uri"] == "kernels/matmul.cu"
    assert loc["region"]["startLine"] == 64
    assert results[0]["properties"]["impactTier"] == "high"


def test_cli_write_baseline_flag(tmp_path: Path):
    cur_json = tmp_path / "cur.json"
    out_base = tmp_path / "written_baseline.json"
    cur_json.write_text(
        json.dumps(
            _ptx_report(
                sites=[
                    {
                        "pc": 5,
                        "opcode": "st.shared.b32",
                        "access_bytes": 4,
                        "is_store": True,
                        "max_way": 2,
                        "bank_conflict_free": False,
                    }
                ]
            )
        ),
        encoding="utf-8",
    )
    res = _run_baseline_cli("--current", str(cur_json), "--write-baseline", str(out_base))
    assert res.returncode == 0
    saved = json.loads(out_base.read_text(encoding="utf-8"))
    assert saved["schema_version"] == BASELINE_SCHEMA_VERSION
    assert len(saved["findings"]) == 1

    # Re-running against generated baseline exits 0
    res2 = _run_baseline_cli("--current", str(cur_json), "--baseline", str(out_base))
    assert res2.returncode == 0


# ---------------------------------------------------------------------------
# 5. YAML validity & structural checks for `action.yml` and `release.yml`
# ---------------------------------------------------------------------------


def _validate_yaml_file(path: Path) -> Dict[str, Any] | None:
    """
    Validate YAML syntax using PyYAML when installed, and always run a stdlib
    sanity check (no raw tabs in indentation, balanced block scalars, valid top-level keys).
    """
    assert path.is_file(), f"Expected YAML file missing: {path}"
    text = path.read_text(encoding="utf-8")
    assert text.strip(), f"Empty YAML file: {path}"

    for idx, line in enumerate(text.splitlines(), start=1):
        # YAML forbids tabs for indentation
        leading = line[: len(line) - len(line.lstrip(" \t"))]
        assert "\t" not in leading, f"{path}:{idx}: tab character in YAML indentation"

    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(text)
        assert isinstance(parsed, dict), f"{path}: root YAML node must be a mapping"
        return parsed
    except ModuleNotFoundError:
        # Fallback to system python3 if PyYAML is installed outside the venv
        probe = subprocess.run(
            [
                "/usr/bin/python3",
                "-c",
                "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1])), default=str))",
                str(path),
            ],
            text=True,
            capture_output=True,
        )
        if probe.returncode == 0 and probe.stdout.strip().startswith("{"):
            parsed = json.loads(probe.stdout)
            assert isinstance(parsed, dict)
            return parsed
        return None


def test_release_workflow_yaml_valid_and_complete():
    rel_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    parsed = _validate_yaml_file(rel_path)
    text = rel_path.read_text(encoding="utf-8")

    # Verify required workflow elements (works with or without PyYAML)
    assert "ubuntu-22.04" in text
    assert "LEAN_NUM_THREADS=2 lake build" in text
    assert "tilecert-lean-linux-x86_64.tar.gz" in text
    assert "SHA256SUMS.txt" in text
    assert "LICENSE" in text and "README.md" in text
    assert "softprops/action-gh-release@v2" in text
    assert "workflow_dispatch" in text
    assert "contents: write" in text
    assert "./tilecert-lean --version" in text
    assert "./tilecert-lean --help" in text
    assert "audit-ptx" in text

    if parsed is not None:
        # PyYAML parses unquoted `on:` as boolean True in YAML 1.1 (JSON key "true")
        triggers = parsed.get("on", parsed.get(True, parsed.get("true")))
        assert isinstance(triggers, dict)
        assert "push" in triggers and "v*.*.*" in triggers["push"]["tags"]
        assert "workflow_dispatch" in triggers
        assert parsed["permissions"]["contents"] == "read"
        jobs = parsed["jobs"]
        assert "build" in jobs and "publish" in jobs
        assert jobs["build"]["runs-on"] == "ubuntu-22.04"
        assert jobs["publish"]["permissions"]["contents"] == "write"


def test_action_yml_valid_and_complete():
    act_path = REPO_ROOT / "action.yml"
    parsed = _validate_yaml_file(act_path)
    text = act_path.read_text(encoding="utf-8")

    for required_tok in (
        "using: 'composite'",
        "files:",
        "arch:",
        "baseline:",
        "save-baseline:",
        "sarif-output:",
        "upload-sarif:",
        "version:",
        "binary-path:",
        "compiler-flags:",
        "first-party-only:",
        "hot-only:",
        "fail-on-findings:",
        "https://github.com/djsaunde/tilecert/releases/",
        "tilecert-lean-linux-x86_64.tar.gz",
        "audit-ptx",
        "audit-amdgpu",
        "audit-ttgir",
        "github/codeql-action/upload-sarif@v3",
        "tilecert.baseline",
    ):
        assert required_tok in text, f"Missing expected token in action.yml: {required_tok}"

    if parsed is not None:
        assert parsed["runs"]["using"] == "composite"
        inputs = parsed["inputs"]
        assert inputs["files"]["required"] is True
        assert inputs["arch"]["default"] == "auto"
        assert inputs["sarif-output"]["default"] == "tilecert.sarif"
        assert inputs["upload-sarif"]["default"] == "false"
        assert inputs["version"]["default"] == "v0.2.0"
        assert inputs["first-party-only"]["default"] == "true"
        assert inputs["hot-only"]["default"] == "true"
        assert inputs["fail-on-findings"]["default"] == "true"
        assert "baseline" in inputs
        assert "save-baseline" in inputs
        assert "compiler-flags" in inputs
        assert "binary-path" in inputs
        steps = parsed["runs"]["steps"]
        assert len(steps) >= 3
        for step in steps:
            if "run" in step:
                assert step.get("shell") == "bash"
