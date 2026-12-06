import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / ".lake/build/bin/tilecert-lean")


def test_optimize_cdna3and4_synthesizes_gf2_xor_and_compiles_cpp20(tmp_path):
    hpp = tmp_path / "mhc64_opt.hpp"
    lean_cert = tmp_path / "Mhc64Cert.lean"
    p = subprocess.run(
        [
            BIN,
            "optimize",
            "--arch", "cdna3And4",
            "--rows", "32",
            "--cols", "64",
            "--elem-bytes", "2",
            "--width", "b128",
            "--name", "Mhc64Opt",
            "--out-hpp", str(hpp),
            "--out-lean", str(lean_cert),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED_BCF=true" in p.stdout
    assert "STRATEGY=GF2_XOR" in p.stdout
    assert "AFTER_STALLS_CDNA3=0" in p.stdout
    assert "AFTER_STALLS_CDNA4=0" in p.stdout
    assert hpp.exists() and lean_cert.exists()

    # Compile emitted HIP/C++20 header with g++ -std=c++20 -Wall -Werror and verify involutivity
    driver = tmp_path / "driver.cpp"
    driver.write_text(
        f'#include "{hpp}"\n'
        '#include <cassert>\n'
        'int main() {\n'
        '  for (uint32_t x = 0; x < Mhc64Opt_lds_bytes; x += 16) {\n'
        '    uint32_t y = Mhc64Opt_swizzle(x);\n'
        '    assert(y < Mhc64Opt_lds_bytes);\n'
        '    assert((y % 16) == 0);\n'
        '    assert(Mhc64Opt_swizzle(y) == x);\n'
        '  }\n'
        '  return 0;\n'
        '}\n'
    )
    exe = tmp_path / "driver"
    subprocess.run(
        ["g++", "-std=c++20", "-Wall", "-Werror", str(driver), "-o", str(exe)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(exe)], check=True)


def test_audit_ttgir_sarif_and_suggest_fix(tmp_path):
    ttgir = tmp_path / "conf_amd.ttgir"
    ttgir.write_text(
        '#shared = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>\n'
        'module attributes {"ttg.num-warps" = 4 : i32, "ttg.target" = "hip:gfx950"} {\n'
        '  tt.func public @k() {\n'
        '    %0 = ttg.local_alloc : () -> !ttg.memdesc<32x64xbf16, #shared, #ttg.shared_memory, mutable>\n'
        '    tt.return\n'
        '  }\n'
        '}\n'
    )
    # Text mode with --suggest-fix
    p_txt = subprocess.run(
        [BIN, "audit-ttgir", str(ttgir), "--suggest-fix"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[CONF]" in p_txt.stdout
    assert "FIX:" in p_txt.stdout

    # SARIF 2.1.0 mode with --suggest-fix
    p_sarif = subprocess.run(
        [BIN, "audit-ttgir", str(ttgir), "--format", "sarif", "--suggest-fix"],
        capture_output=True,
        text=True,
        check=True,
    )
    sarif = json.loads(p_sarif.stdout)
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) >= 1
    assert results[0]["ruleId"] == "tilecert/bank-conflict"
    assert "suggested fix:" in results[0]["message"]["text"]


def test_scan_sarif_invalid_swizzle(tmp_path):
    src = tmp_path / "bad_swz.py"
    src.write_text("x = cute.make_swizzle(4, 3, 3)\n")
    p = subprocess.run(
        [BIN, "scan", str(src), "--arch", "sm100", "--format", "sarif"],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 1
    sarif = json.loads(p.stdout)
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    assert len(results) == 1
    assert results[0]["ruleId"] == "tilecert/invalid-swizzle"
    assert results[0]["locations"][0]["physicalLocation"]["region"]["startLine"] == 1
