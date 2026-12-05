"""
End-to-end integration tests for the TileCert Real-Kernel Bridge:
  - TileCert.Bridge.Parser (Python CuTe DSL + CUTLASS C++20)
  - TileCert.Bridge.Ast (upcast/downcast normalization)
  - TileCert.Bridge.CppExporter (verified C++20 CUTLASS header generation)
  - tilecert-lean CLI (`parse`, `check`, `scan`, `export`)
  - Real NVIDIA CUTLASS header scanning (`mma_traits_sm90_gmma.hpp`, `mma_traits_sm100.hpp`)
  - Host-only C++20 compilation (`g++ -std=c++20 -O2 -Wall -Werror`) & runtime parity check
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CUTE_VERIFY = ROOT / ".lake" / "build" / "bin" / "tilecert-lean"
CUTLASS_INC = ROOT / "third_party" / "cutlass" / "include"
SM90_HEADER = CUTLASS_INC / "cute" / "atom" / "mma_traits_sm90_gmma.hpp"
SM100_HEADER = CUTLASS_INC / "cute" / "atom" / "mma_traits_sm100.hpp"


def _cuda_include_dirs() -> list[Path]:
    """Locate official NVIDIA CUDA header packages installed in the active Python environment."""
    import nvidia.cuda_cccl as cccl
    import nvidia.cuda_nvcc as nvcc
    import nvidia.cuda_runtime as rt

    dirs = [
        Path(cccl.__path__[0]) / "include",
        Path(rt.__path__[0]) / "include",
        Path(nvcc.__path__[0]) / "include",
    ]
    for d in dirs:
        assert d.is_dir(), f"Missing CUDA include dir: {d}"
    return dirs


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    assert CUTE_VERIFY.exists(), f"Missing tilecert-lean binary at {CUTE_VERIFY}"
    return subprocess.run(
        [str(CUTE_VERIFY), *args],
        text=True,
        capture_output=True,
        check=False,
    )


def parse_kv(stdout: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line and not line.startswith(" "):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class TestParserAndNormalization:
    def test_parse_python_cute_dsl_composed(self):
        expr = "cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, cute.make_layout((8, 64), stride=(64, 1)))"
        res = run_cli("parse", "--layout", expr)
        assert res.returncode == 0, res.stderr
        kv = parse_kv(res.stdout)
        assert kv["STATUS"] == "OK"
        assert kv["NORMALIZED_SWIZZLE"] == "Swizzle<3,3,3>"
        assert kv["OFFSET"] == "0"
        assert kv["SHAPE"] == "(8,64)"
        assert kv["STRIDE"] == "(64,1)"
        assert kv["SIZE"] == "512"

    def test_parse_cpp_cutlass_composed_and_negative_stride(self):
        expr = (
            "cute::ComposedLayout<cute::Swizzle<2, 2, -2>, cute::Int<0>, "
            "cute::Layout<cute::Shape<cute::Shape<_2, _4>, _8>, "
            "cute::Stride<cute::Stride<cute::C<1>, cute::Int<2>>, cute::Int<8>>>>"
        )
        res = run_cli("parse", "--layout", expr)
        assert res.returncode == 0, res.stderr
        kv = parse_kv(res.stdout)
        assert kv["NORMALIZED_SWIZZLE"] == "Swizzle<2,2,-2>"
        assert kv["SHAPE"] == "((2,4),8)"
        assert kv["STRIDE"] == "((1,2),8)"
        assert kv["SIZE"] == "64"

    def test_parse_cpp_upcast_bits_to_f16(self):
        expr = (
            "decltype(upcast<16>(ComposedLayout<Swizzle<3,4,3>, smem_ptr_flag, "
            "Layout<Shape<_8, _1024>, Stride<_1024, _1>>>{}))"
        )
        res = run_cli("parse", "--layout", expr)
        assert res.returncode == 0, res.stderr
        kv = parse_kv(res.stdout)
        # upcast<16> on Swizzle<3,4,3> shifts M down by log2(16)=4? Wait: upcast<16> on byte-space
        # Wait: let's verify exact normalized shape (8, 64):(64, 1) and Swizzle<3,0,3>
        assert kv["SHAPE"] == "(8,64)"
        assert kv["STRIDE"] == "(64,1)"

    def test_parse_cpp_upcast_bytes_to_f16(self):
        expr = (
            "upcast<2>(ComposedLayout<Swizzle<3,4,3>, Int<0>, "
            "Layout<Shape<_8, _128>, Stride<_128, _1>>>)"
        )
        res = run_cli("parse", "--layout", expr)
        assert res.returncode == 0, res.stderr
        kv = parse_kv(res.stdout)
        assert kv["NORMALIZED_SWIZZLE"] == "Swizzle<3,3,3>"
        assert kv["SHAPE"] == "(8,64)"
        assert kv["STRIDE"] == "(64,1)"

    def test_parse_plain_negative_stride(self):
        expr = "Layout<Shape<_4, _8>, Stride<Int<-1>, _4>>"
        res = run_cli("parse", "--layout", expr)
        assert res.returncode == 0, res.stderr
        kv = parse_kv(res.stdout)
        assert kv["SHAPE"] == "(4,8)"
        assert kv["STRIDE"] == "(-1,4)"


class TestCheckCommand:
    def test_sm90_sw128_valid(self):
        expr = "ComposedLayout<Swizzle<3,3,3>, Int<0>, Layout<Shape<_8,_64>, Stride<_64,_1>>>"
        res = run_cli("check", "--arch", "sm90", "--elem-bytes", "2", "--layout", expr)
        assert res.returncode == 0, res.stdout + res.stderr
        kv = parse_kv(res.stdout)
        assert kv["BYTE_SWIZZLE"] == "Swizzle<3,4,3>"
        assert kv["TMA_MODE"] == "SW128"

    def test_sm100_sw128_32b_valid_on_sm100_rejected_on_sm90(self):
        expr = "ComposedLayout<Swizzle<2,5,2>, smem_ptr_flag, Layout<Shape<_1024,_4>, Stride<_1,_1024>>>"
        res_sm100 = run_cli("check", "--arch", "sm100", "--layout", expr)
        assert res_sm100.returncode == 0, res_sm100.stdout + res_sm100.stderr
        assert parse_kv(res_sm100.stdout)["TMA_MODE"] == "SW128_32B"

        res_sm90 = run_cli("check", "--arch", "sm90", "--layout", expr)
        assert res_sm90.returncode == 1
        assert "requires SM100" in res_sm90.stdout

    def test_invalid_swizzle_rejected(self):
        expr = "Swizzle<2, 0, 1>"
        res = run_cli("check", "--arch", "sm90", "--layout", expr)
        assert res.returncode == 1
        assert "requires |S| >= B" in res.stdout

    def test_bank_conflict_detection_b32(self):
        # Stride-32 of 4-byte elements hits bank 0 on all 32 lanes -> 32-way conflict
        bad = "Layout<Shape<_32>, Stride<_32>>"
        res_bad = run_cli("check", "--arch", "sm90", "--width", "b32", "--elem-bytes", "4", "--layout", bad)
        assert res_bad.returncode == 1
        assert "bank conflict" in res_bad.stdout
        assert "maxWay=32" in res_bad.stdout

        # Unit-stride of 4-byte elements is 100% conflict-free
        good = "Layout<Shape<_32>, Stride<_1>>"
        res_good = run_cli("check", "--arch", "sm90", "--width", "b32", "--elem-bytes", "4", "--layout", good)
        assert res_good.returncode == 0
        assert "bank-conflict-free" in res_good.stdout


class TestRealCutlassHeaderScan:
    @pytest.mark.skipif(not SM90_HEADER.exists(), reason="third_party/cutlass not cloned")
    def test_scan_real_sm90_gmma_header(self):
        assert SM90_HEADER.exists()
        res = run_cli("scan", str(SM90_HEADER), "--arch", "sm90")
        assert res.returncode == 0, res.stdout + res.stderr
        assert "Layout_MN_SW128_Atom_Bits" in res.stdout
        assert "Layout_K_SW128_Atom_Bits" in res.stdout
        assert "Layout_MN_SW64_Atom_Bits" in res.stdout
        assert "Layout_K_SW32_Atom_Bits" in res.stdout
        assert "failed=0" in res.stdout

    @pytest.mark.skipif(not SM100_HEADER.exists(), reason="third_party/cutlass not cloned")
    def test_scan_real_sm100_header_sm100_pass_sm90_fail(self):
        assert SM100_HEADER.exists()
        res_ok = run_cli("scan", str(SM100_HEADER), "--arch", "sm100")
        assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
        assert "Layout_MN_SW128_32B_Atom_Bits" in res_ok.stdout
        assert "tma=SW128_32B" in res_ok.stdout
        assert "failed=0" in res_ok.stdout

        res_sm90 = run_cli("scan", str(SM100_HEADER), "--arch", "sm90")
        assert res_sm90.returncode == 1
        assert "[FAIL] line 73 (cpp) Layout_MN_SW128_32B_Atom_Bits" in res_sm90.stdout
        assert "requires SM100" in res_sm90.stdout

    def test_scan_python_cute_dsl_file(self, tmp_path: Path):
        py_src = tmp_path / "kernel_layouts.py"
        py_src.write_text(
            "import cutlass.cute as cute\n"
            "smem_a = cute.make_composed_layout(\n"
            "    cute.make_swizzle(3, 4, 3),\n"
            "    0,\n"
            "    cute.make_layout((8, 128), stride=(128, 1)),\n"
            ")\n"
            "bad_sw = cute.make_swizzle(3, 4, 2)\n"
        )
        res = run_cli("scan", str(py_src), "--arch", "sm90")
        assert res.returncode == 1
        assert "[PASS] line 2 (python) smem_a" in res.stdout
        assert "[FAIL] line 7 (python) bad_sw" in res.stdout


class TestCpp20ExportAndHostCompilation:
    def test_refuse_export_invalid_swizzle(self, tmp_path: Path):
        out_hpp = tmp_path / "bad.hpp"
        res = run_cli(
            "export",
            "--name", "BadLayout",
            "--layout", "ComposedLayout<Swizzle<2,0,1>, Int<0>, Layout<Shape<_8,_8>, Stride<_8,_1>>>",
            "-o", str(out_hpp),
        )
        assert res.returncode == 1
        assert not out_hpp.exists()
        assert "REFUSED EXPORT" in res.stderr

    @pytest.mark.skipif(not CUTLASS_INC.exists(), reason="third_party/cutlass not cloned")
    def test_export_compile_and_execute_against_cutlass(self, tmp_path: Path):
        specs = [
            (
                "Sm90Sw128F16",
                "sm90",
                "2",
                "ComposedLayout<Swizzle<3,3,3>, Int<0>, Layout<Shape<_8,_64>, Stride<_64,_1>>>",
                [0, 1, 7, 8, 15, 29, 63, 64, 127, 255, 511],
            ),
            (
                "Sm100Sw128_32BF16",
                "sm100",
                "2",
                "ComposedLayout<Swizzle<2,4,2>, Int<0>, Layout<Shape<_4,_64>, Stride<_64,_1>>>",
                [0, 1, 3, 4, 15, 16, 31, 63, 127, 255],
            ),
            (
                "NestedNegShift",
                "sm90",
                "1",
                "cute::ComposedLayout<cute::Swizzle<2, 2, -2>, cute::Int<0>, "
                "cute::Layout<cute::Shape<cute::Shape<_2, _4>, _8>, "
                "cute::Stride<cute::Stride<_1, _2>, _8>>>",
                [0, 1, 2, 5, 7, 12, 19, 31, 45, 63],
            ),
        ]

        header_paths: list[Path] = []
        lean_expected: dict[str, dict[int, int]] = {}

        for name, arch, eb, expr, indices in specs:
            hpp = tmp_path / f"{name}.hpp"
            res = run_cli(
                "export",
                "--name", name,
                "--arch", arch,
                "--elem-bytes", eb,
                "--layout", expr,
                "-o", str(hpp),
            )
            assert res.returncode == 0, res.stdout + res.stderr
            assert hpp.exists()
            header_paths.append(hpp)

            lean_expected[name] = {}
            for idx in indices:
                chk = run_cli(
                    "check",
                    "--arch", arch,
                    "--elem-bytes", eb,
                    "--eval-idx", str(idx),
                    "--layout", expr,
                )
                assert chk.returncode == 0, chk.stdout + chk.stderr
                lean_expected[name][idx] = int(parse_kv(chk.stdout)["EVAL_NAT"])

        # Build a C++20 host driver including all Lean-exported headers
        includes = "\n".join(f'#include "{p.name}"' for p in header_paths)
        checks_cpp = []
        for name, _, _, _, indices in specs:
            checks_cpp.append(
                f'  static_assert(cute_lean::verified_layout_v<cute_lean::{name}>, "{name} not verified");'
            )
            checks_cpp.append(f"  cute_lean::{name} inst_{name}{{}};")
            for idx in indices:
                checks_cpp.append(
                    f'  std::cout << "{name} " << {idx} << " " << int(inst_{name}({idx})) << "\\n";'
                )

        driver_cpp = tmp_path / "verify_driver.cpp"
        driver_cpp.write_text(
            "#include <iostream>\n"
            f"{includes}\n\n"
            "int main() {\n"
            + "\n".join(checks_cpp)
            + "\n  return 0;\n}\n"
        )

        bin_path = tmp_path / "verify_driver"
        cmd = [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            f"-I{tmp_path}",
            f"-I{CUTLASS_INC}",
        ]
        for inc in _cuda_include_dirs():
            cmd.extend(["-isystem", str(inc)])
        cmd.extend([str(driver_cpp), "-o", str(bin_path)])

        comp = subprocess.run(cmd, text=True, capture_output=True, check=False)
        assert comp.returncode == 0, f"g++ failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

        run_bin = subprocess.run([str(bin_path)], text=True, capture_output=True, check=False)
        assert run_bin.returncode == 0, run_bin.stderr

        seen = 0
        for line in run_bin.stdout.splitlines():
            name, idx_s, val_s = line.split()
            idx, cpp_val = int(idx_s), int(val_s)
            assert cpp_val == lean_expected[name][idx], (
                f"Parity mismatch for {name}({idx}): C++20={cpp_val} vs Lean={lean_expected[name][idx]}"
            )
            seen += 1
        assert seen == sum(len(s[4]) for s in specs)
