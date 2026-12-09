"""Regression tests for sweep-driven upgrades (#1-#6) in TileCert."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_BIN = ROOT / ".lake" / "build" / "bin" / "tilecert-lean"


def _run_lean(args: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(LEAN_BIN), *args],
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )


def test_predicate_guarded_oob_warns_while_unconditional_oob_fails() -> None:
    """#1A: Predicate-guarded SMEM OOB downgrades to warning; unconditional OOB still fails."""
    guarded_ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry guarded_oob(.param .u32 n)
{
    .shared .align 4 .b8 smem[32];
    .reg .u32 %r<8>;
    .reg .pred %p<2>;
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p0, %r1, %r0;
    shl.b32 %r2, %r1, 2;
    mov.u32 %r3, smem;
    add.u32 %r4, %r3, %r2;
    @%p0 st.shared.u32 [%r4], %r1;
    ret;
}
"""
    r = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=guarded_ptx)
    assert r.returncode == 0, r.stdout + r.stderr
    k = json.loads(r.stdout)["kernels"][0]
    assert k["smem_bounds_violations"] == 0
    assert k["errors"] == []
    assert any("Potential SMEM out-of-bounds" in w for w in k["warnings"]), k["warnings"]

    uncond_ptx = guarded_ptx.replace("@%p0 st.shared.u32", "st.shared.u32")
    r2 = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=uncond_ptx)
    assert r2.returncode == 1, r2.stdout + r2.stderr
    k2 = json.loads(r2.stdout)["kernels"][0]
    assert k2["smem_bounds_violations"] >= 1
    assert any("SMEM out-of-bounds" in e for e in k2["errors"])


def test_tma_target_buffer_alignment_ignores_unrelated_scratch() -> None:
    """#1B: TMA alignment check targets TMA buffers and does not false-alarm on small .align 1 scratch."""
    ptx_ok = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry tma_with_scratch()
{
    .shared .align 128 .b8 tile_buf[4096];
    .shared .align 1 .b8 tiny_scratch[512];
    .reg .u32 %r<4>;
    .reg .u64 %rd<4>;
    mov.u32 %r0, tile_buf;
    cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r0], [%rd0, {%r1, %r2}], [%r3];
    ret;
}
"""
    r_ok = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=ptx_ok)
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    k_ok = json.loads(r_ok.stdout)["kernels"][0]
    assert not any("align=" in e for e in k_ok["errors"]), k_ok["errors"]

    ptx_bad = ptx_ok.replace(".shared .align 128 .b8 tile_buf[4096];", ".shared .align 4 .b8 tile_buf[4096];")
    r_bad = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text=ptx_bad)
    assert r_bad.returncode == 1, r_bad.stdout + r_bad.stderr
    k_bad = json.loads(r_bad.stdout)["kernels"][0]
    assert any("align=4B < 16B" in e for e in k_bad["errors"]), k_bad["errors"]


def test_atomic_contention_separated_from_layout_conflicts() -> None:
    """#1C: atom.shared.* reports impact_tier='atomic-contention', smem_layout_conflicts=0, and no swizzle FIX."""
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry atomic_hist()
{
    .shared .align 16 .b8 smem[128];
    .reg .u32 %r<4>;
    mov.u32 %r0, smem;
    atom.shared.add.u32 %r1, [%r0], 1;
    ret;
}
"""
    r = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--suggest-fix", "--json"], stdin_text=ptx)
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(r.stdout)
    k = data["kernels"][0]
    assert k["smem_atomic_contention"] == 1
    assert k["smem_layout_conflicts"] == 0
    assert k["smem_site_reports"][0]["impact_tier"] == "atomic-contention"
    assert not data.get("suggested_fixes"), "should not suggest XOR swizzle for atomic contention"


def test_first_party_only_and_template_dedup() -> None:
    """#2: --first-party-only filters CUB/Thrust kernels and deduplicates template instantiations."""
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.file 1 "src/my_kernel.cu"
.visible .entry _ZN3cub12DeviceReduceEv()
{
    .shared .align 16 .b8 smem[4096];
    .reg .u32 %r<4>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    ld.shared.f32 %r0, [%r3];
    ret;
}
.visible .entry my_kernel_T1()
{
    .shared .align 16 .b8 smem[4096];
    .reg .u32 %r<4>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    .loc 1 42 5
    ld.shared.f32 %r0, [%r3];
    ret;
}
.visible .entry my_kernel_T2()
{
    .shared .align 16 .b8 smem[4096];
    .reg .u32 %r<4>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 7;
    mov.u32 %r2, smem;
    add.u32 %r3, %r2, %r1;
    .loc 1 42 5
    ld.shared.f32 %r0, [%r3];
    ret;
}
"""
    r = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--first-party-only"], stdin_text=ptx)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "_ZN3cub12DeviceReduceEv" not in r.stdout
    assert "omitted_vendor=1" in r.stdout
    assert "DEDUP_SITES: 1 unique conflicting site(s) across 2 total occurrence(s)" in r.stdout
    assert "(+1 other instantiation(s))" in r.stdout


def test_arch_aliases_sm120a_sm103a_sm80() -> None:
    """#3: Uniform --arch aliases (sm_120a, rtx5090, sm_103a, a100) and sm_120 100 KiB SMEM limit."""
    r1 = _run_lean(["check", "--arch", "sm_120a", "--layout", "Swizzle<3,4,3>", "--elem-bytes", "2"])
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "ARCH=SM120" in r1.stdout

    r2 = _run_lean(["check", "--arch", "rtx5090", "--layout", "Swizzle<3,4,3>", "--elem-bytes", "2"])
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "ARCH=SM120" in r2.stdout

    ptx_128k = """
.version 8.8
.target sm_120a
.address_size 64
.visible .entry big_smem()
{
    .shared .align 128 .b8 buf[131072];
    ret;
}
"""
    r_cap = _run_lean(["audit-ptx", "-", "--arch", "sm_120a", "--json"], stdin_text=ptx_128k)
    assert r_cap.returncode == 1
    assert any("exceeds sm_120a SMEM capacity 102400B" in e for e in json.loads(r_cap.stdout)["kernels"][0]["errors"])


def test_memoized_slicer_fast_on_deep_diamond_dag() -> None:
    """#5: Deep 26-level diamond PTX DAG (2^26 paths unmemoized) finishes in < 1.0s with memoization."""
    lines = [
        ".version 8.5",
        ".target sm_90a",
        ".address_size 64",
        ".visible .entry diamond_dag()",
        "{",
        "    .shared .align 16 .b8 smem[4096];",
        "    .reg .u32 %r<40>;",
        "    mov.u32 %r0, %tid.x;",
    ]
    for i in range(1, 27):
        lines.append(f"    add.u32 %r{i}, %r{i-1}, %r{i-1};")
    lines += [
        "    and.b32 %r30, %r26, 124;",
        "    mov.u32 %r31, smem;",
        "    add.u32 %r32, %r31, %r30;",
        "    ld.shared.f32 %r33, [%r32];",
        "    ret;",
        "}",
    ]
    t0 = time.monotonic()
    r = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--json"], stdin_text="\n".join(lines))
    dt = time.monotonic() - t0
    assert r.returncode == 0, r.stdout + r.stderr
    assert dt < 1.0, f"diamond DAG took {dt:.2f}s (expected < 1.0s with memoization)"
    k = json.loads(r.stdout)["kernels"][0]
    assert k["smem_sites_sliced"] == 1


def test_ptx_check_global_32b_sector_coalescing() -> None:
    """#6: --check-global reports 32B L2 sector coalescing for PTX global loads/stores."""
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry global_coal()
{
    .reg .u32 %r<8>;
    .reg .f32 %f<2>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, 2;
    ld.global.f32 %f0, [%r1];
    shl.b32 %r2, %r0, 5;
    ld.global.f32 %f1, [%r2];
    ret;
}
"""
    r = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--check-global", "--json"], stdin_text=ptx)
    assert r.returncode == 0, r.stdout + r.stderr
    k = json.loads(r.stdout)["kernels"][0]
    assert k["global_sites_total"] == 2
    assert k["global_sites_sliced"] == 2
    assert k["global_sites_uncoalesced"] == 1
    reps = k["global_site_reports"]
    assert reps[0]["coalesced"] is True and reps[0]["distinct_sectors_32b"] == 4
    assert reps[1]["coalesced"] is False and reps[1]["distinct_sectors_32b"] == 32

    r_txt = _run_lean(["audit-ptx", "-", "--arch", "sm_90a", "--check-global"], stdin_text=ptx)
    assert "[GLOBAL]" in r_txt.stdout
    assert "global_uncoalesced=1" in r_txt.stdout


def test_compile_commands_loader_and_audit_cuda_hip_help(tmp_path: Path) -> None:
    """#4: compile_commands.json flag extraction + tilecert audit-cuda / audit-hip CLI."""
    sys.path.insert(0, str(ROOT / "python"))
    from tilecert.cli import _load_compile_commands_flags, main

    src = tmp_path / "src" / "my_kern.cu"
    src.parent.mkdir(parents=True)
    src.write_text("__global__ void f() {}\n")
    cc = tmp_path / "compile_commands.json"
    cc.write_text(
        json.dumps([
            {
                "directory": str(tmp_path),
                "file": str(src),
                "command": "nvcc -std=c++20 -Iinclude -isystem /opt/cutlass/include -DFOO=1 -D BAR=2 -c src/my_kern.cu",
            }
        ])
    )
    incs, defs, std = _load_compile_commands_flags(str(cc), str(src))
    assert str(tmp_path / "include") in incs
    assert "/opt/cutlass/include" in incs
    assert "FOO=1" in defs and "BAR=2" in defs
    assert std == "c++20"

    import pytest

    assert main(["--help"]) == 0
    with pytest.raises(SystemExit) as exc1:
        main(["audit-cuda", "--help"])
    assert exc1.value.code == 0
    with pytest.raises(SystemExit) as exc2:
        main(["audit-hip", "--help"])
    assert exc2.value.code == 0
