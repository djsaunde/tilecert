"""Regression tests for sweep-driven upgrades (#1-#6) in TileCert."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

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


def _run_ptx(ptx_path: Path, *extra_args: str) -> dict:
    r = _run_lean(["audit-ptx", str(ptx_path), *extra_args, "--json"])
    assert r.stdout.strip().startswith("{"), f"Non-JSON output: {r.stdout}\n{r.stderr}"
    return json.loads(r.stdout)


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


def test_ptx_16bit_rs_arithmetic_and_deep_stmatrix_chain(tmp_path: Path):
    """FA4/CuTe DSL 16-bit %rs prologue chain (cvt.s16.s8, shr.s16, add.s16, mul.wide.s16, >40 deep)
    must slice cleanly and verify stmatrix bank-conflict freedom without hitting opaque_depth."""
    # Build a 44-hop prologue chain computing row = lane & 7, col_grp = (lane >> 3) & 3,
    # byte_addr = row * 128 + ((col_grp ^ row) << 4) via 16-bit %rs arithmetic + SW128 XOR.
    # For each 8-lane phase (col_grp constant, row = 0..7), (col_grp ^ row) visits all 8 16B chunks -> 1-way BCF.
    chain_lines = [
        "    mov.u32 %r0, %tid.x;",
        "    and.b32 %r1, %r0, 31;",
        "    cvt.s16.s8 %rs0, %r1;",
        "    and.b16 %rs1, %rs0, 7;",
        "    shr.s16 %rs2, %rs0, 3;",
        "    and.b16 %rs3, %rs2, 3;",
        "    xor.b16 %rs5, %rs3, %rs1;",
        "    shl.b16 %rs6, %rs5, 4;",
        "    mul.wide.s16 %r2, %rs1, 128;",
        "    cvt.u32.u16 %r3, %rs6;",
        "    add.s32 %r4, %r2, %r3;",
    ]
    # Add 36 identity/add-0 hops (> old 32-instruction depth cap!) to mirror deep CuTe DSL prologues
    prev = "%r4"
    for i in range(36):
        nxt = f"%r_p{i}"
        chain_lines.append(f"    add.s32 {nxt}, {prev}, 0;")
        prev = nxt

    ptx = f"""
.version 8.5
.target sm_90a
.address_size 64
.visible .entry fa4_stmatrix_16bit_chain() {{
    .shared .align 128 .b8 smem[4096];
    .reg .u32 %r<80>;
    .reg .s16 %rs<16>;
{chr(10).join(chain_lines)}
    mov.u32 %r_base, smem;
    add.s32 %r_addr, %r_base, {prev};
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r_addr], {{%r0, %r1, %r2, %r3}};
    ret;
}}
"""
    p = tmp_path / "fa4_16bit.ptx"
    p.write_text(ptx)
    data = _run_ptx(p, "--arch", "sm_90a")
    k = data["kernels"][0]
    assert k["stmatrix_ops"] == 1
    assert k["smem_sites_total"] == 1
    assert k["smem_sites_sliced"] == 1
    assert k["smem_sites_verified_bcf"] == 1
    assert k["smem_sites_bank_conflicts"] == 0


def test_ptx_wgmma_64bit_descriptor_decoding_and_validation(tmp_path: Path):
    """Hopper wgmma.mma_async 64-bit matrix descriptors are decoded via 64-bit known-bits
    even with symbolic extern SMEM pointers, and invalid SBO/reserved/base_offset/arch fail."""
    # Valid SS wgmma:
    #   descA: dynamic smem ptr + SWIZZLE_128B (lt=1 << 62), SBO=1024B (64 << 32), LBO=128B (8 << 16), bo=0
    #          upper mask = (1 << 62) | (64 << 32) | (8 << 16) = 0x4000004000080000
    #   descB: packed via mov.b64 {%r_lo, %r_hi}:
    #          SWIZZLE_64B (lt=2 << 62), bo=2 (2 << 49), SBO=512B (32 << 32), LBO=16B (1 << 16)
    #          hi32 = (2 << 30) | (2 << 17) | 32 = 0x80040020; lo32 = (1 << 16) | 0 = 0x00010000
    valid_ptx = """
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .align 128 .b8 dyn_smem[];
.visible .entry hopper_wgmma_valid() {
    .reg .b64 %rd<16>;
    .reg .b32 %r<16>;
    .reg .f32 %f<16>;
    cvta.to.shared.u64 %rd1, dyn_smem;
    shr.u64 %rd2, %rd1, 4;
    and.b64 %rd3, %rd2, 16383;
    or.b64 %rd4, %rd3, 0x4000004000080000;
    add.s64 %rd5, %rd4, 2;
    mov.b32 %r1, 0x00010000;
    mov.b32 %r2, 0x80040020;
    mov.b64 %rd6, {%r1, %r2};
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd5, %rd6, 1, 1, 1, 0, 0;
    ret;
}
"""
    p_ok = tmp_path / "wgmma_ok.ptx"
    p_ok.write_text(valid_ptx)
    d_ok = _run_ptx(p_ok, "--arch", "sm_90a")
    k_ok = d_ok["kernels"][0]
    assert k_ok["ok"] is True, k_ok["errors"]
    assert k_ok["wgmma_ops"] == 1
    assert k_ok["wgmma_descs_checked"] == 2
    assert k_ok["wgmma_descs_invalid"] == 0
    reps = {r["operand"]: r for r in k_ok["wgmma_desc_reports"]}
    assert reps["A"]["swizzle_mode"] == "SWIZZLE_128B"
    assert reps["A"]["lbo_bytes"] == 128
    assert reps["A"]["sbo_bytes"] == 1024
    assert reps["B"]["swizzle_mode"] == "SWIZZLE_64B"
    assert reps["B"]["lbo_bytes"] == 16
    assert reps["B"]["sbo_bytes"] == 512
    assert reps["B"]["base_offset"] == 2

    # Invalid descriptors: SBO=0 on A, reserved bit 55 + invalid INTERLEAVE base_offset=3 on B
    bad_ptx = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry hopper_wgmma_bad() {
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    mov.b64 %rd1, 0x4000000000080000;
    mov.b64 %rd2, 0x0086004000080000;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
    ret;
}
"""
    p_bad = tmp_path / "wgmma_bad.ptx"
    p_bad.write_text(bad_ptx)
    d_bad = _run_ptx(p_bad, "--arch", "sm_90a")
    k_bad = d_bad["kernels"][0]
    assert k_bad["ok"] is False
    assert k_bad["wgmma_descs_checked"] == 2
    assert k_bad["wgmma_descs_invalid"] == 2
    errs_joined = " | ".join(k_bad["errors"])
    assert "SBO = 0" in errs_joined
    assert "reserved bit" in errs_joined
    assert "base_offset=3" in errs_joined

    # Hopper-only wgmma rejected on Blackwell sm_100a
    d_sm100 = _run_ptx(p_ok, "--arch", "sm_100a")
    assert d_sm100["kernels"][0]["ok"] is False
    assert any("Hopper-only" in e for e in d_sm100["kernels"][0]["errors"])


def test_ptx_fa4_warp_specialized_16bit_swizzle_and_scoped_labels(tmp_path: Path):
    """Reproduces real Hopper FA4 forward PTX: .align 1024 extern dynamic SMEM via shfl.sync.idx,
    repeated scoped { LAB_WAIT: ... DONE: } inline-asm mbarrier blocks across producer/consumer
    warpgroups, warp_idx > 3 consumer specialization (tid.x >= 128), 16-bit %rs signed-div/rem
    stmatrix SW128 XOR addresses (+66560/+66592), and add.s64 wgmma descriptor construction."""
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .align 1024 .b8 __dynamic_shmem__0[];
.visible .entry fa4_real_pattern() {
    .reg .pred %p<8>;
    .reg .b16 %rs<48>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<8>;
    mov.b32 %r48, __dynamic_shmem__0;
    shfl.sync.idx.b32 %r1, %r48, 0, 31, -1;
    mov.u32 %r2, %tid.x;
    shr.u32 %r49, %r2, 5;
    shfl.sync.idx.b32 %r3, %r49, 0, 31, -1;
    setp.gt.s32 %p1, %r3, 3;
    @%p1 bra $L__CONSUMER;
    // Producer warpgroup with scoped inline-asm mbarrier wait labels
    {
    .reg .pred P1;
    LAB_WAIT:
    mbarrier.try_wait.parity.shared.b64 P1, [%r1], %r2, 10000000;
    @P1 bra.uni DONE;
    bra.uni LAB_WAIT;
    DONE:
    }
    bra.uni $L__EXIT;
$L__CONSUMER:
    // Consumer warpgroup (tid.x >= 128) with identical scoped inline-asm labels
    {
    .reg .pred P1;
    LAB_WAIT:
    mbarrier.try_wait.parity.shared.b64 P1, [%r1], %r2, 10000000;
    @P1 bra.uni DONE;
    bra.uni LAB_WAIT;
    DONE:
    }
    // FA4 wgmma descriptor built with add.s64 on 14-bit masked start_addr
    shr.u32 %r10, %r1, 4;
    and.b32 %r11, %r10, 16320;
    cvt.u64.u32 %rd4, %r11;
    or.b64 %rd14, %rd4, 4611686293305360384;
    add.s64 %rd16, %rd4, 4611686293305360386;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd14, %rd16, 1, 1, 1, 0, 0;
    // Exact FA4 16-bit consumer-warpgroup stmatrix address chain
    cvt.u16.u32 %rs30, %r2;
    add.s16 %rs31, %rs30, -128;
    shr.u16 %rs32, %rs31, 11;
    add.s16 %rs33, %rs31, %rs32;
    shr.s16 %rs34, %rs33, 5;
    mul.wide.s16 %r20, %rs34, 1024;
    shr.u16 %rs35, %rs31, 12;
    add.s16 %rs36, %rs31, %rs35;
    and.b16 %rs37, %rs36, -16;
    sub.s16 %rs38, %rs31, %rs37;
    mul.wide.s16 %r21, %rs38, 64;
    add.s32 %r22, %r20, %r21;
    shr.s16 %rs39, %rs36, 4;
    shr.u16 %rs40, %rs36, 15;
    add.s16 %rs41, %rs39, %rs40;
    and.b16 %rs42, %rs41, 254;
    sub.s16 %rs43, %rs39, %rs42;
    cvt.s16.s8 %rs44, %rs43;
    mul.wide.s16 %r23, %rs44, 8;
    add.s32 %r24, %r22, %r23;
    shl.b32 %r25, %r24, 1;
    add.s32 %r26, %r1, %r25;
    add.s32 %r27, %r26, 66560;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r28, 112;
    xor.b32 %r30, %r29, %r27;
    add.s32 %r31, %r26, 66592;
    shr.u32 %r32, %r31, 3;
    and.b32 %r33, %r32, 112;
    xor.b32 %r34, %r33, %r31;
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r30], {%r0, %r1, %r2, %r3};
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r34], {%r0, %r1, %r2, %r3};
$L__EXIT:
    ret;
}
"""
    p = tmp_path / "fa4_real_pattern.ptx"
    p.write_text(ptx)
    data = _run_ptx(p, "--arch", "sm_90a")
    k = data["kernels"][0]
    assert k["ok"] is True, k["errors"]
    assert k["stmatrix_ops"] == 2
    assert k["smem_sites_total"] == 2
    assert k["smem_sites_sliced"] == 2
    assert k["smem_sites_verified_bcf"] == 2
    assert k["smem_sites_bank_conflicts"] == 0
    assert k["wgmma_ops"] == 1
    assert k["wgmma_descs_checked"] == 2
    assert k["wgmma_descs_invalid"] == 0
    for r in k["wgmma_desc_reports"]:
        assert r["swizzle_mode"] == "SWIZZLE_128B"
        assert r["sbo_bytes"] == 1024


def test_ptx_blackwell_umma_64bit_descriptor_decoding_and_validation(tmp_path: Path):
    """Blackwell tcgen05.mma UMMA::SmemDescriptor 64-bit decoding handles named inline-asm
    predicates (@leader), SWIZZLE_128B / SWIZZLE_128B_32B, version=1 enforcement, illegal
    3-bit layout types, SBO=0, reserved bits, and sm_120 rejection."""
    # Valid Blackwell SS tcgen05.mma:
    #   descA: SWIZZLE_128B_32B (lt=1 << 61), version=1 (1 << 46), SBO=1024B (64 << 32), LBO=128B (8 << 16)
    #          = 0x2000404000080000
    #   descB: packed via mov.b64 b0d, {b0lo, dhi} where dhi = 0x40004040 (lt=2 SWIZZLE_128B, v=1, SBO=1024B)
    valid_ptx = """
.version 8.7
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 dyn_smem[];
.visible .entry blackwell_umma_valid() {
    .reg .pred leader, p0;
    .reg .b32 %r<8>, dhi, b0lo, id;
    .reg .b64 %rd<8>, b0d;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
    cvta.to.shared.u64 %rd1, dyn_smem;
    shr.u64 %rd2, %rd1, 4;
    and.b64 %rd3, %rd2, 16383;
    or.b64 %rd4, %rd3, 0x2000404000080000;
    mov.b32 dhi, 0x40004040;
    mov.b32 b0lo, %r2;
    mov.b64 b0d, {b0lo, dhi};
    @leader tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd4, b0d, id, p0;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
"""
    p_ok = tmp_path / "umma_ok.ptx"
    p_ok.write_text(valid_ptx)
    d_ok = _run_ptx(p_ok, "--arch", "sm_100a")
    k_ok = d_ok["kernels"][0]
    assert k_ok["ok"] is True, k_ok["errors"]
    assert k_ok["tcgen05_mma_ops"] == 1
    assert k_ok["umma_descs_checked"] == 2
    assert k_ok["umma_descs_invalid"] == 0
    reps = {r["operand"]: r for r in k_ok["umma_desc_reports"]}
    assert reps["A"]["swizzle_mode"] == "SWIZZLE_128B_32B"
    assert reps["A"]["version"] == 1
    assert reps["A"]["sbo_bytes"] == 1024
    assert reps["A"]["lbo_bytes"] == 128
    assert reps["B"]["swizzle_mode"] == "SWIZZLE_128B"
    assert reps["B"]["version"] == 1
    assert reps["B"]["sbo_bytes"] == 1024

    # Invalid descriptors:
    #   descA = 0x4000004000080000 -> Hopper version=0 reused on Blackwell!
    #   descB = 0x6020400000080000 -> illegal layout_type=3, reserved bit 53, SBO=0!
    bad_ptx = """
.version 8.7
.target sm_100a
.address_size 64
.visible .entry blackwell_umma_bad() {
    .reg .pred leader, p0;
    .reg .b32 %r<4>, id;
    .reg .b64 %rd<4>;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
    mov.b64 %rd1, 0x4000004000080000;
    mov.b64 %rd2, 0x6020400000080000;
    @leader tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, id, p0;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
"""
    p_bad = tmp_path / "umma_bad.ptx"
    p_bad.write_text(bad_ptx)
    d_bad = _run_ptx(p_bad, "--arch", "sm_100a")
    k_bad = d_bad["kernels"][0]
    assert k_bad["ok"] is False
    assert k_bad["umma_descs_checked"] == 2
    assert k_bad["umma_descs_invalid"] == 2
    errs = " | ".join(k_bad["errors"])
    assert "version=0 != 1" in errs
    assert "illegal layout_type=3" in errs
    assert "SBO = 0" in errs
    assert "reserved bit" in errs

    # GeForce Blackwell sm_120 rejects tcgen05 UMMA descriptors
    d_sm120 = _run_ptx(p_ok, "--arch", "sm_120")
    assert d_sm120["kernels"][0]["ok"] is False
    assert any("sm_120" in e or "GeForce Blackwell" in e for e in d_sm120["kernels"][0]["errors"])


def test_ptx_emit_cert_wgmma_and_umma_kernel_checked(tmp_path: Path):
    """--emit-cert emits universal ValidWgmmaDesc and ValidUmmaDesc theorems (both full and
    upper-half known-bits forms) that independently pass Lean 4 kernel checking."""
    wgmma_ptx = tmp_path / "cert_wgmma.ptx"
    wgmma_ptx.write_text("""
.version 8.5
.target sm_90a
.address_size 64
.extern .shared .align 1024 .b8 dyn_smem[];
.visible .entry cert_hopper_wgmma() {
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;
    cvta.to.shared.u64 %rd1, dyn_smem;
    shr.u64 %rd2, %rd1, 4;
    and.b64 %rd3, %rd2, 16320;
    add.s64 %rd4, %rd3, 4611686293305360386;
    mov.b32 %r2, 0x40000040;
    mov.b64 %rd5, {%r1, %r2};
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0, %f1, %f2, %f3}, %rd4, %rd5, 1, 1, 1, 0, 0;
    ret;
}
""")
    wgmma_cert = tmp_path / "cert_wgmma.lean"
    subprocess.run(
        [str(LEAN_BIN), "audit-ptx", str(wgmma_ptx), "--arch", "sm_90a", "--emit-cert", str(wgmma_cert)],
        capture_output=True, text=True, check=True, cwd=str(ROOT),
    )
    txt1 = wgmma_cert.read_text()
    body1 = txt1.split("namespace TileCert.Cert.Ptx", 1)[1]
    assert "checkWgmmaDescKbBool_sound" in body1
    assert "checkWgmmaDescHiKbBool_sound" in body1
    assert "sorry" not in body1 and "native_decide" not in body1

    umma_ptx = tmp_path / "cert_umma.ptx"
    umma_ptx.write_text("""
.version 8.7
.target sm_100a
.address_size 64
.extern .shared .align 1024 .b8 dyn_smem[];
.visible .entry cert_blackwell_umma() {
    .reg .pred leader, p0;
    .reg .b32 %r<4>, dhi, id;
    .reg .b64 %rd<6>, b0d;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r0], 128;
    cvta.to.shared.u64 %rd1, dyn_smem;
    shr.u64 %rd2, %rd1, 4;
    and.b64 %rd3, %rd2, 16383;
    or.b64 %rd4, %rd3, 0x2000404000080000;
    mov.b32 dhi, 0x40004040;
    mov.b64 b0d, {%r2, dhi};
    @leader tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd4, b0d, id, p0;
    tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r1, 128;
    ret;
}
""")
    umma_cert = tmp_path / "cert_umma.lean"
    subprocess.run(
        [str(LEAN_BIN), "audit-ptx", str(umma_ptx), "--arch", "sm_100a", "--emit-cert", str(umma_cert)],
        capture_output=True, text=True, check=True, cwd=str(ROOT),
    )
    txt2 = umma_cert.read_text()
    body2 = txt2.split("namespace TileCert.Cert.Ptx", 1)[1]
    assert "checkUmmaDescKbBool_sound" in body2
    assert "checkUmmaDescHiKbBool_sound" in body2
    assert "sorry" not in body2 and "native_decide" not in body2

    # Independently kernel-check BOTH generated certificates with `lake env lean`
    for cert in (wgmma_cert, umma_cert):
        chk = subprocess.run(
            ["lake", "env", "lean", str(cert)],
            capture_output=True, text=True, cwd=str(ROOT), timeout=60,
        )
        assert chk.returncode == 0, f"Lean kernel check failed for {cert.name}:\n{chk.stdout}\n{chk.stderr}"


def test_ptx_real_flashinfer_blackwell_kda_umma():
    """Real FlashInfer Blackwell tcgen05 KDA kernel decodes 20/20 UMMA descriptors and slices 126/127 SMEM sites."""
    kda_ptx = ROOT / "third_party/flashinfer/csrc/kda/ptx/fixed_h64.ptx"
    if not kda_ptx.exists():
        pytest.skip("third_party/flashinfer not present")
    data = _run_ptx(kda_ptx, "--arch", "sm_100a")
    k = data["kernels"][0]
    assert k["ok"] is True, k["errors"]
    assert k["tcgen05_mma_ops"] == 20
    assert k["umma_descs_checked"] == 20
    assert k["umma_descs_invalid"] == 0
    assert k["smem_sites_total"] == 127
    assert k["smem_sites_sliced"] == 126
    assert k["smem_sites_verified_bcf"] == 125
    assert k["smem_sites_bank_conflicts"] == 1


def test_amdgpu_wave_specialization_exec_and_scc_probing(tmp_path: Path):
    """AmdIsa probes live consumer wavefronts (waveIdx=1..7) when wave 0 is excluded by either:
    (1) EXEC-mask specialization (v_cmp_ge_u32 vcc, v0, 64 + s_and_saveexec_b64 + s_cbranch_execz),
        catching a real 32-way LDS bank conflict in wave 1 instead of silently passing with exec=0;
    (2) scalar SCC wave-ID specialization (v_lshrrev_b32 v1, 6, v0 + v_readfirstlane_b32 + s_cmp_ge_u32 + s_cbranch_scc0),
        verifying wave 1's consumer LDS store using live v0=64..127 (avoiding wave 0 underflow)."""
    # Case 1: EXEC-mask wave specialization hiding a 32-way bank conflict in wave 1 (v0 = 64..127)
    exec_asm = """
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl wave_spec_exec_conflict
wave_spec_exec_conflict:
\t.amdhsa_group_segment_fixed_size 16384
\tv_cmp_ge_u32_e64 s[0:1], v0, 64
\ts_and_saveexec_b64 s[2:3], s[0:1]
\ts_cbranch_execz .LBB_DONE
\t// Consumer wave (v0 = 64..127): addr = (v0 - 64) * 128 -> all lanes hit bank 0 (32-way on CDNA4)
\tv_sub_u32 v2, v0, 64
\tv_lshlrev_b32 v3, 7, v2
\tds_read_b32 v4, v3
.LBB_DONE:
\ts_or_b64 exec, exec, s[2:3]
\ts_endpgm
"""
    p1 = tmp_path / "wave_spec_exec.s"
    p1.write_text(exec_asm)
    r1 = _run_lean(["audit-amdgpu", str(p1), "--arch", "cdna4", "--json"])
    assert r1.stdout.strip().startswith("{"), f"Bad JSON: {r1.stdout}\n{r1.stderr}"
    k1 = json.loads(r1.stdout)["kernels"][0]
    assert k1["lds_sites_total"] == 1
    assert k1["lds_sites_sliced"] == 1
    assert k1["lds_sites_bank_conflicts"] == 1
    assert k1["lds_site_reports"][0]["active_lanes"] == 64
    assert k1["lds_site_reports"][0]["max_way"] == 32

    # Case 2: Scalar SCC wave-ID specialization verifying BCF in consumer wave 1 (v0 = 64..127)
    scc_asm = """
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl wave_spec_scc_clean
wave_spec_scc_clean:
\t.amdhsa_group_segment_fixed_size 16384
\tv_lshrrev_b32 v1, 6, v0
\tv_readfirstlane_b32 s4, v1
\ts_cmp_ge_u32 s4, 1
\ts_cbranch_scc0 .LBB_PROD
\t// Consumer wave 1 (v0 = 64..127): contiguous 4B store -> 1-way BCF
\tv_sub_u32 v2, v0, 64
\tv_lshlrev_b32 v3, 2, v2
\tds_write_b32 v3, v4
\ts_branch .LBB_END
.LBB_PROD:
\t// Producer wave 0 (v0 = 0..63): contiguous 4B store -> 1-way BCF
\tv_lshlrev_b32 v5, 2, v0
\tds_write_b32 v5, v4
.LBB_END:
\ts_endpgm
"""
    p2 = tmp_path / "wave_spec_scc.s"
    p2.write_text(scc_asm)
    r2 = _run_lean(["audit-amdgpu", str(p2), "--arch", "cdna4", "--json"])
    assert r2.stdout.strip().startswith("{"), f"Bad JSON: {r2.stdout}\n{r2.stderr}"
    k2 = json.loads(r2.stdout)["kernels"][0]
    assert k2["ok"] is True, k2["errors"]
    assert k2["lds_sites_total"] == 2
    assert k2["lds_sites_sliced"] == 2
    assert k2["lds_sites_verified_bcf"] == 2
    assert k2["lds_sites_bank_conflicts"] == 0
    assert all(s["active_lanes"] == 64 for s in k2["lds_site_reports"])


def test_ptx_ptxas_fusion_trtllm_sts128_downgraded(tmp_path: Path):
    """Reproduces NVIDIA/TensorRT-LLM#23689: 4 contiguous 16B-aligned st.shared.f32
    instructions have 4-way scalar bank conflicts individually, but ptxas fuses them into
    a single 1-way conflict-free STS.128. TileCert detects the 4-wide fusion group,
    computes fused wavefronts (4), and downgrades the scalar sites to `likely-ptxas-fused`."""
    ptx = """
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[4096];
.visible .entry trtllm_sts128_pattern() {
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shl.b32 %r2, %r1, 4;
    mov.b32 %r3, smem;
    add.u32 %r4, %r3, %r2;
    st.shared.f32 [%r4], %f0;
    st.shared.f32 [%r4+4], %f1;
    st.shared.f32 [%r4+8], %f2;
    st.shared.f32 [%r4+12], %f3;
    ret;
}
"""
    p = tmp_path / "trtllm_sts128.ptx"
    p.write_text(ptx)
    data = _run_ptx(p, "--arch", "sm_90a", "--suggest-fix")
    k = data["kernels"][0]
    assert k["ptxas_fused_groups"] == 1
    assert k["smem_ops_b128"] == 1
    assert k["smem_ops_b32"] == 0
    assert k["total_smem_wavefronts"] == 4
    assert len(k["smem_site_reports"]) == 4
    for s in k["smem_site_reports"]:
        assert s["ptxas_fused_width"] == "b128"
        assert s["ptxas_fused_max_way"] == 1
        assert s["impact_tier"] == "likely-ptxas-fused"
    assert any("STS.128/LDS.128" in w for w in k["warnings"])
    # No spurious fix suggested for a likely-ptxas-fused 1-way group
    assert not data.get("suggested_fixes")


def test_ptx_ptxas_fusion_fbgemm_mbase_and_compare_regression(tmp_path: Path):
    """Reproduces pytorch/FBGEMM#6979:
    (1) Contiguous 8B-aligned ld.shared.f32 pairs are detected as ptxas-fused b64 (LDS.64),
        so --suggest-fix enforces M >= 3 (8B granularity) and never recommends an M=2 swizzle
        that breaks LDS.64 vectorization;
    (2) `tilecert compare` catches a bit-0-flipping M=2 patch as VECTORIZATION_REGRESSION (exit 1),
        while accepting an M=3 pair-preserving swizzle as IMPROVED (exit 0)."""
    import re as _re
    from tilecert import cli as tc_cli

    # Conflicting 8B-aligned pair load: row = lane, row stride = 32B -> 4-way fused b64 conflict (wf=8)
    before_conf = tmp_path / "fbgemm_before_conf.ptx"
    before_conf.write_text("""
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[4096];
.visible .entry fbgemm_tile() {
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shl.b32 %r2, %r1, 5;
    mov.b32 %r3, smem;
    add.u32 %r4, %r3, %r2;
    ld.shared.f32 %f0, [%r4];
    ld.shared.f32 %f1, [%r4+4];
    ret;
}
""")
    d_conf = _run_ptx(before_conf, "--arch", "sm_90a", "--suggest-fix")
    k_conf = d_conf["kernels"][0]
    assert k_conf["ptxas_fused_groups"] == 1
    assert k_conf["smem_ops_b64"] == 1
    assert k_conf["smem_ops_b32"] == 0
    assert k_conf["total_smem_wavefronts"] == 8
    for s in k_conf["smem_site_reports"]:
        assert s["ptxas_fused_width"] == "b64"
        assert s["ptxas_fused_max_way"] == 4
    fixes = d_conf.get("suggested_fixes") or []
    assert len(fixes) >= 1
    for fx in fixes:
        m = _re.search(r"Swizzle<(\d+),(\d+),(-?\d+)>", fx["fix"])
        if m:
            assert int(m.group(2)) >= 3, f"Fix broke LDS.64 alignment (M<3): {fx['fix']}"

    # M=3 pair-preserving swizzle: addr ^= ((row >> 2) & 3) << 3 -> still fused b64, 1-way BCF (wf=2)
    after_m3 = tmp_path / "fbgemm_after_m3.ptx"
    after_m3.write_text("""
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[4096];
.visible .entry fbgemm_tile() {
    .reg .b32 %r<12>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shl.b32 %r2, %r1, 5;
    shr.u32 %r5, %r1, 2;
    and.b32 %r6, %r5, 3;
    shl.b32 %r7, %r6, 3;
    xor.b32 %r8, %r2, %r7;
    mov.b32 %r3, smem;
    add.u32 %r4, %r3, %r8;
    ld.shared.f32 %f0, [%r4];
    ld.shared.f32 %f1, [%r4+4];
    ret;
}
""")
    rc_ok = tc_cli.main(["compare", str(before_conf), str(after_m3), "--arch", "sm_90a"])
    assert rc_ok == 0

    # Regression case: clean b64 pair (lane*8 + {0,4}, wf=2) degraded by a bit-0-flipping M=2 XOR
    # that breaks +4 contiguity into 2x unfused b32 loads (b64: 1->0, b32: 0->2, wf: 2->2)
    before_vec = tmp_path / "vec_before.ptx"
    before_vec.write_text("""
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[4096];
.visible .entry vec_tile() {
    .reg .b32 %r<8>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shl.b32 %r2, %r1, 3;
    mov.b32 %r3, smem;
    add.u32 %r4, %r3, %r2;
    ld.shared.f32 %f0, [%r4];
    ld.shared.f32 %f1, [%r4+4];
    ret;
}
""")
    after_broken_m2 = tmp_path / "vec_after_m2.ptx"
    after_broken_m2.write_text("""
.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[4096];
.visible .entry vec_tile() {
    .reg .b32 %r<12>;
    .reg .f32 %f<4>;
    mov.u32 %r0, %tid.x;
    and.b32 %r1, %r0, 31;
    shl.b32 %r2, %r1, 3;
    and.b32 %r5, %r1, 1;
    shl.b32 %r6, %r5, 2;
    xor.b32 %r7, %r2, %r6;
    add.u32 %r8, %r2, 4;
    xor.b32 %r9, %r8, %r6;
    mov.b32 %r3, smem;
    add.u32 %r10, %r3, %r7;
    add.u32 %r11, %r3, %r9;
    ld.shared.f32 %f0, [%r10];
    ld.shared.f32 %f1, [%r11];
    ret;
}
""")
    rc_reg = tc_cli.main(["compare", str(before_vec), str(after_broken_m2), "--arch", "sm_90a"])
    assert rc_reg == 1


def test_parse_sass_smem_ops_and_sass_regression():
    """Verify SASS LDS/STS/LDSM/STSM histogram parsing on cuobjdump/nvdisasm output and
    SASS-level vectorization regression detection in compare_ptx_reports."""
    from tilecert.cli import compare_ptx_reports, parse_sass_smem_ops

    sass_before = """
\tcode for sm_90a
\t\tFunction : _Z10fbgemm_gemmPf
\t.headerflags\t@"EF_CUDA_TEXMODE_UNIFIED"
        /*0040*/                   LDS.64 R4, [R2+0x10] ;
        /*0050*/                   LDS.64 R6, [R2+0x18] ;
        /*0060*/                   STS.U128 [R8], R12 ;
        /*0070*/                   LDSM.16.M88.4 R16, [R2] ;
"""
    sass_after = """
\tcode for sm_90a
\t\tFunction : _Z10fbgemm_gemmPf
        /*0040*/                   LDS R4, [R2+0x10] ;
        /*0050*/                   LDS R5, [R2+0x14] ;
        /*0060*/                   LDS R6, [R2+0x18] ;
        /*0070*/                   LDS R7, [R2+0x1c] ;
        /*0080*/                   STS.U128 [R8], R12 ;
        /*0090*/                   LDSM.16.M88.4 R16, [R2] ;
"""
    hb = parse_sass_smem_ops(sass_before)["_Z10fbgemm_gemmPf"]
    ha = parse_sass_smem_ops(sass_after)["_Z10fbgemm_gemmPf"]
    assert hb["lds_64"] == 2 and hb["lds_32"] == 0 and hb["sts_128"] == 1 and hb["ldsm"] == 1
    assert ha["lds_64"] == 0 and ha["lds_32"] == 4 and ha["sts_128"] == 1 and ha["ldsm"] == 1

    cmp_rep = compare_ptx_reports(
        {"kernels": [{"name": "_Z10fbgemm_gemmPf", "smem_sites_bank_conflicts": 2, "total_smem_wavefronts": 8, "sass_smem_ops": hb}]},
        {"kernels": [{"name": "_Z10fbgemm_gemmPf", "smem_sites_bank_conflicts": 0, "total_smem_wavefronts": 4, "sass_smem_ops": ha}]},
    )
    assert cmp_rep["passed"] is False
    assert cmp_rep["kernels"][0]["status"] == "VECTORIZATION_REGRESSION"
    assert cmp_rep["kernels"][0]["vectorization_regression"] is True


def test_amdgpu_b128_4byte_hardware_alignment(tmp_path: Path):
    """AMD CDNA3/CDNA4 ds_read_b128/ds_write_b128 require 4-byte (dword) alignment,
    not 16-byte alignment (matches LLVM base+imm splits like FB-128 offset=22)."""
    ok_asm = """
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl cdna4_b128_4b_ok
cdna4_b128_4b_ok:
\t.amdhsa_group_segment_fixed_size 4096
\tv_lshlrev_b32 v1, 4, v0
\tv_add_u32 v2, 2, v1
\tds_write_b128 v2, v[4:7] offset:22
\ts_waitcnt lgkmcnt(0)
\tds_read_b128 v[8:11], v2 offset:22
\ts_endpgm
"""
    p_ok = tmp_path / "cdna4_b128_4b_ok.s"
    p_ok.write_text(ok_asm)
    r_ok = _run_lean(["audit-amdgpu", str(p_ok), "--arch", "cdna4", "--json"])
    k_ok = json.loads(r_ok.stdout)["kernels"][0]
    assert k_ok["ok"] is True, k_ok["errors"]
    assert k_ok["lds_sites_misaligned"] == 0

    bad_asm = """
\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"
\t.globl cdna4_b128_2b_bad
cdna4_b128_2b_bad:
\t.amdhsa_group_segment_fixed_size 4096
\tv_lshlrev_b32 v1, 4, v0
\tds_write_b128 v1, v[4:7] offset:2
\ts_endpgm
"""
    p_bad = tmp_path / "cdna4_b128_2b_bad.s"
    p_bad.write_text(bad_asm)
    r_bad = _run_lean(["audit-amdgpu", str(p_bad), "--arch", "cdna4", "--json"])
    k_bad = json.loads(r_bad.stdout)["kernels"][0]
    assert k_bad["ok"] is False
    assert k_bad["lds_sites_misaligned"] == 1


def test_ttgir_local_dealloc_tracks_peak_live_smem(tmp_path: Path):
    """Ttgir.lean tracks live ttg.local_alloc SSA values and releases them on ttg.local_dealloc
    so reused sequential allocations measure peak live SMEM rather than naive cumulative sum."""
    reused = """
#shared = #ttg.amd_rotating_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>
module attributes {"ttg.target" = "hip:gfx950"} {
  tt.func public @reused_lds() {
    %a = ttg.local_alloc : () -> !ttg.memdesc<256x256xf16, #shared, #ttg.shared_memory, mutable>
    ttg.local_dealloc %a : !ttg.memdesc<256x256xf16, #shared, #ttg.shared_memory, mutable>
    %b = ttg.local_alloc : () -> !ttg.memdesc<256x256xf16, #shared, #ttg.shared_memory, mutable>
    ttg.local_dealloc %b : !ttg.memdesc<256x256xf16, #shared, #ttg.shared_memory, mutable>
    tt.return
  }
}
"""
    p_ok = tmp_path / "reused_lds.ttgir"
    p_ok.write_text(reused)
    r_ok = _run_lean(["audit-ttgir", str(p_ok), "--arch", "gfx950", "--json"])
    d_ok = json.loads(r_ok.stdout)
    assert d_ok["ok"] is True, d_ok["errors"]
    assert d_ok["total_smem_bytes"] == 131072

    overflow = reused.replace(
        "    ttg.local_dealloc %a : !ttg.memdesc<256x256xf16, #shared, #ttg.shared_memory, mutable>\n", ""
    )
    p_bad = tmp_path / "overflow_lds.ttgir"
    p_bad.write_text(overflow)
    r_bad = _run_lean(["audit-ttgir", str(p_bad), "--arch", "gfx950", "--json"])
    d_bad = json.loads(r_bad.stdout)
    assert d_bad["ok"] is False
    assert d_bad["total_smem_bytes"] == 262144
    assert any("exceeds gfx950 capacity" in e for e in d_bad["errors"])


def test_compare_load_store_trap_spills_dropped_amdgpu_and_ttgir(tmp_path: Path):
    """Verify upgraded `tilecert compare` catches:
      1. 2-sided buffer trap (loads improve 32w->1w while stores regress 1w->2w),
      2. register spill regressions and dropped kernels,
      3. AMDGPU `.s` and Triton `.ttgir` before/after comparisons."""
    from tilecert import cli as tc_cli
    from tilecert.cli import compare_audit_reports

    # 1. 2-sided load->store trap on real PTX (net wavefronts drop 33->3, yet store regressed!)
    ptx_tmpl = """.version 8.5
.target sm_90a
.address_size 64
.shared .align 16 .b8 smem[8192];
.visible .entry staged_k() {{
    .reg .b32 %r<8>;
    mov.u32 %r0, %tid.x;
    shl.b32 %r1, %r0, {st_sh};
    shl.b32 %r2, %r0, {ld_sh};
    mov.b32 %r3, smem;
    add.u32 %r4, %r3, %r1;
    add.u32 %r5, %r3, %r2;
    st.shared.u32 [%r4], %r0;
    ld.shared.u32 %r6, [%r5];
    ret;
}}
"""
    p_base = tmp_path / "base.ptx"
    p_trap = tmp_path / "trap.ptx"
    p_good = tmp_path / "good.ptx"
    p_base.write_text(ptx_tmpl.format(st_sh=2, ld_sh=7))  # WR 1w, RD 32w
    p_trap.write_text(ptx_tmpl.format(st_sh=3, ld_sh=2))  # WR 2w (REGRESSION!), RD 1w
    p_good.write_text(ptx_tmpl.format(st_sh=2, ld_sh=2))  # WR 1w, RD 1w

    assert tc_cli.main(["compare", str(p_base), str(p_trap), "--arch", "sm_90a"]) == 1
    assert tc_cli.main(["compare", str(p_base), str(p_good), "--arch", "sm_90a"]) == 0

    # 2. Spill regression and dropped kernel
    rep_spill = compare_audit_reports(
        {"kernels": [{"name": "k1", "local_spill_ops": 0}, {"name": "k2", "local_spill_ops": 0}]},
        {"kernels": [{"name": "k1", "local_spill_ops": 4}]},
    )
    assert rep_spill["passed"] is False
    assert rep_spill["dropped_kernels"] == ["k2"]
    assert rep_spill["kernels"][0]["status"] == "SPILL_REGRESSION"
    assert rep_spill["kernels"][0]["spill_regression"] is True

    # 3. AMDGPU `.s` before/after
    s_bad = tmp_path / "before.s"
    s_ok = tmp_path / "after.s"
    s_bad.write_text(
        '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"\n'
        "\t.globl lds_k\nlds_k:\n"
        "\tv_lshlrev_b32_e32 v1, 7, v0\n"
        "\tds_read_b32 v2, v1\n\ts_endpgm\n"
    )
    s_ok.write_text(
        '\t.amdgcn_target "amdgcn-amd-amdhsa--gfx950"\n'
        "\t.globl lds_k\nlds_k:\n"
        "\tv_lshlrev_b32_e32 v1, 2, v0\n"
        "\tds_read_b32 v2, v1\n\ts_endpgm\n"
    )
    assert tc_cli.main(["compare", str(s_bad), str(s_ok), "--arch", "gfx950"]) == 0
    assert tc_cli.main(["compare", str(s_ok), str(s_bad), "--arch", "gfx950"]) == 1

    # 4. TTGIR `.ttgir` before/after (CDNA4 Swizzle<3,4,3> -> amd_rotating_shared)
    t_bad = tmp_path / "before.ttgir"
    t_ok = tmp_path / "after.ttgir"
    t_bad.write_text(
        '#shared = #ttg.nvmma_shared<{swizzlingByteWidth = 128, transposed = false, elementBitWidth = 16}>\n'
        'module attributes {"ttg.target" = "hip:gfx950"} {\n'
        "  tt.func public @k() {\n"
        "    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #ttg.shared_memory, mutable>\n"
        "    tt.return\n  }\n}\n"
    )
    t_ok.write_text(
        '#shared = #ttg.amd_rotating_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>\n'
        'module attributes {"ttg.target" = "hip:gfx950"} {\n'
        "  tt.func public @k() {\n"
        "    %a = ttg.local_alloc : () -> !ttg.memdesc<64x64xbf16, #shared, #ttg.shared_memory, mutable>\n"
        "    tt.return\n  }\n}\n"
    )
    assert tc_cli.main(["compare", str(t_bad), str(t_ok), "--arch", "gfx950"]) == 0
    assert tc_cli.main(["compare", str(t_ok), str(t_bad), "--arch", "gfx950"]) == 1
