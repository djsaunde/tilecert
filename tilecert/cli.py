#!/usr/bin/env python3
"""
Unified `tilecert` CLI wrapping both:
  - Native Lean 4 layout verifier (`tilecert-lean`: parse, check, scan, export, check-2d, check-tma, check-ptx-expr)
  - TileCert v2 NVPTX multi-thread CTA verifier (`check-ptx`, `emit-certs`, `sweep`)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
LEAN_CLI = os.path.join(REPO_ROOT, ".lake", "build", "bin", "tilecert-lean")

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)


def _delegate_lean(subcmd: str, rest: list[str]) -> int:
    if not os.path.exists(LEAN_CLI):
        print(
            f"ERROR: Lean CLI not built at {LEAN_CLI}. Run `LEAN_NUM_THREADS=2 lake build` first.",
            file=sys.stderr,
        )
        return 2
    return subprocess.run([LEAN_CLI, subcmd] + rest).returncode


def _cmd_check_ptx(argv: list[str]) -> int:
    from tilecert_driver import compile_real_cuda_to_ptx
    from tilecert_ptx import PtxCtaExecutor

    p = argparse.ArgumentParser(prog="tilecert check-ptx")
    p.add_argument("file", help="CUDA (.cu/.cuh) source file to compile to -O2 NVPTX and verify")
    p.add_argument("--kernel", default=None, help="Specific kernel entry name (defaults to all kernels)")
    p.add_argument("--arch", default="sm_80", help="Target SM arch for clang++/nvcc/ptxas (default: sm_80)")
    p.add_argument("--compiler", default="auto", choices=["auto", "clang", "nvcc"], help="CUDA->PTX compiler backend")
    p.add_argument("--std", default="c++20", help="C++ standard (default: c++20)")
    p.add_argument("--block", default="32,1,1", help="CTA blockDim x,y,z (default: 32,1,1)")
    p.add_argument("--smem", type=int, default=None, help="Shared-memory allocation limit in bytes")
    p.add_argument("-I", "--include", action="append", default=[], help="Extra include directory")
    p.add_argument("-D", "--define", action="append", default=[], help="Extra preprocessor define")
    args = p.parse_args(argv)

    with open(args.file) as f:
        src = f.read()

    _, kernels = compile_real_cuda_to_ptx(
        src,
        include_dirs=args.include,
        defines=args.define,
        arch=args.arch,
        std=args.std,
        compiler=args.compiler,
    )
    bdim = tuple(int(x) for x in args.block.split(","))
    if len(bdim) != 3:
        print("ERROR: --block must be x,y,z (e.g. 32,1,1)", file=sys.stderr)
        return 2

    targets = [args.kernel] if args.kernel else list(kernels.keys())
    any_fail = False
    for kname in targets:
        if kname not in kernels:
            print(f"ERROR: kernel '{kname}' not found (available: {list(kernels.keys())})", file=sys.stderr)
            return 2
        k = kernels[kname]
        # Allocate default 64 KiB dummy global buffers for pointer params
        gbufs = {pm.name: bytearray(65536) for pm in k.params if pm.ptype in (".u64", ".b64")}
        rep = PtxCtaExecutor(
            k, block_dim=bdim, smem_bytes=args.smem, gmem_buffers=gbufs
        ).run()
        ok = (
            not rep.has_oob
            and not rep.has_collisions
            and not rep.has_races
            and not rep.has_deadlock
            and rep.bank_conflict_free
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {rep.summary()}")
        if not ok:
            any_fail = True
            if rep.smem_oobs:
                print(f"  first smem OOB: {rep.smem_oobs[0]}")
            if rep.smem_collisions:
                print(f"  first collision: {rep.smem_collisions[0]}")
            if rep.smem_races:
                print(f"  first RAW/WAR race: {rep.smem_races[0]}")
            if rep.barrier_deadlocks:
                print(f"  barrier deadlock: {rep.barrier_deadlocks[0]}")
            if rep.bank_conflicts:
                print(f"  first bank conflict: {rep.bank_conflicts[0]}")
    return 1 if any_fail else 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    lean_cmds = {"parse", "check", "scan", "export", "check-2d", "check-tma", "check-ptx-expr"}

    if not argv or argv[0] in ("-h", "--help"):
        print("TileCert v0.2.0 — Formal GPU Layout & NVPTX Verifier (Lean 4)")
        print("\nCommands:")
        print("  tilecert check-ptx <file.cu> [--kernel K] [--arch sm_80] [--block 32,1,1] [-I dir] [-D def]")
        print("  tilecert emit-certs          Generate Lean 4 certificates from real upstream headers")
        print("  tilecert sweep               Run 106-case upstream PTX sweep (CUTLASS/FlashInfer/TK/vLLM)")
        print("  tilecert parse|check|scan|export|check-2d|check-tma|check-ptx-expr ...")
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd in lean_cmds:
        return _delegate_lean(cmd, rest)
    if cmd == "check-ptx":
        return _cmd_check_ptx(rest)
    if cmd == "emit-certs":
        return subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, "emit_ptx_certs.py")] + rest).returncode
    if cmd == "sweep":
        return subprocess.run([sys.executable, os.path.join(SCRIPTS_DIR, "sweep_ptx_v2.py")] + rest).returncode

    print(f"ERROR: unknown command '{cmd}' (run `tilecert --help`)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
