#!/usr/bin/env python3
"""
TileCert — Local Proof-Latency, Peak RSS, & Automation Scorecard

Measures cold elaboration & kernel-checking time and peak RSS for every
benchmark/certificate Lean 4 file on this CPU machine (strictly sequential,
single-process, zero concurrent builds), and prints a paper-ready scorecard.
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BENCH_MODULES = [
    ("BankConflictExamples", "TileCert/Examples/BankConflictExamples.lean"),
    ("HardwareSuiteExamples", "TileCert/Examples/HardwareSuiteExamples.lean"),
    ("WildKernelAudit", "TileCert/Examples/WildKernelAudit.lean"),
    ("ConsistencyModel", "TileCert/Hardware/ConsistencyModel.lean"),
    ("PtxCertificates", "TileCert/Examples/PtxCertificates.lean"),
    ("TmemModel", "TileCert/Hardware/TmemModel.lean"),
    ("BlockScaledModel", "TileCert/Hardware/BlockScaledModel.lean"),
    ("OptimizerModel", "TileCert/Hardware/OptimizerModel.lean"),
    ("AmdLdsModel", "TileCert/Hardware/AmdLdsModel.lean"),
    ("LinearLayout", "TileCert/Hardware/LinearLayout.lean"),
]


def count_theorems(path: str) -> tuple[int, int]:
    txt = open(path).read()
    thms = re.findall(r"^\s*(?:private\s+)?theorem\s+([A-Za-z0-9_']+)", txt, flags=re.M)
    auto = len(re.findall(
        r"\b(prove_bank_conflict_free|prove_coalesced|prove_in_bounds|prove_valid_descriptor|"
        r"prove_in_bounds_2d|prove_injective_2d|prove_producer_consumer_consistent|"
        r"prove_step_sound|prove_tma_base_aligned)\b",
        txt,
    ))
    return len(thms), auto


def main() -> None:
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.elan/bin") + ":" + env.get("PATH", "")

    rows = []
    print("=== TileCert Local Proof-Latency & Automation Scorecard ===\n")
    print(f"{'Module':24s} | {'Thms':>4s} | {'Tactic':>6s} | {'Wall(s)':>7s} | {'ms/thm':>7s} | {'PeakRSS(MB)':>11s}")
    print("-" * 74)

    total_thms = 0
    total_auto = 0
    total_sec = 0.0
    max_rss_mb = 0.0

    for name, rel in BENCH_MODULES:
        full = os.path.join(REPO_ROOT, rel)
        n_thms, n_auto = count_theorems(full)
        t0 = time.perf_counter()
        # Use `/usr/bin/time -v` if available, else python wait4 rusage via subprocess
        res = subprocess.run(
            ["/usr/bin/time", "-f", "%M", "lake", "env", "lean", full],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
        )
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"Lean check failed on {rel}:\n{res.stdout}\n{res.stderr}")
        rss_kb = 0
        for ln in reversed(res.stderr.strip().splitlines()):
            if ln.strip().isdigit():
                rss_kb = int(ln.strip())
                break
        rss_mb = rss_kb / 1024.0
        ms_per = (dt * 1000.0) / max(n_thms, 1)
        total_thms += n_thms
        total_auto += n_auto
        total_sec += dt
        max_rss_mb = max(max_rss_mb, rss_mb)
        print(f"{name:24s} | {n_thms:4d} | {n_auto:6d} | {dt:7.2f} | {ms_per:7.1f} | {rss_mb:11.1f}")
        rows.append({
            "module": name,
            "file": rel,
            "theorems": n_thms,
            "tactic_calls": n_auto,
            "wall_sec": round(dt, 3),
            "ms_per_theorem": round(ms_per, 1),
            "peak_rss_mb": round(rss_mb, 1),
        })

    print("-" * 74)
    print(f"{'TOTAL':24s} | {total_thms:4d} | {total_auto:6d} | {total_sec:7.2f} | {(total_sec*1000/max(total_thms,1)):7.1f} | {max_rss_mb:11.1f}")

    out_path = os.path.join(REPO_ROOT, "tests", "proof_latency_scorecard.json")
    with open(out_path, "w") as f:
        json.dump({
            "total_theorems": total_thms,
            "total_tactic_calls": total_auto,
            "total_wall_sec": round(total_sec, 3),
            "mean_ms_per_theorem": round(total_sec * 1000.0 / max(total_thms, 1), 1),
            "max_peak_rss_mb": round(max_rss_mb, 1),
            "modules": rows,
        }, f, indent=2)
    print(f"\nSaved scorecard to {out_path}")


if __name__ == "__main__":
    main()
