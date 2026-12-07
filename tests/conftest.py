"""Shared pytest fixtures for TileCert.

Batches all emitted Lean 4 proof certificates across the test session into at
most two parallel `lake env lean` invocations at session teardown (capped at 2
workers to stay well within 4-core / 15 GiB RAM limits), preserving full Lean 4
kernel + `#print axioms` verification for every emitted certificate.

Pass `--no-lean-certs` during fast local Python iteration to skip invoking
`lake env lean` (static syntax/forbidden-token checks still run).
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--no-lean-certs",
        action="store_true",
        default=False,
        help="Skip invoking `lake env lean` on emitted .lean certificates (fast local Python loop).",
    )


def _strip_lean_comments(text: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", text, flags=re.S)
    return "\n".join(ln.split("--")[0] for ln in no_block.splitlines())


def _run_lean_shard(
    shard_id: int,
    entries: list[tuple[int, str, str, list[str], str]],
    env: dict[str, str],
) -> None:
    imports: list[str] = []
    seen_imports: set[str] = set()
    sections: list[str] = []
    expected_thms: list[tuple[str, str]] = []

    for idx, label, text, thms, ns in entries:
        body_lines: list[str] = []
        for ln in text.splitlines():
            if re.match(r"^\s*import\s+", ln):
                imp = ln.strip()
                if imp not in seen_imports:
                    seen_imports.add(imp)
                    imports.append(imp)
            else:
                ln = re.sub(r"^(\s*open\s+)(TileCert\b|Std\b)", r"\1_root_.\2", ln)
                body_lines.append(ln)

        batch_ns = f"_BatchCert_{idx}"
        ns_prefix = f"{ns}." if ns else ""
        axiom_lines = []
        for t in thms:
            fq = f"{batch_ns}.{ns_prefix}{t}"
            expected_thms.append((label, fq))
            axiom_lines.append(f"#print axioms {fq}")

        sections.append(
            f"-- === Cert {idx}: {label} ===\n"
            f"namespace {batch_ns}\n"
            + "\n".join(body_lines)
            + f"\nend {batch_ns}\n"
            + "\n".join(axiom_lines)
            + "\n"
        )

    combined = "\n".join(imports) + "\n\n" + "\n".join(sections)

    with tempfile.TemporaryDirectory(prefix=f"tilecert_lean_shard{shard_id}_") as tmpdir:
        batch_file = Path(tmpdir) / f"BatchCertShard{shard_id}.lean"
        batch_file.write_text(combined, encoding="utf-8")
        res = subprocess.run(
            ["lake", "env", "lean", str(batch_file)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )

    assert res.returncode == 0, (
        f"Batched Lean cert shard {shard_id} failed ({len(entries)} certs):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert "sorryAx" not in res.stdout and "sorry" not in res.stderr.lower(), (
        f"Forbidden sorry in Lean batch shard {shard_id}:\n{res.stdout}\n{res.stderr}"
    )

    for label, fq in expected_thms:
        m = re.search(rf"'{re.escape(fq)}' depends on axioms: \[([^\]]*)\]", res.stdout)
        if m:
            used = {a.strip() for a in m.group(1).split(",") if a.strip()}
            assert used <= STD_AXIOMS, (
                f"Non-standard axioms for {fq} ({label}): {used - STD_AXIOMS}"
            )
        else:
            assert f"'{fq}' does not depend on any axioms" in res.stdout, (
                f"Missing #print axioms output for {fq} ({label}):\n{res.stdout}"
            )


class _LeanCertBatch:
    def __init__(self, *, skip_lean: bool = False) -> None:
        self.skip_lean = skip_lean
        self.entries: list[tuple[int, str, str, list[str], str]] = []

    def add(self, cert_path: Path, *, require_theorems: bool = True) -> str:
        text = cert_path.read_text(encoding="utf-8")
        stripped = _strip_lean_comments(text)
        for forbidden in ("sorry", "admit", "native_decide"):
            assert not re.search(rf"\b{forbidden}\b", stripped), (
                f"Forbidden token '{forbidden}' in emitted cert {cert_path}"
            )
        assert not re.search(r"^\s*axiom\b", stripped, flags=re.M), (
            f"Forbidden custom axiom in emitted cert {cert_path}"
        )
        ns_m = re.search(r"^namespace\s+([A-Za-z0-9_.]+)", stripped, flags=re.M)
        ns = ns_m.group(1) if ns_m else ""
        thms = re.findall(r"^theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.M)
        if require_theorems:
            assert thms, f"No theorems found in emitted cert {cert_path}"
        self.entries.append((len(self.entries), cert_path.name, text, thms, ns))
        return text

    def flush(self) -> None:
        if not self.entries or self.skip_lean:
            return

        env = os.environ.copy()
        elan_bin = str(Path.home() / ".elan" / "bin")
        if elan_bin not in env.get("PATH", "").split(":"):
            env["PATH"] = elan_bin + ":" + env.get("PATH", "")

        if len(self.entries) <= 2:
            _run_lean_shard(0, self.entries, env)
            return

        # Greedy LPT bin-packing across 2 shards (by cert text size) to balance kernel work
        shards: list[list[tuple[int, str, str, list[str], str]]] = [[], []]
        loads = [0, 0]
        for entry in sorted(self.entries, key=lambda e: len(e[2]), reverse=True):
            tgt = 0 if loads[0] <= loads[1] else 1
            shards[tgt].append(entry)
            loads[tgt] += len(entry[2])

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(_run_lean_shard, sid, shard, env)
                for sid, shard in enumerate(shards)
                if shard
            ]
            for f in futs:
                f.result()


@pytest.fixture(scope="session")
def _lean_cert_batch(request: pytest.FixtureRequest):
    batch = _LeanCertBatch(skip_lean=bool(request.config.getoption("--no-lean-certs")))
    yield batch
    batch.flush()


@pytest.fixture
def verify_lean_cert(_lean_cert_batch: _LeanCertBatch) -> Callable[[Path], str]:
    """Queue an emitted `.lean` certificate for session-batched Lean 4 kernel checking."""
    return _lean_cert_batch.add
