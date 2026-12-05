# AGENTS.md — Verification Gates & Engineering Discipline (`TileCert`)

This repository formalizes NVIDIA's hierarchical CuTe layout algebra, swizzle functors, and GPU memory-layout verification tactics (`prove_bank_conflict_free`, `prove_coalesced`, `prove_in_bounds`, `prove_valid_descriptor`) in **Lean 4** (`leanprover/lean4:v4.36.0`, core `Init` + `Std` only — **no Mathlib**).

Read [docs/PROPOSAL.md](docs/PROPOSAL.md), [RESEARCH_INVESTIGATION.md](RESEARCH_INVESTIGATION.md), and [PROJECT_PLAN.md](PROJECT_PLAN.md) before making architectural changes.

---

## 1. Hard Verification Gates (Non-Negotiable)

Every task or edit MUST satisfy all four gates before finishing:

1. **Compiler Gate (`lake build`):**
   - Run `LEAN_NUM_THREADS=2 lake build` (strictly **single-process / sequential** — NEVER run concurrent `lake build` commands or parallel subagents invoking `lake build` on this 15 GiB RAM / 4-core machine, as multiple concurrent `lean` workers can exhaust RAM and freeze the system) and confirm exit status `0` with **zero errors and zero warnings**.
   - **Never run kernel `by decide` on `String` lexers, parsers, or code generators** (reducing `String.toList`/`Char` recursion inside Lean's uncompiled kernel causes unbounded memory blowup and Linux OOM kills); test string parsers/exporters via the compiled native CLI binary + `pytest`.
2. **No Cheating (Zero `sorry`, `admit`, Custom `axiom`, or `native_decide`):**
   - `sorry`, `admit`, and custom `axiom` declarations are strictly forbidden in all non-scratch source files under `TileCert/`.
   - **`native_decide` is forbidden** for theorems (it introduces `Lean.ofReduceBool` / `Lean.trustCompiler`). Use kernel-checked `decide`, `omega`, `grind`, or `bv_decide` (LRAT-checked).
   - Every core theorem MUST be verified with `#print axioms <theorem_name>` showing **only standard Lean axioms**: `{propext, Classical.choice, Quot.sound}` (or empty for purely constructive proofs).
3. **Differential Oracle Gate (PyCuTe & Host C++20 CUTLASS):**
   - Any executable layout operation (`idx2crd`, `crd2idx`, `eval`, `coalesce`, `compose`, `complement`, `logical_divide`, `right_inverse`, `left_inverse`, `Swizzle`, `ComposedLayout`, `upcast`/`downcast`) MUST be cross-checked against NVIDIA's reference implementations using:
     ```bash
     .venv/bin/python scripts/oracle_pycute.py
     ```
   - Exported C++20 headers MUST compile cleanly against `third_party/cutlass/include` with `g++ -std=c++20 -Wall -Werror` (host-only, no `nvcc` needed).
4. **Scope Discipline (Vertical Slices):**
   - Implement and fully prove one focused vertical slice at a time. Never leave half-proved stubs across multiple files.

---

## 2. Ground-Truth Technical Guardrails (Audited vs CUTLASS & `arXiv:2603.02298v2`)

The following primary-source corrections supersede errors/omissions in `docs/PROPOSAL.md`:

1. **Colexicographical Ordering (`arXiv:2603.02298v2` §2.2.2, `pycute/int_tuple.py`):**
   - CuTe's `idx2crd` and `crd2idx` are **colexicographical** (column-major / leftmost-innermost dimension varies fastest), NOT lexicographical.
   - Example: for shape `(2, 3)`, linear index `1 ↦ (1, 0)` and `2 ↦ (0, 1)`.
2. **Exact `Swizzle<B, M, S>` Semantics (`include/cute/swizzle.hpp`, `pycute/swizzle.py`):**
   - `B` = `BBits` (number of XOR mask bits, `B ≥ 0`), **NOT** base bits.
   - `M` = `MBase` (number of untouched LSB base bits, `M ≥ 0`), **NOT** mask bits.
   - `S` = `SShift : Int` (signed shift distance; `S > 0` shifts right, `S < 0` shifts left), with mandatory precondition **`|S| ≥ B`** (required for involution/bijectivity).
   - `bit_msk = (1 <<< B) - 1`, `yyy_msk = bit_msk <<< (M + max 0 S)`, `apply(x) = x ^^^ shiftr (x &&& yyy_msk) S`.
   - Model `ComposedLayout (Outer, Offset, Inner)` and `upcast`/`downcast` (bits ↔ elements) as first-class constructs, including SM90 `Swizzle<0..3, 4, 3>` and SM100 `Swizzle<2, 5, 2>` (`SW128_32B`).
3. **Partial Layout Composition (`arXiv:2603.02298v2` §3.3.2–3.3.3):**
   - Plain `compose : Layout → Layout → Option Layout` is partial and requires the **stride divisibility** (Eq. 20) and **shape divisibility** (Eq. 21) preconditions. Non-divisible and swizzled compositions use `ComposedLayout`.
4. **Hardware-Faithful Bank-Conflict & Coalescing Models:**
   - Shared-memory bank conflicts MUST account for **access width** (`b8/b16/b32`: 1 phase × 32 lanes × 1 bank; `b64`: 2 phases × 16 lanes × 2 banks; `b128`/`ldmatrix`: 4 phases × 8 lanes × 4 banks), **word-level broadcasts** (`addr1 / 4 = addr2 / 4` is conflict-free), and separate **descriptor conformance** checks for SM90 `wgmma`/TMA and SM100 `tcgen05`/TMA.
   - Global coalescing MUST count **distinct 32-byte sectors** touched per warp transaction, not `max - min < CacheLineBytes`.
5. **Latency-Conscious Tactic Design (`< 2.0s` target on 4C / 15 GiB RAM):**
   - Run a fast (`< 5 ms`) executable conflict check for counterexample synthesis before invoking `bv_decide`.
   - Use `omega`/`grind` to lift symbolic outer dimensions/offsets modulo `2^(M + B + |S|)` and restrict `bv_decide` strictly to the narrow swizzle window (`BitVec 7`–`BitVec 10`).

---

## 3. Machine Constraints & Commands

- **Toolchain:** `leanprover/lean4:v4.36.0` (installed via `~/.elan/bin`). Keep dependencies strictly to Lean core (`Init` + `Std`).
- **Build:** `LEAN_NUM_THREADS=2 lake build` (strictly sequential)
- **Oracles:** `.venv/bin/python scripts/oracle_pycute.py`, `scripts/oracle_bank_model.py`, `scripts/oracle_hardware_models.py`
- **Bridge / C++20 Tests:** `.venv/bin/pytest -v tests/test_bridge.py`
- **Host C++20 Check:** `g++ -std=c++20 -O2 -Ithird_party/cutlass/include ...`
- **GPU Validation:** This machine has no NVIDIA GPU; keep CUDA/Nsight Compute scripts isolated under `tests/gpu_validation/` for remote H100/B200 runs.
