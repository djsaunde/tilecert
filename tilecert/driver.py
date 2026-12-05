#!/usr/bin/env python3
"""
TileCert v2 — Real-Header CUDA-to-PTX Compilation & Verification Driver

Compiles real upstream CUDA C++17/C++20 headers (`CUTLASS`, `FlashInfer`,
`ThunderKittens`, `vLLM`, etc.) to real `-O2` NVPTX on CPU using `clang++` +
the CUDA 12.9 SDK headers bundled in `.venv`, validates PTX with NVIDIA `ptxas`,
and executes the resulting PTX kernels through `PtxCtaExecutor`.

Zero GPU required.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from tilecert.ptx import (
    CtaTraceReport,
    ParsedKernel,
    PtxCtaExecutor,
    find_ptxas,
    parse_ptx_module,
    validate_ptx_with_ptxas,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CACHED_CUDA_ROOT: Optional[str] = None


def ensure_synthetic_cuda_root() -> str:
    """
    Build a lightweight synthetic CUDA toolkit root pointing at `.venv`'s bundled
    NVIDIA CUDA 12.9 headers + `ptxas`, so `clang++ --cuda-path=...` runs in native
    CUDA system-header mode without requiring a full system CUDA toolkit installation.
    """
    global _CACHED_CUDA_ROOT
    if _CACHED_CUDA_ROOT and os.path.isdir(_CACHED_CUDA_ROOT):
        return _CACHED_CUDA_ROOT

    nvidia_root = None
    for pyver in ("python3.13", "python3.12", "python3.11"):
        cand = os.path.join(REPO_ROOT, ".venv", "lib", pyver, "site-packages", "nvidia")
        if os.path.isdir(cand):
            nvidia_root = cand
            break
    if nvidia_root is None:
        raise RuntimeError("Could not find `.venv/.../site-packages/nvidia` CUDA headers")

    cuda_root = os.path.join(tempfile.gettempdir(), "tilecert_cuda_root_v2")
    inc_dir = os.path.join(cuda_root, "include")
    bin_dir = os.path.join(cuda_root, "bin")
    libdev_dir = os.path.join(cuda_root, "nvvm", "libdevice")
    os.makedirs(inc_dir, exist_ok=True)
    os.makedirs(bin_dir, exist_ok=True)
    os.makedirs(libdev_dir, exist_ok=True)

    ptxas = find_ptxas()
    if ptxas:
        dst_ptxas = os.path.join(bin_dir, "ptxas")
        if not os.path.exists(dst_ptxas):
            os.symlink(ptxas, dst_ptxas)

    real_libdev = os.path.join(nvidia_root, "cuda_nvcc", "nvvm", "libdevice", "libdevice.10.bc")
    libdev_dst = os.path.join(libdev_dir, "libdevice.10.bc")
    if os.path.exists(real_libdev):
        if os.path.exists(libdev_dst) and not os.path.islink(libdev_dst):
            os.unlink(libdev_dst)
        if not os.path.exists(libdev_dst):
            os.symlink(real_libdev, libdev_dst)
    elif not os.path.exists(libdev_dst):
        with open(libdev_dst, "wb") as f:
            f.write(b"")

    for sub in ("cuda_runtime/include", "cuda_nvcc/include", "cuda_cccl/include"):
        src_dir = os.path.join(nvidia_root, sub)
        if not os.path.isdir(src_dir):
            continue
        for entry in os.listdir(src_dir):
            dst = os.path.join(inc_dir, entry)
            if not os.path.exists(dst):
                os.symlink(os.path.join(src_dir, entry), dst)

    for hdr in ("curand_mtgp32_kernel.h", "curand_kernel.h"):
        hp = os.path.join(inc_dir, hdr)
        if not os.path.exists(hp):
            with open(hp, "w") as f:
                f.write("// Stub for device-only PTX compilation\n")

    vj = os.path.join(cuda_root, "version.json")
    if not os.path.exists(vj):
        with open(vj, "w") as f:
            f.write('{"cuda":{"version":"12.4.0"}}\n')

    _CACHED_CUDA_ROOT = cuda_root
    return cuda_root


def find_nvcc() -> Optional[str]:
    """Locate local `nvcc` if installed (no GPU required to run `nvcc -ptx`)."""
    p = shutil.which("nvcc")
    if p:
        return p
    for cand in ("/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"):
        if os.path.exists(cand):
            return cand
    return None


def compile_real_cuda_to_ptx(
    cuda_src: str,
    include_dirs: Optional[List[str]] = None,
    defines: Optional[List[str]] = None,
    arch: str = "sm_80",
    std: str = "c++20",
    opt: str = "-O2",
    extra_flags: Optional[List[str]] = None,
    verify_ptxas: bool = True,
    compiler: str = "auto",
) -> Tuple[str, Dict[str, ParsedKernel]]:
    """
    Compile real CUDA C++ source referencing upstream headers into validated PTX.
    `compiler`: "auto" (prefers `nvcc` for sm_90+/Hopper/Blackwell if installed, else `clang`),
                "clang" (local clang++ + bundled CUDA 12.9 SDK headers),
                "nvcc" (local `nvcc -ptx`, zero GPU required).
    """
    nvcc_bin = find_nvcc()
    use_nvcc = (
        compiler == "nvcc"
        or (compiler == "auto" and nvcc_bin is not None and arch.startswith(("sm_90", "sm_100", "sm_120")))
    )

    if use_nvcc:
        if not nvcc_bin:
            raise RuntimeError("compiler='nvcc' requested, but `nvcc` was not found in PATH or /usr/local/cuda/bin")
        with tempfile.TemporaryDirectory(prefix="tilecert_nvcc_") as tmp:
            cu_path = os.path.join(tmp, "kernel.cu")
            ptx_path = os.path.join(tmp, "kernel.ptx")
            with open(cu_path, "w") as f:
                f.write(cuda_src)
            cmd = [
                nvcc_bin, "-ptx", f"-arch={arch}", f"-std={std}", opt,
                "--expt-relaxed-constexpr", "--extended-lambda",
            ]
            for inc in (include_dirs or []):
                full = inc if os.path.isabs(inc) else os.path.join(REPO_ROOT, inc)
                cmd.extend(["-I", full])
            for d in (defines or []):
                cmd.append(f"-D{d}")
            for fl in (extra_flags or []):
                cmd.append(fl)
            cmd.extend([cu_path, "-o", ptx_path])
            res = subprocess.run(cmd, text=True, capture_output=True)
            if res.returncode != 0:
                raise RuntimeError(f"nvcc -ptx failed (rc={res.returncode}):\n{res.stderr}")
            with open(ptx_path) as f:
                ptx = f.read()
    else:
        cuda_root = ensure_synthetic_cuda_root()
        cmd = [
            "clang++", "-x", "cuda", "--cuda-device-only", "-S",
            f"--cuda-path={cuda_root}", f"--cuda-gpu-arch={arch}",
            opt, f"-std={std}", "-Wno-unknown-cuda-version",
        ]
        for inc in (include_dirs or []):
            full = inc if os.path.isabs(inc) else os.path.join(REPO_ROOT, inc)
            cmd.extend(["-I", full])
        for d in (defines or []):
            cmd.append(f"-D{d}")
        for fl in (extra_flags or []):
            cmd.append(fl)
        cmd.extend(["-o", "-", "-"])

        res = subprocess.run(cmd, input=cuda_src, text=True, capture_output=True)
        if res.returncode != 0:
            raise RuntimeError(f"clang++ compile failed (rc={res.returncode}):\n{res.stderr}")
        ptx = res.stdout

    if verify_ptxas:
        ok, msg = validate_ptx_with_ptxas(ptx, arch=arch)
        if not ok:
            raise RuntimeError(f"ptxas rejected PTX:\n{msg}")

    kernels = parse_ptx_module(ptx)
    return ptx, kernels


@dataclass
class RoundTripVerdict:
    name: str
    passed: bool
    smem_oobs: int
    gmem_oobs: int
    collisions: int
    mismatches: int
    total_elems: int
    max_bank_way: int
    excess_wavefronts: int
    first_mismatch: Optional[Tuple[int, int, int]] = None  # (idx, expected_bits, got_bits)


def make_unique_payload(num_elems: int, elem_bytes: int) -> bytearray:
    """Create unique deterministic per-element bit patterns so any mis-index is caught."""
    buf = bytearray(num_elems * elem_bytes)
    for i in range(num_elems):
        if elem_bytes == 4:
            # Distinct non-NaN positive floats (1.0, 2.0, ...) or unique u32 bit tags
            val = struct.pack("<f", float(i + 1))
            buf[4 * i : 4 * i + 4] = val
        elif elem_bytes == 2:
            # Distinct non-zero u16 bit patterns (1..65535)
            v = ((i + 1) & 0xFFFF)
            buf[2 * i : 2 * i + 2] = v.to_bytes(2, "little")
        elif elem_bytes == 1:
            # Mix index + high bits (for <= 256 elems, exact unique byte; for >256, mod-251 + XOR)
            v = ((i * 73 + 17) ^ (i >> 8)) & 0xFF
            if v == 0:
                v = 1
            buf[i] = v
        else:
            buf[i * elem_bytes : (i + 1) * elem_bytes] = (i + 1).to_bytes(elem_bytes, "little")
    return buf


def run_roundtrip_check(
    kernel: ParsedKernel,
    num_elems: int,
    elem_bytes: int,
    block_dim: Tuple[int, int, int] = (32, 1, 1),
    smem_bytes: Optional[int] = None,
    track_collisions: bool = True,
    extra_params: Optional[Dict[str, int]] = None,
) -> Tuple[RoundTripVerdict, CtaTraceReport]:
    """
    Execute a `(const T* g_in, T* g_out, ...)` PTX kernel on a full CTA and verify:
      - Zero smem/gmem OOB
      - Zero write-write collisions
      - Exact element-by-element round-trip (`g_out == g_in`)
      - Hardware-faithful bank-conflict stats
    """
    payload = make_unique_payload(num_elems, elem_bytes)
    g_out = bytearray(num_elems * elem_bytes)
    gmem = {
        kernel.param_names[0]: bytearray(payload),
        kernel.param_names[1]: g_out,
    }
    report = PtxCtaExecutor(
        kernel,
        block_dim=block_dim,
        smem_bytes=smem_bytes,
        params=extra_params,
        gmem_buffers=gmem,
        track_collisions=track_collisions,
    ).run()

    mismatches = 0
    first_mism = None
    for i in range(num_elems):
        a = payload[i * elem_bytes : (i + 1) * elem_bytes]
        b = g_out[i * elem_bytes : (i + 1) * elem_bytes]
        if a != b:
            mismatches += 1
            if first_mism is None:
                first_mism = (i, int.from_bytes(a, "little"), int.from_bytes(b, "little"))

    passed = (
        len(report.smem_oobs) == 0
        and len(report.gmem_oobs) == 0
        and len(report.smem_collisions) == 0
        and mismatches == 0
    )
    verdict = RoundTripVerdict(
        name=kernel.name,
        passed=passed,
        smem_oobs=len(report.smem_oobs),
        gmem_oobs=len(report.gmem_oobs),
        collisions=len(report.smem_collisions),
        mismatches=mismatches,
        total_elems=num_elems,
        max_bank_way=report.max_bank_way,
        excess_wavefronts=report.total_excess_wavefronts,
        first_mismatch=first_mism,
    )
    return verdict, report


def run_real_header_validation() -> None:
    print("=== Milestone 1B: Real Upstream Header -> PTX -> TileCert v2 Verification ===\n")

    # 1. Real CUTLASS C++ header: Swizzle<3,4,4> (buggy FP8) vs Swizzle<3,4,3> (fixed FP8)
    cutlass_src = r"""
#include <cute/swizzle.hpp>
#include <cute/swizzle_layout.hpp>
#include <cute/layout.hpp>
using namespace cute;

typedef unsigned u4 __attribute__((vector_size(16)));

extern "C" __global__ void cutlass_hdr_fp8_sw344(const u4* g_in, u4* g_out) {
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    auto sw = Swizzle<3, 4, 4>{};
    unsigned off = sw(lane * 128u);
    smem[off >> 4] = g_in[lane];
    __syncthreads();
    g_out[lane] = smem[off >> 4];
}

extern "C" __global__ void cutlass_hdr_fp8_sw343(const u4* g_in, u4* g_out) {
    __shared__ u4 smem[32 * 8];
    unsigned lane = threadIdx.x & 31u;
    auto sw = Swizzle<3, 4, 3>{};
    unsigned off = sw(lane * 128u);
    smem[off >> 4] = g_in[lane];
    __syncthreads();
    g_out[lane] = smem[off >> 4];
}
"""
    _, ks_cutlass = compile_real_cuda_to_ptx(cutlass_src, ["third_party/cutlass/include"], std="c++17")
    v_c1, _ = run_roundtrip_check(ks_cutlass["cutlass_hdr_fp8_sw344"], 32, 16, block_dim=(32, 1, 1), smem_bytes=32 * 128)
    v_c2, _ = run_roundtrip_check(ks_cutlass["cutlass_hdr_fp8_sw343"], 32, 16, block_dim=(32, 1, 1), smem_bytes=32 * 128)
    print(f"[CUTLASS Sw<3,4,4>] passed={v_c1.passed} max_bank_way={v_c1.max_bank_way} excess_wf={v_c1.excess_wavefronts}")
    print(f"[CUTLASS Sw<3,4,3>] passed={v_c2.passed} max_bank_way={v_c2.max_bank_way} excess_wf={v_c2.excess_wavefronts}")
    assert v_c1.max_bank_way == 2 and v_c2.max_bank_way == 1 and v_c2.excess_wavefronts == 0

    # 2. Real FlashInfer header: permuted_smem.cuh stride=12 (buggy) vs stride=16 (fixed)
    fi_src = r"""
#include <flashinfer/permuted_smem.cuh>
using namespace flashinfer;

extern "C" __global__ void fi_hdr_k128b_s12(const uint4* g_in, uint4* g_out) {
    __shared__ b128_t smem[16 * 12];
    smem_t<SwizzleMode::k128B> s(smem);
    unsigned tid = threadIdx.x;
    for (unsigned r = 0; r < 16; ++r) {
        if (tid < 12) {
            uint32_t off = s.get_permuted_offset<12>(r, tid);
            smem[off] = *(const b128_t*)&g_in[r * 12 + tid];
        }
    }
    __syncthreads();
    for (unsigned r = 0; r < 16; ++r) {
        if (tid < 12) {
            uint32_t off = s.get_permuted_offset<12>(r, tid);
            *(b128_t*)&g_out[r * 12 + tid] = smem[off];
        }
    }
}

extern "C" __global__ void fi_hdr_k128b_s16(const uint4* g_in, uint4* g_out) {
    __shared__ b128_t smem[16 * 16];
    smem_t<SwizzleMode::k128B> s(smem);
    unsigned tid = threadIdx.x;
    for (unsigned r = 0; r < 16; ++r) {
        if (tid < 16) {
            uint32_t off = s.get_permuted_offset<16>(r, tid);
            smem[off] = *(const b128_t*)&g_in[r * 16 + tid];
        }
    }
    __syncthreads();
    for (unsigned r = 0; r < 16; ++r) {
        if (tid < 16) {
            uint32_t off = s.get_permuted_offset<16>(r, tid);
            *(b128_t*)&g_out[r * 16 + tid] = smem[off];
        }
    }
}
"""
    _, ks_fi = compile_real_cuda_to_ptx(fi_src, ["third_party/flashinfer/include"], std="c++17")
    v_f1, _ = run_roundtrip_check(ks_fi["fi_hdr_k128b_s12"], 16 * 12, 16, block_dim=(32, 1, 1), smem_bytes=16 * 12 * 16)
    v_f2, _ = run_roundtrip_check(ks_fi["fi_hdr_k128b_s16"], 16 * 16, 16, block_dim=(32, 1, 1), smem_bytes=16 * 16 * 16)
    print(f"[FlashInfer stride=12] passed={v_f1.passed} smem_oobs={v_f1.smem_oobs} collisions={v_f1.collisions} mismatches={v_f1.mismatches}/{v_f1.total_elems}")
    print(f"[FlashInfer stride=16] passed={v_f2.passed} smem_oobs={v_f2.smem_oobs} collisions={v_f2.collisions} mismatches={v_f2.mismatches}/{v_f2.total_elems}")
    assert not v_f1.passed and v_f1.smem_oobs > 0 and v_f1.collisions > 0 and v_f1.mismatches > 0
    assert v_f2.passed

    # 3. Real ThunderKittens header: kittens.cuh (float nonswizzled, float 32B swizzle, bf16 ldmatrix, warpgroup OOB)
    tk_src = r"""
#include <kittens.cuh>
using namespace kittens;

// Buggy: st<float, 16, 16, false> warp::load (unconditional swizzle XOR)
extern "C" __global__ void tk_hdr_fl_16x16_nosw_load(const float* g_in, float* g_out) {
    __shared__ st<float, 16, 16, false> s_in;
    __shared__ st<float, 16, 16, true> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        *s_in.idx(s_in.data, {i / 16, i % 16}) = g_in[i];
    }
    __syncthreads();
    rt_fl<16, 16> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) {
        g_out[i] = *s_out.idx(s_out.data, {i / 16, i % 16});
    }
}

// Buggy: st<float, 16, 16, true, 32> warp::load (hardcoded +32 stride)
extern "C" __global__ void tk_hdr_fl_16x16_sw32_load(const float* g_in, float* g_out) {
    __shared__ st<float, 16, 16, true, 32> s_in;
    __shared__ st<float, 16, 16, true, 64> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        *s_in.idx(s_in.data, {i / 16, i % 16}) = g_in[i];
    }
    __syncthreads();
    rt_fl<16, 16> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) {
        g_out[i] = *s_out.idx(s_out.data, {i / 16, i % 16});
    }
}

// Clean: st<bf16, 16, 16, true> warp::load -> warp::store (uses real ldmatrix.x4!)
extern "C" __global__ void tk_hdr_bf16_16x16_clean(const uint16_t* g_in, uint16_t* g_out) {
    __shared__ st<bf16, 16, 16, true> s_in;
    __shared__ st<bf16, 16, 16, true> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        *(uint16_t*)s_in.idx(s_in.data, {i / 16, i % 16}) = g_in[i];
    }
    __syncthreads();
    rt_bf<16, 16> r;
    warp::load(r, s_in);
    __syncthreads();
    warp::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < 256; i += blockDim.x) {
        g_out[i] = *(uint16_t*)s_out.idx(s_out.data, {i / 16, i % 16});
    }
}

// Buggy: warpgroup::load (128 threads) on st_fl<16, 16> writes OOB past tile!
extern "C" __global__ void tk_hdr_wg_load_oob(const float* g_in, float* g_out) {
    __shared__ st_fl<16, 16> s;
    struct GlHolder { float* raw_ptr; char pad[64]; } holder{const_cast<float*>(g_in), {}};
    const auto& g = *reinterpret_cast<const gl<float, 1, 1, 16, 16>*>(&holder);
    warpgroup::load(s, g, {0, 0, 0, 0});
    __syncthreads();
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 256; i += blockDim.x) {
        g_out[i] = *s.idx(s.data, {i / 16, i % 16});
    }
}
"""
    _, ks_tk = compile_real_cuda_to_ptx(
        tk_src, ["third_party/ThunderKittens/include"], defines=["KITTENS_AMPERE"], std="c++20"
    )
    v_t1, _ = run_roundtrip_check(ks_tk["tk_hdr_fl_16x16_nosw_load"], 256, 4, block_dim=(32, 1, 1))
    v_t2, _ = run_roundtrip_check(ks_tk["tk_hdr_fl_16x16_sw32_load"], 256, 4, block_dim=(32, 1, 1))
    v_t3, _ = run_roundtrip_check(ks_tk["tk_hdr_bf16_16x16_clean"], 256, 2, block_dim=(32, 1, 1))
    v_t4, _ = run_roundtrip_check(ks_tk["tk_hdr_wg_load_oob"], 256, 4, block_dim=(128, 1, 1), smem_bytes=16 * 16 * 4)

    print(f"[TK fl nosw load]      passed={v_t1.passed} mismatches={v_t1.mismatches}/256")
    print(f"[TK fl sw32 load]      passed={v_t2.passed} mismatches={v_t2.mismatches}/256")
    print(f"[TK bf16 ldmatrix]     passed={v_t3.passed} mismatches={v_t3.mismatches}/256 oobs={v_t3.smem_oobs} collisions={v_t3.collisions}")
    print(f"[TK warpgroup OOB]     passed={v_t4.passed} smem_oobs={v_t4.smem_oobs} gmem_oobs={v_t4.gmem_oobs}")

    assert v_t1.mismatches == 192
    assert v_t2.mismatches == 128
    assert v_t3.passed and v_t3.mismatches == 0
    assert v_t4.smem_oobs > 0

    print("\nALL REAL-HEADER PTX DRIVER CHECKS PASSED (ZERO GPU)!")


if __name__ == "__main__":
    run_real_header_validation()
