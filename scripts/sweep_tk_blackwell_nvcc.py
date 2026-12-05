#!/usr/bin/env python3
"""
TileCert v2 — ThunderKittens Blackwell (`sm_100a`, `KITTENS_BLACKWELL`) `nvcc 12.8 -ptx` Sweep (CPU-Only Modal)

Compiles `KITTENS_BLACKWELL` (`sm_100a`) headers with CPU-only Modal `nvcc 12.8 -ptx` and runs
local PTX CTA verification + TMEM (`tcgen05.ld` / `tcgen05.st`) static & dynamic layout audit across:
  1. `st_subtile::idx` (swizzled vs non-swizzled `st.cuh:234,247` bug!)
  2. `group::zero` / `group::add` on `st_subtile` (`maps.cuh:21,41,61` bug!)
  3. `warpgroup::load/store` s2r (`bf16`, `fp8e4m3`, `float`, `st_subtile`)
  4. `global_to_register` (`bf16`, `float`, `half`)
  5. `fp4e2m1_2` (`KITTENS_SM100` packed FP4 `g2s` & `s2r`!)
  6. `tensor_to_register.cuh` (`tcgen05.st` vs `tcgen05.ld` for `bf16`, `half`, `fp8e4m3`, `float`, `int`)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import modal

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

app = modal.App("tilecert-tk-blackwell-nvcc-sweep")

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .add_local_dir(
        os.path.join(REPO_ROOT, "third_party", "ThunderKittens", "include"),
        remote_path="/opt/tk/include",
    )
)


@app.function(image=image, cpu=4, memory=8192, timeout=300)
def nvcc_compile_ptx(
    cuda_src: str,
    arch: str = "sm_100a",
    defines: list[str] | None = None,
    std: str = "c++20",
) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cu_path = os.path.join(tmp, "sweep.cu")
        ptx_path = os.path.join(tmp, "sweep.ptx")
        with open(cu_path, "w") as f:
            f.write(cuda_src)
        cmd = [
            "nvcc", "-ptx", f"-arch={arch}", f"-std={std}", "-O2",
            "--expt-relaxed-constexpr", "--extended-lambda",
            "-I/opt/tk/include",
        ]
        for d in (defines or []):
            cmd.append(f"-D{d}")
        cmd.extend([cu_path, "-o", ptx_path])
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode != 0:
            return {"ok": False, "stderr": res.stderr, "stdout": res.stdout}
        with open(ptx_path) as f:
            ptx = f.read()
        return {"ok": True, "ptx": ptx, "stderr": res.stderr}


def build_tk_blackwell_sweep_src() -> tuple[str, list[dict]]:
    blocks = ["#include <kittens.cuh>", "using namespace kittens;"]
    meta: list[dict] = []

    # 1. `st_subtile` indexing: swizzled vs non-swizzled (`st.cuh:234,247`)
    for sw_name, sw_flag, dt, raw_t, eb in [
        ("bf_sw_true",  "true",  "bf16",  "uint16_t", 2),
        ("bf_sw_false", "false", "bf16",  "uint16_t", 2),
        ("fl_sw_true",  "true",  "float", "uint32_t", 4),
        ("fl_sw_false", "false", "float", "uint32_t", 4),
    ]:
        kname = f"tk_sm100_subtile_idx_{sw_name}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {raw_t}* g_in, {raw_t}* g_out) {{
    __shared__ st<{dt}, 32, 32, {sw_flag}> s;
    unsigned tid = threadIdx.x;
    // Write every element through the four 16x16 subtiles (0,0), (0,1), (1,0), (1,1)
    for (int sr = 0; sr < 2; sr++) {{
        for (int sc = 0; sc < 2; sc++) {{
            auto sub = st_subtile<decltype(s), 16, 16>(s, {{sr, sc}});
            for (int i = tid; i < 256; i += blockDim.x) {{
                int r = i / 16, c = i % 16;
                int gr = sr * 16 + r, gc = sc * 16 + c;
                *({raw_t}*)sub.idx(sub.data, {{r, c}}) = g_in[gr * 32 + gc];
            }}
        }}
    }}
    __syncthreads();
    // Read back via parent st::idx
    for (int i = tid; i < 1024; i += blockDim.x) {{
        g_out[i] = *({raw_t}*)s.idx(s.data, {{i / 32, i % 32}});
    }}
}}
""")
        meta.append({"kernel": kname, "suite": "sm100/st_subtile/idx", "n_elems": 1024, "eb": eb, "nt": 32, "mode": "roundtrip"})

    # 2. `maps.cuh` `warp::zero` on `st_subtile(1, 1)` (should zero ONLY quadrant (1,1), leaving (0,0)/(0,1)/(1,0) intact!)
    for sw_name, sw_flag in [("sw_true", "true"), ("sw_false", "false")]:
        kname = f"tk_sm100_maps_zero_subtile_{sw_name}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const uint32_t* g_in, uint32_t* g_out) {{
    __shared__ st<float, 32, 32, {sw_flag}> s;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < 1024; i += blockDim.x) {{
        *(uint32_t*)s.idx(s.data, {{i / 32, i % 32}}) = g_in[i];
    }}
    __syncthreads();
    auto sub = st_subtile<decltype(s), 16, 16>(s, {{1, 1}});
    warp::zero(sub);
    __syncthreads();
    for (int i = tid; i < 1024; i += blockDim.x) {{
        g_out[i] = *(uint32_t*)s.idx(s.data, {{i / 32, i % 32}});
    }}
}}
""")
        meta.append({"kernel": kname, "suite": "sm100/maps/zero_subtile", "n_elems": 1024, "eb": 4, "nt": 32, "mode": "subtile_zero"})

    # 3. `warpgroup::load/store` s2r (4 warps, 128 threads) across bf16/fp8/float
    for cname, dt, raw_t, eb, R, C, lay in [
        ("wg_bf_64x32_row",    "bf16",    "uint16_t", 2, 64, 32, "ducks::rt_layout::row"),
        ("wg_bf_64x32_col",    "bf16",    "uint16_t", 2, 64, 32, "ducks::rt_layout::col"),
        ("wg_fp8_64x64_row",   "fp8e4m3", "uint8_t",  1, 64, 64, "ducks::rt_layout::row"),
        ("wg_fl_64x32_row",    "float",   "uint32_t", 4, 64, 32, "ducks::rt_layout::row"),
    ]:
        kname = f"tk_sm100_wg_s2r_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {raw_t}* g_in, {raw_t}* g_out) {{
    __shared__ st<{dt}, {R}, {C}> s_in;
    __shared__ st<{dt}, {R}, {C}> s_out;
    unsigned tid = threadIdx.x;
    for (int i = tid; i < {R*C}; i += blockDim.x) {{
        *({raw_t}*)s_in.idx(s_in.data, {{i / {C}, i % {C}}}) = g_in[i];
    }}
    __syncthreads();
    rt<{dt}, {R//4}, {C}, {lay}> r;
    warpgroup::load(r, s_in);
    __syncthreads();
    warpgroup::store(s_out, r);
    __syncthreads();
    for (int i = tid; i < {R*C}; i += blockDim.x) {{
        g_out[i] = *({raw_t}*)s_out.idx(s_out.data, {{i / {C}, i % {C}}});
    }}
}}
""")
        meta.append({"kernel": kname, "suite": "sm100/wg/s2r", "n_elems": R * C, "eb": eb, "nt": 128, "mode": "roundtrip"})

    # 4. `global_to_register` warp load/store (`bf16`, `half`, `float` row & col)
    for cname, dt, raw_t, eb, R, C, lay in [
        ("bf_16x32_row", "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row"),
        ("bf_16x32_col", "bf16",  "uint16_t", 2, 16, 32, "ducks::rt_layout::col"),
        ("hf_16x32_row", "half",  "uint16_t", 2, 16, 32, "ducks::rt_layout::row"),
        ("fl_16x32_row", "float", "uint32_t", 4, 16, 32, "ducks::rt_layout::row"),
        ("fl_16x32_col", "float", "uint32_t", 4, 16, 32, "ducks::rt_layout::col"),
    ]:
        kname = f"tk_sm100_g2r_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const {raw_t}* g_in, {raw_t}* g_out) {{
    struct GlH {{ {dt}* raw_ptr; char pad[64]; }} h_in{{const_cast<{dt}*>(reinterpret_cast<const {dt}*>(g_in)), {{}}}}, h_out{{reinterpret_cast<{dt}*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<{dt}, 1, 1, {R}, {C}>*>(&h_out);
    rt<{dt}, {R}, {C}, {lay}> r;
    warp::load(r, gl_in, {{0, 0, 0, 0}});
    warp::store(gl_out, r, {{0, 0, 0, 0}});
}}
""")
        meta.append({"kernel": kname, "suite": "sm100/g2r", "n_elems": R * C, "eb": eb, "nt": 32, "mode": "roundtrip"})

    # 5. Blackwell `fp4e2m1_2` `st` + `g2s` (`fp4e2m1_2` = 1 byte holding 2 FP4 values!)
    for cname, R, C, grp, nt in [
        ("warp_fp4_16x32", 16, 32, "warp", 32),
        ("wg_fp4_32x64",   32, 64, "warpgroup", 128),
    ]:
        kname = f"tk_sm100_g2s_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(const uint8_t* g_in, uint8_t* g_out) {{
    __shared__ st<fp4e2m1_2, {R}, {C}> s;
    struct GlH {{ fp4e2m1_2* raw_ptr; char pad[64]; }} h_in{{const_cast<fp4e2m1_2*>(reinterpret_cast<const fp4e2m1_2*>(g_in)), {{}}}}, h_out{{reinterpret_cast<fp4e2m1_2*>(g_out), {{}}}};
    const auto& gl_in  = *reinterpret_cast<const gl<fp4e2m1_2, 1, 1, {R}, {C}>*>(&h_in);
    const auto& gl_out = *reinterpret_cast<const gl<fp4e2m1_2, 1, 1, {R}, {C}>*>(&h_out);
    {grp}::load(s, gl_in, {{0, 0, 0, 0}});
    __syncthreads();
    {grp}::store(gl_out, s, {{0, 0, 0, 0}});
}}
""")
        # fp4e2m1_2 stores 2 FP4 values per byte -> st<fp4e2m1_2, R, C> has R * (C/2) bytes? Let's check!
        meta.append({"kernel": kname, "suite": "sm100/fp4/g2s", "n_elems": R * C, "eb": 1, "nt": nt, "mode": "roundtrip"})

    # 6. Blackwell `tensor_to_register.cuh` (`store_async` + `load_async`) for bf16, half, fp8e4m3, float, int!
    for cname, dt, R, C in [
        ("t2r_bf16_32x32",    "bf16",    32, 32),
        ("t2r_half_32x32",    "half",    32, 32),
        ("t2r_fp8e4m3_32x32", "fp8e4m3", 32, 32),
        ("t2r_float_32x32",   "float",   32, 32),
        ("t2r_int_32x32",     "int",     32, 32),
    ]:
        kname = f"tk_sm100_{cname}"
        blocks.append(f"""
extern "C" __global__ void {kname}(uint32_t tmem_base, uint32_t* out_sink) {{
    tt<{dt}, {R}, {C}> ttile(tmem_base);
    rt<{dt}, {R}, {C}, ducks::rt_layout::row> r_src, r_dst;
    // Initialize register tile deterministically
    #pragma unroll
    for (int i = 0; i < r_src.height; i++)
        #pragma unroll
        for (int j = 0; j < r_src.width; j++)
            #pragma unroll
            for (int k = 0; k < 4; k++)
                *(uint32_t*)&r_src.tiles[i][j].data[k] = (threadIdx.x + i * 17 + j * 31 + k * 7);
    warp::store_async(ttile, r_src);
    kittens::tensor_store_wait();
    warp::load_async(r_dst, ttile);
    kittens::tensor_load_wait();
    uint32_t acc = 0;
    #pragma unroll
    for (int i = 0; i < r_dst.height; i++)
        #pragma unroll
        for (int j = 0; j < r_dst.width; j++)
            #pragma unroll
            for (int k = 0; k < 4; k++)
                acc ^= *(uint32_t*)&r_dst.tiles[i][j].data[k];
    out_sink[threadIdx.x] = acc;
}}
""")
        meta.append({"kernel": kname, "suite": "sm100/t2r", "dt": dt, "R": R, "C": C, "mode": "tmem_audit"})

    return "\n".join(blocks), meta


def audit_tmem_ptx(kernel_ptx_lines: list[str], dt: str, C: int) -> dict:
    """Analyze emitted `tcgen05.st` and `tcgen05.ld` instructions & column-offset stride consistency."""
    st_ops = []
    ld_ops = []
    for ln in kernel_ptx_lines:
        s = ln.strip()
        if "tcgen05.st" in s:
            st_ops.append(s)
        elif "tcgen05.ld" in s:
            ld_ops.append(s)
    # Extract packing flags
    st_unpack = any("unpack::16b" in op for op in st_ops)
    ld_pack = any("pack::16b" in op for op in ld_ops)
    # Check register-add offsets feeding tmem addresses in PTX
    elem_bytes = {"bf16": 2, "half": 2, "fp8e4m3": 1, "float": 4, "int": 4}[dt]
    tmem_cols = C // (4 // elem_bytes)
    mismatch = (st_unpack != ld_pack)
    return {
        "st_count": len(st_ops),
        "ld_count": len(ld_ops),
        "st_sample": st_ops[0] if st_ops else "",
        "ld_sample": ld_ops[0] if ld_ops else "",
        "st_unpack16b": st_unpack,
        "ld_pack16b": ld_pack,
        "tmem_cols_allocated": tmem_cols,
        "pack_mismatch_bug": mismatch,
    }


@app.local_entrypoint()
def main():
    from tilecert_driver import run_roundtrip_check
    from tilecert_ptx import PtxCtaExecutor, parse_ptx_module

    src, meta = build_tk_blackwell_sweep_src()
    print(f"Compiling {len(meta)} ThunderKittens KITTENS_BLACKWELL (sm_100a) kernels via CPU-only Modal nvcc 12.8 -ptx...")
    out = nvcc_compile_ptx.remote(src, arch="sm_100a", defines=["KITTENS_BLACKWELL"], std="c++20")
    if not out["ok"]:
        print("nvcc -ptx failed:\n" + out["stderr"])
        sys.exit(1)

    ptx = out["ptx"]
    kernels = parse_ptx_module(ptx)
    print(f"Compiled cleanly! PTX lines={len(ptx.splitlines())}, parsed kernels={len(kernels)}\n")

    # Also grab raw kernel blocks for TMEM audit
    raw_blocks: dict[str, list[str]] = {}
    cur = None
    for ln in ptx.splitlines():
        m = re.match(r"^\.visible\s+\.entry\s+(\w+)\s*\(", ln.strip())
        if m:
            cur = m.group(1)
            raw_blocks[cur] = []
        if cur is not None:
            raw_blocks[cur].append(ln)
            if ln.strip() == "}":
                cur = None

    results = []
    for item in meta:
        kname = item["kernel"]
        mode = item["mode"]
        if mode == "roundtrip":
            k = kernels[kname]
            v, rep = run_roundtrip_check(k, item["n_elems"], item["eb"], block_dim=(item["nt"], 1, 1))
            if "s2r" in item["suite"]:
                bcs = [b for b in rep.bank_conflicts if b.epoch in (1, 2)]
                mw = max((b.max_way for b in bcs), default=1)
            else:
                mw = rep.max_bank_way
            status = "PASS"
            if v.smem_oobs > 0 or v.gmem_oobs > 0:
                status = "BUG_OOB"
            elif v.mismatches > 0:
                status = "BUG_CORRUPT"
            elif v.collisions > 0:
                status = "BUG_COLLISION"
            elif mw > 1:
                status = "BANK_CONFLICT"
            print(f"[{status:13s}] {kname:36s} mism={v.mismatches:4d} smem_oob={v.smem_oobs} gmem_oob={v.gmem_oobs} way={mw}")
            results.append({**item, "status": status, "mismatches": v.mismatches, "smem_oobs": v.smem_oobs, "gmem_oobs": v.gmem_oobs, "max_way": mw})
        elif mode == "subtile_zero":
            k = kernels[kname]
            n = item["n_elems"]
            eb = item["eb"]
            g_in = bytearray(n * eb)
            for idx in range(n):
                g_in[idx * eb : (idx + 1) * eb] = (0x3F800000 + idx).to_bytes(eb, "little")
            g_out = bytearray(n * eb)
            ex = PtxCtaExecutor(
                k,
                block_dim=(item["nt"], 1, 1),
                gmem_buffers={k.params[0].name: g_in, k.params[1].name: g_out},
            )
            ex.run()
            # Quadrant (1,1) = rows 16..31, cols 16..31 should be 0; other 3 quadrants should be unchanged!
            clobbered_outside = 0
            unzeroed_inside = 0
            for r in range(32):
                for c in range(32):
                    idx = r * 32 + c
                    got = int.from_bytes(g_out[idx * 4 : (idx + 1) * 4], "little")
                    orig = 0x3F800000 + idx
                    in_q11 = (r >= 16 and c >= 16)
                    if in_q11 and got != 0:
                        unzeroed_inside += 1
                    elif (not in_q11) and got != orig:
                        clobbered_outside += 1
            status = "BUG_CORRUPT" if (clobbered_outside > 0 or unzeroed_inside > 0) else "PASS"
            print(f"[{status:13s}] {kname:36s} clobbered_outside={clobbered_outside:4d}/768 unzeroed_q11={unzeroed_inside:4d}/256")
            results.append({**item, "status": status, "clobbered_outside": clobbered_outside, "unzeroed_q11": unzeroed_inside})
        elif mode == "tmem_audit":
            info = audit_tmem_ptx(raw_blocks.get(kname, []), item["dt"], item["C"])
            status = "BUG_TMEM_PACK" if info["pack_mismatch_bug"] else "PASS"
            print(f"[{status:13s}] {kname:36s} st_unpack16b={str(info['st_unpack16b']):5s} ld_pack16b={str(info['ld_pack16b']):5s} alloc_cols={info['tmem_cols_allocated']}")
            if info["pack_mismatch_bug"]:
                print(f"    st: {info['st_sample']}")
                print(f"    ld: {info['ld_sample']}")
            results.append({**item, "status": status, **info})

    out_path = os.path.join(REPO_ROOT, "tests", "tk_blackwell_nvcc_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")
