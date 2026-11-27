"""GEMM shape sweep on SM100 for the vLLM MixFP4 RFC (docs/vllm_rfc_mixfp4.md).

Runs the same pre-quantized operands through
  vllm_nvfp4   vLLM's cutlass_scaled_fp4_mm (stock NVFP4)
  vllm_fq0     the proposed cutlass_scaled_flipquant_mm, all tiles E2M1
  vllm_fq50    the same, half of the 256x64 tiles E0M3
  ref_stock    this repository's stock NVFP4 kernel (fq_sm100_stock_gemm)
  ref_tile0    this repository's per-tile kernel, all tiles E2M1
  ref_tile50   the same, half of the tiles E0M3
over the fused projection shapes (qkv, o, gate_up, down) of models from 1B to 405B and a range
of M. Each cell is timed with triton's do_bench_cudagraph (median of its 10 graph replays), in
ROUNDS rounds with the kernel order rotated. One JSON line per (shape, M, round, kernel).

Needs the vLLM branch flipquant-sm100-gemm built and importable, and
FLIPQUANT_SM100_LINEAR_LIB pointing at libflipquant_sm100_linear.so.
"""

import argparse
import ctypes
import json
import os
import time

import torch
from vllm import _custom_ops as ops
from vllm.triton_utils import triton

# model -> fused (N, K): qkv_proj, o_proj, gate_up_proj, down_proj
MODEL_SHAPES = {
    "Llama-3.2-1B": [(3072, 2048), (2048, 2048), (16384, 2048), (2048, 8192)],
    "Qwen3-1.7B": [(4096, 2048), (2048, 2048), (12288, 2048), (2048, 6144)],
    "Qwen2.5-7B": [(4608, 3584), (3584, 3584), (37888, 3584), (3584, 18944)],
    "Llama-3.1-8B": [(6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)],
    "Qwen3-8B": [(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)],
    "Phi-4": [(7680, 5120), (5120, 5120), (35840, 5120), (5120, 17920)],
    "Llama-3.3-70B": [(10240, 8192), (8192, 8192), (57344, 8192), (8192, 28672)],
    "Mistral-Large-2407": [(14336, 12288), (12288, 12288), (57344, 12288), (12288, 28672)],
    "Llama-3.1-405B": [(18432, 16384), (16384, 16384), (106496, 16384), (16384, 53248)],
}
ROLES = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
KERNELS = ["vllm_nvfp4", "vllm_fq0", "vllm_fq50", "ref_stock", "ref_tile0", "ref_tile50"]


def unique_shapes():
    seen = {}
    for model, shapes in MODEL_SHAPES.items():
        for role, nk in zip(ROLES, shapes):
            seen.setdefault(nk, []).append(f"{model} {role}")
    return sorted(seen.items(), key=lambda kv: kv[0][0] * kv[0][1])


def tile_map(n, k, frac):
    rows, words = (n + 255) // 256, ((k + 63) // 64 + 31) // 32
    bits = torch.rand(rows, words, 32, device="cuda") < frac
    packed = (bits.long() << torch.arange(32, device="cuda")).sum(-1)
    return torch.where(packed >= 1 << 31, packed - (1 << 32), packed).to(torch.int32)


def load_ref():
    lib = ctypes.CDLL(os.environ["FLIPQUANT_SM100_LINEAR_LIB"])
    P, I, F, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
    for v in ("stock", "tile"):
        g = getattr(lib, f"fq_sm100_{v}_gemm")
        g.argtypes = [P, P, P, P, P, P, F, P, P, I, I, I, P, Z, P]
        g.restype = I
        w = getattr(lib, f"fq_sm100_{v}_workspace_size")
        w.argtypes = [I, I, I]
        w.restype = Z
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ms", type=int, nargs="+", default=[16, 128, 512, 2048, 8192, 16384])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rep", type=int, default=150, help="ms of kernel time per graph replay")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    lib = load_ref()
    torch.manual_seed(0)
    shapes = unique_shapes()[args.shard :: args.shards]
    print(f"{len(shapes)} shapes, M={args.ms}, rounds={args.rounds}", flush=True)
    dt = torch.bfloat16
    with open(args.out, "a") as out:
        for (n, k), users in shapes:
            b = torch.randn(n, k, device="cuda", dtype=dt)
            b_gs = 2688.0 / b.abs().max().float()
            b4, bsf = ops.scaled_fp4_quant(b, b_gs)
            del b
            maps = {0: tile_map(n, k, 0.0), 50: tile_map(n, k, 0.5)}
            for m in args.ms:
                a = torch.randn(m, k, device="cuda", dtype=dt)
                a_gs = 2688.0 / a.abs().max().float()
                a4, asf = ops.scaled_fp4_quant(a, a_gs)
                del a
                alpha = (1.0 / (a_gs * b_gs)).reshape(1)
                scale = float(alpha.item())
                d = torch.empty(m, n, device="cuda", dtype=dt)

                def ref(variant, mp):
                    fn = getattr(lib, f"fq_sm100_{variant}_gemm")
                    ws = getattr(lib, f"fq_sm100_{variant}_workspace_size")(m, n, k)
                    wbuf = torch.empty(max(ws, 1), dtype=torch.uint8, device="cuda")

                    def run():
                        rc = fn(a4.data_ptr(), asf.data_ptr(), b4.data_ptr(), bsf.data_ptr(),
                                mp.data_ptr(), None, scale, None, d.data_ptr(), m, n, k,
                                wbuf.data_ptr(), ws, torch.cuda.current_stream().cuda_stream)
                        assert rc == 0, rc

                    return run

                runs = {
                    "vllm_nvfp4": lambda: ops.cutlass_scaled_fp4_mm(a4, b4, asf, bsf, alpha, dt),
                    "vllm_fq0": lambda: ops.cutlass_scaled_flipquant_mm(
                        a4, b4, asf, bsf, maps[0], alpha, dt),
                    "vllm_fq50": lambda: ops.cutlass_scaled_flipquant_mm(
                        a4, b4, asf, bsf, maps[50], alpha, dt),
                    "ref_stock": ref("stock", maps[0]),
                    "ref_tile0": ref("tile", maps[0]),
                    "ref_tile50": ref("tile", maps[50]),
                }
                t0 = time.time()
                med = {}
                for r in range(args.rounds):
                    order = KERNELS[r % len(KERNELS):] + KERNELS[: r % len(KERNELS)]
                    for name in order:
                        ms_ = triton.testing.do_bench_cudagraph(
                            runs[name], rep=args.rep, return_mode="median")
                        med.setdefault(name, []).append(ms_)
                        out.write(json.dumps({"n": n, "k": k, "m": m, "round": r, "kernel": name,
                                              "ms": ms_, "users": users}) + "\n")
                    out.flush()
                tf = {x: 2 * m * n * k / (sorted(v)[len(v) // 2] * 1e-3) / 1e12
                      for x, v in med.items()}
                print(f"N={n:>6} K={k:>6} M={m:>6} | " + " ".join(
                    f"{x}={tf[x]:.0f}" for x in KERNELS) + f" | {time.time() - t0:.0f}s",
                    flush=True)
                del a4, asf, d
            del b4, bsf, maps
            torch.cuda.empty_cache()
    print("=== sweep done", flush=True)


if __name__ == "__main__":
    main()
