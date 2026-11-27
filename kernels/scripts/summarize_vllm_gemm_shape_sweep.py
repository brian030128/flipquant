"""Summarize vllm_gemm_shape_sweep_sm100.py output (JSONL) into markdown tables.

  python kernels/scripts/summarize_vllm_gemm_shape_sweep.py /work/$USER/vllm_fq/sweep-rfc/*.jsonl

Overhead of X against Y = time(X) / time(Y) - 1, computed per round (the two kernels of a round run
seconds apart on the same operands) and then the median over rounds.
"""

import json
import statistics as st
import sys
from collections import defaultdict

PAIRS = [  # (label, kernel, baseline)
    ("ref: tile 50% vs stock", "ref_tile50", "ref_stock"),
    ("ref: tile 0% vs stock", "ref_tile0", "ref_stock"),
    ("vllm: fq 50% vs fq 0%", "vllm_fq50", "vllm_fq0"),
    ("vllm: fq 50% vs fp4_mm", "vllm_fq50", "vllm_nvfp4"),
]


def load(paths):
    t = defaultdict(dict)  # (n, k, m) -> (round, kernel) -> ms
    users = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            t[(r["n"], r["k"], r["m"])][(r["round"], r["kernel"])] = r["ms"]
            users[(r["n"], r["k"])] = r["users"]
    return t, users


def overhead(cell, x, y):
    rounds = sorted({r for r, _ in cell})
    v = [cell[(r, x)] / cell[(r, y)] - 1 for r in rounds if (r, x) in cell and (r, y) in cell]
    return 100 * st.median(v) if v else float("nan")


def tflops(cell, n, k, m, x):
    v = [ms for (_, kern), ms in cell.items() if kern == x]
    return 2 * m * n * k / (st.median(v) * 1e-3) / 1e12


def main():
    t, users = load(sys.argv[1:])
    shapes = sorted({(n, k) for n, k, _ in t}, key=lambda s: s[0] * s[1])
    ms = sorted({m for _, _, m in t})
    print(f"{len(shapes)} shapes x {len(ms)} M = {len(t)} cells\n")

    for label, x, y in PAIRS:
        print(f"### Overhead, {label} (%; negative = faster)\n")
        print("| N x K | " + " | ".join(f"M={m}" for m in ms) + " |")
        print("|---|" + "---|" * len(ms))
        for n, k in shapes:
            row = [f"{overhead(t[(n, k, m)], x, y):+.1f}" if (n, k, m) in t else "" for m in ms]
            print(f"| {n} x {k} | " + " | ".join(row) + " |")
        print("| **median** | " + " | ".join(
            f"**{st.median([overhead(t[(n, k, m)], x, y) for n, k in shapes if (n, k, m) in t]):+.1f}**"
            for m in ms) + " |")
        print("| **max** | " + " | ".join(
            f"{max(overhead(t[(n, k, m)], x, y) for n, k in shapes if (n, k, m) in t):+.1f}"
            for m in ms) + " |")
        for lo, name in ((128, "M >= 128"), (512, "M >= 512")):
            v = [overhead(c, x, y) for (n, k, m), c in t.items() if m >= lo]
            print(f"\n{name}: median {st.median(v):+.2f}%, range {min(v):+.2f}% to {max(v):+.2f}%, "
                  f"{len(v)} cells")
        print()

    print("### Throughput (TFLOP/s, median of rounds)\n")
    cols = ["vllm_nvfp4", "vllm_fq0", "vllm_fq50", "ref_stock", "ref_tile0", "ref_tile50"]
    print("| N x K | M | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for n, k in shapes:
        for m in ms:
            if (n, k, m) in t:
                print(f"| {n} x {k} | {m} | " + " | ".join(
                    f"{tflops(t[(n, k, m)], n, k, m, c):.0f}" for c in cols) + " |")

    print("\n### Shapes\n")
    for n, k in shapes:
        print(f"- {n} x {k}: {', '.join(users[(n, k)])}")


if __name__ == "__main__":
    main()
