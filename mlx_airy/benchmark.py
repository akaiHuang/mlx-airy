"""
Benchmark mlx-airy against scipy.special.airy.

Usage:
    python -m mlx_airy.benchmark

Author: Sheng-Kai Huang, 2026
"""

import time
import numpy as np
import mlx.core as mx

from scipy.special import airy as scipy_airy
from mlx_airy import airy as mlx_airy


def benchmark_accuracy(sizes=(100, 1000)):
    """Compare numerical accuracy against scipy."""
    print("=" * 65)
    print("ACCURACY BENCHMARK: mlx-airy vs scipy.special.airy")
    print("=" * 65)

    for n in sizes:
        # Test range: mix of Taylor and asymptotic regions
        x_np = np.linspace(-15.0, 15.0, n).astype(np.float32)
        x_mx = mx.array(x_np)

        # scipy (float64 reference)
        ref_ai, ref_aip, ref_bi, ref_bip = scipy_airy(x_np.astype(np.float64))

        # mlx
        ai, aip, bi, bip = mlx_airy(x_mx)
        mx.eval(ai, aip, bi, bip)

        ai_np = np.array(ai)
        aip_np = np.array(aip)
        bi_np = np.array(bi)
        bip_np = np.array(bip)

        # Relative error (avoid division by zero)
        def rel_err(a, b):
            mask = np.abs(b) > 1e-30
            if mask.sum() == 0:
                return 0.0
            return np.max(np.abs((a[mask] - b[mask].astype(np.float32)) / b[mask]))

        print(f"\n  N = {n}, x in [-15, 15]")
        print(f"    Ai  max rel error: {rel_err(ai_np, ref_ai):.3e}")
        print(f"    Ai' max rel error: {rel_err(aip_np, ref_aip):.3e}")
        print(f"    Bi  max rel error: {rel_err(bi_np, ref_bi):.3e}")
        print(f"    Bi' max rel error: {rel_err(bip_np, ref_bip):.3e}")


def benchmark_speed(sizes=(1_000, 10_000, 100_000, 1_000_000), n_repeats=20):
    """Compare execution speed against scipy."""
    print("\n" + "=" * 65)
    print("SPEED BENCHMARK: mlx-airy vs scipy.special.airy")
    print("=" * 65)
    print(f"{'N':>10}  {'scipy (ms)':>12}  {'mlx (ms)':>12}  {'speedup':>8}")
    print("-" * 50)

    for n in sizes:
        x_np = np.linspace(-15.0, 15.0, n).astype(np.float64)
        x_mx = mx.array(x_np.astype(np.float32))

        # Warmup mlx
        _ = mlx_airy(x_mx)
        mx.eval(_[0])

        # Time scipy
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            scipy_airy(x_np)
        t_scipy = (time.perf_counter() - t0) / n_repeats * 1000

        # Time mlx
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            out = mlx_airy(x_mx)
            mx.eval(out[0], out[1], out[2], out[3])
        t_mlx = (time.perf_counter() - t0) / n_repeats * 1000

        speedup = t_scipy / t_mlx if t_mlx > 0 else float("inf")
        print(f"{n:>10}  {t_scipy:>12.3f}  {t_mlx:>12.3f}  {speedup:>7.1f}x")


def main():
    benchmark_accuracy()
    benchmark_speed()


if __name__ == "__main__":
    main()
