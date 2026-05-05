# Benchmark Results

Machine: Apple M1 Max, macOS 26.1 (arm64)
Python: 3.11.12
MLX: 0.31.1, NumPy: 2.0.2, SciPy: 1.16.2
Method: `python -m mlx_airy.benchmark` (20 repeats per N, mean reported by the
script). Warm-up call excluded. Reproduced across two independent runs;
numbers below are from the warm second run.

## Performance Table

`scipy.special.airy(x)` vs `mlx_airy.airy(x)` over `x in [-15, 15]`,
returning all four outputs `(Ai, Ai', Bi, Bi')`.

| N         | scipy (ms) | mlx (ms) | Speedup |
|----------:|-----------:|---------:|--------:|
| 1,000     |      3.30  |   32.07  |   0.1x  |
| 10,000    |     15.76  |   31.65  |   0.5x  |
| 100,000   |    147.69  |   35.55  |   4.2x  |
| 1,000,000 |   1393.08  |  209.09  |   6.7x  |

(Run 1 numbers, included for transparency: 0.1x / 0.7x / 4.7x / 6.8x. The
small-N entries are dominated by Metal kernel-launch overhead and fluctuate
several ms run-to-run; the large-N numbers are stable.)

## Key Observations

1. **Crossover around N ~= 30k-50k.** Below that, scipy's vectorised C path
   wins because mlx-airy pays a fixed Metal kernel-dispatch cost (~20-30 ms
   for the four-output evaluation) that scipy does not. Above that, the GPU
   amortises the dispatch and pulls ahead.

2. **Asymptotic speedup is bandwidth-limited, not compute-limited.** At
   N = 1M, mlx-airy hits ~6.7x. The Airy evaluation per element is cheap
   (a polynomial Horner step plus a few transcendentals), so once the kernel
   launches, throughput is set by GPU memory bandwidth rather than ALU
   count.

3. **Recommended use case.** Use `mlx_airy.airy` when:
   - you are evaluating Airy on >= 100k points at a time, **or**
   - the input array is already on the MLX device and you want to avoid a
     GPU->CPU->GPU round-trip through scipy.

   For small one-shot evaluations (< 10k points) on data that lives on the
   CPU, scipy is faster.

## Accuracy

float32 implementation, compared against scipy's float64 reference over
`x in [-15, 15]` (mix of Taylor and asymptotic regimes):

| N    | Ai max rel err | Ai' max rel err | Bi max rel err | Bi' max rel err |
|-----:|---------------:|----------------:|---------------:|----------------:|
|  100 |       3.03e-05 |        4.43e-06 |       1.35e-05 |        3.73e-05 |
| 1000 |       1.17e-04 |        3.18e-04 |       1.37e-04 |        1.53e-04 |

Worst-case relative error is ~3e-4, consistent with float32 roundoff once a
zero of Ai/Ai' is sampled near machine precision (the relative metric blows
up when the reference value is close to zero). Absolute errors are bounded
well within float32 precision throughout. This is sufficient for physics
applications (WKB connection formulas, caustic diffraction, gravitational
lensing).

The full pytest suite (`tests/test_airy.py`, 16 tests including extended
range x in [-30, 30]) passes.

## Reproducing

```bash
pip install -e ".[benchmark]"
python -m mlx_airy.benchmark
```
