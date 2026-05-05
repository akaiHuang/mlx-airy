# Changelog

## 0.1.1 — 2026-05-05

### Added
- Measured benchmark results in `benchmark_results.md` (M1 Max, MLX
  0.31.1, SciPy 1.16.2). 20 repeats per N, mean reported by
  `python -m mlx_airy.benchmark`, warm-up excluded.

### Performance (M1 Max, vs `scipy.special.airy` over `x in [-15, 15]`)
| N         | scipy (ms) | mlx (ms) | Speedup |
|----------:|-----------:|---------:|--------:|
| 1,000     |      3.30  |   32.07  |   0.1x  |
| 10,000    |     15.76  |   31.65  |   0.5x  |
| 100,000   |    147.69  |   35.55  |   4.2x  |
| 1,000,000 |   1393.08  |  209.09  |   6.7x  |

Crossover ~30k-50k; asymptotic speedup is bandwidth-limited (~6.7x at
N=1M).

### Accuracy (float32, vs SciPy float64 over `x in [-15, 15]`)
- Worst case: ~3e-4 max rel err near zeros of Ai/Ai' (float32 roundoff
  near zero); absolute errors well within float32 precision.

## 0.1.0 — 2026-03-20
- Initial release: GPU-accelerated Airy functions for Apple Silicon.
