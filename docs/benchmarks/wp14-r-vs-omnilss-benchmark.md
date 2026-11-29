# WP-1.4 Benchmark Report: Live R `gamlss` vs OmniLSS (CPU & JAX `vmap`)

[中文版本](wp14-r-vs-omnilss-benchmark_cn.md)

> All measurements below are direct wall-clock timings collected under float64 precision on the machine recorded below. CPU measurements are not extrapolated to GPU.

## Environment & Hardware

- **Platform**: `Windows-10-10.0.26300-SP0`
- **CPU**: `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (20 logical cores)
- **Python / NumPy / SciPy / JAX**: `3.10.19` / `2.2.6` / `1.15.3` / `0.6.2` (`backend=cpu`, `devices=['TFRT_CPU_0']`)
- **R Reference**: `R version 4.6.0 (2026-04-24 ucrt) | gamlss 5.5.0`

## Track A: Single-Model Fitting (`y ~ x1 + x2`)

| Family | n | R Median (s) | OmniLSS RS Warm (s) | RS_JAX Cold (s) | RS_JAX Warm (s) | RS |dDev| vs R | JAX |dDev| vs R | RS Speedup vs R | JAX Warm Speedup vs R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO` | 1000 | 0.0200 | 0.0295 | 0.9281 | 0.0143 | 4.73e-05 | 4.73e-05 | 0.68x | 1.40x |
| `NO` | 5000 | 0.0100 | 0.0646 | 1.1182 | 0.0134 | 1.92e-05 | 1.92e-05 | 0.15x | 0.74x |
| `NO` | 20000 | 0.0900 | 0.0394 | 0.3581 | 0.0141 | 4.72e-05 | 4.72e-05 | 2.28x | 6.37x |
| `GA` | 1000 | 0.0200 | 0.1514 | 0.4198 | 0.0074 | 4.31e-06 | 4.31e-06 | 0.13x | 2.69x |
| `GA` | 5000 | 0.0600 | 0.1830 | 0.4508 | 0.0129 | 5.22e-06 | 5.22e-06 | 0.33x | 4.66x |
| `GA` | 20000 | 0.2500 | 0.3030 | 0.4686 | 0.0360 | 1.39e-05 | 1.39e-05 | 0.83x | 6.93x |
| `PO` | 1000 | 0.0000 | 0.0215 | 0.2195 | 0.0069 | 1.01e-05 | 1.01e-05 | 0.00x | 0.00x |
| `PO` | 5000 | 0.0300 | 0.0339 | 0.2690 | 0.0197 | 3.36e-06 | 3.36e-06 | 0.89x | 1.52x |
| `PO` | 20000 | 0.0900 | 0.0939 | 0.2981 | 0.0698 | 3.25e-05 | 3.25e-05 | 0.96x | 1.29x |
| `WEI` | 1000 | 0.0200 | 0.1010 | 0.2893 | 0.0056 | 3.66e-05 | 4.16e-05 | 0.20x | 3.57x |
| `WEI` | 5000 | 0.0900 | 0.1347 | 0.3584 | 0.0141 | 2.69e-05 | 2.66e-05 | 0.67x | 6.40x |
| `WEI` | 20000 | 0.4400 | 0.2176 | 0.3567 | 0.0245 | 1.67e-05 | 1.64e-05 | 2.02x | 17.93x |
| `TF` | 1000 | 0.0800 | 2.4525 | 0.6803 | 0.0173 | 2.16e-04 | 1.05e+00 | 0.03x | 4.61x |
| `TF` | 5000 | 0.2200 | 1.9368 | 0.6918 | 0.0629 | 4.54e-05 | 9.88e-02 | 0.11x | 3.50x |
| `TF` | 20000 | 1.4500 | 3.4750 | 0.8097 | 0.1476 | 1.38e-04 | 5.45e+00 | 0.42x | 9.82x |

## Track B: Panel Batch Throughput (`batch_jax_rs_fit` `jax.vmap` vs R `for`-loop)

| Family | K Models | panel_n | R Loop Total (s) | R Models/s | JAX `vmap` Cold (s) | JAX `vmap` Warm (s) | JAX Models/s | Mean |dDev| vs R | Warm Speedup vs R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NO` | 100 | 100 | 0.2800 | 357.1 | 0.9320 | 0.0554 | 1803.8 | 2.48e-05 | 5.0x |
| `NO` | 500 | 100 | 1.2600 | 396.8 | 1.0353 | 0.2472 | 2022.3 | 2.39e-05 | 5.1x |
| `NO` | 1000 | 100 | 2.5200 | 396.8 | 1.4620 | 0.5100 | 1960.9 | 2.46e-05 | 4.9x |
| `GA` | 100 | 100 | 0.3800 | 263.2 | 0.6866 | 0.0667 | 1500.0 | 2.34e-05 | 5.7x |
| `GA` | 500 | 100 | 1.8400 | 271.7 | 0.9321 | 0.2745 | 1821.7 | 2.49e-05 | 6.7x |
| `GA` | 1000 | 100 | 3.6300 | 275.5 | 1.1095 | 0.5441 | 1837.8 | 2.47e-05 | 6.7x |
