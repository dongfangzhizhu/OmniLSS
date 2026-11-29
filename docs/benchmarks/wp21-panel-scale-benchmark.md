# WP-2.1 10,000-Group Panel & Bucketed/Penalized JAX GAMLSS Benchmark

[中文版本](wp21-panel-scale-benchmark_cn.md)

## Execution Environment

- **Timestamp (UTC)**: `2026-11-27T12:50:38.330635+00:00`
- **OS / CPU**: `Windows-10-10.0.26300-SP0` | `Intel64 Family 6 Model 151 Stepping 2, GenuineIntel` (`20` logical cores)
- **Python / NumPy / SciPy**: `3.10.19` / `2.2.6` / `1.15.3`
- **JAX**: `0.6.2` (`backend=cpu`, `devices=['cpu:cpu']`, `x64=True`)

## Scenario 1: Fixed-Length Chunked `jax.vmap` (`chunk_size=512`, `n=50`)

| Family | K | n | Chunk | Cold (s) | Warm (s) | Throughput (models/s) | Converged |
|---|---|---|---|---|---|---|---|
| NO | 100 | 50 | 512 | 0.8010 | 0.0318 | **3,146.8** | 100.0% |
| NO | 1,000 | 50 | 512 | 1.4158 | 0.3352 | **2,983.1** | 100.0% |
| NO | 5,000 | 50 | 512 | 2.7179 | 1.7103 | **2,923.5** | 100.0% |
| NO | 10,000 | 50 | 512 | 4.3818 | 3.3493 | **2,985.7** | 100.0% |
| GA | 100 | 50 | 512 | 0.7635 | 0.0422 | **2,367.0** | 100.0% |
| GA | 1,000 | 50 | 512 | 1.1930 | 0.3836 | **2,606.9** | 100.0% |
| GA | 5,000 | 50 | 512 | 2.5394 | 2.0183 | **2,477.3** | 100.0% |
| GA | 10,000 | 50 | 512 | 4.6813 | 4.1020 | **2,437.8** | 100.0% |

## Scenario 2: Heterogeneous-Length Bucketed Compilation (`n_g ~ Uniform(20, 220)`)

| Family | K | Buckets | Kernel Groups | Padding Efficiency | Cold (s) | Warm (s) | Throughput (models/s) | Converged |
|---|---|---|---|---|---|---|---|---|
| NO | 2,000 | `[32, 64, 128, 256]` | 4 | 70.3% | 7.5937 | 0.8665 | **2,308.2** | 100.0% |
| GA | 2,000 | `[32, 64, 128, 256]` | 4 | 70.6% | 5.2199 | 1.1001 | **1,818.0** | 100.0% |

## Scenario 3: Penalized Smooth `pb(t)` + `vmap(jax.lax.scan)` GCV Lambda Path

| Family | Groups K | n | Basis Cols | Grid M | Total Fits | Cold (s) | Warm (s) | Groups/s | Total Fits/s | Converged |
|---|---|---|---|---|---|---|---|---|---|---|
| NO | 100 | 80 | 12 | 6 | 600 | 1.4741 | 0.1309 | **763.9** | **4,583.4** | 100.0% |
| NO | 1,000 | 80 | 12 | 6 | 6,000 | 3.5055 | 1.3244 | **755.0** | **4,530.3** | 100.0% |
