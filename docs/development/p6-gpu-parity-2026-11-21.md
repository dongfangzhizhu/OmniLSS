# P6-2 GPU/CPU Parity & Cold/Warm Kernel Benchmark

- backend: `cpu` (active device: `TFRT_CPU_0`, gpu_available=False)
- jax: `0.6.2` (x64=True), python: `3.10.16`
- admitted families checked: 22 (cpu_all_finite=True, gpu_parity_ok=None, worst_diff=None)
- bessel_native (256 rows): native warm=2.388ms (cold=754.386ms) vs callback warm=0.3401ms (speedup=0.142x, diff=4.40e-14)

## RS_JAX Cold vs Warm Benchmark (n=1000)

| family | cold_ms | warm_ms | rs_jax vs RS dev_rel | converged |
|---|---|---|---|---|
| GA | 688.216 | 7.167 | 5.24e-15 | True |
| NO | 1037.44 | 6.84 | 0.00e+00 | True |
| PO | 339.028 | 3.55 | 1.30e-16 | True |
