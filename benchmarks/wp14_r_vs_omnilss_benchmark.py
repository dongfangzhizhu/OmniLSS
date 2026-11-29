# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-1.4 Standardized Benchmark: R gamlss vs OmniLSS (RS, RS_JAX, and vmap Batch).

Track A — Single-Model Parity & Performance
------------------------------------------
Compares native R ``gamlss::gamlss()`` against OmniLSS NumPy ``method="RS"``
and JAX-compiled ``method="RS_JAX"`` across multiple sample sizes ``n`` and
canonical families (``NO``, ``GA``, ``PO``, ``WEI``, ``TF``), separating cold
compile time from warm steady-state latency and verifying deviance parity
before reporting speedups.

Track B — Panel Batch Throughput (jax.vmap vs R for-loop)
----------------------------------------------------------
Compares ``batch_jax_rs_fit`` (single-program ``jax.vmap``) against an R
``for (k in 1:K)`` fitting loop across ``K`` independent panel models.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "true")

import argparse
from datetime import datetime, timezone
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OMNILSS_SRC = _REPO_ROOT / "omnilss" / "src"
if str(_OMNILSS_SRC) not in sys.path:
    sys.path.insert(0, str(_OMNILSS_SRC))


_R_SINGLE_SCRIPT = r"""
suppressPackageStartupMessages({
  library(gamlss)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
csv_path <- args[1]
fam_name <- args[2]
n_reps   <- as.integer(args[3])

df <- read.csv(csv_path)
fml <- y ~ x1 + x2

# One untimed warmup to eliminate JIT/package load noise
tryCatch(gamlss(fml, family = fam_name, data = df, trace = FALSE), error = function(e) NULL)

times <- numeric(n_reps)
fit_last <- NULL
for (i in seq_len(n_reps)) {
  t0 <- proc.time()[["elapsed"]]
  fit_last <- gamlss(fml, family = fam_name, data = df, trace = FALSE)
  times[i] <- proc.time()[["elapsed"]] - t0
}

cat(toJSON(list(
  success = TRUE,
  r_version = R.version.string,
  gamlss_version = as.character(packageVersion("gamlss")),
  median_time_s = median(times),
  mean_time_s = mean(times),
  deviance = as.numeric(fit_last$G.deviance),
  mu_coef = as.numeric(fit_last$mu.coefficients)
), auto_unbox = TRUE))
"""

_R_BATCH_SCRIPT = r"""
suppressPackageStartupMessages({
  library(gamlss)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
json_path <- args[1]
fam_name  <- args[2]

payload <- fromJSON(json_path)
x1 <- as.numeric(payload$x1)
x2 <- as.numeric(payload$x2)
ymat <- payload$ys
K <- nrow(ymat)

# Warmup one panel outside timer
df0 <- data.frame(y = as.numeric(ymat[1, ]), x1 = x1, x2 = x2)
tryCatch(gamlss(y ~ x1 + x2, family = fam_name, data = df0, trace = FALSE), error = function(e) NULL)

devs <- numeric(K)
t0 <- proc.time()[["elapsed"]]
for (k in seq_len(K)) {
  dfk <- data.frame(y = as.numeric(ymat[k, ]), x1 = x1, x2 = x2)
  fitk <- gamlss(y ~ x1 + x2, family = fam_name, data = dfk, trace = FALSE)
  devs[k] <- as.numeric(fitk$G.deviance)
}
elapsed <- proc.time()[["elapsed"]] - t0

cat(toJSON(list(
  success = TRUE,
  total_time_s = elapsed,
  models_per_sec = K / max(elapsed, 1e-9),
  deviances = devs
), auto_unbox = TRUE))
"""


def _generate_single_data(family: str, n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    fam = family.upper()
    if fam == "NO":
        y = 2.0 + 1.2 * x1 - 0.8 * x2 + 0.7 * rng.standard_normal(n)
    elif fam == "GA":
        mu = np.exp(0.5 + 0.3 * x1 - 0.2 * x2)
        y = rng.gamma(shape=4.0, scale=mu / 4.0)
    elif fam == "PO":
        mu = np.exp(0.6 + 0.4 * x1 - 0.25 * x2)
        y = rng.poisson(mu).astype(np.float64)
    elif fam == "WEI":
        mu = np.exp(0.8 + 0.35 * x1 - 0.2 * x2)
        u = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
        y = mu * np.power(-np.log1p(-u), 0.5)
    elif fam == "TF":
        y = 1.5 + 0.9 * x1 - 0.5 * x2 + 0.8 * rng.standard_t(df=7.0, size=n)
    else:
        raise ValueError(f"Unsupported benchmark family: {family!r}")
    return {"y": np.asarray(y, dtype=np.float64), "x1": x1, "x2": x2}


def _generate_batch_data(
    family: str, k_models: int, panel_n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=panel_n)
    x2 = rng.normal(0.0, 1.0, size=panel_n)
    b0 = rng.normal(1.2, 0.3, size=(k_models, 1))
    b1 = rng.normal(0.6, 0.2, size=(k_models, 1))
    b2 = rng.normal(-0.4, 0.2, size=(k_models, 1))
    eta = b0 + b1 * x1[None, :] + b2 * x2[None, :]
    if family.upper() == "NO":
        ys = eta + 0.55 * rng.standard_normal((k_models, panel_n))
    elif family.upper() == "GA":
        mu = np.exp(0.4 * np.tanh(eta))
        ys = rng.gamma(shape=5.0, scale=mu / 5.0)
    else:
        raise ValueError(f"Unsupported batch family: {family!r}")
    return (
        np.asarray(ys, dtype=np.float64),
        np.asarray(x1, dtype=np.float64),
        np.asarray(x2, dtype=np.float64),
    )


def _run_r_single(
    data: dict[str, np.ndarray], family: str, r_reps: int
) -> dict[str, Any] | None:
    if not shutil.which("Rscript"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        csv_path = tmp_dir / "data.csv"
        r_path = tmp_dir / "bench.R"
        mat = np.column_stack([data["y"], data["x1"], data["x2"]])
        np.savetxt(csv_path, mat, delimiter=",", header="y,x1,x2", comments="")
        r_path.write_text(_R_SINGLE_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            ["Rscript", str(r_path), str(csv_path), family.upper(), str(r_reps)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_r_batch(
    ys: np.ndarray, x1: np.ndarray, x2: np.ndarray, family: str
) -> dict[str, Any] | None:
    if not shutil.which("Rscript"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        json_path = tmp_dir / "batch.json"
        r_path = tmp_dir / "bench_batch.R"
        json_path.write_text(
            json.dumps({"x1": x1.tolist(), "x2": x2.tolist(), "ys": ys.tolist()}),
            encoding="utf-8",
        )
        r_path.write_text(_R_BATCH_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            ["Rscript", str(r_path), str(json_path), family.upper()],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout.strip().splitlines()[-1])


def _classify_hardware_tier(backend: str, devices: list[str]) -> str:
    """Distinguish CPU vs consumer GPU (1:64 FP64) vs datacenter GPU/TPU (1:2 FP64)."""
    b = backend.lower()
    if b == "cpu":
        return "cpu"
    joined = " ".join(devices).upper()
    if any(tok in joined for tok in ("A100", "H100", "H200", "B100", "B200", "V100", "P100", "MI250", "MI300", "TPU")):
        return "datacenter_gpu_fp64_1_2"
    return "consumer_gpu_fp64_1_64"


def _block_until_ready_model(model: Any) -> None:
    import jax

    for coll in ("fitted_values", "coefficients", "linear_predictors"):
        mapping = getattr(model, coll, None)
        if isinstance(mapping, dict):
            for val in mapping.values():
                if isinstance(val, jax.Array):
                    jax.block_until_ready(val)


def _block_until_ready_batch(results: Any) -> None:
    import jax

    if isinstance(results, list):
        for r in results:
            for attr in ("params", "betas", "etas"):
                val = getattr(r, attr, None)
                if isinstance(val, jax.Array):
                    jax.block_until_ready(val)
                elif isinstance(val, (list, tuple)):
                    for item in val:
                        if isinstance(item, jax.Array):
                            jax.block_until_ready(item)
    else:
        jax.tree_util.tree_map(
            lambda leaf: jax.block_until_ready(leaf) if isinstance(leaf, jax.Array) else leaf,
            results,
        )


def _benchmark_single_track(
    families: list[str],
    n_values: list[int],
    n_reps: int,
    r_reps: int,
    use_r: bool,
) -> list[dict[str, Any]]:
    import jax
    from omnilss import gamlss
    from omnilss.distributions import resolve_family

    rows: list[dict[str, Any]] = []
    for fam_idx, fam_name in enumerate(families):
        fam = resolve_family(fam_name)
        for n_idx, n in enumerate(n_values):
            data = _generate_single_data(fam_name, n, seed=1000 + fam_idx * 31 + n_idx)

            # NumPy RS: cold + warm runs
            rs_times: list[float] = []
            rs_model = None
            for rep in range(n_reps + 1):
                t0 = time.perf_counter()
                rs_model = gamlss("y ~ x1 + x2", family=fam, data=data, method="RS")
                dt = time.perf_counter() - t0
                rs_times.append(dt)
            rs_cold_s = rs_times[0]
            rs_warm_s = statistics.median(rs_times[1:] if len(rs_times) > 1 else rs_times)

            # RS_JAX: cold (JIT compile + run) + warm runs
            jax_times: list[float] = []
            jax_model = None
            for rep in range(n_reps + 1):
                t0 = time.perf_counter()
                jax_model = gamlss("y ~ x1 + x2", family=fam, data=data, method="RS_JAX")
                _block_until_ready_model(jax_model)
                dt = time.perf_counter() - t0
                jax_times.append(dt)
            jax_cold_s = jax_times[0]
            jax_warm_s = statistics.median(jax_times[1:] if len(jax_times) > 1 else jax_times)

            row: dict[str, Any] = {
                "family": fam_name.upper(),
                "n": int(n),
                "rs_cold_s": round(rs_cold_s, 6),
                "rs_warm_median_s": round(rs_warm_s, 6),
                "rs_deviance": float(rs_model.g_dev),
                "rs_converged": bool(rs_model.converged),
                "jax_cold_s": round(jax_cold_s, 6),
                "jax_warm_median_s": round(jax_warm_s, 6),
                "jax_deviance": float(jax_model.g_dev),
                "jax_converged": bool(jax_model.converged),
                "rs_vs_jax_ddev": abs(float(rs_model.g_dev) - float(jax_model.g_dev)),
            }

            if use_r:
                r_res = _run_r_single(data, fam_name, r_reps=r_reps)
                if r_res and r_res.get("success"):
                    r_med = float(r_res["median_time_s"])
                    r_dev = float(r_res["deviance"])
                    r_mu = np.asarray(r_res["mu_coef"], dtype=np.float64)
                    rs_mu = np.asarray(rs_model.coefficients["mu"], dtype=np.float64)
                    jax_mu = np.asarray(jax_model.coefficients["mu"], dtype=np.float64)
                    row.update(
                        {
                            "r_median_s": round(r_med, 6),
                            "r_deviance": r_dev,
                            "r_version": r_res.get("r_version"),
                            "gamlss_version": r_res.get("gamlss_version"),
                            "rs_abs_ddev_vs_r": abs(float(rs_model.g_dev) - r_dev),
                            "jax_abs_ddev_vs_r": abs(float(jax_model.g_dev) - r_dev),
                            "rs_max_mu_coef_diff_vs_r": float(np.max(np.abs(rs_mu - r_mu))),
                            "jax_max_mu_coef_diff_vs_r": float(np.max(np.abs(jax_mu - r_mu))),
                            "rs_warm_speedup_vs_r": round(r_med / max(rs_warm_s, 1e-9), 2),
                            "jax_warm_speedup_vs_r": round(r_med / max(jax_warm_s, 1e-9), 2),
                        }
                    )
            rows.append(row)
    return rows


def _benchmark_batch_track(
    families: list[str],
    batch_sizes: list[int],
    panel_n: int,
    use_r: bool,
) -> list[dict[str, Any]]:
    import jax
    import jax.numpy as jnp
    from omnilss.algorithms.jax_family_specs import get_jax_spec
    from omnilss.algorithms.jax_rs_batch import batch_jax_rs_fit

    rows: list[dict[str, Any]] = []
    for fam_idx, fam_name in enumerate(families):
        spec = get_jax_spec(fam_name.upper())
        for b_idx, k_models in enumerate(batch_sizes):
            ys, x1, x2 = _generate_batch_data(
                fam_name, k_models, panel_n, seed=5000 + fam_idx * 41 + b_idx
            )
            X_mu = jnp.column_stack([jnp.ones(panel_n), jnp.asarray(x1), jnp.asarray(x2)])
            X_sig = jnp.ones((panel_n, 1), dtype=jnp.float64)
            ys_jax = jnp.asarray(ys, dtype=jnp.float64)

            t0 = time.perf_counter()
            cold_res = batch_jax_rs_fit(
                ys=ys_jax, Xs_per_model=(X_mu, X_sig), family_specs=spec, max_outer=30, tol=1e-4
            )
            _block_until_ready_batch(cold_res)
            cold_s = time.perf_counter() - t0

            warm_times: list[float] = []
            warm_res = cold_res
            for _ in range(3):
                t0 = time.perf_counter()
                warm_res = batch_jax_rs_fit(
                    ys=ys_jax, Xs_per_model=(X_mu, X_sig), family_specs=spec, max_outer=30, tol=1e-4
                )
                _block_until_ready_batch(warm_res)
                warm_times.append(time.perf_counter() - t0)

            warm_med_s = statistics.median(warm_times)
            converged_cnt = sum(1 for r in warm_res if r.converged)
            row: dict[str, Any] = {
                "family": fam_name.upper(),
                "k_models": int(k_models),
                "panel_n": int(panel_n),
                "vmap_cold_s": round(cold_s, 6),
                "vmap_warm_median_s": round(warm_med_s, 6),
                "vmap_models_per_sec": round(k_models / max(warm_med_s, 1e-9), 1),
                "vmap_converged": int(converged_cnt),
            }

            if use_r:
                r_batch = _run_r_batch(ys, x1, x2, fam_name)
                if r_batch and r_batch.get("success"):
                    r_total = float(r_batch["total_time_s"])
                    r_devs = np.asarray(r_batch["deviances"], dtype=np.float64)
                    py_devs = np.asarray([r.g_dev for r in warm_res], dtype=np.float64)
                    row.update(
                        {
                            "r_loop_total_s": round(r_total, 6),
                            "r_models_per_sec": round(float(r_batch["models_per_sec"]), 1),
                            "vmap_warm_speedup_vs_r": round(r_total / max(warm_med_s, 1e-9), 2),
                            "mean_abs_deviance_diff_vs_r": float(np.mean(np.abs(py_devs - r_devs))),
                        }
                    )
            rows.append(row)
    return rows


def _collect_environment() -> dict[str, Any]:
    import jax
    import scipy

    backend = jax.default_backend()
    devices = [str(d) for d in jax.devices()]
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "jax_version": jax.__version__,
        "jax_backend": backend,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_devices": devices,
        "hardware_tier": _classify_hardware_tier(backend, devices),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    if shutil.which("Rscript"):
        proc = subprocess.run(
            [
                "Rscript",
                "-e",
                "cat(paste(R.version.string, as.character(packageVersion('gamlss')), sep=' | gamlss '))",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            env["r_runtime"] = proc.stdout.strip()
    return env


def _format_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    single = payload["single_model"]
    batch = payload["panel_batch"]

    lines = [
        "# WP-1.4 Benchmark Report: Live R `gamlss` vs OmniLSS (CPU & JAX `vmap`)",
        "",
        "> All measurements below are direct wall-clock timings collected under float64 precision on the machine recorded below. CPU measurements are not extrapolated to GPU.",
        "",
        "## Environment & Hardware",
        "",
        f"- **Platform**: `{env['platform']}`",
        f"- **CPU**: `{env['processor']}` ({env['cpu_count']} logical cores)",
        f"- **Python / NumPy / SciPy / JAX**: `{env['python_version']}` / `{env['numpy_version']}` / `{env['scipy_version']}` / `{env['jax_version']}` (`backend={env['jax_backend']}`, `tier={env.get('hardware_tier', 'unknown')}`, `x64={env.get('jax_enable_x64', 'unknown')}`, `devices={env['jax_devices']}`)",
    ]
    if "r_runtime" in env:
        lines.append(f"- **R Reference**: `{env['r_runtime']}`")

    lines.extend(
        [
            "",
            "## Track A: Single-Model Fitting (`y ~ x1 + x2`)",
            "",
            "| Family | n | R Median (s) | OmniLSS RS Warm (s) | RS_JAX Cold (s) | RS_JAX Warm (s) | RS |dDev| vs R | JAX |dDev| vs R | RS Speedup vs R | JAX Warm Speedup vs R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in single:
        r_t = f"{r['r_median_s']:.4f}" if "r_median_s" in r else "N/A"
        rs_dd = f"{r['rs_abs_ddev_vs_r']:.2e}" if "rs_abs_ddev_vs_r" in r else "N/A"
        jx_dd = f"{r['jax_abs_ddev_vs_r']:.2e}" if "jax_abs_ddev_vs_r" in r else "N/A"
        rs_sp = f"{r['rs_warm_speedup_vs_r']:.2f}x" if "rs_warm_speedup_vs_r" in r else "N/A"
        jx_sp = f"{r['jax_warm_speedup_vs_r']:.2f}x" if "jax_warm_speedup_vs_r" in r else "N/A"
        lines.append(
            f"| `{r['family']}` | {r['n']} | {r_t} | {r['rs_warm_median_s']:.4f} | "
            f"{r['jax_cold_s']:.4f} | {r['jax_warm_median_s']:.4f} | {rs_dd} | {jx_dd} | {rs_sp} | {jx_sp} |"
        )

    lines.extend(
        [
            "",
            "## Track B: Panel Batch Throughput (`batch_jax_rs_fit` `jax.vmap` vs R `for`-loop)",
            "",
            "| Family | K Models | panel_n | R Loop Total (s) | R Models/s | JAX `vmap` Cold (s) | JAX `vmap` Warm (s) | JAX Models/s | Mean |dDev| vs R | Warm Speedup vs R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in batch:
        r_t = f"{r['r_loop_total_s']:.4f}" if "r_loop_total_s" in r else "N/A"
        r_mps = f"{r['r_models_per_sec']:.1f}" if "r_models_per_sec" in r else "N/A"
        mdd = f"{r['mean_abs_deviance_diff_vs_r']:.2e}" if "mean_abs_deviance_diff_vs_r" in r else "N/A"
        sp = f"{r['vmap_warm_speedup_vs_r']:.1f}x" if "vmap_warm_speedup_vs_r" in r else "N/A"
        lines.append(
            f"| `{r['family']}` | {r['k_models']} | {r['panel_n']} | {r_t} | {r_mps} | "
            f"{r['vmap_cold_s']:.4f} | {r['vmap_warm_median_s']:.4f} | {r['vmap_models_per_sec']:.1f} | {mdd} | {sp} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="WP-1.4 R vs OmniLSS Benchmark Runner")
    parser.add_argument("--quick", action="store_true", help="Fast smoke subset")
    parser.add_argument("--no-r", action="store_true", help="Skip live R comparison")
    parser.add_argument("--out-dir", default="docs/benchmarks", help="Output directory")
    parser.add_argument("--families", nargs="+", default=None)
    parser.add_argument("--n-values", type=int, nargs="+", default=None)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--panel-n", type=int, default=None)
    parser.add_argument("--n-reps", type=int, default=3)
    parser.add_argument("--r-reps", type=int, default=3)
    args = parser.parse_args()

    families = args.families or (["NO", "GA"] if args.quick else ["NO", "GA", "PO", "WEI", "TF"])
    n_values = args.n_values or ([500, 2000] if args.quick else [1000, 5000, 20000])
    batch_families = [f for f in families if f.upper() in {"NO", "GA"}] or ["NO"]
    batch_sizes = args.batch_sizes or ([32, 64] if args.quick else [100, 500, 1000])
    panel_n = args.panel_n or (60 if args.quick else 100)
    use_r = (not args.no_r) and (shutil.which("Rscript") is not None)

    env = _collect_environment()
    single = _benchmark_single_track(
        families=families,
        n_values=n_values,
        n_reps=args.n_reps,
        r_reps=args.r_reps,
        use_r=use_r,
    )
    batch = _benchmark_batch_track(
        families=batch_families,
        batch_sizes=batch_sizes,
        panel_n=panel_n,
        use_r=use_r,
    )

    payload = {
        "benchmark": "wp14-r-vs-omnilss",
        "environment": env,
        "single_model": single,
        "panel_batch": batch,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "wp14-r-vs-omnilss-benchmark.json"
    md_path = out_dir / "wp14-r-vs-omnilss-benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_format_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
