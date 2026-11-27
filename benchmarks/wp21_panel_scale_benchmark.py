# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-2.1 Standardized Benchmark: 10,000-Group Panel & Bucketed/Penalized JAX GAMLSS.

Scenario 1 — 10K Fixed-Length Chunked ``jax.vmap`` (``chunk_size=512``)
-----------------------------------------------------------------------
Measures cold & warm fit throughput on ``NO`` and ``GA`` across
``K in [100, 1000, 5000, 10000]`` independent panel series (``n=50``).

Scenario 2 — Heterogeneous-Length Bucketed Compilation
------------------------------------------------------
Fits ``K=2000`` groups with variable sample sizes ``n_g ~ Uniform(20, 220)``
using power-of-two padding buckets ``(32, 64, 128, 256)``, reporting padding
efficiency, bucket kernel count, and throughput.

Scenario 3 — Penalized Smooth ``pb(t)`` + ``vmap(lax.scan)`` Lambda Path
------------------------------------------------------------------------
Fits ``K in [100, 1000]`` nonlinear groups with B-spline basis (``inter=8``)
over ``M=6`` candidate smoothing penalties inside XLA ``vmap(scan)`` with
warm-starting and GCV selection, reporting both groups/sec and total fits/sec.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "true")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_OMNILSS_SRC = _REPO_ROOT / "omnilss" / "src"
if str(_OMNILSS_SRC) not in sys.path:
    sys.path.insert(0, str(_OMNILSS_SRC))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from omnilss.algorithms.jax_family_specs import get_jax_spec
from omnilss.algorithms.jax_rs_batch import (
    batch_jax_rs_fit,
    batch_jax_rs_fit_bucketed,
    batch_jax_rs_lambda_path,
)
from omnilss.algorithms.panel_batch import _build_fast_bspline_basis, _make_safe_knots
from omnilss.smoothers.penalties import penalty_matrix


def _collect_env() -> dict[str, Any]:
    import scipy

    devices = [f"{d.platform}:{getattr(d, 'device_kind', type(d).__name__)}" for d in jax.devices()]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "jax": jax.__version__,
        "jax_backend": jax.default_backend(),
        "jax_devices": devices,
        "jax_x64": bool(jax.config.read("jax_enable_x64")),
    }


def _simulate_panel_arrays(family: str, k_models: int, n_obs: int, seed: int) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_obs)
    slopes = rng.uniform(0.25, 0.75, size=(k_models, 1))
    if family == "NO":
        ys = 1.0 + slopes * x[None, :] + rng.normal(0.0, 0.35, size=(k_models, n_obs))
    elif family == "GA":
        mu = np.exp(0.6 + slopes * x[None, :])
        ys = rng.gamma(shape=5.0, scale=mu / 5.0)
    else:
        raise ValueError(f"Unsupported benchmark family: {family}")

    X_mu = jnp.asarray(np.column_stack([np.ones(n_obs), x]), dtype=jnp.float64)
    X_sig = jnp.ones((n_obs, 1), dtype=jnp.float64)
    return jnp.asarray(ys, dtype=jnp.float64), (X_mu, X_sig)


def run_benchmark(*, quick: bool = False) -> dict[str, Any]:
    env = _collect_env()
    s1_ks = [100, 500] if quick else [100, 1000, 5000, 10000]
    s1_n = 40 if quick else 50
    s1_chunk = 256 if quick else 512
    s1_fams = ["NO"] if quick else ["NO", "GA"]

    scenario1_rows: list[dict[str, Any]] = []
    for fam in s1_fams:
        spec = get_jax_spec(fam)
        for k_models in s1_ks:
            ys, Xs = _simulate_panel_arrays(fam, k_models, s1_n, seed=100 + k_models)
            t0 = time.perf_counter()
            res_cold = batch_jax_rs_fit(
                ys=ys,
                Xs_per_model=Xs,
                family_specs=spec,
                max_outer=15,
                max_inner=1,
                tol=1e-4,
                chunk_size=s1_chunk,
            )
            _ = jnp.asarray(res_cold[0].params).block_until_ready()
            cold_s = time.perf_counter() - t0

            warm_runs: list[float] = []
            res_last = res_cold
            for _ in range(2 if quick else 3):
                t1 = time.perf_counter()
                res_last = batch_jax_rs_fit(
                    ys=ys,
                    Xs_per_model=Xs,
                    family_specs=spec,
                    max_outer=15,
                    max_inner=1,
                    tol=1e-4,
                    chunk_size=s1_chunk,
                )
                _ = jnp.asarray(res_last[-1].params).block_until_ready()
                warm_runs.append(time.perf_counter() - t1)

            warm_s = float(statistics.median(warm_runs))
            conv_pct = 100.0 * sum(1 for r in res_last if r.converged) / max(len(res_last), 1)
            scenario1_rows.append(
                {
                    "family": fam,
                    "k_models": int(k_models),
                    "n_obs": int(s1_n),
                    "chunk_size": int(s1_chunk),
                    "cold_s": float(cold_s),
                    "warm_s": warm_s,
                    "models_per_sec": float(k_models / max(warm_s, 1e-9)),
                    "converged_pct": float(conv_pct),
                }
            )

    # Scenario 2: Heterogeneous-length bucketed compilation
    s2_k = 200 if quick else 2000
    s2_buckets = (32, 64, 128, 256)
    scenario2_rows: list[dict[str, Any]] = []
    for fam in s1_fams:
        rng = np.random.default_rng(700 + (0 if fam == "NO" else 1))
        lengths = rng.integers(20, 221, size=s2_k)
        ys_list: list[np.ndarray] = []
        Xs_list: list[tuple[np.ndarray, np.ndarray]] = []
        for n_i in lengths:
            x_i = rng.normal(0.0, 1.0, size=int(n_i))
            slope = float(rng.uniform(0.25, 0.75))
            if fam == "NO":
                y_i = 1.0 + slope * x_i + rng.normal(0.0, 0.35, size=int(n_i))
            else:
                mu_i = np.exp(0.6 + slope * x_i)
                y_i = rng.gamma(shape=5.0, scale=mu_i / 5.0)
            ys_list.append(y_i)
            Xs_list.append((np.column_stack([np.ones(int(n_i)), x_i]), np.ones((int(n_i), 1))))

        spec = get_jax_spec(fam)
        t0 = time.perf_counter()
        _, stats_cold = batch_jax_rs_fit_bucketed(
            ys_list=ys_list,
            Xs_list=Xs_list,
            family_specs=spec,
            buckets=s2_buckets,
            chunk_size=256,
            max_outer=15,
            tol=1e-4,
            return_stats=True,
        )
        cold_s = time.perf_counter() - t0

        warm_runs = []
        res_b: list[Any] = []
        for _ in range(1 if quick else 2):
            t1 = time.perf_counter()
            res_b, stats_b = batch_jax_rs_fit_bucketed(
                ys_list=ys_list,
                Xs_list=Xs_list,
                family_specs=spec,
                buckets=s2_buckets,
                chunk_size=256,
                max_outer=15,
                tol=1e-4,
                return_stats=True,
            )
            warm_runs.append(time.perf_counter() - t1)
        warm_s = float(statistics.median(warm_runs))
        conv_pct = 100.0 * sum(1 for r in res_b if r.converged) / max(len(res_b), 1)
        scenario2_rows.append(
            {
                "family": fam,
                "k_models": int(s2_k),
                "min_n": int(np.min(lengths)),
                "max_n": int(np.max(lengths)),
                "buckets_used": list(stats_cold.buckets_used),
                "n_kernel_groups": int(stats_cold.n_kernel_groups),
                "padding_efficiency": float(stats_cold.padding_efficiency),
                "cold_s": float(cold_s),
                "warm_s": warm_s,
                "models_per_sec": float(s2_k / max(warm_s, 1e-9)),
                "converged_pct": float(conv_pct),
            }
        )

    # Scenario 3: Penalized pb(t) + vmap(scan) lambda path
    s3_ks = [50] if quick else [100, 1000]
    s3_n = 60 if quick else 80
    s3_inter = 6 if quick else 8
    lam_grid = [1e3, 100.0, 10.0, 1.0, 0.1, 0.01]
    scenario3_rows: list[dict[str, Any]] = []

    x_s = np.linspace(0.0, 1.0, s3_n)
    knots = _make_safe_knots(x_s, inter=s3_inter, degree=3)
    B = _build_fast_bspline_basis(x_s, knots, degree=3)
    X_sm = np.column_stack([np.ones(s3_n), B])
    S_sm = np.zeros((X_sm.shape[1], X_sm.shape[1]), dtype=np.float64)
    S_sm[1:, 1:] = penalty_matrix(B.shape[1], order=2)

    Xs_sm = (jnp.asarray(X_sm, dtype=jnp.float64), jnp.ones((s3_n, 1), dtype=jnp.float64))
    Ps_sm = (jnp.asarray(S_sm, dtype=jnp.float64), None)
    spec_no = get_jax_spec("NO")

    for k_models in s3_ks:
        rng = np.random.default_rng(900 + k_models)
        freqs = rng.uniform(1.5, 3.0, size=(k_models, 1))
        ys_sm = np.sin(freqs * np.pi * x_s[None, :]) + rng.normal(
            0.0, 0.25, size=(k_models, s3_n)
        )
        ys_j = jnp.asarray(ys_sm, dtype=jnp.float64)

        t0 = time.perf_counter()
        _ = batch_jax_rs_lambda_path(
            ys=ys_j,
            Xs_per_model=Xs_sm,
            base_penalties=Ps_sm,
            family_spec=spec_no,
            lambda_grid=lam_grid,
            criterion="GCV",
            chunk_size=128 if not quick else None,
            max_outer=20,
            tol=1e-4,
        )
        cold_s = time.perf_counter() - t0

        warm_runs = []
        last_out = None
        for _ in range(1 if quick else 2):
            t1 = time.perf_counter()
            last_out = batch_jax_rs_lambda_path(
                ys=ys_j,
                Xs_per_model=Xs_sm,
                base_penalties=Ps_sm,
                family_spec=spec_no,
                lambda_grid=lam_grid,
                criterion="GCV",
                chunk_size=128 if not quick else None,
                max_outer=20,
                tol=1e-4,
            )
            warm_runs.append(time.perf_counter() - t1)

        warm_s = float(statistics.median(warm_runs))
        total_fits = int(k_models * len(lam_grid))
        conv_pct = (
            100.0
            * sum(1 for r in last_out.best_results if r.converged)
            / max(k_models, 1)
        )
        scenario3_rows.append(
            {
                "family": "NO",
                "k_models": int(k_models),
                "n_obs": int(s3_n),
                "n_basis_cols": int(X_sm.shape[1]),
                "n_lambdas": len(lam_grid),
                "total_fits": total_fits,
                "cold_s": float(cold_s),
                "warm_s": warm_s,
                "groups_per_sec": float(k_models / max(warm_s, 1e-9)),
                "fits_per_sec": float(total_fits / max(warm_s, 1e-9)),
                "converged_pct": float(conv_pct),
            }
        )

    return {
        "benchmark": "wp21-panel-scale-benchmark",
        "environment": env,
        "scenario1_fixed_chunked_vmap": scenario1_rows,
        "scenario2_bucketed_heterogeneous": scenario2_rows,
        "scenario3_penalized_lambda_path": scenario3_rows,
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    lines = [
        "# WP-2.1 10,000-Group Panel & Bucketed/Penalized JAX GAMLSS Benchmark",
        "",
        "## Execution Environment",
        "",
        f"- **Timestamp (UTC)**: `{env['timestamp_utc']}`",
        f"- **OS / CPU**: `{env['os']}` | `{env['processor']}` (`{env['cpu_count']}` logical cores)",
        f"- **Python / NumPy / SciPy**: `{env['python']}` / `{env['numpy']}` / `{env['scipy']}`",
        f"- **JAX**: `{env['jax']}` (`backend={env['jax_backend']}`, `devices={env['jax_devices']}`, `x64={env['jax_x64']}`)",
        "",
        "## Scenario 1: Fixed-Length Chunked `jax.vmap` (`chunk_size=512`, `n=50`)",
        "",
        "| Family | K | n | Chunk | Cold (s) | Warm (s) | Throughput (models/s) | Converged |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["scenario1_fixed_chunked_vmap"]:
        lines.append(
            f"| {row['family']} | {row['k_models']:,} | {row['n_obs']} | {row['chunk_size']} | "
            f"{row['cold_s']:.4f} | {row['warm_s']:.4f} | **{row['models_per_sec']:,.1f}** | {row['converged_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Scenario 2: Heterogeneous-Length Bucketed Compilation (`n_g ~ Uniform(20, 220)`)",
            "",
            "| Family | K | Buckets | Kernel Groups | Padding Efficiency | Cold (s) | Warm (s) | Throughput (models/s) | Converged |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload["scenario2_bucketed_heterogeneous"]:
        lines.append(
            f"| {row['family']} | {row['k_models']:,} | `{row['buckets_used']}` | {row['n_kernel_groups']} | "
            f"{row['padding_efficiency'] * 100:.1f}% | {row['cold_s']:.4f} | {row['warm_s']:.4f} | "
            f"**{row['models_per_sec']:,.1f}** | {row['converged_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Scenario 3: Penalized Smooth `pb(t)` + `vmap(jax.lax.scan)` GCV Lambda Path",
            "",
            "| Family | Groups K | n | Basis Cols | Grid M | Total Fits | Cold (s) | Warm (s) | Groups/s | Total Fits/s | Converged |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in payload["scenario3_penalized_lambda_path"]:
        lines.append(
            f"| {row['family']} | {row['k_models']:,} | {row['n_obs']} | {row['n_basis_cols']} | {row['n_lambdas']} | "
            f"{row['total_fits']:,} | {row['cold_s']:.4f} | {row['warm_s']:.4f} | "
            f"**{row['groups_per_sec']:,.1f}** | **{row['fits_per_sec']:,.1f}** | {row['converged_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "docs" / "benchmarks",
        help="Directory to write JSON and Markdown benchmark artifacts.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced smoke matrix (useful for CI/tests).",
    )
    args = parser.parse_args(argv)

    payload = run_benchmark(quick=args.quick)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "wp21-panel-scale-benchmark.json"
    md_path = args.out_dir / "wp21-panel-scale-benchmark.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
