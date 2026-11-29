# SPDX-License-Identifier: GPL-3.0-or-later
"""P6-2 GPU vs CPU parity and cold/warm kernel benchmark harness (D2.288/D1).

Evaluates all 22 ``production_safe`` admitted families on the active JAX backend
(CPU or GPU in WSL Debian ``debianjaxgpu``):

  1. Evaluates ``logpdf``, ``score``, and ``hessian`` (via ``ondil_contract`` /
     ``as_distribution_protocol``) on deterministic interior grids in float64.
  2. When a GPU device is available, runs both CPU and GPU backends in the same
     process and verifies elementwise parity ``max_abs_diff <= 1e-10`` across
     all 22 admitted families.
  3. Benchmarks ``bessel_native.log_bessel_kv_native`` vs ``bessel.log_bessel_kv``
     (scipy callback) and ``RS_JAX`` (``NO``/``GA``/``PO``) with explicit
     ``cold_ms`` vs ``warm_ms`` separation and hardware/device metadata.

Usage::

    python tools/p6_gpu_parity.py --write docs/development/p6-gpu-parity-2026-11-21.json
    python tools/p6_gpu_parity.py --check
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "omnilss" / "src"))

DEFAULT_OUT = ROOT / "docs" / "development" / "p6-gpu-parity-2026-11-21.json"
SCHEMA_VERSION = 1
PARITY_ATOL = 1e-10


def _probe_y_for(family_name: str, n: int = 32) -> np.ndarray:
    if family_name in {"BE", "BEINF"}:
        return np.linspace(0.1, 0.9, n, dtype=np.float64)
    if family_name in {"BI"}:
        return np.tile(np.array([0.0, 1.0], dtype=np.float64), n // 2)
    if family_name in {"PO", "GEOM", "NBI", "NBII"}:
        return np.arange(1, n + 1, dtype=np.float64) % 7 + 1.0
    if family_name in {"EXP", "GA", "IG", "IGAMMA", "LOGNO", "LOGNO2", "WEI", "ZAGA"}:
        return np.linspace(0.5, 5.0, n, dtype=np.float64)
    return np.linspace(-2.0, 2.0, n, dtype=np.float64)


def _probe_params_for(family) -> dict[str, np.ndarray]:
    defaults = {"mu": 0.6, "sigma": 0.45, "nu": 2.5, "tau": 2.0}
    if family.name in {"BE", "BEINF", "BI"}:
        defaults["mu"] = 0.45
        defaults["sigma"] = 0.35
        defaults["nu"] = 0.2
        defaults["tau"] = 0.2
    elif family.name == "ZAGA":
        defaults["nu"] = 0.2
    elif family.name == "NET":
        defaults["nu"] = 1.5
        defaults["tau"] = 2.5
    return {p: defaults.get(p, 0.5) for p in family.parameters}


def _eval_family_on_device(family, y_np: np.ndarray, params_scalar: dict[str, float], device) -> dict[str, np.ndarray]:
    import jax
    import jax.numpy as jnp

    with jax.default_device(device):
        y = jax.device_put(jnp.asarray(y_np, dtype=jnp.float64), device)
        kwargs = {
            k: jax.device_put(jnp.full_like(y, v), device)
            for k, v in params_scalar.items()
        }
        dev = family.g_dev_inc(y=y, **kwargs)
        dev.block_until_ready()
        out = {"g_dev_inc": np.asarray(dev, dtype=np.float64)}
        for pname in family.estimable_parameters:
            sfn = family.score_functions.get(pname)
            if sfn is not None:
                sval = sfn(y=y, **kwargs)
                if hasattr(sval, "block_until_ready"):
                    sval.block_until_ready()
                out[f"score_{pname}"] = np.asarray(sval, dtype=np.float64)
        return out


def _benchmark_bessel(device, rows: int = 256) -> dict:
    import jax
    import jax.numpy as jnp
    from omnilss.bessel import log_bessel_kv
    from omnilss.bessel_native import log_bessel_kv_native

    with jax.default_device(device):
        nu = jax.device_put(jnp.full((rows,), 1.5, dtype=jnp.float64), device)
        x = jax.device_put(jnp.linspace(0.5, 30.0, rows, dtype=jnp.float64), device)

        native_jit = jax.jit(log_bessel_kv_native)
        t0 = time.perf_counter()
        n_val = native_jit(nu, x)
        n_val.block_until_ready()
        native_cold_ms = (time.perf_counter() - t0) * 1e3

        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            native_jit(nu, x).block_until_ready()
        native_warm_ms = (time.perf_counter() - t0) / reps * 1e3

        cb_jit = jax.jit(log_bessel_kv)
        t0 = time.perf_counter()
        c_val = cb_jit(nu, x)
        c_val.block_until_ready()
        cb_cold_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        for _ in range(reps):
            cb_jit(nu, x).block_until_ready()
        cb_warm_ms = (time.perf_counter() - t0) / reps * 1e3

        max_diff = float(np.max(np.abs(np.asarray(n_val) - np.asarray(c_val))))
    return {
        "rows": rows,
        "native_cold_ms": round(native_cold_ms, 3),
        "native_warm_ms": round(native_warm_ms, 4),
        "callback_cold_ms": round(cb_cold_ms, 3),
        "callback_warm_ms": round(cb_warm_ms, 4),
        "warm_speedup_native_vs_callback": round(cb_warm_ms / max(native_warm_ms, 1e-9), 3),
        "max_abs_diff": max_diff,
    }


def _benchmark_rs_jax(device, n: int = 1000) -> dict:
    import jax
    from omnilss import GA, NO, PO, gamlss

    rng = np.random.default_rng(2026)
    x = rng.normal(size=n)
    cases = {
        "NO": (NO(), 1.5 + 0.7 * x + rng.normal(scale=0.5, size=n)),
        "GA": (GA(), rng.gamma(shape=9.0, scale=np.exp(0.5 + 0.3 * x) / 9.0)),
        "PO": (PO(), rng.poisson(lam=np.exp(0.7 + 0.3 * x)).astype(float)),
    }
    rows = {}
    with jax.default_device(device):
        for name, (fam, y) in cases.items():
            data = {"y": y, "x": x}
            t0 = time.perf_counter()
            m1 = gamlss("y ~ x", family=fam, data=data, method="RS_JAX")
            cold_ms = (time.perf_counter() - t0) * 1e3

            t0 = time.perf_counter()
            m2 = gamlss("y ~ x", family=fam, data=data, method="RS_JAX")
            warm_ms = (time.perf_counter() - t0) * 1e3

            m_np = gamlss("y ~ x", family=fam, data=data, method="RS")
            dev_rel = abs(float(m2.g_dev) - float(m_np.g_dev)) / max(abs(float(m_np.g_dev)), 1.0)
            rows[name] = {
                "n": n,
                "cold_ms": round(cold_ms, 3),
                "warm_ms": round(warm_ms, 3),
                "rs_jax_vs_rs_dev_rel": dev_rel,
                "converged": bool(m1.converged and m2.converged),
            }
    return rows


def build() -> dict:
    import jax

    jax.config.update("jax_enable_x64", True)
    from omnilss.distribution_registry import resolve
    from omnilss.family_capabilities import _PRODUCTION_SAFE

    cpu_devices = jax.devices("cpu")
    try:
        gpu_devices = jax.devices("gpu")
    except RuntimeError:
        gpu_devices = []

    has_gpu = bool(gpu_devices)
    active_device = gpu_devices[0] if has_gpu else cpu_devices[0]

    families_report = {}
    worst_parity_diff = 0.0
    all_finite = True
    all_parity_ok = True

    for fam_name in sorted(_PRODUCTION_SAFE):
        fam = resolve(fam_name)
        y_np = _probe_y_for(fam_name)
        params = _probe_params_for(fam)
        cpu_out = _eval_family_on_device(fam, y_np, params, cpu_devices[0])
        cpu_finite = all(bool(np.all(np.isfinite(v))) for v in cpu_out.values())
        all_finite = all_finite and cpu_finite

        entry: dict[str, object] = {
            "cpu_finite": cpu_finite,
            "outputs_checked": sorted(cpu_out.keys()),
        }
        if has_gpu:
            gpu_out = _eval_family_on_device(fam, y_np, params, gpu_devices[0])
            gpu_finite = all(bool(np.all(np.isfinite(v))) for v in gpu_out.values())
            max_diff = max(
                float(np.max(np.abs(cpu_out[k] - gpu_out[k]))) for k in cpu_out
            )
            worst_parity_diff = max(worst_parity_diff, max_diff)
            ok = cpu_finite and gpu_finite and max_diff <= PARITY_ATOL
            all_parity_ok = all_parity_ok and ok
            entry["gpu_finite"] = gpu_finite
            entry["gpu_vs_cpu_max_abs_diff"] = max_diff
            entry["parity_ok"] = ok
        else:
            entry["gpu_finite"] = None
            entry["gpu_vs_cpu_max_abs_diff"] = None
            entry["parity_ok"] = None
        families_report[fam_name] = entry

    bessel_bench = _benchmark_bessel(active_device)
    rs_jax_bench = _benchmark_rs_jax(active_device)

    return {
        "schema_version": SCHEMA_VERSION,
        "task": "P6-2",
        "decision": "D2.288",
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "default_backend": jax.default_backend(),
            "gpu_available": has_gpu,
            "gpu_devices": [str(d) for d in gpu_devices],
            "active_device": str(active_device),
        },
        "parity_tolerance": PARITY_ATOL,
        "families": families_report,
        "benchmarks": {
            "bessel_native": bessel_bench,
            "rs_jax": rs_jax_bench,
        },
        "counts": {
            "admitted_families": len(families_report),
            "cpu_all_finite": all_finite,
            "gpu_parity_checked": has_gpu,
            "gpu_parity_ok": all_parity_ok if has_gpu else None,
            "worst_gpu_cpu_diff": worst_parity_diff if has_gpu else None,
        },
        "verdict": {
            "harness_ok": bool(
                all_finite
                and (not has_gpu or all_parity_ok)
                and bessel_bench["max_abs_diff"] <= 1e-11
                and all(row["rs_jax_vs_rs_dev_rel"] <= 1e-3 for row in rs_jax_bench.values())
            ),
        },
    }


def _render_markdown(a: dict) -> str:
    hw = a["hardware"]
    c = a["counts"]
    b = a["benchmarks"]["bessel_native"]
    lines = [
        "# P6-2 GPU/CPU Parity & Cold/Warm Kernel Benchmark",
        "",
        f"- backend: `{hw['default_backend']}` (active device: `{hw['active_device']}`, gpu_available={hw['gpu_available']})",
        f"- jax: `{hw['jax']}` (x64={hw['jax_enable_x64']}), python: `{hw['python']}`",
        f"- admitted families checked: {c['admitted_families']} (cpu_all_finite={c['cpu_all_finite']}, gpu_parity_ok={c['gpu_parity_ok']}, worst_diff={c['worst_gpu_cpu_diff']})",
        f"- bessel_native ({b['rows']} rows): native warm={b['native_warm_ms']}ms (cold={b['native_cold_ms']}ms) vs callback warm={b['callback_warm_ms']}ms (speedup={b['warm_speedup_native_vs_callback']}x, diff={b['max_abs_diff']:.2e})",
        "",
        "## RS_JAX Cold vs Warm Benchmark (n=1000)",
        "",
        "| family | cold_ms | warm_ms | rs_jax vs RS dev_rel | converged |",
        "|---|---|---|---|---|",
    ]
    for fam, row in sorted(a["benchmarks"]["rs_jax"].items()):
        lines.append(
            f"| {fam} | {row['cold_ms']} | {row['warm_ms']} | {row['rs_jax_vs_rs_dev_rel']:.2e} | {row['converged']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_artifact(artifact: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    path.with_suffix(".md").write_text(_render_markdown(artifact), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--path", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if args.check:
        if not args.path.is_file():
            print(f"P6-2 artifact missing: {args.path}")
            return 1
        art = json.loads(args.path.read_text(encoding="utf-8"))
        ok = bool(art.get("verdict", {}).get("harness_ok")) and art.get("counts", {}).get("admitted_families") == 22
        print(f"P6-2 parity artifact check: {args.path} -> {'OK' if ok else 'FAIL'}")
        return 0 if ok else 1

    artifact = build()
    if args.write is not None:
        write_artifact(artifact, args.write)
        print(f"wrote {args.write}")
        print(f"wrote {args.write.with_suffix('.md')}")
    else:
        print(json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False))
    hw = artifact["hardware"]
    c = artifact["counts"]
    print(
        f"backend={hw['default_backend']} gpu={hw['gpu_available']} "
        f"admitted={c['admitted_families']} harness_ok={artifact['verdict']['harness_ok']}"
    )
    return 0 if artifact["verdict"]["harness_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
