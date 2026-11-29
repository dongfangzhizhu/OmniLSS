"""Three-way performance comparison: OmniLSS vs R gamlss vs ondil.

Tests distributions supported by all three tools (NO, GA, NBI) across
data sizes n = 1,000 / 10,000 / 100,000.

Metrics:
- Fit time (wall-clock)
- Parameter accuracy vs R gamlss (ground truth)
- Memory usage

Usage
-----
    python benchmarks/three_way_comparison.py
    python benchmarks/three_way_comparison.py --no-r      # skip R
    python benchmarks/three_way_comparison.py --no-ondil  # skip ondil
    python benchmarks/three_way_comparison.py --quick     # n=1000 only
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "true")

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import jax
import numpy as np

if not jax.config.jax_enable_x64:
    raise RuntimeError("JAX 64-bit mode (JAX_ENABLE_X64=true) is required for three_way_comparison.")

_REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_REPO_ROOT / "omnilss" / "src"))

from omnilss import gamlss
from omnilss.distributions import resolve_family

# ── distributions supported by all three tools ────────────────────────────────
DISTRIBUTIONS = ["NO", "GA", "NBI"]
DATA_SIZES = [1_000, 10_000, 100_000]
QUICK_DATA_SIZES = [1_000]
FORMULA = "y ~ x1"
N_REPEATS = 2
WARMUP = 1

# ── R script ──────────────────────────────────────────────────────────────────
_R_SCRIPT = r"""
suppressMessages(library(gamlss))
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly=TRUE)
df     <- read.csv(args[1])
dist   <- args[2]
n_reps <- if (length(args) >= 3) as.integer(args[3]) else 2L

# One warm-up call (not timed)
tryCatch(gamlss(y~x1, family=dist, data=df, trace=FALSE), error=function(e) NULL)

# Timed repeats inside R (excludes subprocess startup and CSV I/O)
times <- numeric(n_reps)
fit <- NULL
for (i in seq_len(n_reps)) {
  t0 <- proc.time()[["elapsed"]]
  fit <- tryCatch(gamlss(y~x1, family=dist, data=df, trace=FALSE), error=function(e) NULL)
  times[i] <- proc.time()[["elapsed"]] - t0
  if (is.null(fit)) break
}

if (is.null(fit)) {
  cat(toJSON(list(success=FALSE), auto_unbox=TRUE), "\n")
} else {
  cat(toJSON(list(
    success       = TRUE,
    mean_time     = mean(times),
    median_time   = median(times),
    deviance      = as.numeric(fit$G.deviance),
    mu_coef       = as.numeric(fit$mu.coefficients),
    sigma_fv_mean = if (!is.null(fit$sigma.fv)) mean(as.numeric(fit$sigma.fv)) else NULL
  ), auto_unbox=TRUE), "\n")
}
"""

# ── ondil script ──────────────────────────────────────────────────────────────
_ONDIL_SCRIPT = """
import sys, time, json, csv, warnings
warnings.filterwarnings('ignore')
import numpy as np

data_file = sys.argv[1]
dist      = sys.argv[2]

rows = list(csv.DictReader(open(data_file)))
y  = np.array([float(r['y'])  for r in rows])
x1 = np.array([float(r['x1']) for r in rows])
X  = x1.reshape(-1, 1)

try:
    from ondil.estimators import OnlineDistributionalRegression
    from ondil import distributions as od

    dist_map = {
        'NO':  od.Normal(),
        'GA':  od.Gamma(),
        'NBI': od.NegativeBinomialI() if hasattr(od, 'NegativeBinomialI') else None,
    }
    ondil_dist = dist_map.get(dist)
    if ondil_dist is None:
        print(json.dumps({'success': False, 'error': f'{dist} not in ondil'}))
        sys.exit(0)

    # Match R/OmniLSS formula: mu ~ x1, sigma ~ 1 (intercept only for parameter 1)
    equation = {0: 'all', 1: 'intercept'}

    # warm-up
    m = OnlineDistributionalRegression(distribution=ondil_dist, equation=equation)
    m.fit(X, y)

    times = []
    for _ in range(2):
        m2 = OnlineDistributionalRegression(distribution=ondil_dist, equation=equation)
        t0 = time.perf_counter()
        m2.fit(X, y)
        times.append(time.perf_counter() - t0)

    preds = m2.predict_distribution_parameters(X)
    mu_pred = preds[:, 0]
    sigma_pred = preds[:, 1] if preds.shape[1] > 1 else None
    print(json.dumps({
        'success':    True,
        'mean_time':  float(np.mean(times)),
        'mu_mean':    float(np.mean(mu_pred)),
        'sigma_mean': float(np.mean(sigma_pred)) if sigma_pred is not None else None,
    }))
except Exception as e:
    print(json.dumps({'success': False, 'error': str(e)[:200]}))
"""


# ── data generation ───────────────────────────────────────────────────────────

def _gen(dist: str, n: int, seed: int = 42) -> dict:
    rng = np.random.RandomState(seed)
    x1 = rng.normal(0, 1, n)
    if dist == "NO":
        y = 2.0 + 1.5 * x1 + rng.normal(0, 1, n)
    elif dist == "GA":
        mu = np.exp(1.0 + 0.5 * x1)
        y = rng.gamma(4.0, mu / 4.0)
    elif dist == "NBI":
        mu = np.exp(1.5 + 0.3 * x1)
        y = rng.negative_binomial(2, 2 / (2 + mu)).astype(float)
    else:
        y = rng.normal(0, 1, n)
    return {"y": y, "x1": x1}


# ── timing helpers ────────────────────────────────────────────────────────────

def _time_omnilss(dist: str, data: dict, n_repeats: int) -> dict:
    family = resolve_family(dist)

    def _fit():
        m = gamlss(FORMULA, family=family, data=data)
        for fv in m.fitted_values.values():
            jax.block_until_ready(fv)
        return m

    # warm-up
    for _ in range(WARMUP):
        try:
            _fit()
        except Exception:
            pass

    times = []
    model = None
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        try:
            model = _fit()
            times.append(time.perf_counter() - t0)
        except Exception as e:
            return {"success": False, "error": str(e)}

    return {
        "success": True,
        "mean_time": float(np.mean(times)),
        "deviance": float(model.g_dev),
        "mu_coef": [float(v) for v in np.asarray(model.coefficients["mu"])],
    }


def _time_r(dist: str, data: dict) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        csv_path = f.name
        w = csv.writer(f)
        w.writerow(list(data.keys()))
        for row in zip(*data.values()):
            w.writerow(row)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".R", delete=False) as f:
        f.write(_R_SCRIPT)
        r_path = f.name

    try:
        t0 = time.perf_counter()
        res = subprocess.run(
            ["Rscript", r_path, csv_path, dist, str(N_REPEATS)],
            capture_output=True, text=True, timeout=300,
        )
        wall_elapsed = time.perf_counter() - t0

        if res.returncode != 0:
            return {"success": False, "error": res.stderr.strip()[:200]}
        lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
        if not lines:
            return {"success": False, "error": "no output"}
        parsed = json.loads(lines[-1])
        if not parsed.get("success"):
            return {"success": False, "error": "R did not converge"}

        return {
            "success": True,
            "mean_time": float(parsed["mean_time"]),
            "median_time": float(parsed.get("median_time", parsed["mean_time"])),
            "wall_time": wall_elapsed,
            "deviance": float(parsed["deviance"]),
            "mu_coef": list(parsed["mu_coef"]),
            "sigma_fv_mean": parsed.get("sigma_fv_mean"),
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "R timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        Path(csv_path).unlink(missing_ok=True)
        Path(r_path).unlink(missing_ok=True)


def _time_ondil(dist: str, data: dict) -> dict:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        csv_path = f.name
        w = csv.writer(f)
        w.writerow(list(data.keys()))
        for row in zip(*data.values()):
            w.writerow(row)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(_ONDIL_SCRIPT)
        py_path = f.name

    try:
        t0 = time.perf_counter()
        res = subprocess.run(
            [sys.executable, py_path, csv_path, dist],
            capture_output=True, text=True, timeout=300,
        )
        wall = time.perf_counter() - t0
        if res.returncode != 0:
            return {"success": False, "error": res.stderr.strip()[:200]}
        lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
        if not lines:
            return {"success": False, "error": "no output"}
        parsed = json.loads(lines[-1])
        return parsed
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "ondil timeout"}
    except Exception as e:
        return {"success": False, "error": str(e)}
    finally:
        Path(csv_path).unlink(missing_ok=True)
        Path(py_path).unlink(missing_ok=True)


def _check_r() -> bool:
    try:
        r = subprocess.run(
            ["Rscript", "-e", "suppressMessages(library(gamlss));cat('ok')"],
            capture_output=True, text=True, timeout=30,
        )
        return r.returncode == 0 and "ok" in r.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _check_ondil() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-c", "import ondil; print('ok')"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode == 0 and "ok" in r.stdout
    except Exception:
        return False


# ── report ────────────────────────────────────────────────────────────────────

def _report(rows: list[dict], output_path: Path, r_ok: bool, ondil_ok: bool) -> None:
    lines: list[str] = []
    a = lines.append

    a("# Three-Way Comparison: OmniLSS vs R gamlss vs ondil")
    a("")
    a(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    a(f"**R available**: {r_ok} | **ondil available**: {ondil_ok}")
    a("")
    a("## Methodology")
    a("")
    a("- **OmniLSS**: JAX JIT warm-up before timing; `jax.block_until_ready()` for sync.")
    a("- **R gamlss**: fresh Rscript subprocess per test; one untimed warm-up inside R.")
    a("- **ondil**: fresh Python subprocess per test; one untimed warm-up.")
    a("- Formula: `y ~ x1` for all tools.")
    a("- Distributions: NO (Normal), GA (Gamma), NBI (Negative Binomial) — supported by all.")
    a("")
    a("---")
    a("")
    a("## Results")
    a("")

    by_dist: dict[str, list] = {}
    for r in rows:
        by_dist.setdefault(r["dist"], []).append(r)

    for dist in DISTRIBUTIONS:
        dist_rows = by_dist.get(dist, [])
        if not dist_rows:
            continue
        a(f"### {dist}")
        a("")

        # Speedup summary
        speedups_r = [r["speedup_r"] for r in dist_rows if r.get("speedup_r")]
        speedups_ondil = [r["speedup_ondil"] for r in dist_rows if r.get("speedup_ondil")]
        if speedups_r:
            a(f"- vs R gamlss: mean **{np.mean(speedups_r):.1f}×** faster "
              f"(range {np.min(speedups_r):.1f}–{np.max(speedups_r):.1f}×)")
        if speedups_ondil:
            a(f"- vs ondil: mean **{np.mean(speedups_ondil):.1f}×** "
              f"({'faster' if np.mean(speedups_ondil) > 1 else 'slower'})")
        a("")

        # Table
        headers = ["n", "OmniLSS (s)", "R gamlss (s)", "ondil (s)",
                   "vs R", "vs ondil", "Dev diff (vs R)"]
        a("| " + " | ".join(headers) + " |")
        a("|" + "|".join(["---"] * len(headers)) + "|")

        for r in sorted(dist_rows, key=lambda x: x["n"]):
            py_t = f"{r['omnilss_time']:.4f}" if r.get("omnilss_time") else "—"
            r_t  = f"{r['r_time']:.4f}"       if r.get("r_time")       else "—"
            o_t  = f"{r['ondil_time']:.4f}"   if r.get("ondil_time")   else "—"
            sp_r = f"{r['speedup_r']:.1f}×"   if r.get("speedup_r")   else "—"
            sp_o = f"{r['speedup_ondil']:.1f}×" if r.get("speedup_ondil") else "—"
            dd   = f"{r['dev_diff']:.2e}"      if r.get("dev_diff") is not None else "—"
            a(f"| {r['n']:,} | {py_t} | {r_t} | {o_t} | {sp_r} | {sp_o} | {dd} |")
        a("")

    a("---")
    a("")
    a("## Summary")
    a("")
    all_r = [r["speedup_r"] for r in rows if r.get("speedup_r")]
    all_o = [r["speedup_ondil"] for r in rows if r.get("speedup_ondil")]
    if all_r:
        a(f"**OmniLSS vs R gamlss**: mean {np.mean(all_r):.1f}× faster "
          f"(range {np.min(all_r):.1f}–{np.max(all_r):.1f}×)")
    if all_o:
        a(f"**OmniLSS vs ondil**: mean {np.mean(all_o):.1f}× "
          f"({'faster' if np.mean(all_o) > 1 else 'slower for batch'})")
    a("")
    a("**Key takeaways:**")
    a("- R gamlss timings use internal `proc.time()[[\"elapsed\"]]` over repeated fits after warm-up.")
    a("- ondil uses `equation={0: 'all', 1: 'intercept'}` to match `mu ~ x1, sigma ~ 1` (online/streaming engine vs OmniLSS batch engine).")
    dev_diffs = [float(r["dev_diff"]) for r in rows if r.get("dev_diff") is not None]
    coef_diffs = [float(r["mu_coef_diff"]) for r in rows if r.get("mu_coef_diff") is not None]
    if dev_diffs:
        max_dd = max(dev_diffs)
        max_cd = max(coef_diffs) if coef_diffs else float("nan")
        verdict = "PASS (< 1e-3)" if max_dd < 1e-3 else "EXCEEDED (>= 1e-3)"
        a(f"- Verified numerical parity vs R: max deviance diff = {max_dd:.2e} ({verdict}), max |coef diff| = {max_cd:.2e}")
    else:
        a("- Numerical parity vs R: not measured (`--no-r` or R unavailable).")
    a("")
    a("---")
    a("*Report generated by OmniLSS three-way comparison benchmark*")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved → {output_path}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Three-way benchmark: OmniLSS vs R vs ondil")
    parser.add_argument("--no-r",     action="store_true")
    parser.add_argument("--no-ondil", action="store_true")
    parser.add_argument("--quick",    action="store_true", help="n=1000 only")
    parser.add_argument("--out-dir",  type=Path, default=None, help="Base directory for raw/ and reports/ outputs")
    args = parser.parse_args()

    data_sizes = QUICK_DATA_SIZES if args.quick else DATA_SIZES

    print("Checking tool availability...")
    r_ok     = False if args.no_r     else _check_r()
    ondil_ok = False if args.no_ondil else _check_ondil()
    print(f"  R gamlss : {'✓' if r_ok else '✗'}")
    print(f"  ondil    : {'✓' if ondil_ok else '✗'}")
    print()

    total = len(DISTRIBUTIONS) * len(data_sizes)
    rows: list[dict] = []
    done = 0

    for dist in DISTRIBUTIONS:
        print(f"[{dist}]")
        for n in data_sizes:
            done += 1
            data = _gen(dist, n)
            print(f"  ({done:2d}/{total}) n={n:7,}", end="  ", flush=True)

            row: dict = {"dist": dist, "n": n}

            # OmniLSS
            py = _time_omnilss(dist, data, N_REPEATS)
            if py["success"]:
                row["omnilss_time"] = py["mean_time"]
                row["omnilss_dev"]  = py.get("deviance")
                row["omnilss_coef"] = py.get("mu_coef")
                print(f"OmniLSS={py['mean_time']:.4f}s", end="  ")
            else:
                print(f"OmniLSS=FAIL({py.get('error','?')[:30]})", end="  ")

            # R
            if r_ok:
                r = _time_r(dist, data)
                if r["success"]:
                    row["r_time"] = r["mean_time"]
                    row["r_dev"]  = r.get("deviance")
                    row["r_coef"] = r.get("mu_coef")
                    if row.get("omnilss_time") and row.get("r_time"):
                        row["speedup_r"] = row["r_time"] / row["omnilss_time"]
                    if row.get("omnilss_dev") is not None and row.get("r_dev") is not None:
                        row["dev_diff"] = abs(row["omnilss_dev"] - row["r_dev"])
                    if row.get("omnilss_coef") is not None and row.get("r_coef") is not None:
                        row["mu_coef_diff"] = float(
                            np.max(np.abs(np.asarray(row["omnilss_coef"]) - np.asarray(row["r_coef"])))
                        )
                    print(f"R={r['mean_time']:.4f}s ({row.get('speedup_r', 0):.1f}×)", end="  ")
                else:
                    print(f"R=FAIL", end="  ")

            # ondil
            if ondil_ok:
                o = _time_ondil(dist, data)
                if o.get("success"):
                    row["ondil_time"] = o["mean_time"]
                    if row.get("omnilss_time") and row.get("ondil_time"):
                        row["speedup_ondil"] = row["ondil_time"] / row["omnilss_time"]
                    print(f"ondil={o['mean_time']:.4f}s", end="")
                else:
                    print(f"ondil=FAIL({o.get('error','?')[:20]})", end="")

            rows.append(row)
            print()
        print()

    # Save JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_results = args.out_dir if args.out_dir is not None else (Path(__file__).parent / "results")
    raw_dir = base_results / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    json_path = raw_dir / f"three_way_{timestamp}.json"
    json_path.write_text(json.dumps({"timestamp": timestamp, "rows": rows}, indent=2))
    print(f"Raw results → {json_path}")

    # Generate report
    reports_dir = base_results / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"three_way_comparison_{timestamp}.md"
    _report(rows, report_path, r_ok, ondil_ok)

    return 0


if __name__ == "__main__":
    sys.exit(main())
