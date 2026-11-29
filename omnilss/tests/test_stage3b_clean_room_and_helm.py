# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 3B tests: clean-room core boundary audit, BCT custom_jvp parity, r-compat & Helm checks."""

from __future__ import annotations

from pathlib import Path
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from omnilss.algorithms.jax_flagship_specs import _log_student_t_cdf_pos, make_bct_spec
from omnilss.algorithms.jax_rs_core import jax_rs_fit_core


def test_clean_room_audit_reports_zero_violations() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    tools_dir = repo_root / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import clean_room_audit

    report = clean_room_audit.run_audit(repo_root)
    assert report["ok"] is True, report["violations"]
    assert report["checked_core_count"] == len(clean_room_audit.CLEAN_ROOM_CORE_MODULES)
    assert report["checked_pro_count"] >= 4


def test_bct_clean_room_custom_jvp_matches_finite_differences_and_fits() -> None:
    # Verify +pdf/pt derivative of _log_student_t_cdf_pos against finite differences
    arg = jnp.array(1.35, dtype=jnp.float64)
    df = jnp.array(6.5, dtype=jnp.float64)
    g_arg, g_df = jax.grad(_log_student_t_cdf_pos, argnums=(0, 1))(arg, df)
    eps = 1e-6
    fd_arg = (_log_student_t_cdf_pos(arg + eps, df) - _log_student_t_cdf_pos(arg - eps, df)) / (2.0 * eps)
    fd_df = (_log_student_t_cdf_pos(arg, df + eps) - _log_student_t_cdf_pos(arg, df - eps)) / (2.0 * eps)
    assert float(g_arg) > 0.0
    np.testing.assert_allclose(float(g_arg), float(fd_arg), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(g_df), float(fd_df), rtol=1e-5, atol=1e-5)

    # Verify make_bct_spec scores & fits smoothly in pure XLA
    spec = make_bct_spec()
    rng = np.random.default_rng(77)
    n = 150
    y = np.exp(1.2 + rng.normal(scale=0.25, size=n))
    X = jnp.ones((n, 1), dtype=jnp.float64)
    res = jax_rs_fit_core(jnp.asarray(y), (X, X, X, X), spec=spec, max_outer=25)
    assert res.converged is True
    assert np.isfinite(res.g_dev)


def test_helm_chart_security_and_contract() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    chart_dir = repo_root / "deploy" / "helm" / "omnilss"
    values_txt = (chart_dir / "values.yaml").read_text(encoding="utf-8")
    grpc_tpl = (chart_dir / "templates" / "grpc-deployment.yaml").read_text(encoding="utf-8")
    http_tpl = (chart_dir / "templates" / "http-deployment.yaml").read_text(encoding="utf-8")
    netpol_tpl = (chart_dir / "templates" / "networkpolicy.yaml").read_text(encoding="utf-8")

    assert "runAsNonRoot: true" in values_txt
    assert "runAsUser: 10001" in values_txt
    assert "readOnlyRootFilesystem: true" in values_txt
    assert "OMNILSS_API_TOKEN" in grpc_tpl and "OMNILSS_TLS_CA_CERT" in grpc_tpl
    assert "OMNILSS_API_TOKEN" in http_tpl and "/health" in http_tpl
    assert "kind: NetworkPolicy" in netpol_tpl
