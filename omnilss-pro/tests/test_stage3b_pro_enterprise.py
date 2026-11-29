# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Stage 3B tests for omnilss-pro mTLS client, sharded scheduler, and compliance suite."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from omnilss_pro import (
    OmniLSSCoreClient,
    PanelScheduleReport,
    PanelShardScheduler,
    compute_factor_sensitivity,
    compute_psi,
    compute_variance_attribution,
    create_lineage_manifest,
    evaluate_calibration_and_drift,
    ks_two_sample_stat,
    kupiec_pof_test,
    plan_panel_shards,
    verify_lineage_manifest,
)


def test_omnilss_pro_ast_has_zero_omnilss_imports() -> None:
    pro_root = Path(__file__).resolve().parents[1] / "src" / "omnilss_pro"
    for py_file in sorted(pro_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("omnilss.") and alias.name != "omnilss", (
                        f"Forbidden core import {alias.name} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("omnilss.") and mod != "omnilss", (
                    f"Forbidden core import {mod} in {py_file}"
                )


def test_client_mtls_validation_and_credentials() -> None:
    with pytest.raises(ValueError, match="provided together"):
        OmniLSSCoreClient(tls=True, client_cert=b"CERT")
    with pytest.raises(ValueError, match="require tls=True"):
        OmniLSSCoreClient(tls=False, client_cert=b"CERT", client_key=b"KEY")

    fake_chan = MagicMock()
    with patch("grpc.ssl_channel_credentials", return_value="CREDS") as mock_creds, patch(
        "grpc.secure_channel", return_value=fake_chan
    ) as mock_chan:
        client = OmniLSSCoreClient(
            host="core.internal",
            port=50051,
            tls=True,
            root_cert=b"CA",
            client_cert=b"CLIENT_CERT",
            client_key=b"CLIENT_KEY",
            api_token="tok",
        )
        assert client._channel is fake_chan
        mock_creds.assert_called_once_with(
            root_certificates=b"CA",
            private_key=b"CLIENT_KEY",
            certificate_chain=b"CLIENT_CERT",
        )
        mock_chan.assert_called_once_with("core.internal:50051", "CREDS")


def test_panel_shard_scheduler_balances_retries_and_falls_back() -> None:
    groups = {f"g{i}": {"x": np.arange(10 + i * 5), "y": np.arange(10 + i * 5)} for i in range(9)}
    shards = plan_panel_shards(groups, n_shards=3)
    assert len(shards) == 3
    assert sorted(gid for shard in shards for gid in shard) == sorted(groups)
    assert all(len(shard) == 3 for shard in shards)

    attempt_counts: dict[str, int] = {}

    def make_worker():
        def _work(group_id: str, payload: dict):
            attempt_counts[group_id] = attempt_counts.get(group_id, 0) + 1
            fam = payload["family"]
            if group_id == "g0" and attempt_counts[group_id] == 1:
                raise RuntimeError("transient network hiccup")
            if group_id == "g1" and fam == "SHASH":
                return {"success": False, "error": "diverged"}
            if group_id == "g2":
                return {"success": False, "error": "bad data"}
            return {
                "success": True,
                "model_id": f"m-{group_id}-{fam}",
                "deviance": 12.5,
                "iterations": 4,
                "converged": True,
            }

        return _work

    scheduler = PanelShardScheduler(
        [make_worker(), make_worker(), make_worker()],
        max_retries=1,
        retry_backoff_seconds=0.0,
        fallback_families=("NO",),
    )
    report = scheduler.fit_panel(groups, formula="y ~ x", family="SHASH")
    assert isinstance(report, PanelScheduleReport)
    assert report.total_groups == 9
    assert report.results["g0"].status == "succeeded"
    assert report.results["g0"].attempts == 2
    assert report.results["g1"].status == "degraded"
    assert report.results["g1"].family == "NO"
    assert report.results["g2"].status == "failed"
    assert report.succeeded == 7
    assert report.degraded == 1
    assert report.failed == 1


def test_compliance_attribution_sensitivity_calibration_and_lineage() -> None:
    # 1. Orthogonal variance attribution
    x = np.linspace(-2.0, 2.0, 200)
    wide = 2.0 * x
    # Sinusoid with integer periods is orthogonal to symmetric odd/even? Construct exact orthogonal projection
    raw_deep = np.sin(3.0 * np.pi * x / 2.0)
    wide_c = wide - np.mean(wide)
    deep_orth = raw_deep - np.mean(raw_deep)
    deep_orth = deep_orth - (np.dot(deep_orth, wide_c) / np.dot(wide_c, wide_c)) * wide_c
    y = wide + deep_orth

    attr = compute_variance_attribution(wide, deep_orth, y=y)
    assert attr["is_orthogonal"] is True
    assert abs(attr["wide_share"] + attr["deep_share"] - 1.0) < 1e-12
    assert attr["r2_total"] > 0.99

    # 2. Factor sensitivity
    def _predict(d):
        xv = np.asarray(d["x"], dtype=float)
        return {"mu": 3.0 * xv + 1.0, "sigma": np.full_like(xv, 0.5) + 0.1 * xv}

    sens = compute_factor_sensitivity(_predict, {"x": np.linspace(1.0, 5.0, 50)}, ["x"])
    assert abs(sens["x"]["mu_sensitivity"] - 3.0) < 1e-6
    assert abs(sens["x"]["sigma_sensitivity"] - 0.1) < 1e-6
    assert sens["x"]["var_0.99_sensitivity"] > 3.2

    # 3. Kupiec POF, calibration, and PIT drift
    rng = np.random.default_rng(123)
    n = 1000
    y_norm = rng.normal(size=n)
    q_preds = {
        0.10: np.full(n, -1.2815515655),
        0.50: np.full(n, 0.0),
        0.90: np.full(n, 1.2815515655),
        0.95: np.full(n, 1.6448536269),
    }
    good_k = kupiec_pof_test((y_norm > 1.6448536269).astype(float), alpha=0.05)
    assert good_k["passed_95"] is True
    bad_k = kupiec_pof_test(np.ones(n), alpha=0.05)
    assert bad_k["passed_95"] is False

    ref_pit = rng.uniform(0.0, 1.0, size=n)
    cur_pit_ok = rng.uniform(0.0, 1.0, size=n)
    cur_pit_shifted = np.clip(ref_pit + 0.35, 0.0, 1.0)
    cal_ok = evaluate_calibration_and_drift(
        y_norm, q_preds, reference_pit=ref_pit, current_pit=cur_pit_ok
    )
    assert cal_ok["status"] == "green"
    assert cal_ok["drift"]["psi"] < 0.1

    cal_red = evaluate_calibration_and_drift(
        y_norm, q_preds, reference_pit=ref_pit, current_pit=cur_pit_shifted
    )
    assert cal_red["status"] == "red"
    assert cal_red["drift"]["psi"] > 0.25
    assert ks_two_sample_stat(ref_pit, cur_pit_shifted)["p_value"] < 0.01
    assert compute_psi(ref_pit, cur_pit_shifted) == pytest.approx(cal_red["drift"]["psi"])

    # 4. Lineage manifest tamper detection
    manifest = create_lineage_manifest(
        model_id="mdl-001",
        family="BCT",
        formula="y ~ pb(x)",
        data_fingerprints={"train.parquet": "sha256:abc123"},
        capability_snapshot={"r_consistency": "validated"},
        audit_metrics={"crps_estimate": cal_ok["crps_estimate"]},
    )
    assert verify_lineage_manifest(manifest) is True
    tampered = {**manifest, "formula": "y ~ 1"}
    assert verify_lineage_manifest(tampered) is False
