# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for P6-2 GPU/CPU parity harness and committed benchmark artifact (D2.288/D1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "omnilss" / "src"))
sys.path.insert(0, str(REPO / "tools"))

import p6_gpu_parity as p6  # noqa: E402


def test_p6_gpu_parity_artifact_exists_and_passes():
    assert p6.DEFAULT_OUT.is_file()
    assert p6.DEFAULT_OUT.with_suffix(".md").is_file()
    art = json.loads(p6.DEFAULT_OUT.read_text(encoding="utf-8"))
    assert art["schema_version"] == p6.SCHEMA_VERSION
    assert art["counts"]["admitted_families"] == 22
    assert art["counts"]["cpu_all_finite"] is True
    assert art["verdict"]["harness_ok"] is True
    if art["hardware"]["gpu_available"]:
        assert art["counts"]["gpu_parity_ok"] is True
        assert art["counts"]["worst_gpu_cpu_diff"] <= p6.PARITY_ATOL
    assert art["benchmarks"]["bessel_native"]["max_abs_diff"] <= 1e-11
    for fam in ("NO", "GA", "PO"):
        row = art["benchmarks"]["rs_jax"][fam]
        assert row["converged"] is True
        assert row["rs_jax_vs_rs_dev_rel"] <= 1e-3
