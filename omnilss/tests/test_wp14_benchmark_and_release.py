"""Tests for WP-1.4: R vs OmniLSS benchmark runner, doc/mkdocs integrity, and v0.1 packaging."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def test_wp14_benchmark_smoke_cli(tmp_path: Path) -> None:
    bench_script = _REPO_ROOT / "benchmarks" / "wp14_r_vs_omnilss_benchmark.py"
    assert bench_script.is_file()

    proc = subprocess.run(
        [
            sys.executable,
            str(bench_script),
            "--quick",
            "--no-r",
            "--out-dir",
            str(tmp_path),
            "--n-reps",
            "1",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0

    json_file = tmp_path / "wp14-r-vs-omnilss-benchmark.json"
    md_file = tmp_path / "wp14-r-vs-omnilss-benchmark.md"
    assert json_file.is_file() and md_file.is_file()

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "wp14-r-vs-omnilss"
    assert "jax_backend" in payload["environment"]
    assert len(payload["single_model"]) == 4  # (NO, GA) x (500, 2000)
    assert all(row["rs_converged"] and row["jax_converged"] for row in payload["single_model"])
    assert all(row["rs_vs_jax_ddev"] < 1e-2 for row in payload["single_model"])
    assert len(payload["panel_batch"]) == 4  # (NO, GA) x (32, 64)
    assert all(row["vmap_converged"] == row["k_models"] for row in payload["panel_batch"])


def test_published_wp14_benchmark_artifact_integrity() -> None:
    json_path = _REPO_ROOT / "docs" / "benchmarks" / "wp14-r-vs-omnilss-benchmark.json"
    md_path = _REPO_ROOT / "docs" / "benchmarks" / "wp14-r-vs-omnilss-benchmark.md"
    assert json_path.is_file() and md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    env = payload["environment"]
    assert "cpu_count" in env and "jax_version" in env
    assert len(payload["single_model"]) >= 12
    assert len(payload["panel_batch"]) >= 4

    # Verify RS deviance parity against live R across all benchmarked single-model rows
    r_rows = [r for r in payload["single_model"] if "rs_abs_ddev_vs_r" in r]
    if r_rows:
        assert all(r["rs_abs_ddev_vs_r"] < 0.05 for r in r_rows)
    batch_r_rows = [r for r in payload["panel_batch"] if "mean_abs_deviance_diff_vs_r" in r]
    if batch_r_rows:
        assert all(r["mean_abs_deviance_diff_vs_r"] < 0.05 for r in batch_r_rows)


def test_docs_and_mkdocs_navigation_links_exist() -> None:
    mkdocs_path = _REPO_ROOT / "mkdocs.yml"
    assert mkdocs_path.is_file()
    text = mkdocs_path.read_text(encoding="utf-8")

    # Parse nav YAML target paths like ": tutorials/quickstart.md" or ": ../CONTRIBUTING.md"
    nav_section = text.split("nav:", 1)[1]
    targets = re.findall(r":\s+([^\s]+\.md)\s*$", nav_section, flags=re.MULTILINE)
    assert len(targets) >= 20
    # Absolute URLs (e.g. CHANGELOG/CONTRIBUTING hosted on GitHub) are valid
    # mkdocs nav entries and must not be resolved under docs/.
    missing = [
        rel
        for rel in targets
        if "://" not in rel and not (_REPO_ROOT / "docs" / rel).is_file()
    ]
    assert not missing, f"Broken mkdocs nav paths: {missing}"


def test_package_metadata_and_readme_sync() -> None:
    pyproject_text = (_REPO_ROOT / "omnilss" / "pyproject.toml").read_text(encoding="utf-8")
    ver_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, flags=re.MULTILINE)
    assert ver_match is not None
    from omnilss._version import PACKAGE_VERSION

    assert ver_match.group(1) == PACKAGE_VERSION
    assert (_REPO_ROOT / "omnilss" / "src" / "omnilss" / "py.typed").is_file()

    pkg_readme = (_REPO_ROOT / "omnilss" / "README.md").read_text(encoding="utf-8")
    assert "30-day architecture stabilization" not in pkg_readme
    assert "80+ Distribution Families" not in pkg_readme
    assert "146 Registered Distribution Families" in pkg_readme
    assert "JAXDistribution" in pkg_readme

    root_readme_cn = (_REPO_ROOT / "README_cn.md").read_text(encoding="utf-8")
    assert "完整中文翻译将在后续文档本地化工作中补齐" not in root_readme_cn
    assert "WP-1.4" in root_readme_cn
