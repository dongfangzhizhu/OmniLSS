# SPDX-License-Identifier: GPL-3.0-or-later
"""WP-2.4 tests: vertical industry showcases (actuarial, growth curves, energy) and JOSS manuscript."""

from __future__ import annotations

from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from showcase_actuarial_pricing import run_actuarial_showcase  # noqa: E402
from showcase_growth_and_energy import run_growth_and_energy_showcase  # noqa: E402


def test_actuarial_pricing_showcase_runs_and_quantifies_tail_risk() -> None:
    res = run_actuarial_showcase(seed=42, fast=True)
    assert res["frequency_nbi"]["converged"]
    assert res["severity_ga"]["converged"]

    z_cmp = res["zero_adjusted_comparison"]
    assert set(z_cmp) == {"ZAGA", "ZAIG"}
    assert z_cmp["ZAGA"]["weight"] > 0.9

    tr = res["tail_risk"]
    assert 0.0 < tr["mean_loss"] < tr["var_95"] < tr["var_99"] <= tr["es_99"]
    assert tr["xl_pure_premium"] > 0.0

    bh = res["bayesian_severity_hmc"]
    assert 0.3 <= bh["accept_rate"] <= 0.99
    lo, hi = bh["veh_power_ci95"]
    assert lo < bh["veh_power_mean"] < hi

    wd = res["wide_deep_telematics"]
    assert wd["best_val_nll"] <= wd["stage1_val_nll"] + 0.05


def test_growth_curves_and_energy_panel_showcase() -> None:
    res = run_growth_and_energy_showcase(seed=42, fast=True)

    gc = res["growth_curves"]
    assert set(gc["bct_bcpe_comparison"]) == {"BCT", "BCPE"}
    assert gc["centile_monotone"] is True
    assert 0.65 <= gc["empirical_cov_80"] <= 0.92
    assert 0.85 <= gc["empirical_cov_94"] <= 0.99
    assert 12.0 < gc["median_bmi_10yr"] < 30.0

    ep = res["energy_panel"]
    assert ep["converged_pct"] == 100.0
    assert 0.50 <= ep["padding_efficiency"] <= 1.0
    assert 0.60 <= ep["holdout_cov_80"] <= 0.95
    assert ep["holdout_mae"] > 0.0


def test_joss_paper_frontmatter_sections_and_bib_citations() -> None:
    paper_md = REPO_ROOT / "paper" / "paper.md"
    paper_cn = REPO_ROOT / "paper" / "paper_cn.md"
    paper_bib = REPO_ROOT / "paper" / "paper.bib"
    show_en = REPO_ROOT / "docs" / "tutorials" / "tutorial-industry-showcases.md"
    show_cn = REPO_ROOT / "docs" / "tutorials" / "tutorial-industry-showcases_cn.md"

    for p in (paper_md, paper_cn, paper_bib, show_en, show_cn):
        assert p.is_file(), f"Missing WP-2.4 artifact: {p}"

    md_text = paper_md.read_text(encoding="utf-8")
    assert md_text.startswith("---\n"), "JOSS paper.md must start with YAML frontmatter"
    yaml_end = md_text.index("\n---\n", 4)
    frontmatter = md_text[4:yaml_end]
    for required_key in ("title:", "tags:", "authors:", "affiliations:", "bibliography:"):
        assert required_key in frontmatter

    for heading in (
        "# Summary",
        "# Statement of Need",
        "# Software Architecture and Methodology",
        "# Validation and Benchmarking",
        "# Vertical Domain Applications",
        "# References",
    ):
        assert heading in md_text, f"Missing heading in paper.md: {heading}"

    bib_text = paper_bib.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([a-zA-Z0-9_:-]+),", bib_text))
    cited_keys = set(re.findall(r"@([a-zA-Z0-9_:-]+)", md_text[yaml_end:]))
    assert cited_keys, "Expected citations in paper.md"
    missing = cited_keys - bib_keys
    assert not missing, f"Citations missing from paper.bib: {sorted(missing)}"
