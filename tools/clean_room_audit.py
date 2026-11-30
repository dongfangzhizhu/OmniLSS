# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean-room boundary auditor for OmniLSS Core and OmniLSS Pro.

Verifies two architectural guarantees:

1. Core pure-JAX modules never import legacy GPL-ported R compatibility modules.
2. Commercial ``omnilss-pro`` modules never import ``omnilss`` directly,
   communicating strictly over the gRPC IPC boundary.

License status (2026-12-01): route C was chosen.  The public library stays
``GPL-3.0-or-later`` (``omnilss/pyproject.toml``) and ``omnilss-pro`` is a
separate commercial distribution reached over gRPC.  The Apache-2.0 clean-room
split is **not being pursued**; ``CLEAN_ROOM_CORE_MODULES`` below is retained
only as the measured candidate set in the abandoned evaluation, not as an
unfulfilled promise or evidence that an Apache-2.0 core exists.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

CLEAN_ROOM_CORE_MODULES: tuple[str, ...] = (
    "omnilss/src/omnilss/algorithms/jax_rs_core.py",
    "omnilss/src/omnilss/algorithms/jax_rs_batch.py",
    "omnilss/src/omnilss/algorithms/jax_family_specs.py",
    "omnilss/src/omnilss/algorithms/jax_flagship_specs.py",
    "omnilss/src/omnilss/smoothers/bsplines.py",
    "omnilss/src/omnilss/smoothers/penalties.py",
    "omnilss/src/omnilss/api/http/job_queue.py",
)

FORBIDDEN_LEGACY_IMPORT_PREFIXES: tuple[str, ...] = (
    "dpqr_functions",
    "distributions_b",
    "distributions_boxcox",
    "distributions_dbi",
    "distributions_dburr12",
    "distributions_generalisedpoisson",
    "distributions_gen_skeleton",
    "distributions_gp",
    "distributions_o_alias",
    "distributions_zero_alias",
    "HistDist",
    "gamlssVGD",
    "quantSheets",
    "centilesPLOT",
    "worm_plot",
    "acfResid",
    "bucket_plot",
    "stepGAIC",
)


def _extract_imports(source_path: Path, package_root: str) -> list[dict[str, Any]]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    items: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                items.append(
                    {
                        "module": alias.name,
                        "line": int(node.lineno),
                        "relative": False,
                    }
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            resolved = mod
            if node.level > 0:
                resolved = f"{'.' * node.level}{mod}"
            items.append(
                {
                    "module": resolved,
                    "line": int(node.lineno),
                    "relative": node.level > 0,
                    "raw_module": mod,
                    "package_root": package_root,
                }
            )
    return items


def _matches_forbidden_legacy(module_name: str) -> str | None:
    stripped = module_name.lstrip(".")
    parts = [p for p in stripped.split(".") if p]
    if not parts:
        return None
    for part in parts:
        for prefix in FORBIDDEN_LEGACY_IMPORT_PREFIXES:
            if part == prefix or part.startswith(prefix):
                return prefix
    if parts[0] == "omnilss" and len(parts) > 1:
        for prefix in FORBIDDEN_LEGACY_IMPORT_PREFIXES:
            if parts[1] == prefix or parts[1].startswith(prefix):
                return prefix
    return None


def _imports_omnilss(item: dict[str, Any]) -> bool:
    mod = item["module"]
    if not item["relative"]:
        return mod == "omnilss" or mod.startswith("omnilss.")
    raw = str(item.get("raw_module", ""))
    return raw == "omnilss" or raw.startswith("omnilss.")


def run_audit(repo_root: Path | None = None) -> dict[str, Any]:
    """Run AST clean-room checks on Core JAX modules and ``omnilss-pro``."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[1]
    violations: list[dict[str, Any]] = []
    checked_core: list[str] = []
    checked_pro: list[str] = []

    for rel in CLEAN_ROOM_CORE_MODULES:
        path = root / rel
        if not path.is_file():
            violations.append(
                {
                    "scope": "core",
                    "file": rel,
                    "line": 0,
                    "reason": "missing clean-room core module",
                }
            )
            continue
        checked_core.append(rel)
        for item in _extract_imports(path, "omnilss"):
            matched = _matches_forbidden_legacy(item["module"])
            if matched is not None:
                violations.append(
                    {
                        "scope": "core",
                        "file": rel,
                        "line": item["line"],
                        "import": item["module"],
                        "reason": f"forbidden legacy GPL import prefix '{matched}'",
                    }
                )

    pro_root = root / "omnilss-pro" / "src" / "omnilss_pro"
    if not pro_root.is_dir():
        violations.append(
            {
                "scope": "pro",
                "file": "omnilss-pro/src/omnilss_pro",
                "line": 0,
                "reason": "missing omnilss-pro source directory",
            }
        )
    else:
        for py_file in sorted(pro_root.rglob("*.py")):
            rel_pro = py_file.relative_to(root).as_posix()
            checked_pro.append(rel_pro)
            for item in _extract_imports(py_file, "omnilss_pro"):
                if _imports_omnilss(item):
                    violations.append(
                        {
                            "scope": "pro",
                            "file": rel_pro,
                            "line": item["line"],
                            "import": item["module"],
                            "reason": "omnilss-pro must not import omnilss directly",
                        }
                    )

    return {
        "ok": len(violations) == 0,
        "checked_core_count": len(checked_core),
        "checked_pro_count": len(checked_pro),
        "checked_core": checked_core,
        "checked_pro": checked_pro,
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit clean-room import boundaries.")
    parser.add_argument("--json", action="store_true", help="Emit JSON audit report.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root path.")
    args = parser.parse_args(argv)
    report = run_audit(args.repo_root)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "FAILED"
        print(
            f"clean-room audit: {status} "
            f"(core={report['checked_core_count']}, pro={report['checked_pro_count']}, "
            f"violations={len(report['violations'])})"
        )
        for v in report["violations"]:
            print(f"  - [{v['scope']}] {v['file']}:{v['line']} {v['reason']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
