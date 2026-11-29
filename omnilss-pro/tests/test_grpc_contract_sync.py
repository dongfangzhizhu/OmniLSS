# SPDX-License-Identifier: GPL-3.0-or-later
"""The pro gRPC contract must stay in sync with the core one.

Two regressions are covered here, both found during the 2026-11-30 audit:

1. ``omnilss-pro``'s private stub copy had drifted from
   ``omnilss/src/omnilss/api/grpc/proto/capability.proto``: it was missing
   ``AuditModels``, ``CleanupUnhealthyModels`` and ``Metrics``, so the pro
   client could not call RPCs the core server already serves.
2. Both packages registered ``capability.proto`` (and friends) in the *default*
   protobuf descriptor pool, so importing the core stubs after the pro stubs
   raised ``TypeError: duplicate file name capability.proto``.  A user driving a
   core server from the pro client in one process hit this immediately.

Regenerate the pro copy with ``python tools/gen_pro_grpc_stubs.py``.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PRO_SRC = REPO_ROOT / "omnilss-pro" / "src"
CORE_SRC = REPO_ROOT / "omnilss" / "src"
for _candidate in (PRO_SRC, CORE_SRC):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

EXPECTED_CAPABILITY_RPCS = {
    "CapabilityMatrix",
    "RouteCapability",
    "Version",
    "Health",
    "AuditModels",
    "CleanupUnhealthyModels",
    "Metrics",
}


def test_pro_capability_stub_exposes_every_core_rpc() -> None:
    capability_pb2 = importlib.import_module(
        "omnilss_pro.api.grpc.generated.capability_pb2"
    )
    service = capability_pb2.DESCRIPTOR.services_by_name["CapabilityService"]
    assert set(service.methods_by_name) == EXPECTED_CAPABILITY_RPCS


def test_pro_and_core_generated_modules_coexist_in_one_process() -> None:
    """Importing both stub copies must not collide in the descriptor pool."""

    pro_module = importlib.import_module("omnilss_pro.api.grpc.generated.capability_pb2")
    # Default pool already holds ``capability.proto`` from the pro copy path; the
    # core copy lives in its own module but the *file name* is the same.
    core_module = importlib.import_module("omnilss.api.grpc.generated.capability_pb2")

    assert pro_module.DESCRIPTOR.name == core_module.DESCRIPTOR.name
    assert pro_module.CapabilityMatrixRequest().SerializeToString() == (
        core_module.CapabilityMatrixRequest().SerializeToString()
    )


def test_pro_stub_files_are_not_hand_edited() -> None:
    """``generated/*_pb2.py`` must call the private pool, not ``Default()``."""

    generated = PRO_SRC / "omnilss_pro" / "api" / "grpc" / "generated"
    for name in ("capability", "fit", "predict", "sample"):
        text = (generated / f"{name}_pb2.py").read_text(encoding="utf-8")
        assert "_pool.descriptor_pool().AddSerializedFile" in text, name
        assert "_descriptor_pool.Default().AddSerializedFile" not in text, name


def test_pro_protos_match_the_core_protos() -> None:
    core_proto = CORE_SRC / "omnilss" / "api" / "grpc" / "proto"
    pro_proto = PRO_SRC / "omnilss_pro" / "api" / "grpc" / "proto"
    for name in ("capability", "fit", "predict", "sample"):
        core = (core_proto / f"{name}.proto").read_bytes().replace(b"\r\n", b"\n")
        pro = (pro_proto / f"{name}.proto").read_bytes().replace(b"\r\n", b"\n")
        assert pro == core, f"{name}.proto drifted from the core contract"


@pytest.mark.skipif(
    importlib.util.find_spec("grpc_tools") is None,
    reason="grpc_tools not installed; cannot regenerate for the freshness check",
)
def test_generated_stubs_are_reproducible() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "gen_pro_grpc_stubs.py"), "--check"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
