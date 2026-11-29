# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate ``omnilss_pro``'s private gRPC stub copies from the core protos.

Background: ``omnilss-pro`` deliberately keeps its own copy of the gRPC contract
so that the client depends on ``grpcio`` alone (see ``client.py``).  That copy
had drifted: ``capability.proto`` was missing ``AuditModels``,
``CleanupUnhealthyModels`` and ``Metrics``, so the pro client could not call
three RPCs the core server already exposes.

This tool is the single, reproducible way to refresh the copy:

1. copy every ``.proto`` from ``omnilss/src/omnilss/api/grpc/proto`` into
   ``omnilss-pro/src/omnilss_pro/api/grpc/proto``;
2. run ``grpc_tools.protoc`` into ``omnilss-pro/.../generated``;
3. rewrite ``_descriptor_pool.Default()`` to the package-private pool
   (``generated/_pool.py``) so both packages can be imported in one process.

Usage::

    python tools/gen_pro_grpc_stubs.py            # regenerate
    python tools/gen_pro_grpc_stubs.py --check    # fail if out of date
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CORE_PROTO = ROOT / "omnilss" / "src" / "omnilss" / "api" / "grpc" / "proto"
PRO_PROTO = ROOT / "omnilss-pro" / "src" / "omnilss_pro" / "api" / "grpc" / "proto"
PRO_GENERATED = ROOT / "omnilss-pro" / "src" / "omnilss_pro" / "api" / "grpc" / "generated"

PROTO_NAMES = ("capability", "fit", "predict", "sample")

_ORIGINAL = "DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile("
_PATCHED = "DESCRIPTOR = _pool.descriptor_pool().AddSerializedFile("
_POOL_IMPORT_ANCHOR = "from google.protobuf import descriptor_pool as _descriptor_pool\n"
_POOL_IMPORT = _POOL_IMPORT_ANCHOR + "\nfrom . import _pool\n"
_FLAT_IMPORT = re.compile(r"^import (\w+_pb2) as (\w+)$", re.MULTILINE)


def _normalized(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def _patch_pool(text: str) -> str:
    if _PATCHED in text:
        return text
    if _ORIGINAL not in text:
        raise SystemExit(
            f"generated module does not contain the expected descriptor line: {text[:200]!r}"
        )
    text = text.replace(_ORIGINAL, _PATCHED)
    if _POOL_IMPORT_ANCHOR not in text:
        raise SystemExit("generated module is missing the descriptor_pool import")
    return text.replace(_POOL_IMPORT_ANCHOR, _POOL_IMPORT, 1)


def _patch_grpc_imports(text: str) -> str:
    """Make flat ``import x_pb2`` lines package-relative.

    protoc emits a top-level ``import capability_pb2 as capability__pb2`` when
    the proto is compiled from a flat directory; the generated modules live in
    a package, so the import has to be ``from . import ...`` (this is what the
    already-committed stubs use).
    """

    return _FLAT_IMPORT.sub(r"from . import \1 as \2", text)


def _generate(target: Path) -> None:
    from grpc_tools import protoc  # imported lazily so --check stays light

    for name in PROTO_NAMES:
        code = protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{CORE_PROTO}",
                f"--python_out={target}",
                f"--grpc_python_out={target}",
                f"{name}.proto",
            ]
        )
        if code != 0:
            raise SystemExit(f"protoc failed for {name}.proto (exit {code})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the pro copy matches a fresh regeneration; write nothing",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        _generate(out)
        patched = {
            name: _patch_pool((out / f"{name}_pb2.py").read_text()) for name in PROTO_NAMES
        }
        grpc_patched = {
            name: _patch_grpc_imports((out / f"{name}_pb2_grpc.py").read_text())
            for name in PROTO_NAMES
        }

        if args.check:
            problems: list[str] = []
            for name in PROTO_NAMES:
                proto_path = PRO_PROTO / f"{name}.proto"
                if not proto_path.exists() or _normalized(proto_path) != _normalized(
                    CORE_PROTO / f"{name}.proto"
                ):
                    problems.append(f"{proto_path.relative_to(ROOT)} is out of date")
                stub = PRO_GENERATED / f"{name}_pb2.py"
                if not stub.exists() or _normalized(stub) != patched[name].encode():
                    problems.append(f"{stub.relative_to(ROOT)} is out of date")
                grpc_stub = PRO_GENERATED / f"{name}_pb2_grpc.py"
                if not grpc_stub.exists() or _normalized(grpc_stub) != grpc_patched[
                    name
                ].encode():
                    problems.append(f"{grpc_stub.relative_to(ROOT)} is out of date")
            if problems:
                for problem in problems:
                    print(f"STALE: {problem}")
                print("run: python tools/gen_pro_grpc_stubs.py")
                return 1
            print("omnilss-pro gRPC stubs are in sync with the core protos")
            return 0

        for name in PROTO_NAMES:
            shutil.copyfile(CORE_PROTO / f"{name}.proto", PRO_PROTO / f"{name}.proto")
            (PRO_GENERATED / f"{name}_pb2.py").write_text(patched[name], newline="\n")
            (PRO_GENERATED / f"{name}_pb2_grpc.py").write_text(
                grpc_patched[name], newline="\n"
            )
            print(f"regenerated {name}_pb2.py / {name}_pb2_grpc.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
