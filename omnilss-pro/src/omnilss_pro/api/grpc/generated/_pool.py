# SPDX-License-Identifier: LicenseRef-OmniLSS-Commercial
"""Private descriptor pool for ``omnilss_pro``'s generated gRPC stubs.

``omnilss`` (core) and ``omnilss-pro`` each ship generated modules for the very
same ``.proto`` files (``capability.proto`` …).  Both copies used to register
themselves in ``google.protobuf.descriptor_pool.Default()``; importing both
packages inside one process therefore raised::

    TypeError: Couldn't build proto file into descriptor pool:
               duplicate file name capability.proto

That made the two packages mutually exclusive even though a user may
legitimately drive a core server from the pro client in a single notebook or
pytest process.

Registering this package's copies in a **private** pool keeps both importable
side by side.  Wire format is unaffected: the serialized ``FileDescriptorProto``
bytes are identical, only the in-process symbol table is separate.

``tools/gen_pro_grpc_stubs.py`` rewrites the generated files to call
:func:`descriptor_pool` instead of ``Default()``; do not hand-edit generated
modules.
"""

from __future__ import annotations

from google.protobuf import descriptor_pool as _descriptor_pool

_PRIVATE_POOL = _descriptor_pool.DescriptorPool()


def descriptor_pool() -> "_descriptor_pool.DescriptorPool":
    """Return the descriptor pool private to ``omnilss_pro``'s stubs."""

    return _PRIVATE_POOL


__all__ = ["descriptor_pool"]
