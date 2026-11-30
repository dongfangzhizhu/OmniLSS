"""Both shipped images must pin the same Python base digest.

A floating ``python:3.11-slim`` tag makes "the same base image" a claim that
cannot be reproduced: the digest changes under us on every upstream rebuild.
The digest itself was resolved from the OCI index on 2026-12-01; this test only
guards that the pin exists, is well formed and is identical on both sides of
the Core/Pro boundary -- it does not pretend to re-resolve the registry.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ("omnilss-server/Dockerfile", "omnilss-pro/Dockerfile")
FROM_PINNED = re.compile(
    r"^FROM python:3\.11-slim@sha256:([0-9a-f]{64})\s*$", re.MULTILINE
)


def test_all_images_pin_the_same_base_digest() -> None:
    digests: dict[str, str] = {}
    for relative in IMAGES:
        text = (ROOT / relative).read_text(encoding="utf-8")
        matches = FROM_PINNED.findall(text)
        assert len(matches) == 1, (
            f"{relative} must have exactly one pinned python:3.11-slim FROM, "
            f"found {len(matches)}"
        )
        assert not re.search(r"^FROM python:3\.11-slim\s*$", text, re.MULTILINE), (
            f"{relative} still has a floating base tag"
        )
        digests[relative] = matches[0]

    assert len(set(digests.values())) == 1, (
        f"Core and Pro must build on the same base image: {digests}"
    )
