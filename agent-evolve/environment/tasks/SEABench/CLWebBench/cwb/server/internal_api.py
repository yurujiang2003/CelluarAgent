"""Shared helpers for internal benchmark API access."""

from __future__ import annotations

from typing import Final


INTERNAL_API_HEADER_NAME: Final[str] = "X-CWB-Internal-API"
INTERNAL_API_HEADER_VALUE: Final[str] = "shopping-benchmark"


def internal_api_headers() -> dict[str, str]:
    """Headers required for internal benchmark-only API routes."""
    return {
        INTERNAL_API_HEADER_NAME: INTERNAL_API_HEADER_VALUE,
    }

