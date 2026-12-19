"""Shared async HTTP client singleton with connection pooling."""

from __future__ import annotations

import importlib.util
from typing import Optional

import httpx

_client: Optional[httpx.AsyncClient] = None


def _has_h2() -> bool:
    return importlib.util.find_spec("h2") is not None


def get_http_client() -> httpx.AsyncClient:
    """Return a lazily initialized pooled httpx.AsyncClient."""
    global _client
    if _client is None or _client.is_closed:
        limits = httpx.Limits(
            max_connections=30,
            max_keepalive_connections=15,
            keepalive_expiry=30.0,
        )
        _client = httpx.AsyncClient(
            limits=limits,
            http2=_has_h2(),
            follow_redirects=True,
            timeout=httpx.Timeout(10.0, connect=5.0),
        )
    return _client


async def close_http_client() -> None:
    """Close the shared HTTP client during FastAPI shutdown."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None
