"""Ephemeral server-side registry for browser-supplied model connections.

A user who enters an API key on the Connect screen gets an opaque random token
in an HttpOnly cookie. The token maps to the provider configuration in process
memory only: keys are never written to SQLite, event payloads, logs, evaluation
reports, cookies or rendered HTML, and entries expire after a TTL. Restarting
the server clears every connection.

Because entries live in process memory, multi-worker deployments should use
sticky sessions (or a single worker). This is a deliberate trade-off: nothing
sensitive is persisted at rest by the application.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from copy import deepcopy
from typing import Any

COOKIE_NAME = "greenline_connection"
DEFAULT_TTL_SECONDS = 12 * 60 * 60
DEFAULT_MAX_ENTRIES = 500


def configured_ttl_seconds() -> float:
    raw = os.environ.get("GREENLINE_CONNECTION_TTL")
    try:
        value = float(raw) if raw not in (None, "") else float(DEFAULT_TTL_SECONDS)
    except (TypeError, ValueError):
        value = float(DEFAULT_TTL_SECONDS)
    return max(60.0, value)


class ConnectionStore:
    """Thread-safe in-memory token -> connection record map with TTL eviction."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        ttl_seconds: float | None = None,
    ):
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}
        self._max_entries = max(1, int(max_entries))
        self._fixed_ttl = ttl_seconds

    def _ttl(self) -> float:
        if self._fixed_ttl is not None:
            return max(0.001, float(self._fixed_ttl))
        return configured_ttl_seconds()

    def _evict_locked(self, now: float) -> None:
        expired = [tok for tok, rec in self._items.items() if rec["expires_at"] <= now]
        for tok in expired:
            self._items.pop(tok, None)
        if len(self._items) > self._max_entries:
            ordered = sorted(self._items.items(), key=lambda kv: kv[1]["last_used"])
            for tok, _rec in ordered[: len(self._items) - self._max_entries]:
                self._items.pop(tok, None)

    def create(self, config: dict) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        record = deepcopy(dict(config))
        record["created_at"] = now
        record["last_used"] = now
        record["expires_at"] = now + self._ttl()
        with self._lock:
            self._evict_locked(now)
            self._items[token] = record
            self._evict_locked(now)
        return token

    def get(self, token: str | None) -> dict | None:
        if not token:
            return None
        now = time.time()
        with self._lock:
            self._evict_locked(now)
            rec = self._items.get(token)
            if rec is None:
                return None
            rec["last_used"] = now
            return deepcopy(rec)

    def delete(self, token: str | None) -> bool:
        if not token:
            return False
        with self._lock:
            return self._items.pop(token, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def count(self) -> int:
        now = time.time()
        with self._lock:
            self._evict_locked(now)
            return len(self._items)


_STORE = ConnectionStore()


def create_connection(config: dict) -> str:
    return _STORE.create(config)


def get_connection(token: str | None) -> dict | None:
    return _STORE.get(token)


def delete_connection(token: str | None) -> bool:
    return _STORE.delete(token)


def clear_connections() -> None:
    _STORE.clear()


def connection_count() -> int:
    return _STORE.count()


def connection_ttl_seconds() -> float:
    return configured_ttl_seconds()
