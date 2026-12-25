"""Ephemeral in-memory connection store: tokens, TTL, cap eviction and cleanup."""
from __future__ import annotations

import time

import pytest

from greenline import connections


@pytest.fixture(autouse=True)
def _clear_global_store():
    connections.clear_connections()
    yield
    connections.clear_connections()


def test_store_returns_opaque_token_and_defensive_copies():
    store = connections.ConnectionStore(max_entries=5, ttl_seconds=60)
    token = store.create({"provider_id": "openai", "api_key": "sk-secret-value", "model": "m1"})
    assert token and len(token) >= 32
    assert "sk-secret-value" not in token

    record = store.get(token)
    assert record is not None
    assert record["api_key"] == "sk-secret-value"
    assert record["provider_id"] == "openai"
    assert record["created_at"] <= record["last_used"] <= record["expires_at"]

    # Mutating the returned copy must not alter the stored entry.
    record["api_key"] = "tampered"
    assert store.get(token)["api_key"] == "sk-secret-value"
    assert store.count() == 1


def test_store_rejects_missing_and_deleted_tokens():
    store = connections.ConnectionStore(max_entries=5, ttl_seconds=60)
    assert store.get(None) is None
    assert store.get("") is None
    assert store.get("not-a-token") is None
    assert store.delete(None) is False
    assert store.delete("not-a-token") is False

    token = store.create({"provider_id": "openai", "api_key": "sk-secret-value"})
    assert store.count() == 1
    assert store.delete(token) is True
    assert store.delete(token) is False
    assert store.get(token) is None
    assert store.count() == 0


def test_store_expires_entries_after_ttl():
    store = connections.ConnectionStore(max_entries=5, ttl_seconds=0.03)
    token = store.create({"provider_id": "openai", "api_key": "sk-secret-value"})
    assert store.get(token) is not None
    time.sleep(0.05)
    assert store.get(token) is None
    assert store.count() == 0


def test_store_evicts_least_recently_used_entry_at_capacity():
    store = connections.ConnectionStore(max_entries=2, ttl_seconds=60)
    first = store.create({"provider_id": "openai", "api_key": "key-1"})
    time.sleep(0.02)
    second = store.create({"provider_id": "openai", "api_key": "key-2"})
    time.sleep(0.02)
    # Touch the first entry so the second becomes least recently used.
    assert store.get(first) is not None
    time.sleep(0.02)
    third = store.create({"provider_id": "openai", "api_key": "key-3"})

    assert store.count() == 2
    assert store.get(second) is None
    assert store.get(first) is not None
    assert store.get(third) is not None
    assert first != second != third


def test_module_helpers_and_configured_ttl(monkeypatch):
    monkeypatch.setenv("GREENLINE_CONNECTION_TTL", "240")
    assert connections.connection_ttl_seconds() == 240.0
    monkeypatch.setenv("GREENLINE_CONNECTION_TTL", "1")
    assert connections.connection_ttl_seconds() == 60.0
    monkeypatch.setenv("GREENLINE_CONNECTION_TTL", "not-a-number")
    assert connections.connection_ttl_seconds() == float(connections.DEFAULT_TTL_SECONDS)

    token = connections.create_connection({"provider_id": "anthropic", "api_key": "sk-ant"})
    assert connections.connection_count() == 1
    assert connections.get_connection(token)["provider_id"] == "anthropic"
    assert connections.delete_connection(token) is True
    assert connections.connection_count() == 0
    connections.create_connection({"provider_id": "anthropic", "api_key": "sk-ant"})
    connections.clear_connections()
    assert connections.connection_count() == 0
