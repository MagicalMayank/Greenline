"""Provider catalog, connection validation, adapters and parameter fallback.

These tests use local stub HTTP servers only. No real provider is contacted.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from greenline import llm
from greenline.llm import (
    AnthropicProvider,
    AzureOpenAIProvider,
    OpenAICompatProvider,
    ProviderError,
    build_provider_from_config,
    env_api_key_for,
    get_provider,
    list_provider_presets,
    normalize_connection_config,
)
from greenline.schemas import Passage

KEY = "sk-greenline-connect-test-secret-0123456789"


class StubServer:
    """Configurable local JSON server that records requests."""

    def __init__(self, responder):
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw) if raw else {}
                headers = {k.lower(): v for k, v in self.headers.items()}
                req = {"method": self.command, "path": self.path, "headers": headers, "body": body}
                outer.requests.append(req)
                status, payload = responder(req)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "StubServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _openai_envelope(content: str) -> dict:
    return {
        "id": "chatcmpl-stub", "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}],
    }


def _anthropic_envelope(content: str) -> dict:
    return {
        "id": "msg_stub", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": content}],
    }


def test_provider_catalog_is_static_json_safe_and_covers_protocols():
    presets = list_provider_presets()
    ids = [p["id"] for p in presets]
    assert len(ids) == len(set(ids)) >= 10
    for required in ("openai", "anthropic", "azure", "google", "ollama", "lmstudio", "custom"):
        assert required in ids
    for preset in presets:
        assert preset["label"]
        assert preset["protocol"] in ("openai", "anthropic", "azure")
        assert "api_key" not in preset
        assert "key" not in preset
    # Safe to serialize into the Connect page script.
    assert json.loads(json.dumps(presets)) == presets
    by_id = {p["id"]: p for p in presets}
    assert by_id["openai"]["requires_key"] is True
    assert by_id["ollama"]["requires_key"] is False
    assert by_id["anthropic"]["protocol"] == "anthropic"
    assert by_id["azure"]["protocol"] == "azure"


def test_normalize_connection_config_defaults_and_optional_keys(monkeypatch):
    monkeypatch.delenv("GREENLINE_TIMEOUT", raising=False)
    cfg = normalize_connection_config("openai", api_key="  sk-test  ")
    assert cfg == {
        "provider_id": "openai", "label": "OpenAI", "protocol": "openai",
        "api_key": "sk-test", "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1", "timeout": 60.0,
    }

    local = normalize_connection_config("ollama", model="llama3.2")
    assert local["api_key"] == ""
    assert local["base_url"] == "http://localhost:11434/v1"
    assert local["model"] == "llama3.2"

    custom = normalize_connection_config(
        "custom", api_key="", model="my-model", base_url="http://host:8000/v1/", timeout="30"
    )
    assert custom["provider_id"] == "custom"
    assert custom["base_url"] == "http://host:8000/v1"
    assert custom["timeout"] == 30.0

    query = normalize_connection_config(
        "custom", api_key="k", model="m", base_url="https://host/v1?tenant=abc"
    )
    assert query["base_url"] == "https://host/v1?tenant=abc"


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"provider_id": "unknown", "api_key": "k"}, "supported provider"),
        ({"provider_id": "openai"}, "API key is required"),
        ({"provider_id": "anthropic", "api_key": ""}, "API key is required"),
        ({"provider_id": "custom", "model": "m"}, "Base URL is required"),
        ({"provider_id": "custom", "api_key": "k", "base_url": "https://host/v1"}, "Model is required"),
        ({"provider_id": "custom", "api_key": "k", "model": "m", "base_url": "ftp://host/v1"}, "http:// or https://"),
        ({"provider_id": "custom", "api_key": "k", "model": "m", "base_url": "https://user:pw@host/v1"}, "credentials"),
        ({"provider_id": "custom", "api_key": "k", "model": "m", "base_url": "https://host/v1?api_key=secret"}, "API keys or tokens"),
        ({"provider_id": "custom", "api_key": "k", "model": "m", "base_url": "https://host/v1#frag"}, "fragment"),
        ({"provider_id": "custom", "api_key": "k", "model": "m", "base_url": "https://host/v 1"}, "spaces"),
        ({"provider_id": "openai", "api_key": "k", "timeout": "4"}, "between 5 and 300"),
        ({"provider_id": "openai", "api_key": "k", "timeout": "301"}, "between 5 and 300"),
        ({"provider_id": "openai", "api_key": "k", "timeout": "abc"}, "Timeout must be a number"),
    ],
)
def test_normalize_connection_config_rejects_invalid_input(kwargs, match):
    with pytest.raises(ValueError, match=match):
        normalize_connection_config(**kwargs)


def test_azure_config_rejects_placeholders_and_derives_deployment_name():
    with pytest.raises(ValueError, match="YOUR-RESOURCE"):
        normalize_connection_config(
            "azure", api_key=KEY,
            base_url="https://YOUR-RESOURCE.openai.azure.com/openai/deployments/YOUR-DEPLOYMENT",
        )
    cfg = normalize_connection_config(
        "azure", api_key=KEY, model="",
        base_url="https://res.openai.azure.com/openai/deployments/my-deploy?api-version=2024-10-21",
        timeout=45,
    )
    assert cfg["protocol"] == "azure"
    assert cfg["model"] == "my-deploy"
    assert "api-version=2024-10-21" in cfg["base_url"]
    provider = build_provider_from_config(cfg)
    assert isinstance(provider, AzureOpenAIProvider)
    assert provider.model == "my-deploy" and provider.api_key == KEY
    assert provider._endpoint().endswith(
        "/openai/deployments/my-deploy/chat/completions?api-version=2024-10-21"
    )


def test_anthropic_adapter_uses_native_messages_shape_and_headers():
    def responder(req):
        system = str((req["body"].get("messages") or [{}])[0])
        content = str((req["body"].get("system") or ""))
        if "connectivity check" in content:
            text = json.dumps({"ok": True})
        elif "document-grounded answering component" in content:
            text = json.dumps({"answer": "Solfield intends to allocate the proceeds [S1]."})
        elif "You compare one atomic claim" in content:
            text = json.dumps({
                "relation": "supports", "core_assertion": "Solfield intends to allocate the proceeds.",
                "change_types": [], "evidence_quotes": [],
                "difference_summary": "Anthropic stub supports.", "severity_hint": "S0",
            })
        elif "You check a whole answer" in content:
            text = json.dumps({"findings": []})
        else:
            raise AssertionError(f"unexpected Anthropic prompt: {system}")
        return 200, _anthropic_envelope(text)

    with StubServer(responder) as stub:
        cfg = normalize_connection_config(
            "anthropic", api_key=KEY, model="claude-stub", base_url=stub.base_url, timeout=30
        )
        provider = build_provider_from_config(cfg)
        assert isinstance(provider, AnthropicProvider) and provider.mode == "live"
        assert provider.test_connection()["ok"] is True

        passage = Passage(
            marker="S1", chunk_id="c1", doc_id="d1", doc_title="Doc", doc_date="2024",
            page_no=2, heading="Use", kind="paragraph",
            text="Solfield intends to allocate the proceeds to solar projects.", quality=0.9,
        )
        generated = provider.generate_answer("How does Solfield use the proceeds?", [passage])
        assert generated.answer.endswith("[S1].")
        verdict = provider.compare_claim(
            "Solfield intends to allocate the proceeds.", "Doc", 2, passage.text
        )
        assert verdict.relation == "supports"
        assert provider.check_omissions("How does Solfield use the proceeds?", generated.answer, [passage]).findings == []

        assert len(stub.requests) == 4
        for req in stub.requests:
            assert req["path"] == "/v1/messages"
            headers = req["headers"]
            assert headers["x-api-key"] == KEY
            assert headers["anthropic-version"] == "2023-06-01"
            assert "authorization" not in headers
            body = req["body"]
            assert body["model"] == "claude-stub"
            assert body["max_tokens"] >= 1
            assert body["temperature"] == 0
            assert isinstance(body["system"], str) and body["system"]
            assert "response_format" not in body
            assert all(m["role"] in ("user", "assistant") for m in body["messages"])
            assert body["messages"][0]["role"] == "user"


def test_azure_adapter_uses_deployment_path_api_key_header_and_no_model_field():
    def responder(req):
        assert "api-key" in req["headers"] and "authorization" not in req["headers"]
        return 200, _openai_envelope(json.dumps({"ok": True}))

    with StubServer(responder) as stub:
        cfg = normalize_connection_config(
            "azure", api_key=KEY, model="",
            base_url=f"{stub.base_url}/openai/deployments/dep-one", timeout=30,
        )
        provider = build_provider_from_config(cfg)
        assert isinstance(provider, AzureOpenAIProvider)
        assert provider.test_connection()["ok"] is True
        assert len(stub.requests) == 1
        req = stub.requests[0]
        assert req["path"] == "/openai/deployments/dep-one/chat/completions?api-version=2024-06-01"
        assert req["headers"]["api-key"] == KEY
        assert "authorization" not in req["headers"]
        assert "model" not in req["body"]
        assert req["body"]["messages"]
        assert req["body"]["temperature"] == 0
        assert req["body"]["response_format"] == {"type": "json_object"}


def test_openai_compatible_retries_without_unsupported_response_format_and_temperature():
    def responder(req):
        body = req["body"]
        if "response_format" in body:
            return 400, {"error": {"message": "response_format is not supported for this model"}}
        if "temperature" in body:
            return 422, {"error": {"message": "temperature is not supported"}}
        return 200, _openai_envelope(json.dumps({"ok": True}))

    with StubServer(responder) as stub:
        provider = OpenAICompatProvider(
            api_key=KEY, model="stub-model", base_url=f"{stub.base_url}/v1", timeout=10
        )
        assert provider.test_connection()["ok"] is True
        assert len(stub.requests) == 3
        assert "response_format" in stub.requests[0]["body"]
        assert "temperature" in stub.requests[0]["body"]
        assert "response_format" not in stub.requests[1]["body"]
        assert "temperature" in stub.requests[1]["body"]
        assert "response_format" not in stub.requests[2]["body"]
        assert "temperature" not in stub.requests[2]["body"]


def test_provider_error_redacts_api_key_from_response_body():
    def responder(req):
        return 401, {"error": {"message": f"invalid api key {KEY}"}}

    with StubServer(responder) as stub:
        provider = OpenAICompatProvider(
            api_key=KEY, model="stub-model", base_url=f"{stub.base_url}/v1", timeout=10
        )
        with pytest.raises(ProviderError) as exc:
            provider.test_connection()
        message = str(exc.value)
        assert KEY not in message
        assert "[redacted]" in message


def test_env_api_key_fallbacks_and_preset_factory(monkeypatch):
    names = [
        "GREENLINE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GREENLINE_MODEL",
        "GREENLINE_BASE_URL", "GREENLINE_TIMEOUT",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    monkeypatch.setenv("GREENLINE_MODEL", "claude-env-model")
    monkeypatch.setenv("GREENLINE_PROVIDER", "anthropic")

    assert env_api_key_for("anthropic") == "sk-ant-env"
    provider = get_provider()
    assert isinstance(provider, AnthropicProvider)
    assert provider.api_key == "sk-ant-env"
    assert provider.model == "claude-env-model"
    assert provider.base_url == "https://api.anthropic.com"
    assert provider.mode == "live"

    monkeypatch.setenv("GREENLINE_API_KEY", "sk-greenline-env")
    assert env_api_key_for("anthropic") == "sk-greenline-env"
    assert env_api_key_for("openai") == "sk-greenline-env"
    monkeypatch.delenv("GREENLINE_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    assert env_api_key_for("openai") == "sk-openai-env"
    assert env_api_key_for("anthropic") == "sk-ant-env"
    assert get_provider("mock").mode == "mock"
    with pytest.raises(ValueError):
        get_provider("not-a-provider")
