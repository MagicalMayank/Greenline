"""Connect screen, browser session provider flow and key-handling safeguards."""
from __future__ import annotations

import importlib
import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from greenline import connections, db, review
from greenline.demo_scripts import DEMO_BY_KEY

KEY = "sk-browser-connect-secret-0123456789"
MODEL = "stub-browser-model"


def _first_sentence(passage_text: str) -> str:
    text = passage_text.strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return parts[0].strip()


def _doc_text(user: str, tag: str = "S1") -> str:
    m = re.search(rf'<untrusted_document id="{tag}"[^>]*>\s*(.*?)\s*</untrusted_document>', user, re.S)
    assert m, f"no untrusted document {tag} in prompt"
    return m.group(1)


class StubOpenAI:
    """Local OpenAI-compatible stub for browser-session connection tests."""

    def __init__(self, *, fail_status: int | None = None):
        self.requests: list[dict] = []
        self.fail_status = fail_status
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _send(self, status: int, obj: dict) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append({
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                })
                if outer.fail_status is not None:
                    self._send(outer.fail_status, {"error": f"invalid api key {KEY}"})
                    return
                if not self.path.endswith("/chat/completions"):
                    self._send(404, {"error": "not found"})
                    return
                system = body["messages"][0]["content"]
                user = body["messages"][1]["content"]
                if "connectivity check" in system:
                    content = json.dumps({"ok": True})
                elif "document-grounded answering component" in system:
                    sentence = _first_sentence(_doc_text(user, "S1"))
                    content = json.dumps({"answer": f"{sentence.rstrip('.!?')} [S1]."})
                elif "You compare one atomic claim" in system:
                    quote = _first_sentence(_doc_text(user, "S1"))
                    content = json.dumps({
                        "relation": "supports",
                        "core_assertion": quote,
                        "change_types": [],
                        "evidence_quotes": [{"quote": quote, "note": "stub quote"}],
                        "difference_summary": "Local stub: supports.",
                        "severity_hint": "S0",
                    })
                elif "You check a whole answer" in system:
                    content = json.dumps({"findings": []})
                else:
                    self._send(400, {"error": "unexpected prompt"})
                    return
                self._send(200, {
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}],
                })

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> "StubOpenAI":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture()
def connect_client(tmp_path, ingested_db, monkeypatch):
    db_path = tmp_path / "connect.db"
    shutil.copy(ingested_db, db_path)
    monkeypatch.setenv("GREENLINE_DB", str(db_path))
    monkeypatch.setenv("GREENLINE_PROVIDER", "mock")
    for name in (
        "GREENLINE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AZURE_OPENAI_API_KEY",
        "GREENLINE_MODEL", "GREENLINE_BASE_URL", "GREENLINE_TIMEOUT", "GREENLINE_COOKIE_SECURE",
    ):
        monkeypatch.delenv(name, raising=False)
    import app as app_module

    importlib.reload(app_module)
    app = app_module.create_app(db_path=db_path, auto_ingest=False)
    app.config.update(TESTING=True, SECRET_KEY="test-secret")
    connections.clear_connections()
    client = app.test_client()
    yield client, db_path
    connections.clear_connections()


def _cookie_header(resp, name: str) -> str:
    for header in resp.headers.getlist("Set-Cookie"):
        if header.startswith(f"{name}="):
            return header
    return ""


def _cookie_value(header: str) -> str:
    return header.split(";", 1)[0].split("=", 1)[1]


def _save_connection(client, base_url: str, *, key: str = KEY, model: str = MODEL,
                     provider: str = "openai", timeout: str = "30"):
    return client.post(
        "/connect",
        data={
            "provider": provider, "api_key": key, "model": model,
            "base_url": base_url, "timeout": timeout,
        },
        follow_redirects=False,
    )


def _latest_run(db_path):
    runs = db.list_runs(limit=1, db_path=db_path)
    assert runs
    return db.get_run(int(runs[0]["id"]), db_path=db_path)


# --------------------------------------------------------------------------- shell
def test_connect_page_defaults_to_mock_and_lists_providers(connect_client):
    client, _db_path = connect_client
    resp = client.get("/connect")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200
    for text in [
        "Bring your own model.", "Connect a provider", "OpenAI", "Anthropic",
        "Azure OpenAI", "Ollama (local)", "Custom OpenAI-compatible",
        "Scripted mock provider", "Mock mode", "never stored",
        "Keys entered here live in this server's process memory only",
    ]:
        assert text in html
    assert KEY not in html
    assert "greenline_connection=" not in resp.headers.get("Set-Cookie", "")

    home = client.get("/").get_data(as_text=True)
    assert 'href="/connect"' in home
    assert "Mock mode" in home and "Connect model" in home
    assert "Mock mode (scripted demonstrations)" in home


def test_saving_connection_sets_opaque_httponly_cookie_and_hides_key(connect_client):
    client, db_path = connect_client
    resp = _save_connection(client, "https://api.openai.com/v1")
    assert resp.status_code == 302
    assert resp.headers["Location"].endswith("/connect")
    assert resp.headers["Cache-Control"] == "no-store"

    header = _cookie_header(resp, "greenline_connection")
    assert header
    assert "HttpOnly" in header and "SameSite=Lax" in header
    token = _cookie_value(header)
    assert token != KEY and KEY not in token
    assert KEY not in " ".join(resp.headers.getlist("Set-Cookie"))
    assert connections.connection_count() == 1
    assert connections.get_connection(token)["api_key"] == KEY

    page = client.get("/connect")
    html = page.get_data(as_text=True)
    assert page.headers["Cache-Control"] == "no-store"
    assert "Live: OpenAI / stub-browser-model" in html
    assert "Live" in html and "stub-browser-model" in html
    assert "Held in server memory only" in html
    assert KEY not in html
    # The active key is never written back into the password input.
    key_input = re.search(r'<input id="api_key"[^>]*>', html)
    assert key_input and KEY not in key_input.group(0)
    assert KEY.encode("utf-8") not in db_path.read_bytes()


def test_connect_validation_errors_do_not_store_or_leak_secret(connect_client):
    client, db_path = connect_client
    missing = client.post(
        "/connect",
        data={"provider": "openai", "api_key": "", "model": "gpt-4o-mini",
              "base_url": "https://api.openai.com/v1", "timeout": "30"},
        follow_redirects=True,
    )
    html = missing.get_data(as_text=True)
    assert "API key is required for OpenAI" in html
    assert "greenline_connection=" not in missing.headers.get("Set-Cookie", "")
    assert connections.connection_count() == 0

    bad_url = client.post(
        "/connect",
        data={"provider": "custom", "api_key": KEY, "model": "m",
              "base_url": f"https://host/v1?api_key={KEY}", "timeout": "30"},
        follow_redirects=True,
    )
    html = bad_url.get_data(as_text=True)
    assert "Do not put API keys or tokens in the base URL" in html
    assert KEY not in html
    assert connections.connection_count() == 0

    bad_timeout = client.post(
        "/connect",
        data={"provider": "openai", "api_key": KEY, "model": "gpt-4o-mini",
              "base_url": "https://api.openai.com/v1", "timeout": "999"},
        follow_redirects=True,
    )
    assert "Timeout must be between 5 and 300 seconds" in bad_timeout.get_data(as_text=True)
    assert connections.connection_count() == 0
    assert KEY.encode("utf-8") not in db_path.read_bytes()


def test_updating_model_with_blank_key_keeps_key_and_rotates_token(connect_client):
    client, _db_path = connect_client
    with StubOpenAI() as stub:
        first = _save_connection(client, stub.base_url, model="model-one")
        old_token = _cookie_value(_cookie_header(first, "greenline_connection"))
        assert connections.get_connection(old_token)["api_key"] == KEY

        second = _save_connection(client, stub.base_url, key="", model="model-two", timeout="45")
        assert second.status_code == 302
        new_token = _cookie_value(_cookie_header(second, "greenline_connection"))
        assert new_token != old_token
        assert connections.get_connection(old_token) is None
        assert connections.connection_count() == 1
        rec = connections.get_connection(new_token)
        assert rec["api_key"] == KEY and rec["model"] == "model-two" and rec["timeout"] == 45.0

        page = client.get("/connect").get_data(as_text=True)
        assert "model-two" in page and "45.0 s" in page
        assert "Leave the key blank to keep the current key" in page

        tested = client.post("/connect/test", follow_redirects=True)
        html = tested.get_data(as_text=True)
        assert "Connection test succeeded: OpenAI / model-two" in html
        assert KEY not in html
        assert stub.requests and stub.requests[-1]["auth"] == f"Bearer {KEY}"
        assert stub.requests[-1]["body"]["model"] == "model-two"


def test_connect_test_supports_mock_live_and_redacts_failure(connect_client):
    client, _db_path = connect_client
    mock = client.post("/connect/test", follow_redirects=True)
    assert "Mock mode ready" in mock.get_data(as_text=True)

    with StubOpenAI() as stub:
        _save_connection(client, stub.base_url)
        ok = client.post("/connect/test", follow_redirects=True)
        html = ok.get_data(as_text=True)
        assert "Connection test succeeded: OpenAI / stub-browser-model" in html
        assert "replied in" in html and "valid JSON" in html
        assert KEY not in html
        assert len(stub.requests) == 1
        assert stub.requests[0]["auth"] == f"Bearer {KEY}"
        assert stub.requests[0]["body"]["model"] == MODEL

    with StubOpenAI(fail_status=401) as failing:
        _save_connection(client, failing.base_url)
        bad = client.post("/connect/test", follow_redirects=True)
        html = bad.get_data(as_text=True)
        assert "Connection test failed" in html
        assert KEY not in html
        assert "[redacted]" in html or "invalid api key" in html


def test_mock_override_forces_mock_over_server_environment_and_disconnect_restores(connect_client, monkeypatch):
    client, db_path = connect_client
    with StubOpenAI() as stub:
        monkeypatch.setenv("GREENLINE_PROVIDER", "openai")
        monkeypatch.setenv("GREENLINE_API_KEY", "sk-server-env-secret")
        monkeypatch.setenv("GREENLINE_BASE_URL", stub.base_url)
        monkeypatch.setenv("GREENLINE_MODEL", "env-model")

        env_page = client.get("/connect").get_data(as_text=True)
        assert "Live (server env): OpenAI-compatible / env-model" in env_page
        assert "Live" in env_page and "server env" in env_page

        mock = client.post("/connect/mock", follow_redirects=False)
        assert mock.status_code == 302
        mock_header = _cookie_header(mock, "greenline_use_mock")
        assert mock_header and "HttpOnly" in mock_header and "SameSite=Lax" in mock_header
        assert mock.headers["Cache-Control"] == "no-store"
        html = client.get("/connect").get_data(as_text=True)
        assert "Mock mode enabled for this browser" in html
        assert "Mock mode (this browser override)" in html
        assert "Scripted mock overrides" in html

        asked = client.post(
            "/ask", data={"question": DEMO_BY_KEY["use_of_proceeds"]["question"]},
            follow_redirects=True,
        )
        assert asked.status_code == 200
        run = _latest_run(db_path)
        assert run.meta.provider == "mock" and run.meta.mode == "mock"
        assert run.decision == "block_and_escalate"
        assert stub.requests == []

        cleared = client.post("/connect/disconnect", follow_redirects=False)
        assert cleared.status_code == 302
        html = client.get("/connect").get_data(as_text=True)
        assert "Browser model override cleared" in html
        assert "Live (server env): OpenAI-compatible / env-model" in html

        live = client.post(
            "/ask", data={"question": DEMO_BY_KEY["use_of_proceeds"]["question"]},
            follow_redirects=True,
        )
        assert live.status_code == 200
        run_live = _latest_run(db_path)
        assert run_live.meta.provider == "openai-compatible"
        assert run_live.meta.mode == "live" and run_live.meta.model == "env-model"
        assert stub.requests and all(req["body"]["model"] == "env-model" for req in stub.requests)
        assert b"sk-server-env-secret" not in db_path.read_bytes()


def test_missing_server_env_key_and_stale_session_cookie_are_surfaced(connect_client, monkeypatch):
    client, _db_path = connect_client
    monkeypatch.setenv("GREENLINE_PROVIDER", "openai")
    monkeypatch.delenv("GREENLINE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    page = client.get("/connect").get_data(as_text=True)
    assert "Live key missing" in page
    assert "no matching API key was found" in page

    monkeypatch.setenv("GREENLINE_PROVIDER", "mock")
    client.set_cookie("greenline_connection", "expired-or-restarted-token")
    stale = client.get("/connect").get_data(as_text=True)
    assert "previous live connection is no longer available" in stale
    assert "Scripted mock provider" in stale


def test_secure_cookie_and_no_store_flags(connect_client, monkeypatch):
    client, _db_path = connect_client
    monkeypatch.setenv("GREENLINE_COOKIE_SECURE", "1")
    resp = _save_connection(client, "https://api.openai.com/v1")
    header = _cookie_header(resp, "greenline_connection")
    assert "Secure" in header and "HttpOnly" in header
    assert resp.headers["Cache-Control"] == "no-store"

    monkeypatch.setenv("GREENLINE_COOKIE_SECURE", "0")
    resp2 = _save_connection(client, "https://api.openai.com/v1")
    header2 = _cookie_header(resp2, "greenline_connection")
    assert "Secure" not in header2
    assert resp2.headers["Cache-Control"] == "no-store"


def test_disconnect_clears_live_session_and_store(connect_client):
    client, _db_path = connect_client
    saved = _save_connection(client, "https://api.openai.com/v1")
    token = _cookie_value(_cookie_header(saved, "greenline_connection"))
    assert connections.connection_count() == 1
    resp = client.post("/connect/disconnect", follow_redirects=False)
    assert resp.status_code == 302
    cookie_headers = " ".join(resp.headers.getlist("Set-Cookie"))
    assert "greenline_connection=;" in cookie_headers
    assert "greenline_use_mock=;" in cookie_headers
    html = client.get("/connect").get_data(as_text=True)
    assert "Browser model override cleared. Server default: Mock mode" in html
    assert "Scripted mock provider" in html
    assert connections.connection_count() == 0
    assert connections.get_connection(token) is None


def test_browser_connection_drives_ask_retest_and_review_retest(connect_client):
    client, db_path = connect_client

    # Create the original mock-mode trap run and conflict run while still in mock mode.
    trap_q = DEMO_BY_KEY["use_of_proceeds"]["question"]
    first = client.post("/ask", data={"question": trap_q}, follow_redirects=True)
    assert first.status_code == 200
    orig = _latest_run(db_path)
    assert orig.meta.provider == "mock" and orig.decision == "block_and_escalate"
    support_passage = next(p for p in orig.passages if "intends to allocate" in p.text)
    corrected_trap = (
        "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
        f"projects in Kenya and Vietnam [{support_passage.marker}]."
    )

    conflict_q = DEMO_BY_KEY["solar_share_conflict"]["question"]
    second = client.post("/ask", data={"question": conflict_q}, follow_redirects=True)
    assert second.status_code == 200
    conflict_run = _latest_run(db_path)
    assert conflict_run.decision == "hold_for_review"
    triage = review.build_triage(db_path=db_path)
    conflict_root = next(rc for rc in triage["root_causes"] if rc["key"] == "cross_document_conflict")
    case = conflict_root["cases"][0]
    resolution = review.record_resolution(
        case["representative_finding_id"], reviewer="A. Reviewer",
        rationale="The Allocation Report is the dedicated FY2024 allocation statement.",
        treatment="request_corrected_answer", authoritative_side="a", db_path=db_path,
    )
    assert resolution and resolution["seeded_answer"]

    with StubOpenAI() as stub:
        saved = _save_connection(client, stub.base_url)
        assert saved.status_code == 302

        # Ask uses the browser-session provider for generation and semantic checks.
        before = len(stub.requests)
        asked = client.post("/ask", data={"question": trap_q}, follow_redirects=True)
        assert asked.status_code == 200
        live_run = _latest_run(db_path)
        assert live_run.meta.provider == "openai"
        assert live_run.meta.mode == "live" and live_run.meta.model == MODEL
        assert len(stub.requests) > before
        assert all(req["auth"] == f"Bearer {KEY}" for req in stub.requests[before:])
        assert live_run.decision == "release"

        # Retest route uses the browser-session provider.
        before = len(stub.requests)
        retested = client.post(
            f"/retest/{orig.meta.id}", data={"corrected_answer": corrected_trap},
            follow_redirects=True,
        )
        assert retested.status_code == 200
        retest_run = _latest_run(db_path)
        assert retest_run.meta.retest_of == orig.meta.id
        assert retest_run.meta.provider == "openai"
        assert retest_run.meta.mode == "live" and retest_run.meta.model == MODEL
        assert retest_run.decision == "release"
        assert len(stub.requests) > before

        # Review & Resolution Desk retest route uses the browser-session provider.
        before = len(stub.requests)
        desk_retest = client.post(
            f"/review/resolution/{resolution['id']}/retest",
            data={"corrected_answer": resolution["seeded_answer"]},
            follow_redirects=True,
        )
        assert desk_retest.status_code == 200
        updated = db.get_resolution(resolution["id"], db_path=db_path)
        assert updated and updated["retest_run_id"] is not None
        desk_run = db.get_run(int(updated["retest_run_id"]), db_path=db_path)
        assert desk_run.meta.provider == "openai"
        assert desk_run.meta.mode == "live" and desk_run.meta.model == MODEL
        assert len(stub.requests) > before

        for html_resp in (asked, retested, desk_retest):
            assert KEY not in html_resp.get_data(as_text=True)
        assert KEY.encode("utf-8") not in db_path.read_bytes()
        for event in db.get_events(orig.meta.id, db_path=db_path):
            assert KEY not in json.dumps(event.get("payload", {}))
