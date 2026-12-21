"""Live-provider path: OpenAI-compatible client exercised against a local stub server.

These tests do NOT call a real model and do NOT measure live-model accuracy.
They prove that the single live provider client, the pipeline and the evaluation
harness work end to end over HTTP with an OpenAI-compatible chat completions
endpoint, that the API key comes from the environment and is never persisted,
and that provider failures hold claims instead of passing them.
"""
from __future__ import annotations

import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from greenline import db, eval_runner, pipeline
from greenline.eval_runner import LIVE_DISCLAIMER
from greenline.llm import (
    OpenAICompatProvider,
    ProviderError,
    get_provider,
)
from greenline.schemas import Passage

KEY = "sk-greenline-test-secret-0123456789"
MODEL = "stub-live-model"


def _first_sentence(passage_text: str) -> str:
    text = passage_text.strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return parts[0].strip()


def _doc_text(user: str, tag: str = "S1") -> str:
    m = re.search(rf'<untrusted_document id="{tag}"[^>]*>\s*(.*?)\s*</untrusted_document>', user, re.S)
    assert m, f"no untrusted document {tag} in prompt"
    return m.group(1)


class StubOpenAI:
    """Tiny local HTTP server that speaks the chat completions JSON protocol."""

    def __init__(self, *, semantic_status: int = 200, answer_status: int = 200,
                 invalid_first_semantic: bool = False):
        self.requests: list[dict] = []
        self.semantic_status = semantic_status
        self.answer_status = answer_status
        self.invalid_first_semantic = invalid_first_semantic
        self.semantic_calls = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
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
                if self.path != "/v1/chat/completions":
                    self._send(404, {"error": "not found"})
                    return
                system = body["messages"][0]["content"]
                user = body["messages"][1]["content"]
                if "document-grounded answering component" in system:
                    if outer.answer_status != 200:
                        self._send(outer.answer_status, {"error": "generation unavailable"})
                        return
                    sentence = _first_sentence(_doc_text(user, "S1"))
                    content = json.dumps({"answer": f"{sentence.rstrip('.!?')} [S1]."})
                elif "You compare one atomic claim" in system:
                    outer.semantic_calls += 1
                    if outer.semantic_status != 200:
                        self._send(outer.semantic_status, {"error": "comparator unavailable"})
                        return
                    if outer.invalid_first_semantic and outer.semantic_calls == 1:
                        self._send(200, {"choices": [{"message": {"content": "not json at all"}}]})
                        return
                    quote = _first_sentence(_doc_text(user, "S1"))
                    verdict = {
                        "relation": "supports",
                        "core_assertion": quote,
                        "change_types": [],
                        "evidence_quotes": [{"quote": quote, "note": "stub quote"}],
                        "difference_summary": "Local stub: the cited passage supports the claim.",
                        "severity_hint": "S0",
                    }
                    content = json.dumps(verdict)
                elif "You check a whole answer" in system:
                    content = json.dumps({"findings": []})
                else:
                    self._send(400, {"error": "unexpected system prompt"})
                    return
                self._send(200, {
                    "id": "chatcmpl-stub", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}],
                })

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def configure_env(self, monkeypatch) -> None:
        monkeypatch.setenv("GREENLINE_PROVIDER", "openai")
        monkeypatch.setenv("GREENLINE_API_KEY", KEY)
        monkeypatch.setenv("GREENLINE_MODEL", MODEL)
        monkeypatch.setenv("GREENLINE_BASE_URL", self.base_url)

    def __enter__(self) -> "StubOpenAI":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _passage(db_path, chunk_id: str, marker: str = "S1") -> Passage:
    chunk = db.get_chunks([chunk_id], db_path=db_path)[chunk_id]
    doc = db.get_document(chunk.doc_id, db_path=db_path)
    return Passage(
        marker=marker, chunk_id=chunk.id, doc_id=chunk.doc_id, doc_title=doc.title,
        doc_date=doc.doc_date, page_no=chunk.page_no, heading=chunk.heading,
        kind=chunk.kind, text=chunk.text, quality=chunk.quality,
    )


# --------------------------------------------------------------------------- factory and config
def test_live_provider_requires_key_and_factory_reads_environment(monkeypatch, tmp_path):
    for var in ("GREENLINE_API_KEY", "OPENAI_API_KEY", "GREENLINE_MODEL", "GREENLINE_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GREENLINE_PROVIDER", "openai")
    with pytest.raises(ProviderError) as exc:
        get_provider()
    assert "No API key found" in str(exc.value)
    assert get_provider("mock").mode == "mock"
    with pytest.raises(ValueError):
        get_provider("some-unknown-provider")

    with StubOpenAI() as stub:
        stub.configure_env(monkeypatch)
        provider = get_provider()
        assert isinstance(provider, OpenAICompatProvider)
        assert provider.mode == "live" and provider.model == MODEL
        assert provider.base_url == stub.base_url
        assert provider.api_key == KEY
        # A live-key provider can be built directly without touching env vars.
        direct = OpenAICompatProvider(api_key=KEY, model="m2", base_url=stub.base_url + "/", timeout=3)
        assert direct.model == "m2" and direct.base_url == stub.base_url and direct.timeout == 3.0


# --------------------------------------------------------------------------- protocol calls
def test_live_client_calls_chat_completions_with_auth_and_parses_all_three_verdicts(monkeypatch, stateful_db):
    with StubOpenAI() as stub:
        stub.configure_env(monkeypatch)
        provider = get_provider()
        passage = _passage(stateful_db, "solfield_framework_2023:p2:c1")

        # 1. grounded generation
        gen = provider.generate_answer("How does Solfield intend to use the proceeds?", [passage])
        assert gen.mode == "live" and gen.answer.endswith("[S1].") and "intends to allocate" in gen.answer
        assert gen.citations and gen.citations[0].marker == "S1"
        assert gen.citations[0].chunk_id == passage.chunk_id
        assert gen.prompt_version == "answer-v1" and gen.prompt_hash

        # 2. semantic comparison
        verdict = provider.compare_claim(
            "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar and wind "
            "projects in Kenya and Vietnam.", passage.doc_title, passage.page_no, passage.text,
        )
        assert verdict.relation == "supports" and verdict.severity_hint == "S0"
        assert verdict.evidence_quotes and verdict.evidence_quotes[0].quote in passage.text
        assert verdict.change_types == []

        # 3. whole-answer omission check
        omission = provider.check_omissions("How does Solfield intend to use the proceeds?", gen.answer, [passage])
        assert omission.findings == []
        assert omission.prompt_version == "omission-v1" and omission.prompt_hash

        assert len(stub.requests) == 3
        for req in stub.requests:
            assert req["path"] == "/v1/chat/completions"
            assert req["auth"] == f"Bearer {KEY}"
            body = req["body"]
            assert body["model"] == MODEL and body["temperature"] == 0
            assert body["response_format"] == {"type": "json_object"}
            system = body["messages"][0]["content"]
            user = body["messages"][1]["content"]
            # Document text is untrusted data in the user message, never in the system message.
            assert "Solfield" not in system
            assert "<untrusted_document" in user


def test_live_client_retries_invalid_json_once_then_raises_provider_error(stateful_db):
    chunk_id = "solfield_framework_2023:p2:c1"
    chunk = db.get_chunks([chunk_id], db_path=stateful_db)[chunk_id]
    with StubOpenAI(invalid_first_semantic=True) as stub:
        provider = OpenAICompatProvider(api_key=KEY, model=MODEL, base_url=stub.base_url, timeout=5)
        verdict = provider.compare_claim(
            "Solfield intends to allocate the net proceeds.", chunk.doc_id, chunk.page_no, chunk.text,
        )
        assert verdict.relation == "supports"
        assert stub.semantic_calls == 2  # first reply was not JSON, retry succeeded
        second = stub.requests[-1]["body"]["messages"]
        assert "previous reply was invalid" in second[-1]["content"].lower()

    with StubOpenAI(semantic_status=503) as stub:
        provider = OpenAICompatProvider(api_key=KEY, model=MODEL, base_url=stub.base_url, timeout=5)
        with pytest.raises(ProviderError) as exc:
            provider.compare_claim(
                "Solfield intends to allocate the net proceeds.", chunk.doc_id, chunk.page_no, chunk.text,
            )
        assert "HTTP 503" in str(exc.value)
        assert stub.semantic_calls == 2  # one retry, then a held failure


# --------------------------------------------------------------------------- pipeline over the live path
def test_live_path_pipeline_releases_a_supported_claim_and_logs_model_without_leaking_key(monkeypatch, stateful_db):
    with StubOpenAI() as stub:
        stub.configure_env(monkeypatch)
        provider = get_provider()
        question = "How does Solfield intend to use the net proceeds of its Green Bonds?"
        run = pipeline.run_pipeline(question, provider=provider, db_path=stateful_db, save=True)
        assert run.meta.provider == "openai-compatible"
        assert run.meta.model == MODEL and run.meta.mode == "live"
        assert len(run.claims) >= 1
        claim = run.claims[0]
        assert claim.status == "supported" and claim.severity == "S0"
        assert claim.decision == "release"
        assert claim.cited_ok is True and claim.semantic_verified is True
        assert claim.evidence and claim.evidence[0].verified is True
        assert "intends to allocate" in claim.claim.text
        assert run.decision == "release"
        assert stub.semantic_calls >= 1
        # Every provider call used the live model name; nothing was sent as mock.
        assert all(req["body"]["model"] == MODEL for req in stub.requests)

        # Events are logged with the model and the prompt version.
        events = db.get_events(run.meta.id, db_path=stateful_db)
        assert any(e["step"] == "generation" for e in events)
        assert any(e["step"] == "claim_decision" and e["payload"].get("status") == "supported" for e in events)
        assert any(e.get("model") == MODEL for e in events if e["step"] in ("semantic", "claim_decision", "generation"))

        # The API key must never be persisted in the database or in any logged payload.
        raw = stateful_db.read_bytes()
        assert KEY.encode("utf-8") not in raw
        for e in events:
            assert KEY not in json.dumps(e.get("payload", {}))
            assert KEY not in (e.get("prompt") or "")


def test_live_path_comparator_outage_holds_claim_at_checking_stage(monkeypatch, stateful_db):
    with StubOpenAI(semantic_status=503) as stub:
        stub.configure_env(monkeypatch)
        run = pipeline.run_pipeline(
            "How does Solfield intend to use the net proceeds of its Green Bonds?",
            provider=get_provider(), db_path=stateful_db, save=False,
        )
        assert run.claims, "generation should still have produced a claim"
        claim = run.claims[0]
        assert claim.status == "unverifiable" and claim.severity == "S2"
        assert claim.decision == "hold_for_review"
        assert claim.remediation.failure_stage == "checking"
        # Deterministic checks must not be allowed to release a claim whose semantic check failed.
        assert run.decision in ("hold_for_review", "block_and_escalate")
        assert KEY not in json.dumps(run.model_dump())


def test_live_path_generation_outage_holds_answer_at_generation_stage(monkeypatch, stateful_db):
    with StubOpenAI(answer_status=503) as stub:
        stub.configure_env(monkeypatch)
        run = pipeline.run_pipeline(
            "How does Solfield intend to use the net proceeds of its Green Bonds?",
            provider=get_provider(), db_path=stateful_db, save=False,
        )
        assert run.claims == []
        assert run.decision == "hold_for_review"
        f = run.findings[0]
        assert f.kind == "insufficient" and f.failure_stage == "generation"
        assert "ProviderError" in f.detail
        assert run.meta.mode == "live" and run.meta.model == MODEL


def test_live_mode_evaluation_report_uses_live_disclaimer_and_stub_predictions(monkeypatch, stateful_db, tmp_path):
    with StubOpenAI() as stub:
        stub.configure_env(monkeypatch)
        provider = get_provider()
        work_db = tmp_path / "live-eval.db"
        shutil.copy(stateful_db, work_db)
        dataset = {
            "label_note": "Draft labels for a live-path harness test.",
            "items": [
                {
                    "id": "live-faithful", "group": "live:fw", "split": "dev", "kind": "faithful",
                    "question": "How does Solfield intend to use the net proceeds of its Green Bonds?",
                    "claim": "Solfield intends to allocate the net proceeds of the Green Bonds to eligible "
                             "solar and wind projects in Kenya and Vietnam.",
                    "cited_doc_id": "solfield_framework_2023", "cited_page_no": 2,
                    "cited_chunk_id": "solfield_framework_2023:p2:c1",
                    "support_chunk_id": "solfield_framework_2023:p2:c1",
                    "cited_quote": "Solfield intends to allocate the net proceeds of the Green Bonds to eligible "
                                   "solar and wind projects in Kenya and Vietnam.",
                    "label": {"status": "supported", "change_types": [], "severity": "S0", "hard_fail": False},
                },
                {
                    "id": "live-status-upgrade", "group": "live:fw", "split": "dev", "kind": "planted_change",
                    "question": "How does Solfield intend to use the net proceeds of its Green Bonds?",
                    "claim": "Solfield has allocated the net proceeds of the Green Bonds to eligible solar and "
                             "wind projects in Kenya and Vietnam.",
                    "cited_doc_id": "solfield_framework_2023", "cited_page_no": 2,
                    "cited_chunk_id": "solfield_framework_2023:p2:c1",
                    "support_chunk_id": "solfield_framework_2023:p2:c1",
                    "cited_quote": "Solfield intends to allocate the net proceeds of the Green Bonds to eligible "
                                   "solar and wind projects in Kenya and Vietnam.",
                    "label": {"status": "contradicted", "change_types": ["Status"], "severity": "S3",
                              "hard_fail": True},
                },
                {
                    "id": "live-missing-citation", "group": "live:fw", "split": "dev", "kind": "planted_change",
                    "question": "How does Solfield intend to use the net proceeds of its Green Bonds?",
                    "claim": "Solfield intends to allocate the net proceeds of the Green Bonds to eligible solar "
                             "and wind projects in Kenya and Vietnam.",
                    "cited_doc_id": None, "cited_page_no": None, "cited_chunk_id": None,
                    "support_chunk_id": None, "cited_quote": "",
                    "label": {"status": "unverifiable", "change_types": ["Citation mismatch"], "severity": "S2",
                              "hard_fail": False},
                },
            ],
        }
        res = eval_runner.evaluate_dataset(dataset, db_path=work_db, provider=provider, save=True)
        report = res["report"]
        assert report["mode"] == "live" and report["provider"] == "openai-compatible"
        assert report["model"] == MODEL
        assert report["mock_disclaimer"] == LIVE_DISCLAIMER
        assert "do not establish accuracy on other documents or domains" in report["mock_disclaimer"]
        assert report["labels_verified"] is False
        by_id = {it["item_id"]: it for it in report["items"]}
        # The stub judge always says "supports"; the status-upgrade contradiction is still
        # caught by the deterministic status check, and the missing citation is held.
        combined_faithful = by_id["live-faithful"]["predictions"]["greenline_combined"]
        assert combined_faithful["status"] == "supported" and combined_faithful["flagged"] is False
        combined_upgrade = by_id["live-status-upgrade"]["predictions"]["greenline_combined"]
        assert combined_upgrade["flagged"] is True and combined_upgrade["status"] == "contradicted"
        assert "Status" in combined_upgrade["change_types"]
        assert by_id["live-missing-citation"]["predictions"]["greenline_combined"]["flagged"] is True
        # The report is persisted and the API key is not stored anywhere in the database.
        assert db.get_latest_eval(db_path=work_db)["id"] == res["eval_id"]
        assert KEY.encode("utf-8") not in work_db.read_bytes()
        assert all(req["body"]["model"] == MODEL for req in stub.requests)
