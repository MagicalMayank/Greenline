"""GreenLine web application (Flask).

Screens: Ask, Evidence, Findings register, Review & Resolution Desk, Evaluation
and Connect. Read/write the same local SQLite database as the pipeline. Mock
mode is the default; live mode uses a server-environment provider or a browser
session connection whose API key is held in server memory only.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from flask import Flask, abort, flash, make_response, redirect, render_template, request, url_for
from markupsafe import Markup, escape

from greenline import config, connections, db, ingest, llm, pipeline, review
from greenline.demo_scripts import DEMO_SCENARIOS
from greenline.llm import ProviderError, get_provider
from greenline.schemas import (
    CHANGE_TYPES,
    FAILURE_STAGES,
    SEVERITIES,
    STATUSES,
    AnswerFinding,
    ClaimResult,
    RunResult,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "greenline.db"
DECISIONS = ("release", "release_with_warning", "hold_for_review", "block_and_escalate")

STATUS_CLASS = {
    "supported": "chip-supported",
    "altered": "chip-altered",
    "contradicted": "chip-contradicted",
    "unsupported": "chip-unsupported",
    "unverifiable": "chip-unverifiable",
}
DECISION_CLASS = {
    "release": "chip-release",
    "release_with_warning": "chip-warning",
    "hold_for_review": "chip-hold",
    "block_and_escalate": "chip-block",
}
SEV_CLASS = {
    "S0": "chip-release",
    "S1": "chip-warning",
    "S2": "chip-hold",
    "S3": "chip-block",
}
DECISION_LABEL = {
    "release": "Release",
    "release_with_warning": "Release with warning",
    "hold_for_review": "Hold for review",
    "block_and_escalate": "Block and escalate",
}
STAGE_LABEL = {
    "source_conflict": "Source conflict",
    "parsing": "Parsing",
    "retrieval": "Retrieval",
    "generation": "Generation",
    "checking": "Checking",
}
ROLE_LABEL = {
    "primary": "Primary evidence",
    "definition": "Definition",
    "footnote": "Footnote",
    "exception": "Exception / condition",
    "conflict": "Conflicting source",
    "supporting": "Supporting",
}
KIND_LABEL = {"omission": "Omission", "conflict": "Source conflict", "insufficient": "Insufficient check"}


# =========================================================================== data helpers
def _db_path_of(app: Flask) -> Path:
    return Path(app.config["GREENLINE_DB"])


CONNECTION_COOKIE = connections.COOKIE_NAME
MOCK_COOKIE = "greenline_use_mock"
ENV_LIVE_ALIASES = ("openai", "openai-compatible", "openai_compat", "live")


def _secure_cookie() -> bool:
    flag = (os.environ.get("GREENLINE_COOKIE_SECURE") or "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if flag in ("0", "false", "no", "off"):
        return False
    return request.is_secure


def _cookie_token() -> str | None:
    raw = request.cookies.get(CONNECTION_COOKIE)
    return raw.strip() if raw and raw.strip() else None


def _session_connection() -> dict | None:
    return connections.get_connection(_cookie_token())


def _mock_mode_cookie() -> bool:
    return (request.cookies.get(MOCK_COOKIE) or "").strip() == "1"


def _redact_session_secret(text: str) -> str:
    conn = _session_connection()
    secret = str((conn or {}).get("api_key") or "")
    if secret and secret in text:
        return text.replace(secret, "[redacted]")
    return text


def _provider_for_request():
    if _mock_mode_cookie():
        return llm.MockProvider()
    conn = _session_connection()
    if conn:
        return llm.build_provider_from_config(conn)
    return get_provider()


def _env_provider_status() -> dict:
    name = (os.environ.get("GREENLINE_PROVIDER") or "mock").strip().lower()
    if name in ("mock", "offline", "demo"):
        return {
            "mode": "mock", "source": "mock", "provider_id": "mock",
            "provider_label": "Mock mode", "model": llm.MockProvider.model,
            "base_url": "", "connected": True,
            "summary": "Mock mode (scripted demonstrations)",
        }
    preset = llm.PROVIDER_PRESETS.get(name)
    if name in ENV_LIVE_ALIASES:
        provider_id = "openai-compatible"
        label = "OpenAI-compatible"
        default_base = "https://api.openai.com/v1"
        default_model = "gpt-4o-mini"
        requires_key = True
    elif preset:
        provider_id = name
        label = str(preset.get("label") or name)
        default_base = str(preset.get("base_url") or "")
        default_model = str(preset.get("default_model") or "")
        requires_key = bool(preset.get("requires_key", True))
    else:
        provider_id = name
        label = name
        default_base = ""
        default_model = ""
        requires_key = True
    model = os.environ.get("GREENLINE_MODEL") or default_model or "default"
    base = os.environ.get("GREENLINE_BASE_URL") or default_base
    key_name = "openai" if name in ENV_LIVE_ALIASES else name
    key_present = bool(llm.env_api_key_for(key_name))
    connected = key_present or not requires_key
    return {
        "mode": "live", "source": "environment", "provider_id": provider_id,
        "provider_label": label, "model": model, "base_url": base,
        "connected": connected,
        "summary": (
            f"Live (server env): {label} / {model}" if connected
            else f"Server env '{name}' is missing an API key"
        ),
    }


def _connection_status() -> dict:
    if _mock_mode_cookie():
        return {
            "mode": "mock", "source": "browser", "provider_id": "mock",
            "provider_label": "Mock mode", "model": llm.MockProvider.model,
            "base_url": "", "connected": True,
            "summary": "Mock mode (this browser override)",
        }
    conn = _session_connection()
    if conn:
        label = str(conn.get("label") or conn.get("provider_id") or "Live")
        model = str(conn.get("model") or "")
        return {
            "mode": "live", "source": "session", "provider_id": conn.get("provider_id"),
            "provider_label": label, "model": model,
            "base_url": conn.get("base_url") or "", "connected": True,
            "summary": f"Live: {label} / {model}",
        }
    return _env_provider_status()


def _safe_active_connection(conn: dict | None) -> dict | None:
    """Strip secrets before a connection record is passed to a template."""
    if not conn:
        return None
    return {k: v for k, v in conn.items() if k != "api_key"}


def _stats(db_path: Path) -> dict[str, Any]:
    conn = db.connect(db_path)
    try:
        def one(sql: str) -> int:
            row = conn.execute(sql).fetchone()
            return int(row[0]) if row else 0

        return {
            "documents": one("SELECT COUNT(*) FROM documents"),
            "pages": one("SELECT COUNT(*) FROM pages"),
            "chunks": one("SELECT COUNT(*) FROM chunks"),
            "runs": one("SELECT COUNT(*) FROM runs"),
            "claims": one("SELECT COUNT(*) FROM findings WHERE kind = 'claim'"),
            "released": one(
                "SELECT COUNT(*) FROM findings WHERE kind = 'claim' AND decision IN ('release','release_with_warning')"
            ),
            "open": one(
                "SELECT COUNT(*) FROM findings WHERE decision IN ('hold_for_review','block_and_escalate')"
                " AND COALESCE(json_extract(result_json, '$.remediation.status'), 'open') = 'open'"
            ),
            "evals": one("SELECT COUNT(*) FROM evals"),
        }
    finally:
        conn.close()


def _clean(text: str) -> str:
    return " ".join((text or "").split())


def _scenario_for_question(question: str) -> dict | None:
    qn = _clean(question).lower()
    for sc in DEMO_SCENARIOS:
        if _clean(sc["question"]).lower() == qn:
            return sc
    return None


def _resolve_template(template: str, passages) -> str | None:
    out = template
    for needle in re.findall(r"\[\[(.+?)\]\]", template):
        marker = None
        for p in passages:
            if needle.lower() in config.normalize_text(p.text).lower():
                marker = p.marker
                break
        if marker is None:
            return None
        out = out.replace(f"[[{needle}]]", f"[{marker}]")
    return out


def _retest_prefill(run: RunResult, scenario: dict | None) -> str:
    if not scenario or run.meta.retest_of is not None or run.meta.answer_mode == "retest":
        return ""
    return _resolve_template(scenario.get("corrected_answer", ""), run.passages) or ""


def _span_marks(spans) -> list[dict]:
    return [
        {"char_start": int(s.char_start), "char_end": int(s.char_end), "role": s.role}
        for s in spans
    ]


def _highlight_excerpt(text: str, marks: list[dict], focus: dict | None = None, pad: int = 420) -> Markup:
    """Escape page text and wrap evidence spans in <mark> elements. When focus
    is given, show a readable window around it; otherwise render everything."""
    if not text:
        return Markup("")
    if focus is not None:
        lo = max(0, int(focus.get("char_start", 0)) - pad)
        hi = min(len(text), int(focus.get("char_end", 0)) + pad)
    else:
        lo, hi = 0, len(text)
    pieces: list[str] = []
    if lo > 0:
        pieces.append("… ")
    cur = lo
    clipped: list[tuple[int, int, dict]] = []
    for m in marks:
        s = max(lo, int(m.get("char_start", 0)))
        e = min(hi, int(m.get("char_end", 0)))
        if e > s:
            clipped.append((s, e, m))
    clipped.sort(key=lambda x: x[0])
    for s, e, m in clipped:
        if e <= cur:
            continue
        if s < cur:
            s = cur
        if s > cur:
            pieces.append(str(escape(text[cur:s])))
        role = str(m.get("role") or "supporting")
        label = ROLE_LABEL.get(role, role)
        pieces.append(
            f'<mark class="hl hl-{escape(role)}" title="{escape(label)}">{escape(text[s:e])}</mark>'
        )
        cur = e
    if cur < hi:
        pieces.append(str(escape(text[cur:hi])))
    if hi < len(text):
        pieces.append(" …")
    return Markup("".join(pieces))


def _source_cards(spans: list, db_path: Path, pad: int = 420) -> list[dict]:
    """Group evidence spans by source page and build highlighted excerpts."""
    groups: dict[tuple, list] = {}
    for sp in spans:
        groups.setdefault((sp.doc_id, sp.page_no), []).append(sp)
    cards: list[dict] = []
    for (doc_id, page_no), grp in groups.items():
        page = db.get_page(doc_id, page_no, db_path=db_path)
        marks = _span_marks(grp)
        primaryish = next((s for s in grp if s.role == "primary"), grp[0])
        focus = {"char_start": primaryish.char_start, "char_end": primaryish.char_end}
        if page is None:
            cards.append({
                "doc_id": doc_id, "doc_title": grp[0].doc_title, "doc_date": grp[0].doc_date,
                "page_no": page_no, "spans": grp, "excerpt_html": Markup(""), "full_html": Markup(""),
                "quality": 0.0, "flags": ["missing_page"], "page_missing": True,
            })
            continue
        cards.append({
            "doc_id": doc_id, "doc_title": grp[0].doc_title, "doc_date": grp[0].doc_date,
            "page_no": page_no, "spans": grp,
            "excerpt_html": _highlight_excerpt(page.text, marks, focus=focus, pad=pad),
            "full_html": _highlight_excerpt(page.text, marks, focus=None),
            "quality": page.quality, "flags": page.flags, "page_missing": False,
            "char_count": len(page.text),
        })
    return cards


def _conflict_cards(conflicts, db_path: Path) -> list[dict]:
    out = []
    for c in conflicts:
        sides = []
        for val, sp in ((c.value_a, c.span_a), (c.value_b, c.span_b)):
            page = db.get_page(sp.doc_id, sp.page_no, db_path=db_path)
            html = Markup("")
            if page is not None:
                mark = _span_marks([sp])
                html = _highlight_excerpt(
                    page.text, mark,
                    focus={"char_start": sp.char_start, "char_end": sp.char_end}, pad=260,
                )
            sides.append({
                "value": val, "span": sp, "html": html,
                "doc_title": sp.doc_title, "page_no": sp.page_no, "verified": sp.verified,
            })
        out.append({"metric": c.metric, "detail": c.detail, "a": sides[0], "b": sides[1]})
    return out


def _answer_row_map(rows: list[dict], run: RunResult) -> dict[int, dict]:
    """Map run.findings index -> its DB row."""
    out: dict[int, dict] = {}
    answer_rows = [r for r in rows if r["kind"] == "answer"]
    for i, _f in enumerate(run.findings):
        if i < len(answer_rows):
            out[i] = answer_rows[i]
    return out


def _enrich_review_side(side: dict, db_path: Path, pad: int = 340) -> dict:
    """Attach a highlighted page excerpt to a resolution-desk side card."""
    out = dict(side or {})
    page = db.get_page(out.get("doc_id") or "", int(out.get("page_no") or 0), db_path=db_path)
    html = Markup("")
    if page is not None:
        marks = [{
            "char_start": int(out.get("char_start") or 0),
            "char_end": int(out.get("char_end") or 0),
            "role": out.get("role") or "conflict",
        }]
        focus = {"char_start": int(out.get("char_start") or 0), "char_end": int(out.get("char_end") or 0)}
        html = _highlight_excerpt(page.text, marks, focus=focus, pad=pad)
    out["excerpt_html"] = html
    out["page_available"] = page is not None
    return out


def _enrich_case(case: dict, db_path: Path) -> dict:
    out = dict(case or {})
    if out.get("sides"):
        out["sides_view"] = {
            k: _enrich_review_side(v, db_path) for k, v in out["sides"].items()
        }
    out["evidence_view"] = [
        _enrich_review_side(s, db_path) for s in (out.get("evidence_sides") or [])
    ]
    return out


def _enrich_resolution(resolution: dict, db_path: Path) -> dict:
    out = dict(resolution or {})
    case = out.get("case") or {}
    if case.get("sides"):
        case["sides_view"] = {
            k: _enrich_review_side(v, db_path) for k, v in case["sides"].items()
        }
    case.setdefault("evidence_view", [])
    out["case_view"] = case
    return out


# =========================================================================== app factory
def create_app(db_path: str | Path | None = None, auto_ingest: bool = True) -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.secret_key = os.environ.get("GREENLINE_SECRET", "greenline-prototype-local-secret")
    resolved = Path(db_path or os.environ.get("GREENLINE_DB") or DEFAULT_DB)
    app.config["GREENLINE_DB"] = str(resolved)
    db.init_db(resolved)

    with app.app_context():
        if auto_ingest and not db.list_documents(resolved):
            try:
                ingest.ingest_all(reset=False, verbose=False, db_path=resolved)
            except Exception as exc:  # noqa: BLE001 - surface in the UI, do not crash the server
                app.logger.warning("Auto-ingest failed: %s", exc)

    # ------------------------------------------------------------------ template globals
    @app.context_processor
    def _inject():
        path = _db_path_of(app)
        return {
            "status_class": lambda s: STATUS_CLASS.get(s, "chip-neutral"),
            "decision_class": lambda d: DECISION_CLASS.get(d, "chip-neutral"),
            "sev_class": lambda s: SEV_CLASS.get(s, "chip-neutral"),
            "decision_label": lambda d: DECISION_LABEL.get(d, " ".join((d or "").split("_"))),
            "stage_label": lambda s: STAGE_LABEL.get(s, s or ""),
            "role_label": lambda r: ROLE_LABEL.get(r, r or ""),
            "kind_label": lambda k: KIND_LABEL.get(k, k or ""),
            "change_types": CHANGE_TYPES,
            "severities": SEVERITIES,
            "statuses": STATUSES,
            "failure_stages": FAILURE_STAGES,
            "decisions": DECISIONS,
            "current_year": 2026,
            "stats": _stats(path),
            "model_status": _connection_status(),
        }

    @app.after_request
    def _connection_no_store(resp):
        if _cookie_token() or _mock_mode_cookie() or request.endpoint in (
            "model_connect", "model_connect_test", "model_connect_mock", "model_disconnect",
        ):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    # ------------------------------------------------------------------ home
    @app.get("/")
    def index():
        path = _db_path_of(app)
        recent = db.list_runs(limit=6, db_path=path)
        docs = db.list_documents(db_path=path)
        return render_template("index.html", recent_runs=recent, documents=docs, active="modules")

    # ------------------------------------------------------------------ Connect a live model
    @app.route("/connect", methods=["GET", "POST"])
    def model_connect():
        if request.method == "POST":
            provider_id = (request.form.get("provider") or "").strip().lower()
            api_key = (request.form.get("api_key") or "").strip()
            model = (request.form.get("model") or "").strip()
            base_url = (request.form.get("base_url") or "").strip()
            timeout = (request.form.get("timeout") or "").strip()
            existing = _session_connection()
            if not api_key and existing and existing.get("provider_id") == provider_id:
                api_key = str(existing.get("api_key") or "")
            try:
                cfg = llm.normalize_connection_config(
                    provider_id, api_key=api_key, model=model, base_url=base_url, timeout=timeout
                )
            except ValueError as exc:
                flash(_redact_session_secret(str(exc)), "error")
                if provider_id in llm.PROVIDER_PRESETS:
                    return redirect(url_for("model_connect", provider=provider_id))
                return redirect(url_for("model_connect"))
            old_token = _cookie_token()
            token = connections.create_connection(cfg)
            if old_token and old_token != token:
                connections.delete_connection(old_token)
            flash(
                f"Connected {cfg['label']} / {cfg['model']}. The API key is held in server "
                "memory for this browser session only.",
                "ok",
            )
            resp = make_response(redirect(url_for("model_connect")))
            resp.set_cookie(
                CONNECTION_COOKIE, token,
                max_age=int(connections.connection_ttl_seconds()),
                httponly=True, samesite="Lax", secure=_secure_cookie(), path="/",
            )
            resp.delete_cookie(
                MOCK_COOKIE, path="/", httponly=True, samesite="Lax", secure=_secure_cookie()
            )
            return resp

        presets = llm.list_provider_presets()
        presets_by_id = {p["id"]: p for p in presets}
        active = _session_connection()
        selected = (request.args.get("provider") or (active or {}).get("provider_id") or "openai").strip().lower()
        if selected not in llm.PROVIDER_PRESETS:
            selected = "openai"
        preset = llm.PROVIDER_PRESETS[selected]
        active_matches = bool(active and active.get("provider_id") == selected)
        form = {
            "provider": selected,
            "model": (request.args.get("model") if request.args.get("model") is not None else
                      ((active or {}).get("model") if active_matches else preset.get("default_model") or "")),
            "base_url": (request.args.get("base_url") if request.args.get("base_url") is not None else
                         ((active or {}).get("base_url") if active_matches else preset.get("base_url") or "")),
            "timeout": (active or {}).get("timeout") or 60,
        }
        return render_template(
            "connect.html", active="connect", presets=presets, presets_by_id=presets_by_id,
            selected_provider=selected, form=form,
            session_connection=_safe_active_connection(active),
            env_status=_env_provider_status(),
            mock_override=_mock_mode_cookie(),
            stale_cookie=bool(_cookie_token() and active is None and not _mock_mode_cookie()),
            ttl_hours=round(connections.connection_ttl_seconds() / 3600.0, 1),
            has_active_key=active_matches,
        )

    @app.post("/connect/test")
    def model_connect_test():
        try:
            provider = _provider_for_request()
            result = provider.test_connection()
        except (ProviderError, ValueError) as exc:
            flash(f"Connection test failed: {_redact_session_secret(str(exc))}", "error")
        except Exception as exc:  # noqa: BLE001 - surface a safe error, never a secret
            flash(
                f"Connection test failed: {type(exc).__name__}: {_redact_session_secret(str(exc))}",
                "error",
            )
        else:
            if getattr(provider, "mode", "mock") == "mock":
                flash(
                    "Mock mode ready: deterministic fixtures and comparator need no network or API key.",
                    "ok",
                )
            else:
                label = getattr(provider, "label", None) or getattr(provider, "name", "provider")
                flash(
                    f"Connection test succeeded: {label} / {provider.model} replied in "
                    f"{result.get('latency_ms', 0)} ms with valid JSON.",
                    "ok",
                )
        return redirect(url_for("model_connect"))

    @app.post("/connect/mock")
    def model_connect_mock():
        token = _cookie_token()
        if token:
            connections.delete_connection(token)
        flash(
            "Mock mode enabled for this browser. No API key is used and answers come from "
            "scripted mock fixtures.",
            "ok",
        )
        resp = make_response(redirect(url_for("model_connect")))
        resp.delete_cookie(
            CONNECTION_COOKIE, path="/", httponly=True, samesite="Lax", secure=_secure_cookie()
        )
        resp.set_cookie(
            MOCK_COOKIE, "1",
            max_age=int(connections.connection_ttl_seconds()),
            httponly=True, samesite="Lax", secure=_secure_cookie(), path="/",
        )
        return resp

    @app.post("/connect/disconnect")
    def model_disconnect():
        token = _cookie_token()
        if token:
            connections.delete_connection(token)
        resp = make_response(redirect(url_for("model_connect")))
        resp.delete_cookie(
            CONNECTION_COOKIE, path="/", httponly=True, samesite="Lax", secure=_secure_cookie()
        )
        resp.delete_cookie(
            MOCK_COOKIE, path="/", httponly=True, samesite="Lax", secure=_secure_cookie()
        )
        # Compute the flash after deleting cookies by describing the server default.
        env_status = _env_provider_status()
        flash(f"Browser model override cleared. Server default: {env_status['summary']}.", "ok")
        return resp

    # ------------------------------------------------------------------ Ask
    @app.route("/ask", methods=["GET", "POST"])
    def ask():
        path = _db_path_of(app)
        if request.method == "POST":
            question = (request.form.get("question") or "").strip()
            supplied = (request.form.get("answer") or "").strip()
            if not question:
                flash("Enter a question to verify.", "error")
                return redirect(url_for("ask"))
            try:
                provider = _provider_for_request()
            except ProviderError as exc:
                flash(_redact_session_secret(str(exc)), "error")
                return redirect(url_for("ask"))
            try:
                run = pipeline.run_pipeline(
                    question, provider=provider, db_path=path,
                    answer_override=supplied or None, save=True,
                )
            except Exception as exc:  # noqa: BLE001 - never silently release on an unexpected error
                flash(
                    f"Verification could not complete: {type(exc).__name__}: "
                    f"{_redact_session_secret(str(exc))}",
                    "error",
                )
                return redirect(url_for("ask"))
            flash(f"Run #{run.meta.id}: {DECISION_LABEL.get(run.decision, run.decision)} ({run.severity}).", "ok")
            return redirect(url_for("ask", run=run.meta.id))

        run_id = request.args.get("run", type=int)
        run: RunResult | None = None
        rows: list[dict] = []
        if run_id is not None:
            run = db.get_run(run_id, db_path=path)
            if run is None:
                flash(f"Run #{run_id} was not found.", "error")
            else:
                rows = db.get_run_findings(run_id, db_path=path)

        scenario = _scenario_for_question(run.meta.question) if run else None
        claim_rows = {r["idx"]: r for r in rows if r["kind"] == "claim"}
        return render_template(
            "ask.html", active="ask", run=run, scenario=scenario,
            retest_prefill=_retest_prefill(run, scenario) if run else "",
            claim_rows=claim_rows, answer_rows=_answer_row_map(rows, run) if run else {},
            demo_scenarios=DEMO_SCENARIOS, form_question=request.args.get("q", ""),
            form_answer=request.args.get("a", ""),
        )

    # ------------------------------------------------------------------ retest
    @app.post("/retest/<int:run_id>")
    def retest(run_id: int):
        path = _db_path_of(app)
        corrected = (request.form.get("corrected_answer") or "").strip()
        if not corrected:
            flash("Paste the corrected answer before retesting.", "error")
            return redirect(url_for("ask", run=run_id))
        try:
            provider = _provider_for_request()
            new_run = pipeline.retest(run_id, corrected, provider=provider, db_path=path)
        except ProviderError as exc:
            flash(_redact_session_secret(str(exc)), "error")
            return redirect(url_for("ask", run=run_id))
        except Exception as exc:  # noqa: BLE001
            flash(
                f"Retest could not complete: {type(exc).__name__}: "
                f"{_redact_session_secret(str(exc))}",
                "error",
            )
            return redirect(url_for("ask", run=run_id))
        flash(
            f"Retest run #{new_run.meta.id} linked to run #{run_id}: "
            f"{DECISION_LABEL.get(new_run.decision, new_run.decision)} ({new_run.severity}).",
            "ok",
        )
        return redirect(url_for("ask", run=new_run.meta.id))

    # ------------------------------------------------------------------ Evidence
    @app.get("/evidence")
    def evidence():
        path = _db_path_of(app)
        finding_id = request.args.get("finding", type=int)
        run_id = request.args.get("run", type=int)
        claim_idx = request.args.get("claim", type=int)

        if finding_id is not None:
            row = db.get_finding(finding_id, db_path=path)
            if row is None:
                abort(404)
            run = db.get_run(row["run_id"], db_path=path)
            if run is None:
                abort(404)
            f = AnswerFinding.model_validate(row["result"])
            return _render_evidence(
                run=run, claim=None, answer_finding=f, finding_row=row, db_path=path,
                claim_rows=_claim_rows(path, run.meta.id),
            )

        if run_id is None:
            runs = db.list_runs(limit=1, db_path=path)
            if not runs:
                return render_template("evidence.html", active="comparison", run=None, empty=True)
            run_id = runs[0]["id"]
        run = db.get_run(run_id, db_path=path)
        if run is None:
            abort(404)
        if not run.claims:
            rows = db.get_run_findings(run_id, db_path=path)
            an_rows = [r for r in rows if r["kind"] == "answer"]
            if an_rows:
                return redirect(url_for("evidence", finding=an_rows[0]["id"]))
            return render_template("evidence.html", active="comparison", run=run, empty=True)
        if claim_idx is None or not (0 <= claim_idx < len(run.claims)):
            claim_idx = 0
        claim = run.claims[claim_idx]
        return _render_evidence(
            run=run, claim=claim, answer_finding=None, finding_row=None, db_path=path,
            claim_rows=_claim_rows(path, run.meta.id),
        )

    def _claim_rows(path: Path, run_id: int) -> dict[int, int]:
        return {
            r["idx"]: r["id"]
            for r in db.get_run_findings(run_id, db_path=path)
            if r["kind"] == "claim"
        }

    def _render_evidence(*, run: RunResult, claim: ClaimResult | None, answer_finding: AnswerFinding | None,
                         finding_row: dict | None, db_path: Path, claim_rows: dict[int, int]):
        if claim is not None:
            evidence_spans = claim.evidence
            conflicts = claim.conflicts
            answer_row = None
        else:
            assert answer_finding is not None
            evidence_spans = answer_finding.evidence
            conflicts = answer_finding.conflicts
            answer_row = finding_row
        scenario = _scenario_for_question(run.meta.question)
        return render_template(
            "evidence.html", active="comparison", empty=False, run=run, claim=claim,
            answer_finding=answer_finding, answer_row=answer_row, claim_row=claim_rows.get(claim.claim.index) if claim else None,
            source_cards=_source_cards(evidence_spans, db_path),
            conflict_cards=_conflict_cards(conflicts, db_path),
            retest_prefill=_retest_prefill(run, scenario),
        )

    # ------------------------------------------------------------------ Findings
    @app.get("/findings")
    def findings():
        path = _db_path_of(app)
        filters = {
            "severity": request.args.get("severity", ""),
            "change_type": request.args.get("change_type", ""),
            "failure_stage": request.args.get("failure_stage", ""),
            "status": request.args.get("status", ""),
            "decision": request.args.get("decision", ""),
        }
        run_id = request.args.get("run", type=int)
        latest = request.args.get("latest") == "1"
        rows = db.list_findings(
            severity=filters["severity"] or None,
            change_type=filters["change_type"] or None,
            failure_stage=filters["failure_stage"] or None,
            status=filters["status"] or None,
            decision=filters["decision"] or None,
            run_id=run_id,
            latest_run_only=latest,
            db_path=path,
        )
        for r in rows:
            if r["kind"] == "claim":
                r["evidence_url"] = url_for("evidence", run=r["run_id"], claim=r["idx"])
            else:
                r["evidence_url"] = url_for("evidence", finding=r["id"])
        all_rows = db.list_findings(db_path=path)
        sev_counts = {s: sum(1 for r in all_rows if r["severity"] == s) for s in SEVERITIES}
        by_stage = {s: sum(1 for r in all_rows if r["failure_stage"] == s) for s in FAILURE_STAGES}
        return render_template(
            "findings.html", active="findings", rows=rows, filters=filters, run_id=run_id,
            latest=latest, sev_counts=sev_counts, by_stage=by_stage, total=len(all_rows),
            next_url=request.full_path,
        )

    @app.post("/findings/<int:finding_id>/override")
    def override_finding(finding_id: int):
        path = _db_path_of(app)
        reviewer = (request.form.get("reviewer") or "").strip()
        reason = (request.form.get("reason") or "").strip()
        decision = (request.form.get("decision") or "").strip()
        next_url = request.form.get("next") or url_for("findings")
        if not next_url.startswith("/"):
            next_url = url_for("findings")
        if decision not in DECISIONS:
            flash("Choose a valid override decision.", "error")
            return redirect(next_url)
        row = db.get_finding(finding_id, db_path=path)
        if row is None:
            flash(f"Finding #{finding_id} was not found.", "error")
            return redirect(next_url)
        if row["decision"] == "release" and decision == "release":
            flash("This finding is already released; no override was recorded.", "error")
            return redirect(next_url)
        try:
            out = db.add_override(finding_id, reviewer, reason, decision, db_path=path)
        except ValueError as exc:
            flash(str(exc), "error")
            return redirect(next_url)
        if out is None:
            flash(f"Finding #{finding_id} was not found.", "error")
        else:
            flash(
                f"Override recorded for finding #{finding_id} by {reviewer}: decision is now "
                f"{DECISION_LABEL.get(decision, decision)}. Written reason saved in the audit log.",
                "ok",
            )
        return redirect(next_url)

    # ------------------------------------------------------------------ Review & Resolution Desk
    @app.get("/review")
    def review_desk():
        path = _db_path_of(app)
        triage = review.build_triage(db_path=path)
        for rc in triage["root_causes"]:
            rc["cases"] = [_enrich_case(c, path) for c in rc["cases"]]
        return render_template("review.html", active="review", triage=triage)

    @app.route("/review/case/<int:finding_id>", methods=["GET", "POST"])
    def review_case(finding_id: int):
        path = _db_path_of(app)
        case = review.build_case(finding_id, db_path=path)
        if case is None:
            abort(404)
        if request.method == "POST":
            reviewer = (request.form.get("reviewer") or "").strip()
            rationale = (request.form.get("rationale") or "").strip()
            treatment = (request.form.get("treatment") or "").strip()
            authoritative_side = (request.form.get("authoritative_side") or "").strip()
            try:
                resolution = review.record_resolution(
                    case["representative_finding_id"], reviewer=reviewer, rationale=rationale,
                    treatment=treatment, authoritative_side=authoritative_side, db_path=path,
                )
            except ValueError as exc:
                flash(str(exc), "error")
                return redirect(url_for("review_case", finding_id=finding_id))
            if resolution is None:
                abort(404)
            flash(
                f"Resolution #{resolution['id']} recorded by {resolution['reviewer']} "
                f"({resolution['treatment'].replace('_', ' ')}).",
                "ok",
            )
            return redirect(url_for("review_resolution", resolution_id=resolution["id"]))
        if case.get("existing_resolution_id"):
            return redirect(url_for("review_resolution", resolution_id=case["existing_resolution_id"]))
        case = _enrich_case(case, path)
        return render_template(
            "review_case.html", active="review", case=case,
            finding_id=case["representative_finding_id"],
        )

    @app.get("/review/resolution/<int:resolution_id>")
    def review_resolution(resolution_id: int):
        path = _db_path_of(app)
        resolution = review.get_resolution_detail(resolution_id, db_path=path)
        if resolution is None:
            abort(404)
        resolution = _enrich_resolution(resolution, path)
        rule = resolution["rules"][0] if resolution.get("rules") else None
        return render_template(
            "review_resolution.html", active="review", resolution=resolution,
            case=resolution["case_view"], rule=rule,
        )

    @app.post("/review/resolution/<int:resolution_id>/retest")
    def review_resolution_retest(resolution_id: int):
        path = _db_path_of(app)
        corrected = (request.form.get("corrected_answer") or "").strip()
        try:
            provider = _provider_for_request()
            updated = review.retest_resolution(
                resolution_id, corrected, provider=provider, db_path=path
            )
        except ProviderError as exc:
            flash(_redact_session_secret(str(exc)), "error")
            return redirect(url_for("review_resolution", resolution_id=resolution_id))
        except ValueError as exc:
            flash(_redact_session_secret(str(exc)), "error")
            return redirect(url_for("review_resolution", resolution_id=resolution_id))
        except Exception as exc:  # noqa: BLE001 - never silently release on unexpected failure
            flash(
                f"Retest could not complete: {type(exc).__name__}: "
                f"{_redact_session_secret(str(exc))}",
                "error",
            )
            return redirect(url_for("review_resolution", resolution_id=resolution_id))
        if updated is None:
            abort(404)
        diff = updated.get("retest_diff") or {}
        corr = diff.get("corrected") or {}
        label = DECISION_LABEL.get(corr.get("decision") or "", corr.get("decision") or "")
        flash(
            f"Retest run #{updated.get('retest_run_id')} linked to resolution #{resolution_id}: "
            f"{corr.get('status') or 'unknown'} / {label}.",
            "ok",
        )
        return redirect(url_for("review_resolution", resolution_id=resolution_id))

    @app.post("/review/rule/<int:rule_id>/expire")
    def review_rule_expire(rule_id: int):
        path = _db_path_of(app)
        rule = next((r for r in db.list_precedence_rules(db_path=path) if int(r["id"]) == rule_id), None)
        if rule is None:
            abort(404)
        db.deactivate_precedence_rule(rule_id, status="expired", db_path=path)
        flash(
            f"Precedence rule #{rule_id} expired. New runs citing this conflict will hold for review again.",
            "ok",
        )
        return redirect(url_for("review_resolution", resolution_id=int(rule["resolution_id"])))

    # ------------------------------------------------------------------ Evaluation
    @app.get("/evaluation")
    def evaluation():
        path = _db_path_of(app)
        latest = db.get_latest_eval(db_path=path)
        report = latest["report"] if latest else None
        return render_template(
            "evaluation.html", active="evaluation", report=report, latest=latest,
            methods_order=["citation_exists", "single_judge", "greenline_combined"],
            method_labels={
                "citation_exists": "Citation exists only",
                "single_judge": "Single model judge",
                "greenline_combined": "GreenLine combined checks",
            },
        )

    # ------------------------------------------------------------------ errors
    @app.errorhandler(404)
    def not_found(_err):
        return render_template("error.html", code=404, message="That page or record was not found."), 404

    @app.errorhandler(500)
    def server_error(_err):
        return render_template("error.html", code=500, message="The request could not be completed."), 500

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("GREENLINE_HOST", "127.0.0.1")
    port = int(os.environ.get("GREENLINE_PORT", "5000"))
    debug = os.environ.get("GREENLINE_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
