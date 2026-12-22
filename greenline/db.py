"""SQLite persistence. One local file; no background services."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import config
from .schemas import AnswerFinding, ChunkRec, ClaimResult, DocRec, PageRec, RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    doc_type TEXT,
    path TEXT,
    url TEXT,
    access_date TEXT,
    doc_date TEXT,
    publisher TEXT,
    synthetic INTEGER DEFAULT 0,
    sha256 TEXT,
    version TEXT,
    page_count INTEGER,
    flagged_pages INTEGER DEFAULT 0,
    ingested_at TEXT,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    text TEXT NOT NULL,
    quality REAL NOT NULL,
    flags_json TEXT NOT NULL,
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    kind TEXT NOT NULL,
    heading TEXT,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    table_context TEXT,
    injection_flag INTEGER DEFAULT 0,
    quality REAL,
    doc_version TEXT,
    meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id, page_no, idx);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    mode TEXT,
    prompt_version TEXT,
    prompt_hash TEXT,
    rules_version INTEGER,
    rules_hash TEXT,
    dataset_version TEXT,
    doc_versions_json TEXT,
    decision TEXT,
    severity TEXT,
    answer_mode TEXT,
    retest_of INTEGER,
    duration_ms INTEGER,
    result_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    idx INTEGER DEFAULT 0,
    claim_text TEXT,
    summary TEXT,
    status TEXT,
    severity TEXT,
    decision TEXT,
    score REAL,
    change_types_json TEXT,
    failure_stage TEXT,
    created_at TEXT NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_run ON findings(run_id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    step TEXT NOT NULL,
    created_at TEXT NOT NULL,
    duration_ms REAL,
    model TEXT,
    prompt_version TEXT,
    payload_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, seq);
CREATE TABLE IF NOT EXISTS overrides (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id INTEGER NOT NULL,
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL,
    decision TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    mode TEXT,
    dataset_sha TEXT,
    rules_hash TEXT,
    report_json TEXT NOT NULL,
    report_md TEXT
);
CREATE TABLE IF NOT EXISTS resolutions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    rationale TEXT NOT NULL,
    treatment TEXT NOT NULL,
    root_cause TEXT NOT NULL,
    group_key TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'resolved',
    authoritative_side TEXT,
    rules_hash TEXT NOT NULL,
    question TEXT,
    claim_text TEXT,
    metric TEXT,
    case_json TEXT NOT NULL,
    finding_ids_json TEXT NOT NULL,
    doc_ids_json TEXT NOT NULL,
    winner_doc_id TEXT,
    winner_value TEXT,
    loser_doc_id TEXT,
    loser_value TEXT,
    statement TEXT,
    seeded_answer TEXT,
    retest_run_id INTEGER,
    retest_answer TEXT,
    retest_diff_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_resolutions_group ON resolutions(group_key);
CREATE TABLE IF NOT EXISTS resolution_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resolution_id INTEGER NOT NULL,
    finding_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL,
    relation TEXT NOT NULL,
    created_at TEXT NOT NULL,
    note TEXT,
    UNIQUE(resolution_id, finding_id, relation)
);
CREATE INDEX IF NOT EXISTS idx_resolution_links_finding ON resolution_links(finding_id);
CREATE INDEX IF NOT EXISTS idx_resolution_links_resolution ON resolution_links(resolution_id);
CREATE TABLE IF NOT EXISTS precedence_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resolution_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    statement TEXT NOT NULL,
    metric_tags_json TEXT NOT NULL,
    years_json TEXT NOT NULL,
    winner_doc_id TEXT NOT NULL,
    winner_version TEXT NOT NULL,
    winner_sha256 TEXT NOT NULL,
    winner_value TEXT NOT NULL,
    loser_doc_id TEXT NOT NULL,
    loser_version TEXT NOT NULL,
    loser_sha256 TEXT NOT NULL,
    loser_value TEXT NOT NULL,
    scope_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_precedence_resolution ON precedence_rules(resolution_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


# --------------------------------------------------------------------------- ingestion
def save_ingest(doc: DocRec, pages: list[PageRec], chunks: list[ChunkRec], db_path: Path | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.id,))
        conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc.id,))
        conn.execute(
            """INSERT OR REPLACE INTO documents
               (doc_id,title,doc_type,path,url,access_date,doc_date,publisher,synthetic,sha256,version,
                page_count,flagged_pages,ingested_at,meta_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                doc.id, doc.title, doc.doc_type, doc.path, doc.url, doc.access_date, doc.doc_date,
                doc.publisher, int(doc.synthetic), doc.sha256, doc.version, doc.page_count,
                doc.flagged_pages, doc.ingested_at or now_iso(), _dumps({"rules_version": 1}),
            ),
        )
        conn.executemany(
            "INSERT INTO pages (doc_id,page_no,text,quality,flags_json) VALUES (?,?,?,?,?)",
            [(p.doc_id, p.page_no, p.text, p.quality, _dumps(p.flags)) for p in pages],
        )
        conn.executemany(
            """INSERT INTO chunks (id,doc_id,page_no,idx,kind,heading,text,char_start,char_end,table_context,
                                   injection_flag,quality,doc_version,meta_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    c.id, c.doc_id, c.page_no, c.idx, c.kind, c.heading, c.text, c.char_start, c.char_end,
                    c.table_context, int(c.injection_flag), c.quality, c.doc_version, _dumps(c.meta),
                )
                for c in chunks
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _row_to_doc(row: sqlite3.Row) -> DocRec:
    return DocRec(
        id=row["doc_id"], title=row["title"], doc_type=row["doc_type"] or "", path=row["path"] or "",
        url=row["url"], access_date=row["access_date"], doc_date=row["doc_date"] or "",
        publisher=row["publisher"] or "", synthetic=bool(row["synthetic"]), sha256=row["sha256"] or "",
        version=row["version"] or "", page_count=row["page_count"] or 0,
        ingested_at=row["ingested_at"] or "", flagged_pages=row["flagged_pages"] or 0,
    )


def list_documents(db_path: Path | None = None) -> list[DocRec]:
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM documents ORDER BY synthetic, title").fetchall()
        return [_row_to_doc(r) for r in rows]
    finally:
        conn.close()


def get_document(doc_id: str, db_path: Path | None = None) -> DocRec | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return _row_to_doc(row) if row else None
    finally:
        conn.close()


def doc_versions(db_path: Path | None = None) -> dict[str, str]:
    return {d.id: d.version for d in list_documents(db_path)}


def _row_to_chunk(row: sqlite3.Row) -> ChunkRec:
    return ChunkRec(
        id=row["id"], doc_id=row["doc_id"], page_no=row["page_no"], idx=row["idx"], kind=row["kind"],
        heading=row["heading"] or "", text=row["text"], char_start=row["char_start"],
        char_end=row["char_end"], table_context=row["table_context"] or "",
        injection_flag=bool(row["injection_flag"]), quality=row["quality"] if row["quality"] is not None else 1.0,
        doc_version=row["doc_version"] or "", meta=json.loads(row["meta_json"] or "{}"),
    )


def list_chunks(doc_ids: Iterable[str] | None = None, db_path: Path | None = None) -> list[ChunkRec]:
    conn = connect(db_path)
    try:
        if doc_ids:
            ids = list(doc_ids)
            q = ",".join("?" * len(ids))
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE doc_id IN ({q}) ORDER BY doc_id, page_no, idx", ids
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM chunks ORDER BY doc_id, page_no, idx").fetchall()
        return [_row_to_chunk(r) for r in rows]
    finally:
        conn.close()


def get_chunks(chunk_ids: Iterable[str], db_path: Path | None = None) -> dict[str, ChunkRec]:
    ids = list(dict.fromkeys(chunk_ids))
    if not ids:
        return {}
    conn = connect(db_path)
    try:
        q = ",".join("?" * len(ids))
        rows = conn.execute(f"SELECT * FROM chunks WHERE id IN ({q})", ids).fetchall()
        return {r["id"]: _row_to_chunk(r) for r in rows}
    finally:
        conn.close()


def get_page(doc_id: str, page_no: int, db_path: Path | None = None) -> PageRec | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM pages WHERE doc_id = ? AND page_no = ?", (doc_id, page_no)).fetchone()
        if not row:
            return None
        return PageRec(
            doc_id=row["doc_id"], page_no=row["page_no"], text=row["text"], quality=row["quality"],
            flags=json.loads(row["flags_json"] or "[]"),
        )
    finally:
        conn.close()


def get_pages_for_doc(doc_id: str, db_path: Path | None = None) -> list[PageRec]:
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM pages WHERE doc_id = ? ORDER BY page_no", (doc_id,)).fetchall()
        return [
            PageRec(doc_id=r["doc_id"], page_no=r["page_no"], text=r["text"], quality=r["quality"],
                    flags=json.loads(r["flags_json"] or "[]"))
            for r in rows
        ]
    finally:
        conn.close()


# --------------------------------------------------------------------------- runs / findings
def save_run(result: RunResult, db_path: Path | None = None) -> int:
    conn = connect(db_path)
    try:
        meta = result.meta
        created = meta.created_at or now_iso()
        cur = conn.execute(
            """INSERT INTO runs (created_at,question,answer,provider,model,mode,prompt_version,prompt_hash,
                                 rules_version,rules_hash,dataset_version,doc_versions_json,decision,severity,
                                 answer_mode,retest_of,duration_ms,result_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                created, meta.question, meta.answer, meta.provider, meta.model, meta.mode, meta.prompt_version,
                meta.prompt_hash, meta.rules_version, meta.rules_hash, meta.dataset_version,
                _dumps(meta.doc_versions), result.decision, result.severity, meta.answer_mode, meta.retest_of,
                meta.duration_ms, "{}",
            ),
        )
        run_id = int(cur.lastrowid)
        result.meta.id = run_id
        result.meta.created_at = created
        for cr in result.claims:
            cur_f = conn.execute(
                """INSERT INTO findings (run_id,kind,idx,claim_text,summary,status,severity,decision,score,
                                         change_types_json,failure_stage,created_at,result_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id, "claim", cr.claim.index, cr.claim.text, cr.rationale, cr.status, cr.severity,
                    cr.decision, cr.score, _dumps(cr.change_types), cr.remediation.failure_stage, created,
                    cr.model_dump_json(),
                ),
            )
            for rid in cr.resolution_ids:
                conn.execute(
                    """INSERT OR IGNORE INTO resolution_links
                       (resolution_id,finding_id,run_id,relation,created_at,note)
                       VALUES (?,?,?,?,?,?)""",
                    (int(rid), int(cur_f.lastrowid), run_id, "resolved_by_review", created,
                     "Matched an active source-precedence rule created by review."),
                )
        for fi, f in enumerate(result.findings):
            cur_f = conn.execute(
                """INSERT INTO findings (run_id,kind,idx,claim_text,summary,status,severity,decision,score,
                                         change_types_json,failure_stage,created_at,result_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id, "answer", fi, f.detail, f.detail, f.kind, f.severity, f.decision, None, "[]",
                    f.failure_stage, created, f.model_dump_json(),
                ),
            )
            for rid in f.resolution_ids:
                conn.execute(
                    """INSERT OR IGNORE INTO resolution_links
                       (resolution_id,finding_id,run_id,relation,created_at,note)
                       VALUES (?,?,?,?,?,?)""",
                    (int(rid), int(cur_f.lastrowid), run_id, "resolved_by_review", created,
                     "Matched an active source-precedence rule created by review."),
                )
        conn.execute("UPDATE runs SET result_json = ? WHERE id = ?", (result.model_dump_json(), run_id))
        for ev in result.events:
            conn.execute(
                """INSERT INTO events (run_id,seq,step,created_at,duration_ms,model,prompt_version,payload_json)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (run_id, ev.get("seq", 0), ev.get("step", ""), created, ev.get("duration_ms", 0),
                 ev.get("model", ""), ev.get("prompt_version", ""), _dumps(ev.get("payload", {}))),
            )
        conn.commit()
        return run_id
    finally:
        conn.close()


def update_run_result(run_id: int, result: RunResult, db_path: Path | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.execute("UPDATE runs SET result_json = ? WHERE id = ?", (result.model_dump_json(), run_id))
        conn.commit()
    finally:
        conn.close()


def get_run(run_id: int, db_path: Path | None = None) -> RunResult | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT result_json FROM runs WHERE id = ?", (run_id,)).fetchone()
        if not row:
            return None
        return RunResult.model_validate_json(row["result_json"])
    finally:
        conn.close()


def list_runs(limit: int = 50, db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """SELECT id, created_at, question, answer, decision, severity, provider, model, mode, retest_of,
                      answer_mode FROM runs ORDER BY id DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _finding_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["change_types"] = json.loads(d.get("change_types_json") or "[]")
    raw = json.loads(d.get("result_json") or "{}")
    if d["kind"] == "claim":
        d["result"] = ClaimResult.model_validate(raw).model_dump()
    else:
        d["result"] = AnswerFinding.model_validate(raw).model_dump()
    return d


def list_findings(
    *,
    severity: str | None = None,
    change_type: str | None = None,
    failure_stage: str | None = None,
    status: str | None = None,
    decision: str | None = None,
    run_id: int | None = None,
    latest_run_only: bool = False,
    exclude_released: bool = False,
    db_path: Path | None = None,
) -> list[dict]:
    conn = connect(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if latest_run_only:
            clauses.append("run_id = (SELECT MAX(id) FROM runs)")
        if exclude_released:
            clauses.append("decision NOT IN ('release')")
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if failure_stage:
            clauses.append("failure_stage = ?")
            params.append(failure_stage)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if decision:
            clauses.append("decision = ?")
            params.append(decision)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM findings {where} ORDER BY CASE severity WHEN 'S3' THEN 0 WHEN 'S2' THEN 1 "
            f"WHEN 'S1' THEN 2 ELSE 3 END, id DESC",
            params,
        ).fetchall()
        out = []
        for r in rows:
            d = _finding_row(r)
            if change_type and change_type not in d["change_types"]:
                continue
            out.append(d)
        return out
    finally:
        conn.close()


def get_finding(finding_id: int, db_path: Path | None = None) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
        return _finding_row(row) if row else None
    finally:
        conn.close()


def get_run_findings(run_id: int, db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM findings WHERE run_id = ? ORDER BY CASE kind WHEN 'claim' THEN 0 ELSE 1 END, idx, id",
            (run_id,),
        ).fetchall()
        return [_finding_row(r) for r in rows]
    finally:
        conn.close()


def get_events(run_id: int, db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM events WHERE run_id = ? ORDER BY seq, id", (run_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.get("payload_json") or "{}")
            out.append(d)
        return out
    finally:
        conn.close()


def _mutate_finding_result(conn: sqlite3.Connection, finding: dict, mutate) -> dict:
    raw = json.loads(json.dumps(finding["result"]))
    mutate(raw)
    conn.execute(
        "UPDATE findings SET decision = ?, severity = ?, status = ?, result_json = ? WHERE id = ?",
        (raw["decision"], raw["severity"], raw.get("status", finding["status"]), _dumps(raw), finding["id"]),
    )
    return raw


def update_remediation(
    finding_id: int, *, status: str, retest_run_id: int | None = None, retest_result: str | None = None,
    db_path: Path | None = None,
) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
        if not row:
            return None
        finding = _finding_row(row)

        def mutate(raw: dict) -> None:
            rem = raw["remediation"]
            rem["status"] = status
            if retest_run_id is not None:
                rem["retest_run_id"] = retest_run_id
            if retest_result is not None:
                rem["retest_result"] = retest_result

        out = _mutate_finding_result(conn, finding, mutate)
        # keep runs.result_json in sync
        run_row = conn.execute("SELECT result_json FROM runs WHERE id = ?", (finding["run_id"],)).fetchone()
        if run_row:
            rr = json.loads(run_row["result_json"])
            idx = finding["idx"]
            if finding["kind"] == "claim":
                for c in rr.get("claims", []):
                    if c["claim"]["index"] == idx:
                        c["remediation"].update(out["remediation"])
            else:
                for f in rr.get("findings", []):
                    if f["id"] == finding["claim_text"] or f["id"] == out["id"]:
                        f["remediation"].update(out["remediation"])
            conn.execute("UPDATE runs SET result_json = ? WHERE id = ?", (_dumps(rr), finding["run_id"]))
        conn.commit()
        return out
    finally:
        conn.close()


def add_override(
    finding_id: int, reviewer: str, reason: str, decision: str, db_path: Path | None = None
) -> dict | None:
    """Record a reviewer override. A written reason is mandatory (enforced here too)."""
    reviewer = (reviewer or "").strip()
    reason = (reason or "").strip()
    if len(reason) < 10:
        raise ValueError("A written reason of at least 10 characters is required for an override.")
    if not reviewer:
        raise ValueError("Reviewer name is required for an override.")
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM findings WHERE id = ?", (finding_id,)).fetchone()
        if not row:
            return None
        finding = _finding_row(row)

        def mutate(raw: dict) -> None:
            rem = raw["remediation"]
            if rem.get("original_decision") is None:
                rem["original_decision"] = raw["decision"]
            rem["status"] = "overridden"
            rem["overridden_by"] = reviewer
            rem["override_reason"] = reason
            rem["override_decision"] = decision
            raw["decision"] = decision

        out = _mutate_finding_result(conn, finding, mutate)
        conn.execute(
            "INSERT INTO overrides (finding_id,reviewer,reason,decision,created_at) VALUES (?,?,?,?,?)",
            (finding_id, reviewer, reason, decision, now_iso()),
        )
        conn.commit()
        run_row = conn.execute("SELECT result_json FROM runs WHERE id = ?", (finding["run_id"],)).fetchone()
        if run_row:
            rr = json.loads(run_row["result_json"])
            if finding["kind"] == "claim":
                for c in rr.get("claims", []):
                    if c["claim"]["index"] == finding["idx"]:
                        c["remediation"].update(out["remediation"])
                        c["decision"] = decision
            else:
                for f in rr.get("findings", []):
                    if f["id"] == out["id"]:
                        f["remediation"].update(out["remediation"])
                        f["decision"] = decision
            rr["decision"] = config.worst_decision(
                *[c["decision"] for c in rr.get("claims", [])],
                *[f["decision"] for f in rr.get("findings", [])],
            )
            rr["severity"] = config.max_severity(
                *[c["severity"] for c in rr.get("claims", [])],
                *[f["severity"] for f in rr.get("findings", [])],
            )
            conn.execute("UPDATE runs SET result_json = ?, decision = ?, severity = ? WHERE id = ?",
                         (_dumps(rr), rr["decision"], rr["severity"], finding["run_id"]))
            conn.execute("UPDATE findings SET decision = ? WHERE run_id = ? AND id = ?",
                         (decision, finding["run_id"], finding_id))
            conn.commit()
        return out
    finally:
        conn.close()


def list_overrides(finding_id: int | None = None, db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        if finding_id is not None:
            rows = conn.execute("SELECT * FROM overrides WHERE finding_id = ? ORDER BY id", (finding_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM overrides ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# --------------------------------------------------------------------------- evaluation storage
def save_eval(report: dict, report_md: str, db_path: Path | None = None) -> int:
    conn = connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO evals (created_at,provider,model,mode,dataset_sha,rules_hash,report_json,report_md) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (report.get("created_at", now_iso()), report.get("provider"), report.get("model"),
             report.get("mode"), report.get("dataset_sha"), report.get("rules_hash"),
             _dumps(report), report_md),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_latest_eval(db_path: Path | None = None) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM evals ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        d = dict(row)
        d["report"] = json.loads(d["report_json"])
        return d
    finally:
        conn.close()


def get_eval(eval_id: int, db_path: Path | None = None) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM evals WHERE id = ?", (eval_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["report"] = json.loads(d["report_json"])
        return d
    finally:
        conn.close()


# --------------------------------------------------------------------------- review & resolution desk
def _json_or(default: Any, raw: Any) -> Any:
    if raw is None or raw == "":
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _row_to_resolution(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["case"] = _json_or({}, d.pop("case_json", "{}"))
    d["finding_ids"] = _json_or([], d.pop("finding_ids_json", "[]"))
    d["doc_ids"] = _json_or([], d.pop("doc_ids_json", "[]"))
    d["retest_diff"] = _json_or(None, d.pop("retest_diff_json", None))
    return d


def save_resolution(record: dict, links: list[dict], rule: dict | None = None,
                    db_path: Path | None = None) -> int:
    """Insert a resolution, its affected-finding links and optional precedence rule."""
    conn = connect(db_path)
    try:
        cur = conn.execute(
            """INSERT INTO resolutions
               (created_at,reviewer,rationale,treatment,root_cause,group_key,status,authoritative_side,
                rules_hash,question,claim_text,metric,case_json,finding_ids_json,doc_ids_json,
                winner_doc_id,winner_value,loser_doc_id,loser_value,statement,seeded_answer,
                retest_run_id,retest_answer,retest_diff_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                record["created_at"], record["reviewer"], record["rationale"], record["treatment"],
                record["root_cause"], record["group_key"], record.get("status", "resolved"),
                record.get("authoritative_side") or None, record["rules_hash"],
                record.get("question") or "", record.get("claim_text") or "", record.get("metric") or "",
                _dumps(record.get("case") or {}), _dumps(record.get("finding_ids") or []),
                _dumps(record.get("doc_ids") or []), record.get("winner_doc_id"),
                record.get("winner_value"), record.get("loser_doc_id"), record.get("loser_value"),
                record.get("statement") or "", record.get("seeded_answer"),
                record.get("retest_run_id"), record.get("retest_answer"),
                _dumps(record["retest_diff"]) if record.get("retest_diff") is not None else None,
            ),
        )
        resolution_id = int(cur.lastrowid)
        for link in links:
            conn.execute(
                """INSERT OR IGNORE INTO resolution_links
                   (resolution_id,finding_id,run_id,relation,created_at,note)
                   VALUES (?,?,?,?,?,?)""",
                (resolution_id, int(link["finding_id"]), int(link["run_id"]),
                 link.get("relation", "settled"), link.get("created_at") or record["created_at"],
                 link.get("note") or ""),
            )
        if rule is not None:
            conn.execute(
                """INSERT INTO precedence_rules
                   (resolution_id,created_at,status,statement,metric_tags_json,years_json,
                    winner_doc_id,winner_version,winner_sha256,winner_value,
                    loser_doc_id,loser_version,loser_sha256,loser_value,scope_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    resolution_id, rule.get("created_at") or record["created_at"],
                    rule.get("status", "active"), rule["statement"], _dumps(rule.get("metric_tags") or []),
                    _dumps(rule.get("years") or []), rule["winner_doc_id"], rule["winner_version"],
                    rule["winner_sha256"], rule["winner_value"], rule["loser_doc_id"],
                    rule["loser_version"], rule["loser_sha256"], rule["loser_value"],
                    _dumps(rule.get("scope") or {}),
                ),
            )
        conn.commit()
        return resolution_id
    finally:
        conn.close()


def get_resolution(resolution_id: int, db_path: Path | None = None) -> dict | None:
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT * FROM resolutions WHERE id = ?", (resolution_id,)).fetchone()
        return _row_to_resolution(row) if row else None
    finally:
        conn.close()


def list_resolutions(db_path: Path | None = None) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT * FROM resolutions ORDER BY id DESC").fetchall()
        return [_row_to_resolution(r) for r in rows]
    finally:
        conn.close()


def update_resolution_retest(
    resolution_id: int, *, retest_answer: str, retest_run_id: int, retest_diff: dict,
    db_path: Path | None = None,
) -> dict | None:
    conn = connect(db_path)
    try:
        conn.execute(
            """UPDATE resolutions
               SET retest_answer = ?, retest_run_id = ?, retest_diff_json = ?
               WHERE id = ?""",
            (retest_answer, int(retest_run_id), _dumps(retest_diff), int(resolution_id)),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM resolutions WHERE id = ?", (int(resolution_id),)).fetchone()
        return _row_to_resolution(row) if row else None
    finally:
        conn.close()


def add_resolution_link(
    resolution_id: int, finding_id: int, run_id: int, relation: str, *, note: str = "",
    created_at: str | None = None, db_path: Path | None = None,
) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            """INSERT OR IGNORE INTO resolution_links
               (resolution_id,finding_id,run_id,relation,created_at,note)
               VALUES (?,?,?,?,?,?)""",
            (int(resolution_id), int(finding_id), int(run_id), relation, created_at or now_iso(), note),
        )
        conn.commit()
    finally:
        conn.close()


def _row_to_resolution_link(row: sqlite3.Row) -> dict:
    return dict(row)


def get_resolution_links(
    *, resolution_id: int | None = None, finding_id: int | None = None,
    relation: str | None = None, db_path: Path | None = None,
) -> list[dict]:
    conn = connect(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if resolution_id is not None:
            clauses.append("resolution_id = ?")
            params.append(int(resolution_id))
        if finding_id is not None:
            clauses.append("finding_id = ?")
            params.append(int(finding_id))
        if relation is not None:
            clauses.append("relation = ?")
            params.append(relation)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM resolution_links {where} ORDER BY id", params
        ).fetchall()
        return [_row_to_resolution_link(r) for r in rows]
    finally:
        conn.close()


def resolution_link_map(db_path: Path | None = None) -> dict[int, dict]:
    """Map finding id -> latest resolution link (settled / accepted / resolved_by_review)."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """SELECT l.*, r.reviewer, r.treatment, r.rationale, r.status AS resolution_status,
                      r.statement, r.created_at AS resolved_at
               FROM resolution_links l JOIN resolutions r ON r.id = l.resolution_id
               WHERE l.relation IN ('settled', 'accepted_unresolved', 'resolved_by_review')
               ORDER BY l.id ASC"""
        ).fetchall()
        out: dict[int, dict] = {}
        for r in rows:
            out[int(r["finding_id"])] = dict(r)
        return out
    finally:
        conn.close()


def _row_to_rule(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["metric_tags"] = _json_or([], d.pop("metric_tags_json", "[]"))
    d["years"] = _json_or([], d.pop("years_json", "[]"))
    d["scope"] = _json_or({}, d.pop("scope_json", "{}"))
    return d


def list_precedence_rules(
    *, active_only: bool = False, resolution_id: int | None = None,
    db_path: Path | None = None,
) -> list[dict]:
    conn = connect(db_path)
    try:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("status = 'active'")
        if resolution_id is not None:
            clauses.append("resolution_id = ?")
            params.append(int(resolution_id))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT * FROM precedence_rules {where} ORDER BY id DESC", params
        ).fetchall()
        return [_row_to_rule(r) for r in rows]
    finally:
        conn.close()


def deactivate_precedence_rule(rule_id: int, *, status: str = "expired", db_path: Path | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.execute("UPDATE precedence_rules SET status = ? WHERE id = ?", (status, int(rule_id)))
        conn.commit()
    finally:
        conn.close()
