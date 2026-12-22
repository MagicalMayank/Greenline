"""Pydantic schemas shared by ingestion, checking, scoring and the UI."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ChangeType = Literal[
    "Certainty",
    "Status",
    "Number or unit",
    "Scope",
    "Exception or negation",
    "Attribution",
    "Time",
    "Omission",
    "Citation mismatch",
]
ClaimStatus = Literal["supported", "altered", "contradicted", "unsupported", "unverifiable"]
Severity = Literal["S0", "S1", "S2", "S3"]
Decision = Literal["release", "release_with_warning", "hold_for_review", "block_and_escalate"]
FailureStage = Literal["source_conflict", "parsing", "retrieval", "generation", "checking"]
Dimension = Literal[
    "evidence_support", "numbers", "certainty_status", "scope_exceptions", "attribution", "citation"
]
Relation = Literal["supports", "partially_supports", "contradicts", "insufficient_evidence"]
SpanRole = Literal["primary", "definition", "footnote", "exception", "conflict", "supporting"]
AnswerFindingKind = Literal["omission", "conflict", "insufficient"]

CHANGE_TYPES: tuple[str, ...] = (
    "Certainty", "Status", "Number or unit", "Scope", "Exception or negation",
    "Attribution", "Time", "Omission", "Citation mismatch",
)
SEVERITIES: tuple[str, ...] = ("S0", "S1", "S2", "S3")
STATUSES: tuple[str, ...] = ("supported", "altered", "contradicted", "unsupported", "unverifiable")
FAILURE_STAGES: tuple[str, ...] = ("source_conflict", "parsing", "retrieval", "generation", "checking")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- ingest
class ChunkRec(StrictModel):
    id: str
    doc_id: str
    page_no: int = Field(ge=1)
    idx: int
    kind: Literal["paragraph", "heading", "table", "footnote"]
    heading: str = ""
    text: str
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    table_context: str = ""
    injection_flag: bool = False
    quality: float = Field(ge=0, le=1)
    doc_version: str
    meta: dict = Field(default_factory=dict)


class PageRec(StrictModel):
    doc_id: str
    page_no: int = Field(ge=1)
    text: str
    quality: float = Field(ge=0, le=1)
    flags: list[str] = Field(default_factory=list)


class DocRec(StrictModel):
    id: str
    title: str
    doc_type: str
    path: str
    url: Optional[str] = None
    access_date: Optional[str] = None
    doc_date: str = ""
    publisher: str = ""
    synthetic: bool = False
    sha256: str
    version: str
    page_count: int
    ingested_at: str = ""
    flagged_pages: int = 0


# --------------------------------------------------------------------------- retrieval / answer
class Passage(StrictModel):
    marker: str = ""
    chunk_id: str
    doc_id: str
    doc_title: str
    doc_date: str = ""
    page_no: int
    heading: str = ""
    kind: str = "paragraph"
    text: str
    table_context: str = ""
    score: float = 0.0
    quality: float = 1.0
    injection_flag: bool = False


class Citation(StrictModel):
    marker: str
    chunk_id: str


class GenerationResult(StrictModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    prompt_version: str = ""
    prompt_hash: str = ""
    mode: str = "mock"


class Quote(StrictModel):
    quote: str = Field(min_length=3)
    note: str = ""

    @field_validator("quote")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("quote too short")
        return v


class SemanticVerdict(StrictModel):
    """Validated structured output of the semantic comparison model call."""

    relation: Relation
    core_assertion: str = ""
    change_types: list[ChangeType] = Field(default_factory=list)
    evidence_quotes: list[Quote] = Field(default_factory=list)
    difference_summary: str = ""
    severity_hint: Severity = "S0"


class OmissionVerdict(StrictModel):
    kind: AnswerFindingKind
    detail: str
    evidence_quotes: list[Quote] = Field(default_factory=list)
    severity_hint: Severity = "S2"


class OmissionCheckResult(StrictModel):
    findings: list[OmissionVerdict] = Field(default_factory=list)
    prompt_version: str = ""
    prompt_hash: str = ""


# --------------------------------------------------------------------------- claims / evidence
class Claim(StrictModel):
    id: str
    index: int
    text: str
    answer_start: int
    answer_end: int
    citation_markers: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class DetFinding(StrictModel):
    check: str
    code: str
    change_type: Optional[ChangeType] = None
    dimension: Dimension
    rating: Optional[float] = Field(default=None, ge=0, le=1)
    hard_fail: bool = False
    severity: Optional[Severity] = None
    detail: str = ""
    claimed_value: str = ""
    source_value: str = ""
    evidence_quote: str = ""
    evidence_doc_id: str = ""
    evidence_page_no: Optional[int] = None


class EvidenceSpan(StrictModel):
    span_id: str
    role: SpanRole
    doc_id: str
    doc_title: str
    doc_date: str = ""
    page_no: int
    chunk_id: str
    quote: str
    char_start: int
    char_end: int
    verified: bool
    method: str = ""
    note: str = ""


class Conflict(StrictModel):
    metric: str
    value_a: str
    value_b: str
    span_a: EvidenceSpan
    span_b: EvidenceSpan
    detail: str = ""
    resolved_by_review: bool = False
    resolution_id: Optional[int] = None
    resolution_note: str = ""


class DimensionScore(StrictModel):
    dimension: Dimension
    label: str
    weight: int
    rating: Optional[float] = None  # None => not applicable, weight removed
    weighted: Optional[float] = None
    note: str = ""


class ScoreBreakdown(StrictModel):
    dimensions: list[DimensionScore]
    applicable_weight: float
    score: Optional[float] = None
    hard_fail: bool = False
    hard_fail_reasons: list[str] = Field(default_factory=list)


class Remediation(StrictModel):
    failure_stage: FailureStage
    suggested_fix: str
    owner: str
    due_date: str
    status: Literal["not_required", "open", "retest_passed", "retest_failed", "overridden"] = "open"
    retest_run_id: Optional[int] = None
    retest_result: Optional[str] = None
    overridden_by: Optional[str] = None
    override_reason: Optional[str] = None
    override_decision: Optional[Decision] = None
    original_decision: Optional[Decision] = None


class Difference(StrictModel):
    change_type: Optional[ChangeType] = None
    claimed: str
    source_says: str
    note: str = ""
    severity: Optional[Severity] = None


class ClaimResult(StrictModel):
    claim: Claim
    status: ClaimStatus
    change_types: list[ChangeType] = Field(default_factory=list)
    severity: Severity
    decision: Decision
    score: Optional[float] = None
    score_breakdown: ScoreBreakdown
    semantic: Optional[SemanticVerdict] = None
    semantic_verified: bool = False
    semantic_error: str = ""
    det_findings: list[DetFinding] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    differences: list[Difference] = Field(default_factory=list)
    remediation: Remediation
    rationale: str = ""
    cited_ok: bool = True
    duration_ms: int = 0
    resolved_by_review: bool = False
    resolution_ids: list[int] = Field(default_factory=list)


class AnswerFinding(StrictModel):
    id: str
    kind: AnswerFindingKind
    detail: str
    severity: Severity
    decision: Decision
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    failure_stage: FailureStage
    remediation: Remediation
    resolved_by_review: bool = False
    resolution_ids: list[int] = Field(default_factory=list)


class RunMeta(StrictModel):
    id: Optional[int] = None
    created_at: str = ""
    question: str
    answer: str
    provider: str
    model: str
    mode: str = "mock"
    prompt_version: str = ""
    prompt_hash: str = ""
    rules_version: int = 1
    rules_hash: str = ""
    dataset_version: str = ""
    doc_versions: dict[str, str] = Field(default_factory=dict)
    retrieval_query: str = ""
    answer_mode: str = "generated"
    retest_of: Optional[int] = None
    decision: Decision = "release"
    severity: Severity = "S0"
    duration_ms: int = 0


class RunResult(StrictModel):
    meta: RunMeta
    claims: list[ClaimResult] = Field(default_factory=list)
    findings: list[AnswerFinding] = Field(default_factory=list)
    conflicts: list[Conflict] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)
    decision: Decision = "release"
    severity: Severity = "S0"
    decision_reasons: list[str] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)


# --------------------------------------------------------------------------- evaluation
class GoldLabel(StrictModel):
    status: ClaimStatus
    change_types: list[ChangeType] = Field(default_factory=list)
    severity: Severity
    hard_fail: bool = False


class DatasetItem(StrictModel):
    id: str
    group: str
    split: Literal["dev", "test"]
    question: str
    claim: str
    cited_doc_id: Optional[str] = None
    cited_page_no: Optional[int] = None
    cited_chunk_id: Optional[str] = None
    support_chunk_id: Optional[str] = None
    cited_quote: str = ""
    changing_quote: str = ""
    kind: Literal["faithful", "natural_error", "planted_change"]
    notes: str = ""
    label: GoldLabel
    label_origin: str = "draft-generated"
    verified: bool = False


class MethodPrediction(StrictModel):
    status: ClaimStatus
    severity: Severity
    decision: Decision
    change_types: list[ChangeType] = Field(default_factory=list)
    flagged: bool
    correct: bool
    duration_ms: float = 0.0
    detail: str = ""


class EvalItemResult(StrictModel):
    item_id: str
    split: str
    group: str
    claim: str
    kind: str
    gold: GoldLabel
    gold_flagged: bool
    gold_severe: bool
    predictions: dict[str, MethodPrediction]


class MethodMetrics(StrictModel):
    method: str
    total: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    precision: Optional[float]
    recall: Optional[float]
    false_alarm_rate: Optional[float]
    missed_severe: int
    severe_total: int
    review_rate: float
    flagged: int
    accuracy: float
    status_correct: int = 0
    status_accuracy: float
    avg_ms: float
    total_ms: float
    by_change_type: dict[str, dict] = Field(default_factory=dict)
    by_severity: dict[str, dict] = Field(default_factory=dict)
    misses: list[str] = Field(default_factory=list)
    false_alarm_ids: list[str] = Field(default_factory=list)


class EvalReport(StrictModel):
    id: Optional[int] = None
    created_at: str = ""
    provider: str
    model: str
    mode: str
    dataset_path: str
    dataset_sha: str
    rules_hash: str
    total_items: int
    splits: dict[str, int]
    labels_verified: bool
    label_note: str
    mock_disclaimer: str
    methods: dict[str, MethodMetrics]
    by_change_type: dict[str, dict] = Field(default_factory=dict)
    by_severity: dict[str, dict] = Field(default_factory=dict)
    items: list[EvalItemResult] = Field(default_factory=list)
