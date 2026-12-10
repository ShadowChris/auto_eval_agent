"""The two-dimension fact-check contract and its audit fields."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

Relevance = Literal["relevant", "partial", "irrelevant"]
Truthfulness = Literal["ok", "nok", "unclear", "na"]
Coverage = Literal["complete", "incomplete", "none"]
FindingStatus = Literal["supported", "contradicted", "unclear"]
ReasonCode = Literal[
    "supported", "wrong_entity", "wrong_time_or_version", "wrong_number", "fact_error",
    "ambiguous_reference", "source_conflict", "missing_evidence", "not_checked",
]
REFUTATION_CODES = frozenset({"wrong_entity", "wrong_time_or_version", "wrong_number", "fact_error"})
RELEVANCE_LABELS = {"relevant": "相关", "partial": "部分相关", "irrelevant": "不相关"}
TRUTHFULNESS_LABELS = {"ok": "核验通过", "nok": "有事实错误", "unclear": "无法确认", "na": "不适用"}

FactText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
ReasonText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)]


class FactCheckEvidence(BaseModel, frozen=True):
    id: str
    kind: Literal["search", "page", "calculation", "context"]
    title: str
    excerpt: str
    url: str | None = None
    provider: str | None = None


class FactCheckSearchCall(BaseModel, frozen=True):
    query: str
    status: Literal["ok", "empty", "timeout", "error", "invalid_query"]
    hits: list[FactCheckEvidence]


class FactCitation(BaseModel, extra="forbid"):
    evidence_id: Annotated[str, StringConstraints(pattern=r"^E[1-9][0-9]*$", max_length=12)]
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=350)]


class FactObservation(BaseModel, extra="forbid"):
    fact: FactText
    reason_code: ReasonCode
    reason: ReasonText
    citations: list[FactCitation] = Field(default_factory=list, max_length=4)


class FactFinding(FactObservation):
    status: FindingStatus


class FactCheckDraft(BaseModel, extra="forbid"):
    relevance: Relevance
    relevance_reason: ReasonText
    fact_count: int = Field(ge=0, strict=True)
    coverage: Coverage
    facts: list[FactObservation] = Field(max_length=8)

    @model_validator(mode="after")
    def check_coverage(self) -> FactCheckDraft:
        if self.coverage == "none" and self.facts:
            raise ValueError("无可核验事实时事实列表必须为空")
        if self.coverage == "complete" and not self.facts:
            raise ValueError("完整核验必须列出待核验事实")
        return self


class FactCheckResult(BaseModel):
    relevance: Relevance
    relevance_reason: str
    truthfulness: Truthfulness
    truthfulness_reason: str
    rationale: str
    coverage: Coverage
    facts: list[FactFinding]
    evidence: list[FactCheckEvidence]
    used_search: bool
    truncated: bool
    tool_trace: list[str]
    search_calls: list[FactCheckSearchCall] = Field(default_factory=list)
