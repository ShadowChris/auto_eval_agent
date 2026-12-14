"""One short judge session, then deterministic evidence-gated aggregation."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from unicodedata import normalize

from pydantic import ValidationError

from ...observability import log_event
from ...schema import EvalItem
from ..base import JudgeClient, JudgeOutputParseError, JudgeReply
from ..tools import SearchHit
from .evidence import FactEvidenceRecorder
from .prompt import SYSTEM_PROMPT
from .schema import (
    REFUTATION_CODES,
    FactCheckDraft,
    FactCheckEvidence,
    FactCheckResult,
    FactCheckSearchCall,
    FactFinding,
    FactObservation,
)

FACT_CHECK_MAX_ROUNDS = 6
FACT_CHECK_FINAL_OUTPUT_ATTEMPTS = 3
_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n?```", re.I | re.S)
_FACTS_CLOSURE = re.compile(r"\]\s*\}\s*")


class FactCheckOutputError(JudgeOutputParseError):
    def __init__(self, message: str, *, raw_output: str, judge: str, model: str, search_calls: list[FactCheckSearchCall]):
        super().__init__(message, raw_output=raw_output, repair_output="", judge=judge, model=model)
        self.search_calls = search_calls


class _DuplicateDraftKey(ValueError):
    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(key)


def _unique_draft_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateDraftKey(key)
        result[key] = value
    return result


_DRAFT_DECODER = json.JSONDecoder(object_pairs_hook=_unique_draft_object)


def _close_draft_tail(text: str) -> dict | None:
    # The last fact object or the entire facts array must already be closed.
    suffix = {"}": "]}", "]": "}"}.get(text[-1:])
    if suffix is None:
        return None
    try:
        value = _DRAFT_DECODER.decode(text + suffix)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or next(reversed(value), None) != "facts":
        return None
    facts = value["facts"]
    if not isinstance(facts, list) or (suffix == "]}" and (not facts or not isinstance(facts[-1], dict))):
        return None
    return value


def _load_draft_json(raw: str) -> object:
    text = raw.strip()
    if fence := _JSON_FENCE.fullmatch(text):
        text = fence[1].strip()
    try:
        return _DRAFT_DECODER.decode(text)
    except json.JSONDecodeError as exc:
        if exc.pos == len(text) and (closed := _close_draft_tail(text)) is not None:
            log_event("事实性校验", "已补全事实列表尾部闭合符")
            return closed
        # Some replies begin as an object, then escape the entire remaining JSON suffix.
        # Recover only if decoding one string layer yields a complete JSON value.
        if text[exc.pos:].startswith('\\"'):
            try:
                suffix = json.loads('"' + text[exc.pos:] + '"')
                value = _DRAFT_DECODER.decode(text[:exc.pos] + suffix)
            except json.JSONDecodeError:
                pass
            else:
                log_event("事实性校验", "已恢复重复转义的 JSON 后缀")
                return value
        # Only recover the observed `{"facts":[first]},second]},third]}` shape.
        # Parse individual objects as written; never synthesize facts, citations or fields.
        if exc.msg != "Extra data" or not text[exc.pos:].startswith(","):
            raise
        prefix, end = _DRAFT_DECODER.raw_decode(text)
        tail = text[end:].lstrip()
        if not (isinstance(prefix, dict) and isinstance(prefix.get("facts"), list)
                and prefix["facts"] and next(reversed(prefix)) == "facts"):
            raise
        extra = []
        while tail.startswith(","):
            try:
                fact, offset = _DRAFT_DECODER.raw_decode(tail[1:].lstrip())
            except json.JSONDecodeError:
                raise exc from None
            if not isinstance(fact, dict):
                raise
            extra.append(fact)
            tail = tail[1:].lstrip()[offset:].lstrip()
            if closure := _FACTS_CLOSURE.match(tail):
                tail = tail[closure.end():]
                if not tail:
                    log_event("事实性校验", "已恢复提前闭合的事实列表", details={"恢复事实数": len(extra)})
                    return {**prefix, "facts": [*prefix["facts"], *extra]}
        raise


def _validate_draft(raw: str, *, client: JudgeClient, search_calls: list[FactCheckSearchCall]) -> FactCheckDraft:
    try:
        payload = _load_draft_json(raw)
        if isinstance(payload, dict) and isinstance(payload.get("facts"), list) and payload.get("facts2") == []:
            payload.pop("facts2")
            log_event("事实性校验", "已忽略空的 facts2 字段")
        return FactCheckDraft.model_validate(payload)
    except json.JSONDecodeError as exc:
        detail = f"JSON 语法错误（第 {exc.lineno} 行，第 {exc.colno} 列）"
    except _DuplicateDraftKey as exc:
        detail = f"JSON 含重复字段（{exc.key[:80]}）"
    except ValidationError as exc:
        fields = [".".join(map(str, error["loc"])) or "根对象" for error in exc.errors(include_input=False)[:4]]
        detail = f"字段校验失败（{', '.join(fields)}）"
    raise FactCheckOutputError(
        f"事实性校验输出失败：{detail}，不计入判定结果",
        raw_output=raw, judge=client.cfg.name, model=client.model, search_calls=search_calls,
    ) from None


def _normalized(value: str) -> str:
    return " ".join(normalize("NFKC", value).split())


def _ground_finding(fact: FactObservation, records: dict[str, FactCheckEvidence]) -> FactFinding:
    citations = []
    seen = set()
    for citation in fact.citations:
        record = records.get(citation.evidence_id)
        quote = _normalized(citation.quote)
        key = (citation.evidence_id, quote)
        if record and quote and key not in seen and quote in _normalized(record.excerpt):
            citations.append(citation)
            seen.add(key)

    reason_code, reason = fact.reason_code, fact.reason
    status = "unclear"
    if reason_code == "supported" or reason_code in REFUTATION_CODES:
        if not citations:
            reason_code = "missing_evidence"
            reason = "没有可复核的原文引用，无法确认或反驳这条事实。"
        else:
            status = "supported" if reason_code == "supported" else "contradicted"
    return FactFinding(
        fact=fact.fact, reason_code=reason_code, reason=reason,
        citations=citations, status=status,
    )


def assemble_result(draft: FactCheckDraft, records: dict[str, FactCheckEvidence], reply: JudgeReply) -> FactCheckResult:
    facts = [_ground_finding(fact, records) for fact in draft.facts]
    # A duplicate claim with competing conclusions is not an established error.
    claim_signals: dict[str, set[str]] = {}
    for fact in facts:
        key = _normalized(fact.fact).strip("。.!！?？")
        claim_signals.setdefault(key, set()).add(
            "source_conflict" if fact.reason_code == "source_conflict" else fact.status,
        )
    for i, fact in enumerate(facts):
        signals = claim_signals[_normalized(fact.fact).strip("。.!！?？")]
        if {"supported", "contradicted"} <= signals or ("source_conflict" in signals and fact.status != "unclear"):
            facts[i] = fact.model_copy(update={
                "status": "unclear", "reason_code": "source_conflict",
                "reason": "同一事实的查证结论有冲突，无法确认。",
            })
    rejected = [fact for fact in facts if fact.status == "contradicted"]
    unknown = [fact for fact in facts if fact.status == "unclear"]
    count_mismatch = len(facts) != draft.fact_count
    coverage = "incomplete" if reply.truncated or count_mismatch else draft.coverage
    if rejected:
        truthfulness, selected = "nok", rejected
    elif coverage == "none":
        truthfulness, selected = "na", []
    elif unknown or coverage == "incomplete":
        truthfulness, selected = "unclear", unknown
    else:
        truthfulness, selected = "ok", facts

    if selected:
        main = selected[0]
        reason = f"「{main.fact.rstrip('。！!？?')}」：{main.reason}"
    elif reply.truncated:
        reason = "达到查证轮次上限，未能覆盖全部事实。"
    elif count_mismatch:
        reason = f"识别到 {draft.fact_count} 条事实，但返回 {len(facts)} 条明细，未能完成全部核验。"
    elif coverage == "none":
        reason = "回答没有提出可客观核验的事实。"
    else:
        reason = "未能覆盖全部待核验事实。"
    if coverage == "incomplete" and selected:
        reason = f"{reason.rstrip('。！!？?')}；另有事实未完成核验。"
    cited = {citation.evidence_id for fact in facts for citation in fact.citations}
    return FactCheckResult(
        relevance=draft.relevance, relevance_reason=draft.relevance_reason,
        truthfulness=truthfulness, truthfulness_reason=reason,
        rationale=f"相关性：{draft.relevance_reason.rstrip('。；！？')}；真实性：{reason.rstrip('。；！？')}。",
        coverage=coverage, facts=facts, evidence=[record for key, record in records.items() if key in cited],
        used_search=reply.used_search, truncated=reply.truncated, tool_trace=reply.tool_trace,
    )


class FactCheckJudge:
    def __init__(self, client: JudgeClient, search: Callable[[str], list[SearchHit]]) -> None:
        self.client = client
        self.search = search

    async def evaluate(self, item: EvalItem, answer: str) -> FactCheckResult:
        evidence = FactEvidenceRecorder(self.search)
        sample = {"query": item.question, "answer": answer}
        if item.context:
            sample["context"] = item.context
            sample["context_evidence_id"] = evidence.context(item.context)
        draft: FactCheckDraft | None = None

        def validate_final(content: str) -> None:
            nonlocal draft
            draft = _validate_draft(content, client=self.client, search_calls=evidence.search_calls)

        reply = await self.client.complete(
            SYSTEM_PROMPT, json.dumps(sample, ensure_ascii=False),
            tool_overrides={"web_search": evidence.search, "fetch_page": evidence.fetch, "calculate": evidence.calculate},
            on_tool_result=evidence.observe_tool_result,
            json_output=True,
            validate_final=validate_final,
            final_output_attempts=FACT_CHECK_FINAL_OUTPUT_ATTEMPTS,
        )
        if draft is None:  # Custom/mock clients may not implement the final-output hook.
            draft = _validate_draft(reply.content, client=self.client, search_calls=evidence.search_calls)
        result = assemble_result(draft, evidence.snapshot(), reply)
        return result.model_copy(update={"search_calls": evidence.search_calls})
