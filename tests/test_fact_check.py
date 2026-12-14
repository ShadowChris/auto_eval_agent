"""Boundary cases for lightweight fact-checking and evidence-gated results."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from auto_eval.config import AppConfig, JudgeConfig, load_config
from auto_eval.judges import tools
from auto_eval.judges.base import JudgeClient, JudgeOutputParseError, JudgeReply
from auto_eval.judges.fact_check.evidence import FactEvidenceRecorder
from auto_eval.judges.fact_check.schema import FactCheckDraft, FactCheckEvidence
from auto_eval.judges.fact_check.service import FactCheckJudge, FactCheckOutputError, assemble_result
from auto_eval.llm_stream import ProviderStreamError
from auto_eval.schema import EvalItem
from auto_eval.web import history, runner, server, tasks
from auto_eval.web.parse_input import parse_jsonl, parse_text
from auto_eval.web.search_providers import SearchProviderPayload, SearchProviderStore
from auto_eval.web.tasks import Task


def test_fact_check_inputs_share_aliases_and_do_not_route():
    sample = {"id": "x1", "question": "问什么", "回复内容": "回答", "开始时间节点": "2026-12-01T19:00:00+08:00",
              "位置信息": "上海", "category": "出行", "competitor": "忽略"}
    items, errors = parse_jsonl(json.dumps(sample), "fact_check")
    assert not errors
    assert items == [{"id": "x1", "query": "问什么", "answer": "回答",
                      "context": "交互发生时间：2026-12-01 19:00:00+08:00；交互发生位置：上海"}]
    items, errors = parse_text("问 ||| @context: 背景 ||| 答\n问 ||| \n问 ||| 答 ||| 竞品", "fact_check")
    assert items == [{"query": "问", "answer": "答", "context": "背景"}]
    assert len(errors) == 2


def test_fact_check_honors_qa_tool_switches_and_batch_search_disable(tmp_path, monkeypatch):
    cfg = AppConfig(models=[], judges=[JudgeConfig(name="test", enable_web_search=True, enable_fetch=True)], rubrics=[])
    monkeypatch.setattr(server, "_search_provider_store", lambda: SearchProviderStore(tmp_path))
    assert server._with_search_provider_config("fact_check", {}, cfg) is cfg
    disabled = server._with_search_provider_config("fact_check", {"search_provider_id": "disabled"}, cfg)
    assert not disabled.judges[0].enable_web_search and not disabled.judges[0].enable_fetch
    assert cfg.judges[0].enable_web_search and cfg.judges[0].enable_fetch


def _draft(facts, *, relevance="relevant", coverage="complete"):
    return {"relevance": relevance, "relevance_reason": "对准问题", "fact_count": len(facts), "coverage": coverage,
            "facts": facts}


def _fact(code, quote="", *, evidence_id="E1", fact="用户所问的事实"):
    return {"fact": fact, "reason_code": code, "reason": "核验理由",
            "citations": [{"evidence_id": evidence_id, "quote": quote}] if quote else []}


def _duplicate_facts(first, second):
    return json.dumps(_draft(first), ensure_ascii=False)[:-1] + ',"facts":' + json.dumps(second, ensure_ascii=False) + "}"


@pytest.mark.parametrize("facts,coverage,truncated,expected", [
    ([_fact("supported", "南馆闭馆")], "complete", False, "ok"),
    ([_fact("supported", "南馆闭馆"), _fact("fact_error", "南馆闭馆", fact="错误的补充信息")], "complete", False, "nok"),
    ([_fact("supported", "南馆闭馆"), _fact("fact_error", "北馆开放")], "complete", False, "unclear"),
    ([_fact("supported", "南馆闭馆"), _fact("missing_evidence")], "complete", False, "unclear"),
    ([_fact("source_conflict", "南馆闭馆")], "complete", False, "unclear"),
    ([_fact("ambiguous_reference", "南馆闭馆")], "complete", False, "unclear"),
    ([_fact("fact_error", "北馆闭馆")], "complete", False, "unclear"),
    ([_fact("fact_error", "南馆闭馆", evidence_id="E99")], "complete", False, "unclear"),
    ([_fact("supported", "南馆闭馆")], "incomplete", False, "unclear"),
    ([_fact("supported", "南馆闭馆")], "complete", True, "unclear"),
    ([_fact("fact_error", "南馆闭馆")], "complete", True, "nok"),
    ([], "none", False, "na"),
    ([], "none", True, "unclear"),
])
def test_strict_fact_aggregation(facts, coverage, truncated, expected):
    evidence = FactCheckEvidence(id="E1", kind="context", title="公告", excerpt="周二南馆闭馆，北馆开放。")
    parsed = FactCheckDraft.model_validate(_draft(facts, relevance="partial", coverage=coverage))
    result = assemble_result(parsed, {"E1": evidence}, JudgeReply(content="", truncated=truncated))
    assert result.relevance == "partial"
    assert result.truthfulness == expected
    assert result.rationale
    assert "correctness" not in result.model_dump() and "rubric" not in result.model_dump()


@pytest.mark.parametrize("reason_code,expected", [("supported", "unclear"), ("fact_error", "nok")])
def test_fact_count_can_prevent_ok_but_does_not_hide_confirmed_errors(reason_code, expected):
    evidence = FactCheckEvidence(id="E1", kind="context", title="公告", excerpt="周二南馆闭馆。")
    draft = FactCheckDraft.model_validate({**_draft([_fact(reason_code, "南馆闭馆")]), "fact_count": 2})
    result = assemble_result(draft, {"E1": evidence}, JudgeReply(content=""))
    assert result.truthfulness == expected and result.coverage == "incomplete"
    assert "未" in result.truthfulness_reason


@pytest.mark.asyncio
async def test_ninth_fact_can_determine_the_verdict():
    facts = [_fact("supported", f"记录{i}匹配", fact=f"记录{i}正确") for i in range(1, 9)]
    facts.append(_fact("wrong_number", "记录9为30", fact="记录9为20"))
    context = "；".join(f["citations"][0]["quote"] for f in facts)
    client = SimpleNamespace(complete=AsyncMock(return_value=JudgeReply(content=json.dumps(_draft(facts)))))

    result = await FactCheckJudge(client, lambda _: []).evaluate(EvalItem(id="q1", question="问", context=context), "答")

    assert result.coverage == "complete" and result.truthfulness == "nok"
    assert [f.model_dump(exclude={"status"}) for f in result.facts] == facts
    assert "记录9为20" in result.truthfulness_reason


def test_fact_check_requires_a_visible_source_and_quoted_text(monkeypatch):
    recorder = FactEvidenceRecorder(lambda _: [])
    monkeypatch.setattr(tools, "fetch_page", lambda *args, **kwargs: pytest.fail("unexpected network call"))
    assert "只允许" in recorder.fetch("https://unknown.example/a")
    first = recorder.calculate("17 * 24")
    assert first == "[E1] 17 * 24 = 408"
    recorder.observe_tool_result("calculate", {"expression": "17 * 24"}, first)
    recorder.observe_tool_result("calculate", {}, "(工具超时)")
    assert recorder.calculate("10 + 1").startswith("[E2]")
    draft = FactCheckDraft.model_validate(_draft([_fact("supported", "408"), _fact("wrong_number", "11", evidence_id="E2")]))
    result = assemble_result(draft, recorder.snapshot(), JudgeReply(content=""))
    assert result.truthfulness == "unclear" and [f.status for f in result.facts] == ["supported", "unclear"]
    assert result.facts[1].reason_code == "missing_evidence" and [row.id for row in result.evidence] == ["E1"]
    assert recorder.search_calls == []


def test_search_history_counts_attempts_and_only_includes_delivered_hits():
    recorder = FactEvidenceRecorder(lambda query: [{
        "title": query, "url": "https://authority.example.test/source", "snippet": "摘要", "provider": "tavily",
    }])
    unseen = recorder.search("超时后返回")
    recorder.observe_tool_result("web_search", {"query": "超时后返回"}, "(工具超时: web_search 超过 12 秒)")
    visible = recorder.search("公告")
    recorder.observe_tool_result("web_search", {"query": "公告"}, "\n".join(visible))
    recorder.observe_tool_result("web_search", {"query": "未命中"}, "(无检索结果，请基于自身知识判断)")
    recorder.observe_tool_result("web_search", None, "(工具参数不是合法 JSON 对象)")
    assert unseen and [c.status for c in recorder.search_calls] == ["timeout", "ok", "empty", "invalid_query"]
    assert [c.query for c in recorder.search_calls] == ["超时后返回", "公告", "未命中", ""]
    assert [len(c.hits) for c in recorder.search_calls] == [0, 1, 0, 0]
    assert [e.title for e in recorder.snapshot().values()] == ["公告"]


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,error", [
    ("无结论", "JSON 语法错误"),
    ('{"relevance":"relevant"}', "字段校验失败"),
    (json.dumps(_draft([], coverage="complete")), "字段校验失败"),
    (json.dumps(_draft([_fact("unknown_code")])), r"字段校验失败（facts\.0\.reason_code）"),
    (json.dumps({**_draft([_fact("supported")]), "facts2": [_fact("fact_error")]}), "字段校验失败（facts2）"),
    (json.dumps({key: value for key, value in _draft([], coverage="none").items() if key != "facts"} | {"facts2": []}),
     "字段校验失败（facts, facts2）"),
    (_duplicate_facts([_fact("fact_error")], [_fact("supported")]), "JSON 含重复字段（facts）"),
    (_duplicate_facts([_fact("fact_error")], [_fact("supported")])[:-2], "JSON 含重复字段（facts）"),
    (json.dumps(_draft([_fact("supported")]))[:-3], "JSON 语法错误"),  # last fact object is still open
    (json.dumps(_draft([_fact("supported", "周二开放")]), ensure_ascii=False).split('开放"')[0], "JSON 语法错误"),
    (json.dumps(_draft([_fact("supported")])) + ',{"fact":"未完成', "JSON 语法错误"),
    (json.dumps(_draft([_fact("supported")])) + ' {}', "JSON 语法错误"),
])
async def test_fact_check_invalid_output_is_a_failure_not_unclear(payload, error):
    class FakeClient:
        cfg = SimpleNamespace(name="test")
        model = "model"

        async def complete(self, *_args, **_kwargs):
            return JudgeReply(content=payload)

        async def repair_json(self, *_args, **_kwargs):
            pytest.fail("should not ask a model to reconstruct the conclusion")

    with pytest.raises(JudgeOutputParseError, match=error + r".*不计入判定结果"):
        await FactCheckJudge(FakeClient(), lambda _: []).evaluate(EvalItem(id="q1", question="问"), "答")


@pytest.mark.asyncio
@pytest.mark.parametrize("count,suffix,declared,verdict", [(2, "}", 2, "ok"), (8, "]}", 8, "ok"), (2, "]}", 3, "unclear")])
async def test_fact_check_closes_only_the_completed_facts_tail(count, suffix, declared, verdict):
    quote = '公告里有括号 ]} 和引号 "'
    facts = [_fact("supported", quote, fact=f"事实{i}") for i in range(count)]
    raw = json.dumps({**_draft(facts), "fact_count": declared}, ensure_ascii=False)
    client = SimpleNamespace(complete=AsyncMock(return_value=JudgeReply(content=raw.removesuffix(suffix) + "\n  ")))

    result = await FactCheckJudge(client, lambda _: []).evaluate(EvalItem(id="q1", question="问", context=quote), "答")

    assert [f.model_dump(exclude={"status"}) for f in result.facts] == facts
    assert result.truthfulness == verdict
    assert result.coverage == ("complete" if count == declared else "incomplete")


@pytest.mark.asyncio
@pytest.mark.parametrize("repeated_closure", ["", "]}"])
async def test_fact_check_restores_only_intact_facts_after_an_early_close(repeated_closure):
    first = _fact("supported", "北区馆周二开放", fact="北区馆营业")
    second = _fact("ambiguous_reference", "无法确定馆区", fact="用户问的是北区馆")
    third = _fact("missing_evidence", fact='未给出 "夜间" 公告')
    payload = json.dumps({**_draft([first]), "fact_count": 3}, ensure_ascii=False)
    payload += ",\n" + json.dumps(second, ensure_ascii=False) + repeated_closure
    payload += "," + json.dumps(third, ensure_ascii=False) + "]}"

    class FakeClient:
        async def complete(self, *_args, **kwargs):
            assert kwargs["json_output"] is True
            return JudgeReply(content=f"```json\n{payload}\n```")

    item = EvalItem(id="q1", question="问", context="北区馆周二开放，但无法确定馆区")
    result = await FactCheckJudge(FakeClient(), lambda _: []).evaluate(item, "答")
    assert result.truthfulness == "unclear"
    assert [f.model_dump(exclude={"status"}) for f in result.facts] == [first, second, third]


@pytest.mark.asyncio
async def test_fact_check_recovers_a_json_suffix_with_one_extra_escape_layer():
    fact = _fact("supported", '公告写了 "周二开放"')
    normal = json.dumps(_draft([fact]), ensure_ascii=False)
    header = '{"relevance": '
    payload = header + json.dumps(normal[len(header):], ensure_ascii=False)[1:-1]

    class FakeClient:
        async def complete(self, *_args, **_kwargs):
            return JudgeReply(content=payload)

    item = EvalItem(id="q1", question="问", context=fact["citations"][0]["quote"])
    result = await FactCheckJudge(FakeClient(), lambda _: []).evaluate(item, "答")
    assert result.truthfulness == "ok" and result.facts[0].model_dump(exclude={"status"}) == fact


def _reply(content="", tool_name=None, arguments=None):
    calls = [SimpleNamespace(id="call-1", function=SimpleNamespace(
        name=tool_name, arguments=json.dumps(arguments, ensure_ascii=False),
    ))] if tool_name else []
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=calls))])


@pytest.mark.asyncio
async def test_empty_facts2_needs_no_retry_and_keeps_incomplete_coverage(monkeypatch):
    fact = _fact("supported", "周二开放", fact="北区馆周二开放")
    payload = {**_draft([fact]), "fact_count": 2, "facts2": []}
    client = JudgeClient(JudgeConfig(name="test", base_url="https://model.example.test/v1"))
    create = AsyncMock(return_value=_reply(json.dumps(payload)))
    monkeypatch.setattr(client, "_llm_create", create)

    item = EvalItem(id="q1", question="问", context="北区馆周二开放")
    result = await FactCheckJudge(client, lambda _: pytest.fail("unexpected search")).evaluate(item, "答")

    create.assert_awaited_once()
    assert result.truthfulness == "unclear" and result.coverage == "incomplete"
    assert [f.model_dump(exclude={"status"}) for f in result.facts] == [fact]


@pytest.mark.asyncio
async def test_final_output_retries_without_repeating_search_or_changing_temperature(monkeypatch, tmp_path):
    client = JudgeClient(JudgeConfig(name="test", base_url="https://model.example.test/v1",
                                     enable_web_search=True, temperature=0.2), trace_path=str(tmp_path / "trace.jsonl"))
    fact = _fact("wrong_time_or_version", "周三开放", fact="周二开放")
    first = _duplicate_facts([fact], [_fact("missing_evidence")])
    replies = [
        _reply(tool_name="web_search", arguments={"query": "开馆时间"}),
        _reply(first), _reply('{"facts":['), _reply(json.dumps(_draft([fact]))),
    ]
    create = AsyncMock(side_effect=replies)
    monkeypatch.setattr(client, "_llm_create", create)
    queries = []

    def search(query):
        queries.append(query)
        return [{"url": "https://source.example.test/a", "title": "公告", "snippet": "周三开放", "provider": "test"}]

    result = await FactCheckJudge(client, search).evaluate(EvalItem(id="q1", question="哪天开放？"), "周二开放")

    assert result.truthfulness == "nok" and [e.id for e in result.evidence] == ["E1"]
    assert queries == ["开馆时间"] and len(result.search_calls) == 1
    assert create.await_count == 4  # 1 tool-request round + 3 final output attempts
    retry_requests = create.await_args_list[2:]
    for call in retry_requests:
        kwargs = call.args[0]
        assert "tools" not in kwargs and "tool_choice" not in kwargs
        assert kwargs["temperature"] == 0.2 and call.kwargs["max_attempts"] == 1
        assert [m["content"] for m in kwargs["messages"] if m["role"] == "tool"] == [
            "[E1] 公告\nURL: https://source.example.test/a\n摘要: 周三开放",
        ]
    assert "重复字段（facts）" in retry_requests[0].args[0]["messages"][-1]["content"]
    assert "JSON 语法错误" in retry_requests[1].args[0]["messages"][-1]["content"]
    trace = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])
    assert trace["final_output_attempts"] == 3 and trace["status"] == "success"
    assert [r["final_output_attempt"] for r in trace["llm_rounds"][1:]] == [1, 2, 3]


@pytest.mark.asyncio
async def test_final_output_stops_at_three_attempts_and_reports_technical_failure(monkeypatch, tmp_path):
    client = JudgeClient(JudgeConfig(name="test", base_url="https://model.example.test/v1"),
                         trace_path=str(tmp_path / "trace.jsonl"))
    payload = json.dumps({**_draft([_fact("supported")]), "facts2": [_fact("fact_error")]})
    create = AsyncMock(side_effect=[_reply(payload), ProviderStreamError("临时超时", body={}, retriable=True), _reply(payload)])
    monkeypatch.setattr(client, "_llm_create", create)

    with pytest.raises(FactCheckOutputError, match="字段校验失败（facts2）.*不计入判定结果") as exc:
        await FactCheckJudge(client, lambda _: pytest.fail("unexpected search")).evaluate(EvalItem(id="q1", question="问"), "答")

    assert create.await_count == 3 and exc.value.raw_output == payload
    trace = json.loads((tmp_path / "trace.jsonl").read_text().splitlines()[-1])
    assert trace["final_output_attempts"] == 3 and trace["status"] == "invalid_output"
    assert trace["llm_rounds"][1]["request_error"] == "ProviderStreamError"


@pytest.mark.asyncio
@pytest.mark.parametrize("detail,status,falls_back", [
    ("response_format is not supported", 400, True),
    ("response_format cannot be used with tools", 400, True),
    ("unknown parameter json_object", None, True),
    ("invalid tool payload", 400, False),
    ("rate limit for response_format", 429, False),
])
async def test_json_mode_only_falls_back_when_provider_rejects_it(monkeypatch, detail, status, falls_back):
    client = JudgeClient(JudgeConfig(name="test", base_url="https://model.example.test/v1"))
    requests = []

    async def create(kwargs, **_):
        requests.append(kwargs.get("response_format"))
        if kwargs.get("response_format"):
            raise ProviderStreamError(detail, body={}, status_code=status)
        return _reply("{}")

    monkeypatch.setattr(client, "_llm_create_stream", create)
    if not falls_back:
        with pytest.raises(ProviderStreamError, match=detail):
            await client.complete("输出 JSON", "问", json_output=True)
        assert requests == [{"type": "json_object"}]
        return
    assert (await client.complete("输出 JSON", "问", json_output=True)).content == "{}"
    assert (await client.complete("输出 JSON", "下一题", json_output=True)).content == "{}"
    assert requests == [{"type": "json_object"}, None, None]


@pytest.mark.asyncio
async def test_fact_check_workbench_runs_shared_tools_and_exports_the_two_enums(tmp_path, monkeypatch):
    store = SearchProviderStore(tmp_path / "settings")
    preferred = store.save(SearchProviderPayload(name="备用检索", api_key="provider-key"))
    cfg = load_config(Path(__file__).resolve().parents[1] / "config").model_copy(update={
        "judges": [JudgeConfig(name="test", persona="end_user", base_url="https://model.example.test/v1", enable_web_search=True)],
    })
    monkeypatch.setattr(server, "cfg", lambda: cfg)
    monkeypatch.setattr(server, "_search_provider_store", lambda: store)
    monkeypatch.setattr(tasks, "TASKS", {})
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(runner, "SkillRouter", lambda *args: pytest.fail("must not construct router"))
    monkeypatch.setattr(runner, "RubricJudge", lambda *args, **kwargs: pytest.fail("must not use QA grading"))
    monkeypatch.setattr(tools, "_SEARCH_CACHE", {})
    url = "https://authority.example.test/source"

    def query_source(query, topk, key, *, timeout):
        assert (query, topk, key) == ("生效日期", 3, "provider-key")
        return [{"url": url, "title": "公告", "snippet": "本规定将自七月起实施。"},
                {"url": url + "/draft", "title": "征求意见稿", "snippet": "目前正在征求意见。"}]

    rounds = []

    async def complete(_self, kwargs, **_options):
        messages = kwargs["messages"]
        assert kwargs["response_format"] == {"type": "json_object"}
        if len(messages) == 2:
            system, user = messages[0]["content"], json.loads(messages[1]["content"])
            assert "两家同名且不知哪家→ambiguous_reference" in system and "理想答案" not in system
            assert user == {"query": "何时生效？", "answer": "五月生效"}
            assert "python_run" not in {tool["function"]["name"] for tool in kwargs["tools"]}
            rounds.append("search")
            return _reply(tool_name="web_search", arguments={"query": "生效日期"})
        rounds.append("decide")
        assert "[E1] 公告" in messages[-1]["content"] and url in messages[-1]["content"]
        fact = _fact("wrong_time_or_version", "七月起实施")
        fact.update(fact="五月生效", reason="公告写的是七月")
        return _reply(json.dumps(_draft([fact])))

    monkeypatch.setattr(tools, "managed_tavily_request", query_source)
    monkeypatch.setattr(JudgeClient, "_llm_create", complete)
    response = await server.api_eval(server.EvalReq(
        mode="fact_check", items=[{"question": "何时生效？", "回复内容": "五月生效", "reference": "不要注入"}],
        options={"search_provider_id": preferred["id"]},
    ))
    task = tasks.get_task(response["task_id"])
    await task.execution
    assert task.status == "done" and rounds == ["search", "decide"]
    row = task.results[0]
    assert row["relevance"] == "relevant" and row["truthfulness"] == "nok"
    assert row["facts"][0]["citations"] == [{"evidence_id": "E1", "quote": "七月起实施"}]
    assert "importance" not in row["facts"][0]
    assert row["evidence"][0]["url"] == url and "公告写的是七月" in row["rationale"]
    assert len(row["evidence"]) == 1
    assert [(c["query"], c["status"]) for c in row["search_calls"]] == [("生效日期", "ok")]
    assert [hit["title"] for hit in row["search_calls"][0]["hits"]] == ["公告", "征求意见稿"]
    assert not ({"category", "correctness", "rubric", "total"} & row.keys())
    assert "provider-key" not in json.dumps(task.options)
    assert task.summary["truthfulness_counts"] == {"nok": 1}
    assert task.summary["reason_counts"] == {"wrong_time_or_version": 1}
    snapshot = history.load_snapshot(task.id)
    compact = history.snapshot_payload(snapshot, compact=True)
    assert compact["items"][0]["answer"] == "五月生效"
    assert compact["results"][0]["search_calls"] == row["search_calls"]
    evaluation = history.jsonl_export_rows(snapshot)[0]["evaluation"]
    assert evaluation["truthfulness"] == "nok" and evaluation["rationale"] == row["rationale"]
    assert "total" not in evaluation
    exported = history.export_rows(snapshot)["逐题结果"][0]
    assert exported["真实性"] == "有事实错误" and exported["相关性"] == "相关"
    assert exported["综合理由"] == row["rationale"] and "待核验事实" in exported


def test_summary_uses_a_common_denominator_excluding_na_and_failures():
    result_task = Task(id="summary", mode="fact_check", items=[], options={}, results=[
        {"relevance": "relevant", "truthfulness": "ok"},
        {"relevance": "partial", "truthfulness": "nok", "facts": [{"reason_code": "fact_error"}] * 2},
        {"relevance": "relevant", "truthfulness": "unclear", "coverage": "incomplete"},
        {"relevance": "relevant", "truthfulness": "na"},
        {"error": "格式无效"},
    ])
    summary = runner._summarize(result_task, AppConfig(models=[], judges=[], rubrics=[]))
    assert summary["done"] == 4 and summary["failed"] == 1
    assert summary["truthfulness_applicable"] == 3
    assert summary["truthfulness_rates"] == {"ok": 1 / 3, "nok": 1 / 3, "unclear": 1 / 3}
    assert summary["reason_counts"] == {"fact_error": 1, "not_checked": 1}
    result_task.results = [{"relevance": "relevant", "truthfulness": "na"}]
    assert runner._summarize(result_task, AppConfig(models=[], judges=[], rubrics=[]))["truthfulness_rates"] == {
        "ok": None, "nok": None, "unclear": None,
    }


def test_public_page_fetch_pins_the_validated_ip_and_rejects_private_dns(monkeypatch):
    def client(**kwargs):
        assert kwargs["follow_redirects"] is False and kwargs["trust_env"] is False
        return real_client(transport=httpx.MockTransport(handle), **kwargs)

    def handle(request):
        assert request.url.host == "93.184.215.14"
        assert request.headers["Host"] == "authority.example.test"
        assert request.extensions["sni_hostname"] == "authority.example.test"
        return httpx.Response(200, text="<p>公告正文</p>")

    def dns(host, port, *, type):
        assert (host, port) == ("authority.example.test", 443)
        return [(None, None, None, None, ("93.184.215.14", port))]

    real_client = httpx.Client
    monkeypatch.setattr(tools.socket, "getaddrinfo", dns)
    monkeypatch.setattr(tools.httpx, "Client", client)
    url = "https://authority.example.test/source"
    assert tools.fetch_page(url, public_only=True) == "公告正文"
    monkeypatch.setattr(tools.socket, "getaddrinfo", lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 443))])
    assert "只允许公开" in tools.fetch_page(url, public_only=True)
