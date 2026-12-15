"""Search provider management and credential isolation for text QA."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from auto_eval.config import AppConfig, EvalOptions, JudgeConfig, RubricDim
from auto_eval.judges import tools
from auto_eval.judges.base import JudgeReply
from auto_eval.web import history, runner, server, tasks
from auto_eval.web.llm_providers import LLMProviderStore
from auto_eval.web.search_concurrency import SearchQueueTimeout
from auto_eval.web.search_providers import SearchProviderPayload, SearchProviderStore
from auto_eval.web.tasks import Task


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_EVAL_CREDENTIAL_KEY", "test-encryption-key")
    monkeypatch.setattr(tools, "_SEARCH_CACHE", {})
    store = SearchProviderStore(tmp_path / "web_settings")
    monkeypatch.setattr(server, "_search_provider_store", lambda: store)
    monkeypatch.setattr(server, "_llm_provider_store", lambda: LLMProviderStore(store.path.parent))
    return store


def test_manage_multiple_keys_without_exposing_credentials(store, monkeypatch):
    client = TestClient(server.app)
    path = "/api/search-providers"
    primary_key = "dummy-primary-private-value"
    secondary_key = "dummy-secondary-private-value"
    first = client.post(path, json={"name": "备用", "api_key": secondary_key})
    second = client.post(path, json={"name": "主账号", "api_key": primary_key, "priority": 10})
    assert first.status_code == second.status_code == 201
    primary = second.json()["provider"]["id"]
    listed = client.get(path)
    assert [item["name"] for item in listed.json()["items"]] == ["主账号", "备用"]
    assert listed.json()["items"][0]["has_api_key"] is True
    invalid = client.post(path, json={"name": "", "api_key": primary_key})
    assert invalid.status_code == 422
    assert client.post(path, json={"name": "缺 Key"}).status_code == 422
    for key in (primary_key, secondary_key):
        assert all(key not in response.text for response in (first, second, listed, invalid))
        assert key not in store.path.read_text()

    def fake_test(query, topk, key, *, timeout):
        assert key == primary_key
        return [{"title": "Tavily"}]

    monkeypatch.setattr(tools, "managed_tavily_request", fake_test)
    update = client.put(f"{path}/{primary}", json={"name": "暂停主账号", "enabled": False})
    assert update.status_code == 200
    assert [provider.name for provider in store.resolve()] == ["备用"]
    with pytest.raises(ValueError, match="已停用"):
        store.resolve(primary)
    assert client.post(f"{path}/{primary}/test").json()["count"] == 1

    def fail_test(query, topk, key, *, timeout):
        raise RuntimeError(key)

    monkeypatch.setattr(tools, "managed_tavily_request", fail_test)
    failed = client.post(f"{path}/{primary}/test")
    assert failed.status_code == 502
    assert primary_key not in failed.text
    assert client.delete(f"{path}/{primary}").status_code == 200
    assert client.delete(f"{path}/{primary}").status_code == 404


def test_aggregation_uses_saved_order_and_batches_keep_their_snapshot(store, monkeypatch):
    cfg = AppConfig(models=[], judges=[JudgeConfig(name="qa", enable_web_search=True)], rubrics=[])
    client = TestClient(server.app)
    path = "/api/search-providers"
    items = [store.save(SearchProviderPayload(name=name, api_key=f"key-{name}")) for name in ("A", "B", "C")]
    a, b, c = (item["id"] for item in items)

    def names(rows):
        return [row["name"] for row in rows]

    assert [provider.id for provider in store.resolve()] == [a, b, c]
    assert client.post(f"{path}/{c}/default").status_code == 404
    original = server._with_search_provider_config("single", {}, cfg)

    moved = client.post(f"{path}/{b}/move", json={"direction": "up"})
    assert moved.status_code == 200
    assert names(moved.json()["items"]) == ["B", "A", "C"]
    assert "key-" not in moved.text
    assert [row.id for row in SearchProviderStore(store.path.parent).resolve()] == [b, a, c]
    assert [row.revision for row in store.resolve()] == [items[index]["revision"] for index in (1, 0, 2)]

    calls = []

    def request(query, topk, key, *, timeout):
        calls.append(key)
        if key == "key-C":
            raise httpx.ReadTimeout("unavailable")
        return [{"snippet": key[-1]}]

    monkeypatch.setattr(tools, "managed_tavily_request", request)
    options = {}
    new = server._with_search_provider_config("single", options, cfg)
    assert names(options["search_backend"]["providers"]) == ["B", "A", "C"]
    assert new.eval_options._managed_search("query") == ["[tavily] B", "[tavily] A"]
    assert sorted(calls) == ["key-A", "key-B", "key-C"]
    calls.clear()
    assert original.eval_options._managed_search("query") == ["[tavily] A", "[tavily] B"]
    assert sorted(calls) == ["key-A", "key-B", "key-C"]
    calls.clear()
    explicit = server._with_search_provider_config("single", {"search_provider_id": c}, cfg)
    assert explicit.eval_options._managed_search("query") == []
    assert calls == ["key-C"]

    assert client.post(f"{path}/{a}/move", json={"direction": "down"}).status_code == 200
    assert names(store.list_public()) == ["B", "C", "A"]


def test_provider_topk_and_legacy_default(store):
    client = TestClient(server.app)
    path = "/api/search-providers"
    payload = {"name": "A", "api_key": "key-A"}
    for bad in (0, 21, True, 1.5, "3"):
        assert client.post(path, json={**payload, "topk": bad}).status_code == 422
    a = client.post(path, json=payload).json()["provider"]
    assert a["topk"] == 3
    b = client.post(path, json={**payload, "name": "B", "topk": 5}).json()["provider"]
    records = json.loads(store.path.read_text())
    records[0].pop("topk")
    records[1]["is_default"] = True
    store.path.write_text(json.dumps(records))
    assert [(s.name, s.topk) for s in store.resolve()] == [("A", 3), ("B", 5)]
    url = f"{path}/{b['id']}"
    assert client.put(url, json={"name": "B", "enabled": False}).json()["provider"]["topk"] == 5
    assert [s.id for s in store.resolve()] == [a["id"]]
    assert client.post(f"{path}/missing/move", json={"direction": "down"}).status_code == 404
    assert client.post(url + "/move", json={"direction": "left"}).status_code == 422
    assert client.put(url, json={"name": "B", "topk": 2}).status_code == 200
    assert [s.topk for s in store.resolve()] == [3, 2]
    assert client.delete(url).status_code == 200
    assert [s.id for s in store.resolve()] == [a["id"]]


def test_parallel_topk_dedupe_and_interleaving_for_both_modes(store, monkeypatch):
    cfg = AppConfig(models=[], judges=[], rubrics=[])
    quotas = {"A": 4, "B": 2, "C": 3}
    for name, quota in quotas.items():
        store.save(SearchProviderPayload(name=name, api_key=name, topk=quota))
    barrier = Barrier(3, timeout=2)
    calls = []

    def search(query, topk, key, *, timeout):
        calls.append((key, topk))
        barrier.wait()
        return [{"snippet": key + str(i), "url": "https://test/" + ("A1" if key == "C" and i == 1 else key + str(i))}
                for i in range(1, 6)]

    monkeypatch.setattr(tools, "managed_tavily_request", search)
    qa = server._with_search_provider_config("single", {}, cfg).eval_options
    fact = server._with_search_provider_config("fact_check", {}, cfg).eval_options
    expected = ["A1", "B1", "A2", "B2", "C2", "A3", "C3", "A4"]
    assert qa._managed_search("q") == ["[tavily] " + s for s in expected]
    assert [hit["snippet"] for hit in fact._managed_search_hits("q")] == expected
    assert qa._managed_search("q")  # cached
    assert sorted(calls) == sorted(list(quotas.items()) * 2)


def test_slow_source_does_not_hide_fast_evidence_or_poison_cache(store, monkeypatch):
    monkeypatch.setenv("AUTO_EVAL_TOOL_TIMEOUT", "0.7")
    release = Event()

    def slow(*args):
        release.wait(2)
        return [{"snippet": "slow"}]

    sources = (
        tools.ManagedSource("google", "a", 1, slow),
        tools.ManagedSource("tavily", "b", 1, lambda *_: [{"snippet": "fast"}]),
    )
    try:
        assert tools.managed_search("q", sources=sources) == ["[tavily] fast"]
    finally:
        release.set()
    assert tools.managed_search("q", sources=sources) == ["[google] slow", "[tavily] fast"]


def test_search_concurrency_setting_is_validated_persisted_and_defaults_for_old_records(store):
    client = TestClient(server.app)
    path = "/api/search-providers"
    payload = {"name": "Search", "api_key": "test-key"}
    for bad_limit in (0, 65, True, 1.5, "2"):
        assert client.post(path, json={**payload, "max_concurrency": bad_limit}).status_code == 422
    created = client.post(path, json=payload).json()["provider"]
    assert created["max_concurrency"] == 8
    saved = json.loads(store.path.read_text())
    del saved[0]["max_concurrency"]
    store.path.write_text(json.dumps(saved), encoding="utf-8")
    assert client.get(path).json()["items"][0]["max_concurrency"] == 8
    url = f"{path}/{created['id']}"
    assert client.put(url, json={"name": "Search", "max_concurrency": 3}).json()["provider"]["max_concurrency"] == 3
    assert client.put(url, json={"name": "Renamed"}).json()["provider"]["max_concurrency"] == 3
    assert SearchProviderStore(store.path.parent).list_public()[0]["max_concurrency"] == 3


def test_search_concurrency_is_shared_by_snapshots_and_probe_and_updates_live(store, monkeypatch):
    provider_id = store.save(SearchProviderPayload(name="Primary", api_key="primary", max_concurrency=1))["id"]
    other_id = store.save(SearchProviderPayload(name="Other", api_key="other", max_concurrency=1))["id"]
    (first_batch,) = store.resolve(provider_id)
    (second_batch,) = SearchProviderStore(store.path.parent).resolve(provider_id)
    (other,) = store.resolve(other_id)
    request_started, probe_started, release = Event(), Event(), Event()
    calls = []

    def request(query, topk, key, *, timeout):
        calls.append(query)
        if query == "ongoing":
            request_started.set()
            assert release.wait(5)
        elif query == "Tavily search":
            probe_started.set()
            assert release.wait(5)
        elif query == "request failed":
            raise httpx.ReadTimeout("upstream timed out")
        return [{"title": key}]

    monkeypatch.setattr(tools, "managed_tavily_request", request)
    client = TestClient(server.app)
    url = f"/api/search-providers/{provider_id}"
    with ThreadPoolExecutor(max_workers=2) as executor:
        ongoing = executor.submit(first_batch.request, "ongoing", 1, 5)
        try:
            assert request_started.wait(2)
            with pytest.raises(SearchQueueTimeout):
                second_batch.request("blocked", 1, 0.05)
            assert calls == ["ongoing"]
            assert other.request("independent", 1, 1) == [{"title": "other"}]

            probe = executor.submit(client.post, url + "/test")
            assert not probe_started.wait(0.1)
            assert client.put(url, json={"name": "Primary", "max_concurrency": 2}).status_code == 200
            assert probe_started.wait(2)
            assert client.put(url, json={"name": "Primary", "max_concurrency": 1}).status_code == 200
            with pytest.raises(SearchQueueTimeout):
                second_batch.request("blocked after lowering", 1, 0.05)
        finally:
            release.set()
        assert ongoing.result(timeout=2) == [{"title": "primary"}]
        assert probe.result(timeout=2).json()["count"] == 1

    with pytest.raises(httpx.ReadTimeout):
        second_batch.request("request failed", 1, 1)
    assert first_batch.request("after failure", 1, 1) == [{"title": "primary"}]


def test_tavily_draft_test_can_check_a_key_before_saving(store, monkeypatch):
    calls = []
    key = "dummy-unsaved-tavily-key"

    def post(url, *, headers, json, timeout):
        calls.append(headers["Authorization"])
        assert url == "https://api.tavily.com/search"
        assert json == {"query": "Tavily search", "max_results": 1}
        return httpx.Response(200, json={"results": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(tools.httpx, "post", post)
    client = TestClient(server.app)
    path = "/api/search-providers/test"
    assert client.post(path, json={}).status_code == 422
    invalid = client.post(path, json={"api_key": key, "provider_id": ["bad"]})
    assert invalid.status_code == 422
    assert key not in invalid.text
    response = client.post(path, json={"api_key": key})
    assert response.status_code == 200
    assert response.json()["count"] == 0
    assert key not in response.text
    assert calls == [f"Bearer {key}"]
    assert not store.path.exists()
    assert not store.key_path.exists()


def test_tavily_draft_test_prefers_new_key_without_overwriting_saved_key(store, monkeypatch):
    seen = []

    def test_only(query, topk, key, *, timeout):
        seen.append(key)
        return [{"title": "example"}]

    monkeypatch.setattr(tools, "managed_tavily_request", test_only)
    provider = store.save(SearchProviderPayload(name="旧配置", api_key="old-key", enabled=False))
    original = store.path.read_bytes()
    client = TestClient(server.app)
    path = "/api/search-providers/test"
    assert client.post(path, json={"provider_id": provider["id"], "api_key": "new-key"}).status_code == 200
    assert client.post(path, json={"provider_id": provider["id"], "api_key": ""}).status_code == 200
    assert client.post(path, json={"provider_id": "missing"}).status_code == 404
    assert seen == ["new-key", "old-key"]
    assert store.path.read_bytes() == original


@pytest.mark.parametrize(("error", "status", "message"), [
    (401, 502, "鉴权失败"),
    (429, 502, "请求受限"),
    ("timeout", 504, "超时"),
    ("invalid", 502, "无法识别"),
])
def test_tavily_probe_errors_are_actionable_and_do_not_echo_secrets(store, monkeypatch, error, status, message):
    key = "dummy-secret-for-error"

    def post(url, **kwargs):
        if error == "timeout":
            raise httpx.ReadTimeout(key)
        request = httpx.Request("POST", url)
        if error == "invalid":
            return httpx.Response(200, json={"unexpected": key}, request=request)
        return httpx.Response(error, json={"detail": key}, request=request)

    monkeypatch.setattr(tools.httpx, "post", post)
    response = TestClient(server.app).post("/api/search-providers/test", json={"api_key": key})
    assert response.status_code == status
    assert message in response.json()["detail"]
    assert key not in response.text


def test_search_does_not_cache_total_or_partial_failure(store, monkeypatch):
    calls = []
    failures = {"first", "second"}

    def request(query, topk, key, *, timeout):
        calls.append(key)
        if key in failures:
            raise RuntimeError("unavailable")
        return []

    monkeypatch.setattr(tools, "managed_tavily_request", request)
    sources = (("a", SecretStr("first")), ("b", SecretStr("second")), ("c", SecretStr("third")))
    assert tools.managed_tavily_search("query", sources=sources[:2], topk=3) == []
    assert sorted(calls) == ["first", "second"]
    failures.remove("second")
    assert tools.managed_tavily_search("query", sources=sources[:2], topk=3) == []
    assert sorted(calls) == ["first", "first", "second", "second"]
    failures.clear()
    assert tools.managed_tavily_search("query", sources=sources[:2], topk=3) == []
    assert sorted(calls[-2:]) == ["first", "second"]
    assert tools.managed_tavily_search("query", sources=sources, topk=3) == []
    assert sorted(calls[-3:]) == ["first", "second", "third"]


@pytest.mark.asyncio
async def test_new_batches_and_reruns_hot_load_without_changing_the_active_batch(
    tmp_path, store, monkeypatch,
):
    cfg = AppConfig(
        models=[],
        judges=[JudgeConfig(name="qa", base_url="https://judge.test/v1", enable_web_search=True)],
        rubrics=[RubricDim(name="准确性", description="准确")],
        eval_options=EvalOptions(search_provider="tavily", enable_classify=False),
    )
    monkeypatch.setattr(server, "cfg", lambda: cfg)
    monkeypatch.setattr(tasks, "TASKS", {})
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    runtime_captures = []
    keys_used = []

    async def capture_run(task, runtime_cfg):
        runtime_captures.append(runtime_cfg)
        task.status = "done"

    async def capture_rerun(task, runtime_cfg, indices, *, base_status):
        await capture_run(task, runtime_cfg)

    def fake_request(query, topk, key, *, timeout):
        keys_used.append(key)
        return [{"title": "验证", "snippet": "证据"}]

    monkeypatch.setattr(server, "run_eval", capture_run)
    monkeypatch.setattr(server, "run_rerun", capture_rerun)
    monkeypatch.setattr(tools, "managed_tavily_request", fake_request)
    request = server.EvalReq(mode="single", items=[{"id": "1", "query": "问题", "answer": "回答"}])

    assert server._with_search_provider_config("single", {}, cfg) is cfg
    assert cfg.eval_options.effective_providers() == ["tavily"]

    managed = store.save(SearchProviderPayload(name="主账号", api_key="key-version-1"))
    first = tasks.get_task((await server.api_eval(request))["task_id"])
    await first.execution
    store.save(SearchProviderPayload(name="主账号", api_key="key-version-2"), managed["id"])
    second = tasks.get_task((await server.api_eval(request))["task_id"])
    await second.execution
    # Same query must not reuse cached evidence across a credential revision.
    for runtime in runtime_captures:
        assert runtime.eval_options._managed_search("同一个检索词") == ["[tavily] 验证：证据"]
        assert "key-version" not in runtime.model_dump_json()
    assert keys_used == ["key-version-1", "key-version-2"]
    assert cfg.eval_options._managed_search is None
    assert first.options["search_backend"] != second.options["search_backend"]
    assert "key-version" not in json.dumps(second.options)

    store.save(SearchProviderPayload(name="备用", api_key="key-backup"))
    backup = next(provider for provider in store.resolve() if provider.name == "备用")
    await server.api_eval_rerun(first.id, server.RerunReq(item_indices=[0], search_provider_id=backup.id))
    await first.execution
    assert runtime_captures[-1].eval_options._managed_search("同一个检索词")
    assert keys_used[-1] == "key-backup"
    assert first.active_rerun["search_backend"]["providers"][0]["id"] == backup.id
    assert "key-backup" not in json.dumps(first.active_rerun)
    assert server._with_search_provider_config("operation", {"search_provider_id": backup.id}, cfg) is cfg


@pytest.mark.asyncio
async def test_managed_search_is_wired_to_qa_judges(tmp_path, store, monkeypatch):
    store.save(SearchProviderPayload(name="主账号", api_key="dummy"))
    cfg = AppConfig(
        models=[],
        judges=[JudgeConfig(name="qa", base_url="https://judge.test/v1", enable_web_search=True)],
        rubrics=[RubricDim(name="准确性", description="准确")],
        eval_options=EvalOptions(enable_classify=False),
    )
    captures = []

    class FakeJudge:
        def __init__(self, judge_cfg, providers, search_topk, **kwargs):
            self.cfg = judge_cfg
            self.model = judge_cfg.model or judge_cfg.name
            self.persona = "test"
            self.client = object()
            _, tool_map = tools.build_tools(
                judge_cfg.enable_web_search, providers, search_topk, False, **kwargs,
            )
            captures.append(tool_map["web_search"]("验证问题"))

        async def complete(self, system, user, **kwargs):
            return JudgeReply(content='{"rubric": {}, "total": 5, "correctness": "right", "rationale": "正常"}')

    monkeypatch.setattr(runner, "JudgeClient", FakeJudge)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(tools, "managed_tavily_request", lambda *args, **kwargs: [{"title": "证据"}])
    options = {}
    runtime = server._with_search_provider_config("single", options, cfg)
    task = Task(id="search-test", mode="single", items=[{"query": "问题", "answer": "回答"}], options=options)
    await runner.run_eval(task, runtime)
    assert task.status == "done"
    assert captures == [["[tavily] 证据："]]
