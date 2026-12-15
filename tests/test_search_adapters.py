"""Offline checks for signed adapters and managed search configuration."""
from __future__ import annotations

import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
import requests
from fastapi.testclient import TestClient

from auto_eval.config import AppConfig, EvalOptions, JudgeConfig
from auto_eval.judges import search_adapters as adapters, tools
from auto_eval.web import server
from auto_eval.web.search_providers import SearchProviderPayload, SearchProviderStore


FIXTURE_KEY = "test-key-for-search-signature"


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    fake_config = json.loads((Path(__file__).resolve().parents[1] / "config/search_providers.example.json").read_text())
    path = tmp_path / "approved_search.json"
    path.write_text(json.dumps(fake_config))
    monkeypatch.setenv("AUTO_EVAL_SEARCH_CONFIG", str(path))
    return adapters.load_search_deployment()


@pytest.mark.parametrize("kind", ["search_internal", "google"])
def test_adapter_signs_the_exact_sent_bytes_and_maps_results(deployment, monkeypatch, kind):
    spec = deployment.legacy[kind]
    extras = {"filters": {"language": ["中文", "en"], "strict": True}, "limit": 3}
    template = {**spec.params, **extras, "query": "unused", "sn": "template-sn"}
    target = adapters.bind_search_target(deployment, kind, spec.endpoint_id, template)
    response_data = {
        "google": {"data": [{"link": "https://example.com", "title": "标题", "content": "摘要"}]},
        "search_internal": {"results": {"webreader_candidates": [
            {"link": "https://example.com", "title": "标题", "content": "摘要"},
        ]}},
    }

    rows = response_data["google"]["data"] if kind == "google" else response_data[kind]["results"]["webreader_candidates"]
    rows[:0] = [{}, {"content": None}, {"content": ""}, {"content": "   "}]
    rows.append({"content": "超过限额"})

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def post(self, url, *, headers, data, timeout, allow_redirects):
            assert url == target.url
            assert not self.trust_env and not allow_redirects
            assert timeout == 6
            body = json.loads(data)
            assert body["query"] == "中文检索"
            assert {field: body[field] for field in extras} == extras
            assert "cpId" not in body and "traffic_identity" not in body
            if kind == "google":
                assert headers["body"].encode("latin-1") == data
                assert body["hasContent"] == "true"
                assert body["sn"] == "template-sn"
                assert headers["cpId"] == spec.params["cpId"]
                signed = headers["timestamp"].encode() + headers["random"].encode() + data
                expected = hmac.digest(FIXTURE_KEY.encode(), signed, "sha256").hex().upper()
                assert headers["authCode"] == expected
            else:
                prefix = f"timestamp={headers['timestamp']}&url={urlsplit(url).path}&body=".encode()
                expected = hmac.digest(FIXTURE_KEY.encode(), prefix + data, "sha256").hex()
                assert headers["Authorization"] == expected
                assert body["sn"].startswith("document_auto_eval_agent_")
                assert body["need_box_ids"] == target.params["need_box_ids"]
                assert headers["x-traffic-identity"] == spec.params["traffic_identity"]
            assert FIXTURE_KEY not in str(headers)
            return SimpleNamespace(status_code=200, json=lambda: response_data[kind])

    monkeypatch.setattr(adapters.requests, "Session", Session)
    assert adapters.request_internal_search(target, "中文检索", 1, FIXTURE_KEY, timeout=6) == [
        {"url": "https://example.com", "title": "标题", "snippet": "摘要"},
    ]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_EVAL_CREDENTIAL_KEY", "test-encryption-key")
    monkeypatch.setattr(tools, "_SEARCH_CACHE", {})
    store = SearchProviderStore(tmp_path)
    monkeypatch.setattr(server, "_search_provider_store", lambda: store)
    return store


def test_web_crud_checks_endpoint_and_tests_the_draft_without_saving(deployment, store, monkeypatch):
    client = TestClient(server.app)
    path = "/api/search-providers"
    spec = deployment.legacy["search_internal"]
    payload = {"name": "内部", "kind": "search_internal", "endpoint_id": spec.endpoint_id,
               "params": spec.params, "api_key": FIXTURE_KEY}
    assert client.get(path).json()["endpoints"] == [
        {"id": "internal-search", "kind": "search_internal"}, {"id": "internal-google", "kind": "google"},
    ]
    assert client.post(path, json={**payload, "endpoint_id": "http://example.com"}).status_code == 422
    assert client.post(path, json={**payload, "endpoint_id": "internal-google"}).status_code == 422
    assert client.post(path, json={**payload, "params": []}).status_code == 422
    assert not store.path.exists()

    tested = []
    def search(target, query, topk, key, *, timeout):
        tested.append((target, query, topk))
        assert key == FIXTURE_KEY
        return [{"title": "查证"}]

    monkeypatch.setattr(tools, "request_internal_search", search)
    draft = {key: payload[key] for key in ("kind", "endpoint_id", "params", "api_key")}
    probe = client.post(path + "/test", json={**draft, "query": "自定义试搜"})
    assert probe.status_code == 200 and probe.json()["count"] == 1
    assert tested[0][1:] == ("自定义试搜", 1)
    assert not store.path.exists()
    assert not store.key_path.exists()

    saved = client.post(path, json=payload)
    assert saved.status_code == 201
    provider = saved.json()["provider"]
    body = dict(spec.params)
    assert provider["auth_id"] == body.pop("traffic_identity")
    assert provider["params"] == body
    assert FIXTURE_KEY not in saved.text + store.path.read_text()
    assert client.post(f"{path}/{provider['id']}/test").status_code == 200
    changed = client.post(path + "/test", json={"provider_id": provider["id"], "kind": "google",
        "endpoint_id": "internal-google", "params": deployment.legacy["google"].params})
    assert changed.status_code == 422
    assert len(tested) == 2


@pytest.mark.parametrize("kind", ["search_internal", "google"])
def test_web_direct_url_uses_body_template_in_draft_and_runtime(store, monkeypatch, kind):
    # Direct profiles must not depend on the legacy deployment config, even if it is invalid.
    monkeypatch.setenv("AUTO_EVAL_SEARCH_CONFIG", "/missing-search-deployment.json")
    client = TestClient(server.app, base_url="https://eval.example.test", headers={
        "Origin": "https://eval.example.test", "X-Forwarded-For": "192.0.2.1", "X-Forwarded-Proto": "https",
    })
    path = "/api/search-providers"
    url = "https://search.example.test/api/search"
    body = {"extra": {"language": ["zh", "en"]}, "limit": 5}
    draft = {"kind": kind, "base_url": url, "auth_id": "team", "api_key": FIXTURE_KEY,
             "params": {**body, "query": "placeholder"}}
    calls = []

    def search(target, query, topk, key, *, timeout):
        calls.append((target.url, target.params, target.auth_id, query, key))
        return [{"title": "查证"}]

    monkeypatch.setattr(tools, "request_internal_search", search)
    assert client.post(path + "/test", json={**draft, "query": "试搜"}).status_code == 200
    assert not store.path.exists()
    saved = client.post(path, json={**draft, "name": "直连"})
    assert saved.status_code == 201
    provider = saved.json()["provider"]
    assert provider["base_url"] == url and provider["params"] == body
    assert not provider["endpoint_id"] and FIXTURE_KEY not in saved.text
    provider_id = provider["id"]
    (runtime,) = store.resolve(provider_id)
    assert runtime.request("正式检索", 1, 5.0) == [{"title": "查证"}]
    assert calls == [(url, body, "team", query, FIXTURE_KEY) for query in ("试搜", "正式检索")]

    updated = client.put(f"{path}/{provider_id}", json={**draft, "name": "直连", "api_key": "", "max_concurrency": 3})
    assert updated.status_code == 200 and updated.json()["provider"]["max_concurrency"] == 3
    changed = {**draft, "base_url": "https://another.example.test/api/search", "api_key": ""}
    assert client.put(f"{path}/{provider_id}", json={**changed, "name": "直连"}).status_code == 422
    assert client.post(path + "/test", json={**changed, "provider_id": provider_id}).status_code == 422
    assert client.post(path, json={**draft, "name": "错误地址", "base_url": "https://search.example.test"}).status_code == 422


def test_web_search_settings_reject_browser_form_disguised_as_json(store):
    path = "/api/search-providers"
    draft = {"kind": "search_internal", "base_url": "http://search.example.test/api/search",
             "auth_id": "team", "api_key": FIXTURE_KEY}
    client = TestClient(server.app, headers={"Origin": "https://other.example.test", "Content-Type": "text/plain"})
    assert client.post(path, content=json.dumps({**draft, "name": "direct"})).status_code == 415
    assert client.post(path + "/test", content=json.dumps(draft)).status_code == 415
    assert not store.path.exists()


def test_web_aggregates_across_kinds_despite_empty_or_failed_sources_and_can_disable(deployment, store, monkeypatch):
    cfg = AppConfig(models=[], judges=[JudgeConfig(name="qa", enable_web_search=True)], rubrics=[],
                    eval_options=EvalOptions(search_provider="tavily"))
    spec = deployment.legacy["google"]
    google = store.save(SearchProviderPayload(name="Google", kind="google", endpoint_id=spec.endpoint_id,
                        params=spec.params, priority=1, api_key="google-key"))
    tavily = store.save(SearchProviderPayload(name="Tavily", api_key="tavily-key"))
    calls = []

    def call_google(target, query, topk, key, *, timeout):
        calls.append(("google", key))
        if query == "failure":
            raise requests.Timeout()
        return []

    def call_tavily(query, topk, key, *, timeout):
        calls.append(("tavily", key))
        return [{"title": "标题", "snippet": "证据"}]

    monkeypatch.setattr(tools, "request_internal_search", call_google)
    monkeypatch.setattr(tools, "managed_tavily_request", call_tavily)
    options = {}
    runtime = server._with_search_provider_config("single", options, cfg)
    assert runtime.eval_options._managed_search("empty") == ["[tavily] 标题：证据"]
    assert sorted(calls) == [("google", "google-key"), ("tavily", "tavily-key")]
    assert runtime.eval_options._managed_search("failure") == ["[tavily] 标题：证据"]
    assert sorted(calls[-2:]) == [("google", "google-key"), ("tavily", "tavily-key")]
    assert options["search_backend"]["providers"][0]["kind"] == "google"
    assert "google-key" not in json.dumps(options)

    selected = {"search_provider_id": "disabled"}
    assert not server._with_search_provider_config("single", selected, cfg).judges[0].enable_web_search
    assert server._with_search_provider_config("operation", dict(selected), cfg).judges[0].enable_web_search
    assert selected["search_backend"] == {"mode": "disabled"}

    store.save(SearchProviderPayload(name="Google", kind="google", endpoint_id=spec.endpoint_id,
               params=spec.params, enabled=False), google["id"])
    store.save(SearchProviderPayload(name="Tavily", enabled=False), tavily["id"])
    assert not server._with_search_provider_config("single", {}, cfg).judges[0].enable_web_search


def test_old_search_name_and_key_still_work_with_deployment_profile(deployment, monkeypatch):
    monkeypatch.delenv("SEARCH_INTERNAL_API_KEY", raising=False)
    monkeypatch.setenv("SEARCH_PLAN_INTERNAL_API_KEY", "legacy-key")
    seen = []
    def call(target, query, topk, key, *, timeout):
        seen.append((target.kind, key))
        return [{"title": "标题", "snippet": "证据"}]

    monkeypatch.setattr(tools, "request_internal_search", call)
    assert tools.web_search("测试", ["search_plan_internal", "search_internal"]) == ["[search_internal] 标题：证据"]
    assert seen == [("search_internal", "legacy-key")]
