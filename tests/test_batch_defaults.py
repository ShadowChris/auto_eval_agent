from types import SimpleNamespace

from fastapi.testclient import TestClient

from auto_eval.web import server


def test_operation_defaults_saved_and_overridden_by_task(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "RUNS_DIR", tmp_path)
    monkeypatch.delenv("AUTO_EVAL_SINGLE_CONCURRENCY", raising=False)
    monkeypatch.setattr(server, "_terminal_user_judge_name", lambda _: "judge_2")
    config = SimpleNamespace()
    url = "/api/operation/batch-defaults"
    client = TestClient(server.app)
    original = server._with_operation_eval_persona(config, "operation", {})
    assert not client.get(url).json()["saved"]
    settings = {"concurrency": 16, "eval_timeout_s": 600,
                "request_rate_limit": {"max_requests": 7, "window_seconds": 2, "strategy": "smooth"}}
    assert client.put(url, json=settings).json()["defaults"] == settings
    assert TestClient(server.app).get(url).json()["defaults"] == settings
    assert server._single_eval_concurrency() == 16
    assert original["concurrency"] == 35
    applied = server._with_operation_eval_persona(config, "operation", {})
    assert all(applied[key] == value for key, value in settings.items())
    overrides = {"concurrency": 8, "eval_timeout": 120, "request_rate_limit": {"max_requests": 5}}
    run = server._with_operation_eval_persona(config, "operation", overrides)
    assert run["concurrency"] == 8 and "eval_timeout_s" not in run and run["eval_timeout"] == 120
    assert run["request_rate_limit"] == {**settings["request_rate_limit"], "max_requests": 5}
    assert server._with_operation_eval_persona(config, "single", {}) == {}
    for bad in ({"concurrency": 0}, {"eval_timeout_s": 5}, {"request_rate_limit": {"max_requests": 0}}):
        assert client.put(url, json={**settings, **bad}).status_code == 422
    assert client.get(url).json()["defaults"] == settings
