from fastapi.testclient import TestClient

from auto_eval.web import query_detail, server


def test_detail_selects_latest_and_matches_media_by_path(monkeypatch):
    item = {"id": "q", "query": "问", "metadata": {"GT": "目标"},
            "query_images": ["img.jpg"], "frames": ["a.jpg", "b.jpg"]}
    monkeypatch.setattr(server, "load_snapshot", lambda _: {"task_id": "test", "items": [item]})
    monkeypatch.setattr(server, "get_live_task", lambda _: None)
    records = [{"attempt_no": 0, "image_refs": ["old.jpg"]},
               {"attempt_no": 1, "system": "历史标准", "user": "原文",
                "image_refs": ["img.jpg", "b.jpg"], "image_roles": ["query_image", "recording_frame"],
                "llm_rounds": [{"usage": {"total_tokens": 100}}]}]
    monkeypatch.setattr(query_detail, "load_item_judge_calls", lambda *_: {"judge_calls": records})
    client = TestClient(server.app)
    url = "/api/eval/test/items/0/export?format=detail"
    response = client.get(url)
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert payload["inputs"]["expected_result"] == "目标"
    assert payload["resources"][0]["frame_count"] == 2
    assert payload["resources"][0]["index"] is None
    latest, earlier = payload["calls"]
    assert latest["system"] == "历史标准" and latest["user"] == "原文"
    assert latest["rounds"][0]["usage"]["total_tokens"] == 100
    assert "query_image&image_index=0" in latest["media"][0]["url"]
    assert "/frames/1?group_index=0" in latest["media"][1]["url"]
    assert earlier["media"][0]["url"] is None
    records.clear()
    assert client.get(url).json()["calls"] == []
    assert client.get(url.replace("/0/", "/1/")).status_code == 404
