import json
from datetime import datetime

import pytest
from fastapi import HTTPException

from auto_eval.web import history
from auto_eval.web import server
from auto_eval.web.tasks import Task


def test_new_history_name_is_time_sortable_and_loadable_by_task_id(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    created_at = datetime(2026, 7, 17, 10, 39, 30).astimezone().timestamp()
    session_name = history.make_session_name(created_at, "operation", "aa5cd32001ec")
    task = Task(
        id="aa5cd32001ec",
        mode="operation",
        items=[],
        options={},
        dataset_name="operation_cases.jsonl",
        note="首轮回归，留档",
        session_name=session_name,
        created_at=created_at,
        started_at=created_at + 1,
        finished_at=created_at + 66.5,
        duration_s=65.5,
    )

    assert history.save_task(task)
    path = tmp_path / "20260717_103930_operation_aa5cd32001ec.json"
    assert path.exists()
    assert history.load_snapshot(task.id)["session_name"] == session_name
    assert history.list_snapshots()[0]["session_name"] == session_name
    assert history.list_snapshots()[0]["dataset_name"] == "operation_cases.jsonl"
    assert history.list_snapshots()[0]["note"] == "首轮回归，留档"
    assert history.list_snapshots()[0]["duration_s"] == 65.5
    assert history.delete_snapshot(task.id)
    assert not path.exists()


def test_legacy_history_filename_remains_compatible(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    legacy = tmp_path / "legacy123.json"
    legacy.write_text(json.dumps({
        "task_id": "legacy123",
        "mode": "single",
        "items": [],
        "results": [],
        "status": "done",
        "created_at": 1_700_000_000,
    }), encoding="utf-8")

    assert history.load_snapshot("legacy123")["task_id"] == "legacy123"
    assert history.delete_snapshot("legacy123")
    assert not legacy.exists()


def test_history_list_limit_zero_returns_all_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    for index in range(3):
        task = Task(
            id=f"task-{index}",
            mode="operation",
            items=[],
            options={},
            created_at=float(index + 1),
        )
        assert history.save_task(task)

    assert len(history.list_snapshots(limit=2)) == 2
    assert len(history.list_snapshots(limit=0)) == 3


@pytest.mark.parametrize("paginated", [False, True])
def test_history_lists_saved_versions_without_guessing_legacy_values(tmp_path, monkeypatch, paginated):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    records = {
        "full": {"options": {"keyframe_version": "frames-v2", "standard_version": "rules-v1"}},
        "extract": {"options": {"keyframe_version": "frames-v1", "execution_mode": "extract_only"}},
        "reuse": {
            "options": {"standard_version": "rules-v1", "execution_mode": "evaluate_only"},
            "results": [{"index": 0, "keyframe_version": "frames-v1"}, {"index": 1, "keyframe_versions": ["frames-v1", "frames-v2"]}],
        },
        "legacy": {},
        "other": {"mode": "single"},
    }
    for task_id, fields in records.items():
        row = {"task_id": task_id, "mode": "operation", "status": "done", **fields}
        (tmp_path / f"{task_id}.json").write_text(json.dumps(row), encoding="utf-8")

    rows = history.list_snapshots_page()[0] if paginated else history.list_snapshots()
    by_id = {row["task_id"]: row for row in rows}
    assert by_id["full"]["keyframe_version"] == "frames-v2"
    assert by_id["full"]["standard_version"] == "rules-v1"
    assert by_id["extract"]["keyframe_version"] == "frames-v1"
    assert by_id["extract"]["standard_version"] is None
    assert by_id["reuse"]["keyframe_version"] is None
    assert by_id["reuse"]["keyframe_versions"] == ["frames-v1", "frames-v2"]
    assert by_id["reuse"]["standard_version"] == "rules-v1"
    assert by_id["legacy"]["keyframe_version"] is None
    assert by_id["legacy"]["standard_version"] is None
    assert "keyframe_version" not in by_id["other"]


def test_historical_dates_match_exact_revision_without_rewriting_history(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    digest = "d9a6c3994a0c24a5168161522ab97b19864d0fb1c3dd91200333cf37eff9a7e6"
    options = {"keyframe_version": "hybrid-state-v4.13", "standard_version": "operation-v1.1",
               "evaluation_snapshot": {"policy_hash": digest}}
    data = {"task_id": "old", "mode": "operation", "status": "done", "options": options}
    path = tmp_path / "old.json"
    original = json.dumps(data)
    path.write_text(original)
    info = history.list_snapshots()[0]["version_info"]
    assert info["operation-v1.1"]["updated_at"] == "2026-12-22"
    assert info["keyframe-v1.1"]["updated_at"] == "2026-11-19"
    assert history.list_snapshots_page()[0][0]["version_info"] == info
    assert history.snapshot_payload(data, compact=True)["version_info"] == info
    assert path.read_text() == original
    options["evaluation_snapshot"]["policy_hash"] = "unknown"
    assert "operation-v1.1" not in history.snapshot_payload(data)["version_info"]
    del options["evaluation_snapshot"]
    data["results"] = [{"index": 0, "policy_hash": digest}]
    assert history.snapshot_payload(data)["version_info"] == info
    data["results"].append({"index": 1, "policy_hash": "other"})
    assert "operation-v1.1" not in history.snapshot_payload(data)["version_info"]


def test_history_note_api_updates_task_and_persists(monkeypatch):
    task = Task(
        id="note-task",
        mode="operation",
        items=[],
        options={},
        note="旧备注",
    )
    saved = []
    monkeypatch.setattr(server, "get_task", lambda _: task)
    monkeypatch.setattr(server, "save_task", lambda value: saved.append(value.note) or True)

    response = server.api_history_note(
        task.id,
        server.HistoryNoteReq(note="  第二轮回归\n已通过  "),
    )

    assert response["note"] == "第二轮回归\n已通过"
    assert task.note == "第二轮回归\n已通过"
    assert saved == ["第二轮回归\n已通过"]


def test_history_note_ui_supports_multiline_editing_and_full_display():
    static_dir = server.STATIC_DIR
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "style.css").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")

    assert '<textarea\n                  v-model="historyNoteDrafts[h.task_id]"' in html
    assert '@keydown.ctrl.enter.prevent="saveHistoryNote(h)"' in html
    assert '@keydown.meta.enter.prevent="saveHistoryNote(h)"' in html
    assert '@keyup.enter="saveHistoryNote(h)"' not in html
    assert ".history-note-text {" in css
    assert "white-space: pre-wrap;" in css
    assert "overflow-wrap: anywhere;" in css
    assert ".history-note-editor textarea {" in css
    assert 'v-for="h in pagedHistoryItems"' in html
    assert 'v-model.number="historyPageSize"' in html
    assert "changeHistoryPage(-1)" in html
    assert "jumpTablePage('history')" in html
    assert "page_size: String(historyPageSize.value)" in js
    assert "historyTotal.value = Number.isFinite(Number(d.total))" in js
    assert 'v-for="h in pagedHistoryItems"' in html
    assert 'cancelHistoryTask(h)' in html
    assert "historyStatusLabel(h.status)" in html
    assert 'partial_completed: "部分完成"' in js
    assert 'failed: "失败"' in js
    assert 'cancelled: "取消"' in js
    assert 'class="history-duration-cell">耗时</th>' in html
    assert "formatHistoryDuration(h)" in html
    assert "function formatHistoryDuration(item)" in js
    assert 'if (rawSeconds == null) return "—";' in js
    assert ".history-table .history-duration-cell" in css
    assert 'class="history-dataset-cell"' in html
    assert 'class="history-task-id" :title="h.task_id">task_id: {{ h.task_id }}' in html
    assert ".history-task-id {" in css
    assert "'cell-full': c.key==='item_id'" in html
    assert ".cell-clamp.cell-full {" in css
    assert "max-height: none;" in css
    assert "function resetEvaluationView()" in js
    assert "resetEvaluationView();\n      mode.value = k;" in js
    assert "if (running.value) connectSSE();" in js
    assert "`/api/eval/${connectedTaskId}/stream?after=${encodeURIComponent(after)}`" in js
    assert 'es.addEventListener("task_state"' in js
    assert "eventCursor.value = Math.max(0, Number(d.event_cursor) || 0)" in js
    assert 'controller.abort("timeout")' in js
    assert "total.value = Number.isFinite(Number(d.total))" in js
    assert "progress.value = Number.isFinite(Number(d.done_total))" in js


def test_legacy_history_without_timing_keeps_duration_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    (tmp_path / "legacy-no-timing.json").write_text(
        json.dumps({
            "task_id": "legacy-no-timing",
            "mode": "single",
            "items": [],
            "results": [],
            "status": "done",
            "created_at": 1_700_000_000,
            "updated_at": 1_700_003_600,
        }),
        encoding="utf-8",
    )

    row = history.list_snapshots()[0]

    assert row["started_at"] is None
    assert row["finished_at"] is None
    assert row["duration_s"] is None


def test_history_page_reads_only_requested_snapshot_window(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path)
    for index in range(3):
        task = Task(
            id=f"task-{index}",
            mode="operation",
            items=[{"query": f"q{index}"}],
            options={},
            session_name=f"20260815_12000{index}_operation_task-{index}",
            dataset_name=f"dataset-{index}.jsonl",
            created_at=float(index + 1),
        )
        assert history.save_task(task)

    first, total = history.list_snapshots_page(page=1, page_size=2)
    second, second_total = history.list_snapshots_page(page=2, page_size=2)

    assert total == second_total == 3
    assert [row["task_id"] for row in first] == ["task-2", "task-1"]
    assert [row["task_id"] for row in second] == ["task-0"]


def test_history_note_api_limits_length(monkeypatch):
    task = Task(id="note-task", mode="operation", items=[], options={})
    monkeypatch.setattr(server, "get_task", lambda _: task)

    with pytest.raises(HTTPException, match="1000"):
        server.api_history_note(
            task.id,
            server.HistoryNoteReq(note="x" * 1001),
        )
