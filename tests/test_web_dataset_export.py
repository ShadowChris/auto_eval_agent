import json
import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import pytest

from auto_eval.web import history, server


def _snapshot(project: Path) -> dict:
    video_1 = project / "data" / "videos" / "one.mp4"
    video_2 = project / "data" / "videos" / "two.mp4"
    frame_dir = project / "runs" / "videos" / "imported" / "session" / "001_op_1"
    frame_1 = frame_dir / "kf_001.jpg"
    frame_2 = frame_dir / "kf_002.jpg"
    video_1.parent.mkdir(parents=True)
    frame_dir.mkdir(parents=True)
    video_1.write_bytes(b"video")
    video_2.write_bytes(b"video")
    frame_1.write_bytes(b"frame-1")
    frame_2.write_bytes(b"frame-2")
    (frame_dir / "keyframes.json").write_text(
        json.dumps({
            "video": str(video_1),
            "selected": [
                {"index": 1, "time": 1.5, "source": "scene", "keep_reason": "scene-change"},
                {"index": 2, "time": 3.0, "source": "terminal", "keep_reason": "final-frame"},
            ],
        }),
        encoding="utf-8",
    )
    return {
        "task_id": "task-1",
        "dataset_name": "operation_cases.jsonl",
        "mode": "operation",
        "items": [
            {
                "id": "op_1",
                "query": "打开设置",
                "source_line": 3,
                "source_data": {
                    "id": "op_1",
                    "index": "source_001",
                    "序号": "simple_001",
                    "session_id": "session-001",
                    "query": "打开设置",
                    "分享链接": "https://example.test/1",
                    "video_path": "data/videos/one.mp4",
                    "video_url_domain": "https://video.example.test/one.mp4",
                    "video_url_ip": "http://192.0.2.10/one.mp4",
                    "attachment_path": "/datasets/images/one.png",
                    "attachment_url_domain": "https://image.example.test/one.png",
                    "attachment_url_ip": "http://192.0.2.11/one.png",
                    "耗时": 4.5,
                    "context": "设置页已打开",
                    "answer": "已打开设置",
                    "picture_path": "data/answer.png",
                    "picture_obs_url": "https://example.test/answer.png",
                    "custom_field": "kept",
                },
                "video_path": str(video_1),
                "frames": [str(frame_1), str(frame_2)],
                "frame_count": 2,
                "duration": 4.5,
            },
            {
                "id": "op_2",
                "query": "关闭设置",
                "source_line": 4,
                "source_data": {
                    "id": "op_2",
                    "序号": "simple_002",
                    "session_id": "session-002",
                    "query": "关闭设置",
                    "分享链接": "",
                    "video_path": "data/videos/two.mp4",
                },
                "video_path": str(video_2),
                "frames": [],
                "frame_count": 0,
            },
            {
                "id": "op_3",
                "query": "打开蓝牙",
                "source_line": 5,
                "source_data": {
                    "id": "op_3",
                    "序号": "simple_003",
                    "session_id": "session-003",
                    "query": "打开蓝牙",
                    "video_path": "data/videos/missing.mp4",
                },
                "video_path": str(project / "data" / "videos" / "missing.mp4"),
            },
        ],
        # 故意使用与输入不同的完成顺序，并让第三条保持无结果。
        "results": [
            {
                "index": 1,
                "item_id": "op_2",
                "query": "关闭设置",
                "error": "provider failed",
            },
            {
                "index": 0,
                "item_id": "op_1",
                "query": "打开设置",
                "correctness": "ok",
                "execution_routes": ["fast_system", "skill"],
                "route_status": "detected",
                "route_evidence": [
                    {
                        "route": "fast_system",
                        "evidence_frames": [2],
                        "evidence": "直接弹出设置卡",
                        "confidence": 0.9,
                    }
                ],
                "route_rationale": "先快系统后 skill。",
                "issue_types": [],
                "is_low_level": "no",
                "total": 5,
                "rubric": {"操作完成度": 5, "步骤正确性": 4},
                "rubric_reasons": {
                    "操作完成度": "已打开设置",
                    "步骤正确性": "路径正确",
                },
                "rationale": "画面显示设置页已打开。",
                "latency_s": 8.25,
            },
        ],
        "summary": {},
        "item_progress": {},
    }


def test_export_keeps_source_fields_paths_and_input_alignment(
    tmp_path: Path,
    monkeypatch,
):
    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(history, "PROJECT_ROOT", tmp_path)

    sheets = history.export_rows(snapshot)

    assert list(sheets)[0] == "评估结果"
    user_results = sheets["评估结果"]
    assert list(user_results[0]) == list(history._OPERATION_USER_RESULT_HEADERS)
    assert list(user_results[0]) == [
        "数据集序号",
        "id",
        "metadata.id",
        "index",
        "session_id",
        "session_group",
        "turn_index",
        "is_start",
        "is_end",
        "query",
        "context",
        "attachment_path",
        "attachment_url_domain",
        "attachment_url_ip",
        "answer",
        "picture_path",
        "picture_obs_url",
        "correctness",
        "issue_types",
        "need_review_cate",
        "是否挂卡",
        "卡片类型",
        "卡片合适判断",
        "卡片合适判断原因",
        "rationale",
        "is_low_level",
        "total",
        "维度_操作完成度",
        "理由_操作完成度",
        "维度_步骤正确性",
        "理由_步骤正确性",
        "latency_s",
        "分享链接",
        "video_path",
        "video_url_domain",
        "video_url_ip",
        "录屏时长",
        "task_start_time",
        "task_end_time",
    ]
    assert user_results[0]["session_id"] == "session-001"
    assert user_results[0]["id"] == "op_1"
    assert user_results[0]["metadata.id"] == ""
    assert user_results[0]["context"] == "设置页已打开"
    assert user_results[0]["attachment_path"] == "/datasets/images/one.png"
    assert user_results[0]["attachment_url_domain"] == "https://image.example.test/one.png"
    assert user_results[0]["attachment_url_ip"] == "http://192.0.2.11/one.png"
    assert user_results[0]["answer"] == "已打开设置"
    assert user_results[0]["picture_path"] == "data/answer.png"
    assert user_results[0]["picture_obs_url"] == "https://example.test/answer.png"
    assert user_results[0]["correctness"] == "ok"
    assert user_results[0]["issue_types"] == ""
    assert user_results[0]["rationale"] == "画面显示设置页已打开。"
    assert user_results[0]["is_low_level"] == "no"
    assert user_results[0]["latency_s"] == 8.25
    assert user_results[0]["video_url_domain"] == "https://video.example.test/one.mp4"
    assert user_results[0]["video_url_ip"] == "http://192.0.2.10/one.mp4"
    assert user_results[0]["录屏时长"] == 4.5
    assert user_results[1]["correctness"] == ""
    assert user_results[2]["correctness"] == ""

    dataset = sheets["数据集明细"]
    assert len(dataset) == 3
    assert list(dataset[0])[:3] == ["数据集序号", "id", "metadata.id"]
    assert dataset[0]["分享链接"] == "https://example.test/1"
    assert dataset[0]["custom_field"] == "kept"
    assert dataset[0]["录屏项目相对路径"] == "data/videos/one.mp4"
    assert dataset[0]["抽帧目录项目相对路径"] == (
        "runs/videos/imported/session/001_op_1"
    )
    assert "帧项目相对路径" not in dataset[0]
    assert "抽帧数量" not in dataset[0]
    assert "录屏时长（秒）" not in dataset[0]

    results = sheets["逐题结果"]
    assert [row["item_id"] for row in results] == ["op_1", "op_2", "op_3"]
    assert list(results[0]) == [history._OPERATION_CARD_LABELS.get(key, key) for key in history._OPERATION_EXPORT_COLUMNS]
    assert list(results[0])[:8] == [
        "数据集序号",
        "item_id",
        "index",
        "序号",
        "sessionid",
        "query",
        "video_path",
        "分享链接",
    ]
    assert results[0]["index"] == "source_001"
    assert results[0]["序号"] == "simple_001"
    assert results[0]["sessionid"] == "session-001"
    assert results[0]["video_path"] == "data/videos/one.mp4"
    assert results[0]["分享链接"] == "https://example.test/1"
    assert results[1]["序号"] == "simple_002"
    assert results[1]["video_path"] == "data/videos/two.mp4"
    assert results[1]["分享链接"] == ""
    assert results[0]["correctness"] == "ok"
    assert results[0]["execution_routes"] == "fast_system；skill"
    assert results[0]["链路类型"] == "快系统；skill"
    assert results[0]["route_status"] == "detected"
    assert '"route": "fast_system"' in results[0]["route_evidence"]
    assert results[0]["route_rationale"] == "先快系统后 skill。"
    assert results[0]["理由_操作完成度"] == "已打开设置"
    assert results[0]["理由_步骤正确性"] == "路径正确"
    assert "has_video" not in results[0]
    assert "tool_trace" not in results[0]
    assert results[1]["评估状态"] == "评估失败"
    assert results[1]["correctness"] == ""
    assert results[2]["评估状态"] == "待评估"
    assert results[2]["correctness"] == ""

    frames = sheets["抽帧清单"]
    assert frames[0]["时间点"] == 1.5
    assert frames[0]["保留原因"] == "scene-change"
    assert "原始video_path" not in frames[0]
    assert frames[-1]["抽帧状态"] == "无抽帧结果"

    assert set(sheets) == {
        "评估结果",
        "数据集明细",
        "逐题结果",
        "抽帧清单",
        "运行汇总",
        "统计分布",
    }
    run_summary = sheets["运行汇总"][0]
    assert run_summary["total"] == 3
    assert run_summary["done"] == 1
    assert run_summary["failed"] == 1
    assert run_summary["pending"] == 1

    statistics = sheets["统计分布"]
    assert statistics[0] == {
        "统计类型": "Correctness 分布",
        "类别": "ok",
        "频次": 1,
        "占有效评估比例": 1.0,
    }


def test_operation_exports_flatten_legacy_metadata_without_prefix(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    source = snapshot["items"][0]["source_data"]
    for key in ("分享链接", "video_url_domain", "video_url_ip", "custom_field"):
        source.pop(key, None)
    source["metadata"] = {
        "share_url": "https://metadata.example.test/share",
        "video_url_domain": "https://metadata.example.test/video.mp4",
        "video_url_ip": "http://192.0.2.20/video.mp4",
        "custom_field": "metadata-value",
    }

    sheets = history.export_rows(snapshot)
    user_row = sheets["评估结果"][0]
    dataset_row = sheets["数据集明细"][0]
    jsonl_row = history.jsonl_export_rows(snapshot)[0]
    payload_source = history.snapshot_payload(snapshot)["items"][0]["source_data"]

    assert user_row["分享链接"] == "https://metadata.example.test/share"
    assert user_row["video_url_domain"] == "https://metadata.example.test/video.mp4"
    assert user_row["video_url_ip"] == "http://192.0.2.20/video.mp4"
    assert dataset_row["custom_field"] == "metadata-value"
    assert dataset_row["share_url"] == "https://metadata.example.test/share"
    assert "metadata.custom_field" not in dataset_row
    assert jsonl_row["custom_field"] == "metadata-value"
    assert jsonl_row["metadata"]["custom_field"] == "metadata-value"
    assert payload_source["custom_field"] == "metadata-value"
    assert payload_source["metadata"]["custom_field"] == "metadata-value"


def test_operation_export_outer_fields_override_metadata(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    source = snapshot["items"][0]["source_data"]
    source["metadata"] = {
        "分享链接": "https://metadata.example.test/share",
        "video_url_domain": "https://metadata.example.test/video.mp4",
    }

    sheets = history.export_rows(snapshot)

    assert sheets["评估结果"][0]["分享链接"] == "https://example.test/1"
    assert sheets["评估结果"][0]["video_url_domain"] == (
        "https://video.example.test/one.mp4"
    )


@pytest.mark.parametrize("metadata_id", ["business-001", "op_1", 0, None])
@pytest.mark.parametrize("parse_input", [False, True])
def test_operation_export_preserves_both_ids(
    tmp_path: Path, metadata_id, parse_input: bool,
) -> None:
    from auto_eval.web.parse_input import parse_jsonl

    snapshot = _snapshot(tmp_path)
    source = snapshot["items"][0]["source_data"]
    source["metadata"] = {"id": metadata_id}
    source["id_1"] = "existing-original-column"
    if parse_input:
        items, errors = parse_jsonl(json.dumps(source, ensure_ascii=False), "operation")
        assert not errors
        snapshot["items"][0] = items[0]

    sheets = history.export_rows(snapshot)
    for name in ("评估结果", "数据集明细"):
        row = sheets[name][0]
        assert list(row)[:3] == ["数据集序号", "id", "metadata.id"]
        assert row["id"] == "op_1"
        assert row["metadata.id"] == metadata_id
    assert sheets["数据集明细"][0]["id_1"] == "existing-original-column"
    assert "item_id" not in sheets["评估结果"][0]
    assert sheets["逐题结果"][0]["item_id"] == "op_1"
    batch_row = history.operation_comparison_batch(snapshot)["rows"][0]
    assert batch_row["id"] == "op_1"
    assert batch_row["export"]["metadata.id"] == metadata_id
    jsonl_row = history.jsonl_export_rows(snapshot)[0]
    assert jsonl_row["id"] == "op_1"
    assert jsonl_row["metadata"]["id"] == metadata_id


def test_task_time_bounds_survive_single_and_native_comparison_exports(tmp_path: Path, monkeypatch) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    from auto_eval.analysis.operation_comparison import compare_operation_batches

    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(history, "PROJECT_ROOT", tmp_path)
    snapshot["items"][0]["source_data"].update({"task_start_time": 0, "task_end_time": 3.25})
    snapshot["items"][0]["task_start_time"] = 1  # Export the original input, not adjusted runtime values.
    snapshot["items"][1].update({"task_start_time": 1.5, "task_end_time": 2.75})
    rows = history.export_rows(snapshot)["评估结果"]
    assert [(row["task_start_time"], row["task_end_time"]) for row in rows] == [
        (0, 3.25), (1.5, 2.75), ("", ""),
    ]

    workbook = openpyxl.load_workbook(BytesIO(history.build_xlsx(snapshot)), data_only=True)
    sheet = workbook["评估结果"]
    headers = [cell.value for cell in sheet[1]]
    start = headers.index("task_start_time") + 1
    end = headers.index("task_end_time") + 1
    assert sheet.cell(2, start).value == 0
    assert sheet.cell(2, start).data_type == "n"
    assert sheet.cell(2, end).value == 3.25
    assert sheet.cell(3, start).value == 1.5
    assert sheet.cell(4, start).value in (None, "")

    batches = [history.operation_comparison_batch(snapshot, include_source_data=True), history.operation_comparison_batch({**snapshot, "task_id": "task-2"}, include_source_data=True)]
    payload = compare_operation_batches(batches, baseline_task_id=snapshot["task_id"], include_union_rows=True)
    comparison = openpyxl.load_workbook(BytesIO(history.build_operation_comparison_xlsx(payload)), data_only=True)
    sheet = comparison["逐题横向对比"]
    headers = [cell.value for cell in sheet[2]]
    for field, expected in (("task_start_time", 0), ("task_end_time", 3.25)):
        columns = [index + 1 for index, header in enumerate(headers) if header == field]
        assert len(columns) == 2
        assert [sheet.cell(3, column).value for column in columns] == [expected, expected]
    for name in ("数据集明细_对照组", "数据集明细_实验组A"):
        detail = comparison[name]
        headers = [cell.value for cell in detail[2]]
        row = dict(zip(headers, [cell.value for cell in detail[3]]))
        assert row["custom_field"] == "kept"
        assert row["抽帧目录项目相对路径"] == "runs/videos/imported/session/001_op_1"
        assert row["数据版本"] == 1
        assert row["task_start_time"] == 0


def test_operation_xlsx_keeps_both_ids_and_comparison_reimport(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    from auto_eval.web.operation_comparison_import import import_operation_comparison_file

    snapshot = _snapshot(tmp_path)
    snapshot["items"][0]["source_data"]["metadata"] = {"id": "business-001"}
    snapshot["items"][0]["source_data"].update({"task_start_time": 0, "task_end_time": 3.25})
    content = history.build_xlsx(snapshot)
    workbook = openpyxl.load_workbook(BytesIO(content), data_only=True)
    for name in ("评估结果", "数据集明细"):
        sheet = workbook[name]
        assert [sheet.cell(1, column).value for column in (1, 2, 3)] == [
            "数据集序号", "id", "metadata.id",
        ]
        assert sheet["B2"].value == "op_1"
        assert sheet["C2"].value == "business-001"

    imported = import_operation_comparison_file("results.xlsx", content)
    assert imported["rows"][0]["id"] == "op_1"
    assert imported["rows"][0]["export"]["metadata.id"] == "business-001"
    assert imported["rows"][0]["export"]["task_start_time"] == 0
    assert imported["rows"][0]["export"]["task_end_time"] == 3.25


def test_operation_xlsx_contains_two_statistics_tables(tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    snapshot = _snapshot(tmp_path)
    content = history.build_xlsx(snapshot)
    workbook_path = tmp_path / "operation.xlsx"
    workbook_path.write_bytes(content)

    workbook = openpyxl.load_workbook(workbook_path, data_only=True)
    assert workbook.sheetnames[0] == "评估结果"
    result_sheet = workbook["评估结果"]
    assert result_sheet.freeze_panes is None
    from openpyxl.utils import get_column_letter

    end_column = get_column_letter(len(history._OPERATION_USER_RESULT_COLUMNS))
    assert result_sheet.auto_filter.ref == f"A1:{end_column}4"
    assert result_sheet.sheet_view.showGridLines is None
    assert result_sheet["A1"].fill.patternType is None
    assert result_sheet["A1"].alignment.wrap_text is None
    assert result_sheet["A2"].fill.patternType is None
    assert result_sheet["A2"].alignment.wrap_text is None
    assert "统计分布" in workbook.sheetnames
    sheet = workbook["统计分布"]
    values = [
        [cell.value for cell in row]
        for row in sheet.iter_rows()
    ]
    assert values[0][0] == "任务类评估统计"
    assert ["Correctness 分布", None, None] in values
    assert ["Issue Type 分布", None, None] in values
    assert any(row[0] == "统计结论" for row in values)
    assert any(
        row[0] == "OK 率（OK+NOK 口径）" and row[1] == "100.00%"
        for row in values
    )


def test_operation_statistics_api_returns_excel_source_json(
    tmp_path: Path,
    monkeypatch,
) -> None:
    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(server, "get_live_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)

    response = server.api_operation_statistics("task-1")
    payload = json.loads(response.body)

    assert payload["schema_version"] == 2
    assert payload["task_id"] == "task-1"
    assert payload["dataset_name"] == "operation_cases.jsonl"
    assert payload["statistics"]["valid_count"] == 1
    assert payload["statistics"]["ok_rate"] == 1.0
    assert payload["statistics"]["nok_rate"] == 0.0
    assert [
        row["correctness"]
        for row in payload["statistics"]["correctness_rows"]
    ] == ["ok", "nok", "no_support"]

    download = server.api_operation_statistics("task-1", download=True)
    assert download.media_type == "application/json"
    assert "operation_cases_statistics.json" in unquote(
        download.headers["content-disposition"]
    )


def test_operation_statistics_api_defers_multi_group_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    snapshot = _snapshot(tmp_path)
    snapshot["options"] = {"operation_layout": "multi_group"}
    monkeypatch.setattr(server, "get_live_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)

    with pytest.raises(server.HTTPException) as raised:
        server.api_operation_statistics("task-1")

    assert raised.value.status_code == 409
    assert "多组评估" in str(raised.value.detail)


def test_operation_export_cleanup_is_decoupled_from_other_modes(
    tmp_path: Path,
    monkeypatch,
):
    snapshot = _snapshot(tmp_path)
    snapshot["mode"] = "single"
    monkeypatch.setattr(history, "PROJECT_ROOT", tmp_path)

    sheets = history.export_rows(snapshot)

    assert sheets["数据集明细"][0]["帧项目相对路径"].splitlines() == [
        "runs/videos/imported/session/001_op_1/kf_001.jpg",
        "runs/videos/imported/session/001_op_1/kf_002.jpg",
    ]
    assert sheets["抽帧清单"][0]["原始video_path"] == "data/videos/one.mp4"
    assert "逐题-default" in sheets
    assert "评估失败" in sheets
    assert "运行信息" in sheets
    assert "运行汇总" not in sheets


def test_old_operation_results_are_converted_only_when_read_or_exported(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    snapshot["results"][1].update({
        "correctness": "partial",
        "error_type": "路径冗余",
    })
    snapshot["results"][1].pop("issue_types", None)

    payload = history.snapshot_payload(snapshot)
    converted = next(row for row in payload["results"] if row.get("item_id") == "op_1")
    assert converted["correctness"] == "ok"
    assert converted["issue_types"] == ["路径冗余"]
    assert "error_type" not in converted

    sheets = history.export_rows(snapshot)
    exported = next(row for row in sheets["逐题结果"] if row.get("item_id") == "op_1")
    assert exported["correctness"] == "ok"
    assert exported["issue_types"] == "路径冗余"

    original = next(row for row in snapshot["results"] if row.get("item_id") == "op_1")
    assert original["correctness"] == "partial"
    assert "issue_types" not in original


def test_write_frames_zip_contains_images_and_manifest(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    archive = tmp_path / "export.zip"

    history.write_frames_zip(snapshot, archive, project_root=tmp_path)

    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        assert "001_op_1/kf_001.jpg" in names
        assert "001_op_1/kf_002.jpg" in names
        assert "001_op_1/keyframes.json" in names
        manifest = [
            json.loads(line)
            for line in zf.read("manifest.jsonl").decode("utf-8").splitlines()
        ]
        assert manifest[0]["video_project_path"] == "data/videos/one.mp4"
        assert manifest[0]["timestamp"] == 1.5
        assert manifest[0]["keep_reason"] == "scene-change"
        assert any(
            row["id"] == "op_2" and row["status"] == "missing"
            for row in manifest
        )
        metadata = json.loads(zf.read("001_op_1/keyframes.json"))
        assert metadata["video"] == "data/videos/one.mp4"


def test_write_frames_zip_can_export_one_dataset_item(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    archive = tmp_path / "single-item.zip"

    history.write_frames_zip(
        snapshot,
        archive,
        project_root=tmp_path,
        item_indexes={0},
    )

    with zipfile.ZipFile(archive) as zf:
        assert "001_op_1/kf_001.jpg" in zf.namelist()
        assert not any(name.startswith("002_") for name in zf.namelist())
        manifest = [
            json.loads(line)
            for line in zf.read("manifest.jsonl").decode("utf-8").splitlines()
        ]
        assert {row["id"] for row in manifest} == {"op_1"}


def test_load_item_judge_calls_matches_task_and_item_index(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    snapshot.update({
        "task_id": "task-1",
        "session_name": "session-1",
    })
    trace = tmp_path / "runs" / "judge_calls_operation.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "task_id": "task-1",
            "session_name": "session-1",
            "item_index": 0,
            "item_id": "op_1",
            "judge": "judge_2",
            "model_raw_output": "raw-2",
        },
        {
            "task_id": "task-1",
            "session_name": "session-1",
            "item_index": 0,
            "item_id": "op_1",
            "judge": "judge_1",
            "model_raw_output": "raw-1",
        },
        {
            "task_id": "task-1",
            "session_name": "session-1",
            "item_index": 1,
            "item_id": "op_2",
            "judge": "judge_2",
        },
        {
            "task_id": "other-task",
            "item_index": 0,
            "item_id": "op_1",
            "judge": "judge_2",
        },
    ]
    trace.write_text(
        "".join(json.dumps(row) + "\n" for row in records),
        encoding="utf-8",
    )

    payload = history.load_item_judge_calls(
        snapshot,
        0,
        runs_dir=trace.parent,
        project_root=tmp_path,
        trace_paths=[trace],
    )

    assert payload["item_id"] == "op_1"
    assert payload["judge_call_count"] == 2
    assert {
        row["model_raw_output"] for row in payload["judge_calls"]
    } == {"raw-1", "raw-2"}
    assert payload["judge_calls"][0]["_trace_file"] == (
        "runs/judge_calls_operation.jsonl"
    )


def test_load_item_judge_calls_uses_snapshot_task_trace_path(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("AUTO_EVAL_JUDGE_TRACE_DIR", raising=False)
    monkeypatch.delenv("AUTO_EVAL_JUDGE_TRACE", raising=False)
    snapshot = _snapshot(tmp_path)
    snapshot.update({
        "task_id": "task-structured",
        "session_name": "20260821_103930_operation_task-structured",
        "judge_trace_path": (
            "runs/judge_calls/2026-08-21/task-structured/judge_calls.jsonl"
        ),
    })
    trace = tmp_path / snapshot["judge_trace_path"]
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text(json.dumps({
        "task_id": "task-structured",
        "session_name": snapshot["session_name"],
        "item_index": 0,
        "item_id": "op_1",
        "judge": "judge_1",
        "model_raw_output": "structured raw",
    }) + "\n", encoding="utf-8")

    payload = history.load_item_judge_calls(
        snapshot,
        0,
        runs_dir=tmp_path / "runs",
        project_root=tmp_path,
    )

    assert payload["judge_call_count"] == 1
    assert payload["judge_calls"][0]["model_raw_output"] == "structured raw"
    assert payload["judge_calls"][0]["_trace_file"] == snapshot["judge_trace_path"]


@pytest.mark.parametrize("round_data,status,content_status", [
    ({"usage": {"reasoning_tokens": 1218}}, "confirmed", "not_recorded"),
    ({"content": "<analysis>只有正文分析</analysis>", "usage": None}, "unconfirmed", "not_recorded"),
    ({"reasoning_content": "原生思考", "usage": None}, "confirmed", "recorded"),
    ({"reasoning_content": "", "usage": {"reasoning_tokens": 0}}, "unconfirmed", "not_returned"),
])
def test_judge_download_distinguishes_native_reasoning_and_legacy_logs(
    tmp_path, round_data, status, content_status,
):
    snapshot = _snapshot(tmp_path)
    snapshot["task_id"] = "task-reasoning"
    trace = tmp_path / "judge_calls.jsonl"
    record = {
        "task_id": "task-reasoning", "item_index": 0, "item_id": "op_1",
        "llm_rounds": [{"round": 1, **round_data}],
    }
    trace.write_text(json.dumps(record) + "\n", encoding="utf-8")

    payload = history.load_item_judge_calls(snapshot, 0, trace_paths=[trace])

    assert payload["thinking_summary"]["status"] == status
    row = payload["judge_calls"][0]["llm_rounds"][0]
    assert row["thinking"]["content_status"] == content_status
    assert row["thinking"]["request_mode"] == "unknown"
    if "reasoning_content" not in round_data:
        assert "reasoning_content" not in row
    assert json.loads(trace.read_text(encoding="utf-8")) == record


def test_item_judge_export_supports_chinese_download_filename(monkeypatch):
    snapshot = {
        "task_id": "task-1",
        "mode": "operation",
        "items": [{"id": "众测_001", "query": "打开设置"}],
        "results": [],
    }
    monkeypatch.setattr(server, "get_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)
    monkeypatch.setattr(
        server,
        "load_item_judge_calls",
        lambda _snapshot, _index: {
            "item_id": "众测_001",
            "judge_call_count": 1,
            "judge_calls": [{"model_raw_output": "raw"}],
        },
    )

    response = server.api_export_item("task-1", 0, "judge_calls")

    assert response.status_code == 200
    assert json.loads(response.body)["judge_call_count"] == 1
    disposition = response.headers["content-disposition"]
    assert "filename*=UTF-8''" in disposition
    disposition.encode("latin-1")


def test_xlsx_export_filename_contains_dataset_time_and_short_task_id(monkeypatch):
    created_at = 1_786_002_524.0
    snapshot = {
        "task_id": "91f98ac3d82d",
        "dataset_name": "data/0726_v2/任务类_0726_v2_众测.jsonl",
        "created_at": created_at,
        "mode": "operation",
        "items": [],
        "results": [],
    }
    monkeypatch.setattr(server, "get_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)
    monkeypatch.setattr(server, "build_xlsx", lambda _snapshot, _cfg: b"xlsx")
    monkeypatch.setattr(server, "cfg", lambda: None)

    response = server.api_export("91f98ac3d82d", "xlsx")

    timestamp = datetime.fromtimestamp(created_at).strftime("%Y%m%d_%H%M%S")
    expected = f"任务类_0726_v2_众测_eval_{timestamp}_91f98ac3.xlsx"
    disposition = response.headers["content-disposition"]
    assert f'filename="eval_{timestamp}_91f98ac3.xlsx"' in disposition
    encoded_name = disposition.split("filename*=UTF-8''", 1)[1]
    assert unquote(encoded_name) == expected
    disposition.encode("latin-1")


def test_jsonl_export_keeps_source_fields_and_nests_evaluation(
    tmp_path: Path,
    monkeypatch,
):
    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(history, "PROJECT_ROOT", tmp_path)
    snapshot.update({
        "session_name": "session-1",
        "status": "running",
        "created_at": 1_786_002_524.0,
        "updated_at": 1_786_002_600.0,
        "options": {
            "judges": ["judge_2"],
            "model": "my_agent",
            "concurrency": 8,
            "eval_timeout_s": 300,
        },
    })
    snapshot["items"][0]["source_data"]["人工标签"] = "重点复核"

    rows = history.jsonl_export_rows(snapshot)

    assert len(rows) == 3
    completed = rows[0]
    assert completed["id"] == "op_1"
    assert completed["人工标签"] == "重点复核"
    assert completed["dataset_index"] == 1
    assert completed["source_line"] == 3
    assert completed["frames_dir"].endswith("001_op_1")
    assert completed["evaluation"]["status"] == "completed"
    assert completed["evaluation"]["correctness"] == "ok"
    assert completed["evaluation"]["rubric"] == {"操作完成度": 5, "步骤正确性": 4}
    assert completed["evaluation"]["rubric_reasons"]["操作完成度"] == "已打开设置"
    assert "query" not in completed["evaluation"]
    assert "item_id" not in completed["evaluation"]
    assert "评估状态" not in completed["evaluation"]
    assert "used_search" not in completed["evaluation"]
    assert completed["eval_run"]["task_id"] == "task-1"
    assert completed["eval_run"]["judges"] == ["judge_2"]

    failed = rows[1]
    assert failed["evaluation"]["status"] == "failed"
    assert failed["evaluation"]["error"] == "provider failed"
    assert failed["evaluation"]["correctness"] is None

    pending = rows[2]
    assert pending["evaluation"]["status"] == "pending"
    assert pending["evaluation"]["issue_types"] == []
    assert pending["evaluation"]["rubric"] == {}

    encoded = history.rows_to_jsonl(rows)
    assert len(encoded.splitlines()) == 3
    assert json.loads(encoded.splitlines()[0])["人工标签"] == "重点复核"


def test_jsonl_export_recovers_sequence_from_legacy_item_id(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    snapshot["items"][0]["id"] = "rom6.1_录屏_simple_001"
    snapshot["items"][0]["source_data"]["id"] = "rom6.1_录屏_simple_001"
    snapshot["results"][0]["item_id"] = "rom6.1_录屏_simple_001"

    rows = history.jsonl_export_rows(snapshot)

    assert rows[0]["序号"] == "simple_001"


def test_jsonl_export_rejects_source_field_name_conflicts(tmp_path: Path):
    snapshot = _snapshot(tmp_path)
    snapshot["items"][0]["source_data"]["evaluation"] = {"人工标签": "nok"}

    with pytest.raises(ValueError, match="保留字段.*evaluation"):
        history.jsonl_export_rows(snapshot)


def test_jsonl_export_api_uses_dataset_filename(monkeypatch):
    created_at = 1_786_002_524.0
    snapshot = {
        "task_id": "91f98ac3d82d",
        "dataset_name": "任务类_0726_v2_众测.jsonl",
        "created_at": created_at,
        "mode": "operation",
        "status": "done",
        "items": [{"id": "q1", "query": "打开设置"}],
        "results": [{"index": 0, "item_id": "q1", "correctness": "ok"}],
    }
    monkeypatch.setattr(server, "get_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)

    response = server.api_export("91f98ac3d82d", "jsonl")

    timestamp = datetime.fromtimestamp(created_at).strftime("%Y%m%d_%H%M%S")
    disposition = response.headers["content-disposition"]
    assert f'filename="eval_{timestamp}_91f98ac3.jsonl"' in disposition
    encoded_name = disposition.split("filename*=UTF-8''", 1)[1]
    assert unquote(encoded_name) == (
        f"任务类_0726_v2_众测_eval_{timestamp}_91f98ac3.jsonl"
    )


def test_export_rejects_unknown_format_instead_of_returning_csv(monkeypatch):
    snapshot = {
        "task_id": "task-1",
        "mode": "operation",
        "items": [],
        "results": [],
    }
    monkeypatch.setattr(server, "get_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)

    with pytest.raises(server.HTTPException) as exc_info:
        server.api_export("task-1", "json-lines")

    assert exc_info.value.status_code == 400
    assert "json-lines" in str(exc_info.value.detail)
