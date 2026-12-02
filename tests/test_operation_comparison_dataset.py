from __future__ import annotations

import json
from io import BytesIO

import pandas as pd
import pytest
from openpyxl import load_workbook

from auto_eval.analysis.operation_comparison import compare_operation_batches
from auto_eval.analysis.operation_report import build_comparison_report
from auto_eval.web.history import build_operation_comparison_xlsx, operation_comparison_batch
from auto_eval.web.operation_comparison_import import (
    import_operation_comparison_file,
    validate_uploaded_comparison_source,
)


def _snapshot(task_id: str, records: list[dict]) -> dict:
    return {
        "task_id": task_id, "dataset_name": f"{task_id}.jsonl", "mode": "operation",
        "status": "done", "options": {},
        "items": [
            {"id": record["id"], "query": record["query"], "source_data": dict(record)}
            for record in records
        ],
        "results": [
            {"index": index, "correctness": "ok", "rationale": "完成"}
            for index in range(len(records))
        ],
    }


def _batches(*snapshots: dict) -> list[dict]:
    return [operation_comparison_batch(snapshot, include_source_data=True) for snapshot in snapshots]


def _sheet_rows(sheet) -> list[dict]:
    headers = [cell.value for cell in sheet[2]]
    return [dict(zip(headers, values)) for values in sheet.iter_rows(min_row=3, values_only=True)]


def test_group_datasets_keep_original_order_and_index_matches_horizontal_rows() -> None:
    control = _snapshot("control", [
        {"id": "b", "query": "关闭定位", "context": "实验室", "业务标签": "设备设置",
         "metadata": {"id": "business-b", "priority": 0},
         "对比序号": "原始序号", "对比序号_1": "原始标签"},
        {"id": "a", "query": "打开蓝牙", "custom_value": False},
    ])
    experiment = _snapshot("experiment", [
        {"id": "a", "query": "打开蓝牙"},
        {"id": "b", "query": "关闭定位", "context": "实验室", "业务标签": "另一组标签"},
        {"id": "c", "query": "打开相机", "extra_label": "实验组独有题"},
    ])
    payload = compare_operation_batches(
        _batches(control, experiment), baseline_task_id="control", include_union_rows=True,
    )
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)), data_only=True)
    assert workbook.sheetnames[:4] == ["逐题横向对比", "对比行索引", "数据集明细_对照组", "数据集明细_实验组A"]
    results, index = workbook.worksheets[:2]
    assert results.max_row == index.max_row == 5
    assert [results.cell(row, 1).value for row in range(3, 6)] == [1, 2, 3]
    index_rows = _sheet_rows(index)
    assert [row["对比序号"] for row in index_rows] == [1, 2, 3]
    assert [row["id"] for row in index_rows] == ["b", "a", "c"]
    assert [row["对照组_数据集序号"] for row in index_rows] == [1, 2, ""]
    assert [row["实验组A_数据集序号"] for row in index_rows] == [2, 1, 3]
    control_rows = _sheet_rows(workbook["数据集明细_对照组"])
    experiment_rows = _sheet_rows(workbook["数据集明细_实验组A"])
    assert [row["id"] for row in control_rows] == ["b", "a"]
    assert [row["id"] for row in experiment_rows] == ["a", "b", "c"]
    assert [row["对比序号"] for row in control_rows] == [1, 2]
    assert [row["对比序号"] for row in experiment_rows] == [2, 1, 3]
    assert [row["数据集序号"] for row in experiment_rows] == [1, 2, 3]
    assert control_rows[0]["业务标签"] == "设备设置"
    assert experiment_rows[1]["业务标签"] == "另一组标签"
    assert control_rows[0]["metadata.id"] == "business-b"
    assert json.loads(control_rows[0]["metadata"]) == {"id": "business-b", "priority": 0}
    assert control_rows[0]["对比序号_2"] == "原始序号"
    assert control_rows[0]["对比序号_1"] == "原始标签"
    assert control_rows[1]["custom_value"] == "False"
    assert experiment_rows[2]["extra_label"] == "实验组独有题"
    assert "业务标签" not in index_rows[0]
    # 第二个表第 5 行对应第一表第 5 行：对照组整段为空，实验组记录仍在。
    assert results.cell(5, 5).value in (None, "")
    assert payload["all_groups_common_valid_count"] == 2


@pytest.mark.parametrize("duplicate", [False, True])
def test_conflicting_or_duplicate_ids_keep_separate_dataset_rows(duplicate: bool) -> None:
    records = [{"id": "same", "query": "打开蓝牙"}]
    if duplicate:
        records.append({"id": "same", "query": "关闭定位"})
    control = _snapshot("control", records)
    experiment = _snapshot("experiment", [{"id": "same", "query": "关闭定位"}])
    payload = compare_operation_batches(
        _batches(control, experiment), baseline_task_id="control", include_union_rows=True,
    )
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    rows = _sheet_rows(workbook["对比行索引"])
    assert len(rows) == len(records) + 1
    assert len({row["对比序号"] for row in rows}) == len(rows)
    assert all(row["匹配键"] == "same" for row in rows)
    assert workbook["逐题横向对比"].max_row == len(rows) + 2
    control_rows = _sheet_rows(workbook["数据集明细_对照组"])
    experiment_rows = _sheet_rows(workbook["数据集明细_实验组A"])
    assert len(control_rows) == len(records)
    assert len(experiment_rows) == 1
    assert [row["对比序号"] for row in control_rows] == list(range(1, len(records) + 1))
    assert experiment_rows[0]["对比序号"] == len(rows)
    assert payload["all_groups_common_valid_count"] == 0


def test_shared_input_differences_are_visible_without_changing_statistics() -> None:
    control = _snapshot("control", [{
        "id": "a", "query": "识别图片", "context": "地点甲", "attachment_path": "/input/a.png",
        "video_path": "/control.mp4", "private_label": "SOURCE_ONLY",
    }])
    experiment = _snapshot("experiment", [{
        "id": "a", "query": "识别图片", "context": "地点乙", "query_images": ["/input/b.png"],
        "video_path": "/experiment.mp4",
    }])
    batches = _batches(control, experiment)
    payload = compare_operation_batches(batches, baseline_task_id="control", include_union_rows=True)
    assert payload["all_groups_common_valid_count"] == 1
    assert payload["alignment_summary"]["input_mismatch"] == 1
    assert payload["alignment_warnings"][0]["fields"] == ["context", "query_images"]
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    row = _sheet_rows(workbook["数据集明细_对照组"])[0]
    assert row["context"] == "地点甲"
    other = _sheet_rows(workbook["数据集明细_实验组A"])[0]
    assert other["context"] == "地点乙"
    assert row["video_path"] == "/control.mp4"
    assert other["video_path"] == "/experiment.mp4"
    assert _sheet_rows(workbook["对比行索引"])[0]["共享输入差异"] == "实验组A：context、query_images"
    assert "SOURCE_ONLY" not in json.dumps(build_comparison_report(batches, payload))
    compact = [operation_comparison_batch(snapshot) for snapshot in (control, experiment)]
    assert all("source_data" not in batch["rows"][0] for batch in compact)
    assert compare_operation_batches(compact, baseline_task_id="control")["alignment_summary"]["input_mismatch"] == 1


def test_shared_dataset_keeps_failed_and_pending_cases_outside_statistical_scope() -> None:
    records = [
        {"id": "a", "query": "打开蓝牙", "原始标签": "失败题"},
        {"id": "b", "query": "关闭定位", "原始标签": "待评估题"},
    ]
    control = _snapshot("control", records)
    control["results"] = [{"index": 0, "error": "模型超时"}]
    experiment = _snapshot("experiment", records)
    payload = compare_operation_batches(
        _batches(control, experiment), baseline_task_id="control",
        include_union_rows=True, scope="common_decidable",
    )
    assert payload["all_groups_common_valid_count"] == 0
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    assert workbook["逐题横向对比"].max_row == workbook["对比行索引"].max_row == 4
    for name in ("数据集明细_对照组", "数据集明细_实验组A"):
        assert [row["原始标签"] for row in _sheet_rows(workbook[name])] == ["失败题", "待评估题"]


def test_optional_inputs_and_image_aliases_do_not_cause_false_differences() -> None:
    control = _snapshot("control", [{
        "id": "a", "query": "识别图片", "attachment_path": "/input/a.png", "context": "实验室",
    }])
    experiment = _snapshot("experiment", [{
        "id": "a", "query": "识别图片", "query_images": '["/input/a.png"]',
    }])
    payload = compare_operation_batches(_batches(control, experiment), baseline_task_id="control")
    assert payload["alignment_summary"]["input_mismatch"] == 0
    assert payload["alignment_warnings"] == []


def test_all_five_group_details_keep_their_own_fields_and_do_not_change_metrics() -> None:
    snapshots = [
        _snapshot(f"group-{index}", [{
            "id": "same", "query": "打开蓝牙", "video_path": f"/group-{index}.mp4",
            "独有标签": f"tag-{index}", "metadata": {"id": f"business-{index}", "extra": [0, False]},
            "数据集序号": f"原始序号-{index}", "数据集序号_1": "已有后缀",
        }])
        for index in range(5)
    ]
    batches = _batches(*snapshots)
    original = json.dumps(batches, ensure_ascii=False, sort_keys=True)
    compact = compare_operation_batches(batches, baseline_task_id="group-0")
    exported = compare_operation_batches(batches, baseline_task_id="group-0", include_union_rows=True)
    assert {key: value for key, value in exported.items() if key != "union_rows"} == compact
    assert json.dumps(batches, ensure_ascii=False, sort_keys=True) == original
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(exported)))
    labels = ["对照组", "实验组A", "实验组B", "实验组C", "实验组D"]
    for index, label in enumerate(labels):
        row = _sheet_rows(workbook[f"数据集明细_{label}"])[0]
        assert row["对比序号"] == row["数据集序号"] == 1
        assert row["video_path"] == f"/group-{index}.mp4"
        assert row["独有标签"] == f"tag-{index}"
        assert row["metadata.id"] == f"business-{index}"
        assert json.loads(row["metadata"])["extra"] == [0, False]
        assert row["数据集序号_2"] == f"原始序号-{index}"
        assert row["数据集序号_1"] == "已有后缀"
    assert workbook["逐题横向对比"].max_row == workbook["对比行索引"].max_row == 3


def test_identical_duplicate_ids_and_queries_are_not_collapsed_in_group_details() -> None:
    control = _snapshot("control", [
        {"id": "same", "query": "打开蓝牙", "标签": "对照第一条"},
        {"id": "same", "query": "打开蓝牙", "标签": "对照第二条"},
    ])
    experiment = _snapshot("experiment", [
        {"id": "same", "query": "打开蓝牙", "标签": "实验第一条"},
        {"id": "same", "query": "打开蓝牙", "标签": "实验第二条"},
    ])
    payload = compare_operation_batches(_batches(control, experiment), baseline_task_id="control", include_union_rows=True)
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    control_rows = _sheet_rows(workbook["数据集明细_对照组"])
    experiment_rows = _sheet_rows(workbook["数据集明细_实验组A"])
    assert [row["标签"] for row in control_rows] == ["对照第一条", "对照第二条"]
    assert [row["标签"] for row in experiment_rows] == ["实验第一条", "实验第二条"]
    assert [row["对比序号"] for row in control_rows + experiment_rows] == [1, 2, 3, 4]
    assert workbook["对比行索引"].max_row == 6


def test_original_dataset_sequences_keep_gaps_for_excluded_items() -> None:
    control = _snapshot("control", [{"id": key, "query": f"任务{key}"} for key in ("a", "b", "c")])
    control["items"][1]["dataset_status"] = "excluded"
    experiment = _snapshot("experiment", [{"id": key, "query": f"任务{key}"} for key in ("c", "a")])
    payload = compare_operation_batches(_batches(control, experiment), baseline_task_id="control", include_union_rows=True)
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    control_rows = _sheet_rows(workbook["数据集明细_对照组"])
    assert [row["数据集序号"] for row in control_rows] == [1, 3]
    assert [row["id"] for row in control_rows] == ["a", "c"]
    index_rows = _sheet_rows(workbook["对比行索引"])
    assert [row["对照组_数据集序号"] for row in index_rows] == [1, 3]
    assert [row["实验组A_数据集序号"] for row in index_rows] == [2, 1]


def test_empty_group_has_its_own_header_only_detail_sheet() -> None:
    control = _snapshot("control", [])
    experiment = _snapshot("experiment", [{"id": "a", "query": "打开蓝牙"}])
    payload = compare_operation_batches(_batches(control, experiment), baseline_task_id="control", include_union_rows=True)
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    assert workbook["数据集明细_对照组"].max_row == 2
    assert workbook["数据集明细_实验组A"].max_row == 3
    assert _sheet_rows(workbook["对比行索引"])[0]["对照组_数据集序号"] in (None, "")


@pytest.mark.parametrize("format", ["csv", "xlsx", "jsonl"])
def test_uploaded_custom_fields_survive_validation_and_shared_export(format: str) -> None:
    record = {
        "id": "001", "query": "打开蓝牙", "correctness": "ok", "issue_types": "",
        "rationale": "已完成", "任意业务标签": "实验数据", "context": "实验室",
        "task_start_time": 0, "task_end_time": 12.75,
    }
    if format == "jsonl":
        record["metadata"] = {"id": "business-001"}
        content = json.dumps(record).encode()
    elif format == "csv":
        content = pd.DataFrame([record]).to_csv(index=False).encode()
    else:
        output = BytesIO()
        pd.DataFrame([record]).to_excel(output, sheet_name="评估结果", index=False)
        content = output.getvalue()
    uploaded = import_operation_comparison_file(f"input.{format}", content)
    batch = validate_uploaded_comparison_source(uploaded)
    assert batch["rows"][0]["source_data"]["任意业务标签"] == "实验数据"
    assert batch["rows"][0]["source_data"]["id"] == "001"
    expected_start = "0" if format == "csv" else 0
    expected_end = "12.75" if format == "csv" else 12.75
    assert batch["rows"][0]["export"]["task_start_time"] == expected_start
    assert batch["rows"][0]["export"]["task_end_time"] == expected_end
    another = {**batch, "task_id": "other"}
    payload = compare_operation_batches([batch, another], baseline_task_id=batch["task_id"], include_union_rows=True)
    workbook = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))
    row = _sheet_rows(workbook["数据集明细_对照组"])[0]
    assert row["任意业务标签"] == "实验数据"
    detail = workbook["逐题横向对比"]
    headers = [cell.value for cell in detail[2]]
    values = [cell.value for cell in detail[3]]
    assert [values[index] for index, header in enumerate(headers) if header == "task_start_time"] == [expected_start] * 2
    assert [values[index] for index, header in enumerate(headers) if header == "task_end_time"] == [expected_end] * 2
    if format == "jsonl":
        assert row["metadata.id"] == "business-001"


def test_full_excel_recovers_dataset_columns_by_identity_not_row_order() -> None:
    result_records = [
        {"id": item_id, "query": query, "correctness": "ok", "issue_types": "", "rationale": "已完成"}
        for item_id, query in [("a", "打开蓝牙"), ("b", "关闭定位"), ("c", "打开设置")]
    ]
    output = BytesIO()
    with pd.ExcelWriter(output) as writer:
        pd.DataFrame(result_records).to_excel(writer, sheet_name="评估结果", index=False)
        pd.DataFrame([
            {"id": "b", "query": "关闭定位", "原始标签": "B"},
            {"id": "a", "query": "打开蓝牙", "原始标签": "A"},
            {"id": "c", "query": "不同问题", "原始标签": "不能误关联"},
        ]).to_excel(writer, sheet_name="数据集明细", index=False)
    uploaded = import_operation_comparison_file("full.xlsx", output.getvalue())
    assert uploaded["rows"][0]["source_data"]["原始标签"] == "A"
    assert uploaded["rows"][1]["source_data"]["原始标签"] == "B"
    assert "原始标签" not in uploaded["rows"][2]["source_data"]
    assert uploaded["summary"]["valid_count"] == 3
    assert uploaded["warnings"][0]["row"] == 4
