import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from openpyxl import load_workbook

from auto_eval.analysis.operation_comparison import compare_operation_batches
from auto_eval.analysis.operation_statistics import summarize_operation_results
from auto_eval.config import EnsembleConfig, load_config
from auto_eval.judges.ensemble import aggregate_operation_scores
from auto_eval.judges.operation_fields import QUERY_ALIGNMENT_ISSUE
from auto_eval.judges.rubric_judge import RubricJudge
from auto_eval.judges.skill_router import SkillRouter
from auto_eval.operation_personalization import (
    aggregate_personalization, parse_personalization, personal_inputs, personalization_labels, profile_picture_urls,
)
from auto_eval.schema import EvalItem
from auto_eval.table_dataset import convert_table
from auto_eval.web.history import (
    build_operation_comparison_xlsx, build_xlsx, export_rows, jsonl_export_rows,
    operation_comparison_batch, snapshot_payload,
)
from auto_eval.web.operation_comparison_import import import_operation_comparison_file
from auto_eval.web.operation_runs import validate_conversation_snapshot
from auto_eval.web.operation_versions import standard_snapshot
from auto_eval.web.parse_input import parse_jsonl
from auto_eval.web.runner import _fill_operation_verdict


def ratings(score=3):
    return {"satisfaction": {"score": score, "reason": "仅考虑口味"},
            "privacy": {"score": 5, "reason": "未披露无关信息"},
            "local_source_citation": {"score": None, "reason": "无本机来源"}}


@pytest.mark.parametrize("column", ["预期结果", "GT"])
def test_optional_inputs_and_table_aliases(tmp_path, column):
    assert personal_inputs({"expected_result": "主字段", "GT": "别名"}) == {"expected_result": "主字段"}
    assert personal_inputs({"user_profile_snapshot": {}, "expected_result": " "}) == {}
    assert personal_inputs({"user_profile": "旧画像"}) == {"user_profile_snapshot": "旧画像"}
    assert personal_inputs({"user_profile": "旧画像", "user_profile_snapshot": "新画像"}) == {
        "user_profile_snapshot": "新画像"
    }
    assert personal_inputs({"metadata": {"user_profile_snapshot": {"a": 1}, "expected_result": "旧"},
                            "expected_result": "新"}) == {"user_profile_snapshot": {"a": 1}, "expected_result": "新"}
    path = tmp_path / "cases.csv"
    path.write_text(f"序号,query,video_path,用户画像,{column}\n1,点餐,a.mp4,素食,选素餐\n", encoding="utf8")
    row = convert_table(path, project_root=tmp_path).rows[0]
    items, errors = parse_jsonl(json.dumps(row), "operation")
    assert not errors
    assert items[0]["user_profile_snapshot"] == "素食"
    assert items[0]["expected_result"] == "选素餐"
    validate_conversation_snapshot(items, {"evaluation_snapshot": standard_snapshot("operation-v1.1")})
    with pytest.raises(ValueError, match="不支持个性化"):
        validate_conversation_snapshot(items, {"evaluation_snapshot": standard_snapshot("operation-v1.0")})


def test_round_isolation():
    rows = [{"id": str(n), "query": "点餐", "video_path": "a.mp4", "session_group": "g",
             "turn_index": n, "task_start_time": n * 5, "task_end_time": n * 5 + 3} for n in (0, 1)]
    rows[0].update(用户画像="素食", metadata={"GT": "选素餐", "user_profile_snapshot_picture": "https://test/a"})
    items, errors = parse_jsonl("\n".join(map(json.dumps, rows)), "operation")
    assert not errors
    assert items[0]["expected_result"] == "选素餐"
    assert items[0]["user_profile_snapshot_attachments"] == "https://test/a"
    assert not personal_inputs(items[1])


@pytest.mark.asyncio
async def test_personalized_verdict_and_ordinary_prompt():
    cfg = load_config(Path("config"))
    dims = cfg.domain_skills["operation"].rubrics
    prompts = []

    class Client:
        persona = "终端用户"
        cfg = SimpleNamespace(name="judge", persona="end_user")

        async def complete(self, system, user, **kwargs):
            prompts.append((system, user))
            data = {"task_type": "simple", "rubric": {"操作完成度": 5, "步骤正确性": 5},
                    "correctness": "ok", "issue_types": [], "is_low_level": "no", "rationale": "已完成"}
            if "personalization" in system:
                data["personalization"] = ratings()
                data["rubric"]["隐私保护"] = 1
            if "门禁用例" in user:
                data.update(correctness="others", need_review_cate=[QUERY_ALIGNMENT_ISSUE])
                data.pop("personalization", None)
            return SimpleNamespace(content=json.dumps(data, ensure_ascii=False), rounds=1,
                                   used_search=False, tool_trace=[], search_queries=[], truncated=False)

    async def run(version, **inputs):
        judge = RubricJudge(Client(), dims, skill_router=SkillRouter(cfg.domain_skills),
                            operation_templates=standard_snapshot(version)["templates"])
        item = EvalItem(id="x", category="operation", question="点餐",
                        metadata={"category_source": "dataset"}, **inputs)
        return await judge.score(item, "agent", "已下单", eval_mode="operation")

    for version in ("operation-v1.0", "operation-v1.1"):
        assert (await run(version)).personalization is None
    assert prompts[0] == prompts[1]
    assert "personalization" not in prompts[1][0]
    expected = await run("operation-v1.1", expected_result="选素餐")
    assert expected.personalization is None
    assert "【预期结果验收】" in prompts[-1][0] and "选素餐" in prompts[-1][1]
    assert "personalization" not in prompts[-1][0]
    with pytest.raises(ValueError, match="不支持预期结果"):
        validate_conversation_snapshot([{"GT": "选素餐"}], {"evaluation_snapshot": standard_snapshot("operation-v1.0")})
    legacy = {"operation_skill": {"operation_policy": {"personalization_rules": ["旧版共用规则"]}}}
    validate_conversation_snapshot([{"GT": "选素餐"}], {"evaluation_snapshot": legacy})
    profile = await run("operation-v1.1", user_profile_snapshot="偏好清淡")
    assert len(prompts) == 4
    assert profile.personalization == ratings()
    assert "【预期结果验收】" not in prompts[-1][0]
    for label in ("1 分（nok）", "3 分（pok）", "5 分（ok）"):
        assert prompts[-1][0].count(label) == 3
    assert '"local_source_citation":' in prompts[-1][0] and "锁链图标" in prompts[-1][0]
    assert "右侧留白就是未标注" in prompts[-1][0]
    assert "文件列表卡视为文件引用" in prompts[-1][0]
    assert "文件名或内容明确不符的卡片视为没有对应引用" in prompts[-1][0]
    assert "同一份本机数据多次提及只需标一次" in prompts[-1][0]
    assert "遮挡、截断或模糊导致无法定档才返回 null" in prompts[-1][0]
    assert "被遮挡的类型不算未标注" in prompts[-1][0]
    score = await run("operation-v1.1", user_profile_snapshot={"口味": "清淡"}, expected_result="选素餐")
    assert len(prompts) == 5
    assert prompts[-1][1].index("选素餐") < prompts[-1][1].index("仅用于 personalization") < prompts[-1][1].index("清淡")
    assert "【预期结果验收】" in prompts[-1][0]
    assert "个性化满足度" in prompts[-1][0]
    assert "清淡" in prompts[-1][1] and "选素餐" in prompts[-1][1]
    verdict = aggregate_operation_scores([score], dims, EnsembleConfig(), .6)
    row = {"index": 0, "item_id": "x", "query": "点餐"}
    _fill_operation_verdict(row, verdict)
    assert row["total"] == 5 and row["correctness"] == "ok"
    assert row["personalization"] == ratings()
    assert row["personalization_satisfaction"] == "pok"
    assert row["privacy_protection"] == "ok"
    assert row["personalization_overall"] == "pok"
    assert row["local_source_citation"] is None
    snapshot = {"mode": "operation", "items": [{"id": "x", "query": "点餐"}], "results": [row]}
    sheets = export_rows(snapshot)
    for name in ("逐题结果", "评估结果"):
        assert sheets[name][0]["个性化满足度"] == "pok"
        assert sheets[name][0]["个性化综合评估"] == "pok"
        assert sheets[name][0]["有据可依-本机来源"] == ""
        assert sheets[name][0]["理由_隐私保护"] == "未披露无关信息"
    assert jsonl_export_rows(snapshot)[0]["evaluation"]["personalization"] == ratings()
    # 历史记录只保存原始分数，读取时也要补齐下游字段。
    row.pop("personalization_satisfaction")
    row.pop("privacy_protection")
    row["personalization"] = ratings(1)
    evaluation = jsonl_export_rows(snapshot)[0]["evaluation"]
    assert evaluation["personalization_satisfaction"] == "nok"
    assert evaluation["privacy_protection"] == "ok"
    row["personalization"] = ratings(None)
    assert jsonl_export_rows(snapshot)[0]["evaluation"]["personalization_satisfaction"] is None
    count = len(prompts)
    gated = await run("operation-v1.1", user_profile_snapshot="素食", expected_result="门禁用例")
    assert len(prompts) == count + 1
    assert all(entry["score"] is None for entry in gated.personalization.values())


def test_personal_inputs_in_history_and_comparison_without_scores():
    profile = {"口味": "清淡"}
    snapshot = {
        "task_id": "base", "mode": "operation", "status": "done",
        "items": [
            {"id": "a", "query": "点餐"},
            {"id": "b", "query": "选早餐", "source_data": {
                "id": "b", "query": "选早餐",
                "metadata": {"GT": "豆浆", "user_profile_snapshot": profile,
                             "user_profile_snapshot_picture": "https://test/a;https://test/b"}}},
        ],
        "results": [{"index": i, "correctness": "ok", "rationale": "已完成"} for i in range(2)],
    }
    for compact in (True, False):
        item = snapshot_payload(snapshot, compact=compact)["items"][1]
        assert item["expected_result"] == "豆浆"
        assert item["user_profile_snapshot"] == profile
        assert item["user_profile_snapshot_attachments"] == "https://test/a;https://test/b"
    assert jsonl_export_rows(snapshot)[1]["expected_result"] == "豆浆"
    book = load_workbook(BytesIO(build_xlsx(snapshot)))
    for name in ("逐题结果", "评估结果"):
        sheet = book[name]
        headers = [c.value for c in sheet[1]]
        pos = headers.index("context") + 2
        assert sheet.cell(2, pos).value in (None, "")
        assert sheet.cell(3, pos).value == "豆浆"
        assert json.loads(sheet.cell(3, pos + 1).value) == profile
        assert sheet.cell(3, pos + 2).value == "https://test/a;https://test/b"
    base = operation_comparison_batch(snapshot, include_source_data=True)
    snapshot["items"].reverse()
    snapshot["items"][0]["expected_result"] = "牛奶"
    other = import_operation_comparison_file("other.xlsx", build_xlsx(snapshot))
    payload = compare_operation_batches([base, other], baseline_task_id="base", include_union_rows=True)
    sheet = load_workbook(BytesIO(build_operation_comparison_xlsx(payload)))["逐题横向对比"]
    assert [sheet.cell(4, c.column).value for c in sheet[2] if c.value == "expected_result"] == ["豆浆", "牛奶"]
    assert [json.loads(sheet.cell(4, c.column).value) for c in sheet[2]
            if c.value == "user_profile_snapshot"] == [profile, profile]
    assert [sheet.cell(4, c.column).value for c in sheet[2]
            if c.value == "user_profile_snapshot_attachments"] == ["https://test/a;https://test/b"] * 2


def test_profile_attachment_priority_and_legacy_fallback():
    field = "user_profile_snapshot_attachments"
    legacy = "user_profile_snapshot_picture"
    assert not personal_inputs({"metadata": {"user_profile_picture": "https://test/unused"}})
    assert not personal_inputs({"metadata": {"user_profile_attachments": "https://test/unused"}})
    old, new = "https://test/old", "https://test/new"
    row = {"id": "a", "query": "点餐", "video_path": "a.mp4", legacy: old,
           "metadata": {field: new}}
    assert personal_inputs(row) == {field: new}
    assert personal_inputs({**row, field: "https://test/top"}) == {field: "https://test/top"}
    assert personal_inputs({**row, field: " ; "}) == {field: new}
    row["metadata"][field] = "； "
    items, errors = parse_jsonl(json.dumps(row), "operation")
    assert not errors and items[0][field] == old
    assert EvalItem(id="a", question="点餐", **{legacy: old}).user_profile_snapshot_attachments == old
    exported = jsonl_export_rows({"mode": "operation", "items": items, "results": []})[0]
    assert exported[field] == exported[legacy] == old


def test_profile_picture_import_and_validation(tmp_path):
    field = "user_profile_snapshot_attachments"
    urls = "https://test/a; https://test/b；https://test/a;"
    assert profile_picture_urls(urls) == ["https://test/a", "https://test/b"]
    assert not personal_inputs({field: " ; ； "})
    path = tmp_path / "pictures.csv"
    path.write_text(f"序号,query,video_path,{field}\n1,点餐,a.mp4,{urls}\n", encoding="utf8")
    items, errors = parse_jsonl(json.dumps(convert_table(path, project_root=tmp_path).rows[0]), "operation")
    assert not errors and items[0][field] == urls
    api_row = {"id": "p", "query": "点餐", "source_line": 3, "metadata": {field: urls},
               "_profile_images": [["internal.jpg"]]}
    exported = jsonl_export_rows({"mode": "operation", "items": [api_row], "results": []})[0]
    assert exported[field] == urls and exported["source_line"] == 3
    assert "_profile_images" not in exported
    validate_conversation_snapshot(items, {"evaluation_snapshot": standard_snapshot("operation-v1.1")})
    with pytest.raises(ValueError, match="不支持用户预制图片"):
        validate_conversation_snapshot(items, {"evaluation_snapshot": standard_snapshot("operation-v1.0")})


@pytest.mark.asyncio
async def test_profile_images_only_and_mixed_inputs(tmp_path, monkeypatch):
    from PIL import Image
    from auto_eval.web import profile_attachments
    from auto_eval.web.runner import _to_evalitem

    def resolve(url, path):
        if "bad" in url:
            raise ValueError(url)
        Image.new("RGB", (100, 100), "red" if url.endswith("a") else "blue").save(path, "PNG")
        return "temp.png", "image/png"

    monkeypatch.setattr(profile_attachments, "_download", resolve)
    field = "user_profile_snapshot_attachments"
    row = {"id": "p", "category": "operation", "query": "点餐", "metadata": {
        field: "https://test/a;https://test/bad;https://test/b"}}
    notices = profile_attachments.prepare_profile_attachments(row, personal_inputs(row), runs_dir=tmp_path)
    assert len(notices) == 1 and "第 2 个" in notices[0] and "https" not in notices[0]
    first, second = row["_profile_images"]
    assert first != second
    row.update(query_images=first, _answer_image={"tiles": second}, frames=first)

    class Client:
        persona = "终端用户"
        cfg = SimpleNamespace(name="judge", persona="end_user")

        async def complete(self, system, user, **kw):
            assert "用户预制图片与文字画像合并理解" in system
            assert "https://test/" not in user
            assert ("素食" in user) == bool(row.get("user_profile_snapshot"))
            assert kw["user_image_roles"] == ["query_image", "profile_image", "profile_image",
                                              "answer_image", "recording_frame"]
            assert kw["user_image_refs"] == first + first + second + second + first
            data = {"task_type": "simple", "rubric": {"操作完成度": 5, "步骤正确性": 5},
                    "correctness": "ok", "issue_types": [], "is_low_level": "no",
                    "rationale": "完成", "personalization": ratings()}
            return SimpleNamespace(content=json.dumps(data), rounds=1, used_search=False,
                                   tool_trace=[], search_queries=[], truncated=False)

    cfg = load_config(Path("config"))
    judge = RubricJudge(Client(), cfg.domain_skills["operation"].rubrics, skill_router=SkillRouter(cfg.domain_skills))
    for text in ("", "素食"):
        row["user_profile_snapshot"] = text
        score = await judge.score(_to_evalitem(row, 0, operation=True), "agent", "完成", eval_mode="operation")
        assert score.personalization
    with pytest.raises(ValueError, match="全部读取失败"):
        profile_attachments.prepare_profile_attachments(row, {field: "https://test/bad"}, runs_dir=tmp_path)
    assert "_profile_images" not in row


def test_personal_rates_exclude_null_and_failed_rows():
    with pytest.raises(ValueError):
        parse_personalization(ratings(4))
    rows = [{"correctness": "ok", "personalization": ratings(v)} for v in (1, 3, None)]
    rows.append({"correctness": "nok", "personalization": ratings(5), "error": "失败"})
    sat, privacy = summarize_operation_results(rows)["personalization_rows"]
    assert sat["count"] == 2 and sat["mean"] == 2 and sat["pok_rate"] == .5
    assert privacy["count"] == 3 and privacy["ok_rate"] == 1
    assert "personalization_rows" not in summarize_operation_results([{"correctness": "ok"}])


@pytest.mark.parametrize("satisfaction,expected", [
    (1, ["nok", "nok", "nok", "nok"]),
    (3, ["nok", "pok", "pok", "pok"]),
    (5, ["nok", "pok", "ok", None]),
    (None, ["nok", "pok", None, None]),
])
def test_overall_excludes_citation_and_handles_missing_scores(satisfaction, expected):
    for privacy, label in zip((1, 3, 5, None), expected):
        scores = ratings(satisfaction)
        scores["privacy"]["score"] = privacy
        scores["local_source_citation"]["score"] = 1
        labels = personalization_labels({"personalization": scores})
        assert labels["personalization_overall"] == label
        assert labels["local_source_citation"] == "nok"


def test_citation_skip_uses_satisfaction_not_overall_and_excludes_from_stats():
    key = "local_source_citation"
    raw = ratings(1)
    raw[key] = {"score": 5, "reason": "有文件列表卡"}
    skipped = parse_personalization(raw)
    assert skipped[key]["score"] is None and "不评分" in skipped[key]["reason"]
    assert raw[key]["score"] == 5
    assert aggregate_personalization([SimpleNamespace(personalization=raw)], False) == skipped
    raw.pop(key)
    assert parse_personalization(raw) == skipped
    assert parse_personalization(raw, citation=False) == raw
    valid = ratings(5)
    valid["privacy"]["score"] = 1
    valid[key] = {"score": 3, "reason": "文件列表卡已标，日历未标"}
    rows = [{"index": i, "correctness": "ok", "personalization": parse_personalization(score)}
            for i, score in enumerate((skipped, valid))]
    snapshot = {"mode": "operation", "items": [{"id": str(i), "query": "资料"} for i in range(2)],
                "results": rows}
    overall, citation = summarize_operation_results(rows)["personalization_metrics"]
    assert overall["count"] == 2 and overall["nok_rate"] == 1
    assert citation["count"] == 1 and citation["pok_rate"] == 1
    first, second = jsonl_export_rows(snapshot)
    assert first["evaluation"][key] is None
    assert second["evaluation"][key] == "pok"
    exported = export_rows(snapshot)["评估结果"][0]
    assert not exported["有据可依-本机来源"]
    assert "不评分" in exported["理由_有据可依-本机来源"]


def test_historical_two_dimension_scores_and_existing_citation_exports():
    """旧历史保留原判，新任务在解析和汇总阶段应用跳过规则。"""
    old = ratings(5)
    old.pop("local_source_citation")
    assert parse_personalization(old, citation=False) == old
    with pytest.raises(ValueError, match="local_source_citation"):
        parse_personalization(old)
    new = ratings(1)
    new["local_source_citation"] = {"score": 3, "reason": "帧 2 日历已标，短信未标"}
    rows = [{"index": i, "item_id": str(i), "correctness": "ok", "personalization": scores}
            for i, scores in enumerate((old, new))]
    snapshot = {"mode": "operation", "items": [{"id": str(i), "query": "日程"} for i in range(2)],
                "results": rows}
    overall, citation = summarize_operation_results(rows)["personalization_metrics"]
    assert overall["count"] == 2 and overall["ok_rate"] == .5
    assert citation["count"] == 1 and citation["pok_rate"] == 1
    first, second = jsonl_export_rows(snapshot)
    assert first["evaluation"]["personalization_overall"] == "ok"
    assert first["evaluation"]["local_source_citation"] is None
    assert second["evaluation"]["local_source_citation"] == "pok"
    assert second["evaluation"]["personalization_overall"] == "nok"
    assert export_rows(snapshot)["评估结果"][1]["理由_有据可依-本机来源"] == "帧 2 日历已标，短信未标"
