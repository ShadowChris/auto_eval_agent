"""Normalization and interaction context for Web text QA."""

import json
from datetime import datetime

import pytest
from fastapi import HTTPException

from auto_eval.config import AppConfig, EvalOptions, JudgeConfig, RubricDim
from auto_eval.judges.base import JudgeReply
from auto_eval.web import history, runner, server, tasks
from auto_eval.web.parse_input import normalize_single_item, parse_jsonl


def test_jsonl_accepts_exported_answer_time_and_location():
    raw = {
        "query": "明天会下雨吗？",
        "answer": " ",
        "回复内容": "明天有阵雨。",
        "开始时间节点": "2026-12-01T19:00:00+08:00",
        "位置信息": "上海",
    }
    items, errors = parse_jsonl(json.dumps(raw), "single")
    assert not errors
    assert items == [{
        "query": raw["query"],
        "answer": "明天有阵雨。",
        "context": "交互发生时间：2026-12-01 19:00:00+08:00；交互发生位置：上海",
        "source_data": raw,
    }]
    assert normalize_single_item(items[0]) == items[0]


def test_existing_dev_yang_context_and_explicit_answer_have_priority():
    raw = {
        "query": "q", "answer": "  文本回答", "回复内容": "旧回复", "answer_text": "视觉答复",
        "context": "这个数据的产生时间：2026-12-01 19:00:00；用户所在位置信息：上海",
        "开始时间节点": "2025-01-01T00:00:00Z", "位置信息": "北京",
    }
    item = normalize_single_item(raw)
    assert item["context"] == raw["context"]
    assert item["answer"] == "  文本回答"
    assert normalize_single_item({"query": "q", "answer_text": "视觉答复"})["answer"] == "视觉答复"
    items, errors = parse_jsonl(json.dumps({"query": "q", "回复内容": " "}), "single")
    assert items == []
    assert "第 1 行" in errors[0] and "缺少 answer" in errors[0]


@pytest.mark.parametrize("value", [
    None, "", "19:00", 12.5, "12.5", "2026-02-31 12:00:00", "2026-12-01T19:00:00+08:99",
])
def test_missing_or_invalid_interaction_time_is_not_inferred(value):
    raw = {"query": "q", "answer": "a", "开始时间节点": value, "开始时间": 2.5}
    assert "context" not in normalize_single_item(raw)
    assert normalize_single_item({**raw, "定位信息": "广州"})["context"] == "交互发生位置：广州"


@pytest.mark.parametrize(("value", "expected"), [
    ("2026/12/01 19:00", "2026-12-01 19:00"),
    ("2026-12-01T11:00:00.1Z", "2026-12-01 11:00:00.100000+00:00"),
    ("2026-12-01T19:00:00+0800", "2026-12-01 19:00:00+08:00"),
])
def test_interaction_time_fills_only_the_missing_context_part(value, expected):
    raw = {"query": "q", "answer": "a", "开始时间节点": value, "context": "地点：上海", "位置信息": "北京"}
    assert normalize_single_item(raw)["context"] == f"地点：上海；交互发生时间：{expected}"


@pytest.mark.asyncio
async def test_eval_api_uses_the_same_normalization_as_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "cfg", lambda: AppConfig(models=[], judges=[], rubrics=[]))
    monkeypatch.setattr(server, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(tasks, "TASKS", {})
    captured = []

    async def capture_run(task, cfg):
        captured.extend(task.items)

    monkeypatch.setattr(server, "run_eval", capture_run)
    raw = {"query": "q", "回复内容": "a", "开始时间节点": "2026-12-01T11:00:00Z", "位置信息": "上海"}
    preview, errors = parse_jsonl(json.dumps(raw), "single")
    assert not errors
    response = await server.api_eval(server.EvalReq(mode="single", items=[raw, preview[0]]))
    await tasks.TASKS[response["task_id"]].execution
    assert len(captured) == 2
    for item in captured:
        assert {key: item[key] for key in preview[0]} == preview[0]

    with pytest.raises(HTTPException, match="第 1 题.*缺少 answer") as rejected:
        await server.api_eval(server.EvalReq(mode="single", items=[{"query": "q"}]))
    assert rejected.value.status_code == 422


@pytest.mark.asyncio
async def test_qa_judges_and_arbitrator_omit_the_evaluation_time(tmp_path, monkeypatch):
    user_prompts = []

    class CaptureJudge:
        def __init__(self, cfg, *args, **kwargs):
            self.cfg = cfg
            self.persona = "test"
            self.model = cfg.name

        async def complete(self, system, user, **kwargs):
            user_prompts.append(user)
            return JudgeReply(content=json.dumps({
                "rubric": {"准确性": 5},
                "total": 5,
                "correctness": "right" if self.cfg.name == "judge1" else "wrong",
                "rationale": "用于验证背景",
            }))

    monkeypatch.setattr(runner, "JudgeClient", CaptureJudge)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(history, "HISTORY_DIR", tmp_path / "history")
    cfg = AppConfig(
        models=[], judges=[JudgeConfig(name="judge1"), JudgeConfig(name="judge2")],
        rubrics=[RubricDim(name="准确性", description="准确")],
        eval_options=EvalOptions(enable_classify=False),
    )
    task = tasks.Task(
        id="no-eval-time", mode="single",
        items=[
            normalize_single_item({"query": "没有交互时间", "answer": "a"}),
            normalize_single_item({
                "query": "有明确交互时间", "answer": "a", "开始时间节点": "2026-12-01T19:00:00+08:00",
            }),
        ],
        options={"judges": ["judge1", "judge2"], "evaluation_timestamp": datetime(2031, 7, 1).timestamp()},
    )
    await runner.run_eval(task, cfg)
    assert task.status == "done", task.results
    assert all(row["arbitrated"] for row in task.results)
    missing_time = [prompt for prompt in user_prompts if "没有交互时间" in prompt]
    provided_time = [prompt for prompt in user_prompts if "有明确交互时间" in prompt]
    assert len(missing_time) == len(provided_time) == 3
    assert all("可信背景条件" not in prompt for prompt in missing_time)
    assert all("2031" not in prompt for prompt in user_prompts)
    assert all("交互发生时间：2026-12-01 19:00:00+08:00" in prompt for prompt in provided_time)
