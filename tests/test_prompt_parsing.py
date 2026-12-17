import json

import pytest

from auto_eval.judges.prompts import parse_json_loose, parse_operation_group_json_loose


@pytest.mark.parametrize("decision", [
    {"correctness": "right", "rubric": {"准确性": 5}},
    {"winner": "A", "rationale": "引用 <analysis>原文</analysis> 标签"},
    {"cards": [{"title": "示例"}]},
])
def test_only_final_json_is_read_after_analysis(decision):
    text = (
        '<analysis>引用 {"cardId":"lbs_map_card_…</analysis>\n'
        '<analysis>示例 {"correctness":"nok"}</analysis>\n'
        '```json\n' + json.dumps(decision, ensure_ascii=False) + '\n```'
    )
    assert parse_json_loose(text) == decision


@pytest.mark.parametrize("closing", ["", "</analysis>"])
def test_group_fallback_cannot_read_example_in_analysis(closing):
    example = '{"results":[{"group_id":"A","correctness":"nok"}]}'
    text = "<analysis>示例：" + example + closing
    assert parse_operation_group_json_loose(text) is None
    assert parse_json_loose(text) is None


def test_only_operation_can_close_a_missing_tail():
    text = '{"correctness":"nok","issue_types":["示例"'
    assert parse_json_loose(text) is None
    assert parse_json_loose(text, operation=True) == {"correctness": "nok", "issue_types": ["示例"]}
    group = '{"results":[{"group_id":"B","correctness":"ok"}'
    assert parse_operation_group_json_loose(group) == {"results": [{"group_id": "B", "correctness": "ok"}]}


def test_parse_json_loose_repairs_unescaped_quotes_in_string_value():
    text = (
        '<analysis>判断正确</analysis>\n'
        '{"rubric":{"准确性":5},"total":5,"correctness":"right",'
        '"error_type":null,"rationale":"下一句"唯见长江天际流"完全正确"}'
    )
    parsed = parse_json_loose(text)
    assert parsed is not None
    assert parsed["correctness"] == "right"
    assert parsed["rationale"] == '下一句"唯见长江天际流"完全正确'


def test_parse_json_loose_removes_trailing_comma():
    parsed = parse_json_loose(
        '{"rubric":{"准确性":5,},"total":5,"correctness":"right",}'
    )
    assert parsed is not None
    assert parsed["correctness"] == "right"
