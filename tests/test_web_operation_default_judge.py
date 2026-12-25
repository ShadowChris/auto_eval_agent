import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_web_groups_operation_features_separately_from_qa_and_fact_check() -> None:
    app_js = (PROJECT_ROOT / "src/auto_eval/web/static/app.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "src/auto_eval/web/static/index.html").read_text(encoding="utf-8")

    operation_pages = re.search(
        r"const operationPages = \[(.*?)\n    \];",
        app_js,
        flags=re.DOTALL,
    )
    assert operation_pages is not None
    assert re.findall(r'key: "([^"]+)"', operation_pages.group(1)) == [
        "evaluation", "comparison", "operation-versions", "knowledge",
    ]
    assert """@click="openEvaluationPage('operation')">任务类""" in index_html
    assert """@click="openEvaluationPage('single')">垂域问答类""" in index_html
    assert """@click="openEvaluationPage('fact_check')">事实性校验""" in index_html
    assert """v-show="workspacePage!=='single' && workspacePage!=='fact_check'" class="operation-tabs""" in index_html
    assert "v-if=\"workspacePage==='evaluation'\" class=\"history-comparison-toolbar\"" in index_html
    assert "if (scrollToResults) workspacePage.value = evaluationPageForMode(mode.value);" in app_js
    assert 'const workspacePage = ref("evaluation");' in app_js
    assert 'const mode = ref("operation");' in app_js
    # 模式标签也用于历史记录。
    assert 'single: "垂域问答类"' in app_js
    assert 'fact_check: "事实性校验"' in app_js
    assert 'rich_content: "垂域视觉评测"' in app_js


def test_single_and_operation_default_to_end_user_judge() -> None:
    app_js = (PROJECT_ROOT / "src/auto_eval/web/static/app.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "src/auto_eval/web/static/index.html").read_text(encoding="utf-8")

    assert '["single", "fact_check", "operation", "operation_multi_group", "rich_content"].includes(targetMode)' in app_js
    assert 'String(judge.display || "").trim() === "终端用户"' in app_js
    assert 'judge.persona === "end_user"' in app_js
    assert 'if (!["operation", "operation_multi_group", "fact_check"].includes(mode.value)) return judges.value;' in app_js
    assert 'judges: ["operation", "operation_multi_group"].includes(mode.value)' in app_js
    assert 'v-for="j in visibleJudges"' in index_html
    assert """:disabled="['operation','operation_multi_group','fact_check'].includes(mode)""" in index_html
    assert "selectedJudges.value = defaultJudgeSelection(k)" in app_js
    assert "selectedJudges.value = defaultJudgeSelection(mode.value)" in app_js
    assert "const defaultJudgeBaseUrl = computed" in app_js
    assert "const defaultJudgeModel = computed" in app_js
    assert '默认接口：{{ defaultJudgeBaseUrl' in index_html
    assert '默认模型：{{ defaultJudgeModel' in index_html
    assert ':title="defaultJudgeBaseUrl"' not in index_html
    assert 'v-if="!selectedProviderId" class="row provider-default-row"' in index_html


def test_operation_results_show_issue_types_and_low_level_fields() -> None:
    app_js = (PROJECT_ROOT / "src/auto_eval/web/static/app.js").read_text(encoding="utf-8")
    index_html = (PROJECT_ROOT / "src/auto_eval/web/static/index.html").read_text(encoding="utf-8")
    style_css = (PROJECT_ROOT / "src/auto_eval/web/static/style.css").read_text(encoding="utf-8")

    assert '{ key: "issue_types", label: "问题类型" }' in app_js
    assert '{ key: "is_low_level", label: "是否低级" }' in app_js
    assert 'const routeCols = results.value.some' in app_js
    assert '...routeCols' in app_js
    assert 'v-if="(multiGroupResult(result,group.group_id).execution_routes || []).length"' in index_html
    assert 'join("；")' in app_js
    assert 'if (c.key === "is_low_level") return v === "yes" ? "是" : "否";' in app_js
    assert 'ok: "✓ 完成"' in app_js
    assert 'no_support: "? 需复核（不计效果）"' in app_js
    assert '{ key: "need_review_cate", label: "需复核类别" }' in app_js
    assert "function resultWarnings(result)" in app_js
    assert 'v-if="resultWarnings(r).length" class="result-warning-detail"' in index_html
    assert "warning.includes('预制图片')) ? '图片警告' : '抽帧警告'" in index_html
    assert "tr.result-warning-detail td" in style_css
