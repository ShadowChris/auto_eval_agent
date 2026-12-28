import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from auto_eval.config import RubricDim, load_config
from auto_eval.judges.rubric_judge import RubricJudge
from auto_eval.judges.skill_router import SkillRouter
from auto_eval.schema import EvalItem
from auto_eval.table_dataset import convert_table
from auto_eval.web import server
from auto_eval.web.answer_images import prepare_answer_image
from auto_eval.web.runner import _to_evalitem
from auto_eval.web.history import export_rows, jsonl_export_rows, rows_to_jsonl
from auto_eval.web.operation_media import prepare_operation_query_images
from auto_eval.web.parse_input import parse_jsonl


def _image(path: Path, color: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30), color).save(path)
    return path


def test_operation_jsonl_accepts_optional_query_images() -> None:
    content = "\n".join([
        json.dumps({
            "id": "with-image",
            "query": "导航到图片中的地址",
            "query_images": ["data/address.png"],
            "video_path": "data/run.mp4",
        }, ensure_ascii=False),
        json.dumps({
            "id": "without-image",
            "query": "打开设置",
            "video_path": "data/settings.mp4",
        }, ensure_ascii=False),
    ])

    items, errors = parse_jsonl(content, "operation")

    assert not errors
    assert items[0]["query_images"] == ["data/address.png"]
    assert items[0]["source_data"]["query_images"] == ["data/address.png"]
    assert "query_images" not in items[1]


@pytest.mark.parametrize(
    "query_images, expected",
    [
        ("data/a.png", "必须是图片路径字符串数组"),
        ([""], "必须是非空图片路径"),
        (["1.png", "2.png", "3.png", "4.png", "5.png"], "最多支持 4 张"),
    ],
)
def test_operation_jsonl_rejects_invalid_query_images(query_images, expected) -> None:
    content = json.dumps({
        "query": "q",
        "query_images": query_images,
        "video_path": "data/run.mp4",
    }, ensure_ascii=False)

    items, errors = parse_jsonl(content, "operation")

    assert items == []
    assert expected in errors[0]


def test_prepare_query_images_resolves_and_validates_local_files(tmp_path: Path) -> None:
    image = _image(tmp_path / "data" / "address.png")

    prepared = prepare_operation_query_images(
        {"query_images": ["data/address.png"]},
        base_dir=tmp_path,
    )

    assert prepared["query_images"] == [str(image)]

    with pytest.raises(ValueError, match="不支持的用户输入图片格式"):
        bad = tmp_path / "data" / "address.txt"
        bad.write_text("not an image", encoding="utf-8")
        prepare_operation_query_images(
            {"query_images": [str(bad)]},
            base_dir=tmp_path,
        )


@pytest.mark.asyncio
async def test_operation_prompt_separates_query_image_from_recording_frames(
    tmp_path: Path,
) -> None:
    query_image = _image(tmp_path / "query.png", "red")
    frame_1 = _image(tmp_path / "kf_001.jpg", "blue")
    frame_2 = _image(tmp_path / "kf_002.jpg", "green")

    class CaptureClient:
        persona = "终端用户"
        cfg = SimpleNamespace(name="judge", persona="end_user")

        def __init__(self):
            self.system = ""
            self.kwargs = {}

        async def complete(self, system, user, **kwargs):
            self.system = system
            self.kwargs = kwargs
            personal = {"personalization": {key: {"score": None, "reason": "不适用"}
                        for key in ("satisfaction", "privacy", "local_source_citation")}}
            return SimpleNamespace(
                content=(
                    '<analysis>图片与录屏结果一致。</analysis>'
                    '{"task_type":"simple","rubric":{"操作完成度":5,'
                    '"步骤正确性":5},"total":5,"correctness":"ok",'
                    '"issue_types":[],"is_low_level":"no","rationale":"已完成"'
                    + ("," + json.dumps(personal)[1:] if "personalization" in system else "}")
                ),
                rounds=1,
                used_search=False,
                tool_trace=[],
                search_queries=[],
                truncated=False,
            )

    client = CaptureClient()
    config = load_config(Path(__file__).resolve().parents[1] / "config")
    judge = RubricJudge(
        client,
        [RubricDim(name="最终态正确", description="是否完成", scale=5)],
        skill_router=SkillRouter(config.domain_skills),
    )

    await judge.score(
        EvalItem(
            id="image-op",
            question="导航到图片中的地址",
            query_images=[str(query_image)],
            category="operation",
            metadata={
                "category_source": "dataset",
                "frames": [str(frame_1), str(frame_2)],
            },
        ),
        model_name="agent",
        answer="已开始导航",
        eval_mode="operation",
    )

    parts = client.kwargs["user_content_parts"]
    text_parts = [part["text"] for part in parts if part["type"] == "text"]
    assert "【原始用户输入图片】" in client.system
    assert "原始用户输入图片 1" in text_parts
    assert "录屏关键帧 1" in text_parts
    assert "录屏关键帧 2" in text_parts
    assert client.kwargs["user_image_roles"] == [
        "query_image",
        "recording_frame",
        "recording_frame",
    ]
    assert client.kwargs["user_image_refs"] == [
        str(query_image),
        str(frame_1),
        str(frame_2),
    ]

    await judge.score(
        EvalItem(
            id="plain-op",
            question="打开设置",
            category="operation",
            metadata={
                "category_source": "dataset",
                "frames": [str(frame_1)],
            },
        ),
        model_name="agent",
        answer="已打开设置",
        eval_mode="operation",
    )

    assert "【原始用户输入图片】" not in client.system
    assert "【Agent 最终回答截图】" not in client.system
    assert "user_content_parts" not in client.kwargs
    assert client.kwargs["user_image_refs"] == [str(frame_1)]

    path = tmp_path / "answer.png"
    Image.new("RGB", (1080, 3100), "white").save(path)
    row = {"id": "x", "query": "导航", "category": "operation", "frames": [str(frame_1)],
           "metadata": {"picture_path": str(path)}, "query_images": [str(query_image)]}
    assert not prepare_answer_image(row, base_dir=tmp_path, runs_dir=tmp_path / "runs")
    tiles = row["_answer_image"]["tiles"]
    assert len(tiles) == 3
    with Image.open(tiles[0]) as first, Image.open(tiles[-1]) as last:
        assert first.size == (1080, 1600) and last.size == (1080, 220)
    await judge.score(_to_evalitem(row, 0, operation=True), "agent", "", eval_mode="operation")
    assert "【Agent 最终回答截图】" not in client.system
    assert client.kwargs["user_image_roles"] == ["query_image", "recording_frame"]
    assert client.kwargs["user_image_refs"] == [str(query_image), str(frame_1)]
    row["user_profile_snapshot"] = "偏好步行"
    prepared = row.pop("_answer_image")
    await judge.score(_to_evalitem(row, 0, operation=True), "agent", "", eval_mode="operation")
    assert "personalization" in client.system
    assert "【Agent 最终回答截图】" not in client.system
    assert "对每个来源优先检查回答截图" not in client.system
    row["_answer_image"] = prepared
    await judge.score(_to_evalitem(row, 0, operation=True), "agent", "", eval_mode="operation")
    assert "对每个来源优先检查回答截图" in client.system
    assert "补充核验后仍无法确认完整用户原话" in client.system
    assert "截图不能替代录屏" in client.system
    assert "录屏遮挡或裁切是缺证而非冲突" in client.system
    assert "录屏已明确冲突时不得覆盖" in client.system
    assert "两处均无完整原话或原话冲突则核验失败" in client.system
    assert client.kwargs["user_image_roles"] == ["query_image", *(["answer_image"] * 3), "recording_frame"]
    assert client.kwargs["user_image_refs"] == [str(query_image), *tiles, str(frame_1)]
    assert "personalization" in client.system


def test_answer_picture_fallback_and_preview(tmp_path, monkeypatch):
    from auto_eval.web import answer_images, query_detail

    original = _image(tmp_path / "answer.webp")
    runs = tmp_path / "runs"
    item = {"picture_obs_url": "https://example.test/a?token=secret", "picture_path": str(original)}
    calls = []

    def resolve(value, **kwargs):
        calls.append(value)
        if value.startswith("https"):
            raise ValueError(value)
        return original

    monkeypatch.setattr(answer_images, "resolve_operation_query_image_path", resolve)
    warnings = prepare_answer_image(item, runs_dir=runs)
    assert calls == [item["picture_obs_url"], str(original)]
    assert "已使用 picture_path" in warnings[0] and "secret" not in warnings[0]
    snapshot = {"task_id": "test", "items": [item]}
    monkeypatch.setattr(server, "RUNS_DIR", runs)
    monkeypatch.setattr(server, "get_live_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)
    monkeypatch.setattr(query_detail, "load_item_judge_calls", lambda *_: {"judge_calls": [
        {"image_refs": item["_answer_image"]["tiles"], "image_roles": ["answer_image"]}]})
    detail = query_detail.query_detail(snapshot, 0)
    assert detail["resources"][0]["answer_source"] == "picture_path"
    assert detail["resources"][0]["frame_count"] == 0
    client = TestClient(server.app)
    assert client.get(detail["calls"][0]["media"][0]["url"]).headers["content-type"] == "image/jpeg"
    url = "/api/eval/test/items/0/export?format=answer_image"
    assert client.get(url).content == original.read_bytes()
    item["_answer_image"]["original"] = str(original)
    assert client.get(url).status_code == 404
    item.pop("picture_path")
    assert "未使用回答长图" in prepare_answer_image(item, runs_dir=runs)[0]
    assert "_answer_image" not in item


def test_answer_picture_per_turn_and_csv(tmp_path):
    from auto_eval.query_images import answer_image_fields

    path = tmp_path / "dataset.csv"
    path.write_text("序号,query,video_path,picture_path,picture_obs_url\n1,点餐,a.mp4,a.png,https://test/a.png\n")
    row = convert_table(path, project_root=tmp_path).rows[0]
    items, errors = parse_jsonl(json.dumps(row), "operation")
    assert not errors
    assert items[0]["picture_path"] == "a.png" and items[0]["picture_obs_url"] == "https://test/a.png"
    rows = [{"id": str(n), "query": "点餐", "video_path": "a.mp4", "session_group": "g",
             "turn_index": n, "task_start_time": n * 5, "task_end_time": n * 5 + 3} for n in (0, 1)]
    rows[0]["metadata"] = {"picture_path": "first.png"}
    items, errors = parse_jsonl("\n".join(map(json.dumps, rows)), "operation")
    assert not errors
    assert items[0]["picture_path"] == "first.png"
    assert not answer_image_fields(items[1])


@pytest.mark.asyncio
async def test_answer_picture_runner_preserves_recording_on_failure(tmp_path, monkeypatch):
    from auto_eval.web import answer_images, profile_attachments, runner
    from auto_eval.web.operation_versions import standard_snapshot

    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setenv("OPERATION_VIDEO_ROOTS", str(tmp_path))
    monkeypatch.setattr(runner, "_persist_task", lambda *a, **kw: True)
    monkeypatch.setattr(runner, "prepare_session_operation_item",
                        lambda item, **kw: {**item, "frames": ["kf.jpg"], "frame_count": 1})
    seen = {}

    async def evaluate(mode, index, row, *args, **kwargs):
        seen[index] = _to_evalitem(row, index, operation=True)
        return {"index": index, "item_id": row["id"], "query": row["query"],
                "correctness": "ok", "rubric": {}, "total": None}

    monkeypatch.setattr(runner, "_eval_one", evaluate)
    image = _image(tmp_path / "answer.png")
    downloads = []
    resolve = answer_images.resolve_operation_query_image_path

    def fake_resolve(value, **kwargs):
        if not value.startswith("https://"):
            return resolve(value, **kwargs)
        downloads.append(value)
        return _image(tmp_path / Path(value).name)

    monkeypatch.setattr(answer_images, "resolve_operation_query_image_path", fake_resolve)
    def download(url, path):
        path.write_bytes(fake_resolve(url).read_bytes())
        return "profile.png", "image/png"

    monkeypatch.setattr(profile_attachments, "_download", download)
    prepared_ids = []
    prepare = runner.prepare_answer_image

    def track_prepare(item, **kwargs):
        prepared_ids.append(item["id"])
        return prepare(item, **kwargs)

    monkeypatch.setattr(runner, "prepare_answer_image", track_prepare)
    rows = [server._normalize_single_operation_item({
        "id": str(n), "query": "打开设置", "video_path": "a.mp4",
        "metadata": {"picture_path": str(path), "user_profile_snapshot": "偏好大字体"}
    }) for n, path in enumerate((image, tmp_path / "missing.png"))]
    rows.extend(server._normalize_single_operation_item({
        "id": str(n), "query": "打开设置", "video_path": "a.mp4", "metadata": extras
    }) for n, extras in enumerate((
        {"picture_path": str(image)},
        {"GT": "进入设置", "picture_path": str(tmp_path / "missing.png")},
        {"picture_obs_url": "https://example.invalid/unused.png"},
        {"user_profile_snapshot": "偏好大字体", "picture_obs_url": "  "},
        {"user_profile_snapshot_attachments": "https://example.invalid/profile.png",
         "picture_obs_url": "https://example.invalid/reply.png"},
    ), 2))
    task = runner.Task(id="answer-image", mode="operation", items=rows, options={
        "concurrency": 1, "evaluation_snapshot": standard_snapshot("operation-v1.1"),
    })
    await runner._run(task, load_config(Path("config")))
    assert sorted(prepared_ids) == ["0", "1", "6"]
    assert downloads == ["https://example.invalid/profile.png", "https://example.invalid/reply.png"]
    assert seen[6].profile_images and seen[6].answer_images
    assert len(seen[0].answer_images) == 1 and not seen[1].answer_images
    assert all(item.metadata["frames"] == ["kf.jpg"] for item in seen.values())
    results = {row["index"]: row for row in task.results}
    assert results[1]["correctness"] == "ok" and "未使用回答长图" in results[1]["input_warnings"][0]
    assert not results[0].get("input_warnings")
    for index in (2, 3, 4, 5):
        assert not seen[index].answer_images
        assert "_answer_image" not in task.items[index]
        assert not results[index].get("input_warnings")


def test_query_image_upload_validates_and_returns_runtime_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), "purple").save(buffer, format="PNG")
    monkeypatch.setattr(server, "BASE_DIR", tmp_path)
    monkeypatch.setattr(server, "RUNS_DIR", tmp_path / "runs")

    with TestClient(server.app) as client:
        response = client.post(
            "/api/upload/query-image",
            files={"file": ("用户图片.png", buffer.getvalue(), "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "用户图片.png"
    assert payload["width"] == 32
    assert payload["height"] == 24
    assert Path(payload["query_image_path"]).is_file()


def test_result_query_image_preview_returns_inline_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _image(tmp_path / "data" / "original.png", "orange")
    image_2 = _image(tmp_path / "data" / "second.png", "blue")
    snapshot = {
        "task_id": "image-preview-task",
        "mode": "operation",
        "items": [{
            "id": "image_001",
            "query": "识别图片",
            "query_images": [str(image), str(image_2)],
        }],
        "results": [],
    }
    monkeypatch.setattr(server, "BASE_DIR", tmp_path)
    monkeypatch.setattr(server, "get_live_task", lambda _: None)
    monkeypatch.setattr(server, "load_snapshot", lambda _: snapshot)

    response = server.api_export_item(
        "image-preview-task",
        0,
        "query_image",
        image_index=0,
    )

    assert Path(response.path) == image
    assert response.media_type == "image/png"
    assert "content-disposition" not in response.headers

    second_response = server.api_export_item(
        "image-preview-task",
        0,
        "query_image",
        image_index=1,
    )
    assert Path(second_response.path) == image_2

    with pytest.raises(server.HTTPException, match="没有对应的原输入图片"):
        server.api_export_item(
            "image-preview-task",
            0,
            "query_image",
            image_index=2,
        )


def test_web_exposes_result_query_image_carousel_and_single_image_upload() -> None:
    root = Path(__file__).resolve().parents[1]
    js = (root / "src/auto_eval/web/static/app.js").read_text(encoding="utf-8")
    html = (root / "src/auto_eval/web/static/index.html").read_text(encoding="utf-8")

    assert 'fetch("/api/upload/query-image"' in js
    assert "item.query_images = [...it.queryImages]" in js
    assert 'itemArtifactUrl(result, "query_image")' in js
    assert "添加用户输入图片（可选，单图）" in html
    image_input = html.split('accept="image/jpeg,image/png,image/webp"', 1)[1].split(">", 1)[0]
    assert "multiple" not in image_input
    assert 'onQueryImage($event, entry.index)' in image_input
    assert "上一张" in html
    assert "下一张" in html
    assert "moveQueryImage(entry.index,-1)" not in html
    assert "moveResultQueryImagePreview(r,-1)" in html
    assert "moveResultQueryImagePreview(r,1)" in html
    assert 'queryImagePreviewUrl(r,resultQueryImagePreviewIndex)' in html
    assert "resultQueryImagePreviewIndex.value = 0" in js
    assert 'class="query-image-preview-dialog"' in html
    assert "openQueryImagePreview($event,r)" in html
    assert "function openQueryImagePreview(event, result)" in js
    assert 'v-if="resultQueryImagePreviewItemIndex===Number(r.index)"' in html
    assert '@close="resultQueryImagePreviewItemIndex=null"' in html
    assert "原输入图片" in html
    assert 'accept="image/jpeg,image/png,image/webp"' in html


def test_table_import_maps_single_query_image_path(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    source = tmp_path / "cases.csv"
    pd.DataFrame([{
        "序号": "simple_001",
        "query": "导航到图片中的地址",
        "query_image_path": "data/images/address.png",
        "video_path": "data/videos/simple_001.mp4",
    }]).to_csv(source, index=False, encoding="utf-8-sig")

    result = convert_table(source, input_prefix="带图任务", project_root=tmp_path)

    assert result.rows[0]["query_images"] == ["data/images/address.png"]
    assert result.rows[0]["query_image_path"] == "data/images/address.png"


def test_table_import_preserves_attachment_path_but_does_not_use_it_as_an_image(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    source = tmp_path / "cases.csv"
    pd.DataFrame([{
        "序号": "simple_002",
        "query": "识别附件里的地址",
        "attachment_path": "data/images/attachment.png",
        "video_path": "data/videos/simple_002.mp4",
    }]).to_csv(source, index=False, encoding="utf-8-sig")

    result = convert_table(source, input_prefix="附件任务", project_root=tmp_path)

    assert "query_images" not in result.rows[0]
    assert result.rows[0]["attachment_path"] == "data/images/attachment.png"


def test_table_image_columns_use_first_nonempty_value_per_row(tmp_path: Path) -> None:
    pd = pytest.importorskip("pandas")
    source = tmp_path / "cases.csv"
    pd.DataFrame([
        {
            "序号": "simple_003",
            "query": "显式图片优先",
            "query_images": '["data/images/explicit.png"]',
            "query_image_path": "data/images/single.png",
            "attachment_path": "data/images/attachment.png",
            "video_path": "data/videos/simple_003.mp4",
        },
        {
            "序号": "simple_004",
            "query": "空列向后回退",
            "query_images": "",
            "query_image_path": "",
            "attachment_path": "data/images/fallback.png",
            "attachment_url_ip": "http://10.0.0.2/fallback.png",
            "video_path": "data/videos/simple_004.mp4",
        },
    ]).to_csv(source, index=False, encoding="utf-8-sig")

    result = convert_table(source, input_prefix="图片优先级", project_root=tmp_path)

    assert result.rows[0]["query_images"] == ["data/images/explicit.png"]
    assert result.rows[1]["query_images"] == ["http://10.0.0.2/fallback.png"]


def test_operation_exports_preserve_query_image_paths() -> None:
    snapshot = {
        "task_id": "image-task",
        "mode": "operation",
        "items": [{
            "id": "simple_001",
            "query": "导航到图片中的地址",
            "query_images": ["data/images/address.png"],
            "video_path": "data/videos/simple_001.mp4",
            "source_data": {
                "id": "simple_001",
                "query": "导航到图片中的地址",
                "query_images": ["data/images/address.png"],
                "video_path": "data/videos/simple_001.mp4",
            },
        }],
        "results": [{
            "index": 0,
            "item_id": "simple_001",
            "query": "导航到图片中的地址",
            "query_images": ["data/images/address.png"],
            "query_image_count": 1,
            "correctness": "ok",
            "rubric": {},
            "rubric_reasons": {},
        }],
        "summary": {},
        "options": {},
        "status": "done",
    }

    sheets = export_rows(snapshot, load_config(Path(__file__).resolve().parents[1] / "config"))
    detail = sheets["数据集明细"][0]
    result = sheets["逐题结果"][0]
    jsonl = json.loads(rows_to_jsonl(jsonl_export_rows(snapshot)))

    assert detail["用户输入图片项目相对路径"] == "data/images/address.png"
    assert result["query_images"] == "data/images/address.png"
    assert result["query_image_count"] == 1
    assert jsonl["query_images"] == ["data/images/address.png"]
