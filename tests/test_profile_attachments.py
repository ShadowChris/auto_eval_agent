"""真实附件格式 + 假下载和裁判：不访问外网。"""
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from openpyxl import Workbook
from PIL import Image

from auto_eval.config import load_config
from auto_eval.judges.rubric_judge import RubricJudge
from auto_eval.judges.skill_router import SkillRouter
from auto_eval.web import profile_attachments as attachments
from auto_eval.web.history import jsonl_export_rows
from auto_eval.web.profile_documents import AttachmentLimit, parse_document
from auto_eval.web.runner import _to_evalitem

FIELD = "user_profile_snapshot_attachments"


def test_office_and_scanned_pdf(tmp_path):
    path = tmp_path / "no_suffix"
    book = Workbook()
    book.active.title = "会议"
    book.active.append(["日期", "材料"])
    book.active.append(["周一", "合同"])
    book.save(path)
    assert attachments._kind(path, "", "") == "xlsx"
    text, pages, tiles = parse_document(path, "xlsx", tmp_path)
    assert "工作表：会议" in text and "| 周一 | 合同 |" in text and not pages and not tiles
    image = Image.new("RGB", (50, 50), "blue")
    image.save(path, "PDF")
    assert attachments._kind(path, "wrong.png", "image/png") == "pdf"
    _, pages, tiles = parse_document(path, "pdf", tmp_path)
    assert pages == ["第 1 页"] and Path(tiles[0]).is_file()
    png = BytesIO()
    image.save(png, "PNG")
    with ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", '<doc xmlns:r="urn:r"><tbl><p><r><t>材料</t></r></p></tbl>'
                         '<blip r:embed="img"/></doc>')
        archive.writestr("word/_rels/document.xml.rels", '<rels><rel Id="img" Target="media/logo.png"/></rels>')
        archive.writestr("word/media/logo.png", png.getvalue())
    text, pages, tiles = parse_document(path, "docx", tmp_path)
    assert "材料" in text and pages == ["Word 正文"] and Path(tiles[0]).is_file()
    with ZipFile(path, "w") as archive:
        archive.writestr("ppt/presentation.xml", '<p xmlns:r="urn:r"><sldId r:id="s"/></p>')
        archive.writestr("ppt/_rels/presentation.xml.rels", '<rels><rel Id="s" Target="slides/slide3.xml"/></rels>')
        archive.writestr("ppt/slides/slide3.xml", "<slide><p><r><t>会议</t></r></p></slide>")
    text, _, _ = parse_document(path, "pptx", tmp_path)
    assert "幻灯片 1" in text and "会议" in text


def test_attachment_limits_and_partial_failure(tmp_path, monkeypatch):
    def download(url, path):
        if "bad" in url:
            raise ValueError("invalid")
        path.write_text("x" * 16000, encoding="utf-8")
        return "notes.md", "text/plain"

    monkeypatch.setattr(attachments, "_download", download)
    item = {}
    prepare = attachments.prepare_profile_attachments
    warnings = prepare(item, {FIELD: "https://host/bad;https://host/a"}, runs_dir=tmp_path)
    assert len(warnings) == 1 and len(item["_profile_documents"]) == 1
    with pytest.raises(AttachmentLimit):
        prepare(item, {FIELD: "https://host/a;https://host/b", "user_profile_snapshot": "画像"}, runs_dir=tmp_path)
    assert "_profile_documents" not in item
    with pytest.raises(AttachmentLimit):
        prepare(item, {FIELD: ";".join(f"https://host/{i}" for i in range(11))}, runs_dir=tmp_path)


@pytest.mark.asyncio
async def test_document_only_activates_personalization_and_no_leak(tmp_path, monkeypatch):
    def download(url, path):
        path.write_text("日期,材料\n周一,合同原件", encoding="utf-8")
        return "会议.csv", "text/csv"

    monkeypatch.setattr(attachments, "_download", download)
    row = {"id": "p", "query": "带什么", "category": "operation", FIELD: "https://host/a?secret=1"}
    assert not attachments.prepare_profile_attachments(row, row, runs_dir=tmp_path)
    exported = jsonl_export_rows({"mode": "operation", "items": [row], "results": []})[0]
    assert exported[FIELD] == row[FIELD] and "_profile_documents" not in exported
    assert "_profile_files" not in exported
    answer = tmp_path / "answer.jpg"
    Image.new("RGB", (30, 20)).save(answer)
    row["_answer_image"] = {"tiles": [str(answer)]}

    class Client:
        persona = "终端用户"
        cfg = SimpleNamespace(name="judge", persona="end_user")

        async def complete(self, system, user, **kwargs):
            self.calls = getattr(self, "calls", 0) + 1
            assert "仅用于 personalization" in user
            assert ("用户画像附件中的文件名" in system)
            assert ("合同原件" in user)
            assert ("会议.csv" in user)
            assert "secret" not in user
            assert ("合同原件" in str(kwargs["user_content_parts"]))
            assert kwargs["user_image_roles"] == ["answer_image"]
            data = {"task_type": "simple", "rubric": {"操作完成度": 5, "步骤正确性": 5},
                    "correctness": "ok", "issue_types": [], "is_low_level": "no", "rationale": "完成",
                    "personalization": {key: {"score": 5, "reason": "符合"}
                                        for key in ("satisfaction", "privacy", "local_source_citation")}}
            return SimpleNamespace(content=json.dumps(data), rounds=1, used_search=False,
                                   tool_trace=[], search_queries=[], truncated=False)

    cfg = load_config(Path("config"))
    judge = RubricJudge(Client(), cfg.domain_skills["operation"].rubrics, skill_router=SkillRouter(cfg.domain_skills))
    score = await judge.score(_to_evalitem(row, 0, operation=True), "agent", "带合同", eval_mode="operation")
    assert judge.client.calls == 1
    assert score.personalization["satisfaction"]["score"] == 5
    assert score.correctness == "ok" and score.total == 5 and score.rationale == "完成"
