"""用户预制文档解析。输出仅包含文本和图片，不执行宏、公式、链接或文档指令。"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import posixpath
import tempfile
import threading
from zipfile import ZipFile

from PIL import Image

MAX_TEXT = 30_000
MAX_PAGES = 12
_PDF_LOCK = threading.Lock()  # PDFium 不允许跨线程同时操作不同文档。


class AttachmentLimit(ValueError):
    """超限不能按普通附件失败降级，否则遗漏的画像会影响评分。"""


@dataclass
class Document:
    directory: Path
    text: str = ""
    pages: list[str] = field(default_factory=list)

    def add(self, value: str) -> None:
        if value.strip():
            self.text += ("\n" if self.text else "") + value.strip()
            if len(self.text) > MAX_TEXT:
                raise AttachmentLimit(f"附件文本超过 {MAX_TEXT} 字符")

    def picture(self, image: Image.Image, label: str) -> None:
        if len(self.pages) >= MAX_PAGES:
            raise AttachmentLimit(f"文档图片超过 {MAX_PAGES} 张")
        if image.width * image.height > 25_000_000:
            raise AttachmentLimit("文档图片超过 2500 万像素")
        image.thumbnail((1600, 1600))
        image.convert("RGB").save(self.directory / f"part_{len(self.pages)+1}.jpg", quality=92)
        self.pages.append(label)

    def table(self, rows, title: str = "") -> None:
        header = True
        for row in rows:
            values = [str(v if v is not None else "").replace("|", "\\|").replace("\n", "<br>") for v in row]
            if not any(values):
                continue
            if header and title:
                self.add(title)
            self.add("| " + " | ".join(values) + " |")
            if header:
                self.add("|" + "---|" * len(values))
                header = False


def _pdf(path: Path, doc: Document) -> None:
    import pypdfium2 as pdfium
    from pypdfium2 import raw

    with _PDF_LOCK, pdfium.PdfDocument(path) as pdf:
        if len(pdf) > 300:
            raise AttachmentLimit("PDF 超过 300 页")
        for n in range(len(pdf)):
            page = pdf[n]
            try:
                label = f"第 {n+1} 页"
                text = page.get_textpage().get_text_bounded().strip()
                if text:
                    doc.add(f"{label}：\n{text}")
                # 图像、表单或复杂矢量图表不能仅靠提取的文字还原。
                paths = 0
                for obj in page.get_objects():
                    paths += obj.type == raw.FPDF_PAGEOBJ_PATH
                    if obj.type in (raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_FORM) or paths >= 8:
                        break
                else:
                    if text and "\ufffd" not in text:
                        continue
                scale = min(3, 1600 / max(page.get_size()))
                doc.picture(page.render(scale=scale).to_pil(), label)
            finally:
                page.close()


def _office(path: Path, kind: str, doc: Document) -> None:
    from defusedxml.ElementTree import fromstring

    with ZipFile(path) as archive:
        if len(archive.filelist) > 5000 or sum(f.file_size for f in archive.filelist) > 64 * 1024**2:
            raise AttachmentLimit("Office 文件解压后超过限制")
        if kind == "xlsx":
            import openpyxl
            with path.open("rb") as stream:
                book = openpyxl.load_workbook(stream, read_only=True, data_only=True, keep_links=False)
                try:
                    for sheet in book.worksheets:
                        if (sheet.max_row or 0) * (sheet.max_column or 0) > 500_000:
                            raise AttachmentLimit("表格超过 50 万单元格")
                        doc.table(sheet.values, f"工作表：{sheet.title}")
                finally:
                    book.close()
            return

        def targets(file: str) -> dict[str, str]:
            parent, name = posixpath.split(file)
            rels = f"{parent}/_rels/{name}.rels"
            if rels not in archive.namelist():
                return {}
            return {r.get("Id"): posixpath.normpath(posixpath.join(parent, r.get("Target"))).lstrip("/")
                    for r in fromstring(archive.read(rels)) if r.get("TargetMode") != "External"}

        parts = ["word/document.xml"]
        if kind == "pptx":
            links = targets("ppt/presentation.xml")
            order = fromstring(archive.read("ppt/presentation.xml")).findall(".//{*}sldId")
            parts = [links[next(v for k, v in s.attrib.items() if k.endswith("}id"))] for s in order]
        seen = set()
        for n, part in enumerate(parts, 1):
            label = f"幻灯片 {n}" if kind == "pptx" else "Word 正文"
            before = len(doc.text)
            root = fromstring(archive.read(part))
            links = targets(part)
            for p in root.iterfind(".//{*}p"):
                value = "".join(t.text or "" for t in p.iterfind(".//{*}t"))
                if value.strip():
                    if len(doc.text) == before:
                        doc.add(label)
                    doc.add(value)
            for pic in root.iterfind(".//{*}blip"):
                ref = next((v for k, v in pic.attrib.items() if k.endswith("}embed")), None)
                target = links.get(ref)
                if target and target not in seen:
                    seen.add(target)
                    with Image.open(BytesIO(archive.read(target))) as image:
                        doc.picture(image, label)


def _parse(path: Path, kind: str, doc: Document) -> None:
    if kind == "pdf":
        _pdf(path, doc)
    elif kind in {"xlsx", "docx", "pptx"}:
        _office(path, kind, doc)
    elif kind == "xls":
        import xlrd
        with xlrd.open_workbook(str(path), on_demand=True) as book:
            for sheet in book.sheets():
                if sheet.nrows * sheet.ncols > 500_000:
                    raise AttachmentLimit("表格超过 50 万单元格")
                doc.table((sheet.row_values(i) for i in range(sheet.nrows)), f"工作表：{sheet.name}")
    else:
        raw = path.read_bytes()
        if len(raw) > MAX_TEXT * 6:
            raise AttachmentLimit("文本文件超过解析大小限制")
        try:
            value = raw.decode("utf-8-sig")
        except UnicodeError:
            value = raw.decode("gb18030")
        if "\x00" in value or value.lstrip().lower().startswith(("<html", "<!doctype html")):
            raise ValueError("非文本或返回错误页")
        if kind == "csv":
            doc.table(csv.reader(StringIO(value)))
        else:
            if kind == "json":
                json.loads(value)
            if kind == "jsonl":
                for line in value.splitlines():
                    if line.strip():
                        json.loads(line)
            doc.add(value)


def parse_document(path: Path, kind: str, root: Path) -> tuple[str, list[str], list[str]]:
    """按内容和格式复用解析结果；目录原子发布，不读取半成品。"""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    target = root / f"doc-v1-{kind}-{digest}"
    root.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            doc = Document(Path(temp))
            _parse(path, kind, doc)
            if not doc.text and not doc.pages:
                raise ValueError("无可读内容")
            (doc.directory / "content.json").write_text(
                json.dumps([doc.text, doc.pages], ensure_ascii=False), encoding="utf-8",
            )
            try:
                doc.directory.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    text, pages = json.loads((target / "content.json").read_text(encoding="utf-8"))
    return text, pages, [str(target / f"part_{n+1}.jpg") for n in range(len(pages))]
