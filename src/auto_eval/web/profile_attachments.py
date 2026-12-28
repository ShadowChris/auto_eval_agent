"""按内容识别预制附件，保留可复核的页码和附件顺序。"""
from __future__ import annotations

from email.message import Message
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import unquote
from zipfile import ZipFile

import httpx
from PIL import Image

from ..operation_personalization import profile_picture_urls
from ..paths import RUNS_DIR
from .answer_images import archive_image
from .profile_documents import AttachmentLimit, MAX_PAGES, MAX_TEXT, parse_document

_SLOTS = threading.BoundedSemaphore(2)
MAX_BYTES = 30 * 1024**2
_IMAGE_FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
_TEXT_TYPES = {"application/json": "json", "application/x-ndjson": "jsonl",
               "text/csv": "csv", "text/markdown": "md", "text/plain": "txt"}


def _download(url: str, path: Path) -> tuple[str, str]:
    started = time.monotonic()
    with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response:
        response.raise_for_status()
        length = response.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_BYTES:
            raise AttachmentLimit("单个附件超过 30 MB")
        with path.open("wb") as handle:
            for chunk in response.iter_bytes(65536):
                if time.monotonic() - started > 30:
                    raise TimeoutError()
                if handle.tell() + len(chunk) > MAX_BYTES:
                    raise AttachmentLimit("单个附件超过 30 MB")
                handle.write(chunk)
        msg = Message()
        msg["content-disposition"] = response.headers.get("content-disposition", "")
        name = msg.get_filename() or unquote(response.url.path)
        return Path(name).name[:160], response.headers.get("content-type", "").split(";")[0].lower()


def _kind(path: Path, name: str, mime: str) -> str:
    with path.open("rb") as f:
        header = f.read(1024)
    if b"%PDF-" in header:
        return "pdf"
    if header.startswith(b"PK\x03\x04"):
        with ZipFile(path) as archive:
            for part, kind in (("word/document.xml", "docx"), ("ppt/presentation.xml", "pptx"), ("xl/workbook.xml", "xlsx")):
                if part in archive.namelist():
                    return kind
        raise ValueError("不支持的压缩包")
    if header.startswith(b"\xd0\xcf\x11\xe0"):
        return "xls"
    try:
        with Image.open(path) as image:
            if image.width * image.height > 25_000_000:
                raise AttachmentLimit("图片超过 2500 万像素")
            kind = _IMAGE_FORMATS[image.format]
            image.verify()
            return kind
    except Image.UnidentifiedImageError:
        pass
    extension = Path(name).suffix[1:].lower()
    if extension in {"txt", "md", "csv", "json", "jsonl"}:
        return extension
    if mime in _TEXT_TYPES:
        return _TEXT_TYPES[mime]
    raise ValueError("无法识别附件格式")


def prepare_profile_attachments(item: dict, inputs: dict, *, runs_dir: Path = RUNS_DIR) -> list[str]:
    for key in ("_profile_images", "_profile_documents", "_profile_files"):
        item.pop(key, None)
    urls = profile_picture_urls(inputs.get("user_profile_snapshot_attachments"))
    if len(urls) > 10:
        raise AttachmentLimit("单题预制附件超过 10 个")
    images, documents, warnings = [], [], []
    root = runs_dir / "profile_images"
    chars = pages = 0
    item["_profile_files"] = []
    for index, url in enumerate(urls, 1):
        record = {"index": index, "status": "失败"}
        item["_profile_files"].append(record)
        try:
            if not url.lower().startswith(("http://", "https://")):
                raise ValueError("非 HTTP(S) 链接")
            with _SLOTS, tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "download"
                name, mime = _download(url, path)
                kind = _kind(path, name, mime)
                record.update(name=name or f"附件{index}", type=kind)
                if kind in _IMAGE_FORMATS.values():
                    tiles = archive_image(path.rename(path.with_suffix("." + kind)), root)["tiles"]
                else:
                    text, labels, tiles = parse_document(path, kind, root)
                    chars += len(text)
                    pages += len(tiles)
                    if chars > MAX_TEXT or pages > MAX_PAGES:
                        raise AttachmentLimit(f"单题预制文档超过 {MAX_TEXT} 字符或 {MAX_PAGES} 张文档图片")
                    document = {"附件序号": index, "文件名": record["name"], "格式": kind, "内容": text}
                    if labels:
                        document.update(预制图片组=len(images)+1, 各切片来源=labels)
                    documents.append(document)
                    record["chars"] = len(text)
                if tiles:
                    images.append(tiles)
                record.update(status="成功", tiles=len(tiles))
        except AttachmentLimit as exc:
            raise AttachmentLimit(f"用户预制附件第 {index} 个：{exc}") from exc
        except Exception as exc:
            warnings.append(f"用户预制附件第 {index} 个读取失败（{type(exc).__name__}）")
    if images:
        item["_profile_images"] = images
    if documents:
        item["_profile_documents"] = documents
    if urls and not images and not documents and not inputs.get("user_profile_snapshot"):
        raise ValueError("用户预制附件全部读取失败且无文字画像，请检查链接和格式后重跑")
    return warnings
