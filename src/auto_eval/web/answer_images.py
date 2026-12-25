"""预制图片和最终回答截图分别归档并按阅读顺序切片，不参与录屏帧编号。"""
import hashlib
import shutil
import tempfile
import threading
from pathlib import Path

from ..paths import PROJECT_ROOT, RUNS_DIR
from ..operation_personalization import profile_picture_urls
from ..query_images import answer_image_fields
from .operation_media import resolve_operation_query_image_path

_SLOTS = threading.BoundedSemaphore(2)
_HEIGHT, _STEP, _LIMIT = 1600, 1440, 8


def _archive(path: Path, root: Path) -> dict:
    from PIL import Image, ImageOps

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        original = Path(temp) / ("original" + path.suffix.lower())
        shutil.copyfile(path, original)
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        target = root / ("v1-" + digest + "-" + original.suffix[1:])
        if not target.exists():
            with Image.open(original) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
            width, height = image.size
            scale = min(1, 1080 / width, (_HEIGHT + (_LIMIT - 1) * _STEP) / height)
            if scale < 1:
                image = image.resize((max(1, round(width * scale)), round(height * scale)), Image.Resampling.LANCZOS)
            for n in range(_LIMIT):
                top = n * _STEP
                bottom = min(top + _HEIGHT, image.height)
                image.crop((0, top, image.width, bottom)).save(Path(temp) / f"part_{n+1}.jpg", quality=92)
                if bottom == image.height:
                    break
            try:
                Path(temp).rename(target)
            except OSError:
                if not target.is_dir():  # 同一图片可能由另一题先完成归档
                    raise
        return {"original": str(target / original.name), "tiles": sorted(map(str, target.glob("part_*.jpg")))}


def prepare_profile_images(item: dict, inputs: dict, *, base_dir: Path = PROJECT_ROOT, runs_dir: Path = RUNS_DIR) -> list[str]:
    """画像图片只保留本轮有效切片；异常提示不回显签名链接。"""
    item.pop("_profile_images", None)
    urls = profile_picture_urls(inputs.get("user_profile_snapshot_picture"))
    warnings, images = [], []
    for index, url in enumerate(urls, 1):
        try:
            if not url.lower().startswith(("http://", "https://")):
                raise ValueError("非 HTTP(S) 链接")
            with _SLOTS:
                path = resolve_operation_query_image_path(url, base_dir=base_dir)
                try:
                    images.append(_archive(path, runs_dir / "profile_images")["tiles"])
                finally:
                    path.unlink(missing_ok=True)
        except Exception as exc:
            warnings.append(f"用户预制图片第 {index} 张读取失败（{type(exc).__name__}）")
    if images:
        item["_profile_images"] = images
    elif urls and not inputs.get("user_profile_snapshot"):
        raise ValueError("用户预制图片全部读取失败且无文字画像，请检查链接后重跑")
    return warnings


def prepare_answer_image(item: dict, *, base_dir: Path = PROJECT_ROOT, runs_dir: Path = RUNS_DIR) -> list[str]:
    item.pop("_answer_image", None)
    fields = answer_image_fields(item)
    warnings = []
    for key in ("picture_obs_url", "picture_path"):
        value = fields.get(key)
        if not value:
            continue
        remote = value.lower().startswith(("http://", "https://"))
        try:
            if key == "picture_obs_url" and not remote:
                raise ValueError("非 HTTP(S) 链接")
            with _SLOTS:
                path = resolve_operation_query_image_path(value, base_dir=base_dir)
                try:
                    item["_answer_image"] = {**_archive(path, runs_dir / "answer_images"), "source": key}
                finally:
                    if remote:
                        path.unlink(missing_ok=True)
            if warnings:
                warnings[-1] += "，已使用 picture_path"
            break
        except Exception as exc:
            warnings.append(f"回答长图 {key} 读取失败（{type(exc).__name__}）")
    if warnings and "_answer_image" not in item:
        warnings[-1] += "，本题未使用回答长图"
    return warnings
