"""FastAPI 后端：路由 + SSE 实时流 + 静态前端挂载。

启动：python -m auto_eval.web.server  （默认 http://localhost:8502）
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
import re
import tempfile
import time
import uuid
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Header, Query
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.middleware.gzip import GZipMiddleware
from starlette.concurrency import run_in_threadpool

from ..analysis.operation_comparison import compare_operation_batches
from ..analysis.operation_report import build_comparison_report, build_single_report
from ..config import AppConfig, ExpertKnowledgeBase, load_config
from ..expert_knowledge import ExpertKnowledgeStore, render_expert_knowledge
from ..media import extract_scene_keyframes as extract_visual_keyframes, probe_duration
from ..operation_keyframes import extract_scene_keyframes
from ..paths import RUNS_DIR
from ..query_images import answer_image_fields, attachment_image_fields
from ..operation_personalization import personal_inputs, profile_picture_urls
from ..report.operation import OPERATION_REPORT_ASSETS, build_operation_report_html
from ..table_dataset import convert_table
from ..llm_stream import ProviderStreamError, build_openai_client, stream_chat_completion
from ..judges.tools import ManagedSource, managed_search, managed_search_hits
from .parse_input import Mode, normalize_fact_check_item, normalize_single_item, operation_query_images, parse_jsonl, parse_text
from .history import (
    build_operation_comparison_xlsx,
    build_xlsx,
    delete_snapshot,
    dataset_artifact_path,
    export_rows,
    jsonl_export_rows,
    list_snapshots,
    list_snapshots_page,
    load_item_judge_calls,
    load_dataset_artifact,
    load_snapshot,
    operation_history_versions,
    operation_item_result_row,
    operation_comparison_batch,
    operation_statistics_payload,
    rows_to_csv,
    rows_to_jsonl,
    save_task,
    save_dataset_batch_snapshot,
    save_dataset_rollback_snapshot,
    snapshot_payload,
    task_to_snapshot,
    write_frames_zip,
)
from .dataset_revision import (
    ACTIVE as DATASET_ACTIVE,
    EXCLUDED as DATASET_EXCLUDED,
    active_result_count,
    active_total,
    batch_run_state,
    is_item_active,
    tracked_item,
)
from .operation_media import (
    MAX_QUERY_IMAGE_BYTES,
    QUERY_IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    operation_video_roots,
    prepare_cached_operation_item,
    resolve_operation_query_image_path,
    resolve_operation_video_path,
)
from .operation_groups import align_operation_groups
from .comparison_uploads import ComparisonUploadStore
from .frame_preview import create_frame_preview_router
from .pipeline_config import current_pipeline_config, save_pipeline_config
from . import batch_defaults
from .operation_runs import EXECUTION_MODES, fork_items, frame_algorithm_versions, validate_conversation_snapshot
from .operation_versions import (
    DEFAULT_KEYFRAME_VERSION,
    OperationVersionDefaults,
    canonical_keyframe_version,
    current_version_defaults,
    get_keyframe_version,
    history_version_info,
    list_versions,
    pin_operation_versions,
    save_version_defaults,
    standard_details,
)
from .remote_video import cleanup_stale_video_downloads, download_remote_video, is_remote_video_url, run_video_preparation
from .video_pipeline import refresh_extraction_slots
from .operation_comparison_import import (
    SUPPORTED_SUFFIXES as COMPARISON_IMPORT_SUFFIXES,
    import_operation_comparison_file,
    validate_uploaded_comparison_source,
)
from .llm_providers import (
    LLMProviderDefaultPayload,
    LLMProviderPayload,
    LLMProviderStore,
)
from .search_providers import SearchProviderStore, create_search_provider_router
from .runner import (
    refresh_task_summary,
    run_append,
    run_eval,
    run_rerun,
    run_single_api_item,
)
from .tasks import (
    get_live_task,
    get_task,
    new_task,
    prune_task_cache,
    remove_task,
)

# auto_eval_agent/ 目录（src/auto_eval/web/server.py 往上 4 层）
BASE_DIR = Path(__file__).resolve().parents[3]
CONFIG_DIR = BASE_DIR / "config"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_VERSION_TOKEN = "__STATIC_ASSET_VERSION__"


def _static_asset_version() -> str:
    """按前端资源内容生成短版本号，发布新文件后自动改变 URL。"""
    digest = hashlib.sha256()
    for name in ("app.js", "style.css", "frame_preview.js", "query_detail.js", "query_resources.js"):
        digest.update((STATIC_DIR / name).read_bytes())
    for name in ("operation_report.js", "operation_report.css"):
        digest.update((OPERATION_REPORT_ASSETS / name).read_bytes())
    return digest.hexdigest()[:12]


class VersionedStaticFiles(StaticFiles):
    """版本化资源长期缓存；无版本参数的资源每次重新验证。"""

    async def get_response(self, path: str, scope: dict) -> Response:
        response = await super().get_response(path, scope)
        query = scope.get("query_string") or b""
        if response.status_code == 200 and b"v=" in query:
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response

load_dotenv(BASE_DIR / ".env", override=True)  # 注入 .env 的 key；以 .env 为准覆盖旧 shell 环境变量

app = FastAPI(title="auto_eval 评估台")
app.add_middleware(GZipMiddleware, minimum_size=1024)
_state: dict = {}
comparison_upload_store = ComparisonUploadStore(RUNS_DIR / "comparison_uploads")


@app.on_event("startup")
def _load():
    _state["cfg"] = load_config(CONFIG_DIR)
    cleanup_stale_video_downloads()


def cfg():
    return _state["cfg"]


def _operation_knowledge_store() -> ExpertKnowledgeStore:
    return ExpertKnowledgeStore(
        CONFIG_DIR / "knowledge" / "operation.yaml",
        RUNS_DIR / "knowledge_drafts" / "operation.yaml",
    )


class ParseReq(BaseModel):
    mode: Mode
    text: str | None = None
    jsonl: str | None = None


class EvalReq(BaseModel):
    mode: Mode
    items: list[dict]
    options: dict = Field(default_factory=dict)
    dataset_name: str = ""
    submit_mode: Literal["create", "append"] = "create"
    task_id: str = ""
    conflict_policy: Literal["reject", "preview", "smart", "resolve"] = "reject"
    conflict_resolutions: dict[
        str,
        Literal["keep_existing", "replace_and_rerun"],
    ] = Field(default_factory=dict)


class SingleEvalReq(BaseModel):
    task_id: str
    dataset_name: str = ""
    item: dict


class OperationPrepareReq(BaseModel):
    items: list[dict]
    concurrency: int = 2
    keyframe_version: str | None = None


class OperationPipelineConfigReq(BaseModel):
    model_config = {"extra": "forbid"}
    download_concurrency: int = Field(strict=True, ge=1, le=128)
    extraction_concurrency: int = Field(strict=True, ge=0, le=128)
    model_concurrency: int = Field(strict=True, ge=0, le=128)


class OperationGroupManifest(BaseModel):
    group_id: str
    group_name: str
    group_role: str = "experiment"
    dataset_name: str = ""
    jsonl: str


class OperationGroupsAlignReq(BaseModel):
    groups: list[OperationGroupManifest]


class HistoryNoteReq(BaseModel):
    note: str = ""


class OperationHistoryComparisonReq(BaseModel):
    task_ids: list[str]
    baseline_task_id: str


class OperationComparisonSourceReq(BaseModel):
    source_id: str
    source_type: Literal["history", "upload"]
    task_id: str = ""
    dataset_name: str = ""
    group_name: str = ""
    rows: list[dict] = Field(default_factory=list)
    stored: bool = False


class ComparisonUploadUpdateReq(BaseModel):
    group_name: str | None = Field(default=None, max_length=500)
    note: str | None = Field(default=None, max_length=10000)


class OperationComparisonAnalyzeReq(BaseModel):
    sources: list[OperationComparisonSourceReq]
    control_source_id: str
    scope: Literal["all_valid", "common_decidable"] = "all_valid"


class RerunReq(BaseModel):
    item_indices: list[int]
    concurrency: int | None = Field(None, strict=True, ge=1, le=64)
    eval_timeout_s: int | None = Field(None, strict=True, ge=30, le=3600)
    judge_backend: dict | None = None
    request_rate_limit: dict | None = None
    search_provider_id: str | None = None


class OperationForkReq(BaseModel):
    action: Literal["reuse_frames", "refresh_frames"]
    execution_mode: Literal["full", "extract_only", "evaluate_only"] = "evaluate_only"
    item_indices: list[int] | None = None
    dataset_name: str = ""
    options: dict = Field(default_factory=dict)


class DatasetItemsActionReq(BaseModel):
    item_indices: list[int]
    reason: str = ""


class DatasetBatchRollbackReq(BaseModel):
    reason: str = ""


class ProviderTestReq(BaseModel):
    model: str = ""


_VIDEO_EXTENSIONS = VIDEO_EXTENSIONS
_PROVIDER_TEST_TOKEN_BUDGETS = (512, 2048)


def _provider_test_needs_larger_budget(exc: BaseException) -> bool:
    """Whether a connectivity probe ended before any visible answer appeared."""
    if not isinstance(exc, ProviderStreamError) or not isinstance(exc.body, dict):
        return False
    finish_reason = str(exc.body.get("finish_reason") or "").strip().lower()
    content = str(exc.body.get("content") or "").strip()
    return not content and finish_reason in {"length", "max_tokens"}


def _operation_video_roots() -> list[Path]:
    return operation_video_roots(BASE_DIR)


def _llm_provider_store() -> LLMProviderStore:
    return LLMProviderStore(RUNS_DIR / "web_settings")


def _search_provider_store() -> SearchProviderStore:
    return SearchProviderStore(RUNS_DIR / "web_settings")


app.include_router(create_search_provider_router(lambda: _search_provider_store()))


def _with_search_provider_config(mode: str, options: dict, runtime_cfg: AppConfig) -> AppConfig:
    """Pin a credential snapshot for one QA run; persist only public metadata."""
    options.pop("search_backend", None)
    selected = options.pop("search_provider_id", None)
    if mode not in ("single", "fact_check"):
        return runtime_cfg
    if selected is not None and not isinstance(selected, str):
        raise ValueError("搜索服务 ID 格式无效")
    selected = (selected or "").strip()
    providers, has_managed_config = (), False
    if selected != "disabled":
        try:
            providers, has_managed_config = _search_provider_store().resolve_selection(selected)
        except KeyError:
            raise ValueError("所选搜索服务不存在，请重新选择") from None
    if selected == "disabled" or (has_managed_config and not providers):
        if selected:
            options["search_provider_id"] = selected
        options["search_backend"] = {"mode": "disabled"}
        disabled_tools = {"enable_web_search": False}
        if mode == "fact_check":
            disabled_tools["enable_fetch"] = False
        return runtime_cfg.model_copy(update={
            "judges": [judge.model_copy(update=disabled_tools) for judge in runtime_cfg.judges],
        })
    if not providers:
        return runtime_cfg
    if selected:
        options["search_provider_id"] = selected
    options["search_backend"] = {"providers": [provider.public_snapshot() for provider in providers]}
    eval_options = runtime_cfg.eval_options.model_copy()
    sources = tuple(ManagedSource(p.kind, p.cache_revision, p.topk, p.request) for p in providers)
    if mode == "fact_check":
        eval_options._managed_search_hits = partial(managed_search_hits, sources=sources)
    else:
        eval_options._managed_search = partial(managed_search, sources=sources)
    return runtime_cfg.model_copy(update={"eval_options": eval_options})


def _normalize_request_rate_limit(
    value,
    *,
    default_requests: int = 9,
    default_window_s: float = 1.0,
) -> dict:
    raw = value if isinstance(value, dict) else {}
    try:
        max_requests_number = float(raw.get("max_requests", default_requests))
        window_seconds = float(raw.get("window_seconds", default_window_s))
    except (TypeError, ValueError) as exc:
        raise ValueError("模型请求限速必须是有效数字") from exc
    if not math.isfinite(max_requests_number) or not max_requests_number.is_integer():
        raise ValueError("模型请求限速次数必须是整数")
    max_requests = int(max_requests_number)
    if not math.isfinite(window_seconds):
        raise ValueError("模型请求限速时间窗口必须是有效数字")
    if not 1 <= max_requests <= 10_000:
        raise ValueError("模型请求限速次数必须在 1–10000 之间")
    if not 0.1 <= window_seconds <= 3_600:
        raise ValueError("模型请求限速时间窗口必须在 0.1–3600 秒之间")
    return {
        "max_requests": max_requests,
        "window_seconds": window_seconds,
        "strategy": "smooth",
    }


def _runtime_config_for_options(app_cfg, options: dict):
    """按任务快照构造隔离配置；绝不修改进程共享的 AppConfig。"""
    backend = options.get("judge_backend") or {}
    provider_id = str(backend.get("provider_id") or "").strip()
    resolution = (
        _llm_provider_store().resolve(
            provider_id,
            str(backend.get("model") or ""),
            app_cfg,
            base_url_snapshot=str(backend.get("base_url_snapshot") or ""),
        )
        if provider_id else None
    )
    if resolution is None and "request_rate_limit" not in options:
        return app_cfg
    rate_limit = _normalize_request_rate_limit(
        options.get("request_rate_limit"),
        default_requests=(resolution.rate_limit_requests if resolution else 9),
        default_window_s=(resolution.rate_limit_window_s if resolution else 1.0),
    )
    judges = []
    for judge in app_cfg.judges:
        update = {
            "rate_limit_requests": rate_limit["max_requests"],
            "rate_limit_window_s": rate_limit["window_seconds"],
        }
        if resolution is not None:
            update.update({
                "base_url": resolution.base_url,
                "model": resolution.model,
                "api_key_env": None,
                "api_key_value": resolution.api_key,
                "provider_id": resolution.id,
                "provider_name": str(backend.get("provider_name") or resolution.name),
                "provider_revision": str(
                    backend.get("provider_revision") or resolution.revision
                ),
                "rate_limit_key": f"provider:{resolution.id}",
            })
        judges.append(judge.model_copy(update=update))
    if resolution is None:
        return app_cfg.model_copy(update={"judges": judges})
    eval_options = app_cfg.eval_options.model_copy(update={
        "classify_model": resolution.model,
        "classify_base_url": resolution.base_url,
        "classify_api_key_env": None,
    })
    return app_cfg.model_copy(update={
        "judges": judges,
        "eval_options": eval_options,
    })


def _normalize_eval_options(app_cfg, options: dict) -> tuple[dict, object]:
    """校验前端绑定并保存无密钥的 Provider 快照。"""
    normalized = dict(options or {})
    if normalized.get("execution_mode") == "extract_only":
        normalized.pop("judge_backend", None)
        return normalized, app_cfg
    backend = normalized.get("judge_backend") or {}
    provider_id = str(backend.get("provider_id") or "").strip()
    resolution = None
    if not provider_id:
        resolution = _llm_provider_store().resolve_default(app_cfg)
        if resolution is None:
            normalized.pop("judge_backend", None)
            if "request_rate_limit" not in normalized:
                return normalized, app_cfg
            normalized["request_rate_limit"] = _normalize_request_rate_limit(
                normalized.get("request_rate_limit"),
            )
            return normalized, _runtime_config_for_options(app_cfg, normalized)
    else:
        resolution = _llm_provider_store().resolve(
            provider_id,
            str(backend.get("model") or ""),
            app_cfg,
        )
    normalized["judge_backend"] = {
        "provider_id": resolution.id,
        "provider_name": resolution.name,
        "model": resolution.model,
        "base_url_snapshot": resolution.base_url,
        "provider_revision": resolution.revision,
        "builtin": resolution.builtin,
    }
    normalized["request_rate_limit"] = _normalize_request_rate_limit(
        normalized.get("request_rate_limit"),
        default_requests=resolution.rate_limit_requests,
        default_window_s=resolution.rate_limit_window_s,
    )
    return normalized, _runtime_config_for_options(app_cfg, normalized)


def _resolve_operation_video_path(raw_path: str) -> Path:
    return resolve_operation_video_path(raw_path, base_dir=BASE_DIR)


async def _prepare_operation_item(item: dict, *, keyframe_version: str | None = None) -> dict:
    version = get_keyframe_version(keyframe_version or current_version_defaults().keyframe_version)
    return await prepare_cached_operation_item(
        item,
        base_dir=BASE_DIR,
        runs_dir=RUNS_DIR,
        probe_fn=probe_duration,
        extract_fn=extract_scene_keyframes if version.id == DEFAULT_KEYFRAME_VERSION else version.extract,
        keyframe_version=version.id,
    )


def _validate_eval_request(req: EvalReq, app_cfg) -> None:
    """Reject requests for which every selected judge would be skipped."""
    selected = req.options.get("judges") or (
        [app_cfg.judges[0].name] if app_cfg.judges else []
    )
    selected_judges = [judge for judge in app_cfg.judges if judge.name in selected]
    if not selected_judges:
        selected_judges = app_cfg.judges[:1]
    if req.mode not in ("single", "process") or not selected_judges:
        return
    if not all(judge.persona == "product_expert" for judge in selected_judges):
        return
    missing = [
        index + 1
        for index, item in enumerate(req.items)
        if not str(item.get("competitor") or "").strip()
    ]
    if missing:
        preview = "、".join(map(str, missing[:8]))
        suffix = "…" if len(missing) > 8 else ""
        raise HTTPException(
            422,
            "产品专家需要竞品答案；当前没有其他可用裁判，"
            f"第 {preview}{suffix} 条缺少 competitor。"
            "请补充竞品答案，或同时选择研发人员/终端用户。",
        )


def _terminal_user_judge_name(app_cfg) -> str:
    """返回终端用户裁判的稳定配置名，不依赖裁判排列顺序。"""
    judge = next(
        (candidate for candidate in app_cfg.judges if candidate.persona == "end_user"),
        None,
    )
    if judge is None:
        judge = next(
            (
                candidate
                for candidate in app_cfg.judges
                if str(candidate.display or "").strip() == "终端用户"
            ),
            None,
        )
    if judge is None:
        raise HTTPException(500, "当前配置缺少终端用户裁判")
    return judge.name


def _with_operation_eval_persona(app_cfg, mode: Mode, options: dict) -> dict:
    """任务类固定终端用户视角；模型服务由 judge_backend 独立选择。"""
    normalized = dict(options or {})
    if mode == "operation":
        execution_mode = normalized.setdefault("execution_mode", "full")
        if execution_mode not in EXECUTION_MODES:
            raise HTTPException(422, "execution_mode 只能是 full、extract_only 或 evaluate_only")
        normalized["judges"] = [] if execution_mode == "extract_only" else [_terminal_user_judge_name(app_cfg)]
        if execution_mode == "extract_only":
            normalized.pop("evaluation_snapshot", None)
        normalized = batch_defaults.apply_defaults(
            normalized, batch_defaults.read_defaults(RUNS_DIR) or batch_defaults.BUILTIN,
        )
    return normalized


def _normalize_single_operation_item(raw_item: dict) -> dict:
    """复用任务类 JSONL 解析规则，校验单题并保留所有原始字段。"""
    item_id = raw_item.get("id")
    if not isinstance(item_id, str) or not item_id.strip():
        raise HTTPException(422, "item.id 必须是非空字符串")
    if len(item_id.strip()) > 256:
        raise HTTPException(422, "item.id 不能超过 256 个字符")
    items, errors = parse_jsonl(
        json.dumps(raw_item, ensure_ascii=False),
        "operation",
    )
    if errors:
        raise HTTPException(422, errors[0].replace("第 1 行 ", "item."))
    if raw_item.get("turns") and items:
        latest = items[-1]
        latest["id"] = item_id.strip()
        latest["source_data"] = {**latest.get("source_data", {}), "id": item_id.strip()}
        return latest
    if len(items) != 1:
        raise HTTPException(422, "item 不是有效的任务类录屏数据")
    return items[0]


def _validate_external_task_id(task_id: str) -> str:
    normalized = task_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", normalized):
        raise HTTPException(
            422,
            "task_id 仅支持 1-128 位字母、数字、下划线和连字符，且首位必须是字母或数字",
        )
    return normalized


def _normalized_dataset_identity(value) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    normalized = str(value).strip()
    if not normalized or normalized.lower() in {"nan", "none", "null"}:
        return None
    return normalized


def _dataset_item_keys(item: dict) -> set[str]:
    """返回题目的全部稳定标识，兼容表格原始列与标准字段。"""
    if item.get("evaluation_scope") == "latest_turn":
        return {str(item.get("id") or "").strip()} - {""}
    if item.get("turns"):
        return {str(item.get("case_id") or item.get("id") or "").strip()} - {""}
    source = item.get("source_data")
    source = source if isinstance(source, dict) else {}
    keys: set[str] = set()
    for field in ("index", "序号", "id"):
        for container in (source, item):
            normalized = _normalized_dataset_identity(container.get(field))
            if normalized is not None:
                keys.add(normalized)
    return keys


def _dataset_item_key(item: dict) -> str | None:
    """返回用于提示的主标识；表格优先原始 index/序号。"""
    if item.get("evaluation_scope") == "latest_turn":
        return str(item.get("id") or "").strip() or None
    if item.get("turns"):
        return str(item.get("case_id") or item.get("id") or "").strip() or None
    source = item.get("source_data")
    source = source if isinstance(source, dict) else {}
    for field in ("index", "序号", "id"):
        for container in (source, item):
            normalized = _normalized_dataset_identity(container.get(field))
            if normalized is not None:
                return normalized
    return None


def _normalized_query(value) -> str:
    """Query 冲突只忽略首尾及连续空白，不做语义改写判断。"""
    return " ".join(str(value or "").split())


def _append_preview_value(item: dict, *fields: str):
    """从标准字段或原始表格字段中读取追加预览值。"""
    source = item.get("source_data")
    source = source if isinstance(source, dict) else {}
    for field in fields:
        for container in (item, source):
            value = container.get(field)
            if value is None:
                continue
            if isinstance(value, str) and not value.strip():
                continue
            return value
    return None


def _append_new_item_preview(item: dict, position: int, key: str) -> dict:
    """返回可安全展示的新增题目摘要，避免把整份 source_data 原样回传。"""
    query_images = operation_query_images(item)
    attachments = attachment_image_fields(item)
    personal = personal_inputs(item) if not item.get("input_error") else {}
    return {
        "incoming_position": position,
        "incoming_no": position + 1,
        "key": key,
        "incoming_id": str(item.get("id") or f"第{position + 1}条"),
        "query": str(_append_preview_value(item, "query", "question") or ""),
        "context": str(_append_preview_value(item, "context") or ""),
        **({"has_profile": True} if "user_profile_snapshot" in personal else {}),
        **({"profile_count": len(profile_picture_urls(personal["user_profile_snapshot_attachments"]))}
           if "user_profile_snapshot_attachments" in personal else {}),
        **({"expected_result": personal["expected_result"]} if "expected_result" in personal else {}),
        "video_path": str(_append_preview_value(item, "video_path") or ""),
        "query_images": query_images,
        **answer_image_fields(item),
        **attachments,
        "task_start_time": _append_preview_value(item, "task_start_time"),
        "task_end_time": _append_preview_value(item, "task_end_time"),
    }


def _ensure_dataset_tracking(task) -> None:
    """为旧任务补齐一份可维护的基线批次，不改变题目索引。"""
    if task.mode != "operation":
        return
    if (task.options or {}).get("operation_layout") == "multi_group":
        return
    if task.dataset_batches:
        for item in task.items:
            item.setdefault("dataset_status", DATASET_ACTIVE)
            item.setdefault("dataset_revision", 1)
            item.setdefault(
                "dataset_source_batch_id",
                task.dataset_batches[0].get("batch_id") or "batch-legacy",
            )
        return

    batch_id = f"batch-legacy-{uuid.uuid4().hex[:8]}"
    for index, item in enumerate(task.items):
        task.items[index] = tracked_item(item, batch_id=batch_id)
    batch = {
        "batch_id": batch_id,
        "batch_no": 1,
        "kind": "initial",
        "source_dataset_name": task.dataset_name or "历史基线数据集",
        "imported_at": task.created_at,
        "row_count": len(task.items),
        "inserted_count": len(task.items),
        "replaced_count": 0,
        "skipped_count": 0,
        "status": "active",
        "migrated_from_legacy": True,
    }
    try:
        batch["snapshot_path"] = save_dataset_batch_snapshot(
            task,
            batch_id=batch_id,
            batch_no=1,
            kind="initial",
            source_name=batch["source_dataset_name"],
            items=task.items,
        )
    except (OSError, TypeError, ValueError) as exc:
        batch["snapshot_error"] = f"{type(exc).__name__}: {exc}"
    task.dataset_batches.append(batch)


def _assert_dataset_maintenance_available(task) -> None:
    if task.mode != "operation":
        raise HTTPException(422, "目前仅任务类（录屏）支持数据集维护")
    if (task.options or {}).get("operation_layout") == "multi_group":
        raise HTTPException(409, "任务类多组评估暂不支持数据集维护")
    if task.status in {"pending", "running", "rerunning"}:
        raise HTTPException(409, "评估运行期间不能修改数据集")
    if task.execution is not None and not task.execution.done():
        raise HTTPException(409, "当前任务仍有执行中的操作")
    if any(not execution.done() for execution in task.item_executions.values()):
        raise HTTPException(409, "当前任务仍有单题评估在执行")


def _dataset_change(
    task,
    *,
    action: str,
    item_index: int | None = None,
    batch_id: str = "",
    reason: str = "",
    details: dict | None = None,
) -> dict:
    item = (
        task.items[item_index]
        if item_index is not None and 0 <= item_index < len(task.items)
        else {}
    )
    row = {
        "change_id": f"change-{uuid.uuid4().hex[:10]}",
        "changed_at": time.time(),
        "action": action,
        "item_index": item_index,
        "item_key": _dataset_item_key(item) if item else "",
        "item_id": item.get("id") or "",
        "batch_id": batch_id,
        "reason": reason.strip(),
    }
    if details:
        row.update(details)
    task.dataset_change_log.append(row)
    return row


def _dataset_maintenance_payload(task) -> dict:
    active_append_batches = [
        batch for batch in task.dataset_batches
        if batch.get("kind") == "append" and batch.get("status") == "active"
    ]
    latest_rollbackable = (
        active_append_batches[-1].get("batch_id")
        if active_append_batches else None
    )
    batches = []
    for batch in task.dataset_batches:
        batches.append({
            key: value for key, value in batch.items()
            if key not in {"rollback_path"}
        } | {
            "downloadable": bool(dataset_artifact_path(batch.get("snapshot_path") or "")),
            "rollback_allowed": (
                batch.get("batch_id") == latest_rollbackable
                and batch.get("kind") == "append"
            ),
        })
    items = []
    for index, item in enumerate(task.items):
        items.append({
            "item_index": index,
            "item_id": item.get("id") or f"q{index}",
            "item_key": _dataset_item_key(item) or item.get("id") or f"q{index}",
            "query": item.get("query") or item.get("question") or "",
            "dataset_status": item.get("dataset_status") or DATASET_ACTIVE,
            "dataset_revision": int(item.get("dataset_revision") or 1),
            "source_batch_id": item.get("dataset_source_batch_id") or "",
            "evaluation_status": _append_item_evaluation_status(task, index),
        })
    return {
        "task_id": task.id,
        "dataset_name": task.dataset_name,
        "active_count": active_total(task.items),
        "excluded_count": len(task.items) - active_total(task.items),
        "stored_count": len(task.items),
        "items": items,
        "batches": batches,
        "changes": task.dataset_change_log[-500:],
    }


def _append_item_evaluation_status(task, item_index: int) -> str:
    result = next(
        (
            row for row in task.results
            if _web_result_index(row) == item_index
        ),
        None,
    )
    if result is not None:
        return "failed" if result.get("error") else "succeeded"
    progress = task.item_progress.get(str(item_index)) or {}
    return "failed" if progress.get("status") == "error" else "missing"


def _build_append_merge_preview(task, incoming_items: list[dict]) -> dict:
    """构造只读合并计划；新批次内部重复仍视为数据错误。"""
    identity_to_indices: dict[str, set[int]] = {}
    for index, item in enumerate(task.items):
        for identity in _dataset_item_keys(item):
            identity_to_indices.setdefault(identity, set()).add(index)

    seen_incoming: set[str] = set()
    duplicate_labels: list[str] = []
    missing_labels: list[str] = []
    entries: list[dict] = []
    conflicts: list[dict] = []
    new_items: list[dict] = []
    for position, item in enumerate(incoming_items):
        identities = _dataset_item_keys(item)
        key = _dataset_item_key(item)
        label = str(item.get("id") or f"第{position + 1}条")
        if not identities or key is None:
            missing_labels.append(label)
            continue
        if identities & seen_incoming:
            duplicate_labels.append(label)
            continue
        seen_incoming.update(identities)

        matched_indices: set[int] = set()
        for identity in identities:
            matched_indices.update(identity_to_indices.get(identity) or set())
        if len(matched_indices) > 1:
            raise HTTPException(
                409,
                f"历史数据中标识 {key} 同时命中多条记录，无法安全自动合并",
            )
        existing_index = next(iter(matched_indices), None)
        entry = {
            "key": key,
            "incoming_position": position,
            "existing_index": existing_index,
        }
        entries.append(entry)
        if existing_index is None:
            new_items.append(_append_new_item_preview(item, position, key))
            continue

        existing_item = task.items[existing_index]
        existing_query = str(
            existing_item.get("query") or existing_item.get("question") or ""
        )
        incoming_query = str(item.get("query") or item.get("question") or "")
        query_match = _normalized_query(existing_query) == _normalized_query(incoming_query)
        evaluation_status = _append_item_evaluation_status(task, existing_index)
        dataset_status = str(existing_item.get("dataset_status") or DATASET_ACTIVE)
        recommended_action = None
        recommendation_reason = "Query 不一致，需要人工确认保留哪一条"
        if query_match and dataset_status == DATASET_EXCLUDED:
            recommended_action = "replace_and_rerun"
            recommendation_reason = "旧题已被排除，建议使用新数据恢复并重新评估"
        elif query_match and evaluation_status in {"failed", "missing"}:
            recommended_action = "replace_and_rerun"
            recommendation_reason = "旧数据评测调用失败或没有结果，建议使用新数据重跑"
        elif query_match:
            recommended_action = "keep_existing"
            recommendation_reason = "旧数据已经正常产出评测结果，建议保留并跳过新数据"
        conflict = {
            **entry,
            "existing_dataset_index": existing_index + 1,
            "existing_id": existing_item.get("id") or f"q{existing_index}",
            "incoming_id": item.get("id") or f"第{position + 1}条",
            "existing_query": existing_query,
            "incoming_query": incoming_query,
            "query_match": query_match,
            "existing_evaluation_status": evaluation_status,
            "existing_dataset_status": dataset_status,
            "recommended_action": recommended_action,
            "recommendation_reason": recommendation_reason,
        }
        conflicts.append(conflict)

    if missing_labels:
        raise HTTPException(
            422,
            "追加数据缺少稳定题目标识（index、序号或 id）："
            + "、".join(missing_labels[:10]),
        )
    if duplicate_labels:
        raise HTTPException(
            409,
            "新增数据集内部包含重复题目标识："
            + "、".join(duplicate_labels[:10])
            + (" 等" if len(duplicate_labels) > 10 else ""),
        )

    return {
        "incoming_total": len(incoming_items),
        "new_count": len(entries) - len(conflicts),
        "conflict_count": len(conflicts),
        "recommended_keep_count": sum(
            row["recommended_action"] == "keep_existing" for row in conflicts
        ),
        "recommended_replace_count": sum(
            row["recommended_action"] == "replace_and_rerun" for row in conflicts
        ),
        "unresolved_count": sum(
            row["recommended_action"] is None for row in conflicts
        ),
        "new_items": new_items,
        "conflicts": conflicts,
        "_entries": entries,
    }


def _web_result_index(result: dict) -> int | None:
    try:
        return int(result.get("index"))
    except (TypeError, ValueError):
        return None


def _single_item_evaluation_status(task, item_index: int) -> str:
    result = next(
        (
            row
            for row in task.results
            if _web_result_index(row) == item_index
        ),
        None,
    )
    if result is not None:
        return "failed" if result.get("error") else "succeeded"

    progress = (
        task.item_progress.get(str(item_index))
        or task.item_progress.get(item_index)
        or {}
    )
    progress_status = str(progress.get("status") or "")
    if progress_status == "error":
        return "failed"
    if progress_status == "cancelled" or task.status == "cancelled":
        return "cancelled"
    if progress_status == "running":
        return "running"
    if task.status == "error":
        return "failed"
    return "pending"


def _single_eval_concurrency() -> int:
    """读取单题接口的数据集并发上限，非法值回退为任务类默认值。"""
    defaults = batch_defaults.read_defaults(RUNS_DIR) or batch_defaults.BUILTIN
    try:
        value = int(os.getenv(
            "AUTO_EVAL_SINGLE_CONCURRENCY",
            str(defaults.concurrency),
        ))
    except (TypeError, ValueError):
        value = defaults.concurrency
    return max(1, min(value, 100))


def _sse(event: str, data, *, event_id: int | None = None) -> str:
    id_line = f"id: {event_id}\n" if event_id is not None else ""
    return f"{id_line}event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/config")
def api_config():
    c = cfg()
    return {
        "judges": [
            {
                "name": j.name,
                "display": j.display or j.name,
                "persona": j.persona,
                "enable_web_search": j.enable_web_search,
                "base_url": j.base_url or "",
                "model": j.model,
            }
            for j in c.judges
        ],
        "models": [m.name for m in c.models],
        "rubrics": [d.name for d in c.rubrics],
        "scale": c.rubrics[0].scale if c.rubrics else 5,
        "operation_pipeline": asdict(current_pipeline_config()),
        "operation_batch": api_batch_defaults(),
    }


@app.get("/api/operation/batch-defaults")
def api_batch_defaults() -> dict:
    saved = batch_defaults.read_defaults(RUNS_DIR)
    return {"defaults": (saved or batch_defaults.BUILTIN).model_dump(), "saved": saved is not None}


@app.put("/api/operation/batch-defaults")
def api_save_batch_defaults(req: batch_defaults.BatchDefaults) -> dict:
    try:
        batch_defaults.save_defaults(RUNS_DIR, req)
    except OSError as exc:
        raise HTTPException(500, "批跑默认参数保存失败，请检查服务端目录权限") from exc
    return {"defaults": req.model_dump(), "saved": True}


@app.get("/api/operation/pipeline-config")
def api_operation_pipeline_config():
    return asdict(current_pipeline_config())


@app.get("/api/operation/versions")
def api_operation_versions() -> dict:
    return list_versions()


@app.get("/api/operation/versions/standards/{version}")
def api_operation_standard_details(version: str) -> dict:
    try:
        return standard_details(version)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.put("/api/operation/versions/defaults")
def api_operation_version_defaults(defaults: OperationVersionDefaults) -> dict:
    try:
        saved = save_version_defaults(defaults)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, "无法保存任务类默认版本") from exc
    return {"defaults": saved.model_dump()}


@app.put("/api/operation/pipeline-config")
def api_operation_pipeline_config_save(req: OperationPipelineConfigReq):
    try:
        config = save_pipeline_config(req.model_dump())
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "阶段并发配置保存失败，请检查服务端配置和写入权限") from exc
    refresh_extraction_slots()
    return {"ok": True, "config": asdict(config)}


@app.get("/api/llm-providers")
def api_llm_providers():
    store = _llm_provider_store()
    app_cfg = cfg()
    return {
        "items": store.list_public(app_cfg),
        "default_backend": store.default_public(app_cfg),
    }


@app.post("/api/llm-providers", status_code=201)
def api_llm_provider_create(payload: LLMProviderPayload):
    try:
        provider = _llm_provider_store().create(payload)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"provider": provider}


@app.put("/api/llm-providers/default")
def api_llm_provider_default_update(payload: LLMProviderDefaultPayload):
    try:
        default_backend = _llm_provider_store().set_default(payload, cfg())
    except KeyError as exc:
        raise HTTPException(404, "Provider not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"default_backend": default_backend}


@app.delete("/api/llm-providers/default")
def api_llm_provider_default_delete():
    return {
        "ok": True,
        "cleared": _llm_provider_store().clear_default(),
        "default_backend": None,
    }


@app.put("/api/llm-providers/{provider_id}")
def api_llm_provider_update(provider_id: str, payload: LLMProviderPayload):
    try:
        provider = _llm_provider_store().update(provider_id, payload)
    except KeyError as exc:
        raise HTTPException(404, "Provider not found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"provider": provider}


@app.delete("/api/llm-providers/{provider_id}")
def api_llm_provider_delete(provider_id: str):
    try:
        deleted = _llm_provider_store().delete(provider_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not deleted:
        raise HTTPException(404, "Provider not found")
    return {"ok": True}


@app.post("/api/llm-providers/{provider_id}/test")
async def api_llm_provider_test(provider_id: str, req: ProviderTestReq):
    try:
        provider = _llm_provider_store().resolve(provider_id, req.model, cfg())
    except KeyError as exc:
        raise HTTPException(404, "Provider not found") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    started = time.perf_counter()
    client = None
    try:
        client = build_openai_client(
            base_url=provider.base_url,
            api_key=provider.api_key,
            connect_timeout_s=10,
            read_timeout_s=30,
        )
        response = None
        for index, token_budget in enumerate(_PROVIDER_TEST_TOKEN_BUDGETS):
            try:
                response = await stream_chat_completion(
                    client,
                    {
                        "model": provider.model,
                        "messages": [{"role": "user", "content": "请只回复 OK"}],
                        "temperature": 0,
                        "max_tokens": token_budget,
                    },
                    include_usage=False,
                    total_timeout_s=30,
                    max_attempts=1,
                    rate_limit_key=f"provider:{provider.id}",
                    rate_limit_max_requests=provider.rate_limit_requests,
                    rate_limit_window_s=provider.rate_limit_window_s,
                )
                break
            except Exception as exc:
                has_larger_budget = index + 1 < len(_PROVIDER_TEST_TOKEN_BUDGETS)
                if not has_larger_budget or not _provider_test_needs_larger_budget(exc):
                    raise
        if response is None:
            raise RuntimeError("模型连接测试未返回响应")
        answer = str(response.choices[0].message.content or "").strip()
    except Exception as exc:
        message = str(exc).replace(provider.api_key, "***")
        raise HTTPException(
            502,
            f"{type(exc).__name__}: {message[:2000]}",
        ) from exc
    finally:
        if client is not None:
            await client.close()
    return {
        "ok": True,
        "provider_id": provider.id,
        "model": provider.model,
        "latency_s": round(time.perf_counter() - started, 3),
        "response": answer[:500],
    }


@app.get("/api/knowledge/operation")
def api_operation_knowledge():
    store = _operation_knowledge_store()
    published = store.published()
    draft = store.draft()
    effective = draft or published
    return {
        "published": published.model_dump(mode="json"),
        "draft": effective.model_dump(mode="json"),
        "has_unpublished_changes": draft is not None,
        "prompt_preview": render_expert_knowledge(effective),
    }


@app.put("/api/knowledge/operation/draft")
def api_save_operation_knowledge_draft(knowledge: ExpertKnowledgeBase):
    saved = _operation_knowledge_store().save_draft(knowledge)
    return {
        "ok": True,
        "draft": saved.model_dump(mode="json"),
        "prompt_preview": render_expert_knowledge(saved),
    }


@app.delete("/api/knowledge/operation/draft")
def api_discard_operation_knowledge_draft():
    store = _operation_knowledge_store()
    store.discard_draft()
    published = store.published()
    return {
        "ok": True,
        "draft": published.model_dump(mode="json"),
        "prompt_preview": render_expert_knowledge(published),
    }


@app.post("/api/knowledge/operation/publish")
def api_publish_operation_knowledge():
    try:
        published = _operation_knowledge_store().publish()
    except FileNotFoundError as exc:
        raise HTTPException(409, str(exc)) from exc
    # 更新专家知识来源及兼容配置；不可变标准包不受影响。
    _state["cfg"] = load_config(CONFIG_DIR)
    return {
        "ok": True,
        "published": published.model_dump(mode="json"),
        "prompt_preview": render_expert_knowledge(published),
    }


@app.post("/api/parse")
def api_parse(req: ParseReq):
    if req.jsonl:
        items, errs = parse_jsonl(req.jsonl, req.mode)
    elif req.text is not None:
        items, errs = parse_text(req.text, req.mode)
    else:
        raise HTTPException(400, "需提供 text 或 jsonl")
    return {"items": items, "errors": errs, "count": len(items)}


_TABLE_DATASET_SUFFIXES = {".csv", ".xlsx", ".xls", ".xlsm"}
_MAX_TABLE_DATASET_BYTES = 100 * 1024 * 1024


@app.post("/api/operation/import-table")
async def api_import_operation_table(file: UploadFile = File(...)):
    """把 CSV/Excel 转为与任务类 JSONL 相同的标准题目。"""
    filename = Path(file.filename or "dataset").name
    suffix = Path(filename).suffix.lower()
    if suffix not in _TABLE_DATASET_SUFFIXES:
        supported = "、".join(sorted(_TABLE_DATASET_SUFFIXES))
        raise HTTPException(422, f"不支持的表格格式；请选择 {supported}")
    content = await file.read(_MAX_TABLE_DATASET_BYTES + 1)
    if len(content) > _MAX_TABLE_DATASET_BYTES:
        raise HTTPException(413, "表格文件超过 100MB 限制")
    if not content:
        raise HTTPException(422, "表格文件为空")

    try:
        with tempfile.TemporaryDirectory(prefix="auto_eval_table_") as temp_dir:
            temp_root = Path(temp_dir)
            input_path = temp_root / f"input{suffix}"
            output_path = temp_root / "output.jsonl"
            input_path.write_bytes(content)
            result = convert_table(
                input_path,
                input_prefix=Path(filename).stem,
                output_path=output_path,
                sheet="auto",
                project_root=BASE_DIR,
            )
            jsonl = "\n".join(
                json.dumps(row, ensure_ascii=False, allow_nan=False)
                for row in result.rows
            )
    except (FileNotFoundError, ImportError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc

    items, errors = parse_jsonl(jsonl, "operation")
    return {
        "items": items,
        "errors": errors,
        "count": len(items),
        "jsonl": jsonl,
        "warnings": result.warnings,
        "summary": {
            "filename": filename,
            "format": suffix.lstrip(".").upper(),
            "sheet": result.selected_sheet,
            "source_rows": len(result.rows),
            "imported_rows": len(items),
            "warning_rows": len(result.warnings),
            "missing_video_rows": len(result.missing_video_ids),
            "ignored_empty_rows": result.ignored_empty_rows,
            "direct_standard_columns": list(result.direct_standard_columns),
        },
    }


@app.post("/api/operation/comparison/import")
async def api_import_operation_comparison(
    file: UploadFile = File(...), compact: bool = False,
) -> dict:
    """导入已评估的任务类结果集，供独立对比分析使用。"""
    filename = Path(file.filename or "comparison_results").name
    suffix = Path(filename).suffix.lower()
    if suffix not in COMPARISON_IMPORT_SUFFIXES:
        raise HTTPException(422, "仅支持 JSONL、CSV、XLSX、XLS、XLSM")
    content = await file.read(_MAX_TABLE_DATASET_BYTES + 1)
    if len(content) > _MAX_TABLE_DATASET_BYTES:
        raise HTTPException(413, "评估结果文件超过 100MB 限制")
    try:
        source = await run_in_threadpool(import_operation_comparison_file, filename, content)
        summary = await run_in_threadpool(comparison_upload_store.save, source)
        # 旧 API 默认仍返回逐题数据；Web 使用 compact，只保留可复用的引用。
        return summary if compact else {**source, **summary, "warnings": source["warnings"]}
    except (ImportError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/operation/comparison/uploads")
def api_list_comparison_uploads(
    page: int = Query(1, ge=1), page_size: int = Query(10, ge=1, le=50),
) -> dict:
    return comparison_upload_store.list_page(page, page_size)


@app.get("/api/operation/comparison/uploads/{source_id}")
def api_get_comparison_upload(source_id: str) -> dict:
    try:
        return comparison_upload_store.summary(source_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "上传结果集不存在或已删除") from exc


@app.patch("/api/operation/comparison/uploads/{source_id}")
def api_update_comparison_upload(source_id: str, request: ComparisonUploadUpdateReq) -> dict:
    try:
        return comparison_upload_store.update(
            source_id, group_name=request.group_name, note=request.note,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "上传结果集不存在或已删除") from exc


@app.delete("/api/operation/comparison/uploads/{source_id}")
def api_delete_comparison_upload(source_id: str) -> dict:
    try:
        comparison_upload_store.delete(source_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "上传结果集不存在或已删除") from exc
    return {"deleted": True}


@app.post("/api/operation/groups/align")
def api_align_operation_groups(req: OperationGroupsAlignReq):
    if len(req.groups) < 2:
        raise HTTPException(422, "任务类多组评估至少需要两个实验组")
    group_ids = [group.group_id.strip() for group in req.groups]
    if any(not group_id for group_id in group_ids):
        raise HTTPException(422, "group_id 不能为空")
    if len(set(group_ids)) != len(group_ids):
        raise HTTPException(422, "group_id 不能重复")
    group_names = [group.group_name.strip() for group in req.groups]
    if any(not group_name for group_name in group_names):
        raise HTTPException(422, "实验组名称不能为空")
    if len(set(group_names)) != len(group_names):
        raise HTTPException(422, "实验组名称不能重复")
    invalid_roles = [
        group.group_role for group in req.groups
        if group.group_role not in {"control", "experiment"}
    ]
    if invalid_roles:
        raise HTTPException(422, "数据组角色只能是 control 或 experiment")
    parsed_groups: list[dict] = []
    parse_errors: list[str] = []
    for group in req.groups:
        items, errors = parse_jsonl(group.jsonl, "operation")
        parse_errors.extend(
            f"{group.group_name}：{error}" for error in errors
        )
        parsed_groups.append({
            "group_id": group.group_id,
            "group_name": group.group_name,
            "group_role": group.group_role,
            "dataset_name": group.dataset_name,
            "items": items,
        })
    aligned = align_operation_groups(parsed_groups)
    aligned["errors"] = [*parse_errors, *aligned["errors"]]
    return aligned


@app.post("/api/eval")
async def api_eval(req: EvalReq):
    if not req.items:
        raise HTTPException(400, "items 为空")
    if req.mode == "operation":
        from ..operation_conversation import normalize_operation_batch
        try:
            req = req.model_copy(update={"items": normalize_operation_batch(req.items)})
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    elif req.mode in ("single", "fact_check"):
        normalized_items = []
        normalize_item = normalize_fact_check_item if req.mode == "fact_check" else normalize_single_item
        for index, item in enumerate(req.items, start=1):
            try:
                normalized_items.append(normalize_item(item))
            except ValueError as exc:
                raise HTTPException(422, f"第 {index} 题：{exc}") from exc
        req = req.model_copy(update={"items": normalized_items})
    if req.mode != "operation" and "execution_mode" in req.options:
        raise HTTPException(422, "分阶段执行模式目前仅支持任务类")
    app_cfg = cfg()
    append_task = None
    if req.submit_mode == "append":
        if req.mode != "operation":
            raise HTTPException(422, "目前仅任务类（录屏）支持追加评估")
        if not req.task_id.strip():
            raise HTTPException(422, "追加评估必须指定 task_id")
        task_id = _validate_external_task_id(req.task_id)
        append_task = get_task(task_id)
        if append_task is None:
            raise HTTPException(404, "目标历史评估集不存在")
        if append_task.mode != req.mode:
            raise HTTPException(409, "目标历史评估集的评测模式不一致")
        if append_task.options.get("execution_mode") == "extract_only":
            raise HTTPException(409, "只抽帧任务请复用抽帧新建评估，不追加评估结果到原任务")
        if (append_task.options or {}).get("operation_layout") == "multi_group":
            raise HTTPException(409, "任务类多组评估暂不支持分段追加")
        if append_task.status in {"pending", "running", "rerunning"}:
            raise HTTPException(409, "目标历史评估集正在运行，请完成或中断后再追加")
        if append_task.execution is not None and not append_task.execution.done():
            raise HTTPException(409, "目标历史评估集已有执行中的操作")
        if any(
            not execution.done()
            for execution in append_task.item_executions.values()
        ):
            raise HTTPException(409, "目标历史评估集仍有单题任务在执行")
        append_options = dict(append_task.options or {})
        if (
            "keyframe_version" in req.options
            and canonical_keyframe_version(req.options["keyframe_version"])
            != canonical_keyframe_version(append_options.get("keyframe_version"))
        ) or (
            "standard_version" in req.options
            and req.options["standard_version"] != append_options.get("standard_version")
        ):
            raise HTTPException(422, "追加必须沿用原版本；如需切换版本，请新建任务")
        for key in (
            "concurrency", "eval_timeout_s", "eval_timeout",
            "request_rate_limit",
        ):
            if key in req.options:
                append_options[key] = req.options[key]
        requested_options = _with_operation_eval_persona(
            app_cfg,
            req.mode,
            append_options,
        )
    else:
        if req.task_id.strip():
            raise HTTPException(422, "新建评估不能指定 task_id")
        requested_options = _with_operation_eval_persona(
            app_cfg,
            req.mode,
            {key: value for key, value in req.options.items() if key != "evaluation_snapshot"},
        )
    _validate_eval_request(
        req.model_copy(update={"options": requested_options}),
        app_cfg,
    )
    try:
        if req.mode == "operation" and append_task is None:
            requested_options = pin_operation_versions(requested_options)
        task_options, runtime_cfg = _normalize_eval_options(
            app_cfg,
            requested_options,
        )
        runtime_cfg = _with_search_provider_config(req.mode, task_options, runtime_cfg)
    except KeyError as exc:
        raise HTTPException(422, f"Provider 不存在：{exc.args[0]}") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    if req.mode == "operation":
        try:
            validate_conversation_snapshot(req.items, task_options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    if append_task is None:
        task = new_task(
            req.mode,
            req.items,
            task_options,
            dataset_name=req.dataset_name.strip(),
        )

        async def _start_later():
            # 先把 task_id 响应给前端，再启动可能较重的评估任务；
            # 避免后台裁判/工具调用抢占事件循环，导致 /api/eval 本身迟迟不返回。
            await asyncio.sleep(0.05)
            await run_eval(task, runtime_cfg)

        execution = asyncio.create_task(_start_later())
        action = "created"
        item_indices = list(range(len(task.items)))
    else:
        task = append_task
        merge_preview = _build_append_merge_preview(task, req.items)
        public_preview = {
            key: value
            for key, value in merge_preview.items()
            if not key.startswith("_")
        }
        if req.conflict_policy == "preview":
            return {
                "task_id": task.id,
                **batch_run_state(task.status, task.items, task.results),
                "action": "preview",
                "dataset_size": active_total(task.items),
                "merge_preview": public_preview,
            }

        conflicts = merge_preview["conflicts"]
        if req.conflict_policy == "reject" and conflicts:
            labels = [str(row["key"]) for row in conflicts]
            raise HTTPException(
                409,
                "追加数据包含历史重复题目："
                + "、".join(labels[:10])
                + (" 等" if len(labels) > 10 else ""),
            )
        resolutions: dict[str, str] = {}
        if req.conflict_policy == "smart":
            unresolved = [
                row for row in conflicts if row["recommended_action"] is None
            ]
            if unresolved:
                labels = "、".join(str(row["key"]) for row in unresolved[:10])
                raise HTTPException(
                    409,
                    f"以下重复题目的 Query 不一致，需要人工选择：{labels}",
                )
            resolutions = {
                str(row["key"]): str(row["recommended_action"])
                for row in conflicts
            }
        elif req.conflict_policy == "resolve":
            missing_resolutions = [
                str(row["key"])
                for row in conflicts
                if str(row["key"]) not in req.conflict_resolutions
            ]
            if missing_resolutions:
                raise HTTPException(
                    422,
                    "以下重复题目尚未选择保留策略："
                    + "、".join(missing_resolutions[:10]),
                )
            resolutions = dict(req.conflict_resolutions)

        from ..operation_conversation import validate_round_prefixes
        prospective = list(task.items)
        for entry in merge_preview["_entries"]:
            incoming_item = req.items[int(entry["incoming_position"])]
            existing_index = entry["existing_index"]
            if existing_index is None:
                prospective.append(incoming_item)
            elif resolutions.get(str(entry["key"]), "keep_existing") != "keep_existing":
                prospective[existing_index] = incoming_item
        try:
            validate_round_prefixes(prospective)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        _ensure_dataset_tracking(task)
        batch_no = max(
            [int(batch.get("batch_no") or 0) for batch in task.dataset_batches],
            default=0,
        ) + 1
        segment_no = batch_no
        source_dataset_name = req.dataset_name.strip() or f"追加批次{segment_no}"
        batch_id = f"batch-{uuid.uuid4().hex[:8]}"
        append_id = f"append-{uuid.uuid4().hex[:8]}"
        previous_state = {
            "items": list(task.items),
            "results": list(task.results),
            "item_progress": dict(task.item_progress),
            "progress_events": dict(task.progress_events),
            "done_total": task.done_total,
            "summary": task.summary,
            "options": task.options,
            "status": task.status,
            "error": task.error,
            "finished_at": task.finished_at,
            "dataset_batches": list(task.dataset_batches),
            "dataset_change_log": list(task.dataset_change_log),
        }
        item_indices: list[int] = []
        inserted_indices: list[int] = []
        replaced_indices: list[int] = []
        skipped_keys: list[str] = []
        replacement_backups: list[dict] = []
        for entry in merge_preview["_entries"]:
            position = int(entry["incoming_position"])
            existing_index = entry["existing_index"]
            previous_revision = (
                int(task.items[existing_index].get("dataset_revision") or 1)
                if existing_index is not None else 0
            )
            incoming = tracked_item(
                {
                    **req.items[position],
                    "evaluation_segment_no": segment_no,
                    "evaluation_source_dataset": source_dataset_name,
                },
                batch_id=batch_id,
                revision=previous_revision + 1,
            )
            if existing_index is None:
                new_index = len(task.items)
                task.items.append(incoming)
                inserted_indices.append(new_index)
                item_indices.append(new_index)
                _dataset_change(
                    task,
                    action="add",
                    item_index=new_index,
                    batch_id=batch_id,
                )
                continue
            action = resolutions.get(str(entry["key"]), "keep_existing")
            if action == "keep_existing":
                skipped_keys.append(str(entry["key"]))
                continue
            previous_result = next(
                (
                    deepcopy(row) for row in task.results
                    if _web_result_index(row) == existing_index
                ),
                None,
            )
            replacement_backups.append({
                "item_index": existing_index,
                "before_item": deepcopy(task.items[existing_index]),
                "before_result": previous_result,
                "before_progress": deepcopy(
                    task.item_progress.get(str(existing_index))
                    or task.item_progress.get(existing_index)
                ),
                "before_progress_events": deepcopy(
                    task.progress_events.get(str(existing_index))
                    or task.progress_events.get(existing_index)
                    or []
                ),
            })
            task.items[existing_index] = incoming
            replaced_indices.append(existing_index)
            item_indices.append(existing_index)
            _dataset_change(
                task,
                action="replace",
                item_index=existing_index,
                batch_id=batch_id,
                details={
                    "before_revision": previous_revision,
                    "after_revision": previous_revision + 1,
                },
            )

        replaced_set = set(replaced_indices)
        if replaced_set:
            task.results = [
                row for row in task.results
                if _web_result_index(row) not in replaced_set
            ]
            for index in replaced_set:
                task.item_progress.pop(str(index), None)
                task.item_progress.pop(index, None)
                task.progress_events.pop(str(index), None)
                task.progress_events.pop(index, None)
            task.done_total = active_result_count(task.items, task.results)

        merge_summary = {
            "incoming_count": len(req.items),
            "inserted_count": len(inserted_indices),
            "replaced_count": len(replaced_indices),
            "skipped_count": len(skipped_keys),
            "conflict_count": len(conflicts),
        }
        batch_record = {
            "batch_id": batch_id,
            "batch_no": batch_no,
            "kind": "append",
            "append_id": append_id,
            "source_dataset_name": source_dataset_name,
            "imported_at": time.time(),
            "row_count": len(req.items),
            "inserted_count": len(inserted_indices),
            "replaced_count": len(replaced_indices),
            "skipped_count": len(skipped_keys),
            "inserted_item_indices": inserted_indices,
            "replaced_item_indices": replaced_indices,
            "skipped_item_keys": skipped_keys,
            "status": "active",
            "base_status": previous_state["status"],
            "base_error": previous_state["error"],
        }
        artifact_references: list[str] = []
        try:
            batch_record["snapshot_path"] = save_dataset_batch_snapshot(
                task,
                batch_id=batch_id,
                batch_no=batch_no,
                kind="append",
                source_name=source_dataset_name,
                items=req.items,
            )
            artifact_references.append(batch_record["snapshot_path"])
            if inserted_indices or replacement_backups:
                batch_record["rollback_path"] = save_dataset_rollback_snapshot(
                    task,
                    batch_id=batch_id,
                    payload={
                        "schema_version": 1,
                        "task_id": task.id,
                        "batch_id": batch_id,
                        "inserted_item_indices": inserted_indices,
                        "replacements": replacement_backups,
                    },
                )
                artifact_references.append(batch_record["rollback_path"])
        except (OSError, TypeError, ValueError) as exc:
            task.items = previous_state["items"]
            task.results = previous_state["results"]
            task.item_progress = previous_state["item_progress"]
            task.progress_events = previous_state["progress_events"]
            task.done_total = previous_state["done_total"]
            task.dataset_batches = previous_state["dataset_batches"]
            task.dataset_change_log = previous_state["dataset_change_log"]
            raise HTTPException(
                500,
                f"追加数据归档失败，未修改历史评估集：{type(exc).__name__}: {exc}",
            ) from exc
        task.dataset_batches.append(batch_record)
        if not item_indices:
            finished_at = datetime.now().timestamp()
            completed_attempt = {
                "append_id": append_id,
                "segment_no": segment_no,
                "source_dataset_name": source_dataset_name,
                "batch_id": batch_id,
                "item_indices": [],
                "inserted_item_indices": [],
                "replaced_item_indices": [],
                "skipped_item_keys": skipped_keys,
                "total": 0,
                "done": 0,
                "status": "done",
                "started_at": finished_at,
                "finished_at": finished_at,
                "duration_s": 0.0,
                **merge_summary,
            }
            task.append_history.append(completed_attempt)
            if not save_task(task):
                task.append_history.pop()
                task.dataset_batches = previous_state["dataset_batches"]
                task.dataset_change_log = previous_state["dataset_change_log"]
                for reference in artifact_references:
                    path = dataset_artifact_path(reference)
                    if path:
                        path.unlink(missing_ok=True)
                raise HTTPException(500, "追加记录写入历史快照失败")
            return {
                "task_id": task.id,
                **batch_run_state(task.status, task.items, task.results),
                "action": "skipped",
                "item_indices": [],
                "dataset_size": active_total(task.items),
                "append_id": append_id,
                "merge_summary": merge_summary,
            }

        task.options = task_options
        task.status = "running"
        task.error = None
        task.finished_at = None
        task.summary = {}
        task.active_append = {
            "append_id": append_id,
            "batch_id": batch_id,
            "segment_no": segment_no,
            "source_dataset_name": source_dataset_name,
            "item_indices": item_indices,
            "inserted_item_indices": inserted_indices,
            "replaced_item_indices": replaced_indices,
            "skipped_item_keys": skipped_keys,
            "total": len(item_indices),
            "done": 0,
            "status": "starting",
            "started_at": datetime.now().timestamp(),
            "base_duration_s": float(task.duration_s or 0.0),
            "base_status": previous_state["status"],
            "base_error": previous_state["error"],
            "judge_backend": dict(task_options.get("judge_backend") or {}),
            "request_rate_limit": dict(
                task_options.get("request_rate_limit") or {}
            ),
            "concurrency": task_options.get("concurrency"),
            "eval_timeout_s": (
                task_options.get("eval_timeout_s")
                or task_options.get("eval_timeout")
            ),
            **merge_summary,
        }
        if not save_task(task):
            task.items = previous_state["items"]
            task.results = previous_state["results"]
            task.item_progress = previous_state["item_progress"]
            task.progress_events = previous_state["progress_events"]
            task.done_total = previous_state["done_total"]
            task.summary = previous_state["summary"]
            task.active_append = None
            task.options = previous_state["options"]
            task.status = previous_state["status"]
            task.error = previous_state["error"]
            task.finished_at = previous_state["finished_at"]
            task.dataset_batches = previous_state["dataset_batches"]
            task.dataset_change_log = previous_state["dataset_change_log"]
            for reference in artifact_references:
                path = dataset_artifact_path(reference)
                if path:
                    path.unlink(missing_ok=True)
            raise HTTPException(500, "追加数据写入历史快照失败，未启动评估")
        execution = asyncio.create_task(run_append(task, runtime_cfg, item_indices))
        action = "appended"
    task.execution = execution

    def clear_execution(finished: asyncio.Task) -> None:
        if task.execution is finished:
            task.execution = None

    execution.add_done_callback(clear_execution)
    run_state = batch_run_state(task.status, task.items, task.results)
    return {
        "task_id": task.id,
        **run_state,
        "action": action,
        "item_indices": item_indices,
        "dataset_size": active_total(task.items),
        "operation_versions": {
            key: task.options[key] for key in ("keyframe_version", "standard_version") if key in task.options
        },
        **({"version_info": task.options.get("version_info", {})} if task.mode == "operation" else {}),
        "append_id": (task.active_append or {}).get("append_id"),
        "merge_summary": merge_summary if append_task is not None else None,
    }


@app.post("/api/eval/single", status_code=202)
async def api_eval_single(req: SingleEvalReq):
    """向任务类数据集新增或覆盖一题，并且只评估这一个题目。"""
    task_id = _validate_external_task_id(req.task_id)
    item = _normalize_single_operation_item(req.item)
    app_cfg = cfg()
    judge_name = _terminal_user_judge_name(app_cfg)
    single_concurrency = _single_eval_concurrency()
    dataset_name = req.dataset_name.strip()
    task = get_task(task_id)
    rerun_attempt = None
    if task is not None:
        try:
            validate_conversation_snapshot([item], task.options)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    if task is None:
        try:
            saved_batch = batch_defaults.read_defaults(RUNS_DIR)
            options = pin_operation_versions({
                **(saved_batch.model_dump() if saved_batch else {}),
                "judges": [judge_name], "concurrency": single_concurrency, "submission_source": "single_api",
            })
            validate_conversation_snapshot([item], options)
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
        task = new_task(
            "operation",
            [item],
            options,
            dataset_name=dataset_name or task_id,
            task_id=task_id,
        )
        item_index = 0
        action = "created"
    else:
        if task.mode != "operation":
            raise HTTPException(409, "task_id 已属于其他评测模式，不能作为任务类数据集写入")
        if task.execution is not None and not task.execution.done():
            raise HTTPException(409, "当前数据集正在执行 Web 批跑或重跑，暂不能接口写入")
        if (
            task.status in {"pending", "running", "rerunning"}
            and not task.item_executions
        ):
            raise HTTPException(409, "当前数据集存在非接口评估任务，暂不能接口写入")

        item_id = item["id"]
        active = task.item_executions.get(item_id)
        if active is not None and not active.done():
            raise HTTPException(409, f"当前数据集的 {item_id} 仍在评估中，请完成后再提交")

        item_index = next(
            (
                index
                for index, existing in enumerate(task.items)
                if str(existing.get("id") or "") == item_id
            ),
            None,
        )
        from ..operation_conversation import validate_round_prefixes
        prospective = [existing for index, existing in enumerate(task.items) if index != item_index] + [item]
        try:
            validate_round_prefixes(prospective)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if item_index is None:
            task.items.append(item)
            item_index = len(task.items) - 1
            action = "appended"
        else:
            previous_result = next(
                (
                    result
                    for result in task.results
                    if _web_result_index(result) == item_index
                ),
                None,
            )
            task.results = [
                result
                for result in task.results
                if _web_result_index(result) != item_index
            ]
            task.done_total = len({
                index
                for result in task.results
                if (index := _web_result_index(result)) is not None
            })
            task.items[item_index] = item
            action = "overwritten"
            attempt_numbers = [
                int(attempt.get("attempt_no") or 0)
                for attempt in [
                    *task.rerun_history,
                    *task.single_api_attempts.values(),
                ]
            ]
            attempt_no = max(attempt_numbers, default=0) + 1
            rerun_attempt = {
                "attempt_id": f"rerun-{attempt_no}-{uuid.uuid4().hex[:8]}",
                "attempt_no": attempt_no,
                "item_indices": [item_index],
                "total": 1,
                "done": 0,
                "status": "running",
                "base_status": (
                    task.status
                    if task.status in {"done", "error", "cancelled"}
                    else "done"
                ),
                "started_at": datetime.now().timestamp(),
                "items": [],
                "_previous_result": previous_result,
            }
            task.single_api_attempts[item_id] = rerun_attempt

    # 接口和 Web 任务类统一使用终端用户裁判；其余已有运行参数保持不变。
    single_options = {
        **task.options,
        "judges": [judge_name],
        "concurrency": single_concurrency,
        "submission_source": "single_api",
    }
    try:
        task.options, runtime_cfg = _normalize_eval_options(
            app_cfg,
            single_options,
        )
    except KeyError as exc:
        raise HTTPException(422, f"Provider 不存在：{exc.args[0]}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if dataset_name:
        task.dataset_name = dataset_name
    task.status = "running"
    task.error = None
    if not save_task(task):
        raise HTTPException(500, "单题已写入内存，但历史快照保存失败")

    item_id = item["id"]
    execution = asyncio.create_task(
        run_single_api_item(
            task,
            runtime_cfg,
            item_index,
            item_id,
            rerun=rerun_attempt,
        ),
    )
    task.item_executions[item_id] = execution
    run_state = batch_run_state(task.status, task.items, task.results)
    return {
        "task_id": task.id,
        "id": item_id,
        "status": "success",
        "evaluation_status": run_state["status"],
        "progress": run_state["progress"],
        "processed": run_state["processed"],
        "total": run_state["total"],
        "action": action,
        "dataset_size": active_total(task.items),
    }


@app.get("/api/eval/single")
def api_eval_single_result(task_id: str, id: str, event: int = 0):
    """查询一题的最新任务类结果，并按需返回 Web 日志进度。"""
    if event < -1:
        raise HTTPException(422, "event 必须为 -1、0 或正整数")

    task = get_task(task_id)
    if task is None:
        raise HTTPException(404, "task or item not found")
    if task.mode != "operation":
        raise HTTPException(409, "task_id 不属于任务类（录屏）数据集")

    item_index = next(
        (
            index
            for index, item in enumerate(task.items)
            if str(item.get("id") or "") == id
        ),
        None,
    )
    if item_index is None:
        raise HTTPException(404, "task or item not found")

    response = {
        "task_id": task.id,
        "dataset_name": task.dataset_name,
        "id": id,
        "evaluation_status": _single_item_evaluation_status(task, item_index),
        "result": operation_item_result_row(
            task_to_snapshot(task),
            item_index,
        ),
    }
    if event != 0:
        events = list(
            task.progress_events.get(str(item_index))
            or task.progress_events.get(item_index)
            or []
        )
        response["progress_events"] = events if event == -1 else events[:event]
    return response


@app.post("/api/operation/prepare")
async def api_prepare_operation(req: OperationPrepareReq):
    """批量准备本地/远程任务视频，复用阶段资源上限，逐条隔离错误。"""
    if not req.items:
        raise HTTPException(400, "items 为空")
    from ..operation_conversation import normalize_operation_batch
    try:
        version = get_keyframe_version(
            req.keyframe_version if req.keyframe_version is not None else current_version_defaults().keyframe_version,
        )
        req = req.model_copy(update={"items": normalize_operation_batch(req.items)})
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    concurrency = max(1, min(int(req.concurrency or 2), 8))
    semaphore = asyncio.Semaphore(concurrency)

    async def prepare_one(index: int, item: dict) -> tuple[int, dict | None, str | None]:
        async with semaphore:
            try:
                if item.get("input_error"):
                    raise ValueError(item["input_error"])
                prepared = await _prepare_operation_item(item, keyframe_version=version.id)
                return index, prepared, None
            except Exception as exc:
                line = item.get("source_line") or index + 1
                item_id = item.get("id") or f"第 {line} 行"
                return index, None, f"{item_id}：{exc}"

    prepared_rows = await asyncio.gather(*[
        prepare_one(index, item) for index, item in enumerate(req.items)
    ])
    prepared_items: list[dict] = []
    errors: list[str] = []
    for _, item, error in sorted(prepared_rows, key=lambda row: row[0]):
        if item is not None:
            prepared_items.append(item)
        if error:
            errors.append(error)
    return {
        "items": prepared_items,
        "errors": errors,
        "count": len(prepared_items),
        "failed": len(errors),
    }

@app.post("/api/upload/video")
async def api_upload_video(
    file: UploadFile = File(...), mode: Mode = "operation", keyframe_version: str | None = None,
):
    """上传视觉评估录屏；富内容模式延迟到开始评估时使用专用参数抽帧。"""
    try:
        version = (
            get_keyframe_version(keyframe_version if keyframe_version is not None else current_version_defaults().keyframe_version)
            if mode == "operation" else None
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise HTTPException(413, "视频过大，限制 ≤20MB")
    video_dir = RUNS_DIR / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename or "v.mp4").suffix.lower() or ".mp4"
    video_path = video_dir / f"{video_id}{suffix}"
    video_path.write_bytes(data)
    if mode == "rich_content":
        duration = await asyncio.to_thread(probe_duration, video_path)
        return {
            "video_id": video_id,
            "video_path": str(video_path),
            "frames": [],
            "frame_count": 0,
            "duration": round(duration, 2),
        }
    frame_dir = video_dir / f"{video_id}_frames"

    def prepare_upload() -> tuple[float, list]:
        extract = extract_visual_keyframes if version is None else version.extract_configured
        return probe_duration(video_path), extract(video_path, frame_dir)

    duration, frames = await run_video_preparation(
        prepare_upload, operation_pipeline=mode == "operation",
    )
    return {
        "video_id": video_id,
        "video_path": str(video_path),
        "frames": [str(f) for f in frames],
        "frame_count": len(frames),
        "duration": round(duration, 2),
    }


@app.post("/api/upload/query-image")
async def api_upload_query_image(file: UploadFile = File(...)):
    """上传一张随 Query 提供的原始用户图片；模型调用时才编码为 data URL。"""
    suffix = Path(file.filename or "query-image").suffix.lower()
    if suffix not in QUERY_IMAGE_EXTENSIONS:
        supported = "、".join(sorted(QUERY_IMAGE_EXTENSIONS))
        raise HTTPException(422, f"不支持的图片格式；请选择 {supported}")
    data = await file.read(MAX_QUERY_IMAGE_BYTES + 1)
    if len(data) > MAX_QUERY_IMAGE_BYTES:
        raise HTTPException(413, "用户输入图片超过 10MB 限制")
    if not data:
        raise HTTPException(422, "用户输入图片为空")
    image_dir = RUNS_DIR / "uploads" / "query_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{uuid.uuid4().hex[:16]}{suffix}"
    image_path.write_bytes(data)
    try:
        resolved = resolve_operation_query_image_path(
            str(image_path),
            base_dir=BASE_DIR,
        )
        from PIL import Image

        with Image.open(resolved) as image:
            width, height = image.size
    except ValueError as exc:
        image_path.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    return {
        "query_image_path": str(resolved),
        "filename": Path(file.filename or resolved.name).name,
        "width": width,
        "height": height,
        "size": len(data),
    }


@app.get("/api/eval/{task_id}/stream")
async def api_stream(
    task_id: str,
    after: int | None = None,
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    task = get_task(task_id)
    if not task:
        raise HTTPException(404, "task not found")
    event_queue = task.subscribe()

    header_cursor: int | None = None
    try:
        header_cursor = int(last_event_id) if last_event_id else None
    except (TypeError, ValueError):
        header_cursor = None
    cursors = [cursor for cursor in (after, header_cursor) if cursor is not None]
    replay_after = max(cursors) if cursors else None

    async def event_gen():
        try:
            # 先回放任务级状态，新标签页无需等待下一条结果即可
            # 显示“评估中 done/total”。
            run_state = batch_run_state(task.status, task.items, task.results)
            yield _sse(
                "task_state",
                {
                    **run_state,
                    "started_at": task.started_at,
                    "finished_at": task.finished_at,
                    "duration_s": task.elapsed_s(),
                    "error": task.error,
                    "active_rerun": task.active_rerun,
                    "active_append": task.active_append,
                    "run_kind": (
                        "rerun" if task.status == "rerunning"
                        else "append" if task.active_append
                        else "initial"
                    ),
                    "rerun_progress": (task.active_rerun or {}).get("done"),
                    "rerun_total": (task.active_rerun or {}).get("total"),
                },
            )
            delivered_cursor = max(0, replay_after or 0)
            terminal_replayed = False
            if replay_after is None:
                # 兼容旧客户端：没有事件游标时仍回放完整页面状态。
                for item_events in list(task.progress_events.values()):
                    for progress_event in item_events:
                        progress_index = _web_result_index(progress_event)
                        if (
                            progress_index is not None
                            and 0 <= progress_index < len(task.items)
                            and not is_item_active(task.items[progress_index])
                        ):
                            continue
                        yield _sse("progress_event", progress_event)
                for progress_item in list(task.item_progress.values()):
                    progress_index = _web_result_index(progress_item)
                    if (
                        progress_index is not None
                        and 0 <= progress_index < len(task.items)
                        and not is_item_active(task.items[progress_index])
                    ):
                        continue
                    yield _sse("item_progress", progress_item)
                for result in list(task.results):
                    result_index = _web_result_index(result)
                    if (
                        result_index is not None
                        and 0 <= result_index < len(task.items)
                        and not is_item_active(task.items[result_index])
                    ):
                        continue
                    yield _sse(
                        "result",
                        {
                            "progress": active_result_count(task.items, task.results),
                            "total": active_total(task.items),
                            "result": result,
                        },
                    )
            else:
                # 新页面先加载快照，SSE 只补发快照游标之后的增量事件。
                # 先订阅再复制日志，队列中的重复事件由 cursor 去重。
                for message in list(task.event_log):
                    cursor = int(message.get("cursor") or 0)
                    if cursor <= delivered_cursor:
                        continue
                    yield _sse(
                        message["event"],
                        message["data"],
                        event_id=cursor,
                    )
                    delivered_cursor = cursor
                    terminal_replayed = message["event"] in {
                        "done", "error", "cancelled", "rerun_done", "rerun_cancelled",
                    }

            if task.status in {"done", "error", "cancelled"}:
                if not terminal_replayed:
                    if task.status == "done":
                        terminal_state = batch_run_state(
                            task.status, task.items, task.results,
                        )
                        yield _sse(
                            "done",
                            {
                                **terminal_state,
                                "summary": task.summary,
                                "duration_s": task.duration_s,
                            },
                            event_id=task.event_cursor or None,
                        )
                    elif task.status == "error":
                        terminal_state = batch_run_state(
                            task.status, task.items, task.results,
                        )
                        yield _sse(
                            "error",
                            {
                                **terminal_state,
                                "message": task.error,
                                "duration_s": task.duration_s,
                            },
                            event_id=task.event_cursor or None,
                        )
                    else:
                        terminal_state = batch_run_state(
                            task.status, task.items, task.results,
                        )
                        yield _sse(
                            "cancelled",
                            {
                                **terminal_state,
                                "message": task.error or "任务已中断",
                                "duration_s": task.duration_s,
                            },
                            event_id=task.event_cursor or None,
                        )
                return
            # 每个 SSE 连接使用独立队列，刷新或多标签页不会互相抢事件。
            while True:
                try:
                    msg = await asyncio.wait_for(event_queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # 注释心跳不会触发前端事件，但可防止端口转发/代理断开空闲流。
                    yield ": keep-alive\n\n"
                    continue
                cursor = int(msg.get("cursor") or 0)
                if cursor and cursor <= delivered_cursor:
                    continue
                yield _sse(
                    msg["event"],
                    msg["data"],
                    event_id=cursor or None,
                )
                delivered_cursor = max(delivered_cursor, cursor)
                if msg["event"] in (
                    "done", "error", "cancelled", "rerun_done", "rerun_cancelled",
                ):
                    break
        finally:
            task.unsubscribe(event_queue)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/history")
def api_history(
    limit: int = 50,
    page: int | None = None,
    page_size: int | None = None,
    mode: Mode | None = None,
):
    prune_task_cache()
    filters = {"mode": mode} if mode is not None else {}
    if page_size is not None:
        safe_page = max(1, int(page or 1))
        safe_size = max(1, min(int(page_size), 100))
        rows, history_total = list_snapshots_page(safe_page, safe_size, **filters)
        response_page_size = safe_size
    else:
        rows = list_snapshots(limit=limit, **filters)
        history_total = len(rows)
        response_page_size = len(rows)
    for row in rows:
        live = get_live_task(str(row.get("task_id") or ""))
        if live is None:
            continue
        run_state = batch_run_state(live.status, live.items, live.results)
        live_progress = int(run_state["progress"])
        if not live.results:
            live_progress = min(
                max(live_progress, int(live.done_total or 0)),
                int(run_state["total"]),
            )
        row.update({
            "status": run_state["status"],
            **operation_history_versions(live.mode, live.options, live.results),
            "total": run_state["total"],
            "done": live_progress,
            "processed": run_state["processed"],
            "started_at": live.started_at,
            "finished_at": live.finished_at,
            "duration_s": live.elapsed_s(),
            "error": live.error,
            "active_rerun": live.active_rerun,
            "rerun_count": len(live.rerun_history),
            "active_append": live.active_append,
            "append_count": len(live.append_history),
            "excluded_count": len(live.items) - active_total(live.items),
            "dataset_batch_count": len(live.dataset_batches),
        })
    return {
        "items": rows,
        "total": history_total,
        "page": max(1, int(page or 1)),
        "page_size": response_page_size,
    }


@app.get("/api/history/{task_id}")
def api_history_detail(task_id: str, compact: bool = False):
    task = get_live_task(task_id)
    if task is None:
        # 查看旧历史只临时反序列化，不把完整任务永久放入全局缓存。
        task = get_task(task_id, cache=False)
    if task:
        # 先读游标再构建快照：两者之间产生的事件最多重复，
        # 不会因游标超前而丢失。
        event_cursor = task.event_cursor
        payload = snapshot_payload(task_to_snapshot(task), compact=compact)
        payload["event_cursor"] = event_cursor
        return payload
    data = load_snapshot(task_id)
    if not data:
        raise HTTPException(404, "task not found")
    return snapshot_payload(data, compact=compact)


def _operation_history_comparison_payload(
    request: OperationHistoryComparisonReq,
    *,
    include_union_rows: bool = False,
) -> dict:
    task_ids = [str(task_id).strip() for task_id in request.task_ids]
    if not 2 <= len(task_ids) <= 5:
        raise HTTPException(422, "请选择 2～5 个已完成的任务类历史批次")
    if not all(task_ids) or len(set(task_ids)) != len(task_ids):
        raise HTTPException(422, "历史批次不能为空或重复选择")
    if request.baseline_task_id not in task_ids:
        raise HTTPException(422, "对照组必须包含在已选历史批次中")

    batches = []
    for task_id in task_ids:
        live = get_live_task(task_id)
        data = task_to_snapshot(live) if live else load_snapshot(task_id)
        if not data:
            raise HTTPException(404, f"历史任务不存在：{task_id}")
        if data.get("status") != "done":
            raise HTTPException(409, f"只能对比已完成任务：{task_id}")
        try:
            batches.append(operation_comparison_batch(data, include_source_data=include_union_rows))
        except ValueError as exc:
            raise HTTPException(409, f"{task_id}：{exc}") from exc
    try:
        return compare_operation_batches(
            batches,
            baseline_task_id=request.baseline_task_id,
            include_union_rows=include_union_rows,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/operation/history-comparison")
def api_operation_history_comparison(request: OperationHistoryComparisonReq):
    """生成历史任务类批次的确定性配对对比 JSON。"""
    return _operation_history_comparison_payload(request)


@app.post("/api/operation/history-comparison/export")
def api_operation_history_comparison_export(
    request: OperationHistoryComparisonReq,
):
    """导出历史任务类批次对比 XLSX。"""
    payload = _operation_history_comparison_payload(
        request,
        include_union_rows=True,
    )
    content = build_operation_comparison_xlsx(payload)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    baseline_name = _download_stem(
        str(payload.get("baseline_name") or "operation"),
        "operation",
    )
    utf8_name = f"{baseline_name}_history_compare_{timestamp}.xlsx"
    ascii_name = f"operation_history_compare_{timestamp}.xlsx"
    return Response(
        content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_name}"; '
                f"filename*=UTF-8''{quote(utf8_name, safe='')}"
            ),
        },
    )


def _operation_comparison_analysis_payload(
    request: OperationComparisonAnalyzeReq,
    *,
    include_union_rows: bool = False,
    include_report: bool = False,
) -> dict:
    if not 2 <= len(request.sources) <= 5:
        raise HTTPException(422, "请选择 2～5 个任务类评估结果集")
    source_ids = [source.source_id.strip() for source in request.sources]
    if not all(source_ids) or len(set(source_ids)) != len(source_ids):
        raise HTTPException(422, "结果集 source_id 不能为空且不能重复")
    if request.control_source_id not in source_ids:
        raise HTTPException(422, "必须从已选结果集中指定一个对照组")

    batches = []
    for source in request.sources:
        if source.source_type == "history":
            task_id = source.task_id.strip() or source.source_id.strip()
            live = get_live_task(task_id)
            data = task_to_snapshot(live) if live else load_snapshot(task_id)
            if not data:
                raise HTTPException(404, f"历史任务不存在：{task_id}")
            if data.get("status") != "done":
                raise HTTPException(409, f"只能使用已完成任务：{task_id}")
            try:
                batch = operation_comparison_batch(data, include_source_data=include_union_rows)
            except ValueError as exc:
                raise HTTPException(409, f"{task_id}：{exc}") from exc
            batch["task_id"] = source.source_id.strip()
        else:
            try:
                if source.stored or not source.rows:
                    batch = comparison_upload_store.load(source.source_id.strip())
                    batch["dataset_name"] = batch.get("group_name") or batch["dataset_name"]
                else:
                    batch = validate_uploaded_comparison_source(
                        source.model_dump(mode="python")
                    )
            except FileNotFoundError as exc:
                raise HTTPException(404, "上传结果集不存在或已删除，请重新选择或上传") from exc
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        if source.group_name.strip():
            batch["dataset_name"] = source.group_name.strip()
        batches.append(batch)
    try:
        payload = compare_operation_batches(
            batches,
            baseline_task_id=request.control_source_id,
            include_union_rows=include_union_rows,
            scope=request.scope,
        )
        if include_report:
            payload["report"] = build_comparison_report(batches, payload)
            alternate_scope = "common_decidable" if request.scope == "all_valid" else "all_valid"
            alternate = compare_operation_batches(
                batches, baseline_task_id=request.control_source_id, scope=alternate_scope,
            )
            alternate_report = build_comparison_report(batches, alternate)
            # 两种口径共用一份 Case 池，仅保存统计与配对索引。
            def report_view(report):
                return {
                    "groups": [{k: v for k, v in group.items() if k != "cases"}
                               for group in report["groups"]],
                    "pairs": report["pairs"],
                    "all_groups_common_valid_count": report["all_groups_common_valid_count"],
                }
            payload["report"]["views"] = {
                request.scope: report_view(payload["report"]),
                alternate_scope: report_view(alternate_report),
            }
            payload["comparison_views"] = {
                request.scope: {k: v for k, v in payload.items() if k != "report"},
                alternate_scope: alternate,
            }
        return payload
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/operation/comparison/analyze")
def api_operation_comparison_analyze(request: OperationComparisonAnalyzeReq):
    """对历史任务和上传结果集进行混合对比分析。"""
    return _operation_comparison_analysis_payload(request, include_report=True)


@app.post("/api/operation/comparison/export")
def api_operation_comparison_export(
    request: OperationComparisonAnalyzeReq,
    format: Literal["xlsx", "html"] = "xlsx",
):
    """导出独立任务类对比分析报告。"""
    payload = _operation_comparison_analysis_payload(
        request,
        include_union_rows=format == "xlsx",
        include_report=format == "html",
    )
    content = (
        build_operation_report_html(payload["report"])
        if format == "html" else build_operation_comparison_xlsx(payload)
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    control_name = _download_stem(
        str(payload.get("baseline_name") or "operation"),
        "operation",
    )
    utf8_name = f"{control_name}_comparison_{timestamp}.{format}"
    ascii_name = f"operation_comparison_{timestamp}.{format}"
    return Response(
        content,
        media_type=(
            "text/html" if format == "html"
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ),
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_name}"; '
                f"filename*=UTF-8''{quote(utf8_name, safe='')}"
            ),
        },
    )


@app.delete("/api/history/{task_id}")
def api_history_delete(task_id: str):
    live = get_live_task(task_id)
    if live is not None and live.status in {"pending", "running", "rerunning"}:
        raise HTTPException(409, "运行中的任务请先中断，再删除历史记录")
    if not delete_snapshot(task_id):
        raise HTTPException(404, "task not found")
    remove_task(task_id)
    return {"ok": True}


@app.get("/api/eval/{task_id}/dataset")
def api_dataset_maintenance(task_id: str):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    if task.mode != "operation":
        raise HTTPException(422, "目前仅任务类（录屏）支持数据集维护")
    if (task.options or {}).get("operation_layout") == "multi_group":
        raise HTTPException(409, "任务类多组评估暂不支持数据集维护")
    had_batches = bool(task.dataset_batches)
    _ensure_dataset_tracking(task)
    if not had_batches and not save_task(task):
        raise HTTPException(500, "旧任务数据集版本初始化失败")
    return _dataset_maintenance_payload(task)


def _set_dataset_item_status(
    task_id: str,
    req: DatasetItemsActionReq,
    *,
    status: str,
) -> dict:
    task = get_task(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    _assert_dataset_maintenance_available(task)
    _ensure_dataset_tracking(task)
    indices = list(dict.fromkeys(req.item_indices))
    if not indices:
        raise HTTPException(400, "item_indices 为空")
    invalid = [index for index in indices if index < 0 or index >= len(task.items)]
    if invalid:
        raise HTTPException(422, f"无效的数据集索引：{invalid[:10]}")
    if status == DATASET_ACTIVE:
        rolled_back_batch_ids = {
            str(batch.get("batch_id") or "")
            for batch in task.dataset_batches
            if batch.get("status") == "rolled_back"
        }
        blocked = [
            index for index in indices
            if str(task.items[index].get("dataset_source_batch_id") or "")
            in rolled_back_batch_ids
        ]
        if blocked:
            raise HTTPException(
                409,
                "来自已回滚批次的题目不能直接恢复，请重新追加修正后的数据",
            )

    previous_statuses = {
        index: task.items[index].get("dataset_status") or DATASET_ACTIVE
        for index in indices
    }
    previous_log_size = len(task.dataset_change_log)
    previous_summary = task.summary
    previous_done_total = task.done_total
    changed_indices: list[int] = []
    action = "restore" if status == DATASET_ACTIVE else "exclude"
    for index in indices:
        if previous_statuses[index] == status:
            continue
        task.items[index]["dataset_status"] = status
        changed_indices.append(index)
        _dataset_change(
            task,
            action=action,
            item_index=index,
            reason=req.reason,
            details={
                "before_status": previous_statuses[index],
                "after_status": status,
            },
        )
    if not changed_indices:
        return _dataset_maintenance_payload(task)

    refresh_task_summary(task, cfg())
    if not save_task(task):
        for index, previous in previous_statuses.items():
            task.items[index]["dataset_status"] = previous
        del task.dataset_change_log[previous_log_size:]
        task.summary = previous_summary
        task.done_total = previous_done_total
        raise HTTPException(500, "数据集修订保存失败，已撤销本次操作")
    task.publish_nowait("dataset_changed", {
        "action": action,
        "item_indices": changed_indices,
        "active_count": active_total(task.items),
        "excluded_count": len(task.items) - active_total(task.items),
    })
    return _dataset_maintenance_payload(task)


@app.post("/api/eval/{task_id}/dataset/items/exclude")
def api_dataset_items_exclude(task_id: str, req: DatasetItemsActionReq):
    return _set_dataset_item_status(task_id, req, status=DATASET_EXCLUDED)


@app.post("/api/eval/{task_id}/dataset/items/restore")
def api_dataset_items_restore(task_id: str, req: DatasetItemsActionReq):
    return _set_dataset_item_status(task_id, req, status=DATASET_ACTIVE)


@app.post("/api/eval/{task_id}/dataset/batches/{batch_id}/rollback")
def api_dataset_batch_rollback(
    task_id: str,
    batch_id: str,
    req: DatasetBatchRollbackReq,
):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    _assert_dataset_maintenance_available(task)
    _ensure_dataset_tracking(task)
    batch = next(
        (row for row in task.dataset_batches if row.get("batch_id") == batch_id),
        None,
    )
    if batch is None:
        raise HTTPException(404, "追加批次不存在")
    if batch.get("kind") != "append":
        raise HTTPException(409, "初始数据集不能整批回滚")
    if batch.get("status") != "active":
        raise HTTPException(409, "该追加批次已经回滚")
    active_append_batches = [
        row for row in task.dataset_batches
        if row.get("kind") == "append" and row.get("status") == "active"
    ]
    if not active_append_batches or active_append_batches[-1] is not batch:
        raise HTTPException(409, "为避免覆盖后续修订，请从最后一个有效追加批次开始回滚")

    inserted_indices = [int(value) for value in batch.get("inserted_item_indices") or []]
    rollback_data = load_dataset_artifact(batch.get("rollback_path") or "")
    replacements = (
        rollback_data.get("replacements") or []
        if isinstance(rollback_data, dict) else []
    )
    if (inserted_indices or batch.get("replaced_item_indices")) and not isinstance(
        rollback_data, dict,
    ):
        raise HTTPException(409, "该批次缺少回滚资料，未修改当前数据集")

    previous_state = {
        "items": deepcopy(task.items),
        "results": deepcopy(task.results),
        "item_progress": deepcopy(task.item_progress),
        "progress_events": deepcopy(task.progress_events),
        "dataset_batches": deepcopy(task.dataset_batches),
        "dataset_change_log": deepcopy(task.dataset_change_log),
        "summary": deepcopy(task.summary),
        "done_total": task.done_total,
        "status": task.status,
        "error": task.error,
    }
    rolled_back_at = time.time()
    for index in inserted_indices:
        if 0 <= index < len(task.items):
            task.items[index]["dataset_status"] = DATASET_EXCLUDED
    for backup in replacements:
        index = int(backup.get("item_index", -1))
        before_item = backup.get("before_item")
        if not (0 <= index < len(task.items) and isinstance(before_item, dict)):
            continue
        task.items[index] = before_item
        task.results = [
            row for row in task.results if _web_result_index(row) != index
        ]
        before_result = backup.get("before_result")
        if isinstance(before_result, dict):
            task.results.append(before_result)
        before_progress = backup.get("before_progress")
        if isinstance(before_progress, dict):
            task.item_progress[str(index)] = before_progress
        else:
            task.item_progress.pop(str(index), None)
            task.item_progress.pop(index, None)
        before_events = backup.get("before_progress_events")
        if isinstance(before_events, list) and before_events:
            task.progress_events[str(index)] = before_events
        else:
            task.progress_events.pop(str(index), None)
            task.progress_events.pop(index, None)
    task.results.sort(key=lambda row: (_web_result_index(row) is None, _web_result_index(row) or 0))
    batch["status"] = "rolled_back"
    batch["rolled_back_at"] = rolled_back_at
    batch["rollback_reason"] = req.reason.strip()
    for attempt in task.append_history:
        if (
            attempt.get("batch_id") == batch_id
            or attempt.get("append_id") == batch.get("append_id")
        ):
            attempt["dataset_batch_status"] = "rolled_back"
            attempt["dataset_rolled_back_at"] = rolled_back_at
    _dataset_change(
        task,
        action="rollback_batch",
        batch_id=batch_id,
        reason=req.reason,
        details={
            "inserted_count": len(inserted_indices),
            "replaced_count": len(replacements),
        },
    )
    refresh_task_summary(task, cfg())
    base_status = str(batch.get("base_status") or task.status)
    if base_status in {"done", "error", "cancelled"}:
        task.status = base_status
        task.error = batch.get("base_error")
    if not save_task(task):
        task.items = previous_state["items"]
        task.results = previous_state["results"]
        task.item_progress = previous_state["item_progress"]
        task.progress_events = previous_state["progress_events"]
        task.dataset_batches = previous_state["dataset_batches"]
        task.dataset_change_log = previous_state["dataset_change_log"]
        task.summary = previous_state["summary"]
        task.done_total = previous_state["done_total"]
        task.status = previous_state["status"]
        task.error = previous_state["error"]
        raise HTTPException(500, "追加批次回滚保存失败，已撤销本次操作")
    task.publish_nowait("dataset_changed", {
        "action": "rollback_batch",
        "batch_id": batch_id,
        "active_count": active_total(task.items),
        "excluded_count": len(task.items) - active_total(task.items),
    })
    return _dataset_maintenance_payload(task)


@app.get("/api/eval/{task_id}/dataset/batches/{batch_id}/export")
def api_dataset_batch_export(task_id: str, batch_id: str):
    task = get_task(task_id, cache=False)
    if task is None:
        raise HTTPException(404, "task not found")
    batch = next(
        (row for row in task.dataset_batches if row.get("batch_id") == batch_id),
        None,
    )
    if batch is None:
        raise HTTPException(404, "数据集批次不存在")
    path = dataset_artifact_path(batch.get("snapshot_path") or "")
    if path is None:
        raise HTTPException(404, "该批次没有可下载的数据快照")
    source_stem = Path(str(batch.get("source_dataset_name") or "dataset")).stem
    filename = f"{int(batch.get('batch_no') or 0):04d}_{source_stem}.jsonl"
    return FileResponse(path, media_type="application/x-ndjson", filename=filename)


@app.post("/api/eval/{task_id}/cancel")
async def api_eval_cancel(task_id: str):
    task = get_live_task(task_id)
    if task is None:
        raise HTTPException(404, "当前服务中没有这个运行任务")
    if task.active_append:
        execution = task.execution
        if execution is not None and not execution.done():
            execution.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(execution), timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        # 极短窗口内取消时，run_append 可能尚未进入 finally；这里兜底落盘。
        if task.active_append:
            attempt = dict(task.active_append)
            finished_at = datetime.now().timestamp()
            attempt.update({
                "status": "cancelled",
                "error": "用户手动中断追加评估",
                "finished_at": finished_at,
            })
            started_at = float(attempt.get("started_at") or finished_at)
            attempt["duration_s"] = round(max(0.0, finished_at - started_at), 3)
            base_duration_s = float(
                attempt.pop("base_duration_s", task.duration_s or 0.0)
            )
            task.duration_s = round(base_duration_s + attempt["duration_s"], 3)
            task.finished_at = finished_at
            task.append_history.append(attempt)
            task.active_append = None
            task.status = "cancelled"
            task.error = attempt["error"]
            for index in attempt.get("item_indices") or []:
                previous = task.item_progress.get(str(index)) or {}
                if previous.get("status") in {"done", "error", "cancelled"}:
                    continue
                task.item_progress[str(index)] = {
                    **previous,
                    "item_index": index,
                    "item_id": task.items[index].get("id") or f"q{index}",
                    "status": "cancelled",
                    "percent": previous.get("percent", 0),
                    "message": "追加评估已中断",
                    "finished_at": finished_at,
                }
            await task.publish("cancelled", {
                **batch_run_state(task.status, task.items, task.results),
                "message": task.error,
                "duration_s": task.duration_s,
                "append": attempt,
            })
            save_task(task)
        return {
            "ok": True,
            "task_id": task.id,
            **batch_run_state(task.status, task.items, task.results),
        }
    if task.status == "rerunning":
        execution = task.execution
        if execution is not None and not execution.done():
            execution.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(execution), timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        # create_task 若在首次调度前即被取消，run_rerun 的 finally 不会执行；
        # 这里兜底恢复父任务，避免历史永久卡在“重跑中”。
        if task.status == "rerunning":
            attempt = dict(task.active_rerun or {})
            attempt["status"] = "cancelled"
            attempt["error"] = "用户手动中断重跑"
            attempt["finished_at"] = datetime.now().timestamp()
            if attempt.get("started_at") is not None:
                attempt["duration_s"] = round(max(
                    0.0,
                    attempt["finished_at"] - float(attempt["started_at"]),
                ), 3)
            task.rerun_history.append(attempt)
            task.active_rerun = None
            task.status = str(attempt.get("base_status") or "done")
            await task.publish("rerun_cancelled", {
                "attempt": attempt,
                "summary": task.summary,
                **batch_run_state(task.status, task.items, task.results),
            })
            save_task(task)
        return {
            "ok": True,
            "task_id": task.id,
            **batch_run_state(task.status, task.items, task.results),
        }
    if task.status not in {"pending", "running"}:
        return {
            "ok": True,
            "task_id": task.id,
            **batch_run_state(task.status, task.items, task.results),
        }

    reason = "用户手动中断批跑"
    task.status = "cancelled"
    task.error = reason
    task.mark_finished()
    updated_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    for index, item in enumerate(task.items):
        key = str(index)
        previous = task.item_progress.get(key) or {}
        if previous.get("status") in {"done", "error", "cancelled"}:
            continue
        events = task.progress_events.setdefault(key, [])
        payload = {
            **previous,
            "item_index": index,
            "item_id": item.get("id") or f"q{index}",
            "status": "cancelled",
            "message": "任务已手动中断",
            "percent": previous.get("percent", 0),
            "sequence": int(events[-1].get("sequence", 0)) + 1 if events else 1,
            "updated_at": updated_at,
        }
        events.append(payload)
        del events[:-100]
        task.item_progress[key] = payload
        task.publish_nowait("item_progress", payload)

    execution = task.execution
    if execution is not None and not execution.done():
        execution.cancel()
    for item_execution in list(task.item_executions.values()):
        if not item_execution.done():
            item_execution.cancel()
    await task.publish(
        "cancelled",
        {
            **batch_run_state(task.status, task.items, task.results),
            "message": reason,
            "duration_s": task.duration_s,
        },
    )
    if not save_task(task):
        raise HTTPException(500, "任务已中断，但历史状态保存失败")
    return {
        "ok": True,
        "task_id": task.id,
        **batch_run_state(task.status, task.items, task.results),
    }


@app.post("/api/eval/{task_id}/fork")
async def api_operation_fork(task_id: str, req: OperationForkReq):
    """复制输入创建独立运行；绝不回写来源任务、帧目录或评估结果。"""
    live = get_live_task(task_id)
    if live is not None and (
        live.status in {"pending", "running", "rerunning"}
        or live.execution is not None and not live.execution.done()
        or any(not execution.done() for execution in live.item_executions.values())
    ):
        raise HTTPException(409, "来源任务仍在运行，请完成或中断后再新建版本")
    source = task_to_snapshot(live) if live else await asyncio.to_thread(load_snapshot, task_id)
    if source is None:
        raise HTTPException(404, "来源任务不存在")
    if source.get("mode") != "operation":
        raise HTTPException(422, "目前仅任务类支持创建抽帧/评估版本")
    if req.action == "reuse_frames" and req.execution_mode != "evaluate_only":
        raise HTTPException(422, "复用抽帧新建评估必须使用 evaluate_only")
    if req.action == "refresh_frames" and req.execution_mode == "evaluate_only":
        raise HTTPException(422, "重新抽帧请选择 extract_only 或 full")
    raw_items = source.get("items") or []
    indices = sorted(set(req.item_indices)) if req.item_indices is not None else [
        index for index, item in enumerate(raw_items) if is_item_active(item)
    ]
    if not indices or any(index < 0 or index >= len(raw_items) or not is_item_active(raw_items[index]) for index in indices):
        raise HTTPException(422, "请选择有效的题目范围，已排除条目不能用于新版本")
    # 仅继承评估配置，不继承旧快照、追加记录、结果或任何执行状态。
    options = {key: deepcopy(value) for key, value in (source.get("options") or {}).items() if key in {
        "concurrency", "request_rate_limit", "eval_timeout_s", "video_prepare_timeout_s",
        "operation_layout", "operation_groups", "alignment_summary", "judge_backend",
    }}
    for key in ("concurrency", "request_rate_limit", "eval_timeout_s", "judge_backend",
                "standard_version", "keyframe_version"):
        if key in req.options:
            options[key] = req.options[key]
    options.update({
        "execution_mode": req.execution_mode, "source_task_id": task_id,
        "source_dataset_name": source.get("dataset_name") or "",
        "fork_action": req.action, "source_item_indices": indices,
        "evaluation_timestamp": (source.get("options") or {}).get("evaluation_timestamp") or source.get("created_at"),
    })
    try:
        # 新任务锁定选定版本；原任务的规则及帧归档保持不动。
        latest = await asyncio.to_thread(load_config, CONFIG_DIR)
        options = pin_operation_versions(_with_operation_eval_persona(latest, "operation", options))
        options, runtime_cfg = _normalize_eval_options(latest, options)
        items = await asyncio.to_thread(
            fork_items, source, indices, reuse_frames=req.action == "reuse_frames", runs_dir=RUNS_DIR,
        )
        if req.action == "reuse_frames":
            options["reused_keyframe_versions"] = await asyncio.to_thread(frame_algorithm_versions, items, RUNS_DIR)
            options["version_info"].update(history_version_info(
                source.get("options") or {}, options["reused_keyframe_versions"], None,
            ))
        validate_conversation_snapshot(items, options)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(422, f"无法新建版本：{exc}") from exc
    suffix = "复用帧评估" if req.action == "reuse_frames" else "重抽帧"
    name = req.dataset_name.strip() or f"{source.get('dataset_name') or '数据集'}_{suffix}_{datetime.now():%Y%m%d_%H%M%S}"
    task = new_task("operation", items, options, dataset_name=name)

    async def start():
        await asyncio.sleep(0.05)
        await run_eval(task, runtime_cfg)

    task.execution = asyncio.create_task(start())
    return {"task_id": task.id, "source_task_id": task_id, "dataset_name": name, "execution_mode": req.execution_mode}


@app.post("/api/eval/{task_id}/rerun")
async def api_eval_rerun(task_id: str, req: RerunReq):
    task = get_task(task_id)
    if task is None:
        raise HTTPException(404, "task not found")
    if task.status in {"pending", "running", "rerunning"}:
        raise HTTPException(409, "当前任务仍在运行，请等待完成或先中断")
    if task.execution is not None and not task.execution.done():
        raise HTTPException(409, "当前任务已有执行中的操作")

    indices = list(dict.fromkeys(req.item_indices))
    if not indices:
        raise HTTPException(400, "item_indices 为空")
    invalid = [index for index in indices if index < 0 or index >= len(task.items)]
    if invalid:
        raise HTTPException(422, f"无效的数据集索引：{invalid[:10]}")
    excluded = [index for index in indices if not is_item_active(task.items[index])]
    if excluded:
        raise HTTPException(409, f"已排除题目不能重跑：{excluded[:10]}")

    rerun_options = dict(task.options)
    if task.mode == "operation":
        for key in ("concurrency", "eval_timeout_s"):
            if getattr(req, key) is not None:
                rerun_options[key] = getattr(req, key)
    # 新前端会显式提交当前选择；旧客户端未提交时继续沿用原任务配置。
    if "judge_backend" in req.model_fields_set:
        if req.judge_backend:
            rerun_options["judge_backend"] = req.judge_backend
        else:
            rerun_options.pop("judge_backend", None)
    if "request_rate_limit" in req.model_fields_set:
        if req.request_rate_limit:
            rerun_options["request_rate_limit"] = req.request_rate_limit
        else:
            rerun_options.pop("request_rate_limit", None)
    if "search_provider_id" in req.model_fields_set:
        rerun_options["search_provider_id"] = req.search_provider_id
    try:
        normalized_rerun_options, runtime_cfg = _normalize_eval_options(
            cfg(),
            rerun_options,
        )
        runtime_cfg = _with_search_provider_config(task.mode, normalized_rerun_options, runtime_cfg)
    except KeyError as exc:
        raise HTTPException(422, f"Provider 不存在：{exc.args[0]}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    base_status = task.status
    task.status = "rerunning"
    attempt_no = len(task.rerun_history) + 1
    rerun_backend = normalized_rerun_options.get("judge_backend") or {}
    task.active_rerun = {
        "attempt_id": f"rerun-{attempt_no}-{uuid.uuid4().hex[:8]}",
        "attempt_no": attempt_no,
        "item_indices": indices,
        "total": len(indices),
        "done": 0,
        "status": "starting",
        "base_status": base_status,
        "started_at": datetime.now().timestamp(),
        "judge_backend": rerun_backend,
        **{key: normalized_rerun_options[key] for key in ("concurrency", "eval_timeout_s")
           if key in normalized_rerun_options},
        **({"search_backend": normalized_rerun_options["search_backend"]}
           if "search_backend" in normalized_rerun_options else {}),
        "request_rate_limit": dict(
            normalized_rerun_options.get("request_rate_limit") or {}
        ),
        "items": [],
    }
    save_task(task)
    execution = asyncio.create_task(
        run_rerun(task, runtime_cfg, indices, base_status=base_status),
    )
    task.execution = execution

    def clear_execution(finished: asyncio.Task) -> None:
        if task.execution is finished:
            task.execution = None

    execution.add_done_callback(clear_execution)
    return {
        "ok": True,
        "task_id": task.id,
        **batch_run_state(task.status, task.items, task.results),
        "item_indices": indices,
        "judge_backend": rerun_backend,
        "request_rate_limit": normalized_rerun_options.get("request_rate_limit") or {},
    }


@app.patch("/api/history/{task_id}/note")
def api_history_note(task_id: str, req: HistoryNoteReq):
    task = get_task(task_id)
    if not task:
        raise HTTPException(404, "task not found")
    note = req.note.strip()
    if len(note) > 1000:
        raise HTTPException(422, "备注不能超过 1000 个字符")
    task.note = note
    if not save_task(task):
        raise HTTPException(500, "备注保存失败")
    return {"ok": True, "task_id": task.id, "note": task.note}


def _download_stem(value: str, fallback: str) -> str:
    safe = "".join(
        char if char.isalnum() or char in "-_. " else "_"
        for char in value
    ).strip(" ._")
    return safe[:120] or fallback


def _eval_download_names(
    data: dict,
    task_id: str,
    extension: str,
) -> tuple[str, str]:
    """返回评估导出的 ASCII 回退文件名和 UTF-8 完整文件名。"""
    raw_dataset_name = str(data.get("dataset_name") or "").replace("\\", "/")
    dataset_stem = Path(raw_dataset_name).stem if raw_dataset_name else ""
    safe_dataset = _download_stem(dataset_stem, "")[:80]

    timestamp_value = data.get("created_at") or data.get("updated_at")
    try:
        timestamp = datetime.fromtimestamp(float(timestamp_value)).strftime("%Y%m%d_%H%M%S")
    except (TypeError, ValueError, OSError, OverflowError):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    short_task_id = _download_stem(str(task_id), "task")[:8]
    suffix = f"eval_{timestamp}_{short_task_id}.{extension.lstrip('.')}"
    utf8_name = f"{safe_dataset}_{suffix}" if safe_dataset else suffix
    ascii_name = suffix
    return ascii_name, utf8_name


@app.get("/api/eval/{task_id}/statistics")
def api_operation_statistics(task_id: str, download: bool = False):
    """返回任务类单批统计 JSON；下载的 Excel 统计 Sheet 使用同一结构。"""
    task = get_live_task(task_id)
    data = task_to_snapshot(task) if task else load_snapshot(task_id)
    if not data:
        raise HTTPException(404, "task not found")
    try:
        payload = operation_statistics_payload(data)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not download:
        return JSONResponse(payload)

    dataset_stem = Path(str(payload.get("dataset_name") or "")).stem
    utf8_name = f"{_download_stem(dataset_stem, 'operation')}_statistics.json"
    ascii_name = f"operation_statistics_{_download_stem(task_id, 'task')[:8]}.json"
    content = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    return Response(
        content,
        media_type="application/json",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_name}"; '
                f"filename*=UTF-8''{quote(utf8_name, safe='')}"
            ),
        },
    )


def _single_operation_report(data: dict) -> dict:
    try:
        statistics = operation_statistics_payload(data)
        return build_single_report(
            operation_comparison_batch(data), statistics["statistics"],
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/eval/{task_id}/report")
def api_operation_report(task_id: str):
    """最新结果的紧凑报告数据；不缓存，重跑后重新计算。"""
    task = get_live_task(task_id)
    data = task_to_snapshot(task) if task else load_snapshot(task_id)
    if not data:
        raise HTTPException(404, "task not found")
    return JSONResponse(
        _single_operation_report(data),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/eval/{task_id}/export")
def api_export(task_id: str, format: str = "json"):
    task = get_live_task(task_id)
    data = task_to_snapshot(task) if task else load_snapshot(task_id)
    if not data:
        raise HTTPException(404, "task not found")

    if format == "json":
        return JSONResponse(snapshot_payload(data))

    if format == "html":
        content = build_operation_report_html(_single_operation_report(data))
        ascii_name, utf8_name = _eval_download_names(data, task_id, "html")
        return Response(
            content,
            media_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": (
                    f'attachment; filename="{ascii_name}"; '
                    f"filename*=UTF-8''{quote(utf8_name, safe='')}"
                ),
            },
        )

    if format == "jsonl":
        try:
            content = rows_to_jsonl(jsonl_export_rows(data))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        ascii_name, utf8_name = _eval_download_names(data, task_id, "jsonl")
        return StreamingResponse(
            iter([content.encode("utf-8")]),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{ascii_name}"; '
                    f"filename*=UTF-8''{quote(utf8_name, safe='')}"
                ),
            },
        )

    if format == "xlsx":
        content = build_xlsx(data, cfg())
        ascii_name, utf8_name = _eval_download_names(data, task_id, "xlsx")
        return Response(
            content,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": (
                    f'attachment; filename="{ascii_name}"; '
                    f"filename*=UTF-8''{quote(utf8_name, safe='')}"
                ),
            },
        )

    if format in {"frames", "frames_zip"}:
        export_dir = RUNS_DIR / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        archive_path = export_dir / f".{task_id}.{uuid.uuid4().hex}.zip"
        write_frames_zip(data, archive_path)
        raw_name = Path(str(data.get("dataset_name") or f"eval_{task_id}")).stem
        safe_name = "".join(
            char if char.isalnum() or char in "-_. " else "_"
            for char in raw_name
        ).strip(" ._") or f"eval_{task_id}"
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"{safe_name}_frames.zip",
            background=BackgroundTask(archive_path.unlink, missing_ok=True),
        )

    if format == "csv":
        sheets = export_rows(data, cfg())
        csv_text = rows_to_csv(sheets.get("逐题结果") or [])
        return StreamingResponse(
            iter([csv_text.encode("utf-8-sig")]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=eval_{task_id}.csv"},
        )

    raise HTTPException(400, f"不支持的导出格式：{format}")


@app.get("/api/eval/{task_id}/items/{item_index}/export")
def api_export_item(
    task_id: str,
    item_index: int,
    format: str,
    image_index: int = 0,
    group_index: int | None = None,
):
    """导出单条结果关联的原视频、原输入图片、关键帧或裁判调用 JSON。"""
    task = get_live_task(task_id)
    data = task_to_snapshot(task) if task else load_snapshot(task_id)
    if not data:
        raise HTTPException(404, "task not found")
    items = data.get("items") or []
    if item_index < 0 or item_index >= len(items):
        raise HTTPException(404, "item not found")
    item = items[item_index]
    raw_id = str(item.get("id") or f"q{item_index + 1}")
    stem = _download_stem(
        f"{item_index + 1:03d}_{raw_id}",
        f"{item_index + 1:03d}_item",
    )

    if format in {"query_image", "query-image"}:
        raw_images = list(item.get("query_images") or [])
        if item.get("turns"):
            raw_images = [path for turn in item["turns"] for path in turn.get("query_images") or []]
        if image_index < 0 or image_index >= len(raw_images):
            raise HTTPException(404, "该条结果没有对应的原输入图片")
        try:
            image_path = resolve_operation_query_image_path(
                str(raw_images[image_index]),
                base_dir=BASE_DIR,
            )
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        media_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
        }
        return FileResponse(
            image_path,
            media_type=media_types.get(image_path.suffix.lower()),
        )

    video_item = item
    if group_index is not None and format in {"profile_tile", "answer_image", "answer_download", "answer_tile", "video", "video_preview", "video_download", "frames", "frames_zip"}:
        variants = item.get("group_variants") or []
        if not 0 <= group_index < len(variants):
            raise HTTPException(404, "数据组不存在")
        video_item = variants[group_index].get("item") or {}
        stem += f"_group{group_index + 1}"

    if format == "profile_tile":
        tiles = [path for group in video_item.get("_profile_images") or [] for path in group]
        if 0 <= image_index < len(tiles):
            path = Path(tiles[image_index]).resolve()
            if (path.is_relative_to((RUNS_DIR / "profile_images").resolve())
                    and path.suffix == ".jpg" and path.name.startswith("part_") and path.is_file()):
                return FileResponse(path, media_type="image/jpeg")
        raise HTTPException(404, "用户预制图片不存在")

    if format in {"answer_image", "answer_download", "answer_tile"}:
        archive = video_item.get("_answer_image") or {}
        if format == "answer_tile":
            tiles = archive.get("tiles") or []
            if not 0 <= image_index < len(tiles):
                raise HTTPException(404, "回答截图切片不存在")
            raw = tiles[image_index]
        else:
            raw = archive.get("original")
        path = Path(raw or "").resolve()
        if not (path.is_relative_to((RUNS_DIR / "answer_images").resolve())
                and path.suffix.lower() in QUERY_IMAGE_EXTENSIONS and path.is_file()):
            raise HTTPException(404, "回答长图不存在")
        return FileResponse(path, filename=f"{stem}_answer{path.suffix}" if format == "answer_download" else None)

    if format in {"video", "video_preview", "video_download"}:
        raw_path = str(video_item.get("video_path") or "").strip()
        if not raw_path:
            media = video_item.get("media") or []
            raw_path = str(media[0]).strip() if media else ""
        if not raw_path:
            raise HTTPException(404, "该条结果没有原始视频路径")
        if is_remote_video_url(raw_path):
            if format != "video_download":
                return RedirectResponse(raw_path, status_code=307)
            # 跨域直链的 download 属性可能被忽略，只在显式下载时中转。
            directory = tempfile.TemporaryDirectory(prefix="auto_eval_video_")
            try:
                path = download_remote_video(raw_path, Path(directory.name))
                return FileResponse(path, filename=f"{stem}.mp4", background=BackgroundTask(directory.cleanup))
            except (OSError, ValueError) as exc:
                directory.cleanup()
                raise HTTPException(502, "原视频下载失败，请检查远程链接是否有效") from exc
        try:
            video_path = _resolve_operation_video_path(raw_path)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        return FileResponse(
            video_path,
            filename=f"{stem}{video_path.suffix.lower()}",
            content_disposition_type="inline" if format == "video_preview" else "attachment",
        )

    if format in {"frames", "frames_zip"}:
        export_dir = RUNS_DIR / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        archive_path = export_dir / (
            f".{task_id}.{item_index}.{uuid.uuid4().hex}.zip"
        )
        write_frames_zip(data, archive_path, item_indexes={item_index}, group_index=group_index)
        return FileResponse(
            archive_path,
            media_type="application/zip",
            filename=f"{stem}_frames.zip",
            background=BackgroundTask(archive_path.unlink, missing_ok=True),
        )

    if format == "detail":
        from .query_detail import query_detail
        return JSONResponse(query_detail(data, item_index), headers={"Cache-Control": "no-store"})

    if format in {"judge", "judge_calls"}:
        payload = load_item_judge_calls(data, item_index)
        content = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        return Response(
            content,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": (
                    "attachment; filename*=UTF-8''"
                    f"{quote(f'{stem}_judge_calls.json')}"
                ),
            },
        )

    raise HTTPException(
        400,
        "format 必须是 query_image、video、video_preview、video_download、frames_zip、detail 或 judge_calls",
    )


@app.get("/")
def index():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace(STATIC_VERSION_TOKEN, _static_asset_version())
    return HTMLResponse(
        html,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )


def _frame_preview_snapshot(task_id: str) -> dict | None:
    task = get_live_task(task_id)
    return task_to_snapshot(task) if task else load_snapshot(task_id)


app.include_router(create_frame_preview_router(_frame_preview_snapshot))


app.mount(
    "/report-assets",
    VersionedStaticFiles(directory=str(OPERATION_REPORT_ASSETS)),
    name="report-assets",
)

app.mount(
    "/static",
    VersionedStaticFiles(directory=str(STATIC_DIR)),
    name="static",
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8502)
