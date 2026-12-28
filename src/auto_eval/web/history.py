"""Web 评测历史持久化与完整导出。

这里刻意不用数据库：评测台是本地/轻量服务，JSON 快照足够支撑历史加载；
XLSX 直接生成 OOXML，避免给项目额外引入 openpyxl / xlsxwriter 依赖。
"""
from __future__ import annotations

from ..operation_personalization import DISPLAY_COLUMNS, display_scores, personalization_labels

import json
import logging
import math
import os
import re
import shutil
import time
import uuid
import zipfile
from datetime import datetime
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

from ..analysis.operation_statistics import (
    normalize_operation_issue_types,
    summarize_operation_results,
)
from ..llm_reasoning import annotate_reasoning_trace, thinking_summary
from ..judges.fact_check.schema import RELEVANCE_LABELS, TRUTHFULNESS_LABELS
from ..judges.operation_fields import (
    LEGACY_REVIEW_CATEGORIES,
    clean_operation_card_name,
    map_legacy_operation_result,
    split_operation_issue_fields,
)
from ..judges.trace_storage import (
    configured_legacy_trace_path,
    configured_task_trace_path,
    configured_write_trace_path,
    trace_path_reference,
)
from ..paths import PROJECT_ROOT, RUNS_DIR
from ..query_images import answer_image_fields
from ..operation_conversation import conversation_export_snapshot
from .operation_versions import history_version_info
from .dataset_revision import (
    active_result_count,
    active_total,
    batch_run_state,
    is_item_active,
)
from .operation_export_fields import (
    OPERATION_INTERNAL_ROUND_FIELDS as _OPERATION_INTERNAL_ROUND_FIELDS,
    OPERATION_CARD_FIELD_LABELS as _OPERATION_CARD_LABELS,
    OPERATION_USER_RESULT_COLUMNS as _OPERATION_USER_RESULT_COLUMNS,
    OPERATION_USER_RESULT_HEADERS as _OPERATION_USER_RESULT_HEADERS,
    PERSONAL_INPUT_COLUMNS,
    operation_display_inputs,
    with_personal_inputs,
    operation_result_identity_fields,
    operation_round_export_fields,
    operation_user_result_display_row as _operation_user_result_display_row,
)
from .operation_runs import frame_items


HISTORY_DIR = RUNS_DIR / "web_history"
logger = logging.getLogger(__name__)


def _safe_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_-]", "_", value)


def make_session_name(created_at: float, mode: str, task_id: str) -> str:
    """生成可按文件名排序、同时能关联任务的稳定会话名。"""
    dt = datetime.fromtimestamp(created_at).astimezone()
    return f"{dt:%Y%m%d_%H%M%S}_{_safe_name(mode)}_{_safe_name(task_id)}"


def _find_task_path(task_id: str) -> Path:
    """优先查旧文件名，再查带时间前缀的新文件名。"""
    safe = _safe_name(task_id)
    legacy = HISTORY_DIR / f"{safe}.json"
    if legacy.exists():
        return legacy
    matches = sorted(HISTORY_DIR.glob(f"*_{safe}.json"))
    return matches[-1] if matches else legacy


def _task_path(task_id: str, session_name: str = "") -> Path:
    if session_name:
        return HISTORY_DIR / f"{_safe_name(session_name)}.json"
    return _find_task_path(task_id)


def task_to_snapshot(task) -> dict:
    judge_trace_path = configured_write_trace_path(task.id, task.session_name)
    judge_trace_reference = getattr(task, "judge_trace_path", "") or (
        trace_path_reference(judge_trace_path) if judge_trace_path else ""
    )
    return {
        "task_id": task.id,
        "session_name": task.session_name,
        "mode": task.mode,
        "dataset_name": getattr(task, "dataset_name", ""),
        "note": getattr(task, "note", ""),
        "items": task.items,
        "options": task.options,
        "status": task.status,
        "results": task.results,
        "item_progress": task.item_progress,
        "progress_events": task.progress_events,
        "summary": task.summary,
        "created_at": task.created_at,
        "started_at": getattr(task, "started_at", None),
        "finished_at": getattr(task, "finished_at", None),
        "duration_s": getattr(task, "duration_s", None),
        "updated_at": time.time(),
        "done_total": task.done_total,
        "event_cursor": getattr(task, "event_cursor", 0),
        "error": task.error,
        "active_rerun": getattr(task, "active_rerun", None),
        "rerun_history": getattr(task, "rerun_history", []),
        "active_append": getattr(task, "active_append", None),
        "append_history": getattr(task, "append_history", []),
        "dataset_batches": getattr(task, "dataset_batches", []),
        "dataset_change_log": getattr(task, "dataset_change_log", []),
        "judge_trace_path": judge_trace_reference,
    }


def save_task(task, *, max_attempts: int = 3) -> bool:
    """Best-effort atomic snapshot save.

    Snapshot persistence must never terminate an evaluation.  A unique
    temporary file avoids concurrent writers sharing the same ``.tmp`` path;
    short retries cover transient Windows file locks.
    """
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _task_path(task.id, getattr(task, "session_name", ""))
    content = json.dumps(task_to_snapshot(task), ensure_ascii=False, indent=2)
    last_error: OSError | None = None
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError as exc:
            last_error = exc
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt + 1 < attempts:
                time.sleep(0.02 * (attempt + 1))
    logger.error(
        "保存任务快照失败: task_id=%s attempts=%s error=%s",
        getattr(task, "id", "-"),
        attempts,
        last_error,
    )
    return False


def _dataset_history_dir(task_id: str, session_name: str = "") -> Path:
    snapshot_path = _task_path(task_id, session_name)
    return snapshot_path.with_name(f"{snapshot_path.stem}_datasets")


def _dataset_artifact_reference(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path.resolve())


def _write_dataset_artifact(path: Path, content: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return _dataset_artifact_reference(path)


def save_dataset_batch_snapshot(
    task,
    *,
    batch_id: str,
    batch_no: int,
    kind: str,
    source_name: str,
    items: list[dict],
) -> str:
    """把一次实际导入的规范化输入独立保存为 JSONL。"""
    source_stem = _safe_name(Path(source_name or "dataset").stem).strip("_")
    source_stem = source_stem[:60] or "dataset"
    filename = (
        f"{max(1, int(batch_no)):04d}_{_safe_name(kind) or 'import'}_"
        f"{source_stem}_{_safe_name(batch_id)}.jsonl"
    )
    content = "".join(
        json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n"
        for item in items
    )
    return _write_dataset_artifact(
        _dataset_history_dir(task.id, task.session_name) / filename,
        content,
    )


def save_dataset_rollback_snapshot(
    task,
    *,
    batch_id: str,
    payload: dict,
) -> str:
    """保存追加覆盖前的旧题、旧结果和进度，供整批回滚。"""
    filename = f"rollback_{_safe_name(batch_id)}.json"
    return _write_dataset_artifact(
        _dataset_history_dir(task.id, task.session_name) / filename,
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2),
    )


def load_dataset_artifact(reference: str) -> dict | list[dict] | None:
    """读取系统生成的数据集归档，并限制路径必须位于 web_history。"""
    if not reference:
        return None
    path = Path(reference)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        resolved = path.resolve()
        resolved.relative_to(HISTORY_DIR.resolve())
    except (OSError, ValueError):
        return None
    if not resolved.is_file():
        return None
    try:
        if resolved.suffix.lower() == ".jsonl":
            return [
                json.loads(line)
                for line in resolved.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def dataset_artifact_path(reference: str) -> Path | None:
    """返回可下载的数据集归档路径，拒绝越出历史目录的引用。"""
    if not reference:
        return None
    path = Path(reference)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        resolved = path.resolve()
        resolved.relative_to(HISTORY_DIR.resolve())
    except (OSError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def load_snapshot(task_id: str) -> dict | None:
    path = _find_task_path(task_id)
    if not path.exists():
        return None
    try:
        return _with_operation_compat(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _stored_timing(data: dict) -> dict[str, float | None]:
    """读取已持久化的批跑时间；不使用 updated_at 猜测结束时间。"""
    started_at = data.get("started_at")
    finished_at = data.get("finished_at")
    duration_s = data.get("duration_s")
    try:
        started_at = float(started_at) if started_at is not None else None
    except (TypeError, ValueError):
        started_at = None
    try:
        finished_at = float(finished_at) if finished_at is not None else None
    except (TypeError, ValueError):
        finished_at = None
    try:
        duration_s = float(duration_s) if duration_s is not None else None
    except (TypeError, ValueError):
        duration_s = None
    if duration_s is None and started_at is not None and finished_at is not None:
        duration_s = round(max(0.0, finished_at - started_at), 3)
    return {
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": duration_s,
    }


def delete_snapshot(task_id: str) -> bool:
    """删除某次评测的快照文件。返回是否删除成功（文件存在且已删除）。"""
    path = _find_task_path(task_id)
    if not path.exists():
        return False
    try:
        dataset_dir = path.with_name(f"{path.stem}_datasets")
        path.unlink()
    except Exception:
        return False
    if dataset_dir.is_dir():
        try:
            shutil.rmtree(dataset_dir)
        except OSError:
            logger.warning("删除数据集版本目录失败: %s", dataset_dir, exc_info=True)
    return True


def operation_history_versions(mode: str | None, options: dict, results: list[dict]) -> dict:
    """Expose pinned versions and, for reused or legacy frames, recorded algorithms."""
    if mode != "operation":
        return {}
    execution = options.get("execution_mode", "full")
    keyframe_version = None if execution == "evaluate_only" else options.get("keyframe_version")
    versions = set()
    if not keyframe_version:
        recorded = options.get("reused_keyframe_versions")
        if isinstance(recorded, list):
            versions.update(version for version in recorded if isinstance(version, str) and version)
        for result in results:
            recorded = result.get("keyframe_versions")
            if not isinstance(recorded, list) or not recorded:
                recorded = [result.get("keyframe_version")]
            versions.update(version for version in recorded if isinstance(version, str) and version)
    standard = None if execution == "extract_only" else options.get("standard_version")
    if execution != "extract_only" and not (options.get("evaluation_snapshot") or {}).get("policy_hash"):
        # 部分早期记录只在逐题结果中保留了标准信息；混用不同版本时不要猜。
        revisions = {(r.get("standard_version") or standard, r["policy_hash"])
                     for r in results if r.get("policy_hash")}
        if len(revisions) == 1:
            identifier, digest = revisions.pop()
            if identifier and (not standard or identifier == standard):
                standard = identifier
                options = {**options, "evaluation_snapshot": {"policy_hash": digest}}
    frame_ids = [keyframe_version] if keyframe_version else sorted(versions)
    return {
        "keyframe_version": keyframe_version,
        "keyframe_versions": sorted(versions),
        "standard_version": standard,
        "version_info": history_version_info(options, frame_ids, standard),
    }


def list_snapshots(limit: int = 50, *, mode: str | None = None) -> list[dict]:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for path in HISTORY_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if mode is not None and data.get("mode") != mode:
            continue
        status = data.get("status")
        error = data.get("error")
        if status == "rerunning":
            status = str((data.get("active_rerun") or {}).get("base_status") or "done")
        elif status in {"pending", "running"}:
            status = "error"
            error = error or "服务中断，已保留中断前完成的评估结果"
        task_id = data.get("task_id") or path.stem
        created_at = data.get("created_at")
        session_name = data.get("session_name") or (
            path.stem
            if path.stem != _safe_name(str(task_id))
            else make_session_name(float(created_at or 0), data.get("mode") or "unknown", str(task_id))
        )
        options = data.get("options") or {}
        results = data.get("results") or []
        run_state = batch_run_state(status, data.get("items") or [], results)
        rows.append({
            "task_id": task_id,
            "session_name": session_name,
            "dataset_name": data.get("dataset_name") or "",
            "note": data.get("note") or "",
            "mode": data.get("mode"),
            "operation_layout": options.get("operation_layout") or "single",
            "execution_mode": options.get("execution_mode", "full"),
            **operation_history_versions(data.get("mode"), options, results),
            "source_task_id": options.get("source_task_id", ""),
            "source_dataset_name": options.get("source_dataset_name", ""),
            "status": run_state["status"],
            "total": run_state["total"],
            "done": run_state["progress"],
            "processed": run_state["processed"],
            "created_at": created_at,
            "updated_at": data.get("updated_at") or data.get("created_at"),
            **_stored_timing(data),
            "error": error,
            "active_rerun": data.get("active_rerun"),
            "rerun_count": len(data.get("rerun_history") or []),
            "active_append": data.get("active_append"),
            "append_count": len(data.get("append_history") or []),
            "excluded_count": sum(
                not is_item_active(item) for item in (data.get("items") or [])
            ),
            "dataset_batch_count": len(data.get("dataset_batches") or []),
            **_judge_backend_summary(data),
            "preview": _preview(data),
        })
    rows.sort(key=lambda x: x.get("created_at") or 0, reverse=True)
    return rows[:limit] if limit > 0 else rows


def list_snapshots_page(page: int = 1, page_size: int = 10, *, mode: str | None = None) -> tuple[list[dict], int]:
    """按会话文件名分页读取历史，避免每次刷新解析全部大快照。

    新历史文件名以 ``YYYYMMDD_HHMMSS`` 开头，可直接按名称
    倒序排列；旧文件放在其后并按修改时间排序。
    """
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    safe_page = max(1, int(page or 1))
    safe_size = max(1, min(int(page_size or 10), 100))
    paths = list(HISTORY_DIR.glob("*.json"))
    legacy_snapshots: dict[Path, dict] = {}
    if mode is not None:
        matching = []
        for path in paths:
            # Normal batch names carry the mode. Only legacy names need JSON inspection.
            named = re.fullmatch(r"\d{8}_\d{6}_([a-z_]+)_[0-9a-f]{12}", path.stem)
            if named:
                if named[1] == mode:
                    matching.append(path)
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and data.get("mode") == mode:
                matching.append(path)
                legacy_snapshots[path] = data
        paths = matching

    def sort_key(path: Path) -> tuple[int, str, float]:
        dated = bool(re.match(r"^\d{8}_\d{6}_", path.name))
        try:
            modified = path.stat().st_mtime
        except OSError:
            modified = 0.0
        return (1 if dated else 0, path.name if dated else "", modified)

    paths.sort(key=sort_key, reverse=True)
    total = len(paths)
    start = (safe_page - 1) * safe_size
    selected_paths = paths[start:start + safe_size]
    rows: list[dict] = []
    for path in selected_paths:
        try:
            data = legacy_snapshots.get(path) or json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        status = data.get("status")
        error = data.get("error")
        if status == "rerunning":
            status = str((data.get("active_rerun") or {}).get("base_status") or "done")
        elif status in {"pending", "running"}:
            status = "error"
            error = error or "服务中断，已保留中断前完成的评估结果"
        task_id = data.get("task_id") or path.stem
        created_at = data.get("created_at")
        session_name = data.get("session_name") or (
            path.stem
            if path.stem != _safe_name(str(task_id))
            else make_session_name(
                float(created_at or 0),
                data.get("mode") or "unknown",
                str(task_id),
            )
        )
        options = data.get("options") or {}
        results = data.get("results") or []
        run_state = batch_run_state(status, data.get("items") or [], results)
        rows.append({
            "task_id": task_id,
            "session_name": session_name,
            "dataset_name": data.get("dataset_name") or "",
            "note": data.get("note") or "",
            "mode": data.get("mode"),
            "operation_layout": options.get("operation_layout") or "single",
            "execution_mode": options.get("execution_mode", "full"),
            **operation_history_versions(data.get("mode"), options, results),
            "source_task_id": options.get("source_task_id", ""),
            "source_dataset_name": options.get("source_dataset_name", ""),
            "status": run_state["status"],
            "total": run_state["total"],
            "done": run_state["progress"],
            "processed": run_state["processed"],
            "created_at": created_at,
            "updated_at": data.get("updated_at") or created_at,
            **_stored_timing(data),
            "error": error,
            "active_rerun": data.get("active_rerun"),
            "rerun_count": len(data.get("rerun_history") or []),
            "active_append": data.get("active_append"),
            "append_count": len(data.get("append_history") or []),
            "excluded_count": sum(
                not is_item_active(item) for item in (data.get("items") or [])
            ),
            "dataset_batch_count": len(data.get("dataset_batches") or []),
            **_judge_backend_summary(data),
            "preview": _preview(data),
        })
    return rows, total

def _preview(data: dict) -> str:
    items = data.get("items") or []
    if not items:
        return ""
    first = next((item for item in items if is_item_active(item)), items[0])
    q = str(first.get("query") or "")
    return q[:80] + ("…" if len(q) > 80 else "")


def _judge_backend_summary(snapshot: dict) -> dict[str, str]:
    backend = (snapshot.get("options") or {}).get("judge_backend") or {}
    return {
        "judge_provider": str(backend.get("provider_name") or "角色默认配置"),
        "judge_provider_id": str(backend.get("provider_id") or ""),
        "judge_model": str(backend.get("model") or ""),
        "judge_provider_revision": str(backend.get("provider_revision") or ""),
    }


def _request_rate_limit_summary(snapshot: dict) -> dict[str, int | float | str]:
    rate_limit = (snapshot.get("options") or {}).get("request_rate_limit") or {}
    return {
        "rate_limit_requests": rate_limit.get("max_requests", ""),
        "rate_limit_window_s": rate_limit.get("window_seconds", ""),
    }


def snapshot_payload(data: dict, *, compact: bool = False) -> dict:
    data = _with_operation_compat(data)
    items = data.get("items") or []
    results = data.get("results") or []
    progress_events = data.get("progress_events") or {}
    if compact:
        operation = data.get("mode") == "operation"
        item_fields = {
            "id", "query", "question", "context", "category", "source_line",
            "query_images",
            "turn_count",
            "turn_index", "evaluation_scope",
            "conversation_id", "session_group",
            "case_id", "evaluation_strategy", "alignment_status",
            "alignment_warnings", "group_variants", "image_input",
            "dataset_status", "dataset_revision", "dataset_source_batch_id",
            "evaluation_segment_no", "evaluation_source_dataset",
        }
        if data.get("mode") == "fact_check":
            item_fields.add("answer")
        items = [
            {key: value for key, value in item.items() if key in item_fields or (
                key == "video_path" and str(value).lower().startswith(("http://", "https://"))
            )} | (operation_display_inputs(item) if operation else {})
            for item in items
        ]
        # 历史恢复页只需要每题最近两条进度摘要；完整日志仍保留在快照中。
        progress_events = {
            str(index): list(events)[-2:]
            for index, events in progress_events.items()
        }
    elif data.get("mode") == "operation":
        # 兼容旧接口历史：上游可能把业务字段统一放入 metadata。
        # history 响应只做无损投影，不修改磁盘快照。
        items = [
            {**item, **operation_display_inputs(item), "source_data": _source_data_for_item(item)}
            for item in items
        ]
    try:
        saved_done_total = int(data.get("done_total") or 0)
    except (TypeError, ValueError):
        saved_done_total = 0
    has_excluded = any(not is_item_active(item) for item in items)
    visible_results = (
        [
            row for row in results
            if (
                str(row.get("index", "")).isdigit()
                and 0 <= int(row["index"]) < len(items)
                and is_item_active(items[int(row["index"])])
            )
        ]
        if has_excluded else results
    )
    run_state = batch_run_state(data.get("status"), items, results)
    processed_total = int(run_state["processed"])
    if not has_excluded:
        processed_total = max(saved_done_total, len(results), processed_total)
    return {
        "task_id": data.get("task_id"),
        "session_name": data.get("session_name"),
        "dataset_name": data.get("dataset_name") or "",
        "note": data.get("note") or "",
        "mode": data.get("mode"),
        "items": items,
        "options": data.get("options") or {},
        **operation_history_versions(data.get("mode"), data.get("options") or {}, results),
        "status": run_state["status"],
        "results": visible_results,
        "item_progress": data.get("item_progress") or {},
        "progress_events": progress_events,
        "summary": data.get("summary") or {},
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        **_stored_timing(data),
        # 成功进度与已处理数分开，供历史恢复和批跑状态统一使用。
        "done_total": run_state["progress"],
        "processed_total": processed_total,
        "total": run_state["total"],
        "event_cursor": int(data.get("event_cursor") or 0),
        "error": data.get("error"),
        "active_rerun": data.get("active_rerun"),
        "rerun_history": data.get("rerun_history") or [],
        "active_append": data.get("active_append"),
        "append_history": data.get("append_history") or [],
        "dataset_batches": data.get("dataset_batches") or [],
        "dataset_change_log": data.get("dataset_change_log") or [],
        "excluded_count": sum(not is_item_active(item) for item in items),
    }


_JSONL_RESERVED_SOURCE_FIELDS = {
    "dataset_index",
    "source_line",
    "frames_dir",
    "evaluation",
    "eval_run",
}

_JSONL_DUPLICATE_RESULT_FIELDS = {
    "index",
    "item_id",
    "query",
    "context",
    "answer",
    "has_video",
    "category",
    "category_display",
    "category_source",
    "评估状态",
}

_JSONL_INTERNAL_RESULT_FIELDS = {
    "tool_trace",
    "used_search",
    "truncated",
    "low_agreement",
    "arbitrated",
    "arbitrator_confidence",
}

_JSONL_EVALUATION_DEFAULTS: tuple[tuple[str, Any], ...] = (
    ("task_type", None),
    ("execution_routes", []),
    ("route_evidence", []),
    ("route_rationale", ""),
    ("route_status", None),
    ("correctness", None),
    ("issue_types", []),
    ("is_low_level", None),
    ("total", None),
    ("rubric", {}),
    ("rubric_reasons", {}),
    ("na_dimensions", []),
    ("rationale", ""),
    ("latency_s", None),
    ("video_prepare_warnings", []),
    ("rerun_count", 0),
    ("last_rerun_at", None),
    ("last_rerun_attempt_id", None),
)

_LEGACY_SEQUENCE_RE = re.compile(
    r"(?:^|_)((?:simple|complex)_\d+(?:_v\d+)?)$",
    re.IGNORECASE,
)


def _jsonl_eval_run(snapshot: dict) -> dict:
    options = snapshot.get("options") or {}
    items = snapshot.get("items") or []
    run_state = batch_run_state(
        snapshot.get("status"),
        items,
        snapshot.get("results") or [],
    )
    return {
        "task_id": snapshot.get("task_id"),
        "session_name": snapshot.get("session_name") or "",
        "dataset_name": snapshot.get("dataset_name") or "",
        "mode": snapshot.get("mode") or "",
        "status": run_state["status"],
        "progress": run_state["progress"],
        "processed": run_state["processed"],
        "total": run_state["total"],
        "created_at": _format_ts(snapshot.get("created_at")),
        "updated_at": _format_ts(snapshot.get("updated_at")),
        "judges": list(options.get("judges") or []),
        "visual_judge": options.get("visual_judge") or "",
        "model": options.get("model") or "",
        **_judge_backend_summary(snapshot),
        "concurrency": options.get("concurrency"),
        **_request_rate_limit_summary(snapshot),
        "eval_timeout_s": options.get("eval_timeout_s"),
        "rerun_count": len(snapshot.get("rerun_history") or []),
        "append_count": len(snapshot.get("append_history") or []),
        "dataset_batch_count": len(snapshot.get("dataset_batches") or []),
        "excluded_count": len(items) - active_total(items),
    }


def _jsonl_evaluation(
    result: dict | None,
    progress: dict,
    task_status: str,
    *,
    fact_check: bool = False,
    operation: bool = False,
) -> dict:
    if result is not None:
        status = "failed" if result.get("error") else "completed"
    else:
        progress_status = str(progress.get("status") or "")
        if progress_status == "error":
            status = "failed"
        elif progress_status == "cancelled" or task_status == "cancelled":
            status = "cancelled"
        elif progress_status == "running":
            status = "running"
        else:
            status = "pending"

    error = (result or {}).get("error") or progress.get("error")
    if not error and status == "failed":
        error = progress.get("message") or "评估失败"
    evaluation: dict[str, Any] = {
        "status": status,
        "error": error or None,
    }
    for key, default in (() if fact_check else _JSONL_EVALUATION_DEFAULTS):
        value = (result or {}).get(key, default)
        # 防止可变默认值被调用方意外共享修改。
        evaluation[key] = dict(value) if isinstance(value, dict) else (
            list(value) if isinstance(value, list) else value
        )

    excluded = _JSONL_DUPLICATE_RESULT_FIELDS | _JSONL_INTERNAL_RESULT_FIELDS
    for key, value in (result or {}).items():
        if key not in excluded and key not in evaluation and key != "error":
            evaluation[key] = value
    if operation and result is None:
        evaluation.update(personalization_labels({}))
    return evaluation


def _jsonl_sequence(source: dict, item: dict, item_id: str) -> str:
    """读取原始序号；兼容旧转换脚本只将序号拼入 id 的历史数据。"""
    for value in (source.get("序号"), item.get("序号")):
        if value is not None and str(value).strip():
            return str(value).strip()
    match = _LEGACY_SEQUENCE_RE.search(item_id)
    return match.group(1) if match else ""


def jsonl_export_rows(snapshot: dict) -> list[dict]:
    """生成一题一行的完整 JSONL 数据。

    原始输入字段保留在第一层；系统评估结果和批跑元信息分别放入
    ``evaluation`` 与 ``eval_run``，避免覆盖源数据自带的 status/error。
    """
    snapshot = _with_operation_compat(snapshot)
    case_eval_run = _jsonl_eval_run(snapshot)
    if snapshot.get("mode") == "operation" and any(item.get("turns") for item in snapshot.get("items") or []):
        snapshot = conversation_export_snapshot(snapshot)
    if (
        snapshot.get("mode") == "operation"
        and (snapshot.get("options") or {}).get("operation_layout") == "multi_group"
    ):
        return _operation_multi_jsonl_rows(snapshot)
    items = snapshot.get("items") or []
    results = _results_with_identity(snapshot)
    by_index: dict[int, dict] = {}
    by_item_id: dict[str, dict] = {}
    for result in results:
        try:
            index = int(result.get("index"))
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            by_index[index] = result
        item_id = str(result.get("item_id") or "").strip()
        if item_id:
            by_item_id[item_id] = result

    eval_run = case_eval_run
    item_progress = snapshot.get("item_progress") or {}
    rows: list[dict] = []
    for index, item in enumerate(items):
        if not is_item_active(item):
            continue
        source = _source_data_for_item(item)
        conflicts = sorted(_JSONL_RESERVED_SOURCE_FIELDS.intersection(source))
        if conflicts:
            item_id = item.get("id") or f"q{index}"
            raise ValueError(
                f"数据 {item_id} 包含 JSONL 导出保留字段：{', '.join(conflicts)}"
            )

        row = dict(source)
        item_id = str(item.get("id") or row.get("id") or f"q{index}")
        row.setdefault("id", item_id)
        sequence = _jsonl_sequence(source, item, item_id)
        if sequence:
            row.setdefault("序号", sequence)
        row.setdefault("query", item.get("query") or item.get("question") or "")
        if snapshot.get("mode") == "operation":
            for key, value in operation_display_inputs(item).items():
                if key == "user_profile_snapshot_attachments":
                    row[key] = value
                else:
                    row.setdefault(key, value)
        if item.get("context") is not None:
            row.setdefault("context", item.get("context"))
        if item.get("query_images"):
            row.setdefault("query_images", list(item.get("query_images") or []))
        for key, value in answer_image_fields(item).items():
            row.setdefault(key, value)
        if item.get("answer") is not None:
            row.setdefault("answer", item.get("answer"))
        if item.get("video_path") is not None:
            row.setdefault("video_path", _project_relative_path(item.get("video_path")))

        frames = [Path(str(path)) for path in (item.get("frames") or [])]
        frames_dir = _project_relative_path(frames[0].parent) if frames else ""
        result = by_index.get(index) or by_item_id.get(item_id)
        progress = item_progress.get(str(index)) or item_progress.get(index) or {}
        row.update({
            "dataset_index": index + 1,
            "source_line": item.get("source_line") or index + 1,
            "frames_dir": frames_dir,
            "evaluation": _jsonl_evaluation(
                result,
                progress,
                str(snapshot.get("status") or ""),
                fact_check=snapshot.get("mode") == "fact_check",
                operation=snapshot.get("mode") == "operation",
            ),
            "eval_run": {
                **eval_run,
                "segment_no": item.get("evaluation_segment_no") or 1,
                "segment_source_dataset": (
                    item.get("evaluation_source_dataset")
                    or snapshot.get("dataset_name")
                    or ""
                ),
                "dataset_revision": int(item.get("dataset_revision") or 1),
                "source_batch_id": item.get("dataset_source_batch_id") or "",
            },
        })
        if item.get("is_result_row") is False:
            row["evaluation"] = None
        if item.get("evaluation_scope") == "latest_turn":
            row.update({key: item[key] for key in ("case_id", "conversation_id", "turn_index", "turn_count", "evaluation_scope") if key in item})
            # A round export is independently reusable, including continuation rows
            # whose original video_path was intentionally blank.
            row["video_path"] = _project_relative_path(item.get("video_path"))
            if item.get("turns"):
                row["turns"] = [{key: value for key, value in turn.items() if key != "source_data" or "session_group" in (turn.get("source_data") or {})} for turn in item["turns"]]
            if "session_group" in source:
                row["source_data"] = dict(source)
                row["eval_run"]["turn_index"] = item.get("turn_index")
                if "turn_index" in source:
                    row["turn_index"] = source["turn_index"]
        for field in ("input_error", "input_warnings"):
            if item.get(field):
                row[field] = item[field]
        rows.append(row)
    return rows


def _operation_multi_jsonl_rows(snapshot: dict) -> list[dict]:
    """多组任务类按 case × 实验组导出，保留每组原始 JSONL 字段。"""
    results_by_index = {
        int(row.get("index")): row
        for row in (snapshot.get("results") or [])
        if str(row.get("index", "")).isdigit()
    }
    eval_run = _jsonl_eval_run(snapshot)
    rows: list[dict] = []
    for case_index, case in enumerate(snapshot.get("items") or []):
        case_result = results_by_index.get(case_index) or {}
        result_by_group = {
            str(row.get("group_id") or ""): row
            for row in (case_result.get("group_results") or [])
        }
        for variant in case.get("group_variants") or []:
            group_id = str(variant.get("group_id") or "")
            item = variant.get("item") if isinstance(variant.get("item"), dict) else {}
            source = _source_data_for_item(item) if item else {}
            row = dict(source)
            item_id = str(item.get("id") or row.get("id") or "")
            if item_id:
                row.setdefault("id", item_id)
            row.setdefault("case_id", case.get("case_id") or case.get("id") or "")
            row.setdefault("query", item.get("query") or case.get("query") or "")
            if item.get("context") is not None:
                row.setdefault("context", item.get("context"))
            if item.get("video_path") is not None:
                row.setdefault("video_path", _project_relative_path(item.get("video_path")))
            frames = [Path(str(path)) for path in (item.get("frames") or [])]
            group_result = result_by_group.get(group_id)
            evaluation = _jsonl_evaluation(
                group_result,
                {},
                str(snapshot.get("status") or ""),
                operation=True,
            )
            evaluation["status"] = (
                (group_result or {}).get("evaluation_status")
                or ("missing_input" if not item else evaluation["status"])
            )
            row.update({
                "dataset_index": case_index + 1,
                "source_line": item.get("source_line") or case_index + 1,
                "group_id": group_id,
                "group_name": variant.get("group_name") or group_id,
                "group_role": variant.get("group_role") or "experiment",
                "group_dataset_name": variant.get("dataset_name") or "",
                "availability": variant.get("availability") or "missing",
                "frames_dir": _project_relative_path(frames[0].parent) if frames else "",
                "evaluation": evaluation,
                "eval_run": {
                    **eval_run,
                    "operation_layout": "multi_group",
                    "evaluation_strategy": case_result.get("evaluation_strategy")
                    or case.get("evaluation_strategy"),
                    "failure_stage": case_result.get("failure_stage"),
                    "input_image_count": case_result.get("input_image_count") or 0,
                    "case_duration_s": case_result.get("duration_s"),
                },
            })
            rows.append(row)
    return rows


def rows_to_jsonl(rows: list[dict]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
        for row in rows
    )


def _with_operation_compat(data: dict) -> dict:
    """按读取时兼容旧任务判定，不修改磁盘上的历史快照。"""
    if data.get("mode") != "operation":
        return data

    def normalize_row(original: dict) -> dict:
        row = dict(original)
        row.update(personalization_labels(row))
        if "card_presence" in row:
            row["card_presence"] = {
                "ok": "是", "nok": "否", "present": "是", "absent": "否", "unclear": "",
            }.get(row["card_presence"], row["card_presence"])
        if "card_suitability" in row:
            row["card_suitability"] = {"suitable": "ok", "unsuitable": "nok", "unclear": "", "not_applicable": ""}.get(row["card_suitability"], row["card_suitability"])
        if isinstance(row.get("card_types"), list):
            row["card_types"] = list(dict.fromkeys(clean_operation_card_name(name) for name in row["card_types"]))
        if "correctness" in row and "issue_types" not in row:
            correctness, issue_types = map_legacy_operation_result(
                row.get("correctness"), row.get("error_type")
            )
            row["correctness"] = correctness
            row["issue_types"] = issue_types
            row.pop("error_type", None)
        if row.get("correctness") in {"ok", "nok", "no_support", "others"}:
            raw_correctness = row.get("judge_correctness") or row["correctness"]
            row["judge_correctness"] = raw_correctness
            row["correctness"] = "no_support" if raw_correctness == "others" else row["correctness"]
            effect, review = split_operation_issue_fields(
                normalize_operation_issue_types(row.get("issue_types")),
                LEGACY_REVIEW_CATEGORIES,
            )
            row["issue_types"] = effect
            row["need_review_cate"] = list(dict.fromkeys([
                *normalize_operation_issue_types(row.get("need_review_cate")), *review,
            ]))
        if isinstance(row.get("group_results"), list):
            row["group_results"] = [
                normalize_row(group) if isinstance(group, dict) else group
                for group in row["group_results"]
            ]
        return row

    normalized = dict(data)
    results = [normalize_row(original) for original in data.get("results") or []]
    # 与抽帧清单共用原始帧列表；旧快照读取时补齐，不回写磁盘。
    items = data.get("items") or []
    for row in results:
        index = row.get("index")
        if str(index).isdigit() and 0 <= int(index) < len(items):
            row["frame_count"] = sum(
                len(item.get("frames") or []) for item in frame_items(items[int(index)])
            )
    normalized["results"] = results
    summary = dict(data.get("summary") or {})
    current_results = [
        row for row in results
        if (
            str(row.get("index", "")).isdigit()
            and 0 <= int(row["index"]) < len(data.get("items") or [])
            and is_item_active((data.get("items") or [])[int(row["index"])])
        )
    ] if any(
        not is_item_active(item) for item in (data.get("items") or [])
    ) else results
    judged = [
        row for row in current_results
        if "error" not in row and row.get("correctness")
    ]
    if judged:
        ok_count = sum(row.get("correctness") == "ok" for row in judged)
        summary.pop("right_count", None)
        summary.pop("accuracy", None)
        summary["ok_count"] = ok_count
        decisive_count = sum(row.get("correctness") in {"ok", "nok"} for row in judged)
        summary["problem_count"] = sum(row.get("correctness") == "nok" for row in judged)
        summary["completion_rate"] = round(ok_count / decisive_count, 3) if decisive_count else None
        summary["correctness_dist"] = {
            status: sum(row.get("correctness") == status for row in judged)
            for status in ("ok", "nok", "no_support")
        }
    if (data.get("options") or {}).get("execution_mode") == "extract_only":
        summary.pop("operation_statistics", None)
    elif (data.get("options") or {}).get("operation_layout") != "multi_group":
        summary["operation_statistics"] = summarize_operation_results(
            current_results,
            total_cases=active_total(data.get("items") or []),
        )
    normalized["summary"] = summary
    return normalized


def export_rows(snapshot: dict, cfg: Any | None = None) -> dict[str, list[dict]]:
    """把一次评测拆成多个 Sheet 的行数据。

    ``数据集明细`` 与 ``逐题结果`` 都以原始 items 为主表，严格按输入顺序
    一一对齐。并发评测导致的完成顺序变化不会影响导出；失败或待评估条目
    仍占据原行，只将评分字段留空。

    逐题结果按维度展开成独立列（维度_X / 理由_X），CSV 与 XLSX 概览
    sheet 均走此格式；任务类使用固定白名单，避免混入其他模块维度和
    内部调试字段。非 compare 模式下仍按垂域分 sheet，便于筛选分析。
    传入 cfg 时，会按 skill 配置保留完整的维度列，N/A 的维度也会导出并在单元格填"N/A"。
    """
    snapshot = _with_operation_compat(snapshot)
    case_snapshot = snapshot
    if snapshot.get("mode") == "operation" and any(item.get("turns") for item in snapshot.get("items") or []):
        snapshot = conversation_export_snapshot(snapshot)
    results = _results_with_identity(snapshot)
    aligned_results = _aligned_results(snapshot, results)
    summary = snapshot.get("summary") or {}
    by_skill = summary.get("by_skill") if isinstance(summary.get("by_skill"), dict) else {}
    overview = by_skill.get("overview") or []
    sections = by_skill.get("sections") or []
    mode = snapshot.get("mode")
    if mode == "fact_check":
        items = snapshot.get("items") or []
        result_rows = []
        for row in aligned_results:
            index = row.get("index")
            item = items[index] if isinstance(index, int) and 0 <= index < len(items) else {}
            result_rows.append({
                "ID": row.get("item_id"), "Query": row.get("query"), "背景": item.get("context") or row.get("context"),
                "回答": item.get("answer") or row.get("answer"), "评估状态": row.get("评估状态"),
                "相关性": RELEVANCE_LABELS.get(row.get("relevance")), "相关性理由": row.get("relevance_reason"),
                "真实性": TRUTHFULNESS_LABELS.get(row.get("truthfulness")), "真实性理由": row.get("truthfulness_reason"),
                "综合理由": row.get("rationale"),
                "待核验事实": json.dumps(row.get("facts") or [], ensure_ascii=False),
                "引用证据": json.dumps(row.get("evidence") or [], ensure_ascii=False),
                "失败原因": row.get("error"),
            })
        return {
            "运行信息": [_run_info(snapshot)],
            "逐题结果": result_rows,
            "汇总指标": [_flatten_dict(summary)] if summary else [],
        }
    multi_operation = (
        mode == "operation"
        and (snapshot.get("options") or {}).get("operation_layout") == "multi_group"
    )

    rows: dict[str, list[dict]] = {
        "数据集明细": (
            _operation_multi_dataset_rows(snapshot)
            if multi_operation
            else _dataset_rows(snapshot, compact_media=mode == "operation")
        ),
        "逐题结果": _result_rows_compact(
            aligned_results,
            _all_dim_names(results, cfg),
        ),
    }
    if mode == "rich_content":
        # 垂域视觉评测：使用中文列名并按固定顺序导出
        rows["逐题结果"] = _rich_content_export_rows(aligned_results)
    elif mode == "operation":
        if multi_operation:
            rows["多组对照"] = _operation_multi_comparison_rows(snapshot)
            rows["逐题结果"] = _operation_multi_result_rows(snapshot)
        else:
            operation_result_rows = _operation_export_rows(
                aligned_results,
                snapshot.get("items") or [],
                dataset_name=str(snapshot.get("dataset_name") or ""),
            )
            rows["逐题结果"] = operation_result_rows
            rows = {
                "评估结果": [
                    _operation_user_result_display_row(row)
                    for row in _operation_user_result_rows(
                        operation_result_rows,
                        snapshot.get("items") or [],
                    )
                ],
                **rows,
            }
    if mode == "operation":
        # “评估结果”已通过共享字段规范生成最终表头；兼容旧的完整
        # “逐题结果”Sheet 时仍转换其中的挂卡字段名称。
        if "逐题结果" in rows:
            rows["逐题结果"] = [
                {_OPERATION_CARD_LABELS.get(key, key): value for key, value in row.items()
                 if multi_operation or key not in _OPERATION_INTERNAL_ROUND_FIELDS}
                for row in rows["逐题结果"]
            ]
    frame_rows = _frame_manifest_rows(
        case_snapshot,
        include_original_video=mode != "operation",
    )
    if frame_rows:
        rows["抽帧清单"] = frame_rows
    rerun_rows = _rerun_record_rows(snapshot)
    if rerun_rows:
        rows["重跑记录"] = rerun_rows
    append_rows = _append_record_rows(snapshot)
    if append_rows:
        rows["追加记录"] = append_rows
    dataset_batch_rows = _dataset_batch_rows(snapshot)
    if dataset_batch_rows:
        rows["导入批次"] = dataset_batch_rows
    dataset_change_rows = _dataset_change_rows(snapshot)
    if dataset_change_rows:
        rows["数据变更记录"] = dataset_change_rows
    if mode == "operation":
        # 任务类只有一个固定垂域，不再生成重复的按垂域拆分表、
        # 失败表和通用垂域统计表。失败与告警仍在“逐题结果”原行展示。
        rows["运行汇总"] = [_operation_run_summary(case_snapshot)]
        if multi_operation and (summary.get("group_summaries") or []):
            rows["实验组汇总"] = list(summary["group_summaries"])
        if not multi_operation:
            rows["统计分布"] = _operation_statistics_export_rows(case_snapshot)
        return rows
    rows["运行信息"] = [_run_info(snapshot)]
    if mode == "compare":
        rows["逐题结果"] = _result_rows(
            aligned_results,
            _all_dim_names(results, cfg),
        )
    else:
        for name, skill_rows, dim_names in _per_skill_sheets(results, cfg):
            rows[name] = _result_rows(skill_rows, dim_names)
    rows["垂域总览"] = overview
    rows["维度问题占比"] = _dim_problem_rows(sections)
    rows["图表数据"] = _chart_rows(summary)
    if summary:
        rows["汇总指标"] = [_flatten_dict(summary, skip_keys={"by_skill"})]
    return rows


def _results_with_identity(snapshot: dict) -> list[dict]:
    """为历史失败结果回填题号和 query，兼容早期不完整快照。"""
    items = snapshot.get("items") or []
    results: list[dict] = []
    for position, result in enumerate(snapshot.get("results") or []):
        row = dict(result)
        raw_index = row.get("index", position)
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            index = position
        item = items[index] if 0 <= index < len(items) else {}
        if item and not is_item_active(item):
            continue
        if not row.get("item_id"):
            row["item_id"] = item.get("id") or f"q{index}"
        if not row.get("query"):
            row["query"] = item.get("query") or item.get("question") or ""
        row["评估状态"] = "评估失败" if row.get("error") else "已完成"
        results.append(row)
    return results


def _aligned_results(snapshot: dict, results: list[dict]) -> list[dict]:
    """按输入 items 左连接结果；运行中/失败条目也保留固定行位。"""
    items = snapshot.get("items") or []
    if not items:
        return results

    by_index: dict[int, dict] = {}
    by_item_id: dict[str, dict] = {}
    for result in results:
        try:
            index = int(result.get("index"))
        except (TypeError, ValueError):
            index = -1
        if index >= 0:
            by_index[index] = result
        item_id = str(result.get("item_id") or "").strip()
        if item_id:
            by_item_id[item_id] = result

    aligned: list[dict] = []
    progress = snapshot.get("item_progress") or {}
    for index, item in enumerate(items):
        if not is_item_active(item):
            continue
        item_id = str(item.get("id") or f"q{index}")
        result = by_index.get(index) or by_item_id.get(item_id)
        if result is not None:
            export_row = {
                "数据集序号": index + 1,
                "index": index,
                "item_id": item_id,
                "query": item.get("query") or item.get("question") or "",
            }
            export_row.update(result)
            aligned.append(export_row)
            continue
        progress_row = progress.get(str(index)) or progress.get(index) or {}
        status = progress_row.get("status")
        export_status = "评估失败" if status == "error" else "待评估"
        aligned.append({
            "数据集序号": index + 1,
            "index": index,
            "item_id": item_id,
            "query": item.get("query") or item.get("question") or "",
            "context": item.get("context") or "",
            "评估状态": export_status,
            "error": progress_row.get("error") or (
                progress_row.get("message") if status == "error" else ""
            ),
        })
    return aligned


_RUNTIME_ITEM_FIELDS = {
    "_answer_image",
    "_profile_images",
    "_profile_documents",
    "_profile_files",
    "source_line",  # 接口批跑无 source_data 时由系统生成，导出时单独写入
    "frames",
    "frame_count",
    "media",
    "video_name",
    "duration",
    "source_data",
    "dataset_status",
    "dataset_revision",
    "dataset_source_batch_id",
}

# 任务类“逐题结果”只保留分析和定位问题所需的字段。
# 字段顺序同时也是 Excel 列顺序。
_OPERATION_EXPORT_COLUMNS = (
    "数据集序号",
    "item_id",
    "index",
    "序号",
    "sessionid",
    "query",
    "video_path",
    "分享链接",
    "评估分段",
    "分段来源数据集",
    "数据版本",
    "来源批次ID",
    "query_images",
    "query_image_count",
    "抽帧张数",
    "context",
    "answer",
    "picture_path",
    "picture_obs_url",
    "Provider",
    "Provider ID",
    "模型",
    "Provider版本",
    "task_type",
    "execution_routes",
    "链路类型",
    "route_status",
    "route_evidence",
    "route_rationale",
    "correctness",
    "judge_correctness",
    "issue_types",
    "need_review_cate",
    "card_presence",
    "card_types",
    "card_suitability",
    "card_suitability_reason",
    "cards",
    "is_low_level",
    "total",
    "维度_操作完成度",
    "理由_操作完成度",
    "维度_步骤正确性",
    "理由_步骤正确性",
    "rationale",
    "latency_s",
    "重跑次数",
    "最后重跑时间",
    "评估状态",
    "error",
    "video_prepare_warnings",
)

_OPERATION_ROUTE_DISPLAY = {
    "fast_system": "快系统",
    "skill": "skill",
    "jarvis": "贾维斯",
    "other": "其他",
}

_OPERATION_GROUP_ROLE_DISPLAY = {
    "control": "对照组",
    "experiment": "实验组",
}


def _operation_group_role_zh(value: Any) -> str:
    raw = str(value or "experiment")
    return _OPERATION_GROUP_ROLE_DISPLAY.get(raw, raw)


def _format_operation_routes_zh(value: Any) -> str:
    """将任务类执行链路转换为适合人工查看的中文文本。"""
    if isinstance(value, str):
        routes = [part.strip() for part in re.split(r"[；;,]", value) if part.strip()]
    elif isinstance(value, (list, tuple)):
        routes = [str(part).strip() for part in value if str(part).strip()]
    else:
        routes = []
    return "；".join(_OPERATION_ROUTE_DISPLAY.get(route, route) for route in routes)


def _operation_export_rows(
    results: list[dict],
    items: list[dict],
    *,
    dataset_name: str = "",
) -> list[dict]:
    """将任务类结果转为固定列。

    原始数据集字段由“数据集明细”完整保留；这里只展示任务类的
    核心评估字段。结果缺失时从原始 item 回填输入字段，评分字段留空。
    """
    export: list[dict] = []
    show_personal = any(r.get("personalization") for r in results)
    inputs = [operation_display_inputs(item) for item in items]
    columns = _OPERATION_EXPORT_COLUMNS
    if any(inputs):
        columns = with_personal_inputs(columns)
    for position, result in enumerate(results):
        raw_index = result.get("index", position)
        try:
            item_index = int(raw_index)
        except (TypeError, ValueError):
            item_index = position
        item = items[item_index] if 0 <= item_index < len(items) else {}
        source = _source_data_for_item(item)
        item_id = result.get("item_id") or item.get("id") or f"q{position}"
        source_video_path = source.get("video_path")
        if source_video_path is None:
            source_video_path = _project_relative_path(item.get("video_path"))
        session_id = ""
        for session_key in ("sessionid", "session_id", "sessionId"):
            if session_key in source:
                session_id = source.get(session_key)
                break
        rubric = result.get("rubric") or {}
        reasons = result.get("rubric_reasons") or {}
        values = {
            "数据集序号": result.get("数据集序号", position + 1),
            "评估分段": item.get("evaluation_segment_no") or 1,
            "分段来源数据集": (
                item.get("evaluation_source_dataset") or dataset_name
            ),
            "数据版本": int(item.get("dataset_revision") or 1),
            "来源批次ID": item.get("dataset_source_batch_id") or "",
            "item_id": item_id,
            "index": (
                source.get("index")
                if "index" in source else item.get("index", "")
            ),
            "序号": _jsonl_sequence(source, item, str(item_id)),
            "sessionid": session_id,
            "query": result.get("query") or item.get("query") or item.get("question") or "",
            "query_images": "\n".join(
                _project_relative_path(path)
                for path in (
                    result.get("query_images")
                    or item.get("query_images")
                    or source.get("query_images")
                    or []
                )
            ),
            "query_image_count": result.get("query_image_count") or len(
                item.get("query_images") or []
            ),
            "抽帧张数": len(item.get("frames") or []),
            "video_path": source_video_path,
            "分享链接": _first_export_value(
                source.get("分享链接"),
                source.get("share_url"),
                source.get("share_link"),
            ),
            "context": result.get("context") or item.get("context") or "",
            "answer": result.get("answer") or item.get("answer") or "",
            **answer_image_fields(item),
            "Provider": result.get("judge_provider", ""),
            "Provider ID": result.get("judge_provider_id", ""),
            "模型": result.get("judge_model", ""),
            "Provider版本": result.get("judge_provider_revision", ""),
            "task_type": result.get("task_type", ""),
            "execution_routes": result.get("execution_routes", ""),
            "链路类型": _format_operation_routes_zh(
                result.get("execution_routes", "")
            ),
            "route_status": result.get("route_status", ""),
            "route_evidence": result.get("route_evidence", ""),
            "route_rationale": result.get("route_rationale", ""),
            "correctness": result.get("correctness", ""),
            "judge_correctness": result.get("judge_correctness", ""),
            "issue_types": result.get("issue_types", ""),
            "need_review_cate": result.get("need_review_cate", ""),
            "card_presence": result.get("card_presence", ""),
            "card_types": result.get("card_types", ""),
            "card_suitability": result.get("card_suitability", ""),
            "card_suitability_reason": result.get("card_suitability_reason", ""),
            "cards": result.get("cards", []),
            "is_low_level": result.get("is_low_level", ""),
            "total": result.get("total", ""),
            "维度_操作完成度": rubric.get("操作完成度", ""),
            "理由_操作完成度": reasons.get("操作完成度", ""),
            "维度_步骤正确性": rubric.get("步骤正确性", ""),
            "理由_步骤正确性": reasons.get("步骤正确性", ""),
            "rationale": result.get("rationale", ""),
            "latency_s": result.get("latency_s", ""),
            "重跑次数": result.get("rerun_count", 0),
            "最后重跑时间": _format_ts(result.get("last_rerun_at")),
            "评估状态": result.get("评估状态", ""),
            "error": result.get("error", ""),
            "video_prepare_warnings": result.get("video_prepare_warnings", ""),
        }
        for key in ("execution_routes", "issue_types", "need_review_cate", "card_types", "video_prepare_warnings"):
            if isinstance(values[key], list):
                values[key] = "；".join(str(value) for value in values[key])
        if isinstance(values["cards"], (list, dict)):
            values["cards"] = json.dumps(values["cards"], ensure_ascii=False)
        if isinstance(values["route_evidence"], (list, dict)):
            values["route_evidence"] = json.dumps(
                values["route_evidence"], ensure_ascii=False
            )
        if 0 <= item_index < len(inputs):
            values.update(inputs[item_index])
        exported = {key: values.get(key, "") for key in columns}
        if show_personal:
            exported.update(display_scores(result))
        if "is_result_row" in item:
            exported.update({key: item[key] for key in ("case_id", "turn_index", "turn_count", "is_result_row")})
            if not item["is_result_row"]:
                _clear_conversation_evaluation(exported)
        if item.get("evaluation_scope") == "latest_turn":
            exported.update({key: item[key] for key in ("case_id", "conversation_id", "turn_index", "turn_count", "evaluation_scope") if key in item})
        export.append(exported)
    return export


def _first_export_value(*values: Any) -> Any:
    """选择第一个非空导出值，同时保留 0 和 False。"""
    for value in values:
        if value is not None and value != "":
            return value
    return ""


def _operation_user_result_rows(
    result_rows: list[dict],
    items: list[dict],
) -> list[dict]:
    """生成面向用户的普通任务类“评估结果”表。"""
    rows: list[dict] = []
    for position, result in enumerate(result_rows):
        try:
            item_index = int(result.get("数据集序号", position + 1)) - 1
        except (TypeError, ValueError):
            item_index = position
        item = items[item_index] if 0 <= item_index < len(items) else {}
        source = _source_data_for_item(item)

        issue_types = _first_export_value(
            result.get("issue_types"),
            source.get("issue_types"),
            source.get("issue_type"),
        )
        if isinstance(issue_types, (list, tuple, set)):
            issue_types = "；".join(str(value) for value in issue_types)

        review_categories = _first_export_value(
            result.get("need_review_cate"), source.get("need_review_cate")
        )
        if isinstance(review_categories, (list, tuple, set)):
            review_categories = "；".join(str(value) for value in review_categories)
        card_types = _first_export_value(result.get("card_types"), source.get("card_types"))
        if isinstance(card_types, (list, tuple, set)):
            card_types = "；".join(str(value) for value in card_types)

        values = {
            "数据集序号": result.get("数据集序号", position + 1),
            **operation_result_identity_fields(source, item.get("id", "")),
            "item_id": result.get("item_id") or item.get("id") or f"q{position}",
            "index": _first_export_value(result.get("index"), source.get("index")),
            "session_id": _first_export_value(
                source.get("session_id"),
                source.get("sessionid"),
                source.get("sessionId"),
                result.get("sessionid"),
            ),
            **operation_round_export_fields(item, source),
            "query": _first_export_value(
                result.get("query"),
                source.get("query"),
                item.get("query"),
                item.get("question"),
            ),
            "context": _first_export_value(
                result.get("context"), source.get("context"), item.get("context")
            ),
            "attachment_path": _first_export_value(
                result.get("attachment_path"), source.get("attachment_path")
            ),
            "attachment_url_domain": _first_export_value(
                result.get("attachment_url_domain"),
                source.get("attachment_url_domain"),
            ),
            "attachment_url_ip": _first_export_value(
                result.get("attachment_url_ip"), source.get("attachment_url_ip")
            ),
            "picture_path": "",
            "picture_obs_url": "",
            **answer_image_fields(item),
            "answer": _first_export_value(
                result.get("answer"), source.get("answer"), item.get("answer")
            ),
            "correctness": _first_export_value(
                result.get("correctness"), source.get("correctness")
            ),
            "issue_types": issue_types,
            "need_review_cate": review_categories,
            "card_presence": _first_export_value(result.get("card_presence"), source.get("card_presence")),
            "card_types": card_types,
            "card_suitability": _first_export_value(result.get("card_suitability"), source.get("card_suitability")),
            "card_suitability_reason": _first_export_value(result.get("card_suitability_reason"), source.get("card_suitability_reason")),
            "rationale": _first_export_value(
                result.get("rationale"), source.get("rationale")
            ),
            "is_low_level": _first_export_value(
                result.get("is_low_level"), source.get("is_low_level")
            ),
            "total": _first_export_value(result.get("total"), source.get("total")),
            "维度_操作完成度": _first_export_value(
                result.get("维度_操作完成度"), source.get("维度_操作完成度")
            ),
            "理由_操作完成度": _first_export_value(
                result.get("理由_操作完成度"), source.get("理由_操作完成度")
            ),
            "维度_步骤正确性": _first_export_value(
                result.get("维度_步骤正确性"), source.get("维度_步骤正确性")
            ),
            "理由_步骤正确性": _first_export_value(
                result.get("理由_步骤正确性"), source.get("理由_步骤正确性")
            ),
            "latency_s": _first_export_value(
                result.get("latency_s"), source.get("latency_s")
            ),
            "分享链接": _first_export_value(
                result.get("分享链接"),
                result.get("share_url"),
                result.get("share_link"),
                source.get("分享链接"),
                source.get("share_url"),
                source.get("share_link"),
            ),
            "video_path": _first_export_value(
                result.get("video_path"), source.get("video_path")
            ),
            "video_url_domain": _first_export_value(
                result.get("video_url_domain"), source.get("video_url_domain")
            ),
            "video_url_ip": _first_export_value(
                result.get("video_url_ip"), source.get("video_url_ip")
            ),
            "录屏时长": _first_export_value(
                source.get("耗时"),
                source.get("录屏时长"),
                source.get("录屏时长（秒）"),
                source.get("duration"),
                item.get("duration"),
            ),
            "task_start_time": _first_export_value(
                source.get("task_start_time"), item.get("task_start_time"), result.get("task_start_time")
            ),
            "task_end_time": _first_export_value(
                source.get("task_end_time"), item.get("task_end_time"), result.get("task_end_time")
            ),
        }
        # Explicit empty results are authoritative. Old evaluation columns in
        # the input belong in 数据集明细, not in a new/failed/pending verdict.
        for key in values:
            if key in result and _is_operation_evaluation_field(key):
                value = result[key]
                values[key] = "；".join(str(part) for part in value) if isinstance(value, (list, tuple, set)) else value
        if item.get("is_result_row") is False:
            _clear_conversation_evaluation(values)
        projected = {key: values[key] for key in _OPERATION_USER_RESULT_COLUMNS}
        projected.update({key: result[key] for key in (*PERSONAL_INPUT_COLUMNS, *DISPLAY_COLUMNS) if key in result})
        if "is_result_row" in item:
            projected.update({key: item[key] for key in ("case_id", "turn_index", "turn_count", "is_result_row")})
        if item.get("evaluation_scope") == "latest_turn":
            projected.update({key: item[key] for key in ("case_id", "conversation_id", "turn_count", "evaluation_scope") if key in item})
        rows.append(projected)
    return rows


_OPERATION_EVALUATION_FIELDS = frozenset({
    "correctness", "judge_correctness", "issue_types", "need_review_cate", "rationale",
    "is_low_level", "total", "latency_s", "task_type", "cards", "card_presence", "card_types",
    "card_suitability", "card_suitability_reason", "execution_routes", "route_status", "route_evidence",
    "route_rationale", "链路类型", "error", "评估状态", "video_prepare_warnings",
    "Provider", "Provider ID", "模型", "Provider版本", "重跑次数", "最后重跑时间",
})


def _is_operation_evaluation_field(key: str) -> bool:
    return key in _OPERATION_EVALUATION_FIELDS or key.startswith(("维度_", "理由_"))


def _clear_conversation_evaluation(row: dict) -> None:
    """Continuation blanks are not pending/failed evaluations, even with source scores."""
    for key in row:
        if _is_operation_evaluation_field(key):
            row[key] = ""


def _operation_multi_case_results(snapshot: dict) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for position, result in enumerate(snapshot.get("results") or []):
        try:
            index = int(result.get("index", position))
        except (TypeError, ValueError):
            index = position
        rows[index] = result
    return rows


def _operation_multi_dataset_rows(snapshot: dict) -> list[dict]:
    """多组数据集明细：每个 case 的每个实验组占一行。"""
    rows: list[dict] = []
    for case_index, case in enumerate(snapshot.get("items") or []):
        for variant in case.get("group_variants") or []:
            item = variant.get("item") if isinstance(variant.get("item"), dict) else {}
            source = _source_data_for_item(item) if item else {}
            frames = [str(path) for path in (item.get("frames") or [])]
            row: dict[str, Any] = {
                "数据集序号": case_index + 1,
                "case_id": case.get("case_id") or case.get("id") or "",
                "实验组": variant.get("group_name") or variant.get("group_id") or "",
                "数据组角色": _operation_group_role_zh(variant.get("group_role")),
                "group_id": variant.get("group_id") or "",
                "数据集文件": variant.get("dataset_name") or "",
                "availability": variant.get("availability") or "missing",
                "id": item.get("id") or "",
                "query": item.get("query") or case.get("query") or "",
            }
            for key, value in source.items():
                row.setdefault(key, value)
            row.update(operation_round_export_fields(item, source))
            row["录屏项目相对路径"] = _project_relative_path(item.get("video_path"))
            row["抽帧目录项目相对路径"] = (
                _project_relative_path(Path(frames[0]).parent) if frames else ""
            )
            rows.append(row)
    return rows


def _operation_multi_result_rows(snapshot: dict) -> list[dict]:
    """多组逐题结果：按 case × 实验组展开，便于筛选和二次统计。"""
    results_by_index = _operation_multi_case_results(snapshot)
    rows: list[dict] = []
    for case_index, case in enumerate(snapshot.get("items") or []):
        case_result = results_by_index.get(case_index) or {}
        result_by_group = {
            str(row.get("group_id") or ""): row
            for row in (case_result.get("group_results") or [])
        }
        for variant in case.get("group_variants") or []:
            group_id = str(variant.get("group_id") or "")
            item = variant.get("item") if isinstance(variant.get("item"), dict) else {}
            group_result = result_by_group.get(group_id) or {}
            merged = {
                **group_result,
                "数据集序号": case_index + 1,
                "item_id": group_result.get("item_id") or item.get("id") or "",
                "query": group_result.get("query") or item.get("query") or case.get("query") or "",
                "评估状态": (
                    "缺少输入" if not item else
                    "评估失败" if group_result.get("error") else
                    "已完成" if group_result else "待评估"
                ),
            }
            base = _operation_export_rows([merged], [item])[0]
            rows.append({
                "case_id": case.get("case_id") or case.get("id") or "",
                "实验组": variant.get("group_name") or group_id,
                "数据组角色": _operation_group_role_zh(variant.get("group_role")),
                "group_id": group_id,
                "数据集文件": variant.get("dataset_name") or "",
                "availability": variant.get("availability") or "missing",
                "evaluation_strategy": case_result.get("evaluation_strategy")
                or case.get("evaluation_strategy") or "",
                "失败阶段": case_result.get("failure_stage") or "",
                "输入图片数": group_result.get("submitted_image_count") or 0,
                "Case总耗时（秒）": case_result.get("duration_s") or "",
                **base,
            })
    return rows


def _operation_multi_comparison_rows(snapshot: dict) -> list[dict]:
    """每个 case 一行、每个实验组一组关键列，供横向对照。"""
    results_by_index = _operation_multi_case_results(snapshot)
    rows: list[dict] = []
    for case_index, case in enumerate(snapshot.get("items") or []):
        case_result = results_by_index.get(case_index) or {}
        result_by_group = {
            str(row.get("group_id") or ""): row
            for row in (case_result.get("group_results") or [])
        }
        row: dict[str, Any] = {
            "数据集序号": case_index + 1,
            "case_id": case.get("case_id") or case.get("id") or "",
            "query": case.get("query") or "",
            "对齐状态": case.get("alignment_status") or "",
            "对齐警告": "；".join(case.get("alignment_warnings") or []),
            "评估策略": case_result.get("evaluation_strategy")
            or case.get("evaluation_strategy") or "",
            "失败阶段": case_result.get("failure_stage") or "",
            "输入图片总数": case_result.get("input_image_count") or 0,
            "Case总耗时（秒）": case_result.get("duration_s") or "",
        }
        for variant in case.get("group_variants") or []:
            group_id = str(variant.get("group_id") or "")
            group_name = str(variant.get("group_name") or group_id)
            role_name = _operation_group_role_zh(variant.get("group_role"))
            result = result_by_group.get(group_id) or {}
            prefix = f"{role_name}｜{group_name}_"
            row[f"{prefix}correctness"] = result.get("correctness") or ""
            issue_types = result.get("issue_types") or []
            row[f"{prefix}issue_types"] = (
                "；".join(str(value) for value in issue_types)
                if isinstance(issue_types, list) else issue_types
            )
            review_categories = result.get("need_review_cate") or []
            row[f"{prefix}need_review_cate"] = (
                "；".join(str(value) for value in review_categories)
                if isinstance(review_categories, list) else review_categories
            )
            row[f"{prefix}是否挂卡"] = result.get("card_presence") or ""
            row[f"{prefix}卡片类型"] = "；".join(
                str(value) for value in (result.get("card_types") or [])
            )
            row[f"{prefix}卡片合适判断"] = result.get("card_suitability") or ""
            row[f"{prefix}卡片合适判断原因"] = result.get("card_suitability_reason") or ""
            routes = result.get("execution_routes") or []
            row[f"{prefix}执行链路"] = _format_operation_routes_zh(routes)
            row[f"{prefix}rationale"] = result.get("rationale") or ""
            row[f"{prefix}输入图片数"] = result.get("submitted_image_count") or 0
            row[f"{prefix}模型耗时（秒）"] = result.get("latency_s") or ""
            row[f"{prefix}状态"] = result.get("evaluation_status") or (
                "missing_input" if variant.get("item") is None else "pending"
            )
        rows.append(row)
    return rows


def operation_item_result_row(snapshot: dict, item_index: int) -> dict:
    """返回与任务类 Excel 逐题结果同字段的单题映射，证据保留 JSON 类型。"""
    normalized = _with_operation_compat(snapshot)
    items = normalized.get("items") or []
    if item_index < 0 or item_index >= len(items):
        raise IndexError("item_index 超出数据集范围")

    results = _results_with_identity(normalized)
    aligned = _aligned_results(normalized, results)
    rows = _operation_export_rows(
        aligned,
        items,
        dataset_name=str(normalized.get("dataset_name") or ""),
    )
    row = dict(rows[item_index])
    row.update(personalization_labels(aligned[item_index]))

    raw_evidence = aligned[item_index].get("route_evidence") or []
    if isinstance(raw_evidence, str):
        try:
            raw_evidence = json.loads(raw_evidence)
        except (json.JSONDecodeError, TypeError):
            raw_evidence = []
    if not isinstance(raw_evidence, list):
        raw_evidence = []

    evidence: list[dict] = []
    for raw_item in raw_evidence:
        if not isinstance(raw_item, dict):
            continue
        route = str(raw_item.get("route") or "")
        evidence.append({
            **raw_item,
            "route": route,
            "route_name": _OPERATION_ROUTE_DISPLAY.get(route, route),
        })
    row["route_evidence"] = evidence
    return row

# 垂域视觉评测（rich_content）Excel/CSV 导出列：与前端展示一致，按此顺序输出
_RICH_CONTENT_EXPORT_COLUMNS: list[tuple[str, str]] = [
    ("item_id", "题号"),
    ("query", "Query"),
    ("context", "context"),
    ("category_display", "垂域"),
    ("answer_text", "answer_text"),
    ("card_presence_label", "是否有卡片"),
    ("card_count", "卡片数量"),
    ("card_types", "卡片种类"),
    ("card_contents", "卡片内容"),
    ("superlink_presence_label", "Superlink是否存在"),
    ("superlink_count", "Superlink数量"),
    ("superlink_texts", "Superlink文字"),
    ("card_suitability", "卡片是否合适"),
    ("card_suitability_reason", "卡片不合适原因"),
    ("superlink_suitability", "Superlink是否合适"),
    ("superlink_suitability_reason", "Superlink不合适原因"),
    ("answer_coverage", "回答覆盖"),
    ("needs_review_label", "识别是否需要人工复查"),
    ("review_reason", "需要复核的原因"),
    ("problem_solved", "评价是否解决了用户问题"),
    ("problem_solved_reason", "评价的原因"),
    ("answer_issues", "回答的内容有什么问题"),
    ("rationale", "识别结论"),
    ("latency_s", "耗时"),
    ("rerun_count", "重跑次数"),
    ("last_rerun_at", "最后重跑时间"),
]

# 列表类字段取值后需要拼接为字符串
_RICH_CONTENT_LIST_FIELDS = {"card_types", "card_contents", "superlink_texts"}

# 枚举值 → 展示值映射
_RICH_CONTENT_DISPLAY_MAP: dict[str, dict[str, str]] = {
    "answer_coverage": {"complete": "完整", "partial": "部分", "unclear": "不确定"},
    "card_suitability": {
        "ok": "OK",
        "nok": "NOK",
        "suitable": "合适",
        "partially_suitable": "部分合适",
        "unsuitable": "不合适",
        "unclear": "不确定",
        "not_applicable": "N/A",
    },
    "superlink_suitability": {
        "ok": "OK",
        "nok": "NOK",
        "suitable": "合适",
        "partially_suitable": "部分合适",
        "unsuitable": "不合适",
        "unclear": "不确定",
        "not_applicable": "N/A",
    },
    "problem_solved": {"ok": "OK", "nok": "NOK", "need_review": "需复查"},
}


def _rich_content_export_rows(results: list[dict]) -> list[dict]:
    """将 rich_content 结果行按导出列顺序重排并转换为中文列名，列与前端展示一致。"""
    export: list[dict] = []
    for row in results:
        export_row: dict[str, Any] = {}
        for key, label in _RICH_CONTENT_EXPORT_COLUMNS:
            value = row.get(key)
            if value is None:
                value = ""
            if key in _RICH_CONTENT_LIST_FIELDS and isinstance(value, list):
                value = "；".join(str(v) for v in value)
            if key in _RICH_CONTENT_DISPLAY_MAP and value:
                value = _RICH_CONTENT_DISPLAY_MAP[key].get(str(value), value)
            if key == "last_rerun_at" and value:
                value = _format_ts(value)
            export_row[label] = value
        export.append(export_row)
    return export


def _project_relative_path(
    value: Any,
    project_root: Path | None = None,
) -> str:
    """把项目内路径转为稳定的 POSIX 相对路径；项目外路径返回空。"""
    if value is None or str(value).strip() == "":
        return ""
    if str(value).strip().lower().startswith(("http://", "https://")):
        return ""
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        return path.as_posix()
    root = project_root or PROJECT_ROOT
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return ""


def _source_data_for_item(item: dict) -> dict:
    source = item.get("source_data")
    if isinstance(source, dict):
        normalized = dict(source)
        metadata = normalized.get("metadata")
        if isinstance(metadata, dict):
            for key, value in metadata.items():
                normalized.setdefault(str(key), value)
        return normalized
    # 旧历史没有 source_data：尽量从规范化 item 回填，不暴露运行时绝对帧列表。
    normalized = {
        key: value
        for key, value in item.items()
        if key not in _RUNTIME_ITEM_FIELDS
    }
    metadata = normalized.get("metadata")
    if isinstance(metadata, dict):
        for key, value in metadata.items():
            normalized.setdefault(str(key), value)
    return normalized


def _dataset_rows(snapshot: dict, *, compact_media: bool = False) -> list[dict]:
    rows: list[dict] = []
    for index, item in enumerate(snapshot.get("items") or []):
        if not is_item_active(item):
            continue
        source = _source_data_for_item(item)
        row: dict[str, Any] = {
            "数据集序号": index + 1,
            **operation_result_identity_fields(source, item.get("id") or f"q{index}"),
            "评估分段": item.get("evaluation_segment_no") or 1,
            "分段来源数据集": (
                item.get("evaluation_source_dataset")
                or snapshot.get("dataset_name")
                or ""
            ),
            "数据状态": item.get("dataset_status") or "active",
            "数据版本": int(item.get("dataset_revision") or 1),
            "来源批次ID": item.get("dataset_source_batch_id") or "",
            "source_line": item.get("source_line") or index + 1,
            "query": item.get("query") or item.get("question") or "",
        }
        for key, value in source.items():
            if key not in row:
                row[key] = value
        if snapshot.get("mode") == "operation":
            row.update(operation_round_export_fields(item, source))

        frames = [str(path) for path in (item.get("frames") or [])]
        video_runtime_path = item.get("video_path") or (
            (item.get("media") or [""])[0]
        )
        frame_dir = (
            _project_relative_path(Path(frames[0]).parent)
            if frames else ""
        )
        media_fields = {
            "用户输入图片项目相对路径": "\n".join(
                _project_relative_path(path)
                for path in (item.get("query_images") or [])
            ),
            "录屏项目相对路径": _project_relative_path(video_runtime_path),
            "抽帧目录项目相对路径": frame_dir,
        }
        if not compact_media:
            frame_project_paths = [
                path for path in (
                    _project_relative_path(frame)
                    for frame in frames
                )
                if path
            ]
            media_fields.update({
                "帧项目相对路径": "\n".join(frame_project_paths),
                "抽帧数量": item.get("frame_count") or len(frames),
                "录屏时长（秒）": item.get("duration") or "",
            })
        row.update(media_fields)
        if item.get("evaluation_scope") == "latest_turn":
            row.update({key: item[key] for key in ("case_id", "conversation_id", "turn_count", "evaluation_scope") if key in item})
            if "turn_index" not in source:
                row["turn_index"] = item.get("turn_index")
        rows.append(row)
    return rows


def _frame_metadata(frame_dir: Path) -> tuple[dict[int, dict], dict]:
    metadata_path = frame_dir / "keyframes.json"
    if not metadata_path.is_file():
        return {}, {}
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, {}
    selected = {
        int(row.get("index")): row
        for row in (metadata.get("selected") or [])
        if isinstance(row, dict) and isinstance(row.get("index"), int)
    }
    return selected, metadata


def _frame_manifest_rows(
    snapshot: dict,
    *,
    include_original_video: bool = True,
) -> list[dict]:
    """生成一帧一行的导出清单；没有成功抽帧的条目也保留一行。"""
    rows: list[dict] = []
    manifest_items: list[tuple[int, dict, dict]] = []
    multi_operation = (
        snapshot.get("mode") == "operation"
        and (snapshot.get("options") or {}).get("operation_layout") == "multi_group"
    )
    for item_index, case in enumerate(snapshot.get("items") or []):
        if not multi_operation and not is_item_active(case):
            continue
        if multi_operation:
            for variant in case.get("group_variants") or []:
                item = variant.get("item")
                if isinstance(item, dict):
                    manifest_items.append((item_index, item, variant))
        else:
            manifest_items.append((item_index, case, {}))
    for item_index, item, variant in manifest_items:
        if not (
            item.get("video_path")
            or item.get("media")
            or item.get("frames")
            or _source_data_for_item(item).get("video_path")
        ):
            continue
        frames = [Path(str(path)) for path in (item.get("frames") or [])]
        selected, _ = _frame_metadata(frames[0].parent) if frames else ({}, {})
        base = {
            "数据集序号": item_index + 1,
            "实验组": variant.get("group_name") or "",
            "数据组角色": _operation_group_role_zh(variant.get("group_role")),
            "group_id": variant.get("group_id") or "",
            "id": item.get("id") or f"q{item_index}",
            "query": item.get("query") or item.get("question") or "",
            "录屏项目相对路径": _project_relative_path(item.get("video_path")),
        }
        if include_original_video:
            source = _source_data_for_item(item)
            source_video = source.get("video_path") or item.get("video_path") or ""
            base["原始video_path"] = source_video
        if not frames:
            rows.append({
                **base,
                "帧序号": "",
                "帧项目相对路径": "",
                "时间点": "",
                "来源": "",
                "保留原因": "",
                "抽帧状态": "无抽帧结果",
            })
            continue
        for frame_index, frame in enumerate(frames, start=1):
            info = selected.get(frame_index) or {}
            rows.append({
                **base,
                "帧序号": frame_index,
                "帧项目相对路径": _project_relative_path(frame),
                "时间点": info.get("time", ""),
                **({"轮次": info.get("turn_index", "")} if item.get("turns") else {}),
                "来源": info.get("source", ""),
                "保留原因": info.get("keep_reason", ""),
                "抽帧状态": "已生成" if frame.is_file() else "文件缺失",
            })
    return rows


def _skill_dim_names(skill_name: str, cfg: Any | None) -> list[str] | None:
    """根据垂域 skill 名返回该 skill 配置的一级维度名；cfg 未传时返回 None。"""
    if cfg is None:
        return None
    skill = cfg.domain_skills.get(skill_name) if getattr(cfg, "domain_skills", None) else None
    if skill and getattr(skill, "rubrics", None):
        return [d.name for d in skill.rubrics]
    if getattr(cfg, "rubrics", None):
        return [d.name for d in cfg.rubrics]
    return None


def _all_dim_names(results: list[dict], cfg: Any | None) -> list[str] | None:
    """取所有结果涉及 skill 的维度名并集；cfg 未传时返回 None。"""
    if cfg is None or not results:
        return None
    names = set()
    for r in results:
        names.update(_skill_dim_names(r.get("category") or "default", cfg) or [])
    return sorted(names) if names else None


def _run_info(snapshot: dict) -> dict:
    created = snapshot.get("created_at")
    updated = snapshot.get("updated_at")
    run_state = batch_run_state(
        snapshot.get("status"),
        snapshot.get("items") or [],
        snapshot.get("results") or [],
    )
    return {
        "task_id": snapshot.get("task_id"),
        "dataset_name": snapshot.get("dataset_name") or "",
        "note": snapshot.get("note") or "",
        "mode": snapshot.get("mode"),
        "status": run_state["status"],
        "total": run_state["total"],
        "done": run_state["progress"],
        "processed": run_state["processed"],
        "created_at": _format_ts(created),
        "updated_at": _format_ts(updated),
        "started_at": _format_ts(snapshot.get("started_at")),
        "finished_at": _format_ts(snapshot.get("finished_at")),
        "duration_s": _stored_timing(snapshot)["duration_s"],
        "options": snapshot.get("options") or {},
        **_judge_backend_summary(snapshot),
        "error": snapshot.get("error") or "",
        "rerun_count": len(snapshot.get("rerun_history") or []),
        "append_count": len(snapshot.get("append_history") or []),
    }


def _rerun_record_rows(snapshot: dict) -> list[dict]:
    """把批次级重跑审计展开为一题一行，便于 Excel 追溯和筛选。"""
    items = snapshot.get("items") or []
    rows: list[dict] = []
    for attempt in snapshot.get("rerun_history") or []:
        attempt_backend = attempt.get("judge_backend") or {}
        attempt_rate_limit = attempt.get("request_rate_limit") or {}
        detail_by_index = {
            int(detail["index"]): detail
            for detail in (attempt.get("items") or [])
            if isinstance(detail, dict) and str(detail.get("index", "")).isdigit()
        }
        for raw_index in attempt.get("item_indices") or []:
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue
            item = items[index] if 0 <= index < len(items) else {}
            detail = detail_by_index.get(index, {})
            rows.append({
                "重跑批次": attempt.get("attempt_no", ""),
                "attempt_id": attempt.get("attempt_id", ""),
                "数据集序号": index + 1,
                "item_id": detail.get("item_id") or item.get("id") or f"q{index}",
                "query": item.get("query") or item.get("question") or "",
                "批次状态": attempt.get("status", ""),
                "单题状态": detail.get("status") or (
                    "未执行" if attempt.get("status") in {"cancelled", "interrupted"} else ""
                ),
                "重跑前状态": detail.get("previous_status", ""),
                "correctness": detail.get("correctness", ""),
                "total": detail.get("total", ""),
                "latency_s": detail.get("latency_s", ""),
                "Provider": detail.get("judge_provider") or attempt_backend.get("provider_name") or "角色默认配置",
                "Provider ID": detail.get("judge_provider_id") or attempt_backend.get("provider_id") or "",
                "模型": detail.get("judge_model") or attempt_backend.get("model") or "",
                "Provider版本": detail.get("judge_provider_revision") or attempt_backend.get("provider_revision") or "",
                "限速请求数": attempt_rate_limit.get("max_requests", ""),
                "限速窗口（秒）": attempt_rate_limit.get("window_seconds", ""),
                "开始时间": _format_ts(attempt.get("started_at")),
                "完成时间": _format_ts(detail.get("finished_at") or attempt.get("finished_at")),
                "批次耗时（秒）": attempt.get("duration_s", ""),
                "error": detail.get("error") or attempt.get("error") or "",
            })
    return rows


def _append_record_rows(snapshot: dict) -> list[dict]:
    """把分段追加评估记录展开为一批一行。"""
    rows: list[dict] = []
    for attempt in snapshot.get("append_history") or []:
        backend = attempt.get("judge_backend") or {}
        rate_limit = attempt.get("request_rate_limit") or {}
        rows.append({
            "追加批次": attempt.get("segment_no", ""),
            "append_id": attempt.get("append_id", ""),
            "来源数据集": attempt.get("source_dataset_name", ""),
            "本次评估题数": attempt.get("total", 0),
            "完成题数": attempt.get("done", 0),
            "实际新增": attempt.get("inserted_count", attempt.get("total", 0)),
            "覆盖重跑": attempt.get("replaced_count", 0),
            "保留旧数据": attempt.get("skipped_count", 0),
            "冲突题数": attempt.get("conflict_count", 0),
            "批次状态": attempt.get("status", ""),
            "新增索引": "；".join(
                str(index + 1) for index in (attempt.get("item_indices") or [])
            ),
            "Provider": backend.get("provider_name") or "角色默认配置",
            "Provider ID": backend.get("provider_id") or "",
            "模型": backend.get("model") or "",
            "Provider版本": backend.get("provider_revision") or "",
            "限速请求数": rate_limit.get("max_requests", ""),
            "限速窗口（秒）": rate_limit.get("window_seconds", ""),
            "并发": attempt.get("concurrency", ""),
            "单题超时（秒）": attempt.get("eval_timeout_s", ""),
            "开始时间": _format_ts(attempt.get("started_at")),
            "完成时间": _format_ts(attempt.get("finished_at")),
            "批次耗时（秒）": attempt.get("duration_s", ""),
            "error": attempt.get("error") or "",
        })
    return rows


def _dataset_batch_rows(snapshot: dict) -> list[dict]:
    rows: list[dict] = []
    for batch in snapshot.get("dataset_batches") or []:
        rows.append({
            "批次序号": batch.get("batch_no", ""),
            "batch_id": batch.get("batch_id", ""),
            "类型": "初始导入" if batch.get("kind") == "initial" else "追加导入",
            "来源数据集": batch.get("source_dataset_name", ""),
            "导入时间": _format_ts(batch.get("imported_at")),
            "原始行数": batch.get("row_count", 0),
            "实际新增": batch.get("inserted_count", 0),
            "覆盖修订": batch.get("replaced_count", 0),
            "保留旧数据": batch.get("skipped_count", 0),
            "当前状态": batch.get("status", "active"),
            "回滚时间": _format_ts(batch.get("rolled_back_at")),
            "回滚原因": batch.get("rollback_reason", ""),
            "标准化快照": batch.get("snapshot_path", ""),
            "快照错误": batch.get("snapshot_error", ""),
        })
    return rows


def _dataset_change_rows(snapshot: dict) -> list[dict]:
    action_labels = {
        "add": "新增",
        "replace": "替换",
        "exclude": "排除",
        "restore": "恢复",
        "rollback_batch": "回滚批次",
    }
    rows: list[dict] = []
    for change in snapshot.get("dataset_change_log") or []:
        rows.append({
            "change_id": change.get("change_id", ""),
            "变更时间": _format_ts(change.get("changed_at")),
            "动作": action_labels.get(change.get("action"), change.get("action", "")),
            "batch_id": change.get("batch_id", ""),
            "数据集索引": (
                int(change["item_index"]) + 1
                if change.get("item_index") is not None else ""
            ),
            "题目标识": change.get("item_key", ""),
            "item_id": change.get("item_id", ""),
            "变更前状态": change.get("before_status", ""),
            "变更后状态": change.get("after_status", ""),
            "变更前版本": change.get("before_revision", ""),
            "变更后版本": change.get("after_revision", ""),
            "新增数量": change.get("inserted_count", ""),
            "恢复替换数量": change.get("replaced_count", ""),
            "原因": change.get("reason", ""),
        })
    return rows


def _operation_run_summary(snapshot: dict) -> dict:
    """任务类单行运行汇总。

    将通用的“运行信息”和“汇总指标”合并，并把 options 及
    correctness_dist 中常用字段展开，避免 Excel 中出现嵌套 JSON。
    """
    summary = snapshot.get("summary") or {}
    options = snapshot.get("options") or {}
    distribution = summary.get("correctness_dist") or {}
    items = snapshot.get("items") or []
    results = [
        row for row in (snapshot.get("results") or [])
        if (
            str(row.get("index", "")).isdigit()
            and 0 <= int(row["index"]) < len(items)
            and is_item_active(items[int(row["index"])])
        )
    ] if any(not is_item_active(item) for item in items) else (
        snapshot.get("results") or []
    )
    done = len([row for row in results if "error" not in row])
    failed = len([row for row in results if "error" in row])
    total = active_total(items)
    run_state = batch_run_state(snapshot.get("status"), items, results)
    judges = options.get("judges") or []
    if isinstance(judges, list):
        judges = "；".join(str(judge) for judge in judges)
    return {
        "task_id": snapshot.get("task_id"),
        "dataset_name": snapshot.get("dataset_name") or "",
        "note": snapshot.get("note") or "",
        "mode": snapshot.get("mode"),
        "status": run_state["status"],
        "processed": run_state["processed"],
        "created_at": _format_ts(snapshot.get("created_at")),
        "updated_at": _format_ts(snapshot.get("updated_at")),
        "started_at": _format_ts(snapshot.get("started_at")),
        "finished_at": _format_ts(snapshot.get("finished_at")),
        "duration_s": _stored_timing(snapshot)["duration_s"],
        "rerun_count": len(snapshot.get("rerun_history") or []),
        "append_count": len(snapshot.get("append_history") or []),
        "dataset_batch_count": len(snapshot.get("dataset_batches") or []),
        "excluded_count": len(items) - active_total(items),
        "judges": judges,
        "model": options.get("model") or "",
        **_judge_backend_summary(snapshot),
        "concurrency": options.get("concurrency", ""),
        **_request_rate_limit_summary(snapshot),
        "eval_timeout_s": options.get("eval_timeout_s", ""),
        "total": summary.get("total", total),
        "done": summary.get("done", done),
        "failed": summary.get("failed", failed),
        "pending": max(total - done - failed, 0),
        "ok_count": summary.get("ok_count", distribution.get("ok", 0)),
        "nok_count": distribution.get("nok", 0),
        "no_support_count": distribution.get("no_support", 0),
        "others_count": distribution.get("others", 0),
        "problem_count": summary.get("problem_count", ""),
        "completion_rate": summary.get("completion_rate", ""),
        "mean_total": summary.get("mean_total", ""),
        "norm_mean": summary.get("norm_mean", ""),
        "error": snapshot.get("error") or "",
    }


def operation_statistics_payload(snapshot: dict) -> dict:
    """构建供 API、Web 和 Excel 共用的任务类统计 JSON。"""
    if snapshot.get("mode") != "operation":
        raise ValueError("仅任务类评估支持统计分布")
    if (snapshot.get("options") or {}).get("operation_layout") == "multi_group":
        raise ValueError("任务类多组评估的统计口径尚未启用")
    normalized = _with_operation_compat(snapshot)
    results = _results_with_identity(normalized)
    aligned = _aligned_results(normalized, results)
    return {
        "schema_version": 2,
        "task_id": normalized.get("task_id") or "",
        "dataset_name": normalized.get("dataset_name") or "",
        "mode": "operation",
        "statistics": summarize_operation_results(
            aligned,
            total_cases=active_total(normalized.get("items") or []),
        ),
    }


def operation_comparison_batch(snapshot: dict, *, include_source_data: bool = False) -> dict:
    """将普通任务类历史快照转换为批次对比所需的紧凑输入。"""
    if snapshot.get("mode") != "operation":
        raise ValueError("仅任务类历史支持批次对比")
    if (snapshot.get("options") or {}).get("execution_mode") == "extract_only":
        raise ValueError("只抽帧任务尚无评估结果，不能参与效果对比")
    if (snapshot.get("options") or {}).get("operation_layout") == "multi_group":
        raise ValueError("任务类多组评估历史暂不参与批次对比")
    normalized = _with_operation_compat(snapshot)
    items = normalized.get("items") or []
    results = _results_with_identity(normalized)
    aligned = _aligned_results(normalized, results)
    export_rows = _operation_export_rows(
        aligned,
        items,
        dataset_name=str(normalized.get("dataset_name") or ""),
    )
    user_result_rows = [
        _operation_user_result_display_row(row)
        for row in _operation_user_result_rows(export_rows, items)
    ]
    aligned_by_index = {
        int(row["index"]): row
        for row in aligned
        if str(row.get("index", "")).isdigit()
    }
    export_by_index = {
        int(row["数据集序号"]) - 1: row
        for row in export_rows
        if str(row.get("数据集序号", "")).isdigit()
    }
    user_result_by_index = {
        int(row["数据集序号"]) - 1: row
        for row in user_result_rows
        if str(row.get("数据集序号", "")).isdigit()
    }
    dataset_details = {
        int(row["数据集序号"]) - 1: row
        for row in _dataset_rows(normalized, compact_media=True)
    } if include_source_data else {}
    rows = []
    for position, item in enumerate(items):
        if not is_item_active(item):
            continue
        source = _source_data_for_item(item)
        match_index = (
            source.get("index")
            if "index" in source else item.get("index", "")
        )
        if item.get("turns"):
            source = {**source, "turns": [dict(turn.get("source_data") or turn) for turn in item["turns"]]}
        export_row = dict(export_by_index.get(position) or {})
        # 对比导出的每个数据组与单数据组“评估结果”复用同一字段投影，
        # 同时保留报告仍在使用的内部导出字段。
        export_row.update(user_result_by_index.get(position) or {})
        export_row["index"] = match_index
        export_row["case_id"] = item.get("case_id") or source.get("case_id") or ""
        for key in ("video_url_domain", "video_url_ip"):
            export_row[key] = source.get(key) or item.get(key) or ""
        for video_url_key in ("录屏URL", "录屏url", "video_url", "视频链接"):
            if source.get(video_url_key):
                export_row["录屏URL"] = source[video_url_key]
                break
        comparison_row = {
            "position": position,
            "index": match_index,
            "id": str(item.get("id") or "").strip(),
            "item_id": str(item.get("id") or "").strip(),
            "case_id": item.get("case_id") or source.get("case_id") or "",
            "query": item.get("query") or item.get("question") or "",
            "result": aligned_by_index.get(position) or {},
            "export": export_row,
            "input_data": {
                key: source[key]
                for key in ("context", "query_images", "query_image_path", "attachment_path", "turns")
                if key in source
            },
        }
        for key in ("context", "query_images"):
            if key in item:
                comparison_row["input_data"].setdefault(key, item[key])
        if include_source_data:
            comparison_row["source_data"] = source
            comparison_row["dataset_detail"] = dataset_details.get(position) or {}
        rows.append(comparison_row)
    backend = _judge_backend_summary(normalized)
    return {
        "task_id": normalized.get("task_id") or "",
        "source_type": "history",
        "dataset_name": normalized.get("dataset_name") or "",
        "created_at": normalized.get("created_at"),
        "judge_provider": backend["judge_provider"],
        "judge_model": backend["judge_model"],
        "rows": rows,
    }


def _operation_statistics_export_rows(snapshot: dict) -> list[dict]:
    """统计分布的结构化行；XLSX 分别展示判定、效果问题与复核类别。"""
    statistics = operation_statistics_payload(snapshot)["statistics"]
    rows: list[dict] = []
    for row in statistics["correctness_rows"]:
        rows.append({
            "统计类型": "Correctness 分布",
            "类别": row["correctness"],
            "频次": row["count"],
            "占有效评估比例": row["rate"],
        })
    for row in statistics["issue_type_rows"]:
        rows.append({
            "统计类型": "Issue Type 分布",
            "类别": row["issue_type"],
            "频次": row["case_count"],
            "占 OK+NOK 比例": row["rate"],
        })
    for row in statistics["review_category_rows"]:
        rows.append({
            "统计类型": "需复核类别分布",
            "类别": row["category"],
            "频次": row["case_count"],
            "占有效评估比例": row["rate"],
        })
    if not rows:
        rows.append({
            "统计类型": "统计说明",
            "类别": statistics["conclusion"],
            "频次": "",
            "占有效评估比例": "",
        })
    return rows


def _display_percent(value: Any) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _operation_statistics_sheet(payload: dict) -> tuple[list[list[Any]], set[int], list[int]]:
    """把统计 JSON 渲染为统计 Sheet 的矩阵、加粗行号和列宽。"""
    statistics = payload["statistics"]
    matrix: list[list[Any]] = [
        ["任务类评估统计"],
        ["数据集名称", payload.get("dataset_name") or ""],
        ["数据集总量", statistics["total_cases"]],
        ["有效评估数", statistics["valid_count"]],
        ["评估失败数", statistics["failed_count"]],
        ["待评估数", statistics["pending_count"]],
        ["评估覆盖率", _display_percent(statistics["coverage_rate"])],
        ["OK 率（OK+NOK 口径）", _display_percent(statistics["ok_rate"])],
        ["NOK 率（OK+NOK 口径）", _display_percent(statistics["nok_rate"])],
        ["OK/NOK 率分母", statistics["rate_denominator"]],
        [],
        ["Correctness 分布"],
        ["判定", "频次", "占有效评估比例"],
    ]
    for row in statistics["correctness_rows"]:
        matrix.append([
            row["correctness"],
            row["count"],
            _display_percent(row["rate"]),
        ])
    matrix.extend([
        [],
        ["Issue Type 分布"],
        ["问题类型", "涉及 Case 数", "占 OK+NOK 比例"],
    ])
    if statistics["issue_type_rows"]:
        for row in statistics["issue_type_rows"]:
            matrix.append([
                row["issue_type"],
                row["case_count"],
                _display_percent(row["rate"]),
            ])
    else:
        matrix.append(["暂无问题类型", 0, "0.00%"])
    matrix.extend([[], ["需复核类别分布"], ["类别", "涉及 Case 数", "占有效评估比例"]])
    if statistics["review_category_rows"]:
        for row in statistics["review_category_rows"]:
            matrix.append([row["category"], row["case_count"], _display_percent(row["rate"])])
    else:
        matrix.append(["暂无复核类别", 0, "0.00%"])
    matrix.extend([
        [],
        ["统计结论"],
        [statistics["conclusion"]],
        [],
        ["口径说明"],
        ["OK/NOK 率和问题类型占比以 OK+NOK 为分母；Correctness 与需复核类别占比以全部有效评估 Case 为分母。同一 Case 的同一类型只计一次。"],
    ])
    # 行号从 1 开始，与 OOXML 一致。
    bold_rows = {1, 11, 12, 17, 18, len(matrix) - 4, len(matrix) - 1}
    if statistics.get("personalization_metrics"):
        matrix.extend([[], ["个性化指标", "有效数", "OK", "POK", "NOK"]])
        bold_rows.add(len(matrix))
        for row in statistics["personalization_metrics"]:
            matrix.append([row["dimension"], row["count"],
                           *(_display_percent(row[f"{key}_rate"]) for key in ("ok", "pok", "nok"))])
        return matrix, bold_rows, [30, 14, 14, 14, 14]
    return matrix, bold_rows, [30, 14, 18]


def _format_ts(value) -> str:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")
    return str(value or "")


def _result_rows(results: list[dict], dim_names: list[str] | None = None) -> list[dict]:
    """把维度展开成列；dim_names 为 None 时按每行实际 rubric 生成列。

    dim_names 传入后，所有行都会保留这些维度列（便于 Excel 统一表头）。
    维度若在该行 na_dimensions 中则填 "N/A"，否则没有分数的填空字符串。
    每个维度同时输出 分(维度_X) 和 打分理由(理由_X) 两列。
    """
    rows = []
    for r in results:
        row = dict(r)
        if isinstance(row.get("issue_types"), list):
            row["issue_types"] = "；".join(str(value) for value in row["issue_types"])
        for key in ("need_review_cate", "card_types"):
            if isinstance(row.get(key), list):
                row[key] = "；".join(str(value) for value in row[key])
        if isinstance(row.get("cards"), (list, dict)):
            row["cards"] = json.dumps(row["cards"], ensure_ascii=False)
        if isinstance(row.get("execution_routes"), list):
            row["execution_routes"] = "；".join(
                str(value) for value in row["execution_routes"]
            )
        if isinstance(row.get("route_evidence"), (list, dict)):
            row["route_evidence"] = json.dumps(
                row["route_evidence"], ensure_ascii=False
            )
        rubric = row.pop("rubric", {}) or {}
        reasons = row.pop("rubric_reasons", {}) or {}
        na_dims = set(r.get("na_dimensions") or [])
        if dim_names is None:
            for dim, score in rubric.items():
                row[f"维度_{dim}"] = score
                row[f"理由_{dim}"] = reasons.get(dim, "")
        else:
            for dim in dim_names:
                if dim in na_dims:
                    row[f"维度_{dim}"] = "N/A"
                    row[f"理由_{dim}"] = ""
                else:
                    row[f"维度_{dim}"] = rubric.get(dim, "")
                    row[f"理由_{dim}"] = reasons.get(dim, "")
        rows.append(row)
    return rows


def _result_rows_compact(results: list[dict], dim_names: list[str] | None = None) -> list[dict]:
    """逐题概览：维度同样展开成独立列，便于 Excel/CSV 中按维度筛选、统计。"""
    return _result_rows(results, dim_names)


def _per_skill_sheets(results: list[dict], cfg: Any | None = None) -> list[tuple[str, list[dict], list[str] | None]]:
    """按垂域分组返回 [(sheet名, 行数据, 该 sheet 的维度列表)]；
    同垂域维度一致可展开列，评估失败的题单独成 sheet 并使用所有失败题涉及维度的并集。
    """
    groups: dict[str, dict] = {}
    failed: list[dict] = []
    for r in results:
        if "error" in r:
            failed.append(r)
            continue
        cat = r.get("category") or "default"
        disp = r.get("category_display") or cat
        groups.setdefault(cat, {"display": disp, "rows": []})["rows"].append(r)
    out = []
    for cat, g in sorted(groups.items(), key=lambda kv: -len(kv[1]["rows"])):
        dim_names = _skill_dim_names(cat, cfg)
        out.append((_sheet_name(f"逐题-{g['display']}"), g["rows"], dim_names))
    if failed:
        out.append(("评估失败", failed, _all_dim_names(failed, cfg)))
    return out


def _dim_problem_rows(sections: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for section in sections:
        for dim, info in (section.get("dim_problem_dist") or {}).items():
            rows.append({
                "skill": section.get("skill"),
                "垂域": section.get("display"),
                "维度": dim,
                "问题题数": info.get("count", len(info.get("item_ids") or [])),
                "占比": info.get("rate"),
                "样例题号": ", ".join(map(str, info.get("item_ids") or [])),
                "样本量": section.get("n_items"),
            })
    return rows


def _chart_rows(summary: dict) -> list[dict]:
    """Excel 图表专用数据源。

    采用宽表而不是“图表/名称/值”长表，方便 OOXML chart 直接引用连续区域。
    """
    by_skill = summary.get("by_skill") if isinstance(summary.get("by_skill"), dict) else {}
    pie_rows = [
        {"垂域": row.get("display"), "样本量": row.get("n_items")}
        for row in (by_skill.get("overview") or [])
        if row.get("n_items", 0) > 0
    ]
    bar_rows = []
    for section in by_skill.get("sections") or []:
        for dim, info in (section.get("dim_problem_dist") or {}).items():
            if (info.get("rate") or 0) <= 0:
                continue
            bar_rows.append({
                "维度问题": f"{section.get('display')} - {dim}",
                "占比": info.get("rate"),
                "问题题数": info.get("count"),
            })

    rows = []
    for i in range(max(len(pie_rows), len(bar_rows))):
        row = {}
        if i < len(pie_rows):
            row.update(pie_rows[i])
        if i < len(bar_rows):
            row.update(bar_rows[i])
        rows.append(row)
    return rows


def _flatten_dict(data: dict, skip_keys: set[str] | None = None) -> dict:
    skip_keys = skip_keys or set()
    return {k: v for k, v in data.items() if k not in skip_keys}


def rows_to_csv(rows: list[dict]) -> str:
    import csv
    from io import StringIO

    out = StringIO()
    keys = _headers(rows)
    writer = csv.DictWriter(out, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(row.get(k)) for k in keys})
    return out.getvalue()


def write_frames_zip(
    snapshot: dict,
    destination: str | Path,
    *,
    project_root: Path = PROJECT_ROOT,
    item_indexes: set[int] | None = None,
    group_index: int | None = None,
) -> Path:
    """将已有关键帧和映射清单打包到磁盘，避免大批量导出占用内存。"""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    source_items = snapshot.get("items") or []
    multi_operation = (
        snapshot.get("mode") == "operation"
        and (snapshot.get("options") or {}).get("operation_layout") == "multi_group"
    )
    items: list[dict] = []
    for source_index, source_item in enumerate(source_items):
        if not multi_operation and not is_item_active(source_item):
            continue
        if multi_operation:
            for variant_index, variant in enumerate(source_item.get("group_variants") or []):
                if group_index is not None and group_index != variant_index:
                    continue
                group_item = variant.get("item")
                if not isinstance(group_item, dict):
                    continue
                items.append({
                    **group_item,
                    "_export_source_index": source_index,
                    "_export_group_id": variant.get("group_id") or "",
                    "_export_group_name": variant.get("group_name") or "",
                    "_export_group_role": variant.get("group_role") or "experiment",
                })
        else:
            items.append({**source_item, "_export_source_index": source_index})
    width = max(3, len(str(max(len(items), 1))))

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item_index, item in enumerate(items):
            source_index = int(item.get("_export_source_index", item_index))
            if item_indexes is not None and source_index not in item_indexes:
                continue
            sequence = str(item_index + 1).zfill(width)
            raw_id = str(item.get("id") or f"q{item_index + 1}")
            safe_id = _safe_name(raw_id).strip("_")[:100] or f"q{item_index + 1}"
            group_id = str(item.get("_export_group_id") or "")
            group_name = str(item.get("_export_group_name") or "")
            group_role = str(item.get("_export_group_role") or "")
            item_dir = f"{sequence}_{_safe_name(group_id)}_{safe_id}" if group_id else f"{sequence}_{safe_id}"
            frames = [Path(str(path)) for path in (item.get("frames") or [])]
            selected, metadata = (
                _frame_metadata(frames[0].parent) if frames else ({}, {})
            )
            source = _source_data_for_item(item)
            source_video = source.get("video_path") or ""
            if not frames:
                manifest.append({
                    "dataset_index": source_index + 1,
                    "group_id": group_id,
                    "group_name": group_name,
                    "group_role": group_role,
                    "id": raw_id,
                    "query": item.get("query") or item.get("question") or "",
                    "source_video_path": source_video,
                    "video_project_path": _project_relative_path(
                        item.get("video_path"),
                        project_root,
                    ),
                    "frame_index": None,
                    "frame_path": "",
                    "source_frame_project_path": "",
                    "timestamp": None,
                    "keep_reason": "",
                    "status": "missing",
                })
                continue

            for frame_index, frame in enumerate(frames, start=1):
                info = selected.get(frame_index) or {}
                archive_frame = f"{item_dir}/{frame.name}"
                exists = frame.is_file()
                if exists:
                    zf.write(frame, archive_frame)
                manifest.append({
                    "dataset_index": source_index + 1,
                    "group_id": group_id,
                    "group_name": group_name,
                    "group_role": group_role,
                    "id": raw_id,
                    "query": item.get("query") or item.get("question") or "",
                    "source_video_path": source_video,
                    "video_project_path": _project_relative_path(
                        item.get("video_path"),
                        project_root,
                    ),
                    "frame_index": frame_index,
                    "frame_path": archive_frame if exists else "",
                    "source_frame_project_path": _project_relative_path(
                        frame,
                        project_root,
                    ),
                    "timestamp": info.get("time"),
                    "source": info.get("source", ""),
                    "keep_reason": info.get("keep_reason", ""),
                    "status": "ok" if exists else "missing",
                })

            if metadata:
                exported_metadata = dict(metadata)
                video_reference = str(item.get("video_path") or "")
                exported_metadata["video"] = (
                    video_reference
                    if video_reference.lower().startswith(("http://", "https://"))
                    else _project_relative_path(video_reference, project_root)
                )
                zf.writestr(
                    f"{item_dir}/keyframes.json",
                    json.dumps(exported_metadata, ensure_ascii=False, indent=2),
                )

        manifest_text = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in manifest
        )
        zf.writestr("manifest.jsonl", manifest_text)
    return target


def load_item_judge_calls(
    snapshot: dict,
    item_index: int,
    *,
    runs_dir: Path = RUNS_DIR,
    project_root: Path = PROJECT_ROOT,
    trace_paths: list[Path] | None = None,
) -> dict:
    """查找单条 case 对应的全部 judge_calls，并组装为可下载 JSON。

    以 task_id + item_index 为主键，item_id 仅作兼容校验，避免 query 重复时
    错配。新任务优先使用快照记录的任务级路径；旧任务继续兼容 runs 根目录
    的全局 ``judge_calls*.jsonl``。
    """
    items = snapshot.get("items") or []
    if item_index < 0 or item_index >= len(items):
        raise IndexError("item_index 超出数据集范围")
    item = items[item_index]
    task_id = str(snapshot.get("task_id") or "")
    session_name = str(snapshot.get("session_name") or "")
    item_id = str(item.get("id") or f"q{item_index}")

    candidates: list[Path] = []
    if trace_paths is not None:
        candidates.extend(Path(path) for path in trace_paths)
    else:
        stored_trace = str(snapshot.get("judge_trace_path") or "").strip()
        if stored_trace:
            stored_path = Path(stored_trace).expanduser()
            if not stored_path.is_absolute():
                stored_path = project_root / stored_path
            candidates.append(stored_path)

        configured_task_path = configured_task_trace_path(task_id, session_name)
        if configured_task_path is not None:
            candidates.append(configured_task_path)

        legacy_path = configured_legacy_trace_path()
        if legacy_path is not None:
            candidates.append(legacy_path)

        # 兼容旧版本在 runs 根目录生成的一个或多个全局日志文件。
        candidates.extend(sorted(runs_dir.glob("judge_calls*.jsonl")))
        # 没有任务级定位信息时才执行旧式递归兜底，避免正常导出扫描整棵 runs。
        if not stored_trace and configured_task_path is None:
            candidates.extend(sorted(runs_dir.rglob("judge_calls*.jsonl")))

    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(candidate)

    records: list[dict] = []
    task_needle = f'"{task_id}"' if task_id else ""
    for path in unique_candidates:
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf-8-sig") as file:
                for line in file:
                    if task_needle and task_needle not in line:
                        continue
                    try:
                        record = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if task_id and str(record.get("task_id") or "") != task_id:
                        continue
                    if not task_id and session_name:
                        if str(record.get("session_name") or "") != session_name:
                            continue
                    try:
                        record_index = int(record.get("item_index"))
                    except (TypeError, ValueError):
                        record_index = -1
                    if record_index != item_index:
                        continue
                    record_item_id = str(record.get("item_id") or "")
                    if record_item_id and record_item_id != item_id:
                        continue
                    exported = annotate_reasoning_trace(record)
                    exported["_trace_file"] = _project_relative_path(
                        path,
                        project_root,
                    ) or path.name
                    records.append(exported)
        except OSError:
            continue

    def record_sort_key(row: dict) -> tuple[str, str, int]:
        try:
            round_index = int(row.get("round") or 0)
        except (TypeError, ValueError):
            round_index = 0
        return (
            str(row.get("ts") or ""),
            str(row.get("judge") or ""),
            round_index,
        )

    records.sort(key=record_sort_key)
    return {
        "task_id": snapshot.get("task_id"),
        "session_name": snapshot.get("session_name"),
        "dataset_name": snapshot.get("dataset_name") or "",
        "dataset_index": item_index + 1,
        "item_index": item_index,
        "item_id": item_id,
        "query": item.get("query") or item.get("question") or "",
        "judge_call_count": len(records),
        "thinking_summary": thinking_summary([
            row for record in records for row in record["llm_rounds"]
        ]),
        "judge_calls": records,
    }


def build_xlsx(snapshot: dict, cfg: Any | None = None) -> bytes:
    """生成 xlsx（纯数据 sheet，不含图表）。

    手写 OOXML chart 易被 Excel 判"需修复"且样式差，故不再导出图表——
    图表请看 web 端 ECharts；如需在 Excel 画图，用"图表数据"sheet 自行插入。
    """
    sheets = {name: rows for name, rows in export_rows(snapshot, cfg).items() if rows}
    if not sheets:
        sheets = {"逐题结果": []}

    names = list(sheets)
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _content_types(len(sheets)))
        zf.writestr("_rels/.rels", _root_rels())
        zf.writestr("xl/workbook.xml", _workbook_xml(names))
        zf.writestr("xl/_rels/workbook.xml.rels", _workbook_rels(len(sheets)))
        zf.writestr("xl/styles.xml", _styles_xml())
        for i, (name, rows) in enumerate(sheets.items(), start=1):
            if name == "统计分布" and snapshot.get("mode") == "operation":
                statistics_payload = operation_statistics_payload(snapshot)
                matrix, bold_rows, widths = _operation_statistics_sheet(
                    statistics_payload
                )
                sheet_xml = _matrix_sheet_xml(
                    matrix,
                    bold_rows=bold_rows,
                    widths=widths,
                )
            elif name == "评估结果" and snapshot.get("mode") == "operation":
                sheet_xml = _sheet_xml(
                    rows,
                    auto_filter=True,
                )
            else:
                sheet_xml = _sheet_xml(rows)
            zf.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml)
    return buf.getvalue()


def build_operation_comparison_xlsx(payload: dict) -> bytes:
    """导出统一交集统计和逐题横向并集。"""
    decidable = payload.get("scope") == "common_decidable"
    groups = payload.get("groups") or []
    overview = [
        ["任务类结果集对比"],
        [
            "统计口径",
            ("当前口径：所有选中组均为 OK/NOK 的共同 Case；全部统计使用同一集合；"
             "OK/NOK 率和 Issue Type 占比的分母均为该集合大小；复核类别独立使用双方共同有效集（含 no_support）；逐题横向对比保留原始并集供追溯。"
             if decidable else
            "Correctness 仅统计所有选中批次共有且均有效的 Case；"
            "Issue Type 在对应两组共同有效 Case 中，分别以各组 OK+NOK 为分母；"
            "复核类别以双方共同有效 Case（含 no_support）为分母，增减不表示效果优化/劣化；"
            "相对对照组表按每个实验组与对照组各自的共同有效 Case 计算；"
            "OK/NOK 率统一以各组 ok+nok 为分母；"
            "“其他”表示 nok 或 no_support。"),
        ],
        ["全组共同 Case", payload.get("all_groups_common_matched_count", 0)],
        ["全组共同有效 Case", payload.get("all_groups_common_valid_count", 0)],
        [],
        ["组别", "数据集", "task_id", "原始数据量", "共有有效数据量", "ok", "nok", "no_support", "OK率", "NOK率", "率分母", "来源"],
    ]
    for group in groups:
        statistics = group.get("statistics") or {}
        correctness = {
            row.get("correctness"): row.get("count", 0)
            for row in statistics.get("correctness_rows") or []
        }
        overview.append([
            group.get("group_label") or "",
            group.get("group_name") or "",
            group.get("task_id") or "",
            group.get("original_count", 0),
            group.get("common_valid_count", 0),
            correctness.get("ok", 0),
            correctness.get("nok", 0),
            correctness.get("no_support", 0),
            _display_percent(statistics.get("ok_rate")),
            _display_percent(statistics.get("nok_rate")),
            statistics.get("rate_denominator", 0),
            group.get("source_label") or "原生评估",
        ])
    group_header_row = 6
    group_data_start = group_header_row + 1
    group_data_end = len(overview)
    overview.append([])
    pair_section_row = len(overview) + 1
    overview.append(["相对对照组的共同 Case 对比"])
    pair_header_row = len(overview) + 1
    overview.append(["对比关系", "共同 Case", "共同有效 Case", "对照组OK数", "对照组NOK数", "对照组率分母", "对照组OK率", "对照组NOK率", "实验组OK数", "实验组NOK数", "实验组率分母", "实验组OK率", "实验组NOK率", "其他→OK", "OK→其他", "OK净变化", "OK率差值", "结论"])
    if decidable:
        overview[-1] = ["NOK→OK" if cell == "其他→OK" else
                        "OK→NOK" if cell == "OK→其他" else cell
                        for cell in overview[-1]]
    pair_data_start = pair_header_row + 1
    for pair in payload.get("pairwise") or []:
        overview.append([
            f"{pair.get('baseline_label') or '对照组'} / {pair.get('target_label') or '实验组'}",
            pair.get("matched_count", 0),
            pair.get("valid_pair_count", 0),
            pair.get("baseline_ok_count", 0),
            pair.get("baseline_nok_count", 0),
            pair.get("baseline_rate_denominator", 0),
            _display_percent(pair.get("baseline_ok_rate")),
            _display_percent(pair.get("baseline_nok_rate")),
            pair.get("target_ok_count", 0),
            pair.get("target_nok_count", 0),
            pair.get("target_rate_denominator", 0),
            _display_percent(pair.get("target_ok_rate")),
            _display_percent(pair.get("target_nok_rate")),
            pair.get("to_ok_count", 0),
            pair.get("from_ok_count", 0),
            pair.get("net_ok_change", 0),
            _display_signed_percent(pair.get("ok_rate_delta")),
            pair.get("ok_rate_change_label") or "无有效数据",
        ])
    pair_data_end = len(overview)
    overview.append([])
    conclusion_header_row = len(overview) + 1
    overview.append(["统计结论"])
    conclusion_lines = str(payload.get("conclusion") or "").splitlines()
    conclusion_start = len(overview) + 1
    overview.extend([[line] for line in conclusion_lines])
    alignment = payload.get("alignment_summary") or {}
    overview.extend([
        [],
        ["ID / Query 对齐诊断"],
        ["全组共同对齐", alignment.get("matched", 0)],
        ["ID 配对", alignment.get("id_matched", 0)],
        ["Query 兜底", alignment.get("query_matched", 0)],
        ["Query 冲突", alignment.get("query_mismatch", 0)],
        ["重复 Query", alignment.get("duplicate_query", 0)],
        ["ID 冲突", alignment.get("id_conflict", 0)],
        ["缺少 ID", alignment.get("missing_id", 0)],
        ["重复 ID", alignment.get("duplicate_id", 0)],
        ["单边 ID", alignment.get("unmatched", 0)],
    ])

    issue_rows = []
    for pair in payload.get("pairwise") or []:
        for row in pair.get("issue_type_rows") or []:
            issue_rows.append({
                "对比关系": f"{pair.get('baseline_label') or '对照组'} / {pair.get('target_label') or '实验组'}",
                "实验组": pair.get("target_label") or "",
                "共同有效Case": pair.get("valid_pair_count", 0),
                "Issue Type": row.get("issue_type") or "",
                "对照组效果分母": pair.get("baseline_rate_denominator", 0),
                "实验组效果分母": pair.get("target_rate_denominator", 0),
                "对照组频次": row.get("baseline_count", 0),
                "对照组占比": row.get("baseline_rate"),
                "实验组频次": row.get("target_count", 0),
                "实验组占比": row.get("target_rate"),
                "频次差值": row.get("count_delta", 0),
                "占比差值": (
                    float(row["rate_delta"]) * 100
                    if row.get("rate_delta") is not None else None
                ),
            })

    review_rows = []
    for pair in payload.get("pairwise") or []:
        for row in pair.get("review_category_rows") or []:
            review_rows.append({
                "对比关系": f"{pair.get('baseline_label') or '对照组'} / {pair.get('target_label') or '实验组'}",
                "共同有效Case": pair.get("review_valid_pair_count", 0),
                "需复核类别": row["category"],
                "对照组频次": row["baseline_count"],
                "对照组占比": row["baseline_rate"],
                "实验组频次": row["target_count"],
                "实验组占比": row["target_rate"],
                "频次差值": row["count_delta"],
                "占比差值（pp）": row["rate_delta"] * 100 if row["rate_delta"] is not None else None,
            })
    review_headers = (
        "对比关系", "共同有效Case", "需复核类别", "对照组频次", "对照组占比",
        "实验组频次", "实验组占比", "频次差值", "占比差值（pp）",
    )
    review_styles = {
        (index, column): 10
        for index in range(2, len(review_rows) + 2) for column in (5, 7)
    }

    # 每个数据组的字段与单数据组 Excel 的“评估结果”完全一致，避免两套
    # 导出白名单随功能演进产生字段差异。
    detail_fields = _OPERATION_USER_RESULT_HEADERS
    if any(key in entry for row in payload.get("union_rows") or []
           for entry in (row.get("group_rows") or {}).values() if entry
           for key in PERSONAL_INPUT_COLUMNS):
        detail_fields = with_personal_inputs(detail_fields)
    if any(DISPLAY_COLUMNS[0] in entry for row in payload.get("union_rows") or []
           for entry in (row.get("group_rows") or {}).values() if entry):
        detail_fields = (*detail_fields, *DISPLAY_COLUMNS)
    union_rows = []
    for position, row in enumerate(payload.get("union_rows") or [], start=1):
        output = {
            "对比序号": row.get("comparison_index", position),
            "匹配键": row.get("match_key") or "",
            "存在组数": row.get("present_group_count", 0),
            "所有组共有": "是" if row.get("all_groups_present") else "否",
        }
        source_rows = row.get("group_rows") or {}
        for group in groups:
            source = source_rows.get(group.get("task_id"), {})
            label = group.get("group_label") or ""
            for field in detail_fields:
                value = source.get(field, "")
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                output[f"{label}_{field}"] = value
        union_rows.append(output)

    overview_cell_styles: dict[tuple[int, int], int] = {
        (2, 1): 8,
        (2, 2): 9,
        (3, 1): 8,
        (3, 2): 3,
        (4, 1): 8,
        (4, 2): 3,
    }
    for row_index in range(group_data_start, group_data_end + 1):
        for column_index in range(1, 13):
            overview_cell_styles[(row_index, column_index)] = 3
    for row_index in range(pair_data_start, pair_data_end + 1):
        for column_index in range(1, 19):
            overview_cell_styles[(row_index, column_index)] = 3
    valid_group_rates = [
        (group.get("statistics") or {}).get("ok_rate")
        for group in groups
        if (group.get("statistics") or {}).get("ok_rate") is not None
    ]
    if valid_group_rates:
        best_rate = max(valid_group_rates)
        for offset, group in enumerate(groups):
            rate = (group.get("statistics") or {}).get("ok_rate")
            if rate is not None and abs(float(rate) - float(best_rate)) < 1e-12:
                overview_cell_styles[(group_data_start + offset, 10)] = 4
    for offset, pair in enumerate(payload.get("pairwise") or []):
        row_index = pair_data_start + offset
        change = pair.get("ok_rate_change")
        change_style = 4 if change == "improved" else 5 if change == "worsened" else 6
        overview_cell_styles[(row_index, 17)] = change_style
        overview_cell_styles[(row_index, 18)] = change_style
        net_change = int(pair.get("net_ok_change") or 0)
        overview_cell_styles[(row_index, 16)] = (
            4 if net_change > 0 else 5 if net_change < 0 else 6
        )
    overview_merges = [
        "A1:R1",
        "B2:R2",
        f"A{pair_section_row}:R{pair_section_row}",
        f"A{conclusion_header_row}:R{conclusion_header_row}",
    ]
    for row_index in range(conclusion_start, conclusion_start + len(conclusion_lines)):
        overview_cell_styles[(row_index, 1)] = 9
        overview_merges.append(f"A{row_index}:R{row_index}")

    sheets: list[tuple[str, str]] = [
        ("逐题横向对比", _operation_comparison_detail_sheet(
            groups,
            union_rows,
            detail_fields,
        )),
        ("对比行索引", _operation_comparison_index_sheet(payload)),
        *[(f"数据集明细_{group['group_label']}", _operation_comparison_dataset_sheet(payload, group))
          for group in groups],
        ("对比概览", _matrix_sheet_xml(
            overview,
            widths=[22, 46, 22, 14, 16, 12, 12, 12, 14, 14, 14, 12, 14, 14, 14, 14, 14, 18],
            row_styles={
                1: 7,
                group_header_row: 2,
                pair_section_row: 8,
                pair_header_row: 2,
                conclusion_header_row: 8,
            },
            cell_styles=overview_cell_styles,
            merge_refs=overview_merges,
            row_heights={1: 28, 2: 34, group_header_row: 26, pair_header_row: 30},
            freeze_rows=group_header_row,
            hide_gridlines=True,
        )),
        ("Issue Type对比", _operation_comparison_issue_sheet(issue_rows)),
        ("需复核类别对比", _matrix_sheet_xml(
            [list(review_headers)] + [[row[key] for key in review_headers] for row in review_rows],
            widths=[30, 18, 32, 16, 16, 16, 16, 18, 20],
            row_styles={1: 2}, cell_styles=review_styles, freeze_rows=1,
            auto_filter_ref=f"A1:I{len(review_rows) + 1}", hide_gridlines=True,
        )),
    ]
    return _build_xlsx_xml_sheets(sheets)


def _operation_comparison_group_source(entry: dict, task_id: str, position: int) -> dict | None:
    """读取已对齐的来源，不以业务 id 二次关联；兼容旧导出 payload。"""
    source = (entry.get("group_sources") or {}).get(task_id)
    if source is not None:
        return source
    exported = (entry.get("group_rows") or {}).get(task_id)
    if exported is None:
        return None
    return {
        "source_order": position - 1,
        "dataset_sequence": exported.get("数据集序号", position),
        "source_data": exported,
    }


def _operation_comparison_input_sheet(title: str, rows: list[dict], default_headers: list[str]) -> str:
    headers = list(dict.fromkeys(key for row in rows for key in row)) or default_headers
    table = [
        [title] + [""] * (len(headers) - 1),
        headers,
        *[[row.get(header, "") for header in headers] for row in rows],
    ]
    return _matrix_sheet_xml(
        table,
        widths=[_width(header) for header in headers],
        row_styles={1: 8, 2: 15},
        merge_refs=[f"A1:{_col(len(headers))}1"],
        row_heights={1: 28, 2: 28},
        auto_filter_ref=f"A2:{_col(len(headers))}{len(table)}",
        freeze_rows=2,
        freeze_columns=2,
    )


def _operation_comparison_index_sheet(payload: dict[str, Any]) -> str:
    """与横向对比逐行对应的轻量索引，各组原始输入另表保存。"""
    groups = payload.get("groups") or []
    headers = ["对比序号", "匹配键", "id", "query", "存在组数", "所有组共有"]
    headers.extend(f"{group['group_label']}_数据集序号" for group in groups)
    headers.append("共享输入差异")
    rows = []
    for position, entry in enumerate(payload.get("union_rows") or [], start=1):
        source = entry.get("source_data") or {}
        row = {
            "对比序号": entry.get("comparison_index", position),
            "匹配键": entry.get("match_key") or "",
            "id": operation_result_identity_fields(source)["id"],
            "query": source.get("query", ""),
            "存在组数": entry.get("present_group_count", 0),
            "所有组共有": "是" if entry.get("all_groups_present") else "否",
        }
        for group in groups:
            original = _operation_comparison_group_source(entry, group["task_id"], position)
            row[f"{group['group_label']}_数据集序号"] = original["dataset_sequence"] if original else ""
        row["共享输入差异"] = "；".join(entry.get("input_mismatches") or [])
        rows.append(row)
    return _operation_comparison_input_sheet(
        "对比行索引：与逐题横向对比逐行对应；各组数据集序号关联各自原始明细", rows, headers,
    )


def _operation_comparison_dataset_sheet(payload: dict[str, Any], group: dict[str, Any]) -> str:
    """按该组原始顺序保存完整字段，用对比序号反查横向结果。"""
    records = []
    for position, entry in enumerate(payload.get("union_rows") or [], start=1):
        original = _operation_comparison_group_source(entry, group["task_id"], position)
        if original is not None:
            records.append((original["source_order"], entry.get("comparison_index", position), original))
    rows = []
    for _, comparison_index, original in sorted(records, key=lambda record: record[0]):
        source = dict(original["source_data"])
        identities = operation_result_identity_fields(source)
        row = {
            "对比序号": comparison_index,
            "数据集序号": original["dataset_sequence"],
            "id": identities["id"],
            "metadata.id": source.get("metadata.id", identities["metadata.id"]),
            "query": source.get("query", ""),
        }
        # 除已置前的原始标识列外，保留原始字段；与追溯列冲突时加数字后缀。
        occupied = set(row) | set(source)
        for key, value in source.items():
            if key in {"id", "metadata.id", "query"}:
                continue
            target = key
            if target in row:
                suffix = 1
                while f"{key}_{suffix}" in occupied:
                    suffix += 1
                target = f"{key}_{suffix}"
            row[target] = value
            occupied.add(target)
        # 原生任务复用单组明细的媒体相对路径、分段、版本等辅助字段。
        # 原始列已经完整保留，辅助字段不覆盖原始值。
        for key, value in (original.get("dataset_detail") or {}).items():
            row.setdefault(key, value)
        rows.append(row)
    return _operation_comparison_input_sheet(
        f"{group['group_label']}原始数据集：{group.get('group_name') or ''}；保留本组原始顺序，按对比序号关联横向结果",
        rows, ["对比序号", "数据集序号", "id", "metadata.id", "query"],
    )


def _operation_comparison_issue_sheet(rows: list[dict[str, Any]]) -> str:
    """生成带边框、冻结表头和优化/劣化配色的 Issue Type 表。"""
    headers = [
        "对比关系",
        "实验组",
        "共同有效Case",
        "Issue Type",
        "对照组频次",
        "对照组占比",
        "实验组频次",
        "实验组占比",
        "频次差值",
        "占比差值",
        "对照组效果分母",
        "实验组效果分母",
    ]
    table = [headers] + [[row.get(header) for header in headers] for row in rows]
    cell_styles: dict[tuple[int, int], int] = {}
    for row_index, row in enumerate(rows, start=2):
        for column_index in range(1, len(headers) + 1):
            cell_styles[(row_index, column_index)] = 3
        for column_index in (6, 8):
            cell_styles[(row_index, column_index)] = 10
        count_delta = float(row.get("频次差值") or 0)
        rate_delta = float(row.get("占比差值") or 0)
        cell_styles[(row_index, 9)] = 4 if count_delta < 0 else 5 if count_delta > 0 else 6
        cell_styles[(row_index, 10)] = 11 if rate_delta < 0 else 12 if rate_delta > 0 else 13
    return _matrix_sheet_xml(
        table,
        widths=[22, 14, 16, 36, 14, 14, 14, 14, 20, 20, 20, 20],
        row_styles={1: 2},
        cell_styles=cell_styles,
        row_heights={1: 32},
        auto_filter_ref=(f"A1:L{len(table)}" if headers else None),
        freeze_rows=1,
        freeze_columns=4,
        hide_gridlines=True,
    )


# 每组两行表头使用同色系深浅色；顺序对应对照组和最多四个实验组。
_OPERATION_COMPARISON_HEADER_PALETTE = (
    ("FFBFDBFE", "FFEFF6FF"),  # 蓝
    ("FFFDE68A", "FFFFFBEB"),  # 黄
    ("FFDDD6FE", "FFF5F3FF"),  # 紫
    ("FFFBCFE8", "FFFDF2F8"),  # 粉
    ("FF99F6E4", "FFF0FDFA"),  # 青
)
_OPERATION_COMPARISON_HEADER_STYLE_START = 16


def _operation_comparison_detail_sheet(
    groups: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    detail_fields: tuple[str, ...],
) -> str:
    """生成按数据集合并分组的双层表头逐题对比表。"""
    common_headers = ["对比序号", "匹配键", "存在组数", "所有组共有"]
    group_header = ["公共字段", "", "", ""]
    field_header = list(common_headers)
    widths = [12, 28, 12, 14]
    field_widths = {
        "item_id": 20,
        "index": 16,
        "序号": 14,
        "case_id": 18,
        "query": 36,
        "sessionid": 20,
        "answer": 36,
        "context": 28,
        "is_low_level": 14,
        "correctness": 14,
        "issue_types": 24,
        "need_review_cate": 28,
        "execution_routes": 28,
        "链路类型": 18,
        "rationale": 44,
        "分享链接": 24,
        "video_path": 34,
        "录屏URL": 24,
        "error": 36,
    }
    merge_refs = ["A1:D1"]
    cell_styles: dict[tuple[int, int], int] = {}
    column_index = len(common_headers) + 1
    for group_index, group in enumerate(groups):
        label = group.get("group_label") or "结果组"
        dataset_name = _comparison_dataset_display_name(
            group.get("group_name") or group.get("task_id") or "未命名数据集"
        )
        group_header.extend([f"{label}：{dataset_name}"] + [""] * (len(detail_fields) - 1))
        field_header.extend(detail_fields)
        widths.extend(field_widths.get(field, 18) for field in detail_fields)
        end_column = column_index + len(detail_fields) - 1
        merge_refs.append(f"{_col(column_index)}1:{_col(end_column)}1")
        style_start = _OPERATION_COMPARISON_HEADER_STYLE_START + (
            group_index % len(_OPERATION_COMPARISON_HEADER_PALETTE)
        ) * 2
        for column in range(column_index, end_column + 1):
            cell_styles[(1, column)] = style_start
            cell_styles[(2, column)] = style_start + 1
        column_index = end_column + 1

    table = [group_header, field_header]
    for row in rows:
        values = [row.get(header, "") for header in common_headers]
        for group in groups:
            label = group.get("group_label") or ""
            values.extend(row.get(f"{label}_{field}", "") for field in detail_fields)
        table.append(values)

    last_column = _col(len(field_header))
    return _matrix_sheet_xml(
        table,
        widths=widths,
        row_styles={1: 8, 2: 15},
        cell_styles=cell_styles,
        default_style=14,
        merge_refs=merge_refs,
        row_heights={1: 28, 2: 28},
        auto_filter_ref=f"A2:{last_column}{len(table)}",
        freeze_rows=2,
        freeze_columns=len(common_headers),
        hide_gridlines=True,
    )


def _comparison_dataset_display_name(value: Any) -> str:
    """移除数据文件后缀，同时保留名称中的版本号等点号。"""
    name = str(value or "").strip()
    suffix = Path(name).suffix.lower()
    if suffix in {".jsonl", ".json", ".csv", ".xlsx", ".xls"}:
        return name[:-len(suffix)]
    return name


def _display_signed_percent(value: Any) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value) * 100:+.2f}pp"
    except (TypeError, ValueError):
        return str(value)


def _build_xlsx_xml_sheets(sheets: list[tuple[str, str]]) -> bytes:
    names = [name for name, _xml in sheets]
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _content_types(len(sheets)))
        zf.writestr("_rels/.rels", _root_rels())
        zf.writestr("xl/workbook.xml", _workbook_xml(names))
        zf.writestr("xl/_rels/workbook.xml.rels", _workbook_rels(len(sheets)))
        zf.writestr("xl/styles.xml", _styles_xml())
        for index, (_name, sheet_xml) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{index}.xml", sheet_xml)
    return buf.getvalue()


def _headers(rows: list[dict]) -> list[str]:
    keys: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    return keys


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _content_types(sheet_count: int) -> str:
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, sheet_count + 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f"{overrides}</Types>"
    )


def _root_rels() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )


def _workbook_xml(names: list[str]) -> str:
    sheets = "".join(
        f'<sheet name="{escape(_sheet_name(name))}" sheetId="{i}" r:id="rId{i}"/>'
        for i, name in enumerate(names, start=1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{sheets}</sheets></workbook>"
    )


def _sheet_name(name: str) -> str:
    cleaned = re.sub(r"[\[\]\*:/\\?]", "_", name)
    return cleaned[:31] or "Sheet"


def _workbook_rels(sheet_count: int) -> str:
    rels = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, sheet_count + 1)
    )
    rels += (
        f'<Relationship Id="rId{sheet_count + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{rels}</Relationships>"
    )


def _styles_xml() -> str:
    header_colors = [
        color for pair in _OPERATION_COMPARISON_HEADER_PALETTE for color in pair
    ]
    header_fills = "".join(
        '<fill><patternFill patternType="solid">'
        f'<fgColor rgb="{color}"/><bgColor indexed="64"/>'
        '</patternFill></fill>'
        for color in header_colors
    )
    # 追加样式以保留现有工作表使用的 0～15 号样式及原有填充编号。
    header_styles = "".join(
        f'<xf numFmtId="0" fontId="1" fillId="{10 + index}" borderId="1" '
        'xfId="0" applyAlignment="1"><alignment horizontal="center" '
        'vertical="center" wrapText="0"/></xf>'
        for index in range(len(header_colors))
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="2">'
        '<numFmt numFmtId="164" formatCode="0.00%"/>'
        '<numFmt numFmtId="165" formatCode="+0.00&quot;pp&quot;;-0.00&quot;pp&quot;;0.00&quot;pp&quot;"/>'
        '</numFmts>'
        '<fonts count="7">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="16"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FF166534"/><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FF991B1B"/><sz val="11"/><name val="Calibri"/></font>'
        '<font><color rgb="FF64748B"/><sz val="11"/><name val="Calibri"/></font>'
        '</fonts>'
        f'<fills count="{10 + len(header_colors)}">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF2563EB"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDBEAFE"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFFFFFF"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFDCFCE7"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFEE2E2"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFEFF6FF"/><bgColor indexed="64"/></patternFill></fill>'
        f'{header_fills}'
        '</fills>'
        '<borders count="2">'
        '<border><left/><right/><top/><bottom/><diagonal/></border>'
        '<border><left style="thin"><color rgb="FFCBD5E1"/></left><right style="thin"><color rgb="FFCBD5E1"/></right><top style="thin"><color rgb="FFCBD5E1"/></top><bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{_OPERATION_COMPARISON_HEADER_STYLE_START + len(header_colors)}">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="2" fillId="2" borderId="1" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="4" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf>'
        '<xf numFmtId="0" fontId="4" fillId="5" borderId="1" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="5" fillId="6" borderId="1" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="6" fillId="7" borderId="1" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="3" fillId="8" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="1" fillId="3" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="9" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf>'
        '<xf numFmtId="164" fontId="0" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="4" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="5" fillId="6" borderId="1" xfId="0" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="165" fontId="6" fillId="7" borderId="1" xfId="0" applyNumberFormat="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        '<xf numFmtId="0" fontId="0" fillId="4" borderId="1" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="0"/></xf>'
        '<xf numFmtId="0" fontId="2" fillId="2" borderId="1" xfId="0" applyAlignment="1"><alignment horizontal="center" vertical="center" wrapText="0"/></xf>'
        f'{header_styles}'
        '</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        '</styleSheet>'
    )


def _sheet_xml(
    rows: list[dict],
    *,
    auto_filter: bool = False,
    bordered: bool = False,
    freeze_rows: int = 0,
    freeze_columns: int = 0,
    hide_gridlines: bool = False,
) -> str:
    headers = _headers(rows)
    table = [headers] + [[row.get(h) for h in headers] for row in rows]
    return _matrix_sheet_xml(
        table,
        bold_rows={1} if not bordered else set(),
        row_styles={1: 2} if bordered else None,
        default_style=3 if bordered else 0,
        widths=[_width(header) for header in headers],
        auto_filter_ref=(
            f"A1:{_col(len(headers))}{len(table)}"
            if auto_filter and headers else None
        ),
        freeze_rows=freeze_rows,
        freeze_columns=freeze_columns,
        hide_gridlines=hide_gridlines,
    )


def _matrix_sheet_xml(
    table: list[list[Any]],
    *,
    bold_rows: set[int] | None = None,
    widths: list[int] | None = None,
    auto_filter_ref: str | None = None,
    default_style: int = 0,
    row_styles: dict[int, int] | None = None,
    cell_styles: dict[tuple[int, int], int] | None = None,
    merge_refs: list[str] | None = None,
    row_heights: dict[int, float] | None = None,
    freeze_rows: int = 0,
    freeze_columns: int = 0,
    hide_gridlines: bool = False,
) -> str:
    """生成支持标题、空行及多段表头的简单工作表。"""
    bold_rows = bold_rows or set()
    row_styles = row_styles or {}
    cell_styles = cell_styles or {}
    row_heights = row_heights or {}
    rows_xml = []
    for r_idx, row in enumerate(table, start=1):
        cells = []
        for c_idx, value in enumerate(row, start=1):
            ref = f"{_col(c_idx)}{r_idx}"
            style_id = cell_styles.get(
                (r_idx, c_idx),
                row_styles.get(r_idx, 1 if r_idx in bold_rows else default_style),
            )
            style = f' s="{style_id}"' if style_id else ""
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and (not isinstance(value, float) or math.isfinite(value))
            ):
                cells.append(f'<c r="{ref}"{style}><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"{style}><is><t>{escape(_cell(value))}</t></is></c>')
        height = row_heights.get(r_idx)
        height_attr = f' ht="{height}" customHeight="1"' if height else ""
        rows_xml.append(f'<row r="{r_idx}"{height_attr}>{"".join(cells)}</row>')
    max_columns = max((len(row) for row in table), default=0)
    resolved_widths = list(widths or [])
    if len(resolved_widths) < max_columns:
        resolved_widths.extend([18] * (max_columns - len(resolved_widths)))
    cols = "".join(
        f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
        for i, width in enumerate(resolved_widths[:max_columns], start=1)
    )
    auto_filter = (
        f'<autoFilter ref="{escape(auto_filter_ref)}"/>'
        if auto_filter_ref else ""
    )
    merge_cells = ""
    if merge_refs:
        merge_cells = (
            f'<mergeCells count="{len(merge_refs)}">'
            + "".join(f'<mergeCell ref="{escape(ref)}"/>' for ref in merge_refs)
            + "</mergeCells>"
        )
    show_gridlines = ' showGridLines="0"' if hide_gridlines else ""
    pane = ""
    if freeze_rows or freeze_columns:
        top_left = f"{_col(freeze_columns + 1)}{freeze_rows + 1}"
        active_pane = (
            "bottomRight" if freeze_rows and freeze_columns
            else "bottomLeft" if freeze_rows else "topRight"
        )
        splits = ""
        if freeze_columns:
            splits += f' xSplit="{freeze_columns}"'
        if freeze_rows:
            splits += f' ySplit="{freeze_rows}"'
        pane = (
            f'<pane{splits} topLeftCell="{top_left}" '
            f'activePane="{active_pane}" state="frozen"/>'
        )
    sheet_views = (
        f'<sheetViews><sheetView workbookViewId="0"{show_gridlines}>'
        f'{pane}</sheetView></sheetViews>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{sheet_views}<cols>{cols}</cols><sheetData>{''.join(rows_xml)}</sheetData>"
        f"{auto_filter}{merge_cells}"
        "</worksheet>"
    )



def _sheet_drawing_rels() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" '
        'Target="../drawings/drawing1.xml"/>'
        '</Relationships>'
    )


def _drawing_rels() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart2.xml"/>'
        '</Relationships>'
    )


def _drawing_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f'{_chart_anchor("rId1", 0, 1, 9, 19, "垂域样本分布")}'
        f'{_chart_anchor("rId2", 10, 1, 23, 19, "维度问题占比")}'
        '</xdr:wsDr>'
    )


def _chart_anchor(rid: str, col1: int, row1: int, col2: int, row2: int, name: str) -> str:
    return (
        '<xdr:twoCellAnchor>'
        f'<xdr:from><xdr:col>{col1}</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>{row1}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>'
        f'<xdr:to><xdr:col>{col2}</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>{row2}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>'
        '<xdr:graphicFrame macro="">'
        '<xdr:nvGraphicFramePr>'
        f'<xdr:cNvPr id="{1 if rid == "rId1" else 2}" name="{escape(name)}"/>'
        '<xdr:cNvGraphicFramePr/>'
        '</xdr:nvGraphicFramePr>'
        '<xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
        f'<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="{rid}"/>'
        '</a:graphicData></a:graphic>'
        '</xdr:graphicFrame>'
        '<xdr:clientData/>'
        '</xdr:twoCellAnchor>'
    )


def _quoted_sheet(name: str) -> str:
    return "'" + name.replace("'", "''") + "'"


def _doughnut_chart_xml(data_sheet: str, title: str) -> str:
    sh = _quoted_sheet(data_sheet)
    cats = f"{sh}!$A$2:$A$500"
    vals = f"{sh}!$B$2:$B$500"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<c:chart>'
        f'{_chart_title(title)}'
        '<c:plotArea><c:layout/><c:doughnutChart><c:varyColors val="1"/>'
        '<c:ser><c:idx val="0"/><c:order val="0"/>'
        f'<c:cat><c:strRef><c:f>{escape(cats)}</c:f></c:strRef></c:cat>'
        f'<c:val><c:numRef><c:f>{escape(vals)}</c:f></c:numRef></c:val>'
        '</c:ser><c:firstSliceAng val="270"/><c:holeSize val="55"/></c:doughnutChart></c:plotArea>'
        '<c:legend><c:legendPos val="r"/><c:layout/></c:legend><c:plotVisOnly val="1"/>'
        '</c:chart></c:chartSpace>'
    )


def _bar_chart_xml(data_sheet: str, title: str) -> str:
    sh = _quoted_sheet(data_sheet)
    cats = f"{sh}!$C$2:$C$500"
    vals = f"{sh}!$D$2:$D$500"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<c:chart>'
        f'{_chart_title(title)}'
        '<c:plotArea><c:layout/><c:barChart><c:barDir val="col"/><c:grouping val="clustered"/><c:varyColors val="0"/>'
        '<c:ser><c:idx val="0"/><c:order val="0"/><c:tx><c:v>问题占比</c:v></c:tx>'
        f'<c:cat><c:strRef><c:f>{escape(cats)}</c:f></c:strRef></c:cat>'
        f'<c:val><c:numRef><c:f>{escape(vals)}</c:f></c:numRef></c:val>'
        '</c:ser><c:axId val="123456"/><c:axId val="123457"/></c:barChart>'
        '<c:catAx><c:axId val="123456"/><c:scaling><c:orientation val="minMax"/></c:scaling>'
        '<c:axPos val="b"/><c:tickLblPos val="nextTo"/><c:crossAx val="123457"/><c:crosses val="autoZero"/></c:catAx>'
        '<c:valAx><c:axId val="123457"/><c:scaling><c:orientation val="minMax"/><c:max val="1"/><c:min val="0"/></c:scaling>'
        '<c:axPos val="l"/><c:numFmt formatCode="0%" sourceLinked="0"/><c:majorGridlines/><c:tickLblPos val="nextTo"/>'
        '<c:crossAx val="123456"/><c:crosses val="autoZero"/></c:valAx>'
        '</c:plotArea><c:legend><c:legendPos val="b"/><c:layout/></c:legend><c:plotVisOnly val="1"/>'
        '</c:chart></c:chartSpace>'
    )


def _chart_title(title: str) -> str:
    return (
        '<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="zh-CN"/>'
        f'<a:t>{escape(title)}</a:t>'
        '</a:r></a:p></c:rich></c:tx><c:layout/></c:title>'
    )


def _col(idx: int) -> str:
    out = ""
    while idx:
        idx, rem = divmod(idx - 1, 26)
        out = chr(65 + rem) + out
    return out


def _width(header: str) -> int:
    if header in {"query", "answer", "generated_answer", "rationale", "理由", "options"}:
        return 42
    if header.startswith("理由_"):
        return 30
    if header.startswith("维度_"):
        return 14
    return 18
