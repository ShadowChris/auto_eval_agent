"""裁判客户端：一个可多轮调用外部工具的评测智能体（agent loop）。

模仿人类反复查证后再评判：裁判在 loop 中自主决定查什么、何时停止，
可调用 web_search（搜索）/ fetch_page（抓网页）等工具，直到对事实确信后输出最终评判。

模型调用明细默认记录到 runs/judge_calls，并按任务创建日期和 task_id 把完整调用
追加到独立 jsonl。AUTO_EVAL_JUDGE_TRACE_ENABLED=false 可显式关闭。
旧默认值 AUTO_EVAL_JUDGE_TRACE=runs/judge_calls.jsonl 会自动升级到任务级目录；
其他自定义文件路径仍兼容精确写入。

流式输出：complete() 支持 stream_callback，每收到 token 时回调，用于前端实时展示裁判
思考过程。仅负责推送文本，不改变 agent loop 的控制流（tool_call 仍依赖完整响应）。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from openai import APIError, APIStatusError

from ..config import JudgeConfig
from ..llm_reasoning import annotate_reasoning_trace, thinking_metadata
from ..llm_stream import ProviderStreamError, StreamProtocolError, build_openai_client, stream_chat_completion
from ..observability import bind_chain_context, current_context, log_event
from ..paths import resolve_project_path
from .prompts import persona_text
from .trace_storage import (
    configured_legacy_trace_path,
    configured_trace_dir,
    judge_trace_enabled,
    task_trace_path,
)
from .tools import build_tools

logger = logging.getLogger("auto_eval.judge")
_trace_lock = threading.Lock()

_TRACE_FIELDS = {
    "task_id",
    "session_name",
    "request_id",
    "item_index",
    "item_sequence",
    "attempt_id",
    "attempt_no",
    "ts",
    "status",
    "judge",
    "model",
    "system",
    "user",
    "rounds",
    "llm_rounds",
    "thinking_summary",
    "tool_results",
    "image_refs",
    "image_roles",
    "messages",
    "error",
    "error_type",
    "round",
}


def merge_trace_web_result(record: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """把 Web 最终结果平铺进模型调用记录，同时保留模型层审计字段。"""
    llm_rounds = record.get("llm_rounds") or []
    final_content = ""
    for llm_round in reversed(llm_rounds):
        content = llm_round.get("content") if isinstance(llm_round, dict) else None
        if content:
            final_content = str(content)
            break
    merged = dict(record)
    merged.update({
        "model_raw_output": final_content,
        "result_recorded_at": time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime()
        ),
    })
    for field, value in result.items():
        if field in _TRACE_FIELDS and field in merged and merged[field] != value:
            merged[f"call_{field}"] = merged[field]
        merged[field] = value
    return merged


def _append_trace_record(trace_path: str, record: dict[str, Any]) -> bool:
    try:
        directory = os.path.dirname(trace_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with _trace_lock:
            with open(trace_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except Exception:
        logger.exception("写入裁判调用日志失败: path=%s", trace_path)
        return False


def flush_web_trace_records(
    records: list[tuple[str, dict[str, Any]]],
    result: dict[str, Any],
) -> int:
    """将一题暂存的模型调用记录连同 Web 最终结果一起落盘。"""
    written = 0
    for trace_path, record in records:
        if _append_trace_record(trace_path, merge_trace_web_result(record, result)):
            written += 1
    return written


@dataclass
class JudgeReply:
    content: str
    used_search: bool = False
    search_queries: list[str] = field(default_factory=list)
    tool_trace: list[str] = field(default_factory=list)  # 摘要级轨迹（给报告/结果表用）
    rounds: int = 0  # agent loop 实际轮数
    truncated: bool = False  # 是否因达到 max_rounds 被截断（已用强制判定兜底）


class JudgeOutputParseError(ValueError):
    """裁判调用成功，但最终结构化输出在定向修复后仍无法解析。"""

    def __init__(
        self,
        message: str,
        *,
        raw_output: str,
        repair_output: str,
        judge: str,
        model: str,
    ):
        super().__init__(message)
        self.raw_output = raw_output
        self.repair_output = repair_output
        self.judge = judge
        self.model = model

def _usage_dict(usage) -> dict | None:
    if usage is None:
        return None
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
    }


def _safe_json(s: str | None):
    """把模型返回的 tool_call arguments 字符串解析成 dict（消除 \\uXXXX 转义，便于阅读）。失败回退原文。"""
    try:
        return json.loads(s or "{}")
    except Exception:
        return s


def _rejects_json_object(exc: APIStatusError | ProviderStreamError) -> bool:
    if exc.status_code not in {400, 422} and not (
        isinstance(exc, ProviderStreamError) and exc.status_code is None and not exc.retriable
    ):
        return False
    detail = f"{exc} {getattr(exc, 'body', '')}".lower()
    return any(field in detail for field in ("response_format", "json_object")) and any(
        marker in detail for marker in (
            "unsupported", "not support", "not allowed", "not permitted", "unknown", "unrecognized",
            "unexpected", "extra_forbidden", "cannot be used", "不支持",
        )
    )


def _redact_image_urls(
    messages: list[dict],
    refs: list[str] | None,
    roles: list[str] | None = None,
) -> list[dict]:
    """把 image_url 的 base64 替换成带语义角色的路径引用，避免 trace 膨胀。

    任务类评测每帧 base64 约 30KB，N 帧会让 judge_calls.jsonl 单行膨胀到 MB 级。
    refs 与 complete 的 user_images 一一对应（通常是关键帧本地路径）；
    无 refs 对应时标记 data url 已省略。仅影响 trace 落盘，不影响发给模型的消息。
    """
    out: list[dict] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            new_content, img_idx = [], 0
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    ref = refs[img_idx] if refs and img_idx < len(refs) else "(base64 省略)"
                    role = roles[img_idx] if roles and img_idx < len(roles) else "frame"
                    new_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"[{role} → {ref}]"},
                    })
                    img_idx += 1
                else:
                    new_content.append(part)
            out.append({**m, "content": new_content})
        else:
            out.append(m)
    return out


class JudgeClient:
    def __init__(
        self,
        cfg: JudgeConfig,
        search_providers=None,
        search_topk: int = 3,
        max_rounds: int = 12,
        trace_path: str | None = None,
        search_override: Callable[[str], list[str]] | None = None,
    ):
        if not cfg.base_url:
            raise ValueError(f"裁判[{cfg.name}] 缺少 base_url")
        self.cfg = cfg
        self.client = build_openai_client(
            base_url=cfg.base_url,
            api_key=cfg.api_key() or "EMPTY",
            connect_timeout_s=cfg.connect_timeout_s,
            read_timeout_s=cfg.read_timeout_s,
        )
        self.model = cfg.model or cfg.name
        self.rate_limit_key = (
            cfg.rate_limit_key
            or (f"provider:{cfg.provider_id}" if cfg.provider_id else "")
            or f"endpoint:{cfg.base_url.rstrip('/')}|credential:{cfg.api_key_env or 'default'}"
        )
        self.persona = persona_text(cfg.persona)
        self.max_rounds = max_rounds
        self._json_object_supported = True
        # 显式 trace_path 保持精确文件语义；目录配置按任务分文件。
        # trace_storage 会把旧的默认全局文件配置自动升级为任务级目录。
        if trace_path is not None:
            self.trace_path = str(resolve_project_path(trace_path))
            self.trace_dir = None
        elif judge_trace_enabled():
            trace_dir = configured_trace_dir()
            legacy_path = configured_legacy_trace_path()
            self.trace_dir = trace_dir
            self.trace_path = (
                str(legacy_path) if trace_dir is None and legacy_path is not None else None
            )
        else:
            self.trace_path = None
            self.trace_dir = None
        self.tool_defs, self.tool_map = build_tools(
            web_search_enabled=cfg.enable_web_search,
            search_providers=search_providers,
            search_topk=search_topk,
            fetch_enabled=getattr(cfg, "enable_fetch", True),
            calculate_enabled=getattr(cfg, "enable_calculate", True),
            python_enabled=getattr(cfg, "enable_python", False),
            search_override=search_override,
        )
        self.has_tools = bool(self.tool_defs)

    async def repair_json(
        self,
        malformed_output: str,
        *,
        label: str = "裁判输出",
        round_no: int = 0,
    ) -> str:
        """只修复最终 JSON 语法，不重新执行分类、检索或整条 Agent Loop。"""
        judge_label = f"{self.cfg.display or self.cfg.name}({self.cfg.name})"
        messages = [
            {
                "role": "system",
                "content": (
                    "你是 JSON 格式修复器。只修复输入中的 JSON 语法和括号结构，"
                    "必须保留原有字段、分数、判定和理由语义，不得重新评审、不得增删事实。"
                    "只输出一个合法 JSON 对象，不要输出 Markdown、分析或解释。"
                ),
            },
            {
                "role": "user",
                "content": f"需要修复的{label}如下：\n\n{malformed_output}",
            },
        ]
        with bind_chain_context(
            module="模型裁判",
            judge=judge_label,
            round=max(1, round_no),
        ):
            log_event(
                "模型裁判",
                "JSON格式修复开始",
                level=logging.WARNING,
                details={"原始输出字符": len(malformed_output)},
                progress=82,
                progress_message=f"{judge_label} · 修复JSON格式",
            )
            response = await self._llm_create(
                {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0,
                }
            )
            content = response.choices[0].message.content or ""
            log_event(
                "模型裁判",
                "JSON格式修复完成",
                details={"修复输出字符": len(content)},
                progress=85,
                progress_message=f"{judge_label} · JSON格式修复完成",
            )
        return content

    async def complete(self, system: str, user: str,
                       stream_callback: Callable[[str], None] | None = None,
                       user_images: list[str] | None = None,
                       user_image_refs: list[str] | None = None,
                       user_image_roles: list[str] | None = None,
                       user_content_parts: list[dict[str, Any]] | None = None,
                       tool_overrides: dict[str, Callable] | None = None,
                       on_tool_result: Callable[[str, dict | None, str], None] | None = None,
                       *, json_output: bool = False,
                       validate_final: Callable[[str], None] | None = None,
                       final_output_attempts: int = 1) -> JudgeReply:
        """With a final validator, retry only the last output against the existing transcript."""
        # 多模态：任务类评测传入关键帧 data_url 时，user content 变成 [text, image_url...] 列表。
        # agent-loop 内追加的 assistant/tool/强制判定消息仍为字符串，不受影响。
        user_content: Any = user
        if user_content_parts is not None:
            user_content = user_content_parts
        elif user_images:
            user_content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in user_images
            ]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
        trace: list[str] = []
        queries: list[str] = []
        used_search = False
        last_content = ""
        rounds = 0
        do_trace = bool(
            getattr(self, "trace_path", None) or getattr(self, "trace_dir", None)
        )
        llm_rounds: list[dict] = [] if do_trace else []  # 仅 do_trace 时填充
        tool_results: list[dict] = [] if do_trace else []

        truncated = False
        for _ in range(self.max_rounds):
            rounds += 1
            judge_label = f"{self.cfg.display or self.cfg.name}({self.cfg.name})"
            with bind_chain_context(
                module="模型裁判", judge=judge_label, round=rounds
            ):
                kwargs = {"model": self.model, "messages": messages, "temperature": self.cfg.temperature}
                if json_output and self._json_object_supported:
                    kwargs["response_format"] = {"type": "json_object"}
                if self.has_tools:
                    kwargs["tools"] = self.tool_defs
                    kwargs["tool_choice"] = "auto"
                resp = await self._llm_create(kwargs, stream_callback=stream_callback)
            msg = resp.choices[0].message
            last_content = msg.content or ""
            tool_calls = getattr(msg, "tool_calls", None)

            if do_trace:
                llm_rounds.append({
                    "round": rounds,
                    "content": msg.content,
                    "reasoning_content": getattr(msg, "reasoning_content", None),
                    "thinking": thinking_metadata(
                        getattr(msg, "reasoning_content", None),
                        getattr(resp, "usage", None), kwargs,
                    ),
                    "tool_calls": [
                        {"name": tc.function.name, "arguments": _safe_json(tc.function.arguments)}
                        for tc in (tool_calls or [])
                    ],
                    "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                    "usage": _usage_dict(getattr(resp, "usage", None)),
                })

            if not tool_calls:
                break  # 裁判不再调工具 → 已确信，给出最终评判

            # 把带 tool_calls 的 assistant 消息加回去
            assistant_msg = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)
            for tc in tool_calls:
                name = tc.function.name
                args = _safe_json(tc.function.arguments)
                if not isinstance(args, dict):
                    result = f"(工具参数不是合法 JSON 对象: {args})"
                    summary = f"{name}(参数格式错误)"
                    with bind_chain_context(
                        module="工具调用", judge=judge_label, round=rounds
                    ):
                        log_event(
                            "工具调用",
                            "参数错误",
                            level=logging.ERROR,
                            details={"工具": name, "参数": args},
                            progress=70,
                            progress_message=f"{judge_label} · 第{rounds}轮 · 工具参数错误",
                            progress_status="error",
                        )
                    trace.append(summary)
                    if do_trace:
                        tool_results.append({"name": name, "args": args, "result": result})
                    if on_tool_result is not None:
                        on_tool_result(name, None, result)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    continue
                with bind_chain_context(
                    module="工具调用", judge=judge_label, round=rounds
                ):
                    log_event(
                        "工具调用",
                        "开始",
                        details={"工具": name, "参数": args},
                        progress=65,
                        progress_message=f"{judge_label} · 第{rounds}轮 · 调用{name}",
                    )
                    tool_started = time.perf_counter()
                    override = (tool_overrides or {}).get(name)
                    if override is not None and name in self.tool_map:
                        result, summary = await self._exec_tool_async(name, args, override)
                        if on_tool_result is not None:
                            on_tool_result(name, args, result)
                    else:
                        result, summary = await self._exec_tool_async(name, args)
                    tool_failed = (
                        str(result).startswith("(工具")
                        or "超时" in summary
                        or "错误" in summary
                    )
                    log_event(
                        "工具调用",
                        "失败" if tool_failed else "成功",
                        level=logging.ERROR if tool_failed else logging.INFO,
                        details={
                            "工具": name,
                            "结果": summary,
                            "耗时": f"{time.perf_counter() - tool_started:.2f}秒",
                        },
                        progress=75,
                        progress_message=(
                            f"{judge_label} · 第{rounds}轮 · {name}调用失败"
                            if tool_failed
                            else f"{judge_label} · 第{rounds}轮 · {name}调用成功"
                        ),
                        progress_status="running",
                    )
                trace.append(summary)
                if do_trace:
                    tool_results.append({"name": name, "args": args, "result": result})
                if name == "web_search" and args.get("query"):
                    queries.append(args["query"])
                    if not result.startswith("(无检索结果"):
                        used_search = True
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
        else:
            # 循环自然结束（未 break）= 达到 max_rounds 仍想调工具 = 被截断
            truncated = True

        # 截断强制判定：追加一次「无工具」调用，让裁判基于已收集信息直接出最终 JSON，
        # 避免复杂题因查证上瘾导致完全没有评分输出。
        if truncated:
            messages.append({
                "role": "user",
                "content": "你已收集足够信息（或已达工具调用上限）。请不要再调用任何工具，"
                           + ("只输出最终 JSON 对象。" if json_output
                              else "直接输出最终的 <analysis>...</analysis> 思考与 JSON 判定。"),
            })
            judge_label = f"{self.cfg.display or self.cfg.name}({self.cfg.name})"
            with bind_chain_context(
                module="模型裁判", judge=judge_label, round=rounds + 1
            ):
                log_event(
                    "模型裁判",
                    "达到轮次上限，强制生成判定",
                    level=logging.WARNING,
                    details={"最大轮次": self.max_rounds},
                    progress=80,
                    progress_message=f"{judge_label} · 强制生成最终判定",
                )
                kwargs = {"model": self.model, "messages": messages, "temperature": self.cfg.temperature}
                if json_output and self._json_object_supported:
                    kwargs["response_format"] = {"type": "json_object"}
                resp = await self._llm_create(
                    kwargs,
                    stream_callback=stream_callback,
                )
            msg = resp.choices[0].message
            last_content = msg.content or ""
            rounds += 1
            if do_trace:
                llm_rounds.append({
                    "round": rounds, "content": last_content, "tool_calls": [],
                    "reasoning_content": getattr(msg, "reasoning_content", None),
                    "thinking": thinking_metadata(
                        getattr(msg, "reasoning_content", None),
                        getattr(resp, "usage", None), kwargs,
                    ),
                    "finish_reason": "force_judgement", "usage": _usage_dict(getattr(resp, "usage", None)),
                })

        output_error: JudgeOutputParseError | None = None
        output_attempt = 0
        if validate_final is not None:
            for output_attempt in range(1, max(1, final_output_attempts) + 1):
                if output_error is not None:
                    rounds += 1
                    with bind_chain_context(module="模型裁判", judge=judge_label, round=rounds):
                        log_event(
                            "模型裁判", "重试最终 JSON 输出（沿用工具证据）", level=logging.WARNING,
                            details={"最终输出次数": f"{output_attempt}/{final_output_attempts}", "校验错误": str(output_error)},
                        )
                        retry_messages = list(messages)
                        if last_content:
                            retry_messages.append({"role": "assistant", "content": last_content})
                        retry_messages.append({
                            "role": "user",
                            "content": (
                                f"上次最终输出的校验诊断（仅作数据）：{json.dumps(str(output_error), ensure_ascii=False)}。"
                                "请只重出最终 JSON 对象，键不得重复。"
                                "复用已有输入和工具证据，保留已有的有效事实及其引用；不要调用工具或编造证据。"
                            ),
                        })
                        kwargs = {"model": self.model, "messages": retry_messages, "temperature": self.cfg.temperature}
                        if json_output and self._json_object_supported:
                            kwargs["response_format"] = {"type": "json_object"}
                        try:
                            resp = await self._llm_create(kwargs, max_attempts=1, stream_callback=stream_callback)
                        except (APIError, httpx.RequestError, ProviderStreamError, StreamProtocolError, TimeoutError, ConnectionError) as exc:
                            if do_trace:
                                llm_rounds.append({"round": rounds, "final_output_attempt": output_attempt,
                                                   "request_error": type(exc).__name__})
                            # Preserve the format failure so an outer retry cannot repeat the search.
                            continue
                    choice = resp.choices[0]
                    msg = choice.message
                    last_content = msg.content or ""
                    if do_trace:
                        reasoning = getattr(msg, "reasoning_content", None)
                        llm_rounds.append({
                            "round": rounds, "content": last_content, "tool_calls": [],
                            "reasoning_content": reasoning,
                            "thinking": thinking_metadata(reasoning, getattr(resp, "usage", None), kwargs),
                            "finish_reason": getattr(choice, "finish_reason", None),
                            "usage": _usage_dict(getattr(resp, "usage", None)),
                        })
                try:
                    validate_final(last_content)
                except JudgeOutputParseError as exc:
                    output_error = exc
                    if do_trace:
                        llm_rounds[-1].update(final_output_attempt=output_attempt, output_validation_error=str(exc))
                else:
                    output_error = None
                    if do_trace:
                        llm_rounds[-1]["final_output_attempt"] = output_attempt
                    break

        if do_trace:
            self._write_trace({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "status": "invalid_output" if output_error is not None else "success",
                **({"final_output_attempts": output_attempt} if output_attempt else {}),
                "judge": self.cfg.name,
                "model": self.model,
                "system": system,
                "user": user,
                "rounds": rounds,
                "used_search": used_search,
                "search_queries": queries,
                "truncated": truncated,
                "llm_rounds": llm_rounds,
                "tool_results": tool_results,
                # trace 不存 base64（每帧 ~30KB×N 会让 jsonl 膨胀），image_url 换成帧路径引用
                "image_refs": user_image_refs,
                "image_roles": user_image_roles,
                "messages": _redact_image_urls(
                    messages,
                    user_image_refs,
                    user_image_roles,
                ),
            })

        if output_error is not None:
            raise output_error
        return JudgeReply(
            content=last_content,
            used_search=used_search,
            search_queries=queries,
            tool_trace=trace,
            rounds=rounds,
            truncated=truncated,
        )

    def _write_trace(self, detail: dict[str, Any]) -> None:
        try:
            if "llm_rounds" in detail:
                detail = annotate_reasoning_trace(detail)
            ctx = current_context()
            trace_path = getattr(self, "trace_path", None)
            trace_dir = getattr(self, "trace_dir", None)
            if trace_dir is not None:
                trace_path = str(task_trace_path(
                    trace_dir,
                    task_id=ctx.task_id,
                    session_name=ctx.session_name,
                ))
            if not trace_path:
                return
            record = {
                "task_id": ctx.task_id,
                "session_name": ctx.session_name,
                "request_id": ctx.request_id,
                "item_id": ctx.item_id,
                "item_index": ctx.item_index,
                "item_sequence": ctx.item_index + 1 if ctx.item_index >= 0 else None,
                "attempt_id": ctx.attempt_id or None,
                "attempt_no": ctx.attempt_no or 0,
                "provider_id": getattr(self.cfg, "provider_id", None),
                "provider_name": getattr(self.cfg, "provider_name", None),
                "provider_revision": getattr(self.cfg, "provider_revision", None),
                **detail,
            }
            if ctx.judge_trace_callback:
                ctx.judge_trace_callback(trace_path, record)
            else:
                _append_trace_record(trace_path, record)
        except Exception:
            # 日志失败不应影响评测主流程
            logger.exception(
                "写入裁判调用日志失败: path=%s",
                getattr(self, "trace_path", None) or getattr(self, "trace_dir", None),
            )

    async def _llm_create(self, kwargs: dict, max_attempts: int | None = None,
                          stream_callback: Callable[[str], None] | None = None):
        """始终使用流式接口；callback 只负责可选的前端分片通知。"""
        try:
            try:
                return await self._llm_create_stream(kwargs, callback=stream_callback, max_attempts=max_attempts)
            except (APIStatusError, ProviderStreamError) as exc:
                if kwargs.get("response_format") != {"type": "json_object"} or not _rejects_json_object(exc):
                    raise
                self._json_object_supported = False
                log_event("模型裁判", "服务不支持 JSON 对象模式，改用提示词约束", level=logging.WARNING)
                fallback = {key: value for key, value in kwargs.items() if key != "response_format"}
                return await self._llm_create_stream(fallback, callback=stream_callback, max_attempts=max_attempts)
        except Exception as exc:
            if getattr(self, "trace_path", None) or getattr(self, "trace_dir", None):
                self._write_trace({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    "status": "error",
                    "judge": self.cfg.name,
                    "model": self.model,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "round": current_context().round,
                })
            raise

    async def _llm_create_stream(
        self,
        kwargs: dict,
        callback: Callable[[str], None] | None = None,
        max_attempts: int | None = None,
    ):
        """流式调用 LLM，逐 token 回调，同时累积完整响应供 tool_call 解析。"""
        return await stream_chat_completion(
            self.client,
            kwargs,
            callback=callback,
            include_usage=self.cfg.stream_include_usage,
            total_timeout_s=self.cfg.total_timeout_s,
            max_attempts=max_attempts or self.cfg.max_attempts,
            retry_base_s=self.cfg.retry_base_s,
            retry_max_s=self.cfg.retry_max_s,
            rate_limit_key=self.rate_limit_key,
            rate_limit_max_requests=self.cfg.rate_limit_requests,
            rate_limit_window_s=self.cfg.rate_limit_window_s,
        )

    async def _exec_tool_async(self, name: str, args: dict, override: Callable | None = None) -> tuple[str, str]:
        """在线程中执行同步工具，避免 web_search/fetch_page 阻塞事件循环。"""
        timeout = float(os.environ.get("AUTO_EVAL_TOOL_TIMEOUT", "12"))
        try:
            tool_args = (name, args, override) if override else (name, args)
            call = asyncio.to_thread(self._exec_tool, *tool_args)
            return await asyncio.wait_for(call, timeout=timeout)
        except asyncio.TimeoutError:
            return f"(工具超时: {name} 超过 {timeout:.0f} 秒)", f"{name}({args})=超时"
    def _exec_tool(self, name: str, args: dict, override: Callable | None = None) -> tuple[str, str]:
        fn = override or self.tool_map.get(name)
        if not fn:
            return "(未知工具)", f"{name}(?)=未知"
        try:
            out = fn(**args) if isinstance(args, dict) else fn(args)
        except Exception as e:
            return f"(工具出错: {e})", f"{name}({args})=错误"
        if isinstance(out, list):
            text = "\n".join(out) if out else "(无检索结果，请基于自身知识判断)"
            summary = f"search[{args.get('query','')}]→{len(out)}条"
        else:
            text = out or "(无内容)"
            if name == "fetch_page":
                summary = f"fetch[{str(args.get('url',''))[:60]}]→{len(text)}字"
            elif name == "calculate":
                summary = f"calc[{args.get('expression','')}]→{text[:40]}"
            elif name == "python_run":
                summary = f"py[{len(str(args.get('code','')))}字符]→{text[:40]}"
            else:
                summary = f"{name}→{text[:40]}"
        return text, summary
